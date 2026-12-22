use crate::pio::FileExt;
use std::fs::{self, File as FsFile, OpenOptions as FsOpenOptions};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::time::{SystemTime, UNIX_EPOCH};

use rayon::prelude::*;

use crate::error::Result;
use crate::file::{File, ReadAt};
use crate::header::{HeaderField, HeaderSpec};
use crate::ops::budget::over_budget;
use crate::ops::filter::spec_for;
use crate::ops::{
    cached_column_values, eof_err, invalid, stream, stream_chunk_traces, stream_chunks, Budget,
    ColSlice, OutputSpec, TraceSink,
};

/// One sort key: a header field name and its direction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SortKey {
    pub field: String,
    pub descending: bool,
}

impl SortKey {
    pub fn asc(field: impl Into<String>) -> Self {
        Self {
            field: field.into(),
            descending: false,
        }
    }

    pub fn desc(field: impl Into<String>) -> Self {
        Self {
            field: field.into(),
            descending: true,
        }
    }
}

/// How [`resort`] moves the traces once their order is known.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SortStrategy {
    /// `Gather` when the input is already in order. `InMemory` when twice the
    /// trace data fits the budget. Otherwise `Gather` when the file is on a
    /// non-rotational Linux block device, and `External` when it is on a
    /// rotating disk or the medium is unknown (network file systems included).
    #[default]
    Auto,
    /// One parallel sequential read of all trace data, then a reorder in RAM.
    /// Over budget is an error.
    InMemory,
    /// Read each trace from the input in output order, in parallel chunks. No
    /// temporary file, one random read per trace.
    Gather,
    /// Sorted runs on disk, then a k-way merge. Sequential reads of the input,
    /// one temporary file the size of the trace data.
    External,
}

#[derive(Clone, Debug)]
pub struct ResortOptions {
    pub budget: Budget,
    /// Directory for the run file. `None` is the system temporary directory.
    pub tmp_dir: Option<PathBuf>,
    pub strategy: SortStrategy,
    /// New binary-header trace-sorting code (bytes 3229-3230). `None` keeps it.
    pub sorting_code: Option<i16>,
}

impl ResortOptions {
    pub fn new(budget: Budget) -> Self {
        Self {
            budget,
            tmp_dir: None,
            strategy: SortStrategy::Auto,
            sorting_code: None,
        }
    }
}

/// What [`resort`] did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SortReport {
    pub already_sorted: bool,
    /// The strategy that ran, with `Auto` resolved.
    pub strategy: SortStrategy,
    /// Sorted runs written to disk. Zero when nothing spilled.
    pub runs: usize,
    /// Trace bytes written to the run file.
    pub spilled_bytes: u64,
}

#[derive(Clone, Copy)]
struct SendMutPtr<T>(*mut T);

// SAFETY: Callers guarantee each parallel task writes strictly disjoint indices.
unsafe impl<T: Send> Send for SendMutPtr<T> {}
// SAFETY: Callers guarantee each parallel task writes strictly disjoint indices.
unsafe impl<T: Send> Sync for SendMutPtr<T> {}

#[inline]
fn col_bits(col: ColSlice<'_>) -> u32 {
    match col {
        ColSlice::I8(_) => 8,
        ColSlice::I16(_) | ColSlice::U16(_) => 16,
        ColSlice::I32(_) | ColSlice::U32(_) => 32,
        ColSlice::I64(_) | ColSlice::F64(_) => 64,
    }
}

#[inline]
fn packed_key_at(col: ColSlice<'_>, i: usize, descending: bool) -> u64 {
    const SIGN64: u64 = 1 << 63;
    let (v, mask) = match col {
        ColSlice::I8(s) => (u64::from((s[i] as u8) ^ 0x80), 0xff),
        ColSlice::I16(s) => (u64::from((s[i] as u16) ^ 0x8000), 0xffff),
        ColSlice::U16(s) => (u64::from(s[i]), 0xffff),
        ColSlice::I32(s) => (u64::from((s[i] as u32) ^ 0x8000_0000), 0xffff_ffff),
        ColSlice::U32(s) => (u64::from(s[i]), 0xffff_ffff),
        ColSlice::I64(s) => ((s[i] as u64) ^ SIGN64, u64::MAX),
        ColSlice::F64(s) => {
            let bits = s[i].to_bits();
            let k = if bits & SIGN64 != 0 {
                !bits
            } else {
                bits | SIGN64
            };
            (k, u64::MAX)
        }
    };
    if descending {
        v ^ mask
    } else {
        v
    }
}

/// Stable parallel 8-bit LSD radix pass over `src` into `dst`.
fn radix_pass<T: Copy + Send + Sync>(
    src: &[T],
    dst: &mut [T],
    byte_of: impl Fn(T) -> usize + Sync,
) {
    let n = src.len();
    debug_assert_eq!(n, dst.len());
    let threads = rayon::current_num_threads().max(1);
    let chunk_size = (n / (threads * 4)).max(4096);
    let mut hists: Vec<[usize; 256]> = src
        .par_chunks(chunk_size)
        .map(|chunk| {
            let mut h = [0usize; 256];
            for &item in chunk {
                h[byte_of(item)] += 1;
            }
            h
        })
        .collect();
    let mut offset = 0usize;
    for b in 0..256 {
        for h in &mut hists {
            let c = h[b];
            h[b] = offset;
            offset += c;
        }
    }
    debug_assert_eq!(offset, n);
    let dst_ptr = SendMutPtr(dst.as_mut_ptr());
    src.par_chunks(chunk_size)
        .zip(hists.into_par_iter())
        .for_each(|(chunk, mut offsets)| {
            let base = dst_ptr;
            for &item in chunk {
                let b = byte_of(item);
                let pos = offsets[b];
                offsets[b] = pos + 1;
                // SAFETY: Prefix sums partition `0..n` into strictly disjoint
                // per-chunk bucket ranges; `pos < n == dst.len()`.
                unsafe {
                    base.0.add(pos).write(item);
                }
            }
        });
}

fn sort_packed_u64(n: usize, key_cols: &[(ColSlice<'_>, bool)], shifts: &[u32]) -> Vec<u64> {
    let pack = |i: usize| -> u64 {
        let mut acc = 0u64;
        for (&(col, desc), &shift) in key_cols.iter().zip(shifts) {
            acc |= packed_key_at(col, i, desc) << shift;
        }
        acc
    };
    let mut src: Vec<(u64, u32)> = if n < 16_384 {
        (0..n).map(|i| (pack(i), i as u32)).collect()
    } else {
        (0..n)
            .into_par_iter()
            .map(|i| (pack(i), i as u32))
            .collect()
    };
    if n < 4096 {
        src.sort_unstable();
        return src.into_iter().map(|(_, idx)| u64::from(idx)).collect();
    }
    let first_key = src[0].0;
    let diff = src
        .par_chunks(16_384)
        .map(|chunk| {
            let mut d = 0u64;
            for &(k, _) in chunk {
                d |= k ^ first_key;
            }
            d
        })
        .reduce(|| 0u64, |a, b| a | b);
    if diff != 0 {
        let mut dst = vec![(0u64, 0u32); n];
        for shift in [0u32, 8, 16, 24, 32, 40, 48, 56] {
            if ((diff >> shift) & 0xff) == 0 {
                continue;
            }
            radix_pass(&src, &mut dst, |item| ((item.0 >> shift) & 0xff) as usize);
            std::mem::swap(&mut src, &mut dst);
        }
    }
    src.into_par_iter().map(|(_, idx)| u64::from(idx)).collect()
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Key128 {
    hi: u64,
    lo: u64,
    idx: u32,
}

fn sort_packed_u128(n: usize, key_cols: &[(ColSlice<'_>, bool)], shifts: &[u32]) -> Vec<u64> {
    let pack = |i: usize| -> Key128 {
        let mut acc = 0u128;
        for (&(col, desc), &shift) in key_cols.iter().zip(shifts) {
            acc |= u128::from(packed_key_at(col, i, desc)) << shift;
        }
        Key128 {
            hi: (acc >> 64) as u64,
            lo: acc as u64,
            idx: i as u32,
        }
    };
    let mut src: Vec<Key128> = if n < 16_384 {
        (0..n).map(pack).collect()
    } else {
        (0..n).into_par_iter().map(pack).collect()
    };
    if n < 4096 {
        src.sort_unstable();
        return src.into_iter().map(|k| u64::from(k.idx)).collect();
    }
    let (hi0, lo0) = (src[0].hi, src[0].lo);
    let (diff_hi, diff_lo) = src
        .par_chunks(16_384)
        .map(|chunk| {
            let (mut dh, mut dl) = (0u64, 0u64);
            for &k in chunk {
                dh |= k.hi ^ hi0;
                dl |= k.lo ^ lo0;
            }
            (dh, dl)
        })
        .reduce(|| (0u64, 0u64), |a, b| (a.0 | b.0, a.1 | b.1));
    if (diff_hi | diff_lo) != 0 {
        let mut dst = vec![
            Key128 {
                hi: 0,
                lo: 0,
                idx: 0,
            };
            n
        ];
        for shift in [0u32, 8, 16, 24, 32, 40, 48, 56] {
            if ((diff_lo >> shift) & 0xff) != 0 {
                radix_pass(&src, &mut dst, |item| ((item.lo >> shift) & 0xff) as usize);
                std::mem::swap(&mut src, &mut dst);
            }
        }
        for shift in [0u32, 8, 16, 24, 32, 40, 48, 56] {
            if ((diff_hi >> shift) & 0xff) != 0 {
                radix_pass(&src, &mut dst, |item| ((item.hi >> shift) & 0xff) as usize);
                std::mem::swap(&mut src, &mut dst);
            }
        }
    }
    src.into_par_iter().map(|k| u64::from(k.idx)).collect()
}

/// Input trace numbers in output order: by `keys`, ties by input position.
pub fn sort_order<R: ReadAt>(file: &File<R>, keys: &[SortKey]) -> Result<Vec<u64>> {
    if keys.is_empty() {
        return Err(invalid("resort needs at least one key"));
    }
    file.verify_geometry()?;
    let n = file.layout().n_traces as usize;
    let spec = spec_for(file, keys.iter().map(|key| key.field.as_str()))?;
    let header_len = file.layout().header_len() as u64;
    for field in &spec.fields {
        let width = field.dtype.width() as u64;
        if field.byte == 0 || u64::from(field.byte - 1) + width > header_len {
            return Err(invalid(format!(
                "header field byte {} width {} is outside the trace header",
                field.byte, width
            )));
        }
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    if n == 1 {
        return Ok(vec![0]);
    }
    let mut missing: Vec<HeaderField> = Vec::new();
    for field in &spec.fields {
        if cached_column_values(file, field).is_none() {
            missing.push(field.clone());
        }
    }
    let scanned = if missing.is_empty() {
        None
    } else {
        Some(file.par_header_columns(&HeaderSpec { fields: missing })?)
    };
    let mut key_cols: Vec<(ColSlice<'_>, bool)> = Vec::with_capacity(keys.len());
    for key in keys {
        let field = spec
            .fields
            .iter()
            .find(|f| f.name.as_deref() == Some(key.field.as_str()))
            .expect("field present in spec");
        let slice = if let Some(cached) = cached_column_values(file, field) {
            cached
        } else {
            ColSlice::from_values(scanned.as_ref().unwrap().column(&key.field)?)
        };
        key_cols.push((slice, key.descending));
    }

    let total_bits: u32 = key_cols.iter().map(|&(c, _)| col_bits(c)).sum();
    if n <= u32::MAX as usize && total_bits <= 64 {
        let mut shifts = Vec::with_capacity(key_cols.len());
        let mut rem = total_bits;
        for &(c, _) in &key_cols {
            rem -= col_bits(c);
            shifts.push(rem);
        }
        return Ok(sort_packed_u64(n, &key_cols, &shifts));
    }
    if n <= u32::MAX as usize && total_bits <= 128 {
        let mut shifts = Vec::with_capacity(key_cols.len());
        let mut rem = total_bits;
        for &(c, _) in &key_cols {
            rem -= col_bits(c);
            shifts.push(rem);
        }
        return Ok(sort_packed_u128(n, &key_cols, &shifts));
    }

    let k = keys.len();
    let mut table = vec![0u64; n * k];
    for (j, &(col, desc)) in key_cols.iter().enumerate() {
        let flip = if desc { u64::MAX } else { 0 };
        table
            .par_chunks_mut(k)
            .enumerate()
            .for_each(|(i, row)| row[j] = col.key_at(i) ^ flip);
    }
    let mut order: Vec<u64> = (0..n as u64).collect();
    order.par_sort_unstable_by(|&a, &b| {
        let (a, b) = (a as usize, b as usize);
        table[a * k..a * k + k]
            .cmp(&table[b * k..b * k + k])
            .then(a.cmp(&b))
    });
    Ok(order)
}

/// Write every trace of `file` into `sink`, ordered by `keys` (external sort).
///
/// The keys are scanned from the headers and sorted in RAM, which costs
/// `n_traces * (8 * keys + 8)` bytes and is charged to the budget. The trace
/// bytes then move by `opts.strategy` (see [`SortStrategy`]). With `External`, worker threads each
/// read a contiguous block of input traces, order it, and write it as a sorted
/// run into one temporary file. The merge then fills each output chunk from
/// every run at once: each run holds a contiguous slice of the chunk's ranks,
/// so all k slices are read in parallel and scattered into place. Live trace
/// buffers stay within the budget in both phases. Trace bytes are copied, never
/// decoded, and the temporary file is removed on success and on error.
pub fn resort<R: ReadAt, S: TraceSink + Send>(
    file: &File<R>,
    keys: &[SortKey],
    opts: &ResortOptions,
    sink: &mut S,
) -> Result<SortReport> {
    let n = file.layout().n_traces as usize;
    let index_bytes = n as u128 * (8 * keys.len() as u128 + 8);
    opts.budget.check(index_bytes, "the sort key table")?;
    let data_budget = opts.budget.get() - index_bytes as u64;
    let _ra = file.readahead();
    let order = sort_order(file, keys)?;
    let mut spec = OutputSpec::from_file(file)?;
    spec.n_traces = Some(n as u64);
    if let Some(code) = opts.sorting_code {
        spec.set_sorting_code(code);
    }
    let stride = spec.trace_len();
    let hl = spec.trace_header_len;
    let already_sorted = if n < 16_384 {
        order.iter().enumerate().all(|(i, &t)| i as u64 == t)
    } else {
        order.par_iter().enumerate().all(|(i, &t)| i as u64 == t)
    };
    let data_bytes = n as u128 * stride as u128;
    let fits = 2 * data_bytes <= u128::from(data_budget);
    let strategy = match opts.strategy {
        SortStrategy::Auto if already_sorted => SortStrategy::Gather,
        SortStrategy::Auto if fits => SortStrategy::InMemory,
        SortStrategy::Auto if rotational(file.path()) == Some(false) => SortStrategy::Gather,
        SortStrategy::Auto => SortStrategy::External,
        s => s,
    };
    if strategy == SortStrategy::InMemory && !fits {
        return Err(over_budget(
            2 * data_bytes,
            data_budget,
            "an in-memory resort",
        ));
    }
    sink.begin(&spec)?;
    let mut report = SortReport {
        already_sorted,
        strategy,
        ..SortReport::default()
    };
    let layout = file.layout();
    if already_sorted && n > 0 && stride > 0 {
        let per = stream_chunk_traces(Budget::bytes(data_budget), stride);
        if let Some(all) = file.reader().as_bytes() {
            let start = usize::try_from(layout.data_start)
                .map_err(|_| invalid("data offset does not fit"))?;
            let total_bytes = n
                .checked_mul(stride)
                .ok_or_else(|| invalid("trace data size overflows"))?;
            let end = start
                .checked_add(total_bytes)
                .ok_or_else(|| invalid("trace data range overflows"))?;
            let data = all.get(start..end).ok_or_else(eof_err)?;
            for block in data.chunks(per * stride) {
                sink.write_block(block, stride, hl)?;
            }
        } else {
            stream_chunks(n, per, stride, hl, sink, |first, buf| {
                file.reader()
                    .read_at(layout.trace_offset(first as u64), buf)
            })?;
        }
    } else {
        match strategy {
            SortStrategy::External if !already_sorted => {
                let dir = opts.tmp_dir.clone().unwrap_or_else(std::env::temp_dir);
                let (runs, spilled) = external(file, order, stride, hl, data_budget, &dir, sink)?;
                report.runs = runs;
                report.spilled_bytes = spilled;
            }
            SortStrategy::InMemory => {
                if let Some(all_bytes) = file.reader().as_bytes() {
                    let budget = Budget::bytes(data_budget);
                    gather_from_bytes(
                        all_bytes,
                        layout.data_start,
                        &order,
                        stride,
                        hl,
                        budget,
                        sink,
                    )?;
                } else {
                    let mut all = vec![0u8; data_bytes as usize];
                    let per = n.div_ceil(rayon::current_num_threads()).max(1);
                    all.par_chunks_mut(per * stride)
                        .enumerate()
                        .try_for_each(|(c, buf)| {
                            file.reader()
                                .read_at(layout.trace_offset((c * per) as u64), buf)
                        })?;
                    let budget = Budget::bytes(data_budget - data_bytes as u64);
                    stream(n, stride, hl, budget, sink, |j, out| {
                        let t = order[j] as usize;
                        out.copy_from_slice(&all[t * stride..(t + 1) * stride]);
                        Ok(())
                    })?;
                }
            }
            _ => {
                let budget = Budget::bytes(data_budget);
                if let Some(all_bytes) = file.reader().as_bytes() {
                    gather_from_bytes(
                        all_bytes,
                        layout.data_start,
                        &order,
                        stride,
                        hl,
                        budget,
                        sink,
                    )?;
                } else {
                    let per = stream_chunk_traces(budget, stride);
                    stream_chunks(n, per, stride, hl, sink, |first, buf| {
                        let count = buf.len() / stride;
                        let slice = &order[first..first + count];
                        let mut runs: Vec<(u64, usize, usize)> = Vec::new();
                        let mut i = 0usize;
                        while i < count {
                            let t0 = slice[i];
                            let mut end = i + 1;
                            while end < count && slice[end] == t0 + (end - i) as u64 {
                                end += 1;
                            }
                            runs.push((t0, i, end - i));
                            i = end;
                        }
                        if runs.len() <= 4 {
                            for (t0, dst_i, len) in runs {
                                file.reader().read_at(
                                    layout.trace_offset(t0),
                                    &mut buf[dst_i * stride..(dst_i + len) * stride],
                                )?;
                            }
                            Ok(())
                        } else {
                            let mut slices: Vec<(u64, &mut [u8])> = Vec::with_capacity(runs.len());
                            let mut rest = buf;
                            for (t0, _, len) in runs {
                                let (head, tail) = rest.split_at_mut(len * stride);
                                slices.push((t0, head));
                                rest = tail;
                            }
                            slices.into_par_iter().try_for_each(|(t0, dst)| {
                                file.reader().read_at(layout.trace_offset(t0), dst)
                            })
                        }
                    })?;
                }
            }
        }
    }
    sink.finish()?;
    Ok(report)
}

/// Gather traces in `order` directly from a mapped/in-memory slice, coalescing
/// contiguous runs into single `copy_from_slice` calls.
fn gather_from_bytes<S: TraceSink + Send>(
    all: &[u8],
    data_start: u64,
    order: &[u64],
    stride: usize,
    hl: usize,
    budget: Budget,
    sink: &mut S,
) -> Result<()> {
    let n = order.len();
    if n == 0 || stride == 0 {
        return Ok(());
    }
    let per = stream_chunk_traces(budget, stride);
    let sub = (65_536 / stride.max(1)).max(1);
    let base = usize::try_from(data_start).map_err(|_| invalid("data offset does not fit"))?;
    stream_chunks(n, per, stride, hl, sink, |first, buf| {
        let copy_sub = |start_i: usize, sub_buf: &mut [u8]| -> Result<()> {
            let count = sub_buf.len() / stride;
            let ord = &order[start_i..start_i + count];
            let mut i = 0usize;
            while i < count {
                let t0 = ord[i];
                let mut end = i + 1;
                while end < count && ord[end] == t0 + (end - i) as u64 {
                    end += 1;
                }
                let run_bytes = (end - i) * stride;
                let src_lo = base
                    .checked_add((t0 as usize).checked_mul(stride).ok_or_else(eof_err)?)
                    .ok_or_else(eof_err)?;
                let src_hi = src_lo.checked_add(run_bytes).ok_or_else(eof_err)?;
                let src = all.get(src_lo..src_hi).ok_or_else(eof_err)?;
                sub_buf[i * stride..i * stride + run_bytes].copy_from_slice(src);
                i = end;
            }
            Ok(())
        };
        let count = buf.len() / stride;
        if count <= sub {
            copy_sub(first, buf)
        } else {
            buf.par_chunks_mut(sub * stride)
                .enumerate()
                .map(|(idx, sub_buf)| copy_sub(first + idx * sub, sub_buf))
                .find_first(Result::is_err)
                .unwrap_or(Ok(()))
        }
    })
}

/// Whether `path` is on a rotating disk, from Linux `/proc/self/mountinfo`
/// and sysfs. `None` when unknown: not Linux, no path, or a source that is not
/// a block device.
fn rotational(path: &Path) -> Option<bool> {
    let path = fs::canonicalize(path).ok()?;
    let info = fs::read_to_string("/proc/self/mountinfo").ok()?;
    let mut best: Option<(usize, &str)> = None;
    for line in info.lines() {
        let (Some(mount), Some((_, tail))) = (line.split(' ').nth(4), line.split_once(" - "))
        else {
            continue;
        };
        let Some(source) = tail.split(' ').nth(1) else {
            continue;
        };
        if path.starts_with(mount) && best.is_none_or(|(len, _)| mount.len() >= len) {
            best = Some((mount.len(), source));
        }
    }
    let device = fs::canonicalize(best?.1).ok()?;
    let block = Path::new("/sys/class/block").join(device.file_name()?);
    [
        block.join("queue/rotational"),
        block.join("../queue/rotational"),
    ]
    .iter()
    .find_map(|q| fs::read_to_string(q).ok())
    .map(|flag| flag.trim() == "1")
}

/// A temporary file removed when dropped.
struct RunFile {
    path: PathBuf,
    file: FsFile,
}

impl RunFile {
    fn create(dir: &Path) -> Result<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let name = format!(
            "segyrs-resort-{}-{nanos}-{}.runs",
            std::process::id(),
            NEXT.fetch_add(1, AtomicOrdering::Relaxed)
        );
        let path = dir.join(name);
        let file = FsOpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)?;
        Ok(Self { path, file })
    }
}

impl Drop for RunFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

fn external<R: ReadAt, S: TraceSink + Send>(
    file: &File<R>,
    order: Vec<u64>,
    stride: usize,
    hl: usize,
    budget: u64,
    dir: &Path,
    sink: &mut S,
) -> Result<(usize, u64)> {
    let n = order.len();
    // rank[t] is the output position of input trace t. The order is dropped
    // once the ranks exist, so the index stays within what the budget was charged.
    let mut rank = vec![0u64; n];
    for (j, &t) in order.iter().enumerate() {
        rank[t as usize] = j as u64;
    }
    drop(order);

    // Run generation. Each concurrent task holds its input block, the sorted
    // copy, and 16 bytes of ordering per trace.
    let per_trace = 2 * stride as u64 + 16;
    if budget < per_trace {
        return Err(over_budget(
            per_trace.into(),
            budget,
            "one trace of the sort",
        ));
    }
    let threads = rayon::current_num_threads() as u64;
    let tasks = (budget / per_trace).clamp(1, threads.max(1));
    let block = ((budget / tasks) / per_trace).max(1) as usize;
    let runs = n.div_ceil(block);
    let tmp = RunFile::create(dir)?;
    tmp.file.set_len(n as u64 * stride as u64)?;
    let mut blocks: Vec<(usize, &mut [u64])> = rank.chunks_mut(block).enumerate().collect();
    let layout = file.layout();
    let all = file.reader().as_bytes();
    #[derive(Default)]
    struct WaveBuf {
        input: Vec<u8>,
        sorted: Vec<u8>,
        local: Vec<(u64, u32)>,
    }
    let active_tasks = (tasks as usize).min(blocks.len());
    let mut wave_bufs: Vec<WaveBuf> = (0..active_tasks).map(|_| WaveBuf::default()).collect();
    for wave in blocks.chunks_mut(tasks as usize) {
        let wave_len = wave.len();
        wave.par_iter_mut()
            .zip(wave_bufs[..wave_len].par_iter_mut())
            .try_for_each(|((r, ranks), wb)| -> Result<()> {
                let a = *r * block;
                let len = ranks.len();
                let bytes = len * stride;
                let src: &[u8] = if let Some(all) = all {
                    let lo = usize::try_from(layout.trace_offset(a as u64))
                        .map_err(|_| invalid("offset does not fit"))?;
                    let hi = lo.checked_add(bytes).ok_or_else(eof_err)?;
                    all.get(lo..hi).ok_or_else(eof_err)?
                } else {
                    wb.input.resize(bytes, 0);
                    file.reader()
                        .read_at(layout.trace_offset(a as u64), &mut wb.input[..bytes])?;
                    &wb.input[..bytes]
                };
                wb.local.clear();
                wb.local
                    .extend(ranks.iter().enumerate().map(|(i, &rk)| (rk, i as u32)));
                wb.local.sort_unstable();
                wb.sorted.resize(bytes, 0);
                for (j, &(rk, i)) in wb.local.iter().enumerate() {
                    let i = i as usize;
                    wb.sorted[j * stride..(j + 1) * stride]
                        .copy_from_slice(&src[i * stride..(i + 1) * stride]);
                    ranks[j] = rk;
                }
                tmp.file
                    .write_all_at(&wb.sorted[..bytes], (a * stride) as u64)?;
                Ok(())
            })?;
    }
    drop(wave_bufs);
    drop(blocks);

    // Merge. Three chunk buffers are live: the chunk the sink is writing, the
    // staging buffer the runs are read into, and the chunk being assembled.
    let chunk = ((budget / (3 * stride as u64 + 16)) as usize).clamp(1, n);
    let run_ranks: Vec<&[u64]> = rank.chunks(block).collect();
    let mut cursor = vec![0usize; runs];
    let mut staging = vec![0u8; chunk * stride];
    let mut pos = vec![0usize; chunk];
    stream_chunks(n, chunk, stride, hl, sink, |r0, out| {
        let count = out.len() / stride;
        let r1 = r0 + count;
        // Slice of each run that holds ranks r0..r1.
        let mut segs = Vec::with_capacity(runs);
        let mut at = 0usize;
        for (r, ranks) in run_ranks.iter().enumerate() {
            let lo = cursor[r];
            let hi = lo + ranks[lo..].partition_point(|&x| (x as usize) < r1);
            for (i, &rk) in ranks[lo..hi].iter().enumerate() {
                pos[rk as usize - r0] = at + i;
            }
            if hi > lo {
                segs.push((r * block + lo, hi - lo));
            }
            at += hi - lo;
            cursor[r] = hi;
        }
        let mut parts: Vec<(usize, &mut [u8])> = Vec::with_capacity(segs.len());
        let mut rest = &mut staging[..count * stride];
        for &(first, len) in &segs {
            let (head, tail) = rest.split_at_mut(len * stride);
            parts.push((first, head));
            rest = tail;
        }
        parts
            .into_par_iter()
            .try_for_each(|(first, buf)| tmp.file.read_exact_at(buf, (first * stride) as u64))?;
        let staged = &staging[..count * stride];
        let pos = &pos[..count];
        out.par_chunks_mut(stride)
            .zip(pos.par_iter())
            .for_each(|(dst, &p)| dst.copy_from_slice(&staged[p * stride..(p + 1) * stride]));
        Ok(())
    })?;
    Ok((runs, n as u64 * stride as u64))
}
