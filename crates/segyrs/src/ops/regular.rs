use rayon::prelude::*;

use crate::endian::{self, Endian};
use crate::error::{Error, Result};
use crate::file::{File, ReadAt};
use crate::geometry::apply_scalar;
use crate::ops::{
    borrow_window, check_traces, encode_value, eof_err, invalid, odd_pairwise, stream_chunk_traces,
    stream_chunks, Budget, OutputSpec, Round, TraceSink,
};
use crate::sample::{self, Samples, SamplesMut};

/// Labels of the dense grid. Inline and crossline run from their minimum to
/// their maximum by the largest step that divides every gap. Offsets are the
/// distinct values present.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RegularAxes {
    pub inlines: Vec<i32>,
    pub crosslines: Vec<i32>,
    pub offsets: Vec<i32>,
}

impl RegularAxes {
    pub fn cells(&self) -> usize {
        self.inlines
            .len()
            .saturating_mul(self.crosslines.len())
            .saturating_mul(self.offsets.len())
    }

    /// inline, crossline, offset when there is more than one, then samples.
    pub fn shape(&self, ns: usize) -> Vec<usize> {
        let mut shape = vec![self.inlines.len(), self.crosslines.len()];
        if self.offsets.len() > 1 {
            shape.push(self.offsets.len());
        }
        shape.push(ns);
        shape
    }
}

/// A dense cube built on request (X-15, X-17).
///
/// `samples` is C-ordered over `shape`. `mask` has one flag per grid cell
/// (every dim but the samples). It is false where no trace exists, and those
/// cells hold the fill value.
#[derive(Clone, Debug)]
pub struct Regular {
    pub axes: RegularAxes,
    pub shape: Vec<usize>,
    pub samples: Samples,
    pub mask: Vec<bool>,
}

struct Axis {
    min: i64,
    step: i64,
    len: u64,
}

impl Axis {
    fn empty() -> Self {
        Self {
            min: 0,
            step: 1,
            len: 0,
        }
    }

    fn max_label(&self) -> i64 {
        if self.len == 0 {
            self.min
        } else {
            self.min + (self.len - 1) as i64 * self.step
        }
    }

    #[inline]
    fn index(&self, v: i32) -> u64 {
        let d = (i64::from(v) - self.min) as u64;
        if self.step == 1 {
            d
        } else {
            d / self.step as u64
        }
    }

    fn labels(&self) -> Vec<i32> {
        (0..self.len as i64)
            .map(|i| (self.min + i * self.step) as i32)
            .collect()
    }
}

#[inline]
fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// Stack-buffered set of distinct offsets (up to 64 without heap allocation),
/// spilling to a periodically deduplicated `Vec<i32>` only for >64 offsets.
struct OffsetSet {
    small: [i32; 64],
    small_len: usize,
    overflow: Vec<i32>,
    last: Option<i32>,
}

impl OffsetSet {
    fn new() -> Self {
        Self {
            small: [0; 64],
            small_len: 0,
            overflow: Vec::new(),
            last: None,
        }
    }

    #[inline]
    fn insert(&mut self, v: i32) {
        if self.last == Some(v) {
            return;
        }
        self.last = Some(v);
        if self.overflow.is_empty() {
            match self.small[..self.small_len].binary_search(&v) {
                Ok(_) => {}
                Err(pos) => {
                    if self.small_len < 64 {
                        self.small.copy_within(pos..self.small_len, pos + 1);
                        self.small[pos] = v;
                        self.small_len += 1;
                    } else {
                        self.overflow.reserve(128);
                        self.overflow.extend_from_slice(&self.small);
                        self.overflow.push(v);
                    }
                }
            }
        } else {
            self.overflow.push(v);
            if self.overflow.len() >= 8192 {
                self.overflow.sort_unstable();
                self.overflow.dedup();
            }
        }
    }

    fn merge(&mut self, mut other: Self) {
        if self.overflow.is_empty() && other.overflow.is_empty() {
            for &v in &other.small[..other.small_len] {
                self.insert(v);
            }
            return;
        }
        if self.overflow.is_empty() {
            self.overflow
                .extend_from_slice(&self.small[..self.small_len]);
        }
        if other.overflow.is_empty() {
            self.overflow
                .extend_from_slice(&other.small[..other.small_len]);
        } else {
            self.overflow.append(&mut other.overflow);
        }
        self.overflow.sort_unstable();
        self.overflow.dedup();
    }

    fn into_sorted_vec(mut self) -> Vec<i32> {
        if self.overflow.is_empty() {
            self.small[..self.small_len].to_vec()
        } else {
            self.overflow.sort_unstable();
            self.overflow.dedup();
            self.overflow
        }
    }
}

struct AxesAcc {
    il_min: i64,
    il_max: i64,
    il_gcd: u64,
    xl_min: i64,
    xl_max: i64,
    xl_gcd: u64,
    offsets: OffsetSet,
}

impl AxesAcc {
    fn merge(&mut self, other: Self) {
        self.il_min = self.il_min.min(other.il_min);
        self.il_max = self.il_max.max(other.il_max);
        if self.il_gcd != 1 {
            self.il_gcd = gcd(self.il_gcd, other.il_gcd);
        }
        self.xl_min = self.xl_min.min(other.xl_min);
        self.xl_max = self.xl_max.max(other.xl_max);
        if self.xl_gcd != 1 {
            self.xl_gcd = gcd(self.xl_gcd, other.xl_gcd);
        }
        self.offsets.merge(other.offsets);
    }
}

/// Fused single-pass scan for inline axis, crossline axis, and distinct offsets.
fn scan_axes<R: ReadAt>(file: &File<R>, traces: &[u64]) -> (Axis, Axis, Vec<i32>) {
    if traces.is_empty() {
        return (Axis::empty(), Axis::empty(), Vec::new());
    }
    let (ils, xls, offs) = (file.inline(), file.crossline(), file.offset());
    let t0 = traces[0] as usize;
    let il0 = i64::from(ils[t0]);
    let xl0 = i64::from(xls[t0]);

    let scan_chunk = |chunk: &[u64]| -> AxesAcc {
        let mut il_min = i64::MAX;
        let mut il_max = i64::MIN;
        let mut il_gcd = 0u64;
        let mut xl_min = i64::MAX;
        let mut xl_max = i64::MIN;
        let mut xl_gcd = 0u64;
        let mut offsets = OffsetSet::new();
        for &t in chunk {
            let i = t as usize;
            let il = i64::from(ils[i]);
            if il < il_min {
                il_min = il;
            }
            if il > il_max {
                il_max = il;
            }
            if il_gcd != 1 {
                il_gcd = gcd(il_gcd, il.abs_diff(il0));
            }
            let xl = i64::from(xls[i]);
            if xl < xl_min {
                xl_min = xl;
            }
            if xl > xl_max {
                xl_max = xl;
            }
            if xl_gcd != 1 {
                xl_gcd = gcd(xl_gcd, xl.abs_diff(xl0));
            }
            offsets.insert(offs[i]);
        }
        AxesAcc {
            il_min,
            il_max,
            il_gcd,
            xl_min,
            xl_max,
            xl_gcd,
            offsets,
        }
    };

    const CHUNK: usize = 16_384;
    let total = if traces.len() < CHUNK {
        scan_chunk(traces)
    } else {
        let parts: Vec<AxesAcc> = traces.par_chunks(CHUNK).map(scan_chunk).collect();
        let mut it = parts.into_iter();
        let mut acc = it.next().expect("non-empty traces");
        for p in it {
            acc.merge(p);
        }
        acc
    };

    let il_step = total.il_gcd.max(1) as i64;
    let xl_step = total.xl_gcd.max(1) as i64;
    let il = Axis {
        min: total.il_min,
        step: il_step,
        len: ((total.il_max - total.il_min) / il_step + 1) as u64,
    };
    let xl = Axis {
        min: total.xl_min,
        step: xl_step,
        len: ((total.xl_max - total.xl_min) / xl_step + 1) as u64,
    };
    (il, xl, total.offsets.into_sorted_vec())
}

struct Plan {
    axes: RegularAxes,
    /// `(cell, trace)` ascending by cell.
    placed: Vec<(u64, u64)>,
}

/// Dense grid labels of `traces`, without building anything dense.
pub fn regular_axes<R: ReadAt>(file: &File<R>, traces: &[u64]) -> Result<RegularAxes> {
    check_traces(file, traces)?;
    let (il, xl, offsets) = scan_axes(file, traces);
    Ok(RegularAxes {
        inlines: il.labels(),
        crosslines: xl.labels(),
        offsets,
    })
}

fn grid_overflow(il: &Axis, xl: &Axis, n_traces: u64) -> Error {
    Error::Geometry {
        min: il.min.min(xl.min),
        max: il.max_label().max(xl.max_label()),
        n_traces,
    }
}

/// Check `cells * per_cell + index` against the budget before allocating the
/// labels, then place every trace in its cell.
fn plan<R: ReadAt>(
    file: &File<R>,
    traces: &[u64],
    per_cell: u128,
    budget: Budget,
) -> Result<(Plan, u64)> {
    check_traces(file, traces)?;
    if traces.is_empty() {
        return Ok((
            Plan {
                axes: RegularAxes {
                    inlines: Vec::new(),
                    crosslines: Vec::new(),
                    offsets: Vec::new(),
                },
                placed: Vec::new(),
            },
            budget.get(),
        ));
    }
    let (il, xl, offsets) = scan_axes(file, traces);
    let n_off = offsets.len() as u128;
    let cells = u128::from(il.len)
        .checked_mul(u128::from(xl.len))
        .and_then(|v| v.checked_mul(n_off))
        .ok_or_else(|| grid_overflow(&il, &xl, traces.len() as u64))?;
    let labels = u128::from(il.len)
        .checked_add(u128::from(xl.len))
        .and_then(|v| v.checked_mul(4));
    let trace_bytes = (traces.len() as u128).checked_mul(16);
    let need = cells
        .checked_mul(per_cell)
        .and_then(|g| trace_bytes.and_then(|t| g.checked_add(t)))
        .and_then(|gt| labels.and_then(|l| gt.checked_add(l)));
    let need = match need {
        Some(need) => {
            budget.check(need, "the dense grid")?;
            need
        }
        None => {
            budget.check(u128::MAX, "the dense grid")?;
            unreachable!("u128::MAX always exceeds u64 budget");
        }
    };
    if usize::try_from(cells).is_err()
        || u64::try_from(cells).is_err()
        || usize::try_from(il.len).is_err()
        || usize::try_from(xl.len).is_err()
    {
        return Err(grid_overflow(&il, &xl, traces.len() as u64));
    }
    let axes = RegularAxes {
        inlines: il.labels(),
        crosslines: xl.labels(),
        offsets,
    };
    let (ils, xls, offs) = (file.inline(), file.crossline(), file.offset());
    let n_xl = xl.len;
    let n_off_u64 = n_off as u64;
    let map_trace = |&t: &u64| -> (u64, u64) {
        let i = t as usize;
        let il_i = il.index(ils[i]);
        let xl_i = xl.index(xls[i]);
        let cell = if n_off_u64 == 1 {
            il_i * n_xl + xl_i
        } else {
            let o = axes.offsets.binary_search(&offs[i]).unwrap_or(0) as u64;
            (il_i * n_xl + xl_i) * n_off_u64 + o
        };
        (cell, t)
    };
    let mut placed: Vec<(u64, u64)> = if traces.len() < 16_384 {
        traces.iter().map(map_trace).collect()
    } else {
        traces.par_iter().map(map_trace).collect()
    };
    let already_strict = if placed.len() < 16_384 {
        placed.windows(2).all(|w| w[0].0 < w[1].0)
    } else {
        placed.par_windows(2).all(|w| w[0].0 < w[1].0)
    };
    if !already_strict {
        if placed.len() < 8192 {
            placed.sort_unstable();
        } else {
            placed.par_sort_unstable();
        }
        let dup = if placed.len() < 16_384 {
            placed.windows(2).find(|w| w[0].0 == w[1].0)
        } else {
            placed.par_windows(2).find_first(|w| w[0].0 == w[1].0)
        };
        if let Some(pair) = dup {
            let t = pair[1].1 as usize;
            return Err(Error::DuplicateKey {
                inline: ils[t],
                crossline: xls[t],
            });
        }
    }
    Ok((Plan { axes, placed }, (budget.get() as u128 - need) as u64))
}

/// Build the dense cube of `traces` in RAM, with `fill` where no trace exists
/// (X-15, X-17).
///
/// The size is checked against `budget` before anything dense is allocated.
/// Over budget is `io::ErrorKind::OutOfMemory`. Every trace is decoded directly
/// into its destination cell in parallel.
pub fn to_regular<R: ReadAt>(
    file: &File<R>,
    traces: &[u64],
    fill: f64,
    budget: Budget,
) -> Result<Regular> {
    let ns = file.layout().n_samples as usize;
    let format = file.format();
    let probe = sample::empty_samples(format, 0);
    let dw = probe.elem_width();
    let per_cell = (ns * dw + 1) as u128;
    let _ra = file.readahead_for(traces.len());
    let (plan, _left) = plan(file, traces, per_cell, budget)?;
    let order = if odd_pairwise(file) {
        Endian::Big
    } else {
        file.endian()
    };
    let fill_bytes = encode_value(fill, format, order, Round::Nearest)?;
    let mut fill_sample = sample::empty_samples(format, 1);
    sample::decode_trace(
        &fill_bytes,
        format,
        order,
        file.gain(),
        0,
        1,
        &mut fill_sample,
    );
    let cells = plan.axes.cells();
    let total_samples = match cells.checked_mul(ns) {
        Some(n) => n,
        None => {
            budget.check(u128::MAX, "the dense grid")?;
            unreachable!("u128::MAX always exceeds u64 budget");
        }
    };
    let mut samples = sample::empty_samples(format, total_samples);
    let mut mask = vec![false; cells];
    if ns == 0 {
        for &(cell, _) in &plan.placed {
            mask[cell as usize] = true;
        }
    } else if cells > 0 {
        let gain = file.gain();
        let placed = &plan.placed;
        let chunk_cells = ((65_536 / (ns * dw).max(1)).max(1)).min(cells);

        macro_rules! fill_cube {
            ($dst_vec:expr, $var:ident, $fill_val:expr, $need_fill:expr) => {{
                let fill_val = $fill_val;
                let need_fill = $need_fill;
                let run_chunk = |scratch: &mut Vec<u8>,
                                 chunk_idx: usize,
                                 m_chunk: &mut [bool],
                                 s_chunk: &mut [_]|
                 -> Result<()> {
                    let c0 = chunk_idx * chunk_cells;
                    let len = m_chunk.len();
                    let mut k = placed.partition_point(|&(cell, _)| cell < c0 as u64);
                    if k + len <= placed.len()
                        && placed[k].0 == c0 as u64
                        && placed[k + len - 1].0 == (c0 + len - 1) as u64
                    {
                        m_chunk.fill(true);
                        for (i, dst) in s_chunk.chunks_exact_mut(ns).enumerate() {
                            let t = placed[k + i].1;
                            let (raw, ord) = borrow_window(file, t, 0, ns, scratch)?;
                            sample::decode_into(raw, format, ord, gain, SamplesMut::$var(dst));
                        }
                    } else {
                        for (i, (m, dst)) in m_chunk
                            .iter_mut()
                            .zip(s_chunk.chunks_exact_mut(ns))
                            .enumerate()
                        {
                            let cell = (c0 + i) as u64;
                            if k < placed.len() && placed[k].0 == cell {
                                let t = placed[k].1;
                                k += 1;
                                let (raw, ord) = borrow_window(file, t, 0, ns, scratch)?;
                                sample::decode_into(raw, format, ord, gain, SamplesMut::$var(dst));
                                *m = true;
                            } else if need_fill {
                                dst.fill(fill_val);
                            }
                        }
                    }
                    Ok(())
                };
                if cells <= chunk_cells {
                    let mut scratch = Vec::new();
                    run_chunk(&mut scratch, 0, &mut mask, $dst_vec)?;
                } else {
                    mask.par_chunks_mut(chunk_cells)
                        .zip($dst_vec.par_chunks_mut(chunk_cells * ns))
                        .enumerate()
                        .try_for_each_init(
                            Vec::new,
                            |scratch, (chunk_idx, (m_chunk, s_chunk))| {
                                run_chunk(scratch, chunk_idx, m_chunk, s_chunk)
                            },
                        )?;
                }
            }};
        }

        match (&mut samples, &fill_sample) {
            (Samples::I8(v), Samples::I8(f)) => fill_cube!(v, I8, f[0], f[0] != 0),
            (Samples::U8(v), Samples::U8(f)) => fill_cube!(v, U8, f[0], f[0] != 0),
            (Samples::I16(v), Samples::I16(f)) => fill_cube!(v, I16, f[0], f[0] != 0),
            (Samples::U16(v), Samples::U16(f)) => fill_cube!(v, U16, f[0], f[0] != 0),
            (Samples::I32(v), Samples::I32(f)) => fill_cube!(v, I32, f[0], f[0] != 0),
            (Samples::U32(v), Samples::U32(f)) => fill_cube!(v, U32, f[0], f[0] != 0),
            (Samples::I64(v), Samples::I64(f)) => fill_cube!(v, I64, f[0], f[0] != 0),
            (Samples::U64(v), Samples::U64(f)) => fill_cube!(v, U64, f[0], f[0] != 0),
            (Samples::F32(v), Samples::F32(f)) => fill_cube!(v, F32, f[0], f[0].to_bits() != 0),
            (Samples::F64(v), Samples::F64(f)) => fill_cube!(v, F64, f[0], f[0].to_bits() != 0),
            _ => unreachable!("fill_sample matches samples format"),
        }
    }
    Ok(Regular {
        shape: plan.axes.shape(ns),
        axes: plan.axes,
        samples,
        mask,
    })
}

/// What [`to_regular_stream`] wrote.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RegularReport {
    pub cells: u64,
    /// Cells with no trace, written as fill traces.
    pub filled: u64,
}

/// Stream the dense grid of `traces` into `sink` in inline, crossline, offset
/// order, one chunk at a time (X-17).
///
/// A cell with a trace gets that trace's bytes. An empty cell gets a dead
/// trace (trace id 2) whose samples are `fill`, whose line numbers and offset
/// are the cell's labels, and whose `cdp_x`, `cdp_y` are the least-squares
/// affine fit of the existing traces' coordinates on inline and crossline,
/// in the first trace's `scalco`. Delay, time scalar, coordinate units,
/// sample count, and interval are copied from the first trace. No more than
/// two chunks are ever live.
pub fn to_regular_stream<R: ReadAt, S: TraceSink + Send>(
    file: &File<R>,
    traces: &[u64],
    fill: f64,
    budget: Budget,
    sink: &mut S,
) -> Result<RegularReport> {
    let format = file.format();
    let fill_bytes = encode_value(fill, format, file.endian(), Round::Nearest)?;
    let _ra = file.readahead_for(traces.len());
    let (plan, left) = plan(file, traces, 0, budget)?;
    let mut spec = OutputSpec::from_file(file)?;
    let cells = plan.axes.cells();
    spec.n_traces = Some(cells as u64);
    let stride = spec.trace_len();
    let hl = spec.trace_header_len;
    let body_len = stride - hl;
    let zero_fill = fill_bytes.iter().all(|&b| b == 0);
    let fill_body = if zero_fill || body_len == 0 {
        Vec::new()
    } else {
        let mut fb = vec![0u8; body_len];
        for s in fb.chunks_exact_mut(fill_bytes.len()) {
            s.copy_from_slice(&fill_bytes);
        }
        fb
    };
    let synth = Synth::new(file, &plan)?;
    let (n_xl, n_off) = (plan.axes.crosslines.len(), plan.axes.offsets.len());
    let n_xl_off = n_xl * n_off;
    let layout = file.layout();
    let all = file.reader().as_bytes();
    let placed = &plan.placed;
    let per = stream_chunk_traces(Budget::bytes(left), stride);
    let sub = (65_536 / stride.max(1)).max(1);
    sink.begin(&spec)?;
    stream_chunks(cells, per, stride, hl, sink, |first, buf| {
        let copy_present = |t: u64, out: &mut [u8]| -> Result<()> {
            let off = layout.trace_offset(t);
            if let Some(all) = all {
                let lo = usize::try_from(off).map_err(|_| invalid("offset does not fit"))?;
                let hi = lo
                    .checked_add(stride)
                    .ok_or_else(|| invalid("read range overflows"))?;
                let src = all.get(lo..hi).ok_or_else(eof_err)?;
                out.copy_from_slice(src);
                Ok(())
            } else {
                file.reader().read_at(off, out)
            }
        };
        let fill_sub = |c0: usize, sub_buf: &mut [u8]| -> Result<()> {
            let len = sub_buf.len() / stride;
            let mut k = placed.partition_point(|&(cell, _)| cell < c0 as u64);
            if k + len <= placed.len()
                && placed[k].0 == c0 as u64
                && placed[k + len - 1].0 == (c0 + len - 1) as u64
            {
                for (i, out) in sub_buf.chunks_exact_mut(stride).enumerate() {
                    copy_present(placed[k + i].1, out)?;
                }
            } else {
                for (i, out) in sub_buf.chunks_exact_mut(stride).enumerate() {
                    let c = c0 + i;
                    if k < placed.len() && placed[k].0 == c as u64 {
                        let t = placed[k].1;
                        k += 1;
                        copy_present(t, out)?;
                    } else {
                        let il = plan.axes.inlines[c / n_xl_off];
                        let xl = plan.axes.crosslines[(c / n_off) % n_xl];
                        let off = plan.axes.offsets[c % n_off];
                        synth.header(il, xl, off, &mut out[..hl]);
                        if zero_fill {
                            out[hl..].fill(0);
                        } else {
                            out[hl..].copy_from_slice(&fill_body);
                        }
                    }
                }
            }
            Ok(())
        };
        let count = buf.len() / stride;
        if count <= sub {
            fill_sub(first, buf)
        } else {
            buf.par_chunks_mut(sub * stride)
                .enumerate()
                .map(|(idx, sub_buf)| fill_sub(first + idx * sub, sub_buf))
                .find_first(Result::is_err)
                .unwrap_or(Ok(()))
        }
    })?;
    sink.finish()?;
    Ok(RegularReport {
        cells: cells as u64,
        filled: (cells - plan.placed.len()) as u64,
    })
}

/// Header of a fill trace.
struct Synth {
    template: Vec<u8>,
    endian: Endian,
    bytes: (usize, usize, usize),
    x: [f64; 3],
    y: [f64; 3],
    inv_unit: f64,
}

#[derive(Clone, Copy)]
struct AffineMoments {
    n: f64,
    mu: f64,
    mv: f64,
    mx: f64,
    my: f64,
    uu: f64,
    vv: f64,
    uv: f64,
    ux: f64,
    vx: f64,
    uy: f64,
    vy: f64,
}

impl AffineMoments {
    fn empty() -> Self {
        Self {
            n: 0.0,
            mu: 0.0,
            mv: 0.0,
            mx: 0.0,
            my: 0.0,
            uu: 0.0,
            vv: 0.0,
            uv: 0.0,
            ux: 0.0,
            vx: 0.0,
            uy: 0.0,
            vy: 0.0,
        }
    }

    fn merge(&mut self, other: Self) {
        if other.n == 0.0 {
            return;
        }
        if self.n == 0.0 {
            *self = other;
            return;
        }
        let n = self.n + other.n;
        let du = other.mu - self.mu;
        let dv = other.mv - self.mv;
        let dx = other.mx - self.mx;
        let dy = other.my - self.my;
        let frac = other.n / n;
        let w = self.n * frac;
        self.mu += du * frac;
        self.mv += dv * frac;
        self.mx += dx * frac;
        self.my += dy * frac;
        self.uu += other.uu + du * du * w;
        self.vv += other.vv + dv * dv * w;
        self.uv += other.uv + du * dv * w;
        self.ux += other.ux + du * dx * w;
        self.vx += other.vx + dv * dx * w;
        self.uy += other.uy + du * dy * w;
        self.vy += other.vy + dv * dy * w;
        self.n = n;
    }

    fn solve(self) -> ([f64; 3], [f64; 3]) {
        if self.n == 0.0 {
            return ([0.0; 3], [0.0; 3]);
        }
        let solve_one = |mw: f64, uw: f64, vw: f64| -> [f64; 3] {
            let det = self.uu * self.vv - self.uv * self.uv;
            let (b, c) = if det > 1e-9 * self.uu * self.vv && det > 0.0 {
                (
                    (uw * self.vv - vw * self.uv) / det,
                    (vw * self.uu - uw * self.uv) / det,
                )
            } else if self.uu > 0.0 {
                (uw / self.uu, 0.0)
            } else if self.vv > 0.0 {
                (0.0, vw / self.vv)
            } else {
                (0.0, 0.0)
            };
            [mw - b * self.mu - c * self.mv, b, c]
        };
        (
            solve_one(self.mx, self.ux, self.vx),
            solve_one(self.my, self.uy, self.vy),
        )
    }
}

/// Fused single-pass affine fit of both `cdp_x` and `cdp_y` over `placed`
/// using shifted chunk moments and deterministic Chan/Pébay pairwise merge.
fn fit_xy(
    placed: &[(u64, u64)],
    il: &[i32],
    xl: &[i32],
    sc: &[i16],
    cx: &[i32],
    cy: &[i32],
) -> ([f64; 3], [f64; 3]) {
    if placed.is_empty() {
        return ([0.0; 3], [0.0; 3]);
    }
    let chunk_moments = |chunk: &[(u64, u64)]| -> AffineMoments {
        let t0 = chunk[0].1 as usize;
        let u0 = f64::from(il[t0]);
        let v0 = f64::from(xl[t0]);
        let x0 = apply_scalar(cx[t0], sc[t0]);
        let y0 = apply_scalar(cy[t0], sc[t0]);
        let (mut su, mut sv, mut sx, mut sy) = (0.0, 0.0, 0.0, 0.0);
        let (mut uu, mut vv, mut uv) = (0.0, 0.0, 0.0);
        let (mut ux, mut vx, mut uy, mut vy) = (0.0, 0.0, 0.0, 0.0);
        for &(_, tr) in chunk {
            let t = tr as usize;
            let du = f64::from(il[t]) - u0;
            let dv = f64::from(xl[t]) - v0;
            let s = sc[t];
            let dx = apply_scalar(cx[t], s) - x0;
            let dy = apply_scalar(cy[t], s) - y0;
            su += du;
            sv += dv;
            sx += dx;
            sy += dy;
            uu += du * du;
            vv += dv * dv;
            uv += du * dv;
            ux += du * dx;
            vx += dv * dx;
            uy += du * dy;
            vy += dv * dy;
        }
        let n = chunk.len() as f64;
        let inv_n = 1.0 / n;
        let dmu = su * inv_n;
        let dmv = sv * inv_n;
        let dmx = sx * inv_n;
        let dmy = sy * inv_n;
        AffineMoments {
            n,
            mu: u0 + dmu,
            mv: v0 + dmv,
            mx: x0 + dmx,
            my: y0 + dmy,
            uu: (uu - su * dmu).max(0.0),
            vv: (vv - sv * dmv).max(0.0),
            uv: uv - su * dmv,
            ux: ux - su * dmx,
            vx: vx - sv * dmx,
            uy: uy - su * dmy,
            vy: vy - sv * dmy,
        }
    };
    const CHUNK: usize = 4096;
    let total = if placed.len() <= CHUNK {
        chunk_moments(placed)
    } else {
        let parts: Vec<AffineMoments> = placed.par_chunks(CHUNK).map(chunk_moments).collect();
        let mut acc = AffineMoments::empty();
        for p in parts {
            acc.merge(p);
        }
        acc
    };
    total.solve()
}

impl Synth {
    fn new<R: ReadAt>(file: &File<R>, plan: &Plan) -> Result<Self> {
        let endian = file.endian();
        let layout = file.layout();
        let hl = layout.header_len();
        let mut template = vec![0u8; hl];
        let mut scalco = 1i16;
        if let Some(&(_, first)) = plan.placed.first() {
            let mut head = vec![0u8; hl];
            file.reader()
                .read_at(layout.trace_offset(first), &mut head)?;
            // delay, time scalar, coordinate units, scalco, ns, interval
            for (off, len) in [(108, 2), (214, 2), (88, 2), (70, 2), (114, 2), (116, 2)] {
                template[off..off + len].copy_from_slice(&head[off..off + len]);
            }
            scalco = endian::i16_at(&head, 70, endian);
        }
        endian::put_i16(&mut template, 28, 2, endian);
        let g = file.geometry();
        let (x, y) = fit_xy(
            &plan.placed,
            file.inline(),
            file.crossline(),
            file.scalco(),
            file.cdp_x(),
            file.cdp_y(),
        );
        Ok(Self {
            template,
            endian,
            bytes: (
                usize::from(g.inline_byte - 1),
                usize::from(g.crossline_byte - 1),
                usize::from(g.offset_byte - 1),
            ),
            x,
            y,
            inv_unit: 1.0 / apply_scalar(1, scalco),
        })
    }

    fn header(&self, il: i32, xl: i32, off: i32, out: &mut [u8]) {
        out.copy_from_slice(&self.template);
        endian::put_i32(out, self.bytes.0, il, self.endian);
        endian::put_i32(out, self.bytes.1, xl, self.endian);
        endian::put_i32(out, self.bytes.2, off, self.endian);
        let at = |p: &[f64; 3]| {
            let v = p[0] + p[1] * f64::from(il) + p[2] * f64::from(xl);
            (v * self.inv_unit)
                .round()
                .clamp(i32::MIN as f64, i32::MAX as f64) as i32
        };
        endian::put_i32(out, 180, at(&self.x), self.endian);
        endian::put_i32(out, 184, at(&self.y), self.endian);
    }
}
