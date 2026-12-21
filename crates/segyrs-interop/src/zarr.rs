//! Opt-in Zarr v3 export of a SEG-Y file, and a small reader for what it writes.
//!
//! The store is a group with these arrays:
//!
//! - `data`: samples, dims `(inline, crossline[, offset], time|depth)` for a file
//!   with a grid, else `(trace, time|depth)`. The dtype is the decoded sample
//!   type (IBM float becomes float32, int16 stays int16).
//! - `trace_mask`: bool, true where a trace exists.
//! - `inline`, `crossline`, `offset` (grid) or `trace` (no grid), and `time` or
//!   `depth`: 1D coordinates.
//! - `cdp_x`, `cdp_y`: float64 coordinates with the header scalar applied.
//!
//! Default `data` chunks follow on-disk order (X-14): whole traces along the
//! vertical axis, grouped along the fastest on-disk grid axis up to
//! `target_chunk_bytes`. Other chunk shapes only when `chunks` is passed.
//!
//! A chunk with no trace is not written. Zarr reads a missing chunk as the fill
//! value, and `trace_mask` is false there (X-34). The fill is 0 and no
//! `_FillValue`, `scale_factor` or `add_offset` attribute is written, so no
//! reader masks or rescales real samples (the X-06 lesson).
//!
//! Only the v3 core is used: the `regular` chunk grid, the `default` chunk key
//! encoding with `/`, and the `bytes` codec, little endian, with no compressor.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::io::{self, ErrorKind, Read as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::RwLock;

use rayon::prelude::*;
use segyrs::{
    apply_scalar, decode_into, Axis, Endian, Error, File, Gain, Geometry, GeometryKind, ReadAt,
    Result, SampleFormat, SamplesMut,
};
use serde_json::{json, Value};

const TRACE_HEADER_BYTES: u64 = 240;
const NO_TRACE: u64 = u64::MAX;

/// Where the store's keys go. Keys use `/` separators, relative to the root.
pub trait Sink: Send + Sync {
    fn put(&self, key: &str, bytes: &[u8]) -> Result<()>;
}

/// A local directory store.
pub struct DirSink {
    root: PathBuf,
    dirs: RwLock<HashSet<PathBuf>>,
}

impl DirSink {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            dirs: RwLock::new(HashSet::new()),
        }
    }
}

impl Sink for DirSink {
    fn put(&self, key: &str, bytes: &[u8]) -> Result<()> {
        let path = self.root.join(key);
        if let Some(dir) = path.parent() {
            let known = self
                .dirs
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .contains(dir);
            if !known {
                let mut dirs = self.dirs.write().unwrap_or_else(|e| e.into_inner());
                if !dirs.contains(dir) {
                    if !dir.is_dir() {
                        std::fs::create_dir_all(dir)?;
                    }
                    dirs.insert(dir.to_path_buf());
                }
            }
        }
        std::fs::write(path, bytes)?;
        Ok(())
    }
}

/// An object-store prefix (`s3://bucket/out.zarr`). Writes run on the shared
/// I/O runtime.
#[cfg(feature = "cloud")]
pub struct ObjectSink {
    store: std::sync::Arc<dyn object_store::ObjectStore>,
    prefix: object_store::path::Path,
}

#[cfg(feature = "cloud")]
impl ObjectSink {
    pub fn new(
        store: std::sync::Arc<dyn object_store::ObjectStore>,
        prefix: object_store::path::Path,
    ) -> Self {
        Self { store, prefix }
    }
}

#[cfg(feature = "cloud")]
impl Sink for ObjectSink {
    fn put(&self, key: &str, bytes: &[u8]) -> Result<()> {
        use object_store::ObjectStoreExt;
        let path = key
            .split('/')
            .fold(self.prefix.clone(), |p, part| p.join(part));
        let store = std::sync::Arc::clone(&self.store);
        let payload = object_store::PutPayload::from(bytes.to_vec());
        crate::cloud::block_on(async move { store.put(&path, payload).await })?
            .map_err(|e| Error::Io(io::Error::other(e)))?;
        Ok(())
    }
}

/// Export settings. The default is trace-aligned chunks of about 8 MiB.
#[derive(Clone, Debug)]
pub struct ZarrOptions {
    /// Explicit `data` chunk shape, one entry per dim. This is the rechunk.
    pub chunks: Option<Vec<u64>>,
    /// Size of a default chunk, in bytes. A chunk is never less than one trace.
    pub target_chunk_bytes: u64,
    /// Name the vertical dim `depth` instead of `time`.
    pub depth: bool,
}

impl Default for ZarrOptions {
    fn default() -> Self {
        Self {
            chunks: None,
            target_chunk_bytes: 8 << 20,
            depth: false,
        }
    }
}

/// What `export` wrote.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Exported {
    pub dims: Vec<String>,
    pub shape: Vec<u64>,
    pub chunks: Vec<u64>,
    pub data_type: String,
    pub chunks_written: u64,
    /// Chunks with no trace, left for the reader to fill.
    pub chunks_missing: u64,
}

/// Write `file` as a Zarr v3 group into `sink`.
pub fn export<R: ReadAt>(file: &File<R>, sink: &dyn Sink, opts: &ZarrOptions) -> Result<Exported> {
    let layout = file.layout();
    let ns = layout.n_samples as u64;
    let ntraces = layout.n_traces;
    let data_type = file.format().numpy_dtype();
    let itemsize = itemsize(data_type).unwrap_or(1);
    let _ra = file.readahead();
    // The grid maps every trace by its header keys: an assumed geometry must hold.
    file.verify_geometry()?;
    let grid = Grid::of(file);
    let vertical = if opts.depth { "depth" } else { "time" };

    let mut data_dims = grid.dims.clone();
    data_dims.push(vertical);
    let dims: Vec<String> = data_dims.iter().map(|d| d.to_string()).collect();
    let mut shape = grid.shape.clone();
    shape.push(ns);
    let chunks = match &opts.chunks {
        Some(c) => {
            if c.len() != shape.len() || c.contains(&0) {
                return Err(invalid(format!(
                    "chunks {c:?} must have {} entries, each at least 1, for dims {dims:?}",
                    shape.len()
                )));
            }
            c.clone()
        }
        None => default_chunks(&grid, ns, itemsize as u64, opts.target_chunk_bytes),
    };
    let counts = chunk_counts(&shape, &chunks)?;
    let total = checked_product_u64(&counts, "chunk count")?;
    let chunk_cells = checked_product_u64(&chunks, "chunk shape")?;
    let out_bytes = checked_byte_len(chunk_cells, itemsize, "data chunk")?;
    let gdims = grid.shape.len();
    let gchunks = &chunks[..gdims];
    let gchunk_cells = checked_product_u64(gchunks, "grid chunk shape")?;
    let _ = checked_byte_len(gchunk_cells, 8, "grid coordinate chunk")?;
    let chunk_ns = usize::try_from(chunks[gdims])
        .map_err(|_| invalid("sample chunk size overflows usize".into()))?;

    // Group metadata with the SEG-Y facts a reader needs to go back.
    let text: Vec<String> = file
        .textual_header()
        .first()
        .map(|t| t.cards.clone())
        .unwrap_or_default();
    let group = json!({
        "zarr_format": 3,
        "node_type": "group",
        "attributes": {
            "segyrs_version": env!("CARGO_PKG_VERSION"),
            "segy_sample_format": file.format().name(),
            "segy_revision": layout.revision.major(),
            "sample_interval_us": layout.sample_interval_us,
            "geometry": file.geometry().kind.as_str(),
            "n_traces": ntraces,
            "textual_header": text,
        }
    });
    put_json(sink, "zarr.json", &group)?;

    // Coordinates.
    for (name, values) in grid.dims.iter().zip(&grid.labels) {
        let mut bytes = Vec::with_capacity(values.len() * 8);
        for v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        write_1d(sink, name, values.len() as u64, "int64", json!({}), &bytes)?;
    }
    let step = f64::from(layout.sample_interval_us) / 1000.0;
    let mut vert = Vec::with_capacity(ns as usize * 8);
    for i in 0..ns {
        vert.extend_from_slice(&(i as f64 * step).to_le_bytes());
    }
    let units = if opts.depth { "" } else { "ms" };
    write_1d(
        sink,
        vertical,
        ns,
        "float64",
        json!({ "units": units }),
        &vert,
    )?;

    // Mask and scaled CDP coordinates share the grid chunking of `data`,
    // generated directly per chunk in parallel without full-grid temporaries.
    write_grid_arrays(sink, file, &grid, gchunks)?;

    // Samples, one chunk per rayon task with per-thread reusable buffers.
    write_meta(
        sink,
        "data",
        &shape,
        &chunks,
        data_type,
        &data_dims,
        json!({ "segy_sample_format": file.format().name() }),
    )?;
    let n_cells = gchunk_cells as usize;
    let max_wanted: usize = shape[..gdims]
        .iter()
        .zip(gchunks)
        .map(|(&s, &c)| s.min(c))
        .product::<u64>() as usize;
    let n_written = AtomicU64::new(0);
    (0..total).into_par_iter().try_for_each_init(
        || DataScratch {
            out_aligned: vec![0u64; out_bytes.div_ceil(8)],
            wanted: Vec::with_capacity(max_wanted),
            raw_buf: Vec::new(),
            idx_buf: vec![0u64; shape.len()],
            key_buf: String::with_capacity(32),
        },
        |scratch, linear| -> Result<()> {
            unravel_into(linear, &counts, &mut scratch.idx_buf);
            if fill_data_chunk(file, &grid, &shape, &chunks, n_cells, chunk_ns, scratch)? {
                write_chunk_key(&mut scratch.key_buf, "data", &scratch.idx_buf);
                sink.put(
                    &scratch.key_buf,
                    aligned_as_bytes(&scratch.out_aligned, out_bytes),
                )?;
                n_written.fetch_add(1, Ordering::Relaxed);
            }
            Ok(())
        },
    )?;
    let n_written = n_written.load(Ordering::Relaxed);
    Ok(Exported {
        dims,
        shape,
        chunks,
        data_type: data_type.into(),
        chunks_written: n_written,
        chunks_missing: total - n_written,
    })
}

/// Trace position of every grid cell, in C order over `dims`.
enum CellMap {
    /// Cell `c` maps directly to trace `c` (unstructured or dense C-order grid).
    Identity,
    /// Dense sorted grid with arbitrary axis order on disk.
    Strided {
        shape: [u64; 3],
        disk_stride: [u64; 3],
        ndim: usize,
    },
    /// Sparse or unsorted grid: trace index per cell, or `NO_TRACE` when absent.
    Table(Vec<u64>),
}

struct Grid {
    dims: Vec<&'static str>,
    shape: Vec<u64>,
    labels: Vec<Vec<i64>>,
    /// Grid dims from fastest to slowest on disk.
    fast_order: Vec<usize>,
    cell_map: CellMap,
}

impl Grid {
    #[inline]
    fn is_dense(&self) -> bool {
        matches!(self.cell_map, CellMap::Identity | CellMap::Strided { .. })
    }

    #[inline]
    fn run_stride(&self) -> Option<u64> {
        match &self.cell_map {
            CellMap::Identity => Some(1),
            CellMap::Strided {
                disk_stride, ndim, ..
            } => Some(disk_stride[*ndim - 1]),
            CellMap::Table(_) => None,
        }
    }

    #[inline]
    fn trace_at(&self, cell: usize) -> u64 {
        match &self.cell_map {
            CellMap::Identity => cell as u64,
            CellMap::Strided {
                shape,
                disk_stride,
                ndim,
            } => {
                let c = cell as u64;
                if *ndim == 2 {
                    let i = c / shape[1];
                    let x = c % shape[1];
                    i * disk_stride[0] + x * disk_stride[1]
                } else {
                    let o = c % shape[2];
                    let r = c / shape[2];
                    let x = r % shape[1];
                    let i = r / shape[1];
                    i * disk_stride[0] + x * disk_stride[1] + o * disk_stride[2]
                }
            }
            CellMap::Table(table) => table[cell],
        }
    }

    fn of<R: ReadAt>(file: &File<R>) -> Self {
        let g = file.geometry();
        let n = file.layout().n_traces;
        let with_offset = g.offsets.len() > 1;
        let cells = (g.inlines.len() as u64)
            .saturating_mul(g.crosslines.len() as u64)
            .saturating_mul(if with_offset {
                g.offsets.len() as u64
            } else {
                1
            });
        // A grid is only used when every trace has its own cell and the box is
        // not mostly empty. Otherwise the export is a trace list.
        let gridded = g.kind != GeometryKind::Unstructured
            && g.duplicate.is_none()
            && cells > 0
            && cells <= n.saturating_mul(2);
        if !gridded {
            return Self {
                dims: vec!["trace"],
                shape: vec![n],
                labels: vec![(0..n as i64).collect()],
                fast_order: vec![0],
                cell_map: CellMap::Identity,
            };
        }
        let mut dims = vec!["inline", "crossline"];
        let mut labels = vec![widen(&g.inlines), widen(&g.crosslines)];
        if with_offset {
            dims.push("offset");
            labels.push(widen(&g.offsets));
        }
        let shape: Vec<u64> = labels.iter().map(|l| l.len() as u64).collect();
        let dim_of = |a: &Axis| match a {
            Axis::Inline => Some(0),
            Axis::Crossline => Some(1),
            Axis::Offset if with_offset => Some(2),
            Axis::Offset => None,
        };
        let mut fast_order: Vec<usize> = g.axes.iter().rev().filter_map(dim_of).collect();
        for d in (0..dims.len()).rev() {
            if !fast_order.contains(&d) {
                fast_order.push(d);
            }
        }

        // For a sorted dense grid whose axes match `dims`, compute trace indices
        // directly from `g.axes` in O(1) arithmetic without building HashMaps.
        let cell_map = if g.kind.is_grid() && cells == n && g.axes.len() == dims.len() {
            let mut disk_stride = [0u64; 3];
            let mut stride = 1u64;
            let mut ok = true;
            for &axis in g.axes.iter().rev() {
                match dim_of(&axis) {
                    Some(d) => {
                        disk_stride[d] = stride;
                        stride *= shape[d];
                    }
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok && stride == n {
                let is_c_order = if dims.len() == 2 {
                    disk_stride[0] == shape[1] && disk_stride[1] == 1
                } else {
                    disk_stride[0] == shape[1] * shape[2]
                        && disk_stride[1] == shape[2]
                        && disk_stride[2] == 1
                };
                if is_c_order {
                    CellMap::Identity
                } else {
                    let mut sh = [1u64; 3];
                    for (dst, &src) in sh.iter_mut().zip(&shape) {
                        *dst = src;
                    }
                    CellMap::Strided {
                        shape: sh,
                        disk_stride,
                        ndim: dims.len(),
                    }
                }
            } else {
                CellMap::Table(build_cell_table(
                    file,
                    g,
                    &shape,
                    with_offset,
                    cells as usize,
                    n as usize,
                ))
            }
        } else {
            CellMap::Table(build_cell_table(
                file,
                g,
                &shape,
                with_offset,
                cells as usize,
                n as usize,
            ))
        };

        Self {
            dims,
            shape,
            labels,
            fast_order,
            cell_map,
        }
    }
}

fn build_cell_table<R: ReadAt>(
    file: &File<R>,
    g: &Geometry,
    shape: &[u64],
    with_offset: bool,
    cells: usize,
    n: usize,
) -> Vec<u64> {
    let pos = |values: &[i32]| -> HashMap<i32, u64> {
        let mut m = HashMap::with_capacity(values.len());
        for (i, &v) in values.iter().enumerate() {
            m.insert(v, i as u64);
        }
        m
    };
    let pil = pos(&g.inlines);
    let pxl = pos(&g.crosslines);
    let poff = with_offset.then(|| pos(&g.offsets));
    let mut cell_trace = vec![NO_TRACE; cells];
    let nxl = shape[1];
    let noff = if with_offset { shape[2] } else { 1 };
    let inline = file.inline();
    let crossline = file.crossline();
    let offset = with_offset.then(|| file.offset());
    for t in 0..n {
        let i = pil[&inline[t]];
        let x = pxl[&crossline[t]];
        let o = match (&poff, offset) {
            (Some(map), Some(col)) => map[&col[t]],
            _ => 0,
        };
        cell_trace[((i * nxl + x) * noff + o) as usize] = t as u64;
    }
    cell_trace
}

fn widen(v: &[i32]) -> Vec<i64> {
    v.iter().map(|x| i64::from(*x)).collect()
}

/// Whole traces, grouped along the fastest on-disk axis, then the next one only
/// once the faster axis is covered.
fn default_chunks(grid: &Grid, ns: u64, itemsize: u64, target: u64) -> Vec<u64> {
    let trace_bytes = ns.saturating_mul(itemsize).max(1);
    let mut room = (target / trace_bytes).max(1);
    let mut chunks = vec![1u64; grid.shape.len()];
    for &d in &grid.fast_order {
        let n = grid.shape[d].max(1);
        let c = room.min(n);
        chunks[d] = c;
        room /= c;
        if c < n || room <= 1 {
            break;
        }
    }
    chunks.push(ns.max(1));
    chunks
}

struct DataScratch {
    out_aligned: Vec<u64>,
    wanted: Vec<(usize, u64)>,
    raw_buf: Vec<u8>,
    idx_buf: Vec<u64>,
    key_buf: String,
}

/// Populate `scratch.out_aligned` for the chunk at `scratch.idx_buf`.
/// Returns `Ok(true)` when at least one trace falls in the chunk.
fn fill_data_chunk<R: ReadAt>(
    file: &File<R>,
    grid: &Grid,
    shape: &[u64],
    chunks: &[u64],
    n_cells: usize,
    chunk_ns: usize,
    scratch: &mut DataScratch,
) -> Result<bool> {
    let gdims = grid.shape.len();
    let ns = shape[gdims];
    // Samples are chunked too when the caller asks for it.
    let s0 = scratch.idx_buf[gdims].saturating_mul(chunks[gdims]);
    let s1 = s0.saturating_add(chunks[gdims]).min(ns);
    let sample_count = s1.saturating_sub(s0) as usize;

    // Collect (position in chunk, trace), in chunk C order.
    scratch.wanted.clear();
    if let Some(step) = grid.run_stride() {
        for_each_chunk_run(
            &shape[..gdims],
            &chunks[..gdims],
            &scratch.idx_buf[..gdims],
            |local_start, cell_start, run_len| {
                let mut t = grid.trace_at(cell_start);
                for k in 0..run_len {
                    scratch.wanted.push((local_start + k, t));
                    t += step;
                }
            },
        );
    } else {
        for_each_chunk_cell(
            &shape[..gdims],
            &chunks[..gdims],
            &scratch.idx_buf[..gdims],
            |local, cell| {
                let t = grid.trace_at(cell);
                if t != NO_TRACE {
                    scratch.wanted.push((local, t));
                }
            },
        );
    }
    if scratch.wanted.is_empty() {
        return Ok(false);
    }

    // Zero-fill whenever the chunk is sparse or partially out of bounds on
    // any grid or sample axis; a 100% dense full chunk overwrites every slot.
    if scratch.wanted.len() < n_cells || sample_count < chunk_ns {
        scratch.out_aligned.fill(0);
    }
    if sample_count == 0 {
        return Ok(true);
    }

    let layout = file.layout();
    let format = file.format();
    let endian = file.endian();
    let gain = file.gain();
    let bpw = format.width();
    let len = sample_count * bpw;
    let pair_odd = endian == Endian::Pair && (bpw & 1) == 1;
    let trace_sample_bytes = ns as usize * bpw;
    let rel_lo = s0 as usize * bpw;
    let rel_hi = s1 as usize * bpw;
    let even_lo = rel_lo & !1;
    let even_hi = rel_hi.saturating_add(rel_hi & 1).min(trace_sample_bytes);
    let wide_len = even_hi - even_lo;
    let skip = rel_lo - even_lo;

    let data_start = layout.data_start;
    let stride = file.stride();
    let header_len = (1 + u64::from(layout.extra_trace_header_blocks)) * TRACE_HEADER_BYTES;
    let reader = file.reader();
    let all_bytes = reader.as_bytes();

    let past_eof = || {
        Error::Io(io::Error::new(
            ErrorKind::UnexpectedEof,
            "read past end of file",
        ))
    };

    if pair_odd {
        if scratch.raw_buf.len() < wide_len {
            scratch.raw_buf.resize(wide_len, 0);
        }
        for &(pos, trace) in &scratch.wanted {
            let off = data_start + trace * stride + header_len + even_lo as u64;
            let wide = &mut scratch.raw_buf[..wide_len];
            match all_bytes {
                Some(all) => {
                    let lo = usize::try_from(off).map_err(|_| past_eof())?;
                    let src = lo
                        .checked_add(wide_len)
                        .and_then(|hi| all.get(lo..hi))
                        .ok_or_else(past_eof)?;
                    wide.copy_from_slice(src);
                }
                None => reader.read_at(off, wide)?,
            }
            for pair in wide.chunks_exact_mut(2) {
                pair.swap(0, 1);
            }
            decode_into_aligned(
                &wide[skip..skip + len],
                format,
                Endian::Big,
                gain,
                &mut scratch.out_aligned,
                pos * chunk_ns,
                sample_count,
            );
        }
    } else if let Some(all) = all_bytes {
        for &(pos, trace) in &scratch.wanted {
            let off = data_start + trace * stride + header_len + rel_lo as u64;
            let lo = usize::try_from(off).map_err(|_| past_eof())?;
            let src = lo
                .checked_add(len)
                .and_then(|hi| all.get(lo..hi))
                .ok_or_else(past_eof)?;
            decode_into_aligned(
                src,
                format,
                endian,
                gain,
                &mut scratch.out_aligned,
                pos * chunk_ns,
                sample_count,
            );
        }
    } else {
        if scratch.raw_buf.len() < len {
            scratch.raw_buf.resize(len, 0);
        }
        for &(pos, trace) in &scratch.wanted {
            let off = data_start + trace * stride + header_len + rel_lo as u64;
            let raw = &mut scratch.raw_buf[..len];
            reader.read_at(off, raw)?;
            decode_into_aligned(
                raw,
                format,
                endian,
                gain,
                &mut scratch.out_aligned,
                pos * chunk_ns,
                sample_count,
            );
        }
    }
    Ok(true)
}

/// View an 8-byte-aligned `u64` buffer as a byte slice of length `byte_len`.
fn aligned_as_bytes(buf: &[u64], byte_len: usize) -> &[u8] {
    assert!(byte_len <= std::mem::size_of_val(buf));
    // SAFETY: `buf` is initialized for `buf.len() * 8` bytes, `u8` has
    // alignment 1, and `byte_len <= buf.len() * 8`.
    unsafe { std::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), byte_len) }
}

/// View an 8-byte-aligned `u64` buffer as `&mut [T]` of length `elem_len`.
///
/// # Safety
/// Caller must ensure `align_of::<T>() <= align_of::<u64>()` and that every
/// bit pattern is valid for `T`.
unsafe fn aligned_as_slice_mut<T>(buf: &mut [u64], elem_len: usize) -> &mut [T] {
    debug_assert!(std::mem::align_of::<T>() <= std::mem::align_of::<u64>());
    let byte_len = elem_len.checked_mul(std::mem::size_of::<T>());
    assert!(byte_len.is_some_and(|b| b <= std::mem::size_of_val(buf)));
    // SAFETY: `buf` is 8-byte aligned (`>= align_of::<T>()`), all bytes are
    // initialized, `elem_len * size_of::<T>() <= buf.len() * 8`, and the caller
    // guarantees every bit pattern is valid for `T`.
    unsafe { std::slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<T>(), elem_len) }
}

/// Decode `count` samples directly into `out_aligned[elem_off..elem_off + count]`
/// in little-endian Zarr byte order.
fn decode_into_aligned(
    raw: &[u8],
    format: SampleFormat,
    endian: Endian,
    gain: Option<Gain>,
    out_aligned: &mut [u64],
    elem_off: usize,
    count: usize,
) {
    if count == 0 {
        return;
    }
    let end = elem_off + count;
    // SAFETY: Every decoded sample type (`i8..f64`) has alignment <= 8 and
    // accepts all bit patterns; `aligned_as_slice_mut` enforces bounds.
    unsafe {
        match format {
            SampleFormat::IbmFloat32 | SampleFormat::IeeeFloat32 => {
                let dst = &mut aligned_as_slice_mut::<f32>(out_aligned, end)[elem_off..end];
                decode_into(raw, format, endian, gain, SamplesMut::F32(dst));
            }
            SampleFormat::IeeeFloat64 | SampleFormat::FixedGain => {
                let dst = &mut aligned_as_slice_mut::<f64>(out_aligned, end)[elem_off..end];
                decode_into(raw, format, endian, gain, SamplesMut::F64(dst));
            }
            SampleFormat::Int32 | SampleFormat::Int24 => {
                let dst = &mut aligned_as_slice_mut::<i32>(out_aligned, end)[elem_off..end];
                decode_into(raw, format, endian, gain, SamplesMut::I32(dst));
            }
            SampleFormat::Uint32 | SampleFormat::Uint24 => {
                let dst = &mut aligned_as_slice_mut::<u32>(out_aligned, end)[elem_off..end];
                decode_into(raw, format, endian, gain, SamplesMut::U32(dst));
            }
            SampleFormat::Int16 => {
                let dst = &mut aligned_as_slice_mut::<i16>(out_aligned, end)[elem_off..end];
                decode_into(raw, format, endian, gain, SamplesMut::I16(dst));
            }
            SampleFormat::Uint16 => {
                let dst = &mut aligned_as_slice_mut::<u16>(out_aligned, end)[elem_off..end];
                decode_into(raw, format, endian, gain, SamplesMut::U16(dst));
            }
            SampleFormat::Int64 => {
                let dst = &mut aligned_as_slice_mut::<i64>(out_aligned, end)[elem_off..end];
                decode_into(raw, format, endian, gain, SamplesMut::I64(dst));
            }
            SampleFormat::Uint64 => {
                let dst = &mut aligned_as_slice_mut::<u64>(out_aligned, end)[elem_off..end];
                decode_into(raw, format, endian, gain, SamplesMut::U64(dst));
            }
            SampleFormat::Int8 => {
                let dst = &mut aligned_as_slice_mut::<i8>(out_aligned, end)[elem_off..end];
                decode_into(raw, format, endian, gain, SamplesMut::I8(dst));
            }
            SampleFormat::Uint8 => {
                let dst = &mut aligned_as_slice_mut::<u8>(out_aligned, end)[elem_off..end];
                decode_into(raw, format, endian, gain, SamplesMut::U8(dst));
            }
        }
    }
    #[cfg(target_endian = "big")]
    {
        let w = itemsize(format.numpy_dtype()).unwrap_or(1);
        if w > 1 {
            let byte_start = elem_off * w;
            let byte_end = end * w;
            // SAFETY: `out_aligned` has `out_aligned.len() * 8` initialized bytes
            // and `byte_end <= out_aligned.len() * 8` (checked above).
            let bytes = unsafe {
                std::slice::from_raw_parts_mut(out_aligned.as_mut_ptr().cast::<u8>(), byte_end)
            };
            for elem in bytes[byte_start..byte_end].chunks_exact_mut(w) {
                elem.reverse();
            }
        }
    }
}

fn itemsize(dtype: &str) -> Option<usize> {
    Some(match dtype {
        "bool" | "int8" | "uint8" => 1,
        "int16" | "uint16" => 2,
        "int32" | "uint32" | "float32" => 4,
        "int64" | "uint64" | "float64" => 8,
        _ => return None,
    })
}

fn fill_json(dtype: &str) -> Value {
    match dtype {
        "bool" => json!(false),
        "float32" | "float64" => json!(0.0),
        _ => json!(0),
    }
}

fn checked_product_u64(vals: &[u64], what: &str) -> Result<u64> {
    vals.iter()
        .try_fold(1u64, |a, &b| a.checked_mul(b))
        .ok_or_else(|| invalid(format!("{what} overflows u64")))
}

fn checked_byte_len(cells: u64, itemsize: usize, what: &str) -> Result<usize> {
    usize::try_from(cells)
        .ok()
        .and_then(|n| n.checked_mul(itemsize))
        .ok_or_else(|| invalid(format!("{what} byte size overflows usize")))
}

fn chunk_counts(shape: &[u64], chunks: &[u64]) -> Result<Vec<u64>> {
    if shape.len() != chunks.len() {
        return Err(invalid(format!(
            "chunk_shape length {} does not match shape length {}",
            chunks.len(),
            shape.len()
        )));
    }
    shape
        .iter()
        .zip(chunks)
        .map(|(&n, &c)| {
            if c == 0 {
                Err(invalid("chunk dimension must be greater than zero".into()))
            } else {
                Ok(n.div_ceil(c))
            }
        })
        .collect()
}

/// Visit every contiguous innermost-dimension run `(local_start, global_start, run_len)`
/// of in-bounds cells in chunk `idx`, in C order. Uses a stack odometer for `ndim <= 8`.
fn for_each_chunk_run(
    shape: &[u64],
    chunks: &[u64],
    idx: &[u64],
    mut f: impl FnMut(usize, usize, usize),
) {
    let ndim = shape.len();
    if ndim == 0 {
        f(0, 0, 1);
        return;
    }

    let mut stack_base = [0usize; 8];
    let mut stack_hi = [0usize; 8];
    let mut stack_lstride = [0usize; 8];
    let mut stack_gstride = [0usize; 8];
    let mut stack_coord = [0usize; 8];
    let mut heap_buf = if ndim > 8 {
        vec![0usize; ndim * 5]
    } else {
        Vec::new()
    };

    let (base, hi, lstride, gstride, coord) = if ndim <= 8 {
        (
            &mut stack_base[..ndim],
            &mut stack_hi[..ndim],
            &mut stack_lstride[..ndim],
            &mut stack_gstride[..ndim],
            &mut stack_coord[..ndim],
        )
    } else {
        let (b, rest) = heap_buf.split_at_mut(ndim);
        let (h, rest) = rest.split_at_mut(ndim);
        let (ls, rest) = rest.split_at_mut(ndim);
        let (gs, c) = rest.split_at_mut(ndim);
        (b, h, ls, gs, c)
    };

    for d in 0..ndim {
        let Some(b) = idx[d].checked_mul(chunks[d]) else {
            return;
        };
        if b >= shape[d] {
            return;
        }
        let len = (shape[d] - b).min(chunks[d]);
        if len == 0 {
            return;
        }
        let (Ok(b_u), Ok(len_u)) = (usize::try_from(b), usize::try_from(len)) else {
            return;
        };
        base[d] = b_u;
        hi[d] = len_u;
    }

    let mut ls = 1usize;
    let mut gs = 1usize;
    for d in (0..ndim).rev() {
        lstride[d] = ls;
        gstride[d] = gs;
        if d > 0 {
            ls *= chunks[d] as usize;
            gs *= shape[d] as usize;
        }
    }

    let mut global_pos: usize = base.iter().zip(gstride.iter()).map(|(&b, &s)| b * s).sum();
    let run_len = hi[ndim - 1];
    if ndim == 1 {
        f(0, global_pos, run_len);
        return;
    }

    let outer = ndim - 1;
    let mut local_pos = 0usize;
    loop {
        f(local_pos, global_pos, run_len);
        let mut d = outer;
        let mut carried = true;
        while d > 0 {
            d -= 1;
            if coord[d] + 1 < hi[d] {
                coord[d] += 1;
                local_pos += lstride[d];
                global_pos += gstride[d];
                carried = false;
                break;
            }
            local_pos -= coord[d] * lstride[d];
            global_pos -= coord[d] * gstride[d];
            coord[d] = 0;
        }
        if carried {
            break;
        }
    }
}

/// Visit every in-bounds `(local_cell, global_cell)` of chunk `idx` in C order.
#[inline]
fn for_each_chunk_cell(
    shape: &[u64],
    chunks: &[u64],
    idx: &[u64],
    mut f: impl FnMut(usize, usize),
) {
    for_each_chunk_run(shape, chunks, idx, |local_start, global_start, run_len| {
        for k in 0..run_len {
            f(local_start + k, global_start + k);
        }
    });
}

fn unravel_into(mut linear: u64, counts: &[u64], out: &mut [u64]) {
    for (slot, &c) in out.iter_mut().zip(counts).rev() {
        *slot = linear % c;
        linear /= c;
    }
}

fn write_chunk_key(buf: &mut String, name: &str, idx: &[u64]) {
    buf.clear();
    buf.push_str(name);
    buf.push_str("/c");
    for i in idx {
        let _ = write!(buf, "/{i}");
    }
}

fn is_full_chunk(shape: &[u64], chunks: &[u64], idx: &[u64]) -> bool {
    shape
        .iter()
        .zip(chunks)
        .zip(idx)
        .all(|((&s, &c), &i)| i.checked_mul(c).is_some_and(|b| s.saturating_sub(b) >= c))
}

fn put_json(sink: &dyn Sink, key: &str, v: &Value) -> Result<()> {
    let text = serde_json::to_vec_pretty(v).map_err(|e| Error::Io(io::Error::other(e)))?;
    sink.put(key, &text)
}

#[allow(clippy::too_many_arguments)]
fn write_meta(
    sink: &dyn Sink,
    name: &str,
    shape: &[u64],
    chunks: &[u64],
    dtype: &str,
    dims: &[&str],
    attributes: Value,
) -> Result<()> {
    let meta = json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": shape,
        "data_type": dtype,
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": chunks}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": fill_json(dtype),
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "attributes": attributes,
        "dimension_names": dims,
    });
    put_json(sink, &format!("{name}/zarr.json"), &meta)
}

fn write_1d(
    sink: &dyn Sink,
    name: &str,
    len: u64,
    dtype: &str,
    attributes: Value,
    bytes: &[u8],
) -> Result<()> {
    write_meta(
        sink,
        name,
        &[len],
        &[len.max(1)],
        dtype,
        &[name],
        attributes,
    )?;
    if len > 0 {
        sink.put(&format!("{name}/c/0"), bytes)?;
    }
    Ok(())
}

struct GridScratch {
    mask: Vec<u8>,
    x_bytes: Vec<u8>,
    y_bytes: Vec<u8>,
    idx_buf: Vec<u64>,
    key_buf: String,
}

/// Write `trace_mask`, `cdp_x`, and `cdp_y` in parallel directly per chunk,
/// skipping chunks with no trace (like `data`).
fn write_grid_arrays<R: ReadAt>(
    sink: &dyn Sink,
    file: &File<R>,
    grid: &Grid,
    chunks: &[u64],
) -> Result<()> {
    let gcounts = chunk_counts(&grid.shape, chunks)?;
    let g_total = checked_product_u64(&gcounts, "grid chunk count")?;
    let gchunk_cells = checked_product_u64(chunks, "grid chunk shape")?;
    let mask_bytes = checked_byte_len(gchunk_cells, 1, "grid mask chunk")?;
    let coord_bytes = checked_byte_len(gchunk_cells, 8, "grid coordinate chunk")?;

    write_meta(
        sink,
        "trace_mask",
        &grid.shape,
        chunks,
        "bool",
        &grid.dims,
        json!({}),
    )?;
    write_meta(
        sink,
        "cdp_x",
        &grid.shape,
        chunks,
        "float64",
        &grid.dims,
        json!({}),
    )?;
    write_meta(
        sink,
        "cdp_y",
        &grid.shape,
        chunks,
        "float64",
        &grid.dims,
        json!({}),
    )?;

    let cdp_x_col = file.cdp_x();
    let cdp_y_col = file.cdp_y();
    let scalco_col = file.scalco();
    let run_stride = grid.run_stride();
    let dense = grid.is_dense();

    (0..g_total).into_par_iter().try_for_each_init(
        || GridScratch {
            mask: vec![0u8; mask_bytes],
            x_bytes: vec![0u8; coord_bytes],
            y_bytes: vec![0u8; coord_bytes],
            idx_buf: vec![0u64; grid.shape.len()],
            key_buf: String::with_capacity(32),
        },
        |scratch, linear| -> Result<()> {
            unravel_into(linear, &gcounts, &mut scratch.idx_buf);
            let full_dense = dense && is_full_chunk(&grid.shape, chunks, &scratch.idx_buf);
            if !full_dense {
                scratch.mask.fill(0);
                scratch.x_bytes.fill(0);
                scratch.y_bytes.fill(0);
            }
            let mut any = false;
            for_each_chunk_run(
                &grid.shape,
                chunks,
                &scratch.idx_buf,
                |local_start, cell_start, run_len| {
                    if let Some(step) = run_stride {
                        any = true;
                        scratch.mask[local_start..local_start + run_len].fill(1);
                        let mut t = grid.trace_at(cell_start);
                        for k in 0..run_len {
                            let tu = t as usize;
                            let s = scalco_col[tu];
                            let off = (local_start + k) * 8;
                            scratch.x_bytes[off..off + 8]
                                .copy_from_slice(&apply_scalar(cdp_x_col[tu], s).to_le_bytes());
                            scratch.y_bytes[off..off + 8]
                                .copy_from_slice(&apply_scalar(cdp_y_col[tu], s).to_le_bytes());
                            t += step;
                        }
                    } else {
                        for k in 0..run_len {
                            let t = grid.trace_at(cell_start + k);
                            if t != NO_TRACE {
                                any = true;
                                let local = local_start + k;
                                let tu = t as usize;
                                let s = scalco_col[tu];
                                scratch.mask[local] = 1;
                                let off = local * 8;
                                scratch.x_bytes[off..off + 8]
                                    .copy_from_slice(&apply_scalar(cdp_x_col[tu], s).to_le_bytes());
                                scratch.y_bytes[off..off + 8]
                                    .copy_from_slice(&apply_scalar(cdp_y_col[tu], s).to_le_bytes());
                            }
                        }
                    }
                },
            );
            if any {
                write_chunk_key(&mut scratch.key_buf, "trace_mask", &scratch.idx_buf);
                sink.put(&scratch.key_buf, &scratch.mask)?;
                write_chunk_key(&mut scratch.key_buf, "cdp_x", &scratch.idx_buf);
                sink.put(&scratch.key_buf, &scratch.x_bytes)?;
                write_chunk_key(&mut scratch.key_buf, "cdp_y", &scratch.idx_buf);
                sink.put(&scratch.key_buf, &scratch.y_bytes)?;
            }
            Ok(())
        },
    )
}

/// A Zarr v3 array from a local directory store, limited to what `export`
/// writes: regular grid, default keys, `bytes` codec.
pub struct ZarrArray {
    dir: PathBuf,
    pub meta: Value,
    pub shape: Vec<u64>,
    pub chunks: Vec<u64>,
    pub data_type: String,
    pub dimension_names: Vec<String>,
    itemsize: usize,
    fill: Vec<u8>,
}

impl ZarrArray {
    pub fn open(root: impl AsRef<Path>, name: &str) -> Result<Self> {
        let dir = root.as_ref().join(name);
        let text = std::fs::read(dir.join("zarr.json"))?;
        let meta: Value = serde_json::from_slice(&text).map_err(|e| invalid(e.to_string()))?;
        let bad = |what: &str| invalid(format!("{}: {what}", dir.display()));
        if meta["zarr_format"] != 3 || meta["node_type"] != "array" {
            return Err(bad("not a Zarr v3 array"));
        }
        let ints =
            |v: &Value| -> Option<Vec<u64>> { v.as_array()?.iter().map(Value::as_u64).collect() };
        let shape = ints(&meta["shape"]).ok_or_else(|| bad("shape"))?;
        if meta["chunk_grid"]["name"] != "regular" {
            return Err(bad("only the regular chunk grid is read"));
        }
        let chunks = ints(&meta["chunk_grid"]["configuration"]["chunk_shape"])
            .filter(|c| c.len() == shape.len() && !c.contains(&0))
            .ok_or_else(|| bad("chunk_shape"))?;
        let key = &meta["chunk_key_encoding"];
        let sep = key["configuration"]["separator"].as_str().unwrap_or("/");
        if key["name"] != "default" || sep != "/" {
            return Err(bad("only the default chunk key encoding with '/' is read"));
        }
        let codecs = meta["codecs"].as_array().ok_or_else(|| bad("codecs"))?;
        let only_le_bytes = codecs.len() == 1
            && codecs[0]["name"] == "bytes"
            && codecs[0]["configuration"]["endian"]
                .as_str()
                .unwrap_or("little")
                == "little";
        if !only_le_bytes {
            return Err(bad("only the little-endian bytes codec is read"));
        }
        let data_type = meta["data_type"]
            .as_str()
            .ok_or_else(|| bad("data_type"))?
            .to_string();
        let itemsize = itemsize(&data_type).ok_or_else(|| bad("unsupported data_type"))?;
        let fill = fill_bytes(&data_type, &meta["fill_value"]).ok_or_else(|| bad("fill_value"))?;
        let counts = chunk_counts(&shape, &chunks)?;
        let _ = checked_product_u64(&counts, "chunk count")?;
        let chunk_cells = checked_product_u64(&chunks, "chunk_shape")?;
        let _ = checked_byte_len(chunk_cells, itemsize, "chunk")?;
        let shape_cells = checked_product_u64(&shape, "shape")?;
        let _ = checked_byte_len(shape_cells, itemsize, "array")?;
        let dimension_names = meta["dimension_names"]
            .as_array()
            .map(|a| {
                a.iter()
                    .map(|v| v.as_str().unwrap_or_default().to_string())
                    .collect()
            })
            .unwrap_or_default();
        Ok(Self {
            dir,
            meta,
            shape,
            chunks,
            data_type,
            dimension_names,
            itemsize,
            fill,
        })
    }

    pub fn itemsize(&self) -> usize {
        self.itemsize
    }

    /// One chunk's bytes. A chunk that was never written is the fill (X-34).
    pub fn read_chunk(&self, idx: &[u64]) -> Result<Vec<u8>> {
        let counts = chunk_counts(&self.shape, &self.chunks)?;
        if idx.len() != self.shape.len() {
            return Err(invalid(format!(
                "chunk index {idx:?} has rank {}, expected {}",
                idx.len(),
                self.shape.len()
            )));
        }
        for (d, (&i, &limit)) in idx.iter().zip(&counts).enumerate() {
            if i >= limit {
                return Err(invalid(format!(
                    "chunk index {idx:?} out of bounds on dim {d} (limit {limit})"
                )));
            }
        }
        let mut path = self.dir.join("c");
        for i in idx {
            path.push(i.to_string());
        }
        let n = checked_product_u64(&self.chunks, "chunk_shape")?;
        let n_usize =
            usize::try_from(n).map_err(|_| invalid("chunk cell count overflows usize".into()))?;
        let want = checked_byte_len(n, self.itemsize, "chunk")?;
        match std::fs::read(&path) {
            Ok(bytes) if bytes.len() == want => Ok(bytes),
            Ok(bytes) => Err(invalid(format!(
                "{} has {} bytes, the chunk shape needs {want}",
                path.display(),
                bytes.len()
            ))),
            Err(e) if e.kind() == ErrorKind::NotFound => Ok(self.fill.repeat(n_usize)),
            Err(e) => Err(e.into()),
        }
    }

    fn read_chunk_into(
        &self,
        c_dir: &Path,
        idx: &[u64],
        path: &mut PathBuf,
        num_buf: &mut String,
        buf: &mut [u8],
    ) -> Result<bool> {
        path.clear();
        path.push(c_dir);
        for &i in idx {
            num_buf.clear();
            let _ = write!(num_buf, "{i}");
            path.push(num_buf.as_str());
        }
        let mut file = match std::fs::File::open(path.as_path()) {
            Ok(f) => f,
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(false),
            Err(e) => return Err(e.into()),
        };
        let meta_len = file.metadata()?.len();
        if meta_len != buf.len() as u64 {
            return Err(invalid(format!(
                "{} has {} bytes, the chunk shape needs {}",
                path.display(),
                meta_len,
                buf.len()
            )));
        }
        file.read_exact(buf)?;
        Ok(true)
    }

    /// The whole array, C order, little endian.
    pub fn read_all(&self) -> Result<Vec<u8>> {
        let w = self.itemsize;
        let cells = checked_product_u64(&self.shape, "shape")?;
        let out_bytes = checked_byte_len(cells, w, "array")?;
        let counts = chunk_counts(&self.shape, &self.chunks)?;
        let _ = checked_product_u64(&counts, "chunk count")?;
        let chunk_cells = checked_product_u64(&self.chunks, "chunk_shape")?;
        let chunk_bytes = checked_byte_len(chunk_cells, w, "chunk")?;
        if out_bytes == 0 {
            return Ok(Vec::new());
        }

        let fill_is_zero = self.fill.iter().all(|&b| b == 0);
        let c_dir = self.dir.join("c");
        let mut out = vec![0u8; out_bytes];

        if self.shape.is_empty() {
            let mut path_buf = PathBuf::new();
            let mut num_buf = String::new();
            let exists =
                self.read_chunk_into(&c_dir, &[], &mut path_buf, &mut num_buf, &mut out)?;
            if !exists && !fill_is_zero {
                fill_slice(&mut out, &self.fill);
            }
            return Ok(out);
        }

        let slab_cells = checked_product_u64(&self.shape[1..], "slab")? as usize;
        let inner_total = checked_product_u64(&counts[1..], "inner chunk count")?;
        let c0_rows = self.chunks[0].min(self.shape[0]) as usize;
        let c0_cells = c0_rows * slab_cells;
        let c0_bytes = c0_cells * w;
        let ndim = self.shape.len();

        out.par_chunks_mut(c0_bytes).enumerate().try_for_each_init(
            || ReadScratch {
                chunk_buf: vec![0u8; chunk_bytes],
                idx_buf: vec![0u64; ndim],
                path_buf: PathBuf::with_capacity(c_dir.as_os_str().len() + ndim * 8),
                num_buf: String::with_capacity(20),
            },
            |scratch, (c0, c0_slice)| -> Result<()> {
                let c0_global_base = c0 * c0_cells;
                scratch.idx_buf[0] = c0 as u64;
                for inner in 0..inner_total {
                    unravel_into(inner, &counts[1..], &mut scratch.idx_buf[1..]);
                    let exists = self.read_chunk_into(
                        &c_dir,
                        &scratch.idx_buf,
                        &mut scratch.path_buf,
                        &mut scratch.num_buf,
                        &mut scratch.chunk_buf,
                    )?;
                    if exists {
                        for_each_chunk_run(
                            &self.shape,
                            &self.chunks,
                            &scratch.idx_buf,
                            |local, flat, run_len| {
                                let src_off = local * w;
                                let dst_off = (flat - c0_global_base) * w;
                                let nbytes = run_len * w;
                                c0_slice[dst_off..dst_off + nbytes]
                                    .copy_from_slice(&scratch.chunk_buf[src_off..src_off + nbytes]);
                            },
                        );
                    } else if !fill_is_zero {
                        for_each_chunk_run(
                            &self.shape,
                            &self.chunks,
                            &scratch.idx_buf,
                            |_local, flat, run_len| {
                                let dst_off = (flat - c0_global_base) * w;
                                let nbytes = run_len * w;
                                fill_slice(&mut c0_slice[dst_off..dst_off + nbytes], &self.fill);
                            },
                        );
                    }
                }
                Ok(())
            },
        )?;
        Ok(out)
    }
}

struct ReadScratch {
    chunk_buf: Vec<u8>,
    idx_buf: Vec<u64>,
    path_buf: PathBuf,
    num_buf: String,
}

fn fill_slice(dst: &mut [u8], fill: &[u8]) {
    if fill.len() == 1 {
        dst.fill(fill[0]);
    } else {
        for cell in dst.chunks_exact_mut(fill.len()) {
            cell.copy_from_slice(fill);
        }
    }
}

fn fill_bytes(dtype: &str, v: &Value) -> Option<Vec<u8>> {
    macro_rules! cases {
        ($($name:literal => $expr:expr),* $(,)?) => {
            match dtype {
                $($name => Some($expr.to_le_bytes().to_vec()),)*
                _ => None,
            }
        };
    }
    if dtype == "bool" {
        return Some(vec![u8::from(v.as_bool()?)]);
    }
    cases!(
        "int8" => i8::try_from(v.as_i64()?).ok()?,
        "uint8" => u8::try_from(v.as_u64()?).ok()?,
        "int16" => i16::try_from(v.as_i64()?).ok()?,
        "uint16" => u16::try_from(v.as_u64()?).ok()?,
        "int32" => i32::try_from(v.as_i64()?).ok()?,
        "uint32" => u32::try_from(v.as_u64()?).ok()?,
        "int64" => v.as_i64()?,
        "uint64" => v.as_u64()?,
        "float32" => float_fill(v)? as f32,
        "float64" => float_fill(v)?,
    )
}

fn float_fill(v: &Value) -> Option<f64> {
    match v.as_str() {
        Some("NaN") => Some(f64::NAN),
        Some("Infinity") => Some(f64::INFINITY),
        Some("-Infinity") => Some(f64::NEG_INFINITY),
        Some(_) => None,
        None => v.as_f64(),
    }
}

fn invalid(msg: String) -> Error {
    Error::Io(io::Error::new(ErrorKind::InvalidInput, msg))
}
