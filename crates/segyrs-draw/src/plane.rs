//! One 2D plane of a volume, read and binned to the pixel grid.

use std::ops::Range;
use std::sync::Arc;

use rayon::prelude::*;
use segyrs::{apply_scalar, ReadAt};

use crate::clip::p98;
use crate::source::{DecodeOut, Dim, Source};
use crate::{Error, Result};

/// Header coordinate to label the horizontal axis of a section with,
/// in place of the dim's own coordinate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Coord {
    Inline,
    Crossline,
    Offset,
    CdpX,
    CdpY,
}

impl Coord {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Inline => "inline",
            Self::Crossline => "crossline",
            Self::Offset => "offset",
            Self::CdpX => "cdp_x",
            Self::CdpY => "cdp_y",
        }
    }
}

/// What to read: the fixed positions, an optional window, and the pixel grid.
#[derive(Clone, Debug, PartialEq)]
pub struct PlaneSpec {
    /// Positional index (`isel`) of every dim that is not drawn. Exactly two
    /// dims must stay free.
    pub fixed: Vec<(Dim, usize)>,
    /// Positions along the horizontal image axis. `None` is the whole axis.
    pub x_range: Option<Range<usize>>,
    /// Positions along the vertical image axis. `None` is the whole axis.
    pub y_range: Option<Range<usize>>,
    /// Pixel grid of the plot area. The float grid is never larger.
    pub width: usize,
    pub height: usize,
    /// Per-trace live flag. Masked traces are not read and draw as absent.
    /// `None`: every trace is live (roadmap decision 7).
    pub live: Option<Arc<[bool]>>,
    /// Label a section's horizontal axis with this header coordinate.
    pub x_coord: Option<Coord>,
    /// Sort a non-monotonic horizontal axis instead of raising
    /// [`Error::UnsortedCoordinate`].
    pub sort: bool,
    /// Read one position in `x_step` along the horizontal image axis, counted
    /// from the start of `x_range` (a stepped selection, or `wiggle_every`).
    /// 1 reads every position.
    pub x_step: usize,
    /// Read one position in `y_step` along the vertical image axis, counted
    /// from the start of `y_range`. On a section this decimates samples: the
    /// window is read in one piece per trace and every `y_step`-th sample kept.
    pub y_step: usize,
}

impl PlaneSpec {
    pub fn new(fixed: Vec<(Dim, usize)>, width: usize, height: usize) -> Self {
        Self {
            fixed,
            x_range: None,
            y_range: None,
            width,
            height,
            live: None,
            x_coord: None,
            sort: false,
            x_step: 1,
            y_step: 1,
        }
    }
}

/// One image axis: its name and the coordinate of each data position drawn.
#[derive(Clone, Debug)]
pub struct Axis {
    pub dim: Dim,
    /// Label printed on the axis, e.g. `crossline` or `time (ms)`.
    pub name: String,
    /// Coordinate of each data position in the window, in drawing order.
    pub labels: Vec<f64>,
    /// Number of bins (columns or rows of the float grid).
    pub bins: usize,
}

impl Axis {
    /// Data positions (indices into `labels`) that fall in bin `b`.
    pub fn bin(&self, b: usize) -> Range<usize> {
        bin_range(self.labels.len(), self.bins, b)
    }
}

pub(crate) fn bin_range(n: usize, bins: usize, b: usize) -> Range<usize> {
    let lo = (b as u128 * n as u128 / bins as u128) as usize;
    let hi = ((b as u128 + 1) * n as u128 / bins as u128) as usize;
    lo..hi
}

fn bin_edges(n: usize, bins: usize) -> Vec<usize> {
    (0..=bins)
        .map(|b| (b as u128 * n as u128 / bins as u128) as usize)
        .collect()
}

/// A fixed dim of the drawn plane, by position and coordinate.
#[derive(Clone, Debug)]
pub struct Fixed {
    pub dim: Dim,
    pub index: usize,
    pub coord: f64,
}

/// The float grid of one plane at one binning, kept for the cursor and for
/// every colour change (clip, polarity and colormap do not read the file).
#[derive(Clone, Debug)]
pub struct Section {
    /// Grid columns and rows. `width <= pixels.0`, `height <= pixels.1`.
    pub width: usize,
    pub height: usize,
    /// Row-major display values. NaN is an absent cell: a masked trace, a
    /// missing slot, or a bin with no finite sample.
    pub values: Vec<f32>,
    pub x: Axis,
    pub y: Axis,
    pub fixed: Vec<Fixed>,
    /// Pixel grid this was binned for.
    pub pixels: (usize, usize),
    /// Symmetric p98 of the finite values of this grid, `None` if it has none.
    pub p98: Option<f32>,
    /// Trace of each grid column when every column is one trace (a section
    /// that is not binned horizontally).
    pub column_traces: Option<Vec<Option<u32>>>,
    /// Number of distinct traces whose samples were read.
    pub traces_read: usize,
}

impl Section {
    pub fn value(&self, col: usize, row: usize) -> f32 {
        self.values[row * self.width + col]
    }

    /// Grid cell under pixel `(px, py)` of the plot area (nearest).
    /// Returns `None` if the grid or plot area is empty, or `(px, py)` is
    /// outside the plot area.
    pub fn cell_at(&self, px: usize, py: usize) -> Option<(usize, usize)> {
        if self.width == 0
            || self.height == 0
            || self.pixels.0 == 0
            || self.pixels.1 == 0
            || px >= self.pixels.0
            || py >= self.pixels.1
        {
            return None;
        }
        let col = ((px as u128 * self.width as u128) / self.pixels.0 as u128) as usize;
        let row = ((py as u128 * self.height as u128) / self.pixels.1 as u128) as usize;
        Some((col.min(self.width - 1), row.min(self.height - 1)))
    }

    /// `inline 3` style description of the fixed dims.
    pub fn title(&self) -> String {
        self.fixed
            .iter()
            .map(|f| format!("{} {}", label_name(f.dim), fmt_num(f.coord)))
            .collect::<Vec<_>>()
            .join(", ")
    }
}

pub(crate) fn label_name(dim: Dim) -> &'static str {
    match dim {
        Dim::Time => "time (ms)",
        d => d.as_str(),
    }
}

/// Compact coordinate formatting: exact integer when whole, else up to 3
/// decimals without trailing zeros.
pub fn fmt_num(v: f64) -> String {
    if v.fract() == 0.0 && v.abs() < 1e15 {
        format!("{}", v as i64)
    } else {
        let s = format!("{v:.3}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

/// Keep the sample of larger magnitude. NaN in `acc` means empty.
#[inline]
fn max_abs(acc: f32, v: f32) -> f32 {
    if v.is_finite() && (acc.is_nan() || v.abs() > acc.abs()) {
        v
    } else {
        acc
    }
}

/// Replace any non-finite (`±inf`, `NaN`) elements in `col` with `f32::NAN`,
/// preserving every finite bit pattern (including `-0.0` and subnormals).
fn sanitize_non_finite_inplace(col: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 support was just verified.
        unsafe { sanitize_non_finite_avx2(col) };
        return;
    }
    for v in col {
        if !v.is_finite() {
            *v = f32::NAN;
        }
    }
}

/// Element-wise `col[i] = max_abs(col[i], src[i])`.
/// Caller must maintain the invariant that `col` contains no infinities (only finite values or NaN).
fn max_abs_slice(col: &mut [f32], src: &[f32]) {
    debug_assert_eq!(col.len(), src.len());
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 support was just verified, `col.len() == src.len()`,
        // and `col` holds only finite values or NaN.
        unsafe { max_abs_slice_avx2(col, src) };
        return;
    }
    for (c, &v) in col.iter_mut().zip(src.iter()) {
        *c = max_abs(*c, v);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
/// # Safety
/// Caller must guarantee AVX2 CPU support.
unsafe fn sanitize_non_finite_avx2(col: &mut [f32]) {
    use std::arch::x86_64::*;

    let abs_mask = _mm256_set1_epi32(0x7fff_ffff_u32 as i32);
    let inf_bits = _mm256_set1_epi32(0x7f80_0000_u32 as i32);
    let nan_vec = _mm256_set1_ps(f32::NAN);

    let n = col.len();
    let chunks = n / 8;
    for chunk in 0..chunks {
        let ptr = col.as_mut_ptr().add(chunk * 8);
        let v = _mm256_loadu_ps(ptr);
        let v_abs = _mm256_and_si256(_mm256_castps_si256(v), abs_mask);
        let v_finite = _mm256_cmpgt_epi32(inf_bits, v_abs);
        let v_finite_ps = _mm256_castsi256_ps(v_finite);
        if _mm256_movemask_ps(v_finite_ps) != 0xff {
            let out = _mm256_blendv_ps(nan_vec, v, v_finite_ps);
            _mm256_storeu_ps(ptr, out);
        }
    }
    for v in &mut col[chunks * 8..] {
        if !v.is_finite() {
            *v = f32::NAN;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
/// # Safety
/// Caller must guarantee AVX2 CPU support, `col.len() == src.len()`,
/// and that `col` contains no infinities (only finite values or NaN).
unsafe fn max_abs_slice_avx2(col: &mut [f32], src: &[f32]) {
    use std::arch::x86_64::*;

    let abs_mask = _mm256_set1_epi32(0x7fff_ffff_u32 as i32);
    let inf_bits = _mm256_set1_epi32(0x7f80_0000_u32 as i32);

    let n = col.len();
    let chunks = n / 8;
    for chunk in 0..chunks {
        let off = chunk * 8;
        let c_ptr = col.as_mut_ptr().add(off);
        let s_ptr = src.as_ptr().add(off);
        let acc = _mm256_loadu_ps(c_ptr);
        let v = _mm256_loadu_ps(s_ptr);

        let acc_abs = _mm256_and_si256(_mm256_castps_si256(acc), abs_mask);
        let v_abs = _mm256_and_si256(_mm256_castps_si256(v), abs_mask);

        // Both `acc_abs` and `v_abs` have bit 31 cleared, so signed 32-bit
        // comparison is exact unsigned magnitude order.
        let v_finite = _mm256_cmpgt_epi32(inf_bits, v_abs);
        let acc_is_nan = _mm256_cmpgt_epi32(acc_abs, inf_bits);
        let v_gt_acc = _mm256_cmpgt_epi32(v_abs, acc_abs);
        let take_v = _mm256_and_si256(v_finite, _mm256_or_si256(acc_is_nan, v_gt_acc));
        let out = _mm256_blendv_ps(acc, v, _mm256_castsi256_ps(take_v));
        _mm256_storeu_ps(c_ptr, out);
    }
    for (c, &v) in col[chunks * 8..].iter_mut().zip(&src[chunks * 8..]) {
        *c = max_abs(*c, v);
    }
}

/// Cache-blocked 32x32 transpose from column-major (`nbx` columns of `nby`) to
/// row-major (`nby` rows of `nbx`), parallelized over row bands for large grids.
fn transpose_col_to_row(col_major: &[f32], nbx: usize, nby: usize) -> Vec<f32> {
    const TILE: usize = 32;
    let mut values = vec![0.0f32; nbx * nby];
    let transpose_band = |br: usize, dst_band: &mut [f32]| {
        let r0 = br * TILE;
        let rh = dst_band.len() / nbx;
        let mut c0 = 0;
        while c0 < nbx {
            let cw = (nbx - c0).min(TILE);
            for c in 0..cw {
                let src_col = &col_major[(c0 + c) * nby + r0..(c0 + c) * nby + r0 + rh];
                for (r, &v) in src_col.iter().enumerate() {
                    dst_band[r * nbx + c0 + c] = v;
                }
            }
            c0 += TILE;
        }
    };
    if nbx * nby >= 16_384 {
        values
            .par_chunks_mut(TILE * nbx)
            .enumerate()
            .for_each(|(br, dst_band)| transpose_band(br, dst_band));
    } else {
        for (br, dst_band) in values.chunks_mut(TILE * nbx).enumerate() {
            transpose_band(br, dst_band);
        }
    }
    values
}

type ColumnTraces = Option<Vec<Option<u32>>>;
type PlaneGrid = (Vec<f32>, Axis, Axis, ColumnTraces, usize);

struct Prepared {
    fixed: Vec<Fixed>,
    kx: usize,
    ky: usize,
    xr: Range<usize>,
    yr: Range<usize>,
}

fn axis(dim: Dim, name: impl Into<String>, labels: Vec<f64>, max_bins: usize) -> Axis {
    let bins = labels.len().min(max_bins);
    Axis {
        dim,
        name: name.into(),
        labels,
        bins,
    }
}

impl<R: ReadAt + 'static> Source<R> {
    /// The positions to fix for the notebook's default picture of this
    /// volume: the first index of the slowest grid axis (and of offset on a pre-stack
    /// grid), leaving crossline and the vertical dim free (roadmap decision 5).
    /// A `(trace, time)` volume is already 2D and fixes nothing.
    pub fn default_fixed(&self) -> Vec<(Dim, usize)> {
        let h = self.dims.len() - 1;
        if h < 2 {
            return Vec::new();
        }
        self.dims[..h]
            .iter()
            .enumerate()
            .filter(|(k, _)| *k != 1)
            .map(|(_, d)| (*d, 0))
            .collect()
    }

    /// Validate `spec` against this source without reading any samples.
    pub fn validate_spec(&self, spec: &PlaneSpec) -> Result<()> {
        self.prepare_spec(spec).map(|_| ())
    }

    /// Read one plane, binned to the pixel grid.
    ///
    /// Only the traces of the plane are read, and only the samples inside the
    /// vertical window (one sample per trace for a time or depth slice). Bins
    /// that hold more than one sample keep the sample of largest magnitude, so
    /// a thin peak survives zooming out.
    pub fn section(&self, spec: &PlaneSpec) -> Result<Section> {
        let p = self.prepare_spec(spec)?;
        let (values, x, y, column_traces, traces_read) = if self.dims[p.ky].is_vertical() {
            self.vertical_section(spec, &p)?
        } else {
            self.slice(spec, &p)?
        };
        Ok(Section {
            width: x.bins,
            height: y.bins,
            p98: p98(&values),
            values,
            x,
            y,
            fixed: p.fixed,
            pixels: (spec.width, spec.height),
            column_traces,
            traces_read,
        })
    }

    fn prepare_spec(&self, spec: &PlaneSpec) -> Result<Prepared> {
        if spec.width == 0 || spec.height == 0 {
            return Err(Error::Empty("pixel grid has no pixels"));
        }
        let mut fixed = Vec::with_capacity(spec.fixed.len());
        for (i, &(dim, index)) in spec.fixed.iter().enumerate() {
            let k = self.axis_of(dim).ok_or(Error::NoDim {
                dim,
                dims: self.dims.clone(),
            })?;
            if spec.fixed[..i].iter().any(|(d, _)| *d == dim) {
                return Err(Error::Duplicate(dim));
            }
            let len = self.coords[k].len();
            if index >= len {
                return Err(Error::Index { dim, index, len });
            }
            fixed.push(Fixed {
                dim,
                index,
                coord: self.coords[k][index],
            });
        }
        // Report fixed dims in volume order, not request order.
        fixed.sort_by_key(|f| self.axis_of(f.dim));
        let free: Vec<usize> = (0..self.dims.len())
            .filter(|&k| !spec.fixed.iter().any(|(f, _)| *f == self.dims[k]))
            .collect();
        if free.len() != 2 {
            return Err(Error::NotTwoD {
                free: free.into_iter().map(|k| self.dims[k]).collect(),
                dims: self.dims.clone(),
            });
        }
        if let Some(live) = &spec.live {
            let want = self.file().layout().n_traces as usize;
            if live.len() != want {
                return Err(Error::Mask {
                    got: live.len(),
                    want,
                });
            }
        }
        if spec.x_step == 0 || spec.y_step == 0 {
            return Err(Error::Empty("x_step and y_step must be at least 1"));
        }
        let (kx, ky) = (free[0], free[1]);
        let (xd, yd) = (self.dims[kx], self.dims[ky]);
        if !yd.is_vertical() && spec.x_coord.is_some() {
            return Err(Error::Empty(
                "x_coord labels a section; a slice has no single trace per column",
            ));
        }
        let xr = Self::window(&spec.x_range, self.coords[kx].len(), xd)?;
        let yr = Self::window(&spec.y_range, self.coords[ky].len(), yd)?;
        Ok(Prepared {
            fixed,
            kx,
            ky,
            xr,
            yr,
        })
    }

    fn hpos(&self, fixed: &[Fixed]) -> Vec<usize> {
        self.dims[..self.dims.len() - 1]
            .iter()
            .map(|d| fixed.iter().find(|f| f.dim == *d).map_or(0, |f| f.index))
            .collect()
    }

    fn live(&self, spec: &PlaneSpec, t: u32) -> bool {
        t != u32::MAX
            && spec
                .live
                .as_ref()
                .is_none_or(|m| m.get(t as usize).copied().unwrap_or(false))
    }

    fn window(range: &Option<Range<usize>>, len: usize, dim: Dim) -> Result<Range<usize>> {
        let r = range.clone().unwrap_or(0..len);
        if r.start >= r.end || r.end > len {
            return Err(Error::Window { dim, len, range: r });
        }
        Ok(r)
    }

    /// Header coordinate of trace `t` for `coord`, scalars applied.
    fn header_coord(&self, coord: Coord, t: u32) -> f64 {
        if t == u32::MAX {
            return f64::NAN;
        }
        let (f, t) = (self.file(), t as usize);
        match coord {
            Coord::Inline => f64::from(f.inline()[t]),
            Coord::Crossline => f64::from(f.crossline()[t]),
            Coord::Offset => f64::from(f.offset()[t]),
            Coord::CdpX => apply_scalar(f.cdp_x()[t], f.scalco()[t]),
            Coord::CdpY => apply_scalar(f.cdp_y()[t], f.scalco()[t]),
        }
    }

    fn slice_axis(
        &self,
        k: usize,
        range: Range<usize>,
        step: usize,
        max_bins: usize,
        sort: bool,
    ) -> Result<(Axis, Vec<usize>)> {
        let dim = self.dims[k];
        let name = label_name(dim);
        let (labels, idx) = prepare_axis(
            self.coords[k].to_vec(),
            (0..self.coords[k].len()).collect(),
            sort,
            name,
            range,
            step,
        )?;
        Ok((axis(dim, name, labels, max_bins), idx))
    }

    fn vertical_section(&self, spec: &PlaneSpec, p: &Prepared) -> Result<PlaneGrid> {
        let (xd, yd) = (self.dims[p.kx], self.dims[p.ky]);
        let mut pos = self.hpos(&p.fixed);
        let traces: Vec<u32> = (0..self.coords[p.kx].len())
            .map(|i| {
                pos[p.kx] = i;
                self.trace_at(&pos)
            })
            .collect();
        let (labels, x_name) = match spec.x_coord {
            None => (self.coords[p.kx].to_vec(), label_name(xd).to_string()),
            Some(c) => (
                traces.iter().map(|&t| self.header_coord(c, t)).collect(),
                c.as_str().to_string(),
            ),
        };
        let (x_labels, traces) = prepare_axis(
            labels,
            traces,
            spec.sort,
            &x_name,
            p.xr.clone(),
            spec.x_step,
        )?;
        let x = axis(xd, x_name, x_labels, spec.width);
        // Samples kept: every y_step-th of the window, read as one span per trace.
        let ys = spec.y_step;
        let y_labels: Vec<f64> = self.coords[p.ky][p.yr.clone()]
            .iter()
            .copied()
            .step_by(ys)
            .collect();
        let y = axis(yd, label_name(yd), y_labels, spec.height);
        let (nbx, nby, ny) = (x.bins, y.bins, y.labels.len());
        let span = p.yr.start..p.yr.start + (ny - 1) * ys + 1;
        let x_edges = bin_edges(traces.len(), nbx);
        let y_edges = bin_edges(ny, nby);
        let (d, reader) = (self.decoder, self.reader());
        if reader.as_bytes().is_none() {
            let ranges: Vec<Range<u64>> = traces
                .iter()
                .copied()
                .filter(|&t| t != u32::MAX && self.live(spec, t))
                .map(|t| d.byte_range(t, span.clone()))
                .collect();
            reader.prefetch(&ranges)?;
        }
        let unbinned_y = ny == nby && ys == 1;
        let need_tmp = !(unbinned_y && nbx == traces.len());
        let tmp_len = if need_tmp { span.len() } else { 0 };
        let mut col_major = vec![f32::NAN; nbx * nby];
        col_major
            .par_chunks_exact_mut(nby)
            .enumerate()
            .try_for_each_init(
                || (Vec::new(), vec![0f32; tmp_len]),
                |(buf, tmp), (b, col)| -> Result<()> {
                    let bin_traces = &traces[x_edges[b]..x_edges[b + 1]];
                    if unbinned_y {
                        let mut first = true;
                        for &t in bin_traces {
                            if t == u32::MAX || !self.live(spec, t) {
                                continue;
                            }
                            if first {
                                d.read(reader, t, span.clone(), buf, DecodeOut::F32(col))?;
                                sanitize_non_finite_inplace(col);
                                first = false;
                            } else {
                                d.read(reader, t, span.clone(), buf, DecodeOut::F32(tmp))?;
                                max_abs_slice(col, tmp);
                            }
                        }
                    } else if ys == 1 {
                        for &t in bin_traces {
                            if t == u32::MAX || !self.live(spec, t) {
                                continue;
                            }
                            d.read(reader, t, span.clone(), buf, DecodeOut::F32(tmp))?;
                            for (yb, c) in col.iter_mut().enumerate() {
                                let mut acc = *c;
                                for &v in &tmp[y_edges[yb]..y_edges[yb + 1]] {
                                    acc = max_abs(acc, v);
                                }
                                *c = acc;
                            }
                        }
                    } else {
                        for &t in bin_traces {
                            if t == u32::MAX || !self.live(spec, t) {
                                continue;
                            }
                            d.read(reader, t, span.clone(), buf, DecodeOut::F32(tmp))?;
                            for (yb, c) in col.iter_mut().enumerate() {
                                let mut acc = *c;
                                for i in y_edges[yb]..y_edges[yb + 1] {
                                    acc = max_abs(acc, tmp[i * ys]);
                                }
                                *c = acc;
                            }
                        }
                    }
                    Ok(())
                },
            )?;
        let values = transpose_col_to_row(&col_major, nbx, nby);
        let traces_read = traces
            .iter()
            .filter(|&&t| t != u32::MAX && self.live(spec, t))
            .count();
        let column_traces = (nbx == traces.len()).then(|| {
            traces
                .iter()
                .map(|&t| (t != u32::MAX && self.live(spec, t)).then_some(t))
                .collect()
        });
        Ok((values, x, y, column_traces, traces_read))
    }

    /// A plane with the vertical dim fixed: one sample from every trace.
    fn slice(&self, spec: &PlaneSpec, p: &Prepared) -> Result<PlaneGrid> {
        let s = p.fixed.last().expect("vertical fixed in a slice").index;
        let (x, x_idx) = self.slice_axis(p.kx, p.xr.clone(), spec.x_step, spec.width, spec.sort)?;
        let (y, y_idx) =
            self.slice_axis(p.ky, p.yr.clone(), spec.y_step, spec.height, spec.sort)?;
        let (nbx, nby) = (x.bins, y.bins);
        let x_edges = bin_edges(x_idx.len(), nbx);
        let y_edges = bin_edges(y_idx.len(), nby);
        let base = self.hpos(&p.fixed);
        let (d, reader) = (self.decoder, self.reader());
        if reader.as_bytes().is_none() {
            let mut pos = base.clone();
            let mut ranges = Vec::with_capacity(y_idx.len().saturating_mul(x_idx.len()));
            for &yi in &y_idx {
                pos[p.ky] = yi;
                for &xi in &x_idx {
                    pos[p.kx] = xi;
                    let t = self.trace_at(&pos);
                    if t != u32::MAX && self.live(spec, t) {
                        ranges.push(d.byte_range(t, s..s + 1));
                    }
                }
            }
            reader.prefetch(&ranges)?;
        }
        let mut values = vec![f32::NAN; nbx * nby];
        let traces_read: usize = values
            .par_chunks_exact_mut(nbx)
            .enumerate()
            .map_init(
                || (Vec::new(), base.clone()),
                |(buf, pos), (b, row)| -> Result<usize> {
                    let (mut read, mut one) = (0usize, [0f32]);
                    for &yi in &y_idx[y_edges[b]..y_edges[b + 1]] {
                        pos[p.ky] = yi;
                        for (xb, cell) in row.iter_mut().enumerate() {
                            let mut acc = *cell;
                            for &xi in &x_idx[x_edges[xb]..x_edges[xb + 1]] {
                                pos[p.kx] = xi;
                                let t = self.trace_at(pos);
                                if t == u32::MAX || !self.live(spec, t) {
                                    continue;
                                }
                                d.read(reader, t, s..s + 1, buf, DecodeOut::F32(&mut one))?;
                                read += 1;
                                acc = max_abs(acc, one[0]);
                            }
                            *cell = acc;
                        }
                    }
                    Ok(read)
                },
            )
            .try_reduce(|| 0usize, |a, b| Ok(a + b))?;
        Ok((values, x, y, None, traces_read))
    }
}

/// Check that `labels` is monotonic (sorting ascending with `items` when `sort`
/// is set, else refusing per X-11), then apply `range` and `step`.
fn prepare_axis<T: Copy>(
    mut labels: Vec<f64>,
    mut items: Vec<T>,
    sort: bool,
    name: &str,
    range: Range<usize>,
    step: usize,
) -> Result<(Vec<f64>, Vec<T>)> {
    let inc = labels.windows(2).all(|w| w[0] <= w[1]);
    let dec = labels.windows(2).all(|w| w[0] >= w[1]);
    if !inc && !dec {
        if !sort {
            return Err(Error::UnsortedCoordinate {
                coord: name.to_string(),
            });
        }
        let mut idx: Vec<usize> = (0..labels.len()).collect();
        idx.sort_by(|a, b| labels[*a].total_cmp(&labels[*b]));
        labels = idx.iter().map(|i| labels[*i]).collect();
        items = idx.iter().map(|i| items[*i]).collect();
    }
    Ok((
        labels[range.clone()]
            .iter()
            .copied()
            .step_by(step)
            .collect(),
        items[range].iter().copied().step_by(step).collect(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bin_edges_match_bin_range() {
        for &(n, bins) in &[(1usize, 1usize), (7, 2), (100, 33), (1000, 1000)] {
            let edges = bin_edges(n, bins);
            assert_eq!(edges.len(), bins + 1);
            for b in 0..bins {
                assert_eq!(edges[b]..edges[b + 1], bin_range(n, bins, b));
            }
        }
    }

    #[test]
    fn simd_max_abs_and_sanitize_match_scalar_bit_for_bit() {
        let special = [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            -0.0,
            0.0,
            f32::from_bits(1),
            -f32::from_bits(1),
            -5.0,
            5.0,
            -5.0001,
            5.0001,
            f32::MAX,
            -f32::MAX,
            1.25,
            -1.25,
            0.5,
            -0.5,
            f32::from_bits(0x7fc0_1234),
            f32::from_bits(0xffc0_5678),
        ];
        // Pairwise exhaustive coverage over all special values (361 pairs, non-multiple of 8).
        let mut a = Vec::new();
        let mut b = Vec::new();
        for &x in &special {
            for &y in &special {
                a.push(x);
                b.push(y);
            }
        }

        // First trace sanitize: equivalent to `max_abs(f32::NAN, a[i])`.
        let mut got_san = a.clone();
        sanitize_non_finite_inplace(&mut got_san);
        let want_san: Vec<f32> = a.iter().map(|&v| max_abs(f32::NAN, v)).collect();
        for (i, (&g, &w)) in got_san.iter().zip(&want_san).enumerate() {
            if w.is_nan() {
                assert!(g.is_nan(), "sanitize idx {i}: expected NaN, got {g}");
            } else {
                assert_eq!(g.to_bits(), w.to_bits(), "sanitize idx {i}");
            }
        }

        // Subsequent trace max_abs_slice against scalar `max_abs`.
        let mut got_max = got_san.clone();
        max_abs_slice(&mut got_max, &b);
        let want_max: Vec<f32> = want_san
            .iter()
            .zip(&b)
            .map(|(&acc, &v)| max_abs(acc, v))
            .collect();
        for (i, (&g, &w)) in got_max.iter().zip(&want_max).enumerate() {
            if w.is_nan() {
                assert!(g.is_nan(), "max_abs idx {i}: expected NaN, got {g}");
            } else {
                assert_eq!(g.to_bits(), w.to_bits(), "max_abs idx {i}");
            }
        }
    }

    #[test]
    fn tiled_transpose_matches_naive_across_shapes() {
        for &(nbx, nby) in &[(1usize, 1usize), (5, 7), (33, 65), (140, 130)] {
            let col_major: Vec<f32> = (0..nbx * nby).map(|i| i as f32).collect();
            let got = transpose_col_to_row(&col_major, nbx, nby);
            let mut want = vec![0.0f32; nbx * nby];
            for c in 0..nbx {
                for r in 0..nby {
                    want[r * nbx + c] = col_major[c * nby + r];
                }
            }
            assert_eq!(got, want, "shape {nbx}x{nby}");
        }
    }
}
