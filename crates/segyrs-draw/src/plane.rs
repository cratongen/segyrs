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
        let (d, reader) = (self.decoder, self.reader());
        let columns: Vec<Vec<f32>> = (0..nbx)
            .into_par_iter()
            .map_init(
                || (Vec::new(), vec![0f32; span.len()]),
                |(buf, tmp), b| -> Result<Vec<f32>> {
                    let mut col = vec![f32::NAN; nby];
                    for &t in &traces[bin_range(traces.len(), nbx, b)] {
                        if t == u32::MAX || !self.live(spec, t) {
                            continue;
                        }
                        d.read(reader, t, span.clone(), buf, DecodeOut::F32(tmp))?;
                        for (yb, c) in col.iter_mut().enumerate() {
                            for i in bin_range(ny, nby, yb) {
                                *c = max_abs(*c, tmp[i * ys]);
                            }
                        }
                    }
                    Ok(col)
                },
            )
            .collect::<Result<_>>()?;
        let mut values = vec![f32::NAN; nbx * nby];
        for (c, col) in columns.iter().enumerate() {
            for (r, &v) in col.iter().enumerate() {
                values[r * nbx + c] = v;
            }
        }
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
        let base = self.hpos(&p.fixed);
        let (d, reader) = (self.decoder, self.reader());
        let rows: Vec<(Vec<f32>, usize)> = (0..nby)
            .into_par_iter()
            .map_init(
                || (Vec::new(), base.clone()),
                |(buf, pos), b| -> Result<(Vec<f32>, usize)> {
                    let mut row = vec![f32::NAN; nbx];
                    let (mut read, mut one) = (0usize, [0f32]);
                    for &yi in &y_idx[bin_range(y_idx.len(), nby, b)] {
                        pos[p.ky] = yi;
                        for (xb, cell) in row.iter_mut().enumerate() {
                            for &xi in &x_idx[bin_range(x_idx.len(), nbx, xb)] {
                                pos[p.kx] = xi;
                                let t = self.trace_at(pos);
                                if t == u32::MAX || !self.live(spec, t) {
                                    continue;
                                }
                                d.read(reader, t, s..s + 1, buf, DecodeOut::F32(&mut one))?;
                                read += 1;
                                *cell = max_abs(*cell, one[0]);
                            }
                        }
                    }
                    Ok((row, read))
                },
            )
            .collect::<Result<_>>()?;
        let traces_read = rows.iter().map(|(_, n)| n).sum();
        let values: Vec<f32> = rows.into_iter().flat_map(|(r, _)| r).collect();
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
