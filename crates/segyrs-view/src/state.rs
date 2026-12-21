//! Viewer state with no window: which plane, which index, zoom, style.
//! The GPU window and the CPU fallback both drive this.

use std::fmt::Write;
use std::ops::Range;
use std::sync::Arc;

use segyrs::ReadAt;
use segyrs_draw::{fmt_num, Colormap, Dim, PlaneSpec, Polarity, Section, Source, Style, Wiggle};

use crate::Region;

/// Arrow and page-key step deltas shared by the GPU and CPU windows.
#[cfg(feature = "window")]
#[repr(i64)]
#[derive(Clone, Copy)]
pub(crate) enum NavKey {
    Left = -1,
    Right = 1,
    PageDown = -10,
    PageUp = 10,
}

/// A plane the toolbar can show: the two free dims and the dim the stepper moves.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlaneKind {
    pub free: [Dim; 2],
    /// Dim the index stepper moves. `None` when the volume is already 2D.
    pub step: Option<Dim>,
}

impl PlaneKind {
    pub fn name(&self) -> String {
        match self.step {
            Some(d) if d.is_vertical() => format!("{d} slice"),
            Some(d) => format!("{d} section"),
            None => format!("{} by {}", self.free[0], self.free[1]),
        }
    }
}

/// Every plane of a volume with these dims, sections first.
pub fn planes(dims: &[Dim]) -> Vec<PlaneKind> {
    let (&v, h) = dims.split_last().expect("a vertical dim");
    let kind = |free, step| PlaneKind { free, step };
    if h.len() < 2 {
        return vec![kind([h[0], v], None)];
    }
    // Sections, then slice, then pre-stack gather if offset is present.
    let mut out = vec![
        kind([h[1], v], Some(h[0])),
        kind([h[0], v], Some(h[1])),
        kind([h[0], h[1]], Some(v)),
    ];
    if h.len() > 2 {
        out.push(kind([h[2], v], Some(h[0])));
    }
    out
}

/// Visible part of each image axis, as fractions of the whole axis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Zoom {
    pub x: (f64, f64),
    pub y: (f64, f64),
}

impl Default for Zoom {
    fn default() -> Self {
        Self {
            x: (0.0, 1.0),
            y: (0.0, 1.0),
        }
    }
}

impl Zoom {
    /// Zoom by `factor` (< 1 zooms in) around the fraction `(fx, fy)` of the view.
    pub fn zoom(&mut self, factor: f64, fx: f64, fy: f64) {
        let one = |r: &mut (f64, f64), f: f64| {
            let w = r.1 - r.0;
            let nw = (w * factor).clamp(1e-6, 1.0);
            let lo = (r.0 + f * w - f * nw).clamp(0.0, 1.0 - nw);
            *r = (lo, lo + nw);
        };
        one(&mut self.x, fx);
        one(&mut self.y, fy);
    }

    /// Pan by a fraction of the current view width and height.
    pub fn pan(&mut self, dx: f64, dy: f64) {
        let one = |r: &mut (f64, f64), d: f64| {
            let w = r.1 - r.0;
            let lo = (r.0 + d * w).clamp(0.0, 1.0 - w);
            *r = (lo, lo + w);
        };
        one(&mut self.x, dx);
        one(&mut self.y, dy);
    }

    /// Fractions of the axis covering positions `r` of `n`.
    pub fn fractions(r: &Range<usize>, n: usize) -> (f64, f64) {
        let n = n.max(1) as f64;
        (r.start as f64 / n, r.end as f64 / n)
    }

    /// Positions of `n` inside the fractions `r`. The tolerance keeps
    /// `range(fractions(a..b, n), n) == a..b` despite rounding.
    pub fn range(r: (f64, f64), n: usize) -> Range<usize> {
        if n == 0 {
            return 0..0;
        }
        const EPS: f64 = 1e-9;
        let lo = ((r.0 * n as f64 + EPS).floor() as usize).min(n.saturating_sub(1));
        let hi = ((r.1 * n as f64 - EPS).ceil() as usize).clamp(lo + 1, n);
        lo..hi
    }
}

/// Everything the window shows, minus the window.
pub struct ViewState<R: ReadAt + 'static> {
    pub source: Arc<Source<R>>,
    pub planes: Vec<PlaneKind>,
    pub plane: usize,
    /// Current position along every dim (only the fixed ones matter).
    pub pos: Vec<usize>,
    pub zoom: Zoom,
    /// Read one position in `steps.0` along x and `steps.1` along y (a stepped
    /// selection). Back to `(1, 1)` when the plane changes.
    pub steps: (usize, usize),
    pub style: Style,
    pub live: Option<Arc<[bool]>>,
    pub section: Option<Arc<Section>>,
    pub error: Option<String>,
}

impl<R: ReadAt + 'static> ViewState<R> {
    /// Start on the plane that `fixed` describes, or the notebook default.
    pub fn new(source: Arc<Source<R>>, fixed: &[(Dim, usize)], style: Style) -> Self {
        let dims = source.dims();
        let planes = planes(dims);
        let fixed = if fixed.is_empty() {
            source.default_fixed()
        } else {
            fixed.to_vec()
        };
        let mut pos = vec![0; dims.len()];
        for &(d, i) in &fixed {
            if let Some(k) = dims.iter().position(|x| *x == d) {
                pos[k] = i;
            }
        }
        let plane = planes
            .iter()
            .position(|p| {
                dims.iter()
                    .filter(|d| !p.free.contains(d))
                    .all(|d| fixed.iter().any(|(f, _)| f == d))
            })
            .unwrap_or(0);
        Self {
            source,
            planes,
            plane,
            pos,
            zoom: Zoom::default(),
            steps: (1, 1),
            style,
            live: None,
            section: None,
            error: None,
        }
    }

    pub fn kind(&self) -> &PlaneKind {
        &self.planes[self.plane]
    }

    pub fn dims(&self) -> &[Dim] {
        self.source.dims()
    }

    pub fn len_of(&self, dim: Dim) -> usize {
        self.source.len_of(dim).unwrap_or(1)
    }

    fn axis_of(&self, dim: Dim) -> Option<usize> {
        self.dims().iter().position(|d| *d == dim)
    }

    /// Fixed dims of the current plane with their positions.
    pub fn fixed(&self) -> Vec<(Dim, usize)> {
        let free = &self.kind().free;
        self.dims()
            .iter()
            .enumerate()
            .filter(|(_, d)| !free.contains(d))
            .map(|(k, d)| (*d, self.pos[k]))
            .collect()
    }

    pub fn index_of(&self, dim: Dim) -> usize {
        self.pos[self.axis_of(dim).unwrap_or(0)]
    }

    pub fn set_index(&mut self, dim: Dim, index: usize) {
        let len = self.len_of(dim);
        if let Some(k) = self.axis_of(dim) {
            self.pos[k] = index.min(len.saturating_sub(1));
        }
    }

    /// Move the stepped dim by `delta`, clamped to the axis.
    pub fn step(&mut self, delta: i64) {
        if let Some(d) = self.kind().step {
            let i = self.index_of(d) as i64 + delta;
            self.set_index(d, i.max(0) as usize);
        }
    }

    pub fn set_plane(&mut self, plane: usize) {
        if plane < self.planes.len() && plane != self.plane {
            self.plane = plane;
            self.zoom = Zoom::default();
            self.steps = (1, 1);
        }
    }

    /// Zoom to `w` on the current plane and decimate by its steps.
    pub fn set_region(&mut self, w: &Region) {
        let [dx, dy] = self.kind().free;
        self.zoom = Zoom {
            x: Zoom::fractions(&w.x, self.len_of(dx)),
            y: Zoom::fractions(&w.y, self.len_of(dy)),
        };
        self.steps = (w.x_step.max(1), w.y_step.max(1));
    }

    /// The request for a plot area of `pixels`, inside the current zoom.
    pub fn spec(&self, pixels: (usize, usize)) -> PlaneSpec {
        let [dx, dy] = self.kind().free;
        let mut spec = PlaneSpec::new(self.fixed(), pixels.0.max(1), pixels.1.max(1));
        spec.x_range = Some(Zoom::range(self.zoom.x, self.len_of(dx)));
        spec.y_range = Some(Zoom::range(self.zoom.y, self.len_of(dy)));
        spec.x_step = self.steps.0;
        spec.y_step = self.steps.1;
        // wiggle_every thins the traces of a section while a wiggle is drawn.
        if self.style.wiggle != Wiggle::Off && dy.is_vertical() {
            spec.x_step = spec.x_step.saturating_mul(self.style.wiggle_every.max(1));
        }
        spec.live = self.live.clone();
        spec
    }

    /// Read the plane for `pixels` now, on the calling thread.
    pub fn load(&mut self, pixels: (usize, usize)) {
        match self.source.section(&self.spec(pixels)) {
            Ok(s) => {
                self.section = Some(Arc::new(s));
                self.error = None;
            }
            Err(e) => self.error = Some(e.to_string()),
        }
    }

    pub fn cycle_colormap(&mut self) {
        let all = Colormap::ALL;
        let i = all
            .iter()
            .position(|&c| c == self.style.colormap)
            .unwrap_or(0);
        self.style.colormap = all[(i + 1) % all.len()];
    }

    pub fn flip_polarity(&mut self) {
        self.style.polarity = match self.style.polarity {
            Polarity::Normal => Polarity::Reversed,
            Polarity::Reversed => Polarity::Normal,
        };
    }

    pub fn cycle_wiggle(&mut self) {
        self.style.wiggle = match self.style.wiggle {
            Wiggle::Off => Wiggle::Line,
            Wiggle::Line => Wiggle::Area,
            Wiggle::Area => Wiggle::Off,
        };
    }

    /// One-line description of the cell under plot pixel `(px, py)`.
    pub fn readout(&self, px: usize, py: usize) -> Option<String> {
        let s = self.section.as_ref()?;
        let (c, r) = s.cell_at(px, py)?;
        let label = |a: &segyrs_draw::Axis, b: usize| {
            let p = a.bin(b);
            let lo = fmt_num(a.labels[p.start]);
            if p.len() == 1 {
                format!("{} {lo}", a.dim)
            } else {
                format!("{} {lo}..{}", a.dim, fmt_num(a.labels[p.end - 1]))
            }
        };
        let v = s.value(c, r);
        let mut out = format!("{}, {}: ", label(&s.x, c), label(&s.y, r));
        if v.is_nan() {
            out.push_str("absent");
        } else {
            let _ = write!(out, "{v} (display f32)");
        }
        // The file value, when the cell is one sample of one trace. One
        // sample is read, so formats f32 cannot hold report exactly.
        let yb = s.y.bin(r);
        if yb.len() == 1 {
            if let Some(exact) = s
                .column_traces
                .as_ref()
                .and_then(|cols| cols.get(c).copied().flatten())
                .and_then(|t| {
                    let want = s.y.labels[yb.start];
                    let k = self
                        .source
                        .coords(s.y.dim)?
                        .iter()
                        .position(|&v| v == want)?;
                    self.source.sample_f64(t, k).ok()
                })
            {
                let _ = write!(out, ", file value {exact}");
            }
        }
        Some(out)
    }
}
