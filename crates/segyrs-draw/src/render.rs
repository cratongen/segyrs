//! Float grid to RGBA: LUT, absent-cell hatch, wiggles, frame, ticks, PNG.

use std::sync::Arc;

use rayon::prelude::*;
use segyrs::{apply_scalar, ReadAt};
use tiny_skia::{FillRule, Paint, PathBuilder, Pixmap, Stroke, Transform};

use crate::clip::usable;
use crate::color::{lut_index, map_row_rgba, map_values_rgba, Polarity, Style, Wiggle};
use crate::font;
use crate::plane::{fmt_num, PlaneSpec, Section};
use crate::source::{Dim, Source};
use crate::{Error, Result};

/// Margins around the plot area in pixels: left, right, top, bottom.
pub const MARGINS: (usize, usize, usize, usize) = (64, 16, 28, 40);

/// Plot-area cap for a notebook image. A product limit so a notebook does not
/// embed a full-resolution section; it is not a throughput figure.
pub const NOTEBOOK_PIXELS: (usize, usize) = (800, 480);

/// Narrowest trace spacing, in pixels, at which wiggles are drawn. Below it
/// wiggles merge into a black box, so only density is painted, and
/// [`wiggle_note`] says so in the caption and the text.
pub const WIGGLE_MIN_SPACING: f32 = 3.0;

const INK: [u8; 4] = [0, 0, 0, 255];
const HATCH: [[u8; 4]; 2] = [[205, 205, 205, 255], [242, 242, 242, 255]];

/// An RGBA8 image, row-major, not premultiplied.
#[derive(Clone, Debug)]
pub struct Image {
    pub width: usize,
    pub height: usize,
    pub rgba: Vec<u8>,
}

impl Image {
    fn new(pw: usize, ph: usize) -> Self {
        let (ml, mr, mt, mb) = MARGINS;
        let (width, height) = (pw + ml + mr, ph + mt + mb);
        Self {
            width,
            height,
            rgba: vec![255; width * height * 4],
        }
    }

    /// Allocate a zero-filled image buffer (OS zero pages for large frames) so
    /// the parallel renderer can initialize margins and plot pixels in one pass.
    fn new_zeroed(pw: usize, ph: usize) -> Self {
        let (ml, mr, mt, mb) = MARGINS;
        let (width, height) = (pw + ml + mr, ph + mt + mb);
        Self {
            width,
            height,
            rgba: vec![0; width * height * 4],
        }
    }

    fn put(&mut self, x: i64, y: i64, c: [u8; 4]) {
        if x >= 0 && y >= 0 && (x as usize) < self.width && (y as usize) < self.height {
            let i = (y as usize * self.width + x as usize) * 4;
            self.rgba[i..i + 4].copy_from_slice(&c);
        }
    }

    fn text(&mut self, s: &str, x: i64, y: i64) {
        font::draw(s, x, y, |px, py| self.put(px, py, INK));
    }

    /// Encode as an 8-bit RGBA PNG.
    pub fn to_png(&self) -> Result<Vec<u8>> {
        let mut out = Vec::with_capacity(self.rgba.len() / 4);
        {
            let mut enc = png::Encoder::new(&mut out, self.width as u32, self.height as u32);
            enc.set_color(png::ColorType::Rgba);
            enc.set_depth(png::BitDepth::Eight);
            let mut w = enc.write_header().map_err(|e| Error::Png(e.to_string()))?;
            w.write_image_data(&self.rgba)
                .map_err(|e| Error::Png(e.to_string()))?;
        }
        Ok(out)
    }
}

/// The clip the LUT uses: the explicit clip, else the section's p98, divided
/// by the gain. Always finite and positive.
pub fn effective_clip(section: &Section, style: &Style) -> f32 {
    let base = usable(style.clip.or(section.p98), &section.values);
    let gain = if style.gain.is_finite() && style.gain > 0.0 {
        style.gain
    } else {
        1.0
    };
    let eff = base / gain;
    if eff.is_finite() && eff > 0.0 {
        eff
    } else {
        base
    }
}

/// Horizontal wiggle displacement in pixels for sample `v`, effective `clip`,
/// maximum excursion `exc`, and polarity `flip` (`true` for reversed).
/// NaN values produce `0.0`.
#[inline]
pub fn wiggle_displacement(v: f32, clip: f32, exc: f32, flip: bool) -> f32 {
    if v.is_nan() {
        0.0
    } else {
        let sign = if flip { -1.0 } else { 1.0 };
        (v * sign / clip).clamp(-1.0, 1.0) * exc
    }
}

fn clip_text(clip: f32, style: &Style, auto: &str) -> String {
    let src = if style.clip.is_some() { "set" } else { auto };
    format!("clip ±{} ({src})", fmt_num(f64::from(clip)))
}

/// Draw a section with its axes. The plot area is `section.pixels`.
pub fn render(section: &Section, style: &Style) -> Image {
    render_inner(
        section,
        style,
        effective_clip(section, style),
        wiggle_note(section, style).as_deref(),
    )
}

#[inline]
fn fill_line_margins(line: &mut [u8], ml: usize, pw: usize) {
    line[..ml * 4].fill(255);
    line[(ml + pw) * 4..].fill(255);
}

#[inline]
fn expand_mapped_row(
    mapped: &[[u8; 4]],
    cols: &[usize],
    plot: &mut [u8],
    has_nan: bool,
    py: usize,
) {
    if !has_nan {
        for (&col, out_px) in cols.iter().zip(plot.chunks_exact_mut(4)) {
            out_px.copy_from_slice(&mapped[col]);
        }
    } else {
        for (px, (&col, out_px)) in cols.iter().zip(plot.chunks_exact_mut(4)).enumerate() {
            let c = mapped[col];
            if c[3] == 0 {
                out_px.copy_from_slice(&HATCH[((px + py) / 4) & 1]);
            } else {
                out_px.copy_from_slice(&c);
            }
        }
    }
}

fn render_inner(section: &Section, style: &Style, clip: f32, note: Option<&str>) -> Image {
    let (pw, ph) = section.pixels;
    let (ml, _, mt, _) = MARGINS;
    let mut img = Image::new_zeroed(pw, ph);
    let stride = img.width * 4;
    img.rgba[..mt * stride].fill(255);
    img.rgba[(mt + ph) * stride..].fill(255);

    let plot_band = &mut img.rgba[mt * stride..(mt + ph) * stride];
    let sw = section.width;
    let sh = section.height;
    let lut = style.colormap.lut();

    if pw == 0 || ph == 0 || sw == 0 || sh == 0 {
        plot_band.fill(255);
    } else if !style.density {
        if sw == pw {
            plot_band
                .par_chunks_exact_mut(stride)
                .enumerate()
                .for_each(|(py, line)| {
                    line.fill(255);
                    let row = if sh == ph { py } else { py * sh / ph };
                    let src = &section.values[row * sw..(row + 1) * sw];
                    let plot = &mut line[ml * 4..(ml + pw) * 4];
                    for (px, (&v, out_px)) in src.iter().zip(plot.chunks_exact_mut(4)).enumerate() {
                        if v.is_nan() {
                            out_px.copy_from_slice(&HATCH[((px + py) / 4) & 1]);
                        }
                    }
                });
        } else {
            let cols: Vec<usize> = (0..pw).map(|px| px * sw / pw).collect();
            plot_band
                .par_chunks_exact_mut(stride)
                .enumerate()
                .for_each(|(py, line)| {
                    line.fill(255);
                    let row = if sh == ph { py } else { py * sh / ph };
                    let src = &section.values[row * sw..(row + 1) * sw];
                    let plot = &mut line[ml * 4..(ml + pw) * 4];
                    for (px, (&col, out_px)) in
                        cols.iter().zip(plot.chunks_exact_mut(4)).enumerate()
                    {
                        if src[col].is_nan() {
                            out_px.copy_from_slice(&HATCH[((px + py) / 4) & 1]);
                        }
                    }
                });
        }
    } else if sh < ph {
        // Vertical upsampling: partition scanlines into disjoint bands per unique source row
        // so non-NaN rows render once and duplicate via memcpy.
        let mut bands: Vec<(usize, usize, &mut [u8])> = Vec::with_capacity(sh);
        let mut rest = plot_band;
        for row in 0..sh {
            let py_start = (row as u128 * ph as u128).div_ceil(sh as u128) as usize;
            let py_end = ((row as u128 + 1) * ph as u128).div_ceil(sh as u128) as usize;
            let (band, tail) = rest.split_at_mut((py_end - py_start) * stride);
            bands.push((row, py_start, band));
            rest = tail;
        }
        if sw == pw {
            bands.into_par_iter().for_each(|(row, py_start, band)| {
                let src = &section.values[row * sw..(row + 1) * sw];
                let (first, tail) = band.split_at_mut(stride);
                fill_line_margins(first, ml, pw);
                let has_nan = map_row_rgba(
                    src,
                    &mut first[ml * 4..(ml + pw) * 4],
                    clip,
                    style.polarity,
                    lut,
                    &HATCH,
                    py_start,
                );
                for (off, dst_line) in tail.chunks_exact_mut(stride).enumerate() {
                    dst_line.copy_from_slice(first);
                    if has_nan {
                        let py = py_start + 1 + off;
                        let plot = &mut dst_line[ml * 4..(ml + pw) * 4];
                        for (px, (&v, out_px)) in
                            src.iter().zip(plot.chunks_exact_mut(4)).enumerate()
                        {
                            if v.is_nan() {
                                out_px.copy_from_slice(&HATCH[((px + py) / 4) & 1]);
                            }
                        }
                    }
                }
            });
        } else if sw < pw {
            let cols: Vec<usize> = (0..pw).map(|px| px * sw / pw).collect();
            bands.into_par_iter().for_each_init(
                || vec![[0u8; 4]; sw],
                |mapped, (row, py_start, band)| {
                    let src = &section.values[row * sw..(row + 1) * sw];
                    let has_nan = map_values_rgba(src, mapped, clip, style.polarity, lut);
                    let (first, tail) = band.split_at_mut(stride);
                    fill_line_margins(first, ml, pw);
                    expand_mapped_row(
                        mapped,
                        &cols,
                        &mut first[ml * 4..(ml + pw) * 4],
                        has_nan,
                        py_start,
                    );
                    for (off, dst_line) in tail.chunks_exact_mut(stride).enumerate() {
                        dst_line.copy_from_slice(first);
                        if has_nan {
                            let py = py_start + 1 + off;
                            let plot = &mut dst_line[ml * 4..(ml + pw) * 4];
                            for (px, (&col, out_px)) in
                                cols.iter().zip(plot.chunks_exact_mut(4)).enumerate()
                            {
                                if mapped[col][3] == 0 {
                                    out_px.copy_from_slice(&HATCH[((px + py) / 4) & 1]);
                                }
                            }
                        }
                    }
                },
            );
        } else {
            let cols: Vec<usize> = (0..pw).map(|px| px * sw / pw).collect();
            bands.into_par_iter().for_each(|(row, py_start, band)| {
                let src = &section.values[row * sw..(row + 1) * sw];
                for (off, line) in band.chunks_exact_mut(stride).enumerate() {
                    let py = py_start + off;
                    fill_line_margins(line, ml, pw);
                    let plot = &mut line[ml * 4..(ml + pw) * 4];
                    for (px, (&col, out_px)) in
                        cols.iter().zip(plot.chunks_exact_mut(4)).enumerate()
                    {
                        let c = match lut_index(src[col], clip, style.polarity) {
                            Some(i) => lut[i as usize],
                            None => HATCH[((px + py) / 4) & 1],
                        };
                        out_px.copy_from_slice(&c);
                    }
                }
            });
        }
    } else if sw == pw {
        plot_band
            .par_chunks_exact_mut(stride)
            .enumerate()
            .for_each(|(py, line)| {
                fill_line_margins(line, ml, pw);
                let row = if sh == ph { py } else { py * sh / ph };
                let src = &section.values[row * sw..(row + 1) * sw];
                map_row_rgba(
                    src,
                    &mut line[ml * 4..(ml + pw) * 4],
                    clip,
                    style.polarity,
                    lut,
                    &HATCH,
                    py,
                );
            });
    } else if sw < pw {
        let cols: Vec<usize> = (0..pw).map(|px| px * sw / pw).collect();
        plot_band
            .par_chunks_exact_mut(stride)
            .enumerate()
            .for_each_init(
                || vec![[0u8; 4]; sw],
                |mapped, (py, line)| {
                    fill_line_margins(line, ml, pw);
                    let row = if sh == ph { py } else { py * sh / ph };
                    let src = &section.values[row * sw..(row + 1) * sw];
                    let has_nan = map_values_rgba(src, mapped, clip, style.polarity, lut);
                    expand_mapped_row(mapped, &cols, &mut line[ml * 4..(ml + pw) * 4], has_nan, py);
                },
            );
    } else {
        let cols: Vec<usize> = (0..pw).map(|px| px * sw / pw).collect();
        plot_band
            .par_chunks_exact_mut(stride)
            .enumerate()
            .for_each(|(py, line)| {
                fill_line_margins(line, ml, pw);
                let row = if sh == ph { py } else { py * sh / ph };
                let src = &section.values[row * sw..(row + 1) * sw];
                let plot = &mut line[ml * 4..(ml + pw) * 4];
                for (px, (&col, out_px)) in cols.iter().zip(plot.chunks_exact_mut(4)).enumerate() {
                    let c = match lut_index(src[col], clip, style.polarity) {
                        Some(i) => lut[i as usize],
                        None => HATCH[((px + py) / 4) & 1],
                    };
                    out_px.copy_from_slice(&c);
                }
            });
    }

    if style.wiggle != Wiggle::Off {
        draw_wiggles(&mut img, section, style, clip);
    }
    let title = format!(
        "{}   {}   {}",
        section.title(),
        clip_text(clip, style, "p98 of view"),
        style.colormap.as_str()
    );
    draw_chrome(&mut img, pw, ph, &title, &section.x.name, &section.y.name);
    draw_ticks(&mut img, &section.x.labels, pw, Some(ph), |v| {
        label_pixel(&section.x.labels, v, pw)
    });
    draw_ticks(&mut img, &section.y.labels, ph, None, |v| {
        label_pixel(&section.y.labels, v, ph)
    });
    if let Some(note) = note {
        img.text(note, ml as i64, 16);
    }
    img
}

/// What happened to a requested wiggle: why it fell back to density (#83),
/// or how it was decimated. `None` when no wiggle was asked for.
pub fn wiggle_note(section: &Section, style: &Style) -> Option<String> {
    if style.wiggle == Wiggle::Off {
        return None;
    }
    let shown = if style.density {
        "showing density"
    } else {
        "showing nothing"
    };
    if !section.y.dim.is_vertical() {
        return Some(format!("wiggle needs time or depth free; {shown}"));
    }
    let n = section.x.labels.len();
    let pw = section.pixels.0;
    let every = style.wiggle_every.max(1);
    if section.column_traces.is_none() || (pw as f32 / section.width as f32) < WIGGLE_MIN_SPACING {
        let more = (n as f32 * WIGGLE_MIN_SPACING / pw as f32).ceil() as usize;
        return Some(format!(
            "wiggle needs >= {WIGGLE_MIN_SPACING} px per trace ({n} traces on {pw} px); {shown}; try wiggle_every={}",
            every * more.max(2)
        ));
    }
    (every > 1).then(|| format!("wiggle_every={every}: one trace in {every}"))
}

/// Exact `x / 255` for all `x` in `0..=65025` (max `255 * 255`).
#[inline]
fn div_255(x: u32) -> u32 {
    (x + 1 + (x >> 8)) >> 8
}

#[inline]
fn composite_pixels(dst: &mut [u8], src: &[u8]) {
    for (d, s) in dst.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
        let a = u32::from(s[3]);
        if a == 0 {
            continue;
        }
        let inv_a = 255 - a;
        for (dc, &sc) in d[..3].iter_mut().zip(&s[..3]) {
            *dc = (u32::from(sc) + div_255(u32::from(*dc) * inv_a)).min(255) as u8;
        }
    }
}

/// Wiggle (and variable area) per trace, only when each trace owns at least
/// [`WIGGLE_MIN_SPACING`] pixels and the grid is one column per trace.
fn draw_wiggles(img: &mut Image, s: &Section, style: &Style, clip: f32) {
    let Some(traces) = &s.column_traces else {
        return;
    };
    if s.height == 0 {
        return;
    }
    let (pw, ph) = s.pixels;
    let spacing = pw as f32 / s.width as f32;
    if spacing < WIGGLE_MIN_SPACING {
        return;
    }
    let Some(mut pm) = Pixmap::new(pw as u32, ph as u32) else {
        return;
    };
    let exc = style.xcur * spacing;
    let flip = style.polarity == Polarity::Reversed;
    let mut paint = Paint::default();
    paint.set_color_rgba8(0, 0, 0, 255);
    paint.anti_alias = true;
    let stroke = Stroke {
        width: 1.0,
        ..Stroke::default()
    };
    let row_y: Vec<f32> = (0..s.height)
        .map(|r| (r as f32 + 0.5) * ph as f32 / s.height as f32)
        .collect();
    let mut dx = vec![0.0f32; s.height];
    for (c, t) in traces.iter().enumerate() {
        if t.is_none() {
            continue;
        }
        let xc = (c as f32 + 0.5) * spacing;
        for (r, d) in dx.iter_mut().enumerate() {
            *d = wiggle_displacement(s.values[r * s.width + c], clip, exc, flip);
        }
        if style.wiggle == Wiggle::Area {
            // Positive lobes, with the zero crossings interpolated.
            let mut pb = PathBuilder::with_capacity(2 * s.height + 3, 2 * s.height + 2);
            pb.move_to(xc, row_y[0]);
            for r in 0..s.height {
                if r > 0 && (dx[r - 1] > 0.0) != (dx[r] > 0.0) {
                    let f = dx[r - 1] / (dx[r - 1] - dx[r]);
                    pb.line_to(xc, row_y[r - 1] + f * (row_y[r] - row_y[r - 1]));
                }
                pb.line_to(xc + dx[r].max(0.0), row_y[r]);
            }
            pb.line_to(xc, row_y[s.height - 1]);
            pb.close();
            if let Some(path) = pb.finish() {
                pm.fill_path(
                    &path,
                    &paint,
                    FillRule::Winding,
                    Transform::identity(),
                    None,
                );
            }
        }
        let cap = s.height.max(2);
        let mut pb = PathBuilder::with_capacity(cap, cap);
        pb.move_to(xc + dx[0], row_y[0]);
        for (r, &d) in dx.iter().enumerate().skip(1) {
            pb.line_to(xc + d, row_y[r]);
        }
        if s.height == 1 {
            pb.line_to(xc + dx[0], row_y[0] + 1.0);
        }
        if let Some(path) = pb.finish() {
            pm.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
        }
    }
    // Composite the premultiplied pixmap over the plot area in parallel,
    // skipping transparent 8-pixel (32-byte) spans.
    let (ml, _, mt, _) = MARGINS;
    let dst_stride = img.width * 4;
    let src_stride = pw * 4;
    img.rgba[mt * dst_stride..(mt + ph) * dst_stride]
        .par_chunks_exact_mut(dst_stride)
        .zip(pm.data().par_chunks_exact(src_stride))
        .for_each(|(dst_line, src_line)| {
            let dst_plot = &mut dst_line[ml * 4..(ml + pw) * 4];
            let mut dst_chunks = dst_plot.chunks_exact_mut(32);
            let mut src_chunks = src_line.chunks_exact(32);
            for (d32, s32) in dst_chunks.by_ref().zip(src_chunks.by_ref()) {
                let any = u64::from_ne_bytes(s32[0..8].try_into().unwrap())
                    | u64::from_ne_bytes(s32[8..16].try_into().unwrap())
                    | u64::from_ne_bytes(s32[16..24].try_into().unwrap())
                    | u64::from_ne_bytes(s32[24..32].try_into().unwrap());
                if any == 0 {
                    continue;
                }
                composite_pixels(d32, s32);
            }
            composite_pixels(dst_chunks.into_remainder(), src_chunks.remainder());
        });
}

fn draw_chrome(img: &mut Image, pw: usize, ph: usize, title: &str, x_name: &str, y_name: &str) {
    let (ml, _, mt, _) = MARGINS;
    let (l, t, r, b) = (
        ml as i64 - 1,
        mt as i64 - 1,
        (ml + pw) as i64,
        (mt + ph) as i64,
    );
    for x in l..=r {
        img.put(x, t, INK);
        img.put(x, b, INK);
    }
    for y in t..=b {
        img.put(l, y, INK);
        img.put(r, y, INK);
    }
    img.text(title, ml as i64, 4);
    img.text(y_name, 4, 16);
    img.text(
        x_name,
        (ml + pw / 2) as i64 - font::width(x_name) as i64 / 2,
        (mt + ph + 26) as i64,
    );
}

/// Fractional pixel of coordinate `v` along an axis whose data positions
/// carry `labels` (monotonic), drawn over `pixels`. `None` outside the axis.
fn label_pixel(labels: &[f64], v: f64, pixels: usize) -> Option<f64> {
    let n = labels.len();
    if n == 0 {
        return None;
    }
    let scale = pixels as f64 / n as f64;
    if n == 1 {
        return (v == labels[0]).then_some(0.5 * scale);
    }
    let inc = labels[n - 1] >= labels[0];
    let (lo, hi) = (labels[0].min(labels[n - 1]), labels[0].max(labels[n - 1]));
    if !(lo..=hi).contains(&v) {
        return None;
    }
    // First position whose label is at or past v in drawing order.
    let k = labels.partition_point(|l| if inc { *l < v } else { *l > v });
    let p = if k == 0 {
        0.0
    } else {
        let (a, b) = (labels[k - 1], labels[k.min(n - 1)]);
        (k - 1) as f64 + if b != a { (v - a) / (b - a) } else { 0.0 }
    };
    Some((p + 0.5) * scale)
}

/// Round tick values over `[lo, hi]`, at most about `max` of them. An axis of
/// whole numbers (line numbers, trace numbers) never gets a fractional step.
pub fn tick_values(lo: f64, hi: f64, max: usize, whole: bool) -> (Vec<f64>, f64) {
    if !(lo.is_finite() && hi.is_finite()) {
        return (Vec::new(), 1.0);
    }
    let (lo, hi) = (lo.min(hi), lo.max(hi));
    let norm = |x: f64| if x == 0.0 { 0.0 } else { x };
    if hi == lo || max == 0 {
        return (vec![norm(lo)], 1.0);
    }
    let span = hi - lo;
    let raw = if span.is_finite() {
        span / max as f64
    } else {
        hi / max as f64 - lo / max as f64
    };
    if !raw.is_finite() || raw <= 0.0 {
        return (vec![norm(lo)], 1.0);
    }
    let mag = 10f64.powf(raw.log10().floor());
    if !mag.is_finite() || mag <= 0.0 {
        return (vec![norm(lo)], 1.0);
    }
    let step = [1.0, 2.0, 5.0, 10.0]
        .iter()
        .map(|m| m * mag)
        .find(|s| s.is_finite() && *s >= raw)
        .unwrap_or(raw);
    let step = if whole { step.max(1.0) } else { step };
    if !step.is_finite() || step <= 0.0 {
        return (vec![norm(lo)], 1.0);
    }
    let mut v = (lo / step).ceil() * step;
    if !v.is_finite() {
        return (vec![norm(lo)], step);
    }
    let limit = max.saturating_mul(4).max(16);
    let lo_tol = if (lo - step * 1e-9).is_finite() {
        lo - step * 1e-9
    } else {
        lo
    };
    let hi_tol = if (hi + step * 1e-9).is_finite() {
        hi + step * 1e-9
    } else {
        hi
    };
    let mut out = Vec::new();
    let mut steps = 0;
    while v <= hi_tol && steps < limit {
        steps += 1;
        if v >= lo_tol {
            let tick = if v.abs() < step * 1e-9 { 0.0 } else { v };
            if out.last().is_none_or(|&prev| tick > prev) {
                out.push(tick);
            }
        }
        let next = v + step;
        if !next.is_finite() || next <= v {
            break;
        }
        v = next;
    }
    (out, step)
}

fn tick_label(v: f64, step: f64) -> String {
    let d = if step >= 1.0 && step.fract() == 0.0 {
        0
    } else {
        (-step.log10().floor()).max(0.0) as usize + 1
    };
    let s = format!("{v:.d$}");
    if d > 0 {
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        s
    }
}

fn draw_ticks(
    img: &mut Image,
    labels: &[f64],
    span: usize,
    bottom: Option<usize>,
    to_px: impl Fn(f64) -> Option<f64>,
) {
    let (ml, _, mt, _) = MARGINS;
    let (a, b) = (
        labels.first().copied().unwrap_or(0.0),
        labels.last().copied().unwrap_or(0.0),
    );
    let whole = labels.len() > 2 && labels.iter().all(|v| v.fract() == 0.0);
    let step_px = if bottom.is_some() { 70 } else { 40 };
    let (ticks, step) = tick_values(a, b, (span / step_px).max(2), whole);
    for v in ticks {
        let Some(p) = to_px(v) else { continue };
        let s = tick_label(v, step);
        let w = font::width(&s) as i64;
        if let Some(ph) = bottom {
            let (x, base) = (ml as i64 + p as i64, (mt + ph) as i64);
            (1..=4).for_each(|d| img.put(x, base + d, INK));
            img.text(&s, x - w / 2, base + 7);
        } else {
            let (y, left) = (mt as i64 + p as i64, ml as i64 - 1);
            (1..=4).for_each(|d| img.put(left - d, y, INK));
            img.text(&s, left - 7 - w, y - 3);
        }
    }
}

/// A rendered section: PNG bytes, a one-line description for `text/plain`,
/// and the float grid it came from.
#[derive(Clone, Debug)]
pub struct Picture {
    pub png: Vec<u8>,
    pub text: String,
    pub section: Section,
    /// [`wiggle_note`]: why a requested wiggle fell back to density, or its
    /// decimation. Also in `text` and on the image.
    pub note: Option<String>,
}

/// Read one plane, colour it and encode it.
pub fn picture<R: ReadAt + 'static>(
    source: &Source<R>,
    spec: &PlaneSpec,
    style: &Style,
) -> Result<Picture> {
    let section = if style.wiggle != Wiggle::Off && style.wiggle_every > 1 {
        if spec.fixed.iter().any(|(d, _)| d.is_vertical()) {
            return Err(Error::Empty(
                "wiggle_every needs a section with time or depth free, not a slice",
            ));
        }
        let mut spec = spec.clone();
        spec.x_step = spec.x_step.saturating_mul(style.wiggle_every);
        source.section(&spec)?
    } else {
        source.section(spec)?
    };
    let clip = effective_clip(&section, style);
    let note = wiggle_note(&section, style);
    let png = render_inner(&section, style, clip, note.as_deref()).to_png()?;
    let title = if section.fixed.is_empty() {
        "whole volume".to_string()
    } else {
        section.title()
    };
    let pol = if style.polarity == Polarity::Reversed {
        ", reversed"
    } else {
        ""
    };
    let wig = match (style.wiggle, &note) {
        (_, Some(n)) => format!(" | {n}"),
        (Wiggle::Off, None) => String::new(),
        (Wiggle::Area, None) => " | area".to_string(),
        (Wiggle::Line, None) => " | wiggle".to_string(),
    };
    let text = format!(
        "segyrs section: {title} | x {} ({} positions), y {} ({} positions) | grid {}x{} | {} | {}{pol}{wig}",
        section.x.name,
        section.x.labels.len(),
        section.y.name,
        section.y.labels.len(),
        section.width,
        section.height,
        clip_text(clip, style, "p98 of drawn view"),
        style.colormap.as_str(),
    );
    Ok(Picture {
        png,
        text,
        section,
        note,
    })
}

/// The notebook image of one plane: plot area capped at [`NOTEBOOK_PIXELS`],
/// grey, normal polarity, p98 unless `clip` is set. A selection that leaves
/// more than two dims free is refused with [`Error::NotTwoD`], which names
/// the `sel` calls that make a plane.
pub fn notebook<R: ReadAt + 'static>(
    source: &Source<R>,
    fixed: &[(Dim, usize)],
    clip: Option<f32>,
    live: Option<Arc<[bool]>>,
) -> Result<Picture> {
    let mut spec = PlaneSpec::new(fixed.to_vec(), NOTEBOOK_PIXELS.0, NOTEBOOK_PIXELS.1);
    spec.live = live;
    picture(
        source,
        &spec,
        &Style {
            clip,
            ..Style::default()
        },
    )
}

/// A map of `cdp_x` against `cdp_y` (scalars applied), one dot per trace,
/// equal scale on both axes. It reads trace headers only, which the open
/// already scanned: no sample byte is read.
pub fn map_image<R: ReadAt + 'static>(source: &Source<R>, pw: usize, ph: usize) -> Result<Image> {
    if pw == 0 || ph == 0 {
        return Err(Error::Empty("pixel grid has no pixels"));
    }
    let f = source.file();
    let (cdp_x, cdp_y, scalco) = (f.cdp_x(), f.cdp_y(), f.scalco());
    let n = cdp_x.len().min(cdp_y.len()).min(scalco.len());
    if n == 0 {
        return Err(Error::Empty("no traces to map"));
    }
    let (x0, x1, y0, y1) = (0..n)
        .into_par_iter()
        .with_min_len(16_384)
        .fold(
            || {
                (
                    f64::INFINITY,
                    f64::NEG_INFINITY,
                    f64::INFINITY,
                    f64::NEG_INFINITY,
                )
            },
            |(x0, x1, y0, y1), i| {
                let s = scalco[i];
                let x = apply_scalar(cdp_x[i], s);
                let y = apply_scalar(cdp_y[i], s);
                (x0.min(x), x1.max(x), y0.min(y), y1.max(y))
            },
        )
        .reduce(
            || {
                (
                    f64::INFINITY,
                    f64::NEG_INFINITY,
                    f64::INFINITY,
                    f64::NEG_INFINITY,
                )
            },
            |(ax0, ax1, ay0, ay1), (bx0, bx1, by0, by1)| {
                (ax0.min(bx0), ax1.max(bx1), ay0.min(by0), ay1.max(by1))
            },
        );
    let pad = 0.05 * (x1 - x0).max(y1 - y0).max(1.0);
    let scale = (pw as f64 / (x1 - x0 + 2.0 * pad)).min(ph as f64 / (y1 - y0 + 2.0 * pad));
    let (cx, cy) = ((x0 + x1) / 2.0, (y0 + y1) / 2.0);
    let to_x = move |v: f64| (v - cx) * scale + pw as f64 / 2.0;
    let to_y = move |v: f64| ph as f64 / 2.0 - (v - cy) * scale;
    let (ml, _, mt, _) = MARGINS;
    let mut img = Image::new(pw, ph);
    for ((&raw_x, &raw_y), &s) in cdp_x[..n].iter().zip(&cdp_y[..n]).zip(&scalco[..n]) {
        let x = apply_scalar(raw_x, s);
        let y = apply_scalar(raw_y, s);
        let (px, py) = (to_x(x) as i64, to_y(y) as i64);
        for dy in -1..=1 {
            for dx in -1..=1 {
                let (qx, qy) = (px + dx, py + dy);
                if (0..pw as i64).contains(&qx) && (0..ph as i64).contains(&qy) {
                    img.put(ml as i64 + qx, mt as i64 + qy, INK);
                }
            }
        }
    }
    draw_chrome(
        &mut img,
        pw,
        ph,
        &format!("map of {n} traces (headers only)"),
        "cdp_x",
        "cdp_y",
    );
    let xl = [cx - pw as f64 / 2.0 / scale, cx + pw as f64 / 2.0 / scale];
    let yl = [cy + ph as f64 / 2.0 / scale, cy - ph as f64 / 2.0 / scale];
    draw_ticks(&mut img, &xl, pw, Some(ph), |v| {
        (xl[0]..=xl[1]).contains(&v).then(|| to_x(v))
    });
    draw_ticks(&mut img, &yl, ph, None, |v| {
        (yl[1]..=yl[0]).contains(&v).then(|| to_y(v))
    });
    Ok(img)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ticks_are_round_and_inside() {
        let (t, step) = tick_values(0.0, 196.0, 5, false);
        assert_eq!(step, 50.0);
        assert_eq!(t, vec![0.0, 50.0, 100.0, 150.0]);
        let (t, _) = tick_values(20.0, 24.0, 10, true);
        assert_eq!(t, vec![20.0, 21.0, 22.0, 23.0, 24.0]);
        assert_eq!(tick_label(0.25, 0.05), "0.25");
        assert_eq!(tick_label(150.0, 50.0), "150");
    }

    #[test]
    fn label_pixels_follow_either_direction() {
        let inc = [1.0, 2.0, 3.0, 4.0];
        assert_eq!(label_pixel(&inc, 1.0, 400), Some(50.0));
        assert_eq!(label_pixel(&inc, 2.5, 400), Some(200.0));
        let dec = [4.0, 3.0, 2.0, 1.0];
        assert_eq!(label_pixel(&dec, 4.0, 400), Some(50.0));
        assert_eq!(label_pixel(&dec, 0.0, 400), None);
    }

    #[test]
    fn div_255_is_exact_over_full_alpha_product_range() {
        for x in 0..=65_025u32 {
            assert_eq!(div_255(x), x / 255, "x={x}");
        }
    }

    #[test]
    fn render_fast_paths_match_scalar_reference_pixel_for_pixel() {
        use crate::color::Colormap;
        use crate::plane::Axis;

        fn reference_plot(section: &Section, style: &Style, clip: f32) -> Vec<u8> {
            let (pw, ph) = section.pixels;
            let (ml, _, mt, _) = MARGINS;
            let mut img = Image::new(pw, ph);
            let stride = img.width * 4;
            let lut = style.colormap.lut();
            for py in 0..ph {
                let row = py * section.height / ph;
                let src = &section.values[row * section.width..(row + 1) * section.width];
                for px in 0..pw {
                    let col = px * section.width / pw;
                    let c = match lut_index(src[col], clip, style.polarity) {
                        Some(_) if !style.density => [255, 255, 255, 255],
                        Some(i) => lut[i as usize],
                        None => HATCH[((px + py) / 4) % 2],
                    };
                    let o = (mt + py) * stride + (ml + px) * 4;
                    img.rgba[o..o + 4].copy_from_slice(&c);
                }
            }
            img.rgba
        }

        for &(sw, sh, pw, ph) in &[
            (19usize, 13usize, 19usize, 13usize), // 1:1 contiguous
            (7, 5, 25, 19),                       // horizontal + vertical upsampling
            (19, 5, 19, 17),                      // 1:1 horizontal + vertical upsampling
            (7, 13, 25, 13),                      // horizontal upsampling + 1:1 vertical
        ] {
            for &with_nans in &[false, true] {
                let values: Vec<f32> = (0..sw * sh)
                    .map(|i| {
                        if with_nans && i % 11 == 3 {
                            f32::NAN
                        } else {
                            ((i as f32 * 0.37) % 3.0) - 1.5
                        }
                    })
                    .collect();
                let sec = Section {
                    width: sw,
                    height: sh,
                    values,
                    x: Axis {
                        dim: Dim::Crossline,
                        name: "crossline".into(),
                        labels: (0..sw).map(|i| i as f64).collect(),
                        bins: sw,
                    },
                    y: Axis {
                        dim: Dim::Time,
                        name: "time (ms)".into(),
                        labels: (0..sh).map(|i| i as f64 * 4.0).collect(),
                        bins: sh,
                    },
                    fixed: vec![],
                    pixels: (pw, ph),
                    p98: Some(1.0),
                    column_traces: None,
                    traces_read: sw,
                };
                for density in [true, false] {
                    for polarity in [Polarity::Normal, Polarity::Reversed] {
                        let style = Style {
                            colormap: Colormap::Seismic,
                            polarity,
                            density,
                            ..Style::default()
                        };
                        let img = render_inner(&sec, &style, 1.0, None);
                        let want = reference_plot(&sec, &style, 1.0);
                        let (ml, _, mt, _) = MARGINS;
                        let stride = img.width * 4;
                        // Compare every pixel of the plot area bit-for-bit.
                        for py in 0..ph {
                            let a = (mt + py) * stride + ml * 4;
                            assert_eq!(
                                &img.rgba[a..a + pw * 4],
                                &want[a..a + pw * 4],
                                "sw={sw} sh={sh} pw={pw} ph={ph} nans={with_nans} density={density} pol={polarity:?} py={py}"
                            );
                        }
                    }
                }
            }
        }
    }
}
