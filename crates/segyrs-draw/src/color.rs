//! Colormaps (256-entry LUTs shared by the CPU compositor and the GPU shader),
//! polarity, and the mapping from a display value to a LUT index.

use std::sync::OnceLock;

/// In-tree colormaps. None of them is claimed to be perceptually uniform.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Colormap {
    /// Black (negative clip) to white (positive clip). The default.
    #[default]
    Grey,
    /// Diverging: dark blue, blue, white at zero, red, dark red.
    Seismic,
    /// Sequential with rising lightness: black, purple, orange, pale yellow.
    /// For one-sided attributes.
    Amber,
}

impl Colormap {
    pub const ALL: [Colormap; 3] = [Colormap::Grey, Colormap::Seismic, Colormap::Amber];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Grey => "grey",
            Self::Seismic => "seismic",
            Self::Amber => "amber",
        }
    }

    pub fn parse(text: &str) -> Option<Self> {
        Some(match text {
            "grey" | "gray" => Self::Grey,
            "seismic" | "bwr" => Self::Seismic,
            "amber" => Self::Amber,
            _ => return None,
        })
    }

    /// Row of this map in [`lut_rows`].
    pub fn row(self) -> usize {
        self as usize
    }

    fn anchors(self) -> &'static [(f32, [f32; 3])] {
        match self {
            Self::Grey => &[(0.0, [0.0, 0.0, 0.0]), (1.0, [1.0, 1.0, 1.0])],
            Self::Seismic => &[
                (0.0, [0.0, 0.0, 0.3]),
                (0.25, [0.0, 0.0, 1.0]),
                (0.5, [1.0, 1.0, 1.0]),
                (0.75, [1.0, 0.0, 0.0]),
                (1.0, [0.5, 0.0, 0.0]),
            ],
            Self::Amber => &[
                (0.0, [0.0, 0.0, 0.0]),
                (0.3, [0.33, 0.06, 0.38]),
                (0.65, [0.86, 0.36, 0.12]),
                (1.0, [1.0, 0.95, 0.7]),
            ],
        }
    }

    /// The 256 RGBA entries of this map.
    pub fn lut(self) -> &'static [[u8; 4]; 256] {
        &lut_rows()[self.row()]
    }
}

/// Every map's LUT, one row per [`Colormap::row`]. The GPU uploads exactly
/// these bytes, so the window and the PNG agree.
pub fn lut_rows() -> &'static [[[u8; 4]; 256]; 3] {
    static ROWS: OnceLock<[[[u8; 4]; 256]; 3]> = OnceLock::new();
    ROWS.get_or_init(|| {
        Colormap::ALL.map(|map| {
            let a = map.anchors();
            std::array::from_fn(|i| {
                let t = i as f32 / 255.0;
                let k = a
                    .windows(2)
                    .position(|w| t <= w[1].0)
                    .unwrap_or(a.len() - 2);
                let ((t0, c0), (t1, c1)) = (a[k], a[k + 1]);
                let f = if t1 > t0 { (t - t0) / (t1 - t0) } else { 0.0 };
                let ch = |j: usize| {
                    ((c0[j] + (c1[j] - c0[j]) * f) * 255.0)
                        .round()
                        .clamp(0.0, 255.0) as u8
                };
                [ch(0), ch(1), ch(2), 255]
            })
        })
    })
}

/// Normal draws positive amplitudes at the top of the LUT. Reversed flips
/// the sign on the way into the LUT.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Polarity {
    #[default]
    Normal,
    Reversed,
}

impl Polarity {
    pub fn sign(self) -> f32 {
        if self == Self::Normal {
            1.0
        } else {
            -1.0
        }
    }
}

/// Wiggle trace display, drawn only where every trace has its own columns.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Wiggle {
    #[default]
    Off,
    /// Wiggle line.
    Line,
    /// Wiggle line plus variable area (positive lobes filled).
    Area,
}

/// How a section is coloured. Changing any field rereads nothing.
#[derive(Clone, Copy, Debug)]
pub struct Style {
    /// Symmetric clip. `None` uses the section's p98.
    pub clip: Option<f32>,
    /// Amplitude gain: the effective clip is `clip / gain`.
    pub gain: f32,
    pub colormap: Colormap,
    pub polarity: Polarity,
    /// Paint the variable-density image.
    pub density: bool,
    pub wiggle: Wiggle,
    /// Wiggle excursion at the clip, in trace spacings.
    pub xcur: f32,
    /// Draw one trace in `wiggle_every` (`picture` reads only those along the
    /// section), so a dense section still shows wiggles. 1 draws every trace.
    pub wiggle_every: usize,
}

impl Default for Style {
    fn default() -> Self {
        Self {
            clip: None,
            gain: 1.0,
            colormap: Colormap::Grey,
            polarity: Polarity::Normal,
            density: true,
            wiggle: Wiggle::Off,
            xcur: 1.0,
            wiggle_every: 1,
        }
    }
}

/// LUT index of display value `v` for effective clip `clip` (> 0).
/// NaN has no index.
#[inline]
pub fn lut_index(v: f32, clip: f32, polarity: Polarity) -> Option<u8> {
    (!v.is_nan()).then(|| {
        let t = ((v * polarity.sign() / clip) + 1.0) * 0.5;
        (t.clamp(0.0, 1.0) * 255.0).round() as u8
    })
}

/// Map a contiguous row of display values to RGBA bytes using `lut` and absent-cell
/// `hatch`, returning `true` if any sample in `src` was NaN. Bit-exact with `lut_index`.
pub(crate) fn map_row_rgba(
    src: &[f32],
    dst: &mut [u8],
    clip: f32,
    polarity: Polarity,
    lut: &[[u8; 4]; 256],
    hatch: &[[u8; 4]; 2],
    py: usize,
) -> bool {
    debug_assert_eq!(dst.len(), src.len() * 4);
    #[cfg(target_arch = "x86_64")]
    if clip.is_finite() && clip > 0.0 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 availability was just checked, `dst.len() == src.len() * 4`,
        // and `clip` is finite and positive.
        return unsafe { map_row_rgba_avx2(src, dst, clip, polarity, lut, hatch, py) };
    }
    map_row_rgba_scalar(src, dst, clip, polarity, lut, hatch, py)
}

fn map_row_rgba_scalar(
    src: &[f32],
    dst: &mut [u8],
    clip: f32,
    polarity: Polarity,
    lut: &[[u8; 4]; 256],
    hatch: &[[u8; 4]; 2],
    py: usize,
) -> bool {
    let mut has_nan = false;
    for (px, (&v, out_px)) in src.iter().zip(dst.chunks_exact_mut(4)).enumerate() {
        let c = match lut_index(v, clip, polarity) {
            Some(i) => lut[i as usize],
            None => {
                has_nan = true;
                hatch[((px + py) / 4) & 1]
            }
        };
        out_px.copy_from_slice(&c);
    }
    has_nan
}

/// Map display values to RGBA pixels, storing `[0, 0, 0, 0]` as a sentinel for NaN
/// (every LUT entry has alpha `255`). Returns `true` if any sample in `src` was NaN.
pub(crate) fn map_values_rgba(
    src: &[f32],
    dst: &mut [[u8; 4]],
    clip: f32,
    polarity: Polarity,
    lut: &[[u8; 4]; 256],
) -> bool {
    debug_assert_eq!(dst.len(), src.len());
    #[cfg(target_arch = "x86_64")]
    if clip.is_finite() && clip > 0.0 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 availability was just checked, `dst.len() == src.len()`,
        // and `clip` is finite and positive.
        return unsafe { map_values_rgba_avx2(src, dst, clip, polarity, lut) };
    }
    map_values_rgba_scalar(src, dst, clip, polarity, lut)
}

fn map_values_rgba_scalar(
    src: &[f32],
    dst: &mut [[u8; 4]],
    clip: f32,
    polarity: Polarity,
    lut: &[[u8; 4]; 256],
) -> bool {
    let mut has_nan = false;
    for (out_px, &v) in dst.iter_mut().zip(src.iter()) {
        *out_px = match lut_index(v, clip, polarity) {
            Some(i) => lut[i as usize],
            None => {
                has_nan = true;
                [0, 0, 0, 0]
            }
        };
    }
    has_nan
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
/// # Safety
/// Caller must guarantee AVX2 CPU support, `dst.len() == src.len() * 4`,
/// and that `clip` is finite and positive.
unsafe fn map_row_rgba_avx2(
    src: &[f32],
    dst: &mut [u8],
    clip: f32,
    polarity: Polarity,
    lut: &[[u8; 4]; 256],
    hatch: &[[u8; 4]; 2],
    py: usize,
) -> bool {
    use std::arch::x86_64::*;

    let signed_clip = if polarity == Polarity::Normal {
        clip
    } else {
        -clip
    };
    let v_clip = _mm256_set1_ps(signed_clip);
    let zero = _mm256_set1_ps(0.0);
    let half = _mm256_set1_ps(0.5);
    let one = _mm256_set1_ps(1.0);
    let v255 = _mm256_set1_ps(255.0);

    let n = src.len();
    let chunks = n / 8;
    let mut has_nan = false;

    for chunk in 0..chunks {
        let px = chunk * 8;
        let v = _mm256_loadu_ps(src.as_ptr().add(px));
        let q = _mm256_div_ps(v, v_clip);
        let t = _mm256_mul_ps(_mm256_add_ps(q, one), half);
        let tc = _mm256_min_ps(_mm256_max_ps(t, zero), one);
        let x = _mm256_mul_ps(tc, v255);
        // Exact round-half-away-from-zero on [0.0, 255.0], matching `f32::round()`.
        let fl = _mm256_floor_ps(x);
        let frac = _mm256_sub_ps(x, fl);
        let ge_half = _mm256_cmp_ps(frac, half, _CMP_GE_OQ);
        let idx = _mm256_sub_epi32(_mm256_cvttps_epi32(fl), _mm256_castps_si256(ge_half));
        let indices = std::mem::transmute::<__m256i, [i32; 8]>(idx);

        let nan_mask = _mm256_cmp_ps(v, v, _CMP_UNORD_Q);
        let nan_i = _mm256_castps_si256(nan_mask);
        let out = &mut dst[px * 4..(px + 8) * 4];
        if _mm256_testz_si256(nan_i, nan_i) != 0 {
            for (out_px, &i) in out.chunks_exact_mut(4).zip(indices.iter()) {
                out_px.copy_from_slice(&lut[(i as usize) & 0xff]);
            }
        } else {
            has_nan = true;
            let nan_bits = _mm256_movemask_ps(nan_mask) as u32;
            for (k, (out_px, &i)) in out.chunks_exact_mut(4).zip(indices.iter()).enumerate() {
                let c = if (nan_bits & (1u32 << k)) != 0 {
                    hatch[((px + k + py) / 4) & 1]
                } else {
                    lut[(i as usize) & 0xff]
                };
                out_px.copy_from_slice(&c);
            }
        }
    }

    let tail_start = chunks * 8;
    for (off, (&v, out_px)) in src[tail_start..]
        .iter()
        .zip(dst[tail_start * 4..].chunks_exact_mut(4))
        .enumerate()
    {
        let c = match lut_index(v, clip, polarity) {
            Some(i) => lut[i as usize],
            None => {
                has_nan = true;
                hatch[((tail_start + off + py) / 4) & 1]
            }
        };
        out_px.copy_from_slice(&c);
    }

    has_nan
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
/// # Safety
/// Caller must guarantee AVX2 CPU support, `dst.len() == src.len()`,
/// and that `clip` is finite and positive.
unsafe fn map_values_rgba_avx2(
    src: &[f32],
    dst: &mut [[u8; 4]],
    clip: f32,
    polarity: Polarity,
    lut: &[[u8; 4]; 256],
) -> bool {
    use std::arch::x86_64::*;

    let signed_clip = if polarity == Polarity::Normal {
        clip
    } else {
        -clip
    };
    let v_clip = _mm256_set1_ps(signed_clip);
    let zero = _mm256_set1_ps(0.0);
    let half = _mm256_set1_ps(0.5);
    let one = _mm256_set1_ps(1.0);
    let v255 = _mm256_set1_ps(255.0);

    let n = src.len();
    let chunks = n / 8;
    let mut has_nan = false;

    for chunk in 0..chunks {
        let px = chunk * 8;
        let v = _mm256_loadu_ps(src.as_ptr().add(px));
        let q = _mm256_div_ps(v, v_clip);
        let t = _mm256_mul_ps(_mm256_add_ps(q, one), half);
        let tc = _mm256_min_ps(_mm256_max_ps(t, zero), one);
        let x = _mm256_mul_ps(tc, v255);
        let fl = _mm256_floor_ps(x);
        let frac = _mm256_sub_ps(x, fl);
        let ge_half = _mm256_cmp_ps(frac, half, _CMP_GE_OQ);
        let idx = _mm256_sub_epi32(_mm256_cvttps_epi32(fl), _mm256_castps_si256(ge_half));
        let indices = std::mem::transmute::<__m256i, [i32; 8]>(idx);

        let nan_mask = _mm256_cmp_ps(v, v, _CMP_UNORD_Q);
        let nan_i = _mm256_castps_si256(nan_mask);
        let out = &mut dst[px..px + 8];
        if _mm256_testz_si256(nan_i, nan_i) != 0 {
            for (out_px, &i) in out.iter_mut().zip(indices.iter()) {
                *out_px = lut[(i as usize) & 0xff];
            }
        } else {
            has_nan = true;
            let nan_bits = _mm256_movemask_ps(nan_mask) as u32;
            for (k, (out_px, &i)) in out.iter_mut().zip(indices.iter()).enumerate() {
                *out_px = if (nan_bits & (1u32 << k)) != 0 {
                    [0, 0, 0, 0]
                } else {
                    lut[(i as usize) & 0xff]
                };
            }
        }
    }

    let tail_start = chunks * 8;
    for (out_px, &v) in dst[tail_start..].iter_mut().zip(&src[tail_start..]) {
        *out_px = match lut_index(v, clip, polarity) {
            Some(i) => lut[i as usize],
            None => {
                has_nan = true;
                [0, 0, 0, 0]
            }
        };
    }

    has_nan
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diverging_white_at_zero_and_ends_fixed() {
        let s = Colormap::Seismic.lut();
        assert_eq!(s[0], [0, 0, 77, 255]);
        assert_eq!(s[255], [128, 0, 0, 255]);
        let mid = lut_index(0.0, 1.0, Polarity::Normal).unwrap() as usize;
        assert!(s[mid].iter().take(3).all(|c| *c >= 250));
        let g = Colormap::Grey.lut();
        assert_eq!(g[0], [0, 0, 0, 255]);
        assert_eq!(g[255], [255, 255, 255, 255]);
    }

    #[test]
    fn polarity_flips_and_clip_saturates() {
        assert_eq!(lut_index(5.0, 1.0, Polarity::Normal), Some(255));
        assert_eq!(lut_index(5.0, 1.0, Polarity::Reversed), Some(0));
        assert_eq!(lut_index(f32::NAN, 1.0, Polarity::Normal), None);
        assert_eq!(lut_index(f32::INFINITY, 1.0, Polarity::Normal), Some(255));
    }

    #[test]
    fn sequential_lightness_rises() {
        let a = Colormap::Amber.lut();
        let l = |p: [u8; 4]| 0.2126 * p[0] as f32 + 0.7152 * p[1] as f32 + 0.0722 * p[2] as f32;
        assert!(a.windows(2).all(|w| l(w[1]) >= l(w[0]) - 0.5));
    }

    #[test]
    fn simd_lut_mapping_matches_scalar_bit_for_bit() {
        let hatch = [[205u8, 205, 205, 255], [242, 242, 242, 255]];
        let lut = Colormap::Seismic.lut();
        let mut samples = vec![
            0.0,
            -0.0,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(1),
            -f32::from_bits(1),
            -10.0,
            10.0,
        ];
        // Include exact rounding half-way boundaries and +-1 ulp neighbors.
        for i in 0..255 {
            let t = (i as f32 + 0.5) / 255.0;
            let v = 2.0 * t - 1.0;
            samples.push(v);
            samples.push(f32::from_bits(v.to_bits().wrapping_sub(1)));
            samples.push(f32::from_bits(v.to_bits().wrapping_add(1)));
        }
        for &clip in &[1.0f32, 0.37, 1e-12, 1e12] {
            for polarity in [Polarity::Normal, Polarity::Reversed] {
                for &len in &[1usize, 7, 8, 9, 15, 16, 17, samples.len()] {
                    let slice = &samples[..len];
                    let mut got = vec![0u8; len * 4];
                    let mut want = vec![0u8; len * 4];
                    let got_nan = map_row_rgba(slice, &mut got, clip, polarity, lut, &hatch, 5);
                    let want_nan =
                        map_row_rgba_scalar(slice, &mut want, clip, polarity, lut, &hatch, 5);
                    assert_eq!(got_nan, want_nan);
                    assert_eq!(got, want, "clip={clip} pol={polarity:?} len={len}");

                    let mut got_v = vec![[0u8; 4]; len];
                    let mut want_v = vec![[0u8; 4]; len];
                    let got_v_nan = map_values_rgba(slice, &mut got_v, clip, polarity, lut);
                    let want_v_nan =
                        map_values_rgba_scalar(slice, &mut want_v, clip, polarity, lut);
                    assert_eq!(got_v_nan, want_v_nan);
                    assert_eq!(
                        got_v, want_v,
                        "values clip={clip} pol={polarity:?} len={len}"
                    );
                }
            }
        }
    }
}
