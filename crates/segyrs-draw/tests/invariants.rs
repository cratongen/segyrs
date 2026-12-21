//! Deterministic SplitMix64 property and adversarial invariant tests for `segyrs-draw`.

use std::io::Cursor;
use std::path::PathBuf;
use std::sync::Arc;

use segyrs::OpenOptions;
use segyrs_draw::{
    effective_clip, lut_index, lut_rows, render, resolve_plane, tick_values, wiggle_displacement,
    Axis, Colormap, Dim, Error, PlaneSpec, Polarity, Section, Source, Style, Wiggle, Window,
    MARGINS,
};

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn range_incl(&mut self, lo: usize, hi: usize) -> usize {
        debug_assert!(lo <= hi);
        lo + (self.next_u64() as usize % (hi - lo + 1))
    }

    fn next_bool(&mut self) -> bool {
        (self.next_u64() & 1) == 1
    }

    fn next_f32_unit(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }

    fn next_f64_unit(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
    }
}

fn small_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../test-data/small.sgy")
}

fn open_small() -> Source {
    Source::open(small_path(), &OpenOptions::default()).expect("open small.sgy")
}

fn synthetic_section(
    width: usize,
    height: usize,
    pixels: (usize, usize),
    values: Vec<f32>,
) -> Section {
    Section {
        width,
        height,
        values,
        x: Axis {
            dim: Dim::Crossline,
            name: "crossline".into(),
            labels: (0..width).map(|i| i as f64).collect(),
            bins: width,
        },
        y: Axis {
            dim: Dim::Time,
            name: "time (ms)".into(),
            labels: (0..height).map(|i| i as f64).collect(),
            bins: height,
        },
        fixed: vec![],
        pixels,
        p98: None,
        column_traces: None,
        traces_read: width,
    }
}

fn assert_tick_invariants(lo: f64, hi: f64, max: usize, whole: bool, ctx: &str) {
    let (ticks, step) = tick_values(lo, hi, max, whole);
    assert!(
        step.is_finite() && step > 0.0,
        "tick_values step must be positive finite ({ctx}): lo={lo} hi={hi} max={max} whole={whole} step={step}"
    );
    let limit = max.saturating_mul(4).max(16);
    assert!(
        ticks.len() <= limit,
        "tick_values exceeded iteration cap ({ctx}): len={} limit={limit}",
        ticks.len()
    );
    if !(lo.is_finite() && hi.is_finite()) {
        assert!(
            ticks.is_empty(),
            "non-finite bounds must emit no ticks ({ctx}): ticks={ticks:?}"
        );
        return;
    }
    let (a, b) = (lo.min(hi), lo.max(hi));
    let tol = (step * 2e-9).max(0.0);
    let lo_bound = a - tol;
    let hi_bound = b + tol;
    for &t in &ticks {
        assert!(
            t.is_finite(),
            "non-finite tick ({ctx}): t={t} lo={lo} hi={hi}"
        );
        assert!(
            (lo_bound..=hi_bound).contains(&t),
            "tick out of bounds ({ctx}): t={t} not in [{lo_bound}, {hi_bound}] (lo={lo} hi={hi} step={step})"
        );
    }
    for w in ticks.windows(2) {
        assert!(
            w[0] < w[1],
            "ticks not strictly increasing ({ctx}): {:?} in {ticks:?}",
            w
        );
    }
    if whole && a != b && max > 0 {
        assert!(
            step >= 1.0,
            "whole-number axis got fractional step ({ctx}): step={step}"
        );
    }
}

#[test]
fn tick_values_adversarial_and_random_invariants() {
    let adversarial = [
        // Zoomed UTM coordinates where step < ulp(v) / 2.
        (500_000.0, 500_000.0 + 1e-10, 5, false),
        (500_000.0, 500_000.0 + 1e-10, 10, false),
        (500_000.0 + 1e-10, 500_000.0, 5, false),
        // Huge coordinates right at ULP = 16.0.
        (1e17, 1e17 + 16.0, 5, false),
        (1e17, 1e17 + 16.0, 8, true),
        (-1e17 - 16.0, -1e17, 5, false),
        // Equal bounds and max == 0.
        (0.0, 0.0, 5, false),
        (-0.0, 0.0, 5, false),
        (42.0, 42.0, 0, true),
        (0.0, 100.0, 0, false),
        // Inverted bounds.
        (196.0, 0.0, 5, false),
        (24.0, 20.0, 10, true),
        // Subnormals.
        (0.0, f64::from_bits(1), 5, false),
        (f64::from_bits(1), f64::from_bits(10), 5, false),
        (-f64::from_bits(5), f64::from_bits(5), 5, false),
        (0.0, 1e-320, 5, false),
        // Non-finite bounds.
        (f64::NAN, 1.0, 5, false),
        (1.0, f64::NAN, 5, false),
        (f64::NAN, f64::NAN, 5, false),
        (f64::NEG_INFINITY, f64::INFINITY, 5, false),
        (0.0, f64::INFINITY, 5, false),
        (f64::NEG_INFINITY, 0.0, 5, false),
        // Extreme finite bounds (hi - lo overflows to inf).
        (-f64::MAX, f64::MAX, 1, false),
        (-f64::MAX, f64::MAX, 5, false),
        (f64::MAX - 1e292, f64::MAX, 5, false),
    ];

    for (i, &(lo, hi, max, whole)) in adversarial.iter().enumerate() {
        assert_tick_invariants(lo, hi, max, whole, &format!("adversarial[{i}]"));
    }

    const SEED: u64 = 0x71c4_0001_2345_6789;
    let mut rng = Rng::new(SEED);
    for trial in 0..256 {
        let mode = trial % 5;
        let (lo, hi) = match mode {
            0 => {
                // Zoomed UTM-like coordinates with tiny spans.
                let base = 500_000.0 + rng.next_f64_unit() * 500_000.0;
                let exp = -12.0 + rng.next_f64_unit() * 8.0;
                (base, base + 10f64.powf(exp))
            }
            1 => {
                // Wide exponent range.
                let e = -120.0 + rng.next_f64_unit() * 240.0;
                let a = (rng.next_f64_unit() * 2.0 - 1.0) * 10f64.powf(e);
                let b = (rng.next_f64_unit() * 2.0 - 1.0) * 10f64.powf(e);
                (a, b)
            }
            2 => {
                // Huge coordinates with small deltas near ULP.
                let base = 10f64.powf(14.0 + rng.next_f64_unit() * 5.0);
                let delta = 1.0 + rng.next_f64_unit() * 64.0;
                (base, base + delta)
            }
            3 => {
                // Subnormal ranges.
                let a = f64::from_bits(rng.range_incl(0, 1000) as u64);
                let b = f64::from_bits(rng.range_incl(0, 1000) as u64);
                (if rng.next_bool() { -a } else { a }, b)
            }
            _ => {
                // Whole-number line ranges (possibly inverted or equal).
                let a = rng.range_incl(0, 5000) as f64;
                let b = rng.range_incl(0, 5000) as f64;
                (a, b)
            }
        };
        let max = rng.range_incl(0, 32);
        let whole = rng.next_bool();
        assert_tick_invariants(
            lo,
            hi,
            max,
            whole,
            &format!("seed={SEED:#x} trial={trial} mode={mode}"),
        );
    }

    // End-to-end render with zoomed UTM axis labels must terminate cleanly.
    let mut sec = synthetic_section(2, 2, (32, 32), vec![-1.0, 1.0, 0.5, -0.5]);
    sec.p98 = Some(1.0);
    sec.x.labels = vec![500_000.0, 500_000.0 + 1e-10];
    sec.y.labels = vec![0.0, 4.0];
    let img = render(&sec, &Style::default());
    assert_eq!(img.rgba.len(), img.width * img.height * 4);
}

#[test]
fn effective_clip_always_positive_and_finite() {
    let mut tiny = synthetic_section(2, 1, (8, 8), vec![1e-38, -1e-38]);
    tiny.p98 = Some(1e-38);
    let mut huge = synthetic_section(2, 1, (8, 8), vec![1e37, -1e37]);
    huge.p98 = Some(1e37);
    let sections = [
        synthetic_section(2, 2, (8, 8), vec![0.0, 0.0, 0.0, 0.0]),
        synthetic_section(
            2,
            2,
            (8, 8),
            vec![f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::NAN],
        ),
        tiny,
        huge,
    ];

    let extreme_pairs: [(Option<f32>, f32); 18] = [
        (Some(1e-38), 1e6),
        (Some(1e-36), 1000.0),
        (Some(f32::MIN_POSITIVE), 1e6),
        (Some(f32::from_bits(1)), 10.0),
        (Some(1e37), 1e-6),
        (Some(1e37), 0.01),
        (Some(f32::MAX), 0.5),
        (Some(f32::NAN), 1.0),
        (Some(f32::INFINITY), 1.0),
        (Some(f32::NEG_INFINITY), 1.0),
        (Some(0.0), 1.0),
        (Some(-5.0), 1.0),
        (None, 0.0),
        (None, -2.0),
        (None, f32::NAN),
        (None, f32::INFINITY),
        (None, 1e-38),
        (None, 1e38),
    ];

    for (si, sec) in sections.iter().enumerate() {
        for &(clip, gain) in &extreme_pairs {
            let style = Style {
                clip,
                gain,
                ..Style::default()
            };
            let eff = effective_clip(sec, &style);
            assert!(
                eff.is_finite() && eff > 0.0,
                "effective_clip not positive finite: sec={si} clip={clip:?} gain={gain} got={eff}"
            );
        }
    }

    const SEED: u64 = 0xc119_cafe_dead_beef;
    let mut rng = Rng::new(SEED);
    for trial in 0..256 {
        let pick_f32 = |r: &mut Rng| -> f32 {
            match r.range_incl(0, 7) {
                0 => f32::NAN,
                1 => f32::INFINITY,
                2 => f32::NEG_INFINITY,
                3 => 0.0,
                4 => -10f32.powf(-38.0 + r.next_f32_unit() * 75.0),
                5 => f32::from_bits(r.range_incl(1, 255) as u32),
                _ => 10f32.powf(-38.0 + r.next_f32_unit() * 75.0),
            }
        };
        let vals = vec![pick_f32(&mut rng), pick_f32(&mut rng)];
        let mut sec = synthetic_section(2, 1, (8, 8), vals);
        sec.p98 = rng.next_bool().then(|| pick_f32(&mut rng));
        let style = Style {
            clip: rng.next_bool().then(|| pick_f32(&mut rng)),
            gain: pick_f32(&mut rng),
            ..Style::default()
        };
        let eff = effective_clip(&sec, &style);
        assert!(
            eff.is_finite() && eff > 0.0,
            "seed={SEED:#x} trial={trial} clip={:?} p98={:?} gain={} got={eff}",
            style.clip,
            sec.p98,
            style.gain
        );
    }
}

#[test]
fn colormap_lut_index_and_polarity_invariants() {
    let rows = lut_rows();
    assert_eq!(rows.len(), Colormap::ALL.len());
    for cmap in Colormap::ALL {
        let lut = cmap.lut();
        assert_eq!(lut, &rows[cmap.row()]);
        assert!(lut.iter().all(|px| px[3] == 255), "{cmap:?} alpha != 255");
    }

    // Sequential lightness monotonicity for Grey and Amber.
    let luminance =
        |p: [u8; 4]| 0.2126 * f32::from(p[0]) + 0.7152 * f32::from(p[1]) + 0.0722 * f32::from(p[2]);
    let grey = Colormap::Grey.lut();
    assert!(grey.windows(2).all(|w| luminance(w[1]) >= luminance(w[0])));
    assert_eq!(grey[0], [0, 0, 0, 255]);
    assert_eq!(grey[255], [255, 255, 255, 255]);

    let amber = Colormap::Amber.lut();
    assert!(
        amber
            .windows(2)
            .all(|w| luminance(w[1]) >= luminance(w[0]) - 0.5),
        "Amber lightness must rise"
    );
    assert!(luminance(amber[255]) > luminance(amber[0]) + 200.0);

    // Diverging center white for Seismic.
    let seismic = Colormap::Seismic.lut();
    let mid = lut_index(0.0, 1.0, Polarity::Normal).unwrap() as usize;
    assert!(
        seismic[mid][..3].iter().all(|&c| c >= 250),
        "Seismic center must be white, got {:?}",
        seismic[mid]
    );

    // NaN and infinities.
    for pol in [Polarity::Normal, Polarity::Reversed] {
        assert_eq!(lut_index(f32::NAN, 1.0, pol), None);
    }
    assert_eq!(lut_index(f32::INFINITY, 1.0, Polarity::Normal), Some(255));
    assert_eq!(lut_index(f32::NEG_INFINITY, 1.0, Polarity::Normal), Some(0));
    assert_eq!(lut_index(f32::INFINITY, 1.0, Polarity::Reversed), Some(0));
    assert_eq!(
        lut_index(f32::NEG_INFINITY, 1.0, Polarity::Reversed),
        Some(255)
    );

    // Randomized antisymmetry and monotonicity.
    const SEED: u64 = 0x501a_7179_c010_0001;
    let mut rng = Rng::new(SEED);
    for trial in 0..64 {
        let clip = 10f32.powf(-10.0 + rng.next_f32_unit() * 20.0);
        let mut samples: Vec<f32> = (0..32)
            .map(|_| (rng.next_f32_unit() * 4.0 - 2.0) * clip)
            .collect();
        samples.extend_from_slice(&[-f32::MAX, -clip, -0.0, 0.0, clip, f32::MAX]);
        samples.sort_by(f32::total_cmp);

        let mut prev_norm = 0u8;
        let mut prev_rev = 255u8;
        for &v in &samples {
            let norm = lut_index(v, clip, Polarity::Normal).expect("finite maps to Some");
            let rev = lut_index(v, clip, Polarity::Reversed).expect("finite maps to Some");
            let neg_norm = lut_index(-v, clip, Polarity::Normal).expect("finite maps to Some");
            assert_eq!(
                rev, neg_norm,
                "antisymmetry failed: seed={SEED:#x} trial={trial} v={v} clip={clip}"
            );
            assert!(
                norm >= prev_norm,
                "normal lut_index not monotonic: seed={SEED:#x} trial={trial} v={v}"
            );
            assert!(
                rev <= prev_rev,
                "reversed lut_index not monotonic: seed={SEED:#x} trial={trial} v={v}"
            );
            prev_norm = norm;
            prev_rev = rev;
        }
    }
}

#[test]
fn wiggle_displacement_invariants() {
    for flip in [false, true] {
        assert_eq!(wiggle_displacement(0.0, 1.0, 10.0, flip), 0.0);
        assert_eq!(wiggle_displacement(-0.0, 1.0, 10.0, flip), 0.0);
        assert_eq!(wiggle_displacement(f32::NAN, 1.0, 10.0, flip), 0.0);
    }

    const SEED: u64 = 0x1166_1e00_abcd_0002;
    let mut rng = Rng::new(SEED);
    for trial in 0..256 {
        let clip = 10f32.powf(-10.0 + rng.next_f32_unit() * 20.0);
        let exc = rng.next_f32_unit() * 50.0;
        let candidates = [
            0.0,
            -0.0,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            (rng.next_f32_unit() * 6.0 - 3.0) * clip,
        ];
        for v in candidates {
            let n = wiggle_displacement(v, clip, exc, false);
            let r = wiggle_displacement(v, clip, exc, true);
            assert!(
                n.is_finite() && (-exc..=exc).contains(&n),
                "out of [-exc, exc]: seed={SEED:#x} trial={trial} v={v} clip={clip} exc={exc} n={n}"
            );
            assert!(
                r.is_finite() && (-exc..=exc).contains(&r),
                "flipped out of [-exc, exc]: seed={SEED:#x} trial={trial} v={v} clip={clip} exc={exc} r={r}"
            );
            if v.is_nan() {
                assert_eq!(n, 0.0);
                assert_eq!(r, 0.0);
            } else {
                assert_eq!(
                    r, -n,
                    "antisymmetry violated: seed={SEED:#x} trial={trial} v={v} clip={clip} exc={exc}"
                );
            }
        }
    }
}

#[test]
fn validate_spec_rejects_invalid_and_accepts_valid() {
    let src = open_small();
    assert_eq!(src.dims(), &[Dim::Inline, Dim::Crossline, Dim::Time]);
    assert_eq!(src.shape(), vec![5, 5, 50]);

    // Duplicate fixed dims.
    let dup = PlaneSpec::new(vec![(Dim::Inline, 0), (Dim::Inline, 1)], 64, 64);
    assert!(matches!(
        src.validate_spec(&dup),
        Err(Error::Duplicate(Dim::Inline))
    ));

    // Too many fixed dims (1 free dim and 0 free dims) — must not underflow usize!
    for fixed in [
        vec![(Dim::Inline, 0), (Dim::Crossline, 0)],
        vec![(Dim::Inline, 0), (Dim::Crossline, 0), (Dim::Time, 0)],
    ] {
        let spec = PlaneSpec::new(fixed, 64, 64);
        let err = src.validate_spec(&spec).unwrap_err();
        assert!(matches!(err, Error::NotTwoD { .. }), "{err}");
        assert!(err.to_string().contains("cannot be drawn"), "{err}");
    }

    // Too few fixed dims (3 free dims).
    let err = src
        .validate_spec(&PlaneSpec::new(vec![], 64, 64))
        .unwrap_err();
    assert!(matches!(err, Error::NotTwoD { .. }), "{err}");
    assert!(err.to_string().contains("fix 1"), "{err}");

    // Dim not in source.
    for missing in [Dim::Offset, Dim::Trace, Dim::Depth] {
        let spec = PlaneSpec::new(vec![(missing, 0)], 64, 64);
        assert!(matches!(
            src.validate_spec(&spec),
            Err(Error::NoDim { dim, .. }) if dim == missing
        ));
    }

    // Out-of-range fixed indices.
    for (dim, idx, len) in [
        (Dim::Inline, 5, 5),
        (Dim::Crossline, 99, 5),
        (Dim::Time, 50, 50),
    ] {
        let spec = PlaneSpec::new(vec![(dim, idx)], 64, 64);
        assert!(matches!(
            src.validate_spec(&spec),
            Err(Error::Index {
                dim: d,
                index: i,
                len: l
            }) if d == dim && i == idx && l == len
        ));
    }

    // Zero steps and zero pixel grid.
    let mut bad_step = PlaneSpec::new(vec![(Dim::Inline, 0)], 64, 64);
    bad_step.x_step = 0;
    assert!(matches!(src.validate_spec(&bad_step), Err(Error::Empty(_))));
    bad_step.x_step = 1;
    bad_step.y_step = 0;
    assert!(matches!(src.validate_spec(&bad_step), Err(Error::Empty(_))));
    assert!(matches!(
        src.validate_spec(&PlaneSpec::new(vec![(Dim::Inline, 0)], 0, 64)),
        Err(Error::Empty(_))
    ));
    assert!(matches!(
        src.validate_spec(&PlaneSpec::new(vec![(Dim::Inline, 0)], 64, 0)),
        Err(Error::Empty(_))
    ));

    // Invalid windows: empty, inverted, past end.
    for (xr, yr) in [
        (Some(2..2), None),
        (Some(std::ops::Range { start: 4, end: 1 }), None),
        (Some(0..6), None),
        (None, Some(10..10)),
        (None, Some(std::ops::Range { start: 20, end: 5 })),
        (None, Some(0..51)),
    ] {
        let mut spec = PlaneSpec::new(vec![(Dim::Inline, 0)], 64, 64);
        spec.x_range = xr;
        spec.y_range = yr;
        assert!(matches!(
            src.validate_spec(&spec),
            Err(Error::Window { .. })
        ));
    }

    // Wrong mask lengths.
    for bad_len in [0usize, 24, 26] {
        let mut spec = PlaneSpec::new(vec![(Dim::Inline, 0)], 64, 64);
        spec.live = Some(Arc::from(vec![true; bad_len]));
        assert!(matches!(
            src.validate_spec(&spec),
            Err(Error::Mask { got, want: 25 }) if got == bad_len
        ));
    }

    // Randomized valid specs all validate cleanly.
    const SEED: u64 = 0x59ec_1234_5678_9abc;
    let mut rng = Rng::new(SEED);
    for trial in 0..64 {
        let fix_k = rng.range_incl(0, 2);
        let dims = src.dims();
        let shape = src.shape();
        let fixed_dim = dims[fix_k];
        let fixed_idx = rng.range_incl(0, shape[fix_k] - 1);
        let free: Vec<usize> = (0..3).filter(|&k| k != fix_k).collect();
        let x_len = shape[free[0]];
        let y_len = shape[free[1]];
        let xa = rng.range_incl(0, x_len - 1);
        let xb = rng.range_incl(xa + 1, x_len);
        let ya = rng.range_incl(0, y_len - 1);
        let yb = rng.range_incl(ya + 1, y_len);
        let mut spec = PlaneSpec::new(
            vec![(fixed_dim, fixed_idx)],
            rng.range_incl(1, 200),
            rng.range_incl(1, 200),
        );
        spec.x_range = Some(xa..xb);
        spec.y_range = Some(ya..yb);
        spec.x_step = rng.range_incl(1, 4);
        spec.y_step = rng.range_incl(1, 4);
        spec.live = rng.next_bool().then(|| Arc::from(vec![true; 25]));
        assert!(
            src.validate_spec(&spec).is_ok(),
            "valid spec rejected: seed={SEED:#x} trial={trial} spec={spec:?}"
        );
    }
}

#[test]
fn resolve_plane_rejects_unknown_dims_and_orders_free_windows() {
    let src = open_small();
    // 3D post-stack file has dims (inline, crossline, time): offset/trace/depth are absent.
    for absent in ["offset", "trace", "depth"] {
        let err = resolve_plane(
            &src,
            &[("inline".into(), 0)],
            &[(absent.into(), 0, 2, 1), ("time".into(), 0, 10, 1)],
        )
        .unwrap_err();
        assert!(
            err.contains("no dim") && err.contains(absent),
            "expected NoDim for window {absent:?}, got: {err}"
        );

        let err = resolve_plane(
            &src,
            &[(absent.into(), 0)],
            &[("crossline".into(), 0, 5, 1), ("time".into(), 0, 10, 1)],
        )
        .unwrap_err();
        assert!(
            err.contains("no dim") && err.contains(absent),
            "expected NoDim for fixed {absent:?}, got: {err}"
        );
    }

    // Unrecognized dim name and zero step.
    assert!(resolve_plane(&src, &[], &[("bogus".into(), 0, 1, 1)])
        .unwrap_err()
        .contains("is not a dim"));
    assert!(resolve_plane(&src, &[], &[("time".into(), 0, 10, 0)])
        .unwrap_err()
        .contains("step"));

    // Out-of-order valid windows are returned in source dim order (crossline, then time).
    let (fixed, windows) = resolve_plane(
        &src,
        &[("inline".into(), 2)],
        &[("time".into(), 5, 25, 2), ("crossline".into(), 1, 4, 1)],
    )
    .expect("valid plane resolves");
    assert_eq!(fixed, vec![(Dim::Inline, 2)]);
    assert_eq!(
        windows,
        vec![
            Window {
                range: 1..4,
                step: 1
            },
            Window {
                range: 5..25,
                step: 2
            },
        ]
    );
}

#[test]
fn section_cell_at_invariants() {
    // Zero-sized grids or zero-sized plot areas always return None.
    for (w, h, pixels) in [
        (0, 5, (10, 10)),
        (5, 0, (10, 10)),
        (0, 0, (10, 10)),
        (5, 5, (0, 10)),
        (5, 5, (10, 0)),
    ] {
        let sec = synthetic_section(w, h, pixels, vec![0.0; w * h]);
        assert_eq!(sec.cell_at(0, 0), None);
        assert_eq!(sec.cell_at(1, 1), None);
        assert_eq!(sec.cell_at(usize::MAX, usize::MAX), None);
    }

    // Overflow stress test with near-usize::MAX pixel dimensions.
    let huge = Section {
        width: 1_000_000,
        height: 1_000_000,
        values: vec![],
        x: Axis {
            dim: Dim::Crossline,
            name: "crossline".into(),
            labels: vec![],
            bins: 1_000_000,
        },
        y: Axis {
            dim: Dim::Time,
            name: "time (ms)".into(),
            labels: vec![],
            bins: 1_000_000,
        },
        fixed: vec![],
        pixels: (usize::MAX, usize::MAX),
        p98: None,
        column_traces: None,
        traces_read: 0,
    };
    assert_eq!(
        huge.cell_at(usize::MAX - 1, usize::MAX - 1),
        Some((999_999, 999_999))
    );
    assert_eq!(huge.cell_at(usize::MAX, 0), None);
    assert_eq!(huge.cell_at(0, usize::MAX), None);

    // Randomized valid and out-of-plot pixels.
    const SEED: u64 = 0xce11_a700_1122_3344;
    let mut rng = Rng::new(SEED);
    for trial in 0..256 {
        let w = rng.range_incl(1, 64);
        let h = rng.range_incl(1, 64);
        let pw = rng.range_incl(w, 256);
        let ph = rng.range_incl(h, 256);
        let sec = synthetic_section(w, h, (pw, ph), vec![0.0; w * h]);

        // Out-of-plot pixels return None.
        assert_eq!(sec.cell_at(pw, 0), None);
        assert_eq!(sec.cell_at(0, ph), None);
        assert_eq!(sec.cell_at(pw, ph), None);
        assert_eq!(sec.cell_at(usize::MAX, 0), None);

        // Monotonicity and bounds on valid plot pixels.
        let mut prev_c = 0;
        for px in [0, pw / 4, pw / 2, pw - 1] {
            let (c, r) = sec
                .cell_at(px, 0)
                .expect("in-bounds pixel must map to a cell");
            assert!(
                (prev_c..w).contains(&c) && r < h,
                "seed={SEED:#x} trial={trial} px={px} pw={pw} w={w} c={c} prev_c={prev_c}"
            );
            prev_c = c;
        }
        let mut prev_r = 0;
        for py in [0, ph / 4, ph / 2, ph - 1] {
            let (c, r) = sec
                .cell_at(0, py)
                .expect("in-bounds pixel must map to a cell");
            assert!(
                c < w && (prev_r..h).contains(&r),
                "seed={SEED:#x} trial={trial} py={py} ph={ph} h={h} r={r} prev_r={prev_r}"
            );
            prev_r = r;
        }
    }
}

#[test]
fn sample_f64_out_of_range_reports_correct_dim_and_len() {
    let time_src = open_small();
    assert!(time_src.sample_f64(0, 0).unwrap().is_finite());

    // Out-of-range sample names Dim::Time and (sample, ns).
    for sample in [50usize, 51, 999] {
        let err = time_src.sample_f64(0, sample).unwrap_err();
        assert!(
            matches!(
                err,
                Error::Index {
                    dim: Dim::Time,
                    index,
                    len: 50
                } if index == sample
            ),
            "expected Time index error, got {err:?}"
        );
    }

    // Out-of-range trace names Dim::Trace and (trace, n_traces).
    let err = time_src.sample_f64(25, 0).unwrap_err();
    assert!(
        matches!(
            err,
            Error::Index {
                dim: Dim::Trace,
                index: 25,
                len: 25
            }
        ),
        "expected Trace index error, got {err:?}"
    );

    // Depth-mode source names Dim::Depth on sample out-of-range.
    let depth_src = open_small().depth(true);
    let err = depth_src.sample_f64(3, 50).unwrap_err();
    assert!(
        matches!(
            err,
            Error::Index {
                dim: Dim::Depth,
                index: 50,
                len: 50
            }
        ),
        "expected Depth index error, got {err:?}"
    );
}

#[test]
fn render_image_buffer_and_png_invariants() {
    const PNG_SIG: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
    const SEED: u64 = 0x9960_1a9e_4242_7777;
    let mut rng = Rng::new(SEED);
    let (ml, mr, mt, mb) = MARGINS;

    for trial in 0..48 {
        let w = rng.range_incl(1, 20);
        let h = rng.range_incl(1, 24);
        let pw = rng.range_incl(w, 80);
        let ph = rng.range_incl(h, 80);
        let values: Vec<f32> = (0..w * h)
            .map(|_| match rng.range_incl(0, 9) {
                0 => f32::NAN,
                1 => f32::INFINITY,
                2 => f32::NEG_INFINITY,
                _ => (rng.next_f32_unit() * 2.0 - 1.0) * 100.0,
            })
            .collect();
        let column_traces = rng.next_bool().then(|| {
            (0..w)
                .map(|c| rng.next_bool().then_some(c as u32))
                .collect::<Vec<_>>()
        });
        let mut sec = synthetic_section(w, h, (pw, ph), values);
        sec.p98 = rng
            .next_bool()
            .then(|| 10f32.powf(-30.0 + rng.next_f32_unit() * 60.0));
        sec.x.labels = (0..w).map(|i| 100.0 + i as f64).collect();
        sec.y.labels = (0..h).map(|i| i as f64 * 4.0).collect();
        sec.column_traces = column_traces;
        let style = Style {
            clip: rng
                .next_bool()
                .then(|| 10f32.powf(-38.0 + rng.next_f32_unit() * 75.0)),
            gain: match rng.range_incl(0, 4) {
                0 => 0.0,
                1 => f32::NAN,
                2 => 1e-6,
                3 => 1e6,
                _ => 0.5 + rng.next_f32_unit() * 3.0,
            },
            colormap: Colormap::ALL[rng.range_incl(0, Colormap::ALL.len() - 1)],
            polarity: if rng.next_bool() {
                Polarity::Normal
            } else {
                Polarity::Reversed
            },
            density: rng.next_bool(),
            wiggle: match rng.range_incl(0, 2) {
                0 => Wiggle::Off,
                1 => Wiggle::Line,
                _ => Wiggle::Area,
            },
            xcur: 0.5 + rng.next_f32_unit() * 2.0,
            wiggle_every: rng.range_incl(1, 4),
        };

        let img = render(&sec, &style);
        assert_eq!(img.width, pw + ml + mr, "seed={SEED:#x} trial={trial}");
        assert_eq!(img.height, ph + mt + mb, "seed={SEED:#x} trial={trial}");
        assert_eq!(
            img.rgba.len(),
            img.width * img.height * 4,
            "RGBA length mismatch: seed={SEED:#x} trial={trial}"
        );

        let png = img.to_png().expect("PNG encode succeeds");
        assert!(
            png.len() > 8 && &png[..8] == PNG_SIG,
            "invalid PNG signature: seed={SEED:#x} trial={trial}"
        );
        let dec = png::Decoder::new(Cursor::new(&png));
        let mut reader = dec.read_info().expect("PNG header decodes");
        let mut buf = vec![0u8; reader.output_buffer_size().unwrap()];
        let info = reader.next_frame(&mut buf).expect("PNG frame decodes");
        assert_eq!(
            (info.width, info.height),
            (img.width as u32, img.height as u32),
            "decoded PNG dimensions mismatch: seed={SEED:#x} trial={trial}"
        );
    }
}
