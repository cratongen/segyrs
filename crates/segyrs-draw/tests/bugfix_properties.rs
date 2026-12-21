//! Deterministic property tests for segyrs-draw bug fixes.
//!
//! Uses a local SplitMix64 PRNG so every trial is reproducible and prints its
//! seed and trial parameters on failure without external test crates.

use std::sync::Arc;

use segyrs::{Endian, File, OpenOptions, ReadAt, SampleFormat, Samples};
use segyrs_draw::{
    effective_clip, lut_index, p98, percentile_abs, picture, render, Axis, Colormap, Dim, Error,
    PlaneSpec, Polarity, Section, Source, Style, Wiggle, MARGINS, WIGGLE_MIN_SPACING,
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

    fn next_u8(&mut self) -> u8 {
        self.next_u64() as u8
    }

    fn range_incl(&mut self, lo: usize, hi: usize) -> usize {
        debug_assert!(lo <= hi);
        lo + (self.next_u64() as usize % (hi - lo + 1))
    }

    fn next_bool(&mut self) -> bool {
        (self.next_u64() & 1) == 1
    }

    fn next_f32_in(&mut self, lo: f32, hi: f32) -> f32 {
        let unit = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        lo + unit * (hi - lo)
    }
}

#[derive(Clone)]
struct MemReader(Arc<Vec<u8>>);

impl ReadAt for MemReader {
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> segyrs::Result<()> {
        let start = usize::try_from(offset).map_err(|_| {
            segyrs::Error::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "offset overflow",
            ))
        })?;
        let end = start.checked_add(buf.len()).ok_or_else(|| {
            segyrs::Error::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "range overflow",
            ))
        })?;
        let slice = self.0.get(start..end).ok_or_else(|| {
            segyrs::Error::Io(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "read past end of memory buffer",
            ))
        })?;
        buf.copy_from_slice(slice);
        Ok(())
    }
}

struct TraceSpec {
    inline: i32,
    crossline: i32,
    trace_id: i16,
    raw_samples: Vec<u8>,
}

fn order_bytes(bytes: &mut [u8], endian: Endian) {
    match endian {
        Endian::Big => {}
        Endian::Little => bytes.reverse(),
        Endian::Pair => {
            for pair in bytes.chunks_exact_mut(2) {
                pair.swap(0, 1);
            }
        }
    }
}

fn put_u16(buf: &mut [u8], off: usize, val: u16, endian: Endian) {
    let mut b = val.to_be_bytes();
    order_bytes(&mut b, endian);
    buf[off..off + 2].copy_from_slice(&b);
}

fn put_i16(buf: &mut [u8], off: usize, val: i16, endian: Endian) {
    put_u16(buf, off, val as u16, endian);
}

fn put_i32(buf: &mut [u8], off: usize, val: i32, endian: Endian) {
    let mut b = val.to_be_bytes();
    order_bytes(&mut b, endian);
    buf[off..off + 4].copy_from_slice(&b);
}

fn build_segy(format: SampleFormat, endian: Endian, ns: usize, traces: &[TraceSpec]) -> Vec<u8> {
    let sample_bytes = ns * format.width();
    let mut out = vec![0u8; 3600 + traces.len() * (240 + sample_bytes)];
    out[..3200].fill(b' ');

    put_u16(&mut out, 3216, 4000, endian);
    put_u16(&mut out, 3220, ns as u16, endian);
    put_u16(&mut out, 3224, format.code(), endian);
    let sig = match endian {
        Endian::Big => [1, 2, 3, 4],
        Endian::Little => [4, 3, 2, 1],
        Endian::Pair => [2, 1, 4, 3],
    };
    out[3296..3300].copy_from_slice(&sig);
    out[3500] = 2;
    out[3501] = 0;
    put_u16(&mut out, 3502, 1, endian);
    put_i16(&mut out, 3504, 0, endian);

    for (idx, tr) in traces.iter().enumerate() {
        assert_eq!(tr.raw_samples.len(), sample_bytes);
        let base = 3600 + idx * (240 + sample_bytes);
        put_i16(&mut out, base + 28, tr.trace_id, endian);
        put_i16(&mut out, base + 70, 1, endian);
        put_u16(&mut out, base + 114, ns as u16, endian);
        put_u16(&mut out, base + 116, 4000, endian);
        put_i32(&mut out, base + 188, tr.inline, endian);
        put_i32(&mut out, base + 192, tr.crossline, endian);
        out[base + 240..base + 240 + sample_bytes].copy_from_slice(&tr.raw_samples);
    }
    out
}

fn samples_to_f64(samples: Samples) -> Vec<f64> {
    match samples {
        Samples::I8(v) => v.into_iter().map(f64::from).collect(),
        Samples::U8(v) => v.into_iter().map(f64::from).collect(),
        Samples::I16(v) => v.into_iter().map(f64::from).collect(),
        Samples::U16(v) => v.into_iter().map(f64::from).collect(),
        Samples::I32(v) => v.into_iter().map(f64::from).collect(),
        Samples::U32(v) => v.into_iter().map(f64::from).collect(),
        Samples::I64(v) => v.into_iter().map(|x| x as f64).collect(),
        Samples::U64(v) => v.into_iter().map(|x| x as f64).collect(),
        Samples::F32(v) => v.into_iter().map(f64::from).collect(),
        Samples::F64(v) => v,
    }
}

fn reference_percentile_abs(values: &[f32], q: f64) -> Option<f32> {
    let mut mags: Vec<f32> = values
        .iter()
        .filter(|v| v.is_finite())
        .map(|v| v.abs())
        .collect();
    if mags.is_empty() {
        return None;
    }
    mags.sort_by(f32::total_cmp);
    let k = (((q / 100.0) * mags.len() as f64).ceil() as usize).clamp(1, mags.len()) - 1;
    Some(mags[k])
}

/// Commit `bc78304`: Pairwise byte-order window decoding for odd sample widths
/// (`Int8`, `Uint8`, `Int24`, `Uint24`) must widen reads to enclosing byte pairs
/// while leaving a trailing odd byte unswapped, so any `(start, stop, step)`
/// window decoded via `Source::section` / `Source::sample_f64` matches whole-trace
/// `File::decode` on every cell.
#[test]
fn prop_pairwise_odd_width_windows_match_whole_trace() {
    const SEED: u64 = 0xbc78_3040_0000_0001;
    const FORMATS: [SampleFormat; 4] = [
        SampleFormat::Int8,
        SampleFormat::Uint8,
        SampleFormat::Int24,
        SampleFormat::Uint24,
    ];
    let mut rng = Rng::new(SEED);

    for trial in 0..64 {
        let format = FORMATS[trial % FORMATS.len()];
        let want_odd = (trial / FORMATS.len()) % 2 == 1;
        let mut ns = rng.range_incl(5, 40);
        if (ns % 2 == 1) != want_odd {
            ns = if ns < 40 { ns + 1 } else { ns - 1 };
        }
        let n_traces = rng.range_incl(2, 12);
        let sample_bytes = ns * format.width();

        let traces: Vec<TraceSpec> = (0..n_traces)
            .map(|_| {
                let raw_samples = (0..sample_bytes).map(|_| rng.next_u8()).collect();
                TraceSpec {
                    inline: 0,
                    crossline: 0,
                    trace_id: 1,
                    raw_samples,
                }
            })
            .collect();
        let data = Arc::new(build_segy(format, Endian::Pair, ns, &traces));
        let len = data.len() as u64;
        let core =
            File::from_reader(MemReader(Arc::clone(&data)), len, &OpenOptions::default()).unwrap();
        let src = Source::from_reader(MemReader(data), len, &OpenOptions::default()).unwrap();
        assert_eq!(
            src.dims(),
            &[Dim::Trace, Dim::Time],
            "seed={SEED:#x} trial={trial} format={format:?}"
        );

        let whole = samples_to_f64(core.decode(0, n_traces).unwrap());

        for win in 0..4 {
            let y_start = if win == 0 {
                0
            } else {
                rng.range_incl(0, ns - 1)
            };
            let y_stop = if win == 0 {
                ns
            } else {
                rng.range_incl(y_start + 1, ns)
            };
            let y_step = rng.range_incl(1, 4);

            let x_start = rng.range_incl(0, n_traces - 1);
            let x_stop = rng.range_incl(x_start + 1, n_traces);
            let x_step = rng.range_incl(1, 3);

            let mut spec = PlaneSpec::new(vec![], n_traces.max(16), ns.max(16));
            spec.x_range = Some(x_start..x_stop);
            spec.x_step = x_step;
            spec.y_range = Some(y_start..y_stop);
            spec.y_step = y_step;

            let sec = src.section(&spec).unwrap();
            let xs: Vec<usize> = (x_start..x_stop).step_by(x_step).collect();
            let ys: Vec<usize> = (y_start..y_stop).step_by(y_step).collect();
            assert_eq!(
                (sec.width, sec.height),
                (xs.len(), ys.len()),
                "seed={SEED:#x} trial={trial} win={win} format={format:?} ns={ns}"
            );

            for (c, &t) in xs.iter().enumerate() {
                for (r, &s) in ys.iter().enumerate() {
                    let expected = whole[t * ns + s];
                    let got_sec = sec.value(c, r);
                    assert_eq!(
                        got_sec, expected as f32,
                        "section mismatch: seed={SEED:#x} trial={trial} win={win} \
                         format={format:?} ns={ns} trace={t} sample={s} \
                         y_range={y_start}..{y_stop} step={y_step}"
                    );
                }
            }

            // Exercise single-sample readout at window edges and the final sample (trailing odd byte).
            for &t in &[xs[0], *xs.last().unwrap()] {
                for &s in &[ys[0], *ys.last().unwrap(), ns - 1] {
                    let expected = whole[t * ns + s];
                    let got = src.sample_f64(t as u32, s).unwrap();
                    assert_eq!(
                        got, expected,
                        "sample_f64 mismatch: seed={SEED:#x} trial={trial} format={format:?} \
                         ns={ns} trace={t} sample={s}"
                    );
                }
            }
        }
    }
}

/// Commit `bc78304`: Symmetric clip calculation (`percentile_abs` / `p98`) must
/// ignore dead traces and non-finite amplitudes (`NaN`, `+inf`, `-inf`), `usable`
/// (exposed via `effective_clip`) must always return a finite strictly positive
/// clip even on all-zero or all-non-finite views, and `lut_index` must stay in
/// `0..=255` with exact polarity symmetry (`Reversed(v) == Normal(-v)`).
#[test]
fn prop_clip_ignores_dead_and_non_finite_and_is_positive() {
    const SEED: u64 = 0xbc78_3040_0000_0002;
    const QUANTILES: [f64; 6] = [0.0, 25.0, 50.0, 90.0, 98.0, 100.0];
    let mut rng = Rng::new(SEED);

    for trial in 0..128 {
        let len = rng.range_incl(1, 160);
        let mut values = Vec::with_capacity(len);
        match trial % 8 {
            0 => values.resize(len, 0.0),
            1 => {
                for _ in 0..len {
                    values.push(match rng.range_incl(0, 2) {
                        0 => f32::NAN,
                        1 => f32::INFINITY,
                        _ => f32::NEG_INFINITY,
                    });
                }
            }
            _ => {
                for _ in 0..len {
                    let pick = rng.range_incl(0, 9);
                    let v = match pick {
                        0 => f32::NAN,
                        1 => f32::INFINITY,
                        2 => f32::NEG_INFINITY,
                        3 => 0.0,
                        _ => rng.next_f32_in(-500.0, 500.0),
                    };
                    values.push(v);
                }
            }
        }

        let q = QUANTILES[trial % QUANTILES.len()];
        let got_q = percentile_abs(&values, q);
        let ref_q = reference_percentile_abs(&values, q);
        assert_eq!(
            got_q, ref_q,
            "percentile_abs mismatch: seed={SEED:#x} trial={trial} q={q}"
        );
        let got_p98 = p98(&values);
        assert_eq!(
            got_p98,
            reference_percentile_abs(&values, 98.0),
            "p98 mismatch: seed={SEED:#x} trial={trial}"
        );

        // Appending arbitrary non-finite entries must never change percentile_abs or p98.
        let mut poisoned = values.clone();
        poisoned.extend_from_slice(&[f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::NAN]);
        assert_eq!(
            percentile_abs(&poisoned, q),
            got_q,
            "non-finite altered percentile_abs: seed={SEED:#x} trial={trial} q={q}"
        );
        assert_eq!(
            p98(&poisoned),
            got_p98,
            "non-finite altered p98: seed={SEED:#x} trial={trial}"
        );

        // Exercise `usable` through `effective_clip` across valid and pathological styles.
        let section = Section {
            width: len,
            height: 1,
            values: values.clone(),
            x: Axis {
                dim: Dim::Trace,
                name: "trace".into(),
                labels: (0..len).map(|i| i as f64).collect(),
                bins: len,
            },
            y: Axis {
                dim: Dim::Time,
                name: "time (ms)".into(),
                labels: vec![0.0],
                bins: 1,
            },
            fixed: vec![],
            pixels: (len, 1),
            p98: got_p98,
            column_traces: None,
            traces_read: len,
        };

        let clip_candidates = [
            None,
            Some(0.0),
            Some(-10.0),
            Some(f32::NAN),
            Some(f32::INFINITY),
            Some(f32::NEG_INFINITY),
            Some(rng.next_f32_in(0.01, 200.0)),
        ];
        let gain_candidates = [1.0, 0.5, 2.5, 0.0, -3.0, f32::NAN, f32::INFINITY];
        for &clip_opt in &clip_candidates {
            let gain = gain_candidates[rng.range_incl(0, gain_candidates.len() - 1)];
            let style = Style {
                clip: clip_opt,
                gain,
                ..Style::default()
            };
            let eff = effective_clip(&section, &style);
            assert!(
                eff.is_finite() && eff > 0.0,
                "effective_clip must be finite and positive: seed={SEED:#x} trial={trial} \
                 clip_opt={clip_opt:?} gain={gain} got={eff}"
            );

            for &v in &values {
                let norm = lut_index(v, eff, Polarity::Normal);
                let rev = lut_index(v, eff, Polarity::Reversed);
                let neg_norm = lut_index(-v, eff, Polarity::Normal);
                if v.is_nan() {
                    assert_eq!(norm, None, "seed={SEED:#x} trial={trial}");
                    assert_eq!(rev, None, "seed={SEED:#x} trial={trial}");
                } else {
                    let a = norm.expect("non-NaN must map to a LUT index");
                    let b = rev.expect("non-NaN must map to a LUT index");
                    assert_eq!(
                        rev, neg_norm,
                        "polarity symmetry violated: seed={SEED:#x} trial={trial} v={v} eff={eff}"
                    );
                    assert!(
                        a.abs_diff(255 - b) <= 1,
                        "polarity reflection drift > 1: seed={SEED:#x} trial={trial} \
                         v={v} eff={eff} norm={a} rev={b}"
                    );
                    if v >= eff {
                        assert_eq!((a, b), (255, 0), "seed={SEED:#x} trial={trial}");
                    } else if v <= -eff {
                        assert_eq!((a, b), (0, 255), "seed={SEED:#x} trial={trial}");
                    }
                }
            }
        }

        // End-to-end dead-trace mask + non-finite samples check through Source::section.
        if (trial & 3) == 0 {
            let n_traces = rng.range_incl(3, 10);
            let ns = rng.range_incl(4, 16);
            let mut live_expected = Vec::new();
            let mut dead_flags = Vec::with_capacity(n_traces);
            let mut traces = Vec::with_capacity(n_traces);
            for t in 0..n_traces {
                let is_dead = if trial == 0 {
                    true
                } else {
                    t == 0 || rng.range_incl(0, 3) == 0
                };
                dead_flags.push(is_dead);
                let mut raw_samples = Vec::with_capacity(ns * 4);
                for _ in 0..ns {
                    let v = if is_dead {
                        1.0e9_f32
                    } else {
                        match rng.range_incl(0, 7) {
                            0 => f32::NAN,
                            1 => f32::INFINITY,
                            2 => f32::NEG_INFINITY,
                            _ => rng.next_f32_in(-50.0, 50.0),
                        }
                    };
                    if !is_dead {
                        live_expected.push(v);
                    }
                    raw_samples.extend_from_slice(&v.to_be_bytes());
                }
                traces.push(TraceSpec {
                    inline: 0,
                    crossline: 0,
                    trace_id: if is_dead { 2 } else { 1 },
                    raw_samples,
                });
            }
            let raw = Arc::new(build_segy(
                SampleFormat::IeeeFloat32,
                Endian::Big,
                ns,
                &traces,
            ));
            let len = raw.len() as u64;
            let src = Source::from_reader(MemReader(raw), len, &OpenOptions::default()).unwrap();
            let mut spec = PlaneSpec::new(vec![], n_traces.max(16), ns.max(16));
            spec.live = Some(src.trace_id_mask());
            let sec = src.section(&spec).unwrap();
            assert_eq!(
                sec.p98,
                reference_percentile_abs(&live_expected, 98.0),
                "dead/non-finite leaked into section p98: seed={SEED:#x} trial={trial}"
            );
            for (c, &is_dead) in dead_flags.iter().enumerate() {
                if is_dead {
                    for r in 0..ns {
                        assert!(
                            sec.value(c, r).is_nan(),
                            "dead trace cell not NaN: seed={SEED:#x} trial={trial} col={c} row={r}"
                        );
                    }
                }
            }
            let eff = effective_clip(&sec, &Style::default());
            assert!(
                eff.is_finite() && eff > 0.0,
                "section effective_clip invalid: seed={SEED:#x} trial={trial} got={eff}"
            );
        }
    }
}

/// Commit `bc78304`: Zero step (`x_step == 0` or `y_step == 0`) must always be
/// refused with a typed error, and stepped sections and time slices over random
/// 3D grids and windows must sample the exact same values and coordinates as the
/// corresponding positions of the unstepped section/slice.
#[test]
fn prop_stepped_sections_and_slices_match_full_section() {
    const SEED: u64 = 0xbc78_3040_0000_0003;
    let mut rng = Rng::new(SEED);

    for trial in 0..64 {
        let n_il = rng.range_incl(2, 6);
        let n_xl = rng.range_incl(2, 6);
        let ns = rng.range_incl(4, 24);
        let il_base = rng.range_incl(10, 500) as i32;
        let xl_base = rng.range_incl(10, 500) as i32;

        let mut traces = Vec::with_capacity(n_il * n_xl);
        for il in 0..n_il {
            for xl in 0..n_xl {
                let mut raw_samples = Vec::with_capacity(ns * 4);
                for s in 0..ns {
                    let val = (il * 1000 + xl * 100 + s) as f32 + rng.next_f32_in(-0.25, 0.25);
                    raw_samples.extend_from_slice(&val.to_be_bytes());
                }
                traces.push(TraceSpec {
                    inline: il_base + il as i32,
                    crossline: xl_base + xl as i32,
                    trace_id: 1,
                    raw_samples,
                });
            }
        }
        let raw = Arc::new(build_segy(
            SampleFormat::IeeeFloat32,
            Endian::Big,
            ns,
            &traces,
        ));
        let len = raw.len() as u64;
        let src = Source::from_reader(MemReader(raw), len, &OpenOptions::default()).unwrap();
        assert_eq!(
            src.dims(),
            &[Dim::Inline, Dim::Crossline, Dim::Time],
            "seed={SEED:#x} trial={trial}"
        );

        // Zero steps must always be refused with Error::Empty on both sections and slices.
        for &(x_step, y_step) in &[(0, 1), (1, 0), (0, 0)] {
            let mut bad_sec = PlaneSpec::new(vec![(Dim::Inline, 0)], 32, 32);
            bad_sec.x_step = x_step;
            bad_sec.y_step = y_step;
            assert!(
                matches!(src.section(&bad_sec), Err(Error::Empty(_))),
                "zero step not refused on section: seed={SEED:#x} trial={trial} \
                 x_step={x_step} y_step={y_step}"
            );

            let mut bad_slice = PlaneSpec::new(vec![(Dim::Time, 0)], 32, 32);
            bad_slice.x_step = x_step;
            bad_slice.y_step = y_step;
            assert!(
                matches!(src.section(&bad_slice), Err(Error::Empty(_))),
                "zero step not refused on slice: seed={SEED:#x} trial={trial} \
                 x_step={x_step} y_step={y_step}"
            );
        }

        // 1) Vertical section (fix either Inline or Crossline).
        let (fixed_dim, fixed_idx, x_len) = if rng.next_bool() {
            (Dim::Inline, rng.range_incl(0, n_il - 1), n_xl)
        } else {
            (Dim::Crossline, rng.range_incl(0, n_xl - 1), n_il)
        };
        let full_sec = src
            .section(&PlaneSpec::new(
                vec![(fixed_dim, fixed_idx)],
                x_len.max(16),
                ns.max(16),
            ))
            .unwrap();

        let x0 = rng.range_incl(0, x_len - 1);
        let x1 = rng.range_incl(x0 + 1, x_len);
        let y0 = rng.range_incl(0, ns - 1);
        let y1 = rng.range_incl(y0 + 1, ns);
        let x_step = rng.range_incl(1, 4);
        let y_step = rng.range_incl(1, 4);

        let mut sec_spec = PlaneSpec::new(vec![(fixed_dim, fixed_idx)], x_len.max(16), ns.max(16));
        sec_spec.x_range = Some(x0..x1);
        sec_spec.y_range = Some(y0..y1);
        sec_spec.x_step = x_step;
        sec_spec.y_step = y_step;
        let stepped_sec = src.section(&sec_spec).unwrap();

        let xs: Vec<usize> = (x0..x1).step_by(x_step).collect();
        let ys: Vec<usize> = (y0..y1).step_by(y_step).collect();
        assert_eq!(
            (stepped_sec.width, stepped_sec.height),
            (xs.len(), ys.len()),
            "seed={SEED:#x} trial={trial} vertical section shape"
        );
        assert_eq!(
            stepped_sec.x.labels,
            xs.iter().map(|&i| full_sec.x.labels[i]).collect::<Vec<_>>(),
            "seed={SEED:#x} trial={trial} vertical section x labels"
        );
        assert_eq!(
            stepped_sec.y.labels,
            ys.iter().map(|&i| full_sec.y.labels[i]).collect::<Vec<_>>(),
            "seed={SEED:#x} trial={trial} vertical section y labels"
        );
        for (c, &x) in xs.iter().enumerate() {
            for (r, &y) in ys.iter().enumerate() {
                assert_eq!(
                    stepped_sec.value(c, r),
                    full_sec.value(x, y),
                    "vertical section sample mismatch: seed={SEED:#x} trial={trial} \
                     c={c} r={r} x={x} y={y} x_step={x_step} y_step={y_step}"
                );
            }
        }

        // 2) Horizontal time slice (fix Time).
        let fixed_t = rng.range_incl(0, ns - 1);
        let full_slice = src
            .section(&PlaneSpec::new(
                vec![(Dim::Time, fixed_t)],
                n_il.max(16),
                n_xl.max(16),
            ))
            .unwrap();

        let sx0 = rng.range_incl(0, n_il - 1);
        let sx1 = rng.range_incl(sx0 + 1, n_il);
        let sy0 = rng.range_incl(0, n_xl - 1);
        let sy1 = rng.range_incl(sy0 + 1, n_xl);
        let sx_step = rng.range_incl(1, 4);
        let sy_step = rng.range_incl(1, 4);

        let mut slice_spec = PlaneSpec::new(vec![(Dim::Time, fixed_t)], n_il.max(16), n_xl.max(16));
        slice_spec.x_range = Some(sx0..sx1);
        slice_spec.y_range = Some(sy0..sy1);
        slice_spec.x_step = sx_step;
        slice_spec.y_step = sy_step;
        let stepped_slice = src.section(&slice_spec).unwrap();

        let sxs: Vec<usize> = (sx0..sx1).step_by(sx_step).collect();
        let sys: Vec<usize> = (sy0..sy1).step_by(sy_step).collect();
        assert_eq!(
            (stepped_slice.width, stepped_slice.height),
            (sxs.len(), sys.len()),
            "seed={SEED:#x} trial={trial} slice shape"
        );
        assert_eq!(
            stepped_slice.x.labels,
            sxs.iter()
                .map(|&i| full_slice.x.labels[i])
                .collect::<Vec<_>>(),
            "seed={SEED:#x} trial={trial} slice x labels"
        );
        assert_eq!(
            stepped_slice.y.labels,
            sys.iter()
                .map(|&i| full_slice.y.labels[i])
                .collect::<Vec<_>>(),
            "seed={SEED:#x} trial={trial} slice y labels"
        );
        for (c, &x) in sxs.iter().enumerate() {
            for (r, &y) in sys.iter().enumerate() {
                assert_eq!(
                    stepped_slice.value(c, r),
                    full_slice.value(x, y),
                    "slice sample mismatch: seed={SEED:#x} trial={trial} \
                     c={c} r={r} x={x} y={y} x_step={sx_step} y_step={sy_step}"
                );
            }
        }
    }
}

/// Commit `bc78304`: Wiggle fallback notes and `wiggle_every` trace decimation
/// across randomized pixel dimensions, trace counts, colormaps, polarities, and
/// wiggle modes must always produce valid RGBA dimensions (`width * height * 4`),
/// a valid PNG header, consistent decimation counts, and never panic.
#[test]
fn prop_wiggle_every_decimation_and_render_bounds() {
    const SEED: u64 = 0xbc78_3040_0000_0004;
    const PNG_MAGIC: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
    const WIGGLES: [Wiggle; 3] = [Wiggle::Off, Wiggle::Line, Wiggle::Area];
    let mut rng = Rng::new(SEED);

    for trial in 0..64 {
        let n_traces = rng.range_incl(2, 24);
        let ns = rng.range_incl(4, 20);
        let plot_w = rng.range_incl(8, 160);
        let plot_h = rng.range_incl(8, 96);
        let wiggle = WIGGLES[rng.range_incl(0, 2)];
        let wiggle_every = rng.range_incl(0, 6);
        let colormap = Colormap::ALL[rng.range_incl(0, Colormap::ALL.len() - 1)];
        let polarity = if rng.next_bool() {
            Polarity::Normal
        } else {
            Polarity::Reversed
        };
        let density = rng.next_bool();
        let all_zero = (trial & 15) == 0;

        let traces: Vec<TraceSpec> = (0..n_traces)
            .map(|_| {
                let mut raw_samples = Vec::with_capacity(ns * 4);
                for _ in 0..ns {
                    let v = if all_zero {
                        0.0
                    } else if rng.range_incl(0, 15) == 0 {
                        f32::NAN
                    } else {
                        rng.next_f32_in(-10.0, 10.0)
                    };
                    raw_samples.extend_from_slice(&v.to_be_bytes());
                }
                TraceSpec {
                    inline: 0,
                    crossline: 0,
                    trace_id: 1,
                    raw_samples,
                }
            })
            .collect();
        let raw = Arc::new(build_segy(
            SampleFormat::IeeeFloat32,
            Endian::Big,
            ns,
            &traces,
        ));
        let len = raw.len() as u64;
        let src = Source::from_reader(MemReader(raw), len, &OpenOptions::default()).unwrap();

        let spec = PlaneSpec::new(vec![], plot_w, plot_h);
        let style = Style {
            clip: if rng.next_bool() {
                None
            } else {
                Some(rng.next_f32_in(0.1, 20.0))
            },
            gain: rng.next_f32_in(0.25, 4.0),
            colormap,
            polarity,
            density,
            wiggle,
            xcur: rng.next_f32_in(0.5, 2.0),
            wiggle_every,
        };

        let pic = picture(&src, &spec, &style).unwrap();
        let img = render(&pic.section, &style);

        let want_w = plot_w + MARGINS.0 + MARGINS.1;
        let want_h = plot_h + MARGINS.2 + MARGINS.3;
        assert_eq!(
            (img.width, img.height),
            (want_w, want_h),
            "image dimensions mismatch: seed={SEED:#x} trial={trial}"
        );
        assert_eq!(
            img.rgba.len(),
            img.width * img.height * 4,
            "RGBA buffer length mismatch: seed={SEED:#x} trial={trial}"
        );
        assert!(
            pic.png.len() > PNG_MAGIC.len() && pic.png[..8] == PNG_MAGIC,
            "invalid PNG magic header: seed={SEED:#x} trial={trial}"
        );

        let expected_positions = if wiggle != Wiggle::Off && wiggle_every > 1 {
            n_traces.div_ceil(wiggle_every)
        } else {
            n_traces
        };
        assert_eq!(
            pic.section.x.labels.len(),
            expected_positions,
            "wiggle_every decimation count mismatch: seed={SEED:#x} trial={trial} \
             n_traces={n_traces} wiggle={wiggle:?} wiggle_every={wiggle_every}"
        );

        if wiggle == Wiggle::Off {
            assert_eq!(
                pic.note, None,
                "wiggle off must not emit note: seed={SEED:#x} trial={trial}"
            );
        } else {
            let fits = pic.section.column_traces.is_some()
                && (plot_w as f32 / pic.section.width as f32) >= WIGGLE_MIN_SPACING;
            if !fits {
                let note = pic
                    .note
                    .as_deref()
                    .expect("dense wiggle fallback must emit note");
                assert!(
                    note.contains("wiggle needs >="),
                    "unexpected fallback note: seed={SEED:#x} trial={trial} note={note:?}"
                );
            } else if wiggle_every > 1 {
                let want = format!("wiggle_every={wiggle_every}: one trace in {wiggle_every}");
                assert_eq!(
                    pic.note.as_deref(),
                    Some(want.as_str()),
                    "unexpected decimation note: seed={SEED:#x} trial={trial}"
                );
            } else {
                assert_eq!(pic.note, None, "seed={SEED:#x} trial={trial}");
            }
        }
    }
}
