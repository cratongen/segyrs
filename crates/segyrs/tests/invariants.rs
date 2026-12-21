//! Deterministic property and adversarial invariant tests for `segyrs`.

use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use segyrs::bridge::{ForeignReader, RawReader};
use segyrs::ops::{self, Budget, Crop, RegularAxes, ResortOptions, SortKey, SortStrategy};
use segyrs::write::{
    self, default_text, f32_to_ibm, f64_to_ibm, text_block, validate, Editor, Expect, FileSink,
    HeaderValues, NewFile, Overlay, SampleData, Scalars, WriteOptions, IBM_MAX,
};
use segyrs::{
    decode_block, ibm_to_f32, Endian, Error, File, Gain, HeaderDtype, HeaderField, OpenOptions,
    ReadAt, Result, Revision, SampleFormat, Samples, Scan, ScanOptions, TextEncoding,
};

/// Deterministic SplitMix64 PRNG for reproducible property tests.
struct SplitMix64(u64);

impl SplitMix64 {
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

    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    fn next_i64(&mut self) -> i64 {
        self.next_u64() as i64
    }

    fn next_f64_signed(&mut self, scale: f64) -> f64 {
        // Uniform in [-scale, scale).
        let u = (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
        (u * 2.0 - 1.0) * scale
    }

    fn range_usize(&mut self, lo: usize, hi: usize) -> usize {
        lo + (self.next_u64() as usize % (hi - lo))
    }
}

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("segyrs-inv-{label}-{}-{id}", std::process::id()));
        fs::create_dir_all(&path).unwrap();
        Self { path }
    }

    fn file(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// Non-mapped in-memory `ReadAt` (`as_bytes() == None`) to exercise the fallback path.
struct UnmappedReader(Vec<u8>);

impl ReadAt for UnmappedReader {
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        let lo = usize::try_from(offset)
            .map_err(|_| Error::Io(std::io::Error::new(ErrorKind::InvalidInput, "offset")))?;
        let hi = lo
            .checked_add(buf.len())
            .ok_or_else(|| Error::Io(std::io::Error::new(ErrorKind::InvalidInput, "overflow")))?;
        if hi > self.0.len() {
            return Err(Error::Io(std::io::Error::new(
                ErrorKind::UnexpectedEof,
                "eof",
            )));
        }
        buf.copy_from_slice(&self.0[lo..hi]);
        Ok(())
    }
}

fn samples_to_f64(samples: &Samples) -> Vec<f64> {
    match samples {
        Samples::I8(v) => v.iter().map(|&x| f64::from(x)).collect(),
        Samples::U8(v) => v.iter().map(|&x| f64::from(x)).collect(),
        Samples::I16(v) => v.iter().map(|&x| f64::from(x)).collect(),
        Samples::U16(v) => v.iter().map(|&x| f64::from(x)).collect(),
        Samples::I32(v) => v.iter().map(|&x| f64::from(x)).collect(),
        Samples::U32(v) => v.iter().map(|&x| f64::from(x)).collect(),
        Samples::I64(v) => v.iter().map(|&x| x as f64).collect(),
        Samples::U64(v) => v.iter().map(|&x| x as f64).collect(),
        Samples::F32(v) => v.iter().map(|&x| f64::from(x)).collect(),
        Samples::F64(v) => v.clone(),
    }
}

fn write_grid_f32(
    path: &Path,
    il: &[i32],
    xl: &[i32],
    ns: u32,
    samples: &[f32],
    format: SampleFormat,
    endian: Endian,
) {
    let n = il.len() as u64;
    let mut spec = NewFile::new(n, ns, 2000);
    spec.samples = Some(SampleData::F32(samples));
    spec.overlays = vec![
        Overlay {
            field: HeaderField::new(189, HeaderDtype::I32, "inline"),
            values: HeaderValues::I32(il),
        },
        Overlay {
            field: HeaderField::new(193, HeaderDtype::I32, "crossline"),
            values: HeaderValues::I32(xl),
        },
    ];
    let opts = WriteOptions {
        sample_format: Some(format),
        endian: Some(endian),
        revision: Some(Revision::Rev21),
        gain: None,
        sync: false,
    };
    write::create(path, &spec, &opts).unwrap();
}

fn assert_invalid_input<T: std::fmt::Debug>(res: Result<T>, ctx: &str) {
    match res {
        Err(Error::Io(e)) if e.kind() == ErrorKind::InvalidInput => {}
        other => panic!("{ctx}: expected InvalidInput, got {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// 1. IBM <-> IEEE float properties
// ---------------------------------------------------------------------------

#[test]
fn ibm_bijection_monotonicity_sign_and_no_nan() {
    let mut rng = SplitMix64::new(0x01b4_f10a_7001);

    // No NaN for any bit pattern.
    for word in [
        0x0000_0000u32,
        0x8000_0000,
        0x0000_0001,
        0x8000_0001,
        0x7fff_ffff,
        0xffff_ffff,
        0x6110_0000,
        0xe110_0000,
    ] {
        let f = ibm_to_f32(word);
        assert!(!f.is_nan(), "word {word:#010x} decoded to NaN");
    }
    for _ in 0..4096 {
        let word = rng.next_u32();
        let f = ibm_to_f32(word);
        assert!(!f.is_nan(), "random word {word:#010x} decoded to NaN");
        // Sign preservation for nonzero decoded values.
        if f != 0.0 {
            assert_eq!(f.is_sign_negative(), (word & 0x8000_0000) != 0);
        }
    }

    // Bijection on normalized IBM words that decode to normal f32.
    for _ in 0..4096 {
        let sign = (rng.next_u32() & 1) << 31;
        let exp = (rng.next_u32() % 128) << 24;
        // Normalized IBM fraction has top hex digit in 1..=15.
        let top = (rng.next_u32() % 15 + 1) << 20;
        let low = rng.next_u32() & 0x000f_ffff;
        let word = sign | exp | top | low;
        let x = ibm_to_f32(word);
        if x.is_normal() {
            assert_eq!(f32_to_ibm(x), Some(word), "{word:#010x} -> {x}");
        }
    }

    // Monotonicity on sorted f32 inputs.
    let mut vals: Vec<f32> = (0..1024)
        .map(|_| {
            let exp = (rng.next_u32() % 180) as i32 - 90;
            let base = rng.next_f64_signed(1.0) as f32;
            base * 2.0_f32.powi(exp)
        })
        .collect();
    vals.extend([-1e30, -1.0, -1e-30, -0.0, 0.0, 1e-30, 1.0, 1e30]);
    vals.sort_by(f32::total_cmp);
    let mut prev = f32::NEG_INFINITY;
    for v in vals {
        let w = f32_to_ibm(v).unwrap();
        let back = ibm_to_f32(w);
        assert!(back >= prev, "non-monotonic: {v} -> {back} < {prev}");
        prev = back;
    }

    // Special values & huge f64 rejection.
    assert_eq!(f32_to_ibm(f32::NAN), None);
    assert_eq!(f64_to_ibm(f64::NAN), None);
    assert_eq!(f32_to_ibm(f32::INFINITY), Some(IBM_MAX));
    assert_eq!(f32_to_ibm(f32::NEG_INFINITY), Some(0xffff_ffff));
    assert_eq!(f64_to_ibm(2.0_f64.powi(1020)), None);
    assert_eq!(f64_to_ibm(-2.0_f64.powi(1020)), None);
}

#[test]
fn ibm_directed_rounding_underflow_and_overflow_via_clip() {
    let dir = TempDir::new("ibm-dir");
    let src_path = dir.file("src.sgy");
    write_grid_f32(
        &src_path,
        &[1],
        &[1],
        3,
        &[-1.0, 0.0, 1.0],
        SampleFormat::IbmFloat32,
        Endian::Big,
    );
    let file = File::open(&src_path).unwrap();

    // Positive tiny lower bound < 2^-280 must round UP to 0x0000_0001 (not 0).
    for exp in [-281, -292, -300, -1074] {
        let tiny = 2.0_f64.powi(exp);
        let dst = dir.file(&format!("up_{}.sgy", -exp));
        let mut sink = FileSink::new(&dst, false);
        ops::clip(&file, &[0], tiny, 1.0, Budget::bytes(1 << 20), &mut sink).unwrap();
        let out = File::open(&dst).unwrap();
        let raw = out.sample_bytes(0).unwrap();
        let w0 = u32::from_be_bytes(raw[0..4].try_into().unwrap());
        let w1 = u32::from_be_bytes(raw[4..8].try_into().unwrap());
        assert_eq!(w0, 0x0000_0001, "exp={exp} sample 0");
        assert_eq!(w1, 0x0000_0001, "exp={exp} sample 1");
    }

    // Negative tiny upper bound > -2^-280 must round DOWN to 0x8000_0001 (not -0.0).
    for exp in [-281, -292, -300, -1074] {
        let tiny = -2.0_f64.powi(exp);
        let dst = dir.file(&format!("down_{}.sgy", -exp));
        let mut sink = FileSink::new(&dst, false);
        ops::clip(&file, &[0], -1.0, tiny, Budget::bytes(1 << 20), &mut sink).unwrap();
        let out = File::open(&dst).unwrap();
        let raw = out.sample_bytes(0).unwrap();
        let w1 = u32::from_be_bytes(raw[4..8].try_into().unwrap());
        let w2 = u32::from_be_bytes(raw[8..12].try_into().unwrap());
        assert_eq!(w1, 0x8000_0001, "exp={exp} sample 1");
        assert_eq!(w2, 0x8000_0001, "exp={exp} sample 2");
    }

    // Huge finite bounds >= 2^1020 must fail cleanly.
    let dst_huge = dir.file("huge.sgy");
    let mut sink = FileSink::new(&dst_huge, false);
    assert_invalid_input(
        ops::clip(
            &file,
            &[0],
            -1.0,
            2.0_f64.powi(1020),
            Budget::bytes(1 << 20),
            &mut sink,
        ),
        "IBM clip huge bound",
    );

    // Empty IBM interval between adjacent IBM floats must fail cleanly.
    let dst_empty = dir.file("empty.sgy");
    let mut sink = FileSink::new(&dst_empty, false);
    assert_invalid_input(
        ops::clip(
            &file,
            &[0],
            1.0 + 1e-10,
            1.0 + 2e-10,
            Budget::bytes(1 << 20),
            &mut sink,
        ),
        "IBM clip empty interval",
    );
}

// ---------------------------------------------------------------------------
// 2. FileSink with extended textual headers
// ---------------------------------------------------------------------------

#[test]
fn file_sink_preserves_extended_textual_headers_across_ops() {
    let dir = TempDir::new("ext-text");
    let src_path = dir.file("src_ext.sgy");

    let primary = default_text(Revision::Rev21, TextEncoding::Ebcdic);
    let ext1 = text_block(
        &["((SEG: Ext1))", "SECOND BLOCK LINE 2"],
        TextEncoding::Ebcdic,
    )
    .unwrap();
    let ext2 = text_block(&["((SEG: EndText))"], TextEncoding::Ebcdic).unwrap();
    let mut all_text = Vec::with_capacity(3 * 3200);
    all_text.extend_from_slice(&primary);
    all_text.extend_from_slice(&ext1);
    all_text.extend_from_slice(&ext2);

    let il = [20i32, 10, 30, 10];
    let xl = [2i32, 2, 1, 1];
    let samples = [
        -5.0f32, 0.5, 5.0, 2.0, // trace 0
        1.0, -2.0, 3.0, -4.0, // trace 1
        0.25, 0.75, -0.25, -0.75, // trace 2
        10.0, -10.0, 0.0, 1.5, // trace 3
    ];

    let mut spec = NewFile::new(4, 4, 2000);
    spec.text = all_text;
    spec.samples = Some(SampleData::F32(&samples));
    spec.overlays = vec![
        Overlay {
            field: HeaderField::new(189, HeaderDtype::I32, "inline"),
            values: HeaderValues::I32(&il),
        },
        Overlay {
            field: HeaderField::new(193, HeaderDtype::I32, "crossline"),
            values: HeaderValues::I32(&xl),
        },
    ];
    let opts = WriteOptions {
        sample_format: Some(SampleFormat::IeeeFloat32),
        endian: Some(Endian::Big),
        revision: Some(Revision::Rev21),
        gain: None,
        sync: false,
    };
    write::create(&src_path, &spec, &opts).unwrap();

    let src = File::open(&src_path).unwrap();
    assert_eq!(src.layout().extended_textual_blocks, 2);
    assert_eq!(src.textual_header().len(), 3);

    // Crop
    let crop_path = dir.file("cropped.sgy");
    let mut sink = FileSink::new(&crop_path, false);
    ops::crop(
        &src,
        &[3, 1],
        &Crop {
            samples: Some(1..3),
            rezero_time: false,
        },
        Budget::bytes(1 << 20),
        &mut sink,
    )
    .unwrap();
    validate(&crop_path).unwrap();
    let cropped = File::open(&crop_path).unwrap();
    assert_eq!(cropped.layout().extended_textual_blocks, 2);
    assert_eq!(cropped.textual_header().len(), 3);
    for (got, want) in cropped.textual_header().iter().zip(src.textual_header()) {
        assert_eq!(got.raw, want.raw);
    }
    assert_eq!(
        cropped.decode(0, 2).unwrap().as_f32().unwrap(),
        &[-10.0, 0.0, -2.0, 3.0]
    );

    // Clip
    let clip_path = dir.file("clipped.sgy");
    let mut sink = FileSink::new(&clip_path, false);
    ops::clip(
        &src,
        &[0, 1, 2, 3],
        -2.0,
        2.0,
        Budget::bytes(1 << 20),
        &mut sink,
    )
    .unwrap();
    validate(&clip_path).unwrap();
    let clipped = File::open(&clip_path).unwrap();
    assert_eq!(clipped.layout().extended_textual_blocks, 2);
    for (got, want) in clipped.textual_header().iter().zip(src.textual_header()) {
        assert_eq!(got.raw, want.raw);
    }
    for &v in clipped.decode(0, 4).unwrap().as_f32().unwrap() {
        assert!((-2.0..=2.0).contains(&v), "clipped value {v} out of range");
    }

    // Resort
    let sort_path = dir.file("sorted.sgy");
    let mut sink = FileSink::new(&sort_path, false);
    ops::resort(
        &src,
        &[SortKey::asc("inline"), SortKey::asc("crossline")],
        &ResortOptions::new(Budget::bytes(1 << 20)),
        &mut sink,
    )
    .unwrap();
    validate(&sort_path).unwrap();
    let sorted = File::open(&sort_path).unwrap();
    assert_eq!(sorted.layout().extended_textual_blocks, 2);
    for (got, want) in sorted.textual_header().iter().zip(src.textual_header()) {
        assert_eq!(got.raw, want.raw);
    }
    assert_eq!(sorted.inline(), &[10, 10, 20, 30]);
    assert_eq!(sorted.crossline(), &[1, 2, 2, 1]);
}

// ---------------------------------------------------------------------------
// 3. clip / clip_samples invariants, empty discrete intervals, i64/u64 saturation
// ---------------------------------------------------------------------------

#[test]
fn clip_samples_invariants_and_adversarial_bounds() {
    let mut rng = SplitMix64::new(0xc119_5a49_1e50);

    // Empty discrete intervals must error.
    assert_invalid_input(
        ops::clip_samples(&mut Samples::I16(vec![0, 1, 2, 3]), 1.2, 1.8),
        "i16 [1.2, 1.8]",
    );
    assert_invalid_input(
        ops::clip_samples(&mut Samples::I8(vec![-10, 0, 10]), 200.0, 300.0),
        "i8 [200, 300]",
    );
    assert_invalid_input(
        ops::clip_samples(&mut Samples::I8(vec![-10, 0, 10]), -300.0, -200.0),
        "i8 [-300, -200]",
    );
    assert_invalid_input(
        ops::clip_samples(&mut Samples::U8(vec![0, 5, 255]), -10.0, -0.5),
        "u8 [-10, -0.5]",
    );
    assert_invalid_input(
        ops::clip_samples(&mut Samples::I64(vec![0, i64::MAX]), 2.0_f64.powi(63), 1e20),
        "i64 [2^63, 1e20]",
    );
    assert_invalid_input(
        ops::clip_samples(&mut Samples::U64(vec![0, u64::MAX]), 2.0_f64.powi(64), 1e20),
        "u64 [2^64, 1e20]",
    );
    assert_invalid_input(
        ops::clip_samples(
            &mut Samples::F32(vec![0.0, 1.0, 2.0]),
            1.0 + 1e-10,
            1.0 + 2e-10,
        ),
        "f32 empty interval",
    );
    assert_invalid_input(
        ops::clip_samples(&mut Samples::F32(vec![0.0, 1.0]), 1e40, 2e40),
        "f32 above f32::MAX",
    );
    assert_invalid_input(
        ops::clip_samples(&mut Samples::F32(vec![0.0, 1.0]), 5.0, -5.0),
        "inverted bounds",
    );
    assert_invalid_input(
        ops::clip_samples(&mut Samples::F64(vec![0.0]), f64::NAN, 1.0),
        "NaN bound",
    );

    // Int64 / Uint64 saturation without wraparound.
    let mut s_i64 = Samples::I64(vec![i64::MIN, -100, 0, 100, i64::MAX]);
    let changed = ops::clip_samples(&mut s_i64, -1e20, 1e20).unwrap();
    assert_eq!(changed, 0);
    assert_eq!(s_i64.as_i64().unwrap(), &[i64::MIN, -100, 0, 100, i64::MAX]);

    let mut s_u64 = Samples::U64(vec![0, 100, u64::MAX]);
    let changed = ops::clip_samples(&mut s_u64, -1e20, 1e20).unwrap();
    assert_eq!(changed, 0);
    assert_eq!(s_u64.as_u64().unwrap(), &[0, 100, u64::MAX]);

    // Directed f32 rounding preserves containment: lo <= f64::from(v) <= hi.
    for _ in 0..64 {
        let a = rng.next_f64_signed(100.0);
        let b = a + rng.next_f64_signed(50.0).abs() + 1e-3;
        let orig: Vec<f32> = (0..64).map(|_| rng.next_f64_signed(200.0) as f32).collect();
        let mut s = Samples::F32(orig.clone());
        ops::clip_samples(&mut s, a, b).unwrap();
        let clipped = s.as_f32().unwrap();
        for &v in clipped {
            assert!(
                f64::from(v) >= a && f64::from(v) <= b,
                "f32 {v} outside [{a}, {b}]"
            );
        }
        // Monotonicity: if orig[i] <= orig[j], clipped[i] <= clipped[j].
        for (&oi, &ci) in orig.iter().zip(clipped) {
            for (&oj, &cj) in orig.iter().zip(clipped) {
                if oi <= oj {
                    assert!(ci <= cj);
                }
            }
        }
    }

    // Randomized i16 range containment & monotonicity.
    for _ in 0..64 {
        let a = rng.next_f64_signed(1000.0);
        let b = a + rng.next_f64_signed(500.0).abs() + 2.0;
        let orig: Vec<i16> = (0..64).map(|_| (rng.next_i64() % 2000) as i16).collect();
        let mut s = Samples::I16(orig.clone());
        ops::clip_samples(&mut s, a, b).unwrap();
        let clipped = s.as_i16().unwrap();
        for &v in clipped {
            assert!(
                f64::from(v) >= a && f64::from(v) <= b,
                "i16 {v} outside [{a}, {b}]"
            );
        }
        for (&oi, &ci) in orig.iter().zip(clipped) {
            for (&oj, &cj) in orig.iter().zip(clipped) {
                if oi <= oj {
                    assert!(ci <= cj);
                }
            }
        }
    }
}

#[test]
fn ops_clip_and_regular_fill_i64_u64_and_empty_discrete_rejection() {
    let dir = TempDir::new("clip-stream");

    // Int16: reject [1.2, 1.8]
    let p_i16 = dir.file("i16.sgy");
    {
        let mut spec = NewFile::new(2, 4, 2000);
        spec.samples = Some(SampleData::I16(&[-10, 0, 1, 2, 3, 10, 20, -20]));
        write::create(
            &p_i16,
            &spec,
            &WriteOptions {
                sample_format: Some(SampleFormat::Int16),
                sync: false,
                ..Default::default()
            },
        )
        .unwrap();
    }
    let f_i16 = File::open(&p_i16).unwrap();
    let mut sink = FileSink::new(dir.file("i16_out.sgy"), false);
    assert_invalid_input(
        ops::clip(&f_i16, &[0, 1], 1.2, 1.8, Budget::bytes(1 << 20), &mut sink),
        "ops::clip Int16 [1.2, 1.8]",
    );

    // Int8: reject [200, 300]
    let p_i8 = dir.file("i8.sgy");
    {
        let mut spec = NewFile::new(1, 4, 2000);
        spec.samples = Some(SampleData::I8(&[-128, -1, 0, 127]));
        write::create(
            &p_i8,
            &spec,
            &WriteOptions {
                sample_format: Some(SampleFormat::Int8),
                sync: false,
                ..Default::default()
            },
        )
        .unwrap();
    }
    let f_i8 = File::open(&p_i8).unwrap();
    let mut sink = FileSink::new(dir.file("i8_out.sgy"), false);
    assert_invalid_input(
        ops::clip(&f_i8, &[0], 200.0, 300.0, Budget::bytes(1 << 20), &mut sink),
        "ops::clip Int8 [200, 300]",
    );

    // Int64: reject [2^63, 1e20], and to_regular fill = 1e20 saturates to i64::MAX (not i64::MIN).
    let p_i64 = dir.file("i64.sgy");
    {
        let mut spec = NewFile::new(2, 2, 2000);
        spec.samples = Some(SampleData::I64(&[i64::MIN, 42, -7, i64::MAX]));
        spec.overlays = vec![
            Overlay {
                field: HeaderField::new(189, HeaderDtype::I32, "inline"),
                values: HeaderValues::I32(&[1, 2]),
            },
            Overlay {
                field: HeaderField::new(193, HeaderDtype::I32, "crossline"),
                values: HeaderValues::I32(&[1, 2]),
            },
        ];
        write::create(
            &p_i64,
            &spec,
            &WriteOptions {
                sample_format: Some(SampleFormat::Int64),
                revision: Some(Revision::Rev21),
                sync: false,
                ..Default::default()
            },
        )
        .unwrap();
    }
    let f_i64 = File::open(&p_i64).unwrap();
    let mut sink = FileSink::new(dir.file("i64_bad.sgy"), false);
    assert_invalid_input(
        ops::clip(
            &f_i64,
            &[0, 1],
            2.0_f64.powi(63),
            1e20,
            Budget::bytes(1 << 20),
            &mut sink,
        ),
        "ops::clip Int64 [2^63, 1e20]",
    );
    let reg_hi = ops::to_regular(&f_i64, &[0, 1], 1e20, Budget::bytes(1 << 20)).unwrap();
    let vals = reg_hi.samples.as_i64().unwrap();
    // Cell (1, 2) is missing -> filled with i64::MAX.
    assert!(!reg_hi.mask[1]);
    assert_eq!(&vals[2..4], &[i64::MAX, i64::MAX]);
    let reg_lo = ops::to_regular(&f_i64, &[0, 1], -1e20, Budget::bytes(1 << 20)).unwrap();
    assert_eq!(
        &reg_lo.samples.as_i64().unwrap()[2..4],
        &[i64::MIN, i64::MIN]
    );

    // Uint64: reject [2^64, 1e20], and to_regular fill = 1e20 saturates to u64::MAX (not 0).
    let p_u64 = dir.file("u64.sgy");
    {
        let mut spec = NewFile::new(2, 2, 2000);
        spec.samples = Some(SampleData::U64(&[0, 42, 7, u64::MAX]));
        spec.overlays = vec![
            Overlay {
                field: HeaderField::new(189, HeaderDtype::I32, "inline"),
                values: HeaderValues::I32(&[1, 2]),
            },
            Overlay {
                field: HeaderField::new(193, HeaderDtype::I32, "crossline"),
                values: HeaderValues::I32(&[1, 2]),
            },
        ];
        write::create(
            &p_u64,
            &spec,
            &WriteOptions {
                sample_format: Some(SampleFormat::Uint64),
                revision: Some(Revision::Rev21),
                sync: false,
                ..Default::default()
            },
        )
        .unwrap();
    }
    let f_u64 = File::open(&p_u64).unwrap();
    let mut sink = FileSink::new(dir.file("u64_bad.sgy"), false);
    assert_invalid_input(
        ops::clip(
            &f_u64,
            &[0, 1],
            2.0_f64.powi(64),
            1e20,
            Budget::bytes(1 << 20),
            &mut sink,
        ),
        "ops::clip Uint64 [2^64, 1e20]",
    );
    let reg_u64 = ops::to_regular(&f_u64, &[0, 1], 1e20, Budget::bytes(1 << 20)).unwrap();
    assert!(!reg_u64.mask[1]);
    assert_eq!(
        &reg_u64.samples.as_u64().unwrap()[2..4],
        &[u64::MAX, u64::MAX]
    );
}

// ---------------------------------------------------------------------------
// 4. Endian::Pair odd-width (Int8, Uint8, Int24, Uint24) odd-ns & odd-start
// ---------------------------------------------------------------------------

#[test]
fn pairwise_odd_width_window_reads_and_ops_match_whole_trace_decode() {
    let dir = TempDir::new("pair-odd");
    let mut rng = SplitMix64::new(0x9a1a_0dd1);
    let n_traces = 5usize;
    let ns = 7usize; // odd ns => odd sample byte count for Int8, Uint8, Int24, Uint24!

    for format in [
        SampleFormat::Int8,
        SampleFormat::Uint8,
        SampleFormat::Int24,
        SampleFormat::Uint24,
    ] {
        let path = dir.file(&format!("pair_{}.sgy", format.name()));
        let mut spec = NewFile::new(n_traces as u64, ns as u32, 2000);
        let i8_data: Vec<i8> = (0..n_traces * ns).map(|_| rng.next_u32() as i8).collect();
        let u8_data: Vec<u8> = (0..n_traces * ns).map(|_| rng.next_u32() as u8).collect();
        let i24_data: Vec<i32> = (0..n_traces * ns)
            .map(|_| ((rng.next_u32() as i32) << 8) >> 8)
            .collect();
        let u24_data: Vec<u32> = (0..n_traces * ns)
            .map(|_| rng.next_u32() & 0x00ff_ffff)
            .collect();
        spec.samples = Some(match format {
            SampleFormat::Int8 => SampleData::I8(&i8_data),
            SampleFormat::Uint8 => SampleData::U8(&u8_data),
            SampleFormat::Int24 => SampleData::I32(&i24_data),
            SampleFormat::Uint24 => SampleData::U32(&u24_data),
            _ => unreachable!(),
        });
        write::create(
            &path,
            &spec,
            &WriteOptions {
                sample_format: Some(format),
                endian: Some(Endian::Pair),
                revision: Some(Revision::Rev21),
                gain: None,
                sync: false,
            },
        )
        .unwrap();

        let mapped = File::open(&path).unwrap();
        let raw_bytes = fs::read(&path).unwrap();
        let len = raw_bytes.len() as u64;
        let unmapped =
            File::from_reader(UnmappedReader(raw_bytes), len, &OpenOptions::default()).unwrap();

        let expected = samples_to_f64(&mapped.decode(0, n_traces).unwrap());
        let traces: Vec<u64> = (0..n_traces as u64).collect();

        // Check every (start, stop) window on both mapped and unmapped readers.
        for start in 0..=ns {
            for stop in start..=ns {
                let got_m = samples_to_f64(&mapped.read_window(&traces, start, stop).unwrap());
                let got_u = samples_to_f64(&unmapped.read_window(&traces, start, stop).unwrap());
                let mut want = Vec::with_capacity(n_traces * (stop - start));
                for t in 0..n_traces {
                    want.extend_from_slice(&expected[t * ns + start..t * ns + stop]);
                }
                assert_eq!(got_m, want, "{} mapped {start}..{stop}", format.name());
                assert_eq!(got_u, want, "{} unmapped {start}..{stop}", format.name());
            }
        }

        // Check time_slice for every sample index.
        for s in 0..ns {
            let slice = samples_to_f64(&ops::time_slice(&mapped, &traces, s).unwrap());
            let want: Vec<f64> = (0..n_traces).map(|t| expected[t * ns + s]).collect();
            assert_eq!(slice, want, "{} time_slice {s}", format.name());
        }

        // Check ops::stats and ops::rms match expected whole-trace decode.
        let st = ops::stats(&mapped, &traces).unwrap();
        let mean_want = expected.iter().sum::<f64>() / expected.len() as f64;
        let min_want = expected.iter().copied().fold(f64::INFINITY, f64::min);
        let max_want = expected.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        assert_eq!(st.count, expected.len() as u64);
        assert_eq!(st.min, min_want);
        assert_eq!(st.max, max_want);
        assert!((st.mean - mean_want).abs() <= mean_want.abs() * 1e-12 + 1e-12);

        let rms_got = ops::rms(&mapped, &traces).unwrap();
        for (t, (&got, chunk)) in rms_got.iter().zip(expected.chunks_exact(ns)).enumerate() {
            let sum_sq: f64 = chunk.iter().map(|x| x * x).sum();
            let rms_want = (sum_sq / ns as f64).sqrt();
            assert!(
                (got - rms_want).abs() <= rms_want * 1e-12 + 1e-12,
                "{} trace {t}: got {got}, want {rms_want}",
                format.name(),
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 5. text::detect (via decode_block)
// ---------------------------------------------------------------------------

#[test]
fn text_detect_distinguishes_ebcdic_spaces_and_end_text_from_ascii() {
    // EBCDIC ((SEG: EndText)) padded with 0x40.
    let ebcdic_end = text_block(&["((SEG: EndText))"], TextEncoding::Ebcdic).unwrap();
    let decoded = decode_block(&ebcdic_end);
    assert_eq!(decoded.encoding, TextEncoding::Ebcdic);
    assert!(decoded.cards[0].starts_with("((SEG: EndText))"));

    // EBCDIC with leading blank lines (0x40).
    let ebcdic_blank_lead =
        text_block(&["", "", "LINE 3 TEXT IN EBCDIC"], TextEncoding::Ebcdic).unwrap();
    let decoded = decode_block(&ebcdic_blank_lead);
    assert_eq!(decoded.encoding, TextEncoding::Ebcdic);
    assert!(decoded.cards[2].starts_with("LINE 3 TEXT IN EBCDIC"));

    // All-0x40 (blank EBCDIC) block.
    assert_eq!(decode_block(&[0x40u8; 3200]).encoding, TextEncoding::Ebcdic);

    // ASCII ((SEG: EndText)) padded with 0x20.
    let ascii_end = text_block(&["((SEG: EndText))"], TextEncoding::Ascii).unwrap();
    let decoded = decode_block(&ascii_end);
    assert_eq!(decoded.encoding, TextEncoding::Ascii);
    assert!(decoded.cards[0].starts_with("((SEG: EndText))"));

    // ASCII with leading blank lines and embedded NULs.
    let mut ascii_null = text_block(&["", "HELLO WORLD"], TextEncoding::Ascii).unwrap();
    ascii_null[5] = 0;
    ascii_null[90] = 0;
    assert_eq!(decode_block(&ascii_null).encoding, TextEncoding::Ascii);

    // Empty block stays ASCII.
    assert_eq!(decode_block(&[]).encoding, TextEncoding::Ascii);

    // Standard C 1 prefixes.
    let ascii_c = default_text(Revision::Rev1, TextEncoding::Ascii);
    let ebcdic_c = default_text(Revision::Rev1, TextEncoding::Ebcdic);
    assert_eq!(decode_block(&ascii_c).encoding, TextEncoding::Ascii);
    assert_eq!(decode_block(&ebcdic_c).encoding, TextEncoding::Ebcdic);
}

// ---------------------------------------------------------------------------
// 6. Editor adversarial checks (Format 4, dir, write_traces overflow, ns overlap, Scalars)
// ---------------------------------------------------------------------------

#[test]
fn editor_adversarial_guards() {
    let dir = TempDir::new("editor-adv");

    // Opening a directory returns IsADirectory.
    match Editor::open(dir.path()) {
        Err(Error::Path { source, .. }) => assert_eq!(source.kind(), ErrorKind::IsADirectory),
        Err(e) => panic!("expected Path IsADirectory, got Err({e:?})"),
        Ok(_) => panic!("expected Path IsADirectory, got Ok"),
    }

    // Format 4: Editor::open without gain must refuse sample writes with Format4NeedsGain.
    let fmt4_path = dir.file("fmt4.sgy");
    {
        let mut spec = NewFile::new(2, 4, 2000);
        spec.samples = Some(SampleData::F64(&[
            1.0, -2.0, 4.0, 0.0, 8.0, 16.0, -32.0, 64.0,
        ]));
        write::create(
            &fmt4_path,
            &spec,
            &WriteOptions {
                sample_format: Some(SampleFormat::FixedGain),
                gain: Some(Gain::Rev0),
                sync: false,
                ..Default::default()
            },
        )
        .unwrap();
    }
    let ed_no_gain = Editor::open(&fmt4_path).unwrap();
    assert!(matches!(
        ed_no_gain.write_trace_samples(0, SampleData::F64(&[1.0, 2.0, 3.0, 4.0])),
        Err(Error::Format4NeedsGain)
    ));
    assert!(matches!(
        ed_no_gain.write_traces(0, SampleData::F64(&[1.0, 2.0, 3.0, 4.0])),
        Err(Error::Format4NeedsGain)
    ));
    drop(ed_no_gain);

    // With explicit gain, sample writes succeed.
    let ed_gain = Editor::open_with(
        &fmt4_path,
        &OpenOptions {
            gain: Some(Gain::Rev0),
            ..Default::default()
        },
        &Expect::default(),
    )
    .unwrap();
    ed_gain
        .write_trace_samples(0, SampleData::F64(&[2.0, -4.0, 8.0, 16.0]))
        .unwrap();
    drop(ed_gain);

    // Rev 2.1 file with 1 extra trace-header block (header_len == 480) for overflow & ns checks.
    let rev2_path = dir.file("rev2_ext.sgy");
    {
        let mut spec = NewFile::new(3, 8, 2000);
        spec.extra_trace_header_blocks = 1;
        spec.samples = Some(SampleData::F32(&[0.0; 24]));
        write::create(
            &rev2_path,
            &spec,
            &WriteOptions {
                sample_format: Some(SampleFormat::IeeeFloat32),
                revision: Some(Revision::Rev21),
                sync: false,
                ..Default::default()
            },
        )
        .unwrap();
    }
    let ed = Editor::open(&rev2_path).unwrap();

    // write_traces(u64::MAX, 2 traces) must return Err(Spec), not panic with overflow.
    assert!(matches!(
        ed.write_traces(u64::MAX, SampleData::F32(&[0.0; 16])),
        Err(Error::Spec(_))
    ));

    // 1-byte ns overlap at byte 115 (offset 114) and byte 116 (offset 115) -> FormatChange.
    assert!(matches!(
        ed.write_header_column(
            &HeaderField::new(115, HeaderDtype::I8, "ns_hi"),
            HeaderValues::Fill(1),
        ),
        Err(Error::FormatChange)
    ));
    assert!(matches!(
        ed.write_header_column(
            &HeaderField::new(116, HeaderDtype::I8, "ns_lo"),
            HeaderValues::Fill(99),
        ),
        Err(Error::FormatChange)
    ));

    // Rev 2 ext1 ext_ns overlap at bytes 377..=380 (0-based 376..380) -> FormatChange.
    assert!(matches!(
        ed.write_header_column(
            &HeaderField::new(380, HeaderDtype::I8, "ext_ns_lsb"),
            HeaderValues::Fill(99),
        ),
        Err(Error::FormatChange)
    ));
    assert!(matches!(
        ed.write_header_column(
            &HeaderField::new(377, HeaderDtype::U32, "ext_ns"),
            HeaderValues::Fill(99),
        ),
        Err(Error::FormatChange)
    ));

    // Mismatched Scalars::PerTrace length -> Spec error (no rayon panic), in both Editor & create.
    let bad_overlay = Overlay {
        field: HeaderField::new(181, HeaderDtype::I32, "cdp_x"),
        values: HeaderValues::Scaled {
            values: &[100.0, 200.0, 300.0],
            scalars: Scalars::PerTrace(&[1, 1]), // length 2 != 3
        },
    };
    assert!(matches!(
        ed.write_header_columns(std::slice::from_ref(&bad_overlay), None),
        Err(Error::Spec(_))
    ));
    let mut create_spec = NewFile::new(3, 4, 2000);
    create_spec.samples = Some(SampleData::F32(&[0.0; 12]));
    create_spec.overlays = vec![bad_overlay];
    assert!(matches!(
        write::create(
            dir.file("bad_scalars.sgy"),
            &create_spec,
            &WriteOptions {
                sample_format: Some(SampleFormat::IeeeFloat32),
                sync: false,
                ..Default::default()
            },
        ),
        Err(Error::Spec(_))
    ));
}

// ---------------------------------------------------------------------------
// 7. File::decode overflow & ns == 0 bounds checks
// ---------------------------------------------------------------------------

#[test]
fn file_decode_overflow_and_zero_ns_bounds() {
    let dir = TempDir::new("bounds");
    let p_norm = dir.file("norm.sgy");
    write_grid_f32(
        &p_norm,
        &[1, 2],
        &[1, 1],
        4,
        &[1.0; 8],
        SampleFormat::IeeeFloat32,
        Endian::Big,
    );
    let f = File::open(&p_norm).unwrap();
    assert_invalid_input(f.decode(usize::MAX, 1), "decode(usize::MAX, 1)");
    assert_invalid_input(f.decode(1, usize::MAX), "decode(1, usize::MAX)");

    // ns == 0 file must still validate trace bounds on decode_indices & read_window.
    let p_zero = dir.file("zero_ns.sgy");
    {
        let mut spec = NewFile::new(3, 0, 2000);
        spec.overlays = vec![
            Overlay {
                field: HeaderField::new(189, HeaderDtype::I32, "inline"),
                values: HeaderValues::I32(&[1, 1, 2]),
            },
            Overlay {
                field: HeaderField::new(193, HeaderDtype::I32, "crossline"),
                values: HeaderValues::I32(&[1, 2, 1]),
            },
        ];
        write::create(
            &p_zero,
            &spec,
            &WriteOptions {
                sample_format: Some(SampleFormat::IeeeFloat32),
                revision: Some(Revision::Rev21),
                sync: false,
                ..Default::default()
            },
        )
        .unwrap();
    }
    let fz = File::open(&p_zero).unwrap();
    assert_eq!(fz.layout().n_samples, 0);
    assert_eq!(fz.layout().n_traces, 3);
    assert_invalid_input(fz.decode_indices(&[999]), "ns==0 decode_indices(999)");
    assert_invalid_input(fz.read_window(&[999], 0, 0), "ns==0 read_window(999)");
    assert!(fz.decode_indices(&[0, 2]).unwrap().is_empty());
}

// ---------------------------------------------------------------------------
// 8. ops::regular: empty traces, ns == 0 mask, checked sparse grid sizing
// ---------------------------------------------------------------------------

#[test]
fn regular_empty_zero_ns_and_budget_overflow() {
    let dir = TempDir::new("regular");

    // Empty traces on a normal file.
    let p = dir.file("grid.sgy");
    write_grid_f32(
        &p,
        &[10, 10, 20],
        &[1, 2, 1],
        4,
        &[1.0; 12],
        SampleFormat::IeeeFloat32,
        Endian::Big,
    );
    let f = File::open(&p).unwrap();

    let axes = ops::regular_axes(&f, &[]).unwrap();
    assert!(axes.inlines.is_empty());
    assert!(axes.crosslines.is_empty());
    assert!(axes.offsets.is_empty());
    assert_eq!(axes.cells(), 0);

    let reg = ops::to_regular(&f, &[], 0.0, Budget::bytes(1 << 20)).unwrap();
    assert_eq!(reg.axes.cells(), 0);
    assert!(reg.mask.is_empty());
    assert!(reg.samples.is_empty());

    let empty_out = dir.file("empty_reg.sgy");
    let mut sink = FileSink::new(&empty_out, false);
    let rep = ops::to_regular_stream(&f, &[], 0.0, Budget::bytes(1 << 20), &mut sink).unwrap();
    assert_eq!(rep.cells, 0);
    assert_eq!(rep.filled, 0);
    assert_eq!(sink.traces(), 0);

    // ns == 0 sparse file: mask must still record present cells as true.
    let p_zero = dir.file("zero_sparse.sgy");
    {
        let mut spec = NewFile::new(3, 0, 2000);
        spec.overlays = vec![
            Overlay {
                field: HeaderField::new(189, HeaderDtype::I32, "inline"),
                values: HeaderValues::I32(&[1, 1, 2]),
            },
            Overlay {
                field: HeaderField::new(193, HeaderDtype::I32, "crossline"),
                values: HeaderValues::I32(&[1, 2, 1]),
            },
        ];
        write::create(
            &p_zero,
            &spec,
            &WriteOptions {
                sample_format: Some(SampleFormat::IeeeFloat32),
                revision: Some(Revision::Rev21),
                sync: false,
                ..Default::default()
            },
        )
        .unwrap();
    }
    let fz = File::open(&p_zero).unwrap();
    let reg_z = ops::to_regular(&fz, &[0, 1, 2], 0.0, Budget::bytes(1 << 20)).unwrap();
    assert_eq!(reg_z.axes.cells(), 4);
    assert_eq!(reg_z.mask, [true, true, true, false]);
    assert!(reg_z.samples.is_empty());

    // Sparse grid exceeding budget returns OutOfMemory cleanly (no panic).
    let p_sparse = dir.file("sparse_big.sgy");
    write_grid_f32(
        &p_sparse,
        &[0, 1, 1000],
        &[0, 0, 1000],
        16,
        &[1.0; 48],
        SampleFormat::IeeeFloat32,
        Endian::Big,
    );
    let fs_big = File::open(&p_sparse).unwrap();
    match ops::to_regular(&fs_big, &[0, 1, 2], 0.0, Budget::bytes(4096)) {
        Err(Error::Io(e)) if e.kind() == ErrorKind::OutOfMemory => {}
        other => panic!("expected OutOfMemory for sparse grid, got {other:?}"),
    }

    // RegularAxes::cells saturates instead of panicking on large dimensions.
    let huge_axes = RegularAxes {
        inlines: vec![0; 1024],
        crosslines: vec![0; 1024],
        offsets: vec![0; 2],
    };
    assert_eq!(huge_axes.cells(), 1024 * 1024 * 2);
}

// ---------------------------------------------------------------------------
// 9. ops::slice_horizon sentinel & checked arithmetic
// ---------------------------------------------------------------------------

#[test]
fn slice_horizon_out_of_bounds_picks_are_all_false() {
    let dir = TempDir::new("horizon");
    let path = dir.file("h.sgy");
    let ns = 8usize;
    let samples: Vec<f32> = (0..4 * ns).map(|i| (i + 1) as f32).collect();
    write_grid_f32(
        &path,
        &[1, 1, 2, 2],
        &[1, 2, 1, 2],
        ns as u32,
        &samples,
        SampleFormat::IeeeFloat32,
        Endian::Big,
    );
    let f = File::open(&path).unwrap();

    // Picks: -1 (missing sentinel), 0 (valid start), ns as i64 (past end), i64::MIN (extreme).
    let picks = [-1i64, 0, ns as i64, i64::MIN];
    let win = ops::slice_horizon(&f, &[0, 1, 2, 3], &picks, 5, 5).unwrap();
    let width = 11;
    assert_eq!(win.width, width);
    let vals = win.samples.as_f32().unwrap();

    // Rows 0, 2, 3 have out-of-bounds picks: entire row must be valid=false and 0.0!
    for row in [0usize, 2, 3] {
        let v_row = &win.valid[row * width..(row + 1) * width];
        let s_row = &vals[row * width..(row + 1) * width];
        assert!(
            v_row.iter().all(|&b| !b),
            "row {row} had true in valid: {v_row:?}"
        );
        assert!(
            s_row.iter().all(|&x| x == 0.0),
            "row {row} had nonzero sample"
        );
    }

    // Row 1 (trace 1, pick 0, above=5, below=5): slots 0..5 false, slots 5..11 true matching samples 0..6.
    let v1 = &win.valid[width..2 * width];
    let s1 = &vals[width..2 * width];
    assert_eq!(&v1[..5], &[false; 5]);
    assert_eq!(&v1[5..], &[true; 6]);
    assert_eq!(&s1[5..], &samples[ns..ns + 6]);

    // Overflowing above + below + 1 returns InvalidInput.
    assert_invalid_input(
        ops::slice_horizon(&f, &[0], &[0], usize::MAX, 1),
        "slice_horizon overflow",
    );
}

// ---------------------------------------------------------------------------
// 10. index_cache concurrent multithreaded opens
// ---------------------------------------------------------------------------

#[test]
fn index_cache_concurrent_opens_never_collide() {
    let dir = TempDir::new("cache-race");
    let segy_path = dir.file("vol.sgy");
    let cache_dir = dir.path().join("cache");

    let n = 64usize;
    let il: Vec<i32> = (0..n).map(|i| (i / 8) as i32 + 1).collect();
    let xl: Vec<i32> = (0..n).map(|i| (i % 8) as i32 + 1).collect();
    let samples = vec![1.0f32; n * 4];
    write_grid_f32(
        &segy_path,
        &il,
        &xl,
        4,
        &samples,
        SampleFormat::IeeeFloat32,
        Endian::Big,
    );

    // 8 threads concurrently opening with Scan::Full (every thread writes the cache).
    std::thread::scope(|s| {
        let handles: Vec<_> = (0..8)
            .map(|_| {
                let p = &segy_path;
                let c = &cache_dir;
                let il = &il[..];
                let xl = &xl[..];
                s.spawn(move || {
                    for _ in 0..4 {
                        let scan = ScanOptions {
                            scan: Scan::Full,
                            index_cache: Some(c.clone()),
                        };
                        let f = File::open_scan(p, &OpenOptions::default(), &scan).unwrap();
                        assert_eq!(f.layout().n_traces, n as u64);
                        assert_eq!(f.inline(), il);
                        assert_eq!(f.crossline(), xl);
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
    });

    // Subsequent open with Scan::Auto loads cleanly from cache.
    let f = File::open_scan(
        &segy_path,
        &OpenOptions::default(),
        &ScanOptions {
            scan: Scan::Auto,
            index_cache: Some(cache_dir.clone()),
        },
    )
    .unwrap();
    assert_eq!(f.inline(), &il[..]);

    // No stray temp files left behind.
    let stray = fs::read_dir(&cache_dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .any(|e| e.file_name().to_string_lossy().contains(".tmp."));
    assert!(!stray, "stray temp file in index cache dir");
}

// ---------------------------------------------------------------------------
// 11. bridge::RawReader zero-length read guard
// ---------------------------------------------------------------------------

#[test]
fn bridge_zero_len_read_and_prefetch_are_safe() {
    let reader: Arc<dyn ReadAt> = Arc::new(UnmappedReader(vec![1, 2, 3, 4]));
    let raw = RawReader::export(reader, 4);
    raw.check().unwrap();
    // SAFETY: `raw` was just exported and checked.
    let foreign = unsafe { ForeignReader::new(&raw) };
    foreign.read_at(0, &mut []).unwrap();
    foreign.prefetch(&[]).unwrap();
    let mut buf = [0u8; 4];
    foreign.read_at(0, &mut buf).unwrap();
    assert_eq!(buf, [1, 2, 3, 4]);
}

// ---------------------------------------------------------------------------
// 12. All 14 SampleFormats x 3 Endians round-trip & byte-offset arithmetic
// ---------------------------------------------------------------------------

#[test]
fn all_14_formats_x_3_endians_round_trip_and_offsets() {
    let dir = TempDir::new("all-formats");
    let mut rng = SplitMix64::new(0x0014_0003_ea01);
    let n_traces = 3u64;
    let ns = 5u32; // odd ns to stress Pairwise too

    let formats = [
        SampleFormat::IbmFloat32,
        SampleFormat::Int32,
        SampleFormat::Int16,
        SampleFormat::FixedGain,
        SampleFormat::IeeeFloat32,
        SampleFormat::IeeeFloat64,
        SampleFormat::Int24,
        SampleFormat::Int8,
        SampleFormat::Int64,
        SampleFormat::Uint32,
        SampleFormat::Uint16,
        SampleFormat::Uint64,
        SampleFormat::Uint24,
        SampleFormat::Uint8,
    ];
    let endians = [Endian::Big, Endian::Little, Endian::Pair];
    let total = (n_traces as usize) * (ns as usize);

    for format in formats {
        for endian in endians {
            let path = dir.file(&format!("{}_{}.sgy", format.name(), endian.as_str()));
            let mut spec = NewFile::new(n_traces, ns, 2000);

            let v_i8: Vec<i8> = (0..total).map(|_| rng.next_u32() as i8).collect();
            let v_u8: Vec<u8> = (0..total).map(|_| rng.next_u32() as u8).collect();
            let v_i16: Vec<i16> = (0..total).map(|_| rng.next_u32() as i16).collect();
            let v_u16: Vec<u16> = (0..total).map(|_| rng.next_u32() as u16).collect();
            let v_i24: Vec<i32> = (0..total)
                .map(|_| ((rng.next_u32() as i32) << 8) >> 8)
                .collect();
            let v_u24: Vec<u32> = (0..total).map(|_| rng.next_u32() & 0x00ff_ffff).collect();
            let v_i32: Vec<i32> = (0..total).map(|_| rng.next_u32() as i32).collect();
            let v_u32: Vec<u32> = (0..total).map(|_| rng.next_u32()).collect();
            let v_i64: Vec<i64> = (0..total).map(|_| rng.next_i64()).collect();
            let v_u64: Vec<u64> = (0..total).map(|_| rng.next_u64()).collect();
            let v_f32: Vec<f32> = (0..total)
                .map(|_| rng.next_f64_signed(100.0) as f32)
                .collect();
            let v_f64: Vec<f64> = (0..total).map(|_| rng.next_f64_signed(1e6)).collect();
            let v_gain: Vec<f64> = (0..total).map(|i| ((i as i32 - 7) * 8) as f64).collect();

            spec.samples = Some(match format {
                SampleFormat::Int8 => SampleData::I8(&v_i8),
                SampleFormat::Uint8 => SampleData::U8(&v_u8),
                SampleFormat::Int16 => SampleData::I16(&v_i16),
                SampleFormat::Uint16 => SampleData::U16(&v_u16),
                SampleFormat::Int24 => SampleData::I32(&v_i24),
                SampleFormat::Uint24 => SampleData::U32(&v_u24),
                SampleFormat::Int32 => SampleData::I32(&v_i32),
                SampleFormat::Uint32 => SampleData::U32(&v_u32),
                SampleFormat::Int64 => SampleData::I64(&v_i64),
                SampleFormat::Uint64 => SampleData::U64(&v_u64),
                SampleFormat::IbmFloat32 | SampleFormat::IeeeFloat32 => SampleData::F32(&v_f32),
                SampleFormat::IeeeFloat64 => SampleData::F64(&v_f64),
                SampleFormat::FixedGain => SampleData::F64(&v_gain),
            });

            let gain = (format == SampleFormat::FixedGain).then_some(Gain::Rev0);
            let written = write::create(
                &path,
                &spec,
                &WriteOptions {
                    sample_format: Some(format),
                    endian: Some(endian),
                    revision: Some(Revision::Rev21),
                    gain,
                    sync: false,
                },
            )
            .unwrap();

            // Byte-offset invariant: total size == 3600 + n_traces * (240 + ns * width).
            let expected_stride = 240u64 + u64::from(ns) * format.width() as u64;
            assert_eq!(written, 3600 + n_traces * expected_stride);

            let f = File::open_with(
                &path,
                &OpenOptions {
                    gain,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(f.format(), format);
            assert_eq!(f.endian(), endian);
            assert_eq!(f.stride(), expected_stride);
            assert_eq!(f.layout().data_start, 3600);

            let dec = f.decode(0, n_traces as usize).unwrap();
            match format {
                SampleFormat::Int8 => assert_eq!(dec.as_i8().unwrap(), &v_i8[..]),
                SampleFormat::Uint8 => assert_eq!(dec.as_u8().unwrap(), &v_u8[..]),
                SampleFormat::Int16 => assert_eq!(dec.as_i16().unwrap(), &v_i16[..]),
                SampleFormat::Uint16 => assert_eq!(dec.as_u16().unwrap(), &v_u16[..]),
                SampleFormat::Int24 => assert_eq!(dec.as_i32().unwrap(), &v_i24[..]),
                SampleFormat::Uint24 => assert_eq!(dec.as_u32().unwrap(), &v_u24[..]),
                SampleFormat::Int32 => assert_eq!(dec.as_i32().unwrap(), &v_i32[..]),
                SampleFormat::Uint32 => assert_eq!(dec.as_u32().unwrap(), &v_u32[..]),
                SampleFormat::Int64 => assert_eq!(dec.as_i64().unwrap(), &v_i64[..]),
                SampleFormat::Uint64 => assert_eq!(dec.as_u64().unwrap(), &v_u64[..]),
                SampleFormat::IeeeFloat32 => assert_eq!(dec.as_f32().unwrap(), &v_f32[..]),
                SampleFormat::IeeeFloat64 => assert_eq!(dec.as_f64().unwrap(), &v_f64[..]),
                SampleFormat::FixedGain => assert_eq!(dec.as_f64().unwrap(), &v_gain[..]),
                SampleFormat::IbmFloat32 => {
                    for (&got, &want) in dec.as_f32().unwrap().iter().zip(&v_f32) {
                        assert!(
                            (got - want).abs() <= want.abs() * 1e-6 + 1e-6,
                            "IBM {endian}: got {got}, want {want}"
                        );
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 13. Conservation under resort & Welford stats / rms bounds
// ---------------------------------------------------------------------------

#[test]
fn resort_conserves_trace_multiset_and_stats_satisfy_mathematical_bounds() {
    let dir = TempDir::new("resort-stats");
    let src_path = dir.file("unsorted.sgy");
    let mut rng = SplitMix64::new(0x50a7_57a7);

    let n = 40usize;
    let ns = 12usize;
    // Generate distinct (il, xl) pairs then shuffle with Fisher-Yates.
    let mut keys: Vec<(i32, i32)> = (0..n)
        .map(|i| ((i / 5) as i32 + 100, (i % 5) as i32 + 1))
        .collect();
    for i in (1..n).rev() {
        let j = rng.range_usize(0, i + 1);
        keys.swap(i, j);
    }
    let il: Vec<i32> = keys.iter().map(|k| k.0).collect();
    let xl: Vec<i32> = keys.iter().map(|k| k.1).collect();
    let samples: Vec<f32> = (0..n * ns)
        .map(|_| rng.next_f64_signed(50.0) as f32)
        .collect();

    write_grid_f32(
        &src_path,
        &il,
        &xl,
        ns as u32,
        &samples,
        SampleFormat::IeeeFloat32,
        Endian::Big,
    );
    let src = File::open(&src_path).unwrap();

    // Check Welford stats & rms mathematical bounds.
    let traces: Vec<u64> = (0..n as u64).collect();
    let st = ops::stats(&src, &traces).unwrap();
    assert_eq!(st.count, (n * ns) as u64);
    assert_eq!(st.nan, 0);
    assert_eq!(st.infinite, 0);
    assert!(st.min <= st.mean && st.mean <= st.max);
    assert!(st.variance() >= 0.0);
    assert!(st.std() >= 0.0);
    assert!(st.rms() + 1e-12 >= st.mean.abs());

    // rms^2 == mean^2 + variance (up to floating-point rounding).
    let lhs = st.rms() * st.rms();
    let rhs = st.mean * st.mean + st.variance();
    assert!(
        (lhs - rhs).abs() <= lhs.max(1.0) * 1e-10,
        "lhs={lhs} rhs={rhs}"
    );

    // Per-trace RMS pooled equals global RMS.
    let trace_rms = ops::rms(&src, &traces).unwrap();
    let pooled = (trace_rms.iter().map(|r| r * r).sum::<f64>() / n as f64).sqrt();
    assert!(
        (pooled - st.rms()).abs() <= st.rms().max(1.0) * 1e-10,
        "pooled={pooled} global={}",
        st.rms()
    );

    // Resort with both InMemory and External strategies; verify conservation of multiset & order.
    let mut src_multiset: Vec<Vec<u8>> = (0..n as u64)
        .map(|t| src.sample_bytes(t).unwrap())
        .collect();
    src_multiset.sort();

    for (tag, strategy) in [
        ("inmem", SortStrategy::InMemory),
        ("external", SortStrategy::External),
    ] {
        let out_path = dir.file(&format!("sorted_{tag}.sgy"));
        let mut sink = FileSink::new(&out_path, false);
        let mut opts = ResortOptions::new(Budget::bytes(1 << 20));
        opts.strategy = strategy;
        opts.tmp_dir = Some(dir.path().to_path_buf());
        ops::resort(
            &src,
            &[SortKey::asc("inline"), SortKey::asc("crossline")],
            &opts,
            &mut sink,
        )
        .unwrap();

        let out = File::open(&out_path).unwrap();
        assert_eq!(out.layout().n_traces, n as u64);

        // Keys are monotonically non-decreasing.
        for i in 1..n {
            let prev = (out.inline()[i - 1], out.crossline()[i - 1]);
            let cur = (out.inline()[i], out.crossline()[i]);
            assert!(
                prev <= cur,
                "{tag}: out of order at {i}: {prev:?} > {cur:?}"
            );
        }

        // Exact sample byte multiset conservation.
        let mut out_multiset: Vec<Vec<u8>> = (0..n as u64)
            .map(|t| out.sample_bytes(t).unwrap())
            .collect();
        out_multiset.sort();
        assert_eq!(out_multiset, src_multiset, "{tag}: sample multiset changed");

        // Global stats conserved across resort.
        let st_out = ops::stats(&out, &traces).unwrap();
        assert_eq!(st_out.min, st.min);
        assert_eq!(st_out.max, st.max);
        assert!((st_out.mean - st.mean).abs() <= 1e-10);
        assert!((st_out.rms() - st.rms()).abs() <= 1e-10);
    }
}
