//! Deterministic seeded property tests generalizing historical bug fixes.
//!
//! Uses a self-contained SplitMix64 PRNG with zero external crates so every
//! failure prints its exact `(seed, trial, trial_seed)` for instant replay.

mod common;

use std::fs;
use std::io;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use segyrs::bridge::{python_class, python_error, ForeignReader, RawReader};
use segyrs::ops::{self, available_ram, Budget, Crop};
use segyrs::write::{
    create, default_text, f32_to_ibm, text_block, validate, Editor, Expect, FileSink, HeaderValues,
    NewFile, SampleData, WriteOptions,
};
use segyrs::{
    apply_scalar, decode_into, ibm_to_f32, Endian, Error, File, GainConvention, GeometryKind,
    HeaderDtype, HeaderField, HeaderSpec, OpenOptions, ReadAt, Result, Revision, SampleFormat,
    SamplesMut, TextEncoding,
};

/// Deterministic SplitMix64 PRNG.
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    fn next_bool(&mut self) -> bool {
        (self.next_u64() & 1) == 1
    }

    fn gen_range_u64(&mut self, lo: u64, hi_exclusive: u64) -> u64 {
        debug_assert!(lo < hi_exclusive);
        lo + (self.next_u64() % (hi_exclusive - lo))
    }

    fn gen_range_usize(&mut self, lo: usize, hi_exclusive: usize) -> usize {
        self.gen_range_u64(lo as u64, hi_exclusive as u64) as usize
    }

    fn gen_range_i32(&mut self, lo: i32, hi_exclusive: i32) -> i32 {
        let span = (i64::from(hi_exclusive) - i64::from(lo)) as u64;
        (i64::from(lo) + (self.next_u64() % span) as i64) as i32
    }

    /// Uniform float in `(0.0, 1.0]`.
    fn next_unit_f64(&mut self) -> f64 {
        let n = (self.next_u64() >> 11) + 1;
        (n as f64) / ((1u64 << 53) as f64)
    }

    fn choose<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.gen_range_usize(0, items.len())]
    }

    fn fill_bytes(&mut self, buf: &mut [u8]) {
        for chunk in buf.chunks_mut(8) {
            let word = self.next_u64().to_le_bytes();
            chunk.copy_from_slice(&word[..chunk.len()]);
        }
    }
}

/// Run `trials` deterministic iterations derived from `seed`, reporting exact
/// seed and trial coordinates if any assertion fails.
fn run_property(name: &str, seed: u64, trials: usize, mut f: impl FnMut(&mut SplitMix64, usize)) {
    for trial in 0..trials {
        let mut mixer = SplitMix64::new(seed ^ (trial as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let trial_seed = mixer.next_u64();
        let mut rng = SplitMix64::new(trial_seed);
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            f(&mut rng, trial);
        }));
        if let Err(payload) = outcome {
            let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                (*s).to_string()
            } else if let Some(s) = payload.downcast_ref::<String>() {
                s.clone()
            } else {
                "<non-string panic>".to_string()
            };
            panic!(
                "property `{name}` failed on trial {trial}/{trials} \
                 (seed={seed:#018x}, trial_seed={trial_seed:#018x}): {msg}"
            );
        }
    }
}

/// Minimal in-memory `ReadAt` for synthetic SEG-Y buffers.
struct MemReader(Vec<u8>);

impl ReadAt for MemReader {
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        let start = usize::try_from(offset)
            .map_err(|_| Error::Io(io::Error::new(io::ErrorKind::InvalidInput, "bad offset")))?;
        let end = start.checked_add(buf.len()).ok_or_else(|| {
            Error::Io(io::Error::new(
                io::ErrorKind::InvalidInput,
                "range overflow",
            ))
        })?;
        let src = self.0.get(start..end).ok_or_else(|| {
            Error::Io(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "read past end of memory buffer",
            ))
        })?;
        buf.copy_from_slice(src);
        Ok(())
    }

    fn as_bytes(&self) -> Option<&[u8]> {
        Some(&self.0)
    }
}

/// Virtual multi-hundred-MiB `ReadAt` backed only by a 3600-byte header plus a
/// constant filler byte, recording the largest buffer ever requested.
struct VirtualReader {
    head: Vec<u8>,
    len: u64,
    fill: u8,
    max_buf: AtomicUsize,
    calls: AtomicUsize,
}

impl ReadAt for VirtualReader {
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        self.max_buf.fetch_max(buf.len(), Ordering::Relaxed);
        self.calls.fetch_add(1, Ordering::Relaxed);
        let end = offset.checked_add(buf.len() as u64).ok_or_else(|| {
            Error::Io(io::Error::new(
                io::ErrorKind::InvalidInput,
                "offset overflow",
            ))
        })?;
        if end > self.len {
            return Err(Error::Io(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "virtual read past end",
            )));
        }
        buf.fill(self.fill);
        let head_len = self.head.len() as u64;
        if offset < head_len {
            let copy_end = end.min(head_len);
            let n = (copy_end - offset) as usize;
            let src_lo = offset as usize;
            buf[..n].copy_from_slice(&self.head[src_lo..src_lo + n]);
        }
        Ok(())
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

fn put_u32(buf: &mut [u8], off: usize, val: u32, endian: Endian) {
    let mut b = val.to_be_bytes();
    order_bytes(&mut b, endian);
    buf[off..off + 4].copy_from_slice(&b);
}

fn put_i32(buf: &mut [u8], off: usize, val: i32, endian: Endian) {
    put_u32(buf, off, val as u32, endian);
}

fn put_u64(buf: &mut [u8], off: usize, val: u64, endian: Endian) {
    let mut b = val.to_be_bytes();
    order_bytes(&mut b, endian);
    buf[off..off + 8].copy_from_slice(&b);
}

fn get_i16(buf: &[u8], off: usize, endian: Endian) -> i16 {
    let mut b: [u8; 2] = buf[off..off + 2].try_into().unwrap();
    order_bytes(&mut b, endian);
    i16::from_be_bytes(b)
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

fn put_rev2_sig(bin: &mut [u8], endian: Endian) {
    put_u32(bin, 96, 0x0102_0304, endian);
}

fn delay_scale(scalar: i16) -> (i128, i128) {
    match scalar {
        0 => (1, 1),
        s if s > 0 => (i128::from(s), 1),
        s => (1, -i128::from(s)),
    }
}

fn remove_dir_quiet(path: &Path) {
    let _ = fs::remove_dir_all(path);
}

/// Commit `3693b9f` (`fix(core): read available RAM and refuse directories on
/// Windows and macOS`): `available_ram()` and `Budget::fraction_of_available`
/// must succeed on this OS, return positive monotonic budgets for ordered
/// fractions in `(0, 1]`, and reject out-of-range / non-finite fractions.
#[test]
fn prop_budget_from_available_monotonic_and_rejects_invalid() {
    let ram = available_ram().expect("available_ram must succeed on this OS");
    assert!(ram > 0, "available_ram returned 0");
    let default_budget = Budget::from_available().expect("Budget::from_available must succeed");
    assert!(default_budget.get() > 0);

    run_property(
        "prop_budget_from_available_monotonic_and_rejects_invalid",
        0x3693_b9f0_0000_0001,
        128,
        |rng, trial| {
            // Keep at least a 0.15 gap between f1 and f2 so live OS memory
            // fluctuations across parallel tests cannot invert ordering.
            let f1 = rng.next_unit_f64() * 0.85;
            let f2 = (f1 + 0.15 + rng.next_unit_f64() * (0.85 - f1)).min(1.0);
            assert!(f1 > 0.0 && f1 <= f2 && f2 <= 1.0);

            let b1 = Budget::fraction_of_available(f1)
                .unwrap_or_else(|e| panic!("fraction_of_available({f1}) failed: {e}"));
            let b2 = Budget::fraction_of_available(f2)
                .unwrap_or_else(|e| panic!("fraction_of_available({f2}) failed: {e}"));
            assert!(b1.get() > 0, "budget for {f1} was zero");
            assert!(b2.get() > 0, "budget for {f2} was zero");
            assert!(
                b1.get() <= b2.get(),
                "non-monotonic budgets: f1={f1} -> {}, f2={f2} -> {}",
                b1.get(),
                b2.get()
            );

            let invalid = match trial % 6 {
                0 => 0.0,
                1 => -0.0,
                2 => -(rng.next_unit_f64() * 1e6),
                3 => 1.0 + rng.next_unit_f64() * 1e6,
                4 => f64::NAN,
                _ => {
                    if rng.next_bool() {
                        f64::INFINITY
                    } else {
                        f64::NEG_INFINITY
                    }
                }
            };
            let err = match Budget::fraction_of_available(invalid) {
                Ok(b) => panic!("invalid fraction {invalid} must be rejected, got {b:?}"),
                Err(e) => e,
            };
            match err {
                Error::Io(e) => assert_eq!(
                    e.kind(),
                    io::ErrorKind::InvalidInput,
                    "expected InvalidInput for {invalid}, got {e:?}"
                ),
                other => panic!("expected Error::Io(InvalidInput) for {invalid}, got {other:?}"),
            }
        },
    );
}

/// Commit `3693b9f` (`fix(core): read available RAM and refuse directories on
/// Windows and macOS`): opening or validating any directory path must always
/// return `Error::Path` with `ErrorKind::IsADirectory`, never
/// `PermissionDenied` on Windows.
#[test]
fn prop_open_and_validate_refuse_arbitrary_directories() {
    const SAFE_CHARS: &[char] = &[
        'a', 'b', 'z', 'A', 'Z', '0', '9', ' ', '_', '-', '.', 'é', 'ü', 'ñ', 'α', 'β', 'π', '中',
        '日', '한',
    ];
    let base = common::scratch("bugfix_prop_dirs");

    run_property(
        "prop_open_and_validate_refuse_arbitrary_directories",
        0x3693_b9f0_0000_0002,
        32,
        |rng, trial| {
            let len = rng.gen_range_usize(1, 20);
            let mut mid = String::with_capacity(len * 3);
            for _ in 0..len {
                mid.push(*rng.choose(SAFE_CHARS));
            }
            // Prefix and suffix guarantee valid Windows directory names (no
            // reserved device names, no trailing space or dot).
            let dir = base.join(format!("d{trial}_{mid}_end"));
            fs::create_dir_all(&dir).expect("create random test directory");

            for (label, err) in [
                (
                    "File::open",
                    File::open(&dir).err().expect("File::open must refuse dir"),
                ),
                (
                    "validate",
                    validate(&dir).expect_err("validate must refuse dir"),
                ),
            ] {
                match &err {
                    Error::Path { source, .. } => {
                        assert_ne!(
                            source.kind(),
                            io::ErrorKind::PermissionDenied,
                            "{label} returned PermissionDenied for {}",
                            dir.display()
                        );
                        assert_eq!(
                            source.kind(),
                            io::ErrorKind::IsADirectory,
                            "{label} returned {:?} for {}",
                            source.kind(),
                            dir.display()
                        );
                    }
                    other => panic!("{label} expected Error::Path for dir, got {other:?}"),
                }
                assert_eq!(python_class(&err), "PathIsDirectoryError");
            }

            let _ = fs::remove_dir(&dir);
        },
    );

    remove_dir_quiet(&base);
}

/// Commit `bc78304` (squashed 0.1.0 release-audit & ledger bug fixes):
/// `((SEG: EndText))` terminating `ntext = -1` extended textual headers must be
/// recognized regardless of letter case, internal whitespace, or ASCII/EBCDIC
/// encoding.
#[test]
fn prop_end_text_stanza_detected_regardless_of_case_spacing_and_encoding() {
    run_property(
        "prop_end_text_stanza_detected_regardless_of_case_spacing_and_encoding",
        0xbc78_3040_0000_0001,
        128,
        |rng, _trial| {
            let n_ext = rng.gen_range_usize(1, 6);
            let n_traces = rng.gen_range_usize(1, 9);
            let ns = rng.gen_range_usize(4, 17);
            let endian = if rng.next_bool() {
                Endian::Big
            } else {
                Endian::Little
            };
            let primary_enc = if rng.next_bool() {
                TextEncoding::Ascii
            } else {
                TextEncoding::Ebcdic
            };

            let mut bytes = Vec::new();
            bytes.extend_from_slice(&default_text(
                if endian == Endian::Big {
                    Revision::Rev1
                } else {
                    Revision::Rev21
                },
                primary_enc,
            ));

            let mut bin = [0u8; 400];
            put_u16(&mut bin, 16, 4000, endian);
            put_u16(&mut bin, 20, ns as u16, endian);
            put_u16(&mut bin, 24, SampleFormat::IeeeFloat32.code(), endian);
            if endian == Endian::Big {
                bin[300] = 1;
                bin[301] = 0;
            } else {
                bin[300] = 2;
                bin[301] = 1;
                put_rev2_sig(&mut bin, endian);
            }
            put_u16(&mut bin, 302, 1, endian);
            put_i16(&mut bin, 304, -1, endian);
            bytes.extend_from_slice(&bin);

            let distractors = [
                "C 1 ((SEG: Data))",
                "C 2 SEG EndText without colon",
                "C 3 END TEXTUAL HEADER",
                "C 4 ((SEG: Stanza))",
            ];
            for idx in 0..n_ext {
                let enc = if rng.next_bool() {
                    TextEncoding::Ascii
                } else {
                    TextEncoding::Ebcdic
                };
                if idx + 1 < n_ext {
                    let line = *rng.choose(&distractors);
                    let block = text_block(&[line], enc).expect("valid distractor block");
                    bytes.extend_from_slice(&block);
                } else {
                    let mut stanza = String::new();
                    if rng.next_bool() {
                        stanza.push_str("C40 ");
                    }
                    let push_spaces = |s: &mut String, rng: &mut SplitMix64, max: usize| {
                        let k = rng.gen_range_usize(0, max);
                        for _ in 0..k {
                            s.push(' ');
                        }
                    };
                    let push_word = |s: &mut String, rng: &mut SplitMix64, word: &str| {
                        for ch in word.chars() {
                            if rng.next_bool() {
                                s.push(ch.to_ascii_uppercase());
                            } else {
                                s.push(ch.to_ascii_lowercase());
                            }
                        }
                    };
                    push_spaces(&mut stanza, rng, 5);
                    stanza.push_str("((");
                    push_spaces(&mut stanza, rng, 4);
                    push_word(&mut stanza, rng, "seg");
                    push_spaces(&mut stanza, rng, 4);
                    stanza.push(':');
                    push_spaces(&mut stanza, rng, 4);
                    push_word(&mut stanza, rng, "end");
                    push_spaces(&mut stanza, rng, 4);
                    push_word(&mut stanza, rng, "text");
                    push_spaces(&mut stanza, rng, 4);
                    stanza.push_str("))");

                    let card_pos = rng.gen_range_usize(0, 40);
                    let mut cards = [""; 40];
                    cards[card_pos] = &stanza;
                    let block = text_block(&cards, enc).expect("valid EndText block");
                    bytes.extend_from_slice(&block);
                }
            }

            for t in 0..n_traces {
                let mut h = [0u8; 240];
                put_i32(&mut h, 0, t as i32 + 1, endian);
                put_u16(&mut h, 114, ns as u16, endian);
                put_u16(&mut h, 116, 4000, endian);
                put_i32(&mut h, 188, 1, endian);
                put_i32(&mut h, 192, t as i32 + 1, endian);
                bytes.extend_from_slice(&h);
                for s in 0..ns {
                    let mut val = (t as f32 + s as f32 * 0.25).to_be_bytes();
                    order_bytes(&mut val, endian);
                    bytes.extend_from_slice(&val);
                }
            }

            let len = bytes.len() as u64;
            let file = File::from_reader(MemReader(bytes), len, &OpenOptions::default())
                .expect("valid EndText file must open");
            let expected_start = 3600 + (n_ext as u64) * 3200;
            assert_eq!(file.layout().data_start, expected_start);
            assert_eq!(file.layout().n_traces, n_traces as u64);
            assert_eq!(file.layout().extended_textual_blocks, n_ext as u16);
        },
    );
}

/// Commit `bc78304` (squashed 0.1.0 release-audit & ledger bug fixes):
/// unbounded `ntext = -1` (missing EndText) or huge bogus rev 2 `first_trace`
/// offsets on large virtual files must fail with a typed error quickly and
/// without allocating buffers proportional to file size.
#[test]
fn prop_unbounded_ntext_and_rev2_first_trace_rejected_without_oom() {
    const MIB: u64 = 1024 * 1024;

    run_property(
        "prop_unbounded_ntext_and_rev2_first_trace_rejected_without_oom",
        0xbc78_3040_0000_0002,
        64,
        |rng, trial| {
            let mut head = vec![0u8; 3600];
            head[..3200].fill(b' ');
            put_u16(&mut head, 3216, 4000, Endian::Big);
            put_u16(&mut head, 3220, 65535, Endian::Big);
            put_u16(
                &mut head,
                3224,
                SampleFormat::IeeeFloat32.code(),
                Endian::Big,
            );
            head[3500] = 2;
            head[3501] = 1;
            put_u32(&mut head, 3296, 0x0102_0304, Endian::Big);
            put_u16(&mut head, 3502, 1, Endian::Big);

            let (file_len, fill, expect_fast_calls) = if trial < 8 {
                // Unbounded ntext = -1 with no EndText on 10..16 MiB virtual file.
                // 0x09 ('\t') is whitespace in both ASCII and EBCDIC CP037 so
                // streaming scan stays fast in debug builds while exercising
                // every block up to EOF.
                put_i16(&mut head, 3504, -1, Endian::Big);
                let len = rng.gen_range_u64(10 * MIB, 16 * MIB) | 1;
                (len, 0x09u8, false)
            } else if trial < 36 {
                // Huge rev 2 first_trace aligned to 3600 + k*3200 in 10..512 MiB
                // with a non-whole-trace tail (< 240 bytes). Must NOT treat the
                // gap as extended textual headers.
                put_i16(&mut head, 3504, 0, Endian::Big);
                let raw_target = rng.gen_range_u64(10 * MIB, 512 * MIB);
                let blocks = (raw_target - 3600) / 3200;
                let first_trace = 3600 + blocks * 3200;
                put_u64(&mut head, 3520, first_trace, Endian::Big);
                let tail = rng.gen_range_u64(1, 239) | 1;
                (first_trace + tail, 0u8, true)
            } else {
                // Huge bogus rev 2 first_trace (> file_len or unaligned) on a
                // 10..512 MiB virtual file with a huge ext_ns so stride > file_len.
                put_i16(&mut head, 3504, 0, Endian::Big);
                put_u32(&mut head, 3268, 200_000_000, Endian::Big);
                let len = rng.gen_range_u64(11 * MIB, 512 * MIB) | 1;
                let bogus = if rng.next_bool() {
                    len + rng.gen_range_u64(1, u64::MAX / 4)
                } else {
                    let blocks = (rng.gen_range_u64(10 * MIB, len) - 3600) / 3200;
                    3600 + blocks * 3200 + rng.gen_range_u64(1, 3200)
                };
                put_u64(&mut head, 3520, bogus, Endian::Big);
                (len, 0u8, true)
            };

            let reader = Arc::new(VirtualReader {
                head,
                len: file_len,
                fill,
                max_buf: AtomicUsize::new(0),
                calls: AtomicUsize::new(0),
            });

            let err = File::from_reader(reader.clone(), file_len, &OpenOptions::default())
                .err()
                .expect("malformed huge virtual file must be rejected");
            assert!(
                matches!(
                    err,
                    Error::Truncated { .. } | Error::SampleCountMismatch { .. }
                ),
                "unexpected error variant: {err:?}"
            );
            let max_buf = reader.max_buf.load(Ordering::Relaxed);
            assert!(
                max_buf <= 4096,
                "allocated {max_buf}-byte read buffer for {file_len}-byte virtual file"
            );
            if expect_fast_calls {
                let calls = reader.calls.load(Ordering::Relaxed);
                assert!(
                    calls <= 16,
                    "bogus rev 2 first_trace caused {calls} reads on {file_len}-byte virtual file"
                );
            }
        },
    );
}

/// Commit `bc78304` (squashed 0.1.0 release-audit & ledger bug fixes):
/// `write::create` must refuse `sample_interval_us == 0` with `Error::Spec`
/// without leaving any file on disk, while positive intervals succeed and pass
/// `write::validate`.
#[test]
fn prop_create_refuses_zero_sample_interval_and_leaves_no_file() {
    const FORMATS: &[SampleFormat] = &[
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
    const ENDIANS: &[Endian] = &[Endian::Big, Endian::Little, Endian::Pair];
    let dir = common::scratch("bugfix_prop_zero_dt");

    run_property(
        "prop_create_refuses_zero_sample_interval_and_leaves_no_file",
        0xbc78_3040_0000_0003,
        32,
        |rng, trial| {
            let n_traces = rng.gen_range_u64(1, 9);
            let n_samples = rng.gen_range_usize(1, 17) as u32;
            let format = *rng.choose(FORMATS);
            let endian = *rng.choose(ENDIANS);
            let gain = (format == SampleFormat::FixedGain).then(|| {
                if rng.next_bool() {
                    GainConvention::Rev0
                } else {
                    GainConvention::Rev2
                }
            });

            // Small non-negative integers convert losslessly into all 14 formats.
            let total = (n_traces as usize) * (n_samples as usize);
            let samples: Vec<i16> = (0..total)
                .map(|_| rng.gen_range_i32(0, 100) as i16)
                .collect();
            let opts = WriteOptions {
                sample_format: Some(format),
                endian: Some(endian),
                revision: None,
                gain,
                sync: false,
            };

            let bad_path = dir.join(format!("zero_{trial}.sgy"));
            let mut bad_spec = NewFile::new(n_traces, n_samples, 0);
            bad_spec.samples = Some(SampleData::I16(&samples));
            let err = create(&bad_path, &bad_spec, &opts)
                .expect_err("sample_interval_us=0 must be refused");
            assert!(
                matches!(err, Error::Spec(_)),
                "expected Error::Spec, got {err:?}"
            );
            assert!(
                !bad_path.exists(),
                "refused create left file behind at {}",
                bad_path.display()
            );

            let interval = rng.gen_range_u64(1, 100_001) as u32;
            let good_path = dir.join(format!("ok_{trial}.sgy"));
            let mut good_spec = NewFile::new(n_traces, n_samples, interval);
            good_spec.samples = Some(SampleData::I16(&samples));
            let written = create(&good_path, &good_spec, &opts)
                .unwrap_or_else(|e| panic!("positive interval {interval} failed: {e}"));
            assert!(written > 3600);
            let layout = validate(&good_path).expect("created file must pass validate");
            assert_eq!(layout.n_traces, n_traces);
            assert_eq!(layout.n_samples, n_samples);
            assert_eq!(layout.sample_interval_us, interval);
            assert_eq!(layout.sample_format, format);
            assert_eq!(layout.source_endian, endian);

            let _ = fs::remove_file(&good_path);
        },
    );

    remove_dir_quiet(&dir);
}

/// Commit `bc78304` (squashed 0.1.0 release-audit & ledger bug fixes):
/// arbitrary non-SEG-Y byte streams (short files, ASCII text, SU-shaped files,
/// misaligned headers, random noise) must return a typed structural error and
/// never panic.
#[test]
fn prop_non_segy_random_and_truncated_bytes_refused_with_typed_error() {
    run_property(
        "prop_non_segy_random_and_truncated_bytes_refused_with_typed_error",
        0xbc78_3040_0000_0004,
        128,
        |rng, trial| {
            let bytes = match trial % 4 {
                0 => {
                    // Truncated random noise (< 3600 bytes).
                    let len = rng.gen_range_usize(1, 3600);
                    let mut b = vec![0u8; len];
                    rng.fill_bytes(&mut b);
                    b
                }
                1 => {
                    // Printable ASCII text (1..5000 bytes).
                    let len = rng.gen_range_usize(1, 5000);
                    let mut b = Vec::with_capacity(len);
                    for _ in 0..len {
                        b.push(rng.gen_range_usize(0x20, 0x7f) as u8);
                    }
                    b
                }
                2 => {
                    // Either Seismic-Unix-shaped bytes or a valid header with
                    // misaligned payload bytes (3600..5000 bytes).
                    if rng.next_bool() {
                        let ns = rng.gen_range_usize(10, 60) as u16;
                        let stride = 240 + 4 * usize::from(ns);
                        let n_traces = rng.gen_range_usize(1, 6);
                        let mut b = vec![0u8; stride * n_traces];
                        let endian = if rng.next_bool() {
                            Endian::Little
                        } else {
                            Endian::Big
                        };
                        put_u16(&mut b, 114, ns, endian);
                        b
                    } else {
                        let ns = rng.gen_range_usize(4, 32) as u16;
                        let stride = 240 + 4 * usize::from(ns);
                        let extra = rng.gen_range_usize(1, stride - 1);
                        let len = (3600 + extra).min(4999);
                        let mut b = vec![0u8; len];
                        b[..3200].fill(b' ');
                        put_u16(&mut b, 3216, 4000, Endian::Big);
                        put_u16(&mut b, 3220, ns, Endian::Big);
                        put_u16(&mut b, 3224, SampleFormat::IeeeFloat32.code(), Endian::Big);
                        b[3500] = 1;
                        put_u16(&mut b, 3502, 1, Endian::Big);
                        b
                    }
                }
                _ => {
                    // Random noise of length 3600..5000; avoid accidental valid
                    // format-code / zero-sample coincidence so the payload stays
                    // genuinely non-SEG-Y.
                    let len = rng.gen_range_usize(3600, 5000);
                    let mut b = vec![0u8; len];
                    rng.fill_bytes(&mut b);
                    b[3224] |= 0x20;
                    b[3225] |= 0x20;
                    b
                }
            };

            let len = bytes.len() as u64;
            let err = File::from_reader(MemReader(bytes), len, &OpenOptions::default())
                .err()
                .expect("non-SEG-Y bytes must be refused");
            assert!(
                matches!(
                    err,
                    Error::Truncated { .. }
                        | Error::NotSegy(_)
                        | Error::UnknownFormat(_)
                        | Error::SampleCountMismatch { .. }
                ),
                "unexpected error variant: {err:?}"
            );
        },
    );
}

/// Commit `bc78304` (squashed 0.1.0 release-audit & ledger bug fixes):
/// decoding any IBM 32-bit float word must never produce NaN, high-exponent
/// overflow words must decode to `±inf` preserving sign, and normalized finite
/// IBM words must round-trip bit-for-bit through `f32_to_ibm` and `create`.
#[test]
fn prop_ibm_overflow_is_inf_never_nan_and_normalized_roundtrips() {
    const ENDIANS: &[Endian] = &[Endian::Big, Endian::Little, Endian::Pair];
    let dir = common::scratch("bugfix_prop_ibm");

    run_property(
        "prop_ibm_overflow_is_inf_never_nan_and_normalized_roundtrips",
        0xbc78_3040_0000_0005,
        256,
        |rng, trial| {
            let endian = *rng.choose(ENDIANS);

            // 1. Arbitrary 32-bit IBM words: never NaN.
            let mut arbitrary_bytes = Vec::with_capacity(16 * 4);
            for _ in 0..16 {
                let mut w = rng.next_u32().to_be_bytes();
                order_bytes(&mut w, endian);
                arbitrary_bytes.extend_from_slice(&w);
            }
            let mut decoded = [0.0f32; 16];
            decode_into(
                &arbitrary_bytes,
                SampleFormat::IbmFloat32,
                endian,
                None,
                SamplesMut::F32(&mut decoded),
            );
            for &v in &decoded {
                assert!(!v.is_nan(), "arbitrary IBM word decoded to NaN");
            }

            // 2. High-exponent overflow words (biased exp >= 97 with normalized
            // fraction always exceed IEEE binary32 max; exp == 96 stays finite).
            let mut ovf_words = [0u32; 8];
            let mut ovf_bytes = Vec::with_capacity(8 * 4);
            for slot in &mut ovf_words {
                let sign = if rng.next_bool() { 0x8000_0000 } else { 0 };
                let exp = rng.gen_range_u64(97, 128) as u32;
                let frac = rng.gen_range_u64(0x0010_0000, 0x0100_0000) as u32;
                let word = sign | (exp << 24) | frac;
                *slot = word;
                let mut b = word.to_be_bytes();
                order_bytes(&mut b, endian);
                ovf_bytes.extend_from_slice(&b);
            }
            let mut ovf_out = [0.0f32; 8];
            decode_into(
                &ovf_bytes,
                SampleFormat::IbmFloat32,
                endian,
                None,
                SamplesMut::F32(&mut ovf_out),
            );
            for (&word, &val) in ovf_words.iter().zip(&ovf_out) {
                assert!(!val.is_nan(), "overflow IBM word {word:#010x} gave NaN");
                assert!(
                    val.is_infinite(),
                    "overflow IBM word {word:#010x} decoded to {val} instead of inf"
                );
                let expect_neg = (word & 0x8000_0000) != 0;
                assert_eq!(
                    val.is_sign_negative(),
                    expect_neg,
                    "sign mismatch for overflow IBM word {word:#010x}"
                );
                assert_eq!(ibm_to_f32(word).to_bits(), val.to_bits());
            }

            // Boundary check at biased exp == 96: normalized words stay finite.
            let sign96 = if rng.next_bool() { 0x8000_0000 } else { 0 };
            let frac96 = rng.gen_range_u64(0x0010_0000, 0x0100_0000) as u32;
            let word96 = sign96 | (96u32 << 24) | frac96;
            let val96 = ibm_to_f32(word96);
            assert!(
                val96.is_normal(),
                "exp=96 normalized IBM {word96:#010x} should be finite normal, got {val96}"
            );

            // 3. Normalized finite IBM words (exp 34..=96): bit-for-bit round-trip.
            let mut norm_words = [0u32; 16];
            let mut norm_bytes = Vec::with_capacity(16 * 4);
            for slot in &mut norm_words {
                let sign = if rng.next_bool() { 0x8000_0000 } else { 0 };
                let exp = rng.gen_range_u64(34, 97) as u32;
                let frac = rng.gen_range_u64(0x0010_0000, 0x0100_0000) as u32;
                let word = sign | (exp << 24) | frac;
                *slot = word;
                let mut b = word.to_be_bytes();
                order_bytes(&mut b, endian);
                norm_bytes.extend_from_slice(&b);
            }
            let mut norm_f32 = [0.0f32; 16];
            decode_into(
                &norm_bytes,
                SampleFormat::IbmFloat32,
                endian,
                None,
                SamplesMut::F32(&mut norm_f32),
            );
            for (&word, &val) in norm_words.iter().zip(&norm_f32) {
                assert!(val.is_normal(), "{word:#010x} -> {val} not normal");
                assert_eq!(
                    f32_to_ibm(val),
                    Some(word),
                    "IBM round-trip mismatch for {word:#010x} -> {val}"
                );
            }

            // Full disk round-trip through write::create every 8th trial (32 files).
            if trial % 8 == 0 {
                let path = dir.join("ibm_rt.sgy");
                let mut spec = NewFile::new(1, norm_f32.len() as u32, 4000);
                spec.samples = Some(SampleData::F32(&norm_f32));
                let opts = WriteOptions {
                    sample_format: Some(SampleFormat::IbmFloat32),
                    endian: Some(endian),
                    revision: None,
                    gain: None,
                    sync: false,
                };
                create(&path, &spec, &opts).expect("create IBM file");
                let opened = File::open(&path).expect("reopen IBM file");
                assert_eq!(opened.format(), SampleFormat::IbmFloat32);
                assert_eq!(opened.endian(), endian);
                let raw_back = opened.sample_bytes(0).expect("read IBM sample bytes");
                assert_eq!(
                    raw_back, norm_bytes,
                    "on-disk IBM bytes differed after create round-trip ({endian:?})"
                );
                drop(opened);
                let _ = fs::remove_file(&path);
            }
        },
    );

    remove_dir_quiet(&dir);
}

/// Commit `bc78304` (squashed 0.1.0 release-audit & ledger bug fixes):
/// Format 4 (fixed-point with gain) must refuse to open without a
/// `GainConvention`, and with the matching `Rev0` or `Rev2` convention must
/// decode exact values and round-trip cleanly through `write::create`.
#[test]
fn prop_format4_requires_gain_and_roundtrips_both_conventions() {
    const ENDIANS: &[Endian] = &[Endian::Big, Endian::Little, Endian::Pair];
    let dir = common::scratch("bugfix_prop_fmt4");

    run_property(
        "prop_format4_requires_gain_and_roundtrips_both_conventions",
        0xbc78_3040_0000_0006,
        64,
        |rng, _trial| {
            let gain = if rng.next_bool() {
                GainConvention::Rev0
            } else {
                GainConvention::Rev2
            };
            let endian = *rng.choose(ENDIANS);
            let n_traces = rng.gen_range_u64(1, 5);
            let n_samples = rng.gen_range_usize(1, 13) as u32;
            let total = (n_traces as usize) * (n_samples as usize);

            // Values of the exact form `±mag * 2^(±g)` with 15-bit magnitude
            // round-trip losslessly under their matching gain convention.
            let mut expected = Vec::with_capacity(total);
            for _ in 0..total {
                let mag = rng.gen_range_u64(0, 32768) as u16;
                let g = rng.gen_range_u64(0, 41) as i32;
                let exp = match gain {
                    GainConvention::Rev0 => g,
                    GainConvention::Rev2 => -g,
                };
                let sign = if mag > 0 && rng.next_bool() {
                    -1.0
                } else {
                    1.0
                };
                expected.push(sign * f64::from(mag) * 2.0_f64.powi(exp));
            }

            let path1 = dir.join("fmt4_a.sgy");
            let path2 = dir.join("fmt4_b.sgy");

            let mut spec = NewFile::new(n_traces, n_samples, 4000);
            spec.samples = Some(SampleData::F64(&expected));

            // Creating format 4 from samples without gain is refused.
            let no_gain_opts = WriteOptions {
                sample_format: Some(SampleFormat::FixedGain),
                endian: Some(endian),
                revision: None,
                gain: None,
                sync: false,
            };
            assert!(matches!(
                create(&path1, &spec, &no_gain_opts),
                Err(Error::Format4NeedsGain)
            ));

            let opts = WriteOptions {
                sample_format: Some(SampleFormat::FixedGain),
                endian: Some(endian),
                revision: None,
                gain: Some(gain),
                sync: false,
            };
            create(&path1, &spec, &opts).expect("create format 4 file");

            // Opening without a gain convention must return Format4NeedsGain.
            assert!(matches!(File::open(&path1), Err(Error::Format4NeedsGain)));

            let open_opts = OpenOptions {
                gain: Some(gain),
                ..OpenOptions::default()
            };
            let f1 = File::open_with(&path1, &open_opts).expect("open format 4 with gain");
            assert_eq!(f1.format(), SampleFormat::FixedGain);
            assert_eq!(f1.endian(), endian);
            let dec1 = f1.decode(0, n_traces as usize).expect("decode format 4");
            let vals1 = dec1.as_f64().expect("format 4 decodes as f64");
            assert_eq!(vals1, expected.as_slice());

            // Round-trip through create from the opened file.
            let mut rt_spec = NewFile::from_file(&f1).expect("NewFile::from_file");
            rt_spec.samples = Some(SampleData::F64(vals1));
            create(&path2, &rt_spec, &opts).expect("round-trip format 4");
            drop(f1);

            assert!(matches!(File::open(&path2), Err(Error::Format4NeedsGain)));
            let f2 = File::open_with(&path2, &open_opts).expect("reopen round-tripped format 4");
            let dec2 = f2.decode(0, n_traces as usize).expect("decode round-trip");
            assert_eq!(dec2.as_f64().unwrap(), expected.as_slice());
            drop(f2);

            let _ = fs::remove_file(&path1);
            let _ = fs::remove_file(&path2);
        },
    );

    remove_dir_quiet(&dir);
}

/// Commit `bc78304` (squashed 0.1.0 release-audit & ledger bug fixes):
/// `ops::crop` and `ops::clip` on random subsets of crossline-major 3D grids
/// must keep trace headers in strictly increasing file order and preserve exact
/// (or exactly clamped) sample values.
#[test]
fn prop_crossline_major_subset_and_clip_preserve_file_order() {
    let dir = common::scratch("bugfix_prop_xl_major");

    run_property(
        "prop_crossline_major_subset_and_clip_preserve_file_order",
        0xbc78_3040_0000_0007,
        32,
        |rng, _trial| {
            let n_xl = rng.gen_range_usize(2, 6);
            let n_il = rng.gen_range_usize(2, 6);
            let ns = rng.gen_range_usize(4, 17);
            let il0 = rng.gen_range_i32(10, 200);
            let il_step = rng.gen_range_i32(1, 5);
            let xl0 = rng.gen_range_i32(10, 200);
            let xl_step = rng.gen_range_i32(1, 5);

            let inlines: Vec<i32> = (0..n_il).map(|i| il0 + (i as i32) * il_step).collect();
            let crosslines: Vec<i32> = (0..n_xl).map(|x| xl0 + (x as i32) * xl_step).collect();

            // Crossline-major: crossline is slow (outer), inline is fast (inner).
            let mut synth: Vec<common::Synth> = Vec::with_capacity(n_xl * n_il);
            for &xl in &crosslines {
                for &il in &inlines {
                    synth.push(common::grid_trace(il, xl, 0, ns));
                }
            }

            let src_path = dir.join("src.sgy");
            let crop_path = dir.join("crop.sgy");
            let clip_path = dir.join("clip.sgy");
            common::write_synth(&src_path, ns, &synth);

            let file = File::open(&src_path).expect("open crossline-major grid");
            assert_eq!(file.geometry().kind, GeometryKind::CrosslineMajor);

            // Pick random non-empty subsets of inlines and crosslines, resolve
            // through TraceIndex, and sort into strictly increasing file order.
            let mut kept_il: Vec<i32> = inlines
                .iter()
                .copied()
                .filter(|_| rng.next_bool())
                .collect();
            if kept_il.is_empty() {
                kept_il.push(*rng.choose(&inlines));
            }
            let mut kept_xl: Vec<i32> = crosslines
                .iter()
                .copied()
                .filter(|_| rng.next_bool())
                .collect();
            if kept_xl.is_empty() {
                kept_xl.push(*rng.choose(&crosslines));
            }
            let index = file.trace_index();
            let mut subset: Vec<u64> = Vec::new();
            for &il in &kept_il {
                for &xl in &kept_xl {
                    let hits = index.get(il, xl).expect("pair exists in grid");
                    for &t in hits {
                        subset.push(u64::from(t));
                    }
                }
            }
            subset.sort_unstable();
            subset.dedup();
            assert!(!subset.is_empty());

            let s0 = rng.gen_range_usize(0, ns);
            let s1 = rng.gen_range_usize(s0 + 1, ns + 1);
            // Small budget forces multi-chunk streaming.
            let budget = Budget::bytes(rng.gen_range_u64(512, 4096));

            let mut crop_sink = FileSink::new(&crop_path, false);
            let n_cropped = ops::crop(
                &file,
                &subset,
                &Crop {
                    samples: Some(s0..s1),
                    rezero_time: false,
                },
                budget,
                &mut crop_sink,
            )
            .expect("ops::crop succeeded");
            assert_eq!(n_cropped, subset.len() as u64);

            let cropped = File::open(&crop_path).expect("open cropped file");
            assert_eq!(cropped.layout().n_traces, subset.len() as u64);
            assert_eq!(cropped.layout().n_samples, (s1 - s0) as u32);

            let seq_spec = HeaderSpec {
                fields: vec![HeaderField::new(1, HeaderDtype::I32, "trace_seq_line")],
            };
            let crop_cols = cropped.par_header_columns(&seq_spec).expect("scan seq");
            let crop_seq = crop_cols.i32("trace_seq_line").unwrap();
            for w in crop_seq.windows(2) {
                assert!(
                    w[0] < w[1],
                    "crop trace_seq_line not strictly increasing: {crop_seq:?}"
                );
            }
            let crop_samples = cropped
                .decode(0, subset.len())
                .expect("decode cropped")
                .as_f32()
                .unwrap()
                .to_vec();
            let kept_ns = s1 - s0;
            for (k, &orig_idx) in subset.iter().enumerate() {
                let oi = orig_idx as usize;
                assert_eq!(crop_seq[k], oi as i32 + 1);
                assert_eq!(cropped.inline()[k], synth[oi].inline);
                assert_eq!(cropped.crossline()[k], synth[oi].crossline);
                assert_eq!(
                    &crop_samples[k * kept_ns..(k + 1) * kept_ns],
                    &synth[oi].samples[s0..s1]
                );
            }
            drop(cropped);

            // Compute exact f32 clip bounds inside the observed sample span.
            let mut min_v = f32::INFINITY;
            let mut max_v = f32::NEG_INFINITY;
            for &orig_idx in &subset {
                for &v in &synth[orig_idx as usize].samples {
                    min_v = min_v.min(v);
                    max_v = max_v.max(v);
                }
            }
            let span = (max_v - min_v).max(1.0);
            let lo_f32 = (min_v + span * (rng.next_unit_f64() as f32 * 0.4)).floor();
            let hi_f32 = (lo_f32 + span * (0.2 + rng.next_unit_f64() as f32 * 0.5)).ceil();

            let mut clip_sink = FileSink::new(&clip_path, false);
            ops::clip(
                &file,
                &subset,
                f64::from(lo_f32),
                f64::from(hi_f32),
                budget,
                &mut clip_sink,
            )
            .expect("ops::clip succeeded");

            let clipped = File::open(&clip_path).expect("open clipped file");
            assert_eq!(clipped.layout().n_traces, subset.len() as u64);
            let clip_cols = clipped.par_header_columns(&seq_spec).expect("scan seq");
            let clip_seq = clip_cols.i32("trace_seq_line").unwrap();
            for w in clip_seq.windows(2) {
                assert!(
                    w[0] < w[1],
                    "clip trace_seq_line not strictly increasing: {clip_seq:?}"
                );
            }
            let clip_samples = clipped
                .decode(0, subset.len())
                .expect("decode clipped")
                .as_f32()
                .unwrap()
                .to_vec();
            for (k, &orig_idx) in subset.iter().enumerate() {
                let oi = orig_idx as usize;
                assert_eq!(clip_seq[k], oi as i32 + 1);
                assert_eq!(clipped.inline()[k], synth[oi].inline);
                assert_eq!(clipped.crossline()[k], synth[oi].crossline);
                let expected: Vec<f32> = synth[oi]
                    .samples
                    .iter()
                    .map(|&v| v.clamp(lo_f32, hi_f32))
                    .collect();
                assert_eq!(&clip_samples[k * ns..(k + 1) * ns], expected.as_slice());
            }
            drop(clipped);
            drop(file);

            let _ = fs::remove_file(&src_path);
            let _ = fs::remove_file(&crop_path);
            let _ = fs::remove_file(&clip_path);
        },
    );

    remove_dir_quiet(&dir);
}

/// Commit `bc78304` (squashed 0.1.0 release-audit & ledger bug fixes):
/// in-place edits via `Editor` that would alter sample format, sample count,
/// extended textual framing, byte order, or per-trace sample count must fail
/// with `Error::FormatChange` and leave the file byte-for-byte untouched.
#[test]
fn prop_inplace_format_change_refused_leaving_file_untouched() {
    const FORMATS: &[SampleFormat] = &[
        SampleFormat::IbmFloat32,
        SampleFormat::Int32,
        SampleFormat::Int16,
        SampleFormat::IeeeFloat32,
        SampleFormat::IeeeFloat64,
        SampleFormat::Int8,
        SampleFormat::Uint16,
    ];
    const ENDIANS: &[Endian] = &[Endian::Big, Endian::Little, Endian::Pair];
    let dir = common::scratch("bugfix_prop_format_change");

    run_property(
        "prop_inplace_format_change_refused_leaving_file_untouched",
        0xbc78_3040_0000_0008,
        32,
        |rng, _trial| {
            let format = *rng.choose(FORMATS);
            let endian = *rng.choose(ENDIANS);
            let n_traces = rng.gen_range_u64(1, 7);
            let n_samples = rng.gen_range_usize(2, 17) as u32;
            let total = (n_traces as usize) * (n_samples as usize);
            let samples: Vec<i16> = (0..total)
                .map(|_| rng.gen_range_i32(0, 100) as i16)
                .collect();

            let path = dir.join("edit.sgy");
            let mut spec = NewFile::new(n_traces, n_samples, 4000);
            spec.samples = Some(SampleData::I16(&samples));
            let opts = WriteOptions {
                sample_format: Some(format),
                endian: Some(endian),
                revision: None,
                gain: None,
                sync: false,
            };
            create(&path, &spec, &opts).expect("create editable SEG-Y");

            let orig_bytes = fs::read(&path).expect("snapshot original file");
            let orig_bin = orig_bytes[3200..3600].to_vec();

            let mut editor = Editor::open(&path).expect("open Editor");

            // 1. Mutate format_code (bytes 24..26 in binary header).
            let mut alt_fmt = *rng.choose(FORMATS);
            if alt_fmt == format {
                alt_fmt = if format == SampleFormat::IeeeFloat32 {
                    SampleFormat::Int32
                } else {
                    SampleFormat::IeeeFloat32
                };
            }
            let mut bin_fmt = orig_bin.clone();
            put_u16(&mut bin_fmt, 24, alt_fmt.code(), endian);
            assert!(matches!(
                editor.write_binary_header(&bin_fmt),
                Err(Error::FormatChange)
            ));
            assert_eq!(fs::read(&path).unwrap(), orig_bytes);

            // 2. Mutate n_samples (bytes 20..22 in binary header).
            let mut alt_ns = rng.gen_range_usize(1, 33) as u16;
            if u32::from(alt_ns) == n_samples {
                alt_ns = (n_samples as u16) + 1;
            }
            let mut bin_ns = orig_bin.clone();
            put_u16(&mut bin_ns, 20, alt_ns, endian);
            assert!(matches!(
                editor.write_binary_header(&bin_ns),
                Err(Error::FormatChange)
            ));
            assert_eq!(fs::read(&path).unwrap(), orig_bytes);

            // 3. Mutate extended textual block count (bytes 304..306).
            let alt_ntext: i16 = if rng.next_bool() {
                -1
            } else {
                rng.gen_range_i32(1, 6) as i16
            };
            let mut bin_ext = orig_bin.clone();
            put_i16(&mut bin_ext, 304, alt_ntext, endian);
            assert!(matches!(
                editor.write_binary_header(&bin_ext),
                Err(Error::FormatChange)
            ));
            assert_eq!(fs::read(&path).unwrap(), orig_bytes);

            // 4. On rev 2 files, mutate endian signature (bytes 96..100).
            if orig_bin[300] >= 2 {
                let alt_endian = match endian {
                    Endian::Big => Endian::Little,
                    Endian::Little => Endian::Pair,
                    Endian::Pair => Endian::Big,
                };
                let mut bin_end = orig_bin.clone();
                put_rev2_sig(&mut bin_end, alt_endian);
                assert!(matches!(
                    editor.write_binary_header(&bin_end),
                    Err(Error::FormatChange)
                ));
                assert_eq!(fs::read(&path).unwrap(), orig_bytes);
            }

            // 5. Mutate per-trace sample count via write_header_column.
            let ns_field = HeaderField::new(115, HeaderDtype::U16, "ns");
            assert!(matches!(
                editor.write_header_column(&ns_field, HeaderValues::Fill(i64::from(alt_ns))),
                Err(Error::FormatChange)
            ));
            assert_eq!(fs::read(&path).unwrap(), orig_bytes);

            drop(editor);

            // 6. Editor::open_with rejects mismatched Expect.
            let bad_expect = Expect {
                sample_format: Some(alt_fmt),
                n_samples: None,
                extra_trace_header_blocks: None,
            };
            assert!(matches!(
                Editor::open_with(&path, &OpenOptions::default(), &bad_expect),
                Err(Error::FormatChange)
            ));
            assert_eq!(fs::read(&path).unwrap(), orig_bytes);

            let _ = fs::remove_file(&path);
        },
    );

    remove_dir_quiet(&dir);
}

/// Commit `bc78304` (squashed 0.1.0 release-audit & ledger bug fixes):
/// long multibyte UTF-8 error messages crossing the FFI `RawError` bridge or
/// formatted via `bridge::python_error` must truncate on valid UTF-8 character
/// boundaries, never panic, and never emit U+FFFD replacement characters.
#[test]
fn prop_bridge_long_utf8_messages_never_panic_on_char_boundary() {
    const ONE_BYTE: &[char] = &['a', 'z', '0', '9', ' ', ':', '/', '_'];
    const TWO_BYTE: &[char] = &['é', 'ü', 'ñ', 'π', 'Ж', 'ß'];
    const THREE_BYTE: &[char] = &['中', '日', '한', '€', '—', '∑'];
    const FOUR_BYTE: &[char] = &['🚀', '🌊', '🪨', '𐐷', '🎯'];

    struct FailingReader {
        err_kind: Option<io::ErrorKind>,
        msg: String,
    }

    impl ReadAt for FailingReader {
        fn read_at(&self, _offset: u64, _buf: &mut [u8]) -> Result<()> {
            Err(match self.err_kind {
                Some(kind) => Error::Io(io::Error::new(kind, self.msg.clone())),
                None => Error::Spec(self.msg.clone()),
            })
        }
    }

    run_property(
        "prop_bridge_long_utf8_messages_never_panic_on_char_boundary",
        0xbc78_3040_0000_0009,
        128,
        |rng, trial| {
            // Focus half the trials right around the 1024-byte RawError cap so
            // multibyte characters straddle the truncation boundary often.
            let target_bytes = if trial % 2 == 0 {
                rng.gen_range_usize(1000, 1060)
            } else {
                rng.gen_range_usize(1, 4096)
            };
            let mut msg = String::with_capacity(target_bytes + 4);
            while msg.len() < target_bytes {
                let ch = match rng.gen_range_usize(0, 4) {
                    0 => *rng.choose(ONE_BYTE),
                    1 => *rng.choose(TWO_BYTE),
                    2 => *rng.choose(THREE_BYTE),
                    _ => *rng.choose(FOUR_BYTE),
                };
                msg.push(ch);
            }

            let err_kind = match trial % 5 {
                0 => Some(io::ErrorKind::InvalidInput),
                1 => Some(io::ErrorKind::OutOfMemory),
                2 => Some(io::ErrorKind::UnexpectedEof),
                3 => Some(io::ErrorKind::Other),
                _ => None,
            };
            let orig_err = match err_kind {
                Some(kind) => Error::Io(io::Error::new(kind, msg.clone())),
                None => Error::Spec(msg.clone()),
            };

            let (orig_cls, orig_py_msg) = python_error(&orig_err);
            assert!(!orig_cls.is_empty());
            assert!(!orig_py_msg.contains('\u{fffd}'));
            assert!(orig_py_msg.contains(&msg));

            let raw = RawReader::export(
                Arc::new(FailingReader {
                    err_kind,
                    msg: msg.clone(),
                }),
                4096,
            );
            raw.check().expect("RawReader::check must pass");
            // SAFETY: `raw` was just exported by this module and passed `check`.
            let foreign = unsafe { ForeignReader::new(&raw) };
            drop(raw);

            let bridged_err = foreign
                .read_at(0, &mut [0u8; 4])
                .expect_err("FailingReader must return Err");
            let bridged_text = bridged_err.to_string();
            assert!(
                !bridged_text.contains('\u{fffd}'),
                "bridged error split a UTF-8 sequence: {bridged_text:?}"
            );

            let (bridged_cls, bridged_py_msg) = python_error(&bridged_err);
            assert!(!bridged_cls.is_empty());
            assert!(
                !bridged_py_msg.contains('\u{fffd}'),
                "python_error emitted replacement char: {bridged_py_msg:?}"
            );
            assert!(bridged_py_msg.len() <= 1040);
            if let Some(kind) = err_kind {
                let expected_cls = match kind {
                    io::ErrorKind::InvalidInput => "SegyrsValueError",
                    io::ErrorKind::OutOfMemory => "BudgetError",
                    _ => "SegyrsIOError",
                };
                assert_eq!(orig_cls, expected_cls);
                assert_eq!(bridged_cls, expected_cls);
            } else {
                assert_eq!(orig_cls, "SpecError");
            }
        },
    );
}

/// Commit `bc78304` (squashed 0.1.0 release-audit & ledger bug fixes):
/// `ops::crop` with `rezero_time = false` must shift `delay` (accounting for
/// `time_scalar`) by `start * dt_ms` accurately, and `rezero_time = true` must
/// zero `delay`.
#[test]
fn prop_delay_scalar_roundtrips_shifted_window_start() {
    const SCALARS: &[i16] = &[-1000, -100, -10, 0, 1, 10];

    run_property(
        "prop_delay_scalar_roundtrips_shifted_window_start",
        0xbc78_3040_0000_000a,
        64,
        |rng, _trial| {
            // 1000..=10000 us in steps of 500 us (covers both 500 and 1000 steps).
            let dt_us = (rng.gen_range_u64(2, 21) * 500) as u32;
            let time_scalar = *rng.choose(SCALARS);
            let endian = if rng.next_bool() {
                Endian::Big
            } else {
                Endian::Little
            };
            let ns = rng.gen_range_usize(12, 33);

            // Keep `initial_delay + start * dt` within the 16-bit representable
            // range for the chosen resolution.
            let (init_delay, max_start) = match time_scalar {
                -1000 => (
                    rng.gen_range_i32(-5000, 5001) as i16,
                    (20_000 / dt_us as usize).clamp(1, ns - 2),
                ),
                -100 | -10 => (rng.gen_range_i32(-5000, 5001) as i16, (ns - 2).min(12)),
                0 | 1 => (rng.gen_range_i32(-1500, 1501) as i16, (ns - 2).min(12)),
                10 => (rng.gen_range_i32(-150, 151) as i16, (ns - 2).min(12)),
                _ => unreachable!(),
            };
            let start = rng.gen_range_usize(0, max_start + 1);
            let end = rng.gen_range_usize(start + 1, ns + 1);

            let mut bytes = Vec::with_capacity(3600 + 240 + ns * 4);
            bytes.extend_from_slice(&default_text(
                if endian == Endian::Big {
                    Revision::Rev1
                } else {
                    Revision::Rev21
                },
                TextEncoding::Ascii,
            ));
            let mut bin = [0u8; 400];
            put_u16(&mut bin, 16, dt_us as u16, endian);
            put_u16(&mut bin, 20, ns as u16, endian);
            put_u16(&mut bin, 24, SampleFormat::IeeeFloat32.code(), endian);
            if endian == Endian::Big {
                bin[300] = 1;
            } else {
                bin[300] = 2;
                bin[301] = 1;
                put_rev2_sig(&mut bin, endian);
            }
            put_u16(&mut bin, 302, 1, endian);
            bytes.extend_from_slice(&bin);

            let mut head = [0u8; 240];
            put_i32(&mut head, 0, 1, endian);
            put_i16(&mut head, 108, init_delay, endian);
            put_u16(&mut head, 114, ns as u16, endian);
            put_u16(&mut head, 116, dt_us as u16, endian);
            put_i16(&mut head, 214, time_scalar, endian);
            bytes.extend_from_slice(&head);
            for s in 0..ns {
                let mut w = (s as f32).to_be_bytes();
                order_bytes(&mut w, endian);
                bytes.extend_from_slice(&w);
            }

            let len = bytes.len() as u64;
            let file = File::from_reader(MemReader(bytes), len, &OpenOptions::default())
                .expect("open synthetic delay file");

            // 1. rezero_time = false: delay shifts by start * dt.
            let mut sink = common::MemSink::default();
            ops::crop(
                &file,
                &[0],
                &Crop {
                    samples: Some(start..end),
                    rezero_time: false,
                },
                Budget::bytes(65_536),
                &mut sink,
            )
            .expect("crop with rezero_time=false");

            let out_head = &sink.headers[0];
            let new_delay = get_i16(out_head, 108, endian);
            let new_scalar = get_i16(out_head, 214, endian);

            // Exact rational comparison in microseconds.
            let (m0, d0) = delay_scale(time_scalar);
            let exp_num = i128::from(init_delay) * 1000 * m0
                + i128::from(start as i64 * i64::from(dt_us)) * d0;
            let exp_den = d0;

            let (m1, d1) = delay_scale(new_scalar);
            let got_num = i128::from(new_delay) * 1000 * m1;
            let got_den = d1;

            assert_eq!(
                got_num * exp_den,
                exp_num * got_den,
                "delay mismatch: init=({init_delay}, {time_scalar}), start={start}, dt_us={dt_us} -> \
                 got=({new_delay}, {new_scalar}) ({got_num}/{got_den} us != {exp_num}/{exp_den} us)"
            );

            // Floating-point check in milliseconds via apply_scalar.
            let init_ms = apply_scalar(i32::from(init_delay), time_scalar);
            let got_ms = apply_scalar(i32::from(new_delay), new_scalar);
            let exp_ms = init_ms + (start as f64) * (f64::from(dt_us) / 1000.0);
            assert!(
                (got_ms - exp_ms).abs() < 1e-9,
                "apply_scalar ms mismatch: got {got_ms}, expected {exp_ms}"
            );

            // 2. rezero_time = true: delay is zeroed.
            let mut rezero_sink = common::MemSink::default();
            ops::crop(
                &file,
                &[0],
                &Crop {
                    samples: Some(start..end),
                    rezero_time: true,
                },
                Budget::bytes(65_536),
                &mut rezero_sink,
            )
            .expect("crop with rezero_time=true");
            assert_eq!(get_i16(&rezero_sink.headers[0], 108, endian), 0);
        },
    );
}

/// Commit `8039153` (`feat: produce and consume seismic_volume and
/// prestack_volume`): `Budget::bytes(b).check(need, op)` must succeed iff
/// `need <= effective_budget` and fail with an `OutOfMemory` (`BudgetError`)
/// message naming both sizes when `need > effective_budget`.
#[test]
fn prop_budget_check_exact_boundary() {
    // Budget::bytes(0) clamps to 1 byte so chunking can always make progress.
    let zero_clamped = Budget::bytes(0);
    assert_eq!(zero_clamped.get(), 1);
    assert!(zero_clamped.check(1, "clamp_op").is_ok());
    assert!(zero_clamped.check(2, "clamp_op").is_err());

    run_property(
        "prop_budget_check_exact_boundary",
        0x8039_1530_0000_0001,
        256,
        |rng, trial| {
            let b: u64 = match trial % 5 {
                0 => 1,
                1 => rng.gen_range_u64(1, 1024),
                2 => 1u64 << rng.gen_range_usize(0, 64),
                3 => u64::MAX,
                _ => rng.next_u64().max(1),
            };
            let budget = Budget::bytes(b);
            assert_eq!(budget.get(), b);
            let b128 = u128::from(b);
            let op = format!("op_{trial}");

            // Exact boundary values: 0, b-1, b must pass; b+1 must fail.
            assert!(budget.check(0, &op).is_ok());
            assert!(budget.check(b128 - 1, &op).is_ok());
            assert!(budget.check(b128, &op).is_ok());

            let over = b128 + 1;
            let err = budget
                .check(over, &op)
                .expect_err("need = budget + 1 must fail");
            let msg = err.to_string();
            assert!(msg.contains(&op), "missing op name in {msg:?}");
            assert!(
                msg.contains(&over.to_string()),
                "missing need {over} in {msg:?}"
            );
            assert!(
                msg.contains(&b.to_string()),
                "missing budget {b} in {msg:?}"
            );
            assert_eq!(python_class(&err), "BudgetError");
            match err {
                Error::Io(e) => assert_eq!(e.kind(), io::ErrorKind::OutOfMemory),
                other => panic!("expected Error::Io(OutOfMemory), got {other:?}"),
            }

            // Randomized `need` spanning below, at, and above `b` (including > u64::MAX).
            let need: u128 = match trial % 4 {
                0 => u128::from(rng.next_u64()),
                1 => b128.saturating_sub(u128::from(rng.gen_range_u64(0, 64))),
                2 => b128 + u128::from(rng.gen_range_u64(1, 10_000)),
                _ => (u128::from(rng.next_u64()) << 64) | u128::from(rng.next_u64()),
            };
            let res = budget.check(need, &op);
            if need <= b128 {
                assert!(res.is_ok(), "need={need} <= budget={b} should succeed");
            } else {
                let err = res.expect_err("need > budget must fail");
                let msg = err.to_string();
                assert!(msg.contains(&op), "missing op name in {msg:?}");
                assert!(
                    msg.contains(&need.to_string()),
                    "missing need {need} in {msg:?}"
                );
                assert!(
                    msg.contains(&b.to_string()),
                    "missing budget {b} in {msg:?}"
                );
                assert_eq!(python_class(&err), "BudgetError");
            }
        },
    );
}
