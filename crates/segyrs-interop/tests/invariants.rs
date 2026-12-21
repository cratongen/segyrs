//! Adversarial and property-based invariant tests for `segyrs-interop`.
//!
//! Feature-gated so default (`--no-default-features`), single-feature
//! (`--features cloud` or `--features zarr`), and `--all-features` builds all
//! compile cleanly with zero warnings under `-D warnings`.

use std::io::ErrorKind;
use std::sync::Arc;

use segyrs::{Error, File, OpenOptions, ReadAt, SampleFormat};
use segyrs_interop::trace_ranges;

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

    fn next_u8(&mut self) -> u8 {
        self.next_u64() as u8
    }

    fn range_incl(&mut self, lo: usize, hi: usize) -> usize {
        debug_assert!(lo <= hi);
        lo + (self.next_u64() as usize % (hi - lo + 1))
    }

    #[cfg(feature = "cloud")]
    fn range_u64_incl(&mut self, lo: u64, hi: u64) -> u64 {
        debug_assert!(lo <= hi);
        let span = hi - lo;
        if span == u64::MAX {
            self.next_u64()
        } else {
            lo + (self.next_u64() % (span + 1))
        }
    }

    #[cfg(feature = "zarr")]
    fn next_bool(&mut self) -> bool {
        (self.next_u64() & 1) == 1
    }
}

#[cfg(any(feature = "cloud", feature = "zarr"))]
fn assert_invalid_input<T: std::fmt::Debug>(res: segyrs::Result<T>, ctx: &str) {
    match res {
        Err(Error::Io(e)) if e.kind() == ErrorKind::InvalidInput => {}
        other => panic!("expected Err(Error::Io(InvalidInput)) for {ctx}, got {other:?}"),
    }
}

#[derive(Clone)]
struct MemReader(Arc<Vec<u8>>);

impl ReadAt for MemReader {
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> segyrs::Result<()> {
        let start = usize::try_from(offset)
            .map_err(|_| Error::Io(std::io::Error::new(ErrorKind::InvalidInput, "offset")))?;
        let end = start
            .checked_add(buf.len())
            .ok_or_else(|| Error::Io(std::io::Error::new(ErrorKind::InvalidInput, "overflow")))?;
        let slice = self.0.get(start..end).ok_or_else(|| {
            Error::Io(std::io::Error::new(
                ErrorKind::UnexpectedEof,
                "read past end",
            ))
        })?;
        buf.copy_from_slice(slice);
        Ok(())
    }
}

struct TraceData {
    inline: i32,
    crossline: i32,
    raw_samples: Vec<u8>,
}

fn build_segy_be(format: SampleFormat, ns: usize, traces: &[TraceData]) -> Vec<u8> {
    let sample_bytes = ns * format.width();
    let mut out = vec![0u8; 3600 + traces.len() * (240 + sample_bytes)];
    out[..3200].fill(b' ');
    out[3216..3218].copy_from_slice(&4000u16.to_be_bytes());
    out[3220..3222].copy_from_slice(&(ns as u16).to_be_bytes());
    out[3224..3226].copy_from_slice(&format.code().to_be_bytes());
    out[3296..3300].copy_from_slice(&[1, 2, 3, 4]);
    out[3500] = 2;
    out[3501] = 0;
    out[3502..3504].copy_from_slice(&1u16.to_be_bytes());
    out[3504..3506].copy_from_slice(&0i16.to_be_bytes());

    for (idx, tr) in traces.iter().enumerate() {
        assert_eq!(tr.raw_samples.len(), sample_bytes);
        let base = 3600 + idx * (240 + sample_bytes);
        out[base + 28..base + 30].copy_from_slice(&1i16.to_be_bytes());
        out[base + 70..base + 72].copy_from_slice(&1i16.to_be_bytes());
        out[base + 114..base + 116].copy_from_slice(&(ns as u16).to_be_bytes());
        out[base + 116..base + 118].copy_from_slice(&4000u16.to_be_bytes());
        out[base + 188..base + 192].copy_from_slice(&tr.inline.to_be_bytes());
        out[base + 192..base + 196].copy_from_slice(&tr.crossline.to_be_bytes());
        out[base + 240..base + 240 + sample_bytes].copy_from_slice(&tr.raw_samples);
    }
    out
}

fn random_samples_be(rng: &mut SplitMix64, format: SampleFormat, ns: usize) -> Vec<u8> {
    let mut raw = Vec::with_capacity(ns * format.width());
    match format {
        SampleFormat::IeeeFloat32 => {
            for _ in 0..ns {
                let v = ((rng.next_u64() % 20_001) as f32 - 10_000.0) * 0.125;
                raw.extend_from_slice(&v.to_be_bytes());
            }
        }
        _ => {
            for _ in 0..(ns * format.width()) {
                raw.push(rng.next_u8());
            }
        }
    }
    raw
}

#[test]
fn prop_trace_ranges_exact_offset_length_and_monotonicity() {
    const SEED: u64 = 0x51a7_c0de_0000_0001;
    const FORMATS: [SampleFormat; 5] = [
        SampleFormat::IeeeFloat32,
        SampleFormat::Int16,
        SampleFormat::Int32,
        SampleFormat::Int8,
        SampleFormat::Uint8,
    ];
    let mut rng = SplitMix64::new(SEED);

    for trial in 0..32 {
        let format = FORMATS[trial % FORMATS.len()];
        let n_traces = rng.range_incl(1, 24);
        let ns = rng.range_incl(1, 32);
        let traces: Vec<TraceData> = (0..n_traces)
            .map(|t| TraceData {
                inline: 10 + (t / 4) as i32,
                crossline: 20 + (t % 4) as i32,
                raw_samples: random_samples_be(&mut rng, format, ns),
            })
            .collect();
        let raw = Arc::new(build_segy_be(format, ns, &traces));
        let reader = MemReader(Arc::clone(&raw));
        let file =
            File::from_reader(reader.clone(), raw.len() as u64, &OpenOptions::default()).unwrap();

        let data_start = file.layout().data_start;
        let stride = file.stride();
        assert_eq!(stride, 240 + (ns * format.width()) as u64);

        // Empty selection returns empty ranges.
        assert!(trace_ranges(&file, std::iter::empty()).is_empty());

        // Arbitrary (possibly unsorted / duplicate) picks.
        let pick_len = rng.range_incl(1, n_traces * 2);
        let picks: Vec<u64> = (0..pick_len)
            .map(|_| rng.range_incl(0, n_traces - 1) as u64)
            .collect();
        let ranges = trace_ranges(&file, picks.iter().copied());
        assert_eq!(ranges.len(), picks.len());
        for (&t, r) in picks.iter().zip(&ranges) {
            assert_eq!(r.end - r.start, stride, "trial={trial} trace={t}");
            assert_eq!(r.start, data_start + t * stride, "trial={trial} trace={t}");
            assert_eq!(
                r.end,
                data_start + (t + 1) * stride,
                "trial={trial} trace={t}"
            );
            let mut slice = vec![0u8; stride as usize];
            reader.read_at(r.start, &mut slice).unwrap();
            assert_eq!(&slice[..240], &file.header_bytes(t).unwrap()[..]);
            assert_eq!(&slice[240..], &file.sample_bytes(t).unwrap()[..]);
        }

        // Strictly sorted trace indices produce strictly monotonic, non-overlapping ranges.
        let mut sorted_picks = picks;
        sorted_picks.sort_unstable();
        sorted_picks.dedup();
        let sorted_ranges = trace_ranges(&file, sorted_picks.iter().copied());
        for (pair_t, pair_r) in sorted_picks.windows(2).zip(sorted_ranges.windows(2)) {
            assert!(
                pair_r[0].end <= pair_r[1].start,
                "non-monotonic ranges: trial={trial} pair={pair_r:?}"
            );
            if pair_t[1] == pair_t[0] + 1 {
                assert_eq!(
                    pair_r[0].end, pair_r[1].start,
                    "adjacent traces not contiguous: trial={trial}"
                );
            }
        }
    }
}

#[cfg(feature = "cloud")]
mod cloud_invariants {
    use std::fmt;
    use std::ops::Range;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    use std::sync::{mpsc, Arc};
    use std::time::Duration;

    use futures::stream::BoxStream;
    use object_store::memory::InMemory;
    use object_store::path::Path as StorePath;
    use object_store::{
        CopyOptions, GetOptions, GetRange, GetResult, ListResult, MultipartUpload, ObjectMeta,
        ObjectStore, ObjectStoreExt, PutMultipartOptions, PutOptions, PutPayload, PutResult,
    };
    use rayon::prelude::*;
    use segyrs::ReadAt;
    use segyrs_interop::cloud::{coalesce, ObjectReader, ReaderOptions};

    use super::{assert_invalid_input, SplitMix64};

    const MODE_OK: usize = 0;
    const MODE_ERROR: usize = 1;
    const MODE_PANIC: usize = 2;
    const MODE_ALTERNATING: usize = 3;

    #[derive(Debug)]
    struct FailingStore {
        inner: InMemory,
        mode: AtomicUsize,
        delay_ms: AtomicU64,
        calls: AtomicUsize,
    }

    impl FailingStore {
        fn new(bytes: &[u8]) -> Self {
            let inner = InMemory::new();
            let payload = PutPayload::from(bytes.to_vec());
            futures::executor::block_on(inner.put(&StorePath::from("obj.sgy"), payload)).unwrap();
            Self {
                inner,
                mode: AtomicUsize::new(MODE_OK),
                delay_ms: AtomicU64::new(0),
                calls: AtomicUsize::new(0),
            }
        }
    }

    impl fmt::Display for FailingStore {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "FailingStore({})", self.inner)
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for FailingStore {
        async fn put_opts(
            &self,
            location: &StorePath,
            payload: PutPayload,
            opts: PutOptions,
        ) -> object_store::Result<PutResult> {
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &StorePath,
            opts: PutMultipartOptions,
        ) -> object_store::Result<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &StorePath,
            options: GetOptions,
        ) -> object_store::Result<GetResult> {
            if let Some(GetRange::Bounded(_)) = &options.range {
                let n = self.calls.fetch_add(1, Ordering::Relaxed);
                let ms = self.delay_ms.load(Ordering::Relaxed);
                if ms > 0 {
                    tokio::time::sleep(Duration::from_millis(ms)).await;
                }
                match self.mode.load(Ordering::Relaxed) {
                    MODE_ERROR => {
                        return Err(object_store::Error::Generic {
                            store: "failing",
                            source: "injected store error".into(),
                        });
                    }
                    MODE_PANIC => {
                        panic!("injected store task panic");
                    }
                    MODE_ALTERNATING if (n & 1) == 0 => {
                        return Err(object_store::Error::Generic {
                            store: "failing",
                            source: "injected alternating error".into(),
                        });
                    }
                    _ => {}
                }
            }
            self.inner.get_opts(location, options).await
        }

        fn delete_stream(
            &self,
            locations: BoxStream<'static, object_store::Result<StorePath>>,
        ) -> BoxStream<'static, object_store::Result<StorePath>> {
            self.inner.delete_stream(locations)
        }

        fn list(
            &self,
            prefix: Option<&StorePath>,
        ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&StorePath>,
        ) -> object_store::Result<ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &StorePath,
            to: &StorePath,
            options: CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, options).await
        }
    }

    fn run_with_watchdog<F>(name: &str, timeout: Duration, f: F)
    where
        F: FnOnce() + Send + 'static,
    {
        let (tx, rx) = mpsc::channel();
        let handle = std::thread::spawn(move || {
            f();
            let _ = tx.send(());
        });
        rx.recv_timeout(timeout)
            .unwrap_or_else(|_| panic!("{name} deadlocked (exceeded {timeout:?})"));
        handle.join().unwrap();
    }

    #[test]
    fn cloud_reader_options_validation_rejects_extreme_values() {
        let store = Arc::new(FailingStore::new(&[42u8; 256]));
        let path = StorePath::from("obj.sgy");

        // ObjectReader::new rejects invalid block_size, concurrency, and request_timeout.
        assert_invalid_input(
            ObjectReader::new(
                store.clone(),
                path.clone(),
                ReaderOptions {
                    block_size: 0,
                    ..ReaderOptions::default()
                },
            )
            .map(|_| ()),
            "block_size=0",
        );
        assert_invalid_input(
            ObjectReader::new(
                store.clone(),
                path.clone(),
                ReaderOptions {
                    concurrency: 0,
                    ..ReaderOptions::default()
                },
            )
            .map(|_| ()),
            "concurrency=0",
        );
        assert_invalid_input(
            ObjectReader::new(
                store.clone(),
                path.clone(),
                ReaderOptions {
                    concurrency: usize::MAX,
                    ..ReaderOptions::default()
                },
            )
            .map(|_| ()),
            "concurrency=usize::MAX",
        );
        assert_invalid_input(
            ObjectReader::new(
                store.clone(),
                path.clone(),
                ReaderOptions {
                    request_timeout: Duration::ZERO,
                    ..ReaderOptions::default()
                },
            )
            .map(|_| ()),
            "request_timeout=0",
        );

        // ReaderOptions::set rejects extreme/invalid string values without panicking.
        let mut opts = ReaderOptions::default();
        for bad_timeout in [
            "1e20", "1e308", "nan", "NaN", "inf", "-inf", "0", "-1", "-0.01", "1e-20", "", "abc",
        ] {
            assert_invalid_input(
                opts.set("request_timeout", bad_timeout),
                &format!("request_timeout={bad_timeout:?}"),
            );
        }
        for bad_conc in ["0", "18446744073709551615", "-1", "abc"] {
            assert_invalid_input(
                opts.set("concurrency", bad_conc),
                &format!("concurrency={bad_conc:?}"),
            );
        }
        for bad_block in ["0", "-1", "abc"] {
            assert_invalid_input(
                opts.set("block_size", bad_block),
                &format!("block_size={bad_block:?}"),
            );
        }

        // Valid options still parse cleanly.
        assert!(opts.set("request_timeout", "0.25").unwrap());
        assert_eq!(opts.request_timeout, Duration::from_millis(250));
        assert!(opts.set("concurrency", "16").unwrap());
        assert_eq!(opts.concurrency, 16);
        assert!(!opts.set("unknown_store_key", "1").unwrap());

        // Extreme valid block_size / readahead must not overflow u64 arithmetic.
        let extreme = ObjectReader::new(
            store,
            path,
            ReaderOptions {
                block_size: u64::MAX,
                readahead: usize::MAX,
                coalesce_gap: u64::MAX,
                concurrency: 4,
                cache_bytes: Some(4096),
                ..ReaderOptions::default()
            },
        )
        .unwrap();
        let mut buf = [0u8; 64];
        extreme.read_at(10, &mut buf).unwrap();
        assert_eq!(buf, [42u8; 64]);
    }

    #[test]
    fn cloud_reader_never_deadlocks_on_store_errors_or_panics() {
        run_with_watchdog(
            "cloud_reader_never_deadlocks_on_store_errors_or_panics",
            Duration::from_secs(15),
            || {
                let mut rng = SplitMix64::new(0xdead_10c4_0000_0002);
                let bytes: Vec<u8> = (0..16_384).map(|_| rng.next_u8()).collect();
                let store = Arc::new(FailingStore::new(&bytes));
                let reader = ObjectReader::new(
                    store.clone(),
                    StorePath::from("obj.sgy"),
                    ReaderOptions {
                        block_size: 1024,
                        readahead: 2,
                        coalesce_gap: 128,
                        concurrency: 8,
                        cache_bytes: Some(8192),
                        request_timeout: Duration::from_secs(5),
                        retries: 0,
                    },
                )
                .unwrap();

                // 1) Concurrent overlapping reads while store returns errors.
                store.mode.store(MODE_ERROR, Ordering::Relaxed);
                store.delay_ms.store(10, Ordering::Relaxed);
                let results: Vec<segyrs::Result<()>> = (0..24usize)
                    .into_par_iter()
                    .map(|i| {
                        let off = ((i % 4) * 512) as u64;
                        let mut buf = [0u8; 256];
                        reader.read_at(off, &mut buf)
                    })
                    .collect();
                assert!(results.iter().all(Result::is_err));
                assert_eq!(reader.cached_bytes(), 0);

                // 2) Concurrent overlapping reads with alternating failures/successes.
                store.mode.store(MODE_ALTERNATING, Ordering::Relaxed);
                store.delay_ms.store(5, Ordering::Relaxed);
                (0..24usize).into_par_iter().for_each(|i| {
                    let off = ((i % 6) * 768) as u64;
                    let mut buf = [0u8; 300];
                    if reader.read_at(off, &mut buf).is_ok() {
                        assert_eq!(&buf[..], &bytes[off as usize..off as usize + 300]);
                    }
                });

                // 3) Concurrent overlapping reads while fetch_reserved tasks panic.
                let store_panic = Arc::new(FailingStore::new(&bytes));
                let reader_panic = ObjectReader::new(
                    store_panic.clone(),
                    StorePath::from("obj.sgy"),
                    ReaderOptions {
                        block_size: 1024,
                        readahead: 0,
                        concurrency: 8,
                        cache_bytes: Some(8192),
                        request_timeout: Duration::from_secs(5),
                        retries: 0,
                        ..ReaderOptions::default()
                    },
                )
                .unwrap();
                store_panic.mode.store(MODE_PANIC, Ordering::Relaxed);
                store_panic.delay_ms.store(15, Ordering::Relaxed);
                let panic_results: Vec<segyrs::Result<()>> = (0..12usize)
                    .into_par_iter()
                    .map(|i| {
                        let off = ((i % 2) * 1024 + 32) as u64;
                        let mut buf = [0u8; 128];
                        reader_panic.read_at(off, &mut buf)
                    })
                    .collect();
                assert!(panic_results.iter().all(Result::is_err));
                assert_eq!(reader_panic.cached_bytes(), 0);

                // 4) Prefetch (spawn_fetches) task panics while readers wait on Pending.
                store_panic.delay_ms.store(25, Ordering::Relaxed);
                reader_panic.prefetch(&[0..1024, 1024..2048]).unwrap();
                let prefetch_results: Vec<segyrs::Result<()>> = (0..8usize)
                    .into_par_iter()
                    .map(|i| {
                        let off = ((i % 2) * 1024 + 64) as u64;
                        let mut buf = [0u8; 64];
                        reader_panic.read_at(off, &mut buf)
                    })
                    .collect();
                assert!(prefetch_results.iter().all(Result::is_err));

                // Recovery: once store is healthy again, both readers serve exact bytes.
                store.mode.store(MODE_OK, Ordering::Relaxed);
                store.delay_ms.store(0, Ordering::Relaxed);
                store_panic.mode.store(MODE_OK, Ordering::Relaxed);
                store_panic.delay_ms.store(0, Ordering::Relaxed);

                for r in [&reader, &reader_panic] {
                    let mut out = vec![0u8; bytes.len()];
                    for (idx, chunk) in out.chunks_mut(512).enumerate() {
                        r.read_at((idx * 512) as u64, chunk).unwrap();
                    }
                    assert_eq!(out, bytes);
                }
            },
        );
    }

    #[test]
    fn prop_coalesce_algebraic_invariants_and_u64_max_safety() {
        const SEED: u64 = 0xc0a1_e5ce_0000_0003;
        let mut rng = SplitMix64::new(SEED);

        // Explicit u64::MAX boundary cases (no overflow panic).
        let near_max = [u64::MAX - 10..u64::MAX - 5, u64::MAX - 2..u64::MAX];
        assert_eq!(coalesce(&near_max, 0), near_max);
        assert_eq!(coalesce(&near_max, 2), near_max);
        assert_eq!(coalesce(&near_max, 3), vec![u64::MAX - 10..u64::MAX]);
        assert_eq!(coalesce(&near_max, u64::MAX), vec![u64::MAX - 10..u64::MAX]);
        assert!(coalesce(&[], u64::MAX).is_empty());

        for trial in 0..300 {
            let count = if trial == 0 { 0 } else { rng.range_incl(1, 32) };
            let near_top = (trial & 7) == 0 && count > 0;
            let mut input: Vec<Range<u64>> = Vec::with_capacity(count);
            for _ in 0..count {
                if !input.is_empty() && rng.range_incl(0, 3) == 0 {
                    let base = input[rng.range_incl(0, input.len() - 1)].clone();
                    let a = rng.range_u64_incl(base.start, base.end - 1);
                    let b = rng.range_u64_incl(a + 1, base.end);
                    input.push(a..b);
                } else if near_top {
                    let start = rng.range_u64_incl(u64::MAX - 2048, u64::MAX - 1);
                    let len = rng.range_u64_incl(1, (u64::MAX - start).min(256));
                    input.push(start..start + len);
                } else {
                    let start = rng.range_u64_incl(0, 20_000);
                    let len = rng.range_u64_incl(1, 512);
                    input.push(start..start + len);
                }
            }
            input.sort_by_key(|r| r.start);

            let g1 = match trial % 10 {
                0 => 0,
                1 => u64::MAX,
                _ => rng.range_u64_incl(0, 1024),
            };
            let g2 = g1.saturating_add(rng.range_u64_incl(0, 2048));

            let c1 = coalesce(&input, g1);
            let c2 = coalesce(&input, g2);

            // Idempotence: coalesce(coalesce(x, g), g) == coalesce(x, g).
            assert_eq!(
                coalesce(&c1, g1),
                c1,
                "coalesce not idempotent: seed={SEED:#x} trial={trial} g1={g1}"
            );
            assert_eq!(
                coalesce(&c2, g2),
                c2,
                "coalesce not idempotent: seed={SEED:#x} trial={trial} g2={g2}"
            );

            // Strict disjointness with gap > g.
            for (merged, g) in [(&c1, g1), (&c2, g2)] {
                assert_eq!(merged.is_empty(), input.is_empty());
                for m in merged {
                    assert!(m.start < m.end);
                }
                for w in merged.windows(2) {
                    assert!(w[0].end < w[1].start, "overlapping output: {w:?}");
                    assert!(
                        w[1].start - w[0].end > g,
                        "gap <= {g} not merged: {w:?} trial={trial}"
                    );
                }
                // Coverage of every input range.
                for r in &input {
                    assert!(
                        merged.iter().any(|m| m.start <= r.start && r.end <= m.end),
                        "input {r:?} uncovered: trial={trial} g={g}"
                    );
                }
            }

            // Monotonicity with respect to gap: g1 <= g2 => fewer/coarser merged spans.
            assert!(
                c2.len() <= c1.len(),
                "gap monotonicity violated: trial={trial}"
            );
            for m1 in &c1 {
                assert!(
                    c2.iter().any(|m2| m2.start <= m1.start && m1.end <= m2.end),
                    "c1 range {m1:?} not covered by c2: trial={trial}"
                );
            }
        }
    }
}

#[cfg(feature = "zarr")]
mod zarr_invariants {
    use std::collections::HashMap;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;

    use segyrs::{File, OpenOptions, SampleFormat, Samples};
    use segyrs_interop::zarr::{export, DirSink, ZarrArray, ZarrOptions};
    use serde_json::{json, Value};

    use super::{
        assert_invalid_input, build_segy_be, random_samples_be, MemReader, SplitMix64, TraceData,
    };

    fn tmp_dir(name: &str) -> PathBuf {
        let dir =
            PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("invariants-zarr-{name}"));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    fn write_array_meta(root: &Path, name: &str, meta: Value) {
        let dir = root.join(name);
        std::fs::create_dir_all(&dir).unwrap();
        let bytes = serde_json::to_vec_pretty(&meta).unwrap();
        std::fs::write(dir.join("zarr.json"), bytes).unwrap();
    }

    fn array_meta(shape: Value, chunks: Value, dtype: &str, fill: Value) -> Value {
        json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": shape,
            "data_type": dtype,
            "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": chunks } },
            "chunk_key_encoding": { "name": "default", "configuration": { "separator": "/" } },
            "fill_value": fill,
            "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
            "attributes": {},
        })
    }

    fn samples_le_bytes(samples: &Samples) -> Vec<u8> {
        match samples {
            Samples::I8(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            Samples::U8(v) => v.clone(),
            Samples::I16(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            Samples::U16(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            Samples::I32(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            Samples::U32(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            Samples::I64(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            Samples::U64(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            Samples::F32(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            Samples::F64(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        }
    }

    fn read_i64_coords(root: &Path, name: &str) -> Vec<i64> {
        let arr = ZarrArray::open(root, name).unwrap();
        assert_eq!(arr.data_type, "int64");
        arr.read_all()
            .unwrap()
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    #[test]
    fn zarr_open_rejects_bad_fill_zero_chunks_and_overflowing_shapes() {
        let root = tmp_dir("open-validation");

        // Out-of-range integer fill_values must be rejected instead of silently truncating.
        let bad_fills: [(&str, Value); 16] = [
            ("uint8", json!(300)),
            ("uint8", json!(256)),
            ("uint8", json!(-1)),
            ("int8", json!(128)),
            ("int8", json!(-129)),
            ("int8", json!(300)),
            ("uint16", json!(65536)),
            ("uint16", json!(-1)),
            ("int16", json!(32768)),
            ("int16", json!(-32769)),
            ("uint32", json!(4_294_967_296u64)),
            ("uint32", json!(-1)),
            ("int32", json!(2_147_483_648i64)),
            ("int32", json!(-2_147_483_649i64)),
            ("int64", json!(u64::MAX)),
            ("uint64", json!(-1)),
        ];
        for (i, (dtype, fill)) in bad_fills.into_iter().enumerate() {
            let name = format!("bad-fill-{i}");
            write_array_meta(
                &root,
                &name,
                array_meta(json!([4]), json!([2]), dtype, fill),
            );
            assert_invalid_input(
                ZarrArray::open(&root, &name).map(|_| ()),
                &format!("{name} ({dtype})"),
            );
        }

        // Exact boundary integer fill_values are accepted and preserved byte-for-byte.
        let good_fills: [(&str, Value, Vec<u8>); 8] = [
            ("uint8", json!(0), vec![0]),
            ("uint8", json!(255), vec![255]),
            ("int8", json!(-128), (-128i8).to_le_bytes().to_vec()),
            ("int8", json!(127), 127i8.to_le_bytes().to_vec()),
            ("uint16", json!(u16::MAX), u16::MAX.to_le_bytes().to_vec()),
            ("int16", json!(i16::MIN), i16::MIN.to_le_bytes().to_vec()),
            ("uint32", json!(u32::MAX), u32::MAX.to_le_bytes().to_vec()),
            ("int32", json!(i32::MIN), i32::MIN.to_le_bytes().to_vec()),
        ];
        for (i, (dtype, fill, want_cell)) in good_fills.into_iter().enumerate() {
            let name = format!("good-fill-{i}");
            write_array_meta(
                &root,
                &name,
                array_meta(json!([3]), json!([2]), dtype, fill),
            );
            let arr = ZarrArray::open(&root, &name).unwrap();
            let chunk = arr.read_chunk(&[0]).unwrap();
            assert_eq!(chunk, [want_cell.as_slice(), want_cell.as_slice()].concat());
        }

        // Zero chunk dims and wrong-rank chunk_shape are rejected.
        let bad_chunks = [
            ("zero-0", json!([4, 4]), json!([0, 4])),
            ("zero-1", json!([4, 4]), json!([4, 0])),
            ("zero-both", json!([4, 4]), json!([0, 0])),
            ("rank-mismatch", json!([4, 4]), json!([2])),
        ];
        for (tag, shape, chunks) in bad_chunks {
            let name = format!("bad-chunks-{tag}");
            write_array_meta(&root, &name, array_meta(shape, chunks, "uint8", json!(0)));
            assert_invalid_input(ZarrArray::open(&root, &name).map(|_| ()), tag);
        }

        // Overflowing shapes and chunk shapes are rejected cleanly.
        let overflow_cases = [
            (
                "shape-u64-overflow",
                json!([1u64 << 33, 1u64 << 33]),
                json!([1, 1]),
                "uint8",
                json!(0),
            ),
            (
                "shape-u64-max-mul",
                json!([u64::MAX, 2]),
                json!([1, 1]),
                "uint8",
                json!(0),
            ),
            (
                "chunk-u64-overflow",
                json!([4, 4]),
                json!([1u64 << 33, 1u64 << 33]),
                "uint8",
                json!(0),
            ),
            (
                "shape-byte-overflow",
                json!([u64::MAX / 4, 1]),
                json!([1, 1]),
                "float64",
                json!(0.0),
            ),
            (
                "chunk-byte-overflow",
                json!([4, 4]),
                json!([u64::MAX / 4, 1]),
                "float64",
                json!(0.0),
            ),
        ];
        for (tag, shape, chunks, dtype, fill) in overflow_cases {
            let name = format!("overflow-{tag}");
            write_array_meta(&root, &name, array_meta(shape, chunks, dtype, fill));
            assert_invalid_input(ZarrArray::open(&root, &name).map(|_| ()), tag);
        }
    }

    #[test]
    fn zarr_read_chunk_validates_rank_and_bounds() {
        let root = tmp_dir("read-chunk-bounds");
        write_array_meta(
            &root,
            "grid",
            array_meta(json!([5, 7, 3]), json!([2, 3, 2]), "int16", json!(7)),
        );
        let arr = ZarrArray::open(&root, "grid").unwrap();

        // counts = [ceil(5/2)=3, ceil(7/3)=3, ceil(3/2)=2].
        let want_bytes = 2 * 3 * 2 * 2;
        for i in 0..3 {
            for j in 0..3 {
                for k in 0..2 {
                    let bytes = arr.read_chunk(&[i, j, k]).unwrap();
                    assert_eq!(bytes.len(), want_bytes);
                }
            }
        }

        // Wrong-rank indices.
        for bad in [&[][..], &[0][..], &[0, 0][..], &[0, 0, 0, 0][..]] {
            assert_invalid_input(arr.read_chunk(bad), &format!("wrong rank {bad:?}"));
        }

        // Out-of-bounds indices on each axis.
        for bad in [
            [3, 0, 0],
            [0, 3, 0],
            [0, 0, 2],
            [u64::MAX, 0, 0],
            [0, u64::MAX, 0],
            [0, 0, u64::MAX],
        ] {
            assert_invalid_input(arr.read_chunk(&bad), &format!("oob {bad:?}"));
        }

        // Zero-length axis has 0 chunks: read_all succeeds empty, read_chunk fails.
        write_array_meta(
            &root,
            "empty",
            array_meta(json!([0, 4]), json!([2, 2]), "uint8", json!(0)),
        );
        let empty = ZarrArray::open(&root, "empty").unwrap();
        assert!(empty.read_all().unwrap().is_empty());
        assert_invalid_input(empty.read_chunk(&[0, 0]), "empty array chunk [0, 0]");
    }

    #[test]
    fn prop_zarr_export_chunk_accounting_and_cell_conservation() {
        const SEED: u64 = 0x2a44_1000_0000_0004;
        const FORMATS: [SampleFormat; 5] = [
            SampleFormat::IeeeFloat32,
            SampleFormat::Int16,
            SampleFormat::Int32,
            SampleFormat::Int8,
            SampleFormat::Uint8,
        ];
        let mut rng = SplitMix64::new(SEED);

        for trial in 0..36 {
            let format = FORMATS[trial % FORMATS.len()];
            let depth = rng.next_bool();
            let mode = trial % 4;
            let root = tmp_dir(&format!("prop-{trial}"));

            let (bytes, opts) = match mode {
                0 => {
                    // Sparse 3D grid with holes.
                    let n_il = rng.range_incl(3, 6);
                    let n_xl = rng.range_incl(3, 6);
                    let ns = rng.range_incl(2, 12);
                    let mut live = vec![vec![true; n_xl]; n_il];
                    let mut il_cnt = vec![n_xl; n_il];
                    let mut xl_cnt = vec![n_il; n_xl];
                    let total_cells = n_il * n_xl;
                    let mut live_cnt = total_cells;
                    let drops = rng.range_incl(1, (total_cells / 3).max(1));
                    for _ in 0..(drops * 4) {
                        if total_cells - live_cnt >= drops {
                            break;
                        }
                        let i = rng.range_incl(0, n_il - 1);
                        let x = rng.range_incl(0, n_xl - 1);
                        if live[i][x]
                            && il_cnt[i] > 1
                            && xl_cnt[x] > 1
                            && total_cells <= 2 * (live_cnt - 1)
                        {
                            live[i][x] = false;
                            il_cnt[i] -= 1;
                            xl_cnt[x] -= 1;
                            live_cnt -= 1;
                        }
                    }
                    let mut traces = Vec::with_capacity(live_cnt);
                    for (i, row) in live.iter().enumerate() {
                        for (x, &present) in row.iter().enumerate() {
                            if present {
                                traces.push(TraceData {
                                    inline: 100 + i as i32,
                                    crossline: 200 + x as i32,
                                    raw_samples: random_samples_be(&mut rng, format, ns),
                                });
                            }
                        }
                    }
                    let opts = if rng.next_bool() {
                        ZarrOptions {
                            chunks: None,
                            target_chunk_bytes: 1,
                            depth,
                        }
                    } else {
                        ZarrOptions {
                            chunks: Some(vec![
                                rng.range_incl(1, 2) as u64,
                                rng.range_incl(1, 2) as u64,
                                rng.range_incl(1, ns) as u64,
                            ]),
                            depth,
                            ..ZarrOptions::default()
                        }
                    };
                    (build_segy_be(format, ns, &traces), opts)
                }
                1 => {
                    // Dense 3D inline-major grid.
                    let n_il = rng.range_incl(2, 5);
                    let n_xl = rng.range_incl(2, 5);
                    let ns = rng.range_incl(2, 14);
                    let mut traces = Vec::with_capacity(n_il * n_xl);
                    for i in 0..n_il {
                        for x in 0..n_xl {
                            traces.push(TraceData {
                                inline: 10 + i as i32,
                                crossline: 20 + x as i32,
                                raw_samples: random_samples_be(&mut rng, format, ns),
                            });
                        }
                    }
                    let opts = ZarrOptions {
                        chunks: Some(vec![
                            rng.range_incl(1, n_il + 1) as u64,
                            rng.range_incl(1, n_xl + 1) as u64,
                            rng.range_incl(1, ns + 1) as u64,
                        ]),
                        depth,
                        ..ZarrOptions::default()
                    };
                    (build_segy_be(format, ns, &traces), opts)
                }
                2 => {
                    // Dense 3D crossline-major grid.
                    let n_il = rng.range_incl(2, 5);
                    let n_xl = rng.range_incl(2, 5);
                    let ns = rng.range_incl(2, 14);
                    let mut traces = Vec::with_capacity(n_il * n_xl);
                    for x in 0..n_xl {
                        for i in 0..n_il {
                            traces.push(TraceData {
                                inline: 10 + i as i32,
                                crossline: 20 + x as i32,
                                raw_samples: random_samples_be(&mut rng, format, ns),
                            });
                        }
                    }
                    let opts = ZarrOptions {
                        chunks: None,
                        target_chunk_bytes: rng.range_incl(1, 512) as u64,
                        depth,
                    };
                    (build_segy_be(format, ns, &traces), opts)
                }
                _ => {
                    // 2D trace-list file.
                    let n_traces = rng.range_incl(2, 14);
                    let ns = rng.range_incl(2, 16);
                    let traces: Vec<TraceData> = (0..n_traces)
                        .map(|_| TraceData {
                            inline: 0,
                            crossline: 0,
                            raw_samples: random_samples_be(&mut rng, format, ns),
                        })
                        .collect();
                    let opts = ZarrOptions {
                        chunks: Some(vec![
                            rng.range_incl(1, n_traces + 1) as u64,
                            rng.range_incl(1, ns + 1) as u64,
                        ]),
                        depth,
                        ..ZarrOptions::default()
                    };
                    (build_segy_be(format, ns, &traces), opts)
                }
            };

            let raw = Arc::new(bytes);
            let file = File::from_reader(
                MemReader(Arc::clone(&raw)),
                raw.len() as u64,
                &OpenOptions::default(),
            )
            .unwrap();
            let exported = export(&file, &DirSink::new(&root), &opts).unwrap();

            // Chunk count conservation: written + missing == prod(ceil(shape[d] / chunks[d])).
            let counts: Vec<u64> = exported
                .shape
                .iter()
                .zip(&exported.chunks)
                .map(|(&s, &c)| s.div_ceil(c))
                .collect();
            let expected_total: u64 = counts.iter().product();
            assert_eq!(
                exported.chunks_written + exported.chunks_missing,
                expected_total,
                "chunk conservation violated: seed={SEED:#x} trial={trial}"
            );

            // Verify every valid chunk reads cleanly and out-of-bounds indices fail.
            let data = ZarrArray::open(&root, "data").unwrap();
            assert_eq!(data.shape, exported.shape);
            assert_eq!(data.chunks, exported.chunks);
            let chunk_bytes = exported.chunks.iter().product::<u64>() as usize * data.itemsize();
            for linear in 0..expected_total {
                let mut rem = linear;
                let mut idx = vec![0u64; counts.len()];
                for d in (0..counts.len()).rev() {
                    idx[d] = rem % counts[d];
                    rem /= counts[d];
                }
                assert_eq!(data.read_chunk(&idx).unwrap().len(), chunk_bytes);
            }
            for (d, &limit) in counts.iter().enumerate() {
                let mut oob = vec![0u64; counts.len()];
                oob[d] = limit;
                assert_invalid_input(data.read_chunk(&oob), &format!("trial={trial} oob dim {d}"));
            }
            let too_long = vec![0u64; counts.len() + 1];
            assert_invalid_input(data.read_chunk(&too_long), "wrong rank");

            // Exact cell conservation across trace_mask and data.
            let mask = ZarrArray::open(&root, "trace_mask")
                .unwrap()
                .read_all()
                .unwrap();
            let all = data.read_all().unwrap();
            let n_traces = file.layout().n_traces as usize;
            let ns = file.layout().n_samples as usize;
            let trace_bytes = ns * data.itemsize();
            let grid_cells: usize = exported.shape[..exported.shape.len() - 1]
                .iter()
                .product::<u64>() as usize;
            assert_eq!(mask.len(), grid_cells);
            assert_eq!(mask.iter().filter(|&&m| m == 1).count(), n_traces);
            assert_eq!(
                mask.iter().filter(|&&m| m == 0).count(),
                grid_cells - n_traces
            );

            let live_cells: Vec<usize> = if exported.dims[0] == "trace" {
                (0..n_traces).collect()
            } else {
                let il_pos: HashMap<i64, usize> = read_i64_coords(&root, "inline")
                    .into_iter()
                    .enumerate()
                    .map(|(i, v)| (v, i))
                    .collect();
                let xl_pos: HashMap<i64, usize> = read_i64_coords(&root, "crossline")
                    .into_iter()
                    .enumerate()
                    .map(|(i, v)| (v, i))
                    .collect();
                let nxl = exported.shape[1] as usize;
                (0..n_traces)
                    .map(|t| {
                        let i = il_pos[&i64::from(file.inline()[t])];
                        let x = xl_pos[&i64::from(file.crossline()[t])];
                        i * nxl + x
                    })
                    .collect()
            };

            let mut seen = vec![false; grid_cells];
            for (t, &cell) in live_cells.iter().enumerate() {
                assert!(!seen[cell], "duplicate grid cell: trial={trial}");
                seen[cell] = true;
                assert_eq!(mask[cell], 1);
                let want = samples_le_bytes(&file.decode(t, 1).unwrap());
                assert_eq!(
                    &all[cell * trace_bytes..(cell + 1) * trace_bytes],
                    &want[..],
                    "live cell mismatch: trial={trial} trace={t}"
                );
            }
            for (cell, &is_live) in seen.iter().enumerate() {
                if !is_live {
                    assert_eq!(mask[cell], 0);
                    assert!(all[cell * trace_bytes..(cell + 1) * trace_bytes]
                        .iter()
                        .all(|&b| b == 0));
                }
            }

            // Export also rejects overflowing and zero explicit chunks cleanly.
            if trial == 0 {
                let rank = exported.shape.len();
                let zero_opts = ZarrOptions {
                    chunks: Some(vec![0; rank]),
                    ..ZarrOptions::default()
                };
                assert_invalid_input(
                    export(&file, &DirSink::new(tmp_dir("bad-zero")), &zero_opts),
                    "export zero chunks",
                );
                let mut huge = vec![1u64; rank];
                huge[0] = u64::MAX;
                huge[1] = 2;
                let overflow_opts = ZarrOptions {
                    chunks: Some(huge),
                    ..ZarrOptions::default()
                };
                assert_invalid_input(
                    export(
                        &file,
                        &DirSink::new(tmp_dir("bad-overflow")),
                        &overflow_opts,
                    ),
                    "export overflowing chunks",
                );
            }
        }
    }
}
