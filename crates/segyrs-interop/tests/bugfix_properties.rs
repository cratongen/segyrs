//! Deterministic property tests for segyrs-interop bug fixes.
//!
//! Feature-gated so both default builds (no features), individual feature
//! builds (`cloud` or `zarr`), and `--all-features` compile cleanly with zero
//! warnings.

#[cfg(any(feature = "cloud", feature = "zarr"))]
use std::path::PathBuf;
#[cfg(any(feature = "cloud", feature = "zarr"))]
use std::sync::Arc;

#[cfg(any(feature = "cloud", feature = "zarr"))]
use segyrs::{File, OpenOptions, ReadAt};

#[cfg(feature = "cloud")]
use object_store::memory::InMemory;
#[cfg(feature = "cloud")]
use object_store::path::Path as StorePath;
#[cfg(feature = "cloud")]
use object_store::{ObjectStoreExt, PutPayload};
#[cfg(feature = "cloud")]
use segyrs_interop::cloud::{coalesce, is_url, ObjectReader, ReaderOptions};
#[cfg(feature = "cloud")]
use segyrs_interop::prefetch_traces;
#[cfg(feature = "cloud")]
use std::ops::Range;

#[cfg(feature = "zarr")]
use segyrs::{GeometryKind, SampleFormat, Samples};
#[cfg(feature = "zarr")]
use segyrs_interop::zarr::{export, DirSink, ZarrArray, ZarrOptions};
#[cfg(feature = "zarr")]
use std::collections::HashMap;
#[cfg(feature = "zarr")]
use std::path::Path;

#[cfg(any(feature = "cloud", feature = "zarr"))]
struct Rng(u64);

#[cfg(any(feature = "cloud", feature = "zarr"))]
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

#[cfg(feature = "cloud")]
fn in_memory_reader(bytes: &[u8], opts: ReaderOptions) -> ObjectReader {
    let store = Arc::new(InMemory::new());
    let path = StorePath::from("fixture.sgy");
    let payload = PutPayload::from(bytes.to_vec());
    futures::executor::block_on(store.put(&path, payload)).unwrap();
    ObjectReader::new(store, path, opts).unwrap()
}

#[cfg(feature = "cloud")]
fn rand_ident(rng: &mut Rng) -> String {
    const LETTERS: &[u8] = b"abcdefghijklmnopqrstuvwxyz";
    const ALNUM: &[u8] = b"abcdefghijklmnopqrstuvwxyz0123456789";
    let len = rng.range_incl(1, 10);
    let mut s = String::with_capacity(len);
    s.push(LETTERS[rng.range_incl(0, LETTERS.len() - 1)] as char);
    for _ in 1..len {
        s.push(ALNUM[rng.range_incl(0, ALNUM.len() - 1)] as char);
    }
    s
}

/// Commit `bc78304`: Range coalescing (`coalesce`) must always return sorted,
/// strictly disjoint non-empty ranges that cover every input range without
/// merging across gaps larger than `gap`, and `ObjectReader` (`Cache::reserve`)
/// must never panic when reserving nested/overlapping extents under tight cache
/// budgets (regression for `BTreeMap::range` panic inside an existing extent).
#[cfg(feature = "cloud")]
#[test]
fn prop_coalesce_preserves_coverage_sorted_and_disjoint() {
    const SEED: u64 = 0xbc78_3041_0000_0001;
    let mut rng = Rng::new(SEED);

    for trial in 0..256 {
        let count = if trial == 0 { 0 } else { rng.range_incl(1, 32) };
        let high_offsets = (trial & 15) == 0 && count > 0;
        let mut input: Vec<Range<u64>> = Vec::with_capacity(count);
        for _ in 0..count {
            if !input.is_empty() && rng.range_incl(0, 3) == 0 {
                // Deliberately insert a strictly nested or overlapping sub-range.
                let base = input[rng.range_incl(0, input.len() - 1)].clone();
                let a = rng.range_u64_incl(base.start, base.end - 1);
                let b = rng.range_u64_incl(a + 1, base.end);
                input.push(a..b);
            } else if high_offsets {
                let start = rng.range_u64_incl(u64::MAX - 4096, u64::MAX - 1);
                let max_len = (u64::MAX - start).min(512);
                let len = rng.range_u64_incl(1, max_len);
                input.push(start..start + len);
            } else {
                let start = rng.range_u64_incl(0, 50_000);
                let len = rng.range_u64_incl(1, 512);
                input.push(start..start + len);
            }
        }

        let mut sorted = input;
        sorted.sort_by_key(|r| r.start);

        let gap = match trial % 16 {
            1 => 0,
            2 => u64::MAX,
            _ => rng.range_u64_incl(0, 2048),
        };

        let merged = coalesce(&sorted, gap);
        assert_eq!(
            merged.is_empty(),
            sorted.is_empty(),
            "empty mismatch: seed={SEED:#x} trial={trial}"
        );
        for m in &merged {
            assert!(
                m.start < m.end,
                "empty output range: seed={SEED:#x} trial={trial} range={m:?}"
            );
        }
        for pair in merged.windows(2) {
            assert!(
                pair[0].end < pair[1].start,
                "output ranges not strictly sorted/disjoint: seed={SEED:#x} trial={trial} \
                 gap={gap} pair={pair:?}"
            );
            assert!(
                pair[1].start - pair[0].end > gap,
                "adjacent output ranges should have merged: seed={SEED:#x} trial={trial} \
                 gap={gap} pair={pair:?}"
            );
        }

        for r in &sorted {
            assert!(
                merged.iter().any(|m| m.start <= r.start && r.end <= m.end),
                "input range not covered: seed={SEED:#x} trial={trial} gap={gap} r={r:?}"
            );
        }

        let mut accounted = 0usize;
        for m in &merged {
            let group: Vec<&Range<u64>> = sorted
                .iter()
                .filter(|r| r.start >= m.start && r.end <= m.end)
                .collect();
            assert!(
                !group.is_empty(),
                "phantom output range: seed={SEED:#x} trial={trial} m={m:?}"
            );
            assert_eq!(
                group[0].start, m.start,
                "output start mismatch: seed={SEED:#x} trial={trial} m={m:?}"
            );
            let max_end = group.iter().map(|r| r.end).max().unwrap();
            assert_eq!(
                max_end, m.end,
                "output end mismatch: seed={SEED:#x} trial={trial} m={m:?}"
            );
            let mut reach = group[0].end;
            for r in &group[1..] {
                assert!(
                    r.start <= reach.saturating_add(gap),
                    "merged across gap > {gap}: seed={SEED:#x} trial={trial} \
                     reach={reach} next={r:?}"
                );
                reach = reach.max(r.end);
            }
            accounted += group.len();
        }
        assert_eq!(
            accounted,
            sorted.len(),
            "coverage partition count mismatch: seed={SEED:#x} trial={trial}"
        );
    }

    // Stress ObjectReader's Cache::reserve directly with nested/overlapping
    // prefetch + read_at sequences under tight cache budgets and read-ahead.
    for trial in 0..32 {
        let len = rng.range_incl(2048, 8192);
        let bytes: Vec<u8> = (0..len).map(|_| rng.next_u8()).collect();
        let block_size = rng.range_u64_incl(256, 1024);
        let opts = ReaderOptions {
            block_size,
            readahead: rng.range_incl(1, 4),
            coalesce_gap: rng.range_u64_incl(0, 512),
            concurrency: rng.range_incl(1, 6),
            cache_bytes: Some(rng.range_u64_incl(block_size, block_size * 4)),
            ..ReaderOptions::default()
        };
        let reader = in_memory_reader(&bytes, opts);

        for step in 0..8 {
            let mut ranges = Vec::new();
            let a = rng.range_u64_incl(0, (len - 2) as u64);
            let b = rng.range_u64_incl(a + 1, len as u64);
            ranges.push(a..b);
            if b - a >= 2 {
                let na = rng.range_u64_incl(a, b - 1);
                let nb = rng.range_u64_incl(na + 1, b);
                ranges.push(na..nb);
            }
            let c = rng.range_u64_incl(0, (len - 1) as u64);
            let d = rng.range_u64_incl(c + 1, len as u64);
            ranges.push(c..d);
            reader.prefetch(&ranges).unwrap();

            let r_off = rng.range_u64_incl(0, (len - 1) as u64);
            let r_len = rng.range_incl(1, (len - r_off as usize).min(1500));
            let mut buf = vec![0u8; r_len];
            reader.read_at(r_off, &mut buf).unwrap();
            assert_eq!(
                &buf[..],
                &bytes[r_off as usize..r_off as usize + r_len],
                "nested reserve/read mismatch: seed={SEED:#x} trial={trial} step={step} \
                 block_size={block_size} range={r_off}..{}",
                r_off + r_len as u64
            );
        }
    }
}

/// Commit `bc78304`: Remote reads via `ObjectReader` under randomized
/// `block_size`, `readahead`, `cache_bytes`, `coalesce_gap`, and randomized
/// header/sample/window/prefetch sequences must be byte-for-byte identical to
/// local mmap `File::open`.
#[cfg(feature = "cloud")]
#[test]
fn prop_remote_reader_matches_mmap_under_random_block_sizes_and_windows() {
    const SEED: u64 = 0xbc78_3041_0000_0002;
    const FIXTURES: [&str; 6] = [
        "small.sgy",
        "small-lsb.sgy",
        "small-ps.sgy",
        "acute-small.sgy",
        "shot-gather.sgy",
        "f3.sgy",
    ];
    let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../test-data");
    let loaded: Vec<(&str, Vec<u8>, File)> = FIXTURES
        .iter()
        .map(|&name| {
            let path = data_dir.join(name);
            let bytes = std::fs::read(&path).unwrap();
            let local = File::open(&path).unwrap();
            (name, bytes, local)
        })
        .collect();

    let mut rng = Rng::new(SEED);
    for trial in 0..32 {
        let (name, bytes, local) = &loaded[trial % loaded.len()];
        let block_size = rng.range_u64_incl(256, 16_384);
        let readahead = rng.range_incl(0, 4);
        let cache_bytes = rng.range_u64_incl(1024, 65_536);
        let coalesce_gap = rng.range_u64_incl(0, 4096);
        let concurrency = rng.range_incl(1, 8);
        let opts = ReaderOptions {
            block_size,
            readahead,
            coalesce_gap,
            concurrency,
            cache_bytes: Some(cache_bytes),
            ..ReaderOptions::default()
        };
        let reader = in_memory_reader(bytes, opts);
        let remote = reader.open_segy(&OpenOptions::default()).unwrap();

        assert_eq!(
            format!("{:?}", local.layout()),
            format!("{:?}", remote.layout()),
            "layout mismatch: seed={SEED:#x} trial={trial} fixture={name}"
        );
        assert_eq!(
            format!("{:?}", local.geometry()),
            format!("{:?}", remote.geometry()),
            "geometry mismatch: seed={SEED:#x} trial={trial} fixture={name}"
        );
        assert_eq!(
            local.binary_header_bytes(),
            remote.binary_header_bytes(),
            "binary header mismatch: seed={SEED:#x} trial={trial} fixture={name}"
        );
        assert_eq!(local.inline(), remote.inline(), "trial={trial} {name}");
        assert_eq!(
            local.crossline(),
            remote.crossline(),
            "trial={trial} {name}"
        );
        assert_eq!(local.offset(), remote.offset(), "trial={trial} {name}");
        assert_eq!(local.cdp_x(), remote.cdp_x(), "trial={trial} {name}");
        assert_eq!(local.cdp_y(), remote.cdp_y(), "trial={trial} {name}");

        let n_traces = local.layout().n_traces as usize;
        let ns = local.layout().n_samples as usize;

        for round in 0..4 {
            let pick_len = rng.range_incl(1, n_traces.min(12));
            let picks: Vec<u64> = (0..pick_len)
                .map(|_| rng.range_incl(0, n_traces - 1) as u64)
                .collect();
            prefetch_traces(&remote, &reader, picks.iter().copied()).unwrap();

            for &t in &picks {
                assert_eq!(
                    local.header_bytes(t).unwrap(),
                    remote.header_bytes(t).unwrap(),
                    "header_bytes mismatch: seed={SEED:#x} trial={trial} round={round} \
                     fixture={name} trace={t} block={block_size} cache={cache_bytes}"
                );
                assert_eq!(
                    local.sample_bytes(t).unwrap(),
                    remote.sample_bytes(t).unwrap(),
                    "sample_bytes mismatch: seed={SEED:#x} trial={trial} round={round} \
                     fixture={name} trace={t} block={block_size} cache={cache_bytes}"
                );
            }

            if ns > 0 {
                let s0 = rng.range_incl(0, ns - 1);
                let s1 = rng.range_incl(s0 + 1, ns);
                let loc_win = local.read_window(&picks, s0, s1).unwrap();
                let rem_win = remote.read_window(&picks, s0, s1).unwrap();
                assert_eq!(
                    format!("{loc_win:?}"),
                    format!("{rem_win:?}"),
                    "read_window mismatch: seed={SEED:#x} trial={trial} round={round} \
                     fixture={name} window={s0}..{s1} block={block_size} cache={cache_bytes}"
                );
            }
        }
    }
}

/// Commits `bc78304` & `ce9ad3e`: `is_url` must classify Windows drive paths
/// (`A:\...`..`Z:\...`, `c:/...`, drive-relative, single-letter `c://...`),
/// UNC paths, and local relative/POSIX paths as `false`, while classifying valid
/// multi-character URL schemes (`s3://`, `gs://`, `az://`, `abfs://`, `http://`,
/// `https://`, `file:///`) as `true`.
#[cfg(feature = "cloud")]
#[test]
fn prop_is_url_distinguishes_windows_drives_from_schemes() {
    const SEED: u64 = 0xce9a_d3e0_0000_0003;
    const SCHEMES: [&str; 6] = ["s3", "gs", "az", "abfs", "http", "https"];
    let mut rng = Rng::new(SEED);

    for trial in 0..256 {
        let drive_idx = rng.range_incl(0, 25) as u8;
        let drive = if (trial & 1) == 0 {
            (b'A' + drive_idx) as char
        } else {
            (b'a' + drive_idx) as char
        };
        let s1 = rand_ident(&mut rng);
        let s2 = rand_ident(&mut rng);
        let s3 = rand_ident(&mut rng);

        let local_paths = [
            format!("{drive}:\\{s1}\\{s2}.sgy"),
            format!("{drive}:/{s1}/{s2}.sgy"),
            format!("{drive}://{s1}/{s2}.sgy"),
            format!("{drive}:{s1}.sgy"),
            format!("\\\\{s1}\\{s2}\\{s3}.sgy"),
            format!("{s1}/{s2}.sgy"),
            format!("./{s1}\\{s2}.sgy"),
            format!("../{s1}/{s2}.sgy"),
            format!("/{s1}/{s2}.sgy"),
        ];
        for path in &local_paths {
            assert!(
                !is_url(path),
                "local/Windows path misclassified as URL: seed={SEED:#x} trial={trial} \
                 path={path:?}"
            );
        }

        for &scheme in &SCHEMES {
            let url = format!("{scheme}://{s1}/{s2}/{s3}.sgy");
            assert!(
                is_url(&url),
                "valid URL misclassified as local path: seed={SEED:#x} trial={trial} url={url:?}"
            );
        }
        let file_urls = [
            format!("file:///{s1}/{s2}.sgy"),
            format!("file:///{drive}:/{s1}/{s2}.sgy"),
        ];
        for url in &file_urls {
            assert!(
                is_url(url),
                "file:// URL misclassified as local path: seed={SEED:#x} trial={trial} url={url:?}"
            );
        }
    }
}

#[cfg(feature = "zarr")]
#[derive(Clone)]
struct MemReader(Arc<Vec<u8>>);

#[cfg(feature = "zarr")]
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

#[cfg(feature = "zarr")]
struct TraceData {
    inline: i32,
    crossline: i32,
    raw_samples: Vec<u8>,
}

#[cfg(feature = "zarr")]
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

#[cfg(feature = "zarr")]
fn random_samples_be(rng: &mut Rng, format: SampleFormat, ns: usize) -> Vec<u8> {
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

#[cfg(feature = "zarr")]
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

#[cfg(feature = "zarr")]
fn read_i64_coords(root: &Path, name: &str) -> Vec<i64> {
    let arr = ZarrArray::open(root, name).unwrap();
    assert_eq!(arr.data_type, "int64");
    arr.read_all()
        .unwrap()
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

/// Commit `bc78304`: Zarr v3 export across randomized dense 3D (inline-major
/// and crossline-major), sparse 3D (with missing chunks), and 2D trace-list
/// files with randomized default/explicit chunk shapes must round-trip decoded
/// samples on every live cell, fill missing cells with 0 (`trace_mask == false`),
/// preserve disk-order default chunking, and set `chunks_missing > 0` whenever
/// empty chunks exist.
#[cfg(feature = "zarr")]
#[test]
fn prop_zarr_export_roundtrips_random_grids_and_chunks() {
    const SEED: u64 = 0xbc78_3042_0000_0004;
    const FORMATS: [SampleFormat; 5] = [
        SampleFormat::IeeeFloat32,
        SampleFormat::Int16,
        SampleFormat::Int32,
        SampleFormat::Int8,
        SampleFormat::Uint8,
    ];
    let mut rng = Rng::new(SEED);

    for trial in 0..32 {
        let format = FORMATS[trial % FORMATS.len()];
        let depth = rng.next_bool();
        let mode = trial % 4;
        let root =
            PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("bugfix-prop-zarr-{trial}"));
        let _ = std::fs::remove_dir_all(&root);

        let (bytes, opts, expected_kind, check_disk_order, sparse_holes) = match mode {
            0 => {
                // Sparse 3D grid with guaranteed empty chunks.
                let n_il = rng.range_incl(3, 6);
                let n_xl = rng.range_incl(3, 6);
                let ns = rng.range_incl(3, 16);
                let mut live = vec![vec![true; n_xl]; n_il];
                let mut il_counts = vec![n_xl; n_il];
                let mut xl_counts = vec![n_il; n_xl];
                let total_cells = n_il * n_xl;
                let mut live_count = total_cells;
                let max_drops = (total_cells / 3).max(1);
                let target_drops = rng.range_incl(1, max_drops);
                for _ in 0..(target_drops * 4) {
                    if total_cells - live_count >= target_drops {
                        break;
                    }
                    let i = rng.range_incl(0, n_il - 1);
                    let x = rng.range_incl(0, n_xl - 1);
                    if live[i][x]
                        && il_counts[i] > 1
                        && xl_counts[x] > 1
                        && total_cells <= 2 * (live_count - 1)
                    {
                        live[i][x] = false;
                        il_counts[i] -= 1;
                        xl_counts[x] -= 1;
                        live_count -= 1;
                    }
                }
                let mut holes = Vec::new();
                let mut traces = Vec::with_capacity(live_count);
                for (i, row) in live.iter().enumerate() {
                    for (x, &present) in row.iter().enumerate() {
                        if present {
                            traces.push(TraceData {
                                inline: 100 + i as i32,
                                crossline: 200 + x as i32,
                                raw_samples: random_samples_be(&mut rng, format, ns),
                            });
                        } else {
                            holes.push((100 + i as i64, 200 + x as i64));
                        }
                    }
                }
                assert!(
                    !holes.is_empty(),
                    "sparse trial must drop at least one cell: seed={SEED:#x} trial={trial}"
                );
                let opts = if rng.next_bool() {
                    ZarrOptions {
                        chunks: None,
                        target_chunk_bytes: 1,
                        depth,
                    }
                } else {
                    let c_t = rng.range_incl(1, ns) as u64;
                    ZarrOptions {
                        chunks: Some(vec![1, 1, c_t]),
                        depth,
                        ..ZarrOptions::default()
                    }
                };
                (
                    build_segy_be(format, ns, &traces),
                    opts,
                    GeometryKind::Sparse,
                    false,
                    holes,
                )
            }
            1 => {
                // Dense 3D inline-major grid with default disk-order chunking.
                let n_il = rng.range_incl(2, 5);
                let n_xl = rng.range_incl(2, 5);
                let ns = rng.range_incl(3, 16);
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
                let max_bytes = (n_il * n_xl * ns * format.width() * 2) as u64;
                let opts = ZarrOptions {
                    chunks: None,
                    target_chunk_bytes: rng.range_u64_incl(1, max_bytes),
                    depth,
                };
                (
                    build_segy_be(format, ns, &traces),
                    opts,
                    GeometryKind::InlineMajor,
                    true,
                    Vec::new(),
                )
            }
            2 => {
                // Dense 3D crossline-major grid with either default or explicit chunks.
                let n_il = rng.range_incl(2, 5);
                let n_xl = rng.range_incl(2, 5);
                let ns = rng.range_incl(3, 16);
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
                let use_default = rng.next_bool();
                let opts = if use_default {
                    let max_bytes = (n_il * n_xl * ns * format.width() * 2) as u64;
                    ZarrOptions {
                        chunks: None,
                        target_chunk_bytes: rng.range_u64_incl(1, max_bytes),
                        depth,
                    }
                } else {
                    ZarrOptions {
                        chunks: Some(vec![
                            rng.range_incl(1, n_il + 1) as u64,
                            rng.range_incl(1, n_xl + 1) as u64,
                            rng.range_incl(1, ns + 1) as u64,
                        ]),
                        depth,
                        ..ZarrOptions::default()
                    }
                };
                (
                    build_segy_be(format, ns, &traces),
                    opts,
                    GeometryKind::CrosslineMajor,
                    use_default,
                    Vec::new(),
                )
            }
            _ => {
                // 2D unstructured (trace, time|depth) file.
                let n_traces = rng.range_incl(2, 16);
                let ns = rng.range_incl(3, 20);
                let traces: Vec<TraceData> = (0..n_traces)
                    .map(|_| TraceData {
                        inline: 0,
                        crossline: 0,
                        raw_samples: random_samples_be(&mut rng, format, ns),
                    })
                    .collect();
                let opts = if rng.next_bool() {
                    ZarrOptions {
                        chunks: None,
                        target_chunk_bytes: rng.range_u64_incl(1, 4096),
                        depth,
                    }
                } else {
                    ZarrOptions {
                        chunks: Some(vec![
                            rng.range_incl(1, n_traces + 1) as u64,
                            rng.range_incl(1, ns + 1) as u64,
                        ]),
                        depth,
                        ..ZarrOptions::default()
                    }
                };
                (
                    build_segy_be(format, ns, &traces),
                    opts,
                    GeometryKind::Unstructured,
                    false,
                    Vec::new(),
                )
            }
        };

        let raw = Arc::new(bytes);
        let len = raw.len() as u64;
        let file = File::from_reader(MemReader(raw), len, &OpenOptions::default()).unwrap();
        assert_eq!(
            file.geometry().kind,
            expected_kind,
            "unexpected geometry kind: seed={SEED:#x} trial={trial} mode={mode}"
        );

        let exported = export(&file, &DirSink::new(&root), &opts).unwrap();
        let vertical = if depth { "depth" } else { "time" };
        assert_eq!(
            exported.dims.last().map(String::as_str),
            Some(vertical),
            "vertical dim mismatch: seed={SEED:#x} trial={trial}"
        );
        assert_eq!(
            file.format().numpy_dtype(),
            exported.data_type,
            "dtype mismatch: seed={SEED:#x} trial={trial}"
        );

        let total_chunks: u64 = exported
            .shape
            .iter()
            .zip(&exported.chunks)
            .map(|(s, c)| s.div_ceil(*c))
            .product();
        assert_eq!(
            exported.chunks_written + exported.chunks_missing,
            total_chunks,
            "chunk count accounting mismatch: seed={SEED:#x} trial={trial}"
        );

        if check_disk_order {
            let ns = u64::from(file.layout().n_samples);
            assert_eq!(
                exported.chunks[2], ns,
                "default chunks must keep whole traces: seed={SEED:#x} trial={trial}"
            );
            match expected_kind {
                GeometryKind::InlineMajor if exported.chunks[1] < exported.shape[1] => {
                    assert_eq!(
                        exported.chunks[0], 1,
                        "inline-major default chunking grew inline before crossline filled: \
                         seed={SEED:#x} trial={trial} shape={:?} chunks={:?}",
                        exported.shape, exported.chunks
                    );
                }
                GeometryKind::CrosslineMajor if exported.chunks[0] < exported.shape[0] => {
                    assert_eq!(
                        exported.chunks[1], 1,
                        "crossline-major default chunking grew crossline before inline filled: \
                         seed={SEED:#x} trial={trial} shape={:?} chunks={:?}",
                        exported.shape, exported.chunks
                    );
                }
                _ => {}
            }
        }

        let data_arr = ZarrArray::open(&root, "data").unwrap();
        let mask_arr = ZarrArray::open(&root, "trace_mask").unwrap();
        let all_data = data_arr.read_all().unwrap();
        let all_mask = mask_arr.read_all().unwrap();

        let ns = file.layout().n_samples as usize;
        let trace_bytes = ns * data_arr.itemsize();
        let n_traces = file.layout().n_traces as usize;
        let (cells, il_xl_pos) = if data_arr.dimension_names[0] == "trace" {
            ((0..n_traces).collect(), None)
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
            let nxl = data_arr.shape[1] as usize;
            let mapped: Vec<usize> = (0..n_traces)
                .map(|t| {
                    let i = il_pos[&i64::from(file.inline()[t])];
                    let x = xl_pos[&i64::from(file.crossline()[t])];
                    i * nxl + x
                })
                .collect();
            (mapped, Some((il_pos, xl_pos)))
        };

        if !sparse_holes.is_empty() {
            let t_chunks = exported.shape[2].div_ceil(exported.chunks[2]);
            let want_missing = sparse_holes.len() as u64 * t_chunks;
            assert!(
                exported.chunks_missing > 0,
                "sparse grid with empty chunks must report chunks_missing > 0: \
                 seed={SEED:#x} trial={trial}"
            );
            assert_eq!(
                exported.chunks_missing, want_missing,
                "sparse chunks_missing count mismatch: seed={SEED:#x} trial={trial}"
            );
            let (il_pos, xl_pos) = il_xl_pos
                .as_ref()
                .expect("sparse grid has inline/crossline");
            let (hole_il, hole_xl) = sparse_holes[0];
            let hi = il_pos[&hole_il] as u64;
            let hx = xl_pos[&hole_xl] as u64;
            assert!(
                !root.join(format!("data/c/{hi}/{hx}/0")).exists(),
                "empty chunk file should not be written: seed={SEED:#x} trial={trial}"
            );
            let filled = data_arr.read_chunk(&[hi, hx, 0]).unwrap();
            assert!(
                filled.iter().all(|&b| b == 0),
                "missing chunk must read back as zero fill: seed={SEED:#x} trial={trial}"
            );
        } else {
            assert_eq!(
                exported.chunks_missing, 0,
                "dense grid must have zero missing chunks: seed={SEED:#x} trial={trial}"
            );
        }

        let mut seen = vec![false; all_mask.len()];
        for (t, &cell) in cells.iter().enumerate() {
            let want = samples_le_bytes(&file.decode(t, 1).unwrap());
            assert_eq!(
                &all_data[cell * trace_bytes..(cell + 1) * trace_bytes],
                &want[..],
                "live cell sample mismatch: seed={SEED:#x} trial={trial} mode={mode} \
                 format={format:?} trace={t} cell={cell}"
            );
            assert_eq!(
                all_mask[cell], 1,
                "live cell trace_mask must be true: seed={SEED:#x} trial={trial} cell={cell}"
            );
            seen[cell] = true;
        }
        for (cell, &is_live) in seen.iter().enumerate() {
            if !is_live {
                assert_eq!(
                    all_mask[cell], 0,
                    "missing cell trace_mask must be false: seed={SEED:#x} trial={trial} \
                     cell={cell}"
                );
                assert!(
                    all_data[cell * trace_bytes..(cell + 1) * trace_bytes]
                        .iter()
                        .all(|&b| b == 0),
                    "missing cell data must be zero-filled: seed={SEED:#x} trial={trial} \
                     cell={cell}"
                );
            }
        }

        let _ = std::fs::remove_dir_all(&root);
    }
}
