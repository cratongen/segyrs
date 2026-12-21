use std::fs::File as FsFile;
use std::io::{self, ErrorKind};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use memmap2::Mmap;
use rayon::prelude::*;

use crate::endian::{self, Endian};
use crate::error::{Error, Result};
use crate::geometry::{self, Geometry, Key, Regular, TraceIndex};
use crate::header::{ColumnValues, HeaderColumns, HeaderDtype, HeaderSpec};
use crate::index_cache::IndexCache;
use crate::sample::{self, Gain, SampleFormat, Samples};
use crate::text::{self, TextHeader};

pub(crate) const TEXT_BYTES: u64 = 3200;
pub(crate) const BIN_BYTES: u64 = 400;
pub(crate) const TRACE_HEADER: u64 = 240;
const HEAD_BYTES: usize = (TEXT_BYTES + BIN_BYTES) as usize;

fn io_err(kind: ErrorKind, msg: impl Into<String>) -> Error {
    Error::Io(io::Error::new(kind, msg.into()))
}

/// Random access to a SEG-Y byte source. Callers do not map the file themselves.
pub trait ReadAt: Send + Sync {
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<()>;

    /// The whole source as one slice, when it is already in memory or mapped.
    ///
    /// Decoders read straight from this slice and skip the copy into a scratch
    /// buffer. `None` (the default) makes every read go through `read_at`.
    fn as_bytes(&self) -> Option<&[u8]> {
        None
    }

    /// Hint that these byte ranges are read next. A remote reader fetches them
    /// coalesced and in parallel. The default ignores the hint.
    fn prefetch(&self, _ranges: &[std::ops::Range<u64>]) -> Result<()> {
        Ok(())
    }

    /// How the next reads will walk the source. A mapped file passes it to
    /// `madvise`. The default ignores it.
    fn access_hint(&self, _hint: AccessHint) {}

    /// The bytes in `range` are not read again soon. A mapped file drops their
    /// pages from this process's resident set; the next read maps them back
    /// from the page cache. The default ignores it.
    fn release(&self, _range: std::ops::Range<u64>) {}
}

/// Read pattern announced through [`ReadAt::access_hint`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AccessHint {
    /// Scattered reads: no readahead. A mapped [`File`] is left on this
    /// between operations.
    Random,
    /// The kernel default readahead, for work that walks a large part of the
    /// file in order. [`File::readahead`] turns it on.
    Normal,
}

/// How much of the trace headers [`File`] reads while opening.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Scan {
    /// A mapped or in-memory file with more than a few thousand traces whose
    /// first, last, and sampled headers fit a regular grid opens on that grid,
    /// marked assumed. Every trace a read touches is checked against it, and
    /// any operation that reads every header checks them all. Otherwise, the
    /// full scan.
    #[default]
    Auto,
    /// Read every trace header at open and infer the geometry from them.
    Full,
}

/// Scan policy and the optional index sidecar for [`File::open_scan`].
#[derive(Clone, Debug, Default)]
pub struct ScanOptions {
    pub scan: Scan,
    /// Directory for header-index sidecars. When set, a full scan stores the
    /// scanned columns there and a later open of the unchanged file loads
    /// them instead of reading every header. `None` writes nothing.
    pub index_cache: Option<PathBuf>,
}

/// Where the open-time geometry came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GeometrySource {
    /// Every trace header was read.
    Scan,
    /// A regular grid predicted from sampled headers. See [`Scan::Auto`].
    Assumed,
    /// Columns loaded from a valid index sidecar.
    IndexCache,
}

impl GeometrySource {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Scan => "scan",
            Self::Assumed => "assumed",
            Self::IndexCache => "index_cache",
        }
    }
}

macro_rules! forward_read_at {
    ($($wrapper:ident),*) => {$(
        impl<T: ReadAt + ?Sized> ReadAt for $wrapper<T> {
            fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
                (**self).read_at(offset, buf)
            }

            fn prefetch(&self, ranges: &[std::ops::Range<u64>]) -> Result<()> {
                (**self).prefetch(ranges)
            }

            fn as_bytes(&self) -> Option<&[u8]> {
                (**self).as_bytes()
            }

            fn access_hint(&self, hint: AccessHint) {
                (**self).access_hint(hint)
            }

            fn release(&self, range: std::ops::Range<u64>) {
                (**self).release(range)
            }
        }
    )*};
}

forward_read_at!(Box, Arc);

/// Mapped file, or a buffer filled with positional reads when mapping is refused.
pub struct Storage {
    kind: StorageKind,
}

enum StorageKind {
    Map(Mmap),
    Mem(Vec<u8>),
}

impl Storage {
    pub(crate) fn open(path: &Path) -> Result<Self> {
        let file = open_file(path)?;
        match map_file(&file) {
            Ok(map) => Ok(Self {
                kind: StorageKind::Map(map),
            }),
            Err(_) => {
                let len = file.metadata()?.len();
                let size = usize::try_from(len).map_err(|_| {
                    io_err(
                        ErrorKind::InvalidData,
                        "file is larger than this process can address",
                    )
                })?;
                let mut data = vec![0u8; size];
                crate::pio::FileExt::read_exact_at(&file, &mut data, 0)?;
                Ok(Self {
                    kind: StorageKind::Mem(data),
                })
            }
        }
    }

    pub(crate) fn byte_len(&self) -> u64 {
        self.as_slice().len() as u64
    }

    pub(crate) fn as_slice(&self) -> &[u8] {
        match &self.kind {
            StorageKind::Map(map) => map,
            StorageKind::Mem(data) => data,
        }
    }
}

/// Opens `path` for reading. A directory is refused as one on every system:
/// Windows fails the open itself with "access is denied".
pub(crate) fn open_file(path: &Path) -> Result<FsFile> {
    let named = Error::path("open", path);
    if path.is_dir() {
        return Err(named(is_a_directory()));
    }
    FsFile::open(path).map_err(named)
}

pub(crate) fn is_a_directory() -> io::Error {
    #[cfg(unix)]
    return io::Error::from_raw_os_error(libc::EISDIR);
    #[cfg(not(unix))]
    io::Error::from(ErrorKind::IsADirectory)
}

fn map_file(file: &FsFile) -> std::io::Result<Mmap> {
    // SAFETY: the file is opened read-only and this process does not write it.
    // The map is a private read-only view of those bytes.
    unsafe { Mmap::map(file) }
}

impl ReadAt for Storage {
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        let data = self.as_slice();
        let start = usize::try_from(offset)
            .map_err(|_| io_err(ErrorKind::InvalidInput, "offset does not fit"))?;
        let end = start
            .checked_add(buf.len())
            .ok_or_else(|| io_err(ErrorKind::InvalidInput, "read range overflows"))?;
        if end > data.len() {
            return Err(io_err(ErrorKind::UnexpectedEof, "read past end of file"));
        }
        buf.copy_from_slice(&data[start..end]);
        Ok(())
    }

    fn as_bytes(&self) -> Option<&[u8]> {
        Some(self.as_slice())
    }

    /// Selections touch scattered traces, so kernel readahead is wasted work
    /// there (performance.md, Decisions); a full header scan walks the file in
    /// order. The advice is a hint: a refusal is ignored.
    fn access_hint(&self, hint: AccessHint) {
        #[cfg(unix)]
        if let StorageKind::Map(map) = &self.kind {
            let advice = match hint {
                AccessHint::Random => memmap2::Advice::Random,
                AccessHint::Normal => memmap2::Advice::Normal,
            };
            let _ = map.advise(advice);
        }
        #[cfg(not(unix))]
        let _ = hint;
    }

    fn release(&self, range: std::ops::Range<u64>) {
        #[cfg(unix)]
        if let StorageKind::Map(map) = &self.kind {
            let len = map.len() as u64;
            let (start, end) = (range.start.min(len), range.end.min(len));
            if start < end {
                // SAFETY: the map is a read-only view of a file this process
                // does not write. MADV_DONTNEED only unmaps its pages; the next
                // access maps the same file bytes back, so no slice into the
                // map ever sees different contents.
                let _ = unsafe {
                    map.unchecked_advise_range(
                        memmap2::UncheckedAdvice::DontNeed,
                        start as usize,
                        (end - start) as usize,
                    )
                };
            }
        }
        #[cfg(not(unix))]
        let _ = range;
    }
}

/// Overrides applied while opening. `None` keeps the value found in the file.
#[derive(Clone, Debug)]
pub struct OpenOptions {
    pub sample_format: Option<SampleFormat>,
    pub endian: Option<Endian>,
    pub gain: Option<Gain>,
    pub inline_byte: u16,
    pub crossline_byte: u16,
    pub offset_byte: u16,
}

impl Default for OpenOptions {
    fn default() -> Self {
        Self {
            sample_format: None,
            endian: None,
            gain: None,
            inline_byte: 189,
            crossline_byte: 193,
            offset_byte: 37,
        }
    }
}

/// SEG-Y revision recorded in binary-header bytes 3501 and 3502.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Revision {
    Rev0,
    Rev1,
    Rev20,
    Rev21,
}

impl Revision {
    pub fn from_bytes(major: u8, minor: u8) -> Self {
        match (major, minor) {
            (0, _) => Self::Rev0,
            (1, _) => Self::Rev1,
            (2, 0) => Self::Rev20,
            (2, _) => Self::Rev21,
            _ => Self::Rev21,
        }
    }

    pub fn major(self) -> u8 {
        match self {
            Self::Rev0 => 0,
            Self::Rev1 => 1,
            Self::Rev20 | Self::Rev21 => 2,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Rev0 => "0",
            Self::Rev1 => "1",
            Self::Rev20 => "2.0",
            Self::Rev21 => "2.1",
        }
    }
}

/// Sizes and coding discovered from the headers. Sample bytes are not part of this.
#[derive(Clone, Debug)]
pub struct Layout {
    pub revision: Revision,
    pub sample_format: SampleFormat,
    pub source_endian: Endian,
    pub n_traces: u64,
    pub n_samples: u32,
    pub sample_interval_us: u32,
    pub extended_textual_blocks: u16,
    pub extra_trace_header_blocks: u16,
    pub data_start: u64,
    /// Sample-format code stored in the binary header, before an override.
    pub binary_format_code: u16,
    /// Binary-header measurement system: 1 meters, 2 feet, 0 absent.
    pub measurement_system: u16,
}

impl Layout {
    pub(crate) fn header_len(&self) -> usize {
        (1 + usize::from(self.extra_trace_header_blocks)) * TRACE_HEADER as usize
    }

    pub(crate) fn stride(&self) -> u64 {
        self.header_len() as u64 + u64::from(self.n_samples) * self.sample_format.width() as u64
    }

    pub(crate) fn trace_offset(&self, trace: u64) -> u64 {
        self.data_start + trace * self.stride()
    }
}

/// One decoded trace, or a group when `decode` is asked for several.
#[derive(Clone, Debug)]
pub struct TracePart {
    pub index: u64,
    pub samples: Samples,
}

macro_rules! trace_cols {
    ($($field:ident: $ty:ty),* $(,)?) => {
        #[derive(Clone, Debug)]
        pub(crate) struct TraceCols {
            $(pub(crate) $field: Vec<$ty>,)*
        }

        impl TraceCols {
            fn zeroed(n: usize) -> Self {
                Self {
                    $($field: vec![0 as $ty; n],)*
                }
            }
        }
    };
}

trace_cols!(
    inline: i32,
    crossline: i32,
    offset: i32,
    scalco: i16,
    cdp_x: i32,
    cdp_y: i32,
    source_x: i32,
    source_y: i32,
    group_x: i32,
    group_y: i32,
    trace_id: i16,
    declared_ns: u32,
);

/// Everything the header scan needs, kept so the scan can run after open.
#[derive(Clone, Copy, Debug)]
struct ScanPlan {
    data_start: u64,
    stride: u64,
    header_blocks: u32,
    ns: u32,
    ntraces: usize,
    endian: Endian,
    major: u8,
    /// 1-based inline, crossline, and offset bytes.
    keys: [u16; 3],
    /// Binary header says every trace has `ns` samples (bytes 3503-3504 == 1).
    fixed: bool,
}

impl ScanPlan {
    fn header_len(&self) -> usize {
        (u64::from(self.header_blocks) * TRACE_HEADER) as usize
    }

    /// The key words and the declared sample count of trace `t`.
    fn words<R: ReadAt + ?Sized>(&self, reader: &R, t: usize) -> Result<(Key, u32)> {
        let off = self.data_start + t as u64 * self.stride;
        with_header(reader, off, self.header_len(), |header| {
            let key = self.keys.map(|b| field_i32(header, self.endian, b));
            let ns = declared_ns(header, self.endian, self.header_blocks, self.ns, self.major);
            (key, ns)
        })
    }
}

/// The first trace that broke the assumed grid.
#[derive(Clone, Copy, Debug)]
enum Broken {
    Key {
        trace: u64,
        expected: Key,
        found: Key,
    },
    Samples {
        trace: u64,
        binary_ns: u32,
        trace_ns: u32,
    },
}

impl Broken {
    fn error(self) -> Error {
        match self {
            Self::Key {
                trace,
                expected,
                found,
            } => Error::GeometryAssumption {
                trace,
                expected: (expected[0], expected[1], expected[2]),
                found: (found[0], found[1], found[2]),
            },
            Self::Samples {
                trace,
                binary_ns,
                trace_ns,
            } => Error::NonUniformTraceLength {
                trace,
                binary_ns,
                trace_ns,
            },
        }
    }
}

/// Fewest traces for the assumed-grid open. A smaller file is scanned in full,
/// which costs little.
const FAST_MIN_TRACES: usize = 4096;
/// Headers sampled across the file before a grid is assumed, beyond the few
/// dozen the grid search reads.
const FAST_SAMPLES: usize = 1024;

/// A SEG-Y file opened for reading.
///
/// `File::open` maps the path when the operating system allows it and otherwise
/// fills a buffer with positional reads. Header bytes are read during open.
/// Sample bytes stay unread until `decode`, `par_traces`, or `sample_bytes`.
///
/// On the default [`Scan::Auto`] a large regular file opens from a sample of
/// its headers ([`GeometrySource::Assumed`]). The header columns (`inline()`,
/// `cdp_x()`, ...) are then scanned on first use, every read checks the keys
/// of the traces it touches, and [`File::verify_geometry`] checks them all.
pub struct File<R: ReadAt = Storage> {
    reader: R,
    path: PathBuf,
    gain: Option<Gain>,
    text_blocks: Vec<TextHeader>,
    binary_header: Vec<u8>,
    geometry: Geometry,
    source: GeometrySource,
    plan: ScanPlan,
    assumed: Option<Regular>,
    /// Outcome of checking every header against `assumed`: `None` is a match.
    verified: OnceLock<Option<Broken>>,
    cols: OnceLock<TraceCols>,
    layout: Layout,
    trace_index: OnceLock<TraceIndex>,
    samples_read: AtomicU64,
    /// Live [`Readahead`] guards. The advice changes under this lock.
    readahead: Mutex<usize>,
}

/// Kernel readahead on a [`File`] while this guard lives. See [`File::readahead`].
#[must_use = "readahead lasts only while the guard is alive"]
pub struct Readahead<'a, R: ReadAt> {
    file: Option<&'a File<R>>,
}

impl<R: ReadAt> Drop for Readahead<'_, R> {
    fn drop(&mut self) {
        if let Some(file) = self.file {
            let mut live = file.readahead.lock().unwrap_or_else(|e| e.into_inner());
            *live -= 1;
            if *live == 0 {
                file.reader.access_hint(AccessHint::Random);
            }
        }
    }
}

impl File<Storage> {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_with(path, &OpenOptions::default())
    }

    pub fn open_with(path: impl AsRef<Path>, options: &OpenOptions) -> Result<Self> {
        Self::open_scan(path, options, &ScanOptions::default())
    }

    /// [`File::open_with`] with a scan policy and an optional index sidecar.
    pub fn open_scan(
        path: impl AsRef<Path>,
        options: &OpenOptions,
        scan: &ScanOptions,
    ) -> Result<Self> {
        let path = path.as_ref();
        let storage = Storage::open(path)?;
        let len = storage.byte_len();
        let cache = match &scan.index_cache {
            Some(dir) => IndexCache::for_file(dir, path, len),
            None => None,
        };
        let mut file = File::open_inner(storage, len, options, scan.scan, cache.as_ref())?;
        file.path = path.to_path_buf();
        Ok(file)
    }
}

impl<R: ReadAt> File<R> {
    pub fn from_reader(reader: R, len: u64, options: &OpenOptions) -> Result<Self> {
        Self::open_inner(reader, len, options, Scan::Auto, None)
    }

    /// [`File::from_reader`] with a scan policy. [`Scan::Auto`] scans in full
    /// when the reader is not mapped or in memory.
    pub fn from_reader_scan(
        reader: R,
        len: u64,
        options: &OpenOptions,
        scan: Scan,
    ) -> Result<Self> {
        Self::open_inner(reader, len, options, scan, None)
    }

    fn open_inner(
        reader: R,
        len: u64,
        options: &OpenOptions,
        scan: Scan,
        cache: Option<&IndexCache>,
    ) -> Result<Self> {
        let mut first = [0u8; TRACE_HEADER as usize];
        let n_first = usize::try_from(len).map_or(first.len(), |l| l.min(first.len()));
        reader.read_at(0, &mut first[..n_first])?;
        Self::open_segy(reader, len, options, scan, cache).map_err(|err| match err {
            Error::Truncated { .. }
            | Error::UnknownFormat(_)
            | Error::SampleCountMismatch { .. }
            | Error::NonUniformTraceLength { .. }
            | Error::EndianMismatch { .. } => match seismic_unix(&first[..n_first], len) {
                Some(why) => Error::NotSegy(why),
                None => err,
            },
            other => other,
        })
    }

    fn open_segy(
        reader: R,
        len: u64,
        options: &OpenOptions,
        scan: Scan,
        cache: Option<&IndexCache>,
    ) -> Result<Self> {
        let (head, parsed) = parse_head(&reader, len, options)?;
        let format = parsed.layout.sample_format;
        let text_blocks = read_text(&reader, &head, parsed.n_ext)?;
        let plan = ScanPlan {
            data_start: parsed.layout.data_start,
            stride: parsed.layout.stride(),
            header_blocks: parsed.header_blocks,
            ns: parsed.layout.n_samples,
            ntraces: parsed.layout.n_traces as usize,
            endian: parsed.layout.source_endian,
            major: parsed.major,
            keys: [
                options.inline_byte,
                options.crossline_byte,
                options.offset_byte,
            ],
            fixed: parsed.fixed,
        };
        let assumed = if scan == Scan::Auto
            && plan.ntraces > FAST_MIN_TRACES
            && reader.as_bytes().is_some()
        {
            reader.access_hint(AccessHint::Random);
            assume_grid(&reader, &plan)?
        } else {
            None
        };
        let cols = OnceLock::new();
        let (geometry, source) = match assumed {
            Some(grid) => (
                grid.geometry(
                    options.inline_byte,
                    options.crossline_byte,
                    options.offset_byte,
                ),
                GeometrySource::Assumed,
            ),
            None => {
                let fp = cache
                    .map(|_| fingerprint(&reader, &plan, format))
                    .transpose()?;
                let loaded = cache
                    .zip(fp)
                    .filter(|_| scan == Scan::Auto)
                    .and_then(|(c, fp)| c.load(fp, plan.ntraces));
                let source = if loaded.is_some() {
                    GeometrySource::IndexCache
                } else {
                    GeometrySource::Scan
                };
                let scanned = match loaded {
                    Some(c) => c,
                    None => {
                        reader.access_hint(AccessHint::Normal);
                        let c = read_columns(&reader, &plan)?;
                        check_declared_ns(&c, &plan)?;
                        c
                    }
                };
                let geometry = geometry_from(&scanned, options, plan.ntraces)?;
                if let (Some(c), Some(fp), GeometrySource::Scan) = (cache, fp, source) {
                    c.store(fp, &scanned);
                }
                let _ = cols.set(scanned);
                (geometry, source)
            }
        };
        reader.access_hint(AccessHint::Random);

        Ok(Self {
            reader,
            path: PathBuf::new(),
            gain: options.gain,
            text_blocks,
            binary_header: parsed.binary_header.to_vec(),
            geometry,
            source,
            plan,
            assumed,
            verified: OnceLock::new(),
            cols,
            layout: parsed.layout,
            trace_index: OnceLock::new(),
            samples_read: AtomicU64::new(0),
            readahead: Mutex::new(0),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    pub fn textual_header(&self) -> &[TextHeader] {
        &self.text_blocks
    }

    pub fn binary_header_bytes(&self) -> &[u8] {
        &self.binary_header
    }

    pub fn geometry(&self) -> &Geometry {
        &self.geometry
    }

    /// Where [`File::geometry`] came from. It does not change after open.
    pub fn geometry_source(&self) -> GeometrySource {
        self.source
    }

    /// True while the geometry is a regular grid predicted from sampled
    /// headers and not yet checked against every header.
    pub fn geometry_assumed(&self) -> bool {
        self.assumed.is_some() && !matches!(self.verified.get(), Some(None))
    }

    /// Kernel readahead on the mapped file until the guard drops.
    ///
    /// Open leaves the map on random access (`MADV_RANDOM`), so a selection of
    /// scattered traces reads only their pages. Work that walks a large part
    /// of the file in order (a header scan, a whole-cube read, a streaming
    /// operation, a copy) holds this guard for its duration: without
    /// readahead such work is several times slower from a cold cache
    /// (docs/design.md, What open reads).
    ///
    /// Advice belongs to the mapping, not to a thread, and is only a hint.
    /// Guards nest and may live on several threads at once: a count under a
    /// lock switches to readahead with the first guard and back to random
    /// access when the last one drops. While any guard lives, scattered reads
    /// of the same `File` on other threads also get readahead, which costs
    /// extra page reads but never changes a result. A source that is not
    /// mapped ignores the advice.
    pub fn readahead(&self) -> Readahead<'_, R> {
        let mut live = self.readahead.lock().unwrap_or_else(|e| e.into_inner());
        if *live == 0 {
            self.reader.access_hint(AccessHint::Normal);
        }
        *live += 1;
        Readahead { file: Some(self) }
    }

    /// [`File::readahead`] when a read of `traces` traces covers a large part
    /// of the file (at least 1/16 of it, the threshold at which
    /// [`File::verify_traces`] checks every header). Otherwise a guard that
    /// changes nothing.
    pub fn readahead_for(&self, traces: usize) -> Readahead<'_, R> {
        if traces >= self.plan.ntraces / 16 {
            self.readahead()
        } else {
            Readahead { file: None }
        }
    }

    /// Raw primary and extended textual blocks in file order (3200 bytes each).
    pub(crate) fn raw_textual_bytes(&self) -> Result<Vec<u8>> {
        let tb = TEXT_BYTES as usize;
        let mut text = vec![0u8; self.layout.data_start as usize - BIN_BYTES as usize];
        self.reader.read_at(0, &mut text[..tb])?;
        if text.len() > tb {
            self.reader
                .read_at(TEXT_BYTES + BIN_BYTES, &mut text[tb..])?;
        }
        Ok(text)
    }

    /// Check every trace header against the assumed grid, once, in parallel.
    ///
    /// `Ok` when the geometry was scanned, or when every key matches. Otherwise
    /// [`Error::GeometryAssumption`] for the first trace whose key differs, or
    /// [`Error::NonUniformTraceLength`] for one whose sample count differs.
    /// The outcome is kept: later calls do not rescan.
    pub fn verify_geometry(&self) -> Result<()> {
        let Some(grid) = self.assumed else {
            return Ok(());
        };
        let broken = self.verified.get_or_init(|| {
            let c = self.cols();
            if let Some(t) = grid.first_mismatch(&c.inline, &c.crossline, &c.offset) {
                return Some(Broken::Key {
                    trace: t as u64,
                    expected: grid.predict(t),
                    found: [c.inline[t], c.crossline[t], c.offset[t]],
                });
            }
            first_ns_mismatch(c, &self.plan)
        });
        broken.map_or(Ok(()), |b| Err(b.error()))
    }

    /// Check the keys of these traces against the assumed grid. Reads only
    /// their headers, which share pages with the samples a read fetches next.
    /// A list that covers a large part of the file checks every header once.
    pub fn verify_traces(&self, traces: &[u64]) -> Result<()> {
        self.verify_iter(traces.len(), |i| traces[i])
    }

    fn verify_iter(&self, count: usize, trace_at: impl Fn(usize) -> u64 + Sync) -> Result<()> {
        let Some(grid) = self.assumed else {
            return Ok(());
        };
        if let Some(done) = self.verified.get() {
            return done.map_or(Ok(()), |b| Err(b.error()));
        }
        if count >= self.plan.ntraces / 16 {
            return self.verify_geometry();
        }
        let check = |i: usize| -> Result<()> {
            let t = self.check_trace(trace_at(i))?;
            let (found, trace_ns) = self.plan.words(&self.reader, t)?;
            let expected = grid.predict(t);
            if found != expected {
                return Err(Broken::Key {
                    trace: t as u64,
                    expected,
                    found,
                }
                .error());
            }
            if !self.plan.fixed && trace_ns != self.plan.ns {
                return Err(Broken::Samples {
                    trace: t as u64,
                    binary_ns: self.plan.ns,
                    trace_ns,
                }
                .error());
            }
            Ok(())
        };
        if count < 64 {
            (0..count).try_for_each(check)
        } else {
            (0..count)
                .into_par_iter()
                .map(check)
                .find_first(Result::is_err)
                .unwrap_or(Ok(()))
        }
    }

    /// The scanned header columns, read now if open did not read them.
    fn cols(&self) -> &TraceCols {
        self.cols.get_or_init(|| {
            // Only a mapped or in-memory source opens without the scan, and
            // every header of such a source is inside the slice.
            let _ra = self.readahead();
            read_columns(&self.reader, &self.plan).expect("trace headers of a mapped file")
        })
    }

    /// `(inline, crossline)` to file trace numbers. Built on first use, in parallel.
    pub fn trace_index(&self) -> &TraceIndex {
        self.trace_index.get_or_init(|| {
            let c = self.cols();
            TraceIndex::build(&c.inline, &c.crossline)
        })
    }

    /// How many times sample bytes have been read. Open leaves this at zero.
    pub fn samples_read(&self) -> u64 {
        self.samples_read.load(Ordering::Relaxed)
    }

    pub fn endian(&self) -> Endian {
        self.layout.source_endian
    }

    pub fn format(&self) -> SampleFormat {
        self.layout.sample_format
    }

    pub fn gain(&self) -> Option<Gain> {
        self.gain
    }

    /// The byte source behind this file. Streaming operations and the writer read through it.
    pub fn reader(&self) -> &R {
        &self.reader
    }

    /// The same open file over another byte source, for example a mapped file
    /// as an `Arc<dyn ReadAt>` so local and remote files share one type.
    /// Nothing is re-read: `f` must return a source with the same bytes.
    pub fn map_reader<S: ReadAt>(self, f: impl FnOnce(R) -> S) -> File<S> {
        File {
            reader: f(self.reader),
            path: self.path,
            gain: self.gain,
            text_blocks: self.text_blocks,
            binary_header: self.binary_header,
            geometry: self.geometry,
            source: self.source,
            plan: self.plan,
            assumed: self.assumed,
            verified: self.verified,
            cols: self.cols,
            layout: self.layout,
            trace_index: self.trace_index,
            samples_read: self.samples_read,
            readahead: self.readahead,
        }
    }

    /// Record where the bytes came from, such as an object-store URL. `path()`
    /// returns it. `File::open` sets it already.
    pub fn with_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.path = path.into();
        self
    }

    pub fn stride(&self) -> u64 {
        self.plan.stride
    }

    /// On-disk standard trace header, file byte order.
    pub fn header_bytes(&self, trace: u64) -> Result<Vec<u8>> {
        let trace = self.check_trace(trace)?;
        let mut buf = vec![0u8; TRACE_HEADER as usize];
        self.reader
            .read_at(self.layout.trace_offset(trace as u64), &mut buf)?;
        Ok(buf)
    }

    /// On-disk sample bytes for one trace, file byte order.
    pub fn sample_bytes(&self, trace: u64) -> Result<Vec<u8>> {
        self.verify_traces(&[trace])?;
        let trace = self.check_trace(trace)?;
        let mut buf = vec![0u8; self.layout.n_samples as usize * self.format().width()];
        if buf.is_empty() {
            return Ok(buf);
        }
        self.samples_read.fetch_add(1, Ordering::Relaxed);
        self.reader.read_at(self.sample_offset(trace), &mut buf)?;
        Ok(buf)
    }

    /// Decode traces by file index. Indices may be sparse. Order follows `indices`.
    pub fn decode_indices(&self, indices: &[u32]) -> Result<Samples> {
        self.decode_window(
            indices.len(),
            |i| u64::from(indices[i]),
            0,
            self.layout.n_samples as usize,
        )
    }

    /// Decode samples `start..stop` of each listed trace into one buffer.
    ///
    /// The result is `traces.len() * (stop - start)` values, trace-major, in the
    /// order of `traces`. Only those sample bytes are read. Traces are decoded in
    /// parallel straight into the output, with no per-trace allocation when the
    /// source is mapped. `samples_read` counts one per trace.
    pub fn read_window(&self, traces: &[u64], start: usize, stop: usize) -> Result<Samples> {
        self.decode_window(traces.len(), |i| traces[i], start, stop)
    }

    pub fn decode(&self, start: usize, count: usize) -> Result<Samples> {
        let end = start
            .checked_add(count)
            .ok_or_else(|| range_error(start, count))?;
        if end > self.plan.ntraces {
            return Err(range_error(start, count));
        }
        self.decode_window(
            count,
            |i| (start + i) as u64,
            0,
            self.layout.n_samples as usize,
        )
    }

    pub fn par_traces(&self) -> Result<Vec<TracePart>> {
        let _ra = self.readahead();
        self.verify_geometry()?;
        let ns = self.layout.n_samples as usize;
        (0..self.plan.ntraces)
            .into_par_iter()
            .map(|i| {
                Ok(TracePart {
                    index: i as u64,
                    samples: self.decode_window(1, |_| i as u64, 0, ns)?,
                })
            })
            .collect()
    }

    fn decode_window(
        &self,
        count: usize,
        trace_at: impl Fn(usize) -> u64 + Sync,
        start: usize,
        stop: usize,
    ) -> Result<Samples> {
        let ns = self.layout.n_samples as usize;
        if start > stop || stop > ns {
            return Err(io_err(
                ErrorKind::InvalidInput,
                format!("sample window {start}..{stop} is outside 0..{ns}"),
            ));
        }
        if count == 0 {
            return Ok(sample::empty_samples(self.format(), 0));
        }
        for i in 0..count {
            self.check_trace(trace_at(i))?;
        }
        let _ra = self.readahead_for(count);
        self.verify_iter(count, &trace_at)?;
        let width = stop - start;
        let total = count
            .checked_mul(width)
            .ok_or_else(|| io_err(ErrorKind::InvalidInput, "selection size overflows"))?;
        let mut out = sample::empty_samples(self.format(), total);
        if total == 0 {
            return Ok(out);
        }
        self.samples_read.fetch_add(count as u64, Ordering::Relaxed);
        let format = self.format();
        let endian = self.endian();
        let gain = self.gain;
        let bpw = format.width();
        let len = width * bpw;
        let pair_odd = endian == Endian::Pair && bpw % 2 == 1;
        let trace_bytes = ns * bpw;
        let rel_lo = start * bpw;
        let rel_hi = stop * bpw;
        let even_lo = rel_lo & !1;
        let even_hi = rel_hi.saturating_add(rel_hi & 1).min(trace_bytes);
        let wide_len = even_hi - even_lo;
        let skip = rel_lo - even_lo;
        let all = self.reader.as_bytes();
        let in_bounds = all.is_some_and(|bytes| {
            if self.plan.ntraces == 0 {
                return true;
            }
            let tail = if pair_odd { even_hi } else { rel_hi } as u64;
            let last_end = self.sample_offset(self.plan.ntraces - 1) + tail;
            usize::try_from(last_end)
                .ok()
                .is_some_and(|e| e <= bytes.len())
        });
        let scratch_len = if pair_odd {
            wide_len
        } else if all.is_none() {
            len
        } else {
            0
        };
        let decode_one =
            |trace: u64, scratch: &mut Vec<u8>, dst: sample::SamplesMut<'_>| -> Result<()> {
                let base = self.sample_offset(trace as usize);
                if pair_odd {
                    let off = base + even_lo as u64;
                    match all {
                        Some(all) if in_bounds => {
                            let lo = off as usize;
                            scratch.copy_from_slice(&all[lo..lo + wide_len]);
                        }
                        Some(all) => {
                            let lo = off as usize;
                            let bytes = all.get(lo..lo + wide_len).ok_or_else(|| {
                                io_err(ErrorKind::UnexpectedEof, "read past end of file")
                            })?;
                            scratch.copy_from_slice(bytes);
                        }
                        None => self.reader.read_at(off, scratch)?,
                    }
                    endian::pair_swap(scratch);
                    sample::decode_into(&scratch[skip..skip + len], format, Endian::Big, gain, dst);
                    return Ok(());
                }
                let off = base + rel_lo as u64;
                match all {
                    Some(all) if in_bounds => {
                        let lo = off as usize;
                        sample::decode_into(&all[lo..lo + len], format, endian, gain, dst);
                    }
                    Some(all) => {
                        let lo = off as usize;
                        let bytes = all.get(lo..lo + len).ok_or_else(|| {
                            io_err(ErrorKind::UnexpectedEof, "read past end of file")
                        })?;
                        sample::decode_into(bytes, format, endian, gain, dst);
                    }
                    None => {
                        self.reader.read_at(off, scratch)?;
                        sample::decode_into(scratch, format, endian, gain, dst);
                    }
                }
                Ok(())
            };
        let sequential = count <= 1 || total.saturating_mul(bpw) < 32_768;
        let min_len = (65_536 / len.max(1)).max(1);
        macro_rules! fill {
            ($($var:ident),*) => {
                if sequential {
                    let mut scratch = vec![0u8; scratch_len];
                    match &mut out {
                        $(Samples::$var(v) => v
                            .chunks_mut(width)
                            .enumerate()
                            .try_for_each(|(i, chunk)| {
                                decode_one(trace_at(i), &mut scratch, sample::SamplesMut::$var(chunk))
                            }),)*
                    }
                } else {
                    match &mut out {
                        $(Samples::$var(v) => v
                            .par_chunks_mut(width)
                            .with_min_len(min_len)
                            .enumerate()
                            .try_for_each_init(
                                || vec![0u8; scratch_len],
                                |scratch, (i, chunk)| {
                                    decode_one(trace_at(i), scratch, sample::SamplesMut::$var(chunk))
                                },
                            ),)*
                    }
                }
            };
        }
        fill!(I8, U8, I16, U16, I32, U32, I64, U64, F32, F64)?;
        Ok(out)
    }

    /// Parallel scan of the requested header fields. One column entry per trace.
    ///
    /// Reading every header also checks an assumed geometry
    /// ([`File::verify_geometry`]), so the columns never sit beside a grid
    /// they contradict.
    pub fn par_header_columns(&self, spec: &HeaderSpec) -> Result<HeaderColumns> {
        let _ra = self.readahead();
        self.verify_geometry()?;
        let header_len = self.plan.header_len() as u64;
        for field in &spec.fields {
            let width = field.dtype.width() as u64;
            if field.byte == 0 || u64::from(field.byte - 1) + width > header_len {
                return Err(io_err(
                    ErrorKind::InvalidInput,
                    format!(
                        "header field byte {} width {} is outside the trace header",
                        field.byte, width
                    ),
                ));
            }
        }
        let n = self.plan.ntraces;
        if spec.fields.is_empty() {
            return HeaderColumns::from_columns(Vec::new(), Vec::new());
        }
        let mut cols: Vec<ColumnValues> = spec
            .fields
            .iter()
            .map(|f| zero_column(f.dtype, n))
            .collect();
        if n == 0 {
            return HeaderColumns::from_columns(spec.fields.clone(), cols);
        }
        let min_off = spec
            .fields
            .iter()
            .map(|f| usize::from(f.byte - 1))
            .min()
            .unwrap();
        let max_end = spec
            .fields
            .iter()
            .map(|f| usize::from(f.byte - 1) + f.dtype.width())
            .max()
            .unwrap();
        let rel_offs: Vec<usize> = spec
            .fields
            .iter()
            .map(|f| usize::from(f.byte - 1) - min_off)
            .collect();
        let scan = HeaderScan {
            data_start: self.layout.data_start,
            stride: self.stride(),
            n,
            min_off,
            read_span: max_end - min_off,
            rel_offs: &rel_offs,
        };
        match self.endian() {
            Endian::Big => scan_header_columns::<ENDIAN_BIG>(&self.reader, &scan, &mut cols)?,
            Endian::Little => scan_header_columns::<ENDIAN_LITTLE>(&self.reader, &scan, &mut cols)?,
            Endian::Pair => scan_header_columns::<ENDIAN_PAIR>(&self.reader, &scan, &mut cols)?,
        }
        HeaderColumns::from_columns(spec.fields.clone(), cols)
    }

    fn sample_offset(&self, trace: usize) -> u64 {
        self.layout.data_start + trace as u64 * self.plan.stride + self.plan.header_len() as u64
    }

    fn check_trace(&self, trace: u64) -> Result<usize> {
        if trace >= self.plan.ntraces as u64 {
            return Err(io_err(
                ErrorKind::InvalidInput,
                format!("trace {trace} is outside 0..{}", self.plan.ntraces),
            ));
        }
        Ok(trace as usize)
    }
}

macro_rules! trace_col_getters {
    ($($name:ident: $ty:ty),* $(,)?) => {
        impl<R: ReadAt> File<R> {
            $(
                pub fn $name(&self) -> &[$ty] {
                    &self.cols().$name
                }
            )*
        }
    };
}

trace_col_getters!(
    inline: i32,
    crossline: i32,
    offset: i32,
    scalco: i16,
    cdp_x: i32,
    cdp_y: i32,
    source_x: i32,
    source_y: i32,
    group_x: i32,
    group_y: i32,
    trace_id: i16,
);

fn range_error(start: usize, count: usize) -> Error {
    let end = start as u128 + count as u128;
    io_err(
        ErrorKind::InvalidInput,
        format!("trace range {start}..{end} is outside the file"),
    )
}

struct Located<'a, R: ReadAt + ?Sized> {
    reader: &'a R,
    head: &'a [u8],
    file_len: u64,
    endian: Endian,
    major: u8,
    data_start: u64,
}

struct Planned {
    header_blocks: u32,
    ns: u32,
    ntraces: usize,
    interval_us: u32,
}

fn plan_traces<R: ReadAt + ?Sized>(loc: &Located<'_, R>, format: SampleFormat) -> Result<Planned> {
    let width = format.width() as u64;
    let interval_us = read_interval(loc.head, loc.endian, loc.major);
    let ns16 = u32::from(endian::u16_at(loc.head, 3220, loc.endian));
    let mut ns_candidates = Vec::new();
    if loc.major >= 2 {
        let extended = endian::u32_at(loc.head, 3268, loc.endian);
        if extended > 0 {
            ns_candidates.push(extended);
        }
    }
    if !ns_candidates.contains(&ns16) {
        ns_candidates.push(ns16);
    }
    let payload = loc.file_len - loc.data_start;
    let first_ns = ns_candidates[0];
    let mut chosen = None;
    let mut last_mismatch = None;
    for binary_ns in ns_candidates {
        match choose_stride(loc, binary_ns, width, payload) {
            Ok(pair) => {
                chosen = Some(pair);
                break;
            }
            Err(err) => last_mismatch = Some(err),
        }
    }
    let Some((header_blocks, ns)) = chosen else {
        if let Some(err) = short_trace(loc, first_ns, width)? {
            return Err(err);
        }
        return Err(last_mismatch.unwrap_or(Error::SampleCountMismatch {
            file_len: loc.file_len,
            expected: loc.data_start,
            remainder: payload,
        }));
    };
    let stride = stride_of(header_blocks, ns, width);
    let ntraces = payload.checked_div(stride).unwrap_or(0) as usize;
    Ok(Planned {
        header_blocks,
        ns,
        ntraces,
        interval_us,
    })
}

/// The file size does not divide into whole traces. Walk the trace headers in
/// file order using each trace's own sample count. When those lengths add up
/// to the file size exactly, name the first trace whose length disagrees with
/// the binary-header stride, with both byte lengths (X-18). Otherwise the
/// per-trace counts do not explain the size, and the caller reports
/// `SampleCountMismatch` (S-25).
fn short_trace<R: ReadAt + ?Sized>(
    loc: &Located<'_, R>,
    binary_ns: u32,
    width: u64,
) -> Result<Option<Error>> {
    let header_blocks = if loc.major >= 2 {
        let extra = endian::u32_at(loc.head, 3506, loc.endian);
        1 + if extra <= 65535 { extra } else { 0 }
    } else {
        1
    };
    let header_len = u64::from(header_blocks) * TRACE_HEADER;
    let stride = stride_of(header_blocks, binary_ns, width);
    let mut word = [0u8; 2];
    let mut off = loc.data_start;
    let mut trace = 0u64;
    let mut first = None;
    while off + header_len <= loc.file_len {
        loc.reader.read_at(off + 114, &mut word)?;
        let declared = u32::from(endian::u16_at(&word, 0, loc.endian));
        let len = if declared == 0 {
            stride
        } else {
            stride_of(header_blocks, declared, width)
        };
        if len != stride && first.is_none() {
            first = Some(Error::TraceLength {
                trace,
                expected: stride,
                got: len,
            });
        }
        off += len;
        trace += 1;
    }
    Ok(if off == loc.file_len { first } else { None })
}

fn geometry_from(cols: &TraceCols, options: &OpenOptions, ntraces: usize) -> Result<Geometry> {
    if let Some((min, max)) = geometry::absurd_box(&cols.inline, &cols.crossline) {
        return Err(Error::Geometry {
            min,
            max,
            n_traces: ntraces as u64,
        });
    }
    // A regular grid is checked in one parallel pass; `infer` hashes every key.
    let (il, xl, off) = (&cols.inline, &cols.crossline, &cols.offset);
    let grid = Regular::detect(ntraces.min(il.len()), |t| {
        Ok::<_, Error>([il[t], xl[t], off[t]])
    })?;
    if let Some(grid) = grid.filter(|g| g.first_mismatch(il, xl, off).is_none()) {
        return Ok(grid.geometry(
            options.inline_byte,
            options.crossline_byte,
            options.offset_byte,
        ));
    }
    let geometry = geometry::infer(
        &cols.inline,
        &cols.crossline,
        &cols.offset,
        options.inline_byte,
        options.crossline_byte,
        options.offset_byte,
    );
    if let Some((inline, crossline, _)) = geometry.duplicate {
        return Err(Error::DuplicateKey { inline, crossline });
    }
    Ok(geometry)
}

fn stride_of(header_blocks: u32, ns: u32, width: u64) -> u64 {
    u64::from(header_blocks) * TRACE_HEADER + u64::from(ns) * width
}

fn choose_endian(head: &[u8], file_len: u64, options: &OpenOptions) -> Result<Endian> {
    let raw_sig = [head[3296], head[3297], head[3298], head[3299]];
    let signature = u32::from_be_bytes(raw_sig);
    let marked = endian::signature(head);
    if let Some(forced) = options.endian {
        if let Some(marked) = marked {
            if marked != forced {
                return Err(Error::EndianMismatch { signature });
            }
        } else if SampleFormat::from_code(endian::u16_at(head, 3224, forced)).is_none() {
            let other = if forced == Endian::Little {
                Endian::Big
            } else {
                Endian::Little
            };
            if SampleFormat::from_code(endian::u16_at(head, 3224, other)).is_some() {
                return Err(Error::EndianMismatch { signature });
            }
        }
        return Ok(forced);
    }
    if let Some(marked) = marked {
        return Ok(marked);
    }
    let big = score(head, file_len, Endian::Big);
    let little = score(head, file_len, Endian::Little);
    if little > big {
        Ok(Endian::Little)
    } else {
        Ok(Endian::Big)
    }
}

fn score(head: &[u8], file_len: u64, endian: Endian) -> i32 {
    let format = SampleFormat::from_code(endian::u16_at(head, 3224, endian));
    let ns = endian::u16_at(head, 3220, endian);
    let dt = endian::u16_at(head, 3216, endian);
    let ntext = endian::i16_at(head, 3504, endian);
    let mut score = if format.is_some() { 8 } else { -20 }
        + i32::from(ns > 0) * 2
        + i32::from(dt > 0)
        + i32::from(head[3500] <= 2)
        + i32::from((-1..64).contains(&i32::from(ntext)));
    if let Some(format) = format.filter(|_| ntext >= 0 && ns > 0) {
        let start = TEXT_BYTES + BIN_BYTES + u64::from(ntext as u16) * TEXT_BYTES;
        let stride = TRACE_HEADER + u64::from(ns) * format.width() as u64;
        if start <= file_len && (file_len - start) % stride == 0 {
            score += 12;
        }
    }
    score
}

fn read_interval(head: &[u8], endian: Endian, major: u8) -> u32 {
    let legacy = u32::from(endian::u16_at(head, 3216, endian));
    if major < 2 {
        return legacy;
    }
    let raw = &head[3272..3280];
    if raw.iter().all(|b| *b == 0) {
        return legacy;
    }
    let extended = endian::f64_at(head, 3272, endian);
    let rounded = extended.round();
    if extended.is_finite() && rounded > 0.0 && rounded <= f64::from(u32::MAX) {
        rounded as u32
    } else {
        legacy
    }
}

/// The number of extended textual blocks and the offset of the first trace.
///
/// A count in bytes 3505-3506 is the number of blocks. A rev 2 first-trace
/// offset (bytes 3521-3528) moves the first trace but never adds blocks, so a
/// wrong offset cannot make open decode the file as text. A count of -1 is
/// ended by the `EndText` stanza, searched one block at a time.
fn locate_text<R: ReadAt + ?Sized>(
    reader: &R,
    head: &[u8],
    file_len: u64,
    endian: Endian,
    major: u8,
) -> Result<(usize, u64)> {
    let ntext = endian::i16_at(head, 3504, endian);
    let first_trace = Some(if major >= 2 {
        endian::u64_at(head, 3520, endian)
    } else {
        0
    })
    .filter(|&off| {
        off >= TEXT_BYTES + BIN_BYTES
            && off <= file_len
            && (off - TEXT_BYTES - BIN_BYTES) % TEXT_BYTES == 0
    });
    if ntext >= 0 {
        let n = ntext as u64;
        let end = TEXT_BYTES + BIN_BYTES + n * TEXT_BYTES;
        if end > file_len {
            return Err(Error::Truncated {
                file_size: file_len,
                need: end,
                context: format!(
                    "for the {n} extended textual headers that binary header bytes 3505-3506 declare"
                ),
            });
        }
        return Ok((
            n as usize,
            first_trace.filter(|&off| off >= end).unwrap_or(end),
        ));
    }
    let limit = first_trace.unwrap_or(file_len);
    let mut buf = vec![0u8; TEXT_BYTES as usize];
    let mut off = TEXT_BYTES + BIN_BYTES;
    let found = loop {
        if off + TEXT_BYTES > limit {
            break false;
        }
        reader.read_at(off, &mut buf)?;
        off += TEXT_BYTES;
        if text::is_end_text(&buf) {
            break true;
        }
    };
    reader.release(TEXT_BYTES + BIN_BYTES..off);
    let blocks = |end: u64| ((end - TEXT_BYTES - BIN_BYTES) / TEXT_BYTES) as usize;
    match (found, first_trace) {
        (true, _) => Ok((blocks(off), first_trace.unwrap_or(off))),
        (false, Some(start)) => Ok((blocks(start), start)),
        (false, None) => Err(Error::Truncated {
            file_size: file_len,
            need: off + TEXT_BYTES,
            context: "to reach the ((SEG: EndText)) stanza that ends the extended textual \
                      headers when binary header bytes 3505-3506 are -1; the file has none"
                .into(),
        }),
    }
}

/// The primary block from `head`, then `n` extended blocks. Called once the
/// trace layout is known to fit the file.
fn read_text<R: ReadAt>(reader: &R, head: &[u8], n: usize) -> Result<Vec<TextHeader>> {
    let mut out = Vec::with_capacity(n + 1);
    out.push(text::decode_block(&head[..TEXT_BYTES as usize]));
    let mut buf = vec![0u8; TEXT_BYTES as usize];
    for i in 0..n as u64 {
        reader.read_at(TEXT_BYTES + BIN_BYTES + i * TEXT_BYTES, &mut buf)?;
        out.push(text::decode_block(&buf));
    }
    Ok(out)
}

/// A Seismic Unix file is trace headers and samples with no file header. Its
/// first trace header's sample count (bytes 115-116) then divides the file
/// into whole float32 traces.
fn seismic_unix(first: &[u8], file_len: u64) -> Option<String> {
    if first.len() < TRACE_HEADER as usize {
        return None;
    }
    [Endian::Little, Endian::Big].into_iter().find_map(|e| {
        let ns = endian::u16_at(first, 114, e);
        let stride = TRACE_HEADER + 4 * u64::from(ns);
        (ns > 0 && file_len % stride == 0).then(|| {
            format!(
                "it looks like Seismic Unix (SU): {} traces of a 240-byte header and {ns} \
                 float32 samples, with no 3600-byte SEG-Y file header; convert it to SEG-Y \
                 first (for example with Seismic Unix segywrite)",
                file_len / stride
            )
        })
    })
}

fn choose_stride<R: ReadAt + ?Sized>(
    loc: &Located<'_, R>,
    binary_ns: u32,
    width: u64,
    payload: u64,
) -> Result<(u32, u32)> {
    let mut candidates = Vec::new();
    if loc.major >= 2 {
        let as_u32 = endian::u32_at(loc.head, 3506, loc.endian);
        let as_u16 = u32::from(endian::u16_at(loc.head, 3506, loc.endian));
        if as_u32 > 0 && as_u32 <= 65535 {
            candidates.push(as_u32);
        }
        if as_u16 > 0 && as_u16 != as_u32 {
            candidates.push(as_u16);
        }
    }
    candidates.push(0);
    candidates.dedup();

    for add0 in candidates {
        let (blocks, ns) = resolve_ns(loc, add0, binary_ns)?;
        let stride = stride_of(blocks, ns, width);
        if stride > 0 && payload % stride == 0 {
            return Ok((blocks, ns));
        }
    }
    let stride = TRACE_HEADER + u64::from(binary_ns) * width;
    let whole = payload.checked_div(stride).unwrap_or(0);
    let remainder = payload.checked_rem(stride).unwrap_or(payload);
    Err(Error::SampleCountMismatch {
        file_len: loc.file_len,
        expected: loc.data_start + whole * stride,
        remainder,
    })
}

fn resolve_ns<R: ReadAt + ?Sized>(
    loc: &Located<'_, R>,
    additional: u32,
    binary_ns: u32,
) -> Result<(u32, u32)> {
    if additional == 0 || loc.major < 2 {
        return Ok((1, binary_ns));
    }
    let need = TRACE_HEADER * u64::from(1 + additional.min(8));
    if loc.data_start + need > loc.file_len {
        return Ok((1 + additional, binary_ns));
    }
    let mut header = vec![0u8; need as usize];
    loc.reader.read_at(loc.data_start, &mut header)?;
    let n16 = endian::u16_at(&header, 114, loc.endian);
    let ext_ns = if header.len() >= 240 + 140 {
        endian::u32_at(&header, 240 + 136, loc.endian)
    } else {
        0
    };
    let mut ns = binary_ns;
    if ext_ns > 0 && (n16 == 0 || n16 == 32767 || binary_ns == 0 || binary_ns >= 32767) {
        ns = ext_ns;
    }
    let nthe = if header.len() >= 240 + 158 {
        endian::u16_at(&header, 240 + 156, loc.endian)
    } else {
        0
    };
    let add = if nthe > 0 {
        u32::from(nthe)
    } else {
        additional
    };
    Ok((1 + add, ns))
}

/// Predict a regular grid from a few dozen headers, then check it against the
/// last trace and [`FAST_SAMPLES`] headers spread over the file. `None` sends
/// the caller to the full scan, which then reports whatever is wrong.
fn assume_grid<R: ReadAt>(reader: &R, plan: &ScanPlan) -> Result<Option<Regular>> {
    let n = plan.ntraces;
    let words = |t: usize| plan.words(reader, t);
    let Some(grid) = Regular::detect(n, |t| words(t).map(|w| w.0))? else {
        return Ok(None);
    };
    if grid.absurd(n) {
        return Ok(None);
    }
    // Half evenly spaced, half from a fixed-seed generator so the probes do
    // not all share one position within a line.
    let mut probes: Vec<usize> = (0..FAST_SAMPLES / 2)
        .map(|i| i * (n - 1) / (FAST_SAMPLES / 2 - 1))
        .collect();
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    for _ in 0..FAST_SAMPLES / 2 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        probes.push((state >> 33) as usize % n);
    }
    probes.push(n - 1);
    let fits = probes.par_iter().try_fold(
        || true,
        |ok, &t| {
            let (key, ns) = words(t)?;
            Ok::<_, Error>(ok && key == grid.predict(t) && (plan.fixed || ns == plan.ns))
        },
    );
    let fits: Vec<bool> = fits.collect::<Result<_>>()?;
    Ok(fits.into_iter().all(|ok| ok).then_some(grid))
}

/// Identity of the bytes the index sidecar summarises: the file head, the
/// first and last trace headers, and the parameters the scan depended on.
fn fingerprint<R: ReadAt>(reader: &R, plan: &ScanPlan, format: SampleFormat) -> Result<u64> {
    let mut hash = crate::index_cache::Fnv::default();
    let mut head = vec![0u8; plan.data_start as usize];
    reader.read_at(0, &mut head)?;
    hash.write(&head);
    let len = plan.header_len();
    for t in [0, plan.ntraces.saturating_sub(1)] {
        if plan.ntraces > 0 {
            let mut header = vec![0u8; len];
            reader.read_at(plan.data_start + t as u64 * plan.stride, &mut header)?;
            hash.write(&header);
        }
    }
    let endian = match plan.endian {
        Endian::Big => 0u8,
        Endian::Little => 1,
        Endian::Pair => 2,
    };
    hash.write(&[endian, plan.major, plan.fixed as u8]);
    for v in plan.keys {
        hash.write(&v.to_le_bytes());
    }
    hash.write(&format.code().to_le_bytes());
    for v in [plan.data_start, plan.stride, plan.ntraces as u64] {
        hash.write(&v.to_le_bytes());
    }
    hash.write(&plan.ns.to_le_bytes());
    hash.write(&plan.header_blocks.to_le_bytes());
    Ok(hash.finish())
}

fn first_ns_mismatch(cols: &TraceCols, plan: &ScanPlan) -> Option<Broken> {
    if plan.fixed {
        return None;
    }
    let t = cols
        .declared_ns
        .par_iter()
        .position_first(|&ns| ns != plan.ns)?;
    Some(Broken::Samples {
        trace: t as u64,
        binary_ns: plan.ns,
        trace_ns: cols.declared_ns[t],
    })
}

fn check_declared_ns(cols: &TraceCols, plan: &ScanPlan) -> Result<()> {
    first_ns_mismatch(cols, plan).map_or(Ok(()), |b| Err(b.error()))
}

fn past_end(what: &str) -> Error {
    io_err(
        ErrorKind::UnexpectedEof,
        format!("{what} extends past the end of file"),
    )
}

fn with_header<R: ReadAt + ?Sized, T>(
    reader: &R,
    off: u64,
    len: usize,
    f: impl FnOnce(&[u8]) -> T,
) -> Result<T> {
    match reader.as_bytes() {
        Some(all) => Ok(f(all
            .get(off as usize..off as usize + len)
            .ok_or_else(|| past_end("trace header"))?)),
        None => {
            let mut buf = vec![0u8; len];
            if len > 0 {
                reader.read_at(off, &mut buf)?;
            }
            Ok(f(&buf))
        }
    }
}

/// Metadata parsed from the file head in O(1), without scanning trace headers.
pub(crate) struct ParsedLayout {
    pub(crate) layout: Layout,
    pub(crate) binary_header: [u8; BIN_BYTES as usize],
    pub(crate) header_blocks: u32,
    pub(crate) major: u8,
    pub(crate) fixed: bool,
    pub(crate) n_ext: usize,
}

fn parse_head<R: ReadAt + ?Sized>(
    reader: &R,
    len: u64,
    options: &OpenOptions,
) -> Result<(Vec<u8>, ParsedLayout)> {
    if len < TEXT_BYTES + BIN_BYTES {
        return Err(Error::Truncated {
            file_size: len,
            need: TEXT_BYTES + BIN_BYTES,
            context: "for the 3200-byte textual and 400-byte binary file header; \
                      the file is cut off or is not SEG-Y"
                .into(),
        });
    }
    let mut head = vec![0u8; HEAD_BYTES];
    reader.read_at(0, &mut head)?;
    let endian = choose_endian(&head, len, options)?;
    let major = head[3500];
    let minor = head[3501];
    let revision = Revision::from_bytes(major, minor);

    let header_code = endian::u16_at(&head, 3224, endian);
    let format = match options.sample_format {
        Some(fmt) => fmt,
        None => SampleFormat::from_code(header_code).ok_or(Error::UnknownFormat(header_code))?,
    };
    let (n_ext, data_start) = locate_text(reader, &head, len, endian, major)?;
    if format == SampleFormat::FixedGain && options.gain.is_none() {
        return Err(Error::Format4NeedsGain);
    }
    let located = Located {
        reader,
        head: &head,
        file_len: len,
        endian,
        major,
        data_start,
    };
    let planned = plan_traces(&located, format)?;
    let fixed = endian::u16_at(&head, 3502, endian) == 1;
    let extended_textual_blocks = n_ext.min(usize::from(u16::MAX)) as u16;
    let layout = Layout {
        revision,
        sample_format: format,
        source_endian: endian,
        n_traces: planned.ntraces as u64,
        n_samples: planned.ns,
        sample_interval_us: planned.interval_us,
        extended_textual_blocks,
        extra_trace_header_blocks: planned
            .header_blocks
            .saturating_sub(1)
            .min(u32::from(u16::MAX)) as u16,
        data_start,
        binary_format_code: header_code,
        measurement_system: endian::u16_at(&head, 3254, endian),
    };
    let mut binary_header = [0u8; BIN_BYTES as usize];
    binary_header.copy_from_slice(&head[TEXT_BYTES as usize..HEAD_BYTES]);
    Ok((
        head,
        ParsedLayout {
            layout,
            binary_header,
            header_blocks: planned.header_blocks,
            major,
            fixed,
            n_ext,
        },
    ))
}

/// Convert structural errors to [`Error::NotSegy`] when the bytes look like Seismic Unix.
pub(crate) fn wrap_seismic_unix<R: ReadAt + ?Sized, T>(
    reader: &R,
    len: u64,
    result: Result<T>,
) -> Result<T> {
    match result {
        Ok(v) => Ok(v),
        Err(err) => match err {
            Error::Truncated { .. }
            | Error::UnknownFormat(_)
            | Error::SampleCountMismatch { .. }
            | Error::NonUniformTraceLength { .. }
            | Error::EndianMismatch { .. } => {
                let mut first = [0u8; TRACE_HEADER as usize];
                let n_first = usize::try_from(len).map_or(first.len(), |l| l.min(first.len()));
                reader.read_at(0, &mut first[..n_first])?;
                match seismic_unix(&first[..n_first], len) {
                    Some(why) => Err(Error::NotSegy(why)),
                    None => Err(err),
                }
            }
            other => Err(other),
        },
    }
}

/// Parse SEG-Y layout and binary header in O(1), without scanning trace headers.
pub(crate) fn parse_layout<R: ReadAt + ?Sized>(
    reader: &R,
    len: u64,
    options: &OpenOptions,
) -> Result<ParsedLayout> {
    let parsed = parse_head(reader, len, options).map(|(_, p)| p);
    wrap_seismic_unix(reader, len, parsed)
}

/// Check per-trace declared sample counts when `!parsed.fixed`, reporting the
/// first mismatching trace deterministically without building `TraceCols`.
pub(crate) fn verify_declared_ns<R: ReadAt + ?Sized>(
    reader: &R,
    len: u64,
    parsed: &ParsedLayout,
) -> Result<()> {
    if parsed.fixed || parsed.layout.n_traces == 0 {
        return Ok(());
    }
    let n = parsed.layout.n_traces as usize;
    let data_start = parsed.layout.data_start;
    let stride = parsed.layout.stride();
    let header_len = parsed.layout.header_len();
    let endian = parsed.layout.source_endian;
    let file_ns = parsed.layout.n_samples;
    let header_blocks = parsed.header_blocks;
    let major = parsed.major;
    let check_ext = major >= 2 && header_blocks > 1 && header_len >= 240 + 140;

    if let Some(all) = reader.as_bytes() {
        let last_end = data_start + (n as u64 - 1) * stride + header_len as u64;
        if usize::try_from(last_end).ok().is_none_or(|e| e > all.len()) {
            return Err(past_end("trace header"));
        }
        let macro_traces = ((16 * 1024 * 1024) / stride.max(1)).max(2048).min(n as u64) as usize;
        for first in (0..n).step_by(macro_traces) {
            let last = (first + macro_traces).min(n);
            let bad = (first..last)
                .into_par_iter()
                .with_min_len(1024)
                .find_first(|&t| {
                    let off = (data_start + t as u64 * stride) as usize;
                    declared_ns(
                        &all[off..off + header_len],
                        endian,
                        header_blocks,
                        file_ns,
                        major,
                    ) != file_ns
                });
            reader.release(data_start + first as u64 * stride..data_start + last as u64 * stride);
            if let Some(t) = bad {
                let off = (data_start + t as u64 * stride) as usize;
                let trace_ns = declared_ns(
                    &all[off..off + header_len],
                    endian,
                    header_blocks,
                    file_ns,
                    major,
                );
                return wrap_seismic_unix(
                    reader,
                    len,
                    Err(Error::NonUniformTraceLength {
                        trace: t as u64,
                        binary_ns: file_ns,
                        trace_ns,
                    }),
                );
            }
        }
        return Ok(());
    }

    if stride <= 16 * 1024 {
        let stride_usize = stride as usize;
        let per_chunk = ((2 * 1024 * 1024) / stride.max(1)).max(1).min(n as u64) as usize;
        let mut buf = Vec::new();
        for first in (0..n).step_by(per_chunk) {
            let count = (n - first).min(per_chunk);
            // Read only through the end of the last trace's header in this chunk.
            let bytes = (count - 1) * stride_usize + header_len;
            buf.resize(bytes, 0);
            reader.read_at(data_start + first as u64 * stride, &mut buf)?;
            let bad = (0..count)
                .into_par_iter()
                .with_min_len(512)
                .find_first(|&i| {
                    let off = i * stride_usize;
                    declared_ns(
                        &buf[off..off + header_len],
                        endian,
                        header_blocks,
                        file_ns,
                        major,
                    ) != file_ns
                });
            if let Some(i) = bad {
                let off = i * stride_usize;
                let trace_ns = declared_ns(
                    &buf[off..off + header_len],
                    endian,
                    header_blocks,
                    file_ns,
                    major,
                );
                return wrap_seismic_unix(
                    reader,
                    len,
                    Err(Error::NonUniformTraceLength {
                        trace: (first + i) as u64,
                        binary_ns: file_ns,
                        trace_ns,
                    }),
                );
            }
        }
        return Ok(());
    }

    let err = (0..n)
        .into_par_iter()
        .map(|t| -> Result<()> {
            let off = data_start + t as u64 * stride;
            let mut w2 = [0u8; 2];
            reader.read_at(off + 114, &mut w2)?;
            let n16 = endian::u16_at(&w2, 0, endian);
            let trace_ns = if check_ext && (n16 == 0 || n16 == 32767) {
                let mut w4 = [0u8; 4];
                reader.read_at(off + 240 + 136, &mut w4)?;
                let ext = endian::u32_at(&w4, 0, endian);
                if ext > 0 {
                    ext
                } else if n16 == 0 {
                    file_ns
                } else {
                    u32::from(n16)
                }
            } else if n16 == 0 {
                file_ns
            } else {
                u32::from(n16)
            };
            if trace_ns != file_ns {
                return Err(Error::NonUniformTraceLength {
                    trace: t as u64,
                    binary_ns: file_ns,
                    trace_ns,
                });
            }
            Ok(())
        })
        .find_first(Result::is_err)
        .unwrap_or(Ok(()));
    wrap_seismic_unix(reader, len, err)
}

const ENDIAN_BIG: u8 = 0;
const ENDIAN_LITTLE: u8 = 1;
const ENDIAN_PAIR: u8 = 2;

#[inline(always)]
fn read_u16_e<const E: u8>(buf: &[u8], off: usize) -> u16 {
    let b = [buf[off], buf[off + 1]];
    match E {
        ENDIAN_BIG => u16::from_be_bytes(b),
        ENDIAN_LITTLE => u16::from_le_bytes(b),
        _ => u16::from_be_bytes([b[1], b[0]]),
    }
}

#[inline(always)]
fn read_i16_e<const E: u8>(buf: &[u8], off: usize) -> i16 {
    read_u16_e::<E>(buf, off) as i16
}

#[inline(always)]
fn read_u32_e<const E: u8>(buf: &[u8], off: usize) -> u32 {
    let b = [buf[off], buf[off + 1], buf[off + 2], buf[off + 3]];
    match E {
        ENDIAN_BIG => u32::from_be_bytes(b),
        ENDIAN_LITTLE => u32::from_le_bytes(b),
        _ => u32::from_be_bytes([b[1], b[0], b[3], b[2]]),
    }
}

#[inline(always)]
fn read_i32_e<const E: u8>(buf: &[u8], off: usize) -> i32 {
    read_u32_e::<E>(buf, off) as i32
}

#[inline(always)]
fn read_u64_e<const E: u8>(buf: &[u8], off: usize) -> u64 {
    let b = [
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ];
    match E {
        ENDIAN_BIG => u64::from_be_bytes(b),
        ENDIAN_LITTLE => u64::from_le_bytes(b),
        _ => u64::from_be_bytes([b[1], b[0], b[3], b[2], b[5], b[4], b[7], b[6]]),
    }
}

#[inline(always)]
fn read_i64_e<const E: u8>(buf: &[u8], off: usize) -> i64 {
    read_u64_e::<E>(buf, off) as i64
}

#[inline(always)]
fn read_f64_e<const E: u8>(buf: &[u8], off: usize) -> f64 {
    f64::from_bits(read_u64_e::<E>(buf, off))
}

fn zero_column(dtype: HeaderDtype, n: usize) -> ColumnValues {
    match dtype {
        HeaderDtype::I8 => ColumnValues::I8(vec![0; n]),
        HeaderDtype::I16 => ColumnValues::I16(vec![0; n]),
        HeaderDtype::I32 => ColumnValues::I32(vec![0; n]),
        HeaderDtype::I64 => ColumnValues::I64(vec![0; n]),
        HeaderDtype::U16 => ColumnValues::U16(vec![0; n]),
        HeaderDtype::U32 => ColumnValues::U32(vec![0; n]),
        HeaderDtype::F64 => ColumnValues::F64(vec![0.0; n]),
    }
}

enum ColumnChunkMut<'a> {
    I8(&'a mut [i8]),
    I16(&'a mut [i16]),
    I32(&'a mut [i32]),
    I64(&'a mut [i64]),
    U16(&'a mut [u16]),
    U32(&'a mut [u32]),
    F64(&'a mut [f64]),
}

struct HeaderScan<'a> {
    data_start: u64,
    stride: u64,
    n: usize,
    min_off: usize,
    read_span: usize,
    rel_offs: &'a [usize],
}

#[inline(always)]
fn extract_header_fields<const E: u8>(
    hdr: &[u8],
    rel_offs: &[usize],
    dst_cols: &mut [ColumnChunkMut<'_>],
    local: usize,
) {
    for (col, &off) in dst_cols.iter_mut().zip(rel_offs) {
        match col {
            ColumnChunkMut::I8(v) => v[local] = hdr[off] as i8,
            ColumnChunkMut::I16(v) => v[local] = read_i16_e::<E>(hdr, off),
            ColumnChunkMut::I32(v) => v[local] = read_i32_e::<E>(hdr, off),
            ColumnChunkMut::I64(v) => v[local] = read_i64_e::<E>(hdr, off),
            ColumnChunkMut::U16(v) => v[local] = read_u16_e::<E>(hdr, off),
            ColumnChunkMut::U32(v) => v[local] = read_u32_e::<E>(hdr, off),
            ColumnChunkMut::F64(v) => v[local] = read_f64_e::<E>(hdr, off),
        }
    }
}

struct HeaderBlock<'a> {
    base: usize,
    count: usize,
    cols: Vec<ColumnChunkMut<'a>>,
}

fn scan_header_columns<const E: u8>(
    reader: &impl ReadAt,
    scan: &HeaderScan<'_>,
    cols: &mut [ColumnValues],
) -> Result<()> {
    const BLOCK: usize = 2048;
    let all = reader.as_bytes();
    if let Some(all) = all {
        let last_end = scan.data_start
            + (scan.n as u64 - 1) * scan.stride
            + (scan.min_off + scan.read_span) as u64;
        if usize::try_from(last_end).ok().is_none_or(|e| e > all.len()) {
            return Err(past_end("header field"));
        }
    }
    let n_fields = cols.len();
    let macro_traces = ((16 * 1024 * 1024) / scan.stride.max(1))
        .max(BLOCK as u64)
        .min(scan.n as u64) as usize;
    for macro_start in (0..scan.n).step_by(macro_traces) {
        let macro_end = (macro_start + macro_traces).min(scan.n);
        let macro_len = macro_end - macro_start;
        let num_blocks = macro_len.div_ceil(BLOCK);
        let mut blocks: Vec<HeaderBlock<'_>> = (0..num_blocks)
            .map(|b| {
                let base = macro_start + b * BLOCK;
                let count = (macro_end - base).min(BLOCK);
                HeaderBlock {
                    base,
                    count,
                    cols: Vec::with_capacity(n_fields),
                }
            })
            .collect();
        macro_rules! split_col {
            ($col:expr, $($var:ident),*) => {
                match $col {
                    $(ColumnValues::$var(v) => {
                        for (b, slice) in v[macro_start..macro_end].chunks_mut(BLOCK).enumerate() {
                            blocks[b].cols.push(ColumnChunkMut::$var(slice));
                        }
                    })*
                }
            };
        }
        for col in cols.iter_mut() {
            split_col!(col, I8, I16, I32, I64, U16, U32, F64);
        }
        match all {
            Some(all) => {
                let run_block = |mut blk: HeaderBlock<'_>| {
                    for local in 0..blk.count {
                        let off = (scan.data_start
                            + (blk.base + local) as u64 * scan.stride
                            + scan.min_off as u64) as usize;
                        let hdr = &all[off..off + scan.read_span];
                        extract_header_fields::<E>(hdr, scan.rel_offs, &mut blk.cols, local);
                    }
                };
                if blocks.len() == 1 {
                    run_block(blocks.pop().unwrap());
                } else {
                    blocks.into_par_iter().for_each(run_block);
                }
            }
            None => {
                let run_block = |buf: &mut Vec<u8>, mut blk: HeaderBlock<'_>| -> Result<()> {
                    for local in 0..blk.count {
                        let off = scan.data_start
                            + (blk.base + local) as u64 * scan.stride
                            + scan.min_off as u64;
                        reader.read_at(off, buf)?;
                        extract_header_fields::<E>(buf, scan.rel_offs, &mut blk.cols, local);
                    }
                    Ok(())
                };
                if blocks.len() == 1 {
                    let mut buf = vec![0u8; scan.read_span];
                    run_block(&mut buf, blocks.pop().unwrap())?;
                } else {
                    blocks
                        .into_par_iter()
                        .try_for_each_init(|| vec![0u8; scan.read_span], run_block)?;
                }
            }
        }
        reader.release(
            scan.data_start + macro_start as u64 * scan.stride
                ..scan.data_start + macro_end as u64 * scan.stride,
        );
    }
    Ok(())
}

struct ColsBlock<'a> {
    inline: &'a mut [i32],
    crossline: &'a mut [i32],
    offset: &'a mut [i32],
    scalco: &'a mut [i16],
    cdp_x: &'a mut [i32],
    cdp_y: &'a mut [i32],
    source_x: &'a mut [i32],
    source_y: &'a mut [i32],
    group_x: &'a mut [i32],
    group_y: &'a mut [i32],
    trace_id: &'a mut [i16],
    declared_ns: &'a mut [u32],
}

struct ColsMeta {
    data_start: u64,
    stride: u64,
    header_len: usize,
    file_ns: u32,
    inline_off: usize,
    crossline_off: usize,
    offset_off: usize,
    inline_ok: bool,
    crossline_ok: bool,
    offset_ok: bool,
    std_ok: bool,
    check_ext_ns: bool,
}

#[inline(always)]
fn extract_trace_cols<const E: u8>(
    header: &[u8],
    meta: &ColsMeta,
    blk: &mut ColsBlock<'_>,
    local: usize,
) {
    blk.inline[local] = if meta.inline_ok {
        read_i32_e::<E>(header, meta.inline_off)
    } else {
        0
    };
    blk.crossline[local] = if meta.crossline_ok {
        read_i32_e::<E>(header, meta.crossline_off)
    } else {
        0
    };
    blk.offset[local] = if meta.offset_ok {
        read_i32_e::<E>(header, meta.offset_off)
    } else {
        0
    };
    if meta.std_ok {
        blk.trace_id[local] = read_i16_e::<E>(header, 28);
        blk.scalco[local] = read_i16_e::<E>(header, 70);
        blk.source_x[local] = read_i32_e::<E>(header, 72);
        blk.source_y[local] = read_i32_e::<E>(header, 76);
        blk.group_x[local] = read_i32_e::<E>(header, 80);
        blk.group_y[local] = read_i32_e::<E>(header, 84);
        blk.cdp_x[local] = read_i32_e::<E>(header, 180);
        blk.cdp_y[local] = read_i32_e::<E>(header, 184);
        let n16 = read_u16_e::<E>(header, 114);
        blk.declared_ns[local] = if meta.check_ext_ns && (n16 == 0 || n16 == 32767) {
            let ext_ns = read_u32_e::<E>(header, 240 + 136);
            if ext_ns > 0 {
                ext_ns
            } else if n16 == 0 {
                meta.file_ns
            } else {
                u32::from(n16)
            }
        } else if n16 == 0 {
            meta.file_ns
        } else {
            u32::from(n16)
        };
    } else {
        blk.declared_ns[local] = meta.file_ns;
    }
}

fn read_columns_endian<const E: u8, R: ReadAt + ?Sized>(
    reader: &R,
    plan: &ScanPlan,
) -> Result<TraceCols> {
    const BLOCK: usize = 2048;
    let ntraces = plan.ntraces;
    let mut cols = TraceCols::zeroed(ntraces);
    if ntraces == 0 {
        return Ok(cols);
    }
    let header_len = plan.header_len();
    let [inline_byte, crossline_byte, offset_byte] = plan.keys;
    let inline_off = usize::from(inline_byte.saturating_sub(1));
    let crossline_off = usize::from(crossline_byte.saturating_sub(1));
    let offset_off = usize::from(offset_byte.saturating_sub(1));
    let meta = ColsMeta {
        data_start: plan.data_start,
        stride: plan.stride,
        header_len,
        file_ns: plan.ns,
        inline_off,
        crossline_off,
        offset_off,
        inline_ok: inline_off + 4 <= header_len,
        crossline_ok: crossline_off + 4 <= header_len,
        offset_ok: offset_off + 4 <= header_len,
        std_ok: header_len >= 240,
        check_ext_ns: plan.major >= 2 && plan.header_blocks > 1 && header_len >= 240 + 140,
    };
    let all = reader.as_bytes();
    if let Some(all) = all {
        let last_end = meta.data_start + (ntraces as u64 - 1) * meta.stride + header_len as u64;
        if usize::try_from(last_end).ok().is_none_or(|e| e > all.len()) {
            return Err(past_end("trace header"));
        }
    }
    // Release mapped pages per macro-chunk so file-backed RSS stays bounded.
    let macro_chunk = ((8 * 1024 * 1024) / meta.stride.max(1))
        .max(1)
        .min(ntraces as u64) as usize;
    for first in (0..ntraces).step_by(macro_chunk) {
        let last = (first + macro_chunk).min(ntraces);
        let it_il = cols.inline[first..last].chunks_mut(BLOCK);
        let mut it_xl = cols.crossline[first..last].chunks_mut(BLOCK);
        let mut it_off = cols.offset[first..last].chunks_mut(BLOCK);
        let mut it_sc = cols.scalco[first..last].chunks_mut(BLOCK);
        let mut it_cx = cols.cdp_x[first..last].chunks_mut(BLOCK);
        let mut it_cy = cols.cdp_y[first..last].chunks_mut(BLOCK);
        let mut it_sx = cols.source_x[first..last].chunks_mut(BLOCK);
        let mut it_sy = cols.source_y[first..last].chunks_mut(BLOCK);
        let mut it_gx = cols.group_x[first..last].chunks_mut(BLOCK);
        let mut it_gy = cols.group_y[first..last].chunks_mut(BLOCK);
        let mut it_tid = cols.trace_id[first..last].chunks_mut(BLOCK);
        let mut it_ns = cols.declared_ns[first..last].chunks_mut(BLOCK);
        let mut blocks = Vec::with_capacity((last - first).div_ceil(BLOCK));
        let mut base = first;
        for inline in it_il {
            let count = inline.len();
            blocks.push((
                base,
                ColsBlock {
                    inline,
                    crossline: it_xl.next().unwrap(),
                    offset: it_off.next().unwrap(),
                    scalco: it_sc.next().unwrap(),
                    cdp_x: it_cx.next().unwrap(),
                    cdp_y: it_cy.next().unwrap(),
                    source_x: it_sx.next().unwrap(),
                    source_y: it_sy.next().unwrap(),
                    group_x: it_gx.next().unwrap(),
                    group_y: it_gy.next().unwrap(),
                    trace_id: it_tid.next().unwrap(),
                    declared_ns: it_ns.next().unwrap(),
                },
            ));
            base += count;
        }
        match all {
            Some(all) => {
                let run_block = |(base, mut blk): (usize, ColsBlock<'_>)| {
                    let count = blk.inline.len();
                    for local in 0..count {
                        let off = (meta.data_start + (base + local) as u64 * meta.stride) as usize;
                        let hdr = &all[off..off + meta.header_len];
                        extract_trace_cols::<E>(hdr, &meta, &mut blk, local);
                    }
                };
                if blocks.len() == 1 {
                    run_block(blocks.pop().unwrap());
                } else {
                    blocks.into_par_iter().for_each(run_block);
                }
            }
            None => {
                let run_block =
                    |buf: &mut Vec<u8>, (base, mut blk): (usize, ColsBlock<'_>)| -> Result<()> {
                        let count = blk.inline.len();
                        for local in 0..count {
                            let off = meta.data_start + (base + local) as u64 * meta.stride;
                            if meta.header_len > 0 {
                                reader.read_at(off, buf)?;
                            }
                            extract_trace_cols::<E>(buf, &meta, &mut blk, local);
                        }
                        Ok(())
                    };
                if blocks.len() == 1 {
                    let mut buf = vec![0u8; meta.header_len];
                    run_block(&mut buf, blocks.pop().unwrap())?;
                } else {
                    blocks
                        .into_par_iter()
                        .try_for_each_init(|| vec![0u8; meta.header_len], run_block)?;
                }
            }
        }
        reader.release(
            meta.data_start + first as u64 * meta.stride
                ..meta.data_start + last as u64 * meta.stride,
        );
    }
    Ok(cols)
}

fn read_columns<R: ReadAt + ?Sized>(reader: &R, plan: &ScanPlan) -> Result<TraceCols> {
    match plan.endian {
        Endian::Big => read_columns_endian::<ENDIAN_BIG, R>(reader, plan),
        Endian::Little => read_columns_endian::<ENDIAN_LITTLE, R>(reader, plan),
        Endian::Pair => read_columns_endian::<ENDIAN_PAIR, R>(reader, plan),
    }
}

fn field_i32(header: &[u8], endian: Endian, byte_1based: u16) -> i32 {
    word_i32(header, endian, usize::from(byte_1based.saturating_sub(1)))
}

fn word_i32(header: &[u8], endian: Endian, off: usize) -> i32 {
    if off + 4 <= header.len() {
        endian::i32_at(header, off, endian)
    } else {
        0
    }
}

pub(crate) fn declared_ns(
    header: &[u8],
    endian: Endian,
    header_blocks: u32,
    file_ns: u32,
    major: u8,
) -> u32 {
    if header.len() < 116 {
        return file_ns;
    }
    let n16 = endian::u16_at(header, 114, endian);
    if major >= 2 && header_blocks > 1 && (n16 == 0 || n16 == 32767) && header.len() >= 240 + 140 {
        let ext_ns = endian::u32_at(header, 240 + 136, endian);
        if ext_ns > 0 {
            return ext_ns;
        }
    }
    if n16 == 0 {
        file_ns
    } else {
        u32::from(n16)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An in-memory source that records the advice it is given.
    struct Logged {
        data: Vec<u8>,
        hints: Mutex<Vec<AccessHint>>,
    }

    impl ReadAt for Logged {
        fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
            let lo = offset as usize;
            buf.copy_from_slice(&self.data[lo..lo + buf.len()]);
            Ok(())
        }

        fn access_hint(&self, hint: AccessHint) {
            self.hints.lock().unwrap().push(hint);
        }
    }

    fn logged_file() -> (File<Arc<Logged>>, Arc<Logged>) {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../test-data/small.sgy");
        let data = std::fs::read(path).unwrap();
        let len = data.len() as u64;
        let src = Arc::new(Logged {
            data,
            hints: Mutex::new(Vec::new()),
        });
        let file = File::from_reader(src.clone(), len, &OpenOptions::default()).unwrap();
        src.hints.lock().unwrap().clear();
        (file, src)
    }

    fn take(src: &Logged) -> Vec<AccessHint> {
        std::mem::take(&mut *src.hints.lock().unwrap())
    }

    #[test]
    fn readahead_guards_nest_and_restore_random_on_the_last_drop() {
        use AccessHint::{Normal, Random};
        let (file, src) = logged_file();
        let outer = file.readahead();
        assert_eq!(take(&src), [Normal]);
        let inner = file.readahead();
        drop(outer);
        assert_eq!(take(&src), [], "an inner guard is still alive");
        drop(inner);
        assert_eq!(take(&src), [Random]);

        // Guards on other threads share the one count.
        std::thread::scope(|s| {
            let held: Vec<_> = (0..8).map(|_| s.spawn(|| file.readahead())).collect();
            let held: Vec<_> = held.into_iter().map(|h| h.join().unwrap()).collect();
            assert_eq!(take(&src), [Normal]);
            drop(held);
        });
        assert_eq!(take(&src), [Random]);
        assert_eq!(*file.readahead.lock().unwrap(), 0);
    }

    #[test]
    fn readahead_for_a_small_selection_changes_nothing() {
        let (file, src) = logged_file();
        let n = file.layout().n_traces as usize;
        assert!(n >= 16, "the fixture needs at least 16 traces");
        drop(file.readahead_for(n / 16 - 1));
        assert_eq!(take(&src), []);
        drop(file.readahead_for(n / 16));
        assert_eq!(take(&src), [AccessHint::Normal, AccessHint::Random]);
    }
}
