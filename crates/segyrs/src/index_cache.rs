//! Opt-in header-index sidecar (performance.md, Sidecar index).
//!
//! A full header scan stores its columns in `<dir>/<path hash>.segyrs-index`.
//! A later open of the same file loads them instead of reading every trace
//! header. The sidecar holds the file length, its modification time, and a
//! fingerprint of the file head, the first and last trace headers, and the
//! scan parameters. Any difference makes it stale, and a stale or unreadable
//! sidecar is ignored: the open scans and replaces it. Deleting it is always
//! safe. A failure to write it does not fail the open.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::UNIX_EPOCH;

use crate::file::TraceCols;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

const MAGIC: &[u8; 8] = b"SEGYRSIX";
const VERSION: u32 = 1;
/// Magic, version, length, mtime seconds and nanoseconds, fingerprint, traces.
const HEAD: usize = 8 + 4 + 8 + 8 + 4 + 8 + 8;
/// Nine i32 columns, two i16, one u32.
const PER_TRACE: usize = 9 * 4 + 2 * 2 + 4;

/// 64-bit FNV-1a: stable across Rust versions, unlike `DefaultHasher`.
pub(crate) struct Fnv(u64);

impl Default for Fnv {
    fn default() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
}

impl Fnv {
    pub fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
    }

    pub fn finish(&self) -> u64 {
        self.0
    }
}

macro_rules! with_cols {
    ($m:ident) => {
        $m!(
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
            declared_ns: u32
        )
    };
}

/// The sidecar location and the identity of the file it describes.
pub(crate) struct IndexCache {
    sidecar: PathBuf,
    len: u64,
    mtime: (i64, u32),
}

impl IndexCache {
    /// `None` when the file's metadata cannot be read: no sidecar is used.
    pub fn for_file(dir: &Path, path: &Path, len: u64) -> Option<Self> {
        let modified = fs::metadata(path).ok()?.modified().ok()?;
        let mtime = match modified.duration_since(UNIX_EPOCH) {
            Ok(d) => (d.as_secs() as i64, d.subsec_nanos()),
            Err(e) => (
                -(e.duration().as_secs() as i64),
                e.duration().subsec_nanos(),
            ),
        };
        let canonical = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        let mut hash = Fnv::default();
        hash.write(canonical.as_os_str().as_encoded_bytes());
        Some(Self {
            sidecar: dir.join(format!("{:016x}.segyrs-index", hash.finish())),
            len,
            mtime,
        })
    }

    fn head(&self, fingerprint: u64, ntraces: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(HEAD);
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.extend_from_slice(&self.len.to_le_bytes());
        out.extend_from_slice(&self.mtime.0.to_le_bytes());
        out.extend_from_slice(&self.mtime.1.to_le_bytes());
        out.extend_from_slice(&fingerprint.to_le_bytes());
        out.extend_from_slice(&(ntraces as u64).to_le_bytes());
        out
    }

    /// The stored columns, when the sidecar exists and matches this file.
    pub fn load(&self, fingerprint: u64, ntraces: usize) -> Option<TraceCols> {
        let bytes = fs::read(&self.sidecar).ok()?;
        let want = self.head(fingerprint, ntraces);
        if bytes.len() != HEAD + ntraces.checked_mul(PER_TRACE)? || bytes[..HEAD] != want[..] {
            return None;
        }
        let mut at = HEAD;
        macro_rules! load_cols {
            ($($field:ident: $ty:ty),*) => {
                TraceCols {
                    $($field: read_le_vec(&bytes, &mut at, ntraces, <$ty>::from_le_bytes),)*
                }
            };
        }
        Some(with_cols!(load_cols))
    }

    /// Write the sidecar through a temporary file and a rename, so a reader
    /// never sees half of one. Errors are dropped: the sidecar is a cache.
    pub fn store(&self, fingerprint: u64, cols: &TraceCols) {
        let n = cols.inline.len();
        let mut out = self.head(fingerprint, n);
        out.reserve(n * PER_TRACE);
        macro_rules! store_cols {
            ($($field:ident: $ty:ty),*) => {
                $(write_le_slice(&mut out, &cols.$field, <$ty>::to_le_bytes);)*
            };
        }
        with_cols!(store_cols);
        let Some(dir) = self.sidecar.parent() else {
            return;
        };
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = self
            .sidecar
            .with_extension(format!("tmp.{}.{seq}", std::process::id()));
        let written = fs::create_dir_all(dir)
            .and_then(|()| {
                let mut file = OpenOptions::new().write(true).create_new(true).open(&tmp)?;
                file.write_all(&out)
            })
            .and_then(|()| fs::rename(&tmp, &self.sidecar));
        if written.is_err() {
            let _ = fs::remove_file(&tmp);
        }
    }
}

/// Marker for plain integer column types with no padding bytes and all bit
/// patterns valid, allowing bulk little-endian copies on little-endian hosts.
///
/// # Safety
/// Implementors must have no uninitialized padding bytes and every bit pattern
/// must be a valid value of the type.
unsafe trait LePod: Copy {}

// SAFETY: `i16`, `i32`, and `u32` are primitive integers with no padding and
// every bit pattern valid.
unsafe impl LePod for i16 {}
unsafe impl LePod for i32 {}
unsafe impl LePod for u32 {}

#[cfg(target_endian = "little")]
fn read_le_vec<T: LePod, const N: usize>(
    bytes: &[u8],
    at: &mut usize,
    n: usize,
    _from_le: fn([u8; N]) -> T,
) -> Vec<T> {
    assert_eq!(std::mem::size_of::<T>(), N);
    let byte_len = N * n;
    let part = &bytes[*at..*at + byte_len];
    *at += byte_len;
    let mut out = Vec::<T>::with_capacity(n);
    // SAFETY: `T: LePod` has size `N`, no padding, and all bit patterns valid.
    // On little-endian hosts `part` holds `n * N` initialized little-endian
    // bytes and `out` has capacity `n`, so copying `byte_len` bytes initializes
    // `n` elements of `T` without overlapping `part`.
    unsafe {
        std::ptr::copy_nonoverlapping(part.as_ptr(), out.as_mut_ptr().cast::<u8>(), byte_len);
        out.set_len(n);
    }
    out
}

#[cfg(not(target_endian = "little"))]
fn read_le_vec<T: LePod, const N: usize>(
    bytes: &[u8],
    at: &mut usize,
    n: usize,
    from_le: fn([u8; N]) -> T,
) -> Vec<T> {
    let part = &bytes[*at..*at + N * n];
    *at += N * n;
    part.chunks_exact(N)
        .map(|c| from_le(c.try_into().unwrap()))
        .collect()
}

#[cfg(target_endian = "little")]
fn write_le_slice<T: LePod, const N: usize>(
    out: &mut Vec<u8>,
    col: &[T],
    _to_le: fn(T) -> [u8; N],
) {
    assert_eq!(std::mem::size_of::<T>(), N);
    let byte_len = std::mem::size_of_val(col);
    // SAFETY: `T: LePod` has no padding bytes, so viewing `col` as `byte_len`
    // initialized bytes is sound and already in little-endian wire order.
    let raw = unsafe { std::slice::from_raw_parts(col.as_ptr().cast::<u8>(), byte_len) };
    out.extend_from_slice(raw);
}

#[cfg(not(target_endian = "little"))]
fn write_le_slice<T: LePod, const N: usize>(out: &mut Vec<u8>, col: &[T], to_le: fn(T) -> [u8; N]) {
    for &v in col {
        out.extend_from_slice(&to_le(v));
    }
}
