//! Structural validation of a SEG-Y file (S-34).

use std::path::Path;

use rayon::prelude::*;

use crate::endian;
use crate::error::{Error, Result};
use crate::file::{
    declared_ns, parse_layout, wrap_seismic_unix, AccessHint, Layout, OpenOptions, ParsedLayout,
    ReadAt, Storage,
};
use crate::sample::Gain;

use super::binary::{BIN_BYTES, FIXED_LENGTH, REV_MAJOR, TEXT_BYTES};

#[derive(Clone, Copy, Default)]
struct TraceCheck {
    first_nonuniform: Option<(u64, u32)>,
    bad_ns_count: u64,
    first_bad_ns: Option<(u64, u16)>,
}

impl TraceCheck {
    fn merge(self, other: Self) -> Self {
        let first_nonuniform = match (self.first_nonuniform, other.first_nonuniform) {
            (Some(a), Some(b)) => Some(if a.0 <= b.0 { a } else { b }),
            (a, b) => a.or(b),
        };
        let first_bad_ns = match (self.first_bad_ns, other.first_bad_ns) {
            (Some(a), Some(b)) => Some(if a.0 <= b.0 { a } else { b }),
            (a, b) => a.or(b),
        };
        Self {
            first_nonuniform,
            bad_ns_count: self.bad_ns_count + other.bad_ns_count,
            first_bad_ns,
        }
    }
}

/// Check the structure of the file at `path` and return its layout.
///
/// Checks: the binary-header format code is known; the textual blocks are
/// whole 3200-byte blocks and the extended count (or the `EndText` stanza)
/// frames them; the file length is the header blocks plus `n_traces * stride`
/// exactly; the binary sample count and interval are nonzero when there are
/// traces; the revision and fixed-length flag hold legal values; and every
/// trace header's sample count (bytes 115-116) is zero or equal to the binary
/// header's. All problems are collected into one [`Error::Invalid`].
///
/// A file that passes is consistent in sizes and codes. That alone does not
/// prove that every other program accepts it.
pub fn validate(path: impl AsRef<Path>) -> Result<Layout> {
    let path = path.as_ref();
    let storage = Storage::open(path)?;
    let len = storage.byte_len();
    let opts = OpenOptions {
        inline_byte: u16::MAX,
        crossline_byte: u16::MAX,
        offset_byte: u16::MAX,
        gain: Some(Gain::Rev0),
        ..OpenOptions::default()
    };
    let parsed = match parse_layout(&storage, len, &opts) {
        Ok(parsed) => parsed,
        Err(Error::Io(err)) => return Err(Error::Io(err)),
        Err(other) => {
            return Err(Error::Invalid {
                problems: vec![other.to_string()],
            })
        }
    };
    let layout = parsed.layout.clone();
    let bin = parsed.binary_header;
    let e = layout.source_endian;
    let stride = layout.stride();
    let expected = layout.data_start + layout.n_traces * stride;
    let check_nonuniform = !parsed.fixed && layout.n_traces > 0;
    let check_ns16 = layout.n_samples <= 65535 && layout.n_traces > 0 && expected == len;

    let check = if check_nonuniform || check_ns16 {
        storage.access_hint(AccessHint::Normal);
        check_traces(&storage, &parsed, check_nonuniform, check_ns16)?
    } else {
        TraceCheck::default()
    };

    if let Some((trace, trace_ns)) = check.first_nonuniform {
        let err = wrap_seismic_unix(
            &storage,
            len,
            Err::<(), Error>(Error::NonUniformTraceLength {
                trace,
                binary_ns: layout.n_samples,
                trace_ns,
            }),
        )
        .unwrap_err();
        return match err {
            Error::Io(err) => Err(Error::Io(err)),
            other => Err(Error::Invalid {
                problems: vec![other.to_string()],
            }),
        };
    }

    let mut problems = Vec::new();
    if expected != len {
        problems.push(format!(
            "file is {len} bytes; headers plus {} traces of {stride} bytes is {expected}",
            layout.n_traces
        ));
    }
    if (layout.data_start - (TEXT_BYTES + BIN_BYTES) as u64) % TEXT_BYTES as u64 != 0 {
        problems.push(format!(
            "first trace at byte {} is not after whole 3200-byte textual blocks",
            layout.data_start
        ));
    }
    if layout.n_traces > 0 && layout.n_samples == 0 {
        problems.push("binary header sample count is 0".into());
    }
    if layout.n_traces > 0 && layout.sample_interval_us == 0 {
        problems.push("binary header sample interval is 0".into());
    }
    if bin[REV_MAJOR] > 2 {
        problems.push(format!("revision major byte is {}", bin[REV_MAJOR]));
    }
    let fixed = endian::u16_at(&bin, FIXED_LENGTH, e);
    if bin[REV_MAJOR] >= 1 && fixed > 1 {
        problems.push(format!("fixed-length flag is {fixed}, not 0 or 1"));
    }

    if let Some((t, ns)) = check.first_bad_ns {
        problems.push(format!(
            "{} trace headers disagree with the binary sample count {}; first is trace {t} with {ns}",
            check.bad_ns_count, layout.n_samples
        ));
    }

    if problems.is_empty() {
        Ok(layout)
    } else {
        Err(Error::Invalid { problems })
    }
}

fn check_traces<R: ReadAt + ?Sized>(
    reader: &R,
    parsed: &ParsedLayout,
    check_nonuniform: bool,
    check_ns16: bool,
) -> Result<TraceCheck> {
    let layout = &parsed.layout;
    let n = layout.n_traces;
    let data_start = layout.data_start;
    let stride = layout.stride();
    let header_len = layout.header_len();
    let e = layout.source_endian;
    let file_ns = layout.n_samples;
    let ns16 = file_ns as u16;
    let header_blocks = parsed.header_blocks;
    let major = parsed.major;

    let check_header = |t: u64, hdr: &[u8], acc: &mut TraceCheck| {
        if check_nonuniform && acc.first_nonuniform.is_none() {
            let dns = declared_ns(hdr, e, header_blocks, file_ns, major);
            if dns != file_ns {
                acc.first_nonuniform = Some((t, dns));
            }
        }
        if check_ns16 {
            let ns = endian::u16_at(hdr, 114, e);
            if ns != 0 && ns != ns16 {
                acc.bad_ns_count += 1;
                if acc.first_bad_ns.is_none() {
                    acc.first_bad_ns = Some((t, ns));
                }
            }
        }
    };

    if let Some(all) = reader.as_bytes() {
        let last_end = data_start + (n - 1) * stride + header_len as u64;
        let in_bounds = usize::try_from(last_end)
            .ok()
            .is_some_and(|end| end <= all.len());
        let macro_traces = ((16 * 1024 * 1024) / stride.max(1)).max(4096).min(n);
        let mut total = TraceCheck::default();
        let mut first = 0u64;
        while first < n {
            let last = (first + macro_traces).min(n);
            let count = (last - first) as usize;
            let chunk = (0..count)
                .into_par_iter()
                .with_min_len(1024)
                .fold(TraceCheck::default, |mut acc, rel| {
                    let t = first + rel as u64;
                    let off = (data_start + t * stride) as usize;
                    if in_bounds {
                        check_header(t, &all[off..off + header_len], &mut acc);
                    } else if let Some(hdr) = all.get(off..off + header_len) {
                        check_header(t, hdr, &mut acc);
                    } else if check_ns16 {
                        acc.bad_ns_count += 1;
                        if acc.first_bad_ns.is_none() {
                            acc.first_bad_ns = Some((t, 0));
                        }
                    }
                    acc
                })
                .reduce(TraceCheck::default, TraceCheck::merge);
            reader.release(data_start + first * stride..data_start + last * stride);
            total = total.merge(chunk);
            if check_nonuniform && total.first_nonuniform.is_some() {
                break;
            }
            first = last;
        }
        return Ok(total);
    }

    // Buffered chunked fallback for non-mapped sources.
    if stride <= 16 * 1024 {
        let stride_usize = stride as usize;
        let per_chunk = ((2 * 1024 * 1024) / stride.max(1)).max(1).min(n) as usize;
        let mut buf = Vec::new();
        let mut total = TraceCheck::default();
        let mut first = 0u64;
        while first < n {
            let count = (n - first).min(per_chunk as u64) as usize;
            let bytes = (count - 1) * stride_usize + header_len;
            buf.resize(bytes, 0);
            reader.read_at(data_start + first * stride, &mut buf)?;
            let chunk = (0..count)
                .into_par_iter()
                .with_min_len(512)
                .fold(TraceCheck::default, |mut acc, i| {
                    let off = i * stride_usize;
                    check_header(first + i as u64, &buf[off..off + header_len], &mut acc);
                    acc
                })
                .reduce(TraceCheck::default, TraceCheck::merge);
            total = total.merge(chunk);
            if check_nonuniform && total.first_nonuniform.is_some() {
                break;
            }
            first += count as u64;
        }
        return Ok(total);
    }

    let check_ext = major >= 2 && header_blocks > 1 && header_len >= 240 + 140;
    let total = (0..n)
        .into_par_iter()
        .fold(TraceCheck::default, |mut acc, t| {
            let off = data_start + t * stride;
            let mut w2 = [0u8; 2];
            match reader.read_at(off + 114, &mut w2) {
                Ok(()) => {
                    let n16 = endian::u16_at(&w2, 0, e);
                    if check_nonuniform && acc.first_nonuniform.is_none() {
                        let dns = if check_ext && (n16 == 0 || n16 == 32767) {
                            let mut w4 = [0u8; 4];
                            let ext = if reader.read_at(off + 240 + 136, &mut w4).is_ok() {
                                endian::u32_at(&w4, 0, e)
                            } else {
                                0
                            };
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
                        if dns != file_ns {
                            acc.first_nonuniform = Some((t, dns));
                        }
                    }
                    if check_ns16 && n16 != 0 && n16 != ns16 {
                        acc.bad_ns_count += 1;
                        if acc.first_bad_ns.is_none() {
                            acc.first_bad_ns = Some((t, n16));
                        }
                    }
                }
                Err(_) if check_ns16 => {
                    acc.bad_ns_count += 1;
                    if acc.first_bad_ns.is_none() {
                        acc.first_bad_ns = Some((t, 0));
                    }
                }
                Err(_) => {}
            }
            acc
        })
        .reduce(TraceCheck::default, TraceCheck::merge);
    Ok(total)
}
