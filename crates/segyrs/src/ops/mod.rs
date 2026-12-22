//! Whole-volume manipulation: resort, crop, header filter, sample windows,
//! regularization, concatenation, and streaming sample kernels.
//!
//! Every operation that touches more than one trace window works in buffers
//! sized from a [`Budget`]. Output goes to a [`TraceSink`] as on-disk trace
//! bytes, so the source sample format is kept bit for bit.

mod budget;
mod concat;
mod filter;
mod kernels;
mod regular;
mod sink;
mod sort;
mod subset;
mod window;

pub use budget::{available_ram, Budget};
pub use concat::{check_concat, concat};
pub use filter::{filter, filter_columns, Predicate};
pub use kernels::{clip, clip_samples, rms, stats, Stats};
pub use regular::{
    regular_axes, to_regular, to_regular_stream, Regular, RegularAxes, RegularReport,
};
pub use sink::{OutputSpec, TraceSink};
pub use sort::{resort, sort_order, ResortOptions, SortKey, SortReport, SortStrategy};
pub use subset::{crop, Crop};
pub use window::{slice_horizon, time_slice, Window};

use std::io;

use rayon::prelude::*;

use crate::endian::{self, Endian};
use crate::error::{Error, Result};
use crate::file::{File, ReadAt};
use crate::header::{ColumnValues, HeaderDtype, HeaderField};
use crate::sample::{self, Gain, SampleFormat, SamplesMut};

/// Cap on per-buffer streaming chunk size (16 MiB), keeping double-buffered
/// working sets L3/page-cache friendly even when the RAM budget is gigabytes.
pub(crate) const MAX_STREAM_CHUNK: u64 = 16 * 1024 * 1024;

pub(crate) fn invalid(msg: impl Into<String>) -> Error {
    Error::Io(io::Error::new(io::ErrorKind::InvalidInput, msg.into()))
}

pub(crate) fn eof_err() -> Error {
    Error::Io(io::Error::new(
        io::ErrorKind::UnexpectedEof,
        "read past end of file",
    ))
}

/// Refuse a trace list that reaches past the file before any byte is written.
pub(crate) fn check_traces<R: ReadAt>(file: &File<R>, traces: &[u64]) -> Result<()> {
    let n = file.layout().n_traces;
    let bad = if traces.len() < 8192 {
        traces.iter().copied().find(|&t| t >= n)
    } else {
        traces.par_iter().copied().find_first(|&t| t >= n)
    };
    match bad {
        Some(t) => Err(invalid(format!("trace {t} is outside 0..{n}"))),
        None => file.verify_traces(traces),
    }
}

/// True when raw sample bytes cannot be cut or patched without re-pairing.
pub(crate) fn odd_pairwise<R: ReadAt>(file: &File<R>) -> bool {
    file.endian() == Endian::Pair && file.format().width() % 2 == 1
}

/// Borrow `count` samples of one trace starting at `start`.
///
/// Zero-copy when the reader exposes its byte slice (`as_bytes() == Some(..)`)
/// and the format is not odd-width pairwise. Otherwise reuses `scratch` without
/// per-trace heap allocation.
pub(crate) fn borrow_window<'a, R: ReadAt>(
    file: &'a File<R>,
    trace: u64,
    start: usize,
    count: usize,
    scratch: &'a mut Vec<u8>,
) -> Result<(&'a [u8], Endian)> {
    let layout = file.layout();
    let bpw = file.format().width();
    let len = count * bpw;
    let odd_pair = odd_pairwise(file);
    if len == 0 {
        return Ok((&[], if odd_pair { Endian::Big } else { file.endian() }));
    }
    let sample_off = layout.trace_offset(trace) + layout.header_len() as u64;
    let rel_lo = start * bpw;
    if !odd_pair {
        let off = sample_off + rel_lo as u64;
        if let Some(all) = file.reader().as_bytes() {
            let lo = usize::try_from(off).map_err(|_| invalid("offset does not fit"))?;
            let hi = lo
                .checked_add(len)
                .ok_or_else(|| invalid("read range overflows"))?;
            let slice = all.get(lo..hi).ok_or_else(eof_err)?;
            return Ok((slice, file.endian()));
        }
        scratch.resize(len, 0);
        file.reader().read_at(off, scratch)?;
        return Ok((scratch.as_slice(), file.endian()));
    }
    let trace_bytes = layout.n_samples as usize * bpw;
    let rel_hi = rel_lo + len;
    let even_lo = rel_lo & !1;
    let even_hi = rel_hi.saturating_add(rel_hi & 1).min(trace_bytes);
    let wide_len = even_hi - even_lo;
    scratch.resize(wide_len, 0);
    let off = sample_off + even_lo as u64;
    if let Some(all) = file.reader().as_bytes() {
        let lo = usize::try_from(off).map_err(|_| invalid("offset does not fit"))?;
        let hi = lo
            .checked_add(wide_len)
            .ok_or_else(|| invalid("read range overflows"))?;
        let slice = all.get(lo..hi).ok_or_else(eof_err)?;
        scratch.copy_from_slice(slice);
    } else {
        file.reader().read_at(off, scratch)?;
    }
    endian::pair_swap(scratch);
    let skip = rel_lo - even_lo;
    Ok((&scratch[skip..skip + len], Endian::Big))
}

/// Decode a buffer of whole samples directly into pre-allocated `dst` across
/// all cores, without intermediate `Vec<Samples>` allocations.
#[allow(dead_code)]
pub(crate) fn par_decode_into(
    raw: &[u8],
    format: SampleFormat,
    endian: Endian,
    gain: Option<Gain>,
    dst: SamplesMut<'_>,
) {
    let width = format.width();
    let n = raw.len() / width;
    if n == 0 {
        return;
    }
    let per = (n / (rayon::current_num_threads() * 4)).max(4096);
    let per = per + per % 2;
    let raw = &raw[..n * width];
    let odd_pair = endian == Endian::Pair && width % 2 == 1;
    macro_rules! run {
        ($v:expr, $var:ident) => {{
            let v = &mut $v[..n];
            if n <= per || odd_pair {
                sample::decode_into(raw, format, endian, gain, SamplesMut::$var(v));
            } else {
                raw.par_chunks(per * width)
                    .zip(v.par_chunks_mut(per))
                    .for_each(|(src, out)| {
                        sample::decode_into(src, format, endian, gain, SamplesMut::$var(out));
                    });
            }
        }};
    }
    match dst {
        SamplesMut::I8(v) => run!(v, I8),
        SamplesMut::U8(v) => run!(v, U8),
        SamplesMut::I16(v) => run!(v, I16),
        SamplesMut::U16(v) => run!(v, U16),
        SamplesMut::I32(v) => run!(v, I32),
        SamplesMut::U32(v) => run!(v, U32),
        SamplesMut::I64(v) => run!(v, I64),
        SamplesMut::U64(v) => run!(v, U64),
        SamplesMut::F32(v) => run!(v, F32),
        SamplesMut::F64(v) => run!(v, F64),
    }
}

/// Borrowed typed slice of a trace-header column.
#[derive(Clone, Copy)]
pub(crate) enum ColSlice<'a> {
    I8(&'a [i8]),
    I16(&'a [i16]),
    I32(&'a [i32]),
    I64(&'a [i64]),
    U16(&'a [u16]),
    U32(&'a [u32]),
    F64(&'a [f64]),
}

impl<'a> ColSlice<'a> {
    pub(crate) fn from_values(v: &'a ColumnValues) -> Self {
        match v {
            ColumnValues::I8(s) => Self::I8(s),
            ColumnValues::I16(s) => Self::I16(s),
            ColumnValues::I32(s) => Self::I32(s),
            ColumnValues::I64(s) => Self::I64(s),
            ColumnValues::U16(s) => Self::U16(s),
            ColumnValues::U32(s) => Self::U32(s),
            ColumnValues::F64(s) => Self::F64(s),
        }
    }

    pub(crate) fn len(self) -> usize {
        match self {
            Self::I8(s) => s.len(),
            Self::I16(s) => s.len(),
            Self::I32(s) => s.len(),
            Self::I64(s) => s.len(),
            Self::U16(s) => s.len(),
            Self::U32(s) => s.len(),
            Self::F64(s) => s.len(),
        }
    }

    /// Order-preserving u64 key for sorting.
    #[inline]
    pub(crate) fn key_at(self, i: usize) -> u64 {
        const SIGN: u64 = 1 << 63;
        match self {
            Self::I8(v) => (i64::from(v[i]) as u64) ^ SIGN,
            Self::I16(v) => (i64::from(v[i]) as u64) ^ SIGN,
            Self::I32(v) => (i64::from(v[i]) as u64) ^ SIGN,
            Self::I64(v) => (v[i] as u64) ^ SIGN,
            Self::U16(v) => u64::from(v[i]),
            Self::U32(v) => u64::from(v[i]),
            Self::F64(v) => {
                let bits = v[i].to_bits();
                if bits & SIGN != 0 {
                    !bits
                } else {
                    bits | SIGN
                }
            }
        }
    }
}

/// Borrow a column directly from `file`'s already-scanned `TraceCols` when
/// geometry is verified (not unverified `Assumed`) and `field` matches both
/// exact byte offset and `HeaderDtype`.
///
/// Callers must call `file.verify_geometry()?` first so assumed files are
/// verified and their `TraceCols` populated once.
pub(crate) fn cached_column_values<'a, R: ReadAt>(
    file: &'a File<R>,
    field: &HeaderField,
) -> Option<ColSlice<'a>> {
    let hl = file.layout().header_len();
    let width = field.dtype.width();
    if field.byte == 0 || usize::from(field.byte - 1) + width > hl {
        return None;
    }
    if file.geometry_assumed() {
        return None;
    }
    let g = file.geometry();
    let b = field.byte;
    match field.dtype {
        HeaderDtype::I32 => {
            if b == g.inline_byte {
                Some(ColSlice::I32(file.inline()))
            } else if b == g.crossline_byte {
                Some(ColSlice::I32(file.crossline()))
            } else if b == g.offset_byte {
                Some(ColSlice::I32(file.offset()))
            } else if hl >= 240 {
                match b {
                    73 => Some(ColSlice::I32(file.source_x())),
                    77 => Some(ColSlice::I32(file.source_y())),
                    81 => Some(ColSlice::I32(file.group_x())),
                    85 => Some(ColSlice::I32(file.group_y())),
                    181 => Some(ColSlice::I32(file.cdp_x())),
                    185 => Some(ColSlice::I32(file.cdp_y())),
                    _ => None,
                }
            } else {
                None
            }
        }
        HeaderDtype::I16 if hl >= 240 => match b {
            29 => Some(ColSlice::I16(file.trace_id())),
            71 => Some(ColSlice::I16(file.scalco())),
            _ => None,
        },
        _ => None,
    }
}

/// Rounding direction when a value is stored in a sample format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Round {
    /// Largest representable value not above the input.
    Down,
    /// Smallest representable value not below the input.
    Up,
    Nearest,
}

pub(crate) fn int_bounds(format: SampleFormat) -> Option<(i128, i128)> {
    Some(match format {
        SampleFormat::Int8 => (i8::MIN.into(), i8::MAX.into()),
        SampleFormat::Uint8 => (0, u8::MAX.into()),
        SampleFormat::Int16 => (i16::MIN.into(), i16::MAX.into()),
        SampleFormat::Uint16 => (0, u16::MAX.into()),
        SampleFormat::Int24 => (-(1 << 23), (1 << 23) - 1),
        SampleFormat::Uint24 => (0, (1 << 24) - 1),
        SampleFormat::Int32 => (i32::MIN.into(), i32::MAX.into()),
        SampleFormat::Uint32 => (0, u32::MAX.into()),
        SampleFormat::Int64 => (i64::MIN.into(), i64::MAX.into()),
        SampleFormat::Uint64 => (0, u64::MAX.into()),
        _ => return None,
    })
}

/// Encode one value in the on-disk sample format and byte order.
pub(crate) fn encode_value(
    value: f64,
    format: SampleFormat,
    endian: Endian,
    round: Round,
) -> Result<Vec<u8>> {
    if format == SampleFormat::FixedGain {
        return Err(invalid("format 4 samples cannot be encoded"));
    }
    if endian == Endian::Pair && format.width() % 2 == 1 {
        return Err(invalid(
            "pairwise byte order with an odd sample width cannot be patched per sample",
        ));
    }
    let mut buf = vec![0u8; format.width()];
    match format {
        SampleFormat::IbmFloat32 => {
            if !value.is_finite() {
                return Err(invalid("IBM float cannot hold NaN or infinity"));
            }
            let word = crate::write::f64_to_ibm_round(value, round)
                .ok_or_else(|| invalid(format!("{value} is beyond the IBM float range")))?;
            buf.copy_from_slice(&word.to_be_bytes());
        }
        SampleFormat::IeeeFloat32 => {
            buf.copy_from_slice(&f32_toward(value, round).to_bits().to_be_bytes());
        }
        SampleFormat::IeeeFloat64 => buf.copy_from_slice(&value.to_bits().to_be_bytes()),
        SampleFormat::FixedGain => unreachable!("refused above"),
        _ => {
            if value.is_nan() {
                return Err(invalid(format!("{} cannot hold NaN", format.name())));
            }
            let (lo, hi) = int_bounds(format).expect("integer format");
            let r = match round {
                Round::Down => value.floor(),
                Round::Up => value.ceil(),
                Round::Nearest => value.round(),
            };
            // `(hi + 1) as f64` is an exact power of two for every integer format
            // (including 2^63 for i64 and 2^64 for u64), so any finite integer
            // `r` strictly between `lo as f64` and `hi_excl` converts to `i128`
            // without wraparound or saturation.
            let hi_excl = (hi + 1) as f64;
            let v = if r <= lo as f64 {
                lo
            } else if r >= hi_excl {
                hi
            } else {
                (r as i128).clamp(lo, hi)
            };
            crate::write::put_int(&mut buf, v, format, false)
                .expect("value clamped to format range");
        }
    }
    endian::order_bytes(&mut buf, endian);
    Ok(buf)
}

/// Nearest f32 in the requested direction.
pub(crate) fn f32_toward(value: f64, round: Round) -> f32 {
    let near = value as f32;
    if value.is_nan() || f64::from(near) == value {
        return near;
    }
    let step = |x: f32, up: bool| -> f32 {
        if x == 0.0 {
            let tiny = f32::from_bits(1);
            return if up { tiny } else { -tiny };
        }
        let bits = x.to_bits();
        let away = (x > 0.0) == up;
        f32::from_bits(if away { bits + 1 } else { bits - 1 })
    };
    match round {
        Round::Nearest => near,
        Round::Down if f64::from(near) > value => step(near, false),
        Round::Up if f64::from(near) < value => step(near, true),
        _ => near,
    }
}

/// Traces per streaming buffer: capped at `MAX_STREAM_CHUNK` (16 MiB) and
/// `budget / 2`, always at least 1 trace.
pub(crate) fn stream_chunk_traces(budget: Budget, out_len: usize) -> usize {
    let chunk_bytes = (budget.get() / 2).min(MAX_STREAM_CHUNK);
    (chunk_bytes / out_len.max(1) as u64).max(1) as usize
}

/// Double-buffered chunk driver: fills each chunk of up to `chunk` traces with
/// `fill_chunk` while writing the previous chunk to `sink` in parallel.
pub(crate) fn stream_chunks<S, F>(
    n: usize,
    chunk: usize,
    out_len: usize,
    header_len: usize,
    sink: &mut S,
    mut fill_chunk: F,
) -> Result<()>
where
    S: TraceSink + Send,
    F: FnMut(usize, &mut [u8]) -> Result<()> + Send,
{
    if n == 0 || out_len == 0 {
        return Ok(());
    }
    let per = chunk.clamp(1, n);
    let mut cur = vec![0u8; per * out_len];
    let mut start = 0usize;
    let mut len = per;
    fill_chunk(0, &mut cur[..len * out_len])?;
    if len >= n {
        return sink.write_block(&cur[..len * out_len], out_len, header_len);
    }
    let mut next = vec![0u8; per.min(n - len) * out_len];
    loop {
        let next_start = start + len;
        if next_start >= n {
            return sink.write_block(&cur[..len * out_len], out_len, header_len);
        }
        let next_len = per.min(n - next_start);
        let (wrote, filled) = rayon::join(
            || sink.write_block(&cur[..len * out_len], out_len, header_len),
            || fill_chunk(next_start, &mut next[..next_len * out_len]),
        );
        wrote?;
        filled?;
        std::mem::swap(&mut cur, &mut next);
        start = next_start;
        len = next_len;
    }
}

/// Fill `n` output traces of `out_len` bytes with `fill` in parallel chunks and
/// hand each chunk to the sink in order.
///
/// Two chunk buffers are live: one being written to the sink while the next is
/// filled on the other cores. Together they stay within `budget`. A trace that
/// alone exceeds half the budget is still processed one at a time.
pub(crate) fn stream<S, F>(
    n: usize,
    out_len: usize,
    header_len: usize,
    budget: Budget,
    sink: &mut S,
    fill: F,
) -> Result<()>
where
    S: TraceSink + Send,
    F: Fn(usize, &mut [u8]) -> Result<()> + Sync,
{
    let per = stream_chunk_traces(budget, out_len);
    let min_len = (65_536 / out_len.max(1)).max(1);
    stream_chunks(n, per, out_len, header_len, sink, |first, buf| {
        let count = buf.len() / out_len;
        if count <= min_len {
            for (i, out) in buf.chunks_exact_mut(out_len).enumerate() {
                fill(first + i, out)?;
            }
            Ok(())
        } else {
            buf.par_chunks_mut(out_len)
                .with_min_len(min_len)
                .enumerate()
                .map(|(i, out)| fill(first + i, out))
                .find_first(Result::is_err)
                .unwrap_or(Ok(()))
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sample::ibm_to_f32;
    use crate::write::f64_to_ibm_round;

    #[test]
    fn ibm_encode_round_trips() {
        for v in [1.0f64, -1.0, 0.5, 118.625, -3.25e-5, 7.0e30, 1.0e-30] {
            let word = f64_to_ibm_round(v, Round::Nearest).unwrap();
            let back = f64::from(ibm_to_f32(word));
            assert!(
                (back - v).abs() <= v.abs() * 1e-6,
                "{v} -> {word:#x} -> {back}"
            );
        }
        assert_eq!(f64_to_ibm_round(1.0, Round::Nearest).unwrap(), 0x4110_0000);
        assert_eq!(f64_to_ibm_round(-1.0, Round::Nearest).unwrap(), 0xc110_0000);
        let hi = 0.1f64;
        assert!(f64::from(ibm_to_f32(f64_to_ibm_round(hi, Round::Down).unwrap())) <= hi);
        assert!(f64::from(ibm_to_f32(f64_to_ibm_round(hi, Round::Up).unwrap())) >= hi);
        assert!(f64::from(ibm_to_f32(f64_to_ibm_round(-hi, Round::Down).unwrap())) <= -hi);
    }

    #[test]
    fn f32_rounding_respects_direction() {
        let v = 0.1f64;
        assert!(f64::from(f32_toward(v, Round::Down)) <= v);
        assert!(f64::from(f32_toward(v, Round::Up)) >= v);
        assert!(f64::from(f32_toward(-v, Round::Down)) <= -v);
        assert!(f64::from(f32_toward(-v, Round::Up)) >= -v);
    }

    #[test]
    fn encode_value_i64_u64_saturates_without_wraparound() {
        for round in [Round::Down, Round::Up, Round::Nearest] {
            let hi_i64 = encode_value(1e20, SampleFormat::Int64, Endian::Big, round).unwrap();
            assert_eq!(i64::from_be_bytes(hi_i64.try_into().unwrap()), i64::MAX);
            let pow63 =
                encode_value(2.0_f64.powi(63), SampleFormat::Int64, Endian::Big, round).unwrap();
            assert_eq!(i64::from_be_bytes(pow63.try_into().unwrap()), i64::MAX);
            let lo_i64 = encode_value(-1e20, SampleFormat::Int64, Endian::Big, round).unwrap();
            assert_eq!(i64::from_be_bytes(lo_i64.try_into().unwrap()), i64::MIN);

            let hi_u64 = encode_value(1e20, SampleFormat::Uint64, Endian::Big, round).unwrap();
            assert_eq!(u64::from_be_bytes(hi_u64.try_into().unwrap()), u64::MAX);
            let pow64 =
                encode_value(2.0_f64.powi(64), SampleFormat::Uint64, Endian::Big, round).unwrap();
            assert_eq!(u64::from_be_bytes(pow64.try_into().unwrap()), u64::MAX);
            let lo_u64 = encode_value(-1e20, SampleFormat::Uint64, Endian::Big, round).unwrap();
            assert_eq!(u64::from_be_bytes(lo_u64.try_into().unwrap()), 0);
        }
    }
}
