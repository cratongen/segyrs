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
use crate::sample::{self, SampleFormat, Samples};

pub(crate) fn invalid(msg: impl Into<String>) -> Error {
    Error::Io(io::Error::new(io::ErrorKind::InvalidInput, msg.into()))
}

/// Refuse a trace list that reaches past the file before any byte is written.
pub(crate) fn check_traces<R: ReadAt>(file: &File<R>, traces: &[u64]) -> Result<()> {
    let n = file.layout().n_traces;
    match traces.par_iter().find_first(|&&t| t >= n) {
        Some(t) => Err(invalid(format!("trace {t} is outside 0..{n}"))),
        None => file.verify_traces(traces),
    }
}

/// True when raw sample bytes cannot be cut or patched without re-pairing.
pub(crate) fn odd_pairwise<R: ReadAt>(file: &File<R>) -> bool {
    file.endian() == Endian::Pair && file.format().width() % 2 == 1
}

/// Read `count` samples of one trace from sample `start`.
///
/// Returns the byte order the bytes are in. A pairwise file with an odd sample
/// width is read on even file offsets and returned big-endian, because its
/// byte pairs straddle sample boundaries.
pub(crate) fn read_window<R: ReadAt>(
    file: &File<R>,
    trace: u64,
    start: usize,
    count: usize,
    buf: &mut Vec<u8>,
) -> Result<Endian> {
    let layout = file.layout();
    let width = file.format().width() as u64;
    let lo = layout.trace_offset(trace) + layout.header_len() as u64 + start as u64 * width;
    let len = count as u64 * width;
    if !odd_pairwise(file) {
        buf.resize(len as usize, 0);
        file.reader().read_at(lo, buf)?;
        return Ok(file.endian());
    }
    let a0 = lo & !1;
    let a1 = (lo + len).div_ceil(2) * 2;
    let mut wide = vec![0u8; (a1 - a0) as usize];
    file.reader().read_at(a0, &mut wide)?;
    endian::pair_swap(&mut wide);
    let skip = (lo - a0) as usize;
    buf.clear();
    buf.extend_from_slice(&wide[skip..skip + len as usize]);
    Ok(Endian::Big)
}

/// Decode a buffer of whole samples on every core.
pub(crate) fn par_decode(
    raw: &[u8],
    format: SampleFormat,
    endian: Endian,
    gain: Option<crate::sample::Gain>,
) -> Samples {
    let width = format.width();
    let n = raw.len() / width;
    let per = (n / (rayon::current_num_threads() * 4)).max(4096);
    let per = per + per % 2;
    let parts: Vec<Samples> = raw[..n * width]
        .par_chunks(per * width)
        .map(|chunk| {
            let k = chunk.len() / width;
            let mut out = sample::empty_samples(format, k);
            if k > 0 {
                sample::decode_trace(chunk, format, endian, gain, 0, k, &mut out);
            }
            out
        })
        .collect();
    let mut acc = sample::empty_samples(format, 0);
    for part in parts {
        acc.extend(part);
    }
    acc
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

fn int_bounds(format: SampleFormat) -> (i128, i128) {
    match format {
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
        _ => unreachable!("non-integer format"),
    }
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
            let (lo, hi) = int_bounds(format);
            let r = match round {
                Round::Down => value.floor(),
                Round::Up => value.ceil(),
                Round::Nearest => value.round(),
            };
            let v = if r <= lo as f64 {
                lo
            } else if r >= hi as f64 {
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
fn f32_toward(value: f64, round: Round) -> f32 {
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
    let mut next = vec![0u8; per * out_len];
    let mut start = 0usize;
    let mut len = per;
    fill_chunk(0, &mut cur[..len * out_len])?;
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
    let per = ((budget.get() / 2) / out_len.max(1) as u64).max(1) as usize;
    stream_chunks(n, per, out_len, header_len, sink, |first, buf| {
        buf.par_chunks_mut(out_len)
            .enumerate()
            .map(|(i, out)| fill(first + i, out))
            .find_first(Result::is_err)
            .unwrap_or(Ok(()))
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
}
