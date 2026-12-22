use std::ops::Range;

use rayon::prelude::*;

use crate::endian::{self, Endian};
use crate::error::Result;
use crate::file::{File, ReadAt};
use crate::ops::{
    check_traces, eof_err, invalid, odd_pairwise, stream, stream_chunk_traces, stream_chunks,
    Budget, OutputSpec, TraceSink,
};

/// Header byte offsets (0-based) this module rewrites.
const DELAY: usize = 108;
const NS: usize = 114;
const TIME_SCALAR: usize = 214;

/// What a crop keeps besides the trace list.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Crop {
    /// Vertical sample window. `None` keeps every sample.
    pub samples: Option<Range<usize>>,
    /// Write the first kept sample at time zero (delay 0). Without it the
    /// delay header moves by the samples cut, so every kept sample keeps its
    /// original time (S-36).
    pub rezero_time: bool,
}

/// Stream `traces`, in the order given, cut to `crop.samples`, into `sink`
/// (S-30, S-36).
///
/// Trace headers are copied byte for byte, so coordinates, scalars, line
/// numbers, and every other field stay those of the trace that was kept. Only
/// the sample count and, when the window moves or `rezero_time` is set, the
/// delay (and its time scalar when the new delay needs one) are rewritten.
pub fn crop<R: ReadAt, S: TraceSink + Send>(
    file: &File<R>,
    traces: &[u64],
    crop: &Crop,
    budget: Budget,
    sink: &mut S,
) -> Result<u64> {
    let _ra = file.readahead_for(traces.len());
    check_traces(file, traces)?;
    let ns = file.layout().n_samples as usize;
    let window = crop.samples.clone().unwrap_or(0..ns);
    if window.start >= window.end || window.end > ns {
        return Err(invalid(format!(
            "sample window {}..{} is not inside 0..{ns}",
            window.start, window.end
        )));
    }
    let cut = window != (0..ns);
    if cut && odd_pairwise(file) {
        return Err(invalid(
            "a sample crop of a pairwise file with an odd sample width is not supported",
        ));
    }
    let layout = file.layout();
    let hl = layout.header_len();
    let w = file.format().width();
    let kept = window.end - window.start;
    let out_len = hl + kept * w;
    let endian = file.endian();
    let dt_us = i64::from(layout.sample_interval_us);
    let shift_us = window.start as i64 * dt_us;
    let mut spec = OutputSpec::from_file(file)?;
    spec.set_samples(kept as u32);
    spec.n_traces = Some(traces.len() as u64);
    sink.begin(&spec)?;

    let all = file.reader().as_bytes();
    if !cut && !crop.rezero_time {
        if !traces.is_empty() && out_len > 0 {
            let per = stream_chunk_traces(budget, out_len);
            let max_bytes = per * out_len;
            if let Some(all) = all {
                let mut staged: Vec<u8> = Vec::new();
                let mut i = 0usize;
                while i < traces.len() {
                    let t0 = traces[i];
                    let mut end = i + 1;
                    while end < traces.len() && traces[end] == t0 + (end - i) as u64 {
                        end += 1;
                    }
                    let run_len = end - i;
                    let run_bytes = run_len * out_len;
                    let lo = usize::try_from(layout.trace_offset(t0))
                        .map_err(|_| invalid("offset does not fit"))?;
                    let hi = lo.checked_add(run_bytes).ok_or_else(eof_err)?;
                    let src = all.get(lo..hi).ok_or_else(eof_err)?;
                    if run_bytes >= 32_768 || run_bytes >= max_bytes || run_len == traces.len() {
                        if !staged.is_empty() {
                            sink.write_block(&staged, out_len, hl)?;
                            staged.clear();
                        }
                        for block in src.chunks(max_bytes) {
                            sink.write_block(block, out_len, hl)?;
                        }
                    } else {
                        if staged.len() + run_bytes > max_bytes && !staged.is_empty() {
                            sink.write_block(&staged, out_len, hl)?;
                            staged.clear();
                        }
                        if staged.capacity() == 0 {
                            staged.reserve(max_bytes.min(traces.len() * out_len));
                        }
                        staged.extend_from_slice(src);
                    }
                    i = end;
                }
                if !staged.is_empty() {
                    sink.write_block(&staged, out_len, hl)?;
                }
            } else {
                stream_chunks(traces.len(), per, out_len, hl, sink, |first, buf| {
                    let count = buf.len() / out_len;
                    let slice = &traces[first..first + count];
                    let mut runs: Vec<(u64, usize)> = Vec::new();
                    let mut i = 0usize;
                    while i < count {
                        let t0 = slice[i];
                        let mut end = i + 1;
                        while end < count && slice[end] == t0 + (end - i) as u64 {
                            end += 1;
                        }
                        runs.push((t0, end - i));
                        i = end;
                    }
                    if runs.len() <= 4 {
                        let mut off = 0usize;
                        for (t0, len) in runs {
                            let bytes = len * out_len;
                            file.reader()
                                .read_at(layout.trace_offset(t0), &mut buf[off..off + bytes])?;
                            off += bytes;
                        }
                        Ok(())
                    } else {
                        let mut parts: Vec<(u64, &mut [u8])> = Vec::with_capacity(runs.len());
                        let mut rest = buf;
                        for (t0, len) in runs {
                            let (head, tail) = rest.split_at_mut(len * out_len);
                            parts.push((t0, head));
                            rest = tail;
                        }
                        parts.into_par_iter().try_for_each(|(t0, dst)| {
                            file.reader().read_at(layout.trace_offset(t0), dst)
                        })
                    }
                })?;
            }
        }
    } else if let Some(all) = all {
        let kept_u16 = u16::try_from(kept).unwrap_or(0);
        let kept_bytes = kept * w;
        let sample_shift = hl + window.start * w;
        stream(traces.len(), out_len, hl, budget, sink, |i, out| {
            let off = usize::try_from(layout.trace_offset(traces[i]))
                .map_err(|_| invalid("offset does not fit"))?;
            if !cut {
                let hi = off.checked_add(out_len).ok_or_else(eof_err)?;
                let src = all.get(off..hi).ok_or_else(eof_err)?;
                out.copy_from_slice(src);
            } else {
                let (head, body) = out.split_at_mut(hl);
                let h_hi = off.checked_add(hl).ok_or_else(eof_err)?;
                head.copy_from_slice(all.get(off..h_hi).ok_or_else(eof_err)?);
                let s_lo = off.checked_add(sample_shift).ok_or_else(eof_err)?;
                let s_hi = s_lo.checked_add(kept_bytes).ok_or_else(eof_err)?;
                body.copy_from_slice(all.get(s_lo..s_hi).ok_or_else(eof_err)?);
                endian::put_u16(head, NS, kept_u16, endian);
            }
            move_delay(&mut out[..hl], endian, shift_us, crop.rezero_time)
        })?;
    } else {
        let kept_u16 = u16::try_from(kept).unwrap_or(0);
        stream(traces.len(), out_len, hl, budget, sink, |i, out| {
            let off = layout.trace_offset(traces[i]);
            if !cut {
                file.reader().read_at(off, out)?;
            } else {
                let (head, body) = out.split_at_mut(hl);
                file.reader().read_at(off, head)?;
                let at = off + hl as u64 + (window.start * w) as u64;
                file.reader().read_at(at, body)?;
                endian::put_u16(head, NS, kept_u16, endian);
            }
            move_delay(&mut out[..hl], endian, shift_us, crop.rezero_time)
        })?;
    }
    sink.finish()?;
    Ok(traces.len() as u64)
}

/// Rewrite the delay (bytes 109-110) for a window that starts `shift_us` later.
///
/// The delay is in milliseconds times the time scalar (bytes 215-216: positive
/// multiplies, negative divides, zero means one). The current scalar is kept
/// when it can express the new delay exactly. Otherwise the first scalar in
/// 1, -10, -100, -1000, -10000, 10, 100, 1000, 10000 that can is written.
fn move_delay(head: &mut [u8], endian: Endian, shift_us: i64, rezero: bool) -> Result<()> {
    if rezero {
        endian::put_i16(head, DELAY, 0, endian);
        return Ok(());
    }
    if shift_us == 0 {
        return Ok(());
    }
    let raw = endian::i16_at(head, DELAY, endian);
    let scalar = endian::i16_at(head, TIME_SCALAR, endian);
    let current = if scalar == 0 { 1 } else { scalar };
    let candidates = [
        current, 1i16, -10, -100, -1000, -10000, 10, 100, 1000, 10000,
    ];

    // Fast path in i64 (avoids i128 division for all realistic delays).
    let (mul64, div64) = scale_i64(scalar);
    if let Some(num) = i64::from(raw)
        .checked_mul(1000 * mul64)
        .and_then(|a| shift_us.checked_mul(div64).and_then(|b| a.checked_add(b)))
    {
        let den = div64;
        let mut i64_complete = true;
        for cand in candidates {
            let (m, d) = scale_i64(cand);
            let Some(top) = num.checked_mul(d) else {
                i64_complete = false;
                break;
            };
            let bottom = den * 1000 * m;
            if top % bottom != 0 {
                continue;
            }
            let Ok(value) = i16::try_from(top / bottom) else {
                continue;
            };
            endian::put_i16(head, DELAY, value, endian);
            if cand != current {
                endian::put_i16(head, TIME_SCALAR, cand, endian);
            }
            return Ok(());
        }
        if i64_complete {
            return Err(invalid(format!(
                "the cropped delay ({num}/{den} us) does not fit the 16-bit delay word with any time scalar"
            )));
        }
    }

    // Fallback in i128 when shift_us * scalar exceeds i64.
    let (mul, div) = scale_i128(scalar);
    let num = i128::from(raw) * 1000 * mul + i128::from(shift_us) * div;
    let den = div;
    for cand in candidates {
        // One raw unit of `cand` is 1000 * m / d microseconds.
        let (m, d) = scale_i128(cand);
        let top = num * d;
        let bottom = den * 1000 * m;
        if top % bottom != 0 {
            continue;
        }
        let Ok(value) = i16::try_from(top / bottom) else {
            continue;
        };
        endian::put_i16(head, DELAY, value, endian);
        if cand != current {
            endian::put_i16(head, TIME_SCALAR, cand, endian);
        }
        return Ok(());
    }
    Err(invalid(format!(
        "the cropped delay ({num}/{den} us) does not fit the 16-bit delay word with any time scalar"
    )))
}

#[inline]
fn scale_i64(scalar: i16) -> (i64, i64) {
    match scalar {
        0 => (1, 1),
        s if s > 0 => (i64::from(s), 1),
        s => (1, -i64::from(s)),
    }
}

#[inline]
fn scale_i128(scalar: i16) -> (i128, i128) {
    match scalar {
        0 => (1, 1),
        s if s > 0 => (i128::from(s), 1),
        s => (1, -i128::from(s)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn head(delay: i16, scalar: i16) -> Vec<u8> {
        let mut h = vec![0u8; 240];
        endian::put_i16(&mut h, DELAY, delay, Endian::Big);
        endian::put_i16(&mut h, TIME_SCALAR, scalar, Endian::Big);
        h
    }

    fn read(h: &[u8]) -> (i16, i16) {
        (
            endian::i16_at(h, DELAY, Endian::Big),
            endian::i16_at(h, TIME_SCALAR, Endian::Big),
        )
    }

    #[test]
    fn delay_moves_in_milliseconds() {
        let mut h = head(0, 0);
        move_delay(&mut h, Endian::Big, 40_000, false).unwrap();
        assert_eq!(read(&h), (40, 0));
    }

    #[test]
    fn delay_keeps_a_negative_scalar() {
        let mut h = head(10000, -10);
        move_delay(&mut h, Endian::Big, 2_000, false).unwrap();
        assert_eq!(read(&h), (10020, -10));
    }

    #[test]
    fn delay_picks_a_scalar_for_fractions() {
        let mut h = head(4, 0);
        move_delay(&mut h, Endian::Big, 500, false).unwrap();
        assert_eq!(read(&h), (45, -10));
    }

    #[test]
    fn rezero_clears_delay() {
        let mut h = head(1234, -10);
        move_delay(&mut h, Endian::Big, 4_000, true).unwrap();
        assert_eq!(read(&h), (0, -10));
    }
}
