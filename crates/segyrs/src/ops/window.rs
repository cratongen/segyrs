use rayon::prelude::*;

use crate::endian::{self, Endian};
use crate::error::Result;
use crate::file::{File, ReadAt};
use crate::ops::{borrow_window, check_traces, invalid, odd_pairwise};
use crate::sample::{self, SampleFormat, Samples, SamplesMut};

/// Sample windows, one row of `width` samples per requested trace.
///
/// `valid` has one flag per output sample. It is false where the window runs
/// past the first or last sample of the trace; those samples hold zero.
#[derive(Clone, Debug)]
pub struct Window {
    pub samples: Samples,
    pub width: usize,
    pub valid: Vec<bool>,
}

#[inline(always)]
fn prefetch_at(all: &[u8], off: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
        if off < all.len() {
            // SAFETY: `off < all.len()` is in bounds and `_mm_prefetch` is a
            // non-faulting hint available on all x86_64 CPUs.
            unsafe {
                _mm_prefetch(all.as_ptr().add(off).cast::<i8>(), _MM_HINT_T0);
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (all, off);
}

fn gather_mmap_slice<T: Send>(
    traces: &[u64],
    dst: &mut [T],
    all: &[u8],
    base: usize,
    stride: usize,
    decode_one: impl Fn(&[u8], usize) -> T + Sync,
) {
    const CHUNK: usize = 4096;
    const PREFETCH_DIST: usize = 16;
    let run_chunk = |tr: &[u64], out: &mut [T]| {
        let len = tr.len();
        for (i, (slot, &t)) in out.iter_mut().zip(tr).enumerate() {
            if i + PREFETCH_DIST < len {
                prefetch_at(all, base + tr[i + PREFETCH_DIST] as usize * stride);
            }
            *slot = decode_one(all, base + t as usize * stride);
        }
    };
    if traces.len() < 8192 {
        run_chunk(traces, dst);
    } else {
        traces
            .par_chunks(CHUNK)
            .zip(dst.par_chunks_mut(CHUNK))
            .for_each(|(tr, out)| run_chunk(tr, out));
    }
}

fn gather_mmap_ibm(
    traces: &[u64],
    dst: &mut [f32],
    all: &[u8],
    base: usize,
    stride: usize,
    endian: Endian,
) {
    const CHUNK: usize = 4096;
    let run_chunk = |tr: &[u64], out: &mut [f32]| {
        let mut pack = [0u8; 32];
        let len = tr.len();
        let mut i = 0usize;
        while i + 8 <= len {
            if i + 24 <= len {
                for &pt in &tr[i + 16..i + 24] {
                    prefetch_at(all, base + pt as usize * stride);
                }
            }
            for (slot, &t) in pack.chunks_exact_mut(4).zip(&tr[i..i + 8]) {
                let off = base + t as usize * stride;
                slot.copy_from_slice(&all[off..off + 4]);
            }
            sample::decode_ibm_f32_slice(&pack, endian, &mut out[i..i + 8]);
            i += 8;
        }
        if i < len {
            let rem = len - i;
            for (slot, &t) in pack[..rem * 4].chunks_exact_mut(4).zip(&tr[i..]) {
                let off = base + t as usize * stride;
                slot.copy_from_slice(&all[off..off + 4]);
            }
            sample::decode_ibm_f32_slice(&pack[..rem * 4], endian, &mut out[i..]);
        }
    };
    if traces.len() < 8192 {
        run_chunk(traces, dst);
    } else {
        traces
            .par_chunks(CHUNK)
            .zip(dst.par_chunks_mut(CHUNK))
            .for_each(|(tr, out)| run_chunk(tr, out));
    }
}

/// One vertical sample from each trace (S-10).
///
/// Each trace costs one read of one sample, in parallel. The other samples
/// are not read.
pub fn time_slice<R: ReadAt>(file: &File<R>, traces: &[u64], sample: usize) -> Result<Samples> {
    let layout = file.layout();
    let ns = layout.n_samples as usize;
    if sample >= ns {
        return Err(invalid(format!("sample {sample} is outside 0..{ns}")));
    }
    let _ra = file.readahead_for(traces.len());
    check_traces(file, traces)?;
    let format = file.format();
    let n = traces.len();
    let mut samples = sample::empty_samples(format, n);
    if n == 0 {
        return Ok(samples);
    }
    let endian = file.endian();
    let gain = file.gain();
    let w = format.width();
    let rel_off = layout.header_len() as u64 + (sample * w) as u64;

    if let Some(all) = file.reader().as_bytes().filter(|_| !odd_pairwise(file)) {
        let last_end = layout
            .trace_offset(layout.n_traces - 1)
            .checked_add(rel_off + w as u64)
            .and_then(|e| usize::try_from(e).ok());
        if last_end.is_some_and(|e| e <= all.len()) {
            let base = (layout.data_start + rel_off) as usize;
            let stride = layout.stride() as usize;
            match (format, &mut samples) {
                (SampleFormat::IbmFloat32, Samples::F32(dst)) => {
                    gather_mmap_ibm(traces, dst, all, base, stride, endian);
                }
                (SampleFormat::IeeeFloat32, Samples::F32(dst)) => {
                    gather_mmap_slice(traces, dst, all, base, stride, |b, o| {
                        f32::from_bits(endian::u32_at(b, o, endian))
                    });
                }
                (SampleFormat::IeeeFloat64, Samples::F64(dst)) => {
                    gather_mmap_slice(traces, dst, all, base, stride, |b, o| {
                        endian::f64_at(b, o, endian)
                    });
                }
                (SampleFormat::FixedGain, Samples::F64(dst)) => {
                    let g = gain.expect("format 4 gain checked before decode");
                    gather_mmap_slice(traces, dst, all, base, stride, |b, o| {
                        sample::decode_fixed_gain(sample::logical_word(&b[o..o + 4], endian), g)
                    });
                }
                (SampleFormat::Int8, Samples::I8(dst)) => {
                    gather_mmap_slice(traces, dst, all, base, stride, |b, o| b[o] as i8);
                }
                (SampleFormat::Uint8, Samples::U8(dst)) => {
                    gather_mmap_slice(traces, dst, all, base, stride, |b, o| b[o]);
                }
                (SampleFormat::Int16, Samples::I16(dst)) => {
                    gather_mmap_slice(traces, dst, all, base, stride, |b, o| {
                        endian::i16_at(b, o, endian)
                    });
                }
                (SampleFormat::Uint16, Samples::U16(dst)) => {
                    gather_mmap_slice(traces, dst, all, base, stride, |b, o| {
                        endian::u16_at(b, o, endian)
                    });
                }
                (SampleFormat::Int24, Samples::I32(dst)) => {
                    let little = endian == Endian::Little;
                    gather_mmap_slice(traces, dst, all, base, stride, |b, o| {
                        let u = if little {
                            (u32::from(b[o + 2]) << 16)
                                | (u32::from(b[o + 1]) << 8)
                                | u32::from(b[o])
                        } else {
                            (u32::from(b[o]) << 16)
                                | (u32::from(b[o + 1]) << 8)
                                | u32::from(b[o + 2])
                        };
                        ((u << 8) as i32) >> 8
                    });
                }
                (SampleFormat::Uint24, Samples::U32(dst)) => {
                    let little = endian == Endian::Little;
                    gather_mmap_slice(traces, dst, all, base, stride, |b, o| {
                        if little {
                            (u32::from(b[o + 2]) << 16)
                                | (u32::from(b[o + 1]) << 8)
                                | u32::from(b[o])
                        } else {
                            (u32::from(b[o]) << 16)
                                | (u32::from(b[o + 1]) << 8)
                                | u32::from(b[o + 2])
                        }
                    });
                }
                (SampleFormat::Int32, Samples::I32(dst)) => {
                    gather_mmap_slice(traces, dst, all, base, stride, |b, o| {
                        endian::i32_at(b, o, endian)
                    });
                }
                (SampleFormat::Uint32, Samples::U32(dst)) => {
                    gather_mmap_slice(traces, dst, all, base, stride, |b, o| {
                        endian::u32_at(b, o, endian)
                    });
                }
                (SampleFormat::Int64, Samples::I64(dst)) => {
                    gather_mmap_slice(traces, dst, all, base, stride, |b, o| {
                        endian::i64_at(b, o, endian)
                    });
                }
                (SampleFormat::Uint64, Samples::U64(dst)) => {
                    gather_mmap_slice(traces, dst, all, base, stride, |b, o| {
                        endian::u64_at(b, o, endian)
                    });
                }
                _ => unreachable!("sample buffer type does not match the format"),
            }
            return Ok(samples);
        }
    }

    macro_rules! fallback {
        ($v:expr, $var:ident) => {{
            let run_one = |scratch: &mut Vec<u8>, t: u64, slot: &mut _| -> Result<()> {
                let (raw, ord) = borrow_window(file, t, sample, 1, scratch)?;
                sample::decode_into(
                    raw,
                    format,
                    ord,
                    gain,
                    SamplesMut::$var(std::slice::from_mut(slot)),
                );
                Ok(())
            };
            if n < 256 {
                let mut scratch = Vec::new();
                for (&t, slot) in traces.iter().zip($v.iter_mut()) {
                    run_one(&mut scratch, t, slot)?;
                }
            } else {
                traces
                    .par_iter()
                    .zip($v.par_iter_mut())
                    .with_min_len(64)
                    .try_for_each_init(Vec::new, |scratch, (&t, slot)| run_one(scratch, t, slot))?;
            }
        }};
    }
    match &mut samples {
        Samples::I8(v) => fallback!(v, I8),
        Samples::U8(v) => fallback!(v, U8),
        Samples::I16(v) => fallback!(v, I16),
        Samples::U16(v) => fallback!(v, U16),
        Samples::I32(v) => fallback!(v, I32),
        Samples::U32(v) => fallback!(v, U32),
        Samples::I64(v) => fallback!(v, I64),
        Samples::U64(v) => fallback!(v, U64),
        Samples::F32(v) => fallback!(v, F32),
        Samples::F64(v) => fallback!(v, F64),
    }
    Ok(samples)
}

/// A window of `above + 1 + below` samples around a per-trace sample index (S-10).
///
/// `index[i]` belongs to `traces[i]`. An index outside the trace, a negative
/// sentinel for a missing pick for example, gives a row with `valid` false.
pub fn slice_horizon<R: ReadAt>(
    file: &File<R>,
    traces: &[u64],
    index: &[i64],
    above: usize,
    below: usize,
) -> Result<Window> {
    if index.len() != traces.len() {
        return Err(invalid(format!(
            "{} horizon indices for {} traces",
            index.len(),
            traces.len()
        )));
    }
    windows(file, traces, |i| index[i], above, below)
}

fn windows<R: ReadAt>(
    file: &File<R>,
    traces: &[u64],
    centre: impl Fn(usize) -> i64 + Sync,
    above: usize,
    below: usize,
) -> Result<Window> {
    let _ra = file.readahead_for(traces.len());
    check_traces(file, traces)?;
    let width = above
        .checked_add(below)
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| invalid("horizon window width overflows"))?;
    let format = file.format();
    let ns = i64::from(file.layout().n_samples);
    let w = format.width();
    let n = traces.len();
    let row_bytes = width
        .checked_mul(w)
        .ok_or_else(|| invalid("horizon window size overflows"))?;
    n.checked_mul(row_bytes)
        .ok_or_else(|| invalid("horizon window size overflows"))?;
    let valid_len = n
        .checked_mul(width)
        .ok_or_else(|| invalid("horizon window size overflows"))?;

    let mut samples = sample::empty_samples(format, valid_len);
    let mut valid = vec![false; valid_len];
    if n == 0 {
        return Ok(Window {
            samples,
            width,
            valid,
        });
    }
    let gain = file.gain();
    let min_len = (4096 / width.max(1)).max(1);

    macro_rules! fill_rows {
        ($v:expr, $var:ident) => {{
            let fill_one =
                |scratch: &mut Vec<u8>, i: usize, out: &mut [_], ok: &mut [bool]| -> Result<()> {
                    let pick = centre(i);
                    if pick < 0 || pick >= ns {
                        return Ok(());
                    }
                    let first = i128::from(pick) - i128::from(above as u64);
                    let lo = first.max(0);
                    let hi = (first + i128::from(width as u64)).min(i128::from(ns));
                    if lo >= hi {
                        return Ok(());
                    }
                    let count = (hi - lo) as usize;
                    let dst = (lo - first) as usize;
                    let (raw, ord) = borrow_window(file, traces[i], lo as usize, count, scratch)?;
                    sample::decode_into(
                        raw,
                        format,
                        ord,
                        gain,
                        SamplesMut::$var(&mut out[dst..dst + count]),
                    );
                    ok[dst..dst + count].fill(true);
                    Ok(())
                };
            if valid_len < 8192 {
                let mut scratch = Vec::new();
                for (i, (out, ok)) in $v
                    .chunks_exact_mut(width)
                    .zip(valid.chunks_exact_mut(width))
                    .enumerate()
                {
                    fill_one(&mut scratch, i, out, ok)?;
                }
            } else {
                $v.par_chunks_mut(width)
                    .zip(valid.par_chunks_mut(width))
                    .with_min_len(min_len)
                    .enumerate()
                    .try_for_each_init(Vec::new, |scratch, (i, (out, ok))| {
                        fill_one(scratch, i, out, ok)
                    })?;
            }
        }};
    }
    match &mut samples {
        Samples::I8(v) => fill_rows!(v, I8),
        Samples::U8(v) => fill_rows!(v, U8),
        Samples::I16(v) => fill_rows!(v, I16),
        Samples::U16(v) => fill_rows!(v, U16),
        Samples::I32(v) => fill_rows!(v, I32),
        Samples::U32(v) => fill_rows!(v, U32),
        Samples::I64(v) => fill_rows!(v, I64),
        Samples::U64(v) => fill_rows!(v, U64),
        Samples::F32(v) => fill_rows!(v, F32),
        Samples::F64(v) => fill_rows!(v, F64),
    }
    Ok(Window {
        samples,
        width,
        valid,
    })
}
