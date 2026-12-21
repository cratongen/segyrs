//! Sample and header-word encoding: the inverse of `sample::decode_trace`.
//!
//! Every encoder writes big-endian first. Little-endian reverses each word.
//! Pairwise swaps each pair of bytes in the encoded trace, the same operation
//! the reader undoes, so odd widths (int24, int8) follow the reader's rule.

use crate::endian::{self, Endian};
use crate::error::{Error, Result};
use crate::header::{FieldValue, HeaderDtype, HeaderField};
use crate::ops::Round;
use crate::sample::{Gain, SampleFormat, Samples};

/// Largest IBM magnitude: fraction `0xFFFFFF`, exponent 127.
pub const IBM_MAX: u32 = 0x7fff_ffff;

/// A borrowed sample buffer, trace-major, in any numeric type.
///
/// The type that `File::decode` returns for a format is that format's natural
/// type: f32 for IBM and IEEE32, f64 for IEEE64 and format 4, i32 for int32
/// and int24, u32 for uint32 and uint24, and the matching width otherwise.
/// Any other pairing is a conversion with the rules in [`encode_samples`].
#[derive(Clone, Copy, Debug)]
pub enum SampleData<'a> {
    I8(&'a [i8]),
    U8(&'a [u8]),
    I16(&'a [i16]),
    U16(&'a [u16]),
    I32(&'a [i32]),
    U32(&'a [u32]),
    I64(&'a [i64]),
    U64(&'a [u64]),
    F32(&'a [f32]),
    F64(&'a [f64]),
}

macro_rules! each {
    ($self:expr, $v:ident => $body:expr) => {
        match $self {
            SampleData::I8($v) => $body,
            SampleData::U8($v) => $body,
            SampleData::I16($v) => $body,
            SampleData::U16($v) => $body,
            SampleData::I32($v) => $body,
            SampleData::U32($v) => $body,
            SampleData::I64($v) => $body,
            SampleData::U64($v) => $body,
            SampleData::F32($v) => $body,
            SampleData::F64($v) => $body,
        }
    };
}

macro_rules! sample_data_impls {
    ($($var:ident => $name:literal),* $(,)?) => {
        impl<'a> From<&'a Samples> for SampleData<'a> {
            fn from(samples: &'a Samples) -> Self {
                match samples {
                    $(Samples::$var(v) => Self::$var(v),)*
                }
            }
        }

        impl<'a> SampleData<'a> {
            pub fn len(&self) -> usize {
                each!(self, v => v.len())
            }

            pub fn is_empty(&self) -> bool {
                self.len() == 0
            }

            /// Samples `start..end` of the same buffer.
            pub fn slice(&self, start: usize, end: usize) -> SampleData<'a> {
                match *self {
                    $(SampleData::$var(v) => SampleData::$var(&v[start..end]),)*
                }
            }

            /// Name of the element type, for error messages.
            pub fn type_name(&self) -> &'static str {
                match self {
                    $(SampleData::$var(_) => $name,)*
                }
            }
        }
    };
}

sample_data_impls!(
    I8 => "int8",
    U8 => "uint8",
    I16 => "int16",
    U16 => "uint16",
    I32 => "int32",
    U32 => "uint32",
    I64 => "int64",
    U64 => "uint64",
    F32 => "float32",
    F64 => "float64",
);

/// IEEE binary32 to IBM single precision, rounded to nearest, ties to even.
///
/// Every finite f32 is inside the IBM range, so only the precision changes:
/// IBM keeps 21 to 24 significant bits depending on the leading hex digit.
/// Infinity saturates to the largest IBM magnitude ([`IBM_MAX`] with the sign),
/// which `ibm_to_f32` reads back as infinity. NaN has no IBM pattern and
/// returns `None`. Negative zero is `0x80000000`.
#[inline]
pub fn f32_to_ibm(value: f32) -> Option<u32> {
    let bits = value.to_bits();
    let sign = bits & 0x8000_0000;
    let abs = bits & 0x7fff_ffff;
    if abs == 0 {
        return Some(sign);
    }
    let exp = abs >> 23;
    if exp == 255 {
        return if abs == 0x7f80_0000 {
            Some(sign | IBM_MAX)
        } else {
            None
        };
    }
    // |value| = sig * 2^(eff_exp - 150) with 2^23 <= sig < 2^24.
    // IBM exponent E = (eff_exp + 133) >> 2 (always in 27..=96), right shift
    // r = 3 - ((eff_exp + 133) & 3) in 0..=3. Since sig < 2^24 and r == 0 does
    // no rounding, RNE rounding can never carry into bit 24.
    let (sig, t) = if exp != 0 {
        ((abs & 0x007f_ffff) | 0x0080_0000, exp + 133)
    } else {
        let shift = abs.leading_zeros() - 8;
        (abs << shift, 134 - shift)
    };
    let ibm_exp = t >> 2;
    let r = 3 - (t & 3);
    let rounded = if r == 0 {
        sig
    } else {
        let kept = sig >> r;
        let bias = (1u32 << (r - 1)) - 1;
        (sig + bias + (kept & 1)) >> r
    };
    Some(sign | (ibm_exp << 24) | rounded)
}

/// IEEE binary64 to IBM single precision, rounded to nearest, ties to even.
///
/// A finite value above the IBM range (about 7.2e75) returns `None`; it is not
/// clamped. Infinity saturates as in [`f32_to_ibm`]. Values below the smallest
/// normalized IBM number use exponent 0 with an unnormalized fraction and
/// round to zero below `2^-280`.
pub fn f64_to_ibm(value: f64) -> Option<u32> {
    f64_to_ibm_round(value, Round::Nearest)
}

/// IEEE binary64 to IBM single precision with explicit rounding direction.
pub(crate) fn f64_to_ibm_round(value: f64, round: Round) -> Option<u32> {
    if value.is_nan() {
        return None;
    }
    let sign = if value.is_sign_negative() {
        0x8000_0000
    } else {
        0
    };
    if value == 0.0 {
        return Some(sign);
    }
    if value.is_infinite() {
        return Some(sign | IBM_MAX);
    }
    let bits = value.to_bits();
    let raw_exp = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & 0x000f_ffff_ffff_ffff;
    // |value| = m * 2^p with m an integer.
    let (m, p) = if raw_exp == 0 {
        (frac, -1074)
    } else {
        (frac | (1 << 52), raw_exp - 1075)
    };
    let len = 64 - m.leading_zeros() as i32;
    let high = p + len - 1; // |value| is in [2^high, 2^(high+1))
                            // IBM value = F * 2^q, q = 4*(E-64) - 24, F < 2^24. A normalized F has its
                            // top bit at 20..=23, so q is the multiple of 4 in [high-23, high-20].
    let mut q = (high - 23 + 3).div_euclid(4) * 4;
    let mut e = (q + 24) / 4 + 64;
    if e < 0 {
        e = 0;
        q = -280;
    }
    // Magnitude rounding direction: -1 toward zero, 0 nearest ties-to-even, +1 away from zero.
    let dir = match round {
        Round::Nearest => 0,
        Round::Down => {
            if value < 0.0 {
                1
            } else {
                -1
            }
        }
        Round::Up => {
            if value > 0.0 {
                1
            } else {
                -1
            }
        }
    };
    let mut f = round_shift(m, p - q, dir)?;
    if f == 1 << 24 {
        f = 1 << 20;
        e += 1;
    }
    if e > 127 {
        return None;
    }
    if f == 0 {
        return Some(sign);
    }
    Some(sign | ((e as u32) << 24) | f as u32)
}

/// `m * 2^shift` rounded by `dir` (-1 floor, 0 nearest ties-to-even, +1 ceil).
/// `None` if it does not fit u64. Caller ensures `m > 0`.
fn round_shift(m: u64, shift: i32, dir: i8) -> Option<u64> {
    if shift >= 0 {
        if shift >= 64 || m.leading_zeros() < shift as u32 {
            return None;
        }
        return Some(m << shift);
    }
    let down = (-shift) as u32;
    if down > 64 {
        return Some(u64::from(dir > 0));
    }
    if down == 64 {
        return Some(match dir.cmp(&0) {
            std::cmp::Ordering::Less => 0,
            std::cmp::Ordering::Greater => 1,
            // m < 2^64: 0 or 1 (m > 2^63, or m == 2^63 ties to even 0).
            std::cmp::Ordering::Equal => u64::from(m > 1 << 63),
        });
    }
    let kept = m >> down;
    let rem = m & ((1u64 << down) - 1);
    let bump = match dir.cmp(&0) {
        std::cmp::Ordering::Less => false,
        std::cmp::Ordering::Greater => rem != 0,
        std::cmp::Ordering::Equal => {
            let half = 1u64 << (down - 1);
            rem > half || (rem == half && kept & 1 == 1)
        }
    };
    Some(kept + u64::from(bump))
}

/// Format 4 logical word `[0, gain, sign|mag_hi, mag_lo]` for `value`.
///
/// Picks the exponent that keeps the most precision and rounds the 15-bit
/// magnitude to nearest, ties to even. `None` if the value is NaN, infinite,
/// or outside the range the convention can reach.
pub fn encode_fixed_gain(value: f64, gain: Gain) -> Option<[u8; 4]> {
    if !value.is_finite() {
        return None;
    }
    let sign: u8 = if value.is_sign_negative() { 0x80 } else { 0 };
    let mag = value.abs();
    // value = m * 2^k; rev 0 has k = g >= 0, rev 2 has k = -g <= 0.
    let (lo, hi) = match gain {
        Gain::Rev0 => (0, 255),
        Gain::Rev2 => (-255, 0),
    };
    let mut k = if mag == 0.0 {
        lo.max(0).min(hi)
    } else {
        // smallest k with mag / 2^k < 32768
        let mut k = (mag.log2().floor() as i32) - 14;
        while mag / 2f64.powi(k) >= 32767.5 {
            k += 1;
        }
        while k > lo && mag / 2f64.powi(k - 1) < 32767.5 {
            k -= 1;
        }
        k.clamp(lo, hi)
    };
    loop {
        let scaled = mag / 2f64.powi(k);
        let m = scaled.round_ties_even();
        if m <= 32767.0 {
            let m = m as u16;
            let g = match gain {
                Gain::Rev0 => k,
                Gain::Rev2 => -k,
            };
            return Some([0, g as u8, sign | (m >> 8) as u8, m as u8]);
        }
        if k >= hi {
            return None;
        }
        k += 1;
    }
}

/// One sample that cannot be stored in the target format.
#[derive(Debug)]
pub(crate) struct BadSample {
    pub index: usize,
    pub value: String,
}

impl BadSample {
    pub(crate) fn into_error(self, trace: u64, format: SampleFormat) -> Error {
        Error::SampleValue {
            trace,
            sample: self.index as u64,
            value: self.value,
            format: format.name(),
        }
    }
}

const HOST_ENDIAN: Endian = if cfg!(target_endian = "little") {
    Endian::Little
} else {
    Endian::Big
};

#[inline]
fn put_u32_endian(dst: &mut [u8], word: u32, endian: Endian) {
    let bytes = match endian {
        Endian::Big => word.to_be_bytes(),
        Endian::Little => word.to_le_bytes(),
        Endian::Pair => {
            let b = word.to_be_bytes();
            [b[1], b[0], b[3], b[2]]
        }
    };
    dst.copy_from_slice(&bytes);
}

#[inline]
fn put_u16_endian(dst: &mut [u8], word: u16, endian: Endian) {
    let bytes = match endian {
        Endian::Big => word.to_be_bytes(),
        Endian::Little | Endian::Pair => word.to_le_bytes(),
    };
    dst.copy_from_slice(&bytes);
}

#[inline]
fn encode_native_words<T: Copy>(v: &[T], endian: Endian, out: &mut [u8]) {
    let width = std::mem::size_of::<T>();
    let byte_len = std::mem::size_of_val(v);
    debug_assert_eq!(out.len(), byte_len);
    // SAFETY: `encode_native_words` is only invoked for primitive numeric types
    // (`i16`, `u16`, `i32`, `u32`, `f32`, `i64`, `u64`, `f64`) with no padding.
    let src = unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), byte_len) };
    crate::sample::swap_bytes_into(src, out, width, HOST_ENDIAN, endian);
}

/// Exact 32-bit integer to IBM single precision (RNE, zero double rounding).
#[inline]
fn i32_to_ibm(x: i32) -> u32 {
    if x == 0 {
        return 0;
    }
    let sign = if x < 0 { 0x8000_0000 } else { 0 };
    let mag = x.unsigned_abs();
    let high = 31 - mag.leading_zeros();
    let nib = high >> 2;
    let mut ibm_exp = 65 + nib;
    let mut frac = if nib <= 5 {
        mag << (20 - 4 * nib)
    } else {
        let down = 4 * nib - 20;
        let kept = mag >> down;
        let rem = mag & ((1u32 << down) - 1);
        let half = 1u32 << (down - 1);
        let bump = rem > half || (rem == half && (kept & 1) == 1);
        kept + u32::from(bump)
    };
    if frac == (1 << 24) {
        frac = 1 << 20;
        ibm_exp += 1;
    }
    sign | (ibm_exp << 24) | frac
}

fn encode_f32_to_ibm_slice(
    v: &[f32],
    endian: Endian,
    out: &mut [u8],
) -> std::result::Result<(), BadSample> {
    debug_assert_eq!(out.len(), v.len() * 4);
    let mut done = 0usize;
    #[cfg(target_arch = "x86_64")]
    {
        if v.len() >= 8 && std::arch::is_x86_feature_detected!("avx2") {
            let simd = v.len() & !7;
            // SAFETY: `is_x86_feature_detected!("avx2")` was just verified,
            // `simd <= v.len()`, `simd * 4 <= out.len()`, and `simd % 8 == 0`.
            unsafe {
                encode_f32_to_ibm_avx2(&v[..simd], endian, &mut out[..simd * 4])?;
            }
            done = simd;
        }
    }
    if done < v.len() {
        encode_f32_to_ibm_scalar(&v[done..], done, endian, &mut out[done * 4..])?;
    }
    Ok(())
}

fn encode_f32_to_ibm_scalar(
    v: &[f32],
    base_index: usize,
    endian: Endian,
    out: &mut [u8],
) -> std::result::Result<(), BadSample> {
    match endian {
        Endian::Big => {
            for (i, (dst, &x)) in out.chunks_exact_mut(4).zip(v).enumerate() {
                let word = f32_to_ibm(x).ok_or_else(|| bad(base_index + i, x))?;
                dst.copy_from_slice(&word.to_be_bytes());
            }
        }
        Endian::Little => {
            for (i, (dst, &x)) in out.chunks_exact_mut(4).zip(v).enumerate() {
                let word = f32_to_ibm(x).ok_or_else(|| bad(base_index + i, x))?;
                dst.copy_from_slice(&word.to_le_bytes());
            }
        }
        Endian::Pair => {
            for (i, (dst, &x)) in out.chunks_exact_mut(4).zip(v).enumerate() {
                let word = f32_to_ibm(x).ok_or_else(|| bad(base_index + i, x))?;
                let b = word.to_be_bytes();
                dst.copy_from_slice(&[b[1], b[0], b[3], b[2]]);
            }
        }
    }
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn encode_f32_to_ibm_avx2(
    v: &[f32],
    endian: Endian,
    out: &mut [u8],
) -> std::result::Result<(), BadSample> {
    use std::arch::x86_64::{
        __m256i, _mm256_add_epi32, _mm256_and_si256, _mm256_andnot_si256, _mm256_cmpeq_epi32,
        _mm256_loadu_si256, _mm256_or_si256, _mm256_set1_epi32, _mm256_setr_epi8,
        _mm256_setzero_si256, _mm256_shuffle_epi8, _mm256_slli_epi32, _mm256_srli_epi32,
        _mm256_srlv_epi32, _mm256_storeu_si256, _mm256_sub_epi32, _mm256_testz_si256,
    };

    debug_assert_eq!(out.len(), v.len() * 4);
    debug_assert_eq!(v.len() % 8, 0);

    let zero = _mm256_setzero_si256();
    let sign_mask = _mm256_set1_epi32(0x8000_0000_u32 as i32);
    let abs_mask = _mm256_set1_epi32(0x7fff_ffff);
    let frac_mask = _mm256_set1_epi32(0x007f_ffff);
    let implicit_bit = _mm256_set1_epi32(0x0080_0000);
    let c255 = _mm256_set1_epi32(255);
    let c133 = _mm256_set1_epi32(133);
    let c3 = _mm256_set1_epi32(3);

    // Byte 0 of each 32-bit lane holds `r` in 0..=3 and bytes 1..=3 are 0.
    // Because index 0 maps to 0 in both LUTs, `vpshufb` yields the exact
    // 32-bit integer `lut[r]` in every lane.
    let bias_lut = _mm256_setr_epi8(
        0, 0, 1, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0,
    );
    let lsb_lut = _mm256_setr_epi8(
        0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0,
    );
    let shuf_be = _mm256_setr_epi8(
        3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12, 3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8,
        15, 14, 13, 12,
    );
    let shuf_pair = _mm256_setr_epi8(
        2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13, 2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9,
        14, 15, 12, 13,
    );

    let n = v.len();
    let sp = v.as_ptr();
    let dp = out.as_mut_ptr();
    let mut i = 0usize;
    while i < n {
        // SAFETY: `i + 8 <= n`, `v.len() == n`, `out.len() == n * 4`.
        let bits = _mm256_loadu_si256(sp.add(i).cast::<__m256i>());
        let sign = _mm256_and_si256(bits, sign_mask);
        let abs = _mm256_and_si256(bits, abs_mask);
        let exp = _mm256_srli_epi32(abs, 23);

        let is_zero = _mm256_cmpeq_epi32(abs, zero);
        let exp_zero = _mm256_cmpeq_epi32(exp, zero);
        let is_subnormal = _mm256_andnot_si256(is_zero, exp_zero);
        let is_inf_nan = _mm256_cmpeq_epi32(exp, c255);
        let special = _mm256_or_si256(is_subnormal, is_inf_nan);

        if _mm256_testz_si256(special, special) == 0 {
            encode_f32_to_ibm_scalar(&v[i..i + 8], i, endian, &mut out[i * 4..(i + 8) * 4])?;
            i += 8;
            continue;
        }

        let sig = _mm256_or_si256(_mm256_and_si256(abs, frac_mask), implicit_bit);
        let t = _mm256_add_epi32(exp, c133);
        let ibm_exp = _mm256_srli_epi32(t, 2);
        let r = _mm256_sub_epi32(c3, _mm256_and_si256(t, c3));
        let kept = _mm256_srlv_epi32(sig, r);
        let bias = _mm256_shuffle_epi8(bias_lut, r);
        let lsb_en = _mm256_shuffle_epi8(lsb_lut, r);
        let rounded = _mm256_srlv_epi32(
            _mm256_add_epi32(_mm256_add_epi32(sig, bias), _mm256_and_si256(kept, lsb_en)),
            r,
        );
        let mag_word = _mm256_or_si256(_mm256_slli_epi32(ibm_exp, 24), rounded);
        let word = _mm256_or_si256(sign, _mm256_andnot_si256(is_zero, mag_word));
        let ordered = match endian {
            Endian::Big => _mm256_shuffle_epi8(word, shuf_be),
            Endian::Little => word,
            Endian::Pair => _mm256_shuffle_epi8(word, shuf_pair),
        };
        _mm256_storeu_si256(dp.add(i * 4).cast::<__m256i>(), ordered);
        i += 8;
    }
    Ok(())
}

/// Transcode 4-byte float samples directly between `SampleFormat::IbmFloat32`
/// and `SampleFormat::IeeeFloat32` across any byte orders, fusing endian
/// shuffling and conversion in AVX2 registers when available.
#[allow(dead_code)]
pub(crate) fn transcode_ibm_ieee(
    src: &[u8],
    src_format: SampleFormat,
    src_endian: Endian,
    dst: &mut [u8],
    dst_format: SampleFormat,
    dst_endian: Endian,
) -> std::result::Result<(), BadSample> {
    debug_assert_eq!(src.len(), dst.len());
    debug_assert_eq!(src.len() % 4, 0);
    if src_format == dst_format {
        crate::sample::swap_bytes_into(src, dst, 4, src_endian, dst_endian);
        return Ok(());
    }
    let count = src.len() / 4;
    match (src_format, dst_format) {
        (SampleFormat::IbmFloat32, SampleFormat::IeeeFloat32) => {
            let mut done = 0usize;
            #[cfg(target_arch = "x86_64")]
            {
                if count >= 8 && std::arch::is_x86_feature_detected!("avx2") {
                    let simd = count & !7;
                    // SAFETY: `is_x86_feature_detected!("avx2")` was just verified,
                    // `simd * 4 <= src.len() == dst.len()`, and `simd % 8 == 0`.
                    unsafe {
                        transcode_ibm_to_ieee_avx2(
                            &src[..simd * 4],
                            src_endian,
                            &mut dst[..simd * 4],
                            dst_endian,
                        );
                    }
                    done = simd;
                }
            }
            for (s, d) in src[done * 4..]
                .chunks_exact(4)
                .zip(dst[done * 4..].chunks_exact_mut(4))
            {
                let word = read_u32_endian(s, src_endian);
                put_u32_endian(d, crate::sample::ibm_to_f32(word).to_bits(), dst_endian);
            }
            Ok(())
        }
        (SampleFormat::IeeeFloat32, SampleFormat::IbmFloat32) => {
            let mut done = 0usize;
            #[cfg(target_arch = "x86_64")]
            {
                if count >= 8 && std::arch::is_x86_feature_detected!("avx2") {
                    let simd = count & !7;
                    // SAFETY: `is_x86_feature_detected!("avx2")` was just verified,
                    // `simd * 4 <= src.len() == dst.len()`, and `simd % 8 == 0`.
                    unsafe {
                        transcode_ieee_to_ibm_avx2(
                            &src[..simd * 4],
                            src_endian,
                            &mut dst[..simd * 4],
                            dst_endian,
                        )?;
                    }
                    done = simd;
                }
            }
            transcode_ieee_to_ibm_scalar(
                &src[done * 4..],
                done,
                src_endian,
                &mut dst[done * 4..],
                dst_endian,
            )
        }
        _ => unreachable!("transcode_ibm_ieee expects IbmFloat32 and IeeeFloat32"),
    }
}

#[inline]
#[allow(dead_code)]
fn read_u32_endian(s: &[u8], endian: Endian) -> u32 {
    match endian {
        Endian::Big => u32::from_be_bytes([s[0], s[1], s[2], s[3]]),
        Endian::Little => u32::from_le_bytes([s[0], s[1], s[2], s[3]]),
        Endian::Pair => u32::from_be_bytes([s[1], s[0], s[3], s[2]]),
    }
}

#[allow(dead_code)]
fn transcode_ieee_to_ibm_scalar(
    src: &[u8],
    base_index: usize,
    src_endian: Endian,
    dst: &mut [u8],
    dst_endian: Endian,
) -> std::result::Result<(), BadSample> {
    for (i, (s, d)) in src.chunks_exact(4).zip(dst.chunks_exact_mut(4)).enumerate() {
        let x = f32::from_bits(read_u32_endian(s, src_endian));
        let word = f32_to_ibm(x).ok_or_else(|| bad(base_index + i, x))?;
        put_u32_endian(d, word, dst_endian);
    }
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(dead_code)]
unsafe fn transcode_ibm_to_ieee_avx2(
    src: &[u8],
    src_endian: Endian,
    dst: &mut [u8],
    dst_endian: Endian,
) {
    use std::arch::x86_64::{
        __m256i, _mm256_and_si256, _mm256_castps_si256, _mm256_castsi256_ps, _mm256_cvtepi32_ps,
        _mm256_loadu_si256, _mm256_max_epi32, _mm256_mul_ps, _mm256_or_ps, _mm256_set1_epi32,
        _mm256_setr_epi8, _mm256_shuffle_epi8, _mm256_slli_epi32, _mm256_srli_epi32,
        _mm256_storeu_si256, _mm256_sub_epi32,
    };

    let sign_mask = _mm256_set1_epi32(0x8000_0000_u32 as i32);
    let exp_mask = _mm256_set1_epi32(0x7f00_0000);
    let frac_mask = _mm256_set1_epi32(0x00ff_ffff);
    let c13 = _mm256_set1_epi32(13);
    let c1 = _mm256_set1_epi32(1);
    let shuf_be = _mm256_setr_epi8(
        3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12, 3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8,
        15, 14, 13, 12,
    );
    let shuf_pair = _mm256_setr_epi8(
        2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13, 2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9,
        14, 15, 12, 13,
    );

    let len = src.len();
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut off = 0usize;
    while off < len {
        // SAFETY: `off + 32 <= len` and `src.len() == dst.len()`.
        let raw = _mm256_loadu_si256(sp.add(off).cast::<__m256i>());
        let w = match src_endian {
            Endian::Big => _mm256_shuffle_epi8(raw, shuf_be),
            Endian::Little => raw,
            Endian::Pair => _mm256_shuffle_epi8(raw, shuf_pair),
        };
        let sign = _mm256_and_si256(w, sign_mask);
        let frac = _mm256_and_si256(w, frac_mask);
        let f = _mm256_cvtepi32_ps(frac);
        let e2 = _mm256_srli_epi32(_mm256_and_si256(w, exp_mask), 23);
        let half_e = _mm256_max_epi32(_mm256_sub_epi32(e2, c13), c1);
        let scale = _mm256_castsi256_ps(_mm256_slli_epi32(half_e, 23));
        let mag = _mm256_mul_ps(_mm256_mul_ps(f, scale), scale);
        let res = _mm256_castps_si256(_mm256_or_ps(mag, _mm256_castsi256_ps(sign)));
        let ordered = match dst_endian {
            Endian::Big => _mm256_shuffle_epi8(res, shuf_be),
            Endian::Little => res,
            Endian::Pair => _mm256_shuffle_epi8(res, shuf_pair),
        };
        _mm256_storeu_si256(dp.add(off).cast::<__m256i>(), ordered);
        off += 32;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(dead_code)]
unsafe fn transcode_ieee_to_ibm_avx2(
    src: &[u8],
    src_endian: Endian,
    dst: &mut [u8],
    dst_endian: Endian,
) -> std::result::Result<(), BadSample> {
    use std::arch::x86_64::{
        __m256i, _mm256_add_epi32, _mm256_and_si256, _mm256_andnot_si256, _mm256_cmpeq_epi32,
        _mm256_loadu_si256, _mm256_or_si256, _mm256_set1_epi32, _mm256_setr_epi8,
        _mm256_setzero_si256, _mm256_shuffle_epi8, _mm256_slli_epi32, _mm256_srli_epi32,
        _mm256_srlv_epi32, _mm256_storeu_si256, _mm256_sub_epi32, _mm256_testz_si256,
    };

    let zero = _mm256_setzero_si256();
    let sign_mask = _mm256_set1_epi32(0x8000_0000_u32 as i32);
    let abs_mask = _mm256_set1_epi32(0x7fff_ffff);
    let frac_mask = _mm256_set1_epi32(0x007f_ffff);
    let implicit_bit = _mm256_set1_epi32(0x0080_0000);
    let c255 = _mm256_set1_epi32(255);
    let c133 = _mm256_set1_epi32(133);
    let c3 = _mm256_set1_epi32(3);
    let bias_lut = _mm256_setr_epi8(
        0, 0, 1, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0,
    );
    let lsb_lut = _mm256_setr_epi8(
        0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0,
    );
    let shuf_be = _mm256_setr_epi8(
        3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12, 3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8,
        15, 14, 13, 12,
    );
    let shuf_pair = _mm256_setr_epi8(
        2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13, 2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9,
        14, 15, 12, 13,
    );

    let len = src.len();
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut off = 0usize;
    while off < len {
        // SAFETY: `off + 32 <= len` and `src.len() == dst.len()`.
        let raw = _mm256_loadu_si256(sp.add(off).cast::<__m256i>());
        let bits = match src_endian {
            Endian::Big => _mm256_shuffle_epi8(raw, shuf_be),
            Endian::Little => raw,
            Endian::Pair => _mm256_shuffle_epi8(raw, shuf_pair),
        };
        let sign = _mm256_and_si256(bits, sign_mask);
        let abs = _mm256_and_si256(bits, abs_mask);
        let exp = _mm256_srli_epi32(abs, 23);

        let is_zero = _mm256_cmpeq_epi32(abs, zero);
        let exp_zero = _mm256_cmpeq_epi32(exp, zero);
        let is_subnormal = _mm256_andnot_si256(is_zero, exp_zero);
        let is_inf_nan = _mm256_cmpeq_epi32(exp, c255);
        let special = _mm256_or_si256(is_subnormal, is_inf_nan);

        if _mm256_testz_si256(special, special) == 0 {
            transcode_ieee_to_ibm_scalar(
                &src[off..off + 32],
                off / 4,
                src_endian,
                &mut dst[off..off + 32],
                dst_endian,
            )?;
            off += 32;
            continue;
        }

        let sig = _mm256_or_si256(_mm256_and_si256(abs, frac_mask), implicit_bit);
        let t = _mm256_add_epi32(exp, c133);
        let ibm_exp = _mm256_srli_epi32(t, 2);
        let r = _mm256_sub_epi32(c3, _mm256_and_si256(t, c3));
        let kept = _mm256_srlv_epi32(sig, r);
        let bias = _mm256_shuffle_epi8(bias_lut, r);
        let lsb_en = _mm256_shuffle_epi8(lsb_lut, r);
        let rounded = _mm256_srlv_epi32(
            _mm256_add_epi32(_mm256_add_epi32(sig, bias), _mm256_and_si256(kept, lsb_en)),
            r,
        );
        let mag_word = _mm256_or_si256(_mm256_slli_epi32(ibm_exp, 24), rounded);
        let word = _mm256_or_si256(sign, _mm256_andnot_si256(is_zero, mag_word));
        let ordered = match dst_endian {
            Endian::Big => _mm256_shuffle_epi8(word, shuf_be),
            Endian::Little => word,
            Endian::Pair => _mm256_shuffle_epi8(word, shuf_pair),
        };
        _mm256_storeu_si256(dp.add(off).cast::<__m256i>(), ordered);
        off += 32;
    }
    Ok(())
}

/// Encode `data` as `format` in `endian` into `out`, which holds exactly
/// `data.len() * format.width()` bytes.
///
/// The natural type of a format (see [`SampleData`]) is stored exactly, apart
/// from IBM, which rounds an f32 to nearest. Other pairings convert:
/// - float targets (IBM, IEEE32, IEEE64, format 4) round to nearest, ties to
///   even. A finite value beyond the target range is an error, and so is NaN
///   for IBM and format 4. Infinity saturates for IBM.
/// - integer targets accept only values that are whole and in range. A
///   fraction, NaN, infinity, or an out-of-range value is an error. Nothing
///   is truncated or clamped.
pub(crate) fn encode_samples(
    data: SampleData<'_>,
    format: SampleFormat,
    endian: Endian,
    gain: Option<Gain>,
    out: &mut [u8],
) -> std::result::Result<(), BadSample> {
    let width = format.width();
    debug_assert_eq!(out.len(), data.len() * width);
    match (format, data) {
        (SampleFormat::IbmFloat32, SampleData::F32(v)) => {
            return encode_f32_to_ibm_slice(v, endian, out);
        }
        (SampleFormat::IeeeFloat32, SampleData::F32(v)) => {
            encode_native_words(v, endian, out);
            return Ok(());
        }
        (SampleFormat::IeeeFloat64, SampleData::F64(v)) => {
            encode_native_words(v, endian, out);
            return Ok(());
        }
        (SampleFormat::Int32, SampleData::I32(v)) => {
            encode_native_words(v, endian, out);
            return Ok(());
        }
        (SampleFormat::Uint32, SampleData::U32(v)) => {
            encode_native_words(v, endian, out);
            return Ok(());
        }
        (SampleFormat::Int16, SampleData::I16(v)) => {
            encode_native_words(v, endian, out);
            return Ok(());
        }
        (SampleFormat::Uint16, SampleData::U16(v)) => {
            encode_native_words(v, endian, out);
            return Ok(());
        }
        (SampleFormat::Int64, SampleData::I64(v)) => {
            encode_native_words(v, endian, out);
            return Ok(());
        }
        (SampleFormat::Uint64, SampleData::U64(v)) => {
            encode_native_words(v, endian, out);
            return Ok(());
        }
        (SampleFormat::Int8, SampleData::I8(v)) => {
            // SAFETY: `i8` and `u8` have identical layout (size 1, align 1, no padding).
            let src = unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len()) };
            out.copy_from_slice(src);
            if endian == Endian::Pair {
                endian::pair_swap(out);
            }
            return Ok(());
        }
        (SampleFormat::Uint8, SampleData::U8(v)) => {
            out.copy_from_slice(v);
            if endian == Endian::Pair {
                endian::pair_swap(out);
            }
            return Ok(());
        }
        // Direct fast paths for common cross-type conversions (single-pass endian).
        (SampleFormat::IbmFloat32, SampleData::F64(v)) => {
            for (i, (dst, &x)) in out.chunks_exact_mut(4).zip(v).enumerate() {
                let word = f64_to_ibm(x).ok_or_else(|| bad(i, x))?;
                put_u32_endian(dst, word, endian);
            }
            return Ok(());
        }
        (SampleFormat::IeeeFloat32, SampleData::F64(v)) => {
            for (i, (dst, &x)) in out.chunks_exact_mut(4).zip(v).enumerate() {
                let g = x as f32;
                if x.is_finite() && g.is_infinite() {
                    return Err(bad(i, x));
                }
                put_u32_endian(dst, g.to_bits(), endian);
            }
            return Ok(());
        }
        (SampleFormat::IbmFloat32, SampleData::I16(v)) => {
            // Every i16 has <= 15 magnitude bits and is exact in f32 and IBM.
            let mut buf = [0.0_f32; 256];
            for (chunk, dst) in v.chunks(256).zip(out.chunks_mut(256 * 4)) {
                let n = chunk.len();
                for (b, &x) in buf[..n].iter_mut().zip(chunk) {
                    *b = f32::from(x);
                }
                encode_f32_to_ibm_slice(&buf[..n], endian, dst)?;
            }
            return Ok(());
        }
        (SampleFormat::IeeeFloat32, SampleData::I16(v)) => {
            for (dst, &x) in out.chunks_exact_mut(4).zip(v) {
                put_u32_endian(dst, f32::from(x).to_bits(), endian);
            }
            return Ok(());
        }
        (SampleFormat::IbmFloat32, SampleData::I32(v)) => {
            for (dst, &x) in out.chunks_exact_mut(4).zip(v) {
                put_u32_endian(dst, i32_to_ibm(x), endian);
            }
            return Ok(());
        }
        (SampleFormat::IeeeFloat32, SampleData::I32(v)) => {
            for (dst, &x) in out.chunks_exact_mut(4).zip(v) {
                put_u32_endian(dst, (x as f32).to_bits(), endian);
            }
            return Ok(());
        }
        (SampleFormat::Int16, SampleData::F32(v)) => {
            for (i, (dst, &x)) in out.chunks_exact_mut(2).zip(v).enumerate() {
                if !((-32_768.0_f32..=32_767.0_f32).contains(&x) && x.fract() == 0.0) {
                    return Err(bad(i, x));
                }
                put_u16_endian(dst, (x as i16) as u16, endian);
            }
            return Ok(());
        }
        (SampleFormat::Int32, SampleData::F32(v)) => {
            for (i, (dst, &x)) in out.chunks_exact_mut(4).zip(v).enumerate() {
                // Note: 2^31 - 1 rounds to 2^31 in f32, so `< 2^31` is the exact
                // upper bound for representable i32 values in f32.
                if !((-2_147_483_648.0_f32..2_147_483_648.0_f32).contains(&x) && x.fract() == 0.0) {
                    return Err(bad(i, x));
                }
                put_u32_endian(dst, (x as i32) as u32, endian);
            }
            return Ok(());
        }
        _ => {
            let little = endian == Endian::Little;
            each!(data, v => encode_converted(v, format, little, gain, out)?);
        }
    }
    if endian == Endian::Pair {
        endian::pair_swap(out);
    }
    Ok(())
}

fn bad(index: usize, value: impl std::fmt::Display) -> BadSample {
    BadSample {
        index,
        value: value.to_string(),
    }
}

#[inline]
fn put<const N: usize>(dst: &mut [u8], mut be: [u8; N], little: bool) {
    if little {
        be.reverse();
    }
    dst.copy_from_slice(&be);
}

/// A sample value before it meets the target format.
#[derive(Clone, Copy)]
pub(crate) enum Num {
    Int(i128),
    Float(f64),
}

impl std::fmt::Display for Num {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Num::Int(i) => write!(f, "{i}"),
            Num::Float(x) => write!(f, "{x}"),
        }
    }
}

impl Num {
    fn as_f64(self) -> f64 {
        match self {
            Num::Int(i) => i as f64,
            Num::Float(x) => x,
        }
    }

    /// The exact integer, or `None` for a fraction, NaN, or infinity.
    pub(crate) fn as_int(self) -> Option<i128> {
        match self {
            Num::Int(i) => Some(i),
            Num::Float(x) => {
                if x.is_finite() && x.fract() == 0.0 && x.abs() < 1.7e38 {
                    Some(x as i128)
                } else {
                    None
                }
            }
        }
    }
}

pub(crate) trait ToNum: Copy {
    fn num(self) -> Num;
}

macro_rules! to_num_int {
    ($($t:ty),*) => {$(
        impl ToNum for $t {
            #[inline]
            fn num(self) -> Num { Num::Int(self as i128) }
        }
    )*};
}
to_num_int!(i8, u8, i16, u16, i32, u32, i64, u64);

impl ToNum for f32 {
    #[inline]
    fn num(self) -> Num {
        Num::Float(f64::from(self))
    }
}

impl ToNum for f64 {
    #[inline]
    fn num(self) -> Num {
        Num::Float(self)
    }
}

fn encode_converted<T: ToNum + std::fmt::Display>(
    v: &[T],
    format: SampleFormat,
    little: bool,
    gain: Option<Gain>,
    out: &mut [u8],
) -> std::result::Result<(), BadSample> {
    match format {
        SampleFormat::IbmFloat32 => {
            for (i, (dst, &x)) in out.chunks_exact_mut(4).zip(v).enumerate() {
                let word = f64_to_ibm(x.num().as_f64()).ok_or_else(|| bad(i, x))?;
                put(dst, word.to_be_bytes(), little);
            }
        }
        SampleFormat::IeeeFloat32 => {
            for (i, (dst, &x)) in out.chunks_exact_mut(4).zip(v).enumerate() {
                let f = x.num().as_f64();
                let g = f as f32;
                if f.is_finite() && g.is_infinite() {
                    return Err(bad(i, x));
                }
                put(dst, g.to_bits().to_be_bytes(), little);
            }
        }
        SampleFormat::IeeeFloat64 => {
            for (dst, &x) in out.chunks_exact_mut(8).zip(v) {
                put(dst, x.num().as_f64().to_bits().to_be_bytes(), little);
            }
        }
        SampleFormat::FixedGain => {
            if v.is_empty() {
                return Ok(());
            }
            let gain = gain.ok_or_else(|| BadSample {
                index: 0,
                value: "format 4 needs a gain convention".into(),
            })?;
            for (i, (dst, &x)) in out.chunks_exact_mut(4).zip(v).enumerate() {
                let word = encode_fixed_gain(x.num().as_f64(), gain).ok_or_else(|| bad(i, x))?;
                put(dst, word, little);
            }
        }
        _ => {
            let width = format.width();
            for (i, (dst, &x)) in out.chunks_exact_mut(width).zip(v).enumerate() {
                let int = x.num().as_int().ok_or_else(|| bad(i, x))?;
                put_int(dst, int, format, little).ok_or_else(|| bad(i, x))?;
            }
        }
    }
    Ok(())
}

pub(crate) fn put_int(dst: &mut [u8], v: i128, format: SampleFormat, little: bool) -> Option<()> {
    macro_rules! int_word {
        ($ty:ty) => {
            put(dst, <$ty>::try_from(v).ok()?.to_be_bytes(), little)
        };
    }
    match format {
        SampleFormat::Int8 => dst[0] = i8::try_from(v).ok()? as u8,
        SampleFormat::Uint8 => dst[0] = u8::try_from(v).ok()?,
        SampleFormat::Int16 => int_word!(i16),
        SampleFormat::Uint16 => int_word!(u16),
        SampleFormat::Int32 => int_word!(i32),
        SampleFormat::Uint32 => int_word!(u32),
        SampleFormat::Int64 => int_word!(i64),
        SampleFormat::Uint64 => int_word!(u64),
        SampleFormat::Int24 => {
            if !(-(1 << 23)..1 << 23).contains(&v) {
                return None;
            }
            let b = (v as i32).to_be_bytes();
            put(dst, [b[1], b[2], b[3]], little);
        }
        SampleFormat::Uint24 => {
            if !(0..1 << 24).contains(&v) {
                return None;
            }
            let b = (v as u32).to_be_bytes();
            put(dst, [b[1], b[2], b[3]], little);
        }
        _ => return None,
    }
    Some(())
}

/// Turn file-order sample bytes into big-endian order, or back. The operation
/// is its own inverse: reverse each word, or swap each byte pair of the trace.
pub(crate) fn reorder_samples(buf: &mut [u8], width: usize, endian: Endian) {
    reorder_samples_between(buf, width, endian, Endian::Big);
}

/// Move sample bytes of `width` bytes per sample from `from` byte order to
/// `to` byte order in place, using single-pass AVX2 `vpshufb` when available.
#[allow(dead_code)]
pub(crate) fn reorder_samples_between(bytes: &mut [u8], width: usize, from: Endian, to: Endian) {
    crate::sample::swap_bytes_in_place(bytes, width, from, to);
}

/// Values for one trace-header field, one per trace, in any integer or float type.
#[derive(Clone, Copy, Debug)]
pub enum HeaderValues<'a> {
    I8(&'a [i8]),
    I16(&'a [i16]),
    I32(&'a [i32]),
    I64(&'a [i64]),
    U16(&'a [u16]),
    U32(&'a [u32]),
    F64(&'a [f64]),
    /// Coordinates in real units, stored as the integer that `apply_scalar`
    /// turns back into the value: a negative scalar multiplies on write, a
    /// positive scalar divides, and zero means 1 (X-24).
    Scaled {
        values: &'a [f64],
        scalars: Scalars<'a>,
    },
    /// One value on every trace.
    Fill(i64),
}

/// The scalar behind [`HeaderValues::Scaled`].
#[derive(Clone, Copy, Debug)]
pub enum Scalars<'a> {
    One(i16),
    PerTrace(&'a [i16]),
}

impl HeaderValues<'_> {
    /// Number of values, `None` for [`HeaderValues::Fill`].
    pub fn count(&self) -> Option<usize> {
        macro_rules! slice_len {
            ($($var:ident),*) => {
                match self {
                    $(Self::$var(v) => Some(v.len()),)*
                    Self::Scaled { values, .. } => Some(values.len()),
                    Self::Fill(_) => None,
                }
            };
        }
        slice_len!(I8, I16, I32, I64, U16, U32, F64)
    }

    /// The `i`th value, with the scalar already inverted.
    fn get(&self, i: usize) -> std::result::Result<Num, String> {
        macro_rules! int_at {
            ($($var:ident),*) => {
                match *self {
                    $(Self::$var(v) => return Ok(Num::Int(v[i].into())),)*
                    Self::F64(v) => return Ok(Num::Float(v[i])),
                    Self::Fill(x) => return Ok(Num::Int(x.into())),
                    Self::Scaled { values, scalars } => (values[i], scalars),
                }
            };
        }
        let (value, scalars) = int_at!(I8, I16, I32, I64, U16, U32);
        let scalar = match scalars {
            Scalars::One(s) => s,
            Scalars::PerTrace(s) => s[i],
        };
        let raw = match scalar {
            0 => value,
            s if s > 0 => value / f64::from(s),
            s => value * -f64::from(s),
        };
        let whole = raw.round();
        let tol = 1e-6_f64.max(raw.abs() * 4.0 * f64::EPSILON);
        if !raw.is_finite() || (raw - whole).abs() > tol {
            return Err(format!(
                "{value} (scalar {scalar} gives {raw}, not a whole number; use a finer scalar)"
            ));
        }
        Ok(Num::Float(whole))
    }
}

fn dtype_name(dtype: HeaderDtype) -> &'static str {
    match dtype {
        HeaderDtype::I8 => "int8",
        HeaderDtype::I16 => "int16",
        HeaderDtype::I32 => "int32",
        HeaderDtype::I64 => "int64",
        HeaderDtype::U16 => "uint16",
        HeaderDtype::U32 => "uint32",
        HeaderDtype::F64 => "float64",
    }
}

pub(crate) fn field_label(field: &HeaderField) -> String {
    match &field.name {
        Some(name) => format!("{name} (byte {})", field.byte),
        None => format!("byte {}", field.byte),
    }
}

/// Encode `values[i]` as `field.dtype`, in `endian`, into `dst` (`dtype.width()` bytes).
pub(crate) fn encode_header_value(
    values: &HeaderValues<'_>,
    i: usize,
    field: &HeaderField,
    endian: Endian,
    dst: &mut [u8],
) -> Result<()> {
    let fail = |value: String| Error::HeaderValue {
        field: field_label(field),
        value,
        dtype: dtype_name(field.dtype),
    };
    let num = values.get(i).map_err(fail)?;
    let value = match field.dtype {
        HeaderDtype::F64 => match num {
            Num::Float(x) => FieldValue::F64(x),
            Num::Int(n) => {
                let x = n as f64;
                if x as i128 != n {
                    return Err(fail(num.to_string()));
                }
                FieldValue::F64(x)
            }
        },
        dtype => {
            let n = num.as_int().ok_or_else(|| fail(num.to_string()))?;
            macro_rules! int_field {
                ($($var:ident => $ty:ty),* $(,)?) => {
                    match dtype {
                        $(HeaderDtype::$var => <$ty>::try_from(n).ok().map(FieldValue::$var),)*
                        HeaderDtype::F64 => unreachable!(),
                    }
                };
            }
            let out =
                int_field!(I8 => i8, I16 => i16, I32 => i32, I64 => i64, U16 => u16, U32 => u32);
            out.ok_or_else(|| fail(num.to_string()))?
        }
    };
    put_field(dst, value, endian);
    Ok(())
}

/// Store one header word in file order. `dst` is exactly the word.
///
/// The byte orders mirror the reader: little reverses the word, pairwise
/// swaps each byte pair of the big-endian word, and one byte is never swapped.
pub fn put_field(dst: &mut [u8], value: FieldValue, endian: Endian) {
    match value {
        FieldValue::I8(x) => dst[0] = x as u8,
        FieldValue::I16(x) => endian::put_i16(dst, 0, x, endian),
        FieldValue::U16(x) => endian::put_u16(dst, 0, x, endian),
        FieldValue::I32(x) => endian::put_i32(dst, 0, x, endian),
        FieldValue::U32(x) => endian::put_u32(dst, 0, x, endian),
        FieldValue::I64(x) => endian::put_i64(dst, 0, x, endian),
        FieldValue::F64(x) => endian::put_f64(dst, 0, x, endian),
    }
}

/// Move a word of `width` bytes from one byte order to another, in place.
pub(crate) fn reorder_word(word: &mut [u8], from: Endian, to: Endian) {
    if from != to && word.len() >= 2 {
        endian::order_bytes(word, from);
        endian::order_bytes(word, to);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sample::ibm_to_f32;

    #[test]
    fn ibm_known_words() {
        assert_eq!(f32_to_ibm(1.0), Some(0x4110_0000));
        assert_eq!(f32_to_ibm(-1.0), Some(0xc110_0000));
        assert_eq!(f32_to_ibm(0.5), Some(0x4080_0000));
        assert_eq!(f32_to_ibm(16.0), Some(0x4210_0000));
        assert_eq!(f32_to_ibm(-118.625), Some(0xc276_a000));
        assert_eq!(f32_to_ibm(0.0), Some(0));
        assert_eq!(f32_to_ibm(-0.0), Some(0x8000_0000));
        assert_eq!(f32_to_ibm(f32::INFINITY), Some(IBM_MAX));
        assert_eq!(f32_to_ibm(f32::NEG_INFINITY), Some(0xffff_ffff));
        assert_eq!(f32_to_ibm(f32::NAN), None);
        assert_eq!(f64_to_ibm(1e80), None);
    }

    #[test]
    fn fixed_gain_round_trip() {
        for gain in [Gain::Rev0, Gain::Rev2] {
            for v in [0.0, 1.0, -3.0, 32767.0, 40.0] {
                let w = encode_fixed_gain(v, gain).unwrap();
                assert_eq!(crate::sample::decode_fixed_gain(w, gain), v, "{v} {gain:?}");
            }
        }
        let w = encode_fixed_gain(0.625, Gain::Rev2).unwrap();
        assert_eq!(crate::sample::decode_fixed_gain(w, Gain::Rev2), 0.625);
        assert!(encode_fixed_gain(0.5, Gain::Rev0).is_some());
        assert!(encode_fixed_gain(f64::NAN, Gain::Rev0).is_none());
    }

    #[test]
    fn ibm_decode_encode_identity_on_normalized_words() {
        // Every exponent that stays a normal f32, several fractions each.
        for exp in 0u32..128 {
            for frac in [
                0x10_0000u32,
                0x10_0001,
                0x7f_ffff,
                0x80_0000,
                0xff_ffff,
                0x12_3456,
            ] {
                for sign in [0, 0x8000_0000u32] {
                    let word = sign | (exp << 24) | frac;
                    let x = ibm_to_f32(word);
                    if !x.is_normal() {
                        continue;
                    }
                    assert_eq!(f32_to_ibm(x), Some(word), "{word:#010x} -> {x}");
                }
            }
        }
    }

    #[test]
    fn ibm_directed_underflow_and_overflow_bounds() {
        for exp in [-281, -292, -300, -1074] {
            let tiny = 2.0_f64.powi(exp);
            assert_eq!(f64_to_ibm_round(tiny, Round::Up), Some(0x0000_0001));
            assert_eq!(f64_to_ibm_round(tiny, Round::Down), Some(0x0000_0000));
            assert_eq!(f64_to_ibm_round(-tiny, Round::Down), Some(0x8000_0001));
            assert_eq!(f64_to_ibm_round(-tiny, Round::Up), Some(0x8000_0000));
        }
        for exp in [253, 500, 1020, 1023] {
            let huge = 2.0_f64.powi(exp);
            assert_eq!(f64_to_ibm_round(huge, Round::Nearest), None);
            assert_eq!(f64_to_ibm_round(huge, Round::Up), None);
            assert_eq!(f64_to_ibm_round(huge, Round::Down), None);
            assert_eq!(f64_to_ibm_round(-huge, Round::Up), None);
            assert_eq!(f64_to_ibm_round(-huge, Round::Down), None);
        }
    }

    #[test]
    fn f32_to_ibm_matches_f64_reference_on_all_edge_cases() {
        let mut patterns = Vec::new();
        // All 4 r-classes (exp % 4 in 0..=3) across full normal range + ties-to-even + carry.
        let critical_fracs: &[u32] = &[
            0x00_0000, 0x00_0001, 0x00_0002, 0x00_0003, 0x00_0004, 0x00_0005, 0x00_0006, 0x00_0007,
            0x00_0008, 0x00_0009, 0x00_000a, 0x00_000b, 0x00_000c, 0x00_000d, 0x00_000e, 0x00_000f,
            0x3f_fffc, 0x3f_fffd, 0x3f_fffe, 0x3f_ffff, 0x40_0000, 0x7f_fff8, 0x7f_fff9, 0x7f_fffa,
            0x7f_fffb, 0x7f_fffc, 0x7f_fffd, 0x7f_fffe, 0x7f_ffff,
        ];
        for exp in 0u32..=255 {
            for &frac in critical_fracs {
                for sign in [0u32, 0x8000_0000] {
                    patterns.push(sign | (exp << 23) | frac);
                }
            }
        }
        // Dense subnormals covering every shift 1..=23.
        for bit in 0u32..23 {
            let base = 1u32 << bit;
            for delta in 0u32..=8 {
                let frac = (base + delta) & 0x007f_ffff;
                patterns.push(frac);
                patterns.push(0x8000_0000 | frac);
            }
        }
        for bits in patterns {
            let x = f32::from_bits(bits);
            assert_eq!(
                f32_to_ibm(x),
                f64_to_ibm(f64::from(x)),
                "f32_to_ibm mismatch on bits={bits:#010x} ({x})"
            );
        }
    }

    #[test]
    fn f32_to_ibm_avx2_matches_scalar_and_reports_exact_first_nan() {
        let mut vals = Vec::new();
        // Mix of normal values across all r in {0, 1, 2, 3}, ±0.0, ties, carry, subnormals, ±Inf.
        for exp in [1u32, 2, 3, 4, 126, 127, 128, 129, 251, 252, 253, 254] {
            for frac in [
                0x00_0000u32,
                0x00_0001,
                0x00_0002,
                0x00_0003,
                0x00_0004,
                0x00_0005,
                0x00_0007,
                0x00_000c,
                0x7f_fffc,
                0x7f_fffe,
                0x7f_ffff,
            ] {
                vals.push(f32::from_bits((exp << 23) | frac));
                vals.push(f32::from_bits(0x8000_0000 | (exp << 23) | frac));
            }
        }
        // Add ±0.0, subnormals, ±Inf, and non-multiple-of-8 tail.
        vals.extend_from_slice(&[
            0.0,
            -0.0,
            f32::from_bits(1),
            f32::from_bits(0x8000_0001),
            f32::from_bits(0x007f_ffff),
            f32::from_bits(0x807f_ffff),
            f32::INFINITY,
            f32::NEG_INFINITY,
            1.25,
            -3.5,
            0.0,
        ]);

        for endian in [Endian::Big, Endian::Little, Endian::Pair] {
            let mut got = vec![0u8; vals.len() * 4];
            let mut want = vec![0u8; vals.len() * 4];
            encode_samples(
                SampleData::F32(&vals),
                SampleFormat::IbmFloat32,
                endian,
                None,
                &mut got,
            )
            .unwrap();
            encode_f32_to_ibm_scalar(&vals, 0, endian, &mut want).unwrap();
            assert_eq!(got, want, "AVX2 f32->IBM mismatch for endian={endian:?}");
        }

        // Exact first-NaN index reporting at every position in a 21-sample buffer
        // (covers AVX2 lane 0..7, second AVX2 block 8..15, and scalar tail 16..20).
        for nan_pos in 0..21usize {
            let mut data = vec![1.5_f32; 21];
            data[nan_pos] = f32::NAN;
            if nan_pos + 3 < data.len() {
                data[nan_pos + 3] = f32::NAN;
            }
            for endian in [Endian::Big, Endian::Little, Endian::Pair] {
                let mut out = vec![0u8; data.len() * 4];
                let err = encode_samples(
                    SampleData::F32(&data),
                    SampleFormat::IbmFloat32,
                    endian,
                    None,
                    &mut out,
                )
                .unwrap_err();
                assert_eq!(err.index, nan_pos, "endian={endian:?} nan_pos={nan_pos}");
            }
        }
    }

    #[test]
    fn encode_fast_converted_paths_match_reference() {
        let endians = [Endian::Big, Endian::Little, Endian::Pair];

        // I32 -> IBM: double-rounding traps, carry boundary, i32::MIN, i32::MAX, 0.
        let i32_vals: &[i32] = &[
            0,
            1,
            -1,
            15,
            16,
            -16,
            0x00ff_ffff,
            -0x00ff_ffff,
            0x0100_0000,
            0x0100_0007,
            0x0100_0008,
            0x0100_0009,
            0x0100_0018,
            0x0fff_ffff,
            -0x0fff_ffff,
            i32::MAX,
            i32::MIN,
        ];
        for &x in i32_vals {
            assert_eq!(
                Some(i32_to_ibm(x)),
                f64_to_ibm(f64::from(x)),
                "i32_to_ibm mismatch on {x:#x}"
            );
        }
        for endian in endians {
            let mut got = vec![0u8; i32_vals.len() * 4];
            let mut want = vec![0u8; i32_vals.len() * 4];
            encode_samples(
                SampleData::I32(i32_vals),
                SampleFormat::IbmFloat32,
                endian,
                None,
                &mut got,
            )
            .unwrap();
            encode_converted(
                i32_vals,
                SampleFormat::IbmFloat32,
                endian == Endian::Little,
                None,
                &mut want,
            )
            .unwrap();
            if endian == Endian::Pair {
                endian::pair_swap(&mut want);
            }
            assert_eq!(got, want, "I32->IBM endian={endian:?}");
        }

        // I16 -> IBM across > 256 samples (exercises chunking + AVX2 + tail).
        let i16_vals: Vec<i16> = (0..300_i32).map(|i| (i * 257 - 32768) as i16).collect();
        for endian in endians {
            let mut got = vec![0u8; i16_vals.len() * 4];
            let mut want = vec![0u8; i16_vals.len() * 4];
            encode_samples(
                SampleData::I16(&i16_vals),
                SampleFormat::IbmFloat32,
                endian,
                None,
                &mut got,
            )
            .unwrap();
            encode_converted(
                &i16_vals,
                SampleFormat::IbmFloat32,
                endian == Endian::Little,
                None,
                &mut want,
            )
            .unwrap();
            if endian == Endian::Pair {
                endian::pair_swap(&mut want);
            }
            assert_eq!(got, want, "I16->IBM endian={endian:?}");
        }

        // F32 -> Int16 and Int32 boundary checks.
        let ok_i16 = [-32768.0_f32, -0.0, 0.0, 42.0, 32767.0];
        let mut out16 = vec![0u8; ok_i16.len() * 2];
        encode_samples(
            SampleData::F32(&ok_i16),
            SampleFormat::Int16,
            Endian::Big,
            None,
            &mut out16,
        )
        .unwrap();
        for bad_val in [32768.0_f32, -32769.0, 1.5, f32::NAN, f32::INFINITY] {
            let mut b = [0u8; 2];
            assert!(encode_samples(
                SampleData::F32(&[bad_val]),
                SampleFormat::Int16,
                Endian::Big,
                None,
                &mut b,
            )
            .is_err());
        }

        let ok_i32 = [-2_147_483_648.0_f32, -0.0, 0.0, 2_147_483_520.0];
        let mut out32 = vec![0u8; ok_i32.len() * 4];
        encode_samples(
            SampleData::F32(&ok_i32),
            SampleFormat::Int32,
            Endian::Big,
            None,
            &mut out32,
        )
        .unwrap();
        for bad_val in [
            2_147_483_648.0_f32,
            -2_147_483_904.0,
            0.5,
            f32::NAN,
            f32::NEG_INFINITY,
        ] {
            let mut b = [0u8; 4];
            assert!(encode_samples(
                SampleData::F32(&[bad_val]),
                SampleFormat::Int32,
                Endian::Big,
                None,
                &mut b,
            )
            .is_err());
        }
    }

    #[test]
    fn transcode_ibm_ieee_all_endians_and_nan() {
        let endians = [Endian::Big, Endian::Little, Endian::Pair];
        let f32s: &[f32] = &[
            0.0,
            -0.0,
            1.0,
            -1.0,
            0.125,
            -118.625,
            1.333_333_4,
            f32::from_bits(1),
            f32::from_bits(0x007f_ffff),
            f32::INFINITY,
            f32::NEG_INFINITY,
            1e20,
            -1e-20,
            42.0,
            -0.5,
            16.0,
            -64.0,
            0.0625,
            999.75,
        ];
        for src_e in endians {
            for dst_e in endians {
                // IEEE -> IBM
                let mut src_ieee = vec![0u8; f32s.len() * 4];
                encode_samples(
                    SampleData::F32(f32s),
                    SampleFormat::IeeeFloat32,
                    src_e,
                    None,
                    &mut src_ieee,
                )
                .unwrap();
                let mut got_ibm = vec![0u8; f32s.len() * 4];
                transcode_ibm_ieee(
                    &src_ieee,
                    SampleFormat::IeeeFloat32,
                    src_e,
                    &mut got_ibm,
                    SampleFormat::IbmFloat32,
                    dst_e,
                )
                .unwrap();
                let mut want_ibm = vec![0u8; f32s.len() * 4];
                encode_samples(
                    SampleData::F32(f32s),
                    SampleFormat::IbmFloat32,
                    dst_e,
                    None,
                    &mut want_ibm,
                )
                .unwrap();
                assert_eq!(got_ibm, want_ibm, "IEEE->IBM {src_e:?}->{dst_e:?}");

                // IBM -> IEEE
                let mut got_ieee = vec![0u8; f32s.len() * 4];
                transcode_ibm_ieee(
                    &want_ibm,
                    SampleFormat::IbmFloat32,
                    dst_e,
                    &mut got_ieee,
                    SampleFormat::IeeeFloat32,
                    src_e,
                )
                .unwrap();
                let mut decoded = vec![0.0_f32; f32s.len()];
                crate::sample::decode_ibm_f32_slice(&want_ibm, dst_e, &mut decoded);
                let mut want_ieee = vec![0u8; f32s.len() * 4];
                encode_samples(
                    SampleData::F32(&decoded),
                    SampleFormat::IeeeFloat32,
                    src_e,
                    None,
                    &mut want_ieee,
                )
                .unwrap();
                assert_eq!(got_ieee, want_ieee, "IBM->IEEE {dst_e:?}->{src_e:?}");
            }
        }

        // Exact NaN index reporting in transcode_ibm_ieee (IEEE -> IBM).
        for nan_pos in [0usize, 7, 8, 15, 18] {
            let mut vals = vec![1.0_f32; 19];
            vals[nan_pos] = f32::NAN;
            let mut src = vec![0u8; vals.len() * 4];
            encode_samples(
                SampleData::F32(&vals),
                SampleFormat::IeeeFloat32,
                Endian::Big,
                None,
                &mut src,
            )
            .unwrap();
            let mut dst = vec![0u8; src.len()];
            let err = transcode_ibm_ieee(
                &src,
                SampleFormat::IeeeFloat32,
                Endian::Big,
                &mut dst,
                SampleFormat::IbmFloat32,
                Endian::Little,
            )
            .unwrap_err();
            assert_eq!(err.index, nan_pos);
        }
    }
}
