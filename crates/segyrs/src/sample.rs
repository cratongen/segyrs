use crate::endian::{self, Endian};

/// SEG-Y sample format codes from rev 0 through rev 2.1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SampleFormat {
    IbmFloat32,
    Int32,
    Int16,
    FixedGain,
    IeeeFloat32,
    IeeeFloat64,
    Int24,
    Int8,
    Int64,
    Uint32,
    Uint16,
    Uint64,
    Uint24,
    Uint8,
}

macro_rules! sample_formats {
    ($($var:ident => ($code:literal, $width:literal, $name:literal, $dtype:literal)),* $(,)?) => {
        impl SampleFormat {
            pub fn from_code(code: u16) -> Option<Self> {
                match code {
                    $($code => Some(Self::$var),)*
                    _ => None,
                }
            }

            pub fn code(self) -> u16 {
                match self {
                    $(Self::$var => $code,)*
                }
            }

            pub fn width(self) -> usize {
                match self {
                    $(Self::$var => $width,)*
                }
            }

            /// Name stored on the Dataset. IBM stays a float32 with this label, not a silent cast.
            pub fn name(self) -> &'static str {
                match self {
                    $(Self::$var => $name,)*
                }
            }

            /// NumPy / Zarr element dtype name for the decoded samples of this format.
            pub fn numpy_dtype(self) -> &'static str {
                match self {
                    $(Self::$var => $dtype,)*
                }
            }

            pub fn parse(text: &str) -> Option<Self> {
                let code = match text {
                    "1" | "ibm" | "ibm32" | "ibm_float32" => 1,
                    "2" | "int32" => 2,
                    "3" | "int16" => 3,
                    "4" | "fixed_point_gain" | "gain" => 4,
                    "5" | "ieee32" | "ieee_float32" | "float32" => 5,
                    "6" | "ieee64" | "ieee_float64" | "float64" => 6,
                    "7" | "int24" => 7,
                    "8" | "int8" => 8,
                    "9" | "int64" => 9,
                    "10" | "uint32" => 10,
                    "11" | "uint16" => 11,
                    "12" | "uint64" => 12,
                    "15" | "uint24" => 15,
                    "16" | "uint8" => 16,
                    _ => return None,
                };
                Self::from_code(code)
            }
        }
    };
}

sample_formats!(
    IbmFloat32  => (1,  4, "ibm_float32",      "float32"),
    Int32       => (2,  4, "int32",            "int32"),
    Int16       => (3,  2, "int16",            "int16"),
    FixedGain   => (4,  4, "fixed_point_gain", "float64"),
    IeeeFloat32 => (5,  4, "ieee_float32",     "float32"),
    IeeeFloat64 => (6,  8, "ieee_float64",     "float64"),
    Int24       => (7,  3, "int24",            "int32"),
    Int8        => (8,  1, "int8",             "int8"),
    Int64       => (9,  8, "int64",            "int64"),
    Uint32      => (10, 4, "uint32",           "uint32"),
    Uint16      => (11, 2, "uint16",           "uint16"),
    Uint64      => (12, 8, "uint64",           "uint64"),
    Uint24      => (15, 3, "uint24",           "uint32"),
    Uint8       => (16, 1, "uint8",            "uint8"),
);

/// Which power of two to apply to format 4. Rev 0 and rev 2 disagree on the sign.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gain {
    /// `magnitude * 2^gain`, the rev 0 / rev 1 diagram.
    Rev0,
    /// `magnitude * 2^-gain`.
    Rev2,
}

impl Gain {
    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "rev0" | "rev1" => Some(Self::Rev0),
            "rev2" => Some(Self::Rev2),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Rev0 => "rev0",
            Self::Rev2 => "rev2",
        }
    }
}

/// IBM 32-bit float to IEEE binary32.
///
/// Overflow is infinity. A zero fraction is zero. Nothing in this mapping is a NaN.
pub fn ibm_to_f32(word: u32) -> f32 {
    let sign = word & 0x8000_0000;
    let exp = ((word >> 24) & 0x7f) as i32;
    let frac = word & 0x00ff_ffff;
    if frac == 0 {
        return f32::from_bits(sign);
    }
    // value = frac * 2^(4*(exp-64) - 24)
    let mut power = 4 * (exp - 64) - 24;
    let mut mag = frac;
    let highest = 31 - mag.leading_zeros();
    if highest < 23 {
        let shift = 23 - highest;
        mag <<= shift;
        power -= shift as i32;
    }
    let biased = power + 23 + 127;
    if biased >= 255 {
        return f32::from_bits(sign | 0x7f80_0000);
    }
    if biased <= 0 {
        return subnormal(sign, mag, power);
    }
    f32::from_bits(sign | ((biased as u32) << 23) | (mag & 0x007f_ffff))
}

fn subnormal(sign: u32, mag: u32, power: i32) -> f32 {
    // mag * 2^power, expressed in units of 2^-149.
    let shift = power + 149;
    if shift < -31 {
        return f32::from_bits(sign);
    }
    let magnitude = if shift >= 0 {
        mag << shift
    } else {
        let down = (-shift) as u32;
        let half = 1u32 << (down - 1);
        let rem = mag & ((1u32 << down) - 1);
        let mut kept = mag >> down;
        if rem > half || (rem == half && kept & 1 == 1) {
            kept += 1;
        }
        kept
    };
    if magnitude >= 0x0080_0000 {
        return f32::from_bits(sign | (1 << 23));
    }
    f32::from_bits(sign | magnitude)
}

/// Format 4, after the four bytes have been restored to the rev 1 byte diagram.
#[allow(dead_code)]
pub fn decode_fixed_gain(logical: [u8; 4], gain: Gain) -> f64 {
    let g = i32::from(logical[1]);
    let sign = if logical[2] & 0x80 == 0 { 1.0 } else { -1.0 };
    let magnitude = (u16::from(logical[2] & 0x7f) << 8) | u16::from(logical[3]);
    let exp = match gain {
        Gain::Rev0 => g,
        Gain::Rev2 => -g,
    };
    let scale = f64::from_bits(((exp + 1023) as u64) << 52);
    sign * f64::from(magnitude) * scale
}

#[allow(dead_code)]
pub fn logical_word(raw: &[u8], endian: Endian) -> [u8; 4] {
    match endian {
        Endian::Big => [raw[0], raw[1], raw[2], raw[3]],
        Endian::Little => [raw[3], raw[2], raw[1], raw[0]],
        Endian::Pair => [raw[1], raw[0], raw[3], raw[2]],
    }
}

const MASK_SWAP2: [i8; 16] = [1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14];
const MASK_REV4: [i8; 16] = [3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12];
const MASK_PAIR4: [i8; 16] = [2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13];
const MASK_REV8: [i8; 16] = [7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8];
const MASK_PAIR8: [i8; 16] = [6, 7, 4, 5, 2, 3, 0, 1, 14, 15, 12, 13, 10, 11, 8, 9];

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn shuffle_copy_avx2(src: &[u8], dst: &mut [u8], m: [i8; 16]) {
    use std::arch::x86_64::{
        __m256i, _mm256_loadu_si256, _mm256_setr_epi8, _mm256_shuffle_epi8, _mm256_storeu_si256,
    };

    debug_assert_eq!(src.len(), dst.len());
    debug_assert_eq!(src.len() % 32, 0);
    let mask = _mm256_setr_epi8(
        m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8], m[9], m[10], m[11], m[12], m[13],
        m[14], m[15], m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8], m[9], m[10], m[11],
        m[12], m[13], m[14], m[15],
    );
    let len = src.len();
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut i = 0usize;
    while i + 128 <= len {
        // SAFETY: `i + 128 <= len` and `src.len() == dst.len()`.
        let v0 = _mm256_shuffle_epi8(_mm256_loadu_si256(sp.add(i).cast::<__m256i>()), mask);
        let v1 = _mm256_shuffle_epi8(_mm256_loadu_si256(sp.add(i + 32).cast::<__m256i>()), mask);
        let v2 = _mm256_shuffle_epi8(_mm256_loadu_si256(sp.add(i + 64).cast::<__m256i>()), mask);
        let v3 = _mm256_shuffle_epi8(_mm256_loadu_si256(sp.add(i + 96).cast::<__m256i>()), mask);
        _mm256_storeu_si256(dp.add(i).cast::<__m256i>(), v0);
        _mm256_storeu_si256(dp.add(i + 32).cast::<__m256i>(), v1);
        _mm256_storeu_si256(dp.add(i + 64).cast::<__m256i>(), v2);
        _mm256_storeu_si256(dp.add(i + 96).cast::<__m256i>(), v3);
        i += 128;
    }
    while i + 32 <= len {
        // SAFETY: `i + 32 <= len` and `src.len() == dst.len()`.
        let v = _mm256_shuffle_epi8(_mm256_loadu_si256(sp.add(i).cast::<__m256i>()), mask);
        _mm256_storeu_si256(dp.add(i).cast::<__m256i>(), v);
        i += 32;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn shuffle_in_place_avx2(buf: &mut [u8], m: [i8; 16]) {
    use std::arch::x86_64::{
        __m256i, _mm256_loadu_si256, _mm256_setr_epi8, _mm256_shuffle_epi8, _mm256_storeu_si256,
    };

    debug_assert_eq!(buf.len() % 32, 0);
    let mask = _mm256_setr_epi8(
        m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8], m[9], m[10], m[11], m[12], m[13],
        m[14], m[15], m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8], m[9], m[10], m[11],
        m[12], m[13], m[14], m[15],
    );
    let len = buf.len();
    let ptr = buf.as_mut_ptr();
    let mut i = 0usize;
    while i + 128 <= len {
        // SAFETY: `i + 128 <= len`, so all four 32-byte unaligned loads/stores are in bounds.
        let p0 = ptr.add(i).cast::<__m256i>();
        let p1 = ptr.add(i + 32).cast::<__m256i>();
        let p2 = ptr.add(i + 64).cast::<__m256i>();
        let p3 = ptr.add(i + 96).cast::<__m256i>();
        let v0 = _mm256_shuffle_epi8(_mm256_loadu_si256(p0), mask);
        let v1 = _mm256_shuffle_epi8(_mm256_loadu_si256(p1), mask);
        let v2 = _mm256_shuffle_epi8(_mm256_loadu_si256(p2), mask);
        let v3 = _mm256_shuffle_epi8(_mm256_loadu_si256(p3), mask);
        _mm256_storeu_si256(p0, v0);
        _mm256_storeu_si256(p1, v1);
        _mm256_storeu_si256(p2, v2);
        _mm256_storeu_si256(p3, v3);
        i += 128;
    }
    while i + 32 <= len {
        // SAFETY: `i + 32 <= len`, so the 32-byte unaligned load/store is in bounds.
        let p = ptr.add(i).cast::<__m256i>();
        let v = _mm256_shuffle_epi8(_mm256_loadu_si256(p), mask);
        _mm256_storeu_si256(p, v);
        i += 32;
    }
}

#[inline]
fn copy_with_shuffle<const W: usize>(
    bytes: &[u8],
    out: &mut [u8],
    mask: [i8; 16],
    tail_word: impl Fn(&[u8], &mut [u8]),
) {
    let full = bytes.len() - (bytes.len() % W);
    let mut done = 0usize;
    #[cfg(target_arch = "x86_64")]
    {
        if full >= 32 && std::arch::is_x86_feature_detected!("avx2") {
            let simd = full & !31;
            // SAFETY: `is_x86_feature_detected!("avx2")` was just verified, and
            // `simd <= full <= bytes.len() == out.len()` with `simd % 32 == 0`.
            unsafe {
                shuffle_copy_avx2(&bytes[..simd], &mut out[..simd], mask);
            }
            done = simd;
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = mask;
    for (s, d) in bytes[done..full]
        .chunks_exact(W)
        .zip(out[done..full].chunks_exact_mut(W))
    {
        tail_word(s, d);
    }
    if full < bytes.len() {
        out[full..].copy_from_slice(&bytes[full..]);
    }
}

#[inline]
fn in_place_with_shuffle<const W: usize>(
    buf: &mut [u8],
    mask: [i8; 16],
    tail_word: impl Fn(&mut [u8]),
) {
    let full = buf.len() - (buf.len() % W);
    let mut done = 0usize;
    #[cfg(target_arch = "x86_64")]
    {
        if full >= 32 && std::arch::is_x86_feature_detected!("avx2") {
            let simd = full & !31;
            // SAFETY: `is_x86_feature_detected!("avx2")` was just verified, and
            // `simd <= full <= buf.len()` with `simd % 32 == 0`.
            unsafe {
                shuffle_in_place_avx2(&mut buf[..simd], mask);
            }
            done = simd;
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = mask;
    for word in buf[done..full].chunks_exact_mut(W) {
        tail_word(word);
    }
}

fn reverse_chunks_into(bytes: &[u8], out: &mut [u8], width: usize) {
    if width <= 1 {
        out.copy_from_slice(bytes);
        return;
    }
    let full = bytes.len() - (bytes.len() % width);
    for (s, d) in bytes[..full]
        .chunks_exact(width)
        .zip(out[..full].chunks_exact_mut(width))
    {
        for (dst_b, &src_b) in d.iter_mut().zip(s.iter().rev()) {
            *dst_b = src_b;
        }
    }
    if full < bytes.len() {
        out[full..].copy_from_slice(&bytes[full..]);
    }
}

/// Copy sample bytes of `width` bytes per sample from `from` byte order into
/// `out` in `to` byte order, using AVX2 `vpshufb` when available.
pub(crate) fn swap_bytes_into(
    bytes: &[u8],
    out: &mut [u8],
    width: usize,
    from: Endian,
    to: Endian,
) {
    assert_eq!(bytes.len(), out.len());
    if from == to {
        out.copy_from_slice(bytes);
        return;
    }
    match (width, from, to) {
        (1, Endian::Big, Endian::Little)
        | (1, Endian::Little, Endian::Big)
        | (2, Endian::Little, Endian::Pair)
        | (2, Endian::Pair, Endian::Little) => {
            out.copy_from_slice(bytes);
        }
        (_, Endian::Big, Endian::Pair)
        | (_, Endian::Pair, Endian::Big)
        | (2, Endian::Big, Endian::Little)
        | (2, Endian::Little, Endian::Big)
        | (1, Endian::Little, Endian::Pair)
        | (1, Endian::Pair, Endian::Little) => {
            copy_with_shuffle::<2>(bytes, out, MASK_SWAP2, |s, d| {
                d[0] = s[1];
                d[1] = s[0];
            });
        }
        (4, Endian::Big, Endian::Little) | (4, Endian::Little, Endian::Big) => {
            copy_with_shuffle::<4>(bytes, out, MASK_REV4, |s, d| {
                d[0] = s[3];
                d[1] = s[2];
                d[2] = s[1];
                d[3] = s[0];
            });
        }
        (4, Endian::Little, Endian::Pair) | (4, Endian::Pair, Endian::Little) => {
            copy_with_shuffle::<4>(bytes, out, MASK_PAIR4, |s, d| {
                d[0] = s[2];
                d[1] = s[3];
                d[2] = s[0];
                d[3] = s[1];
            });
        }
        (8, Endian::Big, Endian::Little) | (8, Endian::Little, Endian::Big) => {
            copy_with_shuffle::<8>(bytes, out, MASK_REV8, |s, d| {
                d[0] = s[7];
                d[1] = s[6];
                d[2] = s[5];
                d[3] = s[4];
                d[4] = s[3];
                d[5] = s[2];
                d[6] = s[1];
                d[7] = s[0];
            });
        }
        (8, Endian::Little, Endian::Pair) | (8, Endian::Pair, Endian::Little) => {
            copy_with_shuffle::<8>(bytes, out, MASK_PAIR8, |s, d| {
                d[0] = s[6];
                d[1] = s[7];
                d[2] = s[4];
                d[3] = s[5];
                d[4] = s[2];
                d[5] = s[3];
                d[6] = s[0];
                d[7] = s[1];
            });
        }
        (_, Endian::Big, Endian::Little) | (_, Endian::Little, Endian::Big) => {
            reverse_chunks_into(bytes, out, width);
        }
        (_, Endian::Little, Endian::Pair) => {
            reverse_chunks_into(bytes, out, width);
            endian::pair_swap(out);
        }
        (_, Endian::Pair, Endian::Little) => {
            copy_with_shuffle::<2>(bytes, out, MASK_SWAP2, |s, d| {
                d[0] = s[1];
                d[1] = s[0];
            });
            if width > 1 {
                for word in out.chunks_exact_mut(width) {
                    word.reverse();
                }
            }
        }
        _ => unreachable!(),
    }
}

/// Reorder sample bytes of `width` bytes per sample from `from` byte order to
/// `to` byte order in place, using AVX2 `vpshufb` when available.
pub(crate) fn swap_bytes_in_place(buf: &mut [u8], width: usize, from: Endian, to: Endian) {
    if from == to {
        return;
    }
    match (width, from, to) {
        (1, Endian::Big, Endian::Little)
        | (1, Endian::Little, Endian::Big)
        | (2, Endian::Little, Endian::Pair)
        | (2, Endian::Pair, Endian::Little) => {}
        (_, Endian::Big, Endian::Pair)
        | (_, Endian::Pair, Endian::Big)
        | (2, Endian::Big, Endian::Little)
        | (2, Endian::Little, Endian::Big)
        | (1, Endian::Little, Endian::Pair)
        | (1, Endian::Pair, Endian::Little) => {
            endian::pair_swap(buf);
        }
        (4, Endian::Big, Endian::Little) | (4, Endian::Little, Endian::Big) => {
            in_place_with_shuffle::<4>(buf, MASK_REV4, <[u8]>::reverse);
        }
        (4, Endian::Little, Endian::Pair) | (4, Endian::Pair, Endian::Little) => {
            in_place_with_shuffle::<4>(buf, MASK_PAIR4, |w| {
                w.swap(0, 2);
                w.swap(1, 3);
            });
        }
        (8, Endian::Big, Endian::Little) | (8, Endian::Little, Endian::Big) => {
            in_place_with_shuffle::<8>(buf, MASK_REV8, <[u8]>::reverse);
        }
        (8, Endian::Little, Endian::Pair) | (8, Endian::Pair, Endian::Little) => {
            in_place_with_shuffle::<8>(buf, MASK_PAIR8, |w| {
                w.swap(0, 6);
                w.swap(1, 7);
                w.swap(2, 4);
                w.swap(3, 5);
            });
        }
        (_, Endian::Big, Endian::Little) | (_, Endian::Little, Endian::Big) => {
            if width > 1 {
                for word in buf.chunks_exact_mut(width) {
                    word.reverse();
                }
            }
        }
        (_, Endian::Little, Endian::Pair) => {
            if width > 1 {
                for word in buf.chunks_exact_mut(width) {
                    word.reverse();
                }
            }
            endian::pair_swap(buf);
        }
        (_, Endian::Pair, Endian::Little) => {
            endian::pair_swap(buf);
            if width > 1 {
                for word in buf.chunks_exact_mut(width) {
                    word.reverse();
                }
            }
        }
        _ => unreachable!(),
    }
}

/// Decode IBM 32-bit float bytes in `endian` order into native `f32` samples.
pub(crate) fn decode_ibm_f32_slice(bytes: &[u8], endian: Endian, out: &mut [f32]) {
    let count = (bytes.len() / 4).min(out.len());
    let mut done = 0usize;
    #[cfg(target_arch = "x86_64")]
    {
        if count >= 8 && std::arch::is_x86_feature_detected!("avx2") {
            let simd = count & !7;
            // SAFETY: `is_x86_feature_detected!("avx2")` was just verified, and
            // `simd * 4 <= bytes.len()`, `simd <= out.len()`, `simd % 8 == 0`.
            unsafe {
                decode_ibm_f32_avx2(&bytes[..simd * 4], endian, &mut out[..simd]);
            }
            done = simd;
        }
    }
    if done < count {
        decode_ibm_f32_scalar(&bytes[done * 4..count * 4], endian, &mut out[done..count]);
    }
}

fn decode_ibm_f32_scalar(bytes: &[u8], endian: Endian, out: &mut [f32]) {
    let it = bytes.chunks_exact(4).zip(out.iter_mut());
    match endian {
        Endian::Big => {
            for (c, o) in it {
                *o = ibm_to_f32(u32::from_be_bytes(c.try_into().unwrap()));
            }
        }
        Endian::Little => {
            for (c, o) in it {
                *o = ibm_to_f32(u32::from_le_bytes(c.try_into().unwrap()));
            }
        }
        Endian::Pair => {
            for (c, o) in it {
                let w = [c[1], c[0], c[3], c[2]];
                *o = ibm_to_f32(u32::from_be_bytes(w));
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn decode_ibm_f32_avx2(bytes: &[u8], endian: Endian, out: &mut [f32]) {
    use std::arch::x86_64::{
        __m256i, _mm256_and_si256, _mm256_castsi256_ps, _mm256_cvtepi32_ps, _mm256_loadu_si256,
        _mm256_max_epi32, _mm256_mul_ps, _mm256_or_ps, _mm256_set1_epi32, _mm256_setr_epi8,
        _mm256_shuffle_epi8, _mm256_slli_epi32, _mm256_srli_epi32, _mm256_storeu_ps,
        _mm256_sub_epi32,
    };

    debug_assert_eq!(bytes.len(), out.len() * 4);
    debug_assert_eq!(out.len() % 8, 0);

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

    // Exact IEEE-754 RNE conversion of 8 IBM 32-bit float words:
    //   value = (-1)^S * F * 2^(4*E - 280)
    // With half_e = max(2*E - 13, 1) in [1, 241], scale = 2^(half_e - 127) is
    // always a finite normal power of two, so:
    // - F * scale is exact (never subnormal; overflows only when E >= 123 where
    //   the final value overflows to +Inf anyway),
    // - (F * scale) * scale performs single exact IEEE-754 RNE rounding across
    //   normal, subnormal, underflow, and overflow ranges, and
    // - F == 0 gives +0.0 * finite * finite = +0.0 (never NaN), then OR sign
    //   preserves -0.0.
    macro_rules! convert8 {
        ($w:expr) => {{
            let w = $w;
            let sign = _mm256_and_si256(w, sign_mask);
            let frac = _mm256_and_si256(w, frac_mask);
            let f = _mm256_cvtepi32_ps(frac);
            let e2 = _mm256_srli_epi32(_mm256_and_si256(w, exp_mask), 23);
            let half_e = _mm256_max_epi32(_mm256_sub_epi32(e2, c13), c1);
            let scale = _mm256_castsi256_ps(_mm256_slli_epi32(half_e, 23));
            let mag = _mm256_mul_ps(_mm256_mul_ps(f, scale), scale);
            _mm256_or_ps(mag, _mm256_castsi256_ps(sign))
        }};
    }

    let n = out.len();
    let sp = bytes.as_ptr();
    let dp = out.as_mut_ptr();
    let mut i = 0usize;
    match endian {
        Endian::Big => {
            while i + 16 <= n {
                // SAFETY: `i + 16 <= n`, `bytes.len() == n * 4`, `out.len() == n`.
                let w0 = _mm256_shuffle_epi8(
                    _mm256_loadu_si256(sp.add(i * 4).cast::<__m256i>()),
                    shuf_be,
                );
                let w1 = _mm256_shuffle_epi8(
                    _mm256_loadu_si256(sp.add((i + 8) * 4).cast::<__m256i>()),
                    shuf_be,
                );
                _mm256_storeu_ps(dp.add(i), convert8!(w0));
                _mm256_storeu_ps(dp.add(i + 8), convert8!(w1));
                i += 16;
            }
            if i + 8 <= n {
                // SAFETY: `i + 8 <= n`.
                let w0 = _mm256_shuffle_epi8(
                    _mm256_loadu_si256(sp.add(i * 4).cast::<__m256i>()),
                    shuf_be,
                );
                _mm256_storeu_ps(dp.add(i), convert8!(w0));
            }
        }
        Endian::Little => {
            while i + 16 <= n {
                // SAFETY: `i + 16 <= n`.
                let w0 = _mm256_loadu_si256(sp.add(i * 4).cast::<__m256i>());
                let w1 = _mm256_loadu_si256(sp.add((i + 8) * 4).cast::<__m256i>());
                _mm256_storeu_ps(dp.add(i), convert8!(w0));
                _mm256_storeu_ps(dp.add(i + 8), convert8!(w1));
                i += 16;
            }
            if i + 8 <= n {
                // SAFETY: `i + 8 <= n`.
                let w0 = _mm256_loadu_si256(sp.add(i * 4).cast::<__m256i>());
                _mm256_storeu_ps(dp.add(i), convert8!(w0));
            }
        }
        Endian::Pair => {
            while i + 16 <= n {
                // SAFETY: `i + 16 <= n`.
                let w0 = _mm256_shuffle_epi8(
                    _mm256_loadu_si256(sp.add(i * 4).cast::<__m256i>()),
                    shuf_pair,
                );
                let w1 = _mm256_shuffle_epi8(
                    _mm256_loadu_si256(sp.add((i + 8) * 4).cast::<__m256i>()),
                    shuf_pair,
                );
                _mm256_storeu_ps(dp.add(i), convert8!(w0));
                _mm256_storeu_ps(dp.add(i + 8), convert8!(w1));
                i += 16;
            }
            if i + 8 <= n {
                // SAFETY: `i + 8 <= n`.
                let w0 = _mm256_shuffle_epi8(
                    _mm256_loadu_si256(sp.add(i * 4).cast::<__m256i>()),
                    shuf_pair,
                );
                _mm256_storeu_ps(dp.add(i), convert8!(w0));
            }
        }
    }
}

fn decode_fixed_gain_slice(bytes: &[u8], endian: Endian, gain: Gain, out: &mut [f64]) {
    macro_rules! loop_gain {
        ($b1:literal, $b2:literal, $b3:literal) => {
            match gain {
                Gain::Rev0 => {
                    for (c, o) in bytes.chunks_exact(4).zip(out.iter_mut()) {
                        let exp = i32::from(c[$b1]);
                        let sign = if c[$b2] & 0x80 == 0 { 1.0 } else { -1.0 };
                        let mag = (u16::from(c[$b2] & 0x7f) << 8) | u16::from(c[$b3]);
                        let scale = f64::from_bits(((exp + 1023) as u64) << 52);
                        *o = sign * f64::from(mag) * scale;
                    }
                }
                Gain::Rev2 => {
                    for (c, o) in bytes.chunks_exact(4).zip(out.iter_mut()) {
                        let exp = -i32::from(c[$b1]);
                        let sign = if c[$b2] & 0x80 == 0 { 1.0 } else { -1.0 };
                        let mag = (u16::from(c[$b2] & 0x7f) << 8) | u16::from(c[$b3]);
                        let scale = f64::from_bits(((exp + 1023) as u64) << 52);
                        *o = sign * f64::from(mag) * scale;
                    }
                }
            }
        };
    }
    match endian {
        Endian::Big => loop_gain!(1, 2, 3),
        Endian::Little => loop_gain!(2, 1, 0),
        Endian::Pair => loop_gain!(0, 3, 2),
    }
}

fn decode_u24_slice(bytes: &[u8], endian: Endian, out: &mut [u32]) {
    let count = (bytes.len() / 3).min(out.len());
    let mut done = 0usize;
    #[cfg(target_arch = "x86_64")]
    {
        if count >= 8 && bytes.len() >= 28 && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: `is_x86_feature_detected!("avx2")` was just verified.
            done = unsafe { decode_u24_avx2(bytes, endian == Endian::Little, &mut out[..count]) };
        }
    }
    let tail_bytes = &bytes[done * 3..count * 3];
    let tail_out = &mut out[done..count];
    match endian {
        Endian::Little => {
            for (c, o) in tail_bytes.chunks_exact(3).zip(tail_out.iter_mut()) {
                *o = (u32::from(c[2]) << 16) | (u32::from(c[1]) << 8) | u32::from(c[0]);
            }
        }
        Endian::Big | Endian::Pair => {
            for (c, o) in tail_bytes.chunks_exact(3).zip(tail_out.iter_mut()) {
                *o = (u32::from(c[0]) << 16) | (u32::from(c[1]) << 8) | u32::from(c[2]);
            }
        }
    }
}

fn decode_i24_slice(bytes: &[u8], endian: Endian, out: &mut [i32]) {
    let count = (bytes.len() / 3).min(out.len());
    let mut done = 0usize;
    #[cfg(target_arch = "x86_64")]
    {
        if count >= 8 && bytes.len() >= 28 && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: `is_x86_feature_detected!("avx2")` was just verified.
            done = unsafe { decode_i24_avx2(bytes, endian == Endian::Little, &mut out[..count]) };
        }
    }
    let tail_bytes = &bytes[done * 3..count * 3];
    let tail_out = &mut out[done..count];
    match endian {
        Endian::Little => {
            for (c, o) in tail_bytes.chunks_exact(3).zip(tail_out.iter_mut()) {
                let u = (u32::from(c[2]) << 16) | (u32::from(c[1]) << 8) | u32::from(c[0]);
                *o = ((u << 8) as i32) >> 8;
            }
        }
        Endian::Big | Endian::Pair => {
            for (c, o) in tail_bytes.chunks_exact(3).zip(tail_out.iter_mut()) {
                let u = (u32::from(c[0]) << 16) | (u32::from(c[1]) << 8) | u32::from(c[2]);
                *o = ((u << 8) as i32) >> 8;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn decode_u24_avx2(bytes: &[u8], little: bool, out: &mut [u32]) -> usize {
    use std::arch::x86_64::{
        __m128i, __m256i, _mm256_castsi128_si256, _mm256_inserti128_si256, _mm256_setr_epi8,
        _mm256_shuffle_epi8, _mm256_storeu_si256, _mm_loadu_si128,
    };

    let mask = if little {
        _mm256_setr_epi8(
            0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11, -1, 0, 1, 2, -1, 3, 4, 5, -1, 6, 7,
            8, -1, 9, 10, 11, -1,
        )
    } else {
        _mm256_setr_epi8(
            2, 1, 0, -1, 5, 4, 3, -1, 8, 7, 6, -1, 11, 10, 9, -1, 2, 1, 0, -1, 5, 4, 3, -1, 8, 7,
            6, -1, 11, 10, 9, -1,
        )
    };
    let count = out.len();
    let blen = bytes.len();
    let sp = bytes.as_ptr();
    let dp = out.as_mut_ptr();
    let mut i = 0usize;
    while i + 8 <= count && i * 3 + 28 <= blen {
        // SAFETY: `i * 3 + 28 <= blen` covers both 16-byte loads (`0..16` and `12..28`),
        // and `i + 8 <= count` covers the 8-u32 (32-byte) store.
        let lo = _mm_loadu_si128(sp.add(i * 3).cast::<__m128i>());
        let hi = _mm_loadu_si128(sp.add(i * 3 + 12).cast::<__m128i>());
        let packed = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
        let unpacked = _mm256_shuffle_epi8(packed, mask);
        _mm256_storeu_si256(dp.add(i).cast::<__m256i>(), unpacked);
        i += 8;
    }
    i
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn decode_i24_avx2(bytes: &[u8], little: bool, out: &mut [i32]) -> usize {
    use std::arch::x86_64::{
        __m128i, __m256i, _mm256_castsi128_si256, _mm256_inserti128_si256, _mm256_setr_epi8,
        _mm256_shuffle_epi8, _mm256_srai_epi32, _mm256_storeu_si256, _mm_loadu_si128,
    };

    let mask = if little {
        _mm256_setr_epi8(
            -1, 0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11, -1, 0, 1, 2, -1, 3, 4, 5, -1, 6,
            7, 8, -1, 9, 10, 11,
        )
    } else {
        _mm256_setr_epi8(
            -1, 2, 1, 0, -1, 5, 4, 3, -1, 8, 7, 6, -1, 11, 10, 9, -1, 2, 1, 0, -1, 5, 4, 3, -1, 8,
            7, 6, -1, 11, 10, 9,
        )
    };
    let count = out.len();
    let blen = bytes.len();
    let sp = bytes.as_ptr();
    let dp = out.as_mut_ptr();
    let mut i = 0usize;
    while i + 8 <= count && i * 3 + 28 <= blen {
        // SAFETY: `i * 3 + 28 <= blen` covers both 16-byte loads (`0..16` and `12..28`),
        // and `i + 8 <= count` covers the 8-i32 (32-byte) store.
        let lo = _mm_loadu_si128(sp.add(i * 3).cast::<__m128i>());
        let hi = _mm_loadu_si128(sp.add(i * 3 + 12).cast::<__m128i>());
        let packed = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
        let shifted = _mm256_shuffle_epi8(packed, mask);
        let sign_ext = _mm256_srai_epi32(shifted, 8);
        _mm256_storeu_si256(dp.add(i).cast::<__m256i>(), sign_ext);
        i += 8;
    }
    i
}

#[derive(Clone, Debug)]
pub enum Samples {
    I8(Vec<i8>),
    U8(Vec<u8>),
    I16(Vec<i16>),
    U16(Vec<u16>),
    I32(Vec<i32>),
    U32(Vec<u32>),
    I64(Vec<i64>),
    U64(Vec<u64>),
    F32(Vec<f32>),
    F64(Vec<f64>),
}

macro_rules! samples_map {
    ($val:expr, $v:ident => $body:expr) => {
        match $val {
            Samples::I8($v) => $body,
            Samples::U8($v) => $body,
            Samples::I16($v) => $body,
            Samples::U16($v) => $body,
            Samples::I32($v) => $body,
            Samples::U32($v) => $body,
            Samples::I64($v) => $body,
            Samples::U64($v) => $body,
            Samples::F32($v) => $body,
            Samples::F64($v) => $body,
        }
    };
}

pub fn decode_trace(
    samples: &[u8],
    format: SampleFormat,
    endian: Endian,
    gain: Option<Gain>,
    dst_index: usize,
    ns: usize,
    out: &mut Samples,
) {
    let bytes = &samples[..ns * format.width()];
    let r = dst_index..dst_index + ns;
    macro_rules! slice_mut {
        ($($var:ident),*) => {
            match out {
                $(Samples::$var(v) => SamplesMut::$var(&mut v[r]),)*
            }
        };
    }
    let dst = slice_mut!(I8, U8, I16, U16, I32, U32, I64, U64, F32, F64);
    decode_into(bytes, format, endian, gain, dst);
}

/// A borrowed output slice of one native dtype.
pub enum SamplesMut<'a> {
    I8(&'a mut [i8]),
    U8(&'a mut [u8]),
    I16(&'a mut [i16]),
    U16(&'a mut [u16]),
    I32(&'a mut [i32]),
    U32(&'a mut [u32]),
    I64(&'a mut [i64]),
    U64(&'a mut [u64]),
    F32(&'a mut [f32]),
    F64(&'a mut [f64]),
}

const HOST_ENDIAN: Endian = if cfg!(target_endian = "little") {
    Endian::Little
} else {
    Endian::Big
};

fn decode_native_words<T: Copy>(bytes: &[u8], endian: Endian, out: &mut [T]) {
    let width = std::mem::size_of::<T>();
    let count = (bytes.len() / width).min(out.len());
    let byte_len = count * width;
    // SAFETY: `decode_native_words` is only invoked for primitive numeric types
    // (`i16`, `u16`, `i32`, `u32`, `f32`, `i64`, `u64`, `f64`) which have no
    // padding bytes and accept all bit patterns; `out` is initialized and
    // disjoint from `bytes`.
    let dst = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), byte_len) };
    swap_bytes_into(&bytes[..byte_len], dst, width, endian, HOST_ENDIAN);
}

/// Decode `out.len()` samples from `bytes` (file order) into native values.
///
/// The byte order is matched once per call, not once per sample, so each loop
/// body is a plain load, swap, and store.
pub fn decode_into(
    bytes: &[u8],
    format: SampleFormat,
    endian: Endian,
    gain: Option<Gain>,
    out: SamplesMut<'_>,
) {
    if endian == Endian::Pair && format.width() % 2 == 1 {
        let mut swapped = bytes.to_vec();
        endian::pair_swap(&mut swapped);
        decode_into(&swapped, format, Endian::Big, gain, out);
        return;
    }
    match (format, out) {
        (SampleFormat::IbmFloat32, SamplesMut::F32(v)) => decode_ibm_f32_slice(bytes, endian, v),
        (SampleFormat::IeeeFloat32, SamplesMut::F32(v)) => decode_native_words(bytes, endian, v),
        (SampleFormat::IeeeFloat64, SamplesMut::F64(v)) => decode_native_words(bytes, endian, v),
        (SampleFormat::FixedGain, SamplesMut::F64(v)) => {
            let gain = gain.expect("format 4 gain checked before decode");
            decode_fixed_gain_slice(bytes, endian, gain, v);
        }
        (SampleFormat::Int32, SamplesMut::I32(v)) => decode_native_words(bytes, endian, v),
        (SampleFormat::Uint32, SamplesMut::U32(v)) => decode_native_words(bytes, endian, v),
        (SampleFormat::Int16, SamplesMut::I16(v)) => decode_native_words(bytes, endian, v),
        (SampleFormat::Uint16, SamplesMut::U16(v)) => decode_native_words(bytes, endian, v),
        (SampleFormat::Int64, SamplesMut::I64(v)) => decode_native_words(bytes, endian, v),
        (SampleFormat::Uint64, SamplesMut::U64(v)) => decode_native_words(bytes, endian, v),
        (SampleFormat::Int8, SamplesMut::I8(v)) => {
            let count = bytes.len().min(v.len());
            // SAFETY: `i8` and `u8` have identical layout (size 1, align 1, no
            // padding) and `bytes` and `v` are disjoint borrows with at least
            // `count` elements.
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), v.as_mut_ptr().cast::<u8>(), count);
            }
        }
        (SampleFormat::Uint8, SamplesMut::U8(v)) => {
            let count = bytes.len().min(v.len());
            v[..count].copy_from_slice(&bytes[..count]);
        }
        (SampleFormat::Int24, SamplesMut::I32(v)) => decode_i24_slice(bytes, endian, v),
        (SampleFormat::Uint24, SamplesMut::U32(v)) => decode_u24_slice(bytes, endian, v),
        _ => unreachable!("sample buffer type does not match the format"),
    }
}

macro_rules! samples_as {
    ($($name:ident => $var:ident($ty:ty)),* $(,)?) => {$(
        pub fn $name(&self) -> Option<&[$ty]> {
            match self {
                Self::$var(v) => Some(v),
                _ => None,
            }
        }
    )*};
}

impl Samples {
    pub fn len(&self) -> usize {
        samples_map!(self, v => v.len())
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    samples_as!(
        as_i8 => I8(i8),
        as_u8 => U8(u8),
        as_i16 => I16(i16),
        as_u16 => U16(u16),
        as_i32 => I32(i32),
        as_u32 => U32(u32),
        as_i64 => I64(i64),
        as_u64 => U64(u64),
        as_f32 => F32(f32),
        as_f64 => F64(f64),
    );

    #[allow(dead_code)]
    pub(crate) fn extend(&mut self, other: Self) {
        macro_rules! ext {
            ($($var:ident),*) => {
                match (self, other) {
                    $((Self::$var(a), Self::$var(b)) => a.extend(b),)*
                    _ => unreachable!("mixed sample buffers"),
                }
            };
        }
        ext!(I8, U8, I16, U16, I32, U32, I64, U64, F32, F64);
    }

    #[allow(dead_code)]
    pub(crate) fn reserve_exact(&mut self, additional: usize) {
        samples_map!(self, v => v.reserve_exact(additional));
    }

    pub(crate) fn elem_width(&self) -> usize {
        fn width_of<T>(_: &[T]) -> usize {
            std::mem::size_of::<T>()
        }
        samples_map!(self, v => width_of(v))
    }

    /// Call `f` with every decoded sample widened to f64.
    #[allow(clippy::unnecessary_cast)]
    pub(crate) fn for_each_f64(&self, mut f: impl FnMut(usize, f64)) {
        samples_map!(self, v => for (i, x) in v.iter().enumerate() {
            f(i, *x as f64);
        });
    }
}

pub fn empty_samples(format: SampleFormat, len: usize) -> Samples {
    match format {
        SampleFormat::IbmFloat32 | SampleFormat::IeeeFloat32 => Samples::F32(vec![0.0; len]),
        SampleFormat::IeeeFloat64 | SampleFormat::FixedGain => Samples::F64(vec![0.0; len]),
        SampleFormat::Int32 | SampleFormat::Int24 => Samples::I32(vec![0; len]),
        SampleFormat::Uint32 | SampleFormat::Uint24 => Samples::U32(vec![0; len]),
        SampleFormat::Int16 => Samples::I16(vec![0; len]),
        SampleFormat::Uint16 => Samples::U16(vec![0; len]),
        SampleFormat::Int64 => Samples::I64(vec![0; len]),
        SampleFormat::Uint64 => Samples::U64(vec![0; len]),
        SampleFormat::Int8 => Samples::I8(vec![0; len]),
        SampleFormat::Uint8 => Samples::U8(vec![0; len]),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn s_01_ibm_overflow_is_inf_not_nan() {
        for word in [0x6110_0000, 0x6110_0001, 0x611f_ffff, 0x6120_0000] {
            let value = ibm_to_f32(word);
            assert!(
                value.is_infinite() && value.is_sign_positive(),
                "{word:#x} -> {value}"
            );
            assert!(!value.is_nan());
        }
        assert_eq!(ibm_to_f32(0), 0.0);
        assert_eq!(ibm_to_f32(0x4110_0000), 1.0);
        assert_eq!(ibm_to_f32(0xc110_0000), -1.0);
        assert!(ibm_to_f32(0x8000_0000).is_sign_negative());
    }

    #[test]
    fn s_02_fixed_gain_rev0_and_rev2() {
        // byte1 unused, byte2 gain=3, magnitude=5
        let word = [0x00, 0x03, 0x00, 0x05];
        assert!((decode_fixed_gain(word, Gain::Rev0) - 40.0).abs() < 1e-12);
        assert!((decode_fixed_gain(word, Gain::Rev2) - 0.625).abs() < 1e-12);
        let neg = [0x00, 0x01, 0x80, 0x02];
        assert!((decode_fixed_gain(neg, Gain::Rev0) - -4.0).abs() < 1e-12);
    }

    #[test]
    fn ibm_slice_matches_scalar_dense_boundaries() {
        let mut words = Vec::new();
        let critical_fracs: &[u32] = &[
            0, 1, 2, 3, 4, 7, 8, 15, 16, 0x0f_ffff, 0x10_0000, 0x10_0001, 0x3f_ffff, 0x40_0000,
            0x40_0001, 0x7f_ffff, 0x80_0000, 0x80_0001, 0xbf_ffff, 0xc0_0000, 0xc0_0001, 0xff_fff8,
            0xff_fffc, 0xff_fffd, 0xff_fffe, 0xff_ffff,
        ];
        for exp in 0u32..=127 {
            for &frac in critical_fracs {
                for sign in [0u32, 0x8000_0000] {
                    words.push(sign | (exp << 24) | frac);
                }
            }
        }
        // Dense subnormal tie-to-even boundaries across E = 26..=34.
        for exp in 26u32..=34 {
            for base in [0u32, 0x0000_0010, 0x0040_0000, 0x0080_0000, 0x00ff_ff00] {
                for delta in 0u32..=32 {
                    let frac = (base + delta) & 0x00ff_ffff;
                    for sign in [0u32, 0x8000_0000] {
                        words.push(sign | (exp << 24) | frac);
                    }
                }
            }
        }
        // Ensure a non-multiple-of-8 tail is tested too.
        words.push(0x4110_0000);
        words.push(0xc110_0000);
        words.push(0x8000_0000);

        for endian in [Endian::Big, Endian::Little, Endian::Pair] {
            let mut raw = Vec::with_capacity(words.len() * 4);
            for &w in &words {
                let mut b = w.to_be_bytes();
                endian::order_bytes(&mut b, endian);
                raw.extend_from_slice(&b);
            }
            let mut got = vec![0.0_f32; words.len()];
            let mut want = vec![0.0_f32; words.len()];
            decode_ibm_f32_slice(&raw, endian, &mut got);
            decode_ibm_f32_scalar(&raw, endian, &mut want);
            for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    w.to_bits(),
                    "IBM decode mismatch at idx={i} word={:#010x} endian={endian:?}: got={:#010x} want={:#010x}",
                    words[i],
                    g.to_bits(),
                    w.to_bits()
                );
            }
        }
    }

    #[test]
    fn swap_bytes_all_widths_and_endians() {
        let endians = [Endian::Big, Endian::Little, Endian::Pair];
        for width in [1usize, 2, 3, 4, 8] {
            for samples in [0usize, 1, 3, 7, 8, 9, 16, 17, 33, 40] {
                let len = samples * width;
                let src: Vec<u8> = (0..len)
                    .map(|i| (i.wrapping_mul(29).wrapping_add(11)) as u8)
                    .collect();
                for from in endians {
                    for to in endians {
                        let mut want = src.clone();
                        // Reference: from -> Big -> to.
                        match from {
                            Endian::Big => {}
                            Endian::Little => {
                                if width > 1 {
                                    for w in want.chunks_exact_mut(width) {
                                        w.reverse();
                                    }
                                }
                            }
                            Endian::Pair => endian::pair_swap(&mut want),
                        }
                        match to {
                            Endian::Big => {}
                            Endian::Little => {
                                if width > 1 {
                                    for w in want.chunks_exact_mut(width) {
                                        w.reverse();
                                    }
                                }
                            }
                            Endian::Pair => endian::pair_swap(&mut want),
                        }
                        let mut got_into = vec![0u8; len];
                        swap_bytes_into(&src, &mut got_into, width, from, to);
                        assert_eq!(
                            got_into, want,
                            "swap_bytes_into mismatch width={width} samples={samples} {from:?}->{to:?}"
                        );

                        let mut got_in_place = src.clone();
                        swap_bytes_in_place(&mut got_in_place, width, from, to);
                        assert_eq!(
                            got_in_place, want,
                            "swap_bytes_in_place mismatch width={width} samples={samples} {from:?}->{to:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn decode_int24_uint24_and_fixed_gain_avx2_and_tails() {
        for count in [0usize, 1, 7, 8, 9, 16, 25, 37] {
            let u24_vals: Vec<u32> = (0..count)
                .map(|i| ((i as u32).wrapping_mul(0x0001_2345) ^ 0x0080_0001) & 0x00ff_ffff)
                .collect();
            let i24_vals: Vec<i32> = u24_vals.iter().map(|&u| ((u << 8) as i32) >> 8).collect();
            for endian in [Endian::Big, Endian::Little, Endian::Pair] {
                let mut raw = Vec::with_capacity(count * 3);
                for &u in &u24_vals {
                    let b = u.to_be_bytes();
                    match endian {
                        Endian::Little => raw.extend_from_slice(&[b[3], b[2], b[1]]),
                        Endian::Big | Endian::Pair => raw.extend_from_slice(&[b[1], b[2], b[3]]),
                    }
                }
                if endian == Endian::Pair {
                    endian::pair_swap(&mut raw);
                }
                let mut got_u = vec![0u32; count];
                decode_into(
                    &raw,
                    SampleFormat::Uint24,
                    endian,
                    None,
                    SamplesMut::U32(&mut got_u),
                );
                assert_eq!(got_u, u24_vals, "uint24 count={count} endian={endian:?}");

                let mut got_i = vec![0i32; count];
                decode_into(
                    &raw,
                    SampleFormat::Int24,
                    endian,
                    None,
                    SamplesMut::I32(&mut got_i),
                );
                assert_eq!(got_i, i24_vals, "int24 count={count} endian={endian:?}");
            }
        }

        // Verify exact FixedGain decoding across all 3 endians and both gain modes.
        for gain in [Gain::Rev0, Gain::Rev2] {
            for endian in [Endian::Big, Endian::Little, Endian::Pair] {
                let logicals: Vec<[u8; 4]> = (0..20u8)
                    .map(|i| [0, i.wrapping_mul(13), (i & 1) << 7 | (i * 3), i * 11])
                    .collect();
                let mut raw = Vec::with_capacity(logicals.len() * 4);
                let mut want = Vec::with_capacity(logicals.len());
                for &l in &logicals {
                    want.push(decode_fixed_gain(l, gain));
                    let mut b = l;
                    endian::order_bytes(&mut b, endian);
                    raw.extend_from_slice(&b);
                }
                let mut got = vec![0.0_f64; logicals.len()];
                decode_into(
                    &raw,
                    SampleFormat::FixedGain,
                    endian,
                    Some(gain),
                    SamplesMut::F64(&mut got),
                );
                for (g, w) in got.iter().zip(want.iter()) {
                    assert_eq!(g.to_bits(), w.to_bits());
                }
            }
        }
    }
}
