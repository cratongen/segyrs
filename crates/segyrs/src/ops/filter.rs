use std::collections::HashSet;

use rayon::prelude::*;

use crate::error::Result;
use crate::file::{File, ReadAt};
use crate::header::{HeaderColumns, HeaderDtype, HeaderField, HeaderSpec, STANDARD_FIELDS};
use crate::ops::{cached_column_values, invalid, ColSlice};

/// A test on one named trace-header column (X-29).
#[derive(Clone, Debug, PartialEq)]
pub enum Predicate {
    /// `min <= value <= max`. A `None` end is open.
    Range {
        field: String,
        min: Option<f64>,
        max: Option<f64>,
    },
    /// The value equals one of `values`.
    In { field: String, values: Vec<f64> },
}

impl Predicate {
    pub fn range(field: impl Into<String>, min: Option<f64>, max: Option<f64>) -> Self {
        Self::Range {
            field: field.into(),
            min,
            max,
        }
    }

    pub fn is_in(field: impl Into<String>, values: impl IntoIterator<Item = f64>) -> Self {
        Self::In {
            field: field.into(),
            values: values.into_iter().collect(),
        }
    }

    pub fn field(&self) -> &str {
        match self {
            Self::Range { field, .. } | Self::In { field, .. } => field,
        }
    }
}

enum SmallOrSet<T> {
    Small([T; 8], usize),
    Set(HashSet<T>),
}

enum CompiledPred<'a> {
    I8Range(&'a [i8], i8, i8),
    I8In(&'a [i8], SmallOrSet<i8>),
    I16Range(&'a [i16], i16, i16),
    I16In(&'a [i16], SmallOrSet<i16>),
    U16Range(&'a [u16], u16, u16),
    U16In(&'a [u16], SmallOrSet<u16>),
    I32Range(&'a [i32], i32, i32),
    I32In(&'a [i32], SmallOrSet<i32>),
    U32Range(&'a [u32], u32, u32),
    U32In(&'a [u32], SmallOrSet<u32>),
    I64Range(&'a [i64], f64, f64),
    I64In(&'a [i64], SmallOrSet<u64>),
    F64Range(&'a [f64], f64, f64),
    F64InFinite(&'a [f64], [f64; 8], usize),
    F64InBits(&'a [f64], SmallOrSet<u64>),
}

enum CompileResult<'a> {
    Pred(CompiledPred<'a>),
    AlwaysTrue,
    AlwaysFalse,
}

fn compile_int_range<T: Copy + Ord>(
    min: Option<f64>,
    max: Option<f64>,
    t_min: T,
    t_max: T,
    min_f: f64,
    max_f: f64,
    cast: impl Fn(f64) -> T,
) -> Option<Option<(T, T)>> {
    let lo = min.unwrap_or(f64::NEG_INFINITY);
    let hi = max.unwrap_or(f64::INFINITY);
    if lo.is_nan() || hi.is_nan() || lo > hi {
        return None;
    }
    let lo_c = lo.ceil();
    let hi_f = hi.floor();
    if lo_c > hi_f || lo_c > max_f || hi_f < min_f {
        return None;
    }
    let l = if lo_c <= min_f { t_min } else { cast(lo_c) };
    let h = if hi_f >= max_f { t_max } else { cast(hi_f) };
    if l == t_min && h == t_max {
        Some(None)
    } else {
        Some(Some((l, h)))
    }
}

fn compile_int_in<T: Copy + Ord + std::hash::Hash + Default>(
    values: &[f64],
    min_f: f64,
    max_f: f64,
    cast: impl Fn(f64) -> T,
) -> Option<SmallOrSet<T>> {
    let mut vals: Vec<T> = values
        .iter()
        .filter_map(|&v| {
            if v.is_finite() && v.fract() == 0.0 && (min_f..=max_f).contains(&v) {
                Some(cast(v))
            } else {
                None
            }
        })
        .collect();
    vals.sort_unstable();
    vals.dedup();
    if vals.is_empty() {
        return None;
    }
    if vals.len() <= 8 {
        let mut arr = [T::default(); 8];
        arr[..vals.len()].copy_from_slice(&vals);
        Some(SmallOrSet::Small(arr, vals.len()))
    } else {
        Some(SmallOrSet::Set(vals.into_iter().collect()))
    }
}

fn compile_f64_bits_in(values: &[f64]) -> Option<(SmallOrSet<u64>, bool)> {
    let mut bits: Vec<u64> = values.iter().map(|&v| (v + 0.0).to_bits()).collect();
    bits.sort_unstable();
    bits.dedup();
    if bits.is_empty() {
        return None;
    }
    let has_nan = bits.iter().any(|&b| f64::from_bits(b).is_nan());
    let set = if bits.len() <= 8 {
        let mut arr = [0u64; 8];
        arr[..bits.len()].copy_from_slice(&bits);
        SmallOrSet::Small(arr, bits.len())
    } else {
        SmallOrSet::Set(bits.into_iter().collect())
    };
    Some((set, has_nan))
}

fn compile_pred<'a>(col: ColSlice<'a>, pred: &Predicate) -> CompileResult<'a> {
    match pred {
        Predicate::Range { min, max, .. } => {
            macro_rules! int_range {
                ($s:expr, $t:ty, $var:ident) => {
                    match compile_int_range(
                        *min,
                        *max,
                        <$t>::MIN,
                        <$t>::MAX,
                        f64::from(<$t>::MIN),
                        f64::from(<$t>::MAX),
                        |x| x as $t,
                    ) {
                        None => CompileResult::AlwaysFalse,
                        Some(None) => CompileResult::AlwaysTrue,
                        Some(Some((l, h))) => CompileResult::Pred(CompiledPred::$var($s, l, h)),
                    }
                };
            }
            match col {
                ColSlice::I8(s) => int_range!(s, i8, I8Range),
                ColSlice::I16(s) => int_range!(s, i16, I16Range),
                ColSlice::U16(s) => int_range!(s, u16, U16Range),
                ColSlice::I32(s) => int_range!(s, i32, I32Range),
                ColSlice::U32(s) => int_range!(s, u32, U32Range),
                ColSlice::I64(s) => {
                    let lo = min.unwrap_or(f64::NEG_INFINITY);
                    let hi = max.unwrap_or(f64::INFINITY);
                    if lo.is_nan() || hi.is_nan() || lo > hi {
                        CompileResult::AlwaysFalse
                    } else if lo == f64::NEG_INFINITY && hi == f64::INFINITY {
                        CompileResult::AlwaysTrue
                    } else {
                        CompileResult::Pred(CompiledPred::I64Range(s, lo, hi))
                    }
                }
                ColSlice::F64(s) => {
                    let lo = min.unwrap_or(f64::NEG_INFINITY);
                    let hi = max.unwrap_or(f64::INFINITY);
                    if lo.is_nan() || hi.is_nan() || lo > hi {
                        CompileResult::AlwaysFalse
                    } else {
                        // Even with (-inf, +inf), NaN must be rejected.
                        CompileResult::Pred(CompiledPred::F64Range(s, lo, hi))
                    }
                }
            }
        }
        Predicate::In { values, .. } => {
            macro_rules! int_in {
                ($s:expr, $t:ty, $var:ident) => {
                    match compile_int_in(values, f64::from(<$t>::MIN), f64::from(<$t>::MAX), |x| {
                        x as $t
                    }) {
                        None => CompileResult::AlwaysFalse,
                        Some(set) => CompileResult::Pred(CompiledPred::$var($s, set)),
                    }
                };
            }
            match col {
                ColSlice::I8(s) => int_in!(s, i8, I8In),
                ColSlice::I16(s) => int_in!(s, i16, I16In),
                ColSlice::U16(s) => int_in!(s, u16, U16In),
                ColSlice::I32(s) => int_in!(s, i32, I32In),
                ColSlice::U32(s) => int_in!(s, u32, U32In),
                ColSlice::I64(s) => match compile_f64_bits_in(values) {
                    None => CompileResult::AlwaysFalse,
                    Some((set, _)) => CompileResult::Pred(CompiledPred::I64In(s, set)),
                },
                ColSlice::F64(s) => match compile_f64_bits_in(values) {
                    None => CompileResult::AlwaysFalse,
                    Some((SmallOrSet::Small(bits, len), false)) => {
                        let mut vals = [0.0f64; 8];
                        for (dst, &b) in vals[..len].iter_mut().zip(&bits[..len]) {
                            *dst = f64::from_bits(b);
                        }
                        CompileResult::Pred(CompiledPred::F64InFinite(s, vals, len))
                    }
                    Some((set, _)) => CompileResult::Pred(CompiledPred::F64InBits(s, set)),
                },
            }
        }
    }
}

#[inline]
fn scalar_word_mask<T: Copy>(slice: &[T], pred: impl Fn(T) -> bool) -> u64 {
    let mut mask = 0u64;
    for (i, &x) in slice.iter().enumerate() {
        if pred(x) {
            mask |= 1u64 << i;
        }
    }
    mask
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn mask64_i32_range_avx2(s: &[i32], lo: i32, hi: i32) -> u64 {
    use std::arch::x86_64::{
        __m256i, _mm256_castsi256_ps, _mm256_cmpgt_epi32, _mm256_loadu_si256, _mm256_movemask_ps,
        _mm256_or_si256, _mm256_set1_epi32,
    };
    debug_assert_eq!(s.len(), 64);
    let vlo = _mm256_set1_epi32(lo);
    let vhi = _mm256_set1_epi32(hi);
    let p = s.as_ptr();
    let mut out = 0u64;
    for k in 0..8usize {
        // SAFETY: `s.len() == 64` and `k * 8 + 8 <= 64`.
        let x = _mm256_loadu_si256(p.add(k * 8).cast::<__m256i>());
        let bad = _mm256_or_si256(_mm256_cmpgt_epi32(vlo, x), _mm256_cmpgt_epi32(x, vhi));
        let good = ((!_mm256_movemask_ps(_mm256_castsi256_ps(bad))) & 0xff) as u64;
        out |= good << (k * 8);
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn mask64_u32_range_avx2(s: &[u32], lo: u32, hi: u32) -> u64 {
    use std::arch::x86_64::{
        __m256i, _mm256_castsi256_ps, _mm256_cmpgt_epi32, _mm256_loadu_si256, _mm256_movemask_ps,
        _mm256_or_si256, _mm256_set1_epi32, _mm256_xor_si256,
    };
    debug_assert_eq!(s.len(), 64);
    let sign = _mm256_set1_epi32(i32::MIN);
    let vlo = _mm256_set1_epi32((lo ^ 0x8000_0000) as i32);
    let vhi = _mm256_set1_epi32((hi ^ 0x8000_0000) as i32);
    let p = s.as_ptr();
    let mut out = 0u64;
    for k in 0..8usize {
        // SAFETY: `s.len() == 64` and `k * 8 + 8 <= 64`.
        let x = _mm256_xor_si256(_mm256_loadu_si256(p.add(k * 8).cast::<__m256i>()), sign);
        let bad = _mm256_or_si256(_mm256_cmpgt_epi32(vlo, x), _mm256_cmpgt_epi32(x, vhi));
        let good = ((!_mm256_movemask_ps(_mm256_castsi256_ps(bad))) & 0xff) as u64;
        out |= good << (k * 8);
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn mask64_i32_in_avx2(s: &[i32], vals: &[i32; 8], len: usize) -> u64 {
    use std::arch::x86_64::{
        __m256i, _mm256_castsi256_ps, _mm256_cmpeq_epi32, _mm256_loadu_si256, _mm256_movemask_ps,
        _mm256_or_si256, _mm256_set1_epi32,
    };
    debug_assert_eq!(s.len(), 64);
    let mut targets = [_mm256_set1_epi32(vals[0]); 8];
    for (dst, &v) in targets[1..len].iter_mut().zip(&vals[1..len]) {
        *dst = _mm256_set1_epi32(v);
    }
    let p = s.as_ptr();
    let mut out = 0u64;
    for k in 0..8usize {
        // SAFETY: `s.len() == 64` and `k * 8 + 8 <= 64`.
        let x = _mm256_loadu_si256(p.add(k * 8).cast::<__m256i>());
        let mut eq = _mm256_cmpeq_epi32(x, targets[0]);
        for t in &targets[1..len] {
            eq = _mm256_or_si256(eq, _mm256_cmpeq_epi32(x, *t));
        }
        let m = (_mm256_movemask_ps(_mm256_castsi256_ps(eq)) as u64) & 0xff;
        out |= m << (k * 8);
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn mask64_i16_range_avx2(s: &[i16], lo: i16, hi: i16) -> u64 {
    use std::arch::x86_64::{
        __m256i, _mm256_cmpgt_epi16, _mm256_loadu_si256, _mm256_movemask_epi8, _mm256_or_si256,
        _mm256_packs_epi16, _mm256_permute4x64_epi64, _mm256_set1_epi16,
    };
    debug_assert_eq!(s.len(), 64);
    let vlo = _mm256_set1_epi16(lo);
    let vhi = _mm256_set1_epi16(hi);
    let p = s.as_ptr();
    // SAFETY: `s.len() == 64` covers offsets 0, 16, 32, 48.
    let x0 = _mm256_loadu_si256(p.cast::<__m256i>());
    let x1 = _mm256_loadu_si256(p.add(16).cast::<__m256i>());
    let x2 = _mm256_loadu_si256(p.add(32).cast::<__m256i>());
    let x3 = _mm256_loadu_si256(p.add(48).cast::<__m256i>());
    let b0 = _mm256_or_si256(_mm256_cmpgt_epi16(vlo, x0), _mm256_cmpgt_epi16(x0, vhi));
    let b1 = _mm256_or_si256(_mm256_cmpgt_epi16(vlo, x1), _mm256_cmpgt_epi16(x1, vhi));
    let b2 = _mm256_or_si256(_mm256_cmpgt_epi16(vlo, x2), _mm256_cmpgt_epi16(x2, vhi));
    let b3 = _mm256_or_si256(_mm256_cmpgt_epi16(vlo, x3), _mm256_cmpgt_epi16(x3, vhi));
    let p01 = _mm256_permute4x64_epi64(_mm256_packs_epi16(b0, b1), 0xD8);
    let p23 = _mm256_permute4x64_epi64(_mm256_packs_epi16(b2, b3), 0xD8);
    let lo_mask = !(_mm256_movemask_epi8(p01) as u32);
    let hi_mask = !(_mm256_movemask_epi8(p23) as u32);
    u64::from(lo_mask) | (u64::from(hi_mask) << 32)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn mask64_u16_range_avx2(s: &[u16], lo: u16, hi: u16) -> u64 {
    use std::arch::x86_64::{
        __m256i, _mm256_cmpgt_epi16, _mm256_loadu_si256, _mm256_movemask_epi8, _mm256_or_si256,
        _mm256_packs_epi16, _mm256_permute4x64_epi64, _mm256_set1_epi16, _mm256_xor_si256,
    };
    debug_assert_eq!(s.len(), 64);
    let sign = _mm256_set1_epi16(i16::MIN);
    let vlo = _mm256_set1_epi16((lo ^ 0x8000) as i16);
    let vhi = _mm256_set1_epi16((hi ^ 0x8000) as i16);
    let p = s.as_ptr();
    // SAFETY: `s.len() == 64`.
    let x0 = _mm256_xor_si256(_mm256_loadu_si256(p.cast::<__m256i>()), sign);
    let x1 = _mm256_xor_si256(_mm256_loadu_si256(p.add(16).cast::<__m256i>()), sign);
    let x2 = _mm256_xor_si256(_mm256_loadu_si256(p.add(32).cast::<__m256i>()), sign);
    let x3 = _mm256_xor_si256(_mm256_loadu_si256(p.add(48).cast::<__m256i>()), sign);
    let b0 = _mm256_or_si256(_mm256_cmpgt_epi16(vlo, x0), _mm256_cmpgt_epi16(x0, vhi));
    let b1 = _mm256_or_si256(_mm256_cmpgt_epi16(vlo, x1), _mm256_cmpgt_epi16(x1, vhi));
    let b2 = _mm256_or_si256(_mm256_cmpgt_epi16(vlo, x2), _mm256_cmpgt_epi16(x2, vhi));
    let b3 = _mm256_or_si256(_mm256_cmpgt_epi16(vlo, x3), _mm256_cmpgt_epi16(x3, vhi));
    let p01 = _mm256_permute4x64_epi64(_mm256_packs_epi16(b0, b1), 0xD8);
    let p23 = _mm256_permute4x64_epi64(_mm256_packs_epi16(b2, b3), 0xD8);
    let lo_mask = !(_mm256_movemask_epi8(p01) as u32);
    let hi_mask = !(_mm256_movemask_epi8(p23) as u32);
    u64::from(lo_mask) | (u64::from(hi_mask) << 32)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn mask64_i16_in_avx2(s: &[i16], vals: &[i16; 8], len: usize) -> u64 {
    use std::arch::x86_64::{
        __m256i, _mm256_cmpeq_epi16, _mm256_loadu_si256, _mm256_movemask_epi8, _mm256_or_si256,
        _mm256_packs_epi16, _mm256_permute4x64_epi64, _mm256_set1_epi16,
    };
    debug_assert_eq!(s.len(), 64);
    let mut targets = [_mm256_set1_epi16(vals[0]); 8];
    for (dst, &v) in targets[1..len].iter_mut().zip(&vals[1..len]) {
        *dst = _mm256_set1_epi16(v);
    }
    let p = s.as_ptr();
    macro_rules! cmp16 {
        ($off:literal) => {{
            let x = _mm256_loadu_si256(p.add($off).cast::<__m256i>());
            let mut eq = _mm256_cmpeq_epi16(x, targets[0]);
            for t in &targets[1..len] {
                eq = _mm256_or_si256(eq, _mm256_cmpeq_epi16(x, *t));
            }
            eq
        }};
    }
    // SAFETY: `s.len() == 64`.
    let e0 = cmp16!(0);
    let e1 = cmp16!(16);
    let e2 = cmp16!(32);
    let e3 = cmp16!(48);
    let p01 = _mm256_permute4x64_epi64(_mm256_packs_epi16(e0, e1), 0xD8);
    let p23 = _mm256_permute4x64_epi64(_mm256_packs_epi16(e2, e3), 0xD8);
    let lo_mask = _mm256_movemask_epi8(p01) as u32;
    let hi_mask = _mm256_movemask_epi8(p23) as u32;
    u64::from(lo_mask) | (u64::from(hi_mask) << 32)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn mask64_i8_range_avx2(s: &[i8], lo: i8, hi: i8) -> u64 {
    use std::arch::x86_64::{
        __m256i, _mm256_cmpgt_epi8, _mm256_loadu_si256, _mm256_movemask_epi8, _mm256_or_si256,
        _mm256_set1_epi8,
    };
    debug_assert_eq!(s.len(), 64);
    let vlo = _mm256_set1_epi8(lo);
    let vhi = _mm256_set1_epi8(hi);
    let p = s.as_ptr();
    // SAFETY: `s.len() == 64`.
    let x0 = _mm256_loadu_si256(p.cast::<__m256i>());
    let x1 = _mm256_loadu_si256(p.add(32).cast::<__m256i>());
    let b0 = _mm256_or_si256(_mm256_cmpgt_epi8(vlo, x0), _mm256_cmpgt_epi8(x0, vhi));
    let b1 = _mm256_or_si256(_mm256_cmpgt_epi8(vlo, x1), _mm256_cmpgt_epi8(x1, vhi));
    let lo_mask = !(_mm256_movemask_epi8(b0) as u32);
    let hi_mask = !(_mm256_movemask_epi8(b1) as u32);
    u64::from(lo_mask) | (u64::from(hi_mask) << 32)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn mask64_f64_range_avx2(s: &[f64], lo: f64, hi: f64) -> u64 {
    use std::arch::x86_64::{
        _mm256_and_pd, _mm256_cmp_pd, _mm256_loadu_pd, _mm256_movemask_pd, _mm256_set1_pd,
        _CMP_GE_OQ, _CMP_LE_OQ,
    };
    debug_assert_eq!(s.len(), 64);
    let vlo = _mm256_set1_pd(lo);
    let vhi = _mm256_set1_pd(hi);
    let p = s.as_ptr();
    let mut out = 0u64;
    for k in 0..16usize {
        // SAFETY: `s.len() == 64` and `k * 4 + 4 <= 64`.
        let x = _mm256_loadu_pd(p.add(k * 4));
        let ok = _mm256_and_pd(
            _mm256_cmp_pd(x, vlo, _CMP_GE_OQ),
            _mm256_cmp_pd(x, vhi, _CMP_LE_OQ),
        );
        out |= (_mm256_movemask_pd(ok) as u64) << (k * 4);
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn mask64_f64_in_avx2(s: &[f64], vals: &[f64; 8], len: usize) -> u64 {
    use std::arch::x86_64::{
        _mm256_cmp_pd, _mm256_loadu_pd, _mm256_movemask_pd, _mm256_or_pd, _mm256_set1_pd,
        _CMP_EQ_OQ,
    };
    debug_assert_eq!(s.len(), 64);
    let mut targets = [_mm256_set1_pd(vals[0]); 8];
    for (dst, &v) in targets[1..len].iter_mut().zip(&vals[1..len]) {
        *dst = _mm256_set1_pd(v);
    }
    let p = s.as_ptr();
    let mut out = 0u64;
    for k in 0..16usize {
        // SAFETY: `s.len() == 64` and `k * 4 + 4 <= 64`.
        let x = _mm256_loadu_pd(p.add(k * 4));
        let mut eq = _mm256_cmp_pd(x, targets[0], _CMP_EQ_OQ);
        for t in &targets[1..len] {
            eq = _mm256_or_pd(eq, _mm256_cmp_pd(x, *t, _CMP_EQ_OQ));
        }
        out |= (_mm256_movemask_pd(eq) as u64) << (k * 4);
    }
    out
}

#[inline]
fn apply_small_or_set<T: Copy + Eq + std::hash::Hash>(slice: &[T], set: &SmallOrSet<T>) -> u64 {
    match set {
        SmallOrSet::Small(arr, len) => {
            let targets = &arr[..*len];
            scalar_word_mask(slice, |x| targets.contains(&x))
        }
        SmallOrSet::Set(hs) => scalar_word_mask(slice, |x| hs.contains(&x)),
    }
}

fn eval_word(pred: &CompiledPred<'_>, lo: usize, hi: usize, has_avx2: bool) -> u64 {
    let full64 = (hi - lo) == 64;
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (full64, has_avx2);
    match pred {
        CompiledPred::I8Range(s, l, h) => {
            let sub = &s[lo..hi];
            #[cfg(target_arch = "x86_64")]
            if full64 && has_avx2 {
                // SAFETY: `has_avx2` verified AVX2 and `sub.len() == 64`.
                return unsafe { mask64_i8_range_avx2(sub, *l, *h) };
            }
            scalar_word_mask(sub, |x| (*l..=*h).contains(&x))
        }
        CompiledPred::I8In(s, set) => apply_small_or_set(&s[lo..hi], set),
        CompiledPred::I16Range(s, l, h) => {
            let sub = &s[lo..hi];
            #[cfg(target_arch = "x86_64")]
            if full64 && has_avx2 {
                // SAFETY: `has_avx2` verified AVX2 and `sub.len() == 64`.
                return unsafe { mask64_i16_range_avx2(sub, *l, *h) };
            }
            scalar_word_mask(sub, |x| (*l..=*h).contains(&x))
        }
        CompiledPred::I16In(s, set) => {
            let sub = &s[lo..hi];
            #[cfg(target_arch = "x86_64")]
            if let Some((arr, len)) = match set {
                SmallOrSet::Small(arr, len) if full64 && has_avx2 => Some((arr, *len)),
                _ => None,
            } {
                // SAFETY: `has_avx2` verified AVX2 and `sub.len() == 64`.
                return unsafe { mask64_i16_in_avx2(sub, arr, len) };
            }
            apply_small_or_set(sub, set)
        }
        CompiledPred::U16Range(s, l, h) => {
            let sub = &s[lo..hi];
            #[cfg(target_arch = "x86_64")]
            if full64 && has_avx2 {
                // SAFETY: `has_avx2` verified AVX2 and `sub.len() == 64`.
                return unsafe { mask64_u16_range_avx2(sub, *l, *h) };
            }
            scalar_word_mask(sub, |x| (*l..=*h).contains(&x))
        }
        CompiledPred::U16In(s, set) => apply_small_or_set(&s[lo..hi], set),
        CompiledPred::I32Range(s, l, h) => {
            let sub = &s[lo..hi];
            #[cfg(target_arch = "x86_64")]
            if full64 && has_avx2 {
                // SAFETY: `has_avx2` verified AVX2 and `sub.len() == 64`.
                return unsafe { mask64_i32_range_avx2(sub, *l, *h) };
            }
            scalar_word_mask(sub, |x| (*l..=*h).contains(&x))
        }
        CompiledPred::I32In(s, set) => {
            let sub = &s[lo..hi];
            #[cfg(target_arch = "x86_64")]
            if let Some((arr, len)) = match set {
                SmallOrSet::Small(arr, len) if full64 && has_avx2 => Some((arr, *len)),
                _ => None,
            } {
                // SAFETY: `has_avx2` verified AVX2 and `sub.len() == 64`.
                return unsafe { mask64_i32_in_avx2(sub, arr, len) };
            }
            apply_small_or_set(sub, set)
        }
        CompiledPred::U32Range(s, l, h) => {
            let sub = &s[lo..hi];
            #[cfg(target_arch = "x86_64")]
            if full64 && has_avx2 {
                // SAFETY: `has_avx2` verified AVX2 and `sub.len() == 64`.
                return unsafe { mask64_u32_range_avx2(sub, *l, *h) };
            }
            scalar_word_mask(sub, |x| (*l..=*h).contains(&x))
        }
        CompiledPred::U32In(s, set) => apply_small_or_set(&s[lo..hi], set),
        CompiledPred::I64Range(s, l, h) => {
            scalar_word_mask(&s[lo..hi], |x| (*l..=*h).contains(&(x as f64)))
        }
        CompiledPred::I64In(s, set) => match set {
            SmallOrSet::Small(arr, len) => {
                let targets = &arr[..*len];
                scalar_word_mask(&s[lo..hi], |x| {
                    let b = (x as f64 + 0.0).to_bits();
                    targets.contains(&b)
                })
            }
            SmallOrSet::Set(hs) => scalar_word_mask(&s[lo..hi], |x| {
                let b = (x as f64 + 0.0).to_bits();
                hs.contains(&b)
            }),
        },
        CompiledPred::F64Range(s, l, h) => {
            let sub = &s[lo..hi];
            #[cfg(target_arch = "x86_64")]
            if full64 && has_avx2 {
                // SAFETY: `has_avx2` verified AVX2 and `sub.len() == 64`.
                return unsafe { mask64_f64_range_avx2(sub, *l, *h) };
            }
            scalar_word_mask(sub, |x| (*l..=*h).contains(&x))
        }
        CompiledPred::F64InFinite(s, arr, len) => {
            let sub = &s[lo..hi];
            #[cfg(target_arch = "x86_64")]
            if full64 && has_avx2 {
                // SAFETY: `has_avx2` verified AVX2 and `sub.len() == 64`.
                return unsafe { mask64_f64_in_avx2(sub, arr, *len) };
            }
            let targets = &arr[..*len];
            scalar_word_mask(sub, |x| targets.contains(&(x + 0.0)))
        }
        CompiledPred::F64InBits(s, set) => match set {
            SmallOrSet::Small(arr, len) => {
                let targets = &arr[..*len];
                scalar_word_mask(&s[lo..hi], |x| {
                    let b = (x + 0.0).to_bits();
                    targets.contains(&b)
                })
            }
            SmallOrSet::Set(hs) => scalar_word_mask(&s[lo..hi], |x| {
                let b = (x + 0.0).to_bits();
                hs.contains(&b)
            }),
        },
    }
}

fn eval_chunk(preds: &[CompiledPred<'_>], base: usize, end: usize, has_avx2: bool) -> Vec<u64> {
    let len = end - base;
    if len == 0 {
        return Vec::new();
    }
    let n_words = len.div_ceil(64);
    let mut bits = [u64::MAX; 256];
    let rem = len % 64;
    if rem != 0 {
        bits[n_words - 1] = (1u64 << rem) - 1;
    }
    for pred in preds {
        let mut any = 0u64;
        for (w, word) in bits[..n_words].iter_mut().enumerate() {
            if *word == 0 {
                continue;
            }
            let w_lo = base + w * 64;
            let w_hi = (w_lo + 64).min(end);
            *word &= eval_word(pred, w_lo, w_hi, has_avx2);
            any |= *word;
        }
        if any == 0 {
            return Vec::new();
        }
    }
    let count: usize = bits[..n_words]
        .iter()
        .map(|&w| w.count_ones() as usize)
        .sum();
    let mut out = Vec::with_capacity(count);
    for (w, &word_orig) in bits[..n_words].iter().enumerate() {
        let mut word = word_orig;
        let word_base = (base + w * 64) as u64;
        while word != 0 {
            let tz = word.trailing_zeros();
            out.push(word_base + u64::from(tz));
            word &= word - 1;
        }
    }
    out
}

fn run_compiled(n: usize, compiled: &[CompiledPred<'_>]) -> Vec<u64> {
    if n == 0 {
        return Vec::new();
    }
    if compiled.is_empty() {
        return (0..n as u64).collect();
    }
    #[cfg(target_arch = "x86_64")]
    let has_avx2 = std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let has_avx2 = false;

    const CHUNK: usize = 16_384;
    if n <= CHUNK {
        return eval_chunk(compiled, 0, n, has_avx2);
    }
    let n_chunks = n.div_ceil(CHUNK);
    let parts: Vec<Vec<u64>> = (0..n_chunks)
        .into_par_iter()
        .map(|c| {
            let base = c * CHUNK;
            let end = (base + CHUNK).min(n);
            eval_chunk(compiled, base, end, has_avx2)
        })
        .collect();
    let total: usize = parts.iter().map(Vec::len).sum();
    let mut out = Vec::with_capacity(total);
    for part in parts {
        out.extend_from_slice(&part);
    }
    out
}

/// Trace numbers, ascending, whose headers pass every predicate (X-29).
///
/// The test runs in parallel over the columns. No per-trace object is built.
pub fn filter_columns(cols: &HeaderColumns, preds: &[Predicate]) -> Result<Vec<u64>> {
    let n = cols.len();
    let mut compiled = Vec::with_capacity(preds.len());
    let mut impossible = false;
    for pred in preds {
        let col = cols.column(pred.field())?;
        if col.len() != n {
            return Err(invalid(format!("column {} is not {n} long", pred.field())));
        }
        if !impossible {
            match compile_pred(ColSlice::from_values(col), pred) {
                CompileResult::Pred(p) => compiled.push(p),
                CompileResult::AlwaysTrue => {}
                CompileResult::AlwaysFalse => impossible = true,
            }
        }
    }
    if impossible {
        return Ok(Vec::new());
    }
    Ok(run_compiled(n, &compiled))
}

/// Scan only the header fields the predicates name, then [`filter_columns`].
///
/// `inline`, `crossline`, and `offset` follow the bytes the file was opened
/// with. Other names come from [`HeaderSpec::standard`].
pub fn filter<R: ReadAt>(file: &File<R>, preds: &[Predicate]) -> Result<Vec<u64>> {
    if preds.is_empty() {
        return Ok((0..file.layout().n_traces).collect());
    }
    file.verify_geometry()?;
    let spec = spec_for(file, preds.iter().map(Predicate::field))?;
    let header_len = file.layout().header_len() as u64;
    for field in &spec.fields {
        let width = field.dtype.width() as u64;
        if field.byte == 0 || u64::from(field.byte - 1) + width > header_len {
            return Err(invalid(format!(
                "header field byte {} width {} is outside the trace header",
                field.byte, width
            )));
        }
    }
    let mut missing: Vec<HeaderField> = Vec::new();
    for field in &spec.fields {
        if cached_column_values(file, field).is_none() {
            missing.push(field.clone());
        }
    }
    let scanned = if missing.is_empty() {
        None
    } else {
        Some(file.par_header_columns(&HeaderSpec { fields: missing })?)
    };
    let n = file.layout().n_traces as usize;
    let mut compiled = Vec::with_capacity(preds.len());
    let mut impossible = false;
    for pred in preds {
        let field = spec
            .fields
            .iter()
            .find(|f| f.name.as_deref() == Some(pred.field()))
            .expect("field present in spec");
        let col = if let Some(cached) = cached_column_values(file, field) {
            cached
        } else {
            ColSlice::from_values(scanned.as_ref().unwrap().column(pred.field())?)
        };
        if col.len() != n {
            return Err(invalid(format!("column {} is not {n} long", pred.field())));
        }
        if !impossible {
            match compile_pred(col, pred) {
                CompileResult::Pred(p) => compiled.push(p),
                CompileResult::AlwaysTrue => {}
                CompileResult::AlwaysFalse => impossible = true,
            }
        }
    }
    if impossible {
        return Ok(Vec::new());
    }
    Ok(run_compiled(n, &compiled))
}

/// A header spec holding just the named fields.
pub(crate) fn spec_for<'a, R: ReadAt>(
    file: &File<R>,
    names: impl Iterator<Item = &'a str>,
) -> Result<HeaderSpec> {
    let geometry = file.geometry();
    let mut fields: Vec<HeaderField> = Vec::new();
    for name in names {
        if fields.iter().any(|f| f.name.as_deref() == Some(name)) {
            continue;
        }
        let (byte, dtype) = match name {
            "inline" => (geometry.inline_byte, HeaderDtype::I32),
            "crossline" => (geometry.crossline_byte, HeaderDtype::I32),
            "offset" => (geometry.offset_byte, HeaderDtype::I32),
            _ => STANDARD_FIELDS
                .iter()
                .find(|&&(_, _, n)| n == name)
                .map(|&(b, d, _)| (b, d))
                .ok_or_else(|| invalid(format!("no standard header field named {name}")))?,
        };
        fields.push(HeaderField::new(byte, dtype, name));
    }
    Ok(HeaderSpec { fields })
}
