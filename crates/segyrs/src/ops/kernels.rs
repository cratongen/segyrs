use rayon::prelude::*;

use crate::endian::{self, Endian};
use crate::error::Result;
use crate::file::{File, ReadAt};
use crate::ops::{
    borrow_window, check_traces, encode_value, eof_err, f32_toward, int_bounds, invalid,
    stream_chunk_traces, stream_chunks, Budget, OutputSpec, Round, TraceSink,
};
use crate::sample::{self, SampleFormat, Samples, SamplesMut};

/// Moments and extremes of the finite samples. NaN and infinite samples are
/// counted apart and left out of the rest.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stats {
    pub count: u64,
    pub nan: u64,
    pub infinite: u64,
    /// NaN when `count` is zero.
    pub min: f64,
    /// NaN when `count` is zero.
    pub max: f64,
    pub mean: f64,
    /// Sum of squared deviations from the mean.
    pub m2: f64,
    pub sum_sq: f64,
}

impl Stats {
    fn empty() -> Self {
        Self {
            count: 0,
            nan: 0,
            infinite: 0,
            min: f64::INFINITY,
            max: f64::NEG_INFINITY,
            mean: 0.0,
            m2: 0.0,
            sum_sq: 0.0,
        }
    }

    /// Population variance.
    pub fn variance(&self) -> f64 {
        self.m2 / self.count as f64
    }

    pub fn std(&self) -> f64 {
        self.variance().sqrt()
    }

    /// Root mean square over all finite samples.
    pub fn rms(&self) -> f64 {
        (self.sum_sq / self.count as f64).sqrt()
    }

    /// Chan, Golub and LeVeque pairwise update.
    fn merge(&mut self, other: &Self) {
        self.nan += other.nan;
        self.infinite += other.infinite;
        if other.count == 0 {
            return;
        }
        if self.count == 0 {
            let (nan, inf) = (self.nan, self.infinite);
            *self = *other;
            self.nan = nan;
            self.infinite = inf;
            return;
        }
        let (na, nb) = (self.count as f64, other.count as f64);
        let n = na + nb;
        let delta = other.mean - self.mean;
        self.mean += delta * nb / n;
        self.m2 += other.m2 + delta * delta * na * nb / n;
        self.count += other.count;
        self.min = self.min.min(other.min);
        self.max = self.max.max(other.max);
        self.sum_sq += other.sum_sq;
    }

    /// Deterministic statistics over one decoded trace in L1 cache.
    fn of_trace(samples: &Samples) -> Self {
        match samples {
            Samples::F32(v) => stats_f32(v),
            Samples::F64(v) => stats_f64(v),
            Samples::I8(v) => stats_small_int(v, i64::from),
            Samples::U8(v) => stats_small_int(v, i64::from),
            Samples::I16(v) => stats_small_int(v, i64::from),
            Samples::U16(v) => stats_small_int(v, i64::from),
            Samples::I32(v) => stats_i32(v),
            Samples::U32(v) => stats_wide_int(v, f64::from),
            Samples::I64(v) => stats_wide_int(v, |x| x as f64),
            Samples::U64(v) => stats_wide_int(v, |x| x as f64),
        }
    }
}

/// Exact single-pass integer stats for 8/16-bit samples (`i128` never overflows
/// and eliminates catastrophic cancellation even with large DC offsets).
fn stats_small_int<T: Copy>(v: &[T], to_i64: impl Fn(T) -> i64) -> Stats {
    if v.is_empty() {
        return Stats::empty();
    }
    let mut min_v = i64::MAX;
    let mut max_v = i64::MIN;
    let mut sum: i128 = 0;
    let mut sum_sq: i128 = 0;
    for &x in v {
        let xi = to_i64(x);
        if xi < min_v {
            min_v = xi;
        }
        if xi > max_v {
            max_v = xi;
        }
        let x128 = i128::from(xi);
        sum += x128;
        sum_sq += x128 * x128;
    }
    let n = v.len() as u64;
    let n128 = i128::from(n);
    let nf = n as f64;
    let m2_num = n128 * sum_sq - sum * sum;
    Stats {
        count: n,
        nan: 0,
        infinite: 0,
        min: min_v as f64,
        max: max_v as f64,
        mean: (sum as f64) / nf,
        m2: (m2_num as f64) / nf,
        sum_sq: sum_sq as f64,
    }
}

/// Zero-NaN two-pass stats for 32/64-bit integers.
fn stats_wide_int<T: Copy>(v: &[T], to_f64: impl Fn(T) -> f64) -> Stats {
    if v.is_empty() {
        return Stats::empty();
    }
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    for &raw in v {
        let x = to_f64(raw);
        sum += x;
        sum_sq += x * x;
        min_v = min_v.min(x);
        max_v = max_v.max(x);
    }
    let n = v.len() as u64;
    let mean = sum / n as f64;
    let mut m2 = 0.0f64;
    for &raw in v {
        let d = to_f64(raw) - mean;
        m2 += d * d;
    }
    Stats {
        count: n,
        nan: 0,
        infinite: 0,
        min: min_v,
        max: max_v,
        mean,
        m2,
        sum_sq,
    }
}

fn stats_i32(v: &[i32]) -> Stats {
    if v.is_empty() {
        return Stats::empty();
    }
    #[cfg(target_arch = "x86_64")]
    {
        if v.len() >= 8
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2 and FMA were just detected.
            return unsafe { stats_i32_avx2_fma(v) };
        }
    }
    stats_wide_int(v, f64::from)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn stats_i32_avx2_fma(v: &[i32]) -> Stats {
    use std::arch::x86_64::{
        __m128i, _mm256_add_pd, _mm256_cvtepi32_pd, _mm256_fmadd_pd, _mm256_max_pd, _mm256_min_pd,
        _mm256_set1_pd, _mm256_setzero_pd, _mm256_storeu_pd, _mm256_sub_pd, _mm_loadu_si128,
    };

    let len = v.len();
    let ptr = v.as_ptr();
    let mut v_sum = _mm256_setzero_pd();
    let mut v_sq = _mm256_setzero_pd();
    let mut v_min = _mm256_set1_pd(f64::INFINITY);
    let mut v_max = _mm256_set1_pd(f64::NEG_INFINITY);
    let mut i = 0usize;
    while i + 4 <= len {
        // SAFETY: `i + 4 <= len`.
        let x = _mm256_cvtepi32_pd(_mm_loadu_si128(ptr.add(i).cast::<__m128i>()));
        v_sum = _mm256_add_pd(v_sum, x);
        v_sq = _mm256_fmadd_pd(x, x, v_sq);
        v_min = _mm256_min_pd(v_min, x);
        v_max = _mm256_max_pd(v_max, x);
        i += 4;
    }
    let mut sum_lanes = [0.0f64; 4];
    let mut sq_lanes = [0.0f64; 4];
    let mut min_lanes = [0.0f64; 4];
    let mut max_lanes = [0.0f64; 4];
    _mm256_storeu_pd(sum_lanes.as_mut_ptr(), v_sum);
    _mm256_storeu_pd(sq_lanes.as_mut_ptr(), v_sq);
    _mm256_storeu_pd(min_lanes.as_mut_ptr(), v_min);
    _mm256_storeu_pd(max_lanes.as_mut_ptr(), v_max);
    let mut sum = (sum_lanes[0] + sum_lanes[1]) + (sum_lanes[2] + sum_lanes[3]);
    let mut sum_sq = (sq_lanes[0] + sq_lanes[1]) + (sq_lanes[2] + sq_lanes[3]);
    let mut min_v = min_lanes[0]
        .min(min_lanes[1])
        .min(min_lanes[2].min(min_lanes[3]));
    let mut max_v = max_lanes[0]
        .max(max_lanes[1])
        .max(max_lanes[2].max(max_lanes[3]));
    for &raw in &v[i..] {
        let x = f64::from(raw);
        sum += x;
        sum_sq += x * x;
        min_v = min_v.min(x);
        max_v = max_v.max(x);
    }
    let n = len as u64;
    let mean = sum / n as f64;
    let v_mean = _mm256_set1_pd(mean);
    let mut v_m2 = _mm256_setzero_pd();
    let mut j = 0usize;
    while j + 4 <= len {
        // SAFETY: `j + 4 <= len`.
        let x = _mm256_cvtepi32_pd(_mm_loadu_si128(ptr.add(j).cast::<__m128i>()));
        let d = _mm256_sub_pd(x, v_mean);
        v_m2 = _mm256_fmadd_pd(d, d, v_m2);
        j += 4;
    }
    let mut m2_lanes = [0.0f64; 4];
    _mm256_storeu_pd(m2_lanes.as_mut_ptr(), v_m2);
    let mut m2 = (m2_lanes[0] + m2_lanes[1]) + (m2_lanes[2] + m2_lanes[3]);
    for &raw in &v[j..] {
        let d = f64::from(raw) - mean;
        m2 += d * d;
    }
    Stats {
        count: n,
        nan: 0,
        infinite: 0,
        min: min_v,
        max: max_v,
        mean,
        m2,
        sum_sq,
    }
}

fn stats_f32(v: &[f32]) -> Stats {
    if v.is_empty() {
        return Stats::empty();
    }
    #[cfg(target_arch = "x86_64")]
    {
        if v.len() >= 8
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2 and FMA were just detected.
            return unsafe { stats_f32_avx2_fma(v) };
        }
    }
    stats_f32_scalar(v)
}

fn stats_f32_scalar(v: &[f32]) -> Stats {
    let mut s = Stats::empty();
    let mut sum = 0.0f64;
    for &raw in v {
        let x = f64::from(raw);
        if x.is_nan() {
            s.nan += 1;
        } else if x.is_infinite() {
            s.infinite += 1;
        } else {
            s.count += 1;
            sum += x;
            s.sum_sq += x * x;
            s.min = s.min.min(x);
            s.max = s.max.max(x);
        }
    }
    if s.count > 0 {
        s.mean = sum / s.count as f64;
        let mean = s.mean;
        for &raw in v {
            let x = f64::from(raw);
            if x.is_finite() {
                let d = x - mean;
                s.m2 += d * d;
            }
        }
    }
    s
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn stats_f32_avx2_fma(v: &[f32]) -> Stats {
    use std::arch::x86_64::{
        _mm256_add_pd, _mm256_and_pd, _mm256_castsi256_pd, _mm256_cmp_pd, _mm256_cvtps_pd,
        _mm256_fmadd_pd, _mm256_max_pd, _mm256_min_pd, _mm256_movemask_pd, _mm256_set1_epi64x,
        _mm256_set1_pd, _mm256_setzero_pd, _mm256_storeu_pd, _mm256_sub_pd, _mm_loadu_ps,
        _CMP_LT_OQ,
    };

    let len = v.len();
    let ptr = v.as_ptr();
    let abs_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7fff_ffff_ffff_ffff_u64 as i64));
    let v_inf = _mm256_set1_pd(f64::INFINITY);
    let mut v_sum = _mm256_setzero_pd();
    let mut v_sq = _mm256_setzero_pd();
    let mut v_min = _mm256_set1_pd(f64::INFINITY);
    let mut v_max = _mm256_set1_pd(f64::NEG_INFINITY);
    let mut s = Stats::empty();
    let mut sum_tail = 0.0f64;

    let mut i = 0usize;
    while i + 4 <= len {
        // SAFETY: `i + 4 <= len`.
        let x = _mm256_cvtps_pd(_mm_loadu_ps(ptr.add(i)));
        let fin = _mm256_cmp_pd(_mm256_and_pd(x, abs_mask), v_inf, _CMP_LT_OQ);
        if _mm256_movemask_pd(fin) == 0b1111 {
            v_sum = _mm256_add_pd(v_sum, x);
            v_sq = _mm256_fmadd_pd(x, x, v_sq);
            v_min = _mm256_min_pd(v_min, x);
            v_max = _mm256_max_pd(v_max, x);
            s.count += 4;
        } else {
            for &raw in &v[i..i + 4] {
                let xf = f64::from(raw);
                if xf.is_nan() {
                    s.nan += 1;
                } else if xf.is_infinite() {
                    s.infinite += 1;
                } else {
                    s.count += 1;
                    sum_tail += xf;
                    s.sum_sq += xf * xf;
                    s.min = s.min.min(xf);
                    s.max = s.max.max(xf);
                }
            }
        }
        i += 4;
    }
    let mut sum_lanes = [0.0f64; 4];
    let mut sq_lanes = [0.0f64; 4];
    let mut min_lanes = [0.0f64; 4];
    let mut max_lanes = [0.0f64; 4];
    _mm256_storeu_pd(sum_lanes.as_mut_ptr(), v_sum);
    _mm256_storeu_pd(sq_lanes.as_mut_ptr(), v_sq);
    _mm256_storeu_pd(min_lanes.as_mut_ptr(), v_min);
    _mm256_storeu_pd(max_lanes.as_mut_ptr(), v_max);
    let mut sum = (sum_lanes[0] + sum_lanes[1]) + (sum_lanes[2] + sum_lanes[3]) + sum_tail;
    s.sum_sq += (sq_lanes[0] + sq_lanes[1]) + (sq_lanes[2] + sq_lanes[3]);
    s.min = s
        .min
        .min(min_lanes[0].min(min_lanes[1]))
        .min(min_lanes[2].min(min_lanes[3]));
    s.max = s
        .max
        .max(max_lanes[0].max(max_lanes[1]))
        .max(max_lanes[2].max(max_lanes[3]));
    for &raw in &v[i..] {
        let xf = f64::from(raw);
        if xf.is_nan() {
            s.nan += 1;
        } else if xf.is_infinite() {
            s.infinite += 1;
        } else {
            s.count += 1;
            sum += xf;
            s.sum_sq += xf * xf;
            s.min = s.min.min(xf);
            s.max = s.max.max(xf);
        }
    }
    if s.count > 0 {
        s.mean = sum / s.count as f64;
        let mean = s.mean;
        let v_mean = _mm256_set1_pd(mean);
        let mut v_m2 = _mm256_setzero_pd();
        let all_finite = s.nan == 0 && s.infinite == 0;
        let mut j = 0usize;
        if all_finite {
            while j + 4 <= len {
                // SAFETY: `j + 4 <= len`.
                let x = _mm256_cvtps_pd(_mm_loadu_ps(ptr.add(j)));
                let d = _mm256_sub_pd(x, v_mean);
                v_m2 = _mm256_fmadd_pd(d, d, v_m2);
                j += 4;
            }
        } else {
            while j + 4 <= len {
                // SAFETY: `j + 4 <= len`.
                let x = _mm256_cvtps_pd(_mm_loadu_ps(ptr.add(j)));
                let fin = _mm256_cmp_pd(_mm256_and_pd(x, abs_mask), v_inf, _CMP_LT_OQ);
                let d = _mm256_and_pd(_mm256_sub_pd(x, v_mean), fin);
                v_m2 = _mm256_fmadd_pd(d, d, v_m2);
                j += 4;
            }
        }
        let mut m2_lanes = [0.0f64; 4];
        _mm256_storeu_pd(m2_lanes.as_mut_ptr(), v_m2);
        s.m2 = (m2_lanes[0] + m2_lanes[1]) + (m2_lanes[2] + m2_lanes[3]);
        for &raw in &v[j..] {
            let xf = f64::from(raw);
            if xf.is_finite() {
                let d = xf - mean;
                s.m2 += d * d;
            }
        }
    }
    s
}

fn stats_f64(v: &[f64]) -> Stats {
    if v.is_empty() {
        return Stats::empty();
    }
    #[cfg(target_arch = "x86_64")]
    {
        if v.len() >= 8
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2 and FMA were just detected.
            return unsafe { stats_f64_avx2_fma(v) };
        }
    }
    stats_f64_scalar(v)
}

fn stats_f64_scalar(v: &[f64]) -> Stats {
    let mut s = Stats::empty();
    let mut sum = 0.0f64;
    for &x in v {
        if x.is_nan() {
            s.nan += 1;
        } else if x.is_infinite() {
            s.infinite += 1;
        } else {
            s.count += 1;
            sum += x;
            s.sum_sq += x * x;
            s.min = s.min.min(x);
            s.max = s.max.max(x);
        }
    }
    if s.count > 0 {
        s.mean = sum / s.count as f64;
        let mean = s.mean;
        for &x in v {
            if x.is_finite() {
                let d = x - mean;
                s.m2 += d * d;
            }
        }
    }
    s
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn stats_f64_avx2_fma(v: &[f64]) -> Stats {
    use std::arch::x86_64::{
        _mm256_add_pd, _mm256_and_pd, _mm256_castsi256_pd, _mm256_cmp_pd, _mm256_fmadd_pd,
        _mm256_loadu_pd, _mm256_max_pd, _mm256_min_pd, _mm256_movemask_pd, _mm256_set1_epi64x,
        _mm256_set1_pd, _mm256_setzero_pd, _mm256_storeu_pd, _mm256_sub_pd, _CMP_LT_OQ,
    };

    let len = v.len();
    let ptr = v.as_ptr();
    let abs_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7fff_ffff_ffff_ffff_u64 as i64));
    let v_inf = _mm256_set1_pd(f64::INFINITY);
    let mut v_sum = _mm256_setzero_pd();
    let mut v_sq = _mm256_setzero_pd();
    let mut v_min = _mm256_set1_pd(f64::INFINITY);
    let mut v_max = _mm256_set1_pd(f64::NEG_INFINITY);
    let mut s = Stats::empty();
    let mut sum_tail = 0.0f64;

    let mut i = 0usize;
    while i + 4 <= len {
        // SAFETY: `i + 4 <= len`.
        let x = _mm256_loadu_pd(ptr.add(i));
        let fin = _mm256_cmp_pd(_mm256_and_pd(x, abs_mask), v_inf, _CMP_LT_OQ);
        if _mm256_movemask_pd(fin) == 0b1111 {
            v_sum = _mm256_add_pd(v_sum, x);
            v_sq = _mm256_fmadd_pd(x, x, v_sq);
            v_min = _mm256_min_pd(v_min, x);
            v_max = _mm256_max_pd(v_max, x);
            s.count += 4;
        } else {
            for &xf in &v[i..i + 4] {
                if xf.is_nan() {
                    s.nan += 1;
                } else if xf.is_infinite() {
                    s.infinite += 1;
                } else {
                    s.count += 1;
                    sum_tail += xf;
                    s.sum_sq += xf * xf;
                    s.min = s.min.min(xf);
                    s.max = s.max.max(xf);
                }
            }
        }
        i += 4;
    }
    let mut sum_lanes = [0.0f64; 4];
    let mut sq_lanes = [0.0f64; 4];
    let mut min_lanes = [0.0f64; 4];
    let mut max_lanes = [0.0f64; 4];
    _mm256_storeu_pd(sum_lanes.as_mut_ptr(), v_sum);
    _mm256_storeu_pd(sq_lanes.as_mut_ptr(), v_sq);
    _mm256_storeu_pd(min_lanes.as_mut_ptr(), v_min);
    _mm256_storeu_pd(max_lanes.as_mut_ptr(), v_max);
    let mut sum = (sum_lanes[0] + sum_lanes[1]) + (sum_lanes[2] + sum_lanes[3]) + sum_tail;
    s.sum_sq += (sq_lanes[0] + sq_lanes[1]) + (sq_lanes[2] + sq_lanes[3]);
    s.min = s
        .min
        .min(min_lanes[0].min(min_lanes[1]))
        .min(min_lanes[2].min(min_lanes[3]));
    s.max = s
        .max
        .max(max_lanes[0].max(max_lanes[1]))
        .max(max_lanes[2].max(max_lanes[3]));
    for &xf in &v[i..] {
        if xf.is_nan() {
            s.nan += 1;
        } else if xf.is_infinite() {
            s.infinite += 1;
        } else {
            s.count += 1;
            sum += xf;
            s.sum_sq += xf * xf;
            s.min = s.min.min(xf);
            s.max = s.max.max(xf);
        }
    }
    if s.count > 0 {
        s.mean = sum / s.count as f64;
        let mean = s.mean;
        let v_mean = _mm256_set1_pd(mean);
        let mut v_m2 = _mm256_setzero_pd();
        let all_finite = s.nan == 0 && s.infinite == 0;
        let mut j = 0usize;
        if all_finite {
            while j + 4 <= len {
                // SAFETY: `j + 4 <= len`.
                let x = _mm256_loadu_pd(ptr.add(j));
                let d = _mm256_sub_pd(x, v_mean);
                v_m2 = _mm256_fmadd_pd(d, d, v_m2);
                j += 4;
            }
        } else {
            while j + 4 <= len {
                // SAFETY: `j + 4 <= len`.
                let x = _mm256_loadu_pd(ptr.add(j));
                let fin = _mm256_cmp_pd(_mm256_and_pd(x, abs_mask), v_inf, _CMP_LT_OQ);
                let d = _mm256_and_pd(_mm256_sub_pd(x, v_mean), fin);
                v_m2 = _mm256_fmadd_pd(d, d, v_m2);
                j += 4;
            }
        }
        let mut m2_lanes = [0.0f64; 4];
        _mm256_storeu_pd(m2_lanes.as_mut_ptr(), v_m2);
        s.m2 = (m2_lanes[0] + m2_lanes[1]) + (m2_lanes[2] + m2_lanes[3]);
        for &xf in &v[j..] {
            if xf.is_finite() {
                let d = xf - mean;
                s.m2 += d * d;
            }
        }
    }
    s
}

/// Accumulate `(sum_sq, finite_count)` over an `f32` slice.
fn sum_sq_f32(v: &[f32]) -> (f64, u64) {
    #[cfg(target_arch = "x86_64")]
    {
        if v.len() >= 8
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2 and FMA were just detected.
            return unsafe { sum_sq_f32_avx2_fma(v) };
        }
    }
    let mut sum = 0.0f64;
    let mut n = 0u64;
    for &raw in v {
        let x = f64::from(raw);
        if x.is_finite() {
            sum += x * x;
            n += 1;
        }
    }
    (sum, n)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn sum_sq_f32_avx2_fma(v: &[f32]) -> (f64, u64) {
    use std::arch::x86_64::{
        _mm256_and_pd, _mm256_castsi256_pd, _mm256_cmp_pd, _mm256_cvtps_pd, _mm256_fmadd_pd,
        _mm256_movemask_pd, _mm256_set1_epi64x, _mm256_set1_pd, _mm256_setzero_pd,
        _mm256_storeu_pd, _mm_loadu_ps, _CMP_LT_OQ,
    };

    let len = v.len();
    let ptr = v.as_ptr();
    let abs_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7fff_ffff_ffff_ffff_u64 as i64));
    let v_inf = _mm256_set1_pd(f64::INFINITY);
    let mut v_sq0 = _mm256_setzero_pd();
    let mut v_sq1 = _mm256_setzero_pd();
    let mut sum_tail = 0.0f64;
    let mut n = 0u64;
    let mut i = 0usize;
    while i + 8 <= len {
        // SAFETY: `i + 8 <= len`.
        let x0 = _mm256_cvtps_pd(_mm_loadu_ps(ptr.add(i)));
        let x1 = _mm256_cvtps_pd(_mm_loadu_ps(ptr.add(i + 4)));
        let fin0 = _mm256_cmp_pd(_mm256_and_pd(x0, abs_mask), v_inf, _CMP_LT_OQ);
        let fin1 = _mm256_cmp_pd(_mm256_and_pd(x1, abs_mask), v_inf, _CMP_LT_OQ);
        if (_mm256_movemask_pd(fin0) & _mm256_movemask_pd(fin1)) == 0b1111 {
            v_sq0 = _mm256_fmadd_pd(x0, x0, v_sq0);
            v_sq1 = _mm256_fmadd_pd(x1, x1, v_sq1);
            n += 8;
        } else {
            for &raw in &v[i..i + 8] {
                let xf = f64::from(raw);
                if xf.is_finite() {
                    sum_tail += xf * xf;
                    n += 1;
                }
            }
        }
        i += 8;
    }
    let mut l0 = [0.0f64; 4];
    let mut l1 = [0.0f64; 4];
    _mm256_storeu_pd(l0.as_mut_ptr(), v_sq0);
    _mm256_storeu_pd(l1.as_mut_ptr(), v_sq1);
    let mut sum =
        ((l0[0] + l0[1]) + (l0[2] + l0[3])) + ((l1[0] + l1[1]) + (l1[2] + l1[3])) + sum_tail;
    for &raw in &v[i..] {
        let xf = f64::from(raw);
        if xf.is_finite() {
            sum += xf * xf;
            n += 1;
        }
    }
    (sum, n)
}

/// Accumulate `(sum_sq, finite_count)` over an `f64` slice.
fn sum_sq_f64(v: &[f64]) -> (f64, u64) {
    #[cfg(target_arch = "x86_64")]
    {
        if v.len() >= 8
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2 and FMA were just detected.
            return unsafe { sum_sq_f64_avx2_fma(v) };
        }
    }
    let mut sum = 0.0f64;
    let mut n = 0u64;
    for &x in v {
        if x.is_finite() {
            sum += x * x;
            n += 1;
        }
    }
    (sum, n)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn sum_sq_f64_avx2_fma(v: &[f64]) -> (f64, u64) {
    use std::arch::x86_64::{
        _mm256_and_pd, _mm256_castsi256_pd, _mm256_cmp_pd, _mm256_fmadd_pd, _mm256_loadu_pd,
        _mm256_movemask_pd, _mm256_set1_epi64x, _mm256_set1_pd, _mm256_setzero_pd,
        _mm256_storeu_pd, _CMP_LT_OQ,
    };

    let len = v.len();
    let ptr = v.as_ptr();
    let abs_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7fff_ffff_ffff_ffff_u64 as i64));
    let v_inf = _mm256_set1_pd(f64::INFINITY);
    let mut v_sq0 = _mm256_setzero_pd();
    let mut v_sq1 = _mm256_setzero_pd();
    let mut sum_tail = 0.0f64;
    let mut n = 0u64;
    let mut i = 0usize;
    while i + 8 <= len {
        // SAFETY: `i + 8 <= len`.
        let x0 = _mm256_loadu_pd(ptr.add(i));
        let x1 = _mm256_loadu_pd(ptr.add(i + 4));
        let fin0 = _mm256_cmp_pd(_mm256_and_pd(x0, abs_mask), v_inf, _CMP_LT_OQ);
        let fin1 = _mm256_cmp_pd(_mm256_and_pd(x1, abs_mask), v_inf, _CMP_LT_OQ);
        if (_mm256_movemask_pd(fin0) & _mm256_movemask_pd(fin1)) == 0b1111 {
            v_sq0 = _mm256_fmadd_pd(x0, x0, v_sq0);
            v_sq1 = _mm256_fmadd_pd(x1, x1, v_sq1);
            n += 8;
        } else {
            for &xf in &v[i..i + 8] {
                if xf.is_finite() {
                    sum_tail += xf * xf;
                    n += 1;
                }
            }
        }
        i += 8;
    }
    let mut l0 = [0.0f64; 4];
    let mut l1 = [0.0f64; 4];
    _mm256_storeu_pd(l0.as_mut_ptr(), v_sq0);
    _mm256_storeu_pd(l1.as_mut_ptr(), v_sq1);
    let mut sum =
        ((l0[0] + l0[1]) + (l0[2] + l0[3])) + ((l1[0] + l1[1]) + (l1[2] + l1[3])) + sum_tail;
    for &xf in &v[i..] {
        if xf.is_finite() {
            sum += xf * xf;
            n += 1;
        }
    }
    (sum, n)
}

fn rms_of_samples(samples: &Samples) -> f64 {
    let (sum, n) = match samples {
        Samples::F32(v) => sum_sq_f32(v),
        Samples::F64(v) => sum_sq_f64(v),
        Samples::I8(v) => (
            v.iter().map(|&x| i64::from(x) * i64::from(x)).sum::<i64>() as f64,
            v.len() as u64,
        ),
        Samples::U8(v) => (
            v.iter().map(|&x| u64::from(x) * u64::from(x)).sum::<u64>() as f64,
            v.len() as u64,
        ),
        Samples::I16(v) => (
            v.iter()
                .map(|&x| i128::from(x) * i128::from(x))
                .sum::<i128>() as f64,
            v.len() as u64,
        ),
        Samples::U16(v) => (
            v.iter()
                .map(|&x| u128::from(x) * u128::from(x))
                .sum::<u128>() as f64,
            v.len() as u64,
        ),
        Samples::I32(v) => (
            v.iter()
                .map(|&x| {
                    let xf = f64::from(x);
                    xf * xf
                })
                .sum::<f64>(),
            v.len() as u64,
        ),
        Samples::U32(v) => (
            v.iter()
                .map(|&x| {
                    let xf = f64::from(x);
                    xf * xf
                })
                .sum::<f64>(),
            v.len() as u64,
        ),
        Samples::I64(v) => (
            v.iter()
                .map(|&x| {
                    let xf = x as f64;
                    xf * xf
                })
                .sum::<f64>(),
            v.len() as u64,
        ),
        Samples::U64(v) => (
            v.iter()
                .map(|&x| {
                    let xf = x as f64;
                    xf * xf
                })
                .sum::<f64>(),
            v.len() as u64,
        ),
    };
    if n == 0 {
        f64::NAN
    } else {
        (sum / n as f64).sqrt()
    }
}

/// Group size for the reductions: about one MiB of samples per group.
///
/// It depends only on the trace size, so the merge order and therefore the
/// floating-point result is the same on every machine and thread count.
fn group_of<R: ReadAt>(file: &File<R>) -> usize {
    let bytes = (file.layout().n_samples as usize * file.format().width()).max(1);
    ((1 << 20) / bytes).max(1)
}

fn decode_trace_into<R: ReadAt>(
    file: &File<R>,
    trace: u64,
    scratch: &mut Vec<u8>,
    out: &mut Samples,
) -> Result<()> {
    let ns = file.layout().n_samples as usize;
    if ns == 0 {
        return Ok(());
    }
    let (raw, order) = borrow_window(file, trace, 0, ns, scratch)?;
    sample::decode_trace(raw, file.format(), order, file.gain(), 0, ns, out);
    Ok(())
}

/// Streaming statistics over `traces` on every core.
///
/// Live memory is one trace per worker. The result does not depend on the
/// number of threads.
pub fn stats<R: ReadAt>(file: &File<R>, traces: &[u64]) -> Result<Stats> {
    let _ra = file.readahead_for(traces.len());
    check_traces(file, traces)?;
    let ns = file.layout().n_samples as usize;
    let group = group_of(file);
    let format = file.format();
    let run_group = |chunk: &[u64]| -> Result<Stats> {
        let mut scratch = Vec::new();
        let mut dec = sample::empty_samples(format, ns);
        let mut acc = Stats::empty();
        for &t in chunk {
            decode_trace_into(file, t, &mut scratch, &mut dec)?;
            acc.merge(&Stats::of_trace(&dec));
        }
        Ok(acc)
    };
    let mut total = Stats::empty();
    if traces.len() <= group {
        total = run_group(traces)?;
    } else {
        let parts: Vec<Stats> = traces
            .par_chunks(group)
            .map(run_group)
            .collect::<Result<_>>()?;
        for p in &parts {
            total.merge(p);
        }
    }
    if total.count == 0 {
        total.min = f64::NAN;
        total.max = f64::NAN;
        total.mean = f64::NAN;
    }
    Ok(total)
}

/// Compute one trace's RMS using an L1-resident stack tile for 32-bit float
/// formats (zero decode heap allocation) or worker scratch for other formats.
fn trace_rms<R: ReadAt>(
    file: &File<R>,
    trace: u64,
    ns: usize,
    scratch: &mut Vec<u8>,
    dec: &mut Option<Samples>,
) -> Result<f64> {
    if ns == 0 {
        return Ok(f64::NAN);
    }
    let format = file.format();
    let (raw, order) = borrow_window(file, trace, 0, ns, scratch)?;
    match format {
        SampleFormat::IbmFloat32 | SampleFormat::IeeeFloat32 => {
            let mut tile = [0.0f32; 1024];
            let mut sum = 0.0f64;
            let mut n = 0u64;
            for chunk in raw.chunks(1024 * 4) {
                let k = chunk.len() / 4;
                sample::decode_into(chunk, format, order, None, SamplesMut::F32(&mut tile[..k]));
                let (s, c) = sum_sq_f32(&tile[..k]);
                sum += s;
                n += c;
            }
            Ok(if n == 0 {
                f64::NAN
            } else {
                (sum / n as f64).sqrt()
            })
        }
        SampleFormat::IeeeFloat64 => {
            let mut tile = [0.0f64; 512];
            let mut sum = 0.0f64;
            let mut n = 0u64;
            for chunk in raw.chunks(512 * 8) {
                let k = chunk.len() / 8;
                sample::decode_into(chunk, format, order, None, SamplesMut::F64(&mut tile[..k]));
                let (s, c) = sum_sq_f64(&tile[..k]);
                sum += s;
                n += c;
            }
            Ok(if n == 0 {
                f64::NAN
            } else {
                (sum / n as f64).sqrt()
            })
        }
        _ => {
            let buf = dec.get_or_insert_with(|| sample::empty_samples(format, ns));
            sample::decode_trace(raw, format, order, file.gain(), 0, ns, buf);
            Ok(rms_of_samples(buf))
        }
    }
}

/// Root mean square of each trace along the vertical axis, over its finite
/// samples. NaN for a trace with none.
pub fn rms<R: ReadAt>(file: &File<R>, traces: &[u64]) -> Result<Vec<f64>> {
    let _ra = file.readahead_for(traces.len());
    check_traces(file, traces)?;
    let ns = file.layout().n_samples as usize;
    let trace_bytes = (ns * file.format().width()).max(1);
    let min_len = (65_536 / trace_bytes).max(1);
    if traces.len() <= min_len {
        let mut scratch = Vec::new();
        let mut dec = None;
        return traces
            .iter()
            .map(|&t| trace_rms(file, t, ns, &mut scratch, &mut dec))
            .collect();
    }
    traces
        .par_iter()
        .with_min_len(min_len)
        .map_init(
            || (Vec::new(), None),
            |(scratch, dec), &t| trace_rms(file, t, ns, scratch, dec),
        )
        .collect()
}

fn check_bounds(lo: f64, hi: f64) -> Result<()> {
    if lo.is_nan() || hi.is_nan() || lo > hi {
        return Err(invalid(format!("clip bounds {lo}..{hi} are not ordered")));
    }
    Ok(())
}

fn ibm_to_f64(word: u32) -> f64 {
    let neg = word & 0x8000_0000 != 0;
    let exp = ((word >> 24) & 0x7f) as i32;
    let frac = word & 0x00ff_ffff;
    if frac == 0 {
        return if neg { -0.0 } else { 0.0 };
    }
    let sign = if neg { -1.0 } else { 1.0 };
    sign * f64::from(frac) * 2.0_f64.powi(4 * (exp - 64) - 24)
}

fn decode_clip_bound(bytes: &[u8], format: SampleFormat, endian: Endian) -> f64 {
    if format == SampleFormat::IbmFloat32 {
        return ibm_to_f64(endian::u32_at(bytes, 0, endian));
    }
    let mut one = sample::empty_samples(format, 1);
    sample::decode_trace(bytes, format, endian, None, 0, 1, &mut one);
    let mut val = 0.0;
    one.for_each_f64(|_, x| val = x);
    val
}

fn clamp_int_bounds<T>(lo: f64, hi: f64, min_i: i128, max_i: i128, name: &str) -> Result<(T, T)>
where
    T: TryFrom<i128>,
{
    let lo_c = lo.ceil();
    let hi_f = hi.floor();
    let hi_excl = (max_i + 1) as f64;
    if lo_c > hi_f || lo_c >= hi_excl || hi_f < min_i as f64 {
        return Err(invalid(format!("no {name} lies in {lo}..{hi}")));
    }
    let l = if lo_c <= min_i as f64 {
        min_i
    } else {
        (lo_c as i128).clamp(min_i, max_i)
    };
    let h = if hi_f >= hi_excl {
        max_i
    } else {
        (hi_f as i128).clamp(min_i, max_i)
    };
    let lo_t = match T::try_from(l) {
        Ok(v) => v,
        Err(_) => unreachable!("lower bound fits type"),
    };
    let hi_t = match T::try_from(h) {
        Ok(v) => v,
        Err(_) => unreachable!("upper bound fits type"),
    };
    Ok((lo_t, hi_t))
}

const CLIP_SEQ_THRESHOLD: usize = 32_768;
const CLIP_CHUNK: usize = 16_384;

fn clip_slice_par<T: Send + Sync>(v: &mut [T], f: impl Fn(&mut [T]) -> u64 + Send + Sync) -> u64 {
    if v.len() < CLIP_SEQ_THRESHOLD {
        f(v)
    } else {
        v.par_chunks_mut(CLIP_CHUNK).map(f).sum()
    }
}

fn clip_f32_chunk(v: &mut [f32], lo: f32, hi: f32) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        if v.len() >= 8 && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 was just detected.
            return unsafe { clip_f32_avx2(v, lo, hi) };
        }
    }
    let mut changed = 0u64;
    for x in v {
        if *x < lo {
            *x = lo;
            changed += 1;
        } else if *x > hi {
            *x = hi;
            changed += 1;
        }
    }
    changed
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn clip_f32_avx2(v: &mut [f32], lo: f32, hi: f32) -> u64 {
    use std::arch::x86_64::{
        _mm256_blendv_ps, _mm256_cmp_ps, _mm256_loadu_ps, _mm256_movemask_ps, _mm256_or_ps,
        _mm256_set1_ps, _mm256_storeu_ps, _CMP_GT_OQ, _CMP_LT_OQ,
    };

    let vlo = _mm256_set1_ps(lo);
    let vhi = _mm256_set1_ps(hi);
    let mut changed = 0u64;
    let ptr = v.as_mut_ptr();
    let len = v.len();
    let mut i = 0usize;
    while i + 8 <= len {
        // SAFETY: `i + 8 <= len`.
        let p = ptr.add(i);
        let x = _mm256_loadu_ps(p);
        let lt = _mm256_cmp_ps(x, vlo, _CMP_LT_OQ);
        let gt = _mm256_cmp_ps(x, vhi, _CMP_GT_OQ);
        let mask = _mm256_movemask_ps(_mm256_or_ps(lt, gt)) as u32;
        if mask != 0 {
            let r = _mm256_blendv_ps(_mm256_blendv_ps(x, vlo, lt), vhi, gt);
            _mm256_storeu_ps(p, r);
            changed += u64::from(mask.count_ones());
        }
        i += 8;
    }
    for x in &mut v[i..] {
        if *x < lo {
            *x = lo;
            changed += 1;
        } else if *x > hi {
            *x = hi;
            changed += 1;
        }
    }
    changed
}

fn clip_f64_chunk(v: &mut [f64], lo: f64, hi: f64) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        if v.len() >= 4 && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 was just detected.
            return unsafe { clip_f64_avx2(v, lo, hi) };
        }
    }
    let mut changed = 0u64;
    for x in v {
        if *x < lo {
            *x = lo;
            changed += 1;
        } else if *x > hi {
            *x = hi;
            changed += 1;
        }
    }
    changed
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn clip_f64_avx2(v: &mut [f64], lo: f64, hi: f64) -> u64 {
    use std::arch::x86_64::{
        _mm256_blendv_pd, _mm256_cmp_pd, _mm256_loadu_pd, _mm256_movemask_pd, _mm256_or_pd,
        _mm256_set1_pd, _mm256_storeu_pd, _CMP_GT_OQ, _CMP_LT_OQ,
    };

    let vlo = _mm256_set1_pd(lo);
    let vhi = _mm256_set1_pd(hi);
    let mut changed = 0u64;
    let ptr = v.as_mut_ptr();
    let len = v.len();
    let mut i = 0usize;
    while i + 4 <= len {
        // SAFETY: `i + 4 <= len`.
        let p = ptr.add(i);
        let x = _mm256_loadu_pd(p);
        let lt = _mm256_cmp_pd(x, vlo, _CMP_LT_OQ);
        let gt = _mm256_cmp_pd(x, vhi, _CMP_GT_OQ);
        let mask = _mm256_movemask_pd(_mm256_or_pd(lt, gt)) as u32;
        if mask != 0 {
            let r = _mm256_blendv_pd(_mm256_blendv_pd(x, vlo, lt), vhi, gt);
            _mm256_storeu_pd(p, r);
            changed += u64::from(mask.count_ones());
        }
        i += 4;
    }
    for x in &mut v[i..] {
        if *x < lo {
            *x = lo;
            changed += 1;
        } else if *x > hi {
            *x = hi;
            changed += 1;
        }
    }
    changed
}

fn clip_int_scalar<T: Ord + Copy>(v: &mut [T], lo: T, hi: T) -> u64 {
    let mut changed = 0u64;
    for x in v {
        let c = (*x).clamp(lo, hi);
        if c != *x {
            *x = c;
            changed += 1;
        }
    }
    changed
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn clip_i8_avx2(v: &mut [i8], lo: i8, hi: i8) -> u64 {
    use std::arch::x86_64::{
        __m256i, _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_max_epi8, _mm256_min_epi8,
        _mm256_movemask_epi8, _mm256_set1_epi8, _mm256_storeu_si256,
    };

    let vlo = _mm256_set1_epi8(lo);
    let vhi = _mm256_set1_epi8(hi);
    let mut changed = 0u64;
    let ptr = v.as_mut_ptr();
    let len = v.len();
    let mut i = 0usize;
    while i + 32 <= len {
        // SAFETY: `i + 32 <= len`.
        let p = ptr.add(i).cast::<__m256i>();
        let x = _mm256_loadu_si256(p);
        let c = _mm256_min_epi8(_mm256_max_epi8(x, vlo), vhi);
        let eq = _mm256_movemask_epi8(_mm256_cmpeq_epi8(x, c)) as u32;
        if eq != u32::MAX {
            _mm256_storeu_si256(p, c);
            changed += u64::from((!eq).count_ones());
        }
        i += 32;
    }
    changed + clip_int_scalar(&mut v[i..], lo, hi)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn clip_u8_avx2(v: &mut [u8], lo: u8, hi: u8) -> u64 {
    use std::arch::x86_64::{
        __m256i, _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_max_epu8, _mm256_min_epu8,
        _mm256_movemask_epi8, _mm256_set1_epi8, _mm256_storeu_si256,
    };

    let vlo = _mm256_set1_epi8(lo as i8);
    let vhi = _mm256_set1_epi8(hi as i8);
    let mut changed = 0u64;
    let ptr = v.as_mut_ptr();
    let len = v.len();
    let mut i = 0usize;
    while i + 32 <= len {
        // SAFETY: `i + 32 <= len`.
        let p = ptr.add(i).cast::<__m256i>();
        let x = _mm256_loadu_si256(p);
        let c = _mm256_min_epu8(_mm256_max_epu8(x, vlo), vhi);
        let eq = _mm256_movemask_epi8(_mm256_cmpeq_epi8(x, c)) as u32;
        if eq != u32::MAX {
            _mm256_storeu_si256(p, c);
            changed += u64::from((!eq).count_ones());
        }
        i += 32;
    }
    changed + clip_int_scalar(&mut v[i..], lo, hi)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn clip_i16_avx2(v: &mut [i16], lo: i16, hi: i16) -> u64 {
    use std::arch::x86_64::{
        __m256i, _mm256_cmpeq_epi16, _mm256_loadu_si256, _mm256_max_epi16, _mm256_min_epi16,
        _mm256_movemask_epi8, _mm256_set1_epi16, _mm256_storeu_si256,
    };

    let vlo = _mm256_set1_epi16(lo);
    let vhi = _mm256_set1_epi16(hi);
    let mut changed = 0u64;
    let ptr = v.as_mut_ptr();
    let len = v.len();
    let mut i = 0usize;
    while i + 16 <= len {
        // SAFETY: `i + 16 <= len`.
        let p = ptr.add(i).cast::<__m256i>();
        let x = _mm256_loadu_si256(p);
        let c = _mm256_min_epi16(_mm256_max_epi16(x, vlo), vhi);
        let eq = _mm256_movemask_epi8(_mm256_cmpeq_epi16(x, c)) as u32;
        if eq != u32::MAX {
            _mm256_storeu_si256(p, c);
            changed += u64::from((!eq).count_ones() >> 1);
        }
        i += 16;
    }
    changed + clip_int_scalar(&mut v[i..], lo, hi)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn clip_u16_avx2(v: &mut [u16], lo: u16, hi: u16) -> u64 {
    use std::arch::x86_64::{
        __m256i, _mm256_cmpeq_epi16, _mm256_loadu_si256, _mm256_max_epu16, _mm256_min_epu16,
        _mm256_movemask_epi8, _mm256_set1_epi16, _mm256_storeu_si256,
    };

    let vlo = _mm256_set1_epi16(lo as i16);
    let vhi = _mm256_set1_epi16(hi as i16);
    let mut changed = 0u64;
    let ptr = v.as_mut_ptr();
    let len = v.len();
    let mut i = 0usize;
    while i + 16 <= len {
        // SAFETY: `i + 16 <= len`.
        let p = ptr.add(i).cast::<__m256i>();
        let x = _mm256_loadu_si256(p);
        let c = _mm256_min_epu16(_mm256_max_epu16(x, vlo), vhi);
        let eq = _mm256_movemask_epi8(_mm256_cmpeq_epi16(x, c)) as u32;
        if eq != u32::MAX {
            _mm256_storeu_si256(p, c);
            changed += u64::from((!eq).count_ones() >> 1);
        }
        i += 16;
    }
    changed + clip_int_scalar(&mut v[i..], lo, hi)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn clip_i32_avx2(v: &mut [i32], lo: i32, hi: i32) -> u64 {
    use std::arch::x86_64::{
        __m256i, _mm256_castsi256_ps, _mm256_cmpeq_epi32, _mm256_loadu_si256, _mm256_max_epi32,
        _mm256_min_epi32, _mm256_movemask_ps, _mm256_set1_epi32, _mm256_storeu_si256,
    };

    let vlo = _mm256_set1_epi32(lo);
    let vhi = _mm256_set1_epi32(hi);
    let mut changed = 0u64;
    let ptr = v.as_mut_ptr();
    let len = v.len();
    let mut i = 0usize;
    while i + 8 <= len {
        // SAFETY: `i + 8 <= len`.
        let p = ptr.add(i).cast::<__m256i>();
        let x = _mm256_loadu_si256(p);
        let c = _mm256_min_epi32(_mm256_max_epi32(x, vlo), vhi);
        let eq = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(x, c))) as u32;
        if eq != 0xff {
            _mm256_storeu_si256(p, c);
            changed += u64::from(((!eq) & 0xff).count_ones());
        }
        i += 8;
    }
    changed + clip_int_scalar(&mut v[i..], lo, hi)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn clip_u32_avx2(v: &mut [u32], lo: u32, hi: u32) -> u64 {
    use std::arch::x86_64::{
        __m256i, _mm256_castsi256_ps, _mm256_cmpeq_epi32, _mm256_loadu_si256, _mm256_max_epu32,
        _mm256_min_epu32, _mm256_movemask_ps, _mm256_set1_epi32, _mm256_storeu_si256,
    };

    let vlo = _mm256_set1_epi32(lo as i32);
    let vhi = _mm256_set1_epi32(hi as i32);
    let mut changed = 0u64;
    let ptr = v.as_mut_ptr();
    let len = v.len();
    let mut i = 0usize;
    while i + 8 <= len {
        // SAFETY: `i + 8 <= len`.
        let p = ptr.add(i).cast::<__m256i>();
        let x = _mm256_loadu_si256(p);
        let c = _mm256_min_epu32(_mm256_max_epu32(x, vlo), vhi);
        let eq = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(x, c))) as u32;
        if eq != 0xff {
            _mm256_storeu_si256(p, c);
            changed += u64::from(((!eq) & 0xff).count_ones());
        }
        i += 8;
    }
    changed + clip_int_scalar(&mut v[i..], lo, hi)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn clip_i64_avx2(v: &mut [i64], lo: i64, hi: i64) -> u64 {
    use std::arch::x86_64::{
        __m256i, _mm256_blendv_epi8, _mm256_castsi256_pd, _mm256_cmpgt_epi64, _mm256_loadu_si256,
        _mm256_movemask_pd, _mm256_or_si256, _mm256_set1_epi64x, _mm256_storeu_si256,
    };

    let vlo = _mm256_set1_epi64x(lo);
    let vhi = _mm256_set1_epi64x(hi);
    let mut changed = 0u64;
    let ptr = v.as_mut_ptr();
    let len = v.len();
    let mut i = 0usize;
    while i + 4 <= len {
        // SAFETY: `i + 4 <= len`.
        let p = ptr.add(i).cast::<__m256i>();
        let x = _mm256_loadu_si256(p);
        let lt = _mm256_cmpgt_epi64(vlo, x);
        let gt = _mm256_cmpgt_epi64(x, vhi);
        let mask = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_or_si256(lt, gt))) as u32;
        if mask != 0 {
            let r = _mm256_blendv_epi8(_mm256_blendv_epi8(x, vlo, lt), vhi, gt);
            _mm256_storeu_si256(p, r);
            changed += u64::from(mask.count_ones());
        }
        i += 4;
    }
    changed + clip_int_scalar(&mut v[i..], lo, hi)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn clip_u64_avx2(v: &mut [u64], lo: u64, hi: u64) -> u64 {
    use std::arch::x86_64::{
        __m256i, _mm256_blendv_epi8, _mm256_castsi256_pd, _mm256_cmpgt_epi64, _mm256_loadu_si256,
        _mm256_movemask_pd, _mm256_or_si256, _mm256_set1_epi64x, _mm256_storeu_si256,
        _mm256_xor_si256,
    };

    let sign = _mm256_set1_epi64x(i64::MIN);
    let vlo = _mm256_set1_epi64x(lo as i64);
    let vhi = _mm256_set1_epi64x(hi as i64);
    let vlo_s = _mm256_xor_si256(vlo, sign);
    let vhi_s = _mm256_xor_si256(vhi, sign);
    let mut changed = 0u64;
    let ptr = v.as_mut_ptr();
    let len = v.len();
    let mut i = 0usize;
    while i + 4 <= len {
        // SAFETY: `i + 4 <= len`.
        let p = ptr.add(i).cast::<__m256i>();
        let x = _mm256_loadu_si256(p);
        let x_s = _mm256_xor_si256(x, sign);
        let lt = _mm256_cmpgt_epi64(vlo_s, x_s);
        let gt = _mm256_cmpgt_epi64(x_s, vhi_s);
        let mask = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_or_si256(lt, gt))) as u32;
        if mask != 0 {
            let r = _mm256_blendv_epi8(_mm256_blendv_epi8(x, vlo, lt), vhi, gt);
            _mm256_storeu_si256(p, r);
            changed += u64::from(mask.count_ones());
        }
        i += 4;
    }
    changed + clip_int_scalar(&mut v[i..], lo, hi)
}

/// Limit decoded samples to `[lo, hi]` in place. NaN stays NaN. Integer
/// samples use the integers inside the bounds. Returns how many changed.
pub fn clip_samples(samples: &mut Samples, lo: f64, hi: f64) -> Result<u64> {
    check_bounds(lo, hi)?;
    macro_rules! clip_int_arm {
        ($v:expr, $t:ty, $avx:ident, $min_lanes:literal) => {{
            let (l, h) = clamp_int_bounds::<$t>(
                lo,
                hi,
                i128::from(<$t>::MIN),
                i128::from(<$t>::MAX),
                stringify!($t),
            )?;
            clip_slice_par($v, |chunk| {
                #[cfg(target_arch = "x86_64")]
                {
                    if chunk.len() >= $min_lanes && std::arch::is_x86_feature_detected!("avx2") {
                        // SAFETY: AVX2 was just detected.
                        return unsafe { $avx(chunk, l, h) };
                    }
                }
                clip_int_scalar(chunk, l, h)
            })
        }};
    }
    let changed = match samples {
        Samples::I8(v) => clip_int_arm!(v, i8, clip_i8_avx2, 32),
        Samples::U8(v) => clip_int_arm!(v, u8, clip_u8_avx2, 32),
        Samples::I16(v) => clip_int_arm!(v, i16, clip_i16_avx2, 16),
        Samples::U16(v) => clip_int_arm!(v, u16, clip_u16_avx2, 16),
        Samples::I32(v) => clip_int_arm!(v, i32, clip_i32_avx2, 8),
        Samples::U32(v) => clip_int_arm!(v, u32, clip_u32_avx2, 8),
        Samples::I64(v) => clip_int_arm!(v, i64, clip_i64_avx2, 4),
        Samples::U64(v) => clip_int_arm!(v, u64, clip_u64_avx2, 4),
        Samples::F32(v) => {
            let l = f32_toward(lo, Round::Up);
            let h = f32_toward(hi, Round::Down);
            if l > h {
                return Err(invalid(format!("no f32 lies in {lo}..{hi}")));
            }
            clip_slice_par(v, |chunk| clip_f32_chunk(chunk, l, h))
        }
        Samples::F64(v) => clip_slice_par(v, |chunk| clip_f64_chunk(chunk, lo, hi)),
    };
    Ok(changed)
}

#[derive(Clone, Copy)]
enum RawClipPlan {
    IeeeF32 {
        lo: f32,
        hi: f32,
        lo_raw: [u8; 4],
        hi_raw: [u8; 4],
        endian: Endian,
    },
    IeeeF64 {
        lo: f64,
        hi: f64,
        lo_raw: [u8; 8],
        hi_raw: [u8; 8],
        endian: Endian,
    },
    IbmF32 {
        lo: f32,
        hi: f32,
        lo_raw: [u8; 4],
        hi_raw: [u8; 4],
        endian: Endian,
    },
    I8 {
        lo: i8,
        hi: i8,
    },
    U8 {
        lo: u8,
        hi: u8,
    },
    I16 {
        lo: i16,
        hi: i16,
        lo_raw: [u8; 2],
        hi_raw: [u8; 2],
        endian: Endian,
    },
    U16 {
        lo: u16,
        hi: u16,
        lo_raw: [u8; 2],
        hi_raw: [u8; 2],
        endian: Endian,
    },
    I24 {
        lo: i32,
        hi: i32,
        lo_raw: [u8; 3],
        hi_raw: [u8; 3],
        little: bool,
    },
    U24 {
        lo: u32,
        hi: u32,
        lo_raw: [u8; 3],
        hi_raw: [u8; 3],
        little: bool,
    },
    I32 {
        lo: i32,
        hi: i32,
        lo_raw: [u8; 4],
        hi_raw: [u8; 4],
        endian: Endian,
    },
    U32 {
        lo: u32,
        hi: u32,
        lo_raw: [u8; 4],
        hi_raw: [u8; 4],
        endian: Endian,
    },
    I64 {
        lo: i64,
        hi: i64,
        lo_raw: [u8; 8],
        hi_raw: [u8; 8],
        endian: Endian,
    },
    U64 {
        lo: u64,
        hi: u64,
        lo_raw: [u8; 8],
        hi_raw: [u8; 8],
        endian: Endian,
    },
}

impl RawClipPlan {
    fn build(
        format: SampleFormat,
        endian: Endian,
        lo: f64,
        hi: f64,
        lo_bytes: &[u8],
        hi_bytes: &[u8],
    ) -> Result<Self> {
        let b2 = |b: &[u8]| -> [u8; 2] { b.try_into().unwrap() };
        let b3 = |b: &[u8]| -> [u8; 3] { b.try_into().unwrap() };
        let b4 = |b: &[u8]| -> [u8; 4] { b.try_into().unwrap() };
        let b8 = |b: &[u8]| -> [u8; 8] { b.try_into().unwrap() };
        Ok(match format {
            SampleFormat::IeeeFloat32 => Self::IeeeF32 {
                lo: f32_toward(lo, Round::Up),
                hi: f32_toward(hi, Round::Down),
                lo_raw: b4(lo_bytes),
                hi_raw: b4(hi_bytes),
                endian,
            },
            SampleFormat::IeeeFloat64 => Self::IeeeF64 {
                lo,
                hi,
                lo_raw: b8(lo_bytes),
                hi_raw: b8(hi_bytes),
                endian,
            },
            SampleFormat::IbmFloat32 => Self::IbmF32 {
                lo: f32_toward(lo, Round::Up),
                hi: f32_toward(hi, Round::Down),
                lo_raw: b4(lo_bytes),
                hi_raw: b4(hi_bytes),
                endian,
            },
            SampleFormat::Int8 => {
                let (l, h) =
                    clamp_int_bounds::<i8>(lo, hi, i8::MIN.into(), i8::MAX.into(), "int8")?;
                Self::I8 { lo: l, hi: h }
            }
            SampleFormat::Uint8 => {
                let (l, h) = clamp_int_bounds::<u8>(lo, hi, 0, u8::MAX.into(), "uint8")?;
                Self::U8 { lo: l, hi: h }
            }
            SampleFormat::Int16 => {
                let (l, h) =
                    clamp_int_bounds::<i16>(lo, hi, i16::MIN.into(), i16::MAX.into(), "int16")?;
                Self::I16 {
                    lo: l,
                    hi: h,
                    lo_raw: b2(lo_bytes),
                    hi_raw: b2(hi_bytes),
                    endian,
                }
            }
            SampleFormat::Uint16 => {
                let (l, h) = clamp_int_bounds::<u16>(lo, hi, 0, u16::MAX.into(), "uint16")?;
                Self::U16 {
                    lo: l,
                    hi: h,
                    lo_raw: b2(lo_bytes),
                    hi_raw: b2(hi_bytes),
                    endian,
                }
            }
            SampleFormat::Int24 => {
                let (l, h) = clamp_int_bounds::<i32>(lo, hi, -(1 << 23), (1 << 23) - 1, "int24")?;
                Self::I24 {
                    lo: l,
                    hi: h,
                    lo_raw: b3(lo_bytes),
                    hi_raw: b3(hi_bytes),
                    little: endian == Endian::Little,
                }
            }
            SampleFormat::Uint24 => {
                let (l, h) = clamp_int_bounds::<u32>(lo, hi, 0, (1 << 24) - 1, "uint24")?;
                Self::U24 {
                    lo: l,
                    hi: h,
                    lo_raw: b3(lo_bytes),
                    hi_raw: b3(hi_bytes),
                    little: endian == Endian::Little,
                }
            }
            SampleFormat::Int32 => {
                let (l, h) =
                    clamp_int_bounds::<i32>(lo, hi, i32::MIN.into(), i32::MAX.into(), "int32")?;
                Self::I32 {
                    lo: l,
                    hi: h,
                    lo_raw: b4(lo_bytes),
                    hi_raw: b4(hi_bytes),
                    endian,
                }
            }
            SampleFormat::Uint32 => {
                let (l, h) = clamp_int_bounds::<u32>(lo, hi, 0, u32::MAX.into(), "uint32")?;
                Self::U32 {
                    lo: l,
                    hi: h,
                    lo_raw: b4(lo_bytes),
                    hi_raw: b4(hi_bytes),
                    endian,
                }
            }
            SampleFormat::Int64 => {
                let (l, h) =
                    clamp_int_bounds::<i64>(lo, hi, i64::MIN.into(), i64::MAX.into(), "int64")?;
                Self::I64 {
                    lo: l,
                    hi: h,
                    lo_raw: b8(lo_bytes),
                    hi_raw: b8(hi_bytes),
                    endian,
                }
            }
            SampleFormat::Uint64 => {
                let (l, h) = clamp_int_bounds::<u64>(lo, hi, 0, u64::MAX.into(), "uint64")?;
                Self::U64 {
                    lo: l,
                    hi: h,
                    lo_raw: b8(lo_bytes),
                    hi_raw: b8(hi_bytes),
                    endian,
                }
            }
            SampleFormat::FixedGain => unreachable!("refused by encode_value"),
        })
    }

    fn clip_copy(&self, src: &[u8], dst: &mut [u8]) -> u64 {
        debug_assert_eq!(src.len(), dst.len());
        if src.is_empty() {
            return 0;
        }
        match *self {
            Self::IeeeF32 {
                lo,
                hi,
                lo_raw,
                hi_raw,
                endian,
            } => clip_raw_f32_copy(src, dst, lo, hi, lo_raw, hi_raw, endian),
            Self::IeeeF64 {
                lo,
                hi,
                lo_raw,
                hi_raw,
                endian,
            } => clip_raw_f64_copy(src, dst, lo, hi, lo_raw, hi_raw, endian),
            Self::IbmF32 {
                lo,
                hi,
                lo_raw,
                hi_raw,
                endian,
            } => clip_raw_ibm_copy(src, dst, lo, hi, lo_raw, hi_raw, endian),
            _ => {
                dst.copy_from_slice(src);
                self.clip_in_place(dst)
            }
        }
    }

    fn clip_in_place(&self, buf: &mut [u8]) -> u64 {
        if buf.is_empty() {
            return 0;
        }
        match *self {
            Self::IeeeF32 {
                lo,
                hi,
                lo_raw,
                hi_raw,
                endian,
            } => clip_raw_f32_in_place(buf, lo, hi, lo_raw, hi_raw, endian),
            Self::IeeeF64 {
                lo,
                hi,
                lo_raw,
                hi_raw,
                endian,
            } => clip_raw_f64_in_place(buf, lo, hi, lo_raw, hi_raw, endian),
            Self::IbmF32 {
                lo,
                hi,
                lo_raw,
                hi_raw,
                endian,
            } => clip_raw_ibm_in_place(buf, lo, hi, lo_raw, hi_raw, endian),
            Self::I8 { lo, hi } => {
                // SAFETY: `i8` and `u8` have identical layout (size 1, align 1).
                let s = unsafe {
                    std::slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<i8>(), buf.len())
                };
                #[cfg(target_arch = "x86_64")]
                {
                    if s.len() >= 32 && std::arch::is_x86_feature_detected!("avx2") {
                        // SAFETY: AVX2 was just detected.
                        return unsafe { clip_i8_avx2(s, lo, hi) };
                    }
                }
                clip_int_scalar(s, lo, hi)
            }
            Self::U8 { lo, hi } => {
                #[cfg(target_arch = "x86_64")]
                {
                    if buf.len() >= 32 && std::arch::is_x86_feature_detected!("avx2") {
                        // SAFETY: AVX2 was just detected.
                        return unsafe { clip_u8_avx2(buf, lo, hi) };
                    }
                }
                clip_int_scalar(buf, lo, hi)
            }
            Self::I16 {
                lo,
                hi,
                lo_raw,
                hi_raw,
                endian,
            } => clip_raw_i16_in_place(buf, lo, hi, lo_raw, hi_raw, endian),
            Self::U16 {
                lo,
                hi,
                lo_raw,
                hi_raw,
                endian,
            } => {
                let mut changed = 0u64;
                for w in buf.chunks_exact_mut(2) {
                    let x = endian::u16_at(w, 0, endian);
                    if x < lo {
                        w.copy_from_slice(&lo_raw);
                        changed += 1;
                    } else if x > hi {
                        w.copy_from_slice(&hi_raw);
                        changed += 1;
                    }
                }
                changed
            }
            Self::I24 {
                lo,
                hi,
                lo_raw,
                hi_raw,
                little,
            } => {
                let mut changed = 0u64;
                for w in buf.chunks_exact_mut(3) {
                    let u = if little {
                        (u32::from(w[2]) << 16) | (u32::from(w[1]) << 8) | u32::from(w[0])
                    } else {
                        (u32::from(w[0]) << 16) | (u32::from(w[1]) << 8) | u32::from(w[2])
                    };
                    let x = ((u << 8) as i32) >> 8;
                    if x < lo {
                        w.copy_from_slice(&lo_raw);
                        changed += 1;
                    } else if x > hi {
                        w.copy_from_slice(&hi_raw);
                        changed += 1;
                    }
                }
                changed
            }
            Self::U24 {
                lo,
                hi,
                lo_raw,
                hi_raw,
                little,
            } => {
                let mut changed = 0u64;
                for w in buf.chunks_exact_mut(3) {
                    let x = if little {
                        (u32::from(w[2]) << 16) | (u32::from(w[1]) << 8) | u32::from(w[0])
                    } else {
                        (u32::from(w[0]) << 16) | (u32::from(w[1]) << 8) | u32::from(w[2])
                    };
                    if x < lo {
                        w.copy_from_slice(&lo_raw);
                        changed += 1;
                    } else if x > hi {
                        w.copy_from_slice(&hi_raw);
                        changed += 1;
                    }
                }
                changed
            }
            Self::I32 {
                lo,
                hi,
                lo_raw,
                hi_raw,
                endian,
            } => clip_raw_i32_in_place(buf, lo, hi, lo_raw, hi_raw, endian),
            Self::U32 {
                lo,
                hi,
                lo_raw,
                hi_raw,
                endian,
            } => {
                let mut changed = 0u64;
                for w in buf.chunks_exact_mut(4) {
                    let x = endian::u32_at(w, 0, endian);
                    if x < lo {
                        w.copy_from_slice(&lo_raw);
                        changed += 1;
                    } else if x > hi {
                        w.copy_from_slice(&hi_raw);
                        changed += 1;
                    }
                }
                changed
            }
            Self::I64 {
                lo,
                hi,
                lo_raw,
                hi_raw,
                endian,
            } => {
                let mut changed = 0u64;
                for w in buf.chunks_exact_mut(8) {
                    let x = endian::i64_at(w, 0, endian);
                    if x < lo {
                        w.copy_from_slice(&lo_raw);
                        changed += 1;
                    } else if x > hi {
                        w.copy_from_slice(&hi_raw);
                        changed += 1;
                    }
                }
                changed
            }
            Self::U64 {
                lo,
                hi,
                lo_raw,
                hi_raw,
                endian,
            } => {
                let mut changed = 0u64;
                for w in buf.chunks_exact_mut(8) {
                    let x = endian::u64_at(w, 0, endian);
                    if x < lo {
                        w.copy_from_slice(&lo_raw);
                        changed += 1;
                    } else if x > hi {
                        w.copy_from_slice(&hi_raw);
                        changed += 1;
                    }
                }
                changed
            }
        }
    }
}

fn clip_raw_i16_in_place(
    buf: &mut [u8],
    lo: i16,
    hi: i16,
    lo_raw: [u8; 2],
    hi_raw: [u8; 2],
    endian: Endian,
) -> u64 {
    let mut done = 0usize;
    let mut changed = 0u64;
    #[cfg(target_arch = "x86_64")]
    {
        if buf.len() >= 32 && std::arch::is_x86_feature_detected!("avx2") {
            let simd = buf.len() & !31;
            // SAFETY: AVX2 was just detected, `simd <= buf.len()`, `simd % 32 == 0`.
            changed += unsafe {
                clip_raw_i16_in_place_avx2(&mut buf[..simd], lo, hi, lo_raw, hi_raw, endian)
            };
            done = simd;
        }
    }
    for w in buf[done..].chunks_exact_mut(2) {
        let x = endian::i16_at(w, 0, endian);
        if x < lo {
            w.copy_from_slice(&lo_raw);
            changed += 1;
        } else if x > hi {
            w.copy_from_slice(&hi_raw);
            changed += 1;
        }
    }
    changed
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn clip_raw_i16_in_place_avx2(
    buf: &mut [u8],
    lo: i16,
    hi: i16,
    lo_raw: [u8; 2],
    hi_raw: [u8; 2],
    endian: Endian,
) -> u64 {
    use std::arch::x86_64::{
        __m256i, _mm256_blendv_epi8, _mm256_cmpgt_epi16, _mm256_loadu_si256, _mm256_movemask_epi8,
        _mm256_or_si256, _mm256_set1_epi16, _mm256_setr_epi8, _mm256_shuffle_epi8,
        _mm256_storeu_si256,
    };

    let vlo = _mm256_set1_epi16(lo);
    let vhi = _mm256_set1_epi16(hi);
    let vlo_raw = _mm256_set1_epi16(i16::from_ne_bytes(lo_raw));
    let vhi_raw = _mm256_set1_epi16(i16::from_ne_bytes(hi_raw));
    let shuf_be = _mm256_setr_epi8(
        1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14, 1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10,
        13, 12, 15, 14,
    );
    let swap = endian == Endian::Big;
    let len = buf.len();
    let ptr = buf.as_mut_ptr();
    let mut changed = 0u64;
    let mut i = 0usize;
    while i < len {
        // SAFETY: `i + 32 <= len == buf.len()`.
        let p = ptr.add(i).cast::<__m256i>();
        let raw = _mm256_loadu_si256(p);
        let native = if swap {
            _mm256_shuffle_epi8(raw, shuf_be)
        } else {
            raw
        };
        let lt = _mm256_cmpgt_epi16(vlo, native);
        let gt = _mm256_cmpgt_epi16(native, vhi);
        let mask = _mm256_movemask_epi8(_mm256_or_si256(lt, gt)) as u32;
        if mask != 0 {
            let out = _mm256_blendv_epi8(_mm256_blendv_epi8(raw, vlo_raw, lt), vhi_raw, gt);
            _mm256_storeu_si256(p, out);
            changed += u64::from(mask.count_ones() >> 1);
        }
        i += 32;
    }
    changed
}

fn clip_raw_i32_in_place(
    buf: &mut [u8],
    lo: i32,
    hi: i32,
    lo_raw: [u8; 4],
    hi_raw: [u8; 4],
    endian: Endian,
) -> u64 {
    let mut done = 0usize;
    let mut changed = 0u64;
    #[cfg(target_arch = "x86_64")]
    {
        if buf.len() >= 32 && std::arch::is_x86_feature_detected!("avx2") {
            let simd = buf.len() & !31;
            // SAFETY: AVX2 was just detected, `simd <= buf.len()`, `simd % 32 == 0`.
            changed += unsafe {
                clip_raw_i32_in_place_avx2(&mut buf[..simd], lo, hi, lo_raw, hi_raw, endian)
            };
            done = simd;
        }
    }
    for w in buf[done..].chunks_exact_mut(4) {
        let x = endian::i32_at(w, 0, endian);
        if x < lo {
            w.copy_from_slice(&lo_raw);
            changed += 1;
        } else if x > hi {
            w.copy_from_slice(&hi_raw);
            changed += 1;
        }
    }
    changed
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn clip_raw_i32_in_place_avx2(
    buf: &mut [u8],
    lo: i32,
    hi: i32,
    lo_raw: [u8; 4],
    hi_raw: [u8; 4],
    endian: Endian,
) -> u64 {
    use std::arch::x86_64::{
        __m256i, _mm256_blendv_epi8, _mm256_castsi256_ps, _mm256_cmpgt_epi32, _mm256_loadu_si256,
        _mm256_movemask_ps, _mm256_or_si256, _mm256_set1_epi32, _mm256_setr_epi8,
        _mm256_shuffle_epi8, _mm256_storeu_si256,
    };

    let vlo = _mm256_set1_epi32(lo);
    let vhi = _mm256_set1_epi32(hi);
    let vlo_raw = _mm256_set1_epi32(i32::from_ne_bytes(lo_raw));
    let vhi_raw = _mm256_set1_epi32(i32::from_ne_bytes(hi_raw));
    let shuf_be = _mm256_setr_epi8(
        3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12, 3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8,
        15, 14, 13, 12,
    );
    let shuf_pair = _mm256_setr_epi8(
        2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13, 2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9,
        14, 15, 12, 13,
    );
    let len = buf.len();
    let ptr = buf.as_mut_ptr();
    let mut changed = 0u64;
    let mut i = 0usize;
    while i < len {
        // SAFETY: `i + 32 <= len == buf.len()`.
        let p = ptr.add(i).cast::<__m256i>();
        let raw = _mm256_loadu_si256(p);
        let native = match endian {
            Endian::Little => raw,
            Endian::Big => _mm256_shuffle_epi8(raw, shuf_be),
            Endian::Pair => _mm256_shuffle_epi8(raw, shuf_pair),
        };
        let lt = _mm256_cmpgt_epi32(vlo, native);
        let gt = _mm256_cmpgt_epi32(native, vhi);
        let mask = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_or_si256(lt, gt))) as u32;
        if mask != 0 {
            let out = _mm256_blendv_epi8(_mm256_blendv_epi8(raw, vlo_raw, lt), vhi_raw, gt);
            _mm256_storeu_si256(p, out);
            changed += u64::from(mask.count_ones());
        }
        i += 32;
    }
    changed
}

fn clip_raw_f32_copy(
    src: &[u8],
    dst: &mut [u8],
    lo: f32,
    hi: f32,
    lo_raw: [u8; 4],
    hi_raw: [u8; 4],
    endian: Endian,
) -> u64 {
    let mut done = 0usize;
    let mut changed = 0u64;
    #[cfg(target_arch = "x86_64")]
    {
        if src.len() >= 32 && std::arch::is_x86_feature_detected!("avx2") {
            let simd = src.len() & !31;
            // SAFETY: AVX2 was just detected, `simd <= src.len() == dst.len()`, `simd % 32 == 0`.
            changed += unsafe {
                clip_raw_f32_copy_avx2(
                    &src[..simd],
                    &mut dst[..simd],
                    lo,
                    hi,
                    lo_raw,
                    hi_raw,
                    endian,
                )
            };
            done = simd;
        }
    }
    for (s, d) in src[done..]
        .chunks_exact(4)
        .zip(dst[done..].chunks_exact_mut(4))
    {
        let x = f32::from_bits(endian::u32_at(s, 0, endian));
        if x < lo {
            d.copy_from_slice(&lo_raw);
            changed += 1;
        } else if x > hi {
            d.copy_from_slice(&hi_raw);
            changed += 1;
        } else {
            d.copy_from_slice(s);
        }
    }
    changed
}

fn clip_raw_f32_in_place(
    buf: &mut [u8],
    lo: f32,
    hi: f32,
    lo_raw: [u8; 4],
    hi_raw: [u8; 4],
    endian: Endian,
) -> u64 {
    let mut done = 0usize;
    let mut changed = 0u64;
    #[cfg(target_arch = "x86_64")]
    {
        if buf.len() >= 32 && std::arch::is_x86_feature_detected!("avx2") {
            let simd = buf.len() & !31;
            // SAFETY: AVX2 was just detected, `simd <= buf.len()`, `simd % 32 == 0`.
            changed += unsafe {
                clip_raw_f32_in_place_avx2(&mut buf[..simd], lo, hi, lo_raw, hi_raw, endian)
            };
            done = simd;
        }
    }
    for w in buf[done..].chunks_exact_mut(4) {
        let x = f32::from_bits(endian::u32_at(w, 0, endian));
        if x < lo {
            w.copy_from_slice(&lo_raw);
            changed += 1;
        } else if x > hi {
            w.copy_from_slice(&hi_raw);
            changed += 1;
        }
    }
    changed
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn clip_raw_f32_copy_avx2(
    src: &[u8],
    dst: &mut [u8],
    lo: f32,
    hi: f32,
    lo_raw: [u8; 4],
    hi_raw: [u8; 4],
    endian: Endian,
) -> u64 {
    use std::arch::x86_64::{
        __m256i, _mm256_blendv_ps, _mm256_castsi256_ps, _mm256_cmp_ps, _mm256_loadu_si256,
        _mm256_movemask_ps, _mm256_or_ps, _mm256_set1_epi32, _mm256_set1_ps, _mm256_setr_epi8,
        _mm256_shuffle_epi8, _mm256_storeu_ps, _CMP_GT_OQ, _CMP_LT_OQ,
    };

    let vlo = _mm256_set1_ps(lo);
    let vhi = _mm256_set1_ps(hi);
    let vlo_raw = _mm256_castsi256_ps(_mm256_set1_epi32(i32::from_ne_bytes(lo_raw)));
    let vhi_raw = _mm256_castsi256_ps(_mm256_set1_epi32(i32::from_ne_bytes(hi_raw)));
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
    let mut changed = 0u64;
    let mut i = 0usize;
    while i < len {
        // SAFETY: `i + 32 <= len == src.len() == dst.len()`.
        let raw = _mm256_loadu_si256(sp.add(i).cast::<__m256i>());
        let native = match endian {
            Endian::Little => raw,
            Endian::Big => _mm256_shuffle_epi8(raw, shuf_be),
            Endian::Pair => _mm256_shuffle_epi8(raw, shuf_pair),
        };
        let x = _mm256_castsi256_ps(native);
        let lt = _mm256_cmp_ps(x, vlo, _CMP_LT_OQ);
        let gt = _mm256_cmp_ps(x, vhi, _CMP_GT_OQ);
        let raw_ps = _mm256_castsi256_ps(raw);
        let out_ps = _mm256_blendv_ps(_mm256_blendv_ps(raw_ps, vlo_raw, lt), vhi_raw, gt);
        _mm256_storeu_ps(dp.add(i).cast::<f32>(), out_ps);
        let mask = _mm256_movemask_ps(_mm256_or_ps(lt, gt)) as u32;
        changed += u64::from(mask.count_ones());
        i += 32;
    }
    changed
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn clip_raw_f32_in_place_avx2(
    buf: &mut [u8],
    lo: f32,
    hi: f32,
    lo_raw: [u8; 4],
    hi_raw: [u8; 4],
    endian: Endian,
) -> u64 {
    use std::arch::x86_64::{
        __m256i, _mm256_blendv_ps, _mm256_castsi256_ps, _mm256_cmp_ps, _mm256_loadu_si256,
        _mm256_movemask_ps, _mm256_or_ps, _mm256_set1_epi32, _mm256_set1_ps, _mm256_setr_epi8,
        _mm256_shuffle_epi8, _mm256_storeu_ps, _CMP_GT_OQ, _CMP_LT_OQ,
    };

    let vlo = _mm256_set1_ps(lo);
    let vhi = _mm256_set1_ps(hi);
    let vlo_raw = _mm256_castsi256_ps(_mm256_set1_epi32(i32::from_ne_bytes(lo_raw)));
    let vhi_raw = _mm256_castsi256_ps(_mm256_set1_epi32(i32::from_ne_bytes(hi_raw)));
    let shuf_be = _mm256_setr_epi8(
        3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12, 3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8,
        15, 14, 13, 12,
    );
    let shuf_pair = _mm256_setr_epi8(
        2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13, 2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9,
        14, 15, 12, 13,
    );

    let len = buf.len();
    let ptr = buf.as_mut_ptr();
    let mut changed = 0u64;
    let mut i = 0usize;
    while i < len {
        // SAFETY: `i + 32 <= len == buf.len()`.
        let p = ptr.add(i);
        let raw = _mm256_loadu_si256(p.cast::<__m256i>());
        let native = match endian {
            Endian::Little => raw,
            Endian::Big => _mm256_shuffle_epi8(raw, shuf_be),
            Endian::Pair => _mm256_shuffle_epi8(raw, shuf_pair),
        };
        let x = _mm256_castsi256_ps(native);
        let lt = _mm256_cmp_ps(x, vlo, _CMP_LT_OQ);
        let gt = _mm256_cmp_ps(x, vhi, _CMP_GT_OQ);
        let mask = _mm256_movemask_ps(_mm256_or_ps(lt, gt)) as u32;
        if mask != 0 {
            let raw_ps = _mm256_castsi256_ps(raw);
            let out_ps = _mm256_blendv_ps(_mm256_blendv_ps(raw_ps, vlo_raw, lt), vhi_raw, gt);
            _mm256_storeu_ps(p.cast::<f32>(), out_ps);
            changed += u64::from(mask.count_ones());
        }
        i += 32;
    }
    changed
}

fn clip_raw_f64_copy(
    src: &[u8],
    dst: &mut [u8],
    lo: f64,
    hi: f64,
    lo_raw: [u8; 8],
    hi_raw: [u8; 8],
    endian: Endian,
) -> u64 {
    let mut done = 0usize;
    let mut changed = 0u64;
    #[cfg(target_arch = "x86_64")]
    {
        if src.len() >= 32 && std::arch::is_x86_feature_detected!("avx2") {
            let simd = src.len() & !31;
            // SAFETY: AVX2 was just detected, `simd <= src.len() == dst.len()`, `simd % 32 == 0`.
            changed += unsafe {
                clip_raw_f64_copy_avx2(
                    &src[..simd],
                    &mut dst[..simd],
                    lo,
                    hi,
                    lo_raw,
                    hi_raw,
                    endian,
                )
            };
            done = simd;
        }
    }
    for (s, d) in src[done..]
        .chunks_exact(8)
        .zip(dst[done..].chunks_exact_mut(8))
    {
        let x = endian::f64_at(s, 0, endian);
        if x < lo {
            d.copy_from_slice(&lo_raw);
            changed += 1;
        } else if x > hi {
            d.copy_from_slice(&hi_raw);
            changed += 1;
        } else {
            d.copy_from_slice(s);
        }
    }
    changed
}

fn clip_raw_f64_in_place(
    buf: &mut [u8],
    lo: f64,
    hi: f64,
    lo_raw: [u8; 8],
    hi_raw: [u8; 8],
    endian: Endian,
) -> u64 {
    let mut done = 0usize;
    let mut changed = 0u64;
    #[cfg(target_arch = "x86_64")]
    {
        if buf.len() >= 32 && std::arch::is_x86_feature_detected!("avx2") {
            let simd = buf.len() & !31;
            // SAFETY: AVX2 was just detected, `simd <= buf.len()`, `simd % 32 == 0`.
            changed += unsafe {
                clip_raw_f64_in_place_avx2(&mut buf[..simd], lo, hi, lo_raw, hi_raw, endian)
            };
            done = simd;
        }
    }
    for w in buf[done..].chunks_exact_mut(8) {
        let x = endian::f64_at(w, 0, endian);
        if x < lo {
            w.copy_from_slice(&lo_raw);
            changed += 1;
        } else if x > hi {
            w.copy_from_slice(&hi_raw);
            changed += 1;
        }
    }
    changed
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn clip_raw_f64_copy_avx2(
    src: &[u8],
    dst: &mut [u8],
    lo: f64,
    hi: f64,
    lo_raw: [u8; 8],
    hi_raw: [u8; 8],
    endian: Endian,
) -> u64 {
    use std::arch::x86_64::{
        __m256i, _mm256_blendv_pd, _mm256_castsi256_pd, _mm256_cmp_pd, _mm256_loadu_si256,
        _mm256_movemask_pd, _mm256_or_pd, _mm256_set1_epi64x, _mm256_set1_pd, _mm256_setr_epi8,
        _mm256_shuffle_epi8, _mm256_storeu_pd, _CMP_GT_OQ, _CMP_LT_OQ,
    };

    let vlo = _mm256_set1_pd(lo);
    let vhi = _mm256_set1_pd(hi);
    let vlo_raw = _mm256_castsi256_pd(_mm256_set1_epi64x(i64::from_ne_bytes(lo_raw)));
    let vhi_raw = _mm256_castsi256_pd(_mm256_set1_epi64x(i64::from_ne_bytes(hi_raw)));
    let shuf_be = _mm256_setr_epi8(
        7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13,
        12, 11, 10, 9, 8,
    );
    let shuf_pair = _mm256_setr_epi8(
        6, 7, 4, 5, 2, 3, 0, 1, 14, 15, 12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1, 14, 15, 12,
        13, 10, 11, 8, 9,
    );

    let len = src.len();
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut changed = 0u64;
    let mut i = 0usize;
    while i < len {
        // SAFETY: `i + 32 <= len == src.len() == dst.len()`.
        let raw = _mm256_loadu_si256(sp.add(i).cast::<__m256i>());
        let native = match endian {
            Endian::Little => raw,
            Endian::Big => _mm256_shuffle_epi8(raw, shuf_be),
            Endian::Pair => _mm256_shuffle_epi8(raw, shuf_pair),
        };
        let x = _mm256_castsi256_pd(native);
        let lt = _mm256_cmp_pd(x, vlo, _CMP_LT_OQ);
        let gt = _mm256_cmp_pd(x, vhi, _CMP_GT_OQ);
        let raw_pd = _mm256_castsi256_pd(raw);
        let out_pd = _mm256_blendv_pd(_mm256_blendv_pd(raw_pd, vlo_raw, lt), vhi_raw, gt);
        _mm256_storeu_pd(dp.add(i).cast::<f64>(), out_pd);
        let mask = _mm256_movemask_pd(_mm256_or_pd(lt, gt)) as u32;
        changed += u64::from(mask.count_ones());
        i += 32;
    }
    changed
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn clip_raw_f64_in_place_avx2(
    buf: &mut [u8],
    lo: f64,
    hi: f64,
    lo_raw: [u8; 8],
    hi_raw: [u8; 8],
    endian: Endian,
) -> u64 {
    use std::arch::x86_64::{
        __m256i, _mm256_blendv_pd, _mm256_castsi256_pd, _mm256_cmp_pd, _mm256_loadu_si256,
        _mm256_movemask_pd, _mm256_or_pd, _mm256_set1_epi64x, _mm256_set1_pd, _mm256_setr_epi8,
        _mm256_shuffle_epi8, _mm256_storeu_pd, _CMP_GT_OQ, _CMP_LT_OQ,
    };

    let vlo = _mm256_set1_pd(lo);
    let vhi = _mm256_set1_pd(hi);
    let vlo_raw = _mm256_castsi256_pd(_mm256_set1_epi64x(i64::from_ne_bytes(lo_raw)));
    let vhi_raw = _mm256_castsi256_pd(_mm256_set1_epi64x(i64::from_ne_bytes(hi_raw)));
    let shuf_be = _mm256_setr_epi8(
        7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13,
        12, 11, 10, 9, 8,
    );
    let shuf_pair = _mm256_setr_epi8(
        6, 7, 4, 5, 2, 3, 0, 1, 14, 15, 12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1, 14, 15, 12,
        13, 10, 11, 8, 9,
    );

    let len = buf.len();
    let ptr = buf.as_mut_ptr();
    let mut changed = 0u64;
    let mut i = 0usize;
    while i < len {
        // SAFETY: `i + 32 <= len == buf.len()`.
        let p = ptr.add(i);
        let raw = _mm256_loadu_si256(p.cast::<__m256i>());
        let native = match endian {
            Endian::Little => raw,
            Endian::Big => _mm256_shuffle_epi8(raw, shuf_be),
            Endian::Pair => _mm256_shuffle_epi8(raw, shuf_pair),
        };
        let x = _mm256_castsi256_pd(native);
        let lt = _mm256_cmp_pd(x, vlo, _CMP_LT_OQ);
        let gt = _mm256_cmp_pd(x, vhi, _CMP_GT_OQ);
        let mask = _mm256_movemask_pd(_mm256_or_pd(lt, gt)) as u32;
        if mask != 0 {
            let raw_pd = _mm256_castsi256_pd(raw);
            let out_pd = _mm256_blendv_pd(_mm256_blendv_pd(raw_pd, vlo_raw, lt), vhi_raw, gt);
            _mm256_storeu_pd(p.cast::<f64>(), out_pd);
            changed += u64::from(mask.count_ones());
        }
        i += 32;
    }
    changed
}

fn clip_raw_ibm_copy(
    src: &[u8],
    dst: &mut [u8],
    lo: f32,
    hi: f32,
    lo_raw: [u8; 4],
    hi_raw: [u8; 4],
    endian: Endian,
) -> u64 {
    let mut dec = [0.0f32; 256];
    let mut changed = 0u64;
    for (s_tile, d_tile) in src.chunks(256 * 4).zip(dst.chunks_mut(256 * 4)) {
        let k = s_tile.len() / 4;
        sample::decode_ibm_f32_slice(s_tile, endian, &mut dec[..k]);
        changed += blend_raw_words_copy(&dec[..k], s_tile, d_tile, lo, hi, lo_raw, hi_raw);
    }
    changed
}

fn clip_raw_ibm_in_place(
    buf: &mut [u8],
    lo: f32,
    hi: f32,
    lo_raw: [u8; 4],
    hi_raw: [u8; 4],
    endian: Endian,
) -> u64 {
    let mut dec = [0.0f32; 256];
    let mut changed = 0u64;
    for tile in buf.chunks_mut(256 * 4) {
        let k = tile.len() / 4;
        sample::decode_ibm_f32_slice(tile, endian, &mut dec[..k]);
        changed += blend_raw_words_in_place(&dec[..k], tile, lo, hi, lo_raw, hi_raw);
    }
    changed
}

fn blend_raw_words_copy(
    dec: &[f32],
    src: &[u8],
    dst: &mut [u8],
    lo: f32,
    hi: f32,
    lo_raw: [u8; 4],
    hi_raw: [u8; 4],
) -> u64 {
    let mut done = 0usize;
    let mut changed = 0u64;
    #[cfg(target_arch = "x86_64")]
    {
        if dec.len() >= 8 && std::arch::is_x86_feature_detected!("avx2") {
            let simd = dec.len() & !7;
            // SAFETY: AVX2 was just detected, `simd <= dec.len()`, `simd * 4 <= src.len() == dst.len()`.
            changed += unsafe {
                blend_raw_words_copy_avx2(
                    &dec[..simd],
                    &src[..simd * 4],
                    &mut dst[..simd * 4],
                    lo,
                    hi,
                    lo_raw,
                    hi_raw,
                )
            };
            done = simd;
        }
    }
    for ((&x, s), d) in dec[done..]
        .iter()
        .zip(src[done * 4..].chunks_exact(4))
        .zip(dst[done * 4..].chunks_exact_mut(4))
    {
        if x < lo {
            d.copy_from_slice(&lo_raw);
            changed += 1;
        } else if x > hi {
            d.copy_from_slice(&hi_raw);
            changed += 1;
        } else {
            d.copy_from_slice(s);
        }
    }
    changed
}

fn blend_raw_words_in_place(
    dec: &[f32],
    buf: &mut [u8],
    lo: f32,
    hi: f32,
    lo_raw: [u8; 4],
    hi_raw: [u8; 4],
) -> u64 {
    let mut done = 0usize;
    let mut changed = 0u64;
    #[cfg(target_arch = "x86_64")]
    {
        if dec.len() >= 8 && std::arch::is_x86_feature_detected!("avx2") {
            let simd = dec.len() & !7;
            // SAFETY: AVX2 was just detected, `simd <= dec.len()`, `simd * 4 <= buf.len()`.
            changed += unsafe {
                blend_raw_words_in_place_avx2(
                    &dec[..simd],
                    &mut buf[..simd * 4],
                    lo,
                    hi,
                    lo_raw,
                    hi_raw,
                )
            };
            done = simd;
        }
    }
    for (&x, w) in dec[done..].iter().zip(buf[done * 4..].chunks_exact_mut(4)) {
        if x < lo {
            w.copy_from_slice(&lo_raw);
            changed += 1;
        } else if x > hi {
            w.copy_from_slice(&hi_raw);
            changed += 1;
        }
    }
    changed
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn blend_raw_words_copy_avx2(
    dec: &[f32],
    src: &[u8],
    dst: &mut [u8],
    lo: f32,
    hi: f32,
    lo_raw: [u8; 4],
    hi_raw: [u8; 4],
) -> u64 {
    use std::arch::x86_64::{
        _mm256_blendv_ps, _mm256_castsi256_ps, _mm256_cmp_ps, _mm256_loadu_ps, _mm256_movemask_ps,
        _mm256_or_ps, _mm256_set1_epi32, _mm256_set1_ps, _mm256_storeu_ps, _CMP_GT_OQ, _CMP_LT_OQ,
    };

    let vlo = _mm256_set1_ps(lo);
    let vhi = _mm256_set1_ps(hi);
    let vlo_raw = _mm256_castsi256_ps(_mm256_set1_epi32(i32::from_ne_bytes(lo_raw)));
    let vhi_raw = _mm256_castsi256_ps(_mm256_set1_epi32(i32::from_ne_bytes(hi_raw)));
    let n = dec.len();
    let xp = dec.as_ptr();
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut changed = 0u64;
    let mut i = 0usize;
    while i < n {
        // SAFETY: `i + 8 <= n`, `src.len() == dst.len() == n * 4`.
        let x = _mm256_loadu_ps(xp.add(i));
        let lt = _mm256_cmp_ps(x, vlo, _CMP_LT_OQ);
        let gt = _mm256_cmp_ps(x, vhi, _CMP_GT_OQ);
        let raw_ps = _mm256_loadu_ps(sp.add(i * 4).cast::<f32>());
        let out_ps = _mm256_blendv_ps(_mm256_blendv_ps(raw_ps, vlo_raw, lt), vhi_raw, gt);
        _mm256_storeu_ps(dp.add(i * 4).cast::<f32>(), out_ps);
        let mask = _mm256_movemask_ps(_mm256_or_ps(lt, gt)) as u32;
        changed += u64::from(mask.count_ones());
        i += 8;
    }
    changed
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn blend_raw_words_in_place_avx2(
    dec: &[f32],
    buf: &mut [u8],
    lo: f32,
    hi: f32,
    lo_raw: [u8; 4],
    hi_raw: [u8; 4],
) -> u64 {
    use std::arch::x86_64::{
        _mm256_blendv_ps, _mm256_castsi256_ps, _mm256_cmp_ps, _mm256_loadu_ps, _mm256_movemask_ps,
        _mm256_or_ps, _mm256_set1_epi32, _mm256_set1_ps, _mm256_storeu_ps, _CMP_GT_OQ, _CMP_LT_OQ,
    };

    let vlo = _mm256_set1_ps(lo);
    let vhi = _mm256_set1_ps(hi);
    let vlo_raw = _mm256_castsi256_ps(_mm256_set1_epi32(i32::from_ne_bytes(lo_raw)));
    let vhi_raw = _mm256_castsi256_ps(_mm256_set1_epi32(i32::from_ne_bytes(hi_raw)));
    let n = dec.len();
    let xp = dec.as_ptr();
    let bp = buf.as_mut_ptr();
    let mut changed = 0u64;
    let mut i = 0usize;
    while i < n {
        // SAFETY: `i + 8 <= n`, `buf.len() == n * 4`.
        let x = _mm256_loadu_ps(xp.add(i));
        let lt = _mm256_cmp_ps(x, vlo, _CMP_LT_OQ);
        let gt = _mm256_cmp_ps(x, vhi, _CMP_GT_OQ);
        let mask = _mm256_movemask_ps(_mm256_or_ps(lt, gt)) as u32;
        if mask != 0 {
            let p = bp.add(i * 4).cast::<f32>();
            let raw_ps = _mm256_loadu_ps(p);
            let out_ps = _mm256_blendv_ps(_mm256_blendv_ps(raw_ps, vlo_raw, lt), vhi_raw, gt);
            _mm256_storeu_ps(p, out_ps);
            changed += u64::from(mask.count_ones());
        }
        i += 8;
    }
    changed
}

/// Stream `traces` into `sink` with every sample limited to `[lo, hi]`.
///
/// A sample inside the bounds keeps its on-disk bytes exactly. A sample below
/// `lo` becomes the smallest value of the sample format not below `lo`, and
/// one above `hi` the largest value not above `hi`. Returns how many changed.
pub fn clip<R: ReadAt, S: TraceSink + Send>(
    file: &File<R>,
    traces: &[u64],
    lo: f64,
    hi: f64,
    budget: Budget,
    sink: &mut S,
) -> Result<u64> {
    check_bounds(lo, hi)?;
    let _ra = file.readahead_for(traces.len());
    check_traces(file, traces)?;
    let (format, endian) = (file.format(), file.endian());
    if let Some((min_i, max_i)) = int_bounds(format) {
        let lo_c = lo.ceil();
        let hi_f = hi.floor();
        if lo_c > hi_f || lo_c >= (max_i + 1) as f64 || hi_f < min_i as f64 {
            return Err(invalid(format!("no {} lies in {lo}..{hi}", format.name())));
        }
    }
    let lo_bytes = encode_value(lo, format, endian, Round::Up)?;
    let hi_bytes = encode_value(hi, format, endian, Round::Down)?;
    let enc_lo = decode_clip_bound(&lo_bytes, format, endian);
    let enc_hi = decode_clip_bound(&hi_bytes, format, endian);
    if enc_lo > enc_hi {
        return Err(invalid(format!("no {} lies in {lo}..{hi}", format.name())));
    }
    let plan = RawClipPlan::build(format, endian, lo, hi, &lo_bytes, &hi_bytes)?;
    let mut spec = OutputSpec::from_file(file)?;
    spec.n_traces = Some(traces.len() as u64);
    let layout = file.layout();
    let hl = layout.header_len();
    let stride = spec.trace_len();
    let per = stream_chunk_traces(budget, stride);
    let min_len = (65_536 / stride.max(1)).max(1);
    let all = file.reader().as_bytes();
    let mut total_changed = 0u64;
    sink.begin(&spec)?;
    stream_chunks(traces.len(), per, stride, hl, sink, |first, buf| {
        let clip_one = |idx: usize, out: &mut [u8]| -> Result<u64> {
            let off = layout.trace_offset(traces[idx]);
            if let Some(all) = all {
                let lo_off = usize::try_from(off).map_err(|_| invalid("offset does not fit"))?;
                let hi_off = lo_off
                    .checked_add(stride)
                    .ok_or_else(|| invalid("read range overflows"))?;
                let src = all.get(lo_off..hi_off).ok_or_else(eof_err)?;
                out[..hl].copy_from_slice(&src[..hl]);
                Ok(plan.clip_copy(&src[hl..], &mut out[hl..]))
            } else {
                file.reader().read_at(off, out)?;
                Ok(plan.clip_in_place(&mut out[hl..]))
            }
        };
        let count = buf.len() / stride;
        let chunk_changed = if count <= min_len {
            let mut acc = 0u64;
            for (i, out) in buf.chunks_exact_mut(stride).enumerate() {
                acc += clip_one(first + i, out)?;
            }
            acc
        } else {
            buf.par_chunks_mut(stride)
                .with_min_len(min_len)
                .enumerate()
                .map(|(i, out)| clip_one(first + i, out))
                .try_reduce(|| 0u64, |a, b| Ok(a + b))?
        };
        total_changed += chunk_changed;
        Ok(())
    })?;
    sink.finish()?;
    Ok(total_changed)
}
