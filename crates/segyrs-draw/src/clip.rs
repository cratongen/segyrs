//! Symmetric clip of the drawn view.

use rayon::prelude::*;

/// Bit pattern of `+inf` (sign cleared). Every finite `f32` magnitude has
/// `(v.to_bits() & 0x7fff_ffff) < FINITE_LIMIT`, and `u32` order on those bits
/// is strictly isomorphic to `f32::total_cmp` on `|v|` (mapping `-0.0` to `+0.0`).
const FINITE_LIMIT: u32 = 0x7f80_0000;
const SMALL_THRESHOLD: usize = 4096;
const PAR_THRESHOLD: usize = 65_536;
const PAR_CHUNK: usize = 32_768;
const DIRECT_BUCKET_MAX: usize = 8192;

trait HistCount: Copy + Send + Sync {
    const ZERO: Self;
    fn inc(&mut self);
    fn add(&mut self, other: Self);
    fn as_usize(self) -> usize;
}

impl HistCount for u32 {
    const ZERO: Self = 0;
    #[inline]
    fn inc(&mut self) {
        *self += 1;
    }
    #[inline]
    fn add(&mut self, other: Self) {
        *self += other;
    }
    #[inline]
    fn as_usize(self) -> usize {
        self as usize
    }
}

impl HistCount for usize {
    const ZERO: Self = 0;
    #[inline]
    fn inc(&mut self) {
        *self += 1;
    }
    #[inline]
    fn add(&mut self, other: Self) {
        *self += other;
    }
    #[inline]
    fn as_usize(self) -> usize {
        self
    }
}

#[inline]
fn nearest_rank(count: usize, q: f64) -> usize {
    (((q / 100.0) * count as f64).ceil() as usize).clamp(1, count) - 1
}

fn find_bucket<C: HistCount>(hist: &[C], k: usize) -> (u32, usize, usize) {
    let mut cum = 0usize;
    for (idx, &c) in hist.iter().enumerate() {
        let cnt = c.as_usize();
        if cum + cnt > k {
            return (idx as u32, cnt, k - cum);
        }
        cum += cnt;
    }
    unreachable!("rank k must lie within total histogram count")
}

fn build_hist<const N: usize, C: HistCount>(
    values: &[f32],
    bucket_of: impl Fn(u32) -> Option<usize> + Sync,
) -> [C; N] {
    if values.len() >= PAR_THRESHOLD {
        values
            .par_chunks(PAR_CHUNK)
            .fold(
                || [C::ZERO; N],
                |mut h, chunk| {
                    for &v in chunk {
                        let b = v.to_bits() & 0x7fff_ffff;
                        if let Some(idx) = bucket_of(b) {
                            h[idx].inc();
                        }
                    }
                    h
                },
            )
            .reduce(
                || [C::ZERO; N],
                |mut a, b| {
                    for (dst, &src) in a.iter_mut().zip(b.iter()) {
                        dst.add(src);
                    }
                    a
                },
            )
    } else {
        let mut h = [C::ZERO; N];
        for &v in values {
            let b = v.to_bits() & 0x7fff_ffff;
            if let Some(idx) = bucket_of(b) {
                h[idx].inc();
            }
        }
        h
    }
}

fn radix_percentile_abs<C: HistCount>(values: &[f32], q: f64) -> Option<f32> {
    // Pass 1: 11-bit top radix (bits 30..20, values 0..2040 for finite magnitudes).
    let hist1 = build_hist::<2048, C>(values, |b| (b < FINITE_LIMIT).then_some((b >> 20) as usize));
    let total: usize = hist1.iter().map(|c| c.as_usize()).sum();
    if total == 0 {
        return None;
    }
    let k = nearest_rank(total, q);
    let (hi11, count1, k1) = find_bucket(&hist1, k);
    if count1 <= DIRECT_BUCKET_MAX {
        let mut bucket = Vec::with_capacity(count1);
        for &v in values {
            let b = v.to_bits() & 0x7fff_ffff;
            if (b >> 20) == hi11 {
                bucket.push(b);
            }
        }
        debug_assert_eq!(bucket.len(), count1);
        return Some(f32::from_bits(*bucket.select_nth_unstable(k1).1));
    }

    // Pass 2: 10-bit middle radix (bits 19..10) for clustered/constant values.
    let hist2 = build_hist::<1024, C>(values, |b| {
        ((b >> 20) == hi11).then_some(((b >> 10) & 0x3ff) as usize)
    });
    let (mid10, count2, k2) = find_bucket(&hist2, k1);
    let prefix21 = (hi11 << 10) | mid10;
    if count2 <= DIRECT_BUCKET_MAX {
        let mut bucket = Vec::with_capacity(count2);
        for &v in values {
            let b = v.to_bits() & 0x7fff_ffff;
            if (b >> 10) == prefix21 {
                bucket.push(b);
            }
        }
        debug_assert_eq!(bucket.len(), count2);
        return Some(f32::from_bits(*bucket.select_nth_unstable(k2).1));
    }

    // Pass 3: 10-bit low radix (bits 9..0) resolves the exact bit pattern.
    let hist3 = build_hist::<1024, C>(values, |b| {
        ((b >> 10) == prefix21).then_some((b & 0x3ff) as usize)
    });
    let (lo10, _, _) = find_bucket(&hist3, k2);
    Some(f32::from_bits((prefix21 << 10) | lo10))
}

/// The 98th percentile (nearest rank) of `|v|` over the finite values, or
/// `None` when there are none. NaN and infinities never reach the ranking,
/// so a dead trace stored as NaN or a single overflowed spike cannot make
/// the clip non-finite.
pub fn p98(values: &[f32]) -> Option<f32> {
    percentile_abs(values, 98.0)
}

/// Nearest-rank percentile `q` (0 to 100) of `|v|` over the finite values.
pub fn percentile_abs(values: &[f32], q: f64) -> Option<f32> {
    if values.len() <= SMALL_THRESHOLD {
        let mut mags = Vec::with_capacity(values.len());
        for &v in values {
            let b = v.to_bits() & 0x7fff_ffff;
            if b < FINITE_LIMIT {
                mags.push(b);
            }
        }
        if mags.is_empty() {
            return None;
        }
        let k = nearest_rank(mags.len(), q);
        return Some(f32::from_bits(*mags.select_nth_unstable(k).1));
    }
    if values.len() <= u32::MAX as usize {
        radix_percentile_abs::<u32>(values, q)
    } else {
        radix_percentile_abs::<usize>(values, q)
    }
}

/// A usable clip: positive and finite. Falls back to the largest magnitude,
/// then to 1, so an all-zero view still draws.
pub(crate) fn usable(clip: Option<f32>, values: &[f32]) -> f32 {
    if let Some(c) = clip.filter(|c| c.is_finite() && *c > 0.0) {
        return c;
    }
    let mut max_bits = 0u32;
    for &v in values {
        let b = v.to_bits() & 0x7fff_ffff;
        let masked = if b < FINITE_LIMIT { b } else { 0 };
        max_bits = max_bits.max(masked);
    }
    if max_bits > 0 {
        f32::from_bits(max_bits)
    } else {
        1.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scalar_percentile_abs(values: &[f32], q: f64) -> Option<f32> {
        let mut mags: Vec<f32> = values
            .iter()
            .filter(|v| v.is_finite())
            .map(|v| v.abs())
            .collect();
        if mags.is_empty() {
            return None;
        }
        let k = (((q / 100.0) * mags.len() as f64).ceil() as usize).clamp(1, mags.len()) - 1;
        Some(*mags.select_nth_unstable_by(k, f32::total_cmp).1)
    }

    fn assert_bit_eq(got: Option<f32>, want: Option<f32>, label: &str) {
        match (got, want) {
            (None, None) => {}
            (Some(a), Some(b)) => assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{label}: got {a} ({:#010x}) != want {b} ({:#010x})",
                a.to_bits(),
                b.to_bits()
            ),
            _ => panic!("{label}: got {got:?} != want {want:?}"),
        }
    }

    #[test]
    fn nearest_rank_over_finite_magnitudes() {
        let mut v: Vec<f32> = (1..=100).map(|i| i as f32).collect();
        v[0] = -1.0;
        v.push(f32::NAN);
        v.push(f32::INFINITY);
        v.push(f32::NEG_INFINITY);
        assert_eq!(p98(&v), Some(98.0));
        assert_eq!(p98(&[f32::NAN]), None);
        assert_eq!(p98(&[-3.0]), Some(3.0));
    }

    #[test]
    fn usable_never_zero() {
        assert_eq!(usable(Some(0.0), &[0.0, 0.0]), 1.0);
        assert_eq!(usable(None, &[0.0, -4.0]), 4.0);
        assert_eq!(usable(Some(2.5), &[9.0]), 2.5);
        assert_eq!(
            usable(None, &[f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.0]),
            1.0
        );
        let sub = f32::from_bits(1);
        assert_eq!(usable(None, &[0.0, -sub, f32::NAN]), sub);
    }

    #[test]
    fn radix_matches_scalar_bit_for_bit_across_distributions() {
        // Empty, all non-finite, negative zero, and subnormals.
        for case in [
            vec![],
            vec![f32::NAN; 5000],
            vec![f32::INFINITY, f32::NEG_INFINITY, f32::NAN],
            vec![-0.0f32; 5000],
            vec![f32::from_bits(1), -f32::from_bits(2), f32::MIN_POSITIVE],
        ] {
            for q in [0.0, 50.0, 98.0, 100.0] {
                assert_bit_eq(
                    percentile_abs(&case, q),
                    scalar_percentile_abs(&case, q),
                    "edge case",
                );
            }
        }

        // Pseudo-random mix across L1 sequential (>4096) and L1 parallel (>=65536),
        // including subnormals, negatives, NaN, and +/-Inf.
        for &n in &[4097usize, 10_000, 70_000] {
            let mut state = 0x9e37_79b9_7f4a_7c15u64 ^ (n as u64);
            let mut vals = Vec::with_capacity(n);
            for i in 0..n {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let v = match i % 29 {
                    0 => f32::NAN,
                    1 => f32::INFINITY,
                    2 => f32::NEG_INFINITY,
                    3 => -0.0,
                    4 => f32::from_bits((state as u32 & 0x007f_ffff) | 0x8000_0000),
                    _ => f32::from_bits(state as u32),
                };
                vals.push(v);
            }
            for q in [0.0, 1.0, 50.0, 98.0, 99.9, 100.0] {
                assert_bit_eq(
                    percentile_abs(&vals, q),
                    scalar_percentile_abs(&vals, q),
                    "random",
                );
            }
        }

        // Clustered in same top 11 bits (>8192 elements) -> triggers Pass 2 (mid10).
        let base_hi11 = 1.0f32.to_bits() & !0x000f_ffff;
        let clustered_l2: Vec<f32> = (0..20_000u32)
            .map(|i| {
                let sign = if i % 2 == 0 { 0 } else { 0x8000_0000 };
                f32::from_bits(sign | base_hi11 | ((i * 53) & 0x000f_ffff))
            })
            .collect();
        for q in [0.0, 25.0, 50.0, 98.0, 100.0] {
            assert_bit_eq(
                percentile_abs(&clustered_l2, q),
                scalar_percentile_abs(&clustered_l2, q),
                "clustered L2",
            );
        }

        // Clustered in same top 21 bits (>8192 elements) -> triggers Pass 2 & Pass 3 (lo10).
        let base_top21 = 1.0f32.to_bits() & !0x0000_03ff;
        let clustered_l3: Vec<f32> = (0..70_000u32)
            .map(|i| {
                let sign = if i % 3 == 0 { 0x8000_0000 } else { 0 };
                f32::from_bits(sign | base_top21 | ((i * 7) & 0x03ff))
            })
            .collect();
        for q in [0.0, 10.0, 50.0, 98.0, 100.0] {
            assert_bit_eq(
                percentile_abs(&clustered_l3, q),
                scalar_percentile_abs(&clustered_l3, q),
                "clustered L3",
            );
        }

        // Constant non-zero array (>65536 elements) -> triggers L1, L2, L3.
        let constant = vec![-42.25f32; 70_000];
        assert_bit_eq(
            percentile_abs(&constant, 98.0),
            scalar_percentile_abs(&constant, 98.0),
            "constant",
        );
    }
}
