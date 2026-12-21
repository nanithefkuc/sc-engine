//! Portable scalar reference implementations for every polar-tree kernel.

use crate::arith::{
    HardParityMin, HardParityMinF32, HardParityMinI16, I16_FINITE_MAX, I16_NEG_INF, I16_POS_INF,
    I32_FINITE_MAX, I32_NEG_INF, I32_POS_INF,
};
use softmetric::ops::{boxplus_exact, combine};

/// Maximum `r` supported by SIMD `extract_top_*_batch` kernels (`L = 8` `SPC` uses `r = 9`).
pub(crate) const MAX_TOP_R: usize = 9;

/// Branchless min-sum `f` over canonical widened `i32` inputs (`[-I32_POS_INF, I32_POS_INF]`).
#[inline]
pub(crate) fn f_min_sum_i32(a: &[i32], b: &[i32], dst: &mut [i32]) {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), dst.len());
    for ((&av, &bv), d) in a.iter().zip(b).zip(dst.iter_mut()) {
        debug_assert!(av != i32::MIN && bv != i32::MIN);
        let sa = av >> 31;
        let sb = bv >> 31;
        let abs_a = (av ^ sa).wrapping_sub(sa);
        let abs_b = (bv ^ sb).wrapping_sub(sb);
        let m = abs_a.min(abs_b);
        let s = sa ^ sb;
        *d = (m ^ s).wrapping_sub(s);
    }
}

/// Branchless min-sum `f` over canonical `f32` inputs (no `NaN`, returns exact `+0.0` on zero).
#[inline]
pub(crate) fn f_min_sum_f32(a: &[f32], b: &[f32], dst: &mut [f32]) {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), dst.len());
    for ((&av, &bv), d) in a.iter().zip(b).zip(dst.iter_mut()) {
        debug_assert!(!av.is_nan() && !bv.is_nan());
        let abits = av.to_bits();
        let bbits = bv.to_bits();
        let abs_a = f32::from_bits(abits & 0x7fff_ffff);
        let abs_b = f32::from_bits(bbits & 0x7fff_ffff);
        let m = abs_a.min(abs_b);
        let out_bits = if m == 0.0 {
            0u32
        } else {
            m.to_bits() | ((abits ^ bbits) & 0x8000_0000)
        };
        *d = f32::from_bits(out_bits);
    }
}

/// Exact log-domain boxplus `f` over canonical `f32` inputs (`±1e6` clamped).
#[inline]
pub(crate) fn f_exact_into(a: &[f32], b: &[f32], dst: &mut [f32]) {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), dst.len());
    for ((&av, &bv), d) in a.iter().zip(b).zip(dst.iter_mut()) {
        *d = boxplus_exact(av, bv);
    }
}

/// Finite-only widened `i32` `g` step: `dst[i] = b[i] + (1 - 2 * bits[i]) * a[i]`.
#[inline]
pub(crate) fn g_i32_finite(a: &[i32], b: &[i32], bits: &[u8], dst: &mut [i32]) {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), bits.len());
    debug_assert_eq!(a.len(), dst.len());
    for (((&av, &bv), &bit), d) in a.iter().zip(b).zip(bits).zip(dst.iter_mut()) {
        debug_assert!(av.abs() <= I32_FINITE_MAX && bv.abs() <= I32_FINITE_MAX);
        let mask = -i32::from(bit & 1);
        let a_signed = (av ^ mask).wrapping_sub(mask);
        *d = bv + a_signed;
    }
}

/// Sentinel-aware `i32` `g` step; returns `Err(i)` if opposite infinities collide on `i`.
pub(crate) fn g_i32_sentinel(
    a: &[i32],
    b: &[i32],
    bits: &[u8],
    dst: &mut [i32],
) -> Result<(), usize> {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), bits.len());
    debug_assert_eq!(a.len(), dst.len());
    for (i, (((&av, &bv), &bit), d)) in a.iter().zip(b).zip(bits).zip(dst.iter_mut()).enumerate() {
        let mask = -i32::from(bit & 1);
        let a_signed = (av ^ mask).wrapping_sub(mask);
        let a_inf = a_signed == I32_POS_INF || a_signed == I32_NEG_INF;
        let b_inf = bv == I32_POS_INF || bv == I32_NEG_INF;
        *d = match (a_inf, b_inf) {
            (false, false) => (bv + a_signed).clamp(-I32_FINITE_MAX, I32_FINITE_MAX),
            (true, false) => a_signed,
            (false, true) => bv,
            (true, true) => {
                if a_signed != bv {
                    return Err(i);
                }
                a_signed
            }
        };
    }
    Ok(())
}

/// Finite-only unclipped `f32` `g` step with `-0.0 -> +0.0` normalization.
#[inline]
pub(crate) fn g_f32_finite(a: &[f32], b: &[f32], bits: &[u8], dst: &mut [f32]) {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), bits.len());
    debug_assert_eq!(a.len(), dst.len());
    for (((&av, &bv), &bit), d) in a.iter().zip(b).zip(bits).zip(dst.iter_mut()) {
        debug_assert!(av.is_finite() && bv.is_finite());
        let sign = u32::from(bit & 1) << 31;
        let a_signed = f32::from_bits(av.to_bits() ^ sign);
        let sum = bv + a_signed;
        let norm = sum + 0.0;
        *d = if norm.is_infinite() {
            norm.signum() * f32::MAX
        } else {
            norm
        };
    }
}

/// Sentinel-aware `f32` `g` step for unclipped `MinSum`; returns `Err(i)` on `+∞ + (-∞)` collision.
pub(crate) fn g_f32_sentinel(
    a: &[f32],
    b: &[f32],
    bits: &[u8],
    dst: &mut [f32],
) -> Result<(), usize> {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), bits.len());
    debug_assert_eq!(a.len(), dst.len());
    for (i, (((&av, &bv), &bit), d)) in a.iter().zip(b).zip(bits).zip(dst.iter_mut()).enumerate() {
        let sign = u32::from(bit & 1) << 31;
        let a_signed = f32::from_bits(av.to_bits() ^ sign);
        *d = match (a_signed.is_infinite(), bv.is_infinite()) {
            (false, false) => {
                let norm = (bv + a_signed) + 0.0;
                if norm.is_infinite() {
                    norm.signum() * f32::MAX
                } else {
                    norm
                }
            }
            (true, false) => a_signed,
            (false, true) => bv,
            (true, true) => {
                if a_signed.is_sign_negative() != bv.is_sign_negative() {
                    return Err(i);
                }
                a_signed
            }
        };
    }
    Ok(())
}

/// Exact-mode `f32` `g` step matching `softmetric::ops::combine` (`±1e6` clamped) with sentinel collision check.
pub(crate) fn g_f32_exact(a: &[f32], b: &[f32], bits: &[u8], dst: &mut [f32]) -> Result<(), usize> {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), bits.len());
    debug_assert_eq!(a.len(), dst.len());
    for (i, (((&av, &bv), &bit), d)) in a.iter().zip(b).zip(bits).zip(dst.iter_mut()).enumerate() {
        let sign = u32::from(bit & 1) << 31;
        let a_signed = f32::from_bits(av.to_bits() ^ sign);
        if a_signed.is_infinite()
            && bv.is_infinite()
            && a_signed.is_sign_negative() != bv.is_sign_negative()
        {
            return Err(i);
        }
        *d = combine(av, bv, bit);
    }
    Ok(())
}

/// In-place `u8` XOR: `dst[i] ^= src[i]`.
#[inline]
pub(crate) fn xor_assign_u8(dst: &mut [u8], src: &[u8]) {
    debug_assert_eq!(dst.len(), src.len());
    for (d, &s) in dst.iter_mut().zip(src) {
        *d ^= s;
    }
}

/// Exact widened Rate-0 cost for finite `i32` LLRs against `beta` (`0 | 1`).
#[inline]
#[must_use]
pub(crate) fn rate0_cost_i32_finite(llrs: &[i32], beta: &[u8]) -> u64 {
    debug_assert_eq!(llrs.len(), beta.len());
    let mut sum = 0u64;
    for (&v, &b) in llrs.iter().zip(beta) {
        let hard = v >> 31;
        let want = -i32::from(b & 1);
        let disagree = hard ^ want;
        let sa = v >> 31;
        let abs_v = (v ^ sa).wrapping_sub(sa);
        sum += u64::from((abs_v & disagree) as u32);
    }
    sum
}

/// Exact widened dual Repetition costs `(cost(beta0), cost(beta0 ^ 1))` for finite `i32` LLRs.
#[inline]
#[must_use]
pub(crate) fn rep_costs_i32_finite(llrs: &[i32], beta0: &[u8]) -> (u64, u64) {
    debug_assert_eq!(llrs.len(), beta0.len());
    let mut c0 = 0u64;
    let mut c1 = 0u64;
    for (&v, &b) in llrs.iter().zip(beta0) {
        let hard = (v < 0) as u8;
        let sa = v >> 31;
        let abs_v = u64::from(((v ^ sa).wrapping_sub(sa)) as u32);
        if hard != (b & 1) {
            c0 += abs_v;
        } else {
            c1 += abs_v;
        }
    }
    (c0, c1)
}

/// Write hard decisions (`1` iff `< 0`), compute XOR parity, and extract the
/// two smallest magnitudes (`min1 <= min2` counting multiplicity) plus `argmin`.
#[inline]
#[must_use]
pub(crate) fn hard_parity_min_i32(llrs: &[i32], hard_out: &mut [u8]) -> HardParityMin {
    debug_assert_eq!(llrs.len(), hard_out.len());
    debug_assert!(!llrs.is_empty());
    let mut parity = 0u8;
    let mut min1 = i32::MAX;
    let mut min2 = i32::MAX;
    let mut index = 0usize;
    for (i, (&v, h)) in llrs.iter().zip(hard_out.iter_mut()).enumerate() {
        let bit = u8::from(v < 0);
        *h = bit;
        parity ^= bit;
        let sa = v >> 31;
        let mag = (v ^ sa).wrapping_sub(sa);
        if mag < min1 {
            min2 = min1;
            min1 = mag;
            index = i;
        } else if mag < min2 {
            min2 = mag;
        }
    }
    HardParityMin {
        parity,
        min1,
        min2,
        index,
    }
}

/// Write hard decisions (`1` iff `< 0.0`), compute XOR parity, and extract the
/// two smallest magnitudes (`min1 <= min2` counting multiplicity) plus `argmin`.
#[inline]
#[must_use]
pub(crate) fn hard_parity_min_f32(llrs: &[f32], hard_out: &mut [u8]) -> HardParityMinF32 {
    debug_assert_eq!(llrs.len(), hard_out.len());
    debug_assert!(!llrs.is_empty());
    let mut parity = 0u8;
    let mut min1 = f32::INFINITY;
    let mut min2 = f32::INFINITY;
    let mut index = 0usize;
    for (i, (&v, h)) in llrs.iter().zip(hard_out.iter_mut()).enumerate() {
        let bit = u8::from(v < 0.0);
        *h = bit;
        parity ^= bit;
        let mag = v.abs();
        if mag < min1 {
            min2 = min1;
            min1 = mag;
            index = i;
        } else if mag < min2 {
            min2 = mag;
        }
    }
    HardParityMinF32 {
        parity,
        min1,
        min2,
        index,
    }
}

// ============================================================================
// Widened `i16` scalar reference kernels (small-`N` `i8` path: `N <= 512`)
// ============================================================================

/// Branchless min-sum `f` over canonical widened `i16` inputs (`[-I16_POS_INF, I16_POS_INF]`).
#[inline]
pub(crate) fn f_min_sum_i16(a: &[i16], b: &[i16], dst: &mut [i16]) {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), dst.len());
    for ((&av, &bv), d) in a.iter().zip(b).zip(dst.iter_mut()) {
        debug_assert!(av != i16::MIN && bv != i16::MIN);
        let sa = av >> 15;
        let sb = bv >> 15;
        let abs_a = (av ^ sa).wrapping_sub(sa);
        let abs_b = (bv ^ sb).wrapping_sub(sb);
        let m = abs_a.min(abs_b);
        let s = sa ^ sb;
        *d = (m ^ s).wrapping_sub(s);
    }
}

/// Finite-only widened `i16` `g` step: `dst[i] = b[i] + (1 - 2 * bits[i]) * a[i]`.
#[inline]
pub(crate) fn g_i16_finite(a: &[i16], b: &[i16], bits: &[u8], dst: &mut [i16]) {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), bits.len());
    debug_assert_eq!(a.len(), dst.len());
    for (((&av, &bv), &bit), d) in a.iter().zip(b).zip(bits).zip(dst.iter_mut()) {
        debug_assert!(av.abs() <= I16_FINITE_MAX && bv.abs() <= I16_FINITE_MAX);
        let mask = -i16::from(bit & 1);
        let a_signed = (av ^ mask).wrapping_sub(mask);
        *d = bv + a_signed;
    }
}

/// Finite-only widened `i16` `g` step with `bits == 0` everywhere: `dst[i] = b[i] + a[i]`.
#[inline]
pub(crate) fn g_zero_i16_finite(a: &[i16], b: &[i16], dst: &mut [i16]) {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), dst.len());
    for ((&av, &bv), d) in a.iter().zip(b).zip(dst.iter_mut()) {
        debug_assert!(av.abs() <= I16_FINITE_MAX && bv.abs() <= I16_FINITE_MAX);
        *d = bv + av;
    }
}

/// Finite-only `i16` `Rep` (`beta0 == 0`) `g` step for bit `0` (`bv + av`) or `1` (`bv - av`).
#[inline]
pub(crate) fn g_rep_zero_i16_finite(a: &[i16], b: &[i16], bit: u8, dst: &mut [i16]) {
    if (bit & 1) == 0 {
        g_zero_i16_finite(a, b, dst);
        return;
    }
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), dst.len());
    for ((&av, &bv), d) in a.iter().zip(b).zip(dst.iter_mut()) {
        debug_assert!(av.abs() <= I16_FINITE_MAX && bv.abs() <= I16_FINITE_MAX);
        *d = bv - av;
    }
}

/// Sentinel-aware `i16` `g` step; returns `Err(i)` if opposite infinities collide on `i`.
pub(crate) fn g_i16_sentinel(
    a: &[i16],
    b: &[i16],
    bits: &[u8],
    dst: &mut [i16],
) -> Result<(), usize> {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), bits.len());
    debug_assert_eq!(a.len(), dst.len());
    for (i, (((&av, &bv), &bit), d)) in a.iter().zip(b).zip(bits).zip(dst.iter_mut()).enumerate() {
        let mask = -i16::from(bit & 1);
        let a_signed = (av ^ mask).wrapping_sub(mask);
        let a_inf = a_signed == I16_POS_INF || a_signed == I16_NEG_INF;
        let b_inf = bv == I16_POS_INF || bv == I16_NEG_INF;
        *d = match (a_inf, b_inf) {
            (false, false) => (bv + a_signed).clamp(-I16_FINITE_MAX, I16_FINITE_MAX),
            (true, false) => a_signed,
            (false, true) => bv,
            (true, true) => {
                if a_signed != bv {
                    return Err(i);
                }
                a_signed
            }
        };
    }
    Ok(())
}

/// Exact widened Rate-0 cost for finite `i16` LLRs against `beta` (`0 | 1`).
#[inline]
#[must_use]
pub(crate) fn rate0_cost_i16_finite(llrs: &[i16], beta: &[u8]) -> u64 {
    debug_assert_eq!(llrs.len(), beta.len());
    let mut sum = 0u64;
    for (&v, &b) in llrs.iter().zip(beta) {
        let hard = v >> 15;
        let want = -i16::from(b & 1);
        let disagree = hard ^ want;
        let abs_v = (v ^ hard).wrapping_sub(hard);
        sum += u64::from((abs_v & disagree) as u16);
    }
    sum
}

/// Exact widened dual Repetition costs `(cost(beta0), cost(beta0 ^ 1))` for finite `i16` LLRs.
#[inline]
#[must_use]
pub(crate) fn rep_costs_i16_finite(llrs: &[i16], beta0: &[u8]) -> (u64, u64) {
    debug_assert_eq!(llrs.len(), beta0.len());
    let mut c0 = 0u64;
    let mut c1 = 0u64;
    for (&v, &b) in llrs.iter().zip(beta0) {
        let hard = u8::from(v < 0);
        let sa = v >> 15;
        let abs_v = u64::from(((v ^ sa).wrapping_sub(sa)) as u16);
        if hard != (b & 1) {
            c0 += abs_v;
        } else {
            c1 += abs_v;
        }
    }
    (c0, c1)
}

/// Exact widened dual Repetition costs for `beta0 == 0` over finite `i16` LLRs.
#[inline]
#[must_use]
pub(crate) fn rep_costs_i16_zero_beta0(llrs: &[i16]) -> (u64, u64) {
    let mut c0 = 0u64;
    let mut c1 = 0u64;
    for &v in llrs {
        let sa = v >> 15;
        let abs_v = u64::from(((v ^ sa).wrapping_sub(sa)) as u16);
        if v < 0 {
            c0 += abs_v;
        } else {
            c1 += abs_v;
        }
    }
    (c0, c1)
}

/// Fused all-zero left Rate-0 penalty on `f_min_sum(a, b)` and `g_zero(a, b)` for finite `i16` LLRs.
#[inline]
#[must_use]
pub(crate) fn rate0_zero_f_cost_and_g_zero_i16(a: &[i16], b: &[i16], g_dst: &mut [i16]) -> u64 {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), g_dst.len());
    let mut sum = 0u64;
    for ((&av, &bv), gd) in a.iter().zip(b).zip(g_dst.iter_mut()) {
        debug_assert!(av.abs() <= I16_FINITE_MAX && bv.abs() <= I16_FINITE_MAX);
        let sa = av >> 15;
        let sb = bv >> 15;
        let abs_a = (av ^ sa).wrapping_sub(sa);
        let abs_b = (bv ^ sb).wrapping_sub(sb);
        let m = abs_a.min(abs_b);
        let term = m & (sa ^ sb);
        sum += u64::from(term.cast_unsigned());
        *gd = bv + av;
    }
    sum
}

/// Write hard decisions (`1` iff `< 0`), compute XOR parity, and extract the
/// two smallest magnitudes (`min1 <= min2` counting multiplicity) plus `argmin`.
#[inline]
#[must_use]
pub(crate) fn hard_parity_min_i16(llrs: &[i16], hard_out: &mut [u8]) -> HardParityMinI16 {
    debug_assert_eq!(llrs.len(), hard_out.len());
    debug_assert!(!llrs.is_empty());
    let mut parity = 0u8;
    let mut min1 = i16::MAX;
    let mut min2 = i16::MAX;
    let mut index = 0usize;
    for (i, (&v, h)) in llrs.iter().zip(hard_out.iter_mut()).enumerate() {
        let bit = u8::from(v < 0);
        *h = bit;
        parity ^= bit;
        let sa = v >> 15;
        let mag = (v ^ sa).wrapping_sub(sa);
        if mag < min1 {
            min2 = min1;
            min1 = mag;
            index = i;
        } else if mag < min2 {
            min2 = mag;
        }
    }
    HardParityMinI16 {
        parity,
        min1,
        min2,
        index,
    }
}

/// Finite-only widened `i32` `g` step with `bits == 0` everywhere: `dst[i] = b[i] + a[i]`.
#[inline]
pub(crate) fn g_zero_i32_finite(a: &[i32], b: &[i32], dst: &mut [i32]) {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), dst.len());
    for ((&av, &bv), d) in a.iter().zip(b).zip(dst.iter_mut()) {
        debug_assert!(av.abs() <= I32_FINITE_MAX && bv.abs() <= I32_FINITE_MAX);
        *d = bv + av;
    }
}

/// Finite-only unclipped `f32` `g` step with `bits == 0` everywhere and `-0.0 -> +0.0` normalization.
#[inline]
pub(crate) fn g_zero_f32_finite(a: &[f32], b: &[f32], dst: &mut [f32]) {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), dst.len());
    for ((&av, &bv), d) in a.iter().zip(b).zip(dst.iter_mut()) {
        debug_assert!(av.is_finite() && bv.is_finite());
        let norm = (bv + av) + 0.0;
        *d = if norm.is_infinite() {
            norm.signum() * f32::MAX
        } else {
            norm
        };
    }
}

/// Fused all-zero left Rate-0 penalty on `f_min_sum(a, b)` and `g_zero(a, b)` for finite `i32` LLRs.
#[inline]
#[must_use]
pub(crate) fn rate0_zero_f_cost_and_g_zero_i32(a: &[i32], b: &[i32], g_dst: &mut [i32]) -> u64 {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), g_dst.len());
    let mut sum = 0u64;
    for ((&av, &bv), gd) in a.iter().zip(b).zip(g_dst.iter_mut()) {
        debug_assert!(av.abs() <= I32_FINITE_MAX && bv.abs() <= I32_FINITE_MAX);
        let sa = av >> 31;
        let sb = bv >> 31;
        let abs_a = (av ^ sa).wrapping_sub(sa);
        let abs_b = (bv ^ sb).wrapping_sub(sb);
        let m = abs_a.min(abs_b);
        let term = m & (sa ^ sb);
        sum += u64::from(term.cast_unsigned());
        *gd = bv + av;
    }
    sum
}

/// Fused all-zero left Rate-0 penalty on `f_min_sum(a, b)` and `g_zero(a, b)` for finite `f32` LLRs.
#[inline]
#[must_use]
pub(crate) fn rate0_zero_f_cost_and_g_zero_f32_acc(
    a: &[f32],
    b: &[f32],
    g_dst: &mut [f32],
    mut sum: f64,
) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), g_dst.len());
    for ((&av, &bv), gd) in a.iter().zip(b).zip(g_dst.iter_mut()) {
        debug_assert!(av.is_finite() && bv.is_finite());
        let abits = av.to_bits();
        let bbits = bv.to_bits();
        let abs_a = f32::from_bits(abits & 0x7fff_ffff);
        let abs_b = f32::from_bits(bbits & 0x7fff_ffff);
        let m = abs_a.min(abs_b);
        let diff_sign = if ((abits ^ bbits) & 0x8000_0000) != 0 {
            u32::MAX
        } else {
            0
        };
        let term = f32::from_bits(m.to_bits() & diff_sign);
        sum += f64::from(term);
        let norm = (bv + av) + 0.0;
        *gd = if norm.is_infinite() {
            norm.signum() * f32::MAX
        } else {
            norm
        };
    }
    sum
}

/// Fused all-zero left Rate-0 penalty on `f_min_sum(a, b)` and `g_zero(a, b)` for finite `f32` LLRs.
#[inline]
#[must_use]
pub(crate) fn rate0_zero_f_cost_and_g_zero_f32(a: &[f32], b: &[f32], g_dst: &mut [f32]) -> f64 {
    rate0_zero_f_cost_and_g_zero_f32_acc(a, b, g_dst, 0.0)
}

/// Ordered `f64` Rate-0 cost for finite `f32` LLRs continuing from `sum` (`K4` strict ascending fold).
#[inline]
#[must_use]
pub(crate) fn rate0_cost_f32_finite_acc(llrs: &[f32], beta: &[u8], mut sum: f64) -> f64 {
    debug_assert_eq!(llrs.len(), beta.len());
    for (&v, &b) in llrs.iter().zip(beta) {
        let disagree = u8::from(v < 0.0) ^ (b & 1);
        let mask = if disagree != 0 { 0x7fff_ffffu32 } else { 0u32 };
        sum += f64::from(f32::from_bits(v.to_bits() & mask));
    }
    sum
}

/// Ordered `f64` Rate-0 cost for finite `f32` LLRs (`K4` strict ascending fold).
#[inline]
#[must_use]
pub(crate) fn rate0_cost_f32_finite(llrs: &[f32], beta: &[u8]) -> f64 {
    rate0_cost_f32_finite_acc(llrs, beta, 0.0)
}

/// Ordered `f64` dual Repetition costs for finite `f32` LLRs continuing from `(c0, c1)` (`K4`).
#[inline]
#[must_use]
pub(crate) fn rep_costs_f32_finite_acc(
    llrs: &[f32],
    beta0: &[u8],
    mut c0: f64,
    mut c1: f64,
) -> (f64, f64) {
    debug_assert_eq!(llrs.len(), beta0.len());
    for (&v, &b) in llrs.iter().zip(beta0) {
        let abs_bits = v.to_bits() & 0x7fff_ffff;
        let disagree = u8::from(v < 0.0) ^ (b & 1);
        let m0 = if disagree != 0 { abs_bits } else { 0u32 };
        let m1 = abs_bits ^ m0;
        c0 += f64::from(f32::from_bits(m0));
        c1 += f64::from(f32::from_bits(m1));
    }
    (c0, c1)
}

/// Finite-only `f32` `Rep` (`beta0 == 0`) `g` step for bit `0` (`bv + av`) or `1` (`bv - av`).
#[inline]
pub(crate) fn g_rep_zero_f32_finite(a: &[f32], b: &[f32], bit: u8, dst: &mut [f32]) {
    if (bit & 1) == 0 {
        g_zero_f32_finite(a, b, dst);
        return;
    }
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), dst.len());
    for ((&av, &bv), d) in a.iter().zip(b).zip(dst.iter_mut()) {
        debug_assert!(av.is_finite() && bv.is_finite());
        let norm = (bv - av) + 0.0;
        *d = if norm.is_infinite() {
            norm.signum() * f32::MAX
        } else {
            norm
        };
    }
}

/// Finite-only `i32` `Rep` (`beta0 == 0`) `g` step for bit `0` (`bv + av`) or `1` (`bv - av`).
#[inline]
pub(crate) fn g_rep_zero_i32_finite(a: &[i32], b: &[i32], bit: u8, dst: &mut [i32]) {
    if (bit & 1) == 0 {
        g_zero_i32_finite(a, b, dst);
        return;
    }
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), dst.len());
    for ((&av, &bv), d) in a.iter().zip(b).zip(dst.iter_mut()) {
        debug_assert!(av.abs() <= I32_FINITE_MAX && bv.abs() <= I32_FINITE_MAX);
        *d = bv - av;
    }
}

/// Ordered `f64` dual Repetition costs for `beta0 == 0` continuing from `(c0, c1)` (`K4`).
#[inline]
#[must_use]
pub(crate) fn rep_costs_f32_zero_beta0_acc(llrs: &[f32], mut c0: f64, mut c1: f64) -> (f64, f64) {
    for &v in llrs {
        let abs_v = f64::from(f32::from_bits(v.to_bits() & 0x7fff_ffff));
        if v < 0.0 {
            c0 += abs_v;
        } else {
            c1 += abs_v;
        }
    }
    (c0, c1)
}

/// Exact widened dual Repetition costs for `beta0 == 0` over finite `i32` LLRs.
#[inline]
#[must_use]
pub(crate) fn rep_costs_i32_zero_beta0(llrs: &[i32]) -> (u64, u64) {
    let mut c0 = 0u64;
    let mut c1 = 0u64;
    for &v in llrs {
        let sa = v >> 31;
        let abs_v = u64::from(((v ^ sa).wrapping_sub(sa)) as u32);
        if v < 0 {
            c0 += abs_v;
        } else {
            c1 += abs_v;
        }
    }
    (c0, c1)
}

#[inline]
pub(super) fn insert_top_u64(top: &mut [u64], item: u64) {
    let mut pos = top.len() - 1;
    while pos > 0 && top[pos - 1] > item {
        top[pos] = top[pos - 1];
        pos -= 1;
    }
    top[pos] = item;
}

#[inline]
pub(super) fn extract_top_f32_scalar_tail(
    llrs: &[f32],
    hard_out: &mut [u8],
    base: usize,
    r: usize,
    top: &mut [u64; MAX_TOP_R],
    max_key: &mut u32,
    parity_bits: &mut u32,
) {
    for (rel, (&v, h)) in llrs.iter().zip(hard_out.iter_mut()).enumerate() {
        let bit = u8::from(v < 0.0);
        *h = bit;
        *parity_bits ^= u32::from(bit);
        let key = v.to_bits() & 0x7fff_ffff;
        if key < *max_key {
            let item = (u64::from(key) << 32) | ((base + rel) as u64);
            insert_top_u64(&mut top[..r], item);
            *max_key = (top[r - 1] >> 32) as u32;
        }
    }
}

#[inline]
pub(super) fn extract_top_i32_scalar_tail(
    llrs: &[i32],
    hard_out: &mut [u8],
    base: usize,
    r: usize,
    top: &mut [u64; MAX_TOP_R],
    max_key: &mut u32,
    parity_bits: &mut u32,
) {
    for (rel, (&v, h)) in llrs.iter().zip(hard_out.iter_mut()).enumerate() {
        let bit = u8::from(v < 0);
        *h = bit;
        *parity_bits ^= u32::from(bit);
        let key = v.unsigned_abs();
        if key < *max_key {
            let item = (u64::from(key) << 32) | ((base + rel) as u64);
            insert_top_u64(&mut top[..r], item);
            *max_key = (top[r - 1] >> 32) as u32;
        }
    }
}

#[inline]
pub(super) fn extract_top_i16_scalar_tail(
    llrs: &[i16],
    hard_out: &mut [u8],
    base: usize,
    r: usize,
    top: &mut [u64; MAX_TOP_R],
    max_key: &mut u32,
    parity_bits: &mut u32,
) {
    for (rel, (&v, h)) in llrs.iter().zip(hard_out.iter_mut()).enumerate() {
        let bit = u8::from(v < 0);
        *h = bit;
        *parity_bits ^= u32::from(bit);
        let key = u32::from(v.unsigned_abs());
        if key < *max_key {
            let item = (u64::from(key) << 32) | ((base + rel) as u64);
            insert_top_u64(&mut top[..r], item);
            *max_key = (top[r - 1] >> 32) as u32;
        }
    }
}

#[inline]
pub(crate) fn extract_top_f32_batch(
    src_stage: &[f32],
    src_offs: &[usize],
    m: usize,
    r: usize,
    hard_buf: &mut [u8],
    hard_parity_out: &mut [u8],
    mags_out: &mut [(f64, u32)],
) {
    debug_assert!((1..=MAX_TOP_R).contains(&r) && r <= m);
    for ((&so, hd), (hp, mo)) in src_offs
        .iter()
        .zip(hard_buf.chunks_exact_mut(m))
        .zip(hard_parity_out.iter_mut().zip(mags_out.chunks_exact_mut(r)))
    {
        let mut top = [u64::MAX; MAX_TOP_R];
        let mut max_key = u32::MAX;
        let mut parity_bits = 0u32;
        extract_top_f32_scalar_tail(
            &src_stage[so..so + m],
            hd,
            0,
            r,
            &mut top,
            &mut max_key,
            &mut parity_bits,
        );
        #[allow(clippy::cast_possible_truncation)]
        {
            *hp = (parity_bits.count_ones() & 1) as u8;
        }
        for (dst, &packed) in mo.iter_mut().zip(&top[..r]) {
            let key = (packed >> 32) as u32;
            #[allow(clippy::cast_possible_truncation)]
            let idx = packed as u32;
            *dst = (f64::from(f32::from_bits(key)), idx);
        }
    }
}

#[inline]
pub(crate) fn extract_top_i32_batch(
    src_stage: &[i32],
    src_offs: &[usize],
    m: usize,
    r: usize,
    hard_buf: &mut [u8],
    hard_parity_out: &mut [u8],
    mags_out: &mut [(u64, u32)],
) {
    debug_assert!((1..=MAX_TOP_R).contains(&r) && r <= m);
    for ((&so, hd), (hp, mo)) in src_offs
        .iter()
        .zip(hard_buf.chunks_exact_mut(m))
        .zip(hard_parity_out.iter_mut().zip(mags_out.chunks_exact_mut(r)))
    {
        let mut top = [u64::MAX; MAX_TOP_R];
        let mut max_key = u32::MAX;
        let mut parity_bits = 0u32;
        extract_top_i32_scalar_tail(
            &src_stage[so..so + m],
            hd,
            0,
            r,
            &mut top,
            &mut max_key,
            &mut parity_bits,
        );
        #[allow(clippy::cast_possible_truncation)]
        {
            *hp = (parity_bits.count_ones() & 1) as u8;
        }
        for (dst, &packed) in mo.iter_mut().zip(&top[..r]) {
            let key = (packed >> 32) as u32;
            #[allow(clippy::cast_possible_truncation)]
            let idx = packed as u32;
            *dst = (u64::from(key), idx);
        }
    }
}

#[inline]
pub(crate) fn extract_top_i16_batch(
    src_stage: &[i16],
    src_offs: &[usize],
    m: usize,
    r: usize,
    hard_buf: &mut [u8],
    hard_parity_out: &mut [u8],
    mags_out: &mut [(u64, u32)],
) {
    debug_assert!((1..=MAX_TOP_R).contains(&r) && r <= m);
    for ((&so, hd), (hp, mo)) in src_offs
        .iter()
        .zip(hard_buf.chunks_exact_mut(m))
        .zip(hard_parity_out.iter_mut().zip(mags_out.chunks_exact_mut(r)))
    {
        let mut top = [u64::MAX; MAX_TOP_R];
        let mut max_key = u32::MAX;
        let mut parity_bits = 0u32;
        extract_top_i16_scalar_tail(
            &src_stage[so..so + m],
            hd,
            0,
            r,
            &mut top,
            &mut max_key,
            &mut parity_bits,
        );
        #[allow(clippy::cast_possible_truncation)]
        {
            *hp = (parity_bits.count_ones() & 1) as u8;
        }
        for (dst, &packed) in mo.iter_mut().zip(&top[..r]) {
            let key = (packed >> 32) as u32;
            #[allow(clippy::cast_possible_truncation)]
            let idx = packed as u32;
            *dst = (u64::from(key), idx);
        }
    }
}

/// Ordered `f64` dual Repetition costs for finite `f32` LLRs (`K4` strict ascending fold).
#[inline]
#[must_use]
pub(crate) fn rep_costs_f32_finite(llrs: &[f32], beta0: &[u8]) -> (f64, f64) {
    rep_costs_f32_finite_acc(llrs, beta0, 0.0, 0.0)
}
