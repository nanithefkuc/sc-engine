//! Portable scalar reference implementations for every polar-tree kernel.

use crate::arith::{HardParityMin, I32_FINITE_MAX, I32_NEG_INF, I32_POS_INF};
use softmetric::ops::{boxplus_exact, combine};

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

/// Ordered `f64` Rate-0 cost for finite `f32` LLRs (`K4` strict ascending fold).
#[inline]
#[must_use]
pub(crate) fn rate0_cost_f32_finite(llrs: &[f32], beta: &[u8]) -> f64 {
    debug_assert_eq!(llrs.len(), beta.len());
    let mut sum = 0.0f64;
    for (&v, &b) in llrs.iter().zip(beta) {
        let hard = u8::from(v < 0.0);
        if hard != (b & 1) {
            sum += f64::from(v.abs());
        }
    }
    sum
}

/// Ordered `f64` dual Repetition costs for finite `f32` LLRs (`K4` strict ascending fold).
#[inline]
#[must_use]
pub(crate) fn rep_costs_f32_finite(llrs: &[f32], beta0: &[u8]) -> (f64, f64) {
    debug_assert_eq!(llrs.len(), beta0.len());
    let mut c0 = 0.0f64;
    let mut c1 = 0.0f64;
    for (&v, &b) in llrs.iter().zip(beta0) {
        let hard = u8::from(v < 0.0);
        if hard != (b & 1) {
            c0 += f64::from(v.abs());
        } else {
            c1 += f64::from(v.abs());
        }
    }
    (c0, c1)
}
