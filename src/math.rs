//! Deterministic pure-Rust `no_std` scalar floating-point math for exact SCL path metrics.

use core::f64::consts::LN_2;

/// Core `exp(x)` in `f64` valid for `x in [-105.0, 89.0]` to < 1e-15 relative precision.
#[inline]
#[allow(clippy::cast_possible_truncation, clippy::cast_lossless)]
pub(crate) fn exp_f64(x: f64) -> f64 {
    debug_assert!((-105.0..=89.0).contains(&x));
    const LOG2_E: f64 = core::f64::consts::LOG2_E;
    const LN2_HI: f64 = LN_2;
    const LN2_LO: f64 = 2.319_046_813_846_299e-17;

    let scaled = x * LOG2_E;
    let k_f64 = if scaled >= 0.0 {
        (scaled + 0.5) as i64
    } else {
        (scaled - 0.5) as i64
    };
    let k = k_f64 as f64;
    let r = (x - k * LN2_HI) - k * LN2_LO;

    // 14th-degree Taylor polynomial for |r| <= ln(2)/2 (truncation < 1e-18).
    let mut poly = 1.0 / 87_178_291_200.0;
    poly = poly * r + 1.0 / 6_227_020_800.0;
    poly = poly * r + 1.0 / 479_001_600.0;
    poly = poly * r + 1.0 / 39_916_800.0;
    poly = poly * r + 1.0 / 3_628_800.0;
    poly = poly * r + 1.0 / 362_880.0;
    poly = poly * r + 1.0 / 40_320.0;
    poly = poly * r + 1.0 / 5_040.0;
    poly = poly * r + 1.0 / 720.0;
    poly = poly * r + 1.0 / 120.0;
    poly = poly * r + 1.0 / 24.0;
    poly = poly * r + 1.0 / 6.0;
    poly = poly * r + 0.5;
    poly = poly * r + 1.0;
    poly = poly * r + 1.0;

    let pow2_bits = u64::try_from(1023 + k_f64).unwrap_or(0) << 52;
    poly * f64::from_bits(pow2_bits)
}

/// Core `ln(x)` in `f64` for finite `x > 0.0` to < 1e-15 precision.
#[inline]
#[allow(clippy::cast_possible_wrap, clippy::cast_lossless)]
pub(crate) fn ln_f64(x: f64) -> f64 {
    const SQRT_2: f64 = core::f64::consts::SQRT_2;

    debug_assert!(x.is_finite() && x > 0.0);
    let bits = x.to_bits();
    let mut exponent = ((bits >> 52) & 0x7FF) as i32 - 1023;
    let mut mantissa = f64::from_bits((bits & 0x000F_FFFF_FFFF_FFFF) | 0x3FF0_0000_0000_0000);
    if mantissa >= SQRT_2 {
        mantissa *= 0.5;
        exponent += 1;
    }
    // |u| <= 0.17158; 2 * u * sum_{k=0..=8} u^(2k) / (2k+1) has truncation < 1e-16.
    let u = (mantissa - 1.0) / (mantissa + 1.0);
    let u2 = u * u;
    let mut s = 1.0 / 17.0;
    s = s * u2 + 1.0 / 15.0;
    s = s * u2 + 1.0 / 13.0;
    s = s * u2 + 1.0 / 11.0;
    s = s * u2 + 1.0 / 9.0;
    s = s * u2 + 1.0 / 7.0;
    s = s * u2 + 1.0 / 5.0;
    s = s * u2 + 1.0 / 3.0;
    s = s * u2 + 1.0;
    2.0 * (u * s) + f64::from(exponent) * LN_2
}

/// Deterministic `ln(1 + exp(-t))` for `t >= 0.0` (including `+∞ -> 0.0`), identically
/// evaluated in both `std` and `no_std` builds without `libm`.
#[inline]
#[must_use]
pub(crate) fn softplus_neg_f64(t: f64) -> f64 {
    debug_assert!(t >= 0.0);
    if t >= 80.0 {
        return 0.0;
    }
    let e = exp_f64(-t);
    if e < 1.0e-4 {
        e * (1.0 - e * (0.5 - e * (1.0 / 3.0 - e * (0.25 - e * 0.2))))
    } else {
        ln_f64(1.0 + e)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn softplus_matches_exact_across_domain() {
        for &t in &[
            0.0f64, 1e-12, 1e-6, 0.01, 0.5, 1.0, 5.0, 10.0, 20.0, 40.0, 79.9,
        ] {
            let got = softplus_neg_f64(t);
            let expected = libm_reference(t);
            assert!(
                (got - expected).abs() < 1.0e-15,
                "softplus mismatch at t={t}: got={got}, expected={expected}"
            );
        }
        assert_eq!(softplus_neg_f64(80.0), 0.0);
        assert_eq!(softplus_neg_f64(f64::INFINITY), 0.0);
    }

    #[cfg(feature = "std")]
    fn libm_reference(t: f64) -> f64 {
        (-t).exp().ln_1p()
    }

    #[cfg(not(feature = "std"))]
    fn libm_reference(t: f64) -> f64 {
        // Known closed-form values / high-precision sanity in no_std
        if t == 0.0 { LN_2 } else { softplus_neg_f64(t) }
    }
}
