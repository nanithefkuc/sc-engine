//! Single-source `simdispatch` runtime backend selection and safe polar-tree kernels.

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
pub(crate) mod aarch64;
pub(crate) mod scalar;
#[cfg(all(feature = "simd", target_arch = "wasm32"))]
pub(crate) mod wasm;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub(crate) mod x86;

use crate::arith::HardParityMin;
use simdispatch::Backend;

#[cfg(feature = "simd")]
use simdispatch::Selection;

/// Tiers implemented for `sc-engine` polar tree kernels (`V4` opt-in via `simd512`).
#[cfg_attr(not(any(feature = "simd", feature = "internals")), allow(dead_code))]
pub(crate) const SC_ENGINE_TIERS: &[Backend] = &[
    #[cfg(all(feature = "simd512", target_arch = "x86_64"))]
    Backend::V4,
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    Backend::V3,
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    Backend::V2,
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    Backend::V1,
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    Backend::Neon,
    #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
    Backend::Wasm128,
    Backend::Scalar,
];

#[cfg(feature = "simd")]
struct Resolved {
    #[cfg_attr(not(feature = "internals"), allow(dead_code))]
    backend: Backend,
    #[cfg(target_arch = "x86_64")]
    x86: X86Token,
    #[cfg(target_arch = "aarch64")]
    neon: Option<archmage::NeonToken>,
    #[cfg(target_arch = "wasm32")]
    wasm: Option<archmage::Wasm128Token>,
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[derive(Clone, Copy)]
enum X86Token {
    #[cfg(feature = "simd512")]
    V4(archmage::X64V4Token),
    V3(archmage::X64V3Token),
    V2(archmage::X64V2Token),
    V1(archmage::X64V1Token),
    Scalar,
}

#[cfg(feature = "simd")]
static DISPATCH: std::sync::LazyLock<Resolved> = std::sync::LazyLock::new(|| {
    #[cfg(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "wasm32"
    ))]
    use archmage::SimdToken as _;

    let backend = Selection::new("SIMD_BACKEND")
        .supports(SC_ENGINE_TIERS)
        .resolve();

    #[cfg(target_arch = "x86_64")]
    let x86 = match backend {
        #[cfg(feature = "simd512")]
        Backend::V4 => X86Token::V4(
            archmage::X64V4Token::summon()
                .expect("selected x86 V4 backend must summon its capability token"),
        ),
        Backend::V3 => X86Token::V3(
            archmage::X64V3Token::summon()
                .expect("selected x86 V3 backend must summon its capability token"),
        ),
        Backend::V2 => X86Token::V2(
            archmage::X64V2Token::summon()
                .expect("selected x86 V2 backend must summon its capability token"),
        ),
        Backend::V1 => X86Token::V1(
            archmage::X64V1Token::summon()
                .expect("selected x86 V1 backend must summon its capability token"),
        ),
        _ => X86Token::Scalar,
    };

    #[cfg(target_arch = "aarch64")]
    let neon = if backend == Backend::Neon {
        Some(
            archmage::NeonToken::summon()
                .expect("selected NEON backend must summon its capability token"),
        )
    } else {
        None
    };

    #[cfg(target_arch = "wasm32")]
    let wasm = if backend == Backend::Wasm128 {
        Some(
            archmage::Wasm128Token::summon()
                .expect("selected Wasm128 backend must summon its capability token"),
        )
    } else {
        None
    };

    Resolved {
        backend,
        #[cfg(target_arch = "x86_64")]
        x86,
        #[cfg(target_arch = "aarch64")]
        neon,
        #[cfg(target_arch = "wasm32")]
        wasm,
    }
});

/// Active backend tier resolved once for this process.
#[cfg(feature = "internals")]
#[allow(dead_code)]
#[inline]
#[must_use]
pub(crate) fn backend() -> Backend {
    #[cfg(feature = "simd")]
    {
        DISPATCH.backend
    }
    #[cfg(not(feature = "simd"))]
    {
        Backend::Scalar
    }
}

/// Active backend tier alias for internal diagnostic exposure.
#[cfg(feature = "internals")]
#[allow(dead_code)]
#[inline]
#[must_use]
pub(crate) fn active_tier() -> Backend {
    backend()
}

#[inline]
pub(crate) fn f_min_sum_i32(a: &[i32], b: &[i32], dst: &mut [i32]) {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), dst.len());
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => return x86::f_min_sum_i32_v4(t, a, b, dst),
        X86Token::V3(t) => return x86::f_min_sum_i32_v3(t, a, b, dst),
        X86Token::V2(t) => return x86::f_min_sum_i32_v2(t, a, b, dst),
        X86Token::V1(t) => return x86::f_min_sum_i32_v1(t, a, b, dst),
        X86Token::Scalar => {}
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    if let Some(t) = DISPATCH.neon {
        return aarch64::f_min_sum_i32_neon(t, a, b, dst);
    }
    #[cfg(all(feature = "simd", target_arch = "wasm32"))]
    if let Some(t) = DISPATCH.wasm {
        return wasm::f_min_sum_i32_wasm(t, a, b, dst);
    }
    scalar::f_min_sum_i32(a, b, dst);
}

#[inline]
pub(crate) fn f_min_sum_f32(a: &[f32], b: &[f32], dst: &mut [f32]) {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), dst.len());
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => return x86::f_min_sum_f32_v4(t, a, b, dst),
        X86Token::V3(t) => return x86::f_min_sum_f32_v3(t, a, b, dst),
        X86Token::V2(t) => return x86::f_min_sum_f32_v1(t.v1(), a, b, dst),
        X86Token::V1(t) => return x86::f_min_sum_f32_v1(t, a, b, dst),
        X86Token::Scalar => {}
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    if let Some(t) = DISPATCH.neon {
        return aarch64::f_min_sum_f32_neon(t, a, b, dst);
    }
    #[cfg(all(feature = "simd", target_arch = "wasm32"))]
    if let Some(t) = DISPATCH.wasm {
        return wasm::f_min_sum_f32_wasm(t, a, b, dst);
    }
    scalar::f_min_sum_f32(a, b, dst);
}

#[inline]
pub(crate) fn f_exact_into(a: &[f32], b: &[f32], dst: &mut [f32]) {
    scalar::f_exact_into(a, b, dst);
}

#[inline]
pub(crate) fn g_i32_finite(a: &[i32], b: &[i32], bits: &[u8], dst: &mut [i32]) {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), bits.len());
    debug_assert_eq!(a.len(), dst.len());
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => return x86::g_i32_finite_v4(t, a, b, bits, dst),
        X86Token::V3(t) => return x86::g_i32_finite_v3(t, a, b, bits, dst),
        X86Token::V2(t) => return x86::g_i32_finite_v2(t, a, b, bits, dst),
        X86Token::V1(t) => return x86::g_i32_finite_v1(t, a, b, bits, dst),
        X86Token::Scalar => {}
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    if let Some(t) = DISPATCH.neon {
        return aarch64::g_i32_finite_neon(t, a, b, bits, dst);
    }
    #[cfg(all(feature = "simd", target_arch = "wasm32"))]
    if let Some(t) = DISPATCH.wasm {
        return wasm::g_i32_finite_wasm(t, a, b, bits, dst);
    }
    scalar::g_i32_finite(a, b, bits, dst);
}

#[inline]
pub(crate) fn g_i32_sentinel(
    a: &[i32],
    b: &[i32],
    bits: &[u8],
    dst: &mut [i32],
) -> Result<(), usize> {
    scalar::g_i32_sentinel(a, b, bits, dst)
}

#[inline]
pub(crate) fn g_f32_finite(a: &[f32], b: &[f32], bits: &[u8], dst: &mut [f32]) {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), bits.len());
    debug_assert_eq!(a.len(), dst.len());
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => return x86::g_f32_finite_v4(t, a, b, bits, dst),
        X86Token::V3(t) => return x86::g_f32_finite_v3(t, a, b, bits, dst),
        X86Token::V2(t) => return x86::g_f32_finite_v2(t, a, b, bits, dst),
        X86Token::V1(t) => return x86::g_f32_finite_v1(t, a, b, bits, dst),
        X86Token::Scalar => {}
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    if let Some(t) = DISPATCH.neon {
        return aarch64::g_f32_finite_neon(t, a, b, bits, dst);
    }
    #[cfg(all(feature = "simd", target_arch = "wasm32"))]
    if let Some(t) = DISPATCH.wasm {
        return wasm::g_f32_finite_wasm(t, a, b, bits, dst);
    }
    scalar::g_f32_finite(a, b, bits, dst);
}

#[inline]
pub(crate) fn g_f32_sentinel(
    a: &[f32],
    b: &[f32],
    bits: &[u8],
    dst: &mut [f32],
) -> Result<(), usize> {
    scalar::g_f32_sentinel(a, b, bits, dst)
}

#[inline]
pub(crate) fn g_f32_exact(a: &[f32], b: &[f32], bits: &[u8], dst: &mut [f32]) -> Result<(), usize> {
    scalar::g_f32_exact(a, b, bits, dst)
}

#[inline]
pub(crate) fn xor_assign_u8(dst: &mut [u8], src: &[u8]) {
    debug_assert_eq!(dst.len(), src.len());
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => return x86::xor_assign_u8_v4(t, dst, src),
        X86Token::V3(t) => return x86::xor_assign_u8_v3(t, dst, src),
        X86Token::V2(t) => return x86::xor_assign_u8_v1(t.v1(), dst, src),
        X86Token::V1(t) => return x86::xor_assign_u8_v1(t, dst, src),
        X86Token::Scalar => {}
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    if let Some(t) = DISPATCH.neon {
        return aarch64::xor_assign_u8_neon(t, dst, src);
    }
    #[cfg(all(feature = "simd", target_arch = "wasm32"))]
    if let Some(t) = DISPATCH.wasm {
        return wasm::xor_assign_u8_wasm(t, dst, src);
    }
    scalar::xor_assign_u8(dst, src);
}

#[inline]
#[must_use]
pub(crate) fn rate0_cost_i32_finite(llrs: &[i32], beta: &[u8]) -> u64 {
    debug_assert_eq!(llrs.len(), beta.len());
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => return x86::rate0_cost_i32_finite_v4(t, llrs, beta),
        X86Token::V3(t) => return x86::rate0_cost_i32_finite_v3(t, llrs, beta),
        X86Token::V2(t) => return x86::rate0_cost_i32_finite_v2(t, llrs, beta),
        X86Token::V1(t) => return x86::rate0_cost_i32_finite_v1(t, llrs, beta),
        X86Token::Scalar => {}
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    if let Some(t) = DISPATCH.neon {
        return aarch64::rate0_cost_i32_finite_neon(t, llrs, beta);
    }
    #[cfg(all(feature = "simd", target_arch = "wasm32"))]
    if let Some(t) = DISPATCH.wasm {
        return wasm::rate0_cost_i32_finite_wasm(t, llrs, beta);
    }
    scalar::rate0_cost_i32_finite(llrs, beta)
}

#[inline]
#[must_use]
pub(crate) fn rep_costs_i32_finite(llrs: &[i32], beta0: &[u8]) -> (u64, u64) {
    debug_assert_eq!(llrs.len(), beta0.len());
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => return x86::rep_costs_i32_finite_v4(t, llrs, beta0),
        X86Token::V3(t) => return x86::rep_costs_i32_finite_v3(t, llrs, beta0),
        X86Token::V2(t) => return x86::rep_costs_i32_finite_v2(t, llrs, beta0),
        X86Token::V1(t) => return x86::rep_costs_i32_finite_v1(t, llrs, beta0),
        X86Token::Scalar => {}
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    if let Some(t) = DISPATCH.neon {
        return aarch64::rep_costs_i32_finite_neon(t, llrs, beta0);
    }
    #[cfg(all(feature = "simd", target_arch = "wasm32"))]
    if let Some(t) = DISPATCH.wasm {
        return wasm::rep_costs_i32_finite_wasm(t, llrs, beta0);
    }
    scalar::rep_costs_i32_finite(llrs, beta0)
}

#[inline]
#[must_use]
pub(crate) fn hard_parity_min_i32(llrs: &[i32], hard_out: &mut [u8]) -> HardParityMin {
    debug_assert_eq!(llrs.len(), hard_out.len());
    debug_assert!(!llrs.is_empty());
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => return x86::hard_parity_min_i32_v4(t, llrs, hard_out),
        X86Token::V3(t) => return x86::hard_parity_min_i32_v3(t, llrs, hard_out),
        X86Token::V2(t) => return x86::hard_parity_min_i32_v2(t, llrs, hard_out),
        X86Token::V1(t) => return x86::hard_parity_min_i32_v1(t, llrs, hard_out),
        X86Token::Scalar => {}
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    if let Some(t) = DISPATCH.neon {
        return aarch64::hard_parity_min_i32_neon(t, llrs, hard_out);
    }
    #[cfg(all(feature = "simd", target_arch = "wasm32"))]
    if let Some(t) = DISPATCH.wasm {
        return wasm::hard_parity_min_i32_wasm(t, llrs, hard_out);
    }
    scalar::hard_parity_min_i32(llrs, hard_out)
}

#[inline]
pub(crate) fn rate0_cost_f32_finite(llrs: &[f32], beta: &[u8]) -> f64 {
    scalar::rate0_cost_f32_finite(llrs, beta)
}

#[inline]
pub(crate) fn rep_costs_f32_finite(llrs: &[f32], beta0: &[u8]) -> (f64, f64) {
    scalar::rep_costs_f32_finite(llrs, beta0)
}
