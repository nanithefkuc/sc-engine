//! Single-source `simdispatch` runtime backend selection and safe polar-tree kernels.

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
pub(crate) mod aarch64;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub(crate) mod sc_soa;
pub(crate) mod scalar;
#[cfg(all(feature = "simd", target_arch = "wasm32"))]
pub(crate) mod wasm;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub(crate) mod x86;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub(crate) mod x86_ext;

use crate::arith::{HardParityMin, HardParityMinF32, HardParityMinI16};
#[cfg(test)]
use scalar::MAX_TOP_R;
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
pub(crate) enum X86Token {
    #[cfg(feature = "simd512")]
    V4(archmage::X64V4Token),
    V3(archmage::X64V3Token),
    V2(archmage::X64V2Token),
    V1(archmage::X64V1Token),
    Scalar,
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[inline]
pub(crate) fn x86_token() -> X86Token {
    DISPATCH.x86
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

#[cfg_attr(not(feature = "internals"), allow(dead_code))]
#[inline]
pub(crate) fn f_min_sum_i32(a: &[i32], b: &[i32], dst: &mut [i32]) {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), dst.len());
    if a.len() < 4 {
        return scalar::f_min_sum_i32(a, b, dst);
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) if a.len() >= 16 => return x86::f_min_sum_i32_v4(t, a, b, dst),
        #[cfg(feature = "simd512")]
        X86Token::V4(t) if a.len() >= 8 => return x86::f_min_sum_i32_v3(t.v3(), a, b, dst),
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => return x86::f_min_sum_i32_v2(t.v2(), a, b, dst),
        X86Token::V3(t) if a.len() >= 8 => return x86::f_min_sum_i32_v3(t, a, b, dst),
        X86Token::V3(t) => return x86::f_min_sum_i32_v2(t.v2(), a, b, dst),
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

#[cfg_attr(not(feature = "internals"), allow(dead_code))]
#[inline]
pub(crate) fn f_min_sum_f32(a: &[f32], b: &[f32], dst: &mut [f32]) {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), dst.len());
    if a.len() < 4 {
        return scalar::f_min_sum_f32(a, b, dst);
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) if a.len() >= 16 => return x86::f_min_sum_f32_v4(t, a, b, dst),
        #[cfg(feature = "simd512")]
        X86Token::V4(t) if a.len() >= 8 => return x86::f_min_sum_f32_v3(t.v3(), a, b, dst),
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => return x86::f_min_sum_f32_v1(t.v1(), a, b, dst),
        X86Token::V3(t) if a.len() >= 8 => return x86::f_min_sum_f32_v3(t, a, b, dst),
        X86Token::V3(t) => return x86::f_min_sum_f32_v1(t.v1(), a, b, dst),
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

#[cfg_attr(not(any(feature = "internals", test)), allow(dead_code))]
#[inline]
pub(crate) fn f_exact_into(a: &[f32], b: &[f32], dst: &mut [f32]) {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), dst.len());
    if a.len() < 4 {
        return scalar::f_exact_into(a, b, dst);
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) if a.len() >= 8 => return x86_ext::f_exact_into_v4(t, a, b, dst),
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => return x86_ext::f_exact_into_v3(t.v3(), a, b, dst),
        X86Token::V3(t) => return x86_ext::f_exact_into_v3(t, a, b, dst),
        _ => {}
    }
    scalar::f_exact_into(a, b, dst);
}

#[cfg_attr(not(feature = "internals"), allow(dead_code))]
#[inline]
pub(crate) fn g_i32_finite(a: &[i32], b: &[i32], bits: &[u8], dst: &mut [i32]) {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), bits.len());
    debug_assert_eq!(a.len(), dst.len());
    if a.len() < 4 {
        return scalar::g_i32_finite(a, b, bits, dst);
    }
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

#[cfg_attr(not(feature = "internals"), allow(dead_code))]
#[inline]
pub(crate) fn g_i32_sentinel(
    a: &[i32],
    b: &[i32],
    bits: &[u8],
    dst: &mut [i32],
) -> Result<(), usize> {
    scalar::g_i32_sentinel(a, b, bits, dst)
}

#[cfg_attr(not(feature = "internals"), allow(dead_code))]
#[inline]
pub(crate) fn g_f32_finite(a: &[f32], b: &[f32], bits: &[u8], dst: &mut [f32]) {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), bits.len());
    debug_assert_eq!(a.len(), dst.len());
    if a.len() < 4 {
        return scalar::g_f32_finite(a, b, bits, dst);
    }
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

#[cfg_attr(not(feature = "internals"), allow(dead_code))]
#[inline]
pub(crate) fn g_f32_sentinel(
    a: &[f32],
    b: &[f32],
    bits: &[u8],
    dst: &mut [f32],
) -> Result<(), usize> {
    scalar::g_f32_sentinel(a, b, bits, dst)
}

#[cfg_attr(not(any(feature = "internals", test)), allow(dead_code))]
#[inline]
pub(crate) fn g_f32_exact(a: &[f32], b: &[f32], bits: &[u8], dst: &mut [f32]) -> Result<(), usize> {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), bits.len());
    debug_assert_eq!(a.len(), dst.len());
    if a.len() < 4 {
        return scalar::g_f32_exact(a, b, bits, dst);
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) if a.len() >= 16 => return x86_ext::g_f32_exact_v4(t, a, b, bits, dst),
        #[cfg(feature = "simd512")]
        X86Token::V4(t) if a.len() >= 8 => {
            return x86_ext::g_f32_exact_v3(t.v3(), a, b, bits, dst);
        }
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => return x86_ext::g_f32_exact_v1(t.v1(), a, b, bits, dst),
        X86Token::V3(t) if a.len() >= 8 => return x86_ext::g_f32_exact_v3(t, a, b, bits, dst),
        X86Token::V3(t) => return x86_ext::g_f32_exact_v1(t.v1(), a, b, bits, dst),
        X86Token::V2(t) => return x86_ext::g_f32_exact_v1(t.v1(), a, b, bits, dst),
        X86Token::V1(t) => return x86_ext::g_f32_exact_v1(t, a, b, bits, dst),
        X86Token::Scalar => {}
    }
    scalar::g_f32_exact(a, b, bits, dst)
}

#[inline]
pub(crate) fn xor_assign_u8(dst: &mut [u8], src: &[u8]) {
    debug_assert_eq!(dst.len(), src.len());
    if dst.len() < 16 {
        return scalar::xor_assign_u8(dst, src);
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) if dst.len() >= 64 => return x86::xor_assign_u8_v4(t, dst, src),
        #[cfg(feature = "simd512")]
        X86Token::V4(t) if dst.len() >= 32 => return x86::xor_assign_u8_v3(t.v3(), dst, src),
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => return x86::xor_assign_u8_v1(t.v1(), dst, src),
        X86Token::V3(t) if dst.len() >= 32 => return x86::xor_assign_u8_v3(t, dst, src),
        X86Token::V3(t) => return x86::xor_assign_u8_v1(t.v1(), dst, src),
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

#[cfg_attr(not(feature = "internals"), allow(dead_code))]
#[inline]
#[must_use]
pub(crate) fn rate0_cost_i32_finite(llrs: &[i32], beta: &[u8]) -> u64 {
    debug_assert_eq!(llrs.len(), beta.len());
    if llrs.len() < 4 {
        return scalar::rate0_cost_i32_finite(llrs, beta);
    }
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

#[cfg_attr(not(feature = "internals"), allow(dead_code))]
#[inline]
#[must_use]
pub(crate) fn rep_costs_i32_finite(llrs: &[i32], beta0: &[u8]) -> (u64, u64) {
    debug_assert_eq!(llrs.len(), beta0.len());
    if llrs.len() < 4 {
        return scalar::rep_costs_i32_finite(llrs, beta0);
    }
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

#[cfg_attr(not(feature = "internals"), allow(dead_code))]
#[inline]
#[must_use]
pub(crate) fn hard_parity_min_i32(llrs: &[i32], hard_out: &mut [u8]) -> HardParityMin {
    debug_assert_eq!(llrs.len(), hard_out.len());
    debug_assert!(!llrs.is_empty());
    if llrs.len() < 4 {
        return scalar::hard_parity_min_i32(llrs, hard_out);
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) if llrs.len() >= 16 => {
            return x86::hard_parity_min_i32_v4(t, llrs, hard_out);
        }
        #[cfg(feature = "simd512")]
        X86Token::V4(t) if llrs.len() >= 8 => {
            return x86::hard_parity_min_i32_v3(t.v3(), llrs, hard_out);
        }
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => return x86::hard_parity_min_i32_v2(t.v2(), llrs, hard_out),
        X86Token::V3(t) if llrs.len() >= 8 => {
            return x86::hard_parity_min_i32_v3(t, llrs, hard_out);
        }
        X86Token::V3(t) => return x86::hard_parity_min_i32_v2(t.v2(), llrs, hard_out),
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
#[must_use]
#[allow(dead_code)]
pub(crate) fn hard_parity_min_f32(llrs: &[f32], hard_out: &mut [u8]) -> HardParityMinF32 {
    debug_assert_eq!(llrs.len(), hard_out.len());
    debug_assert!(!llrs.is_empty());
    if llrs.len() < 4 {
        return scalar::hard_parity_min_f32(llrs, hard_out);
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) if llrs.len() >= 16 => {
            return x86_ext::hard_parity_min_f32_v4(t, llrs, hard_out);
        }
        #[cfg(feature = "simd512")]
        X86Token::V4(t) if llrs.len() >= 8 => {
            return x86_ext::hard_parity_min_f32_v3(t.v3(), llrs, hard_out);
        }
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => return x86_ext::hard_parity_min_f32_v1(t.v1(), llrs, hard_out),
        X86Token::V3(t) if llrs.len() >= 8 => {
            return x86_ext::hard_parity_min_f32_v3(t, llrs, hard_out);
        }
        X86Token::V3(t) => return x86_ext::hard_parity_min_f32_v1(t.v1(), llrs, hard_out),
        X86Token::V2(t) => return x86_ext::hard_parity_min_f32_v1(t.v1(), llrs, hard_out),
        X86Token::V1(t) => return x86_ext::hard_parity_min_f32_v1(t, llrs, hard_out),
        X86Token::Scalar => {}
    }
    scalar::hard_parity_min_f32(llrs, hard_out)
}

/// Baseline-ABI frame-hoisted SIMD dispatch modules (`sc-engine#4`).
///
/// Tree recursion in `sc::exec` and `scl::exec` stays in baseline x86_64 code so LLVM never
/// emits `vzeroupper` around `memcpy`, `memset`, `polar_transform_validated`, or recursive
/// self-calls. A zero-sized capability token is resolved once per frame and forwarded only to
/// `#[archmage::attune(wrap)]` leaf kernels above the guarded vector-width thresholds.
pub(crate) mod ops_scalar {
    use super::*;

    #[inline]
    pub(crate) fn f_min_sum_i16(_t: (), a: &[i16], b: &[i16], dst: &mut [i16]) {
        scalar::f_min_sum_i16(a, b, dst);
    }
    #[inline]
    pub(crate) fn g_i16_finite(_t: (), a: &[i16], b: &[i16], bits: &[u8], dst: &mut [i16]) {
        scalar::g_i16_finite(a, b, bits, dst);
    }
    #[inline]
    pub(crate) fn g_zero_i16_finite(_t: (), a: &[i16], b: &[i16], dst: &mut [i16]) {
        scalar::g_zero_i16_finite(a, b, dst);
    }
    #[inline]
    pub(crate) fn rate0_cost_i16_finite(_t: (), llrs: &[i16], beta: &[u8]) -> u64 {
        scalar::rate0_cost_i16_finite(llrs, beta)
    }
    #[inline]
    pub(crate) fn rep_costs_i16_finite(_t: (), llrs: &[i16], beta0: &[u8]) -> (u64, u64) {
        scalar::rep_costs_i16_finite(llrs, beta0)
    }
    #[inline]
    pub(crate) fn rep_costs_i16_zero_beta0(_t: (), llrs: &[i16]) -> (u64, u64) {
        scalar::rep_costs_i16_zero_beta0(llrs)
    }
    #[inline]
    pub(crate) fn rate0_zero_f_cost_and_g_zero_i16(
        _t: (),
        a: &[i16],
        b: &[i16],
        g_dst: &mut [i16],
    ) -> u64 {
        scalar::rate0_zero_f_cost_and_g_zero_i16(a, b, g_dst)
    }
    #[inline]
    pub(crate) fn hard_parity_min_i16(
        _t: (),
        llrs: &[i16],
        hard_out: &mut [u8],
    ) -> HardParityMinI16 {
        scalar::hard_parity_min_i16(llrs, hard_out)
    }
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn extract_top_i16_batch(
        _t: (),
        s: &[i16],
        so: &[usize],
        m: usize,
        r: usize,
        hb: &mut [u8],
        hp: &mut [u8],
        mo: &mut [(u64, u32)],
    ) {
        scalar::extract_top_i16_batch(s, so, m, r, hb, hp, mo);
    }

    #[inline]
    pub(crate) fn f_min_sum_i32(_t: (), a: &[i32], b: &[i32], dst: &mut [i32]) {
        scalar::f_min_sum_i32(a, b, dst);
    }
    #[inline]
    pub(crate) fn g_i32_finite(_t: (), a: &[i32], b: &[i32], bits: &[u8], dst: &mut [i32]) {
        scalar::g_i32_finite(a, b, bits, dst);
    }
    #[inline]
    pub(crate) fn g_zero_i32_finite(_t: (), a: &[i32], b: &[i32], dst: &mut [i32]) {
        scalar::g_zero_i32_finite(a, b, dst);
    }
    #[inline]
    pub(crate) fn rate0_cost_i32_finite(_t: (), llrs: &[i32], beta: &[u8]) -> u64 {
        scalar::rate0_cost_i32_finite(llrs, beta)
    }
    #[inline]
    pub(crate) fn rep_costs_i32_finite(_t: (), llrs: &[i32], beta0: &[u8]) -> (u64, u64) {
        scalar::rep_costs_i32_finite(llrs, beta0)
    }
    #[inline]
    pub(crate) fn rep_costs_i32_zero_beta0(_t: (), llrs: &[i32]) -> (u64, u64) {
        scalar::rep_costs_i32_zero_beta0(llrs)
    }
    #[inline]
    pub(crate) fn rate0_zero_f_cost_and_g_zero_i32(
        _t: (),
        a: &[i32],
        b: &[i32],
        g_dst: &mut [i32],
    ) -> u64 {
        scalar::rate0_zero_f_cost_and_g_zero_i32(a, b, g_dst)
    }
    #[inline]
    pub(crate) fn hard_parity_min_i32(_t: (), llrs: &[i32], hard_out: &mut [u8]) -> HardParityMin {
        scalar::hard_parity_min_i32(llrs, hard_out)
    }
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn extract_top_i32_batch(
        _t: (),
        s: &[i32],
        so: &[usize],
        m: usize,
        r: usize,
        hb: &mut [u8],
        hp: &mut [u8],
        mo: &mut [(u64, u32)],
    ) {
        scalar::extract_top_i32_batch(s, so, m, r, hb, hp, mo);
    }

    #[inline]
    pub(crate) fn f_min_sum_f32(_t: (), a: &[f32], b: &[f32], dst: &mut [f32]) {
        scalar::f_min_sum_f32(a, b, dst);
    }
    #[inline]
    pub(crate) fn f_exact_into(_t: (), a: &[f32], b: &[f32], dst: &mut [f32]) {
        scalar::f_exact_into(a, b, dst);
    }
    #[inline]
    pub(crate) fn g_f32_finite(_t: (), a: &[f32], b: &[f32], bits: &[u8], dst: &mut [f32]) {
        scalar::g_f32_finite(a, b, bits, dst);
    }
    #[inline]
    pub(crate) fn g_zero_f32_finite(_t: (), a: &[f32], b: &[f32], dst: &mut [f32]) {
        scalar::g_zero_f32_finite(a, b, dst);
    }
    #[inline]
    pub(crate) fn g_f32_exact(
        _t: (),
        a: &[f32],
        b: &[f32],
        bits: &[u8],
        dst: &mut [f32],
    ) -> Result<(), usize> {
        scalar::g_f32_exact(a, b, bits, dst)
    }
    #[inline]
    pub(crate) fn rate0_cost_f32_finite(_t: (), llrs: &[f32], beta: &[u8]) -> f64 {
        scalar::rate0_cost_f32_finite(llrs, beta)
    }
    #[inline]
    pub(crate) fn rep_costs_f32_finite(_t: (), llrs: &[f32], beta0: &[u8]) -> (f64, f64) {
        scalar::rep_costs_f32_finite(llrs, beta0)
    }
    #[inline]
    pub(crate) fn rep_costs_f32_zero_beta0(_t: (), llrs: &[f32]) -> (f64, f64) {
        scalar::rep_costs_f32_zero_beta0_acc(llrs, 0.0, 0.0)
    }
    #[inline]
    pub(crate) fn rate0_zero_f_cost_and_g_zero_f32(
        _t: (),
        a: &[f32],
        b: &[f32],
        g_dst: &mut [f32],
    ) -> f64 {
        scalar::rate0_zero_f_cost_and_g_zero_f32(a, b, g_dst)
    }
    #[inline]
    pub(crate) fn hard_parity_min_f32(
        _t: (),
        llrs: &[f32],
        hard_out: &mut [u8],
    ) -> HardParityMinF32 {
        scalar::hard_parity_min_f32(llrs, hard_out)
    }
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn extract_top_f32_batch(
        _t: (),
        s: &[f32],
        so: &[usize],
        m: usize,
        r: usize,
        hb: &mut [u8],
        hp: &mut [u8],
        mo: &mut [(f64, u32)],
    ) {
        scalar::extract_top_f32_batch(s, so, m, r, hb, hp, mo);
    }

    #[inline]
    pub(crate) fn xor_assign_u8(_t: (), dst: &mut [u8], src: &[u8]) {
        scalar::xor_assign_u8(dst, src);
    }

    #[inline]
    pub(crate) fn f_min_sum_i16_batch(
        _t: (),
        s: &[i16],
        d: &mut [i16],
        so: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        for (&i, &o) in so.iter().zip(doff) {
            let (a, b) = s[i..i + len * 2].split_at(len);
            scalar::f_min_sum_i16(a, b, &mut d[o..o + len]);
        }
    }
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn g_i16_finite_batch(
        _t: (),
        s: &[i16],
        bt: &[u8],
        d: &mut [i16],
        so: &[usize],
        bo: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        for ((&i, &bi), &o) in so.iter().zip(bo).zip(doff) {
            let (a, b) = s[i..i + len * 2].split_at(len);
            scalar::g_i16_finite(a, b, &bt[bi..bi + len], &mut d[o..o + len]);
        }
    }
    #[inline]
    pub(crate) fn g_zero_i16_finite_batch(
        _t: (),
        s: &[i16],
        d: &mut [i16],
        so: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        for (&i, &o) in so.iter().zip(doff) {
            let (a, b) = s[i..i + len * 2].split_at(len);
            scalar::g_zero_i16_finite(a, b, &mut d[o..o + len]);
        }
    }
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn g_rep_zero_i16_finite_batch(
        _t: (),
        s: &[i16],
        bt: &[u8],
        d: &mut [i16],
        so: &[usize],
        bo: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        for ((&i, &bi), &o) in so.iter().zip(bo).zip(doff) {
            let (a, b) = s[i..i + len * 2].split_at(len);
            scalar::g_rep_zero_i16_finite(a, b, bt[bi], &mut d[o..o + len]);
        }
    }
    #[inline]
    pub(crate) fn rate0_zero_f_and_g_zero_i16_batch(
        _t: (),
        s: &[i16],
        d: &mut [i16],
        so: &[usize],
        doff: &[usize],
        len: usize,
        c: &mut [u64],
    ) {
        for ((&i, &o), co) in so.iter().zip(doff).zip(c) {
            let (a, b) = s[i..i + len * 2].split_at(len);
            *co = scalar::rate0_zero_f_cost_and_g_zero_i16(a, b, &mut d[o..o + len]);
        }
    }
    #[inline]
    pub(crate) fn rep_costs_i16_finite_batch(
        _t: (),
        s: &[i16],
        so: &[usize],
        b0: Option<&[u8]>,
        len: usize,
        c: &mut [(u64, u64)],
    ) {
        if let Some(bt) = b0 {
            for (&i, co) in so.iter().zip(c) {
                *co = scalar::rep_costs_i16_finite(&s[i..i + len], bt);
            }
        } else {
            for (&i, co) in so.iter().zip(c) {
                *co = scalar::rep_costs_i16_zero_beta0(&s[i..i + len]);
            }
        }
    }

    #[inline]
    pub(crate) fn f_min_sum_i32_batch(
        _t: (),
        s: &[i32],
        d: &mut [i32],
        so: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        for (&i, &o) in so.iter().zip(doff) {
            let (a, b) = s[i..i + len * 2].split_at(len);
            scalar::f_min_sum_i32(a, b, &mut d[o..o + len]);
        }
    }
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn g_i32_finite_batch(
        _t: (),
        s: &[i32],
        bt: &[u8],
        d: &mut [i32],
        so: &[usize],
        bo: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        for ((&i, &bi), &o) in so.iter().zip(bo).zip(doff) {
            let (a, b) = s[i..i + len * 2].split_at(len);
            scalar::g_i32_finite(a, b, &bt[bi..bi + len], &mut d[o..o + len]);
        }
    }
    #[inline]
    pub(crate) fn g_zero_i32_finite_batch(
        _t: (),
        s: &[i32],
        d: &mut [i32],
        so: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        for (&i, &o) in so.iter().zip(doff) {
            let (a, b) = s[i..i + len * 2].split_at(len);
            scalar::g_zero_i32_finite(a, b, &mut d[o..o + len]);
        }
    }
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn g_rep_zero_i32_finite_batch(
        _t: (),
        s: &[i32],
        bt: &[u8],
        d: &mut [i32],
        so: &[usize],
        bo: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        for ((&i, &bi), &o) in so.iter().zip(bo).zip(doff) {
            let (a, b) = s[i..i + len * 2].split_at(len);
            scalar::g_rep_zero_i32_finite(a, b, bt[bi], &mut d[o..o + len]);
        }
    }
    #[inline]
    pub(crate) fn rate0_zero_f_and_g_zero_i32_batch(
        _t: (),
        s: &[i32],
        d: &mut [i32],
        so: &[usize],
        doff: &[usize],
        len: usize,
        c: &mut [u64],
    ) {
        for ((&i, &o), co) in so.iter().zip(doff).zip(c) {
            let (a, b) = s[i..i + len * 2].split_at(len);
            *co = scalar::rate0_zero_f_cost_and_g_zero_i32(a, b, &mut d[o..o + len]);
        }
    }
    #[inline]
    pub(crate) fn rep_costs_i32_finite_batch(
        _t: (),
        s: &[i32],
        so: &[usize],
        b0: Option<&[u8]>,
        len: usize,
        c: &mut [(u64, u64)],
    ) {
        if let Some(bt) = b0 {
            for (&i, co) in so.iter().zip(c) {
                *co = scalar::rep_costs_i32_finite(&s[i..i + len], bt);
            }
        } else {
            for (&i, co) in so.iter().zip(c) {
                *co = scalar::rep_costs_i32_zero_beta0(&s[i..i + len]);
            }
        }
    }

    #[inline]
    pub(crate) fn f_min_sum_f32_batch(
        _t: (),
        s: &[f32],
        d: &mut [f32],
        so: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        for (&i, &o) in so.iter().zip(doff) {
            let (a, b) = s[i..i + len * 2].split_at(len);
            scalar::f_min_sum_f32(a, b, &mut d[o..o + len]);
        }
    }
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn g_f32_finite_batch(
        _t: (),
        s: &[f32],
        bt: &[u8],
        d: &mut [f32],
        so: &[usize],
        bo: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        for ((&i, &bi), &o) in so.iter().zip(bo).zip(doff) {
            let (a, b) = s[i..i + len * 2].split_at(len);
            scalar::g_f32_finite(a, b, &bt[bi..bi + len], &mut d[o..o + len]);
        }
    }
    #[inline]
    pub(crate) fn g_zero_f32_finite_batch(
        _t: (),
        s: &[f32],
        d: &mut [f32],
        so: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        for (&i, &o) in so.iter().zip(doff) {
            let (a, b) = s[i..i + len * 2].split_at(len);
            scalar::g_zero_f32_finite(a, b, &mut d[o..o + len]);
        }
    }
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn g_rep_zero_f32_finite_batch(
        _t: (),
        s: &[f32],
        bt: &[u8],
        d: &mut [f32],
        so: &[usize],
        bo: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        for ((&i, &bi), &o) in so.iter().zip(bo).zip(doff) {
            let (a, b) = s[i..i + len * 2].split_at(len);
            scalar::g_rep_zero_f32_finite(a, b, bt[bi], &mut d[o..o + len]);
        }
    }
    #[inline]
    pub(crate) fn rate0_zero_f_and_g_zero_f32_batch(
        _t: (),
        s: &[f32],
        d: &mut [f32],
        so: &[usize],
        doff: &[usize],
        len: usize,
        c: &mut [f64],
    ) {
        for ((&i, &o), co) in so.iter().zip(doff).zip(c) {
            let (a, b) = s[i..i + len * 2].split_at(len);
            *co = scalar::rate0_zero_f_cost_and_g_zero_f32(a, b, &mut d[o..o + len]);
        }
    }
    #[inline]
    pub(crate) fn rep_costs_f32_finite_batch(
        _t: (),
        s: &[f32],
        so: &[usize],
        b0: Option<&[u8]>,
        len: usize,
        c: &mut [(f64, f64)],
    ) {
        if let Some(bt) = b0 {
            for (&i, co) in so.iter().zip(c) {
                *co = scalar::rep_costs_f32_finite(&s[i..i + len], bt);
            }
        } else {
            for (&i, co) in so.iter().zip(c) {
                *co = scalar::rep_costs_f32_zero_beta0_acc(&s[i..i + len], 0.0, 0.0);
            }
        }
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub(crate) mod ops_v1 {
    use super::*;
    use archmage::X64V1Token as Tok;

    #[inline]
    pub(crate) fn f_min_sum_i16(_t: Tok, a: &[i16], b: &[i16], dst: &mut [i16]) {
        scalar::f_min_sum_i16(a, b, dst);
    }
    #[inline]
    pub(crate) fn g_i16_finite(_t: Tok, a: &[i16], b: &[i16], bits: &[u8], dst: &mut [i16]) {
        scalar::g_i16_finite(a, b, bits, dst);
    }
    #[inline]
    pub(crate) fn g_zero_i16_finite(t: Tok, a: &[i16], b: &[i16], dst: &mut [i16]) {
        if a.len() < 8 {
            scalar::g_zero_i16_finite(a, b, dst)
        } else {
            x86_ext::g_zero_i16_finite_v1(t, a, b, dst)
        }
    }
    #[inline]
    pub(crate) fn rate0_cost_i16_finite(_t: Tok, llrs: &[i16], beta: &[u8]) -> u64 {
        scalar::rate0_cost_i16_finite(llrs, beta)
    }
    #[inline]
    pub(crate) fn rep_costs_i16_finite(_t: Tok, llrs: &[i16], beta0: &[u8]) -> (u64, u64) {
        scalar::rep_costs_i16_finite(llrs, beta0)
    }
    #[inline]
    pub(crate) fn rep_costs_i16_zero_beta0(_t: Tok, llrs: &[i16]) -> (u64, u64) {
        scalar::rep_costs_i16_zero_beta0(llrs)
    }
    #[inline]
    pub(crate) fn rate0_zero_f_cost_and_g_zero_i16(
        _t: Tok,
        a: &[i16],
        b: &[i16],
        g_dst: &mut [i16],
    ) -> u64 {
        scalar::rate0_zero_f_cost_and_g_zero_i16(a, b, g_dst)
    }
    #[inline]
    pub(crate) fn hard_parity_min_i16(
        _t: Tok,
        llrs: &[i16],
        hard_out: &mut [u8],
    ) -> HardParityMinI16 {
        scalar::hard_parity_min_i16(llrs, hard_out)
    }
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn extract_top_i16_batch(
        _t: Tok,
        s: &[i16],
        so: &[usize],
        m: usize,
        r: usize,
        hb: &mut [u8],
        hp: &mut [u8],
        mo: &mut [(u64, u32)],
    ) {
        scalar::extract_top_i16_batch(s, so, m, r, hb, hp, mo);
    }

    #[inline]
    pub(crate) fn f_min_sum_i32(t: Tok, a: &[i32], b: &[i32], dst: &mut [i32]) {
        if a.len() < 4 {
            scalar::f_min_sum_i32(a, b, dst)
        } else {
            x86::f_min_sum_i32_v1(t, a, b, dst)
        }
    }
    #[inline]
    pub(crate) fn g_i32_finite(t: Tok, a: &[i32], b: &[i32], bits: &[u8], dst: &mut [i32]) {
        if a.len() < 4 {
            scalar::g_i32_finite(a, b, bits, dst)
        } else {
            x86::g_i32_finite_v1(t, a, b, bits, dst)
        }
    }
    #[inline]
    pub(crate) fn g_zero_i32_finite(t: Tok, a: &[i32], b: &[i32], dst: &mut [i32]) {
        if a.len() < 4 {
            scalar::g_zero_i32_finite(a, b, dst)
        } else {
            x86::g_zero_i32_finite_v1(t, a, b, dst)
        }
    }
    #[inline]
    pub(crate) fn rate0_cost_i32_finite(t: Tok, llrs: &[i32], beta: &[u8]) -> u64 {
        if llrs.len() < 4 {
            scalar::rate0_cost_i32_finite(llrs, beta)
        } else {
            x86::rate0_cost_i32_finite_v1(t, llrs, beta)
        }
    }
    #[inline]
    pub(crate) fn rep_costs_i32_finite(t: Tok, llrs: &[i32], beta0: &[u8]) -> (u64, u64) {
        if llrs.len() < 4 {
            scalar::rep_costs_i32_finite(llrs, beta0)
        } else {
            x86::rep_costs_i32_finite_v1(t, llrs, beta0)
        }
    }
    #[inline]
    pub(crate) fn rep_costs_i32_zero_beta0(t: Tok, llrs: &[i32]) -> (u64, u64) {
        if llrs.len() < 4 {
            scalar::rep_costs_i32_zero_beta0(llrs)
        } else {
            x86::rep_costs_i32_zero_beta0_v1(t, llrs)
        }
    }
    #[inline]
    pub(crate) fn rate0_zero_f_cost_and_g_zero_i32(
        t: Tok,
        a: &[i32],
        b: &[i32],
        g_dst: &mut [i32],
    ) -> u64 {
        if a.len() < 4 {
            scalar::rate0_zero_f_cost_and_g_zero_i32(a, b, g_dst)
        } else {
            x86::rate0_zero_f_cost_and_g_zero_i32_v1(t, a, b, g_dst)
        }
    }
    #[inline]
    pub(crate) fn hard_parity_min_i32(t: Tok, llrs: &[i32], hard_out: &mut [u8]) -> HardParityMin {
        if llrs.len() < 4 {
            scalar::hard_parity_min_i32(llrs, hard_out)
        } else {
            x86::hard_parity_min_i32_v1(t, llrs, hard_out)
        }
    }
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn extract_top_i32_batch(
        t: Tok,
        s: &[i32],
        so: &[usize],
        m: usize,
        r: usize,
        hb: &mut [u8],
        hp: &mut [u8],
        mo: &mut [(u64, u32)],
    ) {
        if m < 8 {
            scalar::extract_top_i32_batch(s, so, m, r, hb, hp, mo)
        } else {
            x86::extract_top_i32_batch_v1(t, s, so, m, r, hb, hp, mo)
        }
    }

    #[inline]
    pub(crate) fn f_min_sum_f32(t: Tok, a: &[f32], b: &[f32], dst: &mut [f32]) {
        if a.len() < 4 {
            scalar::f_min_sum_f32(a, b, dst)
        } else {
            x86::f_min_sum_f32_v1(t, a, b, dst)
        }
    }
    #[inline]
    pub(crate) fn f_exact_into(_t: Tok, a: &[f32], b: &[f32], dst: &mut [f32]) {
        scalar::f_exact_into(a, b, dst);
    }
    #[inline]
    pub(crate) fn g_f32_finite(t: Tok, a: &[f32], b: &[f32], bits: &[u8], dst: &mut [f32]) {
        if a.len() < 4 {
            scalar::g_f32_finite(a, b, bits, dst)
        } else {
            x86::g_f32_finite_v1(t, a, b, bits, dst)
        }
    }
    #[inline]
    pub(crate) fn g_zero_f32_finite(t: Tok, a: &[f32], b: &[f32], dst: &mut [f32]) {
        if a.len() < 4 {
            scalar::g_zero_f32_finite(a, b, dst)
        } else {
            x86::g_zero_f32_finite_v1(t, a, b, dst)
        }
    }
    #[inline]
    pub(crate) fn g_f32_exact(
        t: Tok,
        a: &[f32],
        b: &[f32],
        bits: &[u8],
        dst: &mut [f32],
    ) -> Result<(), usize> {
        if a.len() < 4 {
            scalar::g_f32_exact(a, b, bits, dst)
        } else {
            x86_ext::g_f32_exact_v1(t, a, b, bits, dst)
        }
    }
    #[inline]
    pub(crate) fn rate0_cost_f32_finite(t: Tok, llrs: &[f32], beta: &[u8]) -> f64 {
        if llrs.len() < 8 {
            scalar::rate0_cost_f32_finite(llrs, beta)
        } else {
            x86::rate0_cost_f32_finite_v1(t, llrs, beta)
        }
    }
    #[inline]
    pub(crate) fn rep_costs_f32_finite(t: Tok, llrs: &[f32], beta0: &[u8]) -> (f64, f64) {
        if llrs.len() < 8 {
            scalar::rep_costs_f32_finite(llrs, beta0)
        } else {
            x86::rep_costs_f32_finite_v1(t, llrs, beta0)
        }
    }
    #[inline]
    pub(crate) fn rep_costs_f32_zero_beta0(t: Tok, llrs: &[f32]) -> (f64, f64) {
        if llrs.len() < 8 {
            scalar::rep_costs_f32_zero_beta0_acc(llrs, 0.0, 0.0)
        } else {
            x86::rep_costs_f32_zero_beta0_v1(t, llrs)
        }
    }
    #[inline]
    pub(crate) fn rate0_zero_f_cost_and_g_zero_f32(
        t: Tok,
        a: &[f32],
        b: &[f32],
        g_dst: &mut [f32],
    ) -> f64 {
        if a.len() < 4 {
            scalar::rate0_zero_f_cost_and_g_zero_f32(a, b, g_dst)
        } else {
            x86::rate0_zero_f_cost_and_g_zero_f32_v1(t, a, b, g_dst)
        }
    }
    #[inline]
    pub(crate) fn hard_parity_min_f32(
        t: Tok,
        llrs: &[f32],
        hard_out: &mut [u8],
    ) -> HardParityMinF32 {
        if llrs.len() < 4 {
            scalar::hard_parity_min_f32(llrs, hard_out)
        } else {
            x86_ext::hard_parity_min_f32_v1(t, llrs, hard_out)
        }
    }
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn extract_top_f32_batch(
        t: Tok,
        s: &[f32],
        so: &[usize],
        m: usize,
        r: usize,
        hb: &mut [u8],
        hp: &mut [u8],
        mo: &mut [(f64, u32)],
    ) {
        if m < 8 {
            scalar::extract_top_f32_batch(s, so, m, r, hb, hp, mo)
        } else {
            x86::extract_top_f32_batch_v1(t, s, so, m, r, hb, hp, mo)
        }
    }

    #[inline]
    pub(crate) fn xor_assign_u8(t: Tok, dst: &mut [u8], src: &[u8]) {
        if dst.len() < 16 {
            scalar::xor_assign_u8(dst, src)
        } else {
            x86::xor_assign_u8_v1(t, dst, src)
        }
    }

    #[inline]
    pub(crate) fn f_min_sum_i16_batch(
        _t: Tok,
        s: &[i16],
        d: &mut [i16],
        so: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        ops_scalar::f_min_sum_i16_batch((), s, d, so, doff, len);
    }
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn g_i16_finite_batch(
        _t: Tok,
        s: &[i16],
        bt: &[u8],
        d: &mut [i16],
        so: &[usize],
        bo: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        ops_scalar::g_i16_finite_batch((), s, bt, d, so, bo, doff, len);
    }
    #[inline]
    pub(crate) fn g_zero_i16_finite_batch(
        t: Tok,
        s: &[i16],
        d: &mut [i16],
        so: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        if len < 8 {
            ops_scalar::g_zero_i16_finite_batch((), s, d, so, doff, len);
        } else {
            for (&i, &o) in so.iter().zip(doff) {
                let (a, b) = s[i..i + len * 2].split_at(len);
                x86_ext::g_zero_i16_finite_v1(t, a, b, &mut d[o..o + len]);
            }
        }
    }
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn g_rep_zero_i16_finite_batch(
        t: Tok,
        s: &[i16],
        bt: &[u8],
        d: &mut [i16],
        so: &[usize],
        bo: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        if len < 8 {
            ops_scalar::g_rep_zero_i16_finite_batch((), s, bt, d, so, bo, doff, len);
        } else {
            for ((&i, &bi), &o) in so.iter().zip(bo).zip(doff) {
                let (a, b) = s[i..i + len * 2].split_at(len);
                let dst = &mut d[o..o + len];
                if (bt[bi] & 1) == 0 {
                    x86_ext::g_zero_i16_finite_v1(t, a, b, dst);
                } else {
                    x86_ext::g_neg_i16_finite_v1(t, a, b, dst);
                }
            }
        }
    }
    #[inline]
    pub(crate) fn rate0_zero_f_and_g_zero_i16_batch(
        _t: Tok,
        s: &[i16],
        d: &mut [i16],
        so: &[usize],
        doff: &[usize],
        len: usize,
        c: &mut [u64],
    ) {
        ops_scalar::rate0_zero_f_and_g_zero_i16_batch((), s, d, so, doff, len, c);
    }
    #[inline]
    pub(crate) fn rep_costs_i16_finite_batch(
        _t: Tok,
        s: &[i16],
        so: &[usize],
        b0: Option<&[u8]>,
        len: usize,
        c: &mut [(u64, u64)],
    ) {
        ops_scalar::rep_costs_i16_finite_batch((), s, so, b0, len, c);
    }

    #[inline]
    pub(crate) fn f_min_sum_i32_batch(
        t: Tok,
        s: &[i32],
        d: &mut [i32],
        so: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        if len < 4 {
            ops_scalar::f_min_sum_i32_batch((), s, d, so, doff, len);
        } else {
            for (&i, &o) in so.iter().zip(doff) {
                let (a, b) = s[i..i + len * 2].split_at(len);
                x86::f_min_sum_i32_v1(t, a, b, &mut d[o..o + len]);
            }
        }
    }
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn g_i32_finite_batch(
        t: Tok,
        s: &[i32],
        bt: &[u8],
        d: &mut [i32],
        so: &[usize],
        bo: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        if len < 4 {
            ops_scalar::g_i32_finite_batch((), s, bt, d, so, bo, doff, len);
        } else {
            for ((&i, &bi), &o) in so.iter().zip(bo).zip(doff) {
                let (a, b) = s[i..i + len * 2].split_at(len);
                x86::g_i32_finite_v1(t, a, b, &bt[bi..bi + len], &mut d[o..o + len]);
            }
        }
    }
    #[inline]
    pub(crate) fn g_zero_i32_finite_batch(
        t: Tok,
        s: &[i32],
        d: &mut [i32],
        so: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        if len < 4 {
            ops_scalar::g_zero_i32_finite_batch((), s, d, so, doff, len);
        } else {
            for (&i, &o) in so.iter().zip(doff) {
                let (a, b) = s[i..i + len * 2].split_at(len);
                x86::g_zero_i32_finite_v1(t, a, b, &mut d[o..o + len]);
            }
        }
    }
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn g_rep_zero_i32_finite_batch(
        t: Tok,
        s: &[i32],
        bt: &[u8],
        d: &mut [i32],
        so: &[usize],
        bo: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        if len < 4 {
            ops_scalar::g_rep_zero_i32_finite_batch((), s, bt, d, so, bo, doff, len);
        } else {
            for ((&i, &bi), &o) in so.iter().zip(bo).zip(doff) {
                let (a, b) = s[i..i + len * 2].split_at(len);
                let dst = &mut d[o..o + len];
                if (bt[bi] & 1) == 0 {
                    x86::g_zero_i32_finite_v1(t, a, b, dst);
                } else {
                    x86::g_neg_i32_finite_v1(t, a, b, dst);
                }
            }
        }
    }
    #[inline]
    pub(crate) fn rate0_zero_f_and_g_zero_i32_batch(
        t: Tok,
        s: &[i32],
        d: &mut [i32],
        so: &[usize],
        doff: &[usize],
        len: usize,
        c: &mut [u64],
    ) {
        if len < 4 {
            ops_scalar::rate0_zero_f_and_g_zero_i32_batch((), s, d, so, doff, len, c);
        } else {
            for ((&i, &o), co) in so.iter().zip(doff).zip(c) {
                let (a, b) = s[i..i + len * 2].split_at(len);
                *co = x86::rate0_zero_f_cost_and_g_zero_i32_v1(t, a, b, &mut d[o..o + len]);
            }
        }
    }
    #[inline]
    pub(crate) fn rep_costs_i32_finite_batch(
        t: Tok,
        s: &[i32],
        so: &[usize],
        b0: Option<&[u8]>,
        len: usize,
        c: &mut [(u64, u64)],
    ) {
        if len < 4 {
            ops_scalar::rep_costs_i32_finite_batch((), s, so, b0, len, c);
        } else if let Some(bt) = b0 {
            for (&i, co) in so.iter().zip(c) {
                *co = x86::rep_costs_i32_finite_v1(t, &s[i..i + len], bt);
            }
        } else {
            for (&i, co) in so.iter().zip(c) {
                *co = x86::rep_costs_i32_zero_beta0_v1(t, &s[i..i + len]);
            }
        }
    }

    #[inline]
    pub(crate) fn f_min_sum_f32_batch(
        t: Tok,
        s: &[f32],
        d: &mut [f32],
        so: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        if len < 4 {
            ops_scalar::f_min_sum_f32_batch((), s, d, so, doff, len);
        } else {
            for (&i, &o) in so.iter().zip(doff) {
                let (a, b) = s[i..i + len * 2].split_at(len);
                x86::f_min_sum_f32_v1(t, a, b, &mut d[o..o + len]);
            }
        }
    }
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn g_f32_finite_batch(
        t: Tok,
        s: &[f32],
        bt: &[u8],
        d: &mut [f32],
        so: &[usize],
        bo: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        if len < 4 {
            ops_scalar::g_f32_finite_batch((), s, bt, d, so, bo, doff, len);
        } else {
            for ((&i, &bi), &o) in so.iter().zip(bo).zip(doff) {
                let (a, b) = s[i..i + len * 2].split_at(len);
                x86::g_f32_finite_v1(t, a, b, &bt[bi..bi + len], &mut d[o..o + len]);
            }
        }
    }
    #[inline]
    pub(crate) fn g_zero_f32_finite_batch(
        t: Tok,
        s: &[f32],
        d: &mut [f32],
        so: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        if len < 4 {
            ops_scalar::g_zero_f32_finite_batch((), s, d, so, doff, len);
        } else {
            for (&i, &o) in so.iter().zip(doff) {
                let (a, b) = s[i..i + len * 2].split_at(len);
                x86::g_zero_f32_finite_v1(t, a, b, &mut d[o..o + len]);
            }
        }
    }
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn g_rep_zero_f32_finite_batch(
        t: Tok,
        s: &[f32],
        bt: &[u8],
        d: &mut [f32],
        so: &[usize],
        bo: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        if len < 4 {
            ops_scalar::g_rep_zero_f32_finite_batch((), s, bt, d, so, bo, doff, len);
        } else {
            for ((&i, &bi), &o) in so.iter().zip(bo).zip(doff) {
                let (a, b) = s[i..i + len * 2].split_at(len);
                let dst = &mut d[o..o + len];
                if (bt[bi] & 1) == 0 {
                    x86::g_zero_f32_finite_v1(t, a, b, dst);
                } else {
                    x86::g_neg_f32_finite_v1(t, a, b, dst);
                }
            }
        }
    }
    #[inline]
    pub(crate) fn rate0_zero_f_and_g_zero_f32_batch(
        t: Tok,
        s: &[f32],
        d: &mut [f32],
        so: &[usize],
        doff: &[usize],
        len: usize,
        c: &mut [f64],
    ) {
        if len < 4 {
            ops_scalar::rate0_zero_f_and_g_zero_f32_batch((), s, d, so, doff, len, c);
        } else {
            for ((&i, &o), co) in so.iter().zip(doff).zip(c) {
                let (a, b) = s[i..i + len * 2].split_at(len);
                *co = x86::rate0_zero_f_cost_and_g_zero_f32_v1(t, a, b, &mut d[o..o + len]);
            }
        }
    }
    #[inline]
    pub(crate) fn rep_costs_f32_finite_batch(
        t: Tok,
        s: &[f32],
        so: &[usize],
        b0: Option<&[u8]>,
        len: usize,
        c: &mut [(f64, f64)],
    ) {
        if len < 8 {
            ops_scalar::rep_costs_f32_finite_batch((), s, so, b0, len, c);
        } else if let Some(bt) = b0 {
            for (&i, co) in so.iter().zip(c) {
                *co = x86::rep_costs_f32_finite_v1(t, &s[i..i + len], bt);
            }
        } else {
            for (&i, co) in so.iter().zip(c) {
                *co = x86::rep_costs_f32_zero_beta0_v1(t, &s[i..i + len]);
            }
        }
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub(crate) mod ops_v2 {
    use super::*;
    use archmage::X64V2Token as Tok;

    #[inline]
    pub(crate) fn f_min_sum_i16(t: Tok, a: &[i16], b: &[i16], dst: &mut [i16]) {
        if a.len() < 8 {
            scalar::f_min_sum_i16(a, b, dst)
        } else {
            x86_ext::f_min_sum_i16_v2(t, a, b, dst)
        }
    }
    #[inline]
    pub(crate) fn g_i16_finite(t: Tok, a: &[i16], b: &[i16], bits: &[u8], dst: &mut [i16]) {
        if a.len() < 8 {
            scalar::g_i16_finite(a, b, bits, dst)
        } else {
            x86_ext::g_i16_finite_v2(t, a, b, bits, dst)
        }
    }
    #[inline]
    pub(crate) fn g_zero_i16_finite(t: Tok, a: &[i16], b: &[i16], dst: &mut [i16]) {
        ops_v1::g_zero_i16_finite(t.v1(), a, b, dst);
    }
    #[inline]
    pub(crate) fn rate0_cost_i16_finite(t: Tok, llrs: &[i16], beta: &[u8]) -> u64 {
        if llrs.len() < 8 {
            scalar::rate0_cost_i16_finite(llrs, beta)
        } else {
            x86_ext::rate0_cost_i16_finite_v2(t, llrs, beta)
        }
    }
    #[inline]
    pub(crate) fn rep_costs_i16_finite(t: Tok, llrs: &[i16], beta0: &[u8]) -> (u64, u64) {
        if llrs.len() < 8 {
            scalar::rep_costs_i16_finite(llrs, beta0)
        } else {
            x86_ext::rep_costs_i16_finite_v2(t, llrs, beta0)
        }
    }
    #[inline]
    pub(crate) fn rep_costs_i16_zero_beta0(t: Tok, llrs: &[i16]) -> (u64, u64) {
        if llrs.len() < 8 {
            scalar::rep_costs_i16_zero_beta0(llrs)
        } else {
            x86_ext::rep_costs_i16_zero_beta0_v2(t, llrs)
        }
    }
    #[inline]
    pub(crate) fn rate0_zero_f_cost_and_g_zero_i16(
        t: Tok,
        a: &[i16],
        b: &[i16],
        g_dst: &mut [i16],
    ) -> u64 {
        if a.len() < 8 {
            scalar::rate0_zero_f_cost_and_g_zero_i16(a, b, g_dst)
        } else {
            x86_ext::rate0_zero_f_cost_and_g_zero_i16_v2(t, a, b, g_dst)
        }
    }
    #[inline]
    pub(crate) fn hard_parity_min_i16(
        t: Tok,
        llrs: &[i16],
        hard_out: &mut [u8],
    ) -> HardParityMinI16 {
        if llrs.len() < 8 {
            scalar::hard_parity_min_i16(llrs, hard_out)
        } else {
            x86_ext::hard_parity_min_i16_v2(t, llrs, hard_out)
        }
    }
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn extract_top_i16_batch(
        t: Tok,
        s: &[i16],
        so: &[usize],
        m: usize,
        r: usize,
        hb: &mut [u8],
        hp: &mut [u8],
        mo: &mut [(u64, u32)],
    ) {
        if m < 8 {
            scalar::extract_top_i16_batch(s, so, m, r, hb, hp, mo)
        } else {
            x86_ext::extract_top_i16_batch_v2(t, s, so, m, r, hb, hp, mo)
        }
    }

    #[inline]
    pub(crate) fn f_min_sum_i32(t: Tok, a: &[i32], b: &[i32], dst: &mut [i32]) {
        if a.len() < 4 {
            scalar::f_min_sum_i32(a, b, dst)
        } else {
            x86::f_min_sum_i32_v2(t, a, b, dst)
        }
    }
    #[inline]
    pub(crate) fn g_i32_finite(t: Tok, a: &[i32], b: &[i32], bits: &[u8], dst: &mut [i32]) {
        if a.len() < 4 {
            scalar::g_i32_finite(a, b, bits, dst)
        } else {
            x86::g_i32_finite_v2(t, a, b, bits, dst)
        }
    }
    #[inline]
    pub(crate) fn g_zero_i32_finite(t: Tok, a: &[i32], b: &[i32], dst: &mut [i32]) {
        ops_v1::g_zero_i32_finite(t.v1(), a, b, dst);
    }
    #[inline]
    pub(crate) fn rate0_cost_i32_finite(t: Tok, llrs: &[i32], beta: &[u8]) -> u64 {
        if llrs.len() < 4 {
            scalar::rate0_cost_i32_finite(llrs, beta)
        } else {
            x86::rate0_cost_i32_finite_v2(t, llrs, beta)
        }
    }
    #[inline]
    pub(crate) fn rep_costs_i32_finite(t: Tok, llrs: &[i32], beta0: &[u8]) -> (u64, u64) {
        if llrs.len() < 4 {
            scalar::rep_costs_i32_finite(llrs, beta0)
        } else {
            x86::rep_costs_i32_finite_v2(t, llrs, beta0)
        }
    }
    #[inline]
    pub(crate) fn rep_costs_i32_zero_beta0(t: Tok, llrs: &[i32]) -> (u64, u64) {
        if llrs.len() < 4 {
            scalar::rep_costs_i32_zero_beta0(llrs)
        } else {
            x86::rep_costs_i32_zero_beta0_v2(t, llrs)
        }
    }
    #[inline]
    pub(crate) fn rate0_zero_f_cost_and_g_zero_i32(
        t: Tok,
        a: &[i32],
        b: &[i32],
        g_dst: &mut [i32],
    ) -> u64 {
        if a.len() < 4 {
            scalar::rate0_zero_f_cost_and_g_zero_i32(a, b, g_dst)
        } else {
            x86::rate0_zero_f_cost_and_g_zero_i32_v2(t, a, b, g_dst)
        }
    }
    #[inline]
    pub(crate) fn hard_parity_min_i32(t: Tok, llrs: &[i32], hard_out: &mut [u8]) -> HardParityMin {
        if llrs.len() < 4 {
            scalar::hard_parity_min_i32(llrs, hard_out)
        } else {
            x86::hard_parity_min_i32_v2(t, llrs, hard_out)
        }
    }
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn extract_top_i32_batch(
        t: Tok,
        s: &[i32],
        so: &[usize],
        m: usize,
        r: usize,
        hb: &mut [u8],
        hp: &mut [u8],
        mo: &mut [(u64, u32)],
    ) {
        if m < 8 {
            scalar::extract_top_i32_batch(s, so, m, r, hb, hp, mo)
        } else {
            x86::extract_top_i32_batch_v2(t, s, so, m, r, hb, hp, mo)
        }
    }

    #[inline]
    pub(crate) fn f_min_sum_f32(t: Tok, a: &[f32], b: &[f32], dst: &mut [f32]) {
        ops_v1::f_min_sum_f32(t.v1(), a, b, dst);
    }
    #[inline]
    pub(crate) fn f_exact_into(_t: Tok, a: &[f32], b: &[f32], dst: &mut [f32]) {
        scalar::f_exact_into(a, b, dst);
    }
    #[inline]
    pub(crate) fn g_f32_finite(t: Tok, a: &[f32], b: &[f32], bits: &[u8], dst: &mut [f32]) {
        if a.len() < 4 {
            scalar::g_f32_finite(a, b, bits, dst)
        } else {
            x86::g_f32_finite_v2(t, a, b, bits, dst)
        }
    }
    #[inline]
    pub(crate) fn g_zero_f32_finite(t: Tok, a: &[f32], b: &[f32], dst: &mut [f32]) {
        ops_v1::g_zero_f32_finite(t.v1(), a, b, dst);
    }
    #[inline]
    pub(crate) fn g_f32_exact(
        t: Tok,
        a: &[f32],
        b: &[f32],
        bits: &[u8],
        dst: &mut [f32],
    ) -> Result<(), usize> {
        ops_v1::g_f32_exact(t.v1(), a, b, bits, dst)
    }
    #[inline]
    pub(crate) fn rate0_cost_f32_finite(t: Tok, llrs: &[f32], beta: &[u8]) -> f64 {
        if llrs.len() < 8 {
            scalar::rate0_cost_f32_finite(llrs, beta)
        } else {
            x86::rate0_cost_f32_finite_v2(t, llrs, beta)
        }
    }
    #[inline]
    pub(crate) fn rep_costs_f32_finite(t: Tok, llrs: &[f32], beta0: &[u8]) -> (f64, f64) {
        if llrs.len() < 8 {
            scalar::rep_costs_f32_finite(llrs, beta0)
        } else {
            x86::rep_costs_f32_finite_v2(t, llrs, beta0)
        }
    }
    #[inline]
    pub(crate) fn rep_costs_f32_zero_beta0(t: Tok, llrs: &[f32]) -> (f64, f64) {
        if llrs.len() < 8 {
            scalar::rep_costs_f32_zero_beta0_acc(llrs, 0.0, 0.0)
        } else {
            x86::rep_costs_f32_zero_beta0_v2(t, llrs)
        }
    }
    #[inline]
    pub(crate) fn rate0_zero_f_cost_and_g_zero_f32(
        t: Tok,
        a: &[f32],
        b: &[f32],
        g_dst: &mut [f32],
    ) -> f64 {
        ops_v1::rate0_zero_f_cost_and_g_zero_f32(t.v1(), a, b, g_dst)
    }
    #[inline]
    pub(crate) fn hard_parity_min_f32(
        t: Tok,
        llrs: &[f32],
        hard_out: &mut [u8],
    ) -> HardParityMinF32 {
        ops_v1::hard_parity_min_f32(t.v1(), llrs, hard_out)
    }
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn extract_top_f32_batch(
        t: Tok,
        s: &[f32],
        so: &[usize],
        m: usize,
        r: usize,
        hb: &mut [u8],
        hp: &mut [u8],
        mo: &mut [(f64, u32)],
    ) {
        ops_v1::extract_top_f32_batch(t.v1(), s, so, m, r, hb, hp, mo);
    }

    #[inline]
    pub(crate) fn xor_assign_u8(t: Tok, dst: &mut [u8], src: &[u8]) {
        ops_v1::xor_assign_u8(t.v1(), dst, src);
    }

    #[inline]
    pub(crate) fn f_min_sum_i16_batch(
        t: Tok,
        s: &[i16],
        d: &mut [i16],
        so: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        if len < 8 {
            ops_scalar::f_min_sum_i16_batch((), s, d, so, doff, len);
        } else {
            for (&i, &o) in so.iter().zip(doff) {
                let (a, b) = s[i..i + len * 2].split_at(len);
                x86_ext::f_min_sum_i16_v2(t, a, b, &mut d[o..o + len]);
            }
        }
    }
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn g_i16_finite_batch(
        t: Tok,
        s: &[i16],
        bt: &[u8],
        d: &mut [i16],
        so: &[usize],
        bo: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        if len < 8 {
            ops_scalar::g_i16_finite_batch((), s, bt, d, so, bo, doff, len);
        } else {
            for ((&i, &bi), &o) in so.iter().zip(bo).zip(doff) {
                let (a, b) = s[i..i + len * 2].split_at(len);
                x86_ext::g_i16_finite_v2(t, a, b, &bt[bi..bi + len], &mut d[o..o + len]);
            }
        }
    }
    #[inline]
    pub(crate) fn g_zero_i16_finite_batch(
        t: Tok,
        s: &[i16],
        d: &mut [i16],
        so: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        ops_v1::g_zero_i16_finite_batch(t.v1(), s, d, so, doff, len);
    }
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn g_rep_zero_i16_finite_batch(
        t: Tok,
        s: &[i16],
        bt: &[u8],
        d: &mut [i16],
        so: &[usize],
        bo: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        ops_v1::g_rep_zero_i16_finite_batch(t.v1(), s, bt, d, so, bo, doff, len);
    }
    #[inline]
    pub(crate) fn rate0_zero_f_and_g_zero_i16_batch(
        t: Tok,
        s: &[i16],
        d: &mut [i16],
        so: &[usize],
        doff: &[usize],
        len: usize,
        c: &mut [u64],
    ) {
        if len < 8 {
            ops_scalar::rate0_zero_f_and_g_zero_i16_batch((), s, d, so, doff, len, c);
        } else {
            for ((&i, &o), co) in so.iter().zip(doff).zip(c) {
                let (a, b) = s[i..i + len * 2].split_at(len);
                *co = x86_ext::rate0_zero_f_cost_and_g_zero_i16_v2(t, a, b, &mut d[o..o + len]);
            }
        }
    }
    #[inline]
    pub(crate) fn rep_costs_i16_finite_batch(
        t: Tok,
        s: &[i16],
        so: &[usize],
        b0: Option<&[u8]>,
        len: usize,
        c: &mut [(u64, u64)],
    ) {
        if len < 8 {
            ops_scalar::rep_costs_i16_finite_batch((), s, so, b0, len, c);
        } else if let Some(bt) = b0 {
            for (&i, co) in so.iter().zip(c) {
                *co = x86_ext::rep_costs_i16_finite_v2(t, &s[i..i + len], bt);
            }
        } else {
            for (&i, co) in so.iter().zip(c) {
                *co = x86_ext::rep_costs_i16_zero_beta0_v2(t, &s[i..i + len]);
            }
        }
    }

    #[inline]
    pub(crate) fn f_min_sum_i32_batch(
        t: Tok,
        s: &[i32],
        d: &mut [i32],
        so: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        if len < 4 {
            ops_scalar::f_min_sum_i32_batch((), s, d, so, doff, len);
        } else {
            for (&i, &o) in so.iter().zip(doff) {
                let (a, b) = s[i..i + len * 2].split_at(len);
                x86::f_min_sum_i32_v2(t, a, b, &mut d[o..o + len]);
            }
        }
    }
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn g_i32_finite_batch(
        t: Tok,
        s: &[i32],
        bt: &[u8],
        d: &mut [i32],
        so: &[usize],
        bo: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        if len < 4 {
            ops_scalar::g_i32_finite_batch((), s, bt, d, so, bo, doff, len);
        } else {
            for ((&i, &bi), &o) in so.iter().zip(bo).zip(doff) {
                let (a, b) = s[i..i + len * 2].split_at(len);
                x86::g_i32_finite_v2(t, a, b, &bt[bi..bi + len], &mut d[o..o + len]);
            }
        }
    }
    #[inline]
    pub(crate) fn g_zero_i32_finite_batch(
        t: Tok,
        s: &[i32],
        d: &mut [i32],
        so: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        ops_v1::g_zero_i32_finite_batch(t.v1(), s, d, so, doff, len);
    }
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn g_rep_zero_i32_finite_batch(
        t: Tok,
        s: &[i32],
        bt: &[u8],
        d: &mut [i32],
        so: &[usize],
        bo: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        ops_v1::g_rep_zero_i32_finite_batch(t.v1(), s, bt, d, so, bo, doff, len);
    }
    #[inline]
    pub(crate) fn rate0_zero_f_and_g_zero_i32_batch(
        t: Tok,
        s: &[i32],
        d: &mut [i32],
        so: &[usize],
        doff: &[usize],
        len: usize,
        c: &mut [u64],
    ) {
        if len < 4 {
            ops_scalar::rate0_zero_f_and_g_zero_i32_batch((), s, d, so, doff, len, c);
        } else {
            for ((&i, &o), co) in so.iter().zip(doff).zip(c) {
                let (a, b) = s[i..i + len * 2].split_at(len);
                *co = x86::rate0_zero_f_cost_and_g_zero_i32_v2(t, a, b, &mut d[o..o + len]);
            }
        }
    }
    #[inline]
    pub(crate) fn rep_costs_i32_finite_batch(
        t: Tok,
        s: &[i32],
        so: &[usize],
        b0: Option<&[u8]>,
        len: usize,
        c: &mut [(u64, u64)],
    ) {
        if len < 4 {
            ops_scalar::rep_costs_i32_finite_batch((), s, so, b0, len, c);
        } else if let Some(bt) = b0 {
            for (&i, co) in so.iter().zip(c) {
                *co = x86::rep_costs_i32_finite_v2(t, &s[i..i + len], bt);
            }
        } else {
            for (&i, co) in so.iter().zip(c) {
                *co = x86::rep_costs_i32_zero_beta0_v2(t, &s[i..i + len]);
            }
        }
    }

    #[inline]
    pub(crate) fn f_min_sum_f32_batch(
        t: Tok,
        s: &[f32],
        d: &mut [f32],
        so: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        ops_v1::f_min_sum_f32_batch(t.v1(), s, d, so, doff, len);
    }
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn g_f32_finite_batch(
        t: Tok,
        s: &[f32],
        bt: &[u8],
        d: &mut [f32],
        so: &[usize],
        bo: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        if len < 4 {
            ops_scalar::g_f32_finite_batch((), s, bt, d, so, bo, doff, len);
        } else {
            for ((&i, &bi), &o) in so.iter().zip(bo).zip(doff) {
                let (a, b) = s[i..i + len * 2].split_at(len);
                x86::g_f32_finite_v2(t, a, b, &bt[bi..bi + len], &mut d[o..o + len]);
            }
        }
    }
    #[inline]
    pub(crate) fn g_zero_f32_finite_batch(
        t: Tok,
        s: &[f32],
        d: &mut [f32],
        so: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        ops_v1::g_zero_f32_finite_batch(t.v1(), s, d, so, doff, len);
    }
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn g_rep_zero_f32_finite_batch(
        t: Tok,
        s: &[f32],
        bt: &[u8],
        d: &mut [f32],
        so: &[usize],
        bo: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        ops_v1::g_rep_zero_f32_finite_batch(t.v1(), s, bt, d, so, bo, doff, len);
    }
    #[inline]
    pub(crate) fn rate0_zero_f_and_g_zero_f32_batch(
        t: Tok,
        s: &[f32],
        d: &mut [f32],
        so: &[usize],
        doff: &[usize],
        len: usize,
        c: &mut [f64],
    ) {
        ops_v1::rate0_zero_f_and_g_zero_f32_batch(t.v1(), s, d, so, doff, len, c);
    }
    #[inline]
    pub(crate) fn rep_costs_f32_finite_batch(
        t: Tok,
        s: &[f32],
        so: &[usize],
        b0: Option<&[u8]>,
        len: usize,
        c: &mut [(f64, f64)],
    ) {
        if len < 8 {
            ops_scalar::rep_costs_f32_finite_batch((), s, so, b0, len, c);
        } else if let Some(bt) = b0 {
            for (&i, co) in so.iter().zip(c) {
                *co = x86::rep_costs_f32_finite_v2(t, &s[i..i + len], bt);
            }
        } else {
            for (&i, co) in so.iter().zip(c) {
                *co = x86::rep_costs_f32_zero_beta0_v2(t, &s[i..i + len]);
            }
        }
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub(crate) mod ops_v3 {
    use super::*;
    use archmage::X64V3Token as Tok;

    const MIN_I16: usize = 64;
    const MIN_32: usize = 8;
    const MIN_U8: usize = 64;
    const MIN_EXACT: usize = 4;

    #[inline]
    pub(crate) fn f_min_sum_i16(t: Tok, a: &[i16], b: &[i16], dst: &mut [i16]) {
        if a.len() < MIN_I16 {
            scalar::f_min_sum_i16(a, b, dst)
        } else {
            x86_ext::f_min_sum_i16_v3(t, a, b, dst)
        }
    }
    #[inline]
    pub(crate) fn g_i16_finite(t: Tok, a: &[i16], b: &[i16], bits: &[u8], dst: &mut [i16]) {
        if a.len() < MIN_I16 {
            scalar::g_i16_finite(a, b, bits, dst)
        } else {
            x86_ext::g_i16_finite_v3(t, a, b, bits, dst)
        }
    }
    #[inline]
    pub(crate) fn g_zero_i16_finite(t: Tok, a: &[i16], b: &[i16], dst: &mut [i16]) {
        if a.len() < MIN_I16 {
            scalar::g_zero_i16_finite(a, b, dst)
        } else {
            x86_ext::g_zero_i16_finite_v3(t, a, b, dst)
        }
    }
    #[inline]
    pub(crate) fn rate0_cost_i16_finite(t: Tok, llrs: &[i16], beta: &[u8]) -> u64 {
        if llrs.len() < MIN_I16 {
            scalar::rate0_cost_i16_finite(llrs, beta)
        } else {
            x86_ext::rate0_cost_i16_finite_v3(t, llrs, beta)
        }
    }
    #[inline]
    pub(crate) fn rep_costs_i16_finite(t: Tok, llrs: &[i16], beta0: &[u8]) -> (u64, u64) {
        if llrs.len() < MIN_I16 {
            scalar::rep_costs_i16_finite(llrs, beta0)
        } else {
            x86_ext::rep_costs_i16_finite_v3(t, llrs, beta0)
        }
    }
    #[inline]
    pub(crate) fn rep_costs_i16_zero_beta0(t: Tok, llrs: &[i16]) -> (u64, u64) {
        if llrs.len() < MIN_I16 {
            scalar::rep_costs_i16_zero_beta0(llrs)
        } else {
            x86_ext::rep_costs_i16_zero_beta0_v3(t, llrs)
        }
    }
    #[inline]
    pub(crate) fn rate0_zero_f_cost_and_g_zero_i16(
        t: Tok,
        a: &[i16],
        b: &[i16],
        g_dst: &mut [i16],
    ) -> u64 {
        if a.len() < MIN_I16 {
            scalar::rate0_zero_f_cost_and_g_zero_i16(a, b, g_dst)
        } else {
            x86_ext::rate0_zero_f_cost_and_g_zero_i16_v3(t, a, b, g_dst)
        }
    }
    #[inline]
    pub(crate) fn hard_parity_min_i16(
        t: Tok,
        llrs: &[i16],
        hard_out: &mut [u8],
    ) -> HardParityMinI16 {
        if llrs.len() < MIN_I16 {
            scalar::hard_parity_min_i16(llrs, hard_out)
        } else {
            x86_ext::hard_parity_min_i16_v3(t, llrs, hard_out)
        }
    }
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn extract_top_i16_batch(
        t: Tok,
        s: &[i16],
        so: &[usize],
        m: usize,
        r: usize,
        hb: &mut [u8],
        hp: &mut [u8],
        mo: &mut [(u64, u32)],
    ) {
        if m < MIN_I16 {
            scalar::extract_top_i16_batch(s, so, m, r, hb, hp, mo)
        } else {
            x86_ext::batch_i16_v3::extract_top_i16(t, s, so, m, r, hb, hp, mo)
        }
    }

    #[inline]
    pub(crate) fn f_min_sum_i32(t: Tok, a: &[i32], b: &[i32], dst: &mut [i32]) {
        if a.len() < MIN_32 {
            scalar::f_min_sum_i32(a, b, dst)
        } else {
            x86::f_min_sum_i32_v3(t, a, b, dst)
        }
    }
    #[inline]
    pub(crate) fn g_i32_finite(t: Tok, a: &[i32], b: &[i32], bits: &[u8], dst: &mut [i32]) {
        if a.len() < MIN_32 {
            scalar::g_i32_finite(a, b, bits, dst)
        } else {
            x86::g_i32_finite_v3(t, a, b, bits, dst)
        }
    }
    #[inline]
    pub(crate) fn g_zero_i32_finite(t: Tok, a: &[i32], b: &[i32], dst: &mut [i32]) {
        if a.len() < MIN_32 {
            scalar::g_zero_i32_finite(a, b, dst)
        } else {
            x86::g_zero_i32_finite_v3(t, a, b, dst)
        }
    }
    #[inline]
    pub(crate) fn rate0_cost_i32_finite(t: Tok, llrs: &[i32], beta: &[u8]) -> u64 {
        if llrs.len() < MIN_32 {
            scalar::rate0_cost_i32_finite(llrs, beta)
        } else {
            x86::rate0_cost_i32_finite_v3(t, llrs, beta)
        }
    }
    #[inline]
    pub(crate) fn rep_costs_i32_finite(t: Tok, llrs: &[i32], beta0: &[u8]) -> (u64, u64) {
        if llrs.len() < MIN_32 {
            scalar::rep_costs_i32_finite(llrs, beta0)
        } else {
            x86::rep_costs_i32_finite_v3(t, llrs, beta0)
        }
    }
    #[inline]
    pub(crate) fn rep_costs_i32_zero_beta0(t: Tok, llrs: &[i32]) -> (u64, u64) {
        if llrs.len() < MIN_32 {
            scalar::rep_costs_i32_zero_beta0(llrs)
        } else {
            x86::rep_costs_i32_zero_beta0_v3(t, llrs)
        }
    }
    #[inline]
    pub(crate) fn rate0_zero_f_cost_and_g_zero_i32(
        t: Tok,
        a: &[i32],
        b: &[i32],
        g_dst: &mut [i32],
    ) -> u64 {
        if a.len() < MIN_32 {
            scalar::rate0_zero_f_cost_and_g_zero_i32(a, b, g_dst)
        } else {
            x86::rate0_zero_f_cost_and_g_zero_i32_v3(t, a, b, g_dst)
        }
    }
    #[inline]
    pub(crate) fn hard_parity_min_i32(t: Tok, llrs: &[i32], hard_out: &mut [u8]) -> HardParityMin {
        if llrs.len() < MIN_32 {
            scalar::hard_parity_min_i32(llrs, hard_out)
        } else {
            x86::hard_parity_min_i32_v3(t, llrs, hard_out)
        }
    }
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn extract_top_i32_batch(
        t: Tok,
        s: &[i32],
        so: &[usize],
        m: usize,
        r: usize,
        hb: &mut [u8],
        hp: &mut [u8],
        mo: &mut [(u64, u32)],
    ) {
        if m < MIN_32 {
            scalar::extract_top_i32_batch(s, so, m, r, hb, hp, mo)
        } else {
            x86::batch_v3::extract_top_i32(t, s, so, m, r, hb, hp, mo)
        }
    }

    #[inline]
    pub(crate) fn f_min_sum_f32(t: Tok, a: &[f32], b: &[f32], dst: &mut [f32]) {
        if a.len() < MIN_32 {
            scalar::f_min_sum_f32(a, b, dst)
        } else {
            x86::f_min_sum_f32_v3(t, a, b, dst)
        }
    }
    #[inline]
    pub(crate) fn f_exact_into(t: Tok, a: &[f32], b: &[f32], dst: &mut [f32]) {
        if a.len() < MIN_EXACT {
            scalar::f_exact_into(a, b, dst)
        } else {
            x86_ext::f_exact_into_v3(t, a, b, dst)
        }
    }
    #[inline]
    pub(crate) fn g_f32_finite(t: Tok, a: &[f32], b: &[f32], bits: &[u8], dst: &mut [f32]) {
        if a.len() < MIN_32 {
            scalar::g_f32_finite(a, b, bits, dst)
        } else {
            x86::g_f32_finite_v3(t, a, b, bits, dst)
        }
    }
    #[inline]
    pub(crate) fn g_zero_f32_finite(t: Tok, a: &[f32], b: &[f32], dst: &mut [f32]) {
        if a.len() < MIN_32 {
            scalar::g_zero_f32_finite(a, b, dst)
        } else {
            x86::g_zero_f32_finite_v3(t, a, b, dst)
        }
    }
    #[inline]
    pub(crate) fn g_f32_exact(
        t: Tok,
        a: &[f32],
        b: &[f32],
        bits: &[u8],
        dst: &mut [f32],
    ) -> Result<(), usize> {
        if a.len() < MIN_EXACT {
            scalar::g_f32_exact(a, b, bits, dst)
        } else {
            x86_ext::g_f32_exact_v3(t, a, b, bits, dst)
        }
    }
    #[inline]
    pub(crate) fn rate0_cost_f32_finite(t: Tok, llrs: &[f32], beta: &[u8]) -> f64 {
        if llrs.len() < MIN_32 {
            scalar::rate0_cost_f32_finite(llrs, beta)
        } else {
            x86::rate0_cost_f32_finite_v3(t, llrs, beta)
        }
    }
    #[inline]
    pub(crate) fn rep_costs_f32_finite(t: Tok, llrs: &[f32], beta0: &[u8]) -> (f64, f64) {
        if llrs.len() < MIN_32 {
            scalar::rep_costs_f32_finite(llrs, beta0)
        } else {
            x86::rep_costs_f32_finite_v3(t, llrs, beta0)
        }
    }
    #[inline]
    pub(crate) fn rep_costs_f32_zero_beta0(t: Tok, llrs: &[f32]) -> (f64, f64) {
        if llrs.len() < MIN_32 {
            scalar::rep_costs_f32_zero_beta0_acc(llrs, 0.0, 0.0)
        } else {
            x86::rep_costs_f32_zero_beta0_v3(t, llrs)
        }
    }
    #[inline]
    pub(crate) fn rate0_zero_f_cost_and_g_zero_f32(
        t: Tok,
        a: &[f32],
        b: &[f32],
        g_dst: &mut [f32],
    ) -> f64 {
        if a.len() < MIN_32 {
            scalar::rate0_zero_f_cost_and_g_zero_f32(a, b, g_dst)
        } else {
            x86::rate0_zero_f_cost_and_g_zero_f32_v3(t, a, b, g_dst)
        }
    }
    #[inline]
    pub(crate) fn hard_parity_min_f32(
        t: Tok,
        llrs: &[f32],
        hard_out: &mut [u8],
    ) -> HardParityMinF32 {
        if llrs.len() < MIN_32 {
            scalar::hard_parity_min_f32(llrs, hard_out)
        } else {
            x86_ext::hard_parity_min_f32_v3(t, llrs, hard_out)
        }
    }
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn extract_top_f32_batch(
        t: Tok,
        s: &[f32],
        so: &[usize],
        m: usize,
        r: usize,
        hb: &mut [u8],
        hp: &mut [u8],
        mo: &mut [(f64, u32)],
    ) {
        if m < MIN_32 {
            scalar::extract_top_f32_batch(s, so, m, r, hb, hp, mo)
        } else {
            x86::batch_v3::extract_top_f32(t, s, so, m, r, hb, hp, mo)
        }
    }

    #[inline]
    pub(crate) fn xor_assign_u8(t: Tok, dst: &mut [u8], src: &[u8]) {
        if dst.len() < MIN_U8 {
            scalar::xor_assign_u8(dst, src)
        } else {
            x86::xor_assign_u8_v3(t, dst, src)
        }
    }

    #[inline]
    pub(crate) fn f_min_sum_i16_batch(
        t: Tok,
        s: &[i16],
        d: &mut [i16],
        so: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        if len < MIN_I16 {
            ops_scalar::f_min_sum_i16_batch((), s, d, so, doff, len)
        } else {
            x86_ext::batch_i16_v3::f_min_sum_i16(t, s, d, so, doff, len)
        }
    }
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn g_i16_finite_batch(
        t: Tok,
        s: &[i16],
        bt: &[u8],
        d: &mut [i16],
        so: &[usize],
        bo: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        if len < MIN_I16 {
            ops_scalar::g_i16_finite_batch((), s, bt, d, so, bo, doff, len)
        } else {
            x86_ext::batch_i16_v3::g_i16_finite(t, s, bt, d, so, bo, doff, len)
        }
    }
    #[inline]
    pub(crate) fn g_zero_i16_finite_batch(
        t: Tok,
        s: &[i16],
        d: &mut [i16],
        so: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        if len < MIN_I16 {
            ops_scalar::g_zero_i16_finite_batch((), s, d, so, doff, len)
        } else {
            x86_ext::batch_i16_v3::g_zero_i16_finite(t, s, d, so, doff, len)
        }
    }
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn g_rep_zero_i16_finite_batch(
        t: Tok,
        s: &[i16],
        bt: &[u8],
        d: &mut [i16],
        so: &[usize],
        bo: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        if len < MIN_I16 {
            ops_scalar::g_rep_zero_i16_finite_batch((), s, bt, d, so, bo, doff, len)
        } else {
            x86_ext::batch_i16_v3::g_rep_zero_i16_finite(t, s, bt, d, so, bo, doff, len)
        }
    }
    #[inline]
    pub(crate) fn rate0_zero_f_and_g_zero_i16_batch(
        t: Tok,
        s: &[i16],
        d: &mut [i16],
        so: &[usize],
        doff: &[usize],
        len: usize,
        c: &mut [u64],
    ) {
        if len < MIN_I16 {
            ops_scalar::rate0_zero_f_and_g_zero_i16_batch((), s, d, so, doff, len, c)
        } else {
            x86_ext::batch_i16_v3::rate0_zero_f_and_g_zero_i16(t, s, d, so, doff, len, c)
        }
    }
    #[inline]
    pub(crate) fn rep_costs_i16_finite_batch(
        t: Tok,
        s: &[i16],
        so: &[usize],
        b0: Option<&[u8]>,
        len: usize,
        c: &mut [(u64, u64)],
    ) {
        if len < MIN_I16 {
            ops_scalar::rep_costs_i16_finite_batch((), s, so, b0, len, c)
        } else {
            x86_ext::batch_i16_v3::rep_costs_i16_finite(t, s, so, b0, len, c)
        }
    }

    #[inline]
    pub(crate) fn f_min_sum_i32_batch(
        t: Tok,
        s: &[i32],
        d: &mut [i32],
        so: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        if len < MIN_32 {
            ops_scalar::f_min_sum_i32_batch((), s, d, so, doff, len)
        } else {
            x86::batch_v3::f_min_sum_i32(t, s, d, so, doff, len)
        }
    }
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn g_i32_finite_batch(
        t: Tok,
        s: &[i32],
        bt: &[u8],
        d: &mut [i32],
        so: &[usize],
        bo: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        if len < MIN_32 {
            ops_scalar::g_i32_finite_batch((), s, bt, d, so, bo, doff, len)
        } else {
            x86::batch_v3::g_i32_finite(t, s, bt, d, so, bo, doff, len)
        }
    }
    #[inline]
    pub(crate) fn g_zero_i32_finite_batch(
        t: Tok,
        s: &[i32],
        d: &mut [i32],
        so: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        if len < MIN_32 {
            ops_scalar::g_zero_i32_finite_batch((), s, d, so, doff, len)
        } else {
            x86::batch_v3::g_zero_i32_finite(t, s, d, so, doff, len)
        }
    }
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn g_rep_zero_i32_finite_batch(
        t: Tok,
        s: &[i32],
        bt: &[u8],
        d: &mut [i32],
        so: &[usize],
        bo: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        if len < MIN_32 {
            ops_scalar::g_rep_zero_i32_finite_batch((), s, bt, d, so, bo, doff, len)
        } else {
            x86::batch_v3::g_rep_zero_i32_finite(t, s, bt, d, so, bo, doff, len)
        }
    }
    #[inline]
    pub(crate) fn rate0_zero_f_and_g_zero_i32_batch(
        t: Tok,
        s: &[i32],
        d: &mut [i32],
        so: &[usize],
        doff: &[usize],
        len: usize,
        c: &mut [u64],
    ) {
        if len < MIN_32 {
            ops_scalar::rate0_zero_f_and_g_zero_i32_batch((), s, d, so, doff, len, c)
        } else {
            x86::batch_v3::rate0_zero_f_and_g_zero_i32(t, s, d, so, doff, len, c)
        }
    }
    #[inline]
    pub(crate) fn rep_costs_i32_finite_batch(
        t: Tok,
        s: &[i32],
        so: &[usize],
        b0: Option<&[u8]>,
        len: usize,
        c: &mut [(u64, u64)],
    ) {
        if len < MIN_32 {
            ops_scalar::rep_costs_i32_finite_batch((), s, so, b0, len, c)
        } else {
            x86::batch_v3::rep_costs_i32_finite(t, s, so, b0, len, c)
        }
    }

    #[inline]
    pub(crate) fn f_min_sum_f32_batch(
        t: Tok,
        s: &[f32],
        d: &mut [f32],
        so: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        if len < MIN_32 {
            ops_scalar::f_min_sum_f32_batch((), s, d, so, doff, len)
        } else {
            x86::batch_v3::f_min_sum_f32(t, s, d, so, doff, len)
        }
    }
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn g_f32_finite_batch(
        t: Tok,
        s: &[f32],
        bt: &[u8],
        d: &mut [f32],
        so: &[usize],
        bo: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        if len < MIN_32 {
            ops_scalar::g_f32_finite_batch((), s, bt, d, so, bo, doff, len)
        } else {
            x86::batch_v3::g_f32_finite(t, s, bt, d, so, bo, doff, len)
        }
    }
    #[inline]
    pub(crate) fn g_zero_f32_finite_batch(
        t: Tok,
        s: &[f32],
        d: &mut [f32],
        so: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        if len < MIN_32 {
            ops_scalar::g_zero_f32_finite_batch((), s, d, so, doff, len)
        } else {
            x86::batch_v3::g_zero_f32_finite(t, s, d, so, doff, len)
        }
    }
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn g_rep_zero_f32_finite_batch(
        t: Tok,
        s: &[f32],
        bt: &[u8],
        d: &mut [f32],
        so: &[usize],
        bo: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        if len < MIN_32 {
            ops_scalar::g_rep_zero_f32_finite_batch((), s, bt, d, so, bo, doff, len)
        } else {
            x86::batch_v3::g_rep_zero_f32_finite(t, s, bt, d, so, bo, doff, len)
        }
    }
    #[inline]
    pub(crate) fn rate0_zero_f_and_g_zero_f32_batch(
        t: Tok,
        s: &[f32],
        d: &mut [f32],
        so: &[usize],
        doff: &[usize],
        len: usize,
        c: &mut [f64],
    ) {
        if len < MIN_32 {
            ops_scalar::rate0_zero_f_and_g_zero_f32_batch((), s, d, so, doff, len, c)
        } else {
            x86::batch_v3::rate0_zero_f_and_g_zero_f32(t, s, d, so, doff, len, c)
        }
    }
    #[inline]
    pub(crate) fn rep_costs_f32_finite_batch(
        t: Tok,
        s: &[f32],
        so: &[usize],
        b0: Option<&[u8]>,
        len: usize,
        c: &mut [(f64, f64)],
    ) {
        if len < MIN_32 {
            ops_scalar::rep_costs_f32_finite_batch((), s, so, b0, len, c)
        } else {
            x86::batch_v3::rep_costs_f32_finite(t, s, so, b0, len, c)
        }
    }
}

#[cfg(all(feature = "simd512", target_arch = "x86_64"))]
pub(crate) mod ops_v4 {
    use super::*;
    use archmage::X64V4Token as Tok;

    const MIN_I16: usize = 64;
    const MIN_32: usize = 16;
    const MIN_U8: usize = 64;
    const MIN_EXACT: usize = 8;

    #[inline]
    pub(crate) fn f_min_sum_i16(t: Tok, a: &[i16], b: &[i16], dst: &mut [i16]) {
        if a.len() < MIN_I16 {
            ops_v3::f_min_sum_i16(t.v3(), a, b, dst)
        } else {
            x86_ext::f_min_sum_i16_v4(t, a, b, dst)
        }
    }
    #[inline]
    pub(crate) fn g_i16_finite(t: Tok, a: &[i16], b: &[i16], bits: &[u8], dst: &mut [i16]) {
        if a.len() < MIN_I16 {
            ops_v3::g_i16_finite(t.v3(), a, b, bits, dst)
        } else {
            x86_ext::g_i16_finite_v4(t, a, b, bits, dst)
        }
    }
    #[inline]
    pub(crate) fn g_zero_i16_finite(t: Tok, a: &[i16], b: &[i16], dst: &mut [i16]) {
        if a.len() < MIN_I16 {
            ops_v3::g_zero_i16_finite(t.v3(), a, b, dst)
        } else {
            x86_ext::g_zero_i16_finite_v4(t, a, b, dst)
        }
    }
    #[inline]
    pub(crate) fn rate0_cost_i16_finite(t: Tok, llrs: &[i16], beta: &[u8]) -> u64 {
        if llrs.len() < MIN_I16 {
            ops_v3::rate0_cost_i16_finite(t.v3(), llrs, beta)
        } else {
            x86_ext::rate0_cost_i16_finite_v4(t, llrs, beta)
        }
    }
    #[inline]
    pub(crate) fn rep_costs_i16_finite(t: Tok, llrs: &[i16], beta0: &[u8]) -> (u64, u64) {
        if llrs.len() < MIN_I16 {
            ops_v3::rep_costs_i16_finite(t.v3(), llrs, beta0)
        } else {
            x86_ext::rep_costs_i16_finite_v4(t, llrs, beta0)
        }
    }
    #[inline]
    pub(crate) fn rep_costs_i16_zero_beta0(t: Tok, llrs: &[i16]) -> (u64, u64) {
        if llrs.len() < MIN_I16 {
            ops_v3::rep_costs_i16_zero_beta0(t.v3(), llrs)
        } else {
            x86_ext::rep_costs_i16_zero_beta0_v4(t, llrs)
        }
    }
    #[inline]
    pub(crate) fn rate0_zero_f_cost_and_g_zero_i16(
        t: Tok,
        a: &[i16],
        b: &[i16],
        g_dst: &mut [i16],
    ) -> u64 {
        if a.len() < MIN_I16 {
            ops_v3::rate0_zero_f_cost_and_g_zero_i16(t.v3(), a, b, g_dst)
        } else {
            x86_ext::rate0_zero_f_cost_and_g_zero_i16_v4(t, a, b, g_dst)
        }
    }
    #[inline]
    pub(crate) fn hard_parity_min_i16(
        t: Tok,
        llrs: &[i16],
        hard_out: &mut [u8],
    ) -> HardParityMinI16 {
        if llrs.len() < MIN_I16 {
            ops_v3::hard_parity_min_i16(t.v3(), llrs, hard_out)
        } else {
            x86_ext::hard_parity_min_i16_v4(t, llrs, hard_out)
        }
    }
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn extract_top_i16_batch(
        t: Tok,
        s: &[i16],
        so: &[usize],
        m: usize,
        r: usize,
        hb: &mut [u8],
        hp: &mut [u8],
        mo: &mut [(u64, u32)],
    ) {
        if m < MIN_I16 {
            ops_v3::extract_top_i16_batch(t.v3(), s, so, m, r, hb, hp, mo)
        } else {
            x86_ext::batch_i16_v4::extract_top_i16(t, s, so, m, r, hb, hp, mo)
        }
    }

    #[inline]
    pub(crate) fn f_min_sum_i32(t: Tok, a: &[i32], b: &[i32], dst: &mut [i32]) {
        if a.len() < MIN_32 {
            ops_v3::f_min_sum_i32(t.v3(), a, b, dst)
        } else {
            x86::f_min_sum_i32_v4(t, a, b, dst)
        }
    }
    #[inline]
    pub(crate) fn g_i32_finite(t: Tok, a: &[i32], b: &[i32], bits: &[u8], dst: &mut [i32]) {
        if a.len() < MIN_32 {
            ops_v3::g_i32_finite(t.v3(), a, b, bits, dst)
        } else {
            x86::g_i32_finite_v4(t, a, b, bits, dst)
        }
    }
    #[inline]
    pub(crate) fn g_zero_i32_finite(t: Tok, a: &[i32], b: &[i32], dst: &mut [i32]) {
        if a.len() < MIN_32 {
            ops_v3::g_zero_i32_finite(t.v3(), a, b, dst)
        } else {
            x86::g_zero_i32_finite_v4(t, a, b, dst)
        }
    }
    #[inline]
    pub(crate) fn rate0_cost_i32_finite(t: Tok, llrs: &[i32], beta: &[u8]) -> u64 {
        if llrs.len() < MIN_32 {
            ops_v3::rate0_cost_i32_finite(t.v3(), llrs, beta)
        } else {
            x86::rate0_cost_i32_finite_v4(t, llrs, beta)
        }
    }
    #[inline]
    pub(crate) fn rep_costs_i32_finite(t: Tok, llrs: &[i32], beta0: &[u8]) -> (u64, u64) {
        if llrs.len() < MIN_32 {
            ops_v3::rep_costs_i32_finite(t.v3(), llrs, beta0)
        } else {
            x86::rep_costs_i32_finite_v4(t, llrs, beta0)
        }
    }
    #[inline]
    pub(crate) fn rep_costs_i32_zero_beta0(t: Tok, llrs: &[i32]) -> (u64, u64) {
        if llrs.len() < MIN_32 {
            ops_v3::rep_costs_i32_zero_beta0(t.v3(), llrs)
        } else {
            x86::rep_costs_i32_zero_beta0_v4(t, llrs)
        }
    }
    #[inline]
    pub(crate) fn rate0_zero_f_cost_and_g_zero_i32(
        t: Tok,
        a: &[i32],
        b: &[i32],
        g_dst: &mut [i32],
    ) -> u64 {
        if a.len() < MIN_32 {
            ops_v3::rate0_zero_f_cost_and_g_zero_i32(t.v3(), a, b, g_dst)
        } else {
            x86::rate0_zero_f_cost_and_g_zero_i32_v4(t, a, b, g_dst)
        }
    }
    #[inline]
    pub(crate) fn hard_parity_min_i32(t: Tok, llrs: &[i32], hard_out: &mut [u8]) -> HardParityMin {
        if llrs.len() < MIN_32 {
            ops_v3::hard_parity_min_i32(t.v3(), llrs, hard_out)
        } else {
            x86::hard_parity_min_i32_v4(t, llrs, hard_out)
        }
    }
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn extract_top_i32_batch(
        t: Tok,
        s: &[i32],
        so: &[usize],
        m: usize,
        r: usize,
        hb: &mut [u8],
        hp: &mut [u8],
        mo: &mut [(u64, u32)],
    ) {
        if m < MIN_32 {
            ops_v3::extract_top_i32_batch(t.v3(), s, so, m, r, hb, hp, mo)
        } else {
            x86::batch_v4::extract_top_i32(t, s, so, m, r, hb, hp, mo)
        }
    }

    #[inline]
    pub(crate) fn f_min_sum_f32(t: Tok, a: &[f32], b: &[f32], dst: &mut [f32]) {
        if a.len() < MIN_32 {
            ops_v3::f_min_sum_f32(t.v3(), a, b, dst)
        } else {
            x86::f_min_sum_f32_v4(t, a, b, dst)
        }
    }
    #[inline]
    pub(crate) fn f_exact_into(t: Tok, a: &[f32], b: &[f32], dst: &mut [f32]) {
        if a.len() < MIN_EXACT {
            ops_v3::f_exact_into(t.v3(), a, b, dst)
        } else {
            x86_ext::f_exact_into_v4(t, a, b, dst)
        }
    }
    #[inline]
    pub(crate) fn g_f32_finite(t: Tok, a: &[f32], b: &[f32], bits: &[u8], dst: &mut [f32]) {
        if a.len() < MIN_32 {
            ops_v3::g_f32_finite(t.v3(), a, b, bits, dst)
        } else {
            x86::g_f32_finite_v4(t, a, b, bits, dst)
        }
    }
    #[inline]
    pub(crate) fn g_zero_f32_finite(t: Tok, a: &[f32], b: &[f32], dst: &mut [f32]) {
        if a.len() < MIN_32 {
            ops_v3::g_zero_f32_finite(t.v3(), a, b, dst)
        } else {
            x86::g_zero_f32_finite_v4(t, a, b, dst)
        }
    }
    #[inline]
    pub(crate) fn g_f32_exact(
        t: Tok,
        a: &[f32],
        b: &[f32],
        bits: &[u8],
        dst: &mut [f32],
    ) -> Result<(), usize> {
        if a.len() < MIN_EXACT {
            ops_v3::g_f32_exact(t.v3(), a, b, bits, dst)
        } else {
            x86_ext::g_f32_exact_v4(t, a, b, bits, dst)
        }
    }
    #[inline]
    pub(crate) fn rate0_cost_f32_finite(t: Tok, llrs: &[f32], beta: &[u8]) -> f64 {
        if llrs.len() < MIN_32 {
            ops_v3::rate0_cost_f32_finite(t.v3(), llrs, beta)
        } else {
            x86::rate0_cost_f32_finite_v4(t, llrs, beta)
        }
    }
    #[inline]
    pub(crate) fn rep_costs_f32_finite(t: Tok, llrs: &[f32], beta0: &[u8]) -> (f64, f64) {
        if llrs.len() < MIN_32 {
            ops_v3::rep_costs_f32_finite(t.v3(), llrs, beta0)
        } else {
            x86::rep_costs_f32_finite_v4(t, llrs, beta0)
        }
    }
    #[inline]
    pub(crate) fn rep_costs_f32_zero_beta0(t: Tok, llrs: &[f32]) -> (f64, f64) {
        if llrs.len() < MIN_32 {
            ops_v3::rep_costs_f32_zero_beta0(t.v3(), llrs)
        } else {
            x86::rep_costs_f32_zero_beta0_v4(t, llrs)
        }
    }
    #[inline]
    pub(crate) fn rate0_zero_f_cost_and_g_zero_f32(
        t: Tok,
        a: &[f32],
        b: &[f32],
        g_dst: &mut [f32],
    ) -> f64 {
        if a.len() < MIN_32 {
            ops_v3::rate0_zero_f_cost_and_g_zero_f32(t.v3(), a, b, g_dst)
        } else {
            x86::rate0_zero_f_cost_and_g_zero_f32_v4(t, a, b, g_dst)
        }
    }
    #[inline]
    pub(crate) fn hard_parity_min_f32(
        t: Tok,
        llrs: &[f32],
        hard_out: &mut [u8],
    ) -> HardParityMinF32 {
        if llrs.len() < MIN_32 {
            ops_v3::hard_parity_min_f32(t.v3(), llrs, hard_out)
        } else {
            x86_ext::hard_parity_min_f32_v4(t, llrs, hard_out)
        }
    }
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn extract_top_f32_batch(
        t: Tok,
        s: &[f32],
        so: &[usize],
        m: usize,
        r: usize,
        hb: &mut [u8],
        hp: &mut [u8],
        mo: &mut [(f64, u32)],
    ) {
        if m < MIN_32 {
            ops_v3::extract_top_f32_batch(t.v3(), s, so, m, r, hb, hp, mo)
        } else {
            x86::batch_v4::extract_top_f32(t, s, so, m, r, hb, hp, mo)
        }
    }

    #[inline]
    pub(crate) fn xor_assign_u8(t: Tok, dst: &mut [u8], src: &[u8]) {
        if dst.len() < MIN_U8 {
            ops_v3::xor_assign_u8(t.v3(), dst, src)
        } else {
            x86::xor_assign_u8_v4(t, dst, src)
        }
    }

    #[inline]
    pub(crate) fn f_min_sum_i16_batch(
        t: Tok,
        s: &[i16],
        d: &mut [i16],
        so: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        if len < MIN_I16 {
            ops_v3::f_min_sum_i16_batch(t.v3(), s, d, so, doff, len)
        } else {
            x86_ext::batch_i16_v4::f_min_sum_i16(t, s, d, so, doff, len)
        }
    }
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn g_i16_finite_batch(
        t: Tok,
        s: &[i16],
        bt: &[u8],
        d: &mut [i16],
        so: &[usize],
        bo: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        if len < MIN_I16 {
            ops_v3::g_i16_finite_batch(t.v3(), s, bt, d, so, bo, doff, len)
        } else {
            x86_ext::batch_i16_v4::g_i16_finite(t, s, bt, d, so, bo, doff, len)
        }
    }
    #[inline]
    pub(crate) fn g_zero_i16_finite_batch(
        t: Tok,
        s: &[i16],
        d: &mut [i16],
        so: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        if len < MIN_I16 {
            ops_v3::g_zero_i16_finite_batch(t.v3(), s, d, so, doff, len)
        } else {
            x86_ext::batch_i16_v4::g_zero_i16_finite(t, s, d, so, doff, len)
        }
    }
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn g_rep_zero_i16_finite_batch(
        t: Tok,
        s: &[i16],
        bt: &[u8],
        d: &mut [i16],
        so: &[usize],
        bo: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        if len < MIN_I16 {
            ops_v3::g_rep_zero_i16_finite_batch(t.v3(), s, bt, d, so, bo, doff, len)
        } else {
            x86_ext::batch_i16_v4::g_rep_zero_i16_finite(t, s, bt, d, so, bo, doff, len)
        }
    }
    #[inline]
    pub(crate) fn rate0_zero_f_and_g_zero_i16_batch(
        t: Tok,
        s: &[i16],
        d: &mut [i16],
        so: &[usize],
        doff: &[usize],
        len: usize,
        c: &mut [u64],
    ) {
        if len < MIN_I16 {
            ops_v3::rate0_zero_f_and_g_zero_i16_batch(t.v3(), s, d, so, doff, len, c)
        } else {
            x86_ext::batch_i16_v4::rate0_zero_f_and_g_zero_i16(t, s, d, so, doff, len, c)
        }
    }
    #[inline]
    pub(crate) fn rep_costs_i16_finite_batch(
        t: Tok,
        s: &[i16],
        so: &[usize],
        b0: Option<&[u8]>,
        len: usize,
        c: &mut [(u64, u64)],
    ) {
        if len < MIN_I16 {
            ops_v3::rep_costs_i16_finite_batch(t.v3(), s, so, b0, len, c)
        } else {
            x86_ext::batch_i16_v4::rep_costs_i16_finite(t, s, so, b0, len, c)
        }
    }

    #[inline]
    pub(crate) fn f_min_sum_i32_batch(
        t: Tok,
        s: &[i32],
        d: &mut [i32],
        so: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        if len < MIN_32 {
            ops_v3::f_min_sum_i32_batch(t.v3(), s, d, so, doff, len)
        } else {
            x86::batch_v4::f_min_sum_i32(t, s, d, so, doff, len)
        }
    }
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn g_i32_finite_batch(
        t: Tok,
        s: &[i32],
        bt: &[u8],
        d: &mut [i32],
        so: &[usize],
        bo: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        if len < MIN_32 {
            ops_v3::g_i32_finite_batch(t.v3(), s, bt, d, so, bo, doff, len)
        } else {
            x86::batch_v4::g_i32_finite(t, s, bt, d, so, bo, doff, len)
        }
    }
    #[inline]
    pub(crate) fn g_zero_i32_finite_batch(
        t: Tok,
        s: &[i32],
        d: &mut [i32],
        so: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        if len < MIN_32 {
            ops_v3::g_zero_i32_finite_batch(t.v3(), s, d, so, doff, len)
        } else {
            x86::batch_v4::g_zero_i32_finite(t, s, d, so, doff, len)
        }
    }
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn g_rep_zero_i32_finite_batch(
        t: Tok,
        s: &[i32],
        bt: &[u8],
        d: &mut [i32],
        so: &[usize],
        bo: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        if len < MIN_32 {
            ops_v3::g_rep_zero_i32_finite_batch(t.v3(), s, bt, d, so, bo, doff, len)
        } else {
            x86::batch_v4::g_rep_zero_i32_finite(t, s, bt, d, so, bo, doff, len)
        }
    }
    #[inline]
    pub(crate) fn rate0_zero_f_and_g_zero_i32_batch(
        t: Tok,
        s: &[i32],
        d: &mut [i32],
        so: &[usize],
        doff: &[usize],
        len: usize,
        c: &mut [u64],
    ) {
        if len < MIN_32 {
            ops_v3::rate0_zero_f_and_g_zero_i32_batch(t.v3(), s, d, so, doff, len, c)
        } else {
            x86::batch_v4::rate0_zero_f_and_g_zero_i32(t, s, d, so, doff, len, c)
        }
    }
    #[inline]
    pub(crate) fn rep_costs_i32_finite_batch(
        t: Tok,
        s: &[i32],
        so: &[usize],
        b0: Option<&[u8]>,
        len: usize,
        c: &mut [(u64, u64)],
    ) {
        if len < MIN_32 {
            ops_v3::rep_costs_i32_finite_batch(t.v3(), s, so, b0, len, c)
        } else {
            x86::batch_v4::rep_costs_i32_finite(t, s, so, b0, len, c)
        }
    }

    #[inline]
    pub(crate) fn f_min_sum_f32_batch(
        t: Tok,
        s: &[f32],
        d: &mut [f32],
        so: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        if len < MIN_32 {
            ops_v3::f_min_sum_f32_batch(t.v3(), s, d, so, doff, len)
        } else {
            x86::batch_v4::f_min_sum_f32(t, s, d, so, doff, len)
        }
    }
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn g_f32_finite_batch(
        t: Tok,
        s: &[f32],
        bt: &[u8],
        d: &mut [f32],
        so: &[usize],
        bo: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        if len < MIN_32 {
            ops_v3::g_f32_finite_batch(t.v3(), s, bt, d, so, bo, doff, len)
        } else {
            x86::batch_v4::g_f32_finite(t, s, bt, d, so, bo, doff, len)
        }
    }
    #[inline]
    pub(crate) fn g_zero_f32_finite_batch(
        t: Tok,
        s: &[f32],
        d: &mut [f32],
        so: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        if len < MIN_32 {
            ops_v3::g_zero_f32_finite_batch(t.v3(), s, d, so, doff, len)
        } else {
            x86::batch_v4::g_zero_f32_finite(t, s, d, so, doff, len)
        }
    }
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn g_rep_zero_f32_finite_batch(
        t: Tok,
        s: &[f32],
        bt: &[u8],
        d: &mut [f32],
        so: &[usize],
        bo: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        if len < MIN_32 {
            ops_v3::g_rep_zero_f32_finite_batch(t.v3(), s, bt, d, so, bo, doff, len)
        } else {
            x86::batch_v4::g_rep_zero_f32_finite(t, s, bt, d, so, bo, doff, len)
        }
    }
    #[inline]
    pub(crate) fn rate0_zero_f_and_g_zero_f32_batch(
        t: Tok,
        s: &[f32],
        d: &mut [f32],
        so: &[usize],
        doff: &[usize],
        len: usize,
        c: &mut [f64],
    ) {
        if len < MIN_32 {
            ops_v3::rate0_zero_f_and_g_zero_f32_batch(t.v3(), s, d, so, doff, len, c)
        } else {
            x86::batch_v4::rate0_zero_f_and_g_zero_f32(t, s, d, so, doff, len, c)
        }
    }
    #[inline]
    pub(crate) fn rep_costs_f32_finite_batch(
        t: Tok,
        s: &[f32],
        so: &[usize],
        b0: Option<&[u8]>,
        len: usize,
        c: &mut [(f64, f64)],
    ) {
        if len < MIN_32 {
            ops_v3::rep_costs_f32_finite_batch(t.v3(), s, so, b0, len, c)
        } else {
            x86::batch_v4::rep_costs_f32_finite(t, s, so, b0, len, c)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arith::I32_FINITE_MAX;
    use alloc::vec;

    macro_rules! check_fast_zero_with {
        ($ops:ident, $tok:expr, $a_i32:expr, $b_i32:expr, $a_f32:expr, $b_f32:expr, $beta:expr, $len:expr) => {{
            let len = $len;
            let mut g_got_i = vec![0i32; len];
            let mut g_exp_i = vec![0i32; len];
            $ops::g_zero_i32_finite($tok, $a_i32, $b_i32, &mut g_got_i);
            scalar::g_zero_i32_finite($a_i32, $b_i32, &mut g_exp_i);
            assert_eq!(g_got_i, g_exp_i);

            let mut fg_got_i = vec![0i32; len];
            let mut fg_exp_i = vec![0i32; len];
            let c_got_i =
                $ops::rate0_zero_f_cost_and_g_zero_i32($tok, $a_i32, $b_i32, &mut fg_got_i);
            let c_exp_i = scalar::rate0_zero_f_cost_and_g_zero_i32($a_i32, $b_i32, &mut fg_exp_i);
            assert_eq!(fg_got_i, fg_exp_i);
            assert_eq!(c_got_i, c_exp_i);

            let mut g_got_f = vec![0.0f32; len];
            let mut g_exp_f = vec![0.0f32; len];
            $ops::g_zero_f32_finite($tok, $a_f32, $b_f32, &mut g_got_f);
            scalar::g_zero_f32_finite($a_f32, $b_f32, &mut g_exp_f);
            for (g, e) in g_got_f.iter().zip(&g_exp_f) {
                assert_eq!(g.to_bits(), e.to_bits());
            }

            let mut fg_got_f = vec![0.0f32; len];
            let mut fg_exp_f = vec![0.0f32; len];
            let c_got_f =
                $ops::rate0_zero_f_cost_and_g_zero_f32($tok, $a_f32, $b_f32, &mut fg_got_f);
            let c_exp_f = scalar::rate0_zero_f_cost_and_g_zero_f32($a_f32, $b_f32, &mut fg_exp_f);
            for (g, e) in fg_got_f.iter().zip(&fg_exp_f) {
                assert_eq!(g.to_bits(), e.to_bits());
            }
            assert_eq!(c_got_f.to_bits(), c_exp_f.to_bits());

            // Verify fused matches separate f_min_sum + rate0_cost + g_zero on dyadic inputs
            let dy_a: alloc::vec::Vec<f32> = (0..len)
                .map(|i| f32::from(i16::try_from((i * 7) % 19).unwrap() - 9) * 0.25)
                .collect();
            let dy_b: alloc::vec::Vec<f32> = (0..len)
                .map(|i| f32::from(i16::try_from((i * 11) % 23).unwrap() - 11) * 0.25)
                .collect();
            let mut f_tmp = vec![0.0f32; len];
            let zeros = vec![0u8; len];
            $ops::f_min_sum_f32($tok, &dy_a, &dy_b, &mut f_tmp);
            let sep_cost = $ops::rate0_cost_f32_finite($tok, &f_tmp, &zeros);
            let mut fg_dy = vec![0.0f32; len];
            let fus_cost = $ops::rate0_zero_f_cost_and_g_zero_f32($tok, &dy_a, &dy_b, &mut fg_dy);
            assert_eq!(fus_cost.to_bits(), sep_cost.to_bits());

            let r0_got = $ops::rate0_cost_f32_finite($tok, $a_f32, $beta);
            let r0_exp = scalar::rate0_cost_f32_finite($a_f32, $beta);
            assert_eq!(r0_got.to_bits(), r0_exp.to_bits());

            let (rp0_got, rp1_got) = $ops::rep_costs_f32_finite($tok, $a_f32, $beta);
            let (rp0_exp, rp1_exp) = scalar::rep_costs_f32_finite($a_f32, $beta);
            assert_eq!(rp0_got.to_bits(), rp0_exp.to_bits());
            assert_eq!(rp1_got.to_bits(), rp1_exp.to_bits());
        }};
    }

    #[cfg(all(feature = "simd512", target_arch = "x86_64"))]
    fn check_fast_zero_v4(
        _t: archmage::X64V4Token,
        ai: &[i32],
        bi: &[i32],
        af: &[f32],
        bf: &[f32],
        beta: &[u8],
        len: usize,
    ) {
        check_fast_zero_with!(ops_v4, _t, ai, bi, af, bf, beta, len);
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    fn check_fast_zero_v3(
        _t: archmage::X64V3Token,
        ai: &[i32],
        bi: &[i32],
        af: &[f32],
        bf: &[f32],
        beta: &[u8],
        len: usize,
    ) {
        check_fast_zero_with!(ops_v3, _t, ai, bi, af, bf, beta, len);
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    fn check_fast_zero_v2(
        _t: archmage::X64V2Token,
        ai: &[i32],
        bi: &[i32],
        af: &[f32],
        bf: &[f32],
        beta: &[u8],
        len: usize,
    ) {
        check_fast_zero_with!(ops_v2, _t, ai, bi, af, bf, beta, len);
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    fn check_fast_zero_v1(
        _t: archmage::X64V1Token,
        ai: &[i32],
        bi: &[i32],
        af: &[f32],
        bf: &[f32],
        beta: &[u8],
        len: usize,
    ) {
        check_fast_zero_with!(ops_v1, _t, ai, bi, af, bf, beta, len);
    }

    macro_rules! check_batched_with {
        ($ops:ident, $tok:expr, $src_f:expr, $src_i:expr, $beta_g:expr, $beta_rep:expr, $src_offs:expr, $beta_offs:expr, $dst_offs:expr, $paths:expr, $len:expr) => {{
            let (paths, len) = ($paths, $len);
            let mut dst_got_f = vec![0.0f32; paths * len];
            let mut dst_exp_f = vec![0.0f32; paths * len];
            let mut dst_got_i = vec![0i32; paths * len];
            let mut dst_exp_i = vec![0i32; paths * len];

            $ops::f_min_sum_f32_batch($tok, $src_f, &mut dst_got_f, $src_offs, $dst_offs, len);
            ops_scalar::f_min_sum_f32_batch((), $src_f, &mut dst_exp_f, $src_offs, $dst_offs, len);
            for (g, e) in dst_got_f.iter().zip(&dst_exp_f) {
                assert_eq!(g.to_bits(), e.to_bits());
            }

            $ops::f_min_sum_i32_batch($tok, $src_i, &mut dst_got_i, $src_offs, $dst_offs, len);
            ops_scalar::f_min_sum_i32_batch((), $src_i, &mut dst_exp_i, $src_offs, $dst_offs, len);
            assert_eq!(dst_got_i, dst_exp_i);

            $ops::g_f32_finite_batch(
                $tok,
                $src_f,
                $beta_g,
                &mut dst_got_f,
                $src_offs,
                $beta_offs,
                $dst_offs,
                len,
            );
            ops_scalar::g_f32_finite_batch(
                (),
                $src_f,
                $beta_g,
                &mut dst_exp_f,
                $src_offs,
                $beta_offs,
                $dst_offs,
                len,
            );
            for (g, e) in dst_got_f.iter().zip(&dst_exp_f) {
                assert_eq!(g.to_bits(), e.to_bits());
            }

            $ops::g_i32_finite_batch(
                $tok,
                $src_i,
                $beta_g,
                &mut dst_got_i,
                $src_offs,
                $beta_offs,
                $dst_offs,
                len,
            );
            ops_scalar::g_i32_finite_batch(
                (),
                $src_i,
                $beta_g,
                &mut dst_exp_i,
                $src_offs,
                $beta_offs,
                $dst_offs,
                len,
            );
            assert_eq!(dst_got_i, dst_exp_i);

            $ops::g_zero_f32_finite_batch($tok, $src_f, &mut dst_got_f, $src_offs, $dst_offs, len);
            ops_scalar::g_zero_f32_finite_batch(
                (),
                $src_f,
                &mut dst_exp_f,
                $src_offs,
                $dst_offs,
                len,
            );
            for (g, e) in dst_got_f.iter().zip(&dst_exp_f) {
                assert_eq!(g.to_bits(), e.to_bits());
            }

            $ops::g_zero_i32_finite_batch($tok, $src_i, &mut dst_got_i, $src_offs, $dst_offs, len);
            ops_scalar::g_zero_i32_finite_batch(
                (),
                $src_i,
                &mut dst_exp_i,
                $src_offs,
                $dst_offs,
                len,
            );
            assert_eq!(dst_got_i, dst_exp_i);

            $ops::g_rep_zero_f32_finite_batch(
                $tok,
                $src_f,
                $beta_g,
                &mut dst_got_f,
                $src_offs,
                $beta_offs,
                $dst_offs,
                len,
            );
            ops_scalar::g_rep_zero_f32_finite_batch(
                (),
                $src_f,
                $beta_g,
                &mut dst_exp_f,
                $src_offs,
                $beta_offs,
                $dst_offs,
                len,
            );
            for (g, e) in dst_got_f.iter().zip(&dst_exp_f) {
                assert_eq!(g.to_bits(), e.to_bits());
            }

            $ops::g_rep_zero_i32_finite_batch(
                $tok,
                $src_i,
                $beta_g,
                &mut dst_got_i,
                $src_offs,
                $beta_offs,
                $dst_offs,
                len,
            );
            ops_scalar::g_rep_zero_i32_finite_batch(
                (),
                $src_i,
                $beta_g,
                &mut dst_exp_i,
                $src_offs,
                $beta_offs,
                $dst_offs,
                len,
            );
            assert_eq!(dst_got_i, dst_exp_i);

            let mut c_got_f = vec![0.0f64; paths];
            let mut c_exp_f = vec![0.0f64; paths];
            $ops::rate0_zero_f_and_g_zero_f32_batch(
                $tok,
                $src_f,
                &mut dst_got_f,
                $src_offs,
                $dst_offs,
                len,
                &mut c_got_f,
            );
            ops_scalar::rate0_zero_f_and_g_zero_f32_batch(
                (),
                $src_f,
                &mut dst_exp_f,
                $src_offs,
                $dst_offs,
                len,
                &mut c_exp_f,
            );
            for (g, e) in dst_got_f.iter().zip(&dst_exp_f) {
                assert_eq!(g.to_bits(), e.to_bits());
            }
            for (g, e) in c_got_f.iter().zip(&c_exp_f) {
                assert_eq!(g.to_bits(), e.to_bits());
            }

            let mut c_got_i = vec![0u64; paths];
            let mut c_exp_i = vec![0u64; paths];
            $ops::rate0_zero_f_and_g_zero_i32_batch(
                $tok,
                $src_i,
                &mut dst_got_i,
                $src_offs,
                $dst_offs,
                len,
                &mut c_got_i,
            );
            ops_scalar::rate0_zero_f_and_g_zero_i32_batch(
                (),
                $src_i,
                &mut dst_exp_i,
                $src_offs,
                $dst_offs,
                len,
                &mut c_exp_i,
            );
            assert_eq!(dst_got_i, dst_exp_i);
            assert_eq!(c_got_i, c_exp_i);

            for opt_b in [None, Some($beta_rep)] {
                let mut rc_got_f = vec![(0.0f64, 0.0f64); paths];
                let mut rc_exp_f = vec![(0.0f64, 0.0f64); paths];
                $ops::rep_costs_f32_finite_batch(
                    $tok,
                    $src_f,
                    $src_offs,
                    opt_b,
                    len,
                    &mut rc_got_f,
                );
                ops_scalar::rep_costs_f32_finite_batch(
                    (),
                    $src_f,
                    $src_offs,
                    opt_b,
                    len,
                    &mut rc_exp_f,
                );
                for (g, e) in rc_got_f.iter().zip(&rc_exp_f) {
                    assert_eq!(g.0.to_bits(), e.0.to_bits());
                    assert_eq!(g.1.to_bits(), e.1.to_bits());
                }

                let mut rc_got_i = vec![(0u64, 0u64); paths];
                let mut rc_exp_i = vec![(0u64, 0u64); paths];
                $ops::rep_costs_i32_finite_batch(
                    $tok,
                    $src_i,
                    $src_offs,
                    opt_b,
                    len,
                    &mut rc_got_i,
                );
                ops_scalar::rep_costs_i32_finite_batch(
                    (),
                    $src_i,
                    $src_offs,
                    opt_b,
                    len,
                    &mut rc_exp_i,
                );
                assert_eq!(rc_got_i, rc_exp_i);
            }

            if len >= 4 {
                for r in 1..=5.min(len) {
                    let mut h_got = vec![0u8; paths * len];
                    let mut h_exp = vec![0u8; paths * len];
                    let mut p_got = vec![0u8; paths];
                    let mut p_exp = vec![0u8; paths];
                    let mut m_got_f = vec![(0.0f64, 0u32); paths * r];
                    let mut m_exp_f = vec![(0.0f64, 0u32); paths * r];
                    $ops::extract_top_f32_batch(
                        $tok,
                        $src_f,
                        $src_offs,
                        len,
                        r,
                        &mut h_got,
                        &mut p_got,
                        &mut m_got_f,
                    );
                    scalar::extract_top_f32_batch(
                        $src_f,
                        $src_offs,
                        len,
                        r,
                        &mut h_exp,
                        &mut p_exp,
                        &mut m_exp_f,
                    );
                    assert_eq!(h_got, h_exp);
                    assert_eq!(p_got, p_exp);
                    for (g, e) in m_got_f.iter().zip(&m_exp_f) {
                        assert_eq!(g.0.to_bits(), e.0.to_bits());
                        assert_eq!(g.1, e.1);
                    }

                    let mut m_got_i = vec![(0u64, 0u32); paths * r];
                    let mut m_exp_i = vec![(0u64, 0u32); paths * r];
                    $ops::extract_top_i32_batch(
                        $tok,
                        $src_i,
                        $src_offs,
                        len,
                        r,
                        &mut h_got,
                        &mut p_got,
                        &mut m_got_i,
                    );
                    scalar::extract_top_i32_batch(
                        $src_i,
                        $src_offs,
                        len,
                        r,
                        &mut h_exp,
                        &mut p_exp,
                        &mut m_exp_i,
                    );
                    assert_eq!(h_got, h_exp);
                    assert_eq!(p_got, p_exp);
                    assert_eq!(m_got_i, m_exp_i);
                }
            }
        }};
    }

    #[cfg(all(feature = "simd512", target_arch = "x86_64"))]
    #[allow(clippy::too_many_arguments)]
    fn check_batched_v4(
        _t: archmage::X64V4Token,
        sf: &[f32],
        si: &[i32],
        bg: &[u8],
        br: &[u8],
        so: &[usize],
        bo: &[usize],
        doff: &[usize],
        paths: usize,
        len: usize,
    ) {
        check_batched_with!(ops_v4, _t, sf, si, bg, br, so, bo, doff, paths, len);
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    #[allow(clippy::too_many_arguments)]
    fn check_batched_v3(
        _t: archmage::X64V3Token,
        sf: &[f32],
        si: &[i32],
        bg: &[u8],
        br: &[u8],
        so: &[usize],
        bo: &[usize],
        doff: &[usize],
        paths: usize,
        len: usize,
    ) {
        check_batched_with!(ops_v3, _t, sf, si, bg, br, so, bo, doff, paths, len);
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    #[allow(clippy::too_many_arguments)]
    fn check_batched_v2(
        _t: archmage::X64V2Token,
        sf: &[f32],
        si: &[i32],
        bg: &[u8],
        br: &[u8],
        so: &[usize],
        bo: &[usize],
        doff: &[usize],
        paths: usize,
        len: usize,
    ) {
        check_batched_with!(ops_v2, _t, sf, si, bg, br, so, bo, doff, paths, len);
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    #[allow(clippy::too_many_arguments)]
    fn check_batched_v1(
        _t: archmage::X64V1Token,
        sf: &[f32],
        si: &[i32],
        bg: &[u8],
        br: &[u8],
        so: &[usize],
        bo: &[usize],
        doff: &[usize],
        paths: usize,
        len: usize,
    ) {
        check_batched_with!(ops_v1, _t, sf, si, bg, br, so, bo, doff, paths, len);
    }

    #[test]
    fn fast_zero_and_f32_cost_kernels_match_scalar() {
        let mut seed = 0x1234_5678_9abc_def0_u64;
        let mut next_u64 = || {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            seed
        };

        let mut lens: alloc::vec::Vec<usize> = (0..=35).collect();
        lens.extend([63, 64, 65, 128, 256]);

        for &len in &lens {
            let mut a_i32 = vec![0i32; len];
            let mut b_i32 = vec![0i32; len];
            let mut a_f32 = vec![0.0f32; len];
            let mut b_f32 = vec![0.0f32; len];
            let mut beta = vec![0u8; len];

            for i in 0..len {
                let r1 = i32::from_le_bytes(next_u64().to_le_bytes()[4..8].try_into().unwrap());
                let r2 = i32::from_le_bytes(next_u64().to_le_bytes()[4..8].try_into().unwrap());
                a_i32[i] = match i % 7 {
                    0 => 0,
                    1 => I32_FINITE_MAX / 2,
                    2 => -(I32_FINITE_MAX / 2),
                    _ => r1 % (I32_FINITE_MAX / 2),
                };
                b_i32[i] = match i % 5 {
                    0 => 0,
                    1 => I32_FINITE_MAX / 2,
                    2 => -(I32_FINITE_MAX / 2),
                    _ => r2 % (I32_FINITE_MAX / 2),
                };

                let q1 = f32::from(i16::try_from(next_u64() % 201).unwrap() - 100) * 0.125;
                let q2 = f32::from(i16::try_from(next_u64() % 201).unwrap() - 100) * 0.125;
                a_f32[i] = match i % 9 {
                    0 => -0.0,
                    1 => 0.0,
                    2 => f32::MAX,
                    3 => -f32::MAX,
                    4 => q1 / 3.0,
                    _ => q1,
                };
                b_f32[i] = match i % 11 {
                    0 => -0.0,
                    1 => f32::MAX,
                    2 => -f32::MAX,
                    3 => q2 / 7.0,
                    _ => q2,
                };
                beta[i] = next_u64().to_le_bytes()[7] & if i % 4 == 0 { 0xff } else { 1 };
            }

            check_fast_zero_with!(ops_scalar, (), &a_i32, &b_i32, &a_f32, &b_f32, &beta, len);
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            match x86_token() {
                #[cfg(feature = "simd512")]
                X86Token::V4(t) => {
                    check_fast_zero_v4(t, &a_i32, &b_i32, &a_f32, &b_f32, &beta, len)
                }
                X86Token::V3(t) => {
                    check_fast_zero_v3(t, &a_i32, &b_i32, &a_f32, &b_f32, &beta, len)
                }
                X86Token::V2(t) => {
                    check_fast_zero_v2(t, &a_i32, &b_i32, &a_f32, &b_f32, &beta, len)
                }
                X86Token::V1(t) => {
                    check_fast_zero_v1(t, &a_i32, &b_i32, &a_f32, &b_f32, &beta, len)
                }
                X86Token::Scalar => {}
            }
        }
    }

    #[test]
    fn batched_scl_kernels_match_scalar() {
        let mut seed = 0xfedc_ba98_7654_3210_u64;
        let mut next_u64 = || {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            seed
        };

        for &len in &[1usize, 2, 4, 8, 9, 16, 17, 32] {
            let paths = 5usize;
            let mut src_f = vec![0.0f32; paths * len * 2];
            let mut src_i = vec![0i32; paths * len * 2];
            let mut beta_g = vec![0u8; paths * len];
            let mut beta_rep = vec![0u8; len];
            for v in &mut src_f {
                let q = f32::from(i16::try_from(next_u64() % 201).unwrap() - 100) * 0.25;
                *v = match next_u64() % 13 {
                    0 => -0.0,
                    1 => 0.0,
                    2 => f32::MAX,
                    3 => -f32::MAX,
                    _ => q,
                };
            }
            for (k, v) in src_i.iter_mut().enumerate() {
                let r = i32::from_le_bytes(next_u64().to_le_bytes()[4..8].try_into().unwrap());
                *v = match k % 5 {
                    0 => 0,
                    1 => I32_FINITE_MAX / 2,
                    2 => -(I32_FINITE_MAX / 2),
                    _ => r % (I32_FINITE_MAX / 2),
                };
            }
            for (k, b) in beta_g.iter_mut().enumerate() {
                *b = if k % len == 0 {
                    ((k / len) & 1) as u8
                } else {
                    (next_u64() & 1) as u8
                };
            }
            for b in &mut beta_rep {
                *b = (next_u64() & 1) as u8;
            }

            let src_offs = [0usize, len * 2, len * 4, len * 6, len * 8];
            let beta_offs = [0usize, len, len * 2, len * 3, len * 4];
            let dst_offs = beta_offs;

            check_batched_with!(
                ops_scalar,
                (),
                &src_f,
                &src_i,
                &beta_g,
                beta_rep.as_slice(),
                &src_offs,
                &beta_offs,
                &dst_offs,
                paths,
                len
            );
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            match x86_token() {
                #[cfg(feature = "simd512")]
                X86Token::V4(t) => check_batched_v4(
                    t, &src_f, &src_i, &beta_g, &beta_rep, &src_offs, &beta_offs, &dst_offs, paths,
                    len,
                ),
                X86Token::V3(t) => check_batched_v3(
                    t, &src_f, &src_i, &beta_g, &beta_rep, &src_offs, &beta_offs, &dst_offs, paths,
                    len,
                ),
                X86Token::V2(t) => check_batched_v2(
                    t, &src_f, &src_i, &beta_g, &beta_rep, &src_offs, &beta_offs, &dst_offs, paths,
                    len,
                ),
                X86Token::V1(t) => check_batched_v1(
                    t, &src_f, &src_i, &beta_g, &beta_rep, &src_offs, &beta_offs, &dst_offs, paths,
                    len,
                ),
                X86Token::Scalar => {}
            }
        }
    }

    #[test]
    fn issue5_and_issue6_i16_hpm_f32_extract_top9_match_scalar() {
        let mut seed = 0x51a7_3c91_d4e2_60b5_u64;
        let mut next_u64 = || {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            seed
        };

        let mut lens: alloc::vec::Vec<usize> = (1..=35).collect();
        lens.extend([63, 64, 65, 128, 135, 256, 512]);

        for &len in &lens {
            let mut a_i16 = vec![0i16; len];
            let mut b_i16 = vec![0i16; len];
            let mut a_f32 = vec![0.0f32; len];
            let mut b_f32 = vec![0.0f32; len];
            let mut beta = vec![0u8; len];
            for i in 0..len {
                a_i16[i] = match i % 7 {
                    0 => 0,
                    1 => 16_000,
                    2 => -16_000,
                    _ => i16::try_from((next_u64() % 127) as i64 - 63).unwrap(),
                };
                b_i16[i] = match i % 5 {
                    0 => 0,
                    1 => 16_000,
                    2 => -16_000,
                    _ => i16::try_from((next_u64() % 127) as i64 - 63).unwrap(),
                };
                let q = f32::from(i16::try_from(next_u64() % 41).unwrap() - 20) * 0.25;
                a_f32[i] = match i % 11 {
                    0 => 0.0,
                    1 => -0.0,
                    2 => 5.0,
                    3 => -5.0,
                    _ => q,
                };
                b_f32[i] = match i % 9 {
                    0 => 0.0,
                    1 => 1.5e6,
                    2 => -1.5e6,
                    _ => f32::from(i16::try_from(next_u64() % 41).unwrap() - 20) * 0.25,
                };
                beta[i] = (next_u64() & 1) as u8;
            }

            let mut h_got = vec![0u8; len];
            let mut h_exp = vec![0u8; len];
            let r_got_f = hard_parity_min_f32(&a_f32, &mut h_got);
            let r_exp_f = scalar::hard_parity_min_f32(&a_f32, &mut h_exp);
            assert_eq!(h_got, h_exp, "hpm_f32 hard mismatch len={len}");
            assert_eq!(r_got_f.parity, r_exp_f.parity, "hpm_f32 parity len={len}");
            assert_eq!(
                r_got_f.min1.to_bits(),
                r_exp_f.min1.to_bits(),
                "hpm_f32 min1 len={len}"
            );
            assert_eq!(
                r_got_f.min2.to_bits(),
                r_exp_f.min2.to_bits(),
                "hpm_f32 min2 len={len}"
            );
            assert_eq!(r_got_f.index, r_exp_f.index, "hpm_f32 index len={len}");

            let mut fe_got = vec![0.0f32; len];
            let mut fe_exp = vec![0.0f32; len];
            f_exact_into(&a_f32, &b_f32, &mut fe_got);
            scalar::f_exact_into(&a_f32, &b_f32, &mut fe_exp);
            for (g, e) in fe_got.iter().zip(&fe_exp) {
                assert_eq!(g.to_bits(), e.to_bits(), "f_exact_into mismatch len={len}");
            }

            let mut ge_got = vec![0.0f32; len];
            let mut ge_exp = vec![0.0f32; len];
            let rg = g_f32_exact(&a_f32, &b_f32, &beta, &mut ge_got);
            let re = scalar::g_f32_exact(&a_f32, &b_f32, &beta, &mut ge_exp);
            assert_eq!(rg, re);
            if rg.is_ok() {
                for (g, e) in ge_got.iter().zip(&ge_exp) {
                    assert_eq!(g.to_bits(), e.to_bits(), "g_f32_exact mismatch len={len}");
                }
            }

            let mut dst_i16 = vec![0i16; len];
            let mut exp_i16 = vec![0i16; len];
            let r_got_i16 = scalar::hard_parity_min_i16(&a_i16, &mut h_got);
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            match x86_token() {
                #[cfg(feature = "simd512")]
                X86Token::V4(_) => {
                    ops_v4_test(
                        &a_i16,
                        &b_i16,
                        &beta,
                        &mut dst_i16,
                        &mut exp_i16,
                        &mut h_got,
                        &mut h_exp,
                        r_got_i16,
                    );
                }
                X86Token::V3(_) => {
                    ops_v3_test(
                        &a_i16,
                        &b_i16,
                        &beta,
                        &mut dst_i16,
                        &mut exp_i16,
                        &mut h_got,
                        &mut h_exp,
                        r_got_i16,
                    );
                }
                X86Token::V2(_) => {
                    ops_v2_test(
                        &a_i16,
                        &b_i16,
                        &beta,
                        &mut dst_i16,
                        &mut exp_i16,
                        &mut h_got,
                        &mut h_exp,
                        r_got_i16,
                    );
                }
                X86Token::V1(_) | X86Token::Scalar => {}
            }
            let _ = (&mut dst_i16, &mut exp_i16, r_got_i16);
        }

        // Verify extract_top_{i16,i32,f32}_batch for r in 1..=9 across tail & vector lengths.
        for &m in &[9usize, 10, 16, 17, 32, 33, 64] {
            let paths = 4usize;
            let mut src_f = vec![0.0f32; paths * m];
            let mut src_i32 = vec![0i32; paths * m];
            let mut src_i16 = vec![0i16; paths * m];
            let offs = [0usize, m, m * 2, m * 3];
            for k in 0..paths * m {
                let q = i16::try_from((next_u64() % 21) as i64 - 10).unwrap();
                src_i16[k] = q;
                src_i32[k] = i32::from(q);
                src_f[k] = f32::from(q) * 0.5;
            }
            for r in 1..=MAX_TOP_R {
                let mut hg = vec![0u8; paths * m];
                let mut he = vec![0u8; paths * m];
                let mut pg = vec![0u8; paths];
                let mut pe = vec![0u8; paths];
                let mut mfg = vec![(0.0f64, 0u32); paths * r];
                let mut mfe = vec![(0.0f64, 0u32); paths * r];
                ops_scalar::extract_top_f32_batch(
                    (),
                    &src_f,
                    &offs,
                    m,
                    r,
                    &mut hg,
                    &mut pg,
                    &mut mfg,
                );
                scalar::extract_top_f32_batch(&src_f, &offs, m, r, &mut he, &mut pe, &mut mfe);
                assert_eq!(hg, he);
                assert_eq!(pg, pe);
                for (g, e) in mfg.iter().zip(&mfe) {
                    assert_eq!(g.0.to_bits(), e.0.to_bits());
                    assert_eq!(g.1, e.1);
                }

                let mut mig = vec![(0u64, 0u32); paths * r];
                let mut mie = vec![(0u64, 0u32); paths * r];
                ops_scalar::extract_top_i32_batch(
                    (),
                    &src_i32,
                    &offs,
                    m,
                    r,
                    &mut hg,
                    &mut pg,
                    &mut mig,
                );
                scalar::extract_top_i32_batch(&src_i32, &offs, m, r, &mut he, &mut pe, &mut mie);
                assert_eq!(hg, he);
                assert_eq!(pg, pe);
                assert_eq!(mig, mie);

                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                match x86_token() {
                    #[cfg(feature = "simd512")]
                    X86Token::V4(t) => extract_top_i16_v4_check(t, &src_i16, &offs, m, r),
                    X86Token::V3(t) => extract_top_i16_v3_check(t, &src_i16, &offs, m, r),
                    X86Token::V2(t) => extract_top_i16_v2_check(t, &src_i16, &offs, m, r),
                    X86Token::V1(_) | X86Token::Scalar => {}
                }
                let _ = &src_i16;
            }
        }
    }

    #[cfg(all(feature = "simd512", target_arch = "x86_64"))]
    #[allow(clippy::too_many_arguments)]
    fn ops_v4_test_inner(
        _tok: archmage::X64V4Token,
        a: &[i16],
        b: &[i16],
        beta: &[u8],
        dst: &mut [i16],
        exp: &mut [i16],
        hg: &mut [u8],
        _he: &mut [u8],
        r_exp: HardParityMinI16,
    ) {
        ops_v4::f_min_sum_i16(_tok, a, b, dst);
        scalar::f_min_sum_i16(a, b, exp);
        assert_eq!(dst, exp);
        ops_v4::g_i16_finite(_tok, a, b, beta, dst);
        scalar::g_i16_finite(a, b, beta, exp);
        assert_eq!(dst, exp);
        ops_v4::g_zero_i16_finite(_tok, a, b, dst);
        scalar::g_zero_i16_finite(a, b, exp);
        assert_eq!(dst, exp);
        assert_eq!(
            ops_v4::rate0_cost_i16_finite(_tok, a, beta),
            scalar::rate0_cost_i16_finite(a, beta)
        );
        assert_eq!(
            ops_v4::rep_costs_i16_finite(_tok, a, beta),
            scalar::rep_costs_i16_finite(a, beta)
        );
        assert_eq!(
            ops_v4::rep_costs_i16_zero_beta0(_tok, a),
            scalar::rep_costs_i16_zero_beta0(a)
        );
        assert_eq!(
            ops_v4::rate0_zero_f_cost_and_g_zero_i16(_tok, a, b, dst),
            scalar::rate0_zero_f_cost_and_g_zero_i16(a, b, exp)
        );
        assert_eq!(dst, exp);
        assert_eq!(ops_v4::hard_parity_min_i16(_tok, a, hg), r_exp);
    }

    #[cfg(all(feature = "simd512", target_arch = "x86_64"))]
    #[allow(clippy::too_many_arguments)]
    fn ops_v4_test(
        a: &[i16],
        b: &[i16],
        beta: &[u8],
        dst: &mut [i16],
        exp: &mut [i16],
        hg: &mut [u8],
        _he: &mut [u8],
        r_exp: HardParityMinI16,
    ) {
        if let X86Token::V4(t) = x86_token() {
            ops_v4_test_inner(t, a, b, beta, dst, exp, hg, _he, r_exp);
        }
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    #[allow(clippy::too_many_arguments)]
    fn ops_v3_test_inner(
        _tok: archmage::X64V3Token,
        a: &[i16],
        b: &[i16],
        beta: &[u8],
        dst: &mut [i16],
        exp: &mut [i16],
        hg: &mut [u8],
        _he: &mut [u8],
        r_exp: HardParityMinI16,
    ) {
        ops_v3::f_min_sum_i16(_tok, a, b, dst);
        scalar::f_min_sum_i16(a, b, exp);
        assert_eq!(dst, exp);
        ops_v3::g_i16_finite(_tok, a, b, beta, dst);
        scalar::g_i16_finite(a, b, beta, exp);
        assert_eq!(dst, exp);
        ops_v3::g_zero_i16_finite(_tok, a, b, dst);
        scalar::g_zero_i16_finite(a, b, exp);
        assert_eq!(dst, exp);
        assert_eq!(
            ops_v3::rate0_cost_i16_finite(_tok, a, beta),
            scalar::rate0_cost_i16_finite(a, beta)
        );
        assert_eq!(
            ops_v3::rep_costs_i16_finite(_tok, a, beta),
            scalar::rep_costs_i16_finite(a, beta)
        );
        assert_eq!(
            ops_v3::rep_costs_i16_zero_beta0(_tok, a),
            scalar::rep_costs_i16_zero_beta0(a)
        );
        assert_eq!(
            ops_v3::rate0_zero_f_cost_and_g_zero_i16(_tok, a, b, dst),
            scalar::rate0_zero_f_cost_and_g_zero_i16(a, b, exp)
        );
        assert_eq!(dst, exp);
        assert_eq!(ops_v3::hard_parity_min_i16(_tok, a, hg), r_exp);
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    #[allow(clippy::too_many_arguments)]
    fn ops_v3_test(
        a: &[i16],
        b: &[i16],
        beta: &[u8],
        dst: &mut [i16],
        exp: &mut [i16],
        hg: &mut [u8],
        he: &mut [u8],
        r_exp: HardParityMinI16,
    ) {
        if let X86Token::V3(t) = x86_token() {
            ops_v3_test_inner(t, a, b, beta, dst, exp, hg, he, r_exp);
        }
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    #[allow(clippy::too_many_arguments)]
    fn ops_v2_test_inner(
        _tok: archmage::X64V2Token,
        a: &[i16],
        b: &[i16],
        beta: &[u8],
        dst: &mut [i16],
        exp: &mut [i16],
        hg: &mut [u8],
        _he: &mut [u8],
        r_exp: HardParityMinI16,
    ) {
        ops_v2::f_min_sum_i16(_tok, a, b, dst);
        scalar::f_min_sum_i16(a, b, exp);
        assert_eq!(dst, exp);
        ops_v2::g_i16_finite(_tok, a, b, beta, dst);
        scalar::g_i16_finite(a, b, beta, exp);
        assert_eq!(dst, exp);
        ops_v2::g_zero_i16_finite(_tok, a, b, dst);
        scalar::g_zero_i16_finite(a, b, exp);
        assert_eq!(dst, exp);
        assert_eq!(
            ops_v2::rate0_cost_i16_finite(_tok, a, beta),
            scalar::rate0_cost_i16_finite(a, beta)
        );
        assert_eq!(
            ops_v2::rep_costs_i16_finite(_tok, a, beta),
            scalar::rep_costs_i16_finite(a, beta)
        );
        assert_eq!(
            ops_v2::rep_costs_i16_zero_beta0(_tok, a),
            scalar::rep_costs_i16_zero_beta0(a)
        );
        assert_eq!(
            ops_v2::rate0_zero_f_cost_and_g_zero_i16(_tok, a, b, dst),
            scalar::rate0_zero_f_cost_and_g_zero_i16(a, b, exp)
        );
        assert_eq!(dst, exp);
        assert_eq!(ops_v2::hard_parity_min_i16(_tok, a, hg), r_exp);
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    #[allow(clippy::too_many_arguments)]
    fn ops_v2_test(
        a: &[i16],
        b: &[i16],
        beta: &[u8],
        dst: &mut [i16],
        exp: &mut [i16],
        hg: &mut [u8],
        he: &mut [u8],
        r_exp: HardParityMinI16,
    ) {
        if let X86Token::V2(t) = x86_token() {
            ops_v2_test_inner(t, a, b, beta, dst, exp, hg, he, r_exp);
        }
    }

    #[cfg(all(feature = "simd512", target_arch = "x86_64"))]
    fn extract_top_i16_v4_check(
        _tok: archmage::X64V4Token,
        src: &[i16],
        offs: &[usize],
        m: usize,
        r: usize,
    ) {
        let p = offs.len();
        let (mut hg, mut he, mut pg, mut pe) = (
            vec![0u8; p * m],
            vec![0u8; p * m],
            vec![0u8; p],
            vec![0u8; p],
        );
        let (mut mg, mut me) = (vec![(0u64, 0u32); p * r], vec![(0u64, 0u32); p * r]);
        ops_v4::extract_top_i16_batch(_tok, src, offs, m, r, &mut hg, &mut pg, &mut mg);
        scalar::extract_top_i16_batch(src, offs, m, r, &mut he, &mut pe, &mut me);
        assert_eq!((hg, pg, mg), (he, pe, me));
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    fn extract_top_i16_v3_check(
        _tok: archmage::X64V3Token,
        src: &[i16],
        offs: &[usize],
        m: usize,
        r: usize,
    ) {
        let p = offs.len();
        let (mut hg, mut he, mut pg, mut pe) = (
            vec![0u8; p * m],
            vec![0u8; p * m],
            vec![0u8; p],
            vec![0u8; p],
        );
        let (mut mg, mut me) = (vec![(0u64, 0u32); p * r], vec![(0u64, 0u32); p * r]);
        ops_v3::extract_top_i16_batch(_tok, src, offs, m, r, &mut hg, &mut pg, &mut mg);
        scalar::extract_top_i16_batch(src, offs, m, r, &mut he, &mut pe, &mut me);
        assert_eq!((hg, pg, mg), (he, pe, me));
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    fn extract_top_i16_v2_check(
        _tok: archmage::X64V2Token,
        src: &[i16],
        offs: &[usize],
        m: usize,
        r: usize,
    ) {
        let p = offs.len();
        let (mut hg, mut he, mut pg, mut pe) = (
            vec![0u8; p * m],
            vec![0u8; p * m],
            vec![0u8; p],
            vec![0u8; p],
        );
        let (mut mg, mut me) = (vec![(0u64, 0u32); p * r], vec![(0u64, 0u32); p * r]);
        ops_v2::extract_top_i16_batch(_tok, src, offs, m, r, &mut hg, &mut pg, &mut mg);
        scalar::extract_top_i16_batch(src, offs, m, r, &mut he, &mut pe, &mut me);
        assert_eq!((hg, pg, mg), (he, pe, me));
    }
}
