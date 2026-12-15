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
    if a.len() < 4 {
        return scalar::f_min_sum_i32(a, b, dst);
    }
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
    if a.len() < 4 {
        return scalar::f_min_sum_f32(a, b, dst);
    }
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

#[inline]
pub(crate) fn g_zero_i32_finite(a: &[i32], b: &[i32], dst: &mut [i32]) {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), dst.len());
    if a.len() < 4 {
        return scalar::g_zero_i32_finite(a, b, dst);
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => return x86::g_zero_i32_finite_v4(t, a, b, dst),
        X86Token::V3(t) => return x86::g_zero_i32_finite_v3(t, a, b, dst),
        X86Token::V2(t) => return x86::g_zero_i32_finite_v1(t.v1(), a, b, dst),
        X86Token::V1(t) => return x86::g_zero_i32_finite_v1(t, a, b, dst),
        X86Token::Scalar => {}
    }
    scalar::g_zero_i32_finite(a, b, dst);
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

#[inline]
pub(crate) fn g_zero_f32_finite(a: &[f32], b: &[f32], dst: &mut [f32]) {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), dst.len());
    if a.len() < 4 {
        return scalar::g_zero_f32_finite(a, b, dst);
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => return x86::g_zero_f32_finite_v4(t, a, b, dst),
        X86Token::V3(t) => return x86::g_zero_f32_finite_v3(t, a, b, dst),
        X86Token::V2(t) => return x86::g_zero_f32_finite_v1(t.v1(), a, b, dst),
        X86Token::V1(t) => return x86::g_zero_f32_finite_v1(t, a, b, dst),
        X86Token::Scalar => {}
    }
    scalar::g_zero_f32_finite(a, b, dst);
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
    if dst.len() < 16 {
        return scalar::xor_assign_u8(dst, src);
    }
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
#[must_use]
pub(crate) fn rate0_cost_f32_finite(llrs: &[f32], beta: &[u8]) -> f64 {
    debug_assert_eq!(llrs.len(), beta.len());
    if llrs.len() < 8 {
        return scalar::rate0_cost_f32_finite(llrs, beta);
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => return x86::rate0_cost_f32_finite_v4(t, llrs, beta),
        X86Token::V3(t) => return x86::rate0_cost_f32_finite_v3(t, llrs, beta),
        X86Token::V2(t) => return x86::rate0_cost_f32_finite_v2(t, llrs, beta),
        X86Token::V1(t) => return x86::rate0_cost_f32_finite_v1(t, llrs, beta),
        X86Token::Scalar => {}
    }
    scalar::rate0_cost_f32_finite(llrs, beta)
}

#[inline]
#[must_use]
pub(crate) fn rep_costs_f32_finite(llrs: &[f32], beta0: &[u8]) -> (f64, f64) {
    debug_assert_eq!(llrs.len(), beta0.len());
    if llrs.len() < 8 {
        return scalar::rep_costs_f32_finite(llrs, beta0);
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => return x86::rep_costs_f32_finite_v4(t, llrs, beta0),
        X86Token::V3(t) => return x86::rep_costs_f32_finite_v3(t, llrs, beta0),
        X86Token::V2(t) => return x86::rep_costs_f32_finite_v2(t, llrs, beta0),
        X86Token::V1(t) => return x86::rep_costs_f32_finite_v1(t, llrs, beta0),
        X86Token::Scalar => {}
    }
    scalar::rep_costs_f32_finite(llrs, beta0)
}

#[inline]
#[must_use]
pub(crate) fn rate0_zero_f_cost_and_g_zero_i32(a: &[i32], b: &[i32], g_dst: &mut [i32]) -> u64 {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), g_dst.len());
    if a.len() < 4 {
        return scalar::rate0_zero_f_cost_and_g_zero_i32(a, b, g_dst);
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => return x86::rate0_zero_f_cost_and_g_zero_i32_v4(t, a, b, g_dst),
        X86Token::V3(t) => return x86::rate0_zero_f_cost_and_g_zero_i32_v3(t, a, b, g_dst),
        X86Token::V2(t) => return x86::rate0_zero_f_cost_and_g_zero_i32_v2(t, a, b, g_dst),
        X86Token::V1(t) => return x86::rate0_zero_f_cost_and_g_zero_i32_v1(t, a, b, g_dst),
        X86Token::Scalar => {}
    }
    scalar::rate0_zero_f_cost_and_g_zero_i32(a, b, g_dst)
}

#[inline]
#[must_use]
pub(crate) fn rate0_zero_f_cost_and_g_zero_f32(a: &[f32], b: &[f32], g_dst: &mut [f32]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), g_dst.len());
    if a.len() < 4 {
        return scalar::rate0_zero_f_cost_and_g_zero_f32(a, b, g_dst);
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => return x86::rate0_zero_f_cost_and_g_zero_f32_v4(t, a, b, g_dst),
        X86Token::V3(t) => return x86::rate0_zero_f_cost_and_g_zero_f32_v3(t, a, b, g_dst),
        X86Token::V2(t) => return x86::rate0_zero_f_cost_and_g_zero_f32_v1(t.v1(), a, b, g_dst),
        X86Token::V1(t) => return x86::rate0_zero_f_cost_and_g_zero_f32_v1(t, a, b, g_dst),
        X86Token::Scalar => {}
    }
    scalar::rate0_zero_f_cost_and_g_zero_f32(a, b, g_dst)
}

#[inline]
pub(crate) fn f_min_sum_f32_batch(
    src_stage: &[f32],
    dst_stage: &mut [f32],
    src_offs: &[usize],
    dst_offs: &[usize],
    len: usize,
) {
    if len < 4 {
        scalar::f_min_sum_f32_batch(src_stage, dst_stage, src_offs, dst_offs, len);
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => {
            return x86::batch_v4::f_min_sum_f32_batch(
                t, src_stage, dst_stage, src_offs, dst_offs, len,
            );
        }
        X86Token::V3(t) => {
            return x86::batch_v3::f_min_sum_f32_batch(
                t, src_stage, dst_stage, src_offs, dst_offs, len,
            );
        }
        X86Token::V2(t) => {
            return x86::batch_v2::f_min_sum_f32_batch(
                t, src_stage, dst_stage, src_offs, dst_offs, len,
            );
        }
        X86Token::V1(t) => {
            return x86::batch_v1::f_min_sum_f32_batch(
                t, src_stage, dst_stage, src_offs, dst_offs, len,
            );
        }
        X86Token::Scalar => {}
    }
    scalar::f_min_sum_f32_batch(src_stage, dst_stage, src_offs, dst_offs, len);
}

#[inline]
pub(crate) fn f_min_sum_i32_batch(
    src_stage: &[i32],
    dst_stage: &mut [i32],
    src_offs: &[usize],
    dst_offs: &[usize],
    len: usize,
) {
    if len < 4 {
        scalar::f_min_sum_i32_batch(src_stage, dst_stage, src_offs, dst_offs, len);
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => {
            return x86::batch_v4::f_min_sum_i32_batch(
                t, src_stage, dst_stage, src_offs, dst_offs, len,
            );
        }
        X86Token::V3(t) => {
            return x86::batch_v3::f_min_sum_i32_batch(
                t, src_stage, dst_stage, src_offs, dst_offs, len,
            );
        }
        X86Token::V2(t) => {
            return x86::batch_v2::f_min_sum_i32_batch(
                t, src_stage, dst_stage, src_offs, dst_offs, len,
            );
        }
        X86Token::V1(t) => {
            return x86::batch_v1::f_min_sum_i32_batch(
                t, src_stage, dst_stage, src_offs, dst_offs, len,
            );
        }
        X86Token::Scalar => {}
    }
    scalar::f_min_sum_i32_batch(src_stage, dst_stage, src_offs, dst_offs, len);
}

#[inline]
pub(crate) fn g_f32_finite_batch(
    src_stage: &[f32],
    beta_stage: &[u8],
    dst_stage: &mut [f32],
    src_offs: &[usize],
    beta_offs: &[usize],
    dst_offs: &[usize],
    len: usize,
) {
    if len < 4 {
        scalar::g_f32_finite_batch(
            src_stage, beta_stage, dst_stage, src_offs, beta_offs, dst_offs, len,
        );
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => {
            return x86::batch_v4::g_f32_finite_batch(
                t, src_stage, beta_stage, dst_stage, src_offs, beta_offs, dst_offs, len,
            );
        }
        X86Token::V3(t) => {
            return x86::batch_v3::g_f32_finite_batch(
                t, src_stage, beta_stage, dst_stage, src_offs, beta_offs, dst_offs, len,
            );
        }
        X86Token::V2(t) => {
            return x86::batch_v2::g_f32_finite_batch(
                t, src_stage, beta_stage, dst_stage, src_offs, beta_offs, dst_offs, len,
            );
        }
        X86Token::V1(t) => {
            return x86::batch_v1::g_f32_finite_batch(
                t, src_stage, beta_stage, dst_stage, src_offs, beta_offs, dst_offs, len,
            );
        }
        X86Token::Scalar => {}
    }
    scalar::g_f32_finite_batch(
        src_stage, beta_stage, dst_stage, src_offs, beta_offs, dst_offs, len,
    );
}

#[inline]
pub(crate) fn g_i32_finite_batch(
    src_stage: &[i32],
    beta_stage: &[u8],
    dst_stage: &mut [i32],
    src_offs: &[usize],
    beta_offs: &[usize],
    dst_offs: &[usize],
    len: usize,
) {
    if len < 4 {
        scalar::g_i32_finite_batch(
            src_stage, beta_stage, dst_stage, src_offs, beta_offs, dst_offs, len,
        );
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => {
            return x86::batch_v4::g_i32_finite_batch(
                t, src_stage, beta_stage, dst_stage, src_offs, beta_offs, dst_offs, len,
            );
        }
        X86Token::V3(t) => {
            return x86::batch_v3::g_i32_finite_batch(
                t, src_stage, beta_stage, dst_stage, src_offs, beta_offs, dst_offs, len,
            );
        }
        X86Token::V2(t) => {
            return x86::batch_v2::g_i32_finite_batch(
                t, src_stage, beta_stage, dst_stage, src_offs, beta_offs, dst_offs, len,
            );
        }
        X86Token::V1(t) => {
            return x86::batch_v1::g_i32_finite_batch(
                t, src_stage, beta_stage, dst_stage, src_offs, beta_offs, dst_offs, len,
            );
        }
        X86Token::Scalar => {}
    }
    scalar::g_i32_finite_batch(
        src_stage, beta_stage, dst_stage, src_offs, beta_offs, dst_offs, len,
    );
}

#[inline]
pub(crate) fn g_zero_f32_finite_batch(
    src_stage: &[f32],
    dst_stage: &mut [f32],
    src_offs: &[usize],
    dst_offs: &[usize],
    len: usize,
) {
    if len < 4 {
        scalar::g_zero_f32_finite_batch(src_stage, dst_stage, src_offs, dst_offs, len);
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => {
            return x86::batch_v4::g_zero_f32_finite_batch(
                t, src_stage, dst_stage, src_offs, dst_offs, len,
            );
        }
        X86Token::V3(t) => {
            return x86::batch_v3::g_zero_f32_finite_batch(
                t, src_stage, dst_stage, src_offs, dst_offs, len,
            );
        }
        X86Token::V2(t) => {
            return x86::batch_v2::g_zero_f32_finite_batch(
                t, src_stage, dst_stage, src_offs, dst_offs, len,
            );
        }
        X86Token::V1(t) => {
            return x86::batch_v1::g_zero_f32_finite_batch(
                t, src_stage, dst_stage, src_offs, dst_offs, len,
            );
        }
        X86Token::Scalar => {}
    }
    scalar::g_zero_f32_finite_batch(src_stage, dst_stage, src_offs, dst_offs, len);
}

#[inline]
pub(crate) fn g_zero_i32_finite_batch(
    src_stage: &[i32],
    dst_stage: &mut [i32],
    src_offs: &[usize],
    dst_offs: &[usize],
    len: usize,
) {
    if len < 4 {
        scalar::g_zero_i32_finite_batch(src_stage, dst_stage, src_offs, dst_offs, len);
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => {
            return x86::batch_v4::g_zero_i32_finite_batch(
                t, src_stage, dst_stage, src_offs, dst_offs, len,
            );
        }
        X86Token::V3(t) => {
            return x86::batch_v3::g_zero_i32_finite_batch(
                t, src_stage, dst_stage, src_offs, dst_offs, len,
            );
        }
        X86Token::V2(t) => {
            return x86::batch_v2::g_zero_i32_finite_batch(
                t, src_stage, dst_stage, src_offs, dst_offs, len,
            );
        }
        X86Token::V1(t) => {
            return x86::batch_v1::g_zero_i32_finite_batch(
                t, src_stage, dst_stage, src_offs, dst_offs, len,
            );
        }
        X86Token::Scalar => {}
    }
    scalar::g_zero_i32_finite_batch(src_stage, dst_stage, src_offs, dst_offs, len);
}

#[inline]
pub(crate) fn g_rep_zero_f32_finite_batch(
    src_stage: &[f32],
    beta_stage: &[u8],
    dst_stage: &mut [f32],
    src_offs: &[usize],
    beta_offs: &[usize],
    dst_offs: &[usize],
    len: usize,
) {
    if len < 4 {
        scalar::g_rep_zero_f32_finite_batch(
            src_stage, beta_stage, dst_stage, src_offs, beta_offs, dst_offs, len,
        );
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => {
            return x86::batch_v4::g_rep_zero_f32_finite_batch(
                t, src_stage, beta_stage, dst_stage, src_offs, beta_offs, dst_offs, len,
            );
        }
        X86Token::V3(t) => {
            return x86::batch_v3::g_rep_zero_f32_finite_batch(
                t, src_stage, beta_stage, dst_stage, src_offs, beta_offs, dst_offs, len,
            );
        }
        X86Token::V2(t) => {
            return x86::batch_v2::g_rep_zero_f32_finite_batch(
                t, src_stage, beta_stage, dst_stage, src_offs, beta_offs, dst_offs, len,
            );
        }
        X86Token::V1(t) => {
            return x86::batch_v1::g_rep_zero_f32_finite_batch(
                t, src_stage, beta_stage, dst_stage, src_offs, beta_offs, dst_offs, len,
            );
        }
        X86Token::Scalar => {}
    }
    scalar::g_rep_zero_f32_finite_batch(
        src_stage, beta_stage, dst_stage, src_offs, beta_offs, dst_offs, len,
    );
}

#[inline]
pub(crate) fn g_rep_zero_i32_finite_batch(
    src_stage: &[i32],
    beta_stage: &[u8],
    dst_stage: &mut [i32],
    src_offs: &[usize],
    beta_offs: &[usize],
    dst_offs: &[usize],
    len: usize,
) {
    if len < 4 {
        scalar::g_rep_zero_i32_finite_batch(
            src_stage, beta_stage, dst_stage, src_offs, beta_offs, dst_offs, len,
        );
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => {
            return x86::batch_v4::g_rep_zero_i32_finite_batch(
                t, src_stage, beta_stage, dst_stage, src_offs, beta_offs, dst_offs, len,
            );
        }
        X86Token::V3(t) => {
            return x86::batch_v3::g_rep_zero_i32_finite_batch(
                t, src_stage, beta_stage, dst_stage, src_offs, beta_offs, dst_offs, len,
            );
        }
        X86Token::V2(t) => {
            return x86::batch_v2::g_rep_zero_i32_finite_batch(
                t, src_stage, beta_stage, dst_stage, src_offs, beta_offs, dst_offs, len,
            );
        }
        X86Token::V1(t) => {
            return x86::batch_v1::g_rep_zero_i32_finite_batch(
                t, src_stage, beta_stage, dst_stage, src_offs, beta_offs, dst_offs, len,
            );
        }
        X86Token::Scalar => {}
    }
    scalar::g_rep_zero_i32_finite_batch(
        src_stage, beta_stage, dst_stage, src_offs, beta_offs, dst_offs, len,
    );
}

#[inline]
pub(crate) fn rate0_zero_f_and_g_zero_f32_batch(
    src_stage: &[f32],
    dst_stage: &mut [f32],
    src_offs: &[usize],
    dst_offs: &[usize],
    len: usize,
    costs_out: &mut [f64],
) {
    if len < 4 {
        scalar::rate0_zero_f_and_g_zero_f32_batch(
            src_stage, dst_stage, src_offs, dst_offs, len, costs_out,
        );
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => {
            return x86::batch_v4::rate0_zero_f_and_g_zero_f32_batch(
                t, src_stage, dst_stage, src_offs, dst_offs, len, costs_out,
            );
        }
        X86Token::V3(t) => {
            return x86::batch_v3::rate0_zero_f_and_g_zero_f32_batch(
                t, src_stage, dst_stage, src_offs, dst_offs, len, costs_out,
            );
        }
        X86Token::V2(t) => {
            return x86::batch_v2::rate0_zero_f_and_g_zero_f32_batch(
                t, src_stage, dst_stage, src_offs, dst_offs, len, costs_out,
            );
        }
        X86Token::V1(t) => {
            return x86::batch_v1::rate0_zero_f_and_g_zero_f32_batch(
                t, src_stage, dst_stage, src_offs, dst_offs, len, costs_out,
            );
        }
        X86Token::Scalar => {}
    }
    scalar::rate0_zero_f_and_g_zero_f32_batch(
        src_stage, dst_stage, src_offs, dst_offs, len, costs_out,
    );
}

#[inline]
pub(crate) fn rate0_zero_f_and_g_zero_i32_batch(
    src_stage: &[i32],
    dst_stage: &mut [i32],
    src_offs: &[usize],
    dst_offs: &[usize],
    len: usize,
    costs_out: &mut [u64],
) {
    if len < 4 {
        scalar::rate0_zero_f_and_g_zero_i32_batch(
            src_stage, dst_stage, src_offs, dst_offs, len, costs_out,
        );
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => {
            return x86::batch_v4::rate0_zero_f_and_g_zero_i32_batch(
                t, src_stage, dst_stage, src_offs, dst_offs, len, costs_out,
            );
        }
        X86Token::V3(t) => {
            return x86::batch_v3::rate0_zero_f_and_g_zero_i32_batch(
                t, src_stage, dst_stage, src_offs, dst_offs, len, costs_out,
            );
        }
        X86Token::V2(t) => {
            return x86::batch_v2::rate0_zero_f_and_g_zero_i32_batch(
                t, src_stage, dst_stage, src_offs, dst_offs, len, costs_out,
            );
        }
        X86Token::V1(t) => {
            return x86::batch_v1::rate0_zero_f_and_g_zero_i32_batch(
                t, src_stage, dst_stage, src_offs, dst_offs, len, costs_out,
            );
        }
        X86Token::Scalar => {}
    }
    scalar::rate0_zero_f_and_g_zero_i32_batch(
        src_stage, dst_stage, src_offs, dst_offs, len, costs_out,
    );
}

#[inline]
pub(crate) fn rep_costs_f32_finite_batch(
    src_stage: &[f32],
    src_offs: &[usize],
    beta0: Option<&[u8]>,
    len: usize,
    costs_out: &mut [(f64, f64)],
) {
    if len < 4 {
        scalar::rep_costs_f32_finite_batch(src_stage, src_offs, beta0, len, costs_out);
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => {
            return x86::batch_v4::rep_costs_f32_finite_batch(
                t, src_stage, src_offs, beta0, len, costs_out,
            );
        }
        X86Token::V3(t) => {
            return x86::batch_v3::rep_costs_f32_finite_batch(
                t, src_stage, src_offs, beta0, len, costs_out,
            );
        }
        X86Token::V2(t) => {
            return x86::batch_v2::rep_costs_f32_finite_batch(
                t, src_stage, src_offs, beta0, len, costs_out,
            );
        }
        X86Token::V1(t) => {
            return x86::batch_v1::rep_costs_f32_finite_batch(
                t, src_stage, src_offs, beta0, len, costs_out,
            );
        }
        X86Token::Scalar => {}
    }
    scalar::rep_costs_f32_finite_batch(src_stage, src_offs, beta0, len, costs_out);
}

#[inline]
pub(crate) fn rep_costs_i32_finite_batch(
    src_stage: &[i32],
    src_offs: &[usize],
    beta0: Option<&[u8]>,
    len: usize,
    costs_out: &mut [(u64, u64)],
) {
    if len < 4 {
        scalar::rep_costs_i32_finite_batch(src_stage, src_offs, beta0, len, costs_out);
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => {
            return x86::batch_v4::rep_costs_i32_finite_batch(
                t, src_stage, src_offs, beta0, len, costs_out,
            );
        }
        X86Token::V3(t) => {
            return x86::batch_v3::rep_costs_i32_finite_batch(
                t, src_stage, src_offs, beta0, len, costs_out,
            );
        }
        X86Token::V2(t) => {
            return x86::batch_v2::rep_costs_i32_finite_batch(
                t, src_stage, src_offs, beta0, len, costs_out,
            );
        }
        X86Token::V1(t) => {
            return x86::batch_v1::rep_costs_i32_finite_batch(
                t, src_stage, src_offs, beta0, len, costs_out,
            );
        }
        X86Token::Scalar => {}
    }
    scalar::rep_costs_i32_finite_batch(src_stage, src_offs, beta0, len, costs_out);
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
    debug_assert!((1..=5).contains(&r) && r <= m);
    if m < 8 {
        scalar::extract_top_f32_batch(
            src_stage,
            src_offs,
            m,
            r,
            hard_buf,
            hard_parity_out,
            mags_out,
        );
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => {
            return x86::batch_v4::extract_top_f32_batch(
                t,
                src_stage,
                src_offs,
                m,
                r,
                hard_buf,
                hard_parity_out,
                mags_out,
            );
        }
        X86Token::V3(t) => {
            return x86::batch_v3::extract_top_f32_batch(
                t,
                src_stage,
                src_offs,
                m,
                r,
                hard_buf,
                hard_parity_out,
                mags_out,
            );
        }
        X86Token::V2(t) => {
            return x86::batch_v2::extract_top_f32_batch(
                t,
                src_stage,
                src_offs,
                m,
                r,
                hard_buf,
                hard_parity_out,
                mags_out,
            );
        }
        X86Token::V1(t) => {
            return x86::batch_v1::extract_top_f32_batch(
                t,
                src_stage,
                src_offs,
                m,
                r,
                hard_buf,
                hard_parity_out,
                mags_out,
            );
        }
        X86Token::Scalar => {}
    }
    scalar::extract_top_f32_batch(
        src_stage,
        src_offs,
        m,
        r,
        hard_buf,
        hard_parity_out,
        mags_out,
    );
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
    debug_assert!((1..=5).contains(&r) && r <= m);
    if m < 8 {
        scalar::extract_top_i32_batch(
            src_stage,
            src_offs,
            m,
            r,
            hard_buf,
            hard_parity_out,
            mags_out,
        );
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match DISPATCH.x86 {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => {
            return x86::batch_v4::extract_top_i32_batch(
                t,
                src_stage,
                src_offs,
                m,
                r,
                hard_buf,
                hard_parity_out,
                mags_out,
            );
        }
        X86Token::V3(t) => {
            return x86::batch_v3::extract_top_i32_batch(
                t,
                src_stage,
                src_offs,
                m,
                r,
                hard_buf,
                hard_parity_out,
                mags_out,
            );
        }
        X86Token::V2(t) => {
            return x86::batch_v2::extract_top_i32_batch(
                t,
                src_stage,
                src_offs,
                m,
                r,
                hard_buf,
                hard_parity_out,
                mags_out,
            );
        }
        X86Token::V1(t) => {
            return x86::batch_v1::extract_top_i32_batch(
                t,
                src_stage,
                src_offs,
                m,
                r,
                hard_buf,
                hard_parity_out,
                mags_out,
            );
        }
        X86Token::Scalar => {}
    }
    scalar::extract_top_i32_batch(
        src_stage,
        src_offs,
        m,
        r,
        hard_buf,
        hard_parity_out,
        mags_out,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arith::I32_FINITE_MAX;
    use alloc::vec;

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

            let mut g_got_i = vec![0i32; len];
            let mut g_exp_i = vec![0i32; len];
            g_zero_i32_finite(&a_i32, &b_i32, &mut g_got_i);
            scalar::g_zero_i32_finite(&a_i32, &b_i32, &mut g_exp_i);
            assert_eq!(g_got_i, g_exp_i);

            let mut fg_got_i = vec![0i32; len];
            let mut fg_exp_i = vec![0i32; len];
            let c_got_i = rate0_zero_f_cost_and_g_zero_i32(&a_i32, &b_i32, &mut fg_got_i);
            let c_exp_i = scalar::rate0_zero_f_cost_and_g_zero_i32(&a_i32, &b_i32, &mut fg_exp_i);
            assert_eq!(fg_got_i, fg_exp_i);
            assert_eq!(c_got_i, c_exp_i);

            let mut g_got_f = vec![0.0f32; len];
            let mut g_exp_f = vec![0.0f32; len];
            g_zero_f32_finite(&a_f32, &b_f32, &mut g_got_f);
            scalar::g_zero_f32_finite(&a_f32, &b_f32, &mut g_exp_f);
            for (g, e) in g_got_f.iter().zip(&g_exp_f) {
                assert_eq!(g.to_bits(), e.to_bits());
            }

            let mut fg_got_f = vec![0.0f32; len];
            let mut fg_exp_f = vec![0.0f32; len];
            let c_got_f = rate0_zero_f_cost_and_g_zero_f32(&a_f32, &b_f32, &mut fg_got_f);
            let c_exp_f = scalar::rate0_zero_f_cost_and_g_zero_f32(&a_f32, &b_f32, &mut fg_exp_f);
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
            f_min_sum_f32(&dy_a, &dy_b, &mut f_tmp);
            let sep_cost = rate0_cost_f32_finite(&f_tmp, &zeros);
            let mut fg_dy = vec![0.0f32; len];
            let fus_cost = rate0_zero_f_cost_and_g_zero_f32(&dy_a, &dy_b, &mut fg_dy);
            assert_eq!(fus_cost.to_bits(), sep_cost.to_bits());

            let r0_got = rate0_cost_f32_finite(&a_f32, &beta);
            let r0_exp = scalar::rate0_cost_f32_finite(&a_f32, &beta);
            assert_eq!(r0_got.to_bits(), r0_exp.to_bits());

            let (rp0_got, rp1_got) = rep_costs_f32_finite(&a_f32, &beta);
            let (rp0_exp, rp1_exp) = scalar::rep_costs_f32_finite(&a_f32, &beta);
            assert_eq!(rp0_got.to_bits(), rp0_exp.to_bits());
            assert_eq!(rp1_got.to_bits(), rp1_exp.to_bits());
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

            let mut dst_got_f = vec![0.0f32; paths * len];
            let mut dst_exp_f = vec![0.0f32; paths * len];
            let mut dst_got_i = vec![0i32; paths * len];
            let mut dst_exp_i = vec![0i32; paths * len];

            f_min_sum_f32_batch(&src_f, &mut dst_got_f, &src_offs, &dst_offs, len);
            scalar::f_min_sum_f32_batch(&src_f, &mut dst_exp_f, &src_offs, &dst_offs, len);
            for (g, e) in dst_got_f.iter().zip(&dst_exp_f) {
                assert_eq!(g.to_bits(), e.to_bits());
            }

            f_min_sum_i32_batch(&src_i, &mut dst_got_i, &src_offs, &dst_offs, len);
            scalar::f_min_sum_i32_batch(&src_i, &mut dst_exp_i, &src_offs, &dst_offs, len);
            assert_eq!(dst_got_i, dst_exp_i);

            g_f32_finite_batch(
                &src_f,
                &beta_g,
                &mut dst_got_f,
                &src_offs,
                &beta_offs,
                &dst_offs,
                len,
            );
            scalar::g_f32_finite_batch(
                &src_f,
                &beta_g,
                &mut dst_exp_f,
                &src_offs,
                &beta_offs,
                &dst_offs,
                len,
            );
            for (g, e) in dst_got_f.iter().zip(&dst_exp_f) {
                assert_eq!(g.to_bits(), e.to_bits());
            }

            g_i32_finite_batch(
                &src_i,
                &beta_g,
                &mut dst_got_i,
                &src_offs,
                &beta_offs,
                &dst_offs,
                len,
            );
            scalar::g_i32_finite_batch(
                &src_i,
                &beta_g,
                &mut dst_exp_i,
                &src_offs,
                &beta_offs,
                &dst_offs,
                len,
            );
            assert_eq!(dst_got_i, dst_exp_i);

            g_zero_f32_finite_batch(&src_f, &mut dst_got_f, &src_offs, &dst_offs, len);
            scalar::g_zero_f32_finite_batch(&src_f, &mut dst_exp_f, &src_offs, &dst_offs, len);
            for (g, e) in dst_got_f.iter().zip(&dst_exp_f) {
                assert_eq!(g.to_bits(), e.to_bits());
            }

            g_zero_i32_finite_batch(&src_i, &mut dst_got_i, &src_offs, &dst_offs, len);
            scalar::g_zero_i32_finite_batch(&src_i, &mut dst_exp_i, &src_offs, &dst_offs, len);
            assert_eq!(dst_got_i, dst_exp_i);

            g_rep_zero_f32_finite_batch(
                &src_f,
                &beta_g,
                &mut dst_got_f,
                &src_offs,
                &beta_offs,
                &dst_offs,
                len,
            );
            scalar::g_rep_zero_f32_finite_batch(
                &src_f,
                &beta_g,
                &mut dst_exp_f,
                &src_offs,
                &beta_offs,
                &dst_offs,
                len,
            );
            for (g, e) in dst_got_f.iter().zip(&dst_exp_f) {
                assert_eq!(g.to_bits(), e.to_bits());
            }

            g_rep_zero_i32_finite_batch(
                &src_i,
                &beta_g,
                &mut dst_got_i,
                &src_offs,
                &beta_offs,
                &dst_offs,
                len,
            );
            scalar::g_rep_zero_i32_finite_batch(
                &src_i,
                &beta_g,
                &mut dst_exp_i,
                &src_offs,
                &beta_offs,
                &dst_offs,
                len,
            );
            assert_eq!(dst_got_i, dst_exp_i);

            let mut c_got_f = vec![0.0f64; paths];
            let mut c_exp_f = vec![0.0f64; paths];
            rate0_zero_f_and_g_zero_f32_batch(
                &src_f,
                &mut dst_got_f,
                &src_offs,
                &dst_offs,
                len,
                &mut c_got_f,
            );
            scalar::rate0_zero_f_and_g_zero_f32_batch(
                &src_f,
                &mut dst_exp_f,
                &src_offs,
                &dst_offs,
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
            rate0_zero_f_and_g_zero_i32_batch(
                &src_i,
                &mut dst_got_i,
                &src_offs,
                &dst_offs,
                len,
                &mut c_got_i,
            );
            scalar::rate0_zero_f_and_g_zero_i32_batch(
                &src_i,
                &mut dst_exp_i,
                &src_offs,
                &dst_offs,
                len,
                &mut c_exp_i,
            );
            assert_eq!(dst_got_i, dst_exp_i);
            assert_eq!(c_got_i, c_exp_i);

            for opt_b in [None, Some(beta_rep.as_slice())] {
                let mut rc_got_f = vec![(0.0f64, 0.0f64); paths];
                let mut rc_exp_f = vec![(0.0f64, 0.0f64); paths];
                rep_costs_f32_finite_batch(&src_f, &src_offs, opt_b, len, &mut rc_got_f);
                scalar::rep_costs_f32_finite_batch(&src_f, &src_offs, opt_b, len, &mut rc_exp_f);
                for (g, e) in rc_got_f.iter().zip(&rc_exp_f) {
                    assert_eq!(g.0.to_bits(), e.0.to_bits());
                    assert_eq!(g.1.to_bits(), e.1.to_bits());
                }

                let mut rc_got_i = vec![(0u64, 0u64); paths];
                let mut rc_exp_i = vec![(0u64, 0u64); paths];
                rep_costs_i32_finite_batch(&src_i, &src_offs, opt_b, len, &mut rc_got_i);
                scalar::rep_costs_i32_finite_batch(&src_i, &src_offs, opt_b, len, &mut rc_exp_i);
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
                    extract_top_f32_batch(
                        &src_f,
                        &src_offs,
                        len,
                        r,
                        &mut h_got,
                        &mut p_got,
                        &mut m_got_f,
                    );
                    scalar::extract_top_f32_batch(
                        &src_f,
                        &src_offs,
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
                    extract_top_i32_batch(
                        &src_i,
                        &src_offs,
                        len,
                        r,
                        &mut h_got,
                        &mut p_got,
                        &mut m_got_i,
                    );
                    scalar::extract_top_i32_batch(
                        &src_i,
                        &src_offs,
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
        }
    }
}
