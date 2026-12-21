//! Safe `#[archmage::attune(wrap, import_intrinsics)]` and `#[archmage::attune]` x86-64
//! kernels (`V4`, `V3`, `V2`, `V1`).
//!
//! Every entry operates on typed slice chunks (`as_chunks` / `as_chunks_mut`)
//! using reference-based unaligned loads/stores, with exact cascading `#[attune]`
//! tails so upper-tier entry points never cross nested `#[attune(wrap)]` boundaries.

use super::scalar::{self, MAX_TOP_R};
use crate::arith::HardParityMin;
use archmage::{X64V1Token, X64V2Token, X64V3Token};
use core::arch::x86_64::{__m128i, __m256i};

#[cfg(feature = "simd512")]
use archmage::X64V4Token;
#[cfg(feature = "simd512")]
use core::arch::x86_64::__m512i;

/// Lookup table mapping a 4-bit sign mask (`movemask_ps`) to four `0 | 1` bytes.
const MASK4_TO_BYTES: [[u8; 4]; 16] = {
    let mut tbl = [[0u8; 4]; 16];
    let mut m = 0usize;
    while m < 16 {
        #[allow(clippy::cast_possible_truncation)]
        {
            tbl[m] = [
                (m & 1) as u8,
                ((m >> 1) & 1) as u8,
                ((m >> 2) & 1) as u8,
                ((m >> 3) & 1) as u8,
            ];
        }
        m += 1;
    }
    tbl
};

#[inline]
fn fold_mask(mut acc: f64, tmp: &[f32], mut mask: u32) -> f64 {
    while mask != 0 {
        let idx = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        acc += f64::from(tmp[idx]);
    }
    acc
}

#[inline]
fn fold_rep_mask(
    mut c0: f64,
    mut c1: f64,
    tmp: &[f32],
    disagree: u32,
    all_mask: u32,
) -> (f64, f64) {
    if disagree == 0 {
        for &t in tmp {
            c1 += f64::from(t);
        }
    } else if disagree == all_mask {
        for &t in tmp {
            c0 += f64::from(t);
        }
    } else {
        for (idx, &t) in tmp.iter().enumerate() {
            let f = f64::from(t);
            if (disagree & (1u32 << idx)) != 0 {
                c0 += f;
            } else {
                c1 += f;
            }
        }
    }
    (c0, c1)
}

#[derive(Clone, Copy)]
struct ParityMinState {
    parity_bits: u32,
    min1: i32,
    min2: i32,
    index: usize,
}

#[inline]
fn update_min2_chunk<const N: usize>(mags: &[i32; N], base: usize, state: &mut ParityMinState) {
    for (rel, &m) in mags.iter().enumerate() {
        if m < state.min1 {
            state.min2 = state.min1;
            state.min1 = m;
            state.index = base + rel;
        } else if m < state.min2 {
            state.min2 = m;
        }
    }
}

#[inline]
fn hard_parity_min_scalar_tail(
    llrs: &[i32],
    hard_out: &mut [u8],
    base: usize,
    state: &mut ParityMinState,
) {
    for (rel, (&v, h)) in llrs.iter().zip(hard_out.iter_mut()).enumerate() {
        let bit = u8::from(v < 0);
        *h = bit;
        state.parity_bits ^= u32::from(bit);
        let sa = v >> 31;
        let mag = (v ^ sa).wrapping_sub(sa);
        if mag < state.min1 {
            state.min2 = state.min1;
            state.min1 = mag;
            state.index = base + rel;
        } else if mag < state.min2 {
            state.min2 = mag;
        }
    }
}

#[inline]
fn finish_parity_min(state: ParityMinState) -> HardParityMin {
    #[allow(clippy::cast_possible_truncation)]
    let parity = (state.parity_bits.count_ones() & 1) as u8;
    HardParityMin {
        parity,
        min1: state.min1,
        min2: state.min2,
        index: state.index,
    }
}

// ============================================================================
// V1 (SSE2-only) helpers & kernels
// ============================================================================

#[inline]
#[archmage::attune(v1, import_intrinsics)]
fn select_sse2(mask: __m128i, a: __m128i, b: __m128i) -> __m128i {
    _mm_or_si128(_mm_and_si128(mask, a), _mm_andnot_si128(mask, b))
}

#[inline]
#[archmage::attune(v1, import_intrinsics)]
fn hsum_u64x2(acc: __m128i) -> u64 {
    let hi = _mm_unpackhi_epi64(acc, acc);
    let sum = _mm_add_epi64(acc, hi);
    #[allow(clippy::cast_sign_loss)]
    {
        _mm_cvtsi128_si64(sum) as u64
    }
}

#[inline]
#[archmage::attune(v1, import_intrinsics)]
pub(super) fn f_min_sum_i32_v1_body(a: &[i32], b: &[i32], dst: &mut [i32]) {
    let (a_chunks, a_rest) = a.as_chunks::<4>();
    let (b_chunks, b_rest) = b.as_chunks::<4>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<4>();
    for ((ac, bc), dc) in a_chunks.iter().zip(b_chunks).zip(d_chunks) {
        let av = _mm_loadu_si128(ac);
        let bv = _mm_loadu_si128(bc);
        let sa = _mm_srai_epi32::<31>(av);
        let sb = _mm_srai_epi32::<31>(bv);
        let abs_a = _mm_sub_epi32(_mm_xor_si128(av, sa), sa);
        let abs_b = _mm_sub_epi32(_mm_xor_si128(bv, sb), sb);
        let gt = _mm_cmpgt_epi32(abs_a, abs_b);
        let m = select_sse2(gt, abs_b, abs_a);
        let s = _mm_xor_si128(sa, sb);
        let res = _mm_sub_epi32(_mm_xor_si128(m, s), s);
        _mm_storeu_si128(dc, res);
    }
    scalar::f_min_sum_i32(a_rest, b_rest, d_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn f_min_sum_i32_v1(_token: X64V1Token, a: &[i32], b: &[i32], dst: &mut [i32]) {
    f_min_sum_i32_v1_body(a, b, dst);
}

#[inline]
#[archmage::attune(v1, import_intrinsics)]
pub(super) fn f_min_sum_f32_v1_body(a: &[f32], b: &[f32], dst: &mut [f32]) {
    let abs_mask = _mm_castsi128_ps(_mm_set1_epi32(0x7fff_ffff));
    let sign_mask = _mm_castsi128_ps(_mm_set1_epi32(i32::MIN));
    let zero = _mm_setzero_ps();
    let (a_chunks, a_rest) = a.as_chunks::<4>();
    let (b_chunks, b_rest) = b.as_chunks::<4>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<4>();
    for ((ac, bc), dc) in a_chunks.iter().zip(b_chunks).zip(d_chunks) {
        let av = _mm_loadu_ps(ac);
        let bv = _mm_loadu_ps(bc);
        let abs_a = _mm_and_ps(av, abs_mask);
        let abs_b = _mm_and_ps(bv, abs_mask);
        let m = _mm_min_ps(abs_a, abs_b);
        let sign = _mm_and_ps(_mm_xor_ps(av, bv), sign_mask);
        let nz = _mm_cmpneq_ps(m, zero);
        _mm_storeu_ps(dc, _mm_or_ps(m, _mm_and_ps(sign, nz)));
    }
    scalar::f_min_sum_f32(a_rest, b_rest, d_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn f_min_sum_f32_v1(_token: X64V1Token, a: &[f32], b: &[f32], dst: &mut [f32]) {
    f_min_sum_f32_v1_body(a, b, dst);
}

#[inline]
#[archmage::attune(v1, import_intrinsics)]
pub(super) fn g_i32_finite_v1_body(a: &[i32], b: &[i32], bits: &[u8], dst: &mut [i32]) {
    let zero = _mm_setzero_si128();
    let one = _mm_set1_epi32(1);
    let (a_chunks, a_rest) = a.as_chunks::<4>();
    let (b_chunks, b_rest) = b.as_chunks::<4>();
    let (bit_chunks, bit_rest) = bits.as_chunks::<4>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<4>();
    for (((ac, bc), bitc), dc) in a_chunks.iter().zip(b_chunks).zip(bit_chunks).zip(d_chunks) {
        let b_u8 = _mm_cvtsi32_si128(i32::from_le_bytes(*bitc));
        let b_u16 = _mm_unpacklo_epi8(b_u8, zero);
        let b_i32 = _mm_and_si128(_mm_unpacklo_epi16(b_u16, zero), one);
        let mask = _mm_sub_epi32(zero, b_i32);
        let av = _mm_loadu_si128(ac);
        let bv = _mm_loadu_si128(bc);
        let a_signed = _mm_sub_epi32(_mm_xor_si128(av, mask), mask);
        _mm_storeu_si128(dc, _mm_add_epi32(bv, a_signed));
    }
    scalar::g_i32_finite(a_rest, b_rest, bit_rest, d_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn g_i32_finite_v1(
    _token: X64V1Token,
    a: &[i32],
    b: &[i32],
    bits: &[u8],
    dst: &mut [i32],
) {
    g_i32_finite_v1_body(a, b, bits, dst);
}

#[inline]
#[archmage::attune(v1, import_intrinsics)]
pub(super) fn g_zero_i32_finite_v1_body(a: &[i32], b: &[i32], dst: &mut [i32]) {
    let (a_chunks, a_rest) = a.as_chunks::<4>();
    let (b_chunks, b_rest) = b.as_chunks::<4>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<4>();
    for ((ac, bc), dc) in a_chunks.iter().zip(b_chunks).zip(d_chunks) {
        let av = _mm_loadu_si128(ac);
        let bv = _mm_loadu_si128(bc);
        _mm_storeu_si128(dc, _mm_add_epi32(bv, av));
    }
    scalar::g_zero_i32_finite(a_rest, b_rest, d_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn g_zero_i32_finite_v1(_token: X64V1Token, a: &[i32], b: &[i32], dst: &mut [i32]) {
    g_zero_i32_finite_v1_body(a, b, dst);
}

#[inline]
#[archmage::attune(v1, import_intrinsics)]
pub(super) fn g_f32_finite_v1_body(a: &[f32], b: &[f32], bits: &[u8], dst: &mut [f32]) {
    let zero = _mm_setzero_ps();
    let zero_i = _mm_setzero_si128();
    let fmax = _mm_set1_ps(f32::MAX);
    let neg_fmax = _mm_set1_ps(-f32::MAX);
    let (a_chunks, a_rest) = a.as_chunks::<4>();
    let (b_chunks, b_rest) = b.as_chunks::<4>();
    let (bit_chunks, bit_rest) = bits.as_chunks::<4>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<4>();
    for (((ac, bc), bitc), dc) in a_chunks.iter().zip(b_chunks).zip(bit_chunks).zip(d_chunks) {
        let b_u8 = _mm_cvtsi32_si128(i32::from_le_bytes(*bitc));
        let b_i32 = _mm_unpacklo_epi16(_mm_unpacklo_epi8(b_u8, zero_i), zero_i);
        let sign = _mm_castsi128_ps(_mm_slli_epi32::<31>(b_i32));
        let av = _mm_loadu_ps(ac);
        let bv = _mm_loadu_ps(bc);
        let a_signed = _mm_xor_ps(av, sign);
        let norm = _mm_add_ps(_mm_add_ps(bv, a_signed), zero);
        _mm_storeu_ps(dc, _mm_max_ps(_mm_min_ps(norm, fmax), neg_fmax));
    }
    scalar::g_f32_finite(a_rest, b_rest, bit_rest, d_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn g_f32_finite_v1(
    _token: X64V1Token,
    a: &[f32],
    b: &[f32],
    bits: &[u8],
    dst: &mut [f32],
) {
    g_f32_finite_v1_body(a, b, bits, dst);
}

#[inline]
#[archmage::attune(v1, import_intrinsics)]
pub(super) fn g_zero_f32_finite_v1_body(a: &[f32], b: &[f32], dst: &mut [f32]) {
    let zero = _mm_setzero_ps();
    let fmax = _mm_set1_ps(f32::MAX);
    let neg_fmax = _mm_set1_ps(-f32::MAX);
    let (a_chunks, a_rest) = a.as_chunks::<4>();
    let (b_chunks, b_rest) = b.as_chunks::<4>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<4>();
    for ((ac, bc), dc) in a_chunks.iter().zip(b_chunks).zip(d_chunks) {
        let av = _mm_loadu_ps(ac);
        let bv = _mm_loadu_ps(bc);
        let norm = _mm_add_ps(_mm_add_ps(bv, av), zero);
        _mm_storeu_ps(dc, _mm_max_ps(_mm_min_ps(norm, fmax), neg_fmax));
    }
    scalar::g_zero_f32_finite(a_rest, b_rest, d_rest);
}

#[inline]
#[archmage::attune(v1, import_intrinsics)]
pub(super) fn g_neg_f32_finite_v1_body(a: &[f32], b: &[f32], dst: &mut [f32]) {
    let zero = _mm_setzero_ps();
    let fmax = _mm_set1_ps(f32::MAX);
    let neg_fmax = _mm_set1_ps(-f32::MAX);
    let (a_chunks, a_rest) = a.as_chunks::<4>();
    let (b_chunks, b_rest) = b.as_chunks::<4>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<4>();
    for ((ac, bc), dc) in a_chunks.iter().zip(b_chunks).zip(d_chunks) {
        let av = _mm_loadu_ps(ac);
        let bv = _mm_loadu_ps(bc);
        let norm = _mm_add_ps(_mm_sub_ps(bv, av), zero);
        _mm_storeu_ps(dc, _mm_max_ps(_mm_min_ps(norm, fmax), neg_fmax));
    }
    scalar::g_rep_zero_f32_finite(a_rest, b_rest, 1, d_rest);
}

#[inline]
#[archmage::attune(v1, import_intrinsics)]
pub(super) fn g_neg_i32_finite_v1_body(a: &[i32], b: &[i32], dst: &mut [i32]) {
    let (a_chunks, a_rest) = a.as_chunks::<4>();
    let (b_chunks, b_rest) = b.as_chunks::<4>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<4>();
    for ((ac, bc), dc) in a_chunks.iter().zip(b_chunks).zip(d_chunks) {
        let av = _mm_loadu_si128(ac);
        let bv = _mm_loadu_si128(bc);
        _mm_storeu_si128(dc, _mm_sub_epi32(bv, av));
    }
    scalar::g_rep_zero_i32_finite(a_rest, b_rest, 1, d_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn g_zero_f32_finite_v1(_token: X64V1Token, a: &[f32], b: &[f32], dst: &mut [f32]) {
    g_zero_f32_finite_v1_body(a, b, dst);
}

#[inline]
#[archmage::attune(v1, import_intrinsics)]
pub(super) fn xor_assign_u8_v1_body(dst: &mut [u8], src: &[u8]) {
    let (d_chunks, d_rest) = dst.as_chunks_mut::<16>();
    let (s_chunks, s_rest) = src.as_chunks::<16>();
    for (dc, sc) in d_chunks.iter_mut().zip(s_chunks) {
        let res = _mm_xor_si128(_mm_loadu_si128(&*dc), _mm_loadu_si128(sc));
        _mm_storeu_si128(dc, res);
    }
    scalar::xor_assign_u8(d_rest, s_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn xor_assign_u8_v1(_token: X64V1Token, dst: &mut [u8], src: &[u8]) {
    xor_assign_u8_v1_body(dst, src);
}

#[inline]
#[archmage::attune(v1, import_intrinsics)]
pub(super) fn rate0_cost_i32_finite_v1_body(llrs: &[i32], beta: &[u8]) -> u64 {
    let zero = _mm_setzero_si128();
    let one = _mm_set1_epi32(1);
    let mut acc = _mm_setzero_si128();
    let (v_chunks, v_rest) = llrs.as_chunks::<4>();
    let (b_chunks, b_rest) = beta.as_chunks::<4>();
    for (vc, bc) in v_chunks.iter().zip(b_chunks) {
        let v = _mm_loadu_si128(vc);
        let sa = _mm_srai_epi32::<31>(v);
        let abs_v = _mm_sub_epi32(_mm_xor_si128(v, sa), sa);
        let b_u8 = _mm_cvtsi32_si128(i32::from_le_bytes(*bc));
        let b_i32 = _mm_and_si128(_mm_unpacklo_epi16(_mm_unpacklo_epi8(b_u8, zero), zero), one);
        let want = _mm_sub_epi32(zero, b_i32);
        let term = _mm_and_si128(abs_v, _mm_xor_si128(sa, want));
        let lo = _mm_unpacklo_epi32(term, zero);
        let hi = _mm_unpackhi_epi32(term, zero);
        acc = _mm_add_epi64(acc, _mm_add_epi64(lo, hi));
    }
    hsum_u64x2(acc) + scalar::rate0_cost_i32_finite(v_rest, b_rest)
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn rate0_cost_i32_finite_v1(_token: X64V1Token, llrs: &[i32], beta: &[u8]) -> u64 {
    rate0_cost_i32_finite_v1_body(llrs, beta)
}

#[inline]
#[archmage::attune(v1, import_intrinsics)]
pub(super) fn rep_costs_i32_finite_v1_body_opt<const HAS_BETA0: bool>(
    llrs: &[i32],
    beta0: &[u8],
) -> (u64, u64) {
    let zero = _mm_setzero_si128();
    let one = _mm_set1_epi32(1);
    let mut acc0 = _mm_setzero_si128();
    let mut acc1 = _mm_setzero_si128();
    let (v_chunks, v_rest) = llrs.as_chunks::<4>();
    let (b_chunks, _) = beta0.as_chunks::<4>();
    for (chunk_idx, vc) in v_chunks.iter().enumerate() {
        let v = _mm_loadu_si128(vc);
        let sa = _mm_srai_epi32::<31>(v);
        let abs_v = _mm_sub_epi32(_mm_xor_si128(v, sa), sa);
        let disagree = if HAS_BETA0 {
            let bc = &b_chunks[chunk_idx];
            let b_u8 = _mm_cvtsi32_si128(i32::from_le_bytes(*bc));
            let b_i32 = _mm_and_si128(_mm_unpacklo_epi16(_mm_unpacklo_epi8(b_u8, zero), zero), one);
            let want = _mm_sub_epi32(zero, b_i32);
            _mm_xor_si128(sa, want)
        } else {
            sa
        };
        let term0 = _mm_and_si128(abs_v, disagree);
        let term1 = _mm_sub_epi32(abs_v, term0);
        acc0 = _mm_add_epi64(
            acc0,
            _mm_add_epi64(
                _mm_unpacklo_epi32(term0, zero),
                _mm_unpackhi_epi32(term0, zero),
            ),
        );
        acc1 = _mm_add_epi64(
            acc1,
            _mm_add_epi64(
                _mm_unpacklo_epi32(term1, zero),
                _mm_unpackhi_epi32(term1, zero),
            ),
        );
    }
    let (t0, t1) = if HAS_BETA0 {
        scalar::rep_costs_i32_finite(v_rest, &beta0[v_chunks.len() * 4..])
    } else {
        scalar::rep_costs_i32_zero_beta0(v_rest)
    };
    (hsum_u64x2(acc0) + t0, hsum_u64x2(acc1) + t1)
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn rep_costs_i32_finite_v1(
    _token: X64V1Token,
    llrs: &[i32],
    beta0: &[u8],
) -> (u64, u64) {
    rep_costs_i32_finite_v1_body_opt::<true>(llrs, beta0)
}

#[inline]
#[archmage::attune(v1, import_intrinsics)]
pub(super) fn rate0_cost_f32_finite_v1_body(llrs: &[f32], beta: &[u8], mut acc: f64) -> f64 {
    let zero_i = _mm_setzero_si128();
    let abs_mask = _mm_set1_epi32(0x7fff_ffff);
    let (v_chunks, v_rest) = llrs.as_chunks::<4>();
    let (b_chunks, b_rest) = beta.as_chunks::<4>();
    for (vc, bc) in v_chunks.iter().zip(b_chunks) {
        let vi = _mm_castps_si128(_mm_loadu_ps(vc));
        let b_u8 = _mm_cvtsi32_si128(i32::from_le_bytes(*bc));
        let b_i32 = _mm_unpacklo_epi16(_mm_unpacklo_epi8(b_u8, zero_i), zero_i);
        let want_sign = _mm_slli_epi32::<31>(b_i32);
        #[allow(clippy::cast_sign_loss)]
        let disagree =
            (_mm_movemask_ps(_mm_castsi128_ps(_mm_xor_si128(vi, want_sign))) as u32) & 0xf;
        if disagree != 0 {
            let mut tmp = [0.0f32; 4];
            _mm_storeu_ps(&mut tmp, _mm_castsi128_ps(_mm_and_si128(vi, abs_mask)));
            acc = fold_mask(acc, &tmp, disagree);
        }
    }
    scalar::rate0_cost_f32_finite_acc(v_rest, b_rest, acc)
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn rate0_cost_f32_finite_v1(_token: X64V1Token, llrs: &[f32], beta: &[u8]) -> f64 {
    rate0_cost_f32_finite_v1_body(llrs, beta, 0.0)
}

#[inline]
#[archmage::attune(v1, import_intrinsics)]
pub(super) fn rep_costs_f32_finite_v1_body_opt<const HAS_BETA0: bool>(
    llrs: &[f32],
    beta0: &[u8],
    mut c0: f64,
    mut c1: f64,
) -> (f64, f64) {
    let zero_i = _mm_setzero_si128();
    let abs_mask = _mm_set1_epi32(0x7fff_ffff);
    let (v_chunks, v_rest) = llrs.as_chunks::<4>();
    let (b_chunks, _) = beta0.as_chunks::<4>();
    for (chunk_idx, vc) in v_chunks.iter().enumerate() {
        let vi = _mm_castps_si128(_mm_loadu_ps(vc));
        let abs_v = _mm_castsi128_ps(_mm_and_si128(vi, abs_mask));
        let mut tmp = [0.0f32; 4];
        _mm_storeu_ps(&mut tmp, abs_v);
        #[allow(clippy::cast_sign_loss)]
        let disagree = if HAS_BETA0 {
            let bc = &b_chunks[chunk_idx];
            let b_u8 = _mm_cvtsi32_si128(i32::from_le_bytes(*bc));
            let b_i32 = _mm_unpacklo_epi16(_mm_unpacklo_epi8(b_u8, zero_i), zero_i);
            let want_sign = _mm_slli_epi32::<31>(b_i32);
            (_mm_movemask_ps(_mm_castsi128_ps(_mm_xor_si128(vi, want_sign))) as u32) & 0xf
        } else {
            (_mm_movemask_ps(_mm_castsi128_ps(vi)) as u32) & 0xf
        };
        (c0, c1) = fold_rep_mask(c0, c1, &tmp, disagree, 0xf);
    }
    if HAS_BETA0 {
        scalar::rep_costs_f32_finite_acc(v_rest, &beta0[v_chunks.len() * 4..], c0, c1)
    } else {
        scalar::rep_costs_f32_zero_beta0_acc(v_rest, c0, c1)
    }
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn rep_costs_f32_finite_v1(
    _token: X64V1Token,
    llrs: &[f32],
    beta0: &[u8],
) -> (f64, f64) {
    rep_costs_f32_finite_v1_body_opt::<true>(llrs, beta0, 0.0, 0.0)
}

#[inline]
#[archmage::attune(v1, import_intrinsics)]
pub(super) fn rate0_zero_f_cost_and_g_zero_i32_v1_body(
    a: &[i32],
    b: &[i32],
    g_dst: &mut [i32],
) -> u64 {
    let zero = _mm_setzero_si128();
    let mut acc = _mm_setzero_si128();
    let (a_chunks, a_rest) = a.as_chunks::<4>();
    let (b_chunks, b_rest) = b.as_chunks::<4>();
    let (g_chunks, g_rest) = g_dst.as_chunks_mut::<4>();
    for ((ac, bc), gc) in a_chunks.iter().zip(b_chunks).zip(g_chunks) {
        let av = _mm_loadu_si128(ac);
        let bv = _mm_loadu_si128(bc);
        _mm_storeu_si128(gc, _mm_add_epi32(bv, av));
        let sa = _mm_srai_epi32::<31>(av);
        let sb = _mm_srai_epi32::<31>(bv);
        let abs_a = _mm_sub_epi32(_mm_xor_si128(av, sa), sa);
        let abs_b = _mm_sub_epi32(_mm_xor_si128(bv, sb), sb);
        let gt = _mm_cmpgt_epi32(abs_a, abs_b);
        let m = select_sse2(gt, abs_b, abs_a);
        let term = _mm_and_si128(m, _mm_xor_si128(sa, sb));
        let lo = _mm_unpacklo_epi32(term, zero);
        let hi = _mm_unpackhi_epi32(term, zero);
        acc = _mm_add_epi64(acc, _mm_add_epi64(lo, hi));
    }
    hsum_u64x2(acc) + scalar::rate0_zero_f_cost_and_g_zero_i32(a_rest, b_rest, g_rest)
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn rate0_zero_f_cost_and_g_zero_i32_v1(
    _token: X64V1Token,
    a: &[i32],
    b: &[i32],
    g_dst: &mut [i32],
) -> u64 {
    rate0_zero_f_cost_and_g_zero_i32_v1_body(a, b, g_dst)
}

#[inline]
#[archmage::attune(v1, import_intrinsics)]
pub(super) fn rate0_zero_f_cost_and_g_zero_f32_v1_body(
    a: &[f32],
    b: &[f32],
    g_dst: &mut [f32],
    mut acc: f64,
) -> f64 {
    let abs_mask = _mm_set1_epi32(0x7fff_ffff);
    let zero = _mm_setzero_ps();
    let fmax = _mm_set1_ps(f32::MAX);
    let neg_fmax = _mm_set1_ps(-f32::MAX);
    let (a_chunks, a_rest) = a.as_chunks::<4>();
    let (b_chunks, b_rest) = b.as_chunks::<4>();
    let (g_chunks, g_rest) = g_dst.as_chunks_mut::<4>();
    for ((ac, bc), gc) in a_chunks.iter().zip(b_chunks).zip(g_chunks) {
        let av = _mm_loadu_ps(ac);
        let bv = _mm_loadu_ps(bc);
        #[allow(clippy::cast_sign_loss)]
        let diff = (_mm_movemask_ps(_mm_xor_ps(av, bv)) as u32) & 0xf;
        if diff != 0 {
            let abs_a = _mm_castsi128_ps(_mm_and_si128(_mm_castps_si128(av), abs_mask));
            let abs_b = _mm_castsi128_ps(_mm_and_si128(_mm_castps_si128(bv), abs_mask));
            let mut tmp = [0.0f32; 4];
            _mm_storeu_ps(&mut tmp, _mm_min_ps(abs_a, abs_b));
            acc = fold_mask(acc, &tmp, diff);
        }
        let norm = _mm_add_ps(_mm_add_ps(bv, av), zero);
        _mm_storeu_ps(gc, _mm_max_ps(_mm_min_ps(norm, fmax), neg_fmax));
    }
    scalar::rate0_zero_f_cost_and_g_zero_f32_acc(a_rest, b_rest, g_rest, acc)
}

#[inline]
#[archmage::attune(v1, import_intrinsics)]
pub(super) fn extract_top_f32_v1_tail(
    llrs: &[f32],
    hard_out: &mut [u8],
    base_offset: usize,
    r: usize,
    top: &mut [u64; MAX_TOP_R],
    max_key: &mut u32,
    parity_bits: &mut u32,
) {
    let zero_f = _mm_setzero_ps();
    let abs_mask = _mm_set1_epi32(0x7fff_ffff);
    #[allow(clippy::cast_possible_wrap)]
    let mut max_key_vec = _mm_set1_epi32((*max_key).min(i32::MAX as u32) as i32);
    let (v_chunks, v_rest) = llrs.as_chunks::<4>();
    let (h_chunks, h_rest) = hard_out.as_chunks_mut::<4>();
    for (chunk_idx, (vc, hc)) in v_chunks.iter().zip(h_chunks).enumerate() {
        let vf = _mm_loadu_ps(vc);
        #[allow(clippy::cast_sign_loss)]
        let sign_mask = (_mm_movemask_ps(_mm_cmplt_ps(vf, zero_f)) as usize) & 0xf;
        *hc = MASK4_TO_BYTES[sign_mask];
        #[allow(clippy::cast_possible_truncation)]
        {
            *parity_bits ^= sign_mask as u32;
        }
        let mag = _mm_and_si128(_mm_castps_si128(vf), abs_mask);
        #[allow(clippy::cast_sign_loss)]
        let mut hit_mask =
            (_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpgt_epi32(max_key_vec, mag))) as u32) & 0xf;
        if hit_mask != 0 {
            let mut mags = [0i32; 4];
            _mm_storeu_si128(&mut mags, mag);
            let base = base_offset + chunk_idx * 4;
            while hit_mask != 0 {
                let lane = hit_mask.trailing_zeros() as usize;
                hit_mask &= hit_mask - 1;
                #[allow(clippy::cast_sign_loss)]
                let key = mags[lane] as u32;
                if key < *max_key {
                    scalar::insert_top_u64(
                        &mut top[..r],
                        (u64::from(key) << 32) | ((base + lane) as u64),
                    );
                    *max_key = (top[r - 1] >> 32) as u32;
                }
            }
            #[allow(clippy::cast_possible_wrap)]
            let max_i32 = (*max_key).min(i32::MAX as u32) as i32;
            max_key_vec = _mm_set1_epi32(max_i32);
        }
    }
    scalar::extract_top_f32_scalar_tail(
        v_rest,
        h_rest,
        base_offset + v_chunks.len() * 4,
        r,
        top,
        max_key,
        parity_bits,
    );
}

#[inline]
#[archmage::attune(v1, import_intrinsics)]
pub(super) fn extract_top_i32_v1_tail(
    llrs: &[i32],
    hard_out: &mut [u8],
    base_offset: usize,
    r: usize,
    top: &mut [u64; MAX_TOP_R],
    max_key: &mut u32,
    parity_bits: &mut u32,
) {
    #[allow(clippy::cast_possible_wrap)]
    let mut max_key_vec = _mm_set1_epi32((*max_key).min(i32::MAX as u32) as i32);
    let (v_chunks, v_rest) = llrs.as_chunks::<4>();
    let (h_chunks, h_rest) = hard_out.as_chunks_mut::<4>();
    for (chunk_idx, (vc, hc)) in v_chunks.iter().zip(h_chunks).enumerate() {
        let v = _mm_loadu_si128(vc);
        #[allow(clippy::cast_sign_loss)]
        let sign_mask = (_mm_movemask_ps(_mm_castsi128_ps(v)) as usize) & 0xf;
        *hc = MASK4_TO_BYTES[sign_mask];
        #[allow(clippy::cast_possible_truncation)]
        {
            *parity_bits ^= sign_mask as u32;
        }
        let sa = _mm_srai_epi32::<31>(v);
        let mag = _mm_sub_epi32(_mm_xor_si128(v, sa), sa);
        #[allow(clippy::cast_sign_loss)]
        let mut hit_mask =
            (_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpgt_epi32(max_key_vec, mag))) as u32) & 0xf;
        if hit_mask != 0 {
            let mut mags = [0i32; 4];
            _mm_storeu_si128(&mut mags, mag);
            let base = base_offset + chunk_idx * 4;
            while hit_mask != 0 {
                let lane = hit_mask.trailing_zeros() as usize;
                hit_mask &= hit_mask - 1;
                #[allow(clippy::cast_sign_loss)]
                let key = mags[lane] as u32;
                if key < *max_key {
                    scalar::insert_top_u64(
                        &mut top[..r],
                        (u64::from(key) << 32) | ((base + lane) as u64),
                    );
                    *max_key = (top[r - 1] >> 32) as u32;
                }
            }
            #[allow(clippy::cast_possible_wrap)]
            let max_i32 = (*max_key).min(i32::MAX as u32) as i32;
            max_key_vec = _mm_set1_epi32(max_i32);
        }
    }
    scalar::extract_top_i32_scalar_tail(
        v_rest,
        h_rest,
        base_offset + v_chunks.len() * 4,
        r,
        top,
        max_key,
        parity_bits,
    );
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn rate0_zero_f_cost_and_g_zero_f32_v1(
    _token: X64V1Token,
    a: &[f32],
    b: &[f32],
    g_dst: &mut [f32],
) -> f64 {
    rate0_zero_f_cost_and_g_zero_f32_v1_body(a, b, g_dst, 0.0)
}

#[inline]
#[archmage::attune(v1, import_intrinsics)]
pub(super) fn hard_parity_min_i32_v1_body(llrs: &[i32], hard_out: &mut [u8]) -> HardParityMin {
    let mut state = ParityMinState {
        parity_bits: 0,
        min1: i32::MAX,
        min2: i32::MAX,
        index: 0,
    };
    let mut min2_vec = _mm_set1_epi32(state.min2);
    let (v_chunks, v_rest) = llrs.as_chunks::<4>();
    let (h_chunks, h_rest) = hard_out.as_chunks_mut::<4>();
    for (chunk_idx, (vc, hc)) in v_chunks.iter().zip(h_chunks).enumerate() {
        let v = _mm_loadu_si128(vc);
        #[allow(clippy::cast_sign_loss)]
        let sign_mask = (_mm_movemask_ps(_mm_castsi128_ps(v)) as usize) & 0xF;
        *hc = MASK4_TO_BYTES[sign_mask];
        #[allow(clippy::cast_possible_truncation)]
        {
            state.parity_bits ^= sign_mask as u32;
        }
        let sa = _mm_srai_epi32::<31>(v);
        let mag = _mm_sub_epi32(_mm_xor_si128(v, sa), sa);
        if _mm_movemask_epi8(_mm_cmpgt_epi32(min2_vec, mag)) != 0 {
            let mut mags = [0i32; 4];
            _mm_storeu_si128(&mut mags, mag);
            update_min2_chunk(&mags, chunk_idx * 4, &mut state);
            min2_vec = _mm_set1_epi32(state.min2);
        }
    }
    hard_parity_min_scalar_tail(v_rest, h_rest, v_chunks.len() * 4, &mut state);
    finish_parity_min(state)
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn hard_parity_min_i32_v1(
    _token: X64V1Token,
    llrs: &[i32],
    hard_out: &mut [u8],
) -> HardParityMin {
    hard_parity_min_i32_v1_body(llrs, hard_out)
}

// ============================================================================
// V2 (SSE4.2) helpers & kernels
// ============================================================================

#[inline]
#[archmage::attune(v2, import_intrinsics)]
pub(super) fn f_min_sum_i32_v2_body(a: &[i32], b: &[i32], dst: &mut [i32]) {
    let (a_chunks, a_rest) = a.as_chunks::<4>();
    let (b_chunks, b_rest) = b.as_chunks::<4>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<4>();
    for ((ac, bc), dc) in a_chunks.iter().zip(b_chunks).zip(d_chunks) {
        let av = _mm_loadu_si128(ac);
        let bv = _mm_loadu_si128(bc);
        let m = _mm_min_epi32(_mm_abs_epi32(av), _mm_abs_epi32(bv));
        let s = _mm_srai_epi32::<31>(_mm_xor_si128(av, bv));
        _mm_storeu_si128(dc, _mm_sub_epi32(_mm_xor_si128(m, s), s));
    }
    scalar::f_min_sum_i32(a_rest, b_rest, d_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn f_min_sum_i32_v2(_token: X64V2Token, a: &[i32], b: &[i32], dst: &mut [i32]) {
    f_min_sum_i32_v2_body(a, b, dst);
}

#[inline]
#[archmage::attune(v2, import_intrinsics)]
pub(super) fn g_i32_finite_v2_body(a: &[i32], b: &[i32], bits: &[u8], dst: &mut [i32]) {
    let zero = _mm_setzero_si128();
    let one = _mm_set1_epi32(1);
    let (a_chunks, a_rest) = a.as_chunks::<4>();
    let (b_chunks, b_rest) = b.as_chunks::<4>();
    let (bit_chunks, bit_rest) = bits.as_chunks::<4>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<4>();
    for (((ac, bc), bitc), dc) in a_chunks.iter().zip(b_chunks).zip(bit_chunks).zip(d_chunks) {
        let b_u8 = _mm_cvtsi32_si128(i32::from_le_bytes(*bitc));
        let b_i32 = _mm_and_si128(_mm_cvtepu8_epi32(b_u8), one);
        let mask = _mm_sub_epi32(zero, b_i32);
        let av = _mm_loadu_si128(ac);
        let bv = _mm_loadu_si128(bc);
        let a_signed = _mm_sub_epi32(_mm_xor_si128(av, mask), mask);
        _mm_storeu_si128(dc, _mm_add_epi32(bv, a_signed));
    }
    scalar::g_i32_finite(a_rest, b_rest, bit_rest, d_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn g_i32_finite_v2(
    _token: X64V2Token,
    a: &[i32],
    b: &[i32],
    bits: &[u8],
    dst: &mut [i32],
) {
    g_i32_finite_v2_body(a, b, bits, dst);
}

#[inline]
#[archmage::attune(v2, import_intrinsics)]
pub(super) fn g_f32_finite_v2_body(a: &[f32], b: &[f32], bits: &[u8], dst: &mut [f32]) {
    let zero = _mm_setzero_ps();
    let fmax = _mm_set1_ps(f32::MAX);
    let neg_fmax = _mm_set1_ps(-f32::MAX);
    let (a_chunks, a_rest) = a.as_chunks::<4>();
    let (b_chunks, b_rest) = b.as_chunks::<4>();
    let (bit_chunks, bit_rest) = bits.as_chunks::<4>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<4>();
    for (((ac, bc), bitc), dc) in a_chunks.iter().zip(b_chunks).zip(bit_chunks).zip(d_chunks) {
        let b_u8 = _mm_cvtsi32_si128(i32::from_le_bytes(*bitc));
        let b_i32 = _mm_cvtepu8_epi32(b_u8);
        let sign = _mm_castsi128_ps(_mm_slli_epi32::<31>(b_i32));
        let av = _mm_loadu_ps(ac);
        let bv = _mm_loadu_ps(bc);
        let a_signed = _mm_xor_ps(av, sign);
        let norm = _mm_add_ps(_mm_add_ps(bv, a_signed), zero);
        _mm_storeu_ps(dc, _mm_max_ps(_mm_min_ps(norm, fmax), neg_fmax));
    }
    scalar::g_f32_finite(a_rest, b_rest, bit_rest, d_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn g_f32_finite_v2(
    _token: X64V2Token,
    a: &[f32],
    b: &[f32],
    bits: &[u8],
    dst: &mut [f32],
) {
    g_f32_finite_v2_body(a, b, bits, dst);
}

#[inline]
#[archmage::attune(v2, import_intrinsics)]
pub(super) fn rate0_cost_i32_finite_v2_body(llrs: &[i32], beta: &[u8]) -> u64 {
    let zero = _mm_setzero_si128();
    let one = _mm_set1_epi32(1);
    let mut acc = _mm_setzero_si128();
    let (v_chunks, v_rest) = llrs.as_chunks::<4>();
    let (b_chunks, b_rest) = beta.as_chunks::<4>();
    for (vc, bc) in v_chunks.iter().zip(b_chunks) {
        let v = _mm_loadu_si128(vc);
        let sa = _mm_srai_epi32::<31>(v);
        let abs_v = _mm_abs_epi32(v);
        let b_u8 = _mm_cvtsi32_si128(i32::from_le_bytes(*bc));
        let b_i32 = _mm_and_si128(_mm_cvtepu8_epi32(b_u8), one);
        let want = _mm_sub_epi32(zero, b_i32);
        let term = _mm_and_si128(abs_v, _mm_xor_si128(sa, want));
        acc = _mm_add_epi64(
            acc,
            _mm_add_epi64(
                _mm_unpacklo_epi32(term, zero),
                _mm_unpackhi_epi32(term, zero),
            ),
        );
    }
    hsum_u64x2(acc) + scalar::rate0_cost_i32_finite(v_rest, b_rest)
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn rate0_cost_i32_finite_v2(_token: X64V2Token, llrs: &[i32], beta: &[u8]) -> u64 {
    rate0_cost_i32_finite_v2_body(llrs, beta)
}

#[inline]
#[archmage::attune(v2, import_intrinsics)]
pub(super) fn rep_costs_i32_finite_v2_body_opt<const HAS_BETA0: bool>(
    llrs: &[i32],
    beta0: &[u8],
) -> (u64, u64) {
    let zero = _mm_setzero_si128();
    let one = _mm_set1_epi32(1);
    let mut acc0 = _mm_setzero_si128();
    let mut acc1 = _mm_setzero_si128();
    let (v_chunks, v_rest) = llrs.as_chunks::<4>();
    let (b_chunks, _) = beta0.as_chunks::<4>();
    for (chunk_idx, vc) in v_chunks.iter().enumerate() {
        let v = _mm_loadu_si128(vc);
        let sa = _mm_srai_epi32::<31>(v);
        let abs_v = _mm_abs_epi32(v);
        let disagree = if HAS_BETA0 {
            let bc = &b_chunks[chunk_idx];
            let b_u8 = _mm_cvtsi32_si128(i32::from_le_bytes(*bc));
            let b_i32 = _mm_and_si128(_mm_cvtepu8_epi32(b_u8), one);
            let want = _mm_sub_epi32(zero, b_i32);
            _mm_xor_si128(sa, want)
        } else {
            sa
        };
        let term0 = _mm_and_si128(abs_v, disagree);
        let term1 = _mm_sub_epi32(abs_v, term0);
        acc0 = _mm_add_epi64(
            acc0,
            _mm_add_epi64(
                _mm_unpacklo_epi32(term0, zero),
                _mm_unpackhi_epi32(term0, zero),
            ),
        );
        acc1 = _mm_add_epi64(
            acc1,
            _mm_add_epi64(
                _mm_unpacklo_epi32(term1, zero),
                _mm_unpackhi_epi32(term1, zero),
            ),
        );
    }
    let (t0, t1) = if HAS_BETA0 {
        scalar::rep_costs_i32_finite(v_rest, &beta0[v_chunks.len() * 4..])
    } else {
        scalar::rep_costs_i32_zero_beta0(v_rest)
    };
    (hsum_u64x2(acc0) + t0, hsum_u64x2(acc1) + t1)
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn rep_costs_i32_finite_v2(
    _token: X64V2Token,
    llrs: &[i32],
    beta0: &[u8],
) -> (u64, u64) {
    rep_costs_i32_finite_v2_body_opt::<true>(llrs, beta0)
}

#[inline]
#[archmage::attune(v2, import_intrinsics)]
pub(super) fn rate0_cost_f32_finite_v2_body(llrs: &[f32], beta: &[u8], mut acc: f64) -> f64 {
    let abs_mask = _mm_set1_epi32(0x7fff_ffff);
    let (v_chunks, v_rest) = llrs.as_chunks::<4>();
    let (b_chunks, b_rest) = beta.as_chunks::<4>();
    for (vc, bc) in v_chunks.iter().zip(b_chunks) {
        let vi = _mm_castps_si128(_mm_loadu_ps(vc));
        let b_u8 = _mm_cvtsi32_si128(i32::from_le_bytes(*bc));
        let want_sign = _mm_slli_epi32::<31>(_mm_cvtepu8_epi32(b_u8));
        #[allow(clippy::cast_sign_loss)]
        let disagree =
            (_mm_movemask_ps(_mm_castsi128_ps(_mm_xor_si128(vi, want_sign))) as u32) & 0xf;
        if disagree != 0 {
            let mut tmp = [0.0f32; 4];
            _mm_storeu_ps(&mut tmp, _mm_castsi128_ps(_mm_and_si128(vi, abs_mask)));
            acc = fold_mask(acc, &tmp, disagree);
        }
    }
    scalar::rate0_cost_f32_finite_acc(v_rest, b_rest, acc)
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn rate0_cost_f32_finite_v2(_token: X64V2Token, llrs: &[f32], beta: &[u8]) -> f64 {
    rate0_cost_f32_finite_v2_body(llrs, beta, 0.0)
}

#[inline]
#[archmage::attune(v2, import_intrinsics)]
pub(super) fn rep_costs_f32_finite_v2_body_opt<const HAS_BETA0: bool>(
    llrs: &[f32],
    beta0: &[u8],
    mut c0: f64,
    mut c1: f64,
) -> (f64, f64) {
    let abs_mask = _mm_set1_epi32(0x7fff_ffff);
    let (v_chunks, v_rest) = llrs.as_chunks::<4>();
    let (b_chunks, _) = beta0.as_chunks::<4>();
    for (chunk_idx, vc) in v_chunks.iter().enumerate() {
        let vi = _mm_castps_si128(_mm_loadu_ps(vc));
        let abs_v = _mm_castsi128_ps(_mm_and_si128(vi, abs_mask));
        let mut tmp = [0.0f32; 4];
        _mm_storeu_ps(&mut tmp, abs_v);
        #[allow(clippy::cast_sign_loss)]
        let disagree = if HAS_BETA0 {
            let bc = &b_chunks[chunk_idx];
            let b_u8 = _mm_cvtsi32_si128(i32::from_le_bytes(*bc));
            let want_sign = _mm_slli_epi32::<31>(_mm_cvtepu8_epi32(b_u8));
            (_mm_movemask_ps(_mm_castsi128_ps(_mm_xor_si128(vi, want_sign))) as u32) & 0xf
        } else {
            (_mm_movemask_ps(_mm_castsi128_ps(vi)) as u32) & 0xf
        };
        (c0, c1) = fold_rep_mask(c0, c1, &tmp, disagree, 0xf);
    }
    if HAS_BETA0 {
        scalar::rep_costs_f32_finite_acc(v_rest, &beta0[v_chunks.len() * 4..], c0, c1)
    } else {
        scalar::rep_costs_f32_zero_beta0_acc(v_rest, c0, c1)
    }
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn rep_costs_f32_finite_v2(
    _token: X64V2Token,
    llrs: &[f32],
    beta0: &[u8],
) -> (f64, f64) {
    rep_costs_f32_finite_v2_body_opt::<true>(llrs, beta0, 0.0, 0.0)
}

#[inline]
#[archmage::attune(v2, import_intrinsics)]
pub(super) fn rate0_zero_f_cost_and_g_zero_i32_v2_body(
    a: &[i32],
    b: &[i32],
    g_dst: &mut [i32],
) -> u64 {
    let zero = _mm_setzero_si128();
    let mut acc = _mm_setzero_si128();
    let (a_chunks, a_rest) = a.as_chunks::<4>();
    let (b_chunks, b_rest) = b.as_chunks::<4>();
    let (g_chunks, g_rest) = g_dst.as_chunks_mut::<4>();
    for ((ac, bc), gc) in a_chunks.iter().zip(b_chunks).zip(g_chunks) {
        let av = _mm_loadu_si128(ac);
        let bv = _mm_loadu_si128(bc);
        _mm_storeu_si128(gc, _mm_add_epi32(bv, av));
        let m = _mm_min_epi32(_mm_abs_epi32(av), _mm_abs_epi32(bv));
        let diff = _mm_srai_epi32::<31>(_mm_xor_si128(av, bv));
        let term = _mm_and_si128(m, diff);
        acc = _mm_add_epi64(
            acc,
            _mm_add_epi64(
                _mm_unpacklo_epi32(term, zero),
                _mm_unpackhi_epi32(term, zero),
            ),
        );
    }
    hsum_u64x2(acc) + scalar::rate0_zero_f_cost_and_g_zero_i32(a_rest, b_rest, g_rest)
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn rate0_zero_f_cost_and_g_zero_i32_v2(
    _token: X64V2Token,
    a: &[i32],
    b: &[i32],
    g_dst: &mut [i32],
) -> u64 {
    rate0_zero_f_cost_and_g_zero_i32_v2_body(a, b, g_dst)
}

#[inline]
#[archmage::attune(v2, import_intrinsics)]
fn hard_parity_min_i32_v2_tail(
    llrs: &[i32],
    hard_out: &mut [u8],
    base_offset: usize,
    state: &mut ParityMinState,
) {
    let mut min2_vec = _mm_set1_epi32(state.min2);
    let (v_chunks, v_rest) = llrs.as_chunks::<4>();
    let (h_chunks, h_rest) = hard_out.as_chunks_mut::<4>();
    for (chunk_idx, (vc, hc)) in v_chunks.iter().zip(h_chunks).enumerate() {
        let v = _mm_loadu_si128(vc);
        #[allow(clippy::cast_sign_loss)]
        let sign_mask = (_mm_movemask_ps(_mm_castsi128_ps(v)) as usize) & 0xF;
        *hc = MASK4_TO_BYTES[sign_mask];
        #[allow(clippy::cast_possible_truncation)]
        {
            state.parity_bits ^= sign_mask as u32;
        }
        let mag = _mm_abs_epi32(v);
        if _mm_movemask_epi8(_mm_cmpgt_epi32(min2_vec, mag)) != 0 {
            let mut mags = [0i32; 4];
            _mm_storeu_si128(&mut mags, mag);
            update_min2_chunk(&mags, base_offset + chunk_idx * 4, state);
            min2_vec = _mm_set1_epi32(state.min2);
        }
    }
    hard_parity_min_scalar_tail(v_rest, h_rest, base_offset + v_chunks.len() * 4, state);
}

#[inline]
#[archmage::attune(v2, import_intrinsics)]
pub(super) fn hard_parity_min_i32_v2_body(llrs: &[i32], hard_out: &mut [u8]) -> HardParityMin {
    let mut state = ParityMinState {
        parity_bits: 0,
        min1: i32::MAX,
        min2: i32::MAX,
        index: 0,
    };
    hard_parity_min_i32_v2_tail(llrs, hard_out, 0, &mut state);
    finish_parity_min(state)
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn hard_parity_min_i32_v2(
    _token: X64V2Token,
    llrs: &[i32],
    hard_out: &mut [u8],
) -> HardParityMin {
    hard_parity_min_i32_v2_body(llrs, hard_out)
}

#[inline]
#[archmage::attune(v2, import_intrinsics)]
pub(super) fn extract_top_i32_v2_tail(
    llrs: &[i32],
    hard_out: &mut [u8],
    base_offset: usize,
    r: usize,
    top: &mut [u64; MAX_TOP_R],
    max_key: &mut u32,
    parity_bits: &mut u32,
) {
    #[allow(clippy::cast_possible_wrap)]
    let mut max_key_vec = _mm_set1_epi32((*max_key).min(i32::MAX as u32) as i32);
    let (v_chunks, v_rest) = llrs.as_chunks::<4>();
    let (h_chunks, h_rest) = hard_out.as_chunks_mut::<4>();
    for (chunk_idx, (vc, hc)) in v_chunks.iter().zip(h_chunks).enumerate() {
        let v = _mm_loadu_si128(vc);
        #[allow(clippy::cast_sign_loss)]
        let sign_mask = (_mm_movemask_ps(_mm_castsi128_ps(v)) as usize) & 0xf;
        *hc = MASK4_TO_BYTES[sign_mask];
        #[allow(clippy::cast_possible_truncation)]
        {
            *parity_bits ^= sign_mask as u32;
        }
        let mag = _mm_abs_epi32(v);
        #[allow(clippy::cast_sign_loss)]
        let mut hit_mask =
            (_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpgt_epi32(max_key_vec, mag))) as u32) & 0xf;
        if hit_mask != 0 {
            let mut mags = [0i32; 4];
            _mm_storeu_si128(&mut mags, mag);
            let base = base_offset + chunk_idx * 4;
            while hit_mask != 0 {
                let lane = hit_mask.trailing_zeros() as usize;
                hit_mask &= hit_mask - 1;
                #[allow(clippy::cast_sign_loss)]
                let key = mags[lane] as u32;
                if key < *max_key {
                    scalar::insert_top_u64(
                        &mut top[..r],
                        (u64::from(key) << 32) | ((base + lane) as u64),
                    );
                    *max_key = (top[r - 1] >> 32) as u32;
                }
            }
            #[allow(clippy::cast_possible_wrap)]
            let max_i32 = (*max_key).min(i32::MAX as u32) as i32;
            max_key_vec = _mm_set1_epi32(max_i32);
        }
    }
    scalar::extract_top_i32_scalar_tail(
        v_rest,
        h_rest,
        base_offset + v_chunks.len() * 4,
        r,
        top,
        max_key,
        parity_bits,
    );
}

// ============================================================================
// V3 (AVX2) helpers & kernels
// ============================================================================

#[inline]
#[archmage::attune(v3, import_intrinsics)]
fn hsum_u64x4(acc: __m256i) -> u64 {
    let sum128 = _mm_add_epi64(
        _mm256_castsi256_si128(acc),
        _mm256_extracti128_si256::<1>(acc),
    );
    hsum_u64x2(sum128)
}

#[inline]
#[archmage::attune(v3, import_intrinsics)]
pub(super) fn f_min_sum_i32_v3_body(a: &[i32], b: &[i32], dst: &mut [i32]) {
    if a.len() < 8 {
        f_min_sum_i32_v2_body(a, b, dst);
        return;
    }
    let (a_chunks, a_rest) = a.as_chunks::<8>();
    let (b_chunks, b_rest) = b.as_chunks::<8>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<8>();
    for ((ac, bc), dc) in a_chunks.iter().zip(b_chunks).zip(d_chunks) {
        let av = _mm256_loadu_si256(ac);
        let bv = _mm256_loadu_si256(bc);
        let m = _mm256_min_epi32(_mm256_abs_epi32(av), _mm256_abs_epi32(bv));
        let s = _mm256_srai_epi32::<31>(_mm256_xor_si256(av, bv));
        _mm256_storeu_si256(dc, _mm256_sub_epi32(_mm256_xor_si256(m, s), s));
    }
    f_min_sum_i32_v2_body(a_rest, b_rest, d_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn f_min_sum_i32_v3(_token: X64V3Token, a: &[i32], b: &[i32], dst: &mut [i32]) {
    f_min_sum_i32_v3_body(a, b, dst);
}

#[inline]
#[archmage::attune(v3, import_intrinsics)]
pub(super) fn f_min_sum_f32_v3_body(a: &[f32], b: &[f32], dst: &mut [f32]) {
    if a.len() < 8 {
        f_min_sum_f32_v1_body(a, b, dst);
        return;
    }
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
    let sign_mask = _mm256_castsi256_ps(_mm256_set1_epi32(i32::MIN));
    let zero = _mm256_setzero_ps();
    let (a_chunks, a_rest) = a.as_chunks::<8>();
    let (b_chunks, b_rest) = b.as_chunks::<8>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<8>();
    for ((ac, bc), dc) in a_chunks.iter().zip(b_chunks).zip(d_chunks) {
        let av = _mm256_loadu_ps(ac);
        let bv = _mm256_loadu_ps(bc);
        let abs_a = _mm256_and_ps(av, abs_mask);
        let abs_b = _mm256_and_ps(bv, abs_mask);
        let m = _mm256_min_ps(abs_a, abs_b);
        let sign = _mm256_and_ps(_mm256_xor_ps(av, bv), sign_mask);
        let nz = _mm256_cmp_ps::<_CMP_NEQ_OQ>(m, zero);
        _mm256_storeu_ps(dc, _mm256_or_ps(m, _mm256_and_ps(sign, nz)));
    }
    f_min_sum_f32_v1_body(a_rest, b_rest, d_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn f_min_sum_f32_v3(_token: X64V3Token, a: &[f32], b: &[f32], dst: &mut [f32]) {
    f_min_sum_f32_v3_body(a, b, dst);
}

#[inline]
#[archmage::attune(v3, import_intrinsics)]
pub(super) fn g_i32_finite_v3_body(a: &[i32], b: &[i32], bits: &[u8], dst: &mut [i32]) {
    if a.len() < 8 {
        g_i32_finite_v2_body(a, b, bits, dst);
        return;
    }
    let zero = _mm256_setzero_si256();
    let one = _mm256_set1_epi32(1);
    let (a_chunks, a_rest) = a.as_chunks::<8>();
    let (b_chunks, b_rest) = b.as_chunks::<8>();
    let (bit_chunks, bit_rest) = bits.as_chunks::<8>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<8>();
    for (((ac, bc), bitc), dc) in a_chunks.iter().zip(b_chunks).zip(bit_chunks).zip(d_chunks) {
        let b_u8 = _mm_cvtsi64_si128(i64::from_le_bytes(*bitc));
        let b_i32 = _mm256_and_si256(_mm256_cvtepu8_epi32(b_u8), one);
        let mask = _mm256_sub_epi32(zero, b_i32);
        let av = _mm256_loadu_si256(ac);
        let bv = _mm256_loadu_si256(bc);
        let a_signed = _mm256_sub_epi32(_mm256_xor_si256(av, mask), mask);
        _mm256_storeu_si256(dc, _mm256_add_epi32(bv, a_signed));
    }
    g_i32_finite_v2_body(a_rest, b_rest, bit_rest, d_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn g_i32_finite_v3(
    _token: X64V3Token,
    a: &[i32],
    b: &[i32],
    bits: &[u8],
    dst: &mut [i32],
) {
    g_i32_finite_v3_body(a, b, bits, dst);
}

#[inline]
#[archmage::attune(v3, import_intrinsics)]
pub(super) fn g_zero_i32_finite_v3_body(a: &[i32], b: &[i32], dst: &mut [i32]) {
    if a.len() < 8 {
        g_zero_i32_finite_v1_body(a, b, dst);
        return;
    }
    let (a_chunks, a_rest) = a.as_chunks::<8>();
    let (b_chunks, b_rest) = b.as_chunks::<8>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<8>();
    for ((ac, bc), dc) in a_chunks.iter().zip(b_chunks).zip(d_chunks) {
        let av = _mm256_loadu_si256(ac);
        let bv = _mm256_loadu_si256(bc);
        _mm256_storeu_si256(dc, _mm256_add_epi32(bv, av));
    }
    g_zero_i32_finite_v1_body(a_rest, b_rest, d_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn g_zero_i32_finite_v3(_token: X64V3Token, a: &[i32], b: &[i32], dst: &mut [i32]) {
    g_zero_i32_finite_v3_body(a, b, dst);
}

#[inline]
#[archmage::attune(v3, import_intrinsics)]
pub(super) fn g_f32_finite_v3_body(a: &[f32], b: &[f32], bits: &[u8], dst: &mut [f32]) {
    if a.len() < 8 {
        g_f32_finite_v2_body(a, b, bits, dst);
        return;
    }
    let zero = _mm256_setzero_ps();
    let fmax = _mm256_set1_ps(f32::MAX);
    let neg_fmax = _mm256_set1_ps(-f32::MAX);
    let (a_chunks, a_rest) = a.as_chunks::<8>();
    let (b_chunks, b_rest) = b.as_chunks::<8>();
    let (bit_chunks, bit_rest) = bits.as_chunks::<8>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<8>();
    for (((ac, bc), bitc), dc) in a_chunks.iter().zip(b_chunks).zip(bit_chunks).zip(d_chunks) {
        let b_u8 = _mm_cvtsi64_si128(i64::from_le_bytes(*bitc));
        let b_i32 = _mm256_cvtepu8_epi32(b_u8);
        let sign = _mm256_castsi256_ps(_mm256_slli_epi32::<31>(b_i32));
        let av = _mm256_loadu_ps(ac);
        let bv = _mm256_loadu_ps(bc);
        let a_signed = _mm256_xor_ps(av, sign);
        let norm = _mm256_add_ps(_mm256_add_ps(bv, a_signed), zero);
        _mm256_storeu_ps(dc, _mm256_max_ps(_mm256_min_ps(norm, fmax), neg_fmax));
    }
    g_f32_finite_v2_body(a_rest, b_rest, bit_rest, d_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn g_f32_finite_v3(
    _token: X64V3Token,
    a: &[f32],
    b: &[f32],
    bits: &[u8],
    dst: &mut [f32],
) {
    g_f32_finite_v3_body(a, b, bits, dst);
}

#[inline]
#[archmage::attune(v3, import_intrinsics)]
pub(super) fn g_zero_f32_finite_v3_body(a: &[f32], b: &[f32], dst: &mut [f32]) {
    if a.len() < 8 {
        g_zero_f32_finite_v1_body(a, b, dst);
        return;
    }
    let zero = _mm256_setzero_ps();
    let fmax = _mm256_set1_ps(f32::MAX);
    let neg_fmax = _mm256_set1_ps(-f32::MAX);
    let (a_chunks, a_rest) = a.as_chunks::<8>();
    let (b_chunks, b_rest) = b.as_chunks::<8>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<8>();
    for ((ac, bc), dc) in a_chunks.iter().zip(b_chunks).zip(d_chunks) {
        let av = _mm256_loadu_ps(ac);
        let bv = _mm256_loadu_ps(bc);
        let norm = _mm256_add_ps(_mm256_add_ps(bv, av), zero);
        _mm256_storeu_ps(dc, _mm256_max_ps(_mm256_min_ps(norm, fmax), neg_fmax));
    }
    g_zero_f32_finite_v1_body(a_rest, b_rest, d_rest);
}

#[inline]
#[archmage::attune(v3, import_intrinsics)]
pub(super) fn g_neg_f32_finite_v3_body(a: &[f32], b: &[f32], dst: &mut [f32]) {
    if a.len() < 8 {
        g_neg_f32_finite_v1_body(a, b, dst);
        return;
    }
    let zero = _mm256_setzero_ps();
    let fmax = _mm256_set1_ps(f32::MAX);
    let neg_fmax = _mm256_set1_ps(-f32::MAX);
    let (a_chunks, a_rest) = a.as_chunks::<8>();
    let (b_chunks, b_rest) = b.as_chunks::<8>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<8>();
    for ((ac, bc), dc) in a_chunks.iter().zip(b_chunks).zip(d_chunks) {
        let av = _mm256_loadu_ps(ac);
        let bv = _mm256_loadu_ps(bc);
        let norm = _mm256_add_ps(_mm256_sub_ps(bv, av), zero);
        _mm256_storeu_ps(dc, _mm256_max_ps(_mm256_min_ps(norm, fmax), neg_fmax));
    }
    g_neg_f32_finite_v1_body(a_rest, b_rest, d_rest);
}

#[inline]
#[archmage::attune(v3, import_intrinsics)]
pub(super) fn g_neg_i32_finite_v3_body(a: &[i32], b: &[i32], dst: &mut [i32]) {
    if a.len() < 8 {
        g_neg_i32_finite_v1_body(a, b, dst);
        return;
    }
    let (a_chunks, a_rest) = a.as_chunks::<8>();
    let (b_chunks, b_rest) = b.as_chunks::<8>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<8>();
    for ((ac, bc), dc) in a_chunks.iter().zip(b_chunks).zip(d_chunks) {
        let av = _mm256_loadu_si256(ac);
        let bv = _mm256_loadu_si256(bc);
        _mm256_storeu_si256(dc, _mm256_sub_epi32(bv, av));
    }
    g_neg_i32_finite_v1_body(a_rest, b_rest, d_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn g_zero_f32_finite_v3(_token: X64V3Token, a: &[f32], b: &[f32], dst: &mut [f32]) {
    g_zero_f32_finite_v3_body(a, b, dst);
}

#[inline]
#[archmage::attune(v3, import_intrinsics)]
pub(super) fn xor_assign_u8_v3_body(dst: &mut [u8], src: &[u8]) {
    if dst.len() < 32 {
        xor_assign_u8_v1_body(dst, src);
        return;
    }
    let (d_chunks, d_rest) = dst.as_chunks_mut::<32>();
    let (s_chunks, s_rest) = src.as_chunks::<32>();
    for (dc, sc) in d_chunks.iter_mut().zip(s_chunks) {
        let res = _mm256_xor_si256(_mm256_loadu_si256(&*dc), _mm256_loadu_si256(sc));
        _mm256_storeu_si256(dc, res);
    }
    xor_assign_u8_v1_body(d_rest, s_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn xor_assign_u8_v3(_token: X64V3Token, dst: &mut [u8], src: &[u8]) {
    xor_assign_u8_v3_body(dst, src);
}

#[inline]
#[archmage::attune(v3, import_intrinsics)]
pub(super) fn rate0_cost_i32_finite_v3_body(llrs: &[i32], beta: &[u8]) -> u64 {
    if llrs.len() < 8 {
        return rate0_cost_i32_finite_v2_body(llrs, beta);
    }
    let zero = _mm256_setzero_si256();
    let one = _mm256_set1_epi32(1);
    let mut acc = _mm256_setzero_si256();
    let (v_chunks, v_rest) = llrs.as_chunks::<8>();
    let (b_chunks, b_rest) = beta.as_chunks::<8>();
    for (vc, bc) in v_chunks.iter().zip(b_chunks) {
        let v = _mm256_loadu_si256(vc);
        let sa = _mm256_srai_epi32::<31>(v);
        let abs_v = _mm256_abs_epi32(v);
        let b_i32 = _mm256_and_si256(
            _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(i64::from_le_bytes(*bc))),
            one,
        );
        let want = _mm256_sub_epi32(zero, b_i32);
        let term = _mm256_and_si256(abs_v, _mm256_xor_si256(sa, want));
        let lo = _mm256_cvtepu32_epi64(_mm256_castsi256_si128(term));
        let hi = _mm256_cvtepu32_epi64(_mm256_extracti128_si256::<1>(term));
        acc = _mm256_add_epi64(acc, _mm256_add_epi64(lo, hi));
    }
    hsum_u64x4(acc) + rate0_cost_i32_finite_v2_body(v_rest, b_rest)
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn rate0_cost_i32_finite_v3(_token: X64V3Token, llrs: &[i32], beta: &[u8]) -> u64 {
    rate0_cost_i32_finite_v3_body(llrs, beta)
}

#[inline]
#[archmage::attune(v3, import_intrinsics)]
pub(super) fn rep_costs_i32_finite_v3_body_opt<const HAS_BETA0: bool>(
    llrs: &[i32],
    beta0: &[u8],
) -> (u64, u64) {
    if llrs.len() < 8 {
        return rep_costs_i32_finite_v2_body_opt::<HAS_BETA0>(llrs, beta0);
    }
    let zero = _mm256_setzero_si256();
    let one = _mm256_set1_epi32(1);
    let mut acc0 = _mm256_setzero_si256();
    let mut acc1 = _mm256_setzero_si256();
    let (v_chunks, v_rest) = llrs.as_chunks::<8>();
    let (b_chunks, _) = beta0.as_chunks::<8>();
    for (chunk_idx, vc) in v_chunks.iter().enumerate() {
        let v = _mm256_loadu_si256(vc);
        let sa = _mm256_srai_epi32::<31>(v);
        let abs_v = _mm256_abs_epi32(v);
        let disagree = if HAS_BETA0 {
            let bc = &b_chunks[chunk_idx];
            let b_i32 = _mm256_and_si256(
                _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(i64::from_le_bytes(*bc))),
                one,
            );
            let want = _mm256_sub_epi32(zero, b_i32);
            _mm256_xor_si256(sa, want)
        } else {
            sa
        };
        let term0 = _mm256_and_si256(abs_v, disagree);
        let term1 = _mm256_sub_epi32(abs_v, term0);
        acc0 = _mm256_add_epi64(
            acc0,
            _mm256_add_epi64(
                _mm256_cvtepu32_epi64(_mm256_castsi256_si128(term0)),
                _mm256_cvtepu32_epi64(_mm256_extracti128_si256::<1>(term0)),
            ),
        );
        acc1 = _mm256_add_epi64(
            acc1,
            _mm256_add_epi64(
                _mm256_cvtepu32_epi64(_mm256_castsi256_si128(term1)),
                _mm256_cvtepu32_epi64(_mm256_extracti128_si256::<1>(term1)),
            ),
        );
    }
    let b_rest: &[u8] = if HAS_BETA0 {
        &beta0[v_chunks.len() * 8..]
    } else {
        &[]
    };
    let (t0, t1) = rep_costs_i32_finite_v2_body_opt::<HAS_BETA0>(v_rest, b_rest);
    (hsum_u64x4(acc0) + t0, hsum_u64x4(acc1) + t1)
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn rep_costs_i32_finite_v3(
    _token: X64V3Token,
    llrs: &[i32],
    beta0: &[u8],
) -> (u64, u64) {
    rep_costs_i32_finite_v3_body_opt::<true>(llrs, beta0)
}

#[inline]
#[archmage::attune(v3, import_intrinsics)]
pub(super) fn rate0_cost_f32_finite_v3_body(llrs: &[f32], beta: &[u8], mut acc: f64) -> f64 {
    if llrs.len() < 8 {
        return rate0_cost_f32_finite_v2_body(llrs, beta, acc);
    }
    let abs_mask = _mm256_set1_epi32(0x7fff_ffff);
    let (v_chunks, v_rest) = llrs.as_chunks::<8>();
    let (b_chunks, b_rest) = beta.as_chunks::<8>();
    for (vc, bc) in v_chunks.iter().zip(b_chunks) {
        let vi = _mm256_castps_si256(_mm256_loadu_ps(vc));
        let want_sign = _mm256_slli_epi32::<31>(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(
            i64::from_le_bytes(*bc),
        )));
        #[allow(clippy::cast_sign_loss)]
        let disagree = (_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_xor_si256(vi, want_sign)))
            as u32)
            & 0xff;
        if disagree != 0 {
            let mut tmp = [0.0f32; 8];
            _mm256_storeu_ps(
                &mut tmp,
                _mm256_castsi256_ps(_mm256_and_si256(vi, abs_mask)),
            );
            acc = fold_mask(acc, &tmp, disagree);
        }
    }
    rate0_cost_f32_finite_v2_body(v_rest, b_rest, acc)
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn rate0_cost_f32_finite_v3(_token: X64V3Token, llrs: &[f32], beta: &[u8]) -> f64 {
    rate0_cost_f32_finite_v3_body(llrs, beta, 0.0)
}

#[inline]
#[archmage::attune(v3, import_intrinsics)]
pub(super) fn rep_costs_f32_finite_v3_body_opt<const HAS_BETA0: bool>(
    llrs: &[f32],
    beta0: &[u8],
    mut c0: f64,
    mut c1: f64,
) -> (f64, f64) {
    if llrs.len() < 8 {
        return rep_costs_f32_finite_v2_body_opt::<HAS_BETA0>(llrs, beta0, c0, c1);
    }
    let abs_mask = _mm256_set1_epi32(0x7fff_ffff);
    let (v_chunks, v_rest) = llrs.as_chunks::<8>();
    let (b_chunks, _) = beta0.as_chunks::<8>();
    for (chunk_idx, vc) in v_chunks.iter().enumerate() {
        let vi = _mm256_castps_si256(_mm256_loadu_ps(vc));
        let abs_v = _mm256_castsi256_ps(_mm256_and_si256(vi, abs_mask));
        let mut tmp = [0.0f32; 8];
        _mm256_storeu_ps(&mut tmp, abs_v);
        #[allow(clippy::cast_sign_loss)]
        let disagree = if HAS_BETA0 {
            let bc = &b_chunks[chunk_idx];
            let want_sign = _mm256_slli_epi32::<31>(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(
                i64::from_le_bytes(*bc),
            )));
            (_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_xor_si256(vi, want_sign))) as u32) & 0xff
        } else {
            (_mm256_movemask_ps(_mm256_castsi256_ps(vi)) as u32) & 0xff
        };
        (c0, c1) = fold_rep_mask(c0, c1, &tmp, disagree, 0xff);
    }
    let b_rest: &[u8] = if HAS_BETA0 {
        &beta0[v_chunks.len() * 8..]
    } else {
        &[]
    };
    rep_costs_f32_finite_v2_body_opt::<HAS_BETA0>(v_rest, b_rest, c0, c1)
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn rep_costs_f32_finite_v3(
    _token: X64V3Token,
    llrs: &[f32],
    beta0: &[u8],
) -> (f64, f64) {
    rep_costs_f32_finite_v3_body_opt::<true>(llrs, beta0, 0.0, 0.0)
}

#[inline]
#[archmage::attune(v3, import_intrinsics)]
pub(super) fn rate0_zero_f_cost_and_g_zero_i32_v3_body(
    a: &[i32],
    b: &[i32],
    g_dst: &mut [i32],
) -> u64 {
    if a.len() < 8 {
        return rate0_zero_f_cost_and_g_zero_i32_v2_body(a, b, g_dst);
    }
    let mut acc = _mm256_setzero_si256();
    let (a_chunks, a_rest) = a.as_chunks::<8>();
    let (b_chunks, b_rest) = b.as_chunks::<8>();
    let (g_chunks, g_rest) = g_dst.as_chunks_mut::<8>();
    for ((ac, bc), gc) in a_chunks.iter().zip(b_chunks).zip(g_chunks) {
        let av = _mm256_loadu_si256(ac);
        let bv = _mm256_loadu_si256(bc);
        _mm256_storeu_si256(gc, _mm256_add_epi32(bv, av));
        let m = _mm256_min_epi32(_mm256_abs_epi32(av), _mm256_abs_epi32(bv));
        let diff = _mm256_srai_epi32::<31>(_mm256_xor_si256(av, bv));
        let term = _mm256_and_si256(m, diff);
        let lo = _mm256_cvtepu32_epi64(_mm256_castsi256_si128(term));
        let hi = _mm256_cvtepu32_epi64(_mm256_extracti128_si256::<1>(term));
        acc = _mm256_add_epi64(acc, _mm256_add_epi64(lo, hi));
    }
    hsum_u64x4(acc) + rate0_zero_f_cost_and_g_zero_i32_v2_body(a_rest, b_rest, g_rest)
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn rate0_zero_f_cost_and_g_zero_i32_v3(
    _token: X64V3Token,
    a: &[i32],
    b: &[i32],
    g_dst: &mut [i32],
) -> u64 {
    rate0_zero_f_cost_and_g_zero_i32_v3_body(a, b, g_dst)
}

#[inline]
#[archmage::attune(v3, import_intrinsics)]
pub(super) fn rate0_zero_f_cost_and_g_zero_f32_v3_body(
    a: &[f32],
    b: &[f32],
    g_dst: &mut [f32],
    mut acc: f64,
) -> f64 {
    if a.len() < 8 {
        return rate0_zero_f_cost_and_g_zero_f32_v1_body(a, b, g_dst, acc);
    }
    let abs_mask = _mm256_set1_epi32(0x7fff_ffff);
    let zero = _mm256_setzero_ps();
    let fmax = _mm256_set1_ps(f32::MAX);
    let neg_fmax = _mm256_set1_ps(-f32::MAX);
    let (a_chunks, a_rest) = a.as_chunks::<8>();
    let (b_chunks, b_rest) = b.as_chunks::<8>();
    let (g_chunks, g_rest) = g_dst.as_chunks_mut::<8>();
    for ((ac, bc), gc) in a_chunks.iter().zip(b_chunks).zip(g_chunks) {
        let av = _mm256_loadu_ps(ac);
        let bv = _mm256_loadu_ps(bc);
        #[allow(clippy::cast_sign_loss)]
        let diff = (_mm256_movemask_ps(_mm256_xor_ps(av, bv)) as u32) & 0xff;
        if diff != 0 {
            let abs_a = _mm256_castsi256_ps(_mm256_and_si256(_mm256_castps_si256(av), abs_mask));
            let abs_b = _mm256_castsi256_ps(_mm256_and_si256(_mm256_castps_si256(bv), abs_mask));
            let mut tmp = [0.0f32; 8];
            _mm256_storeu_ps(&mut tmp, _mm256_min_ps(abs_a, abs_b));
            acc = fold_mask(acc, &tmp, diff);
        }
        let norm = _mm256_add_ps(_mm256_add_ps(bv, av), zero);
        _mm256_storeu_ps(gc, _mm256_max_ps(_mm256_min_ps(norm, fmax), neg_fmax));
    }
    rate0_zero_f_cost_and_g_zero_f32_v1_body(a_rest, b_rest, g_rest, acc)
}

#[inline]
#[archmage::attune(v3, import_intrinsics)]
pub(super) fn extract_top_f32_v3_tail(
    llrs: &[f32],
    hard_out: &mut [u8],
    base_offset: usize,
    r: usize,
    top: &mut [u64; MAX_TOP_R],
    max_key: &mut u32,
    parity_bits: &mut u32,
) {
    let zero_f = _mm256_setzero_ps();
    let abs_mask = _mm256_set1_epi32(0x7fff_ffff);
    #[allow(clippy::cast_possible_wrap)]
    let mut max_key_vec = _mm256_set1_epi32((*max_key).min(i32::MAX as u32) as i32);
    let (v_chunks, v_rest) = llrs.as_chunks::<8>();
    let (h_chunks, h_rest) = hard_out.as_chunks_mut::<8>();
    for (chunk_idx, (vc, hc)) in v_chunks.iter().zip(h_chunks).enumerate() {
        let vf = _mm256_loadu_ps(vc);
        #[allow(clippy::cast_sign_loss)]
        let sign_mask =
            (_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(vf, zero_f)) as usize) & 0xff;
        let lo = MASK4_TO_BYTES[sign_mask & 0xf];
        let hi = MASK4_TO_BYTES[sign_mask >> 4];
        *hc = [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]];
        #[allow(clippy::cast_possible_truncation)]
        {
            *parity_bits ^= sign_mask as u32;
        }
        let mag = _mm256_and_si256(_mm256_castps_si256(vf), abs_mask);
        #[allow(clippy::cast_sign_loss)]
        let mut hit_mask =
            (_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(max_key_vec, mag))) as u32)
                & 0xff;
        if hit_mask != 0 {
            let mut mags = [0i32; 8];
            _mm256_storeu_si256(&mut mags, mag);
            let base = base_offset + chunk_idx * 8;
            while hit_mask != 0 {
                let lane = hit_mask.trailing_zeros() as usize;
                hit_mask &= hit_mask - 1;
                #[allow(clippy::cast_sign_loss)]
                let key = mags[lane] as u32;
                if key < *max_key {
                    scalar::insert_top_u64(
                        &mut top[..r],
                        (u64::from(key) << 32) | ((base + lane) as u64),
                    );
                    *max_key = (top[r - 1] >> 32) as u32;
                }
            }
            #[allow(clippy::cast_possible_wrap)]
            let max_i32 = (*max_key).min(i32::MAX as u32) as i32;
            max_key_vec = _mm256_set1_epi32(max_i32);
        }
    }
    extract_top_f32_v1_tail(
        v_rest,
        h_rest,
        base_offset + v_chunks.len() * 8,
        r,
        top,
        max_key,
        parity_bits,
    );
}

#[inline]
#[archmage::attune(v3, import_intrinsics)]
pub(super) fn extract_top_i32_v3_tail(
    llrs: &[i32],
    hard_out: &mut [u8],
    base_offset: usize,
    r: usize,
    top: &mut [u64; MAX_TOP_R],
    max_key: &mut u32,
    parity_bits: &mut u32,
) {
    #[allow(clippy::cast_possible_wrap)]
    let mut max_key_vec = _mm256_set1_epi32((*max_key).min(i32::MAX as u32) as i32);
    let (v_chunks, v_rest) = llrs.as_chunks::<8>();
    let (h_chunks, h_rest) = hard_out.as_chunks_mut::<8>();
    for (chunk_idx, (vc, hc)) in v_chunks.iter().zip(h_chunks).enumerate() {
        let v = _mm256_loadu_si256(vc);
        #[allow(clippy::cast_sign_loss)]
        let sign_mask = (_mm256_movemask_ps(_mm256_castsi256_ps(v)) as usize) & 0xff;
        let lo = MASK4_TO_BYTES[sign_mask & 0xf];
        let hi = MASK4_TO_BYTES[sign_mask >> 4];
        *hc = [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]];
        #[allow(clippy::cast_possible_truncation)]
        {
            *parity_bits ^= sign_mask as u32;
        }
        let mag = _mm256_abs_epi32(v);
        #[allow(clippy::cast_sign_loss)]
        let mut hit_mask =
            (_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(max_key_vec, mag))) as u32)
                & 0xff;
        if hit_mask != 0 {
            let mut mags = [0i32; 8];
            _mm256_storeu_si256(&mut mags, mag);
            let base = base_offset + chunk_idx * 8;
            while hit_mask != 0 {
                let lane = hit_mask.trailing_zeros() as usize;
                hit_mask &= hit_mask - 1;
                #[allow(clippy::cast_sign_loss)]
                let key = mags[lane] as u32;
                if key < *max_key {
                    scalar::insert_top_u64(
                        &mut top[..r],
                        (u64::from(key) << 32) | ((base + lane) as u64),
                    );
                    *max_key = (top[r - 1] >> 32) as u32;
                }
            }
            #[allow(clippy::cast_possible_wrap)]
            let max_i32 = (*max_key).min(i32::MAX as u32) as i32;
            max_key_vec = _mm256_set1_epi32(max_i32);
        }
    }
    extract_top_i32_v2_tail(
        v_rest,
        h_rest,
        base_offset + v_chunks.len() * 8,
        r,
        top,
        max_key,
        parity_bits,
    );
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn rate0_zero_f_cost_and_g_zero_f32_v3(
    _token: X64V3Token,
    a: &[f32],
    b: &[f32],
    g_dst: &mut [f32],
) -> f64 {
    rate0_zero_f_cost_and_g_zero_f32_v3_body(a, b, g_dst, 0.0)
}

#[inline]
#[archmage::attune(v3, import_intrinsics)]
fn hard_parity_min_i32_v3_tail(
    llrs: &[i32],
    hard_out: &mut [u8],
    base_offset: usize,
    state: &mut ParityMinState,
) {
    let mut min2_vec = _mm256_set1_epi32(state.min2);
    let (v_chunks, v_rest) = llrs.as_chunks::<8>();
    let (h_chunks, h_rest) = hard_out.as_chunks_mut::<8>();
    for (chunk_idx, (vc, hc)) in v_chunks.iter().zip(h_chunks).enumerate() {
        let v = _mm256_loadu_si256(vc);
        #[allow(clippy::cast_sign_loss)]
        let sign_mask = (_mm256_movemask_ps(_mm256_castsi256_ps(v)) as usize) & 0xFF;
        let lo = MASK4_TO_BYTES[sign_mask & 0xF];
        let hi = MASK4_TO_BYTES[sign_mask >> 4];
        *hc = [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]];
        #[allow(clippy::cast_possible_truncation)]
        {
            state.parity_bits ^= sign_mask as u32;
        }
        let mag = _mm256_abs_epi32(v);
        if _mm256_movemask_epi8(_mm256_cmpgt_epi32(min2_vec, mag)) != 0 {
            let mut mags = [0i32; 8];
            _mm256_storeu_si256(&mut mags, mag);
            update_min2_chunk(&mags, base_offset + chunk_idx * 8, state);
            min2_vec = _mm256_set1_epi32(state.min2);
        }
    }
    hard_parity_min_i32_v2_tail(v_rest, h_rest, base_offset + v_chunks.len() * 8, state);
}

#[inline]
#[archmage::attune(v3, import_intrinsics)]
pub(super) fn hard_parity_min_i32_v3_body(llrs: &[i32], hard_out: &mut [u8]) -> HardParityMin {
    if llrs.len() < 8 {
        return hard_parity_min_i32_v2_body(llrs, hard_out);
    }
    let mut state = ParityMinState {
        parity_bits: 0,
        min1: i32::MAX,
        min2: i32::MAX,
        index: 0,
    };
    hard_parity_min_i32_v3_tail(llrs, hard_out, 0, &mut state);
    finish_parity_min(state)
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn hard_parity_min_i32_v3(
    _token: X64V3Token,
    llrs: &[i32],
    hard_out: &mut [u8],
) -> HardParityMin {
    hard_parity_min_i32_v3_body(llrs, hard_out)
}

// ============================================================================
// V4 (AVX-512F/BW/VL) helpers & kernels
// ============================================================================

#[cfg(feature = "simd512")]
#[inline]
#[archmage::attune(v4, import_intrinsics)]
fn hsum_u64x8(acc: __m512i) -> u64 {
    let sum256 = _mm256_add_epi64(
        _mm512_castsi512_si256(acc),
        _mm512_extracti64x4_epi64::<1>(acc),
    );
    hsum_u64x4(sum256)
}

#[cfg(feature = "simd512")]
#[inline]
#[archmage::attune(v4, import_intrinsics)]
pub(super) fn f_min_sum_i32_v4_body(a: &[i32], b: &[i32], dst: &mut [i32]) {
    if a.len() < 16 {
        f_min_sum_i32_v3_body(a, b, dst);
        return;
    }
    let (a_chunks, a_rest) = a.as_chunks::<16>();
    let (b_chunks, b_rest) = b.as_chunks::<16>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<16>();
    for ((ac, bc), dc) in a_chunks.iter().zip(b_chunks).zip(d_chunks) {
        let av = _mm512_loadu_epi32(ac);
        let bv = _mm512_loadu_epi32(bc);
        let m = _mm512_min_epi32(_mm512_abs_epi32(av), _mm512_abs_epi32(bv));
        let s = _mm512_srai_epi32::<31>(_mm512_xor_epi32(av, bv));
        _mm512_storeu_epi32(dc, _mm512_sub_epi32(_mm512_xor_epi32(m, s), s));
    }
    f_min_sum_i32_v3_body(a_rest, b_rest, d_rest);
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn f_min_sum_i32_v4(_token: X64V4Token, a: &[i32], b: &[i32], dst: &mut [i32]) {
    f_min_sum_i32_v4_body(a, b, dst);
}

#[cfg(feature = "simd512")]
#[inline]
#[archmage::attune(v4, import_intrinsics)]
pub(super) fn f_min_sum_f32_v4_body(a: &[f32], b: &[f32], dst: &mut [f32]) {
    if a.len() < 16 {
        f_min_sum_f32_v3_body(a, b, dst);
        return;
    }
    let abs_mask = _mm512_set1_epi32(0x7fff_ffff);
    let sign_mask = _mm512_set1_epi32(i32::MIN);
    let zero = _mm512_setzero_ps();
    let (a_chunks, a_rest) = a.as_chunks::<16>();
    let (b_chunks, b_rest) = b.as_chunks::<16>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<16>();
    for ((ac, bc), dc) in a_chunks.iter().zip(b_chunks).zip(d_chunks) {
        let ai = _mm512_castps_si512(_mm512_loadu_ps(ac));
        let bi = _mm512_castps_si512(_mm512_loadu_ps(bc));
        let abs_a = _mm512_castsi512_ps(_mm512_and_epi32(ai, abs_mask));
        let abs_b = _mm512_castsi512_ps(_mm512_and_epi32(bi, abs_mask));
        let m = _mm512_min_ps(abs_a, abs_b);
        let nz = _mm512_cmp_ps_mask::<_CMP_NEQ_OQ>(m, zero);
        let sign = _mm512_maskz_and_epi32(nz, _mm512_xor_epi32(ai, bi), sign_mask);
        let res = _mm512_castsi512_ps(_mm512_or_epi32(_mm512_castps_si512(m), sign));
        _mm512_storeu_ps(dc, res);
    }
    f_min_sum_f32_v3_body(a_rest, b_rest, d_rest);
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn f_min_sum_f32_v4(_token: X64V4Token, a: &[f32], b: &[f32], dst: &mut [f32]) {
    f_min_sum_f32_v4_body(a, b, dst);
}

#[cfg(feature = "simd512")]
#[inline]
#[archmage::attune(v4, import_intrinsics)]
pub(super) fn g_i32_finite_v4_body(a: &[i32], b: &[i32], bits: &[u8], dst: &mut [i32]) {
    if a.len() < 16 {
        g_i32_finite_v3_body(a, b, bits, dst);
        return;
    }
    let zero = _mm512_setzero_si512();
    let one = _mm512_set1_epi32(1);
    let (a_chunks, a_rest) = a.as_chunks::<16>();
    let (b_chunks, b_rest) = b.as_chunks::<16>();
    let (bit_chunks, bit_rest) = bits.as_chunks::<16>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<16>();
    for (((ac, bc), bitc), dc) in a_chunks.iter().zip(b_chunks).zip(bit_chunks).zip(d_chunks) {
        let b_u8 = _mm_loadu_si128(bitc);
        let b_i32 = _mm512_and_epi32(_mm512_cvtepu8_epi32(b_u8), one);
        let mask = _mm512_sub_epi32(zero, b_i32);
        let av = _mm512_loadu_epi32(ac);
        let bv = _mm512_loadu_epi32(bc);
        let a_signed = _mm512_sub_epi32(_mm512_xor_epi32(av, mask), mask);
        _mm512_storeu_epi32(dc, _mm512_add_epi32(bv, a_signed));
    }
    g_i32_finite_v3_body(a_rest, b_rest, bit_rest, d_rest);
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn g_i32_finite_v4(
    _token: X64V4Token,
    a: &[i32],
    b: &[i32],
    bits: &[u8],
    dst: &mut [i32],
) {
    g_i32_finite_v4_body(a, b, bits, dst);
}

#[cfg(feature = "simd512")]
#[inline]
#[archmage::attune(v4, import_intrinsics)]
pub(super) fn g_zero_i32_finite_v4_body(a: &[i32], b: &[i32], dst: &mut [i32]) {
    if a.len() < 16 {
        g_zero_i32_finite_v3_body(a, b, dst);
        return;
    }
    let (a_chunks, a_rest) = a.as_chunks::<16>();
    let (b_chunks, b_rest) = b.as_chunks::<16>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<16>();
    for ((ac, bc), dc) in a_chunks.iter().zip(b_chunks).zip(d_chunks) {
        let av = _mm512_loadu_epi32(ac);
        let bv = _mm512_loadu_epi32(bc);
        _mm512_storeu_epi32(dc, _mm512_add_epi32(bv, av));
    }
    g_zero_i32_finite_v3_body(a_rest, b_rest, d_rest);
}

#[cfg(feature = "simd512")]
#[inline]
#[archmage::attune(v4, import_intrinsics)]
pub(super) fn g_neg_i32_finite_v4_body(a: &[i32], b: &[i32], dst: &mut [i32]) {
    if a.len() < 16 {
        g_neg_i32_finite_v3_body(a, b, dst);
        return;
    }
    let (a_chunks, a_rest) = a.as_chunks::<16>();
    let (b_chunks, b_rest) = b.as_chunks::<16>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<16>();
    for ((ac, bc), dc) in a_chunks.iter().zip(b_chunks).zip(d_chunks) {
        let av = _mm512_loadu_epi32(ac);
        let bv = _mm512_loadu_epi32(bc);
        _mm512_storeu_epi32(dc, _mm512_sub_epi32(bv, av));
    }
    g_neg_i32_finite_v3_body(a_rest, b_rest, d_rest);
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn g_zero_i32_finite_v4(_token: X64V4Token, a: &[i32], b: &[i32], dst: &mut [i32]) {
    g_zero_i32_finite_v4_body(a, b, dst);
}

#[cfg(feature = "simd512")]
#[inline]
#[archmage::attune(v4, import_intrinsics)]
pub(super) fn g_f32_finite_v4_body(a: &[f32], b: &[f32], bits: &[u8], dst: &mut [f32]) {
    if a.len() < 16 {
        g_f32_finite_v3_body(a, b, bits, dst);
        return;
    }
    let zero = _mm512_setzero_ps();
    let fmax = _mm512_set1_ps(f32::MAX);
    let neg_fmax = _mm512_set1_ps(-f32::MAX);
    let (a_chunks, a_rest) = a.as_chunks::<16>();
    let (b_chunks, b_rest) = b.as_chunks::<16>();
    let (bit_chunks, bit_rest) = bits.as_chunks::<16>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<16>();
    for (((ac, bc), bitc), dc) in a_chunks.iter().zip(b_chunks).zip(bit_chunks).zip(d_chunks) {
        let b_u8 = _mm_loadu_si128(bitc);
        let b_i32 = _mm512_cvtepu8_epi32(b_u8);
        let sign = _mm512_slli_epi32::<31>(b_i32);
        let ai = _mm512_castps_si512(_mm512_loadu_ps(ac));
        let a_signed = _mm512_castsi512_ps(_mm512_xor_epi32(ai, sign));
        let bv = _mm512_loadu_ps(bc);
        let norm = _mm512_add_ps(_mm512_add_ps(bv, a_signed), zero);
        _mm512_storeu_ps(dc, _mm512_max_ps(_mm512_min_ps(norm, fmax), neg_fmax));
    }
    g_f32_finite_v3_body(a_rest, b_rest, bit_rest, d_rest);
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn g_f32_finite_v4(
    _token: X64V4Token,
    a: &[f32],
    b: &[f32],
    bits: &[u8],
    dst: &mut [f32],
) {
    g_f32_finite_v4_body(a, b, bits, dst);
}

#[cfg(feature = "simd512")]
#[inline]
#[archmage::attune(v4, import_intrinsics)]
pub(super) fn g_zero_f32_finite_v4_body(a: &[f32], b: &[f32], dst: &mut [f32]) {
    if a.len() < 16 {
        g_zero_f32_finite_v3_body(a, b, dst);
        return;
    }
    let zero = _mm512_setzero_ps();
    let fmax = _mm512_set1_ps(f32::MAX);
    let neg_fmax = _mm512_set1_ps(-f32::MAX);
    let (a_chunks, a_rest) = a.as_chunks::<16>();
    let (b_chunks, b_rest) = b.as_chunks::<16>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<16>();
    for ((ac, bc), dc) in a_chunks.iter().zip(b_chunks).zip(d_chunks) {
        let av = _mm512_loadu_ps(ac);
        let bv = _mm512_loadu_ps(bc);
        let norm = _mm512_add_ps(_mm512_add_ps(bv, av), zero);
        _mm512_storeu_ps(dc, _mm512_max_ps(_mm512_min_ps(norm, fmax), neg_fmax));
    }
    g_zero_f32_finite_v3_body(a_rest, b_rest, d_rest);
}

#[cfg(feature = "simd512")]
#[inline]
#[archmage::attune(v4, import_intrinsics)]
pub(super) fn g_neg_f32_finite_v4_body(a: &[f32], b: &[f32], dst: &mut [f32]) {
    if a.len() < 16 {
        g_neg_f32_finite_v3_body(a, b, dst);
        return;
    }
    let zero = _mm512_setzero_ps();
    let fmax = _mm512_set1_ps(f32::MAX);
    let neg_fmax = _mm512_set1_ps(-f32::MAX);
    let (a_chunks, a_rest) = a.as_chunks::<16>();
    let (b_chunks, b_rest) = b.as_chunks::<16>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<16>();
    for ((ac, bc), dc) in a_chunks.iter().zip(b_chunks).zip(d_chunks) {
        let av = _mm512_loadu_ps(ac);
        let bv = _mm512_loadu_ps(bc);
        let norm = _mm512_add_ps(_mm512_sub_ps(bv, av), zero);
        _mm512_storeu_ps(dc, _mm512_max_ps(_mm512_min_ps(norm, fmax), neg_fmax));
    }
    g_neg_f32_finite_v3_body(a_rest, b_rest, d_rest);
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn g_zero_f32_finite_v4(_token: X64V4Token, a: &[f32], b: &[f32], dst: &mut [f32]) {
    g_zero_f32_finite_v4_body(a, b, dst);
}

#[cfg(feature = "simd512")]
#[inline]
#[archmage::attune(v4, import_intrinsics)]
pub(super) fn xor_assign_u8_v4_body(dst: &mut [u8], src: &[u8]) {
    if dst.len() < 64 {
        xor_assign_u8_v3_body(dst, src);
        return;
    }
    let (d_chunks, d_rest) = dst.as_chunks_mut::<64>();
    let (s_chunks, s_rest) = src.as_chunks::<64>();
    for (dc, sc) in d_chunks.iter_mut().zip(s_chunks) {
        let res = _mm512_xor_si512(_mm512_loadu_epi8(&*dc), _mm512_loadu_epi8(sc));
        _mm512_storeu_epi8(dc, res);
    }
    xor_assign_u8_v3_body(d_rest, s_rest);
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn xor_assign_u8_v4(_token: X64V4Token, dst: &mut [u8], src: &[u8]) {
    xor_assign_u8_v4_body(dst, src);
}

#[cfg(feature = "simd512")]
#[inline]
#[archmage::attune(v4, import_intrinsics)]
pub(super) fn rate0_cost_i32_finite_v4_body(llrs: &[i32], beta: &[u8]) -> u64 {
    if llrs.len() < 16 {
        return rate0_cost_i32_finite_v3_body(llrs, beta);
    }
    let zero = _mm512_setzero_si512();
    let one = _mm512_set1_epi32(1);
    let mut acc = _mm512_setzero_si512();
    let (v_chunks, v_rest) = llrs.as_chunks::<16>();
    let (b_chunks, b_rest) = beta.as_chunks::<16>();
    for (vc, bc) in v_chunks.iter().zip(b_chunks) {
        let v = _mm512_loadu_epi32(vc);
        let sa = _mm512_srai_epi32::<31>(v);
        let abs_v = _mm512_abs_epi32(v);
        let b_i32 = _mm512_and_epi32(_mm512_cvtepu8_epi32(_mm_loadu_si128(bc)), one);
        let want = _mm512_sub_epi32(zero, b_i32);
        let term = _mm512_and_epi32(abs_v, _mm512_xor_epi32(sa, want));
        let lo = _mm512_cvtepu32_epi64(_mm512_castsi512_si256(term));
        let hi = _mm512_cvtepu32_epi64(_mm512_extracti64x4_epi64::<1>(term));
        acc = _mm512_add_epi64(acc, _mm512_add_epi64(lo, hi));
    }
    hsum_u64x8(acc) + rate0_cost_i32_finite_v3_body(v_rest, b_rest)
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn rate0_cost_i32_finite_v4(_token: X64V4Token, llrs: &[i32], beta: &[u8]) -> u64 {
    rate0_cost_i32_finite_v4_body(llrs, beta)
}

#[cfg(feature = "simd512")]
#[inline]
#[archmage::attune(v4, import_intrinsics)]
pub(super) fn rep_costs_i32_finite_v4_body_opt<const HAS_BETA0: bool>(
    llrs: &[i32],
    beta0: &[u8],
) -> (u64, u64) {
    if llrs.len() < 16 {
        return rep_costs_i32_finite_v3_body_opt::<HAS_BETA0>(llrs, beta0);
    }
    let zero = _mm512_setzero_si512();
    let one = _mm512_set1_epi32(1);
    let mut acc0 = _mm512_setzero_si512();
    let mut acc1 = _mm512_setzero_si512();
    let (v_chunks, v_rest) = llrs.as_chunks::<16>();
    let (b_chunks, _) = beta0.as_chunks::<16>();
    for (chunk_idx, vc) in v_chunks.iter().enumerate() {
        let v = _mm512_loadu_epi32(vc);
        let sa = _mm512_srai_epi32::<31>(v);
        let abs_v = _mm512_abs_epi32(v);
        let disagree = if HAS_BETA0 {
            let bc = &b_chunks[chunk_idx];
            let b_i32 = _mm512_and_epi32(_mm512_cvtepu8_epi32(_mm_loadu_si128(bc)), one);
            let want = _mm512_sub_epi32(zero, b_i32);
            _mm512_xor_epi32(sa, want)
        } else {
            sa
        };
        let term0 = _mm512_and_epi32(abs_v, disagree);
        let term1 = _mm512_sub_epi32(abs_v, term0);
        acc0 = _mm512_add_epi64(
            acc0,
            _mm512_add_epi64(
                _mm512_cvtepu32_epi64(_mm512_castsi512_si256(term0)),
                _mm512_cvtepu32_epi64(_mm512_extracti64x4_epi64::<1>(term0)),
            ),
        );
        acc1 = _mm512_add_epi64(
            acc1,
            _mm512_add_epi64(
                _mm512_cvtepu32_epi64(_mm512_castsi512_si256(term1)),
                _mm512_cvtepu32_epi64(_mm512_extracti64x4_epi64::<1>(term1)),
            ),
        );
    }
    let b_rest: &[u8] = if HAS_BETA0 {
        &beta0[v_chunks.len() * 16..]
    } else {
        &[]
    };
    let (t0, t1) = rep_costs_i32_finite_v3_body_opt::<HAS_BETA0>(v_rest, b_rest);
    (hsum_u64x8(acc0) + t0, hsum_u64x8(acc1) + t1)
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn rep_costs_i32_finite_v4(
    _token: X64V4Token,
    llrs: &[i32],
    beta0: &[u8],
) -> (u64, u64) {
    rep_costs_i32_finite_v4_body_opt::<true>(llrs, beta0)
}

#[cfg(feature = "simd512")]
#[inline]
#[archmage::attune(v4, import_intrinsics)]
pub(super) fn rate0_cost_f32_finite_v4_body(llrs: &[f32], beta: &[u8]) -> f64 {
    if llrs.len() < 16 {
        return rate0_cost_f32_finite_v3_body(llrs, beta, 0.0);
    }
    let zero_i = _mm512_setzero_si512();
    let abs_mask = _mm512_set1_epi32(0x7fff_ffff);
    let mut acc = 0.0f64;
    let (v_chunks, v_rest) = llrs.as_chunks::<16>();
    let (b_chunks, b_rest) = beta.as_chunks::<16>();
    for (vc, bc) in v_chunks.iter().zip(b_chunks) {
        let vi = _mm512_castps_si512(_mm512_loadu_ps(vc));
        let want_sign = _mm512_slli_epi32::<31>(_mm512_cvtepu8_epi32(_mm_loadu_si128(bc)));
        let disagree = _mm512_cmplt_epi32_mask(_mm512_xor_epi32(vi, want_sign), zero_i);
        if disagree != 0 {
            let mut tmp = [0.0f32; 16];
            _mm512_storeu_ps(
                &mut tmp,
                _mm512_castsi512_ps(_mm512_and_epi32(vi, abs_mask)),
            );
            acc = fold_mask(acc, &tmp, u32::from(disagree));
        }
    }
    rate0_cost_f32_finite_v3_body(v_rest, b_rest, acc)
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn rate0_cost_f32_finite_v4(_token: X64V4Token, llrs: &[f32], beta: &[u8]) -> f64 {
    rate0_cost_f32_finite_v4_body(llrs, beta)
}

#[cfg(feature = "simd512")]
#[inline]
#[archmage::attune(v4, import_intrinsics)]
pub(super) fn rep_costs_f32_finite_v4_body_opt<const HAS_BETA0: bool>(
    llrs: &[f32],
    beta0: &[u8],
    mut c0: f64,
    mut c1: f64,
) -> (f64, f64) {
    if llrs.len() < 16 {
        return rep_costs_f32_finite_v3_body_opt::<HAS_BETA0>(llrs, beta0, c0, c1);
    }
    let zero_i = _mm512_setzero_si512();
    let abs_mask = _mm512_set1_epi32(0x7fff_ffff);
    let (v_chunks, v_rest) = llrs.as_chunks::<16>();
    let (b_chunks, _) = beta0.as_chunks::<16>();
    for (chunk_idx, vc) in v_chunks.iter().enumerate() {
        let vi = _mm512_castps_si512(_mm512_loadu_ps(vc));
        let abs_v = _mm512_castsi512_ps(_mm512_and_epi32(vi, abs_mask));
        let mut tmp = [0.0f32; 16];
        _mm512_storeu_ps(&mut tmp, abs_v);
        let disagree = if HAS_BETA0 {
            let bc = &b_chunks[chunk_idx];
            let want_sign = _mm512_slli_epi32::<31>(_mm512_cvtepu8_epi32(_mm_loadu_si128(bc)));
            u32::from(_mm512_cmplt_epi32_mask(
                _mm512_xor_epi32(vi, want_sign),
                zero_i,
            ))
        } else {
            u32::from(_mm512_cmplt_epi32_mask(vi, zero_i))
        };
        (c0, c1) = fold_rep_mask(c0, c1, &tmp, disagree, 0xffff);
    }
    let b_rest: &[u8] = if HAS_BETA0 {
        &beta0[v_chunks.len() * 16..]
    } else {
        &[]
    };
    rep_costs_f32_finite_v3_body_opt::<HAS_BETA0>(v_rest, b_rest, c0, c1)
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn rep_costs_f32_finite_v4(
    _token: X64V4Token,
    llrs: &[f32],
    beta0: &[u8],
) -> (f64, f64) {
    rep_costs_f32_finite_v4_body_opt::<true>(llrs, beta0, 0.0, 0.0)
}

#[cfg(feature = "simd512")]
#[inline]
#[archmage::attune(v4, import_intrinsics)]
pub(super) fn rate0_zero_f_cost_and_g_zero_i32_v4_body(
    a: &[i32],
    b: &[i32],
    g_dst: &mut [i32],
) -> u64 {
    if a.len() < 16 {
        return rate0_zero_f_cost_and_g_zero_i32_v3_body(a, b, g_dst);
    }
    let mut acc = _mm512_setzero_si512();
    let (a_chunks, a_rest) = a.as_chunks::<16>();
    let (b_chunks, b_rest) = b.as_chunks::<16>();
    let (g_chunks, g_rest) = g_dst.as_chunks_mut::<16>();
    for ((ac, bc), gc) in a_chunks.iter().zip(b_chunks).zip(g_chunks) {
        let av = _mm512_loadu_epi32(ac);
        let bv = _mm512_loadu_epi32(bc);
        _mm512_storeu_epi32(gc, _mm512_add_epi32(bv, av));
        let m = _mm512_min_epi32(_mm512_abs_epi32(av), _mm512_abs_epi32(bv));
        let diff = _mm512_srai_epi32::<31>(_mm512_xor_epi32(av, bv));
        let term = _mm512_and_epi32(m, diff);
        let lo = _mm512_cvtepu32_epi64(_mm512_castsi512_si256(term));
        let hi = _mm512_cvtepu32_epi64(_mm512_extracti64x4_epi64::<1>(term));
        acc = _mm512_add_epi64(acc, _mm512_add_epi64(lo, hi));
    }
    hsum_u64x8(acc) + rate0_zero_f_cost_and_g_zero_i32_v3_body(a_rest, b_rest, g_rest)
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn rate0_zero_f_cost_and_g_zero_i32_v4(
    _token: X64V4Token,
    a: &[i32],
    b: &[i32],
    g_dst: &mut [i32],
) -> u64 {
    rate0_zero_f_cost_and_g_zero_i32_v4_body(a, b, g_dst)
}

#[cfg(feature = "simd512")]
#[inline]
#[archmage::attune(v4, import_intrinsics)]
pub(super) fn rate0_zero_f_cost_and_g_zero_f32_v4_body(
    a: &[f32],
    b: &[f32],
    g_dst: &mut [f32],
) -> f64 {
    if a.len() < 16 {
        return rate0_zero_f_cost_and_g_zero_f32_v3_body(a, b, g_dst, 0.0);
    }
    let abs_mask = _mm512_set1_epi32(0x7fff_ffff);
    let zero_i = _mm512_setzero_si512();
    let zero = _mm512_setzero_ps();
    let fmax = _mm512_set1_ps(f32::MAX);
    let neg_fmax = _mm512_set1_ps(-f32::MAX);
    let mut acc = 0.0f64;
    let (a_chunks, a_rest) = a.as_chunks::<16>();
    let (b_chunks, b_rest) = b.as_chunks::<16>();
    let (g_chunks, g_rest) = g_dst.as_chunks_mut::<16>();
    for ((ac, bc), gc) in a_chunks.iter().zip(b_chunks).zip(g_chunks) {
        let av = _mm512_loadu_ps(ac);
        let bv = _mm512_loadu_ps(bc);
        let ai = _mm512_castps_si512(av);
        let bi = _mm512_castps_si512(bv);
        let diff = _mm512_cmplt_epi32_mask(_mm512_xor_epi32(ai, bi), zero_i);
        if diff != 0 {
            let abs_a = _mm512_castsi512_ps(_mm512_and_epi32(ai, abs_mask));
            let abs_b = _mm512_castsi512_ps(_mm512_and_epi32(bi, abs_mask));
            let mut tmp = [0.0f32; 16];
            _mm512_storeu_ps(&mut tmp, _mm512_min_ps(abs_a, abs_b));
            acc = fold_mask(acc, &tmp, u32::from(diff));
        }
        let norm = _mm512_add_ps(_mm512_add_ps(bv, av), zero);
        _mm512_storeu_ps(gc, _mm512_max_ps(_mm512_min_ps(norm, fmax), neg_fmax));
    }
    rate0_zero_f_cost_and_g_zero_f32_v3_body(a_rest, b_rest, g_rest, acc)
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn rate0_zero_f_cost_and_g_zero_f32_v4(
    _token: X64V4Token,
    a: &[f32],
    b: &[f32],
    g_dst: &mut [f32],
) -> f64 {
    rate0_zero_f_cost_and_g_zero_f32_v4_body(a, b, g_dst)
}

#[cfg(feature = "simd512")]
#[inline]
#[archmage::attune(v4, import_intrinsics)]
pub(super) fn hard_parity_min_i32_v4_body(llrs: &[i32], hard_out: &mut [u8]) -> HardParityMin {
    if llrs.len() < 16 {
        return hard_parity_min_i32_v3_body(llrs, hard_out);
    }
    let zero = _mm512_setzero_si512();
    let one_128 = _mm_set1_epi8(1);
    let mut state = ParityMinState {
        parity_bits: 0,
        min1: i32::MAX,
        min2: i32::MAX,
        index: 0,
    };
    let mut min2_vec = _mm512_set1_epi32(state.min2);
    let (v_chunks, v_rest) = llrs.as_chunks::<16>();
    let (h_chunks, h_rest) = hard_out.as_chunks_mut::<16>();
    for (chunk_idx, (vc, hc)) in v_chunks.iter().zip(h_chunks).enumerate() {
        let v = _mm512_loadu_epi32(vc);
        let neg_mask = _mm512_cmplt_epi32_mask(v, zero);
        _mm_storeu_si128(hc, _mm_maskz_mov_epi8(neg_mask, one_128));
        state.parity_bits ^= u32::from(neg_mask);
        let mag = _mm512_abs_epi32(v);
        if _mm512_cmplt_epi32_mask(mag, min2_vec) != 0 {
            let mut mags = [0i32; 16];
            _mm512_storeu_epi32(&mut mags, mag);
            update_min2_chunk(&mags, chunk_idx * 16, &mut state);
            min2_vec = _mm512_set1_epi32(state.min2);
        }
    }
    hard_parity_min_i32_v3_tail(v_rest, h_rest, v_chunks.len() * 16, &mut state);
    finish_parity_min(state)
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn hard_parity_min_i32_v4(
    _token: X64V4Token,
    llrs: &[i32],
    hard_out: &mut [u8],
) -> HardParityMin {
    hard_parity_min_i32_v4_body(llrs, hard_out)
}

#[cfg(feature = "simd512")]
#[inline]
#[archmage::attune(v4, import_intrinsics)]
fn extract_top_f32_v4_tail(
    llrs: &[f32],
    hard_out: &mut [u8],
    r: usize,
    top: &mut [u64; MAX_TOP_R],
    max_key: &mut u32,
    parity_bits: &mut u32,
) {
    let zero_f = _mm512_setzero_ps();
    let one_128 = _mm_set1_epi8(1);
    let abs_mask = _mm512_set1_epi32(0x7fff_ffff);
    #[allow(clippy::cast_possible_wrap)]
    let mut max_key_vec = _mm512_set1_epi32((*max_key).min(i32::MAX as u32) as i32);
    let (v_chunks, v_rest) = llrs.as_chunks::<16>();
    let (h_chunks, h_rest) = hard_out.as_chunks_mut::<16>();
    for (chunk_idx, (vc, hc)) in v_chunks.iter().zip(h_chunks).enumerate() {
        let vf = _mm512_loadu_ps(vc);
        let sign_mask = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(vf, zero_f);
        _mm_storeu_si128(hc, _mm_maskz_mov_epi8(sign_mask, one_128));
        *parity_bits ^= u32::from(sign_mask);
        let mag = _mm512_and_epi32(_mm512_castps_si512(vf), abs_mask);
        let mut hit_mask = u32::from(_mm512_cmpgt_epi32_mask(max_key_vec, mag));
        if hit_mask != 0 {
            let mut mags = [0i32; 16];
            _mm512_storeu_epi32(&mut mags, mag);
            let base = chunk_idx * 16;
            while hit_mask != 0 {
                let lane = hit_mask.trailing_zeros() as usize;
                hit_mask &= hit_mask - 1;
                #[allow(clippy::cast_sign_loss)]
                let key = mags[lane] as u32;
                if key < *max_key {
                    scalar::insert_top_u64(
                        &mut top[..r],
                        (u64::from(key) << 32) | ((base + lane) as u64),
                    );
                    *max_key = (top[r - 1] >> 32) as u32;
                }
            }
            #[allow(clippy::cast_possible_wrap)]
            let max_i32 = (*max_key).min(i32::MAX as u32) as i32;
            max_key_vec = _mm512_set1_epi32(max_i32);
        }
    }
    extract_top_f32_v3_tail(
        v_rest,
        h_rest,
        v_chunks.len() * 16,
        r,
        top,
        max_key,
        parity_bits,
    );
}

#[cfg(feature = "simd512")]
#[inline]
#[archmage::attune(v4, import_intrinsics)]
fn extract_top_i32_v4_tail(
    llrs: &[i32],
    hard_out: &mut [u8],
    r: usize,
    top: &mut [u64; MAX_TOP_R],
    max_key: &mut u32,
    parity_bits: &mut u32,
) {
    let zero = _mm512_setzero_si512();
    let one_128 = _mm_set1_epi8(1);
    #[allow(clippy::cast_possible_wrap)]
    let mut max_key_vec = _mm512_set1_epi32((*max_key).min(i32::MAX as u32) as i32);
    let (v_chunks, v_rest) = llrs.as_chunks::<16>();
    let (h_chunks, h_rest) = hard_out.as_chunks_mut::<16>();
    for (chunk_idx, (vc, hc)) in v_chunks.iter().zip(h_chunks).enumerate() {
        let v = _mm512_loadu_epi32(vc);
        let neg_mask = _mm512_cmplt_epi32_mask(v, zero);
        _mm_storeu_si128(hc, _mm_maskz_mov_epi8(neg_mask, one_128));
        *parity_bits ^= u32::from(neg_mask);
        let mag = _mm512_abs_epi32(v);
        let mut hit_mask = u32::from(_mm512_cmpgt_epi32_mask(max_key_vec, mag));
        if hit_mask != 0 {
            let mut mags = [0i32; 16];
            _mm512_storeu_epi32(&mut mags, mag);
            let base = chunk_idx * 16;
            while hit_mask != 0 {
                let lane = hit_mask.trailing_zeros() as usize;
                hit_mask &= hit_mask - 1;
                #[allow(clippy::cast_sign_loss)]
                let key = mags[lane] as u32;
                if key < *max_key {
                    scalar::insert_top_u64(
                        &mut top[..r],
                        (u64::from(key) << 32) | ((base + lane) as u64),
                    );
                    *max_key = (top[r - 1] >> 32) as u32;
                }
            }
            #[allow(clippy::cast_possible_wrap)]
            let max_i32 = (*max_key).min(i32::MAX as u32) as i32;
            max_key_vec = _mm512_set1_epi32(max_i32);
        }
    }
    extract_top_i32_v3_tail(
        v_rest,
        h_rest,
        v_chunks.len() * 16,
        r,
        top,
        max_key,
        parity_bits,
    );
}

// ============================================================================
// V4 `extract_top` dispatch entry points (used by `ops_v4` in `kernel.rs`)
// ============================================================================

#[cfg(feature = "simd512")]
#[inline]
#[archmage::attune(v4, import_intrinsics)]
pub(super) fn extract_top_f32_v4_entry(
    llrs: &[f32],
    hard_out: &mut [u8],
    _base: usize,
    r: usize,
    top: &mut [u64; MAX_TOP_R],
    max_key: &mut u32,
    parity_bits: &mut u32,
) {
    if llrs.len() < 16 {
        extract_top_f32_v3_tail(llrs, hard_out, 0, r, top, max_key, parity_bits);
    } else {
        extract_top_f32_v4_tail(llrs, hard_out, r, top, max_key, parity_bits);
    }
}

#[cfg(feature = "simd512")]
#[inline]
#[archmage::attune(v4, import_intrinsics)]
pub(super) fn extract_top_i32_v4_entry(
    llrs: &[i32],
    hard_out: &mut [u8],
    _base: usize,
    r: usize,
    top: &mut [u64; MAX_TOP_R],
    max_key: &mut u32,
    parity_bits: &mut u32,
) {
    if llrs.len() < 16 {
        extract_top_i32_v3_tail(llrs, hard_out, 0, r, top, max_key, parity_bits);
    } else {
        extract_top_i32_v4_tail(llrs, hard_out, r, top, max_key, parity_bits);
    }
}

// ============================================================================
// Baseline-ABI `#[attune(wrap)]` helpers for zero-`vzeroupper` tree recursion
// ============================================================================

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn g_neg_i32_finite_v1(_token: X64V1Token, a: &[i32], b: &[i32], dst: &mut [i32]) {
    g_neg_i32_finite_v1_body(a, b, dst);
}
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn g_neg_f32_finite_v1(_token: X64V1Token, a: &[f32], b: &[f32], dst: &mut [f32]) {
    g_neg_f32_finite_v1_body(a, b, dst);
}
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn g_neg_i32_finite_v3(_token: X64V3Token, a: &[i32], b: &[i32], dst: &mut [i32]) {
    g_neg_i32_finite_v3_body(a, b, dst);
}
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn g_neg_f32_finite_v3(_token: X64V3Token, a: &[f32], b: &[f32], dst: &mut [f32]) {
    g_neg_f32_finite_v3_body(a, b, dst);
}
#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn g_neg_i32_finite_v4(_token: X64V4Token, a: &[i32], b: &[i32], dst: &mut [i32]) {
    g_neg_i32_finite_v4_body(a, b, dst);
}
#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn g_neg_f32_finite_v4(_token: X64V4Token, a: &[f32], b: &[f32], dst: &mut [f32]) {
    g_neg_f32_finite_v4_body(a, b, dst);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn rep_costs_i32_zero_beta0_v1(_token: X64V1Token, llrs: &[i32]) -> (u64, u64) {
    rep_costs_i32_finite_v1_body_opt::<false>(llrs, &[])
}
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn rep_costs_f32_zero_beta0_v1(_token: X64V1Token, llrs: &[f32]) -> (f64, f64) {
    rep_costs_f32_finite_v1_body_opt::<false>(llrs, &[], 0.0, 0.0)
}
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn rep_costs_i32_zero_beta0_v2(_token: X64V2Token, llrs: &[i32]) -> (u64, u64) {
    rep_costs_i32_finite_v2_body_opt::<false>(llrs, &[])
}
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn rep_costs_f32_zero_beta0_v2(_token: X64V2Token, llrs: &[f32]) -> (f64, f64) {
    rep_costs_f32_finite_v2_body_opt::<false>(llrs, &[], 0.0, 0.0)
}
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn rep_costs_i32_zero_beta0_v3(_token: X64V3Token, llrs: &[i32]) -> (u64, u64) {
    rep_costs_i32_finite_v3_body_opt::<false>(llrs, &[])
}
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn rep_costs_f32_zero_beta0_v3(_token: X64V3Token, llrs: &[f32]) -> (f64, f64) {
    rep_costs_f32_finite_v3_body_opt::<false>(llrs, &[], 0.0, 0.0)
}
#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn rep_costs_i32_zero_beta0_v4(_token: X64V4Token, llrs: &[i32]) -> (u64, u64) {
    rep_costs_i32_finite_v4_body_opt::<false>(llrs, &[])
}
#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn rep_costs_f32_zero_beta0_v4(_token: X64V4Token, llrs: &[f32]) -> (f64, f64) {
    rep_costs_f32_finite_v4_body_opt::<false>(llrs, &[], 0.0, 0.0)
}

#[allow(clippy::used_underscore_binding, clippy::too_many_arguments)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn extract_top_i32_batch_v1(
    _token: X64V1Token,
    src_stage: &[i32],
    src_offs: &[usize],
    m: usize,
    r: usize,
    hard_buf: &mut [u8],
    hard_parity_out: &mut [u8],
    mags_out: &mut [(u64, u32)],
) {
    for ((&so, hd), (hp, mo)) in src_offs
        .iter()
        .zip(hard_buf.chunks_exact_mut(m))
        .zip(hard_parity_out.iter_mut().zip(mags_out.chunks_exact_mut(r)))
    {
        let mut top = [u64::MAX; MAX_TOP_R];
        let mut max_key = u32::MAX;
        let mut parity_bits = 0u32;
        extract_top_i32_v1_tail(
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
            #[allow(clippy::cast_possible_truncation)]
            {
                *dst = (u64::from((packed >> 32) as u32), packed as u32);
            }
        }
    }
}

#[allow(clippy::used_underscore_binding, clippy::too_many_arguments)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn extract_top_f32_batch_v1(
    _token: X64V1Token,
    src_stage: &[f32],
    src_offs: &[usize],
    m: usize,
    r: usize,
    hard_buf: &mut [u8],
    hard_parity_out: &mut [u8],
    mags_out: &mut [(f64, u32)],
) {
    for ((&so, hd), (hp, mo)) in src_offs
        .iter()
        .zip(hard_buf.chunks_exact_mut(m))
        .zip(hard_parity_out.iter_mut().zip(mags_out.chunks_exact_mut(r)))
    {
        let mut top = [u64::MAX; MAX_TOP_R];
        let mut max_key = u32::MAX;
        let mut parity_bits = 0u32;
        extract_top_f32_v1_tail(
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
            #[allow(clippy::cast_possible_truncation)]
            {
                *dst = (
                    f64::from(f32::from_bits((packed >> 32) as u32)),
                    packed as u32,
                );
            }
        }
    }
}

#[allow(clippy::used_underscore_binding, clippy::too_many_arguments)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn extract_top_i32_batch_v2(
    _token: X64V2Token,
    src_stage: &[i32],
    src_offs: &[usize],
    m: usize,
    r: usize,
    hard_buf: &mut [u8],
    hard_parity_out: &mut [u8],
    mags_out: &mut [(u64, u32)],
) {
    for ((&so, hd), (hp, mo)) in src_offs
        .iter()
        .zip(hard_buf.chunks_exact_mut(m))
        .zip(hard_parity_out.iter_mut().zip(mags_out.chunks_exact_mut(r)))
    {
        let mut top = [u64::MAX; MAX_TOP_R];
        let mut max_key = u32::MAX;
        let mut parity_bits = 0u32;
        extract_top_i32_v2_tail(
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
            #[allow(clippy::cast_possible_truncation)]
            {
                *dst = (u64::from((packed >> 32) as u32), packed as u32);
            }
        }
    }
}

pub(crate) mod batch_v3 {
    use super::*;

    #[allow(clippy::used_underscore_binding)]
    #[archmage::attune(wrap, import_intrinsics)]
    pub(crate) fn f_min_sum_i32(
        _t: X64V3Token,
        s: &[i32],
        d: &mut [i32],
        so: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        for (&i, &o) in so.iter().zip(doff) {
            let (a, b) = s[i..i + len * 2].split_at(len);
            f_min_sum_i32_v3_body(a, b, &mut d[o..o + len]);
        }
    }
    #[allow(clippy::used_underscore_binding, clippy::too_many_arguments)]
    #[archmage::attune(wrap, import_intrinsics)]
    pub(crate) fn g_i32_finite(
        _t: X64V3Token,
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
            g_i32_finite_v3_body(a, b, &bt[bi..bi + len], &mut d[o..o + len]);
        }
    }
    #[allow(clippy::used_underscore_binding)]
    #[archmage::attune(wrap, import_intrinsics)]
    pub(crate) fn g_zero_i32_finite(
        _t: X64V3Token,
        s: &[i32],
        d: &mut [i32],
        so: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        for (&i, &o) in so.iter().zip(doff) {
            let (a, b) = s[i..i + len * 2].split_at(len);
            g_zero_i32_finite_v3_body(a, b, &mut d[o..o + len]);
        }
    }
    #[allow(clippy::used_underscore_binding, clippy::too_many_arguments)]
    #[archmage::attune(wrap, import_intrinsics)]
    pub(crate) fn g_rep_zero_i32_finite(
        _t: X64V3Token,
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
            let dst = &mut d[o..o + len];
            if (bt[bi] & 1) == 0 {
                g_zero_i32_finite_v3_body(a, b, dst);
            } else {
                g_neg_i32_finite_v3_body(a, b, dst);
            }
        }
    }
    #[allow(clippy::used_underscore_binding)]
    #[archmage::attune(wrap, import_intrinsics)]
    pub(crate) fn rate0_zero_f_and_g_zero_i32(
        _t: X64V3Token,
        s: &[i32],
        d: &mut [i32],
        so: &[usize],
        doff: &[usize],
        len: usize,
        c: &mut [u64],
    ) {
        for ((&i, &o), co) in so.iter().zip(doff).zip(c) {
            let (a, b) = s[i..i + len * 2].split_at(len);
            *co = rate0_zero_f_cost_and_g_zero_i32_v3_body(a, b, &mut d[o..o + len]);
        }
    }
    #[allow(clippy::used_underscore_binding)]
    #[archmage::attune(wrap, import_intrinsics)]
    pub(crate) fn rep_costs_i32_finite(
        _t: X64V3Token,
        s: &[i32],
        so: &[usize],
        b0: Option<&[u8]>,
        len: usize,
        c: &mut [(u64, u64)],
    ) {
        if let Some(bt) = b0 {
            for (&i, co) in so.iter().zip(c) {
                *co = rep_costs_i32_finite_v3_body_opt::<true>(&s[i..i + len], bt);
            }
        } else {
            for (&i, co) in so.iter().zip(c) {
                *co = rep_costs_i32_finite_v3_body_opt::<false>(&s[i..i + len], &[]);
            }
        }
    }
    #[allow(clippy::used_underscore_binding, clippy::too_many_arguments)]
    #[archmage::attune(wrap, import_intrinsics)]
    pub(crate) fn extract_top_i32(
        _t: X64V3Token,
        src_stage: &[i32],
        src_offs: &[usize],
        m: usize,
        r: usize,
        hard_buf: &mut [u8],
        hard_parity_out: &mut [u8],
        mags_out: &mut [(u64, u32)],
    ) {
        for ((&so, hd), (hp, mo)) in src_offs
            .iter()
            .zip(hard_buf.chunks_exact_mut(m))
            .zip(hard_parity_out.iter_mut().zip(mags_out.chunks_exact_mut(r)))
        {
            let mut top = [u64::MAX; MAX_TOP_R];
            let mut max_key = u32::MAX;
            let mut parity_bits = 0u32;
            extract_top_i32_v3_tail(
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
                #[allow(clippy::cast_possible_truncation)]
                {
                    *dst = (u64::from((packed >> 32) as u32), packed as u32);
                }
            }
        }
    }
    #[allow(clippy::used_underscore_binding)]
    #[archmage::attune(wrap, import_intrinsics)]
    pub(crate) fn f_min_sum_f32(
        _t: X64V3Token,
        s: &[f32],
        d: &mut [f32],
        so: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        for (&i, &o) in so.iter().zip(doff) {
            let (a, b) = s[i..i + len * 2].split_at(len);
            f_min_sum_f32_v3_body(a, b, &mut d[o..o + len]);
        }
    }
    #[allow(clippy::used_underscore_binding, clippy::too_many_arguments)]
    #[archmage::attune(wrap, import_intrinsics)]
    pub(crate) fn g_f32_finite(
        _t: X64V3Token,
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
            g_f32_finite_v3_body(a, b, &bt[bi..bi + len], &mut d[o..o + len]);
        }
    }
    #[allow(clippy::used_underscore_binding)]
    #[archmage::attune(wrap, import_intrinsics)]
    pub(crate) fn g_zero_f32_finite(
        _t: X64V3Token,
        s: &[f32],
        d: &mut [f32],
        so: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        for (&i, &o) in so.iter().zip(doff) {
            let (a, b) = s[i..i + len * 2].split_at(len);
            g_zero_f32_finite_v3_body(a, b, &mut d[o..o + len]);
        }
    }
    #[allow(clippy::used_underscore_binding, clippy::too_many_arguments)]
    #[archmage::attune(wrap, import_intrinsics)]
    pub(crate) fn g_rep_zero_f32_finite(
        _t: X64V3Token,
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
            let dst = &mut d[o..o + len];
            if (bt[bi] & 1) == 0 {
                g_zero_f32_finite_v3_body(a, b, dst);
            } else {
                g_neg_f32_finite_v3_body(a, b, dst);
            }
        }
    }
    #[allow(clippy::used_underscore_binding)]
    #[archmage::attune(wrap, import_intrinsics)]
    pub(crate) fn rate0_zero_f_and_g_zero_f32(
        _t: X64V3Token,
        s: &[f32],
        d: &mut [f32],
        so: &[usize],
        doff: &[usize],
        len: usize,
        c: &mut [f64],
    ) {
        for ((&i, &o), co) in so.iter().zip(doff).zip(c) {
            let (a, b) = s[i..i + len * 2].split_at(len);
            *co = rate0_zero_f_cost_and_g_zero_f32_v3_body(a, b, &mut d[o..o + len], 0.0);
        }
    }
    #[allow(clippy::used_underscore_binding)]
    #[archmage::attune(wrap, import_intrinsics)]
    pub(crate) fn rep_costs_f32_finite(
        _t: X64V3Token,
        s: &[f32],
        so: &[usize],
        b0: Option<&[u8]>,
        len: usize,
        c: &mut [(f64, f64)],
    ) {
        if let Some(bt) = b0 {
            for (&i, co) in so.iter().zip(c) {
                *co = rep_costs_f32_finite_v3_body_opt::<true>(&s[i..i + len], bt, 0.0, 0.0);
            }
        } else {
            for (&i, co) in so.iter().zip(c) {
                *co = rep_costs_f32_finite_v3_body_opt::<false>(&s[i..i + len], &[], 0.0, 0.0);
            }
        }
    }
    #[allow(clippy::used_underscore_binding, clippy::too_many_arguments)]
    #[archmage::attune(wrap, import_intrinsics)]
    pub(crate) fn extract_top_f32(
        _t: X64V3Token,
        src_stage: &[f32],
        src_offs: &[usize],
        m: usize,
        r: usize,
        hard_buf: &mut [u8],
        hard_parity_out: &mut [u8],
        mags_out: &mut [(f64, u32)],
    ) {
        for ((&so, hd), (hp, mo)) in src_offs
            .iter()
            .zip(hard_buf.chunks_exact_mut(m))
            .zip(hard_parity_out.iter_mut().zip(mags_out.chunks_exact_mut(r)))
        {
            let mut top = [u64::MAX; MAX_TOP_R];
            let mut max_key = u32::MAX;
            let mut parity_bits = 0u32;
            extract_top_f32_v3_tail(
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
                #[allow(clippy::cast_possible_truncation)]
                {
                    *dst = (
                        f64::from(f32::from_bits((packed >> 32) as u32)),
                        packed as u32,
                    );
                }
            }
        }
    }
}

#[cfg(feature = "simd512")]
pub(crate) mod batch_v4 {
    use super::*;

    #[allow(clippy::used_underscore_binding)]
    #[archmage::attune(wrap, import_intrinsics)]
    pub(crate) fn f_min_sum_i32(
        _t: X64V4Token,
        s: &[i32],
        d: &mut [i32],
        so: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        for (&i, &o) in so.iter().zip(doff) {
            let (a, b) = s[i..i + len * 2].split_at(len);
            f_min_sum_i32_v4_body(a, b, &mut d[o..o + len]);
        }
    }
    #[allow(clippy::used_underscore_binding, clippy::too_many_arguments)]
    #[archmage::attune(wrap, import_intrinsics)]
    pub(crate) fn g_i32_finite(
        _t: X64V4Token,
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
            g_i32_finite_v4_body(a, b, &bt[bi..bi + len], &mut d[o..o + len]);
        }
    }
    #[allow(clippy::used_underscore_binding)]
    #[archmage::attune(wrap, import_intrinsics)]
    pub(crate) fn g_zero_i32_finite(
        _t: X64V4Token,
        s: &[i32],
        d: &mut [i32],
        so: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        for (&i, &o) in so.iter().zip(doff) {
            let (a, b) = s[i..i + len * 2].split_at(len);
            g_zero_i32_finite_v4_body(a, b, &mut d[o..o + len]);
        }
    }
    #[allow(clippy::used_underscore_binding, clippy::too_many_arguments)]
    #[archmage::attune(wrap, import_intrinsics)]
    pub(crate) fn g_rep_zero_i32_finite(
        _t: X64V4Token,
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
            let dst = &mut d[o..o + len];
            if (bt[bi] & 1) == 0 {
                g_zero_i32_finite_v4_body(a, b, dst);
            } else {
                g_neg_i32_finite_v4_body(a, b, dst);
            }
        }
    }
    #[allow(clippy::used_underscore_binding)]
    #[archmage::attune(wrap, import_intrinsics)]
    pub(crate) fn rate0_zero_f_and_g_zero_i32(
        _t: X64V4Token,
        s: &[i32],
        d: &mut [i32],
        so: &[usize],
        doff: &[usize],
        len: usize,
        c: &mut [u64],
    ) {
        for ((&i, &o), co) in so.iter().zip(doff).zip(c) {
            let (a, b) = s[i..i + len * 2].split_at(len);
            *co = rate0_zero_f_cost_and_g_zero_i32_v4_body(a, b, &mut d[o..o + len]);
        }
    }
    #[allow(clippy::used_underscore_binding)]
    #[archmage::attune(wrap, import_intrinsics)]
    pub(crate) fn rep_costs_i32_finite(
        _t: X64V4Token,
        s: &[i32],
        so: &[usize],
        b0: Option<&[u8]>,
        len: usize,
        c: &mut [(u64, u64)],
    ) {
        if let Some(bt) = b0 {
            for (&i, co) in so.iter().zip(c) {
                *co = rep_costs_i32_finite_v4_body_opt::<true>(&s[i..i + len], bt);
            }
        } else {
            for (&i, co) in so.iter().zip(c) {
                *co = rep_costs_i32_finite_v4_body_opt::<false>(&s[i..i + len], &[]);
            }
        }
    }
    #[allow(clippy::used_underscore_binding, clippy::too_many_arguments)]
    #[archmage::attune(wrap, import_intrinsics)]
    pub(crate) fn extract_top_i32(
        _t: X64V4Token,
        src_stage: &[i32],
        src_offs: &[usize],
        m: usize,
        r: usize,
        hard_buf: &mut [u8],
        hard_parity_out: &mut [u8],
        mags_out: &mut [(u64, u32)],
    ) {
        for ((&so, hd), (hp, mo)) in src_offs
            .iter()
            .zip(hard_buf.chunks_exact_mut(m))
            .zip(hard_parity_out.iter_mut().zip(mags_out.chunks_exact_mut(r)))
        {
            let mut top = [u64::MAX; MAX_TOP_R];
            let mut max_key = u32::MAX;
            let mut parity_bits = 0u32;
            extract_top_i32_v4_entry(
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
                #[allow(clippy::cast_possible_truncation)]
                {
                    *dst = (u64::from((packed >> 32) as u32), packed as u32);
                }
            }
        }
    }
    #[allow(clippy::used_underscore_binding)]
    #[archmage::attune(wrap, import_intrinsics)]
    pub(crate) fn f_min_sum_f32(
        _t: X64V4Token,
        s: &[f32],
        d: &mut [f32],
        so: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        for (&i, &o) in so.iter().zip(doff) {
            let (a, b) = s[i..i + len * 2].split_at(len);
            f_min_sum_f32_v4_body(a, b, &mut d[o..o + len]);
        }
    }
    #[allow(clippy::used_underscore_binding, clippy::too_many_arguments)]
    #[archmage::attune(wrap, import_intrinsics)]
    pub(crate) fn g_f32_finite(
        _t: X64V4Token,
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
            g_f32_finite_v4_body(a, b, &bt[bi..bi + len], &mut d[o..o + len]);
        }
    }
    #[allow(clippy::used_underscore_binding)]
    #[archmage::attune(wrap, import_intrinsics)]
    pub(crate) fn g_zero_f32_finite(
        _t: X64V4Token,
        s: &[f32],
        d: &mut [f32],
        so: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        for (&i, &o) in so.iter().zip(doff) {
            let (a, b) = s[i..i + len * 2].split_at(len);
            g_zero_f32_finite_v4_body(a, b, &mut d[o..o + len]);
        }
    }
    #[allow(clippy::used_underscore_binding, clippy::too_many_arguments)]
    #[archmage::attune(wrap, import_intrinsics)]
    pub(crate) fn g_rep_zero_f32_finite(
        _t: X64V4Token,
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
            let dst = &mut d[o..o + len];
            if (bt[bi] & 1) == 0 {
                g_zero_f32_finite_v4_body(a, b, dst);
            } else {
                g_neg_f32_finite_v4_body(a, b, dst);
            }
        }
    }
    #[allow(clippy::used_underscore_binding)]
    #[archmage::attune(wrap, import_intrinsics)]
    pub(crate) fn rate0_zero_f_and_g_zero_f32(
        _t: X64V4Token,
        s: &[f32],
        d: &mut [f32],
        so: &[usize],
        doff: &[usize],
        len: usize,
        c: &mut [f64],
    ) {
        for ((&i, &o), co) in so.iter().zip(doff).zip(c) {
            let (a, b) = s[i..i + len * 2].split_at(len);
            *co = rate0_zero_f_cost_and_g_zero_f32_v4_body(a, b, &mut d[o..o + len]);
        }
    }
    #[allow(clippy::used_underscore_binding)]
    #[archmage::attune(wrap, import_intrinsics)]
    pub(crate) fn rep_costs_f32_finite(
        _t: X64V4Token,
        s: &[f32],
        so: &[usize],
        b0: Option<&[u8]>,
        len: usize,
        c: &mut [(f64, f64)],
    ) {
        if let Some(bt) = b0 {
            for (&i, co) in so.iter().zip(c) {
                *co = rep_costs_f32_finite_v4_body_opt::<true>(&s[i..i + len], bt, 0.0, 0.0);
            }
        } else {
            for (&i, co) in so.iter().zip(c) {
                *co = rep_costs_f32_finite_v4_body_opt::<false>(&s[i..i + len], &[], 0.0, 0.0);
            }
        }
    }
    #[allow(clippy::used_underscore_binding, clippy::too_many_arguments)]
    #[archmage::attune(wrap, import_intrinsics)]
    pub(crate) fn extract_top_f32(
        _t: X64V4Token,
        src_stage: &[f32],
        src_offs: &[usize],
        m: usize,
        r: usize,
        hard_buf: &mut [u8],
        hard_parity_out: &mut [u8],
        mags_out: &mut [(f64, u32)],
    ) {
        for ((&so, hd), (hp, mo)) in src_offs
            .iter()
            .zip(hard_buf.chunks_exact_mut(m))
            .zip(hard_parity_out.iter_mut().zip(mags_out.chunks_exact_mut(r)))
        {
            let mut top = [u64::MAX; MAX_TOP_R];
            let mut max_key = u32::MAX;
            let mut parity_bits = 0u32;
            extract_top_f32_v4_entry(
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
                #[allow(clippy::cast_possible_truncation)]
                {
                    *dst = (
                        f64::from(f32::from_bits((packed >> 32) as u32)),
                        packed as u32,
                    );
                }
            }
        }
    }
}
