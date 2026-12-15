//! Safe `#[archmage::arcane(import_intrinsics)]` x86-64 kernels (`V4`, `V3`, `V2`, `V1`).
//!
//! Every entry operates on typed slice chunks (`as_chunks` / `as_chunks_mut`)
//! using reference-based unaligned loads/stores, with exact cascading tails and
//! bit-exact behavior across all canonical and edge inputs.

use super::scalar;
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
#[archmage::rite(v1, import_intrinsics)]
fn select_sse2(mask: __m128i, a: __m128i, b: __m128i) -> __m128i {
    _mm_or_si128(_mm_and_si128(mask, a), _mm_andnot_si128(mask, b))
}

#[inline]
#[archmage::rite(v1, import_intrinsics)]
fn hsum_u64x2(acc: __m128i) -> u64 {
    let hi = _mm_unpackhi_epi64(acc, acc);
    let sum = _mm_add_epi64(acc, hi);
    #[allow(clippy::cast_sign_loss)]
    {
        _mm_cvtsi128_si64(sum) as u64
    }
}

#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub(crate) fn f_min_sum_i32_v1(_token: X64V1Token, a: &[i32], b: &[i32], dst: &mut [i32]) {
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
#[archmage::arcane(import_intrinsics)]
pub(crate) fn f_min_sum_f32_v1(_token: X64V1Token, a: &[f32], b: &[f32], dst: &mut [f32]) {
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
#[archmage::arcane(import_intrinsics)]
pub(crate) fn g_i32_finite_v1(
    _token: X64V1Token,
    a: &[i32],
    b: &[i32],
    bits: &[u8],
    dst: &mut [i32],
) {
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
#[archmage::arcane(import_intrinsics)]
pub(crate) fn g_f32_finite_v1(
    _token: X64V1Token,
    a: &[f32],
    b: &[f32],
    bits: &[u8],
    dst: &mut [f32],
) {
    let zero = _mm_setzero_ps();
    let zero_i = _mm_setzero_si128();
    let one = _mm_set1_epi32(1);
    let abs_mask = _mm_set1_epi32(0x7fff_ffff);
    let inf_bits = _mm_set1_epi32(0x7f80_0000);
    let sign_mask = _mm_set1_epi32(i32::MIN);
    let fmax_bits = _mm_set1_epi32(0x7f7f_ffff);
    let (a_chunks, a_rest) = a.as_chunks::<4>();
    let (b_chunks, b_rest) = b.as_chunks::<4>();
    let (bit_chunks, bit_rest) = bits.as_chunks::<4>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<4>();
    for (((ac, bc), bitc), dc) in a_chunks.iter().zip(b_chunks).zip(bit_chunks).zip(d_chunks) {
        let b_u8 = _mm_cvtsi32_si128(i32::from_le_bytes(*bitc));
        let b_i32 = _mm_and_si128(
            _mm_unpacklo_epi16(_mm_unpacklo_epi8(b_u8, zero_i), zero_i),
            one,
        );
        let sign = _mm_castsi128_ps(_mm_slli_epi32::<31>(b_i32));
        let av = _mm_loadu_ps(ac);
        let bv = _mm_loadu_ps(bc);
        let a_signed = _mm_xor_ps(av, sign);
        let norm = _mm_add_ps(_mm_add_ps(bv, a_signed), zero);
        let ni = _mm_castps_si128(norm);
        let is_inf = _mm_cmpeq_epi32(_mm_and_si128(ni, abs_mask), inf_bits);
        let clamped = _mm_or_si128(_mm_and_si128(ni, sign_mask), fmax_bits);
        _mm_storeu_ps(dc, _mm_castsi128_ps(select_sse2(is_inf, clamped, ni)));
    }
    scalar::g_f32_finite(a_rest, b_rest, bit_rest, d_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub(crate) fn xor_assign_u8_v1(_token: X64V1Token, dst: &mut [u8], src: &[u8]) {
    let (d_chunks, d_rest) = dst.as_chunks_mut::<16>();
    let (s_chunks, s_rest) = src.as_chunks::<16>();
    for (dc, sc) in d_chunks.iter_mut().zip(s_chunks) {
        let res = _mm_xor_si128(_mm_loadu_si128(&*dc), _mm_loadu_si128(sc));
        _mm_storeu_si128(dc, res);
    }
    scalar::xor_assign_u8(d_rest, s_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub(crate) fn rate0_cost_i32_finite_v1(_token: X64V1Token, llrs: &[i32], beta: &[u8]) -> u64 {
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
#[archmage::arcane(import_intrinsics)]
pub(crate) fn rep_costs_i32_finite_v1(
    _token: X64V1Token,
    llrs: &[i32],
    beta0: &[u8],
) -> (u64, u64) {
    let zero = _mm_setzero_si128();
    let one = _mm_set1_epi32(1);
    let mut acc0 = _mm_setzero_si128();
    let mut acc1 = _mm_setzero_si128();
    let (v_chunks, v_rest) = llrs.as_chunks::<4>();
    let (b_chunks, b_rest) = beta0.as_chunks::<4>();
    for (vc, bc) in v_chunks.iter().zip(b_chunks) {
        let v = _mm_loadu_si128(vc);
        let sa = _mm_srai_epi32::<31>(v);
        let abs_v = _mm_sub_epi32(_mm_xor_si128(v, sa), sa);
        let b_u8 = _mm_cvtsi32_si128(i32::from_le_bytes(*bc));
        let b_i32 = _mm_and_si128(_mm_unpacklo_epi16(_mm_unpacklo_epi8(b_u8, zero), zero), one);
        let want = _mm_sub_epi32(zero, b_i32);
        let term0 = _mm_and_si128(abs_v, _mm_xor_si128(sa, want));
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
    let (t0, t1) = scalar::rep_costs_i32_finite(v_rest, b_rest);
    (hsum_u64x2(acc0) + t0, hsum_u64x2(acc1) + t1)
}

#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub(crate) fn hard_parity_min_i32_v1(
    _token: X64V1Token,
    llrs: &[i32],
    hard_out: &mut [u8],
) -> HardParityMin {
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

// ============================================================================
// V2 (SSE4.2) helpers & kernels
// ============================================================================

#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub(crate) fn f_min_sum_i32_v2(_token: X64V2Token, a: &[i32], b: &[i32], dst: &mut [i32]) {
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
#[archmage::arcane(import_intrinsics)]
pub(crate) fn g_i32_finite_v2(
    _token: X64V2Token,
    a: &[i32],
    b: &[i32],
    bits: &[u8],
    dst: &mut [i32],
) {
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
#[archmage::arcane(import_intrinsics)]
pub(crate) fn g_f32_finite_v2(
    _token: X64V2Token,
    a: &[f32],
    b: &[f32],
    bits: &[u8],
    dst: &mut [f32],
) {
    let zero = _mm_setzero_ps();
    let one = _mm_set1_epi32(1);
    let abs_mask = _mm_set1_epi32(0x7fff_ffff);
    let inf_bits = _mm_set1_epi32(0x7f80_0000);
    let sign_mask = _mm_set1_epi32(i32::MIN);
    let fmax_bits = _mm_set1_epi32(0x7f7f_ffff);
    let (a_chunks, a_rest) = a.as_chunks::<4>();
    let (b_chunks, b_rest) = b.as_chunks::<4>();
    let (bit_chunks, bit_rest) = bits.as_chunks::<4>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<4>();
    for (((ac, bc), bitc), dc) in a_chunks.iter().zip(b_chunks).zip(bit_chunks).zip(d_chunks) {
        let b_u8 = _mm_cvtsi32_si128(i32::from_le_bytes(*bitc));
        let b_i32 = _mm_and_si128(_mm_cvtepu8_epi32(b_u8), one);
        let sign = _mm_castsi128_ps(_mm_slli_epi32::<31>(b_i32));
        let av = _mm_loadu_ps(ac);
        let bv = _mm_loadu_ps(bc);
        let a_signed = _mm_xor_ps(av, sign);
        let norm = _mm_add_ps(_mm_add_ps(bv, a_signed), zero);
        let ni = _mm_castps_si128(norm);
        let is_inf = _mm_cmpeq_epi32(_mm_and_si128(ni, abs_mask), inf_bits);
        let clamped = _mm_or_si128(_mm_and_si128(ni, sign_mask), fmax_bits);
        _mm_storeu_ps(dc, _mm_castsi128_ps(_mm_blendv_epi8(ni, clamped, is_inf)));
    }
    scalar::g_f32_finite(a_rest, b_rest, bit_rest, d_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub(crate) fn rate0_cost_i32_finite_v2(_token: X64V2Token, llrs: &[i32], beta: &[u8]) -> u64 {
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
#[archmage::arcane(import_intrinsics)]
pub(crate) fn rep_costs_i32_finite_v2(
    _token: X64V2Token,
    llrs: &[i32],
    beta0: &[u8],
) -> (u64, u64) {
    let zero = _mm_setzero_si128();
    let one = _mm_set1_epi32(1);
    let mut acc0 = _mm_setzero_si128();
    let mut acc1 = _mm_setzero_si128();
    let (v_chunks, v_rest) = llrs.as_chunks::<4>();
    let (b_chunks, b_rest) = beta0.as_chunks::<4>();
    for (vc, bc) in v_chunks.iter().zip(b_chunks) {
        let v = _mm_loadu_si128(vc);
        let sa = _mm_srai_epi32::<31>(v);
        let abs_v = _mm_abs_epi32(v);
        let b_u8 = _mm_cvtsi32_si128(i32::from_le_bytes(*bc));
        let b_i32 = _mm_and_si128(_mm_cvtepu8_epi32(b_u8), one);
        let want = _mm_sub_epi32(zero, b_i32);
        let term0 = _mm_and_si128(abs_v, _mm_xor_si128(sa, want));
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
    let (t0, t1) = scalar::rep_costs_i32_finite(v_rest, b_rest);
    (hsum_u64x2(acc0) + t0, hsum_u64x2(acc1) + t1)
}

#[inline]
#[archmage::rite(v2, import_intrinsics)]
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

#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub(crate) fn hard_parity_min_i32_v2(
    _token: X64V2Token,
    llrs: &[i32],
    hard_out: &mut [u8],
) -> HardParityMin {
    let mut state = ParityMinState {
        parity_bits: 0,
        min1: i32::MAX,
        min2: i32::MAX,
        index: 0,
    };
    hard_parity_min_i32_v2_tail(llrs, hard_out, 0, &mut state);
    finish_parity_min(state)
}

// ============================================================================
// V3 (AVX2) helpers & kernels
// ============================================================================

#[inline]
#[archmage::rite(v3, import_intrinsics)]
fn hsum_u64x4(acc: __m256i) -> u64 {
    let sum128 = _mm_add_epi64(
        _mm256_castsi256_si128(acc),
        _mm256_extracti128_si256::<1>(acc),
    );
    hsum_u64x2(sum128)
}

#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub(crate) fn f_min_sum_i32_v3(token: X64V3Token, a: &[i32], b: &[i32], dst: &mut [i32]) {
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
    f_min_sum_i32_v2(token.v2(), a_rest, b_rest, d_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub(crate) fn f_min_sum_f32_v3(token: X64V3Token, a: &[f32], b: &[f32], dst: &mut [f32]) {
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
    f_min_sum_f32_v1(token.v1(), a_rest, b_rest, d_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub(crate) fn g_i32_finite_v3(
    token: X64V3Token,
    a: &[i32],
    b: &[i32],
    bits: &[u8],
    dst: &mut [i32],
) {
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
    g_i32_finite_v2(token.v2(), a_rest, b_rest, bit_rest, d_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub(crate) fn g_f32_finite_v3(
    token: X64V3Token,
    a: &[f32],
    b: &[f32],
    bits: &[u8],
    dst: &mut [f32],
) {
    let zero = _mm256_setzero_ps();
    let one = _mm256_set1_epi32(1);
    let abs_mask = _mm256_set1_epi32(0x7fff_ffff);
    let inf_bits = _mm256_set1_epi32(0x7f80_0000);
    let sign_mask = _mm256_set1_epi32(i32::MIN);
    let fmax_bits = _mm256_set1_epi32(0x7f7f_ffff);
    let (a_chunks, a_rest) = a.as_chunks::<8>();
    let (b_chunks, b_rest) = b.as_chunks::<8>();
    let (bit_chunks, bit_rest) = bits.as_chunks::<8>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<8>();
    for (((ac, bc), bitc), dc) in a_chunks.iter().zip(b_chunks).zip(bit_chunks).zip(d_chunks) {
        let b_u8 = _mm_cvtsi64_si128(i64::from_le_bytes(*bitc));
        let b_i32 = _mm256_and_si256(_mm256_cvtepu8_epi32(b_u8), one);
        let sign = _mm256_castsi256_ps(_mm256_slli_epi32::<31>(b_i32));
        let av = _mm256_loadu_ps(ac);
        let bv = _mm256_loadu_ps(bc);
        let a_signed = _mm256_xor_ps(av, sign);
        let norm = _mm256_add_ps(_mm256_add_ps(bv, a_signed), zero);
        let ni = _mm256_castps_si256(norm);
        let is_inf = _mm256_cmpeq_epi32(_mm256_and_si256(ni, abs_mask), inf_bits);
        let clamped = _mm256_or_si256(_mm256_and_si256(ni, sign_mask), fmax_bits);
        let res = _mm256_castsi256_ps(_mm256_blendv_epi8(ni, clamped, is_inf));
        _mm256_storeu_ps(dc, res);
    }
    g_f32_finite_v2(token.v2(), a_rest, b_rest, bit_rest, d_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub(crate) fn xor_assign_u8_v3(token: X64V3Token, dst: &mut [u8], src: &[u8]) {
    let (d_chunks, d_rest) = dst.as_chunks_mut::<32>();
    let (s_chunks, s_rest) = src.as_chunks::<32>();
    for (dc, sc) in d_chunks.iter_mut().zip(s_chunks) {
        let res = _mm256_xor_si256(_mm256_loadu_si256(&*dc), _mm256_loadu_si256(sc));
        _mm256_storeu_si256(dc, res);
    }
    xor_assign_u8_v1(token.v1(), d_rest, s_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub(crate) fn rate0_cost_i32_finite_v3(token: X64V3Token, llrs: &[i32], beta: &[u8]) -> u64 {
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
    hsum_u64x4(acc) + rate0_cost_i32_finite_v2(token.v2(), v_rest, b_rest)
}

#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub(crate) fn rep_costs_i32_finite_v3(token: X64V3Token, llrs: &[i32], beta0: &[u8]) -> (u64, u64) {
    let zero = _mm256_setzero_si256();
    let one = _mm256_set1_epi32(1);
    let mut acc0 = _mm256_setzero_si256();
    let mut acc1 = _mm256_setzero_si256();
    let (v_chunks, v_rest) = llrs.as_chunks::<8>();
    let (b_chunks, b_rest) = beta0.as_chunks::<8>();
    for (vc, bc) in v_chunks.iter().zip(b_chunks) {
        let v = _mm256_loadu_si256(vc);
        let sa = _mm256_srai_epi32::<31>(v);
        let abs_v = _mm256_abs_epi32(v);
        let b_i32 = _mm256_and_si256(
            _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(i64::from_le_bytes(*bc))),
            one,
        );
        let want = _mm256_sub_epi32(zero, b_i32);
        let term0 = _mm256_and_si256(abs_v, _mm256_xor_si256(sa, want));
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
    let (t0, t1) = rep_costs_i32_finite_v2(token.v2(), v_rest, b_rest);
    (hsum_u64x4(acc0) + t0, hsum_u64x4(acc1) + t1)
}

#[inline]
#[archmage::rite(v3, import_intrinsics)]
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

#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub(crate) fn hard_parity_min_i32_v3(
    _token: X64V3Token,
    llrs: &[i32],
    hard_out: &mut [u8],
) -> HardParityMin {
    let mut state = ParityMinState {
        parity_bits: 0,
        min1: i32::MAX,
        min2: i32::MAX,
        index: 0,
    };
    hard_parity_min_i32_v3_tail(llrs, hard_out, 0, &mut state);
    finish_parity_min(state)
}

// ============================================================================
// V4 (AVX-512F/BW/VL) helpers & kernels
// ============================================================================

#[cfg(feature = "simd512")]
#[inline]
#[archmage::rite(v4, import_intrinsics)]
fn hsum_u64x8(acc: __m512i) -> u64 {
    let sum256 = _mm256_add_epi64(
        _mm512_castsi512_si256(acc),
        _mm512_extracti64x4_epi64::<1>(acc),
    );
    hsum_u64x4(sum256)
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub(crate) fn f_min_sum_i32_v4(token: X64V4Token, a: &[i32], b: &[i32], dst: &mut [i32]) {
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
    f_min_sum_i32_v3(token.v3(), a_rest, b_rest, d_rest);
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub(crate) fn f_min_sum_f32_v4(token: X64V4Token, a: &[f32], b: &[f32], dst: &mut [f32]) {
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
    f_min_sum_f32_v3(token.v3(), a_rest, b_rest, d_rest);
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub(crate) fn g_i32_finite_v4(
    token: X64V4Token,
    a: &[i32],
    b: &[i32],
    bits: &[u8],
    dst: &mut [i32],
) {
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
    g_i32_finite_v3(token.v3(), a_rest, b_rest, bit_rest, d_rest);
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub(crate) fn g_f32_finite_v4(
    token: X64V4Token,
    a: &[f32],
    b: &[f32],
    bits: &[u8],
    dst: &mut [f32],
) {
    let zero = _mm512_setzero_ps();
    let one = _mm512_set1_epi32(1);
    let abs_mask = _mm512_set1_epi32(0x7fff_ffff);
    let inf_bits = _mm512_set1_epi32(0x7f80_0000);
    let sign_mask = _mm512_set1_epi32(i32::MIN);
    let fmax_bits = _mm512_set1_epi32(0x7f7f_ffff);
    let (a_chunks, a_rest) = a.as_chunks::<16>();
    let (b_chunks, b_rest) = b.as_chunks::<16>();
    let (bit_chunks, bit_rest) = bits.as_chunks::<16>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<16>();
    for (((ac, bc), bitc), dc) in a_chunks.iter().zip(b_chunks).zip(bit_chunks).zip(d_chunks) {
        let b_u8 = _mm_loadu_si128(bitc);
        let b_i32 = _mm512_and_epi32(_mm512_cvtepu8_epi32(b_u8), one);
        let sign = _mm512_slli_epi32::<31>(b_i32);
        let ai = _mm512_castps_si512(_mm512_loadu_ps(ac));
        let a_signed = _mm512_castsi512_ps(_mm512_xor_epi32(ai, sign));
        let bv = _mm512_loadu_ps(bc);
        let norm = _mm512_add_ps(_mm512_add_ps(bv, a_signed), zero);
        let ni = _mm512_castps_si512(norm);
        let is_inf = _mm512_cmpeq_epi32_mask(_mm512_and_epi32(ni, abs_mask), inf_bits);
        let clamped = _mm512_or_epi32(_mm512_and_epi32(ni, sign_mask), fmax_bits);
        let res = _mm512_castsi512_ps(_mm512_mask_mov_epi32(ni, is_inf, clamped));
        _mm512_storeu_ps(dc, res);
    }
    g_f32_finite_v3(token.v3(), a_rest, b_rest, bit_rest, d_rest);
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub(crate) fn xor_assign_u8_v4(token: X64V4Token, dst: &mut [u8], src: &[u8]) {
    let (d_chunks, d_rest) = dst.as_chunks_mut::<64>();
    let (s_chunks, s_rest) = src.as_chunks::<64>();
    for (dc, sc) in d_chunks.iter_mut().zip(s_chunks) {
        let res = _mm512_xor_si512(_mm512_loadu_epi8(&*dc), _mm512_loadu_epi8(sc));
        _mm512_storeu_epi8(dc, res);
    }
    xor_assign_u8_v3(token.v3(), d_rest, s_rest);
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub(crate) fn rate0_cost_i32_finite_v4(token: X64V4Token, llrs: &[i32], beta: &[u8]) -> u64 {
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
    hsum_u64x8(acc) + rate0_cost_i32_finite_v3(token.v3(), v_rest, b_rest)
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub(crate) fn rep_costs_i32_finite_v4(token: X64V4Token, llrs: &[i32], beta0: &[u8]) -> (u64, u64) {
    let zero = _mm512_setzero_si512();
    let one = _mm512_set1_epi32(1);
    let mut acc0 = _mm512_setzero_si512();
    let mut acc1 = _mm512_setzero_si512();
    let (v_chunks, v_rest) = llrs.as_chunks::<16>();
    let (b_chunks, b_rest) = beta0.as_chunks::<16>();
    for (vc, bc) in v_chunks.iter().zip(b_chunks) {
        let v = _mm512_loadu_epi32(vc);
        let sa = _mm512_srai_epi32::<31>(v);
        let abs_v = _mm512_abs_epi32(v);
        let b_i32 = _mm512_and_epi32(_mm512_cvtepu8_epi32(_mm_loadu_si128(bc)), one);
        let want = _mm512_sub_epi32(zero, b_i32);
        let term0 = _mm512_and_epi32(abs_v, _mm512_xor_epi32(sa, want));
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
    let (t0, t1) = rep_costs_i32_finite_v3(token.v3(), v_rest, b_rest);
    (hsum_u64x8(acc0) + t0, hsum_u64x8(acc1) + t1)
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub(crate) fn hard_parity_min_i32_v4(
    _token: X64V4Token,
    llrs: &[i32],
    hard_out: &mut [u8],
) -> HardParityMin {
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
