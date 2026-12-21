//! Safe `#[archmage::attune]` x86-64 extensions:
//! - `hard_parity_min_f32` (`V1`, `V3`, `V4`)
//! - `g_f32_exact` (`V1`, `V2`, `V3`, `V4`)
//! - `f_exact_into` (`V1`, `V3`, `V4`, pure-Rust Estrin polynomial matching `softmetric::ops::boxplus_exact` bit-for-bit without `libm` or FMA)
//! - widened `i16` internal kernels (`V1`, `V2`, `V3`, `V4`) for small-`N` `i8` decoding (`N <= 512`)

use super::scalar::{self, MAX_TOP_R};
use crate::arith::{HardParityMinF32, HardParityMinI16};
use archmage::{X64V1Token, X64V2Token, X64V3Token};
use core::arch::x86_64::{__m128i, __m256d, __m256i};
use core::f64::consts::{LN_2, SQRT_2};

#[cfg(feature = "simd512")]
use archmage::X64V4Token;
#[cfg(feature = "simd512")]
use core::arch::x86_64::{__m512d, __m512i};

const LOG2_E: f64 = core::f64::consts::LOG2_E;
const LN2_HI: f64 = LN_2;
const LN2_LO: f64 = 2.319_046_813_846_299e-17;
const EXACT_CLAMP: f32 = 1.0e6;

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

// ============================================================================
// `hard_parity_min_f32` (`V1`, `V3`, `V4`)
// ============================================================================

#[derive(Clone, Copy)]
struct ParityMinF32State {
    parity_bits: u32,
    min1: f32,
    min2: f32,
    index: usize,
}

#[inline]
fn update_min2_f32_chunk<const N: usize>(
    mags: &[f32; N],
    base: usize,
    state: &mut ParityMinF32State,
) {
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
fn hard_parity_min_f32_scalar_tail(
    llrs: &[f32],
    hard_out: &mut [u8],
    base: usize,
    state: &mut ParityMinF32State,
) {
    for (rel, (&v, h)) in llrs.iter().zip(hard_out.iter_mut()).enumerate() {
        let bit = u8::from(v < 0.0);
        *h = bit;
        state.parity_bits ^= u32::from(bit);
        let mag = v.abs();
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
fn finish_parity_min_f32(state: ParityMinF32State) -> HardParityMinF32 {
    #[allow(clippy::cast_possible_truncation)]
    let parity = (state.parity_bits.count_ones() & 1) as u8;
    HardParityMinF32 {
        parity,
        min1: state.min1,
        min2: state.min2,
        index: state.index,
    }
}

#[inline]
#[archmage::attune(v1, import_intrinsics)]
fn hard_parity_min_f32_v1_tail(
    llrs: &[f32],
    hard_out: &mut [u8],
    base_offset: usize,
    state: &mut ParityMinF32State,
) {
    let zero = _mm_setzero_ps();
    let abs_mask = _mm_castsi128_ps(_mm_set1_epi32(0x7fff_ffff));
    let mut min2_vec = _mm_set1_ps(state.min2);
    let (v_chunks, v_rest) = llrs.as_chunks::<4>();
    let (h_chunks, h_rest) = hard_out.as_chunks_mut::<4>();
    for (chunk_idx, (vc, hc)) in v_chunks.iter().zip(h_chunks).enumerate() {
        let v = _mm_loadu_ps(vc);
        #[allow(clippy::cast_sign_loss)]
        let sign_mask = (_mm_movemask_ps(_mm_cmplt_ps(v, zero)) as usize) & 0xf;
        *hc = MASK4_TO_BYTES[sign_mask];
        #[allow(clippy::cast_possible_truncation)]
        {
            state.parity_bits ^= sign_mask as u32;
        }
        let mag = _mm_and_ps(v, abs_mask);
        if _mm_movemask_ps(_mm_cmplt_ps(mag, min2_vec)) != 0 {
            let mut mags = [0.0f32; 4];
            _mm_storeu_ps(&mut mags, mag);
            update_min2_f32_chunk(&mags, base_offset + chunk_idx * 4, state);
            min2_vec = _mm_set1_ps(state.min2);
        }
    }
    hard_parity_min_f32_scalar_tail(v_rest, h_rest, base_offset + v_chunks.len() * 4, state);
}

#[inline]
#[archmage::attune(v1, import_intrinsics)]
pub(super) fn hard_parity_min_f32_v1_body(llrs: &[f32], hard_out: &mut [u8]) -> HardParityMinF32 {
    let mut state = ParityMinF32State {
        parity_bits: 0,
        min1: f32::INFINITY,
        min2: f32::INFINITY,
        index: 0,
    };
    hard_parity_min_f32_v1_tail(llrs, hard_out, 0, &mut state);
    finish_parity_min_f32(state)
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn hard_parity_min_f32_v1(
    _token: X64V1Token,
    llrs: &[f32],
    hard_out: &mut [u8],
) -> HardParityMinF32 {
    hard_parity_min_f32_v1_body(llrs, hard_out)
}

#[inline]
#[archmage::attune(v3, import_intrinsics)]
fn hard_parity_min_f32_v3_tail(
    llrs: &[f32],
    hard_out: &mut [u8],
    base_offset: usize,
    state: &mut ParityMinF32State,
) {
    let zero = _mm256_setzero_ps();
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
    let mut min2_vec = _mm256_set1_ps(state.min2);
    let (v_chunks, v_rest) = llrs.as_chunks::<8>();
    let (h_chunks, h_rest) = hard_out.as_chunks_mut::<8>();
    for (chunk_idx, (vc, hc)) in v_chunks.iter().zip(h_chunks).enumerate() {
        let v = _mm256_loadu_ps(vc);
        #[allow(clippy::cast_sign_loss)]
        let sign_mask = (_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(v, zero)) as usize) & 0xff;
        let lo = MASK4_TO_BYTES[sign_mask & 0xf];
        let hi = MASK4_TO_BYTES[sign_mask >> 4];
        *hc = [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]];
        #[allow(clippy::cast_possible_truncation)]
        {
            state.parity_bits ^= sign_mask as u32;
        }
        let mag = _mm256_and_ps(v, abs_mask);
        if _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(mag, min2_vec)) != 0 {
            let mut mags = [0.0f32; 8];
            _mm256_storeu_ps(&mut mags, mag);
            update_min2_f32_chunk(&mags, base_offset + chunk_idx * 8, state);
            min2_vec = _mm256_set1_ps(state.min2);
        }
    }
    hard_parity_min_f32_v1_tail(v_rest, h_rest, base_offset + v_chunks.len() * 8, state);
}

#[inline]
#[archmage::attune(v3, import_intrinsics)]
pub(super) fn hard_parity_min_f32_v3_body(llrs: &[f32], hard_out: &mut [u8]) -> HardParityMinF32 {
    if llrs.len() < 8 {
        return hard_parity_min_f32_v1_body(llrs, hard_out);
    }
    let mut state = ParityMinF32State {
        parity_bits: 0,
        min1: f32::INFINITY,
        min2: f32::INFINITY,
        index: 0,
    };
    hard_parity_min_f32_v3_tail(llrs, hard_out, 0, &mut state);
    finish_parity_min_f32(state)
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn hard_parity_min_f32_v3(
    _token: X64V3Token,
    llrs: &[f32],
    hard_out: &mut [u8],
) -> HardParityMinF32 {
    hard_parity_min_f32_v3_body(llrs, hard_out)
}

#[cfg(feature = "simd512")]
#[inline]
#[archmage::attune(v4, import_intrinsics)]
pub(super) fn hard_parity_min_f32_v4_body(llrs: &[f32], hard_out: &mut [u8]) -> HardParityMinF32 {
    if llrs.len() < 16 {
        return hard_parity_min_f32_v3_body(llrs, hard_out);
    }
    let zero = _mm512_setzero_ps();
    let one_128 = _mm_set1_epi8(1);
    let abs_mask = _mm512_set1_epi32(0x7fff_ffff);
    let mut state = ParityMinF32State {
        parity_bits: 0,
        min1: f32::INFINITY,
        min2: f32::INFINITY,
        index: 0,
    };
    let mut min2_vec = _mm512_set1_ps(state.min2);
    let (v_chunks, v_rest) = llrs.as_chunks::<16>();
    let (h_chunks, h_rest) = hard_out.as_chunks_mut::<16>();
    for (chunk_idx, (vc, hc)) in v_chunks.iter().zip(h_chunks).enumerate() {
        let v = _mm512_loadu_ps(vc);
        let sign_mask = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(v, zero);
        _mm_storeu_si128(hc, _mm_maskz_mov_epi8(sign_mask, one_128));
        state.parity_bits ^= u32::from(sign_mask);
        let mag = _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(v), abs_mask));
        if _mm512_cmp_ps_mask::<_CMP_LT_OQ>(mag, min2_vec) != 0 {
            let mut mags = [0.0f32; 16];
            _mm512_storeu_ps(&mut mags, mag);
            update_min2_f32_chunk(&mags, chunk_idx * 16, &mut state);
            min2_vec = _mm512_set1_ps(state.min2);
        }
    }
    hard_parity_min_f32_v3_tail(v_rest, h_rest, v_chunks.len() * 16, &mut state);
    finish_parity_min_f32(state)
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn hard_parity_min_f32_v4(
    _token: X64V4Token,
    llrs: &[f32],
    hard_out: &mut [u8],
) -> HardParityMinF32 {
    hard_parity_min_f32_v4_body(llrs, hard_out)
}

// ============================================================================
// `g_f32_exact` (`V1`, `V2`, `V3`, `V4`)
// ============================================================================

#[inline]
#[archmage::attune(v1, import_intrinsics)]
pub(super) fn g_f32_exact_v1_body(
    a: &[f32],
    b: &[f32],
    bits: &[u8],
    dst: &mut [f32],
) -> Result<(), usize> {
    let zero = _mm_setzero_ps();
    let zero_i = _mm_setzero_si128();
    let abs_mask = _mm_set1_epi32(0x7fff_ffff);
    let clamp_pos = _mm_set1_ps(EXACT_CLAMP);
    let clamp_neg = _mm_set1_ps(-EXACT_CLAMP);
    let (a_chunks, a_rest) = a.as_chunks::<4>();
    let (b_chunks, b_rest) = b.as_chunks::<4>();
    let (bit_chunks, bit_rest) = bits.as_chunks::<4>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<4>();
    for (idx, (((ac, bc), bitc), dc)) in a_chunks
        .iter()
        .zip(b_chunks)
        .zip(bit_chunks)
        .zip(d_chunks)
        .enumerate()
    {
        let av = _mm_loadu_ps(ac);
        let bv = _mm_loadu_ps(bc);
        let abs_a = _mm_castsi128_ps(_mm_and_si128(_mm_castps_si128(av), abs_mask));
        let abs_b = _mm_castsi128_ps(_mm_and_si128(_mm_castps_si128(bv), abs_mask));
        // Fall back to scalar only when any lane is non-finite, NaN, or exceeds ±1e6.
        let bad = _mm_or_ps(
            _mm_cmpgt_ps(abs_a, clamp_pos),
            _mm_cmpgt_ps(abs_b, clamp_pos),
        );
        let bad_ord = _mm_or_ps(
            bad,
            _mm_or_ps(_mm_cmpunord_ps(av, av), _mm_cmpunord_ps(bv, bv)),
        );
        if _mm_movemask_ps(bad_ord) != 0 {
            let base = idx * 4;
            return scalar::g_f32_exact(&a[base..], &b[base..], &bits[base..], &mut dst[base..])
                .map_err(|off| base + off);
        }
        let b_u8 = _mm_cvtsi32_si128(i32::from_le_bytes(*bitc));
        let b_i32 = _mm_unpacklo_epi16(_mm_unpacklo_epi8(b_u8, zero_i), zero_i);
        let sign = _mm_castsi128_ps(_mm_slli_epi32::<31>(b_i32));
        let a_signed = _mm_xor_ps(av, sign);
        let norm = _mm_add_ps(_mm_add_ps(bv, a_signed), zero);
        _mm_storeu_ps(dc, _mm_max_ps(_mm_min_ps(norm, clamp_pos), clamp_neg));
    }
    let base = a_chunks.len() * 4;
    scalar::g_f32_exact(a_rest, b_rest, bit_rest, d_rest).map_err(|off| base + off)
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn g_f32_exact_v1(
    _token: X64V1Token,
    a: &[f32],
    b: &[f32],
    bits: &[u8],
    dst: &mut [f32],
) -> Result<(), usize> {
    g_f32_exact_v1_body(a, b, bits, dst)
}

#[inline]
#[archmage::attune(v3, import_intrinsics)]
pub(super) fn g_f32_exact_v3_body(
    a: &[f32],
    b: &[f32],
    bits: &[u8],
    dst: &mut [f32],
) -> Result<(), usize> {
    if a.len() < 8 {
        return g_f32_exact_v1_body(a, b, bits, dst);
    }
    let zero = _mm256_setzero_ps();
    let abs_mask = _mm256_set1_epi32(0x7fff_ffff);
    let clamp_pos = _mm256_set1_ps(EXACT_CLAMP);
    let clamp_neg = _mm256_set1_ps(-EXACT_CLAMP);
    let (a_chunks, a_rest) = a.as_chunks::<8>();
    let (b_chunks, b_rest) = b.as_chunks::<8>();
    let (bit_chunks, bit_rest) = bits.as_chunks::<8>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<8>();
    for (idx, (((ac, bc), bitc), dc)) in a_chunks
        .iter()
        .zip(b_chunks)
        .zip(bit_chunks)
        .zip(d_chunks)
        .enumerate()
    {
        let av = _mm256_loadu_ps(ac);
        let bv = _mm256_loadu_ps(bc);
        let abs_a = _mm256_castsi256_ps(_mm256_and_si256(_mm256_castps_si256(av), abs_mask));
        let abs_b = _mm256_castsi256_ps(_mm256_and_si256(_mm256_castps_si256(bv), abs_mask));
        let bad = _mm256_or_ps(
            _mm256_cmp_ps::<_CMP_NLE_UQ>(abs_a, clamp_pos),
            _mm256_cmp_ps::<_CMP_NLE_UQ>(abs_b, clamp_pos),
        );
        if _mm256_movemask_ps(bad) != 0 {
            let base = idx * 8;
            return scalar::g_f32_exact(&a[base..], &b[base..], &bits[base..], &mut dst[base..])
                .map_err(|off| base + off);
        }
        let b_i32 = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(i64::from_le_bytes(*bitc)));
        let sign = _mm256_castsi256_ps(_mm256_slli_epi32::<31>(b_i32));
        let a_signed = _mm256_xor_ps(av, sign);
        let norm = _mm256_add_ps(_mm256_add_ps(bv, a_signed), zero);
        _mm256_storeu_ps(dc, _mm256_max_ps(_mm256_min_ps(norm, clamp_pos), clamp_neg));
    }
    let base = a_chunks.len() * 8;
    g_f32_exact_v1_body(a_rest, b_rest, bit_rest, d_rest).map_err(|off| base + off)
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn g_f32_exact_v3(
    _token: X64V3Token,
    a: &[f32],
    b: &[f32],
    bits: &[u8],
    dst: &mut [f32],
) -> Result<(), usize> {
    g_f32_exact_v3_body(a, b, bits, dst)
}

#[cfg(feature = "simd512")]
#[inline]
#[archmage::attune(v4, import_intrinsics)]
pub(super) fn g_f32_exact_v4_body(
    a: &[f32],
    b: &[f32],
    bits: &[u8],
    dst: &mut [f32],
) -> Result<(), usize> {
    if a.len() < 16 {
        return g_f32_exact_v3_body(a, b, bits, dst);
    }
    let zero = _mm512_setzero_ps();
    let abs_mask = _mm512_set1_epi32(0x7fff_ffff);
    let clamp_pos = _mm512_set1_ps(EXACT_CLAMP);
    let clamp_neg = _mm512_set1_ps(-EXACT_CLAMP);
    let (a_chunks, a_rest) = a.as_chunks::<16>();
    let (b_chunks, b_rest) = b.as_chunks::<16>();
    let (bit_chunks, bit_rest) = bits.as_chunks::<16>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<16>();
    for (idx, (((ac, bc), bitc), dc)) in a_chunks
        .iter()
        .zip(b_chunks)
        .zip(bit_chunks)
        .zip(d_chunks)
        .enumerate()
    {
        let av = _mm512_loadu_ps(ac);
        let bv = _mm512_loadu_ps(bc);
        let abs_a = _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(av), abs_mask));
        let abs_b = _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(bv), abs_mask));
        let bad = _mm512_cmp_ps_mask::<_CMP_NLE_UQ>(abs_a, clamp_pos)
            | _mm512_cmp_ps_mask::<_CMP_NLE_UQ>(abs_b, clamp_pos);
        if bad != 0 {
            let base = idx * 16;
            return scalar::g_f32_exact(&a[base..], &b[base..], &bits[base..], &mut dst[base..])
                .map_err(|off| base + off);
        }
        let b_i32 = _mm512_cvtepu8_epi32(_mm_loadu_si128(bitc));
        let sign = _mm512_slli_epi32::<31>(b_i32);
        let a_signed = _mm512_castsi512_ps(_mm512_xor_epi32(_mm512_castps_si512(av), sign));
        let norm = _mm512_add_ps(_mm512_add_ps(bv, a_signed), zero);
        _mm512_storeu_ps(dc, _mm512_max_ps(_mm512_min_ps(norm, clamp_pos), clamp_neg));
    }
    let base = a_chunks.len() * 16;
    g_f32_exact_v3_body(a_rest, b_rest, bit_rest, d_rest).map_err(|off| base + off)
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn g_f32_exact_v4(
    _token: X64V4Token,
    a: &[f32],
    b: &[f32],
    bits: &[u8],
    dst: &mut [f32],
) -> Result<(), usize> {
    g_f32_exact_v4_body(a, b, bits, dst)
}

// ============================================================================
// `f_exact_into` (`V3` 4x `f64`, `V4` 8x `f64`, exact Estrin match to `softmetric`)
// ============================================================================

#[inline]
#[archmage::attune(v3, import_intrinsics)]
fn softplus_neg_f64x4_v3(x_in: __m256d) -> __m256d {
    let cutoff = _mm256_set1_pd(80.0);
    let _zero = _mm256_setzero_pd();
    let one = _mm256_set1_pd(1.0);
    let neg_zero = _mm256_set1_pd(-0.0);
    let x = _mm256_min_pd(x_in, cutoff);
    let neg_x = _mm256_xor_pd(x, neg_zero);
    let scaled = _mm256_mul_pd(neg_x, _mm256_set1_pd(LOG2_E));
    let k_i32 = _mm256_cvttpd_epi32(_mm256_sub_pd(scaled, _mm256_set1_pd(0.5)));
    let k = _mm256_cvtepi32_pd(k_i32);
    let r = _mm256_sub_pd(
        _mm256_sub_pd(neg_x, _mm256_mul_pd(k, _mm256_set1_pd(LN2_HI))),
        _mm256_mul_pd(k, _mm256_set1_pd(LN2_LO)),
    );
    let r2 = _mm256_mul_pd(r, r);
    let r4 = _mm256_mul_pd(r2, r2);
    let r8 = _mm256_mul_pd(r4, r4);
    let p01 = _mm256_add_pd(one, r);
    let p23 = _mm256_add_pd(
        _mm256_set1_pd(0.5),
        _mm256_mul_pd(r, _mm256_set1_pd(1.0 / 6.0)),
    );
    let p45 = _mm256_add_pd(
        _mm256_set1_pd(1.0 / 24.0),
        _mm256_mul_pd(r, _mm256_set1_pd(1.0 / 120.0)),
    );
    let p67 = _mm256_add_pd(
        _mm256_set1_pd(1.0 / 720.0),
        _mm256_mul_pd(r, _mm256_set1_pd(1.0 / 5_040.0)),
    );
    let p89 = _mm256_add_pd(
        _mm256_set1_pd(1.0 / 40_320.0),
        _mm256_mul_pd(r, _mm256_set1_pd(1.0 / 362_880.0)),
    );
    let p10 = _mm256_set1_pd(1.0 / 3_628_800.0);
    let q03 = _mm256_add_pd(p01, _mm256_mul_pd(r2, p23));
    let q47 = _mm256_add_pd(p45, _mm256_mul_pd(r2, p67));
    let poly = _mm256_add_pd(
        _mm256_add_pd(q03, _mm256_mul_pd(r4, q47)),
        _mm256_mul_pd(r8, _mm256_add_pd(p89, _mm256_mul_pd(r2, p10))),
    );
    let exp_biased = _mm256_add_epi64(_mm256_cvtepi32_epi64(k_i32), _mm256_set1_epi64x(1023));
    let pow2 = _mm256_castsi256_pd(_mm256_slli_epi64::<52>(exp_biased));
    let e = _mm256_mul_pd(poly, pow2);

    let small_mask = _mm256_cmp_pd::<_CMP_LT_OQ>(e, _mm256_set1_pd(1.0e-4));
    let alt = _mm256_mul_pd(
        e,
        _mm256_sub_pd(
            one,
            _mm256_mul_pd(
                e,
                _mm256_sub_pd(
                    _mm256_set1_pd(0.5),
                    _mm256_mul_pd(
                        e,
                        _mm256_sub_pd(
                            _mm256_set1_pd(1.0 / 3.0),
                            _mm256_mul_pd(e, _mm256_set1_pd(0.25)),
                        ),
                    ),
                ),
            ),
        ),
    );

    let res = if _mm256_movemask_pd(small_mask) == 0xf {
        alt
    } else {
        // `e` lies in [0, 1], so `1.0 + e` lies in [1.0, 2.0].
        let one_plus_e = _mm256_add_pd(one, e);
        let ge_sqrt2 = _mm256_cmp_pd::<_CMP_GE_OQ>(one_plus_e, _mm256_set1_pd(SQRT_2));
        let mantissa = _mm256_blendv_pd(
            one_plus_e,
            _mm256_mul_pd(one_plus_e, _mm256_set1_pd(0.5)),
            ge_sqrt2,
        );
        let exp_ln2 = _mm256_and_pd(ge_sqrt2, _mm256_set1_pd(LN_2));
        let u = _mm256_div_pd(_mm256_sub_pd(mantissa, one), _mm256_add_pd(mantissa, one));
        let u2 = _mm256_mul_pd(u, u);
        let u4 = _mm256_mul_pd(u2, u2);
        let u8 = _mm256_mul_pd(u4, u4);
        let q0 = _mm256_add_pd(one, _mm256_mul_pd(u2, _mm256_set1_pd(1.0 / 3.0)));
        let q1 = _mm256_add_pd(
            _mm256_set1_pd(1.0 / 5.0),
            _mm256_mul_pd(u2, _mm256_set1_pd(1.0 / 7.0)),
        );
        let q2 = _mm256_add_pd(
            _mm256_set1_pd(1.0 / 9.0),
            _mm256_mul_pd(u2, _mm256_set1_pd(1.0 / 11.0)),
        );
        let q3 = _mm256_set1_pd(1.0 / 13.0);
        let series = _mm256_mul_pd(
            u,
            _mm256_add_pd(
                _mm256_add_pd(q0, _mm256_mul_pd(u4, q1)),
                _mm256_mul_pd(u8, _mm256_add_pd(q2, _mm256_mul_pd(u4, q3))),
            ),
        );
        let ln_val = _mm256_add_pd(_mm256_mul_pd(_mm256_set1_pd(2.0), series), exp_ln2);
        _mm256_blendv_pd(ln_val, alt, small_mask)
    };
    let ge_cutoff = _mm256_cmp_pd::<_CMP_GE_OQ>(x_in, cutoff);
    _mm256_andnot_pd(ge_cutoff, res)
}

#[inline]
#[archmage::attune(v3, import_intrinsics)]
pub(super) fn f_exact_into_v3_body(a: &[f32], b: &[f32], dst: &mut [f32]) {
    if a.len() < 4 {
        scalar::f_exact_into(a, b, dst);
        return;
    }
    let abs_mask_f = _mm_castsi128_ps(_mm_set1_epi32(0x7fff_ffff));
    let abs_mask_d = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7fff_ffff_ffff_ffff));
    let sign_mask_d = _mm256_castsi256_pd(_mm256_set1_epi64x(i64::MIN));
    let clamp_pos = _mm_set1_ps(EXACT_CLAMP);
    let zero_d = _mm256_setzero_pd();
    let zero_f = _mm_setzero_ps();
    let (a_chunks, a_rest) = a.as_chunks::<4>();
    let (b_chunks, b_rest) = b.as_chunks::<4>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<4>();
    for ((ac, bc), dc) in a_chunks.iter().zip(b_chunks).zip(d_chunks) {
        let av = _mm_loadu_ps(ac);
        let bv = _mm_loadu_ps(bc);
        let abs_af = _mm_and_ps(av, abs_mask_f);
        let abs_bf = _mm_and_ps(bv, abs_mask_f);
        let bad = _mm_or_ps(
            _mm_cmpgt_ps(abs_af, clamp_pos),
            _mm_cmpgt_ps(abs_bf, clamp_pos),
        );
        let bad_ord = _mm_or_ps(
            bad,
            _mm_or_ps(_mm_cmpunord_ps(av, av), _mm_cmpunord_ps(bv, bv)),
        );
        if _mm_movemask_ps(bad_ord) != 0 {
            scalar::f_exact_into(ac, bc, dc);
            continue;
        }
        let ad = _mm256_cvtps_pd(av);
        let bd = _mm256_cvtps_pd(bv);
        let neg = _mm256_and_pd(_mm256_xor_pd(ad, bd), sign_mask_d);
        let aa = _mm256_and_pd(ad, abs_mask_d);
        let ab = _mm256_and_pd(bd, abs_mask_d);
        let min_ab = _mm256_min_pd(aa, ab);
        let sum = _mm256_add_pd(aa, ab);
        let diff = _mm256_and_pd(_mm256_sub_pd(aa, ab), abs_mask_d);
        let sp_sum = softplus_neg_f64x4_v3(sum);
        let sp_diff = softplus_neg_f64x4_v3(diff);
        let mag = _mm256_max_pd(
            _mm256_sub_pd(_mm256_add_pd(min_ab, sp_sum), sp_diff),
            zero_d,
        );
        let out_f = _mm256_cvtpd_ps(_mm256_or_pd(mag, neg));
        let both_nz = _mm_and_ps(_mm_cmpneq_ps(abs_af, zero_f), _mm_cmpneq_ps(abs_bf, zero_f));
        let res_nz = _mm_cmpneq_ps(out_f, zero_f);
        _mm_storeu_ps(dc, _mm_and_ps(out_f, _mm_and_ps(both_nz, res_nz)));
    }
    scalar::f_exact_into(a_rest, b_rest, d_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn f_exact_into_v3(_token: X64V3Token, a: &[f32], b: &[f32], dst: &mut [f32]) {
    f_exact_into_v3_body(a, b, dst);
}

#[cfg(feature = "simd512")]
#[inline]
#[archmage::attune(v4, import_intrinsics)]
fn softplus_neg_f64x8_v4(x_in: __m512d) -> __m512d {
    let cutoff = _mm512_set1_pd(80.0);
    let one = _mm512_set1_pd(1.0);
    let neg_zero = _mm512_set1_epi64(i64::MIN);
    let x = _mm512_min_pd(x_in, cutoff);
    let neg_x = _mm512_castsi512_pd(_mm512_xor_epi64(_mm512_castpd_si512(x), neg_zero));
    let scaled = _mm512_mul_pd(neg_x, _mm512_set1_pd(LOG2_E));
    let k_i32 = _mm512_cvttpd_epi32(_mm512_sub_pd(scaled, _mm512_set1_pd(0.5)));
    let k = _mm512_cvtepi32_pd(k_i32);
    let r = _mm512_sub_pd(
        _mm512_sub_pd(neg_x, _mm512_mul_pd(k, _mm512_set1_pd(LN2_HI))),
        _mm512_mul_pd(k, _mm512_set1_pd(LN2_LO)),
    );
    let r2 = _mm512_mul_pd(r, r);
    let r4 = _mm512_mul_pd(r2, r2);
    let r8 = _mm512_mul_pd(r4, r4);
    let p01 = _mm512_add_pd(one, r);
    let p23 = _mm512_add_pd(
        _mm512_set1_pd(0.5),
        _mm512_mul_pd(r, _mm512_set1_pd(1.0 / 6.0)),
    );
    let p45 = _mm512_add_pd(
        _mm512_set1_pd(1.0 / 24.0),
        _mm512_mul_pd(r, _mm512_set1_pd(1.0 / 120.0)),
    );
    let p67 = _mm512_add_pd(
        _mm512_set1_pd(1.0 / 720.0),
        _mm512_mul_pd(r, _mm512_set1_pd(1.0 / 5_040.0)),
    );
    let p89 = _mm512_add_pd(
        _mm512_set1_pd(1.0 / 40_320.0),
        _mm512_mul_pd(r, _mm512_set1_pd(1.0 / 362_880.0)),
    );
    let p10 = _mm512_set1_pd(1.0 / 3_628_800.0);
    let q03 = _mm512_add_pd(p01, _mm512_mul_pd(r2, p23));
    let q47 = _mm512_add_pd(p45, _mm512_mul_pd(r2, p67));
    let poly = _mm512_add_pd(
        _mm512_add_pd(q03, _mm512_mul_pd(r4, q47)),
        _mm512_mul_pd(r8, _mm512_add_pd(p89, _mm512_mul_pd(r2, p10))),
    );
    let exp_biased = _mm512_add_epi64(_mm512_cvtepi32_epi64(k_i32), _mm512_set1_epi64(1023));
    let pow2 = _mm512_castsi512_pd(_mm512_slli_epi64::<52>(exp_biased));
    let e = _mm512_mul_pd(poly, pow2);

    let small_mask = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(e, _mm512_set1_pd(1.0e-4));
    let alt = _mm512_mul_pd(
        e,
        _mm512_sub_pd(
            one,
            _mm512_mul_pd(
                e,
                _mm512_sub_pd(
                    _mm512_set1_pd(0.5),
                    _mm512_mul_pd(
                        e,
                        _mm512_sub_pd(
                            _mm512_set1_pd(1.0 / 3.0),
                            _mm512_mul_pd(e, _mm512_set1_pd(0.25)),
                        ),
                    ),
                ),
            ),
        ),
    );
    let res = if small_mask == 0xff {
        alt
    } else {
        let one_plus_e = _mm512_add_pd(one, e);
        let ge_sqrt2 = _mm512_cmp_pd_mask::<_CMP_GE_OQ>(one_plus_e, _mm512_set1_pd(SQRT_2));
        let mantissa = _mm512_mask_mul_pd(one_plus_e, ge_sqrt2, one_plus_e, _mm512_set1_pd(0.5));
        let exp_ln2 = _mm512_maskz_mov_pd(ge_sqrt2, _mm512_set1_pd(LN_2));
        let u = _mm512_div_pd(_mm512_sub_pd(mantissa, one), _mm512_add_pd(mantissa, one));
        let u2 = _mm512_mul_pd(u, u);
        let u4 = _mm512_mul_pd(u2, u2);
        let u8 = _mm512_mul_pd(u4, u4);
        let q0 = _mm512_add_pd(one, _mm512_mul_pd(u2, _mm512_set1_pd(1.0 / 3.0)));
        let q1 = _mm512_add_pd(
            _mm512_set1_pd(1.0 / 5.0),
            _mm512_mul_pd(u2, _mm512_set1_pd(1.0 / 7.0)),
        );
        let q2 = _mm512_add_pd(
            _mm512_set1_pd(1.0 / 9.0),
            _mm512_mul_pd(u2, _mm512_set1_pd(1.0 / 11.0)),
        );
        let q3 = _mm512_set1_pd(1.0 / 13.0);
        let series = _mm512_mul_pd(
            u,
            _mm512_add_pd(
                _mm512_add_pd(q0, _mm512_mul_pd(u4, q1)),
                _mm512_mul_pd(u8, _mm512_add_pd(q2, _mm512_mul_pd(u4, q3))),
            ),
        );
        let ln_val = _mm512_add_pd(_mm512_mul_pd(_mm512_set1_pd(2.0), series), exp_ln2);
        _mm512_mask_blend_pd(small_mask, ln_val, alt)
    };
    let lt_cutoff = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(x_in, cutoff);
    _mm512_maskz_mov_pd(lt_cutoff, res)
}

#[cfg(feature = "simd512")]
#[inline]
#[archmage::attune(v4, import_intrinsics)]
pub(super) fn f_exact_into_v4_body(a: &[f32], b: &[f32], dst: &mut [f32]) {
    if a.len() < 8 {
        f_exact_into_v3_body(a, b, dst);
        return;
    }
    let abs_mask_f = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
    let abs_mask_d = _mm512_set1_epi64(0x7fff_ffff_ffff_ffff);
    let sign_mask_d = _mm512_set1_epi64(i64::MIN);
    let clamp_pos = _mm256_set1_ps(EXACT_CLAMP);
    let zero_d = _mm512_setzero_pd();
    let zero_f = _mm256_setzero_ps();
    let (a_chunks, a_rest) = a.as_chunks::<8>();
    let (b_chunks, b_rest) = b.as_chunks::<8>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<8>();
    for ((ac, bc), dc) in a_chunks.iter().zip(b_chunks).zip(d_chunks) {
        let av = _mm256_loadu_ps(ac);
        let bv = _mm256_loadu_ps(bc);
        let abs_af = _mm256_and_ps(av, abs_mask_f);
        let abs_bf = _mm256_and_ps(bv, abs_mask_f);
        let bad = _mm256_or_ps(
            _mm256_cmp_ps::<_CMP_NLE_UQ>(abs_af, clamp_pos),
            _mm256_cmp_ps::<_CMP_NLE_UQ>(abs_bf, clamp_pos),
        );
        if _mm256_movemask_ps(bad) != 0 {
            scalar::f_exact_into(ac, bc, dc);
            continue;
        }
        let ad = _mm512_cvtps_pd(av);
        let bd = _mm512_cvtps_pd(bv);
        let ai = _mm512_castpd_si512(ad);
        let bi = _mm512_castpd_si512(bd);
        let neg = _mm512_and_epi64(_mm512_xor_epi64(ai, bi), sign_mask_d);
        let aa = _mm512_castsi512_pd(_mm512_and_epi64(ai, abs_mask_d));
        let ab = _mm512_castsi512_pd(_mm512_and_epi64(bi, abs_mask_d));
        let min_ab = _mm512_min_pd(aa, ab);
        let sum = _mm512_add_pd(aa, ab);
        let diff = _mm512_castsi512_pd(_mm512_and_epi64(
            _mm512_castpd_si512(_mm512_sub_pd(aa, ab)),
            abs_mask_d,
        ));
        let sp_sum = softplus_neg_f64x8_v4(sum);
        let sp_diff = softplus_neg_f64x8_v4(diff);
        let mag = _mm512_max_pd(
            _mm512_sub_pd(_mm512_add_pd(min_ab, sp_sum), sp_diff),
            zero_d,
        );
        let out_f = _mm512_cvtpd_ps(_mm512_castsi512_pd(_mm512_or_epi64(
            _mm512_castpd_si512(mag),
            neg,
        )));
        let both_nz = _mm256_and_ps(
            _mm256_cmp_ps::<_CMP_NEQ_OQ>(abs_af, zero_f),
            _mm256_cmp_ps::<_CMP_NEQ_OQ>(abs_bf, zero_f),
        );
        let res_nz = _mm256_cmp_ps::<_CMP_NEQ_OQ>(out_f, zero_f);
        _mm256_storeu_ps(dc, _mm256_and_ps(out_f, _mm256_and_ps(both_nz, res_nz)));
    }
    f_exact_into_v3_body(a_rest, b_rest, d_rest);
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn f_exact_into_v4(_token: X64V4Token, a: &[f32], b: &[f32], dst: &mut [f32]) {
    f_exact_into_v4_body(a, b, dst);
}

// ============================================================================
// Widened `i16` internal kernels (`V1`, `V2`, `V3`, `V4`) for small-`N` `i8`
// ============================================================================

#[inline]
#[archmage::attune(v1, import_intrinsics)]
fn hsum_u64x2_ext(acc: __m128i) -> u64 {
    let hi = _mm_unpackhi_epi64(acc, acc);
    let sum = _mm_add_epi64(acc, hi);
    #[allow(clippy::cast_sign_loss)]
    {
        _mm_cvtsi128_si64(sum) as u64
    }
}

#[inline]
#[archmage::attune(v3, import_intrinsics)]
fn hsum_u64x4_ext(acc: __m256i) -> u64 {
    let sum128 = _mm_add_epi64(
        _mm256_castsi256_si128(acc),
        _mm256_extracti128_si256::<1>(acc),
    );
    hsum_u64x2_ext(sum128)
}

#[cfg(feature = "simd512")]
#[inline]
#[archmage::attune(v4, import_intrinsics)]
fn hsum_u64x8_ext(acc: __m512i) -> u64 {
    let sum256 = _mm256_add_epi64(
        _mm512_castsi512_si256(acc),
        _mm512_extracti64x4_epi64::<1>(acc),
    );
    hsum_u64x4_ext(sum256)
}

#[inline]
#[archmage::attune(v2, import_intrinsics)]
pub(super) fn f_min_sum_i16_v2_body(a: &[i16], b: &[i16], dst: &mut [i16]) {
    let (a_chunks, a_rest) = a.as_chunks::<8>();
    let (b_chunks, b_rest) = b.as_chunks::<8>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<8>();
    for ((ac, bc), dc) in a_chunks.iter().zip(b_chunks).zip(d_chunks) {
        let av = _mm_loadu_si128(ac);
        let bv = _mm_loadu_si128(bc);
        let m = _mm_min_epi16(_mm_abs_epi16(av), _mm_abs_epi16(bv));
        let s = _mm_srai_epi16::<15>(_mm_xor_si128(av, bv));
        _mm_storeu_si128(dc, _mm_sub_epi16(_mm_xor_si128(m, s), s));
    }
    scalar::f_min_sum_i16(a_rest, b_rest, d_rest);
}

#[inline]
#[archmage::attune(v2, import_intrinsics)]
pub(super) fn g_i16_finite_v2_body(a: &[i16], b: &[i16], bits: &[u8], dst: &mut [i16]) {
    let zero = _mm_setzero_si128();
    let one = _mm_set1_epi16(1);
    let (a_chunks, a_rest) = a.as_chunks::<8>();
    let (b_chunks, b_rest) = b.as_chunks::<8>();
    let (bit_chunks, bit_rest) = bits.as_chunks::<8>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<8>();
    for (((ac, bc), bitc), dc) in a_chunks.iter().zip(b_chunks).zip(bit_chunks).zip(d_chunks) {
        let b_u16 = _mm_and_si128(
            _mm_cvtepu8_epi16(_mm_cvtsi64_si128(i64::from_le_bytes(*bitc))),
            one,
        );
        let mask = _mm_sub_epi16(zero, b_u16);
        let av = _mm_loadu_si128(ac);
        let bv = _mm_loadu_si128(bc);
        let a_signed = _mm_sub_epi16(_mm_xor_si128(av, mask), mask);
        _mm_storeu_si128(dc, _mm_add_epi16(bv, a_signed));
    }
    scalar::g_i16_finite(a_rest, b_rest, bit_rest, d_rest);
}

#[inline]
#[archmage::attune(v1, import_intrinsics)]
pub(super) fn g_zero_i16_finite_v1_body(a: &[i16], b: &[i16], dst: &mut [i16]) {
    let (a_chunks, a_rest) = a.as_chunks::<8>();
    let (b_chunks, b_rest) = b.as_chunks::<8>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<8>();
    for ((ac, bc), dc) in a_chunks.iter().zip(b_chunks).zip(d_chunks) {
        _mm_storeu_si128(dc, _mm_add_epi16(_mm_loadu_si128(bc), _mm_loadu_si128(ac)));
    }
    scalar::g_zero_i16_finite(a_rest, b_rest, d_rest);
}

#[inline]
#[archmage::attune(v1, import_intrinsics)]
pub(super) fn g_neg_i16_finite_v1_body(a: &[i16], b: &[i16], dst: &mut [i16]) {
    let (a_chunks, a_rest) = a.as_chunks::<8>();
    let (b_chunks, b_rest) = b.as_chunks::<8>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<8>();
    for ((ac, bc), dc) in a_chunks.iter().zip(b_chunks).zip(d_chunks) {
        _mm_storeu_si128(dc, _mm_sub_epi16(_mm_loadu_si128(bc), _mm_loadu_si128(ac)));
    }
    scalar::g_rep_zero_i16_finite(a_rest, b_rest, 1, d_rest);
}

#[inline]
#[archmage::attune(v2, import_intrinsics)]
pub(super) fn rate0_cost_i16_finite_v2_body(llrs: &[i16], beta: &[u8]) -> u64 {
    let zero = _mm_setzero_si128();
    let one = _mm_set1_epi16(1);
    let mut sum_i32 = _mm_setzero_si128();
    let (v_chunks, v_rest) = llrs.as_chunks::<8>();
    let (b_chunks, b_rest) = beta.as_chunks::<8>();
    for (vc, bc) in v_chunks.iter().zip(b_chunks) {
        let v = _mm_loadu_si128(vc);
        let sa = _mm_srai_epi16::<15>(v);
        let abs_v = _mm_abs_epi16(v);
        let b_i16 = _mm_and_si128(
            _mm_cvtepu8_epi16(_mm_cvtsi64_si128(i64::from_le_bytes(*bc))),
            one,
        );
        let want = _mm_sub_epi16(zero, b_i16);
        let term = _mm_and_si128(abs_v, _mm_xor_si128(sa, want));
        // `madd_epi16(term, 1)` horizontally pairs adjacent u15 lanes safely into i32.
        sum_i32 = _mm_add_epi32(sum_i32, _mm_madd_epi16(term, one));
    }
    let lo = _mm_cvtepu32_epi64(sum_i32);
    let hi = _mm_cvtepu32_epi64(_mm_srli_si128::<8>(sum_i32));
    hsum_u64x2_ext(_mm_add_epi64(lo, hi)) + scalar::rate0_cost_i16_finite(v_rest, b_rest)
}

#[inline]
#[archmage::attune(v2, import_intrinsics)]
pub(super) fn rep_costs_i16_finite_v2_body_opt<const HAS_BETA0: bool>(
    llrs: &[i16],
    beta0: &[u8],
) -> (u64, u64) {
    let zero = _mm_setzero_si128();
    let one = _mm_set1_epi16(1);
    let mut acc0 = _mm_setzero_si128();
    let mut acc1 = _mm_setzero_si128();
    let (v_chunks, v_rest) = llrs.as_chunks::<8>();
    let (b_chunks, _) = beta0.as_chunks::<8>();
    for (chunk_idx, vc) in v_chunks.iter().enumerate() {
        let v = _mm_loadu_si128(vc);
        let sa = _mm_srai_epi16::<15>(v);
        let abs_v = _mm_abs_epi16(v);
        let disagree = if HAS_BETA0 {
            let b_i16 = _mm_and_si128(
                _mm_cvtepu8_epi16(_mm_cvtsi64_si128(i64::from_le_bytes(b_chunks[chunk_idx]))),
                one,
            );
            _mm_xor_si128(sa, _mm_sub_epi16(zero, b_i16))
        } else {
            sa
        };
        let term0 = _mm_and_si128(abs_v, disagree);
        let term1 = _mm_sub_epi16(abs_v, term0);
        acc0 = _mm_add_epi32(acc0, _mm_madd_epi16(term0, one));
        acc1 = _mm_add_epi32(acc1, _mm_madd_epi16(term1, one));
    }
    let s0 = hsum_u64x2_ext(_mm_add_epi64(
        _mm_cvtepu32_epi64(acc0),
        _mm_cvtepu32_epi64(_mm_srli_si128::<8>(acc0)),
    ));
    let s1 = hsum_u64x2_ext(_mm_add_epi64(
        _mm_cvtepu32_epi64(acc1),
        _mm_cvtepu32_epi64(_mm_srli_si128::<8>(acc1)),
    ));
    let (t0, t1) = if HAS_BETA0 {
        scalar::rep_costs_i16_finite(v_rest, &beta0[v_chunks.len() * 8..])
    } else {
        scalar::rep_costs_i16_zero_beta0(v_rest)
    };
    (s0 + t0, s1 + t1)
}

#[inline]
#[archmage::attune(v2, import_intrinsics)]
pub(super) fn rate0_zero_f_cost_and_g_zero_i16_v2_body(
    a: &[i16],
    b: &[i16],
    g_dst: &mut [i16],
) -> u64 {
    let one = _mm_set1_epi16(1);
    let mut acc = _mm_setzero_si128();
    let (a_chunks, a_rest) = a.as_chunks::<8>();
    let (b_chunks, b_rest) = b.as_chunks::<8>();
    let (g_chunks, g_rest) = g_dst.as_chunks_mut::<8>();
    for ((ac, bc), gc) in a_chunks.iter().zip(b_chunks).zip(g_chunks) {
        let av = _mm_loadu_si128(ac);
        let bv = _mm_loadu_si128(bc);
        _mm_storeu_si128(gc, _mm_add_epi16(bv, av));
        let m = _mm_min_epi16(_mm_abs_epi16(av), _mm_abs_epi16(bv));
        let diff = _mm_srai_epi16::<15>(_mm_xor_si128(av, bv));
        acc = _mm_add_epi32(acc, _mm_madd_epi16(_mm_and_si128(m, diff), one));
    }
    let s = hsum_u64x2_ext(_mm_add_epi64(
        _mm_cvtepu32_epi64(acc),
        _mm_cvtepu32_epi64(_mm_srli_si128::<8>(acc)),
    ));
    s + scalar::rate0_zero_f_cost_and_g_zero_i16(a_rest, b_rest, g_rest)
}

#[derive(Clone, Copy)]
struct ParityMinI16State {
    parity_bits: u32,
    min1: i16,
    min2: i16,
    index: usize,
}

#[inline]
fn update_min2_i16_chunk<const N: usize>(
    mags: &[i16; N],
    base: usize,
    state: &mut ParityMinI16State,
) {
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
fn hard_parity_min_i16_scalar_tail(
    llrs: &[i16],
    hard_out: &mut [u8],
    base: usize,
    state: &mut ParityMinI16State,
) {
    for (rel, (&v, h)) in llrs.iter().zip(hard_out.iter_mut()).enumerate() {
        let bit = u8::from(v < 0);
        *h = bit;
        state.parity_bits ^= u32::from(bit);
        let sa = v >> 15;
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
fn finish_parity_min_i16(state: ParityMinI16State) -> HardParityMinI16 {
    #[allow(clippy::cast_possible_truncation)]
    let parity = (state.parity_bits.count_ones() & 1) as u8;
    HardParityMinI16 {
        parity,
        min1: state.min1,
        min2: state.min2,
        index: state.index,
    }
}

#[inline]
#[archmage::attune(v2, import_intrinsics)]
pub(super) fn hard_parity_min_i16_v2_tail(
    llrs: &[i16],
    hard_out: &mut [u8],
    base_offset: usize,
    state: &mut ParityMinI16State,
) {
    let zero = _mm_setzero_si128();
    let one = _mm_set1_epi8(1);
    let mut min2_vec = _mm_set1_epi16(state.min2);
    let (v_chunks, v_rest) = llrs.as_chunks::<8>();
    let (h_chunks, h_rest) = hard_out.as_chunks_mut::<8>();
    for (chunk_idx, (vc, hc)) in v_chunks.iter().zip(h_chunks).enumerate() {
        let v = _mm_loadu_si128(vc);
        let neg_mask = _mm_cmplt_epi16(v, zero);
        #[allow(clippy::cast_sign_loss)]
        let bit_mask = (_mm_movemask_epi8(_mm_packs_epi16(neg_mask, zero)) as u32) & 0xff;
        let bytes = _mm_and_si128(_mm_packs_epi16(neg_mask, zero), one);
        #[allow(clippy::cast_sign_loss)]
        {
            *hc = (_mm_cvtsi128_si64(bytes) as u64).to_le_bytes();
        }
        state.parity_bits ^= bit_mask;
        let mag = _mm_abs_epi16(v);
        if _mm_movemask_epi8(_mm_cmpgt_epi16(min2_vec, mag)) != 0 {
            let mut mags = [0i16; 8];
            _mm_storeu_si128(&mut mags, mag);
            update_min2_i16_chunk(&mags, base_offset + chunk_idx * 8, state);
            min2_vec = _mm_set1_epi16(state.min2);
        }
    }
    hard_parity_min_i16_scalar_tail(v_rest, h_rest, base_offset + v_chunks.len() * 8, state);
}

#[inline]
#[archmage::attune(v2, import_intrinsics)]
pub(super) fn hard_parity_min_i16_v2_body(llrs: &[i16], hard_out: &mut [u8]) -> HardParityMinI16 {
    let mut state = ParityMinI16State {
        parity_bits: 0,
        min1: i16::MAX,
        min2: i16::MAX,
        index: 0,
    };
    hard_parity_min_i16_v2_tail(llrs, hard_out, 0, &mut state);
    finish_parity_min_i16(state)
}

#[inline]
#[archmage::attune(v2, import_intrinsics)]
pub(super) fn extract_top_i16_v2_tail(
    llrs: &[i16],
    hard_out: &mut [u8],
    base_offset: usize,
    r: usize,
    top: &mut [u64; MAX_TOP_R],
    max_key: &mut u32,
    parity_bits: &mut u32,
) {
    let zero = _mm_setzero_si128();
    let one = _mm_set1_epi8(1);
    #[allow(clippy::cast_possible_truncation)]
    let mut max_key_vec = _mm_set1_epi16((*max_key).min(i16::MAX as u32) as i16);
    let (v_chunks, v_rest) = llrs.as_chunks::<8>();
    let (h_chunks, h_rest) = hard_out.as_chunks_mut::<8>();
    for (chunk_idx, (vc, hc)) in v_chunks.iter().zip(h_chunks).enumerate() {
        let v = _mm_loadu_si128(vc);
        let neg_mask = _mm_cmplt_epi16(v, zero);
        let packed_neg = _mm_packs_epi16(neg_mask, zero);
        #[allow(clippy::cast_sign_loss)]
        let bit_mask = (_mm_movemask_epi8(packed_neg) as u32) & 0xff;
        #[allow(clippy::cast_sign_loss)]
        {
            *hc = (_mm_cvtsi128_si64(_mm_and_si128(packed_neg, one)) as u64).to_le_bytes();
        }
        *parity_bits ^= bit_mask;
        let mag = _mm_abs_epi16(v);
        #[allow(clippy::cast_sign_loss)]
        let mut hit_mask =
            (_mm_movemask_epi8(_mm_packs_epi16(_mm_cmpgt_epi16(max_key_vec, mag), zero)) as u32)
                & 0xff;
        if hit_mask != 0 {
            let mut mags = [0i16; 8];
            _mm_storeu_si128(&mut mags, mag);
            let base = base_offset + chunk_idx * 8;
            while hit_mask != 0 {
                let lane = hit_mask.trailing_zeros() as usize;
                hit_mask &= hit_mask - 1;
                #[allow(clippy::cast_sign_loss)]
                let key = u32::from(mags[lane] as u16);
                if key < *max_key {
                    scalar::insert_top_u64(
                        &mut top[..r],
                        (u64::from(key) << 32) | ((base + lane) as u64),
                    );
                    *max_key = (top[r - 1] >> 32) as u32;
                }
            }
            #[allow(clippy::cast_possible_truncation)]
            let max_i16 = (*max_key).min(i16::MAX as u32) as i16;
            max_key_vec = _mm_set1_epi16(max_i16);
        }
    }
    scalar::extract_top_i16_scalar_tail(
        v_rest,
        h_rest,
        base_offset + v_chunks.len() * 8,
        r,
        top,
        max_key,
        parity_bits,
    );
}

// ============================================================================
// V3 (AVX2, 16x `i16`)
// ============================================================================

#[inline]
#[archmage::attune(v3, import_intrinsics)]
pub(super) fn f_min_sum_i16_v3_body(a: &[i16], b: &[i16], dst: &mut [i16]) {
    if a.len() < 16 {
        f_min_sum_i16_v2_body(a, b, dst);
        return;
    }
    let (a_chunks, a_rest) = a.as_chunks::<16>();
    let (b_chunks, b_rest) = b.as_chunks::<16>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<16>();
    for ((ac, bc), dc) in a_chunks.iter().zip(b_chunks).zip(d_chunks) {
        let av = _mm256_loadu_si256(ac);
        let bv = _mm256_loadu_si256(bc);
        let m = _mm256_min_epi16(_mm256_abs_epi16(av), _mm256_abs_epi16(bv));
        let s = _mm256_srai_epi16::<15>(_mm256_xor_si256(av, bv));
        _mm256_storeu_si256(dc, _mm256_sub_epi16(_mm256_xor_si256(m, s), s));
    }
    f_min_sum_i16_v2_body(a_rest, b_rest, d_rest);
}

#[inline]
#[archmage::attune(v3, import_intrinsics)]
pub(super) fn g_i16_finite_v3_body(a: &[i16], b: &[i16], bits: &[u8], dst: &mut [i16]) {
    if a.len() < 16 {
        g_i16_finite_v2_body(a, b, bits, dst);
        return;
    }
    let zero = _mm256_setzero_si256();
    let one = _mm256_set1_epi16(1);
    let (a_chunks, a_rest) = a.as_chunks::<16>();
    let (b_chunks, b_rest) = b.as_chunks::<16>();
    let (bit_chunks, bit_rest) = bits.as_chunks::<16>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<16>();
    for (((ac, bc), bitc), dc) in a_chunks.iter().zip(b_chunks).zip(bit_chunks).zip(d_chunks) {
        let b_i16 = _mm256_and_si256(_mm256_cvtepu8_epi16(_mm_loadu_si128(bitc)), one);
        let mask = _mm256_sub_epi16(zero, b_i16);
        let av = _mm256_loadu_si256(ac);
        let bv = _mm256_loadu_si256(bc);
        let a_signed = _mm256_sub_epi16(_mm256_xor_si256(av, mask), mask);
        _mm256_storeu_si256(dc, _mm256_add_epi16(bv, a_signed));
    }
    g_i16_finite_v2_body(a_rest, b_rest, bit_rest, d_rest);
}

#[inline]
#[archmage::attune(v3, import_intrinsics)]
pub(super) fn g_zero_i16_finite_v3_body(a: &[i16], b: &[i16], dst: &mut [i16]) {
    if a.len() < 16 {
        g_zero_i16_finite_v1_body(a, b, dst);
        return;
    }
    let (a_chunks, a_rest) = a.as_chunks::<16>();
    let (b_chunks, b_rest) = b.as_chunks::<16>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<16>();
    for ((ac, bc), dc) in a_chunks.iter().zip(b_chunks).zip(d_chunks) {
        _mm256_storeu_si256(
            dc,
            _mm256_add_epi16(_mm256_loadu_si256(bc), _mm256_loadu_si256(ac)),
        );
    }
    g_zero_i16_finite_v1_body(a_rest, b_rest, d_rest);
}

#[inline]
#[archmage::attune(v3, import_intrinsics)]
pub(super) fn g_neg_i16_finite_v3_body(a: &[i16], b: &[i16], dst: &mut [i16]) {
    if a.len() < 16 {
        g_neg_i16_finite_v1_body(a, b, dst);
        return;
    }
    let (a_chunks, a_rest) = a.as_chunks::<16>();
    let (b_chunks, b_rest) = b.as_chunks::<16>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<16>();
    for ((ac, bc), dc) in a_chunks.iter().zip(b_chunks).zip(d_chunks) {
        _mm256_storeu_si256(
            dc,
            _mm256_sub_epi16(_mm256_loadu_si256(bc), _mm256_loadu_si256(ac)),
        );
    }
    g_neg_i16_finite_v1_body(a_rest, b_rest, d_rest);
}

#[inline]
#[archmage::attune(v3, import_intrinsics)]
pub(super) fn rate0_cost_i16_finite_v3_body(llrs: &[i16], beta: &[u8]) -> u64 {
    if llrs.len() < 16 {
        return rate0_cost_i16_finite_v2_body(llrs, beta);
    }
    let zero = _mm256_setzero_si256();
    let one = _mm256_set1_epi16(1);
    let mut sum_i32 = _mm256_setzero_si256();
    let (v_chunks, v_rest) = llrs.as_chunks::<16>();
    let (b_chunks, b_rest) = beta.as_chunks::<16>();
    for (vc, bc) in v_chunks.iter().zip(b_chunks) {
        let v = _mm256_loadu_si256(vc);
        let sa = _mm256_srai_epi16::<15>(v);
        let abs_v = _mm256_abs_epi16(v);
        let b_i16 = _mm256_and_si256(_mm256_cvtepu8_epi16(_mm_loadu_si128(bc)), one);
        let want = _mm256_sub_epi16(zero, b_i16);
        let term = _mm256_and_si256(abs_v, _mm256_xor_si256(sa, want));
        sum_i32 = _mm256_add_epi32(sum_i32, _mm256_madd_epi16(term, one));
    }
    let lo = _mm256_cvtepu32_epi64(_mm256_castsi256_si128(sum_i32));
    let hi = _mm256_cvtepu32_epi64(_mm256_extracti128_si256::<1>(sum_i32));
    hsum_u64x4_ext(_mm256_add_epi64(lo, hi)) + rate0_cost_i16_finite_v2_body(v_rest, b_rest)
}

#[inline]
#[archmage::attune(v3, import_intrinsics)]
pub(super) fn rep_costs_i16_finite_v3_body_opt<const HAS_BETA0: bool>(
    llrs: &[i16],
    beta0: &[u8],
) -> (u64, u64) {
    if llrs.len() < 16 {
        return rep_costs_i16_finite_v2_body_opt::<HAS_BETA0>(llrs, beta0);
    }
    let zero = _mm256_setzero_si256();
    let one = _mm256_set1_epi16(1);
    let mut acc0 = _mm256_setzero_si256();
    let mut acc1 = _mm256_setzero_si256();
    let (v_chunks, v_rest) = llrs.as_chunks::<16>();
    let (b_chunks, _) = beta0.as_chunks::<16>();
    for (chunk_idx, vc) in v_chunks.iter().enumerate() {
        let v = _mm256_loadu_si256(vc);
        let sa = _mm256_srai_epi16::<15>(v);
        let abs_v = _mm256_abs_epi16(v);
        let disagree = if HAS_BETA0 {
            let b_i16 = _mm256_and_si256(
                _mm256_cvtepu8_epi16(_mm_loadu_si128(&b_chunks[chunk_idx])),
                one,
            );
            _mm256_xor_si256(sa, _mm256_sub_epi16(zero, b_i16))
        } else {
            sa
        };
        let term0 = _mm256_and_si256(abs_v, disagree);
        let term1 = _mm256_sub_epi16(abs_v, term0);
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(term0, one));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(term1, one));
    }
    let s0 = hsum_u64x4_ext(_mm256_add_epi64(
        _mm256_cvtepu32_epi64(_mm256_castsi256_si128(acc0)),
        _mm256_cvtepu32_epi64(_mm256_extracti128_si256::<1>(acc0)),
    ));
    let s1 = hsum_u64x4_ext(_mm256_add_epi64(
        _mm256_cvtepu32_epi64(_mm256_castsi256_si128(acc1)),
        _mm256_cvtepu32_epi64(_mm256_extracti128_si256::<1>(acc1)),
    ));
    let b_rest: &[u8] = if HAS_BETA0 {
        &beta0[v_chunks.len() * 16..]
    } else {
        &[]
    };
    let (t0, t1) = rep_costs_i16_finite_v2_body_opt::<HAS_BETA0>(v_rest, b_rest);
    (s0 + t0, s1 + t1)
}

#[inline]
#[archmage::attune(v3, import_intrinsics)]
pub(super) fn rate0_zero_f_cost_and_g_zero_i16_v3_body(
    a: &[i16],
    b: &[i16],
    g_dst: &mut [i16],
) -> u64 {
    if a.len() < 16 {
        return rate0_zero_f_cost_and_g_zero_i16_v2_body(a, b, g_dst);
    }
    let one = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_si256();
    let (a_chunks, a_rest) = a.as_chunks::<16>();
    let (b_chunks, b_rest) = b.as_chunks::<16>();
    let (g_chunks, g_rest) = g_dst.as_chunks_mut::<16>();
    for ((ac, bc), gc) in a_chunks.iter().zip(b_chunks).zip(g_chunks) {
        let av = _mm256_loadu_si256(ac);
        let bv = _mm256_loadu_si256(bc);
        _mm256_storeu_si256(gc, _mm256_add_epi16(bv, av));
        let m = _mm256_min_epi16(_mm256_abs_epi16(av), _mm256_abs_epi16(bv));
        let diff = _mm256_srai_epi16::<15>(_mm256_xor_si256(av, bv));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_and_si256(m, diff), one));
    }
    let s = hsum_u64x4_ext(_mm256_add_epi64(
        _mm256_cvtepu32_epi64(_mm256_castsi256_si128(acc)),
        _mm256_cvtepu32_epi64(_mm256_extracti128_si256::<1>(acc)),
    ));
    s + rate0_zero_f_cost_and_g_zero_i16_v2_body(a_rest, b_rest, g_rest)
}

#[inline]
#[archmage::attune(v3, import_intrinsics)]
pub(super) fn hard_parity_min_i16_v3_tail(
    llrs: &[i16],
    hard_out: &mut [u8],
    base_offset: usize,
    state: &mut ParityMinI16State,
) {
    let zero = _mm256_setzero_si256();
    let one = _mm_set1_epi8(1);
    let mut min2_vec = _mm256_set1_epi16(state.min2);
    let (v_chunks, v_rest) = llrs.as_chunks::<16>();
    let (h_chunks, h_rest) = hard_out.as_chunks_mut::<16>();
    for (chunk_idx, (vc, hc)) in v_chunks.iter().zip(h_chunks).enumerate() {
        let v = _mm256_loadu_si256(vc);
        let neg_mask = _mm256_cmpgt_epi16(zero, v);
        // `packs_epi16` works per 128-bit lane; permute to contiguous 16 bytes.
        let lo_neg = _mm256_castsi256_si128(neg_mask);
        let hi_neg = _mm256_extracti128_si256::<1>(neg_mask);
        let packed = _mm_packs_epi16(lo_neg, hi_neg);
        #[allow(clippy::cast_sign_loss)]
        let bit_mask = (_mm_movemask_epi8(packed) as u32) & 0xffff;
        _mm_storeu_si128(hc, _mm_and_si128(packed, one));
        state.parity_bits ^= bit_mask;
        let mag = _mm256_abs_epi16(v);
        if _mm256_movemask_epi8(_mm256_cmpgt_epi16(min2_vec, mag)) != 0 {
            let mut mags = [0i16; 16];
            _mm256_storeu_si256(&mut mags, mag);
            update_min2_i16_chunk(&mags, base_offset + chunk_idx * 16, state);
            min2_vec = _mm256_set1_epi16(state.min2);
        }
    }
    hard_parity_min_i16_v2_tail(v_rest, h_rest, base_offset + v_chunks.len() * 16, state);
}

#[inline]
#[archmage::attune(v3, import_intrinsics)]
pub(super) fn hard_parity_min_i16_v3_body(llrs: &[i16], hard_out: &mut [u8]) -> HardParityMinI16 {
    if llrs.len() < 16 {
        return hard_parity_min_i16_v2_body(llrs, hard_out);
    }
    let mut state = ParityMinI16State {
        parity_bits: 0,
        min1: i16::MAX,
        min2: i16::MAX,
        index: 0,
    };
    hard_parity_min_i16_v3_tail(llrs, hard_out, 0, &mut state);
    finish_parity_min_i16(state)
}

#[inline]
#[archmage::attune(v3, import_intrinsics)]
pub(super) fn extract_top_i16_v3_tail(
    llrs: &[i16],
    hard_out: &mut [u8],
    base_offset: usize,
    r: usize,
    top: &mut [u64; MAX_TOP_R],
    max_key: &mut u32,
    parity_bits: &mut u32,
) {
    let zero = _mm256_setzero_si256();
    let one = _mm_set1_epi8(1);
    #[allow(clippy::cast_possible_truncation)]
    let mut max_key_vec = _mm256_set1_epi16((*max_key).min(i16::MAX as u32) as i16);
    let (v_chunks, v_rest) = llrs.as_chunks::<16>();
    let (h_chunks, h_rest) = hard_out.as_chunks_mut::<16>();
    for (chunk_idx, (vc, hc)) in v_chunks.iter().zip(h_chunks).enumerate() {
        let v = _mm256_loadu_si256(vc);
        let neg_mask = _mm256_cmpgt_epi16(zero, v);
        let packed_neg = _mm_packs_epi16(
            _mm256_castsi256_si128(neg_mask),
            _mm256_extracti128_si256::<1>(neg_mask),
        );
        #[allow(clippy::cast_sign_loss)]
        let bit_mask = (_mm_movemask_epi8(packed_neg) as u32) & 0xffff;
        _mm_storeu_si128(hc, _mm_and_si128(packed_neg, one));
        *parity_bits ^= bit_mask;
        let mag = _mm256_abs_epi16(v);
        let cmp = _mm256_cmpgt_epi16(max_key_vec, mag);
        let packed_cmp = _mm_packs_epi16(
            _mm256_castsi256_si128(cmp),
            _mm256_extracti128_si256::<1>(cmp),
        );
        #[allow(clippy::cast_sign_loss)]
        let mut hit_mask = (_mm_movemask_epi8(packed_cmp) as u32) & 0xffff;
        if hit_mask != 0 {
            let mut mags = [0i16; 16];
            _mm256_storeu_si256(&mut mags, mag);
            let base = base_offset + chunk_idx * 16;
            while hit_mask != 0 {
                let lane = hit_mask.trailing_zeros() as usize;
                hit_mask &= hit_mask - 1;
                #[allow(clippy::cast_sign_loss)]
                let key = u32::from(mags[lane] as u16);
                if key < *max_key {
                    scalar::insert_top_u64(
                        &mut top[..r],
                        (u64::from(key) << 32) | ((base + lane) as u64),
                    );
                    *max_key = (top[r - 1] >> 32) as u32;
                }
            }
            #[allow(clippy::cast_possible_truncation)]
            let max_i16 = (*max_key).min(i16::MAX as u32) as i16;
            max_key_vec = _mm256_set1_epi16(max_i16);
        }
    }
    extract_top_i16_v2_tail(
        v_rest,
        h_rest,
        base_offset + v_chunks.len() * 16,
        r,
        top,
        max_key,
        parity_bits,
    );
}

// ============================================================================
// V4 (AVX-512F/BW/VL, 32x `i16`, guarded `< 32` -> V3)
// ============================================================================

#[cfg(feature = "simd512")]
#[inline]
#[archmage::attune(v4, import_intrinsics)]
pub(super) fn f_min_sum_i16_v4_body(a: &[i16], b: &[i16], dst: &mut [i16]) {
    if a.len() < 32 {
        f_min_sum_i16_v3_body(a, b, dst);
        return;
    }
    let (a_chunks, a_rest) = a.as_chunks::<32>();
    let (b_chunks, b_rest) = b.as_chunks::<32>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<32>();
    for ((ac, bc), dc) in a_chunks.iter().zip(b_chunks).zip(d_chunks) {
        let av = _mm512_loadu_epi16(ac);
        let bv = _mm512_loadu_epi16(bc);
        let m = _mm512_min_epi16(_mm512_abs_epi16(av), _mm512_abs_epi16(bv));
        let s = _mm512_srai_epi16::<15>(_mm512_xor_si512(av, bv));
        _mm512_storeu_epi16(dc, _mm512_sub_epi16(_mm512_xor_si512(m, s), s));
    }
    f_min_sum_i16_v3_body(a_rest, b_rest, d_rest);
}

#[cfg(feature = "simd512")]
#[inline]
#[archmage::attune(v4, import_intrinsics)]
pub(super) fn g_i16_finite_v4_body(a: &[i16], b: &[i16], bits: &[u8], dst: &mut [i16]) {
    if a.len() < 32 {
        g_i16_finite_v3_body(a, b, bits, dst);
        return;
    }
    let zero = _mm512_setzero_si512();
    let one = _mm512_set1_epi16(1);
    let (a_chunks, a_rest) = a.as_chunks::<32>();
    let (b_chunks, b_rest) = b.as_chunks::<32>();
    let (bit_chunks, bit_rest) = bits.as_chunks::<32>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<32>();
    for (((ac, bc), bitc), dc) in a_chunks.iter().zip(b_chunks).zip(bit_chunks).zip(d_chunks) {
        let b_i16 = _mm512_and_si512(_mm512_cvtepu8_epi16(_mm256_loadu_si256(bitc)), one);
        let mask = _mm512_sub_epi16(zero, b_i16);
        let av = _mm512_loadu_epi16(ac);
        let bv = _mm512_loadu_epi16(bc);
        let a_signed = _mm512_sub_epi16(_mm512_xor_si512(av, mask), mask);
        _mm512_storeu_epi16(dc, _mm512_add_epi16(bv, a_signed));
    }
    g_i16_finite_v3_body(a_rest, b_rest, bit_rest, d_rest);
}

#[cfg(feature = "simd512")]
#[inline]
#[archmage::attune(v4, import_intrinsics)]
pub(super) fn g_zero_i16_finite_v4_body(a: &[i16], b: &[i16], dst: &mut [i16]) {
    if a.len() < 32 {
        g_zero_i16_finite_v3_body(a, b, dst);
        return;
    }
    let (a_chunks, a_rest) = a.as_chunks::<32>();
    let (b_chunks, b_rest) = b.as_chunks::<32>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<32>();
    for ((ac, bc), dc) in a_chunks.iter().zip(b_chunks).zip(d_chunks) {
        _mm512_storeu_epi16(
            dc,
            _mm512_add_epi16(_mm512_loadu_epi16(bc), _mm512_loadu_epi16(ac)),
        );
    }
    g_zero_i16_finite_v3_body(a_rest, b_rest, d_rest);
}

#[cfg(feature = "simd512")]
#[inline]
#[archmage::attune(v4, import_intrinsics)]
pub(super) fn g_neg_i16_finite_v4_body(a: &[i16], b: &[i16], dst: &mut [i16]) {
    if a.len() < 32 {
        g_neg_i16_finite_v3_body(a, b, dst);
        return;
    }
    let (a_chunks, a_rest) = a.as_chunks::<32>();
    let (b_chunks, b_rest) = b.as_chunks::<32>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<32>();
    for ((ac, bc), dc) in a_chunks.iter().zip(b_chunks).zip(d_chunks) {
        _mm512_storeu_epi16(
            dc,
            _mm512_sub_epi16(_mm512_loadu_epi16(bc), _mm512_loadu_epi16(ac)),
        );
    }
    g_neg_i16_finite_v3_body(a_rest, b_rest, d_rest);
}

#[cfg(feature = "simd512")]
#[inline]
#[archmage::attune(v4, import_intrinsics)]
pub(super) fn rate0_cost_i16_finite_v4_body(llrs: &[i16], beta: &[u8]) -> u64 {
    if llrs.len() < 32 {
        return rate0_cost_i16_finite_v3_body(llrs, beta);
    }
    let zero = _mm512_setzero_si512();
    let one = _mm512_set1_epi16(1);
    let mut sum_i32 = _mm512_setzero_si512();
    let (v_chunks, v_rest) = llrs.as_chunks::<32>();
    let (b_chunks, b_rest) = beta.as_chunks::<32>();
    for (vc, bc) in v_chunks.iter().zip(b_chunks) {
        let v = _mm512_loadu_epi16(vc);
        let sa = _mm512_srai_epi16::<15>(v);
        let abs_v = _mm512_abs_epi16(v);
        let b_i16 = _mm512_and_si512(_mm512_cvtepu8_epi16(_mm256_loadu_si256(bc)), one);
        let want = _mm512_sub_epi16(zero, b_i16);
        let term = _mm512_and_si512(abs_v, _mm512_xor_si512(sa, want));
        sum_i32 = _mm512_add_epi32(sum_i32, _mm512_madd_epi16(term, one));
    }
    let lo = _mm512_cvtepu32_epi64(_mm512_castsi512_si256(sum_i32));
    let hi = _mm512_cvtepu32_epi64(_mm512_extracti64x4_epi64::<1>(sum_i32));
    hsum_u64x8_ext(_mm512_add_epi64(lo, hi)) + rate0_cost_i16_finite_v3_body(v_rest, b_rest)
}

#[cfg(feature = "simd512")]
#[inline]
#[archmage::attune(v4, import_intrinsics)]
pub(super) fn rep_costs_i16_finite_v4_body_opt<const HAS_BETA0: bool>(
    llrs: &[i16],
    beta0: &[u8],
) -> (u64, u64) {
    if llrs.len() < 32 {
        return rep_costs_i16_finite_v3_body_opt::<HAS_BETA0>(llrs, beta0);
    }
    let zero = _mm512_setzero_si512();
    let one = _mm512_set1_epi16(1);
    let mut acc0 = _mm512_setzero_si512();
    let mut acc1 = _mm512_setzero_si512();
    let (v_chunks, v_rest) = llrs.as_chunks::<32>();
    let (b_chunks, _) = beta0.as_chunks::<32>();
    for (chunk_idx, vc) in v_chunks.iter().enumerate() {
        let v = _mm512_loadu_epi16(vc);
        let sa = _mm512_srai_epi16::<15>(v);
        let abs_v = _mm512_abs_epi16(v);
        let disagree = if HAS_BETA0 {
            let b_i16 = _mm512_and_si512(
                _mm512_cvtepu8_epi16(_mm256_loadu_si256(&b_chunks[chunk_idx])),
                one,
            );
            _mm512_xor_si512(sa, _mm512_sub_epi16(zero, b_i16))
        } else {
            sa
        };
        let term0 = _mm512_and_si512(abs_v, disagree);
        let term1 = _mm512_sub_epi16(abs_v, term0);
        acc0 = _mm512_add_epi32(acc0, _mm512_madd_epi16(term0, one));
        acc1 = _mm512_add_epi32(acc1, _mm512_madd_epi16(term1, one));
    }
    let s0 = hsum_u64x8_ext(_mm512_add_epi64(
        _mm512_cvtepu32_epi64(_mm512_castsi512_si256(acc0)),
        _mm512_cvtepu32_epi64(_mm512_extracti64x4_epi64::<1>(acc0)),
    ));
    let s1 = hsum_u64x8_ext(_mm512_add_epi64(
        _mm512_cvtepu32_epi64(_mm512_castsi512_si256(acc1)),
        _mm512_cvtepu32_epi64(_mm512_extracti64x4_epi64::<1>(acc1)),
    ));
    let b_rest: &[u8] = if HAS_BETA0 {
        &beta0[v_chunks.len() * 32..]
    } else {
        &[]
    };
    let (t0, t1) = rep_costs_i16_finite_v3_body_opt::<HAS_BETA0>(v_rest, b_rest);
    (s0 + t0, s1 + t1)
}

#[cfg(feature = "simd512")]
#[inline]
#[archmage::attune(v4, import_intrinsics)]
pub(super) fn rate0_zero_f_cost_and_g_zero_i16_v4_body(
    a: &[i16],
    b: &[i16],
    g_dst: &mut [i16],
) -> u64 {
    if a.len() < 32 {
        return rate0_zero_f_cost_and_g_zero_i16_v3_body(a, b, g_dst);
    }
    let one = _mm512_set1_epi16(1);
    let mut acc = _mm512_setzero_si512();
    let (a_chunks, a_rest) = a.as_chunks::<32>();
    let (b_chunks, b_rest) = b.as_chunks::<32>();
    let (g_chunks, g_rest) = g_dst.as_chunks_mut::<32>();
    for ((ac, bc), gc) in a_chunks.iter().zip(b_chunks).zip(g_chunks) {
        let av = _mm512_loadu_epi16(ac);
        let bv = _mm512_loadu_epi16(bc);
        _mm512_storeu_epi16(gc, _mm512_add_epi16(bv, av));
        let m = _mm512_min_epi16(_mm512_abs_epi16(av), _mm512_abs_epi16(bv));
        let diff = _mm512_srai_epi16::<15>(_mm512_xor_si512(av, bv));
        acc = _mm512_add_epi32(acc, _mm512_madd_epi16(_mm512_and_si512(m, diff), one));
    }
    let s = hsum_u64x8_ext(_mm512_add_epi64(
        _mm512_cvtepu32_epi64(_mm512_castsi512_si256(acc)),
        _mm512_cvtepu32_epi64(_mm512_extracti64x4_epi64::<1>(acc)),
    ));
    s + rate0_zero_f_cost_and_g_zero_i16_v3_body(a_rest, b_rest, g_rest)
}

#[cfg(feature = "simd512")]
#[inline]
#[archmage::attune(v4, import_intrinsics)]
pub(super) fn hard_parity_min_i16_v4_body(llrs: &[i16], hard_out: &mut [u8]) -> HardParityMinI16 {
    if llrs.len() < 32 {
        return hard_parity_min_i16_v3_body(llrs, hard_out);
    }
    let zero = _mm512_setzero_si512();
    let one_256 = _mm256_set1_epi8(1);
    let mut state = ParityMinI16State {
        parity_bits: 0,
        min1: i16::MAX,
        min2: i16::MAX,
        index: 0,
    };
    let mut min2_vec = _mm512_set1_epi16(state.min2);
    let (v_chunks, v_rest) = llrs.as_chunks::<32>();
    let (h_chunks, h_rest) = hard_out.as_chunks_mut::<32>();
    for (chunk_idx, (vc, hc)) in v_chunks.iter().zip(h_chunks).enumerate() {
        let v = _mm512_loadu_epi16(vc);
        let neg_mask = _mm512_cmplt_epi16_mask(v, zero);
        _mm256_storeu_si256(hc, _mm256_maskz_mov_epi8(neg_mask, one_256));
        state.parity_bits ^= neg_mask;
        let mag = _mm512_abs_epi16(v);
        if _mm512_cmplt_epi16_mask(mag, min2_vec) != 0 {
            let mut mags = [0i16; 32];
            _mm512_storeu_epi16(&mut mags, mag);
            update_min2_i16_chunk(&mags, chunk_idx * 32, &mut state);
            min2_vec = _mm512_set1_epi16(state.min2);
        }
    }
    hard_parity_min_i16_v3_tail(v_rest, h_rest, v_chunks.len() * 32, &mut state);
    finish_parity_min_i16(state)
}

#[cfg(feature = "simd512")]
#[inline]
#[archmage::attune(v4, import_intrinsics)]
pub(super) fn extract_top_i16_v4_entry(
    llrs: &[i16],
    hard_out: &mut [u8],
    _base: usize,
    r: usize,
    top: &mut [u64; MAX_TOP_R],
    max_key: &mut u32,
    parity_bits: &mut u32,
) {
    if llrs.len() < 32 {
        extract_top_i16_v3_tail(llrs, hard_out, 0, r, top, max_key, parity_bits);
        return;
    }
    let zero = _mm512_setzero_si512();
    let one_256 = _mm256_set1_epi8(1);
    #[allow(clippy::cast_possible_truncation)]
    let mut max_key_vec = _mm512_set1_epi16((*max_key).min(i16::MAX as u32) as i16);
    let (v_chunks, v_rest) = llrs.as_chunks::<32>();
    let (h_chunks, h_rest) = hard_out.as_chunks_mut::<32>();
    for (chunk_idx, (vc, hc)) in v_chunks.iter().zip(h_chunks).enumerate() {
        let v = _mm512_loadu_epi16(vc);
        let neg_mask = _mm512_cmplt_epi16_mask(v, zero);
        _mm256_storeu_si256(hc, _mm256_maskz_mov_epi8(neg_mask, one_256));
        *parity_bits ^= neg_mask;
        let mag = _mm512_abs_epi16(v);
        let mut hit_mask = _mm512_cmpgt_epi16_mask(max_key_vec, mag);
        if hit_mask != 0 {
            let mut mags = [0i16; 32];
            _mm512_storeu_epi16(&mut mags, mag);
            let base = chunk_idx * 32;
            while hit_mask != 0 {
                let lane = hit_mask.trailing_zeros() as usize;
                hit_mask &= hit_mask - 1;
                #[allow(clippy::cast_sign_loss)]
                let key = u32::from(mags[lane] as u16);
                if key < *max_key {
                    scalar::insert_top_u64(
                        &mut top[..r],
                        (u64::from(key) << 32) | ((base + lane) as u64),
                    );
                    *max_key = (top[r - 1] >> 32) as u32;
                }
            }
            #[allow(clippy::cast_possible_truncation)]
            let max_i16 = (*max_key).min(i16::MAX as u32) as i16;
            max_key_vec = _mm512_set1_epi16(max_i16);
        }
    }
    extract_top_i16_v3_tail(
        v_rest,
        h_rest,
        v_chunks.len() * 32,
        r,
        top,
        max_key,
        parity_bits,
    );
}

// ============================================================================
// Baseline-ABI `#[attune(wrap)]` `i16` helpers (zero-`vzeroupper` recursion)
// ============================================================================

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn g_zero_i16_finite_v1(_t: X64V1Token, a: &[i16], b: &[i16], dst: &mut [i16]) {
    g_zero_i16_finite_v1_body(a, b, dst);
}
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn g_neg_i16_finite_v1(_t: X64V1Token, a: &[i16], b: &[i16], dst: &mut [i16]) {
    g_neg_i16_finite_v1_body(a, b, dst);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn f_min_sum_i16_v2(_t: X64V2Token, a: &[i16], b: &[i16], dst: &mut [i16]) {
    f_min_sum_i16_v2_body(a, b, dst);
}
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn g_i16_finite_v2(_t: X64V2Token, a: &[i16], b: &[i16], bits: &[u8], dst: &mut [i16]) {
    g_i16_finite_v2_body(a, b, bits, dst);
}
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn rate0_cost_i16_finite_v2(_t: X64V2Token, llrs: &[i16], beta: &[u8]) -> u64 {
    rate0_cost_i16_finite_v2_body(llrs, beta)
}
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn rep_costs_i16_finite_v2(_t: X64V2Token, llrs: &[i16], beta0: &[u8]) -> (u64, u64) {
    rep_costs_i16_finite_v2_body_opt::<true>(llrs, beta0)
}
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn rep_costs_i16_zero_beta0_v2(_t: X64V2Token, llrs: &[i16]) -> (u64, u64) {
    rep_costs_i16_finite_v2_body_opt::<false>(llrs, &[])
}
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn rate0_zero_f_cost_and_g_zero_i16_v2(
    _t: X64V2Token,
    a: &[i16],
    b: &[i16],
    g_dst: &mut [i16],
) -> u64 {
    rate0_zero_f_cost_and_g_zero_i16_v2_body(a, b, g_dst)
}
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn hard_parity_min_i16_v2(
    _t: X64V2Token,
    llrs: &[i16],
    hard_out: &mut [u8],
) -> HardParityMinI16 {
    hard_parity_min_i16_v2_body(llrs, hard_out)
}
#[allow(clippy::used_underscore_binding, clippy::too_many_arguments)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn extract_top_i16_batch_v2(
    _t: X64V2Token,
    src_stage: &[i16],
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
        extract_top_i16_v2_tail(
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
pub(crate) fn f_min_sum_i16_v3(_t: X64V3Token, a: &[i16], b: &[i16], dst: &mut [i16]) {
    f_min_sum_i16_v3_body(a, b, dst);
}
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn g_i16_finite_v3(_t: X64V3Token, a: &[i16], b: &[i16], bits: &[u8], dst: &mut [i16]) {
    g_i16_finite_v3_body(a, b, bits, dst);
}
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn g_zero_i16_finite_v3(_t: X64V3Token, a: &[i16], b: &[i16], dst: &mut [i16]) {
    g_zero_i16_finite_v3_body(a, b, dst);
}
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn g_neg_i16_finite_v3(_t: X64V3Token, a: &[i16], b: &[i16], dst: &mut [i16]) {
    g_neg_i16_finite_v3_body(a, b, dst);
}
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn rate0_cost_i16_finite_v3(_t: X64V3Token, llrs: &[i16], beta: &[u8]) -> u64 {
    rate0_cost_i16_finite_v3_body(llrs, beta)
}
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn rep_costs_i16_finite_v3(_t: X64V3Token, llrs: &[i16], beta0: &[u8]) -> (u64, u64) {
    rep_costs_i16_finite_v3_body_opt::<true>(llrs, beta0)
}
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn rep_costs_i16_zero_beta0_v3(_t: X64V3Token, llrs: &[i16]) -> (u64, u64) {
    rep_costs_i16_finite_v3_body_opt::<false>(llrs, &[])
}
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn rate0_zero_f_cost_and_g_zero_i16_v3(
    _t: X64V3Token,
    a: &[i16],
    b: &[i16],
    g_dst: &mut [i16],
) -> u64 {
    rate0_zero_f_cost_and_g_zero_i16_v3_body(a, b, g_dst)
}
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn hard_parity_min_i16_v3(
    _t: X64V3Token,
    llrs: &[i16],
    hard_out: &mut [u8],
) -> HardParityMinI16 {
    hard_parity_min_i16_v3_body(llrs, hard_out)
}

#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn f_min_sum_i16_v4(_t: X64V4Token, a: &[i16], b: &[i16], dst: &mut [i16]) {
    f_min_sum_i16_v4_body(a, b, dst);
}
#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn g_i16_finite_v4(_t: X64V4Token, a: &[i16], b: &[i16], bits: &[u8], dst: &mut [i16]) {
    g_i16_finite_v4_body(a, b, bits, dst);
}
#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn g_zero_i16_finite_v4(_t: X64V4Token, a: &[i16], b: &[i16], dst: &mut [i16]) {
    g_zero_i16_finite_v4_body(a, b, dst);
}
#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn g_neg_i16_finite_v4(_t: X64V4Token, a: &[i16], b: &[i16], dst: &mut [i16]) {
    g_neg_i16_finite_v4_body(a, b, dst);
}
#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn rate0_cost_i16_finite_v4(_t: X64V4Token, llrs: &[i16], beta: &[u8]) -> u64 {
    rate0_cost_i16_finite_v4_body(llrs, beta)
}
#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn rep_costs_i16_finite_v4(_t: X64V4Token, llrs: &[i16], beta0: &[u8]) -> (u64, u64) {
    rep_costs_i16_finite_v4_body_opt::<true>(llrs, beta0)
}
#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn rep_costs_i16_zero_beta0_v4(_t: X64V4Token, llrs: &[i16]) -> (u64, u64) {
    rep_costs_i16_finite_v4_body_opt::<false>(llrs, &[])
}
#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn rate0_zero_f_cost_and_g_zero_i16_v4(
    _t: X64V4Token,
    a: &[i16],
    b: &[i16],
    g_dst: &mut [i16],
) -> u64 {
    rate0_zero_f_cost_and_g_zero_i16_v4_body(a, b, g_dst)
}
#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn hard_parity_min_i16_v4(
    _t: X64V4Token,
    llrs: &[i16],
    hard_out: &mut [u8],
) -> HardParityMinI16 {
    hard_parity_min_i16_v4_body(llrs, hard_out)
}

pub(crate) mod batch_i16_v3 {
    use super::*;

    #[allow(clippy::used_underscore_binding)]
    #[archmage::attune(wrap, import_intrinsics)]
    pub(crate) fn f_min_sum_i16(
        _t: X64V3Token,
        s: &[i16],
        d: &mut [i16],
        so: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        for (&i, &o) in so.iter().zip(doff) {
            let (a, b) = s[i..i + len * 2].split_at(len);
            f_min_sum_i16_v3_body(a, b, &mut d[o..o + len]);
        }
    }
    #[allow(clippy::used_underscore_binding, clippy::too_many_arguments)]
    #[archmage::attune(wrap, import_intrinsics)]
    pub(crate) fn g_i16_finite(
        _t: X64V3Token,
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
            g_i16_finite_v3_body(a, b, &bt[bi..bi + len], &mut d[o..o + len]);
        }
    }
    #[allow(clippy::used_underscore_binding)]
    #[archmage::attune(wrap, import_intrinsics)]
    pub(crate) fn g_zero_i16_finite(
        _t: X64V3Token,
        s: &[i16],
        d: &mut [i16],
        so: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        for (&i, &o) in so.iter().zip(doff) {
            let (a, b) = s[i..i + len * 2].split_at(len);
            g_zero_i16_finite_v3_body(a, b, &mut d[o..o + len]);
        }
    }
    #[allow(clippy::used_underscore_binding, clippy::too_many_arguments)]
    #[archmage::attune(wrap, import_intrinsics)]
    pub(crate) fn g_rep_zero_i16_finite(
        _t: X64V3Token,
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
            let dst = &mut d[o..o + len];
            if (bt[bi] & 1) == 0 {
                g_zero_i16_finite_v3_body(a, b, dst);
            } else {
                g_neg_i16_finite_v3_body(a, b, dst);
            }
        }
    }
    #[allow(clippy::used_underscore_binding)]
    #[archmage::attune(wrap, import_intrinsics)]
    pub(crate) fn rate0_zero_f_and_g_zero_i16(
        _t: X64V3Token,
        s: &[i16],
        d: &mut [i16],
        so: &[usize],
        doff: &[usize],
        len: usize,
        c: &mut [u64],
    ) {
        for ((&i, &o), co) in so.iter().zip(doff).zip(c) {
            let (a, b) = s[i..i + len * 2].split_at(len);
            *co = rate0_zero_f_cost_and_g_zero_i16_v3_body(a, b, &mut d[o..o + len]);
        }
    }
    #[allow(clippy::used_underscore_binding)]
    #[archmage::attune(wrap, import_intrinsics)]
    pub(crate) fn rep_costs_i16_finite(
        _t: X64V3Token,
        s: &[i16],
        so: &[usize],
        b0: Option<&[u8]>,
        len: usize,
        c: &mut [(u64, u64)],
    ) {
        if let Some(bt) = b0 {
            for (&i, co) in so.iter().zip(c) {
                *co = rep_costs_i16_finite_v3_body_opt::<true>(&s[i..i + len], bt);
            }
        } else {
            for (&i, co) in so.iter().zip(c) {
                *co = rep_costs_i16_finite_v3_body_opt::<false>(&s[i..i + len], &[]);
            }
        }
    }
    #[allow(clippy::used_underscore_binding, clippy::too_many_arguments)]
    #[archmage::attune(wrap, import_intrinsics)]
    pub(crate) fn extract_top_i16(
        _t: X64V3Token,
        src_stage: &[i16],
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
            extract_top_i16_v3_tail(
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
}

#[cfg(feature = "simd512")]
pub(crate) mod batch_i16_v4 {
    use super::*;

    #[allow(clippy::used_underscore_binding)]
    #[archmage::attune(wrap, import_intrinsics)]
    pub(crate) fn f_min_sum_i16(
        _t: X64V4Token,
        s: &[i16],
        d: &mut [i16],
        so: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        for (&i, &o) in so.iter().zip(doff) {
            let (a, b) = s[i..i + len * 2].split_at(len);
            f_min_sum_i16_v4_body(a, b, &mut d[o..o + len]);
        }
    }
    #[allow(clippy::used_underscore_binding, clippy::too_many_arguments)]
    #[archmage::attune(wrap, import_intrinsics)]
    pub(crate) fn g_i16_finite(
        _t: X64V4Token,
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
            g_i16_finite_v4_body(a, b, &bt[bi..bi + len], &mut d[o..o + len]);
        }
    }
    #[allow(clippy::used_underscore_binding)]
    #[archmage::attune(wrap, import_intrinsics)]
    pub(crate) fn g_zero_i16_finite(
        _t: X64V4Token,
        s: &[i16],
        d: &mut [i16],
        so: &[usize],
        doff: &[usize],
        len: usize,
    ) {
        for (&i, &o) in so.iter().zip(doff) {
            let (a, b) = s[i..i + len * 2].split_at(len);
            g_zero_i16_finite_v4_body(a, b, &mut d[o..o + len]);
        }
    }
    #[allow(clippy::used_underscore_binding, clippy::too_many_arguments)]
    #[archmage::attune(wrap, import_intrinsics)]
    pub(crate) fn g_rep_zero_i16_finite(
        _t: X64V4Token,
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
            let dst = &mut d[o..o + len];
            if (bt[bi] & 1) == 0 {
                g_zero_i16_finite_v4_body(a, b, dst);
            } else {
                g_neg_i16_finite_v4_body(a, b, dst);
            }
        }
    }
    #[allow(clippy::used_underscore_binding)]
    #[archmage::attune(wrap, import_intrinsics)]
    pub(crate) fn rate0_zero_f_and_g_zero_i16(
        _t: X64V4Token,
        s: &[i16],
        d: &mut [i16],
        so: &[usize],
        doff: &[usize],
        len: usize,
        c: &mut [u64],
    ) {
        for ((&i, &o), co) in so.iter().zip(doff).zip(c) {
            let (a, b) = s[i..i + len * 2].split_at(len);
            *co = rate0_zero_f_cost_and_g_zero_i16_v4_body(a, b, &mut d[o..o + len]);
        }
    }
    #[allow(clippy::used_underscore_binding)]
    #[archmage::attune(wrap, import_intrinsics)]
    pub(crate) fn rep_costs_i16_finite(
        _t: X64V4Token,
        s: &[i16],
        so: &[usize],
        b0: Option<&[u8]>,
        len: usize,
        c: &mut [(u64, u64)],
    ) {
        if let Some(bt) = b0 {
            for (&i, co) in so.iter().zip(c) {
                *co = rep_costs_i16_finite_v4_body_opt::<true>(&s[i..i + len], bt);
            }
        } else {
            for (&i, co) in so.iter().zip(c) {
                *co = rep_costs_i16_finite_v4_body_opt::<false>(&s[i..i + len], &[]);
            }
        }
    }
    #[allow(clippy::used_underscore_binding, clippy::too_many_arguments)]
    #[archmage::attune(wrap, import_intrinsics)]
    pub(crate) fn extract_top_i16(
        _t: X64V4Token,
        src_stage: &[i16],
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
            extract_top_i16_v4_entry(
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
}
