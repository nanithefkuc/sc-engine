//! Safe `#[archmage::attune(wrap, import_intrinsics)]` WebAssembly `simd128` kernels.

use super::scalar;
use crate::arith::HardParityMin;
use archmage::Wasm128Token;

/// Lookup table mapping a 4-bit sign mask (`i32x4_bitmask`) to four `0 | 1` bytes.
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

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn f_min_sum_i32_wasm(_token: Wasm128Token, a: &[i32], b: &[i32], dst: &mut [i32]) {
    let (a_chunks, a_rest) = a.as_chunks::<4>();
    let (b_chunks, b_rest) = b.as_chunks::<4>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<4>();
    for ((ac, bc), dc) in a_chunks.iter().zip(b_chunks).zip(d_chunks) {
        let av = v128_load(ac);
        let bv = v128_load(bc);
        let m = i32x4_min(i32x4_abs(av), i32x4_abs(bv));
        let s = i32x4_shr(v128_xor(av, bv), 31);
        v128_store(dc, i32x4_sub(v128_xor(m, s), s));
    }
    scalar::f_min_sum_i32(a_rest, b_rest, d_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn f_min_sum_f32_wasm(_token: Wasm128Token, a: &[f32], b: &[f32], dst: &mut [f32]) {
    let abs_mask = i32x4_splat(0x7fff_ffff);
    let sign_mask = i32x4_splat(i32::MIN);
    let zero = f32x4_splat(0.0);
    let (a_chunks, a_rest) = a.as_chunks::<4>();
    let (b_chunks, b_rest) = b.as_chunks::<4>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<4>();
    for ((ac, bc), dc) in a_chunks.iter().zip(b_chunks).zip(d_chunks) {
        let av = v128_load(ac);
        let bv = v128_load(bc);
        let abs_a = v128_and(av, abs_mask);
        let abs_b = v128_and(bv, abs_mask);
        let m = f32x4_min(abs_a, abs_b);
        let sign = v128_and(v128_xor(av, bv), sign_mask);
        let nz = f32x4_ne(m, zero);
        v128_store(dc, v128_or(m, v128_and(sign, nz)));
    }
    scalar::f_min_sum_f32(a_rest, b_rest, d_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn g_i32_finite_wasm(
    _token: Wasm128Token,
    a: &[i32],
    b: &[i32],
    bits: &[u8],
    dst: &mut [i32],
) {
    let one = i32x4_splat(1);
    let (a_chunks, a_rest) = a.as_chunks::<4>();
    let (b_chunks, b_rest) = b.as_chunks::<4>();
    let (bit_chunks, bit_rest) = bits.as_chunks::<4>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<4>();
    for (((ac, bc), bitc), dc) in a_chunks.iter().zip(b_chunks).zip(bit_chunks).zip(d_chunks) {
        let b_raw = i32x4_splat(i32::from_le_bytes(*bitc));
        let b_i32 = v128_and(u32x4_extend_low_u16x8(u16x8_extend_low_u8x16(b_raw)), one);
        let mask = i32x4_neg(b_i32);
        let av = v128_load(ac);
        let bv = v128_load(bc);
        let a_signed = i32x4_sub(v128_xor(av, mask), mask);
        v128_store(dc, i32x4_add(bv, a_signed));
    }
    scalar::g_i32_finite(a_rest, b_rest, bit_rest, d_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn g_f32_finite_wasm(
    _token: Wasm128Token,
    a: &[f32],
    b: &[f32],
    bits: &[u8],
    dst: &mut [f32],
) {
    let one = i32x4_splat(1);
    let zero = f32x4_splat(0.0);
    let abs_mask = i32x4_splat(0x7fff_ffff);
    let inf_bits = i32x4_splat(0x7f80_0000);
    let sign_mask = i32x4_splat(i32::MIN);
    let fmax_bits = i32x4_splat(0x7f7f_ffff);
    let (a_chunks, a_rest) = a.as_chunks::<4>();
    let (b_chunks, b_rest) = b.as_chunks::<4>();
    let (bit_chunks, bit_rest) = bits.as_chunks::<4>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<4>();
    for (((ac, bc), bitc), dc) in a_chunks.iter().zip(b_chunks).zip(bit_chunks).zip(d_chunks) {
        let b_raw = i32x4_splat(i32::from_le_bytes(*bitc));
        let b_i32 = v128_and(u32x4_extend_low_u16x8(u16x8_extend_low_u8x16(b_raw)), one);
        let sign = i32x4_shl(b_i32, 31);
        let av = v128_load(ac);
        let bv = v128_load(bc);
        let a_signed = v128_xor(av, sign);
        let norm = f32x4_add(f32x4_add(bv, a_signed), zero);
        let is_inf = i32x4_eq(v128_and(norm, abs_mask), inf_bits);
        let clamped = v128_or(v128_and(norm, sign_mask), fmax_bits);
        v128_store(dc, v128_bitselect(clamped, norm, is_inf));
    }
    scalar::g_f32_finite(a_rest, b_rest, bit_rest, d_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn xor_assign_u8_wasm(_token: Wasm128Token, dst: &mut [u8], src: &[u8]) {
    let (d_chunks, d_rest) = dst.as_chunks_mut::<16>();
    let (s_chunks, s_rest) = src.as_chunks::<16>();
    for (dc, sc) in d_chunks.iter_mut().zip(s_chunks) {
        v128_store(dc, v128_xor(v128_load(&*dc), v128_load(sc)));
    }
    scalar::xor_assign_u8(d_rest, s_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn rate0_cost_i32_finite_wasm(_token: Wasm128Token, llrs: &[i32], beta: &[u8]) -> u64 {
    let one = i32x4_splat(1);
    let mut acc = i64x2_splat(0);
    let (v_chunks, v_rest) = llrs.as_chunks::<4>();
    let (b_chunks, b_rest) = beta.as_chunks::<4>();
    for (vc, bc) in v_chunks.iter().zip(b_chunks) {
        let v = v128_load(vc);
        let sa = i32x4_shr(v, 31);
        let abs_v = i32x4_abs(v);
        let b_raw = i32x4_splat(i32::from_le_bytes(*bc));
        let b_i32 = v128_and(u32x4_extend_low_u16x8(u16x8_extend_low_u8x16(b_raw)), one);
        let want = i32x4_neg(b_i32);
        let term = v128_and(abs_v, v128_xor(sa, want));
        let lo = u64x2_extend_low_u32x4(term);
        let hi = u64x2_extend_high_u32x4(term);
        acc = i64x2_add(acc, i64x2_add(lo, hi));
    }
    #[allow(clippy::cast_sign_loss)]
    let sum_vec =
        (i64x2_extract_lane::<0>(acc) as u64).wrapping_add(i64x2_extract_lane::<1>(acc) as u64);
    sum_vec + scalar::rate0_cost_i32_finite(v_rest, b_rest)
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn rep_costs_i32_finite_wasm(
    _token: Wasm128Token,
    llrs: &[i32],
    beta0: &[u8],
) -> (u64, u64) {
    let one = i32x4_splat(1);
    let mut acc0 = i64x2_splat(0);
    let mut acc1 = i64x2_splat(0);
    let (v_chunks, v_rest) = llrs.as_chunks::<4>();
    let (b_chunks, b_rest) = beta0.as_chunks::<4>();
    for (vc, bc) in v_chunks.iter().zip(b_chunks) {
        let v = v128_load(vc);
        let sa = i32x4_shr(v, 31);
        let abs_v = i32x4_abs(v);
        let b_raw = i32x4_splat(i32::from_le_bytes(*bc));
        let b_i32 = v128_and(u32x4_extend_low_u16x8(u16x8_extend_low_u8x16(b_raw)), one);
        let want = i32x4_neg(b_i32);
        let term0 = v128_and(abs_v, v128_xor(sa, want));
        let term1 = i32x4_sub(abs_v, term0);
        acc0 = i64x2_add(
            acc0,
            i64x2_add(
                u64x2_extend_low_u32x4(term0),
                u64x2_extend_high_u32x4(term0),
            ),
        );
        acc1 = i64x2_add(
            acc1,
            i64x2_add(
                u64x2_extend_low_u32x4(term1),
                u64x2_extend_high_u32x4(term1),
            ),
        );
    }
    #[allow(clippy::cast_sign_loss)]
    let s0 =
        (i64x2_extract_lane::<0>(acc0) as u64).wrapping_add(i64x2_extract_lane::<1>(acc0) as u64);
    #[allow(clippy::cast_sign_loss)]
    let s1 =
        (i64x2_extract_lane::<0>(acc1) as u64).wrapping_add(i64x2_extract_lane::<1>(acc1) as u64);
    let (t0, t1) = scalar::rep_costs_i32_finite(v_rest, b_rest);
    (s0 + t0, s1 + t1)
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn hard_parity_min_i32_wasm(
    _token: Wasm128Token,
    llrs: &[i32],
    hard_out: &mut [u8],
) -> HardParityMin {
    let mut parity_bits = 0u32;
    let mut min1 = i32::MAX;
    let mut min2 = i32::MAX;
    let mut index = 0usize;
    let mut min2_vec = i32x4_splat(min2);
    let (v_chunks, v_rest) = llrs.as_chunks::<4>();
    let (h_chunks, h_rest) = hard_out.as_chunks_mut::<4>();
    for (chunk_idx, (vc, hc)) in v_chunks.iter().zip(h_chunks).enumerate() {
        let v = v128_load(vc);
        #[allow(clippy::cast_sign_loss)]
        let bit_mask = (i32x4_bitmask(v) as usize) & 0xF;
        *hc = MASK4_TO_BYTES[bit_mask];
        #[allow(clippy::cast_possible_truncation)]
        {
            parity_bits ^= bit_mask as u32;
        }
        let mag = i32x4_abs(v);
        if v128_any_true(i32x4_lt(mag, min2_vec)) {
            let mut mags = [0i32; 4];
            v128_store(&mut mags, mag);
            let base = chunk_idx * 4;
            for (rel, &m) in mags.iter().enumerate() {
                if m < min1 {
                    min2 = min1;
                    min1 = m;
                    index = base + rel;
                } else if m < min2 {
                    min2 = m;
                }
            }
            min2_vec = i32x4_splat(min2);
        }
    }
    let tail_base = v_chunks.len() * 4;
    for (rel, (&v, h)) in v_rest.iter().zip(h_rest.iter_mut()).enumerate() {
        let bit = u8::from(v < 0);
        *h = bit;
        parity_bits ^= u32::from(bit);
        let sa = v >> 31;
        let mag = (v ^ sa).wrapping_sub(sa);
        if mag < min1 {
            min2 = min1;
            min1 = mag;
            index = tail_base + rel;
        } else if mag < min2 {
            min2 = mag;
        }
    }
    #[allow(clippy::cast_possible_truncation)]
    let parity = (parity_bits.count_ones() & 1) as u8;
    HardParityMin {
        parity,
        min1,
        min2,
        index,
    }
}
