//! Safe `#[archmage::attune(wrap, import_intrinsics)]` AArch64 NEON kernels.

use super::scalar;
use crate::arith::HardParityMin;
use archmage::NeonToken;

const SHIFTS_RIGHT_BYTES: [i32; 4] = [0, -8, -16, -24];
const SHIFTS_LEFT_BYTES: [i32; 4] = [0, 8, 16, 24];

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn f_min_sum_i32_neon(_token: NeonToken, a: &[i32], b: &[i32], dst: &mut [i32]) {
    let (a_chunks, a_rest) = a.as_chunks::<4>();
    let (b_chunks, b_rest) = b.as_chunks::<4>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<4>();
    for ((ac, bc), dc) in a_chunks.iter().zip(b_chunks).zip(d_chunks) {
        let av = vld1q_s32(ac);
        let bv = vld1q_s32(bc);
        let m = vminq_s32(vabsq_s32(av), vabsq_s32(bv));
        let s = vshrq_n_s32::<31>(veorq_s32(av, bv));
        vst1q_s32(dc, vsubq_s32(veorq_s32(m, s), s));
    }
    scalar::f_min_sum_i32(a_rest, b_rest, d_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn f_min_sum_f32_neon(_token: NeonToken, a: &[f32], b: &[f32], dst: &mut [f32]) {
    let abs_mask = vdupq_n_u32(0x7fff_ffff);
    let sign_mask = vdupq_n_u32(0x8000_0000);
    let zero = vdupq_n_f32(0.0);
    let (a_chunks, a_rest) = a.as_chunks::<4>();
    let (b_chunks, b_rest) = b.as_chunks::<4>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<4>();
    for ((ac, bc), dc) in a_chunks.iter().zip(b_chunks).zip(d_chunks) {
        let au = vreinterpretq_u32_f32(vld1q_f32(ac));
        let bu = vreinterpretq_u32_f32(vld1q_f32(bc));
        let abs_a = vreinterpretq_f32_u32(vandq_u32(au, abs_mask));
        let abs_b = vreinterpretq_f32_u32(vandq_u32(bu, abs_mask));
        let m = vminq_f32(abs_a, abs_b);
        let sign = vandq_u32(veorq_u32(au, bu), sign_mask);
        let is_zero = vceqq_f32(m, zero);
        let res = vorrq_u32(vreinterpretq_u32_f32(m), vbicq_u32(sign, is_zero));
        vst1q_f32(dc, vreinterpretq_f32_u32(res));
    }
    scalar::f_min_sum_f32(a_rest, b_rest, d_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn g_i32_finite_neon(
    _token: NeonToken,
    a: &[i32],
    b: &[i32],
    bits: &[u8],
    dst: &mut [i32],
) {
    let shifts = vld1q_s32(&SHIFTS_RIGHT_BYTES);
    let one = vdupq_n_u32(1);
    let (a_chunks, a_rest) = a.as_chunks::<4>();
    let (b_chunks, b_rest) = b.as_chunks::<4>();
    let (bit_chunks, bit_rest) = bits.as_chunks::<4>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<4>();
    for (((ac, bc), bitc), dc) in a_chunks.iter().zip(b_chunks).zip(bit_chunks).zip(d_chunks) {
        let av = vld1q_s32(ac);
        let bv = vld1q_s32(bc);
        let b_lsb = vandq_u32(
            vshlq_u32(vdupq_n_u32(u32::from_le_bytes(*bitc)), shifts),
            one,
        );
        let mask = vnegq_s32(vreinterpretq_s32_u32(b_lsb));
        let a_signed = vsubq_s32(veorq_s32(av, mask), mask);
        vst1q_s32(dc, vaddq_s32(bv, a_signed));
    }
    scalar::g_i32_finite(a_rest, b_rest, bit_rest, d_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn g_f32_finite_neon(
    _token: NeonToken,
    a: &[f32],
    b: &[f32],
    bits: &[u8],
    dst: &mut [f32],
) {
    let shifts = vld1q_s32(&SHIFTS_RIGHT_BYTES);
    let one = vdupq_n_u32(1);
    let zero = vdupq_n_f32(0.0);
    let abs_mask = vdupq_n_u32(0x7fff_ffff);
    let inf_bits = vdupq_n_u32(0x7f80_0000);
    let sign_mask = vdupq_n_u32(0x8000_0000);
    let fmax_bits = vdupq_n_u32(0x7f7f_ffff);
    let (a_chunks, a_rest) = a.as_chunks::<4>();
    let (b_chunks, b_rest) = b.as_chunks::<4>();
    let (bit_chunks, bit_rest) = bits.as_chunks::<4>();
    let (d_chunks, d_rest) = dst.as_chunks_mut::<4>();
    for (((ac, bc), bitc), dc) in a_chunks.iter().zip(b_chunks).zip(bit_chunks).zip(d_chunks) {
        let b_lsb = vandq_u32(
            vshlq_u32(vdupq_n_u32(u32::from_le_bytes(*bitc)), shifts),
            one,
        );
        let sign = vshlq_n_u32::<31>(b_lsb);
        let av = vreinterpretq_u32_f32(vld1q_f32(ac));
        let a_signed = vreinterpretq_f32_u32(veorq_u32(av, sign));
        let bv = vld1q_f32(bc);
        let norm = vaddq_f32(vaddq_f32(bv, a_signed), zero);
        let nu = vreinterpretq_u32_f32(norm);
        let is_inf = vceqq_u32(vandq_u32(nu, abs_mask), inf_bits);
        let clamped = vorrq_u32(vandq_u32(nu, sign_mask), fmax_bits);
        vst1q_f32(dc, vreinterpretq_f32_u32(vbslq_u32(is_inf, clamped, nu)));
    }
    scalar::g_f32_finite(a_rest, b_rest, bit_rest, d_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn xor_assign_u8_neon(_token: NeonToken, dst: &mut [u8], src: &[u8]) {
    let (d_chunks, d_rest) = dst.as_chunks_mut::<16>();
    let (s_chunks, s_rest) = src.as_chunks::<16>();
    for (dc, sc) in d_chunks.iter_mut().zip(s_chunks) {
        vst1q_u8(dc, veorq_u8(vld1q_u8(&*dc), vld1q_u8(sc)));
    }
    scalar::xor_assign_u8(d_rest, s_rest);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn rate0_cost_i32_finite_neon(_token: NeonToken, llrs: &[i32], beta: &[u8]) -> u64 {
    let shifts = vld1q_s32(&SHIFTS_RIGHT_BYTES);
    let one = vdupq_n_u32(1);
    let zero_u = vdupq_n_u32(0);
    let mut acc = vdupq_n_u64(0);
    let (v_chunks, v_rest) = llrs.as_chunks::<4>();
    let (b_chunks, b_rest) = beta.as_chunks::<4>();
    for (vc, bc) in v_chunks.iter().zip(b_chunks) {
        let v = vld1q_s32(vc);
        let sa = vreinterpretq_u32_s32(vshrq_n_s32::<31>(v));
        let abs_v = vreinterpretq_u32_s32(vabsq_s32(v));
        let b_lsb = vandq_u32(vshlq_u32(vdupq_n_u32(u32::from_le_bytes(*bc)), shifts), one);
        let want = vsubq_u32(zero_u, b_lsb);
        let term = vandq_u32(abs_v, veorq_u32(sa, want));
        acc = vpadalq_u32(acc, term);
    }
    vaddvq_u64(acc) + scalar::rate0_cost_i32_finite(v_rest, b_rest)
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn rep_costs_i32_finite_neon(
    _token: NeonToken,
    llrs: &[i32],
    beta0: &[u8],
) -> (u64, u64) {
    let shifts = vld1q_s32(&SHIFTS_RIGHT_BYTES);
    let one = vdupq_n_u32(1);
    let zero_u = vdupq_n_u32(0);
    let mut acc0 = vdupq_n_u64(0);
    let mut acc1 = vdupq_n_u64(0);
    let (v_chunks, v_rest) = llrs.as_chunks::<4>();
    let (b_chunks, b_rest) = beta0.as_chunks::<4>();
    for (vc, bc) in v_chunks.iter().zip(b_chunks) {
        let v = vld1q_s32(vc);
        let sa = vreinterpretq_u32_s32(vshrq_n_s32::<31>(v));
        let abs_v = vreinterpretq_u32_s32(vabsq_s32(v));
        let b_lsb = vandq_u32(vshlq_u32(vdupq_n_u32(u32::from_le_bytes(*bc)), shifts), one);
        let want = vsubq_u32(zero_u, b_lsb);
        let term0 = vandq_u32(abs_v, veorq_u32(sa, want));
        let term1 = vsubq_u32(abs_v, term0);
        acc0 = vpadalq_u32(acc0, term0);
        acc1 = vpadalq_u32(acc1, term1);
    }
    let (t0, t1) = scalar::rep_costs_i32_finite(v_rest, b_rest);
    (vaddvq_u64(acc0) + t0, vaddvq_u64(acc1) + t1)
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(crate) fn hard_parity_min_i32_neon(
    _token: NeonToken,
    llrs: &[i32],
    hard_out: &mut [u8],
) -> HardParityMin {
    let zero = vdupq_n_s32(0);
    let one = vdupq_n_u32(1);
    let shifts = vld1q_s32(&SHIFTS_LEFT_BYTES);
    let mut parity_bits = 0u32;
    let mut min1 = i32::MAX;
    let mut min2 = i32::MAX;
    let mut index = 0usize;
    let mut min2_vec = vdupq_n_s32(min2);
    let (v_chunks, v_rest) = llrs.as_chunks::<4>();
    let (h_chunks, h_rest) = hard_out.as_chunks_mut::<4>();
    for (chunk_idx, (vc, hc)) in v_chunks.iter().zip(h_chunks).enumerate() {
        let v = vld1q_s32(vc);
        let bits = vandq_u32(vcltq_s32(v, zero), one);
        let packed = vaddvq_u32(vshlq_u32(bits, shifts));
        *hc = packed.to_le_bytes();
        parity_bits ^= packed;
        let mag = vabsq_s32(v);
        if vmaxvq_u32(vcltq_s32(mag, min2_vec)) != 0 {
            let mut mags = [0i32; 4];
            vst1q_s32(&mut mags, mag);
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
            min2_vec = vdupq_n_s32(min2);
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
