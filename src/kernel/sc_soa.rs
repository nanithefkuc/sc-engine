//! Inter-frame SoA SIMD batch decoding for `ScDecoder` (`Rule::MinSum`, static trees, finite LLRs).
//!
//! Packs `W` independent frames side-by-side in vector lanes (`i16` x16 AVX2 / x32 AVX-512,
//! `i32` x8 AVX2 / x16 AVX-512, `f32` x8 AVX2 / x16 AVX-512) so even small polar nodes
//! (`size <= 16`) achieve full lane utilization with zero heap allocation and exact
//! canonical tie-break equivalence.

use crate::arith::{I16_FINITE_MAX, I32_FINITE_MAX};
use crate::sc::ScWorkspace;
use crate::tree::{LeafKind, NodeKind, PolarTree};
use crate::{DecodeReport, Error, PathMetric, Traversal};
use core::any::Any;
use softmetric::llr::Llr;

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
use archmage::X64V3Token;
#[cfg(all(feature = "simd512", target_arch = "x86_64"))]
use archmage::X64V4Token;

/// Maximum block length decoded via stack-resident SoA buffers (`i16` x16: 32 KiB, `i32`/`f32` x8: 64 KiB).
const MAX_N_V3_W16_I16: usize = 512;
const MAX_N_V3_W8_32: usize = 512;
#[cfg(all(feature = "simd512", target_arch = "x86_64"))]
const MAX_N_V4_W32_I16: usize = 256;
#[cfg(all(feature = "simd512", target_arch = "x86_64"))]
const MAX_N_V4_W16_32: usize = 256;

/// Try decoding a `W`-frame chunk of `i8` channels using `i16` SoA SIMD (`N <= 512`).
/// Returns `true` if handled (all `W` frames finite), `false` to fall back to per-frame decoding.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub(crate) fn try_sc_batch_i16_v3<L: Llr>(
    token: X64V3Token,
    tree: &PolarTree,
    traversal: Traversal,
    channels: &[L],
    workspaces: &mut [ScWorkspace<L>],
    out_u: &mut [u8],
    results: &mut [Result<DecodeReport, Error>],
) -> bool {
    let n = tree.len();
    if n > MAX_N_V3_W16_I16 || channels.len() != n * 16 {
        return false;
    }
    let mut alpha = [0i16; 2 * MAX_N_V3_W16_I16 * 16];
    let mut beta = [0u8; MAX_N_V3_W16_I16 * 16];
    let mut pms = [0u64; 16];

    // Transpose-ingest 16 `i8` frames; abort without mutating callers if any sentinel appears.
    for lane in 0..16usize {
        let frame = &channels[lane * n..(lane + 1) * n];
        for (j, raw) in frame.iter().enumerate() {
            let Some(&v) = (raw as &dyn Any).downcast_ref::<i8>() else {
                return false;
            };
            if v == 127 || v == -127 {
                return false;
            }
            let clamped = v.clamp(-63, 63);
            alpha[(n + j) * 16 + lane] = i16::from(clamped);
        }
    }

    sc_soa_i16_v3_run(
        token,
        tree,
        traversal == Traversal::Fast,
        n,
        &mut alpha[..2 * n * 16],
        &mut beta[..n * 16],
        &mut pms,
    );
    finalize_soa_batch::<16, L>(n, &mut beta[..n * 16], workspaces, out_u, results, |lane| {
        PathMetric::Integer(pms[lane])
    });
    true
}

/// Try decoding a 32-frame chunk of `i8` channels using AVX-512 `i16` SoA SIMD (`N <= 256`).
#[cfg(all(feature = "simd512", target_arch = "x86_64"))]
pub(crate) fn try_sc_batch_i16_v4<L: Llr>(
    token: X64V4Token,
    tree: &PolarTree,
    traversal: Traversal,
    channels: &[L],
    workspaces: &mut [ScWorkspace<L>],
    out_u: &mut [u8],
    results: &mut [Result<DecodeReport, Error>],
) -> bool {
    let n = tree.len();
    if n > MAX_N_V4_W32_I16 || channels.len() != n * 32 {
        return false;
    }
    let mut alpha = [0i16; 2 * MAX_N_V4_W32_I16 * 32];
    let mut beta = [0u8; MAX_N_V4_W32_I16 * 32];
    let mut pms = [0u64; 32];

    for lane in 0..32usize {
        let frame = &channels[lane * n..(lane + 1) * n];
        for (j, raw) in frame.iter().enumerate() {
            let Some(&v) = (raw as &dyn Any).downcast_ref::<i8>() else {
                return false;
            };
            if v == 127 || v == -127 {
                return false;
            }
            alpha[(n + j) * 32 + lane] = i16::from(v.clamp(-63, 63));
        }
    }

    sc_soa_i16_v4_run(
        token,
        tree,
        traversal == Traversal::Fast,
        n,
        &mut alpha[..2 * n * 32],
        &mut beta[..n * 32],
        &mut pms,
    );
    finalize_soa_batch::<32, L>(n, &mut beta[..n * 32], workspaces, out_u, results, |lane| {
        PathMetric::Integer(pms[lane])
    });
    true
}

/// Try decoding an 8-frame chunk of `f32` channels using AVX2 `f32` SoA SIMD (`N <= 512`).
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub(crate) fn try_sc_batch_f32_v3<L: Llr>(
    token: X64V3Token,
    tree: &PolarTree,
    traversal: Traversal,
    channels: &[L],
    workspaces: &mut [ScWorkspace<L>],
    out_u: &mut [u8],
    results: &mut [Result<DecodeReport, Error>],
) -> bool {
    let n = tree.len();
    if n > MAX_N_V3_W8_32 || channels.len() != n * 8 {
        return false;
    }
    let mut alpha = [0.0f32; 2 * MAX_N_V3_W8_32 * 8];
    let mut beta = [0u8; MAX_N_V3_W8_32 * 8];
    let mut pms = [0.0f64; 8];

    for lane in 0..8usize {
        let frame = &channels[lane * n..(lane + 1) * n];
        for (j, raw) in frame.iter().enumerate() {
            let v = raw.to_f32();
            if v.is_infinite() {
                return false;
            }
            alpha[(n + j) * 8 + lane] = if v == 0.0 { 0.0 } else { v };
        }
    }

    sc_soa_f32_v3_run(
        token,
        tree,
        traversal == Traversal::Fast,
        n,
        &mut alpha[..2 * n * 8],
        &mut beta[..n * 8],
        &mut pms,
    );
    finalize_soa_batch::<8, L>(n, &mut beta[..n * 8], workspaces, out_u, results, |lane| {
        PathMetric::Real(pms[lane])
    });
    true
}

/// Try decoding a 16-frame chunk of `f32` channels using AVX-512 `f32` SoA SIMD (`N <= 256`).
#[cfg(all(feature = "simd512", target_arch = "x86_64"))]
pub(crate) fn try_sc_batch_f32_v4<L: Llr>(
    token: X64V4Token,
    tree: &PolarTree,
    traversal: Traversal,
    channels: &[L],
    workspaces: &mut [ScWorkspace<L>],
    out_u: &mut [u8],
    results: &mut [Result<DecodeReport, Error>],
) -> bool {
    let n = tree.len();
    if n > MAX_N_V4_W16_32 || channels.len() != n * 16 {
        return false;
    }
    let mut alpha = [0.0f32; 2 * MAX_N_V4_W16_32 * 16];
    let mut beta = [0u8; MAX_N_V4_W16_32 * 16];
    let mut pms = [0.0f64; 16];

    for lane in 0..16usize {
        let frame = &channels[lane * n..(lane + 1) * n];
        for (j, raw) in frame.iter().enumerate() {
            let v = raw.to_f32();
            if v.is_infinite() {
                return false;
            }
            alpha[(n + j) * 16 + lane] = if v == 0.0 { 0.0 } else { v };
        }
    }

    sc_soa_f32_v4_run(
        token,
        tree,
        traversal == Traversal::Fast,
        n,
        &mut alpha[..2 * n * 16],
        &mut beta[..n * 16],
        &mut pms,
    );
    finalize_soa_batch::<16, L>(n, &mut beta[..n * 16], workspaces, out_u, results, |lane| {
        PathMetric::Real(pms[lane])
    });
    true
}

/// Scatter codeword `x` from `beta`, run a single SoA involution `x -> u`,
/// and scatter `u` to callers (`workspaces` + `out_u`) without redundant per-lane transforms.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[inline]
fn finalize_soa_batch<const W: usize, L: Llr>(
    n: usize,
    beta: &mut [u8],
    workspaces: &mut [ScWorkspace<L>],
    out_u: &mut [u8],
    results: &mut [Result<DecodeReport, Error>],
    make_pm: impl Fn(usize) -> PathMetric,
) {
    for (lane, ws) in workspaces.iter_mut().take(W).enumerate() {
        for j in 0..n {
            ws.x_buf[j] = beta[j * W + lane];
        }
    }
    soa_polar_transform_u8::<W>(beta, n);
    for lane in 0..W {
        let ws = &mut workspaces[lane];
        let out = &mut out_u[lane * n..(lane + 1) * n];
        for j in 0..n {
            let b = beta[j * W + lane];
            ws.u_buf[j] = b;
            out[j] = b;
        }
        ws.has_output = true;
        results[lane] = Ok(DecodeReport {
            surviving_paths: 1,
            selected_rank: 0,
            path_metric: make_pm(lane),
        });
    }
}

/// In-place polar transform across `W` interleaved SoA byte lanes (`beta[coord * W + lane]`).
#[inline]
fn soa_polar_transform_u8<const W: usize>(beta: &mut [u8], n: usize) {
    let mut half = 1usize;
    while half < n {
        let block = half * 2;
        for chunk in beta.chunks_exact_mut(block * W) {
            let (left, right) = chunk.split_at_mut(half * W);
            for (l, &r) in left.iter_mut().zip(right.iter()) {
                *l ^= r;
            }
        }
        half <<= 1;
    }
}

#[inline]
fn add_pm_i16_mask<const W: usize>(pms: &mut [u64; W], mags: &[i16; W], mask: u32) {
    let mut m = mask;
    while m != 0 {
        let lane = m.trailing_zeros() as usize;
        m &= m - 1;
        pms[lane] += u64::from(mags[lane].unsigned_abs());
    }
}

#[inline]
fn add_pm_f32_mask<const W: usize>(pms: &mut [f64; W], mags: &[f32; W], mask: u32) {
    let mut m = mask;
    while m != 0 {
        let lane = m.trailing_zeros() as usize;
        m &= m - 1;
        pms[lane] += f64::from(mags[lane]);
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
fn sc_soa_i16_v3_run(
    _tok: X64V3Token,
    tree: &PolarTree,
    use_fast: bool,
    n: usize,
    alpha: &mut [i16],
    beta: &mut [u8],
    pms: &mut [u64; 16],
) {
    if use_fast {
        soa_fast_i16_v3(tree, 1, 0, n, alpha, beta, pms);
    } else {
        soa_canon_i16_v3(tree, 1, 0, n, alpha, beta, pms);
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[archmage::attune(v3, import_intrinsics)]
fn soa_canon_i16_v3(
    tree: &PolarTree,
    node_id: usize,
    offset: usize,
    size: usize,
    alpha: &mut [i16],
    beta: &mut [u8],
    pms: &mut [u64; 16],
) {
    let zero = _mm256_setzero_si256();
    let one_128 = _mm_set1_epi8(1);
    if size == 1 {
        let (vc, _) = alpha[16..32].as_chunks::<16>();
        let v = _mm256_loadu_si256(&vc[0]);
        let neg_mask = _mm256_cmpgt_epi16(zero, v);
        let packed = _mm_packs_epi16(
            _mm256_castsi256_si128(neg_mask),
            _mm256_extracti128_si256::<1>(neg_mask),
        );
        match tree.leaves()[offset] {
            LeafKind::Free => {
                let (hc, _) = beta[..16].as_chunks_mut::<16>();
                _mm_storeu_si128(&mut hc[0], _mm_and_si128(packed, one_128));
            }
            LeafKind::Static(val) => {
                let b_vec = _mm256_set1_epi16(i16::from(val));
                let want_neg = _mm256_cmpgt_epi16(b_vec, zero);
                let diff = _mm256_xor_si256(neg_mask, want_neg);
                let packed_d = _mm_packs_epi16(
                    _mm256_castsi256_si128(diff),
                    _mm256_extracti128_si256::<1>(diff),
                );
                #[allow(clippy::cast_sign_loss)]
                let mask = (_mm_movemask_epi8(packed_d) as u32) & 0xffff;
                if mask != 0 {
                    let mut mags = [0i16; 16];
                    _mm256_storeu_si256(&mut mags, _mm256_abs_epi16(v));
                    add_pm_i16_mask(pms, &mags, mask);
                }
                beta[..16].fill(val);
            }
            LeafKind::Dynamic { .. } => unreachable!("SoA rejects dynamic trees"),
        }
        return;
    }

    let half = size >> 1;
    let half_w = half * 16;
    let (child_alpha, parent_alpha) = alpha.split_at_mut(size * 16);
    let (a, b) = parent_alpha.split_at(half_w);
    let (beta_l, beta_r) = beta.split_at_mut(half_w);

    let (ac, _) = a.as_chunks::<16>();
    let (bc, _) = b.as_chunks::<16>();
    let (dc, _) = child_alpha[half_w..size * 16].as_chunks_mut::<16>();
    for ((a_v, b_v), d_v) in ac.iter().zip(bc).zip(dc) {
        let av = _mm256_loadu_si256(a_v);
        let bv = _mm256_loadu_si256(b_v);
        let m = _mm256_min_epi16(_mm256_abs_epi16(av), _mm256_abs_epi16(bv));
        let s = _mm256_srai_epi16::<15>(_mm256_xor_si256(av, bv));
        _mm256_storeu_si256(d_v, _mm256_sub_epi16(_mm256_xor_si256(m, s), s));
    }

    soa_canon_i16_v3(tree, node_id * 2, offset, half, child_alpha, beta_l, pms);

    let zero_left = tree.node(node_id * 2).is_all_zero_beta();
    let (dc2, _) = child_alpha[half_w..size * 16].as_chunks_mut::<16>();
    if zero_left {
        for ((a_v, b_v), d_v) in ac.iter().zip(bc).zip(dc2) {
            _mm256_storeu_si256(
                d_v,
                _mm256_add_epi16(_mm256_loadu_si256(b_v), _mm256_loadu_si256(a_v)),
            );
        }
    } else {
        let (blc, _) = beta_l.as_chunks::<16>();
        for (((a_v, b_v), bitc), d_v) in ac.iter().zip(bc).zip(blc).zip(dc2) {
            let av = _mm256_loadu_si256(a_v);
            let bv = _mm256_loadu_si256(b_v);
            let b_i16 = _mm256_cvtepu8_epi16(_mm_loadu_si128(bitc));
            let mask = _mm256_sub_epi16(zero, b_i16);
            let a_signed = _mm256_sub_epi16(_mm256_xor_si256(av, mask), mask);
            _mm256_storeu_si256(d_v, _mm256_add_epi16(bv, a_signed));
        }
    }

    soa_canon_i16_v3(
        tree,
        node_id * 2 + 1,
        offset + half,
        half,
        child_alpha,
        beta_r,
        pms,
    );

    if zero_left {
        beta_l.copy_from_slice(beta_r);
    } else {
        let (bl_chunks, _) = beta_l.as_chunks_mut::<16>();
        let (br_chunks, _) = beta_r.as_chunks::<16>();
        for (l, r) in bl_chunks.iter_mut().zip(br_chunks) {
            _mm_storeu_si128(l, _mm_xor_si128(_mm_loadu_si128(&*l), _mm_loadu_si128(r)));
        }
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[archmage::attune(v3, import_intrinsics)]
fn soa_fast_i16_v3(
    tree: &PolarTree,
    node_id: usize,
    offset: usize,
    size: usize,
    alpha: &mut [i16],
    beta: &mut [u8],
    pms: &mut [u64; 16],
) {
    let zero = _mm256_setzero_si256();
    let one_128 = _mm_set1_epi8(1);
    let node = tree.node(node_id);
    match node.kind {
        NodeKind::Rate0 => {
            let beta_c = tree.const_beta(node_id, size);
            let (vc, _) = alpha[size * 16..size * 32].as_chunks::<16>();
            let (bc, _) = beta.as_chunks_mut::<16>();
            let mut acc_lo = _mm256_setzero_si256();
            let mut acc_hi = _mm256_setzero_si256();
            for ((v_arr, b_dst), &b_val) in vc.iter().zip(bc).zip(beta_c) {
                let v = _mm256_loadu_si256(v_arr);
                let sa = _mm256_srai_epi16::<15>(v);
                let abs_v = _mm256_abs_epi16(v);
                let want = _mm256_set1_epi16(-i16::from(b_val));
                let term = _mm256_and_si256(abs_v, _mm256_xor_si256(sa, want));
                acc_lo =
                    _mm256_add_epi32(acc_lo, _mm256_cvtepu16_epi32(_mm256_castsi256_si128(term)));
                acc_hi = _mm256_add_epi32(
                    acc_hi,
                    _mm256_cvtepu16_epi32(_mm256_extracti128_si256::<1>(term)),
                );
                b_dst.fill(b_val);
            }
            let mut lo = [0i32; 8];
            let mut hi = [0i32; 8];
            _mm256_storeu_si256(&mut lo, acc_lo);
            _mm256_storeu_si256(&mut hi, acc_hi);
            for i in 0..8 {
                #[allow(clippy::cast_sign_loss)]
                {
                    pms[i] += u64::from(lo[i] as u32);
                    pms[8 + i] += u64::from(hi[i] as u32);
                }
            }
        }
        NodeKind::Rep => {
            let beta0 = tree.const_beta(node_id, size);
            let (vc, _) = alpha[size * 16..size * 32].as_chunks::<16>();
            let mut c0_lo = _mm256_setzero_si256();
            let mut c0_hi = _mm256_setzero_si256();
            let mut c1_lo = _mm256_setzero_si256();
            let mut c1_hi = _mm256_setzero_si256();
            for (v_arr, &b0) in vc.iter().zip(beta0) {
                let v = _mm256_loadu_si256(v_arr);
                let sa = _mm256_srai_epi16::<15>(v);
                let abs_v = _mm256_abs_epi16(v);
                let want = _mm256_set1_epi16(-i16::from(b0));
                let t0 = _mm256_and_si256(abs_v, _mm256_xor_si256(sa, want));
                let t1 = _mm256_sub_epi16(abs_v, t0);
                c0_lo = _mm256_add_epi32(c0_lo, _mm256_cvtepu16_epi32(_mm256_castsi256_si128(t0)));
                c0_hi = _mm256_add_epi32(
                    c0_hi,
                    _mm256_cvtepu16_epi32(_mm256_extracti128_si256::<1>(t0)),
                );
                c1_lo = _mm256_add_epi32(c1_lo, _mm256_cvtepu16_epi32(_mm256_castsi256_si128(t1)));
                c1_hi = _mm256_add_epi32(
                    c1_hi,
                    _mm256_cvtepu16_epi32(_mm256_extracti128_si256::<1>(t1)),
                );
            }
            let mut l0 = [0i32; 8];
            let mut h0 = [0i32; 8];
            let mut l1 = [0i32; 8];
            let mut h1 = [0i32; 8];
            _mm256_storeu_si256(&mut l0, c0_lo);
            _mm256_storeu_si256(&mut h0, c0_hi);
            _mm256_storeu_si256(&mut l1, c1_lo);
            _mm256_storeu_si256(&mut h1, c1_hi);
            let mut flips = [0u8; 16];
            for i in 0..8 {
                #[allow(clippy::cast_sign_loss)]
                let a0 = u64::from(l0[i] as u32);
                #[allow(clippy::cast_sign_loss)]
                let a1 = u64::from(l1[i] as u32);
                if a1 < a0 {
                    flips[i] = 1;
                    pms[i] += a1;
                } else {
                    pms[i] += a0;
                }
                #[allow(clippy::cast_sign_loss)]
                let b0 = u64::from(h0[i] as u32);
                #[allow(clippy::cast_sign_loss)]
                let b1 = u64::from(h1[i] as u32);
                if b1 < b0 {
                    flips[8 + i] = 1;
                    pms[8 + i] += b1;
                } else {
                    pms[8 + i] += b0;
                }
            }
            let flip_v = _mm_loadu_si128(&flips);
            let (bc, _) = beta.as_chunks_mut::<16>();
            for (b_dst, &b0) in bc.iter_mut().zip(beta0) {
                let res = if b0 == 0 {
                    flip_v
                } else {
                    _mm_xor_si128(flip_v, one_128)
                };
                _mm_storeu_si128(b_dst, res);
            }
        }
        NodeKind::Rate1 => {
            let (vc, _) = alpha[size * 16..size * 32].as_chunks::<16>();
            let (bc, _) = beta.as_chunks_mut::<16>();
            let mut zero_any = zero;
            for (v_arr, b_dst) in vc.iter().zip(bc) {
                let v = _mm256_loadu_si256(v_arr);
                zero_any = _mm256_or_si256(zero_any, _mm256_cmpeq_epi16(v, zero));
                let neg_mask = _mm256_cmpgt_epi16(zero, v);
                let packed = _mm_packs_epi16(
                    _mm256_castsi256_si128(neg_mask),
                    _mm256_extracti128_si256::<1>(neg_mask),
                );
                _mm_storeu_si128(b_dst, _mm_and_si128(packed, one_128));
            }
            if _mm256_testz_si256(zero_any, zero_any) == 0 {
                // Any zero LLR falls back cleanly to exact canonical SoA for bit-identity.
                soa_canon_i16_v3(tree, node_id, offset, size, alpha, beta, pms);
            }
        }
        NodeKind::Spc { parity } => {
            let (vc, _) = alpha[size * 16..size * 32].as_chunks::<16>();
            let (bc, _) = beta.as_chunks_mut::<16>();
            let mut min1 = _mm256_set1_epi16(I16_FINITE_MAX + 1);
            let mut min2 = _mm256_set1_epi16(I16_FINITE_MAX + 1);
            let mut argmin = zero;
            let mut par = _mm_setzero_si128();
            for (j, (v_arr, b_dst)) in vc.iter().zip(bc).enumerate() {
                let v = _mm256_loadu_si256(v_arr);
                let neg_mask = _mm256_cmpgt_epi16(zero, v);
                let packed = _mm_and_si128(
                    _mm_packs_epi16(
                        _mm256_castsi256_si128(neg_mask),
                        _mm256_extracti128_si256::<1>(neg_mask),
                    ),
                    one_128,
                );
                _mm_storeu_si128(b_dst, packed);
                par = _mm_xor_si128(par, packed);
                let mag = _mm256_abs_epi16(v);
                let lt1 = _mm256_cmpgt_epi16(min1, mag);
                let lt2 = _mm256_andnot_si256(lt1, _mm256_cmpgt_epi16(min2, mag));
                min2 = _mm256_blendv_epi8(min2, mag, lt2);
                min2 = _mm256_blendv_epi8(min2, min1, lt1);
                min1 = _mm256_blendv_epi8(min1, mag, lt1);
                #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
                let j_vec = _mm256_set1_epi16(j as i16);
                argmin = _mm256_blendv_epi8(argmin, j_vec, lt1);
            }
            let req = _mm_xor_si128(par, _mm_set1_epi8(parity as i8));
            let req_i16 = _mm256_cvtepu8_epi16(req);
            let req_mask = _mm256_cmpgt_epi16(req_i16, zero);
            let tie_bad = _mm256_or_si256(
                _mm256_cmpeq_epi16(min2, zero),
                _mm256_and_si256(req_mask, _mm256_cmpeq_epi16(min1, min2)),
            );
            if _mm256_testz_si256(tie_bad, tie_bad) == 0 {
                soa_canon_i16_v3(tree, node_id, offset, size, alpha, beta, pms);
                return;
            }
            let mut req_arr = [0u8; 16];
            let mut idx_arr = [0i16; 16];
            let mut m1_arr = [0i16; 16];
            _mm_storeu_si128(&mut req_arr, req);
            _mm256_storeu_si256(&mut idx_arr, argmin);
            _mm256_storeu_si256(&mut m1_arr, min1);
            for lane in 0..16usize {
                if req_arr[lane] != 0 {
                    #[allow(clippy::cast_sign_loss)]
                    let j = idx_arr[lane] as usize;
                    beta[j * 16 + lane] ^= 1;
                    pms[lane] += u64::from(m1_arr[lane].unsigned_abs());
                }
            }
        }
        NodeKind::Internal
        | NodeKind::Type1
        | NodeKind::Type2
        | NodeKind::Type3 { .. }
        | NodeKind::Type4 { .. }
        | NodeKind::Type5 => {
            if size == 1 {
                soa_canon_i16_v3(tree, node_id, offset, size, alpha, beta, pms);
                return;
            }
            let half = size >> 1;
            let half_w = half * 16;
            let left_id = node_id * 2;
            let left_node = tree.node(left_id);
            let (child_alpha, parent_alpha) = alpha.split_at_mut(size * 16);
            let (a, b) = parent_alpha.split_at(half_w);
            let (beta_l, beta_r) = beta.split_at_mut(half_w);

            if left_node.kind == NodeKind::Rate0 && left_node.is_all_zero_beta() {
                let (ac, _) = a.as_chunks::<16>();
                let (bc, _) = b.as_chunks::<16>();
                let (dc, _) = child_alpha[half_w..size * 16].as_chunks_mut::<16>();
                let mut acc_lo = _mm256_setzero_si256();
                let mut acc_hi = _mm256_setzero_si256();
                for ((a_v, b_v), d_v) in ac.iter().zip(bc).zip(dc) {
                    let av = _mm256_loadu_si256(a_v);
                    let bv = _mm256_loadu_si256(b_v);
                    _mm256_storeu_si256(d_v, _mm256_add_epi16(bv, av));
                    let m = _mm256_min_epi16(_mm256_abs_epi16(av), _mm256_abs_epi16(bv));
                    let diff = _mm256_srai_epi16::<15>(_mm256_xor_si256(av, bv));
                    let term = _mm256_and_si256(m, diff);
                    acc_lo = _mm256_add_epi32(
                        acc_lo,
                        _mm256_cvtepu16_epi32(_mm256_castsi256_si128(term)),
                    );
                    acc_hi = _mm256_add_epi32(
                        acc_hi,
                        _mm256_cvtepu16_epi32(_mm256_extracti128_si256::<1>(term)),
                    );
                }
                let mut lo = [0i32; 8];
                let mut hi = [0i32; 8];
                _mm256_storeu_si256(&mut lo, acc_lo);
                _mm256_storeu_si256(&mut hi, acc_hi);
                for i in 0..8 {
                    #[allow(clippy::cast_sign_loss)]
                    {
                        pms[i] += u64::from(lo[i] as u32);
                        pms[8 + i] += u64::from(hi[i] as u32);
                    }
                }
                soa_fast_i16_v3(
                    tree,
                    node_id * 2 + 1,
                    offset + half,
                    half,
                    child_alpha,
                    beta_r,
                    pms,
                );
                beta_l.copy_from_slice(beta_r);
                return;
            }

            let (ac, _) = a.as_chunks::<16>();
            let (bc, _) = b.as_chunks::<16>();
            let (dc, _) = child_alpha[half_w..size * 16].as_chunks_mut::<16>();
            for ((a_v, b_v), d_v) in ac.iter().zip(bc).zip(dc) {
                let av = _mm256_loadu_si256(a_v);
                let bv = _mm256_loadu_si256(b_v);
                let m = _mm256_min_epi16(_mm256_abs_epi16(av), _mm256_abs_epi16(bv));
                let s = _mm256_srai_epi16::<15>(_mm256_xor_si256(av, bv));
                _mm256_storeu_si256(d_v, _mm256_sub_epi16(_mm256_xor_si256(m, s), s));
            }
            soa_fast_i16_v3(tree, left_id, offset, half, child_alpha, beta_l, pms);

            let zero_left = left_node.is_all_zero_beta();
            let (dc2, _) = child_alpha[half_w..size * 16].as_chunks_mut::<16>();
            if zero_left {
                for ((a_v, b_v), d_v) in ac.iter().zip(bc).zip(dc2) {
                    _mm256_storeu_si256(
                        d_v,
                        _mm256_add_epi16(_mm256_loadu_si256(b_v), _mm256_loadu_si256(a_v)),
                    );
                }
            } else {
                let (blc, _) = beta_l.as_chunks::<16>();
                for (((a_v, b_v), bitc), d_v) in ac.iter().zip(bc).zip(blc).zip(dc2) {
                    let av = _mm256_loadu_si256(a_v);
                    let bv = _mm256_loadu_si256(b_v);
                    let b_i16 = _mm256_cvtepu8_epi16(_mm_loadu_si128(bitc));
                    let mask = _mm256_sub_epi16(zero, b_i16);
                    let a_signed = _mm256_sub_epi16(_mm256_xor_si256(av, mask), mask);
                    _mm256_storeu_si256(d_v, _mm256_add_epi16(bv, a_signed));
                }
            }

            soa_fast_i16_v3(
                tree,
                node_id * 2 + 1,
                offset + half,
                half,
                child_alpha,
                beta_r,
                pms,
            );
            if zero_left {
                beta_l.copy_from_slice(beta_r);
            } else {
                let (bl_chunks, _) = beta_l.as_chunks_mut::<16>();
                let (br_chunks, _) = beta_r.as_chunks::<16>();
                for (l, r) in bl_chunks.iter_mut().zip(br_chunks) {
                    _mm_storeu_si128(l, _mm_xor_si128(_mm_loadu_si128(&*l), _mm_loadu_si128(r)));
                }
            }
        }
    }
}

#[cfg(all(feature = "simd512", target_arch = "x86_64"))]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
fn sc_soa_i16_v4_run(
    _tok: X64V4Token,
    tree: &PolarTree,
    use_fast: bool,
    n: usize,
    alpha: &mut [i16],
    beta: &mut [u8],
    pms: &mut [u64; 32],
) {
    if use_fast {
        soa_fast_i16_v4(tree, 1, 0, n, alpha, beta, pms);
    } else {
        soa_canon_i16_v4(tree, 1, 0, n, alpha, beta, pms);
    }
}

#[cfg(all(feature = "simd512", target_arch = "x86_64"))]
#[archmage::attune(v4, import_intrinsics)]
fn soa_canon_i16_v4(
    tree: &PolarTree,
    node_id: usize,
    offset: usize,
    size: usize,
    alpha: &mut [i16],
    beta: &mut [u8],
    pms: &mut [u64; 32],
) {
    let zero = _mm512_setzero_si512();
    let one_256 = _mm256_set1_epi8(1);
    if size == 1 {
        let (vc, _) = alpha[32..64].as_chunks::<32>();
        let v = _mm512_loadu_epi16(&vc[0]);
        let neg_mask = _mm512_cmplt_epi16_mask(v, zero);
        match tree.leaves()[offset] {
            LeafKind::Free => {
                let (hc, _) = beta[..32].as_chunks_mut::<32>();
                _mm256_storeu_si256(&mut hc[0], _mm256_maskz_mov_epi8(neg_mask, one_256));
            }
            LeafKind::Static(val) => {
                let want_mask = if val == 0 { 0u32 } else { u32::MAX };
                let mut diff = neg_mask ^ want_mask;
                if diff != 0 {
                    let mut mags = [0i16; 32];
                    _mm512_storeu_epi16(&mut mags, _mm512_abs_epi16(v));
                    while diff != 0 {
                        let lane = diff.trailing_zeros() as usize;
                        diff &= diff - 1;
                        pms[lane] += u64::from(mags[lane].unsigned_abs());
                    }
                }
                beta[..32].fill(val);
            }
            LeafKind::Dynamic { .. } => unreachable!(),
        }
        return;
    }

    let half = size >> 1;
    let half_w = half * 32;
    let (child_alpha, parent_alpha) = alpha.split_at_mut(size * 32);
    let (a, b) = parent_alpha.split_at(half_w);
    let (beta_l, beta_r) = beta.split_at_mut(half_w);

    let (ac, _) = a.as_chunks::<32>();
    let (bc, _) = b.as_chunks::<32>();
    let (dc, _) = child_alpha[half_w..size * 32].as_chunks_mut::<32>();
    for ((a_v, b_v), d_v) in ac.iter().zip(bc).zip(dc) {
        let av = _mm512_loadu_epi16(a_v);
        let bv = _mm512_loadu_epi16(b_v);
        let m = _mm512_min_epi16(_mm512_abs_epi16(av), _mm512_abs_epi16(bv));
        let s = _mm512_srai_epi16::<15>(_mm512_xor_si512(av, bv));
        _mm512_storeu_epi16(d_v, _mm512_sub_epi16(_mm512_xor_si512(m, s), s));
    }

    soa_canon_i16_v4(tree, node_id * 2, offset, half, child_alpha, beta_l, pms);

    let zero_left = tree.node(node_id * 2).is_all_zero_beta();
    let (dc2, _) = child_alpha[half_w..size * 32].as_chunks_mut::<32>();
    if zero_left {
        for ((a_v, b_v), d_v) in ac.iter().zip(bc).zip(dc2) {
            _mm512_storeu_epi16(
                d_v,
                _mm512_add_epi16(_mm512_loadu_epi16(b_v), _mm512_loadu_epi16(a_v)),
            );
        }
    } else {
        let (blc, _) = beta_l.as_chunks::<32>();
        for (((a_v, b_v), bitc), d_v) in ac.iter().zip(bc).zip(blc).zip(dc2) {
            let av = _mm512_loadu_epi16(a_v);
            let bv = _mm512_loadu_epi16(b_v);
            let b_i16 = _mm512_cvtepu8_epi16(_mm256_loadu_si256(bitc));
            let mask = _mm512_sub_epi16(zero, b_i16);
            let a_signed = _mm512_sub_epi16(_mm512_xor_si512(av, mask), mask);
            _mm512_storeu_epi16(d_v, _mm512_add_epi16(bv, a_signed));
        }
    }

    soa_canon_i16_v4(
        tree,
        node_id * 2 + 1,
        offset + half,
        half,
        child_alpha,
        beta_r,
        pms,
    );

    if zero_left {
        beta_l.copy_from_slice(beta_r);
    } else {
        let (bl_chunks, _) = beta_l.as_chunks_mut::<32>();
        let (br_chunks, _) = beta_r.as_chunks::<32>();
        for (l, r) in bl_chunks.iter_mut().zip(br_chunks) {
            _mm256_storeu_si256(
                l,
                _mm256_xor_si256(_mm256_loadu_si256(&*l), _mm256_loadu_si256(r)),
            );
        }
    }
}

#[cfg(all(feature = "simd512", target_arch = "x86_64"))]
#[archmage::attune(v4, import_intrinsics)]
fn soa_fast_i16_v4(
    tree: &PolarTree,
    node_id: usize,
    offset: usize,
    size: usize,
    alpha: &mut [i16],
    beta: &mut [u8],
    pms: &mut [u64; 32],
) {
    let zero = _mm512_setzero_si512();
    let one_256 = _mm256_set1_epi8(1);
    let node = tree.node(node_id);
    match node.kind {
        NodeKind::Rate0 => {
            let beta_c = tree.const_beta(node_id, size);
            let (vc, _) = alpha[size * 32..size * 64].as_chunks::<32>();
            let (bc, _) = beta.as_chunks_mut::<32>();
            let mut acc_lo = _mm512_setzero_si512();
            let mut acc_hi = _mm512_setzero_si512();
            for ((v_arr, b_dst), &b_val) in vc.iter().zip(bc).zip(beta_c) {
                let v = _mm512_loadu_epi16(v_arr);
                let sa = _mm512_srai_epi16::<15>(v);
                let abs_v = _mm512_abs_epi16(v);
                let want = _mm512_set1_epi16(-i16::from(b_val));
                let term = _mm512_and_si512(abs_v, _mm512_xor_si512(sa, want));
                acc_lo =
                    _mm512_add_epi32(acc_lo, _mm512_cvtepu16_epi32(_mm512_castsi512_si256(term)));
                acc_hi = _mm512_add_epi32(
                    acc_hi,
                    _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64::<1>(term)),
                );
                b_dst.fill(b_val);
            }
            let mut lo = [0i32; 16];
            let mut hi = [0i32; 16];
            _mm512_storeu_epi32(&mut lo, acc_lo);
            _mm512_storeu_epi32(&mut hi, acc_hi);
            for i in 0..16 {
                #[allow(clippy::cast_sign_loss)]
                {
                    pms[i] += u64::from(lo[i] as u32);
                    pms[16 + i] += u64::from(hi[i] as u32);
                }
            }
        }
        NodeKind::Rep => {
            let beta0 = tree.const_beta(node_id, size);
            let (vc, _) = alpha[size * 32..size * 64].as_chunks::<32>();
            let mut c0_lo = _mm512_setzero_si512();
            let mut c0_hi = _mm512_setzero_si512();
            let mut c1_lo = _mm512_setzero_si512();
            let mut c1_hi = _mm512_setzero_si512();
            for (v_arr, &b0) in vc.iter().zip(beta0) {
                let v = _mm512_loadu_epi16(v_arr);
                let sa = _mm512_srai_epi16::<15>(v);
                let abs_v = _mm512_abs_epi16(v);
                let want = _mm512_set1_epi16(-i16::from(b0));
                let t0 = _mm512_and_si512(abs_v, _mm512_xor_si512(sa, want));
                let t1 = _mm512_sub_epi16(abs_v, t0);
                c0_lo = _mm512_add_epi32(c0_lo, _mm512_cvtepu16_epi32(_mm512_castsi512_si256(t0)));
                c0_hi = _mm512_add_epi32(
                    c0_hi,
                    _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64::<1>(t0)),
                );
                c1_lo = _mm512_add_epi32(c1_lo, _mm512_cvtepu16_epi32(_mm512_castsi512_si256(t1)));
                c1_hi = _mm512_add_epi32(
                    c1_hi,
                    _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64::<1>(t1)),
                );
            }
            let mut l0 = [0i32; 16];
            let mut h0 = [0i32; 16];
            let mut l1 = [0i32; 16];
            let mut h1 = [0i32; 16];
            _mm512_storeu_epi32(&mut l0, c0_lo);
            _mm512_storeu_epi32(&mut h0, c0_hi);
            _mm512_storeu_epi32(&mut l1, c1_lo);
            _mm512_storeu_epi32(&mut h1, c1_hi);
            let mut flips = [0u8; 32];
            for i in 0..16 {
                #[allow(clippy::cast_sign_loss)]
                let a0 = u64::from(l0[i] as u32);
                #[allow(clippy::cast_sign_loss)]
                let a1 = u64::from(l1[i] as u32);
                if a1 < a0 {
                    flips[i] = 1;
                    pms[i] += a1;
                } else {
                    pms[i] += a0;
                }
                #[allow(clippy::cast_sign_loss)]
                let b0 = u64::from(h0[i] as u32);
                #[allow(clippy::cast_sign_loss)]
                let b1 = u64::from(h1[i] as u32);
                if b1 < b0 {
                    flips[16 + i] = 1;
                    pms[16 + i] += b1;
                } else {
                    pms[16 + i] += b0;
                }
            }
            let flip_v = _mm256_loadu_si256(&flips);
            let (bc, _) = beta.as_chunks_mut::<32>();
            for (b_dst, &b0) in bc.iter_mut().zip(beta0) {
                let res = if b0 == 0 {
                    flip_v
                } else {
                    _mm256_xor_si256(flip_v, one_256)
                };
                _mm256_storeu_si256(b_dst, res);
            }
        }
        NodeKind::Rate1 => {
            let (vc, _) = alpha[size * 32..size * 64].as_chunks::<32>();
            let (bc, _) = beta.as_chunks_mut::<32>();
            let mut zero_mask = 0u32;
            for (v_arr, b_dst) in vc.iter().zip(bc) {
                let v = _mm512_loadu_epi16(v_arr);
                zero_mask |= _mm512_cmpeq_epi16_mask(v, zero);
                let neg_mask = _mm512_cmplt_epi16_mask(v, zero);
                _mm256_storeu_si256(b_dst, _mm256_maskz_mov_epi8(neg_mask, one_256));
            }
            if zero_mask != 0 {
                soa_canon_i16_v4(tree, node_id, offset, size, alpha, beta, pms);
            }
        }
        NodeKind::Spc { parity } => {
            let (vc, _) = alpha[size * 32..size * 64].as_chunks::<32>();
            let (bc, _) = beta.as_chunks_mut::<32>();
            let mut min1 = _mm512_set1_epi16(I16_FINITE_MAX + 1);
            let mut min2 = _mm512_set1_epi16(I16_FINITE_MAX + 1);
            let mut argmin = zero;
            let mut par = 0u32;
            for (j, (v_arr, b_dst)) in vc.iter().zip(bc).enumerate() {
                let v = _mm512_loadu_epi16(v_arr);
                let neg_mask = _mm512_cmplt_epi16_mask(v, zero);
                _mm256_storeu_si256(b_dst, _mm256_maskz_mov_epi8(neg_mask, one_256));
                par ^= neg_mask;
                let mag = _mm512_abs_epi16(v);
                let lt1 = _mm512_cmpgt_epi16_mask(min1, mag);
                let lt2 = (!lt1) & _mm512_cmpgt_epi16_mask(min2, mag);
                min2 = _mm512_mask_mov_epi16(min2, lt2, mag);
                min2 = _mm512_mask_mov_epi16(min2, lt1, min1);
                min1 = _mm512_mask_mov_epi16(min1, lt1, mag);
                #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
                let j_vec = _mm512_set1_epi16(j as i16);
                argmin = _mm512_mask_mov_epi16(argmin, lt1, j_vec);
            }
            let req = par ^ (if parity == 0 { 0u32 } else { u32::MAX });
            let tie_bad =
                _mm512_cmpeq_epi16_mask(min2, zero) | (req & _mm512_cmpeq_epi16_mask(min1, min2));
            if tie_bad != 0 {
                soa_canon_i16_v4(tree, node_id, offset, size, alpha, beta, pms);
                return;
            }
            let mut idx_arr = [0i16; 32];
            let mut m1_arr = [0i16; 32];
            _mm512_storeu_epi16(&mut idx_arr, argmin);
            _mm512_storeu_epi16(&mut m1_arr, min1);
            let mut r = req;
            while r != 0 {
                let lane = r.trailing_zeros() as usize;
                r &= r - 1;
                #[allow(clippy::cast_sign_loss)]
                let j = idx_arr[lane] as usize;
                beta[j * 32 + lane] ^= 1;
                pms[lane] += u64::from(m1_arr[lane].unsigned_abs());
            }
        }
        NodeKind::Internal
        | NodeKind::Type1
        | NodeKind::Type2
        | NodeKind::Type3 { .. }
        | NodeKind::Type4 { .. }
        | NodeKind::Type5 => {
            if size == 1 {
                soa_canon_i16_v4(tree, node_id, offset, size, alpha, beta, pms);
                return;
            }
            let half = size >> 1;
            let half_w = half * 32;
            let left_id = node_id * 2;
            let left_node = tree.node(left_id);
            let (child_alpha, parent_alpha) = alpha.split_at_mut(size * 32);
            let (a, b) = parent_alpha.split_at(half_w);
            let (beta_l, beta_r) = beta.split_at_mut(half_w);

            if left_node.kind == NodeKind::Rate0 && left_node.is_all_zero_beta() {
                let (ac, _) = a.as_chunks::<32>();
                let (bc, _) = b.as_chunks::<32>();
                let (dc, _) = child_alpha[half_w..size * 32].as_chunks_mut::<32>();
                let mut acc_lo = _mm512_setzero_si512();
                let mut acc_hi = _mm512_setzero_si512();
                for ((a_v, b_v), d_v) in ac.iter().zip(bc).zip(dc) {
                    let av = _mm512_loadu_epi16(a_v);
                    let bv = _mm512_loadu_epi16(b_v);
                    _mm512_storeu_epi16(d_v, _mm512_add_epi16(bv, av));
                    let m = _mm512_min_epi16(_mm512_abs_epi16(av), _mm512_abs_epi16(bv));
                    let diff = _mm512_srai_epi16::<15>(_mm512_xor_si512(av, bv));
                    let term = _mm512_and_si512(m, diff);
                    acc_lo = _mm512_add_epi32(
                        acc_lo,
                        _mm512_cvtepu16_epi32(_mm512_castsi512_si256(term)),
                    );
                    acc_hi = _mm512_add_epi32(
                        acc_hi,
                        _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64::<1>(term)),
                    );
                }
                let mut lo = [0i32; 16];
                let mut hi = [0i32; 16];
                _mm512_storeu_epi32(&mut lo, acc_lo);
                _mm512_storeu_epi32(&mut hi, acc_hi);
                for i in 0..16 {
                    #[allow(clippy::cast_sign_loss)]
                    {
                        pms[i] += u64::from(lo[i] as u32);
                        pms[16 + i] += u64::from(hi[i] as u32);
                    }
                }
                soa_fast_i16_v4(
                    tree,
                    node_id * 2 + 1,
                    offset + half,
                    half,
                    child_alpha,
                    beta_r,
                    pms,
                );
                beta_l.copy_from_slice(beta_r);
                return;
            }

            let (ac, _) = a.as_chunks::<32>();
            let (bc, _) = b.as_chunks::<32>();
            let (dc, _) = child_alpha[half_w..size * 32].as_chunks_mut::<32>();
            for ((a_v, b_v), d_v) in ac.iter().zip(bc).zip(dc) {
                let av = _mm512_loadu_epi16(a_v);
                let bv = _mm512_loadu_epi16(b_v);
                let m = _mm512_min_epi16(_mm512_abs_epi16(av), _mm512_abs_epi16(bv));
                let s = _mm512_srai_epi16::<15>(_mm512_xor_si512(av, bv));
                _mm512_storeu_epi16(d_v, _mm512_sub_epi16(_mm512_xor_si512(m, s), s));
            }
            soa_fast_i16_v4(tree, left_id, offset, half, child_alpha, beta_l, pms);

            let zero_left = left_node.is_all_zero_beta();
            let (dc2, _) = child_alpha[half_w..size * 32].as_chunks_mut::<32>();
            if zero_left {
                for ((a_v, b_v), d_v) in ac.iter().zip(bc).zip(dc2) {
                    _mm512_storeu_epi16(
                        d_v,
                        _mm512_add_epi16(_mm512_loadu_epi16(b_v), _mm512_loadu_epi16(a_v)),
                    );
                }
            } else {
                let (blc, _) = beta_l.as_chunks::<32>();
                for (((a_v, b_v), bitc), d_v) in ac.iter().zip(bc).zip(blc).zip(dc2) {
                    let av = _mm512_loadu_epi16(a_v);
                    let bv = _mm512_loadu_epi16(b_v);
                    let b_i16 = _mm512_cvtepu8_epi16(_mm256_loadu_si256(bitc));
                    let mask = _mm512_sub_epi16(zero, b_i16);
                    let a_signed = _mm512_sub_epi16(_mm512_xor_si512(av, mask), mask);
                    _mm512_storeu_epi16(d_v, _mm512_add_epi16(bv, a_signed));
                }
            }

            soa_fast_i16_v4(
                tree,
                node_id * 2 + 1,
                offset + half,
                half,
                child_alpha,
                beta_r,
                pms,
            );
            if zero_left {
                beta_l.copy_from_slice(beta_r);
            } else {
                let (bl_chunks, _) = beta_l.as_chunks_mut::<32>();
                let (br_chunks, _) = beta_r.as_chunks::<32>();
                for (l, r) in bl_chunks.iter_mut().zip(br_chunks) {
                    _mm256_storeu_si256(
                        l,
                        _mm256_xor_si256(_mm256_loadu_si256(&*l), _mm256_loadu_si256(r)),
                    );
                }
            }
        }
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
fn sc_soa_f32_v3_run(
    _tok: X64V3Token,
    tree: &PolarTree,
    use_fast: bool,
    n: usize,
    alpha: &mut [f32],
    beta: &mut [u8],
    pms: &mut [f64; 8],
) {
    if use_fast {
        soa_fast_f32_v3(tree, 1, 0, n, alpha, beta, pms);
    } else {
        soa_canon_f32_v3(tree, 1, 0, n, alpha, beta, pms);
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[archmage::attune(v3, import_intrinsics)]
fn soa_canon_f32_v3(
    tree: &PolarTree,
    node_id: usize,
    offset: usize,
    size: usize,
    alpha: &mut [f32],
    beta: &mut [u8],
    pms: &mut [f64; 8],
) {
    let zero_f = _mm256_setzero_ps();
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
    let sign_mask = _mm256_castsi256_ps(_mm256_set1_epi32(i32::MIN));
    let fmax = _mm256_set1_ps(f32::MAX);
    let neg_fmax = _mm256_set1_ps(-f32::MAX);
    if size == 1 {
        let (vc, _) = alpha[8..16].as_chunks::<8>();
        let v = _mm256_loadu_ps(&vc[0]);
        #[allow(clippy::cast_sign_loss)]
        let neg_mask = (_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(v, zero_f)) as u32) & 0xff;
        match tree.leaves()[offset] {
            LeafKind::Free => {
                for (lane, dst) in beta.iter_mut().enumerate().take(8) {
                    *dst = ((neg_mask >> lane) & 1) as u8;
                }
            }
            LeafKind::Static(val) => {
                let diff = neg_mask ^ (if val == 0 { 0 } else { 0xff });
                if diff != 0 {
                    let mut mags = [0.0f32; 8];
                    _mm256_storeu_ps(&mut mags, _mm256_and_ps(v, abs_mask));
                    add_pm_f32_mask(pms, &mags, diff);
                }
                beta[..8].fill(val);
            }
            LeafKind::Dynamic { .. } => unreachable!(),
        }
        return;
    }

    let half = size >> 1;
    let half_w = half * 8;
    let (child_alpha, parent_alpha) = alpha.split_at_mut(size * 8);
    let (a, b) = parent_alpha.split_at(half_w);
    let (beta_l, beta_r) = beta.split_at_mut(half_w);

    let (ac, _) = a.as_chunks::<8>();
    let (bc, _) = b.as_chunks::<8>();
    let (dc, _) = child_alpha[half_w..size * 8].as_chunks_mut::<8>();
    for ((a_v, b_v), d_v) in ac.iter().zip(bc).zip(dc) {
        let av = _mm256_loadu_ps(a_v);
        let bv = _mm256_loadu_ps(b_v);
        let m = _mm256_min_ps(_mm256_and_ps(av, abs_mask), _mm256_and_ps(bv, abs_mask));
        let sign = _mm256_and_ps(_mm256_xor_ps(av, bv), sign_mask);
        let nz = _mm256_cmp_ps::<_CMP_NEQ_OQ>(m, zero_f);
        _mm256_storeu_ps(d_v, _mm256_or_ps(m, _mm256_and_ps(sign, nz)));
    }

    soa_canon_f32_v3(tree, node_id * 2, offset, half, child_alpha, beta_l, pms);

    let zero_left = tree.node(node_id * 2).is_all_zero_beta();
    let (dc2, _) = child_alpha[half_w..size * 8].as_chunks_mut::<8>();
    if zero_left {
        for ((a_v, b_v), d_v) in ac.iter().zip(bc).zip(dc2) {
            let norm = _mm256_add_ps(
                _mm256_add_ps(_mm256_loadu_ps(b_v), _mm256_loadu_ps(a_v)),
                zero_f,
            );
            _mm256_storeu_ps(d_v, _mm256_max_ps(_mm256_min_ps(norm, fmax), neg_fmax));
        }
    } else {
        let (blc, _) = beta_l.as_chunks::<8>();
        for (((a_v, b_v), bitc), d_v) in ac.iter().zip(bc).zip(blc).zip(dc2) {
            let av = _mm256_loadu_ps(a_v);
            let bv = _mm256_loadu_ps(b_v);
            let b_i32 = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(i64::from_le_bytes(*bitc)));
            let sign = _mm256_castsi256_ps(_mm256_slli_epi32::<31>(b_i32));
            let norm = _mm256_add_ps(_mm256_add_ps(bv, _mm256_xor_ps(av, sign)), zero_f);
            _mm256_storeu_ps(d_v, _mm256_max_ps(_mm256_min_ps(norm, fmax), neg_fmax));
        }
    }

    soa_canon_f32_v3(
        tree,
        node_id * 2 + 1,
        offset + half,
        half,
        child_alpha,
        beta_r,
        pms,
    );

    if zero_left {
        beta_l.copy_from_slice(beta_r);
    } else {
        for (l, &r) in beta_l.iter_mut().zip(beta_r.iter()) {
            *l ^= r;
        }
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[archmage::attune(v3, import_intrinsics)]
fn soa_fast_f32_v3(
    tree: &PolarTree,
    node_id: usize,
    offset: usize,
    size: usize,
    alpha: &mut [f32],
    beta: &mut [u8],
    pms: &mut [f64; 8],
) {
    let zero_f = _mm256_setzero_ps();
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
    let sign_mask = _mm256_castsi256_ps(_mm256_set1_epi32(i32::MIN));
    let fmax = _mm256_set1_ps(f32::MAX);
    let neg_fmax = _mm256_set1_ps(-f32::MAX);
    let node = tree.node(node_id);
    match node.kind {
        NodeKind::Rate0 => {
            let beta_c = tree.const_beta(node_id, size);
            let (vc, _) = alpha[size * 8..size * 16].as_chunks::<8>();
            let (bc, _) = beta.as_chunks_mut::<8>();
            for ((v_arr, b_dst), &b_val) in vc.iter().zip(bc).zip(beta_c) {
                let v = _mm256_loadu_ps(v_arr);
                #[allow(clippy::cast_sign_loss)]
                let neg =
                    (_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(v, zero_f)) as u32) & 0xff;
                let diff = neg ^ (if b_val == 0 { 0 } else { 0xff });
                if diff != 0 {
                    let mut mags = [0.0f32; 8];
                    _mm256_storeu_ps(&mut mags, _mm256_and_ps(v, abs_mask));
                    add_pm_f32_mask(pms, &mags, diff);
                }
                b_dst.fill(b_val);
            }
        }
        NodeKind::Rep => {
            let beta0 = tree.const_beta(node_id, size);
            let (vc, _) = alpha[size * 8..size * 16].as_chunks::<8>();
            let mut c0 = [0.0f64; 8];
            let mut c1 = [0.0f64; 8];
            for (v_arr, &b0) in vc.iter().zip(beta0) {
                let v = _mm256_loadu_ps(v_arr);
                let mut mags = [0.0f32; 8];
                _mm256_storeu_ps(&mut mags, _mm256_and_ps(v, abs_mask));
                #[allow(clippy::cast_sign_loss)]
                let neg =
                    (_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(v, zero_f)) as u32) & 0xff;
                let disagree = neg ^ (if b0 == 0 { 0 } else { 0xff });
                for lane in 0..8usize {
                    let m = f64::from(mags[lane]);
                    if ((disagree >> lane) & 1) != 0 {
                        c0[lane] += m;
                    } else {
                        c1[lane] += m;
                    }
                }
            }
            let mut flips = [0u8; 8];
            for lane in 0..8usize {
                if c1[lane] < c0[lane] {
                    flips[lane] = 1;
                    pms[lane] += c1[lane];
                } else {
                    pms[lane] += c0[lane];
                }
            }
            let (bc, _) = beta.as_chunks_mut::<8>();
            for (b_dst, &b0) in bc.iter_mut().zip(beta0) {
                for lane in 0..8usize {
                    b_dst[lane] = flips[lane] ^ b0;
                }
            }
        }
        NodeKind::Rate1 => {
            let (vc, _) = alpha[size * 8..size * 16].as_chunks::<8>();
            let (bc, _) = beta.as_chunks_mut::<8>();
            let mut any_zero = 0i32;
            for (v_arr, b_dst) in vc.iter().zip(bc) {
                let v = _mm256_loadu_ps(v_arr);
                any_zero |= _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_EQ_OQ>(v, zero_f));
                #[allow(clippy::cast_sign_loss)]
                let neg =
                    (_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(v, zero_f)) as u32) & 0xff;
                for (lane, dst) in b_dst.iter_mut().enumerate() {
                    *dst = ((neg >> lane) & 1) as u8;
                }
            }
            if any_zero != 0 {
                soa_canon_f32_v3(tree, node_id, offset, size, alpha, beta, pms);
            }
        }
        NodeKind::Spc { parity } => {
            let (vc, _) = alpha[size * 8..size * 16].as_chunks::<8>();
            let (bc, _) = beta.as_chunks_mut::<8>();
            let mut min1 = _mm256_set1_ps(f32::INFINITY);
            let mut min2 = _mm256_set1_ps(f32::INFINITY);
            let mut argmin = _mm256_setzero_si256();
            let mut par = 0u32;
            for (j, (v_arr, b_dst)) in vc.iter().zip(bc).enumerate() {
                let v = _mm256_loadu_ps(v_arr);
                #[allow(clippy::cast_sign_loss)]
                let neg =
                    (_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(v, zero_f)) as u32) & 0xff;
                par ^= neg;
                for (lane, dst) in b_dst.iter_mut().enumerate() {
                    *dst = ((neg >> lane) & 1) as u8;
                }
                let mag = _mm256_and_ps(v, abs_mask);
                let lt1 = _mm256_cmp_ps::<_CMP_LT_OQ>(mag, min1);
                let lt2 = _mm256_andnot_ps(lt1, _mm256_cmp_ps::<_CMP_LT_OQ>(mag, min2));
                min2 = _mm256_blendv_ps(min2, mag, lt2);
                min2 = _mm256_blendv_ps(min2, min1, lt1);
                min1 = _mm256_blendv_ps(min1, mag, lt1);
                #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
                let j_vec = _mm256_set1_epi32(j as i32);
                argmin = _mm256_blendv_epi8(argmin, j_vec, _mm256_castps_si256(lt1));
            }
            let req = par ^ (if parity == 0 { 0 } else { 0xff });
            let z2 = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_EQ_OQ>(min2, zero_f)) as u32;
            let eq12 = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_EQ_OQ>(min1, min2)) as u32;
            if ((z2 | (req & eq12)) & 0xff) != 0 {
                soa_canon_f32_v3(tree, node_id, offset, size, alpha, beta, pms);
                return;
            }
            let mut idx_arr = [0i32; 8];
            let mut m1_arr = [0.0f32; 8];
            _mm256_storeu_si256(&mut idx_arr, argmin);
            _mm256_storeu_ps(&mut m1_arr, min1);
            let mut r = req;
            while r != 0 {
                let lane = r.trailing_zeros() as usize;
                r &= r - 1;
                #[allow(clippy::cast_sign_loss)]
                let j = idx_arr[lane] as usize;
                beta[j * 8 + lane] ^= 1;
                pms[lane] += f64::from(m1_arr[lane]);
            }
        }
        NodeKind::Internal
        | NodeKind::Type1
        | NodeKind::Type2
        | NodeKind::Type3 { .. }
        | NodeKind::Type4 { .. }
        | NodeKind::Type5 => {
            if size == 1 {
                soa_canon_f32_v3(tree, node_id, offset, size, alpha, beta, pms);
                return;
            }
            let half = size >> 1;
            let half_w = half * 8;
            let left_id = node_id * 2;
            let left_node = tree.node(left_id);
            let (child_alpha, parent_alpha) = alpha.split_at_mut(size * 8);
            let (a, b) = parent_alpha.split_at(half_w);
            let (beta_l, beta_r) = beta.split_at_mut(half_w);

            if left_node.kind == NodeKind::Rate0 && left_node.is_all_zero_beta() {
                let (ac, _) = a.as_chunks::<8>();
                let (bc, _) = b.as_chunks::<8>();
                let (dc, _) = child_alpha[half_w..size * 8].as_chunks_mut::<8>();
                for ((a_v, b_v), d_v) in ac.iter().zip(bc).zip(dc) {
                    let av = _mm256_loadu_ps(a_v);
                    let bv = _mm256_loadu_ps(b_v);
                    #[allow(clippy::cast_sign_loss)]
                    let diff = (_mm256_movemask_ps(_mm256_xor_ps(av, bv)) as u32) & 0xff;
                    if diff != 0 {
                        let m =
                            _mm256_min_ps(_mm256_and_ps(av, abs_mask), _mm256_and_ps(bv, abs_mask));
                        let mut tmp = [0.0f32; 8];
                        _mm256_storeu_ps(&mut tmp, m);
                        add_pm_f32_mask(pms, &tmp, diff);
                    }
                    let norm = _mm256_add_ps(_mm256_add_ps(bv, av), zero_f);
                    _mm256_storeu_ps(d_v, _mm256_max_ps(_mm256_min_ps(norm, fmax), neg_fmax));
                }
                soa_fast_f32_v3(
                    tree,
                    node_id * 2 + 1,
                    offset + half,
                    half,
                    child_alpha,
                    beta_r,
                    pms,
                );
                beta_l.copy_from_slice(beta_r);
                return;
            }

            let (ac, _) = a.as_chunks::<8>();
            let (bc, _) = b.as_chunks::<8>();
            let (dc, _) = child_alpha[half_w..size * 8].as_chunks_mut::<8>();
            for ((a_v, b_v), d_v) in ac.iter().zip(bc).zip(dc) {
                let av = _mm256_loadu_ps(a_v);
                let bv = _mm256_loadu_ps(b_v);
                let m = _mm256_min_ps(_mm256_and_ps(av, abs_mask), _mm256_and_ps(bv, abs_mask));
                let sign = _mm256_and_ps(_mm256_xor_ps(av, bv), sign_mask);
                let nz = _mm256_cmp_ps::<_CMP_NEQ_OQ>(m, zero_f);
                _mm256_storeu_ps(d_v, _mm256_or_ps(m, _mm256_and_ps(sign, nz)));
            }
            soa_fast_f32_v3(tree, left_id, offset, half, child_alpha, beta_l, pms);

            let zero_left = left_node.is_all_zero_beta();
            let (dc2, _) = child_alpha[half_w..size * 8].as_chunks_mut::<8>();
            if zero_left {
                for ((a_v, b_v), d_v) in ac.iter().zip(bc).zip(dc2) {
                    let norm = _mm256_add_ps(
                        _mm256_add_ps(_mm256_loadu_ps(b_v), _mm256_loadu_ps(a_v)),
                        zero_f,
                    );
                    _mm256_storeu_ps(d_v, _mm256_max_ps(_mm256_min_ps(norm, fmax), neg_fmax));
                }
            } else {
                let (blc, _) = beta_l.as_chunks::<8>();
                for (((a_v, b_v), bitc), d_v) in ac.iter().zip(bc).zip(blc).zip(dc2) {
                    let av = _mm256_loadu_ps(a_v);
                    let bv = _mm256_loadu_ps(b_v);
                    let b_i32 = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(i64::from_le_bytes(*bitc)));
                    let sign = _mm256_castsi256_ps(_mm256_slli_epi32::<31>(b_i32));
                    let norm = _mm256_add_ps(_mm256_add_ps(bv, _mm256_xor_ps(av, sign)), zero_f);
                    _mm256_storeu_ps(d_v, _mm256_max_ps(_mm256_min_ps(norm, fmax), neg_fmax));
                }
            }
            soa_fast_f32_v3(
                tree,
                node_id * 2 + 1,
                offset + half,
                half,
                child_alpha,
                beta_r,
                pms,
            );
            if zero_left {
                beta_l.copy_from_slice(beta_r);
            } else {
                for (l, &r) in beta_l.iter_mut().zip(beta_r.iter()) {
                    *l ^= r;
                }
            }
        }
    }
}

#[cfg(all(feature = "simd512", target_arch = "x86_64"))]
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
fn sc_soa_f32_v4_run(
    _tok: X64V4Token,
    tree: &PolarTree,
    use_fast: bool,
    n: usize,
    alpha: &mut [f32],
    beta: &mut [u8],
    pms: &mut [f64; 16],
) {
    if use_fast {
        soa_fast_f32_v4(tree, 1, 0, n, alpha, beta, pms);
    } else {
        soa_canon_f32_v4(tree, 1, 0, n, alpha, beta, pms);
    }
}

#[cfg(all(feature = "simd512", target_arch = "x86_64"))]
#[archmage::attune(v4, import_intrinsics)]
fn soa_canon_f32_v4(
    tree: &PolarTree,
    node_id: usize,
    offset: usize,
    size: usize,
    alpha: &mut [f32],
    beta: &mut [u8],
    pms: &mut [f64; 16],
) {
    let zero_f = _mm512_setzero_ps();
    let one_128 = _mm_set1_epi8(1);
    let abs_mask = _mm512_set1_epi32(0x7fff_ffff);
    let sign_mask = _mm512_set1_epi32(i32::MIN);
    let fmax = _mm512_set1_ps(f32::MAX);
    let neg_fmax = _mm512_set1_ps(-f32::MAX);
    if size == 1 {
        let (vc, _) = alpha[16..32].as_chunks::<16>();
        let v = _mm512_loadu_ps(&vc[0]);
        let neg_mask = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(v, zero_f);
        match tree.leaves()[offset] {
            LeafKind::Free => {
                let (hc, _) = beta[..16].as_chunks_mut::<16>();
                _mm_storeu_si128(&mut hc[0], _mm_maskz_mov_epi8(neg_mask, one_128));
            }
            LeafKind::Static(val) => {
                let diff = u32::from(neg_mask) ^ (if val == 0 { 0 } else { 0xffff });
                if diff != 0 {
                    let mut mags = [0.0f32; 16];
                    _mm512_storeu_ps(
                        &mut mags,
                        _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(v), abs_mask)),
                    );
                    add_pm_f32_mask(pms, &mags, diff);
                }
                beta[..16].fill(val);
            }
            LeafKind::Dynamic { .. } => unreachable!(),
        }
        return;
    }

    let half = size >> 1;
    let half_w = half * 16;
    let (child_alpha, parent_alpha) = alpha.split_at_mut(size * 16);
    let (a, b) = parent_alpha.split_at(half_w);
    let (beta_l, beta_r) = beta.split_at_mut(half_w);

    let (ac, _) = a.as_chunks::<16>();
    let (bc, _) = b.as_chunks::<16>();
    let (dc, _) = child_alpha[half_w..size * 16].as_chunks_mut::<16>();
    for ((a_v, b_v), d_v) in ac.iter().zip(bc).zip(dc) {
        let ai = _mm512_castps_si512(_mm512_loadu_ps(a_v));
        let bi = _mm512_castps_si512(_mm512_loadu_ps(b_v));
        let m = _mm512_min_ps(
            _mm512_castsi512_ps(_mm512_and_epi32(ai, abs_mask)),
            _mm512_castsi512_ps(_mm512_and_epi32(bi, abs_mask)),
        );
        let nz = _mm512_cmp_ps_mask::<_CMP_NEQ_OQ>(m, zero_f);
        let sign = _mm512_maskz_and_epi32(nz, _mm512_xor_epi32(ai, bi), sign_mask);
        _mm512_storeu_ps(
            d_v,
            _mm512_castsi512_ps(_mm512_or_epi32(_mm512_castps_si512(m), sign)),
        );
    }

    soa_canon_f32_v4(tree, node_id * 2, offset, half, child_alpha, beta_l, pms);

    let zero_left = tree.node(node_id * 2).is_all_zero_beta();
    let (dc2, _) = child_alpha[half_w..size * 16].as_chunks_mut::<16>();
    if zero_left {
        for ((a_v, b_v), d_v) in ac.iter().zip(bc).zip(dc2) {
            let norm = _mm512_add_ps(
                _mm512_add_ps(_mm512_loadu_ps(b_v), _mm512_loadu_ps(a_v)),
                zero_f,
            );
            _mm512_storeu_ps(d_v, _mm512_max_ps(_mm512_min_ps(norm, fmax), neg_fmax));
        }
    } else {
        let (blc, _) = beta_l.as_chunks::<16>();
        for (((a_v, b_v), bitc), d_v) in ac.iter().zip(bc).zip(blc).zip(dc2) {
            let ai = _mm512_castps_si512(_mm512_loadu_ps(a_v));
            let bv = _mm512_loadu_ps(b_v);
            let b_i32 = _mm512_cvtepu8_epi32(_mm_loadu_si128(bitc));
            let sign = _mm512_slli_epi32::<31>(b_i32);
            let a_signed = _mm512_castsi512_ps(_mm512_xor_epi32(ai, sign));
            let norm = _mm512_add_ps(_mm512_add_ps(bv, a_signed), zero_f);
            _mm512_storeu_ps(d_v, _mm512_max_ps(_mm512_min_ps(norm, fmax), neg_fmax));
        }
    }

    soa_canon_f32_v4(
        tree,
        node_id * 2 + 1,
        offset + half,
        half,
        child_alpha,
        beta_r,
        pms,
    );

    if zero_left {
        beta_l.copy_from_slice(beta_r);
    } else {
        let (blc, _) = beta_l.as_chunks_mut::<16>();
        let (brc, _) = beta_r.as_chunks::<16>();
        for (l, r) in blc.iter_mut().zip(brc) {
            _mm_storeu_si128(l, _mm_xor_si128(_mm_loadu_si128(&*l), _mm_loadu_si128(r)));
        }
    }
}

#[cfg(all(feature = "simd512", target_arch = "x86_64"))]
#[archmage::attune(v4, import_intrinsics)]
fn soa_fast_f32_v4(
    tree: &PolarTree,
    node_id: usize,
    offset: usize,
    size: usize,
    alpha: &mut [f32],
    beta: &mut [u8],
    pms: &mut [f64; 16],
) {
    let zero_f = _mm512_setzero_ps();
    let one_128 = _mm_set1_epi8(1);
    let abs_mask = _mm512_set1_epi32(0x7fff_ffff);
    let sign_mask = _mm512_set1_epi32(i32::MIN);
    let fmax = _mm512_set1_ps(f32::MAX);
    let neg_fmax = _mm512_set1_ps(-f32::MAX);
    let node = tree.node(node_id);
    match node.kind {
        NodeKind::Rate0 => {
            let beta_c = tree.const_beta(node_id, size);
            let (vc, _) = alpha[size * 16..size * 32].as_chunks::<16>();
            let (bc, _) = beta.as_chunks_mut::<16>();
            for ((v_arr, b_dst), &b_val) in vc.iter().zip(bc).zip(beta_c) {
                let v = _mm512_loadu_ps(v_arr);
                let neg = u32::from(_mm512_cmp_ps_mask::<_CMP_LT_OQ>(v, zero_f));
                let diff = neg ^ (if b_val == 0 { 0 } else { 0xffff });
                if diff != 0 {
                    let mut mags = [0.0f32; 16];
                    _mm512_storeu_ps(
                        &mut mags,
                        _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(v), abs_mask)),
                    );
                    add_pm_f32_mask(pms, &mags, diff);
                }
                b_dst.fill(b_val);
            }
        }
        NodeKind::Rep => {
            let beta0 = tree.const_beta(node_id, size);
            let (vc, _) = alpha[size * 16..size * 32].as_chunks::<16>();
            let mut c0 = [0.0f64; 16];
            let mut c1 = [0.0f64; 16];
            for (v_arr, &b0) in vc.iter().zip(beta0) {
                let v = _mm512_loadu_ps(v_arr);
                let mut mags = [0.0f32; 16];
                _mm512_storeu_ps(
                    &mut mags,
                    _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(v), abs_mask)),
                );
                let neg = u32::from(_mm512_cmp_ps_mask::<_CMP_LT_OQ>(v, zero_f));
                let disagree = neg ^ (if b0 == 0 { 0 } else { 0xffff });
                for lane in 0..16usize {
                    let m = f64::from(mags[lane]);
                    if ((disagree >> lane) & 1) != 0 {
                        c0[lane] += m;
                    } else {
                        c1[lane] += m;
                    }
                }
            }
            let mut flips = [0u8; 16];
            for lane in 0..16usize {
                if c1[lane] < c0[lane] {
                    flips[lane] = 1;
                    pms[lane] += c1[lane];
                } else {
                    pms[lane] += c0[lane];
                }
            }
            let (bc, _) = beta.as_chunks_mut::<16>();
            for (b_dst, &b0) in bc.iter_mut().zip(beta0) {
                for lane in 0..16usize {
                    b_dst[lane] = flips[lane] ^ b0;
                }
            }
        }
        NodeKind::Rate1 => {
            let (vc, _) = alpha[size * 16..size * 32].as_chunks::<16>();
            let (bc, _) = beta.as_chunks_mut::<16>();
            let mut zero_mask = 0u16;
            for (v_arr, b_dst) in vc.iter().zip(bc) {
                let v = _mm512_loadu_ps(v_arr);
                zero_mask |= _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(v, zero_f);
                let neg = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(v, zero_f);
                _mm_storeu_si128(b_dst, _mm_maskz_mov_epi8(neg, one_128));
            }
            if zero_mask != 0 {
                soa_canon_f32_v4(tree, node_id, offset, size, alpha, beta, pms);
            }
        }
        NodeKind::Spc { parity } => {
            let (vc, _) = alpha[size * 16..size * 32].as_chunks::<16>();
            let (bc, _) = beta.as_chunks_mut::<16>();
            let mut min1 = _mm512_set1_ps(f32::INFINITY);
            let mut min2 = _mm512_set1_ps(f32::INFINITY);
            let mut argmin = _mm512_setzero_si512();
            let mut par = 0u16;
            for (j, (v_arr, b_dst)) in vc.iter().zip(bc).enumerate() {
                let v = _mm512_loadu_ps(v_arr);
                let neg = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(v, zero_f);
                _mm_storeu_si128(b_dst, _mm_maskz_mov_epi8(neg, one_128));
                par ^= neg;
                let mag = _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(v), abs_mask));
                let lt1 = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(mag, min1);
                let lt2 = (!lt1) & _mm512_cmp_ps_mask::<_CMP_LT_OQ>(mag, min2);
                min2 = _mm512_mask_mov_ps(min2, lt2, mag);
                min2 = _mm512_mask_mov_ps(min2, lt1, min1);
                min1 = _mm512_mask_mov_ps(min1, lt1, mag);
                #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
                let j_vec = _mm512_set1_epi32(j as i32);
                argmin = _mm512_mask_mov_epi32(argmin, lt1, j_vec);
            }
            let req = par ^ (if parity == 0 { 0u16 } else { u16::MAX });
            let z2 = _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(min2, zero_f);
            let eq12 = _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(min1, min2);
            if (z2 | (req & eq12)) != 0 {
                soa_canon_f32_v4(tree, node_id, offset, size, alpha, beta, pms);
                return;
            }
            let mut idx_arr = [0i32; 16];
            let mut m1_arr = [0.0f32; 16];
            _mm512_storeu_epi32(&mut idx_arr, argmin);
            _mm512_storeu_ps(&mut m1_arr, min1);
            let mut r = u32::from(req);
            while r != 0 {
                let lane = r.trailing_zeros() as usize;
                r &= r - 1;
                #[allow(clippy::cast_sign_loss)]
                let j = idx_arr[lane] as usize;
                beta[j * 16 + lane] ^= 1;
                pms[lane] += f64::from(m1_arr[lane]);
            }
        }
        NodeKind::Internal
        | NodeKind::Type1
        | NodeKind::Type2
        | NodeKind::Type3 { .. }
        | NodeKind::Type4 { .. }
        | NodeKind::Type5 => {
            if size == 1 {
                soa_canon_f32_v4(tree, node_id, offset, size, alpha, beta, pms);
                return;
            }
            let half = size >> 1;
            let half_w = half * 16;
            let left_id = node_id * 2;
            let left_node = tree.node(left_id);
            let (child_alpha, parent_alpha) = alpha.split_at_mut(size * 16);
            let (a, b) = parent_alpha.split_at(half_w);
            let (beta_l, beta_r) = beta.split_at_mut(half_w);

            if left_node.kind == NodeKind::Rate0 && left_node.is_all_zero_beta() {
                let (ac, _) = a.as_chunks::<16>();
                let (bc, _) = b.as_chunks::<16>();
                let (dc, _) = child_alpha[half_w..size * 16].as_chunks_mut::<16>();
                for ((a_v, b_v), d_v) in ac.iter().zip(bc).zip(dc) {
                    let av = _mm512_loadu_ps(a_v);
                    let bv = _mm512_loadu_ps(b_v);
                    let diff = u32::from(_mm512_cmplt_epi32_mask(
                        _mm512_xor_epi32(_mm512_castps_si512(av), _mm512_castps_si512(bv)),
                        _mm512_setzero_si512(),
                    ));
                    if diff != 0 {
                        let m = _mm512_min_ps(
                            _mm512_castsi512_ps(_mm512_and_epi32(
                                _mm512_castps_si512(av),
                                abs_mask,
                            )),
                            _mm512_castsi512_ps(_mm512_and_epi32(
                                _mm512_castps_si512(bv),
                                abs_mask,
                            )),
                        );
                        let mut tmp = [0.0f32; 16];
                        _mm512_storeu_ps(&mut tmp, m);
                        add_pm_f32_mask(pms, &tmp, diff);
                    }
                    let norm = _mm512_add_ps(_mm512_add_ps(bv, av), zero_f);
                    _mm512_storeu_ps(d_v, _mm512_max_ps(_mm512_min_ps(norm, fmax), neg_fmax));
                }
                soa_fast_f32_v4(
                    tree,
                    node_id * 2 + 1,
                    offset + half,
                    half,
                    child_alpha,
                    beta_r,
                    pms,
                );
                beta_l.copy_from_slice(beta_r);
                return;
            }

            let (ac, _) = a.as_chunks::<16>();
            let (bc, _) = b.as_chunks::<16>();
            let (dc, _) = child_alpha[half_w..size * 16].as_chunks_mut::<16>();
            for ((a_v, b_v), d_v) in ac.iter().zip(bc).zip(dc) {
                let ai = _mm512_castps_si512(_mm512_loadu_ps(a_v));
                let bi = _mm512_castps_si512(_mm512_loadu_ps(b_v));
                let m = _mm512_min_ps(
                    _mm512_castsi512_ps(_mm512_and_epi32(ai, abs_mask)),
                    _mm512_castsi512_ps(_mm512_and_epi32(bi, abs_mask)),
                );
                let nz = _mm512_cmp_ps_mask::<_CMP_NEQ_OQ>(m, zero_f);
                let sign = _mm512_maskz_and_epi32(nz, _mm512_xor_epi32(ai, bi), sign_mask);
                _mm512_storeu_ps(
                    d_v,
                    _mm512_castsi512_ps(_mm512_or_epi32(_mm512_castps_si512(m), sign)),
                );
            }
            soa_fast_f32_v4(tree, left_id, offset, half, child_alpha, beta_l, pms);

            let zero_left = left_node.is_all_zero_beta();
            let (dc2, _) = child_alpha[half_w..size * 16].as_chunks_mut::<16>();
            if zero_left {
                for ((a_v, b_v), d_v) in ac.iter().zip(bc).zip(dc2) {
                    let norm = _mm512_add_ps(
                        _mm512_add_ps(_mm512_loadu_ps(b_v), _mm512_loadu_ps(a_v)),
                        zero_f,
                    );
                    _mm512_storeu_ps(d_v, _mm512_max_ps(_mm512_min_ps(norm, fmax), neg_fmax));
                }
            } else {
                let (blc, _) = beta_l.as_chunks::<16>();
                for (((a_v, b_v), bitc), d_v) in ac.iter().zip(bc).zip(blc).zip(dc2) {
                    let ai = _mm512_castps_si512(_mm512_loadu_ps(a_v));
                    let bv = _mm512_loadu_ps(b_v);
                    let b_i32 = _mm512_cvtepu8_epi32(_mm_loadu_si128(bitc));
                    let sign = _mm512_slli_epi32::<31>(b_i32);
                    let a_signed = _mm512_castsi512_ps(_mm512_xor_epi32(ai, sign));
                    let norm = _mm512_add_ps(_mm512_add_ps(bv, a_signed), zero_f);
                    _mm512_storeu_ps(d_v, _mm512_max_ps(_mm512_min_ps(norm, fmax), neg_fmax));
                }
            }
            soa_fast_f32_v4(
                tree,
                node_id * 2 + 1,
                offset + half,
                half,
                child_alpha,
                beta_r,
                pms,
            );
            if zero_left {
                beta_l.copy_from_slice(beta_r);
            } else {
                let (blc, _) = beta_l.as_chunks_mut::<16>();
                let (brc, _) = beta_r.as_chunks::<16>();
                for (l, r) in blc.iter_mut().zip(brc) {
                    _mm_storeu_si128(l, _mm_xor_si128(_mm_loadu_si128(&*l), _mm_loadu_si128(r)));
                }
            }
        }
    }
}

/// Silence unused import warnings on non-x86 / scalar builds.
#[allow(dead_code)]
const _UNUSED_CONST_CHECK: (i16, i32) = (I16_FINITE_MAX, I32_FINITE_MAX);
