//! Internal kernel, backend dispatch, math, and compiled-tree diagnostic
//! helpers exposed under `--features internals`.

use crate::kernel;
use crate::math;
use crate::tree::PolarTree;
use simdispatch::Backend;

/// Diagnostic summary of compiled maximal constituent nodes in a [`PolarTree`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NodeSummary {
    /// Block length `N`.
    pub length: usize,
    /// Number of free (information) leaf positions.
    pub free_count: usize,
    /// Number of causal dynamic affine leaf positions.
    pub dynamic_count: usize,
    /// Number of maximal Rate-0 nodes discovered bottom-up.
    pub rate0_nodes: usize,
    /// Number of maximal Repetition nodes discovered bottom-up.
    pub rep_nodes: usize,
    /// Number of maximal Rate-1 nodes discovered bottom-up.
    pub rate1_nodes: usize,
    /// Number of maximal Single-Parity-Check nodes discovered bottom-up.
    pub spc_nodes: usize,
}

/// Active SIMD backend tier selected for this process.
#[inline]
#[must_use]
pub fn active_backend() -> Backend {
    kernel::active_tier()
}

/// Return diagnostic constituent-node statistics for `tree`.
#[inline]
#[must_use]
pub fn node_summary(tree: &PolarTree) -> NodeSummary {
    let s = tree.stats();
    NodeSummary {
        length: s.length,
        free_count: s.free_count,
        dynamic_count: s.dynamic_count,
        rate0_nodes: s.rate0_nodes,
        rep_nodes: s.rep_nodes,
        rate1_nodes: s.rate1_nodes,
        spc_nodes: s.spc_nodes,
    }
}

/// Compute `ln(1 + exp(-t))` deterministically for `t >= 0.0`.
#[inline]
#[must_use]
pub fn softplus_neg_f64(t: f64) -> f64 {
    math::softplus_neg_f64(t)
}

/// Min-sum `f` kernel over canonical widened `i32` LLRs.
///
/// # Panics
///
/// Panics if `a.len()`, `b.len()`, and `dst.len()` differ.
#[track_caller]
pub fn f_min_sum_i32(a: &[i32], b: &[i32], dst: &mut [i32]) {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len(), dst.len());
    kernel::f_min_sum_i32(a, b, dst);
}

/// Min-sum `f` kernel over canonical `f32` LLRs.
///
/// # Panics
///
/// Panics if `a.len()`, `b.len()`, and `dst.len()` differ.
#[track_caller]
pub fn f_min_sum_f32(a: &[f32], b: &[f32], dst: &mut [f32]) {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len(), dst.len());
    kernel::f_min_sum_f32(a, b, dst);
}

/// Exact boxplus `f` kernel over canonical `f32` LLRs (`±1e6` clamped).
///
/// # Panics
///
/// Panics if `a.len()`, `b.len()`, and `dst.len()` differ.
#[track_caller]
pub fn f_exact_into(a: &[f32], b: &[f32], dst: &mut [f32]) {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len(), dst.len());
    kernel::f_exact_into(a, b, dst);
}

/// Finite-only widened `i32` `g` kernel.
///
/// # Panics
///
/// Panics if slice lengths differ.
#[track_caller]
pub fn g_i32_finite(a: &[i32], b: &[i32], bits: &[u8], dst: &mut [i32]) {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len(), bits.len());
    assert_eq!(a.len(), dst.len());
    kernel::g_i32_finite(a, b, bits, dst);
}

/// Sentinel-aware widened `i32` `g` kernel returning `Err(index)` on `±∞` collision.
///
/// # Errors
///
/// Returns `Err(index)` on the first coordinate where `+I32_POS_INF` collides with `-I32_POS_INF`.
///
/// # Panics
///
/// Panics if slice lengths differ.
#[track_caller]
pub fn g_i32_sentinel(a: &[i32], b: &[i32], bits: &[u8], dst: &mut [i32]) -> Result<(), usize> {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len(), bits.len());
    assert_eq!(a.len(), dst.len());
    kernel::g_i32_sentinel(a, b, bits, dst)
}

/// Finite-only `f32` `g` kernel for unclipped `MinSum`.
///
/// # Panics
///
/// Panics if slice lengths differ.
#[track_caller]
pub fn g_f32_finite(a: &[f32], b: &[f32], bits: &[u8], dst: &mut [f32]) {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len(), bits.len());
    assert_eq!(a.len(), dst.len());
    kernel::g_f32_finite(a, b, bits, dst);
}

/// Sentinel-aware `f32` `g` kernel for unclipped `MinSum`.
///
/// # Errors
///
/// Returns `Err(index)` on the first coordinate where `+∞` collides with `-∞`.
///
/// # Panics
///
/// Panics if slice lengths differ.
#[track_caller]
pub fn g_f32_sentinel(a: &[f32], b: &[f32], bits: &[u8], dst: &mut [f32]) -> Result<(), usize> {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len(), bits.len());
    assert_eq!(a.len(), dst.len());
    kernel::g_f32_sentinel(a, b, bits, dst)
}

/// Exact-mode `f32` `g` kernel matching `softmetric::ops::combine`.
///
/// # Errors
///
/// Returns `Err(index)` on the first coordinate where `+∞` collides with `-∞`.
///
/// # Panics
///
/// Panics if slice lengths differ.
#[track_caller]
pub fn g_f32_exact(a: &[f32], b: &[f32], bits: &[u8], dst: &mut [f32]) -> Result<(), usize> {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len(), bits.len());
    assert_eq!(a.len(), dst.len());
    kernel::g_f32_exact(a, b, bits, dst)
}

/// In-place XOR `dst[i] ^= src[i]` over equal-length byte slices.
///
/// # Panics
///
/// Panics if `dst.len() != src.len()`.
#[track_caller]
pub fn xor_assign_u8(dst: &mut [u8], src: &[u8]) {
    assert_eq!(dst.len(), src.len());
    kernel::xor_assign_u8(dst, src);
}

/// Widened Rate-0 finite cost accumulation over `i32` LLRs and constant `beta`.
///
/// # Panics
///
/// Panics if `llrs.len() != beta.len()`.
#[track_caller]
#[must_use]
pub fn rate0_cost_i32_finite(llrs: &[i32], beta: &[u8]) -> u64 {
    assert_eq!(llrs.len(), beta.len());
    kernel::rate0_cost_i32_finite(llrs, beta)
}

/// Widened Repetition finite costs `(cost_beta0, cost_beta1)` over `i32` LLRs.
///
/// # Panics
///
/// Panics if `llrs.len() != beta0.len()`.
#[track_caller]
#[must_use]
pub fn rep_costs_i32_finite(llrs: &[i32], beta0: &[u8]) -> (u64, u64) {
    assert_eq!(llrs.len(), beta0.len());
    kernel::rep_costs_i32_finite(llrs, beta0)
}

/// Extract hard decisions (`v < 0`), global XOR parity, and top-2 smallest magnitudes
/// returning `(parity, min1, min2, index)`.
///
/// # Panics
///
/// Panics if `llrs.is_empty()` or `llrs.len() != hard_out.len()`.
#[track_caller]
#[must_use]
pub fn hard_parity_min_i32(llrs: &[i32], hard_out: &mut [u8]) -> (u8, i32, i32, usize) {
    assert!(!llrs.is_empty());
    assert_eq!(llrs.len(), hard_out.len());
    let summary = kernel::hard_parity_min_i32(llrs, hard_out);
    (summary.parity, summary.min1, summary.min2, summary.index)
}
