//! Canonical and Fast-SSC single-path execution kernels with hoisted frame-level
//! backend dispatch (`#4`), small-`N` `i16` internal tree path (`#5`), in-node tie
//! handling (`#5`), and `Type-I..V` constituent nodes (`#6`).

use super::workspace::ScWorkspace;
use crate::arith::{
    I16_NEG_INF, I16_POS_INF, I32_NEG_INF, I32_POS_INF, ingest_f32, ingest_i16, ingest_i32,
};
use crate::kernel::ops_scalar;
use crate::kernel::scalar::{g_f32_sentinel, g_i16_sentinel, g_i32_sentinel};
use crate::math::softplus_neg_f64;
use crate::tree::{LeafKind, NodeKind, PolarTree, polar_transform_validated};
use crate::{DecodeReport, Error, PathMetric, Rule, Traversal};
use softmetric::llr::Llr;

#[cfg(all(feature = "simd512", target_arch = "x86_64"))]
use crate::kernel::ops_v4;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
use crate::kernel::{X86Token, ops_v1, ops_v2, ops_v3, x86_token};

#[inline]
fn is_inf_i16(v: i16) -> bool {
    v == I16_POS_INF || v == I16_NEG_INF
}

#[inline]
fn is_inf_i32(v: i32) -> bool {
    v == I32_POS_INF || v == I32_NEG_INF
}

#[inline]
fn resolve_leaf_bit(tree: &PolarTree, u_buf: &[u8], leaf_idx: usize, hard: u8) -> u8 {
    match tree.leaves()[leaf_idx] {
        LeafKind::Free => hard,
        LeafKind::Static(v) => v,
        LeafKind::Dynamic {
            constant,
            dep_start,
            dep_len,
        } => {
            let start = dep_start as usize;
            let end = start + dep_len as usize;
            let mut acc = constant;
            for &dep in &tree.dyn_deps()[start..end] {
                acc ^= u_buf[dep as usize];
            }
            acc
        }
    }
}

#[inline]
fn maybe_update_u(needs_u_update: bool, u_buf: &mut [u8], offset: usize, out_beta: &[u8]) {
    if needs_u_update {
        let dst = &mut u_buf[offset..offset + out_beta.len()];
        dst.copy_from_slice(out_beta);
        polar_transform_validated(dst);
    }
}

#[inline]
fn pick_rep<T: PartialOrd + Copy>(
    feasible0: bool,
    feasible1: bool,
    c0: T,
    c1: T,
) -> Option<(bool, T)> {
    match (feasible0, feasible1) {
        (false, false) => None,
        (true, false) => Some((false, c0)),
        (false, true) => Some((true, c1)),
        (true, true) => {
            if c0 <= c1 {
                Some((false, c0))
            } else {
                Some((true, c1))
            }
        }
    }
}

#[inline]
fn write_rep_beta(out_beta: &mut [u8], beta0: &[u8], flip: bool) {
    if flip {
        for (d, &s) in out_beta.iter_mut().zip(beta0) {
            *d = s ^ 1;
        }
    } else {
        out_beta.copy_from_slice(beta0);
    }
}

#[inline]
fn write_group_beta<const G: usize>(out_beta: &mut [u8], beta0: &[u8], flips: [u8; G]) {
    for (j, (d, &s)) in out_beta.iter_mut().zip(beta0).enumerate() {
        *d = s ^ flips[j & (G - 1)];
    }
}

/// Evaluate exact `Type-I` (`(Static^{M-2}, Free^2)`) in canonical lexicographic `(u_{M-2}, u_{M-1})` order.
#[inline]
fn pick_type1(cost0: [u64; 2], cost1: [u64; 2]) -> ([u8; 2], u64) {
    // `(a, b) -> (c0 = a ^ b, c1 = b)` ordered `(0,0), (0,1), (1,0), (1,1)` with strict `<`.
    let candidates = [
        ([0u8, 0u8], cost0[0] + cost1[0]),
        ([1u8, 1u8], cost0[1] + cost1[1]),
        ([1u8, 0u8], cost0[1] + cost1[0]),
        ([0u8, 1u8], cost0[0] + cost1[1]),
    ];
    let mut best = candidates[0];
    for &c in &candidates[1..] {
        if c.1 < best.1 {
            best = c;
        }
    }
    best
}

/// Evaluate exact `Type-I` for `f64` metrics.
#[inline]
fn pick_type1_f64(cost0: [f64; 2], cost1: [f64; 2]) -> ([u8; 2], f64) {
    let candidates = [
        ([0u8, 0u8], cost0[0] + cost1[0]),
        ([1u8, 1u8], cost0[1] + cost1[1]),
        ([1u8, 0u8], cost0[1] + cost1[0]),
        ([0u8, 1u8], cost0[0] + cost1[1]),
    ];
    let mut best = candidates[0];
    for &c in &candidates[1..] {
        if c.1 < best.1 {
            best = c;
        }
    }
    best
}

/// Evaluate `Type-II` (`8` even-parity 4-tuples on `j & 3`); returns `None` on min tie.
#[inline]
fn pick_type2_unique<T: PartialOrd + core::ops::Add<Output = T> + Copy>(
    costs: [[T; 2]; 4],
) -> Option<([u8; 4], T)> {
    let mut best_flips = [0u8; 4];
    let mut best_cost = costs[0][0] + costs[1][0] + costs[2][0] + costs[3][0];
    let mut tied = false;
    for idx in 1..8u8 {
        let a = (idx >> 2) & 1;
        let b = (idx >> 1) & 1;
        let c = idx & 1;
        let flips = [a ^ b ^ c, a ^ c, b ^ c, c];
        let cost = costs[0][usize::from(flips[0])]
            + costs[1][usize::from(flips[1])]
            + costs[2][usize::from(flips[2])]
            + costs[3][usize::from(flips[3])];
        if cost < best_cost {
            best_cost = cost;
            best_flips = flips;
            tied = false;
        } else if cost == best_cost {
            tied = true;
        }
    }
    (!tied).then_some((best_flips, best_cost))
}

/// Evaluate `Type-V` (`16` unconstrained 4-tuples on `j & 3`); returns `None` if any group ties.
#[inline]
fn pick_type5_unique<T: PartialOrd + core::ops::Add<Output = T> + Copy>(
    costs: [[T; 2]; 4],
    zero: T,
) -> Option<([u8; 4], T)> {
    let mut flips = [0u8; 4];
    let mut total = zero;
    for r in 0..4 {
        if costs[r][0] == costs[r][1] {
            return None;
        }
        if costs[r][1] < costs[r][0] {
            flips[r] = 1;
            total = total + costs[r][1];
        } else {
            total = total + costs[r][0];
        }
    }
    Some((flips, total))
}

// ============================================================================
// Widened `i16` internal execution (small-`N` `i8`, `N <= 512`)
// ============================================================================

macro_rules! def_sc_tier {
    ($mod_name:ident, $ops:path, $tok:ty) => {
        mod $mod_name {
            use super::*;
            use $ops as ops;

            struct ExecCtx<'a, P> {
                tok: $tok,
                tree: &'a PolarTree,
                has_sentinels: bool,
                u_buf: &'a mut [u8],
                pm: &'a mut P,
            }

            impl ExecCtx<'_, u64> {
                #[allow(clippy::only_used_in_recursion)]
                fn canonical_i16(
                    &mut self,
                    node_id: usize,
                    offset: usize,
                    size: usize,
                    alpha: &mut [i16],
                    out_beta: &mut [u8],
                ) -> Result<(), Error> {
                    if size == 1 {
                        let llr = alpha[1];
                        let hard = u8::from(llr < 0);
                        let u_i = resolve_leaf_bit(self.tree, self.u_buf, offset, hard);
                        if is_inf_i16(llr) {
                            if u_i != hard {
                                return Err(Error::EmptySupport { bit: offset });
                            }
                        } else if u_i != hard {
                            *self.pm += u64::from(llr.unsigned_abs());
                        }
                        self.u_buf[offset] = u_i;
                        out_beta[0] = u_i;
                        return Ok(());
                    }

                    let half = size >> 1;
                    let (child_alpha_all, parent_alpha) = alpha.split_at_mut(size);
                    let (a, b) = parent_alpha.split_at(half);
                    let (beta_left, beta_right) = out_beta.split_at_mut(half);

                    ops::f_min_sum_i16(self.tok, a, b, &mut child_alpha_all[half..size]);
                    self.canonical_i16(node_id * 2, offset, half, child_alpha_all, beta_left)?;

                    let zero_left =
                        !self.has_sentinels && self.tree.node(node_id * 2).is_all_zero_beta();
                    if self.has_sentinels {
                        if g_i16_sentinel(a, b, beta_left, &mut child_alpha_all[half..size])
                            .is_err()
                        {
                            return Err(Error::EmptySupport { bit: offset + half });
                        }
                    } else if zero_left {
                        ops::g_zero_i16_finite(self.tok, a, b, &mut child_alpha_all[half..size]);
                    } else {
                        ops::g_i16_finite(
                            self.tok,
                            a,
                            b,
                            beta_left,
                            &mut child_alpha_all[half..size],
                        );
                    }

                    self.canonical_i16(
                        node_id * 2 + 1,
                        offset + half,
                        half,
                        child_alpha_all,
                        beta_right,
                    )?;
                    if zero_left {
                        beta_left.copy_from_slice(beta_right);
                    } else {
                        ops::xor_assign_u8(self.tok, beta_left, beta_right);
                    }
                    Ok(())
                }

                fn fast_i16(
                    &mut self,
                    node_id: usize,
                    offset: usize,
                    size: usize,
                    alpha: &mut [i16],
                    out_beta: &mut [u8],
                ) -> Result<(), Error> {
                    let node = self.tree.node(node_id);
                    match node.kind {
                        NodeKind::Rate0 => {
                            self.fast_rate0_i16(node_id, offset, size, alpha, out_beta)
                        }
                        NodeKind::Rep => self.fast_rep_i16(node_id, offset, size, alpha, out_beta),
                        NodeKind::Rate1 => {
                            if self.has_sentinels {
                                return self.canonical_i16(node_id, offset, size, alpha, out_beta);
                            }
                            let parent_alpha = &alpha[size..size * 2];
                            let res = ops::hard_parity_min_i16(self.tok, parent_alpha, out_beta);
                            if res.min1 == 0 {
                                // Single zero breaks canonically to enforce even total parity on `x`.
                                if res.min2 > 0 {
                                    out_beta[res.index] ^= res.parity;
                                    maybe_update_u(
                                        node.needs_u_update(),
                                        self.u_buf,
                                        offset,
                                        out_beta,
                                    );
                                    return Ok(());
                                }
                                return self.canonical_i16(node_id, offset, size, alpha, out_beta);
                            }
                            maybe_update_u(node.needs_u_update(), self.u_buf, offset, out_beta);
                            Ok(())
                        }
                        NodeKind::Spc { parity } => {
                            if self.has_sentinels {
                                return self.canonical_i16(node_id, offset, size, alpha, out_beta);
                            }
                            let parent_alpha = &alpha[size..size * 2];
                            let res = ops::hard_parity_min_i16(self.tok, parent_alpha, out_beta);
                            let req = parity ^ res.parity;
                            if res.min2 == 0 || (req == 1 && res.min1 == res.min2) {
                                return self.canonical_i16(node_id, offset, size, alpha, out_beta);
                            }
                            if req == 1 {
                                out_beta[res.index] ^= 1;
                                *self.pm += u64::from(res.min1.unsigned_abs());
                            }
                            maybe_update_u(node.needs_u_update(), self.u_buf, offset, out_beta);
                            Ok(())
                        }
                        NodeKind::Type1 => {
                            if self.has_sentinels {
                                return self.canonical_i16(node_id, offset, size, alpha, out_beta);
                            }
                            let parent_alpha = &alpha[size..size * 2];
                            let beta0 = self.tree.const_beta(node_id, size);
                            let mut costs = [[0u64; 2]; 2];
                            for (j, (&v, &b0)) in parent_alpha.iter().zip(beta0).enumerate() {
                                let g = j & 1;
                                let hard = u8::from(v < 0);
                                let mag = u64::from(v.unsigned_abs());
                                if hard != b0 {
                                    costs[g][0] += mag;
                                } else {
                                    costs[g][1] += mag;
                                }
                            }
                            let (flips, cost) = pick_type1(costs[0], costs[1]);
                            *self.pm += cost;
                            write_group_beta(out_beta, beta0, flips);
                            maybe_update_u(node.needs_u_update(), self.u_buf, offset, out_beta);
                            Ok(())
                        }
                        NodeKind::Type2 => {
                            if self.has_sentinels {
                                return self.canonical_i16(node_id, offset, size, alpha, out_beta);
                            }
                            let parent_alpha = &alpha[size..size * 2];
                            let beta0 = self.tree.const_beta(node_id, size);
                            let mut costs = [[0u64; 2]; 4];
                            for (j, (&v, &b0)) in parent_alpha.iter().zip(beta0).enumerate() {
                                let g = j & 3;
                                let hard = u8::from(v < 0);
                                let mag = u64::from(v.unsigned_abs());
                                if hard != b0 {
                                    costs[g][0] += mag;
                                } else {
                                    costs[g][1] += mag;
                                }
                            }
                            let Some((flips, cost)) = pick_type2_unique(costs) else {
                                return self.canonical_i16(node_id, offset, size, alpha, out_beta);
                            };
                            *self.pm += cost;
                            write_group_beta(out_beta, beta0, flips);
                            maybe_update_u(node.needs_u_update(), self.u_buf, offset, out_beta);
                            Ok(())
                        }
                        NodeKind::Type5 => {
                            if self.has_sentinels {
                                return self.canonical_i16(node_id, offset, size, alpha, out_beta);
                            }
                            let parent_alpha = &alpha[size..size * 2];
                            let beta0 = self.tree.const_beta(node_id, size);
                            let mut costs = [[0u64; 2]; 4];
                            for (j, (&v, &b0)) in parent_alpha.iter().zip(beta0).enumerate() {
                                let g = j & 3;
                                let hard = u8::from(v < 0);
                                let mag = u64::from(v.unsigned_abs());
                                if hard != b0 {
                                    costs[g][0] += mag;
                                } else {
                                    costs[g][1] += mag;
                                }
                            }
                            let Some((flips, cost)) = pick_type5_unique(costs, 0u64) else {
                                return self.canonical_i16(node_id, offset, size, alpha, out_beta);
                            };
                            *self.pm += cost;
                            write_group_beta(out_beta, beta0, flips);
                            maybe_update_u(node.needs_u_update(), self.u_buf, offset, out_beta);
                            Ok(())
                        }
                        NodeKind::Type3 { p_even, p_odd } => {
                            if self.has_sentinels {
                                return self.canonical_i16(node_id, offset, size, alpha, out_beta);
                            }
                            let parent_alpha = &alpha[size..size * 2];
                            let mut par = [0u8; 2];
                            let mut min1 = [i16::MAX; 2];
                            let mut min2 = [i16::MAX; 2];
                            let mut idx = [0usize; 2];
                            for (j, (&v, h)) in
                                parent_alpha.iter().zip(out_beta.iter_mut()).enumerate()
                            {
                                let g = j & 1;
                                let bit = u8::from(v < 0);
                                *h = bit;
                                par[g] ^= bit;
                                let sa = v >> 15;
                                let mag = (v ^ sa).wrapping_sub(sa);
                                if mag < min1[g] {
                                    min2[g] = min1[g];
                                    min1[g] = mag;
                                    idx[g] = j;
                                } else if mag < min2[g] {
                                    min2[g] = mag;
                                }
                            }
                            let req = [p_even ^ par[0], p_odd ^ par[1]];
                            for g in 0..2 {
                                if min2[g] == 0 || (req[g] == 1 && min1[g] == min2[g]) {
                                    return self
                                        .canonical_i16(node_id, offset, size, alpha, out_beta);
                                }
                            }
                            for g in 0..2 {
                                if req[g] == 1 {
                                    out_beta[idx[g]] ^= 1;
                                    *self.pm += u64::from(min1[g].unsigned_abs());
                                }
                            }
                            maybe_update_u(node.needs_u_update(), self.u_buf, offset, out_beta);
                            Ok(())
                        }
                        NodeKind::Type4 { parities } => {
                            if self.has_sentinels {
                                return self.canonical_i16(node_id, offset, size, alpha, out_beta);
                            }
                            let parent_alpha = &alpha[size..size * 2];
                            let mut par = [0u8; 4];
                            let mut min1 = [i16::MAX; 4];
                            let mut min2 = [i16::MAX; 4];
                            let mut idx = [0usize; 4];
                            for (j, (&v, h)) in
                                parent_alpha.iter().zip(out_beta.iter_mut()).enumerate()
                            {
                                let g = j & 3;
                                let bit = u8::from(v < 0);
                                *h = bit;
                                par[g] ^= bit;
                                let sa = v >> 15;
                                let mag = (v ^ sa).wrapping_sub(sa);
                                if mag < min1[g] {
                                    min2[g] = min1[g];
                                    min1[g] = mag;
                                    idx[g] = j;
                                } else if mag < min2[g] {
                                    min2[g] = mag;
                                }
                            }
                            let s0 = parities & 1;
                            let s1 = (parities >> 1) & 1;
                            let s2 = (parities >> 2) & 1;
                            let req0 = [(s0 ^ s1 ^ s2) ^ par[0], s1 ^ par[1], s2 ^ par[2], par[3]];
                            let req1 = [req0[0] ^ 1, req0[1] ^ 1, req0[2] ^ 1, req0[3] ^ 1];
                            let mut c0 = 0u64;
                            let mut c1 = 0u64;
                            for g in 0..4 {
                                if min2[g] == 0 || min1[g] == min2[g] {
                                    return self
                                        .canonical_i16(node_id, offset, size, alpha, out_beta);
                                }
                                if req0[g] == 1 {
                                    c0 += u64::from(min1[g].unsigned_abs());
                                } else {
                                    c1 += u64::from(min1[g].unsigned_abs());
                                }
                            }
                            if c0 == c1 {
                                return self.canonical_i16(node_id, offset, size, alpha, out_beta);
                            }
                            let (req, cost) = if c0 < c1 { (req0, c0) } else { (req1, c1) };
                            for g in 0..4 {
                                if req[g] == 1 {
                                    out_beta[idx[g]] ^= 1;
                                }
                            }
                            *self.pm += cost;
                            maybe_update_u(node.needs_u_update(), self.u_buf, offset, out_beta);
                            Ok(())
                        }
                        NodeKind::Internal => {
                            if size == 1 {
                                return self.canonical_i16(node_id, offset, size, alpha, out_beta);
                            }
                            let half = size >> 1;
                            let left_id = node_id * 2;
                            let left_node = self.tree.node(left_id);
                            let (child_alpha_all, parent_alpha) = alpha.split_at_mut(size);
                            let (a, b) = parent_alpha.split_at(half);
                            let (beta_left, beta_right) = out_beta.split_at_mut(half);

                            if !self.has_sentinels
                                && left_node.kind == NodeKind::Rate0
                                && left_node.is_all_zero_beta()
                            {
                                *self.pm += ops::rate0_zero_f_cost_and_g_zero_i16(
                                    self.tok,
                                    a,
                                    b,
                                    &mut child_alpha_all[half..size],
                                );
                                if left_node.needs_u_update() {
                                    self.u_buf[offset..offset + half].fill(0);
                                }
                                self.fast_i16(
                                    node_id * 2 + 1,
                                    offset + half,
                                    half,
                                    child_alpha_all,
                                    beta_right,
                                )?;
                                beta_left.copy_from_slice(beta_right);
                                return Ok(());
                            }

                            ops::f_min_sum_i16(self.tok, a, b, &mut child_alpha_all[half..size]);
                            self.fast_i16(left_id, offset, half, child_alpha_all, beta_left)?;

                            let zero_left = !self.has_sentinels && left_node.is_all_zero_beta();
                            if self.has_sentinels {
                                if g_i16_sentinel(a, b, beta_left, &mut child_alpha_all[half..size])
                                    .is_err()
                                {
                                    return Err(Error::EmptySupport { bit: offset + half });
                                }
                            } else if zero_left {
                                ops::g_zero_i16_finite(
                                    self.tok,
                                    a,
                                    b,
                                    &mut child_alpha_all[half..size],
                                );
                            } else {
                                ops::g_i16_finite(
                                    self.tok,
                                    a,
                                    b,
                                    beta_left,
                                    &mut child_alpha_all[half..size],
                                );
                            }

                            self.fast_i16(
                                node_id * 2 + 1,
                                offset + half,
                                half,
                                child_alpha_all,
                                beta_right,
                            )?;
                            if zero_left {
                                beta_left.copy_from_slice(beta_right);
                            } else {
                                ops::xor_assign_u8(self.tok, beta_left, beta_right);
                            }
                            Ok(())
                        }
                    }
                }

                fn fast_rate0_i16(
                    &mut self,
                    node_id: usize,
                    offset: usize,
                    size: usize,
                    alpha: &mut [i16],
                    out_beta: &mut [u8],
                ) -> Result<(), Error> {
                    let node = self.tree.node(node_id);
                    let parent_alpha = &alpha[size..size * 2];
                    let beta_c = self.tree.const_beta(node_id, size);
                    if self.has_sentinels {
                        let mut cost = 0u64;
                        for (&v, &b) in parent_alpha.iter().zip(beta_c) {
                            let hard = u8::from(v < 0);
                            if is_inf_i16(v) {
                                if hard != b {
                                    return self
                                        .canonical_i16(node_id, offset, size, alpha, out_beta);
                                }
                            } else if hard != b {
                                cost += u64::from(v.unsigned_abs());
                            }
                        }
                        *self.pm += cost;
                    } else {
                        *self.pm += ops::rate0_cost_i16_finite(self.tok, parent_alpha, beta_c);
                    }
                    out_beta.copy_from_slice(beta_c);
                    maybe_update_u(node.needs_u_update(), self.u_buf, offset, out_beta);
                    Ok(())
                }

                fn fast_rep_i16(
                    &mut self,
                    node_id: usize,
                    offset: usize,
                    size: usize,
                    alpha: &mut [i16],
                    out_beta: &mut [u8],
                ) -> Result<(), Error> {
                    let node = self.tree.node(node_id);
                    let parent_alpha = &alpha[size..size * 2];
                    let beta0 = self.tree.const_beta(node_id, size);
                    let chosen = if self.has_sentinels {
                        let mut feasible0 = true;
                        let mut feasible1 = true;
                        let mut c0 = 0u64;
                        let mut c1 = 0u64;
                        for (&v, &b0) in parent_alpha.iter().zip(beta0) {
                            let hard = u8::from(v < 0);
                            if is_inf_i16(v) {
                                if hard != b0 {
                                    feasible0 = false;
                                } else {
                                    feasible1 = false;
                                }
                            } else {
                                let mag = u64::from(v.unsigned_abs());
                                if hard != b0 {
                                    c0 += mag;
                                } else {
                                    c1 += mag;
                                }
                            }
                        }
                        pick_rep(feasible0, feasible1, c0, c1)
                    } else if node.is_zero_rep_beta0() {
                        let (c0, c1) = ops::rep_costs_i16_zero_beta0(self.tok, parent_alpha);
                        pick_rep(true, true, c0, c1)
                    } else {
                        let (c0, c1) = ops::rep_costs_i16_finite(self.tok, parent_alpha, beta0);
                        pick_rep(true, true, c0, c1)
                    };
                    let Some((flip, cost)) = chosen else {
                        return self.canonical_i16(node_id, offset, size, alpha, out_beta);
                    };
                    *self.pm += cost;
                    write_rep_beta(out_beta, beta0, flip);
                    maybe_update_u(node.needs_u_update(), self.u_buf, offset, out_beta);
                    Ok(())
                }

                // ========================================================================
                // Widened `i32` execution (`i16` inputs, or `i8` with `N >= 1024`)
                // ========================================================================

                #[allow(clippy::only_used_in_recursion)]
                fn canonical_i32(
                    &mut self,
                    node_id: usize,
                    offset: usize,
                    size: usize,
                    alpha: &mut [i32],
                    out_beta: &mut [u8],
                ) -> Result<(), Error> {
                    if size == 1 {
                        let llr = alpha[1];
                        let hard = u8::from(llr < 0);
                        let u_i = resolve_leaf_bit(self.tree, self.u_buf, offset, hard);
                        if is_inf_i32(llr) {
                            if u_i != hard {
                                return Err(Error::EmptySupport { bit: offset });
                            }
                        } else if u_i != hard {
                            *self.pm += u64::from(llr.unsigned_abs());
                        }
                        self.u_buf[offset] = u_i;
                        out_beta[0] = u_i;
                        return Ok(());
                    }

                    let half = size >> 1;
                    let (child_alpha_all, parent_alpha) = alpha.split_at_mut(size);
                    let (a, b) = parent_alpha.split_at(half);
                    let (beta_left, beta_right) = out_beta.split_at_mut(half);

                    ops::f_min_sum_i32(self.tok, a, b, &mut child_alpha_all[half..size]);
                    self.canonical_i32(node_id * 2, offset, half, child_alpha_all, beta_left)?;

                    let zero_left =
                        !self.has_sentinels && self.tree.node(node_id * 2).is_all_zero_beta();
                    if self.has_sentinels {
                        if g_i32_sentinel(a, b, beta_left, &mut child_alpha_all[half..size])
                            .is_err()
                        {
                            return Err(Error::EmptySupport { bit: offset + half });
                        }
                    } else if zero_left {
                        ops::g_zero_i32_finite(self.tok, a, b, &mut child_alpha_all[half..size]);
                    } else {
                        ops::g_i32_finite(
                            self.tok,
                            a,
                            b,
                            beta_left,
                            &mut child_alpha_all[half..size],
                        );
                    }

                    self.canonical_i32(
                        node_id * 2 + 1,
                        offset + half,
                        half,
                        child_alpha_all,
                        beta_right,
                    )?;
                    if zero_left {
                        beta_left.copy_from_slice(beta_right);
                    } else {
                        ops::xor_assign_u8(self.tok, beta_left, beta_right);
                    }
                    Ok(())
                }

                fn fast_i32(
                    &mut self,
                    node_id: usize,
                    offset: usize,
                    size: usize,
                    alpha: &mut [i32],
                    out_beta: &mut [u8],
                ) -> Result<(), Error> {
                    let node = self.tree.node(node_id);
                    match node.kind {
                        NodeKind::Rate0 => {
                            self.fast_rate0_i32(node_id, offset, size, alpha, out_beta)
                        }
                        NodeKind::Rep => self.fast_rep_i32(node_id, offset, size, alpha, out_beta),
                        NodeKind::Rate1 => {
                            if self.has_sentinels {
                                return self.canonical_i32(node_id, offset, size, alpha, out_beta);
                            }
                            let parent_alpha = &alpha[size..size * 2];
                            let res = ops::hard_parity_min_i32(self.tok, parent_alpha, out_beta);
                            if res.min1 == 0 {
                                if res.min2 > 0 {
                                    out_beta[res.index] ^= res.parity;
                                    maybe_update_u(
                                        node.needs_u_update(),
                                        self.u_buf,
                                        offset,
                                        out_beta,
                                    );
                                    return Ok(());
                                }
                                return self.canonical_i32(node_id, offset, size, alpha, out_beta);
                            }
                            maybe_update_u(node.needs_u_update(), self.u_buf, offset, out_beta);
                            Ok(())
                        }
                        NodeKind::Spc { parity } => {
                            if self.has_sentinels {
                                return self.canonical_i32(node_id, offset, size, alpha, out_beta);
                            }
                            let parent_alpha = &alpha[size..size * 2];
                            let res = ops::hard_parity_min_i32(self.tok, parent_alpha, out_beta);
                            let req = parity ^ res.parity;
                            if res.min2 == 0 || (req == 1 && res.min1 == res.min2) {
                                return self.canonical_i32(node_id, offset, size, alpha, out_beta);
                            }
                            if req == 1 {
                                out_beta[res.index] ^= 1;
                                *self.pm += u64::from(res.min1.unsigned_abs());
                            }
                            maybe_update_u(node.needs_u_update(), self.u_buf, offset, out_beta);
                            Ok(())
                        }
                        NodeKind::Type1 => {
                            if self.has_sentinels {
                                return self.canonical_i32(node_id, offset, size, alpha, out_beta);
                            }
                            let parent_alpha = &alpha[size..size * 2];
                            let beta0 = self.tree.const_beta(node_id, size);
                            let mut costs = [[0u64; 2]; 2];
                            for (j, (&v, &b0)) in parent_alpha.iter().zip(beta0).enumerate() {
                                let g = j & 1;
                                let hard = u8::from(v < 0);
                                let mag = u64::from(v.unsigned_abs());
                                if hard != b0 {
                                    costs[g][0] += mag;
                                } else {
                                    costs[g][1] += mag;
                                }
                            }
                            let (flips, cost) = pick_type1(costs[0], costs[1]);
                            *self.pm += cost;
                            write_group_beta(out_beta, beta0, flips);
                            maybe_update_u(node.needs_u_update(), self.u_buf, offset, out_beta);
                            Ok(())
                        }
                        NodeKind::Type2 => {
                            if self.has_sentinels {
                                return self.canonical_i32(node_id, offset, size, alpha, out_beta);
                            }
                            let parent_alpha = &alpha[size..size * 2];
                            let beta0 = self.tree.const_beta(node_id, size);
                            let mut costs = [[0u64; 2]; 4];
                            for (j, (&v, &b0)) in parent_alpha.iter().zip(beta0).enumerate() {
                                let g = j & 3;
                                let hard = u8::from(v < 0);
                                let mag = u64::from(v.unsigned_abs());
                                if hard != b0 {
                                    costs[g][0] += mag;
                                } else {
                                    costs[g][1] += mag;
                                }
                            }
                            let Some((flips, cost)) = pick_type2_unique(costs) else {
                                return self.canonical_i32(node_id, offset, size, alpha, out_beta);
                            };
                            *self.pm += cost;
                            write_group_beta(out_beta, beta0, flips);
                            maybe_update_u(node.needs_u_update(), self.u_buf, offset, out_beta);
                            Ok(())
                        }
                        NodeKind::Type5 => {
                            if self.has_sentinels {
                                return self.canonical_i32(node_id, offset, size, alpha, out_beta);
                            }
                            let parent_alpha = &alpha[size..size * 2];
                            let beta0 = self.tree.const_beta(node_id, size);
                            let mut costs = [[0u64; 2]; 4];
                            for (j, (&v, &b0)) in parent_alpha.iter().zip(beta0).enumerate() {
                                let g = j & 3;
                                let hard = u8::from(v < 0);
                                let mag = u64::from(v.unsigned_abs());
                                if hard != b0 {
                                    costs[g][0] += mag;
                                } else {
                                    costs[g][1] += mag;
                                }
                            }
                            let Some((flips, cost)) = pick_type5_unique(costs, 0u64) else {
                                return self.canonical_i32(node_id, offset, size, alpha, out_beta);
                            };
                            *self.pm += cost;
                            write_group_beta(out_beta, beta0, flips);
                            maybe_update_u(node.needs_u_update(), self.u_buf, offset, out_beta);
                            Ok(())
                        }
                        NodeKind::Type3 { p_even, p_odd } => {
                            if self.has_sentinels {
                                return self.canonical_i32(node_id, offset, size, alpha, out_beta);
                            }
                            let parent_alpha = &alpha[size..size * 2];
                            let mut par = [0u8; 2];
                            let mut min1 = [i32::MAX; 2];
                            let mut min2 = [i32::MAX; 2];
                            let mut idx = [0usize; 2];
                            for (j, (&v, h)) in
                                parent_alpha.iter().zip(out_beta.iter_mut()).enumerate()
                            {
                                let g = j & 1;
                                let bit = u8::from(v < 0);
                                *h = bit;
                                par[g] ^= bit;
                                let sa = v >> 31;
                                let mag = (v ^ sa).wrapping_sub(sa);
                                if mag < min1[g] {
                                    min2[g] = min1[g];
                                    min1[g] = mag;
                                    idx[g] = j;
                                } else if mag < min2[g] {
                                    min2[g] = mag;
                                }
                            }
                            let req = [p_even ^ par[0], p_odd ^ par[1]];
                            for g in 0..2 {
                                if min2[g] == 0 || (req[g] == 1 && min1[g] == min2[g]) {
                                    return self
                                        .canonical_i32(node_id, offset, size, alpha, out_beta);
                                }
                            }
                            for g in 0..2 {
                                if req[g] == 1 {
                                    out_beta[idx[g]] ^= 1;
                                    *self.pm += u64::from(min1[g].unsigned_abs());
                                }
                            }
                            maybe_update_u(node.needs_u_update(), self.u_buf, offset, out_beta);
                            Ok(())
                        }
                        NodeKind::Type4 { parities } => {
                            if self.has_sentinels {
                                return self.canonical_i32(node_id, offset, size, alpha, out_beta);
                            }
                            let parent_alpha = &alpha[size..size * 2];
                            let mut par = [0u8; 4];
                            let mut min1 = [i32::MAX; 4];
                            let mut min2 = [i32::MAX; 4];
                            let mut idx = [0usize; 4];
                            for (j, (&v, h)) in
                                parent_alpha.iter().zip(out_beta.iter_mut()).enumerate()
                            {
                                let g = j & 3;
                                let bit = u8::from(v < 0);
                                *h = bit;
                                par[g] ^= bit;
                                let sa = v >> 31;
                                let mag = (v ^ sa).wrapping_sub(sa);
                                if mag < min1[g] {
                                    min2[g] = min1[g];
                                    min1[g] = mag;
                                    idx[g] = j;
                                } else if mag < min2[g] {
                                    min2[g] = mag;
                                }
                            }
                            let s0 = parities & 1;
                            let s1 = (parities >> 1) & 1;
                            let s2 = (parities >> 2) & 1;
                            let req0 = [(s0 ^ s1 ^ s2) ^ par[0], s1 ^ par[1], s2 ^ par[2], par[3]];
                            let req1 = [req0[0] ^ 1, req0[1] ^ 1, req0[2] ^ 1, req0[3] ^ 1];
                            let mut c0 = 0u64;
                            let mut c1 = 0u64;
                            for g in 0..4 {
                                if min2[g] == 0 || min1[g] == min2[g] {
                                    return self
                                        .canonical_i32(node_id, offset, size, alpha, out_beta);
                                }
                                if req0[g] == 1 {
                                    c0 += u64::from(min1[g].unsigned_abs());
                                } else {
                                    c1 += u64::from(min1[g].unsigned_abs());
                                }
                            }
                            if c0 == c1 {
                                return self.canonical_i32(node_id, offset, size, alpha, out_beta);
                            }
                            let (req, cost) = if c0 < c1 { (req0, c0) } else { (req1, c1) };
                            for g in 0..4 {
                                if req[g] == 1 {
                                    out_beta[idx[g]] ^= 1;
                                }
                            }
                            *self.pm += cost;
                            maybe_update_u(node.needs_u_update(), self.u_buf, offset, out_beta);
                            Ok(())
                        }
                        NodeKind::Internal => {
                            if size == 1 {
                                return self.canonical_i32(node_id, offset, size, alpha, out_beta);
                            }
                            let half = size >> 1;
                            let left_id = node_id * 2;
                            let left_node = self.tree.node(left_id);
                            let (child_alpha_all, parent_alpha) = alpha.split_at_mut(size);
                            let (a, b) = parent_alpha.split_at(half);
                            let (beta_left, beta_right) = out_beta.split_at_mut(half);

                            if !self.has_sentinels
                                && left_node.kind == NodeKind::Rate0
                                && left_node.is_all_zero_beta()
                            {
                                *self.pm += ops::rate0_zero_f_cost_and_g_zero_i32(
                                    self.tok,
                                    a,
                                    b,
                                    &mut child_alpha_all[half..size],
                                );
                                if left_node.needs_u_update() {
                                    self.u_buf[offset..offset + half].fill(0);
                                }
                                self.fast_i32(
                                    node_id * 2 + 1,
                                    offset + half,
                                    half,
                                    child_alpha_all,
                                    beta_right,
                                )?;
                                beta_left.copy_from_slice(beta_right);
                                return Ok(());
                            }

                            ops::f_min_sum_i32(self.tok, a, b, &mut child_alpha_all[half..size]);
                            self.fast_i32(left_id, offset, half, child_alpha_all, beta_left)?;

                            let zero_left = !self.has_sentinels && left_node.is_all_zero_beta();
                            if self.has_sentinels {
                                if g_i32_sentinel(a, b, beta_left, &mut child_alpha_all[half..size])
                                    .is_err()
                                {
                                    return Err(Error::EmptySupport { bit: offset + half });
                                }
                            } else if zero_left {
                                ops::g_zero_i32_finite(
                                    self.tok,
                                    a,
                                    b,
                                    &mut child_alpha_all[half..size],
                                );
                            } else {
                                ops::g_i32_finite(
                                    self.tok,
                                    a,
                                    b,
                                    beta_left,
                                    &mut child_alpha_all[half..size],
                                );
                            }

                            self.fast_i32(
                                node_id * 2 + 1,
                                offset + half,
                                half,
                                child_alpha_all,
                                beta_right,
                            )?;
                            if zero_left {
                                beta_left.copy_from_slice(beta_right);
                            } else {
                                ops::xor_assign_u8(self.tok, beta_left, beta_right);
                            }
                            Ok(())
                        }
                    }
                }

                fn fast_rate0_i32(
                    &mut self,
                    node_id: usize,
                    offset: usize,
                    size: usize,
                    alpha: &mut [i32],
                    out_beta: &mut [u8],
                ) -> Result<(), Error> {
                    let node = self.tree.node(node_id);
                    let parent_alpha = &alpha[size..size * 2];
                    let beta_c = self.tree.const_beta(node_id, size);
                    if self.has_sentinels {
                        let mut cost = 0u64;
                        for (&v, &b) in parent_alpha.iter().zip(beta_c) {
                            let hard = u8::from(v < 0);
                            if is_inf_i32(v) {
                                if hard != b {
                                    return self
                                        .canonical_i32(node_id, offset, size, alpha, out_beta);
                                }
                            } else if hard != b {
                                cost += u64::from(v.unsigned_abs());
                            }
                        }
                        *self.pm += cost;
                    } else {
                        *self.pm += ops::rate0_cost_i32_finite(self.tok, parent_alpha, beta_c);
                    }
                    out_beta.copy_from_slice(beta_c);
                    maybe_update_u(node.needs_u_update(), self.u_buf, offset, out_beta);
                    Ok(())
                }

                fn fast_rep_i32(
                    &mut self,
                    node_id: usize,
                    offset: usize,
                    size: usize,
                    alpha: &mut [i32],
                    out_beta: &mut [u8],
                ) -> Result<(), Error> {
                    let node = self.tree.node(node_id);
                    let parent_alpha = &alpha[size..size * 2];
                    let beta0 = self.tree.const_beta(node_id, size);
                    let chosen = if self.has_sentinels {
                        let mut feasible0 = true;
                        let mut feasible1 = true;
                        let mut c0 = 0u64;
                        let mut c1 = 0u64;
                        for (&v, &b0) in parent_alpha.iter().zip(beta0) {
                            let hard = u8::from(v < 0);
                            if is_inf_i32(v) {
                                if hard != b0 {
                                    feasible0 = false;
                                } else {
                                    feasible1 = false;
                                }
                            } else {
                                let mag = u64::from(v.unsigned_abs());
                                if hard != b0 {
                                    c0 += mag;
                                } else {
                                    c1 += mag;
                                }
                            }
                        }
                        pick_rep(feasible0, feasible1, c0, c1)
                    } else if node.is_zero_rep_beta0() {
                        let (c0, c1) = ops::rep_costs_i32_zero_beta0(self.tok, parent_alpha);
                        pick_rep(true, true, c0, c1)
                    } else {
                        let (c0, c1) = ops::rep_costs_i32_finite(self.tok, parent_alpha, beta0);
                        pick_rep(true, true, c0, c1)
                    };
                    let Some((flip, cost)) = chosen else {
                        return self.canonical_i32(node_id, offset, size, alpha, out_beta);
                    };
                    *self.pm += cost;
                    write_rep_beta(out_beta, beta0, flip);
                    maybe_update_u(node.needs_u_update(), self.u_buf, offset, out_beta);
                    Ok(())
                }
            }

            impl ExecCtx<'_, f64> {
                #[allow(clippy::only_used_in_recursion)]
                fn canonical_f32<const EXACT: bool>(
                    &mut self,
                    node_id: usize,
                    offset: usize,
                    size: usize,
                    alpha: &mut [f32],
                    out_beta: &mut [u8],
                ) -> Result<(), Error> {
                    if size == 1 {
                        let llr = alpha[1];
                        let hard = u8::from(llr < 0.0);
                        let u_i = resolve_leaf_bit(self.tree, self.u_buf, offset, hard);
                        if llr.is_infinite() {
                            if u_i != hard {
                                return Err(Error::EmptySupport { bit: offset });
                            }
                        } else {
                            let abs_l = f64::from(llr.abs());
                            if u_i != hard {
                                *self.pm += abs_l;
                            }
                            if EXACT {
                                *self.pm += softplus_neg_f64(abs_l);
                            }
                        }
                        self.u_buf[offset] = u_i;
                        out_beta[0] = u_i;
                        return Ok(());
                    }

                    let half = size >> 1;
                    let (child_alpha_all, parent_alpha) = alpha.split_at_mut(size);
                    let (a, b) = parent_alpha.split_at(half);
                    let (beta_left, beta_right) = out_beta.split_at_mut(half);

                    if EXACT {
                        ops::f_exact_into(self.tok, a, b, &mut child_alpha_all[half..size]);
                    } else {
                        ops::f_min_sum_f32(self.tok, a, b, &mut child_alpha_all[half..size]);
                    }
                    self.canonical_f32::<EXACT>(
                        node_id * 2,
                        offset,
                        half,
                        child_alpha_all,
                        beta_left,
                    )?;

                    let zero_left = !EXACT
                        && !self.has_sentinels
                        && self.tree.node(node_id * 2).is_all_zero_beta();
                    let g_res = if EXACT {
                        ops::g_f32_exact(
                            self.tok,
                            a,
                            b,
                            beta_left,
                            &mut child_alpha_all[half..size],
                        )
                    } else if self.has_sentinels {
                        g_f32_sentinel(a, b, beta_left, &mut child_alpha_all[half..size])
                    } else if zero_left {
                        ops::g_zero_f32_finite(self.tok, a, b, &mut child_alpha_all[half..size]);
                        Ok(())
                    } else {
                        ops::g_f32_finite(
                            self.tok,
                            a,
                            b,
                            beta_left,
                            &mut child_alpha_all[half..size],
                        );
                        Ok(())
                    };
                    if g_res.is_err() {
                        return Err(Error::EmptySupport { bit: offset + half });
                    }

                    self.canonical_f32::<EXACT>(
                        node_id * 2 + 1,
                        offset + half,
                        half,
                        child_alpha_all,
                        beta_right,
                    )?;
                    if zero_left {
                        beta_left.copy_from_slice(beta_right);
                    } else {
                        ops::xor_assign_u8(self.tok, beta_left, beta_right);
                    }
                    Ok(())
                }

                fn fast_f32_min_sum(
                    &mut self,
                    node_id: usize,
                    offset: usize,
                    size: usize,
                    alpha: &mut [f32],
                    out_beta: &mut [u8],
                ) -> Result<(), Error> {
                    let node = self.tree.node(node_id);
                    match node.kind {
                        NodeKind::Rate0 => {
                            self.fast_rate0_f32(node_id, offset, size, alpha, out_beta)
                        }
                        NodeKind::Rep => self.fast_rep_f32(node_id, offset, size, alpha, out_beta),
                        NodeKind::Rate1 => {
                            if self.has_sentinels {
                                return self.canonical_f32::<false>(
                                    node_id, offset, size, alpha, out_beta,
                                );
                            }
                            let parent_alpha = &alpha[size..size * 2];
                            let res = ops::hard_parity_min_f32(self.tok, parent_alpha, out_beta);
                            if res.min1 == 0.0 {
                                if res.min2 > 0.0 {
                                    out_beta[res.index] ^= res.parity;
                                    maybe_update_u(
                                        node.needs_u_update(),
                                        self.u_buf,
                                        offset,
                                        out_beta,
                                    );
                                    return Ok(());
                                }
                                return self.canonical_f32::<false>(
                                    node_id, offset, size, alpha, out_beta,
                                );
                            }
                            maybe_update_u(node.needs_u_update(), self.u_buf, offset, out_beta);
                            Ok(())
                        }
                        NodeKind::Spc { parity } => {
                            if self.has_sentinels {
                                return self.canonical_f32::<false>(
                                    node_id, offset, size, alpha, out_beta,
                                );
                            }
                            let parent_alpha = &alpha[size..size * 2];
                            let res = ops::hard_parity_min_f32(self.tok, parent_alpha, out_beta);
                            let req = parity ^ res.parity;
                            if res.min2 == 0.0 || (req == 1 && res.min1 == res.min2) {
                                return self.canonical_f32::<false>(
                                    node_id, offset, size, alpha, out_beta,
                                );
                            }
                            if req == 1 {
                                out_beta[res.index] ^= 1;
                                *self.pm += f64::from(res.min1);
                            }
                            maybe_update_u(node.needs_u_update(), self.u_buf, offset, out_beta);
                            Ok(())
                        }
                        NodeKind::Type1 => {
                            if self.has_sentinels {
                                return self.canonical_f32::<false>(
                                    node_id, offset, size, alpha, out_beta,
                                );
                            }
                            let parent_alpha = &alpha[size..size * 2];
                            let beta0 = self.tree.const_beta(node_id, size);
                            let mut costs = [[0.0f64; 2]; 2];
                            for (j, (&v, &b0)) in parent_alpha.iter().zip(beta0).enumerate() {
                                let g = j & 1;
                                let hard = u8::from(v < 0.0);
                                let mag = f64::from(v.abs());
                                if hard != b0 {
                                    costs[g][0] += mag;
                                } else {
                                    costs[g][1] += mag;
                                }
                            }
                            let (flips, cost) = pick_type1_f64(costs[0], costs[1]);
                            *self.pm += cost;
                            write_group_beta(out_beta, beta0, flips);
                            maybe_update_u(node.needs_u_update(), self.u_buf, offset, out_beta);
                            Ok(())
                        }
                        NodeKind::Type2 => {
                            if self.has_sentinels {
                                return self.canonical_f32::<false>(
                                    node_id, offset, size, alpha, out_beta,
                                );
                            }
                            let parent_alpha = &alpha[size..size * 2];
                            let beta0 = self.tree.const_beta(node_id, size);
                            let mut costs = [[0.0f64; 2]; 4];
                            for (j, (&v, &b0)) in parent_alpha.iter().zip(beta0).enumerate() {
                                let g = j & 3;
                                let hard = u8::from(v < 0.0);
                                let mag = f64::from(v.abs());
                                if hard != b0 {
                                    costs[g][0] += mag;
                                } else {
                                    costs[g][1] += mag;
                                }
                            }
                            let Some((flips, cost)) = pick_type2_unique(costs) else {
                                return self.canonical_f32::<false>(
                                    node_id, offset, size, alpha, out_beta,
                                );
                            };
                            *self.pm += cost;
                            write_group_beta(out_beta, beta0, flips);
                            maybe_update_u(node.needs_u_update(), self.u_buf, offset, out_beta);
                            Ok(())
                        }
                        NodeKind::Type5 => {
                            if self.has_sentinels {
                                return self.canonical_f32::<false>(
                                    node_id, offset, size, alpha, out_beta,
                                );
                            }
                            let parent_alpha = &alpha[size..size * 2];
                            let beta0 = self.tree.const_beta(node_id, size);
                            let mut costs = [[0.0f64; 2]; 4];
                            for (j, (&v, &b0)) in parent_alpha.iter().zip(beta0).enumerate() {
                                let g = j & 3;
                                let hard = u8::from(v < 0.0);
                                let mag = f64::from(v.abs());
                                if hard != b0 {
                                    costs[g][0] += mag;
                                } else {
                                    costs[g][1] += mag;
                                }
                            }
                            let Some((flips, cost)) = pick_type5_unique(costs, 0.0f64) else {
                                return self.canonical_f32::<false>(
                                    node_id, offset, size, alpha, out_beta,
                                );
                            };
                            *self.pm += cost;
                            write_group_beta(out_beta, beta0, flips);
                            maybe_update_u(node.needs_u_update(), self.u_buf, offset, out_beta);
                            Ok(())
                        }
                        NodeKind::Type3 { p_even, p_odd } => {
                            if self.has_sentinels {
                                return self.canonical_f32::<false>(
                                    node_id, offset, size, alpha, out_beta,
                                );
                            }
                            let parent_alpha = &alpha[size..size * 2];
                            let mut par = [0u8; 2];
                            let mut min1 = [f32::INFINITY; 2];
                            let mut min2 = [f32::INFINITY; 2];
                            let mut idx = [0usize; 2];
                            for (j, (&v, h)) in
                                parent_alpha.iter().zip(out_beta.iter_mut()).enumerate()
                            {
                                let g = j & 1;
                                let bit = u8::from(v < 0.0);
                                *h = bit;
                                par[g] ^= bit;
                                let mag = v.abs();
                                if mag < min1[g] {
                                    min2[g] = min1[g];
                                    min1[g] = mag;
                                    idx[g] = j;
                                } else if mag < min2[g] {
                                    min2[g] = mag;
                                }
                            }
                            let req = [p_even ^ par[0], p_odd ^ par[1]];
                            for g in 0..2 {
                                if min2[g] == 0.0 || (req[g] == 1 && min1[g] == min2[g]) {
                                    return self.canonical_f32::<false>(
                                        node_id, offset, size, alpha, out_beta,
                                    );
                                }
                            }
                            for g in 0..2 {
                                if req[g] == 1 {
                                    out_beta[idx[g]] ^= 1;
                                    *self.pm += f64::from(min1[g]);
                                }
                            }
                            maybe_update_u(node.needs_u_update(), self.u_buf, offset, out_beta);
                            Ok(())
                        }
                        NodeKind::Type4 { parities } => {
                            if self.has_sentinels {
                                return self.canonical_f32::<false>(
                                    node_id, offset, size, alpha, out_beta,
                                );
                            }
                            let parent_alpha = &alpha[size..size * 2];
                            let mut par = [0u8; 4];
                            let mut min1 = [f32::INFINITY; 4];
                            let mut min2 = [f32::INFINITY; 4];
                            let mut idx = [0usize; 4];
                            for (j, (&v, h)) in
                                parent_alpha.iter().zip(out_beta.iter_mut()).enumerate()
                            {
                                let g = j & 3;
                                let bit = u8::from(v < 0.0);
                                *h = bit;
                                par[g] ^= bit;
                                let mag = v.abs();
                                if mag < min1[g] {
                                    min2[g] = min1[g];
                                    min1[g] = mag;
                                    idx[g] = j;
                                } else if mag < min2[g] {
                                    min2[g] = mag;
                                }
                            }
                            let s0 = parities & 1;
                            let s1 = (parities >> 1) & 1;
                            let s2 = (parities >> 2) & 1;
                            let req0 = [(s0 ^ s1 ^ s2) ^ par[0], s1 ^ par[1], s2 ^ par[2], par[3]];
                            let req1 = [req0[0] ^ 1, req0[1] ^ 1, req0[2] ^ 1, req0[3] ^ 1];
                            let mut c0 = 0.0f64;
                            let mut c1 = 0.0f64;
                            for g in 0..4 {
                                if min2[g] == 0.0 || min1[g] == min2[g] {
                                    return self.canonical_f32::<false>(
                                        node_id, offset, size, alpha, out_beta,
                                    );
                                }
                                if req0[g] == 1 {
                                    c0 += f64::from(min1[g]);
                                } else {
                                    c1 += f64::from(min1[g]);
                                }
                            }
                            if c0 == c1 {
                                return self.canonical_f32::<false>(
                                    node_id, offset, size, alpha, out_beta,
                                );
                            }
                            let (req, cost) = if c0 < c1 { (req0, c0) } else { (req1, c1) };
                            for g in 0..4 {
                                if req[g] == 1 {
                                    out_beta[idx[g]] ^= 1;
                                }
                            }
                            *self.pm += cost;
                            maybe_update_u(node.needs_u_update(), self.u_buf, offset, out_beta);
                            Ok(())
                        }
                        NodeKind::Internal => {
                            if size == 1 {
                                return self.canonical_f32::<false>(
                                    node_id, offset, size, alpha, out_beta,
                                );
                            }
                            let half = size >> 1;
                            let left_id = node_id * 2;
                            let left_node = self.tree.node(left_id);
                            let (child_alpha_all, parent_alpha) = alpha.split_at_mut(size);
                            let (a, b) = parent_alpha.split_at(half);
                            let (beta_left, beta_right) = out_beta.split_at_mut(half);

                            if !self.has_sentinels
                                && left_node.kind == NodeKind::Rate0
                                && left_node.is_all_zero_beta()
                            {
                                *self.pm += ops::rate0_zero_f_cost_and_g_zero_f32(
                                    self.tok,
                                    a,
                                    b,
                                    &mut child_alpha_all[half..size],
                                );
                                if left_node.needs_u_update() {
                                    self.u_buf[offset..offset + half].fill(0);
                                }
                                self.fast_f32_min_sum(
                                    node_id * 2 + 1,
                                    offset + half,
                                    half,
                                    child_alpha_all,
                                    beta_right,
                                )?;
                                beta_left.copy_from_slice(beta_right);
                                return Ok(());
                            }

                            ops::f_min_sum_f32(self.tok, a, b, &mut child_alpha_all[half..size]);
                            self.fast_f32_min_sum(
                                left_id,
                                offset,
                                half,
                                child_alpha_all,
                                beta_left,
                            )?;

                            let zero_left = !self.has_sentinels && left_node.is_all_zero_beta();
                            if self.has_sentinels {
                                if g_f32_sentinel(a, b, beta_left, &mut child_alpha_all[half..size])
                                    .is_err()
                                {
                                    return Err(Error::EmptySupport { bit: offset + half });
                                }
                            } else if zero_left {
                                ops::g_zero_f32_finite(
                                    self.tok,
                                    a,
                                    b,
                                    &mut child_alpha_all[half..size],
                                );
                            } else {
                                ops::g_f32_finite(
                                    self.tok,
                                    a,
                                    b,
                                    beta_left,
                                    &mut child_alpha_all[half..size],
                                );
                            }

                            self.fast_f32_min_sum(
                                node_id * 2 + 1,
                                offset + half,
                                half,
                                child_alpha_all,
                                beta_right,
                            )?;
                            if zero_left {
                                beta_left.copy_from_slice(beta_right);
                            } else {
                                ops::xor_assign_u8(self.tok, beta_left, beta_right);
                            }
                            Ok(())
                        }
                    }
                }

                fn fast_rate0_f32(
                    &mut self,
                    node_id: usize,
                    offset: usize,
                    size: usize,
                    alpha: &mut [f32],
                    out_beta: &mut [u8],
                ) -> Result<(), Error> {
                    let node = self.tree.node(node_id);
                    let parent_alpha = &alpha[size..size * 2];
                    let beta_c = self.tree.const_beta(node_id, size);
                    if self.has_sentinels {
                        let mut cost = 0.0f64;
                        for (&v, &b) in parent_alpha.iter().zip(beta_c) {
                            let hard = u8::from(v < 0.0);
                            if v.is_infinite() {
                                if hard != b {
                                    return self.canonical_f32::<false>(
                                        node_id, offset, size, alpha, out_beta,
                                    );
                                }
                            } else if hard != b {
                                cost += f64::from(v.abs());
                            }
                        }
                        *self.pm += cost;
                    } else {
                        *self.pm += ops::rate0_cost_f32_finite(self.tok, parent_alpha, beta_c);
                    }
                    out_beta.copy_from_slice(beta_c);
                    maybe_update_u(node.needs_u_update(), self.u_buf, offset, out_beta);
                    Ok(())
                }

                fn fast_rep_f32(
                    &mut self,
                    node_id: usize,
                    offset: usize,
                    size: usize,
                    alpha: &mut [f32],
                    out_beta: &mut [u8],
                ) -> Result<(), Error> {
                    let node = self.tree.node(node_id);
                    let parent_alpha = &alpha[size..size * 2];
                    let beta0 = self.tree.const_beta(node_id, size);
                    let chosen = if self.has_sentinels {
                        let mut feasible0 = true;
                        let mut feasible1 = true;
                        let mut c0 = 0.0f64;
                        let mut c1 = 0.0f64;
                        for (&v, &b0) in parent_alpha.iter().zip(beta0) {
                            let hard = u8::from(v < 0.0);
                            if v.is_infinite() {
                                if hard != b0 {
                                    feasible0 = false;
                                } else {
                                    feasible1 = false;
                                }
                            } else {
                                let mag = f64::from(v.abs());
                                if hard != b0 {
                                    c0 += mag;
                                } else {
                                    c1 += mag;
                                }
                            }
                        }
                        pick_rep(feasible0, feasible1, c0, c1)
                    } else if node.is_zero_rep_beta0() {
                        let (c0, c1) = ops::rep_costs_f32_zero_beta0(self.tok, parent_alpha);
                        pick_rep(true, true, c0, c1)
                    } else {
                        let (c0, c1) = ops::rep_costs_f32_finite(self.tok, parent_alpha, beta0);
                        pick_rep(true, true, c0, c1)
                    };
                    let Some((flip, cost)) = chosen else {
                        return self.canonical_f32::<false>(node_id, offset, size, alpha, out_beta);
                    };
                    *self.pm += cost;
                    write_rep_beta(out_beta, beta0, flip);
                    maybe_update_u(node.needs_u_update(), self.u_buf, offset, out_beta);
                    Ok(())
                }
            }

            #[inline]
            pub(super) fn run_i16_inner(
                tok: $tok,
                tree: &PolarTree,
                use_fast: bool,
                has_sentinels: bool,
                alpha: &mut [i16],
                u_buf: &mut [u8],
                x_buf: &mut [u8],
            ) -> Result<DecodeReport, Error> {
                let n = tree.len();
                let mut pm = 0u64;
                let mut ctx = ExecCtx {
                    tok,
                    tree,
                    has_sentinels,
                    u_buf,
                    pm: &mut pm,
                };
                if use_fast {
                    ctx.fast_i16(1, 0, n, alpha, x_buf)?;
                    ctx.u_buf.copy_from_slice(x_buf);
                    polar_transform_validated(ctx.u_buf);
                } else {
                    ctx.canonical_i16(1, 0, n, alpha, x_buf)?;
                }
                Ok(DecodeReport {
                    surviving_paths: 1,
                    selected_rank: 0,
                    path_metric: PathMetric::Integer(pm),
                })
            }

            #[inline]
            pub(super) fn run_i32_inner(
                tok: $tok,
                tree: &PolarTree,
                use_fast: bool,
                has_sentinels: bool,
                alpha: &mut [i32],
                u_buf: &mut [u8],
                x_buf: &mut [u8],
            ) -> Result<DecodeReport, Error> {
                let n = tree.len();
                let mut pm = 0u64;
                let mut ctx = ExecCtx {
                    tok,
                    tree,
                    has_sentinels,
                    u_buf,
                    pm: &mut pm,
                };
                if use_fast {
                    ctx.fast_i32(1, 0, n, alpha, x_buf)?;
                    ctx.u_buf.copy_from_slice(x_buf);
                    polar_transform_validated(ctx.u_buf);
                } else {
                    ctx.canonical_i32(1, 0, n, alpha, x_buf)?;
                }
                Ok(DecodeReport {
                    surviving_paths: 1,
                    selected_rank: 0,
                    path_metric: PathMetric::Integer(pm),
                })
            }

            #[inline]
            #[allow(clippy::too_many_arguments)]
            pub(super) fn run_f32_inner(
                tok: $tok,
                tree: &PolarTree,
                rule: Rule,
                traversal: Traversal,
                has_sentinels: bool,
                alpha: &mut [f32],
                u_buf: &mut [u8],
                x_buf: &mut [u8],
            ) -> Result<DecodeReport, Error> {
                let n = tree.len();
                let mut pm = 0.0f64;
                let mut ctx = ExecCtx {
                    tok,
                    tree,
                    has_sentinels,
                    u_buf,
                    pm: &mut pm,
                };
                match (rule, traversal) {
                    (Rule::MinSum, Traversal::Fast) => {
                        ctx.fast_f32_min_sum(1, 0, n, alpha, x_buf)?;
                        ctx.u_buf.copy_from_slice(x_buf);
                        polar_transform_validated(ctx.u_buf);
                    }
                    (Rule::MinSum, Traversal::Canonical) => {
                        ctx.canonical_f32::<false>(1, 0, n, alpha, x_buf)?;
                    }
                    (Rule::Exact, _) => {
                        ctx.canonical_f32::<true>(1, 0, n, alpha, x_buf)?;
                    }
                }
                Ok(DecodeReport {
                    surviving_paths: 1,
                    selected_rank: 0,
                    path_metric: PathMetric::Real(pm),
                })
            }
        }
    };
}

def_sc_tier!(tier_scalar, ops_scalar, ());
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
def_sc_tier!(tier_v1, ops_v1, archmage::X64V1Token);
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
def_sc_tier!(tier_v2, ops_v2, archmage::X64V2Token);
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
def_sc_tier!(tier_v3, ops_v3, archmage::X64V3Token);
#[cfg(all(feature = "simd512", target_arch = "x86_64"))]
def_sc_tier!(tier_v4, ops_v4, archmage::X64V4Token);

#[cfg(all(feature = "simd512", target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
fn sc_frame_v4(
    tok: archmage::X64V4Token,
    tree: &PolarTree,
    rule: Rule,
    traversal: Traversal,
    has_sentinels: bool,
    alpha_i16: &mut [i16],
    alpha_i32: &mut [i32],
    alpha_f32: &mut [f32],
    u_buf: &mut [u8],
    x_buf: &mut [u8],
) -> Result<DecodeReport, Error> {
    let use_fast = rule == Rule::MinSum && traversal == Traversal::Fast;
    if !alpha_i16.is_empty() {
        tier_v4::run_i16_inner(tok, tree, use_fast, has_sentinels, alpha_i16, u_buf, x_buf)
    } else if !alpha_i32.is_empty() {
        tier_v4::run_i32_inner(tok, tree, use_fast, has_sentinels, alpha_i32, u_buf, x_buf)
    } else {
        tier_v4::run_f32_inner(
            tok,
            tree,
            rule,
            traversal,
            has_sentinels,
            alpha_f32,
            u_buf,
            x_buf,
        )
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
fn sc_frame_v3(
    tok: archmage::X64V3Token,
    tree: &PolarTree,
    rule: Rule,
    traversal: Traversal,
    has_sentinels: bool,
    alpha_i16: &mut [i16],
    alpha_i32: &mut [i32],
    alpha_f32: &mut [f32],
    u_buf: &mut [u8],
    x_buf: &mut [u8],
) -> Result<DecodeReport, Error> {
    let use_fast = rule == Rule::MinSum && traversal == Traversal::Fast;
    if !alpha_i16.is_empty() {
        tier_v3::run_i16_inner(tok, tree, use_fast, has_sentinels, alpha_i16, u_buf, x_buf)
    } else if !alpha_i32.is_empty() {
        tier_v3::run_i32_inner(tok, tree, use_fast, has_sentinels, alpha_i32, u_buf, x_buf)
    } else {
        tier_v3::run_f32_inner(
            tok,
            tree,
            rule,
            traversal,
            has_sentinels,
            alpha_f32,
            u_buf,
            x_buf,
        )
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
fn sc_frame_v2(
    tok: archmage::X64V2Token,
    tree: &PolarTree,
    rule: Rule,
    traversal: Traversal,
    has_sentinels: bool,
    alpha_i16: &mut [i16],
    alpha_i32: &mut [i32],
    alpha_f32: &mut [f32],
    u_buf: &mut [u8],
    x_buf: &mut [u8],
) -> Result<DecodeReport, Error> {
    let use_fast = rule == Rule::MinSum && traversal == Traversal::Fast;
    if !alpha_i16.is_empty() {
        tier_v2::run_i16_inner(tok, tree, use_fast, has_sentinels, alpha_i16, u_buf, x_buf)
    } else if !alpha_i32.is_empty() {
        tier_v2::run_i32_inner(tok, tree, use_fast, has_sentinels, alpha_i32, u_buf, x_buf)
    } else {
        tier_v2::run_f32_inner(
            tok,
            tree,
            rule,
            traversal,
            has_sentinels,
            alpha_f32,
            u_buf,
            x_buf,
        )
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
fn sc_frame_v1(
    tok: archmage::X64V1Token,
    tree: &PolarTree,
    rule: Rule,
    traversal: Traversal,
    has_sentinels: bool,
    alpha_i16: &mut [i16],
    alpha_i32: &mut [i32],
    alpha_f32: &mut [f32],
    u_buf: &mut [u8],
    x_buf: &mut [u8],
) -> Result<DecodeReport, Error> {
    let use_fast = rule == Rule::MinSum && traversal == Traversal::Fast;
    if !alpha_i16.is_empty() {
        tier_v1::run_i16_inner(tok, tree, use_fast, has_sentinels, alpha_i16, u_buf, x_buf)
    } else if !alpha_i32.is_empty() {
        tier_v1::run_i32_inner(tok, tree, use_fast, has_sentinels, alpha_i32, u_buf, x_buf)
    } else {
        tier_v1::run_f32_inner(
            tok,
            tree,
            rule,
            traversal,
            has_sentinels,
            alpha_f32,
            u_buf,
            x_buf,
        )
    }
}

pub(crate) fn decode_frame<L: Llr>(
    tree: &PolarTree,
    rule: Rule,
    traversal: Traversal,
    channel: &[L],
    ws: &mut ScWorkspace<L>,
) -> Result<DecodeReport, Error> {
    let n = tree.len();
    let has_sentinels = if !ws.alpha_i16.is_empty() {
        ingest_i16(channel, &mut ws.alpha_i16[n..n * 2])
    } else if ws.kind.is_integer() {
        ingest_i32(channel, &mut ws.alpha_i32[n..n * 2])
    } else {
        ingest_f32(channel, &mut ws.alpha_f32[n..n * 2])
    };

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match x86_token() {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => {
            return sc_frame_v4(
                t,
                tree,
                rule,
                traversal,
                has_sentinels,
                &mut ws.alpha_i16,
                &mut ws.alpha_i32,
                &mut ws.alpha_f32,
                &mut ws.u_buf,
                &mut ws.x_buf,
            );
        }
        X86Token::V3(t) => {
            return sc_frame_v3(
                t,
                tree,
                rule,
                traversal,
                has_sentinels,
                &mut ws.alpha_i16,
                &mut ws.alpha_i32,
                &mut ws.alpha_f32,
                &mut ws.u_buf,
                &mut ws.x_buf,
            );
        }
        X86Token::V2(t) => {
            return sc_frame_v2(
                t,
                tree,
                rule,
                traversal,
                has_sentinels,
                &mut ws.alpha_i16,
                &mut ws.alpha_i32,
                &mut ws.alpha_f32,
                &mut ws.u_buf,
                &mut ws.x_buf,
            );
        }
        X86Token::V1(t) => {
            return sc_frame_v1(
                t,
                tree,
                rule,
                traversal,
                has_sentinels,
                &mut ws.alpha_i16,
                &mut ws.alpha_i32,
                &mut ws.alpha_f32,
                &mut ws.u_buf,
                &mut ws.x_buf,
            );
        }
        X86Token::Scalar => {}
    }

    let use_fast = rule == Rule::MinSum && traversal == Traversal::Fast;
    if !ws.alpha_i16.is_empty() {
        tier_scalar::run_i16_inner(
            (),
            tree,
            use_fast,
            has_sentinels,
            &mut ws.alpha_i16,
            &mut ws.u_buf,
            &mut ws.x_buf,
        )
    } else if ws.kind.is_integer() {
        tier_scalar::run_i32_inner(
            (),
            tree,
            use_fast,
            has_sentinels,
            &mut ws.alpha_i32,
            &mut ws.u_buf,
            &mut ws.x_buf,
        )
    } else {
        tier_scalar::run_f32_inner(
            (),
            tree,
            rule,
            traversal,
            has_sentinels,
            &mut ws.alpha_f32,
            &mut ws.u_buf,
            &mut ws.x_buf,
        )
    }
}
