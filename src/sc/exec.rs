//! Canonical and Fast-SSC single-path execution kernels.

use super::workspace::ScWorkspace;
use crate::arith::{I32_NEG_INF, I32_POS_INF, ingest_f32, ingest_i32};
use crate::kernel::{
    f_exact_into, f_min_sum_f32, f_min_sum_i32, g_f32_exact, g_f32_finite, g_f32_sentinel,
    g_i32_finite, g_i32_sentinel, g_zero_f32_finite, g_zero_i32_finite, hard_parity_min_i32,
    rate0_cost_f32_finite, rate0_cost_i32_finite, rate0_zero_f_cost_and_g_zero_f32,
    rate0_zero_f_cost_and_g_zero_i32, rep_costs_f32_finite, rep_costs_i32_finite, xor_assign_u8,
};
use crate::math::softplus_neg_f64;
use crate::tree::{LeafKind, NodeKind, PolarTree, polar_transform_validated};
use crate::{DecodeReport, Error, PathMetric, Rule, Traversal};
use softmetric::llr::Llr;

struct ExecCtx<'a, P> {
    tree: &'a PolarTree,
    has_sentinels: bool,
    u_buf: &'a mut [u8],
    pm: &'a mut P,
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
fn hard_parity_min_f32(llrs: &[f32], hard_out: &mut [u8]) -> (u8, f32, f32, usize) {
    debug_assert_eq!(llrs.len(), hard_out.len());
    debug_assert!(!llrs.is_empty());
    let mut parity = 0u8;
    let mut min1 = f32::INFINITY;
    let mut min2 = f32::INFINITY;
    let mut index = 0usize;
    for (i, (&v, h)) in llrs.iter().zip(hard_out.iter_mut()).enumerate() {
        let bit = u8::from(v < 0.0);
        *h = bit;
        parity ^= bit;
        let mag = v.abs();
        if mag < min1 {
            min2 = min1;
            min1 = mag;
            index = i;
        } else if mag < min2 {
            min2 = mag;
        }
    }
    (parity, min1, min2, index)
}

impl ExecCtx<'_, u64> {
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

        f_min_sum_i32(a, b, &mut child_alpha_all[half..size]);
        self.canonical_i32(node_id * 2, offset, half, child_alpha_all, beta_left)?;

        let zero_left = !self.has_sentinels && self.tree.node(node_id * 2).is_all_zero_beta();
        if self.has_sentinels {
            if g_i32_sentinel(a, b, beta_left, &mut child_alpha_all[half..size]).is_err() {
                return Err(Error::EmptySupport { bit: offset + half });
            }
        } else if zero_left {
            g_zero_i32_finite(a, b, &mut child_alpha_all[half..size]);
        } else {
            g_i32_finite(a, b, beta_left, &mut child_alpha_all[half..size]);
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
            xor_assign_u8(beta_left, beta_right);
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
            NodeKind::Rate0 => self.fast_rate0_i32(node_id, offset, size, alpha, out_beta),
            NodeKind::Rep => self.fast_rep_i32(node_id, offset, size, alpha, out_beta),
            NodeKind::Rate1 => {
                if self.has_sentinels {
                    return self.canonical_i32(node_id, offset, size, alpha, out_beta);
                }
                let parent_alpha = &alpha[size..size * 2];
                let res = hard_parity_min_i32(parent_alpha, out_beta);
                if res.min1 == 0 {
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
                let res = hard_parity_min_i32(parent_alpha, out_beta);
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
                    *self.pm +=
                        rate0_zero_f_cost_and_g_zero_i32(a, b, &mut child_alpha_all[half..size]);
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

                f_min_sum_i32(a, b, &mut child_alpha_all[half..size]);
                self.fast_i32(left_id, offset, half, child_alpha_all, beta_left)?;

                let zero_left = !self.has_sentinels && left_node.is_all_zero_beta();
                if self.has_sentinels {
                    if g_i32_sentinel(a, b, beta_left, &mut child_alpha_all[half..size]).is_err() {
                        return Err(Error::EmptySupport { bit: offset + half });
                    }
                } else if zero_left {
                    g_zero_i32_finite(a, b, &mut child_alpha_all[half..size]);
                } else {
                    g_i32_finite(a, b, beta_left, &mut child_alpha_all[half..size]);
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
                    xor_assign_u8(beta_left, beta_right);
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
                        return self.canonical_i32(node_id, offset, size, alpha, out_beta);
                    }
                } else if hard != b {
                    cost += u64::from(v.unsigned_abs());
                }
            }
            *self.pm += cost;
        } else {
            *self.pm += rate0_cost_i32_finite(parent_alpha, beta_c);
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
        } else {
            let (c0, c1) = rep_costs_i32_finite(parent_alpha, beta0);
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
            f_exact_into(a, b, &mut child_alpha_all[half..size]);
        } else {
            f_min_sum_f32(a, b, &mut child_alpha_all[half..size]);
        }
        self.canonical_f32::<EXACT>(node_id * 2, offset, half, child_alpha_all, beta_left)?;

        let zero_left =
            !EXACT && !self.has_sentinels && self.tree.node(node_id * 2).is_all_zero_beta();
        let g_res = if EXACT {
            g_f32_exact(a, b, beta_left, &mut child_alpha_all[half..size])
        } else if self.has_sentinels {
            g_f32_sentinel(a, b, beta_left, &mut child_alpha_all[half..size])
        } else if zero_left {
            g_zero_f32_finite(a, b, &mut child_alpha_all[half..size]);
            Ok(())
        } else {
            g_f32_finite(a, b, beta_left, &mut child_alpha_all[half..size]);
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
            xor_assign_u8(beta_left, beta_right);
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
            NodeKind::Rate0 => self.fast_rate0_f32(node_id, offset, size, alpha, out_beta),
            NodeKind::Rep => self.fast_rep_f32(node_id, offset, size, alpha, out_beta),
            NodeKind::Rate1 => {
                if self.has_sentinels {
                    return self.canonical_f32::<false>(node_id, offset, size, alpha, out_beta);
                }
                let parent_alpha = &alpha[size..size * 2];
                for (&v, out) in parent_alpha.iter().zip(out_beta.iter_mut()) {
                    if v == 0.0 {
                        return self.canonical_f32::<false>(node_id, offset, size, alpha, out_beta);
                    }
                    *out = u8::from(v < 0.0);
                }
                maybe_update_u(node.needs_u_update(), self.u_buf, offset, out_beta);
                Ok(())
            }
            NodeKind::Spc { parity } => {
                if self.has_sentinels {
                    return self.canonical_f32::<false>(node_id, offset, size, alpha, out_beta);
                }
                let parent_alpha = &alpha[size..size * 2];
                let (hard_parity, min1, min2, index) = hard_parity_min_f32(parent_alpha, out_beta);
                let req = parity ^ hard_parity;
                if min2 == 0.0 || (req == 1 && min1 == min2) {
                    return self.canonical_f32::<false>(node_id, offset, size, alpha, out_beta);
                }
                if req == 1 {
                    out_beta[index] ^= 1;
                    *self.pm += f64::from(min1);
                }
                maybe_update_u(node.needs_u_update(), self.u_buf, offset, out_beta);
                Ok(())
            }
            NodeKind::Internal => {
                if size == 1 {
                    return self.canonical_f32::<false>(node_id, offset, size, alpha, out_beta);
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
                    *self.pm +=
                        rate0_zero_f_cost_and_g_zero_f32(a, b, &mut child_alpha_all[half..size]);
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

                f_min_sum_f32(a, b, &mut child_alpha_all[half..size]);
                self.fast_f32_min_sum(left_id, offset, half, child_alpha_all, beta_left)?;

                let zero_left = !self.has_sentinels && left_node.is_all_zero_beta();
                if self.has_sentinels {
                    if g_f32_sentinel(a, b, beta_left, &mut child_alpha_all[half..size]).is_err() {
                        return Err(Error::EmptySupport { bit: offset + half });
                    }
                } else if zero_left {
                    g_zero_f32_finite(a, b, &mut child_alpha_all[half..size]);
                } else {
                    g_f32_finite(a, b, beta_left, &mut child_alpha_all[half..size]);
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
                    xor_assign_u8(beta_left, beta_right);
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
                        return self.canonical_f32::<false>(node_id, offset, size, alpha, out_beta);
                    }
                } else if hard != b {
                    cost += f64::from(v.abs());
                }
            }
            *self.pm += cost;
        } else {
            *self.pm += rate0_cost_f32_finite(parent_alpha, beta_c);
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
        } else {
            let (c0, c1) = rep_costs_f32_finite(parent_alpha, beta0);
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

pub(crate) fn decode_frame<L: Llr>(
    tree: &PolarTree,
    rule: Rule,
    traversal: Traversal,
    channel: &[L],
    ws: &mut ScWorkspace<L>,
) -> Result<DecodeReport, Error> {
    let n = tree.len();
    let use_fast = rule == Rule::MinSum && traversal == Traversal::Fast;

    if ws.kind.is_integer() {
        let has_sentinels = ingest_i32(channel, &mut ws.alpha_i32[n..n * 2]);
        let mut pm = 0u64;
        let mut ctx = ExecCtx {
            tree,
            has_sentinels,
            u_buf: &mut ws.u_buf,
            pm: &mut pm,
        };
        if use_fast {
            ctx.fast_i32(1, 0, n, &mut ws.alpha_i32, &mut ws.x_buf)?;
            ctx.u_buf.copy_from_slice(&ws.x_buf);
            polar_transform_validated(ctx.u_buf);
        } else {
            ctx.canonical_i32(1, 0, n, &mut ws.alpha_i32, &mut ws.x_buf)?;
        }
        Ok(DecodeReport {
            surviving_paths: 1,
            selected_rank: 0,
            path_metric: PathMetric::Integer(pm),
        })
    } else {
        let has_sentinels = ingest_f32(channel, &mut ws.alpha_f32[n..n * 2]);
        let mut pm = 0.0f64;
        let mut ctx = ExecCtx {
            tree,
            has_sentinels,
            u_buf: &mut ws.u_buf,
            pm: &mut pm,
        };
        match (rule, traversal) {
            (Rule::MinSum, Traversal::Fast) => {
                ctx.fast_f32_min_sum(1, 0, n, &mut ws.alpha_f32, &mut ws.x_buf)?;
                ctx.u_buf.copy_from_slice(&ws.x_buf);
                polar_transform_validated(ctx.u_buf);
            }
            (Rule::MinSum, Traversal::Canonical) => {
                ctx.canonical_f32::<false>(1, 0, n, &mut ws.alpha_f32, &mut ws.x_buf)?;
            }
            (Rule::Exact, _) => {
                ctx.canonical_f32::<true>(1, 0, n, &mut ws.alpha_f32, &mut ws.x_buf)?;
            }
        }
        Ok(DecodeReport {
            surviving_paths: 1,
            selected_rank: 0,
            path_metric: PathMetric::Real(pm),
        })
    }
}
