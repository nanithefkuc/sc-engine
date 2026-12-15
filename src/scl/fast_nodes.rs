//! Fast-SSCL constituent shortcuts (`Rate0`, `Rep`, `Rate1`, `SPC`) with exact
//! canonical sufficiency certificates and canonical `u`-rank restoration.

use crate::scl::exec::{
    CompactFork, DecodeCtx, NodeSlice, SclDialect, cmp_compact_fork, commit_fork_survivors,
};
use crate::scl::lazy::LazyBanks;
use crate::scl::workspace::{FastCand, ForkItem, GenCand, PathState, TraceNode};
use crate::tree::{CompiledNode, LeafKind, NodeKind, PolarTree, polar_transform_validated};

#[derive(Clone, Copy)]
struct FastCandMask<P> {
    pm: P,
    p_idx: u16,
    slot: u16,
    mask: u16,
    pivot_flipped: bool,
}

/// Attempt to decode a constituent node via Fast-SSCL shortcuts.
///
/// Returns `true` if handled and committed into `banks` and `state`; returns
/// `false` without mutating any state when canonical recursion is required.
pub(crate) fn try_fast_node<D: SclDialect>(
    ctx: DecodeCtx<'_>,
    node: NodeSlice,
    kind: NodeKind,
    banks: &mut LazyBanks<'_, D::Elem>,
    state: &mut PathState<D::Pm>,
) -> bool {
    debug_assert!(ctx.has_sentinels);
    match kind {
        NodeKind::Rate0 => try_rate0::<D>(ctx, node, banks, state),
        NodeKind::Rep => try_rep::<D>(ctx, node, banks, state),
        NodeKind::Rate1 | NodeKind::Spc { .. } | NodeKind::Internal => false,
    }
}

fn rate0_cost_sentinel<D: SclDialect>(llrs: &[D::Elem], beta: &[u8]) -> Option<D::Pm> {
    let mut acc = D::ZERO_PM;
    for (&v, &b) in llrs.iter().zip(beta) {
        if D::is_pos_inf(v) {
            if b != 0 {
                return None;
            }
        } else if D::is_neg_inf(v) {
            if b == 0 {
                return None;
            }
        } else if D::hard_bit(v) != b {
            acc = D::add_pm(acc, D::mag(v));
        }
    }
    Some(acc)
}

fn rep_costs_sentinel<D: SclDialect>(
    llrs: &[D::Elem],
    beta0: &[u8],
) -> (Option<D::Pm>, Option<D::Pm>) {
    let mut ok0 = true;
    let mut ok1 = true;
    let mut c0 = D::ZERO_PM;
    let mut c1 = D::ZERO_PM;
    for (&v, &b0) in llrs.iter().zip(beta0) {
        if D::is_pos_inf(v) {
            if b0 != 0 {
                ok0 = false;
            } else {
                ok1 = false;
            }
        } else if D::is_neg_inf(v) {
            if b0 == 0 {
                ok0 = false;
            } else {
                ok1 = false;
            }
        } else {
            let mag = D::mag(v);
            if D::hard_bit(v) != b0 {
                c0 = D::add_pm(c0, mag);
            } else {
                c1 = D::add_pm(c1, mag);
            }
        }
        if !ok0 && !ok1 {
            return (None, None);
        }
    }
    (ok0.then_some(c0), ok1.then_some(c1))
}

#[inline]
fn fill_static_u_scratch(tree: &PolarTree, offset: usize, count: usize, dst: &mut [u8]) {
    let leaves = &tree.leaves()[offset..offset + count];
    for (out, &leaf) in dst[..count].iter_mut().zip(leaves) {
        *out = match leaf {
            LeafKind::Static(v) => v,
            LeafKind::Free | LeafKind::Dynamic { .. } => {
                unreachable!("Rate0/Rep prefix leaves are static")
            }
        };
    }
}

/// Execute finite-only `Rate0` shortcut directly from precompiled node flags.
pub(crate) fn try_rate0_finite<D: SclDialect>(
    tree: &PolarTree,
    node: NodeSlice,
    compiled: CompiledNode,
    banks: &mut LazyBanks<'_, D::Elem>,
    state: &mut PathState<D::Pm>,
) {
    let const_beta = tree.const_beta(node.node_id, node.size);
    let update_u = compiled.needs_u_update() && banks.has_dynamic_pool;
    let zero_beta = compiled.is_all_zero_beta();
    if update_u {
        fill_static_u_scratch(tree, node.offset, node.size, &mut state.u_scratch);
    }
    for &slot in &state.active_slots {
        let s_idx = usize::from(slot);
        let llrs = banks.read_alpha(s_idx, node.stage);
        let delta = D::rate0_cost_finite(llrs, const_beta);
        state.path_pm[s_idx] = D::add_pm(state.path_pm[s_idx], delta);
        if zero_beta {
            banks.write_fast_node_beta_fill(s_idx, node.stage, node.side, 0);
        } else {
            banks.write_fast_node_beta(s_idx, node.stage, node.side, const_beta);
        }
        if update_u {
            banks.write_u_slice(s_idx, node.offset, &state.u_scratch[..node.size]);
        }
    }
}

#[inline]
fn write_rep_beta<E: Copy>(
    banks: &mut LazyBanks<'_, E>,
    slot: usize,
    node: NodeSlice,
    zero_beta0: bool,
    beta0: &[u8],
    bit: u8,
) {
    if zero_beta0 {
        banks.write_fast_node_beta_fill(slot, node.stage, node.side, bit);
    } else if bit == 0 {
        banks.write_fast_node_beta(slot, node.stage, node.side, beta0);
    } else {
        banks.write_fast_node_beta_xor1(slot, node.stage, node.side, beta0);
    }
}

/// Execute finite-only `Rep` shortcut using batched cost evaluation and compact survivor selection.
pub(crate) fn try_rep_finite<D: SclDialect>(
    tree: &PolarTree,
    node: NodeSlice,
    compiled: CompiledNode,
    banks: &mut LazyBanks<'_, D::Elem>,
    state: &mut PathState<D::Pm>,
) {
    let zero_beta0 = compiled.is_zero_rep_beta0();
    let beta0 = tree.const_beta(node.node_id, node.size);
    let beta0_opt = (!zero_beta0).then_some(beta0);
    let update_u = compiled.needs_u_update() && banks.has_dynamic_pool;
    let active = state.active_slots.len();
    let list_size = state.list_size;

    if update_u {
        fill_static_u_scratch(tree, node.offset, node.size - 1, &mut state.u_scratch);
    }

    if active <= 16 {
        let mut src_offs = [0usize; 16];
        let mut costs = [(D::ZERO_PM, D::ZERO_PM); 16];
        {
            let src_stage =
                banks.alpha_node_stage(node.stage, &state.active_slots, &mut src_offs[..active]);
            D::rep_costs_batch(
                src_stage,
                &src_offs[..active],
                beta0_opt,
                node.size,
                &mut costs[..active],
            );
        }

        if active * 2 <= list_size {
            let prefix_len = node.size - 1;
            for (i, &(c0, c1)) in costs[..active].iter().enumerate() {
                let slot = state.active_slots[i];
                let s_idx = usize::from(slot);
                let parent_pm = state.path_pm[s_idx];
                let parent_lex = state.path_lex_rank[s_idx];
                let new_slot = state.free_slots.pop().expect("active * 2 <= list_size");
                let new_idx = usize::from(new_slot);

                banks.clone_path(s_idx, new_idx);
                state.active_slots.push(new_slot);

                state.path_pm[s_idx] = D::add_pm(parent_pm, c0);
                state.path_pm[new_idx] = D::add_pm(parent_pm, c1);
                state.path_lex_rank[s_idx] = parent_lex * 2;
                state.path_lex_rank[new_idx] = parent_lex * 2 + 1;

                write_rep_beta(banks, s_idx, node, zero_beta0, beta0, 0);
                write_rep_beta(banks, new_idx, node, zero_beta0, beta0, 1);
                if update_u {
                    state.u_scratch[prefix_len] = 0;
                    banks.write_u_slice(s_idx, node.offset, &state.u_scratch[..node.size]);
                    state.u_scratch[prefix_len] = 1;
                    banks.write_u_slice(new_idx, node.offset, &state.u_scratch[..node.size]);
                }
            }
            return;
        }

        let zero_fork = CompactFork {
            pm: D::ZERO_PM,
            lex_key: 0,
            parent_slot: 0,
        };
        let mut cands = [zero_fork; 32];
        let mut max_lo = D::ZERO_PM;
        let mut min_hi = D::ZERO_PM;
        for (i, (&slot, &(c0, c1))) in state.active_slots.iter().zip(&costs[..active]).enumerate() {
            let s_idx = usize::from(slot);
            let parent_pm = state.path_pm[s_idx];
            let lex0 = u32::from(state.path_lex_rank[s_idx]) << 1;
            let pm0 = D::add_pm(parent_pm, c0);
            let pm1 = D::add_pm(parent_pm, c1);
            let (lo, hi) = if D::lt_pm(pm1, pm0) {
                (
                    CompactFork {
                        pm: pm1,
                        lex_key: lex0 | 1,
                        parent_slot: slot,
                    },
                    CompactFork {
                        pm: pm0,
                        lex_key: lex0,
                        parent_slot: slot,
                    },
                )
            } else {
                (
                    CompactFork {
                        pm: pm0,
                        lex_key: lex0,
                        parent_slot: slot,
                    },
                    CompactFork {
                        pm: pm1,
                        lex_key: lex0 | 1,
                        parent_slot: slot,
                    },
                )
            };
            if i == 0 || D::lt_pm(max_lo, lo.pm) {
                max_lo = lo.pm;
            }
            if i == 0 || D::lt_pm(hi.pm, min_hi) {
                min_hi = hi.pm;
            }
            cands[i] = lo;
            cands[active + i] = hi;
        }

        let kept = list_size;
        if active < kept || !D::lt_pm(max_lo, min_hi) {
            cands[..active * 2].select_nth_unstable_by(kept - 1, cmp_compact_fork::<D>);
        }

        let mut lex_mask = 0u32;
        for (i, &c) in cands[..kept].iter().enumerate() {
            lex_mask |= 1u32 << c.lex_key;
            state.m62.parents[i] = c.parent_slot;
            state.m62.pms[i] = c.pm;
            #[allow(clippy::cast_possible_truncation)]
            {
                state.m62.bits[i] = (c.lex_key & 1) as u8;
            }
        }
        for (i, &c) in cands[..kept].iter().enumerate() {
            let rank = (lex_mask & ((1u32 << c.lex_key) - 1)).count_ones();
            #[allow(clippy::cast_possible_truncation)]
            {
                state.m62.new_lex[i] = rank as u16;
            }
        }

        state.commit_m62(banks, kept);
        let prefix_len = node.size - 1;
        for i in 0..kept {
            let target = usize::from(state.m62.targets[i]);
            let bit = state.m62.bits[i];
            write_rep_beta(banks, target, node, zero_beta0, beta0, bit);
            if update_u {
                state.u_scratch[prefix_len] = bit;
                banks.write_u_slice(target, node.offset, &state.u_scratch[..node.size]);
            }
        }
        return;
    }

    if active * 2 <= list_size {
        let prefix_len = node.size - 1;
        let mut slot_buf = [0u16; 16];
        let mut src_offs = [0usize; 16];
        let mut costs = [(D::ZERO_PM, D::ZERO_PM); 16];
        let mut start = 0usize;
        while start < active {
            let cnt = (active - start).min(16);
            slot_buf[..cnt].copy_from_slice(&state.active_slots[start..start + cnt]);
            {
                let src_stage =
                    banks.alpha_node_stage(node.stage, &slot_buf[..cnt], &mut src_offs[..cnt]);
                D::rep_costs_batch(
                    src_stage,
                    &src_offs[..cnt],
                    beta0_opt,
                    node.size,
                    &mut costs[..cnt],
                );
            }
            for (&slot, &(c0, c1)) in slot_buf[..cnt].iter().zip(&costs[..cnt]) {
                let s_idx = usize::from(slot);
                let parent_pm = state.path_pm[s_idx];
                let parent_lex = state.path_lex_rank[s_idx];
                let new_slot = state.free_slots.pop().expect("active * 2 <= list_size");
                let new_idx = usize::from(new_slot);

                banks.clone_path(s_idx, new_idx);
                state.active_slots.push(new_slot);

                state.path_pm[s_idx] = D::add_pm(parent_pm, c0);
                state.path_pm[new_idx] = D::add_pm(parent_pm, c1);
                state.path_lex_rank[s_idx] = parent_lex * 2;
                state.path_lex_rank[new_idx] = parent_lex * 2 + 1;

                write_rep_beta(banks, s_idx, node, zero_beta0, beta0, 0);
                write_rep_beta(banks, new_idx, node, zero_beta0, beta0, 1);
                if update_u {
                    state.u_scratch[prefix_len] = 0;
                    banks.write_u_slice(s_idx, node.offset, &state.u_scratch[..node.size]);
                    state.u_scratch[prefix_len] = 1;
                    banks.write_u_slice(new_idx, node.offset, &state.u_scratch[..node.size]);
                }
            }
            start += cnt;
        }
        return;
    }

    state.fork.items.clear();
    let mut src_offs = [0usize; 16];
    let mut costs = [(D::ZERO_PM, D::ZERO_PM); 16];
    let mut start = 0usize;
    while start < active {
        let cnt = (active - start).min(16);
        let chunk = &state.active_slots[start..start + cnt];
        {
            let src_stage = banks.alpha_node_stage(node.stage, chunk, &mut src_offs[..cnt]);
            D::rep_costs_batch(
                src_stage,
                &src_offs[..cnt],
                beta0_opt,
                node.size,
                &mut costs[..cnt],
            );
        }
        for (&slot, &(c0, c1)) in chunk.iter().zip(&costs[..cnt]) {
            let s_idx = usize::from(slot);
            let parent_pm = state.path_pm[s_idx];
            let parent_lex = state.path_lex_rank[s_idx];
            state.fork.items.push(ForkItem {
                pm: D::add_pm(parent_pm, c0),
                parent_slot: slot,
                parent_lex,
                bit: 0,
            });
            state.fork.items.push(ForkItem {
                pm: D::add_pm(parent_pm, c1),
                parent_slot: slot,
                parent_lex,
                bit: 1,
            });
        }
        start += cnt;
    }

    let kept = commit_fork_survivors::<D>(banks, state);
    let prefix_len = node.size - 1;
    for i in 0..kept {
        let target = usize::from(state.m62.targets[i]);
        let bit = state.m62.bits[i];
        write_rep_beta(banks, target, node, zero_beta0, beta0, bit);
        if update_u {
            state.u_scratch[prefix_len] = bit;
            banks.write_u_slice(target, node.offset, &state.u_scratch[..node.size]);
        }
    }
}

fn try_rate0<D: SclDialect>(
    ctx: DecodeCtx<'_>,
    node: NodeSlice,
    banks: &mut LazyBanks<'_, D::Elem>,
    state: &mut PathState<D::Pm>,
) -> bool {
    debug_assert!(ctx.has_sentinels);
    let const_beta = ctx.tree.const_beta(node.node_id, node.size);
    let update_u = node.needs_u_update && banks.has_dynamic_pool;

    state.fork.items.clear();

    for &slot in &state.active_slots {
        let s_idx = usize::from(slot);
        let llrs = banks.read_alpha(s_idx, node.stage);
        if let Some(d) = rate0_cost_sentinel::<D>(llrs, const_beta) {
            state.fork.items.push(ForkItem {
                pm: D::add_pm(state.path_pm[s_idx], d),
                parent_slot: slot,
                parent_lex: state.path_lex_rank[s_idx],
                bit: 0,
            });
        }
    }

    if state.fork.items.is_empty() {
        return false;
    }

    let kept = commit_fork_survivors::<D>(banks, state);
    for &target_u16 in &state.m62.targets[..kept] {
        let target = usize::from(target_u16);
        banks.write_fast_node_beta(target, node.stage, node.side, const_beta);
    }

    if update_u {
        fill_static_u_scratch(ctx.tree, node.offset, node.size, &mut state.u_scratch);
        for i in 0..kept {
            let target = usize::from(state.m62.targets[i]);
            banks.write_u_slice(target, node.offset, &state.u_scratch[..node.size]);
        }
    }
    true
}

fn try_rep<D: SclDialect>(
    ctx: DecodeCtx<'_>,
    node: NodeSlice,
    banks: &mut LazyBanks<'_, D::Elem>,
    state: &mut PathState<D::Pm>,
) -> bool {
    debug_assert!(ctx.has_sentinels);
    let beta0 = ctx.tree.const_beta(node.node_id, node.size);
    let update_u = node.needs_u_update && banks.has_dynamic_pool;

    state.fork.items.clear();

    for &slot in &state.active_slots {
        let s_idx = usize::from(slot);
        let llrs = banks.read_alpha(s_idx, node.stage);
        let parent_pm = state.path_pm[s_idx];
        let parent_lex = state.path_lex_rank[s_idx];
        let (opt0, opt1) = rep_costs_sentinel::<D>(llrs, beta0);
        if let Some(d0) = opt0 {
            state.fork.items.push(ForkItem {
                pm: D::add_pm(parent_pm, d0),
                parent_slot: slot,
                parent_lex,
                bit: 0,
            });
        }
        if let Some(d1) = opt1 {
            state.fork.items.push(ForkItem {
                pm: D::add_pm(parent_pm, d1),
                parent_slot: slot,
                parent_lex,
                bit: 1,
            });
        }
    }

    if state.fork.items.is_empty() {
        return false;
    }

    let kept = commit_fork_survivors::<D>(banks, state);
    for i in 0..kept {
        let target = usize::from(state.m62.targets[i]);
        if state.m62.bits[i] == 0 {
            banks.write_fast_node_beta(target, node.stage, node.side, beta0);
        } else {
            banks.write_fast_node_beta_xor1(target, node.stage, node.side, beta0);
        }
    }

    if update_u {
        let prefix_len = node.size - 1;
        fill_static_u_scratch(ctx.tree, node.offset, prefix_len, &mut state.u_scratch);
        for i in 0..kept {
            let target = usize::from(state.m62.targets[i]);
            state.u_scratch[prefix_len] = state.m62.bits[i];
            banks.write_u_slice(target, node.offset, &state.u_scratch[..node.size]);
        }
    }
    true
}

#[inline(always)]
fn cas_u64(x: &mut u64, y: &mut u64) {
    let a = *x;
    let b = *y;
    *x = a.min(b);
    *y = a.max(b);
}

fn extract_top_r<D: SclDialect>(
    llrs: &[D::Elem],
    hard_dst: &mut [u8],
    r: usize,
    mag_scratch: &mut [(D::Pm, u32)],
    mags_dst: &mut [(D::Pm, u32)],
) -> u8 {
    let m = llrs.len();
    debug_assert!(r >= 1 && r <= m);
    if m == 2 {
        let v0 = llrs[0];
        let v1 = llrs[1];
        let b0 = D::hard_bit(v0);
        let b1 = D::hard_bit(v1);
        hard_dst[0] = b0;
        hard_dst[1] = b1;
        let k0 = D::mag_key_u32(v0);
        let k1 = D::mag_key_u32(v1);
        if k0 <= k1 {
            mags_dst[0] = (D::pm_from_mag_key(k0), 0);
            if r == 2 {
                mags_dst[1] = (D::pm_from_mag_key(k1), 1);
            }
        } else {
            mags_dst[0] = (D::pm_from_mag_key(k1), 1);
            if r == 2 {
                mags_dst[1] = (D::pm_from_mag_key(k0), 0);
            }
        }
        return b0 ^ b1;
    }
    if m == 4 {
        let v0 = llrs[0];
        let v1 = llrs[1];
        let v2 = llrs[2];
        let v3 = llrs[3];
        let b0 = D::hard_bit(v0);
        let b1 = D::hard_bit(v1);
        let b2 = D::hard_bit(v2);
        let b3 = D::hard_bit(v3);
        hard_dst[0] = b0;
        hard_dst[1] = b1;
        hard_dst[2] = b2;
        hard_dst[3] = b3;
        let mut x0 = u64::from(D::mag_key_u32(v0)) << 32;
        let mut x1 = (u64::from(D::mag_key_u32(v1)) << 32) | 1;
        let mut x2 = (u64::from(D::mag_key_u32(v2)) << 32) | 2;
        let mut x3 = (u64::from(D::mag_key_u32(v3)) << 32) | 3;
        cas_u64(&mut x0, &mut x2);
        cas_u64(&mut x1, &mut x3);
        cas_u64(&mut x0, &mut x1);
        cas_u64(&mut x2, &mut x3);
        cas_u64(&mut x1, &mut x2);
        let sorted = [x0, x1, x2, x3];
        for (dst, &packed) in mags_dst[..r].iter_mut().zip(&sorted[..r]) {
            #[allow(clippy::cast_possible_truncation)]
            {
                *dst = (D::pm_from_mag_key((packed >> 32) as u32), packed as u32);
            }
        }
        return b0 ^ b1 ^ b2 ^ b3;
    }
    if r <= 10 {
        let mut top = [(0u32, 0u32); 10];
        let mut hard_parity = 0u8;
        for (j, (&v, h)) in llrs[..r].iter().zip(&mut hard_dst[..r]).enumerate() {
            let bit = D::hard_bit(v);
            *h = bit;
            hard_parity ^= bit;
            let key = D::mag_key_u32(v);
            let mut pos = j;
            while pos > 0 && top[pos - 1].0 > key {
                top[pos] = top[pos - 1];
                pos -= 1;
            }
            #[allow(clippy::cast_possible_truncation)]
            {
                top[pos] = (key, j as u32);
            }
        }
        let mut max_key = top[r - 1].0;
        for (rel, (&v, h)) in llrs[r..].iter().zip(&mut hard_dst[r..]).enumerate() {
            let bit = D::hard_bit(v);
            *h = bit;
            hard_parity ^= bit;
            let key = D::mag_key_u32(v);
            if key < max_key {
                let j = r + rel;
                let mut pos = r - 1;
                while pos > 0 && top[pos - 1].0 > key {
                    top[pos] = top[pos - 1];
                    pos -= 1;
                }
                top[pos] = (key, u32::try_from(j).expect("node size <= u32::MAX"));
                max_key = top[r - 1].0;
            }
        }
        for (dst, &(key, idx)) in mags_dst.iter_mut().zip(&top[..r]) {
            *dst = (D::pm_from_mag_key(key), idx);
        }
        return hard_parity;
    }

    let mut hard_parity = 0u8;
    for (j, (&v, h)) in llrs.iter().zip(hard_dst.iter_mut()).enumerate() {
        let bit = D::hard_bit(v);
        *h = bit;
        hard_parity ^= bit;
        let idx = u32::try_from(j).expect("node size <= u32::MAX");
        mag_scratch[j] = (D::mag(v), idx);
    }
    if r < llrs.len() {
        mag_scratch.select_nth_unstable_by(r - 1, D::cmp_mag_idx);
    }
    mag_scratch[..r].sort_unstable_by(D::cmp_mag_idx);
    mags_dst.copy_from_slice(&mag_scratch[..r]);
    hard_parity
}

fn is_fast_certified<D: SclDialect>(
    state: &PathState<D::Pm>,
    c_pm: D::Pm,
    m: usize,
    k: usize,
    r: usize,
    is_spc: bool,
    discard_floor: Option<D::Pm>,
) -> bool {
    let has_omitted = if is_spc { k + 1 < m } else { k < m };
    if let Some(floor) = discard_floor
        && !D::lt_pm(c_pm, floor)
    {
        return false;
    }
    if !has_omitted {
        return true;
    }
    let mut b_bound = D::ZERO_PM;
    for (p_idx, &slot) in state.active_slots.iter().enumerate() {
        let base_pm = state.path_pm[usize::from(slot)];
        let bound_p = if is_spc {
            let w_next = state.fast.mags[p_idx * r + k + 1].0;
            if state.fast.req_parity[p_idx] == 1 {
                D::add_pm(base_pm, w_next)
            } else {
                D::add_pm(base_pm, D::add_pm(state.fast.mags[p_idx * r].0, w_next))
            }
        } else {
            D::add_pm(base_pm, state.fast.mags[p_idx * r + k].0)
        };
        if p_idx == 0 || D::lt_pm(bound_p, b_bound) {
            b_bound = bound_p;
        }
    }
    D::lt_pm(c_pm, b_bound)
}

fn search_fast_small<D: SclDialect>(
    state: &mut PathState<D::Pm>,
    m: usize,
    k: usize,
    r: usize,
    is_spc: bool,
) -> Option<usize> {
    let active = state.active_slots.len();
    let list_size = state.list_size;
    let zero_cand = FastCandMask {
        pm: D::ZERO_PM,
        p_idx: 0,
        slot: 0,
        mask: 0,
        pivot_flipped: false,
    };
    let mut curr = [zero_cand; 16];
    let mut flipped = [zero_cand; 16];
    let mut merged = [zero_cand; 16];

    for (p_idx, &slot) in state.active_slots.iter().enumerate() {
        let s_idx = usize::from(slot);
        let req_p = if is_spc {
            state.fast.req_parity[p_idx]
        } else {
            0
        };
        let init_pm = if req_p == 1 {
            D::add_pm(state.path_pm[s_idx], state.fast.mags[p_idx * r].0)
        } else {
            state.path_pm[s_idx]
        };
        curr[p_idx] = FastCandMask {
            pm: init_pm,
            p_idx: u16::try_from(p_idx).expect("active <= 16"),
            slot,
            mask: 0,
            pivot_flipped: req_p == 1,
        };
    }

    let mut curr_len = active;
    if curr_len > 1 {
        curr[..curr_len].sort_unstable_by(|a, b| D::cmp_pm(a.pm, b.pm));
    }

    let mut discard_floor: Option<D::Pm> = None;
    let mut early_certified = false;

    for step in 0..k {
        let mag_offset = usize::from(is_spc) + step;
        if curr_len == list_size {
            let threshold = curr[list_size - 1].pm;
            if discard_floor.is_none_or(|floor| D::lt_pm(threshold, floor)) {
                let mut all_beaten = true;
                for (p_idx, &slot) in state.active_slots.iter().enumerate() {
                    let base_pm = state.path_pm[usize::from(slot)];
                    let bound_p = if is_spc {
                        let w_next = state.fast.mags[p_idx * r + mag_offset].0;
                        if state.fast.req_parity[p_idx] == 1 {
                            D::add_pm(base_pm, w_next)
                        } else {
                            D::add_pm(base_pm, D::add_pm(state.fast.mags[p_idx * r].0, w_next))
                        }
                    } else {
                        D::add_pm(base_pm, state.fast.mags[p_idx * r + mag_offset].0)
                    };
                    if !D::lt_pm(threshold, bound_p) {
                        all_beaten = false;
                        break;
                    }
                }
                if all_beaten {
                    early_certified = true;
                    break;
                }
            }
        }

        let bit_mask = 1u16 << step;
        let full_list = curr_len == list_size;
        let threshold = curr[curr_len - 1].pm;
        let mut flen = 0usize;

        for &cand in &curr[..curr_len] {
            let p = usize::from(cand.p_idx);
            let wj = state.fast.mags[p * r + mag_offset].0;
            let delta = if is_spc {
                let w0 = state.fast.mags[p * r].0;
                if cand.pivot_flipped {
                    D::sub_pm(wj, w0)
                } else {
                    D::add_pm(wj, w0)
                }
            } else {
                wj
            };
            let child_pm = D::add_pm(cand.pm, delta);
            if full_list && !D::lt_pm(child_pm, threshold) {
                if discard_floor.is_none_or(|prev| D::lt_pm(child_pm, prev)) {
                    discard_floor = Some(child_pm);
                }
                continue;
            }
            flipped[flen] = FastCandMask {
                pm: child_pm,
                p_idx: cand.p_idx,
                slot: cand.slot,
                mask: cand.mask | bit_mask,
                pivot_flipped: if is_spc { !cand.pivot_flipped } else { false },
            };
            flen += 1;
        }

        if flen == 0 {
            continue;
        }

        if full_list && flen == 1 {
            let disc_pm = curr[list_size - 1].pm;
            if discard_floor.is_none_or(|prev| D::lt_pm(disc_pm, prev)) {
                discard_floor = Some(disc_pm);
            }
            let fc = flipped[0];
            let mut pos = list_size - 1;
            while pos > 0 && D::lt_pm(fc.pm, curr[pos - 1].pm) {
                curr[pos] = curr[pos - 1];
                pos -= 1;
            }
            curr[pos] = fc;
            continue;
        }

        if flen > 1 && (active > 1 || is_spc) {
            flipped[..flen].sort_unstable_by(|a, b| D::cmp_pm(a.pm, b.pm));
        }

        let next_len = (curr_len + flen).min(list_size);
        let mut i = 0usize;
        let mut j = 0usize;
        let mut out = 0usize;
        while out < next_len {
            if i < curr_len && (j >= flen || !D::lt_pm(flipped[j].pm, curr[i].pm)) {
                merged[out] = curr[i];
                i += 1;
            } else {
                merged[out] = flipped[j];
                j += 1;
            }
            out += 1;
        }
        if curr_len + flen > list_size {
            let disc_pm = if i < curr_len && (j >= flen || !D::lt_pm(flipped[j].pm, curr[i].pm)) {
                curr[i].pm
            } else {
                flipped[j].pm
            };
            if discard_floor.is_none_or(|prev| D::lt_pm(disc_pm, prev)) {
                discard_floor = Some(disc_pm);
            }
        }
        curr[..next_len].copy_from_slice(&merged[..next_len]);
        curr_len = next_len;
    }

    let kept = curr_len;
    let c_pm = curr[kept - 1].pm;
    if !early_certified && !is_fast_certified::<D>(state, c_pm, m, k, r, is_spc, discard_floor) {
        return None;
    }

    for (i, &cand) in curr[..kept].iter().enumerate() {
        let p = usize::from(cand.p_idx);
        let dst = &mut state.fast.beta_buf[i * m..(i + 1) * m];
        dst.copy_from_slice(&state.fast.hard_u_buf[p * m..(p + 1) * m]);
        let mut mask = cand.mask;
        while mask != 0 {
            let bit_pos = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let mag_offset = usize::from(is_spc) + bit_pos;
            let coord = state.fast.mags[p * r + mag_offset].1 as usize;
            dst[coord] ^= 1;
        }
        if cand.pivot_flipped {
            let pivot_coord = state.fast.mags[p * r].1 as usize;
            dst[pivot_coord] ^= 1;
        }
        state.m62.parents[i] = cand.slot;
        state.m62.pms[i] = cand.pm;
    }
    Some(kept)
}

fn search_fast_large<D: SclDialect>(
    state: &mut PathState<D::Pm>,
    m: usize,
    k: usize,
    r: usize,
    is_spc: bool,
) -> Option<usize> {
    let list_size = state.list_size;
    state.fast.curr.clear();
    for (p_idx, &slot) in state.active_slots.iter().enumerate() {
        let s_idx = usize::from(slot);
        let req_p = if is_spc {
            state.fast.req_parity[p_idx]
        } else {
            0
        };
        let init_pm = if req_p == 1 {
            D::add_pm(state.path_pm[s_idx], state.fast.mags[p_idx * r].0)
        } else {
            state.path_pm[s_idx]
        };
        state.fast.curr.push(FastCand {
            pm: init_pm,
            p_idx,
            slot,
            trace: u32::MAX,
            pivot_flipped: req_p == 1,
        });
    }

    state.fast.trace.clear();
    let mut discard_floor: Option<D::Pm> = None;

    for step in 0..k {
        state.fast.next_gen.clear();
        let mag_offset = usize::from(is_spc) + step;
        for &cand in &state.fast.curr {
            let p = cand.p_idx;
            let (wj, coord) = state.fast.mags[p * r + mag_offset];
            let delta = if is_spc {
                let w0 = state.fast.mags[p * r].0;
                if cand.pivot_flipped {
                    D::sub_pm(wj, w0)
                } else {
                    D::add_pm(wj, w0)
                }
            } else {
                wj
            };
            state.fast.next_gen.push(GenCand {
                pm: cand.pm,
                p_idx: p,
                slot: cand.slot,
                prev_trace: cand.trace,
                flip_coord: u32::MAX,
                pivot_flipped: cand.pivot_flipped,
            });
            state.fast.next_gen.push(GenCand {
                pm: D::add_pm(cand.pm, delta),
                p_idx: p,
                slot: cand.slot,
                prev_trace: cand.trace,
                flip_coord: coord,
                pivot_flipped: if is_spc { !cand.pivot_flipped } else { false },
            });
        }

        state
            .fast
            .next_gen
            .sort_unstable_by(|a, b| D::cmp_pm(a.pm, b.pm));
        if state.fast.next_gen.len() > list_size {
            let disc_pm = state.fast.next_gen[list_size].pm;
            if discard_floor.is_none_or(|prev| D::cmp_pm(disc_pm, prev).is_lt()) {
                discard_floor = Some(disc_pm);
            }
            state.fast.next_gen.truncate(list_size);
        }

        state.fast.curr.clear();
        for &cand in &state.fast.next_gen {
            let trace = if cand.flip_coord == u32::MAX {
                cand.prev_trace
            } else {
                let idx = u32::try_from(state.fast.trace.len()).expect("trace len <= u32::MAX");
                state.fast.trace.push(TraceNode {
                    prev: cand.prev_trace,
                    coord: cand.flip_coord,
                });
                idx
            };
            state.fast.curr.push(FastCand {
                pm: cand.pm,
                p_idx: cand.p_idx,
                slot: cand.slot,
                trace,
                pivot_flipped: cand.pivot_flipped,
            });
        }
    }

    let kept = state.fast.curr.len();
    let c_pm = state.fast.curr[kept - 1].pm;
    if !is_fast_certified::<D>(state, c_pm, m, k, r, is_spc, discard_floor) {
        return None;
    }

    for (i, &cand) in state.fast.curr.iter().enumerate() {
        let p = cand.p_idx;
        let dst = &mut state.fast.beta_buf[i * m..(i + 1) * m];
        dst.copy_from_slice(&state.fast.hard_u_buf[p * m..(p + 1) * m]);
        let mut cur = cand.trace;
        while cur != u32::MAX {
            let trace_node = state.fast.trace[cur as usize];
            dst[trace_node.coord as usize] ^= 1;
            cur = trace_node.prev;
        }
        if cand.pivot_flipped {
            let pivot_coord = state.fast.mags[p * r].1 as usize;
            dst[pivot_coord] ^= 1;
        }
        state.m62.parents[i] = cand.slot;
        state.m62.pms[i] = cand.pm;
    }
    Some(kept)
}

fn extract_all_top<D: SclDialect>(
    node_stage: usize,
    m: usize,
    r: usize,
    spc_parity: Option<u8>,
    banks: &LazyBanks<'_, D::Elem>,
    state: &mut PathState<D::Pm>,
) {
    if m >= 8 && r <= 5 {
        let mut src_offs = [0usize; 16];
        let mut p_start = 0usize;
        for chunk in state.active_slots.chunks(16) {
            let cnt = chunk.len();
            let src_stage = banks.alpha_node_stage(node_stage, chunk, &mut src_offs[..cnt]);
            D::extract_top_batch(
                src_stage,
                &src_offs[..cnt],
                m,
                r,
                &mut state.fast.hard_u_buf[p_start * m..(p_start + cnt) * m],
                &mut state.fast.req_parity[p_start..p_start + cnt],
                &mut state.fast.mags[p_start * r..(p_start + cnt) * r],
            );
            if let Some(p) = spc_parity {
                for hp in &mut state.fast.req_parity[p_start..p_start + cnt] {
                    *hp ^= p;
                }
            }
            p_start += cnt;
        }
        return;
    }

    for (p_idx, &slot) in state.active_slots.iter().enumerate() {
        let s_idx = usize::from(slot);
        let llrs = banks.read_alpha(s_idx, node_stage);
        let hard_dst = &mut state.fast.hard_u_buf[p_idx * m..(p_idx + 1) * m];
        let mags_dst = &mut state.fast.mags[p_idx * r..(p_idx + 1) * r];
        let hard_parity = extract_top_r::<D>(
            llrs,
            hard_dst,
            r,
            &mut state.fast.mag_scratch[..m],
            mags_dst,
        );
        state.fast.req_parity[p_idx] = spc_parity.map_or(0, |p| hard_parity ^ p);
    }
}

#[inline]
fn u_sort_key_le8(u: &[u8]) -> u64 {
    match u.len() {
        2 => u64::from(u16::from_be_bytes([u[0], u[1]])),
        4 => u64::from(u32::from_be_bytes([u[0], u[1], u[2], u[3]])),
        8 => u64::from_be_bytes([u[0], u[1], u[2], u[3], u[4], u[5], u[6], u[7]]),
        _ => unreachable!("u_sort_key_le8 requires m in {{2, 4, 8}}"),
    }
}

/// Attempt speculative Fast-SSCL decoding for `Rate1` (`spc_parity == None`) or `SPC` (`Some`).
pub(crate) fn run_fast_list<D: SclDialect>(
    node: NodeSlice,
    spc_parity: Option<u8>,
    banks: &mut LazyBanks<'_, D::Elem>,
    state: &mut PathState<D::Pm>,
) -> bool {
    let list_size = state.list_size;
    let active = state.active_slots.len();
    let m = node.size;
    let is_spc = spc_parity.is_some();
    let k_full = if is_spc {
        (list_size - 1).min(m - 1)
    } else {
        (list_size - 1).min(m)
    };
    let r_full = if is_spc {
        (list_size + 1).min(m)
    } else {
        list_size.min(m)
    };

    let try_k0 = list_size <= 16 && m >= 8;
    let k0 = if try_k0 {
        let min_k = list_size
            .div_ceil(active)
            .next_power_of_two()
            .trailing_zeros() as usize;
        min_k.max(3).min(k_full)
    } else {
        k_full
    };
    let r0 = if is_spc {
        (k0 + 2).min(m)
    } else {
        (k0 + 1).min(m)
    };
    let use_k0 = try_k0 && k0 < k_full && r0 <= 5;

    let kept = if use_k0 {
        extract_all_top::<D>(node.stage, m, r0, spc_parity, banks, state);
        if let Some(k_early) = search_fast_small::<D>(state, m, k0, r0, is_spc) {
            k_early
        } else {
            extract_all_top::<D>(node.stage, m, r_full, spc_parity, banks, state);
            let Some(k_late) = search_fast_small::<D>(state, m, k_full, r_full, is_spc) else {
                return false;
            };
            k_late
        }
    } else {
        extract_all_top::<D>(node.stage, m, r_full, spc_parity, banks, state);
        let kept_opt = if list_size <= 16 {
            search_fast_small::<D>(state, m, k_full, r_full, is_spc)
        } else {
            search_fast_large::<D>(state, m, k_full, r_full, is_spc)
        };
        let Some(k_res) = kept_opt else {
            return false;
        };
        k_res
    };

    let mut any_multi_child = false;
    for &slot in &state.active_slots {
        state.slot_child_count[usize::from(slot)] = 0;
    }
    for &parent in &state.m62.parents[..kept] {
        let cnt = &mut state.slot_child_count[usize::from(parent)];
        *cnt += 1;
        if *cnt > 1 {
            any_multi_child = true;
        }
    }

    let need_u = node.needs_u_update && banks.has_dynamic_pool;
    if need_u || any_multi_child {
        for i in 0..kept {
            let parent = usize::from(state.m62.parents[i]);
            if need_u || state.slot_child_count[parent] > 1 {
                let start = i * m;
                let end = start + m;
                state.fast.hard_u_buf[start..end].copy_from_slice(&state.fast.beta_buf[start..end]);
                polar_transform_validated(&mut state.fast.hard_u_buf[start..end]);
            }
        }
    }

    if !any_multi_child && active <= 64 {
        let mut lex_mask = 0u64;
        for &parent in &state.m62.parents[..kept] {
            lex_mask |= 1u64 << state.path_lex_rank[usize::from(parent)];
        }
        for i in 0..kept {
            let pl = state.path_lex_rank[usize::from(state.m62.parents[i])];
            let rank = (lex_mask & ((1u64 << pl) - 1)).count_ones();
            #[allow(clippy::cast_possible_truncation)]
            {
                state.m62.new_lex[i] = rank as u16;
            }
        }
    } else if kept <= 16 {
        let mut order = [0usize; 16];
        for (i, slot) in order[..kept].iter_mut().enumerate() {
            *slot = i;
        }
        if kept > 1 {
            if m <= 8 {
                let mut keys = [(0u16, 0u64); 16];
                for i in 0..kept {
                    let parent = usize::from(state.m62.parents[i]);
                    let u_key = if need_u || state.slot_child_count[parent] > 1 {
                        u_sort_key_le8(&state.fast.hard_u_buf[i * m..(i + 1) * m])
                    } else {
                        0
                    };
                    keys[i] = (state.path_lex_rank[parent], u_key);
                }
                order[..kept].sort_unstable_by(|&a, &b| keys[a].cmp(&keys[b]));
            } else {
                order[..kept].sort_unstable_by(|&a, &b| {
                    let la = state.path_lex_rank[usize::from(state.m62.parents[a])];
                    let lb = state.path_lex_rank[usize::from(state.m62.parents[b])];
                    la.cmp(&lb).then_with(|| {
                        state.fast.hard_u_buf[a * m..(a + 1) * m]
                            .cmp(&state.fast.hard_u_buf[b * m..(b + 1) * m])
                    })
                });
            }
        }
        for (dense_rank, &winner_idx) in order[..kept].iter().enumerate() {
            #[allow(clippy::cast_possible_truncation)]
            {
                state.m62.new_lex[winner_idx] = dense_rank as u16;
            }
        }
    } else {
        state.fast.order.clear();
        state.fast.order.extend(0..kept);
        state.fast.order.sort_unstable_by(|&a, &b| {
            let la = state.path_lex_rank[usize::from(state.m62.parents[a])];
            let lb = state.path_lex_rank[usize::from(state.m62.parents[b])];
            la.cmp(&lb).then_with(|| {
                state.fast.hard_u_buf[a * m..(a + 1) * m]
                    .cmp(&state.fast.hard_u_buf[b * m..(b + 1) * m])
            })
        });
        for (dense_rank, &winner_idx) in state.fast.order[..kept].iter().enumerate() {
            state.m62.new_lex[winner_idx] = u16::try_from(dense_rank).expect("list_size <= 65535");
        }
    }

    state.commit_m62(banks, kept);
    for i in 0..kept {
        let target = usize::from(state.m62.targets[i]);
        banks.write_fast_node_beta(
            target,
            node.stage,
            node.side,
            &state.fast.beta_buf[i * m..(i + 1) * m],
        );
        if need_u {
            banks.write_u_slice(
                target,
                node.offset,
                &state.fast.hard_u_buf[i * m..(i + 1) * m],
            );
        }
    }
    true
}
