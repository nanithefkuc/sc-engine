//! Fast-SSCL constituent shortcuts (`Rate0`, `Rep`, `Rate1`, `SPC`, `Type1`, `Type2`, `Type5`)
//! with exact canonical sufficiency certificates, in-node tie resolution (`#5`), and canonical
//! `u`-rank restoration.

use crate::scl::exec::{
    CompactFork, DecodeCtx, NodeSlice, SclDialect, cmp_compact_fork, commit_fork_survivors,
};
use crate::scl::lazy::LazyBanks;
use crate::scl::workspace::{FastCand, ForkItem, GenCand, PathState, TraceNode};
use crate::tree::{CompiledNode, LeafKind, NodeKind, PolarTree, polar_transform_validated};
use core::cmp::Ordering;

#[derive(Clone, Copy)]
struct FastCandMask<P> {
    pm: P,
    p_idx: u16,
    slot: u16,
    mask: u16,
    pivot_flipped: bool,
}

#[derive(Clone, Copy)]
struct TieWinner {
    parent_lex: u16,
    slot: u16,
    p_idx: u16,
    mask: u16,
    omit_coord: u16,
    pivot_flipped: bool,
    u: [u8; 64],
}

#[derive(Clone, Copy)]
struct GroupStageItem<P> {
    pm: P,
    parent_lex: u16,
    parent_slot: u16,
    p_idx: u16,
    bits: u8,
}

const FLIPS_TYPE1: [[u8; 2]; 4] = [[0, 0], [1, 1], [1, 0], [0, 1]];

const FLIPS_TYPE2: [[u8; 4]; 8] = [
    [0, 0, 0, 0],
    [1, 1, 1, 1],
    [1, 0, 1, 0],
    [0, 1, 0, 1],
    [1, 1, 0, 0],
    [0, 0, 1, 1],
    [0, 1, 1, 0],
    [1, 0, 0, 1],
];

const FLIPS_TYPE5: [[u8; 4]; 16] = [
    [0, 0, 0, 0],
    [1, 1, 1, 1],
    [1, 0, 1, 0],
    [0, 1, 0, 1],
    [1, 1, 0, 0],
    [0, 0, 1, 1],
    [0, 1, 1, 0],
    [1, 0, 0, 1],
    [1, 0, 0, 0],
    [0, 1, 1, 1],
    [0, 0, 1, 0],
    [1, 1, 0, 1],
    [0, 1, 0, 0],
    [1, 0, 1, 1],
    [1, 1, 1, 0],
    [0, 0, 0, 1],
];

const MAX_TIE_DFS_VISITS: usize = 256;

/// Attempt to decode a constituent node via Fast-SSCL shortcuts when sentinels are present.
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
        NodeKind::Rate1
        | NodeKind::Spc { .. }
        | NodeKind::Type1
        | NodeKind::Type2
        | NodeKind::Type3 { .. }
        | NodeKind::Type4 { .. }
        | NodeKind::Type5
        | NodeKind::Internal => false,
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
                unreachable!("const-prefix constituent leaves are static")
            }
        };
    }
}

#[inline]
fn group_costs_finite<D: SclDialect, const G: usize>(
    llrs: &[D::Elem],
    beta0: &[u8],
) -> [[D::Pm; 2]; G] {
    let mut costs = [[D::ZERO_PM; 2]; G];
    for (j, (&v, &b0)) in llrs.iter().zip(beta0).enumerate() {
        let g = j & (G - 1);
        let mag = D::mag(v);
        if D::hard_bit(v) != b0 {
            costs[g][0] = D::add_pm(costs[g][0], mag);
        } else {
            costs[g][1] = D::add_pm(costs[g][1], mag);
        }
    }
    costs
}

#[inline]
fn write_group_beta<E: Copy, const G: usize>(
    banks: &mut LazyBanks<'_, E>,
    slot: usize,
    node: NodeSlice,
    beta0: &[u8],
    flips: [u8; G],
) {
    let mut buf = [0u8; 64];
    if node.size <= 64 {
        for (j, (dst, &b0)) in buf[..node.size].iter_mut().zip(beta0).enumerate() {
            *dst = b0 ^ flips[j & (G - 1)];
        }
        banks.write_fast_node_beta(slot, node.stage, node.side, &buf[..node.size]);
    } else {
        banks.write_fast_node_beta_group(slot, node.stage, node.side, beta0, flips);
    }
}

/// Execute finite-only `Rate0` shortcut directly from precompiled node flags.
#[inline]
pub(crate) fn commit_rate0_finite<D: SclDialect>(
    tree: &PolarTree,
    node: NodeSlice,
    compiled: CompiledNode,
    banks: &mut LazyBanks<'_, D::Elem>,
    state: &mut PathState<D::Pm>,
    cost_fn: impl Fn(&[D::Elem], &[u8]) -> D::Pm,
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
        let delta = cost_fn(llrs, const_beta);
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
pub(crate) fn write_rep_beta<E: Copy>(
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

/// Commit finite-only `Rep` survivor selection given precomputed `(c0, c1)` costs for `active <= 16`.
#[inline]
pub(crate) fn commit_rep_small<D: SclDialect>(
    tree: &PolarTree,
    node: NodeSlice,
    compiled: CompiledNode,
    banks: &mut LazyBanks<'_, D::Elem>,
    state: &mut PathState<D::Pm>,
    costs: &[(D::Pm, D::Pm)],
) {
    let zero_beta0 = compiled.is_zero_rep_beta0();
    let beta0 = tree.const_beta(node.node_id, node.size);
    let update_u = compiled.needs_u_update() && banks.has_dynamic_pool;
    let active = state.active_slots.len();
    let list_size = state.list_size;

    if update_u {
        fill_static_u_scratch(tree, node.offset, node.size - 1, &mut state.u_scratch);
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
}

/// Fill static prefix of `state.u_scratch` for `Rep` nodes with dynamic dependents.
#[inline]
pub(crate) fn prep_rep_u_scratch(
    tree: &PolarTree,
    node: NodeSlice,
    compiled: CompiledNode,
    banks: &LazyBanks<'_, impl Copy>,
    state: &mut PathState<impl Copy>,
) -> bool {
    let update_u = compiled.needs_u_update() && banks.has_dynamic_pool;
    if update_u {
        fill_static_u_scratch(tree, node.offset, node.size - 1, &mut state.u_scratch);
    }
    update_u
}

/// Shared exact multi-stage canonical pruning for reduced 2/3/4-bit group nodes (`Type1`/`Type2`/`Type5`).
#[allow(clippy::too_many_arguments)]
fn run_group_stages<D: SclDialect, const G: usize, const KBITS: usize, const CWS: usize>(
    tree: &PolarTree,
    node: NodeSlice,
    compiled: CompiledNode,
    flips_tbl: &[[u8; G]; CWS],
    banks: &mut LazyBanks<'_, D::Elem>,
    state: &mut PathState<D::Pm>,
) -> bool {
    let active = state.active_slots.len();
    let list_size = state.list_size;
    if list_size > 16 || active > 16 {
        return false;
    }

    let beta0 = tree.const_beta(node.node_id, node.size);
    let mut cw_costs = [[D::ZERO_PM; CWS]; 16];
    for (p_idx, &slot) in state.active_slots.iter().enumerate() {
        let s_idx = usize::from(slot);
        let llrs = banks.read_alpha(s_idx, node.stage);
        let gc = group_costs_finite::<D, G>(llrs, beta0);
        let base_pm = state.path_pm[s_idx];
        for (cw, &flips) in flips_tbl.iter().enumerate() {
            let mut acc = base_pm;
            for r in 0..G {
                acc = D::add_pm(acc, gc[r][usize::from(flips[r])]);
            }
            cw_costs[p_idx][cw] = acc;
        }
    }

    let zero_item = GroupStageItem {
        pm: D::ZERO_PM,
        parent_lex: 0,
        parent_slot: 0,
        p_idx: 0,
        bits: 0,
    };
    let mut curr = [zero_item; 16];
    let mut next = [zero_item; 32];
    let mut curr_len = active;
    for (p_idx, &slot) in state.active_slots.iter().enumerate() {
        let s_idx = usize::from(slot);
        #[allow(clippy::cast_possible_truncation)]
        {
            curr[p_idx] = GroupStageItem {
                pm: state.path_pm[s_idx],
                parent_lex: state.path_lex_rank[s_idx],
                parent_slot: slot,
                p_idx: p_idx as u16,
                bits: 0,
            };
        }
    }

    for step in 0..KBITS {
        let rem_bits = KBITS - 1 - step;
        let span = 1usize << rem_bits;
        let mut next_len = 0usize;
        for &item in &curr[..curr_len] {
            let p = usize::from(item.p_idx);
            for b in 0..=1u8 {
                let prefix = (item.bits << 1) | b;
                let cw_start = usize::from(prefix) << rem_bits;
                let mut min_pm = cw_costs[p][cw_start];
                for &c_pm in &cw_costs[p][cw_start + 1..cw_start + span] {
                    if D::lt_pm(c_pm, min_pm) {
                        min_pm = c_pm;
                    }
                }
                next[next_len] = GroupStageItem {
                    pm: min_pm,
                    parent_lex: item.parent_lex,
                    parent_slot: item.parent_slot,
                    p_idx: item.p_idx,
                    bits: prefix,
                };
                next_len += 1;
            }
        }
        if next_len > list_size {
            next[..next_len].sort_unstable_by(|a, b| {
                D::cmp_pm(a.pm, b.pm)
                    .then_with(|| a.parent_lex.cmp(&b.parent_lex))
                    .then_with(|| a.bits.cmp(&b.bits))
            });
            next_len = list_size;
        }
        curr[..next_len].copy_from_slice(&next[..next_len]);
        curr_len = next_len;
    }

    // Restore dense canonical lexicographic rank `(parent_lex, bits)`.
    curr[..curr_len].sort_unstable_by(|a, b| {
        a.parent_lex
            .cmp(&b.parent_lex)
            .then_with(|| a.bits.cmp(&b.bits))
    });
    for (rank, item) in curr[..curr_len].iter().enumerate() {
        state.m62.parents[rank] = item.parent_slot;
        state.m62.pms[rank] = item.pm;
        state.m62.bits[rank] = item.bits;
        #[allow(clippy::cast_possible_truncation)]
        {
            state.m62.new_lex[rank] = rank as u16;
        }
    }

    let update_u = compiled.needs_u_update() && banks.has_dynamic_pool;
    let prefix_len = node.size - KBITS;
    if update_u {
        fill_static_u_scratch(tree, node.offset, prefix_len, &mut state.u_scratch);
    }

    state.commit_m62(banks, curr_len);
    for i in 0..curr_len {
        let target = usize::from(state.m62.targets[i]);
        let sub = state.m62.bits[i];
        write_group_beta::<D::Elem, G>(banks, target, node, beta0, flips_tbl[usize::from(sub)]);
        if update_u {
            for b_idx in 0..KBITS {
                state.u_scratch[prefix_len + b_idx] = (sub >> (KBITS - 1 - b_idx)) & 1;
            }
            banks.write_u_slice(target, node.offset, &state.u_scratch[..node.size]);
        }
    }
    true
}

/// Execute finite-only `Type1` (`(Static^{M-2}, Free^2)`) shortcut identically to canonical SCL.
pub(crate) fn try_type1_finite<D: SclDialect>(
    tree: &PolarTree,
    node: NodeSlice,
    compiled: CompiledNode,
    banks: &mut LazyBanks<'_, D::Elem>,
    state: &mut PathState<D::Pm>,
) -> bool {
    run_group_stages::<D, 2, 2, 4>(tree, node, compiled, &FLIPS_TYPE1, banks, state)
}

/// Execute finite-only `Type2` (`(Static^{M-3}, Free^3)`) shortcut identically to canonical SCL.
pub(crate) fn try_type2_finite<D: SclDialect>(
    tree: &PolarTree,
    node: NodeSlice,
    compiled: CompiledNode,
    banks: &mut LazyBanks<'_, D::Elem>,
    state: &mut PathState<D::Pm>,
) -> bool {
    run_group_stages::<D, 4, 3, 8>(tree, node, compiled, &FLIPS_TYPE2, banks, state)
}

/// Execute finite-only `Type5` (`(Static^{M-4}, Free^4)`) shortcut identically to canonical SCL.
pub(crate) fn try_type5_finite<D: SclDialect>(
    tree: &PolarTree,
    node: NodeSlice,
    compiled: CompiledNode,
    banks: &mut LazyBanks<'_, D::Elem>,
    state: &mut PathState<D::Pm>,
) -> bool {
    run_group_stages::<D, 4, 4, 16>(tree, node, compiled, &FLIPS_TYPE5, banks, state)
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

pub(crate) fn extract_top_r<D: SclDialect>(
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

fn omitted_bound<D: SclDialect>(
    state: &PathState<D::Pm>,
    k: usize,
    r: usize,
    is_spc: bool,
) -> D::Pm {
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
    b_bound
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
    D::lt_pm(c_pm, omitted_bound::<D>(state, k, r, is_spc))
}

#[inline]
fn cmp_tie_winner(a: &TieWinner, b: &TieWinner, m: usize) -> Ordering {
    a.parent_lex
        .cmp(&b.parent_lex)
        .then_with(|| a.u[..m].cmp(&b.u[..m]))
}

#[allow(clippy::too_many_arguments)]
fn consider_tie_candidate(
    hard_u: &[u8],
    mags: &[(u32, u32)],
    is_spc: bool,
    parent_lex: u16,
    slot: u16,
    p_idx: u16,
    mask: u16,
    omit_coord: u16,
    pivot_flipped: bool,
    rem: usize,
    winners: &mut [TieWinner; 16],
    win_len: &mut usize,
) {
    let m = hard_u.len();
    let mut u = [0u8; 64];
    u[..m].copy_from_slice(hard_u);
    let mut bits = mask;
    while bits != 0 {
        let bit_pos = bits.trailing_zeros() as usize;
        bits &= bits - 1;
        let mag_offset = usize::from(is_spc) + bit_pos;
        let coord = mags[mag_offset].1 as usize;
        u[coord] ^= 1;
    }
    if pivot_flipped {
        let pivot_coord = mags[0].1 as usize;
        u[pivot_coord] ^= 1;
    }
    if omit_coord != u16::MAX {
        u[usize::from(omit_coord)] ^= 1;
    }
    polar_transform_validated(&mut u[..m]);

    let cand = TieWinner {
        parent_lex,
        slot,
        p_idx,
        mask,
        omit_coord,
        pivot_flipped,
        u,
    };
    if *win_len < rem {
        let mut pos = *win_len;
        while pos > 0 && cmp_tie_winner(&cand, &winners[pos - 1], m).is_lt() {
            winners[pos] = winners[pos - 1];
            pos -= 1;
        }
        winners[pos] = cand;
        *win_len += 1;
    } else if cmp_tie_winner(&cand, &winners[rem - 1], m).is_lt() {
        let mut pos = rem - 1;
        while pos > 0 && cmp_tie_winner(&cand, &winners[pos - 1], m).is_lt() {
            winners[pos] = winners[pos - 1];
            pos -= 1;
        }
        winners[pos] = cand;
    }
}

/// Bounded exact in-node resolution of boundary ties (`pm == t_pm`) for `Rate1`/`SPC` (`#5`).
///
/// Precondition: `t_pm <= b_bound` (no omitted coordinate strictly beats `t_pm`), `m <= 64`,
/// and `list_size <= 16`. Returns `false` if degeneracy or visit budget exceeds caps so the
/// caller falls back cleanly to canonical recursion.
#[allow(clippy::too_many_arguments)]
fn resolve_ties_small<D: SclDialect>(
    node_stage: usize,
    m: usize,
    k: usize,
    r: usize,
    is_spc: bool,
    t_pm: D::Pm,
    has_omitted: bool,
    curr: &[FastCandMask<D::Pm>],
    banks: &LazyBanks<'_, D::Elem>,
    state: &mut PathState<D::Pm>,
) -> Option<usize> {
    if m > 64 {
        return None;
    }
    let list_size = state.list_size;
    let active = state.active_slots.len();

    let mut strict_len = 0usize;
    for &c in curr {
        if D::lt_pm(c.pm, t_pm) {
            strict_len += 1;
        } else {
            break;
        }
    }
    let rem = list_size - strict_len;
    debug_assert!(rem >= 1);

    let zero_u = [0u8; 64];
    let mut winners = [TieWinner {
        parent_lex: 0,
        slot: 0,
        p_idx: 0,
        mask: 0,
        omit_coord: u16::MAX,
        pivot_flipped: false,
        u: zero_u,
    }; 16];
    let mut win_len = 0usize;
    let mut visits = 0usize;

    // Small stack frame for iterative DFS over `step in 0..k` (zero recursion overhead).
    #[derive(Clone, Copy)]
    struct Frame<P> {
        step: u8,
        pm: P,
        mask: u16,
        pivot_flipped: bool,
    }
    let mut stack = [Frame {
        step: 0,
        pm: D::ZERO_PM,
        mask: 0,
        pivot_flipped: false,
    }; 32];
    let mut coords_buf = [(0u32, 0u32); 16];
    let inc_len = k + usize::from(is_spc);

    for p_idx in 0..active {
        let slot = state.active_slots[p_idx];
        let s_idx = usize::from(slot);
        let parent_lex = state.path_lex_rank[s_idx];
        let base_pm = state.path_pm[s_idx];
        if D::lt_pm(t_pm, base_pm) {
            continue;
        }

        let req_p = if is_spc {
            state.fast.req_parity[p_idx]
        } else {
            0
        };
        let mags_p = &state.fast.mags[p_idx * r..p_idx * r + r];
        for (dst, &(_, idx)) in coords_buf[..inc_len].iter_mut().zip(&mags_p[..inc_len]) {
            *dst = (0, idx);
        }
        let hard_u = &state.fast.hard_u_buf[p_idx * m..(p_idx + 1) * m];
        let init_pm = if req_p == 1 {
            D::add_pm(base_pm, mags_p[0].0)
        } else {
            base_pm
        };

        // 1. Exact enumeration of all candidates inside `0..k` with `pm == t_pm`.
        if !D::lt_pm(t_pm, init_pm) {
            let mut sp = 1usize;
            stack[0] = Frame {
                step: 0,
                pm: init_pm,
                mask: 0,
                pivot_flipped: req_p == 1,
            };
            while sp > 0 {
                visits += 1;
                if visits > MAX_TIE_DFS_VISITS {
                    return None;
                }
                sp -= 1;
                let fr = stack[sp];
                let step = usize::from(fr.step);
                if step == k {
                    if !D::lt_pm(fr.pm, t_pm) && !D::lt_pm(t_pm, fr.pm) {
                        #[allow(clippy::cast_possible_truncation)]
                        consider_tie_candidate(
                            hard_u,
                            &coords_buf[..inc_len],
                            is_spc,
                            parent_lex,
                            slot,
                            p_idx as u16,
                            fr.mask,
                            u16::MAX,
                            fr.pivot_flipped,
                            rem,
                            &mut winners,
                            &mut win_len,
                        );
                    }
                    continue;
                }

                let mag_offset = usize::from(is_spc) + step;
                let wj = mags_p[mag_offset].0;
                let delta = if is_spc {
                    let w0 = mags_p[0].0;
                    if fr.pivot_flipped {
                        D::sub_pm(wj, w0)
                    } else {
                        D::add_pm(wj, w0)
                    }
                } else {
                    wj
                };
                let child_pm = D::add_pm(fr.pm, delta);
                if !D::lt_pm(t_pm, child_pm) {
                    if sp >= stack.len() {
                        return None;
                    }
                    stack[sp] = Frame {
                        step: fr.step + 1,
                        pm: child_pm,
                        mask: fr.mask | (1u16 << step),
                        pivot_flipped: if is_spc { !fr.pivot_flipped } else { false },
                    };
                    sp += 1;
                }
                if sp >= stack.len() {
                    return None;
                }
                stack[sp] = Frame {
                    step: fr.step + 1,
                    pm: fr.pm,
                    mask: fr.mask,
                    pivot_flipped: fr.pivot_flipped,
                };
                sp += 1;
            }
        }

        // 2. Omitted-coordinate boundary ties (`bound_p == t_pm`) for single-flip omitted coords.
        if has_omitted {
            let w_next = mags_p[inc_len].0;
            let bound_p = if is_spc {
                if req_p == 1 {
                    D::add_pm(base_pm, w_next)
                } else {
                    D::add_pm(base_pm, D::add_pm(mags_p[0].0, w_next))
                }
            } else {
                D::add_pm(base_pm, w_next)
            };
            if !D::lt_pm(t_pm, bound_p) && !D::lt_pm(bound_p, t_pm) {
                let mut inc_mask = 0u64;
                for &(_, idx) in &mags_p[..inc_len] {
                    inc_mask |= 1u64 << idx;
                }
                let llrs = banks.read_alpha(s_idx, node_stage);

                if !is_spc {
                    // Require `w_next > 0` so multi-omitted flips strictly exceed `t_pm`.
                    if !D::lt_pm(D::ZERO_PM, w_next) {
                        return None;
                    }
                    let mut zero_mask = 0u16;
                    let mut zero_cnt = 0usize;
                    for (step, mag) in mags_p.iter().enumerate().take(k) {
                        if !D::lt_pm(D::ZERO_PM, mag.0) {
                            zero_mask |= 1u16 << step;
                            zero_cnt += 1;
                        }
                    }
                    if zero_cnt > 4 {
                        return None;
                    }
                    for (j, &v) in llrs.iter().enumerate() {
                        if (inc_mask & (1u64 << j)) != 0 {
                            continue;
                        }
                        if D::cmp_pm(D::mag(v), w_next).is_eq() {
                            // Enumerate all subsets of zero-weight included coordinates.
                            let mut sub = zero_mask;
                            loop {
                                visits += 1;
                                if visits > MAX_TIE_DFS_VISITS {
                                    return None;
                                }
                                #[allow(clippy::cast_possible_truncation)]
                                consider_tie_candidate(
                                    hard_u,
                                    &coords_buf[..inc_len],
                                    false,
                                    parent_lex,
                                    slot,
                                    p_idx as u16,
                                    sub,
                                    j as u16,
                                    false,
                                    rem,
                                    &mut winners,
                                    &mut win_len,
                                );
                                if sub == 0 {
                                    break;
                                }
                                sub = (sub - 1) & zero_mask;
                            }
                        }
                    }
                } else {
                    let w0 = mags_p[0].0;
                    // Require `w0 > 0` so 3-flip / 4-flip sets strictly exceed `t_pm`.
                    if !D::lt_pm(D::ZERO_PM, w0) {
                        return None;
                    }
                    if req_p == 1 {
                        // Single omitted flip `F = {j}` with `|llrs[j]| == w_next`.
                        for (j, &v) in llrs.iter().enumerate() {
                            if (inc_mask & (1u64 << j)) != 0 {
                                continue;
                            }
                            if D::cmp_pm(D::mag(v), w_next).is_eq() {
                                visits += 1;
                                if visits > MAX_TIE_DFS_VISITS {
                                    return None;
                                }
                                #[allow(clippy::cast_possible_truncation)]
                                consider_tie_candidate(
                                    hard_u,
                                    &coords_buf[..inc_len],
                                    true,
                                    parent_lex,
                                    slot,
                                    p_idx as u16,
                                    0,
                                    j as u16,
                                    false,
                                    rem,
                                    &mut winners,
                                    &mut win_len,
                                );
                            }
                        }
                    } else {
                        // Require `w_next > w0` so no omitted-omitted pair `{j1, j2}` ties `t_pm`.
                        if !D::lt_pm(w0, w_next) {
                            return None;
                        }
                        for (j, &v) in llrs.iter().enumerate() {
                            if (inc_mask & (1u64 << j)) != 0 {
                                continue;
                            }
                            if D::cmp_pm(D::mag(v), w_next).is_eq() {
                                for (i, mag) in mags_p.iter().enumerate().take(inc_len) {
                                    if !D::cmp_pm(mag.0, w0).is_eq() {
                                        break;
                                    }
                                    visits += 1;
                                    if visits > MAX_TIE_DFS_VISITS {
                                        return None;
                                    }
                                    let (mask, piv) = if i == 0 {
                                        (0u16, true)
                                    } else {
                                        (1u16 << (i - 1), false)
                                    };
                                    #[allow(clippy::cast_possible_truncation)]
                                    consider_tie_candidate(
                                        hard_u,
                                        &coords_buf[..inc_len],
                                        true,
                                        parent_lex,
                                        slot,
                                        p_idx as u16,
                                        mask,
                                        j as u16,
                                        piv,
                                        rem,
                                        &mut winners,
                                        &mut win_len,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if win_len != rem {
        return None;
    }

    for (i, &cand) in curr[..strict_len].iter().enumerate() {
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
    for (idx, w) in winners[..rem].iter().enumerate() {
        let i = strict_len + idx;
        let p = usize::from(w.p_idx);
        let dst = &mut state.fast.beta_buf[i * m..(i + 1) * m];
        dst.copy_from_slice(&state.fast.hard_u_buf[p * m..(p + 1) * m]);
        let mut mask = w.mask;
        while mask != 0 {
            let bit_pos = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let mag_offset = usize::from(is_spc) + bit_pos;
            let coord = state.fast.mags[p * r + mag_offset].1 as usize;
            dst[coord] ^= 1;
        }
        if w.pivot_flipped {
            let pivot_coord = state.fast.mags[p * r].1 as usize;
            dst[pivot_coord] ^= 1;
        }
        if w.omit_coord != u16::MAX {
            dst[usize::from(w.omit_coord)] ^= 1;
        }
        state.m62.parents[i] = w.slot;
        state.m62.pms[i] = t_pm;
    }
    Some(list_size)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn search_fast_small<D: SclDialect>(
    node_stage: usize,
    banks: &LazyBanks<'_, D::Elem>,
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
    if !early_certified {
        let has_omitted = if is_spc { k + 1 < m } else { k < m };
        let b_bound = if has_omitted {
            omitted_bound::<D>(state, k, r, is_spc)
        } else {
            D::ZERO_PM
        };
        if has_omitted && D::lt_pm(b_bound, c_pm) {
            return None;
        }
        let disc_ok = discard_floor.is_none_or(|floor| D::lt_pm(c_pm, floor));
        let omit_ok = !has_omitted || D::lt_pm(c_pm, b_bound);
        if !disc_ok || !omit_ok {
            if kept == list_size {
                return resolve_ties_small::<D>(
                    node_stage,
                    m,
                    k,
                    r,
                    is_spc,
                    c_pm,
                    has_omitted,
                    &curr[..kept],
                    banks,
                    state,
                );
            }
            return None;
        }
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

pub(crate) fn search_fast_large<D: SclDialect>(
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

#[inline]
fn u_sort_key_le8(u: &[u8]) -> u64 {
    match u.len() {
        2 => u64::from(u16::from_be_bytes([u[0], u[1]])),
        4 => u64::from(u32::from_be_bytes([u[0], u[1], u[2], u[3]])),
        8 => u64::from_be_bytes([u[0], u[1], u[2], u[3], u[4], u[5], u[6], u[7]]),
        _ => unreachable!("u_sort_key_le8 requires m in {{2, 4, 8}}"),
    }
}

/// Commit Fast-SSCL survivors produced by `search_fast_small` / `search_fast_large`.
pub(crate) fn finish_fast_list<D: SclDialect>(
    node: NodeSlice,
    kept: usize,
    banks: &mut LazyBanks<'_, D::Elem>,
    state: &mut PathState<D::Pm>,
) {
    let active = state.active_slots.len();
    let m = node.size;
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
}

/// Extract top-`r` magnitudes and parities for `m < 8` or `r > MAX_TOP_R` (no SIMD call).
pub(crate) fn extract_all_top_scalar<D: SclDialect>(
    node_stage: usize,
    m: usize,
    r: usize,
    spc_parity: Option<u8>,
    banks: &LazyBanks<'_, D::Elem>,
    state: &mut PathState<D::Pm>,
) {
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
