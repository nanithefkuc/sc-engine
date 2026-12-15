//! Fast-SSCL constituent shortcuts (`Rate0`, `Rep`, `Rate1`, `SPC`) with exact
//! canonical sufficiency certificates and canonical `u`-rank restoration.

use crate::scl::exec::{DecodeCtx, NodeSlice, SclDialect, commit_fork_survivors};
use crate::scl::lazy::LazyBanks;
use crate::scl::workspace::{FastCand, ForkItem, GenCand, PathState, TraceNode};
use crate::tree::{LeafKind, NodeKind, polar_transform_validated};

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
    match kind {
        NodeKind::Rate0 => try_rate0::<D>(ctx, node, banks, state),
        NodeKind::Rep => try_rep::<D>(ctx, node, banks, state),
        NodeKind::Rate1 => {
            if ctx.has_sentinels || node.size < 2 {
                false
            } else {
                run_fast_list::<D>(ctx, node, None, banks, state)
            }
        }
        NodeKind::Spc { parity } => {
            if ctx.has_sentinels || node.size < 4 {
                false
            } else {
                run_fast_list::<D>(ctx, node, Some(parity), banks, state)
            }
        }
        NodeKind::Internal => false,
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

fn try_rate0<D: SclDialect>(
    ctx: DecodeCtx<'_>,
    node: NodeSlice,
    banks: &mut LazyBanks<'_, D::Elem>,
    state: &mut PathState<D::Pm>,
) -> bool {
    let const_beta = ctx.tree.const_beta(node.node_id, node.size);
    state.fork.items.clear();

    for &slot in &state.active_slots {
        let s_idx = usize::from(slot);
        let llrs = banks.read_alpha(s_idx, node.stage);
        let delta = if ctx.has_sentinels {
            rate0_cost_sentinel::<D>(llrs, const_beta)
        } else {
            Some(D::rate0_cost_finite(llrs, const_beta))
        };
        if let Some(d) = delta {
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
    for &target_u8 in &state.m62.targets[..kept] {
        let target = usize::from(target_u8);
        banks.write_fast_node_beta(target, node.stage, node.side, const_beta);
    }

    if node.needs_u_update && banks.has_dynamic_pool {
        let leaves = &ctx.tree.leaves()[node.offset..node.offset + node.size];
        for (dst, &leaf) in state.u_scratch[..node.size].iter_mut().zip(leaves) {
            *dst = match leaf {
                LeafKind::Static(v) => v,
                LeafKind::Free | LeafKind::Dynamic { .. } => {
                    unreachable!("Rate0 leaves are static")
                }
            };
        }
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
    let beta0 = ctx.tree.const_beta(node.node_id, node.size);
    state.fork.items.clear();

    for &slot in &state.active_slots {
        let s_idx = usize::from(slot);
        let llrs = banks.read_alpha(s_idx, node.stage);
        let parent_pm = state.path_pm[s_idx];
        let parent_lex = state.path_lex_rank[s_idx];
        let (opt0, opt1) = if ctx.has_sentinels {
            rep_costs_sentinel::<D>(llrs, beta0)
        } else {
            let (c0, c1) = D::rep_costs_finite(llrs, beta0);
            (Some(c0), Some(c1))
        };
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

    if node.needs_u_update && banks.has_dynamic_pool {
        let prefix_len = node.size - 1;
        let leaves = &ctx.tree.leaves()[node.offset..node.offset + prefix_len];
        for (dst, &leaf) in state.u_scratch[..prefix_len].iter_mut().zip(leaves) {
            *dst = match leaf {
                LeafKind::Static(v) => v,
                LeafKind::Free | LeafKind::Dynamic { .. } => {
                    unreachable!("Rep prefix leaves are static")
                }
            };
        }
        for i in 0..kept {
            let target = usize::from(state.m62.targets[i]);
            state.u_scratch[prefix_len] = state.m62.bits[i];
            banks.write_u_slice(target, node.offset, &state.u_scratch[..node.size]);
        }
    }
    true
}

fn run_fast_list<D: SclDialect>(
    _ctx: DecodeCtx<'_>,
    node: NodeSlice,
    spc_parity: Option<u8>,
    banks: &mut LazyBanks<'_, D::Elem>,
    state: &mut PathState<D::Pm>,
) -> bool {
    let active = state.active_slots.len();
    let list_size = state.list_size;
    let m = node.size;
    let is_spc = spc_parity.is_some();
    let k = if is_spc {
        (list_size - 1).min(m - 1)
    } else {
        (list_size - 1).min(m)
    };
    let r = if is_spc {
        (list_size + 1).min(m)
    } else {
        list_size.min(m)
    };

    state.fast.curr.clear();
    for (p_idx, &slot) in state.active_slots.iter().enumerate() {
        let s_idx = usize::from(slot);
        let llrs = banks.read_alpha(s_idx, node.stage);
        let hard_dst = &mut state.fast.hard_u_buf[p_idx * m..(p_idx + 1) * m];
        let mut hard_parity = 0u8;
        for (j, (&v, h)) in llrs.iter().zip(hard_dst.iter_mut()).enumerate() {
            let bit = D::hard_bit(v);
            *h = bit;
            hard_parity ^= bit;
            let idx = u32::try_from(j).expect("node size <= u32::MAX");
            state.fast.mag_scratch[j] = (D::mag(v), idx);
        }
        if r < m {
            state.fast.mag_scratch[..m].select_nth_unstable_by(r - 1, D::cmp_mag_idx);
        }
        state.fast.mag_scratch[..r].sort_unstable_by(D::cmp_mag_idx);
        state.fast.mags[p_idx * r..(p_idx + 1) * r].copy_from_slice(&state.fast.mag_scratch[..r]);

        let req_p = spc_parity.map_or(0, |p| hard_parity ^ p);
        state.fast.req_parity[p_idx] = req_p;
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
    let mut had_discard = false;
    let mut discard_floor = D::ZERO_PM;

    for step in 0..k {
        state.fast.next_gen.clear();
        let mag_offset = if is_spc { 1 + step } else { step };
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
            if !had_discard || D::cmp_pm(disc_pm, discard_floor).is_lt() {
                discard_floor = disc_pm;
            }
            had_discard = true;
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
    let has_omitted = if is_spc { k + 1 < m } else { k < m };

    let mut b_bound = D::ZERO_PM;
    if has_omitted {
        for p_idx in 0..active {
            let s_idx = usize::from(state.active_slots[p_idx]);
            let base_pm = state.path_pm[s_idx];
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
            if p_idx == 0 || D::cmp_pm(bound_p, b_bound).is_lt() {
                b_bound = bound_p;
            }
        }
    }

    let certified = (!had_discard && !has_omitted)
        || ((!had_discard || D::cmp_pm(c_pm, discard_floor).is_lt())
            && (!has_omitted || D::cmp_pm(c_pm, b_bound).is_lt()));
    if !certified {
        return false;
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
    }

    state.fast.hard_u_buf[..kept * m].copy_from_slice(&state.fast.beta_buf[..kept * m]);
    for u_chunk in state.fast.hard_u_buf[..kept * m].chunks_exact_mut(m) {
        polar_transform_validated(u_chunk);
    }

    state.fast.order.clear();
    state.fast.order.extend(0..kept);
    state.fast.order.sort_unstable_by(|&a, &b| {
        let la = state.path_lex_rank[usize::from(state.fast.curr[a].slot)];
        let lb = state.path_lex_rank[usize::from(state.fast.curr[b].slot)];
        la.cmp(&lb).then_with(|| {
            state.fast.hard_u_buf[a * m..(a + 1) * m]
                .cmp(&state.fast.hard_u_buf[b * m..(b + 1) * m])
        })
    });

    for (i, &cand) in state.fast.curr.iter().enumerate() {
        state.m62.parents[i] = cand.slot;
        state.m62.pms[i] = cand.pm;
    }
    for (dense_rank, &winner_idx) in state.fast.order[..kept].iter().enumerate() {
        state.m62.new_lex[winner_idx] = u16::try_from(dense_rank).expect("list_size <= 65535");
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
        if node.needs_u_update && banks.has_dynamic_pool {
            banks.write_u_slice(
                target,
                node.offset,
                &state.fast.hard_u_buf[i * m..(i + 1) * m],
            );
        }
    }
    true
}
