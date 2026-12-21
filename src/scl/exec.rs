//! Shared canonical SCL execution core, hoisted frame-level SIMD dispatch (`#4`),
//! small-`N` `i16` internal tree path (`#5`), and M6.2 lifecycle helpers.

use crate::arith::{
    I16_NEG_INF, I16_POS_INF, I32_NEG_INF, I32_POS_INF, ingest_f32, ingest_i16, ingest_i32,
};
use crate::kernel::ops_scalar;
use crate::kernel::scalar::{MAX_TOP_R, g_f32_sentinel, g_i16_sentinel, g_i32_sentinel};
use crate::math::softplus_neg_f64;
use crate::scl::fast_nodes::{
    commit_rate0_finite, commit_rep_small, extract_all_top_scalar, finish_fast_list,
    prep_rep_u_scratch, search_fast_large, search_fast_small, try_fast_node, try_type1_finite,
    try_type2_finite, try_type5_finite, write_rep_beta,
};
use crate::scl::lazy::{ChildSide, LazyBanks};
use crate::scl::workspace::{ForkItem, PathState, SclWorkspace, TypedWorkspace, WorkspaceCore};
use crate::tree::{LeafKind, NodeKind, PolarTree, polar_transform_validated};
use crate::{Error, PathMetric, Rule, Traversal};
use core::cmp::Ordering;
use softmetric::llr::Llr;

#[cfg(all(feature = "simd512", target_arch = "x86_64"))]
use crate::kernel::ops_v4;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
use crate::kernel::{X86Token, ops_v1, ops_v2, ops_v3, x86_token};

/// Compact stack-friendly fork item for small survivor selection (`<= 16` parents).
#[derive(Clone, Copy)]
pub(crate) struct CompactFork<P> {
    pub(crate) pm: P,
    pub(crate) lex_key: u32,
    pub(crate) parent_slot: u16,
}

#[inline]
pub(crate) fn cmp_compact_fork<D: SclDialect>(
    a: &CompactFork<D::Pm>,
    b: &CompactFork<D::Pm>,
) -> Ordering {
    D::cmp_pm(a.pm, b.pm).then_with(|| a.lex_key.cmp(&b.lex_key))
}

/// Immutable decode context passed through recursive traversal.
#[derive(Clone, Copy)]
pub(crate) struct DecodeCtx<'t> {
    pub(crate) tree: &'t PolarTree,
    pub(crate) traversal: Traversal,
    pub(crate) has_sentinels: bool,
}

/// Tree node coordinates passed down recursive traversal.
#[derive(Clone, Copy)]
pub(crate) struct NodeSlice {
    pub(crate) node_id: usize,
    pub(crate) stage: usize,
    pub(crate) offset: usize,
    pub(crate) size: usize,
    pub(crate) side: ChildSide,
    pub(crate) needs_u_update: bool,
}

/// Internal numerical dialect parameterizing LLR width and metric arithmetic (no SIMD calls).
pub(crate) trait SclDialect {
    type Elem: Copy;
    type Pm: Copy + PartialOrd;
    const SUPPORTS_FAST: bool;
    const ZERO_PM: Self::Pm;

    fn add_pm(a: Self::Pm, b: Self::Pm) -> Self::Pm;
    fn sub_pm(a: Self::Pm, b: Self::Pm) -> Self::Pm;
    fn lt_pm(a: Self::Pm, b: Self::Pm) -> bool;
    fn cmp_pm(a: Self::Pm, b: Self::Pm) -> Ordering;
    fn to_path_metric(pm: Self::Pm) -> PathMetric;

    fn leaf_delta(v: Self::Elem, bit: u8) -> Option<Self::Pm>;
    fn leaf_delta_finite(v: Self::Elem, bit: u8) -> Self::Pm;
    fn hard_bit(v: Self::Elem) -> u8;
    fn mag(v: Self::Elem) -> Self::Pm;
    fn mag_key_u32(v: Self::Elem) -> u32;
    fn pm_from_mag_key(key: u32) -> Self::Pm;
    fn is_pos_inf(v: Self::Elem) -> bool;
    fn is_neg_inf(v: Self::Elem) -> bool;
    fn cmp_mag_idx(a: &(Self::Pm, u32), b: &(Self::Pm, u32)) -> Ordering;
}

pub(crate) struct I16MinSum;

impl SclDialect for I16MinSum {
    type Elem = i16;
    type Pm = u64;
    const SUPPORTS_FAST: bool = true;
    const ZERO_PM: Self::Pm = 0;

    #[inline]
    fn add_pm(a: u64, b: u64) -> u64 {
        a + b
    }
    #[inline]
    fn sub_pm(a: u64, b: u64) -> u64 {
        debug_assert!(a >= b);
        a - b
    }
    #[inline]
    fn lt_pm(a: u64, b: u64) -> bool {
        a < b
    }
    #[inline]
    fn cmp_pm(a: u64, b: u64) -> Ordering {
        a.cmp(&b)
    }
    #[inline]
    fn to_path_metric(pm: u64) -> PathMetric {
        PathMetric::Integer(pm)
    }

    #[inline]
    fn leaf_delta(v: i16, bit: u8) -> Option<u64> {
        if v == I16_POS_INF {
            (bit == 0).then_some(0)
        } else if v == I16_NEG_INF {
            (bit == 1).then_some(0)
        } else {
            Some(Self::leaf_delta_finite(v, bit))
        }
    }

    #[inline]
    fn leaf_delta_finite(v: i16, bit: u8) -> u64 {
        if bit == u8::from(v < 0) {
            0
        } else {
            u64::from(v.unsigned_abs())
        }
    }

    #[inline]
    fn hard_bit(v: i16) -> u8 {
        u8::from(v < 0)
    }
    #[inline]
    fn mag(v: i16) -> u64 {
        u64::from(v.unsigned_abs())
    }
    #[inline]
    fn mag_key_u32(v: i16) -> u32 {
        u32::from(v.unsigned_abs())
    }
    #[inline]
    fn pm_from_mag_key(key: u32) -> u64 {
        u64::from(key)
    }
    #[inline]
    fn is_pos_inf(v: i16) -> bool {
        v == I16_POS_INF
    }
    #[inline]
    fn is_neg_inf(v: i16) -> bool {
        v == I16_NEG_INF
    }
    #[inline]
    fn cmp_mag_idx(a: &(u64, u32), b: &(u64, u32)) -> Ordering {
        a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1))
    }
}

pub(crate) struct I32MinSum;

impl SclDialect for I32MinSum {
    type Elem = i32;
    type Pm = u64;
    const SUPPORTS_FAST: bool = true;
    const ZERO_PM: Self::Pm = 0;

    #[inline]
    fn add_pm(a: u64, b: u64) -> u64 {
        a + b
    }
    #[inline]
    fn sub_pm(a: u64, b: u64) -> u64 {
        debug_assert!(a >= b);
        a - b
    }
    #[inline]
    fn lt_pm(a: u64, b: u64) -> bool {
        a < b
    }
    #[inline]
    fn cmp_pm(a: u64, b: u64) -> Ordering {
        a.cmp(&b)
    }
    #[inline]
    fn to_path_metric(pm: u64) -> PathMetric {
        PathMetric::Integer(pm)
    }

    #[inline]
    fn leaf_delta(v: i32, bit: u8) -> Option<u64> {
        if v == I32_POS_INF {
            (bit == 0).then_some(0)
        } else if v == I32_NEG_INF {
            (bit == 1).then_some(0)
        } else {
            Some(Self::leaf_delta_finite(v, bit))
        }
    }

    #[inline]
    fn leaf_delta_finite(v: i32, bit: u8) -> u64 {
        if bit == u8::from(v < 0) {
            0
        } else {
            u64::from(v.unsigned_abs())
        }
    }

    #[inline]
    fn hard_bit(v: i32) -> u8 {
        u8::from(v < 0)
    }
    #[inline]
    fn mag(v: i32) -> u64 {
        u64::from(v.unsigned_abs())
    }
    #[inline]
    fn mag_key_u32(v: i32) -> u32 {
        v.unsigned_abs()
    }
    #[inline]
    fn pm_from_mag_key(key: u32) -> u64 {
        u64::from(key)
    }
    #[inline]
    fn is_pos_inf(v: i32) -> bool {
        v == I32_POS_INF
    }
    #[inline]
    fn is_neg_inf(v: i32) -> bool {
        v == I32_NEG_INF
    }
    #[inline]
    fn cmp_mag_idx(a: &(u64, u32), b: &(u64, u32)) -> Ordering {
        a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1))
    }
}

pub(crate) struct F32Dialect<const EXACT: bool>;

impl<const EXACT: bool> SclDialect for F32Dialect<EXACT> {
    type Elem = f32;
    type Pm = f64;
    const SUPPORTS_FAST: bool = !EXACT;
    const ZERO_PM: Self::Pm = 0.0;

    #[inline]
    fn add_pm(a: f64, b: f64) -> f64 {
        a + b
    }
    #[inline]
    fn sub_pm(a: f64, b: f64) -> f64 {
        let d = a - b;
        if d <= 0.0 { 0.0 } else { d }
    }
    #[inline]
    fn lt_pm(a: f64, b: f64) -> bool {
        debug_assert!(a.is_finite() && b.is_finite() && a >= 0.0 && b >= 0.0);
        a < b
    }
    #[inline]
    fn cmp_pm(a: f64, b: f64) -> Ordering {
        debug_assert!(a.is_finite() && b.is_finite());
        if a < b {
            Ordering::Less
        } else if a > b {
            Ordering::Greater
        } else {
            Ordering::Equal
        }
    }
    #[inline]
    fn to_path_metric(pm: f64) -> PathMetric {
        PathMetric::Real(pm)
    }

    #[inline]
    fn leaf_delta(v: f32, bit: u8) -> Option<f64> {
        if v.is_infinite() {
            (bit == u8::from(v.is_sign_negative())).then_some(0.0)
        } else {
            Some(Self::leaf_delta_finite(v, bit))
        }
    }

    #[inline]
    fn leaf_delta_finite(v: f32, bit: u8) -> f64 {
        let abs_v = f64::from(v.abs());
        let d = if bit == u8::from(v < 0.0) { 0.0 } else { abs_v };
        if EXACT {
            d + softplus_neg_f64(abs_v)
        } else {
            d
        }
    }

    #[inline]
    fn hard_bit(v: f32) -> u8 {
        if EXACT {
            u8::from(v < 0.0)
        } else {
            debug_assert!(!v.is_nan() && v.to_bits() != 0x8000_0000);
            (v.to_bits() >> 31) as u8
        }
    }

    #[inline]
    fn mag(v: f32) -> f64 {
        f64::from(v.abs())
    }
    #[inline]
    fn mag_key_u32(v: f32) -> u32 {
        v.to_bits() & 0x7fff_ffff
    }
    #[inline]
    fn pm_from_mag_key(key: u32) -> f64 {
        f64::from(f32::from_bits(key))
    }
    #[inline]
    fn is_pos_inf(v: f32) -> bool {
        v.is_infinite() && !v.is_sign_negative()
    }
    #[inline]
    fn is_neg_inf(v: f32) -> bool {
        v.is_infinite() && v.is_sign_negative()
    }
    #[inline]
    fn cmp_mag_idx(a: &(f64, u32), b: &(f64, u32)) -> Ordering {
        if Self::lt_pm(a.0, b.0) {
            Ordering::Less
        } else if Self::lt_pm(b.0, a.0) {
            Ordering::Greater
        } else {
            a.1.cmp(&b.1)
        }
    }
}

/// Sort, prune, restore canonical `lex_rank`, and execute M6.2 lifecycle from `state.fork.items`.
pub(crate) fn commit_fork_survivors<D: SclDialect>(
    banks: &mut LazyBanks<'_, D::Elem>,
    state: &mut PathState<D::Pm>,
) -> usize {
    let total = state.fork.items.len();
    let kept = total.min(state.list_size);
    if total <= 16 {
        let zero = CompactFork {
            pm: D::ZERO_PM,
            lex_key: 0,
            parent_slot: 0,
        };
        let mut cands = [zero; 16];
        let mut max_lex = 0u16;
        for (dst, &item) in cands[..total].iter_mut().zip(&state.fork.items) {
            max_lex = max_lex.max(item.parent_lex);
            *dst = CompactFork {
                pm: item.pm,
                lex_key: (u32::from(item.parent_lex) << 1) | u32::from(item.bit),
                parent_slot: item.parent_slot,
            };
        }
        if total > state.list_size {
            cands[..total].select_nth_unstable_by(kept - 1, cmp_compact_fork::<D>);
        }
        for (i, &c) in cands[..kept].iter().enumerate() {
            state.m62.parents[i] = c.parent_slot;
            state.m62.pms[i] = c.pm;
            #[allow(clippy::cast_possible_truncation)]
            {
                state.m62.bits[i] = (c.lex_key & 1) as u8;
            }
        }
        if max_lex < 32 {
            let mut lex_mask = 0u64;
            for &c in &cands[..kept] {
                lex_mask |= 1u64 << c.lex_key;
            }
            for (i, &c) in cands[..kept].iter().enumerate() {
                let rank = (lex_mask & ((1u64 << c.lex_key) - 1)).count_ones();
                #[allow(clippy::cast_possible_truncation)]
                {
                    state.m62.new_lex[i] = rank as u16;
                }
            }
        } else {
            let mut lex_order = [0usize; 16];
            for (i, slot) in lex_order[..kept].iter_mut().enumerate() {
                *slot = i;
            }
            if kept > 1 {
                lex_order[..kept]
                    .sort_unstable_by(|&a, &b| cands[a].lex_key.cmp(&cands[b].lex_key));
            }
            for (dense_rank, &winner_idx) in lex_order[..kept].iter().enumerate() {
                state.m62.new_lex[winner_idx] =
                    u16::try_from(dense_rank).expect("list_size <= 65535");
            }
        }
        state.commit_m62(banks, kept);
        return kept;
    }

    state.fork.order.clear();
    state.fork.order.extend(0..total);
    state.fork.order.sort_unstable_by(|&a, &b| {
        let ia = &state.fork.items[a];
        let ib = &state.fork.items[b];
        D::cmp_pm(ia.pm, ib.pm)
            .then_with(|| ia.parent_lex.cmp(&ib.parent_lex))
            .then_with(|| ia.bit.cmp(&ib.bit))
    });
    state.fork.lex_order.clear();
    state.fork.lex_order.extend(0..kept);
    state.fork.lex_order.sort_unstable_by(|&a, &b| {
        let ia = &state.fork.items[state.fork.order[a]];
        let ib = &state.fork.items[state.fork.order[b]];
        ia.parent_lex
            .cmp(&ib.parent_lex)
            .then_with(|| ia.bit.cmp(&ib.bit))
    });
    for (i, &ord_idx) in state.fork.order[..kept].iter().enumerate() {
        let item = state.fork.items[ord_idx];
        state.m62.parents[i] = item.parent_slot;
        state.m62.pms[i] = item.pm;
        state.m62.bits[i] = item.bit;
    }
    for (dense_rank, &winner_idx) in state.fork.lex_order[..kept].iter().enumerate() {
        state.m62.new_lex[winner_idx] = u16::try_from(dense_rank).expect("list_size <= 65535");
    }
    state.commit_m62(banks, kept);
    kept
}

fn decode_leaf<D: SclDialect>(
    ctx: DecodeCtx<'_>,
    node: NodeSlice,
    banks: &mut LazyBanks<'_, D::Elem>,
    state: &mut PathState<D::Pm>,
) -> Result<(), Error> {
    let bit = node.offset;
    let leaf = ctx.tree.leaves()[bit];
    let deps = ctx.tree.dyn_deps();
    let update_u = node.needs_u_update && banks.has_dynamic_pool;

    if !ctx.has_sentinels {
        match leaf {
            LeafKind::Static(val) => {
                for &slot in &state.active_slots {
                    let s_idx = usize::from(slot);
                    let llr = banks.read_alpha_scalar(s_idx, 0);
                    state.path_pm[s_idx] =
                        D::add_pm(state.path_pm[s_idx], D::leaf_delta_finite(llr, val));
                    banks.write_leaf_beta(s_idx, node.side, val);
                    if update_u {
                        banks.write_u_bit(s_idx, bit, val);
                    }
                }
                return Ok(());
            }
            LeafKind::Dynamic {
                constant,
                dep_start,
                dep_len,
            } => {
                let dep_slice = &deps[dep_start as usize..(dep_start + dep_len) as usize];
                for &slot in &state.active_slots {
                    let s_idx = usize::from(slot);
                    let mut val = constant;
                    for &dep in dep_slice {
                        val ^= banks.read_u_bit(s_idx, dep as usize);
                    }
                    let llr = banks.read_alpha_scalar(s_idx, 0);
                    state.path_pm[s_idx] =
                        D::add_pm(state.path_pm[s_idx], D::leaf_delta_finite(llr, val));
                    banks.write_leaf_beta(s_idx, node.side, val);
                    if update_u {
                        banks.write_u_bit(s_idx, bit, val);
                    }
                }
                return Ok(());
            }
            LeafKind::Free => {
                let active = state.active_slots.len();
                if active * 2 <= state.list_size {
                    for i in 0..active {
                        let slot = state.active_slots[i];
                        let s_idx = usize::from(slot);
                        let llr = banks.read_alpha_scalar(s_idx, 0);
                        let parent_pm = state.path_pm[s_idx];
                        let parent_lex = state.path_lex_rank[s_idx];
                        let new_slot = state.free_slots.pop().expect("active * 2 <= list_size");
                        let new_idx = usize::from(new_slot);
                        banks.clone_path(s_idx, new_idx);
                        state.active_slots.push(new_slot);
                        state.path_pm[s_idx] = D::add_pm(parent_pm, D::leaf_delta_finite(llr, 0));
                        state.path_pm[new_idx] = D::add_pm(parent_pm, D::leaf_delta_finite(llr, 1));
                        state.path_lex_rank[s_idx] = parent_lex * 2;
                        state.path_lex_rank[new_idx] = parent_lex * 2 + 1;
                        banks.write_leaf_beta(s_idx, node.side, 0);
                        banks.write_leaf_beta(new_idx, node.side, 1);
                        if update_u {
                            banks.write_u_bit(s_idx, bit, 0);
                            banks.write_u_bit(new_idx, bit, 1);
                        }
                    }
                    return Ok(());
                }
            }
        }
    }

    state.fork.items.clear();
    for &slot in &state.active_slots {
        let s_idx = usize::from(slot);
        let llr = banks.read_alpha_scalar(s_idx, 0);
        let parent_pm = state.path_pm[s_idx];
        let parent_lex = state.path_lex_rank[s_idx];
        match leaf {
            LeafKind::Free => {
                for b in 0..=1u8 {
                    if let Some(delta) = D::leaf_delta(llr, b) {
                        state.fork.items.push(ForkItem {
                            pm: D::add_pm(parent_pm, delta),
                            parent_slot: slot,
                            parent_lex,
                            bit: b,
                        });
                    }
                }
            }
            LeafKind::Static(val) => {
                if let Some(delta) = D::leaf_delta(llr, val) {
                    state.fork.items.push(ForkItem {
                        pm: D::add_pm(parent_pm, delta),
                        parent_slot: slot,
                        parent_lex,
                        bit: val,
                    });
                }
            }
            LeafKind::Dynamic {
                constant,
                dep_start,
                dep_len,
            } => {
                let mut val = constant;
                for &dep in &deps[dep_start as usize..(dep_start + dep_len) as usize] {
                    val ^= banks.read_u_bit(s_idx, dep as usize);
                }
                if let Some(delta) = D::leaf_delta(llr, val) {
                    state.fork.items.push(ForkItem {
                        pm: D::add_pm(parent_pm, delta),
                        parent_slot: slot,
                        parent_lex,
                        bit: val,
                    });
                }
            }
        }
    }
    if state.fork.items.is_empty() {
        return Err(Error::EmptySupport { bit });
    }
    let kept = commit_fork_survivors::<D>(banks, state);
    for i in 0..kept {
        let target = usize::from(state.m62.targets[i]);
        let decision = state.m62.bits[i];
        banks.write_leaf_beta(target, node.side, decision);
        if update_u {
            banks.write_u_bit(target, bit, decision);
        }
    }
    Ok(())
}

fn finalize_candidates<D: SclDialect>(
    n: usize,
    banks: &LazyBanks<'_, D::Elem>,
    state: &mut PathState<D::Pm>,
    final_u: &mut [u8],
    final_x: &mut [u8],
    final_metrics: &mut [PathMetric],
) -> usize {
    state.active_slots.sort_unstable_by(|&a, &b| {
        let ia = usize::from(a);
        let ib = usize::from(b);
        D::cmp_pm(state.path_pm[ia], state.path_pm[ib])
            .then_with(|| state.path_lex_rank[ia].cmp(&state.path_lex_rank[ib]))
    });
    let surviving = state.active_slots.len();
    for (rank, &slot) in state.active_slots.iter().enumerate() {
        let s_idx = usize::from(slot);
        let start = rank * n;
        let end = start + n;
        banks.read_root_beta(s_idx, &mut final_x[start..end]);
        final_u[start..end].copy_from_slice(&final_x[start..end]);
        polar_transform_validated(&mut final_u[start..end]);
        final_metrics[rank] = D::to_path_metric(state.path_pm[s_idx]);
    }
    surviving
}

macro_rules! def_scl_dialect_fns {
    (
        $mod_name:ident,
        $dialect:ty,
        $f_op:path, $f_batch:path,
        $g_fin:path, $g_batch:path,
        $g_zero:path, $g_zero_batch:path,
        $g_rep_zero_batch:path,
        $g_sent:expr,
        $r0_cost:path,
        $r0z_fg:path, $r0z_fg_batch:path,
        $rep_batch:path,
        $top_batch:path,
        $tok:ty
    ) => {
        pub(super) mod $mod_name {
            use super::*;

            type D = $dialect;
            type Elem = <D as SclDialect>::Elem;
            type Pm = <D as SclDialect>::Pm;

            fn try_rep_finite(
                tok: $tok,
                tree: &PolarTree,
                node: NodeSlice,
                compiled: crate::tree::CompiledNode,
                banks: &mut LazyBanks<'_, Elem>,
                state: &mut PathState<Pm>,
            ) {
                let zero_beta0 = compiled.is_zero_rep_beta0();
                let beta0 = tree.const_beta(node.node_id, node.size);
                let beta0_opt = (!zero_beta0).then_some(beta0);
                let active = state.active_slots.len();
                let list_size = state.list_size;

                if active <= 16 {
                    let mut src_offs = [0usize; 16];
                    let mut costs = [(D::ZERO_PM, D::ZERO_PM); 16];
                    {
                        let src_stage = banks.alpha_node_stage(
                            node.stage,
                            &state.active_slots,
                            &mut src_offs[..active],
                        );
                        $rep_batch(
                            tok,
                            src_stage,
                            &src_offs[..active],
                            beta0_opt,
                            node.size,
                            &mut costs[..active],
                        );
                    }
                    commit_rep_small::<D>(tree, node, compiled, banks, state, &costs[..active]);
                    return;
                }

                let update_u = prep_rep_u_scratch(tree, node, compiled, banks, state);
                let prefix_len = node.size - 1;
                if active * 2 <= list_size {
                    let mut slot_buf = [0u16; 16];
                    let mut src_offs = [0usize; 16];
                    let mut costs = [(D::ZERO_PM, D::ZERO_PM); 16];
                    let mut start = 0usize;
                    while start < active {
                        let cnt = (active - start).min(16);
                        slot_buf[..cnt].copy_from_slice(&state.active_slots[start..start + cnt]);
                        {
                            let src_stage = banks.alpha_node_stage(
                                node.stage,
                                &slot_buf[..cnt],
                                &mut src_offs[..cnt],
                            );
                            $rep_batch(
                                tok,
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
                                banks.write_u_slice(
                                    s_idx,
                                    node.offset,
                                    &state.u_scratch[..node.size],
                                );
                                state.u_scratch[prefix_len] = 1;
                                banks.write_u_slice(
                                    new_idx,
                                    node.offset,
                                    &state.u_scratch[..node.size],
                                );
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
                        let src_stage =
                            banks.alpha_node_stage(node.stage, chunk, &mut src_offs[..cnt]);
                        $rep_batch(
                            tok,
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

            fn extract_all_top(
                tok: $tok,
                node_stage: usize,
                m: usize,
                r: usize,
                spc_parity: Option<u8>,
                banks: &LazyBanks<'_, Elem>,
                state: &mut PathState<Pm>,
            ) {
                if m >= 8 && r <= MAX_TOP_R {
                    let mut src_offs = [0usize; 16];
                    let mut p_start = 0usize;
                    for chunk in state.active_slots.chunks(16) {
                        let cnt = chunk.len();
                        let src_stage =
                            banks.alpha_node_stage(node_stage, chunk, &mut src_offs[..cnt]);
                        $top_batch(
                            tok,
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
                extract_all_top_scalar::<D>(node_stage, m, r, spc_parity, banks, state);
            }

            fn run_fast_list(
                tok: $tok,
                node: NodeSlice,
                spc_parity: Option<u8>,
                banks: &mut LazyBanks<'_, Elem>,
                state: &mut PathState<Pm>,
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
                    (list_size
                        .div_ceil(active)
                        .next_power_of_two()
                        .trailing_zeros() as usize)
                        .max(3)
                        .min(k_full)
                } else {
                    k_full
                };
                let r0 = if is_spc {
                    (k0 + 2).min(m)
                } else {
                    (k0 + 1).min(m)
                };
                let use_k0 = try_k0 && k0 < k_full && r0 <= MAX_TOP_R;

                let kept = if use_k0 {
                    extract_all_top(tok, node.stage, m, r0, spc_parity, banks, state);
                    if let Some(k_early) =
                        search_fast_small::<D>(node.stage, banks, state, m, k0, r0, is_spc)
                    {
                        k_early
                    } else {
                        extract_all_top(tok, node.stage, m, r_full, spc_parity, banks, state);
                        let Some(k_late) = search_fast_small::<D>(
                            node.stage, banks, state, m, k_full, r_full, is_spc,
                        ) else {
                            return false;
                        };
                        k_late
                    }
                } else {
                    extract_all_top(tok, node.stage, m, r_full, spc_parity, banks, state);
                    let kept_opt = if list_size <= 16 {
                        search_fast_small::<D>(node.stage, banks, state, m, k_full, r_full, is_spc)
                    } else {
                        search_fast_large::<D>(state, m, k_full, r_full, is_spc)
                    };
                    let Some(k_res) = kept_opt else {
                        return false;
                    };
                    k_res
                };

                finish_fast_list::<D>(node, kept, banks, state);
                true
            }

            fn decode_fast_finite(
                tok: $tok,
                tree: &PolarTree,
                node: NodeSlice,
                banks: &mut LazyBanks<'_, Elem>,
                state: &mut PathState<Pm>,
            ) -> Result<(), Error> {
                if node.stage == 0 {
                    return decode_leaf::<D>(
                        DecodeCtx {
                            tree,
                            traversal: Traversal::Fast,
                            has_sentinels: false,
                        },
                        node,
                        banks,
                        state,
                    );
                }

                let compiled = tree.node(node.node_id);
                match compiled.kind {
                    NodeKind::Rate0 => {
                        commit_rate0_finite::<D>(
                            tree,
                            node,
                            compiled,
                            banks,
                            state,
                            |llrs, beta| $r0_cost(tok, llrs, beta),
                        );
                        return Ok(());
                    }
                    NodeKind::Rep => {
                        try_rep_finite(tok, tree, node, compiled, banks, state);
                        return Ok(());
                    }
                    NodeKind::Rate1 => {
                        if node.size >= 2 && run_fast_list(tok, node, None, banks, state) {
                            return Ok(());
                        }
                        return decode_internal(
                            tok,
                            DecodeCtx {
                                tree,
                                traversal: Traversal::Canonical,
                                has_sentinels: false,
                            },
                            node,
                            banks,
                            state,
                        );
                    }
                    NodeKind::Spc { parity } => {
                        if node.size >= 4 && run_fast_list(tok, node, Some(parity), banks, state) {
                            return Ok(());
                        }
                        return decode_internal(
                            tok,
                            DecodeCtx {
                                tree,
                                traversal: Traversal::Canonical,
                                has_sentinels: false,
                            },
                            node,
                            banks,
                            state,
                        );
                    }
                    NodeKind::Type1 => {
                        if try_type1_finite::<D>(tree, node, compiled, banks, state) {
                            return Ok(());
                        }
                    }
                    NodeKind::Type2 => {
                        if try_type2_finite::<D>(tree, node, compiled, banks, state) {
                            return Ok(());
                        }
                    }
                    NodeKind::Type5 => {
                        if try_type5_finite::<D>(tree, node, compiled, banks, state) {
                            return Ok(());
                        }
                    }
                    NodeKind::Type3 { .. } | NodeKind::Type4 { .. } | NodeKind::Internal => {}
                }

                let half = node.size >> 1;
                let child_stage = node.stage - 1;
                let left_id = node.node_id * 2;
                let left_compiled = tree.node(left_id);
                let right_id = node.node_id * 2 + 1;
                let right = NodeSlice {
                    node_id: right_id,
                    stage: child_stage,
                    offset: node.offset + half,
                    size: half,
                    side: ChildSide::Right,
                    needs_u_update: tree.node(right_id).needs_u_update(),
                };

                if left_compiled.kind == NodeKind::Rate0
                    && left_compiled.is_all_zero_beta()
                    && !(left_compiled.needs_u_update() && banks.has_dynamic_pool)
                {
                    if state.active_slots.len() == 1 {
                        let s_idx = usize::from(state.active_slots[0]);
                        let (src, dst) = banks.g_zero_slices_mut(s_idx, node.stage);
                        let (a, b) = src.split_at(half);
                        state.path_pm[s_idx] =
                            D::add_pm(state.path_pm[s_idx], $r0z_fg(tok, a, b, dst));
                    } else {
                        let mut src_offs = [0usize; 16];
                        let mut dst_offs = [0usize; 16];
                        let mut costs = [D::ZERO_PM; 16];
                        for chunk in state.active_slots.chunks(16) {
                            let cnt = chunk.len();
                            let (src_stage, dst_stage) = banks.prepare_f_batch(
                                node.stage,
                                chunk,
                                &mut src_offs[..cnt],
                                &mut dst_offs[..cnt],
                            );
                            $r0z_fg_batch(
                                tok,
                                src_stage,
                                dst_stage,
                                &src_offs[..cnt],
                                &dst_offs[..cnt],
                                half,
                                &mut costs[..cnt],
                            );
                            for (&slot, &cost) in chunk.iter().zip(&costs[..cnt]) {
                                let s_idx = usize::from(slot);
                                state.path_pm[s_idx] = D::add_pm(state.path_pm[s_idx], cost);
                            }
                        }
                    }
                    decode_fast_finite(tok, tree, right, banks, state)?;
                    for &slot in &state.active_slots {
                        banks.combine_zero_left_to_parent(usize::from(slot), node.stage, node.side);
                    }
                    return Ok(());
                }

                if state.active_slots.len() == 1 {
                    let (src, dst) = banks
                        .alpha_parent_and_child_mut(usize::from(state.active_slots[0]), node.stage);
                    let (a, b) = src.split_at(half);
                    $f_op(tok, a, b, dst);
                } else {
                    let mut src_offs = [0usize; 16];
                    let mut dst_offs = [0usize; 16];
                    for chunk in state.active_slots.chunks(16) {
                        let cnt = chunk.len();
                        let (src_stage, dst_stage) = banks.prepare_f_batch(
                            node.stage,
                            chunk,
                            &mut src_offs[..cnt],
                            &mut dst_offs[..cnt],
                        );
                        $f_batch(
                            tok,
                            src_stage,
                            dst_stage,
                            &src_offs[..cnt],
                            &dst_offs[..cnt],
                            half,
                        );
                    }
                }

                let left = NodeSlice {
                    node_id: left_id,
                    stage: child_stage,
                    offset: node.offset,
                    size: half,
                    side: ChildSide::Left,
                    needs_u_update: left_compiled.needs_u_update(),
                };
                decode_fast_finite(tok, tree, left, banks, state)?;

                let zero_left = left_compiled.is_all_zero_beta();
                let rep_zero_left =
                    left_compiled.kind == NodeKind::Rep && left_compiled.is_zero_rep_beta0();
                if zero_left {
                    if state.active_slots.len() == 1 {
                        let (src, dst) =
                            banks.g_zero_slices_mut(usize::from(state.active_slots[0]), node.stage);
                        let (a, b) = src.split_at(half);
                        $g_zero(tok, a, b, dst);
                    } else {
                        let mut src_offs = [0usize; 16];
                        let mut dst_offs = [0usize; 16];
                        for chunk in state.active_slots.chunks(16) {
                            let cnt = chunk.len();
                            let (src_stage, dst_stage) = banks.prepare_f_batch(
                                node.stage,
                                chunk,
                                &mut src_offs[..cnt],
                                &mut dst_offs[..cnt],
                            );
                            $g_zero_batch(
                                tok,
                                src_stage,
                                dst_stage,
                                &src_offs[..cnt],
                                &dst_offs[..cnt],
                                half,
                            );
                        }
                    }
                } else if rep_zero_left {
                    let mut src_offs = [0usize; 16];
                    let mut beta_offs = [0usize; 16];
                    let mut dst_offs = [0usize; 16];
                    for chunk in state.active_slots.chunks(16) {
                        let cnt = chunk.len();
                        let (src_stage, beta_stage, dst_stage) = banks.prepare_g_batch(
                            node.stage,
                            chunk,
                            &mut src_offs[..cnt],
                            &mut beta_offs[..cnt],
                            &mut dst_offs[..cnt],
                        );
                        $g_rep_zero_batch(
                            tok,
                            src_stage,
                            beta_stage,
                            dst_stage,
                            &src_offs[..cnt],
                            &beta_offs[..cnt],
                            &dst_offs[..cnt],
                            half,
                        );
                    }
                } else if state.active_slots.len() == 1 {
                    let (src, beta_left, dst) =
                        banks.g_slices_mut(usize::from(state.active_slots[0]), node.stage);
                    let (a, b) = src.split_at(half);
                    $g_fin(tok, a, b, beta_left, dst);
                } else {
                    let mut src_offs = [0usize; 16];
                    let mut beta_offs = [0usize; 16];
                    let mut dst_offs = [0usize; 16];
                    for chunk in state.active_slots.chunks(16) {
                        let cnt = chunk.len();
                        let (src_stage, beta_stage, dst_stage) = banks.prepare_g_batch(
                            node.stage,
                            chunk,
                            &mut src_offs[..cnt],
                            &mut beta_offs[..cnt],
                            &mut dst_offs[..cnt],
                        );
                        $g_batch(
                            tok,
                            src_stage,
                            beta_stage,
                            dst_stage,
                            &src_offs[..cnt],
                            &beta_offs[..cnt],
                            &dst_offs[..cnt],
                            half,
                        );
                    }
                }

                decode_fast_finite(tok, tree, right, banks, state)?;
                if zero_left {
                    for &slot in &state.active_slots {
                        banks.combine_zero_left_to_parent(usize::from(slot), node.stage, node.side);
                    }
                } else {
                    for &slot in &state.active_slots {
                        banks.combine_to_parent(usize::from(slot), node.stage, node.side);
                    }
                }
                Ok(())
            }

            fn decode_node(
                tok: $tok,
                ctx: DecodeCtx<'_>,
                node: NodeSlice,
                banks: &mut LazyBanks<'_, Elem>,
                state: &mut PathState<Pm>,
            ) -> Result<(), Error> {
                if node.stage == 0 {
                    return decode_leaf::<D>(ctx, node, banks, state);
                }
                let compiled = ctx.tree.node(node.node_id);
                if D::SUPPORTS_FAST
                    && ctx.traversal == Traversal::Fast
                    && compiled.kind != NodeKind::Internal
                {
                    if matches!(compiled.kind, NodeKind::Rate0 | NodeKind::Rep)
                        && try_fast_node::<D>(ctx, node, compiled.kind, banks, state)
                    {
                        return Ok(());
                    }
                    return decode_internal(
                        tok,
                        DecodeCtx {
                            traversal: Traversal::Canonical,
                            ..ctx
                        },
                        node,
                        banks,
                        state,
                    );
                }
                decode_internal(tok, ctx, node, banks, state)
            }

            fn decode_internal(
                tok: $tok,
                ctx: DecodeCtx<'_>,
                node: NodeSlice,
                banks: &mut LazyBanks<'_, Elem>,
                state: &mut PathState<Pm>,
            ) -> Result<(), Error> {
                let half = node.size >> 1;
                let child_stage = node.stage - 1;
                let left_id = node.node_id * 2;
                let left_compiled = ctx.tree.node(left_id);

                for &slot in &state.active_slots {
                    let (src, dst) =
                        banks.alpha_parent_and_child_mut(usize::from(slot), node.stage);
                    let (a, b) = src.split_at(half);
                    $f_op(tok, a, b, dst);
                }
                let left = NodeSlice {
                    node_id: left_id,
                    stage: child_stage,
                    offset: node.offset,
                    size: half,
                    side: ChildSide::Left,
                    needs_u_update: left_compiled.needs_u_update(),
                };
                decode_node(tok, ctx, left, banks, state)?;

                let zero_left =
                    D::SUPPORTS_FAST && !ctx.has_sentinels && left_compiled.is_all_zero_beta();
                if !ctx.has_sentinels && D::SUPPORTS_FAST {
                    if zero_left {
                        for &slot in &state.active_slots {
                            let (src, dst) = banks.g_zero_slices_mut(usize::from(slot), node.stage);
                            let (a, b) = src.split_at(half);
                            $g_zero(tok, a, b, dst);
                        }
                    } else {
                        for &slot in &state.active_slots {
                            let (src, beta_left, dst) =
                                banks.g_slices_mut(usize::from(slot), node.stage);
                            let (a, b) = src.split_at(half);
                            $g_fin(tok, a, b, beta_left, dst);
                        }
                    }
                } else {
                    let mut alive = 0usize;
                    let prev_active = state.active_slots.len();
                    for i in 0..prev_active {
                        let slot = state.active_slots[i];
                        let s_idx = usize::from(slot);
                        let (src, beta_left, dst) = banks.g_slices_mut(s_idx, node.stage);
                        let (a, b) = src.split_at(half);
                        let ok = if ctx.has_sentinels || !D::SUPPORTS_FAST {
                            ($g_sent)(tok, a, b, beta_left, dst).is_ok()
                        } else {
                            $g_fin(tok, a, b, beta_left, dst);
                            true
                        };
                        if ok {
                            state.m62.parents[alive] = slot;
                            alive += 1;
                        } else {
                            banks.kill_path(s_idx);
                            state.free_slots.push(slot);
                        }
                    }
                    if alive == 0 {
                        return Err(Error::EmptySupport {
                            bit: node.offset + half,
                        });
                    }
                    if alive < prev_active {
                        state.active_slots.clear();
                        state
                            .active_slots
                            .extend_from_slice(&state.m62.parents[..alive]);
                        state.fork.lex_order.clear();
                        state.fork.lex_order.extend(0..alive);
                        state.fork.lex_order.sort_unstable_by(|&a, &b| {
                            let sa = usize::from(state.active_slots[a]);
                            let sb = usize::from(state.active_slots[b]);
                            state.path_lex_rank[sa].cmp(&state.path_lex_rank[sb])
                        });
                        for (dense_rank, &idx) in state.fork.lex_order[..alive].iter().enumerate() {
                            let s_idx = usize::from(state.active_slots[idx]);
                            state.path_lex_rank[s_idx] =
                                u16::try_from(dense_rank).expect("list_size <= 65535");
                        }
                    }
                }

                let right_id = node.node_id * 2 + 1;
                let right = NodeSlice {
                    node_id: right_id,
                    stage: child_stage,
                    offset: node.offset + half,
                    size: half,
                    side: ChildSide::Right,
                    needs_u_update: ctx.tree.node(right_id).needs_u_update(),
                };
                decode_node(tok, ctx, right, banks, state)?;
                if zero_left {
                    for &slot in &state.active_slots {
                        banks.combine_zero_left_to_parent(usize::from(slot), node.stage, node.side);
                    }
                } else {
                    for &slot in &state.active_slots {
                        banks.combine_to_parent(usize::from(slot), node.stage, node.side);
                    }
                }
                Ok(())
            }

            pub(super) fn run_typed(
                tok: $tok,
                ctx: DecodeCtx<'_>,
                typed: &mut TypedWorkspace<Elem, Pm>,
                final_u: &mut [u8],
                final_x: &mut [u8],
                final_metrics: &mut [PathMetric],
            ) -> Result<usize, Error> {
                typed.lazy.reset();
                typed.state.reset(D::ZERO_PM);
                let mut banks = typed.lazy.banks_mut();
                let n = ctx.tree.len();
                let root = NodeSlice {
                    node_id: 1,
                    stage: ctx.tree.stages() as usize,
                    offset: 0,
                    size: n,
                    side: ChildSide::Root,
                    needs_u_update: ctx.tree.node(1).needs_u_update(),
                };
                if D::SUPPORTS_FAST && ctx.traversal == Traversal::Fast && !ctx.has_sentinels {
                    decode_fast_finite(tok, ctx.tree, root, &mut banks, &mut typed.state)?;
                } else {
                    decode_node(tok, ctx, root, &mut banks, &mut typed.state)?;
                }
                Ok(finalize_candidates::<D>(
                    n,
                    &banks,
                    &mut typed.state,
                    final_u,
                    final_x,
                    final_metrics,
                ))
            }
        }
    };
}

macro_rules! def_scl_tier {
    ($mod_name:ident, $ops:path, $tok:ty) => {
        mod $mod_name {
            use super::*;
            use $ops as ops;

            def_scl_dialect_fns!(
                i16_ms,
                I16MinSum,
                ops::f_min_sum_i16,
                ops::f_min_sum_i16_batch,
                ops::g_i16_finite,
                ops::g_i16_finite_batch,
                ops::g_zero_i16_finite,
                ops::g_zero_i16_finite_batch,
                ops::g_rep_zero_i16_finite_batch,
                |_t, a, b, bt, d| g_i16_sentinel(a, b, bt, d),
                ops::rate0_cost_i16_finite,
                ops::rate0_zero_f_cost_and_g_zero_i16,
                ops::rate0_zero_f_and_g_zero_i16_batch,
                ops::rep_costs_i16_finite_batch,
                ops::extract_top_i16_batch,
                $tok
            );
            def_scl_dialect_fns!(
                i32_ms,
                I32MinSum,
                ops::f_min_sum_i32,
                ops::f_min_sum_i32_batch,
                ops::g_i32_finite,
                ops::g_i32_finite_batch,
                ops::g_zero_i32_finite,
                ops::g_zero_i32_finite_batch,
                ops::g_rep_zero_i32_finite_batch,
                |_t, a, b, bt, d| g_i32_sentinel(a, b, bt, d),
                ops::rate0_cost_i32_finite,
                ops::rate0_zero_f_cost_and_g_zero_i32,
                ops::rate0_zero_f_and_g_zero_i32_batch,
                ops::rep_costs_i32_finite_batch,
                ops::extract_top_i32_batch,
                $tok
            );
            def_scl_dialect_fns!(
                f32_ms,
                F32Dialect<false>,
                ops::f_min_sum_f32,
                ops::f_min_sum_f32_batch,
                ops::g_f32_finite,
                ops::g_f32_finite_batch,
                ops::g_zero_f32_finite,
                ops::g_zero_f32_finite_batch,
                ops::g_rep_zero_f32_finite_batch,
                |_t, a, b, bt, d| g_f32_sentinel(a, b, bt, d),
                ops::rate0_cost_f32_finite,
                ops::rate0_zero_f_cost_and_g_zero_f32,
                ops::rate0_zero_f_and_g_zero_f32_batch,
                ops::rep_costs_f32_finite_batch,
                ops::extract_top_f32_batch,
                $tok
            );
            def_scl_dialect_fns!(
                f32_ex,
                F32Dialect<true>,
                ops::f_exact_into,
                ops::f_min_sum_f32_batch,
                ops::g_f32_finite,
                ops::g_f32_finite_batch,
                ops::g_zero_f32_finite,
                ops::g_zero_f32_finite_batch,
                ops::g_rep_zero_f32_finite_batch,
                ops::g_f32_exact,
                ops::rate0_cost_f32_finite,
                ops::rate0_zero_f_cost_and_g_zero_f32,
                ops::rate0_zero_f_and_g_zero_f32_batch,
                ops::rep_costs_f32_finite_batch,
                ops::extract_top_f32_batch,
                $tok
            );

            pub(super) fn run(
                tok: $tok,
                ctx: DecodeCtx<'_>,
                rule: Rule,
                core: &mut WorkspaceCore,
                final_u: &mut [u8],
                final_x: &mut [u8],
                final_metrics: &mut [PathMetric],
            ) -> Result<usize, Error> {
                match core {
                    WorkspaceCore::I16(typed) => {
                        i16_ms::run_typed(tok, ctx, typed, final_u, final_x, final_metrics)
                    }
                    WorkspaceCore::I32(typed) => {
                        i32_ms::run_typed(tok, ctx, typed, final_u, final_x, final_metrics)
                    }
                    WorkspaceCore::F32(typed) => match rule {
                        Rule::MinSum => {
                            f32_ms::run_typed(tok, ctx, typed, final_u, final_x, final_metrics)
                        }
                        Rule::Exact => {
                            f32_ex::run_typed(tok, ctx, typed, final_u, final_x, final_metrics)
                        }
                    },
                }
            }
        }
    };
}

def_scl_tier!(tier_scalar, ops_scalar, ());
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
def_scl_tier!(tier_v1, ops_v1, archmage::X64V1Token);
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
def_scl_tier!(tier_v2, ops_v2, archmage::X64V2Token);
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
def_scl_tier!(tier_v3, ops_v3, archmage::X64V3Token);
#[cfg(all(feature = "simd512", target_arch = "x86_64"))]
def_scl_tier!(tier_v4, ops_v4, archmage::X64V4Token);

#[cfg(all(feature = "simd512", target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
fn scl_frame_v4(
    tok: archmage::X64V4Token,
    ctx: DecodeCtx<'_>,
    rule: Rule,
    core: &mut WorkspaceCore,
    final_u: &mut [u8],
    final_x: &mut [u8],
    final_metrics: &mut [PathMetric],
) -> Result<usize, Error> {
    tier_v4::run(tok, ctx, rule, core, final_u, final_x, final_metrics)
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
fn scl_frame_v3(
    tok: archmage::X64V3Token,
    ctx: DecodeCtx<'_>,
    rule: Rule,
    core: &mut WorkspaceCore,
    final_u: &mut [u8],
    final_x: &mut [u8],
    final_metrics: &mut [PathMetric],
) -> Result<usize, Error> {
    tier_v3::run(tok, ctx, rule, core, final_u, final_x, final_metrics)
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
fn scl_frame_v2(
    tok: archmage::X64V2Token,
    ctx: DecodeCtx<'_>,
    rule: Rule,
    core: &mut WorkspaceCore,
    final_u: &mut [u8],
    final_x: &mut [u8],
    final_metrics: &mut [PathMetric],
) -> Result<usize, Error> {
    tier_v2::run(tok, ctx, rule, core, final_u, final_x, final_metrics)
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
fn scl_frame_v1(
    tok: archmage::X64V1Token,
    ctx: DecodeCtx<'_>,
    rule: Rule,
    core: &mut WorkspaceCore,
    final_u: &mut [u8],
    final_x: &mut [u8],
    final_metrics: &mut [PathMetric],
) -> Result<usize, Error> {
    tier_v1::run(tok, ctx, rule, core, final_u, final_x, final_metrics)
}

/// Execute full list decoding into `workspace`, leaving `workspace.valid_candidates == 0` on error.
pub(crate) fn run_scl<L: Llr>(
    tree: &PolarTree,
    rule: Rule,
    traversal: Traversal,
    channel: &[L],
    workspace: &mut SclWorkspace<L>,
) -> Result<usize, Error> {
    workspace.valid_candidates = 0;
    let has_sentinels = match &mut workspace.core {
        WorkspaceCore::I16(typed) => ingest_i16(channel, &mut typed.lazy.root_alpha),
        WorkspaceCore::I32(typed) => ingest_i32(channel, &mut typed.lazy.root_alpha),
        WorkspaceCore::F32(typed) => ingest_f32(channel, &mut typed.lazy.root_alpha),
    };
    let ctx = DecodeCtx {
        tree,
        traversal,
        has_sentinels,
    };

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    let surviving = match x86_token() {
        #[cfg(feature = "simd512")]
        X86Token::V4(t) => scl_frame_v4(
            t,
            ctx,
            rule,
            &mut workspace.core,
            &mut workspace.final_u,
            &mut workspace.final_x,
            &mut workspace.final_metrics,
        )?,
        X86Token::V3(t) => scl_frame_v3(
            t,
            ctx,
            rule,
            &mut workspace.core,
            &mut workspace.final_u,
            &mut workspace.final_x,
            &mut workspace.final_metrics,
        )?,
        X86Token::V2(t) => scl_frame_v2(
            t,
            ctx,
            rule,
            &mut workspace.core,
            &mut workspace.final_u,
            &mut workspace.final_x,
            &mut workspace.final_metrics,
        )?,
        X86Token::V1(t) => scl_frame_v1(
            t,
            ctx,
            rule,
            &mut workspace.core,
            &mut workspace.final_u,
            &mut workspace.final_x,
            &mut workspace.final_metrics,
        )?,
        X86Token::Scalar => tier_scalar::run(
            (),
            ctx,
            rule,
            &mut workspace.core,
            &mut workspace.final_u,
            &mut workspace.final_x,
            &mut workspace.final_metrics,
        )?,
    };

    #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
    let surviving = tier_scalar::run(
        (),
        ctx,
        rule,
        &mut workspace.core,
        &mut workspace.final_u,
        &mut workspace.final_x,
        &mut workspace.final_metrics,
    )?;

    workspace.valid_candidates = surviving;
    Ok(surviving)
}
