//! Shared canonical SCL execution core, numerical dialects, and M6.2 lifecycle helpers.

use crate::arith::{I32_NEG_INF, I32_POS_INF, ingest_f32, ingest_i32};
use crate::kernel::{
    extract_top_f32_batch, extract_top_i32_batch, f_exact_into, f_min_sum_f32, f_min_sum_f32_batch,
    f_min_sum_i32, f_min_sum_i32_batch, g_f32_exact, g_f32_finite, g_f32_finite_batch,
    g_f32_sentinel, g_i32_finite, g_i32_finite_batch, g_i32_sentinel, g_rep_zero_f32_finite_batch,
    g_rep_zero_i32_finite_batch, g_zero_f32_finite, g_zero_f32_finite_batch, g_zero_i32_finite,
    g_zero_i32_finite_batch, rate0_cost_f32_finite, rate0_cost_i32_finite,
    rate0_zero_f_and_g_zero_f32_batch, rate0_zero_f_and_g_zero_i32_batch,
    rate0_zero_f_cost_and_g_zero_f32, rate0_zero_f_cost_and_g_zero_i32, rep_costs_f32_finite_batch,
    rep_costs_i32_finite_batch,
};
use crate::math::softplus_neg_f64;
use crate::scl::fast_nodes::{run_fast_list, try_fast_node, try_rate0_finite, try_rep_finite};
use crate::scl::lazy::{ChildSide, LazyBanks};
use crate::scl::workspace::{ForkItem, PathState, SclWorkspace, TypedWorkspace, WorkspaceCore};
use crate::tree::{LeafKind, NodeKind, PolarTree, polar_transform_validated};
use crate::{Error, PathMetric, Rule, Traversal};
use core::cmp::Ordering;
use softmetric::llr::Llr;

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

/// Internal numerical dialect parameterizing LLR width and update rule.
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

    fn f_op(a: &[Self::Elem], b: &[Self::Elem], dst: &mut [Self::Elem]);
    fn f_batch(
        src_stage: &[Self::Elem],
        dst_stage: &mut [Self::Elem],
        src_offs: &[usize],
        dst_offs: &[usize],
        len: usize,
    );
    fn g_finite_op(a: &[Self::Elem], b: &[Self::Elem], bits: &[u8], dst: &mut [Self::Elem]);
    fn g_batch(
        src_stage: &[Self::Elem],
        beta_stage: &[u8],
        dst_stage: &mut [Self::Elem],
        src_offs: &[usize],
        beta_offs: &[usize],
        dst_offs: &[usize],
        len: usize,
    );
    fn g_zero_op(a: &[Self::Elem], b: &[Self::Elem], dst: &mut [Self::Elem]);
    fn g_zero_batch(
        src_stage: &[Self::Elem],
        dst_stage: &mut [Self::Elem],
        src_offs: &[usize],
        dst_offs: &[usize],
        len: usize,
    );
    fn g_rep_zero_batch(
        src_stage: &[Self::Elem],
        beta_stage: &[u8],
        dst_stage: &mut [Self::Elem],
        src_offs: &[usize],
        beta_offs: &[usize],
        dst_offs: &[usize],
        len: usize,
    );
    fn g_op(
        a: &[Self::Elem],
        b: &[Self::Elem],
        bits: &[u8],
        dst: &mut [Self::Elem],
        has_sentinels: bool,
    ) -> Result<(), usize>;
    fn rate0_zero_f_and_g_zero(
        a: &[Self::Elem],
        b: &[Self::Elem],
        g_dst: &mut [Self::Elem],
    ) -> Self::Pm;
    fn rate0_zero_f_and_g_zero_batch(
        src_stage: &[Self::Elem],
        dst_stage: &mut [Self::Elem],
        src_offs: &[usize],
        dst_offs: &[usize],
        len: usize,
        costs_out: &mut [Self::Pm],
    );

    fn leaf_delta(v: Self::Elem, bit: u8) -> Option<Self::Pm>;
    fn leaf_delta_finite(v: Self::Elem, bit: u8) -> Self::Pm;
    fn hard_bit(v: Self::Elem) -> u8;
    fn mag(v: Self::Elem) -> Self::Pm;
    fn mag_key_u32(v: Self::Elem) -> u32;
    fn pm_from_mag_key(key: u32) -> Self::Pm;
    fn is_pos_inf(v: Self::Elem) -> bool;
    fn is_neg_inf(v: Self::Elem) -> bool;
    fn rate0_cost_finite(llrs: &[Self::Elem], beta: &[u8]) -> Self::Pm;
    fn rep_costs_batch(
        src_stage: &[Self::Elem],
        src_offs: &[usize],
        beta0: Option<&[u8]>,
        len: usize,
        costs_out: &mut [(Self::Pm, Self::Pm)],
    );
    fn extract_top_batch(
        src_stage: &[Self::Elem],
        src_offs: &[usize],
        m: usize,
        r: usize,
        hard_buf: &mut [u8],
        hard_parity_out: &mut [u8],
        mags_out: &mut [(Self::Pm, u32)],
    );
    fn cmp_mag_idx(a: &(Self::Pm, u32), b: &(Self::Pm, u32)) -> Ordering;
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
    fn f_op(a: &[i32], b: &[i32], dst: &mut [i32]) {
        f_min_sum_i32(a, b, dst);
    }

    #[inline]
    fn f_batch(
        src_stage: &[i32],
        dst_stage: &mut [i32],
        src_offs: &[usize],
        dst_offs: &[usize],
        len: usize,
    ) {
        f_min_sum_i32_batch(src_stage, dst_stage, src_offs, dst_offs, len);
    }

    #[inline]
    fn g_finite_op(a: &[i32], b: &[i32], bits: &[u8], dst: &mut [i32]) {
        g_i32_finite(a, b, bits, dst);
    }

    #[inline]
    fn g_batch(
        src_stage: &[i32],
        beta_stage: &[u8],
        dst_stage: &mut [i32],
        src_offs: &[usize],
        beta_offs: &[usize],
        dst_offs: &[usize],
        len: usize,
    ) {
        g_i32_finite_batch(
            src_stage, beta_stage, dst_stage, src_offs, beta_offs, dst_offs, len,
        );
    }

    #[inline]
    fn g_zero_op(a: &[i32], b: &[i32], dst: &mut [i32]) {
        g_zero_i32_finite(a, b, dst);
    }

    #[inline]
    fn g_zero_batch(
        src_stage: &[i32],
        dst_stage: &mut [i32],
        src_offs: &[usize],
        dst_offs: &[usize],
        len: usize,
    ) {
        g_zero_i32_finite_batch(src_stage, dst_stage, src_offs, dst_offs, len);
    }

    #[inline]
    fn g_rep_zero_batch(
        src_stage: &[i32],
        beta_stage: &[u8],
        dst_stage: &mut [i32],
        src_offs: &[usize],
        beta_offs: &[usize],
        dst_offs: &[usize],
        len: usize,
    ) {
        g_rep_zero_i32_finite_batch(
            src_stage, beta_stage, dst_stage, src_offs, beta_offs, dst_offs, len,
        );
    }

    #[inline]
    fn g_op(
        a: &[i32],
        b: &[i32],
        bits: &[u8],
        dst: &mut [i32],
        has_sentinels: bool,
    ) -> Result<(), usize> {
        if has_sentinels {
            g_i32_sentinel(a, b, bits, dst)
        } else {
            g_i32_finite(a, b, bits, dst);
            Ok(())
        }
    }

    #[inline]
    fn rate0_zero_f_and_g_zero(a: &[i32], b: &[i32], g_dst: &mut [i32]) -> u64 {
        rate0_zero_f_cost_and_g_zero_i32(a, b, g_dst)
    }

    #[inline]
    fn rate0_zero_f_and_g_zero_batch(
        src_stage: &[i32],
        dst_stage: &mut [i32],
        src_offs: &[usize],
        dst_offs: &[usize],
        len: usize,
        costs_out: &mut [u64],
    ) {
        rate0_zero_f_and_g_zero_i32_batch(src_stage, dst_stage, src_offs, dst_offs, len, costs_out);
    }

    #[inline]
    fn leaf_delta(v: i32, bit: u8) -> Option<u64> {
        if v == I32_POS_INF {
            if bit == 0 { Some(0) } else { None }
        } else if v == I32_NEG_INF {
            if bit == 1 { Some(0) } else { None }
        } else {
            Some(Self::leaf_delta_finite(v, bit))
        }
    }

    #[inline]
    fn leaf_delta_finite(v: i32, bit: u8) -> u64 {
        let hard = u8::from(v < 0);
        if bit == hard {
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
    fn rate0_cost_finite(llrs: &[i32], beta: &[u8]) -> u64 {
        rate0_cost_i32_finite(llrs, beta)
    }

    #[inline]
    fn rep_costs_batch(
        src_stage: &[i32],
        src_offs: &[usize],
        beta0: Option<&[u8]>,
        len: usize,
        costs_out: &mut [(u64, u64)],
    ) {
        rep_costs_i32_finite_batch(src_stage, src_offs, beta0, len, costs_out);
    }

    #[inline]
    fn extract_top_batch(
        src_stage: &[i32],
        src_offs: &[usize],
        m: usize,
        r: usize,
        hard_buf: &mut [u8],
        hard_parity_out: &mut [u8],
        mags_out: &mut [(u64, u32)],
    ) {
        extract_top_i32_batch(
            src_stage,
            src_offs,
            m,
            r,
            hard_buf,
            hard_parity_out,
            mags_out,
        );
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
    fn f_op(a: &[f32], b: &[f32], dst: &mut [f32]) {
        if EXACT {
            f_exact_into(a, b, dst);
        } else {
            f_min_sum_f32(a, b, dst);
        }
    }

    #[inline]
    fn f_batch(
        src_stage: &[f32],
        dst_stage: &mut [f32],
        src_offs: &[usize],
        dst_offs: &[usize],
        len: usize,
    ) {
        debug_assert!(!EXACT);
        f_min_sum_f32_batch(src_stage, dst_stage, src_offs, dst_offs, len);
    }

    #[inline]
    fn g_finite_op(a: &[f32], b: &[f32], bits: &[u8], dst: &mut [f32]) {
        g_f32_finite(a, b, bits, dst);
    }

    #[inline]
    fn g_batch(
        src_stage: &[f32],
        beta_stage: &[u8],
        dst_stage: &mut [f32],
        src_offs: &[usize],
        beta_offs: &[usize],
        dst_offs: &[usize],
        len: usize,
    ) {
        g_f32_finite_batch(
            src_stage, beta_stage, dst_stage, src_offs, beta_offs, dst_offs, len,
        );
    }

    #[inline]
    fn g_zero_op(a: &[f32], b: &[f32], dst: &mut [f32]) {
        g_zero_f32_finite(a, b, dst);
    }

    #[inline]
    fn g_zero_batch(
        src_stage: &[f32],
        dst_stage: &mut [f32],
        src_offs: &[usize],
        dst_offs: &[usize],
        len: usize,
    ) {
        g_zero_f32_finite_batch(src_stage, dst_stage, src_offs, dst_offs, len);
    }

    #[inline]
    fn g_rep_zero_batch(
        src_stage: &[f32],
        beta_stage: &[u8],
        dst_stage: &mut [f32],
        src_offs: &[usize],
        beta_offs: &[usize],
        dst_offs: &[usize],
        len: usize,
    ) {
        g_rep_zero_f32_finite_batch(
            src_stage, beta_stage, dst_stage, src_offs, beta_offs, dst_offs, len,
        );
    }

    #[inline]
    fn g_op(
        a: &[f32],
        b: &[f32],
        bits: &[u8],
        dst: &mut [f32],
        has_sentinels: bool,
    ) -> Result<(), usize> {
        if EXACT {
            g_f32_exact(a, b, bits, dst)
        } else if has_sentinels {
            g_f32_sentinel(a, b, bits, dst)
        } else {
            g_f32_finite(a, b, bits, dst);
            Ok(())
        }
    }

    #[inline]
    fn rate0_zero_f_and_g_zero(a: &[f32], b: &[f32], g_dst: &mut [f32]) -> f64 {
        rate0_zero_f_cost_and_g_zero_f32(a, b, g_dst)
    }

    #[inline]
    fn rate0_zero_f_and_g_zero_batch(
        src_stage: &[f32],
        dst_stage: &mut [f32],
        src_offs: &[usize],
        dst_offs: &[usize],
        len: usize,
        costs_out: &mut [f64],
    ) {
        debug_assert!(!EXACT);
        rate0_zero_f_and_g_zero_f32_batch(src_stage, dst_stage, src_offs, dst_offs, len, costs_out);
    }

    #[inline]
    fn leaf_delta(v: f32, bit: u8) -> Option<f64> {
        if v.is_infinite() {
            let forced = u8::from(v.is_sign_negative());
            if bit == forced { Some(0.0) } else { None }
        } else {
            Some(Self::leaf_delta_finite(v, bit))
        }
    }

    #[inline]
    fn leaf_delta_finite(v: f32, bit: u8) -> f64 {
        let abs_v = f64::from(v.abs());
        let hard = u8::from(v < 0.0);
        let d = if bit == hard { 0.0 } else { abs_v };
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
    fn rate0_cost_finite(llrs: &[f32], beta: &[u8]) -> f64 {
        rate0_cost_f32_finite(llrs, beta)
    }

    #[inline]
    fn rep_costs_batch(
        src_stage: &[f32],
        src_offs: &[usize],
        beta0: Option<&[u8]>,
        len: usize,
        costs_out: &mut [(f64, f64)],
    ) {
        debug_assert!(!EXACT);
        rep_costs_f32_finite_batch(src_stage, src_offs, beta0, len, costs_out);
    }

    #[inline]
    fn extract_top_batch(
        src_stage: &[f32],
        src_offs: &[usize],
        m: usize,
        r: usize,
        hard_buf: &mut [u8],
        hard_parity_out: &mut [u8],
        mags_out: &mut [(f64, u32)],
    ) {
        debug_assert!(!EXACT);
        extract_top_f32_batch(
            src_stage,
            src_offs,
            m,
            r,
            hard_buf,
            hard_parity_out,
            mags_out,
        );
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

/// Execute full list decoding into `workspace`, leaving `workspace.valid_candidates == 0` on error.
pub(crate) fn run_scl<L: Llr>(
    tree: &PolarTree,
    rule: Rule,
    traversal: Traversal,
    channel: &[L],
    workspace: &mut SclWorkspace<L>,
) -> Result<usize, Error> {
    workspace.valid_candidates = 0;
    let surviving = match &mut workspace.core {
        WorkspaceCore::I32(typed) => {
            let has_sentinels = ingest_i32(channel, &mut typed.lazy.root_alpha);
            let ctx = DecodeCtx {
                tree,
                traversal,
                has_sentinels,
            };
            run_typed::<I32MinSum>(
                ctx,
                typed,
                &mut workspace.final_u,
                &mut workspace.final_x,
                &mut workspace.final_metrics,
            )?
        }
        WorkspaceCore::F32(typed) => {
            let has_sentinels = ingest_f32(channel, &mut typed.lazy.root_alpha);
            let ctx = DecodeCtx {
                tree,
                traversal,
                has_sentinels,
            };
            match rule {
                Rule::MinSum => run_typed::<F32Dialect<false>>(
                    ctx,
                    typed,
                    &mut workspace.final_u,
                    &mut workspace.final_x,
                    &mut workspace.final_metrics,
                )?,
                Rule::Exact => run_typed::<F32Dialect<true>>(
                    ctx,
                    typed,
                    &mut workspace.final_u,
                    &mut workspace.final_x,
                    &mut workspace.final_metrics,
                )?,
            }
        }
    };
    workspace.valid_candidates = surviving;
    Ok(surviving)
}

fn run_typed<D: SclDialect>(
    ctx: DecodeCtx<'_>,
    typed: &mut TypedWorkspace<D::Elem, D::Pm>,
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
        decode_fast_finite::<D>(ctx.tree, root, &mut banks, &mut typed.state)?;
    } else {
        decode_node::<D>(ctx, root, &mut banks, &mut typed.state)?;
    }

    let state = &mut typed.state;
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
    Ok(surviving)
}

fn decode_fast_finite<D: SclDialect>(
    tree: &PolarTree,
    node: NodeSlice,
    banks: &mut LazyBanks<'_, D::Elem>,
    state: &mut PathState<D::Pm>,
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
            try_rate0_finite::<D>(tree, node, compiled, banks, state);
            return Ok(());
        }
        NodeKind::Rep => {
            try_rep_finite::<D>(tree, node, compiled, banks, state);
            return Ok(());
        }
        NodeKind::Rate1 => {
            if node.size >= 2 && run_fast_list::<D>(node, None, banks, state) {
                return Ok(());
            }
            return decode_internal::<D>(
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
            if node.size >= 4 && run_fast_list::<D>(node, Some(parity), banks, state) {
                return Ok(());
            }
            return decode_internal::<D>(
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
        NodeKind::Internal => {}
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
            let cost = D::rate0_zero_f_and_g_zero(a, b, dst);
            state.path_pm[s_idx] = D::add_pm(state.path_pm[s_idx], cost);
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
                D::rate0_zero_f_and_g_zero_batch(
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

        decode_fast_finite::<D>(tree, right, banks, state)?;
        for &slot in &state.active_slots {
            banks.combine_zero_left_to_parent(usize::from(slot), node.stage, node.side);
        }
        return Ok(());
    }

    if state.active_slots.len() == 1 {
        let (src, dst) =
            banks.alpha_parent_and_child_mut(usize::from(state.active_slots[0]), node.stage);
        let (a, b) = src.split_at(half);
        D::f_op(a, b, dst);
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
            D::f_batch(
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
    decode_fast_finite::<D>(tree, left, banks, state)?;

    let zero_left = left_compiled.is_all_zero_beta();
    let rep_zero_left = left_compiled.kind == NodeKind::Rep && left_compiled.is_zero_rep_beta0();

    if zero_left {
        if state.active_slots.len() == 1 {
            let (src, dst) =
                banks.g_zero_slices_mut(usize::from(state.active_slots[0]), node.stage);
            let (a, b) = src.split_at(half);
            D::g_zero_op(a, b, dst);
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
                D::g_zero_batch(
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
            D::g_rep_zero_batch(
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
        D::g_finite_op(a, b, beta_left, dst);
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
            D::g_batch(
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

    decode_fast_finite::<D>(tree, right, banks, state)?;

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

fn decode_node<D: SclDialect>(
    ctx: DecodeCtx<'_>,
    node: NodeSlice,
    banks: &mut LazyBanks<'_, D::Elem>,
    state: &mut PathState<D::Pm>,
) -> Result<(), Error> {
    if node.stage == 0 {
        return decode_leaf::<D>(ctx, node, banks, state);
    }

    let compiled = ctx.tree.node(node.node_id);
    if D::SUPPORTS_FAST && ctx.traversal == Traversal::Fast && compiled.kind != NodeKind::Internal {
        if try_fast_node::<D>(ctx, node, compiled.kind, banks, state) {
            return Ok(());
        }
        return decode_internal::<D>(
            DecodeCtx {
                traversal: Traversal::Canonical,
                ..ctx
            },
            node,
            banks,
            state,
        );
    }

    decode_internal::<D>(ctx, node, banks, state)
}

fn decode_internal<D: SclDialect>(
    ctx: DecodeCtx<'_>,
    node: NodeSlice,
    banks: &mut LazyBanks<'_, D::Elem>,
    state: &mut PathState<D::Pm>,
) -> Result<(), Error> {
    let half = node.size >> 1;
    let child_stage = node.stage - 1;
    let left_id = node.node_id * 2;
    let left_compiled = ctx.tree.node(left_id);

    for &slot in &state.active_slots {
        let (src, dst) = banks.alpha_parent_and_child_mut(usize::from(slot), node.stage);
        let (a, b) = src.split_at(half);
        D::f_op(a, b, dst);
    }

    let left = NodeSlice {
        node_id: left_id,
        stage: child_stage,
        offset: node.offset,
        size: half,
        side: ChildSide::Left,
        needs_u_update: left_compiled.needs_u_update(),
    };
    decode_node::<D>(ctx, left, banks, state)?;

    let zero_left = D::SUPPORTS_FAST && !ctx.has_sentinels && left_compiled.is_all_zero_beta();
    if !ctx.has_sentinels && D::SUPPORTS_FAST {
        if zero_left {
            for &slot in &state.active_slots {
                let (src, dst) = banks.g_zero_slices_mut(usize::from(slot), node.stage);
                let (a, b) = src.split_at(half);
                D::g_zero_op(a, b, dst);
            }
        } else {
            for &slot in &state.active_slots {
                let (src, beta_left, dst) = banks.g_slices_mut(usize::from(slot), node.stage);
                let (a, b) = src.split_at(half);
                D::g_finite_op(a, b, beta_left, dst);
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
            if D::g_op(a, b, beta_left, dst, ctx.has_sentinels).is_ok() {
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
                state.path_lex_rank[s_idx] = u16::try_from(dense_rank).expect("list_size <= 65535");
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
    decode_node::<D>(ctx, right, banks, state)?;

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
                    let delta = D::leaf_delta_finite(llr, val);
                    state.path_pm[s_idx] = D::add_pm(state.path_pm[s_idx], delta);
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
                let start = dep_start as usize;
                let end = start + dep_len as usize;
                let dep_slice = &deps[start..end];
                for &slot in &state.active_slots {
                    let s_idx = usize::from(slot);
                    let mut val = constant;
                    for &dep in dep_slice {
                        val ^= banks.read_u_bit(s_idx, dep as usize);
                    }
                    let llr = banks.read_alpha_scalar(s_idx, 0);
                    let delta = D::leaf_delta_finite(llr, val);
                    state.path_pm[s_idx] = D::add_pm(state.path_pm[s_idx], delta);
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
                let start = dep_start as usize;
                let end = start + dep_len as usize;
                for &dep in &deps[start..end] {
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
