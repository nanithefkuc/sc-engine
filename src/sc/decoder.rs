//! Single-path SC and Fast-SSC decoder configuration and single-frame entry point.

use super::exec;
use super::workspace::ScWorkspace;
use crate::alloc_util::{checked_mul, try_vec_filled};
use crate::arith::LlrKind;
use crate::tree::PolarTree;
use crate::{DecodeReport, Error, Rule, Traversal};
use alloc::vec::Vec;
use softmetric::llr::Llr;

/// Single-path Successive Cancellation (SC and Fast-SSC) decoder bound to a [`PolarTree`].
#[derive(Debug, Clone, Copy)]
pub struct ScDecoder<'t> {
    tree: &'t PolarTree,
    rule: Rule,
    traversal: Traversal,
}

impl<'t> ScDecoder<'t> {
    /// Construct a single-path SC decoder for `tree` using `rule` and `traversal`.
    ///
    /// # Errors
    ///
    /// Currently infallible; returns `Result` for construction symmetry with list decoders.
    #[inline]
    pub const fn new(tree: &'t PolarTree, rule: Rule, traversal: Traversal) -> Result<Self, Error> {
        Ok(Self {
            tree,
            rule,
            traversal,
        })
    }

    /// Compiled polar frozen-bit plan associated with this decoder.
    #[inline]
    #[must_use]
    pub const fn tree(&self) -> &'t PolarTree {
        self.tree
    }

    /// Check-node and path-metric rule used by this decoder.
    #[inline]
    #[must_use]
    pub const fn rule(&self) -> Rule {
        self.rule
    }

    /// Tree traversal strategy used by this decoder.
    #[inline]
    #[must_use]
    pub const fn traversal(&self) -> Traversal {
        self.traversal
    }

    /// Allocate a reusable decoding workspace for channel LLR type `L`.
    ///
    /// The returned workspace may be reused across any [`PolarTree`] with the
    /// same block length `N`, [`Rule`], and channel type `L`.
    ///
    /// # Errors
    ///
    /// - [`Error::UnsupportedRule`] if `rule` is [`Rule::Exact`] and `L` is `i8` or `i16`.
    /// - [`Error::GeometryOverflow`] if widened tree bounds or workspace byte layout overflow.
    /// - [`Error::ReserveFailed`] if fallible workspace allocation fails.
    pub fn workspace<L: Llr>(&self) -> Result<ScWorkspace<L>, Error> {
        let n = self.tree.len();
        let kind = LlrKind::of::<L>();
        if self.rule == Rule::Exact && kind != LlrKind::F32 {
            return Err(Error::UnsupportedRule);
        }
        kind.check_widened_bound(n)?;
        let alpha_len = checked_mul(n, 2)?;
        let (alpha_i16, alpha_i32, alpha_f32) = if kind.fits_i16_internal(n) {
            (try_vec_filled(alpha_len, 0i16)?, Vec::new(), Vec::new())
        } else if kind.is_integer() {
            (Vec::new(), try_vec_filled(alpha_len, 0i32)?, Vec::new())
        } else {
            (Vec::new(), Vec::new(), try_vec_filled(alpha_len, 0.0f32)?)
        };
        let u_buf = try_vec_filled(n, 0u8)?;
        let x_buf = try_vec_filled(n, 0u8)?;
        Ok(ScWorkspace::new(
            n, self.rule, kind, alpha_i16, alpha_i32, alpha_f32, u_buf, x_buf,
        ))
    }

    /// Decode one channel LLR block into `out_u`, updating `workspace`.
    ///
    /// On `Ok(report)`, `out_u` receives `u_hat`, and `workspace.u_hat()` and
    /// `workspace.x_hat()` return `Some(...)`. On [`Error::EmptySupport`],
    /// `out_u` is left untouched and `workspace.u_hat()` / `workspace.x_hat()`
    /// return `None`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EmptySupport`] if hard `±INFINITY` channel observations
    /// conflict with static or causal affine frozen constraints.
    ///
    /// # Panics
    ///
    /// Panics (before modifying `workspace` or `out_u`) if `channel.len()` or
    /// `out_u.len()` differs from `self.tree().len()`, or if `workspace` was
    /// created for a different block length, [`Rule`], or channel LLR type `L`.
    /// Non-canonical `f32` inputs (`NaN`, `-0.0`, magnitudes beyond `±1e6`) are
    /// normalized via `softmetric::llr::Llr::canonicalize`.
    #[track_caller]
    pub fn decode_into<L: Llr>(
        &self,
        channel: &[L],
        workspace: &mut ScWorkspace<L>,
        out_u: &mut [u8],
    ) -> Result<DecodeReport, Error> {
        let n = self.tree.len();
        let kind = LlrKind::of::<L>();
        assert_eq!(
            channel.len(),
            n,
            "ScDecoder::decode_into: channel length {} does not match PolarTree length {n}",
            channel.len()
        );
        assert_eq!(
            out_u.len(),
            n,
            "ScDecoder::decode_into: out_u length {} does not match PolarTree length {n}",
            out_u.len()
        );
        self.validate_workspace(workspace, kind, None);
        self.decode_frame_validated(channel, workspace, out_u)
    }

    #[track_caller]
    pub(crate) fn validate_workspace<L>(
        &self,
        workspace: &ScWorkspace<L>,
        kind: LlrKind,
        frame_index: Option<usize>,
    ) {
        let n = self.tree.len();
        if let Some(idx) = frame_index {
            assert_eq!(
                workspace.len, n,
                "ScDecoder batch: workspace[{idx}] length {} does not match PolarTree length {n}",
                workspace.len
            );
            assert_eq!(
                workspace.rule, self.rule,
                "ScDecoder batch: workspace[{idx}] rule {:?} does not match decoder rule {:?}",
                workspace.rule, self.rule
            );
            assert_eq!(
                workspace.kind, kind,
                "ScDecoder batch: workspace[{idx}] LLR type does not match channel LLR type"
            );
        } else {
            assert_eq!(
                workspace.len, n,
                "ScDecoder::decode_into: workspace length {} does not match PolarTree length {n}",
                workspace.len
            );
            assert_eq!(
                workspace.rule, self.rule,
                "ScDecoder::decode_into: workspace rule {:?} does not match decoder rule {:?}",
                workspace.rule, self.rule
            );
            assert_eq!(
                workspace.kind, kind,
                "ScDecoder::decode_into: workspace LLR type does not match channel LLR type"
            );
        }
    }

    pub(crate) fn decode_frame_validated<L: Llr>(
        &self,
        channel: &[L],
        workspace: &mut ScWorkspace<L>,
        out_u: &mut [u8],
    ) -> Result<DecodeReport, Error> {
        let n = self.tree.len();
        debug_assert_eq!(channel.len(), n);
        debug_assert_eq!(out_u.len(), n);
        debug_assert_eq!(workspace.u_buf.len(), n);
        debug_assert_eq!(workspace.x_buf.len(), n);

        workspace.has_output = false;
        let report = exec::decode_frame(self.tree, self.rule, self.traversal, channel, workspace)?;
        out_u.copy_from_slice(&workspace.u_buf);
        workspace.has_output = true;
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::super::batch::decode_batch_into;
    use super::super::workspace::ScWorkspace;
    use super::ScDecoder;
    use crate::tree::{FrozenSpec, PolarTree, polar_transform_in_place};
    use crate::{DecodeReport, Error, PathMetric, Rule, Traversal};
    use alloc::{vec, vec::Vec};

    fn make_mixed_tree() -> PolarTree {
        // N = 16 containing Rate0(4), Rep(4), Spc(4) with dynamic dep, Rate1(4)
        let spec = [
            FrozenSpec::FrozenZero,
            FrozenSpec::FrozenOne,
            FrozenSpec::FrozenZero,
            FrozenSpec::FrozenZero,
            FrozenSpec::FrozenZero,
            FrozenSpec::FrozenZero,
            FrozenSpec::FrozenZero,
            FrozenSpec::Free,
            FrozenSpec::FrozenOne,
            FrozenSpec::Free,
            FrozenSpec::Free,
            FrozenSpec::Free,
            FrozenSpec::Affine {
                constant: true,
                dependencies: &[7, 9],
            },
            FrozenSpec::Free,
            FrozenSpec::Free,
            FrozenSpec::Free,
        ];
        PolarTree::new(&spec).unwrap()
    }

    fn make_dynamic_after_rate1_tree() -> PolarTree {
        // N = 16: Rate0(4), Rate1(4), Spc(4), [Dynamic, Free, Free, Free]
        let spec = [
            FrozenSpec::FrozenZero,
            FrozenSpec::FrozenOne,
            FrozenSpec::FrozenZero,
            FrozenSpec::FrozenZero,
            FrozenSpec::Free,
            FrozenSpec::Free,
            FrozenSpec::Free,
            FrozenSpec::Free,
            FrozenSpec::FrozenZero,
            FrozenSpec::Free,
            FrozenSpec::Free,
            FrozenSpec::Free,
            FrozenSpec::Affine {
                constant: false,
                dependencies: &[1, 5, 10],
            },
            FrozenSpec::Free,
            FrozenSpec::Free,
            FrozenSpec::Free,
        ];
        PolarTree::new(&spec).unwrap()
    }

    #[test]
    fn canonical_matches_fast_i8_i16_f32_across_edge_cases() {
        let tree_static = PolarTree::new(&[
            FrozenSpec::FrozenZero,
            FrozenSpec::FrozenZero,
            FrozenSpec::FrozenZero,
            FrozenSpec::Free,
            FrozenSpec::FrozenZero,
            FrozenSpec::Free,
            FrozenSpec::Free,
            FrozenSpec::Free,
            FrozenSpec::FrozenOne,
            FrozenSpec::FrozenOne,
            FrozenSpec::FrozenOne,
            FrozenSpec::FrozenZero,
            FrozenSpec::Free,
            FrozenSpec::Free,
            FrozenSpec::Free,
            FrozenSpec::Free,
        ])
        .unwrap();
        let tree_dyn = make_mixed_tree();
        let tree_dyn_rate1 = make_dynamic_after_rate1_tree();

        for tree in [&tree_static, &tree_dyn, &tree_dyn_rate1] {
            // i8 with zeros, ties, and non-trivial signs
            let ch_i8: [i8; 16] = [5, -5, 0, 5, 3, -3, 3, -3, 0, 0, 7, -2, -4, 9, 0, 4];
            let dec_c = ScDecoder::new(tree, Rule::MinSum, Traversal::Canonical).unwrap();
            let dec_f = ScDecoder::new(tree, Rule::MinSum, Traversal::Fast).unwrap();
            let mut ws_c = dec_c.workspace::<i8>().unwrap();
            let mut ws_f = dec_f.workspace::<i8>().unwrap();
            let mut out_c = [0u8; 16];
            let mut out_f = [0u8; 16];
            let rep_c = dec_c.decode_into(&ch_i8, &mut ws_c, &mut out_c).unwrap();
            let rep_f = dec_f.decode_into(&ch_i8, &mut ws_f, &mut out_f).unwrap();
            assert_eq!(out_c, out_f);
            assert_eq!(ws_c.u_hat(), Some(out_c.as_slice()));
            assert_eq!(ws_f.u_hat(), Some(out_f.as_slice()));
            assert_eq!(ws_c.x_hat(), ws_f.x_hat());
            assert_eq!(rep_c, rep_f);

            let mut x_check = out_f;
            polar_transform_in_place(&mut x_check);
            assert_eq!(ws_f.x_hat(), Some(x_check.as_slice()));

            // i16
            let ch_i16: [i16; 16] = [
                100, -100, 0, 50, -300, 300, -300, 300, 10, 10, -20, 40, 0, 80, -80, 120,
            ];
            let mut ws_c16 = dec_c.workspace::<i16>().unwrap();
            let mut ws_f16 = dec_f.workspace::<i16>().unwrap();
            let rep_c16 = dec_c.decode_into(&ch_i16, &mut ws_c16, &mut out_c).unwrap();
            let rep_f16 = dec_f.decode_into(&ch_i16, &mut ws_f16, &mut out_f).unwrap();
            assert_eq!(out_c, out_f);
            assert_eq!(ws_c16.x_hat(), ws_f16.x_hat());
            assert_eq!(rep_c16, rep_f16);

            // f32 finite with ties, zeros, and unique SPC flip
            let ch_f32: [f32; 16] = [
                1.5, -1.5, -0.0, 2.0, -3.0, 3.0, -3.0, 3.0, -1.0, 2.0, -4.0, 5.0, 2.5, -2.5, 1.0,
                5.0,
            ];
            let mut ws_cf = dec_c.workspace::<f32>().unwrap();
            let mut ws_ff = dec_f.workspace::<f32>().unwrap();
            let rep_cf = dec_c.decode_into(&ch_f32, &mut ws_cf, &mut out_c).unwrap();
            let rep_ff = dec_f.decode_into(&ch_f32, &mut ws_ff, &mut out_f).unwrap();
            assert_eq!(out_c, out_f);
            assert_eq!(ws_cf.x_hat(), ws_ff.x_hat());
            assert_eq!(rep_cf.surviving_paths, 1);
            assert_eq!(rep_ff.surviving_paths, 1);
        }

        // Reuse one workspace across different length-16 trees
        let dec_other = ScDecoder::new(&tree_dyn, Rule::MinSum, Traversal::Fast).unwrap();
        let mut shared_ws = dec_other.workspace::<i8>().unwrap();
        let dec_static = ScDecoder::new(&tree_static, Rule::MinSum, Traversal::Fast).unwrap();
        let mut out = [0u8; 16];
        let ch: [i8; 16] = [7; 16];
        assert!(
            dec_static
                .decode_into(&ch, &mut shared_ws, &mut out)
                .is_ok()
        );
        assert!(dec_other.decode_into(&ch, &mut shared_ws, &mut out).is_ok());
    }

    #[test]
    fn spc_unique_flip_and_tie_fallback() {
        // N = 4 SPC(parity=0): [0, F, F, F]
        let tree = PolarTree::new(&[
            FrozenSpec::FrozenZero,
            FrozenSpec::Free,
            FrozenSpec::Free,
            FrozenSpec::Free,
        ])
        .unwrap();
        let dec_c = ScDecoder::new(&tree, Rule::MinSum, Traversal::Canonical).unwrap();
        let dec_f = ScDecoder::new(&tree, Rule::MinSum, Traversal::Fast).unwrap();

        let mut ws_ci = dec_c.workspace::<i8>().unwrap();
        let mut ws_fi = dec_f.workspace::<i8>().unwrap();
        let mut out_c = [0u8; 4];
        let mut out_f = [0u8; 4];

        // Unique flip at index 1 (mag 1 < 4)
        let ch_flip: [i8; 4] = [4, -1, 5, 6];
        assert_eq!(
            dec_c.decode_into(&ch_flip, &mut ws_ci, &mut out_c).unwrap(),
            dec_f.decode_into(&ch_flip, &mut ws_fi, &mut out_f).unwrap()
        );
        assert_eq!(out_c, out_f);

        // Tie on min1 == min2 with parity violation -> fallback to canonical
        let ch_tie: [i8; 4] = [-2, 2, 5, 6];
        assert_eq!(
            dec_c.decode_into(&ch_tie, &mut ws_ci, &mut out_c).unwrap(),
            dec_f.decode_into(&ch_tie, &mut ws_fi, &mut out_f).unwrap()
        );
        assert_eq!(out_c, out_f);

        // Same for f32
        let mut ws_cf = dec_c.workspace::<f32>().unwrap();
        let mut ws_ff = dec_f.workspace::<f32>().unwrap();
        let ch_f32_flip: [f32; 4] = [4.0, -1.0, 5.0, 6.0];
        let rep_cf = dec_c
            .decode_into(&ch_f32_flip, &mut ws_cf, &mut out_c)
            .unwrap();
        let rep_ff = dec_f
            .decode_into(&ch_f32_flip, &mut ws_ff, &mut out_f)
            .unwrap();
        assert_eq!(rep_cf, rep_ff);
        assert_eq!(out_c, out_f);

        let ch_f32_tie: [f32; 4] = [-2.0, 2.0, 5.0, 6.0];
        let rep_ct = dec_c
            .decode_into(&ch_f32_tie, &mut ws_cf, &mut out_c)
            .unwrap();
        let rep_ft = dec_f
            .decode_into(&ch_f32_tie, &mut ws_ff, &mut out_f)
            .unwrap();
        assert_eq!(rep_ct, rep_ft);
        assert_eq!(out_c, out_f);
    }

    #[test]
    fn exact_mode_and_unsupported_rule() {
        let tree = make_mixed_tree();
        let dec_ec = ScDecoder::new(&tree, Rule::Exact, Traversal::Canonical).unwrap();
        let dec_ef = ScDecoder::new(&tree, Rule::Exact, Traversal::Fast).unwrap();

        assert_eq!(
            dec_ec.workspace::<i8>().unwrap_err(),
            Error::UnsupportedRule
        );
        assert_eq!(
            dec_ef.workspace::<i16>().unwrap_err(),
            Error::UnsupportedRule
        );

        let mut ws_c = dec_ec.workspace::<f32>().unwrap();
        let mut ws_f = dec_ef.workspace::<f32>().unwrap();
        let ch: [f32; 16] = [
            2.0, -1.0, 0.5, 3.0, -2.0, 1.5, -0.5, 4.0, 1.0, -3.0, 2.5, -1.5, 0.25, -0.75, 1.25,
            -2.25,
        ];
        let mut out_c = [0u8; 16];
        let mut out_f = [0u8; 16];
        let r_c = dec_ec.decode_into(&ch, &mut ws_c, &mut out_c).unwrap();
        let r_f = dec_ef.decode_into(&ch, &mut ws_f, &mut out_f).unwrap();
        assert_eq!(out_c, out_f);
        assert_eq!(r_c, r_f);
        assert!(matches!(r_c.path_metric, PathMetric::Real(v) if v > 0.0));

        // Exact sentinel failure
        let tree1 = PolarTree::new(&[FrozenSpec::FrozenOne]).unwrap();
        let dec1 = ScDecoder::new(&tree1, Rule::Exact, Traversal::Fast).unwrap();
        let mut ws1 = dec1.workspace::<f32>().unwrap();
        let mut out1 = [9u8; 1];
        assert_eq!(
            dec1.decode_into(&[f32::INFINITY], &mut ws1, &mut out1),
            Err(Error::EmptySupport { bit: 0 })
        );
        assert_eq!(out1, [9u8; 1]);

        let tree2 = PolarTree::new(&[FrozenSpec::FrozenOne, FrozenSpec::Free]).unwrap();
        let dec2 = ScDecoder::new(&tree2, Rule::Exact, Traversal::Canonical).unwrap();
        let mut ws2 = dec2.workspace::<f32>().unwrap();
        let mut out2 = [8u8; 2];
        assert!(matches!(
            dec2.decode_into(&[f32::INFINITY, f32::INFINITY], &mut ws2, &mut out2),
            Err(Error::EmptySupport { .. })
        ));
        assert_eq!(out2, [8u8; 2]);
    }

    #[test]
    fn sentinels_empty_support_and_transactionality() {
        let tree = PolarTree::new(&[
            FrozenSpec::FrozenZero,
            FrozenSpec::FrozenZero,
            FrozenSpec::FrozenZero,
            FrozenSpec::Free,
            FrozenSpec::FrozenZero,
            FrozenSpec::Free,
            FrozenSpec::Free,
            FrozenSpec::Free,
        ])
        .unwrap();
        let dec_c = ScDecoder::new(&tree, Rule::MinSum, Traversal::Canonical).unwrap();
        let dec_f = ScDecoder::new(&tree, Rule::MinSum, Traversal::Fast).unwrap();
        let mut ws_c = dec_c.workspace::<f32>().unwrap();
        let mut ws_f = dec_f.workspace::<f32>().unwrap();

        // First populate a valid output
        let valid = [4.0f32; 8];
        let mut out_c = [9u8; 8];
        let mut out_f = [9u8; 8];
        dec_c.decode_into(&valid, &mut ws_c, &mut out_c).unwrap();
        dec_f.decode_into(&valid, &mut ws_f, &mut out_f).unwrap();
        assert_eq!(out_c, [0u8; 8]);
        assert_eq!(out_f, [0u8; 8]);

        // Sentinel collision on Rep(4) -> canonical and fast return identical EmptySupport
        let sentinel_fail = [
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::INFINITY,
            f32::INFINITY,
            1.0,
            1.0,
            1.0,
            1.0,
        ];
        out_c = [7u8; 8];
        out_f = [7u8; 8];
        let err_c = dec_c
            .decode_into(&sentinel_fail, &mut ws_c, &mut out_c)
            .unwrap_err();
        let err_f = dec_f
            .decode_into(&sentinel_fail, &mut ws_f, &mut out_f)
            .unwrap_err();
        assert_eq!(err_c, err_f);
        assert!(matches!(err_c, Error::EmptySupport { .. }));
        assert_eq!(out_c, [7u8; 8]);
        assert_eq!(out_f, [7u8; 8]);
        assert_eq!(ws_c.u_hat(), None);
        assert_eq!(ws_c.x_hat(), None);
        assert_eq!(ws_f.u_hat(), None);
        assert_eq!(ws_f.x_hat(), None);

        // Feasible sentinel in Rep(4) (beta1 feasible, beta0 infeasible) + SPC(4)
        let sentinel_ok = [
            f32::NEG_INFINITY,
            -1.0,
            -1.0,
            -1.0,
            f32::INFINITY,
            2.0,
            -2.0,
            3.0,
        ];
        let rc = dec_c
            .decode_into(&sentinel_ok, &mut ws_c, &mut out_c)
            .unwrap();
        let rf = dec_f
            .decode_into(&sentinel_ok, &mut ws_f, &mut out_f)
            .unwrap();
        assert_eq!(out_c, out_f);
        assert_eq!(rc, rf);

        // Feasible Rate0 sentinel + contradictory Rate0 sentinel
        let rate0_tree = PolarTree::new(&[FrozenSpec::FrozenZero; 4]).unwrap();
        let r0_c = ScDecoder::new(&rate0_tree, Rule::MinSum, Traversal::Canonical).unwrap();
        let r0_f = ScDecoder::new(&rate0_tree, Rule::MinSum, Traversal::Fast).unwrap();
        let mut r0_ws_c = r0_c.workspace::<f32>().unwrap();
        let mut r0_ws_f = r0_f.workspace::<f32>().unwrap();
        let mut o0 = [0u8; 4];
        let mut o1 = [0u8; 4];
        let good_r0 = [f32::INFINITY, -2.0, 3.0, 1.0];
        let rep0_c = r0_c.decode_into(&good_r0, &mut r0_ws_c, &mut o0).unwrap();
        let rep0_f = r0_f.decode_into(&good_r0, &mut r0_ws_f, &mut o1).unwrap();
        assert_eq!(rep0_c, rep0_f);

        let bad_r0 = [f32::INFINITY, f32::NEG_INFINITY, 3.0, 1.0];
        let err0_c = r0_c
            .decode_into(&bad_r0, &mut r0_ws_c, &mut o0)
            .unwrap_err();
        let err0_f = r0_f
            .decode_into(&bad_r0, &mut r0_ws_f, &mut o1)
            .unwrap_err();
        assert_eq!(err0_c, err0_f);
    }

    #[test]
    fn length_one_and_batch_transactional() {
        let tree1 = PolarTree::new(&[FrozenSpec::FrozenOne]).unwrap();
        let dec1 = ScDecoder::new(&tree1, Rule::MinSum, Traversal::Fast).unwrap();
        assert_eq!(dec1.tree().len(), 1);
        assert_eq!(dec1.rule(), Rule::MinSum);
        assert_eq!(dec1.traversal(), Traversal::Fast);

        let mut ws = vec![
            dec1.workspace::<f32>().unwrap(),
            dec1.workspace::<f32>().unwrap(),
        ];
        let channels = [-2.0f32, f32::INFINITY];
        let mut out_u = [9u8, 9u8];
        let mut results = vec![Err(Error::UnsupportedRule), Err(Error::UnsupportedRule)];
        decode_batch_into(&dec1, &channels, &mut ws, &mut out_u, &mut results);

        assert!(results[0].is_ok());
        assert_eq!(out_u[0], 1);
        assert_eq!(ws[0].u_hat(), Some([1u8].as_slice()));
        assert_eq!(results[1], Err(Error::EmptySupport { bit: 0 }));
        assert_eq!(out_u[1], 9);
        assert_eq!(ws[1].u_hat(), None);

        // Empty batch is a clean no-op
        let mut empty_ws: Vec<ScWorkspace<f32>> = Vec::new();
        let mut empty_out: [u8; 0] = [];
        let mut empty_res: [Result<DecodeReport, Error>; 0] = [];
        decode_batch_into(&dec1, &[], &mut empty_ws, &mut empty_out, &mut empty_res);
    }

    #[test]
    #[should_panic]
    fn decode_into_rejects_mismatched_workspace_rule() {
        let tree = PolarTree::new(&[FrozenSpec::Free; 4]).unwrap();
        let dec_ms = ScDecoder::new(&tree, Rule::MinSum, Traversal::Fast).unwrap();
        let dec_ex = ScDecoder::new(&tree, Rule::Exact, Traversal::Canonical).unwrap();
        let mut ws_ex = dec_ex.workspace::<f32>().unwrap();
        let mut out = [0u8; 4];
        let _ = dec_ms.decode_into(&[1.0f32; 4], &mut ws_ex, &mut out);
    }

    #[test]
    fn decode_into_canonicalizes_nan_to_zero() {
        let tree = PolarTree::new(&[FrozenSpec::Free; 2]).unwrap();
        let dec = ScDecoder::new(&tree, Rule::MinSum, Traversal::Fast).unwrap();
        let mut ws_nan = dec.workspace::<f32>().unwrap();
        let mut ws_zero = dec.workspace::<f32>().unwrap();
        let mut out_nan = [0u8; 2];
        let mut out_zero = [0u8; 2];
        let rep_nan = dec
            .decode_into(&[1.0f32, f32::NAN], &mut ws_nan, &mut out_nan)
            .unwrap();
        let rep_zero = dec
            .decode_into(&[1.0f32, 0.0f32], &mut ws_zero, &mut out_zero)
            .unwrap();
        assert_eq!(rep_nan, rep_zero);
        assert_eq!(out_nan, out_zero);
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn batch_par_matches_seq() {
        use super::super::batch::decode_batch_par_into;

        let tree = make_mixed_tree();
        let dec = ScDecoder::new(&tree, Rule::MinSum, Traversal::Fast).unwrap();
        let mut ws_seq = vec![dec.workspace::<i8>().unwrap(); 3];
        let mut ws_par = vec![dec.workspace::<i8>().unwrap(); 3];
        let ch: Vec<i8> = (0..48i8).map(|i| (i.wrapping_mul(11) % 31) - 15).collect();
        let mut out_seq = vec![0u8; 48];
        let mut out_par = vec![0u8; 48];
        let mut res_seq = vec![Err(Error::UnsupportedRule); 3];
        let mut res_par = vec![Err(Error::UnsupportedRule); 3];

        decode_batch_into(&dec, &ch, &mut ws_seq, &mut out_seq, &mut res_seq);
        decode_batch_par_into(&dec, &ch, &mut ws_par, &mut out_par, &mut res_par);

        assert_eq!(out_seq, out_par);
        assert_eq!(res_seq, res_par);
    }

    #[test]
    fn rate0_zero_left_sc_and_u_buf_reuse() {
        let tree_root_z = PolarTree::new(&[
            FrozenSpec::FrozenZero,
            FrozenSpec::FrozenZero,
            FrozenSpec::FrozenZero,
            FrozenSpec::FrozenZero,
            FrozenSpec::Free,
            FrozenSpec::Free,
            FrozenSpec::Free,
            FrozenSpec::Free,
        ])
        .unwrap();
        let tree_dyn_z = PolarTree::new(&[
            FrozenSpec::FrozenZero,
            FrozenSpec::FrozenZero,
            FrozenSpec::FrozenZero,
            FrozenSpec::FrozenZero,
            FrozenSpec::Free,
            FrozenSpec::Free,
            FrozenSpec::Affine {
                constant: true,
                dependencies: &[1, 4],
            },
            FrozenSpec::Free,
        ])
        .unwrap();

        for tree in [&tree_root_z, &tree_dyn_z] {
            let dec_c = ScDecoder::new(tree, Rule::MinSum, Traversal::Canonical).unwrap();
            let dec_f = ScDecoder::new(tree, Rule::MinSum, Traversal::Fast).unwrap();
            let mut ws_c_i8 = dec_c.workspace::<i8>().unwrap();
            let mut ws_f_i8 = dec_f.workspace::<i8>().unwrap();
            let mut ws_c_f32 = dec_c.workspace::<f32>().unwrap();
            let mut ws_f_f32 = dec_f.workspace::<f32>().unwrap();
            let mut out_c = [0u8; 8];
            let mut out_f = [0u8; 8];

            for ch_i8 in [
                [4i8, -3, 2, -1, 5, -6, 7, -8],
                [-4i8, 3, -2, 1, -5, 6, -7, 8],
            ] {
                let rc = dec_c.decode_into(&ch_i8, &mut ws_c_i8, &mut out_c).unwrap();
                let rf = dec_f.decode_into(&ch_i8, &mut ws_f_i8, &mut out_f).unwrap();
                assert_eq!(rc, rf);
                assert_eq!(out_c, out_f);
                assert_eq!(ws_c_i8.x_hat(), ws_f_i8.x_hat());

                let ch_f32: [f32; 8] = core::array::from_fn(|i| f32::from(ch_i8[i]) * 0.5);
                let rcf = dec_c
                    .decode_into(&ch_f32, &mut ws_c_f32, &mut out_c)
                    .unwrap();
                let rff = dec_f
                    .decode_into(&ch_f32, &mut ws_f_f32, &mut out_f)
                    .unwrap();
                assert_eq!(rcf, rff);
                assert_eq!(out_c, out_f);
                assert_eq!(ws_c_f32.x_hat(), ws_f_f32.x_hat());
            }
        }
    }
}
