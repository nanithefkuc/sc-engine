//! Public `SclDecoder` driver for list and Fast-SSCL decoding.

use crate::arith::LlrKind;
use crate::scl::candidate::Candidate;
use crate::scl::exec::run_scl;
use crate::scl::workspace::SclWorkspace;
use crate::tree::PolarTree;
use crate::{DecodeReport, Error, Rule, Traversal};
use softmetric::llr::Llr;

/// Maximum supported SCL list size (`u16::MAX`).
const MAX_LIST_SIZE: usize = 65_535;

/// Bounded Successive Cancellation List (SCL / Fast-SSCL) decoder bound to an immutable [`PolarTree`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SclDecoder<'t> {
    tree: &'t PolarTree,
    list_size: usize,
    rule: Rule,
    traversal: Traversal,
}

impl<'t> SclDecoder<'t> {
    /// Construct an SCL decoder for `tree` with list size `list_size` (`1..=65535`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidListSize`] if `list_size == 0` or `list_size > 65535`.
    pub const fn new(
        tree: &'t PolarTree,
        list_size: usize,
        rule: Rule,
        traversal: Traversal,
    ) -> Result<Self, Error> {
        if list_size == 0 || list_size > MAX_LIST_SIZE {
            return Err(Error::InvalidListSize { size: list_size });
        }
        Ok(Self {
            tree,
            list_size,
            rule,
            traversal,
        })
    }

    /// Borrow the underlying compiled [`PolarTree`].
    #[inline]
    #[must_use]
    pub const fn tree(&self) -> &'t PolarTree {
        self.tree
    }

    /// Configured maximum list size `L`.
    #[inline]
    #[must_use]
    pub const fn list_size(&self) -> usize {
        self.list_size
    }

    /// Configured check-node and path-metric update rule.
    #[inline]
    #[must_use]
    pub const fn rule(&self) -> Rule {
        self.rule
    }

    /// Configured tree traversal strategy.
    #[inline]
    #[must_use]
    pub const fn traversal(&self) -> Traversal {
        self.traversal
    }

    pub(crate) fn check_workspace_config<L: Llr>(&self) -> Result<LlrKind, Error> {
        let kind = LlrKind::of::<L>();
        if self.rule == Rule::Exact && kind != LlrKind::F32 {
            return Err(Error::UnsupportedRule);
        }
        kind.check_widened_bound(self.tree.len())?;
        Ok(kind)
    }

    /// Allocate a reusable [`SclWorkspace`] compatible with this decoder and input LLR type `L`.
    ///
    /// # Errors
    ///
    /// - [`Error::UnsupportedRule`] if [`Rule::Exact`] is requested for `i8` or `i16` LLRs.
    /// - [`Error::GeometryOverflow`] if workspace dimensions or widened bounds overflow.
    /// - [`Error::ReserveFailed`] if fallible workspace reservation fails.
    pub fn workspace<L: Llr>(&self) -> Result<SclWorkspace<L>, Error> {
        let kind = self.check_workspace_config::<L>()?;
        let n = self.tree.len();
        SclWorkspace::new(
            n,
            self.tree.stages() as usize,
            self.list_size,
            self.rule,
            kind,
            self.tree.has_dynamic() && n > 1,
        )
    }

    #[track_caller]
    pub(crate) fn validate_workspace<L: Llr>(&self, workspace: &SclWorkspace<L>) {
        let n = self.tree.len();
        let kind = LlrKind::of::<L>();
        assert!(
            workspace.len == n
                && workspace.list_size == self.list_size
                && workspace.rule == self.rule
                && workspace.kind == kind
                && (!self.tree.has_dynamic() || n == 1 || workspace.has_dynamic_pool),
            "incompatible SclWorkspace: expected (len={n}, list_size={}, rule={:?}, kind={kind:?}, dynamic={}), got (len={}, list_size={}, rule={:?}, kind={:?}, dynamic={})",
            self.list_size,
            self.rule,
            self.tree.has_dynamic() && n > 1,
            workspace.len,
            workspace.list_size,
            workspace.rule,
            workspace.kind,
            workspace.has_dynamic_pool,
        );
    }

    /// Decode `channel` into `out_u` using `workspace`, committing the lowest-metric surviving path.
    ///
    /// On [`Error::EmptySupport`], `out_u` is left untouched and `workspace.candidates()` is empty.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EmptySupport`] if all paths violate known-bit (`±INFINITY`) or frozen constraints.
    ///
    /// # Panics
    ///
    /// Panics if `workspace` is incompatible with this decoder or if `channel.len()` or `out_u.len()`
    /// differs from `self.tree().len()`.
    #[track_caller]
    pub fn decode_into<L: Llr>(
        &self,
        channel: &[L],
        workspace: &mut SclWorkspace<L>,
        out_u: &mut [u8],
    ) -> Result<DecodeReport, Error> {
        self.validate_workspace(workspace);
        let n = self.tree.len();
        assert_eq!(
            channel.len(),
            n,
            "channel length {} does not match PolarTree length {n}",
            channel.len()
        );
        assert_eq!(
            out_u.len(),
            n,
            "out_u length {} does not match PolarTree length {n}",
            out_u.len()
        );

        let surviving_paths = run_scl(self.tree, self.rule, self.traversal, channel, workspace)?;
        out_u.copy_from_slice(workspace.candidate_u(0));
        Ok(DecodeReport {
            surviving_paths,
            selected_rank: 0,
            path_metric: workspace.candidate_metric(0),
        })
    }

    /// Decode `channel` into `workspace` and commit the lowest-ranked candidate passing `check`.
    ///
    /// If no surviving candidate satisfies `check`, returns `Ok(None)`, leaves `out_u` untouched,
    /// and retains all surviving candidates in `workspace` for inspection via
    /// [`SclWorkspace::candidates`] and [`SclWorkspace::select`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::EmptySupport`] if all paths violate known-bit (`±INFINITY`) or frozen
    /// constraints, leaving `out_u` untouched and `workspace.candidates()` empty.
    ///
    /// # Panics
    ///
    /// Panics if `workspace` is incompatible with this decoder or if `channel.len()` or `out_u.len()`
    /// differs from `self.tree().len()`.
    #[track_caller]
    pub fn decode_with_into<L: Llr>(
        &self,
        channel: &[L],
        workspace: &mut SclWorkspace<L>,
        out_u: &mut [u8],
        mut check: impl FnMut(Candidate<'_>) -> bool,
    ) -> Result<Option<DecodeReport>, Error> {
        self.validate_workspace(workspace);
        let n = self.tree.len();
        assert_eq!(
            channel.len(),
            n,
            "channel length {} does not match PolarTree length {n}",
            channel.len()
        );
        assert_eq!(
            out_u.len(),
            n,
            "out_u length {} does not match PolarTree length {n}",
            out_u.len()
        );

        let surviving_paths = run_scl(self.tree, self.rule, self.traversal, channel, workspace)?;
        for (rank, cand) in workspace.candidates().enumerate() {
            if check(cand) {
                out_u.copy_from_slice(cand.u_hat);
                return Ok(Some(DecodeReport {
                    surviving_paths,
                    selected_rank: rank,
                    path_metric: cand.path_metric,
                }));
            }
        }
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tree::{FrozenSpec, polar_transform_in_place};
    use alloc::vec;
    use alloc::vec::Vec;

    fn assert_lists_match<L: Llr>(tree: &PolarTree, list_size: usize, channel: &[L], rule: Rule) {
        let dec_c = SclDecoder::new(tree, list_size, rule, Traversal::Canonical).unwrap();
        let dec_f = SclDecoder::new(tree, list_size, rule, Traversal::Fast).unwrap();
        let mut ws_c = dec_c.workspace::<L>().unwrap();
        let mut ws_f = dec_f.workspace::<L>().unwrap();
        let mut out_c = vec![99u8; tree.len()];
        let mut out_f = vec![99u8; tree.len()];

        let res_c = dec_c.decode_into(channel, &mut ws_c, &mut out_c);
        let res_f = dec_f.decode_into(channel, &mut ws_f, &mut out_f);
        assert_eq!(res_c, res_f);
        assert_eq!(out_c, out_f);

        let cands_c: Vec<_> = ws_c.candidates().collect();
        let cands_f: Vec<_> = ws_f.candidates().collect();
        assert_eq!(cands_c.len(), cands_f.len());
        for (cc, cf) in cands_c.iter().zip(cands_f.iter()) {
            assert_eq!(cc.u_hat, cf.u_hat);
            assert_eq!(cc.x_hat, cf.x_hat);
            assert_eq!(cc.path_metric, cf.path_metric);
            let mut x_check = cc.u_hat.to_vec();
            polar_transform_in_place(&mut x_check);
            assert_eq!(x_check.as_slice(), cc.x_hat);
        }
    }

    #[test]
    fn constructor_and_workspace_error_contracts() {
        let tree = PolarTree::new(&[FrozenSpec::Free; 4]).unwrap();
        assert_eq!(
            SclDecoder::new(&tree, 0, Rule::MinSum, Traversal::Canonical).unwrap_err(),
            Error::InvalidListSize { size: 0 }
        );
        assert_eq!(
            SclDecoder::new(&tree, 65_536, Rule::MinSum, Traversal::Fast).unwrap_err(),
            Error::InvalidListSize { size: 65_536 }
        );

        let dec = SclDecoder::new(&tree, 4, Rule::Exact, Traversal::Fast).unwrap();
        assert_eq!(dec.tree().len(), 4);
        assert_eq!(dec.list_size(), 4);
        assert_eq!(dec.rule(), Rule::Exact);
        assert_eq!(dec.traversal(), Traversal::Fast);
        assert_eq!(dec.workspace::<i8>().unwrap_err(), Error::UnsupportedRule);
        assert_eq!(dec.workspace::<i16>().unwrap_err(), Error::UnsupportedRule);
        assert!(dec.workspace::<f32>().is_ok());
    }

    #[test]
    #[should_panic(expected = "incompatible SclWorkspace")]
    fn static_workspace_panics_for_dynamic_tree() {
        let static_tree = PolarTree::new(&[FrozenSpec::Free; 4]).unwrap();
        let dyn_tree = PolarTree::new(&[
            FrozenSpec::Free,
            FrozenSpec::Affine {
                constant: false,
                dependencies: &[0],
            },
            FrozenSpec::Free,
            FrozenSpec::Free,
        ])
        .unwrap();
        let dec_static = SclDecoder::new(&static_tree, 4, Rule::MinSum, Traversal::Fast).unwrap();
        let dec_dyn = SclDecoder::new(&dyn_tree, 4, Rule::MinSum, Traversal::Fast).unwrap();
        let mut ws = dec_static.workspace::<i8>().unwrap();
        let mut out = [0u8; 4];
        let _ = dec_dyn.decode_into(&[3i8, -2, 4, 1], &mut ws, &mut out);
    }

    #[test]
    fn n1_and_empty_support_transactionality() {
        let tree_free = PolarTree::new(&[FrozenSpec::Free]).unwrap();
        assert_lists_match(&tree_free, 1, &[5i8], Rule::MinSum);
        assert_lists_match(&tree_free, 4, &[0i8], Rule::MinSum);

        let tree_frozen = PolarTree::new(&[FrozenSpec::FrozenZero]).unwrap();
        let dec = SclDecoder::new(&tree_frozen, 4, Rule::MinSum, Traversal::Fast).unwrap();
        let mut ws = dec.workspace::<f32>().unwrap();
        let mut out = [0xAAu8];
        let err = dec
            .decode_into(&[f32::NEG_INFINITY], &mut ws, &mut out)
            .unwrap_err();
        assert_eq!(err, Error::EmptySupport { bit: 0 });
        assert_eq!(out, [0xAAu8]);
        assert_eq!(ws.candidates().len(), 0);
    }

    #[test]
    fn fast_matches_canonical_on_constituents_and_ties() {
        let spec_mixed = [
            FrozenSpec::FrozenZero,
            FrozenSpec::FrozenZero,
            FrozenSpec::FrozenZero,
            FrozenSpec::Free,
            FrozenSpec::FrozenZero,
            FrozenSpec::Free,
            FrozenSpec::Free,
            FrozenSpec::Free,
        ];
        let tree_mixed = PolarTree::new(&spec_mixed).unwrap();
        let ch_ties = [0i8, 3, -3, 3, 2, 0, -2, 2];
        for &l in &[1usize, 2, 4, 8] {
            assert_lists_match(&tree_mixed, l, &ch_ties, Rule::MinSum);
        }

        let spec_odd_spc = [
            FrozenSpec::FrozenOne,
            FrozenSpec::Free,
            FrozenSpec::Free,
            FrozenSpec::Free,
        ];
        let tree_odd_spc = PolarTree::new(&spec_odd_spc).unwrap();
        for &l in &[1usize, 2, 3, 4] {
            assert_lists_match(&tree_odd_spc, l, &[2i16, -2, 5, 2], Rule::MinSum);
            assert_lists_match(&tree_odd_spc, l, &[1i16, 4, -7, 3], Rule::MinSum);
        }

        let spec_rate1 = [FrozenSpec::Free; 8];
        let tree_rate1 = PolarTree::new(&spec_rate1).unwrap();
        for &l in &[1usize, 2, 4, 8] {
            assert_lists_match(&tree_rate1, l, &[0i8, 1, -1, 1, 2, -2, 3, -3], Rule::MinSum);
        }

        let spec_rate0 = [
            FrozenSpec::FrozenZero,
            FrozenSpec::FrozenOne,
            FrozenSpec::FrozenZero,
            FrozenSpec::FrozenOne,
        ];
        let tree_rate0 = PolarTree::new(&spec_rate0).unwrap();
        assert_lists_match(&tree_rate0, 4, &[7i8, -5, 2, 4], Rule::MinSum);
    }

    #[test]
    fn dynamic_affine_across_u_chunks_matches_canonical() {
        let mut spec = [FrozenSpec::Free; 128];
        for item in spec.iter_mut().take(16) {
            *item = FrozenSpec::FrozenZero;
        }
        for item in spec.iter_mut().skip(16).take(15) {
            *item = FrozenSpec::FrozenOne;
        }
        spec[32] = FrozenSpec::FrozenZero;
        spec[64] = FrozenSpec::Affine {
            constant: true,
            dependencies: &[17, 31, 45, 63],
        };
        spec[96] = FrozenSpec::Affine {
            constant: false,
            dependencies: &[31, 64, 79],
        };
        let tree = PolarTree::new(&spec).unwrap();
        let mut ch = vec![0i8; 128];
        for (i, c) in ch.iter_mut().enumerate() {
            let signed = if i % 3 == 0 { -1i8 } else { 1i8 };
            *c = signed * i8::try_from((i % 7) + 1).unwrap();
        }
        assert_lists_match(&tree, 8, &ch, Rule::MinSum);

        let dec = SclDecoder::new(&tree, 8, Rule::MinSum, Traversal::Fast).unwrap();
        let mut ws = dec.workspace::<i8>().unwrap();
        let mut out = vec![0u8; 128];
        dec.decode_into(&ch, &mut ws, &mut out).unwrap();
        for cand in ws.candidates() {
            assert_eq!(
                cand.u_hat[64],
                1 ^ cand.u_hat[17] ^ cand.u_hat[31] ^ cand.u_hat[45] ^ cand.u_hat[63]
            );
            assert_eq!(
                cand.u_hat[96],
                cand.u_hat[31] ^ cand.u_hat[64] ^ cand.u_hat[79]
            );
        }
    }

    #[test]
    fn outer_check_selection_and_iterator_traits() {
        let tree = PolarTree::new(&[FrozenSpec::Free; 4]).unwrap();
        let dec = SclDecoder::new(&tree, 4, Rule::MinSum, Traversal::Fast).unwrap();
        let mut ws = dec.workspace::<i8>().unwrap();
        let mut out = [0x55u8; 4];

        let rejected = dec
            .decode_with_into(&[8i8, -6, 5, 4], &mut ws, &mut out, |_| false)
            .unwrap();
        assert!(rejected.is_none());
        assert_eq!(out, [0x55u8; 4]);
        assert_eq!(ws.candidates().len(), 4);

        let rev_count = ws.candidates().rev().count();
        assert_eq!(rev_count, 4);
        assert!(ws.select(|c| c.u_hat[0] == 1).is_some());

        let accepted = dec
            .decode_with_into(&[8i8, -6, 5, 4], &mut ws, &mut out, |c| c.u_hat[3] == 1)
            .unwrap()
            .unwrap();
        assert!(accepted.selected_rank > 0);
        assert_eq!(
            out,
            ws.candidates().nth(accepted.selected_rank).unwrap().u_hat
        );
    }

    #[test]
    fn exact_rule_and_sentinel_fallback() {
        let tree_n1 = PolarTree::new(&[FrozenSpec::Free]).unwrap();
        let dec_n1 = SclDecoder::new(&tree_n1, 2, Rule::Exact, Traversal::Fast).unwrap();
        let mut ws_n1 = dec_n1.workspace::<f32>().unwrap();
        let mut out_n1 = [0u8; 1];
        let rep = dec_n1
            .decode_into(&[0.0f32], &mut ws_n1, &mut out_n1)
            .unwrap();
        assert_eq!(out_n1, [0]);
        assert!((rep.path_metric.as_f64() - core::f64::consts::LN_2).abs() < 1e-12);

        let tree_mix = PolarTree::new(&[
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
        assert_lists_match(
            &tree_mix,
            4,
            &[1.5f32, -0.5, 2.0, 0.25, -1.0, 3.0, -2.5, 0.75],
            Rule::Exact,
        );

        let dec_fast = SclDecoder::new(&tree_mix, 4, Rule::MinSum, Traversal::Fast).unwrap();
        let mut ws_fast = dec_fast.workspace::<f32>().unwrap();
        let mut out_fast = [0xAAu8; 8];
        let err = dec_fast
            .decode_into(
                &[
                    f32::INFINITY,
                    f32::INFINITY,
                    1.0,
                    1.0,
                    f32::INFINITY,
                    f32::NEG_INFINITY,
                    1.0,
                    1.0,
                ],
                &mut ws_fast,
                &mut out_fast,
            )
            .unwrap_err();
        assert_eq!(err, Error::EmptySupport { bit: 2 });
        assert_eq!(out_fast, [0xAAu8; 8]);
        assert_eq!(ws_fast.candidates().len(), 0);
    }
}
