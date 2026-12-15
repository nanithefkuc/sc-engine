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

    #[test]
    fn rate0_zero_left_variants_and_fast_list_paths() {
        // Root Rate0ZeroLeft (exercises Root CopyFrom in combine_zero_left_to_parent).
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
        let ch8_i8 = [3i8, -2, 4, 1, -5, 2, -3, 6];
        let ch8_i16 = [30i16, -20, 40, 10, -50, 20, -30, 60];
        let ch8_f32 = [3.0f32, -2.0, 4.0, 1.0, -5.0, 2.0, -3.0, 6.0];
        for &l in &[1usize, 2, 4, 8] {
            assert_lists_match(&tree_root_z, l, &ch8_i8, Rule::MinSum);
            assert_lists_match(&tree_root_z, l, &ch8_i16, Rule::MinSum);
            assert_lists_match(&tree_root_z, l, &ch8_f32, Rule::MinSum);
        }

        // Nested Rate0ZeroLeft (exercises ChildSide::Right Fresh in combine_zero_left_to_parent).
        let tree_nested_z = PolarTree::new(&[
            FrozenSpec::FrozenZero,
            FrozenSpec::FrozenZero,
            FrozenSpec::FrozenZero,
            FrozenSpec::FrozenZero,
            FrozenSpec::FrozenZero,
            FrozenSpec::FrozenZero,
            FrozenSpec::Free,
            FrozenSpec::Free,
        ])
        .unwrap();
        for &l in &[1usize, 2, 4] {
            assert_lists_match(&tree_nested_z, l, &ch8_i8, Rule::MinSum);
            assert_lists_match(&tree_nested_z, l, &ch8_f32, Rule::MinSum);
        }

        // Stage-1 dynamic Rate0ZeroLeft:
        // - N=2 where left has needs_u_update = true (`zero_left` in decode_internal)
        // - N=4 where right half `[0, Affine]` fires Rate0ZeroLeft at stage 1 on ChildSide::Right
        let tree_stage1_dyn = PolarTree::new(&[
            FrozenSpec::FrozenZero,
            FrozenSpec::Affine {
                constant: true,
                dependencies: &[0],
            },
        ])
        .unwrap();
        for &l in &[1usize, 2, 4] {
            assert_lists_match(&tree_stage1_dyn, l, &[5i8, -2], Rule::MinSum);
            assert_lists_match(&tree_stage1_dyn, l, &[5.0f32, -2.0], Rule::MinSum);
        }
        let tree_stage1_right_z = PolarTree::new(&[
            FrozenSpec::FrozenZero,
            FrozenSpec::Free,
            FrozenSpec::FrozenZero,
            FrozenSpec::Affine {
                constant: false,
                dependencies: &[1],
            },
        ])
        .unwrap();
        for &l in &[1usize, 2, 4] {
            assert_lists_match(&tree_stage1_right_z, l, &[3i8, -1, 4, -2], Rule::MinSum);
            assert_lists_match(
                &tree_stage1_right_z,
                l,
                &[3.0f32, -1.0, 4.0, -2.0],
                Rule::MinSum,
            );
        }

        // N=16 Spc(16) at L=16 exercises `r > 10` extraction with `list_size <= 16`.
        let mut spec_spc16 = [FrozenSpec::Free; 16];
        spec_spc16[0] = FrozenSpec::FrozenZero;
        let tree_spc16 = PolarTree::new(&spec_spc16).unwrap();
        let ch16_i8: [i8; 16] = [1, -2, 3, -4, 5, -6, 7, -8, 2, -3, 4, -5, 6, -7, 8, -9];
        assert_lists_match(&tree_spc16, 16, &ch16_i8, Rule::MinSum);

        // N=32 tree combining Rate0ZeroLeft (Left & Right), Rep, Spc, Rate1, Dynamic Affine,
        // and list sizes across small (<= 16, r <= 10) and large (> 16, r > 10) regimes.
        let mut spec32 = [FrozenSpec::Free; 32];
        for slot in spec32.iter_mut().take(4) {
            *slot = FrozenSpec::FrozenZero;
        }
        // [4..8]: Rep(4)
        for slot in spec32.iter_mut().take(7).skip(4) {
            *slot = FrozenSpec::FrozenZero;
        }
        // [8..16]: Spc(8)
        spec32[8] = FrozenSpec::FrozenZero;
        // [16..20]: Rate0Zero
        for slot in spec32.iter_mut().take(20).skip(16) {
            *slot = FrozenSpec::FrozenZero;
        }
        // [20..24]: Rate1(4) feeding Dynamic Affine at 24
        spec32[24] = FrozenSpec::Affine {
            constant: false,
            dependencies: &[1, 7, 20, 23],
        };
        let tree32 = PolarTree::new(&spec32).unwrap();
        let ch32_i8: Vec<i8> = (0..32i8)
            .map(|i| {
                let s = if i % 3 == 0 { -1 } else { 1 };
                s * ((i % 9) + 1)
            })
            .collect();
        let ch32_f32: Vec<f32> = ch32_i8.iter().map(|&v| f32::from(v) * 0.5).collect();
        for &l in &[2usize, 4, 8, 16, 32] {
            assert_lists_match(&tree32, l, &ch32_i8, Rule::MinSum);
            assert_lists_match(&tree32, l, &ch32_f32, Rule::MinSum);
        }

        // Two-stage k0 -> k_full -> canonical fallback coverage at L = 8 for Rate1(16) and SPC(16).
        let tree_rate1_16 = PolarTree::new(&[FrozenSpec::Free; 16]).unwrap();
        let ch_k0_direct_i8: [i8; 16] = [
            1, -2, 3, -4, 30, -31, 32, -33, 34, -35, 36, -37, 38, -39, 40, -41,
        ];
        let ch_k0_to_full_i8: [i8; 16] =
            [1, 1, 1, 1, 5, -6, 7, -8, 30, -31, 32, -33, 34, -35, 36, -37];
        let ch_fallback_i8: [i8; 16] = [1; 16];
        for ch_i8 in [&ch_k0_direct_i8, &ch_k0_to_full_i8, &ch_fallback_i8] {
            let ch_f32: Vec<f32> = ch_i8.iter().map(|&v| f32::from(v)).collect();
            assert_lists_match(&tree_rate1_16, 8, ch_i8, Rule::MinSum);
            assert_lists_match(&tree_rate1_16, 8, &ch_f32, Rule::MinSum);
            assert_lists_match(&tree_spc16, 8, ch_i8, Rule::MinSum);
            assert_lists_match(&tree_spc16, 8, &ch_f32, Rule::MinSum);
        }

        // RepLeft zero-beta0 and non-zero-beta0 shortcuts at N=16 feeding Rate1(8) and SPC(8).
        for zero_beta0 in [true, false] {
            for spc_right in [false, true] {
                let mut spec_rep_left = [FrozenSpec::Free; 16];
                for slot in &mut spec_rep_left[..7] {
                    *slot = FrozenSpec::FrozenZero;
                }
                if !zero_beta0 {
                    spec_rep_left[0] = FrozenSpec::FrozenOne;
                }
                if spc_right {
                    spec_rep_left[8] = FrozenSpec::FrozenZero;
                }
                let tree_rep = PolarTree::new(&spec_rep_left).unwrap();
                let ch16_f32: Vec<f32> = ch16_i8.iter().map(|&v| f32::from(v) * 0.25).collect();
                for &l in &[4usize, 8] {
                    assert_lists_match(&tree_rep, l, &ch16_i8, Rule::MinSum);
                    assert_lists_match(&tree_rep, l, &ch16_f32, Rule::MinSum);
                }
            }
        }

        // Rate1(2), Rate1(4), SPC(4) extraction plus L = 65 large-list fallback (> 64 paths).
        let mut spec_small = [FrozenSpec::Free; 16];
        spec_small[0] = FrozenSpec::FrozenZero;
        spec_small[1] = FrozenSpec::FrozenZero;
        spec_small[2] = FrozenSpec::FrozenZero;
        spec_small[3] = FrozenSpec::FrozenZero;
        spec_small[4] = FrozenSpec::FrozenZero;
        spec_small[5] = FrozenSpec::FrozenZero;
        spec_small[12] = FrozenSpec::FrozenZero;
        let tree_small = PolarTree::new(&spec_small).unwrap();
        let ch16_f32: Vec<f32> = ch16_i8.iter().map(|&v| f32::from(v)).collect();
        for &l in &[2usize, 4, 8] {
            assert_lists_match(&tree_small, l, &ch16_i8, Rule::MinSum);
            assert_lists_match(&tree_small, l, &ch16_f32, Rule::MinSum);
        }
        assert_lists_match(&tree32, 65, &ch32_i8, Rule::MinSum);
        assert_lists_match(&tree32, 65, &ch32_f32, Rule::MinSum);

        // N=64, L=65 exercising active > 16 Rep(4) doubling/pruning, zero_left g_zero_batch,
        // and multi-chunk Rate1(4) paths.
        let mut spec64 = [FrozenSpec::Free; 64];
        for slot in &mut spec64[..3] {
            *slot = FrozenSpec::FrozenZero;
        }
        // [8..12]: Rep(4) -> active doubles 32 -> 64
        for slot in &mut spec64[8..11] {
            *slot = FrozenSpec::FrozenZero;
        }
        // [12..16]: Rep(4) -> active 64*2 > 65 pruning + large commit_fork_survivors
        for slot in &mut spec64[12..15] {
            *slot = FrozenSpec::FrozenZero;
        }
        // [16..20]: Rate0(4) referenced by Affine at 24 (zero_left with active > 1)
        for slot in &mut spec64[16..20] {
            *slot = FrozenSpec::FrozenZero;
        }
        spec64[24] = FrozenSpec::Affine {
            constant: false,
            dependencies: &[17, 20],
        };
        let tree64 = PolarTree::new(&spec64).unwrap();
        let ch64_i8: Vec<i8> = (0..64i8)
            .map(|i| if i % 5 == 0 { -1 } else { 1 } * ((i % 7) + 1))
            .collect();
        let ch64_f32: Vec<f32> = ch64_i8.iter().map(|&v| f32::from(v) * 0.5).collect();
        assert_lists_match(&tree64, 65, &ch64_i8, Rule::MinSum);
        assert_lists_match(&tree64, 65, &ch64_f32, Rule::MinSum);
    }
}
