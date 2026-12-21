//! Compilation of `FrozenSpec` slices into flat constituent schedules and CSR dynamic graphs.

use crate::Error;
use crate::alloc_util::{checked_mul, try_vec_capacity, try_vec_filled};
use crate::tree::FrozenSpec;
use crate::tree::transform::polar_transform_validated;
use alloc::boxed::Box;
use alloc::vec::Vec;

/// Leaf constraint stored in compiled plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LeafKind {
    Free,
    Static(u8),
    Dynamic {
        constant: u8,
        dep_start: u32,
        dep_len: u32,
    },
}

/// Classification of a binary-tree node during bottom-up constituent detection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NodeKind {
    Internal,
    Rate0,
    Rep,
    Rate1,
    Spc {
        parity: u8,
    },
    /// `(Static^{M-2}, Free^2)`, `M >= 4`: two independent repetition groups on `j & 1`.
    Type1,
    /// `(Static^{M-3}, Free^3)`, `M >= 8`: even-parity 4-tuple on `j & 3`.
    Type2,
    /// `(Static^2, Free^{M-2})`, `M >= 8`: two independent SPCs on `j & 1`.
    Type3 {
        p_even: u8,
        p_odd: u8,
    },
    /// `(Static^3, Free^{M-3})`, `M >= 8`: four coupled SPCs on `j & 3` (`s0 | s1<<1 | s2<<2`).
    Type4 {
        parities: u8,
    },
    /// `(Static^{M-4}, Free^4)`, `M >= 8`: four independent repetition groups on `j & 3`.
    Type5,
}

const FLAG_ALL_ZERO_BETA: u8 = 1 << 0;
const FLAG_NEEDS_U_UPDATE: u8 = 1 << 1;
const FLAG_ZERO_REP_BETA0: u8 = 1 << 2;

/// Compiled node entry in the flat 1-based heap array `nodes[1..2*N]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CompiledNode {
    pub(crate) kind: NodeKind,
    flags: u8,
    /// Start offset into `const_betas` for maximal `Rate0`/`Rep` nodes (`0` otherwise).
    pub(crate) beta_offset: u32,
}

impl CompiledNode {
    #[inline]
    pub(crate) const fn is_all_zero_beta(self) -> bool {
        (self.flags & FLAG_ALL_ZERO_BETA) != 0
    }

    #[inline]
    pub(crate) const fn needs_u_update(self) -> bool {
        (self.flags & FLAG_NEEDS_U_UPDATE) != 0
    }

    #[inline]
    pub(crate) const fn is_zero_rep_beta0(self) -> bool {
        (self.flags & FLAG_ZERO_REP_BETA0) != 0
    }
}

/// Diagnostic counts of maximal fast constituent nodes (exposed via `internals`).
#[cfg_attr(not(feature = "internals"), allow(dead_code))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TreeStats {
    pub(crate) length: usize,
    pub(crate) free_count: usize,
    pub(crate) dynamic_count: usize,
    pub(crate) rate0_nodes: usize,
    pub(crate) rep_nodes: usize,
    pub(crate) rate1_nodes: usize,
    pub(crate) spc_nodes: usize,
}

/// Immutable compiled frozen-bit & affine-constraint plan for a polar transform of length `N = 2^n`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PolarTree {
    len: usize,
    stages: u32,
    free_count: usize,
    dynamic_count: usize,
    leaves: Box<[LeafKind]>,
    dyn_deps: Box<[u32]>,
    referenced_by_dynamic: Box<[bool]>,
    nodes: Box<[CompiledNode]>,
    const_betas: Box<[u8]>,
}

impl PolarTree {
    /// Validate and compile a frozen-bit specification into an immutable tree plan.
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidLength`] if `spec.len()` is zero or not a power of two.
    /// - [`Error::NonCausalDependency`] if any `Affine` dependency is `>= target`.
    /// - [`Error::DuplicateDependency`] if any `Affine` constraint repeats a dependency.
    /// - [`Error::GeometryOverflow`] if total length, node table, or dependency counts exceed bounds.
    /// - [`Error::ReserveFailed`] if fallible workspace allocation fails.
    pub fn new(spec: &[FrozenSpec<'_>]) -> Result<Self, Error> {
        let len = spec.len();
        if len == 0 || !len.is_power_of_two() {
            return Err(Error::InvalidLength { len });
        }
        let stages = len.trailing_zeros();
        let node_count = checked_mul(len, 2)?;
        u32::try_from(len).map_err(|_| Error::GeometryOverflow {
            count: len,
            factor: 1,
        })?;

        let mut leaves = try_vec_filled(len, LeafKind::Free)?;
        let mut dyn_deps = Vec::<u32>::new();
        let mut sorted_scratch = Vec::<usize>::new();
        let mut free_count = 0usize;
        let mut dynamic_count = 0usize;

        for (target, &entry) in spec.iter().enumerate() {
            match entry {
                FrozenSpec::Free => {
                    leaves[target] = LeafKind::Free;
                    free_count += 1;
                }
                FrozenSpec::FrozenZero => {
                    leaves[target] = LeafKind::Static(0);
                }
                FrozenSpec::FrozenOne => {
                    leaves[target] = LeafKind::Static(1);
                }
                FrozenSpec::Affine {
                    constant,
                    dependencies,
                } => {
                    let const_bit = u8::from(constant);
                    if dependencies.is_empty() {
                        leaves[target] = LeafKind::Static(const_bit);
                        continue;
                    }
                    sorted_scratch.clear();
                    sorted_scratch
                        .try_reserve(dependencies.len())
                        .map_err(|_| Error::ReserveFailed {
                            bytes: core::mem::size_of_val(dependencies),
                        })?;
                    for &dep in dependencies {
                        if dep >= target {
                            return Err(Error::NonCausalDependency {
                                target,
                                dependency: dep,
                            });
                        }
                        sorted_scratch.push(dep);
                    }
                    sorted_scratch.sort_unstable();
                    for w in sorted_scratch.windows(2) {
                        if w[0] == w[1] {
                            return Err(Error::DuplicateDependency {
                                target,
                                dependency: w[0],
                            });
                        }
                    }
                    let dep_start =
                        u32::try_from(dyn_deps.len()).map_err(|_| Error::GeometryOverflow {
                            count: dyn_deps.len(),
                            factor: 1,
                        })?;
                    let dep_len = u32::try_from(sorted_scratch.len()).map_err(|_| {
                        Error::GeometryOverflow {
                            count: sorted_scratch.len(),
                            factor: 1,
                        }
                    })?;
                    let needed_bytes = sorted_scratch.len() * core::mem::size_of::<u32>();
                    dyn_deps.try_reserve(sorted_scratch.len()).map_err(|_| {
                        Error::ReserveFailed {
                            bytes: needed_bytes,
                        }
                    })?;
                    for &dep in &sorted_scratch {
                        dyn_deps.push(dep as u32);
                    }
                    leaves[target] = LeafKind::Dynamic {
                        constant: const_bit,
                        dep_start,
                        dep_len,
                    };
                    dynamic_count += 1;
                }
            }
        }

        let has_dynamic = dynamic_count > 0;
        let referenced_by_dynamic = if has_dynamic {
            let mut refs = try_vec_filled(len, false)?;
            for &dep in &dyn_deps {
                refs[dep as usize] = true;
            }
            refs
        } else {
            Vec::new()
        };

        let mut nodes = try_vec_filled(
            node_count,
            CompiledNode {
                kind: NodeKind::Internal,
                flags: 0,
                beta_offset: 0,
            },
        )?;

        // Stage 0 leaves live at heap indices `len..(2 * len)`.
        for i in 0..len {
            let (kind, is_all_zero_beta) = match leaves[i] {
                LeafKind::Free => (NodeKind::Rate1, false),
                LeafKind::Static(v) => (NodeKind::Rate0, v == 0),
                LeafKind::Dynamic { .. } => (NodeKind::Internal, false),
            };
            let mut flags = if is_all_zero_beta {
                FLAG_ALL_ZERO_BETA
            } else {
                0
            };
            if has_dynamic && referenced_by_dynamic[i] {
                flags |= FLAG_NEEDS_U_UPDATE;
            }
            nodes[len + i] = CompiledNode {
                kind,
                flags,
                beta_offset: 0,
            };
        }

        // Bottom-up merge for stages `s = 1..=stages`.
        for s in 1..=stages {
            let blocks = len >> s;
            for block in 0..blocks {
                let id = blocks + block;
                let left = nodes[id * 2];
                let right = nodes[id * 2 + 1];
                let mut flags = if left.needs_u_update() || right.needs_u_update() {
                    FLAG_NEEDS_U_UPDATE
                } else {
                    0
                };
                let (kind, extra_flags) = match (left.kind, right.kind) {
                    (NodeKind::Rate0, NodeKind::Rate0) => (
                        NodeKind::Rate0,
                        if left.is_all_zero_beta() && right.is_all_zero_beta() {
                            FLAG_ALL_ZERO_BETA
                        } else {
                            0
                        },
                    ),
                    (NodeKind::Rate1, NodeKind::Rate1) => (NodeKind::Rate1, 0),
                    (NodeKind::Rate0, NodeKind::Rep) => (
                        NodeKind::Rep,
                        if left.is_all_zero_beta() && right.is_zero_rep_beta0() {
                            FLAG_ZERO_REP_BETA0
                        } else {
                            0
                        },
                    ),
                    (NodeKind::Rate0, NodeKind::Rate1) if s == 1 => (
                        NodeKind::Rep,
                        if left.is_all_zero_beta() {
                            FLAG_ZERO_REP_BETA0
                        } else {
                            0
                        },
                    ),
                    (NodeKind::Rate0, NodeKind::Rate1) if s == 2 => (
                        NodeKind::Type1,
                        if left.is_all_zero_beta() {
                            FLAG_ZERO_REP_BETA0
                        } else {
                            0
                        },
                    ),
                    (NodeKind::Rate0, NodeKind::Type1) if s >= 3 => (
                        NodeKind::Type1,
                        if left.is_all_zero_beta() && right.is_zero_rep_beta0() {
                            FLAG_ZERO_REP_BETA0
                        } else {
                            0
                        },
                    ),
                    (NodeKind::Rep, NodeKind::Rate1) if s == 2 => {
                        let start = block << s;
                        let parity = match leaves[start] {
                            LeafKind::Static(p) => p,
                            _ => unreachable!("Rep leaf 0 at M=4 must be static"),
                        };
                        (NodeKind::Spc { parity }, 0)
                    }
                    (NodeKind::Spc { parity }, NodeKind::Rate1) if s >= 3 => {
                        (NodeKind::Spc { parity }, 0)
                    }
                    (NodeKind::Rate0, NodeKind::Spc { parity }) if s == 3 => (
                        NodeKind::Type2,
                        if left.is_all_zero_beta() && parity == 0 {
                            FLAG_ZERO_REP_BETA0
                        } else {
                            0
                        },
                    ),
                    (NodeKind::Rate0, NodeKind::Type2) if s >= 4 => (
                        NodeKind::Type2,
                        if left.is_all_zero_beta() && right.is_zero_rep_beta0() {
                            FLAG_ZERO_REP_BETA0
                        } else {
                            0
                        },
                    ),
                    (NodeKind::Type1, NodeKind::Rate1) if s == 3 => {
                        let start = block << s;
                        let (s0, s1) = match (leaves[start], leaves[start + 1]) {
                            (LeafKind::Static(a), LeafKind::Static(b)) => (a, b),
                            _ => unreachable!("Type1 prefix leaves 0..2 must be static"),
                        };
                        (
                            NodeKind::Type3 {
                                p_even: s0 ^ s1,
                                p_odd: s1,
                            },
                            0,
                        )
                    }
                    (NodeKind::Type3 { p_even, p_odd }, NodeKind::Rate1) if s >= 4 => {
                        (NodeKind::Type3 { p_even, p_odd }, 0)
                    }
                    (NodeKind::Rep, NodeKind::Rate1) if s == 3 => {
                        let start = block << s;
                        let (s0, s1, s2) =
                            match (leaves[start], leaves[start + 1], leaves[start + 2]) {
                                (LeafKind::Static(a), LeafKind::Static(b), LeafKind::Static(c)) => {
                                    (a, b, c)
                                }
                                _ => unreachable!("Rep(4) prefix leaves 0..3 must be static"),
                            };
                        (
                            NodeKind::Type4 {
                                parities: s0 | (s1 << 1) | (s2 << 2),
                            },
                            0,
                        )
                    }
                    (NodeKind::Type4 { parities }, NodeKind::Rate1) if s >= 4 => {
                        (NodeKind::Type4 { parities }, 0)
                    }
                    (NodeKind::Rate0, NodeKind::Rate1) if s == 3 => (
                        NodeKind::Type5,
                        if left.is_all_zero_beta() {
                            FLAG_ZERO_REP_BETA0
                        } else {
                            0
                        },
                    ),
                    (NodeKind::Rate0, NodeKind::Type5) if s >= 4 => (
                        NodeKind::Type5,
                        if left.is_all_zero_beta() && right.is_zero_rep_beta0() {
                            FLAG_ZERO_REP_BETA0
                        } else {
                            0
                        },
                    ),
                    _ => (NodeKind::Internal, 0),
                };
                flags |= extra_flags;
                nodes[id] = CompiledNode {
                    kind,
                    flags,
                    beta_offset: 0,
                };
            }
        }

        // Precompute `beta_c = u_c * G_M` for every maximal collapsed `Rate0` and `Rep` node.
        let mut const_betas = try_vec_capacity::<u8>(len)?;
        fill_maximal_const_betas(1, 0, len, &leaves, &mut nodes, &mut const_betas)?;

        Ok(Self {
            len,
            stages,
            free_count,
            dynamic_count,
            leaves: leaves.into_boxed_slice(),
            dyn_deps: dyn_deps.into_boxed_slice(),
            referenced_by_dynamic: referenced_by_dynamic.into_boxed_slice(),
            nodes: nodes.into_boxed_slice(),
            const_betas: const_betas.into_boxed_slice(),
        })
    }

    /// Block length `N`.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `false` (`PolarTree` length is always a nonzero power of two).
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        false
    }

    /// Number of recursive polar stages `n = log2(N)`.
    #[inline]
    #[must_use]
    pub const fn stages(&self) -> u32 {
        self.stages
    }

    /// Number of unconstrained information bits `K`.
    #[inline]
    #[must_use]
    pub const fn free_count(&self) -> usize {
        self.free_count
    }

    /// Number of causal dynamic affine constraints.
    #[inline]
    #[must_use]
    pub const fn dynamic_count(&self) -> usize {
        self.dynamic_count
    }

    /// Whether any dynamic affine constraints exist.
    #[inline]
    #[must_use]
    pub const fn has_dynamic(&self) -> bool {
        self.dynamic_count > 0
    }

    #[inline]
    pub(crate) fn leaves(&self) -> &[LeafKind] {
        &self.leaves
    }

    #[inline]
    pub(crate) fn dyn_deps(&self) -> &[u32] {
        &self.dyn_deps
    }

    #[inline]
    pub(crate) fn node(&self, node_id: usize) -> CompiledNode {
        self.nodes[node_id]
    }

    #[inline]
    pub(crate) fn const_beta(&self, node_id: usize, size: usize) -> &[u8] {
        let start = self.nodes[node_id].beta_offset as usize;
        &self.const_betas[start..start + size]
    }

    #[cfg_attr(not(feature = "internals"), allow(dead_code))]
    #[must_use]
    pub(crate) fn stats(&self) -> TreeStats {
        let mut s = TreeStats {
            length: self.len,
            free_count: self.free_count,
            dynamic_count: self.dynamic_count,
            rate0_nodes: 0,
            rep_nodes: 0,
            rate1_nodes: 0,
            spc_nodes: 0,
        };
        collect_stats(1, &self.nodes, &mut s);
        s
    }
}

fn collect_stats(node_id: usize, nodes: &[CompiledNode], stats: &mut TreeStats) {
    match nodes[node_id].kind {
        NodeKind::Rate0 => stats.rate0_nodes += 1,
        NodeKind::Rep => stats.rep_nodes += 1,
        NodeKind::Rate1 => stats.rate1_nodes += 1,
        NodeKind::Spc { .. } => stats.spc_nodes += 1,
        NodeKind::Type1
        | NodeKind::Type2
        | NodeKind::Type3 { .. }
        | NodeKind::Type4 { .. }
        | NodeKind::Type5 => {}
        NodeKind::Internal => {
            if node_id * 2 < nodes.len() {
                collect_stats(node_id * 2, nodes, stats);
                collect_stats(node_id * 2 + 1, nodes, stats);
            }
        }
    }
}

fn fill_maximal_const_betas(
    node_id: usize,
    offset: usize,
    size: usize,
    leaves: &[LeafKind],
    nodes: &mut [CompiledNode],
    const_betas: &mut Vec<u8>,
) -> Result<(), Error> {
    match nodes[node_id].kind {
        NodeKind::Rate0 | NodeKind::Rep | NodeKind::Type1 | NodeKind::Type2 | NodeKind::Type5 => {
            let start = u32::try_from(const_betas.len()).map_err(|_| Error::GeometryOverflow {
                count: const_betas.len(),
                factor: 1,
            })?;
            const_betas.resize(const_betas.len() + size, 0);
            let dst = &mut const_betas[start as usize..start as usize + size];
            for i in 0..size {
                dst[i] = match leaves[offset + i] {
                    LeafKind::Static(v) => v,
                    LeafKind::Free => 0,
                    LeafKind::Dynamic { .. } => unreachable!(),
                };
            }
            polar_transform_validated(dst);
            nodes[node_id].beta_offset = start;
        }
        NodeKind::Rate1 | NodeKind::Spc { .. } => {}
        NodeKind::Internal | NodeKind::Type3 { .. } | NodeKind::Type4 { .. } => {
            if size > 1 {
                let half = size / 2;
                fill_maximal_const_betas(node_id * 2, offset, half, leaves, nodes, const_betas)?;
                fill_maximal_const_betas(
                    node_id * 2 + 1,
                    offset + half,
                    half,
                    leaves,
                    nodes,
                    const_betas,
                )?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tree::polar_transform_in_place;

    #[test]
    fn natural_order_basis_matrices_g1_g2_g4_g8() {
        let mut u1 = [1u8];
        polar_transform_in_place(&mut u1);
        assert_eq!(u1, [1]);

        let expected_g4 = [[1u8, 0, 0, 0], [1, 1, 0, 0], [1, 0, 1, 0], [1, 1, 1, 1]];
        for (row, exp) in expected_g4.iter().enumerate() {
            let mut buf = [0u8; 4];
            buf[row] = 1;
            polar_transform_in_place(&mut buf);
            assert_eq!(&buf, exp);
            polar_transform_in_place(&mut buf);
            let mut orig = [0u8; 4];
            orig[row] = 1;
            assert_eq!(buf, orig);
        }

        let mut u8_last = [0u8; 8];
        u8_last[7] = 1;
        polar_transform_in_place(&mut u8_last);
        assert_eq!(u8_last, [1u8; 8]);
    }

    #[test]
    fn compile_static_and_dynamic_trees() {
        // Length 8: [0, 0, 0, F, 0, F, F, F] -> Rep(4) + SPC(4)
        let spec = [
            FrozenSpec::FrozenZero,
            FrozenSpec::FrozenZero,
            FrozenSpec::FrozenZero,
            FrozenSpec::Free,
            FrozenSpec::FrozenZero,
            FrozenSpec::Free,
            FrozenSpec::Free,
            FrozenSpec::Free,
        ];
        let tree = PolarTree::new(&spec).unwrap();
        let st = tree.stats();
        assert_eq!(st.length, 8);
        assert_eq!(st.free_count, 4);
        assert_eq!(st.rep_nodes, 1);
        assert_eq!(st.spc_nodes, 1);
        assert_eq!(st.rate0_nodes, 0);
        assert_eq!(st.rate1_nodes, 0);

        // Dynamic affine preventing collapse of right half, referencing leaf 3 in left Rep(4)!
        let spec_dyn = [
            FrozenSpec::FrozenZero,
            FrozenSpec::FrozenZero,
            FrozenSpec::FrozenZero,
            FrozenSpec::Free,
            FrozenSpec::Affine {
                constant: true,
                dependencies: &[3],
            },
            FrozenSpec::Free,
            FrozenSpec::Free,
            FrozenSpec::Free,
        ];
        let dyn_tree = PolarTree::new(&spec_dyn).unwrap();
        assert!(dyn_tree.has_dynamic());
        assert_eq!(dyn_tree.node(2).kind, NodeKind::Rep);
        assert!(dyn_tree.node(2).needs_u_update());
        assert!(dyn_tree.node(2).is_zero_rep_beta0());
        assert!(core::mem::size_of::<CompiledNode>() == 8);
    }

    #[test]
    fn invalid_tree_errors() {
        assert_eq!(
            PolarTree::new(&[]).unwrap_err(),
            Error::InvalidLength { len: 0 }
        );
        assert_eq!(
            PolarTree::new(&[FrozenSpec::Free; 3]).unwrap_err(),
            Error::InvalidLength { len: 3 }
        );
        assert_eq!(
            PolarTree::new(&[
                FrozenSpec::Affine {
                    constant: false,
                    dependencies: &[0]
                },
                FrozenSpec::Free,
            ])
            .unwrap_err(),
            Error::NonCausalDependency {
                target: 0,
                dependency: 0
            }
        );
        assert_eq!(
            PolarTree::new(&[
                FrozenSpec::Free,
                FrozenSpec::Affine {
                    constant: false,
                    dependencies: &[0, 0]
                },
            ])
            .unwrap_err(),
            Error::DuplicateDependency {
                target: 1,
                dependency: 0
            }
        );
    }
}
