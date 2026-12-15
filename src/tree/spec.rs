//! Transform-input frozen and causal affine constraint specifications.

/// Constraint placed on one transform-input coordinate `u_i` before `x = u * F^{⊗ n}`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrozenSpec<'a> {
    /// Unconstrained information coordinate.
    Free,
    /// Statically frozen to bit `0`.
    FrozenZero,
    /// Statically frozen to bit `1`.
    FrozenOne,
    /// Causal affine parity constraint `u_i = constant ^ xor_{j in dependencies} u_j`.
    ///
    /// Every index in `dependencies` must be strictly less than `i` and pairwise
    /// distinct. An empty slice canonicalizes to `FrozenZero` or `FrozenOne`.
    Affine {
        /// Affine constant (`false` for `0`, `true` for `1`).
        constant: bool,
        /// Strictly causal (`< i`) dependency coordinates in any order.
        dependencies: &'a [usize],
    },
}
