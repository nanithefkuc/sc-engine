//! Shared configuration enums, path metric reports, and decode reports.

/// Check-node and path-metric numerical rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Rule {
    /// Hardware-friendly min-sum `f` with additive bit-disagreement path metric.
    ///
    /// Supports `i8` and `i16` (widened internally to `i32` without intermediate
    /// clipping) as well as unclipped finite `f32`.
    MinSum,
    /// Exact log-domain boxplus `f` (`softmetric::ops::boxplus_exact`) and exact
    /// log-likelihood softplus path metric (`f32` only; clamped at `±1e6` per
    /// `softmetric` canonical semantics).
    Exact,
}

/// Tree traversal strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Traversal {
    /// Literal bit-by-bit recursive Arıkan traversal.
    Canonical,
    /// Specialized constituent-node shortcuts (Rate-0, Rep, Rate-1, SPC) when valid.
    ///
    /// For widened fixed-point `Rule::MinSum`, `Fast` guarantees canonical
    /// bit-identity including tie breaking via explicit ambiguity fallbacks.
    /// For `f32`, `MinSum` constituent reductions follow constituent evaluation order,
    /// and `Rule::Exact` uses canonical recursion for Rate-1 list and SPC nodes.
    Fast,
}

/// Path metric of a surviving decoded polar codeword.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PathMetric {
    /// Widened min-sum penalty in input LLR representation units (`i8`, `i16`).
    Integer(u64),
    /// Widened `f64` min-sum or exact log-likelihood metric (`f32`).
    Real(f64),
}

impl PathMetric {
    /// Convert metric to `f64`.
    #[inline]
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub const fn as_f64(&self) -> f64 {
        match *self {
            Self::Integer(v) => v as f64,
            Self::Real(v) => v,
        }
    }
}

/// Outcome metadata produced by [`crate::sc::ScDecoder`] or [`crate::scl::SclDecoder`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecodeReport {
    /// Number of surviving feasible paths at the end of decoding (`1` for SC).
    pub surviving_paths: usize,
    /// Rank (`0`-indexed in metric order) of the selected path committed to output.
    pub selected_rank: usize,
    /// Path metric of the committed decision.
    pub path_metric: PathMetric,
}
