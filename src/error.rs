//! Errors returned by `PolarTree`, `ScDecoder`, and `SclDecoder`.

use core::fmt;

/// Structural or data-dependent decoding error returned by `sc-engine`.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// Block length `N` is zero or not a power of two.
    InvalidLength {
        /// Supplied block length.
        len: usize,
    },
    /// Requested SCL list size is zero or exceeds supported storage capacity (`1..=65535`).
    InvalidListSize {
        /// Supplied list size `L`.
        size: usize,
    },
    /// An affine frozen constraint references `dependency >= target`.
    NonCausalDependency {
        /// Constrained transform-input index.
        target: usize,
        /// Invalid non-causal dependency coordinate.
        dependency: usize,
    },
    /// An affine frozen constraint repeats `dependency`.
    DuplicateDependency {
        /// Constrained transform-input index.
        target: usize,
        /// Repeated dependency coordinate.
        dependency: usize,
    },
    /// Exact log-domain boxplus decoding was requested for a fixed-point (`i8`/`i16`) workspace.
    UnsupportedRule,
    /// Checked geometry, CSR table, arithmetic bound, or workspace byte layout overflows.
    GeometryOverflow {
        /// Primary item count.
        count: usize,
        /// Multiplicative factor or per-item bound.
        factor: usize,
    },
    /// Fallible workspace reservation failed.
    ReserveFailed {
        /// Byte count requested for allocation.
        bytes: usize,
    },
    /// All surviving paths violated hard known-bit (`±INFINITY`) or frozen constraints.
    EmptySupport {
        /// Transform-input coordinate where surviving support vanished.
        bit: usize,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidLength { len } => {
                write!(f, "polar block length {len} must be a nonzero power of two")
            }
            Self::InvalidListSize { size } => {
                write!(f, "SCL list size {size} must lie in 1..=65535")
            }
            Self::NonCausalDependency { target, dependency } => {
                write!(
                    f,
                    "affine frozen constraint at bit {target} references non-causal dependency {dependency}"
                )
            }
            Self::DuplicateDependency { target, dependency } => {
                write!(
                    f,
                    "affine frozen constraint at bit {target} repeats dependency {dependency}"
                )
            }
            Self::UnsupportedRule => {
                write!(f, "Rule::Exact requires f32 LLR observations")
            }
            Self::GeometryOverflow { count, factor } => {
                write!(
                    f,
                    "geometry {count} * {factor} overflows representable capacity"
                )
            }
            Self::ReserveFailed { bytes } => {
                write!(f, "failed to reserve {bytes} bytes for decoder workspace")
            }
            Self::EmptySupport { bit } => {
                write!(f, "no feasible polar path survived past bit {bit}")
            }
        }
    }
}

impl core::error::Error for Error {}
