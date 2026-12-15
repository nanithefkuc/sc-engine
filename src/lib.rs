//! Successive-cancellation (SC) and list (SCL / Fast-SSCL) decoding engine
//! over natural-order binary Arıkan polar transforms.
//!
//! `sc-engine` owns successive-cancellation inference and bounded-list search
//! over `G_N = F^{⊗ n}` (`F = [[1, 0], [1, 1]]`) subject to static and causal
//! affine frozen-bit constraints:
//!
//! - Root types ([`Error`], [`Rule`], [`Traversal`], [`DecodeReport`], [`PathMetric`])
//! - [`tree`] — compiled frozen-bit & affine-constraint plans ([`tree::PolarTree`]) and [`tree::polar_transform_in_place`].
//! - [`sc`] — Successive Cancellation (SC & Fast-SSC) single-path decoders.
//! - [`scl`] — Successive Cancellation List (SCL & Fast-SSCL) with Tal–Vardy lazy stage copy and outer-check selection.

#![cfg_attr(docsrs, feature(doc_cfg))]
#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs)]

extern crate alloc;

#[cfg(feature = "std")]
extern crate std;

mod alloc_util;
mod arith;
mod error;
mod kernel;
mod math;
mod types;

#[cfg(feature = "internals")]
#[cfg_attr(docsrs, doc(cfg(feature = "internals")))]
pub mod internals;
pub mod sc;
pub mod scl;
pub mod tree;

pub use error::Error;
pub use types::{DecodeReport, PathMetric, Rule, Traversal};
