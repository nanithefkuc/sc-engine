//! Successive Cancellation List (SCL and Fast-SSCL) decoding over natural-order
//! binary Arıkan polar transforms.
//!
//! Provides [`SclDecoder`], reusable [`SclWorkspace`] storage backed by
//! Tal–Vardy lazy stage pools and chunked copy-on-write dynamic `u` history,
//! [`Candidate`] list iteration for outer-check selection, and sequential or
//! parallel batch decoding helpers.

mod batch;
mod candidate;
mod decoder;
mod exec;
mod fast_nodes;
mod lazy;
mod workspace;

pub use batch::decode_batch_into;
#[cfg(feature = "parallel")]
#[cfg_attr(docsrs, doc(cfg(feature = "parallel")))]
pub use batch::decode_batch_par_into;
pub use candidate::{Candidate, Candidates};
pub use decoder::SclDecoder;
pub use workspace::SclWorkspace;
