//! Single-path Successive Cancellation (SC and Fast-SSC) decoding.
//!
//! Provides [`ScDecoder`], reusable pre-allocated [`ScWorkspace`] buffers,
//! single-frame decoding via [`ScDecoder::decode_into`], and multi-frame
//! batch entry points ([`decode_batch_into`] and parallel `decode_batch_par_into`
//! behind the `parallel` feature).

mod batch;
mod decoder;
mod exec;
mod workspace;

pub use batch::decode_batch_into;
#[cfg(feature = "parallel")]
#[cfg_attr(docsrs, doc(cfg(feature = "parallel")))]
pub use batch::decode_batch_par_into;
pub use decoder::ScDecoder;
pub use workspace::ScWorkspace;
