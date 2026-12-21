//! Reusable pre-allocated workspace for [`super::ScDecoder`].

use crate::Rule;
use crate::arith::LlrKind;
use alloc::vec::Vec;
use core::fmt;
use core::marker::PhantomData;

/// Pre-allocated single-path SC decoding workspace parameterized by channel LLR type `L`.
///
/// Created via [`super::ScDecoder::workspace`] and reusable across any
/// [`crate::tree::PolarTree`] with matching block length `N`, [`Rule`], and
/// channel LLR representation `L`.
pub struct ScWorkspace<L> {
    pub(crate) len: usize,
    pub(crate) rule: Rule,
    pub(crate) kind: LlrKind,
    pub(crate) has_output: bool,
    pub(crate) alpha_i16: Vec<i16>,
    pub(crate) alpha_i32: Vec<i32>,
    pub(crate) alpha_f32: Vec<f32>,
    pub(crate) u_buf: Vec<u8>,
    pub(crate) x_buf: Vec<u8>,
    _marker: PhantomData<fn() -> L>,
}

impl<L> ScWorkspace<L> {
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        len: usize,
        rule: Rule,
        kind: LlrKind,
        alpha_i16: Vec<i16>,
        alpha_i32: Vec<i32>,
        alpha_f32: Vec<f32>,
        u_buf: Vec<u8>,
        x_buf: Vec<u8>,
    ) -> Self {
        Self {
            len,
            rule,
            kind,
            has_output: false,
            alpha_i16,
            alpha_i32,
            alpha_f32,
            u_buf,
            x_buf,
            _marker: PhantomData,
        }
    }

    /// Transform-input bits `u_hat` (`N` bytes in `{0, 1}`) from the most recent
    /// successful decode, or `None` before decoding or after [`crate::Error::EmptySupport`].
    #[inline]
    #[must_use]
    pub fn u_hat(&self) -> Option<&[u8]> {
        if self.has_output {
            Some(&self.u_buf)
        } else {
            None
        }
    }

    /// Codeword bits `x_hat = u_hat * G_N` (`N` bytes in `{0, 1}`) from the most
    /// recent successful decode, or `None` before decoding or after [`crate::Error::EmptySupport`].
    #[inline]
    #[must_use]
    pub fn x_hat(&self) -> Option<&[u8]> {
        if self.has_output {
            Some(&self.x_buf)
        } else {
            None
        }
    }
}

impl<L> Clone for ScWorkspace<L> {
    fn clone(&self) -> Self {
        Self {
            len: self.len,
            rule: self.rule,
            kind: self.kind,
            has_output: self.has_output,
            alpha_i16: self.alpha_i16.clone(),
            alpha_i32: self.alpha_i32.clone(),
            alpha_f32: self.alpha_f32.clone(),
            u_buf: self.u_buf.clone(),
            x_buf: self.x_buf.clone(),
            _marker: PhantomData,
        }
    }
}

impl<L> fmt::Debug for ScWorkspace<L> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ScWorkspace")
            .field("len", &self.len)
            .field("rule", &self.rule)
            .field("kind", &self.kind)
            .field("has_output", &self.has_output)
            .finish_non_exhaustive()
    }
}
