//! Surviving list candidate view and iterator types.

use crate::PathMetric;
use core::iter::FusedIterator;

/// One surviving decoded candidate in an [`crate::scl::SclWorkspace`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Candidate<'a> {
    /// Decoded transform-input vector `u_hat` of length `N` (`0 | 1` bytes).
    pub u_hat: &'a [u8],
    /// Decoded polar codeword `x_hat = u_hat * F^{⊗ n}` of length `N` (`0 | 1` bytes).
    pub x_hat: &'a [u8],
    /// Path metric of this candidate.
    pub path_metric: PathMetric,
}

/// Iterator over surviving decoded candidates in ascending `(path_metric, lex_rank)` order.
#[derive(Debug, Clone)]
pub struct Candidates<'a> {
    block_len: usize,
    front: usize,
    back: usize,
    u_buf: &'a [u8],
    x_buf: &'a [u8],
    metrics: &'a [PathMetric],
}

impl<'a> Candidates<'a> {
    #[inline]
    pub(crate) fn new(
        block_len: usize,
        valid_candidates: usize,
        u_buf: &'a [u8],
        x_buf: &'a [u8],
        metrics: &'a [PathMetric],
    ) -> Self {
        Self {
            block_len,
            front: 0,
            back: valid_candidates,
            u_buf,
            x_buf,
            metrics,
        }
    }

    #[inline]
    fn get(&self, idx: usize) -> Candidate<'a> {
        let start = idx * self.block_len;
        let end = start + self.block_len;
        Candidate {
            u_hat: &self.u_buf[start..end],
            x_hat: &self.x_buf[start..end],
            path_metric: self.metrics[idx],
        }
    }
}

impl<'a> Iterator for Candidates<'a> {
    type Item = Candidate<'a>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.front < self.back {
            let item = self.get(self.front);
            self.front += 1;
            Some(item)
        } else {
            None
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.back - self.front;
        (rem, Some(rem))
    }
}

impl DoubleEndedIterator for Candidates<'_> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        if self.front < self.back {
            self.back -= 1;
            Some(self.get(self.back))
        } else {
            None
        }
    }
}

impl ExactSizeIterator for Candidates<'_> {
    #[inline]
    fn len(&self) -> usize {
        self.back - self.front
    }
}

impl FusedIterator for Candidates<'_> {}
