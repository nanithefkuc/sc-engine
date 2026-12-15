//! Internal widened tree representations and channel ingestion bounds.

use crate::Error;
use core::any::TypeId;
use softmetric::llr::Llr;

/// Internal positive infinity sentinel in widened `i32` tree buffers.
pub(crate) const I32_POS_INF: i32 = i32::MAX;
/// Internal negative infinity sentinel in widened `i32` tree buffers.
pub(crate) const I32_NEG_INF: i32 = -i32::MAX;
/// Maximum finite internal `i32` magnitude (`2^31 - 2`).
pub(crate) const I32_FINITE_MAX: i32 = i32::MAX - 1;

/// Sealed input LLR representation discriminator (`i8`, `i16`, `f32`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LlrKind {
    I8,
    I16,
    F32,
}

impl LlrKind {
    #[inline]
    pub(crate) fn of<L: Llr>() -> Self {
        let tid = TypeId::of::<L>();
        if tid == TypeId::of::<i8>() {
            Self::I8
        } else if tid == TypeId::of::<i16>() {
            Self::I16
        } else if tid == TypeId::of::<f32>() {
            Self::F32
        } else {
            unreachable!("softmetric::llr::Llr is sealed to i8, i16, f32")
        }
    }

    #[inline]
    pub(crate) const fn max_mag_i32(self) -> Option<usize> {
        match self {
            Self::I8 => Some(63),
            Self::I16 => Some(16_383),
            Self::F32 => None,
        }
    }

    #[inline]
    pub(crate) const fn is_integer(self) -> bool {
        matches!(self, Self::I8 | Self::I16)
    }

    /// Verify that `len * max_mag` fits inside `I32_FINITE_MAX` so no finite `g` step can overflow `i32`.
    pub(crate) fn check_widened_bound(self, len: usize) -> Result<(), Error> {
        if let Some(factor) = self.max_mag_i32() {
            let max_bound = I32_FINITE_MAX as usize;
            let prod = len
                .checked_mul(factor)
                .ok_or(Error::GeometryOverflow { count: len, factor })?;
            if prod > max_bound {
                return Err(Error::GeometryOverflow { count: len, factor });
            }
        }
        Ok(())
    }
}

/// Summary returned by the `hard_parity_min_i32` / `hard_parity_min_f32` kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct HardParityMin {
    pub(crate) parity: u8,
    pub(crate) min1: i32,
    pub(crate) min2: i32,
    pub(crate) index: usize,
}

/// Ingest channel LLRs into widened `i32` root storage, returning `has_sentinels`.
pub(crate) fn ingest_i32<L: Llr>(channel: &[L], dst: &mut [i32]) -> bool {
    debug_assert_eq!(channel.len(), dst.len());
    let mut has_sentinels = false;
    for (&raw, out) in channel.iter().zip(dst.iter_mut()) {
        let c = raw.canonicalize();
        if c.is_infinite() {
            has_sentinels = true;
            *out = if c.is_negative() {
                I32_NEG_INF
            } else {
                I32_POS_INF
            };
        } else {
            #[allow(clippy::cast_possible_truncation)]
            {
                *out = c.to_f32() as i32;
            }
        }
    }
    has_sentinels
}

/// Ingest channel LLRs into canonical `f32` root storage, returning `has_sentinels`.
pub(crate) fn ingest_f32<L: Llr>(channel: &[L], dst: &mut [f32]) -> bool {
    debug_assert_eq!(channel.len(), dst.len());
    let mut has_sentinels = false;
    for (&raw, out) in channel.iter().zip(dst.iter_mut()) {
        let v = raw.to_f32();
        if v.is_infinite() {
            has_sentinels = true;
        }
        *out = if v == 0.0 { 0.0 } else { v };
    }
    has_sentinels
}
