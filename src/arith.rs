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

/// Internal positive infinity sentinel in widened `i16` tree buffers (small-`N` `i8`).
pub(crate) const I16_POS_INF: i16 = i16::MAX;
/// Internal negative infinity sentinel in widened `i16` tree buffers (small-`N` `i8`).
pub(crate) const I16_NEG_INF: i16 = -i16::MAX;
/// Maximum finite internal `i16` magnitude (`2^15 - 2`).
pub(crate) const I16_FINITE_MAX: i16 = i16::MAX - 1;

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

    /// Returns `true` when `i8` inputs (`max_mag = 63`) fit in `i16` internal tree buffers
    /// without intermediate clipping or overflow (`len <= 512`).
    #[inline]
    pub(crate) const fn fits_i16_internal(self, len: usize) -> bool {
        match (self, len.checked_mul(63)) {
            (Self::I8, Some(prod)) => prod <= I16_FINITE_MAX as usize,
            _ => false,
        }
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

/// Summary returned by the `hard_parity_min_i32` kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct HardParityMin {
    pub(crate) parity: u8,
    pub(crate) min1: i32,
    pub(crate) min2: i32,
    pub(crate) index: usize,
}

/// Summary returned by the `hard_parity_min_i16` kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct HardParityMinI16 {
    pub(crate) parity: u8,
    pub(crate) min1: i16,
    pub(crate) min2: i16,
    pub(crate) index: usize,
}

/// Summary returned by the `hard_parity_min_f32` kernel.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct HardParityMinF32 {
    pub(crate) parity: u8,
    pub(crate) min1: f32,
    pub(crate) min2: f32,
    pub(crate) index: usize,
}

/// Ingest channel LLRs (`i8`) directly into widened `i16` root storage, returning `has_sentinels`.
#[inline]
pub(crate) fn ingest_i16<L: Llr>(channel: &[L], dst: &mut [i16]) -> bool {
    use core::any::Any;
    debug_assert_eq!(channel.len(), dst.len());
    debug_assert_eq!(TypeId::of::<L>(), TypeId::of::<i8>());
    let mut has_sentinels = false;
    for (raw, out) in channel.iter().zip(dst.iter_mut()) {
        let Some(&v) = (raw as &dyn Any).downcast_ref::<i8>() else {
            unreachable!("ingest_i16 requires i8 channel input");
        };
        let is_pos = v == 127;
        let is_neg = v == -127;
        has_sentinels |= is_pos | is_neg;
        *out = if is_pos {
            I16_POS_INF
        } else if is_neg {
            I16_NEG_INF
        } else {
            i16::from(v.clamp(-63, 63))
        };
    }
    has_sentinels
}

/// Ingest channel LLRs directly into widened `i32` root storage without float round-trips,
/// returning `has_sentinels`.
#[inline]
pub(crate) fn ingest_i32<L: Llr>(channel: &[L], dst: &mut [i32]) -> bool {
    use core::any::Any;
    debug_assert_eq!(channel.len(), dst.len());
    let tid = TypeId::of::<L>();
    let mut has_sentinels = false;
    if tid == TypeId::of::<i8>() {
        for (raw, out) in channel.iter().zip(dst.iter_mut()) {
            let Some(&v) = (raw as &dyn Any).downcast_ref::<i8>() else {
                unreachable!("TypeId verified i8");
            };
            let is_pos = v == 127;
            let is_neg = v == -127;
            has_sentinels |= is_pos | is_neg;
            *out = if is_pos {
                I32_POS_INF
            } else if is_neg {
                I32_NEG_INF
            } else {
                i32::from(v.clamp(-63, 63))
            };
        }
    } else if tid == TypeId::of::<i16>() {
        for (raw, out) in channel.iter().zip(dst.iter_mut()) {
            let Some(&v) = (raw as &dyn Any).downcast_ref::<i16>() else {
                unreachable!("TypeId verified i16");
            };
            let is_pos = v == 32_767;
            let is_neg = v == -32_767;
            has_sentinels |= is_pos | is_neg;
            *out = if is_pos {
                I32_POS_INF
            } else if is_neg {
                I32_NEG_INF
            } else {
                i32::from(v.clamp(-16_383, 16_383))
            };
        }
    } else {
        unreachable!("ingest_i32 requires i8 or i16 channel input");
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
