//! Checked layout arithmetic and fallible exact reservations (`TryReserve`).

use crate::Error;
use alloc::vec::Vec;
use core::mem::size_of;

#[inline]
pub(crate) fn checked_mul(count: usize, factor: usize) -> Result<usize, Error> {
    count
        .checked_mul(factor)
        .ok_or(Error::GeometryOverflow { count, factor })
}

pub(crate) fn try_vec_filled<T: Copy>(len: usize, fill: T) -> Result<Vec<T>, Error> {
    let bytes = checked_mul(len, size_of::<T>())?;
    let mut vec = Vec::new();
    vec.try_reserve_exact(len)
        .map_err(|_| Error::ReserveFailed { bytes })?;
    vec.resize(len, fill);
    Ok(vec)
}

pub(crate) fn try_vec_capacity<T>(cap: usize) -> Result<Vec<T>, Error> {
    let bytes = checked_mul(cap, size_of::<T>())?;
    let mut vec = Vec::new();
    vec.try_reserve_exact(cap)
        .map_err(|_| Error::ReserveFailed { bytes })?;
    Ok(vec)
}
