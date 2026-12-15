//! Natural-order Arıkan polar transform `x = u * F^{⊗ n}` (`F = [[1, 0], [1, 1]]`).

use crate::kernel::xor_assign_u8;

/// Apply the natural-order binary Arıkan polar transform `F^{⊗ n}` in place.
///
/// Since `F^2 = I` over GF(2), `polar_transform_in_place` is an involution: it
/// maps transform inputs `u` to codewords `x` AND recovers `u` from `x`.
///
/// # Panics
///
/// Panics if `bits.len()` is zero or not a power of two, or if any byte exceeds `1`.
#[track_caller]
pub fn polar_transform_in_place(bits: &mut [u8]) {
    let n = bits.len();
    assert!(
        n != 0 && n.is_power_of_two(),
        "polar_transform_in_place: length {n} must be a nonzero power of two"
    );
    for (idx, &b) in bits.iter().enumerate() {
        assert!(
            b <= 1,
            "polar_transform_in_place: non-binary byte {b} at coordinate {idx}"
        );
    }
    let mut half = 1usize;
    while half < n {
        for block in bits.chunks_exact_mut(half * 2) {
            let (left, right) = block.split_at_mut(half);
            xor_assign_u8(left, right);
        }
        half <<= 1;
    }
}

/// Unchecked internal involution helper for validated `0 | 1` slices of power-of-two length.
#[inline]
pub(crate) fn polar_transform_validated(bits: &mut [u8]) {
    let n = bits.len();
    let mut half = 1usize;
    while half < n {
        for block in bits.chunks_exact_mut(half * 2) {
            let (left, right) = block.split_at_mut(half);
            xor_assign_u8(left, right);
        }
        half <<= 1;
    }
}
