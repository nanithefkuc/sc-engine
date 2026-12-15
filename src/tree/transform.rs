//! Natural-order Arıkan polar transform `x = u * F^{⊗ n}` (`F = [[1, 0], [1, 1]]`).

use crate::kernel::xor_assign_u8;

#[inline]
const fn swar_g8(mut w: u64) -> u64 {
    w ^= (w >> 8) & 0x00ff_00ff_00ff_00ff;
    w ^= (w >> 16) & 0x0000_ffff_0000_ffff;
    w ^ (w >> 32)
}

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
    polar_transform_validated(bits);
}

/// Unchecked internal involution helper for validated `0 | 1` slices of power-of-two length.
#[inline]
pub(crate) fn polar_transform_validated(bits: &mut [u8]) {
    let n = bits.len();
    debug_assert!(n != 0 && n.is_power_of_two());
    if n <= 4 {
        match bits {
            [b0, b1] => *b0 ^= *b1,
            [b0, b1, b2, b3] => {
                let t2 = *b2 ^ *b3;
                *b0 = (*b0 ^ *b1) ^ t2;
                *b1 ^= *b3;
                *b2 = t2;
            }
            _ => {}
        }
        return;
    }

    if n == 8 {
        let (chunks8, _) = bits.as_chunks_mut::<8>();
        if let [chunk] = chunks8 {
            *chunk = swar_g8(u64::from_le_bytes(*chunk)).to_le_bytes();
        }
        return;
    }

    let (chunks16, _) = bits.as_chunks_mut::<16>();
    for chunk in chunks16 {
        let (halves, _) = chunk.as_chunks_mut::<8>();
        if let [left, right] = halves {
            let wl = swar_g8(u64::from_le_bytes(*left));
            let wr = swar_g8(u64::from_le_bytes(*right));
            *left = (wl ^ wr).to_le_bytes();
            *right = wr.to_le_bytes();
        }
    }

    if n >= 32 {
        let (blocks32, _) = bits.as_chunks_mut::<32>();
        for block in blocks32 {
            let (halves, _) = block.as_chunks_mut::<8>();
            if let [l0, l1, r0, r1] = halves {
                let w0 = u64::from_ne_bytes(*l0) ^ u64::from_ne_bytes(*r0);
                let w1 = u64::from_ne_bytes(*l1) ^ u64::from_ne_bytes(*r1);
                *l0 = w0.to_ne_bytes();
                *l1 = w1.to_ne_bytes();
            }
        }
    }

    if n >= 64 {
        let (blocks64, _) = bits.as_chunks_mut::<64>();
        for block in blocks64 {
            let (halves, _) = block.as_chunks_mut::<8>();
            if let [l0, l1, l2, l3, r0, r1, r2, r3] = halves {
                *l0 = (u64::from_ne_bytes(*l0) ^ u64::from_ne_bytes(*r0)).to_ne_bytes();
                *l1 = (u64::from_ne_bytes(*l1) ^ u64::from_ne_bytes(*r1)).to_ne_bytes();
                *l2 = (u64::from_ne_bytes(*l2) ^ u64::from_ne_bytes(*r2)).to_ne_bytes();
                *l3 = (u64::from_ne_bytes(*l3) ^ u64::from_ne_bytes(*r3)).to_ne_bytes();
            }
        }
    }

    let mut half = 64usize;
    while half < n {
        for block in bits.chunks_exact_mut(half * 2) {
            let (left, right) = block.split_at_mut(half);
            xor_assign_u8(left, right);
        }
        half <<= 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    fn reference_polar_transform(bits: &mut [u8]) {
        let n = bits.len();
        let mut half = 1usize;
        while half < n {
            for block in bits.chunks_exact_mut(half * 2) {
                let (left, right) = block.split_at_mut(half);
                for (l, r) in left.iter_mut().zip(right.iter()) {
                    *l ^= *r;
                }
            }
            half <<= 1;
        }
    }

    #[test]
    fn swar_matches_reference_loop_across_lengths() {
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        for &n in &[1usize, 2, 4, 8, 16, 32, 64, 256, 1024] {
            for trial in 0..16 {
                let mut input = vec![0u8; n];
                for (i, slot) in input.iter_mut().enumerate() {
                    if trial == 0 {
                        *slot = u8::from(i % 2 == 0);
                    } else if trial == 1 {
                        *slot = 1;
                    } else {
                        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                        *slot = ((seed >> 63) & 1) as u8;
                    }
                }
                let mut got = input.clone();
                let mut expected = input.clone();
                polar_transform_in_place(&mut got);
                reference_polar_transform(&mut expected);
                assert_eq!(got, expected, "mismatch at n={n} trial={trial}");
                polar_transform_validated(&mut got);
                assert_eq!(got, input, "involution mismatch at n={n} trial={trial}");
            }
        }
    }
}
