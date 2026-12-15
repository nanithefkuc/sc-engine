use sc_engine::tree::polar_transform_in_place;

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn fill_bits(&mut self, dst: &mut [u8]) {
        for slot in dst.iter_mut() {
            *slot = (self.next_u64() & 1) as u8;
        }
    }
}

#[test]
fn explicit_basis_vectors_g1_g2_g4_g8() {
    let mut g1 = [1u8];
    polar_transform_in_place(&mut g1);
    assert_eq!(g1, [1u8]);

    let expected_g2 = [[1u8, 0], [1, 1]];
    for (row, exp) in expected_g2.iter().enumerate() {
        let mut buf = [0u8; 2];
        buf[row] = 1;
        polar_transform_in_place(&mut buf);
        assert_eq!(&buf, exp);
    }

    let expected_g4 = [[1u8, 0, 0, 0], [1, 1, 0, 0], [1, 0, 1, 0], [1, 1, 1, 1]];
    for (row, exp) in expected_g4.iter().enumerate() {
        let mut buf = [0u8; 4];
        buf[row] = 1;
        polar_transform_in_place(&mut buf);
        assert_eq!(&buf, exp);
    }

    let expected_g8 = [
        [1u8, 0, 0, 0, 0, 0, 0, 0],
        [1, 1, 0, 0, 0, 0, 0, 0],
        [1, 0, 1, 0, 0, 0, 0, 0],
        [1, 1, 1, 1, 0, 0, 0, 0],
        [1, 0, 0, 0, 1, 0, 0, 0],
        [1, 1, 0, 0, 1, 1, 0, 0],
        [1, 0, 1, 0, 1, 0, 1, 0],
        [1, 1, 1, 1, 1, 1, 1, 1],
    ];
    for (row, exp) in expected_g8.iter().enumerate() {
        let mut buf = [0u8; 8];
        buf[row] = 1;
        polar_transform_in_place(&mut buf);
        assert_eq!(&buf, exp);
        for (col, &bit) in buf.iter().enumerate() {
            assert_eq!(bit, u8::from((row & col) == col));
        }
    }

    // Exhaustive check over all 2^N inputs for N in {1, 2, 4, 8}.
    for &n in &[1usize, 2, 4, 8] {
        for mask in 0..(1usize << n) {
            let mut u = vec![0u8; n];
            for (i, slot) in u.iter_mut().enumerate() {
                *slot = u8::from(((mask >> i) & 1) != 0);
            }
            let mut expected = vec![0u8; n];
            for (j, slot) in expected.iter_mut().enumerate() {
                let mut acc = 0u8;
                for (i, &ui) in u.iter().enumerate() {
                    if (i & j) == j {
                        acc ^= ui;
                    }
                }
                *slot = acc;
            }
            let mut x = u.clone();
            polar_transform_in_place(&mut x);
            assert_eq!(x, expected);
            polar_transform_in_place(&mut x);
            assert_eq!(x, u);
        }
    }
}

#[test]
fn involution_and_linearity_across_block_lengths() {
    let mut rng = SplitMix64(0x243f_6a88_85a3_08d3);

    for &n in &[1usize, 2, 4, 8, 16, 32, 64, 256, 1024] {
        // Basis vectors e_0 .. e_{n-1}
        for basis in 0..n {
            let mut buf = vec![0u8; n];
            buf[basis] = 1;
            polar_transform_in_place(&mut buf);
            for (col, &bit) in buf.iter().enumerate() {
                assert_eq!(bit, u8::from((basis & col) == col));
            }
            polar_transform_in_place(&mut buf);
            let mut orig = vec![0u8; n];
            orig[basis] = 1;
            assert_eq!(buf, orig);
        }

        // Fixed edge patterns and random pairs (u, v) checking G_N^2 = I and linearity.
        let mut u = vec![0u8; n];
        let mut v = vec![0u8; n];
        let mut uv = vec![0u8; n];

        for trial in 0..36 {
            match trial {
                0 => {
                    u.fill(0);
                    v.fill(1);
                }
                1 => {
                    for (i, slot) in u.iter_mut().enumerate() {
                        *slot = u8::from(i % 2 == 0);
                    }
                    for (i, slot) in v.iter_mut().enumerate() {
                        *slot = u8::from(i % 2 == 1);
                    }
                }
                2 => {
                    u.fill(1);
                    v.fill(1);
                }
                3 => {
                    for (i, slot) in u.iter_mut().enumerate() {
                        *slot = u8::from(i % 3 == 0);
                    }
                    for (i, slot) in v.iter_mut().enumerate() {
                        *slot = u8::from(i % 5 == 0);
                    }
                }
                _ => {
                    rng.fill_bits(&mut u);
                    rng.fill_bits(&mut v);
                }
            }

            for ((&ub, &vb), dst) in u.iter().zip(&v).zip(&mut uv) {
                *dst = ub ^ vb;
            }

            let mut xu = u.clone();
            let mut xv = v.clone();
            let mut xuv = uv.clone();
            polar_transform_in_place(&mut xu);
            polar_transform_in_place(&mut xv);
            polar_transform_in_place(&mut xuv);

            for ((&a, &b), &c) in xu.iter().zip(&xv).zip(&xuv) {
                assert!(a <= 1 && b <= 1 && c <= 1);
                assert_eq!(a ^ b, c, "linearity failed at n={n} trial={trial}");
            }

            polar_transform_in_place(&mut xu);
            polar_transform_in_place(&mut xv);
            polar_transform_in_place(&mut xuv);
            assert_eq!(xu, u, "involution failed for u at n={n}");
            assert_eq!(xv, v, "involution failed for v at n={n}");
            assert_eq!(xuv, uv, "involution failed for u^v at n={n}");
        }
    }
}

#[test]
#[should_panic(expected = "nonzero power of two")]
fn panic_on_empty_slice() {
    let mut empty: [u8; 0] = [];
    polar_transform_in_place(&mut empty);
}

#[test]
#[should_panic(expected = "nonzero power of two")]
fn panic_on_len_three() {
    let mut buf = [0u8, 1, 0];
    polar_transform_in_place(&mut buf);
}

#[test]
#[should_panic(expected = "nonzero power of two")]
fn panic_on_len_six() {
    let mut buf = [1u8, 0, 1, 0, 1, 0];
    polar_transform_in_place(&mut buf);
}

#[test]
#[should_panic(expected = "non-binary byte")]
fn panic_on_non_binary_byte_two() {
    let mut buf = [0u8, 1, 2, 0];
    polar_transform_in_place(&mut buf);
}

#[test]
#[should_panic(expected = "non-binary byte")]
fn panic_on_non_binary_byte_255() {
    let mut buf = [0u8; 128];
    buf[99] = 255;
    polar_transform_in_place(&mut buf);
}
