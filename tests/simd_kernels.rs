#![cfg(feature = "internals")]

use sc_engine::internals::{
    active_backend, f_min_sum_f32, f_min_sum_i32, g_f32_finite, g_i32_finite, hard_parity_min_i32,
    rate0_cost_i32_finite, rep_costs_i32_finite, xor_assign_u8,
};
use simdispatch::Backend;

const I32_POS_INF: i32 = i32::MAX;
const I32_NEG_INF: i32 = -i32::MAX;
const I32_FINITE_MAX: i32 = i32::MAX - 1;

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[allow(clippy::cast_possible_truncation)]
    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    #[allow(clippy::cast_possible_wrap)]
    fn next_i32(&mut self) -> i32 {
        self.next_u32() as i32
    }

    #[allow(clippy::cast_possible_truncation)]
    fn next_u8(&mut self) -> u8 {
        (self.next_u64() >> 56) as u8
    }

    fn next_canonical_i32(&mut self) -> i32 {
        let v = self.next_i32();
        if v == i32::MIN { I32_NEG_INF } else { v }
    }

    fn next_bounded_i32(&mut self, bound: i32) -> i32 {
        let span = i64::from(bound) * 2 + 1;
        let rem = (self.next_u64() % span.cast_unsigned()).cast_signed();
        #[allow(clippy::cast_possible_truncation)]
        {
            (rem - i64::from(bound)) as i32
        }
    }

    fn next_non_nan_f32(&mut self) -> f32 {
        loop {
            let bits = self.next_u32();
            let v = f32::from_bits(bits);
            if !v.is_nan() {
                return v;
            }
        }
    }

    fn next_finite_f32(&mut self) -> f32 {
        loop {
            let bits = self.next_u32();
            let v = f32::from_bits(bits);
            if v.is_finite() {
                return v;
            }
        }
    }
}

fn scalar_f_min_sum_i32(a: &[i32], b: &[i32], dst: &mut [i32]) {
    for ((&av, &bv), d) in a.iter().zip(b).zip(dst.iter_mut()) {
        let sa = av >> 31;
        let sb = bv >> 31;
        let abs_a = (av ^ sa).wrapping_sub(sa);
        let abs_b = (bv ^ sb).wrapping_sub(sb);
        let m = abs_a.min(abs_b);
        let s = sa ^ sb;
        *d = (m ^ s).wrapping_sub(s);
    }
}

fn scalar_f_min_sum_f32(a: &[f32], b: &[f32], dst: &mut [f32]) {
    for ((&av, &bv), d) in a.iter().zip(b).zip(dst.iter_mut()) {
        let abits = av.to_bits();
        let bbits = bv.to_bits();
        let abs_a = f32::from_bits(abits & 0x7fff_ffff);
        let abs_b = f32::from_bits(bbits & 0x7fff_ffff);
        let m = abs_a.min(abs_b);
        let out_bits = if m == 0.0 {
            0u32
        } else {
            m.to_bits() | ((abits ^ bbits) & 0x8000_0000)
        };
        *d = f32::from_bits(out_bits);
    }
}

fn scalar_g_i32_finite(a: &[i32], b: &[i32], bits: &[u8], dst: &mut [i32]) {
    for (((&av, &bv), &bit), d) in a.iter().zip(b).zip(bits).zip(dst.iter_mut()) {
        let mask = -i32::from(bit & 1);
        let a_signed = (av ^ mask).wrapping_sub(mask);
        *d = bv + a_signed;
    }
}

fn scalar_g_f32_finite(a: &[f32], b: &[f32], bits: &[u8], dst: &mut [f32]) {
    for (((&av, &bv), &bit), d) in a.iter().zip(b).zip(bits).zip(dst.iter_mut()) {
        let sign = u32::from(bit & 1) << 31;
        let a_signed = f32::from_bits(av.to_bits() ^ sign);
        let norm = (bv + a_signed) + 0.0;
        *d = if norm.is_infinite() {
            norm.signum() * f32::MAX
        } else {
            norm
        };
    }
}

fn scalar_xor_assign_u8(dst: &mut [u8], src: &[u8]) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d ^= s;
    }
}

fn scalar_rate0_cost_i32_finite(llrs: &[i32], beta: &[u8]) -> u64 {
    let mut sum = 0u64;
    for (&v, &b) in llrs.iter().zip(beta) {
        let hard = v >> 31;
        let want = -i32::from(b & 1);
        let disagree = hard ^ want;
        let abs_v = (v ^ hard).wrapping_sub(hard);
        sum += u64::from((abs_v & disagree).cast_unsigned());
    }
    sum
}

fn scalar_rep_costs_i32_finite(llrs: &[i32], beta0: &[u8]) -> (u64, u64) {
    let mut c0 = 0u64;
    let mut c1 = 0u64;
    for (&v, &b) in llrs.iter().zip(beta0) {
        let hard = u8::from(v < 0);
        let sa = v >> 31;
        let abs_v = u64::from((v ^ sa).wrapping_sub(sa).cast_unsigned());
        if hard != (b & 1) {
            c0 += abs_v;
        } else {
            c1 += abs_v;
        }
    }
    (c0, c1)
}

fn scalar_hard_parity_min_i32(llrs: &[i32], hard_out: &mut [u8]) -> (u8, i32, i32, usize) {
    let mut parity = 0u8;
    let mut min1 = i32::MAX;
    let mut min2 = i32::MAX;
    let mut index = 0usize;
    for (i, (&v, h)) in llrs.iter().zip(hard_out.iter_mut()).enumerate() {
        let bit = u8::from(v < 0);
        *h = bit;
        parity ^= bit;
        let sa = v >> 31;
        let mag = (v ^ sa).wrapping_sub(sa);
        if mag < min1 {
            min2 = min1;
            min1 = mag;
            index = i;
        } else if mag < min2 {
            min2 = mag;
        }
    }
    (parity, min1, min2, index)
}

fn test_lengths() -> Vec<usize> {
    let mut lens: Vec<usize> = (0..=135).collect();
    lens.extend([191, 192, 193, 255, 256, 257, 511, 512, 513, 1024, 1025]);
    lens
}

#[test]
fn active_backend_matches_env() {
    let got = active_backend();
    let Ok(req) = std::env::var("SIMD_BACKEND") else {
        #[cfg(not(feature = "simd"))]
        assert_eq!(got, Backend::Scalar);
        let _ = got;
        return;
    };
    let req_lower = req.to_ascii_lowercase();
    if req_lower.is_empty() {
        #[cfg(not(feature = "simd"))]
        assert_eq!(got, Backend::Scalar);
        return;
    }
    match req_lower.as_str() {
        "scalar" => assert_eq!(got, Backend::Scalar),
        "v1" => {
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            assert_eq!(got, Backend::V1);
            #[cfg(not(feature = "simd"))]
            assert_eq!(got, Backend::Scalar);
        }
        "v2" => {
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            if std::arch::is_x86_feature_detected!("sse4.2")
                && std::arch::is_x86_feature_detected!("popcnt")
            {
                assert_eq!(got, Backend::V2);
            }
            #[cfg(not(feature = "simd"))]
            assert_eq!(got, Backend::Scalar);
        }
        "v3" => {
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
                && std::arch::is_x86_feature_detected!("bmi1")
                && std::arch::is_x86_feature_detected!("bmi2")
            {
                assert_eq!(got, Backend::V3);
            }
            #[cfg(not(feature = "simd"))]
            assert_eq!(got, Backend::Scalar);
        }
        "v4" => {
            #[cfg(all(feature = "simd512", target_arch = "x86_64"))]
            if std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512bw")
                && std::arch::is_x86_feature_detected!("avx512vl")
                && std::arch::is_x86_feature_detected!("avx512dq")
                && std::arch::is_x86_feature_detected!("avx512cd")
            {
                assert_eq!(got, Backend::V4);
            }
            #[cfg(not(feature = "simd"))]
            assert_eq!(got, Backend::Scalar);
        }
        "neon" => {
            #[cfg(all(feature = "simd", target_arch = "aarch64"))]
            assert_eq!(got, Backend::Neon);
            #[cfg(not(feature = "simd"))]
            assert_eq!(got, Backend::Scalar);
        }
        "wasm128" => {
            #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
            assert_eq!(got, Backend::Wasm128);
            #[cfg(not(feature = "simd"))]
            assert_eq!(got, Backend::Scalar);
        }
        other => panic!("unexpected SIMD_BACKEND={other:?} (resolved {got:?})"),
    }
}

#[test]
fn diff_f_min_sum_i32() {
    let special = [
        0,
        1,
        -1,
        2,
        -2,
        I32_FINITE_MAX,
        -I32_FINITE_MAX,
        I32_POS_INF,
        I32_NEG_INF,
        12345,
        -12345,
    ];
    let mut rng = SplitMix64(0x1111_2222_3333_4444);

    // Exhaustive cross-product of special values at chunked/tailed offsets.
    let mut sp_a = Vec::new();
    let mut sp_b = Vec::new();
    for &x in &special {
        for &y in &special {
            sp_a.push(x);
            sp_b.push(y);
        }
    }
    let mut got_sp = vec![0i32; sp_a.len()];
    let mut exp_sp = vec![0i32; sp_a.len()];
    f_min_sum_i32(&sp_a, &sp_b, &mut got_sp);
    scalar_f_min_sum_i32(&sp_a, &sp_b, &mut exp_sp);
    assert_eq!(got_sp, exp_sp);

    for len in test_lengths() {
        let mut a = Vec::with_capacity(len);
        let mut b = Vec::with_capacity(len);
        for i in 0..len {
            if i % 17 == 0 {
                a.push(special[(i / 17) % special.len()]);
                b.push(special[(i / 17 + 3) % special.len()]);
            } else {
                a.push(rng.next_canonical_i32());
                b.push(rng.next_canonical_i32());
            }
        }
        let mut got = vec![0x5a5a_5a5a_i32; len];
        let mut expected = vec![0x5a5a_5a5a_i32; len];
        f_min_sum_i32(&a, &b, &mut got);
        scalar_f_min_sum_i32(&a, &b, &mut expected);
        assert_eq!(got, expected, "f_min_sum_i32 mismatch at len={len}");
    }
}

#[test]
fn diff_f_min_sum_f32() {
    let special = [
        0.0f32,
        -0.0f32,
        f32::from_bits(1),
        f32::from_bits(0x8000_0001),
        f32::from_bits(0x007f_ffff),
        f32::from_bits(0x807f_ffff),
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        1.0,
        -1.0,
        3.25,
        -7.5,
        f32::MAX,
        -f32::MAX,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];
    let mut sp_a = Vec::new();
    let mut sp_b = Vec::new();
    for &x in &special {
        for &y in &special {
            sp_a.push(x);
            sp_b.push(y);
        }
    }
    let mut got_sp = vec![0.0f32; sp_a.len()];
    let mut exp_sp = vec![0.0f32; sp_a.len()];
    f_min_sum_f32(&sp_a, &sp_b, &mut got_sp);
    scalar_f_min_sum_f32(&sp_a, &sp_b, &mut exp_sp);
    for (idx, (&g, &e)) in got_sp.iter().zip(&exp_sp).enumerate() {
        assert_eq!(
            g.to_bits(),
            e.to_bits(),
            "special idx={idx} a={} b={} got={:#010x} exp={:#010x}",
            sp_a[idx],
            sp_b[idx],
            g.to_bits(),
            e.to_bits()
        );
    }

    let mut rng = SplitMix64(0x2222_3333_4444_5555);
    for len in test_lengths() {
        let mut a = Vec::with_capacity(len);
        let mut b = Vec::with_capacity(len);
        for i in 0..len {
            if i % 13 == 0 {
                a.push(special[(i / 13) % special.len()]);
                b.push(special[(i / 13 + 5) % special.len()]);
            } else {
                a.push(rng.next_non_nan_f32());
                b.push(rng.next_non_nan_f32());
            }
        }
        let mut got = vec![123.0f32; len];
        let mut expected = vec![123.0f32; len];
        f_min_sum_f32(&a, &b, &mut got);
        scalar_f_min_sum_f32(&a, &b, &mut expected);
        for (idx, (&g, &e)) in got.iter().zip(&expected).enumerate() {
            assert_eq!(
                g.to_bits(),
                e.to_bits(),
                "f_min_sum_f32 mismatch len={len} idx={idx}: got={:#010x} exp={:#010x}",
                g.to_bits(),
                e.to_bits()
            );
        }
    }
}

#[test]
fn diff_g_i32_finite() {
    let mut rng = SplitMix64(0x3333_4444_5555_6666);

    // Exact boundary cases reaching ±I32_FINITE_MAX and cancellation to 0.
    let a_edge = [
        0,
        I32_FINITE_MAX,
        -I32_FINITE_MAX,
        I32_FINITE_MAX,
        -I32_FINITE_MAX,
        I32_FINITE_MAX / 2,
        -(I32_FINITE_MAX / 2),
        1,
        -1,
        100,
        -100,
        I32_FINITE_MAX / 2,
        I32_FINITE_MAX / 2,
        -(I32_FINITE_MAX / 2),
        -(I32_FINITE_MAX / 2),
        42,
        -42,
    ];
    let b_edge = [
        0,
        0,
        0,
        -I32_FINITE_MAX,
        I32_FINITE_MAX,
        I32_FINITE_MAX / 2,
        -(I32_FINITE_MAX / 2),
        I32_FINITE_MAX - 1,
        -(I32_FINITE_MAX - 1),
        -100,
        100,
        -(I32_FINITE_MAX / 2),
        I32_FINITE_MAX / 2,
        I32_FINITE_MAX / 2,
        -(I32_FINITE_MAX / 2),
        -42,
        42,
    ];
    let bits_edge = [0u8, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0];
    let mut got_edge = vec![0i32; a_edge.len()];
    let mut exp_edge = vec![0i32; a_edge.len()];
    g_i32_finite(&a_edge, &b_edge, &bits_edge, &mut got_edge);
    scalar_g_i32_finite(&a_edge, &b_edge, &bits_edge, &mut exp_edge);
    assert_eq!(got_edge, exp_edge);

    for len in test_lengths() {
        let bound = I32_FINITE_MAX / 2;
        let a: Vec<i32> = (0..len).map(|_| rng.next_bounded_i32(bound)).collect();
        let b: Vec<i32> = (0..len).map(|_| rng.next_bounded_i32(bound)).collect();
        // Include non-0/1 bytes (e.g. 2, 3, 255) to verify `bit & 1` masking parity.
        let bits: Vec<u8> = (0..len)
            .map(|i| {
                let raw = rng.next_u8();
                if i % 11 == 0 { raw } else { raw & 1 }
            })
            .collect();
        let mut got = vec![0i32; len];
        let mut expected = vec![0i32; len];
        g_i32_finite(&a, &b, &bits, &mut got);
        scalar_g_i32_finite(&a, &b, &bits, &mut expected);
        assert_eq!(got, expected, "g_i32_finite mismatch at len={len}");
    }
}

#[test]
fn diff_g_f32_finite() {
    let special = [
        0.0f32,
        -0.0f32,
        f32::from_bits(1),
        f32::from_bits(0x8000_0001),
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        1.0,
        -1.0,
        1.0e38,
        -1.0e38,
        f32::MAX,
        -f32::MAX,
    ];
    let mut sp_a = Vec::new();
    let mut sp_b = Vec::new();
    let mut sp_bits = Vec::new();
    for &x in &special {
        for &y in &special {
            for bit in [0u8, 1u8, 2u8, 255u8] {
                sp_a.push(x);
                sp_b.push(y);
                sp_bits.push(bit);
            }
        }
    }
    let mut got_sp = vec![0.0f32; sp_a.len()];
    let mut exp_sp = vec![0.0f32; sp_a.len()];
    g_f32_finite(&sp_a, &sp_b, &sp_bits, &mut got_sp);
    scalar_g_f32_finite(&sp_a, &sp_b, &sp_bits, &mut exp_sp);
    for (idx, (&g, &e)) in got_sp.iter().zip(&exp_sp).enumerate() {
        assert_eq!(
            g.to_bits(),
            e.to_bits(),
            "g_f32_finite special idx={idx} got={:#010x} exp={:#010x}",
            g.to_bits(),
            e.to_bits()
        );
    }

    let mut rng = SplitMix64(0x4444_5555_6666_7777);
    for len in test_lengths() {
        let mut a = Vec::with_capacity(len);
        let mut b = Vec::with_capacity(len);
        let mut bits = Vec::with_capacity(len);
        for i in 0..len {
            if i % 19 == 0 {
                a.push(special[(i / 19) % special.len()]);
                b.push(special[(i / 19 + 7) % special.len()]);
            } else {
                a.push(rng.next_finite_f32());
                b.push(rng.next_finite_f32());
            }
            let raw_b = rng.next_u8();
            bits.push(if i % 9 == 0 { raw_b } else { raw_b & 1 });
        }
        let mut got = vec![0.0f32; len];
        let mut expected = vec![0.0f32; len];
        g_f32_finite(&a, &b, &bits, &mut got);
        scalar_g_f32_finite(&a, &b, &bits, &mut expected);
        for (idx, (&g, &e)) in got.iter().zip(&expected).enumerate() {
            assert_eq!(
                g.to_bits(),
                e.to_bits(),
                "g_f32_finite mismatch len={len} idx={idx}: got={:#010x} exp={:#010x}",
                g.to_bits(),
                e.to_bits()
            );
        }
    }
}

#[test]
fn diff_xor_assign_u8() {
    let mut rng = SplitMix64(0x5555_6666_7777_8888);
    for len in test_lengths() {
        let init: Vec<u8> = (0..len).map(|_| rng.next_u8()).collect();
        let src: Vec<u8> = (0..len).map(|_| rng.next_u8()).collect();
        let mut got = init.clone();
        let mut expected = init;
        xor_assign_u8(&mut got, &src);
        scalar_xor_assign_u8(&mut expected, &src);
        assert_eq!(got, expected, "xor_assign_u8 mismatch at len={len}");
    }
}

#[test]
fn diff_rate0_and_rep_costs_i32_finite() {
    // Verify u32 -> u64 widening never overflows when many lanes have near-max magnitude.
    let big_len = 67;
    let big_llrs = vec![-I32_FINITE_MAX; big_len];
    let big_beta = vec![0u8; big_len];
    assert_eq!(
        rate0_cost_i32_finite(&big_llrs, &big_beta),
        scalar_rate0_cost_i32_finite(&big_llrs, &big_beta)
    );
    assert_eq!(
        rep_costs_i32_finite(&big_llrs, &big_beta),
        scalar_rep_costs_i32_finite(&big_llrs, &big_beta)
    );

    let mut rng = SplitMix64(0x6666_7777_8888_9999);
    let edge = [0, 1, -1, I32_FINITE_MAX, -I32_FINITE_MAX];
    for len in test_lengths() {
        let mut llrs = Vec::with_capacity(len);
        let mut beta = Vec::with_capacity(len);
        for i in 0..len {
            if i % 11 == 0 {
                llrs.push(edge[(i / 11) % edge.len()]);
            } else {
                llrs.push(rng.next_bounded_i32(I32_FINITE_MAX));
            }
            let raw_b = rng.next_u8();
            beta.push(if i % 7 == 0 { raw_b } else { raw_b & 1 });
        }
        assert_eq!(
            rate0_cost_i32_finite(&llrs, &beta),
            scalar_rate0_cost_i32_finite(&llrs, &beta),
            "rate0_cost_i32_finite mismatch at len={len}"
        );
        assert_eq!(
            rep_costs_i32_finite(&llrs, &beta),
            scalar_rep_costs_i32_finite(&llrs, &beta),
            "rep_costs_i32_finite mismatch at len={len}"
        );
    }
}

#[test]
fn diff_hard_parity_min_i32() {
    let check_case = |llrs: &[i32], label: &str| {
        let mut got_hard = vec![0xffu8; llrs.len()];
        let mut exp_hard = vec![0xffu8; llrs.len()];
        let got = hard_parity_min_i32(llrs, &mut got_hard);
        let exp = scalar_hard_parity_min_i32(llrs, &mut exp_hard);
        assert_eq!(got, exp, "summary mismatch for {label}");
        assert_eq!(got_hard, exp_hard, "hard_out mismatch for {label}");
    };

    // Single-element cases.
    for v in [
        0,
        1,
        -1,
        I32_FINITE_MAX,
        -I32_FINITE_MAX,
        I32_POS_INF,
        I32_NEG_INF,
    ] {
        check_case(&[v], "single");
    }

    // All equal / all I32_POS_INF / tie within same chunk and across chunks.
    for len in [4, 7, 8, 15, 16, 17, 31, 32, 33, 64, 65] {
        check_case(&vec![I32_POS_INF; len], "all_pos_inf");
        check_case(&vec![I32_NEG_INF; len], "all_neg_inf");
        check_case(&vec![0; len], "all_zero");
        check_case(&vec![-5; len], "all_neg5");

        // Decreasing magnitudes forcing min2 updates across chunks.
        let dec: Vec<i32> = (0..len)
            .map(|i| {
                let mag = i32::try_from(len - i).unwrap_or(1) * 10;
                if i % 3 == 0 { -mag } else { mag }
            })
            .collect();
        check_case(&dec, "decreasing");

        // Increasing magnitudes exercising steady-state skip path.
        let inc: Vec<i32> = (0..len)
            .map(|i| {
                let mag = i32::try_from(i + 1).unwrap_or(1) * 10;
                if i % 2 == 1 { -mag } else { mag }
            })
            .collect();
        check_case(&inc, "increasing");
    }

    // Same-chunk multiplicity tie and cross-chunk ties.
    check_case(&[100, 5, 5, 100], "same_chunk_tie_4");
    check_case(&[100, -5, 5, -5, 100, 5, 100, 100], "same_chunk_tie_8");
    let mut cross = vec![100; 17];
    cross[2] = 5;
    cross[13] = 5;
    cross[16] = 4;
    check_case(&cross, "cross_chunk_tie_17");

    let mut rng = SplitMix64(0x7777_8888_9999_aaaa);
    for len in test_lengths().into_iter().filter(|&l| l > 0) {
        // Unconstrained canonical LLRs (mostly unique magnitudes).
        let llrs: Vec<i32> = (0..len).map(|_| rng.next_canonical_i32()).collect();
        check_case(&llrs, &format!("random_wide_len_{len}"));

        // Small magnitude alphabet (heavy ties and multiplicity).
        let tied: Vec<i32> = (0..len).map(|_| rng.next_bounded_i32(4)).collect();
        check_case(&tied, &format!("random_tied_len_{len}"));
    }
}
