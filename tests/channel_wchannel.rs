use sc_engine::sc::ScDecoder;
use sc_engine::scl::SclDecoder;
use sc_engine::tree::{FrozenSpec, PolarTree, polar_transform_in_place};
use sc_engine::{Error, PathMetric, Rule, Traversal};
use softmetric::channel::{awgn_llr_into, bec_llr_into};
use softmetric::quantize::UniformQuantizer;
use wchannel::InitialState;
use wchannel::binary::{BitChannel, BitLink, Bits, ErasureUnit};
use wchannel::observation::BiAwgn;
use wchannel::rng::{FrameAddress, Seed};

fn polar_info_positions(n: usize, k: usize) -> Vec<usize> {
    let mut z = vec![0.5f64];
    let mut len = 1usize;
    while len < n {
        let mut next = Vec::with_capacity(len * 2);
        for &zi in &z {
            next.push(2.0 * zi - zi * zi);
            next.push(zi * zi);
        }
        z = next;
        len *= 2;
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| z[a].total_cmp(&z[b]).then_with(|| a.cmp(&b)));
    let mut chosen = order[..k].to_vec();
    chosen.sort_unstable();
    chosen
}

fn crc8(bits: &[u8]) -> u8 {
    let mut crc = 0x5Au8;
    for &b in bits {
        let top = (crc >> 7) ^ (b & 1);
        crc <<= 1;
        if top != 0 {
            crc ^= 0x07;
        }
    }
    crc
}

fn crc16(bits: &[u8]) -> u16 {
    let mut crc = 0xFFFFu16;
    for &b in bits {
        let top = ((crc >> 15) as u8) ^ (b & 1);
        crc <<= 1;
        if top != 0 {
            crc ^= 0x1021;
        }
    }
    crc
}

fn encode_with_crc8(
    n: usize,
    info_pos: &[usize],
    payload: &[u8],
    extra_parity: &[(usize, Vec<usize>)],
) -> Vec<u8> {
    assert_eq!(info_pos.len(), payload.len() + 8);
    let mut u = vec![0u8; n];
    for (&pos, &bit) in info_pos[..payload.len()].iter().zip(payload) {
        u[pos] = bit & 1;
    }
    let tag = crc8(payload);
    for bit_idx in 0..8 {
        let pos = info_pos[payload.len() + bit_idx];
        u[pos] = (tag >> bit_idx) & 1;
    }
    for (target, deps) in extra_parity {
        let mut acc = 0u8;
        for &d in deps {
            acc ^= u[d];
        }
        u[*target] = acc;
    }
    u
}

fn verify_crc8(info_pos: &[usize], u_hat: &[u8]) -> bool {
    let payload_len = info_pos.len() - 8;
    let payload: Vec<u8> = info_pos[..payload_len].iter().map(|&p| u_hat[p]).collect();
    let tag = crc8(&payload);
    (0..8).all(|bit_idx| u_hat[info_pos[payload_len + bit_idx]] == ((tag >> bit_idx) & 1))
}

fn encode_with_crc16(n: usize, info_pos: &[usize], payload: &[u8]) -> Vec<u8> {
    assert_eq!(info_pos.len(), payload.len() + 16);
    let mut u = vec![0u8; n];
    for (&pos, &bit) in info_pos[..payload.len()].iter().zip(payload) {
        u[pos] = bit & 1;
    }
    let tag = crc16(payload);
    for bit_idx in 0..16 {
        let pos = info_pos[payload.len() + bit_idx];
        u[pos] = u8::from(((tag >> bit_idx) & 1) != 0);
    }
    u
}

fn verify_crc16(info_pos: &[usize], u_hat: &[u8]) -> bool {
    let payload_len = info_pos.len() - 16;
    let payload: Vec<u8> = info_pos[..payload_len].iter().map(|&p| u_hat[p]).collect();
    let tag = crc16(&payload);
    (0..16).all(|bit_idx| {
        u_hat[info_pos[payload_len + bit_idx]] == u8::from(((tag >> bit_idx) & 1) != 0)
    })
}

fn make_payload(seed: u64, len: usize) -> Vec<u8> {
    let mut s = seed ^ 0x9e37_79b9_7f4a_7c15;
    (0..len)
        .map(|_| {
            s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            u8::from(((z ^ (z >> 31)) & 1) != 0)
        })
        .collect()
}

#[test]
fn polar_64_32_dynamic_pc_crn_recovery_and_fast_equivalence() {
    let n = 64usize;
    let k = 32usize;
    let info_pos = polar_info_positions(n, k);
    let mut is_info = vec![false; n];
    for &p in &info_pos {
        is_info[p] = true;
    }

    // Place 4 causal dynamic parity checks on frozen coordinates following early info bits.
    let mut parity_rules: Vec<(usize, Vec<usize>)> = Vec::new();
    let mut chosen_dyn = 0usize;
    for (pos, &info) in is_info.iter().enumerate() {
        if !info {
            let earlier_info: Vec<usize> = info_pos.iter().copied().filter(|&p| p < pos).collect();
            if earlier_info.len() >= 4 && chosen_dyn < 4 {
                let deps = earlier_info[earlier_info.len() - 4..].to_vec();
                parity_rules.push((pos, deps));
                chosen_dyn += 1;
            }
        }
    }
    assert_eq!(parity_rules.len(), 4);

    let mut spec = vec![FrozenSpec::FrozenZero; n];
    for &p in &info_pos {
        spec[p] = FrozenSpec::Free;
    }
    for (target, deps) in &parity_rules {
        spec[*target] = FrozenSpec::Affine {
            constant: false,
            dependencies: deps.as_slice(),
        };
    }
    let tree = PolarTree::new(&spec).unwrap();
    assert!(tree.has_dynamic());

    let sc_ms_c = ScDecoder::new(&tree, Rule::MinSum, Traversal::Canonical).unwrap();
    let sc_ms_f = ScDecoder::new(&tree, Rule::MinSum, Traversal::Fast).unwrap();
    let sc_ex_c = ScDecoder::new(&tree, Rule::Exact, Traversal::Canonical).unwrap();
    let scl_ms_c = SclDecoder::new(&tree, 8, Rule::MinSum, Traversal::Canonical).unwrap();
    let scl_ms_f = SclDecoder::new(&tree, 8, Rule::MinSum, Traversal::Fast).unwrap();
    let scl_ex_c = SclDecoder::new(&tree, 8, Rule::Exact, Traversal::Canonical).unwrap();
    let scl_ex_f = SclDecoder::new(&tree, 8, Rule::Exact, Traversal::Fast).unwrap();

    let mut ws_sc_i8_c = sc_ms_c.workspace::<i8>().unwrap();
    let mut ws_sc_i8_f = sc_ms_f.workspace::<i8>().unwrap();
    let mut ws_sc_f32_c = sc_ms_c.workspace::<f32>().unwrap();
    let mut ws_sc_f32_f = sc_ms_f.workspace::<f32>().unwrap();
    let mut ws_sc_ex = sc_ex_c.workspace::<f32>().unwrap();

    let mut ws_scl_i8_c = scl_ms_c.workspace::<i8>().unwrap();
    let mut ws_scl_i8_f = scl_ms_f.workspace::<i8>().unwrap();
    let mut ws_scl_f32_c = scl_ms_c.workspace::<f32>().unwrap();
    let mut ws_scl_f32_f = scl_ms_f.workspace::<f32>().unwrap();
    let mut ws_scl_ex_c = scl_ex_c.workspace::<f32>().unwrap();
    let mut ws_scl_ex_f = scl_ex_f.workspace::<f32>().unwrap();

    let quant = UniformQuantizer::<i8>::default();
    let seed = Seed::new(0x504f_4c41_5236_3400);
    let frames = 32usize;

    let mut sc_ms_errors = 0usize;
    let mut sc_ex_errors = 0usize;
    let mut scl_ex_errors = 0usize;

    let mut received = vec![0.0f32; n];
    let mut llrs_f32 = vec![0.0f32; n];
    let mut llrs_i8 = vec![0i8; n];
    let mut out_a = vec![0u8; n];
    let mut out_b = vec![0u8; n];

    for frame in 0..frames {
        let payload = make_payload(frame as u64 + 100, k - 8);
        let u_tx = encode_with_crc8(n, &info_pos, &payload, &parity_rules);
        let mut x_tx = u_tx.clone();
        polar_transform_in_place(&mut x_tx);

        let mut awgn = BiAwgn::from_eb_n0_db(
            seed.frame(FrameAddress {
                link: 0,
                frame: frame as u64,
            }),
            3.5,
            0.5,
        )
        .unwrap();
        awgn.apply_into(Bits::unpacked(&x_tx), &mut received)
            .unwrap();
        awgn_llr_into(&received, awgn.variance(), &mut llrs_f32);
        quant.quantize_into(&llrs_f32, &mut llrs_i8);

        // Fast == Canonical bit-exact on i8 (SC & SCL)
        let r_sc_c = sc_ms_c
            .decode_into(&llrs_i8, &mut ws_sc_i8_c, &mut out_a)
            .unwrap();
        let r_sc_f = sc_ms_f
            .decode_into(&llrs_i8, &mut ws_sc_i8_f, &mut out_b)
            .unwrap();
        assert_eq!(r_sc_c, r_sc_f);
        assert_eq!(out_a, out_b);

        let r_scl_c = scl_ms_c
            .decode_into(&llrs_i8, &mut ws_scl_i8_c, &mut out_a)
            .unwrap();
        let r_scl_f = scl_ms_f
            .decode_into(&llrs_i8, &mut ws_scl_i8_f, &mut out_b)
            .unwrap();
        assert_eq!(r_scl_c, r_scl_f);
        assert_eq!(out_a, out_b);
        for (ca, cb) in ws_scl_i8_c.candidates().zip(ws_scl_i8_f.candidates()) {
            assert_eq!(ca.u_hat, cb.u_hat);
            assert_eq!(ca.x_hat, cb.x_hat);
            assert_eq!(ca.path_metric, cb.path_metric);
        }

        // Fast == Canonical on f32 (Exact bit-exact; MinSum decoded output & close metric)
        let r_sc_f32_c = sc_ms_c
            .decode_into(&llrs_f32, &mut ws_sc_f32_c, &mut out_a)
            .unwrap();
        let r_sc_f32_f = sc_ms_f
            .decode_into(&llrs_f32, &mut ws_sc_f32_f, &mut out_b)
            .unwrap();
        assert_eq!(out_a, out_b);
        assert!((r_sc_f32_c.path_metric.as_f64() - r_sc_f32_f.path_metric.as_f64()).abs() < 1.0e-4);
        if out_a != u_tx {
            sc_ms_errors += 1;
        }

        let r_scl_f32_c = scl_ms_c
            .decode_into(&llrs_f32, &mut ws_scl_f32_c, &mut out_a)
            .unwrap();
        let r_scl_f32_f = scl_ms_f
            .decode_into(&llrs_f32, &mut ws_scl_f32_f, &mut out_b)
            .unwrap();
        assert_eq!(out_a, out_b);
        assert!(
            (r_scl_f32_c.path_metric.as_f64() - r_scl_f32_f.path_metric.as_f64()).abs() < 1.0e-4
        );

        sc_ex_c
            .decode_into(&llrs_f32, &mut ws_sc_ex, &mut out_a)
            .unwrap();
        if out_a != u_tx {
            sc_ex_errors += 1;
        }

        let ex_c = scl_ex_c
            .decode_with_into(&llrs_f32, &mut ws_scl_ex_c, &mut out_a, |c| {
                verify_crc8(&info_pos, c.u_hat)
            })
            .unwrap();
        let ex_f = scl_ex_f
            .decode_with_into(&llrs_f32, &mut ws_scl_ex_f, &mut out_b, |c| {
                verify_crc8(&info_pos, c.u_hat)
            })
            .unwrap();
        assert_eq!(ex_c, ex_f);
        if ex_c.is_some() {
            assert_eq!(out_a, out_b);
        }
        for (ca, cb) in ws_scl_ex_c.candidates().zip(ws_scl_ex_f.candidates()) {
            assert_eq!(ca.u_hat, cb.u_hat);
            assert_eq!(ca.x_hat, cb.x_hat);
            assert_eq!(ca.path_metric, cb.path_metric);
        }
        if ex_c.is_none() || out_a != u_tx {
            scl_ex_errors += 1;
        }
    }

    assert!(scl_ex_errors <= sc_ms_errors);
    assert!(scl_ex_errors <= sc_ex_errors);
    assert!(scl_ex_errors <= 2);
}

#[test]
fn polar_256_128_crn_recovery_and_fast_equivalence() {
    let n = 256usize;
    let k = 128usize;
    let info_pos = polar_info_positions(n, k);
    let mut spec = vec![FrozenSpec::FrozenZero; n];
    for &p in &info_pos {
        spec[p] = FrozenSpec::Free;
    }
    let tree = PolarTree::new(&spec).unwrap();

    let sc_ms_c = ScDecoder::new(&tree, Rule::MinSum, Traversal::Canonical).unwrap();
    let sc_ms_f = ScDecoder::new(&tree, Rule::MinSum, Traversal::Fast).unwrap();
    let sc_ex = ScDecoder::new(&tree, Rule::Exact, Traversal::Fast).unwrap();
    let scl_ms_c = SclDecoder::new(&tree, 8, Rule::MinSum, Traversal::Canonical).unwrap();
    let scl_ms_f = SclDecoder::new(&tree, 8, Rule::MinSum, Traversal::Fast).unwrap();
    let scl_ex_c = SclDecoder::new(&tree, 8, Rule::Exact, Traversal::Canonical).unwrap();
    let scl_ex_f = SclDecoder::new(&tree, 8, Rule::Exact, Traversal::Fast).unwrap();

    let mut ws_sc_i8_c = sc_ms_c.workspace::<i8>().unwrap();
    let mut ws_sc_i8_f = sc_ms_f.workspace::<i8>().unwrap();
    let mut ws_sc_f32_c = sc_ms_c.workspace::<f32>().unwrap();
    let mut ws_sc_f32_f = sc_ms_f.workspace::<f32>().unwrap();
    let mut ws_sc_ex = sc_ex.workspace::<f32>().unwrap();

    let mut ws_scl_i8_c = scl_ms_c.workspace::<i8>().unwrap();
    let mut ws_scl_i8_f = scl_ms_f.workspace::<i8>().unwrap();
    let mut ws_scl_ex_c = scl_ex_c.workspace::<f32>().unwrap();
    let mut ws_scl_ex_f = scl_ex_f.workspace::<f32>().unwrap();

    let quant = UniformQuantizer::<i8>::default();
    let seed = Seed::new(0x504f_4c41_5232_3536);
    let frames = 24usize;

    let mut sc_ms_errors = 0usize;
    let mut sc_ex_errors = 0usize;
    let mut scl_ex_errors = 0usize;

    let mut received = vec![0.0f32; n];
    let mut llrs_f32 = vec![0.0f32; n];
    let mut llrs_i8 = vec![0i8; n];
    let mut out_a = vec![0u8; n];
    let mut out_b = vec![0u8; n];

    for frame in 0..frames {
        let payload = make_payload(frame as u64 + 999, k - 16);
        let u_tx = encode_with_crc16(n, &info_pos, &payload);
        let mut x_tx = u_tx.clone();
        polar_transform_in_place(&mut x_tx);

        let mut awgn = BiAwgn::from_eb_n0_db(
            seed.frame(FrameAddress {
                link: 1,
                frame: frame as u64,
            }),
            3.5,
            0.5,
        )
        .unwrap();
        awgn.apply_into(Bits::unpacked(&x_tx), &mut received)
            .unwrap();
        awgn_llr_into(&received, awgn.variance(), &mut llrs_f32);
        quant.quantize_into(&llrs_f32, &mut llrs_i8);

        let r_sc_c = sc_ms_c
            .decode_into(&llrs_i8, &mut ws_sc_i8_c, &mut out_a)
            .unwrap();
        let r_sc_f = sc_ms_f
            .decode_into(&llrs_i8, &mut ws_sc_i8_f, &mut out_b)
            .unwrap();
        assert_eq!(r_sc_c, r_sc_f);
        assert_eq!(out_a, out_b);

        let r_scl_c = scl_ms_c
            .decode_into(&llrs_i8, &mut ws_scl_i8_c, &mut out_a)
            .unwrap();
        let r_scl_f = scl_ms_f
            .decode_into(&llrs_i8, &mut ws_scl_i8_f, &mut out_b)
            .unwrap();
        assert_eq!(r_scl_c, r_scl_f);
        assert_eq!(out_a, out_b);

        let r_f32_c = sc_ms_c
            .decode_into(&llrs_f32, &mut ws_sc_f32_c, &mut out_a)
            .unwrap();
        let r_f32_f = sc_ms_f
            .decode_into(&llrs_f32, &mut ws_sc_f32_f, &mut out_b)
            .unwrap();
        assert_eq!(out_a, out_b);
        assert!((r_f32_c.path_metric.as_f64() - r_f32_f.path_metric.as_f64()).abs() < 1.0e-4);
        if out_a != u_tx {
            sc_ms_errors += 1;
        }

        sc_ex
            .decode_into(&llrs_f32, &mut ws_sc_ex, &mut out_a)
            .unwrap();
        if out_a != u_tx {
            sc_ex_errors += 1;
        }

        let ex_c = scl_ex_c
            .decode_with_into(&llrs_f32, &mut ws_scl_ex_c, &mut out_a, |c| {
                verify_crc16(&info_pos, c.u_hat)
            })
            .unwrap();
        let ex_f = scl_ex_f
            .decode_with_into(&llrs_f32, &mut ws_scl_ex_f, &mut out_b, |c| {
                verify_crc16(&info_pos, c.u_hat)
            })
            .unwrap();
        assert_eq!(ex_c, ex_f);
        if ex_c.is_some() {
            assert_eq!(out_a, out_b);
        }
        if ex_c.is_none() || out_a != u_tx {
            scl_ex_errors += 1;
        }
    }

    assert!(scl_ex_errors <= sc_ms_errors);
    assert!(scl_ex_errors <= sc_ex_errors);
    assert!(scl_ex_errors <= 1);
}

#[test]
fn bec_erasure_recovery_and_conflict_detection_via_wchannel() {
    // 1. Deterministic sub-d_min BEC erasure recovery on (64, 32).
    let n64 = 64usize;
    let info64 = polar_info_positions(n64, 32);
    let mut spec64 = vec![FrozenSpec::FrozenZero; n64];
    for &p in &info64 {
        spec64[p] = FrozenSpec::Free;
    }
    let tree64 = PolarTree::new(&spec64).unwrap();
    let payload64 = make_payload(0x1122_3344, 24);
    let u64_tx = encode_with_crc8(n64, &info64, &payload64, &[]);
    let mut x64_tx = u64_tx.clone();
    polar_transform_in_place(&mut x64_tx);

    // Erase 6 coordinates (< d_min = 8): guaranteed uniquely recoverable.
    let erased_idx = [3usize, 11, 19, 27, 42, 58];
    let obs64: Vec<Option<bool>> = (0..n64)
        .map(|i| {
            if erased_idx.contains(&i) {
                None
            } else {
                Some(x64_tx[i] != 0)
            }
        })
        .collect();
    let mut llr64_i8 = vec![0i8; n64];
    let mut llr64_f32 = vec![0.0f32; n64];
    bec_llr_into(&obs64, &mut llr64_i8);
    bec_llr_into(&obs64, &mut llr64_f32);

    let scl64 = SclDecoder::new(&tree64, 8, Rule::MinSum, Traversal::Fast).unwrap();
    let mut ws64_i8 = scl64.workspace::<i8>().unwrap();
    let mut ws64_f32 = scl64.workspace::<f32>().unwrap();
    let mut out64 = vec![0u8; n64];
    let rep64_i8 = scl64
        .decode_into(&llr64_i8, &mut ws64_i8, &mut out64)
        .unwrap();
    assert_eq!(out64, u64_tx);
    assert_eq!(rep64_i8.path_metric, PathMetric::Integer(0));
    let rep64_f32 = scl64
        .decode_into(&llr64_f32, &mut ws64_f32, &mut out64)
        .unwrap();
    assert_eq!(out64, u64_tx);
    assert_eq!(rep64_f32.path_metric.as_f64().to_bits(), 0.0f64.to_bits());

    // 2. wchannel BitChannel memoryless BEC(0.04) on (256, 128) across 24 frames.
    let n256 = 256usize;
    let info256 = polar_info_positions(n256, 128);
    let mut spec256 = vec![FrozenSpec::FrozenZero; n256];
    for &p in &info256 {
        spec256[p] = FrozenSpec::Free;
    }
    let tree256 = PolarTree::new(&spec256).unwrap();

    let bit_model = BitChannel::memoryless(0.0, 0.04).unwrap();
    let seed = Seed::new(0x4245_435f_3235_3600);

    let sc = ScDecoder::new(&tree256, Rule::MinSum, Traversal::Fast).unwrap();
    let scl_c = SclDecoder::new(&tree256, 8, Rule::MinSum, Traversal::Canonical).unwrap();
    let scl_f = SclDecoder::new(&tree256, 8, Rule::MinSum, Traversal::Fast).unwrap();
    let mut ws_sc = sc.workspace::<i8>().unwrap();
    let mut ws_scl_c = scl_c.workspace::<i8>().unwrap();
    let mut ws_scl_f = scl_f.workspace::<i8>().unwrap();

    let mut corrupted = vec![0u8; n256];
    let mut erased = vec![false; n256];
    let mut obs256 = vec![None; n256];
    let mut llr256 = vec![0i8; n256];
    let mut out_sc = vec![0u8; n256];
    let mut out_c = vec![0u8; n256];
    let mut out_f = vec![0u8; n256];

    let mut sc_errs = 0usize;
    let mut scl_errs = 0usize;

    for frame in 0..24u64 {
        let payload = make_payload(frame + 500, 112);
        let u_tx = encode_with_crc16(n256, &info256, &payload);
        let mut x_tx = u_tx.clone();
        polar_transform_in_place(&mut x_tx);

        let mut link = BitLink::new(
            bit_model.clone(),
            seed.frame(FrameAddress { link: 0, frame }),
            InitialState::Zero,
            ErasureUnit::Bit,
        )
        .unwrap();
        link.apply_into(Bits::unpacked(&x_tx), &mut corrupted, &mut erased)
            .unwrap();
        for ((dst, &b), &e) in obs256.iter_mut().zip(&corrupted).zip(&erased) {
            *dst = if e { None } else { Some(b != 0) };
        }
        bec_llr_into(&obs256, &mut llr256);

        sc.decode_into(&llr256, &mut ws_sc, &mut out_sc).unwrap();
        if out_sc != u_tx {
            sc_errs += 1;
        }

        let rc = scl_c
            .decode_with_into(&llr256, &mut ws_scl_c, &mut out_c, |c| {
                verify_crc16(&info256, c.u_hat)
            })
            .unwrap();
        let rf = scl_f
            .decode_with_into(&llr256, &mut ws_scl_f, &mut out_f, |c| {
                verify_crc16(&info256, c.u_hat)
            })
            .unwrap();
        assert_eq!(rc, rf);
        if rc.is_some() {
            assert_eq!(out_c, out_f);
        }
        for cand in ws_scl_f.candidates() {
            for (j, &e) in erased.iter().enumerate() {
                if !e {
                    assert_eq!(cand.x_hat[j], corrupted[j]);
                }
            }
        }
        if rc.is_none() || out_c != u_tx {
            scl_errs += 1;
        }
    }

    assert!(scl_errs <= sc_errs);
    assert!(scl_errs <= 1);

    // 3. Contradictory known-bit BEC observation returns EmptySupport transactionally.
    let mut bad_obs = obs64;
    // Flip bit 0 while keeping all bits known -> violates FrozenZero at coordinate 0.
    for (i, slot) in bad_obs.iter_mut().enumerate() {
        *slot = Some(if i == 0 {
            x64_tx[i] == 0
        } else {
            x64_tx[i] != 0
        });
    }
    bec_llr_into(&bad_obs, &mut llr64_i8);
    let mut bad_out = vec![0x99u8; n64];
    let err = scl64
        .decode_into(&llr64_i8, &mut ws64_i8, &mut bad_out)
        .unwrap_err();
    assert!(matches!(err, Error::EmptySupport { .. }));
    assert_eq!(bad_out, vec![0x99u8; n64]);
    assert_eq!(ws64_i8.candidates().len(), 0);
}
