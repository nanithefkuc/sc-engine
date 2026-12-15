//! Consumer-fit check verifying `sc-engine` across `no_std` and full feature builds.

use sc_engine::sc::{ScDecoder, decode_batch_into as sc_decode_batch_into};
use sc_engine::scl::{
    Candidate, Candidates, SclDecoder, decode_batch_into as scl_decode_batch_into,
};
use sc_engine::tree::{FrozenSpec, PolarTree, polar_transform_in_place};
use sc_engine::{DecodeReport, Error, PathMetric, Rule, Traversal};

fn build_demo_tree() -> PolarTree {
    let deps_8 = [3usize, 5];
    let deps_12 = [6usize, 8];
    let spec = [
        FrozenSpec::FrozenZero,
        FrozenSpec::FrozenOne,
        FrozenSpec::FrozenZero,
        FrozenSpec::Free,
        FrozenSpec::FrozenZero,
        FrozenSpec::Free,
        FrozenSpec::Free,
        FrozenSpec::Free,
        FrozenSpec::Affine {
            constant: true,
            dependencies: &deps_8,
        },
        FrozenSpec::Free,
        FrozenSpec::Free,
        FrozenSpec::Free,
        FrozenSpec::Affine {
            constant: false,
            dependencies: &deps_12,
        },
        FrozenSpec::Free,
        FrozenSpec::Free,
        FrozenSpec::Free,
    ];
    PolarTree::new(&spec).expect("valid causal polar tree specification")
}

fn verify_constraints(u: &[u8]) -> bool {
    u[0] == 0
        && u[1] == 1
        && u[2] == 0
        && u[4] == 0
        && u[8] == (1 ^ u[3] ^ u[5])
        && u[12] == (u[6] ^ u[8])
}

fn run_sc_consumer_fit(tree: &PolarTree) {
    let u_tx = [0u8, 1, 0, 1, 0, 0, 1, 0, 0, 1, 0, 1, 1, 0, 0, 1];
    assert!(verify_constraints(&u_tx));

    let mut x_tx = u_tx;
    polar_transform_in_place(&mut x_tx);

    // Confirm polar transform involution recovers u_tx.
    let mut roundtrip = x_tx;
    polar_transform_in_place(&mut roundtrip);
    assert_eq!(roundtrip, u_tx);

    let mut ch_i8 = [0i8; 16];
    for (dst, &xb) in ch_i8.iter_mut().zip(&x_tx) {
        *dst = if xb == 0 { 12 } else { -12 };
    }

    let sc = ScDecoder::new(tree, Rule::MinSum, Traversal::Fast).unwrap();
    let mut ws = sc.workspace::<i8>().unwrap();
    let mut out_u = [0u8; 16];
    let report = sc.decode_into(&ch_i8, &mut ws, &mut out_u).unwrap();
    assert_eq!(report.surviving_paths, 1);
    assert_eq!(report.selected_rank, 0);
    assert_eq!(report.path_metric, PathMetric::Integer(0));
    assert_eq!(out_u, u_tx);
    assert_eq!(ws.u_hat(), Some(u_tx.as_slice()));
    assert_eq!(ws.x_hat(), Some(x_tx.as_slice()));

    // Sequential two-frame batch including one transactional EmptySupport failure.
    let ws_a = sc.workspace::<i8>().unwrap();
    let ws_b = sc.workspace::<i8>().unwrap();
    let mut batch_ws = [ws_a, ws_b];
    let mut batch_ch = [0i8; 32];
    batch_ch[..16].copy_from_slice(&ch_i8);
    batch_ch[16..].fill(127);
    let mut batch_out = [0xAAu8; 32];
    let mut batch_res: [Result<DecodeReport, Error>; 2] =
        [Err(Error::UnsupportedRule), Err(Error::UnsupportedRule)];
    sc_decode_batch_into(
        &sc,
        &batch_ch,
        &mut batch_ws,
        &mut batch_out,
        &mut batch_res,
    );
    assert!(batch_res[0].is_ok());
    assert_eq!(&batch_out[..16], &u_tx);
    assert!(matches!(batch_res[1], Err(Error::EmptySupport { .. })));
    assert_eq!(&batch_out[16..], &[0xAAu8; 16]);
    assert_eq!(batch_ws[1].u_hat(), None);
}

fn run_scl_consumer_fit(tree: &PolarTree) {
    // u_bad has odd Hamming weight; flipping u[10] gives valid even-weight u_even.
    let u_bad = [0u8, 1, 0, 1, 0, 0, 1, 0, 0, 1, 0, 1, 1, 0, 0, 1];
    let u_even = [0u8, 1, 0, 1, 0, 0, 1, 0, 0, 1, 1, 1, 1, 0, 0, 1];
    assert!(verify_constraints(&u_bad));
    assert!(verify_constraints(&u_even));

    let mut x_bad = u_bad;
    polar_transform_in_place(&mut x_bad);

    let mags = [
        0.25f32, 10.0, 0.25, 10.0, 2.0, 10.0, 2.0, 10.0, 0.25, 10.0, 0.25, 10.0, 2.0, 10.0, 2.0,
        10.0,
    ];
    let mut ch_f32 = [0.0f32; 16];
    for ((dst, &xb), &mag) in ch_f32.iter_mut().zip(&x_bad).zip(&mags) {
        *dst = if xb == 0 { mag } else { -mag };
    }

    let scl = SclDecoder::new(tree, 8, Rule::Exact, Traversal::Fast).unwrap();
    let mut ws = scl.workspace::<f32>().unwrap();
    let mut out_u = [0x55u8; 16];

    // Inspect surviving Candidates iterator directly.
    let list_rep = scl.decode_into(&ch_f32, &mut ws, &mut out_u).unwrap();
    assert_eq!(list_rep.surviving_paths, 8);
    assert_eq!(out_u, u_bad);

    let mut prev_pm = -1.0f64;
    let cands: Candidates<'_> = ws.candidates();
    for cand in cands {
        assert!(verify_constraints(cand.u_hat));
        let mut x_check = [0u8; 16];
        x_check.copy_from_slice(cand.u_hat);
        polar_transform_in_place(&mut x_check);
        assert_eq!(x_check.as_slice(), cand.x_hat);
        let pm = cand.path_metric.as_f64();
        assert!(pm >= prev_pm);
        prev_pm = pm;
    }

    // Outer even-parity check rejects rank 0 (u_bad) and selects u_even at rank 1.
    let even_parity = |cand: Candidate<'_>| cand.u_hat.iter().fold(0u8, |acc, &b| acc ^ b) == 0;
    let selected = scl
        .decode_with_into(&ch_f32, &mut ws, &mut out_u, even_parity)
        .unwrap()
        .expect("even-parity candidate exists in list");
    assert_eq!(selected.selected_rank, 1);
    assert_eq!(out_u, u_even);

    // Sequential SCL batch decode with clean workspace reuse.
    let mut batch_ch = [0.0f32; 32];
    batch_ch[..16].copy_from_slice(&ch_f32);
    batch_ch[16..].copy_from_slice(&ch_f32);
    let mut batch_out = [0u8; 32];
    let mut batch_res: [Result<DecodeReport, Error>; 2] =
        [Err(Error::UnsupportedRule), Err(Error::UnsupportedRule)];
    scl_decode_batch_into(&scl, &batch_ch, &mut ws, &mut batch_out, &mut batch_res);
    assert!(batch_res[0].is_ok());
    assert!(batch_res[1].is_ok());
    assert_eq!(&batch_out[..16], &u_bad);
    assert_eq!(&batch_out[16..], &u_bad);
}

fn main() {
    let tree = build_demo_tree();
    assert_eq!(tree.len(), 16);
    assert_eq!(tree.free_count(), 10);
    assert_eq!(tree.dynamic_count(), 2);

    run_sc_consumer_fit(&tree);
    run_scl_consumer_fit(&tree);
}
