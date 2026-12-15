use core::iter::FusedIterator;
#[cfg(feature = "parallel")]
use sc_engine::DecodeReport;
#[cfg(feature = "internals")]
use sc_engine::internals::{
    NodeSummary, active_backend, f_exact_into, g_f32_exact, g_f32_sentinel, g_i32_sentinel,
    node_summary, softplus_neg_f64,
};
#[cfg(feature = "parallel")]
use sc_engine::sc::decode_batch_par_into as sc_decode_batch_par_into;
use sc_engine::sc::{ScDecoder, decode_batch_into as sc_decode_batch_into};
#[cfg(feature = "parallel")]
use sc_engine::scl::decode_batch_par_into as scl_decode_batch_par_into;
use sc_engine::scl::{SclDecoder, decode_batch_into as scl_decode_batch_into};
use sc_engine::tree::{FrozenSpec, PolarTree};
use sc_engine::{Error, PathMetric, Rule, Traversal};
#[cfg(feature = "internals")]
use softmetric::ops::{boxplus_exact, combine};
use std::panic::{AssertUnwindSafe, catch_unwind};

fn assert_error_traits(err: &Error) {
    let cloned = err.clone();
    assert_eq!(err, &cloned);
    assert!(!format!("{err:?}").is_empty());
    assert!(!err.to_string().is_empty());
    let dyn_err: &dyn std::error::Error = err;
    assert!(dyn_err.source().is_none());
}

#[test]
fn all_error_variants_and_trait_contracts() {
    let e_len0 = PolarTree::new(&[]).unwrap_err();
    assert_eq!(e_len0, Error::InvalidLength { len: 0 });
    assert_error_traits(&e_len0);

    let e_len3 = PolarTree::new(&[FrozenSpec::Free; 3]).unwrap_err();
    assert_eq!(e_len3, Error::InvalidLength { len: 3 });
    assert_error_traits(&e_len3);

    let e_len6 = PolarTree::new(&[FrozenSpec::Free; 6]).unwrap_err();
    assert_eq!(e_len6, Error::InvalidLength { len: 6 });
    assert_error_traits(&e_len6);

    let e_self = PolarTree::new(&[
        FrozenSpec::Affine {
            constant: false,
            dependencies: &[0],
        },
        FrozenSpec::Free,
    ])
    .unwrap_err();
    assert_eq!(
        e_self,
        Error::NonCausalDependency {
            target: 0,
            dependency: 0
        }
    );
    assert_error_traits(&e_self);

    let e_future = PolarTree::new(&[
        FrozenSpec::Free,
        FrozenSpec::Affine {
            constant: true,
            dependencies: &[3],
        },
        FrozenSpec::Free,
        FrozenSpec::Free,
    ])
    .unwrap_err();
    assert_eq!(
        e_future,
        Error::NonCausalDependency {
            target: 1,
            dependency: 3
        }
    );
    assert_error_traits(&e_future);

    let e_dup = PolarTree::new(&[
        FrozenSpec::Free,
        FrozenSpec::Free,
        FrozenSpec::Free,
        FrozenSpec::Affine {
            constant: false,
            dependencies: &[2, 0, 2],
        },
    ])
    .unwrap_err();
    assert_eq!(
        e_dup,
        Error::DuplicateDependency {
            target: 3,
            dependency: 2
        }
    );
    assert_error_traits(&e_dup);

    let tree = PolarTree::new(&[FrozenSpec::Free; 4]).unwrap();
    let e_l0 = SclDecoder::new(&tree, 0, Rule::MinSum, Traversal::Fast).unwrap_err();
    assert_eq!(e_l0, Error::InvalidListSize { size: 0 });
    assert_error_traits(&e_l0);

    let e_lmax = SclDecoder::new(&tree, 65_536, Rule::MinSum, Traversal::Fast).unwrap_err();
    assert_eq!(e_lmax, Error::InvalidListSize { size: 65_536 });
    assert_error_traits(&e_lmax);

    assert!(SclDecoder::new(&tree, 1, Rule::MinSum, Traversal::Fast).is_ok());
    assert!(SclDecoder::new(&tree, 65_535, Rule::MinSum, Traversal::Fast).is_ok());

    let sc_ex = ScDecoder::new(&tree, Rule::Exact, Traversal::Canonical).unwrap();
    let e_unsup_sc_i8 = sc_ex.workspace::<i8>().unwrap_err();
    let e_unsup_sc_i16 = sc_ex.workspace::<i16>().unwrap_err();
    assert_eq!(e_unsup_sc_i8, Error::UnsupportedRule);
    assert_eq!(e_unsup_sc_i16, Error::UnsupportedRule);
    assert_error_traits(&e_unsup_sc_i8);

    let scl_ex = SclDecoder::new(&tree, 4, Rule::Exact, Traversal::Fast).unwrap();
    assert_eq!(
        scl_ex.workspace::<i8>().unwrap_err(),
        Error::UnsupportedRule
    );
    assert_eq!(
        scl_ex.workspace::<i16>().unwrap_err(),
        Error::UnsupportedRule
    );

    #[cfg(feature = "parallel")]
    {
        let mut empty_u = [0u8; 0];
        let mut empty_r: [Result<DecodeReport, Error>; 0] = [];
        assert_eq!(
            scl_decode_batch_par_into::<i8>(&scl_ex, &[], &mut empty_u, &mut empty_r),
            Err(Error::UnsupportedRule)
        );
    }

    // EmptySupport at leaf and internal g-step (static & dynamic).
    let tree_dyn2 = PolarTree::new(&[
        FrozenSpec::FrozenZero,
        FrozenSpec::Affine {
            constant: false,
            dependencies: &[0],
        },
    ])
    .unwrap();
    let sc_dyn = ScDecoder::new(&tree_dyn2, Rule::MinSum, Traversal::Fast).unwrap();
    let mut ws_dyn = sc_dyn.workspace::<f32>().unwrap();
    let mut out2 = [0xEEu8; 2];
    let e_empty_leaf = sc_dyn
        .decode_into(&[0.0f32, f32::NEG_INFINITY], &mut ws_dyn, &mut out2)
        .unwrap_err();
    assert_eq!(e_empty_leaf, Error::EmptySupport { bit: 1 });
    assert_eq!(out2, [0xEEu8; 2]);
    assert_error_traits(&e_empty_leaf);

    let e_empty_f0 = sc_dyn
        .decode_into(&[f32::INFINITY, f32::NEG_INFINITY], &mut ws_dyn, &mut out2)
        .unwrap_err();
    assert_eq!(e_empty_f0, Error::EmptySupport { bit: 0 });
    assert_eq!(out2, [0xEEu8; 2]);

    let tree_m8 = PolarTree::new(&[
        FrozenSpec::FrozenZero,
        FrozenSpec::FrozenZero,
        FrozenSpec::FrozenZero,
        FrozenSpec::Free,
        FrozenSpec::FrozenZero,
        FrozenSpec::Free,
        FrozenSpec::Free,
        FrozenSpec::Free,
    ])
    .unwrap();
    let sc_m8 = ScDecoder::new(&tree_m8, Rule::MinSum, Traversal::Fast).unwrap();
    let mut ws_m8 = sc_m8.workspace::<f32>().unwrap();
    let mut out8 = [0xDDu8; 8];
    let e_empty_mid = sc_m8
        .decode_into(
            &[
                f32::INFINITY,
                f32::INFINITY,
                1.0,
                1.0,
                f32::INFINITY,
                f32::NEG_INFINITY,
                1.0,
                1.0,
            ],
            &mut ws_m8,
            &mut out8,
        )
        .unwrap_err();
    assert_eq!(e_empty_mid, Error::EmptySupport { bit: 2 });
    assert_eq!(out8, [0xDDu8; 8]);

    // GeometryOverflow triggered cleanly on N = 2^18 with i16 (262144 * 16383 > i32::MAX - 1)
    // before allocating large workspace buffers.
    let big_spec = vec![FrozenSpec::Free; 262_144];
    let big_tree = PolarTree::new(&big_spec).unwrap();
    let big_sc = ScDecoder::new(&big_tree, Rule::MinSum, Traversal::Fast).unwrap();
    let e_geo_sc = big_sc.workspace::<i16>().unwrap_err();
    assert_eq!(
        e_geo_sc,
        Error::GeometryOverflow {
            count: 262_144,
            factor: 16_383
        }
    );
    assert_error_traits(&e_geo_sc);

    let big_scl = SclDecoder::new(&big_tree, 2, Rule::MinSum, Traversal::Fast).unwrap();
    let e_geo_scl = big_scl.workspace::<i16>().unwrap_err();
    assert_eq!(e_geo_scl, e_geo_sc);

    let e_res = Error::ReserveFailed { bytes: 4096 };
    assert_error_traits(&e_res);
}

#[test]
fn public_accessors_and_iterator_traits() {
    let spec = [
        FrozenSpec::FrozenZero,
        FrozenSpec::Free,
        FrozenSpec::Affine {
            constant: true,
            dependencies: &[1],
        },
        FrozenSpec::Free,
    ];
    let tree = PolarTree::new(&spec).unwrap();
    assert_eq!(tree.len(), 4);
    assert!(!tree.is_empty());
    assert_eq!(tree.stages(), 2);
    assert_eq!(tree.free_count(), 2);
    assert_eq!(tree.dynamic_count(), 1);
    assert!(tree.has_dynamic());
    assert_eq!(tree, tree.clone());
    assert!(!format!("{tree:?}").is_empty());

    let sc = ScDecoder::new(&tree, Rule::MinSum, Traversal::Fast).unwrap();
    assert_eq!(sc.tree(), &tree);
    assert_eq!(sc.rule(), Rule::MinSum);
    assert_eq!(sc.traversal(), Traversal::Fast);
    let mut sc_ws = sc.workspace::<i8>().unwrap();
    assert_eq!(sc_ws.u_hat(), None);
    assert_eq!(sc_ws.x_hat(), None);
    let mut out = [0u8; 4];
    let rep = sc
        .decode_into(&[2i8, -1, 3, -4], &mut sc_ws, &mut out)
        .unwrap();
    assert!(sc_ws.u_hat().is_some());
    assert!(sc_ws.x_hat().is_some());
    let sc_ws_clone = sc_ws.clone();
    assert_eq!(sc_ws_clone.u_hat(), sc_ws.u_hat());
    assert!(!format!("{sc_ws:?}").is_empty());
    assert!(!format!("{rep:?}").is_empty());
    assert_eq!(
        PathMetric::Integer(42).as_f64().to_bits(),
        42.0_f64.to_bits()
    );
    assert_eq!(
        PathMetric::Real(1.25).as_f64().to_bits(),
        1.25_f64.to_bits()
    );

    let scl = SclDecoder::new(&tree, 4, Rule::Exact, Traversal::Canonical).unwrap();
    assert_eq!(scl.tree(), &tree);
    assert_eq!(scl.list_size(), 4);
    assert_eq!(scl.rule(), Rule::Exact);
    assert_eq!(scl.traversal(), Traversal::Canonical);
    let mut scl_ws = scl.workspace::<f32>().unwrap();
    assert_eq!(scl_ws.candidates().len(), 0);
    assert!(!format!("{scl_ws:?}").is_empty());

    scl.decode_into(&[2.0f32, -1.0, 3.0, -4.0], &mut scl_ws, &mut out)
        .unwrap();
    let mut iter = scl_ws.candidates();
    assert_eq!(iter.len(), 4);
    let first = iter.next().unwrap();
    let last = iter.next_back().unwrap();
    assert!(first.path_metric.as_f64() <= last.path_metric.as_f64());
    assert_eq!(iter.len(), 2);
    let _ = iter.next();
    let _ = iter.next();
    assert!(iter.next().is_none());
    assert!(iter.next_back().is_none());
    fn assert_fused<I: FusedIterator>(it: &mut I) {
        assert!(it.next().is_none());
    }
    assert_fused(&mut iter);
    let _ = scl_ws.select(|c| c.u_hat[1] == 1);
}

#[cfg(feature = "internals")]
#[test]
fn internals_summary_softplus_and_kernel_boundaries() {
    let backend = active_backend();
    assert!(!format!("{backend:?}").is_empty());
    #[cfg(not(feature = "simd"))]
    assert_eq!(backend, simdispatch::Backend::Scalar);

    let spec = [
        // Rep(4) first so `(Rep(4), Rate0(4))` does not merge into `Rep(8)`
        FrozenSpec::FrozenZero,
        FrozenSpec::FrozenZero,
        FrozenSpec::FrozenZero,
        FrozenSpec::Free,
        // Rate0(4)
        FrozenSpec::FrozenZero,
        FrozenSpec::FrozenOne,
        FrozenSpec::FrozenZero,
        FrozenSpec::FrozenZero,
        // Spc(4)
        FrozenSpec::FrozenZero,
        FrozenSpec::Free,
        FrozenSpec::Free,
        FrozenSpec::Free,
        // Internal with Dynamic(1) + Rate1(1) + Rate1(2)
        FrozenSpec::Affine {
            constant: true,
            dependencies: &[3],
        },
        FrozenSpec::Free,
        FrozenSpec::Free,
        FrozenSpec::Free,
    ];
    let tree = PolarTree::new(&spec).unwrap();
    let summary: NodeSummary = node_summary(&tree);
    assert_eq!(
        summary,
        NodeSummary {
            length: 16,
            free_count: 7,
            dynamic_count: 1,
            rate0_nodes: 1,
            rep_nodes: 1,
            rate1_nodes: 2,
            spc_nodes: 1,
        }
    );

    // softplus_neg_f64 exact boundaries
    assert!((softplus_neg_f64(0.0) - core::f64::consts::LN_2).abs() < 1.0e-15);
    assert!((softplus_neg_f64(1.0e-12) - (-1.0e-12_f64).exp().ln_1p()).abs() < 1.0e-15);
    assert!((softplus_neg_f64(79.9) - (-79.9_f64).exp().ln_1p()).abs() < 1.0e-15);
    assert_eq!(softplus_neg_f64(80.0).to_bits(), 0.0_f64.to_bits());
    assert_eq!(softplus_neg_f64(f64::INFINITY).to_bits(), 0.0_f64.to_bits());

    // f_exact_into finite + sentinel + clamp checks
    let a_ex = [0.0f32, f32::INFINITY, f32::NEG_INFINITY, 2.0e6, 2.5];
    let b_ex = [5.0f32, -3.5, f32::NEG_INFINITY, 2.0e6, -3.5];
    let mut dst_ex = [0.0f32; 5];
    f_exact_into(&a_ex, &b_ex, &mut dst_ex);
    assert_eq!(dst_ex[0].to_bits(), 0.0_f32.to_bits());
    assert_eq!(dst_ex[1].to_bits(), (-3.5_f32).to_bits());
    assert_eq!(dst_ex[2].to_bits(), f32::INFINITY.to_bits());
    assert_eq!(dst_ex[3].to_bits(), boxplus_exact(2.0e6, 2.0e6).to_bits());
    assert!(dst_ex[3] <= 1.0e6_f32);
    assert_eq!(dst_ex[4].to_bits(), boxplus_exact(2.5, -3.5).to_bits());

    // g_i32_sentinel finite, valid sentinels, and collisions
    let pos_inf = i32::MAX;
    let neg_inf = -i32::MAX;
    let mut dst_i32 = [0i32; 4];
    g_i32_sentinel(
        &[10, pos_inf, pos_inf, neg_inf],
        &[20, 42, pos_inf, 7],
        &[1, 1, 0, 0],
        &mut dst_i32,
    )
    .unwrap();
    assert_eq!(dst_i32, [10, neg_inf, pos_inf, neg_inf]);

    assert_eq!(
        g_i32_sentinel(
            &[10, pos_inf, pos_inf],
            &[20, pos_inf, neg_inf],
            &[0, 1, 0],
            &mut dst_i32[..3],
        ),
        Err(1)
    );
    assert_eq!(
        g_i32_sentinel(
            &[10, 20, pos_inf],
            &[20, 30, neg_inf],
            &[0, 0, 0],
            &mut dst_i32[..3],
        ),
        Err(2)
    );

    // g_f32_sentinel unclipped finite, overflow saturation, -0.0 norm, valid sentinel, collision
    let mut dst_f32 = [0.0f32; 5];
    g_f32_sentinel(
        &[800_000.0, f32::MAX, 0.0, f32::INFINITY, f32::INFINITY],
        &[800_000.0, f32::MAX, -0.0, -5.0, f32::INFINITY],
        &[0, 0, 0, 1, 0],
        &mut dst_f32,
    )
    .unwrap();
    assert_eq!(dst_f32[0].to_bits(), 1_600_000.0_f32.to_bits());
    assert_eq!(dst_f32[1].to_bits(), f32::MAX.to_bits());
    assert_eq!(dst_f32[2].to_bits(), 0.0_f32.to_bits());
    assert_eq!(dst_f32[3].to_bits(), f32::NEG_INFINITY.to_bits());
    assert_eq!(dst_f32[4].to_bits(), f32::INFINITY.to_bits());

    assert_eq!(
        g_f32_sentinel(
            &[1.0, 2.0, 3.0, f32::INFINITY],
            &[1.0, 2.0, 3.0, f32::INFINITY],
            &[0, 0, 0, 1],
            &mut dst_f32[..4],
        ),
        Err(3)
    );

    // g_f32_exact clamped at ±1e6 + collision checks
    g_f32_exact(
        &[800_000.0, f32::INFINITY, 2.5, -3.5],
        &[800_000.0, f32::INFINITY, -1.5, 4.0],
        &[0, 0, 1, 0],
        &mut dst_f32[..4],
    )
    .unwrap();
    assert_eq!(dst_f32[0].to_bits(), 1.0e6_f32.to_bits());
    assert_eq!(dst_f32[1].to_bits(), f32::INFINITY.to_bits());
    assert_eq!(dst_f32[2].to_bits(), combine(2.5, -1.5, 1).to_bits());
    assert_eq!(dst_f32[3].to_bits(), combine(-3.5, 4.0, 0).to_bits());

    assert_eq!(
        g_f32_exact(
            &[1.0, f32::INFINITY, f32::NEG_INFINITY],
            &[1.0, f32::NEG_INFINITY, f32::NEG_INFINITY],
            &[0, 0, 1],
            &mut dst_f32[..3],
        ),
        Err(1)
    );
    assert_eq!(
        g_f32_exact(
            &[1.0, 1.0, f32::NEG_INFINITY],
            &[1.0, 1.0, f32::NEG_INFINITY],
            &[0, 0, 1],
            &mut dst_f32[..3],
        ),
        Err(2)
    );
}

#[test]
#[should_panic(expected = "channel length")]
fn sc_decode_into_panics_on_channel_len_mismatch() {
    let tree = PolarTree::new(&[FrozenSpec::Free; 4]).unwrap();
    let dec = ScDecoder::new(&tree, Rule::MinSum, Traversal::Fast).unwrap();
    let mut ws = dec.workspace::<i8>().unwrap();
    let mut out = [0u8; 4];
    let _ = dec.decode_into(&[1i8; 3], &mut ws, &mut out);
}

#[test]
#[should_panic(expected = "out_u length")]
fn sc_decode_into_panics_on_out_u_len_mismatch() {
    let tree = PolarTree::new(&[FrozenSpec::Free; 4]).unwrap();
    let dec = ScDecoder::new(&tree, Rule::MinSum, Traversal::Fast).unwrap();
    let mut ws = dec.workspace::<i8>().unwrap();
    let mut out = [0u8; 2];
    let _ = dec.decode_into(&[1i8; 4], &mut ws, &mut out);
}

#[test]
#[should_panic(expected = "workspace length")]
fn sc_decode_into_panics_on_workspace_len_mismatch() {
    let tree2 = PolarTree::new(&[FrozenSpec::Free; 2]).unwrap();
    let tree4 = PolarTree::new(&[FrozenSpec::Free; 4]).unwrap();
    let dec2 = ScDecoder::new(&tree2, Rule::MinSum, Traversal::Fast).unwrap();
    let dec4 = ScDecoder::new(&tree4, Rule::MinSum, Traversal::Fast).unwrap();
    let mut ws2 = dec2.workspace::<i8>().unwrap();
    let mut out = [0u8; 4];
    let _ = dec4.decode_into(&[1i8; 4], &mut ws2, &mut out);
}

#[test]
#[should_panic(expected = "workspace rule")]
fn sc_decode_into_panics_on_workspace_rule_mismatch() {
    let tree = PolarTree::new(&[FrozenSpec::Free; 4]).unwrap();
    let dec_ms = ScDecoder::new(&tree, Rule::MinSum, Traversal::Fast).unwrap();
    let dec_ex = ScDecoder::new(&tree, Rule::Exact, Traversal::Canonical).unwrap();
    let mut ws_ex = dec_ex.workspace::<f32>().unwrap();
    let mut out = [0u8; 4];
    let _ = dec_ms.decode_into(&[1.0f32; 4], &mut ws_ex, &mut out);
}

#[test]
fn sc_batch_upfront_validation_panics_without_mutating_state() {
    let tree4 = PolarTree::new(&[FrozenSpec::Free; 4]).unwrap();
    let tree2 = PolarTree::new(&[FrozenSpec::Free; 2]).unwrap();
    let dec4 = ScDecoder::new(&tree4, Rule::MinSum, Traversal::Fast).unwrap();
    let dec2 = ScDecoder::new(&tree2, Rule::MinSum, Traversal::Fast).unwrap();

    let mut ws = vec![
        dec4.workspace::<f32>().unwrap(),
        dec2.workspace::<f32>().unwrap(),
    ];
    let ch = [1.0f32; 8];
    let mut out = [0xAAu8; 8];
    let mut res = [Err(Error::UnsupportedRule), Err(Error::UnsupportedRule)];

    let panicked = catch_unwind(AssertUnwindSafe(|| {
        sc_decode_batch_into(&dec4, &ch, &mut ws, &mut out, &mut res);
    }));
    assert!(panicked.is_err());
    assert_eq!(out, [0xAAu8; 8]);
    assert_eq!(ws[0].u_hat(), None);
    assert_eq!(
        res,
        [Err(Error::UnsupportedRule), Err(Error::UnsupportedRule)]
    );

    // Wrong channels length
    let mut ws_ok = vec![dec4.workspace::<f32>().unwrap(); 2];
    let p_ch = catch_unwind(AssertUnwindSafe(|| {
        sc_decode_batch_into(&dec4, &ch[..7], &mut ws_ok, &mut out, &mut res);
    }));
    assert!(p_ch.is_err());
    assert_eq!(out, [0xAAu8; 8]);

    // Wrong out_u length
    let p_out = catch_unwind(AssertUnwindSafe(|| {
        sc_decode_batch_into(&dec4, &ch, &mut ws_ok, &mut out[..7], &mut res);
    }));
    assert!(p_out.is_err());

    // Wrong workspaces length
    let p_ws = catch_unwind(AssertUnwindSafe(|| {
        sc_decode_batch_into(&dec4, &ch, &mut ws_ok[..1], &mut out, &mut res);
    }));
    assert!(p_ws.is_err());

    #[cfg(feature = "parallel")]
    {
        let p_par_ws = catch_unwind(AssertUnwindSafe(|| {
            sc_decode_batch_par_into(&dec4, &ch, &mut ws, &mut out, &mut res);
        }));
        assert!(p_par_ws.is_err());
        assert_eq!(out, [0xAAu8; 8]);
        assert_eq!(ws[0].u_hat(), None);

        let p_par_ch = catch_unwind(AssertUnwindSafe(|| {
            sc_decode_batch_par_into(&dec4, &ch[..7], &mut ws_ok, &mut out, &mut res);
        }));
        assert!(p_par_ch.is_err());
    }
}

#[test]
#[should_panic(expected = "channel length")]
fn scl_decode_into_panics_on_channel_len_mismatch() {
    let tree = PolarTree::new(&[FrozenSpec::Free; 4]).unwrap();
    let dec = SclDecoder::new(&tree, 4, Rule::MinSum, Traversal::Fast).unwrap();
    let mut ws = dec.workspace::<i8>().unwrap();
    let mut out = [0u8; 4];
    let _ = dec.decode_into(&[1i8; 3], &mut ws, &mut out);
}

#[test]
#[should_panic(expected = "out_u length")]
fn scl_decode_with_into_panics_on_out_u_len_mismatch() {
    let tree = PolarTree::new(&[FrozenSpec::Free; 4]).unwrap();
    let dec = SclDecoder::new(&tree, 4, Rule::MinSum, Traversal::Fast).unwrap();
    let mut ws = dec.workspace::<i8>().unwrap();
    let mut out = [0u8; 3];
    let _ = dec.decode_with_into(&[1i8; 4], &mut ws, &mut out, |_| true);
}

#[test]
#[should_panic(expected = "incompatible SclWorkspace")]
fn scl_decode_into_panics_on_list_size_mismatch() {
    let tree = PolarTree::new(&[FrozenSpec::Free; 4]).unwrap();
    let dec2 = SclDecoder::new(&tree, 2, Rule::MinSum, Traversal::Fast).unwrap();
    let dec4 = SclDecoder::new(&tree, 4, Rule::MinSum, Traversal::Fast).unwrap();
    let mut ws2 = dec2.workspace::<i8>().unwrap();
    let mut out = [0u8; 4];
    let _ = dec4.decode_into(&[1i8; 4], &mut ws2, &mut out);
}

#[test]
#[should_panic(expected = "incompatible SclWorkspace")]
fn scl_decode_into_panics_on_rule_mismatch() {
    let tree = PolarTree::new(&[FrozenSpec::Free; 4]).unwrap();
    let dec_ms = SclDecoder::new(&tree, 4, Rule::MinSum, Traversal::Fast).unwrap();
    let dec_ex = SclDecoder::new(&tree, 4, Rule::Exact, Traversal::Canonical).unwrap();
    let mut ws_ex = dec_ex.workspace::<f32>().unwrap();
    let mut out = [0u8; 4];
    let _ = dec_ms.decode_into(&[1.0f32; 4], &mut ws_ex, &mut out);
}

#[test]
#[should_panic(expected = "incompatible SclWorkspace")]
fn scl_decode_into_panics_on_static_ws_for_dynamic_tree() {
    let tree_st = PolarTree::new(&[FrozenSpec::Free; 4]).unwrap();
    let tree_dyn = PolarTree::new(&[
        FrozenSpec::Free,
        FrozenSpec::Affine {
            constant: false,
            dependencies: &[0],
        },
        FrozenSpec::Free,
        FrozenSpec::Free,
    ])
    .unwrap();
    let dec_st = SclDecoder::new(&tree_st, 4, Rule::MinSum, Traversal::Fast).unwrap();
    let dec_dyn = SclDecoder::new(&tree_dyn, 4, Rule::MinSum, Traversal::Fast).unwrap();
    let mut ws_st = dec_st.workspace::<i8>().unwrap();
    let mut out = [0u8; 4];
    let _ = dec_dyn.decode_into(&[1i8; 4], &mut ws_st, &mut out);
}

#[test]
fn scl_batch_upfront_validation_panics() {
    let tree4 = PolarTree::new(&[FrozenSpec::Free; 4]).unwrap();
    let dec4 = SclDecoder::new(&tree4, 4, Rule::MinSum, Traversal::Fast).unwrap();
    let dec2 = SclDecoder::new(&tree4, 2, Rule::MinSum, Traversal::Fast).unwrap();
    let mut ws2 = dec2.workspace::<i8>().unwrap();
    let mut ws4 = dec4.workspace::<i8>().unwrap();
    let ch = [1i8; 8];
    let mut out = [0xBBu8; 8];
    let mut res = [Err(Error::UnsupportedRule), Err(Error::UnsupportedRule)];

    let p_ws = catch_unwind(AssertUnwindSafe(|| {
        scl_decode_batch_into(&dec4, &ch, &mut ws2, &mut out, &mut res);
    }));
    assert!(p_ws.is_err());
    assert_eq!(out, [0xBBu8; 8]);

    let p_ch = catch_unwind(AssertUnwindSafe(|| {
        scl_decode_batch_into(&dec4, &ch[..7], &mut ws4, &mut out, &mut res);
    }));
    assert!(p_ch.is_err());

    let p_out = catch_unwind(AssertUnwindSafe(|| {
        scl_decode_batch_into(&dec4, &ch, &mut ws4, &mut out[..7], &mut res);
    }));
    assert!(p_out.is_err());

    #[cfg(feature = "parallel")]
    {
        let p_par_ch = catch_unwind(AssertUnwindSafe(|| {
            let _ = scl_decode_batch_par_into(&dec4, &ch[..7], &mut out, &mut res);
        }));
        assert!(p_par_ch.is_err());

        let p_par_out = catch_unwind(AssertUnwindSafe(|| {
            let _ = scl_decode_batch_par_into(&dec4, &ch, &mut out[..7], &mut res);
        }));
        assert!(p_par_out.is_err());
    }
}
