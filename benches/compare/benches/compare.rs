//! Criterion competitor comparison and public-API self-baseline suite for `sc-engine`.

#![forbid(unsafe_code)]

use std::hint::black_box;
use std::time::Duration;

use comnum_fec::polar::PolarCode;
use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use polar_codec::DecoderPolar;
use rayon::ThreadPoolBuilder;
use sc_engine::sc::{self, ScDecoder};
use sc_engine::scl::{self, SclDecoder};
use sc_engine::{Error, Rule, Traversal};
use sc_engine_compare::{
    BATCH_FRAMES, FRAME_COUNT, aff3ct, make_polar_bundle, verify_all,
};
use syndrome::polar::PolarDecoder;

fn bench_sc_competitors(c: &mut Criterion) {
    for (n, k) in [(256usize, 128usize), (1024usize, 512usize)] {
        let bundle = make_polar_bundle(n, k);
        let mut group = c.benchmark_group(format!("sc_f32_n{n}_k{k}"));
        group.throughput(Throughput::Elements(n as u64));

        let dec_sc = ScDecoder::new(&bundle.static_tree, Rule::MinSum, Traversal::Fast).unwrap();
        let mut ws_sc = dec_sc.workspace::<f32>().unwrap();
        let mut out_sc = vec![0u8; n];
        let mut idx = 0usize;
        group.bench_function("sc_engine_fast", |b| {
            b.iter(|| {
                let ch = &bundle.static_frames[idx].f32_llrs;
                idx = (idx + 1) % FRAME_COUNT;
                black_box(
                    dec_sc
                        .decode_into(black_box(ch), &mut ws_sc, &mut out_sc)
                        .unwrap(),
                )
            });
        });

        let dec_syn = PolarDecoder::new(n, k, 1, None).unwrap();
        let mut out_syn = vec![0u8; k];
        idx = 0;
        group.bench_function("syndrome", |b| {
            b.iter(|| {
                let ch = &bundle.static_frames[idx].f32_llrs;
                idx = (idx + 1) % FRAME_COUNT;
                dec_syn.decode_sc(black_box(ch), black_box(&mut out_syn))
            });
        });

        let mut dec_aff3ct = aff3ct::Aff3ctSc::new(k, n, &bundle.geom.is_frozen);
        let mut out_aff3ct = vec![0u8; n];
        idx = 0;
        group.bench_function("aff3ct_sc_fast_sys", |b| {
            b.iter(|| {
                let ch = &bundle.static_frames[idx].f32_llrs;
                idx = (idx + 1) % FRAME_COUNT;
                dec_aff3ct.decode_cw(black_box(ch), black_box(&mut out_aff3ct));
            });
        });

        group.finish();
    }
}

fn bench_scl_competitors(c: &mut Criterion) {
    for (n, k) in [(256usize, 128usize), (1024usize, 512usize)] {
        let bundle = make_polar_bundle(n, k);
        for list_size in [4usize, 8usize] {
            let mut group = c.benchmark_group(format!("scl_f32_l{list_size}_n{n}_k{k}"));
            group.throughput(Throughput::Elements(n as u64));

            let st = &bundle.static_tree;
            let dec_scl = SclDecoder::new(st, list_size, Rule::MinSum, Traversal::Fast).unwrap();
            let mut ws_scl = dec_scl.workspace::<f32>().unwrap();
            let mut out_scl = vec![0u8; n];
            let mut idx = 0usize;
            group.bench_function("sc_engine_fast", |b| {
                b.iter(|| {
                    let ch = &bundle.static_frames[idx].f32_llrs;
                    idx = (idx + 1) % FRAME_COUNT;
                    black_box(
                        dec_scl
                            .decode_into(black_box(ch), &mut ws_scl, &mut out_scl)
                            .unwrap(),
                    )
                });
            });

            let dec_syn = PolarDecoder::new(n, k, list_size, None).unwrap();
            let mut out_syn = vec![0u8; k];
            idx = 0;
            group.bench_function("syndrome", |b| {
                b.iter(|| {
                    let ch = &bundle.static_frames[idx].f32_llrs;
                    idx = (idx + 1) % FRAME_COUNT;
                    dec_syn.decode_scl(black_box(ch), black_box(&mut out_syn))
                });
            });

            let mut dec_pc = DecoderPolar::new(k, n, list_size, &bundle.geom.is_frozen);
            let mut out_pc = vec![0u8; k];
            idx = 0;
            group.bench_function("polar_codec", |b| {
                b.iter(|| {
                    let ch = &bundle.static_frames[idx].f32_llrs;
                    idx = (idx + 1) % FRAME_COUNT;
                    dec_pc.decode(black_box(ch), black_box(&mut out_pc))
                });
            });

            let dec_comnum = PolarCode::with_positions(n, &bundle.geom.sorted_info_positions, &[])
                .unwrap()
                .with_list(list_size)
                .unwrap();
            idx = 0;
            group.bench_function("comnum_fec", |b| {
                b.iter(|| {
                    let ch = &bundle.static_frames[idx].f64_llrs;
                    idx = (idx + 1) % FRAME_COUNT;
                    black_box(dec_comnum.decode_list(black_box(ch)).unwrap())
                });
            });

            let mut dec_aff3ct =
                aff3ct::Aff3ctScl::new(k, n, list_size, &bundle.geom.is_frozen);
            let mut out_aff3ct = vec![0u8; n];
            idx = 0;
            group.bench_function("aff3ct_scl_fast_sys", |b| {
                b.iter(|| {
                    let ch = &bundle.static_frames[idx].f32_llrs;
                    idx = (idx + 1) % FRAME_COUNT;
                    dec_aff3ct.decode_cw(black_box(ch), black_box(&mut out_aff3ct));
                });
            });

            group.finish();
        }
    }
}

fn bench_self_baselines(c: &mut Criterion) {
    for (n, k) in [(256usize, 128usize), (1024usize, 512usize)] {
        let bundle = make_polar_bundle(n, k);

        let mut sc_group = c.benchmark_group(format!("self_sc_n{n}_k{k}"));
        sc_group.throughput(Throughput::Elements(n as u64));
        for (trav_name, traversal) in [
            ("fast", Traversal::Fast),
            ("canonical", Traversal::Canonical),
        ] {
            let dec_i8 = ScDecoder::new(&bundle.static_tree, Rule::MinSum, traversal).unwrap();
            let mut ws_i8 = dec_i8.workspace::<i8>().unwrap();
            let mut out = vec![0u8; n];
            let mut idx = 0usize;
            sc_group.bench_function(format!("{trav_name}_minsum_i8"), |b| {
                b.iter(|| {
                    let ch = &bundle.static_frames[idx].i8_llrs;
                    idx = (idx + 1) % FRAME_COUNT;
                    black_box(
                        dec_i8
                            .decode_into(black_box(ch), &mut ws_i8, &mut out)
                            .unwrap(),
                    )
                });
            });

            let dec_f32 = ScDecoder::new(&bundle.static_tree, Rule::MinSum, traversal).unwrap();
            let mut ws_f32 = dec_f32.workspace::<f32>().unwrap();
            idx = 0;
            sc_group.bench_function(format!("{trav_name}_minsum_f32"), |b| {
                b.iter(|| {
                    let ch = &bundle.static_frames[idx].f32_llrs;
                    idx = (idx + 1) % FRAME_COUNT;
                    black_box(
                        dec_f32
                            .decode_into(black_box(ch), &mut ws_f32, &mut out)
                            .unwrap(),
                    )
                });
            });

            let dec_exact = ScDecoder::new(&bundle.static_tree, Rule::Exact, traversal).unwrap();
            let mut ws_exact = dec_exact.workspace::<f32>().unwrap();
            idx = 0;
            sc_group.bench_function(format!("{trav_name}_exact_f32"), |b| {
                b.iter(|| {
                    let ch = &bundle.static_frames[idx].f32_llrs;
                    idx = (idx + 1) % FRAME_COUNT;
                    black_box(
                        dec_exact
                            .decode_into(black_box(ch), &mut ws_exact, &mut out)
                            .unwrap(),
                    )
                });
            });
        }
        sc_group.finish();

        let mut scl_group = c.benchmark_group(format!("self_scl_n{n}_k{k}"));
        scl_group.throughput(Throughput::Elements(n as u64));
        for (mode_name, tree, frames) in [
            ("static", &bundle.static_tree, &bundle.static_frames),
            ("dynamic_pc", &bundle.dynamic_tree, &bundle.dynamic_frames),
        ] {
            for list_size in [4usize, 8usize] {
                for (trav_name, traversal) in [
                    ("fast", Traversal::Fast),
                    ("canonical", Traversal::Canonical),
                ] {
                    let dec_i8 = SclDecoder::new(tree, list_size, Rule::MinSum, traversal).unwrap();
                    let mut ws_i8 = dec_i8.workspace::<i8>().unwrap();
                    let mut out = vec![0u8; n];
                    let mut idx = 0usize;
                    scl_group.bench_function(
                        format!("{mode_name}/l{list_size}/{trav_name}_minsum_i8"),
                        |b| {
                            b.iter(|| {
                                let ch = &frames[idx].i8_llrs;
                                idx = (idx + 1) % FRAME_COUNT;
                                black_box(
                                    dec_i8
                                        .decode_into(black_box(ch), &mut ws_i8, &mut out)
                                        .unwrap(),
                                )
                            });
                        },
                    );

                    let dec_f32 =
                        SclDecoder::new(tree, list_size, Rule::MinSum, traversal).unwrap();
                    let mut ws_f32 = dec_f32.workspace::<f32>().unwrap();
                    idx = 0;
                    scl_group.bench_function(
                        format!("{mode_name}/l{list_size}/{trav_name}_minsum_f32"),
                        |b| {
                            b.iter(|| {
                                let ch = &frames[idx].f32_llrs;
                                idx = (idx + 1) % FRAME_COUNT;
                                black_box(
                                    dec_f32
                                        .decode_into(black_box(ch), &mut ws_f32, &mut out)
                                        .unwrap(),
                                )
                            });
                        },
                    );
                }
            }
        }
        scl_group.finish();
    }
}

fn bench_batch_scaling(c: &mut Criterion) {
    let bundle = make_polar_bundle(256, 128);
    let mut flat_i8 = Vec::with_capacity(BATCH_FRAMES * 256);
    for frame in 0..BATCH_FRAMES {
        flat_i8.extend_from_slice(&bundle.static_frames[frame % FRAME_COUNT].i8_llrs);
    }

    let sc_dec = ScDecoder::new(&bundle.static_tree, Rule::MinSum, Traversal::Fast).unwrap();
    let mut sc_workspaces: Vec<_> = (0..BATCH_FRAMES)
        .map(|_| sc_dec.workspace::<i8>().unwrap())
        .collect();
    let scl_dec = SclDecoder::new(&bundle.static_tree, 4, Rule::MinSum, Traversal::Fast).unwrap();
    let mut scl_workspace = scl_dec.workspace::<i8>().unwrap();

    let mut out_u = vec![0u8; BATCH_FRAMES * 256];
    let mut results = vec![Err(Error::UnsupportedRule); BATCH_FRAMES];

    let mut group = c.benchmark_group("batch64_n256_k128");
    group.throughput(Throughput::Elements((BATCH_FRAMES * 256) as u64));

    group.bench_function("sc_i8/serial", |b| {
        b.iter(|| {
            sc::decode_batch_into(
                &sc_dec,
                black_box(&flat_i8),
                &mut sc_workspaces,
                &mut out_u,
                &mut results,
            );
            black_box(&out_u);
        });
    });

    for threads in [1usize, 2, 4, 8] {
        let pool = ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        group.bench_with_input(
            BenchmarkId::new("sc_i8/parallel", threads),
            &threads,
            |b, _| {
                b.iter(|| {
                    pool.install(|| {
                        sc::decode_batch_par_into(
                            &sc_dec,
                            black_box(&flat_i8),
                            &mut sc_workspaces,
                            &mut out_u,
                            &mut results,
                        );
                    });
                    black_box(&out_u);
                });
            },
        );
    }

    group.bench_function("scl_l4_i8/serial", |b| {
        b.iter(|| {
            scl::decode_batch_into(
                &scl_dec,
                black_box(&flat_i8),
                &mut scl_workspace,
                &mut out_u,
                &mut results,
            );
            black_box(&out_u);
        });
    });

    for threads in [1usize, 2, 4, 8] {
        let pool = ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        group.bench_with_input(
            BenchmarkId::new("scl_l4_i8/parallel", threads),
            &threads,
            |b, _| {
                b.iter(|| {
                    pool.install(|| {
                        scl::decode_batch_par_into(
                            &scl_dec,
                            black_box(&flat_i8),
                            &mut out_u,
                            &mut results,
                        )
                        .unwrap();
                    });
                    black_box(&out_u);
                });
            },
        );
    }

    group.finish();
}

fn configured_criterion() -> Criterion {
    let report = verify_all();
    assert_eq!(report.geometries_verified, 2);
    Criterion::default()
        .sample_size(20)
        .warm_up_time(Duration::from_millis(500))
        .measurement_time(Duration::from_millis(1500))
        .configure_from_args()
}

criterion_group! {
    name = benches;
    config = configured_criterion();
    targets =
        bench_sc_competitors,
        bench_scl_competitors,
        bench_self_baselines,
        bench_batch_scaling
}
criterion_main!(benches);
