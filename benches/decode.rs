//! Public-API Criterion benchmarks for `sc-engine` SC, Fast-SSC, SCL, Fast-SSCL,
//! dynamic affine PC-Polar, and batch scaling decoders.

#![forbid(unsafe_code)]

use std::hint::black_box;

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use sc_engine::sc::{self, ScDecoder};
use sc_engine::scl::{self, SclDecoder};
use sc_engine::tree::{FrozenSpec, PolarTree, polar_transform_in_place};
use sc_engine::{Error, Rule, Traversal};
use softmetric::channel::awgn_llr_into;
use softmetric::llr::Llr;
use softmetric::quantize::UniformQuantizer;
use wchannel::binary::Bits;
use wchannel::observation::BiAwgn;
use wchannel::rng::{Domain, FrameAddress, Seed};

#[cfg(feature = "parallel")]
use criterion::BenchmarkId;
#[cfg(feature = "parallel")]
use rayon::ThreadPoolBuilder;

const BATCH_FRAMES: usize = 64;

#[derive(Clone)]
enum OwnedSpec {
    Free,
    FrozenZero,
    Affine { constant: bool, deps: Vec<usize> },
}

fn polarization_weight(index: usize, stages: u32) -> f64 {
    let mut weight = 0.0f64;
    for bit in 0..stages {
        if ((index >> bit) & 1) != 0 {
            weight += 2.0f64.powf(0.25 * f64::from(bit));
        }
    }
    weight
}

fn build_owned_specs(n: usize, k: usize, dynamic_pc: bool) -> Vec<OwnedSpec> {
    assert!(n.is_power_of_two() && k <= n);
    let stages = n.trailing_zeros();
    let mut ranked: Vec<(f64, usize)> = (0..n)
        .map(|i| (polarization_weight(i, stages), i))
        .collect();
    ranked.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| b.1.cmp(&a.1)));

    let mut is_free = vec![false; n];
    for &(_, idx) in ranked.iter().take(k) {
        is_free[idx] = true;
    }

    let mut specs: Vec<OwnedSpec> = is_free
        .iter()
        .map(|&free| {
            if free {
                OwnedSpec::Free
            } else {
                OwnedSpec::FrozenZero
            }
        })
        .collect();

    if dynamic_pc {
        // Place causal parity-check affine constraints across distinct 64-byte `u` chunks.
        let targets = [n / 4, n / 2, (3 * n) / 4];
        for (parity_idx, &anchor) in targets.iter().enumerate() {
            let Some(target) = (anchor..n).find(|&pos| !is_free[pos]) else {
                continue;
            };
            let earlier_free: Vec<usize> = (0..target).filter(|&pos| is_free[pos]).collect();
            if earlier_free.is_empty() {
                continue;
            }
            let mut deps = Vec::new();
            let mut seen_chunk = usize::MAX;
            for &pos in &earlier_free {
                let chunk = pos / 64;
                if chunk != seen_chunk {
                    deps.push(pos);
                    seen_chunk = chunk;
                }
            }
            if deps.len() == 1 && earlier_free.len() > 1 {
                deps.push(earlier_free[earlier_free.len() - 1]);
            }
            if deps.len() > 4 {
                let step = deps.len() / 4;
                let picked: Vec<usize> =
                    deps.iter().copied().step_by(step.max(1)).take(4).collect();
                deps = picked;
            }
            deps.sort_unstable();
            deps.dedup();
            specs[target] = OwnedSpec::Affine {
                constant: !parity_idx.is_multiple_of(2),
                deps,
            };
        }
    }

    specs
}

fn compile_tree(specs: &[OwnedSpec]) -> PolarTree {
    let borrowed: Vec<FrozenSpec<'_>> = specs
        .iter()
        .map(|entry| match entry {
            OwnedSpec::Free => FrozenSpec::Free,
            OwnedSpec::FrozenZero => FrozenSpec::FrozenZero,
            OwnedSpec::Affine { constant, deps } => FrozenSpec::Affine {
                constant: *constant,
                dependencies: deps.as_slice(),
            },
        })
        .collect();
    PolarTree::new(&borrowed).unwrap()
}

fn encode_frame(specs: &[OwnedSpec], seed: u64) -> (Vec<u8>, Vec<u8>) {
    let n = specs.len();
    let mut rng = Seed::new(seed).stream(0).rng(Domain::BitFlip);
    let mut u = vec![0u8; n];
    for (i, entry) in specs.iter().enumerate() {
        u[i] = match entry {
            OwnedSpec::Free => (rng.next_u64() & 1) as u8,
            OwnedSpec::FrozenZero => 0,
            OwnedSpec::Affine { constant, deps } => {
                let mut acc = u8::from(*constant);
                for &dep in deps {
                    acc ^= u[dep];
                }
                acc
            }
        };
    }
    let mut x = u.clone();
    polar_transform_in_place(&mut x);
    (u, x)
}

struct FrameLlrs {
    f32_llrs: Vec<f32>,
    i16_llrs: Vec<i16>,
    i8_llrs: Vec<i8>,
}

fn noisy_frame_llrs(codeword: &[u8], code_rate: f64, seed: Seed, frame: u64) -> FrameLlrs {
    let n = codeword.len();
    let mut ch =
        BiAwgn::from_eb_n0_db(seed.frame(FrameAddress { link: 0, frame }), 4.0, code_rate).unwrap();
    let received = ch.apply(Bits::unpacked(codeword)).unwrap();
    let mut f32_llrs = vec![0.0f32; n];
    awgn_llr_into(&received, ch.variance(), &mut f32_llrs);

    let mut i16_llrs = vec![0i16; n];
    UniformQuantizer::<i16>::default().quantize_into(&f32_llrs, &mut i16_llrs);

    let mut i8_llrs = vec![0i8; n];
    UniformQuantizer::<i8>::default().quantize_into(&f32_llrs, &mut i8_llrs);

    FrameLlrs {
        f32_llrs,
        i16_llrs,
        i8_llrs,
    }
}

fn bench_sc_case<L: Llr>(
    group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
    name: &str,
    tree: &PolarTree,
    rule: Rule,
    traversal: Traversal,
    channel: &[L],
) {
    let dec = ScDecoder::new(tree, rule, traversal).unwrap();
    let mut ws = dec.workspace::<L>().unwrap();
    let mut out = vec![0u8; tree.len()];
    dec.decode_into(channel, &mut ws, &mut out).unwrap();

    group.bench_function(name, |b| {
        b.iter(|| {
            black_box(
                dec.decode_into(black_box(channel), &mut ws, &mut out)
                    .unwrap(),
            )
        });
    });
}

fn bench_scl_case<L: Llr>(
    group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
    name: &str,
    tree: &PolarTree,
    list_size: usize,
    traversal: Traversal,
    channel: &[L],
) {
    let dec = SclDecoder::new(tree, list_size, Rule::MinSum, traversal).unwrap();
    let mut ws = dec.workspace::<L>().unwrap();
    let mut out = vec![0u8; tree.len()];
    dec.decode_into(channel, &mut ws, &mut out).unwrap();

    group.bench_function(name, |b| {
        b.iter(|| {
            black_box(
                dec.decode_into(black_box(channel), &mut ws, &mut out)
                    .unwrap(),
            )
        });
    });
}

fn bench_sc_decode(c: &mut Criterion) {
    let seed = Seed::new(0x5343_5F42_454E_4348);
    for (n, k) in [(256usize, 128usize), (1024usize, 512usize)] {
        let specs = build_owned_specs(n, k, false);
        let tree = compile_tree(&specs);
        let (_, cw) = encode_frame(&specs, 0x5343_4D53_4700 + n as u64);
        let llrs = noisy_frame_llrs(&cw, k as f64 / n as f64, seed, n as u64);

        let mut group = c.benchmark_group(format!("sc_decode/n{n}_k{k}"));
        group.throughput(Throughput::Elements(n as u64));

        for (trav_name, traversal) in [
            ("canonical", Traversal::Canonical),
            ("fast", Traversal::Fast),
        ] {
            bench_sc_case(
                &mut group,
                &format!("minsum_i8/{trav_name}"),
                &tree,
                Rule::MinSum,
                traversal,
                &llrs.i8_llrs,
            );
            bench_sc_case(
                &mut group,
                &format!("minsum_i16/{trav_name}"),
                &tree,
                Rule::MinSum,
                traversal,
                &llrs.i16_llrs,
            );
            bench_sc_case(
                &mut group,
                &format!("minsum_f32/{trav_name}"),
                &tree,
                Rule::MinSum,
                traversal,
                &llrs.f32_llrs,
            );
            bench_sc_case(
                &mut group,
                &format!("exact_f32/{trav_name}"),
                &tree,
                Rule::Exact,
                traversal,
                &llrs.f32_llrs,
            );
        }

        group.finish();
    }
}

fn bench_scl_decode(c: &mut Criterion) {
    let seed = Seed::new(0x5343_4C5F_4245_4E43);
    for (n, k) in [(256usize, 128usize), (1024usize, 512usize)] {
        let mut group = c.benchmark_group(format!("scl_decode/n{n}_k{k}"));
        group.throughput(Throughput::Elements(n as u64));

        for (mode_name, dynamic_pc) in [("static", false), ("dynamic_pc", true)] {
            let specs = build_owned_specs(n, k, dynamic_pc);
            let tree = compile_tree(&specs);
            assert_eq!(tree.has_dynamic(), dynamic_pc);
            let (_, cw) = encode_frame(&specs, 0x5343_4C4D_0000 + n as u64 + u64::from(dynamic_pc));
            let llrs = noisy_frame_llrs(&cw, k as f64 / n as f64, seed, n as u64);

            for list_size in [4usize, 8usize] {
                for (trav_name, traversal) in [
                    ("canonical", Traversal::Canonical),
                    ("fast", Traversal::Fast),
                ] {
                    bench_scl_case(
                        &mut group,
                        &format!("{mode_name}/l{list_size}/i8/{trav_name}"),
                        &tree,
                        list_size,
                        traversal,
                        &llrs.i8_llrs,
                    );
                    bench_scl_case(
                        &mut group,
                        &format!("{mode_name}/l{list_size}/f32/{trav_name}"),
                        &tree,
                        list_size,
                        traversal,
                        &llrs.f32_llrs,
                    );
                }
            }
        }

        group.finish();
    }
}

fn bench_batch_scaling(c: &mut Criterion) {
    let n = 256usize;
    let k = 128usize;
    let specs = build_owned_specs(n, k, false);
    let tree = compile_tree(&specs);
    let seed = Seed::new(0x4241_5443_485F_5343);

    let mut flat_i8 = Vec::with_capacity(BATCH_FRAMES * n);
    for frame in 0..BATCH_FRAMES {
        let (_, cw) = encode_frame(&specs, 0x4241_5400 + frame as u64);
        let llrs = noisy_frame_llrs(&cw, k as f64 / n as f64, seed, frame as u64);
        flat_i8.extend_from_slice(&llrs.i8_llrs);
    }

    let sc_dec = ScDecoder::new(&tree, Rule::MinSum, Traversal::Fast).unwrap();
    let mut sc_workspaces: Vec<_> = (0..BATCH_FRAMES)
        .map(|_| sc_dec.workspace::<i8>().unwrap())
        .collect();
    let scl_dec = SclDecoder::new(&tree, 4, Rule::MinSum, Traversal::Fast).unwrap();
    let mut scl_workspace = scl_dec.workspace::<i8>().unwrap();

    let mut out_u = vec![0u8; BATCH_FRAMES * n];
    let mut results = vec![Err(Error::UnsupportedRule); BATCH_FRAMES];

    sc::decode_batch_into(
        &sc_dec,
        &flat_i8,
        &mut sc_workspaces,
        &mut out_u,
        &mut results,
    );
    assert!(results.iter().all(Result::is_ok));

    scl::decode_batch_into(
        &scl_dec,
        &flat_i8,
        &mut scl_workspace,
        &mut out_u,
        &mut results,
    );
    assert!(results.iter().all(Result::is_ok));

    let mut group = c.benchmark_group("batch_scaling/n256_k128");
    group.throughput(Throughput::Elements((BATCH_FRAMES * n) as u64));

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

    #[cfg(feature = "parallel")]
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

    #[cfg(feature = "parallel")]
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

criterion_group!(
    benches,
    bench_sc_decode,
    bench_scl_decode,
    bench_batch_scaling
);
criterion_main!(benches);
