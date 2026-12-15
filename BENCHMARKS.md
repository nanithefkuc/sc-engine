# Benchmarks

## How to Read These Results
- Host order: `Intel Core i7-12700K (Golden Cove) / Intel Core i5-1135G7 (Willow Cove)` (`-` means not measured).
- Direction: lower `ns/op` is better.
- Geometry & accounting: polar block lengths `N in {256, 1024}` with information dimension `K = N / 2`; `batch64` processes `64` concatenated `N = 256, K = 128` frames (`16,384` coded bits per call). All measurements report per-call median latency with pre-allocated caller workspaces outside timed loops.

## Hosts & Provenance
| Host | Microarchitecture | Native Tier | OS | Rust | Revision |
| --- | --- | --- | --- | --- | --- |
| Intel Core i7-12700K | Golden Cove | `v3_gfni_crypto` | Linux 7.2.6 x86_64 | rustc 1.100.1 | `0.1.0` |
| Intel Core i5-1135G7 | Willow Cove | `v4` | Linux 7.2.7 x86_64 | rustc 1.100.1 | `0.1.0` |

## Competitor Comparison (`f32`, `MinSum` / `Fast` Traversal)
| Decoder | Shape | List Size | `sc-engine` (`ns/op`) | `syndrome 0.6.1` (`ns/op`) | `polar_codec 0.2.4` (`ns/op`) | `comnum-fec 0.3.1` (`ns/op`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| SC | `N=256, K=128` | 1 | `1869 / 3863` | `2923 / 5010` | `-` | `-` |
| SC | `N=1024, K=512` | 1 | `7012 / 14975` | `11551 / 20968` | `-` | `-` |
| SCL | `N=256, K=128` | 4 | `18248 / 37018` | `86077 / 159320` | `8253† / 17346` | `42629 / 85775` |
| SCL | `N=256, K=128` | 8 | `46452 / 87507` | `197090 / 354790` | `20872 / 38281` | `94813 / 183050` |
| SCL | `N=1024, K=512` | 4 | `76023 / 146010` | `359350 / 649780` | `38677 / 74335` | `191880 / 376040` |
| SCL | `N=1024, K=512` | 8 | `174980 / 325870` | `811550 / 1471300` | `94533 / 167730` | `389380 / 762230` |

## SC Single-Frame API (`sc::ScDecoder::decode_into`)
| Shape | Rule | Precision | Canonical (`ns/op`) | Fast (`ns/op`) |
| --- | --- | --- | ---: | ---: |
| `N=256, K=128` | `MinSum` | `i8` | `5163 / 10822` | `2006 / 4383` |
| `N=256, K=128` | `MinSum` | `i16` | `5181 / 10701` | `1981 / 4316` |
| `N=256, K=128` | `MinSum` | `f32` | `5145 / 11476` | `1814 / 3857` |
| `N=256, K=128` | `Exact` | `f32` | `34604 / 69851` | `34563 / 70011` |
| `N=1024, K=512` | `MinSum` | `i8` | `21219 / 43174` | `7314 / 16168` |
| `N=1024, K=512` | `MinSum` | `i16` | `21197 / 43505` | `7315 / 16144` |
| `N=1024, K=512` | `MinSum` | `f32` | `21050 / 46478` | `6959 / 14876` |
| `N=1024, K=512` | `Exact` | `f32` | `179050 / 358380` | `179140 / 358610` |

## SCL Single-Frame API (`scl::SclDecoder::decode_into`, `MinSum`)
| Shape | Constraint | List Size | Precision | Canonical (`ns/op`) | Fast (`ns/op`) |
| --- | --- | ---: | --- | ---: | ---: |
| `N=256, K=128` | `Static` | 4 | `i8` | `48727 / 106670` | `20989 / 42958` |
| `N=256, K=128` | `Static` | 4 | `f32` | `53902 / 115020` | `18823 / 37636` |
| `N=256, K=128` | `Static` | 8 | `i8` | `93030 / 195980` | `37807 / 75490` |
| `N=256, K=128` | `Static` | 8 | `f32` | `106420 / 218160` | `37611 / 74281` |
| `N=256, K=128` | `Dynamic PC` | 4 | `i8` | `49357 / 107610` | `21390 / 43630` |
| `N=256, K=128` | `Dynamic PC` | 4 | `f32` | `55267 / 116890` | `21256 / 42945` |
| `N=256, K=128` | `Dynamic PC` | 8 | `i8` | `93809 / 197990` | `40548 / 81650` |
| `N=256, K=128` | `Dynamic PC` | 8 | `f32` | `109170 / 221980` | `42445 / 83517` |
| `N=1024, K=512` | `Static` | 4 | `i8` | `204470 / 442320` | `59496 / 122650` |
| `N=1024, K=512` | `Static` | 4 | `f32` | `225940 / 475100` | `63395 / 128950` |
| `N=1024, K=512` | `Static` | 8 | `i8` | `416260 / 850910` | `166620 / 324030` |
| `N=1024, K=512` | `Static` | 8 | `f32` | `480260 / 955100` | `133360 / 263980` |
| `N=1024, K=512` | `Dynamic PC` | 4 | `i8` | `207690 / 447030` | `67063 / 138260` |
| `N=1024, K=512` | `Dynamic PC` | 4 | `f32` | `232450 / 482710` | `68958 / 139530` |
| `N=1024, K=512` | `Dynamic PC` | 8 | `i8` | `421730 / 859010` | `163420 / 314920` |
| `N=1024, K=512` | `Dynamic PC` | 8 | `f32` | `472230 / 949810` | `149270 / 290810` |

## 64-Frame Batch API Under Single-Core Affinity (`N=256, K=128, MinSum i8, Fast`)
| Decoder | Dispatch Mode | Latency (`ns/op`) |
| --- | --- | ---: |
| SC | `serial` | `133900 / 294260` |
| SC | `parallel (1 thread)` | `136300 / 303190` |
| SC | `parallel (2 threads)` | `136140 / 301720` |
| SC | `parallel (4 threads)` | `136500 / 301450` |
| SC | `parallel (8 threads)` | `136910 / 302460` |
| SCL (`L=4`) | `serial` | `1663600 / 3137800` |
| SCL (`L=4`) | `parallel (1 thread)` | `1673000 / 3153400` |
| SCL (`L=4`) | `parallel (2 threads)` | `1675900 / 3175900` |
| SCL (`L=4`) | `parallel (4 threads)` | `1682300 / 3192200` |
| SCL (`L=4`) | `parallel (8 threads)` | `1686100 / 3200600` |

## Unstable Cells
| Table | Cell | Host | Round Medians (`ns/op`) | Spread | Note |
| --- | --- | --- | --- | ---: | --- |
| Competitor Comparison | `SCL (N=256, K=128, L=4) / polar_codec 0.2.4`† | Intel Core i7-12700K | `8253, 8229, 10276` | `24.80%` | Discrete bimodal jump on round 3; table reports locked 3-round median `8253`. All `sc-engine` measurements had `<= 4.49%` 3-round spread. |

## Caveats & Measurement Details
- Benchmarks ran sequentially on each host under an exclusive CPU lock, single isolated physical core affinity, and disabled ASLR (`setarch -R`). Each row reports the median across 3 independent Criterion rounds (`--warm-up-time 1 --measurement-time 2 --sample-size 30`).
- Every `benches/compare` execution runs `verify_all()` on `N = 256` and `N = 1024` BiAWGN common-random-number frames generated via `wchannel 0.2.0` before timed sampling, verifying decoded output equivalence across `sc-engine`, `syndrome 0.6.1`, `polar_codec 0.2.4`, and `comnum-fec 0.3.1`.
- Competitor cells marked `-` reflect missing standalone SC routines without list machinery in `polar_codec 0.2.4` and `comnum-fec 0.3.1`. Competitor comparison uses static zero-frozen polar codes because dynamic affine parity-check constraints (`FrozenSpec::Affine`) are not exposed by the tested external crates.
- Multi-worker Rayon batch rows (`parallel (1..8 threads)`) executed inside a single pinned physical core to keep L3 and NUMA state constant, isolating pool scheduling overhead rather than multi-core speedup.
- Runtime dispatch resolved natively to `v3_gfni_crypto` (AVX2 + GFNI/VAES/VPCLMULQDQ) on Intel Core i7-12700K and `v4` (AVX-512F/BW/VL/DQ/VBMI/VBMI2/VNNI/BITALG/VPOPCNTDQ + GFNI/VAES/VPCLMULQDQ) on Intel Core i5-1135G7.
