# Benchmarks

## How to Read These Results
- Host order: `Intel Core i7-12700K (Golden Cove) / Intel Core i5-1135G7 (Willow Cove)` (`-` means not measured).
- Direction: lower `ns/op` is better.
- Geometry & accounting: polar block lengths `N in {256, 1024}` with information dimension `K = N / 2`; `batch64` processes `64` concatenated `N = 256, K = 128` frames (`16,384` coded bits per call). All measurements report per-call median latency with pre-allocated caller workspaces outside timed loops.

## Hosts & Provenance
| Host | Microarchitecture | Native Tier | OS | Rust | Revision |
| --- | --- | --- | --- | --- | --- |
| Intel Core i7-12700K | Golden Cove | `v3` | Linux 7.2.6 x86_64 | rustc 1.100.1 | `v0` (unreleased) |
| Intel Core i5-1135G7 | Willow Cove | `v4` | Linux 7.2.7 x86_64 | rustc 1.100.1 | `v0` (unreleased) |

## Competitor Comparison (`f32`, `MinSum` / `Fast` Traversal)
| Decoder | Shape | List Size | `sc-engine` (`ns/op`) | `syndrome 0.6.1` (`ns/op`) | `polar_codec 0.2.4` (`ns/op`) | `comnum-fec 0.3.1` (`ns/op`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| SC | `N=256, K=128` | 1 | `819 / 1734` | `2709† / 5050` | `-` | `-` |
| SC | `N=1024, K=512` | 1 | `2978 / 6111` | `12156‡ / 21011` | `-` | `-` |
| SCL | `N=256, K=128` | 4 | `6403 / 13398` | `87004 / 155430` | `8321 / 20891` | `42782 / 84122` |
| SCL | `N=256, K=128` | 8 | `12030 / 24799` | `197800 / 350830` | `20670 / 38481` | `95088 / 179340` |
| SCL | `N=1024, K=512` | 4 | `20076 / 41490§` | `364090 / 646680` | `38991 / 74323` | `192730 / 369800` |
| SCL | `N=1024, K=512` | 8 | `59444 / 101590` | `826310 / 1473100` | `94776 / 166890` | `390000 / 752060` |

## SC Single-Frame API (`sc::ScDecoder::decode_into`)
| Shape | Rule | Precision | Canonical (`ns/op`) | Fast (`ns/op`) |
| --- | --- | --- | ---: | ---: |
| `N=256, K=128` | `MinSum` | `i8` | `3481 / 6495` | `921 / 2095` |
| `N=256, K=128` | `MinSum` | `i16` | `3498 / 6488` | `923 / 2048` |
| `N=256, K=128` | `MinSum` | `f32` | `3395 / 6498` | `809 / 1697` |
| `N=256, K=128` | `Exact` | `f32` | `34006 / 68046` | `34014 / 68015` |
| `N=1024, K=512` | `MinSum` | `i8` | `14250 / 26053` | `4179 / 6758` |
| `N=1024, K=512` | `MinSum` | `i16` | `14283 / 26129` | `3257 / 6716` |
| `N=1024, K=512` | `MinSum` | `f32` | `13851 / 26029` | `2853 / 5815` |
| `N=1024, K=512` | `Exact` | `f32` | `188600 / 370080` | `189240 / 368990` |

## SCL Single-Frame API (`scl::SclDecoder::decode_into`, `MinSum`)
| Shape | Constraint | List Size | Precision | Canonical (`ns/op`) | Fast (`ns/op`) |
| --- | --- | ---: | --- | ---: | ---: |
| `N=256, K=128` | `Static` | 4 | `i8` | `24894 / 52589` | `9359 / 18435` |
| `N=256, K=128` | `Static` | 4 | `f32` | `24923 / 51650` | `6465 / 13916` |
| `N=256, K=128` | `Static` | 8 | `i8` | `46993 / 96042` | `14286 / 27830` |
| `N=256, K=128` | `Static` | 8 | `f32` | `49185 / 95163` | `12180 / 25179` |
| `N=256, K=128` | `Dynamic PC` | 4 | `i8` | `25686 / 54062` | `9258 / 18405` |
| `N=256, K=128` | `Dynamic PC` | 4 | `f32` | `25753 / 53615` | `8037 / 17197` |
| `N=256, K=128` | `Dynamic PC` | 8 | `i8` | `48344 / 98699` | `15570 / 30390` |
| `N=256, K=128` | `Dynamic PC` | 8 | `f32` | `50610 / 98339` | `15054 / 30622` |
| `N=1024, K=512` | `Static` | 4 | `i8` | `106910 / 217840` | `19926 / 38396` |
| `N=1024, K=512` | `Static` | 4 | `f32` | `109460 / 218690` | `18823 / 40435` |
| `N=1024, K=512` | `Static` | 8 | `i8` | `207400 / 401770` | `57143 / 112670` |
| `N=1024, K=512` | `Static` | 8 | `f32` | `226660 / 412950` | `35320 / 73188` |
| `N=1024, K=512` | `Dynamic PC` | 4 | `i8` | `108700 / 224060` | `25210 / 49511` |
| `N=1024, K=512` | `Dynamic PC` | 4 | `f32` | `110520 / 222450` | `22436 / 47814` |
| `N=1024, K=512` | `Dynamic PC` | 8 | `i8` | `211370 / 409690` | `53745 / 104750` |
| `N=1024, K=512` | `Dynamic PC` | 8 | `f32` | `226490 / 415650` | `41008 / 84116` |

## 64-Frame Batch API Under Single-Core Affinity (`N=256, K=128, MinSum i8, Fast`)
| Decoder | Dispatch Mode | Latency (`ns/op`) |
| --- | --- | ---: |
| SC | `serial` | `65217 / 141970` |
| SC | `parallel (1 thread)` | `67845 / 155090` |
| SC | `parallel (2 threads)` | `67843 / 154410` |
| SC | `parallel (4 threads)` | `68129 / 154500` |
| SC | `parallel (8 threads)` | `68467 / 155420` |
| SCL (`L=4`) | `serial` | `730060 / 1312400` |
| SCL (`L=4`) | `parallel (1 thread)` | `739500 / 1330800` |
| SCL (`L=4`) | `parallel (2 threads)` | `743670 / 1338800` |
| SCL (`L=4`) | `parallel (4 threads)` | `747190 / 1365500` |
| SCL (`L=4`) | `parallel (8 threads)` | `752340 / 1374800` |

## Unstable Cells
| Table | Cell | Host | Round Medians (`ns/op`) | Spread | Note |
| --- | --- | --- | --- | ---: | --- |
| Competitor Comparison | `SC (N=256, K=128) / syndrome 0.6.1`† | Intel Core i7-12700K | `2709, 2688, 3035` | `12.91%` | Round 3 outlier; table reports locked 3-round median `2709`. |
| Competitor Comparison | `SC (N=1024, K=512) / syndrome 0.6.1`‡ | Intel Core i7-12700K | `12377, 12156, 11176` | `10.75%` | Lower round 3 sample; table reports locked 3-round median `12156`. |
| Competitor Comparison | `SCL (N=1024, K=512, L=4) / sc-engine`§ | Intel Core i5-1135G7 | `41334, 46936, 41490` | `13.55%` | Single-round outlier on round 2; table reports locked 3-round median `41490`. |

All `benches/decode` `sc-engine` rows had `<= 7.49%` 3-round spread on Intel Core i7-12700K and `<= 5.43%` on Intel Core i5-1135G7.

## Caveats & Measurement Details
- Benchmarks ran sequentially on each host under an exclusive CPU lock, single isolated physical core affinity, and disabled ASLR (`setarch -R`). Each row reports the median across 3 independent Criterion rounds (`--warm-up-time 1 --measurement-time 2 --sample-size 30`).
- Every `benches/compare` execution runs `verify_all()` on `N = 256` and `N = 1024` BiAWGN common-random-number frames generated via `wchannel 0.2.0` before timed sampling, verifying decoded output equivalence across `sc-engine`, `syndrome 0.6.1`, `polar_codec 0.2.4`, and `comnum-fec 0.3.1`.
- Competitor cells marked `-` reflect missing standalone SC routines without list machinery in `polar_codec 0.2.4` and `comnum-fec 0.3.1`. Competitor comparison uses static zero-frozen polar codes because dynamic affine parity-check constraints (`FrozenSpec::Affine`) are not exposed by the tested external crates.
- Multi-worker Rayon batch rows (`parallel (1..8 threads)`) executed inside a single pinned physical core to keep L3 and NUMA state constant, isolating pool scheduling overhead rather than multi-core speedup.
- Runtime dispatch resolved natively to `v3` (AVX2 + FMA + BMI1/BMI2) on Intel Core i7-12700K and `v4` (AVX-512F/BW/VL/DQ/CD) on Intel Core i5-1135G7.
