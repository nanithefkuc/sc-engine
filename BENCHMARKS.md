# Benchmarks

## How to Read These Results
- Host order: `Intel Core i7-12700K (Golden Cove) / Intel Core i5-1135G7 (Willow Cove)` (`-` means not measured).
- Direction: lower `ns/op` is better.
- Geometry & accounting: polar block lengths `N in {256, 1024}` with information dimension `K = N / 2`; `batch64` processes `64` concatenated `N = 256, K = 128` frames (`16,384` coded bits per call). All measurements report per-call median latency with pre-allocated caller workspaces outside timed loops.

## Hosts & Provenance
| Host | Microarchitecture | Native Tier | `AFF3CT` MIPP `f32` Lanes | OS | Rust | Revision |
| --- | --- | --- | ---: | --- | --- | --- |
| Intel Core i7-12700K | Golden Cove | `v3` | `8` (AVX2/FMA) | Linux 7.2.6 x86_64 | rustc 1.100.1 | `v0` + `#4`/`#5`/`#6` (unreleased) |
| Intel Core i5-1135G7 | Willow Cove | `v4` | `16` (AVX-512F) | Linux 7.2.7 x86_64 | rustc 1.100.1 | `v0` + `#4`/`#5`/`#6` (unreleased) |

## Competitor Comparison (`f32`, `MinSum` / `Fast` Traversal)
| Decoder | Shape | List Size | `sc-engine` (`ns/op`) | `AFF3CT v4.8.0` (`ns/op`) | `syndrome 0.6.1` (`ns/op`) | `polar_codec 0.2.4` (`ns/op`) | `comnum-fec 0.3.1` (`ns/op`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SC | `N=256, K=128` | 1 | `738 / 1531` | `490 / 871` | `2914 / 5098` | `-` | `-` |
| SC | `N=1024, K=512` | 1 | `2553 / 5342` | `1892 / 3542` | `11539 / 21132` | `-` | `-` |
| SCL | `N=256, K=128` | 4 | `6339 / 13174` | `5472 / 9484` | `87111 / 158600` | `8246 / 17451` | `42845 / 84922` |
| SCL | `N=256, K=128` | 8 | `12163 / 24265` | `10848 / 17235` | `195590 / 361020` | `20447 / 38591` | `95735 / 179780` |
| SCL | `N=1024, K=512` | 4 | `20172 / 41181` | `19135 / 32928` | `350160 / 654100` | `38868 / 74579` | `193720 / 368160` |
| SCL | `N=1024, K=512` | 8 | `60997 / 103790` | `44925 / 70626` | `824450 / 1509900` | `94509 / 168130` | `392660 / 753820` |

## SC Single-Frame API (`sc::ScDecoder::decode_into`)
| Shape | Rule | Precision | Canonical (`ns/op`) | Fast (`ns/op`) |
| --- | --- | --- | ---: | ---: |
| `N=256, K=128` | `MinSum` | `i8` | `2930 / 5717` | `587 / 1251` |
| `N=256, K=128` | `MinSum` | `i16` | `2846 / 5465` | `656 / 1372` |
| `N=256, K=128` | `MinSum` | `f32` | `3279 / 6066` | `686 / 1472` |
| `N=256, K=128` | `Exact` | `f32` | `19959 / 35791` | `19953 / 35820` |
| `N=1024, K=512` | `MinSum` | `i8` | `12013 / 22022` | `2389 / 4715` |
| `N=1024, K=512` | `MinSum` | `i16` | `11760 / 21890` | `2193 / 4427` |
| `N=1024, K=512` | `MinSum` | `f32` | `13352 / 24030` | `2397 / 4993` |
| `N=1024, K=512` | `Exact` | `f32` | `85750 / 151080` | `85761 / 151070` |

### Paired Same-Session Native vs Scalar (`sc::ScDecoder::decode_into`, `CAND`)
| Shape | Rule | Precision | Canonical `scalar / native` | Fast `scalar / native` |
| --- | --- | --- | ---: | ---: |
| `N=256, K=128` | `MinSum` | `i8` | `1.022x / 0.944x` | `0.973x / 0.936x` |
| `N=256, K=128` | `MinSum` | `i16` | `1.091x / 1.046x` | `1.077x / 1.017x` |
| `N=256, K=128` | `MinSum` | `f32` | `1.027x / 1.009x` | `1.212x / 1.025x` |
| `N=256, K=128` | `Exact` | `f32` | `1.690x / 1.885x` | `1.694x / 1.885x` |
| `N=1024, K=512` | `MinSum` | `i8` | `1.083x / 1.083x` | `1.176x / 1.203x` |
| `N=1024, K=512` | `MinSum` | `i16` | `1.095x / 1.089x` | `1.223x / 1.207x` |
| `N=1024, K=512` | `MinSum` | `f32` | `1.057x / 1.062x` | `1.328x / 1.164x` |
| `N=1024, K=512` | `Exact` | `f32` | `2.122x / 2.341x` | `2.125x / 2.340x` |

## SCL Single-Frame API (`scl::SclDecoder::decode_into`, `MinSum`)
| Shape | Constraint | List Size | Precision | Canonical (`ns/op`) | Fast (`ns/op`) |
| --- | --- | ---: | --- | ---: | ---: |
| `N=256, K=128` | `Static` | 4 | `i8` | `22894 / 45817` | `6179 / 12591` |
| `N=256, K=128` | `Static` | 4 | `f32` | `23852 / 48692` | `6297 / 12886` |
| `N=256, K=128` | `Static` | 8 | `i8` | `44354 / 85206` | `11531 / 22548` |
| `N=256, K=128` | `Static` | 8 | `f32` | `47350 / 92280` | `12117 / 23778` |
| `N=256, K=128` | `Dynamic PC` | 4 | `i8` | `23855 / 47420` | `7477 / 15260` |
| `N=256, K=128` | `Dynamic PC` | 4 | `f32` | `24675 / 50170` | `7680 / 15875` |
| `N=256, K=128` | `Dynamic PC` | 8 | `i8` | `45483 / 87512` | `14065 / 27306` |
| `N=256, K=128` | `Dynamic PC` | 8 | `f32` | `48863 / 94293` | `14769 / 29100` |
| `N=1024, K=512` | `Static` | 4 | `i8` | `96857 / 200550` | `18730 / 36642` |
| `N=1024, K=512` | `Static` | 4 | `f32` | `104680 / 207480` | `18489 / 37651` |
| `N=1024, K=512` | `Static` | 8 | `i8` | `195010 / 368580` | `36856 / 67997` |
| `N=1024, K=512` | `Static` | 8 | `f32` | `214470 / 399510` | `35754 / 68632` |
| `N=1024, K=512` | `Dynamic PC` | 4 | `i8` | `99191 / 202270` | `22259 / 43366` |
| `N=1024, K=512` | `Dynamic PC` | 4 | `f32` | `105350 / 208520` | `22192 / 44453` |
| `N=1024, K=512` | `Dynamic PC` | 8 | `i8` | `199900 / 374490` | `42486 / 78916` |
| `N=1024, K=512` | `Dynamic PC` | 8 | `f32` | `216240 / 404620` | `41073 / 79041` |

## 64-Frame Batch API Under Single-Core Affinity (`N=256, K=128, MinSum i8, Fast`)
| Decoder | Dispatch Mode | `benches/decode` (`ns/op`) | `benches/compare` (`ns/op`) |
| --- | --- | ---: | ---: |
| SC | `serial` | `35604 / 53157` | `34359 / 55298` |
| SC | `parallel (1 thread)` | `36803 / 65022` | `37355 / 67958` |
| SC | `parallel (2 threads)` | `36641 / 64485` | `36901 / 67306` |
| SC | `parallel (4 threads)` | `36676 / 64476` | `36900 / 67336` |
| SC | `parallel (8 threads)` | `36797 / 64460` | `37011 / 67585` |
| SCL (`L=4`) | `serial` | `586160 / 1073900` | `387820 / 790210` |
| SCL (`L=4`) | `parallel (1 thread)` | `592060 / 1090900` | `391810 / 805580` |
| SCL (`L=4`) | `parallel (2 threads)` | `595760 / 1095400` | `393690 / 811280` |
| SCL (`L=4`) | `parallel (4 threads)` | `601080 / 1099300` | `397310 / 821860` |
| SCL (`L=4`) | `parallel (8 threads)` | `606120 / 1116400` | `402310 / 833370` |

## Paired Same-Session Before/After Highlights (`v0` → `v0 + #4/#5/#6`)
| Benchmark | Before (`v0`, `ns/op`) | After (`ns/op`) | Speedup (`before / after`) |
| --- | ---: | ---: | ---: |
| `sc_decode/n256_k128/minsum_i8/fast` | `955 / 2146` | `587 / 1251` | `1.63x / 1.72x` |
| `sc_decode/n256_k128/minsum_f32/canonical` | `3280 / 6309` | `3279 / 6066` | `1.00x / 1.04x` |
| `sc_decode/n256_k128/exact_f32/fast` | `33817 / 67930` | `19953 / 35820` | `1.69x / 1.90x` |
| `sc_decode/n1024_k512/minsum_i8/fast` | `4165 / 6937` | `2389 / 4715` | `1.74x / 1.47x` |
| `sc_decode/n1024_k512/minsum_i16/fast` | `3308 / 6922` | `2193 / 4427` | `1.51x / 1.56x` |
| `sc_decode/n1024_k512/minsum_f32/canonical` | `13302 / 25386` | `13352 / 24030` | `1.00x / 1.06x` |
| `sc_decode/n1024_k512/minsum_f32/fast` | `2813 / 5714` | `2397 / 4993` | `1.17x / 1.14x` |
| `sc_decode/n1024_k512/exact_f32/fast` | `191060 / 368890` | `85761 / 151070` | `2.23x / 2.44x` |
| `scl_decode/n256_k128/static/l4/i8/fast` | `9406 / 18267` | `6179 / 12591` | `1.52x / 1.45x` |
| `scl_decode/n1024_k512/static/l8/i8/fast` | `57393 / 110140` | `36856 / 67997` | `1.56x / 1.62x` |
| `scl_decode/n1024_k512/dynamic_pc/l8/i8/fast` | `54616 / 103630` | `42486 / 78916` | `1.29x / 1.31x` |
| `batch_scaling/n256_k128/sc_i8/serial` | `67348 / 148250` | `35604 / 53157` | `1.89x / 2.79x` |
| `batch_scaling/n256_k128/scl_l4_i8/serial` | `736740 / 1312300` | `586160 / 1073900` | `1.26x / 1.22x` |

## Unstable Cells
All candidate `benches/decode` and `benches/compare` rows had `< 3.4%` 3-round spread on Intel Core i7-12700K and `< 9.1%` 3-round spread on Intel Core i5-1135G7 (`<= 6.0%` for `benches/compare`). One baseline `v0` row exceeded `10%` spread:

| Table | Cell | Host | Round Medians (`ns/op`) | Spread | Note |
| --- | --- | --- | --- | ---: | --- |
| Baseline `v0` (`decode`) | `scl_decode/n256_k128/dynamic_pc/l8/f32/canonical` | Intel Core i5-1135G7 | `119760, 96992, 96819` | `23.69%` | Round 1 outlier; baseline table reports locked 3-round median `96992`. |

## Caveats & Measurement Details
- Benchmarks ran sequentially on each host under an exclusive CPU lock, single isolated physical core affinity, and disabled ASLR (`setarch -R`). Each row reports the median across 3 interleaved same-session Criterion rounds (`--warm-up-time 1 --measurement-time 2 --sample-size 30`).
- Every `benches/compare` execution runs `verify_all()` on `N = 256` and `N = 1024` BiAWGN common-random-number frames generated via `wchannel 0.2.0` before timed sampling, verifying decoded output equivalence across `sc-engine`, `AFF3CT v4.8.0` (`Decoder_polar_SC_fast_sys` / `Decoder_polar_SCL_fast_sys`, MIT license, pinned with MIT `MIPP` and built with `-march=native`), `syndrome 0.6.1`, `polar_codec 0.2.4`, and `comnum-fec 0.3.1`.
- Competitor cells marked `-` reflect missing standalone SC routines without list machinery in `polar_codec 0.2.4` and `comnum-fec 0.3.1`. Competitor comparison uses static zero-frozen polar codes because dynamic affine parity-check constraints (`FrozenSpec::Affine`) are not exposed by the tested external crates.
- `AFF3CT v4.8.0` uses unguarded host-native `-march=native` C++ compilation (8 `f32` lanes on Golden Cove, 16 `f32` lanes on Willow Cove) and does not implement dynamic affine parity checks, sentinel support validation, or `i8`/`i16` widened fixed-point paths.
- Multi-worker Rayon batch rows (`parallel (1..8 threads)`) executed inside a single pinned physical core to keep L3 and NUMA state constant, isolating pool scheduling overhead rather than multi-core speedup.
- Runtime dispatch resolved natively to `v3` (AVX2 + FMA + BMI1/BMI2) on Intel Core i7-12700K and `v4` (AVX-512F/BW/VL/DQ/CD) on Intel Core i5-1135G7. Tree recursion stays in baseline x86-64 code and forwards a hoisted zero-sized capability token only to guarded `#[archmage::attune(wrap)]` leaf kernels (`MIN_I16 = 64`, `MIN_32 = 8/16`, `MIN_U8 = 64`, `MIN_EXACT = 4/8`). On `N=256` `i8` (`i16` internal), `sc_decode/n256_k128/minsum_i8` remains slightly below `SIMD_BACKEND=scalar` (`0.973x` fast on Golden Cove; `0.944x` canonical / `0.936x` fast on Willow Cove) while still beating `v0` by `1.18x–1.72x` and beating `minsum_f32`.
