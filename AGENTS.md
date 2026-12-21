# AGENTS.md — `sc-engine`

Crate-local authority for `sc-engine` (Layer 3: successive-cancellation `SC` /
`Fast-SSC` and bounded-list `SCL` / `Fast-SSCL` decoding over natural-order
binary Arıkan polar transforms `G_N = F^{⊗ n}`).

## Toolchain, Features & Commands

- MSRV: Rust `1.93`, edition `2024`, `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, `#![warn(missing_docs)]`.
- Dependencies (`U4`): SemVer caret floors `softmetric = "0.1.0"` (`default-features = false`), `simdispatch = "0.2.1"` (`default-features = false`), optional `archmage = "0.9.33"`, optional `rayon = "1.12.0"`. Dev-only: `wchannel` (`tag = "v0.2.0"`), `criterion = "0.8"`.
- Features (`default = ["std", "simd"]`):
  - `std`: enables `softmetric/std` and `simdispatch/std`.
  - `simd`: implies `std`; enables `dep:archmage` and `softmetric/simd` for safe runtime-dispatched polar-tree kernels.
  - `simd512`: implies `simd`; enables `softmetric/simd512`, `simdispatch/avx512`, `archmage/avx512` (x86-64 `V4` opt-in).
  - `parallel`: implies `std`; enables `dep:rayon` for `sc::decode_batch_par_into` and `scl::decode_batch_par_into`.
  - `internals`: visibility-only `[]` gate exposing `sc_engine::internals`.
- Commands (`justfile`): `just doctor`, `just test [ARGS]` / `just test tiers` (`v4 v3 v2 v1 scalar`), `just validate [all|lint|doc|features|examples|coverage|cross|api|package|publish-dry]` (`coverage` >= 95% lines). Execute `just bench` / `just bench-compare` only on compute nodes under exclusive CPU lock and `ETALE_CORE`.

## Closed Public Module Set (`A1`, `A2`)

| Module | Canonical Owned Surface |
| --- | --- |
| `sc_engine` (root) | `Error` (`#[non_exhaustive]`), `Rule` (`#[non_exhaustive]`: `MinSum`, `Exact`), `Traversal` (`#[non_exhaustive]`: `Canonical`, `Fast`), `DecodeReport`, `PathMetric` (`Integer`, `Real`) |
| `sc_engine::tree` | `FrozenSpec<'a>`, `PolarTree`, `polar_transform_in_place` |
| `sc_engine::sc` | `ScDecoder<'t>`, `ScWorkspace<L>`, `decode_batch_into`, *(parallel)* `decode_batch_par_into` |
| `sc_engine::scl` | `SclDecoder<'t>`, `SclWorkspace<L>`, `Candidate<'a>`, `Candidates<'a>`, `decode_batch_into`, *(parallel)* `decode_batch_par_into` |
| `sc_engine::internals` *(unstable)* | `NodeSummary`, `active_backend`, `node_summary`, `softplus_neg_f64`, `f_min_sum_i32`, `f_min_sum_f32`, `f_exact_into`, `g_i32_finite`, `g_i32_sentinel`, `g_f32_finite`, `g_f32_sentinel`, `g_f32_exact`, `xor_assign_u8`, `rate0_cost_i32_finite`, `rep_costs_i32_finite`, `hard_parity_min_i32` |

## Error Classification (`A3`)

| Class | Mechanism | Conditions |
| --- | --- | --- |
| `E1` | Sealed traits / bounds | `L: softmetric::llr::Llr` (`i8`, `i16`, `f32`); `#[non_exhaustive]` enums (`Error`, `Rule`, `Traversal`) |
| `E3` | `#[track_caller]` panic | `polar_transform_in_place`: zero/non-power-of-two len or byte `> 1`; `decode_into` / `decode_with_into` / batch: mismatched `channel`/`out_u`/`workspaces` length, `frames * N` overflow, or incompatible workspace `(len, list_size, rule, kind, dynamic)` |
| `E4` | `Result<_, Error>` | See `Error` variant table below (all 8 variants constructed in `src/`) |

| Variant | Construction Condition |
| --- | --- |
| `InvalidLength { len }` | `PolarTree::new`: `spec.len() == 0` or not a power of two |
| `InvalidListSize { size }` | `SclDecoder::new`: `list_size == 0` or `list_size > 65_535` |
| `NonCausalDependency { target, dependency }` | `PolarTree::new`: `Affine` dependency `>= target` |
| `DuplicateDependency { target, dependency }` | `PolarTree::new`: repeated `Affine` dependency on `target` |
| `UnsupportedRule` | `ScDecoder::workspace`, `SclDecoder::workspace`, `scl::decode_batch_par_into`: `Rule::Exact` on `i8` / `i16` |
| `GeometryOverflow { count, factor }` | `PolarTree::new` / `workspace`: `N * max_mag > i32::MAX - 1`, `u32` offset, or byte layout overflow |
| `ReserveFailed { bytes }` | Fallible `try_reserve_exact` reservation failure |
| `EmptySupport { bit }` | Channel `±INFINITY` conflicts with constraints or opposite sentinels collide in `g` (transactional: `out_u` untouched) |

## Domain Invariants

- **Natural-order transform (`G_N`):** All plans, decoders, and `polar_transform_in_place` operate in natural Arıkan order (`F = [[1, 0], [1, 1]]`); `polar_transform_in_place` is an involution (`G_N^2 = I`).
- **Widened `i32` / unclipped `f32` `MinSum` vs `Exact`:** Fixed-point `i8` (`max_mag = 63`) and `i16` (`max_mag = 16_383`) ingest into `i32` (`±I32_POS_INF = ±i32::MAX`, `I32_FINITE_MAX = i32::MAX - 1`) with `N * max_mag <= I32_FINITE_MAX` checked upfront so finite `g` never clips or overflows; path metrics accumulate in `u64` (`PathMetric::Integer`). `f32` `MinSum` runs unclipped (`NaN`/`-0.0` normalized at ingest, `±f32::MAX` overflow clamp in finite `g`, `f64` path metric). `Rule::Exact` (`f32` only) uses `softmetric::ops::{boxplus_exact, combine}` (`±1e6` clamped) and deterministic pure-Rust `softplus_neg_f64` without `libm`.
- **`Fast` vs `Canonical` tie equivalence:** Bottom-up compilation detects maximal `Rate0`, `Rep`, `Rate1`, and `Spc { parity }` nodes. `ScDecoder` `Fast` falls back to `Canonical` under sentinels (`Rate1`/`Spc` or infeasible `Rate0`/`Rep`) and exact tie ambiguities (`min1 == 0` in `Rate1`, `min2 == 0` or `req == 1 && min1 == min2` in `Spc`), guaranteeing bit-exact canonical equivalence for fixed-point `MinSum`. `SclDecoder` `Fast` commits `Rate1`/`Spc` only when certified (`c_pm < discard_floor` and `c_pm < b_bound`) and restores canonical `(path_metric, lex_rank)` order (`u` sorted lexicographically per parent `lex_rank`).
- **Stack-lifetime lazy banks & CoW `u` history:** `SclWorkspace` uses flat per-path `alpha` and `beta_left` stage bank pointer tables with synchronous stack-lifetime bank reuse plus per-slot `beta_right` scratch, reserving reference-counted `BankTracker` and chunked `U_CHUNK = 64`-byte CoW `u` history (`needs_u_update` gating) for dynamic `Affine` plans. Steady-state `decode_into` / `decode_with_into` / `decode_batch_into` allocate zero heap bytes (`A4`).
- **`simdispatch` X2 exception & `#![forbid(unsafe_code)]`:** `src/lib.rs` enforces `#![forbid(unsafe_code)]`. Like `lattice-engine`, `sc-engine` directly owns safe `#[archmage::attune]` polar-tree kernels over `as_chunks` / `as_chunks_mut` (`x86_64` V1–V4, `aarch64` NEON, `wasm32` `simd128`) and resolves `SC_ENGINE_TIERS` once via `simdispatch::Selection::new("SIMD_BACKEND")` in `LazyLock` (`K2`; never calls `simdispatch::backend()`). `src/lib.rs` and `mod.rs` files hold declarations, docs, and canonical re-exports only.
