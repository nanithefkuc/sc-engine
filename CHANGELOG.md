# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and releases follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Changed

- `sc_engine::tree`: packed `CompiledNode` boolean flags into `flags: u8` with
  precomputed zero-`beta0` `Rep` propagation (`is_zero_rep_beta0`), and added
  inline `u64` SWAR butterfly stages in `polar_transform_in_place` so transforms
  up to length `64` run inline without kernel dispatch overhead.
- `sc_engine::sc`: fused `Rate0` all-zero left subtrees (`f_min_sum` cost +
  `g_zero`) in `Fast` traversal using SIMD kernels for zero-`beta` subtrees.
- `sc_engine::scl`: replaced `BankTracker` stage tracking with stack-lifetime
  `alpha`/`beta` bank indexing and split left/right `beta` pools in
  `SclWorkspace`, added inline SWAR combine XOR helpers and bitmask M6.2 commit
  bookkeeping for list sizes up to `64`, routed finite `Fast` decoding through a
  dedicated path with `Rate0` and `Rep` (`zero_beta0`) left shortcuts and
  batched multi-path SIMD kernels, and added two-stage adaptive flip selection,
  early certification exit, threshold pruning, `m = 2`/`4` extractors, and
  bitmask/packed `lex_rank` restoration in `Fast-SSCL`.
- Safe `archmage` SIMD kernels (`x86_64` `V1`–`V4`): added zero-`beta` `g`,
  `Rep` cost, fused `Rate0` `f`/`g_zero`, SIMD top-`r` extraction (`r <= 5`),
  and multi-path batched kernel wrappers with strict ascending `f64` reductions.
  See [BENCHMARKS.md](BENCHMARKS.md) for updated locked measurements.
- Relaxed dependency requirements in `Cargo.toml` from exact (`=`) pins to
  SemVer caret floors (with `rayon = "1.12.0"`) and migrated SIMD kernels
  (`x86_64`, `aarch64`, `wasm32`) to `#[archmage::attune]`.

## [0.1.0] - Unreleased

### Added

- Initial `sc-engine` Layer-3 crate for successive-cancellation (`SC` /
  `Fast-SSC`) and list (`SCL` / `Fast-SSCL`) decoding over natural-order binary
  Arıkan polar transforms (`#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`,
  `#![warn(missing_docs)]`, MSRV `1.93`, edition `2024`).
- Root types (`Error`, `Rule::{MinSum, Exact}`, `Traversal::{Canonical, Fast}`,
  `DecodeReport`, `PathMetric::{Integer, Real}`) covering widened fixed-point
  (`i8`, `i16` in `i32` / `u64`), unclipped `f32` MinSum, and `f32` exact
  log-domain boxplus + deterministic `#![no_std]` softplus path metrics.
- `sc_engine::tree`: `FrozenSpec` (`Free`, `FrozenZero`, `FrozenOne`, causal
  `Affine`), compiled `PolarTree` bottom-up maximal constituent plans
  (`Rate0`, `Rep`, `Rate1`, `Spc`) and CSR dynamic affine dependency graphs,
  plus `polar_transform_in_place`.
- `sc_engine::sc`: `ScDecoder`, reusable `ScWorkspace<L>`, transactional
  `decode_into`, sequential `decode_batch_into`, and Rayon `parallel`-gated
  `decode_batch_par_into`.
- `sc_engine::scl`: `SclDecoder`, Tal–Vardy lazy-copy `alpha`/`beta` stage banks
  and 64-byte chunked CoW `u` history in `SclWorkspace<L>`, `Candidate` /
  `Candidates` outer-check selection (`decode_with_into`, `select`), certified
  Fast-SSCL constituent shortcuts with canonical tie-break equivalence, and
  sequential/parallel batch helpers.
- Safe `archmage` SIMD polar-tree kernels (`x86_64` V1–V4 with `simd512`,
  `aarch64` NEON, `wasm32` `simd128`) dispatched via `simdispatch`, plus
  visibility-only `internals` diagnostics and Criterion / competitor benchmark
  harnesses.
