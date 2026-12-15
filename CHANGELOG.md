# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and releases follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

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
