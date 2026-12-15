> [!WARNING]
> This library was made with the help of AI. Audit the code yourself, or with
> your own agent before using.

# sc-engine — Successive-Cancellation and List Polar Decoding Engine

Successive-cancellation (`SC` / `Fast-SSC`) and bounded-list (`SCL` / `Fast-SSCL`)
decoding engine over natural-order binary Arıkan polar transforms
$G_N = F^{\otimes n}$ ($F = \begin{bmatrix} 1 & 0 \\ 1 & 1 \end{bmatrix}$).

`sc-engine` accepts compiled frozen-bit plans with static (`0`, `1`) and causal
affine parity constraints (`u_i = c ^ xor_{j in deps} u_j`), evaluates channel
observations via [`softmetric`](https://crates.io/crates/softmetric) LLR
representations (`i8`, `i16`, `f32`), and dispatches safe SIMD polar-tree
kernels via [`simdispatch`](https://crates.io/crates/simdispatch) and
[`archmage`](https://crates.io/crates/archmage).

The crate builds under `#![no_std]` with `alloc`, enforces
`#![forbid(unsafe_code)]`, and enables `#![warn(missing_docs)]`.

## Installation

The minimum supported Rust version is `1.93` (edition `2024`).

```toml
[dependencies]
sc-engine = "=0.1.0"
```

Setting `default-features = false` selects the `#![no_std]` + `alloc` scalar build.

### Features

`default = ["std", "simd"]`

| Feature | Default | Effect |
| --- | --- | --- |
| `std` | Yes | Enables `std` across `softmetric` and `simdispatch` for runtime CPU detection |
| `simd` | Yes | Implies `std`; enables safe runtime-dispatched `archmage` SIMD polar-tree kernels and `softmetric/simd` |
| `simd512` | No | Implies `simd`; enables opt-in AVX-512 (`V4`) kernels and forwards `avx512` / `simd512` to dependencies |
| `parallel` | No | Implies `std`; enables Rayon-backed `decode_batch_par_into` in `sc` and `scl` |
| `internals` | No | Visibility-only unstable tree-diagnostic, backend-query, math, and raw kernel helpers |

## Modules

Every stable item has one canonical export path across a closed surface:

| Module | Contents |
| --- | --- |
| `sc_engine` | `Error`, `Rule` (`MinSum`, `Exact`), `Traversal` (`Canonical`, `Fast`), `DecodeReport`, `PathMetric` (`Integer`, `Real`) |
| `sc_engine::tree` | `FrozenSpec`, `PolarTree`, `polar_transform_in_place` |
| `sc_engine::sc` | `ScDecoder`, `ScWorkspace`, `decode_batch_into`, *(parallel)* `decode_batch_par_into` |
| `sc_engine::scl` | `SclDecoder`, `SclWorkspace`, `Candidate`, `Candidates`, `decode_batch_into`, *(parallel)* `decode_batch_par_into` |
| `sc_engine::internals` *(feature `internals`, unstable)* | `NodeSummary`, `active_backend`, `node_summary`, `softplus_neg_f64`, `f_min_sum_i32`, `f_min_sum_f32`, `f_exact_into`, `g_i32_finite`, `g_i32_sentinel`, `g_f32_finite`, `g_f32_sentinel`, `g_f32_exact`, `xor_assign_u8`, `rate0_cost_i32_finite`, `rep_costs_i32_finite`, `hard_parity_min_i32` |

## Quick Start

```rust
use sc_engine::sc::ScDecoder;
use sc_engine::scl::SclDecoder;
use sc_engine::tree::{FrozenSpec, PolarTree, polar_transform_in_place};
use sc_engine::{Rule, Traversal};

let spec = [
    FrozenSpec::FrozenZero,
    FrozenSpec::FrozenZero,
    FrozenSpec::FrozenZero,
    FrozenSpec::Free,
    FrozenSpec::FrozenZero,
    FrozenSpec::Free,
    FrozenSpec::Free,
    FrozenSpec::Free,
];
let tree = PolarTree::new(&spec).unwrap();

let u = [0u8, 0, 0, 1, 0, 1, 0, 1];
let mut codeword = u;
polar_transform_in_place(&mut codeword);

let channel: [i8; 8] = codeword.map(|bit| if bit == 0 { 12 } else { -12 });

let sc = ScDecoder::new(&tree, Rule::MinSum, Traversal::Fast).unwrap();
let mut sc_ws = sc.workspace::<i8>().unwrap();
let mut sc_out = [0u8; 8];
let sc_report = sc.decode_into(&channel, &mut sc_ws, &mut sc_out).unwrap();
assert_eq!(sc_report.surviving_paths, 1);
assert_eq!(sc_out, u);

let scl = SclDecoder::new(&tree, 4, Rule::MinSum, Traversal::Fast).unwrap();
let mut scl_ws = scl.workspace::<i8>().unwrap();
let mut scl_out = [0u8; 8];
let scl_report = scl.decode_into(&channel, &mut scl_ws, &mut scl_out).unwrap();
assert!(scl_report.surviving_paths >= 1);
assert_eq!(scl_out, u);
```

## Benchmarks

See [`BENCHMARKS.md`](BENCHMARKS.md) for benchmark surfaces and measurement
methodology.

## License

MIT; see [`LICENSE`](LICENSE).
