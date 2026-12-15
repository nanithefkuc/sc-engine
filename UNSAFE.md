# `sc-engine` Unsafe Residue Ledger

The `sc-engine` library target (`src/lib.rs`) enforces `#![forbid(unsafe_code)]`
and contains **zero** `unsafe` code: all SIMD kernels (`src/kernel/*.rs`) use
safe `#[archmage::arcane]` / `#[archmage::rite]` capability tokens over typed
slice chunks (`as_chunks` / `as_chunks_mut`). `benches/decode.rs` and
`benches/compare/` also enforce `#![forbid(unsafe_code)]`.

The sole surviving `unsafe` residue in this repository lives in the isolated
counting-allocator integration test (`tests/zero_alloc.rs`), where each item
carries per-item `#[allow(unsafe_code)]` and an adjacent `SINCE–THUS` safety
proof (`RULES.md` `A4`, `K1`):

| Where | Why unsafe remains |
| --- | --- |
| `tests/zero_alloc.rs`: `GlobalAlloc` counting-allocator shim (`alloc`, `alloc_zeroed`, `dealloc`, `realloc`) | Test-only process-wide allocation counter proving steady-state zero allocation across `ScDecoder` and `SclDecoder` execution paths; forwards unchanged layouts and pointers to `std::alloc::System` using a `const`-initialized `thread_local!` `Cell` and fallible `try_with` to avoid re-entrancy or unwinding. |
