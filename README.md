# kverify

**Zero-annotation symbolic silicon safety verifier and critical-shape synthesizer for heterogeneous GPU and decoupled-DMA NPU kernels.**

`kverify` is a pure-Rust static formal verifier that consumes compiler-emitted intermediate representations directly—**NVIDIA PTX** (`SM80` Ampere through `SM100a`/`SM120` Blackwell), **Huawei CANN 9.1 HIVM MLIR** (`Ascend 910B` / `910C` / `310P`), and **BiSheng CCE LLVM 15 IR**—proving memory, synchronization, cache-coherence, narrow-integer, launch-ABI, and IEEE-754 special-value safety across the entire symbolic shape polytope on a standard CPU with **zero GPU/NPU hardware occupancy** (~235 ms median latency per kernel).

## Why `kverify`?

Dynamic testing, sanitizers (`compute-sanitizer`, `mssanitizer`), and CPU functional emulators execute concrete small shapes on a subset of source constructs. They miss shape-dependent 32-bit stride wraparounds above 2–4 GiB, coarse-granularity asynchronous DMA tail races, decoupled NPU scalar D-Cache coherence omissions (`dcci`), hardware-reserved global barrier flag collisions, and compiler backend miscompilations. Interactive proof assistants (such as Lean-based kernel verifiers) require thousands of lines of human-authored inductive invariants per kernel.

`kverify` operates **pre-device** and **zero-annotation** on real compiler outputs:

1. **Fail-Closed Tri-State Verdicts**: Terminates strictly in `PROVED` (exit `0`, mathematically safe across all admissible symbolic shapes, with optional standalone auditable SMT-LIB2 proof certificate replay), `REFUTED` (exit `1`, concrete counterexample shape and coordinate witness), or `UNKNOWN` (exit `2`, outside decidable fragment or solver timeout).
2. **Physical Footprint vs. Logical View**: Models bus transaction granularities (`AlignUp(L, g)`), top-of-SRAM system-reserved stack/metadata regions (e.g., Ascend DaVinci UB `[180224, 196608)`), narrow 32-bit address widening, and host-to-device launch descriptor bit-widths (e.g., CANN `uint16` `blockDim`).
3. **Decoupled Multi-Engine & Pipeline Cutoff Verification**: Verifies asynchronous SIMT + TMA/TMEM lifecycles on Hopper/Blackwell (`mbarrier`, `tcgen05`, cluster barriers) and 7-pipe decoupled DaVinci NPU queues (`PIPE_S`, `PIPE_V`, `PIPE_M`, `PIPE_MTE1/2/3`, `PIPE_FIX`), bounded hardware event flags, `hivm.part_of_mix` split-core AIC/AIV handshakes, `SyncAll` reserved flags (`[11, 13]`), and mandatory `dcci` cache-line flushes between scalar `PIPE_S` and DMA `PIPE_MTE2/3` via the **Periodic Pipeline Cutoff Theorem**.
4. **Specification-Free IEEE-754 Special-Value & Sign Lattice**: Detects reachable `(-inf) + (+inf)`, `0 * inf`, `0 / 0`, `log(0)` poles, negative `sqrt`/`log` domain collapses, and non-saturating FP8 conversions at global memory stores without user-written functional specifications.
5. **Critical-Shape Synthesis**: Extracts branch guards, unaligned vector tails, ring-buffer wrap horizons, and narrow-counter cliffs to synthesize compact boundary shapes for downstream hardware differential testing.

## Supported Silicon & Defect Taxonomy

All silicon parameters reside exclusively in declarative architecture specifications under [`archs/`](archs/) with zero vendor branching in IR, middle-end, or prover crates:

| Silicon Specification | Target Architecture | Primary Frontends | Key Hardware & Protocol Invariants Checked |
| :--- | :--- | :--- | :--- |
| `ascend_dav_c220` | Huawei Ascend 910B (Atlas A2, Ascend C `TPipe`) | BiSheng CCE LLVM 15, CANN 9.1 HIVM MLIR | 7-pipe event flags, `hivm.part_of_mix` cross-core flags, `SyncAll` reserved flags `[11, 13]`, UB `[0, 180224)` vs. top-16KiB `TPipe`-reserved ceiling, 32B DMA tail races, `PIPE_S` $\leftrightarrow$ `PIPE_MTE2/3` `dcci` coherence, `u16` launch ABI |
| `ascend_dav_c220_hivm` | Huawei Ascend 910B (Atlas A2, pure HIVM / Triton-Ascend) | CANN 9.1 HIVM MLIR | Full `192 KiB` (`196,608 B`) non-`TPipe` UB budget, 7-pipe event flags, `SyncAll` / SuperKernel reserved cross-core flags `[11, 13]`, `PIPE_S` $\leftrightarrow$ `PIPE_MTE2/3` `dcci` coherence |
| `ascend_dav_c310` | Huawei Ascend 910C (Atlas A3) | CANN 9.1 HIVM MLIR, BiSheng CCE LLVM 15 | DaVinci C310 SRAM capacities, multi-engine event conservation, cross-core barrier flags, `dcci` coherence |
| `ascend_dav_m200` | Huawei Ascend 310P | CANN HIVM MLIR, BiSheng CCE LLVM 15 | DaVinci M200 SRAM ceilings, DMA alignment & tail isolation |
| `cuda_sm80` | NVIDIA Ampere (`SM80`) | CUDA PTX | Shared/Global bounds, inter-block write races, `cp.async` commit/wait ordering, warp-vote masks, 32-bit stride overflow |
| `cuda_sm90a` | NVIDIA Hopper (`SM90a`) | CUDA PTX | `mbarrier` arrival/phase protocols, TMA asynchronous transaction accounting, `wgmma` group synchronization |
| `cuda_sm100a` | NVIDIA Datacenter Blackwell (`SM100a`) | CUDA PTX | Dynamic Tensor Memory (`tcgen05.alloc` / `dealloc` / `wait`), single-lane barrier init, cooperative cluster barrier balance |
| `cuda_sm120` | NVIDIA Workstation Blackwell (`SM120`) | CUDA PTX | Blackwell SM120 shared SRAM pools, narrow-float conversions, asynchronous copy pipelines |

## Production Benchmark Results

- **Cross-Architecture Ground-Truth Suite (`73` kernels across CUDA PTX, Ascend HIVM MLIR, and BiSheng CCE LLVM 15)**: **`73 / 73` (`100.0%` exact match)**, **`0` false positives**, **`0` false alarms**, **`233.2 ms` median latency**.
- **Large-Scale Production Ascend 910B3 Audit (`463` compiled HIVM MLIR kernels / `926` symbolic interval tasks across `Liger-Kernel`, `vllm-ascend`, and `sgl-kernel-npu`)**: Completed all **926 verification tasks in `42.87 s`** on a 6-worker CPU laptop (**`920 / 926 = 99.35%` deterministically decided**), uncovering previously unknown recurrence/varlen cross-slot corruption bugs, unmasked speculative-decoding OOB reads, handwritten Ascend C `SetValue` missing-`dcci` cache-coherence defects, `>4 GiB` paged-attention `int32` overflows, and backend compiler codegen defects (`SyncAll`/SuperKernel reserved-flag collisions and missing `PIPE_S` $\leftrightarrow$ `PIPE_MTE3` `dcci` flushes).

## Quickstart

### Option A: Prebuilt Binaries (Zero Dependencies, Bundled Z3)

Download the standalone archive for Linux `x86_64` (`glibc >= 2.35`), Linux `aarch64` (Kunpeng / ARM64 servers), or macOS `arm64` from [GitHub Releases](https://github.com/cunninghamcard-bit/kverify/releases/latest):

```bash
# Target triples: x86_64-unknown-linux-gnu | aarch64-unknown-linux-gnu | aarch64-apple-darwin
curl -fsSL https://github.com/cunninghamcard-bit/kverify/releases/download/v0.1.0/kverify-v0.1.0-x86_64-unknown-linux-gnu.tar.gz | tar xz
cd kverify-v0.1.0-x86_64-unknown-linux-gnu

./kverify check corpus/cann91_bishengir/hivm_extracted_scalar_mte3_coherence.mlir \
  --contract corpus/cann91_bishengir/hivm_extracted_scalar_mte3_coherence.contract.json \
  --arch ascend_dav_c220_hivm
```

### Option B: Build from Source

- Rust `1.80+` (2021 edition)
- Z3 theorem prover development headers and binary:
  - **Ubuntu / Debian**: `sudo apt-get install libz3-dev z3 libclang-dev pkg-config`
  - **Arch Linux**: `sudo pacman -S z3 clang`
  - **macOS (Homebrew)**:
    ```bash
    brew install z3
    export Z3_SYS_Z3_HEADER="$(brew --prefix z3)/include/z3.h"
    export LIBRARY_PATH="$(brew --prefix z3)/lib"
    export DYLD_LIBRARY_PATH="$(brew --prefix z3)/lib"
    ```

### Build & Run Verification Suite

```bash
cargo test --workspace
cargo build --release -p kverify-cli
```

### CLI Usage

1. **Verify a compiled kernel IR against a symbolic host-device contract** (plus optional standalone Z3 proof certificate export):
   ```bash
   ./target/release/kverify check \
     corpus/cann91_bishengir/vadd_hivm_sync_after.mlir \
     --contract corpus/cann91_bishengir/vadd_hivm.contract.json \
     --arch ascend_dav_c220 \
     --out-report report.json \
     --dump-smt2 obligations.smt2
   ```
   Exit codes: `0` (`PROVED`), `1` (`REFUTED` with concrete witness assignment in JSON), `2` (`UNKNOWN`).

2. **Synthesize minimal boundary-covering critical shapes for hardware differential testing**:
   ```bash
   ./target/release/kverify synthesize-shapes \
     corpus/cann91_bishengir/matmul_hivm_sync_after.mlir \
     --contract corpus/cann91_bishengir/matmul_hivm.contract.json \
     --arch ascend_dav_c220 \
     --out-shapes shapes.json
   ```

3. **Verify observational global-store equivalence across baseline and optimized kernel IRs**:
   ```bash
   ./target/release/kverify verify-equiv \
     baseline.ptx candidate.ptx \
     --contract kernel.contract.json \
     --arch cuda_sm90a
   ```

## Workspace Architecture & Mathematical Foundations

- `crates/kverify-core`: Declarative silicon schema loader, symbolic host-device ABI contract parser, and structured JSON report/witness types.
- `crates/kverify-ir`: Unified SSA control-flow graph, dominator/post-dominator trees, typed symbolic algebra, and hardware memory/synchronization primitives.
- `crates/kverify-frontends`: Structural lifters for NVIDIA PTX, Huawei CANN 9.1 HIVM MLIR, and BiSheng CCE LLVM 15 IR.
- `crates/kverify-middle`: Backward cone-of-influence (COI) slicer with per-obligation taint isolation, natural loop-nest extractor, `egg` equality-saturation e-graph rewriter, zero-hint magic-multiplier Euclidean `div/mod` reconstructor, and scalar evolution (`scev`) solver.
- `crates/kverify-prover`: Three-layer stateless native-AST Z3 discharge engine (`QF_BV` + Presburger linear envelopes with nonlinear model verification), Periodic Pipeline Cutoff dynamic-instance synchronization prover, 7-atom IEEE-754 special-value/sign abstract interpreter, equivalence prover, and critical-shape optimizer.
- `crates/kverify-cli`: Command-line interface plus end-to-end functional, certificate-replay, and mechanical governance test suites.

Formal mathematical specifications and engineering laws:
- [Compiler Pipeline Architecture and System Invariants](docs/01-architecture-and-invariants.md)
- [Formal Semantics and the Periodic Pipeline Cutoff Theorem](docs/02-formal-semantics-and-cutoff-theorem.md)
- [Declarative Silicon Semantics](docs/03-declarative-silicon-axioms.md)
- [Repository Governance Charter](AGENTS.md)

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT License](LICENSE-MIT) at your option.
