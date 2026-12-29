# kverify

**Zero-annotation symbolic silicon safety verifier and critical-shape synthesizer for heterogeneous GPU and decoupled-DMA NPU kernels.**

`kverify` is a pure-Rust static symbolic safety analyzer and SMT obligation prover that consumes compiler-emitted intermediate representations directly—**NVIDIA PTX** (`SM80` Ampere through `SM100a`/`SM120` Blackwell), **Huawei CANN 9.1 HIVM MLIR** (`Ascend 910B` / `910C` / `310P`), and **BiSheng CCE LLVM 15 IR**—checking memory footprints, multi-pipe synchronization, cache-coherence rules, narrow-integer casts, launch-ABI bit-widths, and IEEE-754 special-value hazards across a declared symbolic shape polytope on CPU with **zero GPU/NPU hardware occupancy**.

## Why `kverify`?

Dynamic testing, sanitizers (`compute-sanitizer`, `mssanitizer`), and CPU functional emulators execute concrete small shapes on a subset of source constructs. They miss shape-dependent 32-bit stride wraparounds above 2–4 GiB, coarse-granularity asynchronous DMA tail races, decoupled NPU scalar D-Cache coherence omissions (`dcci`), hardware-reserved global barrier flag collisions, and compiler backend miscompilations. Interactive proof assistants (such as Lean-based kernel verifiers) require thousands of lines of human-authored inductive invariants per kernel.

`kverify` operates **pre-device** and **zero-annotation** on real compiler outputs:

1. **Fail-Closed Tri-State Verdicts**: Terminates in `PROVED` (exit `0`, all modeled obligations discharged under the declared host-device contract), `REFUTED` (exit `1`, concrete counterexample dimension and coordinate witness), or `UNKNOWN` (exit `2`, unsupported IR construct, non-closed symbolic parameter, or solver timeout). Passing `--dump-smt2` exports the executed `QF_LIA`/`QF_NIA`/`QF_BV`/`QF_FP` SMT-LIB2 obligation transcript for standalone Z3 replay (`unsat` across discharged obligations, `sat` on confirmed counterexample queries, with zero vacuous placeholder assertions).
2. **Physical Footprint vs. Logical View**: Models bus transaction granularities (`AlignUp(L, g)`), top-of-SRAM system-reserved stack/metadata regions (e.g., Ascend DaVinci UB `[180224, 196608)`), narrow 32-bit address widening, and host-to-device launch descriptor bit-widths (e.g., CANN `uint16` `blockDim`).
3. **Decoupled Multi-Engine & Capacity-Aware Pipeline Cutoff Verification**: Verifies asynchronous SIMT + TMA/TMEM lifecycles on Hopper/Blackwell (`mbarrier`, `tcgen05`, cluster barriers) and 7-pipe decoupled DaVinci NPU queues (`PIPE_S`, `PIPE_V`, `PIPE_M`, `PIPE_MTE1/2/3`, `PIPE_FIX`), capacity-bounded non-blocking semaphores (`SEMAPHORE_CAPACITY_OVERFLOW` when cross-iteration signals lack reverse backpressure within counter capacity $K_c$, aligned with the capacity-aware cutoff horizon $P + S \cdot (\max_c (A_c K_c) + 2) + E + 1$), `hivm.part_of_mix` split-core AIC/AIV handshakes, `SyncAll` reserved flags (`[11, 13]`), and mandatory `dcci` cache-line flushes between scalar `PIPE_S` and DMA `PIPE_MTE2/3`.
4. **IEEE-754 Product Domain & Bit-Exact `QF_FP` Discharge**: Combines a 7-atom extended IEEE-754 lattice with outward-1-ULP-rounded `f32` magnitude intervals (supporting optional contract `max_abs` input bounds, conservative finite-to-`±inf` overflow, trip-bounded loop widening, and SSA self-cancellation) plus in-process Z3 `QF_FP` (`(_ FloatingPoint 8 24)`) bit-exact discharge on acyclic global-store DAGs.
5. **Address-Sensitive Schedule Equivalence & Critical-Shape Synthesis**: `verify-equiv` checks observational global-store equivalence while preserving symbolic input byte offsets, respecting IEEE-754 non-associativity, discharging acyclic float identities (such as `x + x == 2.0 * x`) via `QF_FP`, and failing closed to `UNKNOWN` outside `QF_FP`. `synthesize-shapes` extracts branch guards, unaligned vector tails, ring-buffer wrap horizons, and narrow-counter cliffs for downstream hardware differential testing.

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

## Evaluation & Empirical Scope

- **Reproducible In-Repository Regression & Adversarial Suite (`crates/kverify-cli/tests/`)**: Covers **67 end-to-end verification, equivalence, SMT-LIB2 replay, and soundness checks** across CUDA 13 PTX, CANN 9.1 HIVM MLIR, and BiSheng CCE LLVM 15 IR (including finite-float overflow cascades `(x * x) - (x * x)`, correlated self-cancellation `sqrt(x - x)`, IEEE-754 non-associativity, distinct-offset & vector-lane equivalence refutation, and cross-iteration semaphore capacity overflow), plus 7 mechanical governance checks (`cargo test --workspace`).
- **Offline Production Ascend 910B3 Audit (`463` compiled HIVM MLIR kernels / `926` contract-interval tasks across `Liger-Kernel`, `vllm-ascend`, and `sgl-kernel-npu`)**: Completed 926 tasks in `42.87 s` on a 6-worker CPU laptop with a **`920 / 926 = 99.35%` deterministic decidability rate** (fraction of runs terminating in `PROVED` or `REFUTED` rather than `UNKNOWN`, not a ground-truth recall claim), surfacing recurrence/varlen cross-slot write corruption, unmasked speculative-decoding OOB reads, missing `PIPE_S` $\leftrightarrow$ `PIPE_MTE2/3` `dcci` cache-coherence flushes, `>4 GiB` paged-attention `int32` stride overflows, and `SyncAll` reserved-flag collisions.

## Quickstart

### Option A: `pip` / `uv` Wheel Install (Zero System Dependencies, Bundled Z3 & Silicon Specs)

Install the self-contained Python binary wheel into any virtualenv (`x86_64` Linux, Kunpeng/`aarch64` Linux, or Apple Silicon `arm64` macOS — no Rust toolchain or system `libz3` required):

```bash
pip install kverify
# Or run directly without installing: uvx kverify --version

kverify check kernel.mlir --contract kernel.contract.json --arch ascend_dav_c220_hivm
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

1. **Verify a compiled kernel IR against a symbolic host-device contract** (plus optional standalone Z3 SMT-LIB2 obligation transcript export):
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
- `crates/kverify-prover`: Factored native-AST Z3 discharge engine (`QF_BV`, Presburger linear envelopes with nonlinear model verification, and pure `QF_FP` IEEE-754 bit-blasting), capacity-aware Periodic Pipeline Cutoff synchronization prover, 7-atom $\times$ outward-rounded interval IEEE-754 abstract interpreter, address-sensitive equivalence prover, and critical-shape optimizer.
- `crates/kverify-cli`: Command-line interface plus end-to-end functional, certificate-replay, and mechanical governance test suites.

Formal mathematical specifications and engineering laws:
- [Compiler Pipeline Architecture and System Invariants](docs/01-architecture-and-invariants.md)
- [Formal Semantics and the Periodic Pipeline Cutoff Theorem](docs/02-formal-semantics-and-cutoff-theorem.md)
- [Declarative Silicon Semantics](docs/03-declarative-silicon-axioms.md)
- [Repository Governance Charter](AGENTS.md)

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT License](LICENSE-MIT) at your option.
