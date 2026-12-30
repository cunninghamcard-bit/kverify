# kverify

[![PyPI](https://img.shields.io/pypi/v/kverify.svg)](https://pypi.org/project/kverify/)
[![License](https://img.shields.io/badge/license-Apache--2.0%20OR%20MIT-blue.svg)](LICENSE-APACHE)

`kverify` is a static formal verification tool for GPU and NPU kernels. It analyzes compiled intermediate representations—**NVIDIA PTX**, **Huawei CANN HIVM MLIR**, and **BiSheng CCE LLVM IR**—on CPU without target accelerator hardware, producing structured JSON verification reports, concrete counterexample inputs, and standalone SMT-LIB2 proof transcripts.

`kverify` is designed to sit inside automated kernel-engineering workflows where coding agents generate, optimize, and revise GPU/NPU kernels before running hardware benchmarks.

## Motivation: Static Verification for Kernel Coding Agents

Coding agents that write or optimize custom kernels typically validate candidates with randomized tensor tests (`torch.allclose`) over a small set of fixed shapes. Fixed-shape randomized testing frequently misses defects that only trigger at specific dimensions, memory alignments, or thread schedules:

- 32-bit signed integer index wraparound on large tensor strides or sequence lengths.
- Out-of-bounds memory accesses and uninitialized register reads on unaligned tail blocks.
- Missing or misordered asynchronous synchronization (`cp.async`, `mbarrier`, `tcgen05`, `hivm.hir.set_flag` / `wait_flag`) and semaphore counter capacity overflows across loop iterations.
- Missing cache-coherence flushes (`hivm.hir.dcci`) between scalar units and DMA engines on decoupled NPU pipelines.
- IEEE-754 floating-point edge cases (`NaN`, `±Inf`, division by zero, catastrophic cancellation, and narrowing conversion underflow/overflow).

`kverify` checks compiled IR over symbolic dimension intervals on CPU and returns deterministic tri-state verdicts that an agent can act on directly:

| Verdict | Exit Code | Meaning | Agent Action |
| :--- | :---: | :--- | :--- |
| `PROVED` | `0` | All modeled safety or equivalence obligations hold across the contract domain. | Proceed to hardware benchmarking or replay the exported `.smt2` proof script with `z3`. |
| `REFUTED` | `1` | At least one obligation is violated on a valid contract input. | Inspect `findings[].rule_id` and `findings[].witness` (dimensions, block/thread indices, IEEE-754 input bit patterns) to repair the kernel. |
| `UNKNOWN` | `2` | Analysis could not prove or refute an obligation (e.g., unbound scalar, unsupported IR op, or solver resource limit). | Inspect diagnostics to tighten the contract or fall back to targeted runtime testing. |

## Features

- **Memory Safety and Launch ABI Verification**: Checks global memory and on-chip SRAM bounds (including hardware DMA alignment granularities and system-reserved SRAM ranges), cross-block physical write races, output write coverage, and host launch-grid integer bit-width limits.
- **Multi-Engine and Asynchronous Synchronization Verification**: Models CUDA SIMT barriers, `cp.async` commit/wait groups, Hopper/Blackwell `mbarrier` transaction-byte phases, `wgmma`, Tensor Memory (`tcgen05`) lifecycles, and cluster barriers, as well as Ascend DaVinci 7-pipe (`PIPE_S`, `PIPE_V`, `PIPE_M`, `PIPE_MTE1/2/3`, `PIPE_FIX`) event conservation, hardware semaphore capacities, reserved `SyncAll` flags, and scalar-DMA cache coherence.
- **Fixed-Width Integer and IEEE-754 Floating-Point Reasoning**: Checks fixed-width integer overflow and division by zero using `QF_BV` and linear/nonlinear integer arithmetic; combines an outward-rounded IEEE-754 interval domain with bit-exact `QF_FP` solving to check `NaN`, `±Inf`, zero division, and `fp16`/`bf16` conversions.
- **Bilateral Equivalence Checking (`verify-equiv`)**: Compares a baseline kernel IR against an optimized candidate IR under the same contract, reporting either observational equivalence (`PROVED`), well-definedness or output separation with a concrete input witness (`REFUTED`), or inconclusive status (`UNKNOWN`).
- **Boundary Shape Synthesis (`synthesize-shapes`)**: Extracts boundary dimension tuples (tail-block remainders, loop trip thresholds, alignment boundaries) from kernel control flow and memory expressions to augment hardware test suites.
- **Standalone SMT-LIB2 Transcripts (`--dump-smt2`)**: Exports self-contained SMT-LIB2 obligation scripts and obligation manifests so external SMT solvers (such as `z3`) can independently verify discharged `unsat` obligations and `sat` counterexample models without trusting the `kverify` binary.

## Comparison and Benchmarks

| Dimension | [TensorLean](https://github.com/TensorLean/TensorLean) (`arXiv:2612.05654`) | [SentryWard](https://github.com/gpu-verifier/sentryward) | `kverify` |
| :--- | :--- | :--- | :--- |
| **Supported Targets / IRs** | NVIDIA PTX | NVIDIA PTX (Hopper / Blackwell) | **NVIDIA PTX (`SM80–SM120`), Huawei CANN HIVM MLIR, BiSheng CCE LLVM IR** |
| **Required Per-Kernel Input** | Hand-authored Lean 4 tensor specification (`specs/`) + assertion hints on complex loops | Concrete `input.json`; PyTorch `reference.py` required for functional checks | **Declarative shape/buffer `contract.json` only (no functional spec or reference code required for safety checks)** |
| **Shape & Launch Domain** | Symbolic valid inputs and launch configurations | **Fixed problem sizes and fixed launch configuration** | **Symbolic dimension intervals and launch bounds (`synthesize-shapes` extracts boundary cases)** |
| **Synchronization & Memory Coherence** | Symbolic happens-before and race-freedom on PTX | SIMT barriers, `mbarrier`, TMA byte counts, `tcgen05` TMEM lifetimes (assumes immediate memory visibility) | **CUDA SIMT / `cp.async` / `mbarrier` / `tcgen05` + Ascend DaVinci 7-pipe queues, capacity-bounded semaphores, reserved `SyncAll` flags, and non-coherent `PIPE_S` ↔ DMA `dcci` flushes** |
| **Numerical & Integer Semantics** | Real arithmetic extended via inductive floating-point round-off bounds | Real-arithmetic equivalence against PyTorch reference | **Fixed-width integer overflow (`QF_BV`, e.g., `>4 GiB` `int32` stride wraparound) + IEEE-754 interval / `QF_FP` (`NaN`, `±Inf`, division by zero)** |
| **Primary Verification Goal** | Full functional correctness against tensor spec + exported Lean 4 proof certificates | Schedule-universal synchronization/race freedom + fixed-shape PyTorch equivalence | **Pre-device physical memory, multi-engine sync/coherence, and numerical hazard verification + IR-to-IR equivalence (`verify-equiv`)** |
| **Per-Kernel Verification Time (CPU)** | Median `40 s`, mean `~19 min` (up to `78 min` per instance) | Median `10.3 s` (`600 s` default timeout budget) | **Median `233 ms` (`~46 ms` average throughput across 6 CPU workers)** |

### Production Evaluation Summary

- **Large-Scale Huawei Ascend 910B3 Audit (`463` compiled HIVM MLIR kernels / `926` contract-interval tasks)**: Across [`vllm-ascend`](https://github.com/vllm-project/vllm-ascend), [`sgl-kernel-npu`](https://github.com/sgl-project/sgl-kernel-npu), and [`Liger-Kernel`](https://github.com/linkedin/Liger-Kernel), `kverify` completed all `926` verification tasks (`Sub2G` and `Full64G` domains) in **`42.87 s`** on 6 CPU workers, achieving a **`920 / 926 = 99.35%`** deterministic decidability rate (fraction of tasks terminating in `PROVED` or `REFUTED` rather than `UNKNOWN`, with a median latency of **`237 ms`** per task).
- **Production Operator & Compiler Defects Found**: Surfaced previously unreported defects across production Ascend inference kernels and the Huawei `triton-ascend` / `bishengir-compile` compiler backend, including varlen cross-request state corruption and recurrence resets ([`sgl-kernel-npu#1375`](https://github.com/sgl-project/sgl-kernel-npu/pull/1375)), missing `DataCacheCleanAndInvalid` (`dcci`) scalar D-Cache flushes before cross-core barriers and DMA reads ([`sgl-kernel-npu#1376`](https://github.com/sgl-project/sgl-kernel-npu/pull/1376)), unmasked speculative-decoding out-of-bounds reads ([`vllm-ascend#29164`](https://github.com/vllm-project/vllm-ascend/pull/29164)), zero-batch LoRA host division-by-zero crashes ([`vllm-ascend#29163`](https://github.com/vllm-project/vllm-ascend/pull/29163)), `>4 GiB` paged KV-cache `int32` index overflows, and compiler backend miscompilations (`SyncAll` reserved-flag `[11, 13]` collisions, missing compiler-inserted `dcci`, static UB allocation into system-reserved SRAM, and 9 compiler assertion crashes; [`triton-ascend#4132`](https://github.com/triton-lang/triton-ascend/issues/4132)).

## Installation

### From PyPI (Prebuilt Wheels)

Prebuilt wheels bundle the `kverify` binary, Z3 solver, and declarative architecture specifications for Linux (`x86_64`, `aarch64`) and macOS (`arm64`):

```bash
pip install kverify
# Or run without installing via uv:
uvx kverify --version
```

### From Source

Requires Rust `1.80+` and Z3 development libraries:

```bash
# Ubuntu / Debian
sudo apt-get install libz3-dev z3 libclang-dev pkg-config

# macOS (Homebrew)
brew install z3
export Z3_SYS_Z3_HEADER="$(brew --prefix z3)/include/z3.h"
export LIBRARY_PATH="$(brew --prefix z3)/lib"
export DYLD_LIBRARY_PATH="$(brew --prefix z3)/lib"

cargo build --release -p kverify-cli
cargo test --workspace
```

## Quickstart

### 1. Check a Compiled Kernel IR

```bash
kverify check \
  corpus/cann91_bishengir/vadd_hivm_sync_after.mlir \
  --contract corpus/cann91_bishengir/vadd_hivm.contract.json \
  --arch ascend_dav_c220 \
  --out-report report.json \
  --dump-smt2 obligations.smt2
```

Replay the exported SMT-LIB2 obligation transcript independently with an external `z3` binary:

```bash
z3 obligations.smt2
```

### 2. Agent Generation-Verification Loop (Python)

Coding agents or orchestration scripts can invoke `kverify` via subprocess in any CPU environment and feed structured counterexamples back into the revision prompt:

```python
import json
import subprocess

proc = subprocess.run(
    [
        "kverify",
        "check",
        "candidate.ptx",
        "--contract",
        "kernel.contract.json",
        "--arch",
        "cuda_sm90a",
        "--out-report",
        "report.json",
    ],
    capture_output=True,
    text=True,
)

with open("report.json", encoding="utf-8") as f:
    report = json.load(f)
if report["verdict"] == "PROVED":
    print("Static verification passed; ready for GPU benchmarking.")
elif report["verdict"] == "REFUTED":
    for finding in report["findings"]:
        print(finding["rule_id"], finding["message"], finding["witness"])
else:
    print("Verification inconclusive:", report["findings"])
```

### 3. Check Equivalence Between Baseline and Optimized IRs

```bash
kverify verify-equiv \
  baseline.ptx candidate.ptx \
  --contract kernel.contract.json \
  --arch cuda_sm90a \
  --out-report equiv_report.json \
  --dump-smt2 equiv_obligations.smt2
```

### 4. Synthesize Boundary Test Shapes

```bash
kverify synthesize-shapes \
  corpus/cann91_bishengir/matmul_hivm_sync_after.mlir \
  --contract corpus/cann91_bishengir/matmul_hivm.contract.json \
  --arch ascend_dav_c220 \
  --out-shapes shapes.json
```

## Supported Targets

Hardware parameters are defined declaratively in [`archs/`](archs/) without vendor-specific branching in the IR, middle-end, or prover crates:

| Target ID | Architecture | Supported Frontends | Verified Hardware Constraints |
| :--- | :--- | :--- | :--- |
| `cuda_sm80` | NVIDIA Ampere (`SM80`) | CUDA PTX | Global/Shared memory bounds, cross-CTA write races, `cp.async` group ordering, warp masks, 32-bit index overflow |
| `cuda_sm90a` | NVIDIA Hopper (`SM90a`) | CUDA PTX | `mbarrier` phase/byte accounting, TMA asynchronous copies, `wgmma` group waits, `fence.proxy.async` ordering |
| `cuda_sm100a` | NVIDIA Blackwell (`SM100a`) | CUDA PTX | Tensor Memory (`tcgen05.alloc` / `dealloc` / `wait`) lifetimes, cluster barriers, asynchronous pipelines |
| `cuda_sm120` | NVIDIA Blackwell (`SM120`) | CUDA PTX | Shared SRAM pools, narrow-float conversions, asynchronous copy ordering |
| `ascend_dav_c220` | Huawei Ascend 910B (`TPipe`) | CANN HIVM MLIR, BiSheng LLVM IR | 7-pipe `set_flag`/`wait_flag` conservation & capacity, `TPipe`-reserved UB ceiling, 32B DMA alignment, `dcci` coherence, `u16` launch grid |
| `ascend_dav_c220_hivm` | Huawei Ascend 910B (HIVM / Triton-Ascend) | CANN HIVM MLIR | Full `192 KiB` UB capacity, 7-pipe event counters, reserved `SyncAll` cross-core flags `[11, 13]`, `PIPE_S` / `PIPE_MTE2/3` `dcci` coherence |
| `ascend_dav_c310` | Huawei Ascend 910C | CANN HIVM MLIR, BiSheng LLVM IR | DaVinci C310 SRAM limits, multi-pipe event capacity, cross-core synchronization, `dcci` coherence |
| `ascend_dav_m200` | Huawei Ascend 310P | CANN HIVM MLIR, BiSheng LLVM IR | DaVinci M200 SRAM limits, DMA alignment, multi-pipe event synchronization |

## Scope and Limitations

- **Contract Dependence**: All `PROVED` results hold relative to the dimension ranges, scalar bindings, tensor sizes, and access roles specified in `contract.json`, and to the hardware model declared in `archs/*.toml`.
- **Single-File Split Kernels**: On Ascend `MIX` operators where AIC (Cube) and AIV (Vector) pipelines are compiled into separate IR files, single-file analysis checks local pre-wait safety and reports `UNKNOWN` for unresolved cross-core peer signals unless a local prefix violation already refutes the kernel.
- **Data-Dependent Control Flow and Reduction Order**: Loops with data-dependent bounds, unbound indirect index arrays without declared `index_domain` bounds, and floating-point reductions whose overflow behavior depends on an unspecified hardware reduction tree order return `UNKNOWN`.

## Roadmap

- **v0.1.2 (In Progress)**
  - Complete SMT-LIB2 obligation manifests and standalone certificate replay compatibility across Z3 4.13 and Z3 5.4.
  - Require concrete, realizable input witnesses (including 32-bit IEEE-754 bit patterns) for all numerical and division-by-zero refutations; route unconfirmed abstract hazards to `UNKNOWN`.
  - Strict fixed-width integer/float type isolation in equivalence checking, unified pre-test loop exit induction variables, conservative `fp16`/`bf16` subnormal underflow intervals, and deterministic Z3 `rlimit` budgets.
- **v0.1.3**
  - Expand decidable coverage for currently `UNKNOWN` patterns: integer-to-float vector casts (`hivm.hir.vcast`), float-to-integer index loads (`arith.fptosi` + reverse IEEE-754 witness construction), non-deterministic boolean guard abstraction for self-balanced conditional sync blocks, closed-form synchronization occurrence counting for nested loops, and semiring recurrence invariants for online softmax/normalization denominators.
- **v0.1.4**
  - Paired multi-module verification (`--peer-module`) for split AIC/AIV `MIX` kernels on Ascend NPUs.
  - Python contract-tracing utility to automatically generate `contract.json` from PyTorch and Triton test executions.
- **v0.2.0**
  - Formalize target PTX and DaVinci operational semantics, pipeline cutoff induction theorems, and IEEE-754 interval soundness theorems in Lean 4.
  - Add per-kernel proof certificate export (`--dump-lean`) checked independently by Lean 4 outside the Rust codebase, backed by minimal hardware validation tests on CUDA GPUs and Ascend NPUs.

## Repository Structure

- `archs/`: Declarative TOML hardware specifications for CUDA and Ascend targets.
- `crates/kverify-core`: Hardware specification loader, host-device contract parser, and JSON report types.
- `crates/kverify-ir`: SSA control-flow graph, dominator trees, typed symbolic expressions, and memory/synchronization operations.
- `crates/kverify-frontends`: IR parsers and lifters for NVIDIA PTX, CANN HIVM MLIR, and BiSheng CCE LLVM IR.
- `crates/kverify-middle`: Backward cone-of-influence slicer, loop-nest analyzer, `egg` e-graph rewriter, magic-multiplier Euclidean division reconstructor, and scalar evolution (`scev`) engine.
- `crates/kverify-prover`: Z3 discharge engine (`QF_BV`, `QF_LIA`/`QF_NIA`, `QF_FP`), pipeline cutoff synchronization prover, IEEE-754 interval interpreter, equivalence checker, and boundary shape synthesizer.
- `crates/kverify-cli`: CLI binary, end-to-end real-corpus regression tests, and mechanical governance checks.
- `docs/`: Formal architecture, operational semantics, and pipeline cutoff specifications.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT License](LICENSE-MIT) at your option.
