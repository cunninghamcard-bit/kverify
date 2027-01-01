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
| `REFUTED` | `1` | At least one obligation is violated on a valid contract input (`findings[].status == "violated"`). | Inspect `findings[].rule_id`, `locations` (IR line/col + source/inline stack), `contract_fields`, `witness`, and `storage_inputs` to repair the kernel. |
| `UNKNOWN` | `2` | No violation was confirmed, and at least one obligation remained unresolved (`findings[].status == "inconclusive"`). | Inspect `findings[].locations` and `contract_fields` to tighten the contract or fall back to targeted runtime testing. |

## Features

- **Memory Safety and Launch ABI Verification**: Checks global memory and on-chip SRAM bounds (including hardware DMA alignment granularities and system-reserved SRAM ranges), cross-block physical write races, output write coverage, and host launch-grid integer bit-width limits.
- **Multi-Engine, Paired Cross-Core, and Asynchronous Synchronization Verification**: Models CUDA SIMT barriers, `cp.async` commit/wait groups, Hopper/Blackwell TMA `tma_descriptor` layouts and non-unit-stride transaction-byte accounting, dynamic multi-stage `mbarrier` phase-parity flips, separated `fence.proxy.async` vs. `fence.proxy.tensormap` visibility, `wgmma`, Tensor Memory (`tcgen05`) lifecycles, and cluster barriers, as well as Ascend DaVinci 7-pipe (`PIPE_S`, `PIPE_V`, `PIPE_M`, `PIPE_MTE1/2/3`, `PIPE_FIX`) event conservation, hardware semaphore capacities, reserved `SyncAll` flags, scalar-DMA cache coherence, and paired `AIC + AIV` multi-module verification (`check --peer-ir`).
- **Fixed-Width Integer and IEEE-754 Floating-Point Reasoning**: Checks fixed-width integer overflow and division by zero using `QF_BV` and linear/nonlinear integer arithmetic; combines an outward-rounded IEEE-754 interval domain with bit-exact `QF_FP` / `QF_FPBV` solving (including `fptosi`/`fptoui` and `cmpf` preimage refinement over stored `bf16`/`fp16`/`f32` tensor inputs) to check `NaN`, `±Inf`, zero division, and narrowing conversions.
- **Structured Source-Mapped Diagnostics and Artifact Provenance**: Emits SHA-256 artifact digests (`artifacts`, including `baseline_ir_sha256` and `peer_ir_sha256`), per-finding `status` (`"violated"` vs. `"inconclusive"`), 1-based IR line/column coordinates with source-file and multi-frame inline stacks (`locations`), implicated contract paths (`contract_fields`), and stored raw bit/byte input witnesses (`storage_inputs`).
- **Launch Trace Recording, Point Binding, and Evidence-Gated Contract Synthesis (`bind-launch`, `synthesize-contract`, & `kverify.recorder`)**: Records PyTorch and Triton kernel launches (`LaunchTraceRecorder`) with compiler `provenance` and `observed_launches`, binding a single launch to a point contract (`bind-launch`) or synthesizing an evidence-backed symbolic candidate contract across multiple recorded launches (`synthesize-contract` / `synthesize_candidate_contract`) while enforcing `build_id` consistency, rejecting writable storage alias collisions, and requiring explicit `generalization_evidence` for symbolic bounds.
- **Bilateral Equivalence Checking (`verify-equiv`)**: Compares a baseline kernel IR against an optimized candidate IR under the same contract—exact IEEE-754 comparison by default, or optional per-output `output_tolerances` (`atol`, `rtol`, `symmetric`) with final-write coordinate matching, shared-memory dependency resolution, and separate error-budget accounting for hardware approximate instructions and parallel reduction-tree reorderings—reporting observational equivalence (`PROVED`), concrete separation (`REFUTED`), or fail-closed inconclusive status (`UNKNOWN`).
- **Boundary Shape Synthesis (`synthesize-shapes`)**: Extracts boundary dimension tuples (tail-block remainders, loop trip thresholds, alignment boundaries) from kernel control flow and memory expressions to augment hardware test suites.
- **Standalone SMT-LIB2 Proof Certificates (`--dump-smt2`)**: Exports self-contained SMT-LIB2 query scripts and a numbered obligation manifest where every recorded proof obligation corresponds to an executable `(check-sat)` query (`unsat` for discharged safety, inductive-invariant, numerical, and equivalence obligations; pinned `sat` models for refutations) independently verifiable by external SMT solvers such as `z3`; frontend IR lifting and declarative hardware-intrinsic range specifications define the modeling boundary.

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

- **Fixed-Corpus Reproducibility and `v0.1.2 → v0.1.4` Transition Audit (`1,047` verification tasks / `973` distinct input tuples across CUDA PTX, CANN HIVM MLIR, and BiSheng LLVM IR)**: `kverify v0.1.4` achieves `104 PROVED` (`101` distinct), `810 REFUTED` (`745` distinct), `130 UNKNOWN` (`124` distinct), and `3 INPUT_ERROR` on intentionally malformed inputs, with **`0` regressions** from `v0.1.2` and `v0.1.3` (`96 / 96 PROVED → PROVED`, `773 / 773 REFUTED → REFUTED`, `8 UNKNOWN → PROVED`, `37 UNKNOWN → REFUTED`). Plain and `--dump-smt2` runs agree identically across all `1,047` tasks (`2,094` CLI invocations), and all `1,044` exported SMT-LIB2 transcripts (`223,983` `(check-sat)` queries per solver; `447,966` total queries) replay with zero discrepancies across both Z3 `4.13.3` and Z3 `5.4.1`.
- **Large-Scale Huawei Ascend 910B3 Audit (`463` compiled HIVM MLIR kernels / `926` contract-interval tasks)**: Across [`vllm-ascend`](https://github.com/vllm-project/vllm-ascend), [`sgl-kernel-npu`](https://github.com/sgl-project/sgl-kernel-npu), and [`Liger-Kernel`](https://github.com/linkedin/Liger-Kernel), `kverify` audited `917` compiled kernel-contract tasks (`Sub2G` and `Full64G` domains, plus `9` upstream `bishengir-compile` compiler-crash tasks), resolving **`810 / 917 = 88.33%`** of compiled tasks to sound `PROVED` (`58`) or bit-exact `REFUTED` (`752`) verdicts under deterministic solver resource-step budgets while isolating `107` fail-closed `UNKNOWN` tasks (split-file cross-core peer signals, data-dependent reduction orders, and transcendental index preimages).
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

### 5. Record Runtime Launches, Bind a Point Contract, or Synthesize a Candidate Contract

```python
from pathlib import Path
from kverify import (
    LaunchTraceRecorder,
    bind_launch_trace_to_point_contract,
    synthesize_candidate_contract,
)

recorder = LaunchTraceRecorder(
    "vec_scale_kernel",
    compiler="triton-3.2.0",
    signature=("x_ptr", "out_ptr", "n_elements"),
    specialization_constants={"BLOCK_SIZE": 128},
)
recorder.record_call(
    grid=(16, 1, 1),
    block=(128, 1, 1),
    args={"x_ptr": tensor_x_2k, "out_ptr": tensor_out_2k, "n_elements": 2048},
    tensor_access={"x_ptr": "read_only", "out_ptr": "write_only"},
)
recorder.record_call(
    grid=(32, 1, 1),
    block=(128, 1, 1),
    args={"x_ptr": tensor_x_4k, "out_ptr": tensor_out_4k, "n_elements": 4096},
    tensor_access={"x_ptr": "read_only", "out_ptr": "write_only"},
)
Path("launch_trace.json").write_text(recorder.to_trace_json() + "\n", encoding="utf-8")
point_contract = bind_launch_trace_to_point_contract(recorder.to_trace_dict(), launch_index=0)
candidate_contract = synthesize_candidate_contract(recorder.to_trace_dict())
```

```bash
kverify bind-launch launch_trace.json --out-contract point.contract.json
kverify synthesize-contract launch_trace.json --out-contract candidate.contract.json
```

### 6. Check Paired Ascend MIX (`AIC + AIV`) Modules

```bash
kverify check \
  kernel_mix_aic.mlir \
  --peer-ir kernel_mix_aiv.mlir \
  --contract kernel_mix.contract.json \
  --arch ascend_dav_c220_hivm \
  --out-report mix_report.json \
  --dump-smt2 mix_obligations.smt2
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
- **Single-File vs. Paired Split Kernels**: On Ascend `MIX` operators where AIC (Cube) and AIV (Vector) pipelines are compiled into separate IR files, pass `--peer-ir` to bind both modules and verify cross-core event matching, acyclic progress, semaphore capacities, and per-block workspace bounds; single-file analysis without `--peer-ir` checks local pre-wait safety and reports `UNKNOWN` for unresolved cross-core peer signals unless a local prefix violation already refutes the kernel.
- **Data-Dependent Control Flow and Reduction Order**: Loops with data-dependent bounds, unbound indirect index arrays without declared `index_domain` bounds, and floating-point reductions whose overflow behavior depends on an unspecified hardware reduction tree order return `UNKNOWN`.

## Roadmap

- **v0.1.2 — Reproducible verdicts**
  - Check fixed-width types, loop exit values, subnormal rounding, and memory versions. Require an executable path and a valid launch for device violations. Preserve the stored input format, bit pattern, and byte offset for numerical witnesses.
  - Bound per-query solver work by deterministic resource-step budgets rather than wall-clock timeouts, requiring identical verdicts, rule IDs, exit codes, and concrete witnesses with and without SMT-LIB export on the same build while replaying exported ordered queries across Z3 4.13.3 and 5.4.1. Report structural deductions and input errors separately. Resolve discrepancies and complete independent review before release.

- **v0.1.3 — Diagnostics, launch contracts, and single-module coverage**
  - Identify each confirmed violation and unresolved obligation separately. Report original IR locations, related operations, relevant contract fields, and source and inline locations when available.
  - Record compiler inputs, specialization constants, launch dimensions, tensor layouts, and observed scalar values from real PyTorch and Triton calls. Distinguish observed values from verified constraints on the full input domain.
  - Track typed values through memory, casts, selects, and loop results. Check indirect-index witnesses against the original data. Measure support for conditional synchronization, repeated event schedules, vector operations, and nonempty masked reductions separately.
  - Publish verdict transitions and unresolved obligations on a fixed corpus, including distinct inputs and regressions. Define an optional per-output tolerance criterion and collect compiled pairs with different reduction orders.

- **v0.1.4 — Bounded numerical comparison and multi-module verification**
  - Keep exact comparison as the default. Match final writes by output coordinate and resolve shared-memory dependencies. For supported finite outputs, prove `|candidate − reference| ≤ atol + rtol × |reference|` per element. Account for approximate instructions and reduction order separately.
  - Check tensor-map descriptors, transaction sizes, barrier phases, and visibility on supported transfers. Bind paired AIC and AIV modules to one build and verify their matching events, progress, capacity, and workspace accesses.
  - Generate candidate contracts from recorded launches. Require evidence for generalized bounds and preserve the original benchmark inputs.

- **v0.2.0 — Independent certificates for a defined instruction subset**
  - Start with fixed-width addresses, bounds, and write disjointness. Bind each Lean 4 proof to its original program, contract, semantics, and complete set of claimed obligations. Publish assumptions and trusted dependencies.
  - Extend checked semantics to PTX and DaVinci synchronization and floating-point bounds rule by rule. Validate disputed ordering, capacity, and rounding assumptions against recorded CUDA and Ascend executions.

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
