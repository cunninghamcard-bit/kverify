# Repository Governance and Century-Scale Maintenance Charter

## Foundational Mandate

This repository implements an offline-verifiable, zero-annotation symbolic safety prover and critical-shape synthesizer for heterogeneous GPU and NPU accelerator kernels. Every architectural boundary is engineered for century-scale longevity, zero external C++ shared-library lock-in, and fail-closed soundness.

## Core Engineering Laws

1. **Disjoint Documentation and Implementation**: Documentation defines mathematical invariants, decidability boundaries, system contracts, and governance laws exclusively. Source code and executable tests carry all concrete syntax, identifiers, data layouts, and implementation details. Code blocks and concrete source-file extensions are strictly forbidden inside documentation.
2. **Zero Comments and Zero Docstrings in Source**: Every source file and test suite must contain zero inline comments, zero block comments, and zero docstrings. Type signatures, algebraic enums, and executable assertions must express intent unambiguously.
3. **Zero Silent Fallbacks**: Defensive default-value fallbacks on external schemas, silent error swallowing, and implicit coercion of unrecognized constructs into safe verdicts are strictly prohibited. Missing required fields must abort parsing immediately.
4. **Fail-Closed Tri-State Verdict Discipline**: Every verification query terminates in one of three mutually exclusive outcomes: mathematically proved safe across all admissible symbolic shapes (exit zero), refuted with a concrete counterexample assignment (exit one), or inconclusive due to constructs outside the decidable fragment or solver timeout (exit two). Inconclusive outcomes must never exit zero.
5. **Single Source of Truth for Silicon Constants**: All vendor-specific execution pipelines, memory capacities, reserved system regions, bus transaction granularities, semaphore counter limits, and cache-coherence rules reside exclusively in declarative architecture specifications. Core compiler passes and solver engines contain zero hardcoded silicon parameters.
6. **Mechanical Gate Supremacy**: Every governance rule above is enforced automatically by the workspace test suite on every build.
