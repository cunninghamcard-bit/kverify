# Declarative Silicon Semantics

## Heterogeneous Asynchronous Execution Model

Both modern GPUs and decoupled NPUs execute instructions across concurrent asynchronous engines sharing partitioned on-chip SRAM arenas and global memory:

- NVIDIA Ampere, Hopper, datacenter Blackwell, and workstation Blackwell architectures couple thread-parallel warp groups with asynchronous copy engines—and, on datacenter Blackwell exclusively, dynamic tensor-memory accumulator arenas—coordinated through shared-memory transaction barriers, group wait primitives, named barriers, and asynchronous proxy fences.
- Huawei Ascend DaVinci architectures decouple scalar, vector, cube matrix, DMA load, DMA store, L1-to-L0 transfer, and accumulator fixpipe queues under explicit core-ratio execution models coordinated through bounded-capacity hardware event flags, cross-core flags, and cache-line-granular scalar data-cache clean-and-invalidate instructions.

## Physical Footprint versus Logical View

Verification obligations distinguish logical tensor views from physical hardware footprints:

- Coarse-granularity DMA engines without hardware padding round physical transfer spans up to the minimum bus granularity, exposing tail out-of-bounds accesses and inter-block physical write races that logical element bounds obscure.
- Narrow 32-bit signed and unsigned index arithmetic emits explicit range obligations before widening into 64-bit byte offsets, catching silent two-gigabyte wrap-around defects.
- On-chip SRAM allocations and physical pointer casts map onto unified per-space byte arenas bounded by user-allocatable capacity rather than raw physical capacity, catching intrusions into system-reserved SRAM regions as well as unaligned accesses.


## Dynamic On-Chip Pool Lifecycles and Multi-Block Cluster Protocols

Next-generation tensor-accumulator SRAM pools require explicit runtime allocation and deallocation within the cooperative thread-group lifetime rather than static kernel-launch residency. Declarative silicon specifications distinguish static pools from dynamic-lifecycle pools and bound the maximum cooperative cluster cardinality.

1. **Dynamic Pool Allocation and Completion Discipline**: Every asynchronous read, store, or matrix-engine accumulation targeting a dynamic-lifecycle pool must be dominated by an active allocation, must satisfy its corresponding asynchronous completion wait or barrier commit along every reachable control path, including zero-trip inner reduction loops, and must be followed by exactly one matching deallocation prior to thread-group exit.
2. **Single-Lane Barrier Initialization, Phase-Parity Monotonicity, and Tensor-Map Visibility**: Hardware arrival-count barrier initialization in shared memory must execute on at most one lane per barrier slot; no asynchronous arrival may target an invalidated barrier slot without an intervening re-initialization. Multi-stage asynchronous tensor-map transfers validate descriptor rank, box dimensions, element strides, and alignment against declarative hardware limits, account for non-unit-stride transaction byte volumes across alternating barrier phase parities, and separate shared-memory asynchronous proxy fences from device tensor-map modification proxy fences.
3. **Cooperative Cluster Barrier Balance and Paired Cross-Core Verification**: Across multi-block clusters, cluster arrival and cluster wait operations must balance without intra-block double-arrival misnesting, and distributed cross-block shared-memory accesses require cluster-wide synchronization before owner exit. On decoupled cube-and-vector architectures compiled into separate per-core modules, paired multi-module verification binds complementary core roles and entry parameter signatures to one contract, verifying cross-core flag matching, joint happens-before acyclicity, bounded flag capacities, and per-block global workspace bounds and race freedom.
