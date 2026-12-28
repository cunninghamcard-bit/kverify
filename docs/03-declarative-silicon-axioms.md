# Declarative Silicon Semantics

## Heterogeneous Asynchronous Execution Model

Both modern GPUs and decoupled NPUs execute instructions across concurrent asynchronous engines sharing partitioned on-chip SRAM arenas and global memory:

- NVIDIA Ampere, Hopper, and Blackwell architectures couple warp groups with asynchronous copy and tensor-memory engines coordinated through shared-memory transaction barriers, group wait primitives, named barriers, and asynchronous proxy fences.
- Huawei Ascend DaVinci architectures decouple scalar, vector, cube matrix, DMA load, DMA store, L1-to-L0 transfer, and accumulator fixpipe queues coordinated through bounded-capacity hardware event flags, cross-core flags, and explicit data-cache clean-and-invalidate instructions.

## Physical Footprint versus Logical View

Verification obligations distinguish logical tensor views from physical hardware footprints:

- Coarse-granularity DMA engines without hardware padding round physical transfer spans up to the minimum bus granularity, exposing tail out-of-bounds accesses and inter-block physical write races that logical element bounds obscure.
- Narrow 32-bit signed and unsigned index arithmetic emits explicit range obligations before widening into 64-bit byte offsets, catching silent two-gigabyte wrap-around defects.
- On-chip SRAM allocations and physical pointer casts map onto unified per-space byte arenas bounded by user-allocatable capacity rather than raw physical capacity, catching intrusions into system-reserved SRAM regions as well as unaligned accesses.
