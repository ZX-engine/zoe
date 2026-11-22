# ADR-0003: Architecture-Aware Streaming Execution Map Model

## Status
Accepted

## Context
Standard LLM runtimes assume that all model weights reside simultaneously in physical RAM or VRAM. On memory-constrained devices (e.g. 6GB host RAM), dense models exceeding 4GB cannot be loaded as a single monolithic block.

Arbitrary byte-range slicing or uniform parameter partitioning breaks the mathematical invariants of transformer models:
1. Every generated token must traverse all layers sequentially (embeddings -> layer 0 -> layer 1 -> ... -> final norm -> lm_head).
2. Tensors within a layer (e.g. self-attention Q, K, V projections and MLP feed-forward matrices) have strict computational dependencies.
3. Slicing a single tensor across memory chunks requires explicit tiled matrix multiplication support in the compute kernel; naive splitting produces mathematical garbage.
4. Tied weights (e.g. embedding and lm_head sharing identical tensor storage) must not be duplicated.

## Decision
ZOE introduces the **Architecture-Aware Execution Map** schema:
- **Storage Shards**: Physical file boundaries and byte ranges on disk.
- **Tensor Boundaries**: Discrete named tensors with dimensions, strides, data types, and byte offsets.
- **Logical Execution Groups**: Ordered stages representing mathematically complete transformer units (TokenEmbedding, Layer(i), FinalNormAndHead).
- **Memory Residency Groups**: Sets of execution groups that reside in memory together under the bounded working set budget.
- **Backend Compute Tiles**: Sub-tensor partitions defined only if and when an execution kernel explicitly supports tiled accumulation.

Compilation Rules:
- The execution map compiler analyzes the model architecture using adapter plugins (`qwen2`, `llama`, etc.).
- Execution groups maintain strict topological ordering.
- Peak residency of any execution group must not exceed `weight_streaming_budget_bytes`. If a single non-tileable tensor exceeds the budget, compilation fails with an explicit error rather than pretending it can be split.
- The map is pre-compiled and persisted as `<model>.map.json` for validation and instant runtime scheduling.

## Consequences
- Guaranteed preservation of transformer mathematical correctness.
- Memory usage is strictly bounded to the configured working set.
- Clear separation between storage layout, execution sequence, and compute kernels.
