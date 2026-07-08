# ArchGLML_X2.md

> [!WARNING]
> ## Experimental Architecture
>
> This document describes an **experimental architecture proposal** for the GwenLand AI GPU execution engine.
>
> The ideas presented here are original concepts developed by the author and are currently under research and validation.
>
> This document **is not intended to represent a production-ready architecture**, nor is it intended for commercial use.
>
> Every design decision may change as new benchmarks, experiments, and implementation results become available.

---

# ArchGLML X2
## GPU Architecture Proposal (M2)

> Version: Experimental
> Status: Draft
> Scope: CUDA Backend (SIMT-first)

---

# Philosophy

The goal of ArchGLML X2 is **not** to build the fastest inference engine immediately.

Instead, the goal is to build an architecture that remains understandable, reproducible, and maintainable while still achieving competitive throughput.

Performance without maintainability eventually becomes technical debt.

Maintainability without performance becomes impractical.

ArchGLML attempts to balance both.

---

# Design Principles

- Pure Rust
- Local-first
- Single GPU
- Backend Isolation
- Hardware-aware
- Reproducible Outputs
- Predictable Memory Usage

---

# Why Single GPU?

Single GPU dramatically reduces architectural complexity.

Instead of solving distributed scheduling problems, the engine can dedicate all engineering effort toward maximizing throughput on a single device.

This aligns with GwenLand AI's primary objective:

> Deliver the best possible local inference experience.

Distributed execution belongs to another problem domain.

---

```mermaid
flowchart LR

User --> Runtime

Runtime --> glcuda
Runtime --> glvulkan
Runtime --> glmetal
Runtime --> glproc

glcuda --> GPU
glvulkan --> GPU
glmetal --> AppleGPU
glproc --> CPU
```

The runtime orchestrates.

The engine computes.

---

# Why Backend Isolation?

Each backend targets a fundamentally different execution model.

CUDA uses warps.

Metal uses threadgroups.

Vulkan uses subgroups.

Trying to unify every optimization usually results in the lowest common denominator.

Instead, every backend should own its optimization strategy.

```mermaid
graph TD

glcore

glcore --> glproc
glcore --> glcuda
glcore --> glvulkan
glcore --> glmetal
```

Only the Engine Contract is shared.

Everything else remains independent.

---

# Optimization Priorities

Instead of optimizing everything simultaneously,
ArchGLML prioritizes the components that affect every generated token.

```mermaid
graph LR

Scheduler --> Buffer --> mmap --> Kernel
```

---

## 1. Graph Scheduler

### Why?

GPU kernels are only fast if they receive work efficiently.

Poor scheduling causes:

- unnecessary synchronization
- idle GPU time
- excessive memory transfers

A lightweight scheduler often improves throughput more than micro-optimizing kernels.

---

## 2. Backend Buffer

### Why?

Memory allocation is expensive.

Repeated allocations introduce latency spikes.

Instead:

- allocate once
- reuse frequently

```mermaid
graph LR

Allocate --> Reuse --> Reuse --> Reuse
```

Stable memory usage also improves reproducibility.

---

## 3. mmap

### Why?

Large language models are mostly static weights.

Copying every tensor into RAM before execution wastes startup time.

Memory mapping allows the operating system to load pages only when necessary.

Benefits:

- faster startup
- lower RAM usage
- simpler loading pipeline

---

## 4. CUDA SIMT

### Why?

SIMT exists on every CUDA-capable NVIDIA GPU.

Tensor Cores do not.

Building a correct SIMT implementation first guarantees that every supported CUDA device can execute GwenLand AI.

Tensor Core optimization becomes an enhancement—not a dependency.

---

# Milestones

## M2

Focus:

- CUDA Backend
- SIMT Kernels
- Backend Buffer
- mmap
- Graph Scheduler
- Numerical Parity

Goal:

A correct and maintainable CUDA backend.

---

## M2.1

Focus:

- Tensor Core Detection
- WMMA/MMA
- Tensor Core GEMM
- Automatic Fallback
- Performance Benchmark

Goal:

Improve throughput without changing numerical behavior.

---

# Out of Scope

The following topics are intentionally excluded.

---

## Multi GPU

### Why?

Multi GPU introduces:

- synchronization
- memory partitioning
- scheduling
- heterogeneous hardware support
- significantly larger testing surface

These problems belong to distributed computing rather than local inference.

---

## Cloud Inference

### Why?

Cloud orchestration is fundamentally different from engine design.

Keeping the engine local-first preserves simplicity.

---

## JIT Compiler

### Why?

JIT introduces:

- compiler infrastructure
- IR
- code generation
- kernel cache

The engineering cost is disproportionate for the M2 milestone.

---

## Graph Fusion

### Why?

Fusion is valuable only after correctness has been established.

Optimizing an unstable execution pipeline increases debugging complexity.

Correctness comes first.

Optimization comes second.

---

## Dynamic Graph Rewrite

### Why?

Transformer inference graphs are already highly predictable.

Static execution is sufficient for the M2 objectives.

---

# Definition of Done

M2 is considered complete when:

- CUDA backend executes successfully.
- Output matches glproc within acceptable numerical tolerance.
- Backend buffer reuse is implemented.
- mmap loading is functional.
- Benchmarks are reproducible.
- Memory leaks are eliminated.
- Architecture remains understandable.

---

# Design Rationale

## Engine Ecosystem vs Single Runtime

Most inference engines — including llama.cpp — follow a **single runtime model**:

> One runtime. Many backends. Shared abstraction layer.

llama.cpp achieves this through `ggml_backend_t`: a unified interface that every backend implements. The runtime schedules operations, backends execute them, and the abstraction allows mixing backends within a single forward pass — for example, some layers on CPU, some on GPU via `--n-gpu-layers`.

GwenLand AI follows a fundamentally different model:

> Many engines. One contract. Independent execution.

Each engine — `glproc`, `glcuda`, `glvulkan`, `glmetal` — is a complete, self-contained implementation. The runtime does not participate in computation. It selects an engine and hands off entirely.

```mermaid
flowchart LR
    subgraph llama.cpp
        R[Runtime] --> A[ggml abstraction]
        A --> B1[CUDA backend]
        A --> B2[Metal backend]
        A --> B3[Vulkan backend]
        A --> B4[CPU backend]
    end

    subgraph GwenLand
        O[Orchestrator] --> E1[glcuda]
        O --> E2[glvulkan]
        O --> E3[glmetal]
        O --> E4[glproc]
    end
```

This is a deliberate trade-off.

**What GwenLand sacrifices:**

- Cannot mix backends in a single forward pass.
- No layer-level offload (e.g., 20 layers GPU, 12 layers CPU).
- Some logic is duplicated across engines (tokenizer, sampler, KV cache shape).

**What GwenLand gains:**

- Each engine can be optimized without constraints imposed by a shared abstraction.
- No lowest-common-denominator kernel design.
- Backend boundaries are honest — not hidden behind a leaky abstraction.
- Engine correctness is independently verifiable against `glproc`.

---

## glproc as Ground Truth

In llama.cpp, the CPU backend is the baseline — but correctness is approximate.

Numerical differences between backends are accepted as long as outputs are "close enough." This is a pragmatic decision for a project supporting dozens of hardware targets across thousands of contributors. The tolerance is implicit, emergent from practice rather than from an explicit architectural contract.

GwenLand takes a different position.

`glproc` is not just a fallback. It is the **semantic reference** for every other engine.

This does not mean GPU engines blindly replicate CPU code. It means every GPU engine must produce output that matches `glproc` within an **explicitly defined numerical tolerance** — not an assumed one.

The consequence: numerical parity is a **first-class architectural concern**, not a post-hoc validation step.

```mermaid
flowchart TD
    glproc[glproc — Ground Truth]
    glcuda -->|must match ± ε| glproc
    glvulkan -->|must match ± ε| glproc
    glmetal -->|must match ± ε| glproc
```

Where **ε is defined**, not assumed.

Practically, this means:

- Floating point operation order must be understood per engine.
- Accumulation strategies (warp reduction, subgroup reduction) must be chosen with numerical stability in mind.
- Any significant deviation from `glproc` output is a bug — not a known limitation.

### Why This Matters

Inference engines often accept silent numerical drift across backends. This can cause subtle output degradation — wrong token selection at argmax boundaries — that is difficult to detect without rigorous cross-backend testing.

A documented real-world example: a custom CUDA inference engine reported that small fp16 reorder noise shifted argmax decisions and produced garbled output for low-resource languages. The root cause was uncontrolled numerical tolerance across execution paths.

GwenLand treats this class of bug as an architectural failure, not an edge case.

---

## Semantic Translation, Not Port

GPU engines in GwenLand are not ports of `glproc`.

They are **semantic translations**.

`glproc` implements each operation using CPU SIMD primitives — AVX2/VNNI intrinsics, register-tiled GEMV, fused SwiGLU via integer dot products. These are inherently sequential-with-parallelism constructs: one thread executes a kernel, SIMD lanes parallelize within that thread.

GPU execution is fundamentally different. SIMT dispatches thousands of threads simultaneously. Warps (CUDA), subgroups (Vulkan), and threadgroups (Metal) are the unit of parallel work — not SIMD lanes.

Translating `glproc` to `glcuda` means:

| glproc (CPU SIMD) | glcuda (SIMT) |
|---|---|
| `row_dot_q8` — single-thread SIMD reduction | warp-level dot product across 32 lanes |
| fused SwiGLU — sequential fused loop | fused kernel — one warp per output element |
| arena allocator — CPU-side bump alloc | backend buffer — VRAM pre-allocated pool |
| register-tiled GEMV | tiled GEMM across thread blocks |

The **intent** is identical. The **mechanism** is completely different.

Numerical parity is the proof that the translation is correct.

---

## Comparison: GwenLand vs llama.cpp

| Dimension | llama.cpp | GwenLand AI |
|---|---|---|
| Runtime model | Single runtime, many backends | Many engines, one orchestrator |
| Backend coupling | Shared `ggml` tensor graph | Independent, engine-owned |
| CPU baseline role | Fallback + reference | Ground truth oracle |
| Numerical tolerance | Implicit, backend-specific | Explicit contract per engine |
| Layer-level offload | Supported (`--n-gpu-layers`) | Out of scope |
| Optimization strategy | Shared abstraction, per-backend specialization | Full per-engine ownership |
| Primary language | C/C++ | Pure Rust |
| Hardware coverage | Extremely broad (CUDA, Metal, Vulkan, HIP, SYCL, MUSA...) | Focused (glcuda, glvulkan, glmetal, glproc) |
| Philosophy | Portability-first, correctness-approximate | Correctness-first, portability-by-engine |

Neither is strictly better.

llama.cpp's approach is correct for a project with thousands of contributors targeting every GPU ever manufactured.

GwenLand's approach is correct for a project where maintainability, correctness, and architectural clarity are primary constraints — and hardware coverage is deliberately bounded.

> "It depends on your choice. It's just a tool. But the architecture is different."

---

# Kernel Architecture (M2 — glcuda)

## SIMT Execution Model

CUDA executes kernels via the SIMT model.

- Threads are grouped into **warps** of 32.
- All threads in a warp execute the same instruction simultaneously.
- Divergence within a warp is resolved by predication — both paths execute, inactive lanes masked.

GwenLand kernels are designed to **minimize warp divergence** and **maximize memory coalescing**.

## Kernel Inventory (M2)

| Operation | Strategy |
|---|---|
| MatMul — decode (GEMV) | One warp per output row — warp-level dot product via `__shfl_down_sync` |
| MatMul — prefill (GEMM) | Tiled across thread blocks — shared memory staging |
| RMSNorm | One block per sequence position — parallel reduction + broadcast |
| RoPE | One thread per head dimension pair — no inter-thread dependency |
| SwiGLU (fused) | One warp per output element — gate and up in same kernel |
| Softmax | One block per attention head — parallel max reduction then exp + sum |
| Attention — decode | One warp per query head — KV loaded from VRAM via mmap-backed buffer |

## Memory Strategy

```mermaid
flowchart LR
    GGUF -->|mmap| WeightPages
    WeightPages -->|on demand| VRAM
    VRAM -->|reuse| BackendBuffer
    BackendBuffer -->|zero alloc hot path| Kernels
```

- Weights remain memory-mapped. VRAM receives pages only when a layer is active.
- Activations use a pre-allocated backend buffer — no `cudaMalloc` on the hot path.
- KV cache is a fixed VRAM allocation sized at model load time.

## Numerical Stability Contract

All reductions use **warp shuffle** (`__shfl_down_sync`) rather than shared memory atomics for primary accumulation.

Accumulation order within a warp is deterministic for a fixed thread count.

FP32 accumulation is used for all dot products regardless of weight precision — matching `glproc`'s accumulation behavior.

Deviation from this contract is a bug.

---

# Fallback Chain

```mermaid
flowchart LR
    glcuda -->|unavailable| glvulkan
    glvulkan -->|unavailable| glmetal
    glmetal -->|unavailable| glproc
```

The orchestrator attempts each engine in order at startup.

Once an engine is selected, it owns the entire forward pass.

No mid-inference switching. No layer splitting across engines.

---

# Final Statement

ArchGLML X2 intentionally favors long-term architecture over short-term optimization.

Every optimization introduced must satisfy one question:

> Does this improve throughput without making the architecture significantly harder to understand or maintain?

If the answer is no, the optimization belongs to a future milestone.

Numerical parity is not a separate test target.

It is the natural consequence of correct semantic translation from `glproc`.
