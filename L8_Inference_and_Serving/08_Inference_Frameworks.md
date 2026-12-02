# Inference Frameworks — vLLM, SGLang, TensorRT-LLM, and Beyond
> **Layer:** L8. **Prerequisites:** [Batching_and_Scheduling](03_Batching_and_Scheduling.md), [KV_Cache](01_KV_Cache.md), [Speculative_Decoding](04_Speculative_Decoding.md). **Hands off to:** [vLLM_Internals](09_vLLM_Internals.md), [Production_Architecture](15_Production_Architecture.md). **Last updated:** 2026-05.

---

## 1. Why Frameworks Matter

A trained LLM is a directory of safetensors on disk. Turning it into a service that handles thousands of concurrent requests at predictable latency requires an **inference framework** — software that orchestrates tokenization, scheduling, KV cache management, parallel execution, sampling, and streaming. The framework is where every systems concept from L0 through L7 converges into running code.

The choice of framework affects:

- **Throughput** — tokens per second per GPU, driven by batching efficiency and kernel quality.
- **Latency** — TTFT and TPOT distributions, driven by scheduling policy and prefill strategy.
- **Model coverage** — which architectures, quantization formats, and multimodal encoders work out of the box.
- **Operational complexity** — build pipelines, deployment models, observability hooks.
- **Vendor lock-in** — NVIDIA-only vs. cross-vendor, open-source vs. proprietary kernels.

This page covers eight production-grade frameworks and the architectural patterns they share. The goal is not to crown a winner — the best choice depends on workload, hardware, team expertise, and operational constraints — but to build a mental model precise enough that you can reason about the tradeoffs for any deployment.

> **Note (May 2026):** The inference landscape shifted significantly in late 2025 through early 2026. TGI was archived (March 2026). NVIDIA Dynamo 1.0 superseded Triton Inference Server. vLLM, SGLang, and TRT-LLM all shipped major releases. llm-d entered CNCF Sandbox. And an entirely new category emerged — 1-bit LLM inference via BitNet. This page has been updated to reflect all of these developments.

---

## 2. Anatomy of an Inference Engine

Every serious framework has the same layered architecture, differing only in implementation language, kernel provenance, and scheduling sophistication.

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
graph TD
    A["Frontend<br/>HTTP / gRPC / OpenAI API"] --> B["Tokenizer"]
    B --> C["Scheduler / Engine Core"]
    C --> D["KV Cache Manager"]
    C --> E["Model Runner"]
    E --> F["Custom Kernels"]
    F --> G["Hardware<br/>CUDA / NCCL / ROCm / drivers"]
    D --> E

    style A fill:#e8f5e9
    style C fill:#fff3e0
    style D fill:#fce4ec
    style F fill:#e3f2fd
```

### Layer-by-layer

| Layer | Responsibility | Variation across frameworks |
|-------|---------------|-----------------------------|
| Frontend | OpenAI-compatible API, streaming SSE, request parsing | FastAPI (vLLM), FastHTTP (SGLang), NVIDIA Dynamo (TRT-LLM), Rust+Python (Dynamo) |
| Tokenizer | Prompt $\to$ token IDs; detokenize output bytes | HuggingFace tokenizers universally; minor differences in special-token handling |
| Scheduler | Admission control, continuous batching, chunked prefill, preemption, prefix-cache lookup | Python (vLLM V0), C++ (vLLM V1, TRT-LLM), Rust (SGLang) |
| KV Cache Manager | Block allocation, prefix sharing, eviction, swap | Hash-chain prefix cache (vLLM), radix index (SGLang), paged KV reuse (TensorRT-LLM) |
| Model Runner | Forward pass and parallel dispatch | Runtime-selected accelerator kernels and graph optimizations |
| Custom Kernels | FlashAttention, quantized GEMM, paged attention, sampler | CUDA/Triton (vLLM), CUDA (SGLang), TensorRT closed-source (TRT-LLM) |

Frameworks differ in (a) which kernels they ship versus import, (b) how the scheduler is implemented, (c) what model architectures are supported, (d) how operationally mature they are. These four axes explain most of the performance and usability differences.

---

## 3. The Step Loop

All frameworks execute the same logical loop, one GPU forward pass at a time:

```text
WHILE running:
    runnable = scheduler.next_step()
    inputs   = build_packed_inputs(runnable)
    logits   = model.forward(inputs)
    samples  = sampler(logits, per_seq_params)
    
    scheduler.update(runnable, samples)
    emit_streaming_tokens(samples)
```

**`scheduler.next_step()`** decides which sequences run this iteration: admit new requests from the waiting queue, continue in-flight decodes, schedule prefill chunks. It respects the KV block budget, max-batch tokens, and SLO deadlines.

**`build_packed_inputs`** assembles the ragged batch — tokens, position IDs, block tables — into GPU tensors. No padding (paged layout).

**`model.forward`** runs the transformer layers across all TP/PP shards via NCCL collectives.

**`sampler`** applies per-sequence temperature, top-$k$, top-$p$, repetition penalty, and grammar masks, then samples token IDs.

The step loop runs 20–100 times per second depending on batch size and context length. Scheduler overhead at this cadence matters — this is why vLLM V1 moved the hot path to C++ and SGLang used Rust.

---

## 4. vLLM

### 4.1 Overview

vLLM began with PagedAttention, which lets a request address its KV cache in logical token blocks. The versioned examples below use its V1 engine in v0.21.0.

### 4.2 Architecture

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
graph TD
    subgraph "vLLM V1 Engine"
        API["OpenAI-compatible API<br/>(FastAPI + asyncio)"]
        API --> Core["EngineCore (Python)<br/>scheduler + KV manager"]
        Core --> W0["Worker 0<br/>(GPU 0)"]
        Core --> W1["Worker 1<br/>(GPU 1)"]
        Core --> WN["Worker N<br/>(GPU N)"]
        W0 --> K["CUDA/Triton kernels<br/>FlashAttention, PagedAttention,<br/>quantized GEMM, sampler"]
        W1 --> K
        WN --> K
    end
```

The V1 engine core runs the scheduler and coordinates model execution. The scheduler decides which requests get tokens and cache blocks this step. The executor sends that batch to the model runner. [vLLM v0.21.0 scheduler source](https://github.com/vllm-project/vllm/blob/v0.21.0/vllm/v1/core/sched/scheduler.py)

### 4.3 Key Features

- **PagedAttention** — block-based KV cache with per-sequence block tables. The original implementation; every other framework adopted the paging concept.
- **Hash-based prefix caching** — each block hashed by `(parent_hash, token_ids)`. Shared via refcounting. Effective for system prompts and multi-turn chat.
- **Chunked prefill** — long prompts split into configurable chunks (default 512–4096 tokens) that interleave with decode steps, avoiding TPOT spikes.
- **Speculative decoding** — supports draft-model, Medusa, EAGLE, and MLA-based speculation. Integrated into the step loop with variable acceptance lengths.
- **Quantization** — FP8 weights and KV, INT8 (AWQ, GPTQ, SmoothQuant), INT4, GGUF, and **NVFP4 KV cache** (new in v0.21). FP8 on Hopper is essentially free and the default for production.
- **Parallelism** — TP, PP, EP, and combinations. TP is the most common; PP used for models exceeding single-node memory. EP for MoE models.
- **Multi-LoRA** — fused batched LoRA kernels (Punica/S-LoRA). Each request specifies an adapter; the matmul kernel routes rows by LoRA ID.
- **Structured output** — via Outlines and xgrammar backends. JSON schema, regex, context-free grammar.
- **Multimodal** — major VLMs (LLaVA, Qwen-VL, InternVL, Pixtral) supported with image/audio encoders pipelined through the same KV cache.

### 4.3.1 What's New in v0.21.0

v0.21.0 is the most significant vLLM release since the V1 rewrite, introducing infrastructure for next-generation memory management and compiler-style optimization:

- **Hybrid cache management and CPU offload** solve different allocation problems. Hybrid management assigns GPU cache blocks to layers with different attention patterns. CPU offload keeps reusable KV blocks in a configurable host buffer. [Hybrid cache design](https://docs.vllm.ai/en/v0.21.0/design/hybrid_kv_cache_manager/) · [v0.21.0 offload flags](https://docs.vllm.ai/en/v0.21.0/cli/serve/#-kv-offloading-size)
- **NVFP4 KV cache** — support for NVIDIA's FP4 format for KV storage, halving memory per block with minimal quality loss on supported hardware (Blackwell+).
- **TurboQuant KV cache presets** — vLLM v0.21.0 offers FP8 or 3–4-bit keys with low-bit values, depending on the preset. See the [format and byte accounting](../L6_Algorithms_and_Models/06_Modern_Quantization_Frontier.md#101-turboquant-for-kv-cache) and [vLLM's versioned configuration](https://docs.vllm.ai/en/v0.21.0/api/vllm/model_executor/layers/quantization/turboquant/).
- **Attention backend selection** — compatible kernels depend on attention type, dtype, GPU architecture, and cache layout. See the [vLLM v0.21.0 backend matrix](https://docs.vllm.ai/en/v0.21.0/design/attention_backends/).
- **vLLM IR** represents operations so compiler passes can inspect and transform them. See the [v0.21.0 release](https://github.com/vllm-project/vllm/releases/tag/v0.21.0) for the work included at that version.
- **Model Runner V2** — refactored model execution layer with cleaner separation between model logic, kernel dispatch, and memory management. Improves extensibility for new architectures.
- **Bi-directional KV transfers** — KV blocks can flow in both directions between prefill and decode instances, enabling more flexible disaggregated serving topologies.
- **NIXL connector + MooncakeStoreConnector** — native integration with NIXL (NVIDIA's unified transfer library) and Mooncake's distributed KV store for cross-node KV transfer in disaggregated deployments.

### 4.4 Performance Characteristics

Use a repeatable traffic replay to find where batching, backend choice, and cache policy limit the request rate. For example, measure prefix-cache hits on identical cold and warm traces before attributing a TTFT change to reuse.

### 4.5 When to Choose vLLM

- General-purpose production serving where model coverage matters.
- Teams that value fast iteration — new model architectures supported within days.
- RAG and chat workloads where prefix caching is critical.
- Multi-tenant serving with diverse model/LoRA/quantization requirements.
- Any deployment that needs open-source, auditable, modifiable engine code.

---

## 5. SGLang

### 5.1 Overview

SGLang (NeurIPS 2024) originated from the RadixAttention idea — a token-granularity prefix-sharing scheme that generalizes block-hash caching. The engine is optimized for chat, agentic, and structured-generation workloads where prompt reuse patterns are complex. The latest major release is **v0.5.12** (2025–2026), which brought speculative decoding V2, elastic MoE parallelism, and image/video generation support.

### 5.2 Architecture

The SGLang v0.5.12 model engine schedules batches in Python. The scheduler and model runner coordinate token and KV allocation before launching GPU computation. An optional Rust gateway handles traffic between clients and engine replicas. [Engine scheduler](https://github.com/sgl-project/sglang/blob/v0.5.12/python/sglang/srt/managers/scheduler.py) · [Model gateway](https://github.com/sgl-project/sglang/tree/v0.5.12/sgl-model-gateway)

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
graph TD
    subgraph "SGLang Engine"
        HTTP["HTTP Frontend"]
        HTTP --> RS["Engine Scheduler<br/>(Python)"]
        RS --> RT["Radix Tree<br/>KV Cache Manager"]
        RS --> MR["Model Runner<br/>(PyTorch + CUDA)"]
        MR --> CK["Custom Kernels<br/>FlashInfer, FlashAttention"]
    end
```

### 5.3 RadixAttention

RadixAttention indexes cached KV by token prefix. Each edge in a radix tree represents a run of token IDs. A lookup follows matching edges from the root, then attaches any newly cached suffix at the point where the input diverges.

1. Prefill `[10, 20, 30]`. The tree initially has one edge for the whole run.
2. Receive `[10, 20, 40]`. The first two tokens match. Split the edge after `[10, 20]`, leaving `[30]` on its own branch.
3. Reuse the KV for `[10, 20]`, prefill token `40` with that prior context, and append a second branch `[40]`. The keys and values for `30` and `40` occupy separate slots.

The toy example assumes token-level matching and the same model, positions, and cache namespace. Serving configurations can impose page alignment on which matches can be reused. A prefix match saves recomputing earlier tokens, while the newly computed suffix still attends to their KV. [SGLang paper §5.1](https://arxiv.org/html/2312.07104)

### 5.4 Key Features

- **RadixAttention** — token-granularity prefix sharing via radix tree.
- **Fast scheduler** — Rust implementation reduces per-step overhead to microseconds.
- **First-class structured output** — xgrammar integration with GPU-accelerated grammar masking. JSON, regex, context-free grammar, and custom constraints.
- **FlashInfer integration** — uses the FlashInfer attention library for variable-length packed attention, which provides excellent performance on heterogeneous batch shapes.
- **Speculative decoding** — draft-model and Eagle-style speculation.
- **Quantization** — FP8, INT8 (AWQ, GPTQ), similar breadth to vLLM.
- **Disaggregated PD** — built-in prefill-decode disaggregation since v0.4.

### 5.4.1 What's New in v0.5.12

- **Speculative Decoding V2 (default)** — a redesigned speculative decoding pipeline that is now enabled by default. Improves acceptance rates and integrates more tightly with the radix tree for prefix-aware draft generation.
- **Piecewise CUDA graph capture** — instead of capturing the entire model execution as one monolithic CUDA graph, v0.5.12 captures pieces independently. This dramatically reduces graph capture time (especially for large models) and enables more flexible dynamic shapes without re-capture overhead.
- **Elastic EP via NIXL-EP** — elastic expert parallelism for MoE models using NVIDIA's NIXL transport. Expert counts can be adjusted dynamically across nodes, enabling better resource utilization when serving heterogeneous MoE workloads.
- **Native MLX backend for Apple Silicon** — first-class support for Apple's MLX framework, enabling efficient inference on M-series chips (M1 through M4 Ultra). This makes SGLang the only major inference framework with native backends for both NVIDIA and Apple Silicon.
- **SGLang-Diffusion** — built-in support for image and video generation models (Stable Diffusion, Flux, DiT-based video models). This extends SGLang beyond text inference into the generative media space, using the same radix tree for prompt caching on diffusion pipelines.

### 5.5 Performance Characteristics

RadixAttention can reduce fresh prefill for a shared prefix. Compare a repeated-turn trace with a low-reuse trace at the same offered rate. Record reused prefix tokens and tail latency for both.

### 5.6 When to Choose SGLang

- Chat and agentic workloads with heavy prompt reuse and branching.
- Applications requiring structured output (JSON API servers, tool-use pipelines).
- Deployments where the scheduler is the bottleneck at high RPS.
- Teams comfortable with a smaller ecosystem and fewer learning resources.

---

## 6. TensorRT-LLM

### 6.1 Overview

TensorRT-LLM v1.3.0 uses a PyTorch execution backend with NVIDIA GPU kernels. Older releases also shipped a TensorRT backend with a serialized engine. The version distinction determines the deployment workflow. [NVIDIA v1.3.0 migration guide](https://nvidia.github.io/TensorRT-LLM/1.3.0/legacy/tensorrt-backend-removal.html)

### 6.2 Architecture

1. Select a supported Hugging Face checkpoint and launch the backend with `trtllm-serve <hf_model>`.
2. At startup the runtime loads model weights and configures worker execution, parallelism, and the KV cache.
3. During each inference iteration, the scheduler admits variable-length work. Backend kernels execute the selected token work, return logits for sampling, and update the per-request cache.

### 6.3 Key Features

TensorRT-LLM provides paged KV reuse and in-flight batching. Supported attention, quantization, and speculative-decoding paths depend on the model and GPU. Changing a launch setting such as tensor parallelism changes how operators and weights are distributed when the server is started. [NVIDIA v1.3.0 documentation](https://nvidia.github.io/TensorRT-LLM/1.3.0/)

### 6.4 Versioned deployment example

For a supported checkpoint, a v1.3.0 deployment starts from the checkpoint and calls `trtllm-serve`. An older engine-based deployment first converts weights if required, builds the TensorRT engine using `trtllm-build`, and serves the resulting engine. When following an example, match the version and its input artifact before choosing commands. [NVIDIA v1.3.0 migration guide](https://nvidia.github.io/TensorRT-LLM/1.3.0/legacy/tensorrt-backend-removal.html)

### 6.5 Performance Characteristics

Measure startup separately from steady-state serving. For serving, hold model, precision, and request trace fixed, then compare an operating point under TTFT and TPOT targets. See §15 for a worked example.

---

## 7. NVIDIA Dynamo

### 7.1 Overview

NVIDIA Dynamo 1.0 (released March 15, 2026) is the **successor to Triton Inference Server** for LLM serving. Built in Rust + Python, it is not a per-GPU engine but an orchestration layer that manages fleets of engines. Dynamo disaggregates prefill and decode across nodes, handles KV transfer with tiered eviction, and routes requests with prefix-locality awareness. It orchestrates **SGLang, TensorRT-LLM, and vLLM as pluggable backends**.

> **Important:** Triton Inference Server remains supported for legacy model types (non-LLM), but NVIDIA's LLM serving roadmap is now exclusively through Dynamo. New LLM deployments should use Dynamo 1.0.

### 7.2 Architecture

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
graph TD
    subgraph "Dynamo 1.0 Cluster"
        Router["Frontend Router<br/>(prefix-aware, SLA-driven)"]
        Router --> PP["Prefill Pool<br/>SGLang / TRT-LLM / vLLM"]
        Router --> DP["Decode Pool<br/>SGLang / TRT-LLM / vLLM"]
        PP -->|"KV Transfer<br/>(NIXL)"| DP
        KVP["KV Block Manager<br/>GPU → CPU → SSD → Remote"]
        PP --> KVP
        DP --> KVP
        Planner["Planner<br/>SLA-driven autoscaler"]
        Grove["Grove<br/>K8s operator (NVL72)"]
        Planner --> Router
        Grove --> PP
        Grove --> DP
    end
```

Dynamo treats the inference engine as a pluggable backend. SGLang, TRT-LLM, and vLLM are all first-class backends. The orchestrator adds:

- **NIXL transport** — unified API for GPU-to-GPU (NVLink), GPU-to-CPU, GPU-to-storage transfers. Chooses the fastest available path automatically.
- **Prefix-aware routing** — incoming requests routed to the engine replica with the highest prefix-cache overlap.
- **Disaggregated prefill-decode** — prefill and decode pools sized independently, scaled to their respective bottlenecks.
- **Autoscaling hooks** — integrates with Kubernetes HPA and NVIDIA NIM operators.

### 7.3 What's New in Dynamo 1.0

- **Built in Rust + Python** — the orchestrator core is Rust for performance; Python for configuration and extension. This replaces the C++ Triton codebase with a more maintainable and extensible foundation.
- **KV Block Manager with tiered eviction** — a four-tier KV cache hierarchy: GPU HBM → CPU DRAM → local SSD → remote object storage (S3/Azure Blob). KV blocks are automatically evicted to lower tiers under memory pressure and recalled when needed. This effectively provides unlimited KV cache capacity bounded by storage, not GPU memory.
- **ModelExpress** — weight streaming from storage to GPU with 7x faster cold-start times compared to loading full checkpoints. Models begin serving while weights are still streaming in; the critical layers are loaded first.
- **Planner** — an SLA-driven autoscaler that simulates deployment configurations to determine optimal replica counts for prefill and decode pools. Given target TTFT/TPOT SLOs and expected QPS, Planner recommends the right number and type of GPU instances.
- **Grove** — a Kubernetes operator for topology-aware gang scheduling on NVIDIA NVL72 racks. Ensures that all replicas in a deployment are scheduled on the same NVL72 rack to maximize NVLink bandwidth and minimize cross-rack traffic.
- **AIConfigurator** — simulates 10,000+ deployment configurations (model, hardware, parallelism, batch size, KV budget) and ranks them by cost-performance ratio. Reduces the manual tuning that previously took weeks of benchmarking to an automated process.
- **Multimodal E/P/D** — disaggregated encode, prefill, and decode for multimodal models. Image/video encoders run on dedicated GPUs; the encoded representations are transferred to prefill GPUs; decode happens on a third pool. Achieves 30% faster TTFT on image inputs compared to collocated serving.
- **Benchmarks** — compare an end-to-end latency-throughput curve at a matched SLO. See §15 for the replay method.

### 7.4 When to Choose Dynamo

- Multi-node deployments exceeding the capacity of a single engine instance.
- Disaggregated serving where prefill and decode scale independently.
- NVIDIA-centric fleets invested in the NIM ecosystem (Dynamo 1.0 is the successor to Triton).
- Deployments on NVL72 racks that can benefit from Grove's topology-aware scheduling.
- Production deployments needing vendor-supported orchestration with SLA-driven autoscaling.
- Any deployment that wants to mix-and-match SGLang, TRT-LLM, and vLLM backends in the same cluster.

---

## 8. llm-d

### 8.1 Overview

llm-d is an open-source disaggregated serving stack that entered **CNCF Sandbox** in March 2026. Founded by **Red Hat, Google Cloud, IBM Research, CoreWeave, and NVIDIA**, it is conceptually similar to Dynamo but vendor-agnostic: it runs on NVIDIA, AMD, and any accelerator with a supported PyTorch backend. The engine layer is vLLM. The latest release is **v0.6** (2026).

### 8.2 Architecture

- **vLLM-based engine backends** for both prefill and decode pools.
- **Distributed KV pool** across nodes, inspired by Mooncake's global-prefix-cache design.
- **Locality-aware router** — prefix-hash based routing across the cluster.
- **Kubernetes-native** — Custom Resource Definitions (CRDs) for pool sizing, autoscaling, rolling updates.
- **Vendor-agnostic** — runs on mixed GPU fleets (NVIDIA + AMD) within the same cluster.

### 8.3 Performance

For split pools, report the count of decode GPUs as well as total GPUs. A decode-only measurement describes a different operating point from an end-to-end request trace with routing, prefill, handoffs, and queueing.

### 8.4 When to Choose llm-d

- Multi-node disaggregated serving on heterogeneous hardware.
- Teams committed to open-source and vendor independence (CNCF-governed project).
- Deployments already running vLLM that need cluster-scale orchestration.
- Large-scale throughput requirements where linear scaling across many nodes matters.
- Organizations that want a vendor-neutral alternative to NVIDIA Dynamo.

---

## 9. Hugging Face TGI (Text Generation Inference) — ARCHIVED

> **Status: Archived on March 21, 2026.** The last release was **v3.3.7** (December 2025). TGI is no longer actively maintained. HuggingFace now recommends vLLM for production LLM serving. The information below is preserved for historical reference and for teams still running TGI deployments.

### 9.1 Overview

TGI was HuggingFace's production serving stack. The frontend was Rust (for HTTP performance); the model runner was Python with custom CUDA kernels. It provided the best out-of-the-box experience for models hosted on HuggingFace Hub.

### 9.2 Key Features

- **Rust frontend** — low-overhead HTTP handling, streaming SSE.
- **Continuous batching** — implemented natively (not via vLLM).
- **Quantization** — bitsandbytes, GPTQ, AWQ, EETQ. FP8 support added in 2024.
- **FlashAttention** — supported on all compatible models.
- **Watermarking** — built-in watermarking via the T5/GPT watermarking scheme.
- **HuggingFace Hub integration** — one-command deployment of any Hub model.

### 9.3 Strengths and Weaknesses

TGI is a deployment option for existing installations. Compare steady-state performance, model support, and migration cost at the same workload and revision.

### 9.4 When to Choose TGI

> **Deprecated.** New deployments should use vLLM (HuggingFace's official recommendation) or SGLang.

Previously, TGI was chosen for:
- Rapid prototyping with HuggingFace Hub models.
- Teams without kernel-level inference expertise.
- Deployments where operational simplicity outweighed raw throughput.
- HuggingFace Enterprise customers already in the HF ecosystem.

Existing TGI deployments should plan migration to vLLM. The model coverage and operational simplicity that distinguished TGI are now available in vLLM with higher throughput.

---

## 10. LMDeploy

### 10.1 Overview

LMDeploy (Shanghai AI Lab) serves Chinese open-source models (InternLM, Qwen, Yi) with competitive performance. Its TurboMind engine is a C++ inference backend with custom CUDA kernels.

### 10.2 Key Features

- **TurboMind engine** — C++ runtime with persistent batch, paged KV cache.
- **Quantization** — W4A16 (AWQ), W8A8, FP8. Strong INT4 performance.
- **Turbomind attention** — custom attention kernel optimized for the supported model set.
- **Model coverage** — first-class support for Qwen, InternLM, Yi, and other Chinese open-source models. Broader HF model support improving.

### 10.3 When to Choose LMDeploy

- Serving Qwen, InternLM, or other Chinese open-source models at scale.
- Deployments in regions or organizations aligned with the Chinese AI ecosystem.
- INT4 inference where TurboMind's kernels are well-tuned.

---

## 11. BitNet / bitnet.cpp

### 11.1 Overview

BitNet is Microsoft's official 1-bit LLM inference framework, representing an entirely different paradigm from the other frameworks on this page. Instead of running models in FP16/FP8/INT4, BitNet models use **ternary weights** ($\{-1, 0, +1\}$) that eliminate most floating-point multiplications. The framework ships CPU-optimized kernels (bitnet.cpp) and GPU kernels released in May 2025.

### 11.2 Architecture

BitNet inverts the standard inference optimization approach. Rather than starting with a floating-point model and quantizing it, BitNet models are trained natively in 1-bit from scratch (or produced by BitNet-aware distillation). The inference kernels then exploit the ternary representation:

- **CPU kernels** — weight values of $\{-1, 0, +1\}$ allow matmul to be implemented as conditional addition/subtraction (no multiplication). This is dramatically faster on CPUs where floating-point multiply is expensive.
- **GPU kernels** — custom CUDA kernels that pack ternary weights into 2-bit representation and use lookup-table-based accumulation, achieving throughput that scales with the extreme compression.

### 11.3 Key Features

- **CPU-only inference at scale** — runs 100B-parameter models on a single CPU at 5–7 tok/s. This is impossible with any other framework at any quantization level.
- **CPU performance** — 1.37x–5.07x speedup on ARM CPUs, 2.37x–6.17x on x86 CPUs compared to equivalent-accuracy FP16 baseline.
- **Energy efficiency** — 55–82% energy reduction on CPU inference. Critical for edge, mobile, and power-constrained deployments.
- **GPU kernels** — released May 2025, providing CUDA-accelerated inference for BitNet models on NVIDIA GPUs.
- **Model ecosystem** — Microsoft has released BitNet-trained variants of popular architectures. The ecosystem is smaller than FP-based models but growing.

### 11.4 Performance Characteristics

BitNet's performance profile is fundamentally different from GPU-centric frameworks:

| Platform | Model Size | Throughput | Energy |
|----------|-----------|------------|--------|
| ARM CPU | 7B–70B | 1.37x–5.07x vs FP16 | 55–82% less energy |
| x86 CPU | 7B–70B | 2.37x–6.17x vs FP16 | 55–82% less energy |
| Single CPU | 100B | 5–7 tok/s | N/A |
| NVIDIA GPU | 70B | Competitive with INT4 | Lower memory footprint |

### 11.5 When to Choose BitNet

- CPU-only or edge deployments where no GPU is available.
- Power-constrained environments (mobile, IoT, embedded).
- Scenarios where model quality at 1-bit is acceptable (BitNet models achieve reasonable perplexity but trail FP16 by a measurable gap).
- Cost-sensitive deployments running on commodity CPU hardware.
- Research into 1-bit architectures and training methods.

### 11.6 Limitations

- **Model availability** — only BitNet-trained models work. You cannot run standard Llama, Qwen, or Mistral models with bitnet.cpp.
- **Quality gap** — ternary weights inherently lose information compared to FP8/INT4. The gap narrows with scale but does not disappear.
- **Ecosystem immaturity** — smaller community, fewer tools, less production battle-testing than vLLM/SGLang.
- **No serving infrastructure** — bitnet.cpp is a library, not a serving framework. You need to build HTTP serving, batching, and streaming yourself.

---

## 12. Feature Comparison Matrix

### 12.1 Core Serving Features

| Feature | vLLM (v0.21) | SGLang (v0.5.12) | TRT-LLM (v1.3) | Dynamo (1.0) | llm-d (v0.6) | TGI (archived) | LMDeploy | BitNet |
|---------|------|--------|---------|--------|-------|-----|----------|---------|
| Continuous batching | Yes | Yes | Yes | Via backend | Via vLLM | Yes | Yes | No (library) |
| Paged KV cache | Yes | Yes | Yes | Via backend | Via vLLM | Yes | Yes | No |
| Prefix caching | Hash-based | Radix tree | FlexKV (v1.3) | Via backend | Hash-based | Hash-based | Hash-based | N/A |
| Chunked prefill | Yes | Yes | Yes | Via backend | Via vLLM | Yes | Yes | N/A |
| Disaggregated PD | Yes (bi-dir KV) | Yes | Via Dynamo | Native (4-tier) | Native | No | No | N/A |
| Streaming output | SSE | SSE | Via Dynamo | SSE | SSE | SSE | SSE | No (library) |
| Speculative decoding | Yes | V2 (default) | EAGLE-3 | Via backend | Via vLLM | Yes | Partial | No |
| KV offloading | Configurable CPU buffer | Backend/config dependent | Backend/config dependent | KV block manager | Depends on engine | Backend/config dependent | N/A | N/A |
| Kubernetes operator | Via llm-d | No | No | Grove | Native CRDs | No | No | No |
| CPU inference | Partial | MLX (Apple) | No | No | No | Partial | No | Primary target |

### 12.2 Optimization and Quantization

| Feature | vLLM (v0.21) | SGLang (v0.5.12) | TRT-LLM (v1.3) | Dynamo (1.0) | llm-d (v0.6) | TGI (archived) | LMDeploy | BitNet |
|---------|------|--------|---------|--------|-------|-----|----------|---------|
| FlashAttention v2/v3/v4 | FA4 (MLA) | FA v2/v3 | FA v2/v3 | Via backend | Via vLLM | FA v2/v3 | FA v2/v3 | N/A |
| FP8 weights | Yes | Yes | Yes | Via backend | Via vLLM | Yes | Yes | N/A |
| FP8 KV cache | Yes | Yes | Yes | Via backend | Via vLLM | Partial | Partial | N/A |
| NVFP4 KV cache | Yes (v0.21) | No | Yes (Blackwell) | Via backend | Via vLLM | No | No | N/A |
| TurboQuant KV cache presets | See [vLLM v0.21.0](09_vLLM_Internals.md#56-turboquant-kv-cache-backend-v0210) | — | — | — | — | — | — | — |
| INT8 (AWQ/GPTQ) | Yes | Yes | Yes | Via backend | Via vLLM | Yes | Yes | N/A |
| INT4 quantization | Yes | Yes | Yes | Via backend | Via vLLM | Yes | Yes | N/A |
| 1-bit (ternary) weights | No | No | No | No | No | No | No | Native |
| Speculative decoding | Yes | V2 (default) | EAGLE-3 | Via backend | Via vLLM | Yes | Partial | No |

### 12.3 Model and Architecture Support

| Feature | vLLM (v0.21) | SGLang (v0.5.12) | TRT-LLM (v1.3) | Dynamo (1.0) | llm-d (v0.6) | TGI (archived) | LMDeploy | BitNet |
|---------|------|--------|---------|--------|-------|-----|----------|---------|
| MoE models | Yes | Elastic EP (v0.5) | Yes | Via backend | Via vLLM | Yes | Partial | No |
| Multimodal (VLM) | Yes | Yes | Yes | E/P/D disaggr. | Via vLLM | Yes | Partial | No |
| Image/video generation | No | SGLang-Diffusion | No | Via backend | No | No | No | No |
| Mamba hybrids | Yes | Yes | Prefix cache (v1.3) | Via backend | Via vLLM | No | No | No |
| Multi-LoRA | Yes | Yes | Yes | Via backend | Via vLLM | Yes | Partial | No |
| Structured output | Outlines, xgrammar | xgrammar | xgrammar | Via backend | Via vLLM | Outlines | Partial | No |
| HuggingFace models | Broadest | Broad | Limited | Via backend | Broad | Broadest | Focused | BitNet only |
| Apple Silicon | No | MLX (v0.5) | No | No | No | No | No | ARM CPU |

### 12.4 Parallelism and Deployment

| Feature | vLLM (v0.21) | SGLang (v0.5.12) | TRT-LLM (v1.3) | Dynamo (1.0) | llm-d (v0.6) | TGI (archived) | LMDeploy | BitNet |
|---------|------|--------|---------|--------|-------|-----|----------|---------|
| Tensor parallelism | Yes | Yes | Yes | Via backend | Via vLLM | Yes | Yes | No |
| Pipeline parallelism | Yes | Yes | Yes | Via backend | Via vLLM | No | Partial | No |
| Expert parallelism | Yes | Elastic EP | Yes | Via backend | Via vLLM | Partial | No | No |
| Multi-node | Yes | Yes | Yes | Native (Grove) | Native | Partial | No | No |
| OpenAI-compatible API | Yes | Yes | Via Dynamo | Yes | Yes | Yes | Yes | No |
| NVIDIA GPUs | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes |
| AMD GPUs | Yes | Partial | No | No | Yes | Partial | No | No |
| Apple Silicon | No | MLX (v0.5) | No | No | No | No | No | ARM CPU |
| CPU-only | Partial | Partial (MLX) | No | No | No | Partial | No | Primary |
| Open source | Yes | Yes | Weights only | Yes | Yes (CNCF) | Yes | Yes | Yes |

---

## 13. Deep Dive: SGLang vs vLLM Architecture Comparison

Compare the engines at the cache index, scheduler, and attention backend. Each component affects a different part of request latency.

### 13.1 RadixAttention vs PagedAttention prefix caching

RadixAttention organizes token runs as tree edges. vLLM's automatic prefix cache hashes completed KV blocks with their parent hashes, so a later block matches only in the right sequence context. Both can cache different continuations of the same shared history. [vLLM v0.21.0 prefix caching design](https://docs.vllm.ai/en/v0.21.0/design/prefix_caching/) · [SGLang paper §5.1](https://arxiv.org/html/2312.07104)

**Worked boundary case.** Requests A and B share the first 100 tokens, then diverge. After caching A, a 16-token hash-block cache reuses six full blocks, for 96 tokens of B. A toy token-granular radix index reuses 100. For a 17-token shared prefix the counts are 16 and 17. Real reuse depends on the engine's page alignment and valid cache namespace. Compare measured hits with the configured granularity before attributing a TTFT gap to the index.

### 13.2 Scheduler implementation

Both engines have Python scheduler implementations at the versions examined here. A scheduler cycle decides which requests get phase work, allocates their cache space, and returns a batch for execution. For example, four decode requests each taking one token use four slots in a toy eight-token budget. The scheduler can spend the other four on a prefill chunk if cache capacity and policy allow. Measure host scheduling time separately from GPU execution time to locate the bottleneck. [vLLM v0.21.0 scheduler](https://github.com/vllm-project/vllm/blob/v0.21.0/vllm/v1/core/sched/scheduler.py) · [SGLang v0.5.12 scheduler](https://github.com/sgl-project/sglang/blob/v0.5.12/python/sglang/srt/managers/scheduler.py)

### 13.3 Attention kernel choice

| Kernel | vLLM | SGLang |
|--------|------|--------|
| Decode | Custom PagedAttention v1/v2 (CUDA) or FlashAttention v3 (Hopper) | FlashInfer (variable-length packed attention) |
| Prefill | FlashAttention v2/v3 with block-table indirection | FlashInfer |
| Tree attention (spec decode) | Custom tree-masked FlashAttention | FlashInfer tree attention variant |

FlashInfer provides better performance on heterogeneous batch shapes (mixed prefill + decode with varying sequence lengths) because it compiles attention kernels JIT for the specific batch shape. vLLM's custom kernels are more portable across GPU architectures but may have higher launch overhead for ragged batches.

### 13.4 Benchmark comparison

To compare prefix caching, keep the prefix token IDs and arrivals identical. Measure cold and warm traces, then vary the amount of prefix reuse and the working-set size. A higher cache-hit rate can still cost more latency when it causes a queue or remote KV transfer. Follow the worked replay in §15.

---

## 14. Deep Dive: TensorRT-LLM Internals

### 14.1 In-flight batching

In-flight batching changes batch membership at iteration boundaries. Imagine a two-request limit. Request A is decoding and B needs three prefill tokens. In one iteration, A's next decode token and B's three inputs can be packed into the work list when the token budget permits. If A emits its final token, its slot can go to request C on the following iteration while B continues. The cache keeps each request's positions and state separate throughout. [TensorRT-LLM attention documentation](https://nvidia.github.io/TensorRT-LLM/1.3.0/legacy/advanced/gpt-attention.html)

### 14.2 Kernel fusion

Consider two separate kernels where the second consumes a 4,096-element BF16 intermediate. Materializing that intermediate costs up to 8 KiB of writes and 8 KiB of reads across the global-memory interface. A compatible fused kernel can pass values through registers or shared memory. This toy count describes the data movement avoided. Profiler measurements determine which traffic actually reaches HBM and whether trade-offs such as register pressure offset it.

---

## 15. Performance Comparison

### 15.1 Latency and Throughput

Start with a replay of timestamped requests. Keep the checkpoint, precision, sampling policy, hardware, GPU count, and requested output lengths fixed. Compare each engine at the same latency objective and record the selected attention backend, parallelism, batching limits, and effective cache configuration. A run on an already warmed shared prefix answers a different question from cold-cache inference. Run and label both when both occur in production. Tools such as `vllm bench serve` report request rate, output token throughput, TTFT, TPOT, and inter-token latency. [vLLM serving benchmark CLI](https://docs.vllm.ai/en/stable/cli/bench/serve/)

### 15.2 Multi-Node / Cluster Performance (2026)

Report both total GPU count and the split by role for separate prefill and decode pools. Measure useful output under the same request-level objective. Include KV bytes, exposed transfer latency, and first decode gap. See the [DistServe placement trace](10_Disaggregated_Serving_2025.md#12-distserve-placement-for-goodput) for a worked example where an unchanged TTFT hides a slow handoff.

### 15.3 Where Performance Differences Come From

At a fixed offered rate, define SLO attainment as the fraction of offered requests that meet both TTFT and TPOT targets. Track rejected requests and timeouts as misses. Divide output tokens by measurement time for throughput. Throughput includes late output, so use joint attainment to decide whether an operating point qualifies.

**Worked replay.** Aim for 90% of requests at TTFT ≤ 250 ms and TPOT ≤ 40 ms. Run the same 100-request, 10-second trace against two hypothetical configurations on identical GPU counts. A emits 3,200 output tokens and 84 requests meet both limits. B emits 2,900 output tokens and 94 meet both. A leads raw throughput (320 vs 290 tok/s), while B is the feasible configuration at 10 offered requests/s. A single replay gives one point on the curve. To estimate the maximum sustainable rate, sweep the offered load for each configuration and find the highest rate passing both latency bounds.

### 15.4 Benchmarking Methodology

1. Warm up the model, record the cache state and use fixed request arrivals and token-length distributions for each run.
2. Check output quality at the chosen precision and sampling settings. Report both aggregate throughput and request-level latency percentiles.
3. Sweep one setting at a time when isolating a mechanism. To estimate prefix reuse, compare the same trace cold and warm, and record reused tokens, transfer time and fresh prefill work.
4. Publish the command or trace, engine revisions, hardware topology, and the maximum offered rate meeting the SLO. Include run-to-run variability or enough raw results for a reader to repeat the comparison.

---

## 16. Choosing a Framework: Decision Framework

### 16.1 Production GPU Fleet, OpenAI-Style API

| Priority | Recommended | Rationale |
|----------|-------------|-----------|
| Broad model coverage | vLLM v0.21 | Verify the model and selected attention backend in the versioned documentation |
| NVIDIA-specific kernel paths | TRT-LLM v1.3 | Replay the workload with the same model, precision, and serving SLO |
| Chat/agentic with prompt reuse | SGLang v0.5.12 | RadixAttention, Spec Decoding V2, best prefix-cache hit rates |
| Quickest time-to-production | vLLM | TGI was the previous recommendation but is now archived; vLLM fills this role |

### 16.2 Multi-Node Disaggregated Serving

| Stack | When |
|-------|------|
| NVIDIA Dynamo 1.0 | NVIDIA-only fleet, NVL72 racks, want vendor support, tiered KV eviction to S3/blob |
| llm-d v0.6 | Heterogeneous fleet, open-source/CNCF preference, vLLM-based, B200 clusters |
| SGLang disaggregated mode | Chat/agentic workloads with heavy prefix sharing at cluster scale |

### 16.3 Edge, CPU, and Heterogeneous

| Framework | When |
|-----------|------|
| BitNet / bitnet.cpp | CPU-only, edge, power-constrained; 1-bit models acceptable for quality |
| llama.cpp | CPU-only, Apple Silicon, local development, GGUF quantized models |
| SGLang (MLX backend) | Apple Silicon with vLLM-equivalent serving features |
| vLLM (CPU mode) | CPU inference with PyTorch-based flexibility |
| MLC-LLM | Cross-vendor compile-once (NVIDIA, AMD, Apple Silicon, Intel, mobile) |

### 16.4 Research and Quick Iteration

| Framework | When |
|-----------|------|
| vLLM offline (`LLM(...).generate(...)`) | Batch generation, evaluation, quick experiments |
| SGLang offline | Structured generation in research (constrained decoding, programmatic prompts) |
| Raw PyTorch | Full control over execution, custom kernels, research into scheduling algorithms |

---

## 17. Common Architectural Patterns

### 17.1 Engine Process Model

Most engines run as a single process per inference replica with a worker per GPU shard:

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TB
    Engine["Engine Process (scheduler + frontend)"]:::engine
    W0["Worker[0] (GPU 0, shard 0 of TP)"]:::worker
    W1["Worker[1] (GPU 1, shard 1 of TP)"]:::worker
    WN["Worker[N-1] (GPU N-1, shard N-1 of TP)"]:::worker
    Engine --> W0
    Engine --> W1
    Engine --> WN
    classDef engine fill:#fde68a,stroke:#b45309,color:#000
    classDef worker fill:#bae6fd,stroke:#0369a1,color:#000
```

Workers communicate via NCCL collectives (all-reduce for TP, point-to-point for PP). The scheduler dispatches step inputs to all workers; they execute in lockstep.

### 17.2 KV Cache Manager

Pages = fixed-size blocks of $B$ tokens (typically $B = 16$). Per-sequence block table. Allocation: pop from free list. Sharing: refcount increment on prefix match. Eviction: LRU on cached prefixes; recompute or swap on preemption.

$$\text{Num blocks} = \frac{\text{HBM allocated to KV}}{2 \cdot L \cdot H_{kv} \cdot d \cdot b \cdot B}$$

### 17.3 Sampling

Per-sequence parameters: temperature, top-$k$, top-$p$, repetition penalty, frequency/presence penalty, logit bias, grammar mask. Implementation: GPU kernels (Triton or CUDA) with per-row parameter arrays. Output: token IDs plus optional logprobs and top-logprobs.

### 17.4 Streaming

Each token emitted by the sampler goes through a response queue to the client via Server-Sent Events (SSE) or chunked HTTP streaming. The tokenizer detokenizes on-the-fly with byte-pair fallback for incomplete UTF-8 sequences at chunk boundaries.

### 17.5 Multi-LoRA Serving

Each request specifies a LoRA adapter ID. The engine:
1. Groups requests by adapter, or
2. Uses fused kernels that handle mixed-adapter batches in a single matmul (Punica, S-LoRA).

Adapter weights are small ($< 1$ GB typically), so they can be cached in GPU memory or loaded on demand from CPU/NVMe. The scheduler must account for adapter placement when forming batches.

---

## 18. Deployment Artifacts and Runtime Optimization

Record which inputs a specific version loads at deployment. A serialized engine can bind build-time profiles to an artifact that must be versioned alongside the runtime. A checkpoint-loading backend can still select vendor kernels, compile graphs, or capture CUDA graphs after loading weights. When measuring a deployment, identify the cold path up to readiness, the warm-up path up to stable performance, and the steady-state request path.

---

## 19. Multimodal Inference

Vision, audio, and image-generation extensions follow the same framework pattern but add complexity:

1. **Modality encoder** — a separate ViT, CLIP, Whisper, or audio encoder forward pass produces token embeddings.
2. **Modality projection** — a learned linear layer maps encoder outputs to the LLM's embedding space.
3. **Token injection** — modality tokens are prepended or interleaved with text tokens in the input sequence.
4. **KV cache** — covers both multimodal and subsequent text tokens.

vLLM, SGLang, and TRT-LLM all support major VLMs. The encoder forward pass is typically a separate model execution that produces embeddings; these are then treated as additional "tokens" by the LLM's prefill step. Framework differences are in which encoder architectures are supported and how efficiently the encoder weights are managed (loaded/unloaded, shared across requests).

Dynamo 1.0's Multimodal E/P/D (encode/prefill/decode disaggregation) takes this further by running each stage on dedicated GPU pools, achieving 30% faster TTFT on image inputs. SGLang v0.5.12's SGLang-Diffusion extends the framework into image and video generation, using the same radix tree for prompt caching on diffusion pipelines.

---

## 20. Common Pitfalls

1. **Mixing deployment instructions across releases.** Confirm the runtime version, required input artifact, and supported model before using a command from a tutorial.

2. **Underestimating scheduler overhead.** Profile scheduler time, queue delay, and GPU execution separately under the same offered load.

3. **Assuming prefix-cache gains.** Replay the request mix to measure reuse and the prefill work saved. Cache pressure, link traffic, and routing imbalance can change the result.

4. **Wrong attention implementation.** Forgetting to enable FlashAttention (v2/v3/v4), or using a paged-attention kernel that doesn't support the current block size. Always verify the kernel in use via logs or profiling.

5. **Ignoring quantization accuracy.** FP8 is nearly free on Hopper but INT4 AWQ can degrade quality on sensitive tasks. Always validate perplexity and downstream benchmarks after quantization, not just throughput. BitNet's 1-bit weights have a larger quality gap — validate carefully for your use case.

6. **Mismatched parallelism.** Using TP=8 on a 2-node system where PP=2 + TP=4 would be faster (TP across NVLink is fast; TP across NICs is slow). Understand the NVLink topology before choosing parallelism.

7. **No observability.** Deploying without per-request TTFT/TPOT histograms, KV occupancy metrics, and prefix-cache hit rates means flying blind. SLO violations are invisible until users complain. TRT-LLM v1.3 now ships production Prometheus metrics out of the box.

8. **Using TGI for new deployments.** TGI was archived in March 2026. New deployments should use vLLM (HuggingFace's recommendation) or SGLang. Existing TGI deployments should plan migration.

9. **Ignoring KV reload cost.** Host offload can improve reuse across requests. Its value depends on hit rate, reload latency, and available GPU cache for active tokens.

---

## 21. Numbers to Memorize

| Quantity | Value | Why it matters |
|---|---|---|
| TTFT | Request arrival to first emitted token | specify the percentile and workload |
| Sustainable offered rate per GPU | maximum rate satisfying the selected joint SLO | include the GPU count and quality target |
| Prefix reuse | matched tokens per request | separate cache-hit from cache-miss latency |
| Deployment startup | process launch to ready | record checkpoint loading and warm-up conditions |
| Chunked-prefill chunk size | default 512–4096 tokens | interleaves long prompts with decode |
| Operating point | matched workload, quality and latency bounds | see the worked replay in §15 |
| Engine anatomy | scheduler + block manager + model runner + workers | the shape every framework shares |

---

## 22. Further Reading

- Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention" (SOSP 2023) — the vLLM paper.
- Zheng et al., "SGLang: Efficient Execution of Structured Language Model Programs" (NeurIPS 2024) — RadixAttention and the SGLang engine.
- [TensorRT-LLM v1.3.0 migration guide](https://nvidia.github.io/TensorRT-LLM/1.3.0/legacy/tensorrt-backend-removal.html).
- NVIDIA Dynamo 1.0 documentation and GTC 2026 talks — disaggregated serving, KV Block Manager, Grove, Planner, AIConfigurator.
- llm-d project repository (CNCF Sandbox) — open-source disaggregated serving stack, v0.6 performance data.
- BitNet / bitnet.cpp (Microsoft) — 1-bit LLM inference framework, CPU and GPU kernels.
- [vLLM v0.21.0 release notes](https://github.com/vllm-project/vllm/releases/tag/v0.21.0).
- SGLang v0.5.12 release notes — Spec Decoding V2, piecewise CUDA graphs, NIXL-EP, MLX backend, SGLang-Diffusion.
- "Deep Dive into LLM Inference Acceleration" — Anyscale, Mosaic AI, and NVIDIA technical blogs.

---

**Next:** [vLLM_Internals](09_vLLM_Internals.md).
**See also:** [KV_Cache](01_KV_Cache.md), [Batching_and_Scheduling](03_Batching_and_Scheduling.md), [Speculative_Decoding](04_Speculative_Decoding.md), [Production_Architecture](15_Production_Architecture.md), [Disaggregated_Serving_2025](10_Disaggregated_Serving_2025.md).
