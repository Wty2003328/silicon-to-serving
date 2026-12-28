# Inference Frameworks — vLLM, SGLang, TensorRT-LLM, and Beyond
> **Layer:** L8. **Prerequisites:** [Batching_and_Scheduling](03_Batching_and_Scheduling.md), [KV_Cache](01_KV_Cache.md), [Speculative_Decoding](04_Speculative_Decoding.md). **Hands off to:** [vLLM_Internals](09_vLLM_Internals.md), [Production_Architecture](15_Production_Architecture.md). **Release review** 2026-12-27.

---

## 1. Why Frameworks Matter

A trained LLM is a directory of safetensors on disk. Turning it into a service that handles thousands of concurrent requests at predictable latency requires an **inference framework** — software that orchestrates tokenization, scheduling, KV cache management, parallel execution, sampling, and streaming. The framework is where every systems concept from L0 through L7 converges into running code.

The choice of framework affects:

- **Throughput** — tokens per second per GPU, driven by batching efficiency and kernel quality.
- **Latency** — TTFT and TPOT distributions, driven by scheduling policy and prefill strategy.
- **Model coverage** — which architectures, quantization formats, and multimodal encoders work out of the box.
- **Operational complexity** — build pipelines, deployment models, observability hooks.
- **Vendor lock-in** — NVIDIA-only vs. cross-vendor, open-source vs. proprietary kernels.

An engine executes the model. A router assigns requests to engine replicas, and a deployment platform manages the fleet. Each may have its own release cycle. For example, Dynamo 1.8.0 lists vLLM 0.35.0, SGLang 1.0.0 and TensorRT-LLM 1.4.0rc5 as its backend versions. An engine feature from a later upstream tag needs a separate check against the running image. [Dynamo 1.8.0 release](https://github.com/ai-dynamo/dynamo/releases/tag/v1.8.0)

### Release snapshot for 2026-12-27

| Upstream release | What to trace in this chapter |
|---|---|
| [vLLM 0.36.0](https://github.com/vllm-project/vllm/releases/tag/v0.36.0) | How different cache formats change the cost of retaining history in §4 |
| [SGLang 1.0.1](https://github.com/sgl-project/sglang/releases/tag/v1.0.1) | What happens to hidden states and KV entries when layers run repeatedly in §5 |
| [TensorRT-LLM 1.3.0](https://github.com/NVIDIA/TensorRT-LLM/releases/tag/v1.3.0) | How to select the deployment artifact in §6. [1.4.0rc8](https://github.com/NVIDIA/TensorRT-LLM/releases/tag/v1.4.0rc8) is a release candidate. |
| [Dynamo 1.8.0](https://github.com/ai-dynamo/dynamo/releases/tag/v1.8.0) | How a host-side prefix can affect worker selection in §7 |
| [llm-d 1.1.0](https://github.com/llm-d/llm-d/releases/tag/v1.1.0) | How to bound queues at the router in §8 |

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
| Frontend | Request parsing, streaming and API compatibility | HTTP or gRPC server, possibly a gateway in front of it |
| Tokenizer | Prompt $\to$ token IDs; detokenize output bytes | Match the model tokenizer, special tokens and chat template |
| Scheduler | Admission control, continuous batching, chunked prefill, preemption, prefix-cache lookup | Python engine schedulers in the tagged examples in §13.2 |
| KV Cache Manager | Block allocation, prefix sharing, eviction, swap | Hash-chain prefix cache (vLLM), radix index (SGLang), paged KV reuse (TensorRT-LLM) |
| Model Runner | Forward pass and parallel dispatch | Runtime-selected accelerator kernels and graph optimizations |
| Custom Kernels | FlashAttention, quantized GEMM, paged attention, sampler | Device-specific kernels selected for supported layouts and precision |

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

The scheduling loop can overlap with model execution. To measure its contribution, trace the gap between GPU work from consecutive iterations, then check how much host work lies in the gap.

---

## 4. vLLM

### 4.1 Overview

vLLM began with PagedAttention, which lets a request address its KV cache in logical token blocks. We follow the V1 scheduling model here. The older code excerpts carry their own version labels.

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

The V1 engine core runs the scheduler and coordinates model execution. The scheduler decides which requests get tokens and cache blocks this step. The executor sends that batch to the model runner. [vLLM v0.21.0 scheduler source](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/core/sched/scheduler.py)

### 4.3 Key Features

- **PagedAttention** — block-based KV cache with per-sequence block tables. The original implementation; every other framework adopted the paging concept.
- **Hash-based prefix caching** — each block hashed by `(parent_hash, token_ids)`. Shared via refcounting. Effective for system prompts and multi-turn chat.
- **Chunked prefill** — split a long prompt across iterations as the shared token budget permits.
- **Speculative decoding** — verify multiple draft positions per target forward pass, subject to the selected model, method and backend.
- **Quantization** — choose weight and KV formats separately. A low-bit weight checkpoint can still use a high-precision cache.
- **Parallelism** — TP, PP, EP, and combinations. TP is the most common; PP used for models exceeding single-node memory. EP for MoE models.
- **Multi-LoRA** — fused batched LoRA kernels (Punica/S-LoRA). Each request specifies an adapter; the matmul kernel routes rows by LoRA ID.
- **Structured output** — via Outlines and xgrammar backends. JSON schema, regex, context-free grammar.
- **Multimodal** — major VLMs (LLaVA, Qwen-VL, InternVL, Pixtral) supported with image/audio encoders pipelined through the same KV cache.

### 4.3.1 Choose precision by attention pattern

A full-attention layer retains the entire sequence. A local layer can recycle older positions beyond its sliding window. At long context the full layers can therefore dominate memory even when there are fewer of them. vLLM 0.36.0 includes a mixed recipe that uses NVFP4 for full attention and FP8 for the sliding-window layers. Work out the payload, metadata, and quality trade-off in [vLLM internals §5.7](09_vLLM_Internals.md#57-precision-by-layer-type-in-v0360). [Release notes](https://github.com/vllm-project/vllm/releases/tag/v0.36.0)

CPU offload moves KV between memory tiers. Cache precision changes the bytes in each retained entry. Either choice can change which backend can read the cache. See [hybrid management and offload](09_vLLM_Internals.md#55-hybrid-kv-cache-management-and-cpu-offload) and the [v0.21.0 TurboQuant format example](09_vLLM_Internals.md#56-turboquant-kv-cache-backend-v0210).

### 4.4 Performance Characteristics

Use a repeatable traffic replay to find where batching, backend choice, and cache policy limit the request rate. For example, measure prefix-cache hits on identical cold and warm traces before attributing a TTFT change to reuse.

### 4.5 When to Choose vLLM

- General-purpose production serving where model coverage matters.
- Teams that need to test a new model on a supported backend and hardware combination.
- RAG and chat workloads where prefix caching is critical.
- Multi-tenant serving with diverse model/LoRA/quantization requirements.
- Any deployment that needs open-source, auditable, modifiable engine code.

---

## 5. SGLang

### 5.1 Overview

SGLang introduced RadixAttention for sharing computation across prompts. The cache example follows the original idea. Section 5.4 follows the inference-time layer loop in SGLang 1.0.1.

### 5.2 Architecture

The SGLang v1.0.1 model engine schedules batches in Python. The scheduler and model runner coordinate token and KV allocation before launching GPU computation. An optional gateway can handle traffic between clients and engine replicas. [Engine scheduler](https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/managers/scheduler.py)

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

### 5.4 Training-free layer loops in SGLang 1.0.1

Can a frozen model spend extra compute on the same token? With `--training-free-loop`, a supported decoder can revisit a window of layers while sharing their weights. In block mode, let $g$ denote the computation of that entire window. A normal pass gives $g(x_0)$. A loop takes $K$ smaller steps toward each updated output and can mix the result with the normal pass. [Training-Free Looped Transformers, Algorithm 3](https://arxiv.org/html/2605.23872) · [Tagged implementation](https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/layers/utils/training_free_loop.py)

1. Save the incoming hidden state $x_0$. For a scalar toy window let $x_0=2$, $g(x)=2x$, $K=2$ and anchor weight $\beta=0.5$. The ordinary output is 4.
2. Update $x$ using $F(x)=x+(g(x)-x)/K$. The first step gives $F(2)=3$ and the second gives $F(3)=4.5$.
3. Return $\beta g(x_0)+(1-\beta)F^K(x_0)=4.25$. Here $F^K$ means repeated application. With $K=1$ the expression reduces to the original pass.
4. Each iteration writes the current token's K and V to the same slots. The tagged default, `last_iteration`, keeps the final iteration's writes. The `first` or `last` policies spend an additional pass recomputing which KV to keep from the window input or output, respectively.

For a four-layer window with two iterations, count eight layer evaluations under `last_iteration`, or twelve with the extra cache pass. Measure the impact on quality, generated length and per-token latency together. Whether the window repeats during decode also depends on `decode_mode`.

### 5.5 Performance Characteristics

RadixAttention can reduce fresh prefill for a shared prefix. Compare a repeated-turn trace with a low-reuse trace at the same offered rate. Record reused prefix tokens and tail latency for both.

### 5.6 When to Choose SGLang

- Chat and agentic workloads with heavy prompt reuse and branching.
- Applications requiring structured output (JSON API servers, tool-use pipelines).
- Experiments with supported inference-time layer loops where the extra computation can be evaluated against task quality.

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

Dynamo manages request routing and worker pools. Version 1.8.0 supports running its sidecar alongside vLLM, SGLang and TensorRT-LLM while retaining the engine's own launch command. Triton Inference Server also has an HTTP/gRPC integration. The deployments below illustrate separate prefill and decode pools. [Dynamo 1.8.0 sidecar and backend notes](https://github.com/ai-dynamo/dynamo/releases/tag/v1.8.0)

### 7.2 Architecture

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
graph TD
    subgraph "Example Dynamo deployment"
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
- **Prefix-aware routing** — weigh reuse against worker load, as in §7.3.
- **Disaggregated prefill-decode** — prefill and decode pools sized independently, scaled to their respective bottlenecks.
- **Autoscaling hooks** — integrates with Kubernetes HPA and NVIDIA NIM operators.

### 7.3 What is a prefix in CPU memory worth?

If the router can see only GPU-resident blocks, it can miss a useful prefix that was evicted to host memory. Dynamo 1.8.0 lets its two-tier policy score both device and host coverage. The host weight discounts the cost of moving KV back to the GPU. [Dynamo 1.8.0](https://github.com/ai-dynamo/dynamo/releases/tag/v1.8.0) · [Two-tier selection change](https://github.com/ai-dynamo/dynamo/pull/15689)

1. Consider a 12-block prefix and two workers passing the load checks. Worker A holds seven matching blocks on GPU. Worker B holds four on GPU and six additional matching blocks in host memory.
2. Score the overlap as $D+wH$, with $D$ and $H$ the respective matching block counts. At the default host weight $w=0.75$, A scores 7 and B scores 8.5. For an illustrative strict threshold of 50%, both clear 6 and B leads on cache affinity.
3. If host transfers become expensive and the configured weight drops to 0.25, B scores only 5.5. A now wins. At $w=0.5$ the affinity scores tie, making the policy's load tie-break relevant.

These scores are weighted block counts. To tune the weight, compare actual queue delay, host reload time and avoided prefill time for the same trace.

### 7.4 When to Choose Dynamo

- Multi-node deployments exceeding the capacity of a single engine instance.
- Disaggregated serving where prefill and decode scale independently.
- Teams that want to retain the launch interface of an existing engine and integrate a routing sidecar.
- Deployments on NVL72 racks that can benefit from Grove's topology-aware scheduling.
- Production deployments needing vendor-supported orchestration with SLA-driven autoscaling.
- Any deployment that wants to mix-and-match SGLang, TRT-LLM, and vLLM backends in the same cluster.

---

## 8. llm-d

### 8.1 Overview

llm-d provides Kubernetes-based inference serving. Its endpoint picker selects a worker for a request. The cluster scheduler separately places the worker pods. The v1.1.0 release describes gRPC integration with vLLM and SGLang and separate roles for routing, coordinating, and forwarding split requests. [llm-d 1.1.0](https://github.com/llm-d/llm-d/releases/tag/v1.1.0)

### 8.2 Bound the queue by count and bytes

A count limit controls queue length while a byte limit controls memory held by large requests. In 1.1.0 the router can impose both per flow. For a toy flow with an eight-request limit and a 4 MiB cap, six queued requests at 600 KiB each occupy 3,600 KiB. The next 600 KiB request would take the total to 4,200 KiB, above 4,096 KiB. The count still fits, but the byte cap rejects it. Check the response's `Retry-After` guidance for capacity rejections. Weighted fair share and cache-aware admission plugins have separate Alpha status in this release. [Routing changes](https://github.com/llm-d/llm-d/releases/tag/v1.1.0)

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

> The Hugging Face repository was archived on March 21, 2026. The following description covers historical TGI deployments. [TGI archive](https://github.com/huggingface/text-generation-inference)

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

Record a versioned compatibility decision for each combination of checkpoint and deployment. The following cases give concrete tests for the tags in §1.

| Decision | Evidence to check | Failure to look for |
|---|---|---|
| Can this model mix KV precision in vLLM? | Layer types, cache recipe and resolved attention backend (§4.3.1) | A layer type or a transfer peer uses a different layout |
| Can this SGLang model run extra layer iterations? | Supported decoder architecture, loop window, and KV strategy (§5.4) | A change in quality, cache state or token latency offsets the benefit |
| Can the artifact start in TensorRT-LLM? | Match the input checkpoint to the release-specific backend (§6.4) | A legacy command expects an engine file |
| Does Dynamo benefit from host cache hits? | Router overlap, queue time, and reload latency (§7.3) | Transferring blocks takes longer than recomputing them |
| Can a tenant keep queue memory bounded? | llm-d flow count and bytes (§8.2) | Large requests exhaust byte capacity before the count limit |

---

## 13. Deep Dive: SGLang vs vLLM Architecture Comparison

Compare the engines at the cache index, scheduler, and attention backend. Each component affects a different part of request latency.

### 13.1 RadixAttention vs PagedAttention prefix caching

RadixAttention organizes token runs as tree edges. vLLM's automatic prefix cache hashes completed KV blocks with their parent hashes, so a later block matches only in the right sequence context. Both can cache different continuations of the same shared history. [vLLM v0.21.0 prefix caching design](https://docs.vllm.ai/en/v0.21.0/design/prefix_caching/) · [SGLang paper §5.1](https://arxiv.org/html/2312.07104)

**Worked boundary case.** Requests A and B share the first 100 tokens, then diverge. After caching A, a 16-token hash-block cache reuses six full blocks, for 96 tokens of B. A toy token-granular radix index reuses 100. For a 17-token shared prefix the counts are 16 and 17. Real reuse depends on the engine's page alignment and valid cache namespace. Compare measured hits with the configured granularity before attributing a TTFT gap to the index.

### 13.2 Scheduler implementation

Both engines have Python scheduler implementations at the versions examined here. A scheduler cycle decides which requests receive token slots, allocates their cache space, and returns a batch for execution. For example, four decode requests each taking one token use four slots in a toy eight-token budget. The scheduler can spend the other four on a prefill chunk if cache capacity and policy allow. Measure host scheduling time separately from GPU execution time to locate the bottleneck. [vLLM v0.36.0 scheduler](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/core/sched/scheduler.py) · [SGLang v1.0.1 scheduler](https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/managers/scheduler.py)

### 13.3 Attention kernel choice

Identify the actual backend on the deployment under test. For example, vLLM 0.36.0 adds an SM90 path for native FP8-KV attention through FlashAttention 4. A kernel designed around Blackwell optimizations can have a separate Hopper path. Record the GPU architecture, selected kernel, KV dtype, sequence lengths and mask when comparing engines. [vLLM 0.36.0](https://github.com/vllm-project/vllm/releases/tag/v0.36.0) · [SM90 change](https://github.com/vllm-project/vllm/pull/63139)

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
| Broad model coverage | vLLM v0.36.0 | Verify the checkpoint, cache recipe and attention backend against a fixed trace |
| NVIDIA-specific kernel paths | TRT-LLM v1.3 | Replay the workload with the same model, precision, and serving SLO |
| Chat and agentic workloads with prompt reuse | SGLang v1.0.1 | Measure repeat-prefix reuse at the selected page size |

### 16.2 Multi-Node Disaggregated Serving

| Stack | When |
|-------|------|
| NVIDIA Dynamo 1.8.0 | Sidecar integration, independent worker pools or a route based on CPU and GPU prefix overlap |
| llm-d 1.1.0 | Kubernetes endpoint selection, bounded per-flow queues and disaggregated serving |
| SGLang disaggregated mode | Chat/agentic workloads with heavy prefix sharing at cluster scale |

### 16.3 Edge, CPU, and Heterogeneous

| Framework | When |
|-----------|------|
| BitNet / bitnet.cpp | CPU-only, edge, power-constrained; 1-bit models acceptable for quality |
| llama.cpp | CPU-only, Apple Silicon, local development, GGUF quantized models |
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

This diagram groups the frontend and scheduler logically. They can run as separate processes, as in the [vLLM V1 topology](09_vLLM_Internals.md#11-process-topology).

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TB
    Engine["Control path (scheduler + frontend)"]:::engine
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

Dynamo 1.8.0 supports separate image-encoder workers for TensorRT-LLM. Compare a shared prefill/decode pool with an independent pool for each of the three stages. Include the embedding transfers and KV handoff in TTFT. [Dynamo multimodal release notes](https://github.com/ai-dynamo/dynamo/releases/tag/v1.8.0)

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
| Chunked-prefill chunk size | remaining token budget, subject to scheduler policy | interleaves long prompts with decode |
| Operating point | matched workload, quality and latency bounds | see the worked replay in §15 |
| Engine anatomy | scheduler + block manager + model runner + workers | the shape every framework shares |

---

## 22. Further Reading

- Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention" (SOSP 2023) — the vLLM paper.
- Zheng et al., "SGLang: Efficient Execution of Structured Language Model Programs" (NeurIPS 2024) — RadixAttention and the SGLang engine.
- [TensorRT-LLM v1.3.0 migration guide](https://nvidia.github.io/TensorRT-LLM/1.3.0/legacy/tensorrt-backend-removal.html).
- [NVIDIA Dynamo v1.8.0 release](https://github.com/ai-dynamo/dynamo/releases/tag/v1.8.0).
- [llm-d v1.1.0 release](https://github.com/llm-d/llm-d/releases/tag/v1.1.0).
- BitNet / bitnet.cpp (Microsoft) — 1-bit LLM inference framework, CPU and GPU kernels.
- [vLLM v0.36.0 release](https://github.com/vllm-project/vllm/releases/tag/v0.36.0).
- [SGLang v1.0.1 release](https://github.com/sgl-project/sglang/releases/tag/v1.0.1).
- "Deep Dive into LLM Inference Acceleration" — Anyscale, Mosaic AI, and NVIDIA technical blogs.

---

**Next:** [vLLM_Internals](09_vLLM_Internals.md).
**See also:** [KV_Cache](01_KV_Cache.md), [Batching_and_Scheduling](03_Batching_and_Scheduling.md), [Speculative_Decoding](04_Speculative_Decoding.md), [Production_Architecture](15_Production_Architecture.md), [Disaggregated_Serving_2025](10_Disaggregated_Serving_2025.md).
