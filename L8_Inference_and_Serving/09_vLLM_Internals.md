# vLLM Internals — Engine Architecture, Scheduler, and Block Manager

> **Reviewed 2026-12-27.** Architecture and scheduler examples use v0.35.0–v0.36.0. Historical examples carry explicit versions. **Layer:** L8. **Prerequisites:** [Inference_Frameworks](08_Inference_Frameworks.md), [KV_Cache](01_KV_Cache.md), [Batching_and_Scheduling](03_Batching_and_Scheduling.md). **Hands off to:** [Production_Architecture](15_Production_Architecture.md), [Kubernetes_and_Orchestration](13_Kubernetes_and_Orchestration.md).

---

## 0. Why This Page Exists

Trace the request from the API process to GPU execution and back. Keep three questions in view. How many positions does the scheduler assign to each request? Which physical slots hold their KV entries? What work does the selected kernel perform per position? The [v0.36.0 release](https://github.com/vllm-project/vllm/releases/tag/v0.36.0) adds a useful test of this model because cache precision can now differ between full and sliding-window attention layers.

### Invariants

| Symbol | Meaning | Typical range |
|--------|---------|---------------|
| $B_{\text{tok}}$ | Per-step token budget (`max_num_batched_tokens`) | 2048--8192 |
| $B_{\text{seq}}$ | Maximum concurrent sequences (`max_num_seqs`) | 64--4096 |
| $B_s$ | KV block size in tokens | 16 in the worked examples |
| $M_{\text{KV}}$ | Total KV cache memory pool | 10--85 GB |
| $N_{\text{blk}}$ | Number of physical KV blocks in pool | 5K--40K |
| $n_l$ | Transformer layers | 32--126 |
| $n_{\text{kv}}$ | KV heads per layer | 1--128 |
| $d_h$ | Head dimension | 64--256 |
| $b$ | Bytes per KV element in a uniform layout | 1 (FP8) or 2 (FP16/BF16). For packed K+V, use slot bytes from §5.6. |
| $T_{\text{budget}}$ | Thinking token budget for reasoning models | 0--32768 |

---

## 1. V1 Engine Architecture

### 1.1 Process topology

For the standard multiprocess server, API processes receive and tokenize requests, engine cores own scheduling and KV metadata, and GPU workers run the model and store KV tensors. One engine core manages a data-parallel replica. A coordinator synchronizes data-parallel work where required. [v0.35.0 process diagram and counts](https://docs.vllm.ai/en/v0.35.0/design/arch_overview/)

**Trace the processes.** Suppose tensor parallelism is two and data parallelism is three, with no pipeline split. Three replicas each use two GPUs. With the documented default of one API server per replica, count three API servers, three engine cores, six workers and one data-parallel coordinator, for 13 processes. Check the actual launch mode when budgeting CPU cores.

### 1.2 Component responsibilities

| Component | Process | Responsibilities |
|-----------|---------|-----------------|
| API server | Frontend | HTTP API, tokenization, request processing and output streaming |
| EngineCore | Core | Admission, scheduling, KV block allocation, prefix cache lookup, preemption |
| Worker | Per-GPU | ModelRunner forward pass, KV cache tensors, sampling, custom kernel dispatch |
| ModelRunner | Inside Worker | Layer-by-layer execution, input tensor packing, slot mapping |

### 1.3 Why the split?

Tokenizing and formatting responses can run concurrently with the engine loop. Inside the loop, host scheduling may also overlap GPU execution. For a toy step with 3 ms of CPU work and 12 ms of GPU work, serialized execution takes 15 ms. With full overlap a steady-state step takes 12 ms. A timeline trace can show how much of the 3 ms is actually exposed.

---

## 2. Request Lifecycle — End to End

### 2.1 Arrival

The client sends an OpenAI-compatible request.

```json
{
  "model": "meta-llama/Llama-3.1-70B-Instruct",
  "messages": [{"role": "system", "content": "You are..."}, {"role": "user", "content": "Explain..."}],
  "stream": true,
  "max_tokens": 512,
  "temperature": 0.7
}
```

The client posts this body to `/v1/chat/completions`. The frontend applies the chat template, tokenizes the result and submits token IDs and sampling parameters to the engine core.

### 2.2 Waiting queue

The engine core queues the request. Admission depends on available compute and KV slots. A gateway may have its own limits for queued requests before engine admission.

### 2.3 Admission and prefix cache lookup

On the next scheduling step, the scheduler evaluates admission (Section 3.1). If admitted, the block manager computes block hashes for the prompt's token IDs and checks the prefix cache (Section 5). Matching blocks are shared via reference-count increment; the unmatched suffix becomes the prefill workload.

### 2.4 Prefill

The scheduler allocates a prefill chunk: up to $B_{\text{tok}}$ tokens of the prompt suffix, minus tokens consumed by concurrent decode sequences. For a 4096-token prompt with $B_{\text{tok}} = 2048$ and 32 active decodes: first chunk gets $\min(4096, 2048 - 32) = 2016$ tokens. The remaining 2080 tokens are deferred to subsequent steps.

The scheduler returns its decisions to the executor. The model runner prepares the packed inputs, positions, block tables and slot mappings that its kernels need.

### 2.5 Forward pass and KV write

Each worker's ModelRunner executes the forward pass layer by layer. At each attention layer, the new $K$, $V$ vectors are written into the physical KV cache at the slot locations specified by the slot mapping. The PagedAttention kernel reads existing cached $K$, $V$ through the block table and computes attention output for the new tokens.

### 2.6 Sampling and output

After the final layer, logits are computed ($\text{lm\_head}$ projection). The sampler applies temperature, top-$k$, top-$p$, repetition penalties, and grammar masks per-sequence on GPU. Sampled token IDs are returned to the EngineCore. If the request streams, the frontend pushes the token to the client immediately.

### 2.7 Decode loop

On subsequent steps, the scheduler includes the request in the decode batch (1 token budget per sequence). Each step produces one more token. The request remains in the **running** set until EOS, stop string, or `max_tokens`.

### 2.8 Completion

When the sampler emits EOS or `max_tokens` is reached, the request moves to the **finished** state. Its block table is released: each block's reference count is decremented. Blocks with refcount zero return to the free list (or remain in the prefix cache if they are hash-registered). The final output is streamed to the client.

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
stateDiagram-v2
    [*] --> Waiting : Request arrives
    Waiting --> Running : Scheduler admits<br/>(KV budget + token budget)
    Running --> Running : Decode step<br/>(1 token per step)
    Running --> Waiting : Preempted for recomputation
    Running --> Finished : EOS / max_tokens / stop
    Finished --> [*] : Blocks released<br/>refcount decremented
```

---

## 3. The Scheduler

### 3.1 Per-step decision loop

1. Walk running requests in the scheduling policy's order. Each needs to close a gap between available positions and computed positions, potentially including speculative work. Charge scheduled positions against the step budget and allocate their KV slots.
2. If allocation fails, the scheduler can preempt a running request. It can then retry using released blocks. Under pressure a step may skip new admissions.
3. When allowed to admit work, examine waiting requests. Check cached positions, remaining budget, sequence limits and KV availability. Schedule an eligible suffix or a chunk of it.
4. Send the scheduling decisions to the executor. Update request state as results arrive and release completed requests' block references. [v0.36.0 scheduler](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/core/sched/scheduler.py)

### 3.2 Budget enforcement

For a simple single-cache-group model with private blocks, ordinary one-token decodes and no lookahead, check three constraints. Shared blocks count once in the physical budget, and speculative verification can charge multiple positions.

$$\sum_{\text{prefill chunks}} C_i + |\text{decodes}| \le B_{\text{tok}}$$

$$|\text{running sequences}| \le B_{\text{seq}}$$

$$\sum_{i \in \text{running}} \left\lceil \frac{S_i}{B_s} \right\rceil \le N_{\text{blk}}$$

The token budget ($B_{\text{tok}}$) limits total compute per step. The sequence budget ($B_{\text{seq}}$) caps the batch dimension. The block budget ($N_{\text{blk}}$) limits total KV memory.

### 3.3 Chunked prefill within the scheduler

A request with a prompt longer than the remaining token budget is split across steps. The scheduler tracks how many prompt tokens have been prefilled so far and only schedules the remaining chunk. Between chunks, the request stays in the running set but does not consume decode tokens -- it is purely in the prefill phase.

For example, 32 one-token decode sequences and a 4,096-token budget leave room for at most 4,064 prefill positions. Larger chunks can lengthen a decode step, so measure TPOT at the chosen budget.

### 3.4 A unified token budget

The V1 Python scheduler tracks running and waiting requests. One token accounting rule handles a fresh prompt and a partially completed request. Suppose a 24-token request has 16 computed positions. It needs eight more. If only three positions fit, the new count is 19 and the remaining gap is five. An ordinary decode request with one new position simply has a gap of one. [v0.36.0 scheduling loop](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/core/sched/scheduler.py)

### 3.5 Preemption decisions

Preemption frees a request's references to KV blocks and puts the request back in the queue. Blocks still used by other requests remain occupied. When the preempted request resumes, valid prefix hits can reduce recomputation. CPU offload is a separately configured cache mechanism (§5.5).

### 3.6 Thinking budget

For supported models, `thinking_token_budget` is a per-request sampling parameter. Once the reasoning limit is reached, the implementation forces the configured end-of-reasoning marker. The overall `max_tokens` limit still counts generated tokens. For example, a 1,024-token output cap and 256 reasoning tokens leave at most 768 tokens for everything else, including any additional generated delimiters. Cache planning also includes the input prompt and the answer. [v0.35.0 reasoning output guide](https://docs.vllm.ai/en/v0.35.0/features/reasoning_outputs/)

### 3.7 Speculative tokens and scheduler load

Speculation adds draft work and increases the number of positions that a target forward pass can verify. The scheduler must provide room for the intermediate slots and release unused positions after verification. A versioned example is the vLLM v0.34.0 [batch-size-based policy](https://docs.vllm.ai/en/v0.34.0/features/speculative_decoding/dynamic_speculative_decoding/), which uses a fixed drafter and a configured table to shorten or disable drafts as concurrency rises. Follow the [batch-size trace](04_Speculative_Decoding.md#73-dynamic-speculative-decoding-by-batch-size) and measure decode latency as the batch grows.

---

## 4. The Worker and Model Runner

### 4.1 Worker process

Each Worker is a Python subprocess pinned to one GPU. It holds:

- **Model weights**: loaded at startup, possibly sharded for tensor parallelism.
- **KV cache tensors**: pre-allocated per-layer tensors of shape $(N_{\text{blk}}, 2, B_s, n_{\text{kv}} / \text{TP}, d_h)$.
- **ModelRunner**: the object that orchestrates the forward pass.

The executor dispatches scheduling decisions to the workers. A worker's model runner updates its local batch, builds device inputs and executes the forward pass. The engine core uses the resulting tokens to advance the request. Transport and process boundaries depend on the executor. [v0.35.0 architecture](https://docs.vllm.ai/en/v0.35.0/design/arch_overview/)

### 4.1.1 Model weight loading

At startup, each Worker loads model weights through the following path:

1. **Safetensors scan**: read the model's `model.safetensors.index.json` to determine the weight file layout and tensor metadata.
2. **Shard selection**: under TP, each Worker loads only its shard of each tensor. For column-parallel layers (QKV, gate, up projections), Worker $i$ loads column range $[i \cdot H/\text{TP}, (i+1) \cdot H/\text{TP})$. For row-parallel layers (output, down projections), Worker $i$ loads row range $[i \cdot d/\text{TP}, (i+1) \cdot d/\text{TP})$.
3. **Quantization**: if `--quantization` is set, weights are quantized during loading (e.g., FP16 $\to$ FP8 via absmax per-tensor or per-channel).
4. **GPU transfer**: each weight tensor is moved to GPU via `cudaMemcpy` (PCIe) or direct HBM mapping. Total load time: ~30 seconds for a 70B model from local NVMe, dominated by storage read bandwidth.
5. **Memory accounting**: after all weights are loaded, the remaining GPU memory is computed and the KV cache tensor is allocated to fill the available space (subject to `gpu_memory_utilization`).

### 4.1.2 Attention backend selection

Choose a kernel that supports the GPU architecture, head dimensions, attention pattern, block layout and cache dtype. A paged kernel can follow its own block table, so check the selected backend's contract before assuming a contiguous buffer. For example, v0.36.0 includes native FP8-KV attention on Hopper SM90 via FlashAttention 4. [Release notes](https://github.com/vllm-project/vllm/releases/tag/v0.36.0) · [SM90 implementation](https://github.com/vllm-project/vllm/pull/63139)

### 4.2 ModelRunner forward pass

The following conceptual sketch shows how a worker can use packed inputs and position metadata. Actual operators and fused boundaries depend on the architecture.

| Tensor | Shape | Purpose |
|--------|-------|---------|
| `input_ids` | $(T,)$ | Packed token IDs for all sequences ($T = \sum$ tokens in step) |
| `positions` | $(T,)$ | Position IDs (RoPE input) |
| `block_tables` | $(B, \text{max\_blocks})$ | Per-sequence logical-to-physical block mapping |
| `slot_mapping` | $(T,)$ | Physical KV slot for each token's new K, V |
| `seq_lens` | $(B,)$ | Current cached length per sequence |

At each layer:

1. **RMSNorm** on hidden states.
2. **QKV projection** (column-parallel under TP): $x \to Q, K, V$.
3. **RoPE**: apply rotary positional embeddings to $Q$ and $K$.
4. **KV write**: scatter new $K$, $V$ into the cache at `slot_mapping` locations.
5. **PagedAttention**: attend over cached $K$, $V$ via `block_tables`.
6. **Output projection** (row-parallel under TP, followed by all-reduce).
7. **Residual addition** + **RMSNorm** (post-attention).
8. **MLP** (gate/up projections, SwiGLU activation, down projection; TP all-reduce after down).
9. **Residual addition**.

After the final layer, the **LM head** projects hidden states to logits of shape $(T, V)$ where $V$ is the vocabulary size. For prefill sequences, only the last token's logits are needed (the rest produced KV but do not generate output). The sampler operates on these final logits.

### 4.3 Sampler

A sampling path can include the following operations. The implementation and order depend on the backend and enabled options.

1. Scale logits by temperature: $\ell_i / \tau$.
2. Apply repetition, frequency, and presence penalties by scanning recent token IDs.
3. Apply logit bias (per-token additive adjustments).
4. Apply structured-output mask (xgrammar / Outlines grammar constraints).
5. Top-$k$ filtering: retain only the $k$ highest logits.
6. Top-$p$ (nucleus) filtering: cumulative probability cutoff.
7. Multinomial sample (or argmax for $\tau = 0$).

Ordinary single-token decoding returns one sampled token for each sequence ready to emit a token.

### 4.4 Model runner and compilation

A scheduler can assign 40 tokens to a step without deciding how the GPU executes a normalization or matrix multiplication. The model runner prepares inputs for the selected execution path. Compilation can lower high-level operations into supported kernels, while CUDA graph replay can reduce dispatch work for compatible execution shapes. Check the compiled graph and trace the shape being replayed before attributing a latency change. See §19 for a worked lowering example.

---

## 5. The Block Manager

### 5.1 KVCacheManager

In V1 the scheduler calls `KVCacheManager` to look up computed tokens and reserve slots. A coordinator handles groups of layers with different cache requirements. In the examples below we first assume a uniform block pool and one block table per request. [v0.36.0 cache manager](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/core/kv_cache_manager.py)

### 5.2 Physical vs virtual blocks

The OS analogy helps interpret the block table. The scheduler explicitly reserves blocks.

| OS Virtual Memory | vLLM Block Manager |
|-------------------|-------------------|
| Virtual address space | Logical token positions (0, 1, ..., $S-1$) |
| Physical pages | Physical KV blocks in the pre-allocated tensor |
| Page table | Block table per sequence |
| Page allocation | Reserve slots for scheduled positions |
| Shared memory (`mmap`) | Prefix-shared blocks (refcounted) |
| Backing store | Optional offload for reuse, with a reload cost |

Logical block $j$ of a sequence spans token positions $[j \cdot B_s,\; (j+1) \cdot B_s - 1]$. When a sequence generates a token at position $p$ that falls into a new logical block, the block manager pops a fresh physical block from the free list and appends it to the sequence's block table.

### 5.3 Memory math

For a uniform K/V layout with KV heads evenly sharded over TP ranks, no pipeline split, and no replication, use this logical tensor per layer and GPU for sizing. Actual storage order depends on the backend.

$$\text{cache\_shape} = (N_{\text{blk}},\; 2,\; B_s,\; n_{\text{kv}} / \text{TP},\; d_h)$$

Total memory:

$$M_{\text{KV}} = N_{\text{blk}} \times 2 \times B_s \times \frac{n_{\text{kv}}}{\text{TP}} \times d_h \times b \times n_l$$

A corresponding startup capacity estimate is

$$N_{\text{blk}} = \left\lfloor \frac{M_{\text{GPU}} \times \text{gpu\_mem\_util} - W - M_{\text{act}}}{B_s \times 2 \times (n_{\text{kv}} / \text{TP}) \times d_h \times b \times n_l} \right\rfloor$$

where the per-GPU budget includes weights $W$ and a reserve $M_{\text{act}}$ for activations and other runtime overhead. Use the profiled block count for a real server.

### 5.4 Slot mapping

For each token in the step, the slot mapping determines where in the physical KV cache to write the new $K$ and $V$ vectors. Given token at logical position $p$ in a sequence with block table $T$:

$$\text{logical\_block} = \lfloor p / B_s \rfloor, \quad \text{offset} = p \mod B_s$$
$$\text{physical\_block} = T[\text{logical\_block}]$$
$$\text{slot} = \text{physical\_block} \times B_s + \text{offset}$$

The GPU kernel uses `slot_mapping` as a scatter index: `kv_cache[slot] = new_kv_value`. This is a single integer indirection per token -- negligible cost compared to the $d_h$-dimensional write.

### 5.5 Hybrid KV Cache Management and CPU Offload

The hybrid cache manager handles models whose layers retain different amounts of history. It uses a common GPU block pool and applies allocation policies per layer group. Full attention keeps the full reachable history, while sliding-window attention can recycle blocks that have moved beyond its window. Each group maintains its own mapping. [vLLM v0.21.0 hybrid design](https://docs.vllm.ai/en/v0.21.0/design/hybrid_kv_cache_manager/)

**Worked example.** Take one full-attention layer and one sliding-window layer with equal KV bytes per token. Suppose a block holds 16 tokens, the window spans 32 tokens, and this step ends exactly on a block boundary at token 96. The full layer retains six blocks for tokens 1–96. The local layer retains two for tokens 65–96. That is eight occupied blocks in this simplified snapshot, compared with twelve if both layers retained the full history. A window that straddles block boundaries can need an extra block.

CPU KV offload is a separate feature. In v0.21.0, `--kv-offloading-size 16` configures a 16 GiB CPU offload buffer in total across tensor-parallel ranks. Reusing a stored block entails loading it back for GPU execution. Budget the hot GPU working set and measure reload time alongside the hit rate. [vLLM v0.21.0 serve flags](https://docs.vllm.ai/en/v0.21.0/cli/serve/#-kv-offloading-size)

### 5.6 TurboQuant KV cache backend (v0.21.0)

The `TURBOQUANT` backend stores both vectors in one packed slot per token and KV head. Its logical cache shape is `(num_blocks, block_size, num_kv_heads, slot_size_aligned)`. On write, the engine uses the token's slot mapping to store packed keys and values. The low-bit key path transforms the vector and packs indices into shared Lloyd–Max centroids. The value path packs uniform indices with scale and offset. An FP8-key preset is also available. [vLLM v0.21.0 cache configuration](https://docs.vllm.ai/en/v0.21.0/api/vllm/model_executor/layers/quantization/turboquant/) · [Backend implementation](https://github.com/vllm-project/vllm/blob/v0.21.0/vllm/v1/attention/backends/turboquant_attn.py)

On decode, the backend uses the request's block table to find the packed slots and calls its Triton attention operation. In the low-bit key path, it scores queries and the reconstructed centroids in the rotated basis. The operation unpacks values for accumulation. A fresh prompt can attend to the current batch's raw K/V. A continuation must also read the already packed history. Layers configured to skip quantization have their own native cache allocation. [Backend implementation](https://github.com/vllm-project/vllm/blob/v0.21.0/vllm/v1/attention/backends/turboquant_attn.py)

For `turboquant_4bit_nc` and head width 128, each quantized layer uses 134 bytes per head and position before page-level overhead. Follow the [TurboQuant walkthrough](../L6_Algorithms_and_Models/06_Modern_Quantization_Frontier.md#101-turboquant-for-kv-cache) to derive the size, account for skipped layers and compare the implementation with the original paper.

### 5.7 Precision by layer type in v0.36.0

In a hybrid decoder the full-attention layers keep growing their cache while sliding-window layers eventually stop growing theirs. A mixed recipe allows the two groups to spend different numbers of bits per entry. [v0.36.0 release](https://github.com/vllm-project/vllm/releases/tag/v0.36.0) · [Mixed KV implementation](https://github.com/vllm-project/vllm/pull/69031)

1. Classify the layers. With `--kv-cache-dtype nvfp4_swa_fp8` on a supported backend, the full-attention layers use NVFP4 and the sliding-window layers use FP8.
2. Count positions **per layer**. In a toy decoder with two full layers, six local layers, a 1,024-token window and an 8,192-token context, the full group stores 16,384 token-layer entries. The local group stores 6,144. Assume block boundaries align and each entry holds 1,024 K+V elements.
3. Budget the code payload. All-FP8 requires $(16{,}384+6{,}144)\times1{,}024$ bytes, or 22 MiB. Four-bit codes for the full group reduce its share from 16 MiB to 8 MiB. The local group still consumes 6 MiB, giving 14 MiB total, a 36.4% reduction in code bytes.
4. Add scales, padding, allocator rounding and any unquantized layers when estimating actual capacity. The 14 MiB calculation excludes those bytes. Benchmark quality on both long-range retrieval and local tasks. When splitting prefill and decode, both peers must agree on the per-layer formats.

**Change the context.** At 1,024 tokens, all layers retain equal lengths. The all-FP8 code payload is 8 MiB and the mixed payload is 7 MiB. The same recipe now saves only 12.5%. This difference explains why a single compression factor can mislead a capacity plan.

---

## 6. Automatic Prefix Caching (APC)

### 6.1 Motivation

Production workloads share prompt prefixes across requests: system prompts, few-shot examples, RAG documents, multi-turn conversation history. Without caching, every request reprefills the entire prefix, wasting compute and inflating TTFT. With APC, the block manager reuses KV blocks computed by prior requests for any matching prefix.

### 6.2 Hash chain

Each block is identified by a content hash that encodes both the block's tokens and its position in the prefix:

$$h_j = \text{Hash}(h_{j-1} \;\|\;\; \text{token\_ids}[j \cdot B_s : (j+1) \cdot B_s])$$

with $h_{-1} = 0$ (null seed). The hash chain ensures that identical tokens at different prefix positions produce different hashes (because the parent hash differs), and that two prompts sharing a prefix share the same hash values for the shared blocks.

### 6.3 Copy-on-write sharing

When a new request's prefix hash matches an existing cached block, the block manager does **not** copy the KV data. Instead, it increments the block's reference count and points the new sequence's block table entry at the shared physical block.

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TD
    subgraph "Request A (existing)"
        A0["Block 0<br/>hash: h₀<br/>refcount: 2"]
        A1["Block 1<br/>hash: h₁<br/>refcount: 2"]
        A2["Block 2<br/>(unique)<br/>refcount: 1"]
    end
    subgraph "Request B (new, shares prefix)"
        B0["Block 0<br/>same h₀<br/>refcount: 2"]
        B1["Block 1<br/>same h₁<br/>refcount: 2"]
        B2["Block 3<br/>(unique)<br/>refcount: 1"]
    end

    A0 -.->|"shared physical block #42"| B0
    A1 -.->|"shared physical block #107"| B1

    style A0 fill:#dbeafe,stroke:#1e40af,color:#000
    style B0 fill:#dbeafe,stroke:#1e40af,color:#000
    style A1 fill:#dbeafe,stroke:#1e40af,color:#000
    style B1 fill:#dbeafe,stroke:#1e40af,color:#000
    style A2 fill:#fef3c7,stroke:#92400e,color:#000
    style B2 fill:#fef3c7,stroke:#92400e,color:#000
```

The V1 prefix cache indexes completed blocks. A divergent suffix starts in private writable space. Copy-on-write is a useful analogy for other sharing schemes that allow partial blocks. [v0.35.0 prefix caching design](https://docs.vllm.ai/en/v0.35.0/design/prefix_caching/)

### 6.4 Lookup algorithm

When a new request is admitted:

1. Walk the prompt tokens block-by-block, computing $h_0, h_1, \ldots$.
2. For each $h_j$, probe the hash table:
   - **Hit**: increment `refcount[block_id]`, add `block_id` to the sequence's block table. Move to $h_{j+1}$.
   - **Miss**: stop. All tokens from this position onward must be prefilled. Allocate fresh physical blocks for them and register their hashes as they are computed.
3. The **prefix match length** is $j \cdot B_s$ tokens. The remaining prompt length is $S_{\text{prompt}} - j \cdot B_s$.

### 6.5 Eviction

When a block loses its last active reference it can enter the free queue and remain indexed for reuse. A hit can reclaim it until the allocator repurposes it and evicts the old cached entry. [v0.35.0 cache lifecycle](https://docs.vllm.ai/en/v0.35.0/design/prefix_caching/)

### 6.6 Throughput impact

For a chat application with a 2048-token shared system prompt and 512-token average user message:

- A cold request computes all 2,560 prompt positions.
- A warm request reusing the complete prefix computes 512 new prompt positions.
- The reduction in positions is $(2560-512)/2560=80\%$. The new queries still attend to the cached prefix. Measure TTFT with the actual queueing, lookup and attention costs.

### 6.7 APC integration with the V1 scheduler and block manager

APC in V1 is not a separate subsystem -- it is deeply integrated into the scheduler's admission path and the block manager's allocation path.

**Integration at admission time.** When the scheduler considers admitting a new request from the waiting queue (Section 3.1), the prefix cache lookup happens *before* block allocation:

1. The block manager walks the request's prompt tokens, computing hash chain values $h_0, h_1, \ldots$.
2. For each hash hit, the block manager increments the physical block's refcount and appends the block ID to the request's block table -- **without allocating new blocks**.
3. At the first hash miss, the walk stops. The remaining suffix length determines how many new blocks to allocate.
4. The scheduler now knows the *effective* prefill cost: only the suffix tokens need computation. If the suffix is small enough to fit in the remaining token budget, the request is admitted even if the full prompt would not fit.

The 90% hit rate of a single prompt indicates how many positions are reused. For a fleet, record the number of **distinct** physical blocks, the length of each unmatched suffix, and how much history the new queries attend to. A long, shared prefix can consume few additional cache blocks while generating substantial attention reads.

---

## 7. Executor Backends

### 7.1 Single GPU

The simplest configuration: one EngineCore process, one Worker process. The Worker holds the full model and the full KV block pool. No inter-GPU communication.

### 7.2 Tensor parallelism (TP)

For models too large for one GPU, vLLM uses Megatron-style TP:

- **QKV projections**: column-parallel. Each rank computes $H / \text{TP}$ query heads and its share of KV heads.
- **Output projection**: row-parallel with all-reduce via NCCL.
- **MLP**: gate+up column-parallel; down row-parallel with all-reduce.
- **KV cache**: naturally sharded. Each rank stores $n_{\text{kv}} / \text{TP}$ heads' worth of KV data. Block pool is per-rank.

Tensor-parallel workers coordinate work on the same token batch. Each rank computes its shard, with collectives at architecture-specific synchronization points.

### 7.3 Pipeline parallelism (PP)

Less commonly used for inference (adds pipeline bubbles), but supported. The model is split into $P$ stages, each running on a separate GPU or GPU group. Micro-batches flow through stages sequentially. PP is beneficial when model depth is large enough to amortize the bubble overhead (e.g., 405B models on 8 GPUs).

### 7.4 Configuration mapping

For 8 GPUs, TP=4 and PP=2 assign four ranks to each of two stages. TP=4 and DP=2 instead create two replicas with independent request scheduling. Benchmark throughput and first-token latency at the same offered load. [vLLM architecture](https://docs.vllm.ai/en/v0.35.0/design/arch_overview/)

---

## 8. The PagedAttention Kernel

### 8.1 Decode kernel

At decode time, each sequence contributes one query token. The kernel is launched with one threadblock per (sequence, head) pair. Each threadblock:

1. Loads the query vector $q \in \mathbb{R}^{d_h}$ into registers.
2. Iterates over the sequence's logical blocks, looking up the physical block ID from the block table.
3. For each physical block, loads $K$ and $V$ from the cache tensor.
4. Computes partial attention scores ($q \cdot K$), applies online softmax accumulation.
5. Produces the output vector $o \in \mathbb{R}^{d_h}$.

The block-table indirection adds one integer read per $B_s$ tokens. With $B_s = 16$ and $d_h = 128$, the indirection reads 4 bytes per $16 \times 128 \times 2 = 4096$ bytes of KV data -- an overhead below 0.1%.

### 8.2 Split-K parallelism (v2)

For long sequences where a single threadblock would iterate over many blocks, the v2 kernel splits the KV dimension across multiple threadblocks, each computing a partial attention output. A final reduction kernel combines the partial results. This improves SM utilization for $S > 4096$.

### 8.3 Prefill kernel

Prefill processes multiple query tokens per sequence. vLLM uses FlashAttention-style tiled attention adapted to accept block-table indirection. The query tile is a $C \times d_h$ matrix (where $C$ is the chunk size), and the KV tiles are loaded block-by-block through the block table.

### 8.4 Kernel variants

Treat the preceding examples as algorithm sketches. For an implementation check, record the resolved prefill and decode backends and their actual input layout (§4.1.2).

### 8.5 MLA cache layout and backend choice

DeepSeek-V3 MLA stores a shared latent vector and a decoupled positional-key vector for each token at each layer. That layout follows the model architecture. For 61 layers, a 512-element latent and a 64-element positional key at two bytes each give $61(512+64)\cdot2=70,272$ KV payload bytes per token before allocator overhead. That is the full-layer payload. Determine whether the runtime shards or duplicates it before sizing one GPU. [DeepSeek-V3 MLA description](https://arxiv.org/html/2412.19437#S2.SS1)

In vLLM v0.21.0, backend selection depends on hardware, head layout, cache type, and attention mode. The published matrix lists separate backends for standard attention, dense MLA, and sparse MLA. For instance, the Blackwell table prioritizes `FLASHINFER_MLA` for compatible dense MLA configurations. Record the selected backend when benchmarking and measure prefill and decode under the same cache layout. [vLLM v0.21.0 attention backend matrix](https://docs.vllm.ai/en/v0.21.0/design/attention_backends/)

---

## 9. Disaggregated Serving

Separate prefill and decode pools let the operator tune prompt throughput independently of decode latency. The KV connector must locate the blocks for the prompt and make them readable by the receiving engine. [v0.21.0 disaggregated prefill guide](https://docs.vllm.ai/en/v0.21.0/features/disagg_prefill/) · [DistServe walkthrough](05_Prefill_Decode_Disaggregation.md)

1. The prefill worker produces KV for the prompt. The handoff identifies the request, the matching prefix and the source blocks.
2. The receiver reserves local block IDs and arranges the transfer through the selected connector. For example, logical blocks 0 and 1 can live at source IDs 72 and 9 but occupy destination IDs 3 and 41.
3. The decode worker follows its own block table once the data is ready. A cache-format mismatch can make a seemingly valid transfer unusable. The mixed-dtype change in §5.7 includes a NIXL compatibility check for the sliding-window dtype.

For a toy payload of 20 blocks at 5 MiB each, 100 MiB crossing a measured 25 GiB/s link takes at least 3.91 ms. Add allocation, coordination and queue time to estimate the exposed delay. Compare this cost with the prefill/decode interference avoided.

---

## 10. Cause and Effect: Request Flow

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TD
    ARR["Request arrives<br/>prompt = S tokens"] --> TOK["Tokenize<br/>→ token IDs"]
    TOK --> WAIT["Append to Waiting Queue"]
    WAIT --> ADMIT{"Scheduler:<br/>budget available?"}
    ADMIT -->|No| REJECT["Wait for a future step"]
    ADMIT -->|Yes| PREFIX["Prefix cache lookup<br/>match M blocks"]
    PREFIX --> ALLOC["Allocate blocks<br/>for unmatched suffix"]
    ALLOC --> PREFILL["Prefill chunk<br/>up to B_tok tokens"]
    PREFILL --> KV["Write K,V to cache<br/>via slot_mapping"]
    KV --> LOGITS["Compute logits<br/>lm_head projection"]
    LOGITS --> SAMPLE["Sample token<br/>(temperature, top-p, grammar)"]
    SAMPLE --> FIRST["Stream first token<br/>TTFT measured"]
    FIRST --> DECODE{"More tokens<br/>to generate?"}
    DECODE -->|Yes| STEP["Next step:<br/>1 token budget allocated"]
    STEP --> FWD["Forward pass<br/>(decode path)"]
    FWD --> SAMPLE2["Sample next token"]
    SAMPLE2 --> STREAM["Stream token to client"]
    STREAM --> DECODE
    DECODE -->|No: EOS / max_tokens| FIN["Mark finished"]
    FIN --> FREE["Release blocks<br/>refcount--<br/>free if refcount = 0"]
    FREE --> DONE["Output complete"]

    style REJECT fill:#fecaca,stroke:#991b1b,color:#000
    style FIRST fill:#bbf7d0,stroke:#15803d,color:#000
    style DONE fill:#dbeafe,stroke:#1e40af,color:#000
```

---

## 11. Step-by-Step Scheduling Trace

Suppose 2 running requests each need one decode position on every iteration. An 8,192-token uncached prompt arrives. Assume a 4,096-token step budget, enough KV space and no speculative work. With 16 tokens per block, follow the new request only.

| Step | Decode positions | Prompt positions scheduled | Prompt positions remaining | Prompt blocks touched so far |
|---|---:|---:|---:|---:|
| 1 | 2 | 4,094 | 4,098 | 256 |
| 2 | 2 | 4,094 | 4 | 512 |
| 3 | 2 | 4 | 0 | 512 |

The prompt needs three iterations because the decodes consume four positions over the first two. The last four positions occupy an existing partial block. If both decodes finish before step one, two iterations suffice. Actual chunk alignment and reservations can change the split.

---

## 12. Numbers to Know

| Quantity | Result | Assumptions |
|---|---|---|
| Unused positions in the tail of a sequence | 0–15 | 16-token blocks, at most one incomplete tail |
| FP16 GQA block across 80 layers | 5,242,880 bytes | 16 positions × 2 vectors × 80 layers × 8 heads × 128 elements × 2 bytes |
| Blocks per 4,096 positions | 256 | 16-token blocks |
| Hybrid allocation at token 96 | 8 blocks | 6 full-attention blocks and 2 local blocks in §5.5 |
| `turboquant_4bit_nc` at width 128 | 134 B per K+V slot | v0.21.0 layout in §5.6 |
| Matching FP16 K+V slot | 512 B | 2 vectors × 128 elements × 2 bytes |
| DeepSeek-V3 BF16 MLA payload | 70,272 bytes/token | 61 layers including the positional key (§8.5) |

---

## 13. Worked Problems

### Problem 1: Block Pool Capacity

**Q.** A toy 70B GQA model has 80 layers, eight KV heads and width 128. Assume 70 GB of FP8 weights and 5 GB of total non-KV overhead on an 80 GB GPU. Use all remaining capacity for KV. With 16-token blocks and FP16 KV, how many concurrent 4,096-token contexts fit?

**A:**

KV budget: $80 - 70 - 5 = 5$ GB.

Per-block bytes: $16 \times 2 \times 80 \times 8 \times 128 \times 2 = 5{,}242{,}880$ B $\approx 5.24$ MB.

Total blocks: $\lfloor 5 \times 10^9 / 5{,}242{,}880 \rfloor = 953$ blocks.

Blocks per 4K sequence: $\lceil 4096 / 16 \rceil = 256$ blocks.

Concurrent sequences: $\lfloor 953 / 256 \rfloor = 3$ sequences.

With FP8 KV and the same overhead assumption, the per-block cost halves to 2,621,440 bytes. This yields 1,907 blocks and seven concurrent 4,096-token contexts before generation headroom.

### Problem 2: Prefill Budget Allocation

**Q:** The server runs with $B_{\text{tok}} = 4096$ and currently has 48 decode sequences. A new request arrives with prompt length 6000 tokens. No prefix cache hit. How many chunks is the prefill split into? How many steps before the first token?

**A:**

Step 1: decode budget = 48 tokens. Prefill budget = $4096 - 48 = 4048$. Chunk 1 = 4048 tokens. Remaining: $6000 - 4048 = 1952$ tokens.

Step 2 has the same 48 one-token decodes. The new request is still prefilling, so it consumes only the remaining 1,952 prompt positions. That makes 2,000 positions for this step.

TTFT includes queue delay, both iterations and output overhead. If each iteration takes an illustrative 45 ms, the two iterations contribute 90 ms.

### Problem 3: Prefix Caching Hit Rate

**Q:** A chat service has a 1024-token system prompt shared by all users. Average user message is 256 tokens. Block size $B_s = 16$. What fraction of prompt blocks are served from cache for the second and subsequent requests?

**A:**

System prompt: 1024 tokens = 64 blocks. User message: 256 tokens = 16 blocks. Total: 80 blocks.

With a cached system prompt and a new user message, the first 64 blocks match exactly. Block 65 starts at the first user token because the system prompt ends on a block boundary.

Hit rate: $64 / 80 = 80\%$ of blocks served from cache.

Prefill work reduction: only 256 tokens (the user message) need prefilling, vs 1280 without caching. Savings: $(1280 - 256) / 1280 = 80\%$.

### Problem 4: Preemption Cost Analysis

**Q:** The block pool is full. A high-priority request (prompt = 4096 tokens) arrives. Two candidates for preemption: Sequence A (generated 200 tokens, 0 prefix cache hits, total context = 8192), Sequence B (generated 10 tokens, 75% prefix cache hit, total context = 1024). Block size = 16. Which should be preempted and why?

**A:**

For this planning exercise assume a full prompt reservation for the new request and private candidate blocks. A occupies 512 blocks and B occupies 64. The new request needs 256 blocks, so only A can free enough in a single preemption. If the scheduler can admit a 512-token chunk instead, it needs only 32 blocks. B would free enough, and if 75% of its context remains reusable, it needs 256 recomputed tokens upon resumption. Actual victim choice depends on the scheduling policy and shared references.

### Problem 5: TP Memory Math

**Q:** Llama-3-70B ($n_l=80$, $n_{\text{kv}}=8$, $d_h=128$, FP16 weights = 140 GB) is served on 4x H100 with TP=4. How much memory per GPU is available for KV cache with `gpu_memory_utilization=0.9`?

**A:**

Per GPU: 80 GB HBM. Weight shard: $140 / 4 = 35$ GB. Activation overhead: ~3 GB per GPU.

Usable per GPU: $80 \times 0.9 = 72$ GB. KV budget per GPU: $72 - 35 - 3 = 34$ GB.

Per-block cost per GPU (TP=4, so $n_{\text{kv}} / 4 = 2$ heads per rank):
$16 \times 2 \times 80 \times 2 \times 128 \times 2 = 1{,}310{,}720$ B $\approx 1.31$ MB per block per rank.

Blocks per GPU equal the floor of 34,000,000,000 / 1,310,720, giving 25,939. Each logical block spans all four ranks, so the group has 25,939 logical blocks. At 256 blocks per sequence this supports 101 full 4,096-token contexts before generation headroom.

---

## 14. Source Map

Start with the [v0.36.0 scheduler](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/core/sched/scheduler.py) for the token budget and the [v0.36.0 KV cache manager](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/core/kv_cache_manager.py) for prefix lookup and slot allocation. Follow the [V1 architecture diagram](https://docs.vllm.ai/en/v0.35.0/design/arch_overview/) to distinguish decisions made in the engine core from computation on the worker.

---

## 15. Performance Tuning Knobs

| Setting | What it controls |
|---|---|
| `--max-num-batched-tokens` | Aggregate step budget, including prefill chunks |
| `--max-num-seqs` | Maximum sequences in an iteration |
| `--gpu-memory-utilization` | Per-instance GPU memory budget, including weights and runtime allocations |
| `--block-size` | Tokens per KV block where supported |
| `--kv-cache-dtype` | Cache layout and precision, including the mixed recipe in §5.7 |
| `--kv-transfer-config` | Connector and role for transfers between engines |
| `thinking_token_budget` | Per-request sampling control for supported reasoning formats (§3.6) |
| `--kv-offloading-size` | Host buffer size in GiB, summed across TP ranks in the §5.5 example |

Check the installed version's help and startup configuration for resolved defaults. [vLLM serve reference](https://docs.vllm.ai/en/v0.35.0/cli/serve/)

**Tuning heuristic.** Replay a fixed workload while varying batch-token and sequence limits. Measure TTFT, TPOT, and cache preemption together. If adding CPU offload for reusable blocks, include CPU-to-GPU reload latency in the measurements.

---

## 15B. Speculative Decoding Integration

Speculative decoding gives the target model several candidate positions to check in one forward pass. The scheduler must reserve enough token and cache capacity for the verification step. Committed output length depends on how many drafts the verifier accepts.

1. Let the proposed token have draft probability $q=0.6$ and target probability $p=0.3$. In ordinary speculative sampling, accept it with probability $\min(1,p/q)=0.5$. A uniform draw of 0.4 accepts it.
2. A draw of 0.8 instead rejects it. Sample a correction from the normalized positive part of $p-q$ over the vocabulary. Discard later proposals conditioned on the rejected token.
3. Only the accepted prefix of candidate state can be used by subsequent steps. Rejected slots become reusable. A partly filled physical block may still contain committed state, so reclaiming a slot need not free the entire block.

Follow the [full probability calculation](04_Speculative_Decoding.md#2-vanilla-speculative-decoding).

---

## 16. Benchmarking Changes to the Scheduler

Replay identical request arrivals with the same model, input and output lengths, hardware, precision and SLO. Record the fraction of requests meeting both latency targets alongside raw throughput. Isolate one change at a time, including cache warmth and whether asynchronous scheduling is enabled. [Worked replay](08_Inference_Frameworks.md#15-performance-comparison)

## 17. KV Transfer for Disaggregated Prefill

Use the block trace in §9. Measure how long each request waits between the last prefill computation and its first usable decode step. Record both the transferred payload and the time exposed on the critical path.

---

## 18. Common Failure Modes

| Symptom | Root cause | Fix |
|---------|-----------|-----|
| `CUDA OOM during init` | `gpu_memory_utilization` too high for model + activations | Reduce to 0.85 or quantize weights |
| Requests stuck (never stream) | Stop tokens or grammar deadlock in sampler | Check structured-output grammar; test with `temperature > 0` |
| TPOT spikes correlate with long-prompt arrivals | Chunked prefill not aggressive enough | Lower `max_num_batched_tokens` |
| Prefix cache hit rate near zero | Prompt prefixes vary (e.g., dynamic system prompts, different tokenizers) | Fix shared prefix length; verify tokenizer consistency |
| Workers hung on NCCL | NCCL timeout or GPU link failure | Set `NCCL_DEBUG=INFO`; increase `NCCL_TIMEOUT_MS` |
| Long idle gaps between kernels | Host scheduling, input preparation or synchronization | Trace the scheduler and worker under the same load |
| Frequent preemption under load | KV pool too small for offered concurrency | Quantize weights to free HBM; reduce `max_num_seqs`; add GPUs |

---

## 19. vLLM Intermediate Representation

A model layer describes the operation it needs. A kernel implementation decides how to execute it on a particular device. vLLM IR represents operations such as RMS normalization in a PyTorch FX graph until the compiler can choose an implementation. [v0.35.0 IR design](https://docs.vllm.ai/en/v0.35.0/design/vllm_ir/)

1. A model asks for RMS normalization. For the toy vector $(3,4)$ with unit gains and zero epsilon, the root mean square is $\sqrt{(9+16)/2}=\sqrt{12.5}$. The normalized result is approximately $(0.849,1.131)$.
2. A compiler pass can recognize the normalization followed by quantization. A supported fused implementation can avoid a separate write and reread of the normalized vector.
3. Lower the IR operation to the selected implementation. Test the numerical output against the reference at the expected precision and profile whether intermediate traffic actually falls. For 4,096 BF16 values, avoiding one materialized round trip would remove 16 KiB of logical writes plus reads.

---

## 20. References

1. Kwon, W. et al. (2023). "Efficient Memory Management for Large Language Model Serving with PagedAttention." *SOSP 2023*.
2. vLLM Project. "vLLM: Easy, Fast, and Cheap LLM Serving." [GitHub](https://github.com/vllm-project/vllm).
3. [vLLM v0.36.0 release notes](https://github.com/vllm-project/vllm/releases/tag/v0.36.0) · [v0.35.0 V1 overview](https://docs.vllm.ai/en/v0.35.0/design/arch_overview/).
4. Yu, G.I. et al. (2022). "Orca: A Distributed Serving System for Transformer-Based Generative Models." *OSDI 2022*.
5. Zheng, L. et al. (2024). "SGLang: Efficient Execution of Structured Language Model Programs." *NeurIPS 2024*.
6. Holmes, C. et al. (2024). "Sarathi-Serve: Taming Compute-Utilization and Memory-Bottlenecks in LLM Serving." *OSDI 2024*.
7. Dao, T. (2023). "FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning." *ICLR 2024*.
8. DeepSeek-AI (2024). "DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model." *arXiv:2405.04434*.
9. Mooncake (2024). "Mooncake: A Serverless Architecture for LLM Serving." [GitHub](https://github.com/kvcache-ai/mooncake).
10. NVIDIA (2025). "NIXL: NVIDIA Inference Exchange Layer." [Developer Documentation](https://developer.nvidia.com/nixl).

---

## 21. Stack Links

**Up (deeper):**
- [KV_Cache](01_KV_Cache.md) -- PagedAttention memory layout, block math, prefix caching derivations
- [Batching_and_Scheduling](03_Batching_and_Scheduling.md) -- continuous batching theory, chunked prefill, preemption policies
- [FlashAttention_Deep_Dive](../L5_Kernels_and_Programming/05_FlashAttention_Deep_Dive.md) -- tiled attention kernel consumed by the PagedAttention dispatch
- [Parallelism_Strategies](../L7_Training_Stack/01_Parallelism_Strategies.md) -- Megatron-style TP pattern used by the executor

**Down (higher level):**
- [Production_Architecture](15_Production_Architecture.md) -- capacity planning, SLO targets, deployment topology
- [Kubernetes_and_Orchestration](13_Kubernetes_and_Orchestration.md) -- GPU operator, pod placement, autoscaling

**Lateral:**
- [Inference_Frameworks](08_Inference_Frameworks.md) -- vLLM vs SGLang vs TRT-LLM feature comparison
- [Speculative_Decoding](04_Speculative_Decoding.md) -- draft-then-verify integrated into the vLLM step loop
- [Prefill_Decode_Disaggregation](05_Prefill_Decode_Disaggregation.md) -- splitting the engine across prefill and decode GPU pools, NIXL and Mooncake connectors
