# Common Interview Questions

A consolidated bank of the most frequently asked AI infrastructure interview questions, organized by topic, with crisp model answers. Use this as a final cram sheet — the deeper context lives in the linked pages.

**Categories:**
1. GPU Architecture & Memory
2. CUDA / Kernels
3. Attention & Transformers
4. KV Cache
5. Batching, Scheduling, Disaggregation
6. Quantization
7. Distributed Training
8. Inference Frameworks
9. Networking & Collectives
10. Observability & Reliability
11. Big-Picture / Behavioral

---

## 1. GPU Architecture & Memory

**Q: Why is decode bandwidth-bound and prefill compute-bound?**
A: A dense layer with width `d` uses roughly `d²` multiply-adds for a square projection. With one FP16 token it reads about two bytes per weight for two FLOPs, or roughly one FLOP/byte before KV reads. Prefill or a larger batch can reuse weights across many tokens. Compare the resulting arithmetic intensity with the roofline for the actual hardware and precision.

**Q: What is "arithmetic intensity" and what is the ridge point on an H100?**
A: Arithmetic intensity (AI) is the ratio of FLOPs to bytes transferred for a kernel:

$$\text{AI} = \frac{\text{FLOPs}}{\text{Bytes}}$$

The ridge point is where peak compute equals peak bandwidth:

$$\text{Ridge} = \frac{\text{Peak FLOPS}}{\text{Peak BW}} = \frac{989\;\text{TFLOPS}}{3.35\;\text{TB/s}} \approx 295\;\text{FLOP/B}$$

Below the ridge, the kernel is memory-bound (bandwidth is the bottleneck). Above, it is compute-bound (ALUs are the bottleneck). For H100 SXM with FP16 tensor cores, the ridge is ~295. For FP8 (1979 TFLOPS), it doubles to ~590, making even more kernels memory-bound.

**Q: Compare HBM3 to HBM3e to GDDR.**
A: HBM stacks DRAM dies vertically with a wide interface (1024-bit), giving very high BW (TB/s class). HBM3e is a refresh with higher per-pin rates (DGX B200: 180 GB per GPU at 8 TB/s). GDDR (gaming GPUs) is cheaper but ~10x lower BW per chip. Comparison:

| Memory | Bandwidth | Capacity (typical) | Use case |
|--------|-----------|---------------------|----------|
| HBM3 (H100) | 3.35 TB/s | 80 GB | Training/inference GPUs |
| HBM3e (DGX B200) | 8 TB/s per GPU | 180 GB per GPU | Blackwell |
| [HBM4 (Vera Rubin NVL72)](https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/) | 19.2 TB/s per GPU | 288 GB per GPU | Rubin |
| GDDR6X (RTX 4090) | ~1 TB/s | 24 GB | Consumer/edge |

HBM's advantage is critical for LLM inference where decode is bandwidth-bound.

**Q: How big is L2 on H100? What's it for?**
A: 50 MB. Shared across all 132 SMs. Caches HBM reads, helps when multiple SMs touch the same data (e.g., shared weights across thread blocks). The L2 is particularly important for **persistent kernels** that keep data resident, and for the **wave quantization** effect: if a kernel launch's data fits in L2, subsequent accesses avoid HBM entirely. For context, A100 had 40 MB L2; the 50 MB on H100 is a modest bump that helps at tile boundaries.

**Q: What is shared memory? How big is it on H100?**
A: Shared memory is programmer-managed SRAM for staging tiles and exchanging data between threads. [Hopper's tuning guide](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html) lists 228 KB per SM and 227 KB maximum per thread block on H100. Large allocations require opting into dynamic shared memory.

**Q: What's the difference between a thread, warp, block, and grid?**
A: Thread: scalar execution unit. Warp: 32 threads executed in lockstep (SIMT) — the fundamental scheduling unit. Block (threadblock): up to 1024 threads that share SMEM, scheduled together on one SM. Grid: collection of blocks for one kernel launch. Hierarchy matters because synchronization only works within a block (`__syncthreads`), warps are the unit of instruction issue (divergent branches serialize within a warp), and grid dimensions determine total parallelism. See [CUDA_Programming](../L5_Kernels_and_Programming/01_CUDA_Programming.md).

**Q: What is occupancy? What limits it?**
A: Divide resident warps by the hardware limit. At 128 registers per thread, a 32-thread warp needs 4,096 registers. With [65,536 registers per H100 SM](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html), the register-only bound is 16 of 64 warps, or 25%. Block size, allocation granularity and shared memory can lower that limit.

**Q: What are Tensor Cores and how do they differ from CUDA cores?**
A: Scalar and vector instructions handle tasks such as indexing, normalization and elementwise operations. Tensor Cores accelerate matrix multiply-accumulate instructions with supported tile shapes and data types. A large GEMM may benefit from Tensor Cores while a bandwidth-limited copy benefits from better memory access.

---

## 2. CUDA / Kernels

**Q: How do you achieve coalesced memory access?**
A: Count the 32-byte segments a warp touches. On modern CUDA GPUs, 32 lanes reading consecutive floats from a 32-byte-aligned base cover four segments. Shift the base by one float and they span five. Cache reuse affects the traffic that reaches HBM. [CUDA Best Practices Guide §10.2.1](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html)

**Q: What is a bank conflict?**
A: SMEM is split into 32 banks; if two threads in a warp access different addresses in the same bank, the access serializes (N-way conflict = Nx latency). Avoid via padding (`SMEM[row][33]` instead of `SMEM[row][32]` so consecutive rows shift by 1 bank) or swizzling (XOR-based index remapping). A 32-way bank conflict is the worst case — essentially serial access. Broadcast (all threads reading the same address in one bank) is free.

**Q: What's TMA and why does it matter?**
A: Tensor Memory Accelerator on Hopper. Async bulk tile transfer from HBM to SMEM with one descriptor — frees registers used for address computation in pre-Hopper LDGSTS, and lets the producer-consumer pattern overlap loads with matmul. Key advantages: (1) single instruction initiates a multi-dimensional tile copy, (2) hardware handles address calculation and boundary checks, (3) integrates with the async pipeline (TMA + wgmma overlap). FlashAttention-3 uses TMA heavily for its warp-specialization pipeline.

**Q: Difference between `__syncthreads`, `__syncwarp`, and `__threadfence`.**
A: `__syncthreads()` synchronizes all threads in a block — a barrier, all must arrive before any proceed. `__syncwarp(mask)` synchronizes threads within a 32-thread warp specified by the mask. `__threadfence()` orders memory operations from the calling thread so that writes are visible to all other threads globally, but does **not** synchronize (other threads don't wait). Use `__syncthreads` for block-level coordination (tile loads), `__syncwarp` for warp-level algorithms (shuffles), and `__threadfence` for producer-consumer patterns across blocks (e.g., signaling completion via a flag).

**Q: When would you use Triton instead of CUDA?**
A: When the kernel is moderate complexity (matmul, softmax, attention variants) and you want autotuning + Python iteration speed without sacrificing too much performance. Triton's block-program model handles tiling, memory coalescing, and some SMEM management automatically. CUDA/CUTLASS for the absolute last 10-20% on Hopper-specific features (TMA descriptors, warp specialization, explicit wgmma). Rule of thumb: prototype in Triton, ship in CUDA only if the 10-20% gap matters for your workload.

**Q: What is warp specialization?**
A: Different warps in a threadblock take different roles — e.g., one group of warps loads data (producer) while another computes (consumer). Lets you build a deeper software pipeline: while consumer warps compute on tile N, producer warps prefetch tile N+1. Standard in FlashAttention-3 on Hopper. The programming model uses `setmaxnreg` to give producer warps fewer registers (they just move data) and consumer warps more (they do the math).

**Q: Why does a tiled matmul fit in shared memory?**
A: Load a 128 × 64 FP16 tile of A and a 64 × 128 tile of B into shared memory. Together they occupy 32 KiB. Accumulate the 128 × 128 output tile in registers. That is `2 × 128 × 128 × 64 / 32,768 = 64` FLOP/byte on these input loads. This is below the H100 FP16 ridge of roughly 295 FLOP/byte. Reuse across blocks through L2 can reduce HBM traffic further. Include output writes when modeling the whole kernel.

---

## 3. Attention & Transformers

**Q: Walk through the steps of self-attention.**
A: Project input $X$ into queries, keys, and values per head: $Q = XW_Q$, $K = XW_K$, $V = XW_V$. Compute attention scores:

$$S = \frac{QK^T}{\sqrt{d_k}}$$

Apply causal mask (set future positions to $-\infty$), then softmax row-wise to get attention weights $P = \text{softmax}(S)$. Multiply by values: $O = PV$. Concatenate outputs from all heads and apply output projection $W_O$. Total cost per layer: $8d^2$ FLOPs for projections plus $4Nd$ FLOPs for attention, where $N$ is sequence length and $d$ is model dimension. See [Attention_Mechanisms](../L6_Algorithms_and_Models/02_Attention_Mechanisms.md).

**Q: Why is $\frac{1}{\sqrt{d_k}}$ scaling needed?**
A: Without it, dot products grow linearly with $d_k$ — specifically, if $q$ and $k$ have entries with unit variance, then $q \cdot k$ has variance $d_k$. This pushes softmax into a saturated regime where gradients vanish (all probability mass concentrates on one or two entries). Scaling by $\frac{1}{\sqrt{d_k}}$ keeps the variance of scores at $O(1)$, maintaining a well-behaved softmax distribution throughout training.

**Q: Derive the online softmax update.**
A: Maintain running max $m$ and denominator $\ell$. Given a new block with local max $m'$ and local exponential sum $\ell'$:

$$m_{\text{new}} = \max(m, m')$$

$$\ell_{\text{new}} = e^{m - m_{\text{new}}} \cdot \ell + e^{m' - m_{\text{new}}} \cdot \ell'$$

The running output accumulator is also rescaled:

$$O_{\text{new}} = e^{m - m_{\text{new}}} \cdot O + e^{m' - m_{\text{new}}} \cdot P'V'$$

Final output is $O / \ell$. This is the core of FlashAttention: process K/V blocks one at a time, never materializing the full $N \times N$ attention matrix.

**Q: What is GQA and why does it help?**
A: Grouped-query attention shares keys and values across a group of query heads. [Llama 3 70B, Table 3](https://arxiv.org/html/2407.21783v3) has 64 query heads and eight KV heads. Each KV head serves eight query heads. The KV payload is one eighth of a 64-KV-head layout at the same width and precision. End-to-end speed also depends on weights, batching and the attention kernel.

**Q: What is MLA?**
A: Multi-head latent attention stores one shared latent and one positional key per token per layer. In [DeepSeek-V3](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/config.json), `(512 + 64) × 2 = 1,152` bytes per layer at two bytes per element. Across 61 layers that is **70,272 B (68.625 KiB) per token**. Count the shared latent once because it represents both K and V. [Compare the layouts at long context](../L8_Inference_and_Serving/01_KV_Cache.md#problem-2-mla-vs-gqa-at-long-context)

**Q: What's RoPE? Why is it position-equivariant?**
A: Rotary Position Embedding rotates Q and K vectors by position-dependent angles. For position $m$, each pair of dimensions $(i, i+1)$ in Q is rotated by angle $m\theta_i$ where $\theta_i = 10000^{-2i/d}$. The key property: the dot product $q_m \cdot k_n$ depends only on the relative offset $m - n$ because:

$$\langle R_m q, R_n k \rangle = \langle R_{m-n} q, k \rangle$$

This gives the model relative-position behavior without explicit relative-position encoding. Applied per query-key pair as a 2D rotation in each pair of channels. RoPE is standard in Llama, Mistral, Qwen, and most modern LLMs.

**Q: Explain pre-norm vs post-norm.**
A: Pre-norm: $x + \text{Attn}(\text{LN}(x))$. Post-norm: $\text{LN}(x + \text{Attn}(x))$. Pre-norm trains more stably at depth because the residual stream stays well-conditioned — gradients flow through the skip connection without being distorted by the normalization. Post-norm can achieve slightly better final quality but is much harder to train without careful learning-rate warmup. All modern LLMs use pre-norm (often with RMSNorm instead of LayerNorm for efficiency).

**Q: What's SwiGLU?**
A: A gated FFN activation: $\text{FFN}(x) = W_{\text{down}} \cdot (\text{SiLU}(W_{\text{gate}} \cdot x) \odot W_{\text{up}} \cdot x)$. Uses 3 weight matrices instead of 2 in the standard FFN, slightly more parameters and compute per layer, but consistently better quality. SiLU (Sigmoid Linear Unit) is $x \cdot \sigma(x)$. The gating mechanism allows the network to learn which features to pass through. Standard in Llama, Mistral, Qwen, and most 2024+ architectures.

**Q: Why FlashAttention?**
A: A materialized attention implementation writes scores and probabilities for every query-key pair. FlashAttention tiles Q, K and V, tracks the running maximum and normalization sum per query, and rescales accumulated outputs as new tiles arrive. This avoids writing the full quadratic score matrix to HBM. Dense attention still performs quadratic arithmetic in sequence length.

**Q: Difference between FA-v1, v2, v3?**
A: The first version tiles attention with online softmax. Version 2 partitions more work across query blocks and reduces synchronization by splitting queries between warps. Version 3 overlaps Hopper's asynchronous matrix operations and data transfers with work such as softmax. Trace the data movement before comparing throughput. [FlashAttention deep dive](../L5_Kernels_and_Programming/05_FlashAttention_Deep_Dive.md)

---

## 4. KV Cache

**Q: How big is the KV cache for Llama-3-70B at 8K tokens, batch 32?**
A: Use FP16 KV, full attention and no shared prefixes. Each position needs two tensors across 80 layers, eight KV heads and 128 elements per head.

1. `2 × 80 × 8 × 128 × 2 = 327,680` bytes, exactly **320 KiB per token**.
2. `320 KiB × 8,192 = 2.5 GiB` per sequence. Multiply by 32 for **80 GiB**, or 85.90 GB in decimal units.
3. This exceeds 80 GB even before weights, page tables and workspace. With ideal sharding across eight GPUs, KV alone consumes 10 GiB per GPU. Verify head sharding and reserve room for generation. [KV size derivation](../L8_Inference_and_Serving/01_KV_Cache.md#24-gqa-grouped-query-attention)

**Q: What's PagedAttention?**
A: Each sequence maps logical blocks to physical KV pages. Append by allocating another page when the current one fills. This avoids reserving maximum context length per request, though partially filled final pages still waste space. With 16-token pages, a 17-token request reserves 32 positions and leaves 15 empty. [PagedAttention example](../L8_Inference_and_Serving/01_KV_Cache.md#problem-3-pagedattention-block-budget)

**Q: How does prefix caching work?**
A: In a hash-based cache, include the preceding block's key and this block's token IDs. Check the model, adapter and sharing namespace before reuse. With cached `[A,B,C,D]` and two-token blocks, `[A,B,X,Y,C,D]` reuses just the first two positions. The last two tokens follow a different prefix. [Prefix matching](../L8_Inference_and_Serving/10_Disaggregated_Serving_2025.md#31-block-hashing-and-prefix-matching)

**Q: What's the difference between hash-based and radix-tree prefix caching?**
A: A hash index can identify a complete block by its contents and parent. A radix tree follows shared token paths until they diverge. In both cases, the page size can limit how much of a match the runtime reuses. Compare actual reused tokens on the same trace. [Worked example](../L8_Inference_and_Serving/08_Inference_Frameworks.md#53-radixattention)

**Q: When would you use FP8 vs INT8 KV cache?**
A: Both use one byte per value before scales. Compare available kernels, conversion overhead, calibration and retrieval accuracy at the target context length. For a 320 KiB FP16 KV payload, an all-eight-bit layout would ideally take 160 KiB. Count metadata and layers retained at higher precision before projecting capacity.

**Q: What's "preemption" in serving?**
A: A scheduler can stop a running request to recover KV space. [vLLM V1 preemption](../L8_Inference_and_Serving/09_vLLM_Internals.md#35-preemption-decisions) releases its block references and requeues it. On resume, prefix hits can reduce recomputation. CPU offload takes separate configuration. Shared blocks still referenced by other requests stay occupied.

---

## 5. Batching, Scheduling, Disaggregation

**Q: What is continuous batching?**
A: A continuous scheduler changes batch membership between steps. Finished requests release slots, and new requests can join when token and memory budgets permit. A step can process a prompt chunk, one ordinary decode position or multiple speculative positions for a request.

**Q: What is prefill-decode interference and how do you fix it?**
A: Mixing a compute-bound prefill (processing a long prompt) with bandwidth-bound decodes in the same batch makes the step take prefill's time, hurting decode TPOT (time per output token) for all co-batched sequences. Fixes:
- **Chunked prefill**: split long prompts into chunks (e.g., 512-2048 tokens), interleave chunks with decode steps. Bounds the interference per step.
- **Disaggregation**: run prefill and decode on separate GPU pools. Prefill pool optimized for compute throughput, decode pool for latency. KV cache transferred between them.
Compare the tuned coupled and split deployments on identical arrivals. A request rate alone cannot determine which wins.

**Q: Walk through the lifecycle of a request in vLLM.**
A: The frontend tokenizes the input and queues the request. The scheduler checks reusable blocks and budgets, admits work and allocates missing KV space. Workers process uncached prompt chunks, sample and stream outputs through the frontend. At completion, references are released. An unreferenced cached block may remain reusable until eviction. [Trace vLLM V1](../L8_Inference_and_Serving/09_vLLM_Internals.md#2-request-lifecycle--end-to-end)

**Q: Why does paging help continuous batching?**
A: Sequences can grow a page at a time without relocating the KV already written. A contiguous allocator can also support changing batches, at the cost of reserving extra space or moving data as sequences grow.

**Q: When does prefill-decode disaggregation pay off?**
A: Replay a coupled baseline with chunked prefill and a split configuration at equal cost. Sweep the offered rate and measure the fraction of requests satisfying both TTFT and TPOT. For a 1.25 GiB prompt cache and 25 GB/s effective bandwidth, the serialized handoff alone takes 53.7 ms. Check which token gap includes it. [DistServe walkthrough](../L8_Inference_and_Serving/10_Disaggregated_Serving_2025.md#12-distserve-placement-for-goodput)

**Q: How does speculative decoding work and when does it help?**
A: A draft proposes tokens and a target verifies them together. For sampling, accept each proposal with probability `min(1, target / draft)` for that token. On the first rejection, sample from the normalized positive part of the distribution difference `target − draft`. If every proposal passes, sample a bonus target token. Compare elapsed time per emitted token including drafting, verification and retries. [Algorithm](../L8_Inference_and_Serving/04_Speculative_Decoding.md#21-algorithm)

**Q: Compare Medusa and EAGLE.**
A: Medusa uses multiple heads to suggest future positions from the same hidden state. The original EAGLE uses an autoregressive feature predictor conditioned on a shifted token sequence. Compare the verified prefix length and verification cost per emitted token on the same workload. [Speculative decoding methods](../L8_Inference_and_Serving/04_Speculative_Decoding.md)

---

## 6. Quantization

**Q: What's the difference between W4A16 and W8A8 quantization?**
A: W4A16 stores four-bit weights and uses 16-bit activations. Compared with W8A8 it halves raw weight bytes before scale metadata. W8A8 also quantizes activations, which can enable higher-throughput matrix instructions. Check unpacking cost, kernel support and accuracy for the actual batch sizes.

**Q: What's GPTQ?**
A: Post-training weight quantization that uses **Optimal Brain Quantization** principles. For each column of the weight matrix, it quantizes the weight and propagates the rounding error to all remaining (not-yet-quantized) columns via the inverse Hessian of the layer's input. The Hessian captures input correlations, so error is distributed to dimensions the model cares less about. Requires a small calibration dataset (~128 samples). Achieves INT4 weights with typically sub-1 perplexity-point loss on large models (70B+).

**Q: AWQ vs GPTQ?**
A: AWQ uses activation statistics to choose channel scales before quantizing weights. GPTQ uses an approximate second-order error model to compensate for weight-rounding errors. Compare the same checkpoint at equal bit width, group size and calibration budget, then test the deployment kernel on the target task.

**Q: SmoothQuant?**
A: Migrates quantization difficulty from activations to weights via per-channel scaling. The insight: activation outlier channels make activations hard to quantize, but those same channels in the weight matrix are easy to quantize. By scaling:

$$Y = (X \cdot \text{diag}(s)^{-1}) \cdot (\text{diag}(s) \cdot W)$$

activations become smoother (easier for INT8) and weights absorb the scale (still per-channel quantizable). The scale $s$ is chosen per channel based on activation magnitude statistics from calibration. Enables W8A8 with minimal quality loss.

**Q: How do FP8 and INT8 handle activation outliers?**
A: FP8 uses an exponent and nonuniform spacing. INT8 with a shared scale uses uniform steps, so one extreme value can coarsen the steps used by smaller values. Compare errors at the actual scaling granularity. Include scale calculation and conversion time in the kernel measurement.

**Q: How does FP8 KV cache impact quality?**
A: Compare FP8 KV with a higher-precision run on identical prompts. Vary context length and the position of relevant evidence. Measure retrieval accuracy, generation quality and usable cache capacity. A small average quality change can hide failures in the longest bucket.

**Q: What should you NOT quantize?**
A: (1) **LM head** (output projection to vocabulary) — small relative to total model, quality-critical for token selection. (2) **LayerNorm/RMSNorm parameters** — tiny (just $d$ params each), no bandwidth benefit from quantizing. (3) **Embedding table** — lookup, not matmul; quantization saves memory but doesn't speed up compute. (4) Sometimes the **first and last transformer layers**, which empirically are more sensitive to quantization noise. The general rule: quantize what's large and bandwidth-bound (attention/FFN weight matrices); leave everything else at higher precision.

---

## 7. Distributed Training

**Q: Compare DP, TP, PP, and EP.**
A: **Data Parallelism (DP)**: replicate model on each rank, split batch across ranks, all-reduce gradients after backward. **Tensor Parallelism (TP)**: split individual layer weight matrices across ranks, all-reduce inside each layer's forward/backward. **Pipeline Parallelism (PP)**: split layers into stages across ranks, send activations point-to-point between stages. **Expert Parallelism (EP)**: split MoE experts across ranks, all-to-all per MoE layer to route tokens to the right rank. Each axis has different communication patterns and hardware requirements. See [Parallelism_Strategies](../L7_Training_Stack/01_Parallelism_Strategies.md).

| Strategy | Communication | Bandwidth need | Typical placement |
|----------|--------------|----------------|-------------------|
| DP | All-reduce (gradients) | Moderate | Across nodes |
| TP | All-reduce (per layer) | Very high | Intra-node (NVLink) |
| PP | Point-to-point (activations) | Low | Across nodes |
| EP | All-to-all (tokens) | High | Intra-NVLink domain |

**Q: What does ZeRO-3 (FSDP) do?**
A: Shards parameters, gradients, and optimizer state across DP ranks — each rank stores only $1/N$ of each. Before a layer's forward pass, all-gather the full parameters from all ranks; after backward, reduce-scatter the gradients. This enables training models that don't fit in a single GPU's memory. Communication cost: total bytes transferred is roughly the same as standard DP all-reduce, but spread across forward and backward passes, enabling overlap with compute. The key trade: more communication events (per-layer instead of per-step), but each is smaller and overlappable.

**Q: When do you use TP vs PP?**
A: Tensor parallelism exchanges data repeatedly within each layer, so start within a fast scale-up domain. Pipeline parallelism passes activations at stage boundaries, which can make it a better fit across slower links. Measure collective time and pipeline bubbles on the target topology.

**Q: What's the pipeline bubble?**
A: Idle time at pipeline start and end while stages wait to be filled. With $P$ stages and $M$ microbatches, the bubble fraction is approximately:

$$\text{Bubble} \approx \frac{P - 1}{M + P - 1}$$

Reduce via: (1) more microbatches $M$ (diminishing returns past $M \gg P$), (2) interleaved 1F1B schedule (each rank handles multiple non-contiguous stages, reducing effective $P$), (3) zero-bubble PP (fills bubble time with computation from other microbatches via careful scheduling). At $M = 4P$, bubble is ~20%; at $M = 16P$, it's ~6%.

**Q: Why do we use BF16 instead of FP16 for training?**
A: BF16 has eight exponent bits and seven fraction bits. FP16 has five exponent bits and ten fraction bits. The wider exponent range reduces underflow risk for small gradients and can reduce the need for loss scaling. Both formats still have finite range and rounding error.

**Q: What's Transformer Engine FP8 doing?**
A: The [Transformer Engine 2.11 delayed scaling recipe](https://docs.nvidia.com/deeplearning/transformer-engine-releases/release-2.11/user-guide/api/common.html) quantizes with a previously computed scale and records the current maximum absolute value for future scales. The configured history determines how long an outlier can influence the next scale. Check saturation and convergence as well as matrix throughput.

**Q: What's selective activation recomputation?**
A: Instead of saving all activations for backward (memory-expensive) or recomputing all (compute-expensive), selectively recompute only the cheap-to-recompute, expensive-to-store activations. In transformers: recompute attention (cheap with FlashAttention — just re-run the fused kernel) but save FFN activations (expensive to recompute, relatively small). ~5% extra compute overhead, but dramatic memory savings (~40-60% reduction in activation memory). Standard in Megatron-LM and all frontier training stacks.

**Q: What's "critical batch size"?**
A: The batch size (in tokens) beyond which adding more tokens per step stops improving loss per total tokens processed — you're wasting compute on redundant gradient signal. Empirically estimated via the gradient noise scale (ratio of gradient variance to gradient magnitude squared). Modern frontier runs use 2-16M tokens per step; going beyond adds wall-clock time without proportional quality improvement. The critical batch size tends to increase during training as the loss landscape smooths out.

**Q: How big are checkpoints for 70B?**
A: Mixed-precision training state per parameter: 2 bytes (BF16 param) + 4 bytes (FP32 master) + 4 bytes (FP32 grad) + 8 bytes (Adam first + second moment) = 18 bytes/param. Total: $70 \times 10^9 \times 18 \approx 1.26\;\text{TB}$. Saved asynchronously (distributed checkpoint, DCP) to avoid blocking training. Typical cadence: every 1-2 hours plus every N training steps. FSDP/ZeRO-3 shards the checkpoint across ranks, so each rank writes only its shard.

---

## 8. Inference Frameworks

**Q: vLLM vs TRT-LLM?**
A: Compare vLLM 0.36.0 and TensorRT-LLM 1.3.0 on the same model, hardware and arrival trace. TensorRT-LLM's PyTorch backend loads checkpoints, while legacy TensorRT engine workflows can deploy serialized engines. Compare the largest offered rate meeting both latency targets at fixed quality. [Release snapshot and comparison](../L8_Inference_and_Serving/08_Inference_Frameworks.md#release-snapshot-for-2026-12-27)

**Q: What would you trace in SGLang?**
A: Look up shared token paths with RadixAttention, then check page alignment. For a recent execution example, [SGLang 1.0.1](https://github.com/sgl-project/sglang/releases/tag/v1.0.1) can revisit a supported layer window using the same weights. A four-layer window run twice costs eight layer evaluations, or twelve with an extra cache pass. [Walk through the hidden states](../L8_Inference_and_Serving/08_Inference_Frameworks.md#54-training-free-layer-loops-in-sglang-101)

**Q: What is Dynamo (NVIDIA)?**
A: [Dynamo 1.8.0](https://github.com/ai-dynamo/dynamo/releases/tag/v1.8.0) can route requests across workers running vLLM, SGLang or TensorRT-LLM. Its sidecar integrates with the engine's native API. For a split request, distinguish choosing the workers, transferring prompt KV and scaling the two roles. [Follow one request](../L8_Inference_and_Serving/10_Disaggregated_Serving_2025.md#41-nvidia-dynamo)

**Q: How does multi-LoRA serving work?**
A: Each request specifies a LoRA adapter ID. The engine maintains a set of loaded adapters in GPU memory with LRU eviction for fleets with many adapters. Two approaches for execution: (1) **batch by LoRA** — group requests with the same adapter, run standard fused matmul with that adapter's weights; (2) **fused multi-LoRA kernel** (Punica/S-LoRA style) — a single kernel that takes per-row LoRA selection and applies different adapters to different rows in the batch. The fused approach is better for high-adapter-diversity workloads; batching is simpler and faster for low diversity.

**Q: How does structured output (JSON, regex, grammar) work?**
A: At each decode step, compute a set of allowed next tokens based on the current state of the grammar/schema. Mask disallowed tokens by setting their logits to $-\infty$ before sampling. Implementation: compile the constraint (JSON schema, regex, CFG) into a finite-state automaton or pushdown automaton; at each state, precompute the set of valid tokens (token IDs whose string representations are valid continuations). Outlines, xgrammar, and lm-format-enforcer each do this differently but the principle is the same: logit masking as a per-step post-processor.

---

## 9. Networking & Collectives

**Q: What is NVLink? How fast?**
A: NVLink connects accelerators within a scale-up domain. Quote the product, direction and endpoint count. The [Vera Rubin NVL72 table](https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/) lists **3 TB/s of NVLink per GPU**, or 216 TB/s across 72 GPUs. The **19.2 TB/s** figure is each GPU's local HBM4 bandwidth. Measure one-way application throughput separately.

**Q: NVLink vs PCIe vs InfiniBand?**
A: Compare like directions and distinguish aggregate GPU ports from a single network port.

| Interconnect | Bandwidth | Scope | Use |
|-------------|-----------|-------|-----|
| [H100 NVLink](https://www.nvidia.com/en-us/data-center/h100/) | 900 GB/s aggregate bidirectional per GPU | GPU to GPU | TP, EP |
| [GB200 NVL72](https://www.nvidia.com/en-us/data-center/gb200-nvl72/) | 1.8 TB/s aggregate per GPU | 72-GPU domain | TP, EP |
| [Vera Rubin NVL72](https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/) | 3 TB/s aggregate per GPU | 72-GPU domain | TP, EP |
| PCIe Gen5 x16 | About 64 GB/s per direction before overhead | GPU to CPU or NIC | Weight loading, KV offload |
| InfiniBand NDR | 50 GB/s per port per direction | Inter-node | DP all-reduce, PP activations |
| InfiniBand XDR | 100 GB/s per port per direction | Inter-node | DP all-reduce, PP activations |

The bandwidth hierarchy drives parallelism placement: TP on NVLink, PP/DP on InfiniBand.

**Q: What's GPUDirect RDMA?**
A: A compatible NIC can read and write registered GPU buffers over the device interconnect. This removes the host staging buffer from the payload path. Setup, synchronization and control messages can still involve the CPU. Verify the actual topology and transport before estimating saved time.

**Q: What's NIXL?**
A: NVIDIA Inference Xfer Library moves tensors such as KV pages between workers. The engine coordinates ownership and the handoff. Backend and deployment settings determine available paths. For the UCX backend, verify the actual transport and effective payload rate. [Dynamo NIXL guide](https://docs.nvidia.com/dynamo/v1.8.0/knowledge-base/modular-components/nixl/transports-and-backends)

**Q: How does ring all-reduce work?**
A: $N$ ranks arranged in a logical ring. **Phase 1 (reduce-scatter)**: $N-1$ steps, each rank sends $1/N$ of the data to its neighbor, receives $1/N$ from the other neighbor, and sums locally. After $N-1$ steps, each rank has the fully reduced version of $1/N$ of the data. **Phase 2 (all-gather)**: $N-1$ steps, rotate the complete chunks around the ring. Total bytes per rank: $\frac{2(N-1)}{N} \cdot B \approx 2B$ for large $N$. This is **bandwidth-optimal** — no algorithm can transfer fewer bytes. Optimal at large message sizes; for small messages, latency ($O(N)$ steps) dominates.

**Q: When does NCCL pick tree over ring?**
A: Small collectives can favor a tree's shorter dependency chain. Large transfers may favor a pipelined ring. NCCL can also choose other algorithms. Benchmark the actual message sizes and topology and check the selected algorithm before forcing a choice.

**Q: What is NVLink SHARP?**
A: On supported fabrics, NVSwitch can combine partial results in the network. Compare collective latency and the amount of traffic handled at each GPU with the same operation using GPU-side reduction. The improvement depends on message size, topology and the collective algorithm.

---

## 10. Observability & Reliability

**Q: What metrics matter for an inference service?**
A: Organized by layer:
- **Latency**: TTFT (time to first token), TPOT (time per output token), E2E (end-to-end) — track p50/p95/p99 by tier/model/request-type.
- **Throughput**: requests per second (RPS), tokens generated per second (tok/s).
- **Engine state**: active sequences, queue depth, KV cache occupancy %, prefix cache hit rate, preemption rate, batch utilization.
- **Hardware**: GPU SM utilization, HBM utilization, Tensor Core utilization (via DCGM/nvml).
- **Business**: SLO violation rate (% of requests exceeding latency target), cost per token.

Alert on: KV occupancy >85%, preemption rate >1%, TPOT p99 exceeding SLO, queue depth growing monotonically.

**Q: How do you debug a hung training run?**
A: Systematic approach: (1) `py-spy dump` on each rank to get stack traces — find where each rank is stuck. (2) Compare ranks: which is ahead/behind? A rank stuck in a collective while others are in a different collective suggests a crash or divergence. (3) Set `NCCL_DEBUG=INFO` to see which collective hung and on which rank. (4) Check IB link health (`ibstat`, `ibdiagnet`), DCGM for hardware events (ECC errors, thermal throttling, NVLink CRC errors). (5) Bisect on recent code/config changes. Most common cause: one rank threw an exception silently, all others hang waiting at the next collective.

**Q: How do you find a straggler?**
A: Per-rank step time histograms — any rank consistently >2x the median is a straggler. Tools: custom per-rank timing instrumentation (log step time per rank), DCGM utilization metrics (a straggler often shows lower SM utilization or thermal throttling), hardware event counters (ECC errors, XID errors). Cure: evacuate the workload from the bad node, replace the GPU/node. Prevention: pre-flight health checks on every node before launching a training job.

**Q: How would you triage "TPOT regressed 30% after deploy"?**
A: (1) Diff the deploy — what changed (model version, engine config, infra)? (2) Check engine config (chunk size changed? batch cap changed? new quant config?). (3) Inspect KV occupancy and prefix cache hit rate (did caching regress?). (4) Run `nccl-tests` to verify bus bandwidth (NIC or NVLink degradation?). (5) Check DCGM: SM/HBM utilization — kernel-bound or bandwidth-bound shift? (6) Profile a single request end-to-end with `nsys` or engine-level tracing. (7) If all infra checks pass, canary the old version to confirm the regression is code-related, then bisect.

**Q: What do you put in a runbook for an LLM service?**
A: Structured for on-call use: (1) **Common failure modes** with diagnostic steps: OOM (check batch config, KV occupancy), hung NCCL (check NIC, run nccl-tests), slow disk (checkpoint writes blocking), NIC down (failover procedure). (2) **Restart procedures**: per-replica, per-model-server, full pool restart with drain. (3) **SLO definitions**: TTFT p99 < X ms, TPOT p99 < Y ms, availability > 99.9%. (4) **Alert thresholds** mapped to severity and response time. (5) **Escalation paths**: who to page for hardware vs software vs model issues. (6) **Postmortem template** for incidents exceeding N minutes.

---

## 11. Big-Picture / Behavioral

**Q: Walk me through the most interesting performance optimization you've shipped.**
A: (Tell a story.) Structure: state the problem (specific metric, specific model/workload), what was tried before (and why it didn't work), your measurement/profiling approach (specific tools: nsys, ncu, custom benchmarks), the change you made (specific: kernel modification, config tuning, architectural change), the quantitative result (e.g., "TPOT p99 dropped from 45ms to 28ms, 38% improvement"), and lessons learned. Strong answers cite specific kernels, configs, and numbers — not vague "made it faster."

**Q: How do you decide what to optimize?**
A: Profile first — never guess. Use `nsys` for end-to-end timeline, `ncu` for per-kernel analysis, engine metrics for request-level breakdown. Identify the top 1-2 bottlenecks (Amdahl's law: optimizing a 5% component can't give more than 5% total improvement). Estimate ROI: engineering hours vs % speedup. Pick the highest ROI. Avoid premature micro-optimization on cold paths. Common framework: is it compute-bound or memory-bound? (Roofline.) If memory-bound, reduce data movement. If compute-bound, use faster math (FP8, better tiling).

**Q: How do you stay current in this rapidly evolving field?**
A: Read papers (arXiv daily for cs.LG/cs.CL, key labs' blogs). Track the OSS engines (vLLM, SGLang, TRT-LLM release notes — changes reveal where the field is heading). Follow GTC, OSDI, MLSys talks. Build small benchmarks to verify claims (don't trust paper numbers blindly). Follow specific researchers and teams on social media. Most importantly: actually run experiments — clone repos, reproduce results, understand why things work or don't.

**Q: Tell me about a time you had to debug a really hard distributed-systems issue.**
A: (Story.) Structure: the incident (what broke, what was the impact), initial observations (what you saw in metrics/logs), your hypotheses (ranked by likelihood), how you ruled them out (specific diagnostics), the final root cause (often surprising), the fix (both immediate and long-term), and post-incident hardening (what you changed to prevent recurrence — monitoring, testing, architecture).

**Q: What's one thing you'd improve about a popular framework?**
A: Pick an observed bottleneck. For example, run the same repeated-prefix trace once with a warm cache and once cold, then compare TTFT, reused tokens, and KV occupancy. Explain what you would change based on the measurements.

**Q: Why this team / role?**
A: Be specific to the team's actual work. Examples: "The work on disaggregated serving is the hardest unsolved problem in inference cost — I want to work on KV transfer optimization across NVLink fabrics" or "I want to ship kernels that real production stacks rely on, and this team's contributions to FlashAttention/vLLM are exactly that." Generic answers ("you're doing cool stuff") don't land. Research the team's recent papers, PRs, and blog posts.

**Q: Where do you see GPU computing going in the next 5 years?**
A: Start with an observable change and propose a test. [Vera Rubin NVL72](https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/) lists 3 TB/s NVLink and 19.2 TB/s HBM4 per GPU. If faster local memory shortens decode, collective latency might consume a larger fraction of each step. Vary tensor parallelism at fixed model and batch size. Measure time in the attention kernel, weight reads and collectives before predicting which scale-up design will help.

---

## 12. Crisp Answers Cheat Sheet

When you blank, fall back on:

- **"What is X?"** -- definition first, then mechanism, then why it matters for systems/serving.
- **"Compare X and Y."** -- axes (latency / throughput / quality / complexity / cost), say where each wins, give a concrete recommendation.
- **"How would you design ..."** -- clarify requirements, estimate scale (back-of-envelope), lay out tiers/components, walk a request through the system, discuss tradeoffs, address failure modes.
- **"How would you debug ..."** -- top-down (metrics -> system -> kernel), name specific tools at each level.
- **"How do you decide ..."** -- measurable criteria, prefer numbers over vibes, acknowledge uncertainty.

---

## 13. Mock Interview Plan

Two weeks before an onsite:
- Day 1-3: Knowledge gaps. Use this notebook's table of contents, mark weak topics, study each in depth.
- Day 4-7: Practice 4-6 system designs (see [System_Design_Interview](10_System_Design_Interview.md)). Time yourself to 45 minutes each.
- Day 8-10: Coding patterns (see [Coding_Patterns](11_Coding_Patterns.md)). Write kernels on a blank editor without references.
- Day 11-13: Mock interviews with peers; verbalize answers out loud — writing is not the same as speaking.
- Day 14: Light review; sleep well.

---

## 14. Further Reading

Each section above links to its dedicated page. For broader context:
- [Index](../Index.md) -- full table of contents.
- [System_Design_Interview](10_System_Design_Interview.md) -- design framework + worked examples.
- [Coding_Patterns](11_Coding_Patterns.md) -- the algorithmic / kernel-level coding side.

---

**Next:** [Coding_Patterns](11_Coding_Patterns.md).
