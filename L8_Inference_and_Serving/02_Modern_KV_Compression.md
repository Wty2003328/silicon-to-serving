# Modern KV Compression — From StreamingLLM to MLA at Serving Time

> **Layer:** L8. **Prerequisites:** [KV_Cache](01_KV_Cache.md), [Attention_Mechanisms](../L6_Algorithms_and_Models/02_Attention_Mechanisms.md). **Hands off to:** [Batching_and_Scheduling](03_Batching_and_Scheduling.md), [Long_Context_Engineering](06_Long_Context_Engineering.md).

---

## 0. Why This Page Exists

The KV cache is the dominant memory consumer at inference time. A single Llama-3-70B request at 128K context occupies 40 GB of HBM just for KV state -- half an H100. At 1M context the number balloons past 300 GB, exceeding any single node. Compression is not an optimization; it is a prerequisite for serving.

This page covers the five families of KV compression that a serving engineer must know:

1. **Eviction** -- drop tokens from the cache (StreamingLLM, H2O).
2. **Quantization** -- use fewer bits per element (KIVI, FP8).
3. **Prompt pruning** keeps original entries selected at prefill (SnapKV).
4. **Selection** -- attend to a sparse subset per query (Quest).
5. **Architectural** -- compress at the model design level (MLA, DeepSeek-V2/V3).

Each family operates at a different point in the accuracy--compression tradeoff, and they stack multiplicatively. A production system typically combines two or three.

### Notation

| Symbol | Meaning | Typical value |
|--------|---------|---------------|
| $S$ | Sequence length (tokens in KV cache) | 4K -- 1M |
| $n_l$ | Transformer layers | 32 -- 126 |
| $H$ | Query heads | 32 -- 128 |
| $n_{\text{kv}}$ | KV heads (GQA) | 1 -- 8 |
| $d_h$ | Head dimension | 64 -- 256 |
| $r$ | MLA latent dimension | 256 -- 512 |
| $b$ | Bytes per element | 2 (FP16), 1 (FP8/INT8), 0.5 (INT4) |

Baseline KV cache per token (GQA, FP16):

$$C_{\text{GQA}} = 2 \cdot n_l \cdot n_{\text{kv}} \cdot d_h \cdot b$$

For Llama-3-70B: $2 \times 80 \times 8 \times 128 \times 2 = 327{,}680$ bytes $\approx 320$ KiB/token.

---

## 1. The Compression Stack

Track two budgets separately. The bytes kept after prefill determine capacity. The bytes fetched for each decode step affect memory traffic. Selecting fewer pages to read can leave the allocated cache unchanged.

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TD
    A["Full KV cache<br/>FP16, all tokens"] --> B{"Architectural?"}
    B -->|"MHA"| C1["2·H·d_h per token per layer"]
    B -->|"GQA"| C2["2·G·d_h per token per layer"]
    B -->|"MLA"| C3["r + rotary key per layer per token"]
    C1 --> D["Quantization<br/>FP8 / INT4 / INT2"]
    C2 --> D
    C3 --> D
    D --> E["Optional eviction or prompt pruning"]
    E --> F["Query-aware selection<br/>Read only what the query needs"]
    F --> G["Serve and measure quality"]
    style C3 fill:#6cf,stroke:#333
    style F fill:#9f6,stroke:#333
```

For example, storing a 40 GiB cache in FP8 brings its raw payload to 20 GiB. Reading one eighth of the pages would fetch 2.5 GiB per step, while the stored payload remains 20 GiB. Check whether the backend can combine these methods before budgeting either saving.

---

## 2. Eviction-Based Compression

Eviction methods permanently remove tokens from the KV cache. The memory savings are immediate and large. The risk is that removed tokens cannot be recovered.

### 2.1 StreamingLLM -- Attention Sinks + Sliding Window

**Paper:** Xiao et al., 2023. "Efficient Streaming Language Models with Attention Sinks."

#### Observation

When visualizing attention weight matrices across layers and heads, a consistent pattern emerges: the first few tokens receive disproportionately high attention mass regardless of semantic relevance. These "attention sinks" act as default aggregation points when the model has no strong preference. Removing them causes catastrophic quality collapse -- the attention distribution shifts unpredictably, and the model produces incoherent output.

#### Algorithm

StreamingLLM maintains two fixed-size partitions:

$$\text{KV}_{\text{cache}} = \underbrace{\text{KV}_{\text{sink}}}_{\text{first } N \text{ tokens}} \cup \underbrace{\text{KV}_{\text{window}}}_{\text{last } W \text{ tokens}}$$

All tokens between position $N$ and position $S - W$ are evicted. The cache size is bounded at $(N + W) \cdot C_{\text{per\_token}}$.

**Parameters:**
- $N$ (sink size): typically 4. Can be determined empirically by identifying positions where attention mass exceeds a threshold (e.g., $> 5\%$) in the majority of heads.
- $W$ (window size): 1024--4096 for chat workloads; up to 8192 for longer-context tasks.

**Position ID handling.** When the sliding window advances, the relative positions of retained tokens must remain consistent. StreamingLLM re-bases position indices so that the most recent token always has position $S$ and the oldest retained token in the window has position $S - W + 1$. The sink tokens keep their original positions (0 through $N-1$). This preserves the positional encoding that the model was trained with.

#### Memory Analysis

For a model with $C_{\text{GQA}} = 320$ KiB/token:

| $N$ | $W$ | Cache size | Equivalent context |
|----|------|------------|--------------------|
| 4 | 1024 | 321.25 MiB | 1,028 retained tokens |
| 4 | 2048 | 641.25 MiB | 2,052 retained tokens |
| 4 | 4096 | 1,281.25 MiB | 4,100 retained tokens |

The cache is bounded regardless of actual generation length. A conversation that runs to 100K tokens still uses only $(N + W) \times 320$ KiB.

#### Quality Impact

StreamingLLM works well for open-ended generation (chat, summarization of recent content) because those tasks primarily attend to recent context. It fails on tasks requiring mid-context retrieval:

- **Passage QA** with the answer in the middle of the prompt: accuracy drops to near zero once the relevant passage is evicted.
- **Multi-step reasoning** that references earlier conclusions: the model loses access to its own chain of thought.
- **Agentic workflows** that loop back to plans or tool outputs stored in early turns: the sink tokens capture none of the semantic content.

#### Implementation

In a paged KV cache system (vLLM, SGLang), eviction requires a block-level policy. Each block holds $B_s$ tokens (typically 16). StreamingLLM maps to: "mark blocks 0 through $\lceil N / B_s \rceil - 1$ as protected (sink); mark the most recent $\lceil W / B_s \rceil$ blocks as active; free everything else." The implementation is straightforward once the block manager supports an explicit protection bit.

### 2.2 H2O -- Heavy-Hitter Oracle

**Paper:** Zhang et al., 2023. "H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models."

#### Core Idea

Not all tokens are equally important. H2O maintains a running importance score for each token in the KV cache. When the cache exceeds a budget, the lowest-scoring tokens are evicted. The importance score approximates how much attention mass a token receives across all query positions and all heads.

#### Scoring Function

For token at position $j$, the cumulative attention score is:

$$\text{score}(j) = \sum_{t=1}^{T} \sum_{h=1}^{H} \alpha_{t,h,j}$$

where $\alpha_{t,h,j}$ is the attention weight from query position $t$ to key position $j$ in head $h$, and $T$ is the current generation step.

In practice, maintaining the full attention matrix is infeasible. H2O uses an approximation: at each generation step, accumulate the attention weights into a per-token running sum. This costs $O(S)$ per step (one addition per KV position per head), which is negligible compared to the attention compute itself.

#### Eviction Policy

At generation step $t$:

1. **Budget check:** If $|\text{KV}_{\text{cache}}| > B$ (the budget), evict.
2. **Protect:** Never evict the most recent $W_{\text{recent}}$ tokens (sliding window, analogous to StreamingLLM's window).
3. **Score and rank:** Sort the remaining tokens by accumulated score.
4. **Evict:** Remove the $|\text{KV}| - B$ lowest-scoring tokens.

The budget $B$ is typically set to 20--50% of the full sequence length.

#### Comparison with StreamingLLM

| Property | StreamingLLM | H2O |
|----------|-------------|-----|
| Keeps first tokens | Yes (sink) | No (unless high score) |
| Keeps recent tokens | Yes (window) | Yes (window) |
| Keeps mid-context | No | Yes (if high score) |
| Scoring cost | None | $O(S)$ per step |
| Mid-context QA quality | Poor | Moderate |
| Implementation complexity | Trivial | Moderate |

H2O strictly dominates StreamingLLM on quality at the same budget because it retains semantically important mid-context tokens. The cost is maintaining the score accumulator and periodically sorting it.

#### Failure Modes

H2O's scoring is backward-looking: it measures how much attention a token *has received*, not how much it *will receive*. Tokens that become relevant later (e.g., a pronoun whose referent appears early) may have been evicted before the model needs them. This is the fundamental limitation of all eviction methods.

---

## 3. Quantization-Based Compression

Quantization reduces the number of bits per KV element. Unlike eviction, no tokens are lost -- all positions remain available, just at lower precision.

### 3.1 FP8 KV cache

A one-byte FP8 value takes half the space of a two-byte FP16 value. A scale maps the observed range into the representable range. If the largest absolute value in one group is 896, dividing by 2 puts it at the E4M3 maximum of 448. Store the scale 2 so the kernel can restore the range. A value of 1,024 would overflow this fixed range and require clipping or a different scale.

Storage format and attention arithmetic are separate choices. Confirm how the kernel applies scales and compare retrieval accuracy against the original cache at your target context length.

### 3.2 KIVI -- Asymmetric Per-Channel Key + Per-Token Value Quantization

**Paper:** Liu et al., 2024. "KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache."

#### Motivating Analysis

KIVI begins with an empirical analysis of KV distributions across layers and heads:

- **Key distributions** exhibit strong channel-wise outliers. Certain channels (dimensions of $d_h$) have magnitudes 10--100x larger than others. This is because key projection matrices develop high-norm columns that amplify specific features.
- **Value distributions** are relatively uniform across channels but vary more token-to-token.

This asymmetry means that a single quantization strategy for both K and V is suboptimal.

#### Algorithm

**Key quantization (per-channel):**

For each channel $c \in \{1, \ldots, d_h\}$ across all tokens in the cache:

$$\text{scale}_K^c = \frac{\max_t |K_{t,c}|}{2^{b_K - 1} - 1}$$

$$\hat{K}_{t,c} = \text{round}\!\left(\frac{K_{t,c}}{\text{scale}_K^c}\right) \quad \text{(clip to } [-2^{b_K-1}, 2^{b_K-1}-1]\text{)}$$

Quantizing per-channel ensures that outlier channels get their own scale and do not crush the precision of normal channels.

**Value quantization (per-token):**

For each token $t$ across all channels:

$$\text{scale}_V^t = \frac{\max_c |V_{t,c}|}{2^{b_V - 1} - 1}$$

$$\hat{V}_{t,c} = \text{round}\!\left(\frac{V_{t,c}}{\text{scale}_V^t}\right)$$

Quantizing per-token captures the token-level variance in value magnitudes.

**Bit widths:** KIVI evaluates at $b_K = b_V = 2$ (INT2) and $b_K = b_V = 4$ (INT4). The headline result is INT2, achieving 8x compression over FP16.

**Dequantization at attention time:**

$$K_{t,c}^{\text{dequant}} = \hat{K}_{t,c} \cdot \text{scale}_K^c$$

$$V_{t,c}^{\text{dequant}} = \hat{V}_{t,c} \cdot \text{scale}_V^t$$

The dequantization is fused into the attention kernel: scales are loaded once per channel (for K) or per token (for V) and applied during the dot product.

#### Compression ratio

The raw INT2 codes need one eighth as many bits as FP16. KIVI groups keys along the token axis and values along the channel axis. Each group needs quantization parameters. A recent high-precision region also lets the key cache accumulate new tokens before forming another group. Work through [Problem 3](#problem-3-kivi-quantization-overhead) to see how much these choices cost.

### 3.3 FP4 KV on Blackwell

[NVIDIA’s format description](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/) distinguishes the E2M1 values from their scales. NVFP4 uses an E4M3 scale per 16 values and a higher-level scale. MXFP4 uses an E8M0 scale per 32 values.

For 32 values, FP16 takes 64 bytes. Packed FP4 codes take 16. Add two local scale bytes in NVFP4 or one in MXFP4. Even before higher-level scales and alignment, the first ratio is `64 / 18 ≈ 3.56`. Check the model’s actual KV layout separately from its weight format.

---

## 4. Selecting prompt tokens with SnapKV

[SnapKV, §4](https://arxiv.org/html/2404.14469v1#S4) asks which prompt positions one attention head is likely to revisit. The last prompt tokens provide a sample of queries. Pooling their attention scores gives nearby positions a chance to stay together.

### 4.1 Trace one head

Assume four prefix positions A–D followed by a two-token observation window E–F. The cache budget is four tokens for this head. Keep E and F and spend the remaining two slots as follows.

1. Read the attention weights that E and F assign to A–D. Suppose E assigns `[0.02, 0.40, 0.10, 0.08]` and F assigns `[0.03, 0.20, 0.25, 0.02]`. The rest of each row attends within the observation window.
2. Sum over queries to get `[0.05, 0.60, 0.35, 0.10]`. With width-three average pooling and zero padding, position B scores `(0.05 + 0.60 + 0.35) / 3 = 0.333`. The four pooled scores are about `[0.217, 0.333, 0.350, 0.150]`.
3. Select C and B. Gather the **original** K and V rows for B and C in prompt order and append E and F. The averaging happened on scores. A different head may retain different rows.
4. A later query that needs A cannot recover it from these four entries. Recompute from the original prompt or retain an unpruned copy if follow-up turns need arbitrary recall.

---

## 5. Query-Aware Selection

Quest keeps the full KV cache available and chooses pages to read for each query. Selection itself costs time and bandwidth.

### 5.1 Quest -- Query-Aware Sparse KV Selection

**Paper:** Tang et al., 2024. "Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference."

#### Observation

A page may hold a single highly relevant key. How can we rank pages without first reading every key?

#### Algorithm

**Offline preparation (per block):**

Divide the KV cache into blocks of $B_q$ tokens (typically $B_q = 16$ or $64$). For each block $b$ and each head $h$, precompute summary statistics of the key vectors:

$$\text{Kmax}_{b,h,p} = \max_{j \in b} K_{j,h,p}, \quad \text{Kmin}_{b,h,p} = \min_{j \in b} K_{j,h,p}$$

for each dimension $p \in \{1, \ldots, d_h\}$. Store $\text{Kmax}$ and $\text{Kmin}$ alongside the block (negligible overhead: $2 d_h$ floats per block).

**Online selection (per decode step):**

1. **Compute query:** $q = x^T W^Q \in \mathbb{R}^{1 \times d_h}$.
2. **Estimate block relevance:** For each block $b$, compute an upper bound on the maximum attention score:

$$\hat{s}_{b} = \sum_{p=1}^{d_h} \max\!\left(q_p \cdot \text{Kmax}_{b,h,p},\; q_p \cdot \text{Kmin}_{b,h,p}\right)$$

This is a dot-product upper bound: it estimates the best possible score any token in the block could achieve.

3. **Select top-K blocks:** Sort blocks by $\hat{s}_b$ descending; keep the top $K$ blocks (e.g., $K = 16$ out of 2048 blocks = 0.8% of tokens).
4. **Full attention on selected blocks:** Load only the KV data for the selected $K$ blocks and compute standard scaled dot-product attention. Apply a recent-window fallback to ensure the last $W_r$ tokens are always attended.

#### When can the bound mislead us?

Take query `(1, −1)`. Page A has keys `(5, 5)` and `(0, 0)`. The largest possible first coordinate is 5 and the smallest second coordinate is 0. The bound is therefore 5, yet both true dot products equal zero. Page B contains only `(3, 0)` and scores 3 exactly. With a one-page budget, A wins the estimate and B wins the true comparison.

The bound can combine extrema from different tokens. Increasing the budget or making pages smaller may rescue B. Smaller pages also mean more extrema to read and rank. See the [Quest paper](https://proceedings.mlr.press/v235/tang24l.html).

---

## 6. MLA at Serving Time

### 6.1 What survives a decode step?

In [DeepSeek-V3](https://arxiv.org/html/2412.19437#S2.SS1), multi-head latent attention (MLA) projects each token into a shared latent vector. Each head has learned maps to recover its content key and value. A separate rotary key carries position information. Read three fields in the [checkpoint configuration](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/config.json) before sizing the cache.

| Field | Value | Role |
|---|---:|---|
| `kv_lora_rank` | 512 | Latent features shared by keys and values |
| `qk_rope_head_dim` | 64 | Shared rotary key features |
| `num_hidden_layers` | 61 | Attention layers keeping this state |

At two bytes per element the payload is `61 × (512 + 64) × 2 = 70,272` bytes per token, or 68.625 KiB. There is no second copy of the 512 features for values. This counts the compressed layout and excludes any speculative state or replicated shards.

### 6.2 Why the kernel can leave old tokens compressed

Let a head’s content key be $k_j = U_K c_j$ for cached latent $c_j$. Move the projection to the query using $q^T(U_K c_j) = (U_K^T q)^T c_j$. Compute the transformed query once, then score many old latents. Add the rotary dot product separately before scaling and softmax.

For a tiny example let $U_K$ have rows $(2,0)$ and $(1,1)$, $q=(1,3)$ and $c=(2,4)$. Rebuilding the key gives $(4,6)$, so the dot product is 22. Transforming the query gives $(5,3)$ and its dot product with the latent is also 22.

On the value side, linearity gives $\sum_j a_j U_V c_j = U_V (\sum_j a_j c_j)$. A head can aggregate latents with its attention weights $a_j$ and project the result once. The tradeoff is that the dot products now span the latent dimension. A backend may choose different paths for prefill and decode.

### 6.3 Compare equal lengths

For 131,072 cached tokens, multiply each row’s per-token payload by 131,072 and divide by $2^{30}$.

| Example layout at 16 bits | Bytes/token | GiB/request |
|---|---:|---:|
| 80 layers, 64 KV heads of width 128 | 2,621,440 | 320 |
| 80 layers, 8 KV heads of width 128 | 327,680 | 40 |
| V3 compressed MLA, 61 layers | 70,272 | 8.578125 |

The first two rows isolate the KV-head count. The third changes architecture and depth too. To hold depth constant, use [the 61-layer counterfactual](01_KV_Cache.md#problem-2-mla-vs-gqa-at-long-context).

### 6.4 Combining MLA with quantization

One byte for all 576 entries would give 35,136 bytes per token. If only the latent is quantized and the rotary key stays at two bytes, the payload is `61 × (512 + 2 × 64) = 39,040` bytes before scales. Inspect the selected kernel’s layout before halving a memory estimate.

---

## 7. What should you measure?

| Symptom | Candidate | Experiment that could change your choice |
|---|---|---|
| Long prompts fill memory before decoding | FP8, KIVI or prompt pruning | Compare allocated blocks and retrieval at the beginning, middle and end of a document |
| Cache fits but each decode reads too much | Quest | Count summary bytes and pages read, then time selection plus attention |
| Unbounded stream with mostly recent queries | StreamingLLM or H2O | Revisit a fact outside the protected window |
| Choosing a checkpoint for many concurrent sessions | GQA or MLA | Hold the workload and quality target fixed and measure peak allocation per worker |

Use the same prompt tokens, generation limits and concurrency for both runs. Record the checkpoint, cache format and backend. A format can save memory while making a short request slower.

---

## 8. Worked Examples

### Problem 1: Concurrent request capacity

A worker group has 40 GiB available after reserving weights and workspace. At 65,536 tokens the compressed MLA payload is half the §6.3 value, or 4.2890625 GiB. Nine sequences fit because ten would require 42.89 GiB. One-byte storage for all entries would allow 18. With two-byte rotary keys the payload becomes `39,040 × 65,536 / 2³⁰ ≈ 2.383 GiB` and the ceiling falls to 16. Reserve space for growth and metadata before scheduling.

### Problem 2: Quest bandwidth savings

For the 40 GiB GQA row above, suppose the union of pages read across the heads covers one eighth of the cache. The selected payload is 5 GiB. At an assumed 3.35 TB/s, moving the entire payload takes at least `40 × 2³⁰ / (3.35 × 10¹²) ≈ 12.82 ms`. The selected payload takes 1.60 ms at the same rate. This comparison already includes all 80 layers. It excludes the summary scan, top-k selection, weight traffic and compute.

### Problem 3: KIVI quantization overhead

Take 32,768 tokens of the same GQA example. Use a simplified [KIVI](https://arxiv.org/abs/2402.02750) layout with groups of 32, one two-byte scale and one two-byte minimum per group. Assume complete groups and set the high-precision tail aside.

1. Count `2 × 80 × 8 × 128 × 32,768 = 5,368,709,120` elements. At two bits each that is 1.25 GiB of codes.
2. Group keys across tokens and values across channels. Both group axes divide evenly by 32, so there are 167,772,160 groups in total. Four bytes per group add 0.625 GiB.
3. The 10 GiB FP16 cache becomes 1.875 GiB. The ratio is about 5.33×. Metadata alone adds 50% of the packed code size. A high-precision tail raises the total further.

---

## 9. System Integration

### 9.1 Verify the selected layout

The [vLLM 0.36.0 cache configuration](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/config/cache.py) includes `auto`, FP8, several TurboQuant modes and NVFP4 variants. For example, `nvfp4_swa_fp8` assigns NVFP4 to full-attention layers and FP8 to sliding-window layers. Follow the [per-layer worked example](09_vLLM_Internals.md#57-precision-by-layer-type-in-v0360) to compute the payload. A name in the configuration is only the first check. Confirm support for the checkpoint, device and attention backend, then inspect the allocated block sizes.

### 9.2 Integration Challenges

**Paged attention + eviction.** Paged KV caches (vLLM, SGLang) manage KV state in fixed-size blocks. Eviction requires freeing specific blocks mid-generation. Standard implementations assume a request's block count only grows. Supporting eviction requires a block manager that can mark blocks as freed and return them to the pool without corrupting adjacent requests.

**Quantization + radix tree.** Prefix caching hashes KV blocks to detect sharing. If two requests share a prefix but use different KV dtypes (e.g., one FP16, one FP8), their blocks must not be shared. The hash must include the dtype.

**Quest + FlashAttention.** FlashAttention processes KV in sequential tiles. Quest needs to skip non-selected tiles. This requires modifying the kernel's tile iteration to be conditional on a selection bitmask, which breaks the uniform memory access pattern that FlashAttention relies on for throughput. Production implementations (e.g., Quest's Triton kernel) handle this via sparse block loading.

---

## 10. Common Pitfalls

1. **Eviction in agentic workflows.** Agents reference earlier plans, tool outputs, and observations. StreamingLLM-style mid-context eviction destroys this information. Use full-context methods (Quest, MLA) or keep a protected "agent memory" partition that eviction cannot touch.

2. **Reusing stale scales.** If a backend uses calibrated scales, compare them on representative prompts after fine-tuning. For dynamic scaling, include the runtime cost of computing scales.

3. **SnapKV on multi-turn conversations.** SnapKV prunes at prefill end based on the observation window. In a multi-turn chat, the observation window sees only the current turn's queries. Tokens from earlier turns may be pruned even though the next user turn will reference them. Mitigation: recompute the importance score at each turn boundary.

4. **Quest false negatives.** Loose upper bounds can crowd a truly relevant page out of the budget. Try the two-page counterexample in §5.

5. **MLA kernel selection.** Check whether the chosen kernel absorbs projections or materializes full keys and values in a temporary buffer. Peak workspace can differ even for identical persistent cache sizes.

6. **KIVI on outlier-heavy distributions.** Some models develop extreme channel-wise outliers in later layers. KIVI's per-channel scaling handles moderate outliers but can fail when the outlier magnitude exceeds $100\times$ the median. In such cases, a residual stream (GEAR-style) for the top outlier channels recovers accuracy.

7. **Tiered KV swap latency.** Offloading cold KV blocks to CPU RAM and loading them back on demand adds 10--100$\mu s$ per block (PCIe bandwidth). If a decode step triggers a large reload (e.g., Quest selects blocks that were evicted to CPU), the step stalls. Prefetch anticipated blocks during the previous step.

---

## 11. Sanity checks

| Question | Answer under the assumptions above |
|---|---|
| How many keys does a width-16 Quest page summarize? | 16 keys per head, using two extrema per coordinate |
| Does selecting one eighth of pages free seven eighths of the allocation? | No. Future queries can choose other pages |
| Why is the INT2 example larger than 1.25 GiB? | Four metadata bytes per 32 values add 0.625 GiB |
| Which V3 field is easy to miss? | The shared 64-element rotary key |

## 12. End-to-End Cause and Effect

A 40 GiB prompt might fit after FP8 conversion but still miss its decode deadline. First check whether the format actually reduced bytes read. Then time the summary scan and page selection separately. If those erase the gain, increase page size and repeat the two-page recall test in §5. If the cache cannot fit even before decoding starts, selection alone cannot solve that problem. See [offloading and Coda](01_KV_Cache.md#68-coda-and-the-cost-of-one-verification).

---

## 13. References

1. Xiao, G. et al. (2023). "Efficient Streaming Language Models with Attention Sinks." *ICLR 2024*. [arXiv:2309.17453](https://arxiv.org/abs/2309.17453)
2. Zhang, Z. et al. (2023). "H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models." *NeurIPS 2023*. [arXiv:2306.14898](https://arxiv.org/abs/2306.14898)
3. Liu, Z. et al. (2024). "KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache." *ICML 2024*. [arXiv:2402.02750](https://arxiv.org/abs/2402.02750)
4. Li, Y. et al. (2024). "SnapKV: LLM Knows What You are Looking for Before Generation." [arXiv:2404.14469](https://arxiv.org/abs/2404.14469)
5. Tang, J. et al. (2024). "Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference." [arXiv:2406.10774](https://arxiv.org/abs/2406.10774)
6. DeepSeek-AI (2024). "DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model." [arXiv:2405.04434](https://arxiv.org/abs/2405.04434)
7. DeepSeek-AI (2024). "DeepSeek-V3 Technical Report." [arXiv:2412.19437](https://arxiv.org/abs/2412.19437)
8. Ainslie, J. et al. (2023). "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints." [arXiv:2305.13245](https://arxiv.org/abs/2305.13245)

---

## 14. Stack Links

**Up (deeper):**
- [KV_Cache](01_KV_Cache.md) -- paged KV layout, PagedAttention, prefix caching, radix tree
- [Attention_Mechanisms](../L6_Algorithms_and_Models/02_Attention_Mechanisms.md) -- MHA, GQA, MLA architecture definitions
- [Quantization](../L6_Algorithms_and_Models/05_Quantization.md) -- FP8, FP4, INT8 quantization fundamentals

**Down (higher level):**
- [Batching_and_Scheduling](03_Batching_and_Scheduling.md) -- how KV cache size determines batch size and scheduling
- [Long_Context_Engineering](06_Long_Context_Engineering.md) -- ring attention, NSA, MoBA, context parallelism

**Lateral:**
- [Speculative_Decoding](04_Speculative_Decoding.md) -- speculative decoding benefits from smaller KV caches
- [Inference_Frameworks](08_Inference_Frameworks.md) -- framework support for KV compression
- [Prefill_Decode_Disaggregation](05_Prefill_Decode_Disaggregation.md) -- KV transfer between prefill and decode pools
