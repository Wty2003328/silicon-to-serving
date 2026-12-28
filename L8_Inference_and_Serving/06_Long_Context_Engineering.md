# Long Context Engineering -- From 8K to 1M+ Tokens

> **Layer:** L8. **Prerequisites:** [Attention_Mechanisms](../L6_Algorithms_and_Models/02_Attention_Mechanisms.md), [KV_Cache](01_KV_Cache.md), [Modern_KV_Compression](02_Modern_KV_Compression.md). **Hands off to:** [Production_Architecture](15_Production_Architecture.md).

---

## 0. Why This Page Exists

An advertised context limit answers only one question. Can the model assign positions that far out? Serving also requires memory for the retained state, a feasible prefill schedule and acceptable time between output tokens. This chapter treats a million-token request as a sizing exercise. Test recall at the relevant distances before accepting a longer context in production.

This page covers the full engineering stack that bridges 8K pretraining to 1M+ production inference:

1. **Positional encoding scaling** -- how RoPE-based models extrapolate beyond their training length (YaRN, LongRoPE, iRoPE).
2. **Sparse and structured attention** -- how to reduce the $O(S^2)$ cost of full attention at million-token scale (NSA, MoBA).
3. **Distributed context parallelism** -- ring attention and sequence-parallel strategies for training and prefill.
4. **Chunked prefill** -- how serving systems break up million-token prompts without blowing the schedule.
5. **Memory math at extreme sequence lengths** -- concrete KV cache budgets from 128K to 10M tokens.

### Notation

| Symbol | Meaning | Typical value |
|--------|---------|---------------|
| $S$ | Sequence length (tokens) | 8K -- 10M |
| $d_h$ | Head dimension | 64 -- 256 |
| $H$ | Number of query heads | 32 -- 128 |
| $n_{\text{kv}}$ | KV heads (GQA) | 1 -- 8 |
| $n_l$ | Transformer layers | 32 -- 126 |
| $b$ | Bytes per element | 2 (FP16), 1 (FP8) |
| $\theta$ | RoPE base frequency | 10000 |
| $L_{\text{train}}$ | Training context length | 4K -- 128K |
| $L_{\text{target}}$ | Target context length | 128K -- 10M |
| $s$ | Scale factor $L_{\text{target}} / L_{\text{train}}$ | 8 -- 1000 |

---

## 1. The RoPE Extrapolation Problem

### 1.1 Why RoPE Fails at Unseen Lengths

Rotary Position Embedding (RoPE) encodes position by rotating query and key vectors in 2D subspaces at frequencies $\{\theta_i\} = \{10000^{-2i/d_h}\}$. For a token at absolute position $m$, the rotation applied to the $i$-th dimension pair is:

$$f(q, m) = q \cdot e^{i m \theta_i}$$

At training time, the model has only seen positions $m \in [0, L_{\text{train}})$. At inference with $m > L_{\text{train}}$, two pathologies emerge:

1. **Frequency aliasing.** High-frequency rotation dimensions ($\theta_i$ large) wrap many full cycles even within the training window. At longer positions these dimensions produce angles the model has never seen, causing catastrophic attention-weight distortion.

2. **Resolution loss.** Low-frequency dimensions ($\theta_i$ small) barely rotate within the training window, providing fine positional discrimination. Extrapolating naively stretches them to coarser-than-trained angular separations.

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TD
    A["RoPE at<br/>position m"] --> B{"m < L_train?"}
    B -->|"Yes"| C["Seen frequency<br/>Good attention"]
    B -->|"No"| D["Unseen frequency<br/>Attention collapse"]
    D --> E{"Which fix?"}
    E -->|"Interpolation"| F["PI / YaRN<br/>Rescale positions"]
    E -->|"Frequency scaling"| G["NTK-aware<br/>Rescale theta"]
    E -->|"Mixed"| H["LongRoPE<br/>Per-dim scaling"]
    E -->|"Interleaving"| J["iRoPE<br/>Alternate RoPE/no-RoPE"]
```

### 1.2 Position Interpolation (PI)

The simplest approach: linearly compress the position index so that $[0, L_{\text{target}})$ maps to $[0, L_{\text{train}})$:

$$m' = \frac{m \cdot L_{\text{train}}}{L_{\text{target}}} = \frac{m}{s}$$

This replaces $m$ with $m' = m/s$ in the RoPE equation. All positions now lie within the trained range, so no unseen angles appear. The cost: every dimension's angular resolution is degraded by factor $s$. For $s = 16$ (128K to 2M), effective resolution drops 16x, hurting fine-grained local attention.

### 1.3 NTK-Aware Scaling

Rather than interpolating positions, NTK-aware scaling modifies the base frequency $\theta$ directly. The key insight: the RoPE frequency spectrum spans many orders of magnitude. High-frequency dimensions need different treatment from low-frequency ones.

The NTK-aware formula rescales the base:

$$\theta' = \theta \cdot s^{d_h/(d_h - 2)}$$

**Derivation.** We seek a base $\theta'$ such that the frequency at each dimension $i$ is scaled by a factor that depends on $i$. Substituting $\theta'$ into the frequency formula:

$$\theta'_i = (\theta')^{-2i/d_h} = \left(\theta \cdot s^{d_h/(d_h-2)}\right)^{-2i/d_h} = \theta^{-2i/d_h} \cdot s^{-2i/(d_h - 2)}$$

For low-frequency dimensions ($i$ large, near $d_h/2$): the exponent $-2i/(d_h-2)$ approaches $-1$, so the frequency is scaled by nearly $s^{-1}$ -- equivalent to PI.

For high-frequency dimensions ($i$ small, near $0$): the exponent approaches $0$, so the frequency is barely changed -- preserving local resolution.

This is strictly better than uniform PI, but for very large $s$ it still distorts the frequency distribution beyond what the model can compensate for.

---

## 2. YaRN: Unified Scaling with Attention Temperature

### 2.1 Count rotations before stretching the window

Imagine two pairs of RoPE coordinates. The first completes thousands of rotations in training and distinguishes nearby tokens. Dividing its angular frequency by 16 would weaken that local signal. The second has seen only part of a turn. Letting it spin through many unseen angles risks extrapolation. [YaRN, equations 11–13](https://arxiv.org/pdf/2309.00071#page=5) treats the pairs differently.

1. Compute the wavelength $\lambda_i = 2\pi / \theta_i$ and rotations in training $r_i = L_{\rm train}/\lambda_i$.
2. With the paper’s Llama thresholds, set $\gamma_i = \min(1,\max(0,(r_i-1)/31))$. One turn or fewer gives zero. At least 32 turns gives one.
3. For extension factor $s$, rotate at $\theta'_i = \theta_i((1-\gamma_i)/s + \gamma_i)$. Slow pairs interpolate by $1/s$, fast pairs keep their original frequency and intermediate pairs blend the two.

### 2.2 Temperature correction

Adding more keys changes the softmax competition. For LLaMA and Llama 2 the paper fits a query and key multiplier $m = 1 + 0.1\ln(s)$ (equation 15). At $s=16$, $m\approx1.277$. Applying that factor to both vectors multiplies their dot product by $m^2\approx1.631$ before softmax. Check whether the rotary implementation already includes it.

### 2.3 How to check an extension

Record the checkpoint’s original base, rotation dimensions and trained window. Compare perplexity and retrieval on both short documents and extended ones. Move a target fact between the beginning, middle and end. A successful allocation at the new length says nothing about whether the model can recover that fact.

---

## 3. LongRoPE: Non-Uniform Per-Dimension Search

### 3.1 Two Non-Uniformities

LongRoPE (Ding et al. 2024) extends models to 2M+ tokens by identifying two forms of non-uniformity that YaRN's analytic formula misses:

1. **Inter-dimension non-uniformity.** Different RoPE dimensions benefit from different scale factors, and the optimal factor is not a smooth function of the dimension index. It depends on the learned weight distribution.

2. **Position non-uniformity.** The optimal scaling varies with absolute position. Early positions (local context) need different treatment from distant positions (global context).

LongRoPE searches for the optimal per-dimension scale factor $\{\lambda_i\}_{i=0}^{d_h/2 - 1}$ via an evolutionary algorithm that minimizes perplexity on a short calibration set. Each $\lambda_i$ is a continuous multiplier on the base frequency for dimension $i$:

$$\theta_i^{\text{LongRoPE}} = \lambda_i \cdot \theta_i$$

### 3.2 Progressive Extension Strategy

Directly extending from 8K to 2M with a single rescaling is unreliable because the optimization landscape for $\{\lambda_i\}$ at such extreme ratios contains many poor local minima. LongRoPE uses a three-stage progressive strategy:

**Stage 1:** Extend from $L_{\text{train}}$ to $L_{\text{mid}}$ (e.g., 8K to 256K). Search for optimal $\{\lambda_i\}$ via evolutionary optimization on a held-out calibration set, minimizing perplexity. Fine-tune with ~1000 steps at length $L_{\text{mid}}$.

**Stage 2:** Apply a second rescaling from $L_{\text{mid}}$ to $L_{\text{target}}$ (e.g., 256K to 2M). Search for a second set of scale factors on the already-extended model, exploiting the fact that the model has already adapted to longer contexts.

**Stage 3:** Readjust the rescaled RoPE at short context (8K) to recover original short-context performance. This step uses a non-uniform position rescaling that applies different interpolation to different position ranges, ensuring the model does not lose local precision.

The progressive approach works because each extension stage covers a modest ratio (32x), keeping each individual rescaling within the model's adaptive capacity.

### 3.3 Evolutionary Search Procedure

The search for $\{\lambda_i\}$ proceeds as follows:

1. **Initialize** the population with $N_p$ candidate solutions. Each candidate is a vector of $d_h/2$ scale factors. The initial population includes YaRN's analytic solution, NTK-aware scaling, and random perturbations.

2. **Evaluate** each candidate by running a forward pass over the calibration set at the target length and recording perplexity.

3. **Select** the top $N_p/2$ candidates by perplexity.

4. **Crossover and mutate:** pair selected candidates, exchange subsequences of scale factors, and apply Gaussian perturbation.

5. **Repeat** for $N_g$ generations (typically 50--100).

The search cost is modest because each evaluation requires only a single forward pass over a short calibration set (~1000 tokens) at the target length, not full training.

### 3.4 Zero-Shot Extrapolation

After fine-tuning at 256K, LongRoPE models extrapolate to 2M tokens without any training at 2M length. The evolutionary search produces frequency schedules that generalize because low-frequency dimensions (which carry long-range information) receive appropriate interpolation, while high-frequency dimensions are barely modified. The resulting perplexity at 2M is within 2--5% of the perplexity at the fine-tuned length.

---

## 4. iRoPE: Interleaved RoPE for Extreme Context (Llama-4)

### 4.1 Which layers can reach an old token?

The [Llama 4 reference configuration in Transformers](https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama4/configuration_llama4.py) defaults to a NoPE layer every fourth layer and an 8,192-token attention chunk. Check the checkpoint’s explicit layer list when present.

| Layer, counting from 1 | Positional rotation | Causal visibility |
|---|---|---|
| 1, 2, 3 | RoPE | Current chunk through the query |
| 4 | No RoPE | Entire prefix through the query |
| 5, 6, 7 | RoPE | Current chunk through the query |
| 8 | No RoPE | Entire prefix through the query |

### 4.2 Trace a boundary

Shrink the chunk to four tokens. Token 5 can directly read only token 5 in layers 1–3 because it starts a new chunk. At layer 4 it can read token 2 as well. Layer 5 receives the result of that global computation through the residual stream, even though it again attends locally.

### 4.3 Count the cache separately

At token 5, an implementation that releases completed local chunks needs three local entries plus five global entries across the first four layers. Full attention everywhere would need 20. The saving depends on the runtime actually releasing old local entries. Global layers continue to grow with sequence length.

---

## 5. NSA: Native Sparse Attention (DeepSeek)

### 5.1 One query, three views of the past

[Native Sparse Attention, §3](https://arxiv.org/html/2502.11089v1#S3) uses learned compression to get a coarse view, reuses attention to those summaries to select detailed blocks, and runs a separate recent window. The three attention outputs have learned gates.

### 5.2 Select blocks with a shared KV head

Take 12 earlier tokens grouped into three four-token blocks A, B and C. Use non-overlapping compression blocks identical to the selection blocks for this example. Each summary corresponds to exactly one candidate block.

1. Two query heads share KV. Their attention weights on the summaries are `[0.6, 0.3, 0.1]` and `[0.1, 0.6, 0.3]`.
2. Sum across this group. The result is `[0.7, 0.9, 0.4]`. With a one-block budget both heads fetch all four original rows of B. Independent choices would have required A and B.
3. Also compute attention over the three summaries and a separate recent window, say tokens 11–12. The branches can overlap. They have separate normalizations.

For overlapping compression blocks the paper aggregates scores based on the overlap before combining heads (equations 9–10).

### 5.3 Combine the branches

For one output coordinate suppose the summary, selected-block and window results are 2, 5 and −1. With sigmoid gates 0.3, 0.8 and 0.4 the coordinate becomes `0.3 × 2 + 0.8 × 5 − 0.4 = 4.2`. These gates need not sum to one. They weight branch outputs, while the compressed attention scores decide which blocks to load.

### 5.4 Why training matters

The discrete top-k indices do not provide an ordinary differentiable path. The summary branch contributes directly to the final output and receives a learning signal there. The learned compressor and gates are trained with the sparse computation in place.

### 5.5 What would a speedup mean?

Each head scores 3 summaries, 4 original rows and 2 local rows instead of 12 full rows. This counts 9 score positions before the cost of compression, ranking and gating. [Section 5 of NSA](https://arxiv.org/html/2502.11089v1#S5) measures decode, forward and backward separately. Compare the matching phase and length before extrapolating to end-to-end throughput.

---

## 6. MoBA: Mixture of Block Attention (Moonshot)

### 6.1 MoE Applied to Attention

MoBA (Lu et al. 2025, Moonshot AI / Kimi) applies the Mixture-of-Experts paradigm to the attention mechanism itself. The sequence is divided into blocks, and each query token routes to only the top-$k$ most relevant blocks -- analogous to how MoE routes tokens to expert FFNs.

The gating decision for query $q_i$ attending to block $b_j$:

$$g_{ij} = \begin{cases} 1 & \text{if } j \in \text{TopK}_k\left(\frac{q_i^T \bar{k}_j}{\sqrt{d_h}}\right) \\ 0 & \text{otherwise} \end{cases}$$

where $\bar{k}_j$ is the mean key vector of block $b_j$. Critically, this gating mechanism is **parameterless** -- it uses the existing key projections and a simple mean pooling, adding zero additional parameters to the model.

### 6.2 Block Structure

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TD
    subgraph KV["KV Cache (1M tokens)"]
        B1["Block 1<br/>(0-2047)"]
        B2["Block 2<br/>(2048-4095)"]
        B3["Block 3<br/>(4096-6143)"]
        BD["..."]
        BN["Block N<br/>(...-999999)"]
    end
    Q["Query token<br/>at position 500K"] --> G["Parameterless<br/>Top-K Gating"]
    G -->|"Route"| B1
    G -->|"Route"| B3
    G -->|"Route"| BN
    G -.-x|"Skip"| B2
    G -.-x|"Skip"| BD
    B1 --> O["Merged<br/>Attention Output"]
    B3 --> O
    BN --> O
    style G fill:#f96,stroke:#333
    style O fill:#6cf,stroke:#333
```

In [MoBA](https://arxiv.org/html/2502.13189v1), keep the query’s own block with a causal mask. Route only among **completed earlier** blocks. If a budget of three includes the current block, choose two earlier ones. Ranking the current block by its complete mean would leak information from future tokens.

### 6.3 Why block outputs cannot simply be added

Suppose two selected blocks each have one visible token. Their logits are $0$ and $\ln 3$, and their values are 2 and 6. Within each singleton the weight is one. Adding those outputs gives 8, larger than the largest value.

Use the normalization mass from **all** selected tokens. The blocks contribute masses 1 and 3, so the result is $(1\times2 + 3\times6)/(1+3)=5$. Online softmax tracks a running maximum and rescales each partial numerator and denominator to a common maximum before merging. Selecting every eligible block this way recovers dense causal attention up to rounding.

### 6.4 FlashAttention integration

Group queries that selected the same earlier block so that a kernel can reuse its KV tiles. Compute the causal current-block contribution separately. Merge partial results with the normalization factors from §6.3. A smaller selection saves tile work but the routing, grouping and merge still cost time. Test recall when a rare key has little influence on its block mean.

---

## 7. Ring Attention: Distributed Context Parallelism

### 7.1 The Memory Wall at Million-Token Scale

At $S = 1\text{M}$ tokens, the KV cache for a single layer of a 70B model (GQA, FP8) occupies:

$$C_{\text{KV}} = 2 \cdot n_{\text{kv}} \cdot d_h \cdot S \cdot b = 2 \times 8 \times 128 \times 10^6 \times 1 = 2.048 \;\text{GB per layer}$$

Across 80 layers that is 163.84 GB, before weights and temporary buffers. It exceeds one 80 GB H100. Distributing sequence positions is one way to spread this state.

### 7.2 Blockwise Attention Over a Ring

Ring Attention (Liu et al. 2023) distributes the KV cache across $P$ devices arranged in a logical ring. Each device holds a contiguous chunk of the sequence: device $p$ owns positions $[p \cdot S/P,\; (p+1) \cdot S/P)$. The algorithm operates in $P$ rounds.

**Round $r$ for device $p$:**

1. Compute attention between local query chunk $Q_p$ and the KV chunk currently residing on device $p$: $O_p^{(r)} = \text{FlashAttn}(Q_p,\; K_{\text{current}},\; V_{\text{current}})$.
2. Simultaneously, send the local KV chunk to device $(p+1) \bmod P$ and receive a new KV chunk from device $(p-1) \bmod P$ via NCCL send/recv.
3. Update the running attention output using the online softmax merge from FlashAttention.

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TD
    subgraph R0["Round 0"]
        G0["GPU 0<br/>Q0 x KV0"]
        G1["GPU 1<br/>Q1 x KV1"]
        G2["GPU 2<br/>Q2 x KV2"]
        G3["GPU 3<br/>Q3 x KV3"]
    end
    subgraph R1["Round 1"]
        G0b["GPU 0<br/>Q0 x KV3"]
        G1b["GPU 1<br/>Q1 x KV0"]
        G2b["GPU 2<br/>Q2 x KV1"]
        G3b["GPU 3<br/>Q3 x KV2"]
    end
    subgraph R2["Round 2"]
        G0c["GPU 0<br/>Q0 x KV2"]
        G1c["GPU 1<br/>Q1 x KV3"]
        G2c["GPU 2<br/>Q2 x KV0"]
        G3c["GPU 3<br/>Q3 x KV1"]
    end
    subgraph R3["Round 3"]
        G0d["GPU 0<br/>Q0 x KV1"]
        G1d["GPU 1<br/>Q1 x KV2"]
        G2d["GPU 2<br/>Q2 x KV3"]
        G3d["GPU 3<br/>Q3 x KV0"]
    end
    R0 --> R1 --> R2 --> R3
```

After $P$ rounds, every device has computed attention between its local queries and all KV chunks, yielding the same result as monolithic attention but distributed across devices.

### 7.3 Communication-Computation Overlap

The critical property: the KV transfer (NCCL send/recv) is fully overlapped with the attention computation. Each round computes one block of attention and simultaneously passes the next KV block along the ring. The overlap is feasible because:

- **Compute time per round:** $O\left(\frac{S}{P} \cdot \frac{S}{P} \cdot d_h\right)$ (attention over local chunks).
- **Communication time per round:** $O\left(\frac{S}{P} \cdot 2 \cdot n_{\text{kv}} \cdot d_h \cdot b / \beta_{\text{NVLink}}\right)$ (sending one KV chunk).

For 65,536 tokens per chunk, eight KV heads, width 128 and two bytes per element, each layer moves `65,536 × 2 × 8 × 128 × 2 = 268,435,456` bytes per hop. At an assumed 400 GB/s one way that is 0.671 ms. Hiding this transfer requires at least that much independent compute and a schedule that starts the copy early enough.

### 7.4 Context-length scaling

Suppose eight workers each have 70 GB left for KV. With the one-byte, 80-layer geometry of §7.1 each can hold `floor(70 × 10⁹ / 163,840) = 427,246` tokens. Even partitioning gives 3,417,968 slots across the group. Double buffering, other requests and uneven partitions eat into the free space. The model’s supported context is a separate constraint.

### 7.5 Limitations

- **Decode differs.** With a single query, circulating all old KV can dominate. An alternative is to keep the KV shards stationary, send the new query to each shard and combine partial softmax results as in §6.3.
- **Load imbalance.** If the sequence length is not divisible by $P$, some devices hold more tokens than others, causing idle time. Padding to the nearest multiple of $P$ wastes memory.
- **Causal masking complexity.** For autoregressive models, the attention mask is lower-triangular. When a device receives a KV chunk from an earlier position, it must apply the causal mask correctly. The online softmax in FlashAttention handles this naturally by masking out future positions within each tile.

---

## 8. Chunked Prefill for Long Contexts

### 8.1 The Problem with Monolithic Prefill

A 1M-token prompt processed in a single prefill pass requires:

$$W_{\text{prefill}} = 2 N S = 2 \times 70 \times 10^9 \times 10^6 = 1.4 \times 10^{17} \;\text{FLOP}$$

On 8 H100s at 70% utilization: $\sim$25 seconds of pure compute. But the real problem is memory: the attention matrix for a single layer is $S^2 = 10^{12}$ elements. Even with FlashAttention (never materializing the full matrix), the per-layer activation memory for a single sequence at $S = 1\text{M}$ exceeds 2 GB.

### 8.2 Chunked Prefill Algorithm

Chunked prefill (see [Batching_and_Scheduling](03_Batching_and_Scheduling.md) for the full scheduling treatment) breaks the prompt into chunks of $C$ tokens (typically 512--4096). Each chunk is processed as a separate prefill operation, accumulating the KV cache incrementally.

For chunk $c$ covering positions $[c \cdot C,\; (c+1) \cdot C)$:

1. Compute $Q_c = X_c W_Q$, $K_c = X_c W_K$, $V_c = X_c W_V$.
2. Append $K_c, V_c$ to the running KV cache.
3. Compute attention: $O_c = \text{FlashAttn}(Q_c,\; K_{[0:(c+1)C]},\; V_{[0:(c+1)C]})$.
4. Feed $O_c$ through FFN, produce output hidden states for this chunk.

At long context, step 3 dominates: each chunk must attend to all preceding KV entries. The cost per chunk grows linearly with the chunk index:

$$W_{\text{chunk } c} = 2 N C + 4 \cdot n_l \cdot H \cdot d_h \cdot C \cdot (c+1) C$$

The total prefill cost is $O(N \cdot S + n_l \cdot H \cdot d_h \cdot S^2)$ -- the same as monolithic prefill, but spread across many smaller operations that fit in HBM.

### 8.3 Scheduling Considerations for Long Contexts

At million-token scale, chunked prefill creates scheduling challenges:

1. **Priority inversion.** A 1M-token prefill occupies the GPU for tens of seconds, blocking short-request decodes. Production systems (vLLM, SGLang) interleave decode iterations between prefill chunks.

2. **KV cache fragmentation.** As chunks are processed, the KV cache grows incrementally. PagedAttention (see [KV_Cache](01_KV_Cache.md)) allocates new pages dynamically, but at 1M tokens the page table itself becomes large (4K--16K pages).

3. **Cross-attention cost growth.** Later chunks attend to a much larger KV cache than earlier chunks. A system processing chunks in FIFO order sees monotonically increasing per-chunk latency.

4. **Memory pressure during early chunks.** The first chunk must allocate the page table for the full anticipated sequence length. Conservative over-allocation wastes memory; under-allocation triggers preemption.

### 8.4 Optimal Chunk Size

The chunk size $C$ trades off scheduling granularity against kernel efficiency:

- **Small chunks ($C = 256$--$512$):** fine-grained interleaving with decode batches, but FlashAttention kernel overhead increases because the inner dimension ($C$) is small relative to the outer dimension ($c \cdot C$).
- **Large chunks ($C = 4096$--$8192$):** FlashAttention runs at high utilization, but each chunk monopolizes the GPU for longer, increasing decode latency tail.
- **Find the limit experimentally.** Sweep chunk size with fixed prompt and output traces. Record time to first token and p99 gaps between streamed events. Pick the largest throughput that satisfies both latency targets.

---

## 9. Memory math at extreme sequence lengths

### 9.1 Start with the stored elements

For GQA, multiply two tensors by layers, KV heads, head width and bytes per element. For compressed MLA count the shared latent and the rotary key once per layer. These are aggregate payloads for a single sequence before page rounding, scales, replication, workspace or weights.

| Layout | Bytes per token | At 131,072 tokens |
|---|---:|---:|
| 8B GQA, 16 bits | 2 × 32 × 8 × 128 × 2 = 131,072 | 16 GiB |
| 70B GQA, 16 bits | 2 × 80 × 8 × 128 × 2 = 327,680 | 40 GiB |
| 70B GQA, 8 bits | 2 × 80 × 8 × 128 = 163,840 | 20 GiB |
| DeepSeek-V3 MLA, 16 bits | 61 × (512 + 64) × 2 = 70,272 | 8.578125 GiB |

Check the [V3 layout and matrix calculation](02_Modern_KV_Compression.md#6-mla-at-serving-time). Using 512 alone loses positional state. Multiplying the latent by two counts the shared representation twice.

### 9.2 Does a million-token request fit?

Use decimal units for a hypothetical full-attention design with the 70B GQA dimensions above. At one byte per element, 1,000,000 tokens require 163.84 GB. Ten million require 1,638.4 GB. Eight devices with 80 GB each offer 640 GB **before** allocating any weights. No choice of prefill chunk size makes the second cache fit. Consider a different retention policy, a model with local layers, more devices or [offloading](01_KV_Cache.md#68-coda-and-the-cost-of-one-verification). These lengths are stress tests, independent of a checkpoint’s advertised window.

### 9.3 What does one decode step read?

Assume eight evenly loaded devices sustain 2 TB/s each for KV reads. Streaming the full 163.84 GB once costs `163.84 / 16,000 = 0.01024 s`, or 10.24 ms. Reading exactly one eighth costs 1.28 ms under the same bandwidth assumption. Selection, communication and weight reads still take time. The capacity test above must pass even if only a fraction is read.

---

## 10. End-to-End Cause and Effect

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TD
    A["Long context request<br/>S = 1M tokens"] --> B{"Positional encoding<br/>sufficient?"}
    B -->|"No"| C["Apply RoPE scaling<br/>YaRN / LongRoPE / iRoPE"]
    B -->|"Yes"| D{"KV cache fits<br/>in HBM?"}
    C --> D
    D -->|"No"| E["Distribute via<br/>ring attention"]
    D -->|"Yes"| F{"Attention cost<br/>acceptable?"}
    E --> F
    F -->|"No"| G["Apply sparse attention<br/>NSA / MoBA"]
    F -->|"Yes"| H{"Prefill schedule<br/>feasible?"}
    G --> H
    H -->|"No"| I["Chunked prefill<br/>interleave decode"]
    H -->|"Yes"| J["Serve at full throughput"]
    I --> J
    style C fill:#bbf7d0,stroke:#15803d,color:#000
    style E fill:#bbf7d0,stroke:#15803d,color:#000
    style G fill:#bbf7d0,stroke:#15803d,color:#000
    style I fill:#bbf7d0,stroke:#15803d,color:#000
    style J fill:#bae6fd,stroke:#0369a1,color:#000
```

---

## 11. Worked Problems

### Problem 1: YaRN frequency schedule

Take a toy RoPE base of 10,000, width 128 and training length 8,192. Extend to 131,072 tokens, so $s=16$. For each pair, compute $\lambda_i=2\pi\cdot10000^{2i/128}$, divide 8,192 by that wavelength, then apply §2.1.

| Pair $i$ | Wavelength | Training rotations | Ramp $\gamma_i$ | Frequency multiplier |
|---|---:|---:|---:|---:|
| 0 | 6.28 | 1,303.8 | 1 | 1 |
| 32 | 628.32 | 13.04 | 0.388 | 0.427 |
| 63 | 54,410.14 | 0.151 | 0 | 0.0625 |

Check the middle row. The ramp is $(13.04-1)/31\approx0.388$, giving $1/16+(15/16)\times0.388\approx0.427$. Only the slowest of these three pairs uses the full interpolation factor.

### Problem 2: NSA work per query

Use 131,072 earlier tokens. Form one summary per non-overlapping group of 64, select eight full blocks of 64 and use a 512-token recent window. Each query sees `2,048 + 512 + 512 = 3,072` score positions across the three branches. That is about 42.7 times fewer than full attention for this last query. Earlier causal queries have shorter histories. Applying this same ratio to an entire prefill or to elapsed time would be misleading.

### Problem 3: Ring attention latency

Eight workers share 1,048,576 tokens equally. Model a **dense unmasked** attention layer with 64 query heads, 8 KV heads, width 128 and two-byte cache elements. Assume each worker sustains 693 TFLOP/s and can send at 400 GB/s.

1. Each device holds 131,072 queries. Against an equally large KV chunk it needs $4\times64\times128\times131072^2\approx5.63\times10^{14}$ FLOPs for scores and values. That costs about 812 ms per worker per round. Each worker processes a different tile, so do not divide again by eight.
2. The packet holds $2\times8\times128\times131072\times2=536{,}870{,}912$ bytes. A hop takes about 1.34 ms.
3. With full overlap of seven hops, eight compute rounds take about 6.50 seconds for this layer. Causal masking can skip tiles and unbalance workers. The estimate is for the stated dense workload.

### Problem 4: KV budget for ten million tokens

Consider a hypothetical 48-layer full-attention model with four KV heads of width 128, one byte per element and 969 GB left for KV across the cluster. Its payload is `2 × 48 × 4 × 128 = 49,152` bytes/token. Ten million tokens need 491.52 GB. Two requests need 983.04 GB, so only one fits. A hybrid model with local layers needs the layer-by-layer count from §4.3 instead.

### Problem 5: Chunked prefill scheduling

Split 500,000 tokens into chunks of at most 2,048. The first 244 consume 499,712 tokens and the last 288 need a **245th chunk**. If exactly one separate 20 ms decode iteration runs between successive chunks, there are 244 gaps, or 4.88 seconds of added time. For a scheduler that mixes decode and prefill within one iteration, measure the mixed batch instead of adding separate times.

---

## 12. Key numbers reference

| Calculation | Result | Conditions |
|---|---:|---|
| GQA KV per token | 128 KiB / 320 KiB | 8B / 70B layouts at 16 bits |
| V3 compressed MLA | 68.625 KiB/token | Shared latent and rotary key at 16 bits |
| 70B GQA at one million / ten million tokens | 163.84 / 1,638.4 GB | 8-bit elements, full retention |
| One ring transfer | 0.671 ms | 65,536 positions, eight KV heads, 400 GB/s |
| Full / selective KV read in §9.3 | 10.24 / 1.28 ms | 16 TB/s aggregate, one eighth selected |
| iRoPE default pattern in §4 | 3 local, 1 global | Check checkpoint overrides |
| YaRN frequency factor for pair 63 | 1/16 | Problem 1 only |

---

## 13. References

1. Peng, B., Quesnelle, J., Fan, H., Shippole, E. "YaRN: Efficient Context Window Extension of Large Language Models." arXiv:2309.00071, 2023.
2. Ding, Y., Zhang, L.L., et al. "LongRoPE: Extending LLM Context Window Beyond 2 Million Tokens." arXiv:2402.13753, 2024.
3. Yuan, J., Gao, H., Dai, D., et al. "Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention." arXiv:2502.11089, 2025.
4. Lu, E., Jiang, Z., et al. "MoBA: Mixture of Block Attention for Long-Context LLMs." arXiv:2502.13189, 2025.
5. Liu, H., Zaharia, M., Abbeel, P. "Ring Attention with Blockwise Transformers for Near-Infinite Context." arXiv:2310.01889, 2023.
6. Su, J., Ahmed, M., Lu, Y., et al. "RoFormer: Enhanced Transformer with Rotary Position Embedding." NeuroComputing, 2024.
7. Chen, S., Li, J., et al. "Extending Context Window of Large Language Models via Positional Interpolation." arXiv:2306.15595, 2023.
8. Meta AI. "Llama 4 Model Card." 2025.

---

## 14. Navigation

| Direction | Link |
|-----------|------|
| Prerequisite | [Attention_Mechanisms](../L6_Algorithms_and_Models/02_Attention_Mechanisms.md) |
| Prerequisite | [KV_Cache](01_KV_Cache.md) |
| Prerequisite | [Modern_KV_Compression](02_Modern_KV_Compression.md) |
| Prerequisite | [Batching_and_Scheduling](03_Batching_and_Scheduling.md) |
| Next | [Production_Architecture](15_Production_Architecture.md) |
