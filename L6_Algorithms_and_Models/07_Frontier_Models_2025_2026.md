# Frontier Models 2025-2026 -- Architectural Survey

> **Layer:** L6.
> **Prerequisites:** [Transformer_Internals](01_Transformer_Internals.md), [Attention_Mechanisms](02_Attention_Mechanisms.md), [Modern_MoE](03_Modern_MoE.md), [Modern_Quantization_Frontier](06_Modern_Quantization_Frontier.md).
> **Hands off to:** [Reasoning_Models](../L7_Training_Stack/06_Reasoning_Models.md), [Production_Architecture](../L8_Inference_and_Serving/15_Production_Architecture.md).

---

## 0. Why this page exists

A serving plan starts with three questions. Which weights must be available? Which operations run for one token? What state stays live between steps? A model name rarely answers all three. For a hosted API, use documented input limits, returned usage, and timing events to estimate cost and latency.

**Review of December 27, 2026.** The Qwen4 walkthrough follows the released 35B-A3B checkpoint. The hosted-model sections use December API documentation. The earlier DeepSeek, Llama, Gemma, Mistral, and Kimi checkpoints remain worked architecture examples.

| Question | Where to start |
|---|---|
| Does sparse attention shrink the stored history? | [DeepSeek compressed context](#17-compressed-context-in-v4-pro-and-asymmetric-work-in-v41-flash), [Qwen4 block selection](#42-qwen4-sparse-attention) and [Kimi recurrent state](#103-hybrid-attention-in-kimi-k3-and-k31-pro) |
| Which parameters determine the weight budget? | [Gemma 4](#5-gemma-4-effective-and-active-parameters) and [Mistral Small 4](#9-mistral-small-4) |
| What evidence can I collect from a hosted model? | [Media and tool latency](#6-gpt-63-astra-and-video-inspection), [streaming](#7-claude-opus-56-and-streaming) and [video processing](#8-gemini-helium-and-video-processing) |

---

## 1. DeepSeek architecture from V3 to V4.1-Flash

Sections 1.1–1.6 derive the cache and routing costs of **DeepSeek-V3** (671B total, 37B active). Section 1.7 gives the V4-Pro and V4.1-Flash changes that affect these calculations. [DeepSeek-V3 report](https://arxiv.org/abs/2412.19437) · [V4-Pro model card](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro)

### 1.1 Architecture specification

| Parameter | Value |
|---|---|
| Total parameters | 671B |
| Active parameters per token | 37B |
| Layers | 61 |
| Hidden dimension | 7168 |
| Attention heads | 128 |
| KV heads (MLA latent) | 1 (compressed to $d_c = 512$) |
| MoE experts (routed) | 256 per layer |
| MoE experts (shared) | 1 per layer |
| Top-k routing | 8 |
| Context length | 128K |
| Positional encoding | RoPE (decoupled, $d_R = 64$) |
| Attention variant | MLA (Multi-head Latent Attention) |
| Training precision | FP8 native (E4M3 forward/backward) |
| Training tokens | 14.8T |

### 1.2 MLA (Multi-head Latent Attention)

MLA replaces the standard per-head K and V projections with a single low-rank latent compression. For each layer, instead of storing full K and V matrices per head:

$$c_{KV} = W_{DKV} \cdot x \quad \text{(latent, } d_c = 512\text{)}$$
$$k_R = \text{RoPE}(W_{KR} \cdot x) \quad \text{(decoupled rotary, } d_R = 64\text{)}$$

The conceptual reconstruction for one head is

$$K_h = [W_{UK}^h \cdot c_{KV} \;\| \; k_R], \quad V_h = W_{UV}^h \cdot c_{KV}$$

**KV cache per token per layer:** $(d_c + d_R) \times 2 \text{ bytes} = (512 + 64) \times 2 = 1152$ bytes in FP16.

**Across 61 layers**, 1,152 × 61 = 70,272 bytes per token before padding, page tables or allocator overhead. For comparison, a hypothetical 128-head dense cache storing separate 128-element keys and values at two bytes each uses 65,536 bytes per layer, or about 57× the MLA payload. The ratio depends on the chosen dense head dimensions.

During decode, the kernel can absorb the content key projection into the query projection and the value projection into the output path. [DeepSeek-V2 §2.1](https://arxiv.org/html/2405.04434#S2.SS1)

### 1.3 Fine-grained MoE with shared expert

Each MoE layer contains:

- **1 shared expert** -- always active, absorbs general-purpose computation.
- **256 routed experts** with intermediate width 2,048 each.
- **Top-8 routing** with sigmoid gating (not softmax).

$$\text{output} = \text{FFN}_{\text{shared}}(x) + \sum_{i \in \text{top-8}} g_i \cdot \text{Expert}_i(x)$$

For each token, add a balancing bias to each sigmoid affinity before selecting routed experts. Normalize the selected original affinities for the mixture, then apply the configured scale. At the end of the training step, decrease overloaded experts' biases by $\gamma$ and raise underloaded experts' biases by $\gamma$. A small sequence-level auxiliary loss also discourages extreme imbalance. [DeepSeek-V3 §2.1.2](https://arxiv.org/html/2412.19437#S2.SS1.SSS2)

### 1.4 Multi-Token Prediction (MTP)

One auxiliary prediction head predicts token $t+2$ during training. At inference, the MTP head provides speculative draft tokens verified by the main model's next forward pass -- built-in speculative decoding with no separate draft model.

Measure acceptance on the target prompt and sampling distribution. Batching and verification overhead determine how many accepted draft tokens turn into a latency gain.

### 1.5 FP8 mixed-precision training

DeepSeek-V3 uses E4M3 FP8 inputs for the main linear-layer forward, activation-gradient, and weight-gradient matrix multiplies. Sensitive components such as attention operators, normalization, MoE gates, and the output head use higher precision. Master weights and accumulated gradients are FP32, while the AdamW moments are BF16.

1. For a forward projection, derive one activation scale per token per 128 input channels and one weight scale per 128×128 block.
2. Multiply the FP8 inputs on Tensor Cores. Along the reduction axis, promote partial sums at 128-element intervals.
3. Multiply each promoted sum by the two scales for its group, then add it to the FP32 accumulator. A raw partial sum of 20 with scales 1/4 and 1/2 contributes 2.5. A second group with different scales must be rescaled independently before addition.

This lets a high-magnitude group use its own scale and limits the length of lower-precision accumulation. [DeepSeek-V3 report §3.3](https://arxiv.org/html/2412.19437#S3.SS3)

### 1.6 Serving implications

| Factor | Consequence |
|---|---|
| MLA (70,272 bytes/token at two bytes per element) | budget cache capacity independently from weights and runtime |
| 256 routed experts in each of 58 MoE layers | first three V3 feed-forward layers are dense |
| Top-8 routing | traffic depends on distinct remote destination ranks and dispatch packing |
| MTP head | Continuous batching must handle speculative verify/rollback |
| FP8 native | Default serving precision is FP8; no post-training quantization needed |
| 37B active / 671B total | Compute cost of a 37B model; memory cost of a 671B model |

---

### 1.7 Compressed context in V4-Pro and asymmetric work in V4.1-Flash

#### V4-Pro shrinks the history and then decides what to read

In **compressed sparse attention (CSA)**, a learned compressor combines short groups of tokens into history entries. The report's CSA uses groups of four and overlapping inputs to the compressor. For each query, the Lightning Indexer scores compressed candidates and returns the highest-scoring indices. The main attention kernel gathers those entries and also sees recent uncompressed tokens through a sliding window. The indexer scores and the main attention scores are different computations. Store the compressed history even when a particular query reads only a subset.

In **heavily compressed attention (HCA)**, the compressor combines non-overlapping groups of 128 tokens. Main attention sees the entire much shorter compressed history, together with the recent window. There is no sparse indexer in this branch. V4 combines these layer types. [DeepSeek-V4 technical report §2.3](https://arxiv.org/html/2606.19348#S2.SS3) · [V4-Pro configuration](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/config.json)

**Worked cache trace.** Take 4,096 historical tokens, with all groups complete. The structural history count is $4096/4=1024$ compressed rows for a CSA layer or $4096/128=32$ for an HCA layer, before the local window, indexer state and allocator overhead. Suppose the CSA query selects 512 entries. That query reads 512 main compressed rows while the layer still needs to retain 1,024 for future queries. Changing the selection to 256 affects gather and attention work without changing the resident compressed history. Changing the group size affects storage. These counts describe rows, so multiply by the bytes of the layout actually stored in each layer before estimating HBM use.

#### V4.1-Flash shares state across layers and shifts prefill work

The causal encoder–decoder runs the input through its encoder to compute the context used by decoder global attention. The decoder can consume that global state without running its whole stack over most prompt positions. Decoder-local sliding-window state is prepared with bounded replay of recent positions. DeepSeek reports 8B active parameters per input token on the prefill path and 16B per output token on decode. Track the two phases independently when measuring cost.

The revised sparse attention separates ownership of stored state from ownership of selections. In **Full** mode, form main KV, indexer keys, and top-k indices. In **Reindex** mode, use the existing main KV and indexer keys, but rescore and generate new indices. In **Reuse** mode, consume the main KV and the newest matching indices. Each mode still computes the layer's main query and local attention state. [DeepSeek-V4.1-Flash technical report §§2.2–2.3 and Figure 4](https://arxiv.org/html/2609.19969#S2)

**Worked layer trace.** For a toy four-layer sequence `Full → Reindex → Reuse → Full`, retain two sets of global KV and indexer keys and compute three top-k selections. The Reuse layer reads the Reindex layer's selection from the first Full layer's cache. Changing Reindex to Reuse reduces the number of selections to two while keeping two sets of global KV. That distinction is the reason to account for history storage and selection compute independently.

## 2. DeepSeek-R1 (Reasoning via Long-CoT RL)

R1 is not a new architecture -- it is DeepSeek-V3 pushed through a multi-stage reinforcement learning pipeline that produces models capable of extended chain-of-thought reasoning.

### 2.1 Training pipeline

DeepSeek first trained R1-Zero starting directly from the V3 base with reinforcement learning. R1 is the separate model trained with the following recipe.

1. Supervised fine-tuning on curated cold-start traces gives the first policy a consistent response style.
2. Reasoning reinforcement learning improves the policy on prompts that can be scored with verifiable rewards.
3. Generate multiple responses from that checkpoint and filter them for correctness and readability. Combine retained reasoning samples with non-reasoning samples for another supervised dataset.
4. Run a second reinforcement-learning stage that includes broad helpfulness and safety preferences.

The authors use supervised training on the curated data to create smaller distilled models as a separate training path. See the [worked R1 pipeline in Training Stack](../L7_Training_Stack/06_Reasoning_Models.md#32-follow-one-prompt-through-training) and the [DeepSeek-R1 report §§2–3](https://arxiv.org/html/2501.12948#S3).

### 2.2 GRPO (Group Relative Policy Optimization)

GRPO eliminates the critic model required by PPO. Instead of estimating $V(s)$ with a separate network:

- Sample a group of $G$ completions $\{y_1, \ldots, y_G\}$ for prompt $q$.
- Score each with a reward function to get $\{r_1, \ldots, r_G\}$.
- Compute relative advantages via group normalization:

$$\hat{A}_i = \frac{r_i - \mu(\mathbf{r})}{\sigma(\mathbf{r})}$$

The GRPO loss:

$$\mathcal{L}_{GRPO}(\theta) = \mathbb{E}_{q, \{y_i\}} \left[ \frac{1}{G} \sum_{i=1}^{G} \min\left( \rho_i \hat{A}_i, \; \text{clip}(\rho_i, 1-\epsilon, 1+\epsilon) \hat{A}_i \right) - \beta \, D_{KL}(\pi_\theta \| \pi_{ref}) \right]$$

where $\rho_i = \pi_\theta(y_i|q) / \pi_{old}(y_i|q)$.

**Memory savings:** 2 model copies (policy + reference) instead of 4 (policy, reference, reward, critic). Critical for RL on 671B parameters.

### 2.3 Serving implications

For an R1 run, record prompt, reasoning, and answer lengths separately. Every generated token needs model work. A decoder that retains the full history also holds all preceding KV until the request finishes. The [reasoning chapter](../L7_Training_Stack/06_Reasoning_Models.md#72-kv-cache-pressure) derives the memory slope and the effects of replication.

## 3. Llama 4 Scout and Maverick

Meta reports 17B active parameters for both models. Scout has 109B total with 16 routed experts and a 10M-token context limit. Maverick has 400B total with 128 routed experts and a 1M-token limit. With two bytes per parameter, the simple weight budgets are 218 GB and 800 GB. The active count alone hides that difference. [Meta Llama 4 model card](https://huggingface.co/meta-llama/Llama-4-Scout-17B-16E-Instruct)

A vision encoder and projector convert image features into inputs to the language backbone. Within that backbone, iRoPE interleaves layers that apply rotary position encoding with layers that omit it. In the Transformers reference configuration, the default interval is four. A toy stack of twelve layers following that default has nine RoPE layers and three NoPE layers. Check the actual layer list and attention mask before allocating KV. [Llama 4 implementation and configuration](https://huggingface.co/docs/transformers/en/model_doc/llama4)

## 4. Qwen hybrid decoders

### 4.1 Read the checkpoint layout

For Qwen3.5-397B-A17B, each four-layer unit has three Gated DeltaNet layers and one gated attention layer. Fifteen repetitions give 45 recurrent layers and 15 attention layers. Its MoE picks ten routed experts out of 512 and includes a shared expert. Qwen4-35B-A3B repeats a different unit ten times. Its 30 recurrent layers are interleaved with ten **sparse** attention layers. Each MoE uses eight routed experts out of 256 plus one shared expert. [Qwen3.5 model card](https://huggingface.co/Qwen/Qwen3.5-397B-A17B) · [Qwen4 model card](https://huggingface.co/Qwen/Qwen4-35B-A3B)

### 4.2 Qwen4 sparse attention

Full attention reads a key and value for every eligible earlier token. Qwen Sparse Attention (QSA) first ranks coarser groups, then reads individual tokens from the selected groups. The indexer uses its own keys.

1. Form consecutive blocks of four positions and average the index keys in each completed block. Keep the unfinished tail accessible.
2. Score the completed blocks for the current query and retain up to 512. Expand each selected block ID into its four token positions.
3. Attend to those positions and the unfinished tail with the full attention projections. Each Gated DeltaNet layer instead carries forward its own fixed-size recurrent state. [Qwen4 launch walkthrough and implementation notes](https://huggingface.co/blog/qwen4)

**Worked selection.** With 4,099 available positions, the indexer sees 1,024 complete blocks and a tail of three. If it selects 512 blocks, the attention step reads $512 \times 4 + 3 = 2{,}051$ positions. With only 1,027 available positions, all 256 complete blocks can fit alongside the three tail tokens. A cap on selected positions bounds the fine attention work. The index still needs candidates from earlier history, and a different query may select a previously skipped block.

**What happens to the weight budget?** The checkpoint card lists about 35B main parameters, plus about 20B n-gram embedding and 2B multi-token prediction parameters. At two bytes per parameter, the rounded main and n-gram counts alone imply 110 GB, with another 4 GB if the MTP weights are loaded at that precision. A token consults a small set of embedding rows keyed by its recent history. Measure table placement and lookup traffic separately from the expert matmuls. This distinction also affects [packing several training rollouts into a tree](../L7_Training_Stack/05_Modern_Post_Training.md#91-tree-packing-for-asyncgrpo).

## 5. Gemma 4 effective and active parameters

Google's **E2B** and **E4B** use per-layer token embedding tables. Their total counts including embeddings are 5.1B and 8B, with effective counts of 2.3B and 4.5B. The **26B A4B** MoE has 25.2B total parameters and activates 3.8B per token. **12B Unified** projects image patches and audio input directly into the decoder embedding space. The **31B** dense model uses a vision encoder. [Google Gemma 4 model card, architecture tables](https://gemma.ai/models/gemma-4/model-card/)

Gemma 4 interleaves sliding-window and global attention. The window is 512 on the two E variants and 1,024 on 12B Unified, 26B A4B, and 31B. For a local layer with window 1,024, doubling a long sequence from 8,192 to 16,384 tokens leaves the live local window at 1,024. A full-history layer doubles its position count. To turn positions into bytes, inspect the per-layer head widths and whether the runtime shares key and value storage.

## 6. GPT-6.3 Astra and video inspection

The Responses API supports direct audio input and a video inspection tool for GPT-6.3 Astra. A recording can therefore cause additional work between input submission and the first answer token. In a trace, mark the time of the tool request, when the frames return, and the first visible answer. If these three events occur at 0.4, 1.1, and 1.5 seconds from submission, the tool interval occupies 0.7 of the 1.5 seconds. The remaining 0.8 seconds includes all other work on the observed path. [GPT-6.3 Astra model documentation](https://developers.openai.com/api/docs/models/gpt-6.3-astra)

## 7. Claude Opus 5.6 and streaming

Anthropic's December 21 release notes explain that Opus 5.6 sends thinking summaries after the reasoning phase completes. Record the first stream event, the first summary, and the first visible answer separately. A client that treats a summary as its progress heartbeat can appear idle while the request is active. Track elapsed time from submission, and compare answer latency using the same event definition across versions. [Claude Platform release notes](https://platform.claude.com/docs/en/release-notes/overview)

## 8. Gemini Helium and video processing

Google released `gemini-helium` on December 18. In automatic video mode the server can use static processing for short clips and agentic processing for longer recordings. Benchmark the same question over several clip lengths and log model ID, processing mode, token usage, tool activity, and wall time. A change in the processing path can produce a change in latency slope as clips get longer. [Gemini API changelog](https://aistudio.google.com/docs/changelog#12-18-2026)

## 9. Mistral Small 4

The Small 4 card lists 119B parameters, about 6.5B active per token, and four routed experts selected from 128. Its optional EAGLE head proposes tokens for verification. Budget the main weights, any drafter weights, and request state separately. At two bytes per parameter the full main model is roughly 238 GB. Multiplying just the 6.5B active count by two gives 13 GB, which excludes the inactive paths that other tokens can select. [Mistral Small 4 model card](https://huggingface.co/mistralai/Mistral-Small-4-119B-2603)

## 10. Kimi

### 10.1 What changes across hybrid layers

A recurrent update has a fixed-size state for each active sequence. An attention layer can keep a growing set of addressable positions even when each query reads a sparse subset. A hybrid deployment needs both kinds of storage.

### 10.2 Serving implications

For a fixed number of sequences, compare memory at two or more sequence lengths. The slope estimates the per-token cache cost. The intercept includes recurrent state and fixed allocations. Hold model placement and allocator configuration fixed when comparing runs.

### 10.3 Hybrid attention in Kimi K3 and K3.1 Pro

Moonshot's K3 uses recurrent Kimi Delta Attention (KDA) alongside gated multi-head latent attention. K3.1 Pro uses 69 KDA layers and replaces the 24 gated MLA layers with gated DeepSeek Sparse Attention (DSA) layers. During decode the two layer types retain different state. [Kimi K3 report](https://arxiv.org/html/2607.24653) · [K3.1 Pro model card](https://huggingface.co/moonshotai/Kimi-K3.1-Pro)

1. **KDA layers update a per-sequence matrix.** For one head, decay the previous state using a per-key-dimension gate. Read the old association for the current key, subtract that prediction from the incoming value, and write a gated correction. The query reads the updated matrix. This state has a fixed shape for a fixed model. Its size per active sequence is independent of the number of earlier tokens.
2. **Gated DSA layers select from token-indexed history.** An indexer scores prior positions and supplies a sparse selection for the current query. The engine retains token-indexed state for future selections. Reducing the number of attended positions can reduce query work even when retained history still grows with context. [Kimi Linear §3 for the delta update](https://arxiv.org/html/2510.26692#S3) · [vLLM's K3.1 Pro cache walkthrough](https://vllm.ai/blog/2026-11-04-kimi-k31-pro)

**Worked memory slope.** Suppose each KDA layer uses 256 KiB of recurrent state per sequence and each DSA layer stores 256 bytes per history token including its index payload. These are illustrative layout sizes. The KDA portion is $69\cdot256$ KiB $=17.25$ MiB. At 4,096 tokens the DSA portion is $24\cdot4096\cdot256$ bytes $=24$ MiB, for 41.25 MiB total before allocator overhead. At 8,192 tokens the KDA state stays at 17.25 MiB and the DSA portion grows to 48 MiB, totaling 65.25 MiB. Hold active sequences fixed and sweep context length to measure that slope. A separate batch-size sweep reveals fixed state per sequence and allocator rounding.

## 11. Cross-model comparison

| Model | What grows with sequence length? | What to measure separately |
|---|---|---|
| DeepSeek-V3 | Latent and positional key at each layer | Replication across ranks |
| DeepSeek-V4-Pro | Compressed context at layer-specific rates | Local window and index state |
| Qwen4-35B-A3B | Candidate blocks and addressable history in QSA layers | Recurrent state and n-gram lookup traffic |
| Gemma 4 | Global context, plus local windows until full | Unified KV layout and embedding tables |
| Kimi K3.1 Pro | Sparse attention history and index | Fixed KDA state per sequence |

## 12. Follow the latency cost

On a prefill trace, attribute time to projections, history indexing, attention, expert dispatch, and expert compute. On decode, measure those same stages at several context lengths and active batch sizes. A sparse attention layer can spend less time on selected KV reads and more time on indexing as the history grows. Count both stages before extrapolating.

## 13. Compare checkpoints at a fixed workload

Replay a fixed set of prompts with the same answer-quality criterion and generation limits. Keep prompt length, output length, cache hits, and any tool calls in the trace. For a hosted API, report observed usage and the dated price schedule. For a self-hosted checkpoint, include the number and type of accelerators, precision, parallelism, and achieved request rate. A cost per successful task uses all attempted requests in the numerator and only successful completions in the denominator.

For example, suppose two runs each attempt 100 tasks. A spends 12 units and succeeds 80 times. B spends 13 units and succeeds 90 times. A costs 0.15 per success and B costs about 0.144. Check the latency target separately before choosing a deployment.

---

## 14. Worked problems

**Problem 1.** *Estimate the KV cache memory required to serve DeepSeek-V3 at batch size 64 and context length 32K.*

At 70,272 bytes/token, the raw KV payload for 32,768 tokens is 2.145 GiB per sequence and 137.25 GiB for 64 sequences. Weights need their own budget. Even a one-byte-per-parameter estimate for 671B weights is 671 GB, already larger than eight 80 GB GPUs before KV or temporary buffers.

**Problem 2.** *How much state can a long context consume?*

Take a toy full-history layout at 200,000 bytes per token. Ten million positions consume $200{,}000\cdot10^7=2$ TB in decimal units. For a real model such as Scout, inspect the chunking rules and compute the number of live positions at each layer before applying that estimate.

**Problem 3.** *How much spare capacity does one unusually long response need?*

With 100,000 payload bytes per token, 16 sequences of 30,500 tokens each occupy 48.8 GB. If one grows to 200,000 tokens, it adds 169,500 tokens or 16.95 GB. The batch now needs 65.75 GB, before metadata. An engine that admitted the batch into a 60 GB pool would need to reclaim at least 5.75 GB or move work elsewhere.

**Problem 4.** *How much inter-rank expert dispatch traffic does one V3 token generate at EP=8?*

A BF16 hidden vector of width 7,168 occupies 14,336 bytes. Eight expert choices may include local experts and several experts on the same destination rank. An implementation that packs one vector per remote rank sends between zero and seven remote copies, or up to 100,352 bytes for dispatch. One that sends one copy per expert can send eight copies, or 114,688 bytes. Return traffic is additional. Measure distinct destinations and dispatch payload per rank on the real routing trace before dividing by usable network bandwidth.

**Problem 5.** *What can a local-window cache save?*

Suppose five local layers and one global layer store equal bytes per position. Use a 1,024-token local window and 131,072 tokens of context. A window-aware cache holds $5\cdot1{,}024+131{,}072=136{,}192$ token-layer entries. Full retention would require $6\cdot131{,}072=786{,}432$. The toy layout therefore retains 17.32% of the entries. For an actual Gemma checkpoint, use its layer map and per-layer byte counts.

---

**Up the stack:** [Reasoning_Models](../L7_Training_Stack/06_Reasoning_Models.md) for the full RL pipeline, [Production_Architecture](../L8_Inference_and_Serving/15_Production_Architecture.md) for serving these models at scale.
**Down the stack:** [Transformer_Internals](01_Transformer_Internals.md), [Attention_Mechanisms](02_Attention_Mechanisms.md), [Modern_MoE](03_Modern_MoE.md), [Modern_Quantization_Frontier](06_Modern_Quantization_Frontier.md).
