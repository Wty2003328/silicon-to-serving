# L6 — Algorithms & Model Architectures

> The layer where kernel operations (L5) become **model algorithms**: how attention works, how transformers are structured, how MoE routing distributes computation, how quantization maps continuous weights to discrete codes, and what the frontier models of 2025-2026 actually look like inside. L6 is the algorithmic core — every serving optimization in L8 and every training strategy in L7 derives from the architectural decisions catalogued here.

---

## Scope of this layer

L6 covers the **model-level algorithms and architectures** used in modern large language models and multimodal models.

1. **Transformer internals** — the full forward pass: embedding, multi-block transformer, unembedding. Attention block, FFN block, normalization (LayerNorm, RMSNorm), positional encodings (sinusoidal, RoPE, ALiBi, NoPE).
2. **Attention mechanisms** — scaled dot-product, MHA, MQA, GQA, MLA (DeepSeek V2/V3). Online softmax derivation. KV cache size formulas per variant.
3. **Mixture-of-Experts** — gating, top-k routing, load balance loss, aux-loss-free balancing (DeepSeek V3), shared experts, fine-grained experts, EP at NVL72/Helios scale.
4. **State-space models and hybrids** — Mamba/Mamba-2 SSM derivation, RWKV-7, Jamba/Zamba hybrid stacks, serving tradeoffs vs transformers.
5. **Quantization** — INT8/INT4 quantization, PTQ, GPTQ, AWQ, SmoothQuant. Per-tensor / per-channel / per-group. Quantization error bounds.
6. **Modern quantization frontier** — FP8 (E4M3/E5M2), FP6, FP4 (E2M1), MXFP4, NVFP4, SpinQuant, calibration pipelines, Transformer Engine v2.
7. **Frontier models 2025–2026** — compare published checkpoint designs and dated hosted API features. The December 27, 2026 review covers Qwen4, GPT-6.3 Astra, Claude Opus 5.6, and Gemini Helium.

L6 explicitly does **not** cover kernel implementations (→ L5), training infrastructure (→ L7), or serving systems (→ L8).

Note: Reasoning_Models has been moved to L7 (it is primarily a post-training story).

---

## Pages (read in order)

1. [Transformer_Internals](01_Transformer_Internals.md) — the complete transformer forward pass, block structure, normalization, positional encodings. Foundational for everything that follows.
2. [Attention_Mechanisms](02_Attention_Mechanisms.md) — scaled dot-product through MLA. Online softmax derivation. KV cache size per variant.
3. [Modern_MoE](03_Modern_MoE.md) — gating, routing, load balancing, shared experts, DeepEP, EP scaling.
4. [State_Space_Models_and_Hybrids](04_State_Space_Models_and_Hybrids.md) — Mamba SSM, RWKV-7, hybrid architectures.
5. [Quantization](05_Quantization.md) — integer quantization methods: PTQ, GPTQ, AWQ, SmoothQuant, error bounds.
6. [Modern_Quantization_Frontier](06_Modern_Quantization_Frontier.md) — FP8, FP4, NVFP4, MX formats, Transformer Engine.
7. [Frontier models](07_Frontier_Models_2025_2026.md) — work through [Qwen4 block selection](07_Frontier_Models_2025_2026.md#42-qwen4-sparse-attention), hybrid state growth, and API timing.

---

## What L6 hands off to L7 and above

| L6 fact | Higher-layer consequence |
|---|---|
| DeepSeek-V3 MLA uses 70,272 bytes per token at two bytes per element | Include both the latent and the positional key before accounting for sharding |
| MoE top-k routing | Expert parallelism can require dispatch and combine traffic between ranks |
| FP8 E4M3 has a maximum finite magnitude of 448 | Choose a scaling recipe and measure clipping on the intended distribution |
| RoPE scaling changes positional phases | Validate retrieval at the intended context length |
| GQA uses fewer KV heads | The raw KV ratio relative to MHA is the query-to-KV head ratio for matched widths |
| A recurrent layer maintains state of fixed shape | Hybrid models also retain the history needed by their attention layers |
| Qwen4 selects token groups before fine attention | Measure indexer work and KV residency alongside the selected token count |

---

## Reading order

Top-down: Index -> Frontier_Models_2025_2026 for the landscape -> back to Transformer_Internals for depth.

Strict bottom-up: Transformer_Internals -> Attention_Mechanisms -> Modern_MoE -> State_Space_Models -> Quantization -> Modern_Quantization_Frontier -> Frontier_Models.

After this layer, ascend to [L7 — Training Stack](../L7_Training_Stack/00_Index.md).

