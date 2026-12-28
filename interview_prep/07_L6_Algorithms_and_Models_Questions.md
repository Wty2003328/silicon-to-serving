# L6 — Algorithms and Models: Interview Questions

Use these worked problems to practice parameter counts, KV capacity, attention layouts, and the difference between arithmetic cost and measured throughput.

---

## Transformer Internals — The Complete Forward Pass

*From [Transformer_Internals.md](../L6_Algorithms_and_Models/01_Transformer_Internals.md)*

### Problem 1: KV Cache Size for a New Model

**Question.** A new model has $L=64$ layers, $D=6144$, $H=48$ query heads, $K=6$ KV heads, $d_h=128$, context length $T = 32768$. Compute the KV cache size per request in FP16 and in FP8.

**Solution.** Per token per layer, the KV cache stores $K$ key vectors and $K$ value vectors, each of dimension $d_h$:

$$\text{bytes}_{\text{per-token-per-layer}} = 2 \times K \times d_h \times \text{dtype\_size}$$

In FP16 (2 bytes):

$$= 2 \times 6 \times 128 \times 2 = 3\,072 \text{ bytes/token/layer}$$

Over all layers and context:

$$\text{KV}_{\text{FP16}} = 3\,072 \times 64 \times 32\,768 = 6{,}442{,}450{,}944\ \text{bytes}=6\ \text{GiB}$$

In FP8 (1 byte):

$$\text{KV}_{\text{FP8}} = 2 \times 6 \times 128 \times 1 \times 64 \times 32\,768 = 3{,}221{,}225{,}472\ \text{bytes}=3\ \text{GiB}$$

**Follow-up.** Each KV head serves $48/6=8$ query heads. Counting query heads instead would overstate this GQA payload eightfold. In [MLA](../L6_Algorithms_and_Models/02_Attention_Mechanisms.md#57-worked-mla-derivation--compression-ratio-calculation), count the stored vectors directly. A 512-element latent and 64-element positional key at two bytes each use $576\cdot2=1{,}152$ bytes per layer per token. Keeping this question's layer and token counts for comparison gives 2.25 GiB. These are payloads before scales, page rounding and any replication.

---

### Problem 2: Derive the Parameter Count for Llama-3-8B

**Question.** Llama-3-8B has $L=32$, $D=4096$, $H=32$, $K=8$, $d_h=128$, $d_{\text{ff}}=14336$, $V=128256$. Derive the total parameter count and verify it is approximately 8B.

**Solution.** Per block:

- Q projection: $D \times H d_h = 4096 \times 4096 = 16.78\text{M}$
- K projection: $D \times K d_h = 4096 \times 1024 = 4.19\text{M}$
- V projection: $D \times K d_h = 4096 \times 1024 = 4.19\text{M}$
- Output projection: $H d_h \times D = 4096 \times 4096 = 16.78\text{M}$
- Attention subtotal: $41.94\text{M}$

- Gate projection: $D \times d_{\text{ff}} = 4096 \times 14336 = 58.72\text{M}$
- Up projection: $D \times d_{\text{ff}} = 4096 \times 14336 = 58.72\text{M}$
- Down projection: $d_{\text{ff}} \times D = 14336 \times 4096 = 58.72\text{M}$
- FFN subtotal: $176.16\text{M}$

- RMSNorm gains: $2 \times D = 2 \times 4096 = 0.008\text{M}$

- Per-block total: $41.94\text{M} + 176.16\text{M} + 0.008\text{M} = 218.1\text{M}$

Use unrounded counts for the final sum. Each block has 41,943,040 attention parameters, 176,160,768 FFN parameters and 8,192 normalization gains. Across 32 blocks this gives $32\cdot218{,}112{,}000=6{,}979{,}584{,}000$.

The input embedding and the untied output head each contain $128256\cdot4096=525{,}336{,}576$ parameters. The final RMSNorm adds 4,096 more.

$$6{,}979{,}584{,}000+2\cdot525{,}336{,}576+4096=8{,}030{,}261{,}248.$$

A tied head would remove one vocabulary matrix. Check the checkpoint's `tie_word_embeddings` setting before counting it twice.

---

### Problem 3: Decode Throughput on H100

**Question.** Can one 80 GB H100 SXM serve a 70.6B model with FP8 weights and FP8 KV, 64 active sequences and 4,096 cached tokens per sequence? Estimate a bandwidth ceiling for a smaller batch. Use 80 layers, eight KV heads and head width 128.

**Solution.** First check residency. Weights alone take 70.6 GB at one byte per parameter. One sequence uses $2\cdot80\cdot8\cdot128\cdot4096=671{,}088{,}640$ bytes. Use decimal GB throughout this problem.

At batch 64 the cache adds 42.95 GB. The total is 113.55 GB before scales, activations and runtime buffers. This exceeds the [H100 SXM capacity](https://www.nvidia.com/en-us/data-center/h100/), so a single-device resident throughput estimate for that batch would be misleading.

At batch eight the same calculation gives $70.6+8\cdot0.67109=75.97$ GB. Check whether the remaining 4.03 GB covers runtime needs and future growth. Assuming it does, reading the weights once per step and all eight histories at 3.35 TB/s takes at least $75.97/3350=0.02268$ seconds in this model. Eight output tokens per step imply roughly 353 tokens/s aggregate or 44 tokens/s per request. Measure actual bandwidth, computation and sampling to estimate sustained rates.

---

### Problem 4: RoPE Rotation Dimension Analysis

**Question.** For a model with $d_h = 128$ and RoPE base 10000, derive the rotation angles for positions $m = 0, 100, 10000$ at dimension pair $i = 0$ (highest frequency) and $i = 63$ (lowest frequency). Which frequencies change when the RoPE base increases?

**Solution.** Base angles:

$$\theta_0 = 10000^{-0/128} = 10000^{0} = 1.0$$

$$\theta_{63} = 10000^{-126/128} = 10000^{-0.984375} \approx 1.15478 \times 10^{-4}$$

Rotation angles in radians:

| Position | $\angle_{i=0} = m \cdot \theta_0$ | $\angle_{i=63} = m \cdot \theta_{63}$ |
|---|---|---|
| $m=0$ | 0 | 0 |
| $m=100$ | 100 rad (15.9 full rotations) | 0.01155 rad (0.66 deg) |
| $m=10000$ | 10000 rad (1591 rotations) | 1.15478 rad (66.2 deg) |

**Extrapolation.** Pair zero rotates at one radian per position for every base because its exponent is zero. Pair 63 has wavelength $2\pi/\theta_{63}\approx54{,}410$ positions. In an 8,192-position training window its maximum relative angle was about 0.946 radians. At relative distance 10,000 that angle reaches 1.155 radians, outside the training range for that pair. Increasing the base slows pairs with $i>0$, especially those with large $i$. Judge the combined set of frequencies when reasoning about relative positions.

**Follow-up on Llama 4 iRoPE.** In the [Transformers default configuration](https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama4/configuration_llama4.py#L158-L178), three chunked RoPE layers precede one global NoPE layer. Over eight layers, numbers 4 and 8 use full causal attention. With 8,192-position chunks, zero-based position 8,192 starts a new chunk. Within a chunked layer it can attend only to itself at that point. In layer 4 it can attend to all 8,193 positions through itself. Check explicit layer maps and masks in the deployed checkpoint.

---

### Problem 5: FLOP Comparison — Dense vs. MoE

**Question.** [DeepSeek-V3](../L6_Algorithms_and_Models/07_Frontier_Models_2025_2026.md#11-architecture-specification) has 671B total and 37B active parameters per token. For four prompts of 2,048 tokens, compare the parameter-multiply work with a hypothetical 671B dense model. Can eight 80 GB H100s hold either model in FP8? Estimate the time assuming a sufficiently large fleet sustains 3,960 TFLOP/s on both workloads.

**Solution.** (a) Active FLOPs for MoE:

$$\text{FLOPs}_{\text{MoE}} = 2 \times P_{\text{active}} \times B \times S = 2 \times 37\text{B} \times 4 \times 2048 = 606.208 \text{ TFLOPs}$$

(b) Hypothetical 671B dense:

$$\text{FLOPs}_{\text{dense}} = 2 \times 671\text{B} \times 4 \times 2048 = 10\,993.664\ \text{TFLOPs}$$

The active-weight estimate gives $606.208/10993.664\approx5.51\%$ of the dense arithmetic. It excludes attention over the prompt and communication.

(c) Eight devices offer $8\cdot80=640$ GB. The FP8 weight payload alone is about 671 GB for either model. The smaller active count reduces arithmetic per token, but the router can eventually select any expert. For an evenly sharded deployment on 16 devices, the raw weight budget becomes $671/16=41.94$ GB per rank.

At the assumed sustained aggregate rate the arithmetic takes $606.208/3960=0.153$ s for the MoE and $10993.664/3960=2.78$ s for the dense model. Compare actual kernel utilization, routing skew and exposed [dispatch and combine time](../L6_Algorithms_and_Models/03_Modern_MoE.md#73-deepep-dispatch-and-combine) before predicting wall-clock speedup.
