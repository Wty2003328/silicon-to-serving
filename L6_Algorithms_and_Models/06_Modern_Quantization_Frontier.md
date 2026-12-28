# Modern Quantization Frontier — FP8, FP4, and Beyond

> **Layer:** L6.
> **Prerequisites:** [Quantization](05_Quantization.md), [FP_Unit_Design](../L2_Digital_Design_for_AI/02_FP_Unit_Design.md), [Blackwell_Architecture](../L3_Microarchitecture/04_Blackwell_Architecture.md).
> **Hands off to:** [Frontier_Models_2025_2026](07_Frontier_Models_2025_2026.md), [Inference_Frameworks](../L8_Inference_and_Serving/08_Inference_Frameworks.md).

---

## 0. Why this page exists

Every generation of AI hardware doubles down on one question: *how few bits can you spend per multiply?* FP16 ruled Ampere; FP8 ruled Hopper; FP4 rules Blackwell. The next generation will chase FP3 or sub-FP4 block codes. But the story is not just "fewer bits = faster hardware." The algorithmic challenge is ferocious: at 4 bits per element you have exactly 16 representable values, and a single outlier channel can saturate the entire codebook.

This page covers the **full stack** of modern low-bit quantization: the number formats (FP8 E4M3 / E5M2, FP6 encodings, FP4 / MXFP4 / NVFP4), the OCP Microscaling (MX) standard, learned rotation methods (SpinQuant), calibration pipelines, Transformer Engine v2's runtime scaling, and accuracy benchmarks across all formats. Every format is derived from its bit encoding; every throughput claim is grounded in the multiplier-area model from [FP_Unit_Design](../L2_Digital_Design_for_AI/02_FP_Unit_Design.md).

---

## 1. FP8: the two-encoding split

The [FP8 proposal](https://arxiv.org/abs/2209.05433) describes two common encodings. Check the exact variant used by the kernel. For either format a normal magnitude is $(1+M/2^m)2^{E-b}$ with fraction field $M$, fraction width $m$ and bias $b$. At exponent field zero, use $(M/2^m)2^{1-b}$ instead.

### 1.1 E4M3: 4 exponent bits, 3 mantissa bits

Bias is 7. In E4M3FN the all-ones exponent with fraction `111` represents NaN. The largest finite value therefore uses fraction `110`. Its magnitude is $(1+6/8)2^{15-7}=448$. The smallest normal is $2^{-6}$ and the smallest positive subnormal is $2^{-9}$. Between 1 and 2 the spacing is $1/8$.

### 1.2 E5M2: 5 exponent bits, 2 mantissa bits

Bias is 15. Exponent 31 represents infinities and NaNs. The largest finite magnitude is $(1+3/4)2^{30-15}=57{,}344$. The smallest normal is $2^{-14}$ and the smallest positive subnormal is $2^{-16}$. Between 1 and 2 the spacing is $1/4$. This extra exponent bit accommodates larger gradients at the cost of coarser rounding.

### 1.3 Why two encodings instead of one

A single FP8 encoding cannot simultaneously offer large dynamic range *and* reasonable precision. With 8 total bits ($1$ sign + $e$ exponent + $m$ mantissa, $e + m = 7$), the range-precision tradeoff is:

| $(e, m)$ | Max representable | Rel. precision |
|---|---|---|
| (4, 3) E4M3 | $\pm 448$ | 12.5% |
| (5, 2) E5M2 | $\pm 57\,344$ | 25% |



In a mixed FP8 recipe, choose E4M3 for finer spacing near 1 and E5M2 when the available range matters more. Check actual tensor statistics before assigning a format.

---

## 2. FP6: the awkward middle child

FP6 occupies a research niche between FP8 and FP4. Several encodings have been explored:

| Encoding | $e$ | $m$ | Bias | $V_{\max}$ | Rel. precision | Notes |
|---|---|---|---|---|---|---|
| E2M3 | 2 | 3 | 1 | $\pm 7.5$ | 12.5% | Narrow range, high precision |
| E3M2 | 3 | 2 | 3 | $\pm 28$ | 25% | Balanced |
| E2M3 + block exp | 2 | 3 | 1 + shared | varies | 12.5% | MX-style rescue |

Four packed FP6 values occupy 24 bits, or three bytes. Padding each to a full byte instead uses four bytes, one of which is padding. Check whether the kernel consumes packed inputs or expands them before the matrix multiply.

---

## 3. FP4 / MXFP4: 2 exponent, 1 mantissa, microscaling

### 3.1 The E2M1 encoding

With bias 1 and one fraction bit $M$, a normal magnitude is $(1+M/2)2^{E-1}$. Exponent zero drops the implicit leading one. The [OCP microscaling specification](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf) uses every bit pattern for finite values.

| Exponent | Fraction 0 | Fraction 1 |
|---|---:|---:|
| 0 | 0 | 0.5 |
| 1 | 1 | 1.5 |
| 2 | 2 | 3 |
| 3 | 4 | 6 |

The sign bit gives 15 distinct numbers because both zeros have the same numerical value. With a common dequantization scale of 2, the smallest nonzero magnitude becomes 1 and the largest becomes 12. No choice of this scale can represent both 0.25 and 12 exactly in one group.

### 3.2 OCP MX (Microscaling) formats

The fix: share an exponent across a block of $K$ elements. OCP MX standard (v1.0, 2023):

- Block size $K = 32$ elements.
- Shared scale: 8-bit exponent in E8M0 format (no mantissa, just a power of two).
- Per-element: 4-bit FP4 (E2M1), or 6-bit FP6, or 8-bit FP8.

For a normal MXFP4 element, the value of element $i$ in a block is:

$$
V_i = (-1)^{S_i} \cdot (1 + 0.5 \cdot M_i) \cdot 2^{E_i - 1} \cdot 2^{E_{\text{shared}} - 127}
$$

where $E_{\text{shared}} \in [0, 254]$ is the 8-bit shared exponent and 127 is the E8M0 bias.

**Amortized storage:** $32 \times 4 + 8 = 136$ bits per block $= 4.25$ bits per element.

**Within-block range.** The seven positive magnitudes span a factor of 12. The E8M0 scale ranges from $2^{-127}$ to $2^{127}$ across blocks. Subnormal and zero elements follow §3.1 before applying the shared scale.

**MXFP8:** same structure with 8-bit per-element values. Storage: $32 \times 8 + 8 = 264$ bits per block $= 8.25$ bits per element. Slightly worse compression than bare FP8 but with the shared exponent guaranteeing alignment.

**Dot product.** With aligned block scales $s_x,s_y$, the block contribution is $s_xs_y\sum_i x_i y_i$ where $x_i,y_i$ are the low-precision values. Accumulate contributions from all blocks.

### 3.3 NVFP4: NVIDIA's variant

For a row-scaled operand, compare the formats as follows.

| Property | MXFP4 (OCP) | NVFP4 (NVIDIA) |
|---|---|---|
| Block size $K$ | 32 | 16 |
| Shared scale format | E8M0 (8-bit power of two) | E4M3 FP8 scalar |
| Per-element format | E2M1 | E2M1 |

The smaller block ($K = 16$) gives finer-grained scaling: two scale factors where MXFP4 uses one. The FP8 (rather than E8M0) shared scale provides sub-exponent precision — a fractional multiplier rather than a pure power of two. Cost: $16 \times 4 + 8 = 72$ bits per block $= 4.5$ bits per element (vs 4.25 for MXFP4).

NVFP4 also stores a tensor-level FP32 scale. Confirm the packing and supported operand shapes with the backend.

---

## 4. SpinQuant: learned rotation for quantization

### 4.1 The core idea

Rotation matrices $R$ are orthogonal: $R^T R = I$. Therefore $XW = X(R R^T)W = (XR)(R^T W)$, and the matmul output is mathematically identical. But the *distributions* of $XR$ and $R^T W$ can be dramatically different from $X$ and $W$.

SpinQuant (Liu et al., Meta, 2024) learns an orthogonal rotation matrix $R$ per layer such that:

1. The rotated activation matrix $XR$ has a more uniform, outlier-free distribution.
2. The rotated weight matrix $R^T W$ remains quantization-friendly.

The rotation is applied as a Hadamard-style transform at the matmul prologue:

$$
Y = \underbrace{(X R)}_{\text{quantize } XR} \cdot \underbrace{(R^T W)}_{\text{quantize } R^T W}
$$

### 4.2 Why rotations help quantization

Consider an activation channel with outlier magnitude $10\times$ the median. With uniform (INT8) quantization, this channel dominates the scale, compressing 99% of values into 1-2 bins. With a learned rotation, the outlier energy is *spread* across all dimensions equally (analogous to the central limit theorem: summing random variables reduces kurtosis). The post-rotation distribution approximates a narrow Gaussian, ideal for quantization.

### 4.3 Implementation cost

A full dense rotation is $O(d^2)$, which is the same cost as the matmul itself — clearly impractical. SpinQuant uses structured (block-diagonal or Hadamard) rotations where the transform is $O(d \log d)$ and fuses into the matmul prologue with negligible overhead. On Blackwell, the rotation is implemented as a small pre-GEMM kernel that runs in <5% of the GEMM time.

### 4.4 Results

On Llama-2-70B W4A4 quantization (reported in the paper):

| Method | Wikitext-2 perplexity | MMLU |
|---|---|---|
| RTN (no rotation) | 8.42 | 62.1% |
| AWQ | 6.23 | 68.5% |
| SpinQuant + RTN | 5.91 | 70.2% |
| SpinQuant + AWQ | 5.54 | 71.8% |
| FP16 baseline | 5.47 | 72.0% |

SpinQuant alone closes $\sim 60\%$ of the RTN-to-FP16 quality gap at W4A4, and combines additively with AWQ.

---

## 5. Calibration pipelines

### 5.1 Granularity levels

The choice of scaling granularity determines both accuracy and metadata overhead:

| Granularity | Scales per weight matrix ($d_{\text{out}} \times d_{\text{in}}$) | Metadata overhead | Accuracy |
|---|---|---|---|
| Per-tensor | 1 | negligible | poor at FP4 |
| Per-channel | $d_{\text{out}}$ | $d_{\text{out}}$ FP16 values | good for weights |
| Per-group ($K=128$) | $d_{\text{out}} \times d_{\text{in}} / 128$ | ~0.8% of weight size | good for INT4 |
| Per-block ($K=32$, MX) | $d_{\text{out}} \times d_{\text{in}} / 32$ | ~6.25% overhead | good for FP4 |
| Per-block ($K=16$, NVFP4) | $d_{\text{out}} \times d_{\text{in}} / 16$ | ~12.5% overhead | best for FP4 |

### 5.2 Per-tensor vs per-channel vs per-block

**Per-tensor.** One scale $S$ for the entire weight tensor. Works for INT8/FP8 on large models where the outlier-to-median ratio is modest. Catastrophic for FP4.

**Per-channel.** One scale per output channel (row of $W$). Standard for INT8 weight quantization. The dequantization scale is applied in the GEMM epilogue: $Y[m, n] \mathrel{*}= S[n]$. One extra FMA per output element.

**Per-block (MX).** One shared exponent per block of $K$ elements along the *input* dimension. This is what makes FP4 viable. The scale is consumed inside the tensor core, not in the epilogue — the MAC operates on the block-scaled values natively.

### 5.3 Calibration procedure

1. **Collect.** Run 128–512 representative sequences through the model in FP16/BF16. Record the max absolute value per channel (per-channel) or per block (per-block) for every weight and activation tensor.
2. **Scale selection.** For each group, set the scale so that $\max(|x|) / S$ fills the representable range. For FP8 E4M3, $S = \max(|x|) / 448$.
3. **Optional: percentile clipping.** Use the 99.99th percentile instead of max to ignore rare outliers. Improves effective precision for the 99.99% majority at the cost of clipping outliers.
4. **Validate.** Forward pass the eval suite with quantized weights and/or activations.
5. **Iterate.** If quality degrades beyond tolerance, refine: (a) move to finer granularity, (b) apply SmoothQuant to migrate difficulty, (c) apply SpinQuant rotation, (d) run brief QAT.

### 5.4 SmoothQuant as a calibration primitive

SmoothQuant applies a per-channel diagonal scaling $D_s$ before quantization:

$$
Y = X \cdot W = (X \cdot D_s^{-1}) \cdot (D_s \cdot W)
$$

$D_s$ is chosen so that $X' = X D_s^{-1}$ has reduced outlier magnitude (smoothed activations) and $W' = D_s W$ remains per-channel quantizable. The scaling is $s_j = \max(|X_{:,j}|)^\alpha / \max(|W_{j,:}|)^{1-\alpha}$ where $\alpha \in [0.5, 0.75]$ is a tunable migration strength.

---

## 6. Transformer Engine v2

Use the [v2.22.0 recipe definitions](https://github.com/NVIDIA/TransformerEngine/blob/v2.22.0/transformer_engine/common/recipe/__init__.py) to identify what shares a scale and when that scale becomes available. The recipe can differ for activations, weights and gradients.

### 6.1 Delayed and current scaling

Take the dequantization scale $s$ in $\hat x=s\,Q(x/s)$. Assume saturation, zero margin and a simple E4M3 scale equal to the chosen absolute maximum divided by 448.

1. The last tensor peaked at 2. A delayed recipe using the most recent maximum selects $s=2/448$ before reading the next tensor.
2. The next tensor contains 4. Its scaled magnitude is 896, which saturates to 448. Reconstruction gives 2. Recording today's peak helps the next step.
3. A current-scaling recipe reads the current maximum first. For a peak of 4, $s=4/448$ and the same value reconstructs to 4. Measure the extra reduction work and the rate of clipping to choose between the paths.
4. A history maximum can protect against repeated spikes. If older peaks were 8 and 2, choosing 8 covers 4 but shifts the smallest representable nonzero magnitude upward.

### 6.2 Block scaling

MXFP8 assigns a scale to 32 values. The NVFP4 recipe can group 16 values along a row for activations and use 16-by-16 weight blocks. Quantizing after transposing a matrix can change which values share a scale. When testing a backward pass, verify the layout of the transposed operand as well.

## 7. Format comparison: dynamic range, precision, throughput

A packed row of 4,096 values illustrates the metadata cost. Count the FP4 payload first, then add one byte per group.

| Representation | Values | Group scales | Total before alignment and tensor scales |
|---|---:|---:|---:|
| FP16 | 8,192 B | 0 | 8,192 B |
| MXFP4, 32 per scale | 2,048 B | 128 B | 2,176 B |
| NVFP4, 16 per scale | 2,048 B | 256 B | 2,304 B |

The last row also needs a tensor-level FP32 scale. Amortize its four bytes across the entire tensor. If this row is the whole tensor, the storage ratio is $8192/2308=3.55$. To estimate throughput, measure the actual matrix shapes and include casts, reductions and any format conversion.

### 7.1 Which operation needs more precision?

[What Matters for NVFP4 Training?](https://arxiv.org/abs/2610.24343) studies a dense 8B model and a 30B-A3B MoE at training scales up to one trillion tokens. Its ablations make a practical experiment possible. For $Y=XW$, the forward calculation uses $X,W$, the activation gradient uses $dY,W^\top$, and the weight gradient uses $X^\top,dY$.

Start from a higher-precision reference with the same data and initialization. Reduce precision for one of those three products at a time. Record the loss gap and runtime, then combine the changes and rerun. For example, if the gap appears only in the weight-gradient trial, keep that product in higher precision while testing the forward and activation-gradient products together. This is a diagnostic procedure. Each model still needs an end-to-end quality check.

## 8. Quantization for MoE Models

### 8.1 Count parameters from a checkpoint

The [DeepSeek-V3 configuration](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/config.json) specifies 61 layers with three initial dense layers, 256 routed experts per MoE layer, hidden width 7,168 and expert width 2,048.

1. A gated expert has gate, up and down projections. Together they contain $3\cdot7168\cdot2048=44{,}040{,}192$ parameters.
2. Each of the 58 MoE layers has its own 256 experts. Multiply by $58\cdot256$ to get 653,908,770,816 routed parameters.
3. At two bytes each these require 1,307.82 GB. At four bits each they need 326.95 GB before scales. Add shared experts, attention, dense layers, embeddings, routers and runtime storage separately.
4. One token selects eight routed experts per layer. Its routed path touches $8/256$ of the parameters in step 2. A batch can touch many more distinct experts.

### 8.2 Calibrate experts with unequal traffic

Log token counts per expert during calibration. If one expert sees 2,000 assignments and a second sees only four, their observed maxima carry different evidence about rare outliers. Add representative prompts that reach the second expert and compare reconstruction errors on held-out routed activations. If coverage remains poor, test a higher precision for that expert and check whether the backend supports mixed layouts.

### 8.3 Can an expert arrive in time?

One packed four-bit expert requires 22,020,096 bytes before metadata. At an assumed sustained 64 GB/s, its transfer takes at least $22{,}020{,}096/(64\cdot10^9)=0.344$ ms. A 0.20 ms prefetch window leaves at least 0.144 ms exposed even with perfect prediction. Measure how often requests reuse resident experts before choosing an offload policy.

---

## 9. 1-Bit LLMs / BitNet: Ternary Weights at the Extreme

### 9.1 BitNet b1.58: ternary quantization

BitNet represents the extreme end of the quantization spectrum: weights constrained to just three values $\{-1,\, 0,\, +1\}$. Despite sounding like 1-bit quantization, the information content per weight is $\log_2 3 \approx 1.58$ bits, giving rise to the "1.58-bit" designation.

**Why ternary instead of binary?** Pure binary $\{-1, +1\}$ eliminates the zero, removing the model's ability to "turn off" a connection. The zero weight acts as built-in sparsity: roughly 40--50% of weights in a trained BitNet model are zero, meaning nearly half the multiplications are skipped entirely. This is a structural advantage over binary quantization.

**The weight--activation split.** BitNet quantizes *weights* to ternary but keeps *activations* at higher precision (FP16 or INT8 during early work; later versions explore lower-bit activations). The matmul becomes:

$$
Y = X^{\text{FP16}} \cdot W^{\{-1, 0, +1\}} = \sum_{j: w_j \neq 0} \text{sign}(w_j) \cdot X_{:,j}
$$

With ternary weights, multiplication reduces to addition, subtraction, or skip --- no multiplier hardware needed. The operation is purely additive, which is the key to BitNet's efficiency claims.

### 9.2 bitnet.cpp: Microsoft's inference framework

Microsoft released **bitnet.cpp** (2024--2025), an official CPU inference framework for 1-bit LLMs, built on top of llama.cpp and incorporating T-MAC's lookup-table methodology. The framework implements specialized CPU kernels that exploit the ternary weight structure:

**Kernel variants:**

| Kernel | Technique | Target ISA |
|--------|-----------|------------|
| **I2\_S** | Sub-byte lookup table for ternary packing | x86 (AVX-512, VNNI), ARM (SVE, NEON) |
| **TL1** | Ternary lookup, 1-bit optimized | x86 AVX-512 VNNI |
| **TL2** | Ternary lookup, 2-bit extended | ARM SVE |

The T-MAC methodology precomputes lookup tables that map packed groups of ternary weights to partial sums. Since each weight is $\{-1, 0, +1\}$, a group of $K$ weights has $3^K$ possible patterns. The lookup table stores the dot product for each pattern, and inference reduces to table lookups and additions --- completely eliminating multiplications.

### 9.3 Performance and energy

Reported benchmarks for bitnet.cpp across CPU architectures:

| Metric | ARM (Apple M2 Ultra) | x86 (Intel Sapphire Rapids) |
|--------|----------------------|-----------------------------|
| Speedup vs FP16 baseline | $1.37\times$--$5.07\times$ | $2.37\times$--$6.17\times$ |
| Energy reduction vs FP16 | 55%--82% | 55%--82% |
| Throughput (100B model, single CPU) | 5--7 tok/s | 5--7 tok/s |

The headline result: a **100B-parameter BitNet model can run on a single CPU at 5--7 tokens/second**, which is within human reading speed (~5 tok/s). This is remarkable because a 100B-parameter FP16 model requires multiple GPUs just to fit in memory; BitNet's ternary weights compress the model to a fraction of the size.

**GPU kernels** were released in May 2025, extending bitnet.cpp to GPU execution. The GPU kernels apply the same T-MAC lookup-table approach, adapted for GPU shared memory and warp-level parallelism.

### 9.4 Reference and supported models

**BitNet-b1.58-2B-4T:** The canonical reference model with 2.4B parameters trained on 4 trillion tokens. This serves as the standard benchmark for 1-bit LLM quality.

**Supported model families (as of 2025):**
- **Falcon3 family** (1B, 3B, 7B, 10B): bit-quantized variants of the Falcon3 models.
- **Falcon-E family:** Efficiency-focused variant designed for 1-bit quantization from the ground up.

### 9.5 Quality--efficiency tradeoff

BitNet makes an explicit trade: model quality for extreme throughput and efficiency gains.

| Property | BitNet 1.58-bit | FP16 | W4A16 (INT4 GPTQ) |
|----------|----------------|------|-------------------|
| Bits per weight | 2 (ternary, packed) | 16 | 4 |
| Model size (70B equivalent) | ~17.5 GB (70B × 2 bits; note: 1.58 bits is information-theoretic entropy, not physical storage) | ~140 GB | ~35 GB |
| Perplexity gap vs FP16 | +5--15% on benchmarks | baseline | +1--3% |
| Hardware requirement | Single CPU | Multi-GPU | 1--2 GPUs |
| Multiplication-free | Yes | No | No |

The quality gap is significant: BitNet models underperform FP16 and INT4-quantized models on most benchmarks. The value proposition is not "same quality, cheaper" but rather "acceptable quality at radically lower cost," enabling deployment on edge devices, CPUs, and environments where GPU access is unavailable or uneconomical.

### 9.6 Implications

BitNet's extreme quantization opens several deployment scenarios that are impractical with conventional formats:

1. **Edge and IoT inference:** Running 10B+ parameter models on devices with no GPU.
2. **CPU-only datacenters:** Avoiding GPU procurement entirely for latency-tolerant workloads.
3. **On-device personal AI:** Full LLM capability on laptops and phones without dedicated AI accelerators.
4. **Extreme throughput serving:** When quality requirements are modest (e.g., summarization, classification) but throughput and cost-per-token must be minimized.

The fundamental limit is quality: BitNet is not yet competitive with FP8 or FP4 quantization for tasks requiring high accuracy. It excels in scenarios where "good enough" quality at massive efficiency gains is the right tradeoff.

---

## 10. Emerging Quantization Formats and KV-Cache Compression

> Baseline KV-format tradeoffs — FP8 E4M3 vs INT8 vs INT4, native tensor-core paths vs dequant kernels, granularity — are in [Quantization](05_Quantization.md) §9.3; serving-side integration is in [Modern_KV_Compression](../L8_Inference_and_Serving/02_Modern_KV_Compression.md) §3.

### 10.1 TurboQuant for KV cache

During decode, an attention head reads past keys to score tokens and reads values to build the output. For a query $q$, the score of position $j$ is $q^\top k_j/\sqrt{d}$ and the output is $\sum_j \operatorname{softmax}(s)_j v_j$. Compression changes both calculations. A small error in a key can change which token receives the most attention. An error in a value changes the vector contributed by that token. TurboQuant asks how to store each vector as it arrives while controlling either reconstruction error or dot-product error. [Zandieh et al., TurboQuant §§1 and 3](https://arxiv.org/html/2504.19874v1#S3)

#### Rotate, encode, and reconstruct

1. **Choose the basis and codebook once.** The paper uses a shared random orthogonal rotation $R$. After rotating a unit vector, each coordinate follows the same distribution, concentrated around zero in high dimension. For a fixed dimension and bit budget, choose $2^b$ scalar centroids that minimize expected squared error under that distribution. The centroids are shared across vectors. Lloyd–Max alternates between putting cell boundaries halfway between adjacent centroids and moving each centroid to the mean of its cell.
2. **Encode a new key.** Factor out the norm $a=\|k\|_2$. Rotate $k/a$ and store the index of the nearest centroid for each rotated coordinate. Store the norm separately when encoding a non-unit vector. A zero vector can be represented with a zero norm.
3. **Read the key.** Look up the indexed centroids to get $\tilde z$. Reconstruct $\hat k=aR^\top\tilde z$, or compute the same score directly as $a(Rq)^\top\tilde z$. The second form lets one rotated query score many keys. Orthogonality makes the squared reconstruction error equal in the two bases, up to the factor $a^2$. [TurboQuant §3.1, Algorithm 1](https://arxiv.org/html/2504.19874v1#S3.SS1)

**Worked key lookup.** Use $k=(3,4)$ and $R(x,y)=((x+y)/\sqrt{2},(y-x)/\sqrt{2})$. For this exercise, use the toy two-bit codebook $[-0.9,-0.3,0.3,0.9]$ with zero-based indices. The rotation and centroids here are chosen for hand calculation.

| Step | Calculation | Result |
|---|---|---|
| Normalize | $(3,4)/5$ | $(0.6,0.8)$ |
| Rotate | $(1.4,0.2)/\sqrt{2}$ | $(0.990,0.141)$ |
| Encode | Nearest centroids are $0.9$ and $0.3$ | Indices $(3,2)$, norm $5$ |
| Reconstruct | $5R^\top(0.9,0.3)$ | $(2.121,4.243)$ |
| Score with query $q=(1,2)$ | $q^\top\hat k$ before dividing by $\sqrt d$ | $10.607$, versus $11$ with the original key |

For a second candidate with an unchanged raw score of $10.8$, this error flips the order of the two candidates. That is why a small average vector error can still matter to retrieval or attention.

#### Use one bit per coordinate to correct the dot product

The paper's inner-product variant spends $b-1$ bits on each coordinate of the rotated code. Reconstruct the coarse unit vector $\hat x_0$ and form the residual $r=x-\hat x_0$. Draw a shared matrix $S$ with independent standard Gaussian entries. Save the signs $s=\operatorname{sign}(Sr)$ and residual norm $\|r\|_2$. For a query $q$, add this correction to $q^\top\hat x_0$.

$$\widehat{q^\top r}=\frac{\sqrt{\pi/2}}{d}\,\|r\|_2\,(Sq)^\top s$$

Each sign says which side of a random hyperplane contains the residual. To see why the estimate works, decompose one row of $S$ along $u=r/\|r\|_2$ and its orthogonal complement. Multiplication by the sign turns the component along $u$ into the absolute value of a standard Gaussian. Its mean is $\sqrt{2/\pi}$. The orthogonal component still averages to zero. The prefactor cancels that mean and the sum averages over the $d$ rows. Thus the correction recovers the missing dot product **in expectation over the projection**, with variance that scales with the squared residual norm. If $r=0$, the correction is zero. Multiply the corrected score by the original vector norm if it was factored out. [TurboQuant §2.2 and §3.2, Algorithm 2](https://arxiv.org/html/2504.19874v1#S3.SS2)

**Worked residual sketch.** Take $r=(0.3,-0.4)$ and $q=(1,2)$. The true residual term is $-0.5$. For a toy projection with rows $(1,0)$ and $(0,1)$, the signs are $(+1,-1)$ and $(Sq)^\top s=-1$. The stored norm is $0.5$, so the sketch contributes $\sqrt{\pi/2}\cdot 0.5\cdot(-1)/2\approx-0.313$. Another projection gives another estimate. This example shows what is stored and what is computed at read time. A single estimate can be noisy, and softmax of noisy scores can change attention weights even when the scores are unbiased in expectation.

#### Calculate the cache cost in vLLM

In vLLM v0.21.0, the presets named `turboquant_*` use a Hadamard transform and Lloyd–Max centroids for low-bit keys, uniform quantization for values, and optional key-norm correction. The backend omits QJL. It also offers an FP8-key preset that bypasses key rotation. This release's packed slot is `[key payload | value payload | padding]` for one KV head at one token position. The backend reads it through the paged block table. [vLLM v0.21.0 configuration](https://docs.vllm.ai/en/v0.21.0/api/vllm/model_executor/layers/quantization/turboquant/) · [vLLM v0.21.0 attention backend](https://github.com/vllm-project/vllm/blob/v0.21.0/vllm/v1/attention/backends/turboquant_attn.py)

**Worked byte budget.** For $d=128$ and `turboquant_4bit_nc`, the packed key uses $64+2=66$ bytes including its FP16 norm. The packed value uses $64+4=68$ bytes including its FP16 scale and offset. The combined 134 bytes already meet even-byte alignment. FP16 would use $2\cdot128\cdot2=512$ bytes for the pair. The per-slot ratio is $512/134\approx3.82\times$. For 32 identical attention layers, 8 KV heads and 4,096 tokens, the payload is 134 MiB versus 512 MiB. If four layers stay at FP16, the total rises to $28\cdot134/32+4\cdot512/32=181.25$ MiB, or about $2.82\times$ smaller than the FP16 payload. Allocator rounding, workspace and weights still affect whole-engine capacity.

```python
from math import ceil


def packed_slot_bytes(head_dim, key_bits, value_bits):
    """Byte accounting for the vLLM v0.21.0 TurboQuant slot layout."""
    key = head_dim if key_bits == 8 else ceil(head_dim * key_bits / 8) + 2
    value = ceil(head_dim * value_bits / 8) + 4
    total = key + value
    return total + total % 2


assert packed_slot_bytes(128, 4, 4) == 134
assert packed_slot_bytes(128, 3, 4) == 118
```

#### Read the paper's result, then test the deployment

TurboQuant Table 1 reports a LongBench average of 50.06 for full-cache Llama-3.1-8B-Instruct and for the paper's 3.5-bit setup, and 49.44 at 2.5 bits, on the authors' A100 setup. The method uses different widths for outlier and regular channels. Calculate nominal bits as a weighted average. For example, 64 channels at two bits and 64 at three give 2.5 bits per channel before metadata. The paper's listed 96-at-two and 32-at-three example averages 2.25 by that calculation. Keep the table's configuration labels when citing its results. [TurboQuant §4.3 and Table 1](https://arxiv.org/html/2504.19874v1#S4.SS3)

Run the same workload with the reference cache and each supported preset. Hold the model, prompt and output lengths, sampling settings, and latency objective fixed. Track end-task quality, allocated KV bytes, time to first token, and decode latency or throughput at several batch sizes. Smaller reads help when KV bandwidth is the bottleneck. Unpacking, key rotation and different prefill paths can change the latency crossover.

<details>
<summary>Exercise · Switch the 128-wide slot to 3-bit keys and 4-bit values</summary>

The key shrinks to $48+2$ bytes and the value still takes $64+4$. The total is 118 bytes and the FP16-to-packed ratio rises to about $4.34\times$ for that slot. The two terms to check on a model are whether the coarser keys change attention rankings and whether the backend saves latency at your batch and context lengths.

</details>

### 10.2 NVFP4 KV cache

NVFP4 (Section 3.3) is already established for weight quantization. Applying it to **KV cache entries** extends the 4.5-bit effective format to the memory-intensive key and value tensors stored during inference:

- Uses the same $K = 16$ block structure with E4M3 FP8 shared scales.
- KV cache entries are quantized per-token (each new token's K/V vectors are compressed immediately after computation).
- Dequantization happens on-the-fly during attention, fused into the attention kernel to avoid extra memory round-trips.

Block payload plus the FP8 scale gives 4.5 bits per element, about 3.56× smaller than FP16 before any further metadata, padding or skipped layers. Compare cache formats at a matched quality target and confirm the attention backend can read each format directly.

### 10.3 Online MXFP8 quantization

Traditional quantization requires an **offline calibration step**: run representative data through the model, collect activation statistics, compute per-tensor or per-block scales, then deploy. This adds engineering complexity and deployment latency.

**Online MXFP8 quantization** removes this requirement by quantizing during model loading without offline calibration:

1. Weight scales are computed directly from the weight tensor at load time (no data needed --- weights are known).
2. Activation scales use MX-style per-block scaling with the E8M0 shared exponent, computed on-the-fly from the current activation tile.
3. No separate calibration dataset or profiling run is required.

The tradeoff is slight accuracy degradation vs. offline-calibrated MXFP8 (which can use activation-aware methods like AWQ to optimize scales), but the deployment simplicity is compelling for rapid iteration and autoscaling scenarios where spinning up quantized model replicas must be fast.

### 10.4 ARCQuant and 2FP4

#### ARCQuant adds residual channels to the matmul

Block-scaled FP4 can lose a useful part of a large activation when it rounds to the nearest representable level. ARCQuant first uses calibration to choose outlier channels per layer. At inference, it reorders and quantizes the entire activation, reconstructs the selected channels, then quantizes the difference between their original and reconstructed values. It appends those residual channels to the activation and duplicates the selected quantized weight columns. The correction now lives along the reduction dimension of one NVFP4 matmul. [Meng et al., ARCQuant §§3.2–3.3](https://arxiv.org/html/2601.07475v2#S3.SS2)

**Worked linear layer.** Take activations $x=(2.75,1)$ and reconstructed weights $w=(4,2)$. Suppose the primary quantizer gives $\hat x=(2.5,1)$ and calibration selected the first channel. The ordinary low-bit dot product is $2.5\cdot4+1\cdot2=12$. The residual is $0.25$. If its separately scaled quantizer preserves it, the augmented dot product is $(2.5,1,0.25)\cdot(4,2,4)=13$, the original dot product for these weights. Extra channels increase the inner dimension from $K$ to $K+S$ and add activation packing work. The example isolates activation error. Weight quantization and residual rounding can still affect the result.

#### TensorRT-LLM uses two FP4 components for selected cache coordinates

The documented 2FP4 option for DeepSeek-V4's compressed cache stores a primary FP4 component plus an FP4 encoding of its residual for the RoPE slice. The rest of the row can stay single-component NVFP4. For example, if a value of $0.70$ is reconstructed as $0.75$ by the primary component and as $-0.046875$ by the residual component on its own scale, the combined reconstruction is $0.703125$. This is storage and reconstruction of selected KV coordinates. The cost is another code plus its share of scale metadata for that slice. [TensorRT-LLM 1.4.0rc1 codec guide](https://nvidia.github.io/TensorRT-LLM/1.4.0rc1/developer-guide/kv-cache-compression-development.html)

Compare either method to its single-component baseline at the same hardware and task. For ARCQuant, measure the larger GEMM and packing cost alongside model quality. For 2FP4, measure cache bytes, attention latency, and quality on long-context inputs that exercise the affected coordinates.


---

## 11. End-to-end cause and effect

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TD
    A["FP4 has only 12 representable values<br/>and dynamic range of 2^3.6"] --> B["Per-tensor FP4 is unusable"]
    B --> C["Need per-block shared exponent<br/>(MX / NVFP4, K=16..32)"]
    C --> D["Block-level scaling makes FP4<br/>viable for weights"]

    E["FP8 E4M3: V_max = 448<br/>3 mantissa bits = 12.5% precision"] --> F["Sufficient for weights + forward acts"]
    E2["FP8 E5M2: V_max = 57,344<br/>2 mantissa bits = 25% precision"] --> G["Wide range handles gradients"]

    H["Multiplier area scales O(M^2)"] --> I["FP4 multiplier = 1/4 FP8 multiplier area"]
    I --> J["But FP32 accumulator dominates MAC area"]
    J --> K["FP4 throughput = exactly 2x FP8,<br/>not 4x (accumulator bottleneck)"]

    L["TE delayed scaling uses previous maxima"] --> M["Check clipping when peaks change"]

    N["SpinQuant rotation spreads<br/>outlier energy across all dims"] --> O["Post-rotation distribution ≈ narrow Gaussian"]
    O --> P["W4A4 FP4 accuracy improves<br/>~1% MMLU at zero training cost"]

    Q["Calibration: per-block max|activation|<br/>sets shared exponent"] --> R["448 (E4M3) / 6 (FP4) per scale<br/>covers block's dynamic range"]
    R --> D

    K --> S["B200: 4500 TFLOPS dense FP4"]
    F --> T["H100: 1979 TFLOPS FP8"]
```

---

## 12. Numbers to memorize

| # | Quantity | Value | Why it matters |
|---|---|---|---|
| 1 | FP8 E4M3 $V_{\max}$ | 448 | Sets upper bound on per-tensor/per-block scale target |
| 2 | FP8 E5M2 $V_{\max}$ | 57\,344 | Gradient format range; same order as FP16 |
| 3 | FP8 E4M3 bias | 7 | $2^{4-1}-1$; used in dequantization formula |
| 4 | FP8 E5M2 bias | 15 | $2^{5-1}-1$; wider range encoding |
| 5 | FP4 E2M1 maximum | 6 | 15 distinct numerical values |
| 6 | FP4 E2M1 mantissa precision | 50% ($2^{-1}$) | 1 mantissa bit = 2 values per binade |
| 7 | MXFP4 block size $K$ | 32 | OCP standard; amortizes 8-bit scale over 32 elements |
| 8 | NVFP4 block size $K$ | 16 | NVIDIA variant; finer-grained at higher metadata cost |
| 9 | MXFP4 amortized bits/element | 4.25 | $(32 \times 4 + 8)/32$ |
| 10 | NVFP4 amortized bits/element | 4.5 | $(16 \times 4 + 8)/16$ |
| 11 | E4M3FN smallest positive subnormal | $2^{-9}$ | Before scaling |
| 12 | E5M2 smallest positive subnormal | $2^{-16}$ | Before scaling |
| 13 | DeepSeek-V3 routed weight payload | 326.95 GB | Packed four-bit values only |

---

## 13. Worked problems

**Q1. What is the E4M3FN dynamic range?**

Divide the largest finite magnitude by the smallest positive normal to get $448/2^{-6}=28{,}672$. Including subnormals increases this ratio to $448/2^{-9}=229{,}376$. State the convention when comparing formats.

**Q2. Can a wide scale range rescue a single FP4 block?**

For a block containing 12 and 0.25, avoiding clipping at the top requires $s\ge2$. Representing 0.25 exactly requires $s\le0.5$. Separate blocks could choose scales 2 and 0.5 respectively. The range of values *within* a block remains a constraint.

**Q3. Does halving operand width double throughput?**

Suppose a step spends 60 ms on matrix multiplication and 40 ms elsewhere. Even if the matrix product takes half as long, the new time is 70 ms. Adding 5 ms for conversion gives a speedup of $100/75=1.33$. Use matching dense or sparse peaks when comparing [GPU specifications](https://www.nvidia.com/en-us/data-center/dgx-b200/).

**Q4. How would you diagnose a quality regression after FP4 conversion?**

Keep the evaluation prompts fixed and collect layer outputs for the higher-precision reference. Locate the first layer where error jumps. Restore it and repeat the evaluation. If the score recovers, compare a learned rotation, better calibration data and a precision exception separately, including their latency costs.

**Q5. When can delayed scaling lose information?**

In §6.1 the previous peak of 2 leaves half of a new value of 4 unrecoverable after saturation. If the peak remains at 4, updating the history corrects subsequent steps. Compare the observed distribution of peak changes across batches before changing recipes.

---

## 14. References

**Standards and specifications**
- OCP Microscaling Formats (MX) Specification v1.0, 2023.
- IEEE 754-2019.
- NVIDIA FP8 Formats for Deep Learning white paper, 2022.

**FP8 training and inference**
- Micikevicius et al., *FP8 Formats for Deep Learning*, arXiv 2209.05433.
- Sun et al., *Hybrid 8-bit Floating Point Training*, NeurIPS 2019.
- Kuzmin et al., *FP8 Quantization: The Power of the Exponent*, NeurIPS 2022.

**FP4 / MX formats**
- Rouhani et al., *Microscaling Data Formats for Deep Learning*, arXiv 2310.10537.
- NVIDIA Blackwell architecture white paper, 2024.
- NVIDIA NVFP4 data format specification, 2024.

**Quantization algorithms**
- Frantar et al., *GPTQ: Accurate Post-Training Quantization*, ICLR 2023.
- Lin et al., *AWQ: Activation-Aware Weight Quantization*, MLSys 2024.
- Xiao et al., *SmoothQuant*, ICLR 2023.
- Liu et al., *SpinQuant: LLM Quantization with Learned Rotations*, ICLR 2025.
- Dettmers et al., *LLM.int8()*, NeurIPS 2022.

**Systems**
- NVIDIA Transformer Engine v2 documentation.
- NVIDIA TensorRT Model Optimizer (MODEL_OPT) documentation.
- Neural Magic llmcompressor documentation.

**1-bit / BitNet**
- Wang et al., *BitNet: Scaling 1-bit Transformers for Large Language Models*, arXiv 2310.11453.
- Microsoft bitnet.cpp repository, 2024--2025.
- Ma et al., *The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits*, arXiv 2402.17764.

**KV-cache and emerging formats**
- [Zandieh et al., *TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate*](https://arxiv.org/html/2504.19874v1) · [vLLM v0.21.0 packed cache configuration](https://docs.vllm.ai/en/v0.21.0/api/vllm/model_executor/layers/quantization/turboquant/).
- NVIDIA NVFP4 KV cache specification, 2025.
- Online MXFP8 quantization --- NVIDIA Transformer Engine v2 release notes.

---

**Up the stack:** [Frontier_Models_2025_2026](07_Frontier_Models_2025_2026.md) — which production models use which quantization stack. [Inference_Frameworks](../L8_Inference_and_Serving/08_Inference_Frameworks.md) — how quantized models are actually served.

**Down the stack:** [Quantization](05_Quantization.md) — integer quantization foundations (INT8/INT4, GPTQ, AWQ). [FP_Unit_Design](../L2_Digital_Design_for_AI/02_FP_Unit_Design.md) — multiplier area, Wallace trees, the 2$\times$ throughput law. [Blackwell_Architecture](../L3_Microarchitecture/04_Blackwell_Architecture.md) — the hardware that runs FP4.
