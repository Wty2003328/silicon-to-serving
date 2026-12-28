# Memory Hierarchy & Roofline — The Universal Performance Model

> **Layer:** L3 (analytical-framework page).
> **Prerequisites:** [GPU_Architecture](02_GPU_Architecture.md), [L1 HBM_Deep_Dive](../L1_Packaging_and_Memory/02_HBM_Deep_Dive.md), [L2 On_Chip_Memory_Hardware](../L2_Digital_Design_for_AI/01_On_Chip_Memory_Hardware.md).
> **Hands off to:** every per-vendor page in L3, every kernel page in L5, and the entire L8 inference layer.

---

## 0. Why this page exists at L3

The roofline model is the single most important analytical tool in AI-systems engineering. It predicts:

- Whether a workload is compute-bound or memory-bound on a given chip.
- How precision changes (FP16 → FP8 → FP4) affect achievable throughput.
- Why decode is fundamentally limited at <5% of peak FLOPS regardless of how good your kernel is.
- Which memory tier optimizations actually help and which are theatrics.

Every other page in this layer (Blackwell, MI355, TPU, etc.) gives you $\pi$ and $\beta$. This page gives you the **map** that turns those numbers into achievable performance.

---

## 1. The roofline model

### 1.1 The fundamental inequality

Achievable performance $P$ for a kernel on a given hardware tier:

$$
P \;=\; \min\!\big(\pi,\; I \cdot \beta\big)
$$

where:

- $\pi$ — peak compute throughput (FLOPS).
- $\beta$ — peak memory bandwidth at the bottleneck tier (B/s).
- $I$ — arithmetic intensity (FLOP/B), defined as $W/Q$ for $W$ ops and $Q$ bytes moved.

The minimum is the **performance ceiling**. Real performance is always at or below; the gap is "the rest of the architecture not getting in your way" (warp scheduling, instruction issue, memory-system interference, etc.).

### 1.2 The ridge point

$$
I_{\text{ridge}} \;\equiv\; \frac{\pi}{\beta}
$$

Geometrically, this is where the diagonal $I \cdot \beta$ crosses the horizontal $\pi$ ceiling. Workloads with $I < I_{\text{ridge}}$ are **memory-bound**; those with $I > I_{\text{ridge}}$ are **compute-bound**.

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
xychart-beta
    title "Roofline plot: B200 (FP4 numbers, log-log conceptual)"
    x-axis "Arithmetic intensity log₁₀(FLOP/B)" -1 --> 4
    y-axis "Achievable PFLOPS log₁₀" -2 --> 2
    line "Memory-bound slope (β = 8 TB/s)" [-1.0, 0.0, 1.0, 2.0, 3.0]
    line "Compute ceiling (π = 9000 TFLOPS)" [0.95, 0.95, 0.95, 0.95, 0.95]
```

(Conceptual log-log roofline for B200. Actual ridge: $\pi/\beta = 9\,000\text{ TFLOPS}/8\text{ TB/s} = 1\,125$ FLOP/B.)

Below the ridge: $P = I \cdot \beta$ — every byte of HBM bandwidth turns into $I$ FLOPs. To go faster, increase $I$ or $\beta$.
Above the ridge: $P = \pi$ — flat. Cannot exceed the compute ceiling regardless of $I$.

### 1.3 Per-tier rooflines

The roofline is *per memory tier*: HBM, L2, SMEM, RF each have their own $\beta$, hence their own ridge. A kernel can be HBM-bound but L2-compute-bound. The HBM roofline is what dominates LLM serving; the SMEM roofline matters for kernel-internal optimizations (FlashAttention).

---

## 2. The ridge points of every major chip

| Chip | $\pi$ (FP16/BF16, TFLOPS) | $\pi$ (FP8) | $\pi$ (FP4) | $\beta$ HBM (TB/s) | $I_{\text{ridge}}$ FP16 | $I_{\text{ridge}}$ FP8 | $I_{\text{ridge}}$ FP4 |
|---|---|---|---|---|---|---|---|
| H100 SXM5 | 990 | 1 980 | – | 3.35 | 295 | 591 | – |
| H200 | 990 | 1 980 | – | 4.8 | 206 | 412 | – |
| B200 | 2 250 | 4 500 | 9 000 | 8.0 | 281 | 562 | 1 125 |
| B300 | 2 700 | 5 400 | 10 800 | 8.0 | 337 | 675 | 1 350 |
| [Rubin GPU](https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/) | 4,000 | 17,500 | 35,000 | 19.2 | 208 | 911 | 1,823 |
| MI300X | 1 300 | 2 600 | – | 5.3 | 245 | 491 | – |
| [MI355X](05_AMD_Instinct.md#32-mfma-throughput) | 2,500 | 5,000 | 10,100 MXFP4 | 8.0 | 313 | 625 | 1,263 |
| TPU v5p | 459 (BF16) | – | – | 2.7 | 170 | – | – |
| TPU v7 Ironwood | 2 307 (BF16) | 4 614 | – | 7.37 | 313 | 626 | – |
| Cerebras WSE-3 | 125 000 (FP16) | – | – | 21 000 (SRAM) | **6** | – | – |

**Read the footnotes before dividing.** The [Rubin product table](https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/) lists dense NVFP4 training at 35 PFLOP/s and sparse NVFP4 inference at 50 PFLOP/s. The dense ridge is `35,000 / 19.2 ≈ 1,823 FLOP/byte`. Using the sparse numerator instead gives 2,604 FLOP/byte. Only apply that second number when the kernel uses the required sparsity and counts equivalent work consistently. For the wafer example the denominator is on-chip SRAM bandwidth. Off-wafer transfers require their own calculation.

---

## 3. Worked AI workload analyses

### 3.0 Complete worked example: Roofline on H100

This section walks through a full roofline analysis on the H100 SXM5 to establish the methodology before examining each workload individually.

**H100 SXM5 specifications:**
- $\pi_{\text{FP16}} = 990$ TFLOPS (dense, no sparsity)
- $\pi_{\text{FP8}} = 1{,}980$ TFLOPS
- $\beta_{\text{HBM}} = 3.35$ TB/s

**Ridge point:**

$$I_{\text{ridge}} = \frac{\pi}{\beta} = \frac{990 \times 10^{12}}{3.35 \times 10^{12}} = 295.5 \;\text{FLOP/B (FP16)}$$

$$I_{\text{ridge, FP8}} = \frac{1{,}980}{3.35} = 591 \;\text{FLOP/B}$$

Any kernel with arithmetic intensity above 295 (FP16) or 591 (FP8) is compute-bound on this chip.

---

**Example A: Dense Matmul $M=N=K=4096$, FP16**

$$W = 2MNK = 2 \times 4096 \times 4096 \times 4096 = 137{,}438{,}953{,}472 \;\text{FLOPs} \approx 137.4 \;\text{GFLOPs}$$

Bytes moved (loading A, B; storing C):

$$Q = (MN + NK + MK) \times 2\text{B} = 3 \times 4096 \times 4096 \times 2 = 100{,}663{,}296 \;\text{B} \approx 96 \;\text{MiB}$$

$$I = \frac{W}{Q} = \frac{137.4 \times 10^9}{100.7 \times 10^6} = 1{,}365 \;\text{FLOP/B}$$

Compare to ridge: $1{,}365 \gg 295$ → **firmly compute-bound**.

$$P_{\text{achievable}} = \min(\pi, I \cdot \beta) = \min(990, 1{,}365 \times 3.35) = \min(990, 4{,}573) = 990 \;\text{TFLOPS}$$

At 70% practical utilization: $P_{\text{actual}} \approx 693$ TFLOPS.

$$T_{\text{kernel}} = \frac{137.4 \times 10^9}{693 \times 10^{12}} = 0.198 \;\text{ms}$$

**Example B: Attention Decode (batch=64, heads=32, dim=128, seq=2048, FP16)**

Decode computes $Q \times K^T$ for one new token against the full KV cache, then applies softmax and multiplies by V.

Per-layer FLOPs for attention:
- $QK^T$: batch × heads × dim × seq = $64 \times 32 \times 128 \times 2048 \times 2 = 1{,}073{,}741{,}824$ FLOPs
- $Attn \times V$: same magnitude: $64 \times 32 \times 2048 \times 128 \times 2 = 1{,}073{,}741{,}824$ FLOPs
- Total attention FLOPs per layer: $W_{\text{attn}} \approx 2.15$ GFLOPs

Bytes for Q/K/V reads (each element is 2 bytes):
- Q read: $64 \times 32 \times 128 \times 2 = 524{,}288$ B (tiny — one token per batch element)
- K read: $64 \times 32 \times 2048 \times 128 \times 2 = 1{,}073{,}741{,}824$ B ≈ 1 GB
- V read: same as K ≈ 1 GB
- O write: $64 \times 32 \times 128 \times 2 = 524{,}288$ B (tiny)

Including the query read and output write gives 2,148,532,224 bytes. Dividing 2,147,483,648 FLOPs by this byte count gives 0.9995 FLOP/byte. At 3.35 TB/s the roofline is approximately 3.35 TFLOP/s, about 0.34% of a 990 TFLOP/s peak. This counts the two matrix products and assumes no KV sharing across query heads. Sharing KV heads changes the number of bytes read.

---

### 3.1 Dense GEMM (compute-bound regime)

GEMM $C = A B$ with $A \in \mathbb{R}^{M\times K}$, $B \in \mathbb{R}^{K\times N}$:

- $W = 2 M N K$ FLOPs.
- $Q = (M K + K N + M N) \cdot \text{bytes}$ (loads of A, B; stores of C).

Arithmetic intensity:

$$
I \;=\; \frac{2 M N K}{M K + K N + M N} \cdot \frac{1}{\text{bytes}}
$$

For square $M = N = K = 8192$, FP16 (2 B): $I = 2 \cdot 8192 / (3 \cdot 2) \approx 2731$ FLOP/B. Vastly above any modern ridge → compute-bound. B200 BF16 effective: ~70% of 2 250 = 1 575 TFLOPS.

For small matrices ($M=N=K=128$), FP16: $I = 2 \cdot 128 / (3 \cdot 2) \approx 42.7$ FLOP/B. Below B200's BF16 ridge of 281 → memory-bound.

### 3.2 LLM decode (catastrophic memory-bound regime)

Decode = matmul of a $1 \times d$ activation against a $d \times d$ weight matrix per layer, repeated for every layer.

For one decode token of an $N$-parameter model:

- $W = 2 N$ FLOPs.
- $Q = N \cdot \text{bytes}_{\text{weight}}$ (weights streamed once per token).

$$
I \;=\; \frac{2 N}{N \cdot \text{bytes}} \;=\; \frac{2}{\text{bytes}}
$$

| Precision | I (FLOP/B) |
|---|---|
| FP16 | 1.0 |
| FP8 | 2.0 |
| FP4 | 4.0 |

For a 70B FP8 model on B200, a weight-only batch of one has a bandwidth ceiling of `2 FLOP/B × 8 TB/s = 16 TFLOP/s`. Reading 70 GB per step gives at most about 114 tokens/s. This ignores cache traffic, quantization scales and launch costs. Batching amortizes the weight read. Cache compression reduces a different term, the bytes fetched for each sequence.

### 3.3 LLM prefill (compute-bound regime)

Prefill processes $S$ tokens against the same weights:

- $W = 2 N S$ FLOPs.
- $Q = N \cdot \text{bytes}$ (weights loaded once for the batch).

$$
I \;=\; \frac{2 N S}{N \cdot \text{bytes}} \;=\; \frac{2 S}{\text{bytes}}
$$

At 4,096 tokens with FP8 weights, the weight-only intensity reaches 8,192 FLOP/byte. Activation traffic, attention and communication can lower the effective intensity. Check them before declaring the entire prefill compute-bound.

### 3.4 The decode/prefill bifurcation drives serving architecture

Different rooflines per phase ⇒ different optimal hardware ⇒ disaggregated serving (L8). Prefill needs FLOPS; decode needs HBM bandwidth. Mixing them on the same GPU creates head-of-line blocking. NVIDIA Dynamo, llm-d, Mooncake, DistServe, Splitwise all separate prefill and decode pools.

### 3.5 Attention and HBM traffic

For one dense, unmasked attention head the two matrix products do about $4S^2 d$ FLOPs. A naive implementation can write and reread an $S \times S$ array of scores, then do the same for probabilities. [FlashAttention](../L5_Kernels_and_Programming/05_FlashAttention_Deep_Dive.md) keeps partial softmax statistics and accumulators on chip.

**An optimistic bound.** At $S=2048$, $d=128$ and FP16, reading Q, K and V once and writing O once moves $4 \times 2048 \times 128 \times 2 = 2$ MiB. The two products perform about 2.15 GFLOPs, so the best case under these assumptions is 1,024 FLOP/byte.

**Change one assumption.** Suppose eight query tiles each fetch K and V from HBM. Count one Q read, one O write and sixteen input reads, for 9 MiB total. Intensity drops to about 228 FLOP/byte, below the H100 FP16 ridge. Cache reuse, tile dimensions and masking determine which traffic model is closer. Measure HBM bytes instead of inferring them from the absence of a score matrix.

### 3.6 Multi-chip roofline analysis

The roofline model extends to multi-chip configurations, but the analysis changes because communication overhead modifies both the effective compute ceiling and the effective bandwidth.

#### 3.6.1 Tensor parallelism (TP)

With TP=$P$, each chip holds $1/P$ of every weight matrix and computes $1/P$ of the FLOPs. The naive expectation:

- Compute per chip: $W_{\text{chip}} = W / P$.
- Weight bytes per chip: $Q_{\text{chip}} = Q / P$ (each chip reads its own shard).
- Arithmetic intensity per chip: $I_{\text{chip}} = W_{\text{chip}} / Q_{\text{chip}} = W / Q = I$ — **unchanged**.

Per-chip AI is the same as single-chip AI. However, every layer requires an **AllReduce** of the output activation (hidden_dim $\times$ batch $\times$ seq $\times$ bytes_per_element). This communication is not captured in the single-chip roofline and acts as an overhead that reduces the effective FLOPS:

$$
\pi_{\text{eff}} = \pi \cdot \frac{t_{\text{compute}}}{t_{\text{compute}} + t_{\text{AllReduce}}}
$$

For an ideal ring AllReduce of $M$ bytes over $P$ ranks, each rank sends $2M(P-1)/P$ bytes. Divide by sustained **one-way** send bandwidth and add any exposed synchronization time. For 8 ranks and a 64 MiB tensor that is 112 MiB per rank. At an assumed 400 GB/s, the transfer alone takes about 0.294 ms.

If the compute phase takes 1 ms and none of this transfer overlaps, the compute rate averaged over the step falls to $1/1.294 \approx 77.3\%$ of its original value. Hardware peak and the chip’s HBM ridge stay unchanged. The new time belongs to the communication path.

#### 3.6.2 Pipeline parallelism (PP)

With PP=$p$ stages, each stage processes independently with its own roofline. The pipeline bubble reduces utilization:

$$
\text{Utilization} = \frac{m}{m + p - 1}
$$

where $m$ is the number of microbatches. Each stage's roofline is analyzed independently — a stage with more MoE layers may be compute-bound while a stage with more attention layers may be bandwidth-bound. The **system throughput** is limited by the slowest stage (the bottleneck stage's effective throughput $\times$ pipeline utilization).

Key insight: PP does not change the roofline of any individual stage. It only reduces utilization via the bubble. The remedy is to increase $m$ (more microbatches, better amortization of the bubble) and to balance stages so that each has similar $t_{\text{compute}} + t_{\text{communication}}$.

#### 3.6.3 Expert parallelism

For $N$ tokens routed to $k$ experts on $P$ ranks, a uniform assignment gives $Nk/P$ expert inputs per rank on average. If each message has $d$ elements of $b$ bytes, a simple dispatch and return sends approximately $2Nkdb(P-1)/P$ bytes across all ranks. This assumes independent placement and no combining of messages to experts on the same destination.

Try 1,024 tokens, top-2 routing, width 4,096, two bytes per element and eight ranks. The 2,048 routes would move 32 MiB round trip if all were remote. Under uniform routing, one eighth are local, leaving 28 MiB across ranks. A single overloaded destination can still set the completion time.

#### 3.6.4 System-level bound

Use the slower of local compute and memory time as a first bound. Add communication that runs serially. When the schedule overlaps independent work, count only the exposed part of each interval. Inspect the slowest rank and compare the model with a timeline. A communication stall does not by itself imply an HBM bottleneck.

---

## 4. The roofline-shifting toolkit

To move a kernel from memory-bound to compute-bound, increase $I$ via:

### 4.1 Quantization (decrease bytes-per-element)

Dropping precision from FP16 → FP8 → FP4 doubles $I$ at each step (since $I \propto 1/\text{bytes}$). For decode this is the single biggest lever:

- 70B model FP16: $I = 1$, decode = 4 TFLOPS effective.
- 70B model FP8: $I = 2$, decode = 8 TFLOPS effective.
- 70B model FP4: $I = 4$, decode = 16 TFLOPS effective.

Compute-utilization is still tiny but absolute throughput doubles.

### 4.2 Operator fusion (decrease HBM round-trips)

Naïve: matmul → write to HBM → load from HBM → GeLU → write. $Q = 3 M N$ for the activation alone.

Fused: matmul → in-register GeLU → write final. $Q = M N$ — eliminate two HBM round-trips.

$I$ rises 3×; the workload shifts toward compute-bound. Triton / cudnn / cuBLASLt all do this fusion automatically for common epilogues.

### 4.3 Tiling

Load a tile once and reuse it across several products. This reduces HBM traffic, but the inner loop still reads operands from shared memory or registers. Check the limiting bandwidth at each level separately.

### 4.4 Batching

For weights alone, a dense network with N parameters and batch B does roughly 2NB FLOPs and reads N times the bytes per weight. At FP8, the resulting intensity goes from 2 FLOP/byte for one request to 64 for 32 requests, a factor of 32. [Adding KV reads](../L8_Inference_and_Serving/03_Batching_and_Scheduling.md#13-numerical-example-with-a-sharded-70b-model) makes the gain smaller.

### 4.5 KV-cache compression

Count the stored dimensions in each layout. [Compressed MLA](../L8_Inference_and_Serving/02_Modern_KV_Compression.md#6-mla-at-serving-time) changes both memory traffic and projection work. If KV accounts for half of the original bytes and you halve KV alone, total traffic falls by one quarter.

### 4.6 Speculative decoding

Measure committed tokens per verification pass. With two guesses whose conditional acceptance probabilities are 0.8 and 0.5, standard speculative sampling emits an expected `1 + 0.8 + 0.8 × 0.5 = 2.2` tokens including the correction or bonus, assuming no early termination. Compare draft plus verification time against 2.2 ordinary steps.

---

## 5. The roofline visualized for decision-making

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TD
    KERNEL[Workload] --> AI{Compute AI = W/Q}
    AI -->|"AI < ridge"| MB[Memory-bound]
    AI -->|"AI > ridge"| CB[Compute-bound]

    MB --> M1[Quantization → halve bytes → 2× AI]
    MB --> M2[Operator fusion → fewer HBM trips]
    MB --> M3[Batching → amortize weight reads]
    MB --> M4[KV compression for attention]
    MB --> M5[Speculative decoding]

    CB --> C1[Already at peak; tune occupancy +<br/>tile size]
    CB --> C2[Lower precision unlocks higher peak<br/>FLOPS]

    style MB fill:#fca5a5,stroke:#991b1b,color:#000
    style CB fill:#bbf7d0,stroke:#15803d,color:#000
```

---

## 6. Memory tiers re-examined

### 6.1 Follow a tile across memory tiers

An FP16 tile of 128 × 64 elements occupies 16 KiB. Suppose eight consumers use that same tile. Eight independent HBM fetches would move 128 KiB. One shared load followed by eight on-chip reads moves 16 KiB across the HBM interface and 128 KiB across the on-chip read path. Both support the same arithmetic. A cache hit can reduce the first figure even without explicit staging.

On Hopper, a warpgroup MMA can consume shared-memory descriptors and accumulate in registers. On Blackwell SM100, [fifth-generation Tensor Core instructions](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tensorcore-5th-generation) can accumulate in dedicated tensor memory (TMEM). The [Blackwell example](04_Blackwell_Architecture.md#4-tmem--tightly-coupled-memory-for-tensor-cores) traces how the epilogue gets those results.

### 6.2 Compare rates over the same scope

For each tier divide FLOPs by the bytes that cross **that tier**. Pair a per-SM bandwidth with per-SM compute, or a whole-device bandwidth with whole-device compute. If one launch does 1 GFLOP, reads 10 MB from HBM and reads 80 MB from shared memory across all SMs, the two intensities are 100 and 12.5 FLOP/byte. Divide each byte total by its corresponding aggregate rate and compare the times.

---

## 6.5 How to read an Nsight Compute roofline plot

NVIDIA Nsight Compute (`ncu`) generates roofline plots that show exactly where each kernel sits relative to the hardware ceilings. Here is how to read them:

**Axes and lines:**

| Element | Meaning | How to read |
|---|---|---|
| **X-axis** (log scale) | Arithmetic intensity $I = W/Q$ in FLOP/B | Left = memory-bound; right = compute-bound |
| **Y-axis** (log scale) | Achievable performance in FLOP/s | Higher is better; ceiling is peak hardware throughput |
| **Slanted line** (left) | $P = I \cdot \beta_{\text{HBM}}$ — memory-bound ceiling | Kernel dots below this line are not hitting HBM bandwidth limit (other bottleneck) |
| **Horizontal line** (right) | $P = \pi$ — compute-bound ceiling | Kernel dots below this are not hitting compute limit |
| **Ridge point** (intersection) | $I_{\text{ridge}} = \pi / \beta$ | The critical X-value dividing memory-bound from compute-bound |
| **Dots** (one per kernel) | Achieved $(I, P)$ for each profiled kernel | Position relative to the roofline reveals the bottleneck |

**Reading a dot:**
1. A dot **on the slanted line** (left of ridge): the kernel is HBM-bandwidth-bound and is achieving the maximum possible throughput given its arithmetic intensity. To go faster, increase $I$ (fusion, quantization, batching) or buy faster HBM.
2. A dot **on the horizontal line** (right of ridge): the kernel is compute-bound and is achieving near-peak FLOPS. To go faster, lower precision (FP8/FP4) or buy more tensor cores.
3. A dot **below both lines**: the kernel has an **unexploited bottleneck** — typically instruction issue limits, low occupancy, register bank conflicts, or poor memory coalescing. The gap between the dot and the nearest ceiling line quantifies the headroom available.
4. A dot **at $I \approx 1$** (far left): decode-class kernel. Achievable throughput is $\sim \beta$ FLOPS. The dot will be near $P = 3.35$ TFLOPS on H100 for FP16 ($I = 1$, $P = 1 \times 3.35$).

**Multiple rooflines in one plot:** Nsight Compute can overlay rooflines for different memory tiers (HBM, L2, L1/SMEM). Each tier has its own slanted line with a different slope ($\beta$). A kernel may be HBM-bound but L2-compute-bound — meaning the inner loop fits in L2 and hits the compute ceiling there, while the outer loop streams from HBM and is bandwidth-bound.

**Generating the plot:**

```bash
# Profile a kernel
ncu --set roofline --launch-skip 5 --launch-count 1 -o profile.ncu-rep ./my_kernel

# Generate the roofline plot (requires NVIDIA Nsight Compute 2023+)
ncu-ui profile.ncu-rep   # Opens GUI with roofline view
```

The `--set roofline` flag collects the FLOP counters and byte counters needed for the roofline. The resulting plot will show exactly which kernels are memory-bound vs. compute-bound and by how much.

---

## 7. End-to-end cause / effect

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TD
    A["π HBM bandwidth at L1"] --> B[Per-tier β]
    C["π peak FLOPS at L2/L3"] --> D[Compute ceiling]
    B & D --> E[Ridge point I_ridge = π/β]

    F[Workload AI] --> G{AI vs I_ridge?}
    G -->|<| H[Memory-bound]
    G -->|>| I[Compute-bound]

    H --> J[Quantization, fusion, batching, MLA]
    J --> K[Increase AI → shift toward<br/>compute-bound]

    I --> L[Already optimal in BW; can lower<br/>precision for higher π]

    M[Decode AI = 2/bytes] --> N["Always memory-bound (<5%)"]
    O[Prefill AI = 2S/bytes] --> P[Compute-bound for S > ~100]
    N & P --> Q[L8: prefill / decode disaggregation]
```

---

## 8. Numbers to memorize

| Quantity | Value | Why |
|---|---|---|
| H100 ridge point FP16 | 295 FLOP/B | $\pi/\beta$ |
| H100 ridge point FP8 | 591 FLOP/B | Doubled by precision |
| B200 ridge point FP4 | 1 125 FLOP/B | Frontier reference |
| B300 ridge point FP4 | 1 350 FLOP/B | Slightly higher π |
| Rubin dense NVFP4 training ridge | 1,823 FLOP/B | 35,000 TFLOP/s divided by 19.2 TB/s |
| Cerebras ridge point FP16 | ~6 FLOP/B | SRAM only — flips the model |
| Decode AI FP16 | 1 FLOP/B | $2/\text{bytes}$ |
| Decode AI FP8 | 2 FLOP/B | doubled |
| Decode AI FP4 | 4 FLOP/B | doubled again |
| Prefill AI (S=4096) FP8 | ~8 192 FLOP/B | compute-bound |
| Example attention intensity | 1,024 or 228 FLOP/B | Depends on KV reloads in §3.5 |
| Batch of 32, FP8 weights | 64 FLOP/B | Weight-only model |
| Speculation example | 2.2 expected outputs | Two guesses and a correction or bonus |

---

## 9. References

- Williams, Waterman, Patterson, *Roofline: An Insightful Visual Performance Model for Multicore Architectures*, CACM 2009 — original paper.
- *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*, Dao et al., NeurIPS 2022 — applied roofline.
- Patterson & Hennessy, *Computer Architecture: A Quantitative Approach*, 6th ed.
- NVIDIA Performance Guides for H100 / B200 — vendor-specific ridge tables.

---

**Up the stack:** [Blackwell_Architecture](04_Blackwell_Architecture.md) → all per-vendor pages → [L4 Networking & Interconnects](../L4_Systems_and_Interconnects/00_Index.md).
**Down the stack:** [GPU_Architecture](02_GPU_Architecture.md), [L1 HBM_Deep_Dive](../L1_Packaging_and_Memory/02_HBM_Deep_Dive.md).
