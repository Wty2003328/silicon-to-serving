# FlashAttention Deep Dive — IO-Aware Attention from First Principles

> **Layer:** L5.
> **Prerequisites:** [Attention Mechanisms](../L6_Algorithms_and_Models/02_Attention_Mechanisms.md), [Memory Hierarchy and Roofline](../L3_Microarchitecture/03_Memory_Hierarchy_and_Roofline.md), [CUDA Optimization](02_CUDA_Optimization.md).
> **Hands off to:** [Cutting Edge Kernels](06_Cutting_Edge_Kernels.md), [KV Cache](../L8_Inference_and_Serving/01_KV_Cache.md), [Batching and Scheduling](../L8_Inference_and_Serving/03_Batching_and_Scheduling.md).

---

## 0. Why This Page Exists

Standard multi-head attention materializes a full $N \times N$ attention matrix in HBM, consuming $O(N^2)$ memory and, more critically, $O(N^2)$ bytes of DRAM traffic per layer. On a modern GPU the arithmetic intensity of the naive kernel falls well below the ridge point of the roofline, meaning the math units starve while waiting on memory. FlashAttention restructures the algorithm into a tiled, online-softmax formulation that keeps intermediate state in SRAM, reduces HBM traffic by a factor of $\Theta(M / d^2)$ (where $M$ is SRAM capacity), and recovers math-bound execution. This page derives every equation, traces the algorithm through three hardware generations, and provides worked examples for reasoning about performance in production.

---

## 1. Standard Attention Is IO-Bound

### 1.1 Naive Complexity Recap

Scaled dot-product attention computes:

$$O = \text{softmax}\!\left(\frac{QK^T}{\sqrt{d}}\right) V = P \cdot V$$

where $Q, K, V \in \mathbb{R}^{N \times d}$ and $P \in \mathbb{R}^{N \times N}$.

| Step | FLOPs |
|------|-------|
| $S = QK^T$ | $2N^2 d$ (multiply-add) |
| $P = \text{softmax}(S/\sqrt{d})$ | $\approx 3N^2$ |
| $O = PV$ | $2N^2 d$ |
| **Total** | $\approx 4N^2 d$ |

For $N=4096$, $d=128$: $4 \times 4096^2 \times 128 = 8.59 \times 10^9$ FLOPs $\approx 8.6$ GFLOP per head.

### 1.2 HBM Traffic and Arithmetic Intensity

The naive kernel reads $Q, K, V$ from HBM and writes $S, P, O$ back. In FP16 (2 bytes/element), accounting for write+read of $S$ and write+read of $P$, plus reads of $Q, K, V$ and write of $O$:

$$\text{HBM}_{\text{naive}} \approx 8N^2 + 8Nd \;\text{bytes}$$

For $N=4096, d=128$: $8 \times 4096^2 + 8 \times 4096 \times 128 = 138.4\text{M}$ bytes $\approx 132$ MB per head.

Arithmetic intensity $AI$ = FLOPs / HBM bytes:

$$AI_{\text{naive}} = \frac{4N^2 d}{8N^2 + 8Nd} = \frac{d}{2\!\left(1 + \frac{d}{N}\right)} \xrightarrow{N \gg d} \boxed{AI_{\text{naive}} \approx \frac{d}{2} \;\text{FLOPs/byte}}$$

Numerical example (FP16, $d=128$, $N=4096$): $AI = 128 / (2 \times 1.03125) \approx 62.1$ FLOPs/byte.

On H100 SXM (from [Memory Hierarchy and Roofline](../L3_Microarchitecture/03_Memory_Hierarchy_and_Roofline.md)):

$$AI_{\text{ridge}} = \frac{989 \;\text{TFLOPS}}{3.35 \;\text{TB/s}} \approx 295 \;\text{FLOPs/byte}$$

The naive kernel at $AI \approx 62 \ll 295$ is **memory-bound**, achieving only $\sim 21\%$ of peak compute.

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
graph TD
    A[Naive Attention Kernel] --> B["Materialize S, P in HBM"]
    B --> C["HBM traffic ~8N² bytes"]
    C --> D["AI ≈ d/2 ≈ 64"]
    D --> E["AI << ridge 295"]
    E --> F["Memory-bound: ~21% peak"]
    style F fill:#f66,stroke:#333
```

The root cause: $S$ and $P$ are written to and read from HBM even though consumed exactly once. Eliminating these round-trips is the central insight of FlashAttention.

---

## 2. Online Softmax — Computing Without Materializing

### 2.1 The Problem

The softmax $\text{softmax}(x)_j = e^{x_j} / \sum_k e^{x_k}$ requires the global maximum and global sum. Standard two-pass computation is incompatible with tiling because no single tile has access to the full row.

### 2.2 Running Statistics

Online softmax (Milakov & Gimelshein, 2018) maintains running statistics as tiles are processed sequentially:

$$m^{(j)} = \max\!\left(m^{(j-1)},\; \max_{i \in \text{tile } j}(s_i)\right)$$

$$\ell^{(j)} = e^{m^{(j-1)} - m^{(j)}} \cdot \ell^{(j-1)} + \sum_{i \in \text{tile } j} e^{s_i - m^{(j)}}$$

$$\mathbf{o}^{(j)} = e^{m^{(j-1)} - m^{(j)}} \cdot \mathbf{o}^{(j-1)} + \sum_{i \in \text{tile } j} e^{s_i - m^{(j)}} \cdot v_i$$

where $m^{(0)} = -\infty$, $\ell^{(0)} = 0$, $\mathbf{o}^{(0)} = \mathbf{0}$.

### 2.3 Numerical Equivalence Proof

**Claim:** After processing all $T$ tiles, $\mathbf{o}^{(T)} / \ell^{(T)} = \text{softmax}(S) \cdot V$.

*Proof by induction.* Base case ($j=1$): accumulator holds the partial numerator with $m^{(1)} = \max_{i \in \text{tile 1}} s_i$. Inductive step: assume after tile $j-1$:

$$\mathbf{o}^{(j-1)} = \sum_{k < j} e^{s_k - m^{(j-1)}} v_k, \quad \ell^{(j-1)} = \sum_{k < j} e^{s_k - m^{(j-1)}}$$

When tile $j$ arrives with $m^{(j)} \geq m^{(j-1)}$, the rescaling factor corrects the old accumulator:

$$e^{m^{(j-1)} - m^{(j)}} \cdot \sum_{k < j} e^{s_k - m^{(j-1)}} v_k = \sum_{k < j} e^{s_k - m^{(j)}} v_k$$

Adding the new tile's contribution preserves the invariant. After all tiles, $m^{(T)} = \max_k s_k$:

$$\frac{\mathbf{o}^{(T)}}{\ell^{(T)}} = \frac{\sum_k e^{s_k - m^{(T)}} v_k}{\sum_k e^{s_k - m^{(T)}}} = \text{softmax}(S) \cdot V \qquad \blacksquare$$

---

## 3. FlashAttention v1 — Tiled Forward Pass

### 3.1 Algorithm

FlashAttention v1 Algorithm 1 puts **KV tiles in the outer loop**. Keep one $K_j,V_j$ tile on chip and visit each query tile. For each visit, load $Q_i$ and that row's output and softmax statistics, merge the new scores and values, then write back the updated output and statistics. No full score or probability matrix is written to HBM. The query-first schedule in §4 makes a different reuse choice. [Original paper §3.1, Algorithm 1](https://arxiv.org/html/2205.14135v2#S3.SS1)

### 3.2 Pseudocode

The saved row state contains the row max $m$, the denominator $\ell$ in that basis, and the **normalized** output $o$. Multiply $o$ by $\ell$ to recover the old numerator before changing the basis. This is a dense, unmasked forward pass. Each slice can contain a partial tile.

```text
Initialize m = -∞, l = 0 and o = 0 for every query row in HBM
for each KV tile j:
    load K[j], V[j] into SRAM
    for each Q tile i:
        load Q[i], m[i], l[i], o[i]
        S = Q[i] @ transpose(K[j]) / sqrt(head_dim)
        m_new = max(m[i], rowmax(S))
        r = exp(m[i] - m_new)              # per query row
        W = exp(S - m_new)                 # broadcast across keys
        l_new = r * l[i] + rowsum(W)
        o_new = (r * l[i] * o[i] + W @ V[j]) / l_new
        write m_new, l_new and o_new back to HBM
return o
```

**Worked row.** The first tile has score $0$ and value $2$. The saved state is $(m,\ell,o)=(0,1,2)$. The second tile has score $\ln 2$ and value $8$. The new maximum is $\ln 2$, so the old weight is multiplied by $1/2$. The new denominator is $1/2+1=1.5$ and the numerator is $1/2\cdot2+8=9$. The output is $9/1.5=6$, which matches the direct calculation $(2+2\cdot8)/(1+2)$.

### 3.3 HBM Traffic and Arithmetic Intensity

With fast memory capacity $M$ expressed in scalar elements, the paper models $\Theta(N^2d^2/M)$ HBM accesses for its tiled schedule. The outer count is proportional to $Nd/M$. Each outer iteration visits $\Theta(Nd)$ elements from the query and state arrays. The full score and probability matrices in the materialized baseline cost $\Theta(N^2)$ additional accesses. [Original paper §3.2](https://arxiv.org/html/2205.14135v2#S3.SS2)

**Worked traffic estimate.** Use $N=4096$, $d=128$, $B_c=128$, 16-bit Q/K/V/O and 32-bit row statistics. With 32 KV tiles and no assumed cache hits, K and V together are read once (2 MiB), while Q is streamed 32 times (32 MiB). Charging one read and write of O and both row statistics on each outer iteration adds 64 MiB and 2 MiB, respectively. The resulting 100 MiB is a toy traffic estimate for this loop arrangement. The same assumptions give about 82 FLOPs per byte for the two matmuls. On hardware, staging precision, L2 hit rates, and tile scheduling change actual HBM traffic. Measure those bytes before using a roofline to predict the bottleneck.

---

## 4. FlashAttention v2 — Better Parallelism and Work Division

FlashAttention v2 (Dao, 2023) targets Ampere/Hopper GPUs with three key improvements.

### 4.1 Loop Swap and Work Partitioning

FlashAttention-2's forward pass parallelizes over query tiles as well as batch and heads. A thread block holds one query tile and loops over key/value tiles. Keeping the query’s running output on chip lets the block normalize it once at the end. A causal query tile skips key tiles that are entirely in its future. [FlashAttention-2 §§3.1–3.2](https://arxiv.org/html/2307.08691v1#S3)

### 4.2 Warp-Level Tiling: Split-Q vs. Split-K

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TD
    subgraph SplitQ["Split-Q (v2 default)"]
        W1["Warp 0: Q rows 0..Br/4"]
        W2["Warp 1: Q rows Br/4..Br/2"]
        W3["Warp 2: Q rows Br/2..3Br/4"]
        W4["Warp 3: Q rows 3Br/4..Br"]
    end
    subgraph SplitK["Split-K"]
        WK1["Warp 0: K/V cols 0..Bc/4"]
        WK2["Warp 1: K/V cols Bc/4..Bc/2"]
        WK3["Warp 2: K/V cols Bc/2..3Bc/4"]
        WK4["Warp 3: K/V cols 3Bc/4..Bc"]
    end
```

**Split-Q** (default): Each warp processes a subset of Q rows against the full K/V block. No inter-warp reduction needed, eliminating synchronization inside the inner loop. **Split-K**: Each warp processes all Q rows against a K/V slice; requires cross-warp reduction. Used only when $B_r$ is too small to split.

### 4.3 Causal Masking Skip

For causal attention, a Q-block at row index $i$ only interacts with K-blocks at $j \leq i$. v2 skips entire K/V blocks where $j > i$. When $j < i$ the entire tile is unmasked. Only diagonal tiles need element-wise masking. Skipped fraction: $\approx \frac{1}{2}(1 - 1/T)$ where $T = \lceil N/B_c \rceil$.

### 4.4 Backward Pass Parallelism

v1 requires separate kernel launches for $\partial V$, $\partial Q$, $\partial K$. v2 fuses into a single kernel: $\partial V$ parallelizes over K/V blocks, $\partial Q$/$\partial K$ over Q blocks, with warp-level splitting within each thread block.

### 4.5 Read the benchmark

The v2 paper reports about twice the speed of v1 on A100 in its evaluation. Forward attention, backward attention, and end-to-end training are separate measurements. Compare one curve at the same head dimension, sequence length, mask, and precision before interpreting a speedup. [FlashAttention-2 §4](https://arxiv.org/html/2307.08691v1#S4)

---

## 5. FlashAttention v3 — Hopper-Specific Optimizations

FlashAttention v3 (Dao & Shah, 2024) exploits three Hopper-exclusive features.

### 5.1 Hardware Primitives

- **Tensor Memory Accelerator (TMA):** Asynchronous HBM-to-SMEM copy without CUDA core involvement. Handles swizzling, bounds checking, and completion signals.
- **`wgmma` (Warp-Group MMA):** Four warps execute asynchronous matrix multiply-accumulate together. The instruction is issued with an operand layout supported by the selected shape and precision.
- **Warp Specialization:** Producer warps issue TMA loads and consumer warps execute matrix multiplies. Pipeline synchronization keeps a shared-memory tile alive until its consumers finish.

### 5.2 Producer-Consumer Pipeline

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
sequenceDiagram
    participant P as Producer Warps (0-1)
    participant SMEM as Shared Memory
    participant C as Consumer Warps (2-3)
    P->>SMEM: TMA load Q_i, K_j
    SMEM->>C: wgmma Q_i K_j^T -> S_ij in regs
    Note over C: Online softmax update in registers
    P->>SMEM: TMA load V_j (overlapped)
    SMEM->>C: wgmma P_ij V_j -> O_i accum
    Note over P,C: Pipeline: P loads j+1 while C computes j
```

### 5.3 Two-Stage Pipelined Softmax

1. **Stage A:** `wgmma` computes $Q_i K_j^T$. Consumer waits on MMA barrier.
2. **Stage B:** Online softmax rescaling of $\mathbf{o}$ using $m_j, \ell_j$. Producer simultaneously issues TMA for $K_{j+1}, V_{j+1}$.
3. **Stage C:** `wgmma(P_j, V_j)` accumulates into output.

Softmax latency is hidden behind the next tile's MMA.

### 5.4 FP8 Forward Path

Hopper supports FP8 E4M3 with `wgmma`. v3 uses E4M3 for $QK^T$ and $PV$, accumulating in FP32:

```python
def flash_attention_v3_forward_fp8(Q, K, V, B_r=128, B_c=128):
    for i in range(0, N, B_r):
        o_acc = zeros(B_r, d, dtype=float32)
        m_acc, l_acc = init_online_softmax(B_r)
        for j in range(0, N, B_c):
            S_ij = wgmma(TMA_load(Q, i), TMA_load(K, j).T)  # FP8xFP8 -> FP32
            m_new = max(m_acc, rowmax(S_ij))
            P_ij = exp(S_ij - m_new)
            o_acc = rescale(o_acc, m_acc, m_new) + wgmma(P_ij, TMA_load(V, j))
            l_acc = rescale(l_acc, m_acc, m_new) + rowsum(P_ij)
            m_acc = m_new
        write_output(O, i, o_acc / l_acc)  # FP32 -> FP16
```

### 5.5 Performance Numbers

In the paper's FP16 attention benchmarks on H100 SXM5, FA3 runs about 1.5–2.0× faster than FA2 in the forward pass and reaches up to 740 TFLOP/s. The benchmark varies sequence length and adjusts batch size to keep the total at 16K tokens. These are attention-kernel measurements. [FlashAttention-3 §4.1](https://arxiv.org/html/2407.08608#S4.SS1)

---

## 6. FlashAttention v4 (Beta) — Blackwell and Beyond

The FA4 paper targets Blackwell B200. Its Tensor Cores process matmul work much faster than the earlier Hopper generation, while exponential throughput and shared-memory bandwidth scale more slowly. The bottleneck can move to the softmax or to feeding operands even though the attention formula stays the same. [Zadouri et al., FlashAttention-4 §§2–3](https://arxiv.org/html/2603.05451v1#S3)

### 6.1 Follow a forward tile

1. Load query and KV tiles. Launch $QK^\top$ with Blackwell's asynchronous `tcgen05.mma` and hold the score tile in tensor memory (TMEM).
2. Softmax warps consume a ready score tile while the Tensor Cores work on another query tile. The two query tiles give the scheduler independent work while a softmax is in flight.
3. Compute the exponential using both the hardware path and a polynomial path on otherwise available FMA units. Convert probabilities to the operand precision, then submit the weighted-value matmul $PV$. Rescale the running numerator and denominator only when their common exponent reference needs to move. [FA4 §§3.1.2–3.1.4 and Figure 1](https://arxiv.org/html/2603.05451v1#S3.SS1)

**Worked rescaling.** Use base-2 scores and an illustrative threshold of 2. With current reference $m=0$, numerator $O=2$ and denominator $\ell=1$, a score of $1$ with value $8$ gives weight $2^{1-0}=2$. Keep $m=0$ and update $(O,\ell)$ to $(18,3)$. A later score of $4$ with value $4$ moves the reference to $4$. Scale the old state by $2^{0-4}=1/16$, then add the new contribution with weight 1. The final output is $(18/16+4)/(3/16+1)=82/19$. Direct evaluation in the original basis gives $(2+2\cdot8+16\cdot4)/(1+2+16)=82/19$. Referencing both sums to the same exponent is the invariant. A finite-precision kernel bounds the slack to keep the computation stable.

### 6.2 What the two CTAs share in the backward pass

One gradient is $dQ=dS\,K$. If adjacent KV partitions contain $K_0,K_1$, each query row needs contributions from **both**. Blackwell's paired MMA divides the output rows between two thread blocks. Each CTA exchanges the needed part of its $dS$ tile through distributed shared memory, so both have the pieces needed to reduce across both KV partitions for their own rows. The resulting wider reduction combines contributions before global accumulation. The paper's model for the selected tile drops from 3,328 to 2,688 shared-memory cycles with the paired kernel, while the modeled MMA time stays at 2,560 cycles. [FA4 §3.2.3, Figure 3 and Table 3](https://arxiv.org/html/2603.05451v1#S3.SS2)

### 6.3 Read the benchmark in context

In §5, the authors benchmark BF16 on B200 with 32K total batch tokens and a range of sequence lengths. For the forward and head-width-128 comparison in Figure 4, they report up to 1.3× over cuDNN 9.13 and 2.7× over the tested Triton implementation. To reproduce the comparison, fix head layout, sequence lengths, mask, and forward or backward mode. Time warmed kernels and compare outputs and gradients with a reference. Use the engine's versioned compatibility matrix for paged cache layouts, specialized attention variants, and GPU support. [FA4 §5, Figure 4 and Appendix A](https://arxiv.org/html/2603.05451v1#S5) · [CuTe implementation](https://github.com/Dao-AILab/flash-attention/tree/main/flash_attn/cute)

---

## 7. Backward Pass — Gradient Without Materializing P

### 7.1 Gradient Equations

Given upstream $dO \equiv \partial L / \partial O$, the attention output is $O = PV$ where $P = \text{softmax}(QK^T/\sqrt{d})$.

**Step 1:** $dV = P^T \cdot dO$

**Step 2:** $dP = dO \cdot V^T$

**Step 3 (key identity):** The softmax Jacobian gives, for a single row $i$:

$$\frac{\partial \ell}{\partial S_{ij}} = \sum_m \frac{\partial \ell}{\partial P_{im}} P_{im}(\delta_{mj} - P_{ij}) = P_{ij}\!\left(dP_{ij} - \sum_m dP_{im} P_{im}\right)$$

Defining $D = \text{rowsum}(dO \odot O) \in \mathbb{R}^{N}$:

$$\boxed{dS = P \odot \left(dP - D \cdot \mathbf{1}^T\right)}$$

**Step 4:** $dQ = dS \cdot K / \sqrt{d}$, $\quad dK = dS^T \cdot Q / \sqrt{d}$

### 7.2 Tiled Backward Strategy

The backward pass recomputes $S_{ij}, P_{ij}$ on-the-fly from stored $Q, K$ blocks. Each thread block:

1. Loads $Q_i, K_j, V_j, dO_i$ from HBM.
2. Recomputes $S_{ij} = Q_i K_j^T / \sqrt{d}$ in SRAM using saved $m_i, \ell_i$.
3. Computes $dS_{ij} = P_{ij} \odot (dO_i V_j^T - D_i)$.
4. Accumulates $dV_j, dQ_i, dK_j$ in SRAM, writes to HBM after the loop.

Memory savings: only $O_i, m_i, \ell_i$ stored during forward ($\sim Nd$ total), not the $N \times N$ attention matrix.

---

## 8. Tile-Sizing Math

### 8.1 SRAM Budget Constraint

Tile sizes $B_r$, $B_c$ must satisfy:

$$B_r d + 2B_c d + B_r B_c + B_r d + 2B_r \leq M$$

where $M$ is per-thread-block SRAM. The heuristic selects the largest powers of 2 fitting:

$$B_r B_c + (B_r + 2B_c)d \leq M$$

Practical defaults (H100, 228 KB/SM, 1 block/SM, FP16):

| $d$ | $B_r$ | $B_c$ | SRAM used |
|-----|-------|-------|-----------|
| 64 | 128 | 128 | ~196 KB |
| 128 | 64 | 128 | ~188 KB |
| 256 | 32 | 64 | ~156 KB |

### 8.2 Worked Example ($d=128$, H100, 228 KB)

Try $B_r = 128$, $B_c = 128$: $5 \times (128 \times 128 \times 2) + 512 = 164{,}352$ bytes $= 160.5$ KB $\leq 228$ KB. Fits with 1 block/SM (228 / 160.5 = 1.4).

---

## 9. Variants — Causal, Sliding-Window, and Masked

### 9.1 Causal Attention

$S_{ij}$ masked when $j > i$. In the tiled kernel: skip blocks where $j_{\text{start}} > i_{\text{end}}$; no mask needed when $j_{\text{end}} \leq i_{\text{start}}$; element-wise mask only on diagonal tiles.

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
graph TD
    subgraph "Causal Tile Classification"
        A["j_end <= i_start"] --> B["Fully visible: no mask"]
        C["j_start > i_end"] --> D["Fully masked: SKIP"]
        E["Diagonal passes through"] --> F["Element-wise mask in SRAM"]
    end
```

### 9.2 Sliding-Window Attention

Restricts attention to a local window of $W$ tokens: $S_{ij} = -\infty$ if $|i-j| > W$. The inner loop iterates over only $\lceil 2W/B_c \rceil$ blocks instead of $\lceil N/B_c \rceil$, reducing FLOPs and traffic by $N/(2W)$.

### 9.3 Arbitrary Masks

**Block-sparse mask:** Boolean matrix $M \in \{0,1\}^{T_r \times T_c}$ selects blocks to compute. **Per-element mask:** Loaded as a separate tensor, applied in SRAM ($B_r \times B_c$ bytes overhead). v2/v3 support all variants via `mask_type` with zero extra HBM for causal/sliding-window (implicit masks).

---

## 10. FlashDecoding — Parallelizing the Decode Step

### 10.1 The Decode Bottleneck

During autoregressive inference, each step processes $N_q = 1$ query token against the full KV cache ($N_{kv}$ = 32K-128K). Arithmetic intensity is $O(d)$ FLOPs/byte — deeply memory-bound. With batch=1 the GPU is severely underutilized.

### 10.2 Split-K Parallelism

FlashDecoding splits the KV cache into chunks along the key dimension, assigning each to a thread block:

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TD
    subgraph "FlashDecoding Split-K"
        TB1["TB 0: K 0:Bc"]
        TB2["TB 1: K Bc:2Bc"]
        TBn["TB T-1"]
    end
    TB1 --> Reduce["Reduction: combine partial O, m, l"]
    TB2 --> Reduce
    TBn --> Reduce
    Reduce --> Out["Final O"]
```

Each thread block computes partial $(o_{\text{partial}}, m_{\text{partial}}, \ell_{\text{partial}})$. Final reduction uses the online softmax update:

1. $m_{\text{global}} = \max_t m_t$
2. $\ell_t' = e^{m_t - m_{\text{global}}} \ell_t$, $o_t' = e^{m_t - m_{\text{global}}} o_t$
3. $O = \sum_t o_t' / \sum_t \ell_t'$

For each head or head group handled by the kernel, more KV splits provide more independent work. The split count trades GPU occupancy against partial-result storage and merge work.

### 10.3 Worked reduction across two KV splits

For one query, split A has scores $(0,0)$ and scalar values $(2,4)$. It returns $(m,\ell,o)=(0,2,6)$. Split B has score $\log 2$ and value 9, so it returns $(\log 2,1,9)$.

1. The global maximum is $\log 2$.
2. Rescale A by $e^{0-\log 2}=1/2$. B's scale is 1.
3. The merged output is $(6/2+9)/(2/2+1)=6$. Direct softmax gives weights $(1/4,1/4,1/2)$ and the same result.

The authors' CodeLlama-34B generation benchmark sweeps context lengths from 512 to 64K at batch size one. It shows the largest gains at long context, where ordinary query-side tiling exposes little parallel work for one new token. [Flash-Decoding experiments](https://pytorch.org/blog/flash-decoding/)

---

## 11. Integration with KV Cache and Paged Memory

Production inference engines ([KV Cache](../L8_Inference_and_Serving/01_KV_Cache.md)) store the KV cache in non-contiguous pages. Two approaches:

**Approach 1 (in-kernel page table):** Kernel receives `block_table[batch][page_num] -> physical_page_id`. One extra HBM read per tile. Used by vLLM/SGLang for latency-sensitive single-batch decode.

**Approach 2 (pre-copy):** Gather paged KV cache into contiguous buffer before calling FlashAttention. $O(N_{kv} d)$ copy overhead, used for large-batch prefill where the cost is amortized.

FlashDecoding aligns split boundaries with page boundaries ($B_c$ is a multiple of page size $P$), so each thread block reads contiguous pages.

---

## 12. Comparison Table of Attention Kernel Variants

| Feature | Naive | FA v1 | FA v2 | FA v3 | FlashDecoding |
|---------|-------|-------|-------|-------|---------------|
| HBM traffic | $\Theta(N^2)$ | $\Theta(N^2 d^2\!/M)$ | $\Theta(N^2 d^2\!/M)$ | $\Theta(N^2 d^2\!/M)$ | $\Theta(N_{kv} d)$ |
| Arithmetic intensity | $O(d)$ | $O(M/d)$ | $O(M/d)$ | $O(M/d)$ | $O(d)$ per block |
| SRAM required | None | ~100 KB | ~100 KB | ~160 KB | ~100 KB |
| Parallelism axis | Batch | Batch and heads in the original implementation | Q-blocks | Q-blocks+warp-spec | KV-splits |
| Target hardware | Any GPU | Ampere+ | Ampere+ | Hopper | Ampere+ |
| Forward vs. naive | 1x | 2-4x | 4-8x | 6-12x | ~10x decode |
| Backward vs. naive | 1x | 2-4x | 4-8x | 6-10x | N/A |
| FP8 support | -- | -- | -- | E4M3 | -- |
| Causal skip | No | Partial | Yes | Yes | Yes |

---

## 13. End-to-End Pipeline Flowchart

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TD
    A["Input: Q, K, V in HBM"] --> B{"Mode?"}
    B -->|"Training / Prefill"| C["FA v2/v3 Forward"]
    B -->|"Decode Nq=1"| D["FlashDecoding"]

    C --> E["Tile Q into Br blocks"]
    E --> F["Iterate K/V blocks per Q block"]
    F --> G["Online softmax accumulate in SRAM"]
    G --> H["Write O, save m and l"]

    H --> I["Backward: receive dO"]
    I --> J["Recompute S, P on-the-fly"]
    J --> K["dS = P odot dP - D"]
    K --> L["Accumulate dQ, dK, dV in SRAM"]
    L --> M["Write gradients to HBM"]

    D --> N["Split KV into T chunks"]
    N --> O["Each TB: partial softmax + O"]
    O --> P["Reduce partial results"]
    P --> Q["Final O"]

    style C fill:#69f,stroke:#333
    style D fill:#f96,stroke:#333
    style M fill:#9f6,stroke:#333
    style Q fill:#9f6,stroke:#333
```

---

## 14. Numbers to Memorize

| Quantity | Value | Context |
|----------|-------|---------|
| Naive attention AI ($d$=128, FP16) | ~62 | FLOPs/byte ($\approx d/2$) |
| H100 SXM FP16 ridge point | ~295 | FLOPs/byte |
| H100 SXM FP16 peak | 989 | TFLOPS |
| H100 SXM FP8 dense peak | 1,979 | TFLOPS |
| H100 SXM HBM bandwidth | 3.35 | TB/s |
| H100 shared memory per SM | 228 | KB |
| A100 shared memory per SM | 164 | KB |
| FA v1 teaching traffic model | ~82 FLOPs/B | $N=4096$, $d=128$, 100 MiB traffic under the explicit no-cache assumptions in §3.3 |
| FA v1 state placement | KV tile reused across query tiles | Query-row statistics and normalized output are read and written in Algorithm 1 |
| FA v2 speedup over v1 | ~2x | A100 end-to-end |
| FA v3 speedup over v2 | ~1.5x | H100 end-to-end |
| v3 FP8 vs. v2 FP16 | ~2x | H100 |
| v3 % of H100 peak FP16 | 75% | practical roofline |
| Default tile ($d$=128, H100) | $B_r$=64, $B_c$=128 | rows |
| Online softmax correction | $e^{m^{old} - m^{new}}$ | dimensionless |
| dS identity | $P \odot (dP - D)$ | $D = \text{rowsum}(dO \odot O)$ |
| Flash-Decoding split reduction | local maxima and weighted sums | see the worked example in §10.3 |
| FLOPs for attention | $4N^2 d$ | per head |
| Memory for naive attn matrix | $2N^2$ | bytes FP16 |
| Forward stored intermediates | $O_i, m_i, \ell_i$ | ~$Nd + 2N$ per head |

---

## 15. References

1. Dao, T. et al. (2022). "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness." *NeurIPS*. [arXiv:2205.14135](https://arxiv.org/abs/2205.14135)
2. Dao, T. (2023). "FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning." [arXiv:2307.08691](https://arxiv.org/abs/2307.08691)
3. Dao, T. & Shah, G. (2024). "FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-Precision." [arXiv:2407.08608](https://arxiv.org/abs/2407.08608)
4. Milakov, M. & Gimelshein, N. (2018). "Online normalizer calculation for softmax." [arXiv:1805.02867](https://arxiv.org/abs/1805.02867)
5. Dao, Haziza, Massa and Sizov (2023). [Flash-Decoding for long-context inference](https://pytorch.org/blog/flash-decoding/).
6. NVIDIA (2024). "Hopper Tuning Guide." *CUDA Toolkit Documentation*.
7. Kwon, W. et al. (2023). "Efficient Memory Management for Large Language Model Serving with PagedAttention." *SOSP*.
8. [Zadouri et al., *FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling*](https://arxiv.org/html/2603.05451v1).

---

## 16. Stack Links

**Up (deeper):**
- [CUDA Optimization](02_CUDA_Optimization.md) — shared memory banking, warp-level primitives
- [Memory Hierarchy and Roofline](../L3_Microarchitecture/03_Memory_Hierarchy_and_Roofline.md) — roofline model fundamentals
- [Attention Mechanisms](../L6_Algorithms_and_Models/02_Attention_Mechanisms.md) — scaled dot-product attention definition

**Down (higher level):**
- [Cutting Edge Kernels](06_Cutting_Edge_Kernels.md) — fused kernels beyond attention (SSD, linear attention)
- [KV Cache](../L8_Inference_and_Serving/01_KV_Cache.md) — paged attention and cache management
- [Batching and Scheduling](../L8_Inference_and_Serving/03_Batching_and_Scheduling.md) — continuous batching with FlashDecoding
- [Transformer Architecture](../L6_Algorithms_and_Models/01_Transformer_Internals.md) — attention in the full model

**Lateral:**
- [GPU Architecture](../L3_Microarchitecture/02_GPU_Architecture.md) — SM structure, tensor cores, memory hierarchy
- [Quantization](../L6_Algorithms_and_Models/05_Quantization.md) — FP8 formats and numerical properties
- [Distributed Training](../L7_Training_Stack/01_Parallelism_Strategies.md) — sequence-parallel attention across nodes
