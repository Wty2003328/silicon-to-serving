# L2 — Digital Design for AI: Interview Questions

Consolidated interview Q&A and worked problems from every page in `L2_Digital_Design_for_AI/`, moved here to keep topic pages focused on concepts. Each section links back to its source page for full context.

---

## Digital Design for AI — Pipelining, CDC, NoC, Async Copies

*From [Digital_Design_For_AI.md](../L2_Digital_Design_for_AI/04_Digital_Design_For_AI.md)*

**Q1.** *Why can't NVIDIA push tensor cores to 4 GHz on Blackwell?*

Three compounding limits: (a) The 5-stage FMA pipeline already has only ~80 ps per stage; halving to 2 GHz → 4 GHz target would need ~10 stages, doubling pipeline-FF area (which already approaches the multiplier area). (b) Voltage scaling: $V_{dd}$ would need to rise ~100 mV to maintain noise margin at the higher frequency, blowing up dynamic power as $V^2$. (c) di/dt droop becomes uncontrollable — the L0 deep-trench caps can't supply 2× the burst current without physically more cap area. Net: 4 GHz is achievable only at TDP that exceeds the 1 000 W package budget by ~2×.

**Q2.** *How much can a cross-die hop affect latency?*

Suppose the additional path costs 10 cycles round trip. It increases a 50-cycle hit by 20% and a 300-cycle miss by 3.3%. To attribute an observed difference to placement, control cache residency and measure a dependent chain. The example does not assume a published B200 hop latency.

**Q3.** *How do TMA and warpgroup MMA overlap work on Hopper?*

One producer initiates a tile transfer and signals readiness through a barrier. A consumer warpgroup waits for the tile and issues asynchronous matrix work. Use a second buffer for the next transfer while the current one executes. With 30 units of copy and 50 of compute, an ideal steady-state iteration approaches 50 units instead of 80. Startup, drain and synchronization still cost time.

**Q4.** *What happens if a designer omits the latch in the ICG cell?*

The enable signal can glitch (briefly toggle) due to combinational hazards in the controller. Without the latch, glitches pass through the AND gate → spurious rising clock edges → flip-flops in the gated cluster sample mid-cycle → state corruption that's nearly impossible to debug because it depends on signal-arrival timing. The latch holds EN stable across a clock period, eliminating the glitch path. This is one of the canonical "if you remember nothing else about clock gating, remember the latch" rules.

**Q5.** *Why is dimension-order routing provably deadlock-free?*

Cycles in routing dependency graph require packets that route in non-monotonic dimension orderings (e.g., one packet routes X-then-Y while another routes Y-then-X, creating a hold-and-wait cycle). DOR forces every packet to traverse X first, then Y — eliminates the cycle by construction. Tradeoff: bandwidth utilization drops because some long X+Y trips can't shortcut through alternative routes. VCs let you have BOTH adaptive routing AND deadlock freedom by giving certain traffic classes their own dedicated channels that can't be blocked by congestion in the other classes.

---

## FP Unit Design — Multipliers, Wallace Trees, FMA, MX Formats

*From [FP_Unit_Design.md](../L2_Digital_Design_for_AI/02_FP_Unit_Design.md)*

**Q1.** *Derive why the Wallace tree depth is logarithmic in $N$ but not in base 2.*

A 3:2 compressor takes 3 input rows and produces 2 output rows. Per level, row count is multiplied by 2/3. After $L$ levels, $N \cdot (2/3)^L = 2$ (so a final CPA can sum the last 2 rows). $L = \log_{3/2}(N/2)$. Base 1.5, not 2, because each level's compression is a factor of 1.5×, not 2×.

**Q2.** *MXFP4 has 4.25 bits/element amortized but uses 4-bit elements. Explain the discrepancy.*

In MXFP4, one eight-bit E8M0 scale is shared across 32 E2M1 elements. The group needs 128 bits for codes and 8 for the scale, giving 4.25 bits per element before padding. Each E2M1 code has its own sign, exponent and mantissa.

**Q3.** *A B200 lists dense peaks of 9,000 TFLOP/s at FP4 and 4,500 TFLOP/s at FP8. Can you predict a kernel speedup from this?*

Those are device peaks. A compute-limited kernel could approach a factor of two at comparable utilization. An operand-limited kernel also pays for scales and output writes. If 100 MB of FP8 input becomes 50 MB of FP4 codes plus 6.25 MB of local scales, while output stays at 50 MB, the byte ratio is only `150 / 106.25 ≈ 1.41`. [Follow the data path](../L3_Microarchitecture/04_Blackwell_Architecture.md).

**Q4.** *Why is the LZA used instead of computing leading zeros after the CPA?*

If you waited for the CPA, the leading-zero count and the subsequent shift would add ~6–8 FO4 to the critical path, blowing the 50 ps budget per FMA stage and forcing $f_{\max}$ down ~25%. The LZA is a parallel boolean network that predicts the LZ count in ~3.5 FO4, completing before or at the same time as the CPA. The shifter starts immediately.

**Q5.** *Why does FP6 underperform what mantissa-area math predicts?*

FP6 has M=3, so a 3×3 = 9 partial-product multiplier — much smaller than FP8's 16. By the area-only argument, FP6 should give ~1.4× FP8 throughput. In practice it gives ~1.1×. Two reasons: (a) the 6-bit datapath doesn't divide evenly into power-of-two byte-addressable memory (8 ÷ 6 = 1.33 elements/byte → packing wastes 25% of bits or requires complex unpacking logic), and (b) 6-bit operands need an additional MUX layer to share the multiplier with the 4 / 8 / 16-bit pathways, eating most of the area win. Architects therefore prefer pure powers of two; FP6 only makes sense as a research format.

---

## On-Chip Memory Hardware — SRAM, Register File, TMEM, L2

*From [On_Chip_Memory_Hardware.md](../L2_Digital_Design_for_AI/01_On_Chip_Memory_Hardware.md)*

**Q1.** *How can a Blackwell SM reuse operands without loading a new element for every multiply?*

A 128 × 128 by 128 × 128 matrix product consumes 32,768 input elements for 2,097,152 multiply-adds. Each input element contributes to 128 products. Tile reuse reduces the required traffic across the shared-memory boundary. On SM100, `tcgen05.mma` accumulates into tensor memory. Hopper uses a different warpgroup instruction path. [PTX fifth-generation Tensor Cores](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tensorcore-5th-generation)

**Q2.** *You're allocating a 64×64 tile in SMEM as `__shared__ float A[64][64]` and 32 threads in a warp transpose-load column-major (each thread reads `A[k][threadIdx.x]` for k∈[0,63]). What's the bank conflict?*

For distinct FP32 addresses in one column, a stride of 64 words maps every lane to bank zero. Padding the leading dimension to 65 gives bank `65i mod 32 = i mod 32`, covering all 32 banks. This costs 1/64 extra storage. The change eliminates this conflict. End-to-end speedup depends on how much time those loads consumed.

**Q3.** *Why isn't TMEM just a renamed bigger SMEM?*

On SM100, `tcgen05.mma` can accumulate into TMEM while operands arrive through shared memory. This keeps a live tile out of the register file. A $128$×$128$ FP32 tile uses 64 KiB of TMEM. The epilogue loads the completed values into registers with `tcgen05.ld`. [Worked Blackwell data path](../L3_Microarchitecture/04_Blackwell_Architecture.md#4-tmem--tightly-coupled-memory-for-tensor-cores).

**Q4.** *Estimate the bitcell area cost of a true 6R/2W register file vs 1R/1W banked + operand collector, both for 256 KB.*

Under the illustrative square-of-port-count rule, eight ports versus two gives `8² / 2² = 16` times the bitcell area. This is only a relative model. Real area depends on ports, wiring, arbitration and the library cell. A banked design must also account for conflicts.

**Q5.** *Why does an LLM with a 70 GB working set still benefit from L2 at all?*

The full working set doesn't fit, but *transient* working sets do: FlashAttention's row sums and exp-max statistics live entirely in L2 across tile passes (~MB scale); KV-cache pages just fetched from HBM are reused once (in fmha epilogue) before being evicted; activations from forward pass are re-read by the next layer's backward pass within microseconds. L2 catches these short-lived high-reuse buffers. Without L2, every reduction would round-trip through HBM and decode would slow ~3×.

---

## Systolic Arrays & Dataflow — Spatial MAC Organization

*From [Systolic_Arrays_and_Dataflow.md](../L2_Digital_Design_for_AI/03_Systolic_Arrays_and_Dataflow.md)*

**Q1.** *A 128×128 systolic array does $C = A \cdot B$ where $A \in \mathbb{R}^{128 \times 1024}$, $B \in \mathbb{R}^{1024 \times 128}$. How many cycles total? Effective utilization?*

Pre-load weights: 128 cycles. Stream activations: K = 1024 cycles. Drain output: 127 cycles. Total: ≈ 1 280 cycles. Useful work: $128 \cdot 128 \cdot 1024 = 16.78$ M FMAs across $128^2 = 16\,384$ MACs. Each MAC averages ~$16.78\text{ M}/(16\,384 \cdot 1\,280) \approx 80\%$ utilization. The 20% loss is the fill+drain — amortizable by tiling.

**Q2.** *Why does a TPU MXU outperform a GPU SM on dense GEMM despite having fewer total MACs?*

Three reasons: (a) Weight-stationary dataflow reuses each weight 128 times before eviction → ~128× lower weight bandwidth. (b) Operands flow PE-to-PE through register-style pipelined links — no SMEM/RF round-trips. (c) The systolic array is uniformly utilized (no operand-collector arbitration losses). The GPU pays for general-purpose flexibility with operand-fetch bandwidth.

**Q3.** *Why is output-stationary preferred for FlashAttention's per-tile inner loop?*

For each query tile, process successive key and value tiles and update the output numerator, maximum and normalization sum. Keeping this state on chip avoids writing a full score matrix. The score tile itself can be discarded after its contribution. [FlashAttention walkthrough](../L5_Kernels_and_Programming/05_FlashAttention_Deep_Dive.md)

**Q4.** *How many wafers might a 70B model need at one byte per weight?*

At 44 GB of on-chip SRAM per WSE-3T, 70 GB of weights require at least two wafers. With ideal placement that leaves 18 GB total for all other state. Layer boundaries, KV, activations and replication can raise the count. [Cerebras describes its inference placement](https://www.cerebras.ai/blog/how-we-deploy-trillion-parameter-frontier-models-on-cerebras). Distinguish this from [weight streaming in training](https://www.cerebras.ai/blog/what-is-appliance-mode).

**Q5.** *Estimate the operand-bandwidth saving of weight-stationary 128×128 systolic vs equivalent throughput general-purpose MAC array.*

Compare two idealized input paths, ignoring output and fill/drain costs. A 128 × 128 array running at 1 GHz performs 16,384 FMAs per cycle. Fetching two independent 16-bit inputs per FMA costs 65,536 bytes per cycle. With weights resident, feeding 128 new 16-bit activations per cycle costs 256 bytes, or 256 GB/s. That gives a factor of 256 for these assumptions. Charging another 128 inputs per cycle for streamed weights reduces it to 128.

