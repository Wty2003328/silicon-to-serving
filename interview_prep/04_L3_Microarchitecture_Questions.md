# L3 — Microarchitecture: Interview Questions

Consolidated interview Q&A and worked problems from every page in `L3_Microarchitecture/`, moved here to keep topic pages focused on concepts. Each section links back to its source page for full context.

---

## AMD Instinct — CDNA 3 / CDNA 4 / Helios

*From [AMD_Instinct.md](../L3_Microarchitecture/05_AMD_Instinct.md)*

**Q1.** *Why test chiplets before assembly?*

Assume eight dies, each with an independent 95% chance of working. Using untested parts, the chance all eight work is 0.95⁸ ≈ 66%. With perfect prescreening, eight good dies require 8 / 0.95 ≈ 8.42 fabricated dies on average. Assembly defects and testing costs still matter. Compare cost per working package after accounting for both.

**Q2.** *Which peak should you use to compare low-precision kernels?*

Match format, scale representation, sparsity, accumulation precision and power configuration. A sparse peak that assumes half the weights can be skipped overstates the available throughput for a dense model. Time the same quantized layer at matched output quality, including conversions and any extra memory traffic.

**Q3.** *Does an eight-chiplet accelerator automatically give eight tensor-parallel ranks?*

A rank is a software participant in a collective. Start with the devices and partitions exposed by the runtime. Within one logical device, the hardware may distribute thread blocks across several compute dies. For a multi-device job, measure the inter-device exchange separately from internal memory traffic.

**Q4.** *How does a 256-thread block map to AMD and NVIDIA execution groups?*

[ROCm’s hardware table](https://rocm.docs.amd.com/en/latest/reference/gpu-arch-specs.html) lists 64 lanes per wavefront on MI300X and MI355X. That gives four wavefronts, compared with eight 32-thread NVIDIA warps. A reduction written for 32 lanes needs an additional combine step to cover all 64 lanes when ported.

**Q5.** *How would you compare RCCL and NCCL AllReduce results?*

Match ranks, placement, message sizes, algorithm, datatype and warm-up. For an eight-rank ring, each rank sends 2 × 7/8 times the tensor size. A 1 GB tensor completed in 5 ms yields 200 GB/s of algorithm bandwidth and a ring-equivalent rate of 350 GB/s. Check which metric the benchmark reports.

---

## Blackwell Architecture and Vera Rubin

*From [Blackwell_Architecture.md](../L3_Microarchitecture/04_Blackwell_Architecture.md)*

**Q1.** *Which data benefits from tensor memory on Blackwell SM100?*

A 128 × 128 FP32 accumulator is 64 KiB. Keeping it in TMEM while stepping through reduction tiles frees registers for other work. The epilogue must still read the final result, apply any conversion and store it. Compare register pressure, active thread blocks and epilogue time before concluding that the new schedule wins.

**Q2.** *How would you isolate a possible B200 cross-die cost?*

Use dependent loads to expose latency and independent streams for bandwidth. Separate cache-resident working sets from larger sets that reach HBM. If placement cannot be controlled or verified, report the distribution for the observed device and avoid attributing a slower sample to a particular die.

**Q3.** *How long does it take to dispatch 900 MB of activations within each NVL72 generation?*

For symmetric links, halve the bidirectional rating to estimate one-way injection. A GB200 GPU has 1.8 TB/s summed over directions, so 0.9 GB / 900 GB/s = 1 ms. Vera Rubin NVL72 lists 3 TB/s per GPU, giving 0.9 GB / 1,500 GB/s = 0.6 ms. These are lower bounds. Include destination skew, startup and a separate combine phase. [NVIDIA specifications](https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/)

**Q4.** *Does host offload solve long-context decode?*

With 80 layers, eight KV heads, 128 elements per head and two-byte elements, each position costs 2 × 80 × 8 × 128 × 2 = 327,680 bytes. One million positions need about 328 GB. If every step reads 20 GB remotely over a measured 200 GB/s path, that path alone takes 100 ms. A larger pool can raise concurrency while bandwidth still constrains latency.

**Q5.** *How does a faster matrix engine affect the whole step?*

If 60% of a step is matrix work, doubling its speed gives an ideal step time of 0.6/2 + 0.4 = 0.7 times the original, a 1.43× speedup. Count scale conversion, communication and memory traffic before treating the gain as achievable.

---

## Cloud-Vendor ASICs — AWS Trainium / Inferentia, Meta MTIA

*From [Cloud_ASICs.md](../L3_Microarchitecture/08_Cloud_ASICs.md)*

**Q1.** *Why test multipath transport with synchronized traffic?*

A few large flows can collide on one route. Splitting packets across paths may reduce that imbalance, but the final destination port still sets an upper bound. Compare the slowest rank and collective tail under identical offered load and a controlled path failure.

**Q2.** *Estimate the forward-only compute ceiling for a dense 70B model on eight Trainium3 chips, each sustaining a hypothetical 1.3 PFLOP/s.*

Approximate work per token as 2 × 70 billion = 140 GFLOP. Divide 8 × 1.3 × 10¹⁵ by 140 × 10⁹ for about **74,300 tokens/s** across the group. Tensor parallelism splits the work, so the device count enters only once. This excludes attention overhead, synchronization, backward computation and optimizer updates.

**Q3.** *What would make a recommendation model memory-bound?*

Suppose an embedding lookup performs 0.1 FLOP per byte and measured random reads reach 200 GB/s. The memory ceiling is 20 GFLOP/s. Raising a 4 TFLOP/s compute peak alone cannot improve that bound. Check cache hits, request coalescing and active memory channels.

**Q4.** *When can an SRAM-based decode processor repay a handoff?*

For [Trainium3SR’s limited-preview design](../L3_Microarchitecture/08_Cloud_ASICs.md#11-generation-map), assume a 12 ms transfer penalty and a saving of 1.5 ms per subsequent step. Eight steps recover the overhead, and 40 steps save 48 ms net. Recheck the gap between the first and second tokens for interactive traffic.

**Q5.** *How should a compiler backend for MTIA be evaluated?*

Trace one model operator from the framework graph to the generated kernel. Inspect unsupported operators, partition boundaries and intermediate copies. If host fallback takes 3 ms in a 10 ms request, even doubling the speed of all remaining work leaves 6.5 ms.

---

## GPU Architecture — The SIMT Reference Chip

*From [GPU_Architecture.md](../L3_Microarchitecture/02_GPU_Architecture.md)*

**Q1.** *A kernel needs 80 registers per thread in 256-thread blocks. What is the register-limited occupancy with 65,536 registers and 64 warp slots per SM?*

Each block needs 20,480 registers, so at most three whole blocks fit before allocation rounding. That gives 24 warps and 37.5% occupancy. Check shared memory and other block limits too. Throughput depends on whether ready instructions hide stalls.

**Q2.** *What does a larger shared-memory allocation change relative to a TMEM allocation?*

Shared memory buffers operands for cooperative work. Blackwell’s fifth-generation Tensor Core instructions can accumulate results in a separate tensor memory allocation. Increasing one capacity does not enlarge the other. Check both footprints when choosing a pipeline depth.

**Q3.** *Estimate work and minimum traffic for a dense BF16 GEMM with M = N = K = 8,192 and FP32 output.*

Count 2 × 8,192³ ≈ 1.10 × 10¹² FLOP. Reading two inputs once and writing one output costs (2 + 2 + 4) × 8,192² = 536,870,912 bytes. Ideal arithmetic intensity is 2,048 FLOP/B. If a benchmark sustains 1 PFLOP/s, the multiplication takes about 1.10 ms. Rereads reduce intensity.

**Q4.** *Why can single-sequence decode underuse the matrix engine?*

For 70B dense BF16 weights, streaming each weight once moves 140 GB for about 140 GFLOP of projections per token. At 8 TB/s the ideal weight-read time is 17.5 ms, or about 57 tokens/s before KV traffic and other operations. Batching can share those weight reads across several outputs.

**Q5.** *Can asynchronous copies help a memory-bound decode kernel?*

Compare measured bandwidth and stall cycles with and without overlap. If the original kernel already saturates HBM, hiding address calculation saves little. If it regularly waits for the next tile with the memory interface idle, a pipeline can raise achieved bandwidth.

---

## Google TPU — Ironwood and eighth-generation systems

*From [Google_TPU.md](../L3_Microarchitecture/06_Google_TPU.md)*

**Q1.** *How many 4 × 4 × 4 cubes make one full TPU7x pod?*

A cube has 64 chips. Dividing 9,216 by 64 gives 144 cubes. An 8 × 8 × 8 slice would occupy eight cubes. [Google’s TPU7x configurations](https://docs.cloud.google.com/tpu/docs/tpu7x#supported-configurations)

**Q2.** *Does each TPU7x neighbor receive 1,200 GB/s?*

Six links × 200 GB/s bidirectional gives 1,200 GB/s summed over all six links. On one symmetric link the one-way ceiling is 100 GB/s. A 1 GB transfer on that link takes at least 10 ms.

**Q3.** *Why distinguish TPU 8t and 8i?*

Compare training steps using large matrix multiplies with decode steps repeatedly reading weights and KV. First calculate work per byte and the memory capacity each shard needs. Then compare the relevant compute precision, memory bandwidth and time spent synchronizing at the intended batch size.

**Q4.** *Does doubling the resources in an 8i Max package change the roofline ridge?*

If peak compute and bandwidth both double, their ratio remains unchanged. A memory-bound kernel stays on the memory side of that model. It can still finish faster if its accesses spread evenly across the two chips.

**Q5.** *Does an 8tx system imply a new compute die?*

Google describes 8tx as reusing 8t silicon with a different host and network configuration. Keep the compute workload fixed and measure host preprocessing, device time and collective latency separately. [Google’s 8tx and 8i Max announcement](https://cloud.google.com/blog/topics/ai-infrastructure/tpu-8tx-and-tpu-8i-max)

---

## Huawei Ascend — CloudMatrix384 and Atlas SuperPoDs

*From [Huawei_Ascend.md](../L3_Microarchitecture/07_Huawei_Ascend.md) and the [CloudMatrix384 paper, §3](https://arxiv.org/html/2506.12708v1#S3).*

**Q1.** *How many compute dies and how much memory are in CloudMatrix384?*

There are 48 nodes × 8 Ascend 910C packages × 2 dies = 768 compute dies. At 64 GB per die, that gives 49.152 TB distributed across the system.

**Q2.** *What dense BF16 throughput can you infer from the paper?*

Two dies at approximately 376 TFLOP/s each give 752 TFLOP/s per package. Across 384 packages the sum is about 288.8 PFLOP/s. A throughput estimate at a different precision requires separate evidence.

**Q3.** *How does data placement affect a 1.6 GB read?*

At the local 1.6 TB/s ceiling, a die needs at least 1 ms. A 270 GB/s inter-die path requires at least 5.93 ms for the same payload. Partition the weights and computation together, then include any reduction of partial results.

**Q4.** *Why might small expert messages be sensitive to node placement?*

In Table 1 the per-die read bandwidth changes from 167 to 164 GB/s between intra-node and inter-node paths. The 512-byte read latency rises from 1.2 to 1.9 µs, an increase of about 58%. Benchmark the actual message-size distribution.

**Q5.** *How many SuperPoDs are needed for 8,192 NPUs?*

The published [Atlas 950 and 960E limits](../L3_Microarchitecture/07_Huawei_Ascend.md#6-atlas-950-and-960e) are 8,192 and 4,096 respectively. At maximum population the first needs one SuperPoD and the second needs two. Count cross-domain traffic before predicting the faster mapping.

---

## ISA and Execution Model — SIMT, VLIW, Spatial Dataflow

*From [ISA_and_Execution_Model.md](../L3_Microarchitecture/01_ISA_and_Execution_Model.md)*

**Q1.** *A CUDA kernel achieves 30% occupancy. Diagnose three possible causes.*

(a) **Register pressure**: kernel uses too many registers per thread → fewer threads fit → fewer warps → low occupancy. Check via `nvcc --ptxas-options=-v`. (b) **SMEM allocation**: per-block SMEM exceeds 1/3 of total SMEM, capping resident blocks at 3. (c) **Block size**: kernel launches with very small blocks (e.g., 32 threads), preventing the SM from filling its 64-warp slots even at full block count.

**Q2.** *Why is divergence less of a problem in AI workloads than in graphics?*

AI tensor ops (matmul, conv, attention) are **uniform across threads** — every thread does the same work on different data. The divergence cases (e.g., softmax masking, loss computation) are localized to small kernels and easy to refactor into branchless code (predicated execution, mask-based gating). Graphics has frequent per-pixel branching (different shaders, different materials), which is much harder to make uniform.

**Q3.** *A Trainium kernel needs to run with sequence length 1024 today and 2048 next week. What changes?*

The Neuron compiler must **re-compile** for the new shape because VLIW schedules every cycle. The new schedule has different unroll factors, different SRAM tile layouts, possibly different DMA patterns. There is no "dynamic shape" support without compilation. Production teams pre-compile per common shape and ship a shape catalog. CUDA, by contrast, can ingest dynamic shapes at runtime because the warp scheduler adapts.

**Q4.** *How do you write a custom kernel for a wafer-scale engine?*

The [Cerebras SDK](https://sdk.cerebras.ai/) exposes CSL and explicit processing-element layouts. For a matrix-vector multiply, place different matrix rows on each processing element, distribute the vector and compute local dot products. Measure vector distribution and result collection separately from arithmetic. A framework compiler can automate placement for supported graphs.

**Q5.** *Why is SASS undocumented while PTX is public?*

PTX is the forward-compatible interface contract — published so third-party tooling (CUDA libraries, compilers) can target NVIDIA hardware across generations. SASS is generation-specific and changes radically (e.g., Hopper added wgmma, Blackwell added new tile-loading instructions). NVIDIA reserves the right to change SASS without notice; documenting it would be a contract that constrains future hardware choices. Reverse-engineering tools (CUDA-MEMCHECK, cuobjdump) expose SASS, but only NVIDIA-internal compilers know its full semantics.

---

## Memory Hierarchy & Roofline — The Universal Performance Model

*From [Memory_Hierarchy_and_Roofline.md](../L3_Microarchitecture/03_Memory_Hierarchy_and_Roofline.md)*

**Q1.** *A kernel reports 2 TFLOPS on B200 (peak 4 500 TFLOPS FP8). Memory-bound or compute-bound? How do you tell?*

Achieved P = 2 TF; π = 4.5 PF. Way below peak ⇒ **suspected memory-bound**. To confirm, measure $Q$ (bytes moved). If $Q$ corresponds to ~0.25 TB/s of HBM (2 TF / 8 ridge ≈), and $\beta_{\text{HBM}} = 8$ TB/s, then BW utilization is only 3% → **neither bound** — kernel has issue/scheduling overhead. If $Q$ shows 7+ TB/s of HBM traffic → bw-bound, peak in this regime. Use Nsight Compute to get $Q$.

**Q2.** *Compute decode tokens/sec for a 405B FP8 model on a DGX B200 GPU with 180 GB HBM.*

The 405 GB of weights exceed 180 GB. Even with perfect sharding the capacity floor is three GPUs. With four, each rank reads about 101.25 GB per batch. At 8 TB/s per rank that takes at least 12.66 ms, giving a weight-only ceiling near 79 steps/s. Batch 64 would imply about 5,057 tokens/s **if** KV, scales and workspace fit and communication were free. Test both assumptions before quoting a serving rate.

**Q3.** *Why doesn't doubling HBM bandwidth from 8 TB/s to 16 TB/s double prefill throughput?*

Prefill is compute-bound (AI = 8 192 ≫ ridge 562). Bandwidth is not the bottleneck. $P = \pi$ regardless of $\beta$. Doubling β shifts the ridge from 562 to 281 — a kernel formerly at AI = 400 (memory-bound) becomes compute-bound, but a kernel at AI = 8 192 was already compute-bound and gets nothing. Bandwidth doubling helps decode (linear gain) and short-context attention; doesn't help prefill or large GEMM.

**Q4.** *What's the AI of FlashAttention v2 forward on Hopper for $S = 4096$, $d = 128$?*

Use 128 query rows per tile and FP16 Q/K/V/O. With 32 query tiles, charge 64 MiB for repeated K/V reads and 2 MiB for a single Q read and O write, excluding row statistics. The two dense matmuls do $4S^2d$ FLOPs. At $S=4096$ and $d=128$ this gives about 124 FLOPs/B under the no-cache assumption. L2 reuse can change the measured HBM bytes. [Tiling walkthrough](../L5_Kernels_and_Programming/05_FlashAttention_Deep_Dive.md#4-flashattention-v2--better-parallelism-and-work-division)

**Q5.** *Why can a kernel with high arithmetic intensity still underutilize a wafer?*

A peak based on aggregate local SRAM assumes work and data are spread across cores. A hot destination, an imbalanced layer or off-wafer traffic can dominate. If one stage takes twice as long as the others, doubling local arithmetic throughput on the other stages leaves the pipeline bottleneck untouched.

---

## Specialty Accelerators — Cerebras, Groq, Tenstorrent

*From [Specialty Accelerators](../L3_Microarchitecture/09_Specialty_Accelerators.md)*

**Q1.** *How do you compare on-chip and off-chip bandwidth?*

Count the traffic at each boundary separately. A remote 1 MB activation still has to cross a fabric even if both endpoints have enough SRAM. Divide that payload by the measured one-way link rate, then add any exposed synchronization.

**Q2.** *Can a CS-4 rack keep all 140 GB of a dense model’s weights resident?*

[Three WSE-3T wafers](../L3_Microarchitecture/09_Specialty_Accelerators.md#14-what-changed-with-cs-4) offer `3 × 44 = 132 GB`. The weights alone exceed the total by 8 GB. Even if quantization reduces the footprint, check layer placement and per-wafer KV before admitting requests.

**Q3.** *When can a Groq 3 LPX split reduce decode latency?*

Keep attention and KV on the GPU and place eligible feed-forward work on LPUs. If a layer saves 25 µs of GPU compute but exposes 12 µs each way and 4 µs of synchronization, it loses 3 µs. [Trace a split step](../L3_Microarchitecture/09_Specialty_Accelerators.md#23-follow-a-split-decode-step).

**Q4.** *What does the mesh tell you about a Tenstorrent Blackhole p150’s capacity?*

The mesh describes communication. The [p150 specifications](https://docs.tenstorrent.com/aibs/blackhole/) list 32 GB of GDDR6 and 180 MB of SRAM across 120 Tensix cores. Evenly divided, that gives 1.5 MB of local SRAM per core. Decide what stays local between tiles.

**Q5.** *How would you select specialty silicon for a production workload?*

Hold quality, prompt distribution, output lengths and latency targets fixed. Count successful requests per second, power, memory headroom and unsupported operators. Compare cost per request meeting the targets, including idle replicas and fallback work.
