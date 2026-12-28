# Accelerator Landscape 2026 — Comparative Survey

> **Layer:** L3 (closing summary).
> **Prerequisites:** every other L3 page (this is the synthesis).
> **Hands off to:** L4 (networking), L8 (inference engines), L7 (training), and the production-architecture decisions throughout.

---

## 0. The map of the territory

This survey compares accelerators by workload, memory, scale-up topology and software support. The December 27, 2026 review revisits the Vera Rubin NVL72 system specification, [Trainium3SR phase placement](08_Cloud_ASICs.md#11-generation-map) and [Atlas SuperPoD sizes](07_Huawei_Ascend.md#6-atlas-950-and-960e).

---

## 1. Accelerator families and announced systems

| Vendor | Part | Microarch | Process | HBM (GB) | Mem BW (TB/s) | FP8 peak (PFLOPS) | FP4 peak (PFLOPS) | Scale-up domain | Software | TDP (W) |
|---|---|---|---|---|---|---|---|---|---|---|
| NVIDIA | H100 | Hopper | TSMC 4N | 80 | 3.35 | 1.98 | – | NVLink-4 (8) | CUDA | 700 |
| NVIDIA | H200 | Hopper | TSMC 4N | 141 | 4.8 | 1.98 | – | NVLink-4 (8) | CUDA | 700 |
| NVIDIA | B200 (HGX/DGX) | Blackwell | TSMC 4NP dual-die | 180 | 8.0 | 4.5 | 9.0 | HGX/DGX (8) | CUDA + TE2 | 1 000 |
| NVIDIA | B300 | Blackwell Ultra | TSMC 4NP dual-die | 288 | 8.0 | 5.4 | 10.8 | NVL72 (72) | CUDA + TE2 | 1 200 |
| NVIDIA | Rubin GPU | Vera Rubin | dual-die | 288 (HBM4) | 19.2 | see §11 | 50 sparse NVFP4 inference | NVL72 (72), NVLink 6 | CUDA + TE3 | — |
| AMD | MI300X | CDNA 3 | N5 + N6 | 192 | 5.3 | 2.6 | – | xGMI (8) | ROCm 6 | 750 |
| AMD | [MI355X](05_AMD_Instinct.md#32-mfma-throughput) | CDNA 4 | N3 + N6 | 288 | 8.0 | 5 dense | 10.1 MXFP4 | xGMI (8) | ROCm | 1,400 TBP |
| AMD | MI450X | CDNA 5 | chiplets | 288 (HBM4) | 23.3 | 20.1 MXFP8 | 40.3 MXFP4 | Helios (72), UALoE | ROCm | — |
| AMD | MI430X | CDNA 5, HPC | chiplets | 432 (HBM4) | 23.3 | — | — | platform dependent | ROCm | — |
| AMD | MI455X | CDNA 5 | chiplets | 432 (HBM4) | 23.3 | 20.1 MXFP8 | 40.3 MXFP4 | Helios (72), UALoE | ROCm | — |
| Google | TPU v5p | TPU v5p | – | 95 | 2.7 | – (BF16: 0.46) | – | ICI (8 960) + OCS | XLA / JAX | ~600 |
| Google | TPU v6e | Trillium | – | 32 | 1.6 | ~1.8 INT8 | – | ICI (256) | XLA / JAX | ~400 |
| Google | TPU v7 | Ironwood | – | 192 | 7.37 | 4.6 | – | ICI (9 216) + OCS | XLA / JAX / Pallas | ~900 |
| Google | TPU 8t | v8 training (Broadcom) | – | 216 (HBM3e) | 6.53 | – | 12.6 | ICI superpod (9 600, 2 PB HBM) | XLA / JAX / Pallas | TBD |
| Google | TPU 8i | v8 inference (MediaTek) | – | 288 (HBM3e) + 384 MB SRAM | 8.6 | – | 10.1 | Boardfly + CAE (→1M cluster) | XLA / JAX / Pallas | TBD |
| AWS | Trainium 2 | NeuronCore-v3 | TSMC 5nm | 96 GiB | 2.9 | 1.3 | – | 16 per instance, 64 per UltraServer | Neuron + NKI | ~700 |
| AWS | Trainium 3 | NeuronCore-v4 | TSMC 3nm | 144 GiB | 4.9 | 2.52 | (MXFP4) | Trn3 UltraServer (64 or 144) | Neuron + NKI | ~900 |
| Meta | MTIA v2 | Artemis mesh | TSMC 5nm | 128 LPDDR5 | 0.2 | inference-tier | – | PCIe / Meta-internal | Triton-MTIA | 90 |
| Meta | MTIA 300 | ranking and recommendation training | chiplets | 216 (HBM3E) | — | — | — | integrated Ethernet NICs | PyTorch / HCCL | — |
| Cerebras | [WSE-3T](09_Specialty_Accelerators.md#14-what-changed-with-cs-4) | wafer mesh | — | 44 (SRAM) | 43,200 (SRAM) | — | — | three wafers per CS-4 | Cerebras SDK | — |
| NVIDIA | [Groq 3 LPX](09_Specialty_Accelerators.md#22-count-the-resources-in-a-groq-3-lpx-rack) | 256 LPUs | — | 128 (rack SRAM) | 40,000 (rack SRAM) | — | — | LPX rack | compiler scheduling | — |
| Tenstorrent | Blackhole P150 card | Tensix tiles + NoC | — | 32 (GDDR6) | — | — | — | Ethernet | TT software stack | board dependent |
| Huawei | Ascend 910C | Cube and Vector cores | dual-die | 128 | 3.2 | BF16 0.752 | – | UnifiedBus / CM384 (384) | CANN + MindIE | – |

These are peak rates. Precision, sparsity and vendor-specific inference modes change the operation count. Use a workload benchmark at matched quality and latency to estimate sustained performance.

---

## 2. Roofline for a decode projection

For matrix multiplication $Y=XW$, let $X$ have shape $M\times K$ and $W$ have shape $K\times N$. Count one multiply-add as two FLOPs. If each BF16 weight crosses the HBM interface once per batch, work is $2MKN$ FLOPs and weight traffic is $2KN$ bytes. Arithmetic intensity at HBM is at most $M$ FLOP/byte in this cold-weight model. Inputs, outputs and spills lower it. Weight reuse across batches in a closer memory tier changes the byte count. [Roofline derivation](03_Memory_Hierarchy_and_Roofline.md)

For a MI455X, the published dense BF16 peak of 5 PFLOP/s divided by 23.3 TB/s local HBM bandwidth places the ideal ridge at about **215 FLOP/byte**. For $M=32$ and $K=N=8192$, weights occupy 134.2 MB. Reading them takes at least 5.76 µs at peak HBM bandwidth. The 4.29 GFLOPs take at least 0.86 µs at peak compute. The larger bound explains why a faster matrix engine alone buys little in this example. At $M=256$, a compute limit becomes possible. Confirm it by measuring achieved FLOPs, HBM bytes and kernel time over the same launch range. For a wafer with on-chip SRAM, calculate a separate bound at the interface that actually supplies the weights. [AMD MI455X specifications](https://www.amd.com/en/products/accelerators/instinct/mi400/mi455x.html)

---

## 3. Scale-up fabric comparison

| Vendor | Fabric | Per-chip BW | Scale-up group | Topology | Switch tech |
|---|---|---|---|---|---|
| NVIDIA | NVLink 5 | 1.8 TB/s bidirectional | NVL72 (72) | switched all-to-all | electrical NVSwitch |
| NVIDIA | NVLink 6 | 3 TB/s bidirectional | Vera Rubin NVL72 (72) | switched all-to-all | electrical NVLink switches |
| AMD | xGMI | 0.45 TB/s (MI300X) | 8 | Direct mesh | none (direct) |
| AMD | UALoE (Helios) | 3.6 TB/s bidirectional | 72 | switched all-to-all | Ethernet scale-up |
| Google | ICI | 1,200 GB/s bidirectional | 9,216 (Ironwood pod) | 3D torus | six nearest-neighbor links |
| AWS | NeuronLink v4 (Trn3) | path dependent | 64 or 144 chips | tiered PCIe Gen6 connectivity | switches and direct links |
| Cerebras | SwarmX | 1.2 TB/s aggregate | 192 wafers | Broadcast tree | Optical switches |
| Huawei | UnifiedBus | 392 GB/s one way | 384 (CM384) | switched | UB switches |
| Tenstorrent | Ethernet NoC | depends | Ethernet-scale | Standard Ethernet | Ethernet switches |

A scale-up group specifies which devices can communicate over a fabric. Coherence additionally specifies which writes agents may observe and what synchronization establishes visibility. For tensor-parallel inference, count the collectives on the token's critical path and measure their latency at the actual shard size. For expert parallelism, trace bytes per source–destination pair and time the slowest rank. A fabric with ample aggregate bandwidth can still leave one heavily selected expert queuing.

---

## 4. Software ecosystem comparison

| Stack | First-class user code | Compiler | Distributed | Inference engine | Custom kernel DSL |
|---|---|---|---|---|---|
| CUDA / NVIDIA | C++, Python | nvcc | NCCL | TensorRT-LLM, vLLM, SGLang | CUDA C, Triton |
| ROCm / AMD | HIP, Python | clang/LLVM | RCCL | vLLM-AMD, SGLang-AMD | HIP, Triton-AMD |
| Neuron / AWS | PyTorch (via plugin) | Neuron Compiler | NeuronLink CCL | Neuron Inference | NKI |
| XLA / Google | JAX, TF, PyTorch-XLA | XLA | JAX pjit | Vertex AI inference | Pallas |
| CANN / Huawei | MindSpore, PyTorch (via torch_npu) | CCE | HCCL | MindIE | AscendC |
| Cerebras | PyTorch / TF (graph-only) | Cerebras compiler | builtin | builtin | none |
| Groq | proprietary | Groq compiler | builtin | builtin | vendor compiler |
| Tenstorrent | Python | TT compiler | TT-NN | TT-NN | TT-NN, Triton (forked) |

To evaluate a software stack, compile the same checkpoint and export the operator placement report for prefill and decode separately. A single host fallback inside a token loop adds a transfer and synchronization per token. Record fallback count, bytes moved, numerical agreement, warm-up cost and steady-state latency. Repeat on both short and long prompts. A successful compile is only the first observation in this comparison.

---

## 5. Workload → chip decision tree

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TD
    START[Workload] --> Q1{Type?}

    Q1 -->|Frontier dense pretraining ≥100B| TRAIN
    TRAIN --> T1[Compute-bound on dense GEMM]
    T1 --> T2[Measure tensor-parallel collectives<br/>and scale-out gradients]
    T2 --> T3["NVL72 GB200/GB300 OR<br/>TPU v7 Ironwood pod OR<br/>Helios UALoE"]

    Q1 -->|MoE training| MOE
    MOE --> M1[All-to-all needs huge bisection]
    M1 --> M2[Map hot expert pairs locally<br/>Measure per-rank exchange tails]

    Q1 -->|Long-context inference >1M| LC
    LC --> L1[KV cache size dominates]
    L1 --> L2["Size local HBM per model shard<br/>Measure the host-memory link<br/>Budget remote KV transfers"]
    L1 --> L3[Wafer SRAM holds a working set<br/>Check capacity and off-chip traffic]

    Q1 -->|Mainstream LLM inference| LLM
    LLM --> I1[Memory-bound decode]
    I1 --> I2["B200/MI355X for general workloads<br/>Trainium 3 / TPU v7 for fixed-shape steady-state"]

    Q1 -->|Latency-critical chat <1ms TTFT| LAT
    LAT --> LA1[Budget queue, prefill and first decode]
    LA1 --> LA2["Measure user-visible TTFT at target load"]

    Q1 -->|DLRM / recommendation| DLRM
    DLRM --> D1[Low arithmetic intensity,<br/>embedding-heavy]
    D1 --> D2[MTIA / TPU v5p with SparseCore]

    Q1 -->|Cost-sensitive batch inference| BATCH
    BATCH --> B1[High continuous batching<br/>utilization]
    B1 --> B2["Trainium 3 / TPU v7 / MI355X<br/>(when ROCm/Neuron/XLA stack supports<br/>the model)"]
```

---

## 6. Cost per million output tokens at a latency target

Fix the checkpoint, accepted output quality, input/output length distribution and arrival trace. Define *qualified output tokens* here as tokens from completed requests that meet both the time-to-first-token and inter-token latency targets. Charge the whole provisioned deployment over the observation window, including idle time, failed attempts and any extra hosts. For a full-window rate $G$ in qualified output tokens/s and deployment cost $C$ in dollars/hour, the cost per million qualified tokens is $10^6 C/(3600G)$.

| Illustrative configuration at the same offered load | Deployment cost/hour | Qualified output tokens/s | Cost per million qualified tokens |
|---|---:|---:|---:|
| A | $4 | 1,800 | $0.617 |
| B | $6 | 3,000 | $0.556 |

B pays for its higher hourly cost when its qualified throughput exceeds $1{,}800\times6/4=2{,}700$ tokens/s. If B delivers only 2,100 qualified tokens/s on a burstier replay while A still delivers 1,800, B costs $0.794 per million and A wins. These are assumed inputs for a sizing exercise. Report completion rate and p99 latency alongside cost so that dropping hard requests is visible. The [agentic endpoint chapter](../L8_Inference_and_Serving/11_Agentic_Inference.md#61-measuring-an-agentic-endpoint-mlperf-endpoints-v10) explains how to compare systems at matched interactivity.

---

## 7. The 2026 bottlenecks

What's gating each platform's growth:

| Platform | Bottleneck |
|---|---|
| NVIDIA | TSMC CoWoS-L capacity, HBM3e supply, EUV scanner allocation |
| AMD | Helios deployments require ROCm operator coverage and workload validation at rack scale. See §12. |
| Google | TPU manufacturing capacity (TSMC + Broadcom), pod construction time |
| AWS | Trainium 3 fab ramp, Neuron Compiler maturity for non-mainstream models |
| Meta | Mapping embedding lookup and collective traffic onto the MTIA 300 compute grid and message engines. |
| Cerebras | Wafer yield (44 GB SRAM yield + cost), SwarmX scale-out; IPO completed May 15, 2026 — improved visibility for WSE-3/WSE-4 roadmap |
| Groq | On-chip SRAM capacity limits weights per chip. More partitions increase activation traffic. |
| Huawei | [CloudMatrix placement](07_Huawei_Ascend.md) and transfers between scale-up domains |
| Tenstorrent | Ecosystem; per-chip throughput vs GPUs |

---

## 8. Intel Gaudi / Ponte Vecchio

Intel's Gaudi 3 combines matrix multiplication engines, programmable tensor cores and integrated Ethernet. Its 5 nm accelerator has 128 GB of HBM2e, 3.7 TB/s peak HBM bandwidth and about 1.8 PFLOPS peak matrix throughput at BF16 or FP8. At these published peaks the HBM ridge for either format is about 490 FLOP/byte. Converting a workload to FP8 can still cut weight traffic even when the advertised matrix rate is similar. Measure the resulting bytes, conversion overhead and output quality at the same batch size. [Intel Gaudi 3 architecture white paper](https://cdrdv2-public.intel.com/817486/gaudi-3-ai-accelerator-white-paper.pdf)

---

## 9. Edge AI Accelerators

On-device inference accelerators complement datacenter GPUs by reducing latency and cost for small models and enabling privacy-sensitive use cases.

| Accelerator | Vendor | Peak Throughput | Key Feature |
|---|---|---|---|
| Apple Neural Engine (ANE) | Apple | ~15.8 TOPS (A17 Pro) | 16-core design in A-series/M-series SoCs, optimized for transformer inference on-device |
| Qualcomm Hexagon NPU | Qualcomm | 45 TOPS (Snapdragon 8 Gen 3) | INT8/INT4 quantized inference, integrated into Snapdragon mobile SoCs |
| Google Edge TPU | Google | 4 TOPS INT8 | Used in Coral devices for embedded ML, TensorFlow Lite integration |

**Relevance to datacenter AI engineers**: on-device inference reduces latency and cost for small models and complements cloud inference for privacy-sensitive use cases. The trend toward on-device LLM inference (e.g., Apple Intelligence, Gemini Nano) means that some fraction of inference demand is shifting from datacenter GPUs to edge accelerators.

**Key constraint — memory bandwidth**: LPDDR5 on mobile provides ~60 GB/s vs HBM at ~3.3 TB/s on datacenter accelerators — a ~55x gap. This constrains on-device model size (typically <10B parameters with aggressive quantization) and makes memory-bound decode proportionally more expensive per token than on a B200/MI355X. The bandwidth gap is the fundamental reason edge inference is limited to small, heavily quantized models.

---

## 10. NVIDIA Groq 3 LPX and split decode

Groq announced a non-exclusive inference technology license with NVIDIA in December 2025. NVIDIA's subsequent Groq 3 LPX design partitions a decode step by operator. A Rubin GPU can keep the KV cache local for attention, while LPUs execute feed-forward experts using on-chip SRAM. Activations cross the boundary each layer. The engineering test is whether compute time saved exceeds transfer and synchronization time at the target batch size. NVIDIA quotes 40 PB/s of aggregate on-chip SRAM bandwidth and 640 TB/s of scale-up bandwidth for LPX. These measure different paths. [Groq's agreement](https://groq.com/newsroom/groq-and-nvidia-enter-non-exclusive-inference-technology-licensing-agreement-to-accelerate-ai-inference-at-global-scale) · [NVIDIA LPX architecture](https://developer.nvidia.com/blog/inside-nvidia-groq-3-lpx-the-low-latency-inference-accelerator-for-the-nvidia-vera-rubin-platform/)

## 11. Vera Rubin NVL72 and measured training time

The Vera Rubin NVL72 product table lists 288 GB HBM4, 19.2 TB/s local memory bandwidth, 3 TB/s bidirectional NVLink 6 and up to 50 PFLOP/s sparse NVFP4 inference per GPU. The 72 GPUs together expose 20.736 TB of distributed HBM. NVIDIA’s earlier technology overview listed a 3.6 TB/s NVLink figure. For this system, the product table and rack reference architecture agree on 72 × 3 = 216 TB/s aggregate. [Product table](https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/) · [Reference architecture](https://docs.nvidia.com/reference-architectures/vera-rubin-nvl72-ai-factory/system-hardware) · [Earlier NVLink overview](https://developer.nvidia.com/blog/nvidia-nvlink-the-scale-up-network-for-ai-factories/)

**Worked locality check.** A hypothetical 1.92 GB shard takes at least 0.10 ms to read at 19.2 TB/s from local memory. If the entire shard must arrive from a peer over a symmetric 3 TB/s bidirectional link budget, the receiving direction provides at most 1.5 TB/s. The transfer lower bound becomes 1.28 ms. Scheduling the computation where the shard already lives can help when its output is smaller than the shard.

MLPerf Inference v6.1 listed Rubin in Preview in September. In November's Training v6.1, NVIDIA reported 4.14 minutes on 1,024 Rubin GPUs versus 8.03 minutes on 1,024 GB300 GPUs for the DeepSeek-V3 benchmark. That is 1.94× on the prescribed training task and quality target. It measures the configured cluster, including its software and network. Pretraining V3 from scratch and serving individual tokens are different workloads. [MLCommons September release](https://mlcommons.org/2026/09/mlperf-inference-v6-1-results/) · [MLCommons training analysis](https://mlcommons.org/2026/11/mlperf-training-v6-1-insights/) · [November results and configurations](https://developer.nvidia.com/blog/nvidia-vera-rubin-nvl72-achieves-up-to-2x-blackwell-ultra-performance-in-mlperf-training-v6-1/)

## 12. Helios capacity and bandwidth

AMD lists **432 GB HBM4 for MI455X** and **288 GB for MI450X**, both at **23.3 TB/s** peak. Both use the 72-GPU Helios design. With 200 GB per GPU reserved for weights and runtime, the gross space left for KV and temporary storage is 232 GB versus 88 GB. A workload that fits within 88 GB has the same advertised bandwidth on either SKU. Crossing that limit can require additional sharding or offload. Measure local HBM traffic and inter-GPU transfers separately. On November 23 AMD reported Microsoft was validating workloads on Helios. [MI455X specifications](https://www.amd.com/en/products/accelerators/instinct/mi400/mi455x.html) · [MI450X announcement](https://newsroom.amd.com/news/amd-advances-instinct-mi400-series-ai-scientific-computing/) · [Azure workload validation](https://newsroom.amd.com/news/microsoft-running-workload-validation-amd-helios-rackscale-solution/)

## 13. Google's eighth-generation TPU systems

Google's April 8t and 8i designs target training and inference respectively. On November 9 Google announced **8tx**, which combines 8t silicon, Boardfly networking and confidential computing, and **8i Max**, which packages two 8i chips together. Count chips per package when comparing compute or HBM bandwidth. See [Google TPU](06_Google_TPU.md) for the implications for sharding and KV placement. [Google system announcement](https://cloud.google.com/blog/topics/ai-infrastructure/tpu-8tx-and-tpu-8i-max)

---

## 14. Cerebras IPO (May 15, 2026)

Cerebras completed its IPO on May 15, 2026:

- **Implications for WSE-3/WSE-4 roadmap**: public-company status provides financial transparency and investor pressure that will likely accelerate WSE-4 announcements and customer commitments. The wafer-scale thesis is now publicly testable against quarterly financials.
- **Strategic read**: Cerebras needed public capital to fund WSE-4 development on a leading-edge node. The IPO validates wafer-scale computing as a viable business, even if the addressable market remains smaller than GPU-based inference.

---

## 15. NVIDIA–Marvell NVLink Fusion ($2B partnership, March 31, 2026)

NVIDIA and Marvell announced a $2 billion partnership on March 31, 2026, centered on **NVLink Fusion** — extending NVLink fabric technology beyond NVIDIA's own silicon to support custom accelerators from other vendors. This allows third-party chips to participate in NVLink coherent domains, potentially expanding the NVLink ecosystem beyond NVIDIA GPUs.

---

## 16. NVIDIA Spectrum-X MRC (May 6, 2026)

MRC stands for **Multipath Reliable Connection**. The transport can distribute traffic across available paths and maintain reliable delivery when congestion or a link failure changes path availability. Correlate tail collective latency with per-path load and recovery events. [NVIDIA protocol announcement](https://blogs.nvidia.com/blog/spectrum-x-ethernet-mrc/)

---

## 17. End-to-end cause / effect

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TD
    A[Process node + EUV access] --> B[Per-chip throughput ceiling]
    C[HBM gen + capacity] --> D[Per-chip BW + memory ceiling]
    E[Packaging tech] --> F[Multi-die scale, NV-HBI / SoIC]
    G[Scale-up fabric tech] --> H[Coherent-domain size]
    I[Software stack maturity] --> J[Time-to-deploy + workload reach]

    B --> K[Roofline ridge point]
    D --> K
    K --> L[Workload-vs-ridge → utilization]

    F --> M[Per-package density]
    H --> N[MoE / TP scale]
    J --> O[Production deployment friction]

    L & M & N & O --> P[Vendor competitiveness for given<br/>workload]
```

---

## 18. Numbers to memorize

| Quantity | Value | Why |
|---|---|---|
| MI455X matrix BF16 | 5 PFLOPS dense, 10.1 PFLOPS with structured sparsity | specify the operation count |
| Product HBM capacity per GPU | 180 GB (DGX B200) → 432 GB (MI455X) | [DGX B200 system specification](https://docs.nvidia.com/dgx/dgxb200-user-guide/introduction-to-dgxb200.html) |
| Vera Rubin NVL72 | 72 GPUs in one NVLink domain | map tensor-parallel groups to physical topology |
| LPX memory hierarchy | 128 GB SRAM per 256-LPU rack | budget resident weights and activation transfers |
| MI455X dense BF16 HBM ridge | about 215 FLOP/byte | §2 derives when larger batches can change the bottleneck |
| Throughput needed to break even | scales with deployment cost at fixed quality and latency | §6 gives a worked example |

---

## 19. Worked decision problems

**Q1.** *You're building a startup serving Llama-4 inference at 100K req/day, latency target 200 ms TTFT. Which chip family?*

100,000 requests/day averages 1.16 requests/s. Suppose p95 prefill takes 120 ms and the first decode and transport together take 30 ms for a particular request. Its queue budget is just 50 ms. A 60 ms batching delay already breaks the 200 ms target for that request. Replay the busiest arrival window with real prompt lengths, collect per-request timestamps and sweep the maximum batching delay. Select a replica count and device using the measured latency distribution and the qualified cost in §6. Percentiles of separate stages cannot simply be added to obtain end-to-end p95.

**Q2.** *Frontier lab pretraining 1T-parameter dense model. Chip family?*

A trillion parameters at two bytes per weight need 2 TB for weights alone. Size the shard group for gradients, optimizer state and activations too. Place frequent tensor-parallel collectives within an NVL72 or Helios rack and measure exposed cross-rack traffic as data or expert parallelism grows. Compare time to the same quality target.

**Q3.** *Long-context (4M tokens) inference for legal research. Chip?*

For a hypothetical model validated at 4 million tokens with 80 layers, eight grouped-query KV heads, head dimension 128 and two-byte KV elements, each cached token uses $2\times80\times8\times128\times2=327{,}680$ bytes. One unshared sequence needs 1.311 TB of raw KV. Perfect eight-way head sharding gives 163.84 GB per GPU before weights, workspace or allocator slack. Replicating KV heads, sharing prefixes, or using sliding-window attention changes the result. Trace per-rank allocation at peak live context and measure per-token read traffic. Capacity establishes whether the request can be admitted. Effective bandwidth and exposed collectives determine whether it can be served interactively.

**Q4.** *How much of a 70B model fits on one Groq 3 LPX rack?*

A 70B model at two bytes per weight needs 140 GB before workspace. One LPX rack has 128 GB of SRAM. Lower precision, distributing weights, or placing only feed-forward weights on the LPUs changes the rack count. Compare amortized system cost per completed request at the required inter-token latency.

**Q5.** *Does a 44 GB wafer SRAM make every layer a local-memory workload?*

At one byte per weight, 70B weights occupy 70 GB. Even filling every byte of one original WSE-3 with weights leaves 26 GB elsewhere. For a chosen design, identify which layers reside on which wafer, what streams externally, and which activations cross wafer boundaries per token. Reuse across a batch can amortize a transfer, while a tight single-user latency target limits batch formation. Compare delivered tokens/s at that target and measure off-wafer bytes. Cerebras documents 44 GB SRAM and 21 PB/s of on-chip bandwidth for this generation. [Cerebras system description](https://www.sec.gov/Archives/edgar/data/2021728/000162828024041596/cerebras-sx1.htm)

---

## 20. References

- All other L3 pages in this notebook.
- *Hot Chips 2024 / 2025* proceedings.
- *MLPerf Training v4 / v5 / Inference v4 / v5* benchmark results.
- Vendor architecture white papers (NVIDIA Blackwell, AMD CDNA-4, Google TPU v7, etc.).
- Sasha Levin's *AI Hardware in 2025* survey blog (good cross-vendor synthesis).
- [NVIDIA Rubin GPU technical disclosure](https://developer.nvidia.com/blog/inside-nvidia-rubin-gpu-architecture-powering-the-era-of-agentic-ai/) and [LPX operator mapping](https://developer.nvidia.com/blog/inside-nvidia-groq-3-lpx-the-low-latency-inference-accelerator-for-the-nvidia-vera-rubin-platform/).
- [AMD MI430X specifications](https://www.amd.com/en/products/accelerators/instinct/mi400/mi430x.html) and [Helios scale-up fabric](https://www.amd.com/en/technologies/cdna.html).
- [Google eighth-generation TPU systems](https://cloud.google.com/blog/topics/ai-infrastructure/tpu-8tx-and-tpu-8i-max).
- Cerebras IPO filing and S-1 (May 2026).
- [Tenstorrent Blackhole board specifications](https://docs.tenstorrent.com/tt-system-firmware/boards/tenstorrent/tt_blackhole/doc/index.html).

- NVIDIA–Marvell NVLink Fusion partnership announcement (March 31, 2026).
- NVIDIA Spectrum-X MRC announcement (May 6, 2026).

---

**Up the stack:** [L4 Networking & Interconnects](../L4_Systems_and_Interconnects/00_Index.md), [L7 Distributed Training](../L7_Training_Stack/00_Index.md), [L8 Inference & Serving](../L8_Inference_and_Serving/00_Index.md).
**Down the stack:** every other page in L3 — this is the synthesis.
