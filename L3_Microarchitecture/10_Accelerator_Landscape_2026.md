# Accelerator Landscape 2026 — Comparative Survey

> **Layer:** L3 (closing summary).
> **Prerequisites:** every other L3 page (this is the synthesis).
> **Hands off to:** L4 (networking), L8 (inference engines), L7 (training), and the production-architecture decisions throughout.

---

## 0. The map of the territory

This survey compares accelerator families by workload, memory, scale-up topology and software support. Sections 10–13 give the November 2026 evidence for Rubin, Helios and Google TPU systems.

---

## 1. Accelerator families and announced systems

| Vendor | Part | Microarch | Process | HBM (GB) | Mem BW (TB/s) | FP8 peak (PFLOPS) | FP4 peak (PFLOPS) | Scale-up domain | Software | TDP (W) |
|---|---|---|---|---|---|---|---|---|---|---|
| NVIDIA | H100 | Hopper | TSMC 4N | 80 | 3.35 | 1.98 | – | NVLink-4 (8) | CUDA | 700 |
| NVIDIA | H200 | Hopper | TSMC 4N | 141 | 4.8 | 1.98 | – | NVLink-4 (8) | CUDA | 700 |
| NVIDIA | B200 | Blackwell | TSMC 4NP dual-die | 192 | 8.0 | 4.5 | 9.0 | NVL72 (72) | CUDA + TE2 | 1 000 |
| NVIDIA | B300 | Blackwell Ultra | TSMC 4NP dual-die | 288 | 8.0 | 5.4 | 10.8 | NVL72 (72) | CUDA + TE2 | 1 200 |
| NVIDIA | Rubin GPU | Vera Rubin | dual-die | 288 (HBM4) | up to 22 | see §11 | 50 NVFP4 inference | NVL72 (72), NVLink 6 | CUDA + TE3 | — |
| AMD | MI300X | CDNA 3 | N5 + N6 | 192 | 5.3 | 2.6 | – | xGMI (8) | ROCm 6 | 750 |
| AMD | MI355X | CDNA 4 | N3 + N6 | 288 | 8.0 | 10.1 | 20.1 | xGMI (8) | ROCm 7 | 1 000 |
| AMD | MI450X | CDNA 5 | chiplets | 288 (HBM4) | 23.3 | 20.1 MXFP8 | 40.3 MXFP4 | Helios (72), UALoE | ROCm | — |
| AMD | MI430X | CDNA 5, HPC | chiplets | 432 (HBM4) | 23.3 | — | — | platform dependent | ROCm | — |
| AMD | MI455X | CDNA 5 | chiplets | 432 (HBM4) | 23.3 | 20.1 MXFP8 | 40.3 MXFP4 | Helios (72), UALoE | ROCm | — |
| Google | TPU v5p | TPU v5p | – | 95 | 2.7 | – (BF16: 0.46) | – | ICI (8 960) + OCS | XLA / JAX | ~600 |
| Google | TPU v6e | Trillium | – | 32 | 1.6 | ~1.8 INT8 | – | ICI (256) | XLA / JAX | ~400 |
| Google | TPU v7 | Ironwood | – | 192 | 7.37 | 4.6 | – | ICI (9 216) + OCS | XLA / JAX / Pallas | ~900 |
| Google | TPU 8t | v8 training (Broadcom) | – | 216 (HBM3e) | 6.53 | – | 12.6 | ICI superpod (9 600, 2 PB HBM) | XLA / JAX / Pallas | TBD |
| Google | TPU 8i | v8 inference (MediaTek) | – | 288 (HBM3e) + 384 MB SRAM | 8.6 | – | 10.1 | Boardfly + CAE (→1M cluster) | XLA / JAX / Pallas | TBD |
| AWS | Trainium 2 | NeuronCore-v3 | TSMC 5nm | 96 | 2.9 | 1.3 | – | NeuronLink (16) | Neuron + NKI | ~700 |
| AWS | Trainium 3 | NeuronCore-v4 | TSMC 3nm | 144 | 4.9 | 2.52 | (MXFP4) | NeuronLink (16) | Neuron + NKI | ~900 |
| Meta | MTIA v2 | Artemis mesh | TSMC 5nm | 128 LPDDR5 | 0.2 | inference-tier | – | PCIe / Meta-internal | Triton-MTIA | 90 |
| Meta | MTIA 300 | ranking and recommendation training | chiplets | 216 (HBM3E) | — | — | — | integrated Ethernet NICs | PyTorch / HCCL | — |
| Cerebras | WSE-3 (IPO May 15, 2026) | wafer mesh | TSMC 5nm wafer | 44 (SRAM) | 21 000 (SRAM) | – (FP16: 125) | – | SwarmX (192 nodes) | Cerebras SDK | 23 000 (system) |
| Groq | LPU | TSP | TSMC 14nm | 0.23 (SRAM) | (huge SRAM BW) | (~0.75 INT8) | – | GroqLink (600+) | Groq compiler | ~300 |
| Tenstorrent | Blackhole | NoC mesh + RISC-V | TSMC 5nm | ~30 GB HBM3 | ~1.6 | ~1.0 | – | Ethernet NoC | TT-NN + Triton | ~300 |
| Huawei | Ascend 910C | DaVinci 3.0 | SMIC 7nm dual-die | 128 HBM3 | 3.2 | (INT8 emul.) | – | HCCS / CM-384 (384) | CANN + MindIE | ~600 |

These are peak rates. Precision, sparsity and vendor-specific inference modes change the operation count. Use a workload benchmark at matched quality and latency to estimate sustained performance.

---

## 2. Roofline ridge points (the universal scoring metric)

Recall (from [Memory_Hierarchy_and_Roofline](03_Memory_Hierarchy_and_Roofline.md)): **ridge point = π/β**. Below ridge → memory-bound, above → compute-bound.

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
xychart-beta
    title "Ridge points (FP8 / FP4 / BF16) — log-conceptual"
    x-axis "Chip" ["WSE-3", "TPU v7", "H100 (FP8)", "B200 (FP8)", "B300 (FP8)", "B200 (FP4)", "MI355X (FP4)", "Rubin (FP4)"]
    y-axis "Ridge (FLOP/B)" 0 --> 3000
    bar [6, 626, 591, 562, 675, 1125, 2513, 2273]
```

The lower the bar, the more workloads are compute-bound on that chip. Cerebras inverts the regime entirely; FP4 generations push the ridge so high that essentially everything becomes memory-bound.

---

## 3. Scale-up fabric comparison

| Vendor | Fabric | Per-chip BW | Coherent domain | Topology | Switch tech |
|---|---|---|---|---|---|
| NVIDIA | NVLink 5 | 1.8 TB/s bidirectional | NVL72 (72) | switched all-to-all | electrical NVSwitch |
| NVIDIA | NVLink 6 | 3.6 TB/s bidirectional | Vera Rubin NVL72 (72) | switched all-to-all | electrical NVLink switches |
| AMD | xGMI | 0.45 TB/s (MI300X) | 8 | Direct mesh | none (direct) |
| AMD | UALoE (Helios) | 3.6 TB/s bidirectional | 72 | switched all-to-all | Ethernet scale-up |
| Google | ICI | ~50–100 GB/s/link | 9 216 (Ironwood pod) | 3D torus + OCS | Electrical (intra-rack) + MEMS optical (inter-rack) |
| AWS | NeuronLink | ~200 GB/s/pair | 16 | Direct mesh | none |
| Cerebras | SwarmX | 1.2 TB/s aggregate | 192 wafers | Broadcast tree | Optical switches |
| Huawei | HCCS / CM-384 | ~0.4 TB/s | 384 (CM-384) | Mesh + optical | Custom |
| Tenstorrent | Ethernet NoC | depends | Ethernet-scale | Standard Ethernet | Ethernet switches |

Two design philosophies:

- **Coherent domain wins** (NVIDIA, AMD, Google, AWS) — make every accelerator addressable as a single logical machine via cache-coherent interconnect.
- **Scale-out everywhere** (Cerebras, Tenstorrent, sometimes AMD) — accept non-coherent inter-chip traffic, optimize the message-passing layer.

For MoE training and large-TP workloads, coherent domain wins. For weight-streaming inference and dataflow architectures, scale-out is fine.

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

Maturity ranking (approximate, 2026):

1. CUDA — gold standard.
2. XLA / JAX — strong in JAX users; weaker for PyTorch.
3. ROCm 7 — caught up dramatically; ~85–95% perf parity for major frameworks.
4. CANN — strong in China; bumpy outside the Huawei ecosystem.
5. Neuron / NKI — production-ready for AWS Bedrock customers.
6. Triton-MTIA — early adopter only.
7. Cerebras, Groq and Tenstorrent target their hardware with vendor compilers.

---

## 5. Workload → chip decision tree

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TD
    START[Workload] --> Q1{Type?}

    Q1 -->|Frontier dense pretraining ≥100B| TRAIN
    TRAIN --> T1[Compute-bound on dense GEMM]
    T1 --> T2[Need large coherent domain for<br/>TP+EP]
    T2 --> T3["NVL72 GB200/GB300 OR<br/>TPU v7 Ironwood pod OR<br/>Helios UALoE"]

    Q1 -->|MoE training| MOE
    MOE --> M1[All-to-all needs huge bisection]
    M1 --> M2[NVL72 / TPU pod / Helios — anything<br/>with ≥72 coherent]

    Q1 -->|Long-context inference >1M| LC
    LC --> L1[KV cache size dominates]
    L1 --> L2["Size local HBM per model shard<br/>Measure the host-memory link<br/>Budget remote KV transfers"]
    L1 --> L3[Wafer SRAM holds a working set<br/>Check capacity and off-chip traffic]

    Q1 -->|Mainstream LLM inference| LLM
    LLM --> I1[Memory-bound decode]
    I1 --> I2["B200/MI355X for general workloads<br/>Trainium 3 / TPU v7 for fixed-shape steady-state"]

    Q1 -->|Latency-critical chat <1ms TTFT| LAT
    LAT --> LA1[Need deterministic SRAM-only<br/>execution]
    LA1 --> LA2["Groq LPU (now NVIDIA) — only viable production option"]

    Q1 -->|DLRM / recommendation| DLRM
    DLRM --> D1[Low arithmetic intensity,<br/>embedding-heavy]
    D1 --> D2[MTIA / TPU v5p with SparseCore]

    Q1 -->|Cost-sensitive batch inference| BATCH
    BATCH --> B1[High continuous batching<br/>utilization]
    B1 --> B2["Trainium 3 / TPU v7 / MI355X<br/>(when ROCm/Neuron/XLA stack supports<br/>the model)"]
```

---

## 6. The economic axis

Per-token cost ≈ (capex amortization + power + facility) / throughput. Rough estimates for Llama-3 70B inference:

| Chip | $/1M tokens (approx) | Caveat |
|---|---|---|
| B200 (NVL72, batched) | $0.20 | best $/token for general-purpose |
| MI355X (xGMI, batched) | $0.25 | catching up via ROCm 7 |
| Trainium 3 | $0.18 | only with AWS Bedrock |
| TPU v7 (batched) | $0.22 | only via Vertex AI |
| Cerebras WSE-3 | $1.50 | premium — long-context advantage |
| Groq LPU | $20.00 | illustrative low-latency scenario |
| Ascend 910C (CM-384) | $0.30 | China-restricted ecosystem |

Numbers are illustrative; real numbers depend on contract pricing and workload mix.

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
| Huawei | SMIC node maturity, HBM supply (geopolitical), SW ecosystem outside China |
| Tenstorrent | Ecosystem; per-chip throughput vs GPUs |

---

## 8. Intel Gaudi / Ponte Vecchio

Intel's datacenter AI accelerator line, derived from the Habana Gaudi architecture (acquired 2019), occupies a distinct niche:

- **Intel Gaudi 3**: 8 nm TSMC, 96 GB HBM3, ~1.8 PFLOPS FP8, 900 W TDP.
- **Architecture**: programmable VLIW tensor processors with local SRAM (not a GPU-style warp scheduler; closer to a TPU-style systolic array with explicit data-movement instructions).
- **Software**: Habana SynapseAI with PyTorch integration; oneAPI/SYCL for custom kernels. The SynapseAI stack handles graph-level optimization, operator fusion, and distributed training across Gaudi nodes.
- **Strategic context**: Intel has pivoted away from Ponte Vecchio (Xe-HPC GPU) for AI workloads; the Gaudi line is now the primary datacenter AI offering. Ponte Vecchio remains relevant for HPC/simulation but not for LLM training/inference at scale.
- **Status**: Gaudi 3 shipping 2025, limited adoption vs NVIDIA/AMD. Key barriers: CUDA ecosystem lock-in, ROCm momentum, and Intel's own organizational instability in the accelerator division.

Gaudi 3's FP8 throughput (~1.8 PF) places it between H100 and H200 in raw compute, but software maturity and scale-up fabric (Ethernet-based, no NVLink/UALink equivalent) limit its competitiveness for frontier-model training.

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

The NVL72 scale-up domain comprises 72 Rubin GPUs and 36 Vera CPUs. Per GPU, NVIDIA specifies 288 GB HBM4, up to 22 TB/s of HBM bandwidth, 3.6 TB/s bidirectional NVLink 6 and up to 50 PFLOPS **NVFP4 inference**. The rack has about 20.7 TB of distributed GPU memory. A load accessing a remote shard traverses the fabric. [Rubin GPU architecture](https://developer.nvidia.com/blog/inside-nvidia-rubin-gpu-architecture-powering-the-era-of-agentic-ai/) · [NVL72 topology](https://developer.nvidia.com/blog/inside-the-nvidia-rubin-platform-six-new-chips-one-ai-supercomputer/)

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
| Frontier HBM capacity per chip | 192 GB (B200) → 432 GB (MI455X) | HBM4 era jump |
| Vera Rubin NVL72 | 72 GPUs in one NVLink domain | map tensor-parallel groups to physical topology |
| Largest aggregate-BW domain | TPU v7 pod — exabyte-scale aggregate | by chip count |
| LPX memory hierarchy | 128 GB SRAM per 256-LPU rack | resident weights and activation traffic constrain placement |
| Lowest ridge point | Cerebras 6 FLOP/B | inverts roofline |
| Highest ridge point | MI355X FP4 ~2 513 FLOP/B | hardest to feed |
| Best cost / token (general) | Trainium 3 ~$0.18/M | AWS Bedrock |
| Most software-mature | NVIDIA CUDA | gold standard |
| Most efficient W/FLOP | TPU v7, Trainium 3 (no scheduler overhead) | VLIW advantage |

---

## 19. Worked decision problems

**Q1.** *You're building a startup serving Llama-4 inference at 100K req/day, latency target 200 ms TTFT. Which chip family?*

100K req/day = ~1 req/sec average — small. Latency target is GPU-comfortable (200 ms allows BS=8+ batching). Cost-optimize: B200 or MI355X via vLLM/SGLang. Skip Groq (latency overkill, cost prohibitive) and Cerebras (scale overkill). Skip TPU/Trainium unless you're already on GCP/AWS — vendor lock-in plus model-availability cost. Recommendation: rent B200 instances from any cloud, run vLLM with continuous batching.

**Q2.** *Frontier lab pretraining 1T-parameter dense model. Chip family?*

A trillion parameters at two bytes per weight need 2 TB for weights alone. Size the shard group for gradients, optimizer state and activations too. Place frequent tensor-parallel collectives within an NVL72 or Helios rack and measure exposed cross-rack traffic as data or expert parallelism grows. Compare time to the same quality target.

**Q3.** *Long-context (4M tokens) inference for legal research. Chip?*

KV cache for 4M tokens at 70B FP16 GQA = ~1 TB. Doesn't fit on any single GPU. Two paths:
(a) **Mooncake/Dynamo on B300 NVL72** — KV cache global pool across 72 GPUs (288 GB × 72 = 20 TB) → fits with margin. Good for batched workloads.
(b) **Cerebras** — model fits if 70B in FP8 = 70 GB > 44 GB on-wafer; needs MemoryX streaming. Good for single long-context queries with deterministic latency.
Decision: B300 if cost-sensitive, Cerebras if "longest possible context per query" is the spec.

**Q4.** *Why is Groq economically only viable for latency-critical inference?*

A 70B model at two bytes per weight needs 140 GB before workspace. One LPX rack has 128 GB of SRAM. Lower precision, distributing weights, or placing only feed-forward weights on the LPUs changes the rack count. Compare amortized system cost per completed request at the required inter-token latency.

**Q5.** *What workload makes Cerebras WSE-3 economically dominant?*

(a) **Per-query long-context** (no batching) where each query is a 1M-token document → Cerebras's deterministic per-query throughput beats GPU's batched amortization. (b) **Few-shot training of small models** — small model fits in 44 GB SRAM; CS-3's compute density is excellent for dense training of <22B parameter models. (c) **Streaming-inference where latency variance is unacceptable** — biological / pharmaceutical seq-modeling. Outside these niches, Cerebras's ~10× higher $/parameter loses to GPU economics.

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
- NVIDIA–Marvell NVLink Fusion partnership announcement (March 31, 2026).
- NVIDIA Spectrum-X MRC announcement (May 6, 2026).

---

**Up the stack:** [L4 Networking & Interconnects](../L4_Systems_and_Interconnects/00_Index.md), [L7 Distributed Training](../L7_Training_Stack/00_Index.md), [L8 Inference & Serving](../L8_Inference_and_Serving/00_Index.md).
**Down the stack:** every other page in L3 — this is the synthesis.
