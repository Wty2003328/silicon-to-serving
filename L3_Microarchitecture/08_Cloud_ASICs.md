# Cloud-Vendor ASICs — AWS Trainium / Inferentia, Meta MTIA

> **Layer:** L3.
> **Prerequisites:** [ISA_and_Execution_Model](01_ISA_and_Execution_Model.md) (VLIW), [Memory_Hierarchy_and_Roofline](03_Memory_Hierarchy_and_Roofline.md), [L2 Systolic_Arrays_and_Dataflow](../L2_Digital_Design_for_AI/03_Systolic_Arrays_and_Dataflow.md).
> **Hands off to:** [L4 Networking & Interconnects](../L4_Systems_and_Interconnects/00_Index.md), [Specialty_Accelerators](09_Specialty_Accelerators.md).

---

## 0. Why hyperscalers build their own silicon

A hyperscaler can specialize its hardware for repeated operations, choose how much memory or networking to integrate, and control deployment of the fleet. The economic condition is that lifetime operating savings cover chip design, software enablement and capacity risks. Section 4 gives a break-even calculation. AWS Trainium and Meta MTIA illustrate two different workload choices.

---

## 1. AWS Trainium / Inferentia

### 1.1 Generation map

| Family | Year | Process | Memory | Compute | Scale-up | Focus |
|---|---|---|---|---|---|---|
| Inferentia 2 | 2023 | TSMC 7nm | 32 GB HBM2 | ~190 TFLOPS BF16 | 1 chip | First HBM inference target |
| Trainium 2 | 2024 | 5 nm class | 96 GiB HBM (2.9 TB/s) | 1.3 PFLOPS FP8 | 16 chips/instance, 64/UltraServer | Project Rainier |
| Trainium 3 | 2025 | 3 nm | 144 GiB HBM3e (4.9 TB/s device spec) | 2.52 PFLOPS MXFP8 | 64 or 144 chips/UltraServer | training and inference |

AWS launched Trn3 UltraServers in December 2025. For placement, specify both the chip generation and the UltraServer configuration. [AWS launch](https://aws.amazon.com/about-aws/whats-new/2025/12/amazon-ec2-trn3-ultraservers/) · [Trn2 topology](https://awsdocs-neuron.readthedocs-hosted.com/en/v2.25.0/general/arch/neuron-hardware/trn2-arch.html) · [Trn3 topology](https://awsdocs-neuron.readthedocs-hosted.com/en/v2.31.1/about-neuron/arch/neuron-hardware/trn3-arch.html)

#### A heterogeneous inference path at re:Invent 2026

Amazon announced **Trainium3SR** in limited preview on December 1. The system assigns prompt prefill to Trainium3 and generation to a separate SRAM-based chip. During prefill many input positions can reuse weights in one matrix multiply. A small-batch decode step has fewer independent rows and can spend much of its time fetching weights. Keeping frequently used data close to the decode compute changes that balance. The software still has to make the prompt state available to the decode processor. [Amazon’s hardware announcement](https://www.aboutamazon.com/news/aws/aws-trainium3sr-ai-inference-chip)

**Worked break-even.** Suppose identical prefill times, a 12 ms extra handoff, and 4 ms per subsequent token on the baseline versus 2.5 ms on the specialized path. For eight decode steps, the specialized path takes 12 + 8 × 2.5 = 32 ms, tying the baseline. For 80 steps it takes 212 ms versus 320 ms. If the handoff rises to 30 ms, break-even moves to 20 steps. These are toy inputs. In a deployment, record first-token latency, the gap to the second token and sustained generation rate separately. See [disaggregated serving](../L8_Inference_and_Serving/05_Prefill_Decode_Disaggregation.md).

Amazon also targets the second half of 2027 for Trainium4. Treat its announced compute and memory improvements as roadmap targets. [Amazon’s December roadmap](https://www.aboutamazon.com/news/aws/aws-trainium3sr-ai-inference-chip)

### 1.2 NeuronCore microarchitecture

Trainium 3 has **8 NeuronCore-v4** cores. Each core has dedicated compute engines and software-managed memory.

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TB
    subgraph CORE["NeuronCore-v4 (1 of 8 per Trainium 3 chip)"]
        direction TB
        VLIW[Instruction scheduling]:::vliw
        TE["Tensor Engine<br/>128×128 physical array<br/>four packed MX products per PE<br/>weight-stationary"]:::te
        VE[Vector Engine<br/>SIMD ALU + transcendentals]:::ve
        SE[Scalar Engine]:::se
        G[GPSIMD Engine]:::vliw
        DMA[DMA Engine<br/>HBM ↔ scratchpad]:::dma
        SP[Scratchpad SRAM<br/>~32 MiB]:::sp
        VLIW --> TE & VE & SE & G & DMA
        DMA <--> SP
        TE --- SP
        VE --- SP
    end
    HBM[HBM3e 144 GiB · 4.9 TB/s]:::hbm
    SP <--> HBM
    classDef vliw fill:#fde68a,stroke:#b45309,color:#000
    classDef te fill:#bbf7d0,stroke:#15803d,color:#000
    classDef ve fill:#bae6fd,stroke:#0369a1,color:#000
    classDef se fill:#fbcfe8,stroke:#9d174d,color:#000
    classDef dma fill:#c7d2fe,stroke:#4338ca,color:#000
    classDef sp fill:#fde68a,stroke:#b45309,color:#000
    classDef hbm fill:#fca5a5,stroke:#991b1b,color:#000
```

The four compute engines are Tensor, Vector, Scalar and GPSIMD. The physical Tensor Engine has 128 × 128 processing elements. For microscaling (MX) operations, each element consumes four packed pairs per cycle. A kernel can therefore use a 512-element contraction dimension in MX mode. Packing values and their block scales costs instructions or DMA traffic if the producer writes an incompatible layout. The 32 MiB scratchpad per physical core is software-managed. Verify operand layout, scratchpad use and the time spent packing before estimating speedup from the arithmetic width. [NeuronCore-v4](https://awsdocs-neuron.readthedocs-hosted.com/en/v2.31.1/about-neuron/arch/neuron-hardware/neuron-core-v4.html) · [AWS NKI architecture guide](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium3_arch.html)

### 1.3 The pipeline overlap

The compiler stitches compute, memory, and activations into overlapping streams via **modulo scheduling**:

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
sequenceDiagram
    autonumber
    participant DMA
    participant TE as Tensor Engine
    participant VE as Vector Engine
    Note over DMA,VE: Independent work on three successive tiles
    DMA->>DMA: load tile i+1 (bytes from HBM)
    TE->>TE: matmul tile i
    VE->>VE: GeLU(tile i-1)
    DMA->>DMA: load tile i+2
    TE->>TE: matmul tile i+1
    VE->>VE: GeLU(tile i)
    Note over DMA,VE: Measure the slowest stage and exposed waits
```

For an illustrative steady stream with 6 µs DMA, 4 µs matmul and 2 µs postprocessing per tile, serial execution takes 12 µs/tile. With independent engines, enough scratchpad for live tiles, and perfect overlap, the initiation interval is at least 6 µs. Halving matmul time still leaves the same DMA bound. Timestamp successive tile completions after filling the pipeline and look for queue-starvation gaps.

### 1.4 NeuronLink fabric

Trn3 comes in 64-chip Gen1 and 144-chip Gen2 UltraServers. AWS documents four-chip sleds, a switched intra-rack fabric and dedicated inter-rack links in multi-rack configurations. An address can be reachable throughout the scale-up group while the payload rate depends on which links it traverses. Place the same communicating rank pair on one sled, across sleds and across racks, then compare latency at small messages and payload bandwidth at large messages. [AWS hardware topology](https://awsdocs-neuron.readthedocs-hosted.com/en/v2.31.1/about-neuron/arch/neuron-hardware/trn3-arch.html)

### 1.5 EFAv3 inter-server fabric (preview to L4)

AWS's Elastic Fabric Adapter v3 uses **SRD (Scalable Reliable Datagram)** instead of standard RDMA RoCE. SRD sprays packets across all ECMP paths (multipath) and retransmits in microseconds rather than waiting for TCP RTOs. Designed to handle the messy reality of AWS's commodity-Ethernet datacenter without requiring lossless networking.

To compare scale-out fabrics, hold collective algorithm, message size and rank placement fixed. Inject the same offered traffic and compare exposed step time and tail completion under congestion.

### 1.6 NKI — kernel programming

**NKI** (Neuron Kernel Interface) is the Triton-equivalent for Trainium. Python-like DSL that compiles to Neuron VLIW. Used for FlashAttention-equivalent custom kernels. Less mature than Triton but improving.

---

## 2. Meta MTIA — DLRM-optimized inference

### 2.1 The DLRM problem

An embedding lookup gathers selected rows of a table, while the dense layers apply matrix multiplications to the resulting features. Those phases put different demands on the machine. A 128-element BF16 row occupies 256 bytes. For a memory path sustaining 200 GB/s at 250 ns round-trip latency, keeping the path busy would require about $200\times10^9\times250\times10^{-9}/256\approx196$ independent row requests in flight. This illustrative lower bound assumes full payload utilization. Repeated hot rows may hit on chip, while dependent random lookups reduce the available parallelism. Measure unique rows, miss traffic and queue occupancy before choosing more memory channels.

### 2.2 Second-generation MTIA for inference

Meta describes an 8 × 8 array of processing elements with 384 KB of local storage per element, 256 MB of on-chip memory and 128 GB of off-chip LPDDR5. Meta gives 2.7 TB/s at the shared on-chip memory and 204.8 GB/s at LPDDR5. In a ranking trace, pinning frequently reused embedding rows on chip can cut external traffic. If the hot set changes between batches, relocation and cold misses can consume the gain. Hold the request order fixed, sweep the reserved SRAM capacity, and plot off-chip bytes per lookup against p99 latency. [Meta's second-generation architecture and specifications](https://ai.meta.com/blog/next-generation-meta-training-inference-accelerator-AI-MTIA/)

### 2.3 MTIA 300 for ranking and recommendation training

MTIA 300 couples 216 GB of HBM3E to a compute grid and integrated network interfaces. Embedding-table lookup and exchange can put more pressure on memory and network bandwidth than on multiply throughput. Its dedicated message engines let collectives progress while the grid computes. Compare the schedule in [Collectives and NCCL](../L7_Training_Stack/02_Collectives_and_NCCL.md#64-offloading-a-collective-on-metas-mtia-300-sc26). [Meta's August 2026 architecture disclosure](https://engineering.fb.com/2026/08/24/networking-traffic/mtia-300-meta-training-chip-built-in-nics/)

### 2.4 Triton-MTIA

Meta forked Triton to target MTIA. Same Python DSL, different backend. Lets data scientists write FlashAttention on MTIA without learning a new tool.

---

## 3. Microsoft Maia and Google's other chips (briefer)

### 3.1 Microsoft Maia 200

Microsoft's January 2026 inference accelerator disclosure specifies 216 GB HBM3e, 7 TB/s HBM bandwidth and 272 MB on-chip SRAM. Local SRAM can hold tiles and intermediates. Large weights and KV shards still need a layout that fits HBM and supplies the tile at the required rate. [Microsoft Maia 200 architecture](https://blogs.microsoft.com/blog/2026/01/26/maia-200-the-ai-accelerator-built-for-inference/)

### 3.2 Google Axion hosts

Axion is an Arm CPU. A C4A host uses Neoverse V2 cores. For an accelerator-backed service, profile CPU tokenization, dispatch and response processing separately. If these queues dominate, changing accelerator precision may barely move end-to-end latency. [Google Compute Engine Arm instances](https://docs.cloud.google.com/compute/docs/instances/arm-on-compute)

## 4. When does specialization pay back?

Let the incremental non-recurring engineering and software cost be $F$ and the variable cost saved per successfully served request be $s$. A deployment needs $F/s$ qualifying requests over its life to break even, assuming comparable quality and latency. For example, a hypothetical 120-million-dollar program that saves 0.2 cents per request needs 60 billion requests. A sustained 10 billion per year implies a six-year payback before discounting, obsolescence or underutilization. An operator renting already-developed silicon instead compares actual deployment cost per useful token at the required latency. [Serving cost example](10_Accelerator_Landscape_2026.md#6-cost-per-million-output-tokens-at-a-latency-target)

---

## 5. End-to-end cause / effect

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TD
    A["Choose a workload and quality target"] --> B["Map its dominant operators"]
    B --> C["Measure useful compute per byte"]
    B --> D["Measure packing, fallback and collective time"]
    C --> E["Replay traffic at the latency target"]
    D --> E
    E --> F["Cost per qualifying request"]
    F --> G["Lifetime volume needed to recover design cost"]
```

---

## 6. Numbers to memorize

| Quantity | Value | Why |
|---|---|---|
| Trainium 3 process | TSMC 3nm | spec |
| Trainium 3 NeuronCores | 8 | per chip |
| Trainium 3 HBM | 144 GiB HBM3e | spec |
| Trainium 3 BW | 4.9 TB/s | spec |
| Trainium 3 FP8 | 2.52 PFLOPS dense | spec |
| NeuronCore-v4 array | 128 × 128 physical PEs | MX mode packs four products per PE per cycle |
| Trainium 3 scratchpad | 32 MiB/core × 8 = 256 MiB | per chip |
| Trn3 UltraServer | 64 or 144 chips | deployment-specific scale-up group |
| MTIA v2 PEs | 64 (8×8 mesh) | spec |
| MTIA v2 memory | 128 GB LPDDR5, 204.8 GB/s | DLRM-sized |
| MTIA v2 TDP | ~90 W | low-power dense rack |
| MTIA 300 memory | 216 GB HBM3E | ranking and recommendation training |
| Project Rainier scale | 100 K+ Trainium chips | AWS deployment |
| EFAv3 protocol | SRD (multipath, μs retransmit) | vs RoCE |

---

## 7. References

- *AWS re:Invent 2024* — Trainium 3 disclosure, Project Rainier.
- *Hot Chips 2023* — Meta MTIA v1 paper.
- [MTIA 300 architecture and communication offload, Meta, August 2026](https://engineering.fb.com/2026/08/24/networking-traffic/mtia-300-meta-training-chip-built-in-nics/).
- *Microsoft Maia 100*, OpenAI x Microsoft 2023 disclosure.
- AWS Neuron SDK documentation.

---

**Up the stack:** [Specialty_Accelerators](09_Specialty_Accelerators.md), [L4 Networking & Interconnects](../L4_Systems_and_Interconnects/00_Index.md).
**Down the stack:** [ISA_and_Execution_Model](01_ISA_and_Execution_Model.md), [L2 Systolic_Arrays_and_Dataflow](../L2_Digital_Design_for_AI/03_Systolic_Arrays_and_Dataflow.md).
