# Specialty Accelerators — Cerebras, Groq, Tenstorrent

> **Layer:** L3.
> **Prerequisites:** [Memory_Hierarchy_and_Roofline](03_Memory_Hierarchy_and_Roofline.md), [L2 Systolic_Arrays_and_Dataflow](../L2_Digital_Design_for_AI/03_Systolic_Arrays_and_Dataflow.md), [ISA_and_Execution_Model](01_ISA_and_Execution_Model.md).
> **Hands off to:** [Accelerator_Landscape_2026](10_Accelerator_Landscape_2026.md), [L8 inference engines](../L8_Inference_and_Serving/00_Index.md) (where these chips compete with GPUs).

---

## 0. Which bytes move on every token?

A model has more possible placements than the label on the accelerator suggests. Ask where the weights live, where the key-value (KV) state grows, and which link has to carry data on each step. This page follows three designs.

- Cerebras can stream weights during training and keep different layers resident on different wafers during inference.
- Groq schedules data movement and computation together. A decode step can also divide work between LPUs and GPUs.
- Tenstorrent exposes a mesh of compute tiles. A programmer or compiler moves tiles of data between local memory and math units.

---

## 1. Cerebras WSE-3 and WSE-3T

### 1.1 Start with the memory boundary

On WSE-3, **44 GB of SRAM** is distributed across 900,000 cores. Each core operates on its local portion. The quoted 21 PB/s is the sum of local memory bandwidths. A computation can approach that rate only by spreading work across many cores and reading data locally. Traffic between wafers takes another path. [Cerebras WSE-3 deployment description](https://www.cerebras.ai/blog/how-cerebras-serves-gpt-5-6-sol-at-up-to-750-tokens-per-second)

**A roofline sanity check.** A hypothetical dense projection reading a two-byte weight once for one multiply-add performs two FLOPs per two weight bytes. That is just 1 FLOP/B before accounting for activations. Reuse each weight across eight independent rows and the weight-only intensity rises to 8 FLOP/B. The same wafer can therefore face very different limits in small-batch decode and prefill. Match the arithmetic peak to the actual precision, then compare against the rate at each memory or fabric boundary.

### 1.2 Training with weight streaming

In [Cerebras’s documented training mode](https://training-api.cerebras.ai/en/rel-2.3.1/wsc/Concepts/cerebras-execution-modes.html), the MemoryX servers hold the model parameters. Follow a three-layer network across two CS systems.

1. **Split the batch.** Each wafer receives different training examples. The wafers execute the same layer.
2. **Forward pass.** SwarmX broadcasts the first layer’s weights from MemoryX to both wafers. Each computes its local activations. Continue with the second and third layers.
3. **Backward pass.** Traverse the layers in reverse order. MemoryX supplies the needed weights again where they are no longer resident. Each wafer computes a local weight gradient.
4. **Combine and update.** SwarmX sums corresponding gradients and sends the result to MemoryX for the optimizer update. Both wafers use the updated parameters on the next step.

**Worked traffic example.** Suppose each of three layers has 2 GB of weights. One wafer receives 6 GB in the forward pass and up to another 6 GB in the backward pass if nothing is retained. Keeping the final layer resident for its backward computation saves 2 GB per wafer. With two wafers, the two receiving endpoints see 20 GB in total after that saving. A broadcast tree can share the upstream transfer. Gradient traffic is additional.

### 1.3 Inference with layers resident in SRAM

In [Cerebras’s multi-CS-3 inference example](https://www.cerebras.ai/blog/how-cerebras-serves-gpt-5-6-sol-at-up-to-750-tokens-per-second), consecutive groups of layers sit on different wafers. Each stage keeps its own weights and passes the hidden state to the next stage. The next generated token reuses those weights. This changes the inter-wafer traffic from layer parameters to activations.

```mermaid
flowchart LR
    subgraph Train["Training one layer"]
        M["MemoryX"] --> S["SwarmX broadcast"]
        S --> A["Wafer A · batch shard 1"]
        S --> B["Wafer B · batch shard 2"]
        A --> R["SwarmX gradient sum"]
        B --> R
        R --> M
    end
    subgraph Infer["Inference for one token"]
        I["Wafer A · early layers"] -->|activation| J["Wafer B · later layers"]
        J --> O["Output"]
    end
```

**Worked capacity and placement example.** Consider a hypothetical 70B model in BF16, simplified to 80 equal layers. Use decimal GB for the wafer capacities.

1. **Start with an optimistic floor.** Two bytes per weight give 140 GB. Dividing by 44 GB and rounding up gives four wafers. This ignores KV, code, activations and workspace.
2. **Budget by stage.** Reserve 10 GB per wafer for all other state. Each layer needs 140 / 80 = 1.75 GB, so 34 GB holds 19 complete layers. Four wafers now hold at most 76 layers. Five wafers with 16 layers each fit the example.
3. **Count a stage transfer.** One 8,192-element BF16 hidden vector takes 16,384 bytes. Crossing four stage boundaries sends 64 KiB per token in this simple pipeline. Additional routing, parallel branches and synchronization would change the total.
4. **Check the latency objective.** Independent requests can occupy different stages at once. A single token still traverses every stage. Measure the sum of stage times for latency and the busiest stage for pipeline throughput.

### 1.4 What changed with CS-4?

Cerebras announced CS-4 in August 2026. One rack contains three WSE-3 Turbo wafers. Each WSE-3T still has 44 GB of SRAM, with a quoted 43.2 PB/s local aggregate bandwidth. Across the three wafers that gives 132 GB and 129.6 PB/s. The 140 GB example still exceeds the rack’s total SRAM, even before reserving space. [Cerebras CS-4 announcement](https://investors.cerebras.ai/news-releases/news-release-details/cerebras-unveils-cs-4-30-times-faster-gpu-based-solutions)

The [October placement study](https://www.cerebras.ai/blog/how-we-deploy-trillion-parameter-frontier-models-on-cerebras) shows why equal layers are an approximation. Full-attention layers need room for KV state, so the example assigns fewer of those layers to a wafer. To plan for a longer context, recalculate the KV budget on each affected wafer.

### 1.5 Programming the wafer

The training stack can compile a framework graph into per-layer mappings. For custom kernels the [Cerebras SDK](https://sdk.cerebras.ai/) exposes the Cerebras Software Language (CSL), processing-element layout and host data transfers. An instructive first kernel is a matrix-vector product. Place a block of rows on each processing element, distribute the input vector, and measure when distributing that vector becomes slower than the local dot products.

---

## 2. Groq tensor streaming and NVIDIA Groq 3 LPX

### 2.1 What the compiler schedules

The original [Groq Tensor Streaming Processor paper](https://groq.com/wp-content/uploads/2024/02/2020-Isca.pdf) describes 220 MiB of SRAM, about 231 decimal MB. Its execution model places data and operations on a timeline. To see why this matters, consider a toy pipeline.

1. A memory unit launches a vector at cycle 0. Its route to a matrix unit takes four cycles.
2. The compiler schedules the corresponding matrix operation for cycle 4. If computation takes three cycles and the output route takes two, the consumer can use the result at cycle 9.
3. A second transfer needing the same route at the same time would conflict. The compiler can move it to another slot or choose another route if available.

These cycle counts are illustrative. Scheduling the device work still leaves variable queueing, prompt processing, network traffic and sampling outside that schedule. For example, a 4 ms execution preceded by either 1 ms or 20 ms in a queue finishes after 5 ms or 24 ms even if execution time is identical.

### 2.2 Count the resources in a Groq 3 LPX rack

Use [NVIDIA’s Groq 3 LPX architecture tables](https://developer.nvidia.com/blog/inside-nvidia-groq-3-lpx-the-low-latency-inference-accelerator-for-the-nvidia-vera-rubin-platform/) for the newer design. The original paper describes a different chip.

| Scope | Published resource | What to count |
|---|---|---|
| Groq 3 LPU | About 500 MB on-chip SRAM | Local working set placed by the compiler and runtime |
| LPX tray | 16 LPUs and 8 GB aggregate SRAM | The tray also has host and fabric-attached DRAM with separate access paths |
| LPX rack | 16 trays, 256 LPUs and 128 GB aggregate SRAM | Sum of the local stores |
| LPX rack bandwidth | 40 PB/s on-chip SRAM and 640 TB/s scale-up | Local reads and inter-LPU transfers use different resources |

**Capacity test.** A 7B model at one byte per weight needs 7 GB. Using the rounded 500 MB figure gives a lower bound of 14 LPUs just for weights. A 70B model at two bytes per weight needs 140 GB and cannot reside entirely in one rack’s SRAM. If only 60% of the weights are assigned to LPUs in a hypothetical split, they take 84 GB, leaving 44 GB in aggregate. The busiest LPU must still fit its own assigned weights, scales and intermediate data.

### 2.3 Follow a split decode step

NVIDIA describes several [LPX serving configurations](https://developer.nvidia.com/blog/how-nvidia-groq-3-lpx-unlocks-ultrafast-interactivity-at-long-context-on-nvidia-vera-rubin/). In the attention and feed-forward network (FFN) split, the GPU keeps the KV cache and computes attention. The LPU runs the FFN or selected experts. These devices exchange data within a layer, so transfer time recurs as the token passes through the model.

1. Start with a batch of 16 tokens and hidden width 8,192. One BF16 activation tensor occupies 16 × 8,192 × 2 = 262,144 bytes.
2. Assume one transfer to the LPU and one equally sized result back. At 50 GB/s effective one-way payload bandwidth and 3 µs startup per transfer, a round trip costs 2 × (3 + 5.24) ≈ **16.5 µs**.
3. If 80 layers each expose that full cost, the extra communication is about **1.32 ms per decode step**. Saving 2 ms of FFN work would save about 0.68 ms overall. Saving 1 ms would slow the step down.
4. Repeat with the observed routing fan-out, backing-memory accesses and amount of overlap. Profile the actual GPU-to-LPU path. The 640 TB/s rack-wide scale-up rating cannot substitute for that measurement.

The transfer assumptions here are deliberately hypothetical. [The rack-scale example](../L4_Systems_and_Interconnects/02_Rack_Scale_Design.md#33-nvidia-groq-3-lpx) gives the next level of the placement problem.

---

## 3. Tenstorrent — RISC-V + Tensix mesh

### 3.1 Architecture overview

The [Blackhole p150 PCIe card](https://docs.tenstorrent.com/aibs/blackhole/) exposes 120 Tensix cores, 180 MB total SRAM and 32 GB of GDDR6. The card also has 16 larger RISC-V cores. Distinguish these from the small control processors inside a Tensix tile. [Firmware 19.5.0](https://docs.tenstorrent.com/tt-system-firmware/release/release-notes-19.5.html) standardized the exposed p150 grid at 120 Tensix cores. Check the runtime grid before hard-coding a layout.

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TB
    subgraph BH["Blackhole — ~120 Tensix tiles in 2D mesh"]
        direction TB
        T00[Tensix 0,0]:::t
        T01[Tensix 0,1]:::t
        T0D[…]:::t
        T0L[Tensix 0,L]:::t
        T10[Tensix 1,0]:::t
        T11[Tensix 1,1]:::t
        T1D[…]:::t
        T1L[Tensix 1,L]:::t
        TMD[…]:::t
        TM0[Tensix M,0]:::t
        TML[Tensix M,L]:::t
        T00 --- T01 --- T0D --- T0L
        T10 --- T11 --- T1D --- T1L
        T00 --- T10 --- TMD --- TM0
        T0L --- T1L --- TML
    end
    DRAM["32 GB GDDR6 on p150"]:::hbm
    BH <--> DRAM
    classDef t fill:#fde68a,stroke:#b45309,color:#000
    classDef hbm fill:#fca5a5,stroke:#991b1b,color:#000
```

### 3.2 NoC programming

A Tensix program can split a kernel into a reader, a compute stage and a writer. The reader brings tiles over the network-on-chip (NoC) into local buffers. The compute stage waits for the input and publishes the result. The writer forwards that result to another tile or stores it. A slow writer eventually fills the output queue and prevents the math engine from making progress.

### 3.3 Worked tile budget

Dividing 180 MB by 120 cores gives an average of 1.5 MB per core. A 256 × 256 BF16 tile occupies 131,072 bytes. Double-buffering two input tiles takes 524,288 bytes. One FP32 output tile adds another 262,144 bytes. The resulting 786,432 bytes pass the raw capacity check. Verify the actual local space available after code, queues, alignment and other reservations.

Overlapping the next tile’s transfer with the current tile’s computation can improve throughput. If the compute time is 8 µs and the next transfer takes 12 µs, a serial schedule takes 20 µs per tile. With independent resources and perfect overlap, steady state approaches 12 µs, plus the initial fill and final drain.

---

## 4. FPGA-based AI Acceleration

A field-programmable gate array (FPGA) lets the designer configure a hardware pipeline for a model or operation. The comparison with a scheduled LPU is useful. Both can have repeatable execution for fixed inputs. The FPGA designer can also change the datapath itself.

### 4.1 Select the implementation

[AMD’s V70 example](https://docs.amd.com/r/en-US/ug1354-xilinx-ai-sdk/V70-Versal-Development-Card) specifies an INT8 peak for a particular Vitis AI 3.5 configuration. The [Agilex 7 documentation](https://docs.altera.com/r/docs/683458/current/agilex-7-fpgas-and-socs-device-overview/variable-precision-dsp-in-agilex-7-fpgas-and-socs) describes configurable arithmetic blocks. Compare the model, precision, achieved clock frequency and amount of available parallel hardware before comparing rates.

### 4.2 Program the data path

A deployment toolchain can map supported operators onto an existing accelerator design. For a custom design, high-level synthesis turns C or C++ into register-transfer logic. Choose how many loop iterations to execute in parallel and arrange memory banks to feed the resulting arithmetic units. If four multipliers need four values per cycle but a memory bank supplies only two, adding multipliers alone leaves half of them idle.

### 4.3 Check the use case

- **Streaming inference.** A 30-stage pipeline at 300 MHz has a first-result latency of 100 ns. If it accepts an input each cycle, subsequent outputs can arrive 3.33 ns apart. Include host and transport delays before promising an end-to-end latency.
- **Custom quantization.** Try unusual block sizes and fixed-point widths, then measure accuracy, area and throughput.
- **Prototyping.** Validate the control and dataflow of a new digital accelerator before fabrication.

### 4.4 Compare costs

Measure latency, accepted inputs per second and power for the same task and precision. Include time spent synthesizing, placing, routing and checking timing when comparing development effort.

---

## 5. Comparison summary

| Mapping | Where values persist | What moves repeatedly | What to measure |
|---|---|---|---|
| Cerebras training with weight streaming | Parameters on MemoryX | Broadcast weights and reduced gradients | Time exposed after overlap with compute |
| Cerebras pipelined inference | Layer weights and local state on each wafer | Hidden vectors across stage boundaries | Stage time and remaining KV capacity |
| Groq 3 LPX with Rubin attention | GPU KV and LPU-resident FFN weights in the example | Activations and FFN outputs | Round trips per layer and FFN time saved |
| Tenstorrent Blackhole p150 | Local SRAM tiles backed by GDDR6 | Tile loads, outputs and any neighbor exchange | Transfer overlap and hot mesh links |

---

## 6. End-to-end cause / effect

```mermaid
flowchart TD
    A["Choose an operation and batch size"] --> B["Place weights, KV and temporary buffers"]
    B --> C{"Fits each local store?"}
    C -->|No| D["Repartition, compress or plan explicit streaming"]
    D --> B
    C -->|Yes| E["Count bytes crossing each link per step"]
    E --> F["Add startup and synchronization on the critical path"]
    F --> G["Compare predicted step time with a trace"]
```

---

## 7. Numbers to check

| Quantity | Value | Scope |
|---|---|---|
| WSE-3 local SRAM | 44 GB, about 21 PB/s | One wafer, distributed across cores |
| CS-4 SRAM | 132 GB, 129.6 PB/s | Sum over three WSE-3T wafers |
| Original Groq TSP SRAM | 220 MiB | Historical design in the 2020 paper |
| Groq 3 SRAM | About 500 MB | One LPU |
| Groq 3 LPX SRAM | 128 GB | 16 trays × 8 GB |
| Groq 3 LPX scale-up bandwidth | 640 TB/s | Aggregate interconnect rating |
| Blackhole p150 | 120 Tensix cores, 180 MB SRAM, 32 GB GDDR6 | One PCIe card under the documented 2026 configuration |

---

## 8. References

- Cerebras, [weight streaming during training](https://training-api.cerebras.ai/en/rel-2.3.1/wsc/Concepts/cerebras-execution-modes.html) and [mapping large inference models across wafers](https://www.cerebras.ai/blog/how-we-deploy-trillion-parameter-frontier-models-on-cerebras).
- Groq, [Think Fast, ISCA 2020](https://groq.com/wp-content/uploads/2024/02/2020-Isca.pdf) and [software-defined tensor streaming across processors, ISCA 2022](https://groq.com/wp-content/uploads/2023/05/GroqISCAPaper2022_ASoftwareDefinedTensorStreamingMultiprocessorForLargeScaleMachineLearning-1.pdf).
- NVIDIA, [Groq 3 LPX architecture and resource tables](https://developer.nvidia.com/blog/inside-nvidia-groq-3-lpx-the-low-latency-inference-accelerator-for-the-nvidia-vera-rubin-platform/).
- Tenstorrent, [Blackhole PCIe card specifications](https://docs.tenstorrent.com/aibs/blackhole/).

---

**Up the stack:** [Accelerator_Landscape_2026](10_Accelerator_Landscape_2026.md), [L8 inference engines](../L8_Inference_and_Serving/00_Index.md).
**Down the stack:** [Memory_Hierarchy_and_Roofline](03_Memory_Hierarchy_and_Roofline.md), [L2 Systolic_Arrays_and_Dataflow](../L2_Digital_Design_for_AI/03_Systolic_Arrays_and_Dataflow.md).
