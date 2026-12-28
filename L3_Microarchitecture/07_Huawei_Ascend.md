# Huawei Ascend — CloudMatrix384 and Atlas SuperPoDs

> **Layer:** L3.
> **Prerequisites:** [GPU_Architecture](02_GPU_Architecture.md), [L2 Systolic_Arrays_and_Dataflow](../L2_Digital_Design_for_AI/03_Systolic_Arrays_and_Dataflow.md).
> **Hands off to:** [L4 Networking & Interconnects](../L4_Systems_and_Interconnects/00_Index.md) and [Accelerator_Landscape_2026](10_Accelerator_Landscape_2026.md).

---

## 0. What changes when a model spans hundreds of NPUs?

A mixture-of-experts model can spread expert weights across many accelerators. The cost of dispatching each token then depends on where the chosen experts live. Trace the hierarchy from a compute tile to the two dies in a package, then to an eight-NPU node, a supernode, and the scale-out network. The numerical baseline is the system in [Serving Large Language Models on Huawei CloudMatrix384, §3](https://arxiv.org/html/2506.12708v1#S3).

## 1. Generation map

| System | Unit to count | Evidence |
|---|---|---|
| CloudMatrix384 | 384 Ascend 910C packages | Hardware and serving study in the 2025 paper |
| Atlas 950 SuperPoD | Up to 8,192 NPUs | Huawei’s March 2026 configuration |
| Atlas 960E SuperPoD | Up to 4,096 NPUs | Huawei’s September 2026 configuration with near-packaged optics |

The Atlas systems have their own topology and precision specifications (§6). Use the 910C figures below for CloudMatrix384.

## 2. The DaVinci AI Core

The 910C has two compute dies. Per die, the paper describes 24 AI Cube cores (matrix work) and 48 AI Vector cores (elementwise work). It reports about 376 TFLOP/s of dense BF16 or FP16 compute per die, giving 752 TFLOP/s per package. The [Cube tile example](../L2_Digital_Design_for_AI/03_Systolic_Arrays_and_Dataflow.md#7-ascend-cube-dataflow) shows how to count operations for a matrix multiply. Achieved throughput depends on how often data movement and elementwise work leave the matrix units idle. [CloudMatrix384 §3.3.1](https://arxiv.org/html/2506.12708v1#S3.SS3.SSS1)

## 3. Memory hierarchy

A package has eight 16 GB memory stacks, giving 128 GB and up to 3.2 TB/s aggregate local memory bandwidth. Each die has 64 GB at 1.6 TB/s. The cross-die path is rated at up to 270 GB/s each way.

**Worked placement example.** An idealized 1.6 GB read from one die’s attached memory takes at least 1 ms at 1.6 TB/s. If the entire payload has to cross the inter-die link, the transfer alone takes at least 1.6 / 270 seconds, or 5.93 ms. Splitting weights and computation by ownership can save that transfer. Check whether the resulting partial outputs need an extra reduction. [CloudMatrix384 Figure 3](https://arxiv.org/html/2506.12708v1#S3.SS3)

## 4. CANN software stack

When profiling a matrix operator, separate the movement of input tiles from Cube computation and the output write. Ascend C provides the operator programming interface. The vendor’s Matmul study uses the profiler to identify a busy transfer pipeline, then changes how work and transfers are partitioned. At the distributed level, instrument the collective communication calls as well. [Ascend C Matmul example](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/900/programug/Ascendcopdevg/atlas_ascendc_best_practices_10_0041.html)

## 5. CloudMatrix384 fabric

1. **Inside a node**, eight NPUs and four CPUs connect to seven on-board UnifiedBus (UB) switch chips. Each NPU supplies up to 392 GB/s of one-way UB bandwidth across its two dies.
2. **Inside the supernode**, 48 such nodes give 384 NPUs and 192 CPUs. UB links connect these nodes. CPU-attached DRAM can also serve as a shared tier for reusable KV data.
3. **Between supernodes**, a separate scale-out RDMA interface offers 400 Gb/s per NPU, or 50 GB/s in one direction. Use the applicable path when budgeting an expert exchange. [CloudMatrix384 §§3.2–3.3](https://arxiv.org/html/2506.12708v1#S3)

**Capacity check.** A 671-billion-parameter model at two bytes per parameter needs about 1,342 GB of weights. Ten 128 GB NPUs provide 1,280 GB, so at least eleven packages are needed under ideal weight sharding. Real deployments allow extra capacity for duplicated weights, KV cache, workspaces and imbalanced experts.

**Check against measurement.** The paper’s Table 1 reports 167 GB/s for an intra-node NPU read and 164 GB/s for an inter-node read, both per die. At 512 bytes the reported latencies are 1.2 and 1.9 µs respectively. Large reads retain about 98% of the bandwidth across nodes, while small reads pay a 0.7 µs increase. The critical message size determines which comparison to use. [CloudMatrix384 Table 1](https://arxiv.org/html/2506.12708v1#S3)

## 6. Atlas 950 and 960E

Huawei’s Atlas 950 announcement specifies 64 NPUs per cabinet and up to 8,192 per SuperPoD. At full population that is 128 compute cabinets. In September Huawei introduced Atlas 960E with near-packaged optical engines and UnifiedBus, specifying up to 4,096 NPUs per SuperPoD. The optical engine sits close to the computing package to shorten high-speed electrical paths. Linking multiple SuperPoDs extends the deployment across an additional network boundary. [Atlas 950 announcement](https://www.huawei.com/en/news/2026/3/mwc-superpod-ai) · [Atlas 960E announcement](https://www.huawei.com/en/news/2026/9/hc-ascend960-supernode)

For a proposed 8,192-NPU placement, the maximum Atlas 950 configuration fits that count in one SuperPoD. The Atlas 960E figures imply at least two. Map the most frequent exchanges first and count bytes crossing that boundary before comparing step time. These are configuration limits. The vendor’s September report separately describes the Atlas 950 deployment and Atlas 960 testing status. [Huawei architecture update](https://www.huawei.com/en/news/2026/9/new-computing-architecture-peerium)

## 7. Numbers to check

| CloudMatrix384 quantity | Calculation | Scope |
|---|---|---|
| NPU-attached memory | 384 × 128 GB = 49.152 TB | distributed across the supernode |
| Dense BF16 compute | 384 × 752 TFLOP/s ≈ 288.8 PFLOP/s | arithmetic sum from package ratings |
| Scale-out injection per node | 8 × 400 Gb/s = 3.2 Tb/s | one direction before overhead |

---

**Up the stack:** [L4 Networking & Interconnects](../L4_Systems_and_Interconnects/00_Index.md), [Accelerator_Landscape_2026](10_Accelerator_Landscape_2026.md).
**Down the stack:** [GPU_Architecture](02_GPU_Architecture.md), [L2 Systolic_Arrays_and_Dataflow](../L2_Digital_Design_for_AI/03_Systolic_Arrays_and_Dataflow.md).
