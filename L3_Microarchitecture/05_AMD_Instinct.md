# AMD Instinct — CDNA 3 / CDNA 4 / Helios

> **Layer:** L3.
> **Prerequisites:** [GPU_Architecture](02_GPU_Architecture.md), [Memory_Hierarchy_and_Roofline](03_Memory_Hierarchy_and_Roofline.md), [Blackwell_Architecture](04_Blackwell_Architecture.md).
> **Hands off to:** [L4 Networking & Interconnects](../L4_Systems_and_Interconnects/00_Index.md), [L5 CUDA_Programming](../L5_Kernels_and_Programming/01_CUDA_Programming.md) (HIP equivalences).

---

## 0. AMD's structural bet

AMD's bet is **chiplet-first**: smaller compute dies (XCDs) on a leading-edge node, glued to a larger I/O die (IOD) on a mature node. The MI300X uses 8 XCDs on N5 + 4 IODs on N6. The bet is that yield economics + memory-controller density beat NVIDIA's monolithic-dual-die approach.

The catch: chiplet boundaries introduce NUMA. Software must be topology-aware. ROCm's runtime tries to hide this; on MoE workloads it sometimes shows.

This page covers CDNA 3 (MI300X), CDNA 4 (MI355X), and the rack-scale Helios architecture (MI400-class).

---

## 1. Generation map

| Family | Part | Year | Process | Memory | TDP | Highlights |
|---|---|---|---|---|---|---|
| CDNA 3 | MI300X | 2023 | TSMC N5 (XCD) + N6 (IOD) | 192 GB HBM3 | 750 W | First widely-deployed AMD AI GPU; 8 XCDs + 4 IODs |
| CDNA 3 | MI300A | 2023 | N5 + N6 | 128 GB HBM3 | 760 W | APU: GPU + Zen 4 cores in one package |
| CDNA 3 | MI325X | 2024 | N5 + N6 | 256 GB HBM3e | 1 000 W | Memory-capacity refresh |
| CDNA 4 | MI350X | 2025 | TSMC N3 (XCD) + N6 base | 288 GB HBM3e | [1,000 W TBP](https://www.amd.com/en/products/accelerators/instinct/mi350/mi350x.html) | Matrix-core overhaul; FP4/FP6 support |
| CDNA 4 | MI355X | 2025 | N3 + N6 | 288 GB HBM3e | 1,400 W TBP | Liquid-cooled, full FP4/FP6 throughput |
| CDNA 5 | MI455X | 2026 | chiplets | 432 GB HBM4, 23.3 TB/s | — | 40.3 PF MXFP4 and 20.1 PF MXFP8 peak |
| CDNA 5 | MI450X | announced Nov 2026 | chiplets | 288 GB HBM4, 23.3 TB/s | — | same peak compute and connectivity as MI455X |
| CDNA 5 | MI430X | announced | chiplets | 432 GB HBM4, 23.3 TB/s | — | FP64-oriented HPC variant |
| CDNA 4 | MI350P | 2025 | PCIe card | 144 GB HBM3E | 350 W (air) | PCIe accelerator; ~40% faster FP16/FP8 than H200 NVL |

---

## 2. The chiplet architecture

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TB
    subgraph PKG["MI300X — 8 XCDs / 4 IODs / CoWoS-S"]
        direction TB
        subgraph X["8 XCDs (compute, TSMC N5)"]
            direction LR
            X0[XCD 0<br/>38 active CUs]:::xcd
            X1[XCD 1<br/>38 active CUs]:::xcd
            X2[XCD 2]:::xcd
            X3[XCD 3]:::xcd
            X4[XCD 4]:::xcd
            X5[XCD 5]:::xcd
            X6[XCD 6]:::xcd
            X7[XCD 7]:::xcd
        end
        subgraph I["4 IODs (I/O, TSMC N6)"]
            direction LR
            I0["IOD 0<br/>2 HBM controllers<br/>+ Infinity Cache slice"]:::iod
            I1[IOD 1]:::iod
            I2[IOD 2]:::iod
            I3[IOD 3]:::iod
        end
        H0[HBM]:::hbm
        H1[HBM]:::hbm
        H2[HBM]:::hbm
        H3[HBM]:::hbm
        H4[HBM]:::hbm
        H5[HBM]:::hbm
        H6[HBM]:::hbm
        H7[HBM]:::hbm
        X0 & X1 & X2 & X3 -. SoIC 3D bond .- I
        X4 & X5 & X6 & X7 -. SoIC 3D bond .- I
        I0 --- H0
        I0 --- H1
        I1 --- H2
        I1 --- H3
        I2 --- H4
        I2 --- H5
        I3 --- H6
        I3 --- H7
    end
    classDef xcd fill:#fde68a,stroke:#b45309,color:#000
    classDef iod fill:#bbf7d0,stroke:#15803d,color:#000
    classDef hbm fill:#bae6fd,stroke:#0369a1,color:#000
```

Key design choices:

- **8 XCDs on TSMC N5**: each ~115 mm², well below reticle limit. Yield ~95% per XCD.
- **4 IODs on TSMC N6**: hosts memory controllers, PCIe/CXL PHYs, Infinity Cache (256 MB). N6 is mature; high yield, lower cost per mm².
- **3D SoIC stacking** (Cu-Cu hybrid bonding): XCDs sit *on top of* IODs, not beside them. Energy/bit ~0.05 pJ — much better than NV-HBI's 0.2.
- **Coherent across all 8 XCDs**: Infinity Cache acts as the L3-equivalent shared layer.

### 2.1 NUMA topology

A memory access from XCD 0 to HBM controlled by IOD 3:

- XCD 0 → local IOD (XCD 0 sits on IOD 0): ~10 ns.
- IOD 0 → IOD 3 via Infinity Fabric: ~30 ns (depending on path).
- IOD 3 → HBM: ~250 ns.
- **Total: ~290 ns** vs ~260 ns for fully local access.

11% worst-case penalty. Workload must be topology-aware (or accept the loss). ROCm's tensor-parallel runtime does affinity-based block scheduling; for naïve PyTorch code, the difference shows up as ~10–15% slowdown vs NVIDIA on memory-intensive ops.

---

## 3. CDNA Compute Unit (CU)

Count **active** compute units (CUs) before converting a per-CU rate into a package estimate. The [ROCm hardware table](https://rocm.docs.amd.com/en/docs-7.1.1/reference/gpu-arch-specs.html) gives eight compute dies (XCDs) in each example.

| Device | Active CUs per XCD | Active CUs | Matrix cores | Wavefront |
|---|---:|---:|---:|---:|
| [MI300X](https://www.amd.com/en/products/accelerators/instinct/mi300/mi300x.html) | 38 | 304 | 1,216 | 64 lanes |
| [MI355X](https://www.amd.com/en/products/accelerators/instinct/mi350/mi355x.html) | 32 | 256 | 1,024 | 64 lanes |

In both cases the published matrix-core count divided by the active CU count gives four. The instruction types and throughput per CU also changed between these generations. CU count alone does not predict matrix throughput.

### 3.1 The Matrix Core (MFMA)

AMD's tensor-core equivalent. CDNA 3 supports FP16/BF16/INT8/FP8. CDNA 4 adds FP6/FP4/MXFP4.

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TD
    subgraph CU["CDNA-4 Compute Unit"]
        direction TB
        WS[Wavefront scheduling]:::sch
        VRF[VGPR file<br/>512 KiB per CU]:::rf
        SIMD0[SIMD0]:::simd
        SIMD1[SIMD1]:::simd
        SIMD2[SIMD2]:::simd
        SIMD3[SIMD3]:::simd
        MFMA[Matrix cores<br/>MFMA]:::tc
        LDS[LDS 160 KiB]:::lds
        WS --> SIMD0 & SIMD1 & SIMD2 & SIMD3
        WS --> MFMA
        VRF --- SIMD0 & SIMD1 & SIMD2 & SIMD3 & MFMA
        LDS --- MFMA
    end
    classDef sch fill:#fde68a,stroke:#b45309,color:#000
    classDef rf fill:#bae6fd,stroke:#0369a1,color:#000
    classDef simd fill:#bbf7d0,stroke:#15803d,color:#000
    classDef tc fill:#c7d2fe,stroke:#4338ca,color:#000
    classDef lds fill:#fbcfe8,stroke:#9d174d,color:#000
```

### 3.2 MFMA throughput

[AMD’s MI355X table](https://www.amd.com/en/products/accelerators/instinct/mi350/mi355x.html) lists 2.5 PFLOP/s for dense BF16 matrix work, 5 PFLOP/s for dense FP8 and 10.1 PFLOP/s for MXFP4. The separate 10.1 PFLOP/s **FP8** entry assumes structured sparsity. Check both the format and the sparsity column.

At 8 TB/s, a dense FP8 kernel needs about `5,000 / 8 = 625 FLOP/byte` to reach the compute ridge. A kernel doing 400 FLOP/byte has a bandwidth ceiling of `400 × 8 = 3,200 TFLOP/s`. Quoting the sparse ceiling for this dense workload would change the predicted utilization without moving a single byte.

### 3.3 Porting a workgroup

A 256-thread block forms four wavefronts on each chip. Suppose the kernel needs 40 KiB of local data share (LDS) per block. The LDS budget alone permits one such block on a 64 KiB CU and four on a 160 KiB CU. The scheduler may admit fewer once VGPR allocation, workgroup limits and wavefront slots are accounted for.

---

## 4. Memory hierarchy

| Resource | MI300X | MI355X |
|---|---:|---:|
| VGPR file per CU | 512 KiB | 512 KiB |
| LDS per CU | 64 KiB | 160 KiB |
| L2 per XCD | 4 MiB | 4 MiB |
| Last-level cache per package | 256 MiB | 256 MiB |
| HBM | 192 GB | 288 GB |
| HBM peak | 5.3 TB/s | 8 TB/s |

Use the per-CU figures to bound workgroup residency and the package figures for model capacity. LDS on an idle CU cannot enlarge the workgroup allocation on another. [ROCm GPU specifications](https://rocm.docs.amd.com/en/docs-7.1.1/reference/gpu-arch-specs.html)

---

## 5. xGMI vs UALink — the scale-up fabric

### 5.1 xGMI on MI300X / MI355X

- 7 xGMI links per GPU.
- ~64 GB/s/link unidirectional → ~448 GB/s/GPU unidirectional.
- ~128 GB/s/link bidirectional aggregate.
- **8-GPU coherent domain** (one server) — MUCH smaller than NVL72.

This is AMD's structural disadvantage for MoE training: 8-GPU all-to-all bandwidth caps EP capacity. NVIDIA's NVL72 supports 9× more GPUs in the coherent domain.

### 5.2 Helios scale-up fabric

AMD specifies a single-hop, switched Ultra Accelerator Link over Ethernet (UALoE) domain spanning 72 GPUs. The per-GPU 3.6 TB/s figure sums both directions. Traffic across racks uses a separate scale-out path. Measure all-to-all time with the intended rank placement and expert skew before estimating MoE throughput. [AMD CDNA architecture](https://www.amd.com/en/technologies/cdna.html)

---

## 6. ROCm software stack

AMD's CUDA equivalent. Layers:

| Component | NVIDIA equivalent |
|---|---|
| HIP | CUDA Runtime API |
| ROCm Compiler (clang/llvm) | nvcc |
| rocBLAS | cuBLAS |
| MIOpen | cuDNN |
| RCCL | NCCL |
| MIGraphX | TensorRT |
| ROCm-Triton | Triton (forked) |

**HIP** (Heterogeneous Interface for Portability) lets you write code in a CUDA-like language and target both AMD and NVIDIA. Realistically, performance-tuned kernels need per-vendor specialization — `__shfl_sync` semantics differ, MFMA vs wgmma have different tile shapes, etc.

ROCm has caught up dramatically since 2023 (when it was barely usable for production). As of ROCm 7 (2025), most major frameworks (PyTorch, JAX, vLLM, SGLang, TRT-LLM port "ALG-LLM") run on AMD with ~80–95% of equivalent performance.

---

## 7. ROCm Kernel Optimization

This section covers the low-level hardware primitives that kernel authors use on AMD GPUs, and how they compare to NVIDIA equivalents.

### MFMA (Matrix Fused Multiply-Add) Instructions

AMD's equivalent to NVIDIA's MMA/wgmma instructions. MFMA issues a matrix multiply-accumulate operation where the hardware multiplies an M×K matrix by a K×N matrix and accumulates into an M×N result.

- **MFMA instruction shapes**: 16×16×16, 32×32×8, 16×32×16, etc. (M×N×K). The tile shape determines how many VGPRs are consumed for operands and results.
- **CDNA-4 MFMA data types**: BF16, FP16, FP8 (both E4M3 and E5M2), INT8. CDNA-4 also adds FP6 and FP4 support.
- **FP8 MFMA throughput**: 2× the throughput of FP16 MFMA, similar to NVIDIA's FP8 tensor-core behavior. The doubling comes from packing two FP8 values into the same register width as one FP16 value.

Per-CU MFMA throughput (CDNA-4): ~1 TFLOPS BF16, ~2 TFLOPS FP8, ~4 TFLOPS FP4.

### LDS (Local Data Share)

AMD's equivalent to NVIDIA's shared memory (SMEM):

- **Capacity**: 64 KB per CU on CDNA-3, configurable by the kernel.
- **Bank structure**: 32 banks of 4-byte words. Same bank-conflict behavior as NVIDIA SMEM — simultaneous accesses to different addresses in the same bank serialize. The conflict-avoidance strategies (padding, swizzling) are identical in principle.
- **Copy mechanisms**: both synchronous and asynchronous copy from global memory to LDS are supported. The async copy uses a DMA engine that can transfer data without occupying SIMD lanes.

### Key Differences from CUDA

Understanding these differences is essential when porting high-performance kernels from NVIDIA to AMD:

| Feature | AMD (CDNA-3/4) | NVIDIA (Hopper/Blackwell) |
|---|---|---|
| Wavefront / warp size | 64 on MI300X and MI355X | 32 |
| Tensor memory accessor (TMA) | No TMA equivalent; AMD uses async_copy intrinsics but not descriptor-based TMA | TMA hardware unit for async global→shared transfers with descriptor-based addressing |
| Threadblock clusters | No threadblock clusters; cross-CU sharing goes through L2 cache | Threadblock clusters enable cooperative SM groups with distributed shared memory |
| Register file | 512 KiB VGPR file per CU on these two devices | 256 KiB of registers per SM on Hopper |

A port from 32 to 64 lanes changes reduction masks and lane ownership. It does not automatically double the output tile. Check the matrix instruction’s mapping and the registers allocated per wave.

### Kernel Authoring

- **HIP** (Heterogeneous Interface for Portability) is the primary language for AMD kernel development, providing a CUDA-like API. Most CUDA kernel code can be translated to HIP with mechanical substitutions (`__shfl_sync` → `__shfl`, `__syncthreads()` → `__syncthreads()`, `wmma` → `MFMA` intrinsics).
- **rocBLAS / MIOpen**: AMD's equivalents to cuBLAS / cuDNN. Provide optimized BLAS and DNN operations. rocBLAS internally dispatches to architecture-specific MFMA microkernels.
- **Triton-ROCm**: AMD's fork of OpenAI's Triton compiler. Generates HIP/AMDGPU code from high-level tile-based Python DSL. The primary high-level option for kernel authors who want performance without writing inline assembly.

### Performance Tip

MFMA throughput is highest when LDS is used for input staging. The same tiling pattern used in CUDA tensor-core kernels (global → SMEM → registers → tensor core) applies directly: load a tile of A and B into LDS, then issue MFMA instructions consuming from LDS-resident data. This hides global-memory latency and keeps the Matrix Core fed at its peak rate. On CDNA-4, kernels that skip LDS and load directly from global memory into VGPRs before MFMA typically achieve only 60–70% of peak throughput due to bandwidth bottlenecks on the global-memory path.

---

## 8. Helios rack architecture

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TB
    subgraph HELIOS["Helios with MI455X"]
        direction TB
        subgraph GPUS[72 MI455X GPUs]
            G0[GPU 0]:::g
            G1[GPU 1]:::g
            GD[…]:::g
            G71[GPU N-1]:::g
        end
        subgraph SW[UALoE switches]
            S0[UALoE switch 0]:::sw
            S1[UALoE switch 1]:::sw
            SD[…]:::sw
        end
        EPYC[EPYC CPUs<br/>via xGMI-CPU coherent]:::cpu
        HBM[432 GB HBM4 per GPU]:::hbm
        GPUS <--> SW
        GPUS --> HBM
        EPYC <--> GPUS
    end
    classDef g fill:#fde68a,stroke:#b45309,color:#000
    classDef sw fill:#bae6fd,stroke:#0369a1,color:#000
    classDef cpu fill:#bbf7d0,stroke:#15803d,color:#000
    classDef hbm fill:#fbcfe8,stroke:#9d174d,color:#000
```

A 72-GPU MI455X Helios rack contains 72 × 432 GB = 31.104 TB of distributed GPU memory. Summing the 72 local HBM interfaces gives 72 × 23.3 TB/s = 1.678 PB/s theoretical peak. Remote reads must also use the scale-up fabric. [MI455X specifications](https://www.amd.com/en/products/accelerators/instinct/mi400/mi455x.html) · [Helios fabric](https://www.amd.com/en/technologies/cdna.html)

On November 23 AMD described Microsoft running workload validation on the MI455X Helios system. This is a deployment milestone tied to a named customer. [AMD announcement](https://newsroom.amd.com/news/microsoft-running-workload-validation-amd-helios-rackscale-solution/)

---

## 9. End-to-end cause / effect

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TD
    A[8 XCD chiplets] --> B[Yield + cost win vs monolithic]
    A --> C[NUMA penalty 10–15%]
    C --> D[ROCm runtime topology affinity]

    E[3D SoIC bond XCD↔IOD] --> F[~0.05 pJ/bit, lower than NV-HBI]
    F --> G[Energy advantage on intra-chiplet<br/>ops]

    H[Infinity Cache 256 MB] --> I[L3-class shared layer]
    I --> J[Better for transient reductions; L2<br/>is too small on NVIDIA for some<br/>workloads]

    K[xGMI 8-GPU domain] --> L[MoE expert-parallel limited]
    L --> M[Helios + UALink scales to 72]

    N[CDNA-4 FP4 MFMA] --> O[20 PFLOPS FP4 dense per package]
    O --> P[Higher peak than B200; lower than<br/>B300/Rubin]

    Q[ROCm 7 maturity] --> R[Major frameworks within 80–95% of<br/>CUDA perf]
    R --> S[Real production AMD deployments at<br/>scale]
```

---

## 10. Numbers to memorize

| Quantity | Value | Why |
|---|---|---|
| MI300X XCDs | 8 × 38 active CUs = 304 | Chiplet count |
| MI300X IODs | 4 (memory controllers) | I/O die count |
| MI300X HBM | 192 GB HBM3 | spec |
| MI300X BW | 5.3 TB/s | HBM3 peak |
| MI355X CUs | 256 (8 XCDs × 32) | Active units |
| MI355X HBM | 288 GB HBM3e | spec |
| MI355X BW | 8 TB/s | HBM3e peak |
| MI355X BF16 | 2,500 TFLOPS | dense |
| MI355X FP8 | 5,000 TFLOPS | dense |
| MI355X FP4 | 10,100 TFLOPS | MXFP4 |
| MI355X TBP | 1,400 W | spec |
| MI455X HBM | 432 GB HBM4 | product specification |
| MI455X BW | 23.3 TB/s | peak local HBM bandwidth |
| MI455X MXFP4 / MXFP8 | 40.3 / 20.1 PFLOPS | product peak |
| MI450X HBM | 288 GB HBM4 | [November announcement](https://newsroom.amd.com/news/amd-advances-instinct-mi400-series-ai-scientific-computing/) |
| Helios with 72 MI455X GPUs | 31.104 TB HBM4, 1.678 PB/s summed local HBM peak | derived from 72 independent memory systems |
| Wavefront size | 64 (CDNA), 32 (RDNA + CDNA-3+) | SIMD lanes |
| Infinity Cache | 256 MB chip-wide | L3-equivalent |
| xGMI BW per GPU | ~448 GB/s | scale-up |
| xGMI domain | 8 GPUs | one server |
| Helios UALoE per GPU | 3.6 TB/s bidirectional peak | switched scale-up fabric |
| UALink domain | 72 GPUs | matches NVL72 |
| Cross-XCD NUMA penalty | ~10–15% on memory-bound ops | Topology-aware scheduling |

---

## 11. References

- AMD Instinct MI300X / MI350X / MI355X Architecture Briefs.
- ROCm Documentation — ROCm 7 release notes.
- *Hot Chips 2024 / 2025*: AMD MI355X disclosure.
- UALink Consortium 1.0 specification.
- *AMD CDNA-3 Architecture White Paper*.

---

**Up the stack:** [L4 Networking & Interconnects](../L4_Systems_and_Interconnects/00_Index.md), [L7 Distributed Training](../L7_Training_Stack/00_Index.md).
**Down the stack:** [GPU_Architecture](02_GPU_Architecture.md), [Blackwell_Architecture](04_Blackwell_Architecture.md).
