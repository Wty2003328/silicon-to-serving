# GPU Multi-Tenancy — MIG, MPS, Time-Slicing, and Fractional GPUs

> **Position in the stack:** the resource-sharing layer between hardware ([GPU_Architecture](../L3_Microarchitecture/02_GPU_Architecture.md)) and orchestration ([Kubernetes_and_Orchestration](13_Kubernetes_and_Orchestration.md)). Decides how many workloads share one die and what "isolation" actually means.

---

## 0. Why this page exists

A small model at moderate traffic may use only a fraction of a large GPU. Sharing can improve aggregate utilization. The design question is which resources are partitioned, which remain shared, and how interference changes tail latency. This chapter compares MIG, MPS, time-slicing, green contexts, and vGPU.

---

## 1. The sharing spectrum

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TD
    TS[Time-slicing<br/>ctx switch whole GPU]:::soft --> MPS[MPS<br/>spatial co-run,<br/>shared memory paths]:::soft
    MPS --> GC[Green Contexts<br/>SM partition within process]:::mid
    GC --> MIG[MIG<br/>hardware slice:<br/>SMs+L2+HBM+DMA]:::hard
    MIG --> PHYS[Separate GPUs]:::hard
    classDef soft fill:#fde68a,stroke:#b45309,color:#000
    classDef mid fill:#bae6fd,stroke:#0369a1,color:#000
    classDef hard fill:#bbf7d0,stroke:#15803d,color:#000
```

| Mechanism | Granularity | Compute isolation | Memory isolation | BW/L2 isolation | Fault isolation | Use case |
|---|---|---|---|---|---|---|
| **Time-slicing** | whole GPU, alternating | none (serial) | none (oversubscribe → OOM) | n/a | none — one ctx can wedge GPU | dev/test, bursty batch |
| **MPS** | concurrent kernels, % SM hint | soft (`CUDA_MPS_ACTIVE_THREAD_PERCENTAGE`) | none (shared VA space pre-Volta; per-client post-Volta but shared HBM pool) | none | poor — client fatal fault can take peers | many small same-team jobs |
| **Green contexts** (CUDA 12.4+) | SM groups within one process | yes, SM-set partition | same process | shared L2/HBM | same process | latency+batch co-run in one server (e.g., prefill/decode pools) |
| **MIG** | device-specific GPU instance profiles | dedicated SM partitions | dedicated HBM and L2 slices | partitioned memory paths | bounded by device and fault type | tenants needing separate compute and memory resources |
| **vGPU (SR-IOV)** | VM-attached slice | MIG- or time-sliced backed | VM-level | per backing mode | VM-level | VDI, regulated multi-tenant |

A scheduling slot answers who may run. A hardware profile determines which resources a running client owns. Check both when forecasting latency.

---

## 2. MIG mechanics

A GPU instance (GI) receives a hardware partition of compute and memory resources. Compute instances can subdivide a GI while sharing its memory resources. The supported shapes differ by product. [NVIDIA profile tables](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/latest/supported-mig-profiles.html)

| GPU and profile | SM fraction in profile table | Memory fraction | L2 fraction | Maximum instances of this profile |
|---|---:|---:|---:|---:|
| H100 80 GB, `1g.10gb` | 1/7 | 1/8 | 1/8 | 7 |
| H100 80 GB, `3g.40gb` | 3/7 | 4/8 | 4/8 | 2 |
| H100 80 GB, `4g.40gb` | 4/7 | 4/8 | 4/8 | 1 |
| B200 180 GB, `3g.90gb` | 3/7 | 4/8 | 4/8 | 2 |

**Worked placement.** An H100 80 GB tenant requiring 30 GB for weights and 6 GB for KV plus runtime needs 36 GB. Either 40 GB profile has enough nominal capacity. The `3g` and `4g` options differ in compute resources, so measure decode and prefill separately. A second `3g.40gb` tenant fits beside the first `3g.40gb` under a supported placement. Both then use all eight memory slices, even though six of seven compute slices are allocated. A free compute slice alone cannot accommodate another memory-backed tenant.

A dedicated memory path limits interference from other GPU instances. Device-wide power and thermal limits, the host and external links still warrant a co-tenant latency test.

---

## 3. MPS and green contexts

**MPS (Multi-Process Service)** allows kernels from multiple client processes to run concurrently. Volta and newer architectures provide per-client address spaces. `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` limits the active execution resources available to a client. A separate `CUDA_MPS_PINNED_DEVICE_MEM_LIMIT` controls device allocation. With these controls the clients still share memory bandwidth and L2. [NVIDIA MPS controls](https://docs.nvidia.com/deploy/mps/latest/appendix-environment-variables.html)

**Green contexts** (CUDA 12.4+) partition SMs *within* a process into named groups with kernels launched into a specific group. The serving use case: one engine process runs latency-critical decode on a guaranteed SM subset while opportunistic work (prefill backlog, embedding batch, drafting model) consumes the rest — SM-level interference control without MIG's process/memory split. L2/HBM remain shared, so it bounds *compute* interference only.

---

## 4. Kubernetes integration

- A classic device plugin exposes integer resources. The NVIDIA plugin's `mixed` strategy can advertise profiles such as `nvidia.com/mig-3g.40gb`. A configured time-slicing replica represents another scheduling slot on a shared device. [Device plugin guide](https://github.com/NVIDIA/k8s-device-plugin)
- Kubernetes 1.38 made two Dynamic Resource Allocation (DRA) mechanisms stable. **Partitionable devices** describe alternative hardware layouts with conflicts. **Consumable capacity** allows independent claims to share an advertised quantity. The enforcement mechanism depends on the driver and hardware. [Kubernetes 1.38 release](https://kubernetes.io/blog/2026/12/16/kubernetes-v1-38-release/)
- The NVIDIA DRA driver v0.5.1 documented by GPU Operator 26.7 lists `DynamicMIG` and `ConsumableShares` as Alpha features. Inspect the driver and its gates before assuming that an API feature is usable. Follow a claim through the [placement example](13_Kubernetes_and_Orchestration.md#15-dra-in-kubernetes-138). [NVIDIA DRA support](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/26.7/dra-intro-install.html)

---

## 5. Interference — what actually leaks between co-tenants

Measured-scale numbers to reason with (Hopper-class, co-running aggressive neighbor):

| Shared resource | Mechanism | What to measure |
|---|---|---|
| HBM bandwidth | Neighbor streams memory | Achieved bandwidth and decode ITL at matched loads |
| L2 cache | Working-set eviction | Cache hit rate and HBM reads |
| SM occupancy | Concurrent kernels under MPS | Execution time while varying the client cap |
| Power/thermal | shared TDP budget | clocks throttle both — even MIG shares the power envelope |
| PCIe/NVLink | H2D copies, KV offload traffic | TTFT jitter; isolate copy engines (MIG gives dedicated CEs) |
| Host CPU/dispatch | shared driver, IRQ | launch-latency jitter — pin cores per tenant |

**Worked interference estimate.** Suppose a memory-bound decode step reads 2 GB at a sustained 1,000 GB/s, taking 2 ms. If the available bandwidth drops by 20% to 800 GB/s, the same reads take 2.5 ms, a 25% increase. For fixed bytes, transfer time varies with the reciprocal of bandwidth. Include any unoverlapped compute or scheduling time when predicting [inter-token latency](../L3_Microarchitecture/03_Memory_Hierarchy_and_Roofline.md).

---

## 6. Multi-model serving economics

Packing decision for a fleet of models $i$ with demand $\lambda_i$ (tok/s), per-replica throughput $\mu$, memory footprint $m_i$ (weights + KV at target concurrency):

1. **Big models** (≥ 70B class): whole GPUs / TP groups; multi-tenancy = multi-*tenant traffic* on one engine, isolation via scheduler priorities inside the engine (separate running queues per SLO class).
2. **Mid-sized models.** If weights, KV and runtime fit a `2g.20gb` profile, an H100 80 GB supports up to three such instances. Check throughput against the target load.
3. **Small models** (≤ 3B, embedders, rerankers): MPS-pack or in-process multi-model engines (single context hosting many models, e.g., Triton Inference Server ensembles) — isolation sacrificed for density.
4. **Batch/offline** (eval, embedding backfills): time-slice into leftover capacity with preemption, never co-resident with latency SLOs without MIG/green-context fencing.

Compare **cost per completed request meeting its SLO** on the consolidated layout with the same trace replayed on isolated GPUs. Include the capacity needed to cover simultaneous bursts.

---

## 7. Virtualization and confidential computing

- **vGPU / SR-IOV:** the PCIe device exposes virtual functions; a VM gets a slice backed by either time-slicing or MIG. The cloud-provider mechanism for selling fractions with VM-grade boundaries.
- **Confidential computing (Hopper+):** GPU TEE mode — encrypted PCIe traffic (bounce-buffered DMA), attestation of firmware/driver, HBM protected from host inspection. Cost: encrypted-copy overhead on H2D/D2H (single-digit % for compute-bound, more for transfer-heavy). Required by some regulated/multi-party inference deployments; pairs with CPU TEEs (SEV-SNP/TDX).

---

## 8. Numbers to memorize

| Quantity | Value | Why |
|---|---|---|
| H100 80 GB MIG max instances | 7 per GPU | slicing granularity |
| H100 MIG smallest slice | 1g.10gb (~1/7 SMs, 10 GB) | unit of hard isolation |
| MIG reconfig | requires idle GI; minutes | pre-declare node-pool shapes |
| MPS SM control | `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE`, soft | no memory/BW isolation |
| Green contexts | CUDA 12.4+, SM groups in-process | decode/prefill fencing |
| Time-sliced replicas | Multiple scheduling slots | Check physical GPU and sharing mode |
| DRA | Partitionable devices and consumable capacity stable in Kubernetes 1.38 | Check the driver feature gates in §4 |
| Fixed-byte read at 80% of baseline bandwidth | 1.25× transfer time | See §5 |

---

## 9. Worked problems

**Problem 1 — slice plan.** Fleet: model A (8B FP8, 30K tok/s demand), B (13B FP8, 12K tok/s), C (1B embedder, bursty). Per-H100 throughputs: A 25K tok/s full-GPU, scaling ~linearly with compute slice; B 14K; C trivial. Design a 4×H100 layout with target throughputs for A and B.

*Solution.* A needs 30K/25K = 1.2 full-GPU-equivalents; B needs 12/14 ≈ 0.86. Layout: GPU1 = A whole (25K). GPU2 = MIG 4g.40gb→B (≈ 4/7×14 ≈ 8K) + 3g.40gb→A (≈ 3/7×25 ≈ 10.7K, total A ≈ 35.7K ✓ headroom). GPU3 = MIG 3g.40gb→B (≈ 6K; B total 14K ✓) + 2g.20gb→C (isolated bursts) + 1g.10gb canary/spares. GPU4 = unsliced for failover/peaks + offline batch under preemption. Check the resulting tail latencies under simultaneous bursts, since the toy linear scaling model omits shared power and host resources.

**Problem 2 — why p99 broke.** A latency-critical 7B decode (ITL 18 ms p50) shares a GPU via MPS with an embedding batch job. p99 ITL jumps to 31 ms only when the batch runs. Diagnose + fix ladder.

*Solution.* An 18 ms median and a 31 ms p99 measure different percentiles. First collect solo and shared p99 ITL at matched load. Correlate the change with HBM traffic, L2 hit rate and kernel overlap. Lower the embedder’s active-thread limit and repeat. If HBM contention persists, try a separate MIG partition or schedule the jobs at different times.

**Problem 3 — packing ROI.** 20 small models, each needing 6 GB and peaking at 5% of an H100's compute, currently 20 dedicated GPUs. Consolidate with isolation "good enough" for internal tenants.

*Solution.* Memory: 20×6 = 120 GB → 2×H100-80GB by memory (7 per GPU at 10 GB MIG slices = 14 slices max with 1g.10gb… memory-bound). Options: 3 GPUs with 7×1g.10gb slices (21 hard-isolated slots, ~14% compute each ≥ 5% need ✓) → **20 → 3 GPUs (85% saving)** with per-tenant QoS; or 2 GPUs with MPS packing 10 each (memory fits, soft isolation, blast-radius risk). Recommend MIG-3-GPU for prod, MPS-2-GPU for staging.

---

## Cross-references

- Up: [Kubernetes_and_Orchestration](13_Kubernetes_and_Orchestration.md), [Production_Architecture](15_Production_Architecture.md), [Observability_and_Debugging](14_Observability_and_Debugging.md) (interference debugging).
- Down: [GPU_Architecture](../L3_Microarchitecture/02_GPU_Architecture.md) (SM/L2/HBM structure), [Memory_Hierarchy_and_Roofline](../L3_Microarchitecture/03_Memory_Hierarchy_and_Roofline.md) (why decode is BW-bound).
- Siblings: [Batching_and_Scheduling](03_Batching_and_Scheduling.md) (intra-engine sharing), [Agentic_Inference](11_Agentic_Inference.md) (session workloads on shared fleets).
