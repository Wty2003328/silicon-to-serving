# AI Infrastructure — Master Index

> A technical notebook for learning how AI infrastructure works, from silicon to production serving.
> Target roles: LLM inference/serving engineer, GPU kernel/CUDA engineer, distributed training/MLSys engineer.
> Study the mechanism, work through an example, and use measurements to judge when the technique helps.
>
> **66 content pages** organized in 9 layers (L0–L8) plus interview prep. The layers follow a strict bottom-up dependency chain: silicon physics up through inference serving.

---

## Learn serving by walking through the methods

Begin with [what the KV cache stores](L8_Inference_and_Serving/01_KV_Cache.md) and [how prefill and decode share a GPU](L8_Inference_and_Serving/03_Batching_and_Scheduling.md#1-the-two-phases-prefill-vs-decode). Then work through these examples in order.

1. [CacheSched](L8_Inference_and_Serving/03_Batching_and_Scheduling.md#76-routing-a-prefix-across-gpu-and-host-memory-cachesched-sigops-atc-2026) · Pick a worker, compute how much host KV fits in one batch window, then predict the next batch when bandwidth drops.
2. [Speculative sampling](L8_Inference_and_Serving/04_Speculative_Decoding.md#2-vanilla-speculative-decoding) · Derive how a large model can verify guesses while preserving its output distribution.
3. [EAGLE-2](L8_Inference_and_Serving/04_Speculative_Decoding.md#54-eagle-2-dynamic-tree-drafting) and [EAGLE-3](L8_Inference_and_Serving/04_Speculative_Decoding.md#55-eagle-3-multi-layer-feature-fusion) · Rank a draft tree and follow the draft decoder's inputs through a rollout.
4. [DFlash](L8_Inference_and_Serving/04_Speculative_Decoding.md#71-dflash-speculative-decoding) · Trace a parallel draft block through a rejection and use draft and verify times to predict the block-size tradeoff.
5. [TurboQuant](L6_Algorithms_and_Models/06_Modern_Quantization_Frontier.md#101-turboquant-for-kv-cache) · Quantize one key by hand, estimate its dot-product error, and calculate a vLLM cache slot's actual byte count.
6. [DistServe](L8_Inference_and_Serving/10_Disaggregated_Serving_2025.md#12-distserve-placement-for-goodput) · Size prefill and decode pools at a latency target, then place matching pipeline stages to keep KV transfers on local links.

## December 2026 research updates

Reviewed December 27. Each link starts at a method or example. The chapters distinguish results from papers, specifications from vendors, and features available in a particular release. The numerical exercises use their own inputs so you can change one assumption at a time.

| Question to work through | Where to start |
|---|---|
| What did a high-NA lithography experiment actually demonstrate? | [Curved tracks at IEDM](L0_Silicon_and_Process/01_Silicon_For_AI.md#44-curved-metal-tracks-at-iedm-2026) |
| How do pins and signaling rates translate into bandwidth? | [HBM4E production and samples](L1_Packaging_and_Memory/02_HBM_Deep_Dive.md#9-hbm4-and-hbm4e-in-production) · [UCIe 4.0](L1_Packaging_and_Memory/01_Advanced_Packaging.md#71-ucie-universal-chiplet-interconnect-express) |
| When does faster memory help decode, and what changes across a rack? | [Trainium3SR preview](L3_Microarchitecture/08_Cloud_ASICs.md#11-generation-map) · [Atlas 950 and 960E](L3_Microarchitecture/07_Huawei_Ascend.md#6-atlas-950-and-960e) · [Ultra Ethernet](L4_Systems_and_Interconnects/01_Networking_and_Interconnect.md#43-ultra-ethernet-and-packet-spraying) |
| What does a kernel do at an incomplete tile? | [Triton 3.9 boundary case](L5_Kernels_and_Programming/04_Triton_and_Kernels.md#22-walk-the-edge-of-a-matrix) · [CUTLASS 4.9 gated epilogue](L5_Kernels_and_Programming/06_Cutting_Edge_Kernels.md#41-follow-a-gated-epilogue) |
| How much startup work can move out of a request? | [PyTorch 2.16 precompilation](L5_Kernels_and_Programming/07_ML_Compilers.md#25-precompiling-a-serving-path-in-pytorch-216) |
| Which old tokens will a sparse layer read? | [Qwen4’s indexer](L6_Algorithms_and_Models/07_Frontier_Models_2025_2026.md#42-qwen4-sparse-attention) · [NSA’s shared block choice](L8_Inference_and_Serving/06_Long_Context_Engineering.md#52-select-blocks-with-a-shared-kv-head) |
| Which training work can be shared or moved? | [Temporary expert replicas in MoonEP](L7_Training_Stack/01_Parallelism_Strategies.md#45-temporary-expert-replicas-with-moonep) · [Packing rollout trees in AsyncGRPO](L7_Training_Stack/05_Modern_Post_Training.md#91-tree-packing-for-asyncgrpo) |
| When is drafting worth the cost? | [Coda’s host traffic per token](L8_Inference_and_Serving/01_KV_Cache.md#68-coda-and-the-cost-of-one-verification) · [Experts touched during verification](L8_Inference_and_Serving/04_Speculative_Decoding.md#76-how-many-experts-does-verification-touch) · [Fitting a drafter during a request](L8_Inference_and_Serving/04_Speculative_Decoding.md#77-a-drafter-fitted-during-the-request) |
| How does a vision model point at a location? | [Molmo 3’s coarse-to-fine prediction](L8_Inference_and_Serving/07_Multimodal_Inference.md#72-how-molmo-3-points) · [Which implementation supports grounding?](L8_Inference_and_Serving/07_Multimodal_Inference.md#85-which-molmo-3-path-supports-grounding) |
| What does the serving engine actually support? | [Release comparison](L8_Inference_and_Serving/08_Inference_Frameworks.md#release-snapshot-for-2026-12-27) · [vLLM 0.36 mixed caches](L8_Inference_and_Serving/09_vLLM_Internals.md#57-precision-by-layer-type-in-v0360) · [SGLang 1.0.1 layer loops](L8_Inference_and_Serving/08_Inference_Frameworks.md#54-training-free-layer-loops-in-sglang-101) |
| Why can equal prompt traffic require different replica counts? | [Diagnose a prefix miss](L8_Inference_and_Serving/11_Agentic_Inference.md#24-diagnose-a-miss-before-adding-memory) · [Count uncached work](L8_Inference_and_Serving/10_Disaggregated_Serving_2025.md#how-many-prefill-pods-do-we-need) · [Kubernetes 1.38 resource claims](L8_Inference_and_Serving/13_Kubernetes_and_Orchestration.md#15-dra-in-kubernetes-138) |
| Why can the stream pause even when average time per token looks good? | [Find the last unhidden KV copy](L8_Inference_and_Serving/05_Prefill_Decode_Disaggregation.md#11-slo-accounting-with-transfer-overhead) · [Reconstruct a stream with bundled tokens](L8_Inference_and_Serving/14_Observability_and_Debugging.md#14-worked-example-with-bundled-tokens) |

## November 2026 research updates

| Question | Read the evidence |
|---|---|
| Which limits change on Rubin, Helios and the new TPU packages? | [Product specifications and measured training time](L3_Microarchitecture/10_Accelerator_Landscape_2026.md#11-vera-rubin-nvl72-and-measured-training-time) |
| When does a higher-hourly-cost system deliver cheaper useful tokens? | [Cost crossover at matched latency and quality](L3_Microarchitecture/10_Accelerator_Landscape_2026.md#6-cost-per-million-output-tokens-at-a-latency-target) |
| What state must a serving engine retain for current open models? | [DeepSeek-V4-Pro and V4.1-Flash](L6_Algorithms_and_Models/07_Frontier_Models_2025_2026.md#17-compressed-context-in-v4-pro-and-asymmetric-work-in-v41-flash) · [Kimi K3.1 Pro](L6_Algorithms_and_Models/07_Frontier_Models_2025_2026.md#103-hybrid-attention-in-kimi-k3-and-k31-pro) |
| Can collectives overlap training compute? | [Meta HCCL on MTIA 300 at SC26](L7_Training_Stack/02_Collectives_and_NCCL.md#64-offloading-a-collective-on-metas-mtia-300-sc26) |
| Is a host-resident KV block worth fetching? | [CacheSched and DirectKV](L8_Inference_and_Serving/03_Batching_and_Scheduling.md#76-routing-a-prefix-across-gpu-and-host-memory-cachesched-sigops-atc-2026) |
| How quickly does a multi-turn agent progress under load? | [MLPerf Endpoints v1.0](L8_Inference_and_Serving/11_Agentic_Inference.md#61-measuring-an-agentic-endpoint-mlperf-endpoints-v10) |

## How to Use This Notebook

Use the reading paths to learn a stack in order or jump to a chapter when investigating a specific mechanism. Chapters link to prerequisites, worked problems, and production tradeoffs where available.

Three layers of preparation are interwoven:

1. **Mechanism layer** — what the system actually does at the hardware/algorithm level. Proofs, diagrams, arithmetic.
2. **Engineering layer** — why production systems make the tradeoffs they do. Capacity math, SLAs, failure modes.
3. **Interview layer** — how to articulate the above under time pressure. Sample Q&A, system design walkthroughs.

---

## L0 — Silicon and Process

1. [Silicon For AI](L0_Silicon_and_Process/01_Silicon_For_AI.md) — CMOS scaling, FinFET/GAA transistors, process nodes (N5/N3/N2), SRAM/Logic scaling divergence, dark silicon, voltage-frequency tradeoffs, defect density, wafer economics, Rubin-era 3NP process outlook.

## L1 — Packaging and Memory

2. [Advanced Packaging](L1_Packaging_and_Memory/01_Advanced_Packaging.md) — 2.5D (CoWoS), 3D stacking, chiplet interconnects (UCIe), co-packaged optics, glass substrates, reticle limits, TSV density, thermal budgets, interposer routing.
3. [HBM Deep Dive](L1_Packaging_and_Memory/02_HBM_Deep_Dive.md) — HBM3/HBM3E/HBM4 architecture, channel organization, bandwidth math, stack height, thermal limits, co-packaged vs discrete, emerging on-chip memory alternatives.

## L2 — Digital Design for AI

4. [On-Chip Memory Hardware](L2_Digital_Design_for_AI/01_On_Chip_Memory_Hardware.md) — SRAM cell design, register files, TMEM (Blackwell), scratchpad vs cache, area/energy per bit, bank conflict hardware, emerging on-chip memory.
5. [FP Unit Design](L2_Digital_Design_for_AI/02_FP_Unit_Design.md) — from CLA/CRA to implementation-ready FP hardware: internal widths/binary points, registered add/multiply/FMA pipelines, signed-tail and rounding logic, tensor accumulation choices, divider/root FSMDs, conversions/SFUs, multi-format/MX segmentation, execution-port integration, physical design, and verification.
6. [Systolic Arrays and Dataflow](L2_Digital_Design_for_AI/03_Systolic_Arrays_and_Dataflow.md) — weight-stationary / output-stationary / row-stationary dataflow, tiling, mapping convolutions and matmuls, throughput modeling.
7. [Digital Design For AI](L2_Digital_Design_for_AI/04_Digital_Design_For_AI.md) — RTL for accelerators, dataflow vs von Neumann, control-flow design, clock gating, power domains, FPGA AI acceleration patterns.

## L3 — Microarchitecture

8. [ISA and Execution Model](L3_Microarchitecture/01_ISA_and_Execution_Model.md) — PTX/SASS, warp scheduling, instruction pipeline, latency/throughput tables, divergence, SIMT vs VLIW vs spatial dataflow.
9. [GPU Architecture](L3_Microarchitecture/02_GPU_Architecture.md) — complete host/front-end/GPC/SM/NoC/L2/GMMU/memory-controller/HBM hierarchy; precise CUDA kernel/grid/block/cluster/warp/thread and memory mapping; SM internals, tensor cores, Hopper/Blackwell specifics, and Threadblock Clusters / DSMEM.
10. [Memory Hierarchy and Roofline](L3_Microarchitecture/03_Memory_Hierarchy_and_Roofline.md) — HBM, SRAM, registers, TMEM, arithmetic intensity, the roofline model, ridge-point math, multi-chip roofline comparisons.
11. [Blackwell Architecture](L3_Microarchitecture/04_Blackwell_Architecture.md) — B100/B200/B300, NVLink 5, tensor memory, FP4 hardware and the transition to Rubin NVL72.
12. [AMD Instinct](L3_Microarchitecture/05_AMD_Instinct.md) — CDNA 3/4/Next, MI300/MI350/MI400 "Altair" (432 GB HBM4, TSMC N2), Helios rack architecture, UALink, Infinity Fabric, ROCm 7 compute model, ROCm kernel optimization.
13. [Google TPU](L3_Microarchitecture/06_Google_TPU.md) — TPU v4/v5p/v5e/v6e Trillium/v7 Ironwood, TPU 8t/8i split (Apr 2026: training vs inference silicon, 384 MB SRAM on 8i), MXU systolic array, bfloat16, ICI 3D torus, pod-scale architecture (9,216-chip Ironwood, 9,600-chip 8t superpod).
14. [Huawei Ascend](L3_Microarchitecture/07_Huawei_Ascend.md) — Ascend 910C, CloudMatrix384, UnifiedBus, CANN and Atlas supernodes.
15. [Cloud ASICs](L3_Microarchitecture/08_Cloud_ASICs.md) — AWS Trainium and Trainium3SR, Azure Maia, Meta MTIA and Intel Gaudi.
16. [Specialty Accelerators](L3_Microarchitecture/09_Specialty_Accelerators.md) — Cerebras WSE-3 (IPO May 2026), Groq LPU and LPX, Tenstorrent Blackhole, edge AI accelerators, FPGA AI acceleration, RAS for AI accelerators.
17. [Accelerator Landscape 2026](L3_Microarchitecture/10_Accelerator_Landscape_2026.md) — comparative survey of 12+ vendor families, Rubin NVL72 and MLPerf Training v6.1, MI455X Altair, TPU 8tx/8i Max, Groq 3 LPX, performance/TCO benchmarks, roofline ridge-point comparison, roadmap outlook.

## L4 — Systems and Interconnects

18. [Networking and Interconnect](L4_Systems_and_Interconnects/01_Networking_and_Interconnect.md) — SerDes physics, PCIe/CXL 3.1/NVLink/UALink/Fabric protocols, IB XDR (800 Gbps), fat-tree/dragonfly/torus topologies, DCQCN, GPUDirect RDMA.
19. [Rack-Scale Design](L4_Systems_and_Interconnects/02_Rack_Scale_Design.md) — NVL72, Helios and TPU pod architectures, 48V power distribution, liquid cooling math, mechanical constraints, NVIDIA-Marvell NVLink Fusion, Spectrum-X MRC.
20. [Storage and Model Loading](L4_Systems_and_Interconnects/03_Storage_and_Model_Loading.md) — Safetensors/pickle/GGUF formats, GDS, checkpoint I/O math, async checkpointing, KV cache offload tiers.

## L5 — Kernels and Programming

21. [CUDA Programming](L5_Kernels_and_Programming/01_CUDA_Programming.md) — thread/block/warp hierarchy, memory model, streams, synchronization, Hopper Threadblock Clusters, DSMEM, end-to-end examples.
22. [CUDA Optimization](L5_Kernels_and_Programming/02_CUDA_Optimization.md) — the generic optimization ladder: coalescing, shared-memory tiling, bank conflicts, occupancy, vectorization/ILP, launch overhead, Nsight profiling, reduction case study.
23. [Tensor Core Programming](L5_Kernels_and_Programming/03_Tensor_Core_Programming.md) — WMMA, Hopper WGMMA and Blackwell tcgen05 MMA, FP8 tensor-core programming, 2:4 structured sparsity, TMEM (Blackwell), cp.async/TMA, mbarrier, double buffering, warp specialization, cluster optimizations.
24. [Triton and Kernels](L5_Kernels_and_Programming/04_Triton_and_Kernels.md) — Triton 3.9, masked loads, tensor descriptors, autotuning and matmul.
25. [FlashAttention Deep Dive](L5_Kernels_and_Programming/05_FlashAttention_Deep_Dive.md) — v1/v2/v3/v4 algorithm walkthrough with tile math and pseudocode; FlashAttention-4 beta for Blackwell and MLA.
26. [Cutting-Edge Kernels](L5_Kernels_and_Programming/06_Cutting_Edge_Kernels.md) — CUTLASS 4.9, CuTe DSL, FlashInfer, DeepEP and Liger Kernel.
27. [ML Compilers](L5_Kernels_and_Programming/07_ML_Compilers.md) — PyTorch 2.16 precompilation, guards, graph breaks, CUDA Graphs, XLA and MLIR.

## L6 — Algorithms and Models

28. [Transformer Internals](L6_Algorithms_and_Models/01_Transformer_Internals.md) — the full forward pass, positional encodings (RoPE, ALiBi), normalization, parameter counts, JAX shard_map for distributed transforms.
29. [Attention Mechanisms](L6_Algorithms_and_Models/02_Attention_Mechanisms.md) — scaled dot-product, MHA/MQA/GQA/MLA, online softmax derivation, KV cache formulas.
30. [Modern MoE](L6_Algorithms_and_Models/03_Modern_MoE.md) — DeepSeekMoE, fine-grained / shared experts, aux-loss-free balancing, top-k routing, expert choice routing, DeepEP, MoE quantization, MoE inference optimizations.
31. [State Space Models and Hybrids](L6_Algorithms_and_Models/04_State_Space_Models_and_Hybrids.md) — Mamba-2, RWKV-7, Jamba, Zamba, hybrid SSM-Transformer stacks; serving engineering.
32. [Quantization](L6_Algorithms_and_Models/05_Quantization.md) — FP16/BF16/FP8/FP4/INT8/INT4, GPTQ, AWQ, SmoothQuant, KV cache quantization, error bounds.
33. [Modern Quantization Frontier](L6_Algorithms_and_Models/06_Modern_Quantization_Frontier.md) — MXFP4, NVFP4, NVFP4 KV cache, FP6, FP4 inference and training, TurboQuant vector quantization, online MXFP8, SpinQuant, ARCQuant and 2FP4, Transformer Engine v2.
34. [Frontier Models 2025–2026](L6_Algorithms_and_Models/07_Frontier_Models_2025_2026.md) — DeepSeek, Qwen4, Kimi and other open checkpoints, with separate coverage of disclosed product behavior.

## L7 — Training Stack

35. [Parallelism Strategies](L7_Training_Stack/01_Parallelism_Strategies.md) — DP, TP, PP, EP, CP, SP, hybrid layouts, MoonEP temporary replicas and communication volume.
36. [Collectives and NCCL](L7_Training_Stack/02_Collectives_and_NCCL.md) — AllReduce algorithms (ring, tree, recursive halving-doubling), NCCL internals, SHARP, bandwidth modeling.
37. [Distributed Training](L7_Training_Stack/03_Distributed_Training.md) — FSDP2, ZeRO, checkpointing, fault tolerance, elasticity and MoE training.
38. [Training Optimization](L7_Training_Stack/04_Training_Optimization.md) — mixed precision (AMP), activation checkpointing, gradient accumulation, Transformer Engine, GRPO production deployment, synthetic data distillation.
39. [Modern Post-Training](L7_Training_Stack/05_Modern_Post_Training.md) — Preference optimization, GRPO, AsyncGRPO tree packing and distillation.
40. [Reasoning Models](L7_Training_Stack/06_Reasoning_Models.md) — Reasoning budgets, long outputs, reinforcement learning and inference-time scaling.

## L8 — Inference and Serving

41. [KV Cache](L8_Inference_and_Serving/01_KV_Cache.md) — PagedAttention, prefix caching, byte accounting, offload and Coda.
42. [Modern KV Compression](L8_Inference_and_Serving/02_Modern_KV_Compression.md) — StreamingLLM, H2O, KIVI, SnapKV, Quest, MLA, NVFP4 KV cache.
43. [Batching and Scheduling](L8_Inference_and_Serving/03_Batching_and_Scheduling.md) — continuous batching, chunked prefill, admission control, preemption.
44. [Speculative Decoding](L8_Inference_and_Serving/04_Speculative_Decoding.md) — Exact verification, Medusa, EAGLE, DFlash, suffix drafting, MoE verification and JIT-SD.
45. [Prefill-Decode Disaggregation](L8_Inference_and_Serving/05_Prefill_Decode_Disaggregation.md) — motivation, architecture, transfer mechanics, NIXL transport, attention-FFN disaggregation, real benchmarks.
46. [Long Context Engineering](L8_Inference_and_Serving/06_Long_Context_Engineering.md) — YaRN, LongRoPE, iRoPE, NSA, MoBA, ring attention and full versus local cache accounting.
47. [Multimodal Inference](L8_Inference_and_Serving/07_Multimodal_Inference.md) — Qwen2-VL patches, Janus-Pro, Molmo 3, audio, video and encoder scheduling.
48. [Inference Frameworks](L8_Inference_and_Serving/08_Inference_Frameworks.md) — vLLM 0.36, SGLang 1.0.1, TensorRT-LLM 1.3, NVIDIA Dynamo 1.8 and llm-d 1.1.
49. [vLLM Internals](L8_Inference_and_Serving/09_vLLM_Internals.md) — Engine scheduling, block management, prefix caching, TurboQuant and per-layer KV precision.
50. [Disaggregated Serving 2025](L8_Inference_and_Serving/10_Disaggregated_Serving_2025.md) — DistServe, Mooncake, Dynamo, llm-d, transfer layouts and sizing by uncached work.
51. [Agentic Inference](L8_Inference_and_Serving/11_Agentic_Inference.md) — Tool calls, cache miss diagnosis, routing, structured output and task-level latency.
52. [GPU Multi-Tenancy](L8_Inference_and_Serving/12_GPU_Multitenancy.md) — MIG, MPS, time slicing, isolation, interference and model packing.
53. [Kubernetes and Orchestration](L8_Inference_and_Serving/13_Kubernetes_and_Orchestration.md) — Kubernetes 1.38 DRA, device plugins, topology-aware scheduling and autoscaling.
54. [Observability and Debugging](L8_Inference_and_Serving/14_Observability_and_Debugging.md) — TTFT, TPOT, bundled output events, Prometheus metrics, DCGM and Nsight.
55. [Production Architecture](L8_Inference_and_Serving/15_Production_Architecture.md) — reference stack, capacity planning, cost modeling, failure modes.

## Interview Prep

Per-layer Q&A consolidated out of the L0–L8 topic pages above (worked interview problems + snap answers, moved here to keep topic pages focused on concepts), followed by cross-cutting interview material:

56. [L0 Questions](interview_prep/01_L0_Silicon_and_Process_Questions.md) — silicon physics, process nodes, yield, packaging preview.
57. [L1 Questions](interview_prep/02_L1_Packaging_and_Memory_Questions.md) — advanced packaging, HBM.
58. [L2 Questions](interview_prep/03_L2_Digital_Design_for_AI_Questions.md) — pipelining/CDC, FP units, on-chip memory, systolic arrays.
59. [L3 Questions](interview_prep/04_L3_Microarchitecture_Questions.md) — GPU/TPU/ASIC microarchitecture (AMD, NVIDIA, Google, cloud ASICs, ISA models, roofline, specialty accelerators).
60. [L4 Questions](interview_prep/05_L4_Systems_and_Interconnects_Questions.md) — networking/interconnect, rack-scale design, storage and model loading.
61. [L5 Questions](interview_prep/06_L5_Kernels_and_Programming_Questions.md) — CUDA programming/optimization, cutting-edge kernels, FlashAttention, ML compilers, Triton.
62. [L6 Questions](interview_prep/07_L6_Algorithms_and_Models_Questions.md) — transformer internals.
63. [L8 Questions](interview_prep/08_L8_Inference_and_Serving_Questions.md) — batching/scheduling, multi-tenancy, inference frameworks, disaggregation, production architecture.
64. [Common Interview Questions](interview_prep/09_Common_Interview_Questions.md) — conceptual Q&A across all topics, updated for 2026 frontier models and hardware.
65. [System Design Interview](interview_prep/10_System_Design_Interview.md) — design ChatGPT, multi-tenant inference, training cluster, RAG, agent orchestrator, eval harness.
66. [Coding Patterns](interview_prep/11_Coding_Patterns.md) — CUDA kernel patterns, parallel reduction, scheduler algorithms, numerical algorithms, systems C++, BitNet kernel patterns.

---

## Cross-Cutting Themes

Start with a concrete workload. Suppose a 70B GQA model serves 4,096-token prompts. Compare two proposals, quantizing its KV cache and splitting prefill from decode.

1. **Count the stored state.** With 80 layers, eight KV heads, head width 128 and two-byte elements, one request needs 1.25 GiB before padding. [Calculate the block budget](L8_Inference_and_Serving/01_KV_Cache.md#problem-3-pagedattention-block-budget).
2. **Find the limiting resource.** Halving KV payload helps capacity. A small decode batch may still spend most of its time reading weights. [Work through batch size and bandwidth](L8_Inference_and_Serving/03_Batching_and_Scheduling.md#13-numerical-example-with-a-sharded-70b-model).
3. **Price the handoff.** Moving 1.25 GiB at 50 GB/s takes 26.84 ms before overlap. Identify the link, the time the final layer becomes available and which worker returns token one. [Trace the handoff](L8_Inference_and_Serving/05_Prefill_Decode_Disaggregation.md#11-slo-accounting-with-transfer-overhead).
4. **Test both changes independently.** Replay the same arrivals and outputs, then compare quality, time to first token, streaming gaps and requests meeting both latency targets per GPU. [DistServe’s placement search](L8_Inference_and_Serving/10_Disaggregated_Serving_2025.md#12-distserve-placement-for-goodput) shows why maximum throughput alone cannot decide.

---

## Suggested Reading Order

**For a 2-week interview sprint:**

Week 1 (mechanism): GPU_Architecture → Memory_Hierarchy → Transformer_Internals → Attention_Mechanisms → KV_Cache → Batching_and_Scheduling → Parallelism_Strategies.

Week 2 (production + interview): Prefill_Decode_Disaggregation → Quantization → vLLM_Internals → Kubernetes_and_Orchestration → Observability → System_Design_Interview → Common_Interview_Questions.

**For a CUDA/kernel-engineer interview:**

CUDA_Programming → CUDA_Optimization → Tensor_Core_Programming → Triton_and_Kernels → FlashAttention_Deep_Dive → Attention_Mechanisms → Cutting_Edge_Kernels → Coding_Patterns.

**For a distributed-training interview:**

GPU_Architecture → Networking_and_Interconnect → Parallelism_Strategies → Collectives_and_NCCL → Distributed_Training → Training_Optimization → System_Design_Interview.

**For a frontier-only crash course (~one weekend):**

Frontier_Models_2025_2026 → Modern_MoE → Reasoning_Models → Long_Context_Engineering → Modern_KV_Compression → Disaggregated_Serving_2025 → Blackwell_Architecture → Modern_Quantization_Frontier → Modern_Post_Training → Cutting_Edge_Kernels → State_Space_Models_and_Hybrids → Multimodal_Inference.

**For 2026 LLM-inference engineer interviews specifically:**

Skim L3–L8 for fluency; deep-read: Frontier_Models_2025_2026, Reasoning_Models, Disaggregated_Serving_2025, Modern_KV_Compression, Modern_Quantization_Frontier, vLLM_Internals. Plus System_Design_Interview.

**For 2026 GPU-kernel engineer interviews specifically:**

CUDA_Programming → CUDA_Optimization → Tensor_Core_Programming → FlashAttention_Deep_Dive → Blackwell_Architecture → Modern_Quantization_Frontier → Cutting_Edge_Kernels → Coding_Patterns.

---

## Reference numbers and assumptions

Check the device variant, precision and direction before using a peak rate. For cache sizes, KiB and GiB are binary units. GB/s and TB/s below are decimal.

| Quantity | Value | Why it matters |
|---|---|---|
| H100 SXM HBM bandwidth | 3.35 TB/s | Decode bottleneck |
| H100 FP16 tensor TFLOPS | ~990 | Prefill ceiling |
| H100 FP8 tensor TFLOPS | ~1980 | Post-quant prefill |
| B200 exposed SMs | 148 per GPU | [NVIDIA comparison table](https://developer.nvidia.com/blog/scaling-autonomous-ai-agents-and-workloads-with-nvidia-dgx-spark/) |
| B200 HBM bandwidth | 8 TB/s | Next-gen decode |
| DGX B200 HBM capacity | 180 GB per GPU | eight GPUs provide [1,440 GB total](https://docs.nvidia.com/dgx/dgxb200-user-guide/introduction-to-dgxb200.html) |
| B200 FP8 tensor TFLOPS | ~4500 | Blackwell prefill ceiling |
| B200 FP4 tensor TFLOPS | ~9000 | NVFP4 production target |
| DGX B300 HBM | 8 × 288 GB = 2,304 GB | [System capacity](https://docs.nvidia.com/dgx/dgxb300-user-guide/introduction-to-dgxb300.html) before reservations |
| Rubin GPU in Vera Rubin NVL72 | 288 GB HBM4, 19.2 TB/s, up to 50 PFLOPS sparse NVFP4 inference | [NVIDIA product table](https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/) |
| MI455X and MI450X | 432 GB and 288 GB HBM4 respectively, both 23.3 TB/s | 72-GPU Helios rack |
| TPU v7 Ironwood | 192 GB HBM3e, 7.37 TB/s, 4614 FP8 TFLOPS, 9216-chip pod | Google production |
| TPU 8t, 8i, 8tx and 8i Max | 8tx reuses 8t silicon, 8i Max pairs two 8i chips | announced system configurations |
| NVIDIA Groq 3 LPX | 128 GB aggregate SRAM per 256-LPU rack | feed-forward or MoE work during split decode |
| NVLink 5 per-GPU | 1.8 TB/s bidirectional | Intra-node collectives |
| NVLink 6 per Rubin GPU | 3 TB/s bidirectional | 72 × 3 = 216 TB/s summed across GPUs |
| Vera Rubin NVL72 | 72 GPUs in one NVLink domain | scale-out links connect separate standard racks |
| GB200 NVL72 GPU memory | 13.4 TB HBM3e | [NVIDIA rack specification](https://www.nvidia.com/en-us/data-center/gb200-nvl72/) |
| InfiniBand NDR | 400 Gbps (50 GB/s) | Inter-node |
| InfiniBand XDR | 800 Gbps (100 GB/s) | Quantum-X800 era |
| PCIe Gen5 x16 | 64 GB/s | Host ↔ GPU |
| NVLink-C2C (Grace-Hopper/Blackwell) | 900 GB/s | CPU↔GPU in superchip |
| H100 ridge point (FP16) | ~295 ops/byte | Roofline inflection |
| Llama-3-70B KV per token (FP16, GQA) | 320 KiB | 2 × 80 × 8 × 128 × 2 |
| Llama-3-70B weights (FP16 / FP8 / INT4 / FP4) | 140 / 70 / 35 / 35 GB | Quant options |
| DeepSeek-V3 MLA payload | 70,272 B/token at two bytes per element | 61 layers, before overhead |
| DeepSeek-V4-Pro active / total params | 49B / 1.6T | compute and weight residency scale differently |
| Llama-4 Maverick active / total | 17B / 400B | Top-1 routing |
| Llama-4 Scout context window | 10M tokens | Extreme context target |
| Qwen4 QSA block | 4 positions | 512 completed blocks cover up to 2,048 positions plus the accessible tail |
| Kimi K3.1 Pro attention layers | 69 KDA + 24 gated DSA | account for recurrent state and token-indexed state separately |
| Transfer time before overlap | 26.84 ms for 1.25 GiB | Assumed 50 GB/s effective one way |
| Average TPOT in the bundled example | 18 ms | Five token intervals across 90 ms |
| Cerebras WSE-3 die area | 46,225 mm² (full wafer) | Wafer-scale compute |
| V3 compressed payload for 131,072 tokens | 8.578125 GiB | 70,272 bytes per token, no extra buffers |

---

*Time-sensitive material reviewed December 27, 2026. See the [December exercises](#december-2026-research-updates) for the scope and sources.*
