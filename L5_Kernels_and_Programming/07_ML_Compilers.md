# ML Compilers — torch.compile, XLA, MLIR, and the Codegen Stack

> **Position in the stack:** sits between hand-written kernels ([Triton_and_Kernels](04_Triton_and_Kernels.md), [CUDA_Optimization](02_CUDA_Optimization.md)) and the frameworks that run models ([vLLM_Internals](../L8_Inference_and_Serving/09_vLLM_Internals.md), [Distributed_Training](../L7_Training_Stack/03_Distributed_Training.md)). Hand-written kernels set the performance ceiling; compilers decide how close the other 95% of the model gets to it.

---

## 0. Why this page exists

Every other L5 page is about writing one kernel well. But a transformer forward pass is thousands of ops, and nobody hand-writes them all. The ML compiler is the machinery that takes framework-level code (PyTorch/JAX) and emits fused, scheduled, autotuned device code — automatically. Interviews for inference and training-systems roles now routinely probe: *What does `torch.compile` actually do? Why do CUDA graphs matter for decode? What's a graph break and why does it kill performance? Why does TPU not need Triton?* This page gives the mechanism: the IR pipeline, the fusion math, the guard system, and where compilers still lose to humans.

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TD
    subgraph FE[Frontends]
        PT[PyTorch eager]:::fe
        JX[JAX]:::fe
    end
    subgraph IR[Graph IRs]
        FX[FX Graph<br/>torch IR]:::ir
        HLO[StableHLO]:::ir
        MLIRD[MLIR dialects<br/>linalg / triton]:::ir
    end
    subgraph BE[Backends]
        IND[TorchInductor]:::be
        XLA[XLA]:::be
        TRT[TensorRT-LLM]:::be
        IREE[IREE / TVM]:::be
    end
    subgraph TGT[Device code]
        TRI[Triton → PTX]:::tgt
        LLVM[LLVM → SASS/CPU]:::tgt
        TPUASM[TPU ISA]:::tgt
    end
    PT -->|Dynamo traces| FX --> IND --> TRI
    JX -->|jit traces| HLO --> XLA --> TPUASM
    FX -.->|torch-mlir| MLIRD --> IREE --> LLVM
    HLO --> IREE
    IND -.->|C++/OpenMP| LLVM
    classDef fe fill:#bae6fd,stroke:#0369a1,color:#000
    classDef ir fill:#fde68a,stroke:#b45309,color:#000
    classDef be fill:#bbf7d0,stroke:#15803d,color:#000
    classDef tgt fill:#fbcfe8,stroke:#9d174d,color:#000
```

---

## 1. Why compile at all — the three overheads

Eager-mode PyTorch pays three taxes that compilation removes:

| Tax | Mechanism | Magnitude |
|---|---|---|
| **Kernel launch overhead** | each op = 1+ CUDA kernel launch; CPU must dispatch | ~2–5 µs per launch; a 7B decode step has ~500+ ops → 1–2.5 ms of pure launch time vs ~10 ms compute |
| **Memory round-trips** | each unfused op reads inputs from HBM and writes outputs back | elementwise chain of $k$ ops moves $(k{+}1)\times$ tensor bytes instead of $2\times$ |
| **Python/dispatcher overhead** | dtype promotion, device dispatch, autograd bookkeeping per op | ~1–3 µs per op on host; stalls GPU when CPU-bound |

The fusion payoff is pure roofline math (see [Memory_Hierarchy_and_Roofline](../L3_Microarchitecture/03_Memory_Hierarchy_and_Roofline.md)). For a chain of $k$ elementwise ops on a tensor of $N$ bytes:

$$
\text{Traffic}_{\text{unfused}} = 2kN \qquad \text{Traffic}_{\text{fused}} = 2N \qquad \text{Speedup} \approx k
$$

Memory-bound ops are *linear* in traffic, so fusing a `mul + add + gelu + dropout` chain is a ~4× win on those ops. This is why Inductor's #1 job is not clever codegen — it is **fusion grouping**.

**When compilation matters most:** small-batch decode (launch-bound), elementwise-heavy epilogues (norm/activation/residual), and anything CPU-dispatch-bound. When it matters least: large dense GEMMs already running cuBLAS/CUTLASS at 80%+ of peak — the compiler just calls the library.

---

## 2. torch.compile — the three-stage pipeline

The standard Inductor path through `torch.compile(model)` involves three systems. The deployment example below uses PyTorch 2.16.

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TB
    SRC[Python bytecode<br/>of forward]:::fe
    DYN[TorchDynamo<br/>CPython frame hook PEP 523<br/>symbolically evaluates bytecode]:::be
    GRD[Guards<br/>shape/dtype/id checks]:::ir
    FXG[FX Graph<br/>torch ops, flat, functional]:::ir
    AOT[AOTAutograd<br/>traces joint fwd+bwd<br/>decomposes to ATen/prims]:::be
    FWD[fwd graph]:::ir
    BWD[bwd graph]:::ir
    IND[TorchInductor<br/>define-by-run loop-level IR<br/>fusion, tiling, scheduling]:::be
    TRI[Triton kernels GPU<br/>C++/OpenMP CPU]:::tgt
    CG[Optional: CUDA Graph capture<br/>mode=reduce-overhead]:::tgt
    SRC --> DYN --> FXG --> AOT --> FWD --> IND
    AOT --> BWD --> IND
    DYN --> GRD
    IND --> TRI --> CG
    classDef fe fill:#bae6fd,stroke:#0369a1,color:#000
    classDef ir fill:#fde68a,stroke:#b45309,color:#000
    classDef be fill:#bbf7d0,stroke:#15803d,color:#000
    classDef tgt fill:#fbcfe8,stroke:#9d174d,color:#000
```

### 2.1 TorchDynamo — graph capture without tracing pain

Dynamo hooks CPython frame evaluation (PEP 523) and **symbolically interprets the bytecode** of `forward()`. Tensor ops are recorded into an FX graph; non-tensor Python (ints, control flow on constants) is evaluated normally. This is the key difference from older approaches:

| Approach | Mechanism | Failure mode |
|---|---|---|
| `torch.jit.trace` | run once, record ops | silently bakes in control flow taken on the example input |
| `torch.jit.script` (TorchScript) | parse Python AST into its own language | supports a Python subset; rewrite-your-model hell |
| **Dynamo** | bytecode interception + guards | falls back to eager *per-fragment* (graph break) — never wrong, sometimes slow |
| `jax.jit` | tracing with abstract values | pure-functional requirement; control flow must use `lax.cond/scan` |

**Guards.** Each captured path records assumptions about inputs, model state and the Python environment. Dynamo can reuse a compiled variant if its guards pass. A miss across all cached variants can trigger a new compilation. Trace the cause with `TORCH_LOGS=recompiles`. [Dynamo core concepts](https://docs.pytorch.org/docs/2.16/user_guide/torch_compiler/compile/programming_model.dynamo_core_concepts.html)

**Graph breaks.** When Dynamo hits something it cannot trace (a `print`, `.item()` data-dependent branch, an unsupported C extension, dynamic list mutation), it splits: compiles the fragment before the break, runs the offending op in eager, resumes capture after. Each break costs you fusion opportunities across the boundary and re-entry overhead. Debug with `torch._dynamo.explain(model)(input)` or `TORCH_LOGS=graph_breaks`. `fullgraph=True` turns breaks into hard errors — what vLLM and serious deployments use.

### 2.2 AOTAutograd — getting the backward for free

Inductor optimizes *graphs*, but autograd is define-by-run. AOTAutograd traces the **joint forward+backward** graph ahead of time (using FakeTensors — metadata-only tensors that never allocate), partitions it into separate fwd/bwd graphs, and chooses a **rematerialization split**: which intermediates to save for backward vs recompute (min-cut algorithm balancing memory vs FLOPs — the same activation-checkpointing tradeoff from [Training_Optimization](../L7_Training_Stack/04_Training_Optimization.md), made automatic). It also decomposes ~2000 ATen ops into a ~250-op core set (`prims`) so backends implement a small surface.

### 2.3 TorchInductor — the actual code generator

Inductor lowers the ATen graph into a **define-by-run loop-level IR** (each op = a Python function describing its loop nest), then:

1. **Buffer/scheduling pass** — builds a DAG of buffers, decides inlining vs materialization.
2. **Fusion** — greedy fusion of (a) pointwise→pointwise, (b) pointwise→reduction epilogues, (c) reduction→pointwise prologues, subject to: same iteration space (after broadcast resolution), no fusion across graph outputs needed elsewhere, register/SMEM budget heuristics.
3. **Tiling + codegen** — emits **Triton** for GPU (one kernel per fused group), C++/OpenMP for CPU. Matmuls/convs: either call cuBLAS/cuDNN, or with `mode="max-autotune"` generate Triton matmul candidates and benchmark against the library, picking the winner (cached on disk; shareable via remote/Mega-cache in large fleets).
4. **Wrapper codegen** — Python (or C++ with `cpp_wrapper`) that allocates buffers and launches kernels in order; memory planning reuses buffers whose lifetimes don't overlap.

**Compile modes:**

| Mode | What it adds | Use |
|---|---|---|
| `default` | fusion + codegen | training steps, big shapes |
| `reduce-overhead` | + CUDA Graph capture of the whole compiled region | small-batch inference/decode |
| `max-autotune` | + Triton GEMM autotuning, coordinate-descent tile search | steady-state serving, long-lived jobs |

### 2.4 Dynamic shapes

With default automatic dynamic shapes, a changed dimension can trigger recompilation with a more general symbolic shape. The program can still specialize on branches, such as a decode path for a single token. Count actual guard failures in a trace before predicting the number of variants. [PyTorch 2.16 compile options](https://docs.pytorch.org/docs/2.16/generated/torch.compile.html)

### 2.5 Precompiling a serving path in PyTorch 2.16

A new replica can spend its first requests compiling graphs or tuning kernels. In PyTorch 2.16, `torch.compiler.precompile` uses `DynamoTracer` by default. Capture can follow multiple invocations, graph breaks and branches that depend on input shape. The artifact can carry its compiled C++ and Triton kernels into a new process. [PyTorch 2.16 release, December 17](https://pytorch.org/blog/pytorch-2-16-release-blog/) · [Versioned release notes](https://github.com/pytorch/pytorch/releases/tag/v2.16.0)

1. **Capture the production paths.** Suppose the model branches on query length. One token selects decode and several tokens select prefill. Exercise both branches, including the keyword arguments and dtypes used by the service.
2. **Load in a fresh worker.** Install the artifact with `precompile.load()`. Check outputs against the eager reference. Exercise the worker under `precompile.no_compilation()` to surface paths that would require graph or Triton compilation.
3. **Test a miss.** Capture only decode and try the prefill branch. If it needs its own compilation, the guard against compilation exposes the coverage gap. Add a prefill example and repeat. A new batch size may already satisfy a symbolic guard, so examine the actual guard report.

**Worked deployment budget.** Assume separate cold workers, 24 s of compilation per worker, 30 s to build one reusable artifact, and 2 s to load it per worker. With eight compatible workers the compilation path costs 192 worker-seconds, versus 46 for capture plus loads. With only one worker the estimate favors local compilation, 24 versus 32. These figures count aggregate work. Parallel starts, storage and machine compatibility determine wall-clock readiness.

Compilation selects the work and generates kernels. CUDA graph replay addresses another cost, submitting repeated GPU operations. Measure both cold start and warmed-up step time.

---

## 3. CUDA Graphs — removing the launch tax

A CUDA Graph records a DAG of kernel launches + memcpys once, then replays the whole DAG with **one** host call.

**The math.** Decode step for a 7B model ≈ 300–600 kernel launches. At ~3 µs CPU launch cost each, eager launch overhead ≈ 1–2 ms. Decode compute at batch 1 ≈ 5–10 ms. Graph replay cost ≈ 10–50 µs total. So CUDA graphs recover **10–30% of small-batch decode latency**, and far more when the CPU is also busy with scheduling (the exact situation in an inference server).

**Constraints (and how engines cope):**

- **Static shapes** — a graph bakes in grid dims. → Engines capture one graph per bucketed batch size (vLLM: typically powers of 2 / multiples up to `max_num_seqs`), padding the live batch up to the nearest captured size.
- **Static addresses** — tensors must live at the same pointers across replays. → Persistent buffer pools; KV cache is pre-allocated paged memory anyway ([KV_Cache](../L8_Inference_and_Serving/01_KV_Cache.md)).
- **No CPU work inside** — no `.item()`, no data-dependent host branching mid-graph.
- **Capture is expensive** (ms–s, plus memory per graph) → done at server warmup, hence vLLM's startup "capturing CUDA graphs" phase.

**Piecewise CUDA graphs (vLLM V1).** Attention with paged KV and variable sequence lengths is hostile to whole-graph capture; V1 compiles the model with `torch.compile`, then captures CUDA graphs **piecewise** — graphing the dense/MLP regions and leaving attention as a dynamic call — getting most of the launch savings without freezing sequence-length-dependent logic.

---

## 4. XLA and the JAX path — the TPU answer

XLA predates torch.compile by years and makes the opposite bet: **whole-program, ahead-of-time, pure-functional compilation**.

- `jax.jit` traces a pure function with abstract values → **StableHLO** (a stable, serializable MLIR-based op set).
- XLA runs aggressive fusion (producer-consumer, multi-output), layout assignment (picks physical tile layouts per op for the MXU's 128×128 systolic array — see [Google_TPU](../L3_Microarchitecture/06_Google_TPU.md)), and buffer assignment (static memory plan — no allocator at runtime).
- Codegen targets the TPU's VLIW-ish scalar/vector units + MXU directly. **There is no hand-kernel ecosystem on TPU because XLA fusion + layout is "the kernel"** — the escape hatch for the residue is Pallas (Triton-like DSL lowering through Mosaic).

**GSPMD / shard_map.** XLA's partitioner takes per-tensor sharding annotations (`jax.sharding.NamedSharding`) and compiles a **single-device program into an SPMD multi-device program**, inserting all-gathers/reduce-scatters automatically and overlapping them with compute. This is "compiler does your tensor parallelism" — contrast with PyTorch where TP is library code (Megatron/DTensor). The tradeoff: XLA-class compilation gets compile times in minutes for big models, and the pure-functional constraint (donation for in-place, `lax.scan` for loops) is a real programming-model tax.

**GPU XLA** exists (JAX on GPU is production-real, e.g., for diffusion and research stacks) but on NVIDIA the center of gravity stays Triton/CUTLASS because peak GEMM/attention kernels beat XLA codegen.

---

## 5. MLIR, Triton-as-compiler, and the rest of the zoo

- **MLIR** — LLVM's extensible multi-level IR framework: you define *dialects* (linalg, tensor, memref, gpu, …) and progressive lowering passes between them. It is the substrate, not a compiler: StableHLO, IREE, Triton's mid-end, Mosaic/Pallas, and most vendor NPU compilers are MLIR-based.
- **Triton itself is a compiler**: Python AST → Triton IR → TritonGPU IR (MLIR dialects; layout/pipelining/mma passes) → LLVM → PTX. When you tune `num_warps`/`num_stages` you are steering its passes. Inductor emitting Triton means PyTorch's codegen inherits every Triton backend (NVIDIA, AMD ROCm, Intel, and vendor ports like Triton-MTIA) — this is how "PyTorch on new silicon" is bootstrapped now.
- **torch-mlir** — bridges TorchScript/FX to MLIR for non-Inductor backends; **IREE** — MLIR-based compiler+runtime targeting CUDA/Vulkan/Metal/CPU, strong for edge/embedded deployment.
- **TVM** — the pre-MLIR auto-scheduling pioneer (Ansor); production presence now mostly edge/mobile.
- **Mojo (Modular)** — MLIR-native Python-superset language aiming to make kernel + host code one language; the MAX stack ships portable kernels across NVIDIA/AMD from one source. Watch-list item, not yet a default in big-lab serving stacks.
- **TensorRT-LLM** — not a general compiler: an engine builder that pattern-matches a model definition onto NVIDIA's hand-tuned kernel library, with INT8/FP8/FP4 calibration baked in at build time. Maximum peak perf, minimum flexibility (an "engine" is shape-range- and GPU-specific).

---

## 6. Compilers in production inference engines

### 6.1 vLLM V1

- Model runs under `torch.compile` (`fullgraph`-style, custom-op boundaries around attention); Inductor-generated fusions for norms/activations/quant-dequant epilogues.
- **Piecewise CUDA graphs** per batch-size bucket (§3).
- Compilation artifacts cached on disk keyed by model/config; warmup pays the cost once.

### 6.2 SGLang

- `--enable-torch-compile` for small-batch/low-latency paths (biggest win at batch ≤ 8 where launch overhead dominates).
- Its real "compilation" edge is elsewhere: **compressed-FSM constrained decoding** (grammar compiled to a token-level FSM, mask generation overlapped with the forward pass — ~3× faster structured output) — compilation of the *decoding program*, not the model.

### 6.3 The pattern

Production engines treat the compiler as **a tool applied to regions**, not a whole-program oracle: attention = hand kernels (FlashAttention/FlashInfer), GEMMs = CUTLASS/cuBLAS or autotuned Triton, glue = Inductor fusion, launch overhead = CUDA graphs. Knowing *which region gets which treatment and why* is the interview answer.

---

## 7. What compilers still can't do

1. **Algorithmic rewrites.** No compiler turns naive attention into FlashAttention — that's a *math* transformation (online softmax, see [FlashAttention_Deep_Dive](05_FlashAttention_Deep_Dive.md)) changing the memory complexity class, not a fusion. Compilers fuse within the algorithm you wrote.
2. **Cross-layer distributed scheduling.** Overlapping TP all-reduce with GEMM tails (async-TP), micro-batched pipeline schedules — partially compiler-assisted (GSPMD, Inductor's collective passes) but frontier systems still hand-schedule.
3. **Peak GEMM/attention on new hardware.** Human + CUTLASS still beats codegen on Hopper/Blackwell tensor-core utilization; compilers catch up per-architecture with ~1-year lag.
4. **LLM-generated kernels** (KernelBench; RL-tuned Triton generation à la "Dr. Kernel", 2026) are closing part of this gap — current state: competitive on memory-bound kernels, still behind on tensor-core-saturating GEMM/attention. Plausible medium-term outcome: autotuners whose search proposals come from models.

---

## 8. Numbers to memorize

| Quantity | Value | Why it matters |
|---|---|---|
| Kernel launch overhead | ~2–5 µs CPU-side | the tax CUDA graphs remove |
| Ops per 7B decode step | ~300–600 kernels | × launch cost = ms-scale eager overhead |
| CUDA graph replay cost | ~10–50 µs whole-DAG | vs 1–2 ms eager launches |
| torch.compile typical training speedup | 1.3–2× (HF benchmark suite) | fusion + overhead removal |
| `reduce-overhead` decode gain | 10–30% at small batch | the vLLM/SGLang small-batch story |
| Fused elementwise chain of k ops | ~k× traffic reduction | roofline arithmetic |
| Dynamo variants | Count actual misses in `TORCH_LOGS=recompiles` | Batch sizes can share a symbolic graph |
| ATen → core decomposition | ~2000 → ~250 ops | backend implementation surface |
| Inductor max-autotune compile time | minutes (cached after) | why serving warms up slowly once |
| XLA big-model compile time | minutes–tens of minutes | the AOT tax JAX users pay |

---

## 9. Worked problems

**Problem 1 — CUDA graph payoff.** A 8B model decodes at batch 4 on one H100. Per step: 450 kernels, mean launch cost 3 µs, GPU compute 7.2 ms, and the serving CPU thread is 60% busy with scheduling. Estimate decode-step latency eager vs with CUDA graphs, assuming launches serialize with scheduling on the CPU.

*Solution.* Eager launches need 450 × 3 µs = 1.35 ms of CPU time. At 40% availability, that takes 3.375 ms of elapsed time. With ideal overlap, the GPU determines the 7.2 ms step. With serialization, the sum is 10.575 ms. A 30 µs replay needs 0.075 ms at the same availability, giving a corresponding range of 7.2–7.275 ms. A timeline shows how much launch time was actually exposed.

**Problem 2 — fusion traffic.** `y = dropout(gelu(x @ W + b))` with x: [8192, 4096], W: [4096, 4096], BF16. Compare HBM traffic for the epilogue (bias-add → GeLU → dropout) unfused vs fused into the GEMM, on a 3.35 TB/s H100.

*Solution.* The output uses 8192 × 4096 × 2 B = 64 MiB. Starting at the GEMM output, the unfused path writes it once, reads and writes it in three pointwise kernels, and writes a 32 MiB byte mask. This totals 480 MiB. The fused path writes the result and mask once, totaling 96 MiB. At 3.35 TB/s, the 384 MiB difference corresponds to about 120 µs of idealized streaming time. Cache residency, fusion feasibility and register pressure determine the observed savings.

**Problem 3 — guard thrash.** An encoder receives batches from 1 to 64. Does it need 64 separately compiled graphs?

*Solution.* A symbolic dimension can cover a range of sizes. A branch used only at batch one can introduce another graph. Replay the trace and inspect the guard failures. Compare declaring a dynamic batch dimension with padding to fixed buckets, measuring both compile time and extra computation on padded rows.

---

## Cross-references

- Upstream: [Triton_and_Kernels](04_Triton_and_Kernels.md) (the codegen target), [CUDA_Optimization](02_CUDA_Optimization.md) (what good output looks like), [Google_TPU](../L3_Microarchitecture/06_Google_TPU.md) (XLA's hardware).
- Downstream: [vLLM_Internals](../L8_Inference_and_Serving/09_vLLM_Internals.md) (piecewise graphs in production), [Batching_and_Scheduling](../L8_Inference_and_Serving/03_Batching_and_Scheduling.md) (bucketing), [Training_Optimization](../L7_Training_Stack/04_Training_Optimization.md) (compile in training loops).
