# Disaggregated serving — from placement to autoscaling

> **Layer:** L8. **Prerequisites:** [Prefill_Decode_Disaggregation](05_Prefill_Decode_Disaggregation.md), [KV_Cache](01_KV_Cache.md), [Networking_and_Interconnect](../L4_Systems_and_Interconnects/01_Networking_and_Interconnect.md). **Hands off to:** [Production_Architecture](15_Production_Architecture.md), [Kubernetes_and_Orchestration](13_Kubernetes_and_Orchestration.md).

---

## 0. Why This Page Exists

[Prefill and decode disaggregation](05_Prefill_Decode_Disaggregation.md) introduced separate pools for two phases with different resource demands. Splitting the phases lets operators choose different batch sizes and hardware. It also introduces a second queue and a KV handoff. When does the saved interference outweigh those costs?

Splitwise compares hardware assignments. DistServe searches for placement under latency constraints. Sarathi-Serve keeps the phases together and chunks long prompts. Mooncake tracks which prompt prefixes a cluster can reuse. Start with the decision each method makes, then follow the same request through a deployed system.

**Deployment review, 2026-12-27.** [§4](#4-production-stacks) follows the handoff in NVIDIA Dynamo 1.8.0 and the llm-d 1.1 Kubernetes guide. Use the [prefill scaling example](#how-many-prefill-pods-do-we-need) to predict how many workers a warm cache can save when the prompt lengths stay fixed.

---

## 1. The Canonical Research Systems

### 1.1 Splitwise — Heterogeneous Hardware for Each Phase

[Patel et al., Splitwise (ISCA 2024)](https://www.microsoft.com/en-us/research/publication/splitwise-efficient-generative-llm-inference-using-phase-splitting/) ask whether both phases need the same machine. Prompt processing can use substantial compute, while a small decoding batch may leave much of that compute idle. The scheduler can put the two phases on different machines, moving the request's KV before generation. Compare both homogeneous and heterogeneous clusters under a common cost or power budget.

**Toy placement.** Suppose a prompt machine can process 12 requests/s, a generation machine can sustain 4 requests/s at the target output length and the target is 10 requests/s. One prompt machine and three generation machines have enough standalone capacity. If every request sends 1 GiB over a shared 8 GiB/s link, only eight requests/s can cross. A cheaper decoder leaves this limit unchanged. Change the placement or increase usable bandwidth before adding another decoder.

### 1.2 DistServe placement for goodput

On a coupled GPU, a long prompt can share a batch with requests that are already streaming. The prompt adds work to a GPU step, so existing streams wait longer for their next token. Chunked prefill can shorten those waits by splitting the prompt across steps. DistServe gives prefill and decode separate GPUs and separate model replicas. That frees each phase to use its own batching and parallelism, and introduces a KV handoff between phases. The paper's method chooses where to place those replicas and how many of each to run. [Zhong et al., DistServe §§2–4](https://arxiv.org/html/2401.09670v3#S2.SS3)

#### Set the objective before choosing GPUs

Time to first token (TTFT) is the elapsed time from request arrival to the first emitted token. Time per output token (TPOT) is the elapsed time from the first emitted token to the last, divided by the number of gaps. With five output tokens, there are four gaps. Count a request as meeting the service-level objective (SLO) only when it meets **both** bounds. If a replay of 100 requests has five TTFT failures and five TPOT failures affecting different requests, joint attainment is 90%.

Fix the latency bounds, the target attainment fraction, and the GPU budget. At each offered rate $\lambda$, measure joint attainment. DistServe's per-GPU goodput is the largest rate at which attainment meets the target, divided by the number of provisioned GPUs. A high aggregate token rate can still yield low goodput when too many clients wait. [DistServe §§1 and 6.1](https://arxiv.org/html/2401.09670v3#S1)

#### Follow one request through the runtime

1. The controller sends the request to the prefill replica with the shortest queue. Prefill processes the prompt, produces the first token, and retains the prompt KV on its GPUs. The paper profiles the token count at which prefill saturates the hardware. It groups short prompts around that count and can run longer prompts alone.
2. The controller directs the continuation to a lightly loaded decode replica. Decode pulls the KV when it can take the request. During a burst, pending KV consumes prefill capacity until decode can accept it.
3. Decode starts from the first token and the transferred prompt KV, then generates the remaining tokens in continuous batches. The two replicas hold the same model weights. The request handoff moves the intermediate state, while ordinary pipeline traffic still moves activations between any model stages. [DistServe §4.3 and Figure 6](https://arxiv.org/html/2401.09670v3#S4.SS3)

#### Search on a fast fabric

1. **Build a workload for the simulator.** Fit arrival and length distributions from request history. The latency model uses prefill compute and decode memory traffic to estimate batch service times. A simulated run includes queueing and variable request lengths.
2. **Find a configuration for each phase.** Enumerate feasible GPU and parallelism choices. Intra-operator parallelism splits an operation across GPUs. Inter-operator parallelism puts groups of layers in successive pipeline stages. For each candidate, binary-search the offered rate with a simulator to find the highest rate meeting that phase's latency and attainment target. Compare rates per GPU within each phase.
3. **Scale with replicas.** Divide target traffic by each selected replica's estimated rate and round up. This is the paper's high-node-affinity algorithm, where the cross-node KV path has enough bandwidth for independent placement. Rounding can leave spare capacity in one pool. Validate the final plan at the joint end-to-end SLO. [DistServe §4.1, Algorithm 1 and Appendix A](https://arxiv.org/html/2401.09670v3#S4.SS1)

**Worked replica decision.** Suppose the simulator returns these made-up per-replica rates under the phase SLOs. All listed configurations fit the model. The target load is 14 requests/s and the fast fabric supports the resulting handoff volume.

| Phase | Configuration | GPUs per replica | Rate per replica (req/s) | Rate per GPU (req/s) |
|---|---|---:|---:|---:|
| Prefill | One GPU | 1 | 3 | 3 |
| Prefill | Two pipeline stages | 2 | 8 | 4 |
| Prefill | Two-way tensor parallel | 2 | 6.4 | 3.2 |
| Decode | One GPU | 1 | 5 | 5 |
| Decode | Two-way tensor parallel | 2 | 8 | 4 |

Choose two pipeline stages per prefill replica and one GPU per decode replica. The prefill pool needs $\lceil14/8\rceil=2$ replicas, or four GPUs. The decode pool needs $\lceil14/5\rceil=3$ replicas, or three GPUs. The phase capacities are 16 and 15 requests/s. Every request passes through both pools, so the lower value sets a candidate capacity of 15 requests/s for these assumptions. A replay of the combined system establishes joint attainment, including queues and transfer.

```python
from math import ceil


def size_pools(rate, prefill, decode):
    """Each phase configuration is (GPUs per replica, requests/s per replica)."""
    prefill_gpus, prefill_capacity = prefill
    decode_gpus, decode_capacity = decode
    prefill_replicas = ceil(rate / prefill_capacity)
    decode_replicas = ceil(rate / decode_capacity)
    gpu_count = prefill_replicas * prefill_gpus + decode_replicas * decode_gpus
    return prefill_replicas, decode_replicas, gpu_count


assert size_pools(14, (2, 8), (1, 5)) == (2, 3, 7)
assert size_pools(19, (2, 8), (1, 5)) == (3, 4, 10)
```

#### Place matching stages when cross-node bandwidth is scarce

The decoder needs a layer's KV at the corresponding layer. Split both phase replicas into the same pipeline stages. Put the prefill and decode segments for each stage on the same node, on separate GPUs. This keeps the bulk KV transfer on local links. The paper enumerates common stage counts, enumerates pairs of within-node configurations that fit, simulates each paired plan, picks the best rate per GPU, and replicates the pair. For example, if one full prefill replica and one full decode replica each require 224 GB including headroom, their combined 448 GB exceeds a 320 GB node. Two balanced stages need about 224 GB per node for the pair of corresponding segments. Each phase can use two 80 GB GPUs on each four-GPU node. [DistServe §4.2, Algorithm 2](https://arxiv.org/html/2401.09670v3#S4.SS2)

**Worked handoff.** Consider an 80-layer model with 8 KV heads of width 128 and FP16 cache. Each prompt token costs $2\cdot80\cdot8\cdot128\cdot2=327{,}680$ bytes. A 4,096-token prompt hands off 1.25 GiB. Transferring that payload at an effective 25 GB/s takes about 53.7 ms. With two equal stages the payload per node is 0.625 GiB. At an effective local rate of 100 GB/s that is about 6.7 ms per stage, or 13.4 ms if the stage copies serialize. These are payload times with invented effective rates. Actual overlap, readiness, and contention determine time on the critical path.

Suppose token 1 was streamed at 70 ms. The decoder waits 10 ms for room and needs 20 ms per decode step. With the serialized local copies, token 2 arrives at about 113.4 ms. If the next three gaps each take 20 ms, the TPOT over four gaps is $(43.4+3\cdot20)/4\approx25.9$ ms. With the single slower cross-node copy, it is $(83.7+3\cdot20)/4\approx35.9$ ms. Both arrangements meet a 100 ms TTFT bound in this trace. Only the local copy plan meets a 30 ms TPOT bound. Keep the first inter-token gap in the measurement so an expensive handoff stays visible.

#### Read the evaluation at matched objectives

For ShareGPT chatbot requests, the authors report 2.0–4.6× the per-GPU request rate of the tested vLLM baseline under the 90% attainment target across FP16 OPT-13B, OPT-66B and OPT-175B. The testbed used four eight-GPU A100-80GB nodes with 25 Gb/s across nodes. The specific local pairing of stages is part of that result. To test your own deployment, replay the same arrivals, lengths, model and SLOs against a tuned coupled baseline and a split plan. Sweep offered load, count joint attainment, and log prefill queueing, TTFT, the first decode gap, decode batching and KV transfer time. [DistServe §§6.1–6.3 and Figures 8 and 10](https://arxiv.org/html/2401.09670v3#S6)

<details>
<summary>Exercise · Decide which budget fails when the prompt doubles</summary>

Hold time to the first token, the 10 ms decode wait and the 20 ms decode steps fixed to isolate transfer. With an 8,192-token prompt, the local serialized transfer takes about 26.8 ms and TPOT becomes $(10+26.8+4\cdot20)/4\approx29.2$ ms. Across the slower link, transfer takes about 107.4 ms and TPOT reaches about 49.3 ms. Real traffic also incurs more prefill and context-dependent decode work, so use this calculation to isolate one term before replaying the full workload.

</details>

### 1.3 Sarathi-Serve — Chunked Prefill as an Alternative

[Agrawal et al., Sarathi-Serve (OSDI 2024)](https://www.usenix.org/conference/osdi24/presentation/agrawal) keep prompt processing and generation on the same workers. A large prefill can monopolize a step. Split the prompt into chunks so active decodes can keep making progress.

**Toy schedule.** Reserve 64 slots for 64 active decodes in a 512-token step. A 1,000-token prompt fits in three successive chunks of 448, 448 and 104 tokens if those decodes stay active. Each stream gets three generation steps during that prefill. The mixed steps can still take longer than pure decode. Tune the token budget against measured inter-token latency.

### 1.4 Mooncake — Cluster-Scale KV Pool

[Qin et al., Mooncake (2024)](https://arxiv.org/html/2407.00079v1) use CPU memory and storage across the cluster to retain KV blocks. The scheduler, Conductor, takes account of both the cached prefix and the queue at each candidate prefill instance. Messenger handles transfers over RDMA.

**Toy dispatch.** A warm worker predicts 15 ms of remaining prompt work after 60 ms in its queue. A colder worker predicts 55 ms of prompt work after a 5 ms wait. Given equal downstream costs, Conductor's time estimate favors the colder worker, 60 ms versus 75 ms. If the warm worker's queue drops to 10 ms, the choice reverses. [Mooncake, Algorithm 1](https://arxiv.org/html/2407.00079v1)

---

## 2. Comparison of Approaches

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TB
    subgraph Splitwise["Splitwise (ISCA 2024)"]
        direction TB
        SP["Prompt machine"] -->|"KV transfer"| SD["Generation machine"]
    end

    subgraph DistServe["DistServe (OSDI 2024)"]
        direction TB
        DP["Prefill replicas<br/>Same GPU type"] -->|"RDMA"| DD["Decode replicas<br/>Same GPU type"]
    end

    subgraph Sarathi["Sarathi-Serve (OSDI 2024)"]
        direction TB
        CB["Single pool<br/>Chunked prefill<br/>+ stall-free batching"]
    end

    subgraph Mooncake["Mooncake (2024)"]
        direction TB
        MP["Prefill replicas"] -->|"write"| MKV["Global KV Pool<br/>(distributed CPU RAM)"]
        MKV -->|"fetch"| MD["Decode replicas"]
        MP -->|"direct KV"| MD
    end

    Splitwise ---|"cost optimization<br/>via heterogeneous HW"| IDEA1["Phase-specific hardware"]
    DistServe ---|"SLO optimization<br/>via interference removal"| IDEA2["Independent SLO targets"]
    Sarathi ---|"complexity optimization<br/>via chunking"| IDEA3["Stall-free scheduling"]
    Mooncake ---|"scale optimization<br/>via global cache"| IDEA4["Cluster-wide prefix reuse"]

    style IDEA1 fill:#fca5a5,stroke:#991b1b,color:#000
    style IDEA2 fill:#bae6fd,stroke:#0369a1,color:#000
    style IDEA3 fill:#fde68a,stroke:#b45309,color:#000
    style IDEA4 fill:#bbf7d0,stroke:#15803d,color:#000
```

| Dimension | Splitwise | DistServe | Sarathi-Serve | Mooncake |
|-----------|-----------|-----------|---------------|----------|
| Core insight | Heterogeneous HW per phase | Bandwidth-aware placement under TTFT and TPOT objectives | Chunked prefill avoids stalls | Global KV pool for prefix reuse |
| Resource decision | Which hardware for each phase? | How many replicas and where? | How much prefill per step? | Where is reusable state? |
| KV transfer | Required | Required (intra-node copies or cross-node GPU communication) | None | Required (RDMA to/from pool) |
| Key constraint | Cost or power budget | Joint TTFT and TPOT attainment | Inter-token latency | Queueing plus remaining prefill work |
| Hardware specialization | Yes | Optional | No | Optional |
| Complexity | Moderate | Moderate | Low | High |
| Worked comparison | 8 requests/s link limit (§1.1) | 2.0–4.6× per-GPU request rate on ShareGPT at 90% attainment (§1.2) | Three mixed steps (§1.3) | 60 ms vs 75 ms (§1.4) |
| Best for | Cost-sensitive fleet | SLO-strict production | Small/medium scale | Large chat/agentic fleet |

---

## 3. Mooncake Deep Dive

### 3.1 Block hashing and prefix matching

Each KV block is hashed by a chain that encodes both content and position:

$$h_i = \text{Hash}(h_{i-1},\ \text{token\_ids}[i \cdot B_s : (i+1) \cdot B_s])$$

Take a toy block size of two tokens and a common starting value for the chain. The cached prompt `[A,B,C,D]` has two keys. Now process `[A,B,X,Y,C,D]`.

1. The first block `[A,B]` has the same key. Reuse its two tokens.
2. The next block `[X,Y]` is a miss. The final `[C,D]` follows a different prefix, so its chained key differs from the cached one.
3. Compute four tokens. A search using only each block's own tokens could have reused `[C,D]` with the wrong attention history.

[Mooncake, Figure 3 and Algorithm 1](https://arxiv.org/html/2407.00079v1) describe chained keys and comparison against the keys at each prefill instance. Scope the lookup to the correct model and adapter.

### 3.2 The Bandwidth Tradeoff

For a matched prefix of `K` tokens, multiply `K` by bytes **per token** once. At 320 KiB/token, 2,000 tokens occupy 655,360,000 bytes. At a sustained 100 GB/s, a serialized fetch takes 6.55 ms before setup. If recomputing those tokens takes 20 ms, retrieval saves time only while the remaining retrieval overhead is below 13.45 ms, assuming equal queues.

### 3.3 Hit-Rate Economics

Suppose eight of ten requests reuse 2,048 tokens of a 2,448-token prompt and two reuse nothing. The request hit rate is 80%. The fraction of prompt tokens reused is `8 × 2,048 / (10 × 2,448) ≈ 66.9%`. Use the token fraction for [prefill scaling](#how-many-prefill-pods-do-we-need). Attention over a long cached context still costs time, so measure the per-pod rate at the target context lengths.

### 3.4 Eviction and Consistency

The [Mooncake paper, Figure 3](https://arxiv.org/html/2407.00079v1) discusses alternatives including LRU and LFU. An index entry may outlive the block. Before consuming a hit, check that its owner can still supply compatible data. On eviction, fall back to a shorter valid prefix or recompute.

---

## 4. Production Stacks

### 4.1 NVIDIA Dynamo

The router chooses workers. The engine coordinates the KV handoff. [Dynamo 1.8.0](https://github.com/ai-dynamo/dynamo/releases/tag/v1.8.0) supports a sidecar alongside vLLM, SGLang or TensorRT-LLM, so operators can keep the engine's native launch command. Follow a split deployment from creation to one request.

1. **Choose the topology.** On Kubernetes, submit a `DynamoGraphDeploymentRequest` (DGDR) with the model, representative traffic, latency targets and hardware limits. The Profiler evaluates configurations and emits a `DynamoGraphDeployment` (DGD) with the worker roles, parallelism and replica counts. Set `autoApply: false` to inspect it first. Operators who already know their topology can supply a DGD directly. The optional Planner adjusts replica counts after startup. [Auto deployment in 1.8.0](https://docs.nvidia.com/dynamo/v1.8.0/kubernetes/auto-deployment)
2. **Choose workers for the request.** A CPU-resident prefix can save prefill work and still require a copy. Walk through the [GPU and CPU routing example](08_Inference_Frameworks.md#73-what-is-a-prefix-in-cpu-memory-worth) to see when queueing reverses the choice.
3. **Move the prompt state.** The engine's transfer layer coordinates the handoff. With NIXL, vLLM uses `NixlConnector`, SGLang uses its NIXL backend and TensorRT-LLM uses a cache transceiver. Control messages identify the peer and memory locations. NIXL moves the bytes. Fetching an older prefix from another worker's host memory is a separate operation. [NIXL transfer paths](https://docs.nvidia.com/dynamo/v1.8.0/knowledge-base/modular-components/nixl)

#### Which boundary does an image cross?

In the [TensorRT-LLM path added in Dynamo 1.8.0](https://github.com/ai-dynamo/dynamo/releases/tag/v1.8.0), a separate encoder can send image embeddings to a combined prefill/decode worker (**E+PD**) or to a dedicated prefill worker (**E/P/D**). In E/P/D the second handoff carries prompt KV to decode. The two messages have different shapes.

Suppose an image becomes 512 embedding vectors of width 4,096 in BF16. That first payload is `512 × 4,096 × 2 = 4,194,304` bytes, or 4 MiB. Suppose the complete prompt including the image positions then produces the 1.25 GiB KV cache from §1.2. The second payload is **320 times as large**. At an effective 25 GB/s, the serialized copies take 0.17 ms and 53.7 ms respectively, before startup or overlap. To test the extra split, hold the encoder fixed and compare E+PD with E/P/D. Record the queue time saved and the exposed part of the second transfer.

### 4.2 llm-d

The [llm-d 1.1 P/D guide](https://llm-d.ai/docs/well-lit-paths/foundations/pd-disaggregation) puts two worker roles in one `DisaggregatedSet` and routes to both through one `InferencePool`. In its NVIDIA GPU example, the router considers cached prefixes and queued prompt tokens for prefill, then active requests for decode. The decoder pulls the resulting KV over NIXL. For what happens before routing, see [how llm-d bounds queued requests and bytes](08_Inference_Frameworks.md#82-bound-the-queue-by-count-and-bytes).

#### How many prefill pods do we need?

A raw prompt counter charges every cached position as if the pod had to compute it. A counter of completed work alone flattens when the pods saturate. The experimental [llm-d 1.1 autoscaling guide](https://llm-d.ai/docs/operations/autoscaling/uncached-concurrency) combines router arrivals with the computed share of finished prompts. Kubernetes Event-driven Autoscaling (KEDA) uses a separate scaling rule for each role.

1. Count all prompt tokens per second routed to prefill over the last minute (`offered`). Use the engine's tokenizer at the router or calibrate its estimate.
2. For the same prefill pool, take five-minute rates of prompt tokens computed locally (`comp`) and all prompt tokens in finished prefills (`done`). Divide `comp` by `done` to estimate the locally computed fraction. Prefix hits and KV received from peers count only in the denominator.
3. Estimate incoming work as `offered × comp / done`. If `done` is zero, use `offered` until a sample exists. Take the larger of the estimate and `comp` so a lagging router metric cannot erase work the pods are already doing.
4. Divide by the sustainable computed-token rate per pod, with headroom below the point where the latency objective fails. Round up. This gives a target before replica bounds, scaling tolerance and stabilization.

**Toy replay.** Send 10 requests/s with 4,000 prompt tokens each. Both traces offer 40,000 tokens/s. Assume a calibrated target of 8,000 computed tokens/s per pod and representative completions. Every rate in the table is in tokens/s.

| Trace | Offered | Done | Computed | Estimated incoming work | Prefill target |
|---|---:|---:|---:|---:|---:|
| Little reuse | 40,000 | 30,000 | 24,000 | 40,000 × 0.8 = 32,000 | 4 pods |
| Warm prefixes | 40,000 | 40,000 | 8,000 | 40,000 × 0.2 = 8,000 | 1 pod |

Raw prompt length predicts five pods in both cases. Counting only the locally computed rate in the first row gives `24,000 / 8,000 = 3`, leaving the queue to grow. In the second row, four pods' worth of prompt tokens arrive as reusable state. Decode can still be busy generating long answers. Its rule uses running and waiting requests with additional checks on output demand, KV occupancy and inter-token latency.

**Check the boundary.** Flush the cache after the warm replay. On a fresh start with no completed sample, the fallback asks for five pods before bounds. If a five-minute sample still reflects the old cache, the estimate can lag the change. Track the prefill queue and TTFT during the transition. The guide calibrated its target using DeepSeek-V2-Lite on one H100 per pod. Remeasure the per-pod rate for a different model or mix.

### 4.3 SGLang Disaggregated Mode

The [llm-d 1.1 NVIDIA GPU recipe](https://llm-d.ai/docs/well-lit-paths/foundations/pd-disaggregation) starts distinct SGLang workers with `--disaggregation-mode prefill` or `--disaggregation-mode decode` and `--disaggregation-transfer-backend nixl`. In this recipe, the decode worker has no local prefill path. Even a request with a short unmatched suffix needs a prefill destination. A useful test is to drain prefill while leaving decode healthy and check that admission reflects the missing role.

### 4.4 vLLM V1 Disaggregated Mode

The same guide uses unconditional splitting for vLLM, though a prefix-based policy can choose to keep a request local. For a split request, check the KV layout on both sides. In [vLLM's mixed-precision change](https://github.com/vllm-project/vllm/pull/69031), `nvfp4` and `nvfp4_swa_fp8` share a top-level dtype. They disagree on sliding-window layers. The NIXL handshake checks that distinction before a peer interprets pages in the wrong format. See [the v0.36.0 layer-by-layer example](09_vLLM_Internals.md#57-precision-by-layer-type-in-v0360).

### 4.5 Production Stack Comparison

| Decision | What to inspect | Test |
|---|---|---|
| Which roles run? | Dynamo's generated DGD or the llm-d guide's `DisaggregatedSet` | Count prefill and decode replicas and GPUs per replica separately |
| Which worker gets a request? | Router scores, prefix residency and queue depth | Repeat a prefix, then load its owner and watch the routing decision |
| Can these peers exchange KV? | Engine, connector, layout and transport | Check the peer handshake and compare decoded output with a local run |
| Which pool needs capacity? | Computed prompt tokens, decode concurrency and latency | Hold request lengths steady and vary prefix reuse |

### 4.6 Attention-FFN Disaggregation (AFD)

Attention-FFN disaggregation (AFD) partitions a transformer layer across devices. NVIDIA describes a mapping onto Rubin GPUs and Groq 3 LPX. In a simplified dense decoder with long contexts, attention reads many cached keys and values, while the feed-forward network can spend much of its time on matrix multiplications when the batch is large enough.

Splitting the two operations can exploit a difference in hardware requirements. It also puts a round trip inside every layer of every generated token.

**Follow one token through a layer.**

1. Attention instance reads KV cache and computes attention output. Sends activation to FFN instance.
2. FFN instance computes feed-forward output. Sends residual back to attention instance for the next layer.
3. Repeats for all $L$ layers.

With BF16, a width-4,096 vector is 8 KiB. Moving one vector each way for 80 layers costs `2 × 8 KiB × 80 = 1.25 MiB` per token in this simplified example. If each one-way message introduces 2 µs of exposed startup, 160 messages cost 320 µs before payload time. Compare that sum with the compute saved by moving the FFN. Batching and overlap change the exposed cost. [NVIDIA's attention and FFN mapping](https://developer.nvidia.com/blog/inside-nvidia-groq-3-lpx-the-low-latency-inference-accelerator-for-the-nvidia-vera-rubin-platform/)

### 4.7 Quantized KV handoff between prefill and decode

Quantization only shrinks the handoff if the connector sends packed bytes. For any prefill/decode pair, first identify the source and destination layouts. If both pools and the connector support the same packed representation, transfer the indices and their scale and norm metadata. Verify that they agree on the codebook and transform, layer and head order, and any tensor-parallel reshaping. If the wire carries FP16 and the decode worker packs on arrival, decode residency shrinks while transfer volume stays at FP16 size. [TurboQuant worked byte budget](../L6_Algorithms_and_Models/06_Modern_Quantization_Frontier.md#101-turboquant-for-kv-cache)

**Worked wire budget.** Reuse the 1.25 GiB FP16 prompt cache from §1.2. In a hypothetical compatible deployment, make every slot use the 134-byte layout for 128-wide keys and values. The full-precision slot is 512 bytes, so the ideal packed payload is $1.25\cdot134/512$ GiB, or 335 MiB. At an effective 25 GB/s, the serialized payload time falls from about 53.7 ms to 14.1 ms. Include any conversion, reshaping, queueing and uncompressed layers when estimating the exposed time. This example uses the [vLLM v0.21.0 slot layout](https://docs.vllm.ai/en/v0.21.0/api/vllm/model_executor/layers/quantization/turboquant/) to calculate bytes.

Hold prompts, output budgets and the placement fixed on a replay. Verify quality at decode, record actual transferred bytes, and measure the first decode gap and per-token latency. A faster transfer and a smaller cache can still incur more decode work if the kernel spends extra time unpacking.

---

## 5. Engineering Patterns

### 5.1 KV Transfer Transport Selection

For the 1.25 GiB payload in §1.2, divide 1,342,177,280 bytes by the effective one-way payload rate. Treat these as alternative measured-rate assumptions for one handoff.

| Assumed rate | Serialized transfer |
|---:|---:|
| 100 GB/s | 13.4 ms |
| 50 GB/s | 26.8 ms |
| 10 GB/s | 134.2 ms |

With Dynamo's default NIXL backend, inspect the **UCX** transport. GPU IPC within a pod, RDMA across nodes and TCP fallback can all carry the same request. Even on an NVLink rack, cross-node access depends on fabric configuration, compatible allocations and enabled transports. Compare observed transfer bytes and duration under load against the table. [Dynamo 1.8.0 transports and backends](https://docs.nvidia.com/dynamo/v1.8.0/knowledge-base/modular-components/nixl/transports-and-backends)

### 5.2 Layer-Pipelined Transfer

Naive transfer waits for all layers to complete prefill before beginning the transfer. Layer pipelining overlaps transfer with compute:

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
gantt
    title Layer-pipelined KV transfer (4-layer example)
    dateFormat X
    axisFormat %L

    section Prefill GPU
    Prefill Layer 0           :p0, 0, 10
    Prefill Layer 1           :p1, 10, 20
    Prefill Layer 2           :p2, 20, 30
    Prefill Layer 3           :p3, 30, 40

    section Fabric
    Transfer KV Layer 0       :x0, 10, 12
    Transfer KV Layer 1       :x1, 20, 22
    Transfer KV Layer 2       :x2, 30, 32
    Transfer KV Layer 3       :x3, 40, 42

    section Decode GPU
    Decode forward pass       :d0, 42, 47
```

Assume the decoder waits for all layers as drawn, with equal per-layer compute time `p`, equal per-layer transfer time `x` and one serial transfer channel. The first copy starts at `p`. Each additional layer costs the slower of compute and copy. The final copy still needs to finish.

- Last copy finishes at `p + (L − 1) × max(p, x) + x`.
- Subtract `L × p` of prefill. The exposed tail is `x + (L − 1) × max(0, x − p)`.

With four layers, `p = 10 ms` and `x = 2 ms`, the last copy ends at 42 ms. Six of eight copy milliseconds overlap. If `x` grows to 12 ms, copies finish at 22, 34, 46 and 58 ms. The exposed tail rises to 18 ms.

### 5.3 Tensor-Parallelism Layout Translation

Suppose eight KV heads are evenly sharded without replication. Prefill at TP=4 stores heads (0,1), (2,3), (4,5) and (6,7) on ranks 0 through 3. Decode at TP=2 needs (0–3) on rank 0 and (4–7) on rank 1. Send the first two shards to the first decoder rank and the other two to the second.

This is a model of the required mapping. Check whether the connector handles the actual TP pair, head replication, page layout and precision. A matching total byte count can hide heads arriving in the wrong order.

### 5.4 Locality-Aware Routing

A router can estimate each candidate's queue delay, time to restore reusable state and work on unmatched tokens. Verify prefix residency with the owner before consuming a block. [Mooncake's scheduling example](#14-mooncake--cluster-scale-kv-pool) shows a queue reversing a cache preference. [Dynamo's routing example](08_Inference_Frameworks.md#73-what-is-a-prefix-in-cpu-memory-worth) adds the difference between a GPU hit and a host-memory hit.

### 5.5 Failure Modes and Recovery

| Failure | Impact | Recovery |
|---------|--------|----------|
| Prefill worker fails before any output | The prompt may need recomputation | Retry on another worker if the deadline permits |
| Decode worker fails mid-stream | The client sees a truncated response | Restart on another worker according to the client's retry policy |
| Network partition between pools | In-flight transfers may time out | Stop assigning work to unreachable pairs and reclaim abandoned pages |
| Cache node fails | Blocks on that node become unavailable | Invalidate stale entries and recompute missing blocks |

During a fault injection, record retries, incomplete streams and time to recover capacity. A retry after partial output requires a client policy for the already delivered tokens.

---

## 6. Pool Sizing and the Reasoning Shift

Start with [pool sizing](05_Prefill_Decode_Disaggregation.md#5-pool-sizing-math), then replay traffic at the latency target. Count locally computed prompt tokens separately from output tokens. A change in cache reuse affects how much prefill the cluster needs even at a constant request rate. [§4.2](#how-many-prefill-pods-do-we-need) gives an example.

### 6.1 The Reasoning Workload Shift

Suppose a service receives two requests per second. Each streams at 40 tokens/s after the first token. Ignoring startup, 200 output tokens occupy a slot for about five seconds. At steady state that gives ten active streams on average. Raising output length to 8,000 tokens at the same speed raises the residence time to 200 seconds and the mean to 400 streams.

The prompt crosses the network once in both cases. Its handoff can still delay the next token. Meanwhile the decode pool needs enough memory for more concurrent streams and longer contexts. Remeasure the achievable batch size and inter-token latency before sizing the pool.

---

## 7. Economics of Disaggregation

### 7.1 Cost-per-Token Model

Use the same units for price and output. For each configuration, replay identical arrivals and count the output tokens from requests meeting **both** latency objectives. Divide the hourly cost of all provisioned workers by these tokens per hour. Track request attainment alongside cost so a configuration cannot win by dropping hard requests.

### 7.2 Break-Even Analysis

Suppose a coupled pool costs US\$24/hour and delivers 12 million qualifying tokens/hour, or US\$2 per million. A split pool costs US\$30/hour. To tie, it needs `30 / 2 = 15` million qualifying tokens/hour at the same attainment target. At 16 million it costs US\$1.875 per million. At 14 million it costs about US\$2.14. A slower handoff can reverse the decision without changing the number of GPUs.

### 7.3 Hardware Assignment Decision

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TD
    START["Which metric misses its target?"]:::q
    START -->|"Prefill queue"| CHAT["Test prompt throughput and cache reuse"]:::ans
    START -->|"Decode latency"| REASON["Test batch size and memory bandwidth"]:::ans
    START -->|"First decode gap"| BALANCED["Measure placement and KV transfer"]:::ans

    CHAT --> CHECK["Does a split pass both latency targets<br/>at lower cost per qualifying token?"]
    REASON --> CHECK
    BALANCED --> CHECK

    CHECK -->|"Yes"| DISAGG["Split and monitor each pool"]:::ans
    CHECK -->|"No"| COUPLED["Retune the coupled baseline"]:::ans

    classDef q fill:#fde68a,stroke:#b45309,color:#000
    classDef ans fill:#bbf7d0,stroke:#15803d,color:#000
```

---

## 8. Multi-Tenant and Multi-Model Disaggregation

### 8.1 Per-Tenant Pool Isolation

Dedicated pools isolate each tenant's queues but require at least one prefill and one decode instance per tenant. Check for contention on shared links and storage even when the GPU allocation is exclusive.

### 8.2 Shared Pools with Priority

In a shared pool, a large prompt can consume queue memory while a long completion holds a decode slot. Set separate admission and concurrency budgets. The [llm-d queue example](08_Inference_Frameworks.md#82-bound-the-queue-by-count-and-bytes) shows why a request count alone can miss memory pressure.

### 8.3 Multi-Model Hosting

Hosting multiple model families in disaggregated mode:

- Per-model prefill replicas (model weights are large; prefill replicas are pinned per model).
- Per-model decode replicas.
- Or: model-server pooling where one replica swaps models in/out for cold-start-sensitive, low-traffic models.

Routing decisions cascade: select model $\to$ select prefill replica with best prefix locality $\to$ select decode replica with available KV space.

### 8.4 LoRA in Disaggregated Mode

Both workers need the same base model and adapter version. Verify support for the specific engine and connector pair before enabling multi-LoRA. Send the same prompt with two adapters and compare each result with a local run. Include the adapter identity in any cache lookup whose result depends on those weights.

---

## 9. SLO Accounting with Disaggregation

Where is the first token emitted? Follow the timestamps before assigning the transfer cost. Use the four-layer example in §5.2 with its 2 ms exposed transfer, a 50 ms queue and a 5 ms decode step.

| Toy timeline | First token | Next token | First gap |
|---|---:|---:|---:|
| Prefill worker streams the first token | 50 + 40 = 90 ms | 90 + 2 + 5 = 97 ms | 7 ms |
| Decoder emits the first token after a step | 50 + 40 + 2 + 5 = 97 ms | 97 + 5 = 102 ms | 5 ms |

Assume no additional queue or streaming delay. The transfer lands in the first gap in one protocol and TTFT in the other. Measure the first gap separately, since averaging it across thousands of later tokens can hide a slow handoff. [DistServe timing example](#12-distserve-placement-for-goodput)

---

## 10. End-to-End Cause and Effect

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TD
    A["More repeated prefixes"] --> B["Fewer prompt tokens computed locally"]
    B --> C["Recalculate prefill replicas"]
    D["Longer outputs at fixed arrival rate"] --> E["More live decode requests"]
    E --> F["Check KV capacity and token gaps"]
    G["Change worker placement"] --> H["Remeasure transfer and first gap"]
    C --> I["Replay against the coupled baseline"]
    F --> I
    H --> I
    I --> J["Compare joint attainment and cost"]
```

---

## 11. Numbers to check

| Question | Answer | Assumptions |
|---|---|---|
| What did DistServe measure? | 2.0–4.6× per-GPU request rate | ShareGPT at 90% joint attainment, FP16 OPT models versus the paper's vLLM baseline (§1.2) |
| How much of the prompt is reused? | 66.9% of tokens | Eight of ten requests hit a 2,048-token prefix of 2,448 tokens (§3.3) |
| What crosses each E/P/D boundary? | 4 MiB of embeddings, then 1.25 GiB of KV | Toy multimodal request (§4.1) |
| How many prefill pods does the same offered traffic need? | Four with little reuse, one with warm prefixes | 40,000 offered tokens/s and an 8,000 computed tokens/s target per pod (§4.2) |
| How large is one packed slot in the example? | 134 B versus 512 B in FP16 | `turboquant_4bit_nc` at head width 128, before skipped layers and allocator overhead (§4.7) |
| How much transfer is exposed? | 2 ms of 8 ms | Four layers, 10 ms compute and 2 ms copy per layer (§5.2) |
| How do longer outputs affect concurrency? | 10 to 400 mean streams | Two requests/s at 40 tokens/s per stream, increasing output from 200 to 8,000 tokens (§6.1) |
| When does the split break even? | 15 million qualifying tokens/hour | US\$30/hour split cost versus US\$2 per million tokens (§7.2) |

---

## 12. Worked Problems

### Problem 1: Pool Sizing for a Mixed Workload

**Question.** Chat contributes 150 requests/s with 1,500 prompt and 250 output tokens each. Reasoning contributes 20 requests/s with 800 prompt and 12,000 output tokens each. Assume cold prompts. A replay at the required latency yields 3,500 prompt tokens/s per prefill replica and 2,500 output tokens/s per decode replica on this mix. How many replicas do we need?

1. Prompt demand is `150 × 1,500 + 20 × 800 = 241,000` tokens/s. Divide by 3,500 and round up to **69 prefill replicas**.
2. Output demand is `150 × 250 + 20 × 12,000 = 277,500` tokens/s. Divide by 2,500 to get **111 decode replicas**.
3. At two GPUs per replica, that is 138 prefill GPUs and 222 decode GPUs. Treat these as starting counts before burst margin. Verify memory, network capacity and joint attainment on the combined replay.

Only 20 of 170 requests/s are reasoning requests, yet they account for `240,000 / 277,500 ≈ 86.5%` of generated tokens. A count of requests alone misses that imbalance.

### Problem 2: Transfer Time Budget

**Q:** A disaggregated deployment uses IB NDR (50 GB/s per port, 4 ports per node) between prefill and decode pools. Llama-3-70B, $S_p = 8192$, FP16 KV. What is the KV transfer time without pipelining? With layer pipelining, how much is hidden behind prefill?

**A:**

Assume perfect striping across the four ports. The 8,192-token payload at 320 KiB/token is **2.5 GiB** or 2,684,354,560 bytes. At 200 GB/s, one serialized transfer takes **13.42 ms**.

Take 80 equal layers and assume a measured prefill duration of 400 ms. Each layer takes 5 ms of compute and about 0.168 ms of copy time. In the pipeline of §5.2, the first 79 copies overlap prefill. About **13.25 ms** is hidden and the final **0.168 ms** remains exposed. If only one port carries the flow, the last copy takes about 0.671 ms.

### Problem 3: Global KV Pool Hit-Rate Savings

**Question.** A chat service receives 500 requests/s. Every request contains a 2,048-token system prompt followed by 400 fresh tokens. Assume 80% of requests can reuse the entire system prompt. How many prefill GPUs does this save for a 70B model in a compute-only estimate?

**A:**

Assume 495 TFLOP/s sustained per GPU and use the rough dense-model cost of 140 GFLOP per computed token.

1. Without reuse, `500 × 2,448 = 1,224,000` tokens/s need `171,360 / 495 ≈ 346.18` GPU equivalents. Round up to 347.
2. With the assumed request hit rate, the average computed prompt length is `0.8 × 400 + 0.2 × 2,448 = 809.6` tokens. The pool needs `500 × 809.6 × 0.14 / 495 ≈ 114.49` GPU equivalents. Round up to 115.
3. The difference is **232 GPUs** in this compute-only estimate. Account for remote fetch time, attention over cached tokens and whole-replica placement before reserving hardware.

### Problem 4: Heterogeneous Hardware Cost

**Question.** A toy fleet needs 100 baseline GPU equivalents for prefill and 20 for decode. The baseline costs US\$3 per GPU-hour. Assume a candidate prefill GPU sustains 2.27 times the measured prompt rate at US\$4.50/hour, and a candidate decode GPU sustains 1.43 times the output rate at US\$3.50/hour. Which is cheaper if GPUs can be allocated individually?

1. Baseline cost is `120 × 3 = 360` dollars/hour.
2. Round `100 / 2.27` up to 45 and `20 / 1.43` up to 14. Check the first rounding carefully. 44 GPUs would provide only 99.88 baseline equivalents.
3. The new fleet costs `45 × 4.50 + 14 × 3.50 = 251.50` dollars/hour. It saves **US\$108.50/hour**, about 30.1%, before network costs. Recalculate with the actual allocation granularity and rates measured at the target latency.

### Problem 5: Failure Budget

**Q:** A decode pool of 30 H200 GPUs serves 2000 concurrent sequences. Mean time between decode-GPU failures is 6 months. Average sequence duration is 30 seconds. What fraction of requests are lost to failures?

**A:**

Per-GPU failure rate: $\lambda_f = 1 / (6 \times 30 \times 24 \times 3600) = 6.3 \times 10^{-8}$ failures/second.

Cluster failure rate: $30 \times 6.3 \times 10^{-8} = 1.9 \times 10^{-6}$ failures/second.

Expected failures per year: $1.9 \times 10^{-6} \times 3.15 \times 10^7 \approx 60$ failures/year.

Per failure, sequences on that GPU are lost. Sequences per GPU: $2000 / 30 \approx 67$. Each lost sequence represents one failed request.

Total requests per year: $2000 \times (3.15 \times 10^7 / 30) = 2.1 \times 10^9$.

Lost requests per year: $60 \times 67 = 4020$.

The estimated failed fraction is `4,020 / 2,100,000,000 ≈ 0.00019%`. This assumes independent failures and one GPU per affected stream. A failure that takes down an entire tensor-parallel group changes how many streams are lost.

---

## 13. Common Pitfalls

**Selecting by fleet size alone.** Compare against a tuned coupled pool at matched latency and throughput. Include the minimum replica count for each role and the cost of unused capacity.

**Putting the transfer in the wrong budget.** Trace when token one is emitted. The handoff can delay token two even when TTFT looks excellent (§9).

**Assuming compatible layouts.** Validate sharding and per-layer precision before adding a new decoder (§§4.4 and 5.3). Verify the configured transport and the observed copy rate under load (§5.1).

**Scaling from prompt length alone.** Replay cold and warm prefixes. Check that the prefill rule follows uncached traffic and that long outputs still have enough decode slots (§4.2).

**Treating a cache hit as free.** A remote owner may be busy, or the block may be evicted before the worker fetches it. Compare the expected retrieval time with recomputation.

**Leaking KV on cancellation.** Cancel between prefill and decode during a test. Check that the producer reclaims its pages. The [llm-d 1.1 comparison](https://llm-d.ai/docs/well-lit-paths/foundations/pd-disaggregation) describes different cancellation behavior for vLLM and SGLang.

**Confusing embeddings and KV.** Measure both handoffs in E/P/D. Text-only requests have no image-encoder payload (§4.1).

**Ignoring per-layer synchronization.** Small activation messages can still introduce many round trips (§4.6).

**Assuming packed bytes move over the wire.** Measure the connector's byte count and include conversion and reshaping on the handoff path. Check long-context task quality at the cache precision the decode pool will actually read (§4.7).

---

## 14. References

1. [Patel et al., *Splitwise*](https://www.microsoft.com/en-us/research/publication/splitwise-efficient-generative-llm-inference-using-phase-splitting/) (ISCA 2024).
2. [Zhong et al., *DistServe: Disaggregating Prefill and Decoding for Goodput-Optimized LLM Serving*](https://arxiv.org/html/2401.09670v3) (OSDI 2024).
3. [Agrawal et al., *Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve*](https://www.usenix.org/conference/osdi24/presentation/agrawal) (OSDI 2024).
4. [Qin et al., *Mooncake*](https://arxiv.org/html/2407.00079v1) (2024).
5. [NVIDIA Dynamo v1.8.0 release](https://github.com/ai-dynamo/dynamo/releases/tag/v1.8.0) and [auto deployment](https://docs.nvidia.com/dynamo/v1.8.0/kubernetes/auto-deployment).
6. [llm-d v1.1.0 release](https://github.com/llm-d/llm-d/releases/tag/v1.1.0) and [experimental prefill and decode autoscaling](https://llm-d.ai/docs/operations/autoscaling/uncached-concurrency).
7. Zheng et al., "SGLang: Efficient Execution of Structured Language Model Programs" (NeurIPS 2024) -- RadixAttention.
8. Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention" (SOSP 2023).
9. [Dynamo v1.8.0 NIXL data paths](https://docs.nvidia.com/dynamo/v1.8.0/knowledge-base/modular-components/nixl).
10. [Dynamo v1.8.0 NIXL transports and backends](https://docs.nvidia.com/dynamo/v1.8.0/knowledge-base/modular-components/nixl/transports-and-backends).
11. [vLLM mixed-precision KV and NIXL handshake](https://github.com/vllm-project/vllm/pull/69031).
12. [llm-d 1.1 P/D deployment with SGLang and vLLM](https://llm-d.ai/docs/well-lit-paths/foundations/pd-disaggregation).
13. [NVIDIA Groq 3 LPX architecture and attention/FFN mapping](https://developer.nvidia.com/blog/inside-nvidia-groq-3-lpx-the-low-latency-inference-accelerator-for-the-nvidia-vera-rubin-platform/).
14. [Zandieh et al., *TurboQuant*](https://arxiv.org/html/2504.19874v1) · [vLLM v0.21.0 TurboQuant configuration](https://docs.vllm.ai/en/v0.21.0/api/vllm/model_executor/layers/quantization/turboquant/).

---

## 15. Stack Links

**Up (deeper):**
- [Prefill_Decode_Disaggregation](05_Prefill_Decode_Disaggregation.md) -- roofline derivation, KV transfer mechanics, pool sizing formulas
- [KV_Cache](01_KV_Cache.md) -- per-token cost, PagedAttention, prefix caching, offloading
- [Networking_and_Interconnect](../L4_Systems_and_Interconnects/01_Networking_and_Interconnect.md) -- NVLink, InfiniBand, RoCE, GPUDirect RDMA
- [Batching_and_Scheduling](03_Batching_and_Scheduling.md) -- continuous batching, chunked prefill, admission control

**Down (higher level):**
- [Production_Architecture](15_Production_Architecture.md) -- end-to-end reference stack, capacity planning, cost modeling
- [Kubernetes_and_Orchestration](13_Kubernetes_and_Orchestration.md) -- GPU operator, MIG, topology-aware scheduling, HPA/KEDA

**Lateral:**
- [Modern_KV_Compression](02_Modern_KV_Compression.md) -- FP8/INT4 KV, MLA, Quest, MoBA
- [Speculative_Decoding](04_Speculative_Decoding.md) -- draft/verify, acceptance rate, composition with disaggregation
- [Inference_Frameworks](08_Inference_Frameworks.md) -- vLLM, SGLang, TRT-LLM feature comparison
