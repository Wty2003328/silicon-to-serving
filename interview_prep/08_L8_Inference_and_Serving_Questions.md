# L8 — Inference and Serving: Interview Questions

Consolidated interview Q&A and worked problems from every page in `L8_Inference_and_Serving/`, moved here to keep topic pages focused on concepts. Each section links back to its source page for full context.

---

## Agentic Inference — Serving Tool-Calling, Multi-Turn, Long-Horizon Workloads

*From [Agentic_Inference.md](../L8_Inference_and_Serving/11_Agentic_Inference.md)*

- **How does an agent session differ from chat?** Measure input, reused prefix, generated tokens and tool latency for every turn. A tool can append a long document while a later compaction drops old context.
- **How would you retain state?** Share exact prefixes, route with queue delay in mind and measure whether restoring an idle session costs less than recomputing it. Include the model and adapter version in the lookup.
- **Which phase needs capacity?** Compare uncached prompt work with concurrent generation. In the [llm-d 1.1 example](../L8_Inference_and_Serving/10_Disaggregated_Serving_2025.md#how-many-prefill-pods-do-we-need), prefix reuse changes the prefill target from four pods to one while the offered prompt rate stays fixed.
- **"Structured output at scale?"** → grammar → compressed token FSM, compiled per schema-hash off the hot path, masks overlapped with forward pass, jump-forward through forced tokens.

---

## Batching and Scheduling — Continuous Batching, Chunked Prefill, and Admission Control

*From [Batching_and_Scheduling.md](../L8_Inference_and_Serving/03_Batching_and_Scheduling.md)*

**Q: Static vs continuous batching -- what is the difference and why does it matter?**
A: A static cohort retains its membership until the batch ends. A continuous scheduler can refill freed slots between steps. Suppose two streams need 2 and 10 more steps. A waiting request can start after step 2 under continuous batching if there is enough KV space. It waits until step 10 under fixed membership.

**Q: What is prefill--decode interference?**
A: Prefill is compute-bound (tensor cores saturated); decode is bandwidth-bound (HBM streaming). Mixing a large prefill with decodes in one step makes the step take the prefill's compute time, causing a TPOT spike for every active decode sequence. Mitigated by chunked prefill, disaggregation, or prefill budget caps.

**Q: How does chunked prefill work and what does it cost?**
A: Reserve room for active decodes, then use the remaining token budget for prompt work. With 64 decodes and a 512-token budget, a 1,000-token prompt can run in chunks of 448, 448 and 104. Measure how this changes the new arrival's TTFT and the existing streams' inter-token gaps. [Sarathi-Serve example](../L8_Inference_and_Serving/10_Disaggregated_Serving_2025.md#13-sarathi-serve--chunked-prefill-as-an-alternative)

**Q: How would you determine max-batch for a 70B model on 8$\times$ H100?**
A: Check capacity and latency separately. Assume eight H100 SXM GPUs, balanced sharding, 140 GB of FP16 weights and a **post-overhead KV budget** of 350 GiB across the group.

1. [Llama 3 70B](https://arxiv.org/html/2407.21783v3) needs `2 × 80 × 8 × 128 × 2 = 327,680` bytes (320 KiB) of FP16 KV per token. At 4,096 tokens that is 1.25 GiB per sequence, or `350 / 1.25 = 280` resident sequences.
2. Suppose the group sustains 16 TB/s reading HBM. A 50 ms step allows 800 GB of reads. Subtract the weights and divide by 1.342 GB per sequence. The bandwidth-only ceiling is 491 sequences.
3. Memory binds first. At 280 sequences the cache is already full, so reserve generation space and replay at smaller batches. The bandwidth estimate omits compute and collectives. [KV budget walkthrough](../L8_Inference_and_Serving/01_KV_Cache.md#11-worked-problems)

**Q: What is preemption and when do you choose recompute vs swap?**
A: [vLLM V1](../L8_Inference_and_Serving/09_vLLM_Internals.md#35-preemption-decisions) can release a running request's block references, requeue it and recompute missing state on resume. Shared blocks stay live while other requests reference them. With offload configured, compare measured restore time against recomputing the uncached suffix.

**Q: How does admission control work?**
A: At each step, the scheduler evaluates whether a waiting request can be admitted by checking: (1) sufficient KV pool capacity for the prompt + expected output, (2) room in the per-step token budget for at least one prefill chunk, and (3) the TTFT deadline is achievable given current queue depth. If any check fails, the request is rejected (429), queued, or degraded.

**Q: Why is TPOT nearly flat as batch grows in the bandwidth-bound regime?**
A: Decode reads model weights once per step (fixed cost $\propto N$) plus per-sequence KV (grows linearly with $B$). At small $B$, weights dominate the read. Adding sequences adds KV bytes that are small relative to weights, so step time grows slowly. Batching is "nearly free" until KV reads approach the weight read volume.

**Q: What metrics belong on a serving dashboard?**
A: TTFT p50/p95/p99, TPOT p50/p95/p99, end-to-end latency by output-length bucket, throughput (req/s and tok/s), KV cache occupancy %, prefix cache hit rate, queue depth, admission rate, preemption rate, per-step token budget utilization, GPU SM utilization, HBM bandwidth utilization.

**Q: How would you handle a noisy neighbor sending 32K-prompt requests?**
A: (1) Cap per-step prefill budget so the prompt spreads across many steps. (2) Assign lower priority tier. (3) Apply per-tenant KV quota so one tenant cannot consume more than their share. (4) Isolate prefill to dedicated GPUs (disaggregation). (5) Rate-limit the tenant.

**Q: How does speculative decoding interact with scheduling?**
A: Reserve room to verify up to `K` draft tokens. Under ordinary speculative sampling a round accepts zero to `K` proposals and emits a correction or bonus token, giving one to `K + 1` output tokens unless generation stops early. The scheduler must reclaim rejected KV and share the step budget with prompt work. [Scheduling example](../L8_Inference_and_Serving/09_vLLM_Internals.md#37-speculative-tokens-and-scheduler-load)

---

## GPU Multi-Tenancy — MIG, MPS, Time-Slicing, and Fractional GPUs

*From [GPU_Multitenancy.md](../L8_Inference_and_Serving/12_GPU_Multitenancy.md)*

- **MIG or MPS?** A MIG GPU instance partitions compute and memory resources. Compute instances inside that GPU instance share its memory. MPS can cap active threads and allocations while clients still share bandwidth and L2. [Partitioning example](../L8_Inference_and_Serving/12_GPU_Multitenancy.md#2-mig-mechanics)
- **Can two MIG instances participate in tensor parallelism?** [NVIDIA documents experimental NCCL support starting in 2.31](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/deployment-considerations.html). Use distinct MIG instances per rank, a CUDA 13.0 or newer driver and `NCCL_MNNVL_ENABLE=0`. Check engine support, then measure collective latency before choosing TP.
- **What does a fractional claim buy?** Kubernetes 1.38 supports consumable capacity and partitionable devices. [NVIDIA GPU Operator 26.7](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/26.7/dra-intro-install.html) lists `ConsumableShares` and `DynamicMIG` as opt-in Alpha gates. Verify the driver configuration and the isolation each claim actually provides. [Placement exercise](../L8_Inference_and_Serving/13_Kubernetes_and_Orchestration.md#15-dra-in-kubernetes-138)
- **Latency and batch on one GPU?** Replay the latency-sensitive workload with and without the batch job. If shared memory traffic breaks p99 inter-token latency, test separate MIG GPU instances or dedicated GPUs.

---

## Inference Frameworks — vLLM, SGLang, TensorRT-LLM, and Beyond

*From [Inference_Frameworks.md](../L8_Inference_and_Serving/08_Inference_Frameworks.md)*

**Q: Compare vLLM and TensorRT-LLM. When would you pick each?**

A: In the [2026-12-27 release snapshot](../L8_Inference_and_Serving/08_Inference_Frameworks.md#release-snapshot-for-2026-12-27), vLLM 0.36.0 and TensorRT-LLM 1.3.0 both support PyTorch-backed execution. Hold model, quality, hardware and arrival trace fixed. Sweep load and compare the highest rate meeting both TTFT and TPOT targets. Check cache precision, kernels and warmup separately.

**Q: What is RadixAttention and why does it matter?**

A: SGLang indexes token paths in a radix tree. Suppose two prompts share 23 tokens. With a 16-token page requirement the cache can reuse one complete page. A token-granular layout could reuse all 23. Check the actual page size, eviction and routing before predicting savings. [RadixAttention](../L8_Inference_and_Serving/08_Inference_Frameworks.md#53-radixattention)

**Q: How does PagedAttention enable continuous batching?**

A: Each sequence has an independent block table over a global block pool. Sequences of different lengths grow independently without padding. The scheduler admits and evicts sequences without reshaping tensors. Without paging, ragged batching requires expensive padding or per-request memory regions.

**Q: What is NVIDIA Dynamo's role in the inference stack?**

A: [Dynamo 1.8.0](https://github.com/ai-dynamo/dynamo/releases/tag/v1.8.0) can run a sidecar beside vLLM, SGLang or TensorRT-LLM. The router weighs prefix reuse against load. A GPU hit and a host-memory hit can save equal prompt work but incur different restore costs. For a split request, the engine's transfer layer coordinates the KV handoff and NIXL can move the data. [Work the routing decision](../L8_Inference_and_Serving/08_Inference_Frameworks.md#73-what-is-a-prefix-in-cpu-memory-worth)

**Q: What does "structured output" mean and how is it implemented?**

A: Track the state of a grammar or schema. Before sampling, set disallowed token **logits** to negative infinity so their probabilities become zero. Advance the state with the chosen token. A syntactically valid tool call still needs argument validation.

**Q: Why is multi-LoRA serving non-trivial?**

A: Each LoRA adapter modifies projection weights differently. Naive per-request weight loading is slow. Fused multi-LoRA kernels (Punica, S-LoRA) handle a batch with mixed adapter IDs in one matmul by routing rows to the correct adapter weights. The engine must track adapter IDs per row and manage adapter caching.

**Q: How does the inference engine handle EOS?**

A: The sampler outputs the EOS token ID; the scheduler marks the sequence finished, emits the final output to the client, decrements refcounts on shared prefix blocks, frees the sequence's exclusive blocks, and opens the slot for a new request from the waiting queue.

**Q: What do you build ahead of time and what happens at startup?**

A: Identify the backend and artifact first. Legacy TensorRT engine workflows can serialize a prebuilt engine. The [TensorRT-LLM 1.3.0 example](../L8_Inference_and_Serving/08_Inference_Frameworks.md#64-versioned-deployment-example) loads a checkpoint through the PyTorch backend. Distinguish weight loading, kernel compilation, graph capture, first request and steady-state performance.

**Q: How would you debug a sudden TPOT regression in production?**

A: (1) Check if input distribution changed (longer prompts, bigger batch). (2) Inspect KV occupancy and prefix-cache hit rate. (3) GPU utilization from DCGM or Nsight — is the GPU compute-bound or memory-bound? (4) Compare engine version against the known-good baseline. (5) Check NCCL bus bandwidth (inter-node degradation). (6) Look for failure-mode regressions (NaN handling, synchronization barriers, sampling-path changes).

**Q: What is BitNet and how does it differ from quantization-based approaches?**

A: A BitNet b1.58 model learns ternary weights during training. In a simple dot product, weights `[1, 0, −1]` applied to inputs `[5, 7, 2]` give `5 − 2 = 3` before scaling. Real performance depends on packing and the CPU kernel. Check that the checkpoint matches the runtime. [BitNet implementation](../L8_Inference_and_Serving/08_Inference_Frameworks.md#114-performance-characteristics)

**Q: When would you NOT use a data-center inference framework?**

A: For single-user or offline operation, test a supported local runtime on the actual device. Check available memory, time to first token, sustained generation rate and energy per answer. Include the prompt length the user will actually send.

---

## Prefill/Decode Disaggregation — Different Rooflines, Different Hardware

*From [Prefill_Decode_Disaggregation.md](../L8_Inference_and_Serving/05_Prefill_Decode_Disaggregation.md)*

**Q: When can prefill/decode disaggregation improve throughput?**
A: A long prefill in a mixed batch can stretch every active stream's next token gap. Splitting the phases lets them use different batch sizes and placements. Test whether the improvement in joint latency attainment justifies a second queue and a KV transfer. [DistServe walkthrough](../L8_Inference_and_Serving/10_Disaggregated_Serving_2025.md#12-distserve-placement-for-goodput)

**Q: What is the cost of disaggregation?**
A: For a 4,096-token Llama 3 70B prompt with FP16 KV, shipping 1.25 GiB at an effective 25 GB/s takes 53.7 ms before overlap or startup. Locate that delay in TTFT or the first decode gap according to which worker emits token one. [Timing example](../L8_Inference_and_Serving/10_Disaggregated_Serving_2025.md#9-slo-accounting-with-disaggregation)

**Q: How do you size the prefill and decode pools?**
A: Divide locally computed prompt tokens/s by measured prefill capacity per replica. For decode, check output demand, running and queued requests, KV occupancy and inter-token latency. Size each pool at the target latency and round up to whole replicas. [Uncached traffic example](../L8_Inference_and_Serving/10_Disaggregated_Serving_2025.md#how-many-prefill-pods-do-we-need)

**Q: What is NIXL?**
A: The NVIDIA Inference Xfer Library moves data between memory regions. With Dynamo's UCX backend, inspect whether a transfer used CUDA IPC, RDMA or TCP. Compare payload bytes divided by transfer time with a local baseline. [Dynamo 1.8 transport guide](https://docs.nvidia.com/dynamo/v1.8.0/knowledge-base/modular-components/nixl/transports-and-backends)

**Q: How does layer-pipelined KV transfer work?**
A: Start each layer's copy as its prefill finishes. In a [four-layer example](../L8_Inference_and_Serving/10_Disaggregated_Serving_2025.md#52-layer-pipelined-transfer) with 10 ms compute and 2 ms copy per layer, copies finish at 12, 22, 32 and 42 ms. Prefill ends at 40 ms. A decoder waiting for all layers sees a 2 ms tail.

**Q: When would you NOT disaggregate?**
A: Keep the coupled pool when it meets both latency goals at lower cost per qualifying output token. Try chunked prefill before paying for another model replica, another queue and a transfer.

**Q: How does disaggregation interact with speculative decoding?**
A: A decoder can draft and verify once it has the needed context. Check whether the engine supports the chosen connector and draft method together. Account for draft state, verification slots, extra KV and how quickly the prefill pool can supply new streams.

**Q: What happens when a decode instance fails mid-generation?**
A: A failed worker may leave an incomplete stream. Check whether state can be restored. Otherwise, rebuild from the prompt and available output tokens. Decide how the client handles repeated text and any tool calls already executed before retrying.

**Q: How do you maintain prefix cache hit rate across a prefill pool?**
A: Affinity routing (hash the prefix to a fixed instance), replicate hot prefixes across instances, or use a global KV pool (Mooncake approach). Tradeoff: simplicity vs. hit rate vs. memory overhead.

**Q: What does Splitwise propose?**
A: [Splitwise](https://www.microsoft.com/en-us/research/publication/splitwise-efficient-generative-llm-inference-using-phase-splitting/) separates prompt computation and generation so each can use different hardware. Compare homogeneous and heterogeneous placements under one budget. A cheaper decode machine is useful only if the interconnect can sustain the handoff rate.

---

## Production Architecture — Reference Stack, Capacity Planning, and Failure Modes

*From [Production_Architecture.md](../L8_Inference_and_Serving/15_Production_Architecture.md)*

**Q: Design an inference platform for 100K RPS serving 70B.**

A: Use the [production chapter's example](../L8_Inference_and_Serving/15_Production_Architecture.md) as a **toy replay**. A TP=8 replica delivering 12,000 output tokens/s while handling the matching prompts at the target latency sustains 60 requests/s for 200-token answers. For 100,000 requests/s across three equal regions, provision `ceil(100,000 × 1.20 / (3 × 60)) = 667` replicas per region including 20% extra capacity. That is 2,001 replicas or **16,008 GPUs**. At an assumed 3.50 dollars per GPU-hour, GPU cost is 56,028 dollars/hour. Losing a region leaves 80,040 requests/s of capacity. Provide more reserve or shed load if region loss is in scope.

**Q: GPU OOM just fired. Walk through your response.**

A: Identify the failing worker and allocation phase. Compare free device memory, KV occupancy, batch shape and peak workspace with the last healthy run. A high KV reading alone cannot identify the failed allocation. Limit admissions while testing lower sequence and token budgets, then replay the triggering trace.

**Q: Rollback with zero downtime?**

A: Keep a healthy old pool with spare capacity. Route a canary share of new requests to the replacement, compare quality and latency, and switch new admissions back on regression. Drain active streams before retiring a pool. Test the rollback path while both versions are live.

**Q: Most cost-efficient 405B serving?**

A: Establish a baseline cost per million qualifying tokens at fixed quality. Change one factor at a time, such as weight precision, speculative decoding or prefix reuse, then replay the combination. A shorter decode step has less value once prefill or routing limits throughput.

**Q: Prevent noisy tenant from degrading SLO for others?**

A: (1) Edge rate limiting: per-tenant tokens/min cap, 429 on excess. (2) Router: weighted fair queueing proportional to tier. (3) Engine: priority preemption — low-priority sequences evicted for high-priority arrivals.

