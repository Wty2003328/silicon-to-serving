# System Design Interview

How to approach AI-infra system design questions. Covers the framework you should run for any prompt, seven fully worked example designs (LLM serving, training cluster, RAG, agent orchestrator, multi-modal pipeline, eval harness, RLHF/GRPO training), the numbers you must memorize, and the failure modes that kill candidates.

**Prerequisites**: All preceding pages, especially [Production_Architecture](../L8_Inference_and_Serving/15_Production_Architecture.md), [Inference_Frameworks](../L8_Inference_and_Serving/08_Inference_Frameworks.md), [Distributed_Training](../L7_Training_Stack/03_Distributed_Training.md).

---

## 1. The 7-Step Framework

When a system design question lands, run these steps out loud.

1. **Clarify the problem.** Scope, scale, SLOs, must-haves vs nice-to-haves, multi-tenant or single, data residency. Don't skip — the actual problem is rarely what the prompt says.
2. **Estimate the load.** RPS, tokens/sec, peak vs steady, prompt/output length distributions, growth.
3. **Pick the model & hardware.** Size, precision, target tokens/sec per GPU, fleet size from capacity math.
4. **Lay out the architecture.** Edge / router / engine / storage / observability tiers. Draw it.
5. **Walk a request through.** End-to-end. Forces you to surface gaps in step 4.
6. **Discuss tradeoffs.** Why this disaggregation choice? Why this batch size? Why not the alternative?
7. **Talk about failures, scaling, and ops.** What breaks? How do you detect? How do you recover? What's the on-call life?

Most candidates rush to step 4. Strong candidates spend ~30% of the interview on 1–3.

---

## 2. Hardware figures and sizing assumptions

| Quantity | Value |
|----------|-------|
| [H100 SXM](https://www.nvidia.com/en-us/data-center/h100/) dense tensor peaks | About 989 TFLOPS FP16, 1,979 TFLOPS FP8 |
| H100 SXM HBM3 | 80 GB at 3.35 TB/s |
| H100 SXM ridge (FP16) | 989 / 3.35 ≈ 295 FLOP/B |
| DGX B200 HBM | 180 GB per GPU at 8 TB/s ([system specifications](https://docs.nvidia.com/dgx/dgxb200-user-guide/introduction-to-dgxb200.html)) |
| [DGX B200 FP8](https://www.nvidia.com/en-us/data-center/dgx-b200/) | 72 PFLOPS sparse across eight GPUs → 4.5 PFLOPS dense per GPU |
| H100 SXM NVLink | 900 GB/s aggregate bidirectional per GPU |
| [GB200 NVL72 NVLink](https://www.nvidia.com/en-us/data-center/gb200-nvl72/) | 1.8 TB/s aggregate per Blackwell GPU |
| [Vera Rubin NVL72 NVLink](https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/) | 3 TB/s per Rubin GPU, 216 TB/s across 72 GPUs |
| [Rubin HBM4](https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/) | 288 GB at 19.2 TB/s per GPU |
| NDR InfiniBand | 400 Gb/s = 50 GB/s |
| XDR InfiniBand | 800 Gb/s = 100 GB/s |
| PCIe Gen5 x16 | About 64 GB/s per direction before overhead |
| Llama-3-70B params | 70B → 140 GB FP16, 70 GB FP8 |
| [Llama 3 70B](https://arxiv.org/html/2407.21783v3) FP16 KV/token | 2 × 80 × 8 × 128 × 2 = 327,680 B (320 KiB) |
| Llama 3 8B FP16 KV/token | 2 × 32 × 8 × 128 × 2 = 131,072 B (128 KiB) |
| [DeepSeek-V3](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/config.json) two-byte MLA cache/token | 61 × (512 + 64) × 2 = 70,272 B (68.625 KiB) |

These are full-model KV payloads before sharding, replication, padding and runtime overhead. [Work through the cache budget](../L8_Inference_and_Serving/01_KV_Cache.md#11-worked-problems). Use the measured replica rate for each workload and state any assumptions for utilization or price.

For full derivations see [Memory_Hierarchy_and_Roofline](../L3_Microarchitecture/03_Memory_Hierarchy_and_Roofline.md), [GPU_Architecture](../L3_Microarchitecture/02_GPU_Architecture.md), [Networking_and_Interconnect](../L4_Systems_and_Interconnects/01_Networking_and_Interconnect.md).

---

## 3. Worked Design 1: "Design an LLM API Service"

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TD
    classDef edge fill:#f9f,stroke:#333,stroke-width:1px
    classDef router fill:#bbf,stroke:#333,stroke-width:1px
    classDef engine fill:#bfb,stroke:#333,stroke-width:1px
    classDef storage fill:#fbb,stroke:#333,stroke-width:1px

    Client((Client)):::edge --> LB[Load Balancer / TLS]:::edge
    LB --> Router[Frontend Router\nprefix-cache<br/>lookup\ntokenize]:::router
    Router --> PP[Prefill Pool\nvLLM / TRT-LLM]:::engine
    Router --> DP[Decode Pool\ncontinuous batching]:::engine
    PP -->|KV transfer| DP
    DP -->|SSE stream| Client
    Router --> ModelReg[Model Registry\n+ LoRA Store]:::storage
    PP --> KVStore[Optional shared KV cache]:::engine
    DP --> KVStore
    Obs[Prometheus + DCGM\n+ OTel]:::storage -.-> Router
    Obs -.-> PP
    Obs -.-> DP
```

### Clarify

- Models: Llama-3 family + a few finetunes? Confirm one model or many.
- SLO: chat tier (TTFT 500ms, TPOT 50ms) and batch tier (high throughput, lax latency).
- Scale: target peak RPS, e.g., 10K.
- Multi-tenant. Per-tenant rate limits.
- Streaming responses required.
- Geographic: US + EU regions for residency.

### Estimate

1. Assume 10,000 requests/s at peak, each with 200 input and 200 output tokens. That offers 2 million prompt tokens/s and 2 million generated tokens/s. Keep those counters separate.
2. Start with a coupled baseline. Suppose an eight-H100 TP=8 replica of a 70B FP8 model sustains 12,000 **output** tokens/s while processing that prompt mix within the latency targets. This is a [capacity-planning assumption](../L8_Inference_and_Serving/15_Production_Architecture.md). Divide by 200 output tokens per request to get 60 requests/s per replica.
3. `ceil(10,000 / 60) = 167` replicas need **1,336 GPUs**. Provisioning 20% extra capacity means `ceil(12,000 / 60) = 200` replicas or 1,600 GPUs. Size each region separately if traffic cannot cross regions.
4. If cache hits cover 60% of incoming **prompt tokens**, local prompt work falls to 800,000 tokens/s. Output demand remains 2 million tokens/s. Rerun the coupled baseline and the split design below. The hit rate alone cannot predict how many replicas are saved.

### Hardware

- Use eight H100 SXM GPUs per baseline node and NDR InfiniBand across nodes. Compare the handoff cost at the chosen placement with a colocated run.
- Storage: S3 for cold weights, NVMe per node for hot, regional CDN for downloads.

### Architecture

(Cribbed from [Production_Architecture](../L8_Inference_and_Serving/15_Production_Architecture.md).)

- Edge: TLS, WAF, auth, rate limit, anycast routing to nearest region.
- Frontend / Router: tokenize, choose model, locality-aware backend selection.
- Replay the coupled baseline and the split alternative shown above on the same traffic. Include queueing, handoff time and per-role GPU counts.
- Storage: model registry, LoRA store, log/audit pipeline.
- Observability: Prometheus + DCGM + OTel.

### Walk a request

Authenticate the request, check admission limits and select the model. Tokenize, look up reusable prefixes and choose a worker. In the split design, send missing prompt work to prefill and transfer the KV to decode. Trace the first token, first gap and subsequent server-sent events.

### Tradeoffs

- Compare the [versioned engine paths](../L8_Inference_and_Serving/08_Inference_Frameworks.md#release-snapshot-for-2026-12-27) at equal quality, batch policy and hardware. Record the selected kernels.
- Count requests meeting both latency objectives under each placement. A split can lose to a coupled pool when the first decode gap grows. [DistServe replay](../L8_Inference_and_Serving/10_Disaggregated_Serving_2025.md#12-distserve-placement-for-goodput)
- For speculative decoding, measure emitted tokens per verification cycle and total cycle time including draft work. Recheck at peak concurrency.

### Failures

- Replica crash → liveness probe restart, requests rerouted. Client sees retry.
- Hot LoRA causes thrashing → pin, replicate, or warm-pool.
- Region loss requires spare capacity and a permitted failover region. Shed excess load when either is unavailable.

---

## 4. Worked Design 2: "Train a 70B Model on 1024 GPUs"

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TB
    classDef compute fill:#bfb,stroke:#333,stroke-width:1px
    classDef network fill:#bbf,stroke:#333,stroke-width:1px
    classDef storage fill:#fbb,stroke:#333,stroke-width:1px

    subgraph Cluster["1024 H100 Cluster (128 nodes)"]
        direction TB
        subgraph Node["8-GPU Node (TP=8, NVLink)"]
            G0[GPU 0]:::compute
            G1[GPU 1]:::compute
            G2[GPU 2]:::compute
            G7[GPU 7]:::compute
        end
        IB[NDR InfiniBand\n400 Gb/s]:::network
        Node --- IB
    end

    DP[Data Parallel\nFSDP /<br/>ZeRO-3\nDP=128]:::compute
    IB --- DP

    Lustre[Lustre / WekaFS\n30 TB dataset\n200<br/>TB checkpoints]:::storage
    DP ---|stream shards| Lustre

    DCP[Async Checkpoint\nto S3 / GCS]:::storage
    Lustre --> DCP
```

### Clarify

- Goal: pretrain or fine-tune?
- Data scale: 15T tokens for full pretrain.
- Hardware: 1024 H100 across 128 nodes? Yes.
- Time budget: 30 days.
- Checkpoint cadence + storage.

### Capacity & Time

- 70B params; FLOPs/token ≈ 6 · 70e9 = 4.2e11.
- 15T tokens × 4.2e11 = 6.3e24 total FLOPs.
- At 50% assumed model FLOPs utilization, `1,024 × 989 TFLOPS × 0.5 = 506.37 PFLOPS`.
- `6.3 × 10²⁴ / (506.37 × 10¹⁵)` seconds is about **144 days**. A 30-day run needs about 4.8 times the sustained throughput.
- Even assuming the same utilization at the 1,979 TFLOPS FP8 peak, this takes about **72 days**. To meet the deadline, change the GPU budget, model size or token count. Include checkpointing and recovery time.

### Parallelism

- TP=8 within each 8-GPU node (NVLink).
- DP=128 across nodes (FSDP / ZeRO-3).
- PP=1 (model fits with TP=8 + ZeRO-3).
- Sequence parallel + selective recomputation.

### Network

- NDR IB across nodes; rail-optimized topology.
- Verify NIC placement and sustained collective bandwidth across the 128 nodes. Include exposed communication in the utilization estimate.

### Storage

- Dataset: 15T tokens × 2 bytes ≈ 30 TB (on Lustre / WekaFS).
- Checkpoints: 1.1 TB each, hourly + on-demand. 24/day. Async DCP. 200 TB checkpoint store.

### Failures

- Per-day GPU failure rate ~1 in 1000 = 1/day expected on 1024.
- Spare nodes; restart from last checkpoint.
- Watchdog on step time to detect hangs / stragglers.

### Hyperparameters

- BF16 + FP8 forward (Transformer Engine). FP32 master weights.
- AdamW; LR cosine schedule, 4K warmup, peak 3e-4.
- Global batch 4M tokens (microbatch=2, accum=16, DP=128, seq=8192 → matches).
- Gradient clip 1.0.

---

## 5. Worked Design 3: "Build a RAG System"

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TD
    classDef user fill:#f9f,stroke:#333,stroke-width:1px
    classDef embed fill:#bbf,stroke:#333,stroke-width:1px
    classDef search fill:#bfb,stroke:#333,stroke-width:1px
    classDef llm fill:#fbb,stroke:#333,stroke-width:1px

    Q((User Query)):::user --> Emb[Embedding Model\nBGE / E5\n~1ms]:::embed
    Emb --> VDB[Vector DB\nHNSW / FAISS\n~10ms]:::search
    VDB --> RR[Reranker\nCross-Encoder\n~20ms]:::search
    DocStore[Doc Chunk Store\n100M docs]:::search --> VDB
    RR --> Prompt[Prompt Template\n+ retrieved chunks]:::llm
    Q --> Prompt
    Prompt --> LLM[vLLM / TRT-LLM\nTTFT ~500ms]:::llm
    LLM -->|stream| A((Answer)):::user
```

### Clarify

- Corpus size: 100M docs.
- QPS target.
- Freshness: real-time or daily refresh?
- Multi-tenant per-corpus or unified?
- Latency budget for retrieval vs generation.

### Architecture

```ascii-graph
query → embed (1ms) → vector search (10ms) → rerank (20ms) →
        retrieve docs → prompt template → LLM (TTFT 500ms) → stream
```

- Embedding model: BGE / E5 / OpenAI text-embedding-3, on a smaller GPU pool (one A10/L4 per replica).
- Vector DB: FAISS / Pinecone / Weaviate / Milvus. HNSW for ANN.
- Reranker: cross-encoder on smaller GPU pool.
- LLM: vLLM/TRT-LLM as before.

### Capacity

- 100M docs × 1024-dim FP16 embedding = 200 GB. Sharded across vector DB nodes.
- Index update path: nightly batch reindex + incremental updates via streaming.

### Tradeoffs

- HNSW (fast, RAM-bound) vs IVF-PQ (compressed, slightly slower).
- Reranker (better quality, +20ms TTFT) vs no rerank.
- Long context (drop chunks into prompt) vs many short retrievals (cheaper).
- Generate before retrieve ("fusion-in-decoder") for some workloads.

### Caching

- Query → embedding cache (hash-based).
- Query + retrieved → answer cache (TTL).
- Document chunks → KV prefix cache in inference engine for hot docs.

### Failures

- Embedding model down → answer without retrieval (fallback prompt) or 503.
- Vector DB shard down → query other replicas; rebuild from snapshot.
- LLM slow → degrade to smaller model.

---

## 6. Worked Design 4: "Agent Orchestration Platform"

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TB
    classDef llm fill:#bbf,stroke:#333,stroke-width:1px
    classDef tool fill:#bfb,stroke:#333,stroke-width:1px
    classDef state fill:#fbb,stroke:#333,stroke-width:1px

    Orch[Orchestrator\nstate machine per run]:::state
    LLM[LLM Tier\nvLLM / TRT-LLM]:::llm
    State[(Redis / Postgres\nagent state)]:::state
    Sandbox[Tool Sandbox\nFirecracker / Docker]:::tool
    Registry[Tool Registry\nJSON schema]:::tool

    Orch -->|decide| LLM
    LLM -->|tool call JSON| Orch
    Orch -->|validate + dispatch| Registry
    Registry --> Sandbox
    Sandbox -->|result| Orch
    Orch -->|observe| LLM
    Orch --- State
    Store[Object Store\ntranscripts]:::state --- State
```

### Clarify

- Agents: tool-calling LLM loops? Multi-agent communication?
- Tool latency: ms to seconds.
- Streaming UX or batch?
- Persistence: agent state must survive restarts.

### Architecture

- LLM tier (as before).
- Tool execution tier: sandboxed runtime per call (Firecracker / Docker / V8 isolate).
- Agent state: Redis / Postgres for short term; object store for transcripts.
- Orchestrator: schedules each step in the agent loop (decide → call tool → observe → decide …).
- Concurrency: each agent run is its own state machine; many concurrent.

### Latency Budget per Step

- LLM call (500ms TTFT + 50 ms·N decode tokens).
- Tool call (10 ms to 30 s — bounded by timeout).
- Total step: 1–5s typical.

### Tool Calling Engine

- LLM emits structured tool calls (JSON schema, grammar-constrained).
- Orchestrator validates against tool registry, dispatches to tool tier, returns result to LLM context.

### Persistence

- Each agent run has a persistent context (transcript). Token-bounded; summarize old steps when context blows.
- Resumable across restarts via state checkpoint.

### Tradeoffs

- ReAct-style loop (LLM-driven control) vs rigid DAG (predictable, less flexible).
- Single-LLM agents vs multi-agent (more capable, harder to debug, ratelimit risk).
- Synchronous tool calls vs async (parallelize independent ones).

### Failures

- Tool timeout → return error to LLM, let it decide next step.
- LLM safety classifier blocks → ask user / abort.
- Infinite loop (LLM keeps calling same tool) → step counter + human-in-loop escalation.

---

## 7. Worked Design 5: "Multi-Modal Inference Pipeline"

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TD
    classDef vision fill:#bbf,stroke:#333,stroke-width:1px
    classDef llm fill:#bfb,stroke:#333,stroke-width:1px
    classDef cache fill:#fbb,stroke:#333,stroke-width:1px

    Img[Image Input]:::vision --> ViT[ViT Encoder<br/>24 × 24 patches]:::vision
    ViT --> Proj[Linear Projection\n→ LLM token<br/>space]:::vision
    Txt[Text Input]:::llm --> Tok[Tokenizer]:::llm
    Proj --> Ctx[LLM Context\nimage + text tokens]:::llm
    Tok --> Ctx
    Ctx --> Dec[LLM Decoder\nvLLM / TRT-LLM]:::llm
    Dec --> Out((Text Output)):::llm

    ImgCache[(Image Token Cache\nhash → encoded<br/>tokens)]:::cache -.-> Proj
    KVCache[(KV Prefix Cache\nimage-prefix)]:::cache -.-> Dec
```

### Clarify

- Input modalities: image, audio, video?
- Output: text only or also audio/image?
- Model: VLM (single model) or pipeline (encoder + LLM)?
- Latency budget.

### Architecture

```ascii-graph
Input image → ViT encoder → image tokens →
                                          --> LLM context --> text out
Input text → tokenizer → text tokens   →
```

For VLM (Llava-style): vision encoder runs on the image, projects into LLM token space, prepended to text.

### Capacity

- **Count positions.** Assume a 336 × 336 image, 14 × 14 non-overlapping patches, no extra class token and one projected vector per patch. This yields `(336 / 14)² = 576` image positions. A 224 × 224 input with 16 × 16 patches would give 196.
- **Trace the two payloads.** For a toy 70B decoder with width 8,192, BF16 projected embeddings occupy `576 × 8,192 × 2 = 9 MiB`. In a decoder that prepends these positions to text, they extend the ordinary attention context.
- **Budget KV.** With Llama 3 70B's FP16 GQA layout, `576 × 320 KiB = 180 MiB` per image prefix. A hundred unshared prefixes occupy **17.58 GiB** before text or generated tokens. The KV payload is 20 times as large as the projected embeddings. [Encoder and KV handoffs](../L8_Inference_and_Serving/10_Disaggregated_Serving_2025.md#which-boundary-does-an-image-cross)

### GPU Allocation

- Test a colocated encoder and a separate encoder pool against the same TP=8 decoder. Check head divisibility and engine support before reserving one GPU out of an eight-way decoder group.
- Measure image preprocessing, encoder queueing, embedding transfer, prompt processing and first decode gap separately.

### Caching

- **Embedding reuse.** Key on image content, preprocessing, encoder and projector versions. An embedding hit can skip encoding even if the surrounding prompt changes.
- **KV reuse.** Match all preceding positions as well as the image and model identity. Changing the system prompt can invalidate the image's KV even when embeddings are reusable.
- **Capacity.** At 180 MiB per distinct image prefix, 10,000 entries require `1,800,000 MiB / 1,048,576 ≈ 1.717 TiB`. Compare restore cost with prefill before moving this cache to host memory.

### Streaming

- Image arrives → encode → kick off LLM with image prefix while still uploading? Possible if streaming upload is supported.

---

## 8. Worked Design 6: "Eval Harness for LLM Quality"

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TB
    classDef runner fill:#bbf,stroke:#333,stroke-width:1px
    classDef data fill:#bfb,stroke:#333,stroke-width:1px
    classDef score fill:#fbb,stroke:#333,stroke-width:1px

    Scheduler[Eval Scheduler\ncommit-triggered /<br/>periodic]:::runner
    Scheduler --> MU[Model Under Test\nvLLM / TRT-LLM]:::runner
    Scheduler --> DL[Dataset Loader\nMMLU / GSM8K /<br/>custom]:::data
    DL -->|stream prompts| MU
    MU -->|completions| Judge[Scoring Engine\nexact-match /<br/>LLM-as-judge]:::score
    Judge --> Agg[Metric Aggregator\nper-bench scores]:::score
    Agg --> Dash[Dashboard / Regression Alert]:::score
    Cache[(Result Cache\nprompt-hash →<br/>completion)]:::data -.-> DL
```

### Clarify

- Benchmarks: MMLU, GSM8K, HumanEval, MT-Bench, custom.
- Continuous (per commit) or periodic.
- Scale: thousands to millions of eval examples.
- Reproducibility requirements.

### Architecture

Eval runner →
- Loads model under test (vLLM/TRT-LLM).
- For each benchmark dataset:
- Streams prompts.
- Records completions.
- Scores via reference / judge.
- Aggregates scores; logs to dashboard.

### Capacity

- **Toy evaluation replay.** Suppose 14,000 questions each trigger four independent 100-token completions. That is 5.6 million generated tokens. At an assumed 12,000 output tokens/s per eight-GPU replica on this workload, generation takes `5,600,000 / 12,000 ≈ 467` seconds, about 7.8 minutes. Two equally loaded replicas take about 3.9 minutes. Scoring existing answer choices by likelihood has a different cost.
- **Larger run.** A million prompts at 200 generated tokens each need 200 million output tokens. With eight replicas sustaining 12,000 tokens/s each, this takes about 34.7 minutes before setup and judging.
- **Parallel run budget.** Four eight-GPU nodes can host four such replicas. Decide whether to share them across jobs or shorten the longest job. Include model startup, evaluator time and retries in the deadline.

### Tradeoffs

- **Batch size.** At 200 resident positions per sequence, a batch of 256 uses `256 × 200 × 320 KiB = 15.625 GiB` of FP16 KV across a 70B replica. At 1,024 sequences that rises to 62.5 GiB. Include prompt **and** generated positions. Doubling resident length doubles the payload. Add weights and workspace before testing throughput.
- **Greedy (temp=0) vs sample-N**: greedy is deterministic and 1× cost. Sample-N (N=5-10) catches stochastic failures but multiplies cost N×. Pragmatic: greedy for CI, sample-N for nightly full regression.
- **Judge model size**: LLM-as-judge with 70B is reliable but expensive (eval-on-eval). Use 8B judge for CI, 70B judge for release gates. Human spot-check 1-2% of borderline cases.

### Determinism

- Fix sampling: temperature=0 or seed-pinned.
- Pin model checkpoint, tokenizer, engine version.
- Per-eval cache results so re-runs are cheap.

### Judge

- For open-ended outputs: LLM-as-judge with another model. Risks (judge bias) → use multiple judges, human spot-check.
- For closed-ended: exact match, F1, BLEU, pass@k.

### Failures

- Eval engine OOM on long prompts → cap input length.
- Judge LLM disagreement on borderline answers → human review pipeline.
- Score drift after engine upgrade → bisect.

---

## 9. Worked Design 7: "RLHF/GRPO Training Infrastructure"

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TB
    classDef policy fill:#bbf,stroke:#333,stroke-width:1px
    classDef reward fill:#bfb,stroke:#333,stroke-width:1px
    classDef train fill:#fbb,stroke:#333,stroke-width:1px

    subgraph GenCluster["Generation Cluster (FP16/BF16)"]
        PM[Policy Model\n70B, vLLM engine]:::policy
        PM -->|K=16 responses\nper prompt| Responses[Response Batch\n16 × 4096 tokens]:::policy
    end

    subgraph RewardCluster["Reward + Training Cluster (FP8)"]
        RM[Reward Model\n8-70B]:::reward
        RM -->|per-response score| Adv[Advantage Computation\nGRPO group<br/>stats]:::reward
        Adv --> PG[Policy Gradient Update\nPPO / GRPO<br/>loss]:::train
        Ref[Reference Model\nfrozen]:::policy
        Ref -->|KL penalty| PG
    end

    Prompt[Prompt Batch\n1024 prompts]:::train --> PM
    Responses --> RM
    PG -->|weight sync| PM

    WS[Fast Weight Sync\nNVLink /<br/>IB\n~seconds]:::train -.->|updated weights| PM
```

### Clarify

- Algorithm: GRPO (Group Relative Policy Optimization) — no separate critic model. PPO variant with group-based advantage estimation.
- Policy model size: 70B. Reward model: 8B or same-size.
- Generation parameters: K=16 responses per prompt, max output 4096 tokens.
- For this toy budget, assign 16 H100 GPUs to generation and a separate 16 to training. Each group uses two eight-GPU nodes.

### The Inference-Inside-Training Problem

GRPO samples several answers from a policy for each prompt and compares rewards within each group. The training pass consumes the sampled trajectories. Track the policy version, actual generated lengths and which tokens participate in the loss. A slow sampling loop can hold up the next update.

### Capacity Math

1. **Generation.** At 1,024 prompts, 16 completions each and 4,096 tokens per completion, the cap is 67,108,864 generated tokens. If every completion reaches the cap and the generation group sustains 24,000 tokens/s, sampling takes about 46.6 minutes.
2. **Training.** Approximate one dense forward and backward pass on those completion tokens by `6 × 70 billion = 420 GFLOP/token`. This gives `2.82 × 10¹⁹` FLOPs. At `16 × 1,979 TFLOPS × 0.5 = 15.83 PFLOPS` of assumed sustained FP8 compute, this is about 29.7 minutes. Add prompt processing, scoring, reference passes and extra update epochs when applicable.
3. **End to end.** In a simplified serial run, assume two additional minutes per step. That gives 78.3 minutes per step, or about 27.2 days for 500 steps. Measure the actual phase times and idle time before doubling either GPU pool.

### Infrastructure Design

- **Generation cluster**: runs vLLM in BF16/FP16 for generation quality (FP8 quantization can degrade sample diversity). Continuous batching, prefix caching for shared prompts. This cluster is sized for token throughput.
- **Training cluster**: runs FP8 for throughput via Transformer Engine. FSDP/ZeRO-3 sharding across nodes. This cluster is sized for FLOPs.
- **Weight sync.** A full BF16 policy snapshot is about 140 GB. At a measured one-way 40 GB/s, one serialized transfer takes 3.5 seconds before fan-out and loading. Publish a new policy version only after all participating ranks are ready.
- **vLLM-inside-training pattern**: frameworks like OpenRLHF and TRL wrap vLLM as the generation backend. The training framework (PyTorch FSDP) owns the weight update loop; vLLM serves as a black-box token generator, receiving weight updates via shared memory or parameter broadcast.

### Tradeoffs

- **GRPO vs PPO.** GRPO avoids a learned critic by comparing multiple responses to each prompt. Measure the extra sampling work against the critic training and memory avoided.
- **Shared vs separate clusters.** Sharing GPUs can reduce idle time but requires switching between inference and training state. Separate groups can overlap work if the update policy permits it. Account for staleness.
- **Online vs offline generation**: online (generate fresh each step) is standard for RLHF. Offline (pre-generate, reuse) saves compute but stale data hurts policy quality.

### Failures

- **Generation OOM**: large K × batch × max_output inflates KV cache. Mitigation: chunk generation into micro-batches, cap max_output per response.
- **Weight sync stalls**: network hiccup delays update propagation → stale policy generates lower-quality samples. Timeout + skip generation with stale weights + alert.
- **Reward model collapse**: if reward model is trained alongside policy, it can overfit to current policy behavior. Mitigation: freeze reward model checkpoints, periodic human evaluation.
- **NaN loss from advantage explosion**: group advantage computation can spike. Gradient clip (max_norm=1.0) + advantage normalization per group.

---

## 10. Common Tradeoff Axes

These appear in every design.

| Axis | Sketch |
|------|--------|
| Latency vs throughput | Increase batch size and watch token gaps. Test separate prefill and decode queues if interference dominates. |
| Quality vs cost | Replay the task at a fixed quality threshold and count cost per passing answer. |
| Generality vs efficiency | One model for all vs specialized models per task. Most products land on a small palette of tier-sized models. |
| Build vs buy | Run vLLM yourself vs pay for managed (Bedrock, Together, Anyscale). Buy until hitting scale or compliance pain. |
| Open-source vs closed | Llama-3 / Qwen / DeepSeek vs GPT/Claude. Open gives control + cost; closed gives quality + ops simplicity. |
| Sync vs async | Streaming is sync (kept connection); batch/agent flows async. Streams are state-heavy. |
| Stateless vs stateful | Engines are stateful (KV). Frontends/routers should be stateless for HA. |

---

## 11. Failure Modes That Kill Candidates

- **Jumping to the architecture** without clarifying scale, SLO, multi-tenancy.
- **Vague capacity numbers** ("a lot of GPUs") instead of math.
- **Ignoring failures** — assuming everything works, no replication, no checkpoint.
- **Forgetting observability** — "how would you know if it's broken?"
- **Hand-waving tradeoffs** — "we'd use vLLM" without saying why over TRT-LLM.
- **Designing for max scale on day one** — over-engineering. Mention "start with X, evolve to Y at Z scale."
- **Mixing layers** — putting load balancing inside the engine, putting model logic in the router.
- **Not computing SLO budget** — answering "TPOT 50ms" without checking if your batch size + KV math allows it.

---

## 12. Strong Closing Habits

- Restate the SLOs you're hitting.
- Sketch the next 3–6 month roadmap (autoscaling improvements, FP4 rollout, regional expansion).
- Acknowledge unknowns ("if traffic is spikier than estimated we'd need …").
- Ask the interviewer about a specific area you want to deepen.

---

## 13. Practice Prompts

Try these in 45 minutes each:

1. Design a system to serve a 405B MoE model with 10K concurrent users and TTFT < 1s.
2. Train a 13B model on 64 H100s in a research lab; design the cluster.
3. Build a real-time voice agent (audio-in, audio-out, < 500ms turn latency).
4. Design a structured-output JSON-extraction service over a 70B model with strict schema.
5. Design a fine-tuning service that lets users upload data, kicks off LoRA training, deploys for inference.
6. Multi-region deployment with sub-200ms TTFT for users in NA/EU/Asia.
7. RAG over 10B documents, refreshed hourly.
8. RLHF training pipeline with online sampling for GRPO at the scale of DeepSeek.

For each: run the 7-step framework, write down the numbers, draw the boxes, talk through failures.

---

## 14. Common Interview Questions

**Q: An interviewer asks "how would you design ChatGPT-style serving?" — what do you do first?**
A: Clarify scope: what scale? Single model or family? SLO targets? Multi-tenant? Then estimate load (RPS, tokens/sec). Only then start drawing components.

**Q: How do you decide between vLLM, TRT-LLM, and a custom engine?**
A: Start with a supported engine and replay your expected request mix at the target model quality. Measure the highest offered rate that satisfies both TTFT and TPOT. Consider custom work when you can point to the limiting component and show the gain under the same conditions. [Worked serving comparison](../L8_Inference_and_Serving/08_Inference_Frameworks.md#15-performance-comparison)

**Q: Walk me through the math: 1000 RPS of 70B FP8 inference on H100.**
A: Reuse the toy replay in §3. At 200 input and 200 output tokens per request, the API handles 200,000 tokens/s in each direction. A TP=8 replica producing 12,000 output tokens/s on that mix sustains 60 requests/s. Provision `ceil(1,000 / 60) = 17` replicas, or **136 GPUs**. At 20% extra capacity, provision 20 replicas, or **160 GPUs**.

**Q: How would you make this 50% cheaper?**
A: With 20 identical eight-GPU replicas and fixed unit prices, a 50% reduction means ten replicas. Holding the same 1,200 requests/s target including reserve requires 120 requests/s per replica. Test cache reuse, lower precision and speculation, then replay their combination at the same quality and latency goals.

**Q: How do you pick a model parallelism layout?**
A: Start with constraints: model size, NVLink domain, network. Try TP up to NVLink size first. Add ZeRO-3 (FSDP) for DP-shardable memory. PP only if the above don't fit. EP only for MoE. Verify with capacity math before committing.

**Q: How do you decide chunked prefill chunk size?**
A: Start at 2048; if TPOT during long-prompt admission spikes, lower to 512–1024. If TTFT inflated, raise. Workload-dependent — measure on realistic traces.

**Q: How would you migrate from FP16 to FP8 in production?**
A: Stage: (1) Calibrate on a representative dataset; (2) shadow deploy FP8 alongside FP16, compare outputs and metrics on canary traffic; (3) ramp gradually with feature flag; (4) full cutover; (5) keep FP16 fallback for one rollback window.

**Q: How do you prevent one tenant from starving others?**
A: Per-tenant rate limits at the edge; weighted fair queueing in the router; priority classes per SLO tier; dedicated replicas for top tiers. At engine layer, admission control respects these signals.

**Q: How do you handle a sudden 10× traffic spike?**
A: Warm pool absorbs the immediate burst; HPA scales out; rate-limit excess back to clients with 429 + retry-after; degrade non-critical paths (turn off spec decode if it doesn't help; use smaller model for batch tier). Post-incident: increase warm pool baseline and HPA aggressiveness.

**Q: What's the biggest reliability risk in an LLM service?**
A: A few candidates: cascading failures from a hot LoRA / hot prompt; silent quality regressions after upgrades; KV pool exhaustion under burst; cross-tenant noisy neighbor. Defenses: rate limits, shadow tests, observability, isolation.

**Q: How do you balance prefill and decode pool sizes?**
A: Estimate offered prompt tokens/s times the locally computed fraction. Check decode concurrency, output rate, KV occupancy and token gaps separately. In the [llm-d 1.1 toy replay](../L8_Inference_and_Serving/10_Disaggregated_Serving_2025.md#how-many-prefill-pods-do-we-need), unchanged prompt lengths lead to four versus one prefill pods as reuse changes.

**Q: How does the design change for batch (offline) vs online inference?**
A: Batch: maximize throughput, longer chunks, no SLO, reuse GPU 100%. Online: respect TTFT/TPOT, smaller chunks, autoscale on latency. They can share hardware via mixed pools with priority preemption.

---

## 15. Further Reading

- "Designing Data-Intensive Applications" (Kleppmann) — system thinking applies broadly.
- Production Engineering blogs from Meta, OpenAI, Anthropic, Anyscale, Mosaic.
- [Serving papers and worked examples](../L8_Inference_and_Serving/10_Disaggregated_Serving_2025.md) cover Splitwise, DistServe, Sarathi-Serve and Mooncake.
- "AI Infrastructure for Anyone" — MosaicML.
- Various GTC and AI Engineer Summit talks.

---

**Next:** [Common_Interview_Questions](09_Common_Interview_Questions.md).
**See also:** [Production_Architecture](../L8_Inference_and_Serving/15_Production_Architecture.md), [Inference_Frameworks](../L8_Inference_and_Serving/08_Inference_Frameworks.md), [Distributed_Training](../L7_Training_Stack/03_Distributed_Training.md).
