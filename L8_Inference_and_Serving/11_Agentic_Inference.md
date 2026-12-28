# Agentic Inference — Serving Tool-Calling, Multi-Turn, Long-Horizon Workloads

> **Position in the stack:** the 2026 successor workload to chat. Builds directly on [KV_Cache](01_KV_Cache.md), [Prefill_Decode_Disaggregation](05_Prefill_Decode_Disaggregation.md), [Batching_and_Scheduling](03_Batching_and_Scheduling.md), and [Long_Context_Engineering](06_Long_Context_Engineering.md); the model-side mechanics are in [Reasoning_Models](../L7_Training_Stack/06_Reasoning_Models.md).

---

## 0. Why this page exists

An **agent loop** alternates between model execution and actions in an external system. A tool can add a long observation, and a context manager may rewrite earlier messages. To predict the next step’s cost, track the length of the matching prefix, where its KV resides, and how long the session is idle.

---

## 1. The workload, quantified

A representative coding-agent task vs a chat request:

| Property | Chat | Agent task |
|---|---|---|
| Turns per request | 1 | 10–200 model steps |
| Context at step $k$ | prompt | system + tools + $\sum_{i<k}$ (thoughts + calls + tool outputs) — monotone growing |
| Input:output token ratio | ~3:1 | **10:1 – 100:1** (tool outputs are big, actions are small) |
| Output per step | 200–2 000 tok | 50–500 tok (a tool call), occasionally long (final answer / code) |
| Latency SLO | TTFT + stream rate | **per-step latency** (agent is blocked on you) + end-to-end task time |
| State | none | session: KV cache, tool sandbox, memory files |

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TD
    U[Task prompt]:::u --> P1[Prefill: system+tools+task]:::pf
    P1 --> D1[Decode: thought + tool_call]:::dc
    D1 --> T1[Tool executes<br/>50 ms – 30 s]:::tool
    T1 --> P2[Prefill: tool result appended<br/>KV of all prior turns REUSED]:::pf
    P2 --> D2[Decode: next action]:::dc
    D2 --> T2[Tool...]:::tool
    T2 --> MORE[... ×10–200 ...]:::tool
    MORE --> F[Final answer]:::u
    classDef u fill:#bae6fd,stroke:#0369a1,color:#000
    classDef pf fill:#fde68a,stroke:#b45309,color:#000
    classDef dc fill:#bbf7d0,stroke:#15803d,color:#000
    classDef tool fill:#fbcfe8,stroke:#9d174d,color:#000
```

Two structural consequences:

1. **Each step's prefill is an *incremental append*.** Everything before the new tool output is byte-identical to the previous step. Without prefix caching you re-prefill $O(L)$ tokens per step → $O(L^2)$ total work over a task; with it, $O(\Delta)$ per step. For a 100-step task ending at 120K context, that is the difference between ~6M and ~120K+Δ-sum prefill tokens — **a 10–50× cost factor**, bigger than any kernel optimization on this page of the stack.
2. **The session is stateful but the fleet is load-balanced.** KV locality vs load spreading becomes the central routing tension (§2.3).

---

## 2. KV reuse — the dominant optimization

### 2.1 Prefix caching mechanics

Paged KV (see [KV_Cache](01_KV_Cache.md)) hashes each block of token IDs (chained: block hash includes prefix hash). On a new request, the engine walks the longest cached prefix and only prefills the suffix. SGLang's **RadixAttention** generalizes this: all live and recent sequences live in one radix tree over token IDs, so reuse happens across *requests that share any prefix* — system prompts, few-shot headers, the agent's whole history — with LRU eviction on tree leaves.

If a 4,000-token history is extended by 1,000 tokens, at most 4,000/5,000 = 80% of the new prompt can reuse that history. This is an upper bound before checking page alignment, cache keys and residency.

### 2.2 Where the cached KV lives — the offload hierarchy

A 100-step session may idle for seconds-to-minutes during tool execution; HBM is too expensive to hold every idle session's KV.

| Tier | Capacity/GPU-node | BW | Restore cost for 50K-token KV (8B, GQA, FP8 ≈ 3 GB) |
|---|---|---|---|
| HBM | 100s GB | 3–22 TB/s | 0 (resident) |
| CPU DRAM (LMCache/Mooncake tier) | 1–4 TB | ~50 GB/s PCIe5 ×16 | ~60 ms |
| Local NVMe | 10s TB | 5–14 GB/s | ~0.3–0.6 s |
| Remote KV store / object | ∞ | 1–10 GB/s | 0.3–3 s |

Design rule: **restore time must hide inside tool-execution time.** A 5 s sandbox command gives you a free NVMe round-trip; a 50 ms search call means the session must stay in HBM or DRAM. Engines (vLLM V1 + LMCache connector, Mooncake, Dynamo's KV-aware tiers) restore asynchronously on tool-completion events, before the continuation request arrives.

### 2.3 Cache-aware routing

With N replicas, a session's KV lives on the replica that served it. The router must trade:

$$
\text{score(replica)} = \alpha \cdot \text{prefix\_overlap} - \beta \cdot \text{load} 
$$

Routing a session back to one worker favors reuse but can increase queue time. Compare the cost of waiting there with the cost of fetching or recomputing the same prefix elsewhere. [Worked routing example](03_Batching_and_Scheduling.md#76-routing-a-prefix-across-gpu-and-host-memory-cachesched-sigops-atc-2026)

---

### 2.4 Diagnose a miss before adding memory

Two December preprints study complementary causes of a slow agent turn. One examines how the prompt changes between steps. The other studies how to keep matching blocks reachable across workers. [Malvankar and Castro, December 8](https://arxiv.org/html/2612.11419) · [CoRE and APP, December 10](https://arxiv.org/html/2612.16206)

**Step 1. Find the first changed token.** Suppose the old prompt has four 16-token blocks `A B C D` and the new one is `A B X D E`. The comparable history ends after B. Even identical text in D has a different preceding context, so its original KV cannot extend the match. The new prompt has 80 tokens, with a reuse ceiling of 32. A rewritten tool schema or history summary can cause this even in an unlimited cache.

**Step 2. Check reachability.** If A is local and B was evicted everywhere, just 16 tokens hit. The 64 tokens of prefill consist of 16 lost to eviction, 32 invalidated by the rewrite, and 16 newly appended. If B is on a peer and retrievable, the worker can restore it and reduce prefill to 48 tokens. The transfer must be faster than the work saved. Replaying the same prompts against an unlimited reference cache isolates the rewrite cost.

**Step 3. Follow a block through CoRE.** A directory records the workers holding each KV block. A peer read can leave two copies. Under pressure the system reclaims a redundant copy first. When evicting the last GPU copy, it writes the block to the host pool before reusing the slot. A successful, verified host reload lets it drop the host copy. This avoids keeping permanent mirrors while preserving a path to the data. [CoRE §3](https://arxiv.org/html/2612.16206#S3)

**Step 4. Choose what to evict.** APP first reclaims private suffixes made obsolete by rewriting. For the remaining session tails it estimates how much of each position range survives a rewrite and how soon the session might return. It tracks competing predictions using intervening request count, recency and wall-clock time. A ten-second pause can contain ten competing requests or ten thousand. Each return supplies feedback for the competing predictors. [APP §4](https://arxiv.org/html/2612.16206#S4)

For application-level changes, compare task success and actual tool arguments as well as token reuse. Reordering history or deferring a summary changes what the model sees.

---

## 3. Structured output — every step must parse

Agent steps are not prose: they must be valid JSON / tool-call grammar / code-diff format. Constrained decoding masks invalid tokens per step.

- **Naive guided decoding**: evaluate grammar against the full vocab each step on CPU → can dominate decode latency; even optimized grammar masking costs ~5–15% of decode throughput when not overlapped with the forward pass.
- **Compressed FSM (SGLang/XGrammar/llguidance class)**: compile the JSON-schema/grammar to a token-level FSM offline; per-step mask = current-state lookup; **overlap mask computation with the GPU forward pass** so its cost hides entirely. ~3× faster structured generation than naive guidance.
- **Jump-forward decoding**: when the FSM has a single legal continuation (e.g., `","` `"name"` `":"` inside fixed JSON syntax), emit those tokens *without model forward passes* — multi-token skips. Synergizes with agent formats which are syntax-heavy.

Failure mode to design for: schema changes per step (different tool subsets enabled) → FSM compile cost on the request path. Cache compiled grammars by schema hash; compile async at tool-registration time.

---

## 4. Scheduling agents — sessions, not requests

### 4.1 The continuation-priority problem

A continuation (step $k{+}1$ of a live task) and a fresh task arrive together. FCFS treats them equally — but the continuation has a human/agent blocked end-to-end, its KV is hot (cheap to serve), and finishing tasks drains system state. Production policy:

- **Priority = f(turn depth, KV-hotness, task deadline)** — continuations preempt fresh prefills.
- **Admission control at the task level**, not request level: admitting a new agent task commits you to ~50–200 future steps of load. Token-bucket on *projected* step volume, or the system oscillates.
- **Speculative continuation**: for tools with predictable output schemas, some stacks pre-prefill the expected-shape continuation during tool execution and patch the diff (advanced; only pays when tool latency ≫ prefill time).
- **Session-aware scheduling with KV reservation** — the scheduler tracks which sequences belong to which agent session and keeps their KV warm across turns, which may mean reserving KV blocks for paused agents even when other requests could use them. Paused-on-tool agents get lower priority than actively decoding agents or fresh requests, so idle sessions do not monopolize GPU work.
- **GPU sharing during tool pauses** — while an agent waits on a tool (milliseconds for a calculator, seconds for a web search), its KV occupies memory but generates no GPU work; the scheduler backfills with other requests and preserves the paused session's KV in HBM or an offload tier (§2.2).

### 4.2 Interaction with disaggregation

For a returning session, measure uncached tokens per turn and outputs per turn. A long history that is already cached can leave a short prefill. Frequent rewrites can reverse that balance. [Prefill and decode placement](05_Prefill_Decode_Disaggregation.md)

### 4.3 Tool execution off the critical path

- Run sandboxes/browsers on separate CPU fleets; never co-host with model servers (noisy neighbors vs deterministic decode latency).
- **Parallel tool calls** (model emits N calls in one step): scatter-gather, append all results in one continuation → one prefill instead of N.
- Stream tool output into the prompt as it arrives (chunked prefill of the growing suffix) when tools emit slowly.

### 4.4 Routing a returning session

Dynamo 1.8 can account for prefixes that a worker still holds in CPU memory. If a tool returns after the GPU copy has been evicted, the router can consider that worker for reuse. Test this with a delayed return and record queueing time, bytes restored and uncached tokens. [Dynamo 1.8 release](https://github.com/ai-dynamo/dynamo/releases/tag/v1.8.0) · [Worked comparison](08_Inference_Frameworks.md#73-what-is-a-prefix-in-cpu-memory-worth)

---

## 5. Long-horizon context management

Context grows ~ (tool output size) per step and tasks die at the context limit. Mitigations, in order of production prevalence:

1. **Tool-output truncation/structuring** — cap each observation (head+tail of logs), or have a smaller model (or the agent itself) summarize verbose tool outputs before appending — typically 5–10× reduction for structured data (JSON API responses, web pages). Biggest single lever; costs accuracy if too aggressive.
2. **Compaction** — model summarizes its own history into a compact state, old turns evicted; restart with summary + recent turns. Costs one summarize step + a cold full prefill; schedule compaction *during a long tool call* to hide it.
3. **KV-cache compression** ([Modern_KV_Compression](02_Modern_KV_Compression.md)) — quantized (FP8/FP4) KV, eviction (H2O/SnapKV-class) for tolerant workloads; MLA-style architectural compression solves it at the model level.
4. **Memory files / external state** — agent writes durable notes to disk and re-reads selectively; converts context tokens into retrieval. A sliding-window variant keeps only the most recent N tokens active and retrieves older context from a vector store (RAG) when relevant.

The serving-side accounting: per-step cost ≈ $c_{\text{prefill}}\Delta_k + c_{\text{decode}}O_k + c_{\text{KV-hold}} L_k \tau_k$ where $\tau_k$ is tool wait time. For long tasks the **KV-hold term dominates the marginal cost** — which is why offload tiers (§2.2) and compaction are economic, not just capacity, decisions.

---

## 6. SLOs and capacity math

Define per-step TTFT $t_s$ (continuation latency), step decode time $d$, tool time $x$. End-to-end task latency over $n$ steps:

$$
T = \sum_{k=1}^{n} \left( t_{s,k} + d_k + x_k \right)
$$

With $n = 50$, shaving 200 ms off mean $t_s$ saves 10 s per task — per-step latency *multiplies* in a way chat never did. Conversely a 1% per-step failure rate compounds to $1 - 0.99^{50} \approx 39\%$ task failure: **per-step reliability requirements are 10–100× stricter** than chat. This drives retry-with-same-KV design (idempotent continuations, KV pinned until step ack'd).

---

### 6.1 Measuring an agentic endpoint (MLPerf Endpoints v1.0)

A tool-using agent alternates between server turns and tool execution. MLPerf Endpoints plots aggregate output tokens/s against end-to-end average interactivity across a sweep of concurrency levels. On an agentic run, interactivity is total output tokens divided by the sum of server turn durations from request issue to response completion. Tool execution time is excluded. Retain tool time separately to explain the user's wall-clock experience. Match model, quality gates, division and interactivity target before reading the system-throughput axis. [MLCommons metric definitions](https://docs.mlcommons.org/endpoints-submission-docs/reference/glossary/) · [Benchmark models and quality gates](https://docs.mlcommons.org/endpoints-submission-docs/reference/benchmarks/) · [Published results](https://results.mlcommons.org/)

For example, suppose two sequential turns generate 120 and 80 tokens in 2 s and 3 s. Interactivity is 200 / 5 = 40 tokens/s. With a 7 s tool call between turns, the user waits 12 s for the task. At higher concurrency a server might deliver more tokens/s across users while exceeding that task's deadline. Compare operating points at the required user experience, then replay the production distribution of tool delays.

## 7. Numbers to memorize

| Quantity | Value | Why |
|---|---|---|
| Agent input:output token ratio | 10:1 – 100:1 | prefill-dominant economics |
| Steps per agent task | 10–200 | session-level capacity planning |
| Per-step token reuse by mid-task | 90–99% | prefix caching is mandatory |
| Cluster prefix-cache hit rates (agentic) | 70–90% | routing + caching done right |
| Prefix match ceiling | 32 of 80 tokens in §2.4 | the first change limits reuse |
| KV restore over PCIe5 (3 GB) | ~60 ms | hides in tool latency |
| Per-step failure → 50-step task failure | 1% → ~39% | reliability compounding |
| Compressed-FSM structured output speedup | ~3× | overlapped grammar masks |
| Reuse recovered in §2.4 | 16 tokens | fetching B restores the matching prefix |
| TPU 8i on-chip SRAM | 384 MB (3× Ironwood) | silicon built for agentic decode |

---

## 8. Worked problems

**Problem 1 — what prefix caching is worth.** Coding agent: 60 steps, context grows linearly from 8K to 128K tokens, mean Δ per step = 2K. Cluster prefills at an effective 20K tok/s/GPU. Compare GPU-seconds of prefill per task with 0% vs 95% prefix reuse.

*Solution.* No reuse: total prefill = Σ Lₖ ≈ 60 × (8K+128K)/2 = 4.08M tokens → 204 GPU-s. With 95% reuse: charged tokens ≈ 0.05 × 4.08M = 204K, but floor is the genuinely-new suffix Σ Δₖ = 120K; take ≈ 204K → ~10.2 GPU-s. **20× prefill cost reduction**; at 3 000 tasks/hour that's ~170 GPU(s) of continuous prefill capacity saved — more than any kernel-level win available.

**Problem 2 — offload tier choice.** Each session holds 6 GB of KV. Half of tool calls take 200 ms and half take 8 s. The effective restore rates are 50 GB/s from DRAM and 10 GB/s from storage. When can you hide the reload?

*Solution.* Restoring 6 GB takes 120 ms or 600 ms, respectively. A completion webhook arrives too late to hide the transfer behind tool execution. With a reliable 500 ms advance signal, DRAM can hide all 120 ms and storage still exposes 100 ms. For short calls, also budget the initial offload write. Keeping the state on the GPU can be cheaper when memory pressure is low.

**Problem 3 — task admission.** Each live task averages 1 step / 10 s, costing 0.5 GPU-s/step (prefill+decode amortized, with caching). A 64-GPU cluster must keep per-step p99 TTFT < 500 ms, which empirically requires ≤ 70% utilization. Max concurrent tasks?

*Solution.* Capacity at 70%: 64 × 0.7 = 44.8 GPU-s/s. Demand per task = 0.5/10 = 0.05 GPU-s/s. Max ≈ 44.8/0.05 = **~900 concurrent tasks**. Note the lever ordering: raising cache hit rate from 95→98% cuts the 0.5 GPU-s/step materially (prefill-dominated), worth more than 10% more GPUs.

---

## Cross-references

- Prerequisites: [KV_Cache](01_KV_Cache.md), [Batching_and_Scheduling](03_Batching_and_Scheduling.md), [Prefill_Decode_Disaggregation](05_Prefill_Decode_Disaggregation.md).
- Siblings: [Long_Context_Engineering](06_Long_Context_Engineering.md), [Modern_KV_Compression](02_Modern_KV_Compression.md), [Disaggregated_Serving_2025](10_Disaggregated_Serving_2025.md), [Speculative_Decoding](04_Speculative_Decoding.md).
- Model side: [Reasoning_Models](../L7_Training_Stack/06_Reasoning_Models.md), [Frontier_Models_2025_2026](../L6_Algorithms_and_Models/07_Frontier_Models_2025_2026.md).
- Hardware: [Google_TPU](../L3_Microarchitecture/06_Google_TPU.md) (TPU 8i), [Accelerator_Landscape_2026](../L3_Microarchitecture/10_Accelerator_Landscape_2026.md) (Rubin CPX).
