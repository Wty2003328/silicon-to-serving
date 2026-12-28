# Reasoning Models — Long Chain-of-Thought and Test-Time Compute

> **Layer:** L7.
> **Prerequisites:** [Modern_Post_Training](05_Modern_Post_Training.md), [Attention_Mechanisms](../L6_Algorithms_and_Models/02_Attention_Mechanisms.md), [KV_Cache](../L8_Inference_and_Serving/01_KV_Cache.md).
> **Hands off to:** [Production_Architecture](../L8_Inference_and_Serving/15_Production_Architecture.md), [Batching_and_Scheduling](../L8_Inference_and_Serving/03_Batching_and_Scheduling.md).

---

## 0. Why this page exists

A standard LLM generates one token of output per autoregressive step, using roughly $2P$ FLOPs per token. A reasoning model generates thousands or tens of thousands of *thinking tokens* before producing the user-visible answer. These tokens are the model's internal monologue: planning, backtracking, verifying sub-steps, exploring alternatives. The mechanism is conceptually simple -- train the model to emit long chain-of-thought (CoT) traces via reinforcement learning -- but the systems consequences are enormous:

- **5--10$\times$ more output tokens** per request, meaning 5--10$\times$ the FLOPs and memory bandwidth.
- **KV cache pressure** proportional to thinking length, potentially 50K--100K tokens of reasoning context.
- **Latency--accuracy tradeoff** governed by a new degree of freedom: the thinking budget (how many reasoning tokens to emit before forcing an answer).
- **Inference scheduling** must now treat a single request as a burst of autoregressive decode steps lasting tens of seconds.

This page covers the architecture and training of reasoning models (OpenAI o1/o3/o4-mini, DeepSeek-R1, Qwen-3 thinking mode), the scaling laws governing test-time compute, the inference implications, and the engineering of thinking budgets and tool use during reasoning.

**Three invariants that hold across all reasoning models:**

1. **Hidden reasoning tokens are autoregressive.** Each thinking token conditions on all prior tokens (prompt + prior thoughts). The generation is a single contiguous decode sequence; no parallelism within a single request's reasoning trace.
2. **More thinking tokens yield higher accuracy, with diminishing returns.** Test-time compute scales roughly as $E \propto N_{\text{think}}^{\alpha}$ where $\alpha < 1$, analogous to training-time Chinchilla scaling but applied at inference.
3. **The reasoning trace is never shown to the user in full.** The model produces a summary; the raw trace is discarded. This creates an asymmetry: the trace costs FLOPs but generates no user-facing value beyond its effect on the final answer quality.

---

## 1. The Paradigm Shift: Training-Time vs. Test-Time Compute

### 1.1 The classical scaling paradigm

Pre-reasoning LLM scaling follows the Chinchilla (Hoffmann et al., 2022) relationship: for optimal compute $C$, the model should have $N \propto C^{0.5}$ parameters and be trained on $D \propto C^{0.5}$ tokens. A 70B model trained on 15T tokens is near-optimal for its compute budget. After training, the model is fixed; inference cost is $O(1)$ per token regardless of difficulty.

### 1.2 Test-time compute scaling

Reasoning models introduce a second scaling axis: at inference, the model can expend additional compute proportional to the number of thinking tokens $T_{\text{think}}$. The total inference FLOPs for a reasoning request are:

$$C_{\text{inference}} = 2P \cdot (T_{\text{prompt}} + T_{\text{think}} + T_{\text{answer}})$$

For a 70B model with $T_{\text{prompt}} = 1{,}000$, $T_{\text{think}} = 10{,}000$, $T_{\text{answer}} = 500$:

$$C_{\text{inference}} = 2 \times 70 \times 10^9 \times 11{,}500 = 1.61 \text{ PFLOPs per request}$$

At 1,500 tokens the same estimate gives 210 TFLOPs. The ratio is 11,500 / 1,500 ≈ 7.67. This first-order count excludes history-dependent attention and tool work.

### 1.3 Why this works: search at inference time

A non-reasoning model maps prompt $\to$ answer in one forward pass per answer token. A reasoning model maps prompt $\to$ thinking trace $\to$ answer. The thinking trace is a form of heuristic search: the model explores solution paths, discards dead ends (via backtracking in the trace), and verifies intermediate results. The key insight from the "Scaling LLM Test-Time Compute" paper (Snell et al., 2024): for a fixed total compute budget, spending more compute at test time can outperform spending it at training time for sufficiently hard problems.

The scaling law is approximately:

$$\text{Accuracy}(N, T_{\text{train}}, T_{\text{think}}) \approx f\!\left(\frac{C_{\text{train}} + C_{\text{test}}}{C_{\text{total}}}\right)$$

where $C_{\text{train}} = 6 N T_{\text{train}}$ (standard training compute) and $C_{\text{test}} = 2 P \cdot T_{\text{think}} \cdot N_{\text{requests}}$. The frontier models distribute compute across both axes.

---

## 2. OpenAI o1/o3/o4-mini Architecture

### 2.1 Public evidence

The o-series system cards describe reinforcement learning on reasoning traces. The API reports reasoning token counts as part of output usage for supported models. A count lets you analyze output usage for a request. The search algorithm, reward model, and ordering of training stages would each need their own technical disclosure. For an example whose training pipeline is publicly described, follow the DeepSeek-R1 report in §3. [OpenAI o1 system card](https://openai.com/index/openai-o1-system-card/) · [o3 and o4-mini system card](https://openai.com/index/o3-o4-mini-system-card/) · [Reasoning guide](https://developers.openai.com/api/docs/guides/reasoning)

### 2.2 Work from observed token usage

**Worked request.** Suppose an API response reports 3,200 output tokens, including 2,800 reasoning tokens. That leaves 400 other output tokens. If a second run uses 1,400 reasoning tokens and the same 400 other output tokens, output usage falls from 3,200 to 1,800. Measure wall-clock latency as well. The token count alone does not specify backend parallelism, queue time, or the time spent on tool calls.

For a measurement across tasks, keep the model revision, output budget, tool availability, and effort setting fixed. Track task quality, reasoning token count, visible output length, and wall-clock latency together. Then vary the effort setting and compare the resulting quality and cost distribution on the same tasks.

---

## 3. DeepSeek-R1: The Open-Source Reasoning Pipeline

### 3.1 Architecture

DeepSeek-R1 uses the same base architecture as DeepSeek-V3: 671B total parameters, 37B active, 61 layers, 256 routed MoE experts with top-8 gating, MLA attention. The reasoning capability is entirely a product of post-training.

### 3.2 Follow one prompt through training

1. **Cold-start SFT.** Start from DeepSeek-V3-Base and use a curated set of long reasoning examples to teach a readable format and consistent language.
2. **Reasoning RL.** Draw completions from the policy for verifiable tasks. For a toy math prompt with the correct answer 12, suppose four rollouts end in 10, 12, 15, and 12. An accuracy-only toy reward gives `[0, 1, 0, 1]`, with group mean 0.5. The correct rollouts have positive centered rewards and the incorrect ones have negative centered rewards. GRPO also scales those rewards before the policy update. DeepSeek uses language-consistency feedback as part of reasoning RL.
3. **Rejection sampling and SFT.** Sample several new traces from the reasoning checkpoint. The two correct answers in the toy set would pass an exact-answer filter. Apply readability filters as well, then use selected traces as supervised examples along with non-reasoning data. The authors report about 600K reasoning and 200K non-reasoning examples for this data recipe.
4. **Broad RL.** Train again with reasoning rewards and preference-oriented signals for helpfulness and safety. See the [DeepSeek-R1 report §3 and Appendix B.3](https://arxiv.org/html/2501.12948#S3).

### 3.3 Distillation

The smaller R1-Distill models learn via supervised fine-tuning on examples collected for R1. In the toy trace, a retained input and output become next-token training targets for the student. Distillation is a separate training path for smaller backbones.

### 3.4 R1-Zero experiment

R1-Zero starts reinforcement learning directly from the V3 base. The authors report improved accuracy on some verifiable reasoning tasks and weaker readability, including language mixing. [DeepSeek-R1 report §2](https://arxiv.org/html/2501.12948#S2)

---

## 4. Test-Time Compute Scaling Laws

### 4.1 The scaling relationship

Empirical measurements across o1, o3, DeepSeek-R1, and Qwen-3 show a consistent power-law relationship between thinking token count and accuracy:

$$\text{Accuracy}(T_{\text{think}}) = A - B \cdot T_{\text{think}}^{-\beta}$$

where $A$ is the asymptotic accuracy ceiling, $B$ is a problem-difficulty constant, and $\beta \in [0.3, 0.7]$ depending on the task domain. The diminishing returns are clear: doubling thinking tokens from 1K to 2K yields a larger accuracy gain than doubling from 10K to 20K.

### 4.2 Scaling regimes

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TD
    subgraph REGIME1["Regime 1: Linear Scaling<br/>(T_think < T_critical)"]
        L1["Each additional 1K tokens<br/>yields ~constant accuracy gain"]
        L1 --> L2["Model is still exploring<br/>the problem space"]
    end

    subgraph REGIME2["Regime 2: Diminishing Returns<br/>(T_critical < T_think < T_saturation)"]
        D1["Accuracy gains slow<br/>as power law"]
        D1 --> D2["Model begins repeating<br/>approaches already tried"]
    end

    subgraph REGIME3["Regime 3: Saturation<br/>(T_think > T_saturation)"]
        S1["Near-zero marginal gain<br/>from additional tokens"]
        S1 --> S2["Model has exhausted<br/>its knowledge"]
    end

    L2 --> D1
    D2 --> S1
```

$T_{\text{critical}}$ and $T_{\text{saturation}}$ depend on problem difficulty. For simple arithmetic, $T_{\text{critical}} \approx 100$ tokens. For competition-level mathematics, $T_{\text{critical}} \approx 5{,}000$ tokens and $T_{\text{saturation}} \approx 50{,}000$.

### 4.3 Compute-optimal allocation

Given a total compute budget $C$ that can be split between training ($C_{\text{train}}$) and test-time ($C_{\text{test}}$), the optimal split depends on the distribution of query difficulty:

$$C_{\text{test}}^* = \arg\max_{c} \sum_{q \in \text{queries}} \text{Accuracy}_q(C_{\text{train}}, c \cdot T_q)$$

subject to $C_{\text{train}} + c \cdot \sum_q T_q \leq C$.

The practical conclusion: for easy queries (majority of production traffic), minimal thinking tokens are optimal. For hard queries (the long tail), substantial thinking tokens yield large accuracy gains. This motivates **adaptive thinking budgets** (Section 6).

### 4.4 Comparison with other test-time strategies

Test-time compute is not limited to long CoT. Other strategies include:

| Strategy | Mechanism | Compute multiplier | Accuracy effect |
|---|---|---|---|
| Long CoT (reasoning models) | More thinking tokens | 5--10$\times$ | Highest for reasoning tasks |
| Best-of-N sampling | Generate N answers, pick best | N$\times$ | Good for verifiable tasks |
| Majority voting | Generate N answers, pick consensus | N$\times$ | Robust but compute-heavy |
| Self-consistency | Sample multiple CoTs, vote | N$\times$ | Combines CoT + voting |
| Tree-of-thought | Branching search with backtracking | Variable | Promising but complex |
| Process reward guided search | PRM scores each step, prune branches | Variable | High accuracy, high overhead |

Long CoT is the dominant strategy because it requires no external verifier, no multi-sample orchestration, and no custom search infrastructure. The model internalizes the search.

---

## 5. Thinking Budgets

### 5.1 The thinking budget as a control knob

A thinking budget $B_{\text{think}}$ is the maximum number of reasoning tokens the model is allowed to emit before being forced to produce an answer. It is set by the API user or by the serving system.

$$B_{\text{think}} = \min(T_{\text{max}}, \text{Budget}(q))$$

where $T_{\text{max}}$ is the model's maximum context window and $\text{Budget}(q)$ is the allocated budget for query $q$.

### 5.2 Budget allocation strategies

**Fixed budget.** Every request gets the same thinking budget. Simple but wasteful: easy problems over-spend, hard problems under-spend.

**User-specified budget.** The API caller sets `max_reasoning_tokens`. Provides flexibility but pushes the optimization burden to the user.

**Adaptive budget.** The serving system estimates problem difficulty (from prompt length, topic classification, or early-reasoning-token perplexity) and allocates budget accordingly:

$$B_{\text{think}}(q) = B_{\min} + (B_{\max} - B_{\min}) \cdot \sigma(\text{difficulty}(q))$$

where $\sigma$ maps difficulty to $[0, 1]$. Early stopping monitors the model's confidence during reasoning and terminates thinking when the model has converged on an answer.

**Budget as a function of SLO.** For latency-sensitive applications:

$$B_{\text{think}}(q) = \frac{\text{SLO}_{\text{latency}}(q) - t_{\text{overhead}}}{t_{\text{per-token}}}$$

where $t_{\text{per-token}}$ is the decode latency per thinking token (model-dependent, typically 20--50 ms for 70B-class models on H100). If the SLO is 10 seconds and per-token latency is 30 ms: $B_{\text{think}} = (10{,}000 - 500) / 30 \approx 316$ tokens -- insufficient for hard problems.

### 5.3 Budget enforcement

The model is trained with a special `<end-of-thinking>` token that signals the transition from reasoning to answer generation. Budget enforcement works by:

1. If the model emits `<end-of-thinking>` naturally, stop reasoning.
2. If the budget $B_{\text{think}}$ is reached before `<end-of-thinking>`, inject the token forcibly and begin answer generation.

Forced termination degrades accuracy by 5--15% compared to natural termination at the same thinking length, because the model may be mid-backtrack when cut off. Models trained with variable budgets during RL learn to respect the budget more gracefully.

---

## 6. Tool Use During Reasoning

### 6.1 Code execution

The most impactful form of tool use during reasoning is code execution. The model writes code (typically Python) as part of its thinking trace, executes it, and incorporates the output back into reasoning.

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
sequenceDiagram
    participant M as Model
    participant S as Sandbox

    Note over M: Reasoning step: "Let me compute<br/>this integral numerically"
    M->>S: code_block: import numpy as np...
    Note over S: Execute in sandbox
    S->>M: output: 3.14159...
    Note over M: Reasoning step: "The result is 3.14,<br/>consistent with my expectation"
    Note over M: Continue thinking...
```

**System requirements:**
- Sandboxed execution environment (Docker container, gVisor, or Firecracker microVM).
- Timeout enforcement (typically 10--120 seconds per code block).
- Network isolation (no internet access to prevent data exfiltration).
- Resource limits (memory cap, no filesystem writes beyond /tmp).

**Inference cost impact:** Each code execution round-trip adds 50--500 ms of wall-clock time (sandbox startup + execution). For a reasoning trace with 5 code executions, this adds 0.25--2.5 seconds -- modest compared to the 10--30 seconds of autoregressive thinking.

### 6.2 Search and browsing

Some reasoning models can invoke web search or browse documents during reasoning. The model generates search queries, retrieves results, and uses the retrieved information to continue reasoning.

**Cost structure:** Each search query adds 100--500 ms (embedding + retrieval + context injection). The retrieved documents consume additional KV cache slots. A 10-document retrieval at 512 tokens each adds 5,120 tokens to the context.

### 6.3 Multi-tool orchestration

The model may interleave multiple tool calls within a single reasoning trace:

```text
[Think]  Let me approach this physics problem...
[Think]  First, I'll look up the gravitational constant.
[Search] "gravitational constant G value"
[Result] G = 6.674 × 10^-11 N⋅m²/kg²
[Think]  Now let me compute the orbital velocity...
[Code]   import math; v = math.sqrt(G * M / r)
[Output] 7714.2 m/s
[Think]  This matches the expected range for LEO...
[Answer] The orbital velocity is approximately 7.7 km/s.
```

Each tool invocation introduces a non-autoregressive pause in the reasoning trace. The serving system must support these pauses without releasing GPU resources (the KV cache for the partial reasoning trace must be retained).

---

## 7. Inference Implications

### 7.1 Output token multiplier

The defining characteristic of reasoning model inference is the large output token count:

$$T_{\text{total}} = T_{\text{prompt}} + T_{\text{think}} + T_{\text{answer}} \approx (1 + \lambda) \cdot T_{\text{non-reasoning}}$$

where $\lambda=T_{\text{think}}/(T_{\text{prompt}}+T_{\text{answer}})$. Hold the prompt and answer fixed to isolate the effect of extra reasoning.

For a dense 70B model, take a 1,000-token prompt, 5,000 reasoning tokens and a 500-token answer. The $2P$ estimate gives $2\cdot70\cdot10^9\cdot6500=910$ TFLOPs. Without reasoning it gives 210 TFLOPs. The ratio is $1+5000/1500=4.33$. Decode alone grows from 500 to 5,500 tokens, a factor of 11. These two ratios answer different questions.

### 7.2 KV cache pressure

During reasoning, the KV cache grows with every thinking token. For a model with $L$ layers, $H_{\text{KV}}$ KV heads, head dimension $d_h$, and thinking length $T_{\text{think}}$:

$$\text{KV}_{\text{think}} = 2 \cdot L \cdot H_{\text{KV}} \cdot d_h \cdot (T_{\text{prompt}} + T_{\text{think}}) \cdot \text{sizeof(dtype)}$$

For a DeepSeek-R1-style MLA cache, one half-precision payload stores the 512-element latent and 64-element positional key per layer. With 61 layers, the payload is $61(512+64)\cdot2=70{,}272$ bytes per token. See [the MLA derivation](../L6_Algorithms_and_Models/02_Attention_Mechanisms.md#5-multi-head-latent-attention-mla--deepseek-v2v3).

For 2,000 prompt tokens and 50,000 generated reasoning tokens, the cache payload is about $52{,}000\cdot70{,}272=3.65$ GB per request across the 61 layers. At 32 simultaneous sequences this is about 117 GB before weights, allocator overhead and any inter-rank replication. Include all three terms when sizing the deployment.

For a standard GQA model like Llama-3-70B ($L=80$, $H_{\text{KV}}=8$, $d_h=128$):

$$\text{KV}_{\text{think}} = 2 \cdot 80 \cdot 8 \cdot 128 \cdot T_{\text{total}} \cdot 2\,\text{B} = 327{,}680 \cdot T_{\text{total}} \text{ bytes}$$

At $T_{\text{think}} = 50{,}000$: $\text{KV} \approx 17.0$ GB per request. Batch size 8 already exceeds a single H100's 80 GB.

### 7.3 Latency decomposition

The end-to-end latency for a reasoning request has three components:

$$t_{\text{total}} = t_{\text{prefill}} + t_{\text{think}} + t_{\text{answer}}$$

$$t_{\text{think}} = \frac{T_{\text{think}}}{\text{throughput}_{\text{decode}}}$$

Assume one request decodes at 30 tokens/s with the following illustrative prefill times.

| Component | Easy | Medium | Hard |
|---|---|---|---|
| Prefill ($T_{\text{prompt}}$) | 50 ms | 100 ms | 200 ms |
| Thinking ($T_{\text{think}}$) | 17 s | 167 s | 1,000 s |
| Answer ($T_{\text{answer}}$) | 6.7 s | 17 s | 33 s |
| **Total** | **23.7 s** | **184 s** | **1,033 s** |

The thinking phase dominates. At 30 tok/s, 10,000 thinking tokens take 333 seconds (5.5 minutes). This is why reasoning model serving requires aggressive batching and high-throughput decode configurations (see [Batching_and_Scheduling](../L8_Inference_and_Serving/03_Batching_and_Scheduling.md)).

### 7.4 Throughput and cost

The cost per query for a reasoning model on H100 (assuming $3/GPU-hr):

$$\text{Cost} = \frac{t_{\text{total}}}{3600} \cdot \text{GPU\_count} \cdot \$\text{per\_GPU\_hr}$$

For a 70B model on 4xH100 ($12/GPU-hr total):

| Scenario | Wall time | Cost/query | Cost/1K tokens (thinking) |
|---|---|---|---|
| Easy (500 think tokens) | 24 s | $0.080 | $0.160 |
| Medium (5K think tokens) | 184 s | $0.613 | $0.123 |
| Hard (30K think tokens) | 1,033 s | $3.44 | $0.115 |

For a shared batch, divide the fleet cost over the measurement window by the completed requests in that window. Multiplying the full fleet rate by each concurrent request’s latency would count the same GPU time several times.

---

## 8. Reasoning Model Comparison

For an open model with a technical report, use the disclosed architecture to estimate KV growth. For an API, use the fields reported by that endpoint to measure output usage and times. For a toy comparison, API A emits a 500-token visible answer and reports 2,000 reasoning tokens. API B emits a 500-token answer and reports 500 reasoning tokens. With each provider counting reasoning in output usage, the billable counts would be 2,500 and 1,000 before provider-specific pricing. Compare answer quality and end-to-end latency separately. Equal visible lengths leave both quantities open.

## 9. End-to-End Cause/Effect Flow

Each extra generated token adds a decode step. For full-history attention it also adds a cache entry at each participating layer. Long requests therefore occupy scheduler slots and GPU memory for longer. Measure the request-length distribution alongside concurrency and TTFT/TPOT. Use the architecture to calculate what goes in the cache, then use a trace to learn how long that memory is held.

---

## 10. Numbers to Memorize

| Quantity | Inputs | Result |
|---|---|---:|
| 70B dense compute estimate | 11,500 tokens at 2 FLOPs per parameter per token | 1.61 PFLOPs |
| Full-history GQA payload | 80 layers, 8 KV heads, width 128, 2 bytes per value | 327,680 B/token |
| MLA payload | 61 layers, 512 latent and 64 positional values, 2 bytes each | 70,272 B/token |
| Extra wall time at a fixed decode rate | 10,000 reasoning tokens at 30 tokens/s | 333 s |

## 11. Worked Problems

### Problem 1: KV Cache Capacity Planning for Reasoning

**Question.** Under a simple model, DeepSeek-R1 has 671 GB of FP8 weights. Use eight-way tensor parallelism with balanced weights and replicate the half-precision MLA cache on each rank. How many 22,000-token requests fit on eight 180 GB B200 GPUs?

**Solution.** Each rank needs $671/8=83.875$ GB just for weights. That already exceeds an 80 GB H100. A 180 GB B200 leaves $96.125$ GB before runtime reserves. With 61 layers and a 576-element payload per layer, one request needs $22{,}000\cdot61\cdot576\cdot2=1{,}545{,}984{,}000$ bytes on each rank. The ideal bound is $\lfloor96.125/1.545984\rfloor=62$ requests. Reserving another 10 GB per GPU for workspace, metadata and runtime buffers gives $\lfloor86.125/1.545984\rfloor=55$. Measure rank allocation and rounding in the engine before using this as an admission limit.

---

### Problem 2: Cost-Optimal Thinking Budget

**Question.** You run a reasoning API where queries are classified as easy (60%), medium (30%), or hard (10%). Accuracy as a function of thinking tokens follows $\text{Acc}(T) = A - B \cdot T^{-0.5}$ with parameters:

| Difficulty | $A$ | $B$ |
|---|---|---|
| Easy | 0.95 | 2.0 |
| Medium | 0.90 | 5.0 |
| Hard | 0.85 | 10.0 |

Each thinking token costs $c = \$10^{-5}$. You have an average budget per query of \$0.10. How should you allocate thinking tokens across difficulty levels to maximize average accuracy?

**Solution.** Total budget constraint: $0.6 \cdot T_{\text{easy}} + 0.3 \cdot T_{\text{med}} + 0.1 \cdot T_{\text{hard}} \leq \$0.10 / c = 10{,}000$ tokens (weighted average).

We want to maximize: $0.6 \cdot \text{Acc}(T_e) + 0.3 \cdot \text{Acc}(T_m) + 0.1 \cdot \text{Acc}(T_h)$.

Marginal accuracy per token:

$$\frac{d\,\text{Acc}}{dT} = 0.5 \cdot B \cdot T^{-1.5}$$

The same difficulty frequency multiplies each term in expected accuracy and expected cost. It cancels when we equate marginal accuracy per token to a common multiplier $\mu$. Thus $0.5 B_i T_i^{-1.5}=\mu$, giving $T_i\propto B_i^{2/3}$. Normalize by the frequency-weighted sum to meet the budget.

$$T_i=\frac{10{,}000 B_i^{2/3}}{0.6(2^{2/3})+0.3(5^{2/3})+0.1(10^{2/3})}.$$

The continuous solution gives about 6,920, 12,747 and 20,235 tokens respectively. The rounded allocation averages 9,999.6 tokens. A hard per-request cap of 10,000 would change the problem, since unused easy-query tokens could no longer fund the hard queries.

### Problem 3. How many answer tokens reach users?

A fleet generates 3,400 decode tokens/s. Each request uses 8,000 reasoning tokens and 500 answer tokens. The answer share is $500/8500=1/17$. Users receive 200 answer tokens/s in aggregate. At 327,680 bytes per cached token, the extra reasoning alone occupies $8000\cdot327680=2.62$ GB per completed reasoning prefix. Add prompts and answers separately.

### Problem 4. Estimate a teacher's work

A teacher with 37B active parameters reads 3,000 prompt tokens and generates 15,000 reasoning tokens and 800 answer tokens. At 74 GFLOPs per token, the three phases cost 222, 1,110 and 59.2 TFLOPs. Their sum is 1.3912 PFLOPs. For energy per successful answer, integrate measured fleet power over the run and divide by the number of successes. Include failed attempts in the energy numerator.

### Problem 5. Budget for a distilled student

A dense 32B student trains on 100B tokens. The $6P$ approximation gives $6\cdot32\cdot10^9\cdot100\cdot10^9=1.92\cdot10^{22}$ FLOPs. At an assumed sustained 396 TFLOP/s per GPU, divide by $396\cdot10^{12}$ and then 3,600 to get about 13,468 GPU-hours. Budget teacher generation and filtering separately. If only half the generated examples pass and lengths are equal, generate twice as many examples as the retained set requires.

## 12. References

1. OpenAI. "Learning to Reason with LLMs." *OpenAI Blog*, September 2024.
2. OpenAI. "o3 and o4-mini System Card." *OpenAI Documentation*, 2025.
3. DeepSeek-AI. "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning." *arXiv:2501.12948*, January 2025.
4. Snell, C., Lee, J., Xu, K., and Kumar, A. "Scaling LLM Test-Time Compute Optimally Can be More Effective than Scaling Model Parameters." *ICLR 2025*.
5. Hoffmann, J. et al. "Training Compute-Optimal Large Language Models." *NeurIPS 2022* (Chinchilla).
6. Shao, Z. et al. "DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models." *arXiv:2402.03300*, 2024.
7. Lightman, H. et al. "Let's Verify Step by Step." *ICLR 2024* (Process Reward Models).
8. Qwen Team. "Qwen3 Technical Report." *arXiv*, 2025.
9. Anthropic. "Claude Extended Thinking." *Anthropic Documentation*, 2025.
10. Yao, S. et al. "Tree of Thoughts: Deliberate Problem Solving with Large Language Models." *NeurIPS 2023*.
11. Wang, X. and Zhou, D. "Self-Consistency: Chain-of-Thought with Self-Ensembling." *Findings of EMNLP 2023*.
12. DeepSeek-AI. "DeepSeek-V3 Technical Report." *arXiv:2412.19437*, 2024.

---

## 13. Navigation

- **Up:** [L7 Index](00_Index.md) -- Training Stack overview.
- **Previous:** [Modern_Post_Training](05_Modern_Post_Training.md) -- DPO, GRPO, RLHF, distillation (the techniques underlying reasoning RL).
- **Down:** [Production_Architecture](../L8_Inference_and_Serving/15_Production_Architecture.md) -- serving system design, must accommodate reasoning models' 5--10$\times$ token multiplier.
- **Down:** [Batching_and_Scheduling](../L8_Inference_and_Serving/03_Batching_and_Scheduling.md) -- prefill/decode scheduling for long-thinking-trace requests.
- **Cross:** [KV_Cache](../L8_Inference_and_Serving/01_KV_Cache.md) -- KV cache sizing for reasoning-length contexts.
- **Cross:** [Modern_KV_Compression](../L8_Inference_and_Serving/02_Modern_KV_Compression.md) -- essential for fitting reasoning-length KV caches.
- **Cross:** [Attention_Mechanisms](../L6_Algorithms_and_Models/02_Attention_Mechanisms.md) -- MLA and GQA reduce KV cache pressure during reasoning.
- **Cross:** [Frontier_Models_2025_2026](../L6_Algorithms_and_Models/07_Frontier_Models_2025_2026.md) -- architectural specs for reasoning-capable base models.
