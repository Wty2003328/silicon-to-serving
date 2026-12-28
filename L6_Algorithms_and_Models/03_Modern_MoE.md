# Modern Mixture-of-Experts — Routing, Balancing, and Scaling

> **Layer:** L6.
> **Prerequisites:** [Transformer_Internals](01_Transformer_Internals.md), [Attention_Mechanisms](02_Attention_Mechanisms.md).
> **Hands off to:** [Distributed_Training](../L7_Training_Stack/03_Distributed_Training.md), [Cutting_Edge_Kernels](../L5_Kernels_and_Programming/06_Cutting_Edge_Kernels.md), [Frontier_Models_2025_2026](07_Frontier_Models_2025_2026.md).

---

## 0. Why MoE exists — the capacity--compute invariant

For a dense transformer of depth $L$, hidden dimension $d$, and vocabulary $V$, the FLOPs per token are:

$$
C_{\text{dense}} \;=\; 2 L \left( 12 d^2 + 2 d \right) \;+\; 2 d V
$$

The $12d^2$ matrix weights are $4d^2$ from Q, K, V and output projections and $8d^2$ from a two-matrix FFN of width $4d$. This parameter-based approximation omits attention over history. The gated FFNs in §10 have three matrices.

**The MoE invariant:** an MoE layer with $E$ experts and top-$k$ routing activates only $k$ experts per token, achieving parameter count $N_{\text{total}} \approx N_{\text{shared}} + E \cdot N_{\text{expert}}$ but compute cost:

$$
C_{\text{MoE}} \;\approx\; C_{\text{dense\,non-FFN}} \;+\; \frac{k}{E_{\text{routed}}} \cdot C_{\text{FFN,total}}
$$

This decouples model capacity from per-token compute. DeepSeek V3 has 671 B total parameters but activates only 37 B per token — an 18:1 capacity-to-compute ratio. Mixtral 8×22B activates 2 of 8 experts per token (4:1). This is the foundational economic fact behind every frontier MoE model.

Three useful checks for token-choice routing follow from counting assignments.

1. The number of selected experts per token is $k$. Their mixture weights can sum to a different value.
2. With uniform routing, each expert expects $Nk/E$ assignments from $N$ tokens.
3. With $P$ evenly loaded ranks, each rank originates $Nk/P$ assignments. Only remote destinations add network traffic. See §7.2.

---

## 1. MoE architecture overview

### 1.1 Where MoE sits in the transformer

In a standard transformer block, each layer contains an attention sub-layer followed by an FFN sub-layer (two linear projections with a nonlinearity). An MoE transformer replaces **some or all FFN sub-layers** with an MoE layer:

$$
\text{FFN}(x) = W_2 \cdot \sigma(W_1 x + b_1) + b_2
$$

becomes:

$$
\text{MoE}(x) = \sum_{i \in \mathcal{T}(x)} g_i(x) \cdot E_i(x) + E_{\text{shared}}(x)
$$

where $\mathcal{T}(x)$ is the set of top-$k$ experts selected for token $x$, $g_i(x)$ is the gating weight for expert $i$, $E_i(x)$ is expert $i$'s FFN, and $E_{\text{shared}}$ is an optional always-active shared expert.

### 1.2 The MoE layer anatomy

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TD
    X["Input hidden state x<br/>(B × d)"] --> G["Gate / Router<br/>W_gate: d × E"]
    G --> S["Softmax → top-k selection"]
    S --> D["Dispatch tokens<br/>to k selected experts"]
    D --> E1["Expert 1 FFN<br/>W1_1, W2_1"]
    D --> E2["Expert 2 FFN<br/>W1_2, W2_2"]
    D --> EE["..."]
    D --> EN["Expert E FFN<br/>W1_E, W2_E"]
    X --> SE["Shared Expert FFN<br/>(always active)"]
    E1 --> C["Weighted combine<br/>Σ g_i · E_i(x)"]
    E2 --> C
    EE --> C
    EN --> C
    C --> A["+ Shared Expert output"]
    SE --> A
    A --> Y["Output hidden state<br/>(B × d)"]
```

The gate produces a probability distribution over $E$ experts, selects the top $k$, renormalizes, and dispatches each token to its $k$ chosen experts. The outputs are combined as a weighted sum and added to the shared expert output (if present).

### 1.3 Interleaving strategies

Not every layer needs to be MoE. Common patterns:

- **Every other layer** (Mixtral, Qwen-3 MoE): MoE at odd layers, dense FFN at even layers. Reduces all-to-all communication by half.
- **Every layer** (DeepSeek V3): all FFN layers are MoE with fine-grained experts. Maximizes sparsity ratio.
- **Last $N$ layers only** (some early MoE models): MoE near the output where representations are most specialized.

---

## 2. Gating functions — from softmax to top-$k$

### 2.1 The basic gate

The gating function maps a token representation $x \in \mathbb{R}^d$ to a distribution over $E$ experts:

$$
g(x) = \text{softmax}\!\big(W_g \, x\big)
$$

where $W_g \in \mathbb{R}^{E \times d}$ is a learned projection matrix (the "router weights"). The $i$-th component is:

$$
g_i(x) = \frac{e^{(W_g)_i \cdot x}}{\sum_{j=1}^{E} e^{(W_g)_j \cdot x}}
$$

This produces a full probability distribution, but we want sparse activation.

### 2.2 Top-$k$ routing with softmax

Select the $k$ experts with highest gate logits, then renormalize:

$$
g_i(x) = \begin{cases} \dfrac{e^{(W_g)_i \cdot x}}{\sum_{j \in \text{Top}_k} e^{(W_g)_j \cdot x}} & \text{if } i \in \text{Top}_k(x) \\[8pt] 0 & \text{otherwise} \end{cases}
$$

where $\text{Top}_k(x) = \underset{S \subseteq [E],\, |S|=k}{\arg\max} \sum_{i \in S} (W_g)_i \cdot x$.

**Derivation of the gradient signal:** The gate is differentiable with respect to $W_g$ only through the selected experts. For expert $i \in \text{Top}_k$:

$$
\frac{\partial g_i}{\partial (W_g)_j} = g_i \big(\delta_{ij} - g_j\big) \quad \text{for } j \in \text{Top}_k
$$

For $j \notin \text{Top}_k$: $\partial g_i / \partial (W_g)_j = 0$ (the top-$k$ selection is a hard mask; gradients do not flow to unselected experts through the gating path). This creates a **gradient starvation** problem — unselected experts receive no routing gradient and cannot improve their chances of being selected.

### 2.3 Sigmoid gating (DeepSeek V3)

Start with independent affinities $s_i=\sigma((W_g)_i x)$. Add $b_i$ to each **affinity** for selection. For the selected set $I$, retrieve the original affinities, normalize and multiply by a scale $a$.

$$y=E_{\rm shared}(x)+\sum_{i\in I}\frac{a\,s_i}{\sum_{j\in I}s_j}E_i(x).$$

V3 also restricts groups before the final top-k. The [inference code](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py#L535-L557) preserves the original scores, and the [configuration](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/config.json) sets $a=2.5$.

### 2.4 Noise injection for exploration

To prevent early collapse onto a small subset of experts, many implementations add Gaussian noise to the logits before top-$k$: $g_i^{\text{noisy}}(x) = (W_g)_i \cdot x + \epsilon$ where $\epsilon \sim \mathcal{N}(0, \sigma^2)$. Standard in Switch Transformer and Mixtral, omitted in DeepSeek V3 (bias-based balancing replaces it).

---

## 3. Load balance loss — the auxiliary loss derivation

### 3.1 The problem

Without explicit balancing, top-$k$ routing degenerates: a few experts receive most tokens (rich-get-richer via gradient flow), while others starve. At the extreme, all tokens route to the same $k$ experts and the remaining $E - k$ experts are dead parameters.

### 3.2 The auxiliary loss (Switch Transformer formulation)

Define for a batch of $N$ tokens:

$$
f_i = \frac{1}{N} \sum_{x \in \text{batch}} \mathbb{1}\!\big[i \in \text{Top}_k(x)\big]
$$

the fraction of tokens routed to expert $i$, and:

$$
p_i = \frac{1}{N} \sum_{x \in \text{batch}} \frac{e^{(W_g)_i \cdot x}}{\sum_{j} e^{(W_g)_j \cdot x}}
$$

the mean routing probability for expert $i$ (computed over all $E$ experts, not just top-$k$).

The auxiliary load balance loss is:

$$
\mathcal{L}_{\text{aux}} = \alpha \cdot N \cdot \sum_{i=1}^{E} f_i \cdot p_i
$$

**Derivation of why this works.** The hard assignment fractions $f_i$ are non-differentiable counts; gradients flow only through the router probabilities $p_i$. Since $\partial \mathcal{L}_{\text{aux}} / \partial p_i \propto f_i$, the router is pushed to lower the probability of exactly those experts that are currently overloaded — the product $f_i \cdot p_i$ penalizes any expert with both high routing probability *and* high realized assignment. Because hard assignments track router probabilities in expectation ($f_i \approx k \cdot p_i$), the loss behaves like $\alpha N k \sum_i p_i^2$, and by Cauchy–Schwarz $\sum_i p_i^2 \geq 1/E$ with equality iff the distribution is uniform. The minimum, at $f_i = k/E$ and $p_i = 1/E$, gives $\mathcal{L}_{\text{aux}} = \alpha \cdot N \cdot k/E$.

The coefficient $\alpha$ (typically $0.01$) controls the strength. Too high: model quality degrades (the loss dominates). Too low: imbalance persists. The $N$ factor normalizes across batch sizes.

### 3.3 The cost of auxiliary loss

The auxiliary loss directly trades load balance against model quality. At $\alpha = 0.01$, a typical 256-expert model sees a 0.2–0.5% degradation in final perplexity vs the unconstrained optimum. (Some implementations also add a $z$-loss: $\mathcal{L}_z = N^{-1} \sum_x \log^2(\sum_i e^{(W_g)_i \cdot x})$, which stabilizes logit magnitudes.) For DeepSeek V3's 671 B model, even 0.3% degradation is unacceptable — motivating the aux-loss-free approach.

---

## 4. Aux-loss-free balancing — DeepSeek V3 bias approach

### 4.1 The key insight

Instead of a penalty loss that pulls routing toward uniform, DeepSeek V3 adjusts routing *directly* via a per-expert bias that is updated online based on load statistics. No gradient flows through the bias; it is a control-theoretic update.

### 4.2 The bias update rule

For each MoE layer and expert $i$, maintain a bias $b_i$ initialized to zero. After routing each batch:

1. Compute expert load: $\ell_i = |\{x : i \in \text{Top}_k(x)\}|$.
2. Target load: $\bar{\ell} = N \cdot k / E_{\text{routed}}$.
3. Update: $b_i \leftarrow b_i + \gamma \cdot \text{sign}(\bar{\ell} - \ell_i)$.

The update speed $\gamma$ is a hyperparameter. DeepSeek-V3 retains a small sequence-wise auxiliary term to discourage extreme imbalances within individual sequences. [Report §2.1.2](https://arxiv.org/html/2412.19437#S2.SS1.SSS2)

### 4.3 A training step

For eight experts, top-2 routing and 128 tokens, the target is 32 of the 256 assignments per expert. Suppose counts are [28, 35, 31, 30, 40, 25, 33, 34]. Check that they sum to 256. With a toy step of 0.01 the fifth expert loses 0.01 of bias, while the sixth gains 0.01.

### 4.4 Follow one token

Ignore group limits for this example. Three candidate experts A, B and C have affinities [0.60, 0.51, 0.50]. Biases [0, −0.01, +0.01] give selection scores [0.60, 0.50, 0.51]. A and C win. Their mixture coefficients are $2.5(0.60/1.10)=1.364$ and $2.5(0.50/1.10)=1.136$ after rounding. Using C's biased score here would change the output.

### 4.5 Inference

The [released inference gate](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py#L525-L557) still uses the stored bias for selection. Loading a checkpoint freezes the training update. Zeroing its bias instead would switch the preceding example back to A and B.

---

## 5. Shared experts vs routed experts

### 5.1 The shared expert

A shared expert $E_{\text{shared}}$ is a standard FFN that processes *every* token regardless of routing decision:

$$
E_{\text{shared}}(x) = W_2^{\text{shared}} \cdot \sigma(W_1^{\text{shared}} \, x)
$$

Its output is added to the routed expert outputs. Motivation:

- **Common knowledge:** Many tokens require general linguistic/graphic processing (syntax, common patterns). A shared expert captures this without forcing every routed expert to redundantly learn it.
- **Training stability:** The shared expert provides a stable gradient path independent of routing decisions.
- **Routing capacity:** Routed experts can specialize in rarer patterns, improving their utilization.

### 5.2 FLOP accounting

For a model with $E_{\text{routed}}$ routed experts (each FFN hidden $d_{\text{ff,r}}$), $k$ selected per token, plus 1 shared expert (FFN hidden $d_{\text{ff,s}}$):

$$
C_{\text{MoE\,FFN}} = \underbrace{2 d \cdot d_{\text{ff,s}}}_{\text{shared}} \;+\; \underbrace{k \cdot 2 d \cdot d_{\text{ff,r}}}_{\text{routed}}
$$

DeepSeek V3 uses $d_{\text{ff,s}} = d_{\text{ff,r}}$ (same hidden dimension for shared and routed), so the shared expert adds a fixed $1/k$ overhead to the routed compute. For top-8 out of 256, this is 12.5% overhead for the stability and quality gains.

### 5.3 Parameter accounting

$$
N_{\text{MoE\,FFN}} = \underbrace{2 d \cdot d_{\text{ff,s}}}_{\text{shared}} \;+\; \underbrace{E_{\text{routed}} \cdot 2 d \cdot d_{\text{ff,r}}}_{\text{all routed}} \;+\; \underbrace{d \cdot E_{\text{routed}}}_{\text{gate}}
$$

The gate is tiny ($d \times E$) relative to the expert parameters. For DeepSeek V3: gate $\approx 7{,}168 \times 256 \approx 1.8$ M params — negligible against 671 B total.

---

## 6. Fine-grained experts — the DeepSeek V3 design

### 6.1 Motivation

Traditional MoE uses $E = 8$–$16$ experts with $d_{\text{ff}} = 4d$ (same as dense FFN). DeepSeek V3 uses $E = 256$ routed experts with $d_{\text{ff}} \approx d/4$ — each expert is much smaller. This is "fine-grained" MoE.

### 6.2 The architectural choice

For a fixed per-token FLOP budget $C = k \cdot 2 d \cdot d_{\text{ff}}$:

- **Coarse-grained** (Mixtral): $E = 8$, $k = 2$, $d_{\text{ff}} = 4d$. Total params = $8 \times 2 d \times 4d = 64 d^2$.
- **Fine-grained** (DeepSeek V3): $E = 256$, $k = 8$, $d_{\text{ff}} = d/4$. Total params = $256 \times 2 d \times d/4 = 128 d^2$. Same FLOPs per token ($k \cdot 2d \cdot d_{\text{ff}} = 8 \cdot 2d \cdot d/4 = 4 d^2$), but 2× the total parameters.

### 6.3 Why fine-grained wins

1. **More specialization:** 256 small experts can each learn a narrower function. Two large experts must each be generalists.
2. **Better routing granularity:** Top-8 from 256 gives 640 possible expert combinations ($\binom{256}{8} \gg \binom{8}{2}$), enabling finer-grained matching of token types to expert knowledge.
3. **Higher sparsity ratio:** Only 8/256 = 3.1% of routed parameters are active per token, vs 2/8 = 25% for Mixtral. The capacity-to-compute ratio is 32:1 vs 4:1.
4. **More even load:** With 256 experts and top-8, the expected load per expert is $8/256 = 3.1\%$, which is close to uniform even without strong balancing.

### 6.4 DeepSeek V3 specifics

| Parameter | Value |
|---|---|
| Routed experts | 256 |
| Top-$k$ | 8 |
| Expert FFN hidden ($d_{\text{ff}}$) | 2,048 |
| Model hidden ($d$) | 7,168 |
| Shared experts | 1 (same $d_{\text{ff}}$) |
| MoE layers | 58 after three dense layers |
| Total params | 671 B |
| Active params per token | 37 B |

The eight routed experts contribute $8\cdot2048=16{,}384$ intermediate channels per token. Adding the shared expert gives 18,432.

---

## 7. Expert parallelism (EP) — MoE at NVL72 / Helios scale

### 7.1 The EP mechanism

Expert parallelism assigns different experts to different GPUs. For $P$ GPUs and $E$ routed experts, each GPU hosts $E/P$ experts (assuming $E \mod P = 0$). The forward pass requires two all-to-all communications per MoE layer:

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
sequenceDiagram
    participant GPU0 as GPU 0
    participant GPU1 as GPU 1
    participant GPUp as GPU P-1

    Note over GPU0,GPUp: All GPUs hold full batch of tokens
    GPU0->>GPU1: All-to-all dispatch:<br/>send tokens whose experts live on GPU 1
    GPU0->>GPUp: All-to-all dispatch:<br/>send tokens whose experts live on GPU P-1
    Note over GPU0,GPUp: Each GPU now holds tokens for its local experts
    Note over GPU0,GPUp: Local expert computation
    GPU0->>GPU1: All-to-all combine:<br/>return expert outputs to original GPU
    GPU0->>GPUp: All-to-all combine:<br/>return expert outputs to original GPU
    Note over GPU0,GPUp: Each GPU reassembles full batch with expert outputs
```

**Step 1 (dispatch):** Each GPU partitions its tokens by their routed expert assignments and sends each partition to the GPU hosting that expert. Communication volume: $N \cdot d \cdot k / P$ per GPU pair (each token sends $d$ floats to $k$ of $P$ destinations, on average $k/P$ per destination).

**Step 2 (local compute):** Each GPU runs its $E/P$ local experts on the received tokens. No communication.

**Step 3 (combine):** Reverse of dispatch — return expert outputs to the originating GPU. Same communication volume.

### 7.2 Communication volume derivation

Let $N$ be the **global** token count spread evenly over $P$ ranks. Assume $k$ independently transmitted assignments per token, uniform destinations and $b$ bytes per hidden element in both directions. Each rank starts with $N/P$ tokens. The expected remote fraction is $(P-1)/P$. Count outgoing dispatch and outgoing combine traffic per rank.

$$V_{\rm rank}=2\frac{N}{P}dk\frac{P-1}{P}b.$$

With $N=4096$, $d=7168$, $k=8$, $P=72$ and $b=1$, this is 6.43 MB per rank per layer or 463 MB across all ranks. At 58 MoE layers, a rank sends about 373 MB. This estimate excludes metadata, skew and coalescing assignments that share a destination. If combine uses two-byte elements, replace $2b$ by $1+2=3$.

### 7.3 DeepEP dispatch and combine

[DeepEP V2.6](https://github.com/deepseek-ai/DeepEP#news) exposes `EPBuffer` for both high-throughput and low-latency operation. Dispatch sends activations to the ranks holding the selected experts and records how to return each result. Combine restores the original token order and reduces contributions. Both phases use SM resources, so allocating more communication SMs can slow a concurrent expert GEMM.

### 7.4 When a replica helps

Suppose two ranks each handle 32 token assignments per millisecond. The router sends 96 assignments to expert A on rank 0 and 32 to B on rank 1. The slower rank needs 3 ms. Place a copy of A on rank 1 and move 32 A assignments there. Each rank now has 64 assignments and needs 2 ms. The saving is 1 ms before any redistribution, extra communication or synchronization. DeepEP supports redundant expert planning. [MoonEP](../L7_Training_Stack/01_Parallelism_Strategies.md#45-temporary-expert-replicas-with-moonep) shows why the useful lifetime of a copy matters in training.

### 7.5 Worked Example — Token Dispatch and Gather on Expert Parallelism

Consider a simplified setup: $P = 4$ GPUs, $E = 8$ routed experts (2 per GPU), $k = 2$, $d = 4$, batch of $N = 4$ tokens.

**Expert placement:**
- GPU 0: experts 0, 1
- GPU 1: experts 2, 3
- GPU 2: experts 4, 5
- GPU 3: experts 6, 7

**Routing decisions** (top-2 per token):
| Token | Selected experts | Destination GPUs |
|---|---|---|
| $t_0$ | 1, 5 | GPU 0, GPU 2 |
| $t_1$ | 2, 7 | GPU 1, GPU 3 |
| $t_2$ | 0, 3 | GPU 0, GPU 1 |
| $t_3$ | 5, 6 | GPU 2, GPU 3 |

**Dispatch (all-to-all):** Each GPU sends its tokens to the GPUs hosting their selected experts.

| Source GPU | Tokens held | Sends to GPU 0 | Sends to GPU 1 | Sends to GPU 2 | Sends to GPU 3 |
|---|---|---|---|---|---|
| GPU 0 | $t_0, t_1$ | $t_0$ (expert 1) | $t_1$ (expert 2) | $t_0$ (expert 5) | $t_1$ (expert 7) |
| GPU 1 | $t_2$ | $t_2$ (expert 0) | $t_2$ (expert 3) | — | — |
| GPU 2 | $t_3$ | — | — | $t_3$ (expert 5) | $t_3$ (expert 6) |
| GPU 3 | — | — | — | — | — |

Communication volume (dispatch): each token sends $d = 4$ floats to $k = 2$ GPUs. Total data: $4 \times 4 \times 2 \times (P-1)/P = 32 \times 3/4 = 24$ floats = 96 bytes (FP32). With FP8: 24 bytes.

**Local expert computation:** After dispatch, each GPU processes the received tokens through its local experts:
- GPU 0: $t_0$ through expert 1, $t_2$ through expert 0
- GPU 1: $t_1$ through expert 2, $t_2$ through expert 3
- GPU 2: $t_0$ through expert 5, $t_3$ through expert 5
- GPU 3: $t_1$ through expert 7, $t_3$ through expert 6

**Gather (all-to-all, reverse):** Each GPU returns expert outputs to the originating GPU. Same communication volume as dispatch.

**Total communication per MoE layer:** $2 \times N \times d \times k \times (P-1)/P = 2 \times 4 \times 4 \times 2 \times 0.75 = 48$ floats $= 192$ bytes (FP32).

Scaling to DeepSeek V3: $N = 4096$, $d = 7168$, $k = 8$, $P = 72$, per layer: $2 \times 4096 \times 7168 \times 8 \times 71/72 = 46.1$ M floats $= 46.1$ MB (FP8).

### 7.6 NVL72 and Helios as MoE machines

NVL72 (72 GB200 GPUs fully connected via NVLink-5) is architecturally optimized for MoE:

- **Fabric bandwidth.** Aggregate link capacity sums endpoints. Measure the actual all-to-all with realistic placement, message sizes and expert skew.
- **Single-rack domain:** All 72 GPUs are within one rack — the all-to-all has no inter-rack hops. This is critical because MoE all-to-all is latency-sensitive (it is on the critical path of every MoE layer).
- **Expert placement.** Distribute 256 experts over 72 GPUs by assigning four experts to 40 GPUs and three to 32. Equal probability per expert would still put more load on the four-expert ranks.

AMD's Helios connects 72 GPUs over UALoE. At four equal-size experts per GPU, one rack can hold 288 experts if memory allows. Crossing the rack boundary introduces scale-out traffic. [AMD architecture](https://www.amd.com/en/technologies/cdna.html)

---

## 8. Capacity factor and token dropping

### 8.1 The capacity factor problem

Consider a fixed-buffer implementation that discards excess assignments. Under uniform placement, the mean load is $\mu=Nk/P$ and each rank reserves $\lceil C_f\mu\rceil$ slots. Compare this policy with a dropless implementation that schedules variable amounts of work.

### 8.2 Token dropping rates

If each assignment independently chooses a rank uniformly, its rank load has distribution $\mathrm{Binomial}(Nk,1/P)$. Real routes can be correlated. Record the actual assignment count $X_j$ per rank and estimate overflow as $\sum_j\max(0,X_j-\lceil C_f\mu\rceil)$. Two overflowing assignments can belong to the same token.

### 8.3 The tradeoff

With 512 expected assignments per rank and 7,168 FP8 bytes per assignment, increasing $C_f$ from 1 to 1.25 adds 128 slots or 896 KiB per rank per buffer. This covers a peak of 640. A larger peak still requires an overflow policy.

### 8.4 Load balancing at serving time — dynamic capacity, token dropping, and expert replication

During inference (serving), load balancing takes a different character than during training:

**Dynamic capacity factor.** At serving time, batch composition changes every step as new requests arrive and old ones complete. The load per expert varies unpredictably. Production systems use a *dynamic* capacity factor that adjusts per-step:

$$
C_f^{(t)} = \max\!\left(1.0,\; \frac{\max_i \ell_i^{(t)}}{N \cdot k / P}\right)
$$

where $\ell_i^{(t)}$ is the actual load on GPU $i$ at step $t$. When an expert is overloaded, $C_f$ increases to accommodate the excess. When load is balanced, $C_f = 1.0$.

**Worked example: token dropping and expert overload.** Consider DeepSeek V3 serving on $P = 8$ GPUs, $E = 256$ routed experts, $k = 8$, batch $N = 256$ tokens. Each GPU hosts $256/8 = 32$ experts. Expected tokens per GPU: $256 \times 8 / 8 = 256$.

With $C_f = 1.0$: buffer capacity per GPU = 256 tokens. If GPU 3 receives 300 tokens (because its experts are popular for the current batch), 44 tokens are dropped — their expert computation is skipped. The output for those tokens uses only the remaining $k - d$ experts (where $d$ is the number of drops for that token).

With DeepSeek V3's near-perfect balance (load imbalance factor $< 1.05$), the maximum load per GPU is $\leq 256 \times 1.05 = 269$. At $C_f = 1.1$ (modest padding): buffer = 282, and no tokens are dropped.

For a code-generation workload where expert 37 (say, a Python-syntax specialist) is selected by 20% of tokens instead of the expected $8/256 = 3.1\%$:
- Expert 37's GPU receives $256 \times 20\% / k \times k = 51$ tokens for expert 37 alone, plus tokens for its other 31 experts.
- Without replication: this GPU is overloaded.
- With expert 37 replicated on GPU 5: tokens for expert 37 are split round-robin between GPU 3 and GPU 5. Each gets $\approx 26$ tokens for expert 37. Load rebalanced.

**Token dropping quality impact.**

- **Training:** Token dropping during training is catastrophic — it creates a train/serve mismatch and prevents gradient flow. All production MoE models avoid drops during training via proper balancing.
- **Inference:** Occasional drops ($< 1\%$ of tokens) have minimal quality impact because the shared expert still processes every token. The shared expert provides a "floor" of computation that prevents any token from receiving zero expert output.

**Expert replication across GPUs.** For frequently-selected experts (hot experts), production systems replicate the expert's weights on multiple GPUs. This reduces the load per GPU for that expert and decreases the probability of token dropping:

1. **Identify hot experts:** Track routing frequency over a moving window. Experts consistently receiving $> 1.5 \times$ the expected load are candidates for replication.
2. **Replicate:** Copy the expert's FFN weights to an additional GPU. The routing is then split between the original and replica (round-robin or least-loaded).
3. **Memory cost.** One V3 expert replica adds $3\cdot7168\cdot2048=44{,}040{,}192$ weights, or 44 MB in FP8 before scales.

In practice, expert replication is used only for the top 2--3 most popular experts, and only during peak load periods. The bias-based balancing in DeepSeek V3 reduces the need for replication by achieving near-perfect balance, but some workloads (e.g., code generation where certain expert specializations are disproportionately useful) still benefit from targeted replication.

---

## 9. Comparison of MoE architectures

| Checkpoint | Total | Active | Routed experts | Source |
|---|---:|---:|---:|---|
| DeepSeek-V3 | 671B | 37B | 256 | [Report](https://arxiv.org/abs/2412.19437) |
| Llama 4 Maverick | 400B | 17B | 128 | [Model card](https://huggingface.co/meta-llama/Llama-4-Scout-17B-16E-Instruct) |
| Qwen3.5-397B-A17B | 397B | 17B | 512 | [Model card](https://huggingface.co/Qwen/Qwen3.5-397B-A17B) |

Maverick and Qwen3.5 have similar advertised active counts. Their different expert counts change placement granularity. On 64 ranks, uniform sharding assigns two Maverick experts or eight Qwen experts per rank in a routed layer. Compare bytes per expert and measured load skew before choosing a layout.

---

## 9a. Expert Choice routing — experts select tokens

### 9a.1 The token-choice vs expert-choice distinction

All routing schemes discussed so far (Sections 2–4) are **token-choice**: each token selects its top-$k$ experts. The gating function scores experts for a given token and picks the best $k$.

The fundamental problem: popular experts get overloaded while unpopular experts sit idle. Auxiliary losses and bias-based balancing mitigate but do not eliminate this — they impose a soft penalty that trades model quality for load uniformity.

**Expert Choice (EC) routing** inverts the selection: instead of tokens choosing experts, **experts choose tokens**. Each expert selects exactly its top-$k$ tokens from the batch.

### 9a.2 Mechanism

Given a batch of $N$ tokens and $E$ experts, the gating matrix is $G \in \mathbb{R}^{N \times E}$ where $G_{ij} = (W_g)_j \cdot x_i$ is the affinity of token $i$ for expert $j$.

- **Token-choice:** for each row (token), select top-$k$ columns (experts).
- **Expert Choice:** **transpose** the gating matrix. For each row of $G^T$ (each expert), select top-$k_e$ columns (tokens). Each expert picks exactly $k_e$ tokens.

$$
\text{Expert Choice:} \quad \mathcal{T}(j) = \underset{S \subseteq [N],\, |S|=k_e}{\arg\max} \sum_{i \in S} G_{ij}
$$

Each expert processes exactly $k_e$ tokens. Total tokens processed across all experts = $E \cdot k_e$. For the system to be balanced:

$$
k_e = \frac{N \cdot k_{\text{avg}}}{E}
$$

where $k_{\text{avg}}$ is the average number of experts per token in the equivalent token-choice setup.

### 9a.3 The key property: guaranteed perfect load balance

By construction, every expert processes exactly $k_e$ tokens. There is no load imbalance — zero wasted compute, zero token dropping, and no auxiliary loss needed. This eliminates the entire balancing apparatus (Section 3) and the capacity factor machinery (Section 8).

### 9a.4 The tradeoff: non-uniform token coverage

The asymmetry: in token-choice, every token sees exactly $k$ experts (uniform). In expert-choice, tokens may be selected by 0, 1, or many experts — the coverage is non-uniform. Some tokens may be processed by no expert (dropped from the MoE path), while others are processed by many.

In practice, for large batches ($N \gg E$), the distribution of expert assignments per token is approximately Poisson with mean $k_{\text{avg}}$. The probability of a token being selected by zero experts is $e^{-k_{\text{avg}}}$ — for $k_{\text{avg}} = 2$, this is ~13.5%. Mitigations:

- Shared experts (Section 5) guarantee every token gets at least the shared-expert computation.
- A minimum-token guarantee can be added: after expert-choice selection, tokens with zero assignments are forcibly routed to their highest-affinity expert.
- At large batch sizes ($N > 4E$), the non-uniformity becomes negligible.

### 9a.5 Results and status

Google Research (Zhou et al., 2022; additional follow-ups through 2024) shows Expert Choice achieves similar or better model quality compared to token-choice routing with auxiliary loss, while providing:

- **Zero load imbalance** — every expert is fully utilized.
- **No auxiliary loss** — no quality–balance tradeoff.
- **Better throughput** — no capacity-factor padding, no dropped tokens, no load-balancing overhead.

Expert choice fixes work per expert but allows variable coverage per token. Log the fraction of tokens receiving zero assignments before changing the expert quota.

---

## 9b. MoE inference optimizations beyond EP

Expert parallelism (Section 7) distributes experts across GPUs, but inference introduces additional optimization axes beyond the EP communication pattern.

### 9b.1 Expert weight caching

In typical MoE workloads, **token routing is highly skewed**: ~80% of tokens activate ~20% of experts (the "hot" experts). This creates an opportunity for tiered caching:

- **Hot experts** (top ~20%): keep weights resident in GPU SRAM (SMEM/L2) or at minimum in HBM. These experts are accessed every batch and benefit from zero load latency.
- **Warm experts** (next ~30%): keep in HBM, loaded into SRAM on-demand. Moderate access frequency justifies HBM residency but not SRAM pinning.
- **Cold experts** (bottom ~50%): offload to CPU DRAM or NVMe. Load on-demand via async DMA when a rare token routes to them.

The caching policy can be determined online by tracking a running average of each expert's routing frequency (exponential moving average over the last $N$ batches). Experts that drop below a threshold are evicted from HBM to CPU.

For a V3 layer, retaining 52 FP8 experts occupies about $52\cdot44.04=2{,}290$ MB. Across 58 layers this is roughly 133 GB before any other weights.

### 9b.2 Dynamic expert loading

Rather than keeping all expert weights in HBM simultaneously, load them on-demand as the routing decision is made per token:

1. **Routing phase:** the gating function runs for all tokens in the batch, producing expert assignments.
2. **Prefetch phase:** based on the routing schedule, issue async DMA transfers to load the required expert weights from CPU/NVMe to GPU HBM.
3. **Overlap with compute:** while expert $E_i$ computes on its assigned tokens, the weights for expert $E_{i+1}$ are already in flight. The compute of one expert overlaps with the loading of the next.

This is analogous to software pipelining: the latency of loading expert weights is hidden behind the computation of the preceding expert. The constraint is that each expert's compute time must be at least as long as the weight-load time:

$$
t_{\text{compute}}(E_i) \geq t_{\text{load}}(E_{i+1})
$$

A 44.04 MB expert takes at least $44.04/64000=0.000688$ seconds or 688 microseconds over a 64 GB/s link. Its three projections for 128 tokens require $2\cdot44.04\cdot10^6\cdot128=11.27$ GFLOPs. At an assumed 1,000 TFLOP/s that is 11.27 microseconds. A single expert computation cannot hide the transfer in this scenario.

### 9b.3 Expert batching

When weights dominate traffic, one matrix of shape $d\times f$ reads $dfb$ bytes and does $2Bdf$ FLOPs for $B$ assigned tokens. The resulting intensity is approximately $2B/b$ FLOPs per byte. With FP8 weights, assigning 16 tokens gives 32 FLOPs per weight byte. Input and output traffic reduce this number.

### 9b.4 Expert quantization at different precisions

Not all experts need the same numerical precision. The tiered caching strategy extends to precision:

- **Hot experts:** FP16 (full quality, accessed most frequently — quality matters most).
- **Warm experts:** FP8 (acceptable quality degradation, half the memory/bandwidth).
- **Cold experts:** INT4 (significant quality loss but acceptable for rarely-routed experts; 4× compression vs FP16).

The gating function can incorporate a quality signal — if an expert's output has high gate weight (the token strongly prefers this expert), route it at higher precision. Weakly-selected experts contribute less to the output, so their quantization error is attenuated by the gate weight.

For one V3 MoE layer, 52 FP16, 76 FP8 and 128 packed INT4 routed experts occupy $(52\cdot2+76+128/2)\cdot44.04=10{,}746$ MB before scales. All-FP16 uses about 22,548 MB.

### 9b.5 Predicting the next route

A deeper gate consumes the hidden state produced by the preceding layers. An early prediction can guide speculative prefetch, but check it against the actual gate once the hidden state arrives. Expert 42 in two different layers generally has different weights. Key a cache by layer as well as expert ID.

---

## 10. FLOP and memory math — MoE vs dense

### 10.1 Per-token FLOPs

A gated FFN of width $f$ contains three matrices with $df$ weights each. Count a multiply-add as two FLOPs and ignore elementwise work. The dense cost is $6df$ and the MoE cost with one shared expert is $6d(kf_r+f_s)$, excluding routing. For V3 the combined active width is $9\cdot2048=18{,}432$. Against a hypothetical gated dense width of $4\cdot7168=28{,}672$, the ratio is 0.643.

### 10.2 Memory footprint

Count all $E$ routed experts even when only $k$ run. For a gated layer, add $3d(Ef_r+f_s)$ expert weights and $dE$ router weights. Sum over layers, include non-expert parameters and multiply the total parameter count by the stored bytes per weight.

For DeepSeek V3 (FP8 weights, FP16 for this comparison):

$$
M_{\text{V3}} \approx 2 \cdot 671 \times 10^9 = 1{,}342\,\text{GB (FP16)} \quad ; \quad 671\,\text{GB (FP8)}
$$

This is why MoE models require multi-GPU serving: 671 GB exceeds any single GPU's HBM. With tensor parallelism $TP = 8$ on DGX B200 (180 GB each): $671 / 8 \approx 84$ GB per GPU — fits with room for KV cache.

### 10.3 The bandwidth question

Decode is memory-bandwidth-bound. For MoE decode:

$$
\text{Bytes per token} = \underbrace{N_{\text{active}} \cdot 2\,\text{B}}_{\text{weight read (FP16)}} \;+\; \underbrace{2 \cdot k \cdot d \cdot 2\,\text{B}}_{\text{activation I/O}}
$$

For 37B active FP8 weights with a single use each, the read is 37 GB. At an assumed aggregate 8 TB/s that takes 4.625 ms before communication and KV reads. The 671 GB total weight payload requires multiple 180 GB GPUs, so the relevant bandwidth is the sustained rate across the ranks that actually serve the token.

For a batch, count distinct experts touched. If two tokens choose eight experts each and share three, the batch reads weights for up to $8+8-3=13$ distinct routed experts in that layer with perfect reuse. The token count doubled while the number of distinct expert reads rose by a factor of 13/8.

---

## 11. End-to-end cause / effect

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TD
    A["MoE design goal:<br/>decouple capacity from compute"] --> B["Fine-grained experts:<br/>E=256, k=8, small d_ff"]
    B --> C["18:1 capacity/compute ratio"]
    C --> D["671 B params, 37 B active"]
    D --> E["FP8 payload needs ≥4 devices at 180 GB each"]
    E --> F["Expert parallelism: each GPU holds E/P experts"]

    A --> G["Sigmoid gating + bias"]
    G --> H["Aux-loss-free balancing"]
    H --> I["Bias changes selection"]
    I --> J["Measure assignment skew"]

    F --> K["All-to-all communication per MoE layer"]
    K --> L["NVL72 non-blocking fabric"]
    L --> M["Estimate bytes per rank"]
    M --> N["Measure exposed collective time"]

    D --> O["671 GB weights (FP8)"]
    O --> P["TP=8 on B200: ~84 GB/GPU"]
    P --> Q["Decode bandwidth: 37 GB/tok active"]
    Q --> R["4.625 ms at an assumed 8 TB/s aggregate"]

    B --> S["256 experts × 58 layers"]
    S --> T["DeepEP chunked all-to-all"]
    T --> U["FP8 dispatch, compute overlap"]
    U --> V["Compare matched traces"]
```

---

## 12. Numbers to memorize

| # | Quantity | Value | Why it matters |
|---|---|---|---|
| 1 | DeepSeek V3 total params | 671 B | Largest open-weights MoE |
| 2 | DeepSeek V3 active params | 37 B | Only 5.5% of total active per token |
| 3 | V3 capacity/compute ratio | 18:1 | The core MoE advantage |
| 4 | V3 routed experts | 256 | Fine-grained design |
| 5 | V3 top-$k$ | 8 | 8/256 = 3.1% of routed params active |
| 6 | V3 expert FFN hidden | 2,048 | 44.04M weights per expert |
| 7 | Mixtral experts | 8, top-2 | Simplest production MoE |
| 8 | Mixtral routed expert ratio | 4:1 | 8 experts, 2 selected |
| 9 | Shared expert overhead | $1/k$ of routed FLOPs | 12.5% for V3 |
| 10 | Gate weights | 1,835,008 | $7168\cdot256$ per layer |
| 11 | Example outgoing bytes per rank | 6.43 MB | §7.2 |
| 12 | Number of routed layers | 58 | DeepSeek-V3 |
| 13 | Width of active experts | 18,432 | Eight routed plus one shared |
| 14 | V3 routing scale | 2.5 | Applied after normalization |
| 15 | FP8 replica | 44.04 MB | Before scales |
| 16 | Example replica saving | 1 ms | §7.4 before overhead |
| 17 | Example weight read | 4.625 ms | 37 GB at 8 TB/s |
| 18 | V3 weight memory (FP8) | ~671 GB | Requires TP ≥ 4 on B200 |
| 19 | NVL72 GPUs | 72 | Matches E=256 at ~3.5 experts/GPU |
| 20 | NVL72 fabric bandwidth | 130 TB/s | Non-blocking all-to-all |
| 21 | V3 training compute | 2.788 M H800 GPU-hrs | ~$5.6 M at $2/GPU-hr |
| 22 | Auxiliary loss $\alpha$ (Switch Transformer) | 0.01 | Standard value |
| 23 | Bias step size $\gamma$ (V3) | 0.01 | Bang-bang controller rate |

---

## 13. Worked problems

**Q1.** *A model uses $E = 64$ routed experts with top-$k = 4$ and expert FFN hidden $d_{\text{ff}} = 2048$. Model hidden dimension $d = 4096$. There is no shared expert. Compute: (a) the capacity/compute ratio, (b) per-token FLOPs for one MoE FFN layer, and (c) total FFN parameters for this layer.*

(a) Each token activates $k = 4$ of $E = 64$ experts. Capacity/compute ratio = $E/k = 64/4 = 16:1$.

(b) For three gated projections, $4\cdot6\cdot4096\cdot2048=201.3$ MFLOPs per token before routing.

(c) $64\cdot3\cdot4096\cdot2048+4096\cdot64=1{,}610{,}874{,}880$ parameters including the router.

**Q2.** Repeat §7.2 with 8,192 global tokens. Assume 500 GB/s of sustained one-way traffic per rank and 1,000 TFLOP/s per rank.

Doubling the tokens gives 12.87 MB of outgoing traffic per rank, about 25.7 microseconds. A rank handles $8192\cdot8/72=910.2$ routed assignments on average. Each requires $2\cdot44{,}040{,}192$ FLOPs. That totals 80.2 GFLOPs or 80.2 microseconds. With no overlap these add to 105.9 microseconds before startup and load skew. Perfect overlap would still leave the larger component.

**Q3.** Does minimizing the auxiliary loss over assignment fractions at fixed probabilities guarantee uniform routing?

For fixed $p$, minimize $\sum_i f_i p_i$ subject to $\sum_i f_i = k$ and $f_i \geq 0$. This is a linear program. The Lagrangian is $\mathcal{L} = \sum_i f_i p_i - \lambda(\sum_i f_i - k)$. Setting $\partial \mathcal{L} / \partial f_i = p_i - \lambda = 0$ gives $p_i = \lambda$ for all $i$ with $f_i > 0$. This is achievable only when $p_i$ is constant across the support of $f$. When $p_i$ is uniform ($= 1/E$), any feasible $f$ gives the same objective value $k/E$ — the loss is constant and the balancing pressure is neutral. When $p_i$ is non-uniform, the loss is minimized by concentrating $f_i$ on experts with smallest $p_i$ — i.e., routing tokens *away* from high-probability experts. The dual argument holds for fixed $f$.

**Q4.** For 2,048 tokens, two assignments per token and eight ranks, how much overflow might a buffer sized to the mean see?

Assume independent uniform destinations. The mean is $4096/8=512$ and the standard deviation is $\sqrt{4096(1/8)(7/8)}=21.17$. For a normal approximation, expected positive excess above the mean is $\sigma/\sqrt{2\pi}=8.45$ per rank. Across eight ranks that is about 68 assignments. Estimating lost tokens requires knowing which assignments share a token.

**Q5.** Why does a dropless implementation still need load balancing?

If the busiest rank receives 640 assignments while the mean is 512, then at equal per-assignment cost the busiest rank takes 25% longer than the mean. A synchronization point exposes the tail. The [DeepSeek-V3 report](https://arxiv.org/html/2412.19437#S2.SS1) describes avoiding drops while managing load. Serving all assignments and achieving perfectly even load are separate goals.

---

## 14. References

- Fedus et al., *Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity*, JMLR 2022.
- Jiang et al., *Mixtral of Experts*, arXiv 2401.04088, 2024.
- DeepSeek-AI, *DeepSeek-V3 Technical Report*, arXiv 2412.19437, 2024.
- DeepSeek-AI, *DeepEP: an efficient expert-parallel communication library*, 2025.
- Lewis et al., *ST-MoE: Designing Stable and Transferable Sparse Models*, arXiv 2203.07406, 2022.
- Lepikhin et al., *GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding*, ICLR 2021.
- Rajbhandari et al., *DeepSpeed-MoE: Advancing Mixture-of-Experts Inference and Training*, MLSys 2022.
- Zhou et al., *Qwen-3 Technical Report*, 2025.
- Meta AI, *Llama-4 Model Card*, 2025.

---

**Up the stack:** [Distributed_Training](../L7_Training_Stack/03_Distributed_Training.md), [Frontier_Models_2025_2026](07_Frontier_Models_2025_2026.md).
**Down the stack:** [Transformer_Internals](01_Transformer_Internals.md), [Attention_Mechanisms](02_Attention_Mechanisms.md), [Cutting_Edge_Kernels](../L5_Kernels_and_Programming/06_Cutting_Edge_Kernels.md).
