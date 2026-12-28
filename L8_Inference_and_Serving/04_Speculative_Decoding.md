# Speculative Decoding — Draft-then-Verify for Faster Inference

> **Layer:** L8. **Prerequisites:** [Batching_and_Scheduling](03_Batching_and_Scheduling.md), [Transformer_Internals](../L6_Algorithms_and_Models/01_Transformer_Internals.md). **Hands off to:** [Inference_Frameworks](08_Inference_Frameworks.md), [Production_Architecture](15_Production_Architecture.md).

---

## 0. Why This Page Exists

Decode-phase inference for large language models is memory-bandwidth-bound: every step reads the full weight matrix from HBM whether the model emits one token or scores ten. Speculative decoding exploits this slack by guessing several future tokens cheaply, then verifying them in a single target-model forward pass that costs essentially the same as a normal decode step. Every accepted token is pure throughput gain. The method delivers $1.5$--$4\times$ wall-clock speedup with no retraining, no hardware changes, and --- when implemented correctly --- no change to the output distribution.

This page derives speculative sampling and its speedup model. Follow the verification rule first, then work through the EAGLE and DFlash drafters to see where they get their proposals, what the target verifies, and when the extra work pays off.

---

## 1. The Bandwidth Bottleneck

### 1.1 Decode Is Memory-Bound

During autoregressive decode, each step processes one token per sequence. The arithmetic intensity of a single-token decode step for a model with $P$ parameters in FP16 is:

$$\text{AI} = \frac{2P \;\text{FLOPs}}{2P \;\text{bytes}} = 1 \;\text{FLOP/byte}$$

Each parameter is read once (2 bytes in FP16) and participates in one multiply-accumulate (2 FLOPs). On an H100 SXM the roofline ridge point is approximately 295 FLOP/byte ($989$ TFLOPS $\div$ $3.35$ TB/s). Decode sits at $1/295 \approx 0.3\%$ of ridge --- deep in the memory-bound regime.

### 1.2 Free Verification

Adding $K$ candidate tokens to the verification batch increases FLOPs by $\sim K\times$ but does **not** increase the dominant cost: reading the weight matrix from HBM. Those extra tokens are scored with arithmetic intensity $\approx K$ FLOP/byte, still far below ridge. The bandwidth cost is essentially unchanged, so $K$ verified tokens cost roughly the same wall-clock time as one baseline token.

**Worked example.** Llama-3-70B FP16 on H100 SXM:

| Quantity | Value |
|----------|-------|
| Weight bytes | $140$ GB |
| HBM bandwidth | $3.35$ TB/s |
| Time to read weights (dominant cost) | $140 / 3350 \approx 42$ ms |
| FLOPs for 1 token | $2 \times 70 \times 10^9 = 140$ GFLOP |
| FLOPs for $K=5$ tokens | $700$ GFLOP |
| H100 FP16 throughput | $989$ TFLOPS |
| Compute time for 5 tokens | $700 / 989{,}000 \approx 0.7$ ms |
| Compute time for 1 token | $0.14$ ms |

Both are dwarfed by the 42 ms memory read. The five-token batch finishes in $\approx 42.7$ ms vs $\approx 42.1$ ms for one token --- a $<2\%$ increase in wall-clock time for a potential $5\times$ increase in tokens emitted.

---

## 2. Vanilla Speculative Decoding

### 2.1 Algorithm

Two models: a **draft model** $q$ (small, fast) and a **target model** $p$ (large, accurate). The draft proposes $\gamma$ tokens autoregressively; the target verifies them all in one forward pass.

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TD
    CTX["Context tokens"] --> DRAFT["Draft model q<br/>autoregressive, γ steps"]
    DRAFT --> CAND["Candidates x₁, x₂, …, x_γ"]
    CAND --> VERIFY["Target model p<br/>single forward pass<br/>scores all γ+1 positions"]
    VERIFY --> ACCEPT{"Rejection sampling<br/>for each position"}
    ACCEPT -->|Accept all + bonus| EMIT_ALL["Emit γ+1 tokens"]
    ACCEPT -->|Reject at position i| EMIT_PARTIAL["Emit i-1 accepted tokens<br/>plus one correction"]
```

**Pseudocode:**

```text
Input: context, draft model q, target model p, draft length γ

# Phase 1: Draft
for i = 1 to γ:
    q_i = q(· | context, x_1, ..., x_{i-1})
    x_i ~ q_i

# Phase 2: Verify (single target forward pass)
p_1, ..., p_γ, p_{γ+1} = target_forward(context, x_1, ..., x_γ)
# p_i is the target distribution at position i
# p_{γ+1} is the distribution conditioned on all γ candidates

# Phase 3: Rejection sampling
# Sample from the residual at the first rejection.
for i = 1 to γ:
    r ~ Uniform(0, 1)
    if r < min(1, p_i(x_i) / q_i(x_i)):
        accept x_i
    else:
        # Rejection: sample correction from residual distribution
        x' ~ Normalize(max(0, p_i - q_i))
        emit (x_1, ..., x_{i-1}, x')
        return

# All accepted: emit bonus token from p_{γ+1}
x_{γ+1} ~ p_{γ+1}
emit (x_1, ..., x_γ, x_{γ+1})
```

Key invariant: the output is always at least 1 token (the correction or bonus) and at most $\gamma + 1$ tokens per verifier step.

### 2.2 Proof of Distributional Equivalence

**Theorem (Leviathan et al., 2023).** The tokens emitted by the above algorithm are distributed exactly according to $p$.

*Proof.* Consider a single position. Token $x$ is drawn from the draft $q(x)$ and accepted with probability $\min(1, p(x)/q(x))$.

**Acceptance branch.** The probability of outputting $x$ via acceptance:

$$\Pr[X=x,\ \text{accept}] = q(x) \cdot \min\!\left(1,\; \frac{p(x)}{q(x)}\right) = \min\bigl(q(x),\; p(x)\bigr)$$

**Total acceptance rate.** Summing over all tokens:

$$\alpha = \sum_{x} \min\bigl(q(x),\; p(x)\bigr) = 1 - \frac{1}{2}\|p - q\|_1$$

**Rejection branch.** On rejection (probability $1 - \alpha$), the correction distribution is:

$$r(x) = \frac{(p(x) - q(x))_{+}}{\sum_{v}(p(v) - q(v))_{+}} = \frac{(p(x) - q(x))_{+}}{1 - \alpha}$$

**Marginal output distribution.** Combining both branches:

$$\Pr[\text{output } x] = \min(q(x), p(x)) + (p(x) - q(x))_{+} = p(x) \quad\checkmark$$

The output distribution is exactly $p$. Apply this argument conditional on the verified prefix at each position to recover the target's joint sequence distribution. $\square$

**Trace a draw.** Let the vocabulary be `{A, B}`, with $q=(0.8,0.2)$ and $p=(0.5,0.5)$. A proposed `A` is accepted with probability $0.5/0.8$. A proposed `B` is always accepted. The acceptance branch contributes $0.5$ to `A` and $0.2$ to `B`. The residual assigns all its mass to `B`, so the remaining $0.3$ of the outcomes are corrections to `B`. The verifier emits each token with probability $0.5$.

### 2.3 Acceptance Rate Derivation

Define the single-position acceptance rate:

$$\alpha = \mathbb{E}_{x \sim q}\!\left[\min\!\left(1,\; \frac{p(x)}{q(x)}\right)\right] = 1 - \frac{1}{2}\|p - q\|_1$$

For a draft of length $\gamma$, the expected number of tokens emitted per step is:

$$\mathbb{E}[\text{tokens}] = \sum_{i=0}^{\gamma} \Pr[\text{first } i \text{ tokens accepted}] = \sum_{i=0}^{\gamma} \prod_{j=1}^{i} \alpha_j$$

Let $\alpha_j$ be the acceptance probability at position $j$ conditional on the preceding guesses being accepted. When those conditional rates all equal $\alpha$ and the output has room for all $\gamma+1$ tokens, the sum becomes:

$$\boxed{\mathbb{E}[\text{tokens}] = \frac{1 - \alpha^{\gamma+1}}{1 - \alpha}}$$

At $\alpha=1$, the limiting value is $\gamma+1$.

**Worked examples:**

| $\alpha$ | $\gamma$ | $\mathbb{E}[\text{tokens}]$ | Speedup if one cycle costs one baseline step |
|----------|----------|------------------------------|----------------------------------------|
| 0.90 | 4 | $\frac{1 - 0.9^5}{0.1} = 4.10$ | $4.10\times$ |
| 0.80 | 5 | $\frac{1 - 0.8^6}{0.2} = 3.69$ | $3.69\times$ |
| 0.60 | 5 | $\frac{1 - 0.6^6}{0.4} = 2.31$ | $2.31\times$ |

### 2.4 Speedup Formula

Let $T_p$ = target forward pass time, $T_q$ = draft model single-step time, and $\gamma$ = draft length. The expected time per emitted token is:

$$T_{\text{per token}} = \frac{T_p + \gamma \cdot T_q}{\mathbb{E}[\text{tokens}]}$$

The speedup over vanilla decode is:

$$\boxed{S = \frac{T_p}{T_{\text{per token}}} = \frac{T_p \cdot \mathbb{E}[\text{tokens}]}{T_p + \gamma \cdot T_q} = \frac{(1 - \alpha^{\gamma+1}) / (1 - \alpha)}{1 + \gamma \cdot T_q / T_p}}$$

When $T_q \ll T_p$ (the typical regime), this simplifies to $S \approx \mathbb{E}[\text{tokens}]$.

**Break-even condition.** Speculative decoding helps when $T_{\text{per token}} < T_p$:

$$\mathbb{E}[\text{tokens}] > 1 + \frac{\gamma \cdot T_q}{T_p}$$

For $T_q / T_p = 0.1$ and $\gamma = 5$: need $\mathbb{E}[\text{tokens}] > 1.5$, which requires $\alpha > 0.37$. Even moderately aligned draft models pay off.

**Optimal draft length.** The value of $\gamma$ that maximizes throughput:

$$\gamma^{*} = \arg\max_{\gamma} \frac{(1 - \alpha^{\gamma+1})/(1-\alpha)}{T_p + \gamma \cdot T_q}$$

In practice the sweet spot is $\gamma \in [3, 7]$. Longer drafts waste time when $\alpha$ is moderate because the later positions are almost always rejected.

---

## 3. Self-Speculation: Early Exit

Rather than maintaining a separate draft model, **early-exit speculation** uses the target model itself at intermediate layers. The target model has $L$ layers; the draft "model" is layers $1$ through $L_{\text{exit}} < L$, followed by a lightweight classifier head.

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TD
    IN["Input token"] --> L1["Layers 1..L_exit<br/>(draft)"]
    L1 --> DRAFT_LOGITS["Draft logits"]
    IN --> LN["Layers 1..L<br/>(full target)"]
    LN --> TARGET_LOGITS["Target logits"]
    DRAFT_LOGITS --> VERIFY["Rejection sampling"]
    TARGET_LOGITS --> VERIFY
```

**How it works:**

1. Run the target model forward to layer $L_{\text{exit}}$. Apply the exit head to produce draft logits $q$.
2. Continue the forward pass through the remaining layers to produce target logits $p$.
3. Apply standard rejection sampling with $p$ and $q$.

**Determining the exit layer.** The exit layer $L_{\text{exit}}$ can be fixed or adaptive:

- **Fixed exit**: set $L_{\text{exit}}$ at deployment time (e.g., layer 8 of 32). Simple but suboptimal across different input distributions. The fixed point is chosen by sweeping exit layers on a validation set and picking the one with the best acceptance rate $\times$ speedup product.
- **Confidence-based adaptive exit**: at each step, compute the draft's confidence $c = \max_x q(x)$ after the exit head. If $c > \tau_{\text{high}}$, accept the draft token from this early layer. If $c < \tau_{\text{low}}$, reject and continue to the full model. If $\tau_{\text{low}} \le c \le \tau_{\text{high}}$, try the next exit layer (e.g., $L_{\text{exit}} + 4$).
- **Entropy-based adaptive exit**: compute the entropy $H(q) = -\sum_x q(x) \log q(x)$. Low entropy ($H < \tau_H$) indicates high confidence; high entropy suggests the intermediate layer lacks enough information. Exit early when entropy is low.

**Tradeoff in exit layer selection:**

| $L_{\text{exit}}$ | Draft quality ($\alpha$) | Draft cost | Net speedup |
|-----|-----|-----|-----|
| Too low (e.g., 4 of 32) | Low ($\alpha \approx 0.3$) | Very low | Minimal (frequent rejections) |
| Optimal (e.g., 8--12 of 32) | Moderate ($\alpha \approx 0.5$--$0.7$) | Low | $1.3$--$1.8\times$ |
| Too high (e.g., 24 of 32) | High ($\alpha \approx 0.8$) | Nearly full model | Minimal (draft costs too much) |

**Advantages:**
- No separate model to load or manage.
- Draft representation is an intermediate state of the target, so distributional alignment is often good.

**Disadvantages:**
- The "draft" is not free --- it still reads all weights up to layer $L_{\text{exit}}$.
- Exit heads need training (or calibration) to align with the target distribution. Training the exit head requires running the base model to layer $L_{\text{exit}}$, applying the head, and computing cross-entropy loss against the correct next token. This is a lightweight fine-tuning step (100--1000 steps) on representative data.
- Intermediate layer representations may not contain enough information for reliable multi-step drafting.

Early exit works best when $\alpha$ is high and $L_{\text{exit}}$ can be set low (e.g., exiting at layer 8 of a 32-layer model). Typical speedups: $1.3$--$1.8\times$.

---

## 4. Medusa: Multi-Token Prediction Heads

Medusa replaces the separate draft model with $K$ lightweight prediction heads attached to the target model's final hidden state. Each head $k$ predicts the token at position $t + k$ directly, without autoregressive conditioning. The candidates form a tree that is verified in one forward pass.

### 4.1 Architecture

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TD
    HT["h_t = target hidden state<br/>[B, 1, D]"] --> H0["Head 0 (original LM head)<br/>predicts x_{t+1}"]
    HT --> H1["Medusa Head 1<br/>predicts x_{t+2}"]
    HT --> H2["Medusa Head 2<br/>predicts x_{t+3}"]
    HT --> HK["Medusa Head K<br/>predicts x_{t+K+1}"]

    H0 --> TOP0["Top-k candidates"]
    H1 --> TOP1["Top-k candidates"]
    H2 --> TOP2["Top-k candidates"]
    HK --> TOPK["Top-k candidates"]

    TOP0 --> TREE["Candidate tree<br/>(pruned Cartesian product)"]
    TOP1 --> TREE
    TOP2 --> TREE
    TOPK --> TREE
    TREE --> VERIFY["Tree attention +<br/>target verification"]
```

Each Medusa head is a single-layer MLP (or a small residual block) with output dimension $V$ (vocabulary size). Training uses the standard cross-entropy loss on the target token at the corresponding offset:

$$\mathcal{L}_k = -\log p_k(x_{t+k+1} \mid h_t)$$

The total auxiliary loss is $\mathcal{L}_{\text{Medusa}} = \sum_{k=1}^{K} \lambda_k \mathcal{L}_k$ with $\lambda_k$ typically $0.1$--$0.5$, added to the base LM loss during fine-tuning.

**Joint training procedure:**

1. **Initialize heads**: each Medusa head is initialized as a random linear layer from hidden dimension $D$ to vocabulary size $V$. Head 0 is the base model's existing LM head (already trained).
2. **Fine-tuning data**: use the same corpus used to train the base model, or a representative dataset for the target domain (e.g., chat data for a chat model). No specialized data is needed.
3. **Training loop**: for each training example, run the base model forward to produce hidden state $h_t$ at each position. Compute all $K$ Medusa head losses simultaneously. Backpropagate through the heads but **freeze the base model** (or use a low learning rate for the base to avoid catastrophic forgetting).
4. **Loss weighting**: $\lambda_k$ decreases with $k$ because predictions further in the future are inherently harder and noisier. Typical: $\lambda_1 = 0.5$, $\lambda_2 = 0.3$, $\lambda_3 = 0.1$, etc. The base model's next-token loss has weight 1.0.
5. **Training steps**: 1K--5K steps is typically sufficient because the heads are small ($\sim 5\%$ additional parameters) and the base model provides strong features.

**Why heads are independent.** Each head $k$ predicts $x_{t+k+1}$ conditioned on $h_t$ alone, without seeing the predictions of other heads. This is a design choice for training simplicity and inference parallelism (all heads run in parallel on the same $h_t$). The cost: heads cannot model inter-token dependencies (Head 2 does not know what Head 1 predicted), which limits acceptance rate for multi-word phrases.

### 4.2 Tree Attention

With $K$ heads and top-$k$ candidates per head, the naive Cartesian product yields $k^{K}$ paths --- far too many. Pruning keeps only the $T$ highest-confidence paths, forming a tree. Verification uses a **tree-attention mask**: each candidate position attends only to its ancestors in the tree plus the original context.

**Tree construction from Medusa heads:**

1. Head 0 (base LM head) produces top-$k$ candidates: $a_1, a_2, \ldots, a_k$ (for position $t+1$).
2. Head 1 produces top-$k$ candidates: $b_1, b_2, \ldots, b_k$ (for position $t+2$).
3. Head 2 produces top-$k$ candidates: $c_1, c_2, \ldots, c_k$ (for position $t+3$).
4. Build paths greedily: take the top-$k$ from Head 0, then for each, append the top-$k$ from Head 1, etc. The raw tree has $k^K$ leaves.
5. **Pruning**: assign each path a score = $\prod_{i} p_i(x_i)$ (product of head probabilities along the path). Keep only the top-$T$ paths (typical $T = 40$--$80$). Discard low-score branches.
6. The pruned tree has at most $T$ leaf nodes, with shared prefixes where different paths agree on earlier tokens.

For a tree with $T$ nodes, construct a $T \times T$ boolean mask:

$$M[i, j] = \begin{cases} 1 & \text{if node } j \text{ is an ancestor of node } i \text{ (or } i = j\text{)} \\ 0 & \text{otherwise} \end{cases}$$

This mask replaces the standard causal mask in the attention kernel. The KV cache stores entries for all $T$ tree positions during verification; after acceptance, only the accepted prefix is retained.

**Tree attention kernel implementation.** The mask is passed as a block-sparse pattern to a modified FlashAttention kernel. Each tree node attends to (1) the original context tokens (shared by all nodes) and (2) its ancestor nodes in the tree (a variable-length set specific to each node). The kernel loads the shared context once and reuses it across all tree nodes, then loads ancestor KV per-node. The per-node ancestor set is typically 1--5 entries, so the additional attention cost per tree node is minimal.

### 4.3 Properties

| Property | Value |
|----------|-------|
| Extra parameters | $\sim 5\%$ of base model (small MLP heads) |
| Draft cost | Nearly zero (one forward pass through the heads) |
| Acceptance rate | $0.70$--$0.85$ (heads are independent, no inter-token conditioning) |
| Distributional exactness | No --- without modified rejection sampling, output diverges from $p$ |
| Training overhead | Fine-tuning heads for 1K--5K steps on representative data |
| Typical speedup | $2.0$--$2.8\times$ on chat benchmarks |

The fundamental limitation is that independent heads cannot model inter-token dependencies. Head 2 predicts $x_{t+3}$ without seeing $x_{t+1}$ or $x_{t+2}$, which limits accuracy for multi-word phrases.

---

## 5. EAGLE: From Feature Prediction to Token Prediction

EAGLE starts from intermediate state that the target model has already computed. Its variants change two separate decisions: what the drafter learns to predict and how it spends its candidate budget. The target still determines which tokens become output.

### 5.1 Architecture

Let $h_t$ be the target feature just before the final vocabulary projection at position $t$. The target LM head uses $h_t$ to produce a distribution and samples $x_{t+1}$. EAGLE feeds the feature history through position $t$ and the token history shifted one position forward, including $x_{t+1}$, to a small draft decoder. It predicts the next feature $\hat h_{t+1}$. Running the target's LM head on $\hat h_{t+1}$ gives a draft distribution for $x_{t+2}$. Feed the predicted feature and sampled token back into the drafter to continue. [EAGLE §3.1 and Figure 5](https://arxiv.org/html/2401.15077#S3.SS1)

```text
target feature at t + embedding of sampled token at t+1
    → draft decoder → estimated feature at t+1
    → target LM head → draft distribution for token at t+2
```

### 5.2 Why feed the sampled token?

Imagine the prefix `return` leads the target to sample either `true` or `false`. The feature at `return` is identical before either draw. The next feature depends on the result. Giving the drafter the actual draw lets it learn the continuation for that branch. Sharing the LM head still leaves a gap between draft and target logits whenever their input features differ. The acceptance relation in §2.3 connects that gap to performance, while §2.2 explains the verifier's guarantee.

### 5.3 EAGLE training

Run a frozen target over training sequences and collect its tokens and pre-head features. Supervise the draft decoder with Smooth L1 on the next feature and cross-entropy against the target's token distribution after that feature. The paper perturbs training features to make the decoder more robust to using its own estimated features at inference. [EAGLE §3.2](https://arxiv.org/html/2401.15077#S3.SS2)

### 5.4 EAGLE-2: Dynamic Tree Drafting

EAGLE-2 changes which paths to draft and verify. Reaching a candidate requires accepting every token on the path from the root. Estimate its path score by multiplying its draft probability by its parent's score, starting at 1. At each depth, expand the top-$k$ nodes of the newest level, then rerank candidates across all depths and keep the top $m$ for verification. Prefer shallower nodes on ties so parents stay in the selected tree. The target uses a tree mask so a candidate can see its ancestry and shared prefix. [EAGLE-2 §4 and Figure 7](https://arxiv.org/html/2406.16858v2#S4)

**Trace the budget.** A root child with confidence 0.70 has a child with confidence 0.50. A sibling of the root child has confidence 0.30 and a child with confidence 0.99. The two leaf scores are $0.70\cdot0.50=0.35$ and $0.30\cdot0.99=0.297$. If both branches have been expanded and the verifier can take three nodes, it keeps the two root children and the 0.35 leaf. The 0.99 edge is locally strong, but its parent is less likely to survive verification. These scores rank candidates. Actual acceptance still depends on the target.

### 5.5 EAGLE-3: Multi-Layer Feature Fusion

EAGLE-3 drops the loss that forces the draft vector to resemble the next target feature. It trains for token prediction and uses the draft vector as recurrent state. For a verified position, concatenate hidden states from low, middle and high target layers and project from width $3d$ to $d$. Combine that fused feature with the embedding of the next sampled token, project again and run one draft decoder layer. The target LM head turns the resulting vector into draft logits.

The next draft step reaches a position the target has yet to process. Feed back the previous draft vector instead of a target feature for that position. During training, unroll this feedback too. Each simulated continuation can attend to its own ancestors and original prefix. Training on those inputs lets the decoder learn to use its own states. [EAGLE-3 §3, Figures 5–6](https://arxiv.org/html/2503.01840v1#S3)

### 5.6 What to measure

At the same target and candidate budget, record how many draft tokens survive at each position, how many new tokens the target commits per verification, and how much time the drafter and verifier each spend. Compare at the same sampling settings and sweep batch size. EAGLE-3 Table 1 reports a mean 4.44× speedup over autoregressive decoding for Llama-3.1-8B at temperature 0 across five tasks. The corresponding EAGLE-2 value is 3.23× on that setup. Section 4.3 measures throughput separately across batch sizes. [EAGLE-3 §4 and Table 1](https://arxiv.org/html/2503.01840v1#S4)

---

## 6. N-Gram and Lookahead Decoding

### 6.1 Prompt-Lookup Decoding (PLD)

No model-based draft at all. Instead, maintain a sliding window over the generated text and use $n$-gram matching to propose continuations:

1. Extract the most recent $n$-gram from the output.
2. Search for matches in the prompt or previously generated text.
3. If a match is found, propose the continuation as draft tokens.
4. Verify with the target model via standard rejection sampling.

Draft cost is essentially zero (hash-table lookup). Acceptance rates are modest ($0.3$--$0.6$) but every accepted token is pure gain since $T_q \approx 0$.

### 6.2 Lookahead Decoding

Lookahead decoding generalizes PLD by maintaining a pool of candidate $n$-gram completions extracted from the generated text. At each step, multiple $n$-gram matches are batched into a tree of candidates and verified in parallel.

**Strengths:** Works extremely well on code and repetitive text (acceptance $\alpha > 0.5$ common). Zero additional model parameters. Zero GPU compute for drafting.

**Weaknesses:** Fails on creative or diverse text where the recent context is novel. No mechanism to handle distributions the model has never seen.

---

## 7. Additional Drafting Methods

### 7.1 DFlash Speculative Decoding

An autoregressive drafter must run again to produce each successive draft position. DFlash replaces those serial draft passes with a small diffusion-style decoder trained to fill a masked block in one pass. The target model still verifies the proposed sequence. [Chen et al., DFlash §§3–4](https://arxiv.org/html/2602.06036v2#S3)

#### One drafting and verification cycle

1. **Build conditioning from the target.** During prefill and verification, collect hidden states from selected target layers for the retained context. Concatenate and project them. Each draft layer projects those features to its own keys and values. Store those projections in the drafter's KV cache and extend them with verified context.
2. **Fill a block.** The input is a target-produced anchor followed by $b-1$ mask tokens. The masked positions attend to the prefix's injected KV and to each other within the block. One forward pass produces a candidate for each masked position. Every candidate sees the other masked positions as inputs before any proposed token is filled in.
3. **Verify causally and commit.** The target scores the anchor and proposed sequence in a causal forward pass. A greedy verifier keeps the matching prefix until the first disagreement, then emits its own token there. If all guesses match, it emits one bonus token. Retain target KV through the accepted prefix and discard KV computed after the divergence. The target's correction or bonus is the next anchor. [DFlash §4.1, Figure 2 and Appendix A.3](https://arxiv.org/html/2602.06036v2#S4.SS1) · [Reference implementation](https://github.com/z-lab/DFlash)

**Trace a block.** Suppose the target already emitted the anchor `=`. The drafter fills `[=, MASK, MASK, MASK]` as `[=, 2, +, 3]`. Starting from the verified prefix ending in `=`, the target chooses `2`, then `×` after `2`. The cycle emits `2 ×`. The proposal `3` was scored under a different prefix containing `+`, so its score and computed KV are discarded. The next draft starts at `×`. The anchor `=` was counted in the previous cycle.

```python
def commit_greedy_block(draft, target_next):
    """Use target argmaxes for each draft prefix, including the full draft."""
    if len(target_next) != len(draft) + 1:
        raise ValueError("expected one target token per prefix")
    for index, token in enumerate(draft):
        if token != target_next[index]:
            return target_next[: index + 1]
    return target_next


assert commit_greedy_block(["2", "+", "3"], ["2", "×", "4", "."]) == ["2", "×"]
assert commit_greedy_block(["2", "+", "3"], ["2", "+", "3", "."]) == ["2", "+", "3", "."]
```

This trace assumes greedy decoding without an end-of-sequence token. Stochastic decoding requires a verifier that preserves the target sampling distribution. The rejection rule in §2.1 applies when supplied with the actual conditional proposal probabilities. The target's causal visibility is essential in both cases.

#### Train for the prefix that will survive

Run a frozen target over a clean prompt and response. Sample anchor positions in the response, mask the positions after each anchor and train the drafter on the missing response tokens. The training mask lets each block see target features for its earlier context and positions within its own block. It hides later ground truth and other draft blocks. Weight the cross-entropy toward early draft positions, since an early rejection discards the entire remainder. [DFlash §4.2, Figure 4 and Equation 4](https://arxiv.org/html/2602.06036v2#S4.SS2)

#### When a larger block pays off

Away from end-of-sequence, a cycle with average committed length $\tau$ takes approximately $(T_{\mathrm{draft}}+T_{\mathrm{verify}})/\tau$ time per output token. An illustrative 5 ms cycle committing four tokens on average costs 1.25 ms/token. A wider block with a 7 ms cycle and five committed tokens costs 1.4 ms/token. The larger block increases accepted work and still slows generation.

In the authors' SGLang benchmark on a single B200 with the FA4 backend and Spec-v2 scheduling overlap enabled, Qwen3-8B on MATH-500 gains 5.1× output throughput over autoregressive decoding at concurrency 1 and 2.8× at concurrency 32. The serving configuration matters when interpreting these results. To evaluate a different workload, hold target, backend and sampling settings fixed, then sweep block size and concurrency. Record committed length, draft time, verification time, throughput and latency together. [DFlash §5.3 and Table 3](https://arxiv.org/html/2602.06036v2#S5.SS3)

<details>
<summary>Exercise · Predict the output when the first guess already disagrees</summary>

If the target chooses `1` where the drafter guesses `2`, emit `1` and discard the rest of the proposal. KV for the old anchor remains available. The next cycle starts at `1` and has no accepted draft tokens from this block.

</details>

### 7.2 Suffix Automaton Speculative Decoding

**TRT-LLM** introduced a suffix-automaton-based speculative decoding method that uses the suffix automaton (also known as a DAWG --- Directed Acyclic Word Graph) data structure for draft token selection.

**How it works:**

1. Build a suffix automaton from the prompt and previously generated tokens. The suffix automaton compactly encodes all substrings of the processed text.
2. For each decode step, query the automaton with the current suffix to find the most likely continuations based on frequency statistics in the context.
3. Select the top-$k$ continuations as draft tokens.
4. Verify with the target model via standard rejection sampling.

**Advantages over simple n-gram methods:**
- The suffix automaton captures **all** substring frequencies, not just fixed-length n-grams. Variable-length patterns (common in code and structured text) are naturally represented.
- Construction and querying are $O(n)$ where $n$ is the context length, with compact memory footprint.
- No additional model parameters or training required.

**Performance.** Best suited for repetitive and structured workloads (code generation, templated output, document continuation). Acceptance rates of $0.4$--$0.65$ on structured tasks, comparable to or exceeding simple n-gram/lookahead methods.

### 7.3 Dynamic speculative decoding by batch size

At low decode concurrency, there may be spare compute to verify several extra tokens per request. At high concurrency, draft and verification work compete with the other requests in the batch. vLLM v0.34.0 documents choosing a draft length from a configured table keyed by batch-size range. Each row specifies the inclusive lower and upper batch sizes and the draft length to use. The selected drafter is configured for the run. [vLLM v0.34.0 dynamic speculative decoding](https://docs.vllm.ai/en/v0.34.0/features/speculative_decoding/dynamic_speculative_decoding/)

**Worked scheduler decision.** Suppose a replay leads you to configure `[1, 32, 4]`, `[33, 64, 2]`, and `[65, 128, 0]`. At batch size 24, the engine can draft up to four tokens per eligible request. When the batch grows to 48, use two. At 96, use zero and let the target decode directly. The target's verification rule still controls which proposals can be committed. A production table needs measurements for its model, backend, traffic, and latency constraint.

### 7.4 Gemma 4 MTP: Shared-KV Assistant

Load a Gemma 4 target and the matching `-assistant` checkpoint. The assistant projects the last token's embedding and hidden activation into its smaller hidden space. It uses cross-attention over the target's existing KV cache, which lets it skip its own prompt prefill. Within a draft round it uses the last candidate as input to predict the next one autoregressively. The target scores the candidate sequence together in one causal pass. Each round therefore saves target passes only when enough guesses survive to pay for the assistant and verification. [Google's Gemma 4 MTP guide](https://gemma.ai/get-started/capabilities/mtp/) · [Transformers assistant architecture](https://huggingface.co/docs/transformers/v5.9.0/model_doc/gemma4_assistant)

### 7.5 Kimi K2.5 EAGLE-3 with MLA

When pairing an EAGLE-3 drafter with an MLA target, track two representations. The target layer exposes hidden activations for feature conditioning. Its attention kernel separately stores a compressed KV representation for future reads. The attention cache layout and the drafter's feature interface are distinct choices.

For a concrete deployment, vLLM tested `moonshotai/Kimi-K2.5` with the companion `lightseekorg/kimi-k2.5-eagle3-mla` checkpoint. Its GSM8K run goes from 324 tok/s without speculation to 677 tok/s at three draft tokens, with a mean accepted length of 3.40 tokens per cycle under that experiment's definition. Consult the published setup before comparing this run to a different backend or workload. [vLLM's Kimi K2.5 experiment](https://vllm-project.github.io/2026/08/23/speculative-decoding-amd-gpus.html#moonshotaikimi-k25--eagle-3--gsm8k) · [Companion checkpoint](https://huggingface.co/lightseekorg/kimi-k2.5-eagle3-mla)

---

### 7.6 How many experts does verification touch?

Two draft trees with the same number of nodes can take different times to verify on a mixture-of-experts target. The December 19 *Routing the Speculation* preprint measures the **expert footprint**, the distinct experts activated by the verification batch at each MoE layer, averaged over those layers. More distinct experts can require more weight traffic and grouped matrix operations. [Method and cost model, sections 3 and 4](https://arxiv.org/html/2612.32635#S3)

1. Profile matched trees at a chosen batch size and arrival rate. Record depth, width, mean accepted length and expert IDs. Time a separate run with tracing hooks disabled.
2. Fit verification time to a base cost plus terms for depth, width and footprint. Compare nearby tree shapes by their gain in accepted length per extra unit of cost. The paper grows depth or width greedily.
3. Recheck the operating point as load changes. When another request already activates an expert, an extra branch can reuse it. Each expert is counted once per layer across the batch.

**Work a single layer.** Four verification tokens route to two experts each. Tree A uses pairs (0,1), (1,2), (0,2), (1,2). Tree B uses (0,1), (2,3), (4,5), (6,7). Both produce eight assignments. Their footprints are 3 and 8. Suppose the shape terms total 1.0 ms for each and the fitted expert term is 0.1 ms per distinct expert. Verification takes 1.3 and 1.8 ms. At mean lengths 2.6 and 3.0, the respective estimates are 2.0 and 1.67 emitted tokens per verification millisecond. B accepts more but returns less per unit of verification time. Include draft cost and queueing when measuring end-to-end performance.

### 7.7 A drafter fitted during the request

The December 21 *Just-in-Time Speculative Decoding* preprint uses target hidden states collected during inference to fit a small kernel ridge regressor. The draft can specialize to a single sequence. It requires access to internal target features and the output head. [Algorithm, sections 3 and 4](https://arxiv.org/html/2612.35758)

1. Pair a preceding feature and the next token's embedding with the actual feature the target produced at that next position. Similar examples can then inform a prediction for a new pair.
2. Predict a feature, pass it through the target's output head, then use the drafted token and predicted feature to propose another position.
3. Let the target verify the draft as in §2. Use the resulting target features to update the regressor. Retire old examples to bound the state.

**One-coordinate illustration.** Take a toy one-example kernel ridge fit. Its training self-similarity is 1, regularization is 0.25, and the observed output coordinate is 5. The coefficient is $5/(1+0.25)=4$. A new input with similarity 0.75 predicts $0.75\cdot4=3$. The real model predicts a vector and combines contributions from several examples. The verification step still decides what to emit. A short request may end before online fitting pays for itself.

---

## 8. Acceptance Rate Math: Unified Framework

All speculative decoding methods share the same mathematical skeleton. The difference is how the draft distribution $q$ is produced.

### 8.1 Per-Position Acceptance

$$\alpha = 1 - \frac{1}{2}\|p - q\|_1 = \sum_{x} \min\bigl(p(x),\; q(x)\bigr)$$

This connects acceptance rate to the **total variation distance** between draft and target: $\text{TV}(p, q) = \frac{1}{2}\|p - q\|_1 = 1 - \alpha$.

### 8.2 Expected Tokens per Step

For a sequential draft of length $\gamma$ with uniform acceptance $\alpha$:

$$\mathbb{E}[\text{tokens}] = \frac{1 - \alpha^{\gamma+1}}{1 - \alpha}$$

For a tree-based draft with $B$ branches per node, depth $d$, and per-node acceptance $\alpha$:

$$\mathbb{E}[\text{tokens}]_{\text{tree}} \approx 1 + \sum_{i=1}^{d} \bigl(1 - (1 - \alpha)^{B}\bigr)^i$$

The tree wins when $\alpha$ is moderate (branching hedges against rejection). Sequential wins when $\alpha$ is high (branching wastes compute on paths that would have been accepted anyway).

### 8.3 Temperature Dependence

At temperature $\tau$, the distributions become $p_\tau(x) \propto p(x)^{1/\tau}$ and $q_\tau(x) \propto q(x)^{1/\tau}$.

- **Greedy** ($\tau \to 0$): $\alpha \to \mathbf{1}[\arg\max p = \arg\max q]$. Either perfect acceptance or total rejection.
- **Moderate** ($\tau \sim 1$): $\alpha$ reflects the true distributional overlap. This is the design point.
- **High temperature** ($\tau > 1$): Both distributions flatten, but they flatten **differently**, so $\text{TV}(p_\tau, q_\tau)$ can increase. Empirically, $\alpha$ often drops for $\tau > 1$.
- **Uniform** ($\tau \to \infty$): Both approach uniform, $\alpha \to 1$, but the output is meaningless (pure random).

**Practical implication:** Many serving systems disable speculative decoding when $\tau > 1.0$ because the acceptance rate drops enough to make the overhead unrewarding.

---

## 9. Engineering Integration

### 9.1 Integration with Continuous Batching

Inside a continuous-batching loop (see [Batching_and_Scheduling](03_Batching_and_Scheduling.md)), each step becomes:

```ascii-graph
for each step:
    1. For each in-flight sequence:
       a. Produce draft tokens (via draft model, Medusa heads, or n-gram).
       b. Build candidate tree or sequence.
    2. Pack all sequences' (context + candidates) into one batch.
    3. Run target model forward → logits at every candidate position.
    4. For each sequence, run rejection sampling → accepted prefix.
    5. Emit accepted tokens to client.
    6. Truncate KV cache to accepted prefix length.
    7. Update per-sequence progress counters.
    8. Admit new requests into freed batch slots.
```

### 9.2 KV Cache Rollback

During verification, the target model writes KV cache entries for all $\gamma + 1$ candidate positions. If only $n < \gamma$ tokens are accepted, the rejected entries must be discarded. With paged KV cache (see [KV_Cache](01_KV_Cache.md)), this is a metadata operation:

- Update the per-sequence `valid_length` counter to $n$.
- Mark the rejected blocks as free (adjust reference counts).
- Future steps overwrite the freed slots.

No data copying is required. The key invariant: after rollback, the KV cache contains entries for exactly the tokens that were accepted, in order.

### 9.3 Tree Attention Kernels

For Medusa and EAGLE tree verification, the attention kernel must respect tree structure. Standard causal attention allows position $i$ to attend to all positions $j \leq i$. Tree attention restricts this: position $i$ attends only to its ancestors in the tree plus itself.

Implementation options:
- **Mask-based:** Construct a $T \times T$ boolean tree mask and pass it to FlashAttention. Works but wastes compute on zero entries.
- **Custom kernel:** `flash-attn-tree` or equivalent, which directly encodes parent--child relationships into the attention loop, avoiding the explicit mask.

Tree attention adds approximately $T / (\gamma + 1) \times$ verifier compute compared to sequential speculative decoding, where $T$ is the number of tree nodes. The tradeoff is worth it when the tree's branching compensates with higher expected acceptance.

### 9.4 Interaction with Constrained Decoding

When serving structured output (JSON schema, grammar constraints), the constraint mask must be applied to **both** the draft and the verifier:

1. **Draft phase:** Constrain the draft distribution $q$ to the grammar-legal tokens at each position. This requires advancing the grammar FSM state speculatively along the draft tokens.
2. **Verify phase:** Constrain the target distribution $p$ to the grammar-legal tokens at each position.
3. **Rollback on rejection:** Reset the grammar FSM to the last-accepted position.

If the draft proposes grammar-illegal tokens, the verifier will reject them, but this kills acceptance rate. The solution is to share the grammar FSM between draft and verify, advancing it in lockstep.

---

## 10. Failure Modes and Mitigations

| Failure mode | Cause | Detection | Mitigation |
|---|---|---|---|
| Low acceptance ($\alpha < 0.4$) | Draft--target distribution mismatch | Track `mean_accepted_per_step` | Swap draft model; fall back to vanilla decode |
| High-temperature collapse | Divergent flattening of $p_\tau$ vs $q_\tau$ | $\alpha$ drops when $\tau > 1$ | Disable spec decode at high temperature |
| Tree explosion | Too many candidate paths verified | Verifier latency spikes | Cap tree size (max 40--80 nodes typical) |
| Grammar mask desync | Draft proposes invalid tokens under grammar | Acceptance near 0% on structured tasks | Share grammar FSM between draft and verify |
| KV cache pressure | Storing tree nodes uses extra cache slots | OOM or eviction spikes | Limit $T$ per sequence; pre-allocate tree budget |

**Adaptive disabling.** Production systems track a rolling average of $\alpha$. If $\alpha$ drops below a threshold (typically 0.3--0.4) for more than a few consecutive steps, spec decode is disabled for that sequence and re-enabled after a cooldown period.

---

## 11. Comparison of Methods

| Method | Draft mechanism | Draft cost | $\alpha$ (typical) | Exact $p$? | Extra params | Speedup (chat) | Speedup (code) | Training needed |
|--------|----------------|------------|---------------------|------------|--------------|----------------|----------------|-----------------|
| **Vanilla (separate draft)** | Smaller model from same family | Low ($T_q \approx 0.1 T_p$) | $0.60$--$0.80$ | Yes | 0 (separate weights) | $1.8$--$2.5\times$ | $2.0$--$2.8\times$ | None |
| **Early exit** | Intermediate target layers | Medium ($\sim L_{\text{exit}}/L$ of $T_p$) | $0.50$--$0.70$ | Yes | Tiny (exit classifier) | $1.3$--$1.8\times$ | $1.4$--$2.0\times$ | Exit head calibration |
| **Medusa** | Parallel prediction heads | Very low | $0.70$--$0.85$ | Approximate | $\sim 5\%$ | $2.0$--$2.8\times$ | $2.2$--$3.0\times$ | 1K--5K steps |
| **EAGLE / EAGLE-2** | Feature prediction with draft trees | Sequential by tree depth | Workload-dependent | With exact verification | Trained drafter | See §5 | See §5 | Drafter training |
| **EAGLE-3** | Token prediction using fused target features and draft state | Sequential by tree depth | Workload-dependent | With exact verification | Trained drafter | See §5.6 | See §5.6 | Drafter training with rollouts |
| **EAGLE-3 w/ MLA** | EAGLE-3 with a compatible MLA target and drafter | Implementation-dependent | See §7.5 | With exact verification | Companion checkpoint | Workload-dependent | Workload-dependent | Compatible drafter |
| **N-gram / Lookahead** | Hash-table lookup | $\approx 0$ | $0.30$--$0.60$ | Yes | 0 | $1.3$--$2.0\times$ | $1.8$--$2.8\times$ | None |
| **Suffix automaton** | Suffix automaton DAWG lookup | $\approx 0$ | $0.40$--$0.65$ | Yes | 0 | $1.4$--$2.2\times$ | $2.0$--$3.0\times$ | None |
| **DFlash** | Parallel masked-block prediction with target-conditioned KV | One draft pass per block | Workload-dependent | With exact verification | Trained diffusion drafter | See §7.1 | See §7.1 | Drafter training |
| **Multi-token pred (DeepSeek-V3)** | Co-trained auxiliary heads | Very low | $0.70$--$0.85$ | Approximate | $\sim 8\%$ | $1.6$--$1.9\times$ | $1.8$--$2.2\times$ | During pretraining |
| **Gemma 4 MTP** | Autoregressive assistant using target KV | Sequential within a round | Workload-dependent | With exact verification | Companion checkpoint | Workload-dependent | Workload-dependent | Use matching assistant |
| **Batch-size-based draft length** | Choose a token budget from configured concurrency bands | Depends on selected length | Measure per workload | With exact verification | Reuses the configured drafter | Measure under load | Measure under load | Tune the table |

**Selection guide:**

- **Compatible trained drafter available** — compare EAGLE-3 and DFlash at the same target, backend, output budget and concurrency.
- **Smaller compatible model already available** — use it as a separate-model drafter and measure draft time as well as acceptance.
- **Repetitive workloads (code, templated output):** N-gram / Lookahead decoding, or suffix automaton for variable-length pattern matching.
- **Constrained deployment (one model, no extra weights):** Early exit or Medusa.
- **Auxiliary prediction trained with the target** — see DeepSeek-V3 MTP. For Gemma 4, load the target's companion assistant.
- **MLA-based models (DeepSeek, Kimi):** EAGLE-3 w/ MLA adaptation.
- **Variable decode concurrency** — test a table of shorter draft lengths at larger batches (§7.3).

---

## 12. When (Not) To Use Speculative Decoding

**Use it when:**
- Decode is the bottleneck (memory-bound regime, which is almost always for models $\geq 7$B).
- The workload is chat, code, or any domain with predictable token distributions.
- The serving infrastructure supports variable tokens-per-step (continuous batching with paged KV).
- You can afford the small additional GPU memory for draft model weights or extra heads.

**Do not use it when:**
- Prefill dominates (prefill is compute-bound; speculation adds nothing).
- Temperature $> 1$ and diversity is critical (acceptance drops, overhead dominates).
- The GPU is already fully utilized on tensor cores in decode (rare but possible at very high batch sizes).
- Strict per-request latency jitter requirements exist (variable acceptance causes variable step times).

---

## 13. Production Monitoring

Key metrics to track:

| Metric | Formula | Target |
|--------|---------|--------|
| Mean accepted tokens per step | $\overline{n} = \text{total\_accepted} / \text{total\_steps}$ | $> 2.0$ |
| Effective acceptance rate | $\alpha_{\text{eff}} = (\overline{n} - 1) / \gamma$ | $> 0.5$ |
| Effective TPOT | $T_{\text{step}} / \overline{n}$ | $< T_p$ (baseline TPOT) |
| Draft overhead ratio | $\gamma \cdot T_q / T_p$ | $< 0.3$ |
| Spec-decode utilization | fraction of steps where spec is active | $> 0.8$ |

Alert if effective TPOT exceeds baseline for more than a few minutes. This indicates $\alpha$ has dropped and spec decode should be temporarily disabled.

---

## 14. Numbers to Memorize

| Quantity | Value | Why it matters |
|---|---|---|
| Why it works (Llama-3-70B, H100) | 1-token compute 0.14 ms vs **42 ms** memory read | decode is memory-bound — free compute headroom |
| Verify γ tokens vs 1 | ~42.7 ms vs 42.1 ms (**<2%**) for up to **γ+1** tokens | the whole premise |
| Expected tokens/step | $(1-\alpha^{\gamma+1})/(1-\alpha)$ | the acceptance-rate speedup law |
| Output per verify step | **1 … γ+1** tokens (≥1 guaranteed by bonus/correction) | never slower than baseline in tokens |
| Typical draft length γ | 4–5 | longer γ helps only if α is high |
| Medusa | ~5% extra params, 1K–5K steps, α 0.70–0.85 → 2.0–2.8× | cheap heads, approximate |
| EAGLE-2 | Candidate score = product of draft probabilities along its path | A late token can be committed only if its ancestors survive |
| Same-family draft model | α 0.65–0.80 → **2.0–3.0×** on chat | needs a small sibling model |
| Acceptance-rate floor to win | α high enough that accepted > draft+verify overhead | low α can be *slower* than baseline |
| Where it fails | structured/grammar tasks if draft ignores the FSM → α≈0 | share the grammar between draft & verify |

---

## 15. Further Reading

- Leviathan et al., "Fast Inference from Transformers via Speculative Decoding" (ICML 2023).
- Chen et al., "Accelerating Large Language Model Decoding with Speculative Sampling" (arXiv 2023).
- Cai et al., "Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads" (ICML 2024).
- [Li et al., EAGLE](https://arxiv.org/abs/2401.15077) (ICML 2024).
- [Li et al., EAGLE-2](https://arxiv.org/abs/2406.16858) (2024).
- Fu et al., "Break the Sequential Dependency of LLM Inference Using Lookahead Decoding" (arXiv 2024).
- DeepSeek-AI, "DeepSeek-V3 Technical Report" (arXiv 2024) --- multi-token prediction.
- Spectral et al., "Prompt Lookup Decoding" (blog, 2024).
- [Li et al., EAGLE-3](https://arxiv.org/abs/2503.01840) (2025).
- [Chen et al., DFlash](https://arxiv.org/abs/2602.06036) (2026).
- NVIDIA TensorRT-LLM v1.3.0 release notes — suffix automaton speculative decoding.
- [Google Gemma 4 Multi-Token Prediction guide](https://gemma.ai/get-started/capabilities/mtp/).
- [vLLM's Kimi K2.5 speculative decoding results](https://vllm-project.github.io/2026/08/23/speculative-decoding-amd-gpus.html).
- [vLLM v0.34.0 dynamic speculative decoding](https://docs.vllm.ai/en/v0.34.0/features/speculative_decoding/dynamic_speculative_decoding/).

---

**Next:** [Inference_Frameworks](08_Inference_Frameworks.md).
**See also:** [Batching_and_Scheduling](03_Batching_and_Scheduling.md), [KV_Cache](01_KV_Cache.md), [Production_Architecture](15_Production_Architecture.md).
