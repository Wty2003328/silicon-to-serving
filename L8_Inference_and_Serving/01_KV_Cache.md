# KV Cache — Memory Layout, PagedAttention, and Offloading

> **Layer:** L8.
> **Prerequisites:** [Attention_Mechanisms](../L6_Algorithms_and_Models/02_Attention_Mechanisms.md), [Memory_Hierarchy_and_Roofline](../L3_Microarchitecture/03_Memory_Hierarchy_and_Roofline.md).
> **Hands off to:** [Modern_KV_Compression](02_Modern_KV_Compression.md), [Batching_and_Scheduling](03_Batching_and_Scheduling.md), [Storage_and_Model_Loading](../L4_Systems_and_Interconnects/03_Storage_and_Model_Loading.md).

---

## 0. Why This Page Exists

The KV cache is the single largest determinant of inference throughput economics. At decode time, every generated token requires reading the full cache back from HBM. The cache grows linearly with sequence length, batch size, and model depth, and it easily exceeds the weight footprint at production batch sizes. Understanding its layout, paging, sharing, and offload strategies is the prerequisite for reasoning about any serving system.

This page covers: the physical memory layout of the cache (per-layer, per-head, per-token), the memory math for every attention variant (MHA, MQA, GQA, MLA), PagedAttention and its virtual-memory analogy, prefix caching via hash chains and radix trees, KV cache offloading to CPU/disk tiers, and KV transfer between GPUs in disaggregated serving. Concrete worked examples ground every formula.

### Invariants

| Symbol | Meaning | Typical range |
|--------|---------|---------------|
| $B$ | Batch size (concurrent sequences) | 1 -- 4096 |
| $S$ | Sequence length (tokens) | 1 -- 128K+ |
| $n_l$ | Transformer layers | 32 -- 126 |
| $H$ | Number of query heads | 32 -- 128 |
| $n_{\text{kv}}$ | Number of KV heads ($H$ for MHA, $G$ for GQA, $1$ for MQA) | 1 -- 128 |
| $d_h$ | Head dimension | 64 -- 256 |
| $r$ | MLA latent dimension | 512 -- 1536 |
| $b$ | Bytes per element | 1 (FP8) or 2 (FP16/BF16) |

---

## 1. Why the KV Cache Exists

In autoregressive decoding, each new token attends to all previous tokens' keys and values. Without caching, every decode step recomputes $K$ and $V$ for the entire prefix from scratch, doing $O(S^2 d_h)$ work per step. The KV cache stores every layer's $K$ and $V$ activations for all positions seen so far. Each decode step then:

1. Computes $Q$, $K$, $V$ only for the **new** token (one row each).
2. Appends the new $K$, $V$ row to the cache.
3. Runs attention: $Q \cdot K_{\text{cache}}^T$, then $\text{softmax}(\cdot) \cdot V_{\text{cache}}$.

This reduces per-step work from $O(S^2 d_h)$ to $O(S d_h)$, a quadratic-to-linear improvement. The cost: the bottleneck shifts from compute to **memory bandwidth** (the entire cache is re-read every token) and **memory capacity** (the cache must reside in HBM during decode).

### The capacity--bandwidth double bind

Decode is memory-bound with arithmetic intensity $I = 2/b$ FLOP/B ([Memory_Hierarchy_and_Roofline](../L3_Microarchitecture/03_Memory_Hierarchy_and_Roofline.md) Section 3.2). For FP16: $I = 1$ FLOP/B, vs the H100 ridge point of 295. The decode kernel runs at $< 0.5\%$ of peak FLOPS. Every byte of KV cache moved is a byte of HBM bandwidth consumed. Reducing KV size improves both capacity (more concurrent requests) and bandwidth (faster per-token decode).

---

## 2. KV Cache Size — Complete Derivation

### 2.1 General formula

For a transformer with $n_l$ layers, $n_{\text{kv}}$ KV heads per layer, head dimension $d_h$, and element size $b$ bytes, the per-token KV cache cost is:

$$\boxed{c_{\text{token}} = 2 \cdot n_l \cdot n_{\text{kv}} \cdot d_h \cdot b \quad \text{bytes/token}}$$

The factor of 2 accounts for separate $K$ and $V$ tensors. For $B$ concurrent sequences of length $S$:

$$C_{\text{total}} = B \cdot S \cdot c_{\text{token}}$$

### 2.2 MHA (Multi-Head Attention)

$n_{\text{kv}} = H$. Every head has independent $K$ and $V$.

**Example — Llama-2 70B:** $n_l = 80$, $H = 64$, $d_h = 128$, $b = 2$:

$$c_{\text{MHA}} = 2 \times 80 \times 64 \times 128 \times 2 = 2{,}621{,}440 \text{ B} \approx 2.5 \text{ MiB/token}$$

At $S = 4096$, $B = 1$: $\approx 10$ GB per request. At $S = 128K$: $\approx 320$ GB, exceeding an H100's 80 GB.

### 2.3 MQA (Multi-Query Attention)

$n_{\text{kv}} = 1$. All query heads share a single $K$ and $V$. The factor $H$ disappears from the formula:

$$c_{\text{MQA}} = 2 \cdot n_l \cdot d_h \cdot b$$

**Same 70B-class model.** $2 \times 80 \times 128 \times 2 = 40{,}960$ B = 40 KiB/token. Sharing one pair among 64 query heads cuts the payload by a factor of 64 relative to MHA. It also limits how many independent KV heads can be sharded across devices.

### 2.4 GQA (Grouped-Query Attention)

$n_{\text{kv}} = G$, where $G < H$. Each group of $H/G$ query heads shares one KV pair.

$$c_{\text{GQA}} = 2 \cdot n_l \cdot G \cdot d_h \cdot b$$

**Example — Llama-3 70B:** $n_l = 80$, $G = 8$, $d_h = 128$, $b = 2$:

$$c_{\text{GQA}} = 2 \times 80 \times 8 \times 128 \times 2 = 327{,}680 \text{ B} \approx 320 \text{ KiB/token}$$

$8\times$ reduction vs MHA with $H = 64$. Near-parity quality. The default in production models since 2024.

### 2.5 MLA (Multi-Head Latent Attention)

MLA stores a single compressed latent $\mathbf{c}_{KV} \in \mathbb{R}^r$ per token per layer, plus a small decoupled RoPE key of dimension $d_{\text{rope}}$. Full $K$ and $V$ are reconstructed at attention time via up-projection. Since one latent encodes both $K$ and $V$, the factor of 2 disappears:

$$\boxed{c_{\text{MLA}} = n_l \cdot (r + d_{\text{rope}}) \cdot b \quad \text{bytes/token}}$$

**Example — DeepSeek-V3:** $n_l = 61$, $r = 512$, $d_{\text{rope}} = 64$, $b = 2$:

$$c_{\text{MLA}} = 61 \times (512 + 64) \times 2 = 70{,}272 \text{ B} \approx 68.625 \text{ KiB/token}$$

Compare hypothetical MHA with $H = 128$: $2 \times 61 \times 128 \times 128 \times 2 = 4{,}005{,}376$ B $\approx 3.8$ MB/token. MLA achieves $\approx 57\times$ compression.

### 2.6 Memory wall quick estimate

Given total GPU memory $M$, weight footprint $W$, and per-token cost $c$: $\text{Max tokens} = (M - W - \text{overhead}) / c$.

For a 70B example, assume 160 GB total, 5 GB of overhead and 327,680 bytes of FP16 KV per token. Using decimal GB throughout, 140 GB of weights leaves 15 GB or 45,776 whole tokens. At 70 GB of weights the budget is 85 GB or 259,399 tokens. Both estimates assume perfect sharding and exclude extra scales and block padding.

---

## 3. Memory Layout

### 3.1 Naive contiguous layout

```text
kv_cache[layer][k_or_v][batch][head][seq][d_head]
shape: (n_l, 2, B, n_kv, S_max, d_h)
```

Pre-allocate the maximum sequence length for every slot. Wastes memory proportional to the gap between $S_{\max}$ and actual sequence lengths. Cannot easily grow, shrink, evict, or share.

A fixed-size cache can help with stable graph shapes. To see its cost, reserve 8,192 slots each for requests of lengths 1,024 and 8,192. Of 16,384 token slots, 7,168 sit unused until the shorter sequence grows.

### 3.2 Per-layer, per-head physical organization

Within a single layer, the cache for one head of one sequence is a matrix:

$$K \in \mathbb{R}^{S \times d_h}, \quad V \in \mathbb{R}^{S \times d_h}$$

Row $i$ holds the $K$ (or $V$) vector for token position $i$. At decode, the query $q \in \mathbb{R}^{d_h}$ is multiplied against every row of $K$. The **row-major** layout means this is a sequential scan over $S \cdot d_h \cdot b$ bytes — a pure HBM bandwidth operation.

For GQA with group size $H/G$, the same $K$ and $V$ rows are read by $H/G$ different query heads. Production kernels (FlashAttention v2/v3 with `num_kv_heads`) handle this via broadcasting or gathered reads rather than physical replication, saving $(H/G - 1)$-fold bandwidth on the KV side.

### 3.3 Bandwidth crossover: KV vs weights

At decode, each step reads:
- Weights: $W_{\text{bytes}}$ (model parameters, once per step).
- KV cache: $B \cdot S \cdot c_{\text{token}}$ (every token of every sequence).

KV reads dominate when:

$$B \cdot S \cdot c_{\text{token}} > W_{\text{bytes}}$$

For Llama-3 70B FP16 ($W = 140$ GB, $c = 320$ KB):

$$B \cdot S > \frac{140 \times 10^9}{327{,}680} \approx 427{,}246$$

At 4,096 tokens the first integer batch over the threshold is 105. At 8,192 it is 53. This byte comparison assumes each weight is read once per step, each sequence reads its full cache, and the two streams see similar effective bandwidth.

---

## 4. PagedAttention

### 4.1 The fragmentation problem

With contiguous allocation, sequences of different lengths waste memory through:
- **Internal fragmentation**: the gap between allocated $S_{\max}$ and actual $S$.
- **External fragmentation**: freed slots leave holes that may not fit new requests.
- **Growth impossibility**: a sequence cannot grow beyond its pre-allocated slot.

At 64+ concurrent requests with varying context lengths, 30--60% of HBM is wasted on padding.

### 4.2 Block-based allocation

PagedAttention (Kwon et al., SOSP 2023) divides the KV cache into fixed-size **blocks** (pages), analogous to OS virtual memory:

$$\text{block\_size} = B_s \text{ tokens (typically 16)}$$

Each block holds $B_s$ tokens' worth of $K$ and $V$ for all layers and heads:

$$\text{block\_bytes} = B_s \cdot 2 \cdot n_l \cdot n_{\text{kv}} \cdot d_h \cdot b$$

For Llama-3 70B with $B_s = 16$: $16 \times 327{,}680 = 5.24$ MB per block.

A global **block pool** holds all physical blocks. Each sequence maintains a **block table** mapping logical block indices to physical block IDs:

```text
Sequence "Hello world, how are" (18 tokens, block_size=16):

  Logical:   [ Block 0 ]   [ Block 1         ]
  Tokens:    [ 0..15   ]   [ 16..17, pad..15 ]
  Physical:  [ Block #42 ] [ Block #781      ]

  block_table = [42, 781]
```

#### Block allocation during prefill

On prefill, the sequence's tokens are processed in order. The allocator assigns physical blocks greedily as the sequence grows:

1. **Chunk arrives**: the scheduler computes how many new logical blocks the chunk spans: $n_{\text{new}} = \lceil (S_{\text{chunk}} + S_{\text{prev}}) / B_s \rceil - \lceil S_{\text{prev}} / B_s \rceil$.
2. **Allocate**: pop $n_{\text{new}}$ physical block IDs from the free list. Append them to the sequence's block table.
3. **Write**: the GPU kernel scatters $K$, $V$ vectors into the allocated physical blocks via the slot mapping (physical_block $\times B_s$ + offset).
4. **Repeat**: the next chunk reuses already-allocated blocks and allocates new ones only for positions that spill into new logical blocks.

If the free list is exhausted mid-prefill, the scheduler either (a) triggers preemption of a lower-priority sequence to reclaim blocks, or (b) splits the prefill into a smaller chunk that fits within the remaining blocks.

#### Copy-on-write for forked sequences

When a sequence is **forked** (parallel generation from the same prefix, as in beam search or multi-sample generation), the forked sequences initially share all prefix blocks:

```text
Original sequence:  block_table = [42, 107, 203, ...]
Forked sequence:    block_table = [42, 107, 203, ...]  (same physical blocks)

At fork time: refcount on blocks 42, 107, 203 incremented.
```

Both sequences share the prefix KV data without copying. When either sequence writes a new token that lands in a fresh block, that block is exclusively owned (refcount = 1). Crucially, KV blocks are **append-only**: once a block's $B_s$ slots are filled, its content is never modified. This means copy-on-write never actually triggers a copy -- the "write" always goes to a newly allocated block, not a shared one. The COW mechanism exists for correctness guarantees but the append-only invariant makes it a no-op in practice.

When a sequence finishes and its block table is released, each block's reference count is decremented. Blocks reaching refcount = 0 return to the free list. Shared prefix blocks persist as long as at least one sequence references them, and can additionally be retained by the prefix cache (hash table entry).

#### Block freeing on sequence completion

When a sequence produces EOS or hits `max_tokens`:

1. Walk the block table from end to start.
2. For each block: decrement reference count. If refcount reaches 0 **and** the block has no prefix-cache hash entry, return it to the free list immediately.
3. If refcount reaches 0 but the block **does** have a prefix-cache hash entry, leave it in the cache. It will be evicted by the LRU policy when memory pressure demands it.

This ensures that prefix-cached blocks survive individual request lifetimes, enabling reuse by subsequent requests.

### 4.3 Virtual memory analogy (detailed)

| OS Virtual Memory | PagedAttention |
|-------------------|----------------|
| Virtual address space | Logical token positions $[0, S-1]$ |
| Physical pages | Physical KV blocks in pre-allocated GPU tensor |
| Page table (`cr3` register, per-process) | Block table (per-sequence `List[int]`) |
| Page fault (demand paging) | Block allocation on first write to a new logical block |
| Shared memory (`mmap`, refcounted pages) | Prefix sharing (refcounted physical blocks) |
| Copy-on-write after `fork()` | Copy-on-write for forked sequences (beam search) |
| Swap to disk | Swap to CPU RAM / NVMe |
| TLB (translation lookaside buffer) | Slot mapping cache (computed per-step, not cached) |
| Page size (4 KB typical) | Block size (16 tokens typical) |
| Overcommit (allocate more virtual than physical) | Admission control limits logical blocks to physical pool size |

The mapping from logical to physical is: logical block $j$ $\to$ `block_table[j]` $\to$ physical block ID. Given a token at position $p$:

$$\text{logical\_block} = \lfloor p / B_s \rfloor, \quad \text{offset} = p \bmod B_s, \quad \text{physical\_block} = \text{block\_table}[\text{logical\_block}]$$

The physical address in the KV tensor is: `kv_cache[layer][k_or_v][physical_block][offset][head][d]`. This is a two-level indirection: sequence $\to$ block table $\to$ physical tensor. The slot mapping pre-computes this into a flat array for the GPU kernel, avoiding per-token block-table lookups in the hot loop.

### 4.4 Fragmentation elimination

- **Internal fragmentation** costs at most 15 unused slots per sequence for 16-token blocks. At 320 KiB/token that is 4.6875 MiB. A one-token request wastes 15/16 of its block. A 4,096-token request wastes zero.
- **External fragmentation**: eliminated entirely. Freed blocks return to the global pool and can be reused by any sequence.
- **No pre-allocation**: sequences grow on demand. The system's only constraint is total pool size.

### 4.5 Block size tradeoff

Block size 16 (vLLM default) is the sweet spot: indirection cost < 5% vs contiguous (one integer lookup per 16 tokens), internal waste $\leq 6\%$ in the worst case. Smaller blocks (1--8) increase indirection; larger blocks (64--256) increase waste and reduce prefix-sharing granularity.

### 4.6 PagedAttention kernel sketch

```text
def paged_attention_decode(q, K_pool, V_pool, block_table, num_valid_in_last):
    """Decode-step attention via block-table indirection."""
    # q: (n_kv, d_h) -- query for the new token, possibly gathered for GQA
    O = zeros(d_h)
    m = -inf          # running max for online softmax
    ell = 0.0         # running sum for online softmax

    for logical in range(len(block_table)):
        phys = block_table[logical]
        K_blk = K_pool[phys]    # (block_size, n_kv, d_h)
        V_blk = V_pool[phys]

        # Compute attention scores for this block
        s = q @ K_blk.T / sqrt(d_h)   # (n_kv, block_size)

        # Mask invalid positions in the last block
        if logical == len(block_table) - 1:
            s[:, num_valid_in_last:] = -inf

        # Online softmax update (FlashAttention-style)
        m_new = max(m, s.max())
        alpha = exp(m - m_new)
        p = exp(s - m_new)
        ell = alpha * ell + p.sum()
        O = alpha * O + p @ V_blk
        m = m_new

    return O / ell
```

The block table lookup adds one integer read per logical block. With $B_s = 16$, that is one extra read per 16 tokens -- negligible compared to loading $16 \times d_h$ floats for the $K$ and $V$ data.

---

## 5. Prefix Caching

### 5.1 Motivation

Many production requests share common prefixes:

- **System prompts**: identical across all users of an application (hundreds to thousands of tokens).
- **Few-shot templates**: shared examples prepended to every query.
- **RAG documents**: the same retrieved chunk appears in multiple requests.
- **Multi-turn chat**: every new turn re-includes the entire conversation history.

Without caching, each request recomputes (prefills) the full prefix, wasting both compute and the time to first token (TTFT). With prefix caching, the KV cache of previously seen prefixes is stored and reused.

### 5.2 Hash-chain block sharing (vLLM, TRT-LLM)

Each block is identified by a hash computed over its content:

$$h_i = \text{Hash}(h_{i-1},\ \text{token\_ids}[i \cdot B_s : (i+1) \cdot B_s])$$

where $h_{-1} = 0$ (null hash for the root). This creates a hash chain that encodes both the block's content and its position in the prefix. The hash must also include the KV dtype to prevent cross-dtype collisions (e.g., an FP16-cached block matching an FP8 request).

**Matching algorithm:**

1. When a new request arrives, compute block hashes for its prompt greedily from position 0.
2. For each hash, probe the global hash table (a Python `dict` or equivalent). If a match is found:
   - Increment the physical block's reference count.
   - Add the physical block ID to the new sequence's block table (no KV data copied).
   - Move to the next block.
3. On first mismatch, stop. All subsequent blocks must be computed via prefill.
4. Prefill only the **suffix** -- the unmatched portion. The prefix KV is shared read-only.

**Cache hit detection during prefill.** The matching proceeds layer by layer in the hash chain. Because each hash $h_j$ depends on $h_{j-1}$, a match at block $j$ implies matches at blocks $0, 1, \ldots, j-1$. The first mismatch terminates the search -- there is no non-contiguous matching. The prefix match length is therefore always $j \cdot B_s$ tokens (block-aligned). This is a limitation: a prompt that shares 100 tokens of prefix but diverges at token 101 will only match $96$ tokens with $B_s = 16$ (the last 4 tokens of the matching block are different, so the entire block misses).

Reference-counted blocks are freed only when no active sequence references them. Eviction policies (LRU) apply to unreferenced blocks that still have hash entries.

**Eviction policy.** When the free list is exhausted and new blocks are needed:
1. Identify all unreferenced cached blocks (refcount = 0, hash entry exists).
2. Sort by last-access time (LRU). Evict the oldest first.
3. Remove the hash entry, return the physical block to the free list.
4. The evicted prefix can be recomputed on demand if a future request needs it.

This is a global LRU across all sequences' unreferenced cached blocks. The LRU ordering is maintained via a doubly-linked list updated on every cache hit (move-to-front). The overhead is $O(1)$ per eviction/insertion.

### 5.3 Radix tree (SGLang RadixAttention)

A radix tree (compact trie) indexes the cache by token sequence. Each node represents a token subsequence of arbitrary length (not necessarily block-aligned) and owns the corresponding KV blocks.

```text
Radix tree for prompts ["The cat sat", "The cat ran", "The dog sat"]:

          root
           |
         "The"     (node, owns KV for tokens 0-2)
        /     \
     "cat"   "dog" (nodes, own KV for tokens 3-5)
     /   \
  "sat" "ran"      (leaf nodes, own KV for tokens 6-8)
```

**Indexing and lookup.** The radix tree indexes KV blocks by their prefix hash at token granularity:

1. **Insert**: After prefill, each node's token subsequence is mapped to the physical KV blocks it occupies. The node stores: `(token_ids, physical_block_ids, refcount)`.
2. **Lookup on prefill**: When a new request arrives, traverse the tree from the root, matching tokens one by one:
   - At each node, compare the incoming tokens against the node's stored token sequence.
   - If full match, move to the matching child and continue.
   - If partial match (prefix of the node matches), the node is split: the common prefix becomes a new internal node, the remainder stays as a child. The new request follows the matching branch.
   - If no child matches, this is the cache miss point. All matched nodes contribute shared KV blocks.
3. **Match result**: The prefix match length can be at any token position, not just at block boundaries. This enables sub-block sharing -- the radix tree can save 3 tokens of a 16-token block that would be a complete miss under hash-chain.

**Eviction.** The radix tree supports LRU eviction of leaf nodes (or any node with refcount = 0). When a node is evicted, it is removed from the tree and its physical blocks are freed. If a parent node has only one remaining child after eviction, the parent and child are merged (radix tree compaction). The LRU is tracked via access timestamps on each node, with the same $O(1)$ move-to-front on cache hit.

**Advantages over hash-chain:**
- **Sub-block matching**: the radix tree can match at any node boundary, not just fixed-size block boundaries. A prompt sharing 100 tokens of prefix with an existing entry matches all 100 tokens; hash-chain matches only 96 ($6 \times 16$).
- **Automatic common-prefix detection**: no explicit hash computation; the trie structure makes shared prefixes structural.
- **Excellent for multi-turn chat**: each turn extends an existing path in the tree, so the entire history is a cache hit. The tree grows naturally with the conversation.
- **Branching support**: agentic workflows where multiple tool calls diverge from a shared system prompt create a branching structure in the tree, all sharing the common prefix KV.

Overhead: tree traversal is $O(S / B_s)$ node comparisons plus memory allocation for new nodes. In practice the cost is negligible ($< 0.01$ ms) compared to prefill time ($> 10$ ms).

### 5.4 Hit rates and throughput impact

Production hit rates from deployed systems: long system prompts save 80--95% of prompt bytes; multi-turn chat saves 50--90% on turn 2+; RAG with shared documents saves 10--60% depending on corpus overlap. Prefix caching is essentially free given paged allocation (blocks are already reference-counted). Every modern serving stack ships it as default.

---

## 6. KV Cache Offloading

When HBM is exhausted, frameworks spill KV blocks to slower tiers. The fundamental tradeoff: every offloaded byte must be transferred back when the sequence becomes active again.

### 6.1 Tier hierarchy

```text
Tier 0: GPU HBM      ~3.0--8.0 TB/s   ~80--192 GB     [hot: active sequences]
Tier 1: CPU DRAM     ~0.05-0.2 TB/s   ~256--2000 GB   [warm: idle sequences, prefix pool]
Tier 2: NVMe SSD     ~0.01-0.03 TB/s  ~2000--30000 GB [cold: long prefixes, RAG corpus]
Tier 3: Remote GPU   ~0.1--0.9 TB/s   ~cluster-wide   [disaggregated pool]
```

Bandwidth ratios: HBM is 20--100x faster than CPU DRAM, which is 2--10x faster than NVMe. Every tier-crossing adds latency proportional to the bytes moved divided by the tier bandwidth.

### 6.2 CPU offload (swap)

When the block pool is exhausted, the scheduler selects a victim sequence and copies its blocks to CPU DRAM via PCIe Gen5 (~64 GB/s per GPU). The freed blocks are returned to the pool.

On rescheduling:
- **Swap-in**: DMA the blocks back from CPU to GPU. For a 70B GQA sequence at $S = 8192$: $8192 \times 320$ KB = 2.5 GB. At 64 GB/s: ~39 ms transfer time.
- **Recompute**: discard the KV entirely and re-prefill from the saved token IDs. For $S = 8192$: prefill takes ~50 ms on H100. Recompute avoids PCIe transfer but burns FLOPS.

**Decision heuristic**: swap short sequences (small transfer), recompute long sequences (transfer cost exceeds prefill cost).

### 6.3 Which requests fit before a swap?

Assume a 70B GQA model with 80 layers, eight KV heads and 128 values per head. After loading the weights and allocating workspace, only 5 **GB** (5 billion bytes) remain on the worker group. Each of 100 unrelated requests already has 4,096 tokens.

1. At one byte per element, each token needs `2 × 80 × 8 × 128 = 163,840` bytes. Keys and values are separate.
2. Multiply by length first. Each request needs 671,088,640 bytes (640 MiB). All 100 need 67.109 GB (62.5 GiB).
3. Divide the budget by the per-request size and round down. Seven fit. Eight require 5.369 GB, even before scales or growth.
4. Fetching a single evicted request at an effective 32 GiB/s costs at least `0.625 / 32 = 19.53 ms`. Compare this with the time to recompute the missing prefix and the interval until the request runs again. Repeatedly swapping all 93 others can exhaust the link.

With two-byte elements, each request needs 1.25 GiB and only three fit. Changing weight precision and changing KV precision affect different terms of this calculation.

### 6.4 NVMe offload

Consider 1,000 cold prefixes like the 4,096-token example at FP16. Their payload is 1.342 TB. An SSD delivering 15 GB/s takes at least 89.5 ms to read one 1.342 GB prefix. Add staging, queueing and the GPU copy before comparing this path with recomputation.

### 6.5 NIXL (NVIDIA Inference Xfer Library)

NIXL abstracts KV movement across all tiers with a unified non-blocking API. It handles GPU-to-GPU (NVLink, IB/RoCE RDMA), GPU-to-CPU (PCIe DMA), and GPU-to-NVMe (GPUDirect Storage), overlapping transfers with computation. See [Networking_and_Interconnect](../L4_Systems_and_Interconnects/01_Networking_and_Interconnect.md) for transport-layer details.

### 6.6 KV cache quantization

With $b$ bits per element the ideal packed payload per token for GQA is

$$\left\lceil \frac{2 n_l n_{\rm kv} d_h b}{8} \right\rceil \text{ bytes}.$$

Round after grouping the bits. Two INT4 values fit in one byte. For the 70B example this gives 320 KiB at FP16, 160 KiB at FP8 and 80 KiB at INT4. Actual allocations also include scale groups, padding and any high-precision tail.

In [vLLM 0.36.0](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/config/cache.py) the general default is `auto`, which follows model dtype. Check model overrides, backend support and scale selection before assuming a one-byte cache. Compare accuracy on the long prompts you plan to serve. See [Modern KV compression](02_Modern_KV_Compression.md) for the group overhead calculation.

### 6.7 When offloading helps vs hurts

Offload **cold** data (high hit rate, low urgency): prefix pools, idle sequences, RAG document caches. Never offload **hot** data (active decode sequences) -- the transfer latency stalls every decode step. Production systems (vLLM, Dynamo) use priority-based scheduling: high-priority sequences stay in HBM; low-priority sequences are preempted and swapped.

---

### 6.8 Coda and the cost of one verification

If a request needs its entire history for every token, a fast draft model alone cannot fix the host link. The December [Coda preprint, §3](https://arxiv.org/html/2612.22688#S3) changes **when** the full history crosses that link.

1. Keep selected KV pages on the GPU. Run the same model with sparse attention over that subset to draft several candidate tokens cheaply.
2. Bring in the missing history for full-attention verification. Verify the candidates together using the [speculative decoding rule](04_Speculative_Decoding.md). A rejected suffix cannot be committed to the cache.
3. Separate the unit of selection from the unit of transfer. Small pages let the drafter be selective. Grouping them into larger, page-aligned segments allows fewer DMA operations.
4. Mix drafting requests with verifying ones to avoid synchronizing their fetches. While a layer computes, prefetch the next layer’s pages, then recycle space when the current layer finishes.

**Try the arithmetic.** Assume 256 MiB crosses a 32 GiB/s link per verification. That is `256 / (32 × 1,024) = 0.0078125 s`. If four tokens are emitted, the link cost is 1.95 ms per emitted token. If only one is emitted, it is 7.81 ms. Count all emitted tokens, including any correction. Over ten passes with 25 tokens total, divide 78.125 ms by 25 to get 3.125 ms/token.

These numbers describe link occupancy. Whether the user waits that long depends on overlap, drafting compute, verification compute and competition for the link. Measure bytes transferred **per committed token** as well as acceptance.

---

## 7. KV Cache Transfer Between GPUs

### 7.1 Prefill-decode disaggregation

In disaggregated serving ([Prefill_Decode_Disaggregation](05_Prefill_Decode_Disaggregation.md)), the prefill GPU computes the full KV cache for the prompt and must transfer it to the decode GPU. This is a multi-GB transfer per request that must complete before decode can begin.

### 7.2 Transfer mechanisms

One 4,096-token FP16 request from §6.3 is 1,342,177,280 bytes. For each path divide that by the **effective one-way** rate. Try these hypothetical rates with the same payload.

| Path | One-way rate | Payload time |
|---|---:|---:|
| Intra-node peer copy | 400 GB/s | 3.36 ms |
| PCIe peer copy | 50 GB/s | 26.84 ms |
| Multi-rail RDMA | 200 GB/s | 6.71 ms |
| TCP transport | 10 GB/s | 134.22 ms |

A bidirectional sum or a switch’s total port bandwidth overstates what one transfer can use. Measure the actual route under concurrent traffic.

### 7.3 KV block serialization for transfer

In disaggregated serving, KV blocks must be serialized at the prefill worker and deserialized at the decode worker. The serialization format is optimized for zero-copy where possible:

**Serialization at prefill worker:**

1. **Block identification**: for each block in the sequence's block table, record `(logical_block_id, physical_block_id, num_valid_tokens)`.
2. **Data extraction**: for each layer $l$, extract the KV tensor slice: `kv_cache[l][k_or_v][physical_block_id][:num_valid]`, yielding a tensor of shape `(num_valid, n_kv / TP, d_h)` per KV type per layer.
3. **Packing**: concatenate the per-layer tensors into a contiguous buffer. The buffer layout is `[layer_0_K, layer_0_V, layer_1_K, layer_1_V, ..., layer_{L-1}_K, layer_{L-1}_V]`. Each segment has a fixed size for full blocks and a variable size for the final partial block.
4. **Metadata**: a header block containing `(request_id, sequence_length, num_blocks, dtype, [block_sizes])` precedes the data.

Packing this payload with one extra device copy reads and writes 1.342 GB each. At 3.35 TB/s aggregate HBM bandwidth, that is at least 0.80 ms. Direct transfers between compatible page layouts can avoid the packing copy.

**RDMA write transfer:**

1. The prefill worker **registers** the serialized buffer's GPU memory with the NIC via GPUDirect RDMA (e.g., `ibv_reg_mr` on the GPU buffer). This pins the memory for DMA.
2. The decode worker **pre-allocates** a matching buffer in its GPU memory and registers it as an RDMA receive region.
3. The prefill worker issues an **RDMA write** directly from GPU memory to the decode worker's GPU memory: `GPU_P -> NIC_P -> fabric -> NIC_D -> GPU_D`. No CPU involvement. No intermediate copies.
4. A completion queue entry signals transfer done. The decode worker is notified via polling or event.

**Budget the handoff.** If the prefill worker returns token one, the handoff competes with the deadline for token two. If the decode worker returns token one, include it in TTFT. For an exposed copy budget of 50 ms, a 4,096-token FP16 cache needs at least `1.342 / 0.050 ≈ 26.84 GB/s`. At 32,768 tokens the requirement is eight times larger, about 215 GB/s. Layer pipelining can hide part of the transfer, though the same bytes still traverse the link.

**Deserialization at decode worker:**

1. Receive the contiguous buffer via RDMA.
2. Parse the metadata header to determine block layout.
3. **Allocate** physical blocks in the local block pool: pop `num_blocks` block IDs from the free list.
4. **Scatter** the per-layer KV data from the receive buffer into the local `kv_cache` tensor at the allocated physical block positions. This is the inverse of the serialization packing: `kv_cache[l][k_or_v][new_physical_id][:] = received_data[offset:offset+block_size]`.
5. Build the decode worker's block table mapping logical blocks to the newly allocated physical blocks.

The decode worker's physical block IDs differ from the prefill worker's -- the mapping is logical-block-index-based, not physical-block-ID-based. This abstraction is essential because the two workers have independent block pools.

### 7.4 Layer-pipelined transfer

The prefill GPU streams KV layers as they are computed rather than waiting for the full forward pass. The decode GPU begins attending to early layers while later layers are still in transit, overlapping transfer with prefill computation. Effective transfer overhead is near-zero for multi-layer models.

### 7.5 Cross-GPU KV sharing in tensor-parallel serving

When a model is split across multiple GPUs via tensor parallelism (TP), each GPU holds a slice of the KV cache for every layer. The attention kernel requires all-gather or reduce-scatter across the TP group for each attention head, but the **KV cache itself is not replicated** -- each GPU stores its partition ($n_{\text{kv}} / \text{TP}$ heads).

For MLA models with TP, the latent $\mathbf{c}_{KV}$ is split along the latent dimension $r$. Each GPU stores $r / \text{TP}$ elements, and the up-projection is done locally. This keeps MLA's bandwidth advantage intact under TP.

---

## 8. Eviction and Admission Control

### 8.1 Block pool exhaustion

When the free block count drops to zero, the scheduler must make room:

1. **Evict unreferenced prefix-cache blocks** (LRU). These can be recomputed on demand. Zero impact on active requests.
2. **Preempt the lowest-priority active sequence**: free its blocks. The sequence is either swapped to CPU or fully evicted (forcing recomputation when rescheduled).
3. **Reject new requests**: admission control refuses to schedule a new request whose KV requirement would push the pool below a safety margin.

### 8.2 Preemption policy (vLLM)

vLLM distinguishes new requests (preempted via recomputation -- cheap, no prior investment) from in-flight requests (preempted via swap -- preserves prefill compute at PCIe bandwidth cost). A minimum free-block watermark (5--10% of pool) absorbs sudden arrivals; breaching it triggers aggressive preemption of low-priority sequences.

---

## 9. End-to-End Cause and Effect

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TD
    A["Decode step for B sequences"] --> B["Read weights: W_bytes"]
    A --> C["Read KV: B x S x c_token"]

    B --> D{"B x S x c_token > W_bytes?"}
    C --> D

    D -->|"Yes: KV dominates"| E["Bandwidth bottleneck = KV read"]
    D -->|"No: weights dominate"| F["Bandwidth bottleneck = weight read"]

    E --> G["Reduce c_token via GQA / MLA / FP8 KV"]
    E --> H["Reduce effective S via prefix caching"]
    E --> I["Reduce B x S via offload / eviction"]

    G --> J["More concurrent sequences in same HBM"]
    H --> J
    I --> J

    F --> K["Increase batch B until KV dominates"]

    J --> L{"Pool exhausted?"}
    L -->|"Yes"| M["Evict prefix blocks (LRU)"]
    L -->|"Yes"| N["Preempt low-priority seqs"]
    L -->|"Yes"| O["Swap to CPU / NVMe"]
    M --> P["Free blocks for new requests"]
    N --> P
    O --> P

    L -->|"No"| Q["Serve at full throughput"]

    style E fill:#fca5a5,stroke:#991b1b,color:#000
    style G fill:#bbf7d0,stroke:#15803d,color:#000
    style H fill:#bbf7d0,stroke:#15803d,color:#000
    style I fill:#bbf7d0,stroke:#15803d,color:#000
    style Q fill:#bae6fd,stroke:#0369a1,color:#000
```

---

## 10. Numbers to Memorize

| # | Quantity | Value | Why |
|---|----------|-------|-----|
| 1 | Per-token KV, Llama-3 8B (GQA, FP16) | 128 KiB | $2 \times 32 \times 8 \times 128 \times 2$ |
| 2 | Per-token KV, Llama-3 70B (GQA, FP16) | 320 KiB | $2 \times 80 \times 8 \times 128 \times 2$ |
| 3 | Per-token KV, Llama-3 405B (GQA, FP16) | 504 KiB | $2 \times 126 \times 8 \times 128 \times 2$ |
| 4 | Per-token KV, DeepSeek-V3 (MLA, FP16) | 68.625 KiB | $61 \times 576 \times 2$ |
| 5 | MHA per-token KV, 70B-class (FP16) | 2.5 MiB | $2 \times 80 \times 64 \times 128 \times 2$ |
| 6 | GQA reduction vs MHA (Llama-3 70B) | 8x | $H / G = 64 / 8$ |
| 7 | MLA reduction vs MHA (DeepSeek-V3) | ~57x | $2 H d_h / (r + d_{\text{rope}})$ |
| 8 | Example block size | 16 tokens | Check backend and model |
| 9 | Block size (Llama-3 70B, GQA, FP16) | 5.24 MB | $16 \times 327{,}680$ |
| 10 | Maximum unused slots in final block | 15 of 16 | One token in the last block |
| 11 | Logical block lookups | 256 for 4,096 tokens | 16 tokens per block |
| 12 | HBM bandwidth (H100 SXM5) | 3.35 TB/s | Decode ceiling |
| 13 | PCIe Gen5 x16 bandwidth | ~64 GB/s | CPU swap bottleneck |
| 14 | Example peer-copy rate | 400 GB/s | Assumed one way |
| 15 | NVMe read bandwidth | ~10--25 GB/s | Cold prefix tier |
| 16 | KV budget, 2x H100, FP8 weights | ~85 GB | $160 - 70 - 5$ |
| 17 | Max tokens, Llama-3 70B, 2x H100 FP8 | 259,399 | $85 \text{ GB} / 320 \text{ KB}$ |
| 18 | KV crossover B (70B FP16, S=4K) | 105 | $W / (S \cdot c) = 140\text{G} / 1.342\text{G}$ |
| 19 | Projection work saved in Problem 5 | 80% | 2,048 of 2,560 tokens |
| 20 | 70B, 4,096 tokens, FP16 peer copy | 3.36 ms | At 400 GB/s |
| 21 | Same payload over RDMA | 6.71 ms | At 200 GB/s |
| 22 | FP8 KV per-token (70B GQA) | 160 KiB | $2 \times 80 \times 8 \times 128 \times 1$ |
| 23 | INT4 KV per-token (70B GQA) | 80 KiB | $c_{\text{FP16}} / 4$ |
| 24 | vLLM 0.36 cache dtype | `auto` | Verify resolved dtype and scales |
| 25 | CPU swap-in time, 2.5 GB via PCIe | ~39 ms | $2.5 \text{ GB} / 64 \text{ GB/s}$ |

---

## 11. Worked Problems

### Problem 1: Concurrent request capacity

Suppose a worker group has 35 GiB free for KV. Each request has 4,096 tokens using the GQA geometry from §6.3. How many can run?

At FP16 the payload is `327,680 × 4,096 = 1,342,177,280` bytes, or 1.25 GiB. Dividing 35 by 1.25 gives 28 sequences. FP8 gives 56 at 0.625 GiB each. Both fill the budget exactly, leaving no room to decode even one additional block. Reserve growth space before admitting that many requests.

### Problem 2: MLA vs GQA at long context

Keep 61 layers, 65,536 tokens, two-byte elements and 40 GiB of aggregate cache space fixed. Compare the [DeepSeek-V3 latent layout](02_Modern_KV_Compression.md#6-mla-at-serving-time) with a hypothetical eight-head GQA layout.

| Layout | Bytes per token | GiB per sequence | Whole sequences |
|---|---:|---:|---:|
| MLA | 61 × (512 + 64) × 2 = 70,272 | 4.2890625 | 9 |
| GQA | 2 × 61 × 8 × 128 × 2 = 249,856 | 15.25 | 2 |

The payload ratio is about 3.56. Integer rounding gives a capacity ratio of 9/2 for this particular budget. Changing the budget changes that second ratio.

### Problem 3: PagedAttention block budget

With 85 **GB** free, 16 tokens per block and 163,840 bytes of FP8 KV per token, one block needs 2,621,440 bytes. Divide 85 billion by that number and keep the 32,424 whole blocks. A 4,096-token sequence needs 256 blocks, so 126 sequences fit with 168 blocks left. At 4,097 tokens each needs 257 blocks. The same pool still holds 126 sequences, now with just 42 spare blocks.

### Problem 4: Decode bandwidth budget

A sharded worker group reads 140 GB of weights once per decode iteration. Assume an aggregate 6.7 TB/s memory bandwidth, 64 sequences, 2,048 cached tokens each, and 327,680 bytes per token.

1. KV reads total `64 × 2,048 × 327,680 = 42.95 GB`. KV accounts for 23.5% of the 182.95 GB read.
2. At peak bandwidth the reads take at least `182.95 / 6,700 = 0.0273 s`, or 27.3 ms per step. Emitting 64 tokens per step gives an ideal ceiling of about 2,344 tokens/s across the batch.
3. Quadruple context to 8,192. KV now accounts for 171.80 GB, more than the weights. Recheck capacity first. Even 320 GB total would leave only 8.2 GB for other allocations.

This ceiling assumes perfect sharding and omits communication, writes and compute stalls.

### Problem 5: Prefix Caching Savings

**Q:** A chat application has a 2048-token system prompt shared by all users. Requests arrive with an average user message of 512 tokens. Without prefix caching, what is the prefill FLOPs per request? With prefix caching (full hit), what fraction of prefill FLOPs is saved? Model: Llama-3 70B ($N = 70 \times 10^9$ parameters).

**A:**

Approximate the dense projection work as $2 N S$. This excludes attention score and value products.

Without caching: $S = 2048 + 512 = 2560$. FLOPs = $2 \times 70 \times 10^9 \times 2560 = 358.4$ TFLOP.

With caching: only the 512-token suffix is prefilled. FLOPs = $2 \times 70 \times 10^9 \times 512 = 71.68$ TFLOP.

Savings: $(358.4 - 71.68) / 358.4 = 80\%$.

The suffix still attends to the cached keys and values. Queueing, cache lookup and suffix attention remain on the critical path. A reduction of 80% in projection work alone cannot predict the change in TTFT.

---

## 12. Common Pitfalls

- **Using $H$ instead of $n_{\text{kv}}$**: The most common error. For Llama-3 70B, $H = 64$ but $n_{\text{kv}} = 8$. Using $H$ overestimates KV by 8x.
- **Ignoring dtype mismatch**: Weights may be FP8 but KV stays FP16/BF16 unless explicitly configured. The KV bytes-per-element $b$ is determined by the KV cache dtype, not the weight dtype.
- **Forgetting the layer count**: A 405B model has 126 layers vs 8B's 32. Per-token KV scales linearly with $n_l$.
- **MLA factor-of-2 error**: MLA's formula has no factor of 2 (one latent encodes both K and V). Don't multiply by 2 for MLA.
- **Counting padding in block waste**: PagedAttention wastes at most $B_s - 1$ tokens per sequence, not per block. Only the last block can be partial.
- **Offloading active sequences**: Swapping a sequence's KV to CPU during active decode stalls every step by the swap-in latency (~40 ms for 2.5 GB). Only offload idle or preempted sequences.
- **Prefix cache hash without dtype**: Block hashes must include the KV dtype. A block cached in FP16 does not match the same tokens cached in FP8. Include dtype in the hash input.

---

## 13. References

1. Kwon, W. et al. (2023). "Efficient Memory Management for Large Language Model Serving with PagedAttention." *SOSP 2023*.
2. Zheng, L. et al. (2024). "SGLang: Efficient Execution of Structured Language Model Programs." *NeurIPS 2024* -- RadixAttention.
3. DeepSeek-AI (2024). "DeepSeek-V2: A Strong, Economical, and Efficient MoE Language Model." [arXiv:2405.04434](https://arxiv.org/abs/2405.04434).
4. DeepSeek-AI (2024). "DeepSeek-V3 Technical Report." [arXiv:2412.19437](https://arxiv.org/abs/2412.19437).
5. Ainslie, J. et al. (2023). "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints." *EMNLP 2023*. [arXiv:2305.13245](https://arxiv.org/abs/2305.13245).
6. Shazeer, N. (2019). "Fast Transformer Decoding: One Write-Head is All You Need." [arXiv:1911.02150](https://arxiv.org/abs/1911.02150).
7. Yu, G.I. et al. (2022). "Orca: A Distributed Serving System for Transformer-Based Generative Models." *OSDI 2022* -- continuous batching.
8. Liu, Z. et al. (2024). "KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache." [arXiv:2402.02750](https://arxiv.org/abs/2402.02750).

---

## 14. Stack Links

**Up (deeper):**
- [Attention_Mechanisms](../L6_Algorithms_and_Models/02_Attention_Mechanisms.md) -- MHA, MQA, GQA, MLA derivations and online softmax proof
- [Memory_Hierarchy_and_Roofline](../L3_Microarchitecture/03_Memory_Hierarchy_and_Roofline.md) -- decode arithmetic intensity and bandwidth analysis
- [FlashAttention_Deep_Dive](../L5_Kernels_and_Programming/05_FlashAttention_Deep_Dive.md) -- tiled attention kernel that consumes the KV cache

**Down (higher level):**
- [Modern_KV_Compression](02_Modern_KV_Compression.md) -- FP8/INT4 KV, eviction, Quest, MoBA, SnapKV
- [Batching_and_Scheduling](03_Batching_and_Scheduling.md) -- continuous batching, prefill-decode interference, admission control
- [Storage_and_Model_Loading](../L4_Systems_and_Interconnects/03_Storage_and_Model_Loading.md) -- NVMe tiers, GPUDirect Storage, checkpoint formats

**Lateral:**
- [Prefill_Decode_Disaggregation](05_Prefill_Decode_Disaggregation.md) -- KV transfer between prefill and decode pools
- [Quantization](../L6_Algorithms_and_Models/05_Quantization.md) -- FP8/INT4 weight and KV quantization
- [Long_Context_Engineering](06_Long_Context_Engineering.md) -- ring attention, context parallelism, sparse attention at 1M+ tokens
