# Prefill/Decode Disaggregation — Different Rooflines, Different Hardware

> **Layer:** L8.
> **Prerequisites:** [Batching_and_Scheduling](03_Batching_and_Scheduling.md), [Rack_Scale_Design](../L4_Systems_and_Interconnects/02_Rack_Scale_Design.md).
> **Hands off to:** [Disaggregated_Serving_2025](10_Disaggregated_Serving_2025.md), [Production_Architecture](15_Production_Architecture.md).

---

## 0. Why this page exists

Every autoregressive inference request passes through two phases that sit on opposite sides of the roofline ridge point. Prefill is **compute-bound**: it processes hundreds or thousands of tokens in parallel, saturating tensor cores. Decode is **memory-bandwidth-bound**: it generates one token per step, re-reading the full model weights and the growing KV cache from HBM each time. A single GPU pool serving both phases cannot simultaneously keep tensor cores busy during decode-heavy periods *and* keep HBM bandwidth busy during prefill-heavy periods. The result is chronic underutilization of one resource or the other.

Prefill/decode disaggregation splits the two phases across **separate GPU pools**, each sized and configured for its own bottleneck. This page derives the roofline argument from first principles, describes the disaggregated architecture and KV transfer mechanics, presents sizing math with worked examples, benchmarks the throughput wins from the literature, and identifies the regimes where disaggregation helps versus where it hurts.

---

## 1. The roofline argument

### 1.1 Arithmetic intensity of each phase

Recall from [Memory_Hierarchy_and_Roofline](../L3_Microarchitecture/03_Memory_Hierarchy_and_Roofline.md) the roofline model: achievable performance $P = \min(\pi,\; I \cdot \beta)$, where $\pi$ is peak FLOPS, $\beta$ is peak memory bandwidth, and $I$ is arithmetic intensity (FLOP/byte).

**Prefill** processes $S$ prompt tokens through all layers in one forward pass. The dominant operation is the GEMM for each linear layer:

$$W_{\text{prefill}} = 2 \cdot N_{\text{params}} \cdot S$$

$$Q_{\text{prefill}} \approx 2 \cdot N_{\text{params}} \cdot b \quad \text{(read weights once)}$$

$$I_{\text{prefill}} = \frac{W}{Q} = \frac{S}{b}$$

For $S = 2048$ tokens, FP16 ($b = 2$): $I_{\text{prefill}} = 1024$ FLOP/byte. On an H100 with $I_{\text{ridge}} = 295$ FLOP/byte (FP16), this is well above the ridge point. Prefill is **firmly compute-bound**.

**Decode** processes exactly one new token per step, but must re-read all weights and the full KV cache:

$$W_{\text{decode}} = 2 \cdot N_{\text{params}} \cdot 1$$

$$Q_{\text{decode}} = 2 \cdot N_{\text{params}} \cdot b + \text{KV}_{\text{bytes}}(S)$$

$$I_{\text{decode}} = \frac{2 \cdot N_{\text{params}}}{2 \cdot N_{\text{params}} \cdot b + \text{KV}(S)}$$

For Llama-3-70B FP16 at $S = 4096$: $W = 140$ GFLOP, $Q \approx 141.3$ GB, $I \approx 1$ FLOP/byte. This is *two orders of magnitude* below the ridge point. Decode is **firmly memory-bandwidth-bound**.

### 1.2 The interference problem

When both phases share one GPU pool under continuous batching (see [Batching_and_Scheduling](03_Batching_and_Scheduling.md) section 4), a mixed step containing $K$ prefill tokens and $B$ ongoing decode sequences takes:

$$t_{\text{step}} = \max\!\left(\frac{W_{\text{prefill}}(K)}{\pi},\; \frac{Q_{\text{prefill}}(K) + Q_{\text{decode}}(B)}{\beta}\right)$$

Because prefill is compute-bound, it dominates the step time. Every decode sequence in that batch waits the full prefill duration. Users observe **TPOT spikes** when long prompts arrive — the telltale "stutter" in streaming output.

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TD
    subgraph Mixed["Mixed Step (Coupled)"]
        direction TB
        P["Prefill: 4K tokens<br/>Compute-bound<br/>~30 ms"]:::compute
        D["Decode: B=64 seqs<br/>Memory-bound<br/>~5 ms alone"]:::memory
        P ---|"both run in<br/>~30 ms step"| D
    end
    subgraph Disagg["Disaggregated Step"]
        direction TB
        P2["Prefill pool<br/>~30 ms"]:::compute
        D2["Decode pool<br/>~5 ms"]:::memory
    end
    Mixed -->|"TPOT for decodes<br/>= 30 ms (stall)"| Result1["Users see stutter"]
    Disagg -->|"TPOT for decodes<br/>= 5 ms (isolated)"| Result2["Smooth streaming"]
    classDef compute fill:#fca5a5,stroke:#991b1b,color:#000
    classDef memory fill:#bae6fd,stroke:#0369a1,color:#000
```

### 1.3 The disaggregation thesis

If prefill and decode have different bottleneck resources, and mixing them causes interference, then **dedicating separate hardware to each phase** lets each pool operate at its own optimal point:

- **Prefill pool**: maximize $\pi$ utilization. Use GPUs with high tensor-core throughput. Run large batches of prompt tokens. No decode sequences to stall.
- **Decode pool**: maximize $\beta$ utilization. Use GPUs with high HBM bandwidth (or more GPUs sharing the bandwidth load). No prefill bursts to interfere.

The cost is a **KV transfer** between pools after prefill completes. The entire question is whether the transfer overhead is smaller than the interference overhead it eliminates.

---

## 2. Disaggregated architecture

### 2.1 System overview

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TB
    CLIENT["Client requests"]:::client

    subgraph Frontend["Frontend / Router"]
        ROUTER["Request Router<br/>+ Prefix Cache LRU"]:::router
    end

    subgraph PP["Prefill Pool (P instances)"]
        P1["P₁: 4× H100<br/>TP=4"]:::prefill
        P2["P₂: 4× H100<br/>TP=4"]:::prefill
        P3["P₃: 4× H100<br/>TP=4"]:::prefill
    end

    subgraph KVBus["KV Transfer Fabric"]
        XFER["NIXL / NVLink / RDMA"]:::xfer
    end

    subgraph DP["Decode Pool (D instances)"]
        D1["D₁: 2× H200<br/>TP=2"]:::decode
        D2["D₂: 2× H200<br/>TP=2"]:::decode
        D3["D₃: 2× H200<br/>TP=2"]:::decode
        D4["D₄: 2× H200<br/>TP=2"]:::decode
    end

    CLIENT --> ROUTER
    ROUTER -->|"route by prefix<br/>locality + load"| P1
    ROUTER --> P2
    ROUTER --> P3
    P1 -->|"KV tensors<br/>(1–10 GB)"| XFER
    P2 --> XFER
    P3 --> XFER
    XFER -->|"layer-pipelined<br/>transfer"| D1
    XFER --> D2
    XFER --> D3
    XFER --> D4
    D1 -->|"stream tokens"| CLIENT
    D2 --> CLIENT
    D3 --> CLIENT
    D4 --> CLIENT

    classDef client fill:#e2e8f0,stroke:#475569,color:#000
    classDef router fill:#c7d2fe,stroke:#4338ca,color:#000
    classDef prefill fill:#fca5a5,stroke:#991b1b,color:#000
    classDef xfer fill:#fde68a,stroke:#b45309,color:#000
    classDef decode fill:#bbf7d0,stroke:#15803d,color:#000
```

### 2.2 Request lifecycle

Every request follows five stages:

1. **Admit.** The frontend router receives the request. It consults a prefix-cache index (radix tree or LSH) to find the prefill instance $P_i$ that holds the longest matching prefix. If no match, load-balance across $P$ instances.

2. **Prefill.** $P_i$ processes the prompt (or the non-cached suffix), builds the KV cache for all layers, and produces the first output token. Prefill time $t_p \approx W_{\text{prefill}} / (\eta_p \cdot \pi)$ where $\eta_p$ is the fraction of peak FLOPS achieved (typically 0.4–0.6 on H100).

3. **Transfer KV.** The KV tensors are shipped from $P_i$ to a decode instance $D_j$. Transfer time $t_x = \text{KV\_bytes} / \beta_{\text{fabric}}$. With layer pipelining (section 4.2), much of this is hidden behind prefill compute.

4. **Decode.** $D_j$ generates tokens one at a time, streaming them to the client. Per-token time $t_d \approx (W_{\text{bytes}} + \text{KV}(S)) / (\eta_d \cdot \beta_{\text{HBM}})$ where $\eta_d \approx 0.7$–$0.85$.

5. **Release.** On EOS or max-tokens, $D_j$ frees the KV cache slot.

### 2.3 Heterogeneous hardware assignment

A key insight from Splitwise (ISCA 2024): the two pools need not use the same GPU. Prefill wants high $\pi$; decode wants high $\beta$. On the current hardware landscape:

| GPU | $\pi$ FP16 (TFLOPS) | $\beta$ HBM (TB/s) | Best role |
|-----|---------------------|---------------------|-----------|
| H100 SXM5 | 990 | 3.35 | Prefill or decode |
| H200 | 990 | 4.8 | Decode (43% more BW) |
| B200 | 2,250 | 8.0 | Prefill (2.3× more FLOPS) |
| B300 | 2,700 | 8.0 | Prefill |

A cost-optimal deployment might use B200s for prefill (maximizing throughput per dollar of compute) and H200s for decode (maximizing throughput per dollar of bandwidth). The H200 has the same FLOPS as the H100 but 43% more HBM bandwidth at similar cost, making it a better decode GPU.

---

## 3. KV transfer payload

### 3.1 Size calculation

The transfer payload is the entire prefill KV cache. For a model with $L$ layers, $H_{kv}$ KV heads, head dimension $d$, prompt length $S$, and dtype size $b$:

$$\text{KV\_bytes} = 2 \cdot S \cdot L \cdot H_{kv} \cdot d \cdot b$$

For MHA or GQA the formula above counts keys and values separately. For compressed MLA use one shared latent plus a positional key. Below, 2K means 2,048 tokens and each element takes two bytes.

| Layout | KiB/token | 2K | 8K | 32K |
|---|---:|---:|---:|---:|
| 32 layers, 8 KV heads, width 128 | 128 | 256 MiB | 1 GiB | 4 GiB |
| 80 layers, 8 KV heads, width 128 | 320 | 640 MiB | 2.5 GiB | 10 GiB |
| 126 layers, 8 KV heads, width 128 | 504 | 1,008 MiB | 3.9375 GiB | 15.75 GiB |
| DeepSeek-V3, 61 layers, 512 + 64 | 68.625 | 137.25 MiB | 549 MiB | 2,196 MiB |

### 3.2 Which bandwidth belongs in the denominator?

Use sustained **one-way** payload bandwidth across the actual path. A 400 Gb/s port has a 50 GB/s line-rate ceiling before protocol overhead. An advertised bidirectional GPU total sums simultaneous sends and receives. Multiple rails help only when the data can be striped and the endpoints support that throughput.

### 3.3 Transfer time budget

The second row at 4,096 tokens is 1.25 GiB or 1,342,177,280 bytes. Suppose the prefill takes 200 ms. What fraction of that time would an additional unpipelined copy consume?

| Assumed payload rate | Time to copy | Fraction of 200 ms |
|---:|---:|---:|
| 400 GB/s | 3.36 ms | 1.68% |
| 50 GB/s | 26.84 ms | 13.42% |
| 25 GB/s | 53.69 ms | 26.84% |
| 10 GB/s | 134.22 ms | 67.11% |

Under a 20 ms copy budget you need at least 67.11 GB/s without overlap. The next section asks how much you can hide.

---

## 4. KV transfer engineering

### 4.1 The transfer path: GPU to GPU

The end-to-end KV transfer path traverses: **GPU $\to$ NIC $\to$ network $\to$ NIC $\to$ GPU**. Each segment has distinct bandwidth and latency characteristics:

**Step-by-step data flow (RDMA path):**

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TD
    subgraph PG["Prefill GPU"]
        KV1["KV tensor (HBM)<br/>~3.3 TB/s"]
    end
    subgraph NET["Network fabric"]
        direction LR
        TX["NIC Tx"] --> FAB["fabric"] --> RX["NIC Rx"]
    end
    subgraph DG["Decode GPU"]
        KV2["KV tensor (HBM)<br/>~3.3 TB/s"]
    end
    KV1 -->|"DMA via PCIe"| TX
    RX -->|"DMA via PCIe"| KV2
    classDef hbm fill:#dbeafe,stroke:#1d4ed8,color:#000
    classDef net fill:#fde68a,stroke:#b45309,color:#000
    class KV1,KV2 hbm
    class TX,FAB,RX net
```

1. Register the source and destination buffers. With GPUDirect RDMA the source NIC reads GPU memory through the device interconnect without staging the payload in host RAM.
2. Send the payload over the fabric. The slowest segment and competing flows limit sustained throughput.
3. The destination NIC writes into the registered GPU buffer. Signal completion before the consumer reads it.

A host-staged fallback adds copies and synchronization. Time it separately. To start moving data earlier, send each layer’s KV once computed. The next layer can run during the copy. The decoder still needs the sampled first token or logits from the final prefill layer before advancing the same request.

### 4.2 NIXL (NVIDIA Inference Xfer Library)

NIXL provides a unified API for GPU-to-GPU, GPU-to-CPU, and GPU-to-storage data movement. It selects the optimal transport at runtime (NVLink, GPUDirect RDMA, PCIe bounce-buffer) based on source/destination topology. Used by NVIDIA Dynamo and increasingly adopted by other frameworks. Key benefits:

- **Topology-aware routing**: detects whether source and destination share an NVLink domain, are on the same node via PCIe, or require fabric traversal.
- **Zero-copy path**: when GPUDirect RDMA is available, data stays in GPU memory end-to-end: $\text{GPU}_P \to \text{NIC}_P \to \text{fabric} \to \text{NIC}_D \to \text{GPU}_D$.
- **Fallback path**: when GPUDirect is not configured, stages through pinned host memory with minimal copies.

### 4.3 Layer-pipelined transfer

Naive transfer waits for all $L$ layers to complete prefill, then transfers the entire KV in one shot. Layer pipelining overlaps transfer with compute:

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
    Wait for token and all KV :d0, 0, 42
    Decode Layer 0            :d1, 42, 44
    Decode Layer 1            :d2, 44, 46
    Decode Layer 2            :d3, 46, 48
    Decode Layer 3            :d4, 48, 50
```

Read the diagram in arbitrary time units. Prefill finishes at 40. If the worker waits for the full cache before decode, the final copy finishes at 42. Serializing all four copies after prefill would finish at 48. Pipelining hides six units and leaves two visible. A decoder that can consume per-layer arrivals still needs the first output token before it starts.

**Memory management at the decode side.** When KV blocks arrive at the decode worker:

1. The decode worker's block manager **pre-allocates** physical blocks from its local free list to match the incoming KV. The number of blocks needed is $\lceil S / B_s \rceil$, communicated via the transfer metadata.
2. Incoming KV data is **DMA'd directly** into the pre-allocated physical block slots in the decode GPU's KV tensor. No intermediate buffering on the decode GPU.
3. The decode worker builds a **local block table** mapping the sequence's logical blocks to its own physical block IDs. These IDs differ from the prefill worker's IDs because each worker has an independent block pool.
4. Once all layers for a block are received, that block is marked as **valid** in the block table. The decode forward pass can begin using blocks as soon as all layers for that block are populated.
5. If the decode worker's free list is exhausted, it signals backpressure to the router, which stops routing new requests to this worker until blocks free up.

### 4.4 Tensor-parallel layout translation

Prefill and decode pools may use different tensor-parallelism (TP) degrees. If $P$ uses $\text{TP}=4$ and $D$ uses $\text{TP}=2$, the KV is sharded differently:

- Each prefill GPU holds $H_{kv}/4$ heads.
- Each decode GPU needs $H_{kv}/2$ heads.

The transfer must **reshape** the KV from the source TP layout to the destination. Two approaches:

1. **Gather-then-scatter**: prefill side runs an all-gather to reconstruct full KV per layer, then each decode GPU pulls its shard. Simple but temporarily uses more memory on the prefill side.
2. **Manifest-based scatter-gather**: build a logical map from (layer, head) to (source GPU, destination GPU). Each destination GPU pulls its needed shards directly from the relevant source GPUs. No all-gather, optimal bandwidth, but more complex routing.

Ask the connector which source and destination layouts it supports. With eight heads, each of four source ranks sends two heads. A destination rank in a two-way split must assemble four heads from two sources. Some layouts replicate heads, in which case this mapping changes.

### 4.5 GPUDirect RDMA path

When the KV transfer crosses node boundaries, the ideal path avoids CPU involvement entirely:

$$\text{GPU}_P \to \text{NIC}_P \xrightarrow{\text{fabric}} \text{NIC}_D \to \text{GPU}_D$$

This requires:
- GPUs with BAR1 memory registered for RDMA (all modern data-center GPUs).
- NICs supporting GPUDirect RDMA (ConnectX-7, BlueField-3, Skyway).
- NIXL or equivalent to register GPU memory regions with the NIC.

Without GPUDirect, the path stages through host memory:

$$\text{GPU}_P \xrightarrow{\text{PCIe}} \text{CPU RAM}_P \xrightarrow{\text{socket/fabric}} \text{CPU RAM}_D \xrightarrow{\text{PCIe}} \text{GPU}_D$$

This doubles the latency and consumes host memory bandwidth, which is a scarce resource when many transfers run concurrently.

---

## 5. Pool sizing math

### 5.1 Prefill pool

Let the aggregate request rate be $\lambda$ requests/second, average prompt length $S_p$ tokens, model parameter count $N$.

Total prefill FLOPS per second:

$$\Phi_p = \lambda \cdot 2 \cdot N \cdot S_p$$

Number of prefill GPUs:

$$N_p = \frac{\Phi_p}{\eta_p \cdot \pi_{\text{GPU}}}$$

where $\eta_p$ is the achieved fraction of peak (typically 0.4–0.6 due to attention softmax, layernorm, and other non-GEMM overhead).

### 5.2 Decode pool

A batch of $B$ sequences emits $B$ tokens per step if each sequence advances once. Assuming the step reads the weights once, divide weight traffic by $B$ when calculating **per-token** traffic. With $c$ bytes of cache per token, $S_p$ prompt tokens and $S_d$ subsequent decode steps, the histories run from $S_p$ through $S_p+S_d-1$.

$$\bar{Q}_d = W_{\rm bytes}/B + c(S_p+(S_d-1)/2)$$

Multiply by $\lambda S_d$ tokens/s, then divide by sustained bytes/s per device. Round up to whole replica groups and check memory. A partially filled batch raises weight traffic per token.

### 5.3 Worked example with short outputs

Assume 200 requests/s, 2,000 input tokens and 300 decode steps each. Use 140 GB of weights, 327,680 bytes of FP16 GQA cache per token and batches of 32. Suppose each GPU sustains 495 TFLOP/s for prefill projections and 2.5125 TB/s for decode reads. All bandwidth calculations here use decimal units.

1. Prefill projections demand `200 × 2 × 70 billion × 2,000 = 56,000 TFLOP/s`. Dividing by 495 gives 113.13 devices, so at least 114 before replica rounding.
2. Decode needs 60,000 tokens/s. Each token costs `140 / 32 + 0.00032768 × 2,149.5 ≈ 5.079 GB`. That is 304,761 GB/s, about **305 TB/s**. Divide by 2.5125 to get just over 121 devices, so round up to 122.
3. Suppose four devices form each replica. Round those floors to 116 for prefill and 124 for decode. One full decode batch at the end needs about `32 × 2,300 × 327,680 ≈ 24.12 GB` of KV plus weights. Check the per-rank allocation and the 131.07 GB/s aggregate handoff rate (`200 × 2,000 × 327,680` bytes/s).

### 5.4 Worked example with long outputs

Keep the hardware and batch fixed, but change the workload to 50 requests/s, 500 input tokens and 8,000 decode steps. Projection demand falls to 3,500 TFLOP/s, or eight GPUs after rounding. Decode demand grows to 400,000 tokens/s at about 5.849 GB each. Dividing 2,339.76 TB/s by 2.5125 gives 931.25 devices, or 932 after rounding. The average history grew even as the prompt shrank.

These are illustrative resource floors. Real deployments need measured batch occupancy, attention work, network contention, imbalance and queueing headroom. The [DistServe placement example](10_Disaggregated_Serving_2025.md#12-distserve-placement-for-goodput) shows how to evaluate a candidate under joint latency objectives.

---

## 6. Benchmarks and throughput results

### 6.1 Splitwise (ISCA 2024)

[Splitwise](https://www.microsoft.com/en-us/research/publication/splitwise-efficient-generative-llm-inference-using-phase-splitting/) asks whether the two phases justify the same hardware. Hold the cluster’s cost or power budget fixed. Change only the decode machines first, then measure the sustainable request rate including the handoff. If the cheaper machines require twice as many replicas, compare their combined cost and transfer load before choosing.

### 6.2 DistServe (OSDI 2024)

DistServe measures the maximum per-GPU offered rate that satisfies both TTFT and TPOT for a target fraction of requests. On the paper's four-node A100-80GB cluster, DistServe sustained 2.0–4.6× the tested vLLM per-GPU request rate at 90% attainment for ShareGPT workloads with FP16 OPT-13B, OPT-66B and OPT-175B. The low-bandwidth placement groups each prefill pipeline stage with the corresponding decode stage to keep KV transfers local. Work through [replica sizing and the KV handoff](10_Disaggregated_Serving_2025.md#12-distserve-placement-for-goodput). [DistServe §§6.1–6.3](https://arxiv.org/html/2401.09670v3#S6)

### 6.3 Mooncake (Moonshot AI, 2024)

[Mooncake](https://arxiv.org/html/2407.00079v1) considers both cached prompt work and queueing. The [two-worker example](10_Disaggregated_Serving_2025.md#14-mooncake--cluster-scale-kv-pool) asks how long a warm queue can grow before a colder worker wins. The answer depends on milliseconds saved by reuse and the cost to fetch missing blocks.

---

## 7. When disaggregation helps and when it hurts

### 7.1 Disaggregation wins

- **Bursty prompt-length distributions**: when some requests have 32K-token prompts and others have 100-token prompts, the interference is severe. Disaggregation isolates the damage.
- **Strict SLO requirements**: production serving with p99 TPOT < 50 ms benefits from eliminating interference.
- **Scale**: above ~8 GPUs total, the overhead of disaggregation (routing, transfer) is amortized.
- **Heterogeneous hardware**: when you can match GPUs to phase bottlenecks (high-$\pi$ for prefill, high-$\beta$ for decode), the cost-per-token drops.
- **Long-context prompts (128K+)**: prefill takes seconds. Interleaving with decode in a coupled system is devastating.

### 7.2 Disaggregation hurts (or does not help)

- **Small fleets (< 4 GPUs)**: the routing and transfer overhead exceeds the utilization gain. Chunked prefill on a single pool is better.
- **Uniform, short prompts**: when all prompts are < 512 tokens, chunked prefill handles interference well. The disaggregation overhead (extra routing hop, KV transfer) is pure cost.
- **Poor network fabric**: if the only transport between pools is TCP over Ethernet, the transfer time destroys TTFT. Disaggregation requires RDMA or NVLink.
- **Frequent model swaps**: if you serve many different models and swap frequently, maintaining separate prefill and decode pools per model is operationally complex. A coupled pool with chunked prefill is simpler.
- **Extremely low latency (sub-20ms TTFT)**: the KV transfer adds a fixed overhead of 0.5–5 ms that may be unacceptable for real-time applications with very short prompts where prefill itself takes < 10 ms.

### 7.3 Decision flowchart

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TD
    START["Total fleet > 8 GPUs?"]:::q
    START -->|"No"| CHUNKED["Use chunked prefill<br/>on coupled pool"]:::ans
    START -->|"Yes"| FABRIC["Fabric between pools<br/>is NVLink or RDMA?"]:::q
    FABRIC -->|"No"| CHUNKED
    FABRIC -->|"Yes"| BURST["Prompt length variance<br/>is high (> 4×)?"]:::q
    BURST -->|"No"| SLO["Strict TPOT SLO<br/>(p99 < 50 ms)?"]:::q
    BURST -->|"Yes"| DISAGG["Disaggregate"]:::ans
    SLO -->|"Yes"| DISAGG
    SLO -->|"No"| CHUNKED
    classDef q fill:#fde68a,stroke:#b45309,color:#000
    classDef ans fill:#bbf7d0,stroke:#15803d,color:#000
```

---

## 8. Routing and locality

### 8.1 Prefill-side prefix caching

The frontend router maintains an index mapping prompt prefixes to prefill instance IDs. When a request arrives, the router:

1. Hashes the prompt prefix (or traverses a radix tree).
2. Finds the longest cached prefix and the instance holding it.
3. Routes to that instance, which skips prefill for the cached portion.

Cache data structures:
- **Radix tree**: maps variable-length token sequences to instance IDs. Supports incremental matching. Used in vLLM's APC (Automatic Prefix Caching).
- **Locality-sensitive hashing (LSH)**: hash the prompt to a bucket, route all requests in that bucket to the same instance. Simpler but less precise.

Cache hit rates: 30–50% on single-instance caches for chat workloads; 80%+ at cluster scale with a shared global index (Mooncake approach).

### 8.2 Decode-side binding

Each sequence is bound to a decode instance for its entire lifetime. Binding is static after the initial KV transfer because:

- KV migration between decode instances is expensive (full re-transfer).
- The decode pool is homogeneous, so any instance is equally capable.
- Load imbalance is handled by the router assigning new sequences to the least-loaded decode instance.

### 8.3 Load balancing

The router tracks per-instance metrics:

- **Prefill instances**: queue depth, prefix-cache occupancy, estimated prefill time for the current request.
- **Decode instances**: active sequences, KV memory utilization, current TPOT.

Routing policy: weighted least-loaded, where the weight combines queue depth with prefix-cache affinity. A request that hits a 3K-token prefix cache on instance $P_i$ is routed there even if $P_i$ has a slightly longer queue, because skipping 3K tokens of prefill saves more time than waiting in a shorter queue elsewhere.

**How many prefill workers vs decode workers.** The ratio $N_p : N_d$ is determined by the workload's compute-to-bandwidth ratio:

$$\frac{N_p}{N_d} = \frac{\lambda \cdot 2 N \cdot S_p / (\eta_p \cdot \pi)}{\lambda \cdot S_d \cdot \bar{Q}_d / (\eta_d \cdot \beta)} = \frac{2 N \cdot S_p \cdot \eta_d \cdot \beta}{S_d \cdot \bar{Q}_d \cdot \eta_p \cdot \pi}$$

Worked for Llama-3-70B chat ($S_p=2000$, $S_d=300$) on H100: $N_p/N_d \approx 28/1$ (prefill-heavy). For reasoning ($S_p=500$, $S_d=8000$): $N_p/N_d \approx 1/3$ (decode-heavy). This ratio can shift by 80$\times$ between workloads, which is precisely why disaggregation helps -- a coupled system must provision for the max of both phases.

**Independent scaling triggers.** Each pool scales based on its own SLO metric:

| Pool | Scaling metric | Scale-up trigger | Scale-down trigger |
|------|---------------|-----------------|-------------------|
| Prefill | TTFT p99 | TTFT p99 > 80% of SLO for > 60s | TTFT p99 < 40% of SLO for > 5 min |
| Decode | TPOT p99 + KV occupancy | TPOT p99 > 80% of SLO or KV occupancy > 90% | TPOT p99 < 40% of SLO and KV occupancy < 50% for > 5 min |

The pools scale independently because their bottlenecks are independent. A burst of long prompts triggers prefill scale-up without affecting decode pool sizing. A burst of long outputs (reasoning chain-of-thought) triggers decode scale-up without affecting prefill.

**Routing logic.** The router applies a two-stage decision:

1. **Prefill routing**: compute prefix-cache affinity score for each prefill instance. Score = (cached\_tokens / prompt\_tokens) $\times$ weight\_affinity + (1 - queue\_depth / max\_queue) $\times$ weight\_load. Route to the highest-scoring instance. Typical weights: `weight_affinity = 0.7`, `weight_load = 0.3`. The high affinity weight ensures that prefix-cache hits are prioritized over load balancing.

2. **Decode binding**: after prefill completes and KV is transferred, the sequence is bound to a decode instance for its lifetime. Selection: least-loaded decode instance (fewest active sequences). Binding is static because KV migration between decode instances is expensive.

**What triggers adding/removing workers.** Production systems use horizontal pod autoscaling (HPA) with custom metrics:

- **Add prefill worker**: when the average prefill queue depth across all instances exceeds a threshold (e.g., 5 queued requests) for more than 60 seconds, a new prefill pod is scheduled. The pod loads model weights (~30--120 seconds), warms its prefix cache, and begins accepting requests.
- **Remove prefill worker**: when an instance has been idle (zero requests in queue, no active prefills) for more than 5 minutes. The instance drains in-flight requests, then terminates.
- **Add decode worker**: when aggregate decode KV occupancy exceeds 85% or TPOT p99 exceeds 80% of SLO for > 60 seconds. A new decode pod is scheduled, loaded, and begins accepting KV transfers.
- **Remove decode worker**: when a decode instance's active sequence count drops below a minimum (e.g., 5) for > 5 minutes, and aggregate decode KV occupancy is below 40%. The instance finishes in-flight sequences (no new bindings), then terminates.

### 8.4 Batch size implications for each phase

Sweep total prompt tokens per prefill iteration until added work stops improving throughput or violates the TTFT budget. For decode, test the largest batch that meets both memory and latency constraints. [A two-device example](03_Batching_and_Scheduling.md#104-kv-pool-capacity-constraint) allows 145 sequences on read bandwidth but only 11 on memory. Disaggregation lets the pools choose separate batch limits. It also adds two queues and the cache transfer.

---

## 9. Failure modes and recovery

### 9.1 Prefill instance failure

If a prefill instance $P_i$ fails during prefill of request $R$:

- The request has not produced any output tokens yet. No state is lost from the client's perspective.
- The frontend detects the failure (health check timeout) and retries $R$ on a different prefill instance.
- If $P_i$ held prefix-cache entries, those are lost. Hit rate temporarily drops until the cache warms up on surviving instances.

This is the **cleanest failure mode** — idempotent retry, no client-visible impact beyond TTFT.

### 9.2 Decode instance failure

If a decode instance $D_j$ fails mid-generation:

- All active sequences on $D_j$ lose their KV caches. The client sees a truncated response.
- Recovery requires re-prefilling from the original prompt plus all previously emitted tokens.
- Options:
  - **Accept the loss**: report an error to the client, let it retry. Most production systems do this.
  - **Buddy replication**: each decode instance replicates its KV to a buddy. Doubles decode capacity cost. Almost never worth it.
  - **Checkpoint KV to CPU/NVMe**: periodically snapshot KV to cheaper storage. Recovery time = restore + recompute delta. Feasible for long-running sequences (e.g., multi-turn sessions).

### 9.3 Network partition

If the fabric between prefill and decode pools fails:

- In-flight transfers are lost. Sequences that completed prefill but haven't transferred KV must be re-prefilled.
- The frontend marks unreachable instances as unhealthy and stops routing to them.
- If one pool is partitioned but the other is healthy, the healthy pool can serve its phase only (e.g., prefill pool processes prompts but cannot hand off; decode pool finishes in-flight sequences but cannot accept new ones).

### 9.4 Backpressure and flow control

When decode instances are saturated (KV memory full, TPOT approaching SLO), the transfer fabric must apply backpressure:

- Decode instances advertise available KV slots to the router.
- The router stops admitting new requests when aggregate available decode slots reach zero.
- In-flight KV transfers that arrive at a saturated decode instance are queued in a small buffer (typically 2–4 requests worth of KV in GPU memory). If the buffer overflows, the prefill instance is notified and the request is re-queued.

---

## 10. Interaction with other serving techniques

### 10.1 Speculative decoding

Speculative decoding (see [Speculative_Decoding](04_Speculative_Decoding.md)) runs a cheap draft model to predict K future tokens, then verifies in a single decode step. In a disaggregated system:

- The decode pool hosts both the draft model and the verifier model.
- Disaggregation does not change speculative decoding mechanics — it simply removes the interference that would otherwise disrupt decode timing.
- The draft model's small size means it fits comfortably on the decode GPU alongside the main model's KV cache.

### 10.2 Chunked prefill

Chunked prefill (Sarathi-Serve) and disaggregation are complementary, not competing:

- In a coupled system, chunked prefill mitigates interference by breaking long prompts into small pieces.
- In a disaggregated system, the prefill pool may still use chunked prefill to improve batching efficiency — multiple requests' prompt chunks can be batched together in the prefill pool.
- The decode pool never sees prefill chunks; it only receives complete KV caches.

Most production systems combine both: disaggregated architecture with chunked prefill inside the prefill pool.

### 10.3 Quantization

Weight quantization (FP16 $\to$ FP8 $\to$ INT4) affects the two pools differently:

- **Prefill pool**: quantization reduces the weight-read traffic and may speed up GEMM via FP8 tensor cores. The benefit is moderate (prefill was already compute-bound).
- **Decode pool**: quantization reduces $W_{\text{bytes}}$ in the decode bandwidth equation, directly increasing tokens/second. This is a major win: FP8 weights cut decode per-step bytes nearly in half, nearly doubling throughput.

KV cache quantization (KV cache in FP8 instead of FP16) reduces both the transfer payload and the decode bandwidth consumption. The transfer payload drops 2×, and decode bytes per step drop proportionally.

### 10.4 Expert parallelism (MoE models)

For mixture-of-experts models (see [Modern_MoE](../L6_Algorithms_and_Models/03_Modern_MoE.md)), disaggregation interacts with expert parallelism (EP):

- Prefill pool: runs all experts (or the activated subset) for the prompt. EP all-to-all communication is internal to the prefill pool.
- Decode pool: runs the activated experts per token. EP all-to-all is internal to the decode pool.
- KV transfer is unchanged — it is the attention KV, not the expert weights.

DeepSeek-V3 (671B parameters, 256 routed experts, MLA) is a prime candidate for disaggregation: MLA keeps KV transfer small, and the compute-heavy expert dispatch in prefill benefits from a dedicated high-$\pi$ pool.

---

## 11. SLO accounting with transfer overhead

If the prefill worker streams token one, the handoff can delay token **two**. If the serving path waits for a complete handoff before returning token one, include the exposed transfer in TTFT. Trace the actual emission point.

For a decoder waiting for all KV, let each of L equal layers take p ms to compute and x ms to copy. One copy engine processes layers in order. The first copy starts at p. Subsequent copies start when both their layer and the link are ready. Final completion is `p + (L − 1) × max(p, x) + x`. Subtract `L × p` to get the exposed tail.

* For the diagram in §4.3, `10 + 3 × 10 + 2 − 40 = 2`.
* For §3.3 at 50 GB/s, 80 identical layers give `p = 200/80 = 2.5 ms` and `x ≈ 26.84/80 = 0.336 ms`. The tail is one final copy, about 0.336 ms.
* With congestion reducing the rate to 5 GB/s, `x ≈ 3.355 ms`. Copies queue. The tail grows to `2.5 + 268.44 − 200 ≈ 70.94 ms`.

With uneven layers, compute each finish time as `max(layer ready, previous copy finished) + copy duration`. Add any registration, scheduling and synchronization delays separately.

---

## 12. Common pitfalls

**Ignoring transfer time in SLO budgets.** Measure the exposed tail and the first gap between output tokens. A low mean TPOT can conceal a long initial stall.

**Mismatched TP without resharding.** If prefill uses TP=8 and decode uses TP=2, the KV is split across 8 source GPUs but needs to land on 2 destination GPUs. Without explicit resharding logic (manifest-based scatter-gather), the transfer silently falls back to all-gather-then-scatter, wasting bandwidth and memory.

**Static pool sizing.** Traffic patterns shift between prompt-heavy (morning chat) and decode-heavy (overnight batch reasoning). Static $N_p / N_d$ ratios waste one pool during off-peak. Use autoscaling tied to per-pool SLO attainment.

**TCP between pools.** Disaggregation's win comes from eliminating interference that costs 20–50 ms per prefill burst. If the KV transfer itself takes 100+ ms over TCP, you've traded one source of latency for a worse one.

**Prefix cache fragmentation.** If prefill instances do not share prefix-cache state, a request that hits on one instance is routed there even when it is overloaded, while other instances sit idle. Either replicate hot prefixes across instances or use a global index.

**Neglecting decode-pool backpressure.** If prefill instances pump KV into the fabric faster than decode instances can absorb it, the fabric buffers overflow and requests are dropped. Always advertise decode capacity upstream.

**Overlooking KV cache quantization.** One-byte KV can halve the raw FP16 payload. Metadata, weights, dequantization and compute still contribute to step latency.

---

## 13. Comparison under the same trace

| Deployment | Main control | Failure to watch for |
|---|---|---|
| Coupled | Admit a prompt alongside ongoing decodes | A long prompt stalls all streams |
| Coupled with chunks | Bound prefill tokens per step | Small chunks delay the first token or underfill the GPU |
| Disaggregated | Scale and place the pools independently | Handoff stalls, uneven pool utilization or extra queues |

Replay the same arrivals on equal GPU budgets. Count requests meeting both TTFT and TPOT goals, then repeat with longer prompts and with a slower link.

---

## 14. Checks to repeat

- **Bytes.** A 4,096-token FP16 request in §3.3 transfers 1.25 GiB.
- **Time.** At 50 GB/s that takes 26.84 ms before overlap.
- **Capacity.** Amortize weight reads over the actual decode batch in §5.2.
- **Placement.** Compare the offered rate at matched joint SLO attainment and GPU budget in §6.
