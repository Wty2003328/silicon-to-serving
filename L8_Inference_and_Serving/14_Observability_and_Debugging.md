# Observability and Debugging — Metrics, Profiling, and Pathology Diagnosis

> **Layer:** L8. **Prerequisites:** [Production_Architecture](15_Production_Architecture.md), [vLLM_Internals](09_vLLM_Internals.md), [Batching_and_Scheduling](03_Batching_and_Scheduling.md). **Hands off to:** [Production_Architecture](15_Production_Architecture.md).

---

## 0. Why This Page Exists

An LLM serving cluster is a stochastic pipeline with failure modes absent from traditional web serving. A single straggler GPU in a tensor-parallel group stalls every request in the batch. A KV cache eviction storm can spike TTFT by 10x without any change in request rate. A prefix cache miss forces redundant prefills that saturate compute. None of these pathologies are visible from HTTP error codes or CPU metrics alone.

This page covers the complete observability and debugging stack for production LLM inference: latency metrics (TTFT, ITL, TPOT, prefill/decode breakdown), GPU telemetry (DCGM), profiling (Nsight Systems, Nsight Compute), a structured debugging flow for nine common pathologies, and the Prometheus + Grafana observability stack with alerting rules.

### The four invariants

1. **Measure queueing separately.** TTFT includes time waiting for admission and prefill. The time between streamed outputs depends on both scheduling and execution.
2. **GPU utilization $\neq$ inference efficiency** — 98% SM occupancy during an AllReduce stall means 98% of the GPU is doing no useful work.
3. **Test a bottleneck hypothesis.** Compare the request timeline with scheduler, queue, and device data from the same interval.
4. **P95/P99 latency is the metric that matters** — mean latency hides tail pathologies that degrade user experience.

---

## 1. Core Latency Metrics

### 1.1 Definitions

| Metric | Abbreviation | Definition | Units |
|--------|-------------|------------|-------|
| Time To First Token | TTFT | Wall-clock from request arrival to first token emitted | ms |
| Inter-Token Latency | ITL | In vLLM 0.36, a gap between successive streamed output events | ms |
| Time Per Output Token | TPOT | Elapsed time after the first token divided by remaining output tokens | ms/token |
| End-to-End Latency | E2E | Wall-clock from request arrival to last token emitted | ms |
| Prefill Time | $T_p$ | Time computing the prefill forward pass | ms |
| Decode Time | $T_d$ | Time in autoregressive decode steps | ms |
| Throughput | $\Phi$ | Total output tokens/sec across all requests | tok/s |

### 1.2 Relationships

Use the same clock and request boundary for every timestamp. For $N_{\text{out}}>1$,

$$\text{TPOT}=\frac{\text{E2E}-\text{TTFT}}{N_{\text{out}}-1}.$$

The first token is already included in TTFT. The remaining duration can include scheduling delays as well as GPU compute. In vLLM 0.36.0, the request histogram records zero for outputs of length zero or one, while `vllm bench serve` excludes those requests from its TPOT statistics. [vLLM 0.36.0 latency definitions](https://github.com/vllm-project/vllm/blob/v0.36.0/docs/usage/metrics.md)

### 1.3 Prefill vs Decode Breakdown

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TD
    REQ["Request arrives"]:::t0
    QUEUE["Queue wait"]:::t1
    PREFILL["Prefill<br/>(compute-bound)"]:::t2
    FIRST["First token"]:::t3
    DECODE["Decode loop<br/>(memory-bound)"]:::t4
    LAST["Last token"]:::t5
    REQ --> QUEUE --> PREFILL --> FIRST --> DECODE --> LAST
    classDef t0 fill:#fecaca,stroke:#991b1b,color:#000
    classDef t1 fill:#fde68a,stroke:#b45309,color:#000
    classDef t2 fill:#bbf7d0,stroke:#15803d,color:#000
    classDef t3 fill:#bae6fd,stroke:#0369a1,color:#000
    classDef t4 fill:#c7d2fe,stroke:#4338ca,color:#000
    classDef t5 fill:#fbcfe8,stroke:#9d174d,color:#000
```

| Phase | Regime | Bottleneck | Scales with |
|-------|--------|------------|-------------|
| Prefill | Compute-bound | FLOPS (tensor cores) | Prompt length, batch size |
| Decode | Memory-bound | HBM bandwidth | Model size, KV cache size |
| Queue | I/O-bound | Scheduler capacity | Request rate, concurrency limit |
| KV transfer | Network-bound | NVLink / IB bandwidth | Sequence length, TP degree |

### 1.4 Worked example with bundled tokens

A request arrives at 0 ms. Its three output events arrive at 80, 110 and 170 ms, carrying one, three and two tokens respectively. Assume the response finishes with the final event.

1. TTFT is 80 ms and E2E is 170 ms.
2. The two observed gaps are 30 and 60 ms. Their mean is 45 ms per event.
3. Six tokens were emitted. The request's TPOT is (170 − 80) / (6 − 1) = **18 ms/token**.

Speculative decoding can produce these bundles. For a streaming UI, the 60 ms pause matters even when per-token throughput looks good. Compare request-level percentiles with a latency target defined on requests, and gap percentiles with a target defined on output events.

---

## 2. GPU Telemetry with DCGM

### 2.1 Critical DCGM Fields

NVIDIA's `dcgm-exporter` provides Prometheus-compatible GPU telemetry:

| Metric | DCGM field | Units | Normal (H100 SXM) | Alert threshold |
|--------|-----------|-------|--------------------|-----------------|
| GPU utilization | `DCGM_FI_DEV_GPU_UTIL` | % | 70--98% | < 50% sustained |
| Memory utilization | `DCGM_FI_DEV_MEM_COPY_UTIL` | % | 60--95% | < 40% sustained |
| FB memory used | `DCGM_FI_DEV_FB_USED` | MB | Varies | > 95% of total |
| Power usage | `DCGM_FI_DEV_POWER_USAGE` | W | 300--700 W | > 680 W sustained |
| GPU temperature | `DCGM_FI_DEV_GPU_TEMP` | C | 45--75 C | > 80 C |
| SM clock | `DCGM_FI_DEV_SM_CLOCK` | MHz | 1,830--1,980 | < 1,500 (throttling) |
| ECC single-bit | `DCGM_FI_DEV_ECC_SBE_VOL_TOTAL` | count | 0 | > 0 (investigate) |
| ECC double-bit | `DCGM_FI_DEV_ECC_DBE_VOL_TOTAL` | count | 0 | > 0 (immediate action) |
| NVLink CRC errors | `DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_L` | count | 0 | > 0 |

### 2.2 Utilization Caveat

`DCGM_FI_DEV_GPU_UTIL` reports the fraction of time at least one SM was active. During an AllReduce, all SMs wait at barriers — utilization reads 98% but useful throughput is near zero. DCGM cannot distinguish "SM active doing math" from "SM active doing barriers." Tensor-core utilization requires Nsight profiling (Section 4).

### 2.3 Thermal Throttling

When GPU temperature exceeds 80 C, the driver reduces SM clock:

$$\text{Throughput loss} = 1 - \frac{f_{\text{clock}}}{f_{\text{base}}} \approx 1 - \frac{1500}{1830} \approx 18\% \text{ on H100}$$

### 2.4 ECC Errors

Single-bit ECC errors are corrected in hardware; a few per day is normal for HBM. Double-bit ECC errors are uncorrectable and corrupt inference outputs. A DBE means: drain the GPU, restart, and schedule hardware replacement if persistent.

---

## 3. Application-Level Metrics

### 3.1 Choose the series for the question

These examples target the Prometheus endpoint in **vLLM 0.36.0**. Confirm the series exported by the running server and filter by model or deployment when the endpoint serves several. [Metric definitions](https://github.com/vllm-project/vllm/blob/v0.36.0/docs/usage/metrics.md) · [Counter implementation](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/metrics/loggers.py)

| Question | Series | Interpretation |
|---|---|---|
| Is demand queueing? | `vllm:num_requests_waiting` and `vllm:num_requests_running` | Gauges of waiting and running requests |
| Is the KV pool full? | `vllm:kv_cache_usage_perc` | Fraction from 0 to 1 |
| Are requests being preempted? | `vllm:num_preemptions_total` | Counter, use a rate or increase |
| How fast is output? | `vllm:generation_tokens_total` | Counter, use a rate for tokens/s |
| How long are visible gaps? | `vllm:inter_token_latency_seconds` | Histogram of streamed event gaps |

### 3.2 Histogram Quantile Queries

Compute the rate of each bucket before aggregating. Preserve the bucket boundary `le`. Group by instance to find a straggler, or aggregate the buckets across matching replicas for a fleet percentile.

```promql
# P99 TTFT by instance, seconds
histogram_quantile(0.99,
  sum by (le, instance) (rate(vllm:time_to_first_token_seconds_bucket[5m])))

# P95 per-request TPOT by instance, seconds
histogram_quantile(0.95,
  sum by (le, instance) (rate(vllm:request_time_per_output_token_seconds_bucket[5m])))
```

### 3.3 KV Cache Utilization

High occupancy alone can indicate useful resident prefixes. Check preemptions, queueing and local prefix reuse over the same interval. For a nonzero query count, compute the fraction of queried tokens that hit locally.

```promql
sum by (instance) (rate(vllm:prefix_cache_hits_total[5m]))
/
sum by (instance) (rate(vllm:prefix_cache_queries_total[5m]))
```

For 900 hits among 1,000 queried tokens on one replica and 10 among 100 on another, the combined token hit rate is 910/1,100 ≈ 82.7%. Averaging the two replica percentages gives 50%, which weights idle and busy replicas equally. External cache lookups have separate counters.

---

## 4. Nsight Profiling

### 4.1 Nsight Systems — Timeline Analysis

Nsight Systems (`nsys`) provides a system-wide timeline showing kernel launches, memory copies, and API calls. It answers: *where does the time go?*

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TB
    subgraph NSYS["Nsight Systems Timeline"]
        direction TB
        subgraph GPU0["GPU 0"]
            K1["GEMM kernel"]:::k
            G1["GPU idle gap"]:::gap
            K2["AllReduce kernel"]:::k2
            K3["Attention kernel"]:::k
        end
        subgraph CPU["CPU thread"]
            L1["dispatch"]:::cpu
            L2["NCCL launch"]:::cpu
            L3["dispatch"]:::cpu
        end
        L1 --> K1 --> G1 --> L2 --> K2
    end
    classDef k fill:#bbf7d0,stroke:#15803d,color:#000
    classDef k2 fill:#fde68a,stroke:#b45309,color:#000
    classDef gap fill:#fecaca,stroke:#991b1b,color:#000
    classDef cpu fill:#bae6fd,stroke:#0369a1,color:#000
```

**Key analysis steps:**

1. **Measure GPU idle gaps.** Gaps between kernels indicate CPU-side overhead. Gaps > 10 us per step accumulate to 10 ms over 1,000 decode steps.
2. **Identify kernel duration distribution:**

| Kernel | Fraction of step time | Notes |
|--------|----------------------|-------|
| GEMM (QKV, MLP) | 30--50% | Memory-bound |
| Attention (decode) | 20--40% | Memory-bound, reads KV cache |
| AllReduce (TP) | 10--30% | Network-bound, scales with TP |
| Activation / misc | 5--10% | SiLU, residual, layernorm |

3. **Quantify AllReduce overhead.** In TP=8, each step includes two AllReduce ops. If AllReduce exceeds 30% of step time, consider reducing TP degree.

**Profiling command:**

```bash
nsys profile --trace=cuda,nvtx,osrt,nvml \
  --output=vllm_inference --duration=30 --pid=$(pgrep -f "vllm")
```

### 4.2 Nsight Compute — Kernel-Level Analysis

Nsight Compute (`ncu`) profiles individual kernels with hardware counters. It answers: *why is this kernel slow?*

Key metrics from the roofline section:

| Metric | Meaning | Target |
|--------|---------|--------|
| SM occupancy | Active warps / max warps per SM | > 50% |
| Achieved FLOPs | Actual FLOP throughput | Compare to roofline |
| Memory throughput | Actual HBM bandwidth utilization | > 80% of spec |
| Stall reasons | Long scoreboard, barrier, not selected | Quantifies bottleneck |

### 4.3 Roofline Check

For decode-step GEMM on H100 SXM with Llama-3-70B FP16, arithmetic intensity = 1 FLOP/byte vs the ridge point of 295 FLOP/byte. The roofline peak is 3.35 TFLOPS (0.3% of peak compute). If `ncu` reports significantly below this, the kernel has a secondary bottleneck (low occupancy, bank conflicts, or launch overhead).

---

## 5. Pathology Diagnosis

### 5.1 Debugging Flow

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TD
    SYM["Symptom observed"]:::s0
    SYM --> CHECK{"Which metric<br/>is elevated?"}
    CHECK -->|TTFT high| P1["High TTFT<br/>(prefill pathology)"]:::s1
    CHECK -->|ITL high| P2["High ITL<br/>(decode pathology)"]:::s2
    CHECK -->|ITL jitter| P3["ITL variance<br/>(scheduling)"]:::s3
    CHECK -->|Throughput low| P4["Low throughput<br/>(capacity)"]:::s4

    P1 --> P1A{"Queue depth?"}
    P1A -->|High| P1Q["Queueing bottleneck<br/>→ add prefill replicas"]
    P1A -->|Low| P1B{"GPU compute util?"}
    P1B -->|High| P1C["Prefill compute-bound<br/>→ chunked prefill"]
    P1B -->|Low| P1D["Prefix cache misses<br/>→ enable APC, warm cache"]

    P2 --> P2A{"Cache usage?"}
    P2A -->|High| P2C["KV cache pressure<br/>→ reduce concurrency"]
    P2A -->|Low| P2B{"GPU temp?"}
    P2B -->|High| P2T["Thermal throttling<br/>→ fix cooling"]
    P2B -->|Normal| P2D{"Straggler GPU?"}
    P2D -->|Yes| P2S["TP imbalance<br/>→ check NVLink errors"]
    P2D -->|No| P2N["Network congestion<br/>→ check IB bandwidth"]

    classDef s0 fill:#fecaca,stroke:#991b1b,color:#000
    classDef s1 fill:#fde68a,stroke:#b45309,color:#000
    classDef s2 fill:#bbf7d0,stroke:#15803d,color:#000
    classDef s3 fill:#bae6fd,stroke:#0369a1,color:#000
    classDef s4 fill:#c7d2fe,stroke:#4338ca,color:#000
```

### 5.2 Pathology Catalog

#### Pathology 1: High TTFT — Prefill Bottleneck

**Symptoms:** P99 TTFT > 2x P50, `vllm:num_requests_waiting` consistently > 0.

**Root cause:** Prefill compute saturated. Each request requires $2P \times S_p$ FLOPs; high request rate with long prompts exhausts tensor cores.

**Diagnosis:** `DCGM_FI_DEV_GPU_UTIL` > 90% during spike, rising queue depth, high TTFT only on long-prompt requests.

**Remediation:** Enable chunked prefill, add dedicated prefill replicas, or increase concurrent prefill limit.

#### Pathology 2: High ITL — Decode Bottleneck

**Symptoms:** P95 ITL > 1.5x P50, sustained high TPOT.

**Root cause:** Decode is HBM-bandwidth-bound. Over-large KV cache or excess batch size drops throughput.

**Diagnosis.** Correlate high `vllm:kv_cache_usage_perc` with preemptions and measured bandwidth. Inspect per-step batch size and context length.

**Remediation:** Reduce `max_num_seqs`, enable KV cache compression ([Modern_KV_Compression](02_Modern_KV_Compression.md)), or use quantized model (FP8/INT4) to free HBM.

#### Pathology 3: KV pressure and preemptions

If TTFT and ITL spike together, inspect `rate(vllm:num_preemptions_total[5m])`. Recomputed prefixes can increase queueing and consume another prefill. Repeat the same trace at lower concurrency and compare preemptions, TTFT and throughput before changing the memory budget.

#### Pathology 4: Prefix Cache Misses

A low hit ratio can reflect changed history or a missing block. Compare consecutive tokenized prompts and compute their longest shared prefix before investigating capacity. [Worked rewrite and eviction trace](11_Agentic_Inference.md#24-diagnose-a-miss-before-adding-memory)

#### Pathology 5: Straggler GPUs

**Symptoms:** ITL 2--5x higher than expected for TP config, inconsistent per-step latency.

**Root cause:** One GPU in the TP group is slower (thermal throttle, hardware defect, NVLink degradation). AllReduce waits for the slowest.

**Diagnosis:** `DCGM_FI_DEV_SM_CLOCK` 20%+ lower on one GPU, `DCGM_FI_DEV_GPU_TEMP` 10+ C higher, asymmetric `nccl-test` latency, NVLink CRC errors on the straggler.

**Remediation:** Fix cooling, RMA if NVLink errors persist, temporarily reduce TP degree to isolate.

#### Pathology 6: Network Congestion (Multi-Node TP)

**Symptoms:** Correlated ITL spikes across all requests, NCCL timeout errors, high AllReduce duration in Nsight.

**Root cause:** IB fabric shared with training/storage traffic inflates AllReduce latency.

**Diagnosis:** `ibqueryerrors` shows errors, `ibwritebw` below 80% line rate, AllReduce > 5 ms in Nsight.

**Remediation:** Dedicate IB links to inference, prefer single-node TP with pipeline parallelism across nodes, enable adaptive routing.

---

## 6. Observability Stack

### 6.1 Architecture

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TD
    subgraph INFERENCE["Inference Cluster"]
        VLLM["vLLM instances<br/>/metrics"]:::app
        DCGM["dcgm-exporter<br/>/metrics"]:::gpu
    end
    subgraph MONITORING["Monitoring"]
        PROM["Prometheus<br/>5s scrape"]:::mon
        GRAF["Grafana<br/>4-row dashboard"]:::mon
        ALERT["Alertmanager"]:::mon
    end
    VLLM --> PROM
    DCGM --> PROM
    PROM --> GRAF
    PROM --> ALERT
    classDef app fill:#bbf7d0,stroke:#15803d,color:#000
    classDef gpu fill:#fde68a,stroke:#b45309,color:#000
    classDef mon fill:#c7d2fe,stroke:#4338ca,color:#000
```

The 5-second scrape interval is critical: LLM scheduling operates at sub-second timescales, and the default 15-second Prometheus interval aliases fast preemption spikes.

### 6.2 Grafana Dashboard Layout

**Row 1 — Request Latency (SLA):** TTFT P50/P95/P99, TPOT P50/P95/P99, E2E P50/P95/P99, request rate. All from `histogram_quantile` over vLLM histogram metrics.

**Row 2 — KV Cache and Scheduling:** `gpu_cache_usage_perc` gauge, running/waiting/swapped stacked area, preemption rate bar gauge, prefix cache hit rate gauge.

**Row 3 — GPU Health:** Per-GPU utilization heatmap, FB memory bar chart, temperature gauge, power draw line chart.

**Row 4 — Throughput:** Output tok/s line, tokens per iteration, goodput ratio (output tokens / total tokens).

### 6.3 Distributed Tracing

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
sequenceDiagram
    autonumber
    participant LB as Load Balancer
    participant API as API Gateway
    participant SCHED as Scheduler
    participant WORKER as Worker (Prefill + Decode)
    LB->>API: request (trace_id)
    Note over API: tokenize: ~2 ms
    API->>SCHED: enqueue
    Note over SCHED: queue wait: variable
    SCHED->>WORKER: allocate + forward
    Note over WORKER: prefill: ~80 ms
    Note over WORKER: decode steps: ~22 ms each
    WORKER->>API: stream tokens
    API->>LB: response stream
```

Each span records timing for its stage. vLLM supports OpenTelemetry export via `--otlp-endpoint` to Jaeger or Tempo backends.

### 6.4 Alerting Rules

| Alert | Condition | Severity | Runbook |
|-------|-----------|----------|---------|
| `HighTTFTP99` | P99 TTFT > 5s for 2 min | warning | Check prefill saturation, queue depth |
| `HighITLP95` | P95 ITL > 100 ms for 2 min | warning | Check KV cache, throttling, TP imbalance |
| `KVCachePressure` | Cache usage > 90% for 1 min | warning | Reduce concurrency or increase capacity |
| `PreemptionStorm` | Preemption rate > 10/min for 1 min | critical | Reduce `max_num_seqs` immediately |
| `GPUThermalThrottle` | SM clock < 1.5 GHz for 2 min | critical | Check cooling, fan speed |
| `ECCDoubleBitError` | Any DBE in 5 min | critical | Drain GPU, schedule replacement |
| `NVLinkErrors` | Any CRC error in 5 min | critical | Check cable seating, schedule replacement |
| `LowPrefixCacheHitRate` | Hit rate < 30% for 10 min | info | Check APC config, prefix diversity |

---

## 7. Log-Based Diagnostics

vLLM logs contain structured patterns for debugging:

| Log pattern | Meaning | Action |
|-------------|---------|--------|
| `Preemption forced` | KV cache eviction | Check cache pressure |
| `Swapping out request` | KV moved to CPU | Reduce concurrency |
| `prefix cache miss` | Shared prefix not found | Check APC config |
| `NCCL timeout` | AllReduce failed | Check network, straggler |
| `OOM during graph capture` | CUDA graph alloc failed | Reduce `gpu_memory_utilization` |
| `Scheduler output: 0 running` | No active requests | Check request routing |

---

## 8. Summary

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TD
    subgraph METRICS["Metrics Layer"]
        TTFT["TTFT / TPOT"]
        CACHE["Cache Usage"]
    end
    subgraph TELEMETRY["Telemetry Layer"]
        DCGM_M["DCGM<br/>GPU health"]
        VLLM_M["vLLM<br/>scheduling"]
    end
    subgraph PROFILING["Profiling Layer"]
        NSYS["Nsight Systems<br/>timeline"]
        NCU["Nsight Compute<br/>kernel-level"]
    end
    subgraph ACTION["Action"]
        DIAG["Pathology<br/>diagnosis"]
        FIX["Remediation"]
    end
    METRICS --> DIAG
    TELEMETRY --> DIAG
    PROFILING --> DIAG
    DIAG --> FIX
```

The observability hierarchy operates in layers:

1. **Metrics first** — TTFT, ITL, E2E, cache usage tell you *what* is wrong.
2. **Telemetry second** — DCGM, vLLM scheduling state tell you *where*.
3. **Profiling third** — Nsight and tracing tell you *why*.
4. **Remediation last** — config changes, hardware fixes, scaling adjustments.

Several causes can coexist. Verify the proposed fix against the same trace and latency objective.

---

## 9. Numbers to Memorize

| Quantity | Value | Why it matters |
|---|---|---|
| Prometheus scrape interval | **5 s** (not the 15 s default) | 15 s aliases sub-second preemption spikes |
| H100 thermal-throttle point | **80 °C** → ~**18%** throughput loss (1.5/1.83 GHz) | the most common silent ITL regression |
| DCGM GPU-util normal / alert | 70–98% / **< 50% sustained** | but "util" counts barrier spins (§2.2) |
| Power normal / alert (H100 SXM) | 300–700 W / **> 680 W** | power-cap throttle precursor |
| SM clock normal / throttled (H100 SXM) | ~1.83 GHz / ~1.5 GHz | same clock swing as the thermal-throttle line above |
