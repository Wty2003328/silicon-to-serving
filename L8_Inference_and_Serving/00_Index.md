# L8 — Inference & Serving

> The capstone layer. Every hardware constraint (L0-L3), every kernel optimization (L5), every architectural decision (L6), and every training choice (L7) converges here: the production inference system that serves millions of requests per day. L8 covers the full serving stack from KV cache management through scheduling, disaggregation, framework internals, orchestration, observability, and production architecture.

---

## Scope of this layer

L8 covers **inference and serving systems** for large language models.

1. **KV cache** — layout, memory math, PagedAttention, prefix caching, radix tree, offloading.
2. **KV compression** — MLA, KIVI, StreamingLLM, H2O, SnapKV, Quest.
3. **Batching and scheduling** — continuous batching, chunked prefill, admission control, preemption.
4. **Speculative decoding** — vanilla, self-speculation, Medusa, EAGLE, acceptance rate math.
5. **Prefill/decode disaggregation** — motivation, architecture, KV transfer, benchmarks.
6. **Long context engineering** — YaRN, LongRoPE, iRoPE, NSA, MoBA, ring attention, chunked prefill.
7. **Multimodal inference** — image token budgets, Janus-Pro, Molmo 3 grounding, audio and video.
8. **Inference frameworks** — vLLM, SGLang, TensorRT-LLM, NVIDIA Dynamo, llm-d, TGI feature comparison.
9. **vLLM internals** — engine architecture, scheduler, workers, executor, block manager, APC.
10. **Disaggregated serving** — Mooncake, DistServe, Splitwise, Sarathi-Serve, NVIDIA Dynamo, llm-d.
11. **Agentic inference** — multi-turn traces, cache misses, tool calls, task-level objectives.
12. **GPU multi-tenancy** — MIG, MPS, time slicing, isolation and interference.
13. **Kubernetes and orchestration** — device plugins, DRA, topology-aware scheduling and autoscaling.
14. **Observability and debugging** — TTFT, ITL, TPOT, Prometheus, DCGM and Nsight.
15. **Production architecture** — capacity planning, cost modeling and failure modes.

## December 2026 exercises

1. [Calculate a compressed cache](02_Modern_KV_Compression.md#6-mla-at-serving-time), then [check whether it fits](06_Long_Context_Engineering.md#9-memory-math-at-extreme-sequence-lengths).
2. [Amortize a host fetch with Coda](01_KV_Cache.md#68-coda-and-the-cost-of-one-verification) and [check the cost of MoE verification](04_Speculative_Decoding.md#76-how-many-experts-does-verification-touch).
3. [Trace four scheduling iterations](03_Batching_and_Scheduling.md#13-complete-worked-example-with-arrivals), [find the exposed handoff delay](05_Prefill_Decode_Disaggregation.md#11-slo-accounting-with-transfer-overhead) and [size prefill replicas](10_Disaggregated_Serving_2025.md#how-many-prefill-pods-do-we-need).
4. [Check framework versions](08_Inference_Frameworks.md#release-snapshot-for-2026-12-27), [diagnose prefix misses](11_Agentic_Inference.md#24-diagnose-a-miss-before-adding-memory) and [interpret bundled output events](14_Observability_and_Debugging.md#14-worked-example-with-bundled-tokens).

---

## Pages (read in order)

1. [KV_Cache](01_KV_Cache.md)
2. [Modern_KV_Compression](02_Modern_KV_Compression.md)
3. [Batching_and_Scheduling](03_Batching_and_Scheduling.md)
4. [Speculative_Decoding](04_Speculative_Decoding.md)
5. [Prefill_Decode_Disaggregation](05_Prefill_Decode_Disaggregation.md)
6. [Long_Context_Engineering](06_Long_Context_Engineering.md)
7. [Multimodal_Inference](07_Multimodal_Inference.md)
8. [Inference_Frameworks](08_Inference_Frameworks.md)
9. [vLLM_Internals](09_vLLM_Internals.md)
10. [Disaggregated_Serving_2025](10_Disaggregated_Serving_2025.md)
11. [Agentic_Inference](11_Agentic_Inference.md)
12. [GPU_Multitenancy](12_GPU_Multitenancy.md)
13. [Kubernetes_and_Orchestration](13_Kubernetes_and_Orchestration.md)
14. [Observability_and_Debugging](14_Observability_and_Debugging.md)
15. [Production_Architecture](15_Production_Architecture.md)

---

## Reading order

Algorithmic foundations first: KV_Cache → Modern_KV_Compression → Batching_and_Scheduling → Speculative_Decoding → Prefill_Decode_Disaggregation → Long_Context_Engineering → Multimodal_Inference.

Then systems: Inference_Frameworks → vLLM_Internals → Disaggregated_Serving → Agentic_Inference → GPU_Multitenancy → Kubernetes → Observability → Production_Architecture.
