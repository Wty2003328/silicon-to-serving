# Kubernetes and Orchestration — GPU Scheduling, MIG, and Autoscaling

> **Layer** L8. **DRA and serving release review** 2026-12-27.
> **Prerequisites:** [Rack_Scale_Design](../L4_Systems_and_Interconnects/02_Rack_Scale_Design.md), [Inference_Frameworks](08_Inference_Frameworks.md), [Production_Architecture](15_Production_Architecture.md).
> **Hands off to:** [Observability_and_Debugging](14_Observability_and_Debugging.md).

---

## 0. Why this page exists

Every concept in the preceding layers — NVLink topology, HBM bandwidth, tensor parallelism, KV cache sizing, batching strategies — must be *deployed* onto physical hardware in a way that is reproducible, elastic, fault-tolerant, and observable. That deployment substrate is almost always Kubernetes. This page covers the machinery that makes GPUs first-class citizens in a Kubernetes cluster: how the scheduler discovers them, how they are partitioned (MIG), how topology-aware placement avoids silent performance collapse, how autoscaling copes with the uniquely slow cold-start of LLM replicas, and how purpose-built orchestrators (llm-d, OME) extend vanilla K8s with model-aware scheduling.

Four invariants frame the discussion:

1. A device plugin or DRA driver exposes GPUs and other specialized hardware to Kubernetes.
2. The network topology can change collective latency even with an identical GPU count.
3. Weight loading and warm-up delay the response to an increase in demand.
4. The working set includes weights, KV and runtime allocations. Check whether all three fit at the target concurrency.

---

## 1. The NVIDIA GPU Operator

### 1.1 Role and Scope

The GPU Operator is a Helm-chart meta-controller that installs and manages the full GPU software stack on every node in the cluster. Without it, fleet management of GPU drivers, container runtimes, and monitoring agents is a manual, error-prone process that does not scale beyond a handful of nodes.

Components managed by the operator:

| Component | Function | Runs as |
|---|---|---|
| NVIDIA driver | Kernel module, CUDA userspace libraries | DaemonSet |
| Container Toolkit | Runtime hook exposing GPUs to containerd/CRI-O | DaemonSet |
| Device plugin | Advertises `nvidia.com/gpu` to kubelet | DaemonSet |
| DCGM exporter | Prometheus metrics for GPU health, utilization, memory | DaemonSet |
| MIG manager | Configures MIG profiles per node | DaemonSet |
| GPU Feature Discovery | Labels nodes with GPU model, driver version, CUDA version | DaemonSet |
| Node Feature Discovery | Labels nodes with CPU topology, NUMA, PCIe tree | DaemonSet |
| Validator | Post-install sanity check (`nvidia-smi`, CUDA sample) | Job |

The operator reconciles continuously: if a node's driver is accidentally removed, the operator re-installs it; if the device plugin crashes, it is restarted by the K8s controller manager.

### 1.2 Upgrade Lifecycle

Driver upgrades are the most dangerous operation. The operator performs a rolling update:

1. Cordon the node (mark unschedulable).
2. Evict GPU workloads (respecting `PodDisruptionBudget`).
3. Unload the old kernel module.
4. Install the new driver and kernel module.
5. Run the validation container.
6. If validation passes, uncordon the node.
7. If validation fails, leave the node cordoned and alert.

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TD
    START[Operator detects new driver version] --> CORDON[Cordon node]
    CORDON --> DRAIN[Drain GPU pods<br/>respect PDB]
    DRAIN --> UNLOAD[Unload old kernel module]
    UNLOAD --> INSTALL[Install new driver RPM/deb]
    INSTALL --> LOAD[Load new kernel module]
    LOAD --> VALIDATE[Run validation container<br/>nvidia-smi + CUDA sample]
    VALIDATE -->|Pass| UNCORDON[Uncordon node]
    VALIDATE -->|Fail| ALERT[Alert + leave cordoned]
    UNCORDON --> DONE[Scheduler places new pods]
    ALERT --> ROLLBACK[Manual rollback<br/>pin Helm version]
```

**Driver–CUDA compatibility.** Every CUDA toolkit version requires a minimum driver version. The operator enforces this via a compatibility matrix embedded in its Helm values. A mismatch between operator version and the host OS kernel can block the upgrade entirely — the kernel module build fails. Always verify the operator's supported OS matrix before upgrading.

**Rollback strategy.** Pin a known-good operator version in the Helm release. If a driver causes regressions (spurious CUDA errors, NVLink instability), revert the Helm release:

$$
\text{Rollback command: } \texttt{helm rollback gpu-operator <revision>}
$$

### 1.3 Resource Advertising Flow

The device plugin is the bridge between physical GPUs and the Kubernetes scheduler. Its operation proceeds in four phases:

1. **Discovery.** On startup, the plugin enumerates all GPUs via NVML (`nvidia-smi -a`).
2. **Advertising.** The plugin registers with kubelet, exposing `nvidia.com/gpu` as an extended resource with a quantity equal to the number of GPUs on the node.
3. **Allocation.** When the scheduler places a pod requesting `nvidia.com/gpu: N`, kubelet calls the plugin's `Allocate()` gRPC. The plugin returns the device IDs of N GPUs and configures the container's CUDA_VISIBLE_DEVICES environment variable.
4. **Exclusive allocation.** By default, each GPU is assigned to at most one pod. The plugin tracks allocations and refuses to over-subscribe.

```yaml
# Minimal pod requesting one GPU
apiVersion: v1
kind: Pod
metadata:
  name: gpu-test
spec:
  containers:
  - name: cuda
    image: nvidia/cuda:12.6.0-base-ubuntu22.04
    command: ["nvidia-smi"]
    resources:
      limits:
        nvidia.com/gpu: 1
```

In the exclusive device-plugin configuration, the runtime makes the allocated GPU visible to the container. Configured sharing changes the meaning of an advertised replica. This manifest uses a GPU limit. Kubernetes uses it as the request when the request is omitted. [Kubernetes GPU scheduling](https://kubernetes.io/docs/tasks/manage-gpus/scheduling-gpus/)

### 1.4 Device allocation and container injection

Device allocation selects a device for the workload. Container Device Interface (CDI) can then describe the edits needed to expose that device inside the container. With the NVIDIA device plugin, inspect the configured `deviceListStrategy` to see how allocated device identifiers reach the runtime. The Pod can still request an integer GPU count. [NVIDIA device plugin v0.20.2](https://github.com/NVIDIA/k8s-device-plugin/releases/tag/v0.20.2) · [Plugin configuration](https://github.com/NVIDIA/k8s-device-plugin)

### 1.5 DRA in Kubernetes 1.38

Dynamic Resource Allocation (DRA) lets drivers publish device inventory through `ResourceSlice` objects. A `DeviceClass` describes eligible devices. A `ResourceClaim` records a workload's requirements and its allocation. Since 1.37 a class can also specify an `extendedResourceName` so a matching integer resource request can use DRA. [Kubernetes DRA updates](https://kubernetes.io/blog/2026/09/03/kubernetes-v1-37-dra-updates/)

Two scheduling mechanisms became stable with Kubernetes 1.38 on December 16, 2026. Consider separate toy driver configurations. [Release announcement](https://kubernetes.io/blog/2026/12/16/kubernetes-v1-38-release/) · [Capacity and partitioning semantics](https://kubernetes.io/docs/concepts/resource-management/dynamic-resource-allocation/capacity-sharing/)

1. **Partitionable devices.** The driver advertises a whole GPU and two half-device alternatives. All three draw from the same eight memory units. The whole consumes eight and each half consumes four. Allocating the first half leaves four, so only the second half can fit. Releasing both halves permits the whole-device choice again.
2. **Consumable capacity.** A driver exposes a shareable device with 24 GiB available to claims. Under a policy accepting 1 GiB increments, claims for 10 GiB and 12 GiB leave 2 GiB. A third claim for 4 GiB must wait or select another device. The scheduler enforces the count. The driver and runtime determine how allocations are isolated.
3. **Check the installed driver.** The GPU Operator 26.7 guide for NVIDIA DRA driver v0.5.1 lists dynamic MIG creation and consumable shares as Alpha options. A cluster can thus have a stable scheduling API while requiring opt-in driver features. Kubernetes also has a separate Alpha extension for **shared consumable capacity** across logical devices. [NVIDIA driver support](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/26.7/dra-intro-install.html) · [Shared counters](https://kubernetes.io/docs/concepts/resource-management/dynamic-resource-allocation/capacity-sharing/)

---

## 2. MIG — Multi-Instance GPU

### 2.1 Hardware-Isolated Partitioning

A100, H100, and B200 GPUs support Multi-Instance GPU (MIG), which partitions a single physical GPU into hardware-isolated slices. Each slice receives a dedicated portion of:

- **Streaming multiprocessors (SMs)** — compute units, statically assigned.
- **HBM** — memory controllers and address space, statically partitioned.
- **L2 cache** — partitioned so one instance cannot evict another's data.
- **NVDEC/NVJPG** — media engines, shared or partitioned by profile.

For an H100 80 GB, the `3g.40gb` and `4g.40gb` profiles each have four of eight memory slices, but the second has an additional compute slice. A model with 70 billion one-byte weights requires about 70 GB before KV and runtime reserves, so either 40 GB profile would require a different weight layout or sharding strategy. See the [profile and packing calculation](12_GPU_Multitenancy.md#2-mig-mechanics) and [NVIDIA profile reference](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/latest/supported-mig-profiles.html).

The GPU operator's MIG manager configures profiles declaratively per node via a `ConfigMap`:

```yaml
apiVersion: v1
kind: ConfigMap
metadata:
  name: mig-partition-config
data:
  config.yaml: |
    version: v1
    mig-configs:
      all-1g.10gb:
        - devices: all
          mig-enabled: true
          mig-devices:
            1g.10gb: 7
```

When this configuration is selected for compatible H100 80 GB devices and MIG Manager has applied it, each GPU has seven instances. Under the device plugin’s `mixed` strategy the corresponding extended resource is `nvidia.com/mig-1g.10gb`. [MIG Manager configuration](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-operator-mig.html)

### 2.2 MIG Throughput Analysis

For a toy single-stream decode that reads all weights once per generated token, assume a bandwidth share proportional to the profile’s memory fraction. This gives a weight-read ceiling.

$$
\text{Tokens/s}_{\text{slice}} = \frac{\text{BW}_{\text{fraction}} \times \text{HBM BW}_{\text{peak}}}{\text{Model size (bytes)}}
$$

For a Llama-3 8B model in FP8 ($\approx$ 8 GB weights) on a `1g.10gb` slice of H100 (HBM BW = 3,350 GB/s, fraction = 0.125):

$$
\text{Tokens/s} = \frac{0.125 \times 3{,}350}{8} \approx 52.3 \text{ tokens/s}
$$

Compare with the full GPU:

$$
\text{Tokens/s}_{\text{full}} = \frac{3{,}350}{8} \approx 418.8 \text{ tokens/s}
$$

Under this model seven slices have a combined ceiling of $7/8$ of the full-device bandwidth, around 366 tokens/s. Real throughput depends on cache traffic, batching, kernel efficiency and whether the runtime fits in the remaining memory.

### 2.3 MIG vs. Time-Slicing vs. MPS

| Property | MIG | Time-slicing | MPS |
|---|---|---|---|
| Isolation | Dedicated SM, HBM and L2 partitions | Shared device over time | Concurrent execution with shared bandwidth |
| Performance predictability | Test under shared power and host load | Depends on co-tenants | Depends on contention and client limits |
| Configuration | Static (requires planning) | Dynamic (per-pod) | Dynamic |
| Over-subscription | No (fixed slices) | Yes (time-quantum sharing) | Yes (cooperative multiprocess) |
| NVLink access | No inter-slice NVLink | Full GPU access | Full GPU access |
| Production suitability | Multi-tenant production | Dev/test only | Same-team batch |

**When to use MIG:** multi-tenant inference hosting many small models; latency-critical workloads requiring guaranteed QoS; development environments where each user gets an isolated slice.

**When not to use MIG:** large-model inference spanning multiple GPUs (MIG slices cannot participate in tensor parallelism); workloads needing NVLink between slices; training jobs that need the full GPU.

### 2.4 MIG Scheduling in Kubernetes

With `migStrategy=mixed`, the device plugin advertises distinct profile names. A Pod can request one such profile.

```yaml
resources:
  limits:
    nvidia.com/mig-1g.10gb: 1
```

The scheduler matches this to nodes that have the requested MIG profile configured. If the MIG configuration on a node changes (e.g., from `all-1g.10gb` to `all-3g.40gb`), existing pods must be drained first — MIG reconfiguration requires all GPU workloads on that node to stop.

---

## 3. Topology-Aware Scheduling

### 3.1 The Problem: Invisible Topology Mismatch

A request for eight GPUs describes a count. It leaves open which switches and links connect those ranks. Collect the GPU topology and benchmark the collective at the message sizes the model actually uses.

**Worked bandwidth estimate.** If a communication step moves 64 MB per rank over a measured 32 GB/s bottleneck, the payload takes 2 ms before start-up or synchronization costs. At 128 GB/s the same bytes take 0.5 ms. Use a consistent direction convention and account for the bytes sent by the selected collective algorithm.

### 3.2 Topology Discovery

Use the node labels exposed by your discovery tools to select candidate nodes. Validate the actual device topology on those nodes before assigning a fabric-domain label.

The `nvidia-smi topo -m` command reveals the actual topology:

```text
      GPU0   GPU1   GPU2   GPU3   GPU4   GPU5   GPU6   GPU7
GPU0    X    NV12   NV12   NV12   NV12   NV12   NV12   NV12
GPU1  NV12     X    NV12   NV12   NV12   NV12   NV12   NV12
...
```

`NV12` denotes a path traversing a bonded set of twelve NVLinks. `SYS` and `NODE` denote different host-interconnect paths. Confirm link generation and measured throughput before inferring a bandwidth.

### 3.3 Topology-Aware Scheduling Strategies

**Pod affinity / anti-affinity.** The simplest approach: label nodes with their NVLink domain and use `podAffinity` to colocate tensor-parallel workers on the same domain.

```yaml
affinity:
  podAffinity:
    requiredDuringSchedulingIgnoredDuringExecution:
    - labelSelector:
        matchLabels:
          app: llama-70b-tp8
      topologyKey: kubernetes.io/hostname
```

Hostname affinity constrains placement relative to matching pods. Verify the assigned GPU IDs and their connectivity within the node. CPU, NIC and GPU NUMA placement also affects host-to-device transfers and RDMA.

### 3.4 Gang Scheduling for Distributed Workloads

A distributed job may need several workers before it can make progress. Admitting part of a group may strand capacity while the remaining workers wait. Track resource quota, placement, and worker readiness independently.

### 3.5 Grove topology constraints

Grove represents a distributed workload as a `PodCliqueSet` with groups of related pods. A cluster administrator maps named topology domains to node labels. The workload specifies its placement constraint, and Grove passes the translated requirement to a compatible scheduler. [Grove topology guide](https://github.com/ai-dynamo/grove/blob/main/docs/user-guide/topology-aware-scheduling.md)

Suppose two fabric domains have six and four free GPUs. An eight-GPU group constrained to one domain must wait even though ten GPUs are free in aggregate. Releasing two more in the first domain makes the placement feasible if the workers also fit the individual nodes.

### 3.6 Routing after placement

Once the pods are ready, a request router can choose among eligible replicas using load and prefix locality. See the [Dynamo 1.8.0 routing calculation](08_Inference_Frameworks.md#73-what-is-a-prefix-in-cpu-memory-worth).

---

## 4. Autoscaling for LLM Inference

### 4.1 The Cold-Start Problem

LLM autoscaling is fundamentally different from web-app autoscaling because of cold-start latency. A new LLM replica must:

1. **Load model weights** from storage into GPU HBM.
2. **Initialize CUDA context** and allocate KV cache memory pools.
3. **Warm up** the inference engine (first few inferences are slower due to kernel compilation and cache warming).

Cold-start times by model size and storage tier:

| Model | Weight size (FP8) | Local NVMe | Shared FS (Lustre) | S3 single-stream |
|---|---|---|---|---|
| 8B | 8 GB | ~1 s | ~2 s | ~16 s |
| 70B | 70 GB | ~10 s | ~25 s | ~140 s |
| 405B | 405 GB | ~58 s | ~200 s | ~810 s |
| 1T MoE (FP8) | ~200 GB active | ~29 s | ~80 s | ~400 s |

The Kubernetes Horizontal Pod Autoscaler (HPA) reacts in 15–60 seconds to metric changes, then triggers pod creation. The pod then takes 10–200 seconds to become ready. Total reaction time from traffic spike to new capacity: 25–260 seconds. This is far too slow for latency-critical inference.

### 4.2 Warm Pools and Pre-Staging

The standard mitigation is a **warm pool** — a set of pre-loaded but idle replicas that can begin serving immediately.

Sizing the warm pool requires modeling the traffic spike dynamics:

$$
N_{\text{warm}} = \left\lceil \frac{(S - 1) \cdot R_{\text{baseline}} \cdot T_{\text{start}}}{R_{\text{per\_replica}} \cdot (T_{\text{start}} - T_{\text{ramp}})} \right\rceil
$$

where $S$ is the spike multiplier (e.g., $5\times$), $R_{\text{baseline}}$ is baseline RPS, $R_{\text{per\_replica}}$ is per-replica throughput, $T_{\text{start}}$ is cold-start time, and $T_{\text{ramp}}$ is the acceptable ramp-up time.

**Example.** Baseline 100 RPS, spike to 500 RPS ($S = 5$), per-replica capacity 50 RPS, cold-start 30 s, acceptable ramp-up 10 s:

$$
N_{\text{warm}} = \left\lceil \frac{4 \times 100 \times 30}{50 \times (30 - 10)} \right\rceil = \left\lceil \frac{12{,}000}{1{,}000} \right\rceil = 12
$$

Baseline requires 2 replicas; the warm pool adds 12 for a total of 14 replicas. This is expensive but necessary for SLO compliance.

**Pre-staging weights.** A DaemonSet on every GPU node continuously syncs hot model weights from object storage to local NVMe. When a new replica starts, it reads from local NVMe rather than the network:

```yaml
apiVersion: apps/v1
kind: DaemonSet
metadata:
  name: model-cacher
spec:
  selector:
    matchLabels:
      app: model-cacher
  template:
    spec:
      containers:
      - name: sync
        image: model-cache-sync:latest
        volumeMounts:
        - name: nvme
          mountPath: /models
      volumes:
      - name: nvme
        hostPath:
          path: /mnt/nvme-models
```

### 4.3 Horizontal Pod Autoscaler (HPA) with Custom Metrics

Standard HPA scales on CPU utilization — useless for LLM inference where GPU utilization and queue depth are the relevant signals. HPA v2 supports custom and external metrics:

```yaml
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: llama-70b-hpa
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: llama-70b-vllm
  minReplicas: 2
  maxReplicas: 50
  metrics:
  - type: Pods
    pods:
      metric:
        name: vllm_num_requests_waiting
      target:
        type: AverageValue
        averageValue: "10"
  - type: External
    external:
      metric:
        name: vllm_tpot_p95_seconds
      target:
        type: Value
        value: "0.060"
  behavior:
    scaleUp:
      stabilizationWindowSeconds: 0
      policies:
      - type: Percent
        value: 100
        periodSeconds: 60
    scaleDown:
      stabilizationWindowSeconds: 300
      policies:
      - type: Pods
        value: 1
        periodSeconds: 120
```

**Metric selection guide for LLM inference:**

| Metric | Good for | Caveat |
|---|---|---|
| Queue depth (`num_requests_waiting`) | Reactive scaling, load signal | Must distinguish prefill vs. decode |
| TPOT p95 | Latency SLO enforcement | Noisy at low batch sizes |
| KV cache utilization | Memory pressure signal | Model-specific threshold |
| GPU SM utilization | Compute utilization | Decode is BW-bound, SM% is misleadingly low |
| Requests per second | Throughput-based planning | Requires PromQL aggregation |

### 4.4 KEDA — Event-Driven Autoscaling

KEDA extends HPA with event-driven triggers: scale from Prometheus queries, Kafka lag, cloud queue depth, or any custom source. KEDA can also scale to zero — critical for cost optimization when traffic is bursty.

```yaml
apiVersion: keda.sh/v1alpha1
kind: ScaledObject
metadata:
  name: llama-70b-scaler
spec:
  scaleTargetRef:
    name: llama-70b-vllm
  minReplicaCount: 2
  maxReplicaCount: 50
  cooldownPeriod: 300
  triggers:
  - type: prometheus
    metadata:
      serverAddress: http://prometheus:9090
      metricName: vllm_tpot_p95
      query: |
        histogram_quantile(0.95,
          rate(vllm_request_latency_tpot_seconds_bucket[5m]))
      threshold: "0.060"
  - type: prometheus
    metadata:
      serverAddress: http://prometheus:9090
      metricName: vllm_queue_depth
      query: |
        sum(vllm_num_requests_waiting)
      threshold: "50"
```

KEDA evaluates both triggers and scales if *either* exceeds its threshold. This provides defense-in-depth: even if TPOT is within SLO, a growing queue triggers scale-up before latency degrades.

### 4.5 Autoscaling Stability

A poorly tuned autoscaler oscillates — scaling up, then immediately scaling down, then scaling up again. This is especially damaging for LLM inference because each scale-up triggers a cold start.

**Stability parameters:**

$$
T_{\text{stabilization, up}} = 0 \text{ s (react immediately to load spikes)}
$$

$$
T_{\text{stabilization, down}} = 300\text{--}600 \text{ s (hysteresis to prevent flapping)}
$$

$$
\text{Scale-up rate} = 100\%/60\text{s (double replicas every minute)}
$$

$$
\text{Scale-down rate} = 1 \text{ pod}/120\text{s (remove one pod every 2 minutes)}
$$

The asymmetry is intentional: scale-up is aggressive (cold starts already cost latency, so minimize the number of scale-up events by overshooting slightly), scale-down is conservative (removing a warm replica costs the warm-pool investment).

---

## 5. Model-Aware Scheduling

### 5.1 GPU Memory as the Scheduling Constraint

For LLM inference, the primary resource constraint is not GPU compute but GPU memory (HBM). A model's memory footprint determines how many replicas fit per node:

$$
\text{Memory per replica} = W_{\text{model}} + KV_{\text{cache}} + O_{\text{overhead}}
$$

where $W_{\text{model}}$ is the weight footprint, $KV_{\text{cache}}$ is the allocated KV cache pool, and $O_{\text{overhead}} \approx 1\text{--}2$ GB accounts for CUDA context, activation memory, and framework overhead.

**Packing examples on an H100 (80 GB HBM):**

| Model | Weights (FP8) | KV cache pool | Total per replica | Replicas per H100 |
|---|---|---|---|---|
| 8B | 8 GB | 10 GB | 20 GB | 4 |
| 70B (TP=1, FP8) | 70 GB | — | 70 GB+ | 0 (needs > 80 GB) |
| 70B (TP=2, FP8) | 35 GB/GPU | 15 GB/GPU | 52 GB/GPU | 1 per 2 GPUs |
| 70B (TP=8, FP8) | 8.75 GB/GPU | 5 GB/GPU | 15 GB/GPU | Fits on 1 node (8 GPUs) |

The vanilla K8s scheduler has no awareness of model size. It sees `nvidia.com/gpu: 8` and places one pod, unaware that the pod needs all 8 GPUs for a single model. Model-aware schedulers extend this with additional predicates.

### 5.2 llm-d — LLM-Disaggregated Orchestrator

Kubernetes schedules the worker pods. The llm-d endpoint picker then chooses where an inference request should go among available workers. In a split deployment, the coordinator and sidecar manage the prefill/decode handoff. Version 1.1.0 supports the upstream vLLM and SGLang gRPC protocols in this path. The sidecar holds a streaming response until the prefill outcome is known. [llm-d 1.1.0 release](https://github.com/llm-d/llm-d/releases/tag/v1.1.0)

**Trace a request.** The gateway receives a prompt, the endpoint picker applies flow-control limits, and the accepted request is routed to workers. Compare the [worked queue limit](08_Inference_Frameworks.md#82-bound-the-queue-by-count-and-bytes). If prefill fails, the sidecar can act on that outcome before committing a successful stream. A fleet can therefore need separate dashboards for pending pods, queued requests and in-flight handoffs.

### 5.3 Open Model Engine

OME is a Kubernetes operator that manages model lifecycle and inference deployments. For a capacity estimate, use measured per-replica throughput at the latency objective. A model sustaining six requests/s per replica needs at least four replicas for 19 requests/s before spare capacity. If each requires two GPUs, this is eight GPUs across feasible topology domains. [OME project](https://github.com/ome-projects/ome)

---

## 6. Orchestration Approaches Compared

### 6.1 Landscape

| Platform | Abstraction level | GPU awareness | LLM-specific features | Best for |
|---|---|---|---|---|
| Vanilla K8s + GPU Operator | Pod/Deployment | Device plugin / CDI | None | Simple single-model deploys |
| KServe | InferenceService CRD | GPU resources, autoscaling | Canary, transformers | Platform teams, multi-model |
| KubeRay | RayCluster CRD | Ray-native GPU management | Ray Serve, RLHF pipelines | RLHF, multi-stage pipelines |
| llm-d | Gateway and endpoint picker | Selects among deployed backends | Request routing and split inference | Multi-replica serving |
| Open Model Engine | Model operator | GPU scheduling | Model lifecycle and inference deployment | Kubernetes model serving |
| Run:ai (NVIDIA) | Queue + quota layer | GPU sharing, MIG, fairness | Dynamic quota, oversubscription | Shared multi-tenant clusters |
| Grove | PodCliqueSet | Configured topology domains | Grouped workers and placement constraints | Distributed inference |

### 6.2 Decision Framework

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TD
    START[Choose orchestration] --> Q1{Single model<br/>or multi-model?}
    Q1 -->|Single| Q2{Need prefill/decode<br/>disaggregation?}
    Q1 -->|Multi| Q4{Need SLO enforcement<br/>per model?}
    Q2 -->|Yes| LLM_D[llm-d]
    Q2 -->|No| Q3{Need canary / A/B?}
    Q3 -->|Yes| KSERVE[KServe]
    Q3 -->|No| VANILLA[Vanilla K8s + GPU Operator]
    Q4 -->|Yes| OME[OME or llm-d]
    Q4 -->|No| Q5{Multi-tenant with<br/>fair sharing?}
    Q5 -->|Yes| RUNAI[Run:ai]
    Q5 -->|No| KSERVE2[KServe or KubeRay]
```

### 6.3 KServe InferenceService Pattern

KServe wraps the model deployment in a CRD that handles autoscaling, canary rollouts, and pre/post-processing:

```yaml
apiVersion: serving.kserve.io/v1beta1
kind: InferenceService
metadata:
  name: llama-70b-fp8
spec:
  predictor:
    model:
      modelFormat:
        name: vllm
      runtime: kserve-vllm
      storageUri: "s3://models/llama-70b-fp8"
      resources:
        limits:
          nvidia.com/gpu: 4
    minReplicas: 2
    maxReplicas: 20
    scaleTarget: 10
  transformer:
    containers:
    - name: tokenizer
      image: tokenizer-service:latest
```

KServe adds: scale-to-zero (with serverless Knative), canary traffic splitting between revisions, transformer pipeline (pre/post-processing containers chained before/after the predictor), and pluggable runtimes (vLLM, TensorRT-LLM, ONNX Runtime).

### 6.4 KubeRay for LLM Inference

KubeRay maps Ray Serve applications onto Kubernetes. The key advantage for LLM inference is Ray's fine-grained autoscaling: individual serve replicas (vLLM instances) can be added or removed without creating or destroying Kubernetes pods. A single `RayService` CRD manages:

1. A `RayCluster` (head pod + worker pods with GPUs).
2. A Ray Serve application (multiple inference replicas within the cluster).
3. Autoscaling policies at the Ray level (finer-grained than K8s HPA).

KubeRay excels for RLHF/GRPO pipelines where inference, reward scoring, and training must share the same cluster with low-latency data exchange.

---

## 7. Networking for GPU Workloads

### 7.1 RDMA and GPUDirect in Kubernetes

Training and disaggregated inference require RDMA over InfiniBand or RoCE. The standard pod network (Cilium, Calico) does not support RDMA. The solution:

- **Multus** — attaches multiple network interfaces to each pod.
- **SR-IOV CNI** — exposes virtual functions of physical HCAs as pod network devices.
- **NVIDIA Network Operator** — installs Mellanox drivers, RDMA device plugin, and configures SR-IOV.

```yaml
metadata:
  annotations:
    k8s.v1.cni.cncf.io/networks: rdma-network
spec:
  containers:
  - name: trainer
    resources:
      limits:
        nvidia.com/gpu: 8
        rdma/hca: 1
```

NCCL detects the RDMA interface and uses GPUDirect RDMA for GPU-to-GPU communication, bypassing CPU and host memory. The bandwidth gain:

$$
\text{GPUDirect RDMA}: \text{GPU} \xrightarrow{\text{DMA}} \text{HCA} \xrightarrow{\text{IB/RoCE}} \text{HCA} \xrightarrow{\text{DMA}} \text{GPU}
$$

$$
\text{Without GPUDirect}: \text{GPU} \xrightarrow{\text{PCIe}} \text{CPU} \xrightarrow{\text{memcpy}} \text{HCA} \xrightarrow{\text{IB/RoCE}} \text{HCA} \xrightarrow{\text{memcpy}} \text{CPU} \xrightarrow{\text{PCIe}} \text{GPU}
$$

GPUDirect eliminates two CPU round-trips, reducing latency by ~5–10 $\mu$s per message and freeing CPU cycles for data loading.

### 7.2 Service Mesh Considerations

Istio/Envoy sidecars add 1–3 ms per-hop latency and 5–15% CPU overhead per pod. For streaming inference (SSE/WebSocket), each token traverses the proxy, compounding to measurable TPOT regression.

**Recommendation:** disable sidecar injection on inference pods and handle TLS at the ingress gateway:

```text
metadata:
  annotations:
    sidecar.istio.io/inject: "false"
```

---

## 8. Storage for Model Loading

### 8.1 Weight Loading Performance

The time to load model weights into GPU HBM determines cold-start duration. Options, from fastest to slowest:

| Source | Effective bandwidth | 70B FP8 load time | Operational complexity |
|---|---|---|---|
| Local NVMe (pre-staged) | 7–14 GB/s | 5–10 s | DaemonSet sync required |
| Shared parallel FS (Lustre) | 2–5 GB/s | 14–35 s | CSI driver + tuning |
| S3 multi-stream (64 threads) | 7–12 GB/s | 6–10 s | Requires multi-threaded loader |
| S3 single-stream | 0.3–0.5 GB/s | 140–230 s | Unacceptable for production |
| OCI image (baked weights) | Image pull BW | 60–300 s | Large image layers |

**Recommended pattern.** A DaemonSet pre-stages hot model weights on every GPU node's local NVMe. An init container in each inference pod verifies the local copy and falls back to S3 multi-stream if the local copy is stale or missing.

### 8.2 Checkpoint Storage

Training checkpoints are large ($\sim$2–3× model size with optimizer states) and written infrequently. S3 via CSI driver or shared parallel FS is appropriate. For a 70B model with AdamW:

$$
\text{Checkpoint size} = 70\text{B} \times 2\text{B (BF16 weights)} + 70\text{B} \times 4\text{B} \times 2\text{ (FP32 optimizer)} = 700 \text{ GB}
$$

With FSDP sharded checkpointing, each rank writes $700 / N_{\text{ranks}}$ GB, enabling parallel I/O that saturates the storage system's aggregate bandwidth.

---

## 9. Failure and Recovery

### 9.1 Failure Rate Math

For a cluster with $N$ GPUs, each with per-day failure probability $p$:

$$
P(\text{at least one GPU failure per day}) = 1 - (1 - p)^{N}
$$

With $p = 0.001$ and $N = 1024$:

$$
P = 1 - 0.999^{1024} \approx 1 - e^{-1.024} \approx 0.641
$$

Expect a GPU failure roughly every 1.5 days on a 1024-GPU cluster. For inference, a single GPU failure takes down all colocated replicas (if TP spans the failed GPU). Recovery time:

$$
T_{\text{recovery}} = T_{\text{detect}} + T_{\text{reschedule}} + T_{\text{cold start}}
$$

Typical values: $T_{\text{detect}} \approx 30$ s (K8s health check), $T_{\text{reschedule}} \approx 10$ s, $T_{\text{cold start}} \approx 10\text{--}30$ s. Total: 50–70 s of degraded service per failure.

### 9.2 PodDisruptionBudget

During voluntary disruptions (node upgrades, scale-down), PDBs ensure enough replicas remain available:

```yaml
apiVersion: policy/v1
kind: PodDisruptionBudget
metadata:
  name: inference-pdb
spec:
  minAvailable: "80%"
  selector:
    matchLabels:
      app: llama-70b-vllm
```

Combined with `terminationGracePeriodSeconds: 300` and a pre-stop hook that drains in-flight requests, this ensures SLO compliance during maintenance.

---

## 10. Multi-Tenancy and Fair Sharing

### 10.1 Quota and Isolation

```yaml
apiVersion: v1
kind: ResourceQuota
metadata:
  name: team-a-gpu-quota
  namespace: team-a
spec:
  hard:
    requests.nvidia.com/gpu: "32"
    limits.nvidia.com/gpu: "32"
```

### 10.2 Fair-Share Priority

Without fairness, a tenant submitting many jobs monopolizes the cluster. Fair-share schedulers track cumulative GPU-hours per tenant and prioritize under-served tenants:

$$
\text{Priority}(t) = \frac{\text{Quota}(t)}{\text{Used}(t) + \epsilon}
$$

Tenants who have used less than their fair share receive higher scheduling priority. Kueue implements this via `ClusterQueue` with `Cohort` fair-sharing.

---

## 11. End-to-End Cause / Effect

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TD
    A["GPU not in default K8s"] --> B["GPU Operator installs device plugin"]
    B --> C["Scheduler sees nvidia.com/gpu"]
    C --> D["Pod requests GPU, gets exclusive allocation"]

    E["TP=8 on random nodes"] --> F["GPUs split across PCIe"]
    F --> G["Collective time can increase"]
    G --> H["TPOT SLO violated, no error logged"]
    H --> I["Topology-aware scheduling required"]

    J["Traffic spike 5x"] --> K["HPA triggers scale-up"]
    K --> L["Cold start: 30s model load"]
    L --> M["SLO violated during ramp"]
    M --> N["Warm pool + pre-staged weights"]

    O["Many small models"] --> P["Full GPU per model wastes HBM"]
    P --> Q["MIG partitions GPU into slices"]
    Q --> R["Multiple independently allocated instances"]

    S["Multiple model variants"] --> T["Vanilla scheduler blind to model size"]
    T --> U["OOMs or GPU waste"]
    U --> V["Size each model deployment before routing traffic"]
```

---

## 12. Numbers to Memorize

| Quantity | Value | Why it matters |
|---|---|---|
| Kubernetes DRA extended resources | Stable in 1.37 | A driver-backed class can satisfy a matching integer resource request |
| DRA partitionable devices and consumable capacity | Stable in 1.38 | Check driver support and gates separately (§1.5) |
| H100 80 GB, `1g.10gb` | Up to seven instances | Each has one of eight memory slices |
| 70 GB at a sustained 7 GB/s | 10 s | Lower bound for reading a weight checkpoint before preparation |
| DGX B200 HBM3e capacity | 180 GB per GPU | [DGX system specification](https://docs.nvidia.com/dgx/dgxb200-user-guide/introduction-to-dgxb200.html) |

---

## 13. Common Pitfalls

- **Mismatched resource names.** Use the advertised resource name or a matching DRA class. Inspect the allocation and verify the GPU visible inside the container.
- **Misreading GPU limits.** For extended GPU resources, an omitted request defaults to the limit. When both fields are present they must match. [GPU scheduling guide](https://kubernetes.io/docs/tasks/manage-gpus/scheduling-gpus/)
- **Unverified topology.** Test collectives and host transfers on the actual assigned devices. Check for a shared NIC or fabric bottleneck under concurrent load.
- **Slow readiness.** Include checkpoint load, graph capture and warm-up when sizing the startup probe. Record request drain time when setting termination grace.
- **Scaling on CPU alone.** Compare queue depth and time-to-first-token with worker utilization to identify whether more model replicas can help.

---

## 14. Further Reading

**Foundational**
- Kubernetes documentation: Scheduling, Device Plugins, HPA.
- NVIDIA GPU Operator documentation and Helm chart values.
- NVIDIA MIG User Guide: profiles, partitioning, and constraints.

**Recent**
- [Kubernetes 1.38 changes](https://kubernetes.io/blog/2026/12/16/kubernetes-v1-38-release/) · [NVIDIA DRA support](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/26.7/dra-intro-install.html).
- [NVIDIA device plugin v0.20.2](https://github.com/NVIDIA/k8s-device-plugin/releases/tag/v0.20.2).
- [Grove topology constraints](https://github.com/ai-dynamo/grove/blob/main/docs/user-guide/topology-aware-scheduling.md) · [llm-d 1.1.0](https://github.com/llm-d/llm-d/releases/tag/v1.1.0).
- KServe documentation: InferenceService CRD, canary rollouts, autoscaling.
- KubeRay documentation: Ray Serve on Kubernetes, autoscaling internals.
- NVIDIA OME (Orchestration for Model Execution): capacity planning, SLO-driven placement.
- "Operating LLMs at Scale" — NVIDIA GTC 2025, Anyscale, and Databricks engineering blog posts.

**Cross-references**
- [Rack_Scale_Design](../L4_Systems_and_Interconnects/02_Rack_Scale_Design.md) — physical infrastructure these orchestration tools manage.
- [Inference_Frameworks](08_Inference_Frameworks.md) — vLLM, SGLang, TensorRT-LLM, the engines being orchestrated.
- [Production_Architecture](15_Production_Architecture.md) — end-to-end serving stack design.
- [Observability_and_Debugging](14_Observability_and_Debugging.md) — DCGM, Nsight, TTFT/TPOT metrics for debugging scheduling issues.

---

**Up the stack:** [Observability_and_Debugging](14_Observability_and_Debugging.md).
**See also:** [Inference_Frameworks](08_Inference_Frameworks.md), [Production_Architecture](15_Production_Architecture.md), [Rack_Scale_Design](../L4_Systems_and_Interconnects/02_Rack_Scale_Design.md).
