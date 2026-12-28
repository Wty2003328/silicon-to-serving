# L4 — Systems & Interconnects

> The layer where L3 chips become **nodes, racks, and clusters**. A single GPU is a roofline; a rack of 72 GPUs connected through NVSwitch is a system. The interconnect fabric — signaling physics, topology mathematics, congestion control, storage fabric — determines whether a trillion-parameter model trains in days or stalls on stragglers. L4 is the bridge between silicon physics (L0–L1), microarchitecture (L2–L3), and the software stack above (L5–L8).

---

## Scope of this layer

L4 covers the **rack-scale and cluster-scale interconnect** and the **storage subsystem** that feeds it.

1. **Networking and interconnect** — follow one remote operation from its mapping through the link, switch and congestion-control layers. Use [Ultra Ethernet 1.1](01_Networking_and_Interconnect.md#43-ultra-ethernet-and-packet-spraying) to calculate how much a shorter header helps for small messages.
2. **Rack-scale design** — [count NICs and switch chips separately](02_Rack_Scale_Design.md#31-nvidia-gb200-nvl72) on a DGX GB200 rack. Compare Helios UALoE, TPU7x and Cerebras, then budget power, heat and cabling.
3. **Storage and model loading** — how trillion-parameter checkpoints move from NVMe to HBM: GPUDirect Storage, safetensors, sharded checkpoints, NVMe-oF, KV cache offload tiers.

L4 covers the **system contract** of chip-to-chip links and fabrics. Detailed GPU port counts or vendor core placement remain in L3, gate/PHY/router implementation is introduced in L2, kernel communication primitives remain in L5, and collective algorithms remain in L7.

---

## Pages (read in order)

1. [Networking_and_Interconnect](01_Networking_and_Interconnect.md) — from a GPU/CPU transaction through remote mapping, endpoint/link/PHY/switch hardware and memory semantics, then into topology, congestion control, RDMA, and collective offload. Foundational for understanding everything above.
2. [Rack_Scale_Design](02_Rack_Scale_Design.md) — what a single rack looks like: NVL72, Helios, TPU pod, Cerebras. Power, thermal, mechanical constraints that make the topology real.
3. [Storage_and_Model_Loading](03_Storage_and_Model_Loading.md) — the storage fabric: how checkpoints load in seconds, not minutes. GDS, safetensors, sharded formats, NVMe-oF.

---

## What L4 hands off to L5 and above

| L4 fact | Higher-layer consequence |
|---|---|
| 224 Gb/s PAM4 gives 56 GHz Nyquist with two-bit signaling | Choose copper or optics using insertion loss, reach and power budgets |
| Endpoint port sum is not fabric bisection; link ACK is not remote visibility | collective placement and synchronization must use the actual route/semantic contract (L7) |
| UALink 1.0 uses software coherence across accelerator caches | kernel/runtime phase boundaries must flush, signal, acquire, and invalidate as required |
| CXL separates `.io`, `.cache`, and `.mem` roles | pooled/tiered memory is topology- and home-agent-aware, not a flat DRAM extension |
| 3D torus bisection BW ∝ N^{2/3} vs Clos ∝ N | Google must use OCS + careful scheduling to avoid hotspots (L7) |
| DCQCN reduces the rate in proportion to the congestion estimate | Check feedback delay and recovery for the intended workload |
| 63 senders can fill a 128 MB queue in 41.3 µs under the §4.1 assumptions | Packet spraying may leave a bottleneck at the receiver |
| At fixed power and resistance, 48 V distribution reduces I²R loss 16× versus 12 V | Include conversion losses in a system comparison |
| Removing 120 kW with a 10 °C water rise takes about 45 US gallons per minute | Size the loop for the fraction of heat captured |
| GPUDirect Storage can bypass a CPU bounce buffer | Check storage, PCIe and filesystem throughput when estimating checkpoint time |
| Memory mapping can defer reading tensor data | Measure first access and device transfer as well as file open time |
| NVMe-oF delivers 600+ GB/s aggregate | Trillion-param checkpoint < 10 s save time (L7) |

---

## Reading order

Top-down for orientation: read this Index → skim [Networking_and_Interconnect](01_Networking_and_Interconnect.md) sections 1–3 for the taxonomy → jump to [Rack_Scale_Design](02_Rack_Scale_Design.md) for concrete system pictures → [Storage_and_Model_Loading](03_Storage_and_Model_Loading.md) for the I/O story.

Strict bottom-up for depth: Networking → Rack → Storage, in order.

After this layer, ascend to [L5 — Kernels & Programming](../L5_Kernels_and_Programming/00_Index.md) where the hardware becomes software.

