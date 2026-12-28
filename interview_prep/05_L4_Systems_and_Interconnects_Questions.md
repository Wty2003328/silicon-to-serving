# L4 — Systems and Interconnects: Interview Questions

Consolidated interview Q&A and worked problems from every page in `L4_Systems_and_Interconnects/`, moved here to keep topic pages focused on concepts. Each section links back to its source page for full context.

---

## Networking and Interconnect — From SerDes Physics to Cluster Topology

*From [Networking_and_Interconnect.md](../L4_Systems_and_Interconnects/01_Networking_and_Interconnect.md)*

**Q1.** *Can a conventional two-tier, full-bandwidth leaf-spine network connect 65,536 GPUs using only 64-port, 400 Gb/s switches? Assume one link per GPU.*

Each leaf serves 32 endpoints with 32 links upward. The 32 spines each need one port per leaf, so 64-port spines limit the design to 64 leaves and 2,048 GPUs. Counting total switch ports alone misses this connectivity requirement.

**Construct a three-tier example.** Use 64 pods. Each pod has 32 edge switches serving 32 GPUs apiece, plus 32 aggregation switches. Connect each edge to every aggregation switch in its pod. Each aggregation switch has 32 ports left for the core. Group the core into 32 groups of 32 switches. Aggregation switch number *i* in every pod connects to every core switch in group *i*. Each core switch now uses 64 ports, one per pod.

That gives 2,048 edge + 2,048 aggregation + 1,024 core = **5,120 switches**. At $30,000 each, the switch budget alone is $153.6 million. The ideal one-way bisection is 32,768 × 400 Gb/s = 13.1072 Pb/s before overhead. [Clos topology](../L4_Systems_and_Interconnects/01_Networking_and_Interconnect.md#31-fat-tree-clos)

**Q2.** *A 224 Gbps PAM4 SerDes link uses Megtron-6 laminate (α = 0.7 dB/(inch·GHz^{1/2})). Package loss is 5 dB, connector loss is 2 dB, and the total equalization budget is 30 dB. What is the maximum PCB trace length?*

Insertion loss per inch at Nyquist frequency $f = 56$ GHz:

$$IL/inch = \alpha \cdot \sqrt{f} = 0.7 \times \sqrt{56} = 0.7 \times 7.48 = 5.24 \text{ dB/inch}$$

Available budget for PCB trace:

$$IL_{trace} = 30 - 5 - 2 = 23 \text{ dB}$$

Maximum trace length:

$$\ell = \frac{23}{5.24} = 4.39 \text{ inches} \approx 0.11 \text{ m}$$

With Megtron-7G ($\alpha = 0.4$): $IL/inch = 0.4 \times 7.48 = 2.99$ dB/inch, $\ell = 23 / 2.99 = 7.7$ inches $= 0.20$ m. Still well under 1 m. This explains why 224G PAM4 requires either very short traces or active retimers.

**Q3.** *64 GPUs perform an All-to-All collective where each GPU sends 100 MB to every other GPU. The total data transferred is 64 × 63 × 100 MB = 403.2 GB. The interconnect provides 50 GB/s per GPU of usable bandwidth. How long does the All-to-All take? What is the efficiency if DCQCN causes 40% bandwidth reduction due to congestion?*

Without congestion: each GPU sends $63 \times 100 = 6{,}300$ MB. At 50 GB/s:

$$T_{ideal} = \frac{6{,}300 \text{ MB}}{50 \text{ GB/s}} = \frac{6.3 \text{ GB}}{50 \text{ GB/s}} = 0.126 \text{ s} = 126 \text{ ms}$$

With DCQCN 40% reduction ($BW_{eff} = 0.6 \times 50 = 30$ GB/s):

$$T_{actual} = \frac{6.3 \text{ GB}}{30 \text{ GB/s}} = 0.21 \text{ s} = 210 \text{ ms}$$

Efficiency: $126 / 210 = 60\%$. Nearly half the potential bandwidth is lost to congestion control.

**Q4.** *Compare the bisection bandwidth of a 3D torus of 8,960 nodes (20 × 16 × 28) with a fat-tree of the same size, assuming per-link bandwidth b = 50 GB/s.*

3D torus: the smallest cross-section is $X \times Y = 20 \times 16 = 320$ links (cutting along Z). Each link carries $b = 50$ GB/s in each direction. Bisection bandwidth:

$$B_{torus} = 2 \times 320 \times 50 = 32{,}000 \text{ GB/s} = 32 \text{ TB/s}$$

Fat-tree: $\frac{N}{2} \cdot b = \frac{8{,}960}{2} \times 50 = 224{,}000$ GB/s $= 224$ TB/s.

Ratio: $224 / 32 = 7×$. The fat-tree has 7× more bisection bandwidth but requires thousands of switches; the torus requires none.

**Q5.** *A 700B model has 1.4 TB of FP16 weights. What are the lower bounds for loading one of ten equal shards?*

Each destination needs 140 GB for weights. A single B200 cannot hold the entire model. For one shard, assume the following independent paths.

| Path | One-way ceiling | Time for 140 GB |
|---|---:|---:|
| PCIe Gen5 x16 | 63 GB/s | 2.22 s |
| Local NVMe via GDS | 56 GB/s | 2.50 s |
| Warm Blackwell peer via NVLink | 900 GB/s | 156 ms |

The [1.8 TB/s NVLink rating](../L3_Microarchitecture/04_Blackwell_Architecture.md#61-nvlink-5-signaling-and-lane-architecture) includes both directions. To predict time for all shards, also divide 1,400 GB by the aggregate source rate and take the larger bound.

---

## Rack-Scale Design — Power, Thermal, and Mechanical Engineering of AI Racks

*From [Rack_Scale_Design.md](../L4_Systems_and_Interconnects/02_Rack_Scale_Design.md)*

**Q1.** *A data center operator plans to deploy 50 NVL72 racks. Each rack draws 130 kW. The facility receives power at $0.08/kWh. Calculate the annual power cost and the required cooling plant capacity.*

Per-rack power: 130 kW.

50 racks: $50 \times 130 = 6{,}500$ kW = 6.5 MW.

Annual energy: $6.5 \times 10^6 \times 8{,}760 = 5.694 \times 10^{10}$ Wh = 56,940 MWh.

Annual cost: $56{,}940 \times 1{,}000 \times \$0.08 = \$4{,}555{,}200 \approx \$4.56$ M/year.

Cooling plant: PUE (Power Usage Effectiveness) for liquid-cooled data centers is ~1.15–1.25. Total facility power:

$$P_{facility} = P_{IT} \times PUE = 6.5 \text{ MW} \times 1.2 = 7.8 \text{ MW}$$

Cooling plant capacity: $7.8 - 6.5 = 1.3$ MW for CDUs, dry coolers, pumps, lighting, and overhead.

Dry coolers needed (at 500 kW each): $1{,}300 / 500 \approx 3$ dry coolers (with redundancy, 4–5 units).

**Q2.** *A hypothetical 1,200 W load on a 0.7 V rail changes from 10% to 100% in 20 ns. Can a single path with 0.3 nH inductance and 0.05 mΩ resistance meet a 5% droop budget?*

Full-load current is 1,200 / 0.7 ≈ 1,714 A. Resistance alone drops 1,714 × 0.00005 = 0.0857 V, or 85.7 mV, exceeding the 35 mV budget. Forcing a 1,543 A rise through 0.3 nH in 20 ns would demand 23.1 V. This makes the assumed path current physically inconsistent with the supply. Lower DC resistance and model how local decoupling supplies the fast change. [Power delivery example](../L4_Systems_and_Interconnects/02_Rack_Scale_Design.md#12-point-of-load-pol-voltage-regulation)

**Q3.** *Compare a 140 kW single-phase water loop with an idealized two-phase loop. The water rises 8 °C. Each kilogram of refrigerant warms by 5 °C at 1.2 kJ/kg/K, then 80% of its mass vaporizes at 180 kJ/kg.*

Water absorbs 4.184 × 8 = 33.472 kJ/kg, so the flow is 140 / 33.472 ≈ 4.18 kg/s. The refrigerant absorbs 1.2 × 5 + 0.8 × 180 = 150 kJ per incoming kilogram, requiring 140 / 150 ≈ 0.933 kg/s. The same fluid undergoes heating and evaporation, so add the energies per kilogram. Pressure drop and pumping power require a separate hydraulic model.

**Q4.** *How long does a rack of 72 GPUs take to load 2 TB of equally sharded weights? Compare independent local drives with a shared array.*

Each shard is 2,000 / 72 ≈ 27.78 GB. At 56 GB/s **per GPU** with independent sources, the transfer floor is 0.496 s. If one array supplies 56 GB/s **total**, its floor is 2,000 / 56 ≈ 35.7 s. A shared 400 Gb/s uplink would raise that lower bound to 40 s. Check the scope of every bandwidth figure.

**Q5.** *Can 10,000 GPUs in DGX GB200 racks use one full-bandwidth, two-tier fabric of 64-port switches?*

Each [DGX GB200 compute tray](https://docs.nvidia.com/dgx/dgxgb200-user-guide/hardware.html) has four 400 Gb/s cluster ports for four GPUs. Eighteen trays yield 72 ports and 28.8 Tb/s of one-way injection per rack. The nine switch trays serve the separate NVLink fabric.

1. Install 139 full racks for 10,008 GPU positions. For the exercise assume that only 10,000 endpoints carry traffic. Their aggregate one-way injection is 10,000 × 400 Gb/s = **4 Pb/s**, or **500 TB/s**.
2. At 32 endpoints per leaf, 313 leaves are needed. The last leaf has 16 active endpoint ports.
3. Connecting every leaf to each of 32 spines requires 313 ports per spine. A 64-port spine cannot do that. Use another tier, higher-radix switches, or separate network planes with an explicit plan for inter-plane traffic. See the first networking question for a three-tier construction.

---

## Storage and Model Loading — From NVMe to HBM

*From [Storage_and_Model_Loading.md](../L4_Systems_and_Interconnects/03_Storage_and_Model_Loading.md)*

**Q1.** *A training cluster of 8 NVL72 racks (576 GPUs) trains a 400B-parameter FP16 model. The model uses FSDP with optimizer state sharding. Calculate: (a) the per-GPU checkpoint size, (b) the per-GPU checkpoint save time with local NVMe (56 GB/s), (c) the total checkpoint bandwidth across all 576 GPUs, and (d) the network bandwidth needed to replicate all checkpoints to a remote array.*

(a) Model weights: 400B × 2 bytes = 800 GB. Adam states: 400B × 2 × 4 bytes (FP32 momentum + variance) = 3,200 GB. Total: 4,000 GB.

Per GPU (FSDP sharding): $4{,}000 / 576 = 6.94$ GB per GPU.

(b) Save time with local NVMe at 56 GB/s:

$$T_{save} = \frac{6.94}{56} = 0.124 \text{ s} \approx 124 \text{ ms}$$

(c) Total aggregate checkpoint bandwidth:

$$BW_{total} = \frac{576 \times 6.94}{0.124} = \frac{3{,}997}{0.124} \approx 32{,}234 \text{ GB/s} \approx 32 \text{ TB/s}$$

(d) For async replication to remote storage: each GPU replicates its 6.94 GB shard over the network. With 4 NDR uplinks per rack (200 GB/s per rack), and 8 racks: $8 \times 200 = 1{,}600$ GB/s aggregate network bandwidth.

$$T_{replicate} = \frac{576 \times 6.94}{1{,}600} = \frac{3{,}997}{1{,}600} = 2.5 \text{ s}$$

This overlaps with training, so the effective impact is zero if training continues during replication.

**Q2.** *A hypothetical deployment has 1,300 GB available for KV in HBM and 1,000 GB in host memory. Its state uses 4 MB per sequence position. What fits in HBM, and what fits if exactly half of the KV must remain in HBM?*

The HBM-only budget fits $1{,}300{,}000/4=325{,}000$ positions across all sequences. The 50/50 layout supports at most $2\min(1300,1000)=2000$ GB total, or 500,000 positions. It uses 1,000 GB in each tier, so the host tier is the binding constraint. This is a capacity result. Estimate the extra latency from bytes accessed or moved per decode step divided by effective link throughput, and include queueing and any overlap.

**Q3.** *Using Young's formula, calculate the optimal checkpoint interval for a 100,000-GPU cluster. Assume MTBF = 1.5 hours and checkpoint save time = 15 s (network-bottlenecked).*

$MTBF = 1.5 \times 3{,}600 = 5{,}400$ s. $T_{ckpt} = 15$ s.

$$T_{interval} = \sqrt{2 \times 15 \times 5{,}400} - 15 = \sqrt{162{,}000} - 15 = 402.5 - 15 = 387.5 \text{ s} \approx 6.5 \text{ min}$$

Training efficiency: fraction of time doing useful work:

$$E = \frac{T_{interval}}{T_{interval} + T_{ckpt}} = \frac{387.5}{387.5 + 15} = 96.3\%$$

Lost work per failure: on average, half the interval ($T_{interval}/2 = 193.75$ s). With MTBF = 5,400 s, the expected fraction of lost work:

$$\frac{T_{interval}/2}{MTBF} = \frac{193.75}{5{,}400} = 3.6\%$$

Total efficiency: $96.3\% \times (1 - 0.036) = 92.8\%$. About 7.2% of compute is lost to checkpointing and failures.

**Q4.** *Compare cold-start times for a 140 GB model across three paths: (a) S3 over 100 GbE, (b) local NVMe via GDS, (c) NVLink P2P from a warm-pool GPU. Assume S3 first-byte latency = 150 ms.*

(a) S3 over 100 GbE (12.5 GB/s):

$$T_{S3} = 0.15 + \frac{140}{12.5} = 11.35 \text{ s}$$

(b) Local NVMe via GDS (56 GB/s):

$$T_{GDS} = \frac{140}{56} = 2.5 \text{ s}$$

(c) A warm Blackwell peer can send at most 900 GB/s one way on symmetric NVLink 5 links. The ideal time is 140 / 900 ≈ **0.156 s**. This is about 73× faster than the modeled S3 path. A real startup includes peer discovery, memory allocation and engine initialization, and the source must retain a copy.
