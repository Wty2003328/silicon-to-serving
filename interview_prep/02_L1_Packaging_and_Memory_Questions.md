# L1 — Packaging and Memory: Interview Questions

Consolidated interview Q&A and worked problems from every page in `L1_Packaging_and_Memory/`, moved here to keep topic pages focused on concepts. Each section links back to its source page for full context.

---

## Advanced Packaging — Interposers, Bridges, NV-HBI, Hybrid Bonding

*From [Advanced_Packaging.md](../L1_Packaging_and_Memory/01_Advanced_Packaging.md)*

**Q1.** *Can four 700 mm² compute dies and twelve 140 mm² HBM footprints fit within a 3,500 or 5,800 mm² usable area?*

The footprints sum to `4 × 700 + 12 × 140 = 4,480 mm²`. Add a hypothetical 15% routing allowance to get 5,152 mm². The smaller area fails. The larger one leaves 648 mm² on paper. Check actual die shapes, edges and power routing before claiming a feasible floorplan.

**Q2.** *Does a 2,048-bit HBM interface require hybrid bonding?*

The interface specifies the data width. It leaves choices for assembly. Doubling contacts in the same square area would reduce pitch by a factor of √2 in an ideal grid. Real stacks also need power, ground and control signals. [SK hynix’s HBM4E production announcement](https://news.skhynix.com/en/mass-production-hbm4e/) gives a concrete counterexample to a universal bonding rule. Its eight-high part uses Advanced MR-MUF.

**Q3.** *A load ramps from zero to 600 A in 0.5 ns. The supply path has 25 pH inductance and local storage is 1.2 µF. Can you certify a 100 mV droop budget?*

First test the assumption that all the current comes through the inductance. The slope is `1.2 × 10¹² A/s`, so `L × di/dt = 30 V`. That is incompatible with a sub-volt supply. Local charge must provide much of the fast ramp. In the opposite limit, if a capacitor supplies the whole linear ramp, it delivers `0.5 × 600 × 0.5 ns = 150 nC`. Dividing by 1.2 µF gives 125 mV. Neither limit certifies the design. Simulate current sharing, parasitic resistance and inductance, and the waveform after the ramp.

**Q4.** *Estimate signaling power for a hypothetical package with eight 1.23 TB/s memory stacks and 10 TB/s of die-to-die traffic.*

Assume every path runs at its stated rate with 0.2 pJ per transmitted bit. The sum is 19.84 TB/s, or 158.72 trillion bits/s. Multiplying by energy per bit gives 31.744 W. At 1 pJ/bit the same traffic costs 158.72 W. Avoid counting the same link twice if one specification already sums both directions.

**Q5.** *How would you detect a penalty for a remote memory partition?*

Hold the working set and access pattern fixed. Compare dependent loads from local and remote allocations when placement can be controlled. Then repeat with concurrent streams. A 10 ns hop adds 20% to a 50 ns cache path and only 3.3% to a 300 ns memory path. These are illustrative latency ratios. Contention can still limit bandwidth even when the latency difference is small.

---

## HBM Deep Dive — Channels, TSVs, Sense Amps, Base Die

*From [HBM_Deep_Dive.md](../L1_Packaging_and_Memory/02_HBM_Deep_Dive.md)*

**Q1.** *A B200 serves 64 requests using 70 GB of weights. What is the bandwidth ceiling?*

Use the [B200 memory rate](../L3_Microarchitecture/04_Blackwell_Architecture.md) of 8 TB/s and assume 85% utilization. With just one weight read per step the ceiling is `6,800 GB/s × 64 / 70 GB ≈ 6,217 tokens/s`. Now add 4,096 tokens of 320 KiB FP16 KV per sequence. Each step reads another 85.9 GB and the ceiling drops to about 2,792 tokens/s. Check the space left for workspace and KV growth, then measure realized throughput.

**Q2.** *Which changes bandwidth more, doubling pin count or doubling pin rate?*

The ideal payload is width times bit rate divided by eight. Either change doubles it. More pins cost routing area while higher rates tighten timing margins. At 2,048 bits and 16 Gb/s, the result is 4.096 TB/s per stack. [Compare this calculation with the December HBM4E announcement](../L1_Packaging_and_Memory/02_HBM_Deep_Dive.md#9-hbm4-and-hbm4e-in-production).

**Q3.** *Estimate the HBM stack power that pushes a stack from refresh zone 1 to zone 2.*

Take a hypothetical steady-state thermal resistance of 8 °C/W, an inlet of 35 °C and a refresh threshold of 85 °C. The allowed temperature rise divided by thermal resistance gives the transition power.

$$
P_{\text{zone2}} \;=\; \frac{85 - 35}{8} \;=\; 6.25\ \text{W}
$$

This threshold belongs to the assumed example. Actual refresh settings depend on the memory part, sensor location and cooling path.

**Q4.** *What does a logic base die contribute to an HBM stack?*

Separating interface logic from the DRAM arrays lets designers choose a process for each. In [SK hynix’s 32 GB HBM4E example](https://news.skhynix.com/en/mass-production-hbm4e/) the base die uses a 12 nm process. Eight DRAM dies at 32 Gb each supply all 32 GB. The base die adds no ninth group of DRAM bits.

**Q5.** *What can you infer from a random-access latency?*

One stream of dependent 64-byte reads with 30 ns latency can deliver at most 2.13 GB/s. With 256 independent outstanding reads the latency bound becomes roughly 546 GB/s. That is 6.8% of an 8 TB/s interface. The number of physical channels alone does not tell you how many requests can overlap. Measure outstanding requests and row locality.
