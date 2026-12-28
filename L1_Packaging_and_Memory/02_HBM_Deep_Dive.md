# HBM Deep Dive — Channels, TSVs, Sense Amps, Base Die

> **Layer:** L1.
> **Prerequisites:** [L0 Silicon_For_AI](../L0_Silicon_and_Process/01_Silicon_For_AI.md), [Advanced_Packaging](01_Advanced_Packaging.md). DRAM device-physics primer assumed.
> **Hands off to:** [L3 Memory_Hierarchy_and_Roofline](../L3_Microarchitecture/03_Memory_Hierarchy_and_Roofline.md), then everything in [L8 inference engines](../L8_Inference_and_Serving/00_Index.md) that depends on the bandwidth wall.

---

## 0. Why HBM matters more than the logic die

LLM **decode** is bandwidth-bound — every generated token streams the full active parameter set (or the active experts, for MoE) from memory through the compute units. The capacity *and the speed* of this memory dominate decode latency.

Worked example. A 70 B-parameter model in FP8 = 70 GB. Target: 100 tokens/s/request at batch 1.

$$
B_{\text{required}} \;=\; M_{\text{weights}} \cdot R_{\text{tok}} \;=\; 70\ \text{GB} \cdot 100\ \text{s}^{-1} \;=\; 7.0\ \text{TB/s}
$$

Achievable on **any** memory system that lives off the same package as the logic die. Specifically:

- 1× HBM3e stack: 1.23 TB/s → would need 6 stacks just for one request.
- 8× HBM3e (B200): ~9.8 TB/s → comfortable, ~70% efficiency = 6.9 TB/s effective ≈ 100 tok/s for one request.

Now scale to batch 32 (typical chat workload). Weights are *amortized* across the batch:

$$
R_{\text{tok,batch}} \;=\; \frac{B_{\text{eff}} \cdot N_{\text{batch}}}{M_{\text{weights}}}
\;=\; \frac{6.9\,\text{TB/s} \cdot 32}{70\,\text{GB}}
\;\approx\; 3 150\ \text{tok/s aggregate}
$$

This is the entire reason continuous batching exists (covered at L8). HBM bandwidth is the single biggest lever on tokens-per-dollar.

### 0.1 Why HBM, not GDDR or DDR

GDDR7 per chip: ~144 GB/s (32 b @ 36 Gbps). To deliver 9.8 TB/s would require **68 GDDR7 chips**, but GPU substrate edge perimeter is only ~120 mm — there is physically no room for >24 chips around the periphery. HBM trades off-package edge perimeter for **on-package shoreline** (the edge of the logic die facing each HBM stack), where bump density is 100× higher.

| Memory | Width | Pin rate | BW per unit | pJ/bit | Where it fits |
|---|---|---|---|---|---|
| HBM3 | 1024 b | 6.4 Gbps | 819 GB/s | ~5.0 | Legacy training (H100 launch) |
| HBM3e (12-Hi) | 1024 b | 9.6 Gbps | 1.23 TB/s | ~4.0 | Frontier (B200, MI355X) |
| HBM4 (12-high example) | 2048 b | 11 Gb/s | 2.816 TB/s | varies | Micron 36 GB, see §9 |
| GDDR7 | 32 b | 36 Gbps | 144 GB/s | ~7.0 | Consumer GPU |
| DDR5-6400 | 64 b | 6.4 Gbps | 51.2 GB/s | ~10.0 | Host CPU |
| LPDDR5X | 64 b | 8.5 Gbps | 68 GB/s | ~5.0 | Mobile / Grace CPU |

---

## 1. Stack anatomy

### 1.1 Vertical structure

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TB
    subgraph STACK["HBM stack (12-Hi or 16-Hi)"]
        direction TB
        DN["DRAM die N (top)<br/>~30 µm thinned"]:::dram
        DD["… intermediate DRAM dies …"]:::dram
        D1["DRAM die 1"]:::dram
        BASE["Base die · interface and control logic<br/>process varies by product"]:::base
        DN --- DD --- D1 --- BASE
    end
    BUMPS["Stack interconnect<br/>bonding process depends on product"]:::bump
    INTP["Silicon interposer (CoWoS-S) or<br/>CoWoS-L Si bridge"]:::interposer
    BASE --> BUMPS --> INTP
    classDef dram fill:#bae6fd,stroke:#0369a1,color:#000
    classDef base fill:#fde68a,stroke:#b45309,color:#000
    classDef bump fill:#fbcfe8,stroke:#9d174d,color:#000
    classDef interposer fill:#c7d2fe,stroke:#4338ca,color:#000
```

### 1.2 Horizontal logical decomposition

A single 1 024-b HBM3e interface is **not one big bus**:

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TD
    STACK["HBM3e stack<br/>1024-bit interface = 128 B wide"]:::root
    C0["Channel 0 (64 b)"]:::channel
    C1["Channel 1 (64 b)"]:::channel
    CD["…"]:::channel
    C15["Channel 15 (64 b)"]:::channel
    PC0a["PC 0a (32 b)<br/>32 banks"]:::pc
    PC0b["PC 0b (32 b)<br/>32 banks"]:::pc
    PC15a["PC 15a (32 b)<br/>32 banks"]:::pc
    PC15b["PC 15b (32 b)<br/>32 banks"]:::pc
    STACK --> C0 --> PC0a
    C0 --> PC0b
    STACK --> C1
    STACK --> CD
    STACK --> C15 --> PC15a
    C15 --> PC15b
    TOT["Total per stack: 16 channels × 2 PCs × 32 banks = 1 024 banks"]:::tot
    PC0a -.-> TOT
    PC15b -.-> TOT
    classDef root fill:#fde68a,stroke:#b45309,color:#000
    classDef channel fill:#bae6fd,stroke:#0369a1,color:#000
    classDef pc fill:#bbf7d0,stroke:#15803d,color:#000
    classDef tot fill:#fbcfe8,stroke:#9d174d,color:#000
```

Each pseudo-channel (PC) is independently addressable, has its own command queue, and can be active simultaneously with all the others. This is the parallelism that hides analog DRAM latency.

---

## 2. Bandwidth: from channels up

### 2.1 First-principles derivation

Per stack:

$$
B_{\text{stack}} \;=\; W_{\text{interface}} \cdot R_{\text{pin}}
$$

For HBM3e: $W = 1024$ bits, $R_{\text{pin}} = 9.6$ Gbps.

$$
B_{\text{stack}} \;=\; 1024 \cdot 9.6\times 10^9 \;=\; 9.83\times 10^{12}\ \text{bits/s}
\;=\; 1.23\ \text{TB/s}
$$

Per package with $K$ stacks:

$$
B_{\text{pkg}} \;=\; K \cdot B_{\text{stack}}
$$

8-stack B200: $B_{\text{pkg}} = 8 \cdot 1.23 = 9.83$ TB/s peak. Effective bandwidth tops out at 80–90% of peak due to refresh, address overhead, and bank conflicts (§3.4).

### 2.2 The HBM4 doubling

Compute peak stack bandwidth from the interface width and data rate **per pin**. Divide by eight to turn bits into bytes. The number of stacks scales that interface peak when the controller can use all stacks in parallel.

**Worked bandwidth.** A 1,024-bit interface at 9.6 Gb/s per pin delivers $1024\cdot9.6/8=1228.8$ GB/s. A 2,048-bit interface at the same pin rate delivers 2,457.6 GB/s. Meanwhile a 2,048-bit interface at 11 Gb/s gives 2,816 GB/s, consistent with Micron's HBM4 product figures. Treat these as signaling ceilings. Refresh, bank conflicts, read/write turnaround, and access imbalance determine how much of the ceiling an accelerator sustains. [Micron HBM4 product page](https://www.micron.com/products/memory/hbm/hbm4)

### 2.3 Width and per-pin rate

A wider interface at the same data rate carries more bits concurrently. It needs more routed signals and I/O circuitry. A faster per-pin rate uses the existing wires more often, raising demands on timing margin and signal integrity. The implementation decides the energy tradeoff, including drivers, termination, channel loss, and package routing. To estimate throughput on a specific GPU, start with its shipping pin rate and stack count, then measure bytes per second for the application's mix of accesses.

---

## 3. The DRAM cell and its analog reality

### 3.1 The 1T1C cell and charge sharing

A DRAM bit lives in the charge stored on a tiny capacitor $C_s \approx 25$ fF, accessed through a single transistor whose gate is the wordline. To read:

1. Precharge the bitline to $V_{dd}/2 \approx 0.55$ V.
2. Assert the wordline → access transistor turns on.
3. The cell capacitor (containing either ~0 V or ~$V_{dd}$) shares charge with the (much larger) bitline.

Resulting bitline perturbation:

$$
\Delta V \;=\; \frac{C_s}{C_s + C_{\text{bl}}}\,(V_{\text{cell}} - V_{\text{precharge}})
$$

For $C_{\text{bl}} \approx 200$ fF (8× $C_s$) and $V_{\text{cell}} - V_{\text{precharge}} = 0.55$ V (a "1" reading):

$$
\Delta V \;=\; \frac{25}{225} \cdot 0.55 \;\approx\; 61\ \text{mV}
$$

Sixty millivolts. That's all the sense amplifier has to work with. Crank the bitline length up to lower routing density and $C_{\text{bl}}$ rises proportionally — at $C_{\text{bl}}/C_s = 16$, $\Delta V$ falls to 32 mV, below typical sense-amp threshold.

### 3.2 The sense amplifier

A pair of cross-coupled inverters latches the bitline differential. The fundamental dynamics: positive feedback at gain $A > 1$ drives the latch from 60 mV separation to full $V_{dd}$ swing in ~3 ns. This 3 ns is dominated by the regenerative time constant

$$
\tau_{\text{regen}} \;=\; \frac{C_{\text{latch}}}{g_m},
$$

where $g_m$ is the latch transistor transconductance. *You cannot make this faster by clocking faster*. Sense amps are the DRAM speed floor.

### 3.3 The command sequence: ACT → RD/WR → PRE

Every DRAM access goes through three commands:

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
sequenceDiagram
    autonumber
    participant MC as Memory controller
    participant BD as HBM base die
    participant BNK as DRAM bank
    Note over MC,BNK: One bank, full ACT → RD → PRE cycle
    MC->>BD: ACT(row)
    BD->>BNK: assert wordline; sense-amp regenerates
    Note over BNK: t_RCD ≈ 14 ns (sense-amp regen, analog floor)
    MC->>BD: RD(col)
    BD->>BNK: column select
    BNK-->>MC: data burst on DQ pins
    Note over MC,BNK: t_CAS ≈ 2 ns + burst (variable)
    MC->>BD: PRE
    BD->>BNK: lower wordline; precharge bitlines to V_dd/2
    Note over BNK: t_RP ≈ 14 ns (must complete before next ACT to<br/>same bank)
    Note right of MC: Same-bank, different-row access ⇒ t_RP + t_RCD + t_CAS ≈ 30 ns penalty
```

Timing parameters (HBM3e-typical):

| Param | Meaning | Value |
|---|---|---|
| $t_{\text{RCD}}$ | Row activate to column command | ~14 ns |
| $t_{\text{CAS}}$ | Column command to data on bus | ~2 ns |
| $t_{\text{RP}}$ | Precharge to next ACT | ~14 ns |
| $t_{\text{RC}} = t_{\text{RAS}} + t_{\text{RP}}$ | Full row cycle | ~45 ns |
| $t_{\text{REFI}}$ | Average refresh interval per row | 7.8 µs |
| $t_{\text{RFC}}$ | Refresh cycle time | ~350 ns |

These numbers haven't moved much in 15 years. **Latency is not improving; only bandwidth is.**

### 3.4 Bank conflicts and row-buffer locality

If two consecutive accesses hit the *same* bank but *different* rows:

$$
t_{\text{conflict}} \;=\; t_{\text{RP}} + t_{\text{RCD}} + t_{\text{CAS}} \;\approx\; 30\ \text{ns}
$$

If two accesses hit the same bank and the *same* row (row-buffer hit):

$$
t_{\text{hit}} \;=\; t_{\text{CAS}} \;\approx\; 2\ \text{ns}
$$

15× latency difference. High-performance kernels stripe data so consecutive accesses go to different *banks* (bank-level parallelism), and within a bank exhibit row-buffer locality. **The address-bit interleaving in the memory controller is one of the single most under-discussed performance levers in the entire stack.**

### 3.5 Effective bandwidth utilization

Real-world utilization $\eta$:

$$
\eta \;=\; \underbrace{(1 - f_{\text{refresh}})}_{\sim 0.93}
    \cdot \underbrace{(1 - f_{\text{cmd-overhead}})}_{\sim 0.97}
    \cdot \underbrace{(1 - f_{\text{conflict}})}_{0.85\text{–}0.95}
$$

Refresh fraction:

$$
f_{\text{refresh}} \;=\; \frac{t_{\text{RFC}}}{t_{\text{REFI}}}
\;=\; \frac{350\,\text{ns}}{7\,800\,\text{ns}} \;\approx\; 4.5\%
$$

(Doubles when the stack heats above 85 °C and refresh interval halves — see §6.)

Realistic effective BW: 80–90% of peak. A 1.23 TB/s HBM3e stack delivers ~1.0–1.1 TB/s in production code.

---

## 4. TSV physics (HBM-specific)

For general TSV physics see [Advanced_Packaging §4](01_Advanced_Packaging.md). The HBM-specific issues:

### 4.1 Stack-height-dependent loading

A 16-Hi stack puts 16 die-load capacitances on every shared TSV. With per-die TSV-bus capacitance ~70 fF:

$$
C_{\text{bus,total}} \;=\; 16 \cdot 70\,\text{fF} \;=\; 1.12\ \text{pF}
$$

PHY drive strength must scale to charge this in <100 ps for 10 Gbps signaling, burning ~$\frac{1}{2} C V^2 f = \frac{1}{2} \cdot 1.12\,\text{pF} \cdot 0.7^2 \cdot 10^{10} \approx 2.7$ mW per pin. Multiply by 1 024 pins: ~2.8 W just driving the bus.

### 4.2 Die-thinning to manage TSV length

To keep TSV length manageable in a 16-Hi stack, individual DRAM dies are thinned to ~30 µm. This thinning is a separate process step with low yield: aggressive CMP can cause die warpage and cracks during stacking. Per-die thinning yield is one of the gating factors on HBM4 ramp.

### 4.3 Redundant TSVs and fuse-based remap

Every HBM stack has spare TSVs. The base-die self-test at boot scans all TSVs by driving known patterns and verifying readback; failed TSVs are fused off and traffic is routed through spares. This is *transparent to the GPU memory controller* — the OD-ECC + remap state lives in the base die. Modern HBM3e stacks have ~10% TSV redundancy.

---

## 5. The base die — increasingly a real chip

The base die connects the stacked DRAM to the accelerator. Integrating a logic process there lets the memory designer optimize signaling and control separately from the dense storage cells. SK hynix describes a 12 nm base die in its December HBM4E product. [SK hynix product details](https://news.skhynix.com/en/mass-production-hbm4e/)

### 5.1 Charge the PHY for bits moved

Estimate dynamic signaling power by multiplying **bits per second** by joules per bit. For a hypothetical sustained 16 TB/s in one direction, reducing energy by 1.5 pJ/bit on that same interface would save 16 × 8 × 1.5 = 192 W. A device operating at 25% of that traffic rate saves 48 W under this linear model. Static power, refresh and cooling are separate terms.

### 5.2 Compute near memory

Moving a reduction closer to storage can save interface traffic. If an operation sums 1,024 FP16 values and returns just one FP32 result, sending the raw data costs 2,048 bytes. Returning the sum costs four bytes, assuming the inputs already reside in the stack. The design still pays for reading the cells, performing the reduction and communicating the command. A product needs explicit compute and software support to do this. [Samsung’s HBM-PIM design](https://news.samsung.com/global/samsung-develops-industrys-first-high-bandwidth-memory-with-ai-processing-power)

---

## 6. The thermal-refresh feedback loop

DRAM cell retention falls exponentially with temperature:

$$
t_{\text{retention}}(T) \;\propto\; \exp\!\left(\frac{E_a}{k_B T}\right)
$$

with $E_a \approx 0.6$ eV (typical for sub-threshold leakage in DRAM access transistors). Doubling temperature ~halves retention.

JEDEC partitions HBM into temperature zones. At each zone-crossing, refresh interval halves, *doubling refresh overhead*:

| Zone | Temp range | $t_{\text{REFI}}$ | Refresh % | Effective BW |
|---|---|---|---|---|
| 1 | < 85 °C | 7.8 µs | 4.5% | 95% |
| 2 | 85 – 95 °C | 3.9 µs | 9% | 91% |
| 3 | > 95 °C | 1.95 µs | 18% | 82% |

The catch: refresh cycles dissipate energy, *raising* the temperature, which forces *more* refresh. Without active cooling this is a positive-feedback runaway:

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TD
    A[High utilization] --> B[Power increases]
    B --> C[T_j rises]
    C --> D[Crosses 85 °C zone]
    D --> E[Refresh doubles]
    E --> F[More energy in refresh]
    F --> C
    C --> G[Effective BW drops]
    G --> H[GPU stalls, kernel slows]
    H -.-> A
```

This is why **liquid cooling is non-negotiable for frontier accelerators**. Air-cooled HBM3e at >75% utilization spends 18% of its bandwidth budget on refresh — destroying the price-per-FLOP argument.

---

## 7. Signaling: write leveling, deskewing, eye training

### 7.1 Why per-pin training

At 9.6 Gbps, the unit interval (UI) is 104 ps. A single-ended signal must be sampled within ±15 ps of the eye center to maintain BER < 10⁻¹². With 1 024 parallel signals over a multi-cm path, manufacturing variation alone produces ±20 ps skew per pin — insufficient margin without per-pin compensation.

### 7.2 Training procedure

At every cold boot (and triggered by ECC-error spikes during runtime):

1. **Read leveling**: strobe DQS sweeps a programmable delay line; capture the data-eye edges.
2. **Write leveling**: GPU drives known patterns; HBM base die reports back the captured value vs. expected.
3. **Per-pin deskew**: each DQ has its own delay line trimmed to center the eye.
4. **CDR lock**: clock-data recovery loops settle.

Training takes ~50 ms at boot. During runtime, periodic re-training (every ~hour) corrects for thermal drift.

---

## 8. Reliability / failure modes

### 8.1 TSV electromigration

Cu atoms drift along grain boundaries under sustained current density. Above $J = 5\times 10^5$ A/cm², lifetime drops to <5 years. Mitigation: redundant TSVs + fuse-remap (§4.3) + current-density limits in the spec.

### 8.2 Microbump fatigue

CTE-driven thermal cycling creates microcracks in SnAg microbumps. Each cycle propagates the crack ~100 nm; after $\sim 10^4$ cycles, macro-cracks open. Mitigation: hybrid bonding (no solder to crack), aggressive thermal management to limit ΔT per cycle.

### 8.3 Row Hammer

Repeated access to one wordline ("aggressor") couples capacitively to neighboring rows ("victims"). Victim cells leak charge faster than the normal refresh cycle replenishes; eventually a bit flips. JEDEC mandates **TRR (Target Row Refresh)**: the base die monitors hot rows and refreshes neighbors preemptively. This raises the bar significantly compared to commodity DDR4, but it is not a complete defense: newer RowHammer variants such as **Double-sided RowHammer** (hammering rows on *both* sides of a victim simultaneously) and **Half-Double** (many accesses to near-aggressor rows at moderate distance) have been demonstrated to bypass TRR mitigations on DDR4/5 and LPDDR4X. HBM's wider bus and finer-grained bank-level scheduling make exploitation harder, yet the analog coupling mechanism remains. The claim that HBM is "RowHammer-immune" should be treated as a practical engineering advantage, not an absolute guarantee.

### 8.4 Signal integrity drift

Aging shifts the optimal eye-sample point. Symptom: ECC correctable-error rate creeping upward. Treatment: trigger re-training (§7.2). When re-training fails to recover the eye, the stack is marked degraded and traffic is steered to redundant TSVs / spare pseudo-channels.

---

## 9. HBM4 and HBM4E in production

**Reviewed December 27, 2026.** Micron lists its 12-high, 36 GB HBM4 in volume production with more than 2.8 TB/s per stack. SK hynix announced mass production of its **8-high, 32 GB HBM4E** on December 27, after sampling a **12-high, 48 GB** version in June. The 8-high part uses Advanced MR-MUF assembly and is rated above 16 Gb/s per pin. Accelerator qualification and operating rates are separate product milestones. [Micron HBM4](https://www.micron.com/products/memory/hbm) · [SK hynix December announcement](https://news.skhynix.com/en/mass-production-hbm4e/)

**Worked design comparison.** How can the newer stack have more bandwidth and less capacity?

1. **Count storage.** Each 32 Gb DRAM die contributes 4 GB. Stacking eight gives 32 GB, and twelve give 48 GB. The base die provides logic and contributes no DRAM capacity to this sum.
2. **Count wires.** Assume a 2,048-bit interface. At 16 Gb/s per pin the reference rate is 2,048 × 16 / 8 = 4,096 GB/s, or 4.096 TB/s per stack. This arithmetic uses the round 16 Gb/s point. Equipment can negotiate a different rate.
3. **Choose a package.** Eight 36 GB stacks give 288 GB. Eight 32 GB stacks give 256 GB. A 270 GB resident working set fits by raw capacity on the first design and needs sharding or compression on the second. If it shrinks to 240 GB, compare sustained bandwidth and runtime reserves on both.

The two eight-stack designs are teaching examples. Use the accelerator’s published capacity for deployment planning.

---

## 10. Interplay with logic-die microarchitecture (preview)

Decisions made at L1 propagate up:

- **Channel count** dictates how many independent memory-controller queues live in the GPU L2 cache subsystem. B200's 8 stacks × 16 channels = 128 independent channels per package. The L2 partitioning at L3 mirrors this.
- **Bank parallelism** dictates the GPU's prefetch depth. A kernel issuing fewer concurrent requests than there are banks underutilizes the memory subsystem.
- **Refresh latency** determines worst-case load latency. Memory-controller schedulers aware of refresh-cycle timing can reorder loads to avoid the refresh window.
- **On-die ECC** protects a specific error domain. The interface and GPU caches can require additional protection against other faults.

Full coverage in [L3 Memory_Hierarchy_and_Roofline](../L3_Microarchitecture/03_Memory_Hierarchy_and_Roofline.md).

---

## 11. Numbers to memorize

| Quantity | Value | Why |
|---|---|---|
| HBM3e per-stack BW | 1.23 TB/s | 1024 b × 9.6 Gbps / 8 |
| HBM4 per-stack BW | 2.816 TB/s | 2,048 bits × 11 Gb/s / 8 |
| HBM stack capacity (12-Hi/3 GB) | 36 GB | HBM3e peak |
| SK hynix HBM4E production example | 32 GB | eight 32 Gb dies |
| 8-stack package BW (HBM3e) | ~9.83 TB/s | assumes 9.6 Gb/s on every data pin |
| 8-stack package capacity (HBM4) | 288 GB | eight 36 GB stacks |
| Per-pin signaling rate | over 16 Gb/s | SK hynix 8-high HBM4E announcement, §9 |
| Bus width per stack | 1024 → 2048 b | HBM4 doubling |
| I/O power | bit rate × energy per bit | use the same interface boundary |
| $t_{\text{RCD}}$ (row activate) | ~14 ns | Sense-amp regen floor |
| $t_{\text{CAS}}$ (column read) | ~2 ns | Burst latency |
| $t_{\text{RP}}$ (precharge) | ~14 ns | Bank close |
| Bank-conflict penalty | ~30 ns | $t_{\text{RP}} + t_{\text{RCD}} + t_{\text{CAS}}$ |
| Row-buffer hit latency | ~2 ns | Stream from open row |
| Refresh % at <85 °C | ~4.5% | $t_{\text{RFC}}/t_{\text{REFI}}$ |
| Refresh % at >95 °C | ~18% | Halved interval |
| HBM stack power | 5–8 W | Thermal coupling target |
| HBM $T_j$ ceiling | 95 °C | Refresh-doubling threshold |
| Channels per stack | 16 | Independent address spaces |
| Pseudo-channels per stack | 32 | Fine-grain parallelism |
| Banks per PC | 32 | Total ~1024 banks/stack |
| TSV-bus capacitance (16-Hi) | ~1.1 pF | PHY drive budget |
| TSV current-density limit | $5 \times 10^5$ A/cm² | Electromigration |
| Stack assembly | product-specific | Advanced MR-MUF in the §9 HBM4E example |
| Per-stack bank parallelism (concurrent open rows) | up to 32 PCs × 16 = 512 | Why bank-aware schedulers matter |

---

## 12. References

**Standards**
- JEDEC JESD238 (HBM3), JESD270 (HBM4), JESD235D (HBM2e legacy).

**Conferences**
- ISSCC — HBM PHY and base-die designs (annual).
- Hot Chips — vendor architectural disclosures (NVIDIA, AMD, SK hynix, Samsung, Micron).
- IEDM — DRAM device-physics papers.
- VLSI Symposium — process-side HBM TSV / hybrid-bonding work.

**Academic**
- Onur Mutlu's research group (CMU/ETH) — DRAM controller design, RowHammer, refresh scheduling.
- Brian Wong et al., *DRAM Refresh Mechanisms, Penalties, and Trade-Offs* (TC 2014) — canonical refresh analysis.

---

**Up the stack:** [L2 Digital Design for AI](../L2_Digital_Design_for_AI/00_Index.md) → [L3 Memory_Hierarchy_and_Roofline](../L3_Microarchitecture/03_Memory_Hierarchy_and_Roofline.md).
**See also:** [Advanced_Packaging](01_Advanced_Packaging.md) (the packaging substrate that makes HBM possible).
