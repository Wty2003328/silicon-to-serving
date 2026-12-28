# Rack-Scale Design — Power, Thermal, and Mechanical Engineering of AI Racks

> **Layer:** L4.
> **Prerequisites:** [Networking_and_Interconnect](01_Networking_and_Interconnect.md), [Blackwell_Architecture](../L3_Microarchitecture/04_Blackwell_Architecture.md), [Advanced_Packaging](../L1_Packaging_and_Memory/01_Advanced_Packaging.md).
> **Hands off to:** [Storage_and_Model_Loading](03_Storage_and_Model_Loading.md), [Production_Architecture](../L8_Inference_and_Serving/15_Production_Architecture.md), [Distributed_Training](../L7_Training_Stack/03_Distributed_Training.md).

---

## 0. Why this page exists

A DGX GB200 rack puts 72 GPUs, 36 Grace CPUs, nine switch trays and their power and cooling infrastructure in one cabinet. Trace the copper and network paths separately, then size distribution and cooling for the actual power envelope. The 120 kW rack and 1,200 W device examples below are engineering assumptions.

Ask four questions before selecting a rack design.

1. What current does each distribution voltage require, and how much power is lost in the busbar?
2. At the available airflow, what fraction of the heat must go to liquid?
3. Can the chosen copper paths meet the link budget at their routed length?
4. How does the loaded rack distribute its mass over the floor and support points?

---

## 1. Power Distribution

### 1.1 The 48 V Transition

Traditional data center racks distribute 12 V DC from the power supply unit (PSU) to the motherboard. As rack power scales, the current at 12 V becomes prohibitive:

$$I_{12V} = \frac{P}{V} = \frac{120{,}000 \text{ W}}{12 \text{ V}} = 10{,}000 \text{ A}$$

The power dissipated in the busbar (resistance $R$):

$$P_{loss} = I^2 R = 10{,}000^2 \times R = 10^8 \cdot R$$

Even a busbar with $R = 0.1\,m\Omega$ (a thick copper bar) dissipates:

$$P_{loss} = 10^8 \times 10^{-4} = 10{,}000 \text{ W} = 10 \text{ kW}$$

That is 8.3% of the total rack power lost as heat in the busbar alone.

At 48 V:

$$I_{48V} = \frac{120{,}000}{48} = 2{,}500 \text{ A}$$

$$P_{loss,48V} = 2{,}500^2 \times R = 6.25 \times 10^6 \times R = 625 \text{ W}$$

For the same load and busbar resistance, the new loss is (12/48)² = 1/16 of the original. The difference is 10,000 − 625 = 9,375 W per rack. At 10,000 continuously loaded racks and $0.10/kWh, this idealized difference is 93.75 MW × 8,760 hours, worth about $82 million per year. A real comparison includes converter efficiency and the actual load profile.

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TB
    subgraph Power["48 V Rack Power Distribution"]
        FAC[Facility 480V AC]:::fac --> PDU[PDU / RPP]:::pdu
        PDU -->|"480V 3-phase AC"| PSU1[PSU 1: 15 kW]:::psu
        PDU -->|"480V 3-phase AC"| PSU2[PSU 2: 15 kW]:::psu
        PDU -->|"480V 3-phase AC"| PSU3["PSU N: 15 kW"]:::psu
        PSU1 -->|"48V DC"| BUS[48V Busbar]:::bus
        PSU2 -->|"48V DC"| BUS
        PSU3 -->|"48V DC"| BUS
        BUS -->|"48V"| VRM1[VRM Tray 1]:::vrm
        BUS -->|"48V"| VRM2[VRM Tray 2]:::vrm
        BUS -->|"48V"| VRM3["VRM Tray N"]:::vrm
        VRM1 -->|"~0.7V"| GPU1[GPU 0]:::gpu
        VRM2 -->|"~0.7V"| GPU2[GPU 1]:::gpu
        VRM3 -->|"~0.7V"| GPUN["GPU 71"]:::gpu
    end
    classDef fac fill:#cbd5e1,stroke:#475569,color:#000
    classDef pdu fill:#c7d2fe,stroke:#4338ca,color:#000
    classDef psu fill:#bae6fd,stroke:#0369a1,color:#000
    classDef bus fill:#fde68a,stroke:#b45309,color:#000
    classDef vrm fill:#fbcfe8,stroke:#9d174d,color:#000
    classDef gpu fill:#bbf7d0,stroke:#15803d,color:#000
```

### 1.2 Point-of-Load (PoL) Voltage Regulation

For a simplified regulator example, assume a device takes 1,200 W entirely from a 0.7 V rail. A 48 V input requires a step-down ratio of about 69 to 1. The output current is

$$I_{core} = \frac{1{,}200}{0.7} \approx 1{,}714 \text{ A}$$

First allocate the 5% voltage tolerance. A 700 mV rail has 35 mV available. If 15 mV is reserved for DC loss, a path carrying the full current needs a resistance no greater than 15 mV / 1,714 A ≈ 8.75 µΩ.

**Can a board trace carry the entire current step?** Suppose the load increases by 1,614 A in 10 ns. Forcing that slope through 0.5 nH would demand 0.5 × 10⁻⁹ × 1.614 × 10¹¹ = **80.7 V**. This exceeds the supply. A model that forces the load waveform through the board inductance misses local current sources.

**How much charge is needed locally?** In a separate sizing example, let a constant 1,000 A deficit persist for 100 ns until the regulator responds. For 20 mV of allowable discharge, the ideal capacitance is 100 µC / 0.020 V = **5 mF**. A real design must allocate some of that margin to parasitic resistance and inductance. See the [charge balance](../L0_Silicon_and_Process/01_Silicon_For_AI.md#74-sizing-local-decoupling).

---

## 2. Thermal Engineering

### 2.1 How much air would a rack need?

Air cooling removes heat via forced convection. The heat transfer rate:

$$Q = \dot{V}_{air} \cdot \rho \cdot C_p \cdot \Delta T$$

where $\dot{V}_{air}$ is volumetric flow rate, $\rho \approx 1.2$ kg/m³, $C_p \approx 1{,}005$ J/(kg·K), and $\Delta T$ is the allowed temperature rise (typically 15–20°C).

For a 120 kW rack with $\Delta T = 15$°C:

$$\dot{V}_{air} = \frac{120{,}000}{1.2 \times 1{,}005 \times 15} \approx 6.63 \text{ m³/s} = 14{,}000 \text{ CFM}$$

If the facility allows 10,000 CFM per rack at that temperature rise, the available airflow can remove only 10,000 / 14,000 ≈ 71% of the heat. Capture at least the remaining 29% through another path or increase the air budget.

### 2.2 Direct-to-Chip Liquid Cooling

Direct-to-chip (D2C) liquid cooling circulates coolant through cold plates mounted directly on the GPU package. The governing equation is sensible heat:

$$Q = \dot{m} \cdot C_p \cdot \Delta T$$

where:
- $Q = 120{,}000$ W (rack power)
- $C_p = 4{,}184$ J/(kg·K) (water)
- $\Delta T = 10$°C (coolant temperature rise — limited by the HBM thermal limit of 95°C)

Solving for mass flow rate:

$$\dot{m} = \frac{120{,}000}{4{,}184 \times 10} = 2.87 \text{ kg/s}$$

Converting to volumetric flow (water density $\rho = 1{,}000$ kg/m³):

$$\dot{V} = \frac{2.87}{1{,}000} = 2.87 \times 10^{-3} \text{ m³/s} \approx 45.5 \text{ GPM}$$

At 45 GPM, the coolant loop pressure drop through 72 cold plates in series would be enormous. In practice, cold plates are arranged in parallel groups of 4–8, with manifold headers distributing flow. Each cold plate sees ~5–10 GPM.

The coolant enters at ~35°C and exits at ~45°C. This warm water is then piped to a Coolant Distribution Unit (CDU) which exchanges heat with the facility water loop, which in turn goes to outdoor dry coolers or cooling towers.

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TD
    subgraph Rack["NVL72 Rack (120 kW)"]
        CP1[Cold Plate GPU 0]:::cp
        CP2[Cold Plate GPU 1]:::cp
        CP3["Cold Plate ..."]:::cp
        CP4[Cold Plate GPU 71]:::cp
    end
    subgraph CDU["CDU (Heat Exchanger)"]
        HX[Plate Heat Exchanger]:::hx
    end
    subgraph Facility["Facility Loop"]
        DC[Dry Cooler / Cooling Tower]:::dc
    end
    CP1 -->|"35°C supply"| HX
    CP2 -->|"35°C supply"| HX
    CP3 -->|"35°C supply"| HX
    CP4 -->|"35°C supply"| HX
    HX -->|"45°C return"| CP1
    HEX -->|"45°C facility supply"| DC
    DC -->|"30°C facility return"| HX
    classDef cp fill:#fca5a5,stroke:#991b1b,color:#000
    classDef hx fill:#bae6fd,stroke:#0369a1,color:#000
    classDef dc fill:#bbf7d0,stroke:#15803d,color:#000
```

**Dry cooler sizing**: At 120 kW per rack and 100 racks per cluster: 12 MW of heat rejection. A typical dry cooler handles ~500 kW per unit. 24 dry coolers are needed, each requiring ~50 m² of footprint — roughly half a football field.

### 2.3 Two-Phase (Evaporative) Cooling

Above 200 kW per rack, the required single-phase coolant flow depends on the allowed temperature rise and facility plumbing. Two-phase cooling uses the latent heat of vaporization $h_{fg}$:

$$Q = \dot{m}_{evap} \cdot h_{fg} + \dot{m}_{total} \cdot C_p \cdot \Delta T$$

For water near its boiling point at 1 atm, vaporizing one kilogram takes about 2,260 kJ. Raising the temperature of one kilogram of liquid by 10 °C takes about 4.18 × 10 = 41.8 kJ. The ratio is 2,260 / 41.8 ≈ **54**.

**Compare at the same 200 kW heat load.** A single-phase stream with a 10 °C rise needs 200 kJ/s ÷ 41.8 kJ/kg ≈ 4.78 kg/s. In a separate idealized loop, saturated liquid enters and 10% of the entering mass boils. Each kilogram of incoming water absorbs 0.10 × 2,260 = 226 kJ, so the required inlet flow is 200 / 226 ≈ 0.885 kg/s. About 0.0885 kg/s leaves as vapor. This is a heat balance. Sizing a two-phase loop also requires checking the following constraints.

1. **Vapor quality management**: partial boiling creates two-phase flow regimes (bubbly, slug, annular) with very different heat transfer coefficients
2. **Pressure containment**: vapor pressure increases exponentially with temperature; system must be rated for peak pressure
3. **Critical heat flux (CHF)**: if local heat flux exceeds CHF, a vapor film forms and temperature spikes catastrophically ($\Delta T > 100$°C in milliseconds)

Common two-phase coolants: R-1234ze (low GWP refrigerant), Novec 7100 (3M dielectric fluid), or water at sub-atmospheric pressure.

---

## 3. Rack-Scale System Architectures

### 3.1 NVIDIA GB200 NVL72

Start with the [DGX GB hardware guide](https://docs.nvidia.com/dgx/dgxgb200-user-guide/hardware.html). A tray, a switch chip and a network adapter are three different things.

1. **Compute.** Each of 18 compute trays contains four GPUs and two Grace CPUs. That yields 72 GPUs and 36 CPUs. [NVIDIA lists 13.4 TB of GPU memory](https://www.nvidia.com/en-us/data-center/gb200-nvl72/) distributed across the rack.
2. **Scale up.** Nine NVLink switch trays each contain two 72-port switches. Count 9 × 2 × 72 = 1,296 switch ports. The other side of the copper connections has [72 GPUs × 18 links](../L3_Microarchitecture/04_Blackwell_Architecture.md#61-nvlink-5-signaling-and-lane-architecture), also 1,296.
3. **Scale out.** Each compute tray has four single-port 400 Gb/s ConnectX-7 adapters on the cluster network. Across 18 trays the 72 ports can inject at most 28.8 Tb/s = 3.6 TB/s in one direction before overhead. The DGX GB300 configuration uses four 800 Gb/s ConnectX-8 adapters per tray, doubling that ceiling.

```mermaid
flowchart LR
    subgraph Rack["DGX GB200 rack"]
        G["Source GPU"] <--> S["NVLink switch trays"]
        S <--> L["Local peer GPU"]
        G <--> C["Compute tray ConnectX-7"]
    end
    C <--> F["Cluster switches"]
    F <--> P["Remote rack NIC and GPU"]
```

### 3.2 Scale-up and scale-out

Suppose one GPU sends 900 MB to one peer. A [1.8 TB/s bidirectional NVLink rating](https://www.nvidia.com/en-us/data-center/nvlink/) corresponds to at most 900 GB/s one way on symmetric links. Even with perfect striping, 0.9 GB / 900 GB/s = **1 ms**. Put the peer in another rack and assume just one 400 Gb/s NIC at the sender. Serialization alone now takes 0.9 GB / 50 GB/s = **18 ms**. Sharding the transfer across several NICs changes the bound only if the source, destination and intervening switches can exploit those paths.

For an expert-parallel job, log bytes that stay on the GPU, bytes sent within the rack and bytes crossing rack boundaries. Moving a hot expert can cut the slowest transfer even when the total number of dispatched tokens stays constant.

### 3.3 NVIDIA Groq 3 LPX

LPX connects 256 LPUs with 128 GB aggregate SRAM. NVIDIA specifies 40 PB/s **inside the SRAM arrays**, 640 TB/s **between LPUs**, and 315 PFLOPS peak FP8 compute. In heterogeneous decode, attention can stay with the GPU's KV state while expert weights reside on LPUs. Size the activation traffic at that boundary before counting either peak toward the decode budget. [LPX architecture](https://developer.nvidia.com/blog/inside-nvidia-groq-3-lpx-the-low-latency-inference-accelerator-for-the-nvidia-vera-rubin-platform/)

### 3.4 NVIDIA Vera Rubin NVL72

Eighteen trays with four GPUs and two Vera CPUs apiece yield 72 GPUs and 36 CPUs. [NVIDIA’s Vera Rubin NVL72 specifications](https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/) list 19.2 TB/s of local HBM4 bandwidth and 3 TB/s of bidirectional NVLink per GPU. At rack scope 72 × 3 = 216 TB/s summed over endpoints. To place experts across eight racks (576 GPUs), account separately for the NICs and network between the eight scale-up domains.

```mermaid
flowchart LR
    subgraph A["Vera Rubin NVL72 rack A"]
        A0["Local GPU"] <--> AS["NVLink 6 switches"]
        AS <--> A1["Local expert GPU"]
    end
    A0 <--> AN["Scale-out NIC"]
    AN <--> F["Scale-out fabric"]
    F <--> BN["NIC in rack B"]
    BN <--> B0["Remote expert GPU"]
```

### 3.5 AMD Helios

Helios uses 18 four-GPU trays with 72 MI455X or MI450X GPUs. AMD quotes 3.6 TB/s of bidirectional UALoE scale-up bandwidth per GPU. A MI455X rack has 31.104 TB aggregate HBM4, while a MI450X rack has 20.736 TB. Both expose the same peak local memory bandwidth per GPU. [AMD Helios and MI450X](https://www.amd.com/content/dam/amd/en/documents/products/accelerators/instinct/amd-instinct-mi450x-brochure.pdf)

### 3.6 Google TPU v7 Pod

Ironwood (TPU7x) connects up to 9,216 chips in a pod. A 4×4×4 cube has 64 chips, and 144 such cubes make up the full pod. Each chip lists six nearest-neighbor ICI links at 200 GB/s bidirectional per link.

**Worked topology example.** An 8×8×8 slice contains 512 chips or eight cubes. For a chip inside that slice, there are two links along each axis. The two X-axis links sum to 400 GB/s bidirectional, and all six sum to 1,200 GB/s bidirectional per chip. A collective can attain a different rate because its mapping and traffic pattern determine how many of those links it can use at once. [Google Cloud TPU7x topology](https://docs.cloud.google.com/tpu/docs/tpu7x#supported-configurations)

### 3.7 Cerebras wafer placement

In [weight-streamed training](../L3_Microarchitecture/09_Specialty_Accelerators.md#12-training-with-weight-streaming), parameters arrive from MemoryX and SwarmX distributes them across systems. The wafers process different examples. In [resident inference](../L3_Microarchitecture/09_Specialty_Accelerators.md#13-inference-with-layers-resident-in-sram), layers and state occupy distributed SRAM. Activations travel between placements.

The difference matters when sizing a rack. A CS-4 has three 44 GB WSE-3T wafers. Assign 36 GB of weights per wafer and 8 GB per wafer remains before workspace. A single stage needing 9 GB of KV cannot borrow idle local memory from another wafer without changing placement or moving data. [CS-4 configuration](../L3_Microarchitecture/09_Specialty_Accelerators.md#14-what-changed-with-cs-4)

### 3.8 Rack resources and measurement boundaries

| Resource | Vera Rubin NVL72 | Helios with MI455X | NVIDIA Groq 3 LPX |
|---|---|---|---|
| Accelerators | 72 GPUs | 72 GPUs | 256 LPUs |
| Aggregate local capacity | 20.736 TB HBM4 | 31.104 TB HBM4 | 128 GB SRAM |
| Placement decision | Keep frequent tensor-parallel collectives on NVLink | Place experts to balance UALoE traffic and HBM reads | Place feed-forward weights in SRAM and budget activation transfers |

All capacities use decimal units. The memory is distributed across devices. [Rubin](https://developer.nvidia.com/blog/inside-the-nvidia-rubin-platform-six-new-chips-one-ai-supercomputer/) · [Helios](https://www.amd.com/en/products/accelerators/instinct/mi400/mi455x.html) · [LPX](https://developer.nvidia.com/blog/inside-nvidia-groq-3-lpx-the-low-latency-inference-accelerator-for-the-nvidia-vera-rubin-platform/)

### 3.9 Worked example for expert placement

A model with 256 equal-size experts can place four experts on 40 GPUs and three on 32 GPUs in a 72-GPU domain (160 + 96 = 256). That balances weight capacity to within one expert. Routing can still overload a single rank. Capture the send/receive byte matrix for one decode batch and report the slowest rank's exchange time. Across two racks, also count the bytes crossing the boundary. Replicating a hot expert costs memory but can remove a repeated cross-rack transfer.

---

## 4. Mechanical Constraints

### 4.1 Floor Loading

A standard data center floor is rated for 500–1,000 kg/m² (raised floor) or 2,000 kg/m² (reinforced concrete). An NVL72 at 3,000 kg in a 0.6 m × 1.2 m footprint:

$$P_{floor} = \frac{3{,}000}{0.6 \times 1.2} = \frac{3{,}000}{0.72} = 4{,}167 \text{ kg/m}^2$$

This exceeds even reinforced concrete ratings. The solution: spread the load with base plates or use structural steel pedestals. Many NVL72 deployments require custom floor reinforcement.

### 4.2 Cabling Density

Count the cables leaving the cabinet separately from the internal NVLink copper backplane. In 100 DGX GB200 racks, 100 × 18 compute trays × 4 cluster ports gives **7,200 network endpoints**. With one cable per endpoint, that is 7,200 server-to-switch cables. Breakout assemblies can group endpoints at a switch. Add switch-to-switch, storage and management cabling from the actual port map, then check bend radius and service clearances for each cable type.

### 4.3 Acoustics

Air-cooled AI servers produce 80–90 dBA at 1 m. A row of 10 racks exceeds 100 dBA — requiring hearing protection. Liquid-cooled racks reduce fan speeds dramatically: the coolant handles most heat removal, and fans only provide airflow for SSDs, DIMMs, and VRMs. Typical liquid-cooled rack: 60–70 dBA — still loud, but within OSHA 8-hour exposure limits.

---

## 5. End-to-end Cause / Effect

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TD
    A["72 devices at 1,200 W = 86.4 kW"] --> B["Add 33.6 kW for other loads = 120 kW"]
    B --> C["About 14,000 CFM for a 15 °C air rise"]
    C --> D["Compare liquid cooling at a 10 °C water rise"]
    D --> E["45 GPM coolant flow + CDU + dry coolers"]

    F["224G PAM4 Nyquist = 56 GHz"] --> G["Cu trace ≤ 1 m"]
    G --> H["NVSwitch spine in rack center"]
    H --> I["Physical layout: GPU trays above/below"]

    J["120 kW at 12V = 10,000 A"] --> K["I²R loss = 10 kW in busbar"]
    K --> L["48V distribution (16× loss reduction)"]
    L --> M["PoL VRM: 48V→0.7V at 1,714 A"]

    N["Rack mass = 3,000 kg"] --> O["Floor loading > 4,000 kg/m²"]
    O --> P["Reinforced concrete or structural steel"]

    Q["72 DGX GB200 cluster ports per rack"] --> R["7,200 endpoints for 100 racks"]
    R --> S["Cable management = major planning exercise"]

    T["72 Rubin GPUs per rack"] --> U["NVLink 6 scale-up"]
    U --> V["Place frequent peer transfers locally"]
    V --> W["Measure scale-out traffic for remote experts"]
```

---

## 6. Numbers to memorize

| Quantity | Value | Why it matters |
|---|---|---|
| Illustrative rack power | 120 kW | Input to the cooling and distribution examples |
| GB200 NVL72 GPU count | 72 | 18 compute trays × 4 GPUs |
| GB200 NVL72 total GPU HBM | 13.4 TB HBM3e | Must shard weights and working state to fit per-GPU limits |
| GB200 NVL72 NVLink aggregate | 129.6 TB/s | Sum of bidirectional GPU endpoint ratings |
| DGX GB200 NVSwitch count | 9 trays × 2 chips × 72 ports | 1,296 switch ports |
| 48V vs 12V I²R loss | 16× reduction | 10 kW busbar loss → 625 W at 48V |
| GPU core current | ~1,714 A at 0.7 V | Requires VRM within mm of die |
| Ideal decoupling example | 5 mF | 1,000 A deficit for 100 ns and 20 mV discharge |
| D2C coolant flow (120 kW) | ~45 GPM | Water at ΔT=10°C; ~2.87 kg/s |
| Airflow for 120 kW | ~14,000 CFM | assumes a 15 °C air temperature rise |
| Two-phase h_fg (water) | 2,260 kJ/kg | 54× the sensible heat (C_p·ΔT = 41.8 kJ/kg) |
| NVL72 mass | ~3,000 kg | Floor loading ~4,167 kg/m² — needs reinforcement |
| DGX GB200 scale-out links | 72 × 400 Gb/s | 4 ConnectX-7 ports per compute tray |
| Helios UALoE domain | 72 GPUs | single-rack scale-up |
| Groq 3 LPX rack | 256 LPUs, 315 PFLOPS FP8 | 128 GB SRAM, 40 PB/s aggregate on-chip SRAM bandwidth |
| Rubin GPU HBM4 | 288 GB | a 175B model needs 350 GB for two-byte weights alone |
| Vera Rubin NVL72 aggregate HBM | 20.736 TB | 72 × 288 GB distributed |
| Vera Rubin NVL72 sparse NVFP4 inference peak | 3,600 PFLOPS | 72 × 50 PFLOPS |
| Vera Rubin NVL72 NVLink aggregate | 216 TB/s | 72 × 3 TB/s bidirectional per GPU |
| TPU v7 pod size | 9,216 chips | 144 cubes of 64 chips |
| Cerebras WSE-3 on-die BW | 21 PB/s | Aggregate local SRAM reads, separate from off-wafer traffic |
| Dry cooler capacity | ~500 kW per unit | 24 units for 12 MW cluster (100 NVL72s) |
| Coolant supply temperature | ~35°C (inlet) | Limited by HBM thermal limit of 95°C |

---

## 7. References

**Foundational**
- ASHRAE, *Thermal Guidelines for Data Processing Environments*, 5th Edition, 2021.
- The Green Grid, *PUE: A Comprehensive Examination of the Metric*, White Paper #49, 2012.
- JEDEC, *Thermal Measurement Methodology for Semiconductor Devices*, JESD51, 2023.

**Recent**
- NVIDIA, [DGX GB rack hardware](https://docs.nvidia.com/dgx/dgxgb200-user-guide/hardware.html) and [GB200 NVL72 specifications](https://www.nvidia.com/en-us/data-center/gb200-nvl72/).
- AMD, *Helios Rack Architecture Overview*, Financial Analyst Day 2025.
- Google Cloud, [TPU7x topology and supported configurations](https://docs.cloud.google.com/tpu/docs/tpu7x).
- Cerebras, *CS-3 System Architecture Guide*, 2025.
- Microsoft, "Lessons from Building Large-Scale AI Infrastructure," *ISCA 2025*.

**Cross-references**
- [Networking_and_Interconnect](01_Networking_and_Interconnect.md) — the topologies these racks implement.
- [Blackwell_Architecture](../L3_Microarchitecture/04_Blackwell_Architecture.md) — B200/B300 GPU specs.
- [Advanced_Packaging](../L1_Packaging_and_Memory/01_Advanced_Packaging.md) — package-level thermal interface.
- [Production_Architecture](../L8_Inference_and_Serving/15_Production_Architecture.md) — how racks become serving clusters.

---

**Up the stack:** [Storage_and_Model_Loading](03_Storage_and_Model_Loading.md), [Production_Architecture](../L8_Inference_and_Serving/15_Production_Architecture.md), [Distributed_Training](../L7_Training_Stack/03_Distributed_Training.md).
**Down the stack:** [Networking_and_Interconnect](01_Networking_and_Interconnect.md), [Blackwell_Architecture](../L3_Microarchitecture/04_Blackwell_Architecture.md), [Advanced_Packaging](../L1_Packaging_and_Memory/01_Advanced_Packaging.md).
