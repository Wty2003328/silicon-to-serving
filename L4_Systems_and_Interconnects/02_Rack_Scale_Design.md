# Rack-Scale Design — Power, Thermal, and Mechanical Engineering of AI Racks

> **Layer:** L4.
> **Prerequisites:** [Networking_and_Interconnect](01_Networking_and_Interconnect.md), [Blackwell_Architecture](../L3_Microarchitecture/04_Blackwell_Architecture.md), [Advanced_Packaging](../L1_Packaging_and_Memory/01_Advanced_Packaging.md).
> **Hands off to:** [Storage_and_Model_Loading](03_Storage_and_Model_Loading.md), [Production_Architecture](../L8_Inference_and_Serving/15_Production_Architecture.md), [Distributed_Training](../L7_Training_Stack/03_Distributed_Training.md).

---

## 0. Why this page exists

A single B300 GPU draws 1,200 W. An NVL72 rack with 72 GPUs, 9 NVSwitch ASICs, 36 Grace CPUs, and associated memory draws 120–140 kW. This is 10–15× the power density of a traditional data center rack (8–12 kW). The rack is no longer a convenient housing for servers — it is a carefully engineered system with its own power distribution, liquid cooling loops, mechanical constraints, and cabling architecture. Every design choice (48 V vs 12 V distribution, copper backplane vs optical, air vs liquid) cascades into the economics and reliability of the entire cluster.

The four invariants:

1. **48 V distribution is mandatory above ~40 kW/rack** — I²R losses at 12 V would melt copper busbars.
2. **Direct-to-chip liquid cooling is mandatory above ~60 kW/rack** — air cooling cannot remove heat fast enough.
3. **Copper backplane length limits topology** — NVL72's copper spine forces NVSwitch trays to the rack center, dictating the physical layout.
4. **Rack mass and floor loading constrain density** — a fully loaded NVL72 weighs ~3,000 kg, requiring reinforced concrete floors rated at 2,500+ kg/m².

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

Reduction factor: $\left(\frac{12}{48}\right)^2 = 16\times$. Losses drop from 10 kW to 625 W — a savings of 9.375 kW per rack. Across a 10,000-rack cluster: 93.75 MW saved, worth ~$82M/year at $0.10/kWh.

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

At the GPU, 48 V must be stepped down to the core voltage $V_{dd} \approx 0.7$ V — a ratio of 68:1. A single B300 GPU at 1,200 W and 0.7 V draws:

$$I_{core} = \frac{1{,}200}{0.7} \approx 1{,}714 \text{ A}$$

Delivering 1,714 A requires multiphase buck converters (VRMs) placed within millimeters of the die. A typical VRM design uses 16–24 phases, each carrying ~70–100 A. The key constraint is **di/dt voltage droop**:

$$\Delta V = L \cdot \frac{di}{dt} + R_{trace} \cdot I$$

A GPU executing a kernel can ramp from idle (~100 A) to full load (~1,714 A) in ~10 ns:

$$\frac{di}{dt} = \frac{1{,}614}{10 \times 10^{-9}} = 1.614 \times 10^{11} \text{ A/s}$$

With PCB trace inductance $L \approx 0.5$ nH and resistance $R \approx 0.1\,m\Omega$:

$$\Delta V = 0.5 \times 10^{-9} \times 1.614 \times 10^{11} + 0.1 \times 10^{-3} \times 1{,}714 = 80.7 \text{ mV} + 0.17 \text{ mV}$$

The inductive term dominates: 80.7 mV of droop on a 700 mV rail is 11.5%. Modern GPUs tolerate ±5%, so decoupling capacitors (tens of mF of MLCCs) are placed on the package substrate to supply the transient current. The capacitors must provide charge for the duration of the transient (~100 ns) before the VRM can respond:

$$Q = I \cdot \Delta t = 1{,}714 \times 100 \times 10^{-9} = 171 \text{ μC}$$

$$C_{min} = \frac{Q}{\Delta V_{max}} = \frac{171 \times 10^{-6}}{0.05 \times 0.7} = \frac{171 \times 10^{-6}}{0.035} \approx 4.9 \text{ mF}$$

This is why AI accelerator packages have massive decoupling capacitor arrays on the substrate — the interposer and package together carry ~5–10 mF of MLCCs.

---

## 2. Thermal Engineering

### 2.1 Why Air Cooling Fails Above 40 kW

Air cooling removes heat via forced convection. The heat transfer rate:

$$Q = \dot{V}_{air} \cdot \rho \cdot C_p \cdot \Delta T$$

where $\dot{V}_{air}$ is volumetric flow rate, $\rho \approx 1.2$ kg/m³, $C_p \approx 1{,}005$ J/(kg·K), and $\Delta T$ is the allowed temperature rise (typically 15–20°C).

For a 120 kW rack with $\Delta T = 15$°C:

$$\dot{V}_{air} = \frac{120{,}000}{1.2 \times 1{,}005 \times 15} \approx 6.63 \text{ m³/s} = 14{,}000 \text{ CFM}$$

A typical CRAC (Computer Room Air Conditioning) unit delivers ~10,000 CFM. A single NVL72 rack needs more air than one CRAC unit can provide. With 10 racks per row, the facility needs dedicated HVAC larger than most commercial buildings. Air cooling is physically and economically infeasible.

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

For water at 1 atm: $h_{fg} \approx 2{,}260$ kJ/kg — 540× more energy per kg than a 10°C sensible heat rise ($C_p \cdot \Delta T = 4{,}184 \times 10 = 41.8$ kJ/kg).

For a 200 kW rack with 90% evaporation:

$$\dot{m}_{evap} = \frac{0.9 \times 200{,}000}{2{,}260 \times 10^3} \approx 0.08 \text{ kg/s}$$

$$\dot{m}_{sensible} = \frac{0.1 \times 200{,}000}{4{,}184 \times 10} \approx 0.48 \text{ kg/s}$$

Total flow: ~0.56 kg/s = 8.9 GPM — 5× less than single-phase at 120 kW. However, two-phase introduces engineering challenges:

1. **Vapor quality management**: partial boiling creates two-phase flow regimes (bubbly, slug, annular) with very different heat transfer coefficients
2. **Pressure containment**: vapor pressure increases exponentially with temperature; system must be rated for peak pressure
3. **Critical heat flux (CHF)**: if local heat flux exceeds CHF, a vapor film forms and temperature spikes catastrophically ($\Delta T > 100$°C in milliseconds)

Common two-phase coolants: R-1234ze (low GWP refrigerant), Novec 7100 (3M dielectric fluid), or water at sub-atmospheric pressure.

---

## 3. Rack-Scale System Architectures

### 3.1 NVIDIA GB200 NVL72

The NVL72 is the reference AI rack for 2025–2026.

**Compute**: 72 B200/B300 GPUs + 36 Grace CPUs (2 GPUs per Grace CPU, 18 compute trays × 2 GPUs each).

**Interconnect**: 9 NVSwitch ASICs in a copper backplane spine.

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TB
    subgraph NVL72["NVL72 Rack (side view)"]
        direction TB
        subgraph Upper["Upper GPU Trays (0-3)"]
            UT0["Tray 0: 2× B300 + 1× Grace"]:::tray
            UT1["Tray 1: 2× B300 + 1× Grace"]:::tray
            UT2["Tray 2: 2× B300 + 1× Grace"]:::tray
            UT3["Tray 3: 2× B300 + 1× Grace"]:::tray
        end
        subgraph Spine["NVSwitch Spine (center)"]
            NS0["NVSwitch 0-4"]:::nvs
            NS1["NVSwitch 5-8"]:::nvs
        end
        subgraph Lower["Lower GPU Trays (4-7)"]
            LT0["Tray 4: 2× B300 + 1× Grace"]:::tray
            LT1["Tray 5: 2× B300 + 1× Grace"]:::tray
            LT2["Tray 6: 2× B300 + 1× Grace"]:::tray
            LT3["Tray 7: 2× B300 + 1× Grace"]:::tray
        end
    end
    Upper -->|"Cu backplane ≤ 1m"| Spine
    Spine -->|"Cu backplane ≤ 1m"| Lower
    classDef tray fill:#fde68a,stroke:#b45309,color:#000
    classDef nvs fill:#bae6fd,stroke:#0369a1,color:#000
```

**Key numbers**:
- Total GPU compute (FP4): $72 \times 4.5 = 324$ PFLOP/s
- Total GPU HBM3e on GB200 NVL72: 13.4 TB for the rack, per the [NVIDIA rack specification](https://www.nvidia.com/en-us/data-center/gb200-nvl72/). Use the per-system spec when estimating model residency.
- Total NVLink BW: 129.6 TB/s (non-blocking)
- TDP: ~120–140 kW (depending on B200 vs B300 mix)
- Power: 48 V distribution, ~10 PSUs × 15 kW
- Cooling: D2C liquid, ~45 GPM
- Mass: ~3,000 kg fully loaded
- Network uplinks: 9 × NDR400 (3.6 Tb/s per NVSwitch × 9 = 32.4 Tb/s total scale-out BW)

### 3.2 NVIDIA NVL36x2 — Split-Rack Alternative

NVL36x2 is an alternative deployment configuration that splits the 72-GPU NVLink domain into two independent 36-GPU half-racks. It targets customers whose facilities cannot support a full 120 kW single-rack deployment.

**Architecture:**

- Each half-rack contains 36 GPUs, 18 Grace CPUs, and its own NVSwitch tray (9 NVSwitch ASICs per half).
- The two halves are connected via extended NVLink cables routed through the NVSwitch ASICs, maintaining a single 72-GPU NVLink domain.
- Each half-rack draws ~60–70 kW — within reach of facilities provisioned for 40–80 kW/rack.

**Tradeoffs vs. full NVL72:**

| Property | NVL72 (full rack) | NVL36x2 (split rack) |
|---|---|---|
| GPUs | 72 in one cabinet | 72 across two cabinets |
| NVSwitch location | Single spine (9 ASICs) | Two spines (9 + 9 ASICs) |
| Intra-half NVLink latency | ~1× baseline | ~1× baseline |
| Cross-half NVLink latency | N/A (all local) | ~2× intra-half (extended cables) |
| Per-rack TDP | ~120–140 kW | ~60–70 kW per half |
| Cooling per rack | D2C liquid (45 GPM) | D2C liquid (~22 GPM per half) |
| Floor loading | ~3,000 kg / ~4,167 kg/m² | ~1,500 kg per half — more manageable |
| Mechanical flexibility | Requires reinforced floor, 120 kW feed | Two standard 60 kW positions |

**Key implications:**

- **Cross-half latency**: traffic that crosses from one half to the other experiences roughly 2× the within-half latency due to longer cable runs and an additional hop through the NVSwitch fabric. For tensor-parallel workloads where every GPU communicates every step, full NVL72 remains preferred.
- **Power and cooling flexibility**: each half-rack requires only ~60 kW, making deployment feasible in facilities provisioned for 40–80 kW/rack — a much larger addressable market than the 120 kW tier.
- **Mechanical**: each half-rack weighs ~1,500 kg, reducing floor-loading requirements from >4,000 kg/m² to ~2,000 kg/m² — within standard reinforced concrete ratings without custom pedestals.

**When to choose NVL36x2 over NVL72:**

- The facility cannot provision a 120 kW power feed or reinforced floor for a single cabinet.
- The workload uses tensor parallelism ≤ 36 (e.g., TP=8 with pipeline parallelism across halves), minimizing cross-half traffic.
- Deployment agility matters more than peak TP performance.

**When to stay with full NVL72:**

- Maximum tensor-parallel performance is required (TP > 36, or all-reduce patterns that span all 72 GPUs).
- The facility can support 120+ kW per rack and reinforced floor loading.
- Lowest-latency all-reduce is a hard requirement.

### 3.3 NVIDIA Groq 3 LPX

LPX connects 256 LPUs with 128 GB aggregate SRAM. NVIDIA specifies 40 PB/s **inside the SRAM arrays**, 640 TB/s **between LPUs**, and 315 PFLOPS peak FP8 compute. In heterogeneous decode, attention can stay with the GPU's KV state while expert weights reside on LPUs. Size the activation traffic at that boundary before counting either peak toward the decode budget. [LPX architecture](https://developer.nvidia.com/blog/inside-nvidia-groq-3-lpx-the-low-latency-inference-accelerator-for-the-nvidia-vera-rubin-platform/)

### 3.4 NVIDIA Vera Rubin NVL72

Eighteen compute trays each hold four GPUs and two Vera CPUs. NVLink switches connect the 72 GPUs. Scale-out NICs connect racks. A design using eight such racks has 576 GPUs across eight local domains. Cross-rack expert exchanges include a scale-out hop. [NVIDIA topology](https://developer.nvidia.com/blog/inside-the-nvidia-rubin-platform-six-new-chips-one-ai-supercomputer/)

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

### 3.7 Cerebras CS-3 + MemoryX + SwarmX

Cerebras takes a fundamentally different approach: one wafer-scale engine (WSE-3) per system:

- **WSE-3**: 4 trillion transistors, 900,000 AI-optimized cores, 44 GB on-chip SRAM
- **MemoryX**: external DRAM pool (up to 1.2 TB) connected via high-BW links
- **SwarmX**: multi-system interconnect for training across multiple CS-3 units
- **On-die BW**: 21 PB/s (unmatched by any GPU)
- **TDP**: ~15 kW per CS-3 system (not rack — a single desktop-sized unit)
- **Scaling**: SwarmX connects up to 2,048 CS-3 units = ~1.8 billion cores

The Cerebras approach eliminates the traditional memory wall by placing all parameters in on-chip SRAM during compute, streaming weights from MemoryX as needed.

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

NVL72 uses a copper backplane for NVLink, avoiding external cabling within the rack. However, scale-out cabling is significant:

- Each NVSwitch has 4 NDR400 uplinks (200 Gb/s per direction × 4 = 800 Gb/s per NVSwitch)
- 9 NVSwitches × 4 = 36 NDR400 cables exiting the rack
- Each NDR400 cable is a bundle of 8× 50G SerDes pairs in a QSFP-DD form factor
- Cable diameter: ~6 mm per cable, 36 cables = ~2,000 mm² of cable cross-section

At 36 cables per rack and 100 racks per cluster: 3,600 NDR cables to manage. Cable routing and bending radius (minimum ~40 mm for NDR) becomes a significant physical planning exercise.

### 4.3 Acoustics

Air-cooled AI servers produce 80–90 dBA at 1 m. A row of 10 racks exceeds 100 dBA — requiring hearing protection. Liquid-cooled racks reduce fan speeds dramatically: the coolant handles most heat removal, and fans only provide airflow for SSDs, DIMMs, and VRMs. Typical liquid-cooled rack: 60–70 dBA — still loud, but within OSHA 8-hour exposure limits.

---

## 5. End-to-end Cause / Effect

```mermaid
%%{init: {"flowchart": {"defaultRenderer": "elk", "nodeSpacing": 60, "rankSpacing": 60, "htmlLabels": false}}}%%
flowchart TD
    A["B300 TDP = 1,200 W"] --> B["72 GPUs = ~120 kW/rack"]
    B --> C["Air cooling infeasible (>40 kW limit)"]
    C --> D["D2C liquid cooling mandatory"]
    D --> E["45 GPM coolant flow + CDU + dry coolers"]

    F["224G PAM4 Nyquist = 56 GHz"] --> G["Cu trace ≤ 1 m"]
    G --> H["NVSwitch spine in rack center"]
    H --> I["Physical layout: GPU trays above/below"]

    J["120 kW at 12V = 10,000 A"] --> K["I²R loss = 10 kW in busbar"]
    K --> L["48V distribution (16× loss reduction)"]
    L --> M["PoL VRM: 48V→0.7V at 1,714 A"]

    N["Rack mass = 3,000 kg"] --> O["Floor loading > 4,000 kg/m²"]
    O --> P["Reinforced concrete or structural steel"]

    Q["36 NDR uplinks per rack"] --> R["3,600 cables per 100-rack cluster"]
    R --> S["Cable management = major planning exercise"]

    T["72 Rubin GPUs per rack"] --> U["NVLink 6 scale-up"]
    U --> V["Place frequent peer transfers locally"]
    V --> W["Measure scale-out traffic for remote experts"]
```

---

## 6. Numbers to memorize

| Quantity | Value | Why it matters |
|---|---|---|
| NVL72 TDP | ~120–140 kW | 10–15× traditional rack; liquid cooling mandatory |
| NVL72 GPU count | 72 B200/B300 | Largest NVLink domain; TP ≤ 72 without leaving rack |
| GB200 NVL72 total GPU HBM | 13.4 TB HBM3e | Must shard weights and working state to fit per-GPU limits |
| NVL72 NVLink aggregate | 129.6 TB/s | Strictly non-blocking by design |
| NVL72 NVSwitch count | 9 × 144-port ASICs | Copper backplane spine in rack center |
| 48V vs 12V I²R loss | 16× reduction | 10 kW busbar loss → 625 W at 48V |
| GPU core current | ~1,714 A at 0.7 V | Requires VRM within mm of die |
| Decoupling capacitance needed | ~5–10 mF on package | di/dt transient: 0→1,714 A in ~10 ns |
| D2C coolant flow (120 kW) | ~45 GPM | Water at ΔT=10°C; ~2.87 kg/s |
| Air cooling limit | ~40 kW/rack | 14,000 CFM needed for 120 kW — impractical |
| Two-phase h_fg (water) | 2,260 kJ/kg | 540× more than sensible heat (C_p·ΔT = 41.8 kJ/kg) |
| NVL72 mass | ~3,000 kg | Floor loading ~4,167 kg/m² — needs reinforcement |
| NVL72 scale-out links | 36 NDR400 cables | 9 NVSwitches × 4 uplinks each |
| Helios UALoE domain | 72 GPUs | single-rack scale-up |
| Groq 3 LPX rack | 256 LPUs, 315 PFLOPS FP8 | 128 GB SRAM, 40 PB/s aggregate on-chip SRAM bandwidth |
| Rubin GPU HBM4 | 288 GB | a 175B model needs 350 GB for two-byte weights alone |
| Vera Rubin NVL72 aggregate HBM | 20.736 TB | 72 × 288 GB distributed |
| Vera Rubin NVL72 NVFP4 inference peak | 3,600 PFLOPS | 72 × 50 PFLOPS |
| Rubin Ultra TDP (projected) | ~1,800 W | Approaches D2C liquid cooling practical limit |
| TPU v7 pod size | 9,216 chips | 144 cubes of 64 chips |
| Cerebras WSE-3 on-die BW | 21 PB/s | Inverts the roofline; compute-bound on almost everything |
| Dry cooler capacity | ~500 kW per unit | 24 units for 12 MW cluster (100 NVL72s) |
| Coolant supply temperature | ~35°C (inlet) | Limited by HBM thermal limit of 95°C |

---

## 7. References

**Foundational**
- ASHRAE, *Thermal Guidelines for Data Processing Environments*, 5th Edition, 2021.
- The Green Grid, *PUE: A Comprehensive Examination of the Metric*, White Paper #49, 2012.
- JEDEC, *Thermal Measurement Methodology for Semiconductor Devices*, JESD51, 2023.

**Recent**
- NVIDIA, *GB200 NVL72 Rack Architecture White Paper*, GTC 2025.
- AMD, *Helios Rack Architecture Overview*, Financial Analyst Day 2025.
- Google, "TPU v7 System Design," *ISCA 2026* (projected).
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
