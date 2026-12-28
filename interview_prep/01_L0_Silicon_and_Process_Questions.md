# L0 — Silicon and Process: Interview Questions

Consolidated interview Q&A and worked problems from every page in `L0_Silicon_and_Process/`, moved here to keep topic pages focused on concepts. Each section links back to its source page for full context.

---

## Silicon for AI — Physics, Process, Yield, Power

*From [Silicon_For_AI.md](../L0_Silicon_and_Process/01_Silicon_For_AI.md)*

**Q1.** *A foundry reports 0.12 defects/cm² with clustering parameter α = 1.8. What die area gives 50% raw yield?*

Use the negative binomial model $Y=(1+AD_0/\alpha)^{-\alpha}$. Rearranging gives $A=(\alpha/D_0)(Y^{-1/\alpha}-1)$. Substitute the inputs to get 7.05 cm², or about 705 mm². To estimate the benefit of spare units, identify which defects are repairable and where those units sit on the die.

**Q2.** *A load rises by 600 A in 0.8 ns. Can all of that step flow through an 80 pH package connection on a 0.7 V rail?*

1. The proposed slope is 7.5 × 10¹¹ A/s. Multiplying by 80 × 10⁻¹² H gives **60 V**. The proposed waveform is inconsistent with this supply.
2. With a 600 mV minimum and 50 mV of resistive loss, 50 mV remains. If all of that were available for the inductance, its current could change by only 0.05 V × 0.8 ns / 80 pH = 0.5 A in that time.
3. Local stored charge must supply most of the transient, or the load must ramp more slowly. [Work through the capacitor model](../L0_Silicon_and_Process/01_Silicon_For_AI.md#74-sizing-local-decoupling).

**Q3.** *A designer targets a 600 mm² logic die on a layer with a 429 mm² exposure field. Can we infer the package die count?*

The area exceeds a single exposure field. The designer can investigate stitching fields on one die or splitting logic across dies. Two 300 mm² pieces pass the area check, but each must also fit the field dimensions. Splitting adds interconnect, assembly and testing costs. Compare those costs with stitch alignment and yield before predicting a package architecture. [IEDM 2026 example](../L0_Silicon_and_Process/01_Silicon_For_AI.md#44-curved-metal-tracks-at-iedm-2026)

**Q4.** *How do switching power and leakage respond to different device changes?*

For fixed capacitance, activity and frequency, changing the supply from 0.70 to 0.65 V scales dynamic power by (0.65/0.70)² ≈ 0.862. Separately, at a fixed 200 mV threshold, improving subthreshold swing from 70 to 62 mV per decade reduces the modeled off-current by a factor of 10^(200/62 − 200/70) ≈ 2.34. These calculations isolate two effects. Predicting total chip power requires the original split between dynamic power and leakage.

**Q5.** *How many HBM stacks fit beside 800 mm² of logic within a hypothetical 2,800 mm² interposer budget? Assume 140 mm² per stack with clearance.*

Subtract logic area, leaving 2,000 mm². Dividing by 140 and rounding down gives an upper bound of **14 stacks**. Twelve stacks consume 2,480 mm² including logic, leaving 320 mm². Check shape, routing, power delivery and the number of memory interfaces before accepting that layout.
