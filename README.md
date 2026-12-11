# Physics-Based Modeling and Rendering of Cross-Pressure Luminous Gas Discharges

An open-ended computer graphics & computational physics research project starting from **Modeling and Rendering Glow Discharge (SIGGRAPH 2025)** (Sivaram, Ramamoorthi, and Li) and systematically investigating real luminous gas-discharge phenomena across spatial geometry, temporal stiffness, gas swarm kinetics, and optical depth regimes.

- **Detailed Research Log:** [`notes/RESEARCH_LOG.md`](notes/RESEARCH_LOG.md)
- **Literature Notes:** [`notes/LITERATURE_NOTES.md`](notes/LITERATURE_NOTES.md)
- **Experimental Code (`Exp 01` – `Exp 13B`):** [`experiments/`](experiments/)
- **Quantitative Summaries & Figures:** [`results/`](results/)

---

## Key Research Findings & Contributions

Starting from a quantitative diagnostic audit of the SIGGRAPH 2025 baseline (`Exp 01`), we identified four structural gaps between real gas-discharge physics and existing graphics models, and formulated & validated a unified 3-stage computational framework:

1. **Minimal Governing Physics & 7-Order Stiffness Elimination (`Exp 02`, `Exp 04`, `Exp 06`):**
   - Proved via first-principles ablation that **Bipolar Drift-Diffusion + Poisson + Non-Local Electron Mean Energy (LMEA) + Radial Ambipolar Wall Loss** is the minimal PDE system that spontaneously forms all five axial glow zones (Cathode Dark Space → Negative Glow → Faraday Dark Space → Positive Column → Anode Glow) and $1/p$ similarity scaling.
   - Coupling the external ballast circuit equation ($V_{\text{gap}} + R_b I_{\text{cath}} = V_{\text{supply}}$) directly into a **Steady-State Coupled Newton-PTC** solver eliminates 7 orders of magnitude of temporal stiffness, converging to $\|F\| \sim 10^{-10}$ in **~180–220 ms** on CPU.
   - Validated on a Geissler constriction tube against an independent cold-start **True 2D Axisymmetric Reference**: **23.4× faster than 2D Newton (>500× vs 2D time-marching)**, achieving **PSNR = 28.36 dB**, **axial correlation = 0.9991**, **$V_{\text{gap}}$ error = 1.15%**, and constriction brightening **`9.32×` vs `8.70×`** (vs Seed Paper `9.26 dB / 0.37×`).

2. **Non-Axisymmetric Electrodes & Mesh-Free GPU 3D Stage 1 (`Exp 07`, `Exp 09`, `Exp 09b`, `Exp 11a`, `Exp 13A`, `Exp 13B`):**
   - On an asymmetric protruding cathode blade (`Exp 09`/`09b`), discovered that naive uncoupled parallel streamtubes suffer **inter-tube current filamentation streaks** and fail to converge; introducing **Transverse-Coupled Conformal Streamtubes (`K = 8`)** eliminates filamentation, restores the protruding-tip dark wake and insulating wall dimming, and runs **`7.8×` faster** than True 2D Cartesian Newton-PTC.
   - Implemented **GPU Antithetic Control-Variate 3D Walk-on-Stars (CV-WoSt)** in Slang compute on NVIDIA RTX A6000 (`Exp 13A`), solving 3D harmonic fields for a Nixie digit `"3"` inside a cylindrical glass bulb with **zero 3D volumetric mesh**: **`653×` faster** than CPU WoSt (`96.0 s → 147 ms` at 1,024 walks/pt) while reducing Jensen's gradient bias on extracted streamtube length $L_{\text{eff}}$ from **`31.3% → 1.14%`**.
   - Directly rendered the `48×48×24` GPU CV-WoSt volume (`362 ms`) + Newton-PTC Neon discharge (`180 ms`) inside an upright refractive glass Nixie cylinder in live 3D Vulkan/Slang spectral path tracing (`Exp 13B`, `3.56–5.96 ms/spp`).

3. **BOLSIG+/LXCat Electron Swarm Calibration Against Real Experimental Data (`Exp 11b`, `Exp 12A`):**
   - Validated against published laboratory measurements: Raizer (1991) Table 8.1 cathode fall, Raizer Fig. 8.19 / Francis (1956) Schottky $E/p$ vs $pR$ curves, and commercial Philips SOX LPS / SON HPS Sodium lamp chromaticity, CCT, and CIE CRI $R_a$ (de Groot & van Vliet 1986).
   - Replacing simplified constant-elastic-loss curves with smooth $C^2$ PCHIP splines of BOLSIG+/LXCat swarm transport (including Argon's Ramsauer-Townsend minimum) at zero extra solver cost slashed Schottky $E/p$ error vs lab measurements by **`34.3×` in Argon (`437.2% → 12.7%`, MAE `0.36 V/(cm·Torr)`)** and **`8.3×` in Neon (`339.4% → 40.7%`)**, while transparently diagnosing the direct-vs-stepwise $\text{N}_2(A^3\Sigma_u^+)$ ionization offset in molecular Nitrogen (`r = 0.9997`).

4. **Unified Cross-Pressure Spectral RTE & Broadened Hero-Wavelength IS (`Exp 03`, `Exp 08`, `Exp 10`, `Exp 12B`, `Exp 13B`):**
   - Integrated exact 16-step per-Hero-Wavelength Sodium resonance self-absorption RTE directly into live 3D Vulkan/Slang path tracing on RTX A6000 at only **`+5.6%`** steady-state GPU overhead (`5.92 → 6.25 ms/spp`).
   - Matches real commercial Sodium lamps: `0.1 Torr` LPS SOX (`xy=(0.569, 0.430), 1811 K, Ra=-40.6`), `15 Torr` SON HPS (`2012 K, Ra=+23.8, Δλ_rev=29.8 nm` vs real SON `2050 K, Ra≈23`), and `40 Torr` White-SON (`2695 K, Ra=+65.2`), whereas optically thin models collapse to monochrome orange (`Ra=-43..-37`) at all pressures.
   - Proposed **Broadened Emergent Spectral Importance Sampling** eliminates severe 589 nm trough fireflies on HPS lamps (`+1.13` to `+2.56 dB` PSNR, **`1.30×–1.80×` lower MSE** at equal 64 spp) and restores scene object hue diversity by **`2.46×–5.51×`**.
   - Merged both low-pressure LMEA multi-zone discharges and high-pressure self-reversed HID lamps into **one unified 6-regime Vulkan/Slang engine** (`Exp 12B`, `5.68 ms/spp` at `960×540, 256 spp`).

---

## Visual Highlights

### 1. Exact 2D Axisymmetric Steady-State Validation (`Exp 06`)
![Exp 06 Geissler 2D vs Q1D](results/exp06_steady_newton/exp06_exact_steady_2d_vs_q1d.png)

### 2. BOLSIG+/LXCat Swarm Calibration vs. Real Lab Data (`Exp 12A`)
![Exp 12A Swarm Calibration](results/exp12_unified_boltzmann/exp12a_swarm_validation.png)

### 3. Unified 6-Regime Live 3D Vulkan Gallery (`Exp 12B`)
![Exp 12B Unified Gallery](results/exp12_unified_boltzmann/exp12b_unified_6regime_comparison.png)

### 4. Cross-Pressure Self-Reversal, Spectral IS & Scene CRI in 3D Vulkan (`Exp 10`)
![Exp 10 Cross-Pressure Vulkan](results/exp10_pressure_vulkan/exp10_cross_pressure_vulkan.png)

### 5. Mesh-Free GPU Antithetic CV-WoSt (`Exp 13A`) & Live 3D Vulkan Nixie Tube + Streetlight CRI (`Exp 13B`)
![Exp 13A GPU CV-WoSt](results/exp13_gpu_wost_3d/exp13a_gpu_cv_wost.png)
![Exp 13B 3D Nixie and HID Hero](results/exp13_gpu_wost_3d/exp13b_3d_nixie_and_hid_hero.png)

---

## Complete Experiment Index

| Exp | Script | Focus | Key Quantitative Result |
|---|---|---|---|
| **01** | [`exp01_diagnose_seed.py`](experiments/exp01_diagnose_seed.py) | Seed Paper audit | Flat-top step profile (`r < 0.47 R`); `clamp(60)` on 43% of `siggraph`; shifted Druyvesteyn $\Delta xy = 0.41–0.61$ red halo |
| **02** | [`exp02_true_glow_1d.py`](experiments/exp02_true_glow_1d.py) | LFA vs LMEA 1D ablation | LFA fails FDS+PC (`PC/FDS = 1.03–1.11`); LMEA produces all 5 zones + $1/p$ scaling |
| **03** | [`exp03_spectral_pressure_physics.py`](experiments/exp03_spectral_pressure_physics.py) | High-P Na RTE & multi-band $T_e$ | Optically thin $\Delta xy = 0.141–0.348$ error; $\text{N}_2$ $\Delta xy = 0.408$, Ar+Hg $\Delta xy = 0.284$ |
| **04** | [`exp04_2d_reference_vs_q1d.py`](experiments/exp04_2d_reference_vs_q1d.py) | 2D time-marching & Schottky check | Radial profile matches $J_0(2.405 r/R)$ >99.9%; diagnosed 7-order temporal stiffness |
| **05** | [`exp05_striations_and_gases.py`](experiments/exp05_striations_and_gases.py) | Metastable striations test | Honest negative result: smooth single-metastable fluid model did not form striations (`mod=0.002`) |
| **06** | [`exp06_coupled_newton_validation.py`](experiments/exp06_coupled_newton_validation.py) | Exact steady 2D vs Q1D Newton-PTC | **23.4× speedup** (`221 ms` vs `5.16 s`), **PSNR = 28.36 dB**, `corr = 0.9991`, `V_err = 1.15%`, constriction `9.32× vs 8.70×` |
| **07** | [`exp07_harmonic_nixie_and_pressure.py`](experiments/exp07_harmonic_nixie_and_pressure.py) | 2D Laplace + Newton-PTC Nixie | Conformal sheath + hollow-cathode brightening; $p \cdot d_{\text{NG}} \approx 3.8–4.4\text{ Torr}\cdot\text{mm}$ |
| **08** | [`exp08_vulkan_3d_benchmark.py`](experiments/exp08_vulkan_3d_benchmark.py) | 3D Vulkan benchmark (RTX A6000) | **`8.64×` GPU speedup** on 427-curve `siggraph` (`34.41 → 3.98 ms/spp`) + axial/radial physics in `tube-bank` |
| **09/09b** | [`exp09_2d_cartesian_multistreamtube.py`](experiments/exp09_2d_cartesian_multistreamtube.py), [`exp09b_coupled_conformal_test.py`](experiments/exp09b_coupled_conformal_test.py) | Non-axisymmetric 2D Cartesian ref | Uncoupled tubes filament & fail; **`K=8` coupled conformal streamtubes** converge (`7.8×` faster), `PSNR=19.78 dB`, `V_err=4.71%` |
| **10** | [`exp10_pressure_self_reversal_vulkan.py`](experiments/exp10_pressure_self_reversal_vulkan.py) | Cross-P 3D Vulkan RTE, IS & CRI | **`+5.6%`** GPU cost; Broadened IS **`1.30×–1.80×` lower MSE**; HPS restores **`2.58×–5.51×`** floor hue diversity |
| **11a** | [`exp11a_wost_3d_nixie.py`](experiments/exp11a_wost_3d_nixie.py) | CPU 3D WoSt Stage 1 baseline | Mesh-free `MAE=0.0506`, diagnosed `96 s` CPU bottleneck & `31.3%` Jensen gradient bias |
| **11b** | [`exp11b_real_physics_validation.py`](experiments/exp11b_real_physics_validation.py) | Real published physics datasets | SOX/SON CRI dead-on (`2012 K, Ra=+23.8` vs `2050 K, Ra≈23`); $\text{N}_2$/Ne Schottky `r=0.999` |
| **12A** | [`exp12a_swarm_transport_validation.py`](experiments/exp12a_swarm_transport_validation.py) | BOLSIG+/LXCat swarm calibration | Ar error **`437% → 12.7%` (`34.3×`)**, Ne **`339% → 40.7%` (`8.3×`)**, $\text{N}_2$ `r=0.9997` |
| **12B** | [`exp12b_unified_vulkan_gallery.py`](experiments/exp12b_unified_vulkan_gallery.py) | Unified 6-regime Vulkan gallery | All 6 low-P LMEA + high-P self-rev HID regimes in ONE `5.68 ms/spp` RTX A6000 pass |
| **13A** | [`exp13a_gpu_cv_wost.py`](experiments/exp13a_gpu_cv_wost.py) | GPU Antithetic CV-WoSt (Slang) | **`653×` speedup** (`96 s → 147 ms`), $L_{\text{eff}}$ bias **`31.3% → 1.14%`**; `48×48×24` in `362 ms` |
| **13B** | [`exp13b_3d_nixie_and_hid_vulkan.py`](experiments/exp13b_3d_nixie_and_hid_vulkan.py) | 3D Nixie & 3-lamp HID in Vulkan | Crisp 3D refractive Nixie `"3"` (`3.56–5.96 ms/spp`) + LPS→SON→White-SON CRI (`2.46×–3.58×` chroma gain) |

---

## Reproducing the Experiments

### Hardware & Software Environment Tested
- **GPU:** NVIDIA RTX A6000 (48 GB VRAM, Vulkan 1.4.329, Driver 595.84)
- **CPU:** Intel Xeon Platinum 8352V @ 2.10 GHz
- **Python Stack:** Python 3.13, `numpy`, `scipy`, `matplotlib`, `pillow`, `slangpy>=0.43`

### Setup
1. For pure CPU physics/PDE experiments (`Exp 01` – `Exp 07`, `Exp 09/09b`, `Exp 11a/11b`, `Exp 12A`), only `numpy`, `scipy`, `matplotlib`, and `pillow` are required:
   ```bash
   python experiments/exp06_coupled_newton_validation.py
   python experiments/exp12a_swarm_transport_validation.py
   ```
2. For GPU Slang compute (`Exp 13A`) and live 3D Vulkan spectral path-tracing experiments (`Exp 08`, `Exp 10`, `Exp 12B`, `Exp 13B`), clone the untouched SIGGRAPH 2025 baseline renderer into `code/glow` (commit `1b895af`) and run:
   ```bash
   git clone https://github.com/iveevi/glow.git code/glow
   cd code/glow && git checkout 1b895af && cd ../..
   python experiments/exp13a_gpu_cv_wost.py
   python experiments/exp12b_unified_vulkan_gallery.py
   python experiments/exp13b_3d_nixie_and_hid_vulkan.py
   ```
   *(Note: Update `WORKDIR` at the top of each script if running outside `/mnt/sda/ubuntu/lkx/papers/paper_con11`.)*

---

## Phase II – Phase IV Open-Ended Research Progression (Independent Scientific Audit + 3 Research Directions)

All Phase I history (`Exp 01`–`Exp 13B`, tag `phase1-baseline`) is preserved untouched above. Starting in Phase II, we conducted an independent **Claim–Evidence Scientific Audit** and expanded into **three independent research tracks** (`phase2/`, `phase3/`, `phase4/`):

- **Phase II — Scientific Audit (`P0.1`–`P0.4`) & Initial Exploration (`Exp A1–A2`, `Exp B1–B2`, `Exp C1–C3`):**
  - Claim–Evidence Audit: [`phase2/notes/CLAIM_EVIDENCE_AUDIT.md`](phase2/notes/CLAIM_EVIDENCE_AUDIT.md)
  - Traceable External Scientific Data (IST-Lisbon LXCat + BOLOS + CIE 15:2004): [`phase2/data/SOURCES.md`](phase2/data/SOURCES.md)
  - Literature Positioning (incl. SIGGRAPH Asia 2025 & SIGGRAPH 2026): [`phase2/notes/LITERATURE_PHASE2.md`](phase2/notes/LITERATURE_PHASE2.md)
  - Phase II Overview: [`phase2/notes/PHASE2_OVERVIEW.md`](phase2/notes/PHASE2_OVERVIEW.md)
- **Phase III — Deepening Across All Three Directions (`Exp C4–C5`, `Exp B3–B4`, `Exp A3–A4`):**
  - Overview & Logs: [`phase3/notes/PHASE3_OVERVIEW.md`](phase3/notes/PHASE3_OVERVIEW.md) ([Dir C](phase3/notes/PHASE3_DIR_C_LOG.md) | [Dir B](phase3/notes/PHASE3_DIR_B_LOG.md) | [Dir A](phase3/notes/PHASE3_DIR_A_LOG.md))
- **Phase IV — Capstone Experiments (`Exp C6`, `Exp B5`, `Exp A5`):**
  - Overview & Logs: [`phase4/notes/PHASE4_OVERVIEW.md`](phase4/notes/PHASE4_OVERVIEW.md) ([Dir C](phase4/notes/PHASE4_DIR_C_LOG.md) | [Dir B](phase4/notes/PHASE4_DIR_B_LOG.md) | [Dir A](phase4/notes/PHASE4_DIR_A_LOG.md))

### Capstone Highlights (`phase4/`)
1. **Direction C — Unified $O(1)$-Register Joint Hessian-Trace Debiasing for Monte Carlo PDE Solvers (`Exp C1`–`C6`):**
   - Verified on **TRUE 3D Mixed Dirichlet+Neumann Walk-on-Stars** (`wost3d_neumann_octant.slang`, RTX A6000, `0.0%` GPU overhead): empirical bias convergence improves from $O(N^{-1.00})$ to **$O(N^{-2.16\ldots-2.27})$** (`u^2||\nabla u||^2` bias `1,246x` lower at `N=1024`; `0.5||\nabla u||^2` hits noise floor at `N=64`).
   - Verified on **3D Vector Elasticity** (`wos3d_elasticity_vm.slang`, `0.0%` GPU overhead): Strain Energy $W$ bias **`1,475x` lower** at `N=32`, 3D von Mises stress $\sigma_{\text{vM}}$ bias **`104x` lower** at `N=512`, with strictly lower pointwise RMSE at every budget and strict Pareto dominance under spatial reuse.
2. **Direction B — Elenbaas-Heller Multi-Species Physics & 3D Parametric Chordal LUT Rendering (`Exp B1`–`B5`):**
   - Self-consistent Elenbaas-Heller + full NIST `Na I + Hg I + Xe I` + blue continuum matches real measured CIE `HP1` (`Duv=+0.00099` vs `+0.00078`) and `HP2` (`CCT=2561 K` vs `2506 K`, `Duv=-0.00018` vs `+0.00071`, `TM-30 Rf=85.4` vs `82.3`, `cos=0.974`).
   - Compact `400 KB` 3D Parametric Chordal LUT renders a 26-segment **3D curved S-bend + Y-branched variable-radius glass tube network** live on RTX A6000 Vulkan at **`29.61 dB`** vs Direct 16-Step GPU Ray-Marching (`+13.1 dB` vs Phase I) with **`11x` lower marginal RTE shading cost**.
3. **Direction A — Vectorized Analytical Block-Jacobian Adaptive Hybrid 3D & Real LXCat Stepwise Kinetics (`Exp A1`–`A5`):**
   - Monolithic Hybrid 2D-Sheath + Low-Rank Bulk closes Phase I's non-axisymmetric electrode gap (`30.7–32.6 dB`, `5.1–9.2x` faster, 12/12 `conv=True`).
   - Exact Analytical Block-Jacobian (`5.63e-6` vs FD) cuts 3D Jacobian time **`~45x`** (`0.83 s` across 65 iters), cutting 3D Adaptive Hybrid to **`6.52 s`** (`2.1x` vs Analytical 3D, `8.8x` vs Phase III 3D).
   - Zero-fit real IST-Lisbon `Ar_LXCat.txt` + BOLOS + $\text{Ar}(4s)$ stepwise ionization slashes Raizer Fig. 8.19 Argon error **`7.1x` (`178.9% -> 25.1%`)** and reproduces textbook cathode fall + low-field positive column (`E/p = 3.66 V/(cm·Torr)`) in 3D.
