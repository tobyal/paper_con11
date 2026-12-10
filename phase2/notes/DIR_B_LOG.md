# Phase II — Direction B Research Log: Emissive Media & Directional Spectral Rendering

## 1. Research Question & Basis
Phase 0 Audit (`p0_3_spectral_rte_cie_verification.py`) uncovered three structural flaws in Phase I's Direction B (`Exp 10`, `Exp 12B`, `Exp 13B`):
1. **View-Independent Self-Absorption Failure:** Integrating along a fixed transverse radial path ignores actual 3D ray direction $\theta$ and impact parameter $b$. At grazing angles ($\theta = 75^\circ$), chord length grows by $\sec\theta = 3.86\times$, causing **`Spec L1 = 0.480–0.499`** and **`Δuv = 0.0350` (`11×` human JND)**.
2. **Invalid Colorimetry & Missing Real Spectra:** Phase I used 8 hand-crafted Gaussian reflectances labeled as "CIE CRI" and compared against commercial catalog scalars rather than measured spectra.
3. **Resonance-Line Optical Stiffness:** High-pressure sodium (HPS) D-lines reach optical depth $\tau_{\max} \approx 4.1\times 10^3$ at 589 nm line core vs. $\tau \sim 10^{-2}$ in wings — a $10^5\times$ dynamic range that breaks standard majorant/null-scattering Monte Carlo tracking (`Miller et al. SIGGRAPH 2019`).

## 2. Hypotheses Tested
- **H-B1 (Physical Mixture vs. Real CIE Spectra):** Adding realistic Hg/Xe buffer-gas broadening and subordinate lines to LTE Na models moves predicted spectra closer to real measured CIE 15:2004 `HP1` and `HP2` illuminants under standard CIE 13.3-1995 `Ra` and ANSI/IES TM-30-18 `Rf`, while exposing where prescribed-temperature LTE breaks down (`Duv`).
- **H-B2 (Exact 3D Directional RTE vs. Null-Scattering & Compact Chordal Representation):** Because axisymmetric cylindrical/tubular discharge segments are parameterized by only two ray invariants — normalized impact parameter $b/R \in [0,1)$ and obliquity $\sec\theta = 1/\sin\alpha \ge 1$ — precomputing a tiny **2D Directional Chordal Radiance Table** $I(\lambda; b/R, \sec\theta)$ (`12×10×128`, `60–66 KB`) eliminates both view-independent bias and null-scattering variance at **$O(1)$ GPU lookup cost**.

## 3. Experiments & Baselines Implemented
- **`phase2/audit/p0_3_spectral_rte_cie_verification.py`**: Analytical RTE unit tests ($\tau \in \{10^{-4}, 1, 10^3\}$), directional audit ($\theta = 0^\circ..75^\circ$), and `colour-science 0.4.7` CIE 13.3 + TM-30 validation against real CIE `HP1/HP2`.
- **`phase2/dirB_emissive_spectral/expB1_directional_rte_and_mixture.py`**:
  - Part B1: Pure Na vs. Na–Hg–Xe LTE mixture (5 nm CIE bandpass convolution) vs. real measured CIE `HP1` & `HP2`.
  - Part B2: Equal-cost 3D cylindrical directional RTE benchmark across **20 rays** ($\theta = 0^\circ..74^\circ, b/R = 0..0.88$), 141 wavelengths, 12 random seeds, comparing: (1) Phase I View-Independent Approx, (2) Ratio Tracking (`Miller 2019`, 32 spp), (3) Stratified Exponential Ray-March (`K=8`, 32 spp), (4) Direct 16-step 3D Chord Exponential March, (5) **Proposed 2D Chordal Table (`12×10`)**, all against a 512-node Gauss-Legendre exact reference.
- **`phase2/dirB_emissive_spectral/expB2_directional_vulkan_3d.py`**: Live 3D Vulkan/Slang path-tracing integration on **NVIDIA RTX A6000** (`640×360, 256 spp`), reading actual `wavefront.buffers.direction[request.path].xyz` to query the `60 KB` `12×10×128` 2D Chordal Table at Normal (`0°`) vs. Grazing (`~68°`) camera angles.

## 4. Quantitative & Qualitative Results

### Part A — Real Measured CIE `HP1/HP2` Validation (`p0_3` + `expB1`, `colour-science 0.4.7`)
| Model / Reference | CCT (K) | Duv | CIE 13.3 $R_a$ | TM-30 $R_f$ | Spectral Cos vs. Real |
|---|---:|---:|---:|---:|---:|
| **REAL Measured CIE `HP1`** | 1962 | +0.00083 | 8.5 | 34.5 | 1.000 |
| Pure Na 10 Torr (5 nm slit) | 1894 | +0.0114 | 5.5 | 26.6 | **0.903** (`HP1`) |
| **REAL Measured CIE `HP2`** | 2506 | +0.00072 | 82.7 | 82.5 | 1.000 |
| Pure Na 35 Torr (5 nm slit) | 2226 | +0.0131 | 44.3 | 52.3 | 0.879 (`HP2`) |
| **Na+Hg Enhanced (38T Na + 750T Hg)** | 2351 | **+0.0201** | **62.2** | **76.9** | **0.945 (`HP2`)** |

### Part B — Equal-Cost 3D Directional Cylindrical RTE Benchmark (`expB1`, 20 rays, 12 seeds)
| Method | 3D Directional Radiance Rel-RMSE | Max Spec L1 | Precompute / Storage | Runtime Scaling |
|---|---:|---:|---|---|
| Phase I View-Independent Approx | 136.82% | 0.5249 | 0 ms / 0.5 KB | $O(1)$ |
| Ratio Tracking (`Miller 19`, 32 spp) | 39.37% (`Std 37.80%`) | 0.146 | 0 ms / 0 KB | $O(\tau_{\max})$ (`~10^4` steps at core!) |
| Stratified Exp-March (`K=8`, 32 spp) | 14.53% | 0.041 | 0 ms / 0 KB | $O(K \cdot \text{spp})$ |
| Direct 3D Chord Exp-March (16-step) | 3.62% | 0.0122 | 0 ms / 0 KB | $O(16)$ per ray |
| **Proposed 2D Chordal Table (`12×10`)** | **1.04%** | **0.0044** | **351.8 ms / 66.1 KB** | **$O(1)$ bilinear lookup!** |

### Part C — Live 3D Vulkan RTX A6000 Rendering (`expB2`, `640×360`, 256 spp)
| Camera & Method | Precompute (60 KB LUT) | Live GPU Time | Tube Raw Linear RGB `[R, G, B]` | Grazing Shift (`0° → 68°`) |
|---|---:|---:|---|---:|
| Normal (`0°`) — View-Indep Approx | — | 6.17 ms/spp | `[0.7338, 0.2901, -0.0239]` | — |
| Normal (`0°`) — **Proposed 2D Chordal** | 411.3 ms | **5.90 ms/spp** | `[0.7247, 0.2973, -0.0220]` | — |
| Grazing (`68°`) — View-Indep Approx | — | 6.35 ms/spp | `[0.7374, 0.2864, -0.0238]` | `0.0051` (frozen!) |
| Grazing (`68°`) — **Proposed 2D Chordal** | 411.3 ms | **5.56 ms/spp** | `[0.6571, 0.3486, -0.0057]` | **`0.0864` (`17×` physical shift!)** |

## 5. What Worked vs. What Failed (Honest Limitations)
- **What Worked:**
  - The `60–66 KB` **2D Directional Chordal Table** cuts directional radiance RMSE by **`131×`** vs. Phase I and **`38×`** vs. 32-spp Ratio Tracking, runs at **zero GPU overhead** (`5.56–5.90 ms/spp` live Vulkan on RTX A6000), and cleanly resolves the grazing-angle spectral broadening/limb-shift physics.
  - Adding Hg buffer-gas broadening raises spectral cosine similarity to real measured CIE `HP2` from `0.879 → 0.945` and TM-30 $R_f$ from `52.3 → 76.9` (vs. real `82.5`).
- **What Failed / Remains Open:**
  - **Positive `Duv` discrepancy (`+0.011..+0.020` vs. real `HP1/HP2 +0.0008`):** Even with Na+Hg broadening, prescribed parabolic $T(r)$ LTE under-predicts blue-violet subordinate lines (`400–520 nm`, e.g., Na `498/568 nm`, Hg `436 nm`, Xe continuum) and wall-region non-LTE absorption, keeping chromaticity slightly green-yellow above the Planckian locus.
  - **Geometry Assumption:** The 2D chordal table assumes locally cylindrical/slowly-varying cross-sections (`(b/R, sec θ)`); arbitrary strongly non-axisymmetric 3D optically thick clouds would still require direct directional chord integration or higher-dimensional precomputation.

## 6. What Results Prove & Next Decision
- **Proven:** Standard null-scattering volumetric tracking is structurally mismatched to stiff resonance-line emissive plasmas ($\tau_{\max} > 10^3$), whereas a compact 2D chordal radiance representation delivers `~1%` exact 3D directional RTE accuracy in $O(1)$ live GPU time.
- **Not Proven:** Full first-principles prediction of commercial HPS `Duv` without coupled non-LTE radiation-energy transport and complete NIST line lists (`Na + Hg + Xe`).
- **Next Decision:** Strong **practical graphics/rendering contribution** (especially for tubular/curved resonant emissive light sources). If pursued further, couple with full NIST `Na/Hg/Xe` line tables + 1D radial Elenbaas-Heller radiation-conduction energy balance to resolve the `Duv` gap and extend to variable-radius curved tubes.
