# Phase II Research Overview & Cross-Direction Synthesis

## 1. Execution Summary & Environment Provenance
- **Git Branch:** `phase2` (all Phase I assets on `main` commit `14ba4c0` preserved untouched).
- **Hardware:** Remote `ubuntuA6000` — 144-thread Intel Xeon Platinum 8352V, 4× NVIDIA RTX A6000 (48 GB VRAM, Vulkan 1.4.329).
- **Software Environment:** `/mnt/sda/ubuntu/lkx/papers/paper_con11/env` — Python 3.13.18, NumPy 2.5.5, SciPy 1.18.1, Matplotlib 3.11.2, SlangPy 0.43.1, `colour-science 0.4.7`.
- **Traceable External Scientific Data (`phase2/data/SOURCES.md`):**
  - `aluque/bolos` (commit `9a56b002682c8ce764233ce7ff65763c784ac8d0`) — two-term Boltzmann solver.
  - `LoKI-Suite/LoKI-B-cpp` (commit `add55181430adec223efcf56233c7139ed40b8d2`) — genuine **IST-Lisbon LXCat** cross-section tables (`Ar`, `N2`, `He`).
  - Official CIE 15:2004 measured illuminants `HP1`, `HP2` and CIE 13.3-1995 / ANSI-IES TM-30-18 via `colour-science 0.4.7`.

---

## 2. Phase 0 Scientific Audit Summary (`phase2/notes/CLAIM_EVIDENCE_AUDIT.md`)
All four Phase 0 foundation scripts completed and verified:
1. **`p0_1_pde_verification.py`**: Exact **2nd-order MMS (`order = 2.00`)** on variable-area Poisson & Scharfetter-Gummel drift-diffusion; converged multi-res `24×96` 2D Axisymmetric Reference (`9,217 dof`, `||F||=9.10e-9`); proved **faithful Seed Paper (`code/glow`) is anti-correlated (`ax_corr = -0.9608`, `13.83 dB`, dims to `0.00×`)** on Geissler constrictions while Q1D Newton-PTC matches the 2D ref to **`32.50 dB` (`25.93×` vs `26.80×`)**.
2. **`p0_2_boltzmann_lxcat.py`**: Replaced Phase I's unverified hand-crafted swarm knots with real **IST-Lisbon LXCat + BOLOS** (zero fitting to Raizer Fig. 8.19): **Helium achieves `5.6%` relative error**, Nitrogen improves `56.9% → 36.5%`, while Argon honestly exposes that ground-state direct ionization (`20.5→8.2 V/cm·Torr`) cannot reproduce experimental low $E/p$ (`7.8→1.9`) without $\text{Ar}(4s)$ stepwise ionization.
3. **`p0_3_spectral_rte_cie_verification.py`**: Analytical RTE verified to `<7.8e-16`; audited Phase I's view-independent self-absorption (`Spec L1 = 0.499`, `Δuv = 0.035 = 11× JND` at `θ=75°`); established real CIE `HP1/HP2` + official CIE 13.3 `Ra` / TM-30 `Rf` baselines.
4. **`p0_4_wost_benchmark_foundation.py`**: Established exact 3D analytical spherical shell benchmark (20 seeds, ZERO FD error) exposing severe Jensen bias on nonlinear gradient functionals (`+97.9%` on $\|\nabla u\|^2$, `-16.01%` on $L_{\text{eff}}$ at `N=64` Antithetic CV-WoS), and implemented true general 2D Neumann Walk-on-Stars (no mirror trick).

---

## 3. Cross-Direction Comparison of Phase II Research Progress

| Dimension | Direction A: Hybrid-Dimensional Reduced-Order Physics | Direction B: Directional Spectral RTE & Chordal Source | Direction C: Debiasing Nonlinear MC PDE Functionals |
|---|---|---|---|
| **Core Problem Discovered** | Pure 1D/conformal streamtubes lose `~12 dB` on protruding/hollow cathodes (`19.8 dB`) due to 2D space-charge warping; fixed cathode splits also miss mid-tube 3D constriction gradients (`Exp A2`). | View-independent self-absorption fails at oblique rays (`RMSE 136.8%`, `Δuv=11× JND`); resonance lines ($\tau_{\max}\approx 4.1\times 10^3$) break standard null-scattering Ratio Tracking (`39.4%` RMSE). | Even 2025 SA CV-WoSt suffers severe $O(\mathrm{Var}(\hat{g}))$ Jensen bias on $\|\nabla u\|^2$, $\|\nabla u\|$, $L_{\text{eff}}$ (`+11%..+160%`), while spatial smoothing adds `-10.7%` near-boundary curvature bias. |
| **Proposed Solution** | Monolithic **Hybrid 2D/3D-Sheath + Low-Rank Transverse-Mode Bulk** Newton-PTC + exact elliptic Rayleigh-Ritz eigenvalue (`Exp A1`, `Exp A2`). | Compact **`60–66 KB` 2D Directional Chordal Radiance Table** $I(\lambda; b/R, \sec\theta)$ + Na–Hg buffer broadening (`Exp B1`, `Exp B2`). | **Zero-Extra-Walk $O(1)$-Memory U-Statistic + Tangential-Variance Taylor Debiaser** (+6 GPU float registers/thread, composes with any unbiased MC PDE solver; `Exp C1–C3`). |
| **Key Verified Metrics** | `protruding_blade`: **`31.97 dB` (`+12.2 dB`), `9.21×` faster**; `hollow_cathode`: **`30.66–32.61 dB`, `4.3–5.1×` faster** (12/12 `conv=True`); 3D elliptic tube: `32.6×` faster Q1D (`20.04 dB`), Hybrid halves `V_err`/`Φ L2`. | **Directional RMSE `136.8% → 1.04%` (`131×` better than Phase I, `38×` better than Ratio Tracking)**; live RTX A6000 Vulkan **`5.56–5.90 ms/spp` (0% overhead)**, `17×` grazing shift; `HP2 cos = 0.945`, `Rf = 76.9`. | **3D Shell GPU `N=64`**: $\|\nabla u\|^2$ bias `+85.7% → -0.2%` (`429×`); **Nixie `"3"` `N=1024`**: $L_{\text{eff}}$ bias `-2.46% → -0.03%` (`82×`); **L-Corner**: $\|\nabla u\|$ bias `137×` lower; **Curved Neumann WoSt**: beats SA25-CV & avoids Spatial Smooth `-10.7%` bdy bias; **Downstream PDE**: `10.4×` lower `V/I` error! |
| **Honest Remaining Limits** | Needs curvature-adaptive placement of 3D subdomains at mid-tube constrictions (not only cathode) + Ar metastable kinetics. | Prescribed-T LTE still leaves `+0.011..+0.020` `Duv` vs. real `HP1/HP2` (`+0.0008`); 2D LUT assumes locally cylindrical tubes. | Pointwise $1/\|\hat{g}\|$ still blows up if a single point hits SNR $< 1$ (`N=32`); non-quadratic functionals are $O(1/N^2)$ debiased rather than exact zero-bias. |
| **Generality / Research Potential** | **High** (domain-specific to nonlinear plasma/electro-fluid PDEs with thin boundary layers + low-rank bulks). | **High** (practical spectral rendering of stiff resonant emissive volumes / tubular gas-discharge light sources). | **Very High — Broadest Standalone Contribution!** Applies to *every* Monte Carlo PDE solver (WoS/WoSt/SA25/WoDS) whenever nonlinear gradient functionals (energy, stress, field magnitude, flux) are queried! |

---

## 4. Independent Recommendation for Phase III Priority
Based strictly on verified experimental signal, novelty boundary vs. 2025–2026 SIGGRAPH/SA literature, and generality:
1. **Primary Breakthrough Candidate — Direction C (General Nonlinear-Functional Debiasing for Monte Carlo PDE Solvers):** Already clean, domain-independent, verified across 2D/3D analytical PDEs, singularities, curved Neumann WoSt, 2025–2026 baselines, live RTX A6000 Slang GPU (`<2%` overhead), and nonlinear downstream PDE coupling. Extending to general $C^2$ derived functionals $f(u, \nabla u)$ (energy density, von Mises stress, nonlinear source terms) via exact $O(1)$-register Hessian-trace debiasing + control-variate coupling is a self-contained, mathematically rigorous graphics/computational-physics research thread.
2. **Strong Secondary Physical-Graphics Candidate — Direction B (Directional Chordal Rendering of Stiff Resonant Emissive Media):** Cleanly exposes why null-scattering tracking fails on resonance-line plasmas ($\tau \sim 10^3$) and shows `131×` RMSE reduction at `0%` GPU overhead in live Vulkan; pairing with coupled non-LTE radiation-conduction energy balance would also close the `Duv` gap against measured CIE `HP1–HP5` lamps.
3. **Strong Secondary Physical-Modeling Candidate — Direction A (Adaptive Hybrid-Dimensional Nonlinear PDE Solvers):** Clearly solved the protruding/hollow-cathode 12 dB gap (`31–32.6 dB`, `5–9×` faster), while `Exp A2` honestly revealed the next key scientific step: **automatic curvature/error-driven subdomain placement** so 3D resolution activates both at sharp cathodes *and* steep geometric constrictions.
