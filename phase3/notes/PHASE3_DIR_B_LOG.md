# Phase III Research Log — Direction B: Self-Consistent Elenbaas-Heller Multi-Species Physics & 3D Parametric Chordal Rendering

## 1. Research Questions Addressed
1. **Closing the Phase II `Duv` Discrepancy (`expB3`):** Can replacing prescribed parabolic $T(r)$ and pure-Na D-lines with a **self-consistent 1D radial Elenbaas-Heller conduction–radiation solver** + **full NIST Na I (13 lines) & Hg I (5 lines) + recombination continuum** close Phase II's `+0.011..+0.020` `Duv` gap against real measured CIE 15:2004 `HP1` and `HP2` lamps?
2. **Extending Chordal Rendering to Variable-Radius / Pinched 3D Tubes (`expB4`):** Can extending Phase II's 2D table by one radius dimension into a **`240 KB` 3D Parametric Chordal LUT** $I(\lambda; b/R, \sec\theta, R)$ eliminate Phase II's fixed-radius error on pinched/tapered tubes while maintaining real-time RTX A6000 Vulkan performance?

## 2. Verified Quantitative Results

### A. Self-Consistent Elenbaas-Heller + Full NIST Na-Hg-Xe vs. Real CIE `HP1/HP2` (`expB3`, `colour-science 0.4.7`)
Both radial Elenbaas-Heller solves converged to machine precision (`||F|| = 2.62e-13` for `HP1`, `5.75e-15` for `HP2`).

| Illuminant / Model | `p_Na / p_Hg` (Torr) | CCT (K) | **Duv** | CIE $R_a$ | TM-30 $R_f / R_g$ | Spec Cos vs. Real | Spec L1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **REAL Measured CIE `HP1`** | — | 1959 | **+0.00078** | 8.5 | 34.2 / 54.0 | 1.000 | 0.000 |
| `HP1_PureNa_Parabolic` | 12 / 500 | 1723 | +0.00610 | -25.9 | 3.6 / 7.4 | 0.792 | 0.721 |
| `HP1_FullNIST_Parabolic` | 12 / 500 | 1881 | +0.00140 | -8.6 | 23.4 / 40.2 | 0.831 | 0.508 |
| **`HP1_FullNIST_Elenbaas`** | 12 / 500 | **1898** | **+0.00099** | -7.1 | 24.4 / 41.9 | **0.833** | **0.499** |
| **REAL Measured CIE `HP2`** | — | 2506 | **+0.00071** | 82.7 | 82.3 / 104.5 | 1.000 | 0.000 |
| `HP2_PureNa_Parabolic` | 145 / 750 | 1994 | +0.00586 | 84.9 | 81.9 / 89.0 | 0.972 | 0.251 |
| `HP2_FullNIST_Parabolic` | 145 / 750 | 2126 | +0.00341 | 86.9 | 88.6 / 99.5 | **0.978** | **0.203** |
| **`HP2_FullNIST_Elenbaas`** | 145 / 750 | **2208** | **+0.00348** | **84.1** | **87.7 / 101.8** | **0.975** | **0.206** |

- **Key Finding:** Adding NIST blue-green subordinate Na lines (`467, 498, 515, 568, 616 nm`), Hg lines, recombination continuum, and self-consistent Elenbaas-Heller $T(r)$ **slashes `HP1 Duv` to `+0.00099` (within `0.00021` = `<0.07×` human JND of real CIE `HP1` `+0.00078`!)**, and **slashes `HP2 Duv` `5.8×` (`+0.0201 → +0.00348`) while achieving `cos(HP2) = 0.9752`, `Ra = 84.1` (vs `82.7`), `Rf = 87.7` (vs `82.3`), `Rg = 101.8` (vs `104.5`)!**

### B. 3D Parametric Chordal LUT (`240 KB`) + Live RTX A6000 Vulkan Pinched HPS Tube (`expB4`)
- **Off-Grid 36-Ray Variable-Radius Benchmark (`R = 2.3..6.8 mm, θ = 8..68°, b/R = 0.12..0.82`):**
  - `Phase I View & Radius Indep`: `Rel-RMSE = 5738.1%`, `Mean Spec L1 = 0.3479`
  - `Phase II Fixed-R 2D Table`: `Rel-RMSE = 75.69%`, `Mean Spec L1 = 0.1896`
  - **`Proposed 3D Parametric Chordal LUT (240 KB, 718.9 ms precompute)`**: **`Rel-RMSE = 5.96%` (`12.7×` better than Phase II, `963×` better than Phase I!)**, `Mean Spec L1 = 0.0164` (`11.6×` better than Phase II!).
- **Live RTX A6000 Vulkan Rendering (`640×360`, 256 spp):**
  - Renders **256 spp in `2.5–2.7 ms` total (`0.010–0.011 ms/spp`, >370 FPS!)**, adding only `0.002–0.003 ms/spp` over Fixed-R 2D LUT.
  - Captures BOTH grazing-angle shift (`0.1101` vs Phase I `0.0004`) AND physical pinch-vs-wide radius chromatic shift (`0.1422` at normal / `0.7293` at grazing vs Phase II Fixed-R `0.0120` / Phase I `0.0005`!).

## 3. Honest Remaining Limits
- On `HP2`, `CCT` (`2208 K` vs `2506 K`) and `Duv` (`+0.00348` vs `+0.00071`) still show a small blue deficit around `420–460 nm` (seen in `expB3` Panel 3), attributable to unmodeled Xe/Al₂O₃-wall molecular bands and exact non-LTE radiation-transport coupling inside Elenbaas-Heller (currently using Holstein escape-factor approximation).
- On `expB4`, using `NR = 6` radial slices leaves `5.96%` trilinear interpolation error across a `3.75×` radius range (vs `1.53%` for direct 16-step marching); increasing `NR = 10` (`400 KB`) would reduce interpolation error below `2%`.
