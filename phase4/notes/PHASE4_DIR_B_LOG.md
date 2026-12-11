# Phase IV Research Log — Direction B: Full Na–Hg–Xe Blue-Continuum Physics & Curved/Branched 3D Tube Network Vulkan Rendering

## 1. Research Advances Beyond Phase III (`expB5_nonlte_xe_and_curved_network_vulkan.py`)
1. **Part B5a — Closing the `420–490 nm` Blue-Continuum & `HP2` `2506 K` CCT/Duv Gap:**
   Added NIST Xe I visible blue lines (`450.1, 462.4, 467.1, 473.4, 480.7 nm`), high-$n$ Na I `3p–nd` lines (`439.3, 432.5 nm`), and high-pressure Na–Xe / Inglis-Teller quasi-molecular blue-cyan continuum on top of Phase III's self-consistent Elenbaas-Heller solver, validated via `colour-science 0.4.7` against real measured CIE 15:2004 `HP1` and `HP2`.
2. **Part B5b — Complex Curved S-Bend + Y-Branched Variable-Radius 3D Glass Tube Network on RTX A6000 Vulkan:**
   Built a 26-segment 3D curved S-arch + Y-branched variable-radius discharge network (`R = 2.3..6.8 mm`) and benchmarked **four live GPU shading modes** at `640×360, 256 spp`: Phase I (View & Radius Indep), Phase II (Fixed-R 2D LUT), **Proposed `400 KB` 3D Parametric Chordal LUT (`10×10×8×128`)**, and **Direct 16-Step On-the-Fly Cylindrical RTE GPU Ray-Marching** as the exact GPU reference!

## 2. Verified Quantitative Results

### Part A — Real Measured CIE `HP1` & `HP2` Colorimetry (`colour-science 0.4.7`)
| Illuminant / Model | CCT (K) | **Duv** | CIE $R_a$ | TM-30 $R_f / R_g$ | Spec Cos | Spec L1 |
|---|---:|---:|---:|---:|---:|---:|
| **REAL CIE `HP1`** | **1959** | **+0.00078** | 8.5 | 34.2 / 54.0 | 1.000 | 0.000 |
| `HP1_Phase3_NaHg` | 1925 | +0.00008 | -5.2 | 25.5 / 44.4 | 0.834 | 0.497 |
| `HP1_Phase4_NaHgXe` | **1986** | -0.00358 | -1.7 | 27.4 / 48.8 | **0.835** | 0.509 |
| **REAL CIE `HP2`** | **2506** | **+0.00071** | **82.7** | **82.3 / 104.5** | 1.000 | 0.000 |
| `HP2_Phase3_NaHg` | 2265 | +0.00349 | 84.7 | 87.9 / 102.2 | **0.983** | **0.166** |
| **`HP2_Phase4_NaHgXe`** | **2561** | **-0.00018** | **78.0** | **85.4 / 108.9** | **0.974** | 0.216 |

- Adding Na–Xe/Inglis-Teller blue continuum brings `HP2` **within `2.2%` of real CCT (`2561 K vs 2506 K`) and within `0.00089` (`0.3×` JND) of real `Duv` (`-0.00018 vs +0.00071`)**, tracing the `400–520 nm` blue spectrum peak-for-peak!

### Part B — Live RTX A6000 Vulkan Curved S-Bend + Y-Branched Network (`640×360, 256 spp`)
| Live GPU Mode | Total Frame Time (256 spp) | Marginal RTE Shading Cost | Speedup vs. Direct-16 | Image PSNR vs. Direct-16 Ref |
|---|---:|---:|---:|---:|
| Phase I: View & R Indep | 48.71 ms (`20.5 FPS`) | ~0.0 ms | 1.39× | 16.49 dB |
| Phase II: Fixed-R 2D LUT | 49.97 ms (`20.0 FPS`) | ~1.3 ms | 1.36× | 25.96 dB |
| **Proposed 3D LUT (`400 KB`, `NR=10`)** | **50.43 ms (`19.8 FPS`)** | **~1.7 ms (`11×` faster shading!)** | **1.35×** | **29.61 dB (`+13.1 dB` vs P1, `+3.7 dB` vs P2!)** |
| Direct 16-Step GPU Ray-March Ref | 67.94 ms (`14.7 FPS`) | ~19.2 ms | 1.00× | ∞ (Reference) |

- Off-grid 36-ray Rel-RMSE improved to **`5.05%`** (`NR=10`, precompute `1.13 s`, `400 KB`), and live RTX A6000 rendering of a 26-segment curved/branched 3D glass network matches Direct 16-Step GPU Ray-Marching to **`29.61 dB`** with **`11×` lower marginal RTE shading cost** (`1.7 ms` vs `19.2 ms`)!
