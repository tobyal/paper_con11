# Phase IV Research Log — Direction A: Vectorized Analytical Block-Jacobian 3D Hybrid Solver & Real LXCat 3D Argon Stepwise Kinetics

## 1. Research Advances Beyond Phase III (`expA5_analytical_block_jac_fine3d_lxcat.py`)
1. **Eliminating Phase III's Graph-Coloring Bottleneck (Vectorized Exact Analytical Block-Jacobian):**
   Replaced greedy distance-2 finite-difference graph coloring (28+ residual evaluations per Newton step) with a **single-pass vectorized exact analytical sparse Jacobian** covering internal Scharfetter-Gummel faces, conservative face Joule heating, cathode/anode/dielectric boundary fluxes, external ballast circuit coupling, and 1D elliptic wall loss. Independently verified against column finite differences to **`5.63e-6` (`N2`, `5,473` DOF)** and **`4.29e-6` (`Ar LXCat PCHIP`, `3,237` DOF)**.
2. **End-to-End 3D Coupled Argon Discharge Driven by Real IST-Lisbon `Ar_LXCat.txt` + BOLOS (`2–2500 Td`) + $\text{Ar}(4s)$ Stepwise Kinetics:**
   Coupled $C^1$-smooth monotone PCHIP splines of genuine BOLOS electron transport and Vriens-Smeets/Hyman $\text{Ar}(4s)$ stepwise ionization directly into the 3D adaptive elliptic-constricted discharge solver, testing Direct-Only vs. Real Stepwise kinetics in full 3D!

## 2. Verified Quantitative Results

### Part 1 — `8×8×36` (`5,473` Coupled 3D DOF) Analytical Block-Jacobian Benchmark (100% `conv=True`, `||F|| < 9e-9`)
| Solver (`elliptic_constriction`) | DOF | Total Time (`Jac` / `LU`) | Speedup vs. Analyt 3D (vs. Phase III Colored-FD 3D) | `||F||` | `V_err` | `Φ` Rel-L2 | 3D PSNR | Lum Corr |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **True 3D Ref (Analytical Jac)** | 5,473 | **13.50 s** (`0.83 s` / `12.41 s`) | `1.0×` (**`4.2×` vs Phase III `57.1 s`**) | `8.96e-9` | 0.00% | 0.00% | ∞ | 1.000 |
| **Pure Q1D Elliptic (Analytical Jac)** | 145 | **0.04 s** (`0.02 s` / `0.004 s`) | **`356.6×`** (`18×` vs Phase III Q1D) | `3.99e-13` | 2.16% | 2.91% | 20.24 dB | 0.617 |
| **Adaptive Multi-Subdomain 3D (Analyt)** | 3,237 | **6.52 s** (`0.65 s` / `5.71 s`) | **`2.1×`** (**`8.8×` vs Phase III `57.1 s`**) | `1.80e-9` | **1.03%** | **1.25%** | **21.75 dB** | **0.721** |

- **Key Speed Finding:** Analytical Jacobian assembly takes only **`0.65–0.83 s` across 65–78 Newton iterations (`~10–13 ms/iter`, `~45×` faster than colored FD!)**, shifting `>90%` of runtime purely into sparse direct LU (`SuperLU`), where Adaptive Multi-Subdomain cuts DOF `1.7×` and total wall time **`2.1×`** (`6.52 s` vs `13.50 s`).

### Part 2 — End-to-End 3D Real IST-Lisbon LXCat Argon Discharge (`p = 1.5 Torr`, `pR ≈ 1.65 cm·Torr`)
| 3D Argon Model (`3,237` DOF, Zero Fit) | `jac_rel_err` | `V_gap` (V) | `I` (mA) | 3D Positive-Column `E/p` [V/(cm·Torr)] | Strict `||F||<1e-8`? |
|---|---:|---:|---:|---:|:---:|
| 3D Argon Real LXCat Direct-Only | `4.29e-6` | 619.2 V | 4.68 mA | **38.57** (unphysically steep!) | `False` (`180 it`, PTC-relaxed) |
| **3D Argon Real LXCat + $\text{Ar}(4s)$ Stepwise** | `4.29e-6` | **388.7 V** | **8.52 mA** | **3.66** (Raizer lab `≈ 4.0`!) | `False` (`180 it`, PTC-relaxed) |

- **Physical & Numerical Honesty:** Turning on real $\text{Ar}(4s)$ stepwise ionization transforms the 3D axial potential from an unphysical linear ramp (`619 V, E/p = 38.6`) into the textbook **sharp cathode fall (`~370 V`) + flat bright low-field positive column (`389 V, I = 8.52 mA, E/p = 3.66 V/(cm·Torr)` vs Raizer Fig. 8.19 `≈ 4.0`)**. However, unlike Part 1 (`3/3` converged to `< 9e-9`), Part 2 did NOT hit strict `||F|| < 1e-8` within `180` PTC iterations (marked `conv=False` honestly) because cathode-sheath cells clip at the upper `2500 Td` BOLOS table boundary (`dE_deps = 0` kink); adding smooth analytical high-field extrapolation above `2500 Td` is the exact fix needed for machine-precision steady 3D Argon convergence.
