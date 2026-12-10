# Phase III Research Log — Direction C: Unified $O(1)$-Register Joint Hessian-Trace Debiasing for Arbitrary $C^2$ MC PDE Functionals

## 1. Research Question & Generalization Beyond Phase II
Phase II (`Exp C1–C3`) proved that $O(1)$-memory U-Statistics and tangential-variance debiasing eliminate Jensen bias for $\|\nabla u\|^2$, $\|\nabla u\|$, and $L_{\text{eff}}$ at zero extra walks. Phase III asks three general, domain-independent questions:
1. Does a **single unified $O(1)$-register Joint Hessian-Trace formula**,
   $$\widehat{f}_{\text{deb}} = f(\bar{u}, \bar{g}) - \frac{1}{2}\mathrm{Tr}\!\left(\mathbf{H}_f(\bar{u}, \bar{g})\,\widehat{\Sigma}_{(\bar{u}, \bar{g})}\right),$$
   requiring only $\frac{(d+1)(d+2)}{2}$ registers per query point (**10 extra floats in 3D**, zero per-walk arrays, zero extra walks), generalize to **arbitrary $C^2$ nonlinear PDE functionals** — including non-quadratic norms ($\|\nabla u\|^3$), stiff exponentials ($\exp(-B/\|\nabla u\|)$), and coupled field–gradient products ($u^2\|\nabla u\|^2$) where cross-covariance $\mathrm{Cov}(\bar{u}, \bar{g}) \ne 0$?
2. What is the **actual RTX A6000 GPU wall-clock overhead** of accumulating the 10-float joint covariance inside native Slang Walk-on-Spheres across complex 3D non-convex geometries?
3. How does our pointwise debiaser compose with **spatial variance reduction** (SA25/SIGGRAPH 2026 Gradient-Domain style neighbor pooling)?

## 2. Experiments Implemented
1. **`phase3/dirC_mc_pde/expC4_general_c2_hessian_debiasing.py`**: 30-seed exact analytical benchmarks (ZERO FD error) across **3D Spherical Shell (WoS)** and **2D Curved Quarter-Annulus (True General Neumann Walk-on-Stars)** on 5 functionals (`F1: 0.5||∇u||²`, `F2: ||∇u||³`, `F3: exp(-B/||∇u||)`, `F4: u²||∇u||²`, `F5: SNR-safe 1/||∇u||`), comparing `SA25 CV Plug-In`, `Marginal Debias (ignoring Cov(u,g))`, `Block Jackknife (B=8)`, `Split2`, and `Proposed Joint Hessian O(1)`.
2. **`phase3/dirC_mc_pde/expC5_gpu_general_hessian_and_hybrid.py`** + **`wost3d_general_c2.slang`**:
   - **Part 1 (RTX A6000 Native Slang GPU)**: 14-float streaming joint moment shader on **3D Nixie Digit `"3"`** (`19,548` pts × 10 seeds) and **3D Non-Convex Multi-Aperture Cavity** (`12,456` pts × 10 seeds) against 16,384-walk mesh-free GPU references, timing `track_cov=0` (Plug-In) vs. `track_cov=1` (Joint Hessian).
   - **Part 2 (Spatial-Reuse Orthogonality Pareto Frontier)**: Composes exact propagated covariance $\Sigma_{\text{sm},i} = \sum_j W_{ij}^2 \Sigma_j$ with spatial smoothing bandwidths $h \in \{0.00, 0.05, 0.08, 0.11, 0.16\}$ on 2D Curved Neumann WoSt (`N=64`, 30 seeds).

## 3. Verified Quantitative Results

### A. Unified $C^2$ Functional Benchmark (`expC4`, 30 seeds, `N=64` & `N=256`)
| Domain & Functional | `N` | SA25-CV Plug-In Bias (RMSE) | Marginal (No Cross-Cov) | Block-JK (`B=8`) | **Proposed Joint Hessian $O(1)$** |
|---|---:|---:|---:|---:|---:|
| 3D Shell `F1: 0.5||∇u||²` | 64 | `+79.46%` (`201.8%`) | `-1.92%` (`131.7%`) | `-2.97%` (`138.5%`) | **`-1.92%` (`131.7%`)** (`41×` bias) |
| 3D Shell `F2: ||∇u||³` | 64 | `+214.70%` (`658.1%`) | `+3.13%` (`155.7%`) | `-79.23%` (`347.2%`) | **`+3.13%` (`155.7%`)** (`69×` bias, `4.2×` RMSE!) |
| 3D Shell `F4: u²||∇u||²` | 64 | `+77.30%` (`193.0%`) | `-4.24%` (`126.6%`) | `-1.01%` (`138.5%`) | **`+1.29%` (`132.9%`)** (`3.3×` vs Marginal!) |
| 2D Neumann `F2: ||∇u||³` | 256 | `+24.07%` (`84.9%`) | `+0.41%` (`71.3%`) | `+0.37%` (`72.0%`) | **`+0.41%` (`71.3%`)** (`59×` bias) |
| 2D Neumann `F3: exp(-B/||∇u||)` | 256 | `+6.87%` (`47.1%`) | `+0.75%` (`47.9%`) | `+0.13%` (`48.9%`) | **`+0.75%` (`47.9%`)** (`9.2×` bias) |
| 2D Neumann `F4: u²||∇u||²` | 64 | `+57.00%` (`161.5%`) | `+10.21%` (`129.0%`) | `+6.03%` (`123.3%`) | **`+5.47%` (`118.4%`)** (beats Marginal & B-JK!) |
| 2D Neumann `F4: u²||∇u||²` | 256 | `+11.20%` (`53.9%`) | `+0.63%` (`50.4%`) | `-0.12%` (`49.8%`) | **`-0.17%` (`49.4%`)** (`66×` bias) |
| 2D Neumann `F5: Safe 1/||∇u||` | 64 | `+9.05%` (`95.9%`) | `-12.30%` (`34.2%`) | `-3.6e5%` (blew up!) | **`-12.30%` (`34.2%`)** (`2.8×` lower RMSE!) |

### B. Native RTX A6000 Slang GPU Benchmark (`expC5 Part 1`, 10 seeds, vs. 16,384-walk Ref)
| 3D Geometry & Budget | GPU Time (Plug vs Joint) | `F1: 0.5||∇u||²` | `F2: ||∇u||³` | `F3: exp(-B/||∇u||)` | `F4: u²||∇u||²` |
|---|---|---|---|---|---|
| **Nixie `"3"`** (`19,548` pts, `N=256`) | `7.84 vs 7.75 ms` (**`-1.1%` ovh**) | `+14.90% → +0.23%` (`65×`) | `+29.24% → -0.27%` (`108×`) | `+6.47% → +1.65%` | `+15.20% → +0.23%` (`66×`) |
| **Nixie `"3"`** (`19,548` pts, `N=1024`) | `29.20 vs 29.14 ms` (**`-0.2%` ovh**) | `+3.65% → -0.01%` (`365×`) | `+7.09% → +0.03%` (`236×`) | `+1.67% → +0.09%` (`19×`) | `+3.70% → -0.08%` (`46×`) |
| **Multi-Aperture Cavity** (`12,456` pts, `N=1024`) | `10.99 vs 10.85 ms` (**`-1.2%` ovh**) | `+3.87% → -0.01%` (`387×`) | `+6.72% → +0.04%` (`168×`) | `+2.55% → +0.28%` (`9.1×`) | `+4.84% → -0.03%` (`161×`) |

### C. Spatial-Reuse + Propagated Hessian Debiasing Pareto Frontier (`expC5 Part 2`, `||∇u||³`, `N=64`)
- At **every single bandwidth** `h = 0.00..0.16`, propagating $\Sigma_{\text{sm}} = W^2 \Sigma$ strictly dominates spatial-smoothing Plug-In in BOTH bias AND RMSE: e.g., at `h=0.08`, Plug-In `(+21.8% bias, 95.4% RMSE)` → **Propagated Hessian Debias `(-4.1% bias, 72.2% RMSE)`**; at `h=0.11`, Plug-In `(+14.4%, 72.8% RMSE)` → **`(-0.9%, 60.4% RMSE)`**.

## 4. Honest Limitations Identified
1. **Stiff Exponentials at Low `N` (`F3` on 3D Shell `N=32..128`):** Because $\exp(-B/\|\nabla u\|)$ has strong 3rd/4th derivatives when $w = B/\|\nabla u\| \gg 1$, 2nd-order Hessian-Trace cuts RMSE best (`121.3%` vs `152.8%` at `N=256`) while leaving `+15.6%` residual higher-order bias, whereas Block-JK (`B=8`) reaches `+4.5%` bias at higher variance (`130.8%` RMSE).
2. **All-Identical Binary Walk Degeneracy (`F5` at `N=32`):** When all $K=16$ antithetic pairs hit the exact same Dirichlet boundary, both $\bar{g}=0$ and $\widehat{\Sigma}_g=0$, so any purely local reciprocal $1/\|\bar{g}\|$ without a global prior floor diverges (vanishes completely for `N >= 64`).
