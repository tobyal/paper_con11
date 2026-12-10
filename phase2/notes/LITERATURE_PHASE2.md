# Phase II Literature Notes (Verified Venues, Authors & Positioning)

This file records the Phase II reference literature surveyed across **Direction A** (Geometry-Aware Reduced-Order Modeling), **Direction B** (Physics-Based Emissive Media & Spectral Rendering), and **Direction C** (Monte Carlo PDE Solvers & Derived Physical Quantities), explicitly distinguishing what prior work solves vs. what remains open in our experiments.

---

## 0. Seed Paper & Plasma Physics Sources

1. **Modeling and Rendering Glow Discharge** — Venkat et al., **SIGGRAPH 2025**  
   - Paper: https://cseweb.ucsd.edu/~ravir/venkatsig25.pdf  
   - Code: https://github.com/iveevi/glow (audited commit `1b895af`)  
   - **Verified Relationship:** Uses 1D electric-field/curve parameterization + Druyvesteyn EEDF + fixed-parameter emission tables without self-consistent coupled Poisson–drift-diffusion–ballast physics. Phase II `p0_1` proves that the exact `code/glow` solver is **anti-correlated (`ax_corr = -0.9608`)** on variable-area Geissler constrictions (dimming to `0.00×` where the true 2D axisymmetric discharge brightens `26.80×`).

2. **Gas Discharge Physics** — Yu. P. Raizer, Springer, 1991 (Fig. 8.19, compiling Francis 1956 & von Engel positive-column $E/p$ vs. $pR$ measurements).  
   - **Verified Relationship:** Independent laboratory positive-column benchmark used in `p0_2` against zero-free-parameter **IST-Lisbon LXCat + BOLOS** electron transport (`He: 5.6% rel err`, `N2: 36.5%`, `Ar: exposes missing Ar(4s) stepwise ionization`).

3. **BOLOS (Boltzmann Equation Solver)** — A. Luque (`aluque/bolos`, commit `9a56b002682c8ce764233ce7ff65763c784ac8d0`) + **LoKI-B IST-Lisbon LXCat Cross-Section Database** (`LoKI-Suite/LoKI-B-cpp`, commit `add55181430adec223efcf56233c7139ed40b8d2`).  
   - **Verified Relationship:** Genuine two-term Boltzmann solver and traceable LXCat scattering cross sections replacing Phase I's unverified hand-crafted swarm knots (full provenance in `phase2/data/SOURCES.md`).

4. **CIE 15:2004 / CIE 13.3-1995 / ANSI-IES TM-30-18** via `colour-science 0.4.7`.  
   - **Verified Relationship:** Official measured high-pressure sodium illuminants `HP1` (`CCT=1962 K, Ra=8.5, Rf=34.5`) and `HP2` (`CCT=2506 K, Ra=82.7, Rf=82.5`) and standard colorimetry replacing Phase I's synthetic Gaussian test samples.

---

## 1. Direction A — Geometry-Aware Reduced-Order Physical Modeling

1. **Model Reduction for Real-Time Fluids** — A. Treuille, A. Lewis, Z. Popović, **SIGGRAPH 2006** (`https://graphics.cs.cmu.edu/?p=378`)  
   - *Mechanism:* Global POD/Galerkin projection onto low-dimensional velocity bases.  
   - *Relevance & Gap:* Global low-rank bases assume spatial energy is smoothly distributed across the domain. In glow discharges, thin high-field cathode sheaths ($d_c \ll L$) and sharp protruding-electrode corners require local full-dimensional resolution, while only the quasineutral bulk is low-rank (`Exp A1`).

2. **Modular Bases for Fluid Dynamics** — M. Wicke, M. Stanton, A. Treuille, **SIGGRAPH 2009** (`https://graphics.cs.cmu.edu/projects/modular_bases/`)  
   - *Mechanism:* Subdomain tile bases coupled across interfaces with flux/continuity constraints.  
   - *Relevance:* Directly motivates our conservative interface coupling between a full-dimensional cathode sheath subdomain and a low-rank bulk subdomain (`Exp A1`, `Exp A2`).

3. **Discrete Viscous Sheets** — O. Batty, A. Uribe, B. Audoly, E. Grinspun, **SIGGRAPH 2012** (`https://www.cs.columbia.edu/cg/DVS/`) & **Codimensional Surface Tension Flow on Simplicial Complexes** — B. Zhu, E. Quigley, M. Cong, J. Solomon, R. Fedkiw, **SIGGRAPH 2014** (`https://people.csail.mit.edu/boolzhu/projects/codimension.htm`)  
   - *Mechanism:* Geometric reduction to lower-dimensional manifolds (sheets/filaments) while preserving exact transverse curvature/thickness physics.  
   - *Relevance:* Motivates exact geometric-eigenmode transverse reduction (elliptic Rayleigh-Ritz eigenvalue $\Lambda_{\text{ell}}^{-2} = \frac{1}{2}j_{01}^2(a^{-2}+b^{-2})$ vs. naive circular-equivalent radius in `Exp A2`).

4. **Walk on Decomposed Subdomains (WoDS): A Hybrid Monte Carlo–Deterministic Solver for Elliptic PDEs** — C. Jambon, M. S. Nabizadeh, M. Konaković Luković, **SIGGRAPH 2026 (Best Paper)** (`https://clementjambon.github.io/wods/`)  
   - *Mechanism:* Decomposes complex domains into subdomains solved deterministically (FEM/BEM) coupled via Monte Carlo walks across subdomain boundaries.  
   - *Relevance & Distinction:* WoDS targets *linear elliptic* PDEs. Our `Exp A1`/`Exp A2` address *strongly coupled nonlinear* Poisson–drift-diffusion–energy PDEs where monolithic sparse Newton-PTC coupling across a **2D/3D sheath + low-rank bulk** interface achieves `<1e-8` convergence with zero iterative Schwarz splitting error and `5–9×` speedup (`>31 dB`).

---

## 2. Direction B — Physics-Based Emissive Media & Spectral Rendering

1. **A Fitted Radiance and Attenuation Model for Realistic Atmospheres** — A. Wilkie et al., **SIGGRAPH 2021** (`https://cgg.mff.cuni.cz/publications/skymodel-2021/`)  
   - *Mechanism:* Precomputed low-dimensional directional radiance/attenuation tables parameterized by view geometry (elevation/azimuth/solar angle) for fast physically accurate spectral rendering.  
   - *Relevance:* Directly parallels our **2D Directional Chordal Radiance Table** $I(\lambda; b/R, \sec\theta)$ (`60–66 KB`), which reduces 3D directional cylindrical RTE error by `131×` over Phase I's view-independent approximation at zero GPU runtime overhead (`Exp B1`, `Exp B2`).

2. **Spectral and Decomposition Tracking for Rendering Heterogeneous Volumes** — P. Kutz, R. Habel, Y. K. Li, J. Novák, **SIGGRAPH 2017** (`https://doi.org/10.1145/3072959.3073665`) & **A Null-Scattering Path Integral Formulation of Light Transport** — B. Miller, I. Georgiev, W. Jarosz, **SIGGRAPH 2019** (`https://cs.dartmouth.edu/~wjarosz/publications/miller19null.html`)  
   - *Mechanism:* Hero-wavelength / ratio tracking with majorant extinction $\bar{\mu}_t$.  
   - *Relevance & Structural Mismatch Found in `Exp B1`:* Resonance-line plasmas (Na-D 589 nm at 25 Torr) exhibit extreme spectral stiffness ($\tau_{\max} \approx 4.1\times 10^3$ at line core vs. $\tau \sim 10^{-2}$ in wings!). Unassisted Ratio Tracking suffers `39.4%` RMSE at 32 spp (and requires $\sim 10^4$ null collisions at line core), whereas exact directional chord integration / 2D chordal LUTs achieve `1.04%` RMSE in $O(1)$ lookup time.

3. **An Unbiased Ray-Marching Transmittance Estimator** — M. Kettunen, E. D'Eon, J. Pantaleoni, J. Novák, **SIGGRAPH 2021** (`https://doi.org/10.1145/3450626.3459937`)  
   - *Mechanism:* Eliminates deterministic ray-marching bias via power-series / Taylor transmittance estimators.  
   - *Relevance:* Explains why our 16-step deterministic exponential ray-march had `3.62%` RMSE (finite step discretization on steep $T(r)$ gradients), whereas offline Gauss-Legendre precomputation into a `12×10` chordal table eliminates runtime marching steps entirely (`1.04%` RMSE, `5.56–5.90 ms/spp` live Vulkan).

4. **Coupling Conduction, Convection and Radiative Transfer in a Single Path-Space: Application to Infrared Rendering** — R. Sawhney et al., **SIGGRAPH 2023** (`https://doi.org/10.1145/3592121`)  
   - *Relevance:* Demonstrates unified multi-physics thermal + radiative transport, underscoring our open finding in `Exp B1`: LTE pure-Na/Na-Hg tables with prescribed $T(r)$ still leave `+0.008..+0.020` positive `Duv` vs. measured CIE `HP1/HP2` (`+0.0008`), pointing to coupled non-LTE radiation-temperature / subordinate-line balance as future physics work.

---

## 3. Direction C — Monte Carlo PDE Solvers & Derived Physical Quantities

1. **Walk on Stars: A Grid-Free Monte Carlo Method for PDEs with Neumann Boundary Conditions** — R. Sawhney, B. Miller, I. Gkioulekas, K. Crane, **SIGGRAPH 2023** (`https://www.cs.cmu.edu/~kmcrane/Projects/WalkOnStars/index.html`)  
   - *Mechanism:* Generalizes Walk-on-Spheres to mixed Dirichlet + Neumann boundaries via star-shaped ray-clipping and Poisson-kernel gradient estimators.  
   - *Verified Gap (`p0_4`, `Exp C1–C3`):* While the raw gradient vector $\hat{g}$ is unbiased, *any* nonlinear derived functional ($\|\nabla u\|^2$, $\|\nabla u\|$, $L_{\text{eff}} = 1/\|\nabla u\|$) suffers severe $O(\mathrm{Var}(\hat{g}))$ Jensen bias (`+66%` to `+562%` on $\|\nabla u\|^2$ in `Exp C3`!).

2. **Robust Derivative Estimation with Walk on Stars** — Z. Yu, R. Sawhney, B. Miller, **SIGGRAPH Asia 2025** (`https://projects.shuangz.com/grad-wost-sa25/`)  
   - *Mechanism:* Reduces first-order derivative variance via control variates (baseline subtraction $u_k - \bar{u}$ / antithetic pairing) and boundary-derivative regularization.  
   - *Verified Relationship (`Exp C1`, `Exp C3`):* SA25 dramatically cuts gradient variance (`RMSE 1590% → 177%` at `N=32`), **but because it still returns a plug-in estimate of $\|\hat{g}\|^2$ or $\|\hat{g}\|$, large residual Jensen bias persists** (`+73.0%` at `N=32`, `+43.8%` at `N=64`, `+10.7%` at `N=256` in `Exp C3`). Our $O(1)$-memory U-Statistic + Tangential-Variance Taylor debiaser **composes directly on top of SA25 CV-WoSt at ZERO extra walks**, cutting bias another `14–23×` while *also* reducing RMSE!

3. **Harmonic Caching for Walk on Spheres** — Y. Zhou et al., **SIGGRAPH Asia 2025** (`https://research.nvidia.com/labs/prl/publication/zhou2025harmonic/`)  
   - *Mechanism:* Caches harmonic local expansions to reuse nearby walk evaluations across space.  
   - *Relationship:* Reduces variance via spatial reuse; orthogonal to pointwise nonlinear-functional debiasing (which applies to any residual variance of cached or uncached estimators).

4. **Gradient Domain Reconstruction for Monte Carlo PDE Solvers** — Z. Wu, Z. Hu, S. Zhao, K. Xu, **SIGGRAPH 2026 (Honorable Mention)** (`https://doi.org/10.1145/3811295`)  
   - *Mechanism:* Reconstructs smoother field/gradient solutions by combining spatial neighborhood estimates in a screened Poisson / gradient-domain reconstruction.  
   - *Verified Comparison (`Exp C3`):* Spatial smoothing substantially lowers interior RMSE (`50.9% → 25.1%`), **but introduces an irreducible $O(h^2)$ curvature bias near curved boundaries (`-10.66%` even at `N=256`)** that does NOT vanish with more walks, whereas our pointwise debiaser stays unbiased (`+0.51%` near boundary) and requires no spatial neighbor grid!

5. **Monte Carlo PDE Solvers for Nonlinear Radiative Boundary Conditions** — H. Bao, Z. Shen, B. Wang, **SIGGRAPH 2026** (`https://doi.org/10.1145/3811321`, `https://arxiv.org/abs/2604.21717`)  
   - *Mechanism:* Uses branching / Russian-roulette unbiased Monte Carlo series for nonlinear boundary terms ($T^4$ radiation).  
   - *Distinction:* Addresses nonlinear *boundary conditions inside the PDE*, whereas our Direction C discovery addresses **nonlinear derived functionals of the PDE gradient** ($\|\nabla u\|^2$, $\|\nabla u\|$, $L_{\text{eff}}$) evaluated at *post-solve query time* with $O(1)$ registers per GPU thread (`Exp C2`) and direct downstream nonlinear PDE error suppression (`10.4×` lower voltage/current error in `Exp C1`).
