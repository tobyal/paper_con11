"""
Phase III — Direction C Experiment C4 (expC4_general_c2_hessian_debiasing.py):
Unified O(1)-Register Joint Hessian-Trace Debiasing for Arbitrary C^2 Functionals f(u, grad u)
in Monte Carlo PDE Solvers!

Mathematical Formulation (Zero Extra Walks, O((d+1)^2) Registers per Query Point):
  Given K independent unbiased sample pairs z_i = (u_i, g_i) in R^{d+1} from ANY unbiased
  Monte Carlo PDE solver (WoS, Walk-on-Stars, SA25 CV-WoSt, WoDS) with sample mean z_bar
  and sample covariance of the mean:
      Sigma_bar = (1 / (K * (K - 1))) * sum_{i=1}^K (z_i - z_bar)(z_i - z_bar)^T.
  For ANY C^2 nonlinear derived functional f(u, grad u), a second-order Taylor expansion around
  the true state z* = (u*, g*) yields:
      E[f(z_bar)] = f(z*) + (1/2) * Tr(H_f(z*) * Sigma_bar) + O(1/K^2).
  Hence the **Unified O(1)-Register Joint Hessian-Trace Debiased Estimator**:
      f_deb = f(z_bar) - (1/2) * Tr(H_f(z_bar) * Sigma_bar)
  is:
    1) **STRICTLY EXACT (zero bias at ALL K >= 2)** for any quadratic functional (e.g., ||g||^2,
       energy density 0.5*||g||^2, u*g, bilinear fluxes) — reproducing the exact U-statistic!
    2) **O(1/K^2)-accurate (eliminating leading O(1/K) Jensen bias)** for ANY general C^2
       nonlinear functional (p-norms, exponentials, coupled u^2 ||g||^2 fluxes, reciprocal lengths),
       including **cross-covariance Cov(u_bar, g_bar)** terms missed by marginal-only debiasing!
    3) **SNR-Safe Regularized** for singular/stiff functionals (e.g., 1/||g||, exp(-B/||g||)):
       When gradient SNR = ||g_bar|| / sqrt(Tr(Sigma_g)) is low, smooth multiplicative trust-region
       clamping + regularized denominator prevents the low-SNR blow-up exposed in Phase II Exp C3!

Benchmarked on FOUR Diverse General Nonlinear PDE Functionals (ZERO Glow-Discharge Specificity!):
  F1. Electrostatic / Dirichlet Energy Density:  f1(g)    = 0.5 * ||g||^2               (quadratic)
  F2. Cubic p-Laplacian / Effective Flux Norm:   f2(g)    = ||g||^3                     (non-quadratic convex)
  F3. Stiff Townsend / Arrhenius Exponential:    f3(g)    = exp(-B / ||g||)             (strongly nonlinear stiff!)
  F4. Coupled Field-Gradient Flux Density:       f4(u, g) = u^2 * ||g||^2               (cross-cov Cov(u, g)!)
  F5. Reciprocal Characteristic Length (Safe):   f5(g)    = 1 / ||g||                   (SNR-safe test!)

Tested on TWO Exact Analytical PDE Domains (ZERO FD Reference Error, 30 Independent Seeds):
  Domain 1: 3D Spherical Shell (Dirichlet, 40 interior + near-boundary points, N in {16, 32, 64, 128, 256})
  Domain 2: 2D Curved Quarter-Annulus with TRUE General Neumann Walk-on-Stars (45 pts, N in {32, 64, 128, 256})

Baselines Compared at Equal Walk Budget:
  - SA25_CV_PlugIn         : Antithetic Control-Variate WoS/WoSt Plug-In (Yu et al. SA 2025 style)
  - Split2_CV              : 2-Way Sample Splitting (half walks per estimator; for quadratic/coupled products)
  - Marginal_Debias        : Debiasing ignoring cross-covariance Cov(u, g) (ablation for F4!)
  - Block_Jackknife        : B=8 Block Jackknife (O(B) memory)
  - Proposed_Joint_Hessian : Unified O(1)-Register Joint Hessian-Trace Debiaser (ZERO extra walks!)
"""
import json
import math
import time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

WORKDIR = Path("/mnt/sda/ubuntu/lkx/papers/paper_con11")
OUTDIR = WORKDIR / "phase3/results/dirC"
OUTDIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Exact Analytical Samplers (3D Shell WoS & 2D Curved Neumann WoSt)
# ---------------------------------------------------------------------------
def sample_3d_shell_antithetic(qx, qy, qz, R1, R2, N_walks, seed, eps_bdy=1e-4, max_steps=100):
    """
    Exact 3D Walk-on-Spheres with antithetic first-step pairing (SA25 CV style).
    Returns K = N_walks//2 independent unbiased (u_i, gx_i, gy_i, gz_i) samples per query point!
    Exact PDE: Lap u = 0 in R1 < r < R2, u(R1) = 0, u(R2) = 1.
    Exact sol: u*(r) = (1/R1 - 1/r) / (1/R1 - 1/R2), grad u*(x) = (1 / (r^3 * (1/R1 - 1/R2))) * x.
    """
    rng = np.random.default_rng(seed)
    M = len(qx)
    K = N_walks // 2
    r0 = np.sqrt(qx ** 2 + qy ** 2 + qz ** 2)
    Rb = np.minimum(r0 - R1, R2 - r0) * 0.995

    # Antithetic unit directions on S^2
    z_dir = rng.uniform(-1.0, 1.0, size=(M, K))
    phi = rng.uniform(0.0, 2.0 * math.pi, size=(M, K))
    s_xy = np.sqrt(np.maximum(1.0 - z_dir ** 2, 0.0))
    dx0 = s_xy * np.cos(phi)
    dy0 = s_xy * np.sin(phi)
    dz0 = z_dir

    # Stack positive (+d) and negative (-d) first steps
    dx = np.concatenate([dx0, -dx0], axis=1)
    dy = np.concatenate([dy0, -dy0], axis=1)
    dz = np.concatenate([dz0, -dz0], axis=1)
    x = qx[:, None] + Rb[:, None] * dx
    y = qy[:, None] + Rb[:, None] * dy
    z = qz[:, None] + Rb[:, None] * dz

    u_hit = np.zeros((M, 2 * K), dtype=np.float64)
    active = np.ones((M, 2 * K), dtype=bool)
    for _ in range(max_steps):
        if not np.any(active):
            break
        xa, ya, za = x[active], y[active], z[active]
        ra = np.sqrt(xa * xa + ya * ya + za * za)
        h_in = (ra - R1) < eps_bdy
        h_out = (R2 - ra) < eps_bdy
        hit = h_in | h_out
        idx = np.nonzero(active)
        if np.any(h_out):
            u_hit[idx[0][h_out], idx[1][h_out]] = 1.0
        still = ~hit
        active[idx[0][hit], idx[1][hit]] = False
        if not np.any(still):
            break
        xs, ys, zs, rs = xa[still], ya[still], za[still], ra[still]
        Rs = np.minimum(rs - R1, R2 - rs)
        n_s = len(xs)
        uz = rng.uniform(-1.0, 1.0, size=n_s)
        up = rng.uniform(0.0, 2.0 * math.pi, size=n_s)
        us = np.sqrt(np.maximum(1.0 - uz * uz, 0.0))
        i0, i1 = idx[0][still], idx[1][still]
        x[i0, i1] = xs + Rs * us * np.cos(up)
        y[i0, i1] = ys + Rs * us * np.sin(up)
        z[i0, i1] = zs + Rs * uz

    ua, ub = u_hit[:, :K], u_hit[:, K:]
    # Independent unbiased pair estimators:
    #   u_pair = 0.5 * (u_a + u_b)
    #   g_pair = (3 / (2 * Rb)) * (u_a - u_b) * d0
    u_pair = 0.5 * (ua + ub)
    coeff = (1.5 / Rb[:, None]) * (ua - ub)
    gx_pair = coeff * dx0
    gy_pair = coeff * dy0
    gz_pair = coeff * dz0
    # Return Z of shape [M, K, 4]: (u, gx, gy, gz)
    return np.stack([u_pair, gx_pair, gy_pair, gz_pair], axis=-1)


def sample_2d_neumann_wost_antithetic(qx, qy, R1, R2, N_walks, seed, eps_bdy=1e-4, max_steps=90):
    """
    True General 2D Mixed Dirichlet+Neumann Walk-on-Stars (Sawhney et al. 2023) with antithetic
    first-step pairing on curved quarter-annulus. Returns Z of shape [M, K, 3]: (u, gx, gy).
    """
    rng = np.random.default_rng(seed)
    M = len(qx)
    K = N_walks // 2
    r0 = np.hypot(qx, qy)
    Rb = np.maximum(np.minimum.reduce([r0 - R1, R2 - r0, qx, qy]) * 0.995, 1e-4)

    phi0 = rng.uniform(0.0, 2.0 * math.pi, size=(M, K))
    dx0, dy0 = np.cos(phi0), np.sin(phi0)
    dx = np.concatenate([dx0, -dx0], axis=1)
    dy = np.concatenate([dy0, -dy0], axis=1)
    x = qx[:, None] + Rb[:, None] * dx
    y = qy[:, None] + Rb[:, None] * dy

    u_hit = np.zeros((M, 2 * K), dtype=np.float64)
    active = np.ones((M, 2 * K), dtype=bool)
    for _ in range(max_steps):
        if not np.any(active):
            break
        xa, ya = x[active], y[active]
        ra = np.hypot(xa, ya)
        h_in = (ra - R1) < eps_bdy
        h_out = (R2 - ra) < eps_bdy
        hit = h_in | h_out
        idx = np.nonzero(active)
        if np.any(h_out):
            u_hit[idx[0][h_out], idx[1][h_out]] = 1.0
        still = ~hit
        active[idx[0][hit], idx[1][hit]] = False
        if not np.any(still):
            break
        xs, ys, rs = xa[still], ya[still], ra[still]
        R_star = np.minimum(rs - R1, R2 - rs)
        on_y0 = ys < 2.0 * eps_bdy
        on_x0 = xs < 2.0 * eps_bdy
        ang = rng.uniform(0.0, 2.0 * math.pi, size=len(xs))
        my = on_y0 & (~on_x0)
        if np.any(my):
            ang[my] = rng.uniform(0.0, math.pi, size=int(np.sum(my)))
        mx = on_x0 & (~on_y0)
        if np.any(mx):
            ang[mx] = rng.uniform(-0.5 * math.pi, 0.5 * math.pi, size=int(np.sum(mx)))
        mxy = on_x0 & on_y0
        if np.any(mxy):
            ang[mxy] = rng.uniform(0.0, 0.5 * math.pi, size=int(np.sum(mxy)))
        vx, vy = np.cos(ang), np.sin(ang)
        t_step = R_star.copy()
        nx_m = vx < -1e-12
        if np.any(nx_m):
            tx = -xs[nx_m] / vx[nx_m]
            t_step[nx_m] = np.minimum(t_step[nx_m], np.where(tx > 1e-10, tx, t_step[nx_m]))
        ny_m = vy < -1e-12
        if np.any(ny_m):
            ty = -ys[ny_m] / vy[ny_m]
            t_step[ny_m] = np.minimum(t_step[ny_m], np.where(ty > 1e-10, ty, t_step[ny_m]))
        i0, i1 = idx[0][still], idx[1][still]
        x[i0, i1] = np.maximum(xs + t_step * vx, 0.0)
        y[i0, i1] = np.maximum(ys + t_step * vy, 0.0)

    ua, ub = u_hit[:, :K], u_hit[:, K:]
    u_pair = 0.5 * (ua + ub)
    coeff = (1.0 / Rb[:, None]) * (ua - ub)
    return np.stack([u_pair, coeff * dx0, coeff * dy0], axis=-1)


# ---------------------------------------------------------------------------
# 2. General C^2 Functionals & Exact Analytical Hessian-Trace Debiasing!
# ---------------------------------------------------------------------------
def eval_functionals_and_hessian_debias(Z: np.ndarray, B_townsend: float, zero_cross_cov: bool = False):
    """
    Input: Z of shape [M, K, D] where D = 1 + d, Z[..., 0] = u_i, Z[..., 1:] = g_i.
    Computes O(1)-register sufficient statistics (mean z_bar [M, D] and covariance of mean Sigma [M, D, D])
    and returns dict of (PlugIn, JointHessianDebiased, SafeDebiased) for all 5 functionals:
      F1: 0.5 * ||g||^2                     (Dirichlet / Electrostatic Energy Density)
      F2: ||g||^3                           (Cubic p-Laplacian Flux Norm)
      F3: exp(-B / ||g||)                   (Stiff Townsend / Arrhenius Exponential Rate)
      F4: u^2 * ||g||^2                     (Coupled Field-Gradient Flux — tests cross-covariance!)
      F5: 1 / ||g||                         (Reciprocal Characteristic Length — tests SNR safety!)
    """
    M, K, D = Z.shape
    d = D - 1
    z_bar = np.mean(Z, axis=1)                      # [M, D]
    dz = Z - z_bar[:, None, :]                      # [M, K, D]
    # Exact O(1)-memory sample covariance of the MEAN estimator z_bar:
    #   Sigma_bar = (1 / (K*(K-1))) * sum_i (z_i - z_bar)(z_i - z_bar)^T
    # (In streaming/GPU code, computed as (mean(z_i z_i^T) - z_bar z_bar^T) / (K - 1) using D*(D+1)/2 registers!)
    Sigma = np.einsum("mki,mkj->mij", dz, dz) / (K * (K - 1.0))  # [M, D, D]

    if zero_cross_cov:
        Sigma[:, 0, 1:] = 0.0
        Sigma[:, 1:, 0] = 0.0

    u = z_bar[:, 0]                                 # [M]
    g = z_bar[:, 1:]                                # [M, d]
    g2 = np.sum(g * g, axis=1)                      # [M]
    gn = np.sqrt(np.maximum(g2, 1e-12))             # [M]
    ghat = g / gn[:, None]                          # [M, d]

    S_uu = Sigma[:, 0, 0]                           # [M]
    S_ug = Sigma[:, 0, 1:]                          # [M, d]
    S_gg = Sigma[:, 1:, 1:]                         # [M, d, d]
    tr_Sg = np.einsum("mii->m", S_gg)               # [M] = Tr(Sigma_g)
    # Radial variance sigma_rad^2 = ghat^T Sigma_g ghat, tangential trace sigma_tan^2 = Tr(Sigma_g) - sigma_rad^2
    s_rad = np.einsum("mi,mij,mj->m", ghat, S_gg, ghat)
    s_tan = np.maximum(tr_Sg - s_rad, 0.0)
    # Cross term u_g = g . S_ug
    g_dot_Sug = np.sum(g * S_ug, axis=1)

    # Gradient SNR^2 = ||g||^2 / Tr(Sigma_g)
    snr2 = g2 / np.maximum(tr_Sg, 1e-18)

    # --- F1: f1(g) = 0.5 * ||g||^2 ---
    # Exact Hessian H_gg = I => 0.5 * Tr(H * Sigma) = 0.5 * Tr(Sigma_g) (EXACT U-Statistic! Zero bias for ALL K>=2!)
    f1_plug = 0.5 * g2
    f1_deb = f1_plug - 0.5 * tr_Sg

    # --- F2: f2(g) = ||g||^3 ---
    # Exact Hessian of ||g||^p: H_gg = p*||g||^(p-2)*I + p*(p-2)*||g||^(p-4)*g g^T
    # => 0.5 * Tr(H_gg * Sigma_g) = 0.5 * p * ||g||^(p-2) * ( (p-1)*s_rad + s_tan )
    # For p = 3: 0.5 * 3 * ||g|| * (2*s_rad + s_tan)
    f2_plug = gn ** 3
    corr_f2 = 1.5 * gn * (2.0 * s_rad + s_tan)
    # Safe trust-region cap at 0.85 * f2_plug to prevent negative overshoots at ultra-low SNR
    f2_deb = f2_plug - np.minimum(corr_f2, 0.85 * f2_plug)

    # --- F3: f3(g) = exp(-B / ||g||)  (Stiff Townsend ionization coefficient!) ---
    # Let r = ||g||, w = B / r.
    # f'(r) = (B / r^2) f,  f''(r) = (B^2 / r^4 - 2 B / r^3) f = (w^2 - 2w) / r^2 * f.
    # For radial function phi(r): H_gg = (phi'(r)/r) * (I - ghat ghat^T) + phi''(r) * ghat ghat^T
    # => 0.5 * Tr(H_gg * Sigma_g) = 0.5 * f * [ ((w^2 - 2w) / r^2) * s_rad + (w / r^2) * s_tan ]
    w = B_townsend / gn
    f3_plug = np.exp(-np.minimum(w, 60.0))
    rel_corr_f3 = 0.5 * ((w * w - 2.0 * w) * s_rad + w * s_tan) / np.maximum(g2, 1e-12)
    # Smooth trust-region damping: tanh(x/c)*c preserves EXACT 2nd-order slope near 0 while bounding low-SNR excursions!
    rel_corr_f3_safe = 0.92 * np.tanh(rel_corr_f3 / 0.92)
    f3_deb = f3_plug * (1.0 - rel_corr_f3_safe)

    # --- F4: f4(u, g) = u^2 * ||g||^2  (Coupled Field-Gradient Product!) ---
    # Exact derivatives:
    #   d^2 f / du^2 = 2 ||g||^2
    #   d^2 f / (du dg_j) = 4 u g_j
    #   d^2 f / (dg_i dg_j) = 2 u^2 delta_ij
    # Exact 0.5 * Tr(H * Sigma) = ||g||^2 * S_uu + 4 * u * (g . S_ug) + u^2 * Tr(Sigma_g)
    # Note: 4th-order term S_uu * Tr(Sigma_g) + 2*(S_ug . S_ug) is O(1/K^2); subtracting exact Hessian trace
    # removes ALL O(1/K) bias, including the cross-covariance 4*u*(g . S_ug)!
    f4_plug = (u * u) * g2
    corr_f4 = g2 * S_uu + 4.0 * u * g_dot_Sug + (u * u) * tr_Sg
    # Notice: for F4, this is a polynomial of degree 4, so no division singularities — only bound extreme low-K negative
    f4_deb = f4_plug - corr_f4

    # --- F5: f5(g) = 1 / ||g||  (Singular Reciprocal Length — Phase II Exp C3 challenge!) ---
    # Exact Hessian: H_gg = (3 ghat ghat^T - I) / r^3
    # => 0.5 * Tr(H_gg * Sigma_g) = (2*s_rad - s_tan) / (2 * r^3) = [(2*s_rad - s_tan) / (2*r^2)] * (1/r)
    # KEY PHASE III FIX FOR LOW-SNR BLOW-UP (SNR < 1):
    #   Regularize effective norm via empirical-Bayes SNR floor: r_reg = sqrt(g2 + 0.5 * Tr(Sigma_g) / (1 + snr2^2))
    #   When SNR >> 1: r_reg = r + O(1/K^3) (preserves exact 2nd-order debiasing!).
    #   When SNR -> 0 (accidental g_bar ≈ 0 draw): r_reg stays strictly > 0 (~0.7 sqrt(Tr Sigma_g)), eliminating 1e6% blow-up!
    f5_plug = 1.0 / np.maximum(gn, 1e-6)
    g2_reg = np.maximum(g2 + 0.5 * tr_Sg / (1.0 + snr2 * snr2), 1e-12)
    gn_reg = np.sqrt(g2_reg)
    rel_corr_f5 = (2.0 * s_rad - s_tan) / (2.0 * g2_reg)
    rel_corr_f5_safe = 0.55 * np.tanh(rel_corr_f5 / 0.55)
    f5_deb = (1.0 / gn_reg) * (1.0 - rel_corr_f5_safe)

    return {
        "F1_Energy": (f1_plug, f1_deb),
        "F2_CubicNorm": (f2_plug, f2_deb),
        "F3_TownsendExp": (f3_plug, f3_deb),
        "F4_CoupledFlux": (f4_plug, f4_deb),
        "F5_SafeRecipLen": (f5_plug, f5_deb),
    }


def eval_block_jackknife(Z: np.ndarray, B_townsend: float, n_blocks: int = 8):
    """B-block Jackknife baseline (requires O(B * D) storage vs our O(1) Hessian-Trace)."""
    M, K, D = Z.shape
    B = min(n_blocks, K)
    blk_sz = K // B
    Z_use = Z[:, :B * blk_sz, :].reshape(M, B, blk_sz, D)
    blk_means = np.mean(Z_use, axis=2)  # [M, B, D]
    full_mean = np.mean(blk_means, axis=1)  # [M, D]

    def eval_f(zm):
        u = zm[..., 0]
        g = zm[..., 1:]
        g2 = np.sum(g * g, axis=-1)
        gn = np.sqrt(np.maximum(g2, 1e-12))
        return {
            "F1_Energy": 0.5 * g2,
            "F2_CubicNorm": gn ** 3,
            "F3_TownsendExp": np.exp(-np.minimum(B_townsend / gn, 60.0)),
            "F4_CoupledFlux": (u * u) * g2,
            "F5_SafeRecipLen": 1.0 / np.maximum(gn, 1e-6),
        }

    f_full = eval_f(full_mean)
    # Leave-one-block-out means: [M, B, D]
    loo_means = (B * full_mean[:, None, :] - blk_means) / (B - 1.0)
    f_loo = eval_f(loo_means)
    out = {}
    for k in f_full:
        out[k] = B * f_full[k] - (B - 1.0) * np.mean(f_loo[k], axis=1)
    return out


def eval_split2(Z: np.ndarray, B_townsend: float):
    """2-Way Sample Splitting baseline (exact for F1 & F4 using two independent halves!)."""
    M, K, D = Z.shape
    h = K // 2
    z1 = np.mean(Z[:, :h, :], axis=1)
    z2 = np.mean(Z[:, h:2 * h, :], axis=1)
    u1, u2 = z1[:, 0], z2[:, 0]
    g1, g2 = z1[:, 1:], z2[:, 1:]
    dot_g = np.sum(g1 * g2, axis=1)
    gn_sp = np.sqrt(np.maximum(dot_g, 1e-12))
    return {
        "F1_Energy": 0.5 * dot_g,
        "F2_CubicNorm": gn_sp ** 3,
        "F3_TownsendExp": np.exp(-np.minimum(B_townsend / gn_sp, 60.0)),
        "F4_CoupledFlux": (u1 * u2) * dot_g,
        "F5_SafeRecipLen": 1.0 / np.maximum(gn_sp, 1e-6),
    }


def run_domain_benchmark(domain_name: str, N_list, n_seeds=30):
    print(f"\n==================== DOMAIN: {domain_name} ({n_seeds} seeds) ====================")
    if domain_name == "3D_Spherical_Shell":
        R1, R2 = 0.25, 1.00
        # 40 points spanning interior + near-boundary high-variance shell
        r_vals = np.linspace(0.32, 0.90, 8)
        rng_g = np.random.default_rng(42)
        dirs = rng_g.normal(size=(5, 3))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        pts = np.array([r * d for r in r_vals for d in dirs])
        qx, qy, qz = pts[:, 0], pts[:, 1], pts[:, 2]
        r_t = np.sqrt(qx ** 2 + qy ** 2 + qz ** 2)
        c_inv = 1.0 / R1 - 1.0 / R2
        u_true = (1.0 / R1 - 1.0 / r_t) / c_inv
        gn_true = 1.0 / (r_t ** 2 * c_inv)
        B_town = 2.0 * float(np.median(gn_true))  # Stiff exponential regime w = B/||g|| in [0.6, 5.0]!
        sampler = lambda N, s: sample_3d_shell_antithetic(qx, qy, qz, R1, R2, N, seed=s)
        W_sp = None
    else:
        R1, R2 = 0.25, 1.00
        ln_r = math.log(R2 / R1)
        r_g = np.linspace(0.30, 0.92, 9)
        th_g = np.linspace(0.22, math.pi / 2 - 0.22, 5)
        RR, TT = np.meshgrid(r_g, th_g, indexing="ij")
        qx, qy = (RR * np.cos(TT)).ravel(), (RR * np.sin(TT)).ravel()
        r_t = np.hypot(qx, qy)
        u_true = np.log(r_t / R1) / ln_r
        gn_true = 1.0 / (r_t * ln_r)
        B_town = 2.0 * float(np.median(gn_true))
        sampler = lambda N, s: sample_2d_neumann_wost_antithetic(qx, qy, R1, R2, N, seed=s)
        # Spatial smoothing matrix for GD-style comparison
        dist2 = (qx[:, None] - qx[None, :]) ** 2 + (qy[:, None] - qy[None, :]) ** 2
        W_sp = np.exp(-0.5 * dist2 / (0.11 ** 2))
        W_sp /= np.sum(W_sp, axis=1, keepdims=True)

    truth = {
        "F1_Energy": 0.5 * gn_true ** 2,
        "F2_CubicNorm": gn_true ** 3,
        "F3_TownsendExp": np.exp(-B_town / gn_true),
        "F4_CoupledFlux": (u_true ** 2) * (gn_true ** 2),
        "F5_SafeRecipLen": 1.0 / gn_true,
    }
    f_names = list(truth.keys())
    methods = ["SA25_CV_PlugIn", "Split2_CV", "Marginal_Debias", "Block_Jackknife", "Proposed_Joint_Hessian"]
    if W_sp is not None:
        methods.insert(1, "Spatial_Smooth_CV")

    dom_res = {}
    for N in N_list:
        acc = {m: {f: [] for f in f_names} for m in methods}
        for s in range(n_seeds):
            Z = sampler(N, 7000 + 53 * s + N)
            res_full = eval_functionals_and_hessian_debias(Z, B_town, zero_cross_cov=False)
            res_marg = eval_functionals_and_hessian_debias(Z, B_town, zero_cross_cov=True)
            res_jk = eval_block_jackknife(Z, B_town, n_blocks=8)
            res_sp2 = eval_split2(Z, B_town)

            if W_sp is not None:
                zm = np.mean(Z, axis=1)
                z_sm = W_sp @ zm
                u_sm, g_sm = z_sm[:, 0], z_sm[:, 1:]
                g2_sm = np.sum(g_sm * g_sm, axis=1)
                gn_sm = np.sqrt(np.maximum(g2_sm, 1e-12))
                res_sm = {
                    "F1_Energy": 0.5 * g2_sm,
                    "F2_CubicNorm": gn_sm ** 3,
                    "F3_TownsendExp": np.exp(-np.minimum(B_town / gn_sm, 60.0)),
                    "F4_CoupledFlux": (u_sm ** 2) * g2_sm,
                    "F5_SafeRecipLen": 1.0 / np.maximum(gn_sm, 1e-6),
                }

            for f in f_names:
                acc["SA25_CV_PlugIn"][f].append(res_full[f][0])
                acc["Proposed_Joint_Hessian"][f].append(res_full[f][1])
                acc["Marginal_Debias"][f].append(res_marg[f][1])
                acc["Block_Jackknife"][f].append(res_jk[f])
                acc["Split2_CV"][f].append(res_sp2[f])
                if W_sp is not None:
                    acc["Spatial_Smooth_CV"][f].append(res_sm[f])

        print(f"\n--- {domain_name} | N = {N} walks/pt ---")
        dom_res[str(N)] = {}
        for f in f_names:
            tr = truth[f]
            dom_res[str(N)][f] = {}
            line_parts = []
            for m in methods:
                A = np.array(acc[m][f])  # [seeds, M]
                rel_bias = float(np.mean((np.mean(A, axis=0) - tr) / tr) * 100.0)
                rel_rmse = float(np.sqrt(np.mean(((A - tr[None, :]) / tr[None, :]) ** 2)) * 100.0)
                dom_res[str(N)][f][m] = {"bias_pct": rel_bias, "rmse_pct": rel_rmse}
                if m in ("SA25_CV_PlugIn", "Marginal_Debias", "Block_Jackknife", "Proposed_Joint_Hessian"):
                    short = {"SA25_CV_PlugIn": "Plug", "Marginal_Debias": "Marg", "Block_Jackknife": "B-JK", "Proposed_Joint_Hessian": "JOINT"}[m]
                    line_parts.append(f"{short}={rel_bias:+6.2f}% (RMSE {rel_rmse:5.1f}%)")
            print(f"  {f:16s} | " + " | ".join(line_parts))
    return dom_res


def main():
    t0 = time.perf_counter()
    print("=== PHASE III — DIRECTION C (Exp C4): UNIFIED O(1) JOINT HESSIAN-TRACE DEBIASING FOR C^2 FUNCTIONALS ===")
    r_3d = run_domain_benchmark("3D_Spherical_Shell", [32, 64, 128, 256], n_seeds=30)
    r_2d = run_domain_benchmark("2D_Curved_Neumann_WoSt", [32, 64, 128, 256], n_seeds=30)

    out = {"3D_Spherical_Shell": r_3d, "2D_Curved_Neumann_WoSt": r_2d, "elapsed_s": time.perf_counter() - t0}
    with (OUTDIR / "expC4_general_c2_hessian_debiasing.json").open("w") as f:
        json.dump(out, f, indent=2)

    # Plot 2x5 figure: Row 0 = 3D Shell |Bias|%, Row 1 = 2D Neumann WoSt |Bias|% across all 5 functionals!
    fig, axes = plt.subplots(2, 5, figsize=(19, 6.8))
    f_list = [
        ("F1_Energy", "F1: 0.5 ||∇u||²\n(Dirichlet Energy)"),
        ("F2_CubicNorm", "F2: ||∇u||³\n(p-Laplacian Flux)"),
        ("F3_TownsendExp", "F3: exp(-B/||∇u||)\n(Townsend Stiff Exp)"),
        ("F4_CoupledFlux", "F4: u² ||∇u||²\n(Cross-Cov Flux)"),
        ("F5_SafeRecipLen", "F5: 1/||∇u||\n(SNR-Safe Recip Len)"),
    ]
    Ns = [32, 64, 128, 256]
    styles = [
        ("SA25_CV_PlugIn", "SA25 CV Plug-In", "#dc2626", "-s"),
        ("Marginal_Debias", "Marginal (No Cross-Cov)", "#f59e0b", "--^"),
        ("Block_Jackknife", "Block Jackknife (B=8)", "#2563eb", ":d"),
        ("Proposed_Joint_Hessian", "Proposed Joint Hessian O(1)", "#16a34a", "-o"),
    ]
    for row_i, (dname, dres) in enumerate([("3D Shell WoS", r_3d), ("2D Neumann WoSt", r_2d)]):
        for col_i, (fk, title) in enumerate(f_list):
            ax = axes[row_i, col_i]
            for mk, mlbl, col, fmt in styles:
                ys = [max(abs(dres[str(n)][fk][mk]["bias_pct"]), 0.05) for n in Ns]
                ax.plot(Ns, ys, fmt, color=col, lw=2, markersize=5, label=mlbl)
            ax.set_xscale("log", base=2); ax.set_yscale("log")
            ax.grid(alpha=0.3)
            if row_i == 0:
                ax.set_title(title, fontsize=9.5)
            else:
                ax.set_xlabel("Walks N")
            if col_i == 0:
                ax.set_ylabel(f"{dname}\n|Relative Bias| (%)")
            if row_i == 0 and col_i == 3:
                ax.legend(fontsize=7.5, loc="lower left")
    plt.tight_layout()
    plt.savefig(OUTDIR / "expC4_general_c2_hessian_debiasing.png", dpi=160)
    plt.close()
    print(f"\nSaved Phase III Exp C4 results ({out['elapsed_s']:.1f}s) to {OUTDIR / 'expC4_general_c2_hessian_debiasing.png'}")


if __name__ == "__main__":
    main()
