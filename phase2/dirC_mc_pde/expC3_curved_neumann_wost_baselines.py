"""
Phase II — Direction C Experiment C3 (expC3_curved_neumann_wost_baselines.py):
General Mixed-Boundary Walk-on-Stars (Sawhney et al. 2023) + 2025-2026 Baseline Comparison!

Directly addresses Phase II Section 6.3:
  "Do not rely only on Exp 13A Naive WoSt as baseline; benchmark against 2025-2026 top-venue
   methods (SA25 control-variate/centered derivative estimation, SIGGRAPH 2026 spatial gradient-domain
   smoothing) on TRUE general mixed Dirichlet+Neumann Walk-on-Stars, including near-boundary
   high-variance regimes, across 25 independent random seeds!"

Exact Analytical Mixed-Boundary PDE (Curved 2D Quarter-Annulus):
  Domain: Omega = {(r, theta): R1 <= r <= R2, 0 <= theta <= pi/2}, R1 = 0.25, R2 = 1.00.
  Boundary conditions:
    - Dirichlet inner arc r = R1: u = 0
    - Dirichlet outer arc r = R2: u = 1
    - Neumann radial walls theta = 0 and theta = pi/2: du/dn = 0  (handled by TRUE WoSt ray-casting!)
  Exact Analytical Solution (ZERO FD reference error!):
    u*(r) = ln(r / R1) / ln(R2 / R1)
    grad u*(x, y) = (1 / (r * ln(R2 / R1))) * r_hat
    ||grad u*|| = 1 / (r * ln(R2 / R1))
    L_eff*(r) = 1 / ||grad u*|| = r * ln(R2 / R1)

Methods Compared at Equal Walk Budget (N in {32, 64, 128, 256} walks/query, 25 seeds):
  1) Naive WoSt Plug-In (Sawhney et al. 2023)
  2) Centered Control-Variate WoSt Plug-In (Yu et al. SA 2025 zero-mean baseline subtraction g_i = (d/R)*(u_i - u_bar)*dir_i)
  3) Spatial Local-Linear Smoothing (inspired by SIGGRAPH 2026 Gradient-Domain Reconstruction:
     aggregates gradients across neighboring query points — cuts variance but introduces O(h^2) curvature bias!)
  4) 2-Way Split-Sample CV-WoSt (unbiased for ||g||^2, higher variance)
  5) Proposed Zero-Extra-Walk O(1)-Memory U-Statistic + Tangential-Variance Debiased CV-WoSt!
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
OUTDIR = WORKDIR / "phase2/results/dirC"
OUTDIR.mkdir(parents=True, exist_ok=True)


def wost_quarter_annulus_samples(
    qx: np.ndarray,
    qy: np.ndarray,
    R1: float,
    R2: float,
    N_walks: int,
    seed: int,
    antithetic: bool = True,
    eps_bdy: float = 1e-4,
    max_steps: int = 80,
):
    """
    True General 2D Walk-on-Stars (Sawhney et al. 2023) on curved quarter-annulus:
      - Dirichlet arcs r=R1 (u=0), r=R2 (u=1)
      - Neumann walls y=0 (theta=0), x=0 (theta=pi/2) via star-shaped ray-casting (NO mirror trick!)
    Returns per-walk (u_vals [M, N], dirs_x [M, N], dirs_y [M, N], R_ball [M]) for the first WoSt step!
    """
    rng = np.random.default_rng(seed)
    M = len(qx)
    # First-step star-shaped ball radius = distance to nearest Dirichlet arc (and within star region of Neumann!)
    # For the quarter-annulus, the entire domain is star-shaped from any interior point with respect to
    # the two planar Neumann walls (ray-clipping handles them exactly!).
    r0 = np.hypot(qx, qy)
    # Keep first step strictly inside interior for pure Poisson-kernel gradient validity (distance to ALL boundaries!)
    # This is the exact WoSt interior gradient sphere (Sawhney et al. 2023 / Yu et al. SA 2025)!
    R_ball = np.minimum.reduce([r0 - R1, R2 - r0, qx, qy]) * 0.995
    R_ball = np.maximum(R_ball, 1e-4)

    if antithetic:
        half = N_walks // 2
        phi_half = rng.uniform(0.0, 2.0 * math.pi, size=(M, half))
        phi = np.concatenate([phi_half, phi_half + math.pi], axis=1)
    else:
        phi = rng.uniform(0.0, 2.0 * math.pi, size=(M, N_walks))
    dx0 = np.cos(phi)
    dy0 = np.sin(phi)

    x = qx[:, None] + R_ball[:, None] * dx0
    y = qy[:, None] + R_ball[:, None] * dy0
    u_val = np.zeros((M, N_walks), dtype=np.float64)
    active = np.ones((M, N_walks), dtype=bool)

    for _ in range(max_steps):
        if not np.any(active):
            break
        xa = x[active]
        ya = y[active]
        ra = np.hypot(xa, ya)
        d_in = ra - R1
        d_out = R2 - ra
        hit_in = d_in < eps_bdy
        hit_out = d_out < eps_bdy
        hit_d = hit_in | hit_out

        # Record hits
        idx_act = np.nonzero(active)
        if np.any(hit_in):
            u_val[idx_act[0][hit_in], idx_act[1][hit_in]] = 0.0
        if np.any(hit_out):
            u_val[idx_act[0][hit_out], idx_act[1][hit_out]] = 1.0

        still = ~hit_d
        if not np.any(still):
            active[:] = False
            break

        xs, ys, rs = xa[still], ya[still], ra[still]
        # Walk-on-Stars radius = distance to nearest Dirichlet boundary!
        R_star = np.minimum(rs - R1, R2 - rs)

        # Check if on Neumann wall (y <= eps or x <= eps) -> sample inward hemisphere; else full circle!
        on_y0 = ys < 2.0 * eps_bdy
        on_x0 = xs < 2.0 * eps_bdy
        ang = rng.uniform(0.0, 2.0 * math.pi, size=len(xs))
        if np.any(on_y0 & (~on_x0)):
            m_y = on_y0 & (~on_x0)
            ang[m_y] = rng.uniform(0.0, math.pi, size=int(np.sum(m_y)))
        if np.any(on_x0 & (~on_y0)):
            m_x = on_x0 & (~on_y0)
            ang[m_x] = rng.uniform(-0.5 * math.pi, 0.5 * math.pi, size=int(np.sum(m_x)))
        if np.any(on_x0 & on_y0):
            m_xy = on_x0 & on_y0
            ang[m_xy] = rng.uniform(0.0, 0.5 * math.pi, size=int(np.sum(m_xy)))

        vx = np.cos(ang)
        vy = np.sin(ang)

        # Ray-clip against Neumann walls x=0 and y=0!
        t_step = R_star.copy()
        neg_x = vx < -1e-12
        if np.any(neg_x):
            tx = -xs[neg_x] / vx[neg_x]
            tx = np.where(tx > 1e-10, tx, t_step[neg_x])
            t_step[neg_x] = np.minimum(t_step[neg_x], tx)
        neg_y = vy < -1e-12
        if np.any(neg_y):
            ty = -ys[neg_y] / vy[neg_y]
            ty = np.where(ty > 1e-10, ty, t_step[neg_y])
            t_step[neg_y] = np.minimum(t_step[neg_y], ty)

        x_new = np.maximum(xs + t_step * vx, 0.0)
        y_new = np.maximum(ys + t_step * vy, 0.0)

        # Write back
        i0_s = idx_act[0][still]
        i1_s = idx_act[1][still]
        active[idx_act[0][hit_d], idx_act[1][hit_d]] = False
        x[i0_s, i1_s] = x_new
        y[i0_s, i1_s] = y_new

    return u_val, dx0, dy0, R_ball


def run_benchmark():
    print("=== PHASE II — DIRECTION C (Exp C3): GENERAL NEUMANN WALK-ON-STARS + 2025-2026 BASELINES ===")
    R1, R2 = 0.25, 1.00
    ln_ratio = math.log(R2 / R1)

    # Query grid across interior + near-boundary curved region (45 points: 9 radii x 5 angles)
    # Near-boundary r=0.29 (close to inner Dirichlet arc!) creates high gradient variance!
    r_grid = np.linspace(0.30, 0.92, 9)
    th_grid = np.linspace(0.22, math.pi / 2 - 0.22, 5)
    RR, TT = np.meshgrid(r_grid, th_grid, indexing="ij")
    qx = (RR * np.cos(TT)).ravel()
    qy = (RR * np.sin(TT)).ravel()
    M = len(qx)

    # Exact analytical ground truth (ZERO FD error!)
    r_true = np.hypot(qx, qy)
    gmag_true = 1.0 / (r_true * ln_ratio)
    g2_true = gmag_true ** 2
    Leff_true = r_true * ln_ratio

    # Spatial neighbor weights for Gradient-Domain Local-Linear Smoothing baseline (3x3 stencil on (r, theta) grid)
    # Bandwidth h_s matches grid spacing (~0.078)
    dist2 = (qx[:, None] - qx[None, :]) ** 2 + (qy[:, None] - qy[None, :]) ** 2
    h_smooth = 0.11
    W_sp = np.exp(-0.5 * dist2 / (h_smooth ** 2))
    W_sp = W_sp / np.sum(W_sp, axis=1, keepdims=True)

    N_list = [32, 64, 128, 256]
    n_seeds = 25
    results = {}

    for N in N_list:
        # Accumulate per-seed relative bias and RMSE across all M query points (and near-boundary subset r <= 0.38!)
        near_mask = r_true <= 0.40
        acc = {k: {"g2": [], "g": [], "Leff": []} for k in [
            "Naive_WoSt", "SA25_CV_PlugIn", "Spatial_Smooth_CV", "Split2_CV", "Proposed_Debiased_CV"
        ]}

        for s in range(n_seeds):
            # 1) True i.i.d. Naive WoSt (Sawhney et al. 2023, non-antithetic, no control variate)
            u_n, dx_n, dy_n, Rb_n = wost_quarter_annulus_samples(qx, qy, R1, R2, N, seed=5000 + 37 * s + N, antithetic=False)
            gx_naive = np.mean((2.0 / Rb_n[:, None]) * u_n * dx_n, axis=1)
            gy_naive = np.mean((2.0 / Rb_n[:, None]) * u_n * dy_n, axis=1)
            g2_naive = gx_naive ** 2 + gy_naive ** 2
            gm_naive = np.sqrt(g2_naive)
            Le_naive = 1.0 / np.maximum(gm_naive, 1e-6)
            acc["Naive_WoSt"]["g2"].append(g2_naive)
            acc["Naive_WoSt"]["g"].append(gm_naive)
            acc["Naive_WoSt"]["Leff"].append(Le_naive)

            # 2) SA25-style Control-Variate Centered Antithetic WoSt (exact same walk budget N!)
            u, dx0, dy0, Rb = wost_quarter_annulus_samples(qx, qy, R1, R2, N, seed=1000 + 37 * s + N, antithetic=True)
            half = N // 2
            u_a, u_b = u[:, :half], u[:, half:]
            # Notice (u_a - u_b)/2 * (2/R) * dir_a = (u_a - u_b)/R * dir_a automatically cancels u(x) EXACTLY!
            gx_pair = ((u_a - u_b) / Rb[:, None]) * dx0[:, :half]
            gy_pair = ((u_a - u_b) / Rb[:, None]) * dy0[:, :half]
            gx_cv = np.mean(gx_pair, axis=1)
            gy_cv = np.mean(gy_pair, axis=1)
            g2_cv = gx_cv ** 2 + gy_cv ** 2
            gm_cv = np.sqrt(g2_cv)
            Le_cv = 1.0 / np.maximum(gm_cv, 1e-6)
            acc["SA25_CV_PlugIn"]["g2"].append(g2_cv)
            acc["SA25_CV_PlugIn"]["g"].append(gm_cv)
            acc["SA25_CV_PlugIn"]["Leff"].append(Le_cv)

            # 3) Spatial Smoothing of CV-WoSt gradient field (Gradient-Domain Reconstruction style)
            gx_sm = W_sp @ gx_cv
            gy_sm = W_sp @ gy_cv
            g2_sm = gx_sm ** 2 + gy_sm ** 2
            gm_sm = np.sqrt(g2_sm)
            Le_sm = 1.0 / np.maximum(gm_sm, 1e-6)
            acc["Spatial_Smooth_CV"]["g2"].append(g2_sm)
            acc["Spatial_Smooth_CV"]["g"].append(gm_sm)
            acc["Spatial_Smooth_CV"]["Leff"].append(Le_sm)

            # 4) 2-Way Split-Sample CV-WoSt (unbiased for ||g||^2, higher variance)
            q1 = half // 2
            gx1, gy1 = np.mean(gx_pair[:, :q1], axis=1), np.mean(gy_pair[:, :q1], axis=1)
            gx2, gy2 = np.mean(gx_pair[:, q1:], axis=1), np.mean(gy_pair[:, q1:], axis=1)
            g2_sp = gx1 * gx2 + gy1 * gy2
            gm_sp = np.sqrt(np.maximum(g2_sp, 1e-12))
            Le_sp = 1.0 / np.maximum(gm_sp, 1e-6)
            acc["Split2_CV"]["g2"].append(g2_sp)
            acc["Split2_CV"]["g"].append(gm_sp)
            acc["Split2_CV"]["Leff"].append(Le_sp)

            # 5) Proposed Zero-Extra-Walk O(1)-Memory U-Statistic + Tangential-Variance Taylor Debiasing!
            # Uses ONLY scalar moments of the exact same `half` independent antithetic pairs!
            K = half
            mean_g2_i = np.mean(gx_pair ** 2 + gy_pair ** 2, axis=1)
            # Exact U-statistic for ||g||^2: Q_U = (K/(K-1)) * ||g_bar||^2 - (1/(K-1)) * mean(||g_i||^2)
            g2_u = (K / (K - 1.0)) * g2_cv - (1.0 / (K - 1.0)) * mean_g2_i
            # Variance of mean vector: V_tot = (mean_g2_i - g2_cv) / (K - 1)
            # Sample covariance of mean vector (2x2 -> O(1) 3 floats!):
            v_xx = np.var(gx_pair, axis=1, ddof=1) / K
            v_yy = np.var(gy_pair, axis=1, ddof=1) / K
            v_xy = np.mean((gx_pair - gx_cv[:, None]) * (gy_pair - gy_cv[:, None]), axis=1) / (K - 1.0)
            g_norm2 = np.maximum(g2_cv, 1e-12)
            g_norm = np.sqrt(g_norm2)
            nx, ny = gx_cv / g_norm, gy_cv / g_norm
            # Radial variance (along g_hat) and tangential variance (perp to g_hat)
            v_rad = nx * nx * v_xx + 2.0 * nx * ny * v_xy + ny * ny * v_yy
            v_tan = np.maximum((v_xx + v_yy) - v_rad, 0.0)
            # 2nd-order Taylor debiasing with safe SNR clamp (0.5 max correction):
            #   E[||g_hat||] ≈ ||g|| + v_tan / (2 ||g||)  => ||g||_deb = ||g_hat|| - v_tan / (2 ||g_hat||)
            #   E[1/||g_hat||] ≈ 1/||g|| + (2*v_rad - v_tan) / (2 ||g||^3)
            corr_g = np.minimum(0.5 * v_tan / g_norm2, 0.45)
            gm_deb = g_norm * (1.0 - corr_g)
            # For L_eff = 1/||g||: exact Hessian of f(g) = ||g||^-1 is (3 g g^T / ||g||^5 - I / ||g||^3)
            # => 0.5 * tr(H * Cov) = (2*v_rad - v_tan) / (2 ||g||^3) = (2*v_rad - v_tan) / (2 g_norm2) * (1/g_norm)
            corr_L = np.clip((2.0 * v_rad - v_tan) / (2.0 * g_norm2), -0.45, 0.45)
            Le_deb = (1.0 / g_norm) * (1.0 - corr_L)

            acc["Proposed_Debiased_CV"]["g2"].append(g2_u)
            acc["Proposed_Debiased_CV"]["g"].append(gm_deb)
            acc["Proposed_Debiased_CV"]["Leff"].append(Le_deb)

        print(f"\n--- Walk Budget N = {N} walks/pt ({n_seeds} seeds, 45 curved-annulus pts) ---")
        res_N = {}
        for mname, d in acc.items():
            G2 = np.array(d["g2"])   # [seeds, M]
            GM = np.array(d["g"])
            LE = np.array(d["Leff"])
            # Pointwise relative bias (%) & RMSE (%) averaged over all M points (and near-boundary subset)
            g2_bias = float(np.mean((np.mean(G2, axis=0) - g2_true) / g2_true) * 100.0)
            g2_rmse = float(np.sqrt(np.mean(((G2 - g2_true[None, :]) / g2_true[None, :]) ** 2)) * 100.0)
            gm_bias = float(np.mean((np.mean(GM, axis=0) - gmag_true) / gmag_true) * 100.0)
            gm_rmse = float(np.sqrt(np.mean(((GM - gmag_true[None, :]) / gmag_true[None, :]) ** 2)) * 100.0)
            le_bias = float(np.mean((np.mean(LE, axis=0) - Leff_true) / Leff_true) * 100.0)
            le_rmse = float(np.sqrt(np.mean(((LE - Leff_true[None, :]) / Leff_true[None, :]) ** 2)) * 100.0)
            # Near-boundary (r <= 0.40) bias
            gm_bias_near = float(np.mean((np.mean(GM[:, near_mask], axis=0) - gmag_true[near_mask]) / gmag_true[near_mask]) * 100.0)
            res_N[mname] = {
                "g2_bias_pct": g2_bias, "g2_rmse_pct": g2_rmse,
                "g_bias_pct": gm_bias, "g_rmse_pct": gm_rmse, "g_bias_near_pct": gm_bias_near,
                "Leff_bias_pct": le_bias, "Leff_rmse_pct": le_rmse,
            }
            print(f"  {mname:22s} | ||g||^2 bias={g2_bias:+6.2f}% (RMSE={g2_rmse:6.1f}%) | "
                  f"||g|| bias={gm_bias:+6.2f}% (near={gm_bias_near:+6.2f}%, RMSE={gm_rmse:5.1f}%) | "
                  f"L_eff bias={le_bias:+6.2f}% (RMSE={le_rmse:5.1f}%)")
        results[str(N)] = res_N

    with (OUTDIR / "expC3_curved_neumann_wost_baselines.json").open("w") as f:
        json.dump(results, f, indent=2)

    # Plot 3-panel comparison across N = 32..256!
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    Ns = np.array(N_list)
    styles = [
        ("Naive_WoSt", "Naive WoSt (Sawhney 23)", "#9ca3af", "--o"),
        ("SA25_CV_PlugIn", "SA25 CV-WoSt Plug-In", "#dc2626", "-s"),
        ("Spatial_Smooth_CV", "Spatial Smooth (GD-style)", "#d97706", "-.^"),
        ("Split2_CV", "2-Way Split CV-WoSt", "#2563eb", ":d"),
        ("Proposed_Debiased_CV", "Proposed O(1) Debiased CV", "#16a34a", "-o"),
    ]
    for k, lbl, col, fmt in styles:
        axes[0].plot(Ns, [abs(results[str(n)][k]["g2_bias_pct"]) for n in N_list], fmt, color=col, lw=2, label=lbl)
        axes[1].plot(Ns, [abs(results[str(n)][k]["g_bias_pct"]) for n in N_list], fmt, color=col, lw=2, label=lbl)
        axes[2].plot(Ns, [results[str(n)][k]["g2_rmse_pct"] for n in N_list], fmt, color=col, lw=2, label=lbl)
    axes[0].set_xscale("log", base=2); axes[0].set_yscale("log"); axes[0].set_title("Curved Neumann WoSt: ||∇u||² |Bias| (%)"); axes[0].set_xlabel("Walks N"); axes[0].set_ylabel("Absolute Relative Bias (%)"); axes[0].grid(alpha=0.3); axes[0].legend(fontsize=8)
    axes[1].set_xscale("log", base=2); axes[1].set_yscale("log"); axes[1].set_title("Curved Neumann WoSt: ||∇u|| |Bias| (%)"); axes[1].set_xlabel("Walks N"); axes[1].set_ylabel("Absolute Relative Bias (%)"); axes[1].grid(alpha=0.3)
    axes[2].set_xscale("log", base=2); axes[2].set_yscale("log"); axes[2].set_title("Curved Neumann WoSt: ||∇u||² Rel-RMSE (%)"); axes[2].set_xlabel("Walks N"); axes[2].set_ylabel("Relative RMSE (%)"); axes[2].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTDIR / "expC3_curved_neumann_wost_baselines.png", dpi=160)
    plt.close()
    print(f"\nSaved Direction C Exp C3 plot to {OUTDIR / 'expC3_curved_neumann_wost_baselines.png'}")


if __name__ == "__main__":
    run_benchmark()
