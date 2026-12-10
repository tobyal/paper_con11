"""
Experiment 07: Generalization Beyond Tubes — Harmonic-Potential Streamtube Projection
on Arbitrary Electrode Geometry (Nixie Tube Digit Cathode) + Similarity Law Verification.

Demonstrates our unified 3-stage pipeline on a non-tubular 2D/3D electrode geometry:
  Stage 1: Solve linear electrostatic Laplace equation nabla^2 Phi_0 = 0
           (Phi_0 = 0 on arbitrary metal cathode digit "3", Phi_0 = 1 on outer anode ring/cage).
           Extract intrinsic streamtube coordinate s(Phi_0) and exact harmonic
           cross-sectional area A(s) = dV / ds directly from level sets of Phi_0!
  Stage 2: Solve Quasi-1D Variable-Area Fluid-Poisson-LMEA via Coupled Newton-PTC
           using A(s) and physical gas parameters (Neon, pressure p in [1.0, 2.5, 5.0] Torr).
  Stage 3: Map steady-state (n_e(s), eps_bar(s)) back onto the 2D/3D domain via Phi_0(x),
           modulating by local field concentration ||grad Phi_0|| / <||grad Phi_0||>_psi
           (since current density j ~ ||grad Phi_0|| along harmonic flux tubes!).

Physical Verification:
  - Does the glowing sheath conformally wrap around the curved digit "3" with a visible
    Crookes Dark Space separating the metal digit from the bright Negative Glow?
  - Does the cathode sheath thickness d_c obey the gas-discharge similarity law p * d_c ~ const
    as pressure p varies by 5x (1.0 -> 2.5 -> 5.0 Torr)?
  - Does our Nixie glow exhibit the iconic warm neon-orange core + violet cathode-glow edge?
"""
import json
import math
import time
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys
sys.path.insert(0, "/mnt/sda/ubuntu/lkx/papers/paper_con11/experiments")
from exp06_coupled_newton_validation import solve_q1d_newton_ptc, compute_spectral_rgb

WORKDIR = Path("/mnt/sda/ubuntu/lkx/papers/paper_con11")
OUTDIR = WORKDIR / "results/exp07_harmonic_nixie"
OUTDIR.mkdir(parents=True, exist_ok=True)


def make_nixie_digit_mask(Nx=160, Ny=160, L_box=0.04):
    """
    Create a 2D cross-section of a Nixie tube (4 cm x 4 cm):
      - Cathode: metallic digit '3' (or curved filament) in the center (Phi_0 = 0)
      - Anode: circular wire-mesh cage at radius R_anode = 1.75 cm (Phi_0 = 1)
    Returns (X, Y, cathode_mask, anode_mask, domain_mask)
    """
    x = np.linspace(-0.5 * L_box, 0.5 * L_box, Nx)
    y = np.linspace(-0.5 * L_box, 0.5 * L_box, Ny)
    X, Y = np.meshgrid(x, y, indexing="ij")
    R = np.sqrt(X ** 2 + Y ** 2)

    # Anode cage: outer boundary R >= 0.0175 m
    anode = R >= 0.0175

    # Cathode: stylized digit "3" built from two C-arcs (wire thickness = 0.8 mm)
    wire_r = 0.0008
    # Upper arc centered at (0.0, +0.0042), radius 0.0042, angle from -100 deg to +155 deg
    dx1, dy1 = X - 0.0, Y - 0.0042
    r1 = np.sqrt(dx1 ** 2 + dy1 ** 2)
    ang1 = np.degrees(np.arctan2(dy1, dx1))
    arc1 = (np.abs(r1 - 0.0042) <= wire_r) & (ang1 >= -100.0) & (ang1 <= 155.0)

    # Lower arc centered at (0.0, -0.0042), radius 0.0045, angle from -155 deg to +100 deg
    dx2, dy2 = X - 0.0, Y + 0.0042
    r2 = np.sqrt(dx2 ** 2 + dy2 ** 2)
    ang2 = np.degrees(np.arctan2(dy2, dx2))
    arc2 = (np.abs(r2 - 0.0045) <= wire_r) & (ang2 >= -155.0) & (ang2 <= 100.0)

    cathode = (arc1 | arc2) & (~anode)
    return X, Y, cathode, anode


def solve_harmonic_potential_2d(cathode, anode, L_box=0.04):
    """Solve linear Laplace equation nabla^2 Phi_0 = 0 in milliseconds via sparse LU."""
    t0 = time.perf_counter()
    Nx, Ny = cathode.shape
    dx = L_box / (Nx - 1)
    N = Nx * Ny
    idx = np.arange(N).reshape(Nx, Ny)

    fixed = cathode | anode
    free = ~fixed

    rows, cols, vals = [], [], []
    rhs = np.zeros(N, dtype=np.float64)

    # Fixed Dirichlet nodes
    f_idx = idx[fixed]
    rows.append(f_idx)
    cols.append(f_idx)
    vals.append(np.ones(len(f_idx)))
    rhs[idx[anode]] = 1.0
    rhs[idx[cathode]] = 0.0

    # Free interior nodes: 5-point Laplacian
    fi, fj = np.where(free)
    c_id = idx[fi, fj]
    rows.append(c_id)
    cols.append(c_id)
    vals.append(np.full(len(c_id), -4.0))
    for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        ni = np.clip(fi + di, 0, Nx - 1)
        nj = np.clip(fj + dj, 0, Ny - 1)
        rows.append(c_id)
        cols.append(idx[ni, nj])
        vals.append(np.ones(len(c_id)))

    M = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N, N)).tocsc()
    phi0 = spsolve(M, rhs).reshape(Nx, Ny)
    elapsed = time.perf_counter() - t0

    # Compute gradient magnitude ||grad Phi_0||
    gx, gy = np.gradient(phi0, dx, dx)
    grad_mag = np.sqrt(gx ** 2 + gy ** 2)
    return phi0, grad_mag, elapsed


def extract_harmonic_streamtube(phi0, grad_mag, cathode, anode, L_box=0.04, N_bins=80, depth_z=0.01):
    """
    Extract exact 1D harmonic streamtube coordinate s(psi) and effective cross-sectional area A(s)
    directly from the level sets of Phi_0 in (0, 1)!
      Between psi_k and psi_{k+1}:
        - Volume in shell: dV_k = (num_pixels * dx^2) * depth_z
        - Harmonic mean field magnitude: g_k = mean(||grad Phi_0||) in shell
        - Effective physical arc-length step: ds_k = dpsi / g_k
        - Effective cross-sectional area: A_k = dV_k / ds_k  (and R_eff = sqrt(A_k / pi))
    """
    Nx, Ny = phi0.shape
    dx = L_box / (Nx - 1)
    free = (~cathode) & (~anode)
    p_vals = phi0[free]
    g_vals = np.maximum(grad_mag[free], 1e-6)

    psi_edges = np.linspace(0.0, 1.0, N_bins + 1)
    psi_c = 0.5 * (psi_edges[:-1] + psi_edges[1:])
    dpsi = psi_edges[1] - psi_edges[0]

    ds_arr = np.zeros(N_bins)
    A_arr = np.zeros(N_bins)
    g_mean = np.zeros(N_bins)

    for k in range(N_bins):
        mask_k = (p_vals >= psi_edges[k]) & (p_vals < psi_edges[k + 1])
        if np.sum(mask_k) < 3:
            # Interpolate smoothly if a thin bin is sparse
            g_k = g_mean[k - 1] if k > 0 else float(np.percentile(g_vals, 90))
            dV_k = 3.0 * (dx ** 2) * depth_z
        else:
            g_k = float(np.mean(g_vals[mask_k]))
            dV_k = float(np.sum(mask_k)) * (dx ** 2) * depth_z
        g_mean[k] = g_k
        ds_arr[k] = dpsi / g_k
        A_arr[k] = dV_k / max(ds_arr[k], 1e-12)

    s_edges = np.concatenate([[0.0], np.cumsum(ds_arr)])
    s_c = 0.5 * (s_edges[:-1] + s_edges[1:])
    L_eff = float(s_edges[-1])
    R_eff = np.sqrt(np.maximum(A_arr, 1e-9) / math.pi)
    # Smooth R_eff lightly to avoid pixel-staircase jitter
    kernel = np.array([0.15, 0.2, 0.3, 0.2, 0.15])
    R_smooth = np.convolve(np.pad(R_eff, 2, mode="edge"), kernel, mode="valid")
    return psi_c, s_c, L_eff, R_smooth, g_mean


def main():
    print("=== EXP 07: HARMONIC-FIELD STREAMTUBE PROJECTION ON NIXIE DIGIT '3' ===")
    X, Y, cathode, anode = make_nixie_digit_mask(Nx=180, Ny=180, L_box=0.04)
    phi0, grad_mag, t_lap = solve_harmonic_potential_2d(cathode, anode, L_box=0.04)
    print(f"Stage 1 (2D Laplace 180x180): {t_lap*1e3:.1f} ms")

    psi_c, s_c, L_eff, R_eff, g_mean = extract_harmonic_streamtube(phi0, grad_mag, cathode, anode, L_box=0.04, N_bins=80)
    print(f"  Extracted harmonic streamtube: L_eff={L_eff*100:.2f} cm, R_eff min={R_eff.min()*100:.2f} cm -> max={R_eff.max()*100:.2f} cm")

    # Build interpolator R_fn(s) for our Newton-PTC Q1D solver!
    def R_fn_nixie(s_query):
        return np.interp(s_query, s_c, R_eff)

    # Sweep Neon gas pressure p = 1.0, 2.5, 5.0 Torr to verify physical similarity law (p * d_c ~ const)!
    pressures = [1.0, 2.5, 5.0]
    results = {}
    renders = {}

    for p_torr in pressures:
        sol = solve_q1d_newton_ptc(
            gas_name="Neon",
            L=L_eff,
            p_torr=p_torr,
            V_supply=580.0,
            R_ballast_ohm=8.0e4,
            R_fn=R_fn_nixie,
            Nz=80,
            use_variable_area=True,
            max_iters=90,
        )
        # Measure cathode fall / negative glow peak distance d_peak from cathode along s
        rgb_1d = compute_spectral_rgb("Neon", sol["ne"], sol["eps_bar"])
        lum_1d = rgb_1d.sum(axis=1)
        i_ng = int(np.argmax(lum_1d[:40]))
        d_ng_mm = float(sol["z"][i_ng] * 1e3)
        p_times_d = p_torr * d_ng_mm

        print(f"  Neon p={p_torr:3.1f} Torr: conv={sol['converged']} ({sol['iters']} iters, {sol['elapsed_s']*1e3:.0f} ms) | "
              f"V={sol['V_gap']:.1f}V, I={sol['I_mA']:.2f}mA, d_NG={d_ng_mm:.2f}mm, p*d_NG={p_times_d:.2f} Torr*mm")

        # Stage 3: Map solved 1D fields back onto the 2D Nixie plane via Phi_0(x)!
        # Map pixel phi0 -> streamtube coordinate s(phi0) -> (ne, eps_bar)
        s_map = np.interp(phi0, np.concatenate([[0.0], psi_c, [1.0]]), np.concatenate([[0.0], s_c, [L_eff]]))
        ne_2d = np.interp(s_map, sol["z"], sol["ne"])
        eps_2d = np.interp(s_map, sol["z"], sol["eps_bar"])
        g_ref_2d = np.interp(phi0, np.concatenate([[0.0], psi_c, [1.0]]), np.concatenate([[g_mean[0]], g_mean, [g_mean[-1]]]))

        # Local harmonic flux-tube current weighting: current concentrates where ||grad Phi_0|| is higher!
        flux_weight = np.clip(grad_mag / np.maximum(g_ref_2d, 1e-6), 0.15, 2.5)
        ne_2d_local = ne_2d * (flux_weight ** 0.7)
        rgb_2d = compute_spectral_rgb("Neon", ne_2d_local, eps_2d)

        # Mask out cathode metal (rendered as dark metallic silhouette) and outside anode ring
        rgb_2d[cathode] = 0.0
        rgb_2d[anode] = 0.0

        # Tonemap cleanly
        nz = rgb_2d[(~cathode) & (~anode)]
        sc = float(np.percentile(nz.max(axis=1), 99.0)) + 1e-30
        x_tm = rgb_2d / sc
        tm = x_tm / (x_tm + 0.35)
        srgb = np.where(tm <= 0.0031308, 12.92 * tm, 1.055 * np.power(np.clip(tm, 0, 1), 1 / 2.4) - 0.055)
        # Draw subtle metallic highlight on cathode digit wire and faint glass bulb circle
        srgb[cathode] = np.array([0.16, 0.14, 0.14])
        renders[p_torr] = np.clip(srgb, 0, 1)

        results[f"p_{p_torr}_Torr"] = {
            "converged": sol["converged"],
            "iters": sol["iters"],
            "solve_time_ms": sol["elapsed_s"] * 1e3,
            "V_gap": sol["V_gap"],
            "I_mA": sol["I_mA"],
            "d_NG_mm": d_ng_mm,
            "p_times_d_NG_Torr_mm": p_times_d,
        }

    with (OUTDIR / "exp07_nixie_summary.json").open("w") as f:
        json.dump({"laplace_ms": t_lap * 1e3, "L_eff_cm": L_eff * 100, "pressures": results}, f, indent=2)

    # Plot 4-panel figure: Harmonic Potential Phi_0 + 3 pressures showing conformal Nixie sheath scaling!
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
    im0 = axes[0].imshow(phi0.T, origin="lower", cmap="inferno", extent=[-2, 2, -2, 2])
    axes[0].contour(X * 100, Y * 100, phi0, levels=12, colors="cyan", linewidths=0.6, alpha=0.6)
    axes[0].set_title(f"Stage 1: Laplace Potential Phi_0\n(Cathode '3' -> Anode Cage, {t_lap*1e3:.0f}ms)")
    axes[0].set_xlabel("x (cm)")
    axes[0].set_ylabel("y (cm)")

    for ax, p_torr in zip(axes[1:], pressures):
        r = results[f"p_{p_torr}_Torr"]
        ax.imshow(renders[p_torr].transpose(1, 0, 2), origin="lower", extent=[-2, 2, -2, 2])
        # Glass bulb outline
        th = np.linspace(0, 2 * math.pi, 200)
        ax.plot(1.75 * np.cos(th), 1.75 * np.sin(th), "w--", lw=0.7, alpha=0.35)
        ax.set_title(f"Neon Nixie p={p_torr:.1f} Torr ({r['solve_time_ms']:.0f}ms)\nd_NG={r['d_NG_mm']:.2f}mm (p*d={r['p_times_d_NG_Torr_mm']:.1f})")
        ax.set_xlabel("x (cm)")
        ax.set_yticks([])

    plt.tight_layout()
    plt.savefig(OUTDIR / "exp07_nixie_pressure_scaling.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved Nixie plot to", OUTDIR / "exp07_nixie_pressure_scaling.png")


if __name__ == "__main__":
    main()
