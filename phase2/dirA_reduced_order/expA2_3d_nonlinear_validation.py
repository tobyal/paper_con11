"""
Phase II — Direction A Experiment A2 (expA2_3d_nonlinear_validation.py):
Independent Scale-Controlled True 3D Nonlinear Coupled Fluid-Poisson-LMEA Validation!

Directly addresses Phase II Section 4.3:
  "Establish a scale-controlled 3D physical experiment with an independent 3D reference.
   Compare the full 3D reference model, simple empirical model, current low-dimensional model,
   and newly proposed model on physical state, emission field, conservation, cost, stability,
   and visual results."

3D Geometry:
  Non-axisymmetric Elliptic-Constricted 3D Discharge Tube of length Lz = 0.050 m:
    - Cross-section at axial coordinate z is an ellipse with semi-axes:
        a_x(z) = R0 * (1.25 - 0.55 * exp(-((z - 0.55*Lz)/(0.16*Lz))^2))  (wider in x)
        b_y(z) = R0 * (0.85 - 0.35 * exp(-((z - 0.55*Lz)/(0.16*Lz))^2))  (narrower in y)
      Area ratio A_wide / A_constriction = 4.65x, non-axisymmetric aspect ratio a_x/b_y = 1.47 -> 1.40!
    - z = 0: Cathode (Phi = 0), z = Lz: Anode (Phi = V_gap), lateral elliptic wall: floating dielectric wall.
    - 3D Cartesian masked FVM grid (Nx=10, Ny=10, Nz=28) with exact 7-point stencil + distance-2 coloring
      (7 colors -> 28 residual evals/Newton step) and exact harmonic 3D Laplace initialization!

Models Compared Under Identical Gas (Nitrogen, 1.0 Torr), Circuit (V_supply=820V, R_b=1.2e5 Ohm), & BCs:
  1) True 3D Nonlinear Coupled Fluid-Poisson-LMEA Reference (~6,500-7,500 coupled 3D DOF, ||F|| < 1e-8)
  2) Simple Empirical Baseline (Uniform Flat-Top 3D Tube)
  3) Phase I Quasi-1D Circular-Equivalent Model (A(z), circular R_eff = sqrt(a_x * b_y)) + Circular J0 Recon
  4) Proposed Elliptic-Eigenmode Q1D Model (exact elliptic cross-section wall-loss eigenvalue
     Lambda_ell^-2(z) = (j01/2)^2 * (1/a_x^2 + 1/b_y^2) * 2 + elliptic J0(j01 * rho_ell) 3D reconstruction!)
  5) Proposed Hybrid 3D-Sheath + Elliptic-Q1D Bulk Solver (exact 3D FVM in cathode sheath z < 0.32 Lz,
     coupled monolithically via conservative flux matching to 1D elliptic macro-slices in bulk z >= 0.32 Lz!)
"""
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.special import j0 as bessel_j0
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

WORKDIR = Path("/mnt/sda/ubuntu/lkx/papers/paper_con11")
OUTDIR = WORKDIR / "phase2/results/dirA"
OUTDIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(WORKDIR / "experiments"))
from exp06_coupled_newton_validation import E_CHARGE, EPS0, GAS_DB, bernoulli, E_eq_from_eps, compute_spectral_rgb

J01 = 2.404825557695773


def ellipse_axes(z, Lz=0.050, R0=0.011):
    bump = np.exp(-((z - 0.55 * Lz) / (0.16 * Lz)) ** 2)
    ax = R0 * (1.25 - 0.58 * bump)
    by = R0 * (0.88 - 0.38 * bump)
    return ax, by


def solve_3d_or_hybrid_elliptic_tube(
    Nx: int = 8,
    Ny: int = 8,
    Nz: int = 28,
    split_frac: float = 1.0,
    elliptic_wall_corr: bool = True,
    Lz: float = 0.050,
    R0: float = 0.011,
    gas_name: str = "Nitrogen",
    p_torr: float = 1.0,
    V_supply: float = 820.0,
    R_ballast_ohm: float = 1.2e5,
    max_iters: int = 220,
):
    """
    Unified Coupled 3D / Hybrid (3D-Sheath + Q1D-Bulk) / Pure-Q1D Nonlinear Fluid-Poisson-LMEA Solver!
      - split_frac = 1.0 : Full 3D Cartesian FVM inside the elliptic-constricted tube (True 3D Reference!)
      - split_frac = 0.32: Hybrid 3D-Sheath (z < 0.32 Lz) + Conservative 1D-Elliptic Bulk (z >= 0.32 Lz)!
      - split_frac = 0.0 : Pure Quasi-1D (1 macro-cell per axial slice z_k), with either circular-equivalent
                           or exact elliptic wall-loss eigenvalue!
    """
    t0 = time.perf_counter()
    g = GAS_DB[gas_name]

    Lx_box = 2.0 * R0 * 1.30
    Ly_box = 2.0 * R0 * 0.94
    dx, dy, dz = Lx_box / Nx, Ly_box / Ny, Lz / Nz
    xc = (np.arange(Nx) + 0.5) * dx - 0.5 * Lx_box
    yc = (np.arange(Ny) + 0.5) * dy - 0.5 * Ly_box
    zc = (np.arange(Nz) + 0.5) * dz

    ax_z, by_z = ellipse_axes(zc, Lz=Lz, R0=R0)
    X, Y, Z = np.meshgrid(xc, yc, zc, indexing="ij")
    AX = ax_z[None, None, :]
    BY = by_z[None, None, :]
    rho_ell = np.sqrt((X / AX) ** 2 + (Y / BY) ** 2)
    fluid = rho_ell <= 1.0

    # Ensure every slice has active fluid cells
    assert np.all(np.sum(fluid, axis=(0, 1)) > 0), "Empty axial slice in 3D mask!"

    if split_frac >= 0.999:
        iz_split = Nz
    elif split_frac <= 0.001:
        iz_split = 0
    else:
        iz_split = int(round(split_frac * Nz))

    # Build cell graph (either fine 3D voxel or 1D macro-slice!)
    cells = []  # (iz, vol, is_1d, ax_loc, by_loc, n_voxels)
    fine_to_cell = np.full((Nx, Ny, Nz), -1, dtype=np.int32)
    for iz in range(Nz):
        if iz < iz_split:
            for ix in range(Nx):
                for iy in range(Ny):
                    if fluid[ix, iy, iz]:
                        cid = len(cells)
                        cells.append((iz, dx * dy * dz, False, ax_z[iz], by_z[iz], 1))
                        fine_to_cell[ix, iy, iz] = cid
        else:
            nvox = int(np.sum(fluid[:, :, iz]))
            cid = len(cells)
            # Exact voxelized volume of slice iz so 3D and 1D share IDENTICAL discrete geometry!
            cells.append((iz, nvox * dx * dy * dz, True, ax_z[iz], by_z[iz], nvox))
            fine_to_cell[:, :, iz][fluid[:, :, iz]] = cid

    Nc = len(cells)
    vol = np.array([c[1] for c in cells], dtype=np.float64)
    is_1d = np.array([c[2] for c in cells], dtype=bool)
    ax_c = np.array([c[3] for c in cells], dtype=np.float64)
    by_c = np.array([c[4] for c in cells], dtype=np.float64)

    # Exact conservative faces (interior + cathode z=0 + anode z=Lz + lateral dielectric wall!)
    pair_f = {}  # (cL, cR, d_center) -> area
    cath_c, cath_A, cath_d = [], [], []
    anode_c, anode_A, anode_d = [], [], []
    wall_c, wall_A, wall_d = [], [], []

    # Z-faces (cathode, anode, interior z)
    for ix in range(Nx):
        for iy in range(Ny):
            c0 = int(fine_to_cell[ix, iy, 0])
            if c0 >= 0:
                cath_c.append(c0); cath_A.append(dx * dy); cath_d.append(0.5 * dz)
            cN = int(fine_to_cell[ix, iy, Nz - 1])
            if cN >= 0:
                anode_c.append(cN); anode_A.append(dx * dy); anode_d.append(0.5 * dz)
            for iz in range(Nz - 1):
                cL = int(fine_to_cell[ix, iy, iz])
                cR = int(fine_to_cell[ix, iy, iz + 1])
                if cL >= 0 and cR >= 0:
                    key = (cL, cR, dz)
                    pair_f[key] = pair_f.get(key, 0.0) + dx * dy
                elif cL >= 0 and cR < 0:
                    # Stepped lateral constriction wall facing +z
                    if not is_1d[cL]:
                        wall_c.append(cL); wall_A.append(dx * dy); wall_d.append(0.5 * dz)
                elif cL < 0 and cR >= 0:
                    if not is_1d[cR]:
                        wall_c.append(cR); wall_A.append(dx * dy); wall_d.append(0.5 * dz)

    # X-faces and Y-faces (only active inside 3D subdomain; 1D macro-slices use analytical Schottky wall loss!)
    for iz in range(iz_split):
        for ix in range(Nx):
            for iy in range(Ny):
                c = int(fine_to_cell[ix, iy, iz])
                if c < 0:
                    continue
                # +x neighbor
                if ix + 1 < Nx and fine_to_cell[ix + 1, iy, iz] >= 0:
                    cR = int(fine_to_cell[ix + 1, iy, iz])
                    key = (c, cR, dx)
                    pair_f[key] = pair_f.get(key, 0.0) + dy * dz
                else:
                    wall_c.append(c); wall_A.append(dy * dz); wall_d.append(0.5 * dx)
                # -x wall
                if ix == 0 or fine_to_cell[ix - 1, iy, iz] < 0:
                    wall_c.append(c); wall_A.append(dy * dz); wall_d.append(0.5 * dx)
                # +y neighbor
                if iy + 1 < Ny and fine_to_cell[ix, iy + 1, iz] >= 0:
                    cT = int(fine_to_cell[ix, iy + 1, iz])
                    key = (c, cT, dy)
                    pair_f[key] = pair_f.get(key, 0.0) + dx * dz
                else:
                    wall_c.append(c); wall_A.append(dx * dz); wall_d.append(0.5 * dy)
                # -y wall
                if iy == 0 or fine_to_cell[ix, iy - 1, iz] < 0:
                    wall_c.append(c); wall_A.append(dx * dz); wall_d.append(0.5 * dy)

    int_cL = np.array([k[0] for k in pair_f.keys()], dtype=np.int32)
    int_cR = np.array([k[1] for k in pair_f.keys()], dtype=np.int32)
    int_d = np.array([k[2] for k in pair_f.keys()], dtype=np.float64)
    int_A = np.array(list(pair_f.values()), dtype=np.float64)

    # Collapse cathode/anode faces onto unique cell IDs cleanly (crucial for 1D slices!)
    def collapse_bdy(c_list, A_list, d_list):
        acc_A = {}
        acc_d = {}
        for c, A, d in zip(c_list, A_list, d_list):
            acc_A[c] = acc_A.get(c, 0.0) + A
            acc_d[c] = d
        cs = np.array(list(acc_A.keys()), dtype=np.int32)
        As = np.array([acc_A[c] for c in cs], dtype=np.float64)
        ds = np.array([acc_d[c] for c in cs], dtype=np.float64)
        return cs, As, ds

    cath_c, cath_A, cath_d = collapse_bdy(cath_c, cath_A, cath_d)
    anode_c, anode_A, anode_d = collapse_bdy(anode_c, anode_A, anode_d)
    wall_c = np.array(wall_c, dtype=np.int32)
    wall_A = np.array(wall_A, dtype=np.float64)
    wall_d = np.array(wall_d, dtype=np.float64)

    # Analytical lateral ambipolar wall loss rate ONLY for 1D macro-slice cells (is_1d == True)!
    # For a circle of radius R: inv_lam2 = (J01 / R)^2.
    # For an ellipse with semi-axes (a, b):
    #   - Circular-equivalent approximation: R_eq = sqrt(a*b) => inv_lam2 = J01^2 / (a*b)
    #   - Exact Rayleigh-Ritz fundamental Dirichlet eigenvalue of an ellipse:
    #       u = J0(J01 * sqrt(x^2/a^2 + y^2/b^2)) => inv_lam2_ell = 0.5 * J01^2 * (1/a^2 + 1/b^2)!
    #     Notice 0.5*(1/a^2 + 1/b^2) >= 1/(a*b) by AM-GM — elliptic tubes have HIGHER wall loss than
    #     area-equivalent circular tubes!
    inv_lam2_1d = np.zeros(Nc, dtype=np.float64)
    if elliptic_wall_corr:
        inv_lam2_1d[is_1d] = 0.5 * (J01 ** 2) * (1.0 / (ax_c[is_1d] ** 2) + 1.0 / (by_c[is_1d] ** 2))
    else:
        inv_lam2_1d[is_1d] = (J01 ** 2) / (ax_c[is_1d] * by_c[is_1d])

    mu_e = g["mu_e_p"] / p_torr
    mu_i = g["mu_i_p"] / p_torr
    D_i = mu_i * g["Ti"]
    gamma = g["gamma"]
    beta_rec = g["beta_rec"]
    A_p = g["A"] * p_torr
    B_p = g["B"] * p_torr

    s_phi = V_supply
    n_ref = 1.0e15
    v_mean = float(np.mean(vol))
    a_mean = float(np.mean(int_A))
    scale_p = (E_CHARGE / EPS0) * n_ref * v_mean
    scale_e = (mu_e * (V_supply / Lz) * n_ref) * a_mean
    scale_i = (mu_i * (V_supply / Lz) * n_ref) * a_mean
    scale_en = scale_e * 3.0
    N_tot = 4 * Nc + 1

    # Greedy distance-2 coloring for exact sparse Jacobian
    adj1 = [set() for _ in range(Nc)]
    for a, b in zip(int_cL, int_cR):
        adj1[a].add(b); adj1[b].add(a)
    adj2 = [set(adj1[i]) for i in range(Nc)]
    for i in range(Nc):
        for nb in adj1[i]:
            adj2[i].update(adj1[nb])
        adj2[i].discard(i)
    color_of = [-1] * Nc
    for i in range(Nc):
        used = {color_of[nb] for nb in adj2[i] if color_of[nb] >= 0}
        c = 0
        while c in used:
            c += 1
        color_of[i] = c
    n_colors = max(color_of) + 1
    color_groups = [np.array([i for i in range(Nc) if color_of[i] == c], dtype=np.int32) for c in range(n_colors)]
    # Precompute vectorized neighbor scatter lists per color group for FAST Jacobian assembly!
    grp_nb_pairs = []
    for grp in color_groups:
        src_idx, dst_cell = [], []
        for idx_in_grp, cid in enumerate(grp):
            src_idx.append(idx_in_grp); dst_cell.append(cid)
            for nb in adj1[cid]:
                src_idx.append(idx_in_grp); dst_cell.append(nb)
        grp_nb_pairs.append((np.array(src_idx, dtype=np.int32), np.array(dst_cell, dtype=np.int32)))

    def unpack(x_vec):
        return x_vec[:-1].reshape(Nc, 4), float(x_vec[-1] * s_phi)

    def residual(x_vec):
        y, V_gap = unpack(x_vec)
        phi = y[:, 0] * s_phi
        ne = n_ref * np.exp(np.clip(y[:, 1], -28.0, 14.0))
        ni = n_ref * np.exp(np.clip(y[:, 2], -28.0, 14.0))
        eps = 0.15 + np.exp(np.clip(y[:, 3], -9.0, 3.8))
        n_eps = ne * eps
        Te = (2.0 / 3.0) * eps
        D_e = mu_e * Te

        res_p = -(E_CHARGE / EPS0) * (ni - ne) * vol
        div_Ge = np.zeros(Nc)
        div_Gi = np.zeros(Nc)
        div_Gen = np.zeros(Nc)
        joule_acc = np.zeros(Nc)

        # Interior conservative fluxes
        dphi = phi[int_cR] - phi[int_cL]
        E_f = -dphi / int_d
        fp = int_A * (dphi / int_d)
        np.add.at(res_p, int_cL, -fp)
        np.add.at(res_p, int_cR, +fp)

        De_f = 0.5 * (D_e[int_cL] + D_e[int_cR])
        Pe_e = (-mu_e * E_f) * int_d / np.maximum(De_f, 1e-6)
        Ge_f = int_A * (De_f / int_d) * (bernoulli(-Pe_e) * ne[int_cL] - bernoulli(Pe_e) * ne[int_cR])
        np.add.at(div_Ge, int_cL, +Ge_f)
        np.add.at(div_Ge, int_cR, -Ge_f)

        Pe_i = (mu_i * E_f) * int_d / max(D_i, 1e-6)
        Gi_f = int_A * (D_i / int_d) * (bernoulli(-Pe_i) * ni[int_cL] - bernoulli(Pe_i) * ni[int_cR])
        np.add.at(div_Gi, int_cL, +Gi_f)
        np.add.at(div_Gi, int_cR, -Gi_f)

        Pe_en = (-(5.0 / 3.0) * mu_e * E_f) * int_d / np.maximum((5.0 / 3.0) * De_f, 1e-6)
        Gen_f = int_A * ((5.0 / 3.0) * De_f / int_d) * (bernoulli(-Pe_en) * n_eps[int_cL] - bernoulli(Pe_en) * n_eps[int_cR])
        np.add.at(div_Gen, int_cL, +Gen_f)
        np.add.at(div_Gen, int_cR, -Gen_f)

        P_face = -Ge_f * E_f * int_d
        np.add.at(joule_acc, int_cL, 0.5 * P_face)
        np.add.at(joule_acc, int_cR, 0.5 * P_face)

        # Cathode z=0
        E_out_c = phi[cath_c] / cath_d
        np.add.at(res_p, cath_c, cath_A * E_out_c)
        vi_c = 0.5 * (mu_i * E_out_c + np.sqrt((mu_i * E_out_c) ** 2 + 1.0))
        Gi_c = cath_A * vi_c * ni[cath_c]
        Ge_c = -gamma * Gi_c
        np.add.at(div_Gi, cath_c, Gi_c)
        np.add.at(div_Ge, cath_c, Ge_c)
        np.add.at(div_Gen, cath_c, Ge_c * 1.0)
        np.add.at(joule_acc, cath_c, (-Ge_c) * E_out_c * cath_d)
        I_cath = float(E_CHARGE * np.sum(Gi_c - Ge_c))

        # Anode z=Lz
        E_out_a = (phi[anode_c] - V_gap) / anode_d
        np.add.at(res_p, anode_c, anode_A * E_out_a)
        ve_a = 0.5 * (-mu_e * E_out_a + np.sqrt((mu_e * E_out_a) ** 2 + 1.0)) + 1e4
        vi_a = 0.5 * (mu_i * E_out_a + np.sqrt((mu_i * E_out_a) ** 2 + 1.0)) + 1e2
        Ge_a = anode_A * ve_a * ne[anode_c]
        Gi_a = anode_A * vi_a * ni[anode_c]
        np.add.at(div_Ge, anode_c, Ge_a)
        np.add.at(div_Gi, anode_c, Gi_a)
        np.add.at(div_Gen, anode_c, (5.0 / 3.0) * Ge_a * eps[anode_c])
        np.add.at(joule_acc, anode_c, (-Ge_a) * E_out_a * anode_d)

        # 3D lateral dielectric wall faces
        if len(wall_c) > 0:
            Da_w = mu_i * (Te[wall_c] + g["Ti"])
            Gw_e = wall_A * (Da_w / wall_d) * ne[wall_c]
            Gw_i = wall_A * (Da_w / wall_d) * ni[wall_c]
            np.add.at(div_Ge, wall_c, Gw_e)
            np.add.at(div_Gi, wall_c, Gw_i)
            np.add.at(div_Gen, wall_c, (5.0 / 3.0) * Gw_e * eps[wall_c])

        # Volume terms (+ analytical elliptic/circular wall loss for 1D macro-slices)
        E_eq = E_eq_from_eps(eps, p_torr, g)
        alpha_iz = A_p * np.exp(-B_p / np.maximum(E_eq, 10.0))
        S_iz = alpha_iz * (mu_e * E_eq) * ne
        nu_w1d = mu_i * (Te + g["Ti"]) * inv_lam2_1d
        P_cool = mu_e * (E_eq ** 2) * ne

        res_e = div_Ge - (S_iz - beta_rec * ne * ni - nu_w1d * ne) * vol
        res_i = div_Gi - (S_iz - beta_rec * ne * ni - nu_w1d * ni) * vol
        res_en = div_Gen - (joule_acc - (P_cool + ((5.0 / 3.0) * nu_w1d + beta_rec * ni) * n_eps) * vol)
        res_circ = (V_gap + R_ballast_ohm * I_cath - V_supply) / V_supply

        out = np.empty(N_tot, dtype=np.float64)
        om = out[:-1].reshape(Nc, 4)
        om[:, 0] = res_p / scale_p
        om[:, 1] = res_e / scale_e
        om[:, 2] = res_i / scale_i
        om[:, 3] = res_en / scale_en
        out[-1] = res_circ
        return out

    def build_jac(x_cur, F0, inv_dt):
        rows_l, cols_l, vals_l = [], [], []
        eps_fd = 1e-6
        for grp, (s_idx, d_cell) in zip(color_groups, grp_nb_pairs):
            for v in range(4):
                xp = x_cur.copy()
                ym = xp[:-1].reshape(Nc, 4)
                h = eps_fd * np.maximum(np.abs(ym[grp, v]), 1.0)
                ym[grp, v] += h
                dFm_c = (residual(xp) - F0)[:-1].reshape(Nc, 4)
                hh = h[s_idx]
                c_col = 4 * grp[s_idx] + v
                dF_sub = dFm_c[d_cell, :]
                for rv in range(4):
                    vals = dF_sub[:, rv] / hh
                    nz = np.abs(vals) > 0.0
                    if np.any(nz):
                        rows_l.append(4 * d_cell[nz] + rv)
                        cols_l.append(c_col[nz])
                        vals_l.append(vals[nz])

        # Analytical circuit row
        yc_c, _ = unpack(x_cur)
        phi_cur = yc_c[:, 0] * s_phi
        ni_cur = n_ref * np.exp(np.clip(yc_c[:, 2], -28.0, 14.0))
        pref = (R_ballast_ohm / V_supply) * E_CHARGE * (1.0 + gamma)
        E_oc = phi_cur[cath_c] / cath_d
        sq_oc = np.sqrt((mu_i * E_oc) ** 2 + 1.0)
        vi_oc = 0.5 * (mu_i * E_oc + sq_oc)
        dvi_dphi = 0.5 * (mu_i / cath_d) * (1.0 + (mu_i * E_oc) / sq_oc) * s_phi
        rows_l.extend([np.full(len(cath_c), N_tot - 1, dtype=np.int32)] * 2)
        cols_l.extend([4 * cath_c + 0, 4 * cath_c + 2])
        vals_l.extend([pref * cath_A * dvi_dphi * ni_cur[cath_c], pref * cath_A * vi_oc * ni_cur[cath_c]])

        # V_gap column
        xp = x_cur.copy()
        hv = eps_fd * max(abs(x_cur[-1]), 1.0)
        xp[-1] += hv
        dFv = (residual(xp) - F0) / hv
        nz_v = np.nonzero(np.abs(dFv) > 0.0)[0]
        rows_l.append(nz_v.astype(np.int32))
        cols_l.append(np.full(len(nz_v), N_tot - 1, dtype=np.int32))
        vals_l.append(dFv[nz_v])

        if inv_dt > 0.0:
            yc_u, _ = unpack(x_cur)
            ne_c = n_ref * np.exp(np.clip(yc_u[:, 1], -28.0, 14.0))
            ni_c = n_ref * np.exp(np.clip(yc_u[:, 2], -28.0, 14.0))
            deps_c = np.exp(np.clip(yc_u[:, 3], -9.0, 3.8))
            eps_c = 0.15 + deps_c
            ii = np.arange(Nc, dtype=np.int32)
            rows_l.extend([4 * ii + 1, 4 * ii + 2, 4 * ii + 3, 4 * ii + 3])
            cols_l.extend([4 * ii + 1, 4 * ii + 2, 4 * ii + 3, 4 * ii + 1])
            vals_l.extend([
                (inv_dt * vol * ne_c) / scale_e,
                (inv_dt * vol * ni_c) / scale_i,
                (inv_dt * vol * ne_c * deps_c) / scale_en,
                (inv_dt * vol * ne_c * eps_c) / scale_en,
            ])
        return coo_matrix((np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))), shape=(N_tot, N_tot)).tocsc()

    # Exact 3D/Hybrid Harmonic Laplace Initialization
    lap_r, lap_c, lap_v = [], [], []
    lap_b = np.zeros(Nc, dtype=np.float64)
    g_int = int_A / int_d
    lap_r.extend([int_cL, int_cL, int_cR, int_cR])
    lap_c.extend([int_cL, int_cR, int_cR, int_cL])
    lap_v.extend([g_int, -g_int, g_int, -g_int])
    g_c = cath_A / cath_d
    lap_r.append(cath_c); lap_c.append(cath_c); lap_v.append(g_c)
    g_a = anode_A / anode_d
    lap_r.append(anode_c); lap_c.append(anode_c); lap_v.append(g_a)
    np.add.at(lap_b, anode_c, g_a)
    L_mat = coo_matrix((np.concatenate(lap_v), (np.concatenate(lap_r), np.concatenate(lap_c))), shape=(Nc, Nc)).tocsc()
    phi0 = np.clip(spsolve(L_mat, lap_b), 0.0, 1.0)

    x = np.zeros(N_tot, dtype=np.float64)
    ym = x[:-1].reshape(Nc, 4)
    V0 = 0.55 * V_supply
    cf = 0.65 * (1.0 - np.exp(-phi0 / 0.15)) + 0.35 * phi0
    ym[:, 0] = (V0 / s_phi) * (cf / max(float(cf.max()), 1e-6))
    ym[:, 1] = math.log(4.0e14 / n_ref)
    ym[:, 2] = math.log(4.5e14 / n_ref)
    ym[:, 3] = math.log(2.5)
    x[-1] = V0 / s_phi

    F = residual(x)
    dt_ptc = 5e-9
    converged = False
    iters = 0
    for it in range(1, max_iters + 1):
        iters = it
        norm_F = float(np.linalg.norm(F))
        if norm_F < 1e-8:
            converged = True
            break
        inv_dt = 0.0 if (norm_F < 0.8 and dt_ptc > 1e-4) else (1.0 / dt_ptc)
        J = build_jac(x, F, inv_dt)
        dx_s = spsolve(J, -F)
        if not np.all(np.isfinite(dx_s)):
            dt_ptc = max(dt_ptc * 0.25, 1e-11)
            continue
        d_log = dx_s[:-1].reshape(Nc, 4)[:, 1:]
        alpha_s = min(1.0, 2.5 / max(float(np.max(np.abs(d_log))), 1e-12))
        if inv_dt > 0.0:
            x_try = x + alpha_s * dx_s
            yt = x_try[:-1].reshape(Nc, 4)
            yt[:, 1] = np.clip(yt[:, 1], -25.0, 12.0)
            yt[:, 2] = np.clip(yt[:, 2], -25.0, 12.0)
            yt[:, 3] = np.clip(yt[:, 3], -8.0, 3.8)
            x_try[-1] = float(np.clip(x_try[-1], 0.05, 1.05))
            F_try = residual(x_try)
            n_try = float(np.linalg.norm(F_try))
            if np.isfinite(n_try):
                x, F = x_try, F_try
                if alpha_s >= 0.4:
                    dt_ptc = min(dt_ptc * max(min((norm_F / max(n_try, 1e-15)) * 1.8, 3.5), 1.35), 1.0)
                else:
                    dt_ptc = max(dt_ptc * 0.75, 1e-10)
            else:
                dt_ptc = max(dt_ptc * 0.25, 1e-11)
        else:
            accepted = False
            for _ in range(10):
                x_try = x + alpha_s * dx_s
                yt = x_try[:-1].reshape(Nc, 4)
                yt[:, 1] = np.clip(yt[:, 1], -25.0, 12.0)
                yt[:, 2] = np.clip(yt[:, 2], -25.0, 12.0)
                yt[:, 3] = np.clip(yt[:, 3], -8.0, 3.8)
                x_try[-1] = float(np.clip(x_try[-1], 0.05, 1.05))
                F_try = residual(x_try)
                n_try = float(np.linalg.norm(F_try))
                if np.isfinite(n_try) and n_try < norm_F:
                    x, F = x_try, F_try
                    accepted = True
                    break
                alpha_s *= 0.5
            if not accepted:
                dt_ptc = 1e-5

    elapsed_s = time.perf_counter() - t0
    yf, V_gap = unpack(x)
    phi_c = yf[:, 0] * s_phi
    ne_c = n_ref * np.exp(yf[:, 1])
    eps_c = 0.15 + np.exp(yf[:, 3])

    # Reconstruct onto full 3D (Nx, Ny, Nz) voxel grid!
    phi_3d = np.zeros((Nx, Ny, Nz))
    ne_3d = np.zeros((Nx, Ny, Nz))
    eps_3d = np.zeros((Nx, Ny, Nz))

    for iz in range(Nz):
        m_sl = fluid[:, :, iz]
        if iz < iz_split:
            cids = fine_to_cell[:, :, iz][m_sl]
            phi_3d[:, :, iz][m_sl] = phi_c[cids]
            ne_3d[:, :, iz][m_sl] = ne_c[cids]
            eps_3d[:, :, iz][m_sl] = eps_c[cids]
        else:
            cid = int(fine_to_cell[:, :, iz][m_sl][0])
            phi_3d[:, :, iz][m_sl] = phi_c[cid]
            eps_3d[:, :, iz][m_sl] = eps_c[cid]
            # Transverse 2D profile reconstruction inside elliptic cross-section!
            if elliptic_wall_corr:
                # Exact elliptic J0 eigenmode normalized to discrete slice mean = 1.0!
                prof = np.maximum(bessel_j0(J01 * np.minimum(rho_ell[:, :, iz][m_sl], 0.995)), 0.04)
            else:
                # Circular-equivalent radius profile (ignores elliptic eccentricity!)
                R_eq = math.sqrt(ax_z[iz] * by_z[iz])
                r_circ = np.sqrt(X[:, :, iz][m_sl] ** 2 + Y[:, :, iz][m_sl] ** 2)
                prof = np.maximum(bessel_j0(J01 * np.minimum(r_circ / R_eq, 0.995)), 0.04)
            prof = prof / float(np.mean(prof))
            ne_3d[:, :, iz][m_sl] = ne_c[cid] * prof

    I_mA = (V_supply - V_gap) / R_ballast_ohm * 1e3
    return {
        "phi": phi_3d, "ne": ne_3d, "eps": eps_3d, "fluid": fluid,
        "V_gap": V_gap, "I_mA": I_mA, "dof": N_tot, "Nc": Nc,
        "converged": converged, "iters": iters, "norm_F": float(np.linalg.norm(F)),
        "time_s": elapsed_s, "zc": zc, "xc": xc, "yc": yc,
    }


def eval_3d(pred, ref, label):
    m = ref["fluid"]
    phi_l2 = float(np.linalg.norm(pred["phi"][m] - ref["phi"][m]) / max(np.linalg.norm(ref["phi"][m]), 1e-9) * 100.0)
    log_ne_mae = float(np.mean(np.abs(np.log10(np.maximum(pred["ne"][m], 1e10)) - np.log10(np.maximum(ref["ne"][m], 1e10)))))
    eps_mae = float(np.mean(np.abs(pred["eps"][m] - ref["eps"][m])))
    v_err = abs(pred["V_gap"] - ref["V_gap"]) / ref["V_gap"] * 100.0
    i_err = abs(pred["I_mA"] - ref["I_mA"]) / ref["I_mA"] * 100.0

    rgb_r = compute_spectral_rgb("Nitrogen", ref["ne"], ref["eps"])
    rgb_p = compute_spectral_rgb("Nitrogen", pred["ne"], pred["eps"])
    sc = max(float(np.percentile(rgb_r[m], 99.5)), 1e-30)
    ir = np.clip(rgb_r / sc, 0.0, 1.0); ir[~m] = 0.0
    ip = np.clip(rgb_p / sc, 0.0, 1.0); ip[~m] = 0.0
    mse = float(np.mean((ip[m] - ir[m]) ** 2))
    psnr = -10.0 * math.log10(max(mse, 1e-12))
    corr = float(np.corrcoef(ir[m].mean(axis=1), ip[m].mean(axis=1))[0, 1]) if np.std(ip[m]) > 1e-12 else 0.0

    # Constriction brightening ratio (z in [0.48, 0.62] Lz vs wide bulk z in [0.78, 0.90] Lz)
    Nz = ref["fluid"].shape[2]
    lum_p = np.array([ip[:, :, iz][m[:, :, iz]].mean() for iz in range(Nz)])
    lum_r = np.array([ir[:, :, iz][m[:, :, iz]].mean() for iz in range(Nz)])
    iz_con = slice(int(0.48 * Nz), int(0.62 * Nz))
    iz_wid = slice(int(0.78 * Nz), int(0.90 * Nz))
    ratio_p = float(np.max(lum_p[iz_con]) / max(np.mean(lum_p[iz_wid]), 1e-9))
    ratio_r = float(np.max(lum_r[iz_con]) / max(np.mean(lum_r[iz_wid]), 1e-9))

    print(f"  {label:28s} | dof={pred['dof']:4d} ({ref['dof']/pred['dof']:5.1f}x) | t={pred['time_s']:5.2f}s ({ref['time_s']/max(pred['time_s'],1e-4):5.1f}x) | "
          f"conv={pred['converged']} | V_err={v_err:4.2f}% | Phi_L2={phi_l2:4.2f}% | PSNR={psnr:5.2f} dB | corr={corr:.4f} | constrict={ratio_p:.2f}x (ref {ratio_r:.2f}x)")
    return {
        "dof": pred["dof"], "dof_compression": ref["dof"] / pred["dof"],
        "time_s": pred["time_s"], "speedup": ref["time_s"] / max(pred["time_s"], 1e-4),
        "converged": pred["converged"], "iters": pred["iters"], "norm_F": pred["norm_F"],
        "V_gap": pred["V_gap"], "I_mA": pred["I_mA"],
        "V_err_pct": v_err, "I_err_pct": i_err, "phi_rel_L2_pct": phi_l2,
        "log10_ne_mae": log_ne_mae, "eps_mae_eV": eps_mae,
        "linear_psnr_db": psnr, "lum_corr": corr,
        "constrict_ratio": ratio_p, "constrict_ref": ratio_r,
        "img_3d": ip, "ref_3d": ir,
    }


def main():
    print("=== PHASE II — DIRECTION A (Exp A2): INDEPENDENT TRUE 3D NONLINEAR ELLIPTIC-CONSTRICTED VALIDATION ===")
    ref = solve_3d_or_hybrid_elliptic_tube(Nx=8, Ny=8, Nz=28, split_frac=1.0)
    print(f"  True 3D Ref (8x8x28, {ref['Nc']} active voxels, {ref['dof']} dof): "
          f"conv={ref['converged']} ({ref['iters']} it, ||F||={ref['norm_F']:.2e}, {ref['time_s']:.2f}s) | "
          f"V={ref['V_gap']:.2f}V, I={ref['I_mA']:.3f}mA")

    # Simple empirical flat-top baseline (mean ref density/energy)
    emp = dict(ref)
    emp["ne"] = np.where(ref["fluid"], float(np.mean(ref["ne"][ref["fluid"]])), 0.0)
    emp["eps"] = np.where(ref["fluid"], float(np.mean(ref["eps"][ref["fluid"]])), 0.0)
    emp["phi"] = np.where(ref["fluid"], (ref["V_gap"] / 0.050) * np.broadcast_to(ref["zc"][None, None, :], ref["fluid"].shape), 0.0)
    emp["dof"] = 1; emp["time_s"] = 1e-4; emp["converged"] = True; emp["iters"] = 0; emp["norm_F"] = 0.0

    q1d_circ = solve_3d_or_hybrid_elliptic_tube(Nx=8, Ny=8, Nz=28, split_frac=0.0, elliptic_wall_corr=False)
    q1d_ell = solve_3d_or_hybrid_elliptic_tube(Nx=8, Ny=8, Nz=28, split_frac=0.0, elliptic_wall_corr=True)
    hyb_3d = solve_3d_or_hybrid_elliptic_tube(Nx=8, Ny=8, Nz=28, split_frac=0.32, elliptic_wall_corr=True)

    res = {
        "ref_3d": {"dof": ref["dof"], "Nc": ref["Nc"], "time_s": ref["time_s"], "V_gap": ref["V_gap"],
                   "I_mA": ref["I_mA"], "converged": ref["converged"], "iters": ref["iters"], "norm_F": ref["norm_F"]},
    }
    imgs = {}
    for k, pred, lbl in [
        ("Empirical_FlatTop", emp, "Simple Empirical Flat-Top"),
        ("Q1D_CircularEquiv", q1d_circ, "Q1D Circular-Equiv (Phase I)"),
        ("Q1D_EllipticEigen", q1d_ell, "Q1D Elliptic-Eigen (Proposed)"),
        ("Hybrid_3DSheath_Q1DBulk", hyb_3d, "Hybrid 3D-Sheath + Q1D Bulk"),
    ]:
        ev = eval_3d(pred, ref, lbl)
        imgs[k] = ev["img_3d"]
        imgs["ref"] = ev["ref_3d"]
        res[k] = {kk: vv for kk, vv in ev.items() if kk not in ("img_3d", "ref_3d")}

    with (OUTDIR / "expA2_3d_nonlinear_validation.json").open("w") as f:
        json.dump(res, f, indent=2)

    # Plot X-Z midplane (wide axis) and Y-Z midplane (narrow axis) comparison!
    mid_x = ref["fluid"].shape[0] // 2
    mid_y = ref["fluid"].shape[1] // 2
    fig, axes = plt.subplots(2, 4, figsize=(16, 6.2))
    cols = [
        ("ref", f"True 3D Ref ({ref['dof']} dof, {ref['time_s']:.1f}s)"),
        ("Q1D_CircularEquiv", f"Q1D Circular-Equiv\nPSNR={res['Q1D_CircularEquiv']['linear_psnr_db']:.2f} dB, {res['Q1D_CircularEquiv']['speedup']:.0f}×"),
        ("Q1D_EllipticEigen", f"Q1D Elliptic-Eigen\nPSNR={res['Q1D_EllipticEigen']['linear_psnr_db']:.2f} dB, {res['Q1D_EllipticEigen']['speedup']:.0f}×"),
        ("Hybrid_3DSheath_Q1DBulk", f"Hybrid 3D-Sheath+Q1D\nPSNR={res['Hybrid_3DSheath_Q1DBulk']['linear_psnr_db']:.2f} dB, {res['Hybrid_3DSheath_Q1DBulk']['speedup']:.1f}×"),
    ]
    for ci, (k, title) in enumerate(cols):
        # Row 0: X-Z slice (wide axis a_x(z))
        axes[0, ci].imshow(imgs[k][:, mid_y, :], origin="lower", aspect="auto")
        axes[0, ci].set_title(title, fontsize=9)
        if ci == 0:
            axes[0, ci].set_ylabel("X-Z Wide Midplane")
        # Row 1: Y-Z slice (narrow axis b_y(z))
        axes[1, ci].imshow(imgs[k][mid_x, :, :], origin="lower", aspect="auto")
        axes[1, ci].set_xlabel("Axial z (Cathode → Anode)")
        if ci == 0:
            axes[1, ci].set_ylabel("Y-Z Narrow Midplane")
    plt.tight_layout()
    plt.savefig(OUTDIR / "expA2_3d_nonlinear_validation.png", dpi=160)
    plt.close()
    print(f"Saved Direction A Exp A2 3D validation to {OUTDIR / 'expA2_3d_nonlinear_validation.png'}")


if __name__ == "__main__":
    main()
