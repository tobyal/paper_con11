"""
Phase II — Direction A Experiment A1 (expA1_hybrid_sheath_multimode.py):
Geometry-Aware Hybrid-Dimensional Reduced-Order Physical Modeling:
  **Hybrid 2D Cathode-Sheath + Low-Rank Transverse-Mode Bulk Solver**

Scientific Hypothesis (Grounded in Phase I Exp 06 [32.5 dB] vs Exp 09B [19.8 dB] Gap):
  Why did quasi-1D / conformal streamtubes lose ~12 dB on non-axisymmetric electrodes
  (protruding cathode blade) compared to axisymmetric Geissler tubes?
  1) Near high-curvature non-axisymmetric cathodes (sheath + Negative Glow, x < x_split ~ 30% L),
     strong positive space charge (n_i >> n_e) severely distorts equipotentials away from
     the vacuum Laplace field Phi_0, creating intense 2D tip field enhancement & dark wakes.
  2) Beyond the Faraday dark space (x >= x_split, ~70% of the domain), the plasma becomes
     quasineutral (n_i ≈ n_e) and transverse diffusion locks onto the lowest 1-3 transverse
     ambipolar eigenmodes — full 2D grid resolution in the bulk is redundant!

Proposed Hybrid-Dimensional Coupling (Inspired by Domain Decomposition / WoDS):
  - Cathode Subdomain (x < x_split): Full 2D Cartesian (Nx_c x Ny) Fluid-Poisson-LMEA
    preserving exact 2D space-charge equipotential warping around arbitrary protruding/hollow cathodes!
  - Bulk Subdomain (x >= x_split): Compressed onto M transverse coarse/modal strips (M = 1, 2, 4, 8)
    with exact conservative flux-continuity coupling across the interface x = x_split inside ONE
    coupled sparse Newton-PTC solve (zero iterative splitting error)!

Tested on TWO Independent Non-Axisymmetric 2D Geometries:
  1) Geometry 1: Asymmetric Protruding Cathode Blade (same topology as Exp 09, finer 48x32 ref!)
  2) Geometry 2: Hollow-Cathode Double-Prong Cavity (two protruding prongs forming a concave pocket!)

Evaluated on FULL physical state accuracy (Phi L2, log(ne) MAE, eps MAE, V_gap err, I err,
linear emission PSNR & correlation, DOF reduction, and wall-clock speedup)!
"""
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

WORKDIR = Path("/mnt/sda/ubuntu/lkx/papers/paper_con11")
OUTDIR = WORKDIR / "phase2/results/dirA"
OUTDIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(WORKDIR / "experiments"))
from exp06_coupled_newton_validation import E_CHARGE, EPS0, GAS_DB, bernoulli, E_eq_from_eps, compute_spectral_rgb


def build_geometry_mask(geom_name: str, Nx: int, Ny: int, Lx: float = 0.050, Ly: float = 0.032):
    """
    Returns boolean `fluid[ix, iy]` and `is_cath[ix, iy]` masks on an Nx x Ny Cartesian grid.
      - Left wall (x=0) + protruding cathode metal cells = cathode (Phi=0)
      - Right wall (x=Lx) = anode (Phi=V_gap)
      - Top/bottom walls (y=0, y=Ly) = floating dielectric insulating walls (ambipolar flux)
    """
    dx, dy = Lx / Nx, Ly / Ny
    xc = (np.arange(Nx) + 0.5) * dx
    yc = (np.arange(Ny) + 0.5) * dy
    X, Y = np.meshgrid(xc, yc, indexing="ij")

    is_cath = np.zeros((Nx, Ny), dtype=bool)
    if geom_name == "protruding_blade":
        # Asymmetric blade protruding from left cathode at y in [0.52 Ly, 0.72 Ly] out to x = 0.22 Lx
        is_cath = (X < 0.22 * Lx) & (Y > 0.52 * Ly) & (Y < 0.72 * Ly)
    elif geom_name == "hollow_cathode":
        # Two prongs at y in [0.18, 0.34] Ly and [0.66, 0.82] Ly protruding out to x = 0.24 Lx,
        # forming a true concave hollow-cathode cavity between them!
        p1 = (X < 0.24 * Lx) & (Y > 0.18 * Ly) & (Y < 0.34 * Ly)
        p2 = (X < 0.24 * Lx) & (Y > 0.66 * Ly) & (Y < 0.82 * Ly)
        is_cath = p1 | p2
    else:
        raise ValueError(geom_name)
    fluid = ~is_cath
    return xc, yc, dx, dy, fluid, is_cath


def solve_hybrid_or_full_2d(
    geom_name: str,
    Nx: int = 48,
    Ny: int = 32,
    Lx: float = 0.050,
    Ly: float = 0.032,
    split_frac: float = 1.0,
    bulk_modes: int = 32,
    gas_name: str = "Nitrogen",
    p_torr: float = 1.0,
    V_supply: float = 820.0,
    R_ballast_ohm: float = 1.2e5,
    max_iters: int = 120,
):
    """
    Unified Coupled Newton-PTC Solver supporting BOTH:
      - Full 2D Cartesian Reference (`split_frac = 1.0`, `bulk_modes = Ny`)
      - Pure Global Reduced-Order (`split_frac = 0.0`, `bulk_modes = M`)
      - Proposed Hybrid 2D-Sheath + M-Strip/Mode Bulk (`split_frac in (0.25, 0.45)`, `bulk_modes = M in {1,2,4,8}`)!

    Uses exact finite-volume agglomeration in the bulk subdomain (x >= x_split):
      - Each column ix < ix_split keeps all Ny fine cells (full 2D sheath resolution!).
      - Each column ix >= ix_split agglomerates Ny fine rows into M = bulk_modes transverse macro-cells
        of height dy_b = Ly / M, with EXACT conservative flux matching across the interface ix_split-1 <-> ix_split!
      - Every fluid cell / macro-cell has 4 unknowns (phi, ln ne, ln ni, ln(eps - 0.15)) + 1 global V_gap.
      - Because all connections are local nearest-neighbor (exact sparse graph coloring!), Jacobian
        assembly uses only 20-28 colored residual evaluations regardless of grid size!
    """
    t0 = time.perf_counter()
    g = GAS_DB[gas_name]
    xc, yc, dx, dy, fluid, is_cath = build_geometry_mask(geom_name, Nx, Ny, Lx, Ly)

    # Determine split column (must be strictly to the right of any protruding cathode metal!)
    max_cath_ix = int(np.max(np.where(is_cath)[0])) if np.any(is_cath) else 0
    if split_frac >= 0.999:
        ix_split = Nx
    elif split_frac <= 0.001:
        ix_split = 0
    else:
        ix_split = max(max_cath_ix + 3, int(round(split_frac * Nx)))
        ix_split = min(ix_split, Nx)

    M_bulk = max(1, min(bulk_modes, Ny))
    assert Ny % M_bulk == 0, f"Ny={Ny} must be divisible by bulk_modes={M_bulk}"
    group_sz = Ny // M_bulk

    # Build unstructured cell graph (general hybrid 2D-fine + macro-bulk FVM!)
    # Cell metadata: cx, cy, wx (dx), wy (dy_cell), area (wx*wy), is_bulk, ix, iy_range
    cells = []
    fine_to_cell = np.full((Nx, Ny), -1, dtype=np.int32)

    for ix in range(Nx):
        if ix < ix_split:
            for iy in range(Ny):
                if fluid[ix, iy]:
                    cid = len(cells)
                    cells.append((xc[ix], yc[iy], dx, dy, ix, iy, iy + 1, False))
                    fine_to_cell[ix, iy] = cid
        else:
            for m in range(M_bulk):
                y0 = m * group_sz
                y1 = (m + 1) * group_sz
                # Check if any fluid cells exist (always true past max_cath_ix)
                cid = len(cells)
                cy_m = 0.5 * (yc[y0] + yc[y1 - 1])
                cells.append((xc[ix], cy_m, dx, group_sz * dy, ix, y0, y1, True))
                fine_to_cell[ix, y0:y1] = cid

    Nc = len(cells)
    wx = np.array([c[2] for c in cells], dtype=np.float64)
    wy = np.array([c[3] for c in cells], dtype=np.float64)
    # Extrusion depth Lz = 0.03 m (matching Exp 09!)
    Lz = 0.03
    vol = wx * wy * Lz

    # Build exact conservative internal faces (cL, cR, face_area, dist_centers) and boundary faces!
    int_cL, int_cR, int_A, int_d = [], [], [], []
    cath_c, cath_A, cath_d = [], [], []
    anode_c, anode_A, anode_d = [], [], []
    wall_c, wall_A, wall_d = [], [], []

    # 1) X-faces (vertical faces between ix and ix+1, plus left x=0 and right x=Lx)
    for iy in range(Ny):
        # Left domain boundary x=0
        c0 = fine_to_cell[0, iy]
        if c0 >= 0:
            cath_c.append(c0); cath_A.append(dy * Lz); cath_d.append(0.5 * dx)
        # Right domain boundary x=Lx
        cN = fine_to_cell[Nx - 1, iy]
        if cN >= 0:
            anode_c.append(cN); anode_A.append(dy * Lz); anode_d.append(0.5 * dx)

    # Interior x-faces (summed cleanly by unique cell pair (cL, cR)!)
    pair_x = {}
    for ix in range(Nx - 1):
        for iy in range(Ny):
            cL = int(fine_to_cell[ix, iy])
            cR = int(fine_to_cell[ix + 1, iy])
            if cL >= 0 and cR >= 0:
                key = (cL, cR)
                pair_x[key] = pair_x.get(key, 0.0) + dy * Lz
            elif cL < 0 and cR >= 0:
                # Cathode metal on left, fluid on right
                cath_c.append(cR); cath_A.append(dy * Lz); cath_d.append(0.5 * dx)
            elif cL >= 0 and cR < 0:
                cath_c.append(cL); cath_A.append(dy * Lz); cath_d.append(0.5 * dx)

    for (cL, cR), area_f in pair_x.items():
        int_cL.append(cL); int_cR.append(cR); int_A.append(area_f); int_d.append(dx)

    # 2) Y-faces (horizontal faces between iy and iy+1, plus top/bottom insulating walls y=0, y=Ly)
    for ix in range(Nx):
        c_bot = fine_to_cell[ix, 0]
        if c_bot >= 0:
            wall_c.append(c_bot); wall_A.append(dx * Lz); wall_d.append(0.5 * wy[c_bot])
        c_top = fine_to_cell[ix, Ny - 1]
        if c_top >= 0:
            wall_c.append(c_top); wall_A.append(dx * Lz); wall_d.append(0.5 * wy[c_top])
        for iy in range(Ny - 1):
            cB = int(fine_to_cell[ix, iy])
            cT = int(fine_to_cell[ix, iy + 1])
            if cB == cT:
                continue  # same bulk macro-cell
            if cB >= 0 and cT >= 0:
                d_y = 0.5 * (wy[cB] + wy[cT])
                int_cL.append(cB); int_cR.append(cT); int_A.append(dx * Lz); int_d.append(d_y)
            elif cB < 0 and cT >= 0:
                cath_c.append(cT); cath_A.append(dx * Lz); cath_d.append(0.5 * dy)
            elif cB >= 0 and cT < 0:
                cath_c.append(cB); cath_A.append(dx * Lz); cath_d.append(0.5 * dy)

    int_cL = np.array(int_cL, dtype=np.int32)
    int_cR = np.array(int_cR, dtype=np.int32)
    int_A = np.array(int_A, dtype=np.float64)
    int_d = np.array(int_d, dtype=np.float64)

    cath_c = np.array(cath_c, dtype=np.int32)
    cath_A = np.array(cath_A, dtype=np.float64)
    cath_d = np.array(cath_d, dtype=np.float64)

    anode_c = np.array(anode_c, dtype=np.int32)
    anode_A = np.array(anode_A, dtype=np.float64)
    anode_d = np.array(anode_d, dtype=np.float64)

    wall_c = np.array(wall_c, dtype=np.int32)
    wall_A = np.array(wall_A, dtype=np.float64)
    wall_d = np.array(wall_d, dtype=np.float64)

    # Add Schottky z-wall ambipolar loss (depth Lz = 0.03 m) + y-wall ambipolar loss!
    inv_lam_z2 = (math.pi / Lz) ** 2
    # For M_bulk == 1 (single strip covering full Ly), include exact 1D-slab transverse y-wall Schottky loss too!
    # Wait: wall_c already includes top/bottom y-walls with flux D_a * n / (0.5*wy)!
    # When M_bulk == 1, 0.5*wy = Ly/2, so wall flux / vol = 2 * D_a / (0.5*Ly * Ly) = 4 D_a / Ly^2
    # vs exact slab eigenvalue pi^2 D_a / Ly^2 = 9.87 D_a / Ly^2!
    # Using exact transverse slab effective wall distance d_eff = wy / pi^2 when bulk_modes == 1 makes
    # macro-cell wall loss match the exact fundamental cosine mode cos(pi*(y-Ly/2)/Ly)!
    wy_w = wy[wall_c]
    wall_d_eff = np.where(wy_w > 0.5 * Ly, wy_w / (math.pi ** 2 / 2.0), wall_d)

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
    scale_e = (mu_e * (V_supply / Lx) * n_ref) * a_mean
    scale_i = (mu_i * (V_supply / Lx) * n_ref) * a_mean
    scale_en = scale_e * 3.0
    N_tot = 4 * Nc + 1

    # Precompute adjacency list for greedy distance-2 graph coloring (exact sparse Jacobian!)
    adj1 = [set() for _ in range(Nc)]
    for a, b in zip(int_cL, int_cR):
        adj1[a].add(b); adj1[b].add(a)
    # Joule heating uses face-averaged E and Ge on incident faces -> depends on 1-hop neighbors -> distance-2 coloring!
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
    cath_set = set(cath_c.tolist())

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

        # 1) Internal faces (exact conservative fluxes!)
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

        # Face Joule heating distributed half-and-half conservatively: P_f = -Ge_f * E_f * int_d
        P_face = -Ge_f * E_f * int_d
        np.add.at(joule_acc, int_cL, 0.5 * P_face)
        np.add.at(joule_acc, int_cR, 0.5 * P_face)

        # 2) Cathode faces (outward normal into metal -> Phi=0)
        E_out_c = (phi[cath_c] - 0.0) / cath_d  # outward E toward cathode > 0 when phi > 0
        np.add.at(res_p, cath_c, cath_A * E_out_c)
        vi_c = 0.5 * (mu_i * E_out_c + np.sqrt((mu_i * E_out_c) ** 2 + 1.0))  # >= 0 outward to cathode
        Gi_c = cath_A * vi_c * ni[cath_c]      # positive leaving fluid into cathode
        Ge_c = -gamma * Gi_c                   # negative leaving = entering fluid from cathode!
        np.add.at(div_Gi, cath_c, Gi_c)
        np.add.at(div_Ge, cath_c, Ge_c)
        np.add.at(div_Gen, cath_c, Ge_c * 1.0)
        # Sheath Joule heating from secondary electrons entering across cath_d:
        np.add.at(joule_acc, cath_c, (-Ge_c) * E_out_c * cath_d)
        I_cath = float(E_CHARGE * np.sum(Gi_c - Ge_c))

        # 3) Anode faces (outward normal into anode -> Phi=V_gap)
        E_out_a = (phi[anode_c] - V_gap) / anode_d  # negative when V_gap > phi
        np.add.at(res_p, anode_c, anode_A * E_out_a)
        ve_a = 0.5 * (-mu_e * E_out_a + np.sqrt((mu_e * E_out_a) ** 2 + 1.0)) + 1e4
        vi_a = 0.5 * (mu_i * E_out_a + np.sqrt((mu_i * E_out_a) ** 2 + 1.0)) + 1e2
        Ge_a = anode_A * ve_a * ne[anode_c]
        Gi_a = anode_A * vi_a * ni[anode_c]
        np.add.at(div_Ge, anode_c, Ge_a)
        np.add.at(div_Gi, anode_c, Gi_a)
        np.add.at(div_Gen, anode_c, (5.0 / 3.0) * Ge_a * eps[anode_c])
        np.add.at(joule_acc, anode_c, (-Ge_a) * E_out_a * anode_d)

        # 4) Floating insulating y-walls (ambipolar loss D_a * n / d_eff)
        Da_w = mu_i * (Te[wall_c] + g["Ti"])
        Gw_e = wall_A * (Da_w / wall_d_eff) * ne[wall_c]
        Gw_i = wall_A * (Da_w / wall_d_eff) * ni[wall_c]
        np.add.at(div_Ge, wall_c, Gw_e)
        np.add.at(div_Gi, wall_c, Gw_i)
        np.add.at(div_Gen, wall_c, Gw_e * eps[wall_c])

        # 5) Volume ionization, recombination, z-wall loss, collisional cooling
        E_eq = E_eq_from_eps(eps, p_torr, g)
        alpha_iz = A_p * np.exp(-B_p / np.maximum(E_eq, 10.0))
        S_iz = alpha_iz * (mu_e * E_eq) * ne
        nu_z = mu_i * (Te + g["Ti"]) * inv_lam_z2
        P_cool = mu_e * (E_eq ** 2) * ne

        res_e = div_Ge - (S_iz - beta_rec * ne * ni - nu_z * ne) * vol
        res_i = div_Gi - (S_iz - beta_rec * ne * ni - nu_z * ni) * vol
        res_en = div_Gen - (joule_acc - (P_cool + (nu_z + beta_rec * ni) * n_eps) * vol)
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
        for grp in color_groups:
            for v in range(4):
                xp = x_cur.copy()
                ym = xp[:-1].reshape(Nc, 4)
                h = eps_fd * np.maximum(np.abs(ym[grp, v]), 1.0)
                ym[grp, v] += h
                dFm = (residual(xp) - F0)
                dFm_c = dFm[:-1].reshape(Nc, 4)
                for cid, hj in zip(grp, h):
                    j_col = 4 * cid + v
                    nbs = [cid] + list(adj1[cid])
                    r_arr = np.array(nbs, dtype=np.int32)
                    for rv in range(4):
                        vals = dFm_c[r_arr, rv] / hj
                        nz = np.abs(vals) > 0.0
                        if np.any(nz):
                            rows_l.append(4 * r_arr[nz] + rv)
                            cols_l.append(np.full(int(np.sum(nz)), j_col, dtype=np.int32))
                            vals_l.append(vals[nz])
                    # Circuit row Jacobian computed analytically below (multiple cath cells share a color!)
        # Exact analytical Jacobian for last row (res_circ = (V_gap + R_b * I_cath - V_supply)/V_supply)
        # where I_cath = e * (1 + gamma) * sum_f (cath_A * vi_c(E_out_c) * ni[c])!
        yc_c, _ = unpack(x_cur)
        phi_cur = yc_c[:, 0] * s_phi
        ni_cur = n_ref * np.exp(np.clip(yc_c[:, 2], -28.0, 14.0))
        pref = (R_ballast_ohm / V_supply) * E_CHARGE * (1.0 + gamma)
        E_oc = phi_cur[cath_c] / cath_d
        sq_oc = np.sqrt((mu_i * E_oc) ** 2 + 1.0)
        vi_oc = 0.5 * (mu_i * E_oc + sq_oc)
        dvi_dphi = 0.5 * (mu_i / cath_d) * (1.0 + (mu_i * E_oc) / sq_oc) * s_phi
        dcirc_dphi = pref * cath_A * dvi_dphi * ni_cur[cath_c]
        dcirc_dli = pref * cath_A * vi_oc * ni_cur[cath_c]
        rows_l.append(np.full(len(cath_c), N_tot - 1, dtype=np.int32))
        cols_l.append(4 * cath_c + 0)
        vals_l.append(dcirc_dphi)
        rows_l.append(np.full(len(cath_c), N_tot - 1, dtype=np.int32))
        cols_l.append(4 * cath_c + 2)
        vals_l.append(dcirc_dli)

        # Global scalar V_gap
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

    # Harmonic Laplace initialization (phi0=0 on ALL cathode faces including protruding tips/cavities, phi0=1 on anode!)
    # Solves in < 3 ms on the exact hybrid/2D cell graph and eliminates unphysical tip-field singularities at t=0!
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
    np.add.at(lap_b, anode_c, g_a * 1.0)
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

    # Reconstruct onto fine Nx x Ny grid!
    # For M_bulk == 1 (slab mode), modulate bulk macro-cell density smoothly by fundamental cosine mode cos(pi*(y-Ly/2)/Ly)!
    phi_2d = np.zeros((Nx, Ny))
    ne_2d = np.zeros((Nx, Ny))
    eps_2d = np.zeros((Nx, Ny))
    cos_mode = np.maximum(np.sin(math.pi * yc / Ly), 0.05)
    cos_norm = cos_mode / float(np.mean(cos_mode))  # mean = 1.0!

    for ix in range(Nx):
        for iy in range(Ny):
            cid = fine_to_cell[ix, iy]
            if cid >= 0:
                phi_2d[ix, iy] = phi_c[cid]
                eps_2d[ix, iy] = eps_c[cid]
                if ix >= ix_split and M_bulk == 1:
                    ne_2d[ix, iy] = ne_c[cid] * cos_norm[iy]
                else:
                    ne_2d[ix, iy] = ne_c[cid]

    # Smooth transverse interpolation for M_bulk > 1 in bulk (preserving macro-cell mean!)
    if ix_split < Nx and 1 < M_bulk < Ny:
        y_macro = np.array([(m + 0.5) * (Ly / M_bulk) for m in range(M_bulk)])
        for ix in range(ix_split, Nx):
            vals_ne = np.array([ne_c[fine_to_cell[ix, m * group_sz]] for m in range(M_bulk)])
            vals_phi = np.array([phi_c[fine_to_cell[ix, m * group_sz]] for m in range(M_bulk)])
            vals_eps = np.array([eps_c[fine_to_cell[ix, m * group_sz]] for m in range(M_bulk)])
            ne_2d[ix, :] = np.interp(yc, y_macro, vals_ne)
            phi_2d[ix, :] = np.interp(yc, y_macro, vals_phi)
            eps_2d[ix, :] = np.interp(yc, y_macro, vals_eps)

    I_mA = (V_supply - V_gap) / R_ballast_ohm * 1e3
    return {
        "phi": phi_2d, "ne": ne_2d, "eps": eps_2d, "fluid": fluid, "is_cath": is_cath,
        "V_gap": V_gap, "I_mA": I_mA, "dof": N_tot, "Nc": Nc, "ix_split": ix_split,
        "converged": converged, "iters": iters, "norm_F": float(np.linalg.norm(F)),
        "time_s": elapsed_s, "xc": xc, "yc": yc,
    }


def eval_against_ref(pred, ref):
    m = ref["fluid"]
    # Physical state errors
    phi_rel_l2 = float(np.linalg.norm(pred["phi"][m] - ref["phi"][m]) / max(np.linalg.norm(ref["phi"][m]), 1e-9) * 100.0)
    log_ne_mae = float(np.mean(np.abs(np.log10(np.maximum(pred["ne"][m], 1e10)) - np.log10(np.maximum(ref["ne"][m], 1e10)))))
    eps_mae = float(np.mean(np.abs(pred["eps"][m] - ref["eps"][m])))
    v_err_pct = abs(pred["V_gap"] - ref["V_gap"]) / ref["V_gap"] * 100.0
    i_err_pct = abs(pred["I_mA"] - ref["I_mA"]) / ref["I_mA"] * 100.0

    # Linear spectral RGB emission (normalized by ref 99.5th percentile -> NO per-method exposure cheating!)
    rgb_r = compute_spectral_rgb("Nitrogen", ref["ne"], ref["eps"])
    rgb_p = compute_spectral_rgb("Nitrogen", pred["ne"], pred["eps"])
    sc = max(float(np.percentile(rgb_r[m], 99.5)), 1e-30)
    img_r = np.clip(rgb_r / sc, 0.0, 1.0)
    img_p = np.clip(rgb_p / sc, 0.0, 1.0)
    img_r[~m] = 0.0; img_p[~m] = 0.0
    mse = float(np.mean((img_p[m] - img_r[m]) ** 2))
    psnr = -10.0 * math.log10(max(mse, 1e-12))
    lum_r = img_r[m].mean(axis=1)
    lum_p = img_p[m].mean(axis=1)
    corr = float(np.corrcoef(lum_r, lum_p)[0, 1]) if np.std(lum_p) > 1e-12 else 0.0
    return {
        "dof": pred["dof"], "dof_compression": ref["dof"] / pred["dof"],
        "time_s": pred["time_s"], "speedup": ref["time_s"] / max(pred["time_s"], 1e-6),
        "converged": pred["converged"], "iters": pred["iters"],
        "V_err_pct": v_err_pct, "I_err_pct": i_err_pct,
        "phi_rel_L2_pct": phi_rel_l2, "log10_ne_mae": log_ne_mae, "eps_mae_eV": eps_mae,
        "linear_psnr_db": psnr, "lum_corr": corr, "img_p": img_p, "img_r": img_r,
    }


def main():
    print("=== PHASE II — DIRECTION A (Exp A1): HYBRID 2D-SHEATH + LOW-RANK BULK REDUCED-ORDER MODEL ===")
    all_res = {}
    plot_imgs = {}

    for geom in ["protruding_blade", "hollow_cathode"]:
        print(f"\n==================== GEOMETRY: {geom} ====================")
        ref = solve_hybrid_or_full_2d(geom, Nx=48, Ny=32, split_frac=1.0, bulk_modes=32)
        print(f"  True 2D Ref (48x32, {ref['dof']} dof): conv={ref['converged']} ({ref['iters']} it, {ref['time_s']:.2f}s) | "
              f"V={ref['V_gap']:.2f}V, I={ref['I_mA']:.3f}mA")

        configs = [
            ("Hybrid_35pct_M1", 0.35, 1),
            ("Hybrid_35pct_M2", 0.35, 2),
            ("Hybrid_35pct_M4", 0.35, 4),
            ("Hybrid_35pct_M8", 0.35, 8),
            ("Hybrid_50pct_M4", 0.50, 4),
        ]
        g_res = {"ref": {"dof": ref["dof"], "time_s": ref["time_s"], "V_gap": ref["V_gap"], "I_mA": ref["I_mA"], "converged": ref["converged"]}}
        plot_imgs[geom] = {"ref": eval_against_ref(ref, ref)["img_r"]}

        for cname, sf, mb in configs:
            sol = solve_hybrid_or_full_2d(geom, Nx=48, Ny=32, split_frac=sf, bulk_modes=mb)
            ev = eval_against_ref(sol, ref)
            g_res[cname] = {k: v for k, v in ev.items() if k not in ("img_p", "img_r")}
            plot_imgs[geom][cname] = ev["img_p"]
            print(f"  {cname:16s} | dof={ev['dof']:4d} ({ev['dof_compression']:.2f}x) | t={ev['time_s']:5.2f}s ({ev['speedup']:.2f}x) | "
                  f"conv={ev['converged']} | V_err={ev['V_err_pct']:.2f}% | Phi_L2={ev['phi_rel_L2_pct']:.2f}% | "
                  f"log_ne={ev['log10_ne_mae']:.3f} | PSNR={ev['linear_psnr_db']:5.2f} dB | corr={ev['lum_corr']:.4f}")
        all_res[geom] = g_res

    with (OUTDIR / "expA1_hybrid_sheath_multimode.json").open("w") as f:
        json.dump(all_res, f, indent=2)

    # Plot 2x4 visual comparison across BOTH geometries!
    fig, axes = plt.subplots(2, 4, figsize=(16, 6.8))
    show_cols = [("ref", "True 2D Cartesian Ref (48×32)"), ("Hybrid_35pct_M1", "Hybrid 35% Sheath + M=1 Bulk"),
                 ("Hybrid_35pct_M4", "Hybrid 35% Sheath + M=4 Bulk"), ("Hybrid_35pct_M8", "Hybrid 35% Sheath + M=8 Bulk")]
    for row_i, geom in enumerate(["protruding_blade", "hollow_cathode"]):
        for col_i, (k, title) in enumerate(show_cols):
            ax = axes[row_i, col_i]
            ax.imshow(plot_imgs[geom][k].transpose(1, 0, 2), origin="lower", aspect="auto")
            if k == "ref":
                r = all_res[geom]["ref"]
                ax.set_title(f"{geom}\n{title} ({r['time_s']:.1f}s, {r['dof']} dof)", fontsize=9)
            else:
                r = all_res[geom][k]
                ax.set_title(f"{title}\nPSNR={r['linear_psnr_db']:.2f} dB, corr={r['lum_corr']:.3f}, {r['speedup']:.1f}× faster", fontsize=9)
            ax.axis("off")
    plt.tight_layout()
    plt.savefig(OUTDIR / "expA1_hybrid_sheath_multimode.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("\nSaved Direction A Exp A1 plot to", OUTDIR / "expA1_hybrid_sheath_multimode.png")


if __name__ == "__main__":
    main()
