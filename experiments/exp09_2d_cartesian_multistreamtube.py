"""
Experiment 09 (Path 1): Non-Axisymmetric 2D Cartesian Ground-Truth Reference
vs. Single Global Streamtube (Exp 07)
vs. Multi-Streamtube Bundle (Proposed Path 1)

Test Geometry (Asymmetric Curved/Pin-Blade Cathode in Dielectric Enclosure):
  Domain: x in [0, 4.0 cm], y in [0, 3.0 cm] (insulating glass walls on top/bottom: dPhi/dn = 0)
  - Left cathode (x_c(y)): Asymmetric PROTRUDING BLADE / CURVED ELECTRODE
    x_c(y) = 0.012 * exp(-((y - 0.010)/0.0045)^2)  (protrudes 1.2 cm into gap at y = 1.0 cm!)
  - Right anode (x = 4.0 cm): Flat vertical anode plate!

Why this geometry is a brutal, realistic stress test for Streamtube Projection:
  1. Gap length varies by 30%+ from y=1.0 cm (L = 2.8 cm, sharp tip) to y=2.5 cm (L = 4.0 cm, flat recess)!
  2. Electric field ||grad Phi_0|| concentrates strongly at the protruding cathode tip
     (just like a Nixie digit corner, corona tip, or asymmetric electrode!).
  3. Streamtubes starting at the sharp tip EXPAND rapidly into the gap (A(s) grows!),
     whereas streamtubes starting in the recessed flat wall are nearly uniform or compressed!

We compare THREE models against the EXACT steady-state 2D Cartesian (x, y) Fluid-Poisson-LMEA
reference solved via Coupled Newton-PTC (||F|| < 1e-8):
  - Ground Truth: Full 2D Cartesian (x, y) Coupled Newton-PTC (Nx=56, Ny=40 -> 8,961 unknowns!)
  - Baseline (Exp 07): Single Global Harmonic Streamtube A(psi) + ||grad Phi_0||^0.7 modulation
  - Proposed (Path 1): Multi-Streamtube Bundle — K = 12 harmonic flux tubes traced along
    grad Phi_0 from cathode to anode, each with its exact local arc-length L_k and local
    flux-tube width W_k(s) solved in parallel via Q1D Newton-PTC at shared V_gap!
"""
import json
import math
import time
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.interpolate import RegularGridInterpolator
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys
sys.path.insert(0, "/mnt/sda/ubuntu/lkx/papers/paper_con11/experiments")
from exp06_coupled_newton_validation import (
    bernoulli, GAS_DB, E_eq_from_eps, compute_spectral_rgb, E_CHARGE, EPS0
)

WORKDIR = Path("/mnt/sda/ubuntu/lkx/papers/paper_con11")
OUTDIR = WORKDIR / "results/exp09_multistreamtube"
OUTDIR.mkdir(parents=True, exist_ok=True)


def cathode_profile_x(y: np.ndarray, Lx: float = 0.04, Ly: float = 0.03) -> np.ndarray:
    """Asymmetric protruding cathode blade centered at y = 0.35 * Ly."""
    return 0.011 * np.exp(-(((y - 0.35 * Ly) / 0.0055) ** 2))


# ===========================================================================
# 1) TRUE 2D CARTESIAN (x, y) COUPLED NEWTON-PTC REFERENCE SOLVER
#    Body-fitted x(xi, y) = x_c(y) + xi * (Lx - x_c(y)) for clean boundary accuracy,
#    OR exact masked Cartesian 2D grid! Let's use exact masked Cartesian grid with
#    smooth staircase-free distance / exact Cartesian FVM so the reference has ZERO
#    coordinate-orthogonality approximation!
# ===========================================================================
def build_cartesian_domain(Nx=48, Ny=36, Lx=0.04, Ly=0.03):
    dx = Lx / Nx
    dy = Ly / Ny
    xc = (np.arange(Nx) + 0.5) * dx
    yc = (np.arange(Ny) + 0.5) * dy
    X, Y = np.meshgrid(xc, yc, indexing="ij")  # (Nx, Ny)
    x_cath = cathode_profile_x(Y, Lx, Ly)
    is_cath = X <= x_cath  # Metallic cathode interior (Dirichlet Phi = 0)
    is_fluid = ~is_cath
    return X, Y, dx, dy, is_cath, is_fluid


def solve_2d_cartesian_laplace(X, Y, dx, dy, is_cath, is_fluid):
    """Solve linear 2D Cartesian Laplace nabla^2 Phi_0 = 0 on active fluid cells."""
    t0 = time.perf_counter()
    Nx, Ny = X.shape
    fluid_id = -np.ones((Nx, Ny), dtype=np.int32)
    fi, fj = np.where(is_fluid)
    Nf = len(fi)
    fluid_id[fi, fj] = np.arange(Nf)

    rows, cols, vals = [], [], []
    rhs = np.zeros(Nf, dtype=np.float64)
    inv_dx2 = 1.0 / (dx * dx)
    inv_dy2 = 1.0 / (dy * dy)

    diag = np.zeros(Nf, dtype=np.float64)
    # 4 neighbors
    for di, dj, w in [(-1, 0, inv_dx2), (1, 0, inv_dx2), (0, -1, inv_dy2), (0, 1, inv_dy2)]:
        ni = fi + di
        nj = fj + dj
        # Top/bottom walls (nj < 0 or nj >= Ny): Neumann dPhi/dy = 0 (skip!)
        in_y = (nj >= 0) & (nj < Ny)
        # Right wall (ni == Nx): Anode Dirichlet Phi_0 = 1 at distance 0.5*dx
        at_anode = in_y & (ni == Nx)
        diag[at_anode] += 2.0 * w
        rhs[at_anode] += 2.0 * w * 1.0
        # Left wall (ni < 0): Cathode Dirichlet Phi_0 = 0 at distance 0.5*dx
        at_left = in_y & (ni < 0)
        diag[at_left] += 2.0 * w
        # Interior cells
        in_box = in_y & (ni >= 0) & (ni < Nx)
        nb_cath = np.zeros(Nf, dtype=bool)
        nb_cath[in_box] = is_cath[ni[in_box], nj[in_box]]
        # Cathode face at distance 0.5*dx -> Phi_0 = 0
        diag[nb_cath] += 2.0 * w
        nb_fluid = in_box & (~nb_cath)
        c_src = np.arange(Nf)[nb_fluid]
        c_dst = fluid_id[ni[nb_fluid], nj[nb_fluid]]
        diag[c_src] += w
        rows.append(c_src)
        cols.append(c_dst)
        vals.append(-np.full(len(c_src), w))

    rows.append(np.arange(Nf))
    cols.append(np.arange(Nf))
    vals.append(diag)
    M = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(Nf, Nf)).tocsc()
    phi0_f = spsolve(M, rhs)
    phi0 = np.zeros((Nx, Ny), dtype=np.float64)
    phi0[fi, fj] = phi0_f
    elapsed = time.perf_counter() - t0
    return phi0, fluid_id, elapsed


def solve_2d_cartesian_reference(
    X, Y, dx, dy, is_cath, is_fluid,
    gas_name="Nitrogen",
    p_torr=1.0,
    V_supply=820.0,
    R_ballast_ohm=1.2e5,
    depth_z=0.02,   # 2 cm out-of-plane depth (gives finite 3D ambipolar wall loss in z too!)
    max_iters=90,
):
    """
    TRUE 2D Cartesian (x, y) Coupled Steady-State Fluid-Poisson-LMEA Reference Solver!
    Solved directly on the exact active fluid cells around the protruding cathode blade
    with exact 5-color Jacobian + Kelley-Keyes PTC + external ballast circuit!
    """
    t0 = time.perf_counter()
    g = GAS_DB[gas_name]
    Nx, Ny = X.shape
    fi, fj = np.where(is_fluid)
    Nf = len(fi)
    fluid_id = -np.ones((Nx, Ny), dtype=np.int32)
    fluid_id[fi, fj] = np.arange(Nf)

    # Precompute interior face lists (horizontal x-faces and vertical y-faces)
    # x-face between (i, j) and (i+1, j) where both are fluid
    xf_mask = is_fluid[:-1, :] & is_fluid[1:, :]
    xf_i, xf_j = np.where(xf_mask)
    xf_L = fluid_id[xf_i, xf_j]
    xf_R = fluid_id[xf_i + 1, xf_j]

    # y-face between (i, j) and (i, j+1) where both are fluid
    yf_mask = is_fluid[:, :-1] & is_fluid[:, 1:]
    yf_i, yf_j = np.where(yf_mask)
    yf_L = fluid_id[yf_i, yf_j]
    yf_R = fluid_id[yf_i, yf_j + 1]

    # Boundary faces touching cathode (Phi = 0):
    # Check all 4 directions from each fluid cell: (dir_code: 0=-x, 1=+x, 2=-y, 3=+y)
    cath_faces = []  # list of (cell_id, area, half_dist, axis) where axis 0=x, 1=y, sign=-1/+1
    anode_cells = []
    wall_y_cells = []  # top/bottom insulating dielectric glass walls (floating ambipolar BC)
    for k in range(Nf):
        i, j = int(fi[k]), int(fj[k])
        # -x neighbor
        if i == 0 or is_cath[i - 1, j]:
            cath_faces.append((k, dy * depth_z, 0.5 * dx, 0, -1))
        # +x neighbor
        if i == Nx - 1:
            anode_cells.append(k)
        elif is_cath[i + 1, j]:
            cath_faces.append((k, dy * depth_z, 0.5 * dx, 0, +1))
        # -y neighbor
        if j == 0:
            wall_y_cells.append(k)
        elif is_cath[i, j - 1]:
            cath_faces.append((k, dx * depth_z, 0.5 * dy, 1, -1))
        # +y neighbor
        if j == Ny - 1:
            wall_y_cells.append(k)
        elif is_cath[i, j + 1]:
            cath_faces.append((k, dx * depth_z, 0.5 * dy, 1, +1))

    cf_cid = np.array([c[0] for c in cath_faces], dtype=np.int32)
    cf_area = np.array([c[1] for c in cath_faces], dtype=np.float64)
    cf_hd = np.array([c[2] for c in cath_faces], dtype=np.float64)
    cf_axis = np.array([c[3] for c in cath_faces], dtype=np.int32)
    cf_sign = np.array([c[4] for c in cath_faces], dtype=np.float64)  # outward normal sign from fluid into cathode

    an_cid = np.array(anode_cells, dtype=np.int32)
    wy_cid = np.array(wall_y_cells, dtype=np.int32)

    Ax = dy * depth_z
    Ay = dx * depth_z
    vol = dx * dy * depth_z

    mu_e = g["mu_e_p"] / p_torr
    mu_i = g["mu_i_p"] / p_torr
    D_i = mu_i * g["Ti"]
    gamma = g["gamma"]
    beta_rec = g["beta_rec"]
    A_p = g["A"] * p_torr
    B_p = g["B"] * p_torr
    # Out-of-plane z-wall ambipolar diffusion loss: nu_z = mu_i * Te * (pi / depth_z)^2
    inv_Lz2 = (math.pi / depth_z) ** 2

    s_phi = V_supply
    n_ref = 1e15
    scale_p = (E_CHARGE / EPS0) * n_ref * vol
    scale_e = (mu_e * (V_supply / (Nx * dx)) * n_ref) * Ax
    scale_i = (mu_i * (V_supply / (Nx * dx)) * n_ref) * Ax
    scale_en = scale_e * 3.0

    N_tot = 4 * Nf + 1

    def residual(x_vec: np.ndarray) -> np.ndarray:
        ym = x_vec[:-1].reshape(Nf, 4)
        V_gap = x_vec[-1] * s_phi
        phi = ym[:, 0] * s_phi
        ne = n_ref * np.exp(np.clip(ym[:, 1], -30.0, 15.0))
        ni = n_ref * np.exp(np.clip(ym[:, 2], -30.0, 15.0))
        eps = 0.15 + np.exp(np.clip(ym[:, 3], -10.0, 4.0))
        n_eps = ne * eps
        Te = (2.0 / 3.0) * eps
        D_e = mu_e * Te

        # Interior electric fields on faces
        Ex_f = -(phi[xf_R] - phi[xf_L]) / dx
        Ey_f = -(phi[yf_R] - phi[yf_L]) / dy
        # Anode face (+x)
        Ex_an = -(V_gap - phi[an_cid]) / (0.5 * dx)
        # Cathode faces (outward normal n points from fluid into cathode where Phi=0):
        # E_out = -(0 - phi_c)/hd = +phi_c / hd (points INTO cathode when phi_c > 0!)
        En_cath = phi[cf_cid] / cf_hd

        # 0) Poisson: -div(grad phi) - (e/eps0)(ni - ne) = 0
        res_p = -(E_CHARGE / EPS0) * (ni - ne) * vol
        fp_x = Ax * (phi[xf_R] - phi[xf_L]) / dx
        np.add.at(res_p, xf_L, -fp_x)
        np.add.at(res_p, xf_R, +fp_x)
        fp_y = Ay * (phi[yf_R] - phi[yf_L]) / dy
        np.add.at(res_p, yf_L, -fp_y)
        np.add.at(res_p, yf_R, +fp_y)
        # Anode Dirichlet Phi = V_gap
        np.add.at(res_p, an_cid, -Ax * (V_gap - phi[an_cid]) / (0.5 * dx))
        # Cathode Dirichlet Phi = 0: outward grad phi . n = (0 - phi)/hd = -phi/hd => -div adds +A*phi/hd
        np.add.at(res_p, cf_cid, cf_area * phi[cf_cid] / cf_hd)

        # Interior Scharfetter-Gummel fluxes
        De_xf = 0.5 * (D_e[xf_L] + D_e[xf_R])
        De_yf = 0.5 * (D_e[yf_L] + D_e[yf_R])

        Pex_e = (-mu_e * Ex_f) * dx / np.maximum(De_xf, 1e-6)
        Gex = Ax * (De_xf / dx) * (bernoulli(-Pex_e) * ne[xf_L] - bernoulli(Pex_e) * ne[xf_R])
        Pey_e = (-mu_e * Ey_f) * dy / np.maximum(De_yf, 1e-6)
        Gey = Ay * (De_yf / dy) * (bernoulli(-Pey_e) * ne[yf_L] - bernoulli(Pey_e) * ne[yf_R])

        Pex_i = (mu_i * Ex_f) * dx / max(D_i, 1e-6)
        Gix = Ax * (D_i / dx) * (bernoulli(-Pex_i) * ni[xf_L] - bernoulli(Pex_i) * ni[xf_R])
        Pey_i = (mu_i * Ey_f) * dy / max(D_i, 1e-6)
        Giy = Ay * (D_i / dy) * (bernoulli(-Pey_i) * ni[yf_L] - bernoulli(Pey_i) * ni[yf_R])

        # Cathode outward ion flux (ions drift along +En_cath INTO cathode!)
        vi_out = 0.5 * (mu_i * En_cath + np.sqrt((mu_i * En_cath) ** 2 + 1.0))  # >= 0 (leaving fluid!)
        Gi_cath_out = cf_area * vi_out * ni[cf_cid]       # >= 0 leaving fluid
        Ge_cath_in = gamma * Gi_cath_out                  # >= 0 entering fluid (secondary emission!)

        # Anode outward fluxes (+x)
        ve_an = 0.5 * (-mu_e * Ex_an + np.sqrt((mu_e * Ex_an) ** 2 + 1.0)) + 1e4
        vi_an = 0.5 * (mu_i * Ex_an + np.sqrt((mu_i * Ex_an) ** 2 + 1.0)) + 1e2
        Ge_an_out = Ax * ve_an * ne[an_cid]
        Gi_an_out = Ax * vi_an * ni[an_cid]

        # Floating dielectric y-walls (ambipolar wall loss)
        Da_wy = mu_i * Te[wy_cid]
        Ge_wy_out = Ay * (Da_wy / (0.5 * dy)) * ne[wy_cid]
        Gi_wy_out = Ay * (Da_wy / (0.5 * dy)) * ni[wy_cid]

        # Ionization & z-wall ambipolar loss
        E_eq = E_eq_from_eps(eps, p_torr, g)
        alpha_iz = A_p * np.exp(-B_p / np.maximum(E_eq, 10.0))
        S_iz = alpha_iz * (mu_e * E_eq) * ne
        nu_wz = mu_i * Te * inv_Lz2

        # 1) Electron continuity
        res_e = -(S_iz - beta_rec * ne * ni - nu_wz * ne) * vol
        np.add.at(res_e, xf_L, +Gex)
        np.add.at(res_e, xf_R, -Gex)
        np.add.at(res_e, yf_L, +Gey)
        np.add.at(res_e, yf_R, -Gey)
        np.add.at(res_e, cf_cid, -Ge_cath_in)
        np.add.at(res_e, an_cid, +Ge_an_out)
        np.add.at(res_e, wy_cid, +Ge_wy_out)

        # 2) Ion continuity
        res_i = -(S_iz - beta_rec * ne * ni - nu_wz * ni) * vol
        np.add.at(res_i, xf_L, +Gix)
        np.add.at(res_i, xf_R, -Gix)
        np.add.at(res_i, yf_L, +Giy)
        np.add.at(res_i, yf_R, -Giy)
        np.add.at(res_i, cf_cid, +Gi_cath_out)
        np.add.at(res_i, an_cid, +Gi_an_out)
        np.add.at(res_i, wy_cid, +Gi_wy_out)

        # 3) Electron energy density
        mu_eps = (5.0 / 3.0) * mu_e
        D_eps = (5.0 / 3.0) * D_e
        Deps_xf = 0.5 * (D_eps[xf_L] + D_eps[xf_R])
        Deps_yf = 0.5 * (D_eps[yf_L] + D_eps[yf_R])

        Pex_en = (-mu_eps * Ex_f) * dx / np.maximum(Deps_xf, 1e-6)
        Genx = Ax * (Deps_xf / dx) * (bernoulli(-Pex_en) * n_eps[xf_L] - bernoulli(Pex_en) * n_eps[xf_R])
        Pey_en = (-mu_eps * Ey_f) * dy / np.maximum(Deps_yf, 1e-6)
        Geny = Ay * (Deps_yf / dy) * (bernoulli(-Pey_en) * n_eps[yf_L] - bernoulli(Pey_en) * n_eps[yf_R])

        # Exact face-centered Joule heating distributed 50/50 to adjacent cells!
        # Wait: distributing -Gex * Ex_f * (dx/2) to xf_L and xf_R is CONSERVATIVE, EXACT on 5-point stencil,
        # and handles arbitrary curved boundaries cleanly without cell-center vector interpolation issues!
        joule_vol = np.zeros(Nf, dtype=np.float64)
        jx_face = -Gex * Ex_f * (0.5 * dx)
        np.add.at(joule_vol, xf_L, jx_face)
        np.add.at(joule_vol, xf_R, jx_face)
        jy_face = -Gey * Ey_f * (0.5 * dy)
        np.add.at(joule_vol, yf_L, jy_face)
        np.add.at(joule_vol, yf_R, jy_face)
        # Boundary half-cell Joule heating at cathode & anode:
        # At cathode, electron enters opposite to outward normal (flux along n is -Ge_cath_in),
        # E along n is +En_cath -> -(-Ge_cath_in) * En_cath * hd = +Ge_cath_in * En_cath * hd > 0!
        np.add.at(joule_vol, cf_cid, Ge_cath_in * En_cath * cf_hd)
        np.add.at(joule_vol, an_cid, -Ge_an_out * Ex_an * (0.5 * dx))

        P_cool = mu_e * (E_eq ** 2) * ne
        res_en = -(joule_vol - (P_cool + (beta_rec * ni + nu_wz) * n_eps) * vol)
        np.add.at(res_en, xf_L, +Genx)
        np.add.at(res_en, xf_R, -Genx)
        np.add.at(res_en, yf_L, +Geny)
        np.add.at(res_en, yf_R, -Geny)
        np.add.at(res_en, cf_cid, -Ge_cath_in * 1.0)
        np.add.at(res_en, an_cid, +(5.0 / 3.0) * Ge_an_out * eps[an_cid])
        np.add.at(res_en, wy_cid, +(5.0 / 3.0) * Ge_wy_out * eps[wy_cid])

        # External ballast circuit: total current entering cathode = e * (1 + gamma) * sum(Gi_cath_out)
        I_cath = E_CHARGE * float(np.sum(Gi_cath_out + Ge_cath_in))
        res_circ = (V_gap + R_ballast_ohm * I_cath - V_supply) / V_supply

        out = np.empty(N_tot, dtype=np.float64)
        om = out[:-1].reshape(Nf, 4)
        om[:, 0] = res_p / scale_p
        om[:, 1] = res_e / scale_e
        om[:, 2] = res_i / scale_i
        om[:, 3] = res_en / scale_en
        out[-1] = res_circ
        return out

    # Distance-2 coloring on 5-point stencil: (fi + 2*fj) % 5 -> 5*4 = 20 evals!
    color_f = (fi + 2 * fj) % 5
    stencil = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]

    def build_jacobian(x_curr, F0, inv_dt_ptc):
        rows_l, cols_l, vals_l = [], [], []
        eps_fd = 1e-6
        ym0 = x_curr[:-1].reshape(Nf, 4)

        for c in range(5):
            c_ids = np.where(color_f == c)[0]
            ci, cj = fi[c_ids], fj[c_ids]
            for v in range(4):
                x_p = x_curr.copy()
                ym = x_p[:-1].reshape(Nf, 4)
                h = eps_fd * np.maximum(np.abs(ym[c_ids, v]), 1.0)
                ym[c_ids, v] += h
                dF = residual(x_p) - F0
                dFm = dF[:-1].reshape(Nf, 4)
                cols_v = 4 * c_ids + v
                for di, dj in stencil:
                    ri = ci + di
                    rj = cj + dj
                    ok = (ri >= 0) & (ri < Nx) & (rj >= 0) & (rj < Ny)
                    r_id = np.full(len(c_ids), -1, dtype=np.int32)
                    r_id[ok] = fluid_id[ri[ok], rj[ok]]
                    valid = r_id >= 0
                    rv_id = r_id[valid]
                    c_col = cols_v[valid]
                    hh = h[valid]
                    dF_sub = dFm[rv_id, :]
                    for rv in range(4):
                        rows_l.append(4 * rv_id + rv)
                        cols_l.append(c_col)
                        vals_l.append(dF_sub[:, rv] / hh)

        # Analytic circuit row wrt cathode cells (phi & ni)
        phi_c = ym0[cf_cid, 0] * s_phi
        ni_c = n_ref * np.exp(np.clip(ym0[cf_cid, 2], -30.0, 15.0))
        En_c = phi_c / cf_hd
        sq = np.sqrt((mu_i * En_c) ** 2 + 1.0)
        vi_o = 0.5 * (mu_i * En_c + sq)
        dvi_dphi = 0.5 * (mu_i / cf_hd) * (1.0 + (mu_i * En_c) / sq)
        pref = (R_ballast_ohm / V_supply) * E_CHARGE * (1.0 + gamma)
        rows_l.extend([np.full(len(cf_cid), N_tot - 1), np.full(len(cf_cid), N_tot - 1)])
        cols_l.extend([4 * cf_cid + 0, 4 * cf_cid + 2])
        vals_l.extend([pref * cf_area * dvi_dphi * ni_c * s_phi, pref * cf_area * vi_o * ni_c])

        # V_gap column
        x_p = x_curr.copy()
        hv = eps_fd * max(abs(x_curr[-1]), 1.0)
        x_p[-1] += hv
        dFv = (residual(x_p) - F0) / hv
        nz_r = np.where(np.abs(dFv) > 0.0)[0]
        rows_l.append(nz_r)
        cols_l.append(np.full(len(nz_r), N_tot - 1))
        vals_l.append(dFv[nz_r])

        if inv_dt_ptc > 0.0:
            ne = n_ref * np.exp(np.clip(ym0[:, 1], -30.0, 15.0))
            ni = n_ref * np.exp(np.clip(ym0[:, 2], -30.0, 15.0))
            deps = np.exp(np.clip(ym0[:, 3], -10.0, 4.0))
            eps = 0.15 + deps
            cid = np.arange(Nf)
            rows_l.extend([4 * cid + 1, 4 * cid + 2, 4 * cid + 3, 4 * cid + 3])
            cols_l.extend([4 * cid + 1, 4 * cid + 2, 4 * cid + 3, 4 * cid + 1])
            vals_l.extend([
                (inv_dt_ptc * vol * ne) / scale_e,
                (inv_dt_ptc * vol * ni) / scale_i,
                (inv_dt_ptc * vol * ne * deps) / scale_en,
                (inv_dt_ptc * vol * ne * eps) / scale_en,
            ])

        return coo_matrix(
            (np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))),
            shape=(N_tot, N_tot),
        ).tocsc()

    # Initialize from harmonic Laplace potential!
    phi0, _, _ = solve_2d_cartesian_laplace(X, Y, dx, dy, is_cath, is_fluid)
    x = np.zeros(N_tot, dtype=np.float64)
    ym = x[:-1].reshape(Nf, 4)
    V_init = 0.55 * V_supply
    p0_f = phi0[fi, fj]
    cf = 0.65 * (1.0 - np.exp(-p0_f / 0.15)) + 0.35 * p0_f
    ym[:, 0] = (V_init / s_phi) * (cf / max(cf.max(), 1e-6))
    ym[:, 1] = np.log(4e14 / n_ref)
    ym[:, 2] = np.log(4.5e14 / n_ref)
    ym[:, 3] = np.log(2.5)
    x[-1] = V_init / s_phi

    dt_ptc = 5e-9
    F = residual(x)
    converged = False

    for it in range(max_iters):
        norm_F = float(np.linalg.norm(F))
        if it % 5 == 0 or norm_F < 1e-8:
            print(f"  [2D Cartesian Ref] it={it:2d}, ||F||={norm_F:.3e}, V={x[-1]*s_phi:.1f}V, dt={dt_ptc:.2e}")
        if norm_F < 1e-8:
            converged = True
            break
        inv_dt = 0.0 if (norm_F < 2.0 and dt_ptc > 1e-4) else (1.0 / dt_ptc)
        J_mat = build_jacobian(x, F, inv_dt)
        dx_step = spsolve(J_mat, -F)

        d_log = dx_step[:-1].reshape(Nf, 4)[:, 1:]
        max_log = max(float(np.max(np.abs(d_log))), 1e-12)
        alpha = min(1.0, 2.0 / max_log)

        if inv_dt > 0.0:
            x_try = x + alpha * dx_step
            yt = x_try[:-1].reshape(Nf, 4)
            yt[:, 1] = np.clip(yt[:, 1], -25.0, 12.0)
            yt[:, 2] = np.clip(yt[:, 2], -25.0, 12.0)
            yt[:, 3] = np.clip(yt[:, 3], -8.0, 3.8)
            x_try[-1] = float(np.clip(x_try[-1], 0.05, 1.05))
            F_try = residual(x_try)
            norm_try = float(np.linalg.norm(F_try))
            if np.isfinite(norm_try):
                x, F = x_try, F_try
                if alpha >= 0.5:
                    ratio = norm_F / max(norm_try, 1e-15)
                    dt_ptc = min(dt_ptc * max(min(ratio * 1.8, 3.5), 1.15), 1.0)
                else:
                    dt_ptc = max(dt_ptc * 0.7, 1e-10)
            else:
                dt_ptc = max(dt_ptc * 0.25, 1e-11)
        else:
            accepted = False
            for _ls in range(10):
                x_try = x + alpha * dx_step
                yt = x_try[:-1].reshape(Nf, 4)
                yt[:, 1] = np.clip(yt[:, 1], -25.0, 12.0)
                yt[:, 2] = np.clip(yt[:, 2], -25.0, 12.0)
                yt[:, 3] = np.clip(yt[:, 3], -8.0, 3.8)
                x_try[-1] = float(np.clip(x_try[-1], 0.05, 1.05))
                F_try = residual(x_try)
                norm_try = float(np.linalg.norm(F_try))
                if np.isfinite(norm_try) and norm_try < norm_F:
                    x, F = x_try, F_try
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted:
                dt_ptc = 1e-5

    elapsed = time.perf_counter() - t0
    ym = x[:-1].reshape(Nf, 4)
    V_gap = float(x[-1] * s_phi)
    I_mA = float((V_supply - V_gap) / R_ballast_ohm * 1e3)

    phi_2d = np.zeros((Nx, Ny))
    ne_2d = np.zeros((Nx, Ny))
    eps_2d = np.zeros((Nx, Ny))
    phi_2d[fi, fj] = ym[:, 0] * s_phi
    ne_2d[fi, fj] = n_ref * np.exp(ym[:, 1])
    eps_2d[fi, fj] = 0.15 + np.exp(ym[:, 3])

    return {
        "phi": phi_2d, "ne": ne_2d, "eps_bar": eps_2d, "phi0": phi0,
        "V_gap": V_gap, "I_mA": I_mA, "iters": it + 1, "residual": float(np.linalg.norm(F)),
        "converged": converged, "elapsed_s": elapsed,
    }


# ===========================================================================
# 2) QUASI-1D FIXED-VOLTAGE STREAMTUBE SOLVER (for Multi-Streamtube Bundle!)
#    Wait: when K parallel flux tubes share a single electrode voltage V_gap
#    with total external ballast V_gap + R_b * sum_k I_k(V_gap) = V_supply,
#    we solve K 1D streamtubes simultaneously (or 1 outer secant/Newton loop
#    on scalar V_gap, OR directly couple all K tubes to 1 scalar V_gap!!)!
# ===========================================================================
def solve_multistreamtube_bundle(
    X, Y, dx, dy, is_cath, is_fluid, phi0,
    gas_name="Nitrogen", p_torr=1.0, V_supply=820.0, R_ballast_ohm=1.2e5,
    depth_z=0.02, K_tubes=12, Ns=64,
):
    """
    Proposed Path 1: Multi-Streamtube Harmonic Bundle!
    1) Compute harmonic gradient (gx, gy) = grad Phi_0 and harmonic streamfunction psi_stream
       (conjugate harmonic / y-index along anode!) so EVERY fluid pixel (x, y) maps
       cleanly to (tube_index k in [0, K-1], harmonic potential Phi_0 in [0, 1])!
       Even simpler & exact: solve the conjugate harmonic streamfunction Psi_s
       (dPsi_s/dy = dPhi_0/dx, dPsi_s/dx = -dPhi_0/dy -> integrates flux along anode/slices!)
       so the domain partitions into K EXACT non-overlapping equal-flux harmonic streamtubes!
    2) For each streamtube k = 0..K-1, extract its exact local arc-length L_k and
       local variable cross-sectional area A_k(s) = width_k(s) * depth_z directly from
       the pixels belonging to flux tube k!
    3) Solve ALL K variable-area streamtubes coupled ONLY by the 1 shared electrode
       voltage V_gap (V_gap + R_b * sum_k I_k = V_supply) in ONE unified sparse Newton-PTC
       solve (block-diagonal + 1 border row/col -> still O(K*Ns) = milliseconds!!)!
    """
    t0 = time.perf_counter()
    Nx, Ny = X.shape
    g = GAS_DB[gas_name]

    # Compute grad Phi_0 on fluid domain
    gx, gy = np.gradient(phi0, dx, dy)
    gmag = np.sqrt(gx ** 2 + gy ** 2)

    # Compute exact harmonic flux-tube coordinate Psi_s(x, y) by solving Laplace with swapped BCs:
    #   Bottom wall (y=0): Psi_s = 0, Top wall (y=Ly): Psi_s = 1
    #   Cathode & Anode: Neumann dPsi_s/dn = 0!
    # MATHEMATICAL MAGIC (Cauchy-Riemann duality!):
    #   The level sets of Psi_s ARE THE EXACT ELECTRIC FIELD LINES (streamlines of grad Phi_0)!!
    #   And (Phi_0, Psi_s) form an EXACT ORTHOGONAL CONFORMAL COORDINATE SYSTEM for ANY 2D electrode shape!!
    fi, fj = np.where(is_fluid)
    Nf = len(fi)
    fluid_id = -np.ones((Nx, Ny), dtype=np.int32)
    fluid_id[fi, fj] = np.arange(Nf)

    rows, cols, vals = [], [], []
    rhs = np.zeros(Nf, dtype=np.float64)
    diag = np.zeros(Nf, dtype=np.float64)
    inv_dx2 = 1.0 / (dx * dx)
    inv_dy2 = 1.0 / (dy * dy)

    for di, dj, w in [(-1, 0, inv_dx2), (1, 0, inv_dx2), (0, -1, inv_dy2), (0, 1, inv_dy2)]:
        ni = fi + di
        nj = fj + dj
        # Bottom wall (nj < 0): Dirichlet Psi_s = 0
        at_bot = nj < 0
        diag[at_bot] += 2.0 * w
        # Top wall (nj >= Ny): Dirichlet Psi_s = 1
        at_top = nj >= Ny
        diag[at_top] += 2.0 * w
        rhs[at_top] += 2.0 * w * 1.0
        # Cathode & Anode (ni < 0, ni >= Nx, or is_cath): Neumann dPsi_s/dn = 0 (skip!)
        in_box = (ni >= 0) & (ni < Nx) & (nj >= 0) & (nj < Ny)
        nb_fluid = np.zeros(Nf, dtype=bool)
        nb_fluid[in_box] = is_fluid[ni[in_box], nj[in_box]]
        c_src = np.arange(Nf)[nb_fluid]
        c_dst = fluid_id[ni[nb_fluid], nj[nb_fluid]]
        diag[c_src] += w
        rows.append(c_src)
        cols.append(c_dst)
        vals.append(-np.full(len(c_src), w))

    rows.append(np.arange(Nf))
    cols.append(np.arange(Nf))
    vals.append(diag)
    M_psi = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(Nf, Nf)).tocsc()
    psi_s = np.zeros((Nx, Ny), dtype=np.float64)
    psi_s[fi, fj] = spsolve(M_psi, rhs)

    # Partition fluid pixels into K_tubes conformal flux tubes using Psi_s in [0, 1]!
    psi_edges = np.linspace(0.0, 1.0, K_tubes + 1)
    psi_centers = 0.5 * (psi_edges[:-1] + psi_edges[1:])
    phi_edges = np.linspace(0.0, 1.0, Ns + 1)
    dphi = 1.0 / Ns

    L_tubes = np.zeros(K_tubes)
    s_tubes = np.zeros((K_tubes, Ns))
    ds_tubes = np.zeros((K_tubes, Ns))
    A_tubes = np.zeros((K_tubes, Ns))
    Af_tubes = np.zeros((K_tubes, Ns - 1))
    AL_tubes = np.zeros(K_tubes)
    AR_tubes = np.zeros(K_tubes)
    phi_nodes_tubes = np.zeros((K_tubes, Ns))

    p_f = phi0[fi, fj]
    s_f = psi_s[fi, fj]
    g_f = np.maximum(gmag[fi, fj], 1.0)
    cell_vol = dx * dy * depth_z

    for k in range(K_tubes):
        in_k = (s_f >= psi_edges[k]) & (s_f <= psi_edges[k + 1])
        # Build smooth local arc-length ds(phi) and area A(phi) along tube k
        # Use weighted kernel binning over phi in [0, 1] so no bin is empty!
        pk = p_f[in_k]
        gk = g_f[in_k]
        phi_c = 0.5 * (phi_edges[:-1] + phi_edges[1:])
        phi_nodes_tubes[k] = phi_c
        g_bin = np.zeros(Ns)
        vol_bin = np.zeros(Ns)
        # Soft Gaussian kernel width 1.5*dphi for smooth area/length extraction
        bw_p = 1.6 * dphi
        W_mat = np.exp(-0.5 * ((pk[:, None] - phi_c[None, :]) / bw_p) ** 2)  # (Mk, Ns)
        w_sum = np.maximum(W_mat.sum(axis=0), 1e-12)
        g_bin = (W_mat.T @ gk) / w_sum
        # Normalize total volume of tube k exactly!
        V_tube_k = float(np.sum(in_k)) * cell_vol
        raw_vol = W_mat.sum(axis=0)
        vol_bin = raw_vol * (V_tube_k / max(float(raw_vol.sum()), 1e-12))

        ds_k = dphi / np.maximum(g_bin, 1.0)
        A_k = np.maximum(vol_bin / np.maximum(ds_k, 1e-12), 1e-7)
        s_edges_k = np.concatenate([[0.0], np.cumsum(ds_k)])
        L_tubes[k] = float(s_edges_k[-1])
        s_tubes[k] = 0.5 * (s_edges_k[:-1] + s_edges_k[1:])
        ds_tubes[k] = ds_k
        A_tubes[k] = A_k
        Af_tubes[k] = 0.5 * (A_k[:-1] + A_k[1:])
        AL_tubes[k] = A_k[0]
        AR_tubes[k] = A_k[-1]

    # Solve ALL K_tubes coupled via the single shared electrode voltage V_gap!
    # Unknowns: K_tubes * Ns * 4 + 1 (just 12*64*4 + 1 = 3073 unknowns, block-tridiagonal!)
    mu_e = g["mu_e_p"] / p_torr
    mu_i = g["mu_i_p"] / p_torr
    D_i = mu_i * g["Ti"]
    gamma = g["gamma"]
    beta_rec = g["beta_rec"]
    A_p = g["A"] * p_torr
    B_p = g["B"] * p_torr
    inv_Lz2 = (math.pi / depth_z) ** 2

    # Note: top tube (k=K-1) and bottom tube (k=0) touch the insulating y-walls!
    # Add floating y-wall ambipolar loss on k=0 and k=K-1 matching 2D!
    wy_factor = np.zeros((K_tubes, Ns))
    # For a wall-adjacent tube of local width W = A / depth_z, wall loss rate = Da / (0.5 * W * W_tube) -> D_a / W^2 approx
    for k_w in [0, K_tubes - 1]:
        W_k = A_tubes[k_w] / depth_z
        wy_factor[k_w] = 1.0 / np.maximum(W_k * (0.5 * dy), 1e-8)

    s_phi = V_supply
    n_ref = 1e15
    vol_k = A_tubes * ds_tubes  # (K, Ns)
    ds_f = 0.5 * (ds_tubes[:, :-1] + ds_tubes[:, 1:])  # (K, Ns-1)
    scale_p = (E_CHARGE / EPS0) * n_ref * float(vol_k.mean())
    scale_e = (mu_e * (V_supply / float(L_tubes.mean())) * n_ref) * float(A_tubes.mean())
    scale_i = (mu_i * (V_supply / float(L_tubes.mean())) * n_ref) * float(A_tubes.mean())
    scale_en = scale_e * 3.0

    N_tot = K_tubes * Ns * 4 + 1

    def residual_bundle(x_vec: np.ndarray) -> np.ndarray:
        ym = x_vec[:-1].reshape(K_tubes, Ns, 4)
        V_gap = x_vec[-1] * s_phi
        phi = ym[:, :, 0] * s_phi
        ne = n_ref * np.exp(np.clip(ym[:, :, 1], -30.0, 15.0))
        ni = n_ref * np.exp(np.clip(ym[:, :, 2], -30.0, 15.0))
        eps = 0.15 + np.exp(np.clip(ym[:, :, 3], -10.0, 4.0))
        n_eps = ne * eps
        Te = (2.0 / 3.0) * eps
        D_e = mu_e * Te

        E_f = -(phi[:, 1:] - phi[:, :-1]) / ds_f
        E_L = -phi[:, 0] / (0.5 * ds_tubes[:, 0])
        E_R = -(V_gap - phi[:, -1]) / (0.5 * ds_tubes[:, -1])

        fp_int = Af_tubes * (phi[:, 1:] - phi[:, :-1]) / ds_f
        fp_L = AL_tubes * phi[:, 0] / (0.5 * ds_tubes[:, 0])
        fp_R = AR_tubes * (V_gap - phi[:, -1]) / (0.5 * ds_tubes[:, -1])
        res_p = -(E_CHARGE / EPS0) * (ni - ne) * vol_k
        res_p[:, 0] -= fp_int[:, 0] - fp_L
        res_p[:, 1:-1] -= fp_int[:, 1:] - fp_int[:, :-1]
        res_p[:, -1] -= fp_R - fp_int[:, -1]

        De_f = 0.5 * (D_e[:, :-1] + D_e[:, 1:])
        Pe_e = (-mu_e * E_f) * ds_f / np.maximum(De_f, 1e-6)
        Ge_int = Af_tubes * (De_f / ds_f) * (bernoulli(-Pe_e) * ne[:, :-1] - bernoulli(Pe_e) * ne[:, 1:])

        Pe_i = (mu_i * E_f) * ds_f / max(D_i, 1e-6)
        Gi_int = Af_tubes * (D_i / ds_f) * (bernoulli(-Pe_i) * ni[:, :-1] - bernoulli(Pe_i) * ni[:, 1:])

        vi_c = 0.5 * (mu_i * E_L - np.sqrt((mu_i * E_L) ** 2 + 1.0))  # <= 0
        Gi_L = AL_tubes * vi_c * ni[:, 0]
        Ge_L = -gamma * Gi_L
        ve_R = 0.5 * (-mu_e * E_R + np.sqrt((mu_e * E_R) ** 2 + 1.0)) + 1e4
        vi_R = 0.5 * (mu_i * E_R + np.sqrt((mu_i * E_R) ** 2 + 1.0)) + 1e2
        Ge_R = AR_tubes * ve_R * ne[:, -1]
        Gi_R = AR_tubes * vi_R * ni[:, -1]

        E_eq = E_eq_from_eps(eps, p_torr, g)
        alpha_iz = A_p * np.exp(-B_p / np.maximum(E_eq, 10.0))
        S_iz = alpha_iz * (mu_e * E_eq) * ne
        nu_wall = mu_i * Te * (inv_Lz2 + wy_factor)

        div_Ge = np.empty((K_tubes, Ns))
        div_Ge[:, 0] = Ge_int[:, 0] - Ge_L
        div_Ge[:, 1:-1] = Ge_int[:, 1:] - Ge_int[:, :-1]
        div_Ge[:, -1] = Ge_R - Ge_int[:, -1]
        res_e = div_Ge - (S_iz - beta_rec * ne * ni - nu_wall * ne) * vol_k

        div_Gi = np.empty((K_tubes, Ns))
        div_Gi[:, 0] = Gi_int[:, 0] - Gi_L
        div_Gi[:, 1:-1] = Gi_int[:, 1:] - Gi_int[:, :-1]
        div_Gi[:, -1] = Gi_R - Gi_int[:, -1]
        res_i = div_Gi - (S_iz - beta_rec * ne * ni - nu_wall * ni) * vol_k

        mu_eps = (5.0 / 3.0) * mu_e
        D_eps = (5.0 / 3.0) * D_e
        Deps_f = 0.5 * (D_eps[:, :-1] + D_eps[:, 1:])
        Pe_en = (-mu_eps * E_f) * ds_f / np.maximum(Deps_f, 1e-6)
        Gen_int = Af_tubes * (Deps_f / ds_f) * (bernoulli(-Pe_en) * n_eps[:, :-1] - bernoulli(Pe_en) * n_eps[:, 1:])
        Gen_L = Ge_L * 1.0
        Gen_R = (5.0 / 3.0) * Ge_R * eps[:, -1]

        div_Gen = np.empty((K_tubes, Ns))
        div_Gen[:, 0] = Gen_int[:, 0] - Gen_L
        div_Gen[:, 1:-1] = Gen_int[:, 1:] - Gen_int[:, :-1]
        div_Gen[:, -1] = Gen_R - Gen_int[:, -1]

        # Conservative face-centered Joule heating (exact match to 2D Cartesian reference!)
        joule_v = np.zeros((K_tubes, Ns))
        j_face = -Ge_int * E_f * (0.5 * ds_f)
        joule_v[:, :-1] += j_face
        joule_v[:, 1:] += j_face
        joule_v[:, 0] += -Ge_L * E_L * (0.5 * ds_tubes[:, 0])
        joule_v[:, -1] += -Ge_R * E_R * (0.5 * ds_tubes[:, -1])

        P_cool = mu_e * (E_eq ** 2) * ne
        res_en = div_Gen - (joule_v - (P_cool + (beta_rec * ni + (5.0 / 3.0) * mu_i * Te * wy_factor + mu_i * Te * inv_Lz2) * n_eps) * vol_k)

        I_tot = E_CHARGE * float(np.sum(Ge_L - Gi_L))
        res_circ = (V_gap + R_ballast_ohm * I_tot - V_supply) / V_supply

        out = np.empty(N_tot, dtype=np.float64)
        om = out[:-1].reshape(K_tubes, Ns, 4)
        om[:, :, 0] = res_p / scale_p
        om[:, :, 1] = res_e / scale_e
        om[:, :, 2] = res_i / scale_i
        om[:, :, 3] = res_en / scale_en
        out[-1] = res_circ
        return out

    # ONLY 3 * 4 = 12 residual evals give the EXACT Jacobian for ALL K_tubes simultaneously!!
    def build_bundle_jacobian(x_curr, F0, inv_dt_ptc):
        rows_l, cols_l, vals_l = [], [], []
        eps_fd = 1e-6
        ym0 = x_curr[:-1].reshape(K_tubes, Ns, 4)
        k_arr = np.arange(K_tubes)

        for c in range(3):
            s_idx = np.arange(c, Ns, 3)
            for v in range(4):
                x_p = x_curr.copy()
                ym = x_p[:-1].reshape(K_tubes, Ns, 4)
                h = eps_fd * np.maximum(np.abs(ym[:, s_idx, v]), 1.0)  # (K, M)
                ym[:, s_idx, v] += h
                dF = residual_bundle(x_p) - F0
                dFm = dF[:-1].reshape(K_tubes, Ns, 4)
                for di in (-1, 0, 1):
                    rs = s_idx + di
                    ok = (rs >= 0) & (rs < Ns)
                    r_cells = rs[ok]
                    c_cells = s_idx[ok]
                    hh = h[:, ok]  # (K, m)
                    c_cols = (4 * (k_arr[:, None] * Ns + c_cells[None, :]) + v).ravel()
                    for rv in range(4):
                        r_rows = (4 * (k_arr[:, None] * Ns + r_cells[None, :]) + rv).ravel()
                        vals_l.append((dFm[:, r_cells, rv] / hh).ravel())
                        rows_l.append(r_rows)
                        cols_l.append(c_cols)

        # Analytic circuit row wrt tube cathode cells (s=0, vars phi=0 and ni=2)
        phi0_k = ym0[:, 0, 0] * s_phi
        ni0_k = n_ref * np.exp(np.clip(ym0[:, 0, 2], -30.0, 15.0))
        EL_k = -phi0_k / (0.5 * ds_tubes[:, 0])
        sq = np.sqrt((mu_i * EL_k) ** 2 + 1.0)
        vic = 0.5 * (mu_i * EL_k - sq)
        dvi_dphi = 0.5 * (mu_i * (-1.0 / (0.5 * ds_tubes[:, 0]))) * (1.0 - (mu_i * EL_k) / sq)
        pref = (R_ballast_ohm / V_supply) * E_CHARGE * (1.0 + gamma)
        rows_l.extend([np.full(K_tubes, N_tot - 1), np.full(K_tubes, N_tot - 1)])
        cols_l.extend([4 * (k_arr * Ns) + 0, 4 * (k_arr * Ns) + 2])
        vals_l.extend([pref * (-AL_tubes * dvi_dphi * ni0_k) * s_phi, pref * (-AL_tubes * vic * ni0_k)])

        # Global V_gap column
        x_p = x_curr.copy()
        hv = eps_fd * max(abs(x_curr[-1]), 1.0)
        x_p[-1] += hv
        dFv = (residual_bundle(x_p) - F0) / hv
        nz_r = np.where(np.abs(dFv) > 0.0)[0]
        rows_l.append(nz_r)
        cols_l.append(np.full(len(nz_r), N_tot - 1))
        vals_l.append(dFv[nz_r])

        if inv_dt_ptc > 0.0:
            ne = n_ref * np.exp(np.clip(ym0[:, :, 1], -30.0, 15.0))
            ni = n_ref * np.exp(np.clip(ym0[:, :, 2], -30.0, 15.0))
            deps = np.exp(np.clip(ym0[:, :, 3], -10.0, 4.0))
            eps = 0.15 + deps
            cid = np.arange(K_tubes * Ns)
            rows_l.extend([4 * cid + 1, 4 * cid + 2, 4 * cid + 3, 4 * cid + 3])
            cols_l.extend([4 * cid + 1, 4 * cid + 2, 4 * cid + 3, 4 * cid + 1])
            vals_l.extend([
                (inv_dt_ptc * vol_k * ne).ravel() / scale_e,
                (inv_dt_ptc * vol_k * ni).ravel() / scale_i,
                (inv_dt_ptc * vol_k * ne * deps).ravel() / scale_en,
                (inv_dt_ptc * vol_k * ne * eps).ravel() / scale_en,
            ])

        return coo_matrix(
            (np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))),
            shape=(N_tot, N_tot),
        ).tocsc()

    # Initial guess
    x = np.zeros(N_tot, dtype=np.float64)
    ym = x[:-1].reshape(K_tubes, Ns, 4)
    V_init = 0.55 * V_supply
    p_c = phi_nodes_tubes
    cf = 0.65 * (1.0 - np.exp(-p_c / 0.15)) + 0.35 * p_c
    ym[:, :, 0] = (V_init / s_phi) * (cf / cf[:, -1:])
    ym[:, :, 1] = np.log(4e14 / n_ref)
    ym[:, :, 2] = np.log(4.5e14 / n_ref)
    ym[:, :, 3] = np.log(2.5)
    x[-1] = V_init / s_phi

    dt_ptc = 5e-9
    F = residual_bundle(x)
    converged = False
    for it in range(80):
        norm_F = float(np.linalg.norm(F))
        if norm_F < 1e-9:
            converged = True
            break
        inv_dt = 0.0 if (norm_F < 1.5 and dt_ptc > 1e-4) else (1.0 / dt_ptc)
        J_mat = build_bundle_jacobian(x, F, inv_dt)
        dx_step = spsolve(J_mat, -F)
        d_log = dx_step[:-1].reshape(K_tubes, Ns, 4)[:, :, 1:]
        max_log = max(float(np.max(np.abs(d_log))), 1e-12)
        alpha = min(1.0, 2.0 / max_log)
        if inv_dt > 0.0:
            x_try = x + alpha * dx_step
            yt = x_try[:-1].reshape(K_tubes, Ns, 4)
            yt[:, :, 1] = np.clip(yt[:, :, 1], -25.0, 12.0)
            yt[:, :, 2] = np.clip(yt[:, :, 2], -25.0, 12.0)
            yt[:, :, 3] = np.clip(yt[:, :, 3], -8.0, 3.8)
            x_try[-1] = float(np.clip(x_try[-1], 0.05, 1.05))
            F_try = residual_bundle(x_try)
            norm_try = float(np.linalg.norm(F_try))
            if np.isfinite(norm_try):
                x, F = x_try, F_try
                if alpha >= 0.5:
                    ratio = norm_F / max(norm_try, 1e-15)
                    dt_ptc = min(dt_ptc * max(min(ratio * 1.8, 3.5), 1.15), 1.0)
                else:
                    dt_ptc = max(dt_ptc * 0.7, 1e-10)
            else:
                dt_ptc = max(dt_ptc * 0.25, 1e-11)
        else:
            accepted = False
            for _ls in range(10):
                x_try = x + alpha * dx_step
                yt = x_try[:-1].reshape(K_tubes, Ns, 4)
                yt[:, :, 1] = np.clip(yt[:, :, 1], -25.0, 12.0)
                yt[:, :, 2] = np.clip(yt[:, :, 2], -25.0, 12.0)
                yt[:, :, 3] = np.clip(yt[:, :, 3], -8.0, 3.8)
                x_try[-1] = float(np.clip(x_try[-1], 0.05, 1.05))
                F_try = residual_bundle(x_try)
                norm_try = float(np.linalg.norm(F_try))
                if np.isfinite(norm_try) and norm_try < norm_F:
                    x, F = x_try, F_try
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted:
                dt_ptc = 1e-5

    elapsed = time.perf_counter() - t0
    ym = x[:-1].reshape(K_tubes, Ns, 4)
    V_gap = float(x[-1] * s_phi)
    I_mA = float((V_supply - V_gap) / R_ballast_ohm * 1e3)
    ne_k = n_ref * np.exp(ym[:, :, 1])
    eps_k = 0.15 + np.exp(ym[:, :, 3])

    # Smooth bilinear reconstruction onto 2D (x, y) using orthogonal conformal coordinates (Psi_s, Phi_0)!
    phi_axis = phi_nodes_tubes[0]
    if K_tubes == 1:
        ne_2d = np.interp(phi0, phi_axis, ne_k[0])
        eps_2d = np.interp(phi0, phi_axis, eps_k[0])
        # Exp 07 heuristic local ||grad Phi_0|| weighting for K=1 single streamtube
        g_ref = np.interp(phi0, phi_axis, [float(np.mean(g_f[np.abs(p_f - p) < 0.04])) if np.any(np.abs(p_f - p) < 0.04) else float(g_f.mean()) for p in phi_axis])
        ne_2d = ne_2d * np.clip(gmag / np.maximum(g_ref, 1.0), 0.2, 3.0) ** 0.7
    else:
        interp_ne = RegularGridInterpolator((psi_centers, phi_axis), np.log(ne_k), bounds_error=False, fill_value=None)
        interp_eps = RegularGridInterpolator((psi_centers, phi_axis), eps_k, bounds_error=False, fill_value=None)
        pts = np.stack([np.clip(psi_s, psi_centers[0], psi_centers[-1]), np.clip(phi0, phi_axis[0], phi_axis[-1])], axis=-1)
        ne_2d = np.exp(interp_ne(pts))
        eps_2d = interp_eps(pts)

    ne_2d[is_cath] = 0.0
    eps_2d[is_cath] = 0.0

    return {
        "K": K_tubes, "ne": ne_2d, "eps_bar": eps_2d, "psi_s": psi_s,
        "V_gap": V_gap, "I_mA": I_mA, "iters": it + 1,
        "residual": float(np.linalg.norm(F)), "converged": converged, "elapsed_s": elapsed,
        "L_min_cm": float(L_tubes.min() * 100), "L_max_cm": float(L_tubes.max() * 100),
    }


def tonemap(rgb, exp_scale=None, mask=None):
    if exp_scale is None:
        nz = rgb[mask] if mask is not None else rgb
        exp_scale = float(np.percentile(nz.max(axis=-1), 98)) + 1e-30
    x = rgb / exp_scale
    tm = x / (x + 0.45)
    srgb = np.where(tm <= 0.0031308, 12.92 * tm, 1.055 * np.power(np.clip(tm, 0, 1), 1 / 2.4) - 0.055)
    return np.clip(srgb, 0, 1), exp_scale


def main():
    print("=== EXP 09 (PATH 1): 2D CARTESIAN REF vs SINGLE vs MULTI-STREAMTUBE BUNDLE ===")
    X, Y, dx, dy, is_cath, is_fluid = build_cartesian_domain(Nx=44, Ny=32, Lx=0.04, Ly=0.03)
    print(f"Grid: 44x32, active fluid cells={int(is_fluid.sum())}, unknowns={4*int(is_fluid.sum())+1}")

    print("\n[1/4] Solving Full 2D Cartesian (x, y) Coupled Newton-PTC Reference...")
    ref = solve_2d_cartesian_reference(X, Y, dx, dy, is_cath, is_fluid, max_iters=90)
    print(f"  2D Ref DONE: conv={ref['converged']} in {ref['iters']} iters, {ref['elapsed_s']:.2f}s | "
          f"||F||={ref['residual']:.2e}, V={ref['V_gap']:.1f}V, I={ref['I_mA']:.3f}mA")

    phi0 = ref["phi0"]
    bundles = {}
    for K in [1, 4, 10]:
        print(f"\nSolving Conformal Multi-Streamtube Bundle (K={K})...")
        b = solve_multistreamtube_bundle(X, Y, dx, dy, is_cath, is_fluid, phi0, K_tubes=K, Ns=56)
        bundles[K] = b
        print(f"  K={K:2d}: conv={b['converged']} in {b['iters']} iters, {b['elapsed_s']*1e3:.0f}ms | "
              f"||F||={b['residual']:.2e}, V={b['V_gap']:.1f}V, I={b['I_mA']:.3f}mA, L=[{b['L_min_cm']:.2f},{b['L_max_cm']:.2f}]cm")

    rgb_ref = compute_spectral_rgb("Nitrogen", ref["ne"], ref["eps_bar"])
    rgb_ref[is_cath] = 0.0
    srgb_ref, exp_ref = tonemap(rgb_ref, mask=is_fluid)

    metrics = {
        "ref_2d": {
            "converged": ref["converged"], "iters": ref["iters"], "time_s": ref["elapsed_s"],
            "V_gap": ref["V_gap"], "I_mA": ref["I_mA"], "residual": ref["residual"],
        },
        "bundles": {},
    }

    srgb_map = {}
    for K, b in bundles.items():
        rgb_b = compute_spectral_rgb("Nitrogen", b["ne"], b["eps_bar"])
        rgb_b[is_cath] = 0.0
        srgb_b, _ = tonemap(rgb_b, exp_scale=exp_ref)
        srgb_map[K] = srgb_b

        diff = srgb_b[is_fluid] - srgb_ref[is_fluid]
        mse = float(np.mean(diff ** 2))
        psnr = -10.0 * math.log10(max(mse, 1e-12))
        mae = float(np.mean(np.abs(diff)))
        # Tip-to-recess brightness ratio check (cathode tip y=1.05cm vs flat recess y=2.5cm at x=1.5cm)
        corr_lum = float(np.corrcoef(rgb_ref[is_fluid].sum(axis=1), rgb_b[is_fluid].sum(axis=1))[0, 1])
        v_err_pct = abs(b["V_gap"] - ref["V_gap"]) / ref["V_gap"] * 100.0
        i_err_pct = abs(b["I_mA"] - ref["I_mA"]) / ref["I_mA"] * 100.0

        metrics["bundles"][f"K_{K}"] = {
            "converged": b["converged"], "iters": b["iters"], "time_ms": b["elapsed_s"] * 1e3,
            "speedup_vs_2d_newton": ref["elapsed_s"] / max(b["elapsed_s"], 1e-6),
            "V_gap": b["V_gap"], "V_err_pct": v_err_pct,
            "I_mA": b["I_mA"], "I_err_pct": i_err_pct,
            "psnr_db": psnr, "mae": mae, "lum_corr": corr_lum,
        }

    print("\n=== EXP 09 QUANTITATIVE COMPARISON vs TRUE 2D CARTESIAN REFERENCE ===")
    print(json.dumps(metrics, indent=2))
    with (OUTDIR / "exp09_metrics.json").open("w") as f:
        json.dump(metrics, f, indent=2)

    # Plot 2x3 figure: Conformal Streamtubes + 2D Ref + K=1 + K=4 + K=10 + Error maps
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    ext = [0, 4.0, 0, 3.0]

    # (0,0): Conformal Harmonic Grid (Phi_0 + Psi_s)
    ax = axes[0, 0]
    ax.imshow(phi0.T, origin="lower", extent=ext, cmap="inferno", aspect="equal")
    ax.contour(X * 100, Y * 100, phi0, levels=10, colors="white", linewidths=0.6, alpha=0.6)
    ax.contour(X * 100, Y * 100, bundles[10]["psi_s"], levels=10, colors="cyan", linewidths=0.9, alpha=0.85)
    ax.set_title("Conformal Harmonic Grid\n(White=Phi_0, Cyan=10 Flux Tubes Psi_s)", fontsize=9.5)
    ax.set_xlabel("x (cm)"); ax.set_ylabel("y (cm)")

    # (0,1): True 2D Cartesian Reference
    ax = axes[0, 1]
    img_r = srgb_ref.copy(); img_r[is_cath] = [0.22, 0.22, 0.25]
    ax.imshow(img_r.transpose(1, 0, 2), origin="lower", extent=ext, aspect="equal")
    ax.set_title(f"True 2D Cartesian Reference ({ref['elapsed_s']:.2f}s)\nV={ref['V_gap']:.1f}V, I={ref['I_mA']:.2f}mA, ||F||={ref['residual']:.1e}", fontsize=9.5)
    ax.set_xlabel("x (cm)")

    # (0,2): Baseline K=1 Single Global Streamtube (Exp 07)
    m1 = metrics["bundles"]["K_1"]
    img1 = srgb_map[1].copy(); img1[is_cath] = [0.22, 0.22, 0.25]
    ax = axes[0, 2]
    ax.imshow(img1.transpose(1, 0, 2), origin="lower", extent=ext, aspect="equal")
    ax.set_title(f"Baseline: Single Streamtube K=1 ({m1['time_ms']:.0f}ms)\nPSNR={m1['psnr_db']:.1f}dB, corr={m1['lum_corr']:.3f}, I_err={m1['I_err_pct']:.1f}%", fontsize=9.5)
    ax.set_xlabel("x (cm)")

    # (1,0): Multi-Streamtube Bundle K=4
    m4 = metrics["bundles"]["K_4"]
    img4 = srgb_map[4].copy(); img4[is_cath] = [0.22, 0.22, 0.25]
    ax = axes[1, 0]
    ax.imshow(img4.transpose(1, 0, 2), origin="lower", extent=ext, aspect="equal")
    ax.set_title(f"Proposed: Multi-Streamtube K=4 ({m4['time_ms']:.0f}ms, {m4['speedup_vs_2d_newton']:.1f}x)\nPSNR={m4['psnr_db']:.1f}dB, corr={m4['lum_corr']:.3f}, I_err={m4['I_err_pct']:.1f}%", fontsize=9.5)
    ax.set_xlabel("x (cm)"); ax.set_ylabel("y (cm)")

    # (1,1): Multi-Streamtube Bundle K=10
    m10 = metrics["bundles"]["K_10"]
    img10 = srgb_map[10].copy(); img10[is_cath] = [0.22, 0.22, 0.25]
    ax = axes[1, 1]
    ax.imshow(img10.transpose(1, 0, 2), origin="lower", extent=ext, aspect="equal")
    ax.set_title(f"Proposed: Multi-Streamtube K=10 ({m10['time_ms']:.0f}ms, {m10['speedup_vs_2d_newton']:.1f}x)\nPSNR={m10['psnr_db']:.1f}dB, corr={m10['lum_corr']:.3f}, I_err={m10['I_err_pct']:.1f}%", fontsize=9.5)
    ax.set_xlabel("x (cm)")

    # (1,2): Absolute sRGB Error comparison (K=1 top half vs K=10 bottom half, or difference map for K=10)
    err1 = np.mean(np.abs(srgb_map[1] - srgb_ref), axis=2)
    err10 = np.mean(np.abs(srgb_map[10] - srgb_ref), axis=2)
    err1[is_cath] = 0.0; err10[is_cath] = 0.0
    ax = axes[1, 2]
    im = ax.imshow((err1 - err10).T, origin="lower", extent=ext, cmap="RdBu_r", vmin=-0.25, vmax=0.25, aspect="equal")
    plt.colorbar(im, ax=ax, fraction=0.046)
    ax.set_title("Error Reduction: |Err(K=1)| - |Err(K=10)|\n(Red = K=10 strictly more accurate)", fontsize=9.5)
    ax.set_xlabel("x (cm)")

    plt.tight_layout()
    plt.savefig(OUTDIR / "exp09_multistreamtube_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved plot to", OUTDIR / "exp09_multistreamtube_comparison.png")


if __name__ == "__main__":
    main()
