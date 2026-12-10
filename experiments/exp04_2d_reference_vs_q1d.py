"""
Experiment 04 (Core Prototype Validation):
True 2D Axisymmetric (r, z) Fluid-Poisson-LMEA Reference Solver
   vs.
Proposed Quasi-1D Variable-Area Streamtube-Projected LMEA Model
   vs.
Baselines (Seed Paper Sivaram et al. 2025; Uniform-1D LMEA ignoring area/wall variation; LFA)

Test Geometry: Variable-radius Geissler Discharge Tube (L = 6.0 cm):
  - Wide cathode bulb: R = 1.2 cm (z in [0, 2.0 cm])
  - Smoothly tapered narrow capillary constriction: R = 0.45 cm (z in [2.3, 3.7 cm])
  - Wide anode bulb: R = 1.2 cm (z in [4.0, 6.0 cm])
Gas: Nitrogen (N2) at p = 1.0 Torr, V_supply = 900 V, ballast resistor R_b.
"""
import json
import math
import time
from pathlib import Path
import numpy as np
from scipy.linalg import solve_banded
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.special import j0 as bessel_j0
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

WORKDIR = Path("/mnt/sda/ubuntu/lkx/papers/paper_con11")
OUTDIR = WORKDIR / "results/exp04_2d_vs_q1d"
OUTDIR.mkdir(parents=True, exist_ok=True)

E_CHARGE = 1.602176634e-19
EPS0 = 8.8541878128e-12


def bernoulli(x: np.ndarray) -> np.ndarray:
    out = np.empty_like(x, dtype=np.float64)
    small = np.abs(x) < 1e-4
    xs = x[small]
    out[small] = 1.0 - 0.5 * xs + (xs ** 2) / 12.0 - (xs ** 4) / 720.0
    big_pos = x > 50.0
    out[big_pos] = x[big_pos] * np.exp(-x[big_pos])
    big_neg = x < -50.0
    out[big_neg] = -x[big_neg]
    mid = ~(small | big_pos | big_neg)
    xm = x[mid]
    out[mid] = xm / np.expm1(xm)
    return out


def solve_tridiag(lo, main, hi, rhs):
    ab = np.empty((3, len(main)), dtype=np.float64)
    ab[0, 0] = 0.0
    ab[0, 1:] = hi
    ab[1, :] = main
    ab[2, :-1] = lo
    ab[2, -1] = 0.0
    return solve_banded((1, 1), ab, rhs, overwrite_ab=True, overwrite_b=False, check_finite=False)


def geissler_radius(z: np.ndarray, L: float = 0.06, R_wide: float = 0.012, R_narrow: float = 0.0045) -> np.ndarray:
    """Smooth Geissler tube radius profile R(z) with central capillary constriction."""
    z_mid = 0.52 * L
    half_w = 0.14 * L
    bump = np.exp(-(((z - z_mid) / half_w) ** 4))
    return R_wide - (R_wide - R_narrow) * bump


N2_PARAMS = dict(
    A=1200.0,        # m^-1 Torr^-1
    B=34200.0,       # V m^-1 Torr^-1
    mu_e_p=35.0,     # m^2/(V s) Torr
    mu_i_p=0.20,     # m^2/(V s) Torr
    Ti=0.03,         # eV
    gamma=0.06,      # cathode secondary emission
    beta_rec=2e-13,  # m^3/s
)


def E_eq_from_eps(eps: np.ndarray, p_torr: float) -> np.ndarray:
    """Monotone calibrated collisional energy-balance curve E_eq(eps_bar) [V/m]."""
    return p_torr * (2000.0 * eps + 12000.0 * np.maximum(eps - 2.0, 0.0) ** 1.5)


def compute_n2_emission(ne: np.ndarray, eps_bar: np.ndarray):
    """Physically grounded N2 multi-band emission (1st Positive + 2nd Positive + N2+ 1st Negative)."""
    Te = np.clip((2.0 / 3.0) * eps_bar, 0.25, 40.0)
    r_1p = ne * np.sqrt(Te) * np.exp(-7.35 / Te)
    r_2p = ne * np.sqrt(Te) * np.exp(-11.03 / Te) * 3.5
    r_1n = ne * np.sqrt(Te) * np.exp(-18.75 / Te) * 22.0
    c_1p = np.array([1.00, 0.44, 0.28])  # warm peach-orange
    c_2p = np.array([0.48, 0.14, 1.00])  # deep violet
    c_1n = np.array([0.22, 0.36, 1.00])  # electric blue-violet
    rgb = (
        r_1p[..., None] * c_1p
        + r_2p[..., None] * c_2p
        + r_1n[..., None] * c_1n
    )
    return r_1p, r_2p + r_1n, rgb


# ===========================================================================
# 1) PROPOSED MODEL: Quasi-1D Variable-Area Streamtube-Projected LMEA-Poisson
# ===========================================================================
def solve_quasi1d_streamtube(
    L: float = 0.06,
    p_torr: float = 1.0,
    V_supply: float = 900.0,
    R_ballast_ohm: float = 1.2e5,
    Nz: int = 80,
    use_variable_area: bool = True,
    use_lmea: bool = True,
    n_steps: int = 2500,
):
    t0 = time.perf_counter()
    g = N2_PARAMS
    dz = L / Nz
    z = (np.arange(Nz) + 0.5) * dz
    z_face = np.arange(1, Nz) * dz

    if use_variable_area:
        R_z = geissler_radius(z, L)
        R_f = geissler_radius(z_face, L)
    else:
        R_mean = float(np.mean(geissler_radius(z, L)))
        R_z = np.full(Nz, R_mean)
        R_f = np.full(Nz - 1, R_mean)

    A_z = math.pi * R_z ** 2
    A_f = math.pi * R_f ** 2
    A_left = math.pi * geissler_radius(np.array([0.0]), L)[0] ** 2
    A_right = math.pi * geissler_radius(np.array([L]), L)[0] ** 2
    vol_z = A_z * dz

    mu_e = g["mu_e_p"] / p_torr
    mu_i = g["mu_i_p"] / p_torr
    D_i = mu_i * g["Ti"]
    gamma = g["gamma"]
    beta_rec = g["beta_rec"]
    A_p = g["A"] * p_torr
    B_p = g["B"] * p_torr

    inv_Lambda2 = (2.405 / R_z) ** 2

    ne = np.full(Nz, 2e14, dtype=np.float64)
    ni = np.full(Nz, 2e14, dtype=np.float64)
    eps_bar = np.full(Nz, 2.5, dtype=np.float64)
    n_eps = ne * eps_bar

    V_gap = V_supply * 0.65
    phi = V_gap * z / L
    dt = 5e-10
    I_tot = 0.0

    for step in range(n_steps):
        ne_f = 0.5 * (ne[:-1] + ne[1:])
        ni_f = 0.5 * (ni[:-1] + ni[1:])
        c_f = 1.0 + dt * (E_CHARGE / EPS0) * (mu_e * ne_f + mu_i * ni_f)
        c_L = 1.0 + dt * (E_CHARGE / EPS0) * (mu_e * ne[0] + mu_i * ni[0])
        c_R = 1.0 + dt * (E_CHARGE / EPS0) * (mu_e * ne[-1] + mu_i * ni[-1])

        g_int = A_f * c_f / dz
        g_L = A_left * c_L / (0.5 * dz)
        g_R = A_right * c_R / (0.5 * dz)

        diag_main = np.zeros(Nz)
        diag_lo = g_int.copy()
        diag_hi = g_int.copy()
        diag_main[:-1] -= g_int
        diag_main[1:] -= g_int
        diag_main[0] -= g_L
        diag_main[-1] -= g_R

        rhs = -(E_CHARGE / EPS0) * (ni - ne) * vol_z
        rhs[-1] -= g_R * V_gap

        dphi_int = (phi[1:] - phi[:-1]) / dz
        fs_int = A_f * (c_f - 1.0) * dphi_int
        fs_L = A_left * (c_L - 1.0) * (phi[0] - 0.0) / (0.5 * dz)
        fs_R = A_right * (c_R - 1.0) * (V_gap - phi[-1]) / (0.5 * dz)
        rhs[0] += fs_int[0] - fs_L
        rhs[1:-1] += fs_int[1:] - fs_int[:-1]
        rhs[-1] += fs_R - fs_int[-1]

        phi = solve_tridiag(diag_lo, diag_main, diag_hi, rhs)

        E_f = -(phi[1:] - phi[:-1]) / dz
        E_L = -(phi[0] - 0.0) / (0.5 * dz)
        E_R = -(V_gap - phi[-1]) / (0.5 * dz)
        E_c = np.empty(Nz)
        E_c[0] = 0.5 * (E_L + E_f[0])
        E_c[1:-1] = 0.5 * (E_f[:-1] + E_f[1:])
        E_c[-1] = 0.5 * (E_f[-1] + E_R)

        Te = np.clip((2.0 / 3.0) * eps_bar, 0.3, 40.0) if use_lmea else np.full(Nz, 2.0)
        D_e = mu_e * Te
        D_e_f = 0.5 * (D_e[:-1] + D_e[1:])

        Pe_e = (-mu_e * E_f) * dz / np.maximum(D_e_f, 1e-6)
        ae_L = A_f * (D_e_f / dz) * bernoulli(-Pe_e)
        ae_R = A_f * (D_e_f / dz) * bernoulli(Pe_e)

        Pe_i = (mu_i * E_f) * dz / max(D_i, 1e-6)
        ai_L = A_f * (D_i / dz) * bernoulli(-Pe_i)
        ai_R = A_f * (D_i / dz) * bernoulli(Pe_i)

        vi_cath = min(mu_i * E_L, 0.0)
        Gi_cath = A_left * vi_cath * ni[0]
        Ge_cath = -gamma * Gi_cath
        ve_anode = max(-mu_e * E_R, 0.0) + 1e4
        vi_anode = max(mu_i * E_R, 0.0) + 1e2

        E_abs = np.maximum(np.abs(E_c), 1.0)
        if use_lmea:
            E_eq = E_eq_from_eps(eps_bar, p_torr)
            alpha_iz = A_p * np.exp(-B_p / np.maximum(E_eq, 10.0))
            S_iz = alpha_iz * (mu_e * E_eq) * ne
        else:
            Ge_f = (ae_L * ne[:-1] - ae_R * ne[1:]) / A_f
            Ge_c = np.empty(Nz)
            Ge_c[0] = 0.5 * (Ge_cath / A_left + Ge_f[0])
            Ge_c[1:-1] = 0.5 * (Ge_f[:-1] + Ge_f[1:])
            Ge_c[-1] = 0.5 * (Ge_f[-1] + ve_anode * ne[-1])
            S_iz = A_p * np.exp(-B_p / E_abs) * np.abs(Ge_c)

        nu_wall = mu_i * Te * inv_Lambda2

        main_e = (vol_z / dt) + (beta_rec * ni + nu_wall) * vol_z
        lo_e = -ae_L.copy()
        hi_e = -ae_R.copy()
        main_e[:-1] += ae_L
        main_e[1:] += ae_R
        main_e[-1] += A_right * ve_anode
        rhs_e = (vol_z / dt) * ne + S_iz * vol_z
        rhs_e[0] += Ge_cath
        ne_new = np.maximum(solve_tridiag(lo_e, main_e, hi_e, rhs_e), 1e6)

        main_i = (vol_z / dt) + (beta_rec * ne + nu_wall) * vol_z
        lo_i = -ai_L.copy()
        hi_i = -ai_R.copy()
        main_i[:-1] += ai_L
        main_i[1:] += ai_R
        main_i[0] += A_left * (-vi_cath)
        main_i[-1] += A_right * vi_anode
        rhs_i = (vol_z / dt) * ni + S_iz * vol_z
        ni_new = np.maximum(solve_tridiag(lo_i, main_i, hi_i, rhs_i), 1e6)

        if use_lmea:
            mu_eps = (5.0 / 3.0) * mu_e
            D_eps = (5.0 / 3.0) * D_e
            D_eps_f = 0.5 * (D_eps[:-1] + D_eps[1:])
            Pe_eps = (-mu_eps * E_f) * dz / np.maximum(D_eps_f, 1e-6)
            aen_L = A_f * (D_eps_f / dz) * bernoulli(-Pe_eps)
            aen_R = A_f * (D_eps_f / dz) * bernoulli(Pe_eps)

            E_eq_c = E_eq_from_eps(eps_bar, p_torr)
            nu_cool = (mu_e * (E_eq_c ** 2)) / np.maximum(eps_bar, 0.2) + nu_wall + beta_rec * ni

            Ge_f_flux = (ae_L * ne_new[:-1] - ae_R * ne_new[1:]) / A_f
            Ge_c_new = np.empty(Nz)
            Ge_c_new[0] = 0.5 * (Ge_cath / A_left + Ge_f_flux[0])
            Ge_c_new[1:-1] = 0.5 * (Ge_f_flux[:-1] + Ge_f_flux[1:])
            Ge_c_new[-1] = 0.5 * (Ge_f_flux[-1] + ve_anode * ne_new[-1])

            joule = -Ge_c_new * E_c
            joule_pos = np.maximum(joule, 0.0)
            joule_neg_rate = np.maximum(-joule, 0.0) / np.maximum(n_eps, 1e6)

            main_en = (vol_z / dt) + (nu_cool + joule_neg_rate) * vol_z
            lo_en = -aen_L.copy()
            hi_en = -aen_R.copy()
            main_en[:-1] += aen_L
            main_en[1:] += aen_R
            main_en[-1] += A_right * ((5.0 / 3.0) * ve_anode)
            rhs_en = (vol_z / dt) * n_eps + joule_pos * vol_z
            rhs_en[0] += Ge_cath * 1.0

            n_eps_new = np.maximum(solve_tridiag(lo_en, main_en, hi_en, rhs_en), 0.3 * ne_new)
            eps_bar = np.clip(n_eps_new / ne_new, 0.3, 45.0)
            n_eps = ne_new * eps_bar

        I_faces = E_CHARGE * ((ai_L * ni_new[:-1] - ai_R * ni_new[1:]) - (ae_L * ne_new[:-1] - ae_R * ne_new[1:]))
        I_tot = float(abs(np.mean(I_faces)))
        V_target = max(V_supply - I_tot * R_ballast_ohm, 100.0)
        V_gap = 0.97 * V_gap + 0.03 * V_target

        rel = float(np.max(np.abs(ne_new - ne) / np.maximum(ne, 1e10)))
        ne, ni = ne_new, ni_new
        if step > 50 and rel < 0.02:
            dt = min(dt * 1.03, 3e-7)
        elif rel > 0.15:
            dt = max(dt * 0.7, 1e-10)
        if step > 400 and rel < 1e-5:
            break

    elapsed = time.perf_counter() - t0
    return {
        "z": z, "R_z": R_z, "A_z": A_z, "phi": phi, "E": E_c,
        "ne": ne, "ni": ni, "eps_bar": eps_bar,
        "V_gap": float(V_gap), "I_mA": I_tot * 1e3,
        "steps": step + 1, "elapsed_s": elapsed,
    }


# ===========================================================================
# 2) GROUND-TRUTH REFERENCE: Full 2D Axisymmetric (r, z) Fluid-Poisson-LMEA
# ===========================================================================
def solve_2d_axisymmetric_reference(
    L: float = 0.06,
    p_torr: float = 1.0,
    V_supply: float = 900.0,
    R_ballast_ohm: float = 1.2e5,
    Nz: int = 80,
    Nr: int = 18,
    n_steps: int = 2500,
):
    t0 = time.perf_counter()
    g = N2_PARAMS
    dz = L / Nz
    z = (np.arange(Nz) + 0.5) * dz
    z_f = np.arange(1, Nz) * dz
    R_z = geissler_radius(z, L)
    R_f = geissler_radius(z_f, L)
    R_L = float(geissler_radius(np.array([0.0]), L)[0])
    R_R = float(geissler_radius(np.array([L]), L)[0])

    du = 1.0 / Nr
    u_c = (np.arange(Nr) + 0.5) * du
    u_f = np.arange(1, Nr) * du

    dr_z = R_z[:, None] * du
    r_c = R_z[:, None] * u_c[None, :]
    vol = 2.0 * math.pi * r_c * dr_z * dz
    A_zf = 2.0 * math.pi * (R_f[:, None] * u_c[None, :]) * (R_f[:, None] * du)
    A_zL = 2.0 * math.pi * (R_L * u_c) * (R_L * du)
    A_zR = 2.0 * math.pi * (R_R * u_c) * (R_R * du)
    A_rf = 2.0 * math.pi * (R_z[:, None] * u_f[None, :]) * dz
    A_wall = 2.0 * math.pi * R_z * dz

    mu_e = g["mu_e_p"] / p_torr
    mu_i = g["mu_i_p"] / p_torr
    D_i = mu_i * g["Ti"]
    gamma = g["gamma"]
    beta_rec = g["beta_rec"]
    A_p = g["A"] * p_torr
    B_p = g["B"] * p_torr

    rad_init = np.maximum(bessel_j0(2.405 * u_c), 0.05)[None, :]
    ne = 2.5e14 * np.ones((Nz, Nr)) * rad_init
    ni = 2.5e14 * np.ones((Nz, Nr)) * rad_init
    eps_bar = np.full((Nz, Nr), 2.5, dtype=np.float64)
    n_eps = ne * eps_bar

    V_gap = V_supply * 0.65
    phi = np.broadcast_to((V_gap * z / L)[:, None], (Nz, Nr)).copy()

    idx = np.arange(Nz * Nr).reshape(Nz, Nr)
    iz_a = idx[:-1, :].ravel()
    iz_b = idx[1:, :].ravel()
    ir_a = idx[:, :-1].ravel()
    ir_b = idx[:, 1:].ravel()
    diag_idx = idx.ravel()

    rows_pat = np.concatenate([diag_idx, iz_a, iz_b, ir_a, ir_b])
    cols_pat = np.concatenate([diag_idx, iz_b, iz_a, ir_b, ir_a])

    def assemble_and_solve(main_2d, az_L, az_R, ar_L, ar_R, rhs_2d):
        m = main_2d.copy()
        m[:-1, :] += az_L
        m[1:, :] += az_R
        m[:, :-1] += ar_L
        m[:, 1:] += ar_R
        vals = np.concatenate([
            m.ravel(),
            (-az_R).ravel(),
            (-az_L).ravel(),
            (-ar_R).ravel(),
            (-ar_L).ravel(),
        ])
        M = coo_matrix((vals, (rows_pat, cols_pat)), shape=(Nz * Nr, Nz * Nr)).tocsc()
        return spsolve(M, rhs_2d.ravel()).reshape(Nz, Nr)

    dt = 5e-10
    I_tot = 0.0

    for step in range(n_steps):
        ne_zf = 0.5 * (ne[:-1, :] + ne[1:, :])
        ni_zf = 0.5 * (ni[:-1, :] + ni[1:, :])
        cz_f = 1.0 + dt * (E_CHARGE / EPS0) * (mu_e * ne_zf + mu_i * ni_zf)
        cz_L = 1.0 + dt * (E_CHARGE / EPS0) * (mu_e * ne[0, :] + mu_i * ni[0, :])
        cz_R = 1.0 + dt * (E_CHARGE / EPS0) * (mu_e * ne[-1, :] + mu_i * ni[-1, :])

        ne_rf = 0.5 * (ne[:, :-1] + ne[:, 1:])
        ni_rf = 0.5 * (ni[:, :-1] + ni[:, 1:])
        cr_f = 1.0 + dt * (E_CHARGE / EPS0) * (mu_e * ne_rf + mu_i * ni_rf)

        gz_f = A_zf * cz_f / dz
        gr_f = A_rf * cr_f / dr_z
        gz_L = A_zL * cz_L / (0.5 * dz)
        gz_R = A_zR * cz_R / (0.5 * dz)

        main_p = np.zeros((Nz, Nr))
        main_p[0, :] += gz_L
        main_p[-1, :] += gz_R

        rhs_p = (E_CHARGE / EPS0) * (ni - ne) * vol
        rhs_p[-1, :] += gz_R * V_gap

        fz_s = A_zf * (cz_f - 1.0) * (phi[1:, :] - phi[:-1, :]) / dz
        fr_s = A_rf * (cr_f - 1.0) * (phi[:, 1:] - phi[:, :-1]) / dr_z
        fz_sL = A_zL * (cz_L - 1.0) * (phi[0, :] - 0.0) / (0.5 * dz)
        fz_sR = A_zR * (cz_R - 1.0) * (V_gap - phi[-1, :]) / (0.5 * dz)

        rhs_p[:-1, :] -= fz_s
        rhs_p[1:, :] += fz_s
        rhs_p[0, :] += fz_sL
        rhs_p[-1, :] -= fz_sR
        rhs_p[:, :-1] -= fr_s
        rhs_p[:, 1:] += fr_s

        phi = assemble_and_solve(main_p, gz_f, gz_f, gr_f, gr_f, rhs_p)

        Ez_f = -(phi[1:, :] - phi[:-1, :]) / dz
        Ez_L = -(phi[0, :] - 0.0) / (0.5 * dz)
        Ez_R = -(V_gap - phi[-1, :]) / (0.5 * dz)
        Er_f = -(phi[:, 1:] - phi[:, :-1]) / dr_z

        Ez_c = np.empty((Nz, Nr))
        Ez_c[0, :] = 0.5 * (Ez_L + Ez_f[0, :])
        Ez_c[1:-1, :] = 0.5 * (Ez_f[:-1, :] + Ez_f[1:, :])
        Ez_c[-1, :] = 0.5 * (Ez_f[-1, :] + Ez_R)

        Er_c = np.empty((Nz, Nr))
        Er_c[:, 0] = 0.5 * Er_f[:, 0]
        Er_c[:, 1:-1] = 0.5 * (Er_f[:, :-1] + Er_f[:, 1:])
        Er_c[:, -1] = 0.5 * Er_f[:, -1]

        Te = np.clip((2.0 / 3.0) * eps_bar, 0.3, 40.0)
        D_e = mu_e * Te
        De_zf = 0.5 * (D_e[:-1, :] + D_e[1:, :])
        De_rf = 0.5 * (D_e[:, :-1] + D_e[:, 1:])

        Pez_e = (-mu_e * Ez_f) * dz / np.maximum(De_zf, 1e-6)
        aez_L = A_zf * (De_zf / dz) * bernoulli(-Pez_e)
        aez_R = A_zf * (De_zf / dz) * bernoulli(Pez_e)

        Per_e = (-mu_e * Er_f) * dr_z / np.maximum(De_rf, 1e-6)
        aer_L = A_rf * (De_rf / dr_z) * bernoulli(-Per_e)
        aer_R = A_rf * (De_rf / dr_z) * bernoulli(Per_e)

        Pez_i = (mu_i * Ez_f) * dz / max(D_i, 1e-6)
        aiz_L = A_zf * (D_i / dz) * bernoulli(-Pez_i)
        aiz_R = A_zf * (D_i / dz) * bernoulli(Pez_i)

        Per_i = (mu_i * Er_f) * dr_z / max(D_i, 1e-6)
        air_L = A_rf * (D_i / dr_z) * bernoulli(-Per_i)
        air_R = A_rf * (D_i / dr_z) * bernoulli(Per_i)

        vi_cath = np.minimum(mu_i * Ez_L, 0.0)
        Gi_cath = A_zL * vi_cath * ni[0, :]
        Ge_cath = -gamma * Gi_cath
        ve_anode = np.maximum(-mu_e * Ez_R, 0.0) + 1e4
        vi_anode = np.maximum(mu_i * Ez_R, 0.0) + 1e2

        ke_wall = A_wall * (D_e[:, -1] / (0.5 * dr_z[:, 0]))
        ki_wall = A_wall * (D_i / (0.5 * dr_z[:, 0]))

        E_eq = E_eq_from_eps(eps_bar, p_torr)
        alpha_iz = A_p * np.exp(-B_p / np.maximum(E_eq, 10.0))
        S_iz = alpha_iz * (mu_e * E_eq) * ne

        main_e = (vol / dt) + (beta_rec * ni) * vol
        main_e[-1, :] += A_zR * ve_anode
        main_e[:, -1] += ke_wall
        rhs_e = (vol / dt) * ne + S_iz * vol
        rhs_e[0, :] += Ge_cath
        ne_new = np.maximum(assemble_and_solve(main_e, aez_L, aez_R, aer_L, aer_R, rhs_e), 1e6)

        main_i = (vol / dt) + (beta_rec * ne) * vol
        main_i[0, :] += A_zL * (-vi_cath)
        main_i[-1, :] += A_zR * vi_anode
        main_i[:, -1] += ki_wall
        rhs_i = (vol / dt) * ni + S_iz * vol
        ni_new = np.maximum(assemble_and_solve(main_i, aiz_L, aiz_R, air_L, air_R, rhs_i), 1e6)

        mu_eps = (5.0 / 3.0) * mu_e
        D_eps = (5.0 / 3.0) * D_e
        Deps_zf = 0.5 * (D_eps[:-1, :] + D_eps[1:, :])
        Deps_rf = 0.5 * (D_eps[:, :-1] + D_eps[:, 1:])

        Pez_en = (-mu_eps * Ez_f) * dz / np.maximum(Deps_zf, 1e-6)
        aenz_L = A_zf * (Deps_zf / dz) * bernoulli(-Pez_en)
        aenz_R = A_zf * (Deps_zf / dz) * bernoulli(Pez_en)

        Per_en = (-mu_eps * Er_f) * dr_z / np.maximum(Deps_rf, 1e-6)
        aenr_L = A_rf * (Deps_rf / dr_z) * bernoulli(-Per_en)
        aenr_R = A_rf * (Deps_rf / dr_z) * bernoulli(Per_en)

        Gez_f = (aez_L * ne_new[:-1, :] - aez_R * ne_new[1:, :]) / A_zf
        Ger_f = (aer_L * ne_new[:, :-1] - aer_R * ne_new[:, 1:]) / A_rf
        Gez_c = np.empty((Nz, Nr))
        Gez_c[0, :] = 0.5 * (Ge_cath / A_zL + Gez_f[0, :])
        Gez_c[1:-1, :] = 0.5 * (Gez_f[:-1, :] + Gez_f[1:, :])
        Gez_c[-1, :] = 0.5 * (Gez_f[-1, :] + ve_anode * ne_new[-1, :])

        Ger_c = np.empty((Nz, Nr))
        Ger_c[:, 0] = 0.5 * Ger_f[:, 0]
        Ger_c[:, 1:-1] = 0.5 * (Ger_f[:, :-1] + Ger_f[:, 1:])
        Ger_c[:, -1] = 0.5 * (Ger_f[:, -1] + (ke_wall / A_wall) * ne_new[:, -1])

        joule = -(Gez_c * Ez_c + Ger_c * Er_c)
        joule_pos = np.maximum(joule, 0.0)
        joule_neg_rate = np.maximum(-joule, 0.0) / np.maximum(n_eps, 1e6)

        nu_cool = (mu_e * (E_eq ** 2)) / np.maximum(eps_bar, 0.2) + beta_rec * ni
        main_en = (vol / dt) + (nu_cool + joule_neg_rate) * vol
        main_en[-1, :] += A_zR * ((5.0 / 3.0) * ve_anode)
        main_en[:, -1] += A_wall * (D_eps[:, -1] / (0.5 * dr_z[:, 0]))
        rhs_en = (vol / dt) * n_eps + joule_pos * vol
        rhs_en[0, :] += Ge_cath * 1.0

        n_eps_new = np.maximum(assemble_and_solve(main_en, aenz_L, aenz_R, aenr_L, aenr_R, rhs_en), 0.3 * ne_new)
        eps_bar = np.clip(n_eps_new / ne_new, 0.3, 45.0)
        n_eps = ne_new * eps_bar

        I_z = E_CHARGE * np.sum(
            (aiz_L * ni_new[:-1, :] - aiz_R * ni_new[1:, :])
            - (aez_L * ne_new[:-1, :] - aez_R * ne_new[1:, :]),
            axis=1,
        )
        I_tot = float(abs(np.mean(I_z)))
        V_target = max(V_supply - I_tot * R_ballast_ohm, 100.0)
        V_gap = 0.97 * V_gap + 0.03 * V_target

        rel = float(np.max(np.abs(ne_new - ne) / np.maximum(ne, 1e10)))
        ne, ni = ne_new, ni_new
        if step > 50 and rel < 0.03:
            dt = min(dt * 1.03, 3e-7)
        elif rel > 0.15:
            dt = max(dt * 0.7, 1e-10)
        if step % 500 == 0:
            print(f"  [2D ref] step={step:4d}, V_gap={V_gap:.1f}V, I={I_tot*1e3:.3f}mA, max_ne={ne.max():.2e}, rel={rel:.2e}, dt={dt:.2e}")
        if step > 400 and rel < 2e-5:
            break

    elapsed = time.perf_counter() - t0
    return {
        "z": z, "u_c": u_c, "R_z": R_z, "r_c": r_c,
        "phi": phi, "Ez": Ez_c, "Er": Er_c,
        "ne": ne, "ni": ni, "eps_bar": eps_bar,
        "V_gap": float(V_gap), "I_mA": I_tot * 1e3,
        "steps": step + 1, "elapsed_s": elapsed,
    }


def render_2d_tube_image(z, R_z, u_c, rgb_zr, width=480, height=160, exposure_scale=None):
    L = float(z[-1] + z[0])
    R_max = float(R_z.max()) * 1.15
    z_img = np.linspace(0.0, L, width)
    y_img = np.linspace(-R_max, R_max, height)

    R_img = geissler_radius(z_img, L)
    z_idx = np.clip((z_img - z[0]) / (z[-1] - z[0]) * (len(z) - 1), 0, len(z) - 1.0001)
    iz0 = z_idx.astype(int)
    wz = (z_idx - iz0)[:, None, None]
    rgb_z = rgb_zr[iz0] * (1.0 - wz) + rgb_zr[iz0 + 1] * wz

    img_lin = np.zeros((height, width, 3), dtype=np.float64)
    n_los = 24
    s_t = (np.arange(n_los) + 0.5) / n_los

    for j in range(height):
        yy = abs(y_img[j])
        inside = yy < R_img
        if not np.any(inside):
            continue
        x_max = np.sqrt(np.maximum(R_img[inside] ** 2 - yy ** 2, 0.0))
        x_pts = x_max[:, None] * s_t[None, :]
        r_pts = np.sqrt(x_pts ** 2 + yy ** 2)
        u_pts = np.clip(r_pts / R_img[inside, None], 0.0, 0.9999)
        u_idx = np.clip((u_pts - u_c[0]) / max(u_c[-1] - u_c[0], 1e-9) * (len(u_c) - 1), 0.0, len(u_c) - 1.0001)
        iu0 = u_idx.astype(int)
        wu = (u_idx - iu0)[..., None]

        sub_rgb = rgb_z[inside]
        rows_idx = np.arange(sub_rgb.shape[0])[:, None]
        c0 = sub_rgb[rows_idx, iu0]
        c1 = sub_rgb[rows_idx, iu0 + 1]
        c_interp = c0 * (1.0 - wu) + c1 * wu
        img_lin[j, inside, :] = (2.0 * x_max[:, None]) * np.mean(c_interp, axis=1)

    if exposure_scale is None:
        nz_vals = img_lin[img_lin.max(axis=2) > 0]
        exposure_scale = float(np.percentile(nz_vals, 97)) if len(nz_vals) else 1.0
    x = img_lin / max(exposure_scale, 1e-30)
    tm = x / (x + 0.5)
    srgb = np.where(tm <= 0.0031308, 12.92 * tm, 1.055 * np.power(np.clip(tm, 0, 1), 1 / 2.4) - 0.055)
    return img_lin, np.clip(srgb, 0, 1), exposure_scale


def reconstruct_2d_from_q1d(q1d, u_c):
    j0_prof = np.maximum(bessel_j0(2.405 * u_c), 0.0)
    mean_j0 = 2.0 * np.trapezoid(j0_prof * u_c, u_c)
    rad_factor = j0_prof / max(mean_j0, 1e-9)
    ne_2d = q1d["ne"][:, None] * rad_factor[None, :]
    eps_2d = np.broadcast_to(q1d["eps_bar"][:, None], ne_2d.shape).copy()
    return ne_2d, eps_2d


def main():
    print("=== EXP 04: TRUE 2D AXISYMMETRIC REFERENCE vs QUASI-1D STREAMTUBE MODEL ===")
    print("\n[1/4] Solving Full 2D Axisymmetric Fluid-Poisson-LMEA Reference (80 x 18)...")
    ref2d = solve_2d_axisymmetric_reference(Nz=80, Nr=18, n_steps=2500)
    print(f"  2D Ref DONE: {ref2d['steps']} steps in {ref2d['elapsed_s']:.2f}s | V_gap={ref2d['V_gap']:.1f}V, I={ref2d['I_mA']:.3f}mA")

    print("\n[2/4] Solving Proposed Quasi-1D Variable-Area Streamtube LMEA Model (Nz=80)...")
    q1d = solve_quasi1d_streamtube(Nz=80, use_variable_area=True, use_lmea=True, n_steps=2500)
    print(f"  Q1D Var-Area DONE: {q1d['steps']} steps in {q1d['elapsed_s']:.3f}s | V_gap={q1d['V_gap']:.1f}V, I={q1d['I_mA']:.3f}mA")

    print("\n[3/4] Solving Ablation: Uniform-1D LMEA (ignoring R(z) constriction)...")
    u1d = solve_quasi1d_streamtube(Nz=80, use_variable_area=False, use_lmea=True, n_steps=2500)
    print(f"  Uniform-1D DONE: {u1d['steps']} steps in {u1d['elapsed_s']:.3f}s | V_gap={u1d['V_gap']:.1f}V, I={u1d['I_mA']:.3f}mA")

    print("\n[4/4] Solving Ablation: Variable-Area LFA (no non-local energy)...")
    lfa1d = solve_quasi1d_streamtube(Nz=80, use_variable_area=True, use_lmea=False, n_steps=2500)
    print(f"  Var-Area LFA DONE: {lfa1d['steps']} steps in {lfa1d['elapsed_s']:.3f}s | V_gap={lfa1d['V_gap']:.1f}V, I={lfa1d['I_mA']:.3f}mA")

    _, _, rgb_ref = compute_n2_emission(ref2d["ne"], ref2d["eps_bar"])

    ne_q1d_2d, eps_q1d_2d = reconstruct_2d_from_q1d(q1d, ref2d["u_c"])
    _, _, rgb_q1d = compute_n2_emission(ne_q1d_2d, eps_q1d_2d)

    ne_u1d_2d, eps_u1d_2d = reconstruct_2d_from_q1d(u1d, ref2d["u_c"])
    _, _, rgb_u1d = compute_n2_emission(ne_u1d_2d, eps_u1d_2d)

    Te_lfa = np.clip(np.abs(lfa1d["E"]) / 2500.0, 0.3, 30.0)
    ne_lfa_2d, _ = reconstruct_2d_from_q1d(lfa1d, ref2d["u_c"])
    eps_lfa_2d = np.broadcast_to((1.5 * Te_lfa)[:, None], ne_lfa_2d.shape).copy()
    _, _, rgb_lfa = compute_n2_emission(ne_lfa_2d, eps_lfa_2d)

    seed_mask = (ref2d["u_c"][None, :] < 0.47).astype(np.float64)
    rgb_seed = np.ones_like(rgb_ref) * seed_mask[:, :, None] * np.array([1.0, 0.44, 0.28])[None, None, :]
    rgb_seed *= rgb_ref.mean() / max(rgb_seed.mean(), 1e-30)

    lin_ref, srgb_ref, exp_ref = render_2d_tube_image(ref2d["z"], ref2d["R_z"], ref2d["u_c"], rgb_ref)
    lin_q1d, srgb_q1d, _ = render_2d_tube_image(ref2d["z"], ref2d["R_z"], ref2d["u_c"], rgb_q1d, exposure_scale=exp_ref)
    lin_u1d, srgb_u1d, _ = render_2d_tube_image(ref2d["z"], ref2d["R_z"], ref2d["u_c"], rgb_u1d, exposure_scale=exp_ref)
    lin_lfa, srgb_lfa, _ = render_2d_tube_image(ref2d["z"], ref2d["R_z"], ref2d["u_c"], rgb_lfa, exposure_scale=exp_ref)
    lin_seed, srgb_seed, _ = render_2d_tube_image(ref2d["z"], ref2d["R_z"], ref2d["u_c"], rgb_seed, exposure_scale=exp_ref)

    mask_tube = lin_ref.max(axis=2) > 0

    def img_metrics(srgb_pred, lin_pred):
        diff = srgb_pred[mask_tube] - srgb_ref[mask_tube]
        mse = float(np.mean(diff ** 2))
        psnr = -10.0 * math.log10(max(mse, 1e-12))
        mae = float(np.mean(np.abs(diff)))
        ax_ref = lin_ref.sum(axis=(0, 2))
        ax_pred = lin_pred.sum(axis=(0, 2))
        corr = float(np.corrcoef(ax_ref, ax_pred)[0, 1]) if np.std(ax_pred) > 1e-12 else 0.0
        w = lin_pred.shape[1]
        i_con = int(0.52 * w)
        i_wide = int(0.80 * w)
        bright_ratio = float(lin_pred[:, i_con, :].max() / max(lin_pred[:, i_wide, :].max(), 1e-30))
        return {"psnr_srgb_db": psnr, "mae_srgb": mae, "axial_corr": corr, "constriction_brightening_ratio": bright_ratio}

    ref_bright_ratio = float(lin_ref[:, int(0.52 * lin_ref.shape[1]), :].max() / max(lin_ref[:, int(0.80 * lin_ref.shape[1]), :].max(), 1e-30))

    metrics = {
        "speedup_q1d_vs_2d": ref2d["elapsed_s"] / max(q1d["elapsed_s"], 1e-6),
        "runtime_2d_ref_s": ref2d["elapsed_s"],
        "runtime_q1d_s": q1d["elapsed_s"],
        "V_gap_2d_ref": ref2d["V_gap"],
        "V_gap_q1d": q1d["V_gap"],
        "I_mA_2d_ref": ref2d["I_mA"],
        "I_mA_q1d": q1d["I_mA"],
        "ref2d_constriction_brightening_ratio": ref_bright_ratio,
        "Proposed_Q1D_VarArea_LMEA": img_metrics(srgb_q1d, lin_q1d),
        "Ablation_Uniform1D_LMEA": img_metrics(srgb_u1d, lin_u1d),
        "Ablation_VarArea_LFA": img_metrics(srgb_lfa, lin_lfa),
        "Baseline_SeedPaper_CurveStep": img_metrics(srgb_seed, lin_seed),
    }

    print("\n=== QUANTITATIVE COMPARISON vs TRUE 2D AXISYMMETRIC REFERENCE ===")
    print(json.dumps(metrics, indent=2))
    with (OUTDIR / "exp04_metrics.json").open("w") as f:
        json.dump(metrics, f, indent=2)

    fig = plt.figure(figsize=(15, 11))
    gs = fig.add_gridspec(5, 2, width_ratios=[1.35, 1.0], hspace=0.45, wspace=0.25)

    panels = [
        (srgb_ref, f"Ground Truth: Full 2D Axisymmetric Fluid-Poisson-LMEA ({ref2d['elapsed_s']:.1f}s, constrict={ref_bright_ratio:.2f}x)"),
        (srgb_q1d, f"Proposed: Quasi-1D Variable-Area Streamtube LMEA ({q1d['elapsed_s']:.2f}s, {metrics['speedup_q1d_vs_2d']:.0f}x faster | PSNR={metrics['Proposed_Q1D_VarArea_LMEA']['psnr_srgb_db']:.1f}dB, corr={metrics['Proposed_Q1D_VarArea_LMEA']['axial_corr']:.3f}, constrict={metrics['Proposed_Q1D_VarArea_LMEA']['constriction_brightening_ratio']:.2f}x)"),
        (srgb_u1d, f"Ablation: Uniform-1D LMEA (no R(z) | PSNR={metrics['Ablation_Uniform1D_LMEA']['psnr_srgb_db']:.1f}dB, corr={metrics['Ablation_Uniform1D_LMEA']['axial_corr']:.3f}, constrict={metrics['Ablation_Uniform1D_LMEA']['constriction_brightening_ratio']:.2f}x)"),
        (srgb_lfa, f"Ablation: Variable-Area LFA (no energy eq | PSNR={metrics['Ablation_VarArea_LFA']['psnr_srgb_db']:.1f}dB, corr={metrics['Ablation_VarArea_LFA']['axial_corr']:.3f})"),
        (srgb_seed, f"Baseline: Seed Paper (Sivaram et al. 2025 radial step | PSNR={metrics['Baseline_SeedPaper_CurveStep']['psnr_srgb_db']:.1f}dB, corr={metrics['Baseline_SeedPaper_CurveStep']['axial_corr']:.3f})"),
    ]
    for r_i, (img, title) in enumerate(panels):
        ax = fig.add_subplot(gs[r_i, 0])
        ax.imshow(img, aspect="auto", extent=[0, 6.0, -1.38, 1.38])
        z_wall = np.linspace(0, 6.0, 200)
        R_wall = geissler_radius(z_wall / 100.0, 0.06) * 100.0
        ax.plot(z_wall, R_wall, "w-", lw=0.8, alpha=0.5)
        ax.plot(z_wall, -R_wall, "w-", lw=0.8, alpha=0.5)
        ax.set_title(title, fontsize=8.5)
        ax.set_ylabel("y (cm)", fontsize=8)
        if r_i == 4:
            ax.set_xlabel("Axial position z (cm): Cathode (0) ---> Constriction (3.1) ---> Anode (6.0)")

    z_cm = ref2d["z"] * 100.0
    u_w = 2.0 * ref2d["u_c"] * (1.0 / len(ref2d["u_c"]))
    ne_2d_avg = np.sum(ref2d["ne"] * u_w[None, :], axis=1)
    eps_2d_avg = np.sum(ref2d["eps_bar"] * ref2d["ne"] * u_w[None, :], axis=1) / np.maximum(ne_2d_avg, 1e6)

    ax1 = fig.add_subplot(gs[0:2, 1])
    ax1.semilogy(z_cm, ne_2d_avg, "b-", lw=2.2, label="2D Ref <n_e>")
    ax1.semilogy(z_cm, q1d["ne"], "r--", lw=2.0, label="Proposed Q1D n_e")
    ax1.semilogy(z_cm, u1d["ne"], "g:", lw=1.6, label="Uniform-1D n_e")
    ax1.set_title("Area-Averaged Electron Density n_e(z)", fontsize=10)
    ax1.set_ylabel("n_e (m^-3)")
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    ax2 = fig.add_subplot(gs[2:4, 1])
    ax2.plot(z_cm, eps_2d_avg, "b-", lw=2.2, label="2D Ref <eps_bar>")
    ax2.plot(z_cm, q1d["eps_bar"], "r--", lw=2.0, label="Proposed Q1D eps_bar")
    ax2.plot(z_cm, u1d["eps_bar"], "g:", lw=1.6, label="Uniform-1D eps_bar")
    ax2.set_title("Electron Mean Energy eps_bar(z) — Constriction Heating!", fontsize=10)
    ax2.set_ylabel("Mean Energy (eV)")
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    ax3 = fig.add_subplot(gs[4, 1])
    iz_con = int(0.52 * len(z_cm))
    iz_pc = int(0.80 * len(z_cm))
    u = ref2d["u_c"]
    ax3.plot(u, ref2d["ne"][iz_pc] / ref2d["ne"][iz_pc, 0], "b-", lw=2, label="2D Ref (wide PC)")
    ax3.plot(u, ref2d["ne"][iz_con] / ref2d["ne"][iz_con, 0], "c-", lw=2, label="2D Ref (constriction)")
    ax3.plot(u, bessel_j0(2.405 * u), "r--", lw=2, label="Schottky J0(2.405 r/R)")
    ax3.plot(u, (u < 0.47).astype(float), "k:", lw=1.5, label="Seed Paper step")
    ax3.set_title("Radial Density Profile n_e(r/R)", fontsize=10)
    ax3.set_xlabel("Normalized radius r / R(z)")
    ax3.set_ylabel("n_e / n_axis")
    ax3.legend(fontsize=7, loc="upper right")
    ax3.grid(True, alpha=0.3)

    plt.savefig(OUTDIR / "exp04_geissler_2d_vs_q1d.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved plot to", OUTDIR / "exp04_geissler_2d_vs_q1d.png")


if __name__ == "__main__":
    main()
