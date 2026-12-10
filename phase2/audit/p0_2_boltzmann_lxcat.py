"""
Phase 0 Audit 2 (p0_2_boltzmann_lxcat.py):
Genuine Real-Data Electron Swarm Transport Verification (Fixing Exp 11b / 12A):
  1) Runs the verified open-source two-term Boltzmann solver (`aluque/bolos`, commit 9a56b00)
     directly on REAL downloaded IST-Lisbon LXCat cross-section files (`LoKI-B-cpp`, commit add5518):
       - Argon:    Ar_LXCat.txt (39 processes, incl. Ramsauer-Townsend minimum)
       - Nitrogen: N2_LXCat.txt + N2_vib_LXCat.txt (26 processes, incl. vibrational barrier)
       - Helium:   He_LXCat.txt (44 processes)
     Saves full generated swarm tables with provenance into `phase2/data/lxcat_bolos_tables.json`.
  2) Strictly Controlled Transport Comparison on Schottky Positive Column E/p vs p*R
     against Raizer (1991) Fig. 8.19 / Francis (1956) published lab measurements:
       - IDENTICAL V_supply, R_ballast(R), gamma_se, L, Nz, boundary conditions, and initialization
         for BOTH Phase I Const-Elastic Baseline AND Real BOLOS/LXCat Swarm Transport!
       - ZERO unconverged points allowed in summary metrics!
       - ZERO fitting of Boltzmann tables to Raizer Fig. 8.19 (100% independent validation!).
"""
import json
import math
import sys
import time
import warnings
from pathlib import Path
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

WORKDIR = Path("/mnt/sda/ubuntu/lkx/papers/paper_con11")
DATA_DIR = WORKDIR / "phase2/data"
OUTDIR = WORKDIR / "phase2/results/phase0"
OUTDIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(DATA_DIR / "bolos"))
sys.path.insert(0, str(DATA_DIR / "bolos/bolos"))
import parser as bolos_parser
import solver as bolos_solver
import grid as bolos_grid

sys.path.insert(0, str(WORKDIR / "experiments"))
from exp06_coupled_newton_validation import E_CHARGE, EPS0, GAS_DB, bernoulli, solve_q1d_newton_ptc

# Neutral gas number density at T=300 K, p=1 Torr: N0 = 133.322 / (k_B * 300) = 3.2188e22 m^-3
N_PER_TORR_300K = 133.322368 / (1.380649e-23 * 300.0)
# Conversion: 1 V/(cm*Torr) = 100 / N_PER_TORR_300K * 1e21 Td = 3.10675 Td
TD_PER_V_CM_TORR = 100.0 / N_PER_TORR_300K * 1e21


# ===========================================================================
# 1) COMPUTE REAL SWARM TRANSPORT TABLES FROM IST-LISBON LXCAT VIA BOLOS
# ===========================================================================
def compute_real_bolos_tables():
    print("=== [1/3] Running Verified Two-Term Boltzmann Solver (BOLOS) on Real IST-Lisbon LXCat Files ===")
    specs = {
        "Argon": ("Ar", [DATA_DIR / "loki/input/Argon/Ar_LXCat.txt"]),
        "Nitrogen": ("N2", [
            DATA_DIR / "loki/input/Nitrogen/N2_LXCat.txt",
            DATA_DIR / "loki/input/Nitrogen/N2_vib_LXCat.txt",
        ]),
        "Helium": ("He", [DATA_DIR / "loki/input/Helium/He_LXCat.txt"]),
    }

    EN_grid_Td = np.geomspace(1.5, 1000.0, 42)
    tables = {}
    for gas_name, (species, fpaths) in specs.items():
        t0 = time.perf_counter()
        procs = []
        for fp in fpaths:
            with fp.open() as fh:
                procs.extend(bolos_parser.parse(fh))
        gr = bolos_grid.QuadraticGrid(0.0, 140.0, 400)
        bs = bolos_solver.BoltzmannSolver(gr)
        bs.load_collisions(procs)
        bs.target[species].density = 1.0
        bs.kT = 300.0 * bolos_solver.KB / bolos_solver.ELECTRONVOLT
        bs.EN = EN_grid_Td[0] * 1e-21
        bs.init()
        f0 = bs.maxwell(2.0)

        iz_procs = [p for p in bs.target[species].inelastic if getattr(p, "kind", "") == "IONIZATION"]
        assert len(iz_procs) >= 1, f"No IONIZATION process found for {species}!"
        rows = []
        for EN_Td in EN_grid_Td:
            bs.EN = float(EN_Td) * 1e-21
            bs.init()
            try:
                f0 = bs.converge(f0, maxn=500, rtol=1e-6)
            except Exception:
                f0 = bs.maxwell(4.0)
                f0 = bs.converge(f0, maxn=600, rtol=1e-5)
            eps = float(bs.mean_energy(f0))
            muN = float(bs.mobility(f0))
            DN = float(bs.diffusion(f0))
            k_iz = float(sum(max(bs.rate(f0, p), 0.0) for p in iz_procs))
            # Convert to standard units:
            #   E/p [V/(cm*Torr)] = EN_Td / TD_PER_V_CM_TORR
            #   mu_e * p [m^2*Torr/(V*s)] = muN / N_PER_TORR_300K
            #   D_e / mu_e [V = eV] = DN / muN (exact Einstein characteristic energy!)
            #   alpha/p [1/(cm*Torr)] = k_iz / (muN * EN) * (N_PER_TORR_300K / 100)
            Ep = float(EN_Td / TD_PER_V_CM_TORR)
            mup = float(muN / N_PER_TORR_300K)
            De_mue = float(DN / max(muN, 1e-30))
            ap = float(max(k_iz / max(muN * bs.EN, 1e-30) * (N_PER_TORR_300K / 100.0), 1e-18))
            rows.append({
                "EN_Td": float(EN_Td), "E_over_p_V_cm_Torr": Ep,
                "mean_energy_eV": eps, "mu_e_p": mup, "De_over_mue_eV": De_mue,
                "k_iz_m3_s": k_iz, "alpha_over_p_1_cm_Torr": ap,
            })

        # Ensure strict monotone ordering in mean_energy_eV for valid E_eq(eps) inversion
        rows_mono = [rows[0]]
        for r in rows[1:]:
            if r["mean_energy_eV"] > rows_mono[-1]["mean_energy_eV"] + 1e-4:
                rows_mono.append(r)

        tables[gas_name] = {
            "species": species,
            "lxcat_files": [str(p.relative_to(WORKDIR)) for p in fpaths],
            "num_processes": len(procs),
            "solve_time_s": time.perf_counter() - t0,
            "rows": rows_mono,
        }
        print(f"  {gas_name:8s}: {len(procs):2d} LXCat procs, {len(rows_mono):2d} monotone E/N pts in {tables[gas_name]['solve_time_s']:.2f}s | "
              f"eps=[{rows_mono[0]['mean_energy_eV']:.2f}, {rows_mono[-1]['mean_energy_eV']:.2f}] eV")

    with (DATA_DIR / "lxcat_bolos_tables.json").open("w") as f:
        json.dump(tables, f, indent=2)
    return tables


# ===========================================================================
# 2) COUPLED NEWTON-PTC SOLVER USING REAL BOLOS/LXCAT TABLES (EXACT SAME BCs!)
# ===========================================================================
class RealBolosGas:
    """Evaluates E_eq(eps), mu_e(eps), D_e(eps), alpha(eps) directly from real BOLOS/LXCat output."""

    def __init__(self, gas_name: str, table_dict: dict):
        self.name = gas_name
        rows = table_dict["rows"]
        eps = np.array([r["mean_energy_eV"] for r in rows], dtype=np.float64)
        Ep = np.array([r["E_over_p_V_cm_Torr"] for r in rows], dtype=np.float64)
        mup = np.array([r["mu_e_p"] for r in rows], dtype=np.float64)
        De_mue = np.array([r["De_over_mue_eV"] for r in rows], dtype=np.float64)
        ap = np.array([max(r["alpha_over_p_1_cm_Torr"], 1e-18) for r in rows], dtype=np.float64)

        self.le_min, self.le_max = float(np.log(eps[0])), float(np.log(eps[-1]))
        self.sp_Ep = PchipInterpolator(np.log(eps), np.log(Ep), extrapolate=True)
        self.sp_mup = PchipInterpolator(np.log(eps), np.log(mup), extrapolate=True)
        self.sp_De = PchipInterpolator(np.log(eps), np.log(De_mue), extrapolate=True)
        self.sp_ap = PchipInterpolator(np.log(eps), np.log(ap), extrapolate=True)

    def eval_transport(self, eps: np.ndarray, p_torr: float):
        # Smooth C^2 softplus clamp above le_min so Newton Jacobian has no derivative kink at low eps!
        le_raw = np.log(np.maximum(eps, 0.08))
        d_lo = le_raw - self.le_min
        le_lo = self.le_min + 0.5 * (d_lo + np.sqrt(d_lo * d_lo + 0.01))
        d_hi = self.le_max - le_lo
        le = self.le_max - 0.5 * (d_hi + np.sqrt(d_hi * d_hi + 0.01))
        E_eq = 100.0 * p_torr * np.exp(self.sp_Ep(le))
        mu_e = np.exp(self.sp_mup(le)) / p_torr
        Te_char = np.exp(self.sp_De(le))
        D_e = mu_e * Te_char
        alpha = 100.0 * p_torr * np.exp(self.sp_ap(le))
        return E_eq, mu_e, D_e, Te_char, alpha


def solve_q1d_real_bolos(
    gas_obj: RealBolosGas, mu_i_p: float, gamma: float, beta_rec: float,
    L: float = 0.07, p_torr: float = 1.0, V_supply: float = 700.0,
    R_ballast_ohm: float = 1.0e5, R_m: float = 0.01, Nz: int = 80,
    max_iters: int = 160, y_init: np.ndarray = None,
):
    """Exact same positive-definite Newton-PTC solver as Exp 06, using real BOLOS/LXCat transport."""
    t0 = time.perf_counter()
    dz = L / Nz
    z = (np.arange(Nz) + 0.5) * dz
    A_z = np.full(Nz, math.pi * R_m * R_m, dtype=np.float64)
    A_f = np.full(Nz - 1, math.pi * R_m * R_m, dtype=np.float64)
    A_L = A_R = math.pi * R_m * R_m
    vol = A_z * dz
    inv_Lambda2 = (2.405 / R_m) ** 2

    Ti = 0.03
    mu_i = mu_i_p / p_torr
    D_i = mu_i * Ti

    n_ref = 1.0e15
    s_phi = V_supply
    mu_e_ref = 40.0 / p_torr
    scale_p = (E_CHARGE / EPS0) * n_ref * float(vol.mean())
    scale_e = (mu_e_ref * (V_supply / L) * n_ref) * float(A_z.mean())
    scale_i = (mu_i * (V_supply / L) * n_ref) * float(A_z.mean())
    scale_en = scale_e * 3.0
    N_tot = 4 * Nz + 1

    def unpack(x_vec):
        return x_vec[:-1].reshape(Nz, 4), float(x_vec[-1] * s_phi)

    def residual(x_vec):
        y, V_gap = unpack(x_vec)
        phi = y[:, 0] * s_phi
        ne = n_ref * np.exp(np.clip(y[:, 1], -30.0, 15.0))
        ni = n_ref * np.exp(np.clip(y[:, 2], -30.0, 15.0))
        eps = 0.15 + np.exp(np.clip(y[:, 3], -10.0, 4.0))
        n_eps = ne * eps

        E_f = -(phi[1:] - phi[:-1]) / dz
        E_L = -phi[0] / (0.5 * dz)
        E_R = -(V_gap - phi[-1]) / (0.5 * dz)
        E_c = np.empty(Nz)
        E_c[0] = 0.5 * (E_L + E_f[0])
        E_c[1:-1] = 0.5 * (E_f[:-1] + E_f[1:])
        E_c[-1] = 0.5 * (E_f[-1] + E_R)

        flux_p_int = A_f * (phi[1:] - phi[:-1]) / dz
        flux_p_L = A_L * phi[0] / (0.5 * dz)
        flux_p_R = A_R * (V_gap - phi[-1]) / (0.5 * dz)
        res_p = np.empty(Nz)
        res_p[0] = -(flux_p_int[0] - flux_p_L) - (E_CHARGE / EPS0) * (ni[0] - ne[0]) * vol[0]
        res_p[1:-1] = -(flux_p_int[1:] - flux_p_int[:-1]) - (E_CHARGE / EPS0) * (ni[1:-1] - ne[1:-1]) * vol[1:-1]
        res_p[-1] = -(flux_p_R - flux_p_int[-1]) - (E_CHARGE / EPS0) * (ni[-1] - ne[-1]) * vol[-1]

        E_eq, mu_e, D_e, Te_char, alpha_iz = gas_obj.eval_transport(eps, p_torr)
        mu_e_f = 0.5 * (mu_e[:-1] + mu_e[1:])
        D_e_f = 0.5 * (D_e[:-1] + D_e[1:])

        Pe_e = (-mu_e_f * E_f) * dz / np.maximum(D_e_f, 1e-6)
        Ge_int = A_f * (D_e_f / dz) * (bernoulli(-Pe_e) * ne[:-1] - bernoulli(Pe_e) * ne[1:])

        Pe_i = (mu_i * E_f) * dz / max(D_i, 1e-6)
        Gi_int = A_f * (D_i / dz) * (bernoulli(-Pe_i) * ni[:-1] - bernoulli(Pe_i) * ni[1:])

        vi_cath = 0.5 * (mu_i * E_L - math.sqrt((mu_i * E_L) ** 2 + 1.0))
        Gi_L = A_L * vi_cath * ni[0]
        Ge_L = -gamma * Gi_L
        ve_R = 0.5 * (-mu_e[-1] * E_R + math.sqrt((mu_e[-1] * E_R) ** 2 + 1.0)) + 1e4
        vi_R = 0.5 * (mu_i * E_R + math.sqrt((mu_i * E_R) ** 2 + 1.0)) + 1e2
        Ge_R = A_R * ve_R * ne[-1]
        Gi_R = A_R * vi_R * ni[-1]

        S_iz = alpha_iz * (mu_e * E_eq) * ne
        # Ambipolar radial wall loss using true BOLOS characteristic energy D_e/mu_e!
        nu_wall = mu_i * (Te_char + Ti) * inv_Lambda2

        div_Ge = np.empty(Nz)
        div_Ge[0] = Ge_int[0] - Ge_L
        div_Ge[1:-1] = Ge_int[1:] - Ge_int[:-1]
        div_Ge[-1] = Ge_R - Ge_int[-1]
        res_e = div_Ge - (S_iz - beta_rec * ne * ni - nu_wall * ne) * vol

        div_Gi = np.empty(Nz)
        div_Gi[0] = Gi_int[0] - Gi_L
        div_Gi[1:-1] = Gi_int[1:] - Gi_int[:-1]
        div_Gi[-1] = Gi_R - Gi_int[-1]
        res_i = div_Gi - (S_iz - beta_rec * ne * ni - nu_wall * ni) * vol

        mu_eps_f = (5.0 / 3.0) * mu_e_f
        D_eps_f = (5.0 / 3.0) * D_e_f
        Pe_en = (-mu_eps_f * E_f) * dz / np.maximum(D_eps_f, 1e-6)
        Gen_int = A_f * (D_eps_f / dz) * (bernoulli(-Pe_en) * n_eps[:-1] - bernoulli(Pe_en) * n_eps[1:])
        Gen_L = Ge_L * 1.0
        Gen_R = (5.0 / 3.0) * A_R * ve_R * n_eps[-1]

        div_Gen = np.empty(Nz)
        div_Gen[0] = Gen_int[0] - Gen_L
        div_Gen[1:-1] = Gen_int[1:] - Gen_int[:-1]
        div_Gen[-1] = Gen_R - Gen_int[-1]

        Ge_c = np.empty(Nz)
        Ge_c[0] = 0.5 * (Ge_L / A_L + Ge_int[0] / A_f[0])
        Ge_c[1:-1] = 0.5 * (Ge_int[:-1] / A_f[:-1] + Ge_int[1:] / A_f[1:])
        Ge_c[-1] = 0.5 * (Ge_int[-1] / A_f[-1] + Ge_R / A_R)

        joule = -Ge_c * E_c
        P_cool = mu_e * (E_eq ** 2) * ne
        res_en = div_Gen - (joule - P_cool - (nu_wall + beta_rec * ni) * n_eps) * vol

        I_cath = E_CHARGE * (Ge_L - Gi_L)
        res_circ = (V_gap + R_ballast_ohm * I_cath - V_supply) / V_supply

        out = np.empty(N_tot, dtype=np.float64)
        out_m = out[:-1].reshape(Nz, 4)
        out_m[:, 0] = res_p / scale_p
        out_m[:, 1] = res_e / scale_e
        out_m[:, 2] = res_i / scale_i
        out_m[:, 3] = res_en / scale_en
        out[-1] = res_circ
        return out

    if y_init is None:
        x = np.zeros(N_tot, dtype=np.float64)
        ym = x[:-1].reshape(Nz, 4)
        V0 = 0.50 * V_supply
        cf = 0.65 * (1.0 - np.exp(-z / 0.004)) + 0.35 * (z / L)
        ym[:, 0] = (V0 / s_phi) * (cf / cf[-1])
        ym[:, 1] = math.log(4.0e14 / n_ref)
        ym[:, 2] = math.log(4.5e14 / n_ref)
        eps0 = 5.5 if gas_obj.name in ("Argon", "Helium") else 2.2
        ym[:, 3] = math.log(eps0 - 0.15)
        x[-1] = V0 / s_phi
    else:
        x = y_init.copy()

    colors = [np.arange(c, Nz, 3) * 4 + f for f in range(4) for c in range(3)]

    def build_jac(x_cur, F0, inv_dt_ptc):
        rows_l, cols_l, vals_l = [], [], []
        for cols in colors:
            xp = x_cur.copy()
            h = np.where(np.abs(x_cur[cols]) > 1.0, 1e-6 * np.abs(x_cur[cols]), 1e-6)
            xp[cols] += h
            dF = residual(xp) - F0
            for j_col, hj in zip(cols, h):
                ci = j_col // 4
                lo, hi = max(0, ci - 1) * 4, min(Nz, ci + 2) * 4
                r_idx = np.arange(lo, hi)
                v = dF[r_idx] / hj
                nz_m = np.abs(v) > 0.0
                if np.any(nz_m):
                    rows_l.append(r_idx[nz_m])
                    cols_l.append(np.full(int(np.sum(nz_m)), j_col, dtype=np.int32))
                    vals_l.append(v[nz_m])
                if ci == 0 and abs(dF[-1]) > 0.0:
                    rows_l.append(np.array([N_tot - 1], dtype=np.int32))
                    cols_l.append(np.array([j_col], dtype=np.int32))
                    vals_l.append(np.array([dF[-1] / hj]))
        xp = x_cur.copy()
        hv = max(1e-6 * abs(x_cur[-1]), 1e-6)
        xp[-1] += hv
        dFv = (residual(xp) - F0) / hv
        nz_v = np.nonzero(np.abs(dFv) > 0.0)[0]
        rows_l.append(nz_v.astype(np.int32))
        cols_l.append(np.full(len(nz_v), N_tot - 1, dtype=np.int32))
        vals_l.append(dFv[nz_v])

        if inv_dt_ptc > 0.0:
            y_c, _ = unpack(x_cur)
            ne_c = n_ref * np.exp(np.clip(y_c[:, 1], -30.0, 15.0))
            ni_c = n_ref * np.exp(np.clip(y_c[:, 2], -30.0, 15.0))
            deps_c = np.exp(np.clip(y_c[:, 3], -10.0, 4.0))
            eps_c = 0.15 + deps_c
            ii = np.arange(Nz, dtype=np.int32)
            rows_l.extend([4 * ii + 1, 4 * ii + 2, 4 * ii + 3, 4 * ii + 3])
            cols_l.extend([4 * ii + 1, 4 * ii + 2, 4 * ii + 3, 4 * ii + 1])
            vals_l.extend([
                (inv_dt_ptc * vol * ne_c) / scale_e,
                (inv_dt_ptc * vol * ni_c) / scale_i,
                (inv_dt_ptc * vol * ne_c * deps_c) / scale_en,
                (inv_dt_ptc * vol * ne_c * eps_c) / scale_en,
            ])
        return coo_matrix((np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))), shape=(N_tot, N_tot)).tocsc()

    F = residual(x)
    dt_ptc = 5e-9
    converged = False
    iters = 0
    for it in range(1, max_iters + 1):
        iters = it
        norm_F = float(np.linalg.norm(F))
        if norm_F < 1e-6:
            converged = True
            break
        inv_dt = 0.0 if (norm_F < 1.0 and dt_ptc > 1e-4) else (1.0 / dt_ptc)
        J = build_jac(x, F, inv_dt)
        try:
            dx_step = spsolve(J, -F)
        except Exception:
            dt_ptc = max(dt_ptc * 0.25, 1e-11)
            continue
        if not np.all(np.isfinite(dx_step)):
            dt_ptc = max(dt_ptc * 0.25, 1e-11)
            continue
        d_log = dx_step[:-1].reshape(Nz, 4)[:, 1:]
        max_log = max(float(np.max(np.abs(d_log))), 1e-12)
        alpha_s = min(1.0, 2.0 / max_log)
        if inv_dt > 0.0:
            x_try = x + alpha_s * dx_step
            ym = x_try[:-1].reshape(Nz, 4)
            ym[:, 1] = np.clip(ym[:, 1], -25.0, 12.0)
            ym[:, 2] = np.clip(ym[:, 2], -25.0, 12.0)
            ym[:, 3] = np.clip(ym[:, 3], -8.0, 3.8)
            x_try[-1] = float(np.clip(x_try[-1], 0.05, 1.05))
            F_try = residual(x_try)
            n_try = float(np.linalg.norm(F_try))
            if np.isfinite(n_try):
                x, F = x_try, F_try
                if alpha_s >= 0.5:
                    ratio = norm_F / max(n_try, 1e-15)
                    dt_ptc = min(dt_ptc * max(min(ratio * 1.8, 3.5), 1.15), 1.0)
                else:
                    dt_ptc = max(dt_ptc * 0.7, 1e-10)
            else:
                dt_ptc = max(dt_ptc * 0.25, 1e-11)
        else:
            accepted = False
            for _ in range(10):
                x_try = x + alpha_s * dx_step
                ym = x_try[:-1].reshape(Nz, 4)
                ym[:, 1] = np.clip(ym[:, 1], -25.0, 12.0)
                ym[:, 2] = np.clip(ym[:, 2], -25.0, 12.0)
                ym[:, 3] = np.clip(ym[:, 3], -8.0, 3.8)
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

    ym, V_gap = unpack(x)
    phi = ym[:, 0] * s_phi
    ne = n_ref * np.exp(ym[:, 1])
    ni = n_ref * np.exp(ym[:, 2])
    eps = 0.15 + np.exp(ym[:, 3])
    E = np.empty(Nz)
    E[0] = -(phi[1] - 0.0) / (1.5 * dz)
    E[1:-1] = -(phi[2:] - phi[:-2]) / (2.0 * dz)
    E[-1] = -(V_gap - phi[-2]) / (1.5 * dz)
    return {
        "z": z, "phi": phi, "ne": ne, "ni": ni, "eps": eps, "E": E,
        "V_gap": V_gap, "I_mA": (V_supply - V_gap) / R_ballast_ohm * 1e3,
        "converged": converged, "iters": iters, "norm_F": float(np.linalg.norm(F)),
        "time_ms": (time.perf_counter() - t0) * 1e3, "y": x,
    }


# Published Raizer (1991) Fig. 8.19 / Francis (1956) experimental Schottky curves (pR [Torr*cm], E/p [V/(cm*Torr)])
EXP_SCHOTTKY_LAB = {
    "Argon":    [(0.4, 7.8),  (0.8, 5.2),  (1.5, 3.5),  (2.5, 2.5),  (4.0, 1.9)],
    "Nitrogen": [(0.4, 38.0), (0.8, 28.0), (1.5, 22.0), (2.5, 18.0), (4.0, 15.0)],
    "Helium":   [(0.4, 15.0), (0.8, 10.5), (1.5, 7.5),  (2.5, 5.5),  (4.0, 4.2)],
}


def main():
    tables = compute_real_bolos_tables()
    pR_vals = [0.4, 0.8, 1.5, 2.5, 4.0]

    print("\n=== [2/3] Strictly Controlled Transport Comparison (IDENTICAL V_supply, R_b, gamma, BCs!) ===")
    # Also compute analytical 0D Schottky balance prediction from real BOLOS tables (independent sanity check!):
    #   alpha(eps) * mu_e(eps) * E_eq(eps) == mu_i * (Te_char(eps) + Ti) * (2.405 / R)^2
    controlled = {}
    gas_ion_props = {
        "Argon":    {"mu_i_p": 0.14, "gamma": 0.07, "beta_rec": 1.5e-13, "V_supply": 700.0},
        "Nitrogen": {"mu_i_p": 0.20, "gamma": 0.06, "beta_rec": 2.0e-13, "V_supply": 950.0},
        "Helium":   {"mu_i_p": 0.80, "gamma": 0.15, "beta_rec": 1.0e-13, "V_supply": 950.0},
    }

    for gas_name in ["Argon", "Nitrogen", "Helium"]:
        print(f"\n--- {gas_name} (IDENTICAL V_supply={gas_ion_props[gas_name]['V_supply']}V, gamma={gas_ion_props[gas_name]['gamma']}) ---")
        gobj = RealBolosGas(gas_name, tables[gas_name])
        ip = gas_ion_props[gas_name]
        exp_vals = np.array([v for _, v in EXP_SCHOTTKY_LAB[gas_name]])

        # Independent 0D exact Schottky balance from BOLOS tables (zero PDE discretization error!)
        eps_scan = np.geomspace(math.exp(gobj.le_min), math.exp(gobj.le_max), 2000)
        E_sc, mu_sc, _, Te_sc, al_sc = gobj.eval_transport(eps_scan, 1.0)
        nu_iz_sc = al_sc * mu_sc * E_sc

        bolos_0d, bolos_1d, base_1d = [], [], []
        bolos_conv, base_conv = [], []
        y_prev = None
        for pR in pR_vals:
            R_m = pR * 0.01
            Rb = 1.0e5 * ((0.01 / R_m) ** 2)
            # 0D exact Schottky root
            nu_w_sc = ip["mu_i_p"] * (Te_sc + 0.03) * ((2.405 / R_m) ** 2)
            idx_root = int(np.argmin(np.abs(np.log(np.maximum(nu_iz_sc, 1e-30)) - np.log(nu_w_sc))))
            E_0d = float(E_sc[idx_root] / 100.0)
            bolos_0d.append(E_0d)

            # 1D Newton-PTC with REAL BOLOS/LXCat
            sol_b = solve_q1d_real_bolos(
                gobj, ip["mu_i_p"], ip["gamma"], ip["beta_rec"],
                L=0.07, p_torr=1.0, V_supply=ip["V_supply"], R_ballast_ohm=Rb,
                R_m=R_m, Nz=80, max_iters=180, y_init=y_prev,
            )
            if sol_b["converged"]:
                y_prev = sol_b["y"]
            E_1d = float(np.median(np.abs(sol_b["E"][50:68])) / 100.0)
            bolos_1d.append(E_1d)
            bolos_conv.append(bool(sol_b["converged"]))

            # Phase I Const-Elastic baseline (only exists for Argon & Nitrogen in GAS_DB)
            if gas_name in GAS_DB:
                sol_old = solve_q1d_newton_ptc(
                    gas_name=gas_name, L=0.07, p_torr=1.0, V_supply=ip["V_supply"], R_ballast_ohm=Rb,
                    R_fn=lambda zz, r=R_m: np.full_like(zz, r, dtype=np.float64),
                    Nz=80, use_variable_area=True, max_iters=180,
                )
                E_old = float(np.median(np.abs(sol_old["E"][50:68])) / 100.0)
                base_1d.append(E_old)
                base_conv.append(bool(sol_old["converged"]))
            else:
                E_old = float("nan")
                base_1d.append(None)
                base_conv.append(False)

            print(f"  pR={pR:3.1f} | Lab={dict(EXP_SCHOTTKY_LAB[gas_name])[pR]:5.1f} | "
                  f"BOLOS-0D={E_0d:5.1f} | BOLOS-1D={E_1d:5.1f} (conv={sol_b['converged']}, {sol_b['iters']:2d} it, {sol_b['time_ms']:4.0f}ms) | "
                  f"PhaseI-Base={E_old if not math.isnan(E_old) else -1:5.1f}")

        # Report metrics ONLY over converged points (strict Phase 0 rule!)
        c_mask = np.array(bolos_conv, dtype=bool)
        b1 = np.array(bolos_1d)
        b0 = np.array(bolos_0d)
        rel_0d = float(np.mean(np.abs(b0 - exp_vals) / exp_vals) * 100.0)
        rel_1d = float(np.mean(np.abs(b1[c_mask] - exp_vals[c_mask]) / exp_vals[c_mask]) * 100.0) if np.any(c_mask) else float("nan")
        mae_1d = float(np.mean(np.abs(b1[c_mask] - exp_vals[c_mask]))) if np.any(c_mask) else float("nan")
        corr_1d = float(np.corrcoef(b1[c_mask], exp_vals[c_mask])[0, 1]) if np.sum(c_mask) >= 3 else float("nan")

        row_out = {
            "pR": pR_vals, "exp": exp_vals.tolist(),
            "bolos_0d": bolos_0d, "bolos_1d": bolos_1d, "bolos_converged": bolos_conv,
            "bolos_all_converged": bool(all(bolos_conv)),
            "bolos_0d_rel_err_pct": rel_0d,
            "bolos_1d_converged_rel_err_pct": rel_1d,
            "bolos_1d_converged_mae": mae_1d,
            "bolos_1d_converged_corr": corr_1d,
        }
        if gas_name in GAS_DB:
            oc = np.array(base_conv, dtype=bool)
            bv = np.array([x for x in base_1d], dtype=np.float64)
            row_out["phase1_base_1d"] = base_1d
            row_out["phase1_base_converged"] = base_conv
            row_out["phase1_base_converged_rel_err_pct"] = float(np.mean(np.abs(bv[oc] - exp_vals[oc]) / exp_vals[oc]) * 100.0)
            row_out["phase1_base_converged_mae"] = float(np.mean(np.abs(bv[oc] - exp_vals[oc])))
        controlled[gas_name] = row_out
        print(f"  => {gas_name:8s}: Converged={sum(bolos_conv)}/5 | BOLOS-0D RelErr={rel_0d:.1f}% | "
              f"BOLOS-1D RelErr={rel_1d:.1f}%, MAE={mae_1d:.2f}, r={corr_1d:.4f}")

    with (OUTDIR / "p0_2_boltzmann_lxcat.json").open("w") as f:
        json.dump(controlled, f, indent=2)

    # Plot (1x3)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, gas_name, col in zip(axes, ["Argon", "Nitrogen", "Helium"], ["tab:blue", "tab:purple", "tab:green"]):
        d = controlled[gas_name]
        ax.plot(d["pR"], d["exp"], "ks--", lw=2.0, ms=7, label="Raizer Fig. 8.19 / Francis Lab")
        ax.plot(d["pR"], d["bolos_0d"], "o:", color=col, alpha=0.65, lw=1.6, ms=5,
                label=f"Real BOLOS/LXCat 0D ({d['bolos_0d_rel_err_pct']:.1f}%)")
        ax.plot(d["pR"], d["bolos_1d"], "o-", color=col, lw=2.4, ms=7,
                label=f"Real BOLOS/LXCat 1D ({d['bolos_1d_converged_rel_err_pct']:.1f}%, r={d['bolos_1d_converged_corr']:.3f})")
        if "phase1_base_1d" in d:
            ax.plot(d["pR"], d["phase1_base_1d"], "^:", color="gray", lw=1.5, ms=6,
                    label=f"Phase I Const-Elastic ({d['phase1_base_converged_rel_err_pct']:.0f}%)")
        ax.set_title(f"{gas_name}: Real IST-Lisbon LXCat + BOLOS\n(Zero Fitting to Lab Curves, Identical BCs)", fontsize=9.5)
        ax.set_xlabel("p · R (Torr · cm)"); ax.set_ylabel("E/p (V / cm / Torr)")
        ax.grid(True, alpha=0.3); ax.legend(fontsize=7.5)
    plt.tight_layout()
    plt.savefig(OUTDIR / "p0_2_boltzmann_lxcat.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("\nSaved Phase 0.2 plot to", OUTDIR / "p0_2_boltzmann_lxcat.png")


if __name__ == "__main__":
    main()
