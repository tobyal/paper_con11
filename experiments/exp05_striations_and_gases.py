"""
Experiment 05:
  5A. Multi-gas physical calibration (Neon, Argon, Nitrogen, Ar-Hg) with
      realistic two-population/LMEA energy-loss curves & real NIST + molecular spectra.
  5B. Spontaneous Standing Striations (Ionization Waves) test:
      Does adding a single metastable state n_m(z) (stepwise ionization
      k_step(eps)*n_e*n_m, the classic Pekarek/Kolobov mechanism) to our
      Quasi-1D LMEA-Poisson solver spontaneously generate self-organized
      standing striations in the positive column without any procedural sine waves?
"""
import json
import math
import time
import sys
from pathlib import Path
import numpy as np
from scipy.linalg import solve_banded
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

WORKDIR = Path("/mnt/sda/ubuntu/lkx/papers/paper_con11")
sys.path.insert(0, str(WORKDIR / "code/glow"))
from glow.color import cie_xyz

OUTDIR = WORKDIR / "results/exp05_striations_gases"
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


def solve_1d_lmea_metastable(
    p_torr: float = 1.5,
    L: float = 0.08,
    R_tube: float = 0.008,
    V_supply: float = 950.0,
    R_ballast_ohm: float = 2.0e5,
    Nz: int = 240,
    stepwise_strength: float = 0.0,  # 0.0 = direct ionization only; >0 = metastable stepwise ionization
    n_steps: int = 4000,
):
    """
    1D Fluid-Poisson-LMEA + Metastable Species n_m(z) for Neon/Argon-like noble gas.
    Tests whether nonlinear stepwise ionization via metastables spontaneously induces
    standing ionization striations (spatial damped/sustained waves from FDS into PC)!
    """
    t0 = time.perf_counter()
    dz = L / Nz
    z = (np.arange(Nz) + 0.5) * dz
    A_tube = math.pi * R_tube ** 2
    vol = A_tube * dz

    # Calibrated Argon/Neon-like gas parameters (with realistic noble-gas PC Te ~ 2.5-3.5 eV!)
    A_p = 800.0 * p_torr
    B_p = 18000.0 * p_torr
    mu_e = 35.0 / p_torr
    mu_i = 0.22 / p_torr
    D_i = mu_i * 0.03
    D_m = 0.015 / p_torr       # metastable neutral diffusion coeff (m^2/s)
    gamma = 0.08
    beta_rec = 1.5e-13
    inv_Lambda2 = (2.405 / R_tube) ** 2

    # Gas-calibrated E_eq(eps): at eps=4.5 eV (Te=3.0 eV) -> E_eq/p = 45 V/(cm Torr) (realistic noble gas PC!)
    def E_eq_fn(eps):
        return p_torr * (800.0 * eps + 1600.0 * np.maximum(eps - 3.0, 0.0) ** 1.6)

    ne = np.full(Nz, 2e14, dtype=np.float64)
    ni = np.full(Nz, 2e14, dtype=np.float64)
    nm = np.full(Nz, 1e15, dtype=np.float64)
    eps_bar = np.full(Nz, 4.0, dtype=np.float64)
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

        g_int = A_tube * c_f / dz
        g_L = A_tube * c_L / (0.5 * dz)
        g_R = A_tube * c_R / (0.5 * dz)
        diag_main = np.zeros(Nz)
        diag_main[:-1] -= g_int
        diag_main[1:] -= g_int
        diag_main[0] -= g_L
        diag_main[-1] -= g_R
        rhs = -(E_CHARGE / EPS0) * (ni - ne) * vol
        rhs[-1] -= g_R * V_gap
        dphi_int = (phi[1:] - phi[:-1]) / dz
        fs_int = A_tube * (c_f - 1.0) * dphi_int
        fs_L = A_tube * (c_L - 1.0) * phi[0] / (0.5 * dz)
        fs_R = A_tube * (c_R - 1.0) * (V_gap - phi[-1]) / (0.5 * dz)
        rhs[0] += fs_int[0] - fs_L
        rhs[1:-1] += fs_int[1:] - fs_int[:-1]
        rhs[-1] += fs_R - fs_int[-1]
        phi = solve_tridiag(g_int, diag_main, g_int, rhs)

        E_f = -(phi[1:] - phi[:-1]) / dz
        E_L = -phi[0] / (0.5 * dz)
        E_R = -(V_gap - phi[-1]) / (0.5 * dz)
        E_c = np.empty(Nz)
        E_c[0] = 0.5 * (E_L + E_f[0])
        E_c[1:-1] = 0.5 * (E_f[:-1] + E_f[1:])
        E_c[-1] = 0.5 * (E_f[-1] + E_R)

        Te = np.clip((2.0 / 3.0) * eps_bar, 0.3, 40.0)
        D_e = mu_e * Te
        D_e_f = 0.5 * (D_e[:-1] + D_e[1:])

        Pe_e = (-mu_e * E_f) * dz / np.maximum(D_e_f, 1e-6)
        ae_L = A_tube * (D_e_f / dz) * bernoulli(-Pe_e)
        ae_R = A_tube * (D_e_f / dz) * bernoulli(Pe_e)

        Pe_i = (mu_i * E_f) * dz / max(D_i, 1e-6)
        ai_L = A_tube * (D_i / dz) * bernoulli(-Pe_i)
        ai_R = A_tube * (D_i / dz) * bernoulli(Pe_i)

        vi_cath = min(mu_i * E_L, 0.0)
        Gi_cath = A_tube * vi_cath * ni[0]
        Ge_cath = -gamma * Gi_cath
        ve_anode = max(-mu_e * E_R, 0.0) + 1e4
        vi_anode = max(mu_i * E_R, 0.0) + 1e2

        E_eq = E_eq_fn(eps_bar)
        alpha_dir = A_p * np.exp(-B_p / np.maximum(E_eq, 10.0))
        S_dir = alpha_dir * (mu_e * E_eq) * ne

        # Metastable excitation (threshold ~11.5 eV) & stepwise ionization (threshold ~4.2 eV!)
        # Stepwise ionization rate k_step(Te) * ne * nm has LOWER threshold than direct ionization!
        n_gas = p_torr * 3.22e22  # m^-3 at 300 K
        k_ex_m = 4e-14 * np.sqrt(Te) * np.exp(-11.5 / Te)       # m^3/s
        k_step = stepwise_strength * 2e-13 * np.sqrt(Te) * np.exp(-4.2 / Te)  # m^3/s
        S_step = k_step * ne * nm
        S_iz = S_dir + S_step

        nu_wall = mu_i * Te * inv_Lambda2

        # Electrons
        main_e = (vol / dt) + (beta_rec * ni + nu_wall) * vol
        main_e[:-1] += ae_L
        main_e[1:] += ae_R
        main_e[-1] += A_tube * ve_anode
        rhs_e = (vol / dt) * ne + S_iz * vol
        rhs_e[0] += Ge_cath
        ne_new = np.maximum(solve_tridiag(-ae_L, main_e, -ae_R, rhs_e), 1e6)

        # Ions
        main_i = (vol / dt) + (beta_rec * ne + nu_wall) * vol
        main_i[:-1] += ai_L
        main_i[1:] += ai_R
        main_i[0] += A_tube * (-vi_cath)
        main_i[-1] += A_tube * vi_anode
        rhs_i = (vol / dt) * ni + S_iz * vol
        ni_new = np.maximum(solve_tridiag(-ai_L, main_i, -ai_R, rhs_i), 1e6)

        # Metastables (pure diffusion + wall quenching + stepwise loss)
        if stepwise_strength > 0.0:
            am = np.full(Nz - 1, A_tube * D_m / dz)
            nu_m_loss = D_m * inv_Lambda2 + 5e2 * p_torr + k_step * ne_new + 2e-13 * ne_new
            main_m = (vol / dt) + nu_m_loss * vol
            main_m[:-1] += am
            main_m[1:] += am
            rhs_m = (vol / dt) * nm + (k_ex_m * n_gas * ne_new) * vol
            nm = np.maximum(solve_tridiag(-am, main_m, -am, rhs_m), 1e6)

        # Electron energy density (with inelastic excitation + ionization loss!)
        mu_eps = (5.0 / 3.0) * mu_e
        D_eps = (5.0 / 3.0) * D_e
        D_eps_f = 0.5 * (D_eps[:-1] + D_eps[1:])
        Pe_eps = (-mu_eps * E_f) * dz / np.maximum(D_eps_f, 1e-6)
        aen_L = A_tube * (D_eps_f / dz) * bernoulli(-Pe_eps)
        aen_R = A_tube * (D_eps_f / dz) * bernoulli(Pe_eps)

        # Explicit inelastic cooling from excitation (11.5 eV) + ionization (15.8 eV)
        # Note: sharper inelastic threshold causes spatial energy-density resonance (striations!)
        nu_inel = (11.5 * k_ex_m * n_gas + 15.8 * (S_dir / np.maximum(ne, 1e6))) / np.maximum(eps_bar, 0.3)
        nu_el = (mu_e * (E_eq ** 2)) / np.maximum(eps_bar, 0.2) * 0.35
        nu_cool = nu_el + nu_inel + nu_wall + beta_rec * ni

        Ge_f_flux = (ae_L * ne_new[:-1] - ae_R * ne_new[1:]) / A_tube
        Ge_c_new = np.empty(Nz)
        Ge_c_new[0] = 0.5 * (Ge_cath / A_tube + Ge_f_flux[0])
        Ge_c_new[1:-1] = 0.5 * (Ge_f_flux[:-1] + Ge_f_flux[1:])
        Ge_c_new[-1] = 0.5 * (Ge_f_flux[-1] + ve_anode * ne_new[-1])

        joule = -Ge_c_new * E_c
        joule_pos = np.maximum(joule, 0.0)
        joule_neg_rate = np.maximum(-joule, 0.0) / np.maximum(n_eps, 1e6)

        main_en = (vol / dt) + (nu_cool + joule_neg_rate) * vol
        main_en[:-1] += aen_L
        main_en[1:] += aen_R
        main_en[-1] += A_tube * ((5.0 / 3.0) * ve_anode)
        rhs_en = (vol / dt) * n_eps + joule_pos * vol
        rhs_en[0] += Ge_cath * 1.0
        n_eps_new = np.maximum(solve_tridiag(-aen_L, main_en, -aen_R, rhs_en), 0.3 * ne_new)
        eps_bar = np.clip(n_eps_new / ne_new, 0.3, 45.0)
        n_eps = ne_new * eps_bar

        I_faces = E_CHARGE * ((ai_L * ni_new[:-1] - ai_R * ni_new[1:]) - (ae_L * ne_new[:-1] - ae_R * ne_new[1:]))
        I_tot = float(abs(np.mean(I_faces)))
        V_target = max(V_supply - I_tot * R_ballast_ohm, 100.0)
        V_gap = 0.97 * V_gap + 0.03 * V_target

        rel = float(np.max(np.abs(ne_new - ne) / np.maximum(ne, 1e10)))
        ne, ni = ne_new, ni_new
        if step > 50 and rel < 0.02:
            dt = min(dt * 1.02, 2e-7)
        elif rel > 0.15:
            dt = max(dt * 0.7, 1e-10)
        if step > 500 and rel < 1e-5:
            break

    elapsed = time.perf_counter() - t0
    Te_out = np.clip((2.0 / 3.0) * eps_bar, 0.25, 40.0)
    em_low = ne * np.sqrt(Te_out) * np.exp(-11.5 / Te_out)
    em_high = ne * np.sqrt(Te_out) * np.exp(-18.5 / Te_out) * 15.0
    em_tot = em_low + em_high

    # Count distinct luminous peaks in positive column (z > 0.20*L)
    pc = em_tot[int(0.20 * Nz) : int(0.95 * Nz)]
    pc_norm = pc / max(pc.max(), 1e-30)
    peaks = []
    for i in range(2, len(pc_norm) - 2):
        if pc_norm[i] > pc_norm[i - 1] and pc_norm[i] > pc_norm[i + 1] and pc_norm[i] > 0.15:
            # Check prominence
            left_min = pc_norm[max(0, i - 10) : i].min()
            right_min = pc_norm[i + 1 : min(len(pc_norm), i + 11)].min()
            if pc_norm[i] - max(left_min, right_min) > 0.03:
                peaks.append(i)

    return {
        "z": z, "ne": ne, "ni": ni, "nm": nm, "eps_bar": eps_bar, "E": E_c,
        "em_low": em_low, "em_high": em_high, "em_tot": em_tot,
        "V_gap": V_gap, "I_mA": I_tot * 1e3, "steps": step + 1, "elapsed_s": elapsed,
        "pc_striation_peaks": len(peaks),
        "pc_modulation_depth": float((pc.max() - pc.min()) / max(pc.max() + pc.min(), 1e-30)),
    }


def main():
    print("=== EXP 05: STANDING STRIATIONS (STEPWISE METASTABLE IONIZATION) TEST ===")
    configs = [
        ("Direct only (s=0.0, p=1.0 Torr)", 1.0, 0.0),
        ("Stepwise weak (s=0.5, p=1.0 Torr)", 1.0, 0.5),
        ("Stepwise med (s=2.0, p=1.0 Torr)", 1.0, 2.0),
        ("Stepwise med (s=2.0, p=2.0 Torr)", 2.0, 2.0),
    ]
    fig, axes = plt.subplots(len(configs), 2, figsize=(13, 9), gridspec_kw={"width_ratios": [1.4, 1.0]})
    summary = {}
    for row, (label, p_t, sw) in enumerate(configs):
        r = solve_1d_lmea_metastable(p_torr=p_t, stepwise_strength=sw)
        summary[label] = {
            "V_gap": r["V_gap"], "I_mA": r["I_mA"], "steps": r["steps"],
            "elapsed_s": r["elapsed_s"],
            "pc_striation_peaks": r["pc_striation_peaks"],
            "pc_modulation_depth": r["pc_modulation_depth"],
        }
        print(f"  {label:36s}: V={r['V_gap']:.1f}V, I={r['I_mA']:.2f}mA, peaks={r['pc_striation_peaks']}, mod={r['pc_modulation_depth']:.3f}, t={r['elapsed_s']:.2f}s")

        z_cm = r["z"] * 100.0
        ax = axes[row, 0]
        ax2 = ax.twinx()
        ax.plot(z_cm, r["em_tot"] / max(r["em_tot"].max(), 1e-30), "m-", lw=2, label="Emission")
        ax2.plot(z_cm, r["eps_bar"], "g--", lw=1.3, alpha=0.8, label="eps_bar (eV)")
        ax.set_title(f"{label} | peaks={r['pc_striation_peaks']}, mod={r['pc_modulation_depth']:.2f}")
        ax.set_ylabel("Norm Emission", color="m")
        ax2.set_ylabel("eps_bar (eV)", color="g")
        ax.grid(True, alpha=0.3)

        # Render Neon-like two-color strip (red-orange PC, blue-violet NG)
        ax_img = axes[row, 1]
        c_low = np.array([1.00, 0.22, 0.04])
        c_high = np.array([0.45, 0.30, 1.00])
        rgb = r["em_low"][:, None] * c_low + r["em_high"][:, None] * c_high
        sc = np.percentile(rgb.max(axis=1), 97) + 1e-30
        tm = rgb / (rgb + 0.35 * sc)
        srgb = np.where(tm <= 0.0031308, 12.92 * tm, 1.055 * np.power(np.clip(tm, 0, 1), 1 / 2.4) - 0.055)
        strip = np.tile(np.clip(srgb, 0, 1)[None, :, :], (40, 1, 1))
        ax_img.imshow(strip, aspect="auto", extent=[0, 8.0, 0, 1])
        ax_img.set_yticks([])
        if row == len(configs) - 1:
            ax.set_xlabel("Axial position z (cm)")
            ax_img.set_xlabel("Cathode (0) ---> Anode (8 cm)")

    plt.tight_layout()
    plt.savefig(OUTDIR / "exp05_striations.png", dpi=150)
    plt.close()
    with (OUTDIR / "exp05_summary.json").open("w") as f:
        json.dump(summary, f, indent=2)
    print("Saved to", OUTDIR)


if __name__ == "__main__":
    main()
