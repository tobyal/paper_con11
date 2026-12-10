"""
Diagnostic Experiment 01: Quantitative audit of Sivaram et al. (SIGGRAPH 2025)
Glow Discharge solver (both paper formulation and official glow repo).

Checks:
  1A. Radial profile of CurveMedium (tube-bank, double-helix, paper baseline)
      - Does log_E hit clamp(60.0) or recombination saturation?
      - How close is the 256-step ODE+AD solve to simple local equilibrium / 1D analytic curves?
  1B. Axial (laminar) flow along a tube from cathode to anode
      - Can the homogenized 3-species ODE ever produce non-monotonic multi-zone glow
        (cathode dark space -> negative glow -> Faraday dark space -> positive column -> striations)?
  1C. Spectral emission audit across all 13 gases in gases.csv
      - Paper Boltzmann vs Repo Druyvesteyn (with min-energy shift) vs unshifted threshold physics
      - Chromaticity shift across drift speed v / v0 in [0.1, 2.0]
"""
import csv
import json
import math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

WORKDIR = Path("/mnt/sda/ubuntu/lkx/papers/paper_con11")
GASES_CSV = WORKDIR / "code/glow/glow/resources/gases.csv"
OUTDIR = WORKDIR / "results/exp01_diagnose_seed"
OUTDIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Exact reproduction of solver.slang + curve_medium.slang for a straight tube
# ---------------------------------------------------------------------------
def radial_velocity_and_div(r: float, R: float, v0: float = 1e6):
    """
    In curve_medium.slang:
      coord = (r/R)^2
      falloff = exp(-coord^2) = exp(-(r/R)^4)
      v(x) = -v0 * r_hat * exp(-(r/R)^4)
    In cylindrical coords (straight curve, zero curvature):
      v_r(r) = -v0 * exp(-(r/R)^4)
      div(v) = (1/r) * d/dr (r * v_r)
             = v_r/r + dv_r/dr
             = -v0 * exp(-u^4) * (1/r - 4 * r^3 / R^4)
    Note: at r -> 0, 1/r diverges! Let's check exact behavior near r=0 too.
    """
    u = r / R
    falloff = math.exp(-(u ** 4))
    vr = -v0 * falloff
    r_safe = max(r, 1e-9)
    div_v = vr / r_safe + (-v0 * falloff * (-4.0 * (r ** 3) / (R ** 4)))
    return vr, div_v


def solve_seed_radial_tube(
    r_query: float,
    R: float,
    alpha: float,
    beta: float,
    eta: float,
    rho: float,
    v0: float = 1e6,
    N1: int = 128,
    N2: int = 128,
    use_clamp: bool = True,
):
    """Exact replica of solver.slang for a straight tube of radius R."""
    dt_base = 1e-9 * (R / 0.1)

    # 1) trace_to_boundary: walk backward along -v = +|v_r| r_hat (outward to r = R)
    r = r_query
    tau = 0.0
    reached_boundary = False
    for _ in range(N1):
        if (r / R) ** 2 - 1.0 > 0.0:
            reached_boundary = True
            break
        vr, _ = radial_velocity_and_div(r, R, v0)
        speed = abs(vr)
        ratio = min(max(1e6 / max(speed, 1e-30), 1.0), 1e3)
        step_dt = dt_base * ratio
        r = r - vr * step_dt  # vr < 0, so r increases outward
        tau += step_dt

    # 2) integrate_densities: walk forward along v (inward) for N2 steps
    dt = tau / max(N2, 1)
    le, lp, ln = 0.0, 0.0, 0.0
    inv_rho = 1.0 / rho
    hit_clamp = False
    for _ in range(N2):
        vr, div_v = radial_velocity_and_div(max(r, 1e-9), R, v0)
        speed = abs(vr)
        # Note: in curve_medium.slang, divergence uses autodiff on curve_drift_velocity
        d_le = (alpha - eta) * speed - beta * math.exp(min(lp, 80.0)) - div_v
        d_lp = inv_rho * (
            alpha * speed * math.exp(min(le - lp, 80.0))
            - beta * (math.exp(min(le, 80.0)) + math.exp(min(ln, 80.0)))
        ) - div_v
        d_ln = inv_rho * (
            eta * speed * math.exp(min(le - ln, 80.0))
            - beta * math.exp(min(lp, 80.0))
        ) - div_v

        le += dt * d_le
        lp += dt * d_lp
        ln += dt * d_ln
        if use_clamp:
            if le >= 60.0 or lp >= 60.0 or ln >= 60.0:
                hit_clamp = True
            le = min(max(le, 0.0), 60.0)
            lp = min(max(lp, 0.0), 60.0)
            ln = min(max(ln, 0.0), 60.0)
        r = max(r + vr * dt, 1e-9)

    vr_q, _ = radial_velocity_and_div(r_query, R, v0)
    speed_q = abs(vr_q)
    emission_rate = 0.42e-18 * speed_q * math.exp(le) / (4.0 * math.pi)
    return {
        "r_norm": r_query / R,
        "reached_boundary": reached_boundary,
        "tau": tau,
        "r_boundary_norm": r / R,
        "log_E": le,
        "log_P": lp,
        "log_N": ln,
        "hit_clamp": hit_clamp,
        "speed": speed_q,
        "emission_rate": emission_rate,
    }


def run_test_1a():
    configs = {
        "tube_bank_neon": dict(R=0.016, alpha=6250.0, beta=1e-10, eta=6.25, rho=1000.0, N1=128, N2=128),
        "double_helix_hg": dict(R=0.0748, alpha=1336.9, beta=1e-10, eta=1.337, rho=1000.0, N1=128, N2=128),
        "paper_fig5_base": dict(R=0.1, alpha=1000.0, beta=1e-10, eta=1.0, rho=1000.0, N1=1024, N2=1024),
        "siggraph_cs": dict(R=0.0325, alpha=50000.0, beta=1e-10, eta=30.77, rho=1000.0, N1=128, N2=128),
    }

    r_norms = np.linspace(0.01, 0.99, 100)
    summary = {}

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, (name, cfg) in zip(axes.flat, configs.items()):
        res = [solve_seed_radial_tube(rn * cfg["R"], **cfg) for rn in r_norms]
        log_E = np.array([d["log_E"] for d in res])
        log_P = np.array([d["log_P"] for d in res])
        em = np.array([d["emission_rate"] for d in res])
        clamped_frac = float(np.mean([d["hit_clamp"] for d in res]))
        reached_frac = float(np.mean([d["reached_boundary"] for d in res]))

        # Compare normalized emission profile to simple analytic generalized Gaussian exp(-(r/sigma)^p)
        em_norm = em / max(em.max(), 1e-30)
        # Also compute theoretical local recombination-equilibrium ceiling:
        # From (alpha - eta)*speed = beta * P_eq, with P ~ E/rho? Wait:
        # At equilibrium of (9a,9b): (alpha-eta)v = beta P, and alpha v E = beta P (E+N) -> P_eq = (alpha-eta)v/beta,
        # E_eq ~ (alpha-eta)v/beta (same order!)
        log_E_eq = math.log(max((cfg["alpha"] - cfg["eta"]) * 1e6 / cfg["beta"], 1.0))

        # Fit 2-param analytic profile A * exp(-(r/s)^p) or simple polynomial/Gaussian
        best_err = 1e9
        best_params = None
        for p in np.linspace(0.5, 4.0, 36):
            for s in np.linspace(0.05, 1.5, 60):
                pred = np.exp(-((r_norms / s) ** p))
                pred /= max(pred.max(), 1e-30)
                err = float(np.sqrt(np.mean((em_norm - pred) ** 2)))
                if err < best_err:
                    best_err = err
                    best_params = (float(s), float(p))

        summary[name] = {
            "log_E_min": float(log_E.min()),
            "log_E_max": float(log_E.max()),
            "log_P_max": float(log_P.max()),
            "theoretical_log_eq": log_E_eq,
            "clamped_frac": clamped_frac,
            "reached_boundary_frac": reached_frac,
            "emission_peak": float(em.max()),
            "emission_ratio_center_to_halfR": float(em[0] / max(em[50], 1e-30)),
            "best_2param_exp_rmse": best_err,
            "best_2param_exp_s_p": best_params,
        }

        ax2 = ax.twinx()
        ax.plot(r_norms, log_E, "b-", lw=2, label="log(E)")
        ax.plot(r_norms, log_P, "g--", lw=1.5, label="log(P)")
        ax.axhline(60.0, color="r", ls=":", alpha=0.6, label="clamp=60")
        ax2.plot(r_norms, em_norm, "m-", lw=2, alpha=0.8, label="norm emission")
        s, p = best_params
        pred = np.exp(-((r_norms / s) ** p))
        pred /= pred.max()
        ax2.plot(r_norms, pred, "k:", lw=1.5, label=f"2-param fit (RMSE={best_err:.3f})")
        ax.set_title(f"{name}\nclamp_frac={clamped_frac:.2f}, max_logE={log_E.max():.1f}")
        ax.set_xlabel("Normalized radius r / R")
        ax.set_ylabel("log density")
        ax2.set_ylabel("Normalized emission")
        ax.legend(loc="upper right", fontsize=8)
        ax2.legend(loc="lower left", fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUTDIR / "test1a_radial_profiles.png", dpi=150)
    plt.close()
    return summary


# ---------------------------------------------------------------------------
# Test 1B: Axial (laminar) flow along a 1D discharge tube z in [0, L]
# Can Sivaram et al. Eq. 14 produce multi-zone glow structure?
# ---------------------------------------------------------------------------
def run_test_1b():
    L = 0.20  # 20 cm tube
    z = np.linspace(0.0, L, 400)
    dz = z[1] - z[0]
    v0 = 1e6  # constant axial drift velocity (uniform E-field, div=0)
    dt = dz / v0

    cases = [
        ("low_alpha (a=50, b=1e-10, rho=1000)", 50.0, 1e-10, 1.0, 1000.0),
        ("med_alpha (a=200, b=1e-10, rho=1000)", 200.0, 1e-10, 1.0, 1000.0),
        ("high_alpha (a=1000, b=1e-10, rho=1000)", 1000.0, 1e-10, 1.0, 1000.0),
        ("low_rho (a=200, b=1e-10, rho=1)", 200.0, 1e-10, 1.0, 1.0),
        ("very_low_rho (a=200, b=1e-10, rho=0.01)", 200.0, 1e-10, 1.0, 0.01),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    results = {}
    for label, alpha, beta, eta, rho in cases:
        le, lp, ln = 0.0, 0.0, 0.0
        les, lps = [], []
        inv_rho = 1.0 / rho
        for _ in z:
            les.append(le)
            lps.append(lp)
            # Use RK4 for clean ODE accuracy
            def rhs(state):
                e, p, n = state
                de = (alpha - eta) * v0 - beta * math.exp(min(p, 80.0))
                dp = inv_rho * (
                    alpha * v0 * math.exp(min(e - p, 80.0))
                    - beta * (math.exp(min(e, 80.0)) + math.exp(min(n, 80.0)))
                )
                dn = inv_rho * (
                    eta * v0 * math.exp(min(e - n, 80.0))
                    - beta * math.exp(min(p, 80.0))
                )
                return np.array([de, dp, dn])

            s = np.array([le, lp, ln])
            # Substep for stiffness
            nsub = 20
            h = dt / nsub
            for _s in range(nsub):
                k1 = rhs(s)
                k2 = rhs(s + 0.5 * h * k1)
                k3 = rhs(s + 0.5 * h * k2)
                k4 = rhs(s + h * k3)
                s = np.clip(s + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4), -20.0, 70.0)
            le, lp, ln = s

        les = np.array(les)
        em = np.exp(les - les.max())
        # Count local peaks (prominence > 0.05)
        peaks = 0
        for i in range(1, len(em) - 1):
            if em[i] > em[i - 1] and em[i] > em[i + 1] and em[i] > 0.05:
                peaks += 1
        results[label] = {
            "log_E_start": float(les[0]),
            "log_E_max": float(les.max()),
            "log_E_end": float(les[-1]),
            "overshoot_ratio": float(np.exp(les.max() - les[-1])),
            "num_peaks": peaks,
        }
        ax1.plot(z * 100, les, lw=2, label=label)
        ax2.plot(z * 100, em, lw=2, label=label)

    ax1.set_title("Seed Model Eq.14 Axial log(E) along Uniform Tube")
    ax1.set_xlabel("Axial position z (cm)")
    ax1.set_ylabel("log(E)")
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    ax2.set_title("Normalized Axial Emission L_e(z) (Uniform Drift)")
    ax2.set_xlabel("Axial position z (cm)")
    ax2.set_ylabel("Normalized emission")
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUTDIR / "test1b_axial_laminar.png", dpi=150)
    plt.close()
    return results


# ---------------------------------------------------------------------------
# Test 1C: Spectral audit across all 13 gases
# ---------------------------------------------------------------------------
def load_gases():
    gases = {}
    with GASES_CSV.open() as f:
        for row in csv.DictReader(f):
            gases.setdefault(row["gas"], []).append(
                (
                    float(row["wavelength_nm"]),
                    float(row["transition_rate"]),
                    float(row["degeneracy"]),
                    float(row["energy_ev"]),
                )
            )
    return {k: np.array(v, dtype=np.float64) for k, v in gases.items()}


# Import CIE matching from glow/color.py
import sys
sys.path.insert(0, str(WORKDIR / "code/glow"))
from glow.color import cie_xyz


def spectrum_to_xy_srgb(wavelengths, weights):
    xyz = np.zeros(3)
    for w, wt in zip(wavelengths, weights):
        if wt <= 0:
            continue
        xyz += wt * np.array(cie_xyz(float(w)))
    s = xyz.sum()
    xy = (float(xyz[0] / s), float(xyz[1] / s)) if s > 0 else (0.0, 0.0)
    M = np.array([
        [3.2406, -1.5372, -0.4986],
        [-0.9689, 1.8758, 0.0415],
        [0.0557, -0.2040, 1.0570],
    ])
    rgb = M @ xyz
    # Gamut map like spectral.slang
    deficit = max(-float(rgb.min()), 0.0)
    if deficit > 0:
        grey = max(float(np.dot(rgb, [0.2126, 0.7152, 0.0722])), 0.0)
        rgb = rgb * (grey / (grey + deficit)) + grey * (deficit / (grey + deficit))
    if rgb.max() > 0:
        rgb = rgb / rgb.max()
    srgb = np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * np.power(np.clip(rgb, 0, 1), 1 / 2.4) - 0.055)
    return xy, np.clip(srgb, 0, 1).tolist()


def run_test_1c():
    gases = load_gases()
    speeds = [0.2e6, 0.5e6, 1.0e6, 1.5e6, 2.0e6]
    # Physical electron energies (eV): positive column (~1.5-3 eV) vs negative glow (~6-15 eV)
    Te_list = [1.0, 2.0, 4.0, 8.0, 15.0]
    audit = {}

    fig, axes = plt.subplots(2, 1, figsize=(13, 7))
    gas_names = sorted(gases.keys())

    # Plot color swatches: top = repo Druyvesteyn across speed, bottom = unshifted Maxwellian/Druyvesteyn across Te
    swatch_repo = np.zeros((len(speeds), len(gas_names), 3))
    swatch_phys = np.zeros((len(Te_list), len(gas_names), 3))

    for j, gname in enumerate(gas_names):
        arr = gases[gname]
        wl, A, g, E_ev = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
        E_min = E_ev.min()
        E_max = E_ev.max()
        E_span = E_max - E_min

        # Repo Druyvesteyn shifted by E_min
        xy_speeds = []
        for i, v in enumerate(speeds):
            E0 = 0.9 * (v / 1e6) ** 2
            excess = E_ev - E_min
            pop = g * A * np.exp(-((excess / max(E0, 1e-9)) ** 2))
            if pop.sum() > 0:
                pop /= pop.sum()
            w = pop * (555.0 / wl)
            xy, srgb = spectrum_to_xy_srgb(wl, w)
            swatch_repo[i, j] = srgb
            xy_speeds.append(xy)

        # Unshifted physical Boltzmann excitation (k_B T_e = Te)
        xy_phys = []
        for i, Te in enumerate(Te_list):
            # exp(-E_ev / Te) shifted by E_min for numerical stability ONLY in ratio,
            # wait: for relative line ratios P_lambda, exp(-E_h / Te) / sum exp(-E_i / Te)
            # IS mathematically invariant to shifting E by E_min for Boltzmann!
            # WHEREAS for Druyvesteyn exp(-((E - E_min)/E0)^2) vs exp(-(E/E0)^2),
            # shifting by E_min CHANGES the exponent linearly (2 E E_min / E0^2)!
            # Let's quantify THAT exact mathematical artifact!
            log_w = -E_ev / Te
            log_w -= log_w.max()
            pop = g * A * np.exp(log_w)
            pop /= max(pop.sum(), 1e-30)
            w = pop * (555.0 / wl)
            xy, srgb = spectrum_to_xy_srgb(wl, w)
            swatch_phys[i, j] = srgb
            xy_phys.append(xy)

        # Measure color shift delta_xy from v=0.37e6 (tube edge) to v=1.0e6 (tube core)
        dxy_repo = math.hypot(xy_speeds[2][0] - xy_speeds[0][0], xy_speeds[2][1] - xy_speeds[0][1])
        dxy_phys = math.hypot(xy_phys[4][0] - xy_phys[0][0], xy_phys[4][1] - xy_phys[0][1])

        audit[gname] = {
            "num_lines": int(len(wl)),
            "E_min_ev": float(E_min),
            "E_max_ev": float(E_max),
            "E_span_ev": float(E_span),
            "xy_repo_v02_to_v10": [xy_speeds[0], xy_speeds[2]],
            "dxy_repo_02_to_10": dxy_repo,
            "xy_boltz_Te1_to_Te15": [xy_phys[0], xy_phys[4]],
            "dxy_boltz_1_to_15": dxy_phys,
        }

    axes[0].imshow(swatch_repo, aspect="auto")
    axes[0].set_xticks(range(len(gas_names)))
    axes[0].set_xticklabels(gas_names, rotation=30, ha="right")
    axes[0].set_yticks(range(len(speeds)))
    axes[0].set_yticklabels([f"v={v/1e6:.1f}e6" for v in speeds])
    axes[0].set_title("Official Repo Druyvesteyn (shifted E - E_min) Chromaticity vs Drift Speed")

    axes[1].imshow(swatch_phys, aspect="auto")
    axes[1].set_xticks(range(len(gas_names)))
    axes[1].set_xticklabels(gas_names, rotation=30, ha="right")
    axes[1].set_yticks(range(len(Te_list)))
    axes[1].set_yticklabels([f"Te={t:.1f} eV" for t in Te_list])
    axes[1].set_title("Atomic Neutral Lines Only (gases.csv) Boltzmann Ratio vs Te (1..15 eV)")

    plt.tight_layout()
    plt.savefig(OUTDIR / "test1c_spectral_audit.png", dpi=150)
    plt.close()
    return audit


if __name__ == "__main__":
    print("=== RUNNING DIAGNOSTIC EXP 01 ===")
    s1a = run_test_1a()
    print("\n--- Test 1A: CurveMedium Radial Profile Audit ---")
    print(json.dumps(s1a, indent=2))

    s1b = run_test_1b()
    print("\n--- Test 1B: Axial Laminar Flow Audit ---")
    print(json.dumps(s1b, indent=2))

    s1c = run_test_1c()
    print("\n--- Test 1C: Spectral Audit (gases.csv) ---")
    print(json.dumps(s1c, indent=2))

    with (OUTDIR / "exp01_summary.json").open("w") as f:
        json.dump({"test1a": s1a, "test1b": s1b, "test1c": s1c}, f, indent=2)
    print(f"\nSaved plots and summary to {OUTDIR}")
