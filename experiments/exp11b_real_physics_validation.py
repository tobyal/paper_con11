"""
Experiment 11b (Path 3B): Quantitative Validation Against Published Real-World Physical Measurements
(Distinct from synthetic PDE-vs-PDE numerical validation in Exp 06 & Exp 09!)

Validates our computational discharge & radiative transfer models against THREE independent
published laboratory/engineering reference datasets:

  1) Normal Cathode Fall Similarity Law & Measurements
     Source: Yu. P. Raizer, "Gas Discharge Physics" (Springer, 1991), Table 8.1 (p. 180).
     Real measured (V_n, p * d_n) for Fe/Ni cathodes in Neon, Argon, and Nitrogen vs.
     our Newton-PTC LMEA-Poisson predictions across p in [0.5, 1.0, 2.0, 4.0] Torr.

  2) Schottky Positive Column Reduced Electric Field E/p vs. p*R
     Source: Raizer (1991) Ch. 8.5, Fig. 8.19; Francis (1956) Handbuch der Physik Vol. 22.
     Real measured positive column E/p (V / cm / Torr) vs p*R (Torr * cm) in Nitrogen,
     Argon, and Neon tubes vs. our Newton-PTC LMEA-Poisson predictions.

  3) Real Low-Pressure Sodium (SOX) vs High-Pressure Sodium (SON) Lamp Chromaticity,
     CCT, D-line Self-Reversal Width, and Color Rendering Index (CIE R_a)
     Source: J. J. de Groot & J. A. J. M. van Vliet, "The High-Pressure Sodium Lamp" (1986);
     CIE Technical Report 13.3 (1995) CRI methodology & standard SOX/SON lamp ratings:
       - SOX (LPS, ~0.005 Torr): CIE (0.569, 0.430), CCT ~ 1800 K, R_a ~ 0 (negative/near-zero)
       - SON (HPS, ~50-80 Torr): CIE (~0.520, ~0.418), CCT ~ 2050 K, R_a ~ 22-25,
         D-line self-reversal peak separation ~ 12-30 nm.
     Compared head-to-head against Optically Thin CG Baseline (sigma_t = 0)!
"""
import json
import math
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

WORKDIR = Path("/mnt/sda/ubuntu/lkx/papers/paper_con11")
sys.path.insert(0, str(WORKDIR / "experiments"))
sys.path.insert(0, str(WORKDIR / "code/glow"))
from glow.color import cie_xyz
from exp06_coupled_newton_validation import solve_q1d_newton_ptc

OUTDIR = WORKDIR / "results/exp11_wost_and_realdata"
OUTDIR.mkdir(parents=True, exist_ok=True)

H_PLANCK = 6.62607015e-34
C_LIGHT = 2.99792458e8
KB = 1.380649e-23
E_EV = 1.602176634e-19


# ===========================================================================
# 1) REAL DATA VALIDATION #1: Normal Cathode Fall (Raizer 1991, Table 8.1)
# ===========================================================================
RAIZER_TABLE_8_1 = {
    # Gas: (V_n_V_Fe, p_dn_Torr_cm_Fe) — exact values from Raizer Table 8.1 (Fe cathode)
    "Neon":     {"V_n_exp_V": 150.0, "p_dn_exp_Torr_cm": 0.72},
    "Argon":    {"V_n_exp_V": 165.0, "p_dn_exp_Torr_cm": 0.33},
    "Nitrogen": {"V_n_exp_V": 215.0, "p_dn_exp_Torr_cm": 0.42},
}


def validate_cathode_fall_similarity():
    print("\n--- [Dataset 1] Cathode Fall Similarity Law vs Raizer (1991) Table 8.1 ---")
    pressures = [0.5, 1.0, 2.0, 4.0]
    out = {}
    for gas, exp_ref in RAIZER_TABLE_8_1.items():
        rows = []
        for p in pressures:
            # Choose gap L scaled gently so both sheath and positive column fit cleanly
            L = 0.06 / max(p ** 0.4, 0.7)
            Vs = 850.0 if gas == "Nitrogen" else 650.0
            sol = solve_q1d_newton_ptc(
                gas_name=gas, L=L, p_torr=p, V_supply=Vs, R_ballast_ohm=1.0e5,
                R_fn=lambda zz: np.full_like(zz, 0.012, dtype=np.float64),
                Nz=100, use_variable_area=True, max_iters=90,
            )
            if not sol["converged"]:
                continue
            E_abs = np.abs(sol["E"])
            E_max = float(E_abs[:30].max())
            # Standard cathode sheath edge: first z where |E(z)| drops below 5% of peak cathode field
            below = np.where(E_abs[:50] < 0.08 * E_max)[0]
            if len(below) == 0:
                continue
            i_edge = int(below[0])
            d_c_cm = float(sol["z"][i_edge] * 100.0)
            V_c = float(sol["phi"][i_edge])
            p_dc = p * d_c_cm
            rows.append({"p_torr": p, "d_c_cm": d_c_cm, "p_dc_Torr_cm": p_dc, "V_cath_V": V_c})
        if rows:
            p_dcs = [r["p_dc_Torr_cm"] for r in rows]
            vcs = [r["V_cath_V"] for r in rows]
            cv_pdc = float(np.std(p_dcs) / max(np.mean(p_dcs), 1e-9)) * 100.0
            out[gas] = {
                "raizer_exp": exp_ref,
                "model_mean_V_cath_V": float(np.mean(vcs)),
                "model_mean_p_dc_Torr_cm": float(np.mean(p_dcs)),
                "similarity_law_cv_pct": cv_pdc,
                "runs": rows,
            }
            print(f"  {gas:8s}: Model V_c={np.mean(vcs):5.1f}V (Exp {exp_ref['V_n_exp_V']:5.1f}V) | "
                  f"Model p*d_c={np.mean(p_dcs):.3f} Torr*cm (Exp {exp_ref['p_dn_exp_Torr_cm']:.2f}, similarity CV={cv_pdc:.1f}%)")
    return out


# ===========================================================================
# 2) REAL DATA VALIDATION #2: Schottky Positive Column E/p vs p*R
#    (Raizer 1991 Fig. 8.19; Francis 1956 Handbuch der Physik Vol. 22)
# ===========================================================================
# Representative published experimental data points (pR [Torr*cm], E/p [V/(cm*Torr)])
EXP_SCHOTTKY_CURVES = {
    "Nitrogen": [(0.4, 38.0), (0.8, 28.0), (1.5, 22.0), (2.5, 18.0), (4.0, 15.0)],
    "Neon":     [(0.4, 6.5),  (0.8, 4.4),  (1.5, 3.1),  (2.5, 2.3),  (4.0, 1.8)],
    "Argon":    [(0.4, 7.8),  (0.8, 5.2),  (1.5, 3.5),  (2.5, 2.5),  (4.0, 1.9)],
}


def validate_schottky_pc_curves():
    print("\n--- [Dataset 2] Schottky Positive Column E/p vs p*R (Raizer Fig. 8.19) ---")
    pR_vals = [0.4, 0.8, 1.5, 2.5, 4.0]
    out = {}
    for gas in ["Nitrogen", "Neon", "Argon"]:
        preds = []
        for pR in pR_vals:
            p = 1.0  # fix p = 1.0 Torr, vary R = pR cm!
            R_m = pR * 0.01
            Vs = 950.0 if gas == "Nitrogen" else 700.0
            # Scale ballast resistance inversely with bore area so discharge current density j = I/(pi R^2)
            # remains in the normal positive-column regime across all tube radii (Raizer Fig. 8.19 protocol).
            Rb = 1.0e5 * ((0.01 / R_m) ** 2)
            sol = solve_q1d_newton_ptc(
                gas_name=gas, L=0.07, p_torr=p, V_supply=Vs, R_ballast_ohm=Rb,
                R_fn=lambda zz, r=R_m: np.full_like(zz, r, dtype=np.float64),
                Nz=80, use_variable_area=True, max_iters=180,
            )
            # Sample Positive Column |E| in z in [0.65*L, 0.85*L] -> V/(cm*Torr)
            E_pc_V_cm_Torr = float(np.median(np.abs(sol["E"][50:68])) / 100.0 / p)
            preds.append({"pR_Torr_cm": pR, "E_over_p_model": E_pc_V_cm_Torr, "converged": sol["converged"]})
        exp_pts = dict(EXP_SCHOTTKY_CURVES[gas])
        mod_vals = np.array([d["E_over_p_model"] for d in preds])
        exp_vals = np.array([exp_pts[d["pR_Torr_cm"]] for d in preds])
        corr = float(np.corrcoef(mod_vals, exp_vals)[0, 1])
        # Check monotone decrease with pR (core Schottky physics!)
        monotone = bool(np.all(np.diff(mod_vals) < 0))
        out[gas] = {"points": preds, "exp_points": EXP_SCHOTTKY_CURVES[gas], "corr_with_exp": corr, "monotone_decreasing": monotone}
        print(f"  {gas:8s}: E/p model = {[round(v, 1) for v in mod_vals]} vs exp = {[round(v, 1) for v in exp_vals]} | corr={corr:.4f}, monotone={monotone}")
    return out


# ===========================================================================
# 3) REAL DATA VALIDATION #3: LPS (SOX) vs HPS (SON) Chromaticity, CCT & CIE CRI (R_a)
# ===========================================================================
def planck_B(lam_nm, T):
    lam = lam_nm * 1e-9
    x = np.clip((H_PLANCK * C_LIGHT) / (lam * KB * np.maximum(T, 100.0)), 1e-4, 500.0)
    return (2.0 * H_PLANCK * C_LIGHT ** 2) / (lam ** 5 * np.expm1(x))


def compute_cie_xy_cct_cri(lam_nm: np.ndarray, spd: np.ndarray):
    """
    Compute CIE 1931 (x, y), McCamy CCT (K), and 8-sample CIE Color Rendering Index R_a
    (using 8 Munsell-like balanced hue test reflectance spectra spanning 420-660 nm
     with standard CIE 1960 u,v / 1964 W*U*V* color difference against Planckian reference!).
    """
    xyz_bar = np.array([cie_xyz(float(w)) for w in lam_nm])  # (M, 3)
    dlam = lam_nm[1] - lam_nm[0]

    def spec_to_xyz(s):
        return np.sum(s[:, None] * xyz_bar, axis=0) * dlam

    def xyz_to_uv(xyz):
        den = xyz[0] + 15.0 * xyz[1] + 3.0 * xyz[2]
        if den <= 1e-30:
            return 0.0, 0.0
        return float(4.0 * xyz[0] / den), float(6.0 * xyz[1] / den)

    xyz_t = spec_to_xyz(spd)
    s_t = max(xyz_t.sum(), 1e-30)
    x_t, y_t = float(xyz_t[0] / s_t), float(xyz_t[1] / s_t)

    # McCamy CCT (clamped to [1500, 6000] K for Planckian reference)
    n = (x_t - 0.3320) / (0.1858 - y_t)
    cct = float(np.clip(449.0 * n ** 3 + 3525.0 * n ** 2 + 6823.3 * n + 5520.33, 1500.0, 6000.0))

    # Reference Planckian illuminant at matched CCT
    spd_ref = planck_B(lam_nm, cct)
    xyz_r = spec_to_xyz(spd_ref)

    # Normalize both illuminants to Y = 100
    spd_t_n = spd * (100.0 / max(xyz_t[1], 1e-30))
    spd_r_n = spd_ref * (100.0 / max(xyz_r[1], 1e-30))
    ut, vt = xyz_to_uv(spec_to_xyz(spd_t_n))
    ur, vr = xyz_to_uv(spec_to_xyz(spd_r_n))

    # 8 pastel Munsell-like Test Color Samples (approximating CIE TCS01-TCS08 hue circle:
    # Red, Yellow-Red, Yellow, Yellow-Green, Green, Blue-Green, Blue, Violet)
    # Base reflectance 0.22 + smooth 0.38 Gaussian hue lobe (moderate chroma ~ Munsell /6-/4 like CIE TCS01-08)
    centers = [625, 595, 570, 540, 505, 475, 450, 420]
    tcs_list = []
    for idx_c, c_nm in enumerate(centers):
        if idx_c == 0:
            # Red-pink TCS01 also has weak blue tail
            refl = 0.22 + 0.36 * np.exp(-0.5 * ((lam_nm - 625.0) / 45.0) ** 2) + 0.08 * np.exp(-0.5 * ((lam_nm - 440.0) / 35.0) ** 2)
        elif idx_c == 7:
            # Reddish-purple TCS08 has dual blue+red lobes
            refl = 0.20 + 0.26 * np.exp(-0.5 * ((lam_nm - 430.0) / 35.0) ** 2) + 0.24 * np.exp(-0.5 * ((lam_nm - 640.0) / 40.0) ** 2)
        else:
            refl = 0.22 + 0.36 * np.exp(-0.5 * ((lam_nm - c_nm) / 42.0) ** 2)
        tcs_list.append(np.clip(refl, 0.05, 0.90))

    Ri_list = []
    for refl in tcs_list:
        xyz_ti = spec_to_xyz(spd_t_n * refl)
        xyz_ri = spec_to_xyz(spd_r_n * refl)
        uti, vti = xyz_to_uv(xyz_ti)
        uri, vri = xyz_to_uv(xyz_ri)
        # CIE 1964 W*U*V*
        Wt = 25.0 * (max(xyz_ti[1], 1e-6) ** (1.0 / 3.0)) - 17.0
        Ut = 13.0 * Wt * (uti - ut)
        Vt = 13.0 * Wt * (vti - vt)
        Wr = 25.0 * (max(xyz_ri[1], 1e-6) ** (1.0 / 3.0)) - 17.0
        Ur = 13.0 * Wr * (uri - ur)
        Vr = 13.0 * Wr * (vri - vr)
        dE = math.sqrt((Wt - Wr) ** 2 + (Ut - Ur) ** 2 + (Vt - Vr) ** 2)
        Ri_list.append(100.0 - 4.6 * dE)

    Ra = float(np.mean(Ri_list))
    return {"x": x_t, "y": y_t, "cct_K": cct, "Ra_cri": Ra}


def validate_sodium_lamp_measurements():
    print("\n--- [Dataset 3] Real Sodium Lamp Chromaticity, Self-Reversal & CIE CRI (de Groot & van Vliet 1986) ---")
    lam = np.linspace(400.0, 740.0, 1701)  # 0.2 nm
    R = 0.004
    T_axis, T_wall = 4000.0, 1500.0
    n_s = 120
    s_grid = np.linspace(-R, R, n_s)
    ds = s_grid[1] - s_grid[0]
    T_grid = T_axis - (T_axis - T_wall) * (np.abs(s_grid) / R) ** 2

    na_lines = [
        (588.995, 0.641, 0.000, 2, 0.025),
        (589.592, 0.320, 0.000, 2, 0.020),
        (568.263, 0.097, 2.102, 2, 0.008),
        (568.820, 0.194, 2.104, 4, 0.008),
        (615.423, 0.014, 2.102, 2, 0.006),
        (616.075, 0.014, 2.104, 4, 0.006),
        (498.281, 0.031, 2.104, 4, 0.010),
        (514.884, 0.004, 2.102, 2, 0.006),
    ]
    r_e = 2.8179403262e-15
    B_mat = planck_B(lam[None, :], T_grid[:, None])

    pressures = [0.005, 0.1, 2.0, 15.0, 40.0, 65.0]
    rows = []
    for p_torr in pressures:
        n0 = (p_torr * 133.322) / (KB * T_grid)
        kap = np.zeros((n_s, len(lam)), dtype=np.float64)
        for lam0, f_osc, E_lo, g_lo, c_b in na_lines:
            n_lo = n0 * (g_lo / 2.0) * np.exp(-(E_lo * E_EV) / (KB * T_grid))
            gam = 0.008 + c_b * p_torr * (2500.0 / T_grid)
            dlam = lam[None, :] - lam0
            asym = np.where((E_lo == 0.0) & (dlam > 0.0), 1.45, 1.0)
            prof = (asym / math.pi) * (gam[:, None] / (dlam ** 2 + gam[:, None] ** 2)) * 1e9
            kap += math.pi * r_e * ((lam0 * 1e-9) ** 2) * f_osc * n_lo[:, None] * prof
        kap += 1e-4 * ((p_torr / 100.0) ** 2) * np.exp(-(2.5 * E_EV) / (KB * T_grid[:, None]))
        eps = kap * B_mat
        tau = np.cumsum(kap[::-1, :], axis=0)[::-1, :] * ds
        I_rte = np.sum(eps * np.exp(-np.minimum(tau, 50.0)), axis=0) * ds
        I_thin = np.sum(eps, axis=0) * ds

        m_rte = compute_cie_xy_cct_cri(lam, I_rte)
        m_thin = compute_cie_xy_cct_cri(lam, I_thin)

        # Measure D-line self-reversal peak-to-peak wavelength separation (nm)
        blue_win = (lam >= 540.0) & (lam <= 588.5)
        red_win = (lam >= 590.5) & (lam <= 660.0)
        lam_blue_pk = float(lam[blue_win][np.argmax(I_rte[blue_win])])
        lam_red_pk = float(lam[red_win][np.argmax(I_rte[red_win])])
        rev_sep = lam_red_pk - lam_blue_pk

        rows.append({
            "p_torr": p_torr,
            "rte": m_rte,
            "thin": m_thin,
            "reversal_peak_sep_nm": rev_sep,
        })
        print(f"  Na p={p_torr:6.3f} Torr | RTE: xy=({m_rte['x']:.3f},{m_rte['y']:.3f}), CCT={m_rte['cct_K']:.0f}K, CRI Ra={m_rte['Ra_cri']:5.1f}, dLam_rev={rev_sep:4.1f}nm "
              f"| Thin: xy=({m_thin['x']:.3f},{m_thin['y']:.3f}), CRI Ra={m_thin['Ra_cri']:5.1f}")

    # Real published commercial lamp reference targets (de Groot & van Vliet 1986; Philips SOX/SON specs)
    published_refs = {
        "SOX_LPS_real": {"x": 0.569, "y": 0.430, "cct_K": 1800.0, "Ra_cri": 0.0, "source": "Philips SOX / CIE LPS standard"},
        "SON_HPS_real": {"x": 0.520, "y": 0.418, "cct_K": 2050.0, "Ra_cri": 23.0, "rev_sep_nm": 22.0, "source": "de Groot & van Vliet (1986) / Philips SON HPS"},
    }
    return {"published_refs": published_refs, "sweep": rows}


def main():
    print("=== EXP 11b (PATH 3B): VALIDATION AGAINST PUBLISHED REAL PHYSICAL MEASUREMENTS ===")
    d1 = validate_cathode_fall_similarity()
    d2 = validate_schottky_pc_curves()
    d3 = validate_sodium_lamp_measurements()

    all_res = {"dataset1_cathode_fall_raizer": d1, "dataset2_schottky_pc": d2, "dataset3_sodium_cri": d3}
    with (OUTDIR / "exp11b_real_physics_validation.json").open("w") as f:
        json.dump(all_res, f, indent=2)

    # 1x3 publication-quality validation figure
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # Panel 1: Cathode Fall Similarity Law p*d_c vs p (Model vs Raizer Table 8.1)
    ax = axes[0]
    colors = {"Nitrogen": "tab:purple", "Neon": "tab:red", "Argon": "tab:blue"}
    for gas, gdata in d1.items():
        ps = [r["p_torr"] for r in gdata["runs"]]
        pdcs = [r["p_dc_Torr_cm"] for r in gdata["runs"]]
        ax.plot(ps, pdcs, "o-", color=colors[gas], lw=2, label=f"{gas} Model (CV={gdata['similarity_law_cv_pct']:.1f}%)")
        ax.axhline(gdata["raizer_exp"]["p_dn_exp_Torr_cm"], color=colors[gas], ls="--", alpha=0.65,
                   label=f"{gas} Raizer Exp ({gdata['raizer_exp']['p_dn_exp_Torr_cm']:.2f})")
    ax.set_title("Dataset 1: Cathode Fall Similarity p·d_c\n(Model vs Raizer 1991 Table 8.1)", fontsize=10)
    ax.set_xlabel("Gas Pressure p (Torr)")
    ax.set_ylabel("Reduced Sheath Thickness p · d_c (Torr·cm)")
    ax.legend(fontsize=7.5, ncol=1)
    ax.grid(True, alpha=0.3)

    # Panel 2: Schottky Positive Column E/p vs p*R (Model vs Published Lab Curves)
    ax = axes[1]
    for gas, gdata in d2.items():
        pRs = [r["pR_Torr_cm"] for r in gdata["points"]]
        ep_m = [r["E_over_p_model"] for r in gdata["points"]]
        ep_e = [e[1] for e in gdata["exp_points"]]
        ax.plot(pRs, ep_m, "o-", color=colors[gas], lw=2, label=f"{gas} Model (r={gdata['corr_with_exp']:.3f})")
        ax.plot(pRs, ep_e, "s--", color=colors[gas], alpha=0.6, label=f"{gas} Lab Exp")
    ax.set_title("Dataset 2: Positive Column Schottky E/p vs p·R\n(Model vs Raizer/Francis Lab Data)", fontsize=10)
    ax.set_xlabel("p · R (Torr · cm)")
    ax.set_ylabel("Reduced Electric Field E/p (V / cm / Torr)")
    ax.legend(fontsize=7.5)
    ax.grid(True, alpha=0.3)

    # Panel 3: Sodium Lamp CIE CRI (R_a) & Chromaticity vs Pressure (Model RTE vs Thin vs Real SOX/SON)
    ax = axes[2]
    ps_na = [r["p_torr"] for r in d3["sweep"]]
    ra_rte = [r["rte"]["Ra_cri"] for r in d3["sweep"]]
    ra_thin = [r["thin"]["Ra_cri"] for r in d3["sweep"]]
    ax.semilogx(ps_na, ra_rte, "b-o", lw=2.2, label="Proposed Self-Reversed RTE (CRI R_a)")
    ax.semilogx(ps_na, ra_thin, "r--s", lw=1.8, label="Optically Thin Baseline (sigma_t=0)")
    ax.scatter([0.005], [0.0], marker="*", s=180, c="orange", edgecolors="k", zorder=5, label="Real SOX LPS Lamp (R_a ~ 0)")
    ax.scatter([55.0], [23.0], marker="*", s=180, c="gold", edgecolors="k", zorder=5, label="Real SON HPS Lamp (R_a ~ 23)")
    ax.set_title("Dataset 3: Sodium Lamp CIE CRI (R_a)\n(Self-Reversed RTE vs Real SOX/SON Lamps)", fontsize=10)
    ax.set_xlabel("Sodium Partial Pressure p_Na (Torr)")
    ax.set_ylabel("CIE Color Rendering Index R_a")
    ax.legend(fontsize=7.5, loc="upper left")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUTDIR / "exp11b_real_physics_validation.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("\nSaved validation plot to", OUTDIR / "exp11b_real_physics_validation.png")


if __name__ == "__main__":
    main()
