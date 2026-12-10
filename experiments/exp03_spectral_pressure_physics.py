"""
Diagnostic Experiment 03:
  3A. Pressure-dependent optical depth, Lorentzian/Voigt line broadening, and
      self-reversal in Sodium discharge lamps (Low-Pressure Na -> High-Pressure Na)
      via exact spectral RTE vs optically-thin CG approximation (Sivaram et al.).
  3B. Multi-species / ionic / molecular-band non-LTE chromaticity vs mean electron
      energy (Te = 0.8..15 eV) for Nitrogen (Air), Argon, and Neon — quantifying
      real spatial color transitions (Negative Glow vs Positive Column, Core vs Halo)
      that neutral-only atomic tables cannot express.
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
sys.path.insert(0, str(WORKDIR / "code/glow"))
from glow.color import cie_xyz

OUTDIR = WORKDIR / "results/exp03_spectral_pressure"
OUTDIR.mkdir(parents=True, exist_ok=True)

H_PLANCK = 6.62607015e-34
C_LIGHT = 2.99792458e8
KB = 1.380649e-23
E_EV = 1.602176634e-19


def planck_B_lambda(lam_nm: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Blackbody spectral radiance B_lambda(lam, T) in W/(m^2 sr m)."""
    lam = lam_nm * 1e-9
    x = np.clip((H_PLANCK * C_LIGHT) / (lam * KB * np.maximum(T, 100.0)), 1e-4, 500.0)
    return (2.0 * H_PLANCK * C_LIGHT ** 2) / (lam ** 5 * np.expm1(x))


def spectrum_to_xyz_srgb(lam_nm: np.ndarray, spec: np.ndarray):
    """Integrate spectral radiance against CIE 1931 2-deg matching functions."""
    xyz_bar = np.array([cie_xyz(float(w)) for w in lam_nm])  # (M, 3)
    dlam = lam_nm[1] - lam_nm[0]
    xyz = np.sum(spec[:, None] * xyz_bar, axis=0) * dlam
    s = xyz.sum()
    xy = (float(xyz[0] / s), float(xyz[1] / s)) if s > 0 else (0.0, 0.0)
    M = np.array([
        [3.2406, -1.5372, -0.4986],
        [-0.9689, 1.8758, 0.0415],
        [0.0557, -0.2040, 1.0570],
    ])
    rgb = M @ xyz
    deficit = max(-float(rgb.min()), 0.0)
    if deficit > 0:
        grey = max(float(np.dot(rgb, [0.2126, 0.7152, 0.0722])), 0.0)
        rgb = rgb * (grey / (grey + deficit)) + grey * (deficit / (grey + deficit))
    lin = rgb / max(rgb.max(), 1e-30)
    srgb = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.power(np.clip(lin, 0, 1), 1 / 2.4) - 0.055)
    return xyz, xy, np.clip(srgb, 0, 1)


def run_exp_3a_sodium_self_reversal():
    """
    Physical Sodium arc/discharge spectral RTE (de Groot & van Vliet, "The High-Pressure Sodium Lamp", 1986).
    Tube radius R = 4 mm, radial LTE temperature profile T(r) = T_axis - (T_axis - T_wall)*(r/R)^2
    with T_axis = 4000 K, T_wall = 1500 K.
    Sweep Sodium partial pressure p_Na from 1e-3 Torr (LPS) to 150 Torr (HPS).
    """
    lam = np.linspace(450.0, 720.0, 1351)  # 0.2 nm resolution
    R = 0.004  # 4 mm bore radius
    T_axis, T_wall = 4000.0, 1500.0

    # Key Sodium I lines: (lam0_nm, f_osc, E_lower_eV, g_lower, C_broad_nm_per_Torr)
    # Resonance D-doublet has strong resonance self-broadening (~0.015 nm/Torr at 100 Torr -> ~1.5-4 nm wings!)
    # Plus red wing asymmetry (van der Waals / quasi-static Na-Na broadening in HPS)
    na_lines = [
        (588.995, 0.641, 0.000, 2, 0.025),  # D2 resonance (3p 2P3/2 -> 3s 2S1/2)
        (589.592, 0.320, 0.000, 2, 0.020),  # D1 resonance (3p 2P1/2 -> 3s 2S1/2)
        (568.263, 0.097, 2.102, 2, 0.008),  # 4d -> 3p
        (568.820, 0.194, 2.104, 4, 0.008),  # 4d -> 3p
        (615.423, 0.014, 2.102, 2, 0.006),  # 5s -> 3p
        (616.075, 0.014, 2.104, 4, 0.006),  # 5s -> 3p
        (498.281, 0.031, 2.104, 4, 0.010),  # 5d -> 3p (blue-green!)
        (514.884, 0.004, 2.102, 2, 0.006),
    ]

    pressures_torr = [0.005, 0.1, 2.0, 15.0, 60.0, 150.0]
    n_s = 120
    s_grid = np.linspace(-R, R, n_s)
    ds = s_grid[1] - s_grid[0]
    r_grid = np.abs(s_grid)  # central chord y=0
    T_grid = T_axis - (T_axis - T_wall) * (r_grid / R) ** 2

    results_3a = {}
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))

    # Also render a 2D radial cross-section strip for each pressure (chords y in [-R, R])
    swatches_rte = []
    swatches_thin = []

    for idx, p_torr in enumerate(pressures_torr):
        p_pa = p_torr * 133.322
        # Neutral Na number density n_0(r) = p / (k_B * T(r))
        n0 = p_pa / (KB * T_grid)  # (n_s,)

        # Build absorption coeff kappa(s, lam) [m^-1] and LTE emissivity eps(s, lam) = kappa * B_lambda(T)
        kappa = np.zeros((n_s, len(lam)), dtype=np.float64)
        # Classical line absorption prefactor: (pi e^2)/(m_e c) * lam^2 / c -> in wavelength units (m):
        # int kappa dlam = (e^2 / (4 eps0 m_e c^2)) * lam0^2 * f_osc * n_lower
        r_e = 2.8179403262e-15  # classical electron radius (m)
        for lam0, f_osc, E_lo, g_lo, c_b in na_lines:
            # Lower-state population (partition Z_Na ~ 2)
            n_lo = n0 * (g_lo / 2.0) * np.exp(-(E_lo * E_EV) / (KB * T_grid))  # (n_s,)
            # Lorentzian HWHM gamma_L (nm): Doppler floor 0.005 nm + pressure self-broadening
            # Note: resonance self-broadening scales with n0 (p/T)
            gamma_nm = 0.008 + c_b * p_torr * (2500.0 / T_grid)
            dlam = lam[None, :] - lam0  # (1, M)
            # Mild red-wing van der Waals asymmetry for D-lines (classic HPS feature)
            asym = np.where((E_lo == 0.0) & (dlam > 0.0), 1.45, 1.0)
            # Normalized Lorentzian in meters^-1: (1/pi) * gamma / (dlam^2 + gamma^2) * 1e9
            prof = (asym / math.pi) * (gamma_nm[:, None] / (dlam ** 2 + gamma_nm[:, None] ** 2)) * 1e9
            line_strength = math.pi * r_e * ((lam0 * 1e-9) ** 2) * f_osc * n_lo[:, None]
            kappa += line_strength * prof

        # Add weak free-bound/Bremsstrahlung continuum scaling with p^2
        kappa += 1e-4 * (p_torr / 100.0) ** 2 * np.exp(-(2.5 * E_EV) / (KB * T_grid[:, None]))

        B_mat = planck_B_lambda(lam[None, :], T_grid[:, None])  # (n_s, M)
        eps = kappa * B_mat

        # Exact RTE integration along central chord:
        # tau_to_exit[i] = integral from s_i to +R of kappa ds
        tau_cum = np.cumsum(kappa[::-1, :], axis=0)[::-1, :] * ds
        I_rte = np.sum(eps * np.exp(-tau_cum), axis=0) * ds

        # Optically thin approximation (Sivaram et al. sigma_t = 0):
        I_thin = np.sum(eps, axis=0) * ds

        _, xy_rte, srgb_rte = spectrum_to_xyz_srgb(lam, I_rte)
        _, xy_thin, srgb_thin = spectrum_to_xyz_srgb(lam, I_thin)
        swatches_rte.append(srgb_rte)
        swatches_thin.append(srgb_thin)

        # Measure self-reversal depth at 589.0 nm vs peak wing intensity
        i_d2 = int(np.argmin(np.abs(lam - 589.0)))
        win = (lam >= 560.0) & (lam <= 630.0)
        peak_wing = float(I_rte[win].max())
        val_d2 = float(I_rte[i_d2])
        reversal_ratio = val_d2 / max(peak_wing, 1e-30)
        # Spectral FWHM / effective bandwidth (nm)
        p_norm = I_rte / max(I_rte.sum(), 1e-30)
        mean_lam = float(np.sum(lam * p_norm))
        std_lam = float(np.sqrt(np.sum(((lam - mean_lam) ** 2) * p_norm)))
        dxy = math.hypot(xy_rte[0] - xy_thin[0], xy_rte[1] - xy_thin[1])

        results_3a[f"p_{p_torr}_Torr"] = {
            "tau_center_D2": float(tau_cum[0, i_d2]),
            "self_reversal_D2_to_peak": reversal_ratio,
            "spectral_std_nm": std_lam,
            "xy_rte": xy_rte,
            "xy_thin": xy_thin,
            "chromaticity_error_thin_dxy": dxy,
            "srgb_rte": srgb_rte.tolist(),
            "srgb_thin": srgb_thin.tolist(),
        }

        ax = axes.flat[idx]
        ax.plot(lam, I_rte / max(I_rte.max(), 1e-30), "b-", lw=2, label="Exact RTE (self-absorbed)")
        ax.plot(lam, I_thin / max(I_thin.max(), 1e-30), "r--", lw=1.2, alpha=0.7, label="Optically thin (sigma_t=0)")
        ax.axvline(589.0, color="k", ls=":", alpha=0.4)
        # Draw color swatches in upper-left corner
        ax.add_patch(plt.Rectangle((460, 0.78), 25, 0.16, facecolor=srgb_rte, edgecolor="k", lw=0.8))
        ax.text(488, 0.85, "RTE", fontsize=8, va="center")
        ax.add_patch(plt.Rectangle((460, 0.58), 25, 0.16, facecolor=srgb_thin, edgecolor="k", lw=0.8))
        ax.text(488, 0.65, "Thin", fontsize=8, va="center")
        ax.set_title(f"Na p={p_torr} Torr (tau_D2={tau_cum[0, i_d2]:.1e})\nD2/peak={reversal_ratio:.2f}, std={std_lam:.1f}nm, dxy={dxy:.3f}")
        ax.set_xlabel("Wavelength (nm)")
        ax.set_ylabel("Normalized Radiance")
        ax.set_xlim(450, 720)
        ax.grid(True, alpha=0.3)
        if idx == 0:
            ax.legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    plt.savefig(OUTDIR / "exp03a_sodium_self_reversal.png", dpi=150)
    plt.close()
    return results_3a


def run_exp_3b_multispecies_color_shifts():
    """
    Quantify real spatial color transitions driven by electron mean energy Te in [0.8, 15] eV
    when including multi-species / ionic / molecular-band channels vs neutral-only NIST lines.
    """
    lam = np.linspace(380.0, 760.0, 381)  # 1 nm grid

    def gauss_band(lam0, fwhm):
        sig = fwhm / 2.355
        return np.exp(-0.5 * ((lam - lam0) / sig) ** 2)

    # Physically grounded spectral signatures (wavelengths from NIST & Lofthus-Krupenie N2 atlas)
    # Nitrogen (Air):
    #   1) N2 1st Positive (B^3Pi_g -> A^3Sigma_u+, E_th ~ 7.35 eV): warm peach/red-orange bands 580-760 nm
    #   2) N2 2nd Positive (C^3Pi_u -> B^3Pi_g, E_th ~ 11.03 eV): violet/UV bands 380.5, 399.8, 405.9, 427.0 nm
    #   3) N2+ 1st Negative (B^2Sigma_u+ -> X^2Sigma_g+, E_th ~ 18.75 eV): bright blue-violet 391.4, 427.8, 470.9 nm
    n2_1p = (
        0.5 * gauss_band(585, 18) + 0.7 * gauss_band(605, 18) + 1.0 * gauss_band(635, 22)
        + 1.0 * gauss_band(662, 22) + 0.8 * gauss_band(750, 25)
    )
    n2_2p = (
        1.0 * gauss_band(380.5, 6) + 0.8 * gauss_band(399.8, 6)
        + 0.7 * gauss_band(405.9, 6) + 0.4 * gauss_band(427.0, 6)
    )
    n2p_1n = (
        1.2 * gauss_band(391.4, 5) + 0.9 * gauss_band(427.8, 5) + 0.35 * gauss_band(470.9, 6)
    )

    # Argon:
    #   1) Ar I red/IR + weak blue (4p -> 4s, E_th ~ 13.1 eV): 696.5, 706.7, 738.4, 750.4, 415.9, 420.1 nm
    #   2) Ar II ionic lines (E_th ~ 19.5 eV direct / ~35 eV single-step, effective E_th ~ 19.5 eV):
    #      434.8, 442.6, 454.5, 461.0, 476.5, 480.6, 488.0 nm (famous argon-ion deep electric blue!)
    ar_I = (
        1.0 * gauss_band(696.5, 3) + 0.8 * gauss_band(706.7, 3) + 0.9 * gauss_band(738.4, 3)
        + 0.9 * gauss_band(750.4, 3) + 0.35 * gauss_band(415.9, 3) + 0.35 * gauss_band(420.1, 3)
        + 0.25 * gauss_band(451.1, 3)
    )
    ar_II = (
        0.7 * gauss_band(434.8, 3) + 0.6 * gauss_band(442.6, 3) + 0.5 * gauss_band(454.5, 3)
        + 0.7 * gauss_band(461.0, 3) + 0.8 * gauss_band(476.5, 3) + 0.9 * gauss_band(480.6, 3)
        + 1.0 * gauss_band(488.0, 3)
    )

    # Ar-Hg Mixture (standard blue "neon" sign / fluorescent plasma):
    #   Hg I (E_th ~ 7.7 eV: 404.7, 435.8, 546.1, 577/579 nm) vs Ar I (E_th ~ 13.1 eV)
    hg_I = (
        0.5 * gauss_band(404.7, 3) + 1.0 * gauss_band(435.8, 3)
        + 0.9 * gauss_band(546.1, 3) + 0.35 * gauss_band(578.0, 4)
    )

    Te_vals = np.geomspace(0.8, 15.0, 25)
    systems = {
        "Nitrogen (N2 1P + 2P + N2+ 1N)": [
            (7.35, 1.0, n2_1p),
            (11.03, 4.0, n2_2p),
            (18.75, 25.0, n2p_1n),
        ],
        "Argon (Ar I + Ar II ionic)": [
            (13.1, 1.0, ar_I),
            (19.5, 12.0, ar_II),
        ],
        "Ar + 1% Hg Mixture (Neon Sign)": [
            (7.7, 0.04, hg_I),
            (13.1, 1.0, ar_I),
            (19.5, 12.0, ar_II),
        ],
    }

    fig, axes = plt.subplots(len(systems), 1, figsize=(11, 5.5))
    summary_3b = {}
    for ax, (name, channels) in zip(axes, systems.items()):
        strip = np.zeros((30, len(Te_vals), 3))
        xys = []
        for j, Te in enumerate(Te_vals):
            spec = np.zeros_like(lam)
            for E_th, amp, basis in channels:
                # Non-LTE excitation rate coefficient k(Te) ~ amp * sqrt(Te) * exp(-E_th / Te)
                spec += amp * math.sqrt(Te) * math.exp(-E_th / Te) * basis
            _, xy, srgb = spectrum_to_xyz_srgb(lam, spec)
            strip[:, j, :] = srgb
            xys.append(xy)
        dxy = math.hypot(xys[-1][0] - xys[0][0], xys[-1][1] - xys[0][1])
        summary_3b[name] = {
            "xy_Te08": xys[0],
            "xy_Te25": xys[10],
            "xy_Te15": xys[-1],
            "total_chromaticity_shift_dxy": dxy,
        }
        ax.imshow(strip, aspect="auto")
        ax.set_yticks([])
        tick_idx = [0, 6, 12, 18, 24]
        ax.set_xticks(tick_idx)
        ax.set_xticklabels([f"{Te_vals[i]:.1f} eV" for i in tick_idx])
        ax.set_title(f"{name}  |  Chromaticity shift dxy(0.8->15 eV) = {dxy:.3f}")
    axes[-1].set_xlabel("Local Electron Temperature Te (PC ~1-3 eV  --->  Negative Glow / Streamer Core ~6-15 eV)")
    plt.tight_layout()
    plt.savefig(OUTDIR / "exp03b_multispecies_color_shifts.png", dpi=150)
    plt.close()
    return summary_3b


if __name__ == "__main__":
    print("=== RUNNING DIAGNOSTIC EXP 03 ===")
    s3a = run_exp_3a_sodium_self_reversal()
    print("\n--- Exp 3A: Sodium Pressure & Self-Reversal ---")
    print(json.dumps(s3a, indent=2))
    s3b = run_exp_3b_multispecies_color_shifts()
    print("\n--- Exp 3B: Multi-Species Spatial Color Shifts ---")
    print(json.dumps(s3b, indent=2))
    with (OUTDIR / "exp03_summary.json").open("w") as f:
        json.dump({"exp3a_sodium": s3a, "exp3b_multispecies": s3b}, f, indent=2)
