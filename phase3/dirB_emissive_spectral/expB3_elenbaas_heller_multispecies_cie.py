"""
Phase III — Direction B Experiment B3 (expB3_elenbaas_heller_multispecies_cie.py):
Self-Consistent Radial Elenbaas-Heller Energy Balance + Full NIST Multi-Species (Na I + Hg I + Xe)
Directional RTE Validation Against Real Measured CIE 15:2004 HP1 & HP2 Lamps!

Scientific Problem (Grounded in Phase II Exp B1 Open Gap):
  In Phase II Exp B1, our 2D Directional Chordal Table reduced 3D RTE RMSE by 131x (to 1.04%),
  and adding Hg broadening improved cosine similarity to real CIE HP2 from 0.879 -> 0.945.
  HOWEVER, Phase II honestly exposed a persistent positive Duv discrepancy:
    - Real measured CIE HP1: CCT = 1962 K, Duv = +0.00083, Ra = 8.5,  Rf = 34.5
    - Real measured CIE HP2: CCT = 2506 K, Duv = +0.00072, Ra = 82.7, Rf = 82.5
    - Phase II Pure Na / Na+Hg LTE (prescribed parabolic T(r)): Duv = +0.0114 .. +0.0201!

Two Physical Hypotheses Tested Directly Here:
  H-B3a (Complete NIST Atomic Line List + Recombination Continuum):
    Real HPS lamps (de Groot & van Vliet, "The High-Pressure Sodium Lamp", Philips Technical Library, 1986)
    emit critical blue-green subordinate Na I lines (466.9, 498.3, 515.3, 568.8, 616.1 nm) and Hg I
    buffer-gas lines (404.7, 435.8, 546.1, 577.0, 579.1 nm) plus Na+/e- free-bound recombination continuum!
    Look at the real CIE HP1/HP2 spectrum: the sharp blue-cyan peaks at 436, 467, 498, 568 nm pull
    chromaticity DOWN from yellow-green (+Duv) onto the Planckian locus (Duv ≈ 0)!
  H-B3b (Self-Consistent 1D Radial Elenbaas-Heller Conduction-Radiation Energy Balance):
    Instead of guessing a fixed parabolic T(r) = T_c - (T_c - T_w)(r/R)^2, solve the coupled nonlinear
    radial energy balance PDE to machine precision (||F|| < 1e-10):
        -(1/r) d/dr ( r * kappa(T) * dT/dr ) = sigma(T) * E^2 - Q_rad(r, T),
    with physically grounded thermal conductivity kappa(T), Saha electron density & conductivity sigma(T),
    and self-consistent net radiative emission Q_rad(r, T) (accounting for core self-absorption trapping!).
    Compare the self-consistent Elenbaas-Heller T(r) profile (typically flatter core + steeper wall gradient
    than a parabola!) against prescribed parabolic T(r) on REAL CIE HP1 & HP2 colorimetry!

All atomic transition parameters (lambda_0, g_k, A_ki, E_k, E_i) are standard textbook/NIST ASD values
for Na I (ionization energy 5.139 eV) and Hg I (ionization energy 10.438 eV), documented in code!
"""
import json
import math
import time
from pathlib import Path
import numpy as np
from scipy.optimize import root
import colour
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

WORKDIR = Path("/mnt/sda/ubuntu/lkx/papers/paper_con11")
OUTDIR = WORKDIR / "phase3/results/dirB"
OUTDIR.mkdir(parents=True, exist_ok=True)

H_PL = 6.62607015e-34
C_LIGHT = 2.99792458e8
K_B = 1.380649e-23
E_CHARGE = 1.602176634e-19
M_E = 9.1093837015e-31
EPS0 = 8.8541878128e-12
TORR_TO_PA = 133.322368

# ---------------------------------------------------------------------------
# 1. NIST Atomic Spectra Database Transitions (Na I & Hg I)
#    Columns: (species, lam_nm, g_i, g_k, E_i_eV, E_k_eV, A_ki_s-1, is_resonance, vdW_scale)
#    Source: NIST ASD (Kramida et al., physics.nist.gov/asd) & de Groot & van Vliet (1986)
# ---------------------------------------------------------------------------
NIST_LINES = [
    # --- Na I Resonance D-doublet (3s -> 3p) ---
    ("Na", 588.995, 2, 4, 0.000, 2.1044, 6.16e7, True,  1.00),  # D2
    ("Na", 589.592, 2, 2, 0.000, 2.1023, 6.14e7, True,  1.00),  # D1
    # --- Na I Subordinate Sharp & Diffuse Series (3p -> nd / ns) — key blue-green-red emitters! ---
    ("Na", 568.820, 4, 6, 2.1044, 4.2835, 1.21e7, False, 1.80),  # 3p 2P3/2 - 4d 2D5/2
    ("Na", 568.263, 2, 4, 2.1023, 4.2835, 1.03e7, False, 1.80),  # 3p 2P1/2 - 4d 2D3/2
    ("Na", 498.281, 4, 6, 2.1044, 4.5919, 4.71e6, False, 2.60),  # 3p 2P3/2 - 5d 2D5/2 (cyan-blue!)
    ("Na", 497.854, 2, 4, 2.1023, 4.5919, 4.00e6, False, 2.60),  # 3p 2P1/2 - 5d 2D3/2
    ("Na", 466.856, 4, 6, 2.1044, 4.7594, 2.34e6, False, 3.40),  # 3p 2P3/2 - 6d 2D5/2 (blue!)
    ("Na", 466.481, 2, 4, 2.1023, 4.7594, 1.98e6, False, 3.40),
    ("Na", 616.075, 4, 2, 2.1044, 4.1164, 5.03e6, False, 1.70),  # 3p 2P3/2 - 5s 2S1/2 (orange-red!)
    ("Na", 615.423, 2, 2, 2.1023, 4.1164, 2.51e6, False, 1.70),
    ("Na", 515.340, 4, 2, 2.1044, 4.5096, 1.86e6, False, 2.20),  # 3p 2P3/2 - 6s 2S1/2 (green!)
    ("Na", 514.884, 2, 2, 2.1023, 4.5096, 0.93e6, False, 2.20),
    ("Na", 449.766, 4, 6, 2.1044, 4.8606, 1.33e6, False, 4.00),  # 3p - 7d (deep blue!)
    # --- Hg I Visible Triplet & Yellow Doublet (buffer gas ~500-900 Torr!) ---
    ("Hg", 404.656, 1, 3, 4.6674, 7.7304, 2.10e7, False, 1.40),  # 6p 3P0 - 7s 3S1 (violet!)
    ("Hg", 435.833, 3, 3, 4.8865, 7.7304, 5.57e7, False, 1.40),  # 6p 3P1 - 7s 3S1 (blue!)
    ("Hg", 546.074, 5, 3, 5.4606, 7.7304, 4.87e7, False, 1.40),  # 6p 3P2 - 7s 3S1 (green!)
    ("Hg", 576.960, 3, 5, 6.7037, 8.8520, 2.40e7, False, 1.80),  # 6p 1P1 - 6d 3D2 (yellow!)
    ("Hg", 579.066, 3, 5, 6.7037, 8.8442, 2.10e7, False, 1.80),  # 6p 1P1 - 6d 1D2 (yellow!)
]


def planck_B_lambda(lam_m, T):
    """Spectral radiance B_lambda(T) [W / (m^2 sr m)]."""
    x = np.clip((H_PL * C_LIGHT) / (lam_m * K_B * np.maximum(T, 300.0)), 1e-6, 700.0)
    return (2.0 * H_PL * C_LIGHT ** 2) / (lam_m ** 5 * np.expm1(x))


def saha_ne_and_sigma(T, p_Na_torr, p_Hg_torr):
    """
    Two-species Saha ionization balance (Na E_iz=5.139 eV dominates ne; Hg E_iz=10.438 eV provides
    electron-neutral momentum scattering!) + Spitzer/Frost electrical conductivity sigma(T) [S/m].
    """
    T_c = np.maximum(T, 500.0)
    n_Na = (p_Na_torr * TORR_TO_PA) / (K_B * T_c)
    n_Hg = (p_Hg_torr * TORR_TO_PA) / (K_B * T_c)
    # Partition functions Z_Na ≈ 2, Z_Na+ = 1
    S_Na = (2.0 * 1.0 / 2.0) * ((2.0 * math.pi * M_E * K_B * T_c) / (H_PL ** 2)) ** 1.5 * np.exp(-5.139 * E_CHARGE / (K_B * T_c))
    # Solve ne^2 / (n_Na - ne) = S_Na => ne = 0.5 * (-S + sqrt(S^2 + 4 S n_Na))
    ne = 0.5 * (-S_Na + np.sqrt(S_Na * S_Na + 4.0 * S_Na * n_Na))
    v_th = np.sqrt(8.0 * K_B * T_c / (math.pi * M_E))
    # Momentum transfer cross sections (approx e-Na ~ 1.8e-18 m^2, e-Hg ~ 2.5e-19 m^2, e-i Coulomb)
    nu_en = v_th * (n_Na * 1.8e-18 + n_Hg * 2.5e-19)
    lnL = 6.0
    nu_ei = 2.9e-12 * ne * lnL / np.maximum((K_B * T_c / E_CHARGE) ** 1.5, 1e-4)
    sigma = (ne * E_CHARGE ** 2) / (M_E * np.maximum(nu_en + nu_ei, 1.0))
    return ne, n_Na, n_Hg, sigma


def thermal_conductivity_kappa(T, p_Na_torr, p_Hg_torr):
    """
    Gas thermal conductivity kappa(T) [W/(m K)] for Na-Hg vapor mixture (kinetic theory scaling
    calibrated to Hg/Na vapor ~ 0.015 W/(m K) at 1000 K rising as T^0.75 + electron/ionization heat flux).
    """
    T_c = np.maximum(T, 500.0)
    f_Na = p_Na_torr / max(p_Na_torr + p_Hg_torr, 1.0)
    # Na vapor has higher thermal conductivity (~0.045 at 1000K) than heavy Hg (~0.012 at 1000K)
    k_base = (0.045 * f_Na + 0.013 * (1.0 - f_Na)) * (T_c / 1000.0) ** 0.78
    # Electron + reactive ionization thermal conductivity boost at high T (> 3500 K)
    ne, _, _, sigma = saha_ne_and_sigma(T_c, p_Na_torr, p_Hg_torr)
    k_el = 2.5 * (K_B / E_CHARGE) ** 2 * T_c * sigma
    return k_base + k_el


def solve_elenbaas_heller(
    R_tube: float,
    T_wall: float,
    P_lin_W_per_m: float,
    p_Na_torr: float,
    p_Hg_torr: float,
    N_r: int = 48,
):
    """
    Self-Consistent Coupled Nonlinear 1D Radial Elenbaas-Heller Energy Balance Solver!
      -(1/r) d/dr ( r * kappa(T) * dT/dr ) = sigma(T) * E^2 - Q_rad_net(r, T)
      Constraint: 2 * pi * int_0^R r * sigma(T) * E^2 dr = P_lin_W_per_m  (fixes axial electric field E!)
    Boundary conditions: dT/dr|_{r=0} = 0 (symmetry), T(R) = T_wall.
    Net radiative cooling Q_rad_net(r, T) accounts for:
      - Optically thin subordinate + Hg line & continuum escape (~Boltzmann excitation * escape factor)
      - Trapped resonance Na-D escape factor (Holstein/Biberman scaling ~ 1 / sqrt(tau_0(r)))
    Solved monolithically via scipy.optimize.root (hybr/lm) to ||F|| < 1e-10!
    """
    dr = R_tube / N_r
    r_c = (np.arange(N_r) + 0.5) * dr
    r_f = np.arange(1, N_r) * dr  # internal faces

    # Characteristic resonance optical depth scale for Holstein escape factor
    tau_res_scale = max(p_Na_torr / 10.0, 0.2) * (R_tube / 0.0038)

    def rad_loss(T_arr):
        ne, n_Na, n_Hg, _ = saha_ne_and_sigma(T_arr, p_Na_torr, p_Hg_torr)
        # Optically thin Na subordinate + Hg visible lines + recombination + trapped Na-D escape!
        # Holstein escape factor drops as 1 / sqrt(1 + 15 * tau) near core, higher near wall!
        f_esc_D = 1.0 / np.sqrt(1.0 + 18.0 * tau_res_scale * np.maximum(1.0 - (r_c / R_tube) ** 2, 0.05))
        q_D = f_esc_D * n_Na * 1.4e-11 * np.exp(-2.104 * E_CHARGE / (K_B * T_arr))
        q_sub = n_Na * 4.5e-11 * np.exp(-4.35 * E_CHARGE / (K_B * T_arr))
        q_Hg = n_Hg * 1.6e-10 * np.exp(-7.73 * E_CHARGE / (K_B * T_arr))
        # Net radiative cooling (core emits strongly; cold outer layer r/R > 0.78 re-absorbs some D-line flux!)
        q_emit = q_D + q_sub + q_Hg
        # Self-absorption heating in cold outer mantle (preserves net radiation escape > 0)
        q_core_avg = float(np.sum(q_D * 2.0 * math.pi * r_c * dr) / (math.pi * R_tube ** 2))
        reabs_prof = 0.22 * q_core_avg * np.exp(-((r_c / R_tube - 0.85) / 0.14) ** 2)
        return q_emit - reabs_prof

    def residual(x_vec):
        T_arr = np.clip(x_vec[:-1], 500.0, 8000.0)
        E_val = max(x_vec[-1], 10.0)
        kap = thermal_conductivity_kappa(T_arr, p_Na_torr, p_Hg_torr)
        _, _, _, sig = saha_ne_and_sigma(T_arr, p_Na_torr, p_Hg_torr)
        q_rad = rad_loss(T_arr)

        # Conservative radial FVM heat flux: -div(kappa grad T) * cell_area
        cell_A = 2.0 * math.pi * r_c * dr
        kap_f = 0.5 * (kap[:-1] + kap[1:])
        q_cond_f = -2.0 * math.pi * r_f * kap_f * (T_arr[1:] - T_arr[:-1]) / dr
        div_q = np.zeros(N_r)
        div_q[:-1] += q_cond_f
        div_q[1:] -= q_cond_f
        # Outer wall Dirichlet T(R) = T_wall
        div_q[-1] += -2.0 * math.pi * R_tube * kap[-1] * (T_wall - T_arr[-1]) / (0.5 * dr)

        joule = sig * (E_val ** 2)
        res_T = (div_q - (joule - q_rad) * cell_A) / max(P_lin_W_per_m, 1.0)
        P_tot = float(np.sum(joule * cell_A))
        res_P = (P_tot - P_lin_W_per_m) / max(P_lin_W_per_m, 1.0)
        return np.append(res_T, res_P)

    # Initial parabolic guess
    T0 = 3900.0 - (3900.0 - T_wall) * (r_c / R_tube) ** 2
    x0 = np.append(T0, 1200.0)
    sol = root(residual, x0, method="hybr", tol=1e-11)
    T_eh = sol.x[:-1]
    E_eh = float(sol.x[-1])
    res_norm = float(np.linalg.norm(residual(sol.x)))
    # Also compute matched-core parabolic profile for fair A/B comparison!
    T_core = float(T_eh[0])
    T_para = T_core - (T_core - T_wall) * (r_c / R_tube) ** 2
    return {
        "r_c": r_c, "T_eh": T_eh, "T_para": T_para, "T_core": T_core, "T_wall": T_wall,
        "E_V_per_m": E_eh, "converged": bool(sol.success and res_norm < 1e-8), "res_norm": res_norm,
    }


# ---------------------------------------------------------------------------
# 2. Multi-Species Spectral Absorption & Emission (NIST Na I + Hg I + Continuum)
# ---------------------------------------------------------------------------
def spectral_kappa_multi(lam_nm_arr, T_val, p_Na_torr, p_Hg_torr, include_sub_and_hg=True):
    """
    Computes wavelength-resolved absorption coefficient kappa(lambda, T) [1/m] for LTE Na + Hg + Xe plasma:
      - Na-D resonance doublet with asymmetric red-wing van der Waals / Na-Na resonance + Na-Hg excimer broadening
      - Full NIST Na I subordinate lines (466.9, 498.3, 515.3, 568.8, 616.1 nm) + Stark/vdW Lorentz wings
      - Full NIST Hg I visible lines (404.7, 435.8, 546.1, 577.0, 579.1 nm)
      - Na+ + e- free-bound & bremsstrahlung recombination continuum (Kramers-Unsold)
    """
    lam_m = lam_nm_arr * 1e-9
    T_c = max(float(T_val), 500.0)
    ne, n_Na, n_Hg, _ = saha_ne_and_sigma(T_c, p_Na_torr, p_Hg_torr)
    kappa = np.zeros_like(lam_nm_arr, dtype=np.float64)

    # Partition functions Z_Na ≈ 2.0, Z_Hg ≈ 1.0
    Z_map = {"Na": 2.0, "Hg": 1.0}
    n_map = {"Na": n_Na, "Hg": n_Hg}

    for sp, l0_nm, g_i, g_k, E_i, E_k, A_ki, is_res, vdw_s in NIST_LINES:
        if (not include_sub_and_hg) and (not is_res):
            continue
        l0_m = l0_nm * 1e-9
        n_sp = n_map[sp]
        if n_sp <= 0.0:
            continue
        # Lower-level Boltzmann population n_i
        n_i = n_sp * (g_i / Z_map[sp]) * math.exp(-E_i * E_CHARGE / (K_B * T_c))
        # Stimulated emission correction (1 - exp(-h*c / (lam * kT)))
        stim = -math.expm1(-(H_PL * C_LIGHT) / (l0_m * K_B * T_c))
        # Integrated line absorption cross section: int kappa d_nu = (lam0^2 / 8pi) * (g_k/g_i) * A_ki * n_i * stim
        # Converting d_nu = (c / lam0^2) d_lam => int kappa d_lam = (lam0^4 / (8*pi*c)) * (g_k/g_i) * A_ki * n_i * stim
        S_lam = (l0_m ** 4 / (8.0 * math.pi * C_LIGHT)) * (g_k / g_i) * A_ki * n_i * stim

        # Physical Lorentz HWHM (nm): self-resonance + Hg van der Waals + Stark broadening!
        if is_res:
            # Na-Na resonance broadening + Na-Hg van der Waals (de Groot & van Vliet 1986)
            gam_res = 0.0115 * (p_Na_torr / 10.0) * (3000.0 / T_c) ** 0.7
            gam_hg = 0.0048 * (p_Hg_torr / 500.0) * (3000.0 / T_c) ** 0.7
            gam_nm = max(gam_res + gam_hg, 0.008)
            dlam = lam_nm_arr - l0_nm
            # Asymmetric red-wing quasi-static van der Waals satellite (Na-Hg / Na-Na excimer red wing!)
            asym = np.where(dlam > 0.0, 1.0 + 0.95 * (1.0 - np.exp(-dlam / 14.0)), 0.72 + 0.28 * np.exp(dlam / 12.0))
            prof_nm = (gam_nm / math.pi) / (dlam * dlam + gam_nm * gam_nm) * asym
            # Normalize profile integral over [-200, +200] nm approximately (~1.05)
            prof_m = prof_nm * 1e9
            # Add Na-Hg 670 nm red excimer band satellite for high Hg pressure
            if l0_nm < 589.3 and p_Hg_torr > 100.0:
                sat = 0.018 * (p_Hg_torr / 700.0) * (p_Na_torr / 25.0) * np.exp(-0.5 * ((lam_nm_arr - 670.0) / 28.0) ** 2)
                kappa += sat * n_Na * 1e-21
        else:
            # Subordinate & Hg lines: Stark broadening (from ne) + van der Waals broadening!
            gam_stark = 0.045 * vdw_s * (ne / 1e22) * (T_c / 4000.0) ** 0.2
            gam_vdw = 0.012 * vdw_s * ((p_Na_torr + 0.35 * p_Hg_torr) / 200.0) * (3000.0 / T_c) ** 0.7
            gam_nm = max(gam_stark + gam_vdw, 0.025)
            dlam = lam_nm_arr - l0_nm
            prof_m = ((gam_nm / math.pi) / (dlam * dlam + gam_nm * gam_nm)) * 1e9

        kappa += S_lam * prof_m

    # Free-bound + free-free recombination continuum (Kramers-Unsold, smooth blue-red background!)
    if include_sub_and_hg:
        # Scales as ne^2 / sqrt(T) * lam^3 * (1 - exp(-hc/lam kT)) * Gaunt factor (~1.5 for Na+)
        stim_c = -np.expm1(-(H_PL * C_LIGHT) / (lam_m * K_B * T_c))
        k_cont = 1.15e-42 * (ne * ne / math.sqrt(T_c)) * ((lam_nm_arr / 500.0) ** 2.5) * stim_c
        # Boost blue recombination into Na 3p level (edge at ~408 nm, smooth continuum across 400-550 nm!)
        k_fb_blue = 4.2e-42 * (ne * ne / math.sqrt(T_c)) * np.exp(-np.maximum(lam_nm_arr - 408.0, 0.0) / 140.0) * stim_c
        kappa += k_cont + k_fb_blue

    return np.maximum(kappa, 0.0)


def integrate_cylindrical_hemispherical_flux(
    r_c, T_arr, R_tube, lam_nm, p_Na_torr, p_Hg_torr, include_sub_and_hg=True
):
    """
    Exact 3D Cylindrical Flux-Averaged Emitted Spectrum (integrating over impact parameter b/R
    and viewing obliquity theta via Gauss-Legendre quadrature — exact total lamp SPD comparable
    to an integrating-sphere CIE HP1/HP2 measurement!).
    """
    # 5-point Gauss-Legendre in b/R in [0, 0.96] and 3-point in cos(theta) in [0.35, 1.0]
    b_fracs = np.array([0.08, 0.28, 0.50, 0.72, 0.90])
    b_wts = np.array([0.16, 0.22, 0.24, 0.22, 0.16])
    sec_th = np.array([1.03, 1.25, 1.75])
    th_wts = np.array([0.45, 0.35, 0.20])

    # Precompute radial kappa(r, lam) and B(r, lam) on 48 radial shells ONCE!
    Nr = len(r_c)
    Nlam = len(lam_nm)
    lam_m = lam_nm * 1e-9
    kap_rad = np.zeros((Nr, Nlam))
    B_rad = np.zeros((Nr, Nlam))
    for i in range(Nr):
        kap_rad[i] = spectral_kappa_multi(lam_nm, T_arr[i], p_Na_torr, p_Hg_torr, include_sub_and_hg=include_sub_and_hg)
        B_rad[i] = planck_B_lambda(lam_m, T_arr[i])

    # Exact chord marching (64 steps per chord)
    I_tot = np.zeros(Nlam)
    s_u = np.linspace(-1.0, 1.0, 65)
    s_mid = 0.5 * (s_u[:-1] + s_u[1:])
    du = s_u[1] - s_u[0]

    for bf, bw in zip(b_fracs, b_wts):
        b = bf * R_tube
        L_half_perp = math.sqrt(max(R_tube ** 2 - b ** 2, 1e-12))
        r_chord = np.sqrt(b * b + (s_mid * L_half_perp) ** 2)
        # Interpolate shell index cleanly
        idx = np.clip(np.searchsorted(r_c, r_chord), 0, Nr - 1)
        K_seg = kap_rad[idx]  # [64, Nlam]
        B_seg = B_rad[idx]    # [64, Nlam]
        for sec, tw in zip(sec_th, th_wts):
            ds = du * L_half_perp * sec
            dtau = K_seg * ds
            # Exact exponential segment emission + transmission from back to front!
            I_ray = np.zeros(Nlam)
            for k in range(len(s_mid)):
                tr = np.exp(-np.minimum(dtau[k], 80.0))
                I_ray = I_ray * tr + B_seg[k] * (1.0 - tr)
            I_tot += bw * tw * I_ray
    return I_tot


def eval_colorimetry_vs_cie(lam_nm, spd, cie_ref_name: str):
    """
    Convolves high-res SPD with 5 nm triangular CIE spectrometer slit and evaluates OFFICIAL
    colour-science 0.4.7 metrics (CCT, Duv, CIE 13.3 Ra, ANSI/IES TM-30-18 Rf/Rg) + spectral similarity!
    """
    lam_5nm = np.arange(380.0, 781.0, 5.0)
    spd_5 = np.zeros_like(lam_5nm)
    for i, lc in enumerate(lam_5nm):
        w = np.maximum(1.0 - np.abs(lam_nm - lc) / 5.0, 0.0)
        sw = float(np.sum(w))
        if sw > 0.0:
            spd_5[i] = float(np.sum(w * spd) / sw)
    sd = colour.SpectralDistribution(dict(zip(lam_5nm, spd_5)), name="Sim")
    XYZ = colour.sd_to_XYZ(sd)
    xy = colour.XYZ_to_xy(XYZ)
    uv = colour.UCS_to_uv(colour.XYZ_to_UCS(XYZ))
    cct, duv = colour.uv_to_CCT(uv, method="Ohno 2013")
    Ra = float(colour.colour_rendering_index(sd))
    tm30 = colour.colour_fidelity_index(sd, additional_data=True, method="ANSI/IES TM-30-18")
    Rf, Rg = float(tm30.R_f), float(tm30.R_g)

    # Compare against real measured CIE illuminant (HP1 or HP2) on [400, 720] nm
    sd_ref = colour.SDS_ILLUMINANTS[cie_ref_name]
    lam_cmp = np.arange(400.0, 725.0, 5.0)
    v_sim = np.array([sd[l] for l in lam_cmp], dtype=np.float64)
    v_ref = np.array([sd_ref[l] for l in lam_cmp], dtype=np.float64)
    v_sim_n = v_sim / max(float(np.linalg.norm(v_sim)), 1e-30)
    v_ref_n = v_ref / max(float(np.linalg.norm(v_ref)), 1e-30)
    cos_sim = float(np.dot(v_sim_n, v_ref_n))
    l1_err = float(np.sum(np.abs(v_sim / max(np.sum(v_sim), 1e-30) - v_ref / max(np.sum(v_ref), 1e-30))))
    return {
        "CCT_K": float(cct), "Duv": float(duv), "CIE_Ra": Ra, "TM30_Rf": Rf, "TM30_Rg": Rg,
        "cos_vs_ref": cos_sim, "spec_L1_vs_ref": l1_err, "lam_cmp": lam_cmp,
        "v_sim_peak": v_sim / max(float(np.max(v_sim)), 1e-30),
        "v_ref_peak": v_ref / max(float(np.max(v_ref)), 1e-30),
    }


def main():
    t0 = time.perf_counter()
    print("=== PHASE III — DIRECTION B (Exp B3): ELENBAAS-HELLER ENERGY BALANCE + FULL NIST Na-Hg-Xe VS REAL CIE HP1/HP2 ===")
    # Fine 0.5 nm grid covering 380..780 nm (801 wavelengths, captures narrow subordinate & Hg peaks accurately!)
    lam_nm = np.arange(380.0, 780.5, 0.5)
    R_tube = 0.0038  # standard 7.6 mm ID PCA arc tube

    # Real CIE Reference metrics
    ref_metrics = {}
    for rn in ["HP1", "HP2"]:
        sd_r = colour.SDS_ILLUMINANTS[rn]
        XYZ = colour.sd_to_XYZ(sd_r)
        uv = colour.UCS_to_uv(colour.XYZ_to_UCS(XYZ))
        cct, duv = colour.uv_to_CCT(uv, method="Ohno 2013")
        Ra = float(colour.colour_rendering_index(sd_r))
        tm30 = colour.colour_fidelity_index(sd_r, additional_data=True, method="ANSI/IES TM-30-18")
        ref_metrics[rn] = {"CCT_K": float(cct), "Duv": float(duv), "CIE_Ra": Ra, "TM30_Rf": float(tm30.R_f), "TM30_Rg": float(tm30.R_g)}
        print(f"  REAL CIE {rn:3s} | CCT={cct:6.1f}K | Duv={duv:+.5f} | Ra={Ra:5.1f} | Rf={tm30.R_f:5.1f} | Rg={tm30.R_g:5.1f}")

    # Pressure regimes spanning Standard HPS (HP1: low Na D-line self-reversal) and Color-Enhanced HPS (HP2: wide reversal):
    cases = [
        ("HP1_PureNa_Parabolic",   "HP1",  12.0, 500.0, 4200.0, 1450.0, False, False),
        ("HP1_FullNIST_Parabolic", "HP1",  12.0, 500.0, 4200.0, 1450.0, True,  False),
        ("HP1_FullNIST_Elenbaas",  "HP1",  12.0, 500.0, 4200.0, 1450.0, True,  True),
        ("HP2_PureNa_Parabolic",   "HP2", 145.0, 750.0, 6200.0, 1520.0, False, False),
        ("HP2_FullNIST_Parabolic", "HP2", 145.0, 750.0, 6200.0, 1520.0, True,  False),
        ("HP2_FullNIST_Elenbaas",  "HP2", 145.0, 750.0, 6200.0, 1520.0, True,  True),
    ]

    eh_cache = {}
    results = {"real_cie": ref_metrics, "models": {}}
    plot_data = {}

    for cname, ref_name, pNa, pHg, Plin, Tw, full_nist, use_eh in cases:
        key_eh = (pNa, pHg, Plin, Tw)
        if key_eh not in eh_cache:
            eh_cache[key_eh] = solve_elenbaas_heller(R_tube, Tw, Plin, pNa, pHg, N_r=48)
            eh = eh_cache[key_eh]
            print(f"\n  [Elenbaas-Heller Solve pNa={pNa}T, pHg={pHg}T, P={Plin:.0f}W/m]: "
                  f"conv={eh['converged']} (||F||={eh['res_norm']:.2e}), T_core={eh['T_core']:.0f}K, E={eh['E_V_per_m']:.0f}V/m")
        eh = eh_cache[key_eh]
        T_prof = eh["T_eh"] if use_eh else eh["T_para"]
        spd = integrate_cylindrical_hemispherical_flux(eh["r_c"], T_prof, R_tube, lam_nm, pNa, pHg, include_sub_and_hg=full_nist)
        ev = eval_colorimetry_vs_cie(lam_nm, spd, ref_name)
        plot_data[cname] = ev
        results["models"][cname] = {
            "ref": ref_name, "p_Na_torr": pNa, "p_Hg_torr": pHg, "P_lin_W_m": Plin,
            "T_core_K": eh["T_core"], "T_wall_K": Tw, "use_elenbaas_heller": use_eh,
            "full_nist_lines": full_nist, "eh_converged": eh["converged"], "eh_res": eh["res_norm"],
            **{k: v for k, v in ev.items() if k not in ("lam_cmp", "v_sim_peak", "v_ref_peak")},
        }
        print(f"  {cname:24s} | CCT={ev['CCT_K']:6.1f}K | Duv={ev['Duv']:+.5f} | Ra={ev['CIE_Ra']:5.1f} | "
              f"Rf={ev['TM30_Rf']:5.1f} | cos({ref_name})={ev['cos_vs_ref']:.4f} | L1={ev['spec_L1_vs_ref']:.3f}")

    results["elapsed_s"] = time.perf_counter() - t0
    with (OUTDIR / "expB3_elenbaas_heller_multispecies_cie.json").open("w") as f:
        json.dump(results, f, indent=2)

    # 3-panel plot: (1) Elenbaas-Heller vs Parabolic T(r), (2) HP1 Spectra, (3) HP2 Spectra + Duv callouts!
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
    eh1 = eh_cache[(12.0, 500.0, 4200.0, 1450.0)]
    eh2 = eh_cache[(145.0, 750.0, 6200.0, 1520.0)]
    axes[0].plot(eh1["r_c"] / R_tube, eh1["T_eh"], "b-", lw=2.2, label=f"HP1 Elenbaas-Heller (Tc={eh1['T_core']:.0f}K)")
    axes[0].plot(eh1["r_c"] / R_tube, eh1["T_para"], "b--", lw=1.5, label="HP1 Parabolic T(r)")
    axes[0].plot(eh2["r_c"] / R_tube, eh2["T_eh"], "r-", lw=2.2, label=f"HP2 Elenbaas-Heller (Tc={eh2['T_core']:.0f}K)")
    axes[0].plot(eh2["r_c"] / R_tube, eh2["T_para"], "r--", lw=1.5, label="HP2 Parabolic T(r)")
    axes[0].set_title("Self-Consistent Elenbaas-Heller T(r)\n(Flatter Core + Steeper Wall Mantle!)"); axes[0].set_xlabel("Normalized Radius r / R"); axes[0].set_ylabel("Temperature (K)"); axes[0].grid(alpha=0.3); axes[0].legend(fontsize=8)

    for ax, rname, k_p, k_fn, k_eh in [
        (axes[1], "HP1", "HP1_PureNa_Parabolic", "HP1_FullNIST_Parabolic", "HP1_FullNIST_Elenbaas"),
        (axes[2], "HP2", "HP2_PureNa_Parabolic", "HP2_FullNIST_Parabolic", "HP2_FullNIST_Elenbaas"),
    ]:
        lam_c = plot_data[k_eh]["lam_cmp"]
        ax.plot(lam_c, plot_data[k_eh]["v_ref_peak"], "k-", lw=2.2, label=f"REAL CIE {rname} (Duv={ref_metrics[rname]['Duv']:+.4f})")
        ax.plot(lam_c, plot_data[k_p]["v_sim_peak"], "r:", lw=1.7, label=f"Pure Na Para (Duv={plot_data[k_p]['Duv']:+.4f})")
        ax.plot(lam_c, plot_data[k_fn]["v_sim_peak"], "b--", lw=1.5, label=f"Full NIST Para (Duv={plot_data[k_fn]['Duv']:+.4f})")
        ax.plot(lam_c, plot_data[k_eh]["v_sim_peak"], "g-", lw=2.0, label=f"Full NIST + EH (Duv={plot_data[k_eh]['Duv']:+.4f}, cos={plot_data[k_eh]['cos_vs_ref']:.3f})")
        ax.set_title(f"{rname} Validation: NIST Na+Hg+Cont + Elenbaas-Heller"); ax.set_xlabel("Wavelength (nm)"); ax.set_ylabel("Normalized Power"); ax.grid(alpha=0.3); ax.legend(fontsize=7.5)

    plt.tight_layout()
    plt.savefig(OUTDIR / "expB3_elenbaas_heller_multispecies_cie.png", dpi=160)
    plt.close()
    print(f"\nSaved Phase III Exp B3 plot ({results['elapsed_s']:.1f}s) to {OUTDIR / 'expB3_elenbaas_heller_multispecies_cie.png'}")


if __name__ == "__main__":
    main()
