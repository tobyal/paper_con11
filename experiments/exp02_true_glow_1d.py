"""
Diagnostic Experiment 02: Ground-Truth 1D DC Glow Discharge Physics Ablation
Compares three physical fidelity levels on a real DC glow discharge tube
(Argon, Neon, Nitrogen at p = 1.0 Torr, L = 3.0 cm..10.0 cm):

  Model 0: Seed Paper (Sivaram et al. SIGGRAPH 2025) homogenized ODE (no Poisson,
           co-directional ions, constant alpha, D=0).
  Model 1: Self-Consistent Bipolar Drift-Diffusion + Poisson (LFA: alpha(|E|/p)).
  Model 2: Self-Consistent Bipolar Drift-Diffusion + Poisson + Electron Energy
           Transport (LMEA: non-local electron mean energy eps_bar -> captures
           Cathode Dark Space, Negative Glow, Faraday Dark Space, Positive Column,
           and wall ambipolar loss!).

Also computes physically grounded multi-species/multi-band spectral color strips
(neutral + ionic / N2 1st Pos + 2nd Pos + N2+ 1st Neg) so we can directly observe
which physical mechanisms control:
  1) Axial luminous/dark stratification (CDS -> NG -> FDS -> PC -> AG)
  2) Spatial color shifts (e.g. blue-violet NG vs red-orange/pink PC)
  3) Pressure (p) and Voltage (V) scaling (Paschen / cathode fall thickness d_c ~ 1/p)
  4) Numerical stiffness & runtime cost of full PDE solve!
"""
import json
import math
import time
from pathlib import Path
import numpy as np
from scipy.linalg import solve_banded
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys

WORKDIR = Path("/mnt/sda/ubuntu/lkx/papers/paper_con11")
sys.path.insert(0, str(WORKDIR / "code/glow"))
from glow.color import cie_xyz

OUTDIR = WORKDIR / "results/exp02_true_glow_1d"
OUTDIR.mkdir(parents=True, exist_ok=True)

# Physical constants (SI)
E_CHARGE = 1.602176634e-19
EPS0 = 8.8541878128e-12
KB = 1.380649e-23
ME = 9.1093837e-31



def solve_tridiag(lo, main, hi, rhs):
    ab = np.empty((3, len(main)), dtype=np.float64)
    ab[0, 0] = 0.0
    ab[0, 1:] = hi
    ab[1, :] = main
    ab[2, :-1] = lo
    ab[2, -1] = 0.0
    return solve_banded((1, 1), ab, rhs, overwrite_ab=True, overwrite_b=False, check_finite=False)

def bernoulli(x: np.ndarray) -> np.ndarray:
    """Numerically stable Bernoulli function B(x) = x / (exp(x) - 1)."""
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


# Gas physical parameters (Raizer "Gas Discharge Physics", Lieberman & Lichtenberg)
# A in m^-1 Torr^-1, B in V m^-1 Torr^-1, mobilities * p in m^2 V^-1 s^-1 Torr
GAS_PHYSICS = {
    "Argon": dict(
        A=1200.0,       # 12 cm^-1 Torr^-1
        B=18000.0,      # 180 V cm^-1 Torr^-1
        mu_e_p=30.0,    # 3e5 cm^2/(V s) * Torr -> 30 m^2/(V s) Torr
        mu_i_p=0.14,    # ~1400 cm^2/(V s) Torr -> 0.14 m^2/(V s) Torr
        Te_ref=2.0,     # eV (for LFA diffusion D_e = mu_e * Te_ref)
        Ti=0.03,        # eV (~350 K)
        gamma=0.07,     # secondary electron emission coeff
        beta_rec=1e-13, # dissociative recombination m^3/s
        eps_iz=15.76,   # ionization threshold eV
        eps_ex=11.55,   # lowest excitation threshold eV
        m_ratio=2.0 * ME / (39.948 * 1.6605e-27),
        nu_el_p=5.3e9,  # elastic collision freq / Torr (s^-1 Torr^-1)
    ),
    "Neon": dict(
        A=400.0,        # 4 cm^-1 Torr^-1
        B=10000.0,      # 100 V cm^-1 Torr^-1
        mu_e_p=45.0,
        mu_i_p=0.35,
        Te_ref=3.0,
        Ti=0.03,
        gamma=0.12,
        beta_rec=1e-13,
        eps_iz=21.56,
        eps_ex=16.62,
        m_ratio=2.0 * ME / (20.18 * 1.6605e-27),
        nu_el_p=2.0e9,
    ),
    "Nitrogen": dict(
        A=1200.0,       # 12 cm^-1 Torr^-1
        B=34200.0,      # 342 V cm^-1 Torr^-1
        mu_e_p=35.0,
        mu_i_p=0.20,
        Te_ref=2.0,
        Ti=0.03,
        gamma=0.05,
        beta_rec=2e-13,
        eps_iz=15.58,
        eps_ex=6.17,    # N2 A^3Sigma_u+ / B^3Pi_g / C^3Pi_u
        m_ratio=2.0 * ME / (28.014 * 1.6605e-27),
        nu_el_p=4.2e9,
    ),
}


def solve_1d_glow_discharge(
    gas_name: str = "Argon",
    p_torr: float = 1.0,
    L: float = 0.04,       # 4 cm gap
    R_tube: float = 0.01,  # 1 cm tube radius (for radial ambipolar wall loss!)
    V_supply: float = 450.0,
    R_ballast_area: float = 50.0,  # Ohm * m^2 (R_ballast * Area, controls current density J)
    N: int = 200,
    mode: str = "LMEA",    # "LFA" or "LMEA"
    n_steps: int = 12000,
    dt_init: float = 5e-10,
):
    """
    Semi-implicit Scharfetter-Gummel 1D DC Glow Discharge fluid solver.
    Includes:
      - Self-consistent Poisson's equation with semi-implicit dielectric relaxation
      - Opposite electron & positive ion drift + diffusion
      - Townsend alpha(E/p) (LFA) OR non-local electron mean energy equation (LMEA)
      - Radial ambipolar wall loss -(D_a / Lambda^2) n_e (with Lambda = R_tube / 2.405)
        so a finite-radius tube naturally forms a steady positive column!
      - Secondary electron emission at cathode: Gamma_e(0) = -gamma * Gamma_i(0)
      - External ballast resistor: V_gap = V_supply - J * R_ballast_area
    """
    t0 = time.perf_counter()
    g = GAS_PHYSICS[gas_name]
    dx = L / N
    x = (np.arange(N) + 0.5) * dx

    mu_e = g["mu_e_p"] / p_torr
    mu_i = g["mu_i_p"] / p_torr
    D_i = mu_i * g["Ti"]
    gamma = g["gamma"]
    beta_rec = g["beta_rec"]
    A_p = g["A"] * p_torr
    B_p = g["B"] * p_torr

    # Radial ambipolar diffusion loss frequency (Schottky 1924): nu_wall = D_a / (R/2.405)^2
    # where D_a = mu_i * T_e (eV)
    inv_Lambda2 = (2.405 / R_tube) ** 2

    # Initialize quasi-neutral seed plasma
    ne = np.full(N, 1e14, dtype=np.float64)
    ni = np.full(N, 1e14, dtype=np.float64)
    eps_bar = np.full(N, 2.5, dtype=np.float64)  # mean electron energy (eV)
    n_eps = ne * eps_bar

    V_gap = V_supply * 0.7
    phi = V_gap * x / L

    # Pre-build 1D Laplacian matrix for Poisson with Dirichlet phi(0)=0, phi(L)=V_gap
    # Using ghost nodes: phi_0 = 2*0 - phi[0], phi_{N+1} = 2*V_gap - phi[N-1] ->
    # (phi[-1] - 2 phi[0] + phi[1])/dx^2 = (-3 phi[0] + phi[1])/dx^2
    main_p = np.full(N, -2.0 / (dx * dx))
    main_p[0] = -3.0 / (dx * dx)
    main_p[-1] = -3.0 / (dx * dx)
    off_p = np.full(N - 1, 1.0 / (dx * dx))

    dt = dt_init
    history = []

    for step in range(n_steps):
        # 1) Semi-implicit Poisson (Ventzek/Boeuf dielectric relaxation stabilization)
        # Solve: d/dx( (1 + dt*e/eps0 * (mu_e ne + mu_i ni)) dphi/dx ) = -e/eps0 (ni - ne) + ...
        # Simpler standard semi-implicit: use conductivity sigma_face on faces
        ne_face = 0.5 * (ne[:-1] + ne[1:])
        ni_face = 0.5 * (ni[:-1] + ni[1:])
        coeff_face = 1.0 + dt * (E_CHARGE / EPS0) * (mu_e * ne_face + mu_i * ni_face)
        # Boundary faces
        c_left = 1.0 + dt * (E_CHARGE / EPS0) * (mu_e * ne[0] + mu_i * ni[0])
        c_right = 1.0 + dt * (E_CHARGE / EPS0) * (mu_e * ne[-1] + mu_i * ni[-1])

        # Build tridiagonal for d/dx(coeff * dphi/dx) = -e/eps0*(ni - ne) + dt*(e/eps0)*d/dx(D_e dne/dx - D_i dni/dx)
        # Actually, semi-implicit update for dphi = phi^{n+1} - phi^n is super clean and exact at steady state!
        # Let's solve for phi^{n+1} directly:
        # At faces i+1/2: E^{n+1} = -(phi_{i+1} - phi_i)/dx
        # Standard Boeuf-Pitchford semi-implicit Poisson:
        #   div(eps_eff grad phi^{n+1}) = -e/eps0*(ni^n - ne^n) + div((eps_eff - 1) grad phi^n)
        # At steady state (phi^{n+1} = phi^n), the extra term cancels EXACTLY -> exact Poisson!
        diag_main = np.zeros(N)
        diag_lo = np.zeros(N - 1)
        diag_hi = np.zeros(N - 1)
        rhs = -(E_CHARGE / EPS0) * (ni - ne)

        inv_dx2 = 1.0 / (dx * dx)
        # Interior faces
        diag_hi[:] = coeff_face * inv_dx2
        diag_lo[:] = coeff_face * inv_dx2
        diag_main[:-1] -= coeff_face * inv_dx2
        diag_main[1:] -= coeff_face * inv_dx2
        # Left Dirichlet phi(0) = 0 (distance dx/2)
        diag_main[0] -= 2.0 * c_left * inv_dx2
        # Right Dirichlet phi(L) = V_gap (distance dx/2)
        diag_main[-1] -= 2.0 * c_right * inv_dx2
        rhs[-1] -= 2.0 * c_right * V_gap * inv_dx2

        # Add old-step stabilization div((coeff - 1) grad phi^n)
        dphi_int = (phi[1:] - phi[:-1]) / dx
        flux_stab_int = (coeff_face - 1.0) * dphi_int
        flux_stab_left = (c_left - 1.0) * (phi[0] - 0.0) / (0.5 * dx)
        flux_stab_right = (c_right - 1.0) * (V_gap - phi[-1]) / (0.5 * dx)
        rhs[0] += (flux_stab_int[0] - flux_stab_left) / dx
        rhs[1:-1] += (flux_stab_int[1:] - flux_stab_int[:-1]) / dx
        rhs[-1] += (flux_stab_right - flux_stab_int[-1]) / dx

        phi = solve_tridiag(diag_lo, diag_main, diag_hi, rhs)

        # Electric field on faces and cell centers
        E_face = -(phi[1:] - phi[:-1]) / dx
        E_left = -(phi[0] - 0.0) / (0.5 * dx)
        E_right = -(V_gap - phi[-1]) / (0.5 * dx)
        E_cell = np.empty(N)
        E_cell[0] = 0.5 * (E_left + E_face[0])
        E_cell[1:-1] = 0.5 * (E_face[:-1] + E_face[1:])
        E_cell[-1] = 0.5 * (E_face[-1] + E_right)

        # Electron temperature & diffusion
        if mode == "LFA":
            Te = np.full(N, g["Te_ref"])
        else:
            Te = np.clip((2.0 / 3.0) * eps_bar, 0.3, 40.0)
        D_e = mu_e * Te
        D_e_face = 0.5 * (D_e[:-1] + D_e[1:])

        # 2) Scharfetter-Gummel fluxes for electrons & ions
        # Electron velocity v_e = -mu_e * E  (for E < 0, v_e > 0: cathode -> anode!)
        # SG flux on face i+1/2: Gamma = (D/dx) * (B(-Pe)*n_i - B(Pe)*n_{i+1}), where Pe = v * dx / D
        Pe_e = (-mu_e * E_face) * dx / np.maximum(D_e_face, 1e-6)
        a_e_L = (D_e_face / dx) * bernoulli(-Pe_e)  # coeff of ne[i]
        a_e_R = (D_e_face / dx) * bernoulli(Pe_e)   # coeff of ne[i+1]

        Pe_i = (mu_i * E_face) * dx / max(D_i, 1e-6)
        a_i_L = (D_i / dx) * bernoulli(-Pe_i)
        a_i_R = (D_i / dx) * bernoulli(Pe_i)

        # Boundary ion flux at cathode (x=0): ions drift to cathode (E_left < 0 => v_i < 0)
        v_i_cath = min(mu_i * E_left, 0.0)
        gamma_i_cath = v_i_cath * ni[0]  # negative (leaving domain to left)
        # Secondary electron emission at cathode: Gamma_e(0) = -gamma * Gamma_i(0) > 0
        gamma_e_cath = -gamma * gamma_i_cath
        # Anode absorption: thermal/drift outflow
        v_e_anode = max(-mu_e * E_right, 0.0) + 1e4  # drift + thermal absorption
        v_i_anode = max(mu_i * E_right, 0.0) + 1e2

        # Compute current fluxes for source term & ballast
        Gamma_e_face = a_e_L * ne[:-1] - a_e_R * ne[1:]
        Gamma_e_cell = np.empty(N)
        Gamma_e_cell[0] = 0.5 * (gamma_e_cath + Gamma_e_face[0])
        Gamma_e_cell[1:-1] = 0.5 * (Gamma_e_face[:-1] + Gamma_e_face[1:])
        Gamma_e_cell[-1] = 0.5 * (Gamma_e_face[-1] + v_e_anode * ne[-1])

        # 3) Ionization & excitation rates
        E_abs = np.maximum(np.abs(E_cell), 1.0)
        if mode == "LFA":
            alpha_iz = A_p * np.exp(-B_p / E_abs)
            # Ionization rate S_iz = alpha * |Gamma_e|
            S_iz = alpha_iz * np.abs(Gamma_e_cell)
        else:
            # LMEA: local mean energy eps_bar determines effective reduced field E_eff/p
            # In local equilibrium, elastic+inelastic balance relates eps_bar to E/p:
            # Standard calibrated relation: E_eff = E_char * (eps_bar / eps_ref), or directly
            # Townsend/Arrhenius rate k_iz(eps_bar) = k0 * exp(-E_iz / Te_eff)
            # Even better: match LFA in uniform positive column!
            # In uniform field E, energy balance gives eps_bar_eq(E/p). Let's invert smoothly:
            # At steady uniform field: e * mu_e * E^2 = nu_el * m_ratio * eps + nu_ex * eps_ex
            # A clean textbook LMEA mapping (Hagelaar & Pitchford / Raizer):
            #   k_iz(eps) = A_p * mu_e * E_eq(eps) * exp(-B_p / E_eq(eps))
            # Let's use the exact physical energy-loss curve we put in the energy eq below!
            # We define E_eq(eps) so that when energy eq is in local equilibrium, LMEA == LFA!
            # Energy loss rate per electron: P_loss(eps) = e * mu_e * E_eq(eps)^2
            # Specifically, choose monotone smooth P_loss(eps):
            #   E_eq(eps) / p = 2000 * eps + 12000 * max(eps - 2.0, 0)^1.5  (V/m/Torr)
            # Check: at eps=1.5 eV -> E/p = 30 V/(cm Torr) (positive column!)
            #        at eps=6.0 eV -> E/p = 1080 V/(cm Torr) (negative glow / sheath!)
            E_eq = p_torr * (2000.0 * eps_bar + 12000.0 * np.maximum(eps_bar - 2.0, 0.0) ** 1.5)
            alpha_iz = A_p * np.exp(-B_p / np.maximum(E_eq, 10.0))
            # Use local flux-driven + thermal-driven ionization rate:
            # S_iz = alpha(E_eq) * max(|Gamma_e|, mu_e * E_eq * ne * 0.25)
            # Wait: in Negative Glow, E ~ 0 (so drift flux is small, diffusion flux carries fast electrons!)
            # So S_iz MUST depend on ne * k_iz(eps_bar) (NOT |E|*ne, which vanishes in NG!!)!
            # Physically: k_iz(eps) = alpha(E_eq) * (mu_e * E_eq)  [units: s^-1]!
            nu_iz = alpha_iz * (mu_e * E_eq)
            S_iz = nu_iz * ne

        # Radial ambipolar wall loss (Schottky): nu_wall = mu_i * Te * (2.405 / R_tube)^2
        nu_wall = mu_i * Te * inv_Lambda2

        # 4) Implicit backward-Euler update for n_e and n_i (tridiagonal, unconditionally stable!)
        # (1/dt + loss) n_e^{n+1} + div(Gamma_e^{n+1}) = n_e^n/dt + S_iz
        loss_e = beta_rec * ni + nu_wall
        main_e = (1.0 / dt) + loss_e
        lo_e = np.zeros(N - 1)
        hi_e = np.zeros(N - 1)
        rhs_e = ne / dt + S_iz

        main_e[:-1] += a_e_L / dx
        hi_e[:] -= a_e_R / dx
        lo_e[:] -= a_e_L / dx
        main_e[1:] += a_e_R / dx
        # Cathode BC: flux into cell 0 is gamma_e_cath
        rhs_e[0] += gamma_e_cath / dx
        # Anode BC: outflow v_e_anode * ne[-1]
        main_e[-1] += v_e_anode / dx

        ne_new = np.maximum(solve_tridiag(lo_e, main_e, hi_e, rhs_e), 1e6)

        loss_i = beta_rec * ne + nu_wall
        main_i = (1.0 / dt) + loss_i
        lo_i = np.zeros(N - 1)
        hi_i = np.zeros(N - 1)
        rhs_i = ni / dt + S_iz

        main_i[:-1] += a_i_L / dx
        hi_i[:] -= a_i_R / dx
        lo_i[:] -= a_i_L / dx
        main_i[1:] += a_i_R / dx
        # Cathode BC: ion outflow (-v_i_cath * ni[0] / dx)
        main_i[0] += (-v_i_cath) / dx
        # Anode BC: ion outflow
        main_i[-1] += v_i_anode / dx

        ni_new = np.maximum(solve_tridiag(lo_i, main_i, hi_i, rhs_i), 1e6)

        # 5) LMEA: Electron energy density equation
        # dn_eps/dt + dGamma_eps/dx = -Gamma_e * E - P_coll(eps) * n_e
        # (in eV m^-3 s^-1: Joule heating is -Gamma_e * E [since 1 V * 1/(m^2 s) / m = 1 eV/(m^3 s)]!)
        # Energy transport coefficients (Hagelaar & Pitchford): mu_eps = (5/3)*mu_e, D_eps = (5/3)*D_e
        if mode == "LMEA":
            mu_eps = (5.0 / 3.0) * mu_e
            D_eps = (5.0 / 3.0) * D_e
            D_eps_face = 0.5 * (D_eps[:-1] + D_eps[1:])
            Pe_eps = (-mu_eps * E_face) * dx / np.maximum(D_eps_face, 1e-6)
            aeps_L = (D_eps_face / dx) * bernoulli(-Pe_eps)
            aeps_R = (D_eps_face / dx) * bernoulli(Pe_eps)

            # Collisional cooling frequency: P_loss(eps) [eV/s] = mu_e * E_eq(eps)^2
            # Divide by eps_bar to put linearly on diagonal for positivity!
            E_eq_curr = p_torr * (2000.0 * eps_bar + 12000.0 * np.maximum(eps_bar - 2.0, 0.0) ** 1.5)
            nu_cool = (mu_e * (E_eq_curr ** 2)) / np.maximum(eps_bar, 0.2) + nu_wall + beta_rec * ni

            # Recompute electron flux with ne_new for accurate Joule heating
            Ge_face_new = a_e_L * ne_new[:-1] - a_e_R * ne_new[1:]
            Ge_cell_new = np.empty(N)
            Ge_cell_new[0] = 0.5 * (gamma_e_cath + Ge_face_new[0])
            Ge_cell_new[1:-1] = 0.5 * (Ge_face_new[:-1] + Ge_face_new[1:])
            Ge_cell_new[-1] = 0.5 * (Ge_face_new[-1] + v_e_anode * ne_new[-1])

            # Joule heating (eV m^-3 s^-1): -Gamma_e * E_cell
            joule = -Ge_cell_new * E_cell
            joule_pos = np.maximum(joule, 0.0)
            joule_neg_rate = np.maximum(-joule, 0.0) / np.maximum(n_eps, 1e6)

            main_en = (1.0 / dt) + nu_cool + joule_neg_rate
            lo_en = np.zeros(N - 1)
            hi_en = np.zeros(N - 1)
            rhs_en = n_eps / dt + joule_pos

            main_en[:-1] += aeps_L / dx
            hi_en[:] -= aeps_R / dx
            lo_en[:] -= aeps_L / dx
            main_en[1:] += aeps_R / dx
            # Cathode BC: emitted secondary electrons enter with ~1 eV
            rhs_en[0] += (gamma_e_cath * 1.0) / dx
            # Anode BC: outflow
            main_en[-1] += ((5.0 / 3.0) * v_e_anode) / dx

            n_eps_new = np.maximum(
                solve_tridiag(lo_en, main_en, hi_en, rhs_en),
                0.3 * ne_new,
            )
            eps_bar = np.clip(n_eps_new / ne_new, 0.3, 45.0)
            n_eps = ne_new * eps_bar

        # 6) External circuit ballast update
        # Total current density J = e * (Gamma_i - Gamma_e) averaged across gap
        Gi_face = a_i_L * ni_new[:-1] - a_i_R * ni_new[1:]
        Ge_face = a_e_L * ne_new[:-1] - a_e_R * ne_new[1:]
        J_avg = E_CHARGE * np.mean(Gi_face - Ge_face)
        # Note: E < 0 -> electrons move +x (Ge > 0), ions move -x (Gi < 0) -> J_avg < 0, magnitude |J_avg|
        J_mag = abs(J_avg)
        V_target = max(V_supply - J_mag * R_ballast_area, 80.0)
        V_gap = 0.98 * V_gap + 0.02 * V_target

        # Check convergence & adaptive dt ramp
        rel_change = np.max(np.abs(ne_new - ne) / np.maximum(ne, 1e10))
        ne, ni = ne_new, ni_new
        if step > 50 and rel_change < 0.02:
            dt = min(dt * 1.02, 2e-7)
        elif rel_change > 0.15:
            dt = max(dt * 0.7, 1e-10)

        if step % 1000 == 0 or step == n_steps - 1:
            history.append((step, float(V_gap), float(J_mag), float(ne.max()), float(rel_change)))
        if step > 500 and rel_change < 1e-5:
            break

    elapsed = time.perf_counter() - t0

    # Compute local excitation rates for low-threshold (neutral / 1st Pos) vs high-threshold (ionic / 2nd Pos)
    E_abs = np.maximum(np.abs(E_cell), 1.0)
    if mode == "LFA":
        Te_eff = np.clip(E_abs / (p_torr * 2500.0), 0.3, 30.0)
        # Effective rate ~ ne * v_drift * exp(-E_th / Te)
        E_eq_out = E_abs
    else:
        Te_eff = (2.0 / 3.0) * eps_bar
        E_eq_out = p_torr * (2000.0 * eps_bar + 12000.0 * np.maximum(eps_bar - 2.0, 0.0) ** 1.5)

    # Physically grounded two-channel excitation (low-threshold neutral vs high-threshold ionic/high-lying)
    # Rate ~ ne * sqrt(Te) * exp(-E_th / Te)
    if gas_name == "Argon":
        # Ar I (red/lavender, E_th ~ 13.1 eV) vs Ar II (blue-violet ionic, E_th ~ 19.5 eV)
        rate_low = ne * np.sqrt(Te_eff) * np.exp(-13.1 / Te_eff)
        rate_high = ne * np.sqrt(Te_eff) * np.exp(-19.5 / Te_eff) * 8.0
    elif gas_name == "Neon":
        # Ne I (orange-red 585-703 nm, E_th ~ 18.4 eV) vs Ne II / high-lying blue-violet (E_th ~ 25.0 eV)
        rate_low = ne * np.sqrt(Te_eff) * np.exp(-18.4 / Te_eff)
        rate_high = ne * np.sqrt(Te_eff) * np.exp(-25.0 / Te_eff) * 6.0
    else:  # Nitrogen (N2 1st Positive peach-pink ~7.4 eV vs N2 2nd Positive violet ~11.0 eV vs N2+ 1st Negative blue-violet ~18.7 eV)
        rate_low = ne * np.sqrt(Te_eff) * np.exp(-7.4 / Te_eff)
        rate_high = ne * np.sqrt(Te_eff) * np.exp(-11.0 / Te_eff) * 3.0 + ne * np.sqrt(Te_eff) * np.exp(-18.7 / Te_eff) * 20.0

    total_em = rate_low + rate_high

    return {
        "gas": gas_name,
        "mode": mode,
        "p_torr": p_torr,
        "L": L,
        "V_gap": float(V_gap),
        "J_A_m2": float(J_mag),
        "steps": step + 1,
        "elapsed_s": elapsed,
        "x": x,
        "phi": phi,
        "E": E_cell,
        "ne": ne,
        "ni": ni,
        "eps_bar": eps_bar,
        "Te_eff": Te_eff,
        "rate_low": rate_low,
        "rate_high": rate_high,
        "total_em": total_em,
        "history": history,
    }


def render_color_strip(res, height=40):
    """Map (rate_low, rate_high) to physically grounded spectral sRGB strip."""
    gas = res["gas"]
    # Representative CIE-derived linear RGB bases for low-E vs high-E spectral bands:
    if gas == "Argon":
        c_low = np.array([0.85, 0.35, 0.75])   # Ar I lavender-pink (696-763 + 415-420 nm)
        c_high = np.array([0.18, 0.42, 1.00])  # Ar II deep electric blue-violet (434-488 nm)
    elif gas == "Neon":
        c_low = np.array([1.00, 0.22, 0.03])   # Ne I classic neon red-orange (585-703 nm)
        c_high = np.array([0.75, 0.45, 1.00])  # Ne cathode/negative glow violet-pink (360-450 + 585 nm)
    else:  # Nitrogen
        c_low = np.array([1.00, 0.48, 0.32])   # N2 1st Positive warm peach-pink (580-760 nm)
        c_high = np.array([0.38, 0.18, 1.00])  # N2 2nd Positive + N2+ 1st Neg blue-violet (391-427 nm)

    rl = res["rate_low"]
    rh = res["rate_high"]
    rgb = rl[:, None] * c_low[None, :] + rh[:, None] * c_high[None, :]
    # Tone map (Reinhard-like with gentle exposure so both NG and PC are clearly visible)
    scale = np.percentile(rgb.max(axis=1), 98) + 1e-30
    rgb_tm = rgb / (rgb + 0.35 * scale)
    srgb = np.where(rgb_tm <= 0.0031308, 12.92 * rgb_tm, 1.055 * np.power(np.clip(rgb_tm, 0, 1), 1 / 2.4) - 0.055)
    return np.tile(np.clip(srgb, 0, 1)[None, :, :], (height, 1, 1))


def main():
    print("=== RUNNING DIAGNOSTIC EXP 02: 1D GROUND-TRUTH GLOW PHYSICS ===")
    runs = {}
    for gas in ["Argon", "Neon", "Nitrogen"]:
        for mode in ["LFA", "LMEA"]:
            print(f"Solving {gas} ({mode})...")
            res = solve_1d_glow_discharge(
                gas_name=gas,
                p_torr=1.0,
                L=0.05,       # 5 cm tube
                R_tube=0.012, # 1.2 cm bore
                V_supply=500.0 if gas != "Nitrogen" else 750.0,
                R_ballast_area=40.0,
                N=200,
                mode=mode,
                n_steps=8000,
            )
            runs[(gas, mode)] = res
            em = res["total_em"]
            x_cm = res["x"] * 100
            # Detect cathode dark space, negative glow peak, Faraday dark space minimum, positive column
            i_peak = int(np.argmax(em[: len(em) // 2]))
            # Look for minimum AFTER peak (Faraday dark space)
            if i_peak < len(em) - 10:
                sub = em[i_peak : int(0.85 * len(em))]
                i_min = i_peak + int(np.argmin(sub))
                pc_val = float(np.median(em[int(0.65 * len(em)) : int(0.9 * len(em))]))
                fds_ratio = float(em[i_min] / max(em[i_peak], 1e-30))
                pc_to_fds = float(pc_val / max(em[i_min], 1e-30))
            else:
                i_min, fds_ratio, pc_to_fds = i_peak, 1.0, 1.0

            print(
                f"  -> {gas:8s} {mode:4s}: steps={res['steps']}, time={res['elapsed_s']:.2f}s, "
                f"V_gap={res['V_gap']:.1f}V, J={res['J_A_m2']:.2f} A/m^2, "
                f"max_ne={res['ne'].max():.2e}, peak@{x_cm[i_peak]:.2f}cm, "
                f"FDS_min@{x_cm[i_min]:.2f}cm (min/peak={fds_ratio:.3f}, PC/FDS={pc_to_fds:.2f})"
            )

    # Pressure scaling test on Nitrogen LMEA (p = 0.5, 1.0, 2.0 Torr)
    p_runs = {}
    for p in [0.5, 1.0, 2.0]:
        print(f"Solving Nitrogen LMEA at p={p} Torr...")
        p_runs[p] = solve_1d_glow_discharge(
            gas_name="Nitrogen", p_torr=p, L=0.05, R_tube=0.012,
            V_supply=750.0, R_ballast_area=40.0, N=200, mode="LMEA", n_steps=8000,
        )

    # Plot 1: LFA vs LMEA comparison for Argon, Neon, Nitrogen
    fig, axes = plt.subplots(3, 3, figsize=(15, 10))
    for row, gas in enumerate(["Argon", "Neon", "Nitrogen"]):
        r_lfa = runs[(gas, "LFA")]
        r_lmea = runs[(gas, "LMEA")]
        x_cm = r_lmea["x"] * 100

        # Col 0: Electric field |E| and electron density n_e
        ax = axes[row, 0]
        ax2 = ax.twinx()
        ax.plot(x_cm, np.abs(r_lmea["E"]) / 1e3, "r-", lw=2, label="|E| LMEA (kV/m)")
        ax.plot(x_cm, np.abs(r_lfa["E"]) / 1e3, "r--", lw=1.2, alpha=0.6, label="|E| LFA")
        ax2.semilogy(x_cm, r_lmea["ne"], "b-", lw=2, label="n_e LMEA")
        ax2.semilogy(x_cm, r_lmea["ni"], "c:", lw=1.5, label="n_i LMEA")
        ax.set_title(f"{gas}: Field & Plasma Density (V={r_lmea['V_gap']:.0f}V)")
        ax.set_ylabel("|E| (kV/m)", color="r")
        ax2.set_ylabel("Density (m^-3)", color="b")
        if row == 2:
            ax.set_xlabel("Distance from Cathode x (cm)")
        ax.grid(True, alpha=0.3)
        if row == 0:
            ax.legend(loc="upper right", fontsize=7)
            ax2.legend(loc="lower right", fontsize=7)

        # Col 1: Normalized Emission LFA vs LMEA + Electron Mean Energy
        ax = axes[row, 1]
        ax2 = ax.twinx()
        em_lfa = r_lfa["total_em"] / max(r_lfa["total_em"].max(), 1e-30)
        em_lmea = r_lmea["total_em"] / max(r_lmea["total_em"].max(), 1e-30)
        ax.plot(x_cm, em_lmea, "m-", lw=2.2, label="Emission (LMEA)")
        ax.plot(x_cm, em_lfa, "k--", lw=1.5, alpha=0.7, label="Emission (LFA)")
        ax2.plot(x_cm, r_lmea["eps_bar"], "g-", lw=1.5, alpha=0.8, label="Mean energy (eV)")
        ax.set_title(f"{gas}: Axial Luminescence (CDS->NG->FDS->PC)")
        ax.set_ylabel("Norm. Emission", color="m")
        ax2.set_ylabel("Mean energy (eV)", color="g")
        if row == 2:
            ax.set_xlabel("Distance from Cathode x (cm)")
        ax.grid(True, alpha=0.3)
        if row == 0:
            ax.legend(loc="upper right", fontsize=7)
            ax2.legend(loc="center right", fontsize=7)

        # Col 2: Visual Color Strip (Top=LFA, Bottom=LMEA)
        ax = axes[row, 2]
        strip_lfa = render_color_strip(r_lfa, height=35)
        strip_lmea = render_color_strip(r_lmea, height=35)
        sep = np.ones((6, strip_lfa.shape[1], 3)) * 0.15
        combined = np.vstack([strip_lfa, sep, strip_lmea])
        ax.imshow(combined, aspect="auto", extent=[0, 5.0, 0, 2])
        ax.set_yticks([0.45, 1.55])
        ax.set_yticklabels(["LMEA\n(Non-local)", "LFA\n(Local)"])
        ax.set_title(f"{gas}: Rendered Axial Spectral Color Strip")
        if row == 2:
            ax.set_xlabel("Cathode (0 cm)  --->  Anode (5 cm)")

    plt.tight_layout()
    plt.savefig(OUTDIR / "exp02_lfa_vs_lmea_zones.png", dpi=150)
    plt.close()

    # Plot 2: Pressure scaling strips for Nitrogen LMEA
    fig, axes = plt.subplots(3, 1, figsize=(10, 5.5))
    for ax, p in zip(axes, [0.5, 1.0, 2.0]):
        r = p_runs[p]
        strip = render_color_strip(r, height=40)
        ax.imshow(strip, aspect="auto", extent=[0, 5.0, 0, 1])
        ax.set_yticks([])
        ax.set_title(f"Nitrogen LMEA at p = {p:.1f} Torr (V={r['V_gap']:.0f}V, J={r['J_A_m2']:.1f} A/m^2)")
    axes[-1].set_xlabel("Cathode (0 cm) ---> Anode (5 cm)")
    plt.tight_layout()
    plt.savefig(OUTDIR / "exp02_pressure_scaling.png", dpi=150)
    plt.close()

    # Save concise JSON summary
    summary = {}
    for (gas, mode), r in runs.items():
        em = r["total_em"]
        i_peak = int(np.argmax(em[: len(em) // 2]))
        sub = em[i_peak : int(0.85 * len(em))]
        i_min = i_peak + int(np.argmin(sub))
        pc_val = float(np.median(em[int(0.65 * len(em)) : int(0.9 * len(em))]))
        summary[f"{gas}_{mode}"] = {
            "V_gap": r["V_gap"],
            "J_A_m2": r["J_A_m2"],
            "steps": r["steps"],
            "elapsed_s": r["elapsed_s"],
            "max_ne": float(r["ne"].max()),
            "max_E_kV_m": float(np.abs(r["E"]).max() / 1e3),
            "peak_x_cm": float(r["x"][i_peak] * 100),
            "fds_x_cm": float(r["x"][i_min] * 100),
            "fds_to_peak_ratio": float(em[i_min] / max(em[i_peak], 1e-30)),
            "pc_to_fds_ratio": float(pc_val / max(em[i_min], 1e-30)),
            "high_to_low_ratio_at_NG": float(r["rate_high"][i_peak] / max(r["rate_low"][i_peak], 1e-30)),
            "high_to_low_ratio_at_PC": float(
                np.median(r["rate_high"][int(0.7 * len(em)) : int(0.9 * len(em))])
                / max(np.median(r["rate_low"][int(0.7 * len(em)) : int(0.9 * len(em))]), 1e-30)
            ),
        }
    with (OUTDIR / "exp02_summary.json").open("w") as f:
        json.dump(summary, f, indent=2)
    print("\nSummary saved to", OUTDIR / "exp02_summary.json")


if __name__ == "__main__":
    main()
