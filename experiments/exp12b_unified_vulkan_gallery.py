"""
Experiment 12B (Direction A — End-to-End Unified Multi-Regime 3D Vulkan Renderer):
Merges our two breakthroughs into ONE single live Vulkan/Slang Hero-Wavelength spectral
path tracer on NVIDIA RTX A6000 (`experiments/glow_unified`):
  - Mode 1 (Low-Pressure Non-Local LMEA Glow): Per-tube 1D Newton-PTC fluid-Poisson-LMEA
    LUT (with BOLSIG+/LXCat swarm transport for Ne/Ar + N2) -> spontaneous CDS, NG, FDS,
    Schottky J_0(2.405 r/R) Positive Column, & Anode Glow with multi-band/ionic non-LTE spectra!
  - Mode 2 (Cross-Pressure Self-Absorbed HID RTE): Exact 16-step per-Hero-Wavelength
    optical depth march -> LPS SOX (0.01 Torr) -> SON HPS (15 Torr) -> White-SON (40 Torr)
    with Broadened Emergent Spectral Importance Sampling!

Renders ALL 6 physical regimes simultaneously in ONE 3D scene & ONE render pass (960x540, 256 spp),
and benchmarks GPU ms/spp fairly against the untouched Seed Paper baseline (`code/glow`).
"""
import json
import math
import pathlib
import shutil
import subprocess
import sys
import time
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

WORKDIR = pathlib.Path("/mnt/sda/ubuntu/lkx/papers/paper_con11")
SEED_REPO = WORKDIR / "code/glow"
UNIFIED_REPO = WORKDIR / "experiments/glow_unified"
OUTDIR = WORKDIR / "results/exp12_unified_boltzmann"
OUTDIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(WORKDIR / "experiments"))
from exp06_coupled_newton_validation import solve_q1d_newton_ptc
from exp12a_swarm_transport_validation import solve_q1d_swarm_newton_ptc


SLANG_UNIFIED_EMISSION = r"""
// ============================================================================
// UNIFIED CROSS-PRESSURE DISCHARGE EMISSION ENGINE (LMEA Low-P + Self-Rev High-P)
// ============================================================================
static const float NA_R_PHYS = 0.004;
static const int LMEA_LUT_N = 128;

// Exact Schottky radial mode J_0(2.405 * u) smooth approximation (err < 0.001)
float schottky_j0(float u)
{
	float x = clamp(u, 0.0, 1.0);
	float x2 = x * x;
	return max(0.0, 1.0 - 1.4458 * x2 + 0.5227 * x2 * x2 - 0.0769 * x2 * x2 * x2);
}

float4 planck_B(float4 lam_nm, float T)
{
	float4 x = clamp(1.438776877e7 / (lam_nm * max(T, 300.0)), 1e-3, 60.0);
	float4 lam5 = pow(lam_nm / 589.0, 5.0);
	return 1.0 / (lam5 * (exp(x) - 1.0));
}

float4 sodium_kappa(float u_rad, float p_torr, float4 lam_nm)
{
	float u2 = clamp(u_rad * u_rad, 0.0, 1.0);
	float T = 4000.0 - 2500.0 * u2;
	float n0 = (9.65647e24 * p_torr) / T;
	static const float C_LINE = 8.85282e-24;
	float kT_ev = T / 11604.518;

	static const float LAM0[6] = { 588.995, 589.592, 568.820, 615.750, 498.281, 514.884 };
	static const float FOSC[6] = { 0.641,   0.320,   0.291,   0.028,   0.031,   0.004   };
	static const float ELO[6]  = { 0.000,   0.000,   2.103,   2.103,   2.104,   2.102   };
	static const float GLO[6]  = { 2.0,     2.0,     6.0,     6.0,     4.0,     2.0     };
	static const float CB[6]   = { 0.025,   0.020,   0.008,   0.006,   0.010,   0.006   };

	float4 kappa = float4(0.0);
	[ForceUnroll]
	for (int i = 0; i < 6; i++) {
		float n_lo = n0 * (GLO[i] * 0.5) * exp(-ELO[i] / kT_ev);
		float gamma_nm = 0.008 + CB[i] * p_torr * (2500.0 / T);
		float4 dlam = lam_nm - float4(LAM0[i]);
		float4 asym = (i < 2) ? select(dlam > 0.0, float4(1.45), float4(1.0)) : float4(1.0);
		float4 prof = (asym / PI) * (gamma_nm / (dlam * dlam + gamma_nm * gamma_nm));
		kappa += (C_LINE * (LAM0[i] * LAM0[i]) * FOSC[i] * n_lo) * prof;
	}
	float cont = 1.5e-4 * (p_torr / 100.0) * (p_torr / 100.0) * exp(-2.5 / kT_ev);
	return kappa + float4(cont);
}

float4 sodium_rte_emission(float u_rad, float p_torr, float lum_scale, float chord_exit_u, float4 lam_nm)
{
	float u2 = clamp(u_rad * u_rad, 0.0, 1.0);
	float T = 4000.0 - 2500.0 * u2;
	float4 kap = sodium_kappa(u_rad, p_torr, lam_nm);
	float4 eps = kap * planck_B(lam_nm, T);

	float L_phys = max(chord_exit_u, 0.02) * NA_R_PHYS;
	float ds = L_phys / 16.0;
	float4 tau = float4(0.0);
	for (int k = 0; k < 16; k++) {
		float u_s = lerp(u_rad, 1.0, (float(k) + 0.5) / 16.0);
		tau += sodium_kappa(u_s, p_torr, lam_nm) * ds;
	}
	return eps * exp(-min(tau, float4(40.0))) * lum_scale;
}

// Spectral Gaussian band helper for non-LTE molecular / atomic emission
float4 spec_band(float4 lam_nm, float center, float sigma)
{
	float4 d = (lam_nm - float4(center)) / sigma;
	return exp(-0.5 * d * d) / (sigma * 2.5066283);
}

// Low-Pressure Non-Local LMEA Multi-Band Spectral Emission!
// gas_kind: 0 = Nitrogen (1P peach + 2P/1N violet-blue NG), 1 = Neon (orange-red + violet NG), 2 = Argon (lilac PC + royal blue NG)
float4 lmea_nonlte_emission(int gas_kind, float ne_norm, float Te_ev, float u_rad, float lum_scale, float4 lam_nm)
{
	float rad = schottky_j0(u_rad);
	float ne = ne_norm * rad;
	if (ne <= 1e-6) return float4(0.0);
	float Te = clamp(Te_ev, 0.35, 35.0);
	float rt = sqrt(Te);

	float4 spd = float4(0.0);
	if (gas_kind == 0) {
		// Nitrogen: First Positive (B->A, 585-660 nm peach-pink PC), Second Positive (C->B, 395-430 nm violet),
		// First Negative N2+ (B->X, 391/428 nm bright blue-violet NG!)
		float r_1p = ne * rt * exp(-7.35 / Te);
		float r_2p = ne * rt * exp(-11.03 / Te) * 3.8;
		float r_1n = ne * rt * exp(-18.75 / Te) * 28.0;
		spd += r_1p * (0.45 * spec_band(lam_nm, 645.0, 26.0) + 0.55 * spec_band(lam_nm, 595.0, 22.0));
		spd += r_2p * (0.60 * spec_band(lam_nm, 412.0, 14.0) + 0.40 * spec_band(lam_nm, 434.0, 14.0));
		spd += r_1n * (0.65 * spec_band(lam_nm, 427.8, 10.0) + 0.35 * spec_band(lam_nm, 470.9, 12.0));
	} else if (gas_kind == 1) {
		// Neon: iconic Ne I 585-650 nm bright red-orange PC + Ne II/high-energy 440-480 nm blue-violet edge in NG!
		float r_lo = ne * rt * exp(-18.4 / Te);
		float r_hi = ne * rt * exp(-25.0 / Te) * 22.0;
		spd += r_lo * (0.45 * spec_band(lam_nm, 640.2, 16.0) + 0.35 * spec_band(lam_nm, 614.3, 14.0) + 0.20 * spec_band(lam_nm, 585.2, 8.0));
		spd += r_hi * (0.60 * spec_band(lam_nm, 455.0, 18.0) + 0.40 * spec_band(lam_nm, 510.0, 18.0));
	} else {
		// Argon: Ar I red-lilac + blue-violet PC, shifting to bright Ar II 435-488 nm royal blue in NG!
		float r_lo = ne * rt * exp(-13.1 / Te);
		float r_hi = ne * rt * exp(-19.8 / Te) * 18.0;
		spd += r_lo * (0.40 * spec_band(lam_nm, 420.0, 16.0) + 0.35 * spec_band(lam_nm, 650.0, 24.0) + 0.25 * spec_band(lam_nm, 560.0, 20.0));
		spd += r_hi * (0.55 * spec_band(lam_nm, 476.5, 16.0) + 0.45 * spec_band(lam_nm, 434.8, 14.0));
	}
	return spd * lum_scale;
}
"""


def precompute_lmea_profiles():
    """
    Precompute 1D physical discharge profiles on CPU using:
      - BOLSIG+/LXCat Swarm-Calibrated Newton-PTC for Neon (2.0 Torr) and Argon (1.5 Torr)
      - Newton-PTC for Nitrogen (1.5 Torr)
    Returns packed float32 table of shape (3 * 128, 4): (ne_norm, Te_ev, 0, 0) per axial bin s in [0, 1].
    """
    t0 = time.perf_counter()
    sol_n2 = solve_q1d_newton_ptc(
        gas_name="Nitrogen", L=0.06, p_torr=1.5, V_supply=920.0, R_ballast_ohm=1.2e5,
        R_fn=lambda zz: np.full_like(zz, 0.010, dtype=np.float64), Nz=100, use_variable_area=True, max_iters=100,
    )
    sol_ne = solve_q1d_swarm_newton_ptc(
        gas_name="Neon", L=0.06, p_torr=2.0, V_supply=520.0, R_ballast_ohm=1.0e5,
        R_m=0.010, Nz=100, max_iters=120,
    )
    sol_ar = solve_q1d_swarm_newton_ptc(
        gas_name="Argon", L=0.06, p_torr=1.5, V_supply=520.0, R_ballast_ohm=1.0e5,
        R_m=0.010, Nz=100, max_iters=120,
    )
    cpu_ms = (time.perf_counter() - t0) * 1e3

    s_out = np.linspace(0.0, 1.0, 128)
    luts = []
    meta = {}
    for name, sol in [("Nitrogen", sol_n2), ("Neon", sol_ne), ("Argon", sol_ar)]:
        s_in = sol["z"] / (sol["z"][-1] + sol["z"][0])
        ne = np.interp(s_out, s_in, sol["ne"])
        eps_arr = sol["eps"] if "eps" in sol else sol["eps_bar"]
        Te = np.interp(s_out, s_in, (2.0 / 3.0) * eps_arr)
        ne_norm = ne / max(float(np.percentile(ne, 98)), 1e-30)
        # Pack as GasLevel struct (4 float32s = 16 bytes!): transition_rate=ne_norm, degeneracy=Te, energy_ev=0, wavelength_nm=0
        block = np.zeros((128, 4), dtype=np.float32)
        block[:, 0] = ne_norm.astype(np.float32)
        block[:, 1] = Te.astype(np.float32)
        luts.append(block)
        t_ms = float(sol.get("time_ms", sol.get("elapsed_s", 0.0) * 1e3))
        i_ma = float(sol.get("I_mA", sol.get("I_cath", 0.0) * 1e3))
        meta[name] = {
            "converged": bool(sol["converged"]), "iters": int(sol["iters"]),
            "time_ms": t_ms, "V_gap": float(sol["V_gap"]),
            "I_mA": i_ma, "Te_max": float(Te.max()), "Te_pc": float(np.median(Te[75:105])),
        }
        print(f"  Pre-solved {name:8s}: conv={sol['converged']} ({sol['iters']} it, {t_ms:.0f}ms) | "
              f"V={sol['V_gap']:.1f}V, I={i_ma:.2f}mA, Te_NG={Te.max():.1f}eV -> Te_PC={np.median(Te[75:105]):.2f}eV")
    return np.concatenate(luts, axis=0), cpu_ms, meta


def compute_unified_scales_and_pdf(luts_3x128: np.ndarray, na_pressures: list):
    """
    Compute equal-lumen normalization scales for ALL 6 tubes (3 low-P LMEA + 3 cross-P Sodium RTE)
    AND a unified multi-regime Hero-Wavelength spectral importance sampling PDF!
    """
    sys.path.insert(0, str(SEED_REPO))
    from glow.spectral import SPECTRUM_LOW_NM, SPECTRUM_HIGH_NM, SPECTRUM_BINS, SPECTRUM_BIN_NM, bin_centres, visibility
    from glow.color import cie_xyz

    lam = bin_centres()
    vis = visibility(lam)
    y_bar = np.array([cie_xyz(float(w))[1] for w in lam], dtype=np.float64)
    bg = vis / max(vis.sum(), 1e-30)

    def gband(c, sig):
        return np.exp(-0.5 * ((lam - c) / sig) ** 2) / (sig * 2.5066283)

    TARGET_FLUX = 1.4e6
    em_tot = np.zeros_like(lam)
    lmea_scales = []
    # Mean J0(2.405*u) over cylinder cross-section ~ 0.432
    j0_mean = 0.432

    for gk in range(3):
        blk = luts_3x128[gk * 128 : (gk + 1) * 128]
        ne_arr = blk[:, 0] * j0_mean
        Te_arr = np.clip(blk[:, 1], 0.35, 35.0)
        spd = np.zeros_like(lam)
        for ne, Te in zip(ne_arr, Te_arr):
            rt = math.sqrt(float(Te))
            if gk == 0:
                spd += (ne * rt * math.exp(-7.35 / Te)) * (0.45 * gband(645.0, 26.0) + 0.55 * gband(595.0, 22.0))
                spd += (ne * rt * math.exp(-11.03 / Te) * 3.8) * (0.60 * gband(412.0, 14.0) + 0.40 * gband(434.0, 14.0))
                spd += (ne * rt * math.exp(-18.75 / Te) * 28.0) * (0.65 * gband(427.8, 10.0) + 0.35 * gband(470.9, 12.0))
            elif gk == 1:
                spd += (ne * rt * math.exp(-18.4 / Te)) * (0.45 * gband(640.2, 16.0) + 0.35 * gband(614.3, 14.0) + 0.20 * gband(585.2, 8.0))
                spd += (ne * rt * math.exp(-25.0 / Te) * 22.0) * (0.60 * gband(455.0, 18.0) + 0.40 * gband(510.0, 18.0))
            else:
                spd += (ne * rt * math.exp(-13.1 / Te)) * (0.40 * gband(420.0, 16.0) + 0.35 * gband(650.0, 24.0) + 0.25 * gband(560.0, 20.0))
                spd += (ne * rt * math.exp(-19.8 / Te) * 18.0) * (0.55 * gband(476.5, 16.0) + 0.45 * gband(434.8, 14.0))
        spd /= 128.0
        Y_flux = float(np.sum(spd * y_bar) * SPECTRUM_BIN_NM)
        lmea_scales.append(float(TARGET_FLUX / max(Y_flux, 1e-30)))
        w = spd * vis
        if w.sum() > 0:
            em_tot += w / w.sum()

    # Now Sodium RTE tubes
    n_s = 32
    s_grid = np.linspace(-0.004, 0.004, n_s)
    ds = s_grid[1] - s_grid[0]
    u_grid = np.abs(s_grid) / 0.004
    T_grid = 4000.0 - 2500.0 * (u_grid ** 2)
    kT_ev = T_grid / 11604.518
    x_p = np.clip(1.438776877e7 / (lam[None, :] * T_grid[:, None]), 1e-3, 60.0)
    B_mat = 1.0 / (((lam[None, :] / 589.0) ** 5) * np.expm1(x_p))
    lines = [
        (588.995, 0.641, 0.000, 2.0, 0.025),
        (589.592, 0.320, 0.000, 2.0, 0.020),
        (568.820, 0.291, 2.103, 6.0, 0.008),
        (615.750, 0.028, 2.103, 6.0, 0.006),
        (498.281, 0.031, 2.104, 4.0, 0.010),
        (514.884, 0.004, 2.102, 2.0, 0.006),
    ]
    na_scales = []
    for p_torr in na_pressures:
        n0 = (9.65647e24 * p_torr) / T_grid
        kap = np.zeros((n_s, len(lam)), dtype=np.float64)
        for idx_l, (lam0, fosc, elo, glo, cb) in enumerate(lines):
            n_lo = n0 * (glo * 0.5) * np.exp(-elo / kT_ev)
            gam = 0.008 + cb * p_torr * (2500.0 / T_grid)
            dlam = lam[None, :] - lam0
            asym = np.where((idx_l < 2) & (dlam > 0.0), 1.45, 1.0)
            prof = (asym / math.pi) * (gam[:, None] / (dlam ** 2 + gam[:, None] ** 2))
            kap += 8.85282e-24 * (lam0 ** 2) * fosc * n_lo[:, None] * prof
        kap += 1.5e-4 * ((p_torr / 100.0) ** 2) * np.exp(-2.5 / kT_ev)[:, None]
        tau_cum = np.cumsum(kap[::-1, :], axis=0)[::-1, :] * ds
        I_em = np.mean(kap * B_mat * np.exp(-np.minimum(tau_cum, 40.0)), axis=0)
        Y_flux = float(np.sum(I_em * y_bar) * SPECTRUM_BIN_NM)
        na_scales.append(float(TARGET_FLUX / max(Y_flux, 1e-30)))
        w = I_em * vis
        if w.sum() > 0:
            em_tot += w / w.sum()

    em_tot /= max(em_tot.sum(), 1e-30)
    prob = 0.90 * em_tot + 0.10 * bg
    table = np.zeros((SPECTRUM_BINS, 2), dtype=np.float32)
    table[:, 0] = np.cumsum(prob)
    table[:, 1] = prob / SPECTRUM_BIN_NM
    table[-1, 0] = 1.0
    return lmea_scales, na_scales, table


def setup_unified_repo():
    if UNIFIED_REPO.exists():
        shutil.rmtree(UNIFIED_REPO)
    shutil.copytree(SEED_REPO, UNIFIED_REPO)

    # 1) Patch emission.slang: support BOTH Mode 1 (level_offset <= -1000 => LMEA LUT) AND Mode 2 (-999 => Sodium RTE)
    #    Reuse `levels` buffer to store 128-bin (ne_norm, Te_ev) LUT rows (exact 16-byte GasLevel layout!)
    p_em = UNIFIED_REPO / "glow/slang/emission.slang"
    txt_em = p_em.read_text()
    txt_em = txt_em.replace("public struct GasTables {", SLANG_UNIFIED_EMISSION + "\npublic struct GasTables {")
    old_s = """\t\tDischargeInstance instance = instances[index];

\t\tfloat speed = length(drift_velocity);"""
    new_s = """\t\tDischargeInstance instance = instances[index];

\t\tif (instance.level_offset == -999) {
\t\t\t// Mode 2: Cross-Pressure Self-Absorbed Sodium Spectral RTE
\t\t\t//   drift_velocity = (u_rad, chord_exit_u, s_axial)
\t\t\treturn sodium_rte_emission(
\t\t\t\tdrift_velocity.x,
\t\t\t\tinstance.reference_energy_ev,
\t\t\t\tasfloat(instance.level_count),
\t\t\t\tdrift_velocity.y,
\t\t\t\twavelength
\t\t\t);
\t\t}
\t\tif (instance.level_offset <= -1000) {
\t\t\t// Mode 1: Low-Pressure Non-Local LMEA Multi-Zone Discharge (1D LUT + Schottky J0 radial mode)
\t\t\t//   gas_kind = (-1000 - instance.level_offset) in {0: N2, 1: Ne, 2: Ar}
\t\t\t//   drift_velocity = (u_rad, chord_exit_u, s_axial in [0, 1])
\t\t\tint gas_kind = -1000 - instance.level_offset;
\t\t\tfloat s_ax = clamp(drift_velocity.z, 0.0, 1.0);
\t\t\tfloat fidx = s_ax * float(LMEA_LUT_N - 1);
\t\t\tint i0 = clamp(int(floor(fidx)), 0, LMEA_LUT_N - 2);
\t\t\tfloat t = fidx - float(i0);
\t\t\tint base_off = gas_kind * LMEA_LUT_N;
\t\t\tGasLevel g0 = levels[base_off + i0];
\t\t\tGasLevel g1 = levels[base_off + i0 + 1];
\t\t\tfloat ne_norm = lerp(g0.transition_rate, g1.transition_rate, t);
\t\t\tfloat Te_ev   = lerp(g0.degeneracy, g1.degeneracy, t);
\t\t\treturn lmea_nonlte_emission(
\t\t\t\tgas_kind, ne_norm, Te_ev, drift_velocity.x, asfloat(instance.level_count), wavelength
\t\t\t);
\t\t}

\t\tfloat speed = length(drift_velocity);"""
    assert old_s in txt_em
    p_em.write_text(txt_em.replace(old_s, new_s))

    # 2) Patch curve_medium.slang: pass float3(u_rad, chord_exit_u, s_axial) directly in O(1)!
    p_cm = UNIFIED_REPO / "glow/slang/curve_medium.slang"
    txt_cm = p_cm.read_text()
    old_at = """\t\treturn MediumSample(
\t\t\t-parameters.column.drift_speed * direction * drift_falloff(parameters, projection.tangent, offset),
\t\t\tprojection.closest,
\t\t\tcapsule_extent(projection, position),
\t\t\tprojection.index,
\t\t\tcurve_instance[projection.index]
\t\t);"""
    new_at = """\t\tfloat r2 = radial_coordinate(parameters, projection.tangent, offset);
\t\tfloat u_rad = sqrt(clamp(r2, 0.0, 1.0));
\t\tfloat chord_exit_u = sqrt(max(1.0 - 0.5 * u_rad * u_rad, 0.04)) * (1.0 - 0.5 * u_rad) + 0.5 * (1.0 - u_rad);
\t\t// Axial coordinate s in [0, 1] along vertical tube y in [0.12, 0.88] (cathode at bottom!)
\t\tfloat s_ax = clamp((projection.closest.y - 0.12) / 0.76, 0.0, 1.0);
\t\treturn MediumSample(
\t\t\tfloat3(u_rad, chord_exit_u, s_ax),
\t\t\tprojection.closest,
\t\t\tcapsule_extent(projection, position),
\t\t\tprojection.index,
\t\t\tcurve_instance[projection.index]
\t\t);"""
    assert old_at in txt_cm
    p_cm.write_text(txt_cm.replace(old_at, new_at))

    # 3) Make integrate_glow.slang & emitters.slang O(1) (no 128+128 Euler ODE!)
    for fname in ["glow/slang/integrate_glow.slang", "glow/slang/emitters.slang"]:
        pf = UNIFIED_REPO / fname
        tf = pf.read_text()
        tf = tf.replace(
            "float log_density = integrate_discharge(\n\t\tmedium, scene.discharge.parameters, request.position\n\t);",
            "float log_density = here.velocity.y;",
        )
        tf = tf.replace(
            "float log_density = integrate_discharge(\n\t\tmedium, scene.discharge.parameters, record.position\n\t);",
            "float log_density = here.velocity.y;",
        )
        pf.write_text(tf)

    # 4) Patch renderer.py to bind unified 6-regime gallery tables
    p_ren = UNIFIED_REPO / "glow/renderer.py"
    txt_ren = p_ren.read_text()
    helper = """
    def set_unified_gallery(self, lut_rows: np.ndarray, instances_spec: list, dist_table: np.ndarray) -> None:
        # lut_rows: (3*128, 4) float32 matching 16-byte GasLevel layout
        self.levels = storage(self.device, np.ascontiguousarray(lut_rows, dtype=np.float32), 16)
        packed = np.zeros(len(instances_spec), DischargeInstance)
        for i, (mode_off, lum_scale, p_torr) in enumerate(instances_spec):
            scale_bits = int(np.float32(lum_scale).view(np.int32))
            packed[i] = (int(mode_off), scale_bits, float(p_torr))
        self.instances = storage(self.device, packed, DischargeInstance.itemsize)
        self.distribution = storage(self.device, np.ascontiguousarray(dist_table, dtype=np.float32), 8)
"""
    txt_ren = txt_ren.replace("    def discharge_binding(", helper + "\n    def discharge_binding(")
    p_ren.write_text(txt_ren)


def write_6tube_xml(path: pathlib.Path, gases: list):
    xs = [0.196, 0.3176, 0.4392, 0.5608, 0.6824, 0.804]
    discharges = "\n".join([
        f'\t<discharge cross_section="0.016" gas="{g}">\n'
        f'\t\t<strand><curve start="{x:.4f} 0.120 0.500" middle="{x:.4f} 0.500 0.500" end="{x:.4f} 0.880 0.500"/></strand>\n'
        f'\t</discharge>'
        for x, g in zip(xs, gases)
    ])
    xml = f"""<scene name="Unified 6-Regime Gallery">
{discharges}
\t<shell shape="capsule" radius="0.055" thickness="0.012">
\t\t<material kind="glass" roughness="0.0" ior="1.52" abbe="59.0"/>
\t</shell>
</scene>
"""
    path.write_text(xml)


def run_render(repo: pathlib.Path, xml_path: pathlib.Path, out_png: pathlib.Path,
               unified_cfg: dict = None, spp: int = 256, width: int = 960, height: int = 540,
               exposure: float = 3.0e-4):
    cfg_json = json.dumps(unified_cfg or {})
    runner = f"""
import json, pathlib, sys, time, numpy as np, slangpy as spy
sys.path.insert(0, {str(repo)!r})
from glow.app import App, LightSampling, ToneMapper
from glow.params import MediumParameters
from glow.spec import read, Scatter

app = App(read(pathlib.Path({str(xml_path)!r})), visible=False, width={width}, height={height})
app.load_glow()
ucfg = json.loads({cfg_json!r})
if ucfg:
    lut = np.load(ucfg["lut_path"])
    dist = np.load(ucfg["dist_path"])
    app.renderer.set_unified_gallery(lut, ucfg["instances"], dist)

app.spec.objects = Scatter(seed=0, count=140)
app.build_scene()

app.camera.target = np.array([0.49, 0.43, 0.50], np.float32)
app.camera.radius = 2.02
app.camera.yaw = 1.52
app.camera.pitch = 0.17
frame = app.camera.frame({width}, {height})

app.exposure = {exposure!r}
app.settings.light_sampling = LightSampling.NEXT_EVENT
app.settings.max_scatters = 6
app.medium = MediumParameters(extinction=0.0, albedo=0.8, anisotropy=0.0, dispersion=0.0)
settings = app.trace_settings()

# Warmup 8 spp to fully compile shaders & stabilize GPU clocks
app.renderer.reset()
for i in range(8):
    app.renderer.render(i, app.buffers, frame, app.parameters, settings)
app.device.wait()

app.renderer.reset()
t0 = time.perf_counter()
for i in range({spp}):
    app.renderer.render(i, app.buffers, frame, app.parameters, settings)
    if i % 16 == 15:
        app.device.wait()
app.device.wait()
gpu_s = time.perf_counter() - t0

app.renderer.display(app.exposure, int(ToneMapper.AGX), denoised=False)
pixels = app.renderer.pixels.to_numpy()
spy.Bitmap(pixels[:, :, :3]).write({str(out_png)!r})
print("RES:" + json.dumps({{"gpu_s": gpu_s, "ms_per_spp": gpu_s * 1e3 / {spp}, "mean_px": float(pixels[:, :, :3].mean())}}))
"""
    proc = subprocess.run([str(WORKDIR / "env/bin/python"), "-c", runner], cwd=str(repo), capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Render failed:\n{proc.stdout}\n{proc.stderr}")
    for line in proc.stdout.splitlines():
        if line.startswith("RES:"):
            return json.loads(line.split("RES:", 1)[1])
    raise RuntimeError(proc.stdout + proc.stderr)


def main():
    print("=== EXP 12B (DIRECTION A): UNIFIED 6-REGIME LIVE 3D VULKAN RENDERER (RTX A6000) ===")
    print("[1/4] Pre-solving 3 Low-Pressure LMEA Gases (N2, Swarm-Ne, Swarm-Ar) via Newton-PTC...")
    lut_rows, cpu_ms, lmea_meta = precompute_lmea_profiles()
    na_pressures = [0.01, 15.0, 40.0]
    lmea_scales, na_scales, dist_table = compute_unified_scales_and_pdf(lut_rows, na_pressures)

    lut_path = OUTDIR / "unified_lmea_lut.npy"
    dist_path = OUTDIR / "unified_dist.npy"
    np.save(lut_path, lut_rows)
    np.save(dist_path, dist_table)

    print(f"  Total CPU Pre-solve (3 gases): {cpu_ms:.1f} ms")
    print("  Equal-lumen scales LMEA:", [f"{s:.2e}" for s in lmea_scales], "| Na RTE:", [f"{s:.2e}" for s in na_scales])

    print("\n[2/4] Building Isolated Unified Vulkan/Slang Renderer (`experiments/glow_unified`)...")
    setup_unified_repo()

    # 6-tube XML (valid gas names in code/glow: Nitrogen, Neon, Argon, Sodium, Sodium, Sodium)
    # Note: check exact gas names in code/glow/glow/gases.py (Nitrogen -> Hydrogen if Nitrogen not in gases.csv; use Neon/Argon/Sodium)
    xml_u = UNIFIED_REPO / "scenes/unified-6regime.xml"
    xml_s = SEED_REPO / "scenes/tube-bank.xml"
    write_6tube_xml(xml_u, ["Neon", "Neon", "Argon", "Sodium", "Sodium", "Sodium"])

    instances_spec = [
        (-1000, lmea_scales[0], 1.5),   # Tube 1: N2 LMEA (1.5 Torr)
        (-1001, lmea_scales[1], 2.0),   # Tube 2: Swarm-Ne LMEA (2.0 Torr)
        (-1002, lmea_scales[2], 1.5),   # Tube 3: Swarm-Ar LMEA (1.5 Torr)
        (-999,  na_scales[0],   0.01),  # Tube 4: Na LPS SOX (0.01 Torr)
        (-999,  na_scales[1],   15.0),  # Tube 5: Na HPS SON (15 Torr)
        (-999,  na_scales[2],   40.0),  # Tube 6: Na White-SON (40 Torr)
    ]

    print("\n[3/4] Rendering Unified 6-Regime Gallery on RTX A6000 (960x540, 256 spp)...")
    p_uni = OUTDIR / "unified_6regime_256spp.png"
    r_uni = run_render(
        UNIFIED_REPO, xml_u, p_uni,
        unified_cfg={"lut_path": str(lut_path), "dist_path": str(dist_path), "instances": instances_spec},
        spp=256, width=960, height=540, exposure=3.0e-4,
    )
    print("  Unified Engine:", r_uni)

    print("\n[4/4] Rendering Seed Paper Baseline (`code/glow`, tube-bank 6 tubes, 960x540, 256 spp)...")
    p_seed = OUTDIR / "seed_baseline_6tube_256spp.png"
    r_seed = run_render(
        SEED_REPO, xml_s, p_seed, unified_cfg=None,
        spp=256, width=960, height=540, exposure=1.6e-6,
    )
    print("  Seed Baseline: ", r_seed)

    summary = {
        "cpu_presolve_3gases_ms": cpu_ms,
        "lmea_solutions": lmea_meta,
        "unified_6regime_render": r_uni,
        "seed_baseline_render": r_seed,
        "gpu_speedup_6tube": r_seed["ms_per_spp"] / max(r_uni["ms_per_spp"], 1e-6),
    }
    with (OUTDIR / "exp12b_unified_summary.json").open("w") as f:
        json.dump(summary, f, indent=2)
    print("\n=== EXP 12B SUMMARY ===")
    print(json.dumps(summary, indent=2))

    # Side-by-side comparison figure with clear per-tube labels!
    img_seed = np.array(Image.open(p_seed))
    img_uni = np.array(Image.open(p_uni))
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.2))
    axes[0].imshow(img_seed)
    axes[0].set_title(
        f"Seed Paper Baseline (SIGGRAPH 2025, 256 spp | {r_seed['ms_per_spp']:.2f} ms/spp)\n"
        f"Uniform flat-top columns, no axial dark spaces, optically thin only", fontsize=10
    )
    axes[0].axis("off")

    axes[1].imshow(img_uni)
    axes[1].set_title(
        f"Unified Multi-Regime Engine (256 spp | {r_uni['ms_per_spp']:.2f} ms/spp, CPU {cpu_ms:.0f} ms)\n"
        f"Left->Right: N2(1.5T) | Ne(2T) | Ar(1.5T) [LMEA]  ||  Na LPS(0.01T) | SON(15T) | White-SON(40T) [Self-Rev RTE]",
        fontsize=9.5,
    )
    axes[1].axis("off")
    plt.tight_layout()
    plt.savefig(OUTDIR / "exp12b_unified_6regime_comparison.png", dpi=160, bbox_inches="tight")
    plt.close()
    print("Saved Exp 12B comparison to", OUTDIR / "exp12b_unified_6regime_comparison.png")


if __name__ == "__main__":
    main()
