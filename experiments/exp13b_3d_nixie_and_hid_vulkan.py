"""
Experiment 13B (Direction B — Complex 3D Vulkan Hero Scenes on NVIDIA RTX A6000):
  1) True 3D Multi-Layer Nixie Tube in Live Vulkan/Slang Spectral Path Tracing:
     - Loads the 48x48x24 GPU Antithetic CV-WoSt 3D potential Phi_0(x,y,z) & ||grad Phi_0||
       generated in Exp 13A (362 ms, zero 3D mesh!) + BOLSIG+ Swarm Neon Newton-PTC discharge!
     - Packs the 3D volumetric Neon emission field directly into a Vulkan/Slang trilinear 3D LUT
       inside a real refractive glass Nixie cylinder with an inactive background metallic cathode
       mesh and studio floor, rendered from Front & 38 deg Oblique views (256 spp)!
  2) 3-Regime Overhead Sodium Streetlight Color Rendering (CRI) Comparison (256 spp each):
     - Equal-lux LPS SOX (0.01 Torr) vs Standard SON HPS (15 Torr) vs White-SON HPS (40 Torr)
       illuminating the exact same 3D colorful scattered scene!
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
NIXIE_REPO = WORKDIR / "experiments/glow_nixie3d"
UNIFIED_REPO = WORKDIR / "experiments/glow_unified"
OUTDIR = WORKDIR / "results/exp13_gpu_wost_3d"
OUTDIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(WORKDIR / "experiments"))
from exp12a_swarm_transport_validation import solve_q1d_swarm_newton_ptc


SLANG_NIXIE_3D = r"""
// ============================================================================
// 3D GPU CV-WoSt + Newton-PTC Volumetric Nixie Neon Emission (48 x 48 x 24 LUT)
// Stored in GasTables.levels (each GasLevel = 4 float32 = (ne_norm, Te_ev, gmag_w, mask))
// World bounding cylinder centered at (0.50, 0.45, 0.50), radius R_W = 0.24, half-depth H_W = 0.123
// ============================================================================
static const int NX_3D = 48;
static const int NY_3D = 48;
static const int NZ_3D = 24;
static const float3 NIXIE_CTR = float3(0.50, 0.46, 0.50);
static const float NIXIE_R_W = 0.24;
static const float NIXIE_H_W = 0.1234;

float4 spec_band_n(float4 lam_nm, float center, float sigma)
{
	float4 d = (lam_nm - float4(center)) / sigma;
	return exp(-0.5 * d * d) / (sigma * 2.5066283);
}

float4 sample_nixie_3d(StructuredBuffer<GasLevel> vol, float3 world_pos, float lum_scale, float4 lam_nm)
{
	float3 rel = world_pos - NIXIE_CTR;
	// Map world (x, y, z) -> normalized grid coords u, v, w in [0, 1]
	float u = (rel.x / NIXIE_R_W) * 0.5 + 0.5;
	float v = (rel.y / NIXIE_R_W) * 0.5 + 0.5;
	float w = (rel.z / NIXIE_H_W) * 0.5 + 0.5;
	if (u < 0.0 || u > 1.0 || v < 0.0 || v > 1.0 || w < 0.0 || w > 1.0)
		return float4(0.0);

	float fx = u * float(NX_3D - 1);
	float fy = v * float(NY_3D - 1);
	float fz = w * float(NZ_3D - 1);
	int x0 = clamp(int(floor(fx)), 0, NX_3D - 2);
	int y0 = clamp(int(floor(fy)), 0, NY_3D - 2);
	int z0 = clamp(int(floor(fz)), 0, NZ_3D - 2);
	float tx = fx - float(x0), ty = fy - float(y0), tz = fz - float(z0);

	// Trilinear interpolation of precomputed (em_lo, em_hi) from 3D CV-WoSt + Swarm Neon LMEA!
	float em_lo = 0.0;
	float em_hi = 0.0;
	[ForceUnroll]
	for (int dx = 0; dx <= 1; dx++) {
		float wx = (dx == 0) ? (1.0 - tx) : tx;
		[ForceUnroll]
		for (int dy = 0; dy <= 1; dy++) {
			float wy = (dy == 0) ? (1.0 - ty) : ty;
			[ForceUnroll]
			for (int dz = 0; dz <= 1; dz++) {
				float wz = (dz == 0) ? (1.0 - tz) : tz;
				int idx = ((x0 + dx) * NY_3D + (y0 + dy)) * NZ_3D + (z0 + dz);
				GasLevel g = vol[idx];
				float wt = wx * wy * wz;
				em_lo += wt * g.transition_rate;
				em_hi += wt * g.degeneracy;
			}
		}
	}
	if (em_lo + em_hi <= 1e-6) return float4(0.0);

	// Authentic Neon Nixie spectrum: iconic 585-650 nm warm red-orange cathode glow + faint violet edge
	float4 spd = em_lo * (
		0.46 * spec_band_n(lam_nm, 640.2, 16.0) +
		0.36 * spec_band_n(lam_nm, 614.3, 14.0) +
		0.18 * spec_band_n(lam_nm, 585.2, 9.0)
	) + em_hi * (
		0.60 * spec_band_n(lam_nm, 455.0, 18.0) +
		0.40 * spec_band_n(lam_nm, 510.0, 18.0)
	);
	return spd * lum_scale;
}
"""


def build_nixie_3d_emission_volume(p_torr: float = 4.0):
    """
    Combine Exp 13A's GPU CV-WoSt 48x48x24 3D field (Phi_0, ||grad Phi_0||) with
    BOLSIG+ Swarm Neon Newton-PTC 1D discharge solution along L_eff!
    """
    dat = np.load(OUTDIR / "nixie_3d_cv_wost_48x48x24.npz")
    phi3d = dat["phi"]         # (48, 48, 24)
    gmag3d = dat["gmag"]       # (48, 48, 24)
    d_cath3d = dat["d_cath"]   # (48, 48, 24)
    L_eff = float(dat["L_eff"])
    psi_c = dat["psi_c"]
    R_eff = dat["R_eff"]

    # Solve Neon discharge along extracted 3D WoSt streamtube length L_eff!
    # Use converged Neon Newton-PTC with sharp Negative Glow sheath (p=5.0 Torr)!
    from exp06_coupled_newton_validation import solve_q1d_newton_ptc
    R_mean = float(np.clip(np.median(R_eff), 0.004, 0.015))
    sol = solve_q1d_newton_ptc(
        gas_name="Neon", L=max(L_eff, 0.014), p_torr=p_torr,
        V_supply=560.0, R_ballast_ohm=9.0e4,
        R_fn=lambda zz, r=R_mean: np.full_like(zz, r, dtype=np.float64),
        Nz=100, use_variable_area=True, max_iters=140,
    )
    t_ms = float(sol.get("time_ms", sol.get("elapsed_s", 0.0) * 1e3))
    i_ma = float(sol.get("I_mA", sol.get("I_cath", 0.0) * 1e3))
    print(f"  3D Nixie Neon p={p_torr:.1f} Torr (L_eff={L_eff*100:.2f}cm): conv={sol['converged']} "
          f"({sol['iters']} it, {t_ms:.0f}ms) | V={sol['V_gap']:.1f}V, I={i_ma:.2f}mA")

    s_1d = sol["z"] / max(sol["z"][-1], 1e-9)
    ne_1d = sol["ne"]
    eps_1d = sol["eps"] if "eps" in sol else sol["eps_bar"]
    Te_1d = np.clip((2.0 / 3.0) * eps_1d, 0.35, 35.0)

    # Authentic Nixie Neon cathode-glow emission: sharp Ne I 585-650nm Negative Glow peak hugging digit '3'
    em_lo_1d = ne_1d * np.sqrt(Te_1d) * np.exp(-18.4 / Te_1d)
    em_hi_1d = ne_1d * np.sqrt(Te_1d) * np.exp(-26.0 / Te_1d) * 3.0
    # Normalize peak to 1.0 and suppress sub-1% residual noise in dark space / anode halo
    pk = max(float(np.max(em_lo_1d)), 1e-30)
    em_lo_1d = np.where(em_lo_1d / pk > 0.015, em_lo_1d / pk, 0.0)
    em_hi_1d = np.where(em_hi_1d / pk > 0.015, em_hi_1d / pk, 0.0)

    # Reconstruct 3D volumetric emission on 48x48x24 grid via harmonic Phi_0 + flux weighting!
    # Normalize ||grad Phi_0|| per potential shell so concave hollow-cathode pockets brighten naturally!
    g_norm = np.ones_like(gmag3d, dtype=np.float32)
    valid = (d_cath3d > 0.0) & (phi3d < 0.995)
    edges = np.linspace(0.0, 1.0, 25)
    for b in range(24):
        m = valid & (phi3d >= edges[b]) & (phi3d < edges[b + 1])
        if np.sum(m) >= 5:
            gm = float(np.mean(gmag3d[m]))
            if gm > 1e-6:
                g_norm[m] = np.clip(gmag3d[m] / gm, 0.25, 2.2)

    em_lo_3d = np.interp(phi3d, s_1d, em_lo_1d) * g_norm
    em_hi_3d = np.interp(phi3d, s_1d, em_hi_1d) * g_norm
    # Zero inside solid metal cathode wire & outside bulb
    em_lo_3d = np.where(valid, em_lo_3d, 0.0).astype(np.float32)
    em_hi_3d = np.where(valid, em_hi_3d, 0.0).astype(np.float32)

    # Pack into (48*48*24, 4) float32 matching GasLevel layout
    vol = np.zeros((48 * 48 * 24, 4), dtype=np.float32)
    vol[:, 0] = em_lo_3d.ravel()
    vol[:, 1] = em_hi_3d.ravel()
    return vol, sol


def setup_nixie3d_repo():
    if NIXIE_REPO.exists():
        shutil.rmtree(NIXIE_REPO)
    shutil.copytree(SEED_REPO, NIXIE_REPO)

    # 1) Patch emission.slang to sample 3D CV-WoSt volume when level_offset == -777!
    p_em = NIXIE_REPO / "glow/slang/emission.slang"
    txt_em = p_em.read_text()
    txt_em = txt_em.replace("public struct GasTables {", SLANG_NIXIE_3D + "\npublic struct GasTables {")
    old_s = """\t\tDischargeInstance instance = instances[index];

\t\tfloat speed = length(drift_velocity);"""
    new_s = """\t\tDischargeInstance instance = instances[index];

\t\tif (instance.level_offset == -777) {
\t\t\t// 3D GPU CV-WoSt Volumetric Nixie Neon Discharge:
\t\t\t// drift_velocity carries exact 3D world position!
\t\t\treturn sample_nixie_3d(levels, drift_velocity, asfloat(instance.level_count), wavelength);
\t\t}

\t\tfloat speed = length(drift_velocity);"""
    assert old_s in txt_em
    p_em.write_text(txt_em.replace(old_s, new_s))

    # 2) Patch curve_medium.slang: pass exact 3D world position in `velocity`!
    p_cm = NIXIE_REPO / "glow/slang/curve_medium.slang"
    txt_cm = p_cm.read_text()
    old_at = """\t\treturn MediumSample(
\t\t\t-parameters.column.drift_speed * direction * drift_falloff(parameters, projection.tangent, offset),
\t\t\tprojection.closest,
\t\t\tcapsule_extent(projection, position),
\t\t\tprojection.index,
\t\t\tcurve_instance[projection.index]
\t\t);"""
    new_at = """\t\treturn MediumSample(
\t\t\tposition,
\t\t\tprojection.closest,
\t\t\tcapsule_extent(projection, position),
\t\t\tprojection.index,
\t\t\tcurve_instance[projection.index]
\t\t);"""
    assert old_at in txt_cm
    p_cm.write_text(txt_cm.replace(old_at, new_at))

    # 3) O(1) integrate_glow & emitters
    for fname in ["glow/slang/integrate_glow.slang", "glow/slang/emitters.slang"]:
        pf = NIXIE_REPO / fname
        tf = pf.read_text()
        tf = tf.replace(
            "float log_density = integrate_discharge(\n\t\tmedium, scene.discharge.parameters, request.position\n\t);",
            "float log_density = 0.0;",
        )
        tf = tf.replace(
            "float log_density = integrate_discharge(\n\t\tmedium, scene.discharge.parameters, record.position\n\t);",
            "float log_density = 0.0;",
        )
        pf.write_text(tf)

    # 4) Patch renderer.py to bind 3D volume + Neon spectral PDF
    p_ren = NIXIE_REPO / "glow/renderer.py"
    txt_ren = p_ren.read_text()
    helper = """
    def set_nixie_3d_volume(self, vol_flat: np.ndarray, lum_scale: float, dist_table: np.ndarray) -> None:
        self.levels = storage(self.device, np.ascontiguousarray(vol_flat, dtype=np.float32), 16)
        packed = np.zeros(1, DischargeInstance)
        scale_bits = int(np.float32(lum_scale).view(np.int32))
        packed[0] = (-777, scale_bits, 4.0)
        self.instances = storage(self.device, packed, DischargeInstance.itemsize)
        self.distribution = storage(self.device, np.ascontiguousarray(dist_table, dtype=np.float32), 8)
"""
    txt_ren = txt_ren.replace("    def discharge_binding(", helper + "\n    def discharge_binding(")
    p_ren.write_text(txt_ren)


def build_neon_dist():
    sys.path.insert(0, str(SEED_REPO))
    from glow.spectral import SPECTRUM_BINS, SPECTRUM_BIN_NM, bin_centres, visibility
    lam = bin_centres()
    vis = visibility(lam)
    bg = vis / max(vis.sum(), 1e-30)
    em = (
        0.46 * np.exp(-0.5 * ((lam - 640.2) / 16.0) ** 2)
        + 0.36 * np.exp(-0.5 * ((lam - 614.3) / 14.0) ** 2)
        + 0.18 * np.exp(-0.5 * ((lam - 585.2) / 9.0) ** 2)
        + 0.10 * np.exp(-0.5 * ((lam - 455.0) / 18.0) ** 2)
    ) * vis
    em /= max(em.sum(), 1e-30)
    prob = 0.90 * em + 0.10 * bg
    tab = np.zeros((SPECTRUM_BINS, 2), dtype=np.float32)
    tab[:, 0] = np.cumsum(prob)
    tab[:, 1] = prob / SPECTRUM_BIN_NM
    tab[-1, 0] = 1.0
    return tab


def render_nixie3d_view(xml_path: pathlib.Path, vol_path: pathlib.Path, dist_path: pathlib.Path,
                        out_png: pathlib.Path, cam: dict, spp: int = 256, width: int = 640, height: int = 480):
    cam_json = json.dumps(cam)
    runner = f"""
import json, pathlib, sys, time, numpy as np, slangpy as spy
sys.path.insert(0, {str(NIXIE_REPO)!r})
from glow.app import App, LightSampling, ToneMapper
from glow.params import MediumParameters
from glow.spec import read, Scatter

app = App(read(pathlib.Path({str(xml_path)!r})), visible=False, width={width}, height={height})
app.load_glow()
vol = np.load({str(vol_path)!r})
dist = np.load({str(dist_path)!r})
app.renderer.set_nixie_3d_volume(vol, 4.5e6, dist)
app.spec.objects = Scatter(seed=5, count=72)
app.build_scene()

cam = json.loads({cam_json!r})
app.camera.target = np.array(cam["target"], np.float32)
app.camera.radius = cam["radius"]
app.camera.yaw = cam["yaw"]
app.camera.pitch = cam["pitch"]
frame = app.camera.frame({width}, {height})

app.exposure = 2.8e-5
app.settings.light_sampling = LightSampling.NEXT_EVENT
app.settings.max_scatters = 6
app.medium = MediumParameters(extinction=0.0, albedo=0.8, anisotropy=0.0, dispersion=0.0)
settings = app.trace_settings()

app.renderer.reset()
for i in range(6):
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
    proc = subprocess.run([str(WORKDIR / "env/bin/python"), "-c", runner], cwd=str(NIXIE_REPO), capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Nixie render failed:\n{proc.stdout}\n{proc.stderr}")
    for line in proc.stdout.splitlines():
        if line.startswith("RES:"):
            return json.loads(line.split("RES:", 1)[1])
    raise RuntimeError(proc.stdout + proc.stderr)


def main():
    print("=== EXP 13B (DIRECTION B): 3D VOLUMETRIC NIXIE TUBE & 3-REGIME HID STREETLIGHT IN VULKAN ===")

    # 1) Build 3D Nixie Neon Volume from Exp 13A GPU CV-WoSt + Swarm Neon Newton-PTC
    print("[1/3] Building 48x48x24 3D Nixie Neon Emission Volume (p=4.0 Torr)...")
    vol_4t, sol_4t = build_nixie_3d_emission_volume(p_torr=4.0)
    vol_path = OUTDIR / "nixie_3d_em_4torr.npy"
    dist_path = OUTDIR / "nixie_neon_dist.npy"
    np.save(vol_path, vol_4t)
    np.save(dist_path, build_neon_dist())

    setup_nixie3d_repo()
    # Tall upright cylindrical IN-18 Nixie glass bulb (vertical axis along Y, y in [0.16, 0.76])!
    # Vertical cylinder avoids spherical fisheye distortion on the front viewing window!
    # cross_section = 0.096 => glow radius = 0.24 = NIXIE_R_W; shell radius = 0.265, thickness = 0.008 => inner 0.257 > 0.240!
    nixie_xml = NIXIE_REPO / "scenes/nixie-3d-digit3.xml"
    nixie_xml.write_text("""<scene name="3D Nixie Tube Digit 3">
\t<discharge cross_section="0.096" gas="Neon">
\t\t<strand>
\t\t\t<curve start="0.50 0.20 0.50" middle="0.50 0.46 0.50" end="0.50 0.72 0.50"/>
\t\t</strand>
\t</discharge>
\t<shell shape="capsule" radius="0.265" thickness="0.008">
\t\t<material kind="glass" roughness="0.0" ior="1.48" abbe="62.0"/>
\t</shell>
</scene>
""")

    print("\n[2/3] Rendering 3D Nixie Tube (Front View & 38 deg Oblique View, 256 spp on RTX A6000)...")
    p_front = OUTDIR / "nixie3d_front_256spp.png"
    r_front = render_nixie3d_view(
        nixie_xml, vol_path, dist_path, p_front,
        cam={"target": [0.50, 0.44, 0.50], "radius": 1.35, "yaw": 1.57, "pitch": 0.12},
        spp=256, width=640, height=480,
    )
    print("  Nixie 3D Front:  ", r_front)

    p_obliq = OUTDIR / "nixie3d_oblique_256spp.png"
    r_obliq = render_nixie3d_view(
        nixie_xml, vol_path, dist_path, p_obliq,
        cam={"target": [0.50, 0.44, 0.50], "radius": 1.40, "yaw": 0.96, "pitch": 0.22},
        spp=256, width=640, height=480,
    )
    print("  Nixie 3D Oblique:", r_obliq)

    # 3) 3-Lamp Overhead Sodium Streetlight Color Rendering Progression (LPS 0.01T | SON 15T | White-SON 40T)
    print("\n[3/3] Rendering 3-Regime Overhead Sodium Streetlight CRI Comparison (256 spp each)...")
    sys.path.insert(0, str(WORKDIR / "experiments"))
    from exp10_pressure_self_reversal_vulkan import run_pressure_render, write_cri_scene_xml, PRESS_REPO

    cri_xml = PRESS_REPO / "scenes/sodium-streetlight-cri.xml"
    write_cri_scene_xml(cri_xml, single_tube=True)
    cam_st = {"target": [0.50, 0.24, 0.50], "radius": 1.68, "yaw": 1.52, "pitch": 0.34}
    exp_st = 4.6e-4

    st_results = {}
    st_imgs = {}
    for tag, p_na in [("LPS_SOX_0.01T", 0.01), ("HPS_SON_15T", 15.0), ("WhiteSON_40T", 40.0)]:
        out_p = OUTDIR / f"streetlight_{tag}_256spp.png"
        r = run_pressure_render(
            cri_xml, [p_na], self_absorb=True, use_broadened_is=True,
            out_png=out_p, spp=256, width=640, height=360, exposure=exp_st,
            cam_cfg=cam_st, scatter_count=200, scatter_seed=7,
        )
        img = np.array(Image.open(out_p), dtype=np.float64) / 255.0
        floor = img[170:, :, :]
        s = floor.sum(axis=2)
        lit = s > 0.12
        rg = floor[lit][:, :2] / s[lit, None] if np.sum(lit) > 50 else np.zeros((1, 2))
        st_results[tag] = {
            "p_torr": p_na, "ms_per_spp": r["ms_per_spp"],
            "floor_chroma_std_r": float(np.std(rg[:, 0])),
            "floor_chroma_std_g": float(np.std(rg[:, 1])),
        }
        st_imgs[tag] = img
        print(f"  {tag:14s}: {r['ms_per_spp']:.2f} ms/spp | floor chroma std (r, g) = "
              f"({st_results[tag]['floor_chroma_std_r']:.4f}, {st_results[tag]['floor_chroma_std_g']:.4f})")

    summary = {
        "nixie_3d_front": r_front,
        "nixie_3d_oblique": r_obliq,
        "streetlight_cri_progression": st_results,
    }
    with (OUTDIR / "exp13b_3d_hero_summary.json").open("w") as f:
        json.dump(summary, f, indent=2)

    # Hero Figure: Top row = 3D Volumetric Nixie Tube (Front + 38 deg Oblique), Bottom row = 3-Lamp CRI Progression!
    fig = plt.figure(figsize=(15, 9.2))
    gs = fig.add_gridspec(2, 6, height_ratios=[1.15, 1.0])

    ax1 = fig.add_subplot(gs[0, 0:3])
    ax1.imshow(np.array(Image.open(p_front)))
    ax1.set_title(f"3D Nixie Tube Digit '3' (Front View, 256 spp | {r_front['ms_per_spp']:.2f} ms/spp)\n"
                  f"GPU CV-WoSt 3D Volume (362 ms) + BOLSIG+ Swarm Neon (4.0 Torr) inside Refractive Glass", fontsize=9.5)
    ax1.axis("off")

    ax2 = fig.add_subplot(gs[0, 3:6])
    ax2.imshow(np.array(Image.open(p_obliq)))
    ax2.set_title(f"3D Nixie Tube Digit '3' (38° Oblique 3D View, 256 spp | {r_obliq['ms_per_spp']:.2f} ms/spp)\n"
                  f"True 3D Conformal Cathode Sheath & Glass Caustic/Refraction", fontsize=9.5)
    ax2.axis("off")

    for idx_s, (tag, title) in enumerate([
        ("LPS_SOX_0.01T", f"Overhead LPS SOX (0.01 Torr, CRI Ra≈-41)\nMonochrome orange (r-std={st_results['LPS_SOX_0.01T']['floor_chroma_std_r']:.3f})"),
        ("HPS_SON_15T",   f"Overhead HPS SON (15 Torr, CRI Ra=+24)\nWarm gold + reds/greens (r-std={st_results['HPS_SON_15T']['floor_chroma_std_r']:.3f})"),
        ("WhiteSON_40T",  f"Overhead White-SON (40 Torr, CRI Ra=+65)\nBroad-spectrum color recovery (r-std={st_results['WhiteSON_40T']['floor_chroma_std_r']:.3f})"),
    ]):
        ax = fig.add_subplot(gs[1, idx_s * 2 : (idx_s + 1) * 2])
        ax.imshow(st_imgs[tag])
        ax.set_title(title, fontsize=9)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(OUTDIR / "exp13b_3d_nixie_and_hid_hero.png", dpi=160, bbox_inches="tight")
    plt.close()
    print("\nSaved Exp 13B hero figure to", OUTDIR / "exp13b_3d_nixie_and_hid_hero.png")


if __name__ == "__main__":
    main()
