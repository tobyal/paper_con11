"""
Exp 09b: Direct Hypothesis Test from Exp 09!
In Exp 09, uncoupled parallel streamtubes (K=10) captured the protruding-tip dark wake
and wall dimming, but suffered inter-tube current filamentation streaks (17.3 dB vs K=1 19.8 dB)
because neighboring tubes had ZERO transverse coupling!

Here we test adding exact transverse coupling (transverse potential + ambipolar diffusion
+ thermal conduction between adjacent conformal streamtubes k <-> k+1) on K=8 conformal
streamtubes (only 8x48 = 384 cells vs 1283 Cartesian cells!), comparing directly against
the exact same 2D Cartesian reference from Exp 09!
"""
import json, math, time, sys
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.interpolate import RegularGridInterpolator
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/mnt/sda/ubuntu/lkx/papers/paper_con11/experiments")
from exp06_coupled_newton_validation import bernoulli, GAS_DB, E_eq_from_eps, compute_spectral_rgb, E_CHARGE, EPS0
from exp09_2d_cartesian_multistreamtube import (
    build_cartesian_domain, solve_2d_cartesian_reference, solve_multistreamtube_bundle, tonemap
)

WORKDIR = Path("/mnt/sda/ubuntu/lkx/papers/paper_con11")
OUTDIR = WORKDIR / "results/exp09_multistreamtube"


def solve_coupled_conformal_streamtubes(
    X, Y, dx, dy, is_cath, is_fluid, phi0, psi_s,
    gas_name="Nitrogen", p_torr=1.0, V_supply=820.0, R_ballast_ohm=1.2e5,
    depth_z=0.02, K_tubes=8, Ns=48,
):
    t0 = time.perf_counter()
    g = GAS_DB[gas_name]
    gx, gy = np.gradient(phi0, dx, dy)
    gmag = np.sqrt(gx ** 2 + gy ** 2)

    fi, fj = np.where(is_fluid)
    p_f = phi0[fi, fj]
    s_f = psi_s[fi, fj]
    g_f = np.maximum(gmag[fi, fj], 1.0)
    cell_vol = dx * dy * depth_z

    psi_edges = np.linspace(0.0, 1.0, K_tubes + 1)
    psi_centers = 0.5 * (psi_edges[:-1] + psi_edges[1:])
    phi_edges = np.linspace(0.0, 1.0, Ns + 1)
    phi_c = 0.5 * (phi_edges[:-1] + phi_edges[1:])
    dphi = 1.0 / Ns

    ds_tubes = np.zeros((K_tubes, Ns))
    A_tubes = np.zeros((K_tubes, Ns))
    for k in range(K_tubes):
        in_k = (s_f >= psi_edges[k]) & (s_f <= psi_edges[k + 1])
        pk, gk = p_f[in_k], g_f[in_k]
        W_mat = np.exp(-0.5 * ((pk[:, None] - phi_c[None, :]) / (1.6 * dphi)) ** 2)
        g_bin = (W_mat.T @ gk) / np.maximum(W_mat.sum(axis=0), 1e-12)
        V_tube_k = float(np.sum(in_k)) * cell_vol
        raw_vol = W_mat.sum(axis=0)
        vol_bin = raw_vol * (V_tube_k / max(float(raw_vol.sum()), 1e-12))
        ds_k = dphi / np.maximum(g_bin, 1.0)
        A_k = np.maximum(vol_bin / np.maximum(ds_k, 1e-12), 1e-7)
        ds_tubes[k] = ds_k
        A_tubes[k] = A_k

    W_tubes = A_tubes / depth_z  # transverse width of each conformal tube (K, Ns)
    Af_tubes = 0.5 * (A_tubes[:, :-1] + A_tubes[:, 1:])
    AL_tubes, AR_tubes = A_tubes[:, 0], A_tubes[:, -1]
    vol_k = A_tubes * ds_tubes
    ds_f = 0.5 * (ds_tubes[:, :-1] + ds_tubes[:, 1:])

    # Transverse inter-tube geometry between tube k and k+1:
    # Interface area = ds_avg * depth_z, center-to-center transverse distance = 0.5*(W_k + W_{k+1})
    ds_tr = 0.5 * (ds_tubes[:-1, :] + ds_tubes[1:, :])
    A_tr = ds_tr * depth_z                                # (K-1, Ns)
    dw_tr = 0.5 * (W_tubes[:-1, :] + W_tubes[1:, :])      # (K-1, Ns)

    mu_e = g["mu_e_p"] / p_torr
    mu_i = g["mu_i_p"] / p_torr
    D_i = mu_i * g["Ti"]
    gamma = g["gamma"]
    beta_rec = g["beta_rec"]
    A_p = g["A"] * p_torr
    B_p = g["B"] * p_torr
    inv_Lz2 = (math.pi / depth_z) ** 2

    # Outer y-wall floating ambipolar loss on k=0 and k=K-1
    A_wy0 = ds_tubes[0] * depth_z
    A_wy1 = ds_tubes[-1] * depth_z
    hd_wy0 = 0.5 * W_tubes[0]
    hd_wy1 = 0.5 * W_tubes[-1]

    s_phi = V_supply
    n_ref = 1e15
    L_mean = float(ds_tubes.sum(axis=1).mean())
    scale_p = (E_CHARGE / EPS0) * n_ref * float(vol_k.mean())
    scale_e = (mu_e * (V_supply / L_mean) * n_ref) * float(A_tubes.mean())
    scale_i = (mu_i * (V_supply / L_mean) * n_ref) * float(A_tubes.mean())
    scale_en = scale_e * 3.0
    N_tot = K_tubes * Ns * 4 + 1

    def residual(x_vec: np.ndarray) -> np.ndarray:
        ym = x_vec[:-1].reshape(K_tubes, Ns, 4)
        V_gap = x_vec[-1] * s_phi
        phi = ym[:, :, 0] * s_phi
        ne = n_ref * np.exp(np.clip(ym[:, :, 1], -30.0, 15.0))
        ni = n_ref * np.exp(np.clip(ym[:, :, 2], -30.0, 15.0))
        eps = 0.15 + np.exp(np.clip(ym[:, :, 3], -10.0, 4.0))
        n_eps = ne * eps
        Te = (2.0 / 3.0) * eps
        D_e = mu_e * Te

        # Streamwise & transverse electric fields
        Es_f = -(phi[:, 1:] - phi[:, :-1]) / ds_f
        Es_L = -phi[:, 0] / (0.5 * ds_tubes[:, 0])
        Es_R = -(V_gap - phi[:, -1]) / (0.5 * ds_tubes[:, -1])
        Et_f = -(phi[1:, :] - phi[:-1, :]) / dw_tr  # transverse E between tube k and k+1

        # 0) Poisson (streamwise + transverse!)
        fp_s = Af_tubes * (phi[:, 1:] - phi[:, :-1]) / ds_f
        fp_L = AL_tubes * phi[:, 0] / (0.5 * ds_tubes[:, 0])
        fp_R = AR_tubes * (V_gap - phi[:, -1]) / (0.5 * ds_tubes[:, -1])
        fp_t = A_tr * (phi[1:, :] - phi[:-1, :]) / dw_tr

        res_p = -(E_CHARGE / EPS0) * (ni - ne) * vol_k
        res_p[:, 0] -= fp_s[:, 0] - fp_L
        res_p[:, 1:-1] -= fp_s[:, 1:] - fp_s[:, :-1]
        res_p[:, -1] -= fp_R - fp_s[:, -1]
        res_p[:-1, :] -= fp_t
        res_p[1:, :] += fp_t

        # Streamwise & transverse SG fluxes
        De_sf = 0.5 * (D_e[:, :-1] + D_e[:, 1:])
        De_tf = 0.5 * (D_e[:-1, :] + D_e[1:, :])

        Pes_e = (-mu_e * Es_f) * ds_f / np.maximum(De_sf, 1e-6)
        Ges = Af_tubes * (De_sf / ds_f) * (bernoulli(-Pes_e) * ne[:, :-1] - bernoulli(Pes_e) * ne[:, 1:])
        Pet_e = (-mu_e * Et_f) * dw_tr / np.maximum(De_tf, 1e-6)
        Get = A_tr * (De_tf / dw_tr) * (bernoulli(-Pet_e) * ne[:-1, :] - bernoulli(Pet_e) * ne[1:, :])

        Pes_i = (mu_i * Es_f) * ds_f / max(D_i, 1e-6)
        Gis = Af_tubes * (D_i / ds_f) * (bernoulli(-Pes_i) * ni[:, :-1] - bernoulli(Pes_i) * ni[:, 1:])
        Pet_i = (mu_i * Et_f) * dw_tr / max(D_i, 1e-6)
        Git = A_tr * (D_i / dw_tr) * (bernoulli(-Pet_i) * ni[:-1, :] - bernoulli(Pet_i) * ni[1:, :])

        vi_c = 0.5 * (mu_i * Es_L - np.sqrt((mu_i * Es_L) ** 2 + 1.0))
        Gi_L = AL_tubes * vi_c * ni[:, 0]
        Ge_L = -gamma * Gi_L
        ve_R = 0.5 * (-mu_e * Es_R + np.sqrt((mu_e * Es_R) ** 2 + 1.0)) + 1e4
        vi_R = 0.5 * (mu_i * Es_R + np.sqrt((mu_i * Es_R) ** 2 + 1.0)) + 1e2
        Ge_R = AR_tubes * ve_R * ne[:, -1]
        Gi_R = AR_tubes * vi_R * ni[:, -1]

        # Floating y-wall losses
        Ge_wy0 = A_wy0 * (mu_i * Te[0] / hd_wy0) * ne[0]
        Gi_wy0 = A_wy0 * (mu_i * Te[0] / hd_wy0) * ni[0]
        Ge_wy1 = A_wy1 * (mu_i * Te[-1] / hd_wy1) * ne[-1]
        Gi_wy1 = A_wy1 * (mu_i * Te[-1] / hd_wy1) * ni[-1]

        E_eq = E_eq_from_eps(eps, p_torr, g)
        alpha_iz = A_p * np.exp(-B_p / np.maximum(E_eq, 10.0))
        S_iz = alpha_iz * (mu_e * E_eq) * ne
        nu_wz = mu_i * Te * inv_Lz2

        res_e = -(S_iz - beta_rec * ne * ni - nu_wz * ne) * vol_k
        res_e[:, 0] += Ges[:, 0] - Ge_L
        res_e[:, 1:-1] += Ges[:, 1:] - Ges[:, :-1]
        res_e[:, -1] += Ge_R - Ges[:, -1]
        res_e[:-1, :] += Get
        res_e[1:, :] -= Get
        res_e[0, :] += Ge_wy0
        res_e[-1, :] += Ge_wy1

        res_i = -(S_iz - beta_rec * ne * ni - nu_wz * ni) * vol_k
        res_i[:, 0] += Gis[:, 0] - Gi_L
        res_i[:, 1:-1] += Gis[:, 1:] - Gis[:, :-1]
        res_i[:, -1] += Gi_R - Gis[:, -1]
        res_i[:-1, :] += Git
        res_i[1:, :] -= Git
        res_i[0, :] += Gi_wy0
        res_i[-1, :] += Gi_wy1

        mu_eps = (5.0 / 3.0) * mu_e
        D_eps = (5.0 / 3.0) * D_e
        Deps_sf = 0.5 * (D_eps[:, :-1] + D_eps[:, 1:])
        Deps_tf = 0.5 * (D_eps[:-1, :] + D_eps[1:, :])
        Pes_en = (-mu_eps * Es_f) * ds_f / np.maximum(Deps_sf, 1e-6)
        Gens = Af_tubes * (Deps_sf / ds_f) * (bernoulli(-Pes_en) * n_eps[:, :-1] - bernoulli(Pes_en) * n_eps[:, 1:])
        Pet_en = (-mu_eps * Et_f) * dw_tr / np.maximum(Deps_tf, 1e-6)
        Gent = A_tr * (Deps_tf / dw_tr) * (bernoulli(-Pet_en) * n_eps[:-1, :] - bernoulli(Pet_en) * n_eps[1:, :])

        joule_v = np.zeros((K_tubes, Ns))
        js = -Ges * Es_f * (0.5 * ds_f)
        joule_v[:, :-1] += js; joule_v[:, 1:] += js
        jt = -Get * Et_f * (0.5 * dw_tr)
        joule_v[:-1, :] += jt; joule_v[1:, :] += jt
        joule_v[:, 0] += -Ge_L * Es_L * (0.5 * ds_tubes[:, 0])
        joule_v[:, -1] += -Ge_R * Es_R * (0.5 * ds_tubes[:, -1])

        P_cool = mu_e * (E_eq ** 2) * ne
        res_en = -(joule_v - (P_cool + (beta_rec * ni + nu_wz) * n_eps) * vol_k)
        res_en[:, 0] += Gens[:, 0] - Ge_L * 1.0
        res_en[:, 1:-1] += Gens[:, 1:] - Gens[:, :-1]
        res_en[:, -1] += (5.0 / 3.0) * Ge_R * eps[:, -1] - Gens[:, -1]
        res_en[:-1, :] += Gent
        res_en[1:, :] -= Gent
        res_en[0, :] += (5.0 / 3.0) * Ge_wy0 * eps[0]
        res_en[-1, :] += (5.0 / 3.0) * Ge_wy1 * eps[-1]

        I_tot = E_CHARGE * float(np.sum(Ge_L - Gi_L))
        res_circ = (V_gap + R_ballast_ohm * I_tot - V_supply) / V_supply

        out = np.empty(N_tot, dtype=np.float64)
        om = out[:-1].reshape(K_tubes, Ns, 4)
        om[:, :, 0] = res_p / scale_p
        om[:, :, 1] = res_e / scale_e
        om[:, :, 2] = res_i / scale_i
        om[:, :, 3] = res_en / scale_en
        out[-1] = res_circ
        return out

    # 5-color Jacobian on the coarse (K_tubes x Ns) conformal mesh!
    kk, ss = np.meshgrid(np.arange(K_tubes), np.arange(Ns), indexing="ij")
    cmap = (kk + 2 * ss) % 5
    cid_mat = kk * Ns + ss
    stencil = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]
    k_arr = np.arange(K_tubes)

    def build_jac(x_curr, F0, inv_dt_ptc):
        rows_l, cols_l, vals_l = [], [], []
        eps_fd = 1e-6
        ym0 = x_curr[:-1].reshape(K_tubes, Ns, 4)
        for c in range(5):
            ck, cs = np.where(cmap == c)
            cc = cid_mat[ck, cs]
            for v in range(4):
                x_p = x_curr.copy()
                ym = x_p[:-1].reshape(K_tubes, Ns, 4)
                h = eps_fd * np.maximum(np.abs(ym[ck, cs, v]), 1.0)
                ym[ck, cs, v] += h
                dF = residual(x_p) - F0
                dFm = dF[:-1].reshape(K_tubes, Ns, 4)
                cols_v = 4 * cc + v
                for dk, ds in stencil:
                    rk, rs = ck + dk, cs + ds
                    ok = (rk >= 0) & (rk < K_tubes) & (rs >= 0) & (rs < Ns)
                    rid = cid_mat[rk[ok], rs[ok]]
                    ccol = cols_v[ok]
                    hh = h[ok]
                    dsub = dFm[rk[ok], rs[ok], :]
                    for rv in range(4):
                        rows_l.append(4 * rid + rv)
                        cols_l.append(ccol)
                        vals_l.append(dsub[:, rv] / hh)

        phi0_k = ym0[:, 0, 0] * s_phi
        ni0_k = n_ref * np.exp(np.clip(ym0[:, 0, 2], -30.0, 15.0))
        EL_k = -phi0_k / (0.5 * ds_tubes[:, 0])
        sq = np.sqrt((mu_i * EL_k) ** 2 + 1.0)
        vic = 0.5 * (mu_i * EL_k - sq)
        dvi_dphi = 0.5 * (mu_i * (-1.0 / (0.5 * ds_tubes[:, 0]))) * (1.0 - (mu_i * EL_k) / sq)
        pref = (R_ballast_ohm / V_supply) * E_CHARGE * (1.0 + gamma)
        rows_l.extend([np.full(K_tubes, N_tot - 1), np.full(K_tubes, N_tot - 1)])
        cols_l.extend([4 * (k_arr * Ns) + 0, 4 * (k_arr * Ns) + 2])
        vals_l.extend([pref * (-AL_tubes * dvi_dphi * ni0_k) * s_phi, pref * (-AL_tubes * vic * ni0_k)])

        x_p = x_curr.copy()
        hv = eps_fd * max(abs(x_curr[-1]), 1.0)
        x_p[-1] += hv
        dFv = (residual(x_p) - F0) / hv
        nz_r = np.where(np.abs(dFv) > 0.0)[0]
        rows_l.append(nz_r); cols_l.append(np.full(len(nz_r), N_tot - 1)); vals_l.append(dFv[nz_r])

        if inv_dt_ptc > 0.0:
            ne = n_ref * np.exp(np.clip(ym0[:, :, 1], -30.0, 15.0))
            ni = n_ref * np.exp(np.clip(ym0[:, :, 2], -30.0, 15.0))
            deps = np.exp(np.clip(ym0[:, :, 3], -10.0, 4.0))
            eps = 0.15 + deps
            cid = cid_mat.ravel()
            rows_l.extend([4 * cid + 1, 4 * cid + 2, 4 * cid + 3, 4 * cid + 3])
            cols_l.extend([4 * cid + 1, 4 * cid + 2, 4 * cid + 3, 4 * cid + 1])
            vals_l.extend([
                (inv_dt_ptc * vol_k * ne).ravel() / scale_e,
                (inv_dt_ptc * vol_k * ni).ravel() / scale_i,
                (inv_dt_ptc * vol_k * ne * deps).ravel() / scale_en,
                (inv_dt_ptc * vol_k * ne * eps).ravel() / scale_en,
            ])
        return coo_matrix((np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))), shape=(N_tot, N_tot)).tocsc()

    x = np.zeros(N_tot, dtype=np.float64)
    ym = x[:-1].reshape(K_tubes, Ns, 4)
    V_init = 0.55 * V_supply
    cf = 0.65 * (1.0 - np.exp(-phi_c / 0.15)) + 0.35 * phi_c
    ym[:, :, 0] = (V_init / s_phi) * (cf / cf[-1])[None, :]
    ym[:, :, 1] = np.log(4e14 / n_ref)
    ym[:, :, 2] = np.log(4.5e14 / n_ref)
    ym[:, :, 3] = np.log(2.5)
    x[-1] = V_init / s_phi

    dt_ptc = 5e-9
    F = residual(x)
    converged = False
    for it in range(80):
        norm_F = float(np.linalg.norm(F))
        if norm_F < 1e-8:
            converged = True
            break
        inv_dt = 0.0 if (norm_F < 1.5 and dt_ptc > 1e-4) else (1.0 / dt_ptc)
        J_mat = build_jac(x, F, inv_dt)
        dx_step = spsolve(J_mat, -F)
        d_log = dx_step[:-1].reshape(K_tubes, Ns, 4)[:, :, 1:]
        alpha = min(1.0, 2.0 / max(float(np.max(np.abs(d_log))), 1e-12))
        if inv_dt > 0.0:
            x_try = x + alpha * dx_step
            yt = x_try[:-1].reshape(K_tubes, Ns, 4)
            yt[:, :, 1] = np.clip(yt[:, :, 1], -25.0, 12.0)
            yt[:, :, 2] = np.clip(yt[:, :, 2], -25.0, 12.0)
            yt[:, :, 3] = np.clip(yt[:, :, 3], -8.0, 3.8)
            x_try[-1] = float(np.clip(x_try[-1], 0.05, 1.05))
            F_try = residual(x_try)
            norm_try = float(np.linalg.norm(F_try))
            if np.isfinite(norm_try):
                x, F = x_try, F_try
                dt_ptc = min(dt_ptc * max(min((norm_F / max(norm_try, 1e-15)) * 1.8, 3.5), 1.15), 1.0) if alpha >= 0.5 else max(dt_ptc * 0.7, 1e-10)
            else:
                dt_ptc = max(dt_ptc * 0.25, 1e-11)
        else:
            accepted = False
            for _ls in range(10):
                x_try = x + alpha * dx_step
                yt = x_try[:-1].reshape(K_tubes, Ns, 4)
                yt[:, :, 1] = np.clip(yt[:, :, 1], -25.0, 12.0)
                yt[:, :, 2] = np.clip(yt[:, :, 2], -25.0, 12.0)
                yt[:, :, 3] = np.clip(yt[:, :, 3], -8.0, 3.8)
                x_try[-1] = float(np.clip(x_try[-1], 0.05, 1.05))
                F_try = residual(x_try)
                norm_try = float(np.linalg.norm(F_try))
                if np.isfinite(norm_try) and norm_try < norm_F:
                    x, F = x_try, F_try
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted:
                dt_ptc = 1e-5

    elapsed = time.perf_counter() - t0
    ym = x[:-1].reshape(K_tubes, Ns, 4)
    V_gap = float(x[-1] * s_phi)
    I_mA = float((V_supply - V_gap) / R_ballast_ohm * 1e3)
    ne_k = n_ref * np.exp(ym[:, :, 1])
    eps_k = 0.15 + np.exp(ym[:, :, 3])

    interp_ne = RegularGridInterpolator((psi_centers, phi_c), np.log(ne_k), bounds_error=False, fill_value=None)
    interp_eps = RegularGridInterpolator((psi_centers, phi_c), eps_k, bounds_error=False, fill_value=None)
    pts = np.stack([np.clip(psi_s, psi_centers[0], psi_centers[-1]), np.clip(phi0, phi_c[0], phi_c[-1])], axis=-1)
    ne_2d = np.exp(interp_ne(pts)); eps_2d = interp_eps(pts)
    ne_2d[is_cath] = 0.0; eps_2d[is_cath] = 0.0
    return {"ne": ne_2d, "eps_bar": eps_2d, "V_gap": V_gap, "I_mA": I_mA, "iters": it + 1, "residual": float(np.linalg.norm(F)), "converged": converged, "elapsed_s": elapsed}


def main():
    X, Y, dx, dy, is_cath, is_fluid = build_cartesian_domain(Nx=44, Ny=32, Lx=0.04, Ly=0.03)
    ref = solve_2d_cartesian_reference(X, Y, dx, dy, is_cath, is_fluid, max_iters=90)
    b1 = solve_multistreamtube_bundle(X, Y, dx, dy, is_cath, is_fluid, ref["phi0"], K_tubes=1, Ns=56)
    b10_unc = solve_multistreamtube_bundle(X, Y, dx, dy, is_cath, is_fluid, ref["phi0"], K_tubes=10, Ns=56)
    cc8 = solve_coupled_conformal_streamtubes(X, Y, dx, dy, is_cath, is_fluid, ref["phi0"], b10_unc["psi_s"], K_tubes=8, Ns=48)

    rgb_ref = compute_spectral_rgb("Nitrogen", ref["ne"], ref["eps_bar"]); rgb_ref[is_cath] = 0.0
    srgb_ref, exp_ref = tonemap(rgb_ref, mask=is_fluid)

    out_m = {}
    imgs = {}
    for name, sol in [("K1_Single", b1), ("K10_Uncoupled", b10_unc), ("K8_Coupled_Conformal", cc8)]:
        rgb = compute_spectral_rgb("Nitrogen", sol["ne"], sol["eps_bar"]); rgb[is_cath] = 0.0
        srgb, _ = tonemap(rgb, exp_scale=exp_ref)
        imgs[name] = srgb
        diff = srgb[is_fluid] - srgb_ref[is_fluid]
        psnr = -10.0 * math.log10(max(float(np.mean(diff ** 2)), 1e-12))
        mae = float(np.mean(np.abs(diff)))
        corr = float(np.corrcoef(rgb_ref[is_fluid].sum(axis=1), rgb[is_fluid].sum(axis=1))[0, 1])
        out_m[name] = {
            "converged": sol["converged"], "iters": sol["iters"], "time_ms": sol["elapsed_s"] * 1e3,
            "speedup_vs_2d": ref["elapsed_s"] / max(sol["elapsed_s"], 1e-6),
            "V_gap": sol["V_gap"], "V_err_pct": abs(sol["V_gap"] - ref["V_gap"]) / ref["V_gap"] * 100,
            "I_mA": sol["I_mA"], "I_err_pct": abs(sol["I_mA"] - ref["I_mA"]) / ref["I_mA"] * 100,
            "psnr_db": psnr, "mae": mae, "lum_corr": corr,
        }
    print("\n=== EXP 09b: TRANSVERSE-COUPLED CONFORMAL STREAMTUBES RESULT ===")
    print(json.dumps(out_m, indent=2))
    with (OUTDIR / "exp09b_coupled_metrics.json").open("w") as f:
        json.dump(out_m, f, indent=2)

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.0))
    ext = [0, 4.0, 0, 3.0]
    panels = [
        (srgb_ref, f"True 2D Cartesian Ref ({ref['elapsed_s']:.1f}s)\nV={ref['V_gap']:.1f}V, I={ref['I_mA']:.2f}mA"),
        (imgs["K1_Single"], f"K=1 Single Tube ({out_m['K1_Single']['time_ms']:.0f}ms)\nPSNR={out_m['K1_Single']['psnr_db']:.1f}dB, corr={out_m['K1_Single']['lum_corr']:.3f}"),
        (imgs["K10_Uncoupled"], f"K=10 Uncoupled ({out_m['K10_Uncoupled']['time_ms']:.0f}ms)\nPSNR={out_m['K10_Uncoupled']['psnr_db']:.1f}dB, corr={out_m['K10_Uncoupled']['lum_corr']:.3f}"),
        (imgs["K8_Coupled_Conformal"], f"K=8 Coupled Conformal ({out_m['K8_Coupled_Conformal']['time_ms']:.0f}ms, {out_m['K8_Coupled_Conformal']['speedup_vs_2d']:.1f}x)\nPSNR={out_m['K8_Coupled_Conformal']['psnr_db']:.1f}dB, corr={out_m['K8_Coupled_Conformal']['lum_corr']:.3f}"),
    ]
    for ax, (im, title) in zip(axes, panels):
        ic = im.copy(); ic[is_cath] = [0.22, 0.22, 0.25]
        ax.imshow(ic.transpose(1, 0, 2), origin="lower", extent=ext, aspect="equal")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("x (cm)")
    axes[0].set_ylabel("y (cm)")
    plt.tight_layout()
    plt.savefig(OUTDIR / "exp09b_coupled_conformal.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved to", OUTDIR / "exp09b_coupled_conformal.png")


if __name__ == "__main__":
    main()
