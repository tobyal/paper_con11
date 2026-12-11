
// 3D Vector-Valued Harmonic Displacement PDE: Lap(u_x)=0, Lap(u_y)=0, Lap(u_z)=0 inside unit sphere ||p|| <= 1!
// Exact Analytical 3D Non-Axisymmetric Torsional-Bending Harmonic Displacement Solution:
//   u_x(x,y,z) = 0.35*(x^2 - y^2) + 0.40*x*z + 0.25*y
//   u_y(x,y,z) = 0.35*(y^2 - z^2) - 0.30*x*y + 0.30*z
//   u_z(x,y,z) = 0.35*(z^2 - x^2) + 0.45*y*z - 0.20*x
// Notice EVERY component satisfies Lap(u_a) = 0 EXACTLY (harmonic quadratic polynomials!), while
// producing a full 3D non-zero symmetric strain tensor eps = 0.5*(J + J^T), non-zero divergence tr(eps),
// non-zero deviatoric stress s, and spatially varying 3D von Mises stress sigma_vM(x,y,z)!
//
// CRITICAL INSIGHT FOR O(1) GPU TENSOR DEBIASING:
//   Rather than storing a 9x9 = 45-float covariance of all 9 entries of J, we project each sample
//   J_i directly onto the 6-component symmetric strain / 5-component deviatoric stress vector s_i
//   AND scalar volumetric dilatation tr_i = tr(eps_i)!
//   WAIT: Even simpler & EXACT!
//     - Strain Energy W(J) = mu * ||eps||_F^2 + 0.5 * lam * (tr eps)^2
//       Only needs TWO scalar second moments: E[||eps_i||_F^2] and E[(tr eps_i)^2] -> ONLY 2 FLOATS!!
//     - von Mises Stress sigma_vM = sqrt(1.5) * ||s||_F where s = 2*mu*(eps - (tr eps / 3)*I)
//       Let s_bar be the mean 6-component deviatoric tensor (packed as 6 floats: sxx, syy, szz, sqrt(2)*sxy, sqrt(2)*sxz, sqrt(2)*syz)
//       so ||s||_F^2 = ||s_vec||_2^2!
//       To compute EXACT tangential variance v_tan = Tr(Sigma_s) - s_hat^T Sigma_s s_hat in O(1) memory:
//         Wait: s_hat = s_bar / ||s_bar|| is only known at loop end, so storing the 6x6 upper triangle
//         of E[s_i s_i^T] takes only 21 floats — OR using 1 extra pass? NO! 21 floats fits effortlessly
//         in GPU registers (84 bytes/thread!), giving EXACT 1-pass O(1) Hessian-Trace debiasing for BOTH
//         Strain Energy Density (EXACT ZERO BIAS!) AND 3D von Mises Stress (O(1/N^2) bias!)!

static const float PI = 3.14159265359;
static const float MU_LAME = 1.0;
static const float LAM_LAME = 0.8;

uint pcg(inout uint s) {
    uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    s = s * 747796405u + 2891336453u;
    return (w >> 22u) ^ w;
}
float rnd(inout uint s) { return float(pcg(s) & 0x00FFFFFFu) / 16777216.0; }

float3 sample_sphere(inout uint rng) {
    float z = 2.0 * rnd(rng) - 1.0;
    float phi = 2.0 * PI * rnd(rng);
    float s = sqrt(max(1.0 - z * z, 0.0));
    return float3(s * cos(phi), s * sin(phi), z);
}

float3 eval_bdy_displacement(float3 p) {
    float ux = 0.35 * (p.x * p.x - p.y * p.y) + 0.40 * p.x * p.z + 0.25 * p.y;
    float uy = 0.35 * (p.y * p.y - p.z * p.z) - 0.30 * p.x * p.y + 0.30 * p.z;
    float uz = 0.35 * (p.z * p.z - p.x * p.x) + 0.45 * p.y * p.z - 0.20 * p.x;
    return float3(ux, uy, uz);
}

// 3D Walk-on-Spheres inside complex non-convex spherical shell with inner spherical cavity:
// R_in = 0.25 (Dirichlet exact u*(p)), R_out = 1.00 (Dirichlet exact u*(p))!
float3 run_wos_vec3(float3 p, inout uint rng) {
    for (int step = 0; step < 96; ++step) {
        float r = length(p);
        float d = min(r - 0.25, 1.00 - r);
        if (d < 1e-4) return eval_bdy_displacement(p);
        p += d * sample_sphere(rng);
    }
    return eval_bdy_displacement(p);
}

StructuredBuffer<float4> g_queries;      // (x, y, z, Rb)
// Output per query: float4(W_plug, W_deb, vm_plug, vm_deb)
RWStructuredBuffer<float4> g_out_stress;

uniform uint g_num_queries;
uniform uint g_num_pairs;
uniform uint g_seed;
uniform uint g_do_debias;

[shader("compute")]
[numthreads(128, 1, 1)]
void wos3d_elasticity_vm(uint3 tid : SV_DispatchThreadID) {
    uint idx = tid.x;
    if (idx >= g_num_queries) return;
    float4 q = g_queries[idx];
    float3 qpos = q.xyz;
    float Rb = q.w;
    uint rng = (idx * 2654435761u + g_seed * 9277u + 1337u) | 1u;
    float g_scale = 1.5 / max(Rb, 1e-6);
    float s2 = 1.41421356237;

    // Mean 6-component Voigt strain: (exx, eyy, ezz, sqrt(2)*exy, sqrt(2)*exz, sqrt(2)*eyz)
    float e_sum[6] = {0, 0, 0, 0, 0, 0};
    // Mean 6-component deviatoric stress s_vec (||s_vec||_2 = ||s||_F!)
    float s_sum[6] = {0, 0, 0, 0, 0, 0};
    float tr_sum = 0.0;
    // Scalar second moments for EXACT strain energy U-statistic:
    float e2_sum = 0.0;
    float tr2_sum = 0.0;
    // Symmetric 6x6 upper triangle of sum(s_i s_i^T) [21 floats in registers!] for EXACT von Mises Hessian-Trace!
    float S_mat[21];
    for (int m = 0; m < 21; ++m) S_mat[m] = 0.0;

    for (uint k = 0u; k < g_num_pairs; ++k) {
        float3 d = sample_sphere(rng);
        float3 ua = run_wos_vec3(qpos + Rb * d, rng);
        float3 ub = run_wos_vec3(qpos - Rb * d, rng);
        float3 du = g_scale * (ua - ub); // J_i = outer(du, d) -> J_ab = du_a * d_b!

        // Symmetric strain eps_i = 0.5 * (J_i + J_i^T)
        float exx = du.x * d.x;
        float eyy = du.y * d.y;
        float ezz = du.z * d.z;
        float exy = 0.5 * (du.x * d.y + du.y * d.x);
        float exz = 0.5 * (du.x * d.z + du.z * d.x);
        float eyz = 0.5 * (du.y * d.z + du.z * d.y);

        float tr_e = exx + eyy + ezz;
        float ev[6] = {exx, eyy, ezz, s2 * exy, s2 * exz, s2 * eyz};
        float mean_e = tr_e / 3.0;
        float sv[6] = {
            2.0 * MU_LAME * (exx - mean_e),
            2.0 * MU_LAME * (eyy - mean_e),
            2.0 * MU_LAME * (ezz - mean_e),
            2.0 * MU_LAME * s2 * exy,
            2.0 * MU_LAME * s2 * exz,
            2.0 * MU_LAME * s2 * eyz
        };

        tr_sum += tr_e;
        for (int a = 0; a < 6; ++a) {
            e_sum[a] += ev[a];
            s_sum[a] += sv[a];
        }
        if (g_do_debias != 0u) {
            float e2_i = 0.0;
            for (int a = 0; a < 6; ++a) e2_i += ev[a] * ev[a];
            e2_sum += e2_i;
            tr2_sum += tr_e * tr_e;
            int p = 0;
            for (int a = 0; a < 6; ++a) {
                for (int b = a; b < 6; ++b) {
                    S_mat[p] += sv[a] * sv[b];
                    p++;
                }
            }
        }
    }

    float invK = 1.0 / float(g_num_pairs);
    float invKm1 = 1.0 / max(float(g_num_pairs) - 1.0, 1.0);
    float tr_bar = tr_sum * invK;
    float e_bar2 = 0.0;
    float s_bar[6];
    float s_bar2 = 0.0;
    for (int a = 0; a < 6; ++a) {
        float eb = e_sum[a] * invK;
        e_bar2 += eb * eb;
        s_bar[a] = s_sum[a] * invK;
        s_bar2 += s_bar[a] * s_bar[a];
    }

    // 1) Linear-Elastic Strain Energy Density W = mu * ||eps||_F^2 + 0.5 * lam * (tr eps)^2
    float W_plug = MU_LAME * e_bar2 + 0.5 * LAM_LAME * tr_bar * tr_bar;
    // 2) 3D von Mises Stress sigma_vM = sqrt(1.5) * ||s_bar||_2
    float s_norm = sqrt(max(s_bar2, 1e-12));
    float vm_plug = sqrt(1.5) * s_norm;

    float W_deb = W_plug;
    float vm_deb = vm_plug;
    if (g_do_debias != 0u) {
        // Exact U-Statistic for Strain Energy Density W (ZERO bias at all K >= 2!)
        float var_e2 = max(e2_sum * invK - e_bar2, 0.0) * invKm1;
        float var_tr = max(tr2_sum * invK - tr_bar * tr_bar, 0.0) * invKm1;
        W_deb = W_plug - (MU_LAME * var_e2 + 0.5 * LAM_LAME * var_tr);

        // Exact 2nd-Order Tangential-Variance Hessian-Trace Debiasing for 3D von Mises Stress!
        // sigma_vM(s) = sqrt(1.5) * ||s||_2 => 0.5 * Tr(H_vm * Sigma_s) = sqrt(1.5) * (Tr(Sigma_s) - s_hat^T Sigma_s s_hat) / (2 * ||s||_2)
        float s_hat[6];
        for (int a = 0; a < 6; ++a) s_hat[a] = s_bar[a] / s_norm;
        float tr_Ss = 0.0;
        float s_rad = 0.0;
        int p = 0;
        for (int a = 0; a < 6; ++a) {
            for (int b = a; b < 6; ++b) {
                float cov_ab = (S_mat[p] * invK - s_bar[a] * s_bar[b]) * invKm1;
                if (a == b) {
                    tr_Ss += max(cov_ab, 0.0);
                    s_rad += s_hat[a] * s_hat[a] * cov_ab;
                } else {
                    s_rad += 2.0 * s_hat[a] * s_hat[b] * cov_ab;
                }
                p++;
            }
        }
        float s_tan = max(tr_Ss - max(s_rad, 0.0), 0.0);
        float rel_corr = min(0.5 * s_tan / max(s_bar2, 1e-12), 0.55);
        vm_deb = vm_plug * (1.0 - rel_corr);
    }

    g_out_stress[idx] = float4(W_plug, W_deb, vm_plug, vm_deb);
}
