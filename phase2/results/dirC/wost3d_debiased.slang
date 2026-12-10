
struct Segment {
    float3 a;
    float3 b;
};

struct Params {
    uint num_pts;
    uint num_segs;
    uint num_walks;
    uint scene_kind;   // 0 = 3D Analytical Spherical Shell [0.3, 1.0], 1 = 3D Nixie Digit '3'
    uint seed;
    float r_bulb;
    float h_half;
    float r_wire;
};

struct OutRecord {
    float u_hat;
    float gnorm_plugin;
    float gnorm_taylor;
    float gsq_plugin;
    float gsq_ustat;
    float gx;
    float gy;
    float gz;
};

StructuredBuffer<float4> query_pts;
StructuredBuffer<Segment> segments;
RWStructuredBuffer<OutRecord> out_buf;
ConstantBuffer<Params> params;

uint pcg_hash(inout uint state) {
    state = state * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float rand01(inout uint state) {
    return float(pcg_hash(state)) * (1.0 / 4294967296.0);
}

float3 sample_sphere(inout uint state) {
    float u = rand01(state);
    float v = rand01(state);
    float z = 1.0 - 2.0 * u;
    float r = sqrt(max(0.0, 1.0 - z * z));
    float ph = 6.28318530718 * v;
    return float3(r * cos(ph), r * sin(ph), z);
}

float sdf_cathode(float3 p) {
    float best = 1e9;
    for (uint i = 0; i < params.num_segs; i++) {
        float3 a = segments[i].a;
        float3 b = segments[i].b;
        float3 ab = b - a;
        float ab2 = max(dot(ab, ab), 1e-18);
        float t = saturate(dot(p - a, ab) / ab2);
        best = min(best, length(p - (a + t * ab)) - params.r_wire);
    }
    return best;
}

float trace_shell(float3 p, inout uint rng) {
    static const float R1 = 0.3;
    static const float R2 = 1.0;
    static const float EPS = 1.0e-4;
    for (int step = 0; step < 96; step++) {
        float r = length(p);
        float d1 = r - R1;
        float d2 = R2 - r;
        if (d1 <= EPS) return 0.0;
        if (d2 <= EPS) return 1.0;
        p += min(d1, d2) * sample_sphere(rng);
    }
    float r = length(p);
    return ((R2 - r) < (r - R1)) ? 1.0 : 0.0;
}

float trace_nixie(float3 p, inout uint rng) {
    static const float EPS = 1.2e-4;
    for (int step = 0; step < 128; step++) {
        for (int f = 0; f < 4; f++) {
            if (p.z > params.h_half)       p.z = 2.0 * params.h_half - p.z;
            else if (p.z < -params.h_half) p.z = -2.0 * params.h_half - p.z;
            else break;
        }
        float dc = sdf_cathode(p);
        float da = params.r_bulb - length(p.xy);
        if (dc <= EPS) return 0.0;
        if (da <= EPS) return 1.0;
        p += min(dc, da) * sample_sphere(rng);
    }
    float dc = sdf_cathode(p);
    float da = params.r_bulb - length(p.xy);
    return (dc < da) ? 0.0 : 1.0;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void solve_debiased_wost(uint3 tid : SV_DispatchThreadID) {
    uint idx = tid.x;
    if (idx >= params.num_pts) return;

    float3 x0 = query_pts[idx].xyz;
    float R0;
    if (params.scene_kind == 0u) {
        float r0 = length(x0);
        R0 = min(r0 - 0.3, 1.0 - r0);
    } else {
        float dc0 = sdf_cathode(x0);
        float da0 = params.r_bulb - length(x0.xy);
        R0 = min(dc0, da0);
        if (dc0 <= 1.2e-4) { out_buf[idx] = {0,0,0,0,0,0,0,0}; return; }
        if (da0 <= 1.2e-4) { out_buf[idx] = {1,0,0,0,0,0,0,0}; return; }
    }

    uint rng = (idx + 1u) * 1664525u + params.seed * 1013904223u;
    uint P = max(params.num_walks / 2u, 2u);

    // O(1) running moments per thread: sum(u), sum(g), sum(g_i g_i^T) (only 6 floats for symmetric 3x3!)
    float u_sum = 0.0;
    float3 g_sum = float3(0.0);
    float3 g2_diag = float3(0.0);   // sum(gx^2, gy^2, gz^2)
    float3 g2_off  = float3(0.0);   // sum(gx*gy, gx*gz, gy*gz)

    float fac = 1.5 / max(R0, 1e-5);
    for (uint k = 0; k < P; k++) {
        float3 w = sample_sphere(rng);
        float up = (params.scene_kind == 0u) ? trace_shell(x0 + R0 * w, rng) : trace_nixie(x0 + R0 * w, rng);
        float un = (params.scene_kind == 0u) ? trace_shell(x0 - R0 * w, rng) : trace_nixie(x0 - R0 * w, rng);
        u_sum += 0.5 * (up + un);
        float3 gi = fac * (up - un) * w;
        g_sum += gi;
        g2_diag += gi * gi;
        g2_off  += float3(gi.x * gi.y, gi.x * gi.z, gi.y * gi.z);
    }

    float fP = float(P);
    float invP = 1.0 / fP;
    float invPm1 = 1.0 / max(fP - 1.0, 1.0);
    float u_hat = u_sum * invP;
    float3 g_bar = g_sum * invP;
    float gsq_plugin = dot(g_bar, g_bar);
    float gnorm_plugin = sqrt(gsq_plugin);

    // 1) EXACT O(1)-memory Minimum-Variance U-Statistic for ||grad u||^2:
    //    Q_U = (P / (P - 1)) * ||g_bar||^2 - (1 / (P - 1)) * mean(||g_i||^2)
    float mean_gi_sq = (g2_diag.x + g2_diag.y + g2_diag.z) * invP;
    float gsq_ustat = (fP * invPm1) * gsq_plugin - invPm1 * mean_gi_sq;

    // 2) EXACT O(1)-memory 2nd-Order Tangential-Variance Debiased Norm for ||grad u||:
    //    Cov(g_bar) = (E[g g^T] - g_bar g_bar^T) / (P - 1)
    //    tr(Cov(g_bar)) = (mean_gi_sq - gsq_plugin) / (P - 1)
    //    g_hat^T Cov(g_bar) g_hat = (g_hat^T E[g g^T] g_hat - gsq_plugin) / (P - 1)
    float3 u_dir = g_bar / max(gnorm_plugin, 1e-12);
    float quad_E = (
        g2_diag.x * u_dir.x * u_dir.x + g2_diag.y * u_dir.y * u_dir.y + g2_diag.z * u_dir.z * u_dir.z
        + 2.0 * (g2_off.x * u_dir.x * u_dir.y + g2_off.y * u_dir.x * u_dir.z + g2_off.z * u_dir.y * u_dir.z)
    ) * invP;
    float var_tr = max(mean_gi_sq - gsq_plugin, 0.0) * invPm1;
    float var_rad = max(quad_E - gsq_plugin, 0.0) * invPm1;
    float var_tang = max(var_tr - var_rad, 0.0);
    float gnorm_taylor = 0.5 * (gnorm_plugin + sqrt(max(gsq_plugin - 2.0 * var_tang, 0.0)));

    OutRecord rec;
    rec.u_hat = u_hat;
    rec.gnorm_plugin = gnorm_plugin;
    rec.gnorm_taylor = gnorm_taylor;
    rec.gsq_plugin = gsq_plugin;
    rec.gsq_ustat = gsq_ustat;
    rec.gx = g_bar.x;
    rec.gy = g_bar.y;
    rec.gz = g_bar.z;
    out_buf[idx] = rec;
}
