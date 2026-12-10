
struct Segment {
    float3 a;
    float3 b;
};

struct WostParams {
    uint num_pts;
    uint num_segs;
    uint num_walks;
    uint use_cv;       // 0 = Naive WoSt, 1 = Antithetic Control-Variate WoSt
    uint seed;
    float r_bulb;
    float h_half;
    float r_wire;
};

StructuredBuffer<float4> query_pts;    // xyz = position, w = unused
StructuredBuffer<Segment> segments;
RWStructuredBuffer<float4> out_field;  // x = Phi_0, y = ||grad Phi_0||, z = g_x, w = g_y
ConstantBuffer<WostParams> params;

uint pcg_hash(inout uint state) {
    state = state * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float rand01(inout uint state) {
    return float(pcg_hash(state)) * (1.0 / 4294967296.0);
}

float3 sample_unit_sphere(inout uint state) {
    float u = rand01(state);
    float v = rand01(state);
    float z = 1.0 - 2.0 * u;
    float r = sqrt(max(0.0, 1.0 - z * z));
    float phi = 6.28318530718 * v;
    return float3(r * cos(phi), r * sin(phi), z);
}

float sdf_cathode(float3 p) {
    float best = 1e9;
    for (uint i = 0; i < params.num_segs; i++) {
        float3 a = segments[i].a;
        float3 b = segments[i].b;
        float3 ab = b - a;
        float ab2 = max(dot(ab, ab), 1e-18);
        float t = saturate(dot(p - a, ab) / ab2);
        float d = length(p - (a + t * ab)) - params.r_wire;
        best = min(best, d);
    }
    return best;
}

// Single Walk-on-Stars trajectory starting from p_start until hitting Dirichlet boundary
// (cathode Phi=0 or cylindrical anode Phi=1), with exact reflection on Neumann top/bottom glass caps!
float trace_wost_from(float3 p, inout uint rng) {
    static const float EPS_TERM = 1.2e-4;
    for (int step = 0; step < 128; step++) {
        // Exact harmonic mirror-reflection across planar Neumann glass caps z = +/- h_half!
        // Because digit '3' lies at z=0, its mirror images lie at z = +/- 2*k*h_half, so folding
        // p.z into [-h_half, +h_half] gives the EXACT distance to the nearest mirror copy!
        for (int f = 0; f < 4; f++) {
            if (p.z > params.h_half)       p.z = 2.0 * params.h_half - p.z;
            else if (p.z < -params.h_half) p.z = -2.0 * params.h_half - p.z;
            else break;
        }

        float dc = sdf_cathode(p);
        float da = params.r_bulb - length(p.xy);

        if (dc <= EPS_TERM) return 0.0;
        if (da <= EPS_TERM) return 1.0;

        float r_star = min(dc, da);
        float3 w = sample_unit_sphere(rng);
        p += r_star * w;
    }
    float dc = sdf_cathode(p);
    float da = params.r_bulb - length(p.xy);
    return (dc < da) ? 0.0 : 1.0;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void solve_wost3d(uint3 tid : SV_DispatchThreadID) {
    uint idx = tid.x;
    if (idx >= params.num_pts) return;

    float3 x0 = query_pts[idx].xyz;
    float dc0 = sdf_cathode(x0);
    float da0 = params.r_bulb - length(x0.xy);
    // Exact mirror-extended harmonic sphere radius (no clipping at planar Neumann caps!)
    float R0 = min(dc0, da0);

    if (dc0 <= 1.5e-4) {
        out_field[idx] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }
    if (da0 <= 1.5e-4) {
        out_field[idx] = float4(1.0, 0.0, 0.0, 0.0);
        return;
    }

    uint rng = (idx + 1u) * 1664525u + params.seed * 1013904223u;
    float u_sum = 0.0;
    float3 g_sum = float3(0.0, 0.0, 0.0);

    if (params.use_cv == 0u) {
        // Naive Walk-on-Stars (matches Exp 11a baseline!)
        for (uint k = 0; k < params.num_walks; k++) {
            float3 w = sample_unit_sphere(rng);
            float u = trace_wost_from(x0 + R0 * w, rng);
            u_sum += u;
            g_sum += (3.0 / max(R0, 1e-5)) * u * w;
        }
        float inv_n = 1.0 / float(params.num_walks);
        float u_est = u_sum * inv_n;
        float3 g_est = g_sum * inv_n;
        out_field[idx] = float4(u_est, length(g_est), g_est.x, g_est.y);
    } else {
        // Antithetic Control-Variate Walk-on-Stars (100% unbiased, cancels O(u^2/R^2) gradient variance!)
        uint n_pairs = max(params.num_walks / 2u, 1u);
        for (uint k = 0; k < n_pairs; k++) {
            float3 w = sample_unit_sphere(rng);
            float u_pos = trace_wost_from(x0 + R0 * w, rng);
            float u_neg = trace_wost_from(x0 - R0 * w, rng);
            u_sum += 0.5 * (u_pos + u_neg);
            g_sum += (1.5 / max(R0, 1e-5)) * (u_pos - u_neg) * w;
        }
        float inv_p = 1.0 / float(n_pairs);
        float u_est = u_sum * inv_p;
        float3 g_est = g_sum * inv_p;
        out_field[idx] = float4(u_est, length(g_est), g_est.x, g_est.y);
    }
}
