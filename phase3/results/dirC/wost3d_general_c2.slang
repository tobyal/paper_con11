
// Native RTX A6000 3D Antithetic CV-WoS Compute Shader with O(1)-Register Joint (u, g) Covariance!
// Supports two complex 3D non-convex geometries selected by `geom_id`:
//   geom_id = 0: 3D Nixie Digit "3" (curved multi-stroke cathode wire inside cylindrical glass anode!)
//   geom_id = 1: 3D Non-Convex Multi-Aperture Cavity (inner sphere + baffle ring inside outer sphere!)
// Each GPU thread runs K = N_walks/2 antithetic pairs and accumulates ONLY:
//   - 4 floats for mean z_bar = (u, gx, gy, gz)
//   - 10 floats for symmetric upper-triangle mean(z_i z_i^T)  [ZERO per-walk array storage!]
// Optional `mode == 0` runs Plug-In only (4 floats), `mode == 1` runs Full Joint Covariance (14 floats)
// for a 100% fair GPU wall-clock overhead measurement!

static const float PI = 3.14159265359;

uint pcg_hash(inout uint state) {
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    state = state * 747796405u + 2891336453u;
    return (word >> 22u) ^ word;
}

float rand01(inout uint rng) {
    return float(pcg_hash(rng) & 0x00FFFFFFu) / 16777216.0;
}

float3 sample_unit_sphere(inout uint rng) {
    float z = 2.0 * rand01(rng) - 1.0;
    float phi = 2.0 * PI * rand01(rng);
    float s = sqrt(max(1.0 - z * z, 0.0));
    return float3(s * cos(phi), s * sin(phi), z);
}

// Distance to 3D line segment AB
float sd_capsule(float3 p, float3 a, float3 b, float r) {
    float3 pa = p - a, ba = b - a;
    float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-12), 0.0, 1.0);
    return length(pa - ba * h) - r;
}

// Distance to 3D circular arc in xy-plane (center c, radius R, angle [a0, a1])
float sd_arc_xy(float3 p, float2 c, float R, float a0, float a1, float wire_r) {
    float2 q = p.xy - c;
    float ang = atan2(q.y, q.x);
    // Wrap ang close to [a0, a1]
    float mid = 0.5 * (a0 + a1);
    float d = ang - mid;
    while (d > PI) d -= 2.0 * PI;
    while (d < -PI) d += 2.0 * PI;
    float half_span = 0.5 * (a1 - a0);
    float a_clamped = mid + clamp(d, -half_span, half_span);
    float3 closest = float3(c.x + R * cos(a_clamped), c.y + R * sin(a_clamped), 0.0);
    return length(p - closest) - wire_r;
}

// Geometry SDFs returning (d_cathode, d_anode)
float2 eval_sdfs(float3 p, uint geom_id) {
    if (geom_id == 0u) {
        // 3D Nixie Digit "3" cathode wire (Phi=0) inside cylindrical anode cage R_an=0.015m, |z|<=0.012m (Phi=1)
        float wr = 0.00055;
        float d1 = sd_arc_xy(p, float2(0.0,  0.0038), 0.0038, -0.55 * PI, 0.90 * PI, wr);
        float d2 = sd_arc_xy(p, float2(0.0, -0.0038), 0.0041, -0.90 * PI, 0.55 * PI, wr);
        float d3 = sd_capsule(p, float3(-0.0012, 0.0, 0.0), float3(0.0020, 0.0, 0.0), wr);
        float d_cath = min(min(d1, d2), d3);
        float d_cyl = 0.015 - length(p.xy);
        float d_cap = 0.012 - abs(p.z);
        float d_an = min(d_cyl, d_cap);
        return float2(d_cath, d_an);
    } else {
        // 3D Non-Convex Multi-Aperture Cavity:
        // Cathode (Phi=0): inner sphere R=0.22 + two protruding asymmetric pins along +x and -y
        // Anode (Phi=1): outer sphere R=1.00
        float d_c0 = length(p) - 0.22;
        float d_p1 = sd_capsule(p, float3(0.20, 0.0, 0.0), float3(0.46, 0.08, 0.0), 0.055);
        float d_p2 = sd_capsule(p, float3(0.0, -0.20, 0.0), float3(-0.10, -0.44, 0.06), 0.055);
        float d_cath = min(d_c0, min(d_p1, d_p2));
        float d_an = 1.00 - length(p);
        return float2(d_cath, d_an);
    }
}

float run_wos_single(float3 p, uint geom_id, float eps_bdy, inout uint rng) {
    for (int step = 0; step < 96; ++step) {
        float2 ds = eval_sdfs(p, geom_id);
        if (ds.x < eps_bdy) return 0.0;
        if (ds.y < eps_bdy) return 1.0;
        float R = min(ds.x, ds.y);
        p += R * sample_unit_sphere(rng);
    }
    float2 ds_end = eval_sdfs(p, geom_id);
    return (ds_end.x < ds_end.y) ? 0.0 : 1.0;
}

StructuredBuffer<float4> g_queries;      // (x, y, z, Rb)
RWStructuredBuffer<float4> g_out_mean;   // (u_bar, gx_bar, gy_bar, gz_bar)
RWStructuredBuffer<float4> g_out_m0;     // (E[u^2], E[u*gx], E[u*gy], E[u*gz])
RWStructuredBuffer<float4> g_out_m1;     // (E[gx^2], E[gx*gy], E[gx*gz], E[gy^2])
RWStructuredBuffer<float4> g_out_m2;     // (E[gy*gz], E[gz^2], 0, 0)

uniform uint g_num_queries;
uniform uint g_num_pairs;
uniform uint g_geom_id;
uniform uint g_seed;
uniform uint g_track_cov;
uniform float g_eps_bdy;

[shader("compute")]
[numthreads(128, 1, 1)]
void wost3d_general_c2(uint3 tid : SV_DispatchThreadID) {
    uint idx = tid.x;
    if (idx >= g_num_queries) return;

    float4 q = g_queries[idx];
    float3 qpos = q.xyz;
    float Rb = q.w;
    uint rng = (idx * 1973u + g_seed * 9277u + 26699u) | 1u;

    float4 sum_z = float4(0.0);
    float4 m0 = float4(0.0);
    float4 m1 = float4(0.0);
    float2 m2 = float2(0.0);
    float g_scale = 1.5 / max(Rb, 1e-6);

    for (uint k = 0u; k < g_num_pairs; ++k) {
        float3 d = sample_unit_sphere(rng);
        float ua = run_wos_single(qpos + Rb * d, g_geom_id, g_eps_bdy, rng);
        float ub = run_wos_single(qpos - Rb * d, g_geom_id, g_eps_bdy, rng);
        float u_i = 0.5 * (ua + ub);
        float3 g_i = (g_scale * (ua - ub)) * d;
        float4 z = float4(u_i, g_i.x, g_i.y, g_i.z);
        sum_z += z;
        if (g_track_cov != 0u) {
            m0 += float4(z.x * z.x, z.x * z.y, z.x * z.z, z.x * z.w);
            m1 += float4(z.y * z.y, z.y * z.z, z.y * z.w, z.z * z.z);
            m2 += float2(z.z * z.w, z.w * z.w);
        }
    }

    float invK = 1.0 / float(g_num_pairs);
    g_out_mean[idx] = sum_z * invK;
    if (g_track_cov != 0u) {
        g_out_m0[idx] = m0 * invK;
        g_out_m1[idx] = m1 * invK;
        g_out_m2[idx] = float4(m2.x * invK, m2.y * invK, 0.0, 0.0);
    }
}
