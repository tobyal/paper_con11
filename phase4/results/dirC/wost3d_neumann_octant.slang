
// TRUE 3D Mixed Dirichlet + Neumann Walk-on-Stars (Sawhney et al. 2023) on 3D Spherical Octant!
// Domain: Omega = {p = (x,y,z): R1 <= ||p|| <= R2, x >= 0, y >= 0, z >= 0}
//   - Dirichlet spheres r = R1 (u = 0) and r = R2 (u = 1)
//   - Neumann planes x = 0, y = 0, z = 0 (du/dn = 0): handled via TRUE 3D star-shaped ray-clipping
//     and inward-hemisphere / octant sampling on Neumann faces (ZERO mirror trick!)
// Exact Analytical Solution: u*(r) = (1/R1 - 1/r) / (1/R1 - 1/R2)

static const float PI = 3.14159265359;
static const float R1 = 0.25;
static const float R2 = 1.00;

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

// Sample uniform direction inside inward cone respecting active Neumann planes (x=0, y=0, z=0)
float3 sample_inward_wost_dir(float3 p, float eps, inout uint rng) {
    float3 d = sample_sphere(rng);
    // For orthogonal coordinate planes x=0, y=0, z=0, uniform on the inward hemisphere/quadrant/octant
    // is EXACTLY obtained by taking |d.c| on any coordinate c currently sitting on a Neumann plane!
    // (Rejection-free, exact uniform surface measure on the visible inward solid angle!)
    if (p.x < 2.0 * eps) d.x = abs(d.x);
    if (p.y < 2.0 * eps) d.y = abs(d.y);
    if (p.z < 2.0 * eps) d.z = abs(d.z);
    return d;
}

float run_wost_3d_octant(float3 p, float eps, inout uint rng) {
    for (int step = 0; step < 120; ++step) {
        float r = length(p);
        float d_in = r - R1;
        float d_out = R2 - r;
        if (d_in < eps) return 0.0;
        if (d_out < eps) return 1.0;

        // Star-shaped ball radius = distance to nearest Dirichlet boundary!
        float R_star = min(d_in, d_out);
        float3 v = sample_inward_wost_dir(p, eps, rng);

        // Clip ray p + t*v against Neumann planes x=0, y=0, z=0!
        float t_step = R_star;
        if (v.x < -1e-7) {
            float tx = -p.x / v.x;
            if (tx > 1e-7 && tx < t_step) t_step = tx;
        }
        if (v.y < -1e-7) {
            float ty = -p.y / v.y;
            if (ty > 1e-7 && ty < t_step) t_step = ty;
        }
        if (v.z < -1e-7) {
            float tz = -p.z / v.z;
            if (tz > 1e-7 && tz < t_step) t_step = tz;
        }
        p = max(p + t_step * v, float3(0.0));
    }
    float re = length(p);
    return ((re - R1) < (R2 - re)) ? 0.0 : 1.0;
}

StructuredBuffer<float4> g_queries;      // (x, y, z, Rb)
RWStructuredBuffer<float4> g_out_mean;   // (u_bar, gx, gy, gz)
RWStructuredBuffer<float4> g_out_m0;     // (E[u^2], E[u*gx], E[u*gy], E[u*gz])
RWStructuredBuffer<float4> g_out_m1;     // (E[gx^2], E[gx*gy], E[gx*gz], E[gy^2])
RWStructuredBuffer<float4> g_out_m2;     // (E[gy*gz], E[gz^2], 0, 0)

uniform uint g_num_queries;
uniform uint g_num_pairs;
uniform uint g_seed;
uniform uint g_track_cov;

[shader("compute")]
[numthreads(128, 1, 1)]
void wost3d_neumann_octant(uint3 tid : SV_DispatchThreadID) {
    uint idx = tid.x;
    if (idx >= g_num_queries) return;
    float4 q = g_queries[idx];
    float3 qpos = q.xyz;
    float Rb = q.w;
    uint rng = (idx * 1973u + g_seed * 9277u + 31337u) | 1u;

    float4 sum_z = float4(0.0);
    float4 m0 = float4(0.0);
    float4 m1 = float4(0.0);
    float2 m2 = float2(0.0);
    float g_scale = 1.5 / max(Rb, 1e-6);

    for (uint k = 0u; k < g_num_pairs; ++k) {
        float3 d = sample_sphere(rng);
        float ua = run_wost_3d_octant(qpos + Rb * d, 1e-4, rng);
        float ub = run_wost_3d_octant(qpos - Rb * d, 1e-4, rng);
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
