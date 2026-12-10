
// Live RTX A6000 3D Spectral Path-Traced Tube Renderer (Variable-Radius Pinched HPS Tube + Floor!)
// Compares directly on RTX A6000 GPU:
//   mode 0: View- & Radius-Independent Approx (Phase I)
//   mode 1: Fixed-Radius 2D Directional Chordal LUT (Phase II)
//   mode 2: Proposed 3D Parametric Directional Chordal LUT (240 KB, Phase III)
static const float PI = 3.14159265359;

StructuredBuffer<float> g_chordal_3d; // [6 x 10 x 8 x 128]
StructuredBuffer<float4> g_cie_xyz;   // [128] (x_bar, y_bar, z_bar, lam_nm)
RWStructuredBuffer<float4> g_fb;      // [W * H] linear RGB accumulator

uniform uint g_W;
uniform uint g_H;
uniform uint g_spp;
uniform uint g_lut_mode;
uniform float3 g_cam_pos;
uniform float3 g_cam_fwd;
uniform float3 g_cam_right;
uniform float3 g_cam_up;
uniform float g_fov_tan;

uint pcg(inout uint s) {
    uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    s = s * 747796405u + 2891336453u;
    return (w >> 22u) ^ w;
}
float rnd(inout uint s) { return float(pcg(s) & 0x00FFFFFFu) / 16777216.0; }

// Variable-radius pinched horizontal HPS arc tube along x in [-0.14, 0.14] m, centered at (0, 0.06, 0):
// Wide ends R = 7.0 mm, tight central constriction R = 2.2 mm!
float tube_radius(float x) {
    float g = exp(-(x / 0.045) * (x / 0.045));
    return 0.0070 - 0.0048 * g;
}

float lookup_3d_chordal(float R_local, float b_frac, float sec_th, int l_idx) {
    float uR = (g_lut_mode == 2u) ? ((log(clamp(R_local, 0.0020, 0.0075)) - log(0.0020)) / (log(0.0075) - log(0.0020)) * 5.0) : 3.0;
    float ub = (g_lut_mode == 0u) ? 0.0 : (clamp(b_frac, 0.0, 0.94) / 0.94 * 9.0);
    float us = (g_lut_mode == 0u) ? 0.0 : (log(clamp(sec_th, 1.0, 4.15)) / log(4.15) * 7.0);

    int r0 = clamp(int(floor(uR)), 0, 4); float wr = clamp(uR - float(r0), 0.0, 1.0);
    int b0 = clamp(int(floor(ub)), 0, 8); float wb = clamp(ub - float(b0), 0.0, 1.0);
    int s0 = clamp(int(floor(us)), 0, 6); float ws = clamp(us - float(s0), 0.0, 1.0);

    float acc = 0.0;
    for (int dr = 0; dr <= 1; ++dr) {
        float w_r = (dr == 0) ? (1.0 - wr) : wr;
        int rr = r0 + dr;
        for (int db = 0; db <= 1; ++db) {
            float w_b = (db == 0) ? (1.0 - wb) : wb;
            int bb = b0 + db;
            for (int ds = 0; ds <= 1; ++ds) {
                float w_s = (ds == 0) ? (1.0 - ws) : ws;
                int ss = s0 + ds;
                int base = (((rr * 10 + bb) * 8 + ss) * 128) + l_idx;
                acc += (w_r * w_b * w_s) * g_chordal_3d[base];
            }
        }
    }
    return acc;
}

// Ray-march SDF intersection with variable-radius pinched tube (x in [-0.14, 0.14], axis at y=0.045, z=0)
bool intersect_tube(float3 ro, float3 rd, out float t_hit, out float3 p_hit, out float R_loc, out float b_frac, out float sec_th) {
    // Bounding cylinder R_max = 0.0075 around axis (y=0.045, z=0)
    float3 c0 = float3(0.0, 0.045, 0.0);
    float2 oy = ro.yz - c0.yz;
    float2 dy = rd.yz;
    float A = dot(dy, dy);
    if (A < 1e-10) { t_hit = 0; p_hit = float3(0); R_loc = 0.005; b_frac = 0; sec_th = 1; return false; }
    float B = 2.0 * dot(oy, dy);
    float C = dot(oy, oy) - 0.0075 * 0.0075;
    float disc = B * B - 4.0 * A * C;
    if (disc < 0.0) { t_hit = 0; p_hit = float3(0); R_loc = 0.005; b_frac = 0; sec_th = 1; return false; }
    float sq = sqrt(disc);
    float t0 = max((-B - sq) / (2.0 * A), 0.001);
    float t1 = (-B + sq) / (2.0 * A);
    if (t1 <= t0) { t_hit = 0; p_hit = float3(0); R_loc = 0.005; b_frac = 0; sec_th = 1; return false; }

    // Exact sphere-trace / step refine along [t0, t1] for variable radius R(x)
    float t = t0;
    for (int i = 0; i < 24; ++i) {
        float3 p = ro + t * rd;
        float r_ax = length(p.yz - c0.yz);
        float R_x = tube_radius(clamp(p.x, -0.14, 0.14));
        float d = r_ax - R_x;
        if (abs(p.x) <= 0.14 && d < 0.00015) {
            // Exact closest-approach impact parameter b to tube axis along ray!
            float t_closest = -dot(oy, dy) / A;
            float3 pc = ro + t_closest * rd;
            float b = length(pc.yz - c0.yz);
            float R_c = tube_radius(clamp(pc.x, -0.14, 0.14));
            t_hit = t;
            p_hit = p;
            R_loc = R_c;
            b_frac = clamp(b / max(R_c, 1e-5), 0.0, 0.94);
            // Obliquity angle theta between ray and perpendicular plane of tube axis (x-axis):
            // cos(theta) = sin(angle(rd, x-axis)) = length(rd.yz) => sec(theta) = 1 / length(rd.yz)!
            sec_th = 1.0 / max(length(rd.yz), 0.24);
            return true;
        }
        t += max(d * 0.65, (t1 - t0) / 24.0);
        if (t > t1) break;
    }
    t_hit = 0; p_hit = float3(0); R_loc = 0.005; b_frac = 0; sec_th = 1;
    return false;
}

float3 xyz_to_srgb_linear(float3 xyz) {
    return float3(
         3.2406 * xyz.x - 1.5372 * xyz.y - 0.4986 * xyz.z,
        -0.9689 * xyz.x + 1.8758 * xyz.y + 0.0415 * xyz.z,
         0.0557 * xyz.x - 0.2040 * xyz.y + 1.0570 * xyz.z
    );
}

[shader("compute")]
[numthreads(16, 16, 1)]
void render_tube_3d(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= g_W || tid.y >= g_H) return;
    uint pidx = tid.y * g_W + tid.x;
    uint rng = (pidx * 1664525u + g_lut_mode * 1013904223u + 17u) | 1u;
    float aspect = float(g_W) / float(g_H);

    float3 xyz_sum = float3(0.0);
    for (uint s = 0u; s < g_spp; ++s) {
        float u = ((float(tid.x) + rnd(rng)) / float(g_W) * 2.0 - 1.0) * aspect * g_fov_tan;
        float v = (1.0 - (float(tid.y) + rnd(rng)) / float(g_H) * 2.0) * g_fov_tan;
        float3 rd = normalize(g_cam_fwd + u * g_cam_right + v * g_cam_up);
        float3 ro = g_cam_pos;

        // Pick hero wavelength uniformly over 128 spectral bins
        int l_idx = clamp(int(rnd(rng) * 128.0), 0, 127);
        float3 cmf = g_cie_xyz[l_idx].xyz;

        float t_tube; float3 p_t; float R_loc; float b_f; float sec_t;
        bool hit_t = intersect_tube(ro, rd, t_tube, p_t, R_loc, b_f, sec_t);

        // Floor plane y = 0 (checkerboard diffuse floor showing spectral tube illumination!)
        float t_fl = (rd.y < -1e-5) ? (-ro.y / rd.y) : 1e9;
        bool hit_fl = (t_fl > 0.001 && t_fl < 3.0);

        float rad = 0.0;
        if (hit_t && (!hit_fl || t_tube < t_fl)) {
            rad = lookup_3d_chordal(R_loc, b_f, sec_t, l_idx);
        } else if (hit_fl) {
            float3 pf = ro + t_fl * rd;
            // Sample a random point on the variable-radius HPS tube for Next-Event Estimation!
            float xt = (rnd(rng) * 2.0 - 1.0) * 0.14;
            float Rt = tube_radius(xt);
            float3 pt = float3(xt, 0.045, 0.0);
            float3 Lvec = pt - pf;
            float dist2 = dot(Lvec, Lvec);
            float dist = sqrt(dist2);
            float3 Ldir = Lvec / dist;
            float cos_fl = max(Ldir.y, 0.0);
            float sin_ax = max(length(Ldir.yz), 0.24);
            float sec_nee = 1.0 / sin_ax;
            float b_nee = rnd(rng) * 0.90;
            float emit_val = lookup_3d_chordal(Rt, b_nee, sec_nee, l_idx);
            // Diffuse checkerboard reflectance
            int chk = (int(floor(pf.x * 22.0)) + int(floor(pf.z * 22.0))) & 1;
            float alb = (chk == 0) ? 0.55 : 0.28;
            // Solid angle of tube strip ~ (2*Rt*0.28 * sin_ax) / dist2
            rad = alb * (cos_fl / PI) * emit_val * (2.0 * Rt * 0.28 * sin_ax) / max(dist2, 1e-4) * 3.2;
        }
        xyz_sum += cmf * rad;
    }

    float3 rgb = xyz_to_srgb_linear(xyz_sum / float(g_spp) * 16.0);
    g_fb[pidx] = float4(rgb, 1.0);
}
