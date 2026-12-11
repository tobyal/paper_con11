
// Live RTX A6000 3D Spectral Path Tracer for a Complex Curved S-Bend + Y-Branched
// Variable-Radius Glass Discharge Tube Network!
// Compares FOUR live GPU modes on the EXACT same 3D curved/branched tube geometry:
//   mode 0: Phase I View- & Radius-Independent Approx
//   mode 1: Phase II Fixed-Radius 2D Directional Chordal LUT
//   mode 2: Proposed Phase IV 3D Parametric Directional Chordal LUT (10x10x8x128 = 400 KB, O(1)!)
//   mode 3: Direct 16-Step On-the-Fly Cylindrical RTE GPU Ray-Marching (Exact GPU Reference!)

static const float PI = 3.14159265359;

StructuredBuffer<float> g_chordal_3d;   // [10 x 10 x 8 x 128] = 102,400 floats (400 KB)
// For Mode 3 (Direct 16-step GPU ray-march): radial profiles kappa(R_idx, r_idx, lam_idx) & B(R_idx, r_idx, lam_idx)
StructuredBuffer<float> g_rad_kappa;    // [10 x 32 x 128]
StructuredBuffer<float> g_rad_B;        // [10 x 32 x 128]
StructuredBuffer<float4> g_cie_xyz;     // [128]
StructuredBuffer<float4> g_seg_a;       // [N_seg] (ax, ay, az, ra)
StructuredBuffer<float4> g_seg_b;       // [N_seg] (bx, by, bz, rb)
RWStructuredBuffer<float4> g_fb;        // [W * H]

uniform uint g_W;
uniform uint g_H;
uniform uint g_spp;
uniform uint g_mode;
uniform uint g_n_segs;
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

float lookup_3d_chordal(float R_local, float b_frac, float sec_th, int l_idx, uint mode) {
    float uR = (mode == 2u) ? ((log(clamp(R_local, 0.0020, 0.0075)) - log(0.0020)) / (log(0.0075) - log(0.0020)) * 9.0) : 5.0;
    float ub = (mode == 0u) ? 0.0 : (clamp(b_frac, 0.0, 0.94) / 0.94 * 9.0);
    float us = (mode == 0u) ? 0.0 : (log(clamp(sec_th, 1.0, 4.15)) / log(4.15) * 7.0);

    int r0 = clamp(int(floor(uR)), 0, 8); float wr = clamp(uR - float(r0), 0.0, 1.0);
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

// Mode 3: Direct 16-Step Exponential Cylindrical RTE Ray-March on GPU!
float direct_16step_rte(float R_local, float b_frac, float sec_th, int l_idx) {
    float uR = (log(clamp(R_local, 0.0020, 0.0075)) - log(0.0020)) / (log(0.0075) - log(0.0020)) * 9.0;
    int r0 = clamp(int(floor(uR)), 0, 8); float wr = clamp(uR - float(r0), 0.0, 1.0);
    float b = clamp(b_frac, 0.0, 0.96) * R_local;
    float Lh = sqrt(max(R_local * R_local - b * b, 1e-10));
    float ds = (2.0 * Lh * clamp(sec_th, 1.0, 4.15)) / 16.0;
    float I_ray = 0.0;
    for (int k = 0; k < 16; ++k) {
        float s_u = -1.0 + (float(k) + 0.5) * (2.0 / 16.0);
        float r_norm = sqrt(b * b + (s_u * Lh) * (s_u * Lh)) / max(R_local, 1e-5);
        int ri = clamp(int(r_norm * 31.0), 0, 31);
        int idx0 = ((r0 * 32 + ri) * 128) + l_idx;
        int idx1 = (((r0 + 1) * 32 + ri) * 128) + l_idx;
        float kap = lerp(g_rad_kappa[idx0], g_rad_kappa[idx1], wr);
        float Bv  = lerp(g_rad_B[idx0], g_rad_B[idx1], wr);
        float tr = exp(-min(kap * ds, 80.0));
        I_ray = I_ray * tr + Bv * (1.0 - tr);
    }
    return I_ray;
}

float eval_tube_radiance(float R_local, float b_frac, float sec_th, int l_idx) {
    if (g_mode == 3u) return direct_16step_rte(R_local, b_frac, sec_th, l_idx);
    return lookup_3d_chordal(R_local, b_frac, sec_th, l_idx, g_mode);
}

// Evaluate SDF & closest segment metadata for the curved/branched 3D capsule network!
float eval_network_sdf(float3 p, out float3 best_a, out float3 best_b, out float best_R) {
    float d_min = 1e9;
    best_a = float3(0); best_b = float3(1, 0, 0); best_R = 0.005;
    for (uint i = 0u; i < g_n_segs; ++i) {
        float4 sa = g_seg_a[i];
        float4 sb = g_seg_b[i];
        float3 pa = p - sa.xyz;
        float3 ba = sb.xyz - sa.xyz;
        float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-12), 0.0, 1.0);
        float r_loc = lerp(sa.w, sb.w, h);
        float d = length(pa - ba * h) - r_loc;
        if (d < d_min) {
            d_min = d;
            best_a = sa.xyz;
            best_b = sb.xyz;
            best_R = r_loc;
        }
    }
    return d_min;
}

bool intersect_network(float3 ro, float3 rd, out float t_hit, out float R_loc, out float b_frac, out float sec_th) {
    // Bounding sphere around network centered at (0, 0.065, 0), R_bound = 0.22 m
    float3 oc = ro - float3(0.0, 0.065, 0.0);
    float b_sp = dot(oc, rd);
    float c_sp = dot(oc, oc) - 0.22 * 0.22;
    float disc = b_sp * b_sp - c_sp;
    if (disc < 0.0) { t_hit = 0; R_loc = 0.005; b_frac = 0; sec_th = 1; return false; }
    float sq = sqrt(disc);
    float t = max(-b_sp - sq, 0.001);
    float t_max = -b_sp + sq;
    if (t_max <= t) { t_hit = 0; R_loc = 0.005; b_frac = 0; sec_th = 1; return false; }

    for (int step = 0; step < 36; ++step) {
        float3 p = ro + t * rd;
        float3 ba_p; float3 bb_p; float r_l;
        float d = eval_network_sdf(p, ba_p, bb_p, r_l);
        if (d < 0.00018) {
            // Exact closest approach between ray (ro, rd) and local segment axis (ba_p, tang)!
            float3 tang = normalize(bb_p - ba_p);
            float cos_ang = dot(rd, tang);
            float sin_ang = sqrt(max(1.0 - cos_ang * cos_ang, 0.058));
            sec_th = 1.0 / sin_ang;
            // Distance between skew lines (ro, rd) and (ba_p, tang) = exact impact parameter b!
            float3 n_perp = cross(rd, tang);
            float n_len = length(n_perp);
            float b_dist = (n_len > 1e-5) ? abs(dot(ro - ba_p, n_perp)) / n_len : 0.0;
            t_hit = t;
            R_loc = r_l;
            b_frac = clamp(b_dist / max(r_l, 1e-5), 0.0, 0.94);
            return true;
        }
        t += max(d * 0.85, 0.0008);
        if (t > t_max) break;
    }
    t_hit = 0; R_loc = 0.005; b_frac = 0; sec_th = 1;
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
void render_curved_network(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= g_W || tid.y >= g_H) return;
    uint pidx = tid.y * g_W + tid.x;
    uint rng = (pidx * 1664525u + g_mode * 1013904223u + 97u) | 1u;
    float aspect = float(g_W) / float(g_H);

    float3 xyz_sum = float3(0.0);
    for (uint s = 0u; s < g_spp; ++s) {
        float u = ((float(tid.x) + rnd(rng)) / float(g_W) * 2.0 - 1.0) * aspect * g_fov_tan;
        float v = (1.0 - (float(tid.y) + rnd(rng)) / float(g_H) * 2.0) * g_fov_tan;
        float3 rd = normalize(g_cam_fwd + u * g_cam_right + v * g_cam_up);
        float3 ro = g_cam_pos;

        int l_idx = clamp(int(rnd(rng) * 128.0), 0, 127);
        float3 cmf = g_cie_xyz[l_idx].xyz;

        float t_net, R_loc, b_f, sec_t;
        bool hit_n = intersect_network(ro, rd, t_net, R_loc, b_f, sec_t);
        float t_fl = (rd.y < -1e-5) ? (-ro.y / rd.y) : 1e9;
        bool hit_fl = (t_fl > 0.001 && t_fl < 3.0);

        float rad = 0.0;
        if (hit_n && (!hit_fl || t_net < t_fl)) {
            rad = eval_tube_radiance(R_loc, b_f, sec_t, l_idx);
        } else if (hit_fl) {
            float3 pf = ro + t_fl * rd;
            // Pick random segment of the curved/branched network for NEE floor lighting!
            uint si = min(uint(rnd(rng) * float(g_n_segs)), g_n_segs - 1u);
            float4 sa = g_seg_a[si]; float4 sb = g_seg_b[si];
            float h = rnd(rng);
            float3 pt = lerp(sa.xyz, sb.xyz, h);
            float Rt = lerp(sa.w, sb.w, h);
            float3 tang = normalize(sb.xyz - sa.xyz);
            float seg_len = length(sb.xyz - sa.xyz);
            float3 Lvec = pt - pf;
            float d2 = dot(Lvec, Lvec);
            float3 Ldir = Lvec / sqrt(max(d2, 1e-8));
            float cos_fl = max(Ldir.y, 0.0);
            float sin_ax = sqrt(max(1.0 - dot(Ldir, tang) * dot(Ldir, tang), 0.058));
            float emit_val = eval_tube_radiance(Rt, rnd(rng) * 0.90, 1.0 / sin_ax, l_idx);
            int chk = (int(floor(pf.x * 24.0)) + int(floor(pf.z * 24.0))) & 1;
            float alb = (chk == 0) ? 0.52 : 0.25;
            rad = alb * (cos_fl / PI) * emit_val * (2.0 * Rt * seg_len * float(g_n_segs) * sin_ax) / max(d2, 1e-4) * 2.2;
        }
        xyz_sum += cmf * rad;
    }
    g_fb[pidx] = float4(xyz_to_srgb_linear(xyz_sum / float(g_spp) * 16.0), 1.0);
}
