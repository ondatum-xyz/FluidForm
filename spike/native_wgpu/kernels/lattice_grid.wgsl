
struct GridCfg { origin: vec4<f32>, step: vec4<f32>, dims: vec4<u32>, misc: vec4<u32> };
@group(0) @binding(0) var<storage, read> P: array<f32>;
@group(0) @binding(1) var<uniform> cfg: GridCfg;
@group(0) @binding(2) var<storage, read_write> dist: array<f32>;
@group(0) @binding(3) var<storage, read_write> owner: array<i32>;

const IR_PI: f32 = 3.14159265358979;

fn ir_hash13(p: vec3<f32>) -> f32 {
    var p3 = fract(p * 0.1031);
    p3 = p3 + dot(p3, p3.yzx + vec3<f32>(33.33));
    return fract((p3.x + p3.y) * p3.z);
}

fn ir_noise(p: vec3<f32>) -> f32 {
    let i = floor(p);
    var f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(mix(ir_hash13(i), ir_hash13(i + vec3<f32>(1.0, 0.0, 0.0)), f.x),
            mix(ir_hash13(i + vec3<f32>(0.0, 1.0, 0.0)), ir_hash13(i + vec3<f32>(1.0, 1.0, 0.0)), f.x), f.y),
        mix(mix(ir_hash13(i + vec3<f32>(0.0, 0.0, 1.0)), ir_hash13(i + vec3<f32>(1.0, 0.0, 1.0)), f.x),
            mix(ir_hash13(i + vec3<f32>(0.0, 1.0, 1.0)), ir_hash13(i + vec3<f32>(1.0, 1.0, 1.0)), f.x), f.y),
        f.z);
}

// Gizmo arrow head: distance in (radial, axial) to its side and base disc
fn ir_gizmo_arrow(radial: f32, axial: f32, h: f32, r: f32) -> f32 {
    let q = vec2<f32>(radial, axial);
    let k = vec2<f32>(-r, h);
    let w = vec2<f32>(q.x - r, q.y);
    let t = clamp(dot(w, k) / dot(k, k), 0.0, 1.0);
    var d = length(q - (vec2<f32>(r, 0.0) + k * t));
    if (q.y < 0.0) {
        if (q.x < r) { d = -q.y; } else { d = length(vec2<f32>(q.x - r, q.y)); }
    }
    return d;
}

// capsule from the origin to b
fn ir_segment(p: vec3<f32>, b: vec3<f32>, r: f32) -> f32 {
    let h = clamp(dot(p, b) / dot(b, b), 0.0, 1.0);
    return length(p - b * h) - r;
}

// cubic smooth min (a fillet over ~k)
fn ir_smin(a: f32, b: f32, k: f32) -> f32 {
    let h = max(k - abs(a - b), 0.0) / k;
    return min(a, b) - h * h * h * k / 6.0;
}

// Quilez's rhombus with half-diagonals b
fn ir_rhombus(p: vec2<f32>, b: vec2<f32>) -> f32 {
    let q = abs(p);
    let nd = b.x * (b.x - 2.0 * q.x) - b.y * (b.y - 2.0 * q.y);
    let h = clamp(nd / dot(b, b), -1.0, 1.0);
    let d = length(q - 0.5 * b * vec2<f32>(1.0 - h, 1.0 + h));
    return d * sign(q.x * b.y + q.y * b.x - b.x * b.y);
}

// |x| with its corner at 0 rounded by a parabola over |x| < e
fn ir_soft_abs(x: f32, e: f32) -> f32 {
    let a = abs(x);
    if (e > 1e-6 && a < e) { return 0.5 * (x * x / max(e, 1e-6) + e); }
    return a;
}

// C round(): halves away from zero (WGSL's round() goes to even)
fn ir_round(x: f32) -> f32 {
    return select(1.0, -1.0, x < 0.0) * floor(abs(x) + 0.5);
}

fn ir_grid_at(base: u32, ny: u32, nz: u32, i: vec3<i32>) -> f32 {
    return P[base + (u32(i.x) * ny + u32(i.y)) * nz + u32(i.z)];
}

fn ir_trilinear(base: u32, ny: u32, nz: u32, i: vec3<i32>, f: vec3<f32>) -> f32 {
    let c00 = mix(ir_grid_at(base, ny, nz, i), ir_grid_at(base, ny, nz, i + vec3<i32>(1, 0, 0)), f.x);
    let c10 = mix(ir_grid_at(base, ny, nz, i + vec3<i32>(0, 1, 0)), ir_grid_at(base, ny, nz, i + vec3<i32>(1, 1, 0)), f.x);
    let c01 = mix(ir_grid_at(base, ny, nz, i + vec3<i32>(0, 0, 1)), ir_grid_at(base, ny, nz, i + vec3<i32>(1, 0, 1)), f.x);
    let c11 = mix(ir_grid_at(base, ny, nz, i + vec3<i32>(0, 1, 1)), ir_grid_at(base, ny, nz, i + vec3<i32>(1, 1, 1)), f.x);
    return mix(mix(c00, c10, f.y), mix(c01, c11, f.y), f.z);
}

// A scene field (grids.Volume, PointCloudField.sample): cell-centred samples over
// lo..hi, smoothstep-trilinear, zero past the edge.
fn ir_volume_at(base: u32, n: vec3<i32>, i: vec3<i32>) -> f32 {
    if (any(i < vec3<i32>(0)) || any(i >= n)) { return 0.0; }
    return P[base + (u32(i.x) * u32(n.y) + u32(i.y)) * u32(n.z) + u32(i.z)];
}

fn ir_volume(base: u32, n: vec3<i32>, lo: vec3<f32>, hi: vec3<f32>, p: vec3<f32>) -> f32 {
    let pg = (p - lo) / (hi - lo) * vec3<f32>(n) - 0.5;
    let bf = floor(pg);
    var f = pg - bf;
    f = f * f * (3.0 - 2.0 * f);
    let i = vec3<i32>(bf);
    let c00 = mix(ir_volume_at(base, n, i), ir_volume_at(base, n, i + vec3<i32>(1, 0, 0)), f.x);
    let c10 = mix(ir_volume_at(base, n, i + vec3<i32>(0, 1, 0)), ir_volume_at(base, n, i + vec3<i32>(1, 1, 0)), f.x);
    let c01 = mix(ir_volume_at(base, n, i + vec3<i32>(0, 0, 1)), ir_volume_at(base, n, i + vec3<i32>(1, 0, 1)), f.x);
    let c11 = mix(ir_volume_at(base, n, i + vec3<i32>(0, 1, 1)), ir_volume_at(base, n, i + vec3<i32>(1, 1, 1)), f.x);
    return mix(mix(c00, c10, f.y), mix(c01, c11, f.y), f.z);
}

// A height map (Displace): (nu, nv) texels at the centres of one tile, bilinear,
// wrapped when rep, else zero outside.
fn ir_height_at(base: u32, nu: i32, nv: i32, rep: bool, i: i32, j: i32) -> f32 {
    var ii = i;
    var jj = j;
    if (rep) {
        ii = ((i % nu) + nu) % nu;
        jj = ((j % nv) + nv) % nv;
    } else if (i < 0 || j < 0 || i >= nu || j >= nv) {
        return 0.0;
    }
    return P[base + u32(ii) * u32(nv) + u32(jj)];
}

fn ir_height(base: u32, nu: i32, nv: i32, rep: bool, u: f32, v: f32) -> f32 {
    let x = u * f32(nu) - 0.5;
    let y = v * f32(nv) - 0.5;
    let fx0 = floor(x);
    let fy0 = floor(y);
    let i = i32(fx0);
    let j = i32(fy0);
    let fx = x - fx0;
    let fy = y - fy0;
    let a = mix(ir_height_at(base, nu, nv, rep, i, j), ir_height_at(base, nu, nv, rep, i + 1, j), fx);
    let c = mix(ir_height_at(base, nu, nv, rep, i, j + 1), ir_height_at(base, nu, nv, rep, i + 1, j + 1), fx);
    return mix(a, c, fy);
}

fn ir_map_cyl(p: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(length(p.xz), atan2(p.z, p.x), p.y);
}

fn ir_map_polar(p: vec3<f32>) -> vec3<f32> {
    let r = length(p);
    return vec3<f32>(r, atan2(p.z, p.x), acos(p.y / (r + 1e-6)));
}

fn ir_gyroid_abc(a: f32, b: f32, c: f32) -> vec4<f32> {
    let sa = sin(a); let ca = cos(a);
    let sb = sin(b); let cb = cos(b);
    let sc = sin(c); let cc = cos(c);
    return vec4<f32>(sa * cb + sb * cc + sc * ca, ca * cb - sc * sa, cb * cc - sa * sb, cc * ca - sb * sc);
}

fn ir_gyroid_planar(p: vec3<f32>, f: f32) -> vec2<f32> {
    let q = ir_gyroid_abc(p.x * f, p.y * f, p.z * f);
    return vec2<f32>(q.x, f * sqrt(q.y * q.y + q.z * q.z + q.w * q.w));
}

fn ir_gyroid_cylindrical(p: vec3<f32>, f: f32, n_theta: f32, axis_floor: f32) -> vec2<f32> {
    let r = length(p.xz);
    let q = ir_gyroid_abc(r * f, n_theta * atan2(p.z, p.x), p.y * f);
    let gt = n_theta / max(r, axis_floor);
    let g = vec3<f32>(q.y * f, q.z * gt, q.w * f);
    return vec2<f32>(q.x, length(g));
}

fn ir_gyroid_spherical(p: vec3<f32>, f: f32, n_theta: f32, m_phi: f32, axis_floor: f32) -> vec2<f32> {
    let rho = length(p) + 1e-6;
    let d_axis = length(p.xz);
    let q = ir_gyroid_abc(rho * f, n_theta * atan2(p.z, p.x), m_phi * atan2(d_axis, p.y));
    let gt = n_theta / max(d_axis, axis_floor);
    let gp = m_phi / rho;
    let g = vec3<f32>(q.y * f, q.z * gt, q.w * gp);
    return vec2<f32>(q.x, length(g));
}

fn ir_ls_gyroid(sp: vec3<f32>) -> f32 {
    return sin(sp.x) * cos(sp.y) + sin(sp.y) * cos(sp.z) + sin(sp.z) * cos(sp.x);
}

fn ir_ls_schwarz_p(sp: vec3<f32>) -> f32 {
    return cos(sp.x) + cos(sp.y) + cos(sp.z);
}

fn ir_ls_schwarz_d(sp: vec3<f32>) -> f32 {
    return sin(sp.x) * sin(sp.y) * sin(sp.z) + sin(sp.x) * cos(sp.y) * cos(sp.z)
         + cos(sp.x) * sin(sp.y) * cos(sp.z) + cos(sp.x) * cos(sp.y) * sin(sp.z);
}

fn ir_ls_lidinoid(sp: vec3<f32>) -> f32 {
    let s = sin(sp);
    let c = cos(sp);
    let c2 = cos(2.0 * sp);
    return 0.5 * (s.x * c.y * c.z + c.x * s.y * c.z + c.x * c.y * s.z)
         - 0.5 * (c2.x * c2.y + c2.y * c2.z + c2.z * c2.x);
}

fn ir_ls_neovius(sp: vec3<f32>) -> f32 {
    let c = cos(sp);
    return 3.0 * (c.x + c.y + c.z) + 4.0 * c.x * c.y * c.z;
}

fn ir_ls_fischer_koch(sp: vec3<f32>) -> f32 {
    let s = sin(sp);
    let c = cos(sp);
    let c2 = cos(2.0 * sp);
    return c2.x * s.y * c.z + c.x * c2.y * s.z + s.x * c.y * c2.z;
}

fn ir_ls_split_p(sp: vec3<f32>) -> f32 {
    let s = sin(sp);
    let c = cos(sp);
    let c2 = cos(2.0 * sp);
    return 1.1 * (sin(2.0 * sp.x) * s.z * c.y + sin(2.0 * sp.y) * s.x * c.z + sin(2.0 * sp.z) * s.y * c.x)
         - 0.2 * (c2.x * c2.y + c2.y * c2.z + c2.z * c2.x)
         - 0.4 * (c2.x + c2.y + c2.z);
}

fn ir_thread_radial(p: vec3<f32>, major_r: f32, pitch: f32, taper: f32, depth: f32) -> f32 {
    let two_pi = 6.283185307179586;
    var phi = atan2(p.z, p.x) - (two_pi / pitch) * p.y;
    phi = phi - two_pi * floor(phi / two_pi + 0.5);
    return length(p.xz) - (major_r + taper * p.y - depth * (abs(phi) / 3.141592653589793));
}

fn ir_sd_thread_external(p: vec3<f32>, major_r: f32, half_len: f32, pitch: f32, taper: f32, depth: f32) -> f32 {
    return max(ir_thread_radial(p, major_r, pitch, taper, depth), abs(p.y) - half_len);
}

fn ir_sd_thread_internal(p: vec3<f32>, major_r: f32, half_len: f32, pitch: f32, taper: f32, depth: f32) -> f32 {
    return max(-ir_thread_radial(p, major_r, pitch, taper, depth), abs(p.y) - half_len);
}

fn ir_sd_round_cone(p: vec3<f32>, r1: f32, r2: f32, h: f32) -> f32 {
    let qy = p.y + h * 0.5;
    let b = (r1 - r2) / h;
    let a = sqrt(max(1.0 - b * b, 0.0));
    let qx = length(p.xz);
    let k = qx * (-b) + qy * a;
    var dist = qx * a + qy * b - r1;
    if (k < 0.0) {
        dist = length(vec2<f32>(qx, qy)) - r1;
    } else if (k > a * h) {
        dist = length(vec2<f32>(qx, qy - h)) - r2;
    }
    return dist;
}

fn ir_sd_cone(p: vec3<f32>, r1: f32, r2: f32, height: f32) -> f32 {
    let q = vec2<f32>(length(p.xz), p.y);
    let h = height * 0.5;
    let k1 = vec2<f32>(r2, h);
    let k2 = vec2<f32>(r2 - r1, 2.0 * h);
    let ca = vec2<f32>(q.x - min(q.x, select(r2, r1, q.y < 0.0)), abs(q.y) - h);
    let cb = q - k1 + k2 * clamp(dot(k1 - q, k2) / dot(k2, k2), 0.0, 1.0);
    let s = select(1.0, -1.0, cb.x < 0.0 && ca.y < 0.0);
    return s * sqrt(min(dot(ca, ca), dot(cb, cb)));
}

fn ir_sd_pyramid(p: vec3<f32>, h: f32, base: f32) -> f32 {
    let b = max(base, 1e-6);
    let inv_b = 1.0 / b;
    let h_n = h * inv_b;
    var px = abs(p.x * inv_b);
    let py = (p.y + h * 0.5) * inv_b;
    var pz = abs(p.z * inv_b);
    let m2 = h_n * h_n + 0.25;
    if (pz > px) {
        let tmp = px;
        px = pz;
        pz = tmp;
    }
    px -= 0.5;
    pz -= 0.5;
    let qx = pz;
    let qy = h_n * py - 0.5 * px;
    let qz = h_n * px + 0.5 * py;
    let s = max(-qx, 0.0);
    let t = clamp((qy - 0.5 * pz) / (m2 + 0.25), 0.0, 1.0);
    let a = m2 * (qx + s) * (qx + s) + qy * qy;
    let bv = m2 * (qx + 0.5 * t) * (qx + 0.5 * t) + (qy - m2 * t) * (qy - m2 * t);
    var d2 = 0.0;
    if (min(qy, -qx * m2 - qy * 0.5) <= 0.0) {
        d2 = min(a, bv);
    }
    var sign_val = 1.0;
    if (max(qz, -py) < 0.0) {
        sign_val = -1.0;
    }
    var d = sqrt((d2 + qz * qz) / m2) * sign_val;
    if (py < 0.0) {
        let mx = max(px, 0.0);
        let mz = max(pz, 0.0);
        d = sqrt(mx * mx + mz * mz + py * py);
    } else if (d < 0.0) {
        d = max(d, -py);
    }
    return d * b;
}

fn ir_sd_hex_prism(p: vec3<f32>, r: f32, height: f32) -> f32 {
    let kx = -0.8660254;
    let ky = 0.5;
    let kz = 0.57735027;
    var qx = abs(p.x);
    var qz = abs(p.z);
    let dot_val = min(kx * qx + ky * qz, 0.0);
    qx = qx - 2.0 * dot_val * kx;
    qz = qz - 2.0 * dot_val * ky;
    let dx = length(vec2<f32>(qx - clamp(qx, -kz * r, kz * r), qz - r)) * select(-1.0, 1.0, qz - r > 0.0);
    return ir_box2(dx, abs(p.y) - height * 0.5);
}

// Distance to the octahedron's edge in the region where `a` is the small axis.
fn ir_oct_edge(a: f32, b: f32, c: f32, s: f32) -> f32 {
    let k = clamp(0.5 * (c - b + s), 0.0, s);
    return length(vec3<f32>(a, b - s + k, c - k));
}

fn ir_sd_octahedron(p: vec3<f32>, s: f32) -> f32 {
    let q = abs(p);
    let m = q.x + q.y + q.z - s;
    var dist = m * 0.57735027;
    if (3.0 * q.x < m) {
        dist = ir_oct_edge(q.x, q.y, q.z, s);
    } else if (3.0 * q.y < m) {
        dist = ir_oct_edge(q.y, q.z, q.x, s);
    } else if (3.0 * q.z < m) {
        dist = ir_oct_edge(q.z, q.x, q.y, s);
    }
    return dist;
}

fn ir_sd_cut_sphere(p: vec3<f32>, r: f32, h: f32) -> f32 {
    let w = sqrt(r * r - h * h);
    let qx = length(p.xz);
    let qy = p.y;
    let s = (h - r) * qx * qx + w * w * (h + r - 2.0 * qy);
    var result = 0.0;
    if (s < 0.0) {
        result = sqrt(qx * qx + qy * qy) - r;
    } else if (qx < w) {
        result = h - qy;
    } else {
        result = sqrt((qx - w) * (qx - w) + (qy - h) * (qy - h));
    }
    return result;
}

// Generated from fluidform.ir.formulas (formula.wgsl_library)
fn ir_box2(dx: f32, dy: f32) -> f32 {
    return min(max(dx, dy), 0.0) + length(vec2<f32>(max(dx, 0.0), max(dy, 0.0)));
}

fn ir_rotate(v: vec3<f32>, q: vec4<f32>) -> vec3<f32> {
    let uv = cross(q.xyz, v);
    let uuv = cross(q.xyz, uv);
    return v + 2.0 * (q.w * uv + uuv);
}

fn ir_sd_torus(p: vec3<f32>, major: f32, minor: f32) -> f32 {
    return length(vec2<f32>(length(p.xz) - major, p.y)) - minor;
}

fn ir_sd_cylinder(p: vec3<f32>, radius: f32, height: f32) -> f32 {
    return ir_box2(length(p.xz) - radius, abs(p.y) - height * 0.5);
}

fn ir_sd_pipe(p: vec3<f32>, height: f32, radius: f32, thickness: f32) -> f32 {
    return ir_box2(abs(length(p.xz) - radius) - thickness * 0.5, abs(p.y) - height * 0.5);
}

fn ir_sd_rounded_box(p: vec3<f32>, half: vec3<f32>, radius: f32) -> f32 {
    let q = abs(p) - half + radius;
    return length(max(q, vec3<f32>(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0) - radius;
}

fn ir_sd_ellipsoid(p: vec3<f32>, r: vec3<f32>) -> f32 {
    let k0 = length(p / r);
    let k1 = length(p / (r * r));
    return k0 * (k0 - 1.0) / k1;
}

fn ir_sd_rounded_cylinder(p: vec3<f32>, ra: f32, rb: f32, height: f32) -> f32 {
    return ir_box2(length(p.xz) - ra + rb, abs(p.y) - height * 0.5 + rb) - rb;
}

fn ir_sd_link(p: vec3<f32>, le: f32, ring: f32, tube: f32) -> f32 {
    let qy = max(abs(p.y) - le, 0.0);
    return length(vec2<f32>(length(vec2<f32>(p.x, qy)) - ring, p.z)) - tube;
}

fn ir_sd_triangular_prism(p: vec3<f32>, hx: f32, height: f32) -> f32 {
    return max(abs(p.z) - height * 0.5, max(abs(p.x) * 0.866025 + p.y * 0.5, -p.y) - hx * 0.5);
}

fn ir_sd_helix(p: vec3<f32>, radius: f32, height: f32, pitch: f32, thickness: f32) -> f32 {
    let angle = atan2(p.z, p.x);
    let k = floor(p.y / pitch - angle / 6.283185307179586 + 0.5);
    let y_dist = p.y - (angle + k * 6.283185307179586) * pitch / 6.283185307179586;
    let d_helix = length(vec2<f32>(length(p.xz) - radius, y_dist)) - thickness;
    return max(d_helix, abs(p.y) - height * 0.5);
}

fn ir_sd_solid_angle(p: vec3<f32>, ra: f32, ang: f32) -> f32 {
    let cx = sin(ang);
    let cy = cos(ang);
    let qx = length(p.xz);
    let l = length(vec2<f32>(qx, p.y)) - ra;
    let dot_qc = clamp(qx * cx + p.y * cy, 0.0, ra);
    let m = length(vec2<f32>(qx - cx * dot_qc, p.y - cy * dot_qc));
    let sgn = select(-1.0, 1.0, cy * qx - cx * p.y > 0.0);
    return max(l, m * sgn);
}

fn ir_sd_cut_hollow_sphere(p: vec3<f32>, r: f32, h: f32, t: f32) -> f32 {
    let w = sqrt(r * r - h * h);
    let qx = length(p.xz);
    return select(abs(length(vec2<f32>(qx, p.y)) - r) - t, length(vec2<f32>(qx - w, p.y - h)) - t, h * qx < w * p.y);
}

fn ir_sd_death_star(p: vec3<f32>, ra: f32, rb: f32, d: f32) -> f32 {
    let t0 = ra * ra;
    let a = (t0 - rb * rb + d * d) / (2.0 * d);
    let b = sqrt(max(t0 - a * a, 0.0));
    let py = length(p.yz);
    let carved = max(length(vec2<f32>(p.x, py)) - ra, -(length(vec2<f32>(p.x - d, py)) - rb));
    return select(carved, length(vec2<f32>(p.x - a, py - b)), p.x * b - py * a > d * max(b - py, 0.0));
}

fn ir_sd_vesica(p: vec3<f32>, r: f32, d: f32) -> f32 {
    let b = sqrt(max(r * r - d * d, 0.0));
    let qx = length(p.xz);
    let t0 = p.y - b;
    return select(length(vec2<f32>(qx + d, p.y)) - r, length(vec2<f32>(qx, t0)), t0 * d > qx * b);
}

fn ir_union(d1: f32, d2: f32, k: f32) -> f32 {
    let h = clamp(0.5 + 0.5 * (d2 - d1) / k, 0.0, 1.0);
    return select(min(d1, d2), mix(d2, d1, h) - k * h * (1.0 - h), k > 0.0);
}

fn ir_subtract(d1: f32, d2: f32, k: f32) -> f32 {
    let t0 = -d2;
    let h = clamp(0.5 - 0.5 * (d1 + d2) / k, 0.0, 1.0);
    return select(max(d1, t0), mix(d1, t0, h) + k * h * (1.0 - h), k > 0.0);
}

fn ir_intersect(d1: f32, d2: f32, k: f32) -> f32 {
    let h = clamp(0.5 - 0.5 * (d2 - d1) / k, 0.0, 1.0);
    return select(max(d1, d2), mix(d2, d1, h) + k * h * (1.0 - h), k > 0.0);
}

fn ir_transform(p: vec3<f32>, center: vec3<f32>, quat: vec4<f32>) -> vec3<f32> {
    return ir_rotate(p - center, vec4<f32>(-quat.xyz, quat.w));
}

fn ir_n2(p: vec3<f32>, b: u32) -> f32 {
    let d = abs(p) - vec3<f32>(P[b + 8u], P[b + 9u], P[b + 10u]);
    return length(max(d, vec3<f32>(0.0))) + min(max(d.x, max(d.y, d.z)), 0.0);
}

fn ir_n1(p: vec3<f32>, b: u32) -> f32 { return ir_n2(ir_transform(p, vec3<f32>(P[b + 1u], P[b + 2u], P[b + 3u]), vec4<f32>(P[b + 4u], P[b + 5u], P[b + 6u], P[b + 7u])), b); }

fn ir_n4(p: vec3<f32>, b: u32) -> f32 {
    let pm = p;
    let freq = 2.0 * IR_PI / P[b + 18u];
    let val = ir_ls_gyroid(pm * freq);
    return 0.5 * (abs(val) - P[b + 19u]) / (freq * (1.0));
}

fn ir_n3(p: vec3<f32>, b: u32) -> f32 { return ir_n4(ir_transform(p, vec3<f32>(P[b + 11u], P[b + 12u], P[b + 13u]), vec4<f32>(P[b + 14u], P[b + 15u], P[b + 16u], P[b + 17u])), b); }

fn ir_n0(p: vec3<f32>, b: u32) -> f32 { return ir_intersect(ir_n1(p, b), ir_n3(p, b), P[b + 0u]); }

fn ir_sdf(p: vec3<f32>, b: u32) -> f32 { return ir_n0(p, b); }

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 64u;
    if (i >= cfg.misc.y) { return; }
    let c = cfg.misc.z + i;
    let nyz = cfg.dims.y * cfg.dims.z;
    let ix = c / nyz;
    let r = c - ix * nyz;
    let iy = r / cfg.dims.z;
    let iz = r - iy * cfg.dims.z;
    // fma rounds once, so p is origin + index * step worked out exactly and rounded to
    // f32, bit for bit the float64 points the NumPy and point paths evaluate (where the
    // backend fuses it, as Metal does; WGSL allows an unfused fma, within an ulp).
    let p = fma(vec3<f32>(f32(ix), f32(iy), f32(iz)), cfg.step.xyz, cfg.origin.xyz);
    let d = ir_sdf(p, 0u);
    let first = cfg.misc.w != 0u;
    let cur = select(dist[i], 1e10, first);
    if (d < cur) {
        dist[i] = d;
        owner[i] = i32(cfg.misc.x);
    } else if (first) {
        dist[i] = 1e10;
        owner[i] = -1;
    }
}
