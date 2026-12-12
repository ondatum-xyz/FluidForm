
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

fn ir_n50(p: vec3<f32>, b: u32) -> f32 { return length(p) - P[b + 56u]; }

fn ir_n49(p: vec3<f32>, b: u32) -> f32 { return ir_n50(ir_transform(p, vec3<f32>(P[b + 49u], P[b + 50u], P[b + 51u]), vec4<f32>(P[b + 52u], P[b + 53u], P[b + 54u], P[b + 55u])), b); }

fn ir_n52(p: vec3<f32>, b: u32) -> f32 {
    let d = abs(p) - vec3<f32>(P[b + 64u], P[b + 65u], P[b + 66u]);
    return length(max(d, vec3<f32>(0.0))) + min(max(d.x, max(d.y, d.z)), 0.0);
}

fn ir_n51(p: vec3<f32>, b: u32) -> f32 { return ir_n52(ir_transform(p, vec3<f32>(P[b + 57u], P[b + 58u], P[b + 59u]), vec4<f32>(P[b + 60u], P[b + 61u], P[b + 62u], P[b + 63u])), b); }

fn ir_n48(p: vec3<f32>, b: u32) -> f32 { return ir_union(ir_n49(p, b), ir_n51(p, b), P[b + 48u]); }

fn ir_n54(p: vec3<f32>, b: u32) -> f32 { return length(p) - P[b + 74u]; }

fn ir_n53(p: vec3<f32>, b: u32) -> f32 { return ir_n54(ir_transform(p, vec3<f32>(P[b + 67u], P[b + 68u], P[b + 69u]), vec4<f32>(P[b + 70u], P[b + 71u], P[b + 72u], P[b + 73u])), b); }

fn ir_n47(p: vec3<f32>, b: u32) -> f32 { return ir_union(ir_n48(p, b), ir_n53(p, b), P[b + 47u]); }

fn ir_n56(p: vec3<f32>, b: u32) -> f32 {
    let d = abs(p) - vec3<f32>(P[b + 82u], P[b + 83u], P[b + 84u]);
    return length(max(d, vec3<f32>(0.0))) + min(max(d.x, max(d.y, d.z)), 0.0);
}

fn ir_n55(p: vec3<f32>, b: u32) -> f32 { return ir_n56(ir_transform(p, vec3<f32>(P[b + 75u], P[b + 76u], P[b + 77u]), vec4<f32>(P[b + 78u], P[b + 79u], P[b + 80u], P[b + 81u])), b); }

fn ir_n46(p: vec3<f32>, b: u32) -> f32 { return ir_union(ir_n47(p, b), ir_n55(p, b), P[b + 46u]); }

fn ir_n58(p: vec3<f32>, b: u32) -> f32 { return length(p) - P[b + 92u]; }

fn ir_n57(p: vec3<f32>, b: u32) -> f32 { return ir_n58(ir_transform(p, vec3<f32>(P[b + 85u], P[b + 86u], P[b + 87u]), vec4<f32>(P[b + 88u], P[b + 89u], P[b + 90u], P[b + 91u])), b); }

fn ir_n45(p: vec3<f32>, b: u32) -> f32 { return ir_union(ir_n46(p, b), ir_n57(p, b), P[b + 45u]); }

fn ir_n60(p: vec3<f32>, b: u32) -> f32 {
    let d = abs(p) - vec3<f32>(P[b + 100u], P[b + 101u], P[b + 102u]);
    return length(max(d, vec3<f32>(0.0))) + min(max(d.x, max(d.y, d.z)), 0.0);
}

fn ir_n59(p: vec3<f32>, b: u32) -> f32 { return ir_n60(ir_transform(p, vec3<f32>(P[b + 93u], P[b + 94u], P[b + 95u]), vec4<f32>(P[b + 96u], P[b + 97u], P[b + 98u], P[b + 99u])), b); }

fn ir_n44(p: vec3<f32>, b: u32) -> f32 { return ir_union(ir_n45(p, b), ir_n59(p, b), P[b + 44u]); }

fn ir_n62(p: vec3<f32>, b: u32) -> f32 { return length(p) - P[b + 110u]; }

fn ir_n61(p: vec3<f32>, b: u32) -> f32 { return ir_n62(ir_transform(p, vec3<f32>(P[b + 103u], P[b + 104u], P[b + 105u]), vec4<f32>(P[b + 106u], P[b + 107u], P[b + 108u], P[b + 109u])), b); }

fn ir_n43(p: vec3<f32>, b: u32) -> f32 { return ir_union(ir_n44(p, b), ir_n61(p, b), P[b + 43u]); }

fn ir_n64(p: vec3<f32>, b: u32) -> f32 {
    let d = abs(p) - vec3<f32>(P[b + 118u], P[b + 119u], P[b + 120u]);
    return length(max(d, vec3<f32>(0.0))) + min(max(d.x, max(d.y, d.z)), 0.0);
}

fn ir_n63(p: vec3<f32>, b: u32) -> f32 { return ir_n64(ir_transform(p, vec3<f32>(P[b + 111u], P[b + 112u], P[b + 113u]), vec4<f32>(P[b + 114u], P[b + 115u], P[b + 116u], P[b + 117u])), b); }

fn ir_n42(p: vec3<f32>, b: u32) -> f32 { return ir_union(ir_n43(p, b), ir_n63(p, b), P[b + 42u]); }

fn ir_n66(p: vec3<f32>, b: u32) -> f32 { return length(p) - P[b + 128u]; }

fn ir_n65(p: vec3<f32>, b: u32) -> f32 { return ir_n66(ir_transform(p, vec3<f32>(P[b + 121u], P[b + 122u], P[b + 123u]), vec4<f32>(P[b + 124u], P[b + 125u], P[b + 126u], P[b + 127u])), b); }

fn ir_n41(p: vec3<f32>, b: u32) -> f32 { return ir_union(ir_n42(p, b), ir_n65(p, b), P[b + 41u]); }

fn ir_n68(p: vec3<f32>, b: u32) -> f32 {
    let d = abs(p) - vec3<f32>(P[b + 136u], P[b + 137u], P[b + 138u]);
    return length(max(d, vec3<f32>(0.0))) + min(max(d.x, max(d.y, d.z)), 0.0);
}

fn ir_n67(p: vec3<f32>, b: u32) -> f32 { return ir_n68(ir_transform(p, vec3<f32>(P[b + 129u], P[b + 130u], P[b + 131u]), vec4<f32>(P[b + 132u], P[b + 133u], P[b + 134u], P[b + 135u])), b); }

fn ir_n40(p: vec3<f32>, b: u32) -> f32 { return ir_union(ir_n41(p, b), ir_n67(p, b), P[b + 40u]); }

fn ir_n70(p: vec3<f32>, b: u32) -> f32 { return length(p) - P[b + 146u]; }

fn ir_n69(p: vec3<f32>, b: u32) -> f32 { return ir_n70(ir_transform(p, vec3<f32>(P[b + 139u], P[b + 140u], P[b + 141u]), vec4<f32>(P[b + 142u], P[b + 143u], P[b + 144u], P[b + 145u])), b); }

fn ir_n39(p: vec3<f32>, b: u32) -> f32 { return ir_union(ir_n40(p, b), ir_n69(p, b), P[b + 39u]); }

fn ir_n72(p: vec3<f32>, b: u32) -> f32 {
    let d = abs(p) - vec3<f32>(P[b + 154u], P[b + 155u], P[b + 156u]);
    return length(max(d, vec3<f32>(0.0))) + min(max(d.x, max(d.y, d.z)), 0.0);
}

fn ir_n71(p: vec3<f32>, b: u32) -> f32 { return ir_n72(ir_transform(p, vec3<f32>(P[b + 147u], P[b + 148u], P[b + 149u]), vec4<f32>(P[b + 150u], P[b + 151u], P[b + 152u], P[b + 153u])), b); }

fn ir_n38(p: vec3<f32>, b: u32) -> f32 { return ir_union(ir_n39(p, b), ir_n71(p, b), P[b + 38u]); }

fn ir_n74(p: vec3<f32>, b: u32) -> f32 { return length(p) - P[b + 164u]; }

fn ir_n73(p: vec3<f32>, b: u32) -> f32 { return ir_n74(ir_transform(p, vec3<f32>(P[b + 157u], P[b + 158u], P[b + 159u]), vec4<f32>(P[b + 160u], P[b + 161u], P[b + 162u], P[b + 163u])), b); }

fn ir_n37(p: vec3<f32>, b: u32) -> f32 { return ir_union(ir_n38(p, b), ir_n73(p, b), P[b + 37u]); }

fn ir_n76(p: vec3<f32>, b: u32) -> f32 {
    let d = abs(p) - vec3<f32>(P[b + 172u], P[b + 173u], P[b + 174u]);
    return length(max(d, vec3<f32>(0.0))) + min(max(d.x, max(d.y, d.z)), 0.0);
}

fn ir_n75(p: vec3<f32>, b: u32) -> f32 { return ir_n76(ir_transform(p, vec3<f32>(P[b + 165u], P[b + 166u], P[b + 167u]), vec4<f32>(P[b + 168u], P[b + 169u], P[b + 170u], P[b + 171u])), b); }

fn ir_n36(p: vec3<f32>, b: u32) -> f32 { return ir_union(ir_n37(p, b), ir_n75(p, b), P[b + 36u]); }

fn ir_n78(p: vec3<f32>, b: u32) -> f32 { return length(p) - P[b + 182u]; }

fn ir_n77(p: vec3<f32>, b: u32) -> f32 { return ir_n78(ir_transform(p, vec3<f32>(P[b + 175u], P[b + 176u], P[b + 177u]), vec4<f32>(P[b + 178u], P[b + 179u], P[b + 180u], P[b + 181u])), b); }

fn ir_n35(p: vec3<f32>, b: u32) -> f32 { return ir_union(ir_n36(p, b), ir_n77(p, b), P[b + 35u]); }

fn ir_n80(p: vec3<f32>, b: u32) -> f32 {
    let d = abs(p) - vec3<f32>(P[b + 190u], P[b + 191u], P[b + 192u]);
    return length(max(d, vec3<f32>(0.0))) + min(max(d.x, max(d.y, d.z)), 0.0);
}

fn ir_n79(p: vec3<f32>, b: u32) -> f32 { return ir_n80(ir_transform(p, vec3<f32>(P[b + 183u], P[b + 184u], P[b + 185u]), vec4<f32>(P[b + 186u], P[b + 187u], P[b + 188u], P[b + 189u])), b); }

fn ir_n34(p: vec3<f32>, b: u32) -> f32 { return ir_union(ir_n35(p, b), ir_n79(p, b), P[b + 34u]); }

fn ir_n82(p: vec3<f32>, b: u32) -> f32 { return length(p) - P[b + 200u]; }

fn ir_n81(p: vec3<f32>, b: u32) -> f32 { return ir_n82(ir_transform(p, vec3<f32>(P[b + 193u], P[b + 194u], P[b + 195u]), vec4<f32>(P[b + 196u], P[b + 197u], P[b + 198u], P[b + 199u])), b); }

fn ir_n33(p: vec3<f32>, b: u32) -> f32 { return ir_union(ir_n34(p, b), ir_n81(p, b), P[b + 33u]); }

fn ir_n84(p: vec3<f32>, b: u32) -> f32 {
    let d = abs(p) - vec3<f32>(P[b + 208u], P[b + 209u], P[b + 210u]);
    return length(max(d, vec3<f32>(0.0))) + min(max(d.x, max(d.y, d.z)), 0.0);
}

fn ir_n83(p: vec3<f32>, b: u32) -> f32 { return ir_n84(ir_transform(p, vec3<f32>(P[b + 201u], P[b + 202u], P[b + 203u]), vec4<f32>(P[b + 204u], P[b + 205u], P[b + 206u], P[b + 207u])), b); }

fn ir_n32(p: vec3<f32>, b: u32) -> f32 { return ir_union(ir_n33(p, b), ir_n83(p, b), P[b + 32u]); }

fn ir_n86(p: vec3<f32>, b: u32) -> f32 { return length(p) - P[b + 218u]; }

fn ir_n85(p: vec3<f32>, b: u32) -> f32 { return ir_n86(ir_transform(p, vec3<f32>(P[b + 211u], P[b + 212u], P[b + 213u]), vec4<f32>(P[b + 214u], P[b + 215u], P[b + 216u], P[b + 217u])), b); }

fn ir_n31(p: vec3<f32>, b: u32) -> f32 { return ir_union(ir_n32(p, b), ir_n85(p, b), P[b + 31u]); }

fn ir_n88(p: vec3<f32>, b: u32) -> f32 {
    let d = abs(p) - vec3<f32>(P[b + 226u], P[b + 227u], P[b + 228u]);
    return length(max(d, vec3<f32>(0.0))) + min(max(d.x, max(d.y, d.z)), 0.0);
}

fn ir_n87(p: vec3<f32>, b: u32) -> f32 { return ir_n88(ir_transform(p, vec3<f32>(P[b + 219u], P[b + 220u], P[b + 221u]), vec4<f32>(P[b + 222u], P[b + 223u], P[b + 224u], P[b + 225u])), b); }

fn ir_n30(p: vec3<f32>, b: u32) -> f32 { return ir_union(ir_n31(p, b), ir_n87(p, b), P[b + 30u]); }

fn ir_n90(p: vec3<f32>, b: u32) -> f32 { return length(p) - P[b + 236u]; }

fn ir_n89(p: vec3<f32>, b: u32) -> f32 { return ir_n90(ir_transform(p, vec3<f32>(P[b + 229u], P[b + 230u], P[b + 231u]), vec4<f32>(P[b + 232u], P[b + 233u], P[b + 234u], P[b + 235u])), b); }

fn ir_n29(p: vec3<f32>, b: u32) -> f32 { return ir_union(ir_n30(p, b), ir_n89(p, b), P[b + 29u]); }

fn ir_n92(p: vec3<f32>, b: u32) -> f32 {
    let d = abs(p) - vec3<f32>(P[b + 244u], P[b + 245u], P[b + 246u]);
    return length(max(d, vec3<f32>(0.0))) + min(max(d.x, max(d.y, d.z)), 0.0);
}

fn ir_n91(p: vec3<f32>, b: u32) -> f32 { return ir_n92(ir_transform(p, vec3<f32>(P[b + 237u], P[b + 238u], P[b + 239u]), vec4<f32>(P[b + 240u], P[b + 241u], P[b + 242u], P[b + 243u])), b); }

fn ir_n28(p: vec3<f32>, b: u32) -> f32 { return ir_union(ir_n29(p, b), ir_n91(p, b), P[b + 28u]); }

fn ir_n94(p: vec3<f32>, b: u32) -> f32 { return length(p) - P[b + 254u]; }

fn ir_n93(p: vec3<f32>, b: u32) -> f32 { return ir_n94(ir_transform(p, vec3<f32>(P[b + 247u], P[b + 248u], P[b + 249u]), vec4<f32>(P[b + 250u], P[b + 251u], P[b + 252u], P[b + 253u])), b); }

fn ir_n27(p: vec3<f32>, b: u32) -> f32 { return ir_union(ir_n28(p, b), ir_n93(p, b), P[b + 27u]); }

fn ir_n96(p: vec3<f32>, b: u32) -> f32 {
    let d = abs(p) - vec3<f32>(P[b + 262u], P[b + 263u], P[b + 264u]);
    return length(max(d, vec3<f32>(0.0))) + min(max(d.x, max(d.y, d.z)), 0.0);
}

fn ir_n95(p: vec3<f32>, b: u32) -> f32 { return ir_n96(ir_transform(p, vec3<f32>(P[b + 255u], P[b + 256u], P[b + 257u]), vec4<f32>(P[b + 258u], P[b + 259u], P[b + 260u], P[b + 261u])), b); }

fn ir_n26(p: vec3<f32>, b: u32) -> f32 { return ir_union(ir_n27(p, b), ir_n95(p, b), P[b + 26u]); }

fn ir_n98(p: vec3<f32>, b: u32) -> f32 { return length(p) - P[b + 272u]; }

fn ir_n97(p: vec3<f32>, b: u32) -> f32 { return ir_n98(ir_transform(p, vec3<f32>(P[b + 265u], P[b + 266u], P[b + 267u]), vec4<f32>(P[b + 268u], P[b + 269u], P[b + 270u], P[b + 271u])), b); }

fn ir_n25(p: vec3<f32>, b: u32) -> f32 { return ir_union(ir_n26(p, b), ir_n97(p, b), P[b + 25u]); }

fn ir_n100(p: vec3<f32>, b: u32) -> f32 {
    let d = abs(p) - vec3<f32>(P[b + 280u], P[b + 281u], P[b + 282u]);
    return length(max(d, vec3<f32>(0.0))) + min(max(d.x, max(d.y, d.z)), 0.0);
}

fn ir_n99(p: vec3<f32>, b: u32) -> f32 { return ir_n100(ir_transform(p, vec3<f32>(P[b + 273u], P[b + 274u], P[b + 275u]), vec4<f32>(P[b + 276u], P[b + 277u], P[b + 278u], P[b + 279u])), b); }

fn ir_n24(p: vec3<f32>, b: u32) -> f32 { return ir_union(ir_n25(p, b), ir_n99(p, b), P[b + 24u]); }

fn ir_n102(p: vec3<f32>, b: u32) -> f32 { return length(p) - P[b + 290u]; }

fn ir_n101(p: vec3<f32>, b: u32) -> f32 { return ir_n102(ir_transform(p, vec3<f32>(P[b + 283u], P[b + 284u], P[b + 285u]), vec4<f32>(P[b + 286u], P[b + 287u], P[b + 288u], P[b + 289u])), b); }

fn ir_n23(p: vec3<f32>, b: u32) -> f32 { return ir_union(ir_n24(p, b), ir_n101(p, b), P[b + 23u]); }

fn ir_n104(p: vec3<f32>, b: u32) -> f32 {
    let d = abs(p) - vec3<f32>(P[b + 298u], P[b + 299u], P[b + 300u]);
    return length(max(d, vec3<f32>(0.0))) + min(max(d.x, max(d.y, d.z)), 0.0);
}

fn ir_n103(p: vec3<f32>, b: u32) -> f32 { return ir_n104(ir_transform(p, vec3<f32>(P[b + 291u], P[b + 292u], P[b + 293u]), vec4<f32>(P[b + 294u], P[b + 295u], P[b + 296u], P[b + 297u])), b); }

fn ir_n22(p: vec3<f32>, b: u32) -> f32 { return ir_union(ir_n23(p, b), ir_n103(p, b), P[b + 22u]); }

fn ir_n106(p: vec3<f32>, b: u32) -> f32 { return length(p) - P[b + 308u]; }

fn ir_n105(p: vec3<f32>, b: u32) -> f32 { return ir_n106(ir_transform(p, vec3<f32>(P[b + 301u], P[b + 302u], P[b + 303u]), vec4<f32>(P[b + 304u], P[b + 305u], P[b + 306u], P[b + 307u])), b); }

fn ir_n21(p: vec3<f32>, b: u32) -> f32 { return ir_union(ir_n22(p, b), ir_n105(p, b), P[b + 21u]); }

fn ir_n108(p: vec3<f32>, b: u32) -> f32 {
    let d = abs(p) - vec3<f32>(P[b + 316u], P[b + 317u], P[b + 318u]);
    return length(max(d, vec3<f32>(0.0))) + min(max(d.x, max(d.y, d.z)), 0.0);
}

fn ir_n107(p: vec3<f32>, b: u32) -> f32 { return ir_n108(ir_transform(p, vec3<f32>(P[b + 309u], P[b + 310u], P[b + 311u]), vec4<f32>(P[b + 312u], P[b + 313u], P[b + 314u], P[b + 315u])), b); }

fn ir_n20(p: vec3<f32>, b: u32) -> f32 { return ir_union(ir_n21(p, b), ir_n107(p, b), P[b + 20u]); }

fn ir_n110(p: vec3<f32>, b: u32) -> f32 { return length(p) - P[b + 326u]; }

fn ir_n109(p: vec3<f32>, b: u32) -> f32 { return ir_n110(ir_transform(p, vec3<f32>(P[b + 319u], P[b + 320u], P[b + 321u]), vec4<f32>(P[b + 322u], P[b + 323u], P[b + 324u], P[b + 325u])), b); }

fn ir_n19(p: vec3<f32>, b: u32) -> f32 { return ir_union(ir_n20(p, b), ir_n109(p, b), P[b + 19u]); }

fn ir_n112(p: vec3<f32>, b: u32) -> f32 {
    let d = abs(p) - vec3<f32>(P[b + 334u], P[b + 335u], P[b + 336u]);
    return length(max(d, vec3<f32>(0.0))) + min(max(d.x, max(d.y, d.z)), 0.0);
}

fn ir_n111(p: vec3<f32>, b: u32) -> f32 { return ir_n112(ir_transform(p, vec3<f32>(P[b + 327u], P[b + 328u], P[b + 329u]), vec4<f32>(P[b + 330u], P[b + 331u], P[b + 332u], P[b + 333u])), b); }

fn ir_n18(p: vec3<f32>, b: u32) -> f32 { return ir_union(ir_n19(p, b), ir_n111(p, b), P[b + 18u]); }

fn ir_n114(p: vec3<f32>, b: u32) -> f32 { return length(p) - P[b + 344u]; }

fn ir_n113(p: vec3<f32>, b: u32) -> f32 { return ir_n114(ir_transform(p, vec3<f32>(P[b + 337u], P[b + 338u], P[b + 339u]), vec4<f32>(P[b + 340u], P[b + 341u], P[b + 342u], P[b + 343u])), b); }

fn ir_n17(p: vec3<f32>, b: u32) -> f32 { return ir_union(ir_n18(p, b), ir_n113(p, b), P[b + 17u]); }

fn ir_n116(p: vec3<f32>, b: u32) -> f32 {
    let d = abs(p) - vec3<f32>(P[b + 352u], P[b + 353u], P[b + 354u]);
    return length(max(d, vec3<f32>(0.0))) + min(max(d.x, max(d.y, d.z)), 0.0);
}

fn ir_n115(p: vec3<f32>, b: u32) -> f32 { return ir_n116(ir_transform(p, vec3<f32>(P[b + 345u], P[b + 346u], P[b + 347u]), vec4<f32>(P[b + 348u], P[b + 349u], P[b + 350u], P[b + 351u])), b); }

fn ir_n16(p: vec3<f32>, b: u32) -> f32 { return ir_union(ir_n17(p, b), ir_n115(p, b), P[b + 16u]); }

fn ir_n118(p: vec3<f32>, b: u32) -> f32 { return length(p) - P[b + 362u]; }

fn ir_n117(p: vec3<f32>, b: u32) -> f32 { return ir_n118(ir_transform(p, vec3<f32>(P[b + 355u], P[b + 356u], P[b + 357u]), vec4<f32>(P[b + 358u], P[b + 359u], P[b + 360u], P[b + 361u])), b); }

fn ir_n15(p: vec3<f32>, b: u32) -> f32 { return ir_union(ir_n16(p, b), ir_n117(p, b), P[b + 15u]); }

fn ir_n120(p: vec3<f32>, b: u32) -> f32 {
    let d = abs(p) - vec3<f32>(P[b + 370u], P[b + 371u], P[b + 372u]);
    return length(max(d, vec3<f32>(0.0))) + min(max(d.x, max(d.y, d.z)), 0.0);
}

fn ir_n119(p: vec3<f32>, b: u32) -> f32 { return ir_n120(ir_transform(p, vec3<f32>(P[b + 363u], P[b + 364u], P[b + 365u]), vec4<f32>(P[b + 366u], P[b + 367u], P[b + 368u], P[b + 369u])), b); }

fn ir_n14(p: vec3<f32>, b: u32) -> f32 { return ir_union(ir_n15(p, b), ir_n119(p, b), P[b + 14u]); }

fn ir_n122(p: vec3<f32>, b: u32) -> f32 { return length(p) - P[b + 380u]; }

fn ir_n121(p: vec3<f32>, b: u32) -> f32 { return ir_n122(ir_transform(p, vec3<f32>(P[b + 373u], P[b + 374u], P[b + 375u]), vec4<f32>(P[b + 376u], P[b + 377u], P[b + 378u], P[b + 379u])), b); }

fn ir_n13(p: vec3<f32>, b: u32) -> f32 { return ir_union(ir_n14(p, b), ir_n121(p, b), P[b + 13u]); }

fn ir_n124(p: vec3<f32>, b: u32) -> f32 {
    let d = abs(p) - vec3<f32>(P[b + 388u], P[b + 389u], P[b + 390u]);
    return length(max(d, vec3<f32>(0.0))) + min(max(d.x, max(d.y, d.z)), 0.0);
}

fn ir_n123(p: vec3<f32>, b: u32) -> f32 { return ir_n124(ir_transform(p, vec3<f32>(P[b + 381u], P[b + 382u], P[b + 383u]), vec4<f32>(P[b + 384u], P[b + 385u], P[b + 386u], P[b + 387u])), b); }

fn ir_n12(p: vec3<f32>, b: u32) -> f32 { return ir_union(ir_n13(p, b), ir_n123(p, b), P[b + 12u]); }

fn ir_n126(p: vec3<f32>, b: u32) -> f32 { return length(p) - P[b + 398u]; }

fn ir_n125(p: vec3<f32>, b: u32) -> f32 { return ir_n126(ir_transform(p, vec3<f32>(P[b + 391u], P[b + 392u], P[b + 393u]), vec4<f32>(P[b + 394u], P[b + 395u], P[b + 396u], P[b + 397u])), b); }

fn ir_n11(p: vec3<f32>, b: u32) -> f32 { return ir_union(ir_n12(p, b), ir_n125(p, b), P[b + 11u]); }

fn ir_n128(p: vec3<f32>, b: u32) -> f32 {
    let d = abs(p) - vec3<f32>(P[b + 406u], P[b + 407u], P[b + 408u]);
    return length(max(d, vec3<f32>(0.0))) + min(max(d.x, max(d.y, d.z)), 0.0);
}

fn ir_n127(p: vec3<f32>, b: u32) -> f32 { return ir_n128(ir_transform(p, vec3<f32>(P[b + 399u], P[b + 400u], P[b + 401u]), vec4<f32>(P[b + 402u], P[b + 403u], P[b + 404u], P[b + 405u])), b); }

fn ir_n10(p: vec3<f32>, b: u32) -> f32 { return ir_union(ir_n11(p, b), ir_n127(p, b), P[b + 10u]); }

fn ir_n130(p: vec3<f32>, b: u32) -> f32 { return length(p) - P[b + 416u]; }

fn ir_n129(p: vec3<f32>, b: u32) -> f32 { return ir_n130(ir_transform(p, vec3<f32>(P[b + 409u], P[b + 410u], P[b + 411u]), vec4<f32>(P[b + 412u], P[b + 413u], P[b + 414u], P[b + 415u])), b); }

fn ir_n9(p: vec3<f32>, b: u32) -> f32 { return ir_union(ir_n10(p, b), ir_n129(p, b), P[b + 9u]); }

fn ir_n132(p: vec3<f32>, b: u32) -> f32 {
    let d = abs(p) - vec3<f32>(P[b + 424u], P[b + 425u], P[b + 426u]);
    return length(max(d, vec3<f32>(0.0))) + min(max(d.x, max(d.y, d.z)), 0.0);
}

fn ir_n131(p: vec3<f32>, b: u32) -> f32 { return ir_n132(ir_transform(p, vec3<f32>(P[b + 417u], P[b + 418u], P[b + 419u]), vec4<f32>(P[b + 420u], P[b + 421u], P[b + 422u], P[b + 423u])), b); }

fn ir_n8(p: vec3<f32>, b: u32) -> f32 { return ir_union(ir_n9(p, b), ir_n131(p, b), P[b + 8u]); }

fn ir_n134(p: vec3<f32>, b: u32) -> f32 { return length(p) - P[b + 434u]; }

fn ir_n133(p: vec3<f32>, b: u32) -> f32 { return ir_n134(ir_transform(p, vec3<f32>(P[b + 427u], P[b + 428u], P[b + 429u]), vec4<f32>(P[b + 430u], P[b + 431u], P[b + 432u], P[b + 433u])), b); }

fn ir_n7(p: vec3<f32>, b: u32) -> f32 { return ir_union(ir_n8(p, b), ir_n133(p, b), P[b + 7u]); }

fn ir_n136(p: vec3<f32>, b: u32) -> f32 {
    let d = abs(p) - vec3<f32>(P[b + 442u], P[b + 443u], P[b + 444u]);
    return length(max(d, vec3<f32>(0.0))) + min(max(d.x, max(d.y, d.z)), 0.0);
}

fn ir_n135(p: vec3<f32>, b: u32) -> f32 { return ir_n136(ir_transform(p, vec3<f32>(P[b + 435u], P[b + 436u], P[b + 437u]), vec4<f32>(P[b + 438u], P[b + 439u], P[b + 440u], P[b + 441u])), b); }

fn ir_n6(p: vec3<f32>, b: u32) -> f32 { return ir_union(ir_n7(p, b), ir_n135(p, b), P[b + 6u]); }

fn ir_n138(p: vec3<f32>, b: u32) -> f32 { return length(p) - P[b + 452u]; }

fn ir_n137(p: vec3<f32>, b: u32) -> f32 { return ir_n138(ir_transform(p, vec3<f32>(P[b + 445u], P[b + 446u], P[b + 447u]), vec4<f32>(P[b + 448u], P[b + 449u], P[b + 450u], P[b + 451u])), b); }

fn ir_n5(p: vec3<f32>, b: u32) -> f32 { return ir_union(ir_n6(p, b), ir_n137(p, b), P[b + 5u]); }

fn ir_n140(p: vec3<f32>, b: u32) -> f32 {
    let d = abs(p) - vec3<f32>(P[b + 460u], P[b + 461u], P[b + 462u]);
    return length(max(d, vec3<f32>(0.0))) + min(max(d.x, max(d.y, d.z)), 0.0);
}

fn ir_n139(p: vec3<f32>, b: u32) -> f32 { return ir_n140(ir_transform(p, vec3<f32>(P[b + 453u], P[b + 454u], P[b + 455u]), vec4<f32>(P[b + 456u], P[b + 457u], P[b + 458u], P[b + 459u])), b); }

fn ir_n4(p: vec3<f32>, b: u32) -> f32 { return ir_union(ir_n5(p, b), ir_n139(p, b), P[b + 4u]); }

fn ir_n142(p: vec3<f32>, b: u32) -> f32 { return length(p) - P[b + 470u]; }

fn ir_n141(p: vec3<f32>, b: u32) -> f32 { return ir_n142(ir_transform(p, vec3<f32>(P[b + 463u], P[b + 464u], P[b + 465u]), vec4<f32>(P[b + 466u], P[b + 467u], P[b + 468u], P[b + 469u])), b); }

fn ir_n3(p: vec3<f32>, b: u32) -> f32 { return ir_union(ir_n4(p, b), ir_n141(p, b), P[b + 3u]); }

fn ir_n144(p: vec3<f32>, b: u32) -> f32 {
    let d = abs(p) - vec3<f32>(P[b + 478u], P[b + 479u], P[b + 480u]);
    return length(max(d, vec3<f32>(0.0))) + min(max(d.x, max(d.y, d.z)), 0.0);
}

fn ir_n143(p: vec3<f32>, b: u32) -> f32 { return ir_n144(ir_transform(p, vec3<f32>(P[b + 471u], P[b + 472u], P[b + 473u]), vec4<f32>(P[b + 474u], P[b + 475u], P[b + 476u], P[b + 477u])), b); }

fn ir_n2(p: vec3<f32>, b: u32) -> f32 { return ir_union(ir_n3(p, b), ir_n143(p, b), P[b + 2u]); }

fn ir_n146(p: vec3<f32>, b: u32) -> f32 { return length(p) - P[b + 488u]; }

fn ir_n145(p: vec3<f32>, b: u32) -> f32 { return ir_n146(ir_transform(p, vec3<f32>(P[b + 481u], P[b + 482u], P[b + 483u]), vec4<f32>(P[b + 484u], P[b + 485u], P[b + 486u], P[b + 487u])), b); }

fn ir_n1(p: vec3<f32>, b: u32) -> f32 { return ir_union(ir_n2(p, b), ir_n145(p, b), P[b + 1u]); }

fn ir_n148(p: vec3<f32>, b: u32) -> f32 {
    let d = abs(p) - vec3<f32>(P[b + 496u], P[b + 497u], P[b + 498u]);
    return length(max(d, vec3<f32>(0.0))) + min(max(d.x, max(d.y, d.z)), 0.0);
}

fn ir_n147(p: vec3<f32>, b: u32) -> f32 { return ir_n148(ir_transform(p, vec3<f32>(P[b + 489u], P[b + 490u], P[b + 491u]), vec4<f32>(P[b + 492u], P[b + 493u], P[b + 494u], P[b + 495u])), b); }

fn ir_n0(p: vec3<f32>, b: u32) -> f32 { return ir_union(ir_n1(p, b), ir_n147(p, b), P[b + 0u]); }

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
