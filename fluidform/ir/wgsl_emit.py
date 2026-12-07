"""Emit an SDF IR tree as WGSL.

The second backend (phase 4 of Docs/SDF_IR.md): text generation only, so it
imports neither Taichi nor wgpu. The tree's *structure* (node types and
STATIC fields) becomes code, and every PARAM is read from a storage buffer ``P`` at ``P[b + slot]``, with
slots in ``nodes.param_values`` order and ``b`` a run-time base. Two trees of
one structure therefore emit identical text, whatever their values.

The emitted text defines, for a tree:

    fn ir_sdf(p: vec3<f32>, b: u32) -> f32

and expects the host module to declare ``P`` (``wgsl_run`` does).
"""
from __future__ import annotations

import re

import numpy as np

from . import nodes as n

#: Declared by the host module; the emitted functions read their PARAMs here.
PARAM_BUFFER = "P"

HELPERS = """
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

// The 2D box distance the cylinder-like solids share.
fn ir_box2(dx: f32, dy: f32) -> f32 {
    return min(max(dx, dy), 0.0) + length(vec2<f32>(max(dx, 0.0), max(dy, 0.0)));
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

fn ir_sd_helix(p: vec3<f32>, radius: f32, height: f32, pitch: f32, thickness: f32) -> f32 {
    let two_pi = 6.283185307179586;
    let angle = atan2(p.z, p.x);
    let k = floor(p.y / pitch - angle / two_pi + 0.5);
    let y_dist = p.y - (angle + k * two_pi) * pitch / two_pi;
    let d_helix = length(vec2<f32>(length(p.xz) - radius, y_dist)) - thickness;
    return max(d_helix, abs(p.y) - height * 0.5);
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

fn ir_sd_rounded_cylinder(p: vec3<f32>, ra: f32, rb: f32, height: f32) -> f32 {
    return ir_box2(length(p.xz) - ra + rb, abs(p.y) - height * 0.5 + rb) - rb;
}

fn ir_sd_link(p: vec3<f32>, le: f32, ring: f32, tube: f32) -> f32 {
    let qy = max(abs(p.y) - le, 0.0);
    return length(vec2<f32>(length(vec2<f32>(p.x, qy)) - ring, p.z)) - tube;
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

fn ir_sd_triangular_prism(p: vec3<f32>, hx: f32, height: f32) -> f32 {
    let q = abs(p);
    return max(q.z - height * 0.5, max(q.x * 0.866025 + p.y * 0.5, -p.y) - hx * 0.5);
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

fn ir_sd_cut_hollow_sphere(p: vec3<f32>, r: f32, h: f32, t: f32) -> f32 {
    let w = sqrt(r * r - h * h);
    let qx = length(p.xz);
    let qy = p.y;
    var result = 0.0;
    if (h * qx < w * qy) {
        let dx = qx - w;
        let dy = qy - h;
        result = sqrt(dx * dx + dy * dy) - t;
    } else {
        result = abs(sqrt(qx * qx + qy * qy) - r) - t;
    }
    return result;
}

fn ir_sd_solid_angle(p: vec3<f32>, ra: f32, ang: f32) -> f32 {
    let cx = sin(ang);
    let cy = cos(ang);
    let qx = length(p.xz);
    let qy = p.y;
    let l = sqrt(qx * qx + qy * qy) - ra;
    let dot_qc = clamp(qx * cx + qy * cy, 0.0, ra);
    let mx = qx - cx * dot_qc;
    let my = qy - cy * dot_qc;
    let m = sqrt(mx * mx + my * my);
    let sgn = select(-1.0, 1.0, (cy * qx - cx * qy) > 0.0);
    return max(l, m * sgn);
}

fn ir_sd_death_star(p: vec3<f32>, ra: f32, rb: f32, d: f32) -> f32 {
    let a = (ra * ra - rb * rb + d * d) / (2.0 * d);
    let b = sqrt(max(ra * ra - a * a, 0.0));
    let px = p.x;
    let py = length(p.yz);
    var dist = 0.0;
    if (px * b - py * a > d * max(b - py, 0.0)) {
        dist = sqrt((px - a) * (px - a) + (py - b) * (py - b));
    } else {
        let d1 = sqrt(px * px + py * py) - ra;
        let d2 = sqrt((px - d) * (px - d) + py * py) - rb;
        dist = max(d1, -d2);
    }
    return dist;
}

fn ir_sd_vesica(p: vec3<f32>, r: f32, d: f32) -> f32 {
    let b = sqrt(max(r * r - d * d, 0.0));
    let qx = length(p.xz);
    let qy = p.y;
    var dist = 0.0;
    if ((qy - b) * d > qx * b) {
        dist = sqrt(qx * qx + (qy - b) * (qy - b));
    } else {
        dist = sqrt((qx + d) * (qx + d) + qy * qy) - r;
    }
    return dist;
}
"""

PRELUDE = """\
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

fn ir_rotate(v: vec3<f32>, q: vec4<f32>) -> vec3<f32> {
    let uv = cross(q.xyz, v);
    let uuv = cross(q.xyz, uv);
    return v + 2.0 * (q.w * uv + uuv);
}

fn ir_union(d1: f32, d2: f32, k: f32) -> f32 {
    var res = min(d1, d2);
    if (k > 0.0) {
        let h = clamp(0.5 + 0.5 * (d2 - d1) / k, 0.0, 1.0);
        res = mix(d2, d1, h) - k * h * (1.0 - h);
    }
    return res;
}

fn ir_subtract(d1: f32, d2: f32, k: f32) -> f32 {
    var res = max(d1, -d2);
    if (k > 0.0) {
        let h = clamp(0.5 - 0.5 * (d1 + d2) / k, 0.0, 1.0);
        res = mix(d1, -d2, h) + k * h * (1.0 - h);
    }
    return res;
}

fn ir_intersect(d1: f32, d2: f32, k: f32) -> f32 {
    var res = max(d1, d2);
    if (k > 0.0) {
        let h = clamp(0.5 - 0.5 * (d2 - d1) / k, 0.0, 1.0);
        res = mix(d2, d1, h) + k * h * (1.0 - h);
    }
    return res;
}
""" + HELPERS

_AXIS = "xyz"


def _cloud_key(node):
    return (node.cloud, node.cells, node.cutoff)


def pack_grids(trees, base: int, volumes=()):
    """The data of every :class:`~fluidform.ir.nodes.GridSDF` in ``trees``,
    laid out after the first ``base`` slots of the parameter buffer: returns
    ``(offsets, data)`` with ``offsets[grid] = (samples, planes)`` as indices
    into ``P`` and ``data`` the float32 values to append. A grid is stored
    once however many nodes use it. The same for the point sets, fluids,
    sections and field volumes, and for ``volumes`` (``grids.Volume``) no
    node uses (the editor's field overlay reads them)."""
    offsets: dict = {}
    chunks: list = []
    at = base

    def volume(v):
        nonlocal at
        if v is not None and v not in offsets:
            arr = np.ascontiguousarray(v.array(), dtype=np.float32).ravel()
            chunks.append(arr)
            offsets[v] = (at, at)
            at += arr.size

    for v in volumes:
        volume(v)
    for tree in trees:
        for nd in n.walk(tree):
            if isinstance(nd, n.PointSet) and _cloud_key(nd) not in offsets:
                arr = nd.cloud.packed_hash(nd.cells, nd.cutoff) if nd.cells else nd.cloud.packed()
                chunks.append(arr)
                offsets[_cloud_key(nd)] = (at, at)
                at += arr.size
            if isinstance(nd, n.FluidSet) and nd.particles not in offsets:
                arr = nd.particles.packed()
                chunks.append(arr)
                offsets[nd.particles] = (at, at)
                at += arr.size
            if isinstance(nd, n.SectionSolid) and nd.spec not in offsets:
                chunks.append(nd.spec.table)
                offsets[nd.spec] = (at, at)
                at += nd.spec.table.size
            if isinstance(nd, (n.FieldThickness, n.FieldBlend)):
                volume(nd.field)
            if isinstance(nd, n.Displace):
                volume(nd.height)
            if isinstance(nd, n.GridSDF) and nd.grid not in offsets:
                g = nd.grid
                arr = np.ascontiguousarray(g.array(), dtype=np.float32).ravel()
                chunks.append(arr)
                planes_at = at + arr.size
                if g.n_planes:
                    chunks.append(g.planes.ravel())
                offsets[g] = (at, planes_at)
                at = planes_at + 4 * g.n_planes
    data = np.concatenate(chunks) if chunks else np.zeros(0, np.float32)
    return offsets, data


# Where each grid's data lives in P, for the trees being emitted (set by
# emit_nodes; the rules are free functions threaded through _emit).
_grid_offsets: dict = {}


def emit_sdf(tree: n.Node, grids: dict | None = None) -> str:
    """WGSL for ``tree``: the shared helpers, one function per node, and
    ``ir_sdf(p, b)``. Needs ``P`` declared by the host module. A tree with a
    ``GridSDF`` needs ``grids`` from :func:`pack_grids`."""
    return PRELUDE + "\n" + emit_nodes(tree, "ir", grids)


def emit_nodes(tree: n.Node, prefix: str, grids: dict | None = None) -> str:
    """Just ``tree``'s functions, named ``{prefix}_n0`` ... and the root
    ``{prefix}_sdf(p, b)``, for a module that holds several trees (a scene's
    share groups). The shared helpers (``PRELUDE``) are the caller's to add,
    once."""
    global _grid_offsets
    parts: list[str] = []
    _grid_offsets = grids or {}
    try:
        _emit(tree, 0, [0], parts, prefix)
    finally:
        _grid_offsets = {}
    return ("\n".join(parts)
            + f"\nfn {prefix}_sdf(p: vec3<f32>, b: u32) -> f32 {{ return {prefix}_n0(p, b); }}\n")


def _p(o: int) -> str:
    return f"{PARAM_BUFFER}[b + {o}u]"


_K_WORD = re.compile(r"(?<![\w.])k(?!\w)")


def _index_params(body: str, o: int) -> str | None:
    """A Custom body with every ``k[expr]`` rewritten to read the parameter
    buffer directly, or None if ``k`` appears any other way (passed whole,
    declared, shadowed). Copying the parameters into a private array costs one
    load and one store per parameter on every call, and a large array spills
    out of registers: a body that only indexes ``k`` doesn't need it."""
    out, i = [], 0
    for m in _K_WORD.finditer(body):
        if m.start() < i:
            continue
        j = m.end()
        while j < len(body) and body[j] in " \t":
            j += 1
        if j >= len(body) or body[j] != "[":
            return None
        depth, e = 0, j
        while e < len(body):
            depth += {"[": 1, "]": -1}.get(body[e], 0)
            if depth == 0:
                break
            e += 1
        if e >= len(body):
            return None
        inner = _index_params(body[j + 1:e], o)
        if inner is None:
            return None
        out.append(body[i:m.start()])
        out.append(f"{PARAM_BUFFER}[b + {o}u + u32({inner})]")
        i = e + 1
    out.append(body[i:])
    return "".join(out)


def _vec3(o: int) -> str:
    return f"vec3<f32>({_p(o)}, {_p(o + 1)}, {_p(o + 2)})"


def _emit(node: n.Node, o: int, counter: list[int], out: list[str],
          prefix: str) -> tuple[str, int]:
    """Append node's function to ``out``; return (its name, next free slot).
    Function names count nodes in pre-order, so they follow structure only."""
    name = f"{prefix}_n{counter[0]}"
    counter[0] += 1
    sig = f"fn {name}(p: vec3<f32>, b: u32) -> f32"
    t = type(node)
    if t is n.Custom:
        pre = name + "_"
        end, head = o + len(node.params), ""
        if node.inputs:
            # The inputs read the tree's base slot b; a helper has no b, so the
            # Custom stores it (per invocation) before its body runs.
            out.append(f"var<private> {pre}inb: u32;\n")
            for i, c in enumerate(node.inputs):
                name_c, end = _emit(c, end, counter, out, prefix)
                out.append(f"fn {pre}in{i}(q: vec3<f32>) -> f32 {{ return {name_c}(q, {pre}inb); }}\n")
            head = f"    {pre}inb = b;\n"
        if node.helpers:
            out.append(node.helpers.replace("PFX_", pre) + "\n")
        body = node.wgsl.replace("PFX_", pre)
        if node.params:
            direct = _index_params(body, o)
            if direct is not None:   # k only ever indexed: read the slots in place
                body = direct
            else:                    # k used whole (passed on, say): a private copy
                slots = ", ".join(_p(o + i) for i in range(len(node.params)))
                head += f"    var k = array<f32, {len(node.params)}>({slots});\n"
        out.append(f"{sig} {{\n{head}{body}\n}}\n")
        return name, end
    if t is n.Sphere:
        out.append(f"{sig} {{ return length(p) - {_p(o)}; }}\n")
        return name, o + 1
    if t is n.Box:
        out.append(f"{sig} {{\n"
                   f"    let d = abs(p) - {_vec3(o)};\n"
                   f"    return length(max(d, vec3<f32>(0.0))) + min(max(d.x, max(d.y, d.z)), 0.0);\n"
                   f"}}\n")
        return name, o + 3
    if t in _LEVEL_SET:
        val = "-val" if node.invert else "val"
        d = f"{val} - {_p(o + 1)}" if node.sheet else f"abs({val}) - {_p(o + 1)}"
        if t is n.GyroidShell:
            d = f"abs(val) - {_p(o + 1)} * 0.5"
        pm = {0: "p", 1: "ir_map_cyl(p)", 2: "ir_map_polar(p)"}[node.coords]
        safety = "1.0" if node.coords == 0 else "max(1.0, 1.0 / max(pm.x, 1e-3))"
        out.append(f"{sig} {{\n"
                   f"    let pm = {pm};\n"
                   f"    let freq = 2.0 * IR_PI / {_p(o)};\n"
                   f"    let val = {_LEVEL_SET[t]}(pm * freq);\n"
                   f"    return {node.NORM!r} * ({d}) / (freq * ({safety}));\n"
                   f"}}\n")
        return name, o + 2
    if t is n.Slab:
        out.append(f"{sig} {{ return abs(p.y) - {_p(o)}; }}\n")
        return name, o + 1
    if t is n.GizmoAxes:
        body = ["    let size = " + _p(o) + ";", "    let t = " + _p(o + 1) + ";",
                "    let h = t * 10.0;", "    let r = t * 2.5;", "    var d = length(p) - t * 2.0;"]
        for a, c in enumerate("xyz"):
            u, v = "xyz"[(a + 1) % 3], "xyz"[(a + 2) % 3]
            body.append(f"    {{ var c = vec3<f32>(0.0); c.{c} = clamp(p.{c}, 0.0, size);")
            body.append("      let line = length(p - c) - t;")
            body.append(f"      d = min(d, min(line, ir_gizmo_arrow(length(vec2<f32>(p.{u}, p.{v})), p.{c} - size, h, r))); }}")
        body.append("    return d;")
        out.append(f"{sig} {{\n" + "\n".join(body) + "\n}\n")
        return name, o + 2
    if t is n.PointSet:
        if _cloud_key(node) not in _grid_offsets:
            raise ValueError("a PointSet needs its points packed (wgsl_emit.pack_grids)")
        at = _grid_offsets[_cloud_key(node)][0]
        if node.cells:
            G = int(node.cells)
            starts, pts = at + 5, at + 5 + G ** 3 + 1
            out.append(f"{sig} {{\n"
                       f"    let k = {_p(o)} * 0.5;\n"
                       f"    let n = P[{at}u];\n"
                       "    if (n < 0.5) { return 1e30; }\n"
                       f"    let lo = vec3<f32>(P[{at}u + 1u], P[{at}u + 2u], P[{at}u + 3u]);\n"
                       f"    let c = P[{at}u + 4u];\n"
                       "    let ci = vec3<i32>(floor((p - lo) / c));\n"
                       "    var sum_exp = 0.0;\n"
                       "    for (var dz = -1; dz <= 1; dz = dz + 1) {\n"
                       "      for (var dy = -1; dy <= 1; dy = dy + 1) {\n"
                       "        for (var dx = -1; dx <= 1; dx = dx + 1) {\n"
                       "          let cx = ci.x + dx; let cy = ci.y + dy; let cz = ci.z + dz;\n"
                       f"          if (cx < 0 || cy < 0 || cz < 0 || cx >= {G} || cy >= {G} || cz >= {G}) {{ continue; }}\n"
                       f"          let cell = u32(cx + {G} * (cy + {G} * cz));\n"
                       f"          let s = u32(P[{starts}u + cell]);\n"
                       f"          let e = u32(P[{starts}u + cell + 1u]);\n"
                       "          for (var j = s; j < e; j = j + 1u) {\n"
                       f"            let q = vec3<f32>(P[{pts}u + 3u * j], P[{pts}u + 3u * j + 1u], P[{pts}u + 3u * j + 2u]);\n"
                       f"            sum_exp = sum_exp + exp(-(length(p - q) - {_p(o)}) / k);\n"
                       "          }\n        }\n      }\n    }\n"
                       "    if (sum_exp <= 0.0) {\n"
                       f"        return max(c - {_p(o)} - k * log(max(n, 1.0)), k);\n"
                       "    }\n"
                       "    return -k * log(sum_exp);\n"
                       "}\n")
            return name, o + 1
        out.append(f"{sig} {{\n"
                   f"    let k = {_p(o)} * 0.5;\n"
                   f"    let n = u32(P[{at}u]);\n"
                   "    var sum_exp = 0.0;\n"
                   "    for (var i = 0u; i < n; i = i + 1u) {\n"
                   f"        let q = vec3<f32>(P[{at}u + 1u + 3u * i], P[{at}u + 2u + 3u * i], P[{at}u + 3u + 3u * i]);\n"
                   f"        sum_exp = sum_exp + exp(-(length(p - q) - {_p(o)}) / k);\n"
                   "    }\n"
                   "    return -k * log(sum_exp);\n"
                   "}\n")
        return name, o + 1
    if t is n.FluidSet:
        if node.particles not in _grid_offsets:
            raise ValueError("a FluidSet needs its particles packed (wgsl_emit.pack_grids)")
        at = _grid_offsets[node.particles][0]
        rx, ry, rz = node.particles.res
        starts = at + 8
        pts = starts + node.particles.n_cells + 1
        f = lambda x: repr(float(x))
        out.append(f"{sig} {{\n"
                   f"    let k = {f(n.FLUID_K)};\n"
                   f"    let sp = P[{at}u + 4u];\n"
                   f"    let gp = (p - vec3<f32>(P[{at}u + 5u], P[{at}u + 6u], P[{at}u + 7u])) * (1.0 / sp);\n"
                   "    let base = vec3<i32>(floor(gp));\n"
                   "    let fb = vec3<f32>(base);\n"
                   "    let margin = min(min(min(gp.x - (fb.x - 1.0), (fb.x + 2.0) - gp.x),\n"
                   "                         min(gp.y - (fb.y - 1.0), (fb.y + 2.0) - gp.y)),\n"
                   "                     min(gp.z - (fb.z - 1.0), (fb.z + 2.0) - gp.z));\n"
                   f"    var d = min({f(n.FLUID_BACKGROUND)}, margin * sp - {_p(o)});\n"
                   "    for (var dx = -1; dx <= 1; dx = dx + 1) {\n"
                   "      for (var dy = -1; dy <= 1; dy = dy + 1) {\n"
                   "        for (var dz = -1; dz <= 1; dz = dz + 1) {\n"
                   "          let cx = base.x + dx; let cy = base.y + dy; let cz = base.z + dz;\n"
                   f"          if (cx < 0 || cy < 0 || cz < 0 || cx >= {rx} || cy >= {ry} || cz >= {rz}) {{ continue; }}\n"
                   f"          let cell = u32(cx + {rx} * (cy + {ry} * cz));\n"
                   f"          let s = u32(P[{starts}u + cell]);\n"
                   f"          let e = u32(P[{starts}u + cell + 1u]);\n"
                   "          for (var j = s; j < e; j = j + 1u) {\n"
                   f"            let q = vec3<f32>(P[{pts}u + 3u * j], P[{pts}u + 3u * j + 1u], P[{pts}u + 3u * j + 2u]);\n"
                   f"            let dist = length(p - q) - {_p(o)};\n"
                   "            let h = clamp(0.5 + 0.5 * (dist - d) / k, 0.0, 1.0);\n"
                   "            d = mix(dist, d, h) - k * h * (1.0 - h);\n"
                   "          }\n        }\n      }\n    }\n"
                   "    return d;\n"
                   "}\n")
        return name, o + 1
    if t is n.FractalTree:
        f = lambda x: repr(float(x))
        body = ["    var u = p;"]
        if node.mirror:
            body.append("    u.y = abs(u.y);")
        body.append("    let y_abs = u.y;")
        body.append(f"    u.y = u.y - {f(node.root_y)};")
        body.append(f"    var d = ir_segment(u, vec3<f32>(0.0, {f(node.stem_len)}, 0.0), {f(node.stem_r)});")
        for k in range(node.levels):
            r = node.radii[k]
            e = node.blend * r
            comp = "x" if k % 2 == 0 else "z"
            body.append(f"    u.{comp} = " + (f"ir_soft_abs(u.{comp}, {f(e)});" if e > 0.0 else f"abs(u.{comp});"))
            sx, sy, sz = node.steps[k]
            step = f"vec3<f32>({f(sx)}, {f(sy)}, {f(sz)})"
            body.append(f"    let branch{k} = ir_segment(u, {step}, {f(r)});")
            body.append("    d = " + (f"ir_smin(d, branch{k}, {f(e)});" if e > 0.0 else f"min(d, branch{k});"))
            body.append(f"    u = u - {step};")
        body.append(f"    let tube = ir_segment(u, vec3<f32>(0.0, {f(-(node.leaf_y + node.tube_r))}, 0.0), {f(node.tube_r)});")
        body.append("    d = " + (f"ir_smin(d, tube, {f(node.blend * node.tube_r)});" if node.blend > 0.0 else "min(d, tube);"))
        body.append(f"    d = max(d, y_abs - {f(node.end_y)});")
        if not node.mirror:
            body.append("    d = max(d, -p.y);")
        body.append("    return d;")
        out.append(f"{sig} {{\n" + "\n".join(body) + "\n}\n")
        return name, o
    if t is n.SectionSolid:
        from . import sections
        if node.spec not in _grid_offsets:
            raise ValueError("a SectionSolid needs its table packed (wgsl_emit.pack_grids)")
        out.append(sections.emit_wgsl(node.spec, name + "_sec", _grid_offsets[node.spec][0]))
        out.append(f"{sig} {{ return {name}_sec(p, b); }}\n")
        return name, o
    if t is n.GridSDF:
        if node.grid not in _grid_offsets:
            raise ValueError("a GridSDF needs its data packed (wgsl_emit.pack_grids)")
        at, planes_at = _grid_offsets[node.grid]
        dx, dy, dz = node.grid.shape
        gmin, gscale, gmax = _vec3(o), _vec3(o + 3), _vec3(o + 6)
        box = ("let q = abs(p - (gmax + gmin) * 0.5) - (gmax - gmin) * 0.5;\n"
               f"    return length(max(q, vec3<f32>(0.0))) + {_p(o + 9)};\n")
        head = f"    let gmin = {gmin};\n    let gscale = {gscale};\n    let gmax = {gmax};\n"
        if node.mode == 2:
            body = (head + "    if (any(p < gmin) || any(p > gmax)) {\n        " + box.replace("\n    ", "\n        ")
                    + "    }\n"
                    "    let frac0 = (p - gmin) * gscale;\n"
                    "    let bf = floor(frac0);\n"
                    f"    let bi = clamp(vec3<i32>(bf), vec3<i32>(0), vec3<i32>({dx - 2}, {dy - 2}, {dz - 2}));\n"
                    f"    return ir_trilinear({at}u, {dy}u, {dz}u, bi, frac0 - bf);\n")
        else:
            fallback = ("    " + box) if node.mode == 0 else (
                "    var d = -1e10;\n"
                f"    for (var i = 0u; i < {node.grid.n_planes}u; i = i + 1u) {{\n"
                f"        let k = {planes_at}u + 4u * i;\n"
                "        d = max(d, p.x * P[k] + p.y * P[k + 1u] + p.z * P[k + 2u] - P[k + 3u]);\n"
                "    }\n    return d;\n")
            body = (head + "    let pg = (p - gmin) * gscale;\n"
                    f"    if (all(pg >= vec3<f32>(0.5)) && all(pg < vec3<f32>({dx - 1.5!r}, {dy - 1.5!r}, {dz - 1.5!r}))) {{\n"
                    "        let bf = floor(pg - 0.5);\n"
                    f"        return ir_trilinear({at}u, {dy}u, {dz}u, vec3<i32>(bf), pg - 0.5 - bf);\n"
                    "    }\n" + fallback)
        out.append(f"{sig} {{\n{body}}}\n")
        return name, o + 10
    if t is n.CurvilinearGyroid:
        body = [f"    let freq = 2.0 * IR_PI / {_p(o)};", "    var fg = vec2<f32>(0.0);"]
        if node.mask & 1:
            body.append(f"    fg = fg + {_p(o + 5)} * ir_gyroid_planar(p, freq);")
        if node.mask & 2:
            body.append(f"    fg = fg + {_p(o + 6)} * ir_gyroid_cylindrical(p, freq, {_p(o + 2)}, {_p(o + 4)});")
        if node.mask & 4:
            body.append(f"    fg = fg + {_p(o + 7)} * ir_gyroid_spherical(p, freq, {_p(o + 2)}, {_p(o + 3)}, {_p(o + 4)});")
        v = "-fg.x" if node.invert else "fg.x"
        d = f"{v} - {_p(o + 1)}" if node.sheet else f"abs({v}) - {_p(o + 1)}"
        body.append(f"    return {node.TRUST!r} * ({d}) / max(fg.y, 0.5 * freq);")
        out.append(f"{sig} {{\n" + "\n".join(body) + "\n}\n")
        return name, o + 8
    if t is n.GridLattice:
        pm = {0: "p", 1: "ir_map_cyl(p)", 2: "ir_map_polar(p)"}[node.coords]
        body = ["    let per = " + _p(o) + ";",
                f"    let qa = abs((fract({pm} / per + 0.5) - 0.5) * per);",
                "    var dist = 1e10;"]
        if node.kind in (0, 2):
            body.append("    dist = min(dist, min(length(qa.yz), min(length(qa.xz), length(qa.xy))));")
        if node.kind in (1, 2):
            body += ["    let corner = vec3<f32>(0.5 * per);",
                     "    let h = clamp(dot(qa, corner) / dot(corner, corner), 0.0, 1.0);",
                     "    dist = min(dist, length(qa - corner * h));"]
        out.append(f"{sig} {{\n" + "\n".join(body) + f"\n    return dist - {_p(o + 1)};\n}}\n")
        return name, o + 2
    if t in _PRIMITIVE:
        args, k = [], o
        for _, size in node.PARAMS:
            args.append(_p(k) if size == 1 else _vec3(k))
            k += size
        fn = _PRIMITIVE[t]
        if t is n.Thread and not node.external:
            fn = "ir_sd_thread_internal"
        out.append(f"{sig} {{ return {fn}(p, {', '.join(args)}); }}\n")
        return name, k
    if t is n.Transform:
        child, end = _emit(node.child, o + 7, counter, out, prefix)
        out.append(f"{sig} {{\n"
                   f"    let q_inv = vec4<f32>(-{_p(o + 3)}, -{_p(o + 4)}, -{_p(o + 5)}, {_p(o + 6)});\n"
                   f"    return {child}(ir_rotate(p - {_vec3(o)}, q_inv), b);\n"
                   f"}}\n")
        return name, end
    if t in (n.FieldThickness, n.FieldBlend):
        kids = []
        end = o + 14
        for c in node.children():
            name_c, end = _emit(c, end, counter, out, prefix)
            kids.append(name_c)
        body = [f"    let q = ir_rotate(p - {_vec3(o)}, vec4<f32>(-{_p(o + 3)}, -{_p(o + 4)}, -{_p(o + 5)}, {_p(o + 6)}));"]
        if node.field is not None:
            if node.field not in _grid_offsets:
                raise ValueError("a field node needs its volume packed (wgsl_emit.pack_grids)")
            nx, ny, nz = node.field.shape
            body.append(f"    let v = {_p(o + 13)} * ir_volume({_grid_offsets[node.field][0]}u, vec3<i32>({nx}, {ny}, {nz}), "
                        f"{_vec3(o + 7)}, {_vec3(o + 10)}, p);")
        if t is n.FieldBlend:
            if node.field is None:
                body.append(f"    return {kids[1] if node.base else kids[0]}(q, b);")
            else:
                body.append(f"    return mix({kids[0]}(q, b), {kids[1]}(q, b), clamp(v, 0.0, 1.0));")
        else:
            c, oc = node.child, o + 14
            body.append(f"    var d = {kids[0]}(q, b);")
            if node.field is not None:
                if isinstance(c, n.GridLattice):
                    k = _p(oc + 1)
                else:
                    pm = {0: "q", 1: "ir_map_cyl(q)", 2: "ir_map_polar(q)"}[c.coords]
                    safety = "1.0" if c.coords == 0 else f"max(1.0, 1.0 / max(({pm}).x, 1e-3))"
                    k = f"{n.field_scale(c)!r} * {_p(oc + 1)} / (2.0 * IR_PI / {_p(oc)} * {safety})"
                body.append(f"    d = d - (clamp(v, 0.1, 2.0) - 1.0) * {k};")
            body.append("    return d;")
        out.append(f"{sig} {{\n" + "\n".join(body) + "\n}\n")
        return name, end
    if t is n.Twist:
        child, end = _emit(node.child, o + 4, counter, out, prefix)
        ax = node.axis
        i, j = [c for c in range(3) if c != ax]
        u, v = _AXIS[i], _AXIS[j]
        # q[i] = c*r[i] - s*r[j]; q[j] = s*r[i] + c*r[j] (GeometryObject.twist)
        q = ["r.x", "r.y", "r.z"]
        q[i] = f"cs * r.{u} - sn * r.{v}"
        q[j] = f"sn * r.{u} + cs * r.{v}"
        out.append(f"{sig} {{\n"
                   f"    let c = {_vec3(o + 1)};\n"
                   f"    let r = p - c;\n"
                   f"    let a = {_p(o)} * r.{_AXIS[ax]};\n"
                   f"    let cs = cos(a);\n"
                   f"    let sn = sin(a);\n"
                   f"    return {child}(vec3<f32>({q[0]}, {q[1]}, {q[2]}) + c, b);\n"
                   f"}}\n")
        return name, end
    if t is n.Shear:
        child, end = _emit(node.child, o + 9, counter, out, prefix)
        out.append(f"{sig} {{\n"
                   f"    let c = {_vec3(o + 6)};\n"
                   f"    let r = p - c;\n"
                   f"    let q = vec3<f32>(r.x + r.y * {_p(o)} + r.z * {_p(o + 1)},\n"
                   f"                      r.y + r.x * {_p(o + 2)} + r.z * {_p(o + 3)},\n"
                   f"                      r.z + r.x * {_p(o + 4)} + r.y * {_p(o + 5)});\n"
                   f"    return {child}(q + c, b);\n"
                   f"}}\n")
        return name, end
    if t is n.Bend:
        child, end = _emit(node.child, o + 4, counter, out, prefix)
        out.append(f"{sig} {{\n"
                   f"    let c = {_vec3(o + 1)};\n"
                   f"    let q = p - c;\n"
                   f"    let k = {_p(o)};\n"
                   f"    var qq = q;\n"
                   f"    var fac = 1.0;\n"
                   f"    if (abs(k) > 1e-6) {{\n"
                   f"        let s = select(-1.0, 1.0, k > 0.0);\n"
                   f"        let vy = q.y - 1.0 / k;\n"
                   f"        let r = sqrt(q.x * q.x + vy * vy);\n"
                   f"        qq = vec3<f32>(atan2(q.x, -s * vy) / abs(k), 1.0 / k - s * r, q.z);\n"
                   f"        fac = clamp(r * abs(k), 0.25, 1.0);\n"
                   f"    }}\n"
                   f"    return {child}(qq + c, b) * fac;\n"
                   f"}}\n")
        return name, end
    if t is n.Finish:
        # numpy_eval._finish, branch for branch: see it for why each term is
        # continuous (the field must stay Lipschitz for the tracer).
        child, end = _emit(node.child, o + 14, counter, out, prefix)
        P = lambda i: _p(o + i)
        from .numpy_eval import FINISH_FLOOR
        floor = repr(float(FINISH_FLOOR))
        cf = f"{name}_c"
        out.append(f"fn {cf}(q: vec3<f32>, b: u32) -> f32 {{\n"
                   f"    return {child}(q, b) / max({P(13)}, 1.0);\n"
                   f"}}\n")
        nrm = (f"fn {name}_nrm(q: vec3<f32>, b: u32, tap: f32) -> vec3<f32> {{\n"
               f"    let k1 = vec3<f32>(1.0, -1.0, -1.0); let k2 = vec3<f32>(-1.0, -1.0, 1.0);\n"
               f"    let k3 = vec3<f32>(-1.0, 1.0, -1.0); let k4 = vec3<f32>(1.0, 1.0, 1.0);\n"
               f"    let g = (k1 * {cf}(q + tap * k1, b) + k2 * {cf}(q + tap * k2, b)\n"
               f"          + k3 * {cf}(q + tap * k3, b) + k4 * {cf}(q + tap * k4, b)) / (4.0 * tap);\n"
               f"    return g / max(length(g), {floor});\n"
               f"}}\n")
        head = (f"    var a = vec3<f32>({P(0)}, {P(1)}, {P(2)});\n"
                f"    a = a / max(length(a), 1e-12);\n"
                f"    var rf = vec3<f32>(1.0, 0.0, 0.0);\n"
                f"    if (abs(a.x) >= 0.9) {{ rf = vec3<f32>(0.0, 0.0, 1.0); }}\n"
                f"    let e1 = normalize(cross(a, rf));\n"
                f"    let e2 = cross(a, e1);\n"
                f"    let c = {cf}(p, b);\n"
                f"    let h = dot(p, a) - {P(3)};\n"
                f"    let L = {P(4)};\n"
                f"    let W = {P(7)};\n"
                f"    var base = c;\n")
        if node.method == "cnc":
            body = (f"    let B = 4.0 * W;\n"
                    f"    if (abs(c) < B) {{\n"
                    f"        let ang = {P(9)};\n"
                    f"        let r = {P(6)};\n"
                    f"        var u = dot(p, cos(ang) * e1 + sin(ang) * e2);\n"
                    f"        u = (u / W - floor(u / W + 0.5)) * W;\n"
                    f"        let off = r - sqrt(max(r * r - u * u, 0.0));\n"
                    f"        let w = clamp((dot({name}_nrm(p, b, abs(W)), a) - 0.6) / 0.3, 0.0, 1.0);\n"
                    f"        let fade = clamp((B - abs(c)) / (0.5 * B), 0.0, 1.0);\n"
                    f"        base = c - off * (w * w * (3.0 - 2.0 * w)) * fade;\n"
                    f"    }}\n")
        else:
            ridge = ""
            if node.method == "fdm":
                # _finish_ridges
                skin = (f"fn {name}_skin(q: vec3<f32>, b: u32, h: f32, layer: f32, hs: f32, a: vec3<f32>,\n"
                        f"                 e1: vec3<f32>, e2: vec3<f32>) -> f32 {{\n"
                        f"    let W = {P(7)};\n"
                        f"    let R = {P(6)};\n"
                        f"    let band = {P(8)} * W;\n"
                        f"    let fp = {cf}(q - a * (h - hs), b);\n"
                        f"    var ang = {P(9)};\n"
                        f"    if (layer - 2.0 * floor(layer * 0.5) != 0.0) {{ ang = ang + 1.5707963267948966; }}\n"
                        f"    let sr = dot(q, cos(ang) * e1 + sin(ang) * e2);\n"
                        f"    let rp = R * 0.5 * (1.0 - cos(6.283185307179586 * max(-fp, 0.0) / W));\n"
                        f"    let rr = R * 0.5 * (1.0 - cos(6.283185307179586 * sr / W));\n"
                        f"    return rp + (rr - rp) * clamp((-fp - band) / W, 0.0, 1.0);\n"
                        f"}}\n")
                out.append(skin)
                ridge = (f"            if ({P(6)} > 0.0 && W > 0.0) {{\n"
                         f"                let m = floor(h / L + 0.5);\n"
                         f"                let dh = h - m * L;\n"
                         f"                let above = select(f0, fu, dh < 0.0);\n"
                         f"                let below = select(fd, f0, dh < 0.0);\n"
                         f"                let w = clamp(2.0 - 4.0 * abs(dh) / L, 0.0, 1.0)\n"
                         f"                      * clamp((1.5 * L - abs(c)) / (0.75 * L), 0.0, 1.0);\n"
                         f"                if (w > 0.0) {{\n"
                         f"                    let band = {P(8)} * W;\n"
                         f"                    let wt = clamp(above / (0.5 * L), 0.0, 1.0);\n"
                         f"                    let wb = clamp(below / (0.5 * L), 0.0, 1.0);\n"
                         f"                    var top = 0.0;\n"
                         f"                    var bot = 0.0;\n"
                         f"                    if (wt > 0.0) {{ top = wt * {name}_skin(p, b, h, m - 1.0, (m - 1.5) * L - band - W, a, e1, e2); }}\n"
                         f"                    if (wb > 0.0) {{ bot = wb * {name}_skin(p, b, h, m, (m + 1.5) * L + band + W, a, e1, e2); }}\n"
                         f"                    best = best + w * max(top, bot);\n"
                         f"                }}\n"
                         f"            }}\n")
            body = (f"    if (L > 0.0) {{\n"
                    f"        base = select(c + 0.5 * L, c - 0.5 * L, c > 0.0);\n"
                    f"        if (abs(c) < 1.5 * L) {{\n"
                    f"            let k = floor(h / L);\n"
                    f"            var ext = 1e30;\n"
                    f"            var f0 = 0.0;\n"
                    f"            var fu = 0.0;\n"
                    f"            var fd = 0.0;\n"
                    f"            for (var j = -1; j <= 1; j = j + 1) {{\n"
                    f"                let hc = (k + f32(j) + 0.5) * L;\n"
                    f"                let f = {cf}(p - a * (h - hc), b);\n"
                    f"                let g = abs(h - hc) - 0.5 * L;\n"
                    f"                var e = max(f, g);\n"
                    f"                if (f > 0.0 && g > 0.0) {{ e = sqrt(f * f + g * g); }}\n"
                    f"                ext = min(ext, e);\n"
                    f"                if (j == 0) {{ f0 = f; }}\n"
                    f"                if (j == 1) {{ fu = f; }}\n"
                    f"                if (j == -1) {{ fd = f; }}\n"
                    f"            }}\n"
                    f"            let dt = (k + 1.0) * L - h;\n"
                    f"            let db = h - k * L;\n"
                    f"            let mu = max(-fu, 0.0);\n"
                    f"            let md = max(-fd, 0.0);\n"
                    f"            let top = -sqrt(dt * dt + mu * mu);\n"
                    f"            let bot = -sqrt(db * db + md * md);\n"
                    f"            let inner = max(max(max(f0, top), bot), -L);\n"
                    f"            var best = select(min(c + 0.5 * L, inner), max(c - 0.5 * L, min(ext, L)), ext > 0.0);\n"
                    + ridge +
                    f"            base = best;\n"
                    f"        }}\n"
                    f"        let t = h / L - floor(h / L) - 0.5;\n"
                    f"        base = base + {P(5)} * 4.0 * t * t;\n"
                    f"    }}\n")
            if node.method == "powder":
                body += (f"    let ds = {P(12)};\n"
                         f"    let B = L + 4.0 * {P(10)} * (1.0 + ds);\n"
                         f"    if ({P(10)} > 0.0 && abs(c) < B) {{\n"
                         f"        var val = 0.0;\n"
                         f"        var amp = 1.0;\n"
                         f"        var freq = 1.0;\n"
                         f"        for (var i = 0; i < 3; i = i + 1) {{\n"
                         f"            val = val + amp * ir_noise(p * ({P(11)} * freq));\n"
                         f"            freq = freq * 2.0;\n"
                         f"            amp = amp * 0.5;\n"
                         f"        }}\n"
                         f"        let tap = 2.0 * max(L, 1.0 / max(abs({P(11)}), 1e-6));\n"
                         f"        let down = max(-dot({name}_nrm(p, b, tap), a), 0.0);\n"
                         f"        let fade = clamp((B - abs(c)) / (0.5 * B), 0.0, 1.0);\n"
                         f"        base = base + {P(10)} * val * (1.0 + ds * down) * fade;\n"
                         f"    }}\n")
        if node.method in ("cnc", "powder"):
            out.append(nrm)
        out.append(f"{sig} {{\n" + head + body + "    return base;\n}\n")
        return name, end
    if t is n.Roughen:
        child, end = _emit(node.child, o + 3, counter, out, prefix)
        out.append(f"{sig} {{\n"
                   f"    let d = {child}(p, b);\n"
                   f"    var val = 0.0;\n"
                   f"    var amp = 1.0;\n"
                   f"    var freq = 1.0;\n"
                   f"    let n_oct = i32(ir_round({_p(o + 2)}));\n"
                   f"    for (var i = 0; i < n_oct; i = i + 1) {{\n"
                   f"        val = val + amp * ir_noise(p * ({_p(o)} * freq));\n"
                   f"        freq = freq * 2.0;\n"
                   f"        amp = amp * 0.5;\n"
                   f"    }}\n"
                   f"    return d + val * {_p(o + 1)};\n"
                   f"}}\n")
        return name, end
    if t is n.Displace:
        return _emit_displace(node, o, counter, out, prefix, name, sig)
    if t is n.Tile:
        child, end = _emit(node.child, o + 6, counter, out, prefix)
        body = ["    var q = p;"]
        for i, ax in enumerate("xyz"):
            per, half = _p(o + i), _p(o + 3 + i)
            body.append(f"    if ({per} > 0.0) {{\n"
                        f"        var r = 0.0;\n"
                        f"        if ({half} >= 0.0) {{\n"
                        f"            let t = p.{ax} / {per};\n"
                        f"            r = t - clamp(ir_round(t), floor(-{half}), floor({half}));\n"
                        f"        }} else {{\n"
                        f"            let t = p.{ax} / {per} + 0.5;\n"
                        f"            r = (t - floor(t)) - 0.5;\n"
                        f"        }}\n"
                        f"        q.{ax} = r * {per};\n"
                        f"    }}")
        out.append(f"{sig} {{\n" + "\n".join(body) + f"\n    return {child}(q, b);\n}}\n")
        return name, end
    if t is n.PatternLinear:
        child, end = _emit(node.child, o + 5, counter, out, prefix)
        out.append(f"{sig} {{\n"
                   f"    let d = normalize({_vec3(o)});\n"
                   f"    let sp = {_p(o + 3)};\n"
                   f"    let c = {_p(o + 4)};\n"
                   f"    let idx = clamp(ir_round(dot(p, d) / sp), floor(-(c - 1.0) / 2.0), floor((c - 1.0) / 2.0));\n"
                   f"    return {child}(p - d * (idx * sp), b);\n"
                   f"}}\n")
        return name, end
    if t is n.PatternGrid:
        child, end = _emit(node.child, o + 6, counter, out, prefix)
        out.append(f"{sig} {{\n"
                   f"    let sp = {_vec3(o)};\n"
                   f"    let lim = ({_vec3(o + 3)} - vec3<f32>(1.0)) / 2.0;\n"
                   f"    let idx = clamp(vec3<f32>(ir_round(p.x / sp.x), ir_round(p.y / sp.y), ir_round(p.z / sp.z)), floor(-lim), floor(lim));\n"
                   f"    return {child}(p - sp * idx, b);\n"
                   f"}}\n")
        return name, end
    if t is n.PatternCircular:
        child, end = _emit(node.child, o + 1, counter, out, prefix)
        out.append(f"{sig} {{\n"
                   f"    let r = sqrt(p.x * p.x + p.z * p.z);\n"
                   f"    let sector = 6.283185307179586 / {_p(o)};\n"
                   f"    var a = atan2(p.z, p.x);\n"
                   f"    a = a - floor(a / sector + 0.5) * sector;\n"
                   f"    return {child}(vec3<f32>(r * cos(a), p.y, r * sin(a)), b);\n"
                   f"}}\n")
        return name, end
    if t is n.Shell:
        child, end = _emit(node.child, o + 1, counter, out, prefix)
        out.append(f"{sig} {{ return abs({child}(p, b)) - {_p(o)}; }}\n")
        return name, end
    if t in _BLEND:
        fa, mid = _emit(node.a, o + 1, counter, out, prefix)
        fb, end = _emit(node.b, mid, counter, out, prefix)
        out.append(f"{sig} {{ return {_BLEND[t]}({fa}(p, b), {fb}(p, b), {_p(o)}); }}\n")
        return name, end
    raise TypeError(f"no WGSL rule for {t.__name__}")


_LEVEL_SET = {
    n.Gyroid: "ir_ls_gyroid", n.SchwarzP: "ir_ls_schwarz_p", n.SchwarzD: "ir_ls_schwarz_d",
    n.Lidinoid: "ir_ls_lidinoid", n.Neovius: "ir_ls_neovius",
    n.FischerKoch: "ir_ls_fischer_koch", n.SplitP: "ir_ls_split_p",
    n.GyroidShell: "ir_ls_gyroid",
}

_PRIMITIVE = {
    n.Torus: "ir_sd_torus", n.Cylinder: "ir_sd_cylinder", n.Pipe: "ir_sd_pipe",
    n.RoundedBox: "ir_sd_rounded_box", n.Ellipsoid: "ir_sd_ellipsoid",
    n.Helix: "ir_sd_helix", n.Thread: "ir_sd_thread_external",
    n.RoundedCylinder: "ir_sd_rounded_cylinder", n.Link: "ir_sd_link",
    n.RoundCone: "ir_sd_round_cone", n.Cone: "ir_sd_cone", n.Pyramid: "ir_sd_pyramid",
    n.HexPrism: "ir_sd_hex_prism", n.Octahedron: "ir_sd_octahedron",
    n.TriangularPrism: "ir_sd_triangular_prism", n.CutSphere: "ir_sd_cut_sphere",
    n.CutHollowSphere: "ir_sd_cut_hollow_sphere", n.SolidAngle: "ir_sd_solid_angle",
    n.DeathStar: "ir_sd_death_star", n.Vesica: "ir_sd_vesica",
}

_BLEND = {n.Union: "ir_union", n.Subtract: "ir_subtract", n.Intersect: "ir_intersect"}


def _emit_displace(node, o, counter, out, prefix, name, sig):
    """Displace (see nodes.Displace and fluidform.ir.displace, its NumPy twin):
    params center 0-2, rot 3-11, size 12-13, depth 14, sharp 15, radius 16,
    tap 17, band 18, lip 19."""
    from . import displace as dsp
    child, end = _emit(node.child, o + 20, counter, out, prefix)
    if node.height not in _grid_offsets:
        raise ValueError("a Displace node needs its height map packed (wgsl_emit.pack_grids)")
    base = _grid_offsets[node.height][0]
    nu, nv, _ = node.height.shape
    rep = "true" if node.repeat else "false"

    def h(u, v):
        return f"ir_height({base}u, {nu}, {nv}, {rep}, {u}, {v})"

    taps = " + ".join(f"vec3<f32>({k[0]:.1f}, {k[1]:.1f}, {k[2]:.1f}) * {child}(p + e * vec3<f32>({k[0]:.1f}, {k[1]:.1f}, {k[2]:.1f}), b)"
                      for k in dsp.TETRA)
    body = [
        f"    let d = {child}(p, b);",
        f"    let depth = {_p(o + 14)};",
        f"    if (abs(d) >= {_p(o + 18)}) {{ return select(d + max(-depth, 0.0), d - max(depth, 0.0), d > 0.0); }}",
        f"    let e = {_p(o + 17)};",
        f"    let g = ({taps}) / (4.0 * e);",
        f"    let nrm = g / max(length(g), {dsp.G_FLOOR!r});",
        f"    let r0 = vec3<f32>({_p(o + 3)}, {_p(o + 4)}, {_p(o + 5)});",
        f"    let r1 = vec3<f32>({_p(o + 6)}, {_p(o + 7)}, {_p(o + 8)});",
        f"    let r2 = vec3<f32>({_p(o + 9)}, {_p(o + 10)}, {_p(o + 11)});",
        f"    let dp = p - {_vec3(o)};",
        "    let ql = vec3<f32>(dot(r0, dp), dot(r1, dp), dot(r2, dp));",
        "    let nl = vec3<f32>(dot(r0, nrm), dot(r1, nrm), dot(r2, nrm));",
        f"    let su = {_p(o + 12)};",
        f"    let sv = {_p(o + 13)};",
    ]
    if node.mapping == "planar":
        body.append(f"    let hh = clamp(nl.z, 0.0, 1.0) * {h('ql.x / su + 0.5', 'ql.y / sv + 0.5')};")
    elif node.mapping == "triplanar":
        body += [
            f"    let k = {_p(o + 15)};",
            "    let a = pow(max(abs(nl), vec3<f32>(1e-6)), vec3<f32>(k));",
            "    var w = a / max(a.x + a.y + a.z, pow(3.0, 1.0 - 0.5 * k));",
            "    w = w + (1.0 - (w.x + w.y + w.z)) / 3.0;",
            f"    let hh = w.x * {h('ql.y / su + 0.5', 'ql.z / sv + 0.5')}"
            f" + w.y * {h('ql.z / su + 0.5', 'ql.x / sv + 0.5')}"
            f" + w.z * {h('ql.x / su + 0.5', 'ql.y / sv + 0.5')};",
        ]
    else:
        body += [
            f"    let rr = {_p(o + 16)};",
            "    let r = length(ql.xy);",
            # whole tiles for a pattern; a picture placed once keeps its width
            # and fades to zero over tap of arc toward the seam (displace.cyl_seam)
            ("    let count = max(round(2.0 * IR_PI * rr / su), 1.0);" if node.repeat
             else "    let count = 2.0 * IR_PI * rr / su;"),
            "    let ang = atan2(ql.y, ql.x);",
            "    let u = ang / (2.0 * IR_PI) * count + 0.5;",
            "    let facing = clamp((nl.x * ql.x + nl.y * ql.y) / max(r, 1e-9), 0.0, 1.0);",
            f"    var fade = clamp((r - {dsp.FADE_LO!r} * rr) / ({dsp.FADE_HI - dsp.FADE_LO!r} * rr), 0.0, 1.0);",
        ]
        if not node.repeat:
            body.append("    fade = fade * clamp((IR_PI - abs(ang)) * rr / e, 0.0, 1.0);")
        body += [
            f"    let hh = facing * fade * {h('u', 'ql.z / sv + 0.5')};",
        ]
    body += [f"    let gi = (d - depth * hh) / {_p(o + 19)};",
             "    if (gi >= 0.0) { return max(gi, d - max(depth, 0.0)); }",
             "    return min(gi, d + max(-depth, 0.0));"]
    out.append(f"{sig} {{\n" + "\n".join(body) + "\n}\n")
    return name, end
