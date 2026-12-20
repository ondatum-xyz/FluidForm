
fn u_tear(u: f32, v: f32, r: f32, w: f32, hm: f32) -> f32 {
    let hh = r * (1.0 + w * hm);
    let c = r / hh;
    let s = sqrt(max(1.0 - c * c, 0.0));
    let e = s * v - c * u;
    if (e <= 0.0) { return length(vec2<f32>(u, v)) - r; }
    if (e >= hh * s) { return length(vec2<f32>(u, v - hh)); }
    return s * u + c * v - r;
}

fn u_cap(p: vec3<f32>, q: vec3<f32>, r: f32, w: f32, hm: f32) -> f32 {
    let d = p - q;
    return u_tear(length(d.xz), d.y, r, w, hm);
}

fn u_prism(p: vec3<f32>, q: vec3<f32>, t: vec3<f32>, r: f32, g: f32, w0: f32, hm: f32) -> f32 {
    let d = p - q;
    let s = dot(d, t);
    let v = d - s * t;
    var up = vec3<f32>(0.0, 1.0, 0.0) - t.y * t;
    let ul = length(up);
    var w = w0;
    if (ul < 1e-4) { up = vec3<f32>(1.0, 0.0, 0.0); w = 0.0; } else { up = up / ul; }
    let qv = dot(v, up);
    return u_tear(length(v - qv * up), qv, max(r + g * s, 0.05), w, hm);
}

fn u_seg(p: vec3<f32>, qa: vec3<f32>, qb: vec3<f32>, ra: f32, rb: f32, wa: f32, wb: f32, hm: f32, wc: f32,
           ta: vec3<f32>, tb: vec3<f32>, first: bool, last: bool, wp: f32, wn: f32, far: f32) -> f32 {
    // the swept segment (see _seg_bore)
    let ba = qb - qa;
    let l2 = max(dot(ba, ba), 1e-12);
    let pa = p - qa;
    let dt = tb - ta;
    let A = dot(pa, ta);
    let B = dot(pa, dt) - dot(ba, ta);
    let C = -dot(ba, dt);
    let disc = B * B - 4.0 * A * C;
    var sg = 1.0;
    if (B < 0.0) { sg = -1.0; }
    let den = B + sg * sqrt(max(disc, 0.0));
    var h = -1.0;
    if (abs(den) > 1e-12) { h = -2.0 * A / den; }
    // the centre on the Hermite curve through qa, qb with tangents ta, tb: two Newton steps (see _seg_bore)
    let ln = sqrt(l2);
    let La = ln * ta;
    let Lb = ln * tb;
    for (var it = 0; it < 2; it = it + 1) {
        let x = clamp(h, -0.5, 1.5);
        let x2 = x * x;
        let x3 = x2 * x;
        let cen = (2.0 * x3 - 3.0 * x2 + 1.0) * qa + (x3 - 2.0 * x2 + x) * La + (-2.0 * x3 + 3.0 * x2) * qb + (x3 - x2) * Lb;
        let dcen = (6.0 * x2 - 6.0 * x) * (qa - qb) + (3.0 * x2 - 4.0 * x + 1.0) * La + (3.0 * x2 - 2.0 * x) * Lb;
        let Th = ta + x * dt;
        let q = p - cen;
        let fd = -dot(dcen, Th) + dot(q, dt);
        h = x;
        if (abs(fd) > 1e-9) { h = x - dot(q, Th) / fd; }
    }
    let hc = clamp(h, 0.0, 1.0);
    let c2 = hc * hc;
    let c3 = c2 * hc;
    let cen = (2.0 * c3 - 3.0 * c2 + 1.0) * qa + (c3 - 2.0 * c2 + hc) * La + (-2.0 * c3 + 3.0 * c2) * qb + (c3 - c2) * Lb;
    let T = normalize(ta + hc * dt);
    var v = p - cen;
    v = v - dot(v, T) * T;
    var up = vec3<f32>(0.0, 1.0, 0.0) - T.y * T;
    let ul = length(up);
    // crown weight: Catmull-Rom through the nodes, held between wa and wb (see _crown_blend)
    let h2 = hc * hc;
    let h3 = h2 * hc;
    var w = (2.0 * h3 - 3.0 * h2 + 1.0) * wa + (h3 - 2.0 * h2 + hc) * 0.5 * (wb - wp)
          + (-2.0 * h3 + 3.0 * h2) * wb + (h3 - h2) * 0.5 * (wn - wa);
    w = clamp(w, min(wa, wb), max(wa, wb));
    if (ul < 1e-4) { up = vec3<f32>(1.0, 0.0, 0.0); w = 0.0; } else { up = up / ul; }
    let qv = dot(v, up);
    let d2 = u_tear(length(v - qv * up), qv, ra + hc * (rb - ra), w, hm);
    let reach = max(ra, rb) * (1.0 + hm) + 0.125 * ln * length(dt);
    let hs = clamp(dot(pa, ba) / l2, 0.0, 1.0);
    let rad = length(pa - hs * ba);
    let eb = dot(p - qb, tb);
    let ex = max(-A, eb);
    let lb = max(rad - reach, ex);
    var res = lb;
    let edge = reach + far;
    let near = rad < edge;
    if (near && disc >= 0.0 && h >= -1e-3 && h <= 1.001) {
        res = min(d2, lb + edge - rad);
    } else if (near) {
        res = lb + edge - rad;      // >= far: the neighbour's value is exact here
        if ((-A > 0.0 && first) || (eb > 0.0 && last)) {
            res = min(select(ex, length(vec2<f32>(d2, ex)), d2 > 0.0), lb + edge - rad);
        }
    }
    let g = (rb - ra) / ln;
    if (first) {
        res = min(res, max(u_cap(p, qa, ra, max(wa, wc), hm), u_prism(p, qa, ta, ra, g, wa, hm)));
    }
    if (last) {
        res = min(res, max(u_cap(p, qb, rb, max(wb, wc), hm), u_prism(p, qb, tb, rb, g, wb, hm)));
    }
    return res;
}

fn u_smin(a: f32, c: f32, k: f32) -> f32 {
    let h = max(k - abs(a - c), 0.0) / k;
    return min(a, c) - h * h * k * 0.25;
}

fn u_boss(p: vec3<f32>, o: vec3<f32>, ax: vec3<f32>, R: f32, L: f32, w0: f32, hm: f32) -> f32 {
    let v = p - o;
    let al = dot(v, ax);
    var up = vec3<f32>(0.0, 1.0, 0.0) - ax.y * ax;
    let ul = length(up);
    var w = w0;
    if (ul < 1e-4) { up = vec3<f32>(1.0, 0.0, 0.0); w = 0.0; } else { up = up / ul; }
    let qv = dot(v, up);
    let side = v - al * ax - qv * up;
    let d2 = u_tear(length(side), -qv, R, w, hm);
    return max(max(d2, (d2 + al - L) * 0.70710678), -al - 2.0);
}

fn u_port_hole(p: vec3<f32>, o: vec3<f32>, ax: vec3<f32>, rt: f32, depth: f32, w0: f32, hm: f32) -> f32 {
    let v = p - o;
    let al = dot(v, ax);
    var up = vec3<f32>(0.0, 1.0, 0.0) - ax.y * ax;
    let ul = length(up);
    var w = w0;
    if (ul < 1e-4) { up = vec3<f32>(1.0, 0.0, 0.0); w = 0.0; } else { up = up / ul; }
    let qv = dot(v, up);
    let side = v - al * ax - qv * up;
    let d2 = u_tear(length(side), qv, rt, w, hm);
    return max(max(d2, (d2 + al - depth) * 0.70710678), -al - 2.0);
}
