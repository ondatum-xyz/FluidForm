
    let wall = k[0];
    let nch = u32(k[1]);
    let nst = u32(k[2]);
    let npd = u32(k[3]);
    let nbs = u32(k[4]);
    let nbl = u32(k[5]);
    let kb = k[6];
    let hm = k[7];
    let wc = k[15];
    let lo = vec3<f32>(k[8], k[9], k[10]);
    let hi = vec3<f32>(k[11], k[12], k[13]);
    let nft = u32(k[16]);
    let oc = 20u;
    let on = oc + 8u * nch;
    var nn = 0u;
    if (nch > 0u) { nn = u32(k[oc + 8u * (nch - 1u)]) + u32(k[oc + 8u * (nch - 1u) + 1u]); }
    let os = on + 5u * nn;
    let op = os + 5u * nst;
    let ob = op + 8u * npd;
    let ol = ob + 11u * nbs;
    let oft = ol + 5u * nbl;
    var bore = 1e9;
    for (var c = 0u; c < nch; c = c + 1u) {
        let t = oc + 8u * c;
        let blo = vec3<f32>(k[t + 2u], k[t + 3u], k[t + 4u]);
        let bhi = vec3<f32>(k[t + 5u], k[t + 6u], k[t + 7u]);
        let dq = max(max(blo - p, p - bhi), vec3<f32>(0.0));
        if (length(dq) > max(bore, 0.0)) { continue; }
        let s0 = u32(k[t]);
        let n = u32(k[t + 1u]);
        for (var i = s0; i + 1u < s0 + n; i = i + 1u) {
            let ia = on + 5u * i;
            let ib = ia + 5u;
            let qa = vec3<f32>(k[ia], k[ia + 1u], k[ia + 2u]);
            let qb = vec3<f32>(k[ib], k[ib + 1u], k[ib + 2u]);
            let ra = k[ia + 3u];
            let rb = k[ib + 3u];
            // a sphere round the segment holds its bore: skip it if it can't win (never changes the min)
            if (length(p - 0.5 * (qa + qb)) - 0.5 * length(qb - qa) - max(ra, rb) * (1.0 + hm) > max(bore, 0.0)) {
                continue;
            }
            // node tangents: the bisector of the bend at each node, the segment itself at a channel's ends
            let e = normalize(qb - qa);
            var ta = e;
            var tb = e;
            if (i > s0) { ta = normalize(e + normalize(qa - vec3<f32>(k[ia - 5u], k[ia - 4u], k[ia - 3u]))); }
            if (i + 2u < s0 + n) { tb = normalize(e + normalize(vec3<f32>(k[ib + 5u], k[ib + 6u], k[ib + 7u]) - qb)); }
            var wp = k[ia + 4u];
            var wn = k[ib + 4u];
            if (i > s0) { wp = k[ia - 1u]; }
            if (i + 2u < s0 + n) { wn = k[ib + 9u]; }
            bore = min(bore, u_seg(p, qa, qb, ra, rb, k[ia + 4u], k[ib + 4u], hm, wc, ta, tb, i == s0, i + 2u == s0 + n,
                                     wp, wn, k[0] + k[6] + 1.0));
        }
    }
    let qe = abs(p - 0.5 * (lo + hi)) - 0.5 * (hi - lo);
    let env = length(max(qe, vec3<f32>(0.0))) + min(max(qe.x, max(qe.y, qe.z)), 0.0);
    if (k[14] > 0.5) { return max(bore, env); }
    var body = bore - wall;
    for (var i = 0u; i < nst; i = i + 1u) {
        let s = os + 5u * i;
        let yy = clamp(p.y, k[s + 3u], k[s + 2u]);
        let d = length(vec3<f32>(p.x - k[s], p.y - yy, p.z - k[s + 1u])) - k[s + 4u];
        body = u_smin(body, d, kb);
    }
    for (var i = 0u; i < npd; i = i + 1u) {
        let s = op + 8u * i;
        let cx = k[s];
        let cz = k[s + 1u];
        let ytop = k[s + 2u];
        let hx = k[s + 3u];
        let hz = k[s + 4u];
        let depth = k[s + 6u];
        let q = abs(p - vec3<f32>(cx, ytop - 0.5 * depth, cz)) - vec3<f32>(hx, 0.5 * depth, hz);
        let bx = length(max(q, vec3<f32>(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
        let yf = ytop - k[s + 5u];
        let hop_x = ((abs(p.x - cx) - hx) - (p.y - yf)) * 0.70710678;
        let hop_z = ((abs(p.z - cz) - hz) - (p.y - yf)) * 0.70710678;
        body = u_smin(body, max(bx, max(hop_x, hop_z)), kb);
    }
    for (var i = 0u; i < nbs; i = i + 1u) {
        let s = ob + 11u * i;
        let d = u_boss(p, vec3<f32>(k[s], k[s + 1u], k[s + 2u]), vec3<f32>(k[s + 3u], k[s + 4u], k[s + 5u]),
                         k[s + 6u], k[s + 7u], k[s + 8u], hm);
        body = u_smin(body, d, kb);
    }
    for (var i = 0u; i < nft; i = i + 1u) {
        let s = oft + 7u * i;
        let rad = length(vec2<f32>(p.x - k[s], p.z - k[s + 1u]));
        let yy = clamp(p.y, lo.y - 1.0, k[s + 2u]);
        let column = length(vec2<f32>(rad, p.y - yy)) - k[s + 3u];
        let rf = k[s + 4u];
        let disc = max(max(rad - rf, (rad - rf + p.y - lo.y - 6.0) * 0.70710678), lo.y - 1.0 - p.y);
        body = u_smin(body, min(column, disc), kb);
    }
    body = max(body, env);
    var holes = bore;
    for (var i = 0u; i < nbl; i = i + 1u) {
        let s = ol + 5u * i;
        let d = max(length(vec2<f32>(p.x - k[s], p.z - k[s + 1u])) - k[s + 3u],
                    max(k[s + 2u] - k[s + 4u] - p.y, p.y - k[s + 2u] - 1.0));
        holes = min(holes, d);
    }
    for (var i = 0u; i < nbs; i = i + 1u) {
        let s = ob + 11u * i;
        if (k[s + 9u] > 0.0) {
            holes = min(holes, u_port_hole(p, vec3<f32>(k[s], k[s + 1u], k[s + 2u]),
                                             vec3<f32>(k[s + 3u], k[s + 4u], k[s + 5u]), k[s + 9u], k[s + 10u], wc, hm));
        }
    }
    for (var i = 0u; i < nft; i = i + 1u) {
        let s = oft + 7u * i;
        let d = length(vec2<f32>(p.x - k[s], p.z - k[s + 1u])) - k[s + 5u];
        holes = min(holes, max(max(d, (d + p.y - lo.y - k[s + 6u]) * 0.70710678), lo.y - 2.0 - p.y));
    }
    return max(body, -min(holes, wall + 1.0));
