//! Lewiner marching cubes, a line-by-line port of scikit-image's
//! `_marching_cubes_lewiner_cy.pyx` (BSD-3-Clause), so the mesh is the same:
//! same tables, ambiguity tests, interpolation, vertex sharing and order.
//! Run over slabs of z-layers in parallel; the slabs are stitched so the
//! vertex order is the one the sequential sweep gives.

use crate::luts::*;
use rayon::prelude::*;

const FLT_EPSILON: f64 = f64::EPSILON; // np.spacing(1.0)

const EDGE_X: [[i32; 2]; 12] = [[0,1],[1,1],[1,0],[0,0], [0,1],[1,1],[1,0],[0,0], [0,0],[1,1],[1,1],[0,0]];
const EDGE_Y: [[i32; 2]; 12] = [[0,0],[0,1],[1,1],[1,0], [0,0],[0,1],[1,1],[1,0], [0,0],[0,0],[1,1],[1,1]];
const EDGE_Z: [[i32; 2]; 12] = [[0,0],[0,0],[0,0],[0,0], [1,1],[1,1],[1,1],[1,1], [0,1],[0,1],[0,1],[0,1]];

pub struct SlabOut {
    pub verts: Vec<[f32; 3]>,   // (x, y, z) = (axis2, axis1, axis0)
    pub normals: Vec<[f32; 3]>, // un-normalised gradient sums
    pub faces: Vec<i32>,        // local vertex indices
    pub bottom: Vec<(u32, u32)>, // (local vertex, face-layer slot) on the slab's bottom plane
    pub top: Vec<i32>,          // face layer of the slab's top plane (local indices)
}

struct Cell<'a> {
    nx: usize,
    x: i32, y: i32, z: i32,
    v: [f64; 8],
    vv: [f64; 8],
    vg: [f64; 24],
    vmax: f64,
    v12: [f64; 3],
    v12g: [f64; 3],
    v12_calc: bool,
    index: usize,
    layer1: Vec<i32>,
    layer2: Vec<i32>,
    first_layer: bool,
    track_bottom: bool,
    out: &'a mut SlabOut,
}

impl<'a> Cell<'a> {
    fn new_z_value(&mut self) {
        std::mem::swap(&mut self.layer1, &mut self.layer2);
        self.layer2.fill(-1);
    }

    #[inline(always)]
    fn add_vertex(&mut self, x: f64, y: f64, z: f64) -> i32 {
        self.out.verts.push([x as f32, y as f32, z as f32]);
        self.out.normals.push([0.0; 3]);
        (self.out.verts.len() - 1) as i32
    }

    #[inline(always)]
    fn add_gradient(&mut self, vi: i32, gx: f32, gy: f32, gz: f32) {
        let n = &mut self.out.normals[vi as usize];
        n[0] += gx; n[1] += gy; n[2] += gz;
    }

    #[inline(always)]
    fn add_gradient_from_index(&mut self, vi: i32, i: usize, s: f64) {
        let (a, b, c) = (self.vg[i * 3] * s, self.vg[i * 3 + 1] * s, self.vg[i * 3 + 2] * s);
        self.add_gradient(vi, a as f32, b as f32, c as f32);
    }

    fn prepare(&mut self) {
        let v = &self.v;
        self.vv = [v[0], v[1], v[3], v[2], v[4], v[5], v[7], v[6]];
        let (mut vmin, mut vmax) = (0.0f64, 0.0f64);
        for &a in &self.vv { if a > vmax { vmax = a; } if a < vmin { vmin = a; } }
        self.vmax = vmax - vmin;
        let (v0, v1, v2, v3, v4, v5, v6, v7) = (v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]);
        self.vg = [v0 - v1, v0 - v3, v0 - v4,
                   v0 - v1, v1 - v2, v1 - v5,
                   v3 - v2, v1 - v2, v2 - v6,
                   v3 - v2, v0 - v3, v3 - v7,
                   v4 - v5, v4 - v7, v0 - v4,
                   v4 - v5, v5 - v6, v1 - v5,
                   v7 - v6, v5 - v6, v2 - v6,
                   v7 - v6, v4 - v7, v3 - v7];
    }

    fn calculate_center_vertex(&mut self) {
        let w: [f64; 8] = std::array::from_fn(|i| 1.0 / (FLT_EPSILON + self.v[i].abs()));
        let (mut fx, mut fy, mut fz, mut ff) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        const P: [[f64; 3]; 8] = [[0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[0.,1.,0.],[0.,0.,1.],[1.,0.,1.],[1.,1.,1.],[0.,1.,1.]];
        for i in 0..8 {
            fx += P[i][0] * w[i]; fy += P[i][1] * w[i]; fz += P[i][2] * w[i]; ff += w[i];
        }
        self.v12 = [self.x as f64 + fx / ff, self.y as f64 + fy / ff, self.z as f64 + fz / ff];
        for c in 0..3 {
            let g = &self.vg;
            self.v12g[c] = w[0]*g[c] + w[1]*g[3+c] + w[2]*g[6+c] + w[3]*g[9+c]
                + w[4]*g[12+c] + w[5]*g[15+c] + w[6]*g[18+c] + w[7]*g[21+c];
        }
        self.v12_calc = true;
    }

    /// (layer: 1 or 2, slot)
    #[inline(always)]
    fn index_in_facelayer(&self, vi: i32) -> (u8, usize) {
        let mut i = self.nx * self.y as usize + self.x as usize;
        let mut j = 0usize;
        let layer;
        if vi < 8 {
            let mut v = vi;
            if v < 4 { layer = 1; } else { v -= 4; layer = 2; }
            match v { 1 => { i += 1; j = 1; } 2 => { i += self.nx; } 3 => { j = 1; } _ => {} }
        } else if vi < 12 {
            layer = 1; j = 2;
            match vi { 9 => { i += 1; } 10 => { i += self.nx + 1; } 11 => { i += self.nx; } _ => {} }
        } else {
            layer = 1; j = 3;
        }
        (layer, 4 * i + j)
    }

    #[inline(always)]
    fn add_face_from_edge(&mut self, vi: i32) {
        let (layer, slot) = self.index_in_facelayer(vi);
        let mut idx = if layer == 1 { self.layer1[slot] } else { self.layer2[slot] };
        if vi == 12 {
            if !self.v12_calc { self.calculate_center_vertex(); }
            if idx < 0 {
                idx = self.add_vertex(self.v12[0], self.v12[1], self.v12[2]);
                self.layer1[slot] = idx;
            }
            self.out.faces.push(idx);
            let g = self.v12g;
            self.add_gradient(idx, g[0] as f32, g[1] as f32, g[2] as f32);
        } else {
            let e = vi as usize;
            let (dx1, dx2) = (EDGE_X[e][0], EDGE_X[e][1]);
            let (dy1, dy2) = (EDGE_Y[e][0], EDGE_Y[e][1]);
            let (dz1, dz2) = (EDGE_Z[e][0], EDGE_Z[e][1]);
            let i1 = (dz1 * 4 + dy1 * 2 + dx1) as usize;
            let i2 = (dz2 * 4 + dy2 * 2 + dx2) as usize;
            let t1 = 1.0 / (FLT_EPSILON + self.vv[i1].abs());
            let t2 = 1.0 / (FLT_EPSILON + self.vv[i2].abs());
            if idx < 0 {
                let (mut fx, mut fy, mut fz, mut ff) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
                fx += dx1 as f64 * t1; fy += dy1 as f64 * t1; fz += dz1 as f64 * t1; ff += t1;
                fx += dx2 as f64 * t2; fy += dy2 as f64 * t2; fz += dz2 as f64 * t2; ff += t2;
                idx = self.add_vertex(self.x as f64 + fx / ff, self.y as f64 + fy / ff, self.z as f64 + fz / ff);
                if layer == 1 {
                    self.layer1[slot] = idx;
                    if self.first_layer && self.track_bottom && vi < 4 {
                        self.out.bottom.push((idx as u32, slot as u32));
                    }
                } else {
                    self.layer2[slot] = idx;
                }
            }
            self.out.faces.push(idx);
            self.add_gradient_from_index(idx, i1, t1);
            self.add_gradient_from_index(idx, i2, t2);
        }
    }

    fn add_triangles(&mut self, lut: &Lut, li: usize, nt: usize) {
        self.prepare();
        for i in 0..nt { for j in 0..3 { let vi = lut.get2(li, i * 3 + j); self.add_face_from_edge(vi); } }
    }

    fn add_triangles2(&mut self, lut: &Lut, li: usize, li2: usize, nt: usize) {
        self.prepare();
        for i in 0..nt { for j in 0..3 { let vi = lut.get3(li, li2, i * 3 + j); self.add_face_from_edge(vi); } }
    }

    fn test_face(&self, face: i32) -> bool {
        let v = &self.v;
        let (a, b, c, d) = match face.abs() {
            1 => (v[0], v[4], v[5], v[1]),
            2 => (v[1], v[5], v[6], v[2]),
            3 => (v[2], v[6], v[7], v[3]),
            4 => (v[3], v[7], v[4], v[0]),
            5 => (v[0], v[3], v[2], v[1]),
            6 => (v[4], v[7], v[6], v[5]),
            _ => (0.0, 0.0, 0.0, 0.0),
        };
        let ac_bd = a * c - b * d;
        if ac_bd > -FLT_EPSILON && ac_bd < FLT_EPSILON { face >= 0 } else { face as f64 * a * ac_bd >= 0.0 }
    }

    fn test_internal(&self, case: i32, config: usize, subconfig: usize, s: i32) -> bool {
        let v = &self.v;
        let (v0, v1, v2, v3, v4, v5, v6, v7) = (v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]);
        let (mut at, mut bt, mut ct, mut dt) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        if case == 4 || case == 10 {
            let a = (v4 - v0) * (v6 - v2) - (v7 - v3) * (v5 - v1);
            let b = v2 * (v4 - v0) + v0 * (v6 - v2) - v1 * (v7 - v3) - v3 * (v5 - v1);
            let t = -b / (2.0 * a + FLT_EPSILON);
            if t < 0.0 || t > 1.0 { return s > 0; }
            at = v0 + (v4 - v0) * t;
            bt = v3 + (v7 - v3) * t;
            ct = v2 + (v6 - v2) * t;
            dt = v1 + (v5 - v1) * t;
        } else if case == 6 || case == 7 || case == 12 || case == 13 {
            let edge = match case {
                6 => TEST6.get2(config, 2),
                7 => TEST7.get2(config, 4),
                12 => TEST12.get2(config, 3),
                _ => TILING13_5_1.get3(config, subconfig, 0),
            };
            let t;
            match edge {
                0 => { t = v0 / (v0 - v1 + FLT_EPSILON); bt = v3 + (v2 - v3) * t; ct = v7 + (v6 - v7) * t; dt = v4 + (v5 - v4) * t; }
                1 => { t = v1 / (v1 - v2 + FLT_EPSILON); bt = v0 + (v3 - v0) * t; ct = v4 + (v7 - v4) * t; dt = v5 + (v6 - v5) * t; }
                2 => { t = v2 / (v2 - v3 + FLT_EPSILON); bt = v1 + (v0 - v1) * t; ct = v5 + (v4 - v5) * t; dt = v6 + (v7 - v6) * t; }
                3 => { t = v3 / (v3 - v0 + FLT_EPSILON); bt = v2 + (v1 - v2) * t; ct = v6 + (v5 - v6) * t; dt = v7 + (v4 - v7) * t; }
                4 => { t = v4 / (v4 - v5 + FLT_EPSILON); bt = v7 + (v6 - v7) * t; ct = v3 + (v2 - v3) * t; dt = v0 + (v1 - v0) * t; }
                5 => { t = v5 / (v5 - v6 + FLT_EPSILON); bt = v4 + (v7 - v4) * t; ct = v0 + (v3 - v0) * t; dt = v1 + (v2 - v1) * t; }
                6 => { t = v6 / (v6 - v7 + FLT_EPSILON); bt = v5 + (v4 - v5) * t; ct = v1 + (v0 - v1) * t; dt = v2 + (v3 - v2) * t; }
                7 => { t = v7 / (v7 - v4 + FLT_EPSILON); bt = v6 + (v5 - v6) * t; ct = v2 + (v1 - v2) * t; dt = v3 + (v0 - v3) * t; }
                8 => { t = v0 / (v0 - v4 + FLT_EPSILON); bt = v3 + (v7 - v3) * t; ct = v2 + (v6 - v2) * t; dt = v1 + (v5 - v1) * t; }
                9 => { t = v1 / (v1 - v5 + FLT_EPSILON); bt = v0 + (v4 - v0) * t; ct = v3 + (v7 - v3) * t; dt = v2 + (v6 - v2) * t; }
                10 => { t = v2 / (v2 - v6 + FLT_EPSILON); bt = v1 + (v5 - v1) * t; ct = v0 + (v4 - v0) * t; dt = v3 + (v7 - v3) * t; }
                11 => { t = v3 / (v3 - v7 + FLT_EPSILON); bt = v2 + (v6 - v2) * t; ct = v1 + (v5 - v1) * t; dt = v0 + (v4 - v0) * t; }
                _ => {}
            }
            let _ = t;
            at = 0.0;
        }
        let mut test = 0;
        if at >= 0.0 { test += 1; }
        if bt >= 0.0 { test += 2; }
        if ct >= 0.0 { test += 4; }
        if dt >= 0.0 { test += 8; }
        match test {
            0 | 1 | 2 | 3 | 4 | 6 | 8 | 9 | 12 => s > 0,
            5 => { if at * ct - bt * dt < FLT_EPSILON { s > 0 } else { false } }
            10 => { if at * ct - bt * dt >= FLT_EPSILON { s > 0 } else { false } }
            7 | 11 | 13 | 14 | 15 => s < 0,
            _ => false,
        }
    }

    fn big_switch(&mut self, case: i32, config: usize) {
        let mut subconfig: usize = 0;
        match case {
            1 => self.add_triangles(&TILING1, config, 1),
            2 => self.add_triangles(&TILING2, config, 2),
            3 => {
                if self.test_face(TEST3.get1(config)) { self.add_triangles(&TILING3_2, config, 4) }
                else { self.add_triangles(&TILING3_1, config, 2) }
            }
            4 => {
                if self.test_internal(case, config, subconfig, TEST4.get1(config)) { self.add_triangles(&TILING4_1, config, 2) }
                else { self.add_triangles(&TILING4_2, config, 6) }
            }
            5 => self.add_triangles(&TILING5, config, 3),
            6 => {
                if self.test_face(TEST6.get2(config, 0)) { self.add_triangles(&TILING6_2, config, 5) }
                else if self.test_internal(case, config, subconfig, TEST6.get2(config, 1)) { self.add_triangles(&TILING6_1_1, config, 3) }
                else { self.add_triangles(&TILING6_1_2, config, 9) }
            }
            7 => {
                if self.test_face(TEST7.get2(config, 0)) { subconfig += 1; }
                if self.test_face(TEST7.get2(config, 1)) { subconfig += 2; }
                if self.test_face(TEST7.get2(config, 2)) { subconfig += 4; }
                match subconfig {
                    0 => self.add_triangles(&TILING7_1, config, 3),
                    1 => self.add_triangles2(&TILING7_2, config, 0, 5),
                    2 => self.add_triangles2(&TILING7_2, config, 1, 5),
                    3 => self.add_triangles2(&TILING7_3, config, 0, 9),
                    4 => self.add_triangles2(&TILING7_2, config, 2, 5),
                    5 => self.add_triangles2(&TILING7_3, config, 1, 9),
                    6 => self.add_triangles2(&TILING7_3, config, 2, 9),
                    _ => {
                        if self.test_internal(case, config, subconfig, TEST7.get2(config, 3)) { self.add_triangles(&TILING7_4_2, config, 9) }
                        else { self.add_triangles(&TILING7_4_1, config, 5) }
                    }
                }
            }
            8 => self.add_triangles(&TILING8, config, 2),
            9 => self.add_triangles(&TILING9, config, 4),
            10 => {
                if self.test_face(TEST10.get2(config, 0)) {
                    if self.test_face(TEST10.get2(config, 1)) { self.add_triangles(&TILING10_1_1_, config, 4) }
                    else { self.add_triangles(&TILING10_2, config, 8) }
                } else if self.test_face(TEST10.get2(config, 1)) { self.add_triangles(&TILING10_2_, config, 8) }
                else if self.test_internal(case, config, subconfig, TEST10.get2(config, 2)) { self.add_triangles(&TILING10_1_1, config, 4) }
                else { self.add_triangles(&TILING10_1_2, config, 8) }
            }
            11 => self.add_triangles(&TILING11, config, 4),
            12 => {
                if self.test_face(TEST12.get2(config, 0)) {
                    if self.test_face(TEST12.get2(config, 1)) { self.add_triangles(&TILING12_1_1_, config, 4) }
                    else { self.add_triangles(&TILING12_2, config, 8) }
                } else if self.test_face(TEST12.get2(config, 1)) { self.add_triangles(&TILING12_2_, config, 8) }
                else if self.test_internal(case, config, subconfig, TEST12.get2(config, 2)) { self.add_triangles(&TILING12_1_1, config, 4) }
                else { self.add_triangles(&TILING12_1_2, config, 8) }
            }
            13 => {
                for (k, bit) in [1usize, 2, 4, 8, 16, 32].iter().enumerate() {
                    if self.test_face(TEST13.get2(config, k)) { subconfig += bit; }
                }
                let sc = SUBCONFIG13.get1(subconfig);
                match sc {
                    0 => self.add_triangles(&TILING13_1, config, 4),
                    1..=6 => self.add_triangles2(&TILING13_2, config, (sc - 1) as usize, 6),
                    7..=18 => self.add_triangles2(&TILING13_3, config, (sc - 7) as usize, 10),
                    19..=22 => self.add_triangles2(&TILING13_4, config, (sc - 19) as usize, 12),
                    23..=26 => {
                        let sub = (sc - 23) as usize;
                        if self.test_internal(case, config, sub, TEST13.get2(config, 6)) { self.add_triangles2(&TILING13_5_1, config, sub, 6) }
                        else { self.add_triangles2(&TILING13_5_2, config, sub, 10) }
                    }
                    27..=38 => self.add_triangles2(&TILING13_3_, config, (sc - 27) as usize, 10),
                    39..=44 => self.add_triangles2(&TILING13_2_, config, (sc - 39) as usize, 6),
                    45 => self.add_triangles(&TILING13_1_, config, 4),
                    _ => {}
                }
            }
            14 => self.add_triangles(&TILING14, config, 4),
            _ => {}
        }
    }
}

/// March cells with z in [z0, z1) of the volume `im` (shape nz, ny, nx, C order).
fn march_slab(im: &[f32], nx: usize, ny: usize, z0: usize, z1: usize, level: f64, track_bottom: bool) -> SlabOut {
    let mut out = SlabOut { verts: Vec::new(), normals: Vec::new(), faces: Vec::new(), bottom: Vec::new(), top: Vec::new() };
    let layer = nx * ny * 4;
    let mut cell = Cell {
        nx, x: 0, y: 0, z: 0, v: [0.0; 8], vv: [0.0; 8], vg: [0.0; 24], vmax: 0.0,
        v12: [0.0; 3], v12g: [0.0; 3], v12_calc: false, index: 0,
        layer1: vec![-1; layer], layer2: vec![-1; layer], first_layer: true, track_bottom, out: &mut out,
    };
    let at = |z: usize, y: usize, x: usize| -> f64 { im[(z * ny + y) * nx + x] as f64 };
    for z in z0..z1 {
        cell.new_z_value();
        cell.first_layer = z == z0;
        for y in 0..ny - 1 {
            // Fast skip: rows with no sign change in any of the 4 sample rows that bound them.
            for x in 0..nx - 1 {
                let v = [at(z, y, x) - level, at(z, y, x + 1) - level, at(z, y + 1, x + 1) - level, at(z, y + 1, x) - level,
                         at(z + 1, y, x) - level, at(z + 1, y, x + 1) - level, at(z + 1, y + 1, x + 1) - level, at(z + 1, y + 1, x) - level];
                let mut index = 0usize;
                for (k, a) in v.iter().enumerate() { if *a > 0.0 { index |= 1 << k; } }
                let case = CASES.get2(index, 0);
                if case > 0 {
                    cell.x = x as i32; cell.y = y as i32; cell.z = z as i32;
                    cell.v = v; cell.index = index; cell.v12_calc = false;
                    let config = CASES.get2(index, 1) as usize;
                    cell.big_switch(case, config);
                }
            }
        }
    }
    let top = std::mem::take(&mut cell.layer2);
    drop(cell);
    out.top = top;
    out
}

pub struct Mesh {
    pub verts: Vec<[f32; 3]>,   // (axis0, axis1, axis2)
    pub normals: Vec<[f32; 3]>, // unit, (axis0, axis1, axis2)
    pub faces: Vec<[i64; 3]>,   // skimage's 'descent' winding
}

/// skimage.measure.marching_cubes(im, level) with the default method
/// ('lewiner'), gradient_direction='descent' and the given allow_degenerate
/// (skimage's default is True).
pub fn marching_cubes(im: &[f32], shape: [usize; 3], level: f64, slabs: usize, allow_degenerate: bool) -> Mesh {
    let (nz, ny, nx) = (shape[0], shape[1], shape[2]);
    let ncz = nz - 1;
    let nslab = slabs.max(1).min(ncz);
    let bounds: Vec<(usize, usize)> = (0..nslab).map(|k| (k * ncz / nslab, (k + 1) * ncz / nslab)).collect();
    let parts: Vec<SlabOut> = bounds.par_iter().enumerate()
        .map(|(k, &(a, b))| march_slab(im, nx, ny, a, b, level, k > 0)).collect();

    // Stitch: a slab's bottom-plane vertices are the slab below's top-plane ones.
    let mut maps: Vec<Vec<i64>> = Vec::with_capacity(parts.len());
    let mut offset: i64 = 0;
    for (k, p) in parts.iter().enumerate() {
        let mut map = vec![-1i64; p.verts.len()];
        let mut dup = vec![false; p.verts.len()];
        if k > 0 {
            for &(lv, slot) in &p.bottom {
                let below = parts[k - 1].top[slot as usize];
                if below >= 0 {
                    map[lv as usize] = maps[k - 1][below as usize];
                    dup[lv as usize] = true;
                }
            }
        }
        for i in 0..p.verts.len() { if !dup[i] { map[i] = offset; offset += 1; } }
        maps.push(map);
    }
    let nv = offset as usize;
    let mut verts = vec![[0f32; 3]; nv];
    let mut nsum = vec![[0f32; 3]; nv];
    for (p, map) in parts.iter().zip(&maps) {
        for (i, &g) in map.iter().enumerate() {
            let g = g as usize;
            let v = p.verts[i];
            verts[g] = [v[2], v[1], v[0]];
            let n = p.normals[i];
            nsum[g][0] += n[0]; nsum[g][1] += n[1]; nsum[g][2] += n[2];
        }
    }
    let nf: usize = parts.iter().map(|p| p.faces.len() / 3).sum();
    let mut faces: Vec<[i64; 3]> = Vec::with_capacity(nf);
    for (p, map) in parts.iter().zip(&maps) {
        for t in p.faces.chunks_exact(3) {
            // fliplr for 'descent'
            faces.push([map[t[2] as usize], map[t[1] as usize], map[t[0] as usize]]);
        }
    }
    drop(parts);
    let normals: Vec<[f32; 3]> = nsum.par_iter().map(|n| {
        let mut len = 0.0f64;
        for c in 0..3 { let d = n[c] as f64; len += d * d; }
        if len > 0.0 { len = 1.0 / len.sqrt(); }
        // fliplr: (x, y, z) -> (z, y, x)
        [(n[2] as f64 * len) as f32, (n[1] as f64 * len) as f32, (n[0] as f64 * len) as f32]
    }).collect();
    if allow_degenerate { Mesh { verts, normals, faces } } else { remove_degenerate(verts, faces, normals) }
}

fn remove_degenerate(verts: Vec<[f32; 3]>, faces: Vec<[i64; 3]>, normals: Vec<[f32; 3]>) -> Mesh {
    let n = verts.len();
    let mut map1: Vec<i64> = (0..n as i64).collect();
    let mut ok = vec![true; faces.len()];
    let mut any = false;
    for (j, f) in faces.iter().enumerate() {
        let (i1, i2, i3) = (f[0] as usize, f[1] as usize, f[2] as usize);
        let (v1, v2, v3) = (verts[i1], verts[i2], verts[i3]);
        if v1 == v2 { let m = map1[i1].min(map1[i2]); map1[i1] = m; map1[i2] = m; ok[j] = false; any = true; }
        if v1 == v3 { let m = map1[i1].min(map1[i3]); map1[i1] = m; map1[i3] = m; ok[j] = false; any = true; }
        if v2 == v3 { let m = map1[i2].min(map1[i3]); map1[i2] = m; map1[i3] = m; ok[j] = false; any = true; }
    }
    if !any { return Mesh { verts, normals, faces }; }
    let keep: Vec<bool> = (0..n).map(|i| map1[i] == i as i64).collect();
    let mut map2 = vec![0i64; n];
    let mut c: i64 = -1;
    for i in 0..n { if keep[i] { c += 1; } map2[i] = c; }
    let faces2 = faces.iter().zip(&ok).filter(|(_, &o)| o)
        .map(|(f, _)| [map2[map1[f[0] as usize] as usize], map2[map1[f[1] as usize] as usize], map2[map1[f[2] as usize] as usize]]).collect();
    let verts2 = verts.iter().zip(&keep).filter(|(_, &k)| k).map(|(v, _)| *v).collect();
    let normals2 = normals.iter().zip(&keep).filter(|(_, &k)| k).map(|(v, _)| *v).collect();
    Mesh { verts: verts2, normals: normals2, faces: faces2 }
}
