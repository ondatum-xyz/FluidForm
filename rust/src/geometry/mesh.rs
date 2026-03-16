//! Triangle mesh SDF wrapper.
//!
//! Loads a triangle mesh (from binary STL) and provides O(log N) signed-distance
//! queries via an internal AABB tree.  The sign is determined by the pseudo-normal
//! method (face normal of the nearest triangle at the query point).

use glam::Vec3;
use crate::geometry::Sdf;
use crate::export::stl::StlMesh;

// ─────────────────────────────────────────────────────────────────────────────
//  TRIANGLE HELPERS
// ─────────────────────────────────────────────────────────────────────────────

/// Returns the closest point on triangle (a, b, c) to point p.
/// Uses the Ericson / Christer Ericson "Real-Time Collision Detection" algorithm.
fn closest_point_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;

    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a; // vertex A
    }

    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b; // vertex B
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return a + v * ab; // edge AB
    }

    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c; // vertex C
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return a + w * ac; // edge CA
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return b + w * (c - b); // edge BC
    }

    // Inside face
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    a + v * ab + w * ac
}

// ─────────────────────────────────────────────────────────────────────────────
//  AABB TREE FOR TRIANGLES
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Clone)]
struct TriAabb {
    min: Vec3,
    max: Vec3,
}

impl TriAabb {
    const EMPTY: TriAabb = TriAabb {
        min: Vec3::splat(f32::MAX),
        max: Vec3::splat(f32::MIN),
    };

    fn from_triangle(a: Vec3, b: Vec3, c: Vec3) -> Self {
        Self {
            min: a.min(b).min(c),
            max: a.max(b).max(c),
        }
    }

    fn union(&self, other: &TriAabb) -> TriAabb {
        TriAabb {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }

    fn longest_axis(&self) -> usize {
        let e = self.max - self.min;
        if e.x >= e.y && e.x >= e.z { 0 } else if e.y >= e.z { 1 } else { 2 }
    }

    /// Lower bound on distance from point p to the AABB (0 when p is inside).
    fn dist_lower_bound(&self, p: Vec3) -> f32 {
        let d = (self.min - p).max(Vec3::ZERO) + (p - self.max).max(Vec3::ZERO);
        d.length()
    }
}

enum BvhNode {
    Leaf { tri_idx: usize },
    Internal { left: usize, right: usize },
}

struct BvhTree {
    nodes: Vec<(TriAabb, BvhNode)>,
    root: usize,
}

impl BvhTree {
    fn build(tris: &[(Vec3, Vec3, Vec3)]) -> Self {
        let mut nodes: Vec<(TriAabb, BvhNode)> = Vec::new();
        let mut indices: Vec<usize> = (0..tris.len()).collect();
        let root = Self::build_node(tris, &mut indices, &mut nodes);
        BvhTree { nodes, root }
    }

    fn build_node(
        tris: &[(Vec3, Vec3, Vec3)],
        indices: &mut [usize],
        nodes: &mut Vec<(TriAabb, BvhNode)>,
    ) -> usize {
        let aabb = indices.iter().fold(TriAabb::EMPTY, |acc, &i| {
            let (a, b, c) = tris[i];
            acc.union(&TriAabb::from_triangle(a, b, c))
        });

        if indices.len() == 1 {
            let idx = nodes.len();
            nodes.push((aabb, BvhNode::Leaf { tri_idx: indices[0] }));
            return idx;
        }

        let axis = aabb.longest_axis();
        indices.sort_unstable_by(|&a, &b| {
            let ca = TriAabb::from_triangle(tris[a].0, tris[a].1, tris[a].2);
            let cb = TriAabb::from_triangle(tris[b].0, tris[b].1, tris[b].2);
            let va = (ca.min[axis] + ca.max[axis]);
            let vb = (cb.min[axis] + cb.max[axis]);
            va.partial_cmp(&vb).unwrap_or(std::cmp::Ordering::Equal)
        });

        let mid = indices.len() / 2;
        let (left_slice, right_slice) = indices.split_at_mut(mid);
        let left  = Self::build_node(tris, left_slice,  nodes);
        let right = Self::build_node(tris, right_slice, nodes);

        let idx = nodes.len();
        nodes.push((aabb, BvhNode::Internal { left, right }));
        idx
    }

    /// Find the triangle with minimum unsigned distance to p.
    /// Returns (distance, triangle_index).
    fn nearest(&self, p: Vec3, tris: &[(Vec3, Vec3, Vec3)]) -> (f32, usize) {
        let mut best_dist = f32::MAX;
        let mut best_tri  = 0;
        self.traverse(p, self.root, tris, &mut best_dist, &mut best_tri);
        (best_dist, best_tri)
    }

    fn traverse(
        &self,
        p: Vec3,
        node_idx: usize,
        tris: &[(Vec3, Vec3, Vec3)],
        best_dist: &mut f32,
        best_tri: &mut usize,
    ) {
        let (ref aabb, ref node) = self.nodes[node_idx];
        if aabb.dist_lower_bound(p) >= *best_dist {
            return; // prune branch
        }
        match node {
            BvhNode::Leaf { tri_idx } => {
                let (a, b, c) = tris[*tri_idx];
                let closest = closest_point_on_triangle(p, a, b, c);
                let d = (p - closest).length();
                if d < *best_dist {
                    *best_dist = d;
                    *best_tri  = *tri_idx;
                }
            }
            BvhNode::Internal { left, right } => {
                // Visit nearer child first for better pruning
                let dl = self.nodes[*left].0.dist_lower_bound(p);
                let dr = self.nodes[*right].0.dist_lower_bound(p);
                if dl <= dr {
                    self.traverse(p, *left,  tris, best_dist, best_tri);
                    self.traverse(p, *right, tris, best_dist, best_tri);
                } else {
                    self.traverse(p, *right, tris, best_dist, best_tri);
                    self.traverse(p, *left,  tris, best_dist, best_tri);
                }
            }
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
//  PUBLIC API
// ─────────────────────────────────────────────────────────────────────────────

/// Triangle mesh loaded from STL, queried as a signed-distance field.
///
/// The SDF sign is determined per-query by the face normal of the nearest
/// triangle: positive = same half-space as the normal = outside.
pub struct MeshSdf {
    tris:     Vec<(Vec3, Vec3, Vec3)>,
    bvh:      BvhTree,
    /// World-space AABB min.
    pub aabb_min: Vec3,
    /// World-space AABB max.
    pub aabb_max: Vec3,
}

impl MeshSdf {
    /// Build a `MeshSdf` from a loaded `StlMesh`.
    pub fn from_stl_mesh(mesh: &StlMesh) -> Self {
        let tris: Vec<(Vec3, Vec3, Vec3)> = mesh.triangles
            .iter()
            .map(|t| (mesh.vertices[t[0] as usize],
                      mesh.vertices[t[1] as usize],
                      mesh.vertices[t[2] as usize]))
            .collect();

        let (aabb_min, aabb_max) = tris.iter().fold(
            (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN)),
            |(mn, mx), &(a, b, c)| (mn.min(a).min(b).min(c), mx.max(a).max(b).max(c)),
        );

        let bvh = BvhTree::build(&tris);
        Self { tris, bvh, aabb_min, aabb_max }
    }

    /// Load from a binary STL file path.
    pub fn load(path: impl AsRef<std::path::Path>) -> anyhow::Result<Self> {
        use crate::export::stl::read_stl_file;
        let mesh = read_stl_file(path.as_ref())?;
        Ok(Self::from_stl_mesh(&mesh))
    }

    /// Number of triangles in the mesh.
    pub fn triangle_count(&self) -> usize {
        self.tris.len()
    }
}

impl Sdf for MeshSdf {
    fn sdf(&self, point: Vec3) -> f32 {
        if self.tris.is_empty() {
            return f32::MAX;
        }
        let (dist, tri_idx) = self.bvh.nearest(point, &self.tris);
        let (a, b, c) = self.tris[tri_idx];
        // Lorensen & Cline triangles have INWARD-facing normals (toward the
        // interior of the closed solid).  A point on the same side as the
        // inward normal is therefore INSIDE the solid → negative SDF.
        let normal  = (b - a).cross(c - a).normalize_or_zero();
        let closest = closest_point_on_triangle(point, a, b, c);
        let sign = if normal.dot(point - closest) > 0.0 { -1.0 } else { 1.0 };
        sign * dist
    }
}

// ─────────────────────────────────────────────────────────────────────────────
//  TESTS
// ─────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::export::marching_cubes::{extract, McParams};
    use crate::export::stl::write_stl;
    use std::io::Cursor;

    fn approx(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() < eps
    }

    fn make_mesh(tris: &[(Vec3, Vec3, Vec3)]) -> MeshSdf {
        let vertices: Vec<Vec3> = tris.iter().flat_map(|&(a, b, c)| [a, b, c]).collect();
        let triangles: Vec<[u32; 3]> = (0..tris.len())
            .map(|i| [(3 * i) as u32, (3 * i + 1) as u32, (3 * i + 2) as u32])
            .collect();
        MeshSdf::from_stl_mesh(&StlMesh { vertices, triangles })
    }

    #[test]
    fn single_triangle_above_face() {
        // CCW winding: (b-a)×(c-a) = (0,0,1)×(1,0,0) = (0,1,0) = +Y normal
        let a = Vec3::new(0.0, 0.0, 0.0);
        let b = Vec3::new(0.0, 0.0, 1.0);
        let c = Vec3::new(1.0, 0.0, 0.0);
        let mesh = make_mesh(&[(a, b, c)]);
        let p = Vec3::new(0.2, 1.0, 0.2);
        let d = mesh.sdf(p);
        // Lorensen inward-normal convention: same side as normal = inside = negative SDF
        assert!(d < 0.0, "point on +Y-normal side is 'inside' (Lorensen), got {d}");
        assert!(approx(d.abs(), 1.0, 1e-4), "distance should be 1.0, got {d}");
    }

    #[test]
    fn single_triangle_below_face() {
        // Same +Y-normal triangle; point below → negative sdf
        let a = Vec3::new(0.0, 0.0, 0.0);
        let b = Vec3::new(0.0, 0.0, 1.0);
        let c = Vec3::new(1.0, 0.0, 0.0);
        let mesh = make_mesh(&[(a, b, c)]);
        let p = Vec3::new(0.2, -0.5, 0.2);
        let d = mesh.sdf(p);
        assert!(d > 0.0, "point on opposite side of normal is 'outside', got {d}");
        assert!(approx(d.abs(), 0.5, 1e-4), "distance should be 0.5, got {d}");
    }

    #[test]
    fn single_triangle_closest_to_vertex() {
        let a = Vec3::new(0.0, 0.0, 0.0);
        let b = Vec3::new(1.0, 0.0, 0.0);
        let c = Vec3::new(0.0, 0.0, 1.0);
        let mesh = make_mesh(&[(a, b, c)]);
        let p = Vec3::new(-2.0, 0.0, 0.0);
        let d = mesh.sdf(p);
        assert!(approx(d.abs(), 2.0, 1e-4), "distance to vertex A should be 2.0, got {d}");
    }

    #[test]
    fn aabb_computed_correctly() {
        let a = Vec3::new(-1.0, 0.0, -1.0);
        let b = Vec3::new(1.0, 0.0, -1.0);
        let c = Vec3::new(0.0, 2.0, 1.0);
        let mesh = make_mesh(&[(a, b, c)]);
        assert!(approx(mesh.aabb_min.x, -1.0, 1e-5));
        assert!(approx(mesh.aabb_max.x, 1.0, 1e-5));
        assert!(approx(mesh.aabb_max.y, 2.0, 1e-5));
    }

    #[test]
    fn triangle_count_correct() {
        let mesh = make_mesh(&[
            (Vec3::ZERO, Vec3::X, Vec3::Z),
            (Vec3::X, Vec3::X + Vec3::Z, Vec3::Z),
        ]);
        assert_eq!(mesh.triangle_count(), 2);
    }

    #[test]
    fn bvh_finds_nearest_of_two_triangles() {
        let t1 = (Vec3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0));
        let t2 = (Vec3::new(5.0, 0.0, 0.0), Vec3::new(6.0, 0.0, 0.0), Vec3::new(5.0, 0.0, 1.0));
        let mesh = make_mesh(&[t1, t2]);

        // Point above first triangle
        let d1 = mesh.sdf(Vec3::new(0.2, 0.5, 0.2));
        assert!(approx(d1.abs(), 0.5, 1e-4), "near t1: {d1}");

        // Point above second triangle
        let d2 = mesh.sdf(Vec3::new(5.2, 0.5, 0.2));
        assert!(approx(d2.abs(), 0.5, 1e-4), "near t2: {d2}");
    }

    #[test]
    fn sphere_mesh_sdf_at_origin_negative() {
        let params = McParams::new(32, Vec3::splat(-2.0), Vec3::splat(2.0));
        let mc_result = extract(|p: Vec3| p.length() - 1.0, &params);
        let mut buf = Vec::new();
        write_stl(&mut Cursor::new(&mut buf), &mc_result).unwrap();
        let stl = crate::export::stl::read_stl_bytes(&buf).unwrap();
        let mesh = MeshSdf::from_stl_mesh(&stl);

        let d = mesh.sdf(Vec3::ZERO);
        assert!(d < 0.0, "origin should be inside sphere mesh, got {d}");
        assert!((d + 1.0).abs() < 0.1, "sdf at origin ≈ -1.0, got {d}");
    }

    #[test]
    fn sphere_mesh_sdf_outside_positive() {
        let params = McParams::new(32, Vec3::splat(-2.0), Vec3::splat(2.0));
        let mc_result = extract(|p: Vec3| p.length() - 1.0, &params);
        let mut buf = Vec::new();
        write_stl(&mut Cursor::new(&mut buf), &mc_result).unwrap();
        let stl = crate::export::stl::read_stl_bytes(&buf).unwrap();
        let mesh = MeshSdf::from_stl_mesh(&stl);

        let d = mesh.sdf(Vec3::new(2.0, 0.0, 0.0));
        assert!(d > 0.0, "point outside sphere should have positive sdf, got {d}");
    }
}
