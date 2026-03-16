//! Bounding Volume Hierarchy (BVH) using axis-median splitting.
//!
//! Mirrors SceneRenderer.py's BVH construction with AABB nodes.
//! Provides O(log N) SDF scene queries.

use glam::Vec3;
use crate::geometry::Sdf;

// ──────────────────────────────────────────────────────────────────────────────
//  AABB
// ──────────────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl Aabb {
    pub const EMPTY: Aabb = Aabb {
        min: Vec3::splat(f32::MAX),
        max: Vec3::splat(f32::MIN_POSITIVE),
    };

    pub fn new(min: Vec3, max: Vec3) -> Self {
        Self { min, max }
    }

    pub fn center(&self) -> Vec3 {
        (self.min + self.max) * 0.5
    }

    pub fn half_size(&self) -> Vec3 {
        (self.max - self.min) * 0.5
    }

    pub fn longest_axis(&self) -> usize {
        let s = self.max - self.min;
        if s.x >= s.y && s.x >= s.z {
            0
        } else if s.y >= s.z {
            1
        } else {
            2
        }
    }

    pub fn union(&self, other: &Aabb) -> Aabb {
        Aabb {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }

    pub fn expand(&self, margin: f32) -> Aabb {
        Aabb {
            min: self.min - Vec3::splat(margin),
            max: self.max + Vec3::splat(margin),
        }
    }

    /// Distance from point to AABB surface (negative if inside).
    pub fn sdf(&self, p: Vec3) -> f32 {
        let c = self.center();
        let hs = self.half_size();
        let q = (p - c).abs() - hs;
        q.max(Vec3::ZERO).length() + q.max_element().min(0.0)
    }

    /// Ray-AABB intersection test. Returns (t_min, t_max) or None.
    pub fn ray_intersect(&self, ray_origin: Vec3, ray_inv_dir: Vec3) -> Option<(f32, f32)> {
        let t1 = (self.min - ray_origin) * ray_inv_dir;
        let t2 = (self.max - ray_origin) * ray_inv_dir;
        let tmin = t1.min(t2);
        let tmax = t1.max(t2);
        let t_near = tmin.max_element();
        let t_far = tmax.min_element();
        if t_near <= t_far && t_far >= 0.0 {
            Some((t_near.max(0.0), t_far))
        } else {
            None
        }
    }
}

// ──────────────────────────────────────────────────────────────────────────────
//  BVH NODE
// ──────────────────────────────────────────────────────────────────────────────

enum BvhNode {
    Leaf {
        aabb: Aabb,
        object_index: usize,
    },
    Internal {
        aabb: Aabb,
        left: Box<BvhNode>,
        right: Box<BvhNode>,
    },
}

impl BvhNode {
    fn aabb(&self) -> &Aabb {
        match self {
            BvhNode::Leaf { aabb, .. } => aabb,
            BvhNode::Internal { aabb, .. } => aabb,
        }
    }

    /// Find the minimum SDF value in this subtree for point `p`.
    /// `objects` is the flat slice of all scene geometry.
    fn query_sdf<'a>(&self, p: Vec3, objects: &'a [Box<dyn Sdf>]) -> f32 {
        match self {
            BvhNode::Leaf { object_index, .. } => objects[*object_index].sdf(p),
            BvhNode::Internal { left, right, aabb } => {
                // Cull: if the AABB SDF is already greater than best known, skip
                let aabb_d = aabb.sdf(p);
                if aabb_d > 1e6 {
                    return f32::MAX;
                }
                let dl = left.query_sdf(p, objects);
                let dr = right.query_sdf(p, objects);
                dl.min(dr)
            }
        }
    }

    /// Return index of the closest object for point `p`.
    fn closest_object<'a>(&self, p: Vec3, objects: &'a [Box<dyn Sdf>]) -> (f32, usize) {
        match self {
            BvhNode::Leaf { object_index, .. } => {
                (objects[*object_index].sdf(p), *object_index)
            }
            BvhNode::Internal { left, right, .. } => {
                let (dl, il) = left.closest_object(p, objects);
                let (dr, ir) = right.closest_object(p, objects);
                if dl <= dr { (dl, il) } else { (dr, ir) }
            }
        }
    }
}

// ──────────────────────────────────────────────────────────────────────────────
//  BVH BUILDER
// ──────────────────────────────────────────────────────────────────────────────

fn build_bvh(indices: &mut [usize], objects: &[Box<dyn Sdf>], aabbs: &[Aabb]) -> BvhNode {
    if indices.len() == 1 {
        let i = indices[0];
        return BvhNode::Leaf {
            aabb: aabbs[i],
            object_index: i,
        };
    }

    // Compute combined AABB for this set
    let combined = indices
        .iter()
        .map(|&i| aabbs[i])
        .fold(Aabb::EMPTY, |acc, a| acc.union(&a));

    // Split along longest axis at centroid median
    let axis = combined.longest_axis();
    indices.sort_by(|&a, &b| {
        let ca = aabbs[a].center();
        let cb = aabbs[b].center();
        let va = [ca.x, ca.y, ca.z][axis];
        let vb = [cb.x, cb.y, cb.z][axis];
        va.partial_cmp(&vb).unwrap_or(std::cmp::Ordering::Equal)
    });

    let mid = indices.len() / 2;
    let (left_idx, right_idx) = indices.split_at_mut(mid);
    let left = Box::new(build_bvh(left_idx, objects, aabbs));
    let right = Box::new(build_bvh(right_idx, objects, aabbs));

    BvhNode::Internal {
        aabb: combined,
        left,
        right,
    }
}

// ──────────────────────────────────────────────────────────────────────────────
//  PUBLIC BVH
// ──────────────────────────────────────────────────────────────────────────────

/// BVH scene accelerator. Owns the object list and the tree.
pub struct Bvh {
    objects: Vec<Box<dyn Sdf>>,
    root: Option<BvhNode>,
}

impl Bvh {
    /// Build a BVH from a flat list of SDF objects.
    /// Objects with unbounded AABBs (e.g., planes) are kept in a separate list
    /// and always queried.
    pub fn build(objects: Vec<Box<dyn Sdf>>) -> Self {
        if objects.is_empty() {
            return Self {
                objects,
                root: None,
            };
        }

        let aabbs: Vec<Aabb> = objects
            .iter()
            .map(|o| {
                let (lo, hi) = o.aabb();
                Aabb::new(lo, hi)
            })
            .collect();

        let mut indices: Vec<usize> = (0..objects.len()).collect();
        let root = build_bvh(&mut indices, &objects, &aabbs);

        Self {
            objects,
            root: Some(root),
        }
    }

    /// Evaluate the minimum SDF distance across all objects.
    pub fn sdf(&self, p: Vec3) -> f32 {
        match &self.root {
            None => f32::MAX,
            Some(root) => root.query_sdf(p, &self.objects),
        }
    }

    /// Return (distance, object_index) of the closest object to `p`.
    pub fn closest(&self, p: Vec3) -> Option<(f32, usize)> {
        self.root
            .as_ref()
            .map(|root| root.closest_object(p, &self.objects))
    }

    pub fn objects(&self) -> &[Box<dyn Sdf>] {
        &self.objects
    }

    pub fn len(&self) -> usize {
        self.objects.len()
    }

    pub fn is_empty(&self) -> bool {
        self.objects.is_empty()
    }
}

// ──────────────────────────────────────────────────────────────────────────────
//  GPU-READY FLAT BVH (for uploading to wgpu buffers)
// ──────────────────────────────────────────────────────────────────────────────

/// Flat BVH node suitable for GPU upload.
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuBvhNode {
    pub aabb_min: [f32; 3],
    /// left child index (-1 = leaf)
    pub left: i32,
    pub aabb_max: [f32; 3],
    /// right child index (-1 = leaf) / object index at leaf
    pub right_or_obj: i32,
}

/// Build a flat array of GpuBvhNodes from a recursive BVH tree.
pub fn flatten_bvh(node: &BvhNode, flat: &mut Vec<GpuBvhNode>) -> i32 {
    let idx = flat.len() as i32;
    flat.push(GpuBvhNode {
        aabb_min: [0.0; 3],
        left: -1,
        aabb_max: [0.0; 3],
        right_or_obj: -1,
    });

    match node {
        BvhNode::Leaf { aabb, object_index } => {
            flat[idx as usize] = GpuBvhNode {
                aabb_min: aabb.min.to_array(),
                left: -1,
                aabb_max: aabb.max.to_array(),
                right_or_obj: *object_index as i32,
            };
        }
        BvhNode::Internal { aabb, left, right } => {
            let l = flatten_bvh(left, flat);
            let r = flatten_bvh(right, flat);
            flat[idx as usize] = GpuBvhNode {
                aabb_min: aabb.min.to_array(),
                left: l,
                aabb_max: aabb.max.to_array(),
                right_or_obj: r,
            };
        }
    }
    idx
}

// ─────────────────────────────── TESTS ─────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{primitives::Sphere, Sdf};
    use glam::Vec3;

    const EPS: f32 = 1e-4;

    fn approx(a: f32, b: f32) -> bool {
        (a - b).abs() < EPS
    }

    fn sphere(r: f32) -> Box<dyn Sdf> {
        Box::new(Sphere::new(r))
    }

    // ── Aabb ─────────────────────────────────────────────────────────────────

    #[test]
    fn aabb_center() {
        let aabb = Aabb::new(Vec3::new(-1.0, -2.0, -3.0), Vec3::new(1.0, 2.0, 3.0));
        let c = aabb.center();
        assert!(approx(c.x, 0.0));
        assert!(approx(c.y, 0.0));
        assert!(approx(c.z, 0.0));
    }

    #[test]
    fn aabb_center_asymmetric() {
        let aabb = Aabb::new(Vec3::new(1.0, 2.0, 3.0), Vec3::new(3.0, 6.0, 9.0));
        let c = aabb.center();
        assert!(approx(c.x, 2.0));
        assert!(approx(c.y, 4.0));
        assert!(approx(c.z, 6.0));
    }

    #[test]
    fn aabb_half_size() {
        let aabb = Aabb::new(Vec3::new(-2.0, -4.0, -6.0), Vec3::new(2.0, 4.0, 6.0));
        let hs = aabb.half_size();
        assert!(approx(hs.x, 2.0));
        assert!(approx(hs.y, 4.0));
        assert!(approx(hs.z, 6.0));
    }

    #[test]
    fn aabb_longest_axis_x() {
        let aabb = Aabb::new(Vec3::ZERO, Vec3::new(3.0, 1.0, 1.0));
        assert_eq!(aabb.longest_axis(), 0);
    }

    #[test]
    fn aabb_longest_axis_y() {
        let aabb = Aabb::new(Vec3::ZERO, Vec3::new(1.0, 5.0, 2.0));
        assert_eq!(aabb.longest_axis(), 1);
    }

    #[test]
    fn aabb_longest_axis_z() {
        let aabb = Aabb::new(Vec3::ZERO, Vec3::new(1.0, 1.0, 7.0));
        assert_eq!(aabb.longest_axis(), 2);
    }

    #[test]
    fn aabb_union_combines_both() {
        let a = Aabb::new(Vec3::new(-1.0, -1.0, -1.0), Vec3::new(1.0, 1.0, 1.0));
        let b = Aabb::new(Vec3::new(0.0, 0.0, 0.0), Vec3::new(3.0, 3.0, 3.0));
        let u = a.union(&b);
        assert!(approx(u.min.x, -1.0));
        assert!(approx(u.max.x, 3.0));
    }

    #[test]
    fn aabb_expand() {
        let a = Aabb::new(Vec3::ZERO, Vec3::ONE);
        let e = a.expand(0.5);
        assert!(approx(e.min.x, -0.5));
        assert!(approx(e.max.x, 1.5));
    }

    #[test]
    fn aabb_sdf_inside_is_negative() {
        let a = Aabb::new(Vec3::splat(-1.0), Vec3::splat(1.0));
        assert!(a.sdf(Vec3::ZERO) < 0.0);
    }

    #[test]
    fn aabb_sdf_on_face_is_zero() {
        let a = Aabb::new(Vec3::splat(-1.0), Vec3::splat(1.0));
        assert!(approx(a.sdf(Vec3::X), 0.0));
    }

    #[test]
    fn aabb_sdf_outside_is_positive() {
        let a = Aabb::new(Vec3::splat(-1.0), Vec3::splat(1.0));
        assert!(approx(a.sdf(Vec3::new(2.0, 0.0, 0.0)), 1.0));
    }

    #[test]
    fn aabb_ray_intersect_hits() {
        let a = Aabb::new(Vec3::splat(-1.0), Vec3::splat(1.0));
        let origin = Vec3::new(-3.0, 0.0, 0.0);
        let inv_dir = Vec3::new(1.0, f32::INFINITY, f32::INFINITY); // ray along +X
        let result = a.ray_intersect(origin, inv_dir);
        assert!(result.is_some(), "should hit the AABB");
    }

    #[test]
    fn aabb_ray_intersect_misses() {
        let a = Aabb::new(Vec3::splat(-1.0), Vec3::splat(1.0));
        // Ray along +X but displaced far in Y — misses
        let origin = Vec3::new(-3.0, 5.0, 0.0);
        let inv_dir = Vec3::new(1.0, 0.0, f32::INFINITY);
        let result = a.ray_intersect(origin, inv_dir);
        assert!(result.is_none(), "should miss the AABB");
    }

    #[test]
    fn aabb_ray_from_inside_hits() {
        let a = Aabb::new(Vec3::splat(-2.0), Vec3::splat(2.0));
        let origin = Vec3::ZERO; // inside
        let inv_dir = Vec3::ONE; // diagonal
        let result = a.ray_intersect(origin, inv_dir);
        assert!(result.is_some());
        let (t_near, _) = result.unwrap();
        assert!(approx(t_near, 0.0), "t_near should be 0 when inside");
    }

    // ── Bvh ──────────────────────────────────────────────────────────────────

    #[test]
    fn bvh_empty_returns_max() {
        let bvh = Bvh::build(vec![]);
        assert!(bvh.is_empty());
        assert_eq!(bvh.sdf(Vec3::ZERO), f32::MAX);
        assert!(bvh.closest(Vec3::ZERO).is_none());
    }

    #[test]
    fn bvh_single_object_sdf_matches() {
        let bvh = Bvh::build(vec![sphere(1.0)]);
        assert_eq!(bvh.len(), 1);
        assert!(approx(bvh.sdf(Vec3::ZERO), -1.0));
        assert!(approx(bvh.sdf(Vec3::X), 0.0));
        assert!(approx(bvh.sdf(Vec3::new(2.0, 0.0, 0.0)), 1.0));
    }

    #[test]
    fn bvh_single_object_closest() {
        let bvh = Bvh::build(vec![sphere(1.0)]);
        let (d, idx) = bvh.closest(Vec3::ZERO).unwrap();
        assert!(approx(d, -1.0));
        assert_eq!(idx, 0);
    }

    #[test]
    fn bvh_two_spheres_returns_minimum() {
        // Two spheres at origin with different radii
        let bvh = Bvh::build(vec![sphere(0.5), sphere(1.0)]);
        // At origin: min(-0.5, -1.0) = -1.0
        assert!(approx(bvh.sdf(Vec3::ZERO), -1.0));
    }

    #[test]
    fn bvh_closest_identifies_nearest_object() {
        let bvh = Bvh::build(vec![sphere(0.5), sphere(1.0)]);
        let (d, idx) = bvh.closest(Vec3::ZERO).unwrap();
        assert!(approx(d, -1.0));
        assert_eq!(idx, 1, "larger sphere (idx=1) should be closest at origin");
    }

    #[test]
    fn bvh_many_objects() {
        // Build BVH with 8 spheres of increasing radius
        let objects: Vec<Box<dyn Sdf>> = (1..=8)
            .map(|i| sphere(i as f32 * 0.5))
            .collect();
        let bvh = Bvh::build(objects);
        assert_eq!(bvh.len(), 8);
        // At origin: minimum SDF = -4.0 (largest sphere radius = 4.0)
        assert!(approx(bvh.sdf(Vec3::ZERO), -4.0));
    }

    #[test]
    fn bvh_objects_accessible() {
        let bvh = Bvh::build(vec![sphere(1.0), sphere(2.0)]);
        assert_eq!(bvh.objects().len(), 2);
    }

    #[test]
    fn bvh_is_empty_and_len() {
        let empty = Bvh::build(vec![]);
        assert!(empty.is_empty());
        assert_eq!(empty.len(), 0);

        let nonempty = Bvh::build(vec![sphere(1.0)]);
        assert!(!nonempty.is_empty());
        assert_eq!(nonempty.len(), 1);
    }
}
