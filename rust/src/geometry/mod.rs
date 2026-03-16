pub mod csg;
pub mod field;
pub mod infills;
pub mod material;
pub mod mesh;
pub mod primitives;

use glam::{Quat, Vec3};
use material::Material;
use serde::{Deserialize, Serialize};

pub use csg::{CsgMode, CsgNode};
pub use material::Material as Mat;
pub use primitives::*;

/// Trait every geometry type must implement.
/// SDF (Signed Distance Field): returns the signed distance from `point`
/// to the surface. Negative inside, positive outside.
pub trait Sdf: Send + Sync {
    /// Evaluate the signed distance field at `point` in world space.
    fn sdf(&self, point: Vec3) -> f32;

    /// Surface normal via central finite differences on the SDF.
    fn normal(&self, point: Vec3) -> Vec3 {
        let eps = 1e-4;
        let dx = self.sdf(point + Vec3::X * eps) - self.sdf(point - Vec3::X * eps);
        let dy = self.sdf(point + Vec3::Y * eps) - self.sdf(point - Vec3::Y * eps);
        let dz = self.sdf(point + Vec3::Z * eps) - self.sdf(point - Vec3::Z * eps);
        Vec3::new(dx, dy, dz).normalize_or_zero()
    }

    /// Material at the given surface point (default: returns the object's base material).
    fn material(&self, _point: Vec3) -> Material {
        Material::default()
    }

    /// Axis-aligned bounding box (min, max). Used for BVH construction.
    /// Override for tighter bounds.
    fn aabb(&self) -> (Vec3, Vec3) {
        let inf = f32::INFINITY;
        (Vec3::splat(-inf), Vec3::splat(inf))
    }
}

/// Transform helper: maps world-space point into object-local space.
///
/// Given a center and orientation quaternion, transforms `p` into local frame:
///   p_local = q_inv * (p - center)
#[inline]
pub fn world_to_local(point: Vec3, center: Vec3, orientation: Quat) -> Vec3 {
    orientation.inverse().mul_vec3(point - center)
}

/// A concrete geometry node: wraps an SDF with transform and material.
#[derive(Serialize, Deserialize)]
pub struct GeometryNode {
    #[serde(skip)]
    pub shape: Option<Box<dyn Sdf>>,
    pub center: Vec3,
    pub orientation: Quat,
    pub material: Material,
}

impl GeometryNode {
    pub fn new<S: Sdf + 'static>(shape: S, material: Material) -> Self {
        Self {
            shape: Some(Box::new(shape)),
            center: Vec3::ZERO,
            orientation: Quat::IDENTITY,
            material,
        }
    }

    pub fn at(mut self, center: Vec3) -> Self {
        self.center = center;
        self
    }

    pub fn rotate(mut self, q: Quat) -> Self {
        self.orientation = q;
        self
    }
}

impl Sdf for GeometryNode {
    fn sdf(&self, point: Vec3) -> f32 {
        let local = world_to_local(point, self.center, self.orientation);
        self.shape.as_ref().map(|s| s.sdf(local)).unwrap_or(f32::MAX)
    }

    fn material(&self, _point: Vec3) -> Material {
        self.material
    }

    fn aabb(&self) -> (Vec3, Vec3) {
        if let Some(s) = &self.shape {
            let (lo, hi) = s.aabb();
            // Rotate corners through orientation to get world-space AABB
            let corners = [
                Vec3::new(lo.x, lo.y, lo.z),
                Vec3::new(hi.x, lo.y, lo.z),
                Vec3::new(lo.x, hi.y, lo.z),
                Vec3::new(hi.x, hi.y, lo.z),
                Vec3::new(lo.x, lo.y, hi.z),
                Vec3::new(hi.x, lo.y, hi.z),
                Vec3::new(lo.x, hi.y, hi.z),
                Vec3::new(hi.x, hi.y, hi.z),
            ];
            let world_corners: Vec<Vec3> = corners
                .iter()
                .map(|&c| self.orientation.mul_vec3(c) + self.center)
                .collect();
            let wmin = world_corners.iter().fold(Vec3::splat(f32::MAX), |a, &b| a.min(b));
            let wmax = world_corners.iter().fold(Vec3::splat(f32::MIN), |a, &b| a.max(b));
            (wmin, wmax)
        } else {
            (Vec3::splat(f32::MIN), Vec3::splat(f32::MAX))
        }
    }
}

// ─────────────────────────────── TESTS ─────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::primitives::Sphere;
    use glam::{Quat, Vec3};

    const EPS: f32 = 1e-4;

    fn approx(a: f32, b: f32) -> bool {
        (a - b).abs() < EPS
    }

    // ── world_to_local ───────────────────────────────────────────────────────

    #[test]
    fn world_to_local_identity_no_translation() {
        let p = Vec3::new(1.0, 2.0, 3.0);
        let result = world_to_local(p, Vec3::ZERO, Quat::IDENTITY);
        assert!(approx(result.x, p.x));
        assert!(approx(result.y, p.y));
        assert!(approx(result.z, p.z));
    }

    #[test]
    fn world_to_local_with_translation() {
        let center = Vec3::new(1.0, 2.0, 3.0);
        let p = Vec3::new(2.0, 4.0, 6.0);
        let local = world_to_local(p, center, Quat::IDENTITY);
        // Expected: p - center = (1, 2, 3)
        assert!(approx(local.x, 1.0));
        assert!(approx(local.y, 2.0));
        assert!(approx(local.z, 3.0));
    }

    #[test]
    fn world_to_local_90_deg_rotation_around_y() {
        // world_to_local = q.inverse() * (p - center)
        // With q = rotation_y(PI/2), q.inverse() = rotation_y(-PI/2)
        // In glam's convention, rotation_y(-PI/2) maps X → (0, 0, +1)
        let q = Quat::from_rotation_y(std::f32::consts::FRAC_PI_2);
        let local = world_to_local(Vec3::X, Vec3::ZERO, q);
        assert!(approx(local.z, 1.0), "z should be +1, got {}", local.z);
        assert!(approx(local.x, 0.0), "x should be 0, got {}", local.x);
    }

    #[test]
    fn world_to_local_inverse_of_orientation() {
        // world_to_local then applying q should get back the original
        let q = Quat::from_rotation_z(0.4);
        let p = Vec3::new(3.0, 1.0, 0.0);
        let local = world_to_local(p, Vec3::ZERO, q);
        let back = q.mul_vec3(local);
        assert!(approx(back.x, p.x));
        assert!(approx(back.y, p.y));
        assert!(approx(back.z, p.z));
    }

    // ── GeometryNode ─────────────────────────────────────────────────────────

    #[test]
    fn geometry_node_identity_matches_raw_sdf() {
        let sphere = Sphere::new(1.0);
        let node = GeometryNode::new(Sphere::new(1.0), Material::default());
        let p = Vec3::new(2.0, 0.0, 0.0);
        assert!(approx(node.sdf(p), sphere.sdf(p)));
    }

    #[test]
    fn geometry_node_translated_sphere() {
        let node = GeometryNode::new(Sphere::new(1.0), Material::default())
            .at(Vec3::new(3.0, 0.0, 0.0));
        // Sphere centered at (3,0,0); at (3,0,0): sdf = -1 (inside)
        assert!(approx(node.sdf(Vec3::new(3.0, 0.0, 0.0)), -1.0));
        // At (4,0,0): sdf = 0 (on surface)
        assert!(approx(node.sdf(Vec3::new(4.0, 0.0, 0.0)), 0.0));
        // At (5,0,0): sdf = 1 (outside)
        assert!(approx(node.sdf(Vec3::new(5.0, 0.0, 0.0)), 1.0));
    }

    #[test]
    fn geometry_node_material_is_preserved() {
        let mat = Material::copper();
        let node = GeometryNode::new(Sphere::new(1.0), mat);
        let got = node.material(Vec3::ZERO);
        assert!(approx(got.metallic, mat.metallic));
        assert!(approx(got.roughness, mat.roughness));
    }

    #[test]
    fn geometry_node_aabb_shifts_with_center() {
        let node = GeometryNode::new(Sphere::new(1.0), Material::default())
            .at(Vec3::new(5.0, 0.0, 0.0));
        let (lo, hi) = node.aabb();
        assert!(approx(lo.x, 4.0), "lo.x={}", lo.x);
        assert!(approx(hi.x, 6.0), "hi.x={}", hi.x);
    }

    #[test]
    fn geometry_node_rotated_sphere_aabb_grows() {
        // GeometryNode rotates the local AABB corners — a rotated cube gives a larger AABB
        let node_base = GeometryNode::new(Sphere::new(1.0), Material::default());
        let node_rot = GeometryNode::new(Sphere::new(1.0), Material::default())
            .rotate(Quat::from_rotation_y(std::f32::consts::FRAC_PI_4)); // 45°
        let (lo1, _hi1) = node_base.aabb();
        let (lo2, _hi2) = node_rot.aabb();
        // A rotated cube-AABB should be ≥ the unrotated one
        assert!(lo2.x <= lo1.x + EPS, "rotated AABB should be at least as large");
    }

    // ── Sdf trait: default normal ────────────────────────────────────────────

    #[test]
    fn sphere_normal_points_outward_at_surface() {
        let s = Sphere::new(1.0);
        let p = Vec3::X; // on surface
        let n = s.normal(p);
        // Normal at (1,0,0) should be approximately (1,0,0)
        assert!(approx(n.x, 1.0), "nx={}", n.x);
        assert!(approx(n.y, 0.0), "ny={}", n.y);
        assert!(approx(n.z, 0.0), "nz={}", n.z);
    }

    #[test]
    fn sphere_normal_is_unit_length() {
        let s = Sphere::new(1.0);
        let n = s.normal(Vec3::new(0.7, 0.5, 0.5));
        assert!(approx(n.length(), 1.0), "normal not normalized: {}", n.length());
    }
}
