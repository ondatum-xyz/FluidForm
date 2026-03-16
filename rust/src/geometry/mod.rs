pub mod csg;
pub mod infills;
pub mod material;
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
