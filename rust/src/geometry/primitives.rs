//! Analytical SDF primitives matching FluidForm's Primitives.py.
//!
//! All SDFs are evaluated in LOCAL object space. The `GeometryNode` wrapper
//! handles the world→local transform.

use glam::{Vec2, Vec3};
use super::Sdf;

// ─────────────────────────────── SPHERE ────────────────────────────────────

pub struct Sphere {
    pub radius: f32,
}

impl Sphere {
    pub fn new(radius: f32) -> Self {
        Self { radius }
    }
}

impl Sdf for Sphere {
    fn sdf(&self, p: Vec3) -> f32 {
        p.length() - self.radius
    }

    fn aabb(&self) -> (Vec3, Vec3) {
        let r = Vec3::splat(self.radius);
        (-r, r)
    }
}

// ─────────────────────────────── BOX ───────────────────────────────────────

pub struct Box3 {
    /// Half-extents along each axis.
    pub half_size: Vec3,
}

impl Box3 {
    pub fn new(size: Vec3) -> Self {
        Self {
            half_size: size * 0.5,
        }
    }

    pub fn cube(side: f32) -> Self {
        Self::new(Vec3::splat(side))
    }
}

impl Sdf for Box3 {
    fn sdf(&self, p: Vec3) -> f32 {
        let q = p.abs() - self.half_size;
        q.max(Vec3::ZERO).length() + q.max_element().min(0.0)
    }

    fn aabb(&self) -> (Vec3, Vec3) {
        (-self.half_size, self.half_size)
    }
}

// ─────────────────────────────── ROUNDED BOX ───────────────────────────────

pub struct RoundedBox {
    pub half_size: Vec3,
    pub radius: f32,
}

impl RoundedBox {
    pub fn new(size: Vec3, radius: f32) -> Self {
        Self {
            half_size: size * 0.5 - Vec3::splat(radius),
            radius,
        }
    }
}

impl Sdf for RoundedBox {
    fn sdf(&self, p: Vec3) -> f32 {
        let q = p.abs() - self.half_size;
        q.max(Vec3::ZERO).length() + q.max_element().min(0.0) - self.radius
    }

    fn aabb(&self) -> (Vec3, Vec3) {
        let hs = self.half_size + Vec3::splat(self.radius);
        (-hs, hs)
    }
}

// ─────────────────────────────── TORUS ─────────────────────────────────────

/// Torus in the XZ plane.
pub struct Torus {
    /// Major radius (center of tube to center of torus)
    pub major_r: f32,
    /// Minor radius (tube radius)
    pub minor_r: f32,
}

impl Torus {
    pub fn new(major_r: f32, minor_r: f32) -> Self {
        Self { major_r, minor_r }
    }
}

impl Sdf for Torus {
    fn sdf(&self, p: Vec3) -> f32 {
        let q = Vec2::new(Vec2::new(p.x, p.z).length() - self.major_r, p.y);
        q.length() - self.minor_r
    }

    fn aabb(&self) -> (Vec3, Vec3) {
        let r = self.major_r + self.minor_r;
        (
            Vec3::new(-r, -self.minor_r, -r),
            Vec3::new(r, self.minor_r, r),
        )
    }
}

// ─────────────────────────────── CYLINDER ──────────────────────────────────

/// Finite cylinder aligned to the Y axis.
pub struct Cylinder {
    pub radius: f32,
    pub half_height: f32,
}

impl Cylinder {
    pub fn new(radius: f32, height: f32) -> Self {
        Self {
            radius,
            half_height: height * 0.5,
        }
    }
}

impl Sdf for Cylinder {
    fn sdf(&self, p: Vec3) -> f32 {
        let d = Vec2::new(Vec2::new(p.x, p.z).length() - self.radius, p.y.abs() - self.half_height);
        d.max_element().min(0.0) + d.max(Vec2::ZERO).length()
    }

    fn aabb(&self) -> (Vec3, Vec3) {
        (
            Vec3::new(-self.radius, -self.half_height, -self.radius),
            Vec3::new(self.radius, self.half_height, self.radius),
        )
    }
}

// ─────────────────────────────── CAPSULE ───────────────────────────────────

/// Capsule aligned to the Y axis.
pub struct Capsule {
    pub radius: f32,
    pub half_height: f32,
}

impl Capsule {
    pub fn new(radius: f32, height: f32) -> Self {
        Self {
            radius,
            half_height: height * 0.5,
        }
    }
}

impl Sdf for Capsule {
    fn sdf(&self, p: Vec3) -> f32 {
        let y = p.y.clamp(-self.half_height, self.half_height);
        Vec3::new(p.x, p.y - y, p.z).length() - self.radius
    }

    fn aabb(&self) -> (Vec3, Vec3) {
        let r = self.radius;
        let h = self.half_height + r;
        (Vec3::new(-r, -h, -r), Vec3::new(r, h, r))
    }
}

// ─────────────────────────────── PIPE ──────────────────────────────────────

/// Hollow cylinder (pipe) aligned to the Y axis.
pub struct Pipe {
    pub outer_radius: f32,
    pub thickness: f32,
    pub half_height: f32,
}

impl Pipe {
    pub fn new(outer_radius: f32, thickness: f32, height: f32) -> Self {
        Self {
            outer_radius,
            thickness,
            half_height: height * 0.5,
        }
    }
}

impl Sdf for Pipe {
    fn sdf(&self, p: Vec3) -> f32 {
        let r = Vec2::new(p.x, p.z).length();
        let radial = (r - self.outer_radius).abs() - self.thickness * 0.5;
        let axial = p.y.abs() - self.half_height;
        let d = Vec2::new(radial, axial);
        d.max_element().min(0.0) + d.max(Vec2::ZERO).length()
    }

    fn aabb(&self) -> (Vec3, Vec3) {
        let r = self.outer_radius + self.thickness;
        (
            Vec3::new(-r, -self.half_height, -r),
            Vec3::new(r, self.half_height, r),
        )
    }
}

// ─────────────────────────────── CONE ──────────────────────────────────────

/// Cone aligned to the Y axis, apex at top.
pub struct Cone {
    pub radius: f32,
    pub height: f32,
}

impl Cone {
    pub fn new(radius: f32, height: f32) -> Self {
        Self { radius, height }
    }
}

impl Sdf for Cone {
    fn sdf(&self, p: Vec3) -> f32 {
        let q = Vec2::new(
            Vec2::new(p.x, p.z).length(),
            p.y,
        );
        let k1 = Vec2::new(self.radius, self.height);
        let k2 = Vec2::new(self.radius, -self.height);
        let ca = q - k1 * (q.dot(k1) / k1.dot(k1)).clamp(0.0, 1.0);
        let cb = q - k2 * (q.dot(k2) / k2.dot(k2)).clamp(0.0, 1.0);
        let s = if cb.x < 0.0 && ca.y < 0.0 { -1.0_f32 } else { 1.0_f32 };
        s * ca.dot(ca).min(cb.dot(cb)).sqrt()
    }

    fn aabb(&self) -> (Vec3, Vec3) {
        (
            Vec3::new(-self.radius, 0.0, -self.radius),
            Vec3::new(self.radius, self.height, self.radius),
        )
    }
}

// ─────────────────────────────── PLANE ─────────────────────────────────────

/// Infinite plane defined by normal and offset.
pub struct Plane {
    /// Unit normal pointing outward.
    pub normal: Vec3,
    /// Signed distance offset from origin.
    pub offset: f32,
}

impl Plane {
    pub fn new(normal: Vec3, offset: f32) -> Self {
        Self {
            normal: normal.normalize(),
            offset,
        }
    }

    pub fn ground(y: f32) -> Self {
        Self::new(Vec3::Y, -y)
    }
}

impl Sdf for Plane {
    fn sdf(&self, p: Vec3) -> f32 {
        p.dot(self.normal) + self.offset
    }
}

// ─────────────────────────────── ELLIPSOID ─────────────────────────────────

pub struct Ellipsoid {
    pub radii: Vec3,
}

impl Ellipsoid {
    pub fn new(rx: f32, ry: f32, rz: f32) -> Self {
        Self {
            radii: Vec3::new(rx, ry, rz),
        }
    }
}

impl Sdf for Ellipsoid {
    fn sdf(&self, p: Vec3) -> f32 {
        let k0 = (p / self.radii).length();
        let k1 = (p / (self.radii * self.radii)).length();
        k0 * (k0 - 1.0) / k1
    }

    fn aabb(&self) -> (Vec3, Vec3) {
        (-self.radii, self.radii)
    }
}

// ─────────────────────────────── LINK ──────────────────────────────────────

/// Chain link shape.
pub struct Link {
    /// Half-height of the straight part
    pub half_len: f32,
    /// Inner radius
    pub r1: f32,
    /// Tube radius
    pub r2: f32,
}

impl Link {
    pub fn new(half_len: f32, r1: f32, r2: f32) -> Self {
        Self { half_len, r1, r2 }
    }
}

impl Sdf for Link {
    fn sdf(&self, p: Vec3) -> f32 {
        let q = Vec3::new(p.x, (p.y.abs() - self.half_len).max(0.0), p.z);
        Vec2::new(Vec2::new(q.x, q.y).length() - self.r1, q.z).length() - self.r2
    }
}

// ─────────────────────────────── OCTAHEDRON ────────────────────────────────

pub struct Octahedron {
    pub size: f32,
}

impl Octahedron {
    pub fn new(size: f32) -> Self {
        Self { size }
    }
}

impl Sdf for Octahedron {
    fn sdf(&self, p: Vec3) -> f32 {
        let p = p.abs();
        (p.x + p.y + p.z - self.size) * 0.577_350_3
    }

    fn aabb(&self) -> (Vec3, Vec3) {
        let s = Vec3::splat(self.size);
        (-s, s)
    }
}
