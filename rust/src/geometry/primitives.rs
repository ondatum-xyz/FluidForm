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

// ─────────────────────────────── TESTS ─────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;

    const EPS: f32 = 1e-4;

    fn approx(a: f32, b: f32) -> bool {
        (a - b).abs() < EPS
    }

    // ── Sphere ──────────────────────────────────────────────────────────────

    #[test]
    fn sphere_inside_at_origin() {
        let s = Sphere::new(1.0);
        assert!(approx(s.sdf(Vec3::ZERO), -1.0));
    }

    #[test]
    fn sphere_on_surface() {
        let s = Sphere::new(1.0);
        assert!(approx(s.sdf(Vec3::X), 0.0));
        assert!(approx(s.sdf(Vec3::Y), 0.0));
        assert!(approx(s.sdf(Vec3::Z), 0.0));
        assert!(approx(s.sdf(Vec3::new(-1.0, 0.0, 0.0)), 0.0));
    }

    #[test]
    fn sphere_outside() {
        let s = Sphere::new(1.0);
        assert!(approx(s.sdf(Vec3::new(2.0, 0.0, 0.0)), 1.0));
        assert!(approx(s.sdf(Vec3::new(0.0, 3.0, 0.0)), 2.0));
    }

    #[test]
    fn sphere_aabb() {
        let s = Sphere::new(1.5);
        let (lo, hi) = s.aabb();
        assert_eq!(lo, Vec3::splat(-1.5));
        assert_eq!(hi, Vec3::splat(1.5));
    }

    #[test]
    fn sphere_sign_convention() {
        let s = Sphere::new(1.0);
        assert!(s.sdf(Vec3::ZERO) < 0.0, "interior should be negative");
        assert!(s.sdf(Vec3::new(2.0, 0.0, 0.0)) > 0.0, "exterior should be positive");
    }

    // ── Box3 ────────────────────────────────────────────────────────────────

    #[test]
    fn box3_inside_at_origin() {
        // cube(2.0) → half_size = 1.0; at origin all q = -1, sdf = -1
        let b = Box3::cube(2.0);
        assert!(approx(b.sdf(Vec3::ZERO), -1.0));
    }

    #[test]
    fn box3_on_face() {
        let b = Box3::cube(2.0);
        // At (1, 0, 0): q = (0, -1, -1); max_element = 0; length(max(q,0)) = 0; sdf = 0
        assert!(approx(b.sdf(Vec3::X), 0.0));
    }

    #[test]
    fn box3_outside_one_axis() {
        let b = Box3::cube(2.0);
        // At (2, 0, 0): q = (1, -1, -1); max_element.min(0) = 0; length(max(q,0)) = 1; sdf = 1
        assert!(approx(b.sdf(Vec3::new(2.0, 0.0, 0.0)), 1.0));
    }

    #[test]
    fn box3_outside_corner() {
        let b = Box3::cube(2.0);
        // At (2, 2, 0): q = (1, 1, -1); max_element = 1; length(max(q,0)) = sqrt(2); sdf ≈ 1.414
        let expected = (2.0_f32).sqrt();
        let got = b.sdf(Vec3::new(2.0, 2.0, 0.0));
        assert!((got - expected).abs() < EPS, "expected {expected}, got {got}");
    }

    #[test]
    fn box3_aabb() {
        let b = Box3::new(Vec3::new(4.0, 2.0, 6.0));
        let (lo, hi) = b.aabb();
        assert_eq!(lo, Vec3::new(-2.0, -1.0, -3.0));
        assert_eq!(hi, Vec3::new(2.0, 1.0, 3.0));
    }

    // ── RoundedBox ──────────────────────────────────────────────────────────

    #[test]
    fn rounded_box_inside_at_origin() {
        // size=2.0, radius=0.1 → inner half_size = 0.9; at origin sdf = -0.9 - 0.1 = -1.0
        let rb = RoundedBox::new(Vec3::splat(2.0), 0.1);
        assert!(approx(rb.sdf(Vec3::ZERO), -1.0));
    }

    #[test]
    fn rounded_box_on_face_surface() {
        // The outer face is at x = half_size.x + radius = 0.9 + 0.1 = 1.0
        let rb = RoundedBox::new(Vec3::splat(2.0), 0.1);
        assert!(approx(rb.sdf(Vec3::X), 0.0));
    }

    #[test]
    fn rounded_box_aabb() {
        let rb = RoundedBox::new(Vec3::splat(2.0), 0.1);
        let (lo, hi) = rb.aabb();
        assert!(approx(lo.x, -1.0));
        assert!(approx(hi.x, 1.0));
    }

    #[test]
    fn rounded_box_corner_smoother_than_box() {
        // RoundedBox corner should be farther from surface than a hard box corner
        let rb = RoundedBox::new(Vec3::splat(2.0), 0.3);
        let b = Box3::cube(2.0);
        let corner = Vec3::new(1.5, 1.5, 0.0);
        // Both outside, but rounded box has a larger distance at corners
        assert!(b.sdf(corner) < rb.sdf(corner));
    }

    // ── Torus ───────────────────────────────────────────────────────────────

    #[test]
    fn torus_on_tube_surface_along_x() {
        // Torus in XZ plane, major_r=1.0, minor_r=0.3
        // At (1.3, 0, 0): xz-dist = 1.3, q = (0.3, 0), sdf = 0.3 - 0.3 = 0
        let t = Torus::new(1.0, 0.3);
        assert!(approx(t.sdf(Vec3::new(1.3, 0.0, 0.0)), 0.0));
    }

    #[test]
    fn torus_inside_tube() {
        let t = Torus::new(1.0, 0.3);
        // At center of tube at (1.0, 0, 0): q = (0, 0), sdf = 0 - 0.3 = -0.3
        assert!(approx(t.sdf(Vec3::new(1.0, 0.0, 0.0)), -0.3));
    }

    #[test]
    fn torus_at_world_origin() {
        let t = Torus::new(1.0, 0.3);
        // At origin: xz-dist = 0, q = (-1.0, 0), sdf = 1.0 - 0.3 = 0.7
        assert!(approx(t.sdf(Vec3::ZERO), 0.7));
    }

    #[test]
    fn torus_aabb() {
        let t = Torus::new(1.0, 0.3);
        let (lo, hi) = t.aabb();
        assert!(approx(lo.x, -1.3));
        assert!(approx(hi.x, 1.3));
        assert!(approx(lo.y, -0.3));
        assert!(approx(hi.y, 0.3));
        assert!(approx(lo.z, -1.3));
        assert!(approx(hi.z, 1.3));
    }

    // ── Cylinder ────────────────────────────────────────────────────────────

    #[test]
    fn cylinder_inside_at_origin() {
        // radius=1, height=2 → half_height=1; at origin: d=(-1,-1), sdf=-1
        let c = Cylinder::new(1.0, 2.0);
        assert!(approx(c.sdf(Vec3::ZERO), -1.0));
    }

    #[test]
    fn cylinder_on_side_surface() {
        let c = Cylinder::new(1.0, 2.0);
        assert!(approx(c.sdf(Vec3::X), 0.0));
    }

    #[test]
    fn cylinder_on_top_cap() {
        let c = Cylinder::new(1.0, 2.0);
        // At (0,1,0): d = (0-1, 1-1) = (-1, 0); max_element=0; length=0; sdf=0
        assert!(approx(c.sdf(Vec3::Y), 0.0));
    }

    #[test]
    fn cylinder_outside_radial() {
        let c = Cylinder::new(1.0, 2.0);
        assert!(approx(c.sdf(Vec3::new(2.0, 0.0, 0.0)), 1.0));
    }

    #[test]
    fn cylinder_outside_axial() {
        let c = Cylinder::new(1.0, 2.0);
        // At (0, 2, 0): d=(-1, 1); max_element=1.min(0)=0; length(max(d,0))=1; sdf=1
        assert!(approx(c.sdf(Vec3::new(0.0, 2.0, 0.0)), 1.0));
    }

    #[test]
    fn cylinder_aabb() {
        let c = Cylinder::new(0.5, 4.0);
        let (lo, hi) = c.aabb();
        assert!(approx(lo.x, -0.5));
        assert!(approx(hi.x, 0.5));
        assert!(approx(lo.y, -2.0));
        assert!(approx(hi.y, 2.0));
    }

    // ── Capsule ──────────────────────────────────────────────────────────────

    #[test]
    fn capsule_inside_cylindrical_section() {
        // radius=0.5, height=2.0 → half_height=1.0
        let c = Capsule::new(0.5, 2.0);
        // At origin: clamp(0,-1,1)=0, Vec3(0,0,0).length()-0.5=-0.5
        assert!(approx(c.sdf(Vec3::ZERO), -0.5));
    }

    #[test]
    fn capsule_on_side_surface() {
        let c = Capsule::new(0.5, 2.0);
        assert!(approx(c.sdf(Vec3::new(0.5, 0.0, 0.0)), 0.0));
    }

    #[test]
    fn capsule_on_top_hemisphere() {
        let c = Capsule::new(0.5, 2.0);
        // At (0, 1.5, 0): y.clamp(-1,1)=1, Vec3(0,0.5,0).length()-0.5=0
        assert!(approx(c.sdf(Vec3::new(0.0, 1.5, 0.0)), 0.0));
    }

    #[test]
    fn capsule_on_bottom_hemisphere() {
        let c = Capsule::new(0.5, 2.0);
        assert!(approx(c.sdf(Vec3::new(0.0, -1.5, 0.0)), 0.0));
    }

    #[test]
    fn capsule_aabb() {
        let c = Capsule::new(0.5, 2.0);
        let (lo, hi) = c.aabb();
        assert!(approx(lo.x, -0.5));
        assert!(approx(lo.y, -1.5)); // half_height + radius = 1.5
        assert!(approx(hi.y, 1.5));
    }

    // ── Pipe ────────────────────────────────────────────────────────────────

    #[test]
    fn pipe_on_outer_wall() {
        // outer_r=1.0, thickness=0.1, height=2 → half_h=1
        // At (1.05, 0, 0): radial = |1.05-1.0| - 0.05 = 0; axial = -1; sdf = 0
        let p = Pipe::new(1.0, 0.1, 2.0);
        assert!(approx(p.sdf(Vec3::new(1.05, 0.0, 0.0)), 0.0));
    }

    #[test]
    fn pipe_inside_wall() {
        let p = Pipe::new(1.0, 0.1, 2.0);
        // At (1.0, 0, 0): radial = |0| - 0.05 = -0.05; axial = -1; sdf = -0.05
        assert!(approx(p.sdf(Vec3::new(1.0, 0.0, 0.0)), -0.05));
    }

    #[test]
    fn pipe_outside_height() {
        let p = Pipe::new(1.0, 0.1, 2.0);
        // At (1.0, 2.0, 0): radial=-0.05, axial=1; max_element=1; length((0,1))=1; sdf=1
        let v = p.sdf(Vec3::new(1.0, 2.0, 0.0));
        assert!(v > 0.0);
    }

    // ── Plane ───────────────────────────────────────────────────────────────

    #[test]
    fn plane_above() {
        let p = Plane::new(Vec3::Y, 0.0);
        assert!(approx(p.sdf(Vec3::new(0.0, 1.0, 0.0)), 1.0));
    }

    #[test]
    fn plane_on_surface() {
        let p = Plane::new(Vec3::Y, 0.0);
        assert!(approx(p.sdf(Vec3::ZERO), 0.0));
    }

    #[test]
    fn plane_below() {
        let p = Plane::new(Vec3::Y, 0.0);
        assert!(approx(p.sdf(Vec3::new(0.0, -1.0, 0.0)), -1.0));
    }

    #[test]
    fn plane_ground_constructor() {
        // ground(2.0) → normal=Y, offset=-2; sdf = p.y - 2
        let p = Plane::ground(2.0);
        assert!(approx(p.sdf(Vec3::new(0.0, 2.0, 0.0)), 0.0));
        assert!(approx(p.sdf(Vec3::new(0.0, 3.0, 0.0)), 1.0));
        assert!(approx(p.sdf(Vec3::new(0.0, 1.0, 0.0)), -1.0));
    }

    #[test]
    fn plane_lateral_displacement_irrelevant() {
        // Moving along the plane should not change the SDF
        let p = Plane::new(Vec3::Y, 0.0);
        let d = p.sdf(Vec3::new(0.0, 1.0, 0.0));
        assert!(approx(p.sdf(Vec3::new(100.0, 1.0, -50.0)), d));
    }

    // ── Ellipsoid ───────────────────────────────────────────────────────────

    #[test]
    fn ellipsoid_unit_sphere_on_surface() {
        // Equal radii → sphere; at (1,0,0): k0=1, k1=1, sdf=1*(1-1)/1=0
        let e = Ellipsoid::new(1.0, 1.0, 1.0);
        assert!(approx(e.sdf(Vec3::X), 0.0));
    }

    #[test]
    fn ellipsoid_on_surface_x_axis() {
        // rx=2; at (2,0,0): k0=(2/2)=1, k1=(2/4)=0.5, sdf=1*(1-1)/0.5=0
        let e = Ellipsoid::new(2.0, 1.0, 1.0);
        assert!(approx(e.sdf(Vec3::new(2.0, 0.0, 0.0)), 0.0));
    }

    #[test]
    fn ellipsoid_outside() {
        // rx=ry=rz=1 (sphere), point at (2,0,0): k0=2, k1=2, sdf=2*(2-1)/2=1
        let e = Ellipsoid::new(1.0, 1.0, 1.0);
        assert!(approx(e.sdf(Vec3::new(2.0, 0.0, 0.0)), 1.0));
    }

    #[test]
    fn ellipsoid_aabb() {
        let e = Ellipsoid::new(2.0, 3.0, 1.0);
        let (lo, hi) = e.aabb();
        assert_eq!(lo, Vec3::new(-2.0, -3.0, -1.0));
        assert_eq!(hi, Vec3::new(2.0, 3.0, 1.0));
    }

    // ── Link ────────────────────────────────────────────────────────────────

    #[test]
    fn link_on_surface_at_equator() {
        // half_len=1.0, r1=0.5, r2=0.1
        // At (0.6, 0, 0): q=(0.6, max(0-1,0)=0, 0); Vec2(0.6,0).length()-0.5=0.1
        // Vec2(0.1, 0).length()-0.1=0
        let l = Link::new(1.0, 0.5, 0.1);
        assert!(approx(l.sdf(Vec3::new(0.6, 0.0, 0.0)), 0.0));
    }

    #[test]
    fn link_inside_tube() {
        let l = Link::new(1.0, 0.5, 0.1);
        // At (0.5, 0, 0): inner ring center; Vec2(0,0).length()-0.1=-0.1
        assert!(approx(l.sdf(Vec3::new(0.5, 0.0, 0.0)), -0.1));
    }

    // ── Octahedron ──────────────────────────────────────────────────────────

    #[test]
    fn octahedron_on_vertex() {
        let o = Octahedron::new(1.0);
        // At (1,0,0): sum=1, (1-1)*0.5773=0
        assert!(approx(o.sdf(Vec3::X), 0.0));
    }

    #[test]
    fn octahedron_outside() {
        let o = Octahedron::new(1.0);
        let expected = (2.0_f32 - 1.0) * 0.577_350_3_f32;
        assert!(approx(o.sdf(Vec3::new(2.0, 0.0, 0.0)), expected));
    }

    #[test]
    fn octahedron_inside() {
        let o = Octahedron::new(1.0);
        // At origin: sum=0, sdf = (0-1)*0.5773 < 0
        assert!(o.sdf(Vec3::ZERO) < 0.0);
    }

    #[test]
    fn octahedron_aabb() {
        let o = Octahedron::new(2.0);
        let (lo, hi) = o.aabb();
        assert_eq!(lo, Vec3::splat(-2.0));
        assert_eq!(hi, Vec3::splat(2.0));
    }

    // ── Cone ────────────────────────────────────────────────────────────────

    #[test]
    fn cone_on_slant_surface() {
        // Cone(r=1, h=2): slant from (0,0) to (1,2) in (radial,y)
        // Point at xz-dist=0.5, y=1 is ON the slant (t=0.5 along k1)
        let c = Cone::new(1.0, 2.0);
        assert!(approx(c.sdf(Vec3::new(0.5, 1.0, 0.0)), 0.0));
    }

    #[test]
    fn cone_far_outside() {
        let c = Cone::new(1.0, 2.0);
        // Far above apex
        assert!(c.sdf(Vec3::new(0.0, 10.0, 0.0)) > 0.0);
    }

    #[test]
    fn cone_far_outside_radial() {
        let c = Cone::new(1.0, 2.0);
        assert!(c.sdf(Vec3::new(10.0, 1.0, 0.0)) > 0.0);
    }

    #[test]
    fn cone_aabb() {
        let c = Cone::new(1.0, 2.0);
        let (lo, hi) = c.aabb();
        assert_eq!(lo, Vec3::new(-1.0, 0.0, -1.0));
        assert_eq!(hi, Vec3::new(1.0, 2.0, 1.0));
    }
}
