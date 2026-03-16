//! Constructive Solid Geometry (CSG) operations with smooth blending.
//!
//! Matches the Python GeometryObject boolean operations:
//!   union(), subtraction(), intersection() with smooth blending factor `k`.

use glam::Vec3;
use super::{material::Material, Sdf};

// ──────────────────────────── SMOOTH OPERATIONS ────────────────────────────

/// Smooth minimum (polynomial blend). `k` controls blend radius.
/// k=0 → hard min, k>0 → smooth blend.
#[inline]
pub fn smooth_min(a: f32, b: f32, k: f32) -> f32 {
    if k < 1e-6 {
        return a.min(b);
    }
    let h = (0.5 + 0.5 * (b - a) / k).clamp(0.0, 1.0);
    a * h + b * (1.0 - h) - k * h * (1.0 - h)
}

/// Smooth maximum. k=0 → hard max.
#[inline]
pub fn smooth_max(a: f32, b: f32, k: f32) -> f32 {
    -smooth_min(-a, -b, k)
}

/// Blending factor for material interpolation at union surface.
#[inline]
pub fn smooth_min_blend(a: f32, b: f32, k: f32) -> f32 {
    if k < 1e-6 {
        return if a < b { 0.0 } else { 1.0 };
    }
    (0.5 + 0.5 * (b - a) / k).clamp(0.0, 1.0)
}

// ──────────────────────────── CSG MODE ENUM ────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CsgMode {
    Union,
    Subtraction,
    Intersection,
}

// ──────────────────────────── CSG NODE ─────────────────────────────────────

/// A CSG tree node combining two SDF operands.
pub struct CsgNode {
    pub left: Box<dyn Sdf>,
    pub right: Box<dyn Sdf>,
    pub mode: CsgMode,
    /// Smooth blending radius (k). 0 = hard boolean.
    pub k: f32,
}

impl CsgNode {
    pub fn union(left: impl Sdf + 'static, right: impl Sdf + 'static, k: f32) -> Self {
        Self {
            left: Box::new(left),
            right: Box::new(right),
            mode: CsgMode::Union,
            k,
        }
    }

    pub fn subtract(left: impl Sdf + 'static, right: impl Sdf + 'static, k: f32) -> Self {
        Self {
            left: Box::new(left),
            right: Box::new(right),
            mode: CsgMode::Subtraction,
            k,
        }
    }

    pub fn intersect(left: impl Sdf + 'static, right: impl Sdf + 'static, k: f32) -> Self {
        Self {
            left: Box::new(left),
            right: Box::new(right),
            mode: CsgMode::Intersection,
            k,
        }
    }
}

impl Sdf for CsgNode {
    fn sdf(&self, p: Vec3) -> f32 {
        let dl = self.left.sdf(p);
        let dr = self.right.sdf(p);
        match self.mode {
            CsgMode::Union => smooth_min(dl, dr, self.k),
            CsgMode::Subtraction => smooth_max(dl, -dr, self.k),
            CsgMode::Intersection => smooth_max(dl, dr, self.k),
        }
    }

    fn material(&self, p: Vec3) -> Material {
        let dl = self.left.sdf(p);
        let dr = self.right.sdf(p);
        match self.mode {
            CsgMode::Union => {
                let t = smooth_min_blend(dl, dr, self.k);
                let ml = self.left.material(p);
                let mr = self.right.material(p);
                interpolate_material(&ml, &mr, 1.0 - t)
            }
            CsgMode::Subtraction => self.left.material(p),
            CsgMode::Intersection => {
                if dl > dr {
                    self.left.material(p)
                } else {
                    self.right.material(p)
                }
            }
        }
    }

    fn aabb(&self) -> (Vec3, Vec3) {
        let (ll, lh) = self.left.aabb();
        let (rl, rh) = self.right.aabb();
        match self.mode {
            CsgMode::Union => (ll.min(rl), lh.max(rh)),
            CsgMode::Subtraction => (ll, lh), // conservative: left AABB
            CsgMode::Intersection => (ll.max(rl), lh.min(rh)),
        }
    }
}

// ──────────────────────────── MATERIAL BLEND ───────────────────────────────

fn lerp_arr(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        a[0] * (1.0 - t) + b[0] * t,
        a[1] * (1.0 - t) + b[1] * t,
        a[2] * (1.0 - t) + b[2] * t,
    ]
}

fn lerp_f(a: f32, b: f32, t: f32) -> f32 {
    a * (1.0 - t) + b * t
}

fn interpolate_material(a: &Material, b: &Material, t: f32) -> Material {
    Material {
        color: lerp_arr(a.color, b.color, t),
        alpha: lerp_f(a.alpha, b.alpha, t),
        metallic: lerp_f(a.metallic, b.metallic, t),
        roughness: lerp_f(a.roughness, b.roughness, t),
        ior: lerp_f(a.ior, b.ior, t),
        diffusivity: lerp_f(a.diffusivity, b.diffusivity, t),
        emissivity: lerp_f(a.emissivity, b.emissivity, t),
        radiance: lerp_arr(a.radiance, b.radiance, t),
        _pad: 0.0,
    }
}

// ──────────────────────────── CONVENIENCE MULTI-UNION ──────────────────────

/// Reduce a list of SDF objects into a union tree.
pub fn union_all(
    objects: Vec<Box<dyn Sdf>>,
    k: f32,
) -> Option<Box<dyn Sdf>> {
    let mut iter = objects.into_iter();
    let first = iter.next()?;
    Some(iter.fold(first, |acc, obj| {
        Box::new(CsgNode {
            left: acc,
            right: obj,
            mode: CsgMode::Union,
            k,
        })
    }))
}

// ─────────────────────────────── TESTS ─────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::primitives::Sphere;
    use glam::Vec3;

    const EPS: f32 = 1e-4;

    fn approx(a: f32, b: f32) -> bool {
        (a - b).abs() < EPS
    }

    // ── smooth_min / smooth_max ─────────────────────────────────────────────

    #[test]
    fn smooth_min_hard_k_returns_minimum() {
        assert!(approx(smooth_min(1.0, 2.0, 0.0), 1.0));
        assert!(approx(smooth_min(3.0, -1.0, 0.0), -1.0));
        assert!(approx(smooth_min(-5.0, -3.0, 0.0), -5.0));
    }

    #[test]
    fn smooth_min_equal_inputs_blends() {
        // smooth_min(0, 0, k) = 0*h + 0*(1-h) - k*h*(1-h) = -k*0.25
        let v = smooth_min(0.0, 0.0, 1.0);
        assert!(approx(v, -0.25), "got {v}");
    }

    #[test]
    fn smooth_min_with_k_is_less_than_hard_min() {
        // When a == b, smooth_min produces the blend bulge: -k * h*(1-h) = -k/4
        let a = 0.5_f32;
        let b = 0.5_f32;
        let hard = a.min(b); // 0.5
        let soft = smooth_min(a, b, 1.0); // 0.5 - 0.25 = 0.25
        assert!(soft < hard, "smooth_min should be ≤ hard min; hard={hard}, soft={soft}");
    }

    #[test]
    fn smooth_max_hard_k_returns_maximum() {
        assert!(approx(smooth_max(1.0, 2.0, 0.0), 2.0));
        assert!(approx(smooth_max(-1.0, -3.0, 0.0), -1.0));
    }

    #[test]
    fn smooth_max_with_k_is_greater_than_hard_max() {
        // When a == b, smooth_max produces the blend bulge: +k/4 above hard max
        let a = 0.5_f32;
        let b = 0.5_f32;
        let hard = a.max(b); // 0.5
        let soft = smooth_max(a, b, 1.0); // 0.5 + 0.25 = 0.75
        assert!(soft > hard, "smooth_max should be ≥ hard max; hard={hard}, soft={soft}");
    }

    #[test]
    fn smooth_min_symmetric_under_swap() {
        // smooth_min(a, b, k) == smooth_min(b, a, k) when values differ
        let v1 = smooth_min(1.0, 3.0, 1.0);
        let v2 = smooth_min(3.0, 1.0, 1.0);
        assert!(approx(v1, v2), "not symmetric: {v1} vs {v2}");
    }

    // ── smooth_min_blend ────────────────────────────────────────────────────

    #[test]
    fn smooth_min_blend_hard_a_smaller() {
        // k=0, a < b → returns 0.0
        assert!(approx(smooth_min_blend(1.0, 2.0, 0.0), 0.0));
    }

    #[test]
    fn smooth_min_blend_hard_b_smaller() {
        // k=0, a > b → returns 1.0
        assert!(approx(smooth_min_blend(2.0, 1.0, 0.0), 1.0));
    }

    #[test]
    fn smooth_min_blend_with_k_in_range() {
        // With k > 0, result is in [0, 1]
        let v = smooth_min_blend(0.0, 0.5, 1.0);
        assert!((0.0..=1.0).contains(&v), "blend out of range: {v}");
    }

    // ── CSG Union ───────────────────────────────────────────────────────────

    #[test]
    fn union_selects_closer_surface() {
        // Two concentric spheres: inner r=0.5, outer r=1.0
        // Union at (0.75, 0, 0): inner=0.25, outer=-0.25 → union = min = -0.25
        let inner = Sphere::new(0.5);
        let outer = Sphere::new(1.0);
        let csg = CsgNode::union(inner, outer, 0.0);
        assert!(approx(csg.sdf(Vec3::new(0.75, 0.0, 0.0)), -0.25));
    }

    #[test]
    fn union_inside_both_spheres() {
        let s1 = Sphere::new(1.0);
        let s2 = Sphere::new(1.0);
        let csg = CsgNode::union(s1, s2, 0.0);
        // At origin: both return -1; union = -1
        assert!(approx(csg.sdf(Vec3::ZERO), -1.0));
    }

    #[test]
    fn union_outside_both_spheres() {
        // Use two spheres evaluated at same point (both evaluate at world origin)
        let s1 = Sphere::new(1.0);
        let s2 = Sphere::new(0.5);
        let csg = CsgNode::union(s1, s2, 0.0);
        // At (2, 0, 0): s1=1, s2=1.5; union = min = 1
        assert!(approx(csg.sdf(Vec3::new(2.0, 0.0, 0.0)), 1.0));
    }

    #[test]
    fn union_smooth_blend_inside_blend_zone() {
        let s1 = Sphere::new(1.0);
        let s2 = Sphere::new(1.0);
        // With smooth k=0.5, the union SDF at (0,0,0) should be < -1
        let csg = CsgNode::union(s1, s2, 0.5);
        // smooth_min(-1, -1, 0.5) = -1 + -0.5*0.25 = -1.125
        assert!(csg.sdf(Vec3::ZERO) < -1.0);
    }

    // ── CSG Subtraction ─────────────────────────────────────────────────────

    #[test]
    fn subtraction_removes_inner() {
        // Large sphere minus small sphere: inside small sphere should be positive
        let outer = Sphere::new(1.0);
        let inner = Sphere::new(0.5);
        let csg = CsgNode::subtract(outer, inner, 0.0);
        // At origin: outer=-1, inner=-0.5; subtract = max(-1, 0.5) = 0.5 (carved out)
        assert!(approx(csg.sdf(Vec3::ZERO), 0.5));
    }

    #[test]
    fn subtraction_shell_region_inside() {
        let outer = Sphere::new(1.0);
        let inner = Sphere::new(0.5);
        let csg = CsgNode::subtract(outer, inner, 0.0);
        // At (0.75, 0, 0): outer=-0.25, inner=0.25; subtract = max(-0.25, -0.25) = -0.25
        assert!(approx(csg.sdf(Vec3::new(0.75, 0.0, 0.0)), -0.25));
    }

    #[test]
    fn subtraction_hollow_surface_at_inner_radius() {
        let outer = Sphere::new(1.0);
        let inner = Sphere::new(0.5);
        let csg = CsgNode::subtract(outer, inner, 0.0);
        // At (0.5, 0, 0): outer=-0.5, -inner=0; subtract = max(-0.5, 0) = 0 (on inner surface)
        assert!(approx(csg.sdf(Vec3::new(0.5, 0.0, 0.0)), 0.0));
    }

    // ── CSG Intersection ────────────────────────────────────────────────────

    #[test]
    fn intersection_inside_both() {
        let s1 = Sphere::new(1.0);
        let s2 = Sphere::new(0.5);
        let csg = CsgNode::intersect(s1, s2, 0.0);
        // At origin: max(-1, -0.5) = -0.5
        assert!(approx(csg.sdf(Vec3::ZERO), -0.5));
    }

    #[test]
    fn intersection_outside_one() {
        let s1 = Sphere::new(1.0);
        let s2 = Sphere::new(0.5);
        let csg = CsgNode::intersect(s1, s2, 0.0);
        // At (0.75, 0, 0): max(-0.25, 0.25) = 0.25 (outside small sphere)
        assert!(approx(csg.sdf(Vec3::new(0.75, 0.0, 0.0)), 0.25));
    }

    #[test]
    fn intersection_on_inner_surface() {
        let s1 = Sphere::new(1.0);
        let s2 = Sphere::new(0.5);
        let csg = CsgNode::intersect(s1, s2, 0.0);
        // At (0.5, 0, 0): max(-0.5, 0) = 0
        assert!(approx(csg.sdf(Vec3::new(0.5, 0.0, 0.0)), 0.0));
    }

    // ── CSG AABB ────────────────────────────────────────────────────────────

    #[test]
    fn union_aabb_is_combined() {
        let s1 = Sphere::new(1.0);
        let s2 = Sphere::new(2.0);
        let csg = CsgNode::union(s1, s2, 0.0);
        let (lo, hi) = csg.aabb();
        assert!(approx(lo.x, -2.0));
        assert!(approx(hi.x, 2.0));
    }

    #[test]
    fn intersection_aabb_is_overlap() {
        let s1 = Sphere::new(1.0);
        let s2 = Sphere::new(2.0);
        let csg = CsgNode::intersect(s1, s2, 0.0);
        let (lo, hi) = csg.aabb();
        // Intersection AABB = max(lo1,lo2), min(hi1,hi2) = max(-1,-2), min(1,2) = (-1, 1)
        assert!(approx(lo.x, -1.0));
        assert!(approx(hi.x, 1.0));
    }

    // ── union_all ────────────────────────────────────────────────────────────

    #[test]
    fn union_all_empty_returns_none() {
        let result = union_all(vec![], 0.0);
        assert!(result.is_none());
    }

    #[test]
    fn union_all_single_object() {
        let objects: Vec<Box<dyn Sdf>> = vec![Box::new(Sphere::new(1.0))];
        let result = union_all(objects, 0.0).unwrap();
        assert!(approx(result.sdf(Vec3::ZERO), -1.0));
    }

    #[test]
    fn union_all_multiple_objects() {
        let objects: Vec<Box<dyn Sdf>> = vec![
            Box::new(Sphere::new(0.5)),
            Box::new(Sphere::new(1.0)),
            Box::new(Sphere::new(0.3)),
        ];
        let result = union_all(objects, 0.0).unwrap();
        // Union of all spheres at origin = min(-0.5, -1.0, -0.3) = -1.0
        assert!(approx(result.sdf(Vec3::ZERO), -1.0));
    }
}
