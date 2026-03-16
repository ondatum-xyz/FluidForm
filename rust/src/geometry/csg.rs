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
