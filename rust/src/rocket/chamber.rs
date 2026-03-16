//! Combustion chamber and injector plate SDFs.
//!
//! The chamber is a cylinder that smoothly blends into the convergent nozzle.
//! The injector plate contains an array of orifices (cylinder subtractions).

use glam::{Vec2, Vec3};
use std::f32::consts::PI;
use crate::geometry::Sdf;

// ─────────────────────────────────────────────────────────────────────────────
//  COMBUSTION CHAMBER
// ─────────────────────────────────────────────────────────────────────────────

/// Cylindrical combustion chamber that occupies the volume
/// `y ∈ [y_bottom, y_top]` with radius `r_c`.
///
/// SDF is negative inside the chamber (flow-path interior).
pub struct CombustionChamber {
    /// Chamber inner radius (m).
    pub r_c: f32,
    /// Axial coordinate of the chamber bottom (injector face). y < 0.
    pub y_bottom: f32,
    /// Axial coordinate of the top (start of convergent). y ≤ 0.
    pub y_top: f32,
}

impl CombustionChamber {
    /// Create a chamber from throat/chamber radii, convergent start y, and L*.
    pub fn from_params(r_t: f32, r_c: f32, convergent_angle_deg: f32, l_star: f32) -> Self {
        let conv_angle_rad = convergent_angle_deg.to_radians();
        let l_conv = (r_c - r_t) / conv_angle_rad.tan();
        let y_top = -(l_conv);  // convergent start (negative y)
        let l_c = l_star * (r_t / r_c).powi(2);
        let y_bottom = y_top - l_c;
        Self { r_c, y_bottom, y_top }
    }
}

impl Sdf for CombustionChamber {
    fn sdf(&self, p: Vec3) -> f32 {
        // In-plane radial distance from axis
        let r = Vec2::new(p.x, p.z).length();
        // Cylindrical SDF: inside = negative
        let d_radial = r - self.r_c;
        let d_axial = (p.y - (self.y_bottom + self.y_top) * 0.5).abs()
            - (self.y_top - self.y_bottom) * 0.5;
        // Cylinder SDF (exact): max of radial and axial constraints
        let q = Vec2::new(d_radial, d_axial);
        q.max(Vec2::ZERO).length() + q.x.max(q.y).min(0.0)
    }

    fn aabb(&self) -> (Vec3, Vec3) {
        let r = self.r_c;
        (
            Vec3::new(-r, self.y_bottom, -r),
            Vec3::new( r, self.y_top,    r),
        )
    }
}

// ─────────────────────────────────────────────────────────────────────────────
//  INJECTOR PLATE
// ─────────────────────────────────────────────────────────────────────────────

/// Orifice pattern type for the injector plate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum OrificePattern {
    /// Pairs of impinging jets on a single radius.
    DoubletImpinging,
    /// Triplets of impinging jets.
    TripletImpinging,
    /// Co-axial swirl (outer + inner orifices on two radii).
    CoaxialSwirl,
}

/// Flat injector disk with an array of cylindrical orifices.
///
/// The plate SDF represents the solid disk; orifices are subtracted.
pub struct InjectorPlate {
    /// Plate outer radius (= r_c).
    pub radius: f32,
    /// Plate thickness (m).
    pub thickness: f32,
    /// Y position of the plate centre.
    pub y_center: f32,
    /// Orifice diameter (m).
    pub orifice_diameter: f32,
    /// Number of orifices.
    pub orifice_count: usize,
    /// Pattern radius (distance of orifices from axis, m).
    pub pattern_radius: f32,
}

impl InjectorPlate {
    pub fn new(
        r_c: f32,
        thickness: f32,
        y_bottom: f32,
        orifice_diameter: f32,
        orifice_count: usize,
        pattern_radius: f32,
    ) -> Self {
        Self {
            radius: r_c,
            thickness,
            y_center: y_bottom - thickness * 0.5,
            orifice_diameter,
            orifice_count,
            pattern_radius,
        }
    }

    /// SDF of the solid disk (before orifice subtraction).
    fn disk_sdf(&self, p: Vec3) -> f32 {
        let r = Vec2::new(p.x, p.z).length();
        let d_r = r - self.radius;
        let d_y = (p.y - self.y_center).abs() - self.thickness * 0.5;
        let q = Vec2::new(d_r, d_y);
        q.max(Vec2::ZERO).length() + q.x.max(q.y).min(0.0)
    }

    /// SDF of a single cylindrical orifice at angular position `angle_rad`.
    fn orifice_sdf(&self, p: Vec3, angle_rad: f32) -> f32 {
        let hole_r = self.orifice_diameter * 0.5;
        let cx = self.pattern_radius * angle_rad.cos();
        let cz = self.pattern_radius * angle_rad.sin();
        // Vertical cylinder centred at (cx, *, cz)
        let dx = p.x - cx;
        let dz = p.z - cz;
        let radial = (dx * dx + dz * dz).sqrt() - hole_r;
        radial.max(-(p.y - self.y_center).abs() + self.thickness * 0.5 + 1e-3)
            .min(self.disk_sdf(p))  // clamp to plate bounds
    }
}

impl Sdf for InjectorPlate {
    fn sdf(&self, p: Vec3) -> f32 {
        let d_disk = self.disk_sdf(p);

        // Subtract all orifices
        let mut d = d_disk;
        if self.orifice_count > 0 {
            let hole_r = self.orifice_diameter * 0.5;
            for i in 0..self.orifice_count {
                let angle = 2.0 * PI * (i as f32) / (self.orifice_count as f32);
                let cx = self.pattern_radius * angle.cos();
                let cz = self.pattern_radius * angle.sin();
                let dx = p.x - cx;
                let dz = p.z - cz;
                let d_hole_radial = (dx * dx + dz * dz).sqrt() - hole_r;
                // CSG subtraction: max(d, -d_hole)
                // Hole extends through full plate thickness; use cylinder SDF
                let d_hole_axial = (p.y - self.y_center).abs() - self.thickness;
                let hole_cyl = d_hole_radial.max(d_hole_axial);
                d = d.max(-hole_cyl);
            }
        }
        d
    }

    fn aabb(&self) -> (Vec3, Vec3) {
        let r = self.radius;
        let half_t = self.thickness * 0.5;
        (
            Vec3::new(-r, self.y_center - half_t, -r),
            Vec3::new( r, self.y_center + half_t,  r),
        )
    }
}

// ─────────────────────────────────────────────────────────────────────────────
//  TESTS
// ─────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chamber_centreline_inside() {
        let ch = CombustionChamber::from_params(0.012, 0.040, 35.0, 1.1);
        // Centre of the chamber
        let mid_y = (ch.y_bottom + ch.y_top) * 0.5;
        let d = ch.sdf(Vec3::new(0.0, mid_y, 0.0));
        assert!(d < 0.0, "chamber centreline SDF should be inside (negative), got {d:.4}");
    }

    #[test]
    fn chamber_wall_near_zero() {
        let ch = CombustionChamber::from_params(0.012, 0.040, 35.0, 1.1);
        let mid_y = (ch.y_bottom + ch.y_top) * 0.5;
        let d = ch.sdf(Vec3::new(ch.r_c, mid_y, 0.0));
        assert!(d.abs() < 1e-5, "chamber wall SDF should be ≈ 0, got {d:.4}");
    }

    #[test]
    fn chamber_outside_positive() {
        let ch = CombustionChamber::from_params(0.012, 0.040, 35.0, 1.1);
        let mid_y = (ch.y_bottom + ch.y_top) * 0.5;
        let d = ch.sdf(Vec3::new(0.1, mid_y, 0.0));
        assert!(d > 0.0, "outside chamber SDF should be positive, got {d:.4}");
    }

    #[test]
    fn chamber_aabb_valid() {
        let ch = CombustionChamber::from_params(0.012, 0.040, 35.0, 1.1);
        let (lo, hi) = ch.aabb();
        assert!(lo.x < 0.0 && hi.x > 0.0);
        assert!(lo.y < 0.0 && hi.y <= 0.0);
    }

    #[test]
    fn injector_plate_disk_solid() {
        let plate = InjectorPlate::new(0.040, 0.005, -0.150, 0.002, 0, 0.020);
        // On the plate face, within radius, no orifices → negative (inside solid)
        let d = plate.sdf(Vec3::new(0.01, plate.y_center, 0.01));
        assert!(d < 0.0, "inside plate should be negative, got {d:.4}");
    }

    #[test]
    fn injector_plate_outside_positive() {
        let plate = InjectorPlate::new(0.040, 0.005, -0.150, 0.002, 0, 0.020);
        let d = plate.sdf(Vec3::new(0.1, plate.y_center, 0.0));
        assert!(d > 0.0, "outside plate should be positive, got {d:.4}");
    }
}
