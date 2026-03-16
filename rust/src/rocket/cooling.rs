//! Regenerative cooling jacket, manifolds, and film cooling holes.
//!
//! All SDFs use the same sign convention as the rest of the rocket module:
//! **negative inside the material / flow path, positive outside**.

use glam::{Vec2, Vec3};
use std::f32::consts::PI;
use std::sync::Arc;
use crate::geometry::Sdf;
use super::nozzle::NozzleContour;

// ─────────────────────────────────────────────────────────────────────────────
//  REGENERATIVE COOLING JACKET
// ─────────────────────────────────────────────────────────────────────────────

/// Shell of cooling channels that wraps the nozzle.
///
/// The jacket occupies the annular region where the nozzle-flow-path SDF value
/// is between `t_wall` (inner cooling-channel wall) and `t_wall + t_jacket`
/// (outer cooling-channel wall).
///
/// SDF is negative **inside the jacket material** and positive outside.
pub struct RegenerativeCooling {
    nozzle:   Arc<NozzleContour>,
    t_wall:   f32,
    t_jacket: f32,
}

impl RegenerativeCooling {
    pub fn new(nozzle: Arc<NozzleContour>, wall_thickness: f32, jacket_thickness: f32) -> Self {
        Self {
            nozzle,
            t_wall:   wall_thickness,
            t_jacket: jacket_thickness,
        }
    }
}

impl Sdf for RegenerativeCooling {
    /// Exact signed distance to the jacket shell.
    ///
    /// The jacket is the region where `t_wall < d_nozzle < t_wall + t_jacket`
    /// (d_nozzle is positive outside the nozzle flow path, i.e. in the solid).
    ///
    /// Using the identity:  shell_sdf = |d - mid| - half
    fn sdf(&self, p: Vec3) -> f32 {
        let d_nozzle = self.nozzle.sdf(p);
        let mid  = self.t_wall + self.t_jacket * 0.5;
        let half = self.t_jacket * 0.5;
        (d_nozzle - mid).abs() - half
    }

    fn aabb(&self) -> (Vec3, Vec3) {
        let (lo, hi) = self.nozzle.aabb();
        let pad = self.t_wall + self.t_jacket;
        (lo - Vec3::splat(pad), hi + Vec3::splat(pad))
    }
}

// ─────────────────────────────────────────────────────────────────────────────
//  MANIFOLD INLET / OUTLET
// ─────────────────────────────────────────────────────────────────────────────

/// A toroidal manifold ring that distributes coolant around the nozzle at a
/// fixed axial station, with a cylindrical connection port.
pub struct CoolingManifold {
    /// Y position of the manifold centre.
    pub y_center: f32,
    /// Nozzle radius at this axial station (to set torus orbit radius).
    pub orbit_radius: f32,
    /// Torus tube radius.
    pub tube_radius: f32,
}

impl CoolingManifold {
    pub fn new(y_center: f32, orbit_radius: f32, tube_radius: f32) -> Self {
        Self { y_center, orbit_radius, tube_radius }
    }
}

impl Sdf for CoolingManifold {
    fn sdf(&self, p: Vec3) -> f32 {
        // Standard torus SDF: ||(|xz| - R, y)|| - r
        let q = Vec2::new(
            Vec2::new(p.x, p.z).length() - self.orbit_radius,
            p.y - self.y_center,
        );
        q.length() - self.tube_radius
    }

    fn aabb(&self) -> (Vec3, Vec3) {
        let r = self.orbit_radius + self.tube_radius;
        let h = self.tube_radius;
        (
            Vec3::new(-r, self.y_center - h, -r),
            Vec3::new( r, self.y_center + h,  r),
        )
    }
}

// ─────────────────────────────────────────────────────────────────────────────
//  FILM COOLING HOLES
// ─────────────────────────────────────────────────────────────────────────────

/// A ring of cylindrical holes drilled through the nozzle wall at a fixed
/// axial station, aimed inward (parallel to Y axis for simplicity).
///
/// These are CSG-subtracted from the nozzle solid by negating the SDF.
/// The SDF returned here is for the union of the cylindrical holes;
/// to subtract: use `max(nozzle_sdf, -film_holes_sdf)`.
pub struct FilmCoolingHoles {
    /// Y position of the hole ring (axial station).
    pub y_station: f32,
    /// Radius at which holes are centred (nozzle radius + offset).
    pub ring_radius: f32,
    /// Hole cylinder radius.
    pub hole_radius: f32,
    /// Depth of each hole (axial extent).
    pub hole_depth: f32,
    /// Number of holes around the ring.
    pub hole_count: usize,
}

impl FilmCoolingHoles {
    pub fn new(
        y_station:   f32,
        ring_radius: f32,
        hole_radius: f32,
        hole_depth:  f32,
        hole_count:  usize,
    ) -> Self {
        Self { y_station, ring_radius, hole_radius, hole_depth, hole_count }
    }
}

impl Sdf for FilmCoolingHoles {
    /// SDF of the **union** of all film-cooling cylindrical holes.
    /// This is the SDF of the empty space inside the holes; subtract from wall.
    fn sdf(&self, p: Vec3) -> f32 {
        if self.hole_count == 0 {
            return f32::MAX;
        }
        let mut d = f32::MAX;
        for i in 0..self.hole_count {
            let angle = 2.0 * PI * (i as f32) / (self.hole_count as f32);
            let cx = self.ring_radius * angle.cos();
            let cz = self.ring_radius * angle.sin();
            // Vertical cylinder at (cx, *, cz) with radius hole_radius
            let dx = p.x - cx;
            let dz = p.z - cz;
            let d_radial = (dx * dx + dz * dz).sqrt() - self.hole_radius;
            let d_axial  = (p.y - self.y_station).abs() - self.hole_depth * 0.5;
            let q = Vec2::new(d_radial, d_axial);
            let d_hole = q.max(Vec2::ZERO).length() + q.x.max(q.y).min(0.0);
            d = d.min(d_hole);
        }
        d
    }

    fn aabb(&self) -> (Vec3, Vec3) {
        let r = self.ring_radius + self.hole_radius;
        let h = self.hole_depth * 0.5;
        (
            Vec3::new(-r, self.y_station - h, -r),
            Vec3::new( r, self.y_station + h,  r),
        )
    }
}

// ─────────────────────────────────────────────────────────────────────────────
//  TESTS
// ─────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rocket::nozzle::{DivergentProfile, NozzleContour};

    fn make_nozzle() -> Arc<NozzleContour> {
        Arc::new(NozzleContour::new(
            0.012, 0.050, 0.040, 35.0, 1.1,
            DivergentProfile::Conical { half_angle_deg: 15.0 },
        ))
    }

    // ── RegenerativeCooling ──────────────────────────────────────────────────

    #[test]
    fn jacket_inside_is_negative() {
        let nozzle = make_nozzle();
        let t_wall   = 0.002_f32;
        let t_jacket = 0.003_f32;
        let jacket = RegenerativeCooling::new(nozzle.clone(), t_wall, t_jacket);

        // A point at nozzle-flow-path sdf = t_wall + t_jacket/2 (mid-jacket)
        // We need to find such a point. At the throat y=0, r = r_t + t_wall + t_jacket/2
        let r_mid = 0.012 + t_wall + t_jacket / 2.0;
        let p = Vec3::new(r_mid, 0.0, 0.0);
        let d = jacket.sdf(p);
        assert!(d < 0.0, "mid-jacket SDF should be negative (inside), got {d:.6}");
    }

    #[test]
    fn jacket_inside_flow_path_is_positive() {
        let nozzle = make_nozzle();
        let jacket = RegenerativeCooling::new(nozzle, 0.002, 0.003);
        // At nozzle throat centreline — inside flow path (d_nozzle < 0) → outside jacket
        let d = jacket.sdf(Vec3::ZERO);
        assert!(d > 0.0, "flow-path centre should be outside jacket (positive), got {d:.6}");
    }

    #[test]
    fn jacket_aabb_larger_than_nozzle() {
        let nozzle = make_nozzle();
        let (nlo, nhi) = nozzle.aabb();
        let jacket = RegenerativeCooling::new(nozzle, 0.002, 0.003);
        let (jlo, jhi) = jacket.aabb();
        assert!(jlo.x < nlo.x, "jacket AABB should extend beyond nozzle");
        assert!(jhi.x > nhi.x);
    }

    // ── CoolingManifold ──────────────────────────────────────────────────────

    #[test]
    fn manifold_tube_centre_inside() {
        let m = CoolingManifold::new(0.05, 0.055, 0.005);
        // Centre of the torus tube: at (orbit_radius, y_center, 0)
        let p = Vec3::new(m.orbit_radius, m.y_center, 0.0);
        let d = m.sdf(p);
        assert!(d < 0.0, "manifold tube centre should be inside (negative), got {d:.6}");
    }

    #[test]
    fn manifold_far_point_positive() {
        let m = CoolingManifold::new(0.05, 0.055, 0.005);
        let d = m.sdf(Vec3::new(10.0, 0.0, 0.0));
        assert!(d > 0.0, "far from manifold should be positive, got {d:.6}");
    }

    // ── FilmCoolingHoles ─────────────────────────────────────────────────────

    #[test]
    fn film_holes_inside_hole_is_negative() {
        let holes = FilmCoolingHoles::new(0.02, 0.015, 0.001, 0.003, 8);
        // Centre of hole #0 at angle 0: (ring_radius, y_station, 0)
        let p = Vec3::new(holes.ring_radius, holes.y_station, 0.0);
        let d = holes.sdf(p);
        assert!(d < 0.0, "inside film hole should be negative, got {d:.6}");
    }

    #[test]
    fn film_holes_outside_positive() {
        let holes = FilmCoolingHoles::new(0.02, 0.015, 0.001, 0.003, 8);
        let d = holes.sdf(Vec3::new(0.0, holes.y_station, 0.0));
        // On axis, far from any hole
        assert!(d > 0.0, "on-axis point should be outside holes (positive), got {d:.6}");
    }
}
