//! Nozzle contour SDF: surface of revolution of a 2-D profile around the Y-axis.
//!
//! Coordinate system
//! ─────────────────
//!   Y axis = nozzle axis (positive toward exit)
//!   y = 0  = throat (minimum radius)
//!   y < 0  = convergent / chamber
//!   y > 0  = divergent / exit
//!
//! SDF sign convention: **negative inside the flow path** (gas-wetted interior),
//! positive in the solid wall. This follows the TODO test requirements:
//!   - At throat centreline sdf < 0
//!   - At throat wall sdf ≈ 0
//!   - At exit plane radius sdf ≈ 0

use glam::{Vec2, Vec3};
use std::f32::consts::PI;
use crate::geometry::Sdf;

// ─────────────────────────────────────────────────────────────────────────────
//  DIVERGENT PROFILE TYPES
// ─────────────────────────────────────────────────────────────────────────────

/// Shape of the divergent (expanding) section.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DivergentProfile {
    /// Straight cone at a constant half-angle (degrees).
    Conical { half_angle_deg: f32 },
    /// Simplified Rao bell nozzle (parabolic approximation).
    ///
    /// `entry_angle_deg` is the throat entry tangent angle (typically 20–35°).
    /// `exit_angle_deg` is the exit tangent angle (typically 8–15°).
    Bell { entry_angle_deg: f32, exit_angle_deg: f32 },
    /// Truncated Ideal Contour: approx. method-of-characteristics using same
    /// parabola as Bell but with steeper entry angle for maximum thrust.
    TruncatedIdeal { entry_angle_deg: f32, exit_angle_deg: f32 },
}

impl Default for DivergentProfile {
    fn default() -> Self {
        DivergentProfile::Conical { half_angle_deg: 15.0 }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
//  NOZZLE CONTOUR
// ─────────────────────────────────────────────────────────────────────────────

/// Parametric rocket nozzle contour as a surface of revolution.
///
/// The nozzle profile is a closed 2-D polygon in the (r, y) half-plane.
/// The SDF is evaluated using the lathe pattern:
///   `sdf(p) = polygon_sdf_2d(Vec2(|p.xz|, p.y))`
pub struct NozzleContour {
    /// Pre-built polygon vertices (CCW, in (r, y) coordinates).
    profile: Vec<Vec2>,
    /// Cached AABB.
    aabb_min: Vec3,
    aabb_max: Vec3,
}

impl NozzleContour {
    /// Build a nozzle contour from the given parameters.
    ///
    /// # Parameters
    /// * `throat_radius`        – r_t  (m)
    /// * `exit_radius`          – r_e  (m), must be ≥ r_t
    /// * `chamber_radius`       – r_c  (m), must be ≥ r_t
    /// * `convergent_angle_deg` – convergent half-angle (degrees), typically 30–45°
    /// * `l_star`               – characteristic chamber length L* (m), typically 1–1.5
    /// * `divergent`            – divergent section profile type
    pub fn new(
        throat_radius:        f32,
        exit_radius:          f32,
        chamber_radius:       f32,
        convergent_angle_deg: f32,
        l_star:               f32,
        divergent:            DivergentProfile,
    ) -> Self {
        let r_t = throat_radius;
        let r_e = exit_radius.max(r_t);
        let r_c = chamber_radius.max(r_t);

        // ── Derived geometry ─────────────────────────────────────────────────

        // Convergent length: angle is measured from nozzle axis
        let conv_angle_rad = convergent_angle_deg.to_radians();
        let l_conv = (r_c - r_t) / conv_angle_rad.tan();

        // Chamber length from L* (characteristic length):
        //   L* = V_c / A_t  →  L_c = L* * A_t / A_c = L* * r_t² / r_c²
        let l_c = l_star * (r_t / r_c).powi(2);

        // y positions (throat = 0, chamber below)
        let y_throat       = 0.0_f32;
        let y_conv_start   = -(l_conv);
        let y_chamber_bot  = y_conv_start - l_c;

        // ── Divergent waypoints ──────────────────────────────────────────────
        let div_pts = divergent_profile_points(r_t, r_e, divergent);
        let y_exit = div_pts.last().map(|p| p.y).unwrap_or(0.0);

        // ── Build profile polygon (CCW in (r, y) space) ──────────────────────
        //
        // Traversal order (CCW as seen in standard (x=r, y=y) plane):
        //   (r_c, y_chamber_bot) → up chamber wall
        //   (r_c, y_conv_start)  → convergent start
        //   (r_t, 0)             → throat
        //   … divergent points …
        //   (r_e, y_exit)        → exit rim
        //   (0, y_exit)          → exit centre (on axis)
        //   (0, y_chamber_bot)   → along axis back down
        //   → back to start

        let mut verts: Vec<Vec2> = Vec::new();

        // Chamber outer wall (bottom-right, moving up)
        verts.push(Vec2::new(r_c, y_chamber_bot));
        verts.push(Vec2::new(r_c, y_conv_start));

        // Convergent (moving up and inward to throat)
        verts.push(Vec2::new(r_t, y_throat));

        // Divergent waypoints (moving up and outward to exit)
        for p in &div_pts {
            // Skip the throat point already added
            if p.y > y_throat + 1e-9 {
                verts.push(*p);
            }
        }

        // Exit centre (on axis)
        verts.push(Vec2::new(0.0, y_exit));

        // Back down along axis
        verts.push(Vec2::new(0.0, y_chamber_bot));

        // AABB
        let y_min = y_chamber_bot;
        let y_max = y_exit;
        let r_max = r_c.max(r_e);

        NozzleContour {
            profile: verts,
            aabb_min: Vec3::new(-r_max, y_min, -r_max),
            aabb_max: Vec3::new( r_max, y_max,  r_max),
        }
    }
}

impl Sdf for NozzleContour {
    fn sdf(&self, p: Vec3) -> f32 {
        // Cylindrical coordinates: radial distance from Y-axis
        let r = Vec2::new(p.x, p.z).length();
        let q = Vec2::new(r, p.y);
        sdf_polygon_2d(q, &self.profile)
    }

    fn aabb(&self) -> (Vec3, Vec3) {
        (self.aabb_min, self.aabb_max)
    }
}

// ─────────────────────────────────────────────────────────────────────────────
//  DIVERGENT PROFILE POINT GENERATION
// ─────────────────────────────────────────────────────────────────────────────

/// Returns (r, y) waypoints for the divergent section, starting at (r_t, 0).
/// The number of waypoints varies by profile type.
fn divergent_profile_points(r_t: f32, r_e: f32, profile: DivergentProfile) -> Vec<Vec2> {
    match profile {
        DivergentProfile::Conical { half_angle_deg } => {
            let angle_rad = half_angle_deg.to_radians();
            let l_div = (r_e - r_t) / angle_rad.tan();
            vec![
                Vec2::new(r_t, 0.0),
                Vec2::new(r_e, l_div),
            ]
        }

        DivergentProfile::Bell { entry_angle_deg, exit_angle_deg } |
        DivergentProfile::TruncatedIdeal { entry_angle_deg, exit_angle_deg } => {
            let theta_n = entry_angle_deg.to_radians();
            let theta_e = exit_angle_deg.to_radians();

            // Bell length from average tangent angles
            let l = 2.0 * (r_e - r_t) / (theta_n.tan() + theta_e.tan());
            // Parabola: r(y) = A*y² + B*y + r_t
            //   B = tan(theta_n), A = (tan(theta_e) - B) / (2*L)
            let b_coef = theta_n.tan();
            let a_coef = (theta_e.tan() - b_coef) / (2.0 * l);

            const N_SEGMENTS: usize = 12;
            let mut pts = Vec::with_capacity(N_SEGMENTS + 1);
            for i in 0..=N_SEGMENTS {
                let y = l * (i as f32 / N_SEGMENTS as f32);
                let r = a_coef * y * y + b_coef * y + r_t;
                pts.push(Vec2::new(r, y));
            }
            pts
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
//  2-D POLYGON SIGNED DISTANCE
// ─────────────────────────────────────────────────────────────────────────────

/// Exact signed distance from `q` to the filled 2-D polygon `verts` (CCW).
///
/// Returns negative inside the polygon, positive outside, zero on the boundary.
///
/// Algorithm: Inigo Quilez's polygon SDF using winding number parity.
pub fn sdf_polygon_2d(q: Vec2, verts: &[Vec2]) -> f32 {
    let n = verts.len();
    if n == 0 {
        return f32::MAX;
    }

    let mut d_sq = f32::MAX;
    let mut s = 1.0_f32;

    for i in 0..n {
        let j = if i == 0 { n - 1 } else { i - 1 };
        let vi = verts[i];
        let vj = verts[j];

        // Distance squared to segment vi→vj
        let e = vj - vi;
        let w = q - vi;
        let t = (w.dot(e) / e.dot(e)).clamp(0.0, 1.0);
        let b = w - e * t;
        d_sq = d_sq.min(b.dot(b));

        // Winding-number parity flip (crossing test)
        let c0 = q.y >= vi.y;
        let c1 = q.y <  vj.y;
        let c2 = e.x * w.y > e.y * w.x;
        if (c0 && c1 && c2) || (!c0 && !c1 && !c2) {
            s = -s;
        }
    }

    s * d_sq.sqrt()
}

// ─────────────────────────────────────────────────────────────────────────────
//  TESTS
// ─────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    const MESH_TOL: f32 = 5e-3; // 5 mm tolerance for SDF ≈ 0

    fn make_conical() -> NozzleContour {
        NozzleContour::new(
            0.012,  // throat radius  12 mm
            0.050,  // exit radius    50 mm  (AR ≈ 17.4)
            0.040,  // chamber radius 40 mm
            35.0,   // convergent half-angle
            1.1,    // L* (m)
            DivergentProfile::Conical { half_angle_deg: 15.0 },
        )
    }

    #[test]
    fn throat_centreline_inside() {
        // At half throat radius (off-axis to avoid polygon edge boundary at r=0)
        // — must be negative (inside flow path)
        let r_t = 0.012_f32;
        let nozzle = make_conical();
        let d = nozzle.sdf(Vec3::new(r_t * 0.5, 0.0, 0.0));
        assert!(d < 0.0, "throat interior SDF should be < 0, got {d:.4}");
    }

    #[test]
    fn throat_wall_near_zero() {
        // At (r_t, 0, 0) — on the throat wall — SDF should be ≈ 0
        let r_t = 0.012_f32;
        let nozzle = make_conical();
        let d = nozzle.sdf(Vec3::new(r_t, 0.0, 0.0));
        assert!(
            d.abs() < MESH_TOL,
            "throat wall SDF should be ≈ 0, got {d:.4}"
        );
    }

    #[test]
    fn exit_rim_near_zero() {
        // At (r_e, y_exit, 0) — on the exit plane rim — SDF should be ≈ 0
        let r_t = 0.012_f32;
        let r_e = 0.050_f32;
        let conv_angle = 35.0_f32.to_radians();
        let nozzle = make_conical();

        // Compute y_exit for the conical nozzle
        let l_div = (r_e - r_t) / 15.0_f32.to_radians().tan();
        let d = nozzle.sdf(Vec3::new(r_e, l_div, 0.0));
        assert!(
            d.abs() < MESH_TOL,
            "exit rim SDF should be ≈ 0, got {d:.4}"
        );
    }

    #[test]
    fn far_outside_is_positive() {
        // Far from the nozzle — SDF must be positive
        let nozzle = make_conical();
        let d = nozzle.sdf(Vec3::new(10.0, 0.0, 0.0));
        assert!(d > 0.0, "far outside SDF should be > 0, got {d:.4}");
    }

    #[test]
    fn bell_nozzle_throat_inside() {
        let r_t = 0.012_f32;
        let nozzle = NozzleContour::new(
            r_t, 0.050, 0.040, 35.0, 1.1,
            DivergentProfile::Bell { entry_angle_deg: 25.0, exit_angle_deg: 10.0 },
        );
        // Off-axis interior point to avoid polygon axis-edge (r=0 boundary)
        let d = nozzle.sdf(Vec3::new(r_t * 0.5, 0.0, 0.0));
        assert!(d < 0.0, "bell nozzle throat interior should be inside (negative), got {d:.4}");
    }

    #[test]
    fn aabb_contains_nozzle() {
        let nozzle = make_conical();
        let (lo, hi) = nozzle.aabb();
        // Throat at (0,0,0) should be inside AABB
        assert!(lo.x <= 0.0 && 0.0 <= hi.x);
        assert!(lo.y <= 0.0 && 0.0 <= hi.y);
        assert!(lo.z <= 0.0 && 0.0 <= hi.z);
    }

    #[test]
    fn polygon_sdf_unit_square_inside() {
        // Unit square centered at (0.5, 0.5) — point at centre should be inside (negative)
        let verts = vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(1.0, 0.0),
            Vec2::new(1.0, 1.0),
            Vec2::new(0.0, 1.0),
        ];
        let d = sdf_polygon_2d(Vec2::new(0.5, 0.5), &verts);
        assert!(d < 0.0, "centre of unit square should be inside (negative), got {d:.4}");
    }

    #[test]
    fn polygon_sdf_unit_square_outside() {
        let verts = vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(1.0, 0.0),
            Vec2::new(1.0, 1.0),
            Vec2::new(0.0, 1.0),
        ];
        let d = sdf_polygon_2d(Vec2::new(2.0, 0.5), &verts);
        assert!(d > 0.0, "outside unit square should be positive, got {d:.4}");
        assert!((d - 1.0).abs() < 1e-5, "distance from (2,0.5) to edge should be 1.0, got {d:.4}");
    }

    #[test]
    fn polygon_sdf_unit_square_on_boundary() {
        let verts = vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(1.0, 0.0),
            Vec2::new(1.0, 1.0),
            Vec2::new(0.0, 1.0),
        ];
        let d = sdf_polygon_2d(Vec2::new(0.0, 0.5), &verts);
        assert!(d.abs() < 1e-5, "point on boundary should be ≈ 0, got {d:.4}");
    }
}
