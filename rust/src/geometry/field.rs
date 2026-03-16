//! Scalar field trait and built-in implementations.
//!
//! A `ScalarField` maps any world-space point to a scalar value.
//! Fields can drive variable-density infills, displacement maps, and
//! other spatially-varying parameters.

use glam::Vec3;
use std::sync::Arc;
use crate::geometry::Sdf;

// ─────────────────────────────────────────────────────────────────────────────
//  TRAIT
// ─────────────────────────────────────────────────────────────────────────────

/// Evaluates a scalar value at any world-space point.
pub trait ScalarField: Send + Sync {
    fn evaluate(&self, p: Vec3) -> f32;
}

// ─────────────────────────────────────────────────────────────────────────────
//  BUILT-IN FIELDS
// ─────────────────────────────────────────────────────────────────────────────

/// Returns the SDF value of an underlying geometry as a scalar.
pub struct DistanceField {
    sdf: Arc<dyn Sdf>,
}

impl DistanceField {
    pub fn new(sdf: Arc<dyn Sdf>) -> Self {
        Self { sdf }
    }
}

impl ScalarField for DistanceField {
    fn evaluate(&self, p: Vec3) -> f32 {
        self.sdf.sdf(p)
    }
}

/// Linear gradient between two scalar values along one world-space axis.
///
/// Returns `value_start` at `axis_start`, `value_end` at `axis_end`,
/// clamped to [0, 1] before mapping to [value_start, value_end].
pub struct LinearGradient {
    /// World-space coordinate of the start point along `axis`.
    pub axis_start: f32,
    /// World-space coordinate of the end point along `axis`.
    pub axis_end: f32,
    /// Value at `axis_start`.
    pub value_start: f32,
    /// Value at `axis_end`.
    pub value_end: f32,
    /// Axis index: 0 = X, 1 = Y, 2 = Z.
    pub axis: usize,
}

impl LinearGradient {
    pub fn along_x(x_start: f32, x_end: f32, v_start: f32, v_end: f32) -> Self {
        Self { axis_start: x_start, axis_end: x_end, value_start: v_start, value_end: v_end, axis: 0 }
    }

    pub fn along_y(y_start: f32, y_end: f32, v_start: f32, v_end: f32) -> Self {
        Self { axis_start: y_start, axis_end: y_end, value_start: v_start, value_end: v_end, axis: 1 }
    }

    pub fn along_z(z_start: f32, z_end: f32, v_start: f32, v_end: f32) -> Self {
        Self { axis_start: z_start, axis_end: z_end, value_start: v_start, value_end: v_end, axis: 2 }
    }
}

impl ScalarField for LinearGradient {
    fn evaluate(&self, p: Vec3) -> f32 {
        let coord = p[self.axis];
        let span = self.axis_end - self.axis_start;
        let t = if span.abs() < 1e-10 {
            0.0
        } else {
            ((coord - self.axis_start) / span).clamp(0.0, 1.0)
        };
        self.value_start + t * (self.value_end - self.value_start)
    }
}

/// Radial gradient: value rises from `value_center` at `center` to
/// `value_edge` at distance `radius`, clamped beyond `radius`.
pub struct RadialGradient {
    /// Centre point of the gradient.
    pub center: Vec3,
    /// Radius at which the value equals `value_edge`.
    pub radius: f32,
    /// Scalar value at the centre.
    pub value_center: f32,
    /// Scalar value at the edge (distance = radius).
    pub value_edge: f32,
}

impl RadialGradient {
    pub fn new(center: Vec3, radius: f32, value_center: f32, value_edge: f32) -> Self {
        Self { center, radius, value_center, value_edge }
    }
}

impl ScalarField for RadialGradient {
    fn evaluate(&self, p: Vec3) -> f32 {
        let t = if self.radius < 1e-10 {
            0.0
        } else {
            ((p - self.center).length() / self.radius).clamp(0.0, 1.0)
        };
        self.value_center + t * (self.value_edge - self.value_center)
    }
}

/// 3-D value noise field in [0, 1] based on a fast integer hash.
///
/// The noise is smooth (quintic interpolation) and has no external dependencies.
pub struct NoiseField {
    /// Overall scale: smaller = higher frequency.
    pub scale: f32,
    /// Offset added to the noise value.
    pub offset: f32,
    /// Multiplier applied after offset.
    pub amplitude: f32,
}

impl NoiseField {
    pub fn new(scale: f32) -> Self {
        Self { scale, offset: 0.0, amplitude: 1.0 }
    }
}

/// Hash for 3D lattice coordinates → float in [0, 1].
fn hash3(ix: i32, iy: i32, iz: i32) -> f32 {
    let mut h = ix.wrapping_mul(1619)
        ^ iy.wrapping_mul(31337)
        ^ iz.wrapping_mul(1000003);
    h = h.wrapping_mul(h).wrapping_mul(6364136223846793005i64 as i32);
    // Map to [0, 1]
    (h as u32 as f32) / (u32::MAX as f32)
}

/// Quintic interpolation weight: 6t⁵ − 15t⁴ + 10t³
#[inline]
fn quintic(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

impl ScalarField for NoiseField {
    fn evaluate(&self, p: Vec3) -> f32 {
        let sp = p / self.scale;
        let ix = sp.x.floor() as i32;
        let iy = sp.y.floor() as i32;
        let iz = sp.z.floor() as i32;
        let fx = sp.x - ix as f32;
        let fy = sp.y - iy as f32;
        let fz = sp.z - iz as f32;

        let ux = quintic(fx);
        let uy = quintic(fy);
        let uz = quintic(fz);

        let c000 = hash3(ix,   iy,   iz  );
        let c100 = hash3(ix+1, iy,   iz  );
        let c010 = hash3(ix,   iy+1, iz  );
        let c110 = hash3(ix+1, iy+1, iz  );
        let c001 = hash3(ix,   iy,   iz+1);
        let c101 = hash3(ix+1, iy,   iz+1);
        let c011 = hash3(ix,   iy+1, iz+1);
        let c111 = hash3(ix+1, iy+1, iz+1);

        let x00 = c000 + ux * (c100 - c000);
        let x10 = c010 + ux * (c110 - c010);
        let x01 = c001 + ux * (c101 - c001);
        let x11 = c011 + ux * (c111 - c011);

        let y0 = x00 + uy * (x10 - x00);
        let y1 = x01 + uy * (x11 - x01);

        let noise = y0 + uz * (y1 - y0);
        self.offset + self.amplitude * noise
    }
}

/// Wraps any `ScalarField` to drive an infill's density parameter.
///
/// The density function `f(p) -> f32` in e.g. `VariableDensityGyroid` can be
/// replaced with `FieldDrivenInfill` so any `ScalarField` works as a driver.
pub struct FieldDrivenInfill {
    field: Arc<dyn ScalarField>,
    /// Clamps the output to [min_density, max_density].
    pub min_density: f32,
    pub max_density: f32,
}

impl FieldDrivenInfill {
    pub fn new(field: Arc<dyn ScalarField>, min_density: f32, max_density: f32) -> Self {
        Self { field, min_density, max_density }
    }
}

impl ScalarField for FieldDrivenInfill {
    fn evaluate(&self, p: Vec3) -> f32 {
        self.field.evaluate(p).clamp(self.min_density, self.max_density)
    }
}

// ─────────────────────────────────────────────────────────────────────────────
//  TESTS
// ─────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    const EPS: f32 = 1e-5;

    fn approx(a: f32, b: f32) -> bool {
        (a - b).abs() < EPS
    }

    // ── LinearGradient ──────────────────────────────────────────────────────

    #[test]
    fn linear_gradient_start_value() {
        let g = LinearGradient::along_x(0.0, 10.0, 0.0, 1.0);
        assert!(approx(g.evaluate(Vec3::new(0.0, 5.0, 3.0)), 0.0));
    }

    #[test]
    fn linear_gradient_end_value() {
        let g = LinearGradient::along_x(0.0, 10.0, 0.0, 1.0);
        assert!(approx(g.evaluate(Vec3::new(10.0, 5.0, 3.0)), 1.0));
    }

    #[test]
    fn linear_gradient_midpoint() {
        let g = LinearGradient::along_x(0.0, 10.0, 0.0, 1.0);
        assert!(approx(g.evaluate(Vec3::new(5.0, 0.0, 0.0)), 0.5));
    }

    #[test]
    fn linear_gradient_clamped_below() {
        let g = LinearGradient::along_y(0.0, 1.0, 2.0, 5.0);
        assert!(approx(g.evaluate(Vec3::new(0.0, -10.0, 0.0)), 2.0));
    }

    #[test]
    fn linear_gradient_clamped_above() {
        let g = LinearGradient::along_y(0.0, 1.0, 2.0, 5.0);
        assert!(approx(g.evaluate(Vec3::new(0.0, 100.0, 0.0)), 5.0));
    }

    #[test]
    fn linear_gradient_along_z() {
        let g = LinearGradient::along_z(-1.0, 1.0, 10.0, 20.0);
        assert!(approx(g.evaluate(Vec3::new(0.0, 0.0, 0.0)), 15.0)); // midpoint
    }

    // ── RadialGradient ──────────────────────────────────────────────────────

    #[test]
    fn radial_gradient_at_center() {
        let g = RadialGradient::new(Vec3::ZERO, 5.0, 1.0, 0.0);
        assert!(approx(g.evaluate(Vec3::ZERO), 1.0));
    }

    #[test]
    fn radial_gradient_at_edge() {
        let g = RadialGradient::new(Vec3::ZERO, 5.0, 1.0, 0.0);
        assert!(approx(g.evaluate(Vec3::new(5.0, 0.0, 0.0)), 0.0));
    }

    #[test]
    fn radial_gradient_midpoint() {
        let g = RadialGradient::new(Vec3::ZERO, 4.0, 0.0, 1.0);
        assert!(approx(g.evaluate(Vec3::new(2.0, 0.0, 0.0)), 0.5));
    }

    #[test]
    fn radial_gradient_clamped_beyond_radius() {
        let g = RadialGradient::new(Vec3::ZERO, 1.0, 0.0, 1.0);
        let v = g.evaluate(Vec3::new(100.0, 0.0, 0.0));
        assert!(approx(v, 1.0));
    }

    #[test]
    fn radial_gradient_non_origin_center() {
        let g = RadialGradient::new(Vec3::new(1.0, 2.0, 3.0), 2.0, 5.0, 9.0);
        assert!(approx(g.evaluate(Vec3::new(1.0, 2.0, 3.0)), 5.0)); // at center
        assert!(approx(g.evaluate(Vec3::new(3.0, 2.0, 3.0)), 9.0)); // at edge along x
    }

    // ── NoiseField ──────────────────────────────────────────────────────────

    #[test]
    fn noise_in_zero_one() {
        let n = NoiseField::new(1.0);
        for i in 0..20 {
            let p = Vec3::new(i as f32 * 0.37, i as f32 * 0.13, i as f32 * 0.71);
            let v = n.evaluate(p);
            assert!(v >= 0.0 && v <= 1.0, "noise out of [0,1]: {v} at {p}");
        }
    }

    #[test]
    fn noise_varies_spatially() {
        let n = NoiseField::new(1.0);
        let v1 = n.evaluate(Vec3::ZERO);
        let v2 = n.evaluate(Vec3::new(3.7, 1.1, 2.4));
        assert!((v1 - v2).abs() > 1e-6, "noise should vary: v1={v1}, v2={v2}");
    }

    #[test]
    fn noise_scale_affects_frequency() {
        // Larger scale = lower frequency: neighbouring lattice points should be
        // more similar (the gradient at any point is smaller).
        let fine = NoiseField::new(0.1);
        let coarse = NoiseField::new(10.0);
        let p = Vec3::new(1.0, 1.0, 1.0);
        let q = Vec3::new(1.1, 1.0, 1.0);
        let diff_fine = (fine.evaluate(p) - fine.evaluate(q)).abs();
        let diff_coarse = (coarse.evaluate(p) - coarse.evaluate(q)).abs();
        assert!(
            diff_fine > diff_coarse,
            "fine noise should vary more over 0.1 step than coarse: {diff_fine} vs {diff_coarse}"
        );
    }

    // ── DistanceField ────────────────────────────────────────────────────────

    #[test]
    fn distance_field_wraps_sdf() {
        use crate::geometry::primitives::Sphere;
        use std::sync::Arc;
        let sphere = Arc::new(Sphere::new(1.0));
        let df = DistanceField::new(sphere.clone());
        let p = Vec3::new(2.0, 0.0, 0.0);
        assert!((df.evaluate(p) - sphere.sdf(p)).abs() < EPS);
    }

    // ── FieldDrivenInfill ────────────────────────────────────────────────────

    #[test]
    fn field_driven_infill_clamps_min() {
        let inner = Arc::new(LinearGradient::along_x(-10.0, 10.0, -5.0, 5.0));
        let fdi = FieldDrivenInfill::new(inner, 0.0, 1.0);
        assert!(approx(fdi.evaluate(Vec3::new(-10.0, 0.0, 0.0)), 0.0));
    }

    #[test]
    fn field_driven_infill_clamps_max() {
        let inner = Arc::new(LinearGradient::along_x(-10.0, 10.0, -5.0, 5.0));
        let fdi = FieldDrivenInfill::new(inner, 0.0, 1.0);
        assert!(approx(fdi.evaluate(Vec3::new(10.0, 0.0, 0.0)), 1.0));
    }

    #[test]
    fn field_driven_infill_passes_through_midrange() {
        let inner = Arc::new(LinearGradient::along_x(0.0, 1.0, 0.2, 0.8));
        let fdi = FieldDrivenInfill::new(inner, 0.0, 1.0);
        // Midpoint of [0.2, 0.8] = 0.5, which is within [0,1] → no clamping
        assert!(approx(fdi.evaluate(Vec3::new(0.5, 0.0, 0.0)), 0.5));
    }
}
