//! SPH (Smoothed Particle Hydrodynamics) fluid simulation.
//!
//! Implements weakly-compressible SPH following Monaghan (1992):
//!   - Cubic-spline kernel with compact support 2h
//!   - Tait equation of state (γ = 7) for near-incompressibility
//!   - Monaghan artificial viscosity for stability
//!   - SpatialHash neighbour search for O(N) density/force evaluation
//!   - SDF-based solid boundary: push-out + velocity reflection

use glam::Vec3;
use crate::acceleration::spatial_hash::SpatialHash;

// ─────────────────────────────────────────────────────────────────────────────
//  PARTICLE
// ─────────────────────────────────────────────────────────────────────────────

/// A single SPH fluid particle.
#[derive(Clone, Debug)]
pub struct FluidParticle {
    pub position: Vec3,
    pub velocity: Vec3,
    /// Current mass density ρ (kg/m³).
    pub density:  f32,
    /// Current pressure p (Pa).
    pub pressure: f32,
}

impl FluidParticle {
    pub fn new(position: Vec3, velocity: Vec3) -> Self {
        Self { position, velocity, density: 0.0, pressure: 0.0 }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
//  SPH KERNEL  (cubic spline, compact support 2h)
// ─────────────────────────────────────────────────────────────────────────────

/// Cubic-spline kernel value W(r, h).
///
/// Normalised so ∫ W dV = 1 in 3-D.  Compact support radius = 2h.
///
/// Definition (Monaghan 1992):
///   α = 3 / (2π h³)
///   W = α · (2/3 − q² + ½q³)   for q ∈ [0, 1]
///   W = α · (1/6)(2 − q)³       for q ∈ (1, 2]
///   W = 0                        for q > 2
/// where q = r / h.
#[inline]
pub fn kernel_w(r: f32, h: f32) -> f32 {
    let q = r / h;
    let alpha = 3.0 / (2.0 * std::f32::consts::PI * h * h * h);
    if q < 1.0 {
        alpha * (2.0 / 3.0 - q * q + 0.5 * q * q * q)
    } else if q < 2.0 {
        let t = 2.0 - q;
        alpha * (1.0 / 6.0) * t * t * t
    } else {
        0.0
    }
}

/// Gradient of the cubic-spline kernel: ∇W(r⃗, h) = (dW/dr)(r̂).
///
/// Returns Vec3::ZERO when r = 0 (kernel peak, gradient undefined).
///
/// dW/dr:
///   α/h · (−2q + (3/2)q²)       for q ∈ [0, 1]
///   α/h · (−½)(2 − q)²          for q ∈ (1, 2]
///   0                             for q > 2
#[inline]
pub fn kernel_grad_w(r_vec: Vec3, h: f32) -> Vec3 {
    let r = r_vec.length();
    if r < 1e-10 {
        return Vec3::ZERO;
    }
    let q = r / h;
    let alpha = 3.0 / (2.0 * std::f32::consts::PI * h * h * h);
    let dw_dr = if q < 1.0 {
        alpha * (-2.0 * q + 1.5 * q * q) / h
    } else if q < 2.0 {
        let t = 2.0 - q;
        alpha * (-0.5 * t * t) / h
    } else {
        0.0
    };
    r_vec / r * dw_dr
}

// ─────────────────────────────────────────────────────────────────────────────
//  FLUID SYSTEM
// ─────────────────────────────────────────────────────────────────────────────

/// SPH fluid simulation.
///
/// All particles share the same mass `particle_mass`.
/// Density and pressure are recomputed each timestep from the SPH summations.
/// The equation of state is the Tait EOS:
///   p = B · ((ρ/ρ₀)^γ − 1),   B = ρ₀ c₀² / γ
/// Pressure is clamped to zero to avoid tensile instability.
pub struct FluidSystem {
    pub particles: Vec<FluidParticle>,

    // ── SPH parameters ──────────────────────────────────────────────────────
    /// Smoothing length h.  Compact support radius = 2h.
    pub smoothing_radius: f32,
    /// Particle mass m (kg).
    pub particle_mass: f32,
    /// Rest density ρ₀ (kg/m³).
    pub rest_density: f32,
    /// Speed of sound c₀ (m/s).  Set lower than physical for larger timesteps.
    pub sound_speed: f32,
    /// Tait EOS exponent γ (7 for water).
    pub gamma: f32,
    /// Monaghan artificial viscosity coefficient α.
    pub viscosity: f32,

    // ── World ────────────────────────────────────────────────────────────────
    pub gravity: Vec3,
}

impl FluidSystem {
    /// Create a new `FluidSystem` with water-like defaults.
    pub fn new() -> Self {
        Self {
            particles:        Vec::new(),
            smoothing_radius: 0.2,
            particle_mass:    0.02,
            rest_density:     1000.0,
            sound_speed:      20.0,  // weakly-compressible: c₀ << 1482 m/s
            gamma:            7.0,
            viscosity:        0.1,
            gravity:          Vec3::new(0.0, -9.81, 0.0),
        }
    }

    /// Add a particle at `position` with initial `velocity`.
    pub fn add_particle(&mut self, position: Vec3, velocity: Vec3) {
        self.particles.push(FluidParticle::new(position, velocity));
    }

    /// Tait EOS bulk modulus B = ρ₀ c₀² / γ.
    #[inline]
    fn pressure_coeff(&self) -> f32 {
        self.rest_density * self.sound_speed * self.sound_speed / self.gamma
    }

    /// Tait EOS pressure, clamped to zero (no tensile force).
    #[inline]
    fn tait_pressure(&self, density: f32) -> f32 {
        let b = self.pressure_coeff();
        (b * ((density / self.rest_density).powf(self.gamma) - 1.0)).max(0.0)
    }

    /// Advance the simulation by `dt` seconds.
    ///
    /// `boundary_sdf(p)` returns the signed distance to the solid boundary at
    /// point `p`; negative values indicate the particle is inside the solid.
    /// The method pushes overlapping particles out and reflects their velocity.
    pub fn step<F>(&mut self, dt: f32, boundary_sdf: F)
    where
        F: Fn(Vec3) -> f32,
    {
        let n = self.particles.len();
        if n == 0 {
            return;
        }

        let h  = self.smoothing_radius;
        let m  = self.particle_mass;
        let h2 = 2.0 * h; // compact support radius

        // ── 1. Build spatial hash ────────────────────────────────────────────
        let positions: Vec<Vec3> = self.particles.iter().map(|p| p.position).collect();
        let hash = SpatialHash::build(&positions, h2);

        // ── 2. Density + pressure ────────────────────────────────────────────
        for i in 0..n {
            let pi = positions[i];
            let neighbors = hash.query_radius(pi, h2, &positions);

            let mut rho = 0.0_f32;
            for &j in &neighbors {
                let r = (pi - positions[j as usize]).length();
                rho += m * kernel_w(r, h);
            }
            self.particles[i].density  = rho.max(1e-10);
            // Tait EOS — already clamped to ≥ 0 inside tait_pressure
            self.particles[i].pressure = self.tait_pressure(self.particles[i].density);
        }

        // Snapshot density, pressure, velocity for force evaluation
        let densities:  Vec<f32>  = self.particles.iter().map(|p| p.density).collect();
        let pressures:  Vec<f32>  = self.particles.iter().map(|p| p.pressure).collect();
        let velocities: Vec<Vec3> = self.particles.iter().map(|p| p.velocity).collect();

        // ── 3. Compute SPH accelerations ─────────────────────────────────────
        let mut accels: Vec<Vec3> = vec![self.gravity; n];

        for i in 0..n {
            let pi    = positions[i];
            let rho_i = densities[i];
            let p_i   = pressures[i];
            let v_i   = velocities[i];

            let neighbors = hash.query_radius(pi, h2, &positions);

            for &jj in &neighbors {
                let j = jj as usize;
                if j == i {
                    continue;
                }

                let r_vec = pi - positions[j]; // points from j → i
                let r     = r_vec.length();
                let grad  = kernel_grad_w(r_vec, h);

                let rho_j = densities[j];
                let p_j   = pressures[j];
                let v_j   = velocities[j];

                // ── Pressure force (symmetric form, Monaghan 1992) ──────────
                // a_pressure = −m_j (p_i/ρ_i² + p_j/ρ_j²) ∇W
                let pf = -m * (p_i / (rho_i * rho_i) + p_j / (rho_j * rho_j));
                accels[i] += grad * pf;

                // ── Monaghan artificial viscosity ───────────────────────────
                // Π_ij = (−α c_ij μ_ij) / ρ_ij   when v_ij·r_ij < 0
                // μ_ij = h (v_i−v_j)·(r_i−r_j) / (|r_ij|² + ε²h²)
                let v_dot_r = (v_i - v_j).dot(r_vec);
                if v_dot_r < 0.0 {
                    let rho_ij = 0.5 * (rho_i + rho_j);
                    let mu_ij  = h * v_dot_r / (r * r + 0.01 * h * h);
                    let pi_ij  = -self.viscosity * self.sound_speed * mu_ij / rho_ij;
                    accels[i] -= grad * (m * pi_ij);
                }
            }
        }

        // ── 4. Integrate (explicit Euler) + boundary ─────────────────────────
        for i in 0..n {
            self.particles[i].velocity += accels[i] * dt;
            let vel = self.particles[i].velocity;
            self.particles[i].position += vel * dt;

            // Solid boundary: sdf(p) < 0 → inside solid
            let d = boundary_sdf(self.particles[i].position);
            if d < 0.0 {
                // Outward surface normal via central finite differences
                let eps = 1e-3;
                let p   = self.particles[i].position;
                let nx  = boundary_sdf(p + Vec3::X * eps) - boundary_sdf(p - Vec3::X * eps);
                let ny  = boundary_sdf(p + Vec3::Y * eps) - boundary_sdf(p - Vec3::Y * eps);
                let nz  = boundary_sdf(p + Vec3::Z * eps) - boundary_sdf(p - Vec3::Z * eps);
                let normal = Vec3::new(nx, ny, nz).normalize_or_zero();

                // Push particle out of solid (d < 0, so −d > 0)
                self.particles[i].position -= normal * d;

                // Reflect inward velocity component (restitution ≈ 0.5)
                let vn = self.particles[i].velocity.dot(normal);
                if vn < 0.0 {
                    self.particles[i].velocity -= normal * vn * 1.5;
                }
            }
        }
    }

    /// Smooth-union metaball SDF for the particle cloud.
    ///
    /// Uses the same smooth-min formulation as the Python FluidSystem.
    /// Returns `f32::MAX` when there are no particles.
    pub fn metaball_sdf(&self, p: Vec3) -> f32 {
        if self.particles.is_empty() {
            return f32::MAX;
        }
        let r = self.smoothing_radius;
        let positions: Vec<Vec3> = self.particles.iter().map(|pt| pt.position).collect();
        let hash      = SpatialHash::build(&positions, r * 3.0);
        let neighbors = hash.query_radius(p, r * 3.0, &positions);
        if neighbors.is_empty() {
            return f32::MAX;
        }
        let k = r * 0.5; // smooth-union blend width
        let mut d = f32::MAX;
        for &i in &neighbors {
            let pd = (p - positions[i as usize]).length() - r;
            if k < 1e-6 {
                d = d.min(pd);
            } else {
                let h = (0.5 + 0.5 * (pd - d) / k).clamp(0.0, 1.0);
                d = d * h + pd * (1.0 - h) - k * h * (1.0 - h);
            }
        }
        d
    }
}

impl Default for FluidSystem {
    fn default() -> Self {
        Self::new()
    }
}

// ─────────────────────────────────────────────────────────────────────────────
//  TESTS
// ─────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    // ── Kernel ───────────────────────────────────────────────────────────────

    #[test]
    fn kernel_w_zero_at_compact_support() {
        assert_eq!(kernel_w(2.0, 1.0), 0.0);
        assert_eq!(kernel_w(3.0, 1.0), 0.0);
    }

    #[test]
    fn kernel_w_positive_inside_support() {
        assert!(kernel_w(0.0, 1.0) > 0.0);
        assert!(kernel_w(0.5, 1.0) > 0.0);
        assert!(kernel_w(1.5, 1.0) > 0.0);
    }

    #[test]
    fn kernel_w_monotone_decreasing() {
        let h = 1.0;
        let v0 = kernel_w(0.0, h);
        let v1 = kernel_w(0.5, h);
        let v2 = kernel_w(1.0, h);
        let v3 = kernel_w(1.5, h);
        assert!(v0 > v1, "W should decrease: v0={v0} v1={v1}");
        assert!(v1 > v2, "W should decrease: v1={v1} v2={v2}");
        assert!(v2 > v3, "W should decrease: v2={v2} v3={v3}");
    }

    #[test]
    fn kernel_grad_w_zero_beyond_support() {
        let g = kernel_grad_w(Vec3::new(3.0, 0.0, 0.0), 1.0);
        assert_eq!(g, Vec3::ZERO);
    }

    #[test]
    fn kernel_grad_w_nonzero_inside_support() {
        let g = kernel_grad_w(Vec3::new(0.5, 0.0, 0.0), 1.0);
        assert!(g.length() > 0.0, "gradient should be nonzero inside support");
    }

    #[test]
    fn kernel_grad_w_zero_at_origin() {
        // Gradient is undefined at r=0; function should return Vec3::ZERO safely
        let g = kernel_grad_w(Vec3::ZERO, 1.0);
        assert_eq!(g, Vec3::ZERO);
    }

    // ── FluidSystem ──────────────────────────────────────────────────────────

    #[test]
    fn single_particle_falls_under_gravity() {
        let mut fs = FluidSystem::new();
        fs.add_particle(Vec3::new(0.0, 5.0, 0.0), Vec3::ZERO);

        let y_start = fs.particles[0].position.y;
        for _ in 0..100 {
            fs.step(0.01, |_| 1.0); // boundary always outside
        }
        assert!(
            fs.particles[0].position.y < y_start,
            "particle should fall under gravity"
        );
    }

    /// Key test from the TODO: single particle drops from y=1, settles at y≈0
    /// within a 2-second simulation (400 steps × dt=0.005).
    #[test]
    fn single_particle_settles_at_floor_within_2s() {
        let mut fs = FluidSystem::new();
        fs.gravity = Vec3::new(0.0, -9.81, 0.0);
        fs.add_particle(Vec3::new(0.0, 1.0, 0.0), Vec3::ZERO);

        // Floor at y = 0: sdf(p) = p.y  (negative below floor = inside solid)
        let floor_sdf = |p: Vec3| p.y;

        for _ in 0..400 {
            fs.step(0.005, floor_sdf);
        }

        let y = fs.particles[0].position.y;
        assert!(y >= -0.02, "particle must not be stuck inside floor, y={y}");
        assert!(y <   0.5,  "particle should have settled near floor, y={y}");
    }

    #[test]
    fn particle_velocity_reflected_at_boundary() {
        let mut fs = FluidSystem::new();
        fs.gravity = Vec3::ZERO;
        // Particle moving downward toward floor
        fs.add_particle(Vec3::new(0.0, 0.05, 0.0), Vec3::new(0.0, -5.0, 0.0));

        let floor_sdf = |p: Vec3| p.y;
        fs.step(0.1, floor_sdf); // large step forces penetration

        assert!(
            fs.particles[0].velocity.y > 0.0,
            "y-velocity should be reflected upward after floor impact, vy={}",
            fs.particles[0].velocity.y
        );
    }

    #[test]
    fn particle_pushed_out_of_solid() {
        let mut fs = FluidSystem::new();
        fs.gravity = Vec3::ZERO;
        // Particle already inside the floor (y < 0)
        fs.add_particle(Vec3::new(0.0, -0.5, 0.0), Vec3::ZERO);

        let floor_sdf = |p: Vec3| p.y;
        fs.step(0.001, floor_sdf);

        // After one step, particle should be at or above y=0
        assert!(
            fs.particles[0].position.y >= -0.01,
            "particle should be pushed out of solid, y={}",
            fs.particles[0].position.y
        );
    }

    #[test]
    fn two_particles_pressure_repulsion() {
        // rest_density set below actual density of 2 close particles
        // → positive pressure → repulsion.
        //
        // With h=0.5, m=0.1, d=0.2:
        //   ρ ≈ m·W(0,h) + m·W(0.2,h) ≈ 0.255 + 0.206 ≈ 0.460
        // Setting rest_density = 0.45 ensures ρ > ρ₀ → pressure > 0.
        let mut fs = FluidSystem::new();
        fs.smoothing_radius = 0.5;
        fs.particle_mass    = 0.1;
        fs.rest_density     = 0.45;
        fs.gravity          = Vec3::ZERO;

        let pos_a = Vec3::new(-0.1, 0.0, 0.0);
        let pos_b = Vec3::new( 0.1, 0.0, 0.0);
        fs.add_particle(pos_a, Vec3::ZERO);
        fs.add_particle(pos_b, Vec3::ZERO);

        let d_before = (pos_b - pos_a).length();
        fs.step(0.001, |_| 1.0);
        let d_after = (fs.particles[1].position - fs.particles[0].position).length();

        assert!(
            d_after >= d_before - 1e-6,
            "over-compressed particles should repel: before={d_before:.6}, after={d_after:.6}"
        );
    }

    #[test]
    fn step_with_no_particles_is_noop() {
        let mut fs = FluidSystem::new();
        fs.step(0.01, |_| 1.0); // must not panic
    }

    #[test]
    fn metaball_sdf_inside_particle() {
        let mut fs = FluidSystem::new();
        fs.smoothing_radius = 0.5;
        fs.add_particle(Vec3::ZERO, Vec3::ZERO);

        let d = fs.metaball_sdf(Vec3::ZERO);
        assert!(d < 0.0, "centre of a particle should be inside the metaball: d={d}");
    }

    #[test]
    fn metaball_sdf_far_outside() {
        let mut fs = FluidSystem::new();
        fs.smoothing_radius = 0.1;
        fs.add_particle(Vec3::ZERO, Vec3::ZERO);

        let d = fs.metaball_sdf(Vec3::new(10.0, 0.0, 0.0));
        // Either returns a positive SDF or MAX (no neighbours found)
        assert!(d > 0.0 || d == f32::MAX, "should be outside or unreachable: d={d}");
    }

    #[test]
    fn metaball_sdf_empty_system_returns_max() {
        let fs = FluidSystem::new();
        assert_eq!(fs.metaball_sdf(Vec3::ZERO), f32::MAX);
    }

    #[test]
    fn isolated_particle_has_zero_pressure() {
        // A single particle has density m·W(0,h) < ρ₀ (no neighbours to add mass)
        // so Tait EOS gives negative pressure, clamped to zero.
        // With zero pressure, only gravity acts.
        let mut fs = FluidSystem::new();
        fs.gravity = Vec3::ZERO;
        let start = Vec3::new(1.0, 2.0, 3.0);
        fs.add_particle(start, Vec3::ZERO);
        fs.step(0.001, |_| 1.0);
        // No gravity, no pressure force → particle should not have moved
        let moved = (fs.particles[0].position - start).length();
        assert!(
            moved < 1e-5,
            "isolated particle with zero gravity should not move, moved={moved}"
        );
        assert!(
            fs.particles[0].pressure < 1e-6,
            "isolated particle should have zero pressure (clamped), got {}",
            fs.particles[0].pressure
        );
    }
}
