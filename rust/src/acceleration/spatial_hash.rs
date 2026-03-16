//! Spatial hash grid for O(1) neighbor queries.
//!
//! Mirrors FluidForm's SpatialHash.py and Field.py implementations.
//! Used for particle fluid simulation and point cloud acceleration.

use glam::Vec3;

/// Spatial hash grid. Supports insertion then neighbor queries.
pub struct SpatialHash {
    pub cell_size: f32,
    inv_cell_size: f32,
    /// (cell_key → list of particle indices) stored as sorted cells
    cells: Vec<Vec<u32>>,
    /// Grid dimensions
    grid_dim: [i32; 3],
    /// Grid origin (min corner)
    origin: Vec3,
}

impl SpatialHash {
    /// Build from a set of positions.
    ///
    /// `cell_size`: size of each hash cell (typically particle interaction radius).
    pub fn build(positions: &[Vec3], cell_size: f32) -> Self {
        if positions.is_empty() {
            return Self {
                cell_size,
                inv_cell_size: 1.0 / cell_size,
                cells: vec![],
                grid_dim: [0; 3],
                origin: Vec3::ZERO,
            };
        }

        let min = positions.iter().fold(Vec3::splat(f32::MAX), |a, &b| a.min(b));
        let max = positions.iter().fold(Vec3::splat(f32::MIN_POSITIVE), |a, &b| a.max(b));

        let inv = 1.0 / cell_size;
        let dim = [
            ((max.x - min.x) * inv).ceil() as i32 + 2,
            ((max.y - min.y) * inv).ceil() as i32 + 2,
            ((max.z - min.z) * inv).ceil() as i32 + 2,
        ];

        let n_cells = (dim[0] * dim[1] * dim[2]) as usize;
        let mut cells: Vec<Vec<u32>> = vec![vec![]; n_cells];

        for (idx, &pos) in positions.iter().enumerate() {
            let ci = Self::world_to_cell_with(pos, min, inv, dim);
            if let Some(flat) = Self::flat_index(ci, dim) {
                cells[flat].push(idx as u32);
            }
        }

        Self {
            cell_size,
            inv_cell_size: inv,
            cells,
            grid_dim: dim,
            origin: min,
        }
    }

    fn world_to_cell_with(p: Vec3, origin: Vec3, inv: f32, _dim: [i32; 3]) -> [i32; 3] {
        [
            ((p.x - origin.x) * inv).floor() as i32 + 1,
            ((p.y - origin.y) * inv).floor() as i32 + 1,
            ((p.z - origin.z) * inv).floor() as i32 + 1,
        ]
    }

    fn flat_index(ci: [i32; 3], dim: [i32; 3]) -> Option<usize> {
        if ci[0] < 0 || ci[1] < 0 || ci[2] < 0
            || ci[0] >= dim[0] || ci[1] >= dim[1] || ci[2] >= dim[2]
        {
            return None;
        }
        Some((ci[0] * dim[1] * dim[2] + ci[1] * dim[2] + ci[2]) as usize)
    }

    fn world_to_cell(&self, p: Vec3) -> [i32; 3] {
        Self::world_to_cell_with(p, self.origin, self.inv_cell_size, self.grid_dim)
    }

    /// Return indices of all particles within `radius` of `query_point`.
    pub fn query_radius(&self, query_point: Vec3, radius: f32, positions: &[Vec3]) -> Vec<u32> {
        let ci = self.world_to_cell(query_point);
        let span = (radius * self.inv_cell_size).ceil() as i32;
        let r2 = radius * radius;
        let mut result = Vec::new();

        for dx in -span..=span {
            for dy in -span..=span {
                for dz in -span..=span {
                    let nc = [ci[0] + dx, ci[1] + dy, ci[2] + dz];
                    if let Some(flat) = Self::flat_index(nc, self.grid_dim) {
                        if flat < self.cells.len() {
                            for &pidx in &self.cells[flat] {
                                let d2 = (positions[pidx as usize] - query_point).length_squared();
                                if d2 <= r2 {
                                    result.push(pidx);
                                }
                            }
                        }
                    }
                }
            }
        }
        result
    }

    /// Return k nearest particle indices (brute-force within candidate cells).
    pub fn query_knn(&self, query_point: Vec3, k: usize, positions: &[Vec3]) -> Vec<u32> {
        // Search with expanding radius
        let mut radius = self.cell_size;
        let mut attempts = 0;
        loop {
            let candidates = self.query_radius(query_point, radius, positions);
            if candidates.len() >= k || attempts > 8 {
                let mut with_dist: Vec<(f32, u32)> = candidates
                    .iter()
                    .map(|&i| ((positions[i as usize] - query_point).length_squared(), i))
                    .collect();
                with_dist.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
                return with_dist.iter().take(k).map(|&(_, i)| i).collect();
            }
            radius *= 2.0;
            attempts += 1;
        }
    }
}

// ──────────────────────────────────────────────────────────────────────────────
//  PARTICLE FLUID SYSTEM
// ──────────────────────────────────────────────────────────────────────────────

/// Simple particle-based fluid simulation matching FluidSystem.py.
pub struct FluidSystem {
    pub positions: Vec<Vec3>,
    pub velocities: Vec<Vec3>,
    pub colors: Vec<[f32; 3]>,

    // Physics
    pub gravity: Vec3,
    pub restitution: f32,
    pub friction: f32,
    pub particle_radius: f32,

    // Bounds
    pub bounds_min: Vec3,
    pub bounds_max: Vec3,
}

impl FluidSystem {
    pub fn new(capacity: usize) -> Self {
        Self {
            positions: Vec::with_capacity(capacity),
            velocities: Vec::with_capacity(capacity),
            colors: Vec::with_capacity(capacity),
            gravity: Vec3::new(0.0, -9.8, 0.0),
            restitution: 0.3,
            friction: 0.9,
            particle_radius: 0.15,
            bounds_min: Vec3::new(-5.0, -5.0, -5.0),
            bounds_max: Vec3::new(5.0, 5.0, 5.0),
        }
    }

    pub fn spawn(&mut self, pos: Vec3, vel: Vec3, color: [f32; 3]) {
        self.positions.push(pos);
        self.velocities.push(vel);
        self.colors.push(color);
    }

    /// Advance simulation by `dt` seconds.
    /// `obstacle_sdf`: a callable that returns the signed distance to scene geometry.
    pub fn step<F>(&mut self, dt: f32, obstacle_sdf: F)
    where
        F: Fn(Vec3) -> f32,
    {
        let n = self.positions.len();
        for i in 0..n {
            // Gravity integration
            self.velocities[i] += self.gravity * dt;
            self.positions[i] += self.velocities[i] * dt;

            // Bounds containment (X, Y, Z separately to avoid multiple borrow issues)
            macro_rules! clamp_axis {
                ($pos:expr, $vel:expr, $lo:expr, $hi:expr) => {
                    if $pos < $lo {
                        $pos = $lo;
                        $vel = $vel.abs() * self.restitution;
                    } else if $pos > $hi {
                        $pos = $hi;
                        $vel = -$vel.abs() * self.restitution;
                    }
                };
            }
            clamp_axis!(self.positions[i].x, self.velocities[i].x, self.bounds_min.x, self.bounds_max.x);
            clamp_axis!(self.positions[i].y, self.velocities[i].y, self.bounds_min.y, self.bounds_max.y);
            clamp_axis!(self.positions[i].z, self.velocities[i].z, self.bounds_min.z, self.bounds_max.z);

            // Obstacle SDF collision
            let d = obstacle_sdf(self.positions[i]);
            if d < self.particle_radius {
                // Estimate surface normal via finite differences
                let eps = 1e-3;
                let p = self.positions[i];
                let nx = obstacle_sdf(p + Vec3::X * eps) - obstacle_sdf(p - Vec3::X * eps);
                let ny = obstacle_sdf(p + Vec3::Y * eps) - obstacle_sdf(p - Vec3::Y * eps);
                let nz = obstacle_sdf(p + Vec3::Z * eps) - obstacle_sdf(p - Vec3::Z * eps);
                let normal = Vec3::new(nx, ny, nz).normalize_or_zero();

                // Push out of obstacle
                self.positions[i] += normal * (self.particle_radius - d);

                // Reflect velocity
                let vn = self.velocities[i].dot(normal);
                if vn < 0.0 {
                    self.velocities[i] -= normal * vn * (1.0 + self.restitution);
                    // Apply friction to tangential component
                    let vt = self.velocities[i] - normal * self.velocities[i].dot(normal);
                    self.velocities[i] = normal * self.velocities[i].dot(normal) + vt * self.friction;
                }
            }
        }
    }

    /// Compute metaball SDF for particle cloud.
    /// Returns signed distance using smooth union of particle spheres.
    pub fn metaball_sdf(&self, p: Vec3, hash: &SpatialHash, k: f32) -> f32 {
        let search_r = self.particle_radius * 3.0;
        let neighbors = hash.query_radius(p, search_r, &self.positions);

        if neighbors.is_empty() {
            return f32::MAX;
        }

        let mut d = f32::MAX;
        for &i in &neighbors {
            let particle_d = (p - self.positions[i as usize]).length() - self.particle_radius;
            // Smooth min
            if k < 1e-6 {
                d = d.min(particle_d);
            } else {
                let h = (0.5 + 0.5 * (particle_d - d) / k).clamp(0.0, 1.0);
                d = d * h + particle_d * (1.0 - h) - k * h * (1.0 - h);
            }
        }
        d
    }
}
