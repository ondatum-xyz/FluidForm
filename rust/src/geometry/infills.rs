//! Triply Periodic Minimal Surfaces (TPMS) and lattice infill structures.
//!
//! Matches FluidForm's Infills.py with Gyroid, SchwarzP, SchwarzD, Lidinoid,
//! Neovius, and strut-based GridLattice.

use std::f32::consts::PI;
use glam::Vec3;
use super::Sdf;

// ──────────────────────────────────────────────────────────────────────────────
//  LATTICE MODE
// ──────────────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LatticeMode {
    /// Thickened struts / skeletal (SDF of the TPMS zero-surface)
    Skeletal,
    /// Solid volumes separated by the TPMS sheet
    Sheet,
}

// ──────────────────────────────────────────────────────────────────────────────
//  GYROID
// ──────────────────────────────────────────────────────────────────────────────

/// Gyroid TPMS: sin(x)cos(y) + sin(y)cos(z) + sin(z)cos(x) = level
pub struct Gyroid {
    /// Spatial period (scale of the unit cell)
    pub period: f32,
    /// Wall half-thickness for skeletal mode
    pub thickness: f32,
    pub mode: LatticeMode,
    /// Iso-level shift (0 = symmetric, non-zero = asymmetric)
    pub level: f32,
}

impl Gyroid {
    pub fn new(period: f32, thickness: f32) -> Self {
        Self {
            period,
            thickness,
            mode: LatticeMode::Skeletal,
            level: 0.0,
        }
    }

    pub fn sheet(mut self) -> Self {
        self.mode = LatticeMode::Sheet;
        self
    }

    pub fn level(mut self, l: f32) -> Self {
        self.level = l;
        self
    }

    fn gyroid_fn(&self, p: Vec3) -> f32 {
        let s = 2.0 * PI / self.period;
        let q = p * s;
        q.x.sin() * q.y.cos() + q.y.sin() * q.z.cos() + q.z.sin() * q.x.cos()
    }
}

impl Sdf for Gyroid {
    fn sdf(&self, p: Vec3) -> f32 {
        let f = self.gyroid_fn(p) - self.level;
        match self.mode {
            LatticeMode::Skeletal => f.abs() - self.thickness,
            LatticeMode::Sheet => -f.abs() + self.thickness,
        }
    }
}

// ──────────────────────────────────────────────────────────────────────────────
//  SCHWARZ P
// ──────────────────────────────────────────────────────────────────────────────

/// Schwarz P surface: cos(x) + cos(y) + cos(z) = level
pub struct SchwarzP {
    pub period: f32,
    pub thickness: f32,
    pub mode: LatticeMode,
    pub level: f32,
}

impl SchwarzP {
    pub fn new(period: f32, thickness: f32) -> Self {
        Self {
            period,
            thickness,
            mode: LatticeMode::Skeletal,
            level: 0.0,
        }
    }

    pub fn sheet(mut self) -> Self {
        self.mode = LatticeMode::Sheet;
        self
    }

    fn schwarz_fn(&self, p: Vec3) -> f32 {
        let s = 2.0 * PI / self.period;
        let q = p * s;
        q.x.cos() + q.y.cos() + q.z.cos()
    }
}

impl Sdf for SchwarzP {
    fn sdf(&self, p: Vec3) -> f32 {
        let f = self.schwarz_fn(p) - self.level;
        match self.mode {
            LatticeMode::Skeletal => f.abs() - self.thickness,
            LatticeMode::Sheet => -f.abs() + self.thickness,
        }
    }
}

// ──────────────────────────────────────────────────────────────────────────────
//  SCHWARZ D
// ──────────────────────────────────────────────────────────────────────────────

/// Schwarz D (Diamond) surface
pub struct SchwarzD {
    pub period: f32,
    pub thickness: f32,
    pub mode: LatticeMode,
}

impl SchwarzD {
    pub fn new(period: f32, thickness: f32) -> Self {
        Self {
            period,
            thickness,
            mode: LatticeMode::Skeletal,
        }
    }

    pub fn sheet(mut self) -> Self {
        self.mode = LatticeMode::Sheet;
        self
    }

    fn schwarz_d_fn(&self, p: Vec3) -> f32 {
        let s = 2.0 * PI / self.period;
        let q = p * s;
        // sin(x)sin(y)sin(z) + sin(x)cos(y)cos(z) + cos(x)sin(y)cos(z) + cos(x)cos(y)sin(z)
        q.x.sin() * q.y.sin() * q.z.sin()
            + q.x.sin() * q.y.cos() * q.z.cos()
            + q.x.cos() * q.y.sin() * q.z.cos()
            + q.x.cos() * q.y.cos() * q.z.sin()
    }
}

impl Sdf for SchwarzD {
    fn sdf(&self, p: Vec3) -> f32 {
        let f = self.schwarz_d_fn(p);
        match self.mode {
            LatticeMode::Skeletal => f.abs() - self.thickness,
            LatticeMode::Sheet => -f.abs() + self.thickness,
        }
    }
}

// ──────────────────────────────────────────────────────────────────────────────
//  LIDINOID
// ──────────────────────────────────────────────────────────────────────────────

/// Lidinoid TPMS (modified P-surface)
pub struct Lidinoid {
    pub period: f32,
    pub thickness: f32,
    pub mode: LatticeMode,
}

impl Lidinoid {
    pub fn new(period: f32, thickness: f32) -> Self {
        Self {
            period,
            thickness,
            mode: LatticeMode::Skeletal,
        }
    }

    pub fn sheet(mut self) -> Self {
        self.mode = LatticeMode::Sheet;
        self
    }

    fn lidinoid_fn(&self, p: Vec3) -> f32 {
        let s = 2.0 * PI / self.period;
        let q = p * s;
        // 0.5*(sin(2x)cos(y)sin(z) + sin(2y)cos(z)sin(x) + sin(2z)cos(x)sin(y))
        // - 0.5*(cos(2x)cos(2y) + cos(2y)cos(2z) + cos(2z)cos(2x)) + 0.15
        let a = 0.5
            * ((2.0 * q.x).sin() * q.y.cos() * q.z.sin()
                + (2.0 * q.y).sin() * q.z.cos() * q.x.sin()
                + (2.0 * q.z).sin() * q.x.cos() * q.y.sin());
        let b = 0.5
            * ((2.0 * q.x).cos() * (2.0 * q.y).cos()
                + (2.0 * q.y).cos() * (2.0 * q.z).cos()
                + (2.0 * q.z).cos() * (2.0 * q.x).cos());
        a - b + 0.15
    }
}

impl Sdf for Lidinoid {
    fn sdf(&self, p: Vec3) -> f32 {
        let f = self.lidinoid_fn(p);
        match self.mode {
            LatticeMode::Skeletal => f.abs() - self.thickness,
            LatticeMode::Sheet => -f.abs() + self.thickness,
        }
    }
}

// ──────────────────────────────────────────────────────────────────────────────
//  NEOVIUS
// ──────────────────────────────────────────────────────────────────────────────

/// Neovius surface: 3(cos(x)+cos(y)+cos(z)) + 4cos(x)cos(y)cos(z) = level
pub struct Neovius {
    pub period: f32,
    pub thickness: f32,
    pub mode: LatticeMode,
}

impl Neovius {
    pub fn new(period: f32, thickness: f32) -> Self {
        Self {
            period,
            thickness,
            mode: LatticeMode::Skeletal,
        }
    }

    pub fn sheet(mut self) -> Self {
        self.mode = LatticeMode::Sheet;
        self
    }

    fn neovius_fn(&self, p: Vec3) -> f32 {
        let s = 2.0 * PI / self.period;
        let q = p * s;
        3.0 * (q.x.cos() + q.y.cos() + q.z.cos()) + 4.0 * q.x.cos() * q.y.cos() * q.z.cos()
    }
}

impl Sdf for Neovius {
    fn sdf(&self, p: Vec3) -> f32 {
        let f = self.neovius_fn(p);
        match self.mode {
            LatticeMode::Skeletal => f.abs() - self.thickness,
            LatticeMode::Sheet => -f.abs() + self.thickness,
        }
    }
}

// ──────────────────────────────────────────────────────────────────────────────
//  GRID LATTICE  (strut-based)
// ──────────────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GridLatticeType {
    /// Only orthogonal struts
    Orthogonal,
    /// Orthogonal + face diagonals
    Diagonal,
    /// Orthogonal + body diagonals (BCC-like)
    Reinforced,
}

/// Strut-based grid lattice using analytical cylinder SDFs.
pub struct GridLattice {
    pub cell_size: f32,
    pub strut_radius: f32,
    pub lattice_type: GridLatticeType,
}

impl GridLattice {
    pub fn new(cell_size: f32, strut_radius: f32) -> Self {
        Self {
            cell_size,
            strut_radius,
            lattice_type: GridLatticeType::Orthogonal,
        }
    }

    pub fn diagonal(mut self) -> Self {
        self.lattice_type = GridLatticeType::Diagonal;
        self
    }

    pub fn reinforced(mut self) -> Self {
        self.lattice_type = GridLatticeType::Reinforced;
        self
    }

    /// SDF of an infinite line segment strut (cylinder of infinite length).
    fn line_sdf(p: Vec3, axis: Vec3) -> f32 {
        // Distance from p to the infinite line through origin along `axis`
        let t = p.dot(axis);
        let closest = axis * t;
        (p - closest).length()
    }

    fn grid_sdf(&self, p: Vec3) -> f32 {
        // Map p into a single cell by modulo
        let c = self.cell_size;
        let q = Vec3::new(
            p.x.rem_euclid(c) - c * 0.5,
            p.y.rem_euclid(c) - c * 0.5,
            p.z.rem_euclid(c) - c * 0.5,
        );

        // Orthogonal struts along X, Y, Z
        let dx = Self::line_sdf(q, Vec3::X);
        let dy = Self::line_sdf(q, Vec3::Y);
        let dz = Self::line_sdf(q, Vec3::Z);
        let mut d = dx.min(dy).min(dz) - self.strut_radius;

        if self.lattice_type == GridLatticeType::Diagonal
            || self.lattice_type == GridLatticeType::Reinforced
        {
            // Face-diagonal struts
            let diagonals = [
                Vec3::new(1.0, 1.0, 0.0).normalize(),
                Vec3::new(1.0, -1.0, 0.0).normalize(),
                Vec3::new(0.0, 1.0, 1.0).normalize(),
                Vec3::new(0.0, 1.0, -1.0).normalize(),
                Vec3::new(1.0, 0.0, 1.0).normalize(),
                Vec3::new(1.0, 0.0, -1.0).normalize(),
            ];
            for axis in &diagonals {
                d = d.min(Self::line_sdf(q, *axis) - self.strut_radius * 0.8);
            }
        }

        if self.lattice_type == GridLatticeType::Reinforced {
            // Body-diagonal struts
            let body_diags = [
                Vec3::new(1.0, 1.0, 1.0).normalize(),
                Vec3::new(1.0, 1.0, -1.0).normalize(),
                Vec3::new(1.0, -1.0, 1.0).normalize(),
                Vec3::new(-1.0, 1.0, 1.0).normalize(),
            ];
            for axis in &body_diags {
                d = d.min(Self::line_sdf(q, *axis) - self.strut_radius * 0.7);
            }
        }

        d
    }
}

impl Sdf for GridLattice {
    fn sdf(&self, p: Vec3) -> f32 {
        self.grid_sdf(p)
    }
}

// ──────────────────────────────────────────────────────────────────────────────
//  FIELD-DRIVEN LATTICE (variable density)
// ──────────────────────────────────────────────────────────────────────────────

/// Gyroid with spatially-varying thickness driven by a scalar field callback.
pub struct VariableDensityGyroid {
    pub period: f32,
    /// Minimum thickness
    pub min_thickness: f32,
    /// Maximum thickness
    pub max_thickness: f32,
    /// Returns a value in [0, 1] for a given world-space point
    pub density_fn: Box<dyn Fn(Vec3) -> f32 + Send + Sync>,
}

impl VariableDensityGyroid {
    pub fn new<F>(period: f32, min_t: f32, max_t: f32, density_fn: F) -> Self
    where
        F: Fn(Vec3) -> f32 + Send + Sync + 'static,
    {
        Self {
            period,
            min_thickness: min_t,
            max_thickness: max_t,
            density_fn: Box::new(density_fn),
        }
    }
}

impl Sdf for VariableDensityGyroid {
    fn sdf(&self, p: Vec3) -> f32 {
        let s = 2.0 * PI / self.period;
        let q = p * s;
        let f = q.x.sin() * q.y.cos() + q.y.sin() * q.z.cos() + q.z.sin() * q.x.cos();
        let density = (self.density_fn)(p).clamp(0.0, 1.0);
        let thickness =
            self.min_thickness + density * (self.max_thickness - self.min_thickness);
        f.abs() - thickness
    }
}
