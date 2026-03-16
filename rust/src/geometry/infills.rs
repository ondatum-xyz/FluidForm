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

// ─────────────────────────────── TESTS ─────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;
    use std::f32::consts::PI;

    const EPS: f32 = 1e-4;

    fn approx(a: f32, b: f32) -> bool {
        (a - b).abs() < EPS
    }

    // ── Gyroid ───────────────────────────────────────────────────────────────

    #[test]
    fn gyroid_at_origin_is_on_zero_surface() {
        // gyroid_fn(0) = sin(0)cos(0)+... = 0; skeletal sdf = |0| - thickness
        let g = Gyroid::new(2.0 * PI, 0.3);
        assert!(approx(g.sdf(Vec3::ZERO), -0.3));
    }

    #[test]
    fn gyroid_skeletal_thickness_is_half_wall() {
        // At origin the gyroid function = 0, so we're at its zero-level surface.
        // skeletal sdf = |0| - t = -t (inside the shell)
        let thickness = 0.5;
        let g = Gyroid::new(2.0 * PI, thickness);
        assert!(approx(g.sdf(Vec3::ZERO), -thickness));
    }

    #[test]
    fn gyroid_sheet_at_origin_is_outside() {
        // Sheet mode: sdf = -|f| + t = t at f=0 (outside the sheet)
        let g = Gyroid::new(2.0 * PI, 0.3).sheet();
        assert!(approx(g.sdf(Vec3::ZERO), 0.3));
    }

    #[test]
    fn gyroid_known_surface_point() {
        // With period=2*PI, at (PI/2, 0, 0): f = sin(PI/2)*cos(0) + 0 + 0 = 1
        let g = Gyroid::new(2.0 * PI, 0.5);
        let p = Vec3::new(PI / 2.0, 0.0, 0.0);
        // skeletal: |1| - 0.5 = 0.5
        assert!(approx(g.sdf(p), 0.5));
    }

    #[test]
    fn gyroid_sheet_mode_inverts_sign() {
        let period = 2.0 * PI;
        let thickness = 0.3;
        let p = Vec3::new(PI / 2.0, 0.0, 0.0);
        let skeletal = Gyroid::new(period, thickness);
        let sheet = Gyroid::new(period, thickness).sheet();
        // skeletal and sheet should have opposite signs at the non-zero surface
        let sv = skeletal.sdf(p);
        let shv = sheet.sdf(p);
        assert!(approx(sv, -shv), "sv={sv}, shv={shv}");
    }

    #[test]
    fn gyroid_level_shift() {
        // Non-zero level shifts the surface
        let g_base = Gyroid::new(2.0 * PI, 0.0);
        let g_shifted = Gyroid::new(2.0 * PI, 0.0).level(0.5);
        let p = Vec3::new(PI / 2.0, 0.0, 0.0); // f=1 here
        // base: |1-0| = 1; shifted: |1-0.5| = 0.5
        assert!(approx(g_base.sdf(p), 1.0));
        assert!(approx(g_shifted.sdf(p), 0.5));
    }

    // ── SchwarzP ─────────────────────────────────────────────────────────────

    #[test]
    fn schwarzp_at_origin() {
        // schwarz_fn(0) = cos(0)+cos(0)+cos(0) = 3; skeletal: |3|-t
        let s = SchwarzP::new(2.0 * PI, 0.5);
        assert!(approx(s.sdf(Vec3::ZERO), 2.5));
    }

    #[test]
    fn schwarzp_on_zero_surface() {
        // cos(x)+cos(y)+cos(z)=0 somewhere; e.g. at (PI/2, PI/2, PI/2): f=0
        let s = SchwarzP::new(2.0 * PI, 0.5);
        let p = Vec3::new(PI / 2.0, PI / 2.0, PI / 2.0);
        assert!(approx(s.sdf(p), -0.5)); // |0| - 0.5 = -0.5 (inside shell)
    }

    #[test]
    fn schwarzp_sheet_at_zero_surface() {
        let s = SchwarzP::new(2.0 * PI, 0.5).sheet();
        let p = Vec3::new(PI / 2.0, PI / 2.0, PI / 2.0);
        assert!(approx(s.sdf(p), 0.5)); // -|0|+0.5 = 0.5
    }

    #[test]
    fn schwarzp_has_correct_period() {
        // SchwarzP is periodic; f(p) == f(p + period*axis)
        let period = 2.0;
        let s = SchwarzP::new(period, 0.1);
        let p = Vec3::new(0.3, 0.7, 1.1);
        let p_shifted = p + Vec3::new(period, 0.0, 0.0);
        assert!(approx(s.sdf(p), s.sdf(p_shifted)));
    }

    // ── SchwarzD ─────────────────────────────────────────────────────────────

    #[test]
    fn schwarzd_periodicity() {
        let period = 2.0;
        let s = SchwarzD::new(period, 0.1);
        let p = Vec3::new(0.5, 0.3, 0.9);
        let p_shifted = p + Vec3::new(period, 0.0, 0.0);
        assert!(approx(s.sdf(p), s.sdf(p_shifted)));
    }

    #[test]
    fn schwarzd_sheet_inverts_sign_at_nonzero() {
        let period = 2.0 * PI;
        let thickness = 0.1;
        // At (PI/2, PI/2, PI/2): schwarz_d_fn = sin*sin*sin + sin*cos*cos + cos*sin*cos + cos*cos*sin
        //   = 1*1*1 + 1*0*0 + 0*1*0 + 0*0*1 = 1
        let p = Vec3::new(PI / 2.0, PI / 2.0, PI / 2.0);
        let skeletal = SchwarzD::new(period, thickness);
        let sheet = SchwarzD::new(period, thickness).sheet();
        let sv = skeletal.sdf(p);
        let shv = sheet.sdf(p);
        assert!(approx(sv, -shv), "sv={sv}, shv={shv}");
    }

    #[test]
    fn schwarzd_at_known_surface_point() {
        // At (PI/2, PI/2, PI/2): f=1 as computed above
        let s = SchwarzD::new(2.0 * PI, 0.3);
        let p = Vec3::new(PI / 2.0, PI / 2.0, PI / 2.0);
        assert!(approx(s.sdf(p), 0.7)); // |1| - 0.3 = 0.7
    }

    // ── Lidinoid ─────────────────────────────────────────────────────────────

    #[test]
    fn lidinoid_returns_finite_value() {
        let l = Lidinoid::new(2.0 * PI, 0.1);
        let v = l.sdf(Vec3::new(0.5, 0.3, 0.7));
        assert!(v.is_finite());
    }

    #[test]
    fn lidinoid_periodicity() {
        let period = 2.0;
        let l = Lidinoid::new(period, 0.1);
        let p = Vec3::new(0.4, 0.6, 0.2);
        let p_shifted = p + Vec3::new(period, 0.0, 0.0);
        assert!(approx(l.sdf(p), l.sdf(p_shifted)));
    }

    #[test]
    fn lidinoid_sheet_vs_skeletal() {
        let period = 2.0 * PI;
        let p = Vec3::new(0.3, 0.7, 1.1);
        let sk = Lidinoid::new(period, 0.0).sdf(p);
        let sh = Lidinoid::new(period, 0.0).sheet().sdf(p);
        // With zero thickness: skeletal = |f|, sheet = -|f|; they sum to 0
        assert!(approx(sk + sh, 0.0));
    }

    // ── Neovius ──────────────────────────────────────────────────────────────

    #[test]
    fn neovius_at_origin() {
        // neovius_fn(0) = 3*3 + 4*1*1*1 = 9 + 4 = 13; skeletal: |13| - t
        let n = Neovius::new(2.0 * PI, 0.5);
        assert!(approx(n.sdf(Vec3::ZERO), 12.5));
    }

    #[test]
    fn neovius_periodicity() {
        let period = 3.0;
        let n = Neovius::new(period, 0.1);
        let p = Vec3::new(0.2, 0.8, 1.3);
        let p_shifted = p + Vec3::new(period, 0.0, 0.0);
        assert!(approx(n.sdf(p), n.sdf(p_shifted)));
    }

    #[test]
    fn neovius_sheet_inverts_skeletal() {
        let period = 2.0 * PI;
        let p = Vec3::new(1.0, 0.5, 0.3);
        let sk = Neovius::new(period, 0.0).sdf(p);
        let sh = Neovius::new(period, 0.0).sheet().sdf(p);
        assert!(approx(sk + sh, 0.0));
    }

    // ── GridLattice ──────────────────────────────────────────────────────────

    #[test]
    fn grid_lattice_at_strut_junction() {
        // cell_size=2, strut_radius=0.3; at (1,1,1): maps to q=(0,0,0); on all 3 axes
        let g = GridLattice::new(2.0, 0.3);
        assert!(approx(g.sdf(Vec3::splat(1.0)), -0.3));
    }

    #[test]
    fn grid_lattice_on_strut_surface() {
        // On the X-strut surface: q=(0.5, 0.3, 0) → dist-to-X-axis = sqrt(0.09)=0.3
        // World point: p=(1.5, 1.3, 1.0) → q=(0.5, 0.3, 0) with cell_size=2
        // min strut dist = 0.3 (to X-axis), sdf = 0.3 - 0.3 = 0
        let g = GridLattice::new(2.0, 0.3);
        let p = Vec3::new(1.5, 1.3, 1.0);
        assert!(approx(g.sdf(p), 0.0));
    }

    #[test]
    fn grid_lattice_far_from_struts_positive() {
        // Corner of a cell (far from struts)
        let g = GridLattice::new(2.0, 0.1);
        // At (0, 0, 0): q=(-1,-1,-1); distance to nearest axis = sqrt(2) ≈ 1.41; sdf > 0
        let v = g.sdf(Vec3::ZERO);
        assert!(v > 0.0, "expected positive far from struts, got {v}");
    }

    #[test]
    fn grid_lattice_diagonal_has_more_struts() {
        // Diagonal mode adds face diagonals; a diagonal point should be closer
        let ortho = GridLattice::new(2.0, 0.1);
        let diag = GridLattice::new(2.0, 0.1).diagonal();
        // At (0, 0, 0): diagonal struts may be closer
        let v_ortho = ortho.sdf(Vec3::ZERO);
        let v_diag = diag.sdf(Vec3::ZERO);
        // Diagonal mode can only be equal or closer
        assert!(v_diag <= v_ortho + EPS, "ortho={v_ortho}, diag={v_diag}");
    }

    #[test]
    fn grid_lattice_reinforced_even_denser() {
        let ortho = GridLattice::new(2.0, 0.1);
        let reinforced = GridLattice::new(2.0, 0.1).reinforced();
        let p = Vec3::ZERO;
        assert!(reinforced.sdf(p) <= ortho.sdf(p) + EPS);
    }

    // ── VariableDensityGyroid ────────────────────────────────────────────────

    #[test]
    fn variable_density_gyroid_min_thickness_at_zero_density() {
        let g = VariableDensityGyroid::new(2.0 * PI, 0.1, 0.5, |_| 0.0);
        // At origin: f=0; density=0; thickness=min=0.1; sdf=|0|-0.1=-0.1
        assert!(approx(g.sdf(Vec3::ZERO), -0.1));
    }

    #[test]
    fn variable_density_gyroid_max_thickness_at_full_density() {
        let g = VariableDensityGyroid::new(2.0 * PI, 0.1, 0.5, |_| 1.0);
        // At origin: thickness=max=0.5; sdf=-0.5
        assert!(approx(g.sdf(Vec3::ZERO), -0.5));
    }

    #[test]
    fn variable_density_gyroid_clamps_density() {
        // Density > 1.0 should clamp to 1.0
        let g_clamped = VariableDensityGyroid::new(2.0 * PI, 0.1, 0.5, |_| 2.0);
        let g_max = VariableDensityGyroid::new(2.0 * PI, 0.1, 0.5, |_| 1.0);
        assert!(approx(g_clamped.sdf(Vec3::ZERO), g_max.sdf(Vec3::ZERO)));
    }

    #[test]
    fn variable_density_gyroid_spatially_varying() {
        // Density callback is actually used: higher density → thicker → more negative SDF at origin
        let g_half = VariableDensityGyroid::new(2.0 * PI, 0.0, 1.0, |_| 0.5);
        // At origin: f=0, density=0.5, thickness=0.5, sdf = |0| - 0.5 = -0.5
        assert!(approx(g_half.sdf(Vec3::ZERO), -0.5));

        // A spatially-varying function: thin near origin, thick further out
        let g_var = VariableDensityGyroid::new(2.0 * PI, 0.1, 0.9, |p| {
            if p.x < 0.5 { 0.0 } else { 1.0 }
        });
        // At origin (x<0.5): density=0, thickness=min=0.1, sdf=-0.1
        assert!(approx(g_var.sdf(Vec3::ZERO), -0.1));
        // At (1,0,0) (x>=0.5): density=1, thickness=max=0.9; f=sin(1)≈0.841; sdf=0.841-0.9=-0.059
        let expected = (PI.sin() * 0.0_f32.cos() + 0.0_f32.sin() * 0.0_f32.cos() + 0.0_f32.sin() * PI.cos()).abs() - 0.9;
        // Compute expected value at x=1 programmatically to avoid hardcoding trig
        let f_at_x1 = {
            let q = Vec3::X * (2.0 * PI / (2.0 * PI));
            q.x.sin() * q.y.cos() + q.y.sin() * q.z.cos() + q.z.sin() * q.x.cos()
        };
        let expected_at_x1 = f_at_x1.abs() - 0.9;
        assert!(approx(g_var.sdf(Vec3::X), expected_at_x1), "expected {expected_at_x1}, got {}", g_var.sdf(Vec3::X));
        let _ = expected; // suppress unused warning
    }
}
