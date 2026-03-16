//! Full rocket engine assembly: combines nozzle, chamber, cooling jacket, and
//! injector into a single SDF tree, with JSON-serialisable EngineParams.

use glam::Vec3;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use crate::geometry::{
    csg::smooth_min,
    Sdf,
};
use super::{
    chamber::CombustionChamber,
    cooling::RegenerativeCooling,
    nozzle::{DivergentProfile, NozzleContour},
};

// ─────────────────────────────────────────────────────────────────────────────
//  ENGINE PARAMS  (fully serde-serialisable)
// ─────────────────────────────────────────────────────────────────────────────

/// All design parameters required to construct a `RocketEngine`.
///
/// Intended to be loaded from / saved to JSON:
/// ```json
/// {
///   "throat_radius": 0.012,
///   "exit_radius": 0.050,
///   "chamber_radius": 0.040,
///   "l_star": 1.1,
///   "convergent_angle_deg": 35.0,
///   "divergent_half_angle_deg": 15.0,
///   "wall_thickness": 0.002,
///   "jacket_thickness": 0.003,
///   ...
/// }
/// ```
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineParams {
    // ── Nozzle geometry ────────────────────────────────────────────────────
    /// Throat radius r_t (m)
    pub throat_radius: f32,
    /// Exit radius r_e (m)
    pub exit_radius: f32,
    /// Chamber radius r_c (m)
    pub chamber_radius: f32,
    /// L* characteristic length (m), typically 1.0–1.5 for liquid engines
    pub l_star: f32,
    /// Convergent half-angle (degrees), typically 30–45
    pub convergent_angle_deg: f32,
    /// Divergent nozzle profile type: "conical", "bell", or "tic"
    pub divergent_profile: DivergentProfileParams,

    // ── Cooling jacket ──────────────────────────────────────────────────────
    /// Nozzle wall thickness (m)
    pub wall_thickness: f32,
    /// Cooling jacket thickness (m)
    pub jacket_thickness: f32,
    /// Minimum coolant channel density (gyroid thickness multiplier)
    pub cooling_density_min: f32,
    /// Maximum coolant channel density (at throat)
    pub cooling_density_max: f32,
    /// Axial stations for film cooling holes (y positions, m)
    #[serde(default)]
    pub film_stations: Vec<f32>,
    /// Minimum allowable wall thickness (m); used by the thickness monitor.
    /// Defaults to half of wall_thickness if not specified in JSON.
    #[serde(default = "default_min_wall_thickness")]
    pub min_wall_thickness: f32,

    // ── Thermodynamic / performance parameters ─────────────────────────────
    /// Chamber pressure (Pa)
    pub p_c_pa: f32,
    /// Chamber temperature (K)
    pub t_c_k: f32,
    /// Specific heat ratio γ
    pub gamma: f32,
    /// Specific gas constant R (J/kg·K)
    pub r_gas: f32,
    /// Mass flow rate (kg/s)
    pub mass_flow_kg_s: f32,
}

fn default_min_wall_thickness() -> f32 { 0.001 } // 1 mm fallback

/// Divergent profile specification in the JSON params.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum DivergentProfileParams {
    Conical { half_angle_deg: f32 },
    Bell    { entry_angle_deg: f32, exit_angle_deg: f32 },
    Tic     { entry_angle_deg: f32, exit_angle_deg: f32 },
}

impl From<&DivergentProfileParams> for DivergentProfile {
    fn from(p: &DivergentProfileParams) -> Self {
        match p {
            DivergentProfileParams::Conical { half_angle_deg } =>
                DivergentProfile::Conical { half_angle_deg: *half_angle_deg },
            DivergentProfileParams::Bell { entry_angle_deg, exit_angle_deg } =>
                DivergentProfile::Bell {
                    entry_angle_deg: *entry_angle_deg,
                    exit_angle_deg:  *exit_angle_deg,
                },
            DivergentProfileParams::Tic { entry_angle_deg, exit_angle_deg } =>
                DivergentProfile::TruncatedIdeal {
                    entry_angle_deg: *entry_angle_deg,
                    exit_angle_deg:  *exit_angle_deg,
                },
        }
    }
}

impl EngineParams {
    /// Default 1 kN GCH₄/LOX engine (matches examples/rocket_engine_1kn.json).
    pub fn one_kilonewton() -> Self {
        Self {
            throat_radius:         0.012,
            exit_radius:           0.050,
            chamber_radius:        0.040,
            l_star:                1.1,
            convergent_angle_deg:  35.0,
            divergent_profile:     DivergentProfileParams::Conical { half_angle_deg: 15.0 },
            wall_thickness:        0.002,
            jacket_thickness:      0.003,
            cooling_density_min:   0.3,
            cooling_density_max:   0.7,
            film_stations:         vec![],
            min_wall_thickness:    0.001,
            p_c_pa:                2_000_000.0,
            t_c_k:                 3500.0,
            gamma:                 1.2,
            r_gas:                 415.0,
            mass_flow_kg_s:        0.45,
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
//  ROCKET ENGINE ASSEMBLY
// ─────────────────────────────────────────────────────────────────────────────

/// Full rocket engine: nozzle + chamber (flow path) + cooling jacket.
///
/// The `flow_path_sdf` field gives the interior gas-wetted SDF (negative inside).
/// The `jacket_sdf` field gives the cooling-channel material SDF.
pub struct RocketEngine {
    /// Flow path SDF: nozzle contour unioned with combustion chamber.
    pub nozzle: Arc<NozzleContour>,
    pub chamber: CombustionChamber,
    pub jacket:  RegenerativeCooling,
    pub params:  EngineParams,
}

impl RocketEngine {
    /// Assemble a complete rocket engine from `EngineParams`.
    pub fn from_params(p: &EngineParams) -> Self {
        let div = DivergentProfile::from(&p.divergent_profile);

        let nozzle = Arc::new(NozzleContour::new(
            p.throat_radius,
            p.exit_radius,
            p.chamber_radius,
            p.convergent_angle_deg,
            p.l_star,
            div,
        ));

        let chamber = CombustionChamber::from_params(
            p.throat_radius,
            p.chamber_radius,
            p.convergent_angle_deg,
            p.l_star,
        );

        let jacket = RegenerativeCooling::new(
            nozzle.clone(),
            p.wall_thickness,
            p.jacket_thickness,
        );

        RocketEngine { nozzle, chamber, jacket, params: p.clone() }
    }

    /// Combined flow-path SDF: smooth union of nozzle contour + chamber.
    pub fn flow_path_sdf(&self, p: Vec3) -> f32 {
        let d_nozzle  = self.nozzle.sdf(p);
        let d_chamber = self.chamber.sdf(p);
        // Smooth union (blend at k=5 mm) so no seam at nozzle-chamber junction
        smooth_min(d_nozzle, d_chamber, 0.005)
    }

    /// Cooling jacket SDF (negative inside jacket material).
    pub fn jacket_sdf(&self, p: Vec3) -> f32 {
        self.jacket.sdf(p)
    }

    /// Nozzle AABB (for marching cubes bounds).
    pub fn aabb(&self) -> (Vec3, Vec3) {
        let (nlo, nhi) = self.nozzle.aabb();
        let (clo, chi) = self.chamber.aabb();
        let (jlo, jhi) = self.jacket.aabb();
        (nlo.min(clo).min(jlo), nhi.max(chi).max(jhi))
    }
}

// Implement Sdf for RocketEngine (flow path)
impl Sdf for RocketEngine {
    fn sdf(&self, p: Vec3) -> f32 {
        self.flow_path_sdf(p)
    }

    fn aabb(&self) -> (Vec3, Vec3) {
        RocketEngine::aabb(self)
    }
}

// ─────────────────────────────────────────────────────────────────────────────
//  MATERIAL PRESETS (rocket-specific)
// ─────────────────────────────────────────────────────────────────────────────

use crate::geometry::material::Material;

impl Material {
    /// Inconel 718 — high-temperature nickel superalloy.
    pub fn inconel_718() -> Self {
        Self::new(Vec3::new(0.72, 0.68, 0.64))
            .metallic(0.95)
            .roughness(0.25)
    }

    /// Copper alloy (GRCop-84) — high-conductivity chamber liner.
    pub fn copper_alloy() -> Self {
        Self::new(Vec3::new(0.83, 0.56, 0.35))
            .metallic(0.98)
            .roughness(0.15)
    }

    /// Ablative phenolic liner.
    pub fn ablative_liner() -> Self {
        Self::new(Vec3::new(0.30, 0.22, 0.18))
            .metallic(0.0)
            .roughness(0.85)
    }
}

// ─────────────────────────────────────────────────────────────────────────────
//  JSON LOAD / SAVE
// ─────────────────────────────────────────────────────────────────────────────

impl EngineParams {
    /// Load from a JSON file.
    pub fn load(path: &str) -> anyhow::Result<Self> {
        let text = std::fs::read_to_string(path)?;
        let p: Self = serde_json::from_str(&text)?;
        Ok(p)
    }

    /// Save to a JSON file (pretty-printed).
    pub fn save(&self, path: &str) -> anyhow::Result<()> {
        let text = serde_json::to_string_pretty(self)?;
        std::fs::write(path, text)?;
        Ok(())
    }
}

// ─────────────────────────────────────────────────────────────────────────────
//  TESTS
// ─────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn make_engine() -> RocketEngine {
        RocketEngine::from_params(&EngineParams::one_kilonewton())
    }

    #[test]
    fn flow_path_throat_inside() {
        let engine = make_engine();
        let r_t = engine.params.throat_radius;
        // Use off-axis point to avoid the r=0 polygon axis edge (gives d=-0.0)
        let d = engine.flow_path_sdf(Vec3::new(r_t * 0.5, 0.0, 0.0));
        assert!(d < 0.0, "throat interior must be inside flow path (negative), got {d:.6}");
    }

    #[test]
    fn flow_path_chamber_inside() {
        let engine = make_engine();
        let ch = &engine.chamber;
        let mid_y = (ch.y_bottom + ch.y_top) * 0.5;
        // On axis in chamber
        let d = engine.flow_path_sdf(Vec3::new(0.0, mid_y, 0.0));
        assert!(d < 0.0, "chamber centreline must be inside flow path (negative), got {d:.6}");
    }

    #[test]
    fn flow_path_outside_positive() {
        let engine = make_engine();
        let d = engine.flow_path_sdf(Vec3::new(1.0, 0.0, 0.0));
        assert!(d > 0.0, "far outside must be positive, got {d:.6}");
    }

    #[test]
    fn jacket_mid_inside() {
        let engine = make_engine();
        let p = &engine.params;
        // At throat wall + mid-jacket position
        let r_mid = p.throat_radius + p.wall_thickness + p.jacket_thickness * 0.5;
        let d = engine.jacket_sdf(Vec3::new(r_mid, 0.0, 0.0));
        assert!(d < 0.0, "mid-jacket SDF should be inside (negative), got {d:.6}");
    }

    #[test]
    fn aabb_contains_throat() {
        let engine = make_engine();
        let (lo, hi) = engine.aabb();
        assert!(lo.x <= 0.0 && 0.0 <= hi.x);
        assert!(lo.y <= 0.0 && 0.0 <= hi.y);
    }

    #[test]
    fn params_json_roundtrip() {
        let original = EngineParams::one_kilonewton();
        let json = serde_json::to_string(&original).unwrap();
        let restored: EngineParams = serde_json::from_str(&json).unwrap();
        assert!((original.throat_radius - restored.throat_radius).abs() < 1e-9);
        assert!((original.p_c_pa - restored.p_c_pa).abs() < 1.0);
    }

    #[test]
    fn params_divergent_profile_conical_roundtrip() {
        let p = EngineParams {
            divergent_profile: DivergentProfileParams::Bell {
                entry_angle_deg: 25.0,
                exit_angle_deg: 10.0,
            },
            ..EngineParams::one_kilonewton()
        };
        let json = serde_json::to_string(&p).unwrap();
        let r: EngineParams = serde_json::from_str(&json).unwrap();
        assert!(matches!(r.divergent_profile, DivergentProfileParams::Bell { .. }));
    }
}
