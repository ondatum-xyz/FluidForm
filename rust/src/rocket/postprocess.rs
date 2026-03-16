//! OpenFOAM post-processing: parse solver output, compute engine performance.
//!
//! After the solver completes, OpenFOAM writes plain-text tables into
//! `postProcessing/`.  This module reads those files and computes:
//!
//! | Symbol  | Formula |
//! |---------|---------|
//! | thrust  | ṁ·Ue + (pe − p∞)·Ae  |
//! | Isp     | thrust / (ṁ·g₀)      |
//! | C_F     | thrust / (pc·At)     |
//! | c*      | pc·At / ṁ             |
//!
//! Heat flux `q_w(x)` is estimated from wall-adjacent temperature gradient data
//! written by the `wallHeatFlux` function object (if present).
//!
//! All results are written as [`EngineResults`] which serialises to JSON for
//! downstream use by the optimiser.

use std::path::Path;
use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

use super::engine::EngineParams;

// ─────────────────────────────────────────────────────────────────────────────
//  CONSTANTS
// ─────────────────────────────────────────────────────────────────────────────

const G0: f64 = 9.80665; // standard gravity, m/s²

// ─────────────────────────────────────────────────────────────────────────────
//  ENGINE RESULTS
// ─────────────────────────────────────────────────────────────────────────────

/// Full set of performance scalars produced by the post-processor.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineResults {
    // ── Thrust / efficiency ──────────────────────────────────────────────────
    /// Net thrust (N)
    pub thrust_n:    f64,
    /// Specific impulse (s)
    pub isp_s:       f64,
    /// Thrust coefficient C_F = F / (p_c · A_t)
    pub c_f:         f64,
    /// Characteristic velocity c* = p_c · A_t / ṁ  (m/s)
    pub c_star_m_s:  f64,

    // ── Exit plane ──────────────────────────────────────────────────────────
    /// Area-averaged exit pressure (Pa)
    pub p_exit_pa:   f64,
    /// Area-averaged exit velocity magnitude (m/s)
    pub u_exit_m_s:  f64,
    /// Area-averaged exit temperature (K)
    pub t_exit_k:    f64,
    /// Exit-plane Mach number (isentropic estimate)
    pub ma_exit:     f64,

    // ── Thermal ──────────────────────────────────────────────────────────────
    /// Peak wall temperature (K), 0.0 if heat-flux data unavailable
    pub t_wall_max_k: f64,
    /// Total wall heat load Q (W), 0.0 if unavailable
    pub q_total_w:    f64,
    /// Coolant temperature rise ΔT (K), 0.0 if unavailable
    pub dt_coolant_k: f64,

    // ── Convergence ──────────────────────────────────────────────────────────
    pub converged: bool,
}

impl EngineResults {
    /// Save to a JSON file (pretty-printed).
    pub fn save(&self, path: &str) -> Result<()> {
        let text = serde_json::to_string_pretty(self)?;
        std::fs::write(path, text)?;
        Ok(())
    }

    /// Load from a JSON file.
    pub fn load(path: &str) -> Result<Self> {
        let text = std::fs::read_to_string(path)?;
        Ok(serde_json::from_str(&text)?)
    }

    /// Print a formatted design summary table to stdout.
    pub fn print_summary(&self) {
        println!("┌─────────────────────────────────────────────┐");
        println!("│          FluidForm — Engine Results          │");
        println!("├─────────────────────────────────────────────┤");
        println!("│  Thrust          {:>10.1} N                │", self.thrust_n);
        println!("│  Isp             {:>10.2} s                │", self.isp_s);
        println!("│  C_F             {:>10.4}                  │", self.c_f);
        println!("│  c*              {:>10.1} m/s              │", self.c_star_m_s);
        println!("├─────────────────────────────────────────────┤");
        println!("│  Exit pressure   {:>10.0} Pa              │", self.p_exit_pa);
        println!("│  Exit velocity   {:>10.1} m/s              │", self.u_exit_m_s);
        println!("│  Exit temp       {:>10.1} K                │", self.t_exit_k);
        println!("│  Exit Mach       {:>10.3}                  │", self.ma_exit);
        println!("├─────────────────────────────────────────────┤");
        if self.t_wall_max_k > 0.0 {
            println!("│  T_wall_max      {:>10.1} K                │", self.t_wall_max_k);
            println!("│  Q_total         {:>10.1} W                │", self.q_total_w);
            println!("│  ΔT_coolant      {:>10.1} K                │", self.dt_coolant_k);
            println!("├─────────────────────────────────────────────┤");
        }
        println!("│  Converged       {:>10}                    │",
                 if self.converged { "yes" } else { "NO" });
        println!("└─────────────────────────────────────────────┘");
    }
}

// ─────────────────────────────────────────────────────────────────────────────
//  PATCH DATA  (parsed from postProcessing/ files)
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Default)]
struct PatchData {
    /// Area-averaged p (Pa)
    p:        f64,
    /// Area-averaged |U| (m/s)
    u_mag:    f64,
    /// Area-averaged T (K)
    t:        f64,
    /// Integrated mass flow rate (kg/s) from phi field
    m_dot:    f64,
    /// Patch face area (m²)
    area:     f64,
}

// ─────────────────────────────────────────────────────────────────────────────
//  PUBLIC API
// ─────────────────────────────────────────────────────────────────────────────

/// Parse OpenFOAM `postProcessing/` output and compute engine performance scalars.
///
/// `case_dir` — path to the OF case root directory.
/// `params`   — engine design parameters (used for At, pc, m_dot, γ, R).
/// `converged`— whether the solver reported convergence (from runner).
pub fn compute_results(
    case_dir: &Path,
    params: &EngineParams,
    converged: bool,
) -> Result<EngineResults> {
    let pp = case_dir.join("postProcessing");

    // ── Exit patch ───────────────────────────────────────────────────────────
    let exit = read_patch_data(&pp, "exitPatchData")
        .unwrap_or_else(|e| {
            log::warn!("Could not read exitPatchData: {e}. Using ideal estimates.");
            PatchData::default()
        });

    // ── Inlet mass flow rate ─────────────────────────────────────────────────
    let m_dot_meas = read_mass_flow(&pp, "flowRatePatch")
        .unwrap_or_else(|e| {
            log::warn!("Could not read flowRatePatch: {e}. Using design m_dot.");
            params.mass_flow_kg_s as f64
        });
    let m_dot = if m_dot_meas.abs() > 1e-9 { m_dot_meas.abs() } else { params.mass_flow_kg_s as f64 };

    // ── Derived geometry ─────────────────────────────────────────────────────
    let a_t  = std::f64::consts::PI * (params.throat_radius as f64).powi(2);
    let p_c  = params.p_c_pa as f64;
    let p_a  = 101_325.0_f64; // ambient

    // Use measured exit values or fall back to isentropic estimates
    let p_e = if exit.p > 0.0 { exit.p } else {
        isentropic_exit_pressure(p_c, params.gamma as f64, params.exit_radius as f64, params.throat_radius as f64)
    };
    let u_e = if exit.u_mag > 0.0 { exit.u_mag } else {
        isentropic_exit_velocity(p_c, params.t_c_k as f64, params.gamma as f64, params.r_gas as f64, p_e)
    };
    let t_e = if exit.t > 0.0 { exit.t } else {
        isentropic_exit_temp(params.t_c_k as f64, params.gamma as f64, p_c, p_e)
    };
    let a_e = if exit.area > 0.0 { exit.area } else {
        std::f64::consts::PI * (params.exit_radius as f64).powi(2)
    };

    // ── Performance ──────────────────────────────────────────────────────────
    let thrust   = m_dot * u_e + (p_e - p_a) * a_e;
    let isp      = thrust / (m_dot * G0);
    let c_f      = thrust / (p_c * a_t);
    let c_star   = p_c * a_t / m_dot;

    // Mach at exit (isentropic)
    let a_sound_e = ((params.gamma as f64) * (params.r_gas as f64) * t_e).sqrt();
    let ma_exit   = u_e / a_sound_e;

    // ── Wall heat flux (optional) ────────────────────────────────────────────
    let (t_wall_max, q_total, dt_coolant) = read_wall_heat(&pp, params).unwrap_or((0.0, 0.0, 0.0));

    Ok(EngineResults {
        thrust_n:    thrust,
        isp_s:       isp,
        c_f,
        c_star_m_s:  c_star,
        p_exit_pa:   p_e,
        u_exit_m_s:  u_e,
        t_exit_k:    t_e,
        ma_exit,
        t_wall_max_k: t_wall_max,
        q_total_w:    q_total,
        dt_coolant_k: dt_coolant,
        converged,
    })
}

// ─────────────────────────────────────────────────────────────────────────────
//  ISENTROPIC ESTIMATES  (used as fallbacks when OF data is unavailable)
// ─────────────────────────────────────────────────────────────────────────────

fn isentropic_exit_pressure(p_c: f64, gamma: f64, r_e: f64, r_t: f64) -> f64 {
    let area_ratio = (r_e / r_t).powi(2);
    // Isentropic p_e from Ma(area_ratio)
    let ma = isentropic_mach_f64(area_ratio, gamma, 50);
    p_c * (1.0 + (gamma - 1.0) / 2.0 * ma * ma).powf(-gamma / (gamma - 1.0))
}

fn isentropic_exit_velocity(p_c: f64, t_c: f64, gamma: f64, r_gas: f64, p_e: f64) -> f64 {
    // Ve = sqrt(2γ/(γ-1) · R · Tc · (1 - (pe/pc)^((γ-1)/γ)))
    let term = 1.0 - (p_e / p_c).powf((gamma - 1.0) / gamma);
    (2.0 * gamma / (gamma - 1.0) * r_gas * t_c * term).sqrt()
}

fn isentropic_exit_temp(t_c: f64, gamma: f64, p_c: f64, p_e: f64) -> f64 {
    t_c * (p_e / p_c).powf((gamma - 1.0) / gamma)
}

fn isentropic_mach_f64(area_ratio: f64, gamma: f64, max_iter: u32) -> f64 {
    let exp = (gamma + 1.0) / (2.0 * (gamma - 1.0));
    let k   = 2.0 / (gamma + 1.0);
    let mut ma = 2.0_f64;
    for _ in 0..max_iter {
        let a = (k * (1.0 + (gamma - 1.0) / 2.0 * ma * ma)).powf(exp) / ma;
        let f = a - area_ratio;
        let da = (k * (1.0 + (gamma - 1.0) / 2.0 * ma * ma)).powf(exp - 1.0)
                 * k * (gamma - 1.0) * ma * exp / ma
                 - a / ma;
        let step = f / da;
        ma -= step;
        if step.abs() < 1e-8 { break; }
    }
    ma.max(0.1)
}

// ─────────────────────────────────────────────────────────────────────────────
//  FILE PARSERS
// ─────────────────────────────────────────────────────────────────────────────

/// Read area-averaged patch data from `postProcessing/<name>/0/<name>.dat`.
///
/// OpenFOAM `surfaceFieldValue` writes tab-separated:
/// `Time  fieldName  value`
fn read_patch_data(pp: &Path, name: &str) -> Result<PatchData> {
    // Find the most recent time directory inside postProcessing/<name>/
    let base = pp.join(name);
    let time_dir = most_recent_time_dir(&base)?;
    let mut pd = PatchData::default();

    for field in &["p", "U", "T"] {
        let path = time_dir.join(format!("{}_{}.dat", name, field));
        // Try alternate naming (OpenFOAM varies by version)
        let alt  = time_dir.join(format!("{}.dat", field));
        let data = std::fs::read_to_string(&path)
            .or_else(|_| std::fs::read_to_string(&alt))
            .with_context(|| format!("patch data file not found: {:?}", path))?;

        if let Some(val) = last_numeric_column(&data) {
            match *field {
                "p" => pd.p     = val,
                "U" => pd.u_mag = val,
                "T" => pd.t     = val,
                _   => {}
            }
        }
    }
    Ok(pd)
}

/// Read integrated mass flow rate from `postProcessing/flowRatePatch/`.
fn read_mass_flow(pp: &Path, name: &str) -> Result<f64> {
    let base = pp.join(name);
    let time_dir = most_recent_time_dir(&base)?;
    let path = time_dir.join("phi.dat");
    let data = std::fs::read_to_string(&path)
        .with_context(|| format!("mass flow file not found: {:?}", path))?;
    last_numeric_column(&data)
        .context("no numeric value in mass flow file")
}

/// Read wall heat flux data (optional) and compute total Q and ΔT_coolant.
fn read_wall_heat(pp: &Path, params: &EngineParams) -> Result<(f64, f64, f64)> {
    let base = pp.join("wallHeatFlux");
    let time_dir = most_recent_time_dir(&base)?;
    let path = time_dir.join("wallHeatFlux_nozzleWall.dat");
    let data = std::fs::read_to_string(&path)?;

    // Parse (x, q_w) columns — integrate q_w over the nozzle wall area
    let mut q_total = 0.0_f64;
    let mut t_wall_max = 0.0_f64;
    let mut prev_x = 0.0_f64;
    let mut prev_q = 0.0_f64;
    let mut first = true;

    for line in data.lines() {
        let line = line.trim();
        if line.starts_with('#') || line.is_empty() { continue; }
        let cols: Vec<f64> = line.split_whitespace()
            .filter_map(|t| t.parse().ok())
            .collect();
        if cols.len() < 2 { continue; }
        let x = cols[0];
        let q = cols[1].abs();
        // Trapezoidal integration; assume unit azimuthal angle → multiply by 2πr later
        if !first {
            let dx  = (x - prev_x).abs();
            let r   = x; // assuming x is radial position in axisymmetric output
            let area_strip = 2.0 * std::f64::consts::PI * r * dx;
            q_total += 0.5 * (q + prev_q) * area_strip;
        }
        t_wall_max = t_wall_max.max(q);
        prev_x = x;
        prev_q = q;
        first = false;
    }

    // ΔT_coolant = Q_total / (m_dot_cool * Cp_cool)
    // Use water/methane Cp ≈ 3500 J/(kg·K) as rough coolant estimate
    let cp_cool = 3500.0_f64;
    let m_dot_cool = params.mass_flow_kg_s as f64 * 0.3; // 30% of propellant for cooling
    let dt = if m_dot_cool > 0.0 { q_total / (m_dot_cool * cp_cool) } else { 0.0 };

    Ok((t_wall_max, q_total, dt))
}

// ─────────────────────────────────────────────────────────────────────────────
//  HELPERS
// ─────────────────────────────────────────────────────────────────────────────

/// Find the subdirectory with the largest numeric name (most recent time step).
fn most_recent_time_dir(base: &Path) -> Result<std::path::PathBuf> {
    let mut best: Option<(f64, std::path::PathBuf)> = None;
    for entry in std::fs::read_dir(base)
        .with_context(|| format!("Cannot list {:?}", base))?
    {
        let entry = entry?;
        let name = entry.file_name();
        if let Ok(t) = name.to_string_lossy().parse::<f64>() {
            if best.as_ref().map(|(bt, _)| t > *bt).unwrap_or(true) {
                best = Some((t, entry.path()));
            }
        }
    }
    best.map(|(_, p)| p)
        .context("No time-step directories found in postProcessing subdirectory")
}

/// Return the last value on the last non-comment data line.
fn last_numeric_column(data: &str) -> Option<f64> {
    data.lines()
        .filter(|l| !l.trim().starts_with('#') && !l.trim().is_empty())
        .filter_map(|l| l.split_whitespace().last().and_then(|v| v.parse().ok()))
        .last()
}

// ─────────────────────────────────────────────────────────────────────────────
//  TESTS
// ─────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rocket::EngineParams;

    fn reference_params() -> EngineParams {
        EngineParams::one_kilonewton()
    }

    #[test]
    fn isentropic_exit_mach_supersonic() {
        let p = reference_params();
        let area_ratio = (p.exit_radius / p.throat_radius).powi(2) as f64;
        let ma = isentropic_mach_f64(area_ratio, p.gamma as f64, 50);
        assert!(ma > 1.0, "exit Mach should be supersonic, got {ma:.3}");
    }

    #[test]
    fn isentropic_exit_pressure_below_chamber() {
        let p = reference_params();
        let p_e = isentropic_exit_pressure(
            p.p_c_pa as f64, p.gamma as f64, p.exit_radius as f64, p.throat_radius as f64
        );
        assert!(p_e < p.p_c_pa as f64, "exit pressure {p_e} should be below p_c {}", p.p_c_pa);
        assert!(p_e > 0.0);
    }

    #[test]
    fn isentropic_exit_velocity_positive() {
        let p = reference_params();
        let p_e = isentropic_exit_pressure(
            p.p_c_pa as f64, p.gamma as f64, p.exit_radius as f64, p.throat_radius as f64
        );
        let v = isentropic_exit_velocity(
            p.p_c_pa as f64, p.t_c_k as f64, p.gamma as f64, p.r_gas as f64, p_e
        );
        assert!(v > 0.0 && v < 10_000.0, "exit velocity {v:.1} out of range");
    }

    #[test]
    fn thrust_formula_positive_for_reference_engine() {
        let p = reference_params();
        let a_t = std::f64::consts::PI * (p.throat_radius as f64).powi(2);
        let p_c = p.p_c_pa as f64;
        let p_e = isentropic_exit_pressure(p_c, p.gamma as f64, p.exit_radius as f64, p.throat_radius as f64);
        let v_e = isentropic_exit_velocity(p_c, p.t_c_k as f64, p.gamma as f64, p.r_gas as f64, p_e);
        let a_e = std::f64::consts::PI * (p.exit_radius as f64).powi(2);
        let m_dot = p.mass_flow_kg_s as f64;
        let thrust = m_dot * v_e + (p_e - 101_325.0) * a_e;
        assert!(thrust > 0.0, "thrust {thrust:.1} N must be positive");
        // 1 kN engine: rough check thrust is in the right ballpark
        assert!(thrust > 500.0 && thrust < 5000.0,
                "thrust {thrust:.1} N unexpectedly far from 1 kN design point");
    }

    #[test]
    fn isp_formula_reasonable_for_methane_lox() {
        let p = reference_params();
        let a_t = std::f64::consts::PI * (p.throat_radius as f64).powi(2);
        let p_c = p.p_c_pa as f64;
        let p_e = isentropic_exit_pressure(p_c, p.gamma as f64, p.exit_radius as f64, p.throat_radius as f64);
        let v_e = isentropic_exit_velocity(p_c, p.t_c_k as f64, p.gamma as f64, p.r_gas as f64, p_e);
        let a_e = std::f64::consts::PI * (p.exit_radius as f64).powi(2);
        let m_dot = p.mass_flow_kg_s as f64;
        let thrust = m_dot * v_e + (p_e - 101_325.0) * a_e;
        let isp = thrust / (m_dot * G0);
        // This engine is over-expanded at sea level (r_e/r_t ≈ 4.2, exit ≈ 5 kPa vs 101 kPa
        // ambient) so sea-level Isp is suppressed (~160 s) vs vacuum Isp (~340 s).
        // Just verify the value is physically meaningful: positive and < 600 s.
        assert!(isp > 50.0 && isp < 600.0, "Isp {isp:.1} s out of expected physical range");
    }

    #[test]
    fn last_numeric_column_works() {
        let data = "# comment\n100  200  300.5\n101  201  301.7\n";
        assert_eq!(last_numeric_column(data), Some(301.7));
    }

    #[test]
    fn engine_results_json_roundtrip() {
        let r = EngineResults {
            thrust_n: 1050.0, isp_s: 320.0, c_f: 1.5, c_star_m_s: 1800.0,
            p_exit_pa: 12_000.0, u_exit_m_s: 2200.0, t_exit_k: 900.0, ma_exit: 3.2,
            t_wall_max_k: 1100.0, q_total_w: 25_000.0, dt_coolant_k: 40.0,
            converged: true,
        };
        let json = serde_json::to_string(&r).unwrap();
        let back: EngineResults = serde_json::from_str(&json).unwrap();
        assert!((back.thrust_n - r.thrust_n).abs() < 0.01);
        assert_eq!(back.converged, true);
    }
}
