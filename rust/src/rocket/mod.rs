//! Parametric rocket engine geometry — Phase 1.
//!
//! This module provides:
//! - `nozzle`  — NozzleContour SDF (surface of revolution)
//! - `chamber` — CombustionChamber + InjectorPlate SDFs
//! - `cooling` — RegenerativeCooling jacket, manifolds, film holes
//! - `engine`  — RocketEngine assembly + EngineParams (JSON serde)
//!
//! Entry point for the CLI: `run_design(params_path)` loads EngineParams from
//! JSON, builds the engine, exports STL of the flow path, and prints geometry
//! validation results.

pub mod chamber;
pub mod cooling;
pub mod engine;
pub mod nozzle;
pub mod openfoam_case;
pub mod postprocess;
pub mod runner;

pub use engine::{EngineParams, RocketEngine};

use anyhow::{Context, Result};
use glam::Vec3;

use crate::{
    export::{
        marching_cubes::{extract, McParams},
        mesh_stats::compute_stats,
        stl::write_stl_file,
    },
    geometry::Sdf,
};

// ─────────────────────────────────────────────────────────────────────────────
//  CLI ENTRY POINT
// ─────────────────────────────────────────────────────────────────────────────

/// Build, validate, and export an engine described by `params_path` JSON.
///
/// Exports:
///   `fluid_domain.stl`  — interior flow path (negated SDF)
///   `solid_wall.stl`    — structural solid (SDF between 0 and t_wall)
pub fn run_design(params_path: &str) -> Result<()> {
    let params = EngineParams::load(params_path)
        .with_context(|| format!("Failed to load engine params from '{params_path}'"))?;

    log::info!("Loaded engine params from '{params_path}'");
    log::info!("  r_t = {:.1} mm, r_e = {:.1} mm, r_c = {:.1} mm",
        params.throat_radius * 1e3,
        params.exit_radius   * 1e3,
        params.chamber_radius * 1e3,
    );
    log::info!("  L* = {:.2} m, p_c = {:.0} kPa, ṁ = {:.3} kg/s",
        params.l_star,
        params.p_c_pa / 1000.0,
        params.mass_flow_kg_s,
    );

    let engine = RocketEngine::from_params(&params);

    // ── Marching cubes export ────────────────────────────────────────────────
    let (bb_min, bb_max) = engine.aabb();
    let mc_params = McParams::from_aabb(bb_min, bb_max, 64, 0.005);

    // 1. Flow path (negate SDF so marching cubes extracts the interior solid)
    log::info!("Extracting fluid domain (flow-path interior) at 64³...");
    let fluid_mc = extract(|p| -engine.flow_path_sdf(p), &mc_params);
    let fluid_stats = compute_stats(&fluid_mc);
    log::info!(
        "  fluid_domain: {} verts, {} tris, watertight={}, vol={:.6} m³",
        fluid_mc.vertex_count(),
        fluid_mc.triangle_count(),
        fluid_stats.is_watertight,
        fluid_stats.volume,
    );
    write_stl_file(std::path::Path::new("fluid_domain.stl"), &fluid_mc)
        .context("Failed to write fluid_domain.stl")?;
    log::info!("  → fluid_domain.stl");

    // 2. Solid wall (nozzle SDF between 0 and t_wall)
    log::info!("Extracting solid wall at 64³...");
    let t_wall = params.wall_thickness;
    let solid_mc = extract(
        |p| {
            let d = engine.flow_path_sdf(p);
            // Solid is in 0 < d < t_wall → SDF of that band
            (d - t_wall * 0.5).abs() - t_wall * 0.5
        },
        &mc_params,
    );
    let solid_stats = compute_stats(&solid_mc);
    log::info!(
        "  solid_wall: {} verts, {} tris, watertight={}, vol={:.6} m³",
        solid_mc.vertex_count(),
        solid_mc.triangle_count(),
        solid_stats.is_watertight,
        solid_stats.volume,
    );
    write_stl_file(std::path::Path::new("solid_wall.stl"), &solid_mc)
        .context("Failed to write solid_wall.stl")?;
    log::info!("  → solid_wall.stl");

    // ── Geometry validation ──────────────────────────────────────────────────
    validate_geometry(&engine, &params)?;

    log::info!("Design complete.");
    Ok(())
}

// ─────────────────────────────────────────────────────────────────────────────
//  GEOMETRY VALIDATION
// ─────────────────────────────────────────────────────────────────────────────

fn validate_geometry(engine: &RocketEngine, params: &EngineParams) -> Result<()> {
    use std::f32::consts::PI;

    log::info!("─── Geometry validation ───────────────────────────────────────");

    // 1. Throat area check (integrate radial rays at y=0)
    let n_rays = 360_usize;
    let mut r_sum = 0.0_f32;
    for i in 0..n_rays {
        let angle = 2.0 * PI * (i as f32) / (n_rays as f32);
        // Binary search for zero crossing of nozzle SDF at y=0
        let r_crossing = find_zero_crossing(|r| {
            engine.nozzle.sdf(Vec3::new(r * angle.cos(), 0.0, r * angle.sin()))
        }, 0.0, params.exit_radius * 2.0, 1e-5);
        r_sum += r_crossing;
    }
    let r_avg = r_sum / (n_rays as f32);
    let area_meas = PI * r_avg * r_avg;
    let area_expected = PI * params.throat_radius * params.throat_radius;
    let area_error = ((area_meas - area_expected) / area_expected).abs();

    log::info!(
        "  Throat area: measured {:.6} m², expected {:.6} m², error {:.2}%",
        area_meas, area_expected, area_error * 100.0
    );

    if area_error > 0.01 {
        log::warn!("  ⚠  Throat area error > 1%: check r_t and convergent angle");
    } else {
        log::info!("  ✓  Throat area within 1%");
    }

    // 2. Wall thickness sanity at throat
    let r_wall = find_zero_crossing(
        |r| engine.nozzle.sdf(Vec3::new(r, 0.0, 0.0)),
        0.0, params.exit_radius * 2.0, 1e-6,
    );
    let t_measured = r_wall - params.throat_radius;
    log::info!(
        "  Throat inner wall r: {:.4} m (expected {:.4} m, delta {:.6} m)",
        r_wall, params.throat_radius, t_measured
    );
    if t_measured.abs() > 5e-4 {
        log::warn!("  ⚠  Throat inner wall offset > 0.5 mm");
    } else {
        log::info!("  ✓  Throat inner wall position OK");
    }

    // 2b. Wall thickness monitor — sample N axial stations, find inner/outer wall radii
    wall_thickness_monitor(engine, params);

    // 3. Flow-path connectivity: seed at inlet, check reaches exit
    let ch = &engine.chamber;
    let inlet_point = Vec3::new(0.0, ch.y_bottom * 0.9, 0.0);
    let exit_r = params.exit_radius * 0.5;
    let exit_y = {
        // Estimate exit y from divergent conical length
        use crate::rocket::nozzle::DivergentProfile;
        match engine.params.divergent_profile {
            crate::rocket::engine::DivergentProfileParams::Conical { half_angle_deg } => {
                (params.exit_radius - params.throat_radius) / half_angle_deg.to_radians().tan()
            }
            crate::rocket::engine::DivergentProfileParams::Bell { entry_angle_deg, exit_angle_deg } |
            crate::rocket::engine::DivergentProfileParams::Tic  { entry_angle_deg, exit_angle_deg } => {
                2.0 * (params.exit_radius - params.throat_radius)
                    / (entry_angle_deg.to_radians().tan() + exit_angle_deg.to_radians().tan())
            }
        }
    };
    let exit_point = Vec3::new(exit_r, exit_y * 0.95, 0.0);

    let inlet_d = engine.flow_path_sdf(inlet_point);
    let exit_d  = engine.flow_path_sdf(exit_point);

    if inlet_d < 0.0 && exit_d < 0.0 {
        log::info!("  ✓  Flow-path connectivity: inlet and exit centrelines are inside");
    } else {
        log::warn!(
            "  ⚠  Flow-path connectivity issue: inlet_d={inlet_d:.4}, exit_d={exit_d:.4}"
        );
    }

    log::info!("──────────────────────────────────────────────────────────────");
    Ok(())
}

// ─────────────────────────────────────────────────────────────────────────────
//  WALL THICKNESS MONITOR
// ─────────────────────────────────────────────────────────────────────────────

/// For each of N axial stations along the nozzle + chamber, locate the inner and
/// outer wall radii via binary-search zero-crossings of `flow_path_sdf`.  Flag any
/// station where the measured thickness is below `params.min_wall_thickness`.
///
/// Uses the +X radial direction only (symmetric geometry); for asymmetric designs
/// sample multiple azimuths and take the minimum.
fn wall_thickness_monitor(engine: &RocketEngine, params: &EngineParams) {
    let n_stations = 20_usize;

    // Axial range: from chamber bottom to nozzle exit
    let ch = &engine.chamber;
    let y_lo = ch.y_bottom;
    let y_hi = {
        // Estimate exit y from nozzle AABB
        let (_, hi) = engine.nozzle.aabb();
        hi.y
    };
    let step = (y_hi - y_lo) / (n_stations as f32 + 1.0);

    let mut any_thin = false;
    log::info!("  Wall thickness monitor ({n_stations} axial stations, min={:.2} mm):",
               params.min_wall_thickness * 1e3);

    for i in 1..=n_stations {
        let y = y_lo + step * (i as f32);

        // Inner wall: first zero crossing of flow_path_sdf going outward from axis
        let r_inner = find_zero_crossing(
            |r| engine.flow_path_sdf(Vec3::new(r, y, 0.0)),
            0.0,
            params.exit_radius * 3.0,
            1e-6,
        );

        // Outer wall: first zero crossing of (sdf - t_wall) going outward from inner
        // i.e., where sdf = 0 on the exterior surface of the nozzle wall
        let r_outer = find_zero_crossing(
            |r| {
                let d = engine.flow_path_sdf(Vec3::new(r, y, 0.0));
                // We want where d first goes positive again after being negative
                // Proxy: nozzle outer surface is where nozzle SDF crosses 0 from outside
                engine.nozzle.sdf(Vec3::new(r, y, 0.0))
            },
            r_inner + 1e-5,
            params.exit_radius * 3.0,
            1e-6,
        );

        let t_meas = (r_outer - r_inner).abs();
        let flag = if t_meas < params.min_wall_thickness && r_inner > 1e-6 {
            any_thin = true;
            " ⚠  THIN"
        } else {
            ""
        };

        log::debug!(
            "    y={:.1} mm  r_in={:.2} mm  r_out={:.2} mm  t={:.3} mm{}",
            y * 1e3, r_inner * 1e3, r_outer * 1e3, t_meas * 1e3, flag
        );
    }

    if any_thin {
        log::warn!("  ⚠  Wall thickness monitor: one or more stations below {:.2} mm minimum",
                   params.min_wall_thickness * 1e3);
    } else {
        log::info!("  ✓  All axial stations above minimum wall thickness");
    }
}

/// Binary search for the zero crossing of f(x) in [lo, hi].
fn find_zero_crossing<F: Fn(f32) -> f32>(f: F, lo: f32, hi: f32, tol: f32) -> f32 {
    let mut a = lo;
    let mut b = hi;
    let fa = f(a);
    // If no sign change, return lo
    if fa * f(b) > 0.0 {
        return lo;
    }
    for _ in 0..64 {
        let mid = (a + b) * 0.5;
        if b - a < tol {
            return mid;
        }
        if f(a) * f(mid) <= 0.0 {
            b = mid;
        } else {
            a = mid;
        }
    }
    (a + b) * 0.5
}
