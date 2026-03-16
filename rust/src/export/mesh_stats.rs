//! Mesh statistics and watertightness validation.
//!
//! Uses a half-edge census to check that every edge is shared by exactly two
//! triangles (closed manifold), then computes signed volume via the divergence
//! theorem.

use std::collections::HashMap;
use glam::Vec3;
use super::marching_cubes::McResult;

// ─────────────────────────────────────────────────────────────────────────────
//  PUBLIC TYPES
// ─────────────────────────────────────────────────────────────────────────────

/// Summary statistics for a triangle mesh.
#[derive(Debug, Clone)]
pub struct MeshStats {
    pub vertex_count: usize,
    pub triangle_count: usize,
    /// Signed volume (positive for outward-normal meshes).
    pub volume: f32,
    /// Surface area.
    pub surface_area: f32,
    /// True iff every edge is shared by exactly two triangles.
    pub is_watertight: bool,
    /// Number of boundary edges (edges appearing only once). Zero for watertight meshes.
    pub boundary_edge_count: usize,
    /// Number of non-manifold edges (appearing more than twice).
    pub non_manifold_edge_count: usize,
}

// ─────────────────────────────────────────────────────────────────────────────
//  MAIN FUNCTION
// ─────────────────────────────────────────────────────────────────────────────

/// Compute mesh statistics for a marching-cubes result.
pub fn compute_stats(result: &McResult) -> MeshStats {
    let vertex_count = result.vertex_count();
    let triangle_count = result.triangle_count();

    // ── Surface area ──────────────────────────────────────────────────────────
    let mut surface_area = 0.0_f32;
    for tri in &result.triangles {
        let a = result.vertices[tri[0] as usize];
        let b = result.vertices[tri[1] as usize];
        let c = result.vertices[tri[2] as usize];
        surface_area += (b - a).cross(c - a).length() * 0.5;
    }

    // ── Signed volume (divergence theorem) ───────────────────────────────────
    let mut signed_vol = 0.0_f32;
    for tri in &result.triangles {
        let a = result.vertices[tri[0] as usize];
        let b = result.vertices[tri[1] as usize];
        let c = result.vertices[tri[2] as usize];
        signed_vol += a.dot(b.cross(c));
    }
    let volume = (signed_vol / 6.0).abs();

    // ── Edge census ──────────────────────────────────────────────────────────
    // Count how many times each undirected edge appears.
    let mut edge_count: HashMap<(u32, u32), u32> = HashMap::new();
    for tri in &result.triangles {
        let edges = [
            sorted_edge(tri[0], tri[1]),
            sorted_edge(tri[1], tri[2]),
            sorted_edge(tri[2], tri[0]),
        ];
        for e in edges {
            *edge_count.entry(e).or_insert(0) += 1;
        }
    }

    let boundary_edge_count = edge_count.values().filter(|&&c| c == 1).count();
    let non_manifold_edge_count = edge_count.values().filter(|&&c| c > 2).count();
    let is_watertight = boundary_edge_count == 0 && non_manifold_edge_count == 0;

    MeshStats {
        vertex_count,
        triangle_count,
        volume,
        surface_area,
        is_watertight,
        boundary_edge_count,
        non_manifold_edge_count,
    }
}

/// Compute mesh statistics from raw vertex / index arrays.
pub fn compute_stats_raw(vertices: &[Vec3], triangles: &[[u32; 3]]) -> MeshStats {
    let mc = McResult {
        vertices: vertices.to_vec(),
        triangles: triangles.to_vec(),
    };
    compute_stats(&mc)
}

// ─────────────────────────────────────────────────────────────────────────────
//  HELPERS
// ─────────────────────────────────────────────────────────────────────────────

#[inline]
fn sorted_edge(a: u32, b: u32) -> (u32, u32) {
    if a < b { (a, b) } else { (b, a) }
}

// ─────────────────────────────────────────────────────────────────────────────
//  TESTS
// ─────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::export::marching_cubes::{extract, McParams};
    use std::f32::consts::PI;

    fn sphere_mesh(res: usize) -> McResult {
        let params = McParams::new(res, Vec3::splat(-2.0), Vec3::splat(2.0));
        extract(|p: Vec3| p.length() - 1.0, &params)
    }

    fn cube_mesh(res: usize) -> McResult {
        let params = McParams::new(res, Vec3::splat(-2.0), Vec3::splat(2.0));
        extract(
            |p: Vec3| {
                let q = p.abs() - Vec3::splat(1.0);
                q.max(Vec3::ZERO).length() + q.max_element().min(0.0)
            },
            &params,
        )
    }

    // ── Volume accuracy ───────────────────────────────────────────────────────

    #[test]
    fn sphere_volume_accurate() {
        let stats = compute_stats(&sphere_mesh(64));
        let analytic = (4.0 / 3.0) * PI;
        let err = (stats.volume - analytic).abs() / analytic;
        assert!(err < 0.02, "volume error {:.2}%", err * 100.0);
    }

    #[test]
    fn cube_volume_accurate() {
        let stats = compute_stats(&cube_mesh(64));
        let analytic = 8.0_f32;
        let err = (stats.volume - analytic).abs() / analytic;
        assert!(err < 0.02, "volume error {:.2}%", err * 100.0);
    }

    // ── Surface area ──────────────────────────────────────────────────────────

    #[test]
    fn sphere_surface_area_accurate() {
        let stats = compute_stats(&sphere_mesh(64));
        let analytic = 4.0 * PI; // 4πr² with r=1
        let err = (stats.surface_area - analytic).abs() / analytic;
        assert!(err < 0.02, "area error {:.2}%", err * 100.0);
    }

    // ── Watertightness ────────────────────────────────────────────────────────

    #[test]
    fn sphere_mesh_is_watertight() {
        let stats = compute_stats(&sphere_mesh(32));
        assert!(
            stats.is_watertight,
            "sphere mesh not watertight: {} boundary edges, {} non-manifold",
            stats.boundary_edge_count,
            stats.non_manifold_edge_count,
        );
    }

    #[test]
    fn cube_mesh_is_watertight() {
        let stats = compute_stats(&cube_mesh(32));
        assert!(
            stats.is_watertight,
            "cube mesh not watertight: {} boundary edges",
            stats.boundary_edge_count,
        );
    }

    #[test]
    fn open_mesh_is_not_watertight() {
        // A single triangle has 3 boundary edges.
        let vertices = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        ];
        let triangles = vec![[0, 1, 2]];
        let stats = compute_stats_raw(&vertices, &triangles);
        assert!(!stats.is_watertight);
        assert_eq!(stats.boundary_edge_count, 3);
    }

    // ── Counts ────────────────────────────────────────────────────────────────

    #[test]
    fn stats_vertex_and_triangle_counts_match_mesh() {
        let mesh = sphere_mesh(32);
        let stats = compute_stats(&mesh);
        assert_eq!(stats.vertex_count, mesh.vertex_count());
        assert_eq!(stats.triangle_count, mesh.triangle_count());
    }

    #[test]
    fn higher_resolution_increases_triangle_count() {
        let lo = compute_stats(&sphere_mesh(16));
        let hi = compute_stats(&sphere_mesh(32));
        assert!(hi.triangle_count > lo.triangle_count);
    }
}
