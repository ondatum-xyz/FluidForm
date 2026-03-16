//! Binary STL writer and reader for mesh export/import.

use std::io::{self, Write};
use glam::Vec3;
use super::marching_cubes::McResult;

// ─────────────────────────────────────────────────────────────────────────────
//  BINARY STL WRITER
// ─────────────────────────────────────────────────────────────────────────────

/// Write a mesh as binary STL to any `Write` sink.
///
/// The STL normal is computed per-triangle from the cross product of its edges.
pub fn write_stl<W: Write>(writer: &mut W, result: &McResult) -> io::Result<()> {
    // 80-byte header (ASCII description, not interpreted by readers)
    let mut header = [0u8; 80];
    let label = b"FluidForm binary STL";
    header[..label.len()].copy_from_slice(label);
    writer.write_all(&header)?;

    // Triangle count (u32 LE)
    let num_tris = result.triangles.len() as u32;
    writer.write_all(&num_tris.to_le_bytes())?;

    for tri in &result.triangles {
        let a = result.vertices[tri[0] as usize];
        let b = result.vertices[tri[1] as usize];
        let c = result.vertices[tri[2] as usize];

        // Face normal
        let n = (b - a).cross(c - a).normalize_or_zero();

        write_vec3(writer, n)?;
        write_vec3(writer, a)?;
        write_vec3(writer, b)?;
        write_vec3(writer, c)?;

        // Attribute byte count (unused, must be 0)
        writer.write_all(&0u16.to_le_bytes())?;
    }

    Ok(())
}

/// Convenience: write to a file path.
pub fn write_stl_file(path: &std::path::Path, result: &McResult) -> anyhow::Result<()> {
    let mut file = std::io::BufWriter::new(std::fs::File::create(path)?);
    write_stl(&mut file, result)?;
    Ok(())
}

// ─────────────────────────────────────────────────────────────────────────────
//  BINARY STL READER
// ─────────────────────────────────────────────────────────────────────────────

/// A minimal STL mesh (vertices and triangles only; normals are discarded).
pub struct StlMesh {
    pub vertices: Vec<Vec3>,
    pub triangles: Vec<[u32; 3]>,
}

/// Parse a binary STL from a byte slice.
pub fn read_stl_bytes(data: &[u8]) -> anyhow::Result<StlMesh> {
    use anyhow::bail;

    if data.len() < 84 {
        bail!("STL data too short: {} bytes", data.len());
    }

    // Skip 80-byte header.
    let num_tris = u32::from_le_bytes(data[80..84].try_into()?) as usize;
    let expected = 84 + num_tris * 50;
    if data.len() < expected {
        bail!("STL truncated: expected {expected} bytes, got {}", data.len());
    }

    let mut vertices = Vec::with_capacity(num_tris * 3);
    let mut triangles = Vec::with_capacity(num_tris);

    for i in 0..num_tris {
        let base = 84 + i * 50;
        // Skip normal (12 bytes), read 3 vertices (3×12 = 36 bytes).
        let a = read_vec3(&data[base + 12..]);
        let b = read_vec3(&data[base + 24..]);
        let c = read_vec3(&data[base + 36..]);

        let vi = vertices.len() as u32;
        vertices.push(a);
        vertices.push(b);
        vertices.push(c);
        triangles.push([vi, vi + 1, vi + 2]);
    }

    Ok(StlMesh { vertices, triangles })
}

/// Parse a binary STL from a file.
pub fn read_stl_file(path: &std::path::Path) -> anyhow::Result<StlMesh> {
    let data = std::fs::read(path)?;
    read_stl_bytes(&data)
}

// ─────────────────────────────────────────────────────────────────────────────
//  HELPERS
// ─────────────────────────────────────────────────────────────────────────────

#[inline]
fn write_vec3<W: Write>(w: &mut W, v: Vec3) -> io::Result<()> {
    w.write_all(&v.x.to_le_bytes())?;
    w.write_all(&v.y.to_le_bytes())?;
    w.write_all(&v.z.to_le_bytes())?;
    Ok(())
}

#[inline]
fn read_vec3(data: &[u8]) -> Vec3 {
    let x = f32::from_le_bytes(data[0..4].try_into().unwrap());
    let y = f32::from_le_bytes(data[4..8].try_into().unwrap());
    let z = f32::from_le_bytes(data[8..12].try_into().unwrap());
    Vec3::new(x, y, z)
}

// ─────────────────────────────────────────────────────────────────────────────
//  TESTS
// ─────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::export::marching_cubes::{extract, McParams};

    fn make_sphere_mesh() -> McResult {
        let params = McParams::new(32, Vec3::splat(-2.0), Vec3::splat(2.0));
        extract(|p: Vec3| p.length() - 1.0, &params)
    }

    #[test]
    fn write_then_read_roundtrip_triangle_count() {
        let mesh = make_sphere_mesh();
        let n_tris = mesh.triangle_count();

        let mut buf = Vec::new();
        write_stl(&mut buf, &mesh).expect("write failed");

        let loaded = read_stl_bytes(&buf).expect("read failed");
        assert_eq!(loaded.triangles.len(), n_tris);
        assert_eq!(loaded.vertices.len(), n_tris * 3);
    }

    #[test]
    fn written_stl_has_correct_header_length() {
        let mesh = make_sphere_mesh();
        let mut buf = Vec::new();
        write_stl(&mut buf, &mesh).unwrap();
        // 80 header + 4 count + n_tris * 50
        let expected = 80 + 4 + mesh.triangle_count() * 50;
        assert_eq!(buf.len(), expected);
    }

    #[test]
    fn read_stl_too_short_returns_error() {
        let bad = vec![0u8; 10];
        assert!(read_stl_bytes(&bad).is_err());
    }

    #[test]
    fn write_then_read_vertex_positions_preserved() {
        let mesh = make_sphere_mesh();
        let mut buf = Vec::new();
        write_stl(&mut buf, &mesh).unwrap();
        let loaded = read_stl_bytes(&buf).unwrap();

        // Every vertex in the loaded mesh should be close to the sphere surface.
        for v in &loaded.vertices {
            let dist = (v.length() - 1.0).abs();
            assert!(dist < 0.1, "vertex {v:?} far from sphere surface: dist={dist:.4}");
        }
    }

    #[test]
    fn stl_normal_direction_not_zero() {
        // Normals are encoded in the file; read them back directly.
        let mesh = make_sphere_mesh();
        let mut buf = Vec::new();
        write_stl(&mut buf, &mesh).unwrap();

        // Parse first triangle normal.
        let nx = f32::from_le_bytes(buf[84..88].try_into().unwrap());
        let ny = f32::from_le_bytes(buf[88..92].try_into().unwrap());
        let nz = f32::from_le_bytes(buf[92..96].try_into().unwrap());
        let len = (nx * nx + ny * ny + nz * nz).sqrt();
        assert!((len - 1.0).abs() < 0.01, "first normal not unit length: {len}");
    }
}
