//! FluidForm mesh extraction and export in Rust (feasibility spike).
mod luts;
pub mod mc;

use numpy::{IntoPyArray, PyArray2, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::prelude::*;
use rayon::prelude::*;
use std::io::Write;

/// marching_cubes(grid, level=0.0, slabs=0) -> (verts (n,3) f32, faces (m,3) i64, normals (n,3) f32)
/// Same output as skimage.measure.marching_cubes(grid, level) (Lewiner,
/// 'descent', allow_degenerate as skimage's, default True). `slabs` = number of parallel z-slabs
/// (0: 4 per thread).
#[pyfunction]
#[pyo3(signature = (grid, level=0.0, slabs=0, allow_degenerate=true))]
fn marching_cubes<'py>(py: Python<'py>, grid: PyReadonlyArray3<'py, f32>, level: f64, slabs: usize, allow_degenerate: bool)
    -> PyResult<(Bound<'py, PyArray2<f32>>, Bound<'py, PyArray2<i64>>, Bound<'py, PyArray2<f32>>)> {
    let g = grid.as_array();
    let shape = [g.shape()[0], g.shape()[1], g.shape()[2]];
    if shape.iter().any(|&s| s < 2) {
        return Err(pyo3::exceptions::PyValueError::new_err("Input array must be at least 2x2x2."));
    }
    let owned;
    let data: &[f32] = match g.as_slice() { Some(s) => s, None => { owned = g.iter().cloned().collect::<Vec<f32>>(); &owned } };
    let n = if slabs == 0 { rayon::current_num_threads() * 4 } else { slabs };
    let m = py.allow_threads(|| mc::marching_cubes(data, shape, level, n, allow_degenerate));
    if m.faces.is_empty() {
        return Err(pyo3::exceptions::PyValueError::new_err("No surface found at the given iso value."));
    }
    let nv = m.verts.len();
    let nf = m.faces.len();
    let v = numpy::ndarray::Array2::from_shape_vec((nv, 3), m.verts.into_iter().flatten().collect()).unwrap();
    let f = numpy::ndarray::Array2::from_shape_vec((nf, 3), m.faces.into_iter().flatten().collect()).unwrap();
    let nn = numpy::ndarray::Array2::from_shape_vec((nv, 3), m.normals.into_iter().flatten().collect()).unwrap();
    Ok((v.into_pyarray(py), f.into_pyarray(py), nn.into_pyarray(py)))
}

/// write_stl(path, vertices (n,3) f64, faces (m,3) i64): binary STL as trimesh writes it
/// (face normals from the winding, float32 records).
#[pyfunction]
fn write_stl(py: Python<'_>, path: &str, vertices: PyReadonlyArray2<'_, f64>, faces: PyReadonlyArray2<'_, i64>) -> PyResult<()> {
    let v = vertices.as_array();
    let f = faces.as_array();
    let vs: Vec<[f64; 3]> = v.outer_iter().map(|r| [r[0], r[1], r[2]]).collect();
    let fs: Vec<[i64; 3]> = f.outer_iter().map(|r| [r[0], r[1], r[2]]).collect();
    py.allow_threads(|| -> std::io::Result<()> {
        let mut buf = vec![0u8; 84 + 50 * fs.len()];
        buf[80..84].copy_from_slice(&(fs.len() as u32).to_le_bytes());
        buf[84..].par_chunks_mut(50).zip(fs.par_iter()).for_each(|(rec, t)| {
            let (a, b, c) = (vs[t[0] as usize], vs[t[1] as usize], vs[t[2] as usize]);
            let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let w = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let mut n = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]];
            let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            if l > 0.0 { for x in n.iter_mut() { *x /= l; } } else { n = [0.0; 3]; }
            let mut o = 0;
            for x in n.iter().chain(a.iter()).chain(b.iter()).chain(c.iter()) {
                rec[o..o + 4].copy_from_slice(&(*x as f32).to_le_bytes());
                o += 4;
            }
        });
        std::fs::File::create(path)?.write_all(&buf)
    })?;
    Ok(())
}

/// threemf_mesh_xml(vertices, faces) -> bytes: the <vertex .../> and <triangle .../> lines
/// exactly as threemf.write_3mf formats them ("%.6f", "%d").
#[pyfunction]
fn threemf_mesh_xml<'py>(py: Python<'py>, vertices: PyReadonlyArray2<'py, f64>, faces: PyReadonlyArray2<'py, i64>)
    -> PyResult<(Bound<'py, pyo3::types::PyBytes>, Bound<'py, pyo3::types::PyBytes>)> {
    let vs: Vec<[f64; 3]> = vertices.as_array().outer_iter().map(|r| [r[0], r[1], r[2]]).collect();
    let fs: Vec<[i64; 3]> = faces.as_array().outer_iter().map(|r| [r[0], r[1], r[2]]).collect();
    let (a, b) = py.allow_threads(|| {
        let a: Vec<u8> = vs.par_chunks(65536).map(|ch| {
            let mut s = String::with_capacity(ch.len() * 48);
            for v in ch { use std::fmt::Write; let _ = write!(s, "<vertex x=\"{:.6}\" y=\"{:.6}\" z=\"{:.6}\"/>\n", v[0], v[1], v[2]); }
            s.into_bytes()
        }).flatten_iter().collect();
        let b: Vec<u8> = fs.par_chunks(65536).map(|ch| {
            let mut s = String::with_capacity(ch.len() * 40);
            for t in ch { use std::fmt::Write; let _ = write!(s, "<triangle v1=\"{}\" v2=\"{}\" v3=\"{}\"/>\n", t[0], t[1], t[2]); }
            s.into_bytes()
        }).flatten_iter().collect();
        (a, b)
    });
    Ok((pyo3::types::PyBytes::new(py, &a), pyo3::types::PyBytes::new(py, &b)))
}

/// par_deflate(data, level=6, chunk=1<<20) -> (raw deflate bytes, crc32): pigz-style
/// parallel deflate, chunks ending in a sync flush so they concatenate into one stream.
#[pyfunction]
#[pyo3(signature = (data, level=6, chunk=1<<20))]
fn par_deflate<'py>(py: Python<'py>, data: &[u8], level: u32, chunk: usize) -> PyResult<(Bound<'py, pyo3::types::PyBytes>, u32)> {
    use flate2::{Compress, Compression, FlushCompress};
    let (out, crc) = py.allow_threads(|| {
        let chunks: Vec<&[u8]> = data.chunks(chunk.max(1)).collect();
        let n = chunks.len();
        let parts: Vec<Vec<u8>> = chunks.par_iter().enumerate().map(|(i, c)| {
            let mut z = Compress::new(Compression::new(level), false);
            let mut o = Vec::with_capacity(c.len() / 2 + 1024);
            let flush = if i + 1 == n { FlushCompress::Finish } else { FlushCompress::Sync };
            loop {
                let before = z.total_in() as usize;
                z.compress_vec(&c[before..], &mut o, flush).unwrap();
                if (z.total_in() as usize) == c.len() && o.len() < o.capacity() { break; }
                o.reserve(o.capacity().max(1024));
            }
            o
        }).collect();
        let crc = { let mut h = crc32fast::Hasher::new(); h.update(data); h.finalize() };
        (parts.concat(), crc)
    });
    Ok((pyo3::types::PyBytes::new(py, &out), crc))
}

#[pymodule]
fn fluidform_mesh(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(marching_cubes, m)?)?;
    m.add_function(wrap_pyfunction!(write_stl, m)?)?;
    m.add_function(wrap_pyfunction!(threemf_mesh_xml, m)?)?;
    m.add_function(wrap_pyfunction!(par_deflate, m)?)?;
    Ok(())
}
