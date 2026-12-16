//! `fluidform_core`: the Python binding. Only conversions live here.
use ff_mesh::{grid::Grid, simplify};
use numpy::{ndarray::Array2, IntoPyArray, PyArray1, PyArray2, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};

fn rows3(a: &PyReadonlyArray2<f64>) -> PyResult<Vec<[f64; 3]>> {
    let a = a.as_array();
    if a.ncols() != 3 {
        return Err(PyValueError::new_err("vertices must be (n, 3)"));
    }
    Ok(a.outer_iter().map(|r| [r[0], r[1], r[2]]).collect())
}

type Simplified<'py> = (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<i64>>, Bound<'py, PyArray1<i64>>);

/// simplify(vertices, faces, tolerance, grid, origin, step, max_turn_deg=60.0, report=None)
///     -> (vertices, faces, kept)
///
/// Collapse edges while the mesh stays within ``tolerance`` of the zero surface
/// of ``grid`` (float32, C order, cubic cells), read by plain trilinear
/// interpolation. ``report``, a dict, gets the counts and the list of collapses.
#[pyfunction]
#[pyo3(signature = (vertices, faces, tolerance, grid, origin, step, max_turn_deg=60.0, report=None))]
#[allow(clippy::too_many_arguments)]
fn simplify_mesh<'py>(
    py: Python<'py>, vertices: PyReadonlyArray2<'py, f64>, faces: PyReadonlyArray2<'py, i64>, tolerance: f64,
    grid: PyReadonlyArray3<'py, f32>, origin: [f64; 3], step: f64, max_turn_deg: f64, report: Option<Bound<'py, PyDict>>,
) -> PyResult<Simplified<'py>> {
    let v = rows3(&vertices)?;
    let fa = faces.as_array();
    if fa.ncols() != 3 {
        return Err(PyValueError::new_err("faces must be (m, 3)"));
    }
    let mut f = Vec::with_capacity(fa.nrows());
    for r in fa.outer_iter() {
        let t = [r[0], r[1], r[2]];
        if t.iter().any(|&i| i < 0 || i >= v.len() as i64) {
            return Err(PyValueError::new_err(format!("triangle {t:?} names a vertex outside 0..{}", v.len())));
        }
        f.push(t.map(|i| i as u32));
    }
    let ga = grid.as_array();
    let shape = [ga.shape()[0], ga.shape()[1], ga.shape()[2]];
    let copied;
    let data = match ga.as_slice() {
        Some(s) => s,
        None => {
            copied = ga.iter().copied().collect::<Vec<f32>>();
            &copied
        }
    };
    let opt = simplify::Options { tolerance, max_turn_deg, log: report.is_some() };
    let out = py
        .allow_threads(|| simplify::simplify(&v, &f, Grid::new(data, shape, origin, step)?, &opt))
        .map_err(PyValueError::new_err)?;
    if let Some(r) = report {
        let s = out.stats;
        for (k, n) in [("tried", s.tried), ("collapsed", s.collapsed), ("link", s.link), ("turn", s.turn),
                       ("sliver", s.sliver), ("probe", s.probe)] {
            r.set_item(k, n)?;
        }
        let pairs: Vec<i64> = out.log.iter().flat_map(|c| [c.kept as i64, c.gone as i64]).collect();
        let at: Vec<f64> = out.log.iter().flat_map(|c| c.at).collect();
        r.set_item("collapses", Array2::from_shape_vec((out.log.len(), 2), pairs).unwrap().into_pyarray(py))?;
        r.set_item("positions", Array2::from_shape_vec((out.log.len(), 3), at).unwrap().into_pyarray(py))?;
    }
    let (nv, nf) = (out.vertices.len(), out.faces.len());
    let v = Array2::from_shape_vec((nv, 3), out.vertices.into_flattened()).unwrap();
    let f = Array2::from_shape_vec((nf, 3), out.faces.iter().flatten().map(|&i| i as i64).collect()).unwrap();
    let kept: Vec<i64> = out.kept.iter().map(|&i| i as i64).collect();
    Ok((v.into_pyarray(py), f.into_pyarray(py), kept.into_pyarray(py)))
}

#[pymodule]
fn fluidform_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(simplify_mesh, m)?)?;
    Ok(())
}
