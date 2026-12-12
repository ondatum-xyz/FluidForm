//! Spike: compiled kernels for FluidForm. `HexOperator.apply` is exactly
//! `fluidform.physics.fea._System.apply`: out = sum_e scatter(dofs[e], (u[dofs[e]] @ K_e) * s_e),
//! zeroed on the non-free dofs. K_e is the shared Ke (24x24) times scale[e], or a
//! per-element Kel[e] (multigrid coarse levels).
//!
//! Threading: the elements are split into 8 colours by the parity of their voxel
//! index (i%2, j%2, k%2); two elements of one colour share no node, so within a
//! colour the scatter writes are disjoint and run in parallel without atomics.
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::prelude::*;
use rayon::prelude::*;

#[derive(Clone, Copy)]
struct SendPtr(*mut f64);
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

#[pyclass]
struct HexOperator {
    dofs: Vec<u32>,        // (ne, 24)
    ke: Vec<f64>,          // (24, 24) row-major, or empty
    kel: Vec<f64>,         // (ne, 24, 24), or empty
    scale: Vec<f64>,       // (ne)
    free: Vec<bool>,       // (ndof)
    colours: Vec<Vec<u32>>,// element indices per colour
    ndof: usize,
    pool: Option<rayon::ThreadPool>,
}

#[inline(always)]
fn element(dofs: &[u32], k: &[f64], s: f64, u: &[f64], out: SendPtr) {
    // fixed-size views so the 24x24 product has no bounds checks and vectorises
    let d: &[u32; 24] = dofs.try_into().unwrap();
    let k: &[[f64; 24]; 24] = unsafe { &*(k.as_ptr() as *const [[f64; 24]; 24]) };
    let mut ue = [0.0f64; 24];
    for i in 0..24 { ue[i] = unsafe { *u.get_unchecked(d[i] as usize) }; }
    let mut fe = [0.0f64; 24];
    for i in 0..24 {
        let a = ue[i];
        let row = &k[i];
        for j in 0..24 { fe[j] = a.mul_add(row[j], fe[j]); }
    }
    for j in 0..24 {
        unsafe { *out.0.add(d[j] as usize) += fe[j] * s; }
    }
}

/// Two elements sharing K (the shared-Ke case): each row of K is loaded once for both.
#[inline(always)]
fn element2(d0: &[u32], d1: &[u32], k: &[f64], s0: f64, s1: f64, u: &[f64], out: SendPtr) {
    let d0: &[u32; 24] = d0.try_into().unwrap();
    let d1: &[u32; 24] = d1.try_into().unwrap();
    let k: &[[f64; 24]; 24] = unsafe { &*(k.as_ptr() as *const [[f64; 24]; 24]) };
    let mut u0 = [0.0f64; 24];
    let mut u1 = [0.0f64; 24];
    for i in 0..24 {
        u0[i] = unsafe { *u.get_unchecked(d0[i] as usize) };
        u1[i] = unsafe { *u.get_unchecked(d1[i] as usize) };
    }
    let mut f0 = [0.0f64; 24];
    let mut f1 = [0.0f64; 24];
    for i in 0..24 {
        let (a, b) = (u0[i], u1[i]);
        let row = &k[i];
        for j in 0..24 {
            f0[j] = a.mul_add(row[j], f0[j]);
            f1[j] = b.mul_add(row[j], f1[j]);
        }
    }
    for j in 0..24 { unsafe { *out.0.add(d0[j] as usize) += f0[j] * s0; } }
    for j in 0..24 { unsafe { *out.0.add(d1[j] as usize) += f1[j] * s1; } }
}

impl HexOperator {
    fn run(&self, u: &[f64], out: &mut [f64], threaded: bool) {
        let p = SendPtr(out.as_mut_ptr());
        let per = !self.kel.is_empty();
        let body = |e: usize| {
            let d = &self.dofs[e * 24..e * 24 + 24];
            if per { element(d, &self.kel[e * 576..e * 576 + 576], 1.0, u, p) }
            else { element(d, &self.ke, self.scale[e], u, p) }
        };
        let pair = |a: usize, b: usize| {
            element2(&self.dofs[a * 24..a * 24 + 24], &self.dofs[b * 24..b * 24 + 24], &self.ke,
                     self.scale[a], self.scale[b], u, p)
        };
        if threaded {
            for c in &self.colours {
                if per {
                    c.par_iter().with_min_len(512).for_each(|&e| body(e as usize));
                } else {
                    c.par_chunks(2).with_min_len(256).for_each(|ch| {
                        if ch.len() == 2 { pair(ch[0] as usize, ch[1] as usize) } else { body(ch[0] as usize) }
                    });
                }
            }
        } else if per {
            for e in 0..self.scale.len() { body(e) }
        } else {
            // pairs in element order; a pair's two elements may share nodes, but the
            // scatter of the first finishes before the second's, so it stays correct
            let ne = self.scale.len();
            let mut e = 0;
            while e + 1 < ne { pair(e, e + 1); e += 2; }
            if e < ne { body(e) }
        }
        for (o, &f) in out.iter_mut().zip(self.free.iter()) { if !f { *o = 0.0 } }
    }
}

#[pymethods]
impl HexOperator {
    /// dofs (ne,24) int64, ke (24,24) or None, kel (ne,24,24) or None, scale (ne),
    /// free (ndof) bool, node grid dims ny1=ny+1, nz1=nz+1, threads (0 = rayon default).
    #[new]
    #[pyo3(signature = (dofs, scale, free, ny1, nz1, ke=None, kel=None, threads=0))]
    fn new(dofs: PyReadonlyArray2<i64>, scale: PyReadonlyArray1<f64>, free: PyReadonlyArray1<bool>,
           ny1: i64, nz1: i64, ke: Option<PyReadonlyArray2<f64>>, kel: Option<PyReadonlyArray3<f64>>,
           threads: usize) -> PyResult<Self> {
        let d = dofs.as_array();
        let ne = d.shape()[0];
        assert_eq!(d.shape()[1], 24);
        let dv: Vec<u32> = d.iter().map(|&x| x as u32).collect();
        let mut colours = vec![Vec::new(); 8];
        for e in 0..ne {
            let n0 = d[[e, 0]] / 3;                       // corner (0,0,0) node id
            let k = n0 % nz1; let j = (n0 / nz1) % ny1; let i = n0 / (nz1 * ny1);
            colours[((i & 1) * 4 + (j & 1) * 2 + (k & 1)) as usize].push(e as u32);
        }
        let pool = if threads > 0 {
            Some(rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap())
        } else { None };
        Ok(HexOperator {
            dofs: dv,
            ke: ke.map(|k| k.as_array().iter().cloned().collect()).unwrap_or_default(),
            kel: kel.map(|k| k.as_array().iter().cloned().collect()).unwrap_or_default(),
            scale: scale.as_array().iter().cloned().collect(),
            free: free.as_array().iter().cloned().collect(),
            colours, ndof: free.len(), pool,
        })
    }

    /// K u. threaded=False runs one thread in element order.
    #[pyo3(signature = (u, threaded=true))]
    fn apply<'py>(&self, py: Python<'py>, u: PyReadonlyArray1<'py, f64>, threaded: bool) -> Bound<'py, PyArray1<f64>> {
        let uv = u.as_slice().expect("u must be contiguous");
        assert_eq!(uv.len(), self.ndof);
        let mut out = vec![0.0f64; self.ndof];
        py.detach(|| match (&self.pool, threaded) {
            (Some(pool), true) => pool.install(|| self.run(uv, &mut out, true)),
            _ => self.run(uv, &mut out, threaded),
        });
        PyArray1::from_vec(py, out)
    }
}

#[pymodule]
fn ff_kernels(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<HexOperator>()?;
    Ok(())
}
