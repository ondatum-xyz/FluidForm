//! Spike: a CPU interpreter for FluidForm's scalar SDF tape (fluidform/ir/tape.py).
//!
//! Points are evaluated in struct-of-arrays chunks of `CH` lanes; each tape
//! instruction is one tight loop over the chunk, so LLVM vectorises the
//! arithmetic (NEON on Apple Silicon). Chunks run in parallel with rayon.

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

#[cfg(not(any(feature = "ch128", feature = "ch1024")))]
const CH: usize = 256;
#[cfg(feature = "ch128")]
const CH: usize = 128;
#[cfg(feature = "ch1024")]
const CH: usize = 1024;
type Lane = [f64; CH];

// keep in step with tape.OPS
const ADD: u32 = 0;
const SUB: u32 = 1;
const MUL: u32 = 2;
const DIV: u32 = 3;
const NEG: u32 = 4;
const ABS: u32 = 5;
const SQRT: u32 = 6;
const SIN: u32 = 7;
const COS: u32 = 8;
const FLOOR: u32 = 9;
const EXP: u32 = 10;
const ATAN2: u32 = 11;
const MIN: u32 = 12;
const MAX: u32 = 13;
const HYPOT: u32 = 14;
const LT: u32 = 15;
const LE: u32 = 16;
const GT: u32 = 17;
const GE: u32 = 18;
const AND: u32 = 19;
const OR: u32 = 20;
const NOT: u32 = 21;
const SELECT: u32 = 22;
const COPY: u32 = 23;
const IMM_B: u32 = 0x100;
const IMM_A: u32 = 0x200;

#[derive(Clone, Copy)]
struct Ins {
    op: u32,
    d: u32,
    a: u32,
    b: u32,
    c: u32,
    imm: f64,
}

#[pyclass(frozen)]
struct Tape {
    ins: Vec<Ins>,
    consts: Vec<(usize, f64)>,
    n_slots: usize,
    out: usize,
}

#[inline(always)]
fn b2f(b: bool) -> f64 {
    if b { 1.0 } else { 0.0 }
}

// numpy.minimum / maximum propagate NaN; f64::min does not. Comparisons
// written so a NaN in either operand gives NaN, matching NumPy.
#[inline(always)]
fn np_min(a: f64, b: f64) -> f64 {
    if a < b || a.is_nan() { a } else if b.is_nan() || b <= a { b } else { a }
}
#[inline(always)]
fn np_max(a: f64, b: f64) -> f64 {
    if a > b || a.is_nan() { a } else if b.is_nan() || b >= a { b } else { a }
}

macro_rules! un {
    ($d:expr, $a:expr, |$x:ident| $e:expr) => {{
        for i in 0..CH {
            let $x = $a[i];
            $d[i] = $e;
        }
    }};
}
macro_rules! bin {
    ($ins:expr, $s:expr, $d:expr, |$x:ident, $y:ident| $e:expr) => {{
        if $ins.op & IMM_B != 0 {
            let a = $s($ins.a);
            let $y = $ins.imm;
            for i in 0..CH {
                let $x = a[i];
                $d[i] = $e;
            }
        } else if $ins.op & IMM_A != 0 {
            let b = $s($ins.b);
            let $x = $ins.imm;
            for i in 0..CH {
                let $y = b[i];
                $d[i] = $e;
            }
        } else {
            let a = $s($ins.a);
            let b = $s($ins.b);
            for i in 0..CH {
                let $x = a[i];
                let $y = b[i];
                $d[i] = $e;
            }
        }
    }};
}

impl Tape {
    fn validate(&self) -> Result<(), String> {
        for (k, i) in self.ins.iter().enumerate() {
            let n = self.n_slots as u32;
            if i.d >= n || i.a >= n || i.b >= n || i.c >= n {
                return Err(format!("instruction {k}: slot out of range"));
            }
            let op = i.op & 0xFF;
            let uses_b = !(matches!(op, NEG | ABS | SQRT | SIN | COS | FLOOR | EXP | NOT | COPY)) && i.op & IMM_B == 0;
            let uses_a = i.op & IMM_A == 0;
            if (uses_a && i.d == i.a) || (uses_b && i.d == i.b) || (op == SELECT && i.d == i.c) {
                return Err(format!("instruction {k}: dst aliases an operand"));
            }
            if op > COPY {
                return Err(format!("instruction {k}: bad opcode {op}"));
            }
        }
        if self.out >= self.n_slots || self.n_slots < 3 {
            return Err("bad output slot".into());
        }
        Ok(())
    }

    fn new_buf(&self) -> Vec<Lane> {
        let mut buf = vec![[0.0f64; CH]; self.n_slots];
        for &(s, v) in &self.consts {
            buf[s] = [v; CH];
        }
        buf
    }

    /// Evaluate one chunk: `pts` is interleaved xyz for up to CH points.
    fn run_chunk(&self, buf: &mut [Lane], pts: &[f64], out: &mut [f64]) {
        let m = out.len();
        for i in 0..m {
            buf[0][i] = pts[3 * i];
            buf[1][i] = pts[3 * i + 1];
            buf[2][i] = pts[3 * i + 2];
        }
        let base = buf.as_mut_ptr();
        for ins in &self.ins {
            // SAFETY: validate() guarantees every slot is in range and dst is
            // never one of the operands read, so the &mut and the & never alias.
            let d: &mut Lane = unsafe { &mut *base.add(ins.d as usize) };
            let s = |k: u32| -> &Lane { unsafe { &*base.add(k as usize) } };
            match ins.op & 0xFF {
                ADD => bin!(ins, s, d, |x, y| x + y),
                SUB => bin!(ins, s, d, |x, y| x - y),
                MUL => bin!(ins, s, d, |x, y| x * y),
                DIV => bin!(ins, s, d, |x, y| x / y),
                ATAN2 => bin!(ins, s, d, |x, y| x.atan2(y)),
                MIN => bin!(ins, s, d, |x, y| np_min(x, y)),
                MAX => bin!(ins, s, d, |x, y| np_max(x, y)),
                // libm hypot is what np.hypot calls (bitwise equal) but is a scalar call per lane;
                // `fast_hypot` (sqrt of the sum of squares) vectorises but is not bitwise equal.
                #[cfg(not(feature = "fast_hypot"))]
                HYPOT => bin!(ins, s, d, |x, y| x.hypot(y)),
                #[cfg(feature = "fast_hypot")]
                HYPOT => bin!(ins, s, d, |x, y| (x * x + y * y).sqrt()),
                LT => bin!(ins, s, d, |x, y| b2f(x < y)),
                LE => bin!(ins, s, d, |x, y| b2f(x <= y)),
                GT => bin!(ins, s, d, |x, y| b2f(x > y)),
                GE => bin!(ins, s, d, |x, y| b2f(x >= y)),
                AND => bin!(ins, s, d, |x, y| b2f(x != 0.0 && y != 0.0)),
                OR => bin!(ins, s, d, |x, y| b2f(x != 0.0 || y != 0.0)),
                NEG => un!(d, s(ins.a), |x| -x),
                ABS => un!(d, s(ins.a), |x| x.abs()),
                SQRT => un!(d, s(ins.a), |x| x.sqrt()),
                SIN => un!(d, s(ins.a), |x| x.sin()),
                COS => un!(d, s(ins.a), |x| x.cos()),
                FLOOR => un!(d, s(ins.a), |x| x.floor()),
                EXP => un!(d, s(ins.a), |x| x.exp()),
                NOT => un!(d, s(ins.a), |x| b2f(x == 0.0)),
                COPY => un!(d, s(ins.a), |x| x),
                SELECT => {
                    let (c, t, f) = (s(ins.a), s(ins.b), s(ins.c));
                    for i in 0..CH {
                        d[i] = if c[i] != 0.0 { t[i] } else { f[i] };
                    }
                }
                _ => unreachable!(),
            }
        }
        out.copy_from_slice(&buf[self.out][..m]);
    }

    fn run(&self, pts: &[f64], out: &mut [f64], threads: usize, task: usize) {
        let per = (task.max(1) * CH).max(CH);
        if threads == 1 {
            let mut buf = self.new_buf();
            for (oc, pc) in out.chunks_mut(CH).zip(pts.chunks(3 * CH)) {
                self.run_chunk(&mut buf, pc, oc);
            }
            return;
        }
        let mut work = || {
            out.par_chunks_mut(per).zip(pts.par_chunks(3 * per)).for_each_init(
                || self.new_buf(),
                |buf, (ot, pt)| {
                    for (oc, pc) in ot.chunks_mut(CH).zip(pt.chunks(3 * CH)) {
                        self.run_chunk(buf, pc, oc);
                    }
                },
            )
        };
        if threads == 0 {
            work();
        } else {
            pool(threads).install(work);
        }
    }
}

fn pool(n: usize) -> &'static rayon::ThreadPool {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    static POOLS: OnceLock<Mutex<HashMap<usize, &'static rayon::ThreadPool>>> = OnceLock::new();
    let mut m = POOLS.get_or_init(|| Mutex::new(HashMap::new())).lock().unwrap();
    m.entry(n)
        .or_insert_with(|| Box::leak(Box::new(rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap())))
}

#[pymethods]
impl Tape {
    #[new]
    fn py_new(
        ops: PyReadonlyArray2<u32>,
        imms: PyReadonlyArray1<f64>,
        consts: PyReadonlyArray2<f64>,
        n_slots: usize,
        out_slot: usize,
    ) -> PyResult<Self> {
        let ops = ops.as_array();
        let imms = imms.as_array();
        if ops.ncols() != 5 || imms.len() != ops.nrows() {
            return Err(PyValueError::new_err("ops must be (n, 5) and imms (n,)"));
        }
        let ins = (0..ops.nrows())
            .map(|r| Ins { op: ops[[r, 0]], d: ops[[r, 1]], a: ops[[r, 2]], b: ops[[r, 3]], c: ops[[r, 4]], imm: imms[r] })
            .collect();
        let c = consts.as_array();
        let consts = (0..c.nrows()).map(|r| (c[[r, 0]] as usize, c[[r, 1]])).collect::<Vec<_>>();
        if consts.iter().any(|&(s, _)| s >= n_slots) {
            return Err(PyValueError::new_err("const slot out of range"));
        }
        let t = Tape { ins, consts, n_slots, out: out_slot };
        t.validate().map_err(PyValueError::new_err)?;
        Ok(t)
    }

    /// Signed distance at each row of `points` ((N, 3) float64, C-contiguous).
    /// threads: 0 = rayon's global pool (all cores), 1 = this thread only, n = a pool of n.
    #[pyo3(signature = (points, threads=0, task=16))]
    fn eval<'py>(&self, py: Python<'py>, points: PyReadonlyArray2<'py, f64>, threads: usize, task: usize) -> PyResult<Bound<'py, PyArray1<f64>>> {
        if points.shape()[1] != 3 {
            return Err(PyValueError::new_err("points must be (N, 3)"));
        }
        let pts = points.as_slice().map_err(|_| PyValueError::new_err("points must be C-contiguous"))?;
        let mut out = vec![0.0f64; points.shape()[0]];
        if out.len() < 4 * CH || threads == 1 {
            self.run(pts, &mut out, 1, task);
        } else {
            py.detach(|| self.run(pts, &mut out, threads, task));
        }
        Ok(out.into_pyarray(py))
    }

    #[getter]
    fn len(&self) -> usize {
        self.ins.len()
    }
}

#[pymodule]
fn fluidform_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Tape>()?;
    m.add("CHUNK", CH)?;
    Ok(())
}
