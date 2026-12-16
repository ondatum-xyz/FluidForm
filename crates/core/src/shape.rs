//! Shapes: an immutable tree whose leaves are formulas.
//!
//! `formula` below is the only reading of a shape's kind as geometry. `Kind` is
//! private to this file, and the evaluators take only a [`Program`], so there is
//! no place to write a second one.
use crate::build::{Builder, V};
use crate::ops::Op;
use crate::program::{Expr, Func, Program, Ty};
use std::f64::consts::PI;
use std::sync::Arc;

#[derive(Clone)]
enum Kind {
    Sphere,
    Box,
    Cylinder,
    Gyroid { sheet: bool, invert: bool, coords: u8 },
    Transform,
    Twist { axis: u8 },
    Blend(Op),
    User(Arc<Program>),
}

struct Node {
    kind: Kind,
    params: Vec<f64>,
    children: Vec<Shape>,
}

#[derive(Clone)]
pub struct Shape(Arc<Node>);

impl Shape {
    fn new(kind: Kind, params: Vec<f64>, children: Vec<Shape>) -> Shape {
        Shape(Arc::new(Node { kind, params, children }))
    }
    pub fn sphere(radius: f64) -> Shape {
        Shape::new(Kind::Sphere, vec![radius], vec![])
    }
    pub fn cuboid(half: [f64; 3]) -> Shape {
        Shape::new(Kind::Box, half.to_vec(), vec![])
    }
    pub fn cylinder(radius: f64, height: f64) -> Shape {
        Shape::new(Kind::Cylinder, vec![radius, height], vec![])
    }
    /// `coords`: 0 Cartesian, 1 cylindrical, 2 spherical.
    pub fn gyroid(period: f64, thickness: f64, sheet: bool, invert: bool, coords: u8) -> Result<Shape, String> {
        if coords > 2 {
            return Err(format!("coords must be 0, 1 or 2, got {coords}"));
        }
        Ok(Shape::new(Kind::Gyroid { sheet, invert, coords }, vec![period, thickness], vec![]))
    }
    /// The formula in WGSL: see [`crate::naga_in::parse`]. It may call `helpers`.
    pub fn wgsl(body: &str, helpers: &str, params: Vec<f64>) -> Result<Shape, String> {
        let p = crate::naga_in::parse(body, helpers, params.len() as u32)?;
        Ok(Shape::new(Kind::User(Arc::new(p)), params, vec![]))
    }
    /// Turned by the quaternion `(x, y, z, w)`, then moved to `center`.
    pub fn transform(&self, center: [f64; 3], quat: [f64; 4]) -> Shape {
        Shape::new(Kind::Transform, [&center[..], &quat[..]].concat(), vec![self.clone()])
    }
    pub fn at(&self, center: [f64; 3]) -> Shape {
        self.transform(center, [0.0, 0.0, 0.0, 1.0])
    }
    /// `k` radians per unit along `axis` (0 x, 1 y, 2 z) through `pivot`.
    pub fn twist(&self, k: f64, pivot: [f64; 3], axis: u8) -> Result<Shape, String> {
        if axis > 2 {
            return Err(format!("axis must be 0, 1 or 2, got {axis}"));
        }
        Ok(Shape::new(Kind::Twist { axis }, vec![k, pivot[0], pivot[1], pivot[2]], vec![self.clone()]))
    }
    pub fn union(&self, o: &Shape, k: f64) -> Shape {
        Shape::new(Kind::Blend(Op::Union), vec![k], vec![self.clone(), o.clone()])
    }
    pub fn subtract(&self, o: &Shape, k: f64) -> Shape {
        Shape::new(Kind::Blend(Op::Subtract), vec![k], vec![self.clone(), o.clone()])
    }
    pub fn intersect(&self, o: &Shape, k: f64) -> Shape {
        Shape::new(Kind::Blend(Op::Intersect), vec![k], vec![self.clone(), o.clone()])
    }

    /// Every live parameter: a node's own, then each child's, in order.
    pub fn params(&self) -> Vec<f64> {
        let mut v = vec![];
        self.walk(&mut |n| v.extend(&n.params));
        v
    }

    fn walk(&self, f: &mut impl FnMut(&Node)) {
        f(&self.0);
        for c in &self.0.children {
            c.walk(f);
        }
    }

    /// The whole tree as one program. It depends on the tree's structure only,
    /// never on a parameter's value.
    pub fn program(&self) -> Program {
        let b = Builder::new("shape");
        let mut t = Tree { funcs: vec![], next: 0 };
        let r = t.emit(&b, self, b.point()).id();
        t.funcs.push(b.finish(r));
        Program { funcs: t.funcs, n_params: t.next }
    }
}

struct Tree {
    funcs: Vec<Func>,
    next: u32,
}

impl Tree {
    fn emit<'a>(&mut self, b: &'a Builder, s: &Shape, p: V<'a>) -> V<'a> {
        let n = &s.0;
        let at = self.next;
        self.next += n.params.len() as u32;
        if let Kind::User(u) = &n.kind {
            let f = self.embed(u, at);
            return b.call(f, p);
        }
        formula(b, &n.kind, p, &|i, size| b.param(at + i, size), &mut |i, q| self.emit(b, &n.children[i], q))
    }

    /// A user's functions, reading their parameters from where this node's begin.
    fn embed(&mut self, u: &Program, at: u32) -> u32 {
        let base = self.funcs.len() as u32;
        for f in &u.funcs {
            let mut f = f.clone();
            for i in 0..f.exprs.len() {
                match f.exprs[i].0.clone() {
                    Expr::Param(index) => {
                        // Expressions refer by number, so the sum goes on the end: evaluated on first use.
                        let t = f.exprs[index as usize].1;
                        let add = if t == Ty::U32 { Op::UAdd } else { Op::IAdd };
                        f.exprs.push((Expr::Const(at as f64), t));
                        let c = f.exprs.len() as u32 - 1;
                        f.exprs.push((Expr::Op(add, vec![index, c]), t));
                        f.exprs[i].0 = Expr::Param(f.exprs.len() as u32 - 1);
                    }
                    Expr::Call(g, args) => f.exprs[i].0 = Expr::Call(base + g, args),
                    _ => {}
                }
            }
            self.funcs.push(f);
        }
        self.funcs.len() as u32 - 1
    }
}

fn box2<'a>(b: &'a Builder, dx: V<'a>, dy: V<'a>) -> V<'a> {
    let z = b.c(0.0);
    dx.max(dy).min(z) + b.vec(&[dx.max(z), dy.max(z)]).length()
}

fn rotate<'a>(v: V<'a>, xyz: V<'a>, w: V<'a>) -> V<'a> {
    let uv = xyz.cross(v);
    let uuv = xyz.cross(uv);
    v + 2.0 * (w * uv + uuv)
}

/// The distance (mm) at `p`. `k(i, n)`: this node's live parameters from `i`;
/// `child(i, q)`: the distance of child `i` at `q`.
fn formula<'a>(b: &'a Builder, kind: &Kind, p: V<'a>, k: &dyn Fn(u32, u8) -> V<'a>, child: &mut dyn FnMut(usize, V<'a>) -> V<'a>) -> V<'a> {
    match *kind {
        Kind::Sphere => p.length() - k(0, 1),
        Kind::Box => {
            let q = p.abs() - k(0, 3);
            q.max(b.c(0.0)).length() + q.x().max(q.y().max(q.z())).min(b.c(0.0))
        }
        Kind::Cylinder => box2(b, p.xz().length() - k(0, 1), p.y().abs() - k(1, 1) * 0.5),
        Kind::Gyroid { sheet, invert, coords } => {
            let (period, thickness) = (k(0, 1), k(1, 1));
            let freq = 2.0 * PI / period;
            let (m, safety) = match coords {
                0 => (p, b.c(1.0)),
                _ => {
                    let angle = p.z().atan2(p.x());
                    let m = if coords == 1 {
                        b.vec(&[p.xz().length(), angle, p.y()])
                    } else {
                        let r = p.length();
                        b.vec(&[r, angle, (p.y() / (r + 1e-6)).max(b.c(-1.0)).min(b.c(1.0)).acos()])
                    };
                    (m, b.c(1.0).max(1.0 / m.x().max(b.c(1e-3))))
                }
            };
            let q = m * freq;
            let (x, y, z) = (q.x(), q.y(), q.z());
            let val = x.sin() * y.cos() + y.sin() * z.cos() + z.sin() * x.cos();
            let val = if invert { -val } else { val };
            let d = if sheet { val - thickness } else { val.abs() - thickness };
            0.5 * d / (freq * safety)
        }
        Kind::Transform => {
            let (center, q) = (k(0, 3), k(3, 4));
            child(0, rotate(p - center, -q.xyz(), q.w()))
        }
        Kind::Twist { axis } => {
            let (rate, pivot) = (k(0, 1), k(1, 3));
            let q = p - pivot;
            let a = rate * q.at(axis as usize);
            let (c, s) = (a.cos(), a.sin());
            let (i, j) = [(1, 2), (0, 2), (0, 1)][axis as usize];
            let mut v = [q.x(), q.y(), q.z()];
            (v[i], v[j]) = (c * v[i] - s * v[j], s * v[i] + c * v[j]);
            child(0, b.vec(&v) + pivot)
        }
        Kind::Blend(op) => {
            let r = k(0, 1);
            let (d1, d2) = (child(0, p), child(1, p));
            d1.blend(op, d2, r)
        }
        Kind::User(_) => unreachable!("embedded by Tree::emit"),
    }
}
