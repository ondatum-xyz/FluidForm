//! Writing a formula with Rust operators. Nothing is computed: each operator
//! adds an expression to the [`Func`] being built.
use crate::ops::Op;
use crate::program::{Expr, Func, Id, Stmt, Ty};
use std::cell::RefCell;

pub struct Builder {
    f: RefCell<Func>,
}

/// A scalar or vector f32 in the function being built.
#[derive(Clone, Copy)]
pub struct V<'a> {
    b: &'a Builder,
    id: Id,
    n: u8,
}

impl Builder {
    pub fn new(name: &str) -> Self {
        let args = vec![("p".to_string(), Ty::vec(3))];
        Builder { f: RefCell::new(Func { name: name.into(), args, ret: Ty::F32, vars: vec![], exprs: vec![], body: vec![] }) }
    }

    fn push(&self, e: Expr, n: u8) -> V<'_> {
        let mut f = self.f.borrow_mut();
        let id = f.exprs.len() as Id;
        let named = !matches!(e, Expr::Const(_) | Expr::Arg(_));
        f.exprs.push((e, Ty::vec(n)));
        if named {
            f.body.push(Stmt::Eval(id));
        }
        V { b: self, id, n }
    }

    pub fn point(&self) -> V<'_> {
        self.push(Expr::Arg(0), 3)
    }

    pub fn c(&self, v: f64) -> V<'_> {
        self.push(Expr::Const(v), 1)
    }

    /// Live parameters `at .. at + n`, as one value.
    pub fn param(&self, at: u32, n: u8) -> V<'_> {
        let v: Vec<V> = (0..n as u32).map(|i| {
            let id = {
                let mut f = self.f.borrow_mut();
                f.exprs.push((Expr::Const((at + i) as f64), Ty::U32));
                f.exprs.len() as Id - 1
            };
            self.push(Expr::Param(id), 1)
        }).collect();
        if n == 1 { v[0] } else { self.vec(&v) }
    }

    pub fn vec(&self, v: &[V]) -> V<'_> {
        self.push(Expr::Vec(v.iter().map(|v| v.id).collect()), v.iter().map(|v| v.n).sum())
    }

    pub fn call<'a>(&'a self, f: u32, p: V<'a>) -> V<'a> {
        self.push(Expr::Call(f, vec![p.id]), 1)
    }

    pub fn finish(self, result: Id) -> Func {
        let mut f = self.f.into_inner();
        f.body.push(Stmt::Return(result));
        f
    }
}

impl<'a> V<'a> {
    pub fn id(self) -> Id {
        self.id
    }
    pub fn c(self, v: f64) -> V<'a> {
        self.b.c(v)
    }
    fn op(self, op: Op, rest: &[V<'a>]) -> V<'a> {
        let ids = std::iter::once(self.id).chain(rest.iter().map(|v| v.id)).collect();
        self.b.push(Expr::Op(op, ids), rest.iter().map(|v| v.n).fold(self.n, u8::max))
    }
    fn pick(self, c: &[u8]) -> V<'a> {
        self.b.push(Expr::Swizzle(self.id, c.to_vec()), c.len() as u8)
    }
    pub fn at(self, i: usize) -> V<'a> {
        self.pick(&[i as u8])
    }
    pub fn x(self) -> V<'a> { self.pick(&[0]) }
    pub fn y(self) -> V<'a> { self.pick(&[1]) }
    pub fn z(self) -> V<'a> { self.pick(&[2]) }
    pub fn w(self) -> V<'a> { self.pick(&[3]) }
    pub fn xz(self) -> V<'a> { self.pick(&[0, 2]) }
    pub fn xyz(self) -> V<'a> { self.pick(&[0, 1, 2]) }
    pub fn abs(self) -> V<'a> { self.op(Op::Abs, &[]) }
    pub fn sin(self) -> V<'a> { self.op(Op::Sin, &[]) }
    pub fn cos(self) -> V<'a> { self.op(Op::Cos, &[]) }
    pub fn acos(self) -> V<'a> { self.op(Op::Acos, &[]) }
    pub fn atan2(self, x: V<'a>) -> V<'a> { self.op(Op::Atan2, &[x]) }
    pub fn min(self, o: V<'a>) -> V<'a> { self.op(Op::Min, &[o]) }
    pub fn max(self, o: V<'a>) -> V<'a> { self.op(Op::Max, &[o]) }
    pub fn length(self) -> V<'a> { self.b.push(Expr::Length(self.id), 1) }
    pub fn cross(self, o: V<'a>) -> V<'a> { self.b.push(Expr::Cross(self.id, o.id), 3) }
    /// A smooth blend, kept as one instruction.
    pub fn blend(self, op: Op, o: V<'a>, k: V<'a>) -> V<'a> {
        self.op(op, &[o, k])
    }
}

macro_rules! operators {
    ($($t:ident $f:ident $o:ident;)*) => {$(
        impl<'a> std::ops::$t for V<'a> {
            type Output = V<'a>;
            fn $f(self, o: V<'a>) -> V<'a> { self.op(Op::$o, &[o]) }
        }
        impl<'a> std::ops::$t<f64> for V<'a> {
            type Output = V<'a>;
            fn $f(self, o: f64) -> V<'a> { let o = self.c(o); self.op(Op::$o, &[o]) }
        }
        impl<'a> std::ops::$t<V<'a>> for f64 {
            type Output = V<'a>;
            fn $f(self, o: V<'a>) -> V<'a> { o.c(self).op(Op::$o, &[o]) }
        }
    )*};
}
operators! { Add add Add; Sub sub Sub; Mul mul Mul; Div div Div; }

impl<'a> std::ops::Neg for V<'a> {
    type Output = V<'a>;
    fn neg(self) -> V<'a> { self.op(Op::Neg, &[]) }
}
