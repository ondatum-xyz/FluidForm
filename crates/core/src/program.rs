//! The typed program: what a formula is, whoever wrote it.
use crate::ops::Op;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    F32,
    Bool,
    U32,
    I32,
}

/// A scalar (`n == 1`) or a vector of 2 to 4.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Ty {
    pub kind: Kind,
    pub n: u8,
}

impl Ty {
    pub const F32: Ty = Ty { kind: Kind::F32, n: 1 };
    pub const BOOL: Ty = Ty { kind: Kind::Bool, n: 1 };
    pub const U32: Ty = Ty { kind: Kind::U32, n: 1 };
    pub const I32: Ty = Ty { kind: Kind::I32, n: 1 };
    pub fn vec(n: u8) -> Ty {
        Ty { kind: Kind::F32, n }
    }
    pub fn of(self, n: u8) -> Ty {
        Ty { n, ..self }
    }
}

/// An expression of one function, by its place in `Func::exprs`.
pub type Id = u32;

#[derive(Clone, Debug, PartialEq)]
pub enum Expr {
    Const(f64),
    Arg(u32),
    /// A local variable's value where the expression is evaluated.
    Load(u32),
    /// The live parameter at an index: the only way a program reads a number that can change.
    Param(Id),
    /// Componentwise; a scalar operand goes with every component of a vector one.
    Op(Op, Vec<Id>),
    Dot(Id, Id),
    Cross(Id, Id),
    /// The square root of the sum of squares.
    Length(Id),
    /// Components taken from scalars and vectors in turn; one scalar fills them all.
    Vec(Vec<Id>),
    Swizzle(Id, Vec<u8>),
    Call(u32, Vec<Id>),
}

#[derive(Clone, Debug, PartialEq)]
pub enum Stmt {
    Eval(Id),
    Store { var: u32, component: Option<u8>, value: Id },
    If(Id, Vec<Stmt>, Vec<Stmt>),
    Loop { body: Vec<Stmt>, continuing: Vec<Stmt>, break_if: Option<Id> },
    Break,
    Continue,
    Return(Id),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Func {
    pub name: String,
    pub args: Vec<(String, Ty)>,
    pub ret: Ty,
    /// Local variables, zero until stored to.
    pub vars: Vec<(String, Ty)>,
    pub exprs: Vec<(Expr, Ty)>,
    pub body: Vec<Stmt>,
}

/// Functions in call order (a function calls only earlier ones); the last is
/// the formula, `fn(p: vec3<f32>) -> f32`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Program {
    pub funcs: Vec<Func>,
    pub n_params: u32,
}
