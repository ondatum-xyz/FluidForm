//! A user's WGSL, parsed and checked by naga, as a [`Program`].
use crate::ops::Op;
use crate::program::{Expr, Func, Id, Kind, Program, Stmt, Ty};
use naga::{AddressSpace, Expression as E, Handle, Literal, MathFunction as M, Module, Statement as S};
use std::collections::HashMap;

type R<T> = Result<T, String>;

/// `body` is the inside of `fn(p: vec3<f32>) -> f32` and may read `k[i]`, the
/// `n_params` live parameters; `helpers` are functions declared before it.
pub fn parse(body: &str, helpers: &str, n_params: u32) -> R<Program> {
    let text = format!("@group(0) @binding(0) var<storage, read> k: array<f32>;\n{helpers}\nfn ff_formula(p: vec3<f32>) -> f32 {{\n{body}\n}}\n");
    let module = naga::front::wgsl::parse_str(&text).map_err(|e| format!("WGSL: {}", e.emit_to_string(&text)))?;
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
        .validate(&module)
        .map_err(|e| format!("WGSL: {}", e.emit_to_string(&text)))?;
    let mut funcs = vec![];
    let mut index = HashMap::new();
    for (h, f) in module.functions.iter() {
        index.insert(h, funcs.len() as u32);
        let name = f.name.clone().unwrap_or_default();
        funcs.push(Reader { m: &module, f, index: &index }.func().map_err(|e| format!("{name}: {e}"))?);
    }
    let at = funcs.iter().position(|f: &Func| f.name == "ff_formula").ok_or("no formula")?;
    if at + 1 != funcs.len() {
        return Err("the formula is called by a helper".into());
    }
    Ok(Program { funcs, n_params })
}

struct Reader<'a> {
    m: &'a Module,
    f: &'a naga::Function,
    index: &'a HashMap<Handle<naga::Function>, u32>,
}

fn kind(s: naga::Scalar) -> R<Kind> {
    Ok(match (s.kind, s.width) {
        (naga::ScalarKind::Float, 4) => Kind::F32,
        (naga::ScalarKind::Bool, _) => Kind::Bool,
        (naga::ScalarKind::Uint, 4) => Kind::U32,
        (naga::ScalarKind::Sint, 4) => Kind::I32,
        _ => return Err(format!("{s:?} is not supported")),
    })
}

/// Expressions of one naga function, rebuilt as ours; `map` says where each went.
struct Out {
    exprs: Vec<(Expr, Ty)>,
    map: HashMap<Handle<naga::Expression>, Id>,
}

impl Out {
    fn push(&mut self, e: Expr, t: Ty) -> Id {
        self.exprs.push((e, t));
        self.exprs.len() as Id - 1
    }
}

impl Reader<'_> {
    fn ty(&self, h: Handle<naga::Type>) -> R<Ty> {
        match self.m.types[h].inner {
            naga::TypeInner::Scalar(s) => Ok(Ty { kind: kind(s)?, n: 1 }),
            naga::TypeInner::Vector { size, scalar } => Ok(Ty { kind: kind(scalar)?, n: size as u8 }),
            naga::TypeInner::Pointer { .. } => Err("a pointer argument is not supported".into()),
            ref t => Err(format!("{} is not supported", match t {
                naga::TypeInner::Matrix { .. } => "a matrix",
                naga::TypeInner::Array { .. } => "a local array",
                naga::TypeInner::Struct { .. } => "a struct",
                _ => "this type",
            })),
        }
    }

    fn func(&self) -> R<Func> {
        let args = self.f.arguments.iter()
            .map(|a| Ok((a.name.clone().unwrap_or_default(), self.ty(a.ty)?))).collect::<R<Vec<_>>>()?;
        let ret = self.ty(self.f.result.as_ref().ok_or("a function must return a value")?.ty)?;
        let mut out = Out { exprs: vec![], map: HashMap::new() };
        let mut vars = vec![];
        let mut body = vec![];
        for (_, v) in self.f.local_variables.iter() {
            vars.push((v.name.clone().unwrap_or_default(), self.ty(v.ty)?));
            if let Some(init) = v.init {
                let value = self.expr(&mut out, init, &mut body)?;
                body.push(Stmt::Store { var: vars.len() as u32 - 1, component: None, value });
            }
        }
        body.extend(self.block(&mut out, &self.f.body)?);
        Ok(Func { name: self.f.name.clone().unwrap_or_default(), args, ret, vars, exprs: out.exprs, body })
    }

    fn block(&self, out: &mut Out, b: &naga::Block) -> R<Vec<Stmt>> {
        let mut s = vec![];
        for st in b.iter() {
            match st {
                S::Emit(range) => {
                    for h in range.clone() {
                        // A pointer is not a value; it is read through where it is loaded or stored.
                        if self.is_pointer(h) {
                            continue;
                        }
                        let id = self.build(out, h, &mut s)?;
                        out.map.insert(h, id);
                        s.push(Stmt::Eval(id));
                    }
                }
                S::Block(b) => s.extend(self.block(out, b)?),
                S::If { condition, accept, reject } => {
                    let c = self.expr(out, *condition, &mut s)?;
                    let (a, r) = (self.block(out, accept)?, self.block(out, reject)?);
                    s.push(Stmt::If(c, a, r));
                }
                S::Loop { body, continuing, break_if } => {
                    let body = self.block(out, body)?;
                    let mut continuing = self.block(out, continuing)?;
                    let break_if = break_if.map(|b| self.expr(out, b, &mut continuing)).transpose()?;
                    s.push(Stmt::Loop { body, continuing, break_if });
                }
                S::Break => s.push(Stmt::Break),
                S::Continue => s.push(Stmt::Continue),
                S::Return { value: Some(v) } => {
                    let v = self.expr(out, *v, &mut s)?;
                    s.push(Stmt::Return(v));
                }
                S::Store { pointer, value } => {
                    let (var, component) = self.place(*pointer)?;
                    let value = self.expr(out, *value, &mut s)?;
                    s.push(Stmt::Store { var, component, value });
                }
                S::Call { function, arguments, result } => {
                    let args = arguments.iter().map(|a| self.expr(out, *a, &mut s)).collect::<R<Vec<_>>>()?;
                    let f = *self.index.get(function).ok_or("a function is called before it is defined")?;
                    let ret = self.ty(self.m.functions[*function].result.as_ref().ok_or("a call without a result")?.ty)?;
                    let id = out.push(Expr::Call(f, args), ret);
                    if let Some(r) = result {
                        out.map.insert(*r, id);
                    }
                    s.push(Stmt::Eval(id));
                }
                S::Switch { .. } => return Err("switch is not supported".into()),
                _ => return Err("this statement is not supported in a formula".into()),
            }
        }
        Ok(s)
    }

    fn is_pointer(&self, h: Handle<naga::Expression>) -> bool {
        match self.f.expressions[h] {
            E::LocalVariable(_) | E::GlobalVariable(_) => true,
            E::Access { base, .. } | E::AccessIndex { base, .. } => self.is_pointer(base),
            _ => false,
        }
    }

    /// The variable (and component) a pointer names.
    fn place(&self, h: Handle<naga::Expression>) -> R<(u32, Option<u8>)> {
        match self.f.expressions[h] {
            E::LocalVariable(v) => Ok((v.index() as u32, None)),
            E::AccessIndex { base, index } => match self.place(base)? {
                (v, None) => Ok((v, Some(index as u8))),
                _ => Err("nested indexing is not supported".into()),
            },
            E::Access { .. } => Err("a vector component picked by a variable index is not supported".into()),
            _ => Err("only local variables can be stored to".into()),
        }
    }

    /// A naga expression's value: already evaluated, or one of those that need no evaluation.
    fn expr(&self, out: &mut Out, h: Handle<naga::Expression>, s: &mut Vec<Stmt>) -> R<Id> {
        if let Some(&id) = out.map.get(&h) {
            return Ok(id);
        }
        let id = self.build(out, h, s)?;
        if !matches!(self.f.expressions[h], E::Load { .. }) {
            out.map.insert(h, id);
        }
        Ok(id)
    }

    fn constant(&self, out: &mut Out, h: Handle<naga::Expression>) -> R<Id> {
        match &self.m.global_expressions[h] {
            E::Literal(l) => literal(out, *l),
            E::ZeroValue(t) => Ok({ let t = self.ty(*t)?; zero(out, t) }),
            E::Constant(c) => self.constant(out, self.m.constants[*c].init),
            E::Splat { size, value } => {
                let v = self.constant(out, *value)?;
                let t = out.exprs[v as usize].1.of(*size as u8);
                Ok(out.push(Expr::Vec(vec![v]), t))
            }
            E::Compose { ty, components } => {
                let t = self.ty(*ty)?;
                let c = components.iter().map(|c| self.constant(out, *c)).collect::<R<Vec<_>>>()?;
                Ok(out.push(Expr::Vec(c), t))
            }
            _ => Err("this constant is not supported".into()),
        }
    }

    fn build(&self, out: &mut Out, h: Handle<naga::Expression>, s: &mut Vec<Stmt>) -> R<Id> {
        let e = &self.f.expressions[h];
        Ok(match e {
            E::Literal(l) => literal(out, *l)?,
            E::Constant(c) => self.constant(out, self.m.constants[*c].init)?,
            E::ZeroValue(t) => { let t = self.ty(*t)?; zero(out, t) }
            E::FunctionArgument(i) => { let t = self.ty(self.f.arguments[*i as usize].ty)?; out.push(Expr::Arg(*i), t) }
            E::Compose { ty, components } => {
                let t = self.ty(*ty)?;
                let c = self.all(out, components, s)?;
                out.push(Expr::Vec(c), t)
            }
            E::Splat { size, value } => {
                let v = self.expr(out, *value, s)?;
                let t = out.exprs[v as usize].1.of(*size as u8);
                out.push(Expr::Vec(vec![v]), t)
            }
            E::Swizzle { size, vector, pattern } => {
                let v = self.expr(out, *vector, s)?;
                let t = out.exprs[v as usize].1.of(*size as u8);
                out.push(Expr::Swizzle(v, pattern[..*size as usize].iter().map(|c| *c as u8).collect()), t)
            }
            E::AccessIndex { base, index } => {
                let v = self.expr(out, *base, s)?;
                let t = out.exprs[v as usize].1.of(1);
                out.push(Expr::Swizzle(v, vec![*index as u8]), t)
            }
            E::Access { .. } => return Err("a vector component picked by a variable index is not supported".into()),
            E::Load { pointer } => self.load(out, *pointer, s)?,
            E::Unary { op, expr } => {
                let a = self.expr(out, *expr, s)?;
                let t = out.exprs[a as usize].1;
                let o = match op {
                    naga::UnaryOperator::Negate if t.kind == Kind::I32 => {
                        let z = out.push(Expr::Const(0.0), Ty::I32);
                        return Ok(out.push(Expr::Op(Op::ISub, vec![z, a]), t));
                    }
                    naga::UnaryOperator::Negate => Op::Neg,
                    naga::UnaryOperator::LogicalNot => Op::Not,
                    naga::UnaryOperator::BitwiseNot => return Err("~ is not supported".into()),
                };
                out.push(Expr::Op(o, vec![a]), t)
            }
            E::Binary { op, left, right } => {
                let (a, b) = (self.expr(out, *left, s)?, self.expr(out, *right, s)?);
                binary(out, *op, a, b)?
            }
            E::Select { condition, accept, reject } => {
                let v = self.all(out, &[*reject, *accept, *condition], s)?;
                let t = out.exprs[v[0] as usize].1;
                out.push(Expr::Op(Op::Select, v), t)
            }
            E::Relational { fun, argument } => {
                let a = self.expr(out, *argument, s)?;
                let n = out.exprs[a as usize].1.n;
                let o = match fun {
                    naga::RelationalFunction::All => Op::And,
                    naga::RelationalFunction::Any => Op::Or,
                    _ => return Err("isNan and isInf are not supported".into()),
                };
                (1..n).fold(None, |acc, i| {
                    let x = acc.unwrap_or_else(|| out.push(Expr::Swizzle(a, vec![0]), Ty::BOOL));
                    let y = out.push(Expr::Swizzle(a, vec![i]), Ty::BOOL);
                    Some(out.push(Expr::Op(o, vec![x, y]), Ty::BOOL))
                }).unwrap_or(a)
            }
            E::Math { fun, arg, arg1, arg2, arg3: _ } => {
                let mut v = vec![self.expr(out, *arg, s)?];
                for a in [arg1, arg2].into_iter().flatten() {
                    v.push(self.expr(out, *a, s)?);
                }
                math(out, *fun, &v)?
            }
            E::Bitcast { .. } => return Err("bitcast is not supported (the CPU works in f64)".into()),
            E::As { expr, target } => {
                let a = self.expr(out, *expr, s)?;
                let t = out.exprs[a as usize].1;
                let to = kind(*target)?;
                let o = match to {
                    Kind::U32 => Op::ToU32,
                    Kind::I32 => Op::ToI32,
                    Kind::F32 => Op::Copy,
                    Kind::Bool => {
                        let z = out.push(Expr::Const(0.0), t.of(1));
                        return Ok(out.push(Expr::Op(Op::Ne, vec![a, z]), Ty { kind: Kind::Bool, n: t.n }));
                    }
                };
                out.push(Expr::Op(o, vec![a]), Ty { kind: to, n: t.n })
            }
            _ => return Err(format!("{} is not supported in a formula", name_of(e))),
        })
    }

    fn all(&self, out: &mut Out, hs: &[Handle<naga::Expression>], s: &mut Vec<Stmt>) -> R<Vec<Id>> {
        hs.iter().map(|h| self.expr(out, *h, s)).collect()
    }

    fn load(&self, out: &mut Out, pointer: Handle<naga::Expression>, s: &mut Vec<Stmt>) -> R<Id> {
        let index = match self.f.expressions[pointer] {
            E::Access { base, index } => Some((base, self.expr(out, index, s)?)),
            E::AccessIndex { base, index } => Some((base, out.push(Expr::Const(index as f64), Ty::U32))),
            _ => None,
        };
        if let Some((base, i)) = index {
            if let E::GlobalVariable(g) = self.f.expressions[base] {
                if !matches!(self.m.global_variables[g].space, AddressSpace::Storage { .. }) {
                    return Err("a module-scope variable is not supported".into());
                }
                return Ok(out.push(Expr::Param(i), Ty::F32));
            }
        }
        let (var, c) = self.place(pointer)?;
        let h = self.f.local_variables.iter().nth(var as usize).unwrap().1.ty;
        let t = self.ty(h)?;
        let v = out.push(Expr::Load(var), t);
        Ok(match c {
            None => v,
            Some(c) => {
                s.push(Stmt::Eval(v));
                out.push(Expr::Swizzle(v, vec![c]), t.of(1))
            }
        })
    }
}

fn name_of(e: &naga::Expression) -> String {
    let d = format!("{e:?}");
    d.split([' ', '(', '{']).next().unwrap_or("this").to_string()
}

fn literal(out: &mut Out, l: Literal) -> R<Id> {
    let (v, t) = match l {
        Literal::F32(x) => (x as f64, Ty::F32),
        Literal::U32(x) => (x as f64, Ty::U32),
        Literal::I32(x) => (x as f64, Ty::I32),
        Literal::Bool(x) => (x as u8 as f64, Ty::BOOL),
        Literal::AbstractFloat(x) => (x as f32 as f64, Ty::F32),
        Literal::AbstractInt(x) => (x as f64, Ty::I32),
        _ => return Err(format!("{l:?} is not supported")),
    };
    Ok(out.push(Expr::Const(v), t))
}

fn zero(out: &mut Out, t: Ty) -> Id {
    let z = out.push(Expr::Const(0.0), t.of(1));
    if t.n == 1 { z } else { out.push(Expr::Vec(vec![z]), t) }
}

fn binary(out: &mut Out, op: naga::BinaryOperator, a: Id, b: Id) -> R<Id> {
    use naga::BinaryOperator as B;
    let (ta, tb) = (out.exprs[a as usize].1, out.exprs[b as usize].1);
    let n = ta.n.max(tb.n);
    let k = ta.kind;
    let int = |f: Op, u: Op, i: Op| match k { Kind::U32 => u, Kind::I32 => i, _ => f };
    let (o, t) = match op {
        B::Add => (int(Op::Add, Op::UAdd, Op::IAdd), k),
        B::Subtract => (int(Op::Sub, Op::USub, Op::ISub), k),
        B::Multiply => (int(Op::Mul, Op::UMul, Op::IMul), k),
        B::Divide => (int(Op::Div, Op::UDiv, Op::IDiv), k),
        B::Modulo if k == Kind::F32 => {
            // WGSL: a - b * trunc(a / b)
            let t = ta.of(n);
            let q = out.push(Expr::Op(Op::Div, vec![a, b]), t);
            let q = out.push(Expr::Op(Op::Trunc, vec![q]), t);
            let q = out.push(Expr::Op(Op::Mul, vec![b, q]), t);
            return Ok(out.push(Expr::Op(Op::Sub, vec![a, q]), t));
        }
        B::Modulo => (int(Op::URem, Op::URem, Op::IRem), k),
        B::Equal => (Op::Eq, Kind::Bool),
        B::NotEqual => (Op::Ne, Kind::Bool),
        B::Less => (Op::Lt, Kind::Bool),
        B::LessEqual => (Op::Le, Kind::Bool),
        B::Greater => (Op::Gt, Kind::Bool),
        B::GreaterEqual => (Op::Ge, Kind::Bool),
        B::LogicalAnd => (Op::And, Kind::Bool),
        B::LogicalOr => (Op::Or, Kind::Bool),
        B::And => (if k == Kind::Bool { Op::And } else { Op::BitAnd }, k),
        B::InclusiveOr => (if k == Kind::Bool { Op::Or } else { Op::BitOr }, k),
        B::ExclusiveOr => (Op::BitXor, k),
        B::ShiftLeft if k == Kind::U32 => (Op::Shl, k),
        B::ShiftRight if k == Kind::U32 => (Op::Shr, k),
        _ => return Err(format!("{op:?} on {k:?} is not supported")),
    };
    Ok(out.push(Expr::Op(o, vec![a, b]), Ty { kind: t, n }))
}

fn math(out: &mut Out, fun: M, v: &[Id]) -> R<Id> {
    let t = out.exprs[v[0] as usize].1;
    let wide = v.iter().map(|i| out.exprs[*i as usize].1.n).max().unwrap();
    let t = t.of(wide);
    let f = |out: &mut Out, o: Op, a: &[Id]| out.push(Expr::Op(o, a.to_vec()), t);
    let c = |out: &mut Out, x: f64| out.push(Expr::Const(x), t.of(1));
    let simple = match fun {
        M::Abs => Some(Op::Abs), M::Min => Some(Op::Min), M::Max => Some(Op::Max), M::Cos => Some(Op::Cos),
        M::Sin => Some(Op::Sin), M::Tan => Some(Op::Tan), M::Acos => Some(Op::Acos), M::Asin => Some(Op::Asin),
        M::Atan => Some(Op::Atan), M::Atan2 => Some(Op::Atan2), M::Ceil => Some(Op::Ceil), M::Floor => Some(Op::Floor),
        M::Round => Some(Op::RoundEven), M::Trunc => Some(Op::Trunc), M::Exp => Some(Op::Exp), M::Log => Some(Op::Log),
        M::Pow => Some(Op::Pow), M::Sign => Some(Op::Sign), M::Sqrt => Some(Op::Sqrt),
        _ => None,
    };
    if let Some(o) = simple {
        return Ok(f(out, o, v));
    }
    Ok(match fun {
        M::Clamp => { let x = f(out, Op::Max, &v[..2]); f(out, Op::Min, &[x, v[2]]) }
        M::Saturate => { let (z, o) = (c(out, 0.0), c(out, 1.0)); let x = f(out, Op::Max, &[v[0], z]); f(out, Op::Min, &[x, o]) }
        M::Fract => { let x = f(out, Op::Floor, v); f(out, Op::Sub, &[v[0], x]) }
        M::InverseSqrt => { let x = f(out, Op::Sqrt, v); let o = c(out, 1.0); f(out, Op::Div, &[o, x]) }
        M::Fma => { let x = f(out, Op::Mul, &v[..2]); f(out, Op::Add, &[x, v[2]]) }
        M::Mix => {
            let o = c(out, 1.0);
            let r = f(out, Op::Sub, &[o, v[2]]);
            let (a, b) = (f(out, Op::Mul, &[v[0], r]), f(out, Op::Mul, &[v[1], v[2]]));
            f(out, Op::Add, &[a, b])
        }
        M::Step => { let g = f(out, Op::Ge, &[v[1], v[0]]); let (z, o) = (c(out, 0.0), c(out, 1.0)); f(out, Op::Select, &[z, o, g]) }
        M::SmoothStep => {
            let (z, o, two, three) = (c(out, 0.0), c(out, 1.0), c(out, 2.0), c(out, 3.0));
            let (n, d) = (f(out, Op::Sub, &[v[2], v[0]]), f(out, Op::Sub, &[v[1], v[0]]));
            let q = f(out, Op::Div, &[n, d]);
            let q = f(out, Op::Max, &[q, z]);
            let q = f(out, Op::Min, &[q, o]);
            let w = f(out, Op::Mul, &[two, q]);
            let w = f(out, Op::Sub, &[three, w]);
            let q2 = f(out, Op::Mul, &[q, q]);
            f(out, Op::Mul, &[q2, w])
        }
        M::Dot => out.push(Expr::Dot(v[0], v[1]), t.of(1)),
        M::Cross => out.push(Expr::Cross(v[0], v[1]), t),
        M::Length if t.n == 1 => f(out, Op::Abs, v),
        M::Length => length(out, v[0]),
        M::Distance if t.n == 1 => { let d = f(out, Op::Sub, v); f(out, Op::Abs, &[d]) }
        M::Distance => { let d = f(out, Op::Sub, v); length(out, d) }
        M::Normalize => { let l = length(out, v[0]); f(out, Op::Div, &[v[0], l]) }
        _ => return Err(format!("{fun:?} is not supported")),
    })
}

/// A user's `length` is the square root of the squares in every size.
/// `Expr::Length` is the library's, whose vec2 is NumPy's slower, exact `hypot`.
fn length(out: &mut Out, v: Id) -> Id {
    let d = out.push(Expr::Dot(v, v), Ty::F32);
    out.push(Expr::Op(Op::Sqrt, vec![d]), Ty::F32)
}
