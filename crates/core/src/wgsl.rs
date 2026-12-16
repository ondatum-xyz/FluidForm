//! A [`Program`] as WGSL. The text comes from the structure alone: parameters
//! are read from the buffer `k`, so changing one changes nothing here.
use crate::ops::{blend, Op, Real};
use crate::program::{Expr, Func, Id, Kind, Program, Stmt, Ty};
use std::collections::HashSet;
use std::fmt::Write;

/// Functions ending in `fn ff_shape(p: vec3<f32>) -> f32`, which read the
/// parameters from `k: array<f32>`, for the caller to declare.
pub fn emit(p: &Program) -> String {
    let mut s = String::new();
    let mut blends: Vec<Op> = p.funcs.iter().flat_map(|f| &f.exprs).filter_map(|e| match e.0 {
        Expr::Op(o @ (Op::Union | Op::Subtract | Op::Intersect), _) => Some(o),
        _ => None,
    }).collect();
    blends.sort();
    blends.dedup();
    for op in blends {
        BLEND.with(|lines| lines.borrow_mut().clear());
        let r = blend(op, Sym::name("d1"), Sym::name("d2"), Sym::name("k"));
        let lines = BLEND.with(|l| l.borrow().clone());
        let body: String = lines.iter().enumerate().map(|(i, l)| format!("    let t{i} = {l};\n")).collect();
        writeln!(s, "fn {}(d1: f32, d2: f32, k: f32) -> f32 {{\n{body}    return {};\n}}\n", blend_name(op), r.text()).unwrap();
    }
    for (i, f) in p.funcs.iter().enumerate() {
        let name = if i + 1 == p.funcs.len() { "ff_shape".to_string() } else { format!("ff_{i}") };
        Printer { f, named: HashSet::new(), s: &mut s }.func(&name);
    }
    s
}

fn blend_name(op: Op) -> &'static str {
    match op {
        Op::Union => "ff_union",
        Op::Subtract => "ff_subtract",
        _ => "ff_intersect",
    }
}

// The blend's one definition (`ops::blend`), run on names instead of numbers.
thread_local!(static BLEND: std::cell::RefCell<Vec<String>> = const { std::cell::RefCell::new(vec![]) });

#[derive(Clone, Copy)]
enum Sym {
    Name(&'static str),
    Line(usize),
    Const(f64),
}

impl Sym {
    fn name(s: &'static str) -> Sym {
        Sym::Name(s)
    }
    fn text(self) -> String {
        match self {
            Sym::Name(s) => s.into(),
            Sym::Line(i) => format!("t{i}"),
            Sym::Const(v) => number(v),
        }
    }
    fn line(s: String) -> Sym {
        BLEND.with(|l| {
            l.borrow_mut().push(s);
            Sym::Line(l.borrow().len() - 1)
        })
    }
}

impl Real for Sym {
    fn c(self, v: f64) -> Sym { Sym::Const(v) }
    fn add(self, o: Sym) -> Sym { Sym::line(format!("{} + {}", self.text(), o.text())) }
    fn sub(self, o: Sym) -> Sym { Sym::line(format!("{} - {}", self.text(), o.text())) }
    fn mul(self, o: Sym) -> Sym { Sym::line(format!("{} * {}", self.text(), o.text())) }
    fn div(self, o: Sym) -> Sym { Sym::line(format!("{} / {}", self.text(), o.text())) }
    fn neg(self) -> Sym { Sym::line(format!("-{}", self.text())) }
    fn min(self, o: Sym) -> Sym { Sym::line(format!("min({}, {})", self.text(), o.text())) }
    fn max(self, o: Sym) -> Sym { Sym::line(format!("max({}, {})", self.text(), o.text())) }
    fn if_positive(self, a: Sym, b: Sym) -> Sym {
        Sym::line(format!("select({}, {}, {} > 0.0f)", b.text(), a.text(), self.text()))
    }
}

fn number(v: f64) -> String {
    let v = (v as f32).clamp(f32::MIN, f32::MAX);
    format!("{v:?}f")
}

fn ty(t: Ty) -> String {
    let k = match t.kind {
        Kind::F32 => "f32",
        Kind::Bool => "bool",
        Kind::U32 => "u32",
        Kind::I32 => "i32",
    };
    if t.n == 1 { k.into() } else { format!("vec{}<{k}>", t.n) }
}

struct Printer<'a> {
    f: &'a Func,
    named: HashSet<Id>,
    s: &'a mut String,
}

impl Printer<'_> {
    fn func(&mut self, name: &str) {
        let args: Vec<String> = self.f.args.iter().enumerate().map(|(i, a)| format!("a{i}: {}", ty(a.1))).collect();
        writeln!(self.s, "fn {name}({}) -> {} {{", args.join(", "), ty(self.f.ret)).unwrap();
        for (i, v) in self.f.vars.iter().enumerate() {
            writeln!(self.s, "    var x{i}: {};", ty(v.1)).unwrap();
        }
        self.list(&self.f.body, 1);
        self.s.push_str("}\n\n");
    }

    fn list(&mut self, b: &[Stmt], depth: usize) {
        let pad = "    ".repeat(depth);
        for st in b {
            match st {
                Stmt::Eval(e) => {
                    if matches!(self.f.exprs[*e as usize].0, Expr::Const(_) | Expr::Arg(_)) {
                        continue;
                    }
                    let t = self.make(*e);
                    writeln!(self.s, "{pad}let v{e} = {t};").unwrap();
                    self.named.insert(*e);
                }
                Stmt::Store { var, component, value } => {
                    let c = component.map(|c| format!(".{}", ["x", "y", "z", "w"][c as usize])).unwrap_or_default();
                    let t = self.text(*value);
                    writeln!(self.s, "{pad}x{var}{c} = {t};").unwrap();
                }
                Stmt::If(c, a, b) => {
                    let t = self.text(*c);
                    writeln!(self.s, "{pad}if ({t}) {{").unwrap();
                    self.list(a, depth + 1);
                    if !b.is_empty() {
                        writeln!(self.s, "{pad}}} else {{").unwrap();
                        self.list(b, depth + 1);
                    }
                    writeln!(self.s, "{pad}}}").unwrap();
                }
                Stmt::Loop { body, continuing, break_if } => {
                    writeln!(self.s, "{pad}loop {{").unwrap();
                    self.list(body, depth + 1);
                    writeln!(self.s, "{pad}    continuing {{").unwrap();
                    self.list(continuing, depth + 2);
                    if let Some(c) = break_if {
                        let t = self.text(*c);
                        writeln!(self.s, "{pad}        break if ({t});").unwrap();
                    }
                    writeln!(self.s, "{pad}    }}\n{pad}}}").unwrap();
                }
                Stmt::Break => writeln!(self.s, "{pad}break;").unwrap(),
                Stmt::Continue => writeln!(self.s, "{pad}continue;").unwrap(),
                Stmt::Return(v) => {
                    let t = self.text(*v);
                    writeln!(self.s, "{pad}return {t};").unwrap();
                }
            }
        }
    }

    fn text(&self, e: Id) -> String {
        if self.named.contains(&e) { format!("v{e}") } else { self.make(e) }
    }

    fn make(&self, e: Id) -> String {
        let (x, t) = &self.f.exprs[e as usize];
        let all = |v: &[Id]| v.iter().map(|i| self.text(*i)).collect::<Vec<_>>().join(", ");
        match x {
            Expr::Const(v) => match t.kind {
                Kind::F32 => number(*v),
                Kind::Bool => (*v != 0.0).to_string(),
                Kind::U32 => format!("{}u", *v as u32),
                Kind::I32 if *v < 0.0 => format!("i32({})", *v as i64),
                Kind::I32 => format!("{}i", *v as i32),
            },
            Expr::Arg(i) => format!("a{i}"),
            Expr::Load(v) => format!("x{v}"),
            Expr::Param(i) => format!("k[{}]", self.text(*i)),
            Expr::Dot(a, b) => format!("dot({}, {})", self.text(*a), self.text(*b)),
            Expr::Cross(a, b) => format!("cross({}, {})", self.text(*a), self.text(*b)),
            Expr::Length(a) => format!("length({})", self.text(*a)),
            Expr::Vec(v) => format!("{}({})", ty(*t), all(v)),
            Expr::Swizzle(a, c) => format!("{}.{}", self.text(*a), c.iter().map(|c| ["x", "y", "z", "w"][*c as usize]).collect::<String>()),
            Expr::Call(f, v) => format!("ff_{f}({})", all(v)),
            Expr::Op(op, v) => self.op(*op, v, *t),
        }
    }

    fn op(&self, op: Op, v: &[Id], t: Ty) -> String {
        // Functions and comparisons need operands of one size; WGSL widens a
        // scalar only for arithmetic.
        let n = v.iter().map(|i| self.f.exprs[*i as usize].1.n).max().unwrap();
        let a: Vec<String> = v.iter().map(|i| {
            let k = self.f.exprs[*i as usize].1;
            if k.n == 1 && n > 1 { format!("{}({})", ty(k.of(n)), self.text(*i)) } else { self.text(*i) }
        }).collect();
        let all = a.join(", ");
        let infix = |o: &str| format!("({} {o} {})", a[0], a[1]);
        let call = |f: &str| format!("{f}({all})");
        match op {
            Op::Copy => format!("{}({})", ty(t), a[0]),
            Op::ToU32 | Op::ToI32 => format!("{}({})", ty(t), a[0]),
            Op::Neg => format!("(-{})", a[0]),
            Op::Not => format!("(!{})", a[0]),
            Op::Abs => call("abs"),
            Op::Sqrt => call("sqrt"),
            Op::Sin => call("sin"),
            Op::Cos => call("cos"),
            Op::Tan => call("tan"),
            Op::Asin => call("asin"),
            Op::Acos => call("acos"),
            Op::Atan => call("atan"),
            Op::Exp => call("exp"),
            Op::Log => call("log"),
            Op::Floor => call("floor"),
            Op::Ceil => call("ceil"),
            Op::Trunc => call("trunc"),
            Op::RoundEven => call("round"),
            Op::Sign => call("sign"),
            Op::Min => call("min"),
            Op::Max => call("max"),
            Op::Atan2 => call("atan2"),
            Op::Pow => call("pow"),
            Op::Hypot => format!("length(vec2<f32>({all}))"),
            Op::Select => call("select"),
            Op::Union | Op::Subtract | Op::Intersect => call(blend_name(op)),
            Op::Add | Op::UAdd | Op::IAdd => infix("+"),
            Op::Sub | Op::USub | Op::ISub => infix("-"),
            Op::Mul | Op::UMul | Op::IMul => infix("*"),
            Op::Div | Op::UDiv | Op::IDiv => infix("/"),
            Op::URem | Op::IRem => infix("%"),
            Op::Lt => infix("<"),
            Op::Le => infix("<="),
            Op::Gt => infix(">"),
            Op::Ge => infix(">="),
            Op::Eq => infix("=="),
            Op::Ne => infix("!="),
            // Both sides are already values; & and | also take vectors.
            Op::And | Op::BitAnd => infix("&"),
            Op::Or | Op::BitOr => infix("|"),
            Op::BitXor => infix("^"),
            Op::Shl => infix("<<"),
            Op::Shr => infix(">>"),
        }
    }
}
