//! [`Program`] to [`Flat`]: calls inlined, vectors split into scalars, variables
//! replaced by single-assignment registers, and control flow reduced to If and
//! Loop. Both evaluators (f64 lanes and intervals) run what comes out.
use crate::ops::{self, Op};
use crate::program::{Expr, Func, Id, Program, Stmt};
use std::collections::HashMap;

pub type Reg = u32;

#[derive(Clone, Debug, PartialEq)]
pub enum Node {
    /// Unused operands repeat the first.
    Op { op: Op, dst: Reg, args: [Reg; 3] },
    Param { dst: Reg, index: Reg },
    /// `merge`: (result, its value after `then`, its value after `other`)
    If { cond: Reg, then: Vec<Node>, other: Vec<Node>, merge: Vec<[Reg; 3]> },
    /// ```text
    /// carried = init; loop { body; if brk { out = value; leave } next; carried = step }
    /// ```
    Loop { init: Vec<[Reg; 2]>, body: Vec<Node>, brk: Reg, out: Vec<[Reg; 2]>, next: Vec<Node>, step: Vec<[Reg; 2]> },
}

/// Registers 0, 1, 2 hold the point.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Flat {
    pub nodes: Vec<Node>,
    pub consts: Vec<(Reg, f64)>,
    pub n_regs: u32,
    pub n_params: u32,
    pub result: Reg,
}

// ---------------------------------------------------------------- control flow

/// Statements after `break`, `continue` and `return` have become flags.
enum Tidy {
    Eval(Id),
    Store { var: u32, component: Option<u8>, value: Id },
    Flag(u32, bool),
    If(Cond, Vec<Tidy>, Vec<Tidy>),
    Loop { body: Vec<Tidy>, next: Vec<Tidy>, brk: u32 },
}

enum Cond {
    Expr(Id),
    Var(u32),
}

#[derive(Clone, Copy, PartialEq)]
enum Leaves {
    Never,
    Maybe,
    Always,
}

struct Tidier {
    n_vars: u32,
    ret: u32,
    done: u32,
}

#[derive(Clone, Copy)]
struct Level {
    /// Set when the enclosing loop must stop; None outside loops.
    brk: Option<u32>,
    /// Set by anything that skips the statements after it.
    skip: u32,
}

fn returns(s: &[Stmt]) -> bool {
    s.iter().any(|s| match s {
        Stmt::Return(_) => true,
        Stmt::If(_, a, b) => returns(a) || returns(b),
        Stmt::Loop { body, .. } => returns(body),
        _ => false,
    })
}

impl Tidier {
    fn var(&mut self) -> u32 {
        self.n_vars += 1;
        self.n_vars - 1
    }

    fn list(&mut self, s: &[Stmt], at: Level) -> (Vec<Tidy>, Leaves) {
        let mut out = vec![];
        let rest_is = |l| if l == Leaves::Always { Leaves::Always } else { Leaves::Maybe };
        for (i, st) in s.iter().enumerate() {
            let rest = &s[i + 1..];
            match st {
                Stmt::Eval(e) => out.push(Tidy::Eval(*e)),
                Stmt::Store { var, component, value } => {
                    out.push(Tidy::Store { var: *var, component: *component, value: *value })
                }
                Stmt::Return(v) => {
                    out.push(Tidy::Store { var: self.ret, component: None, value: *v });
                    out.push(Tidy::Flag(self.done, true));
                    out.extend(at.brk.map(|b| Tidy::Flag(b, true)));
                    out.push(Tidy::Flag(at.skip, true));
                    return (out, Leaves::Always);
                }
                Stmt::Break => {
                    out.push(Tidy::Flag(at.brk.expect("break outside a loop"), true));
                    out.push(Tidy::Flag(at.skip, true));
                    return (out, Leaves::Always);
                }
                Stmt::Continue => {
                    out.push(Tidy::Flag(at.skip, true));
                    return (out, Leaves::Always);
                }
                Stmt::If(c, a, b) => {
                    let (ta, la) = self.list(a, at);
                    let (tb, lb) = self.list(b, at);
                    let joined = |x: &[Stmt]| [x, rest].concat();
                    match (la, lb) {
                        (Leaves::Never, Leaves::Never) => out.push(Tidy::If(Cond::Expr(*c), ta, tb)),
                        (Leaves::Always, Leaves::Always) => {
                            out.push(Tidy::If(Cond::Expr(*c), ta, tb));
                            return (out, Leaves::Always);
                        }
                        (Leaves::Always, _) => {
                            let (t, l) = self.list(&joined(b), at);
                            out.push(Tidy::If(Cond::Expr(*c), ta, t));
                            return (out, rest_is(l));
                        }
                        (_, Leaves::Always) => {
                            let (t, l) = self.list(&joined(a), at);
                            out.push(Tidy::If(Cond::Expr(*c), t, tb));
                            return (out, rest_is(l));
                        }
                        _ => {
                            out.push(Tidy::If(Cond::Expr(*c), ta, tb));
                            let (t, l) = self.list(rest, at);
                            out.push(Tidy::If(Cond::Var(at.skip), vec![], t));
                            return (out, rest_is(l));
                        }
                    }
                }
                Stmt::Loop { body, continuing, break_if } => {
                    let inner = Level { brk: Some(self.var()), skip: self.var() };
                    let brk = inner.brk.unwrap();
                    let (mut b, _) = self.list(body, inner);
                    let (mut next, _) = self.list(continuing, inner);
                    if let Some(c) = break_if {
                        let stop = self.var();
                        out.push(Tidy::Flag(stop, false));
                        b = vec![Tidy::If(Cond::Var(stop), vec![Tidy::Flag(brk, true)], b)];
                        next.push(Tidy::Store { var: stop, component: None, value: *c });
                    }
                    b.insert(0, Tidy::Flag(inner.skip, false));
                    out.push(Tidy::Flag(brk, false));
                    out.push(Tidy::Loop { body: b, next, brk });
                    if returns(body) {
                        let mut leave: Vec<_> = at.brk.map(|b| Tidy::Flag(b, true)).into_iter().collect();
                        leave.push(Tidy::Flag(at.skip, true));
                        let (t, l) = self.list(rest, at);
                        out.push(Tidy::If(Cond::Var(self.done), leave, t));
                        return (out, rest_is(l));
                    }
                }
            }
        }
        (out, Leaves::Never)
    }
}

// -------------------------------------------------------------------- registers

type Vals = Vec<Reg>;

struct Tidied {
    body: Vec<Tidy>,
    /// Components of each variable, the program's own first.
    sizes: Vec<u8>,
    ret: u32,
}

#[derive(Clone)]
struct Env {
    args: Vec<Vals>,
    seen: HashMap<Id, Vals>,
    vars: Vec<Vals>,
}

struct Lower<'a> {
    p: &'a Program,
    tidied: Vec<Tidied>,
    nodes: Vec<Node>,
    n: u32,
    consts: HashMap<u64, Reg>,
    value: HashMap<Reg, f64>,
    known: HashMap<(Option<Op>, [Reg; 3]), Reg>,
    log: Vec<(Option<Op>, [Reg; 3])>,
}

pub fn lower(p: &Program) -> Flat {
    let tidied = p.funcs.iter().map(|f| {
        let n = f.vars.len() as u32;
        let mut t = Tidier { n_vars: n + 2, ret: n, done: n + 1 };
        let skip = t.var();
        let (body, _) = t.list(&f.body, Level { brk: None, skip });
        let mut sizes: Vec<u8> = f.vars.iter().map(|v| v.1.n).collect();
        sizes.push(f.ret.n);
        sizes.resize(t.n_vars as usize, 1);
        Tidied { body, sizes, ret: n }
    }).collect();
    let mut l = Lower {
        p, tidied, nodes: vec![], n: 3, consts: HashMap::new(), value: HashMap::new(), known: HashMap::new(), log: vec![],
    };
    let result = l.call(p.funcs.len() - 1, vec![vec![0, 1, 2]])[0];
    let mut f = Flat { nodes: l.nodes, consts: vec![], n_regs: l.n, n_params: p.n_params, result };
    let mut consts: Vec<_> = l.value.into_iter().collect();
    consts.sort_by_key(|c| c.0);
    f.consts = consts;
    prune(&mut f);
    f
}

impl Lower<'_> {
    fn reg(&mut self) -> Reg {
        self.n += 1;
        self.n - 1
    }

    fn c(&mut self, v: f64) -> Reg {
        if let Some(&r) = self.consts.get(&v.to_bits()) {
            return r;
        }
        let r = self.reg();
        self.consts.insert(v.to_bits(), r);
        self.value.insert(r, v);
        r
    }

    fn op(&mut self, op: Op, a: &[Reg]) -> Reg {
        let k: Vec<Option<f64>> = a.iter().map(|r| self.value.get(r).copied()).collect();
        if op == Op::Copy {
            return a[0];
        }
        if let Some(k) = k.iter().copied().collect::<Option<Vec<f64>>>() {
            return self.c(match op.arity() {
                1 => ops::op1(op, k[0]),
                2 => ops::op2(op, k[0], k[1]),
                _ => ops::op3(op, k[0], k[1], k[2]),
            });
        }
        if op == Op::Select {
            match k[2] {
                _ if a[0] == a[1] => return a[0],
                Some(c) => return if c != 0.0 { a[1] } else { a[0] },
                None => {}
            }
        }
        if (op == Op::Mul && k[1] == Some(1.0)) || (op == Op::Div && k[1] == Some(1.0)) {
            return a[0];
        }
        if op == Op::Mul && k[0] == Some(1.0) {
            return a[1];
        }
        let args = [a[0], *a.get(1).unwrap_or(&a[0]), *a.get(2).unwrap_or(&a[0])];
        let mut key = (Some(op), args);
        if matches!(op, Op::Add | Op::Mul) && args[1] < args[0] {
            key.1 = [args[1], args[0], args[1]];
        } else if matches!(op, Op::Add | Op::Mul) {
            key.1 = [args[0], args[1], args[0]];
        }
        if let Some(&r) = self.known.get(&key) {
            return r;
        }
        let dst = self.reg();
        self.nodes.push(Node::Op { op, dst, args });
        self.remember(key, dst);
        dst
    }

    fn param(&mut self, index: Reg) -> Reg {
        let key = (None, [index; 3]);
        if let Some(&r) = self.known.get(&key) {
            return r;
        }
        let dst = self.reg();
        self.nodes.push(Node::Param { dst, index });
        self.remember(key, dst);
        dst
    }

    fn remember(&mut self, key: (Option<Op>, [Reg; 3]), r: Reg) {
        self.known.insert(key, r);
        self.log.push(key);
    }

    /// What `f` emits, as a list of its own whose values are forgotten after it.
    fn scope(&mut self, f: impl FnOnce(&mut Self)) -> Vec<Node> {
        let outer = std::mem::take(&mut self.nodes);
        let mark = self.log.len();
        f(self);
        self.forget(mark);
        std::mem::replace(&mut self.nodes, outer)
    }

    fn forget(&mut self, mark: usize) {
        for k in self.log.drain(mark..) {
            self.known.remove(&k);
        }
    }

    fn call(&mut self, fi: usize, args: Vec<Vals>) -> Vals {
        let zero = self.c(0.0);
        let t = std::mem::replace(&mut self.tidied[fi], Tidied { body: vec![], sizes: vec![], ret: 0 });
        let vars = t.sizes.iter().map(|n| vec![zero; *n as usize]).collect();
        let mut env = Env { args, seen: HashMap::new(), vars };
        let p = self.p;
        self.block(&p.funcs[fi], &mut env, &t.body);
        let ret = env.vars[t.ret as usize].clone();
        self.tidied[fi] = t;
        ret
    }

    fn block(&mut self, f: &Func, env: &mut Env, s: &[Tidy]) {
        for st in s {
            match st {
                Tidy::Eval(e) => {
                    let v = self.eval(f, env, *e);
                    env.seen.insert(*e, v);
                }
                Tidy::Store { var, component, value } => {
                    let v = self.value(f, env, *value);
                    match component {
                        None => env.vars[*var as usize] = v,
                        Some(c) => env.vars[*var as usize][*c as usize] = v[0],
                    }
                }
                Tidy::Flag(var, on) => env.vars[*var as usize] = vec![self.c(*on as u8 as f64)],
                Tidy::If(c, a, b) => {
                    let cond = match c {
                        Cond::Expr(e) => self.value(f, env, *e)[0],
                        Cond::Var(v) => env.vars[*v as usize][0],
                    };
                    self.branch(f, env, cond, a, b);
                }
                Tidy::Loop { body, next, brk } => self.repeat(f, env, body, next, *brk),
            }
        }
    }

    fn branch(&mut self, f: &Func, env: &mut Env, cond: Reg, a: &[Tidy], b: &[Tidy]) {
        if let Some(c) = self.value.get(&cond) {
            let side = if *c != 0.0 { a } else { b };
            let seen = env.seen.clone();
            self.block(f, env, side);
            env.seen = seen;
            return;
        }
        let (mut ea, mut eb) = (env.clone(), env.clone());
        let then = self.scope(|l| l.block(f, &mut ea, a));
        let other = self.scope(|l| l.block(f, &mut eb, b));
        let mut merge: Vec<[Reg; 3]> = vec![];
        let mut flips = vec![];
        for (v, (x, y)) in ea.vars.iter().zip(&eb.vars).enumerate() {
            for (i, (&x, &y)) in x.iter().zip(y).enumerate() {
                env.vars[v][i] = if x == y {
                    x
                } else if let (Some(1.0), Some(0.0)) = (self.value.get(&x), self.value.get(&y)) {
                    cond
                } else if let (Some(0.0), Some(1.0)) = (self.value.get(&x), self.value.get(&y)) {
                    flips.push((v, i));
                    x
                } else if let Some(m) = merge.iter().find(|m| m[1] == x && m[2] == y) {
                    m[0]
                } else {
                    let m = self.reg();
                    merge.push([m, x, y]);
                    m
                };
            }
        }
        self.nodes.push(Node::If { cond, then, other, merge });
        for (v, i) in flips {
            env.vars[v][i] = self.op(Op::Not, &[cond]);
        }
    }

    fn repeat(&mut self, f: &Func, env: &mut Env, body: &[Tidy], next: &[Tidy], brk: u32) {
        let mut stored = vec![];
        stores(body, &mut stored);
        stores(next, &mut stored);
        stored.sort();
        stored.dedup();
        stored.retain(|v| *v != brk);
        let (mut init, mut out, mut step) = (vec![], vec![], vec![]);
        let mut inner = env.clone();
        let mut carried = vec![];
        for &v in &stored {
            for i in 0..env.vars[v as usize].len() {
                let m = self.reg();
                init.push([m, env.vars[v as usize][i]]);
                inner.vars[v as usize][i] = m;
                carried.push((v as usize, i, m));
            }
        }
        // One scope for both halves: `next` may use what `body` computed.
        let outer = std::mem::take(&mut self.nodes);
        let mark = self.log.len();
        self.block(f, &mut inner, body);
        let stop = inner.vars[brk as usize][0];
        let body = std::mem::take(&mut self.nodes);
        for &(v, i, _) in &carried {
            let o = self.reg();
            out.push([o, inner.vars[v][i]]);
            env.vars[v][i] = o;
        }
        self.block(f, &mut inner, next);
        let next = std::mem::replace(&mut self.nodes, outer);
        self.forget(mark);
        for &(v, i, m) in &carried {
            step.push([m, inner.vars[v][i]]);
        }
        self.nodes.push(Node::Loop { init, body, brk: stop, out, next, step });
    }

    fn value(&mut self, f: &Func, env: &mut Env, e: Id) -> Vals {
        if let Some(v) = env.seen.get(&e) {
            return v.clone();
        }
        let v = self.eval(f, env, e);
        env.seen.insert(e, v.clone());
        v
    }

    fn sum_of_products(&mut self, a: &[Reg], b: &[Reg]) -> Reg {
        let m: Vec<Reg> = a.iter().zip(b).map(|(x, y)| self.op(Op::Mul, &[*x, *y])).collect();
        m[1..].iter().fold(m[0], |s, x| self.op(Op::Add, &[s, *x]))
    }

    fn eval(&mut self, f: &Func, env: &mut Env, e: Id) -> Vals {
        let (expr, ty) = &f.exprs[e as usize];
        match expr {
            Expr::Const(v) => vec![self.c(*v)],
            Expr::Arg(i) => env.args[*i as usize].clone(),
            Expr::Load(v) => env.vars[*v as usize].clone(),
            Expr::Param(i) => {
                let i = self.value(f, env, *i)[0];
                vec![self.param(i)]
            }
            Expr::Op(op, args) => {
                let v: Vec<Vals> = args.iter().map(|a| self.value(f, env, *a)).collect();
                let n = v.iter().map(Vec::len).max().unwrap();
                (0..n).map(|i| {
                    let a: Vec<Reg> = v.iter().map(|x| if x.len() == 1 { x[0] } else { x[i] }).collect();
                    self.op(*op, &a)
                }).collect()
            }
            Expr::Dot(a, b) => {
                let (a, b) = (self.value(f, env, *a), self.value(f, env, *b));
                vec![self.sum_of_products(&a, &b)]
            }
            Expr::Cross(a, b) => {
                let (a, b) = (self.value(f, env, *a), self.value(f, env, *b));
                [(1, 2), (2, 0), (0, 1)].iter().map(|&(i, j)| {
                    let (x, y) = (self.op(Op::Mul, &[a[i], b[j]]), self.op(Op::Mul, &[a[j], b[i]]));
                    self.op(Op::Sub, &[x, y])
                }).collect()
            }
            Expr::Length(a) => {
                let a = self.value(f, env, *a);
                if a.len() == 2 {
                    return vec![self.op(Op::Hypot, &a)];
                }
                let s = self.sum_of_products(&a, &a);
                vec![self.op(Op::Sqrt, &[s])]
            }
            Expr::Vec(parts) => {
                let v: Vals = parts.iter().flat_map(|a| self.value(f, env, *a)).collect();
                if v.len() == 1 { vec![v[0]; ty.n as usize] } else { v }
            }
            Expr::Swizzle(a, pick) => {
                let a = self.value(f, env, *a);
                pick.iter().map(|c| a[*c as usize]).collect()
            }
            Expr::Call(g, args) => {
                let args = args.iter().map(|a| self.value(f, env, *a)).collect();
                self.call(*g as usize, args)
            }
        }
    }
}

fn stores(s: &[Tidy], out: &mut Vec<u32>) {
    for s in s {
        match s {
            Tidy::Eval(_) => {}
            Tidy::Store { var, .. } | Tidy::Flag(var, _) => out.push(*var),
            Tidy::If(_, a, b) => {
                stores(a, out);
                stores(b, out);
            }
            Tidy::Loop { body, next, .. } => {
                stores(body, out);
                stores(next, out);
            }
        }
    }
}

// ------------------------------------------------------------------ unused code

/// Drop whatever the result doesn't need.
pub fn prune(f: &mut Flat) {
    let mut need = vec![false; f.n_regs as usize];
    need[f.result as usize] = true;
    while mark(&f.nodes, &mut need) {}
    sweep(&mut f.nodes, &need);
    f.consts.retain(|c| need[c.0 as usize]);
}

fn mark(nodes: &[Node], need: &mut [bool]) -> bool {
    let mut changed = false;
    let want = |need: &mut [bool], r: Reg| !std::mem::replace(&mut need[r as usize], true);
    for n in nodes.iter().rev() {
        match n {
            Node::Op { op, dst, args } if need[*dst as usize] => {
                for a in &args[..op.arity()] {
                    changed |= want(need, *a);
                }
            }
            Node::Param { dst, index } if need[*dst as usize] => changed |= want(need, *index),
            Node::If { cond, then, other, merge } => {
                for m in merge {
                    if need[m[0] as usize] {
                        for r in [*cond, m[1], m[2]] {
                            changed |= want(need, r);
                        }
                    }
                }
                changed |= mark(then, need) | mark(other, need);
            }
            Node::Loop { init, body, brk, out, next, step } => {
                for [o, v] in out {
                    if need[*o as usize] {
                        changed |= want(need, *brk) | want(need, *v);
                    }
                }
                for [m, w] in step.iter().chain(init) {
                    if need[*m as usize] {
                        changed |= want(need, *w);
                    }
                }
                changed |= mark(next, need) | mark(body, need);
            }
            _ => {}
        }
    }
    changed
}

fn sweep(nodes: &mut Vec<Node>, need: &[bool]) {
    nodes.retain_mut(|n| match n {
        Node::Op { dst, .. } | Node::Param { dst, .. } => need[*dst as usize],
        Node::If { then, other, merge, .. } => {
            merge.retain(|m| need[m[0] as usize]);
            sweep(then, need);
            sweep(other, need);
            !merge.is_empty()
        }
        Node::Loop { init, body, out, next, step, .. } => {
            out.retain(|m| need[m[0] as usize]);
            init.retain(|m| need[m[0] as usize]);
            step.retain(|m| need[m[0] as usize]);
            sweep(body, need);
            sweep(next, need);
            !out.is_empty()
        }
    });
}
