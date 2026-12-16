//! Running a [`Tape`] in f64, a chunk of points at a time.
use crate::ops::{op1, op2, op3, Op};
use crate::tape::{Arg, Copies, Ins, Out, Side, Tape};

/// Points per chunk. Wide enough that the few points left in a branch still share
/// the cost of decoding it; measured in docs/decisions.md.
pub const LANES: usize = 1024;

/// Memory one thread runs a tape in.
pub struct Scratch {
    cols: Vec<f64>,
    scalars: Vec<f64>,
    index: Vec<u32>,
    lanes: usize,
}

struct Run<'a> {
    params: &'a [f64],
    s: *mut f64,
    lanes: usize,
}

impl Tape {
    pub fn scratch(&self, lanes: usize) -> Scratch {
        Scratch {
            cols: vec![0.0; (self.depth as usize + 2) * lanes],
            scalars: vec![0.0; self.scalars as usize],
            index: vec![0; (self.depth as usize + 2) * 2 * lanes],
            lanes,
        }
    }

    /// The formula at `(x[i], y[i], z[i])`, on this thread.
    pub fn eval(&self, p: [&[f64]; 3], params: &[f64], out: &mut [f64]) {
        self.eval_with(&mut self.scratch(LANES), p, params, out)
    }

    pub fn eval_with(&self, m: &mut Scratch, p: [&[f64]; 3], params: &[f64], out: &mut [f64]) {
        assert!(p.iter().all(|c| c.len() == out.len()), "coordinates and results differ in length");
        assert_eq!(params.len(), self.n_params as usize, "wrong number of parameters");
        assert!(m.scalars.len() == self.scalars as usize && m.cols.len() >= (self.depth as usize + 2) * m.lanes, "scratch from another tape");
        for (r, v) in &self.consts {
            m.scalars[*r as usize] = *v;
        }
        let mut at = 0;
        while at < out.len() {
            let n = m.lanes.min(out.len() - at);
            for a in 0..3 {
                if let Some(slot) = self.point[a] {
                    m.cols[slot as usize * m.lanes..][..n].copy_from_slice(&p[a][at..at + n]);
                }
            }
            let r = Run { params, s: m.scalars.as_mut_ptr(), lanes: m.lanes };
            // SAFETY: `compile` numbers columns below `slots` and scalars below `scalars`, and
            // `depth` bounds the nested frames; an instruction's column is never its own operand.
            unsafe { r.run(&self.code, m.cols.as_mut_ptr(), self.slots as usize, n, m.index.as_mut_ptr()) };
            match self.result {
                Arg::V(s) => out[at..at + n].copy_from_slice(&m.cols[s as usize * m.lanes..][..n]),
                Arg::U(s) => out[at..at + n].fill(m.scalars[s as usize]),
            }
            at += n;
        }
    }
}

impl Run<'_> {
    #[inline(always)]
    unsafe fn s(&self, i: u32) -> f64 {
        *self.s.add(i as usize)
    }
    #[inline(always)]
    unsafe fn col<'b>(&self, f: *mut f64, i: u32, n: usize) -> &'b mut [f64] {
        std::slice::from_raw_parts_mut(f.add(i as usize * self.lanes), n)
    }

    fn param(&self, i: f64) -> f64 {
        // WGSL keeps an index inside the array.
        self.params.get((i as usize).min(self.params.len().wrapping_sub(1))).copied().unwrap_or(0.0)
    }

    /// `f`: this frame; `slots`: its columns; `n`: points in it; `ix`: free index space.
    unsafe fn run(&self, code: &[Ins], f: *mut f64, slots: usize, n: usize, ix: *mut u32) {
        for i in code {
            match i {
                Ins::Lanes { op, dst, args } => self.lanes_op(*op, self.col(f, *dst, n), args, f, n),
                Ins::Scalar { op, dst, args } => {
                    let a = args.map(|a| self.s(a));
                    *self.s.add(*dst as usize) = match op.arity() {
                        1 => op1(*op, a[0]),
                        2 => op2(*op, a[0], a[1]),
                        _ => op3(*op, a[0], a[1], a[2]),
                    };
                }
                Ins::ScalarParam { dst, index } => *self.s.add(*dst as usize) = self.param(self.s(*index)),
                Ins::LanesParam { dst, index } => {
                    for (d, i) in self.col(f, *dst, n).iter_mut().zip(self.col(f, *index, n)) {
                        *d = self.param(*i);
                    }
                }
                Ins::Copy(c) => self.copy(c, f, f, n),
                Ins::If { cond, then, other } => {
                    self.run(if self.s(*cond) != 0.0 { then } else { other }, f, slots, n, ix)
                }
                Ins::Loop { body, brk, next } => loop {
                    self.run(body, f, slots, n, ix);
                    if self.s(*brk) != 0.0 {
                        break;
                    }
                    self.run(next, f, slots, n, ix);
                },
                Ins::Split { cond, then, other } => {
                    let c = self.col(f, *cond, n);
                    let lanes = std::slice::from_raw_parts_mut(ix, n);
                    // Takers from the front, the rest from the back.
                    let (mut a, mut b) = (0, n);
                    for (i, c) in c.iter().enumerate() {
                        if *c != 0.0 {
                            lanes[a] = i as u32;
                            a += 1;
                        } else {
                            b -= 1;
                            lanes[b] = i as u32;
                        }
                    }
                    let (yes, no) = lanes.split_at(a);
                    self.side(then, yes, f, slots, ix.add(n));
                    self.side(other, no, f, slots, ix.add(n));
                }
                Ins::Drain { slots: inner, gather, start, body, brk, out, keep, next, step } => {
                    let g = f.add(slots * self.lanes);
                    let lanes = std::slice::from_raw_parts_mut(ix, n);
                    for (i, l) in lanes.iter_mut().enumerate() {
                        *l = i as u32;
                    }
                    for (from, to) in gather {
                        self.col(g, *to, n).copy_from_slice(self.col(f, *from, n));
                    }
                    self.copy_between(start, f, g, n);
                    let mut live = n;
                    loop {
                        self.run(body, g, *inner as usize, live, ix.add(n));
                        let stop = self.col(g, *brk, live);
                        let left = stop.iter().filter(|b| **b == 0.0).count();
                        if left < live {
                            for (o, v) in out {
                                let o = self.col(f, *o, n);
                                match v {
                                    Arg::U(s) => for i in 0..live { if stop[i] != 0.0 { o[lanes[i] as usize] = self.s(*s) } },
                                    Arg::V(s) => {
                                        let v = self.col(g, *s, live);
                                        for i in 0..live { if stop[i] != 0.0 { o[lanes[i] as usize] = v[i] } }
                                    }
                                }
                            }
                            if left == 0 {
                                break;
                            }
                            // Which places stay, worked out before `brk`'s own column can move.
                            let stay = std::slice::from_raw_parts_mut(ix.add(n), left);
                            let mut k = 0;
                            for i in 0..live {
                                if stop[i] == 0.0 {
                                    stay[k] = i as u32;
                                    k += 1;
                                }
                            }
                            for (k, i) in stay.iter().enumerate() {
                                lanes[k] = lanes[*i as usize];
                            }
                            for s in keep {
                                let v = self.col(g, *s, live);
                                for (k, i) in stay.iter().enumerate() {
                                    v[k] = v[*i as usize];
                                }
                            }
                            live = left;
                        }
                        self.run(next, g, *inner as usize, live, ix.add(n));
                        self.copy(step, g, g, live);
                    }
                }
            }
        }
    }

    unsafe fn side(&self, s: &Side, lanes: &[u32], f: *mut f64, slots: usize, ix: *mut u32) {
        let n = lanes.len();
        if n == 0 {
            return;
        }
        let g = f.add(slots * self.lanes);
        if !s.code.is_empty() {
            for (from, to) in &s.gather {
                let from = f.add(*from as usize * self.lanes);
                for (t, l) in self.col(g, *to, n).iter_mut().zip(lanes) {
                    *t = *from.add(*l as usize);
                }
            }
            self.run(&s.code, g, s.slots as usize, n, ix);
        }
        for (to, v) in &s.out {
            let to = f.add(*to as usize * self.lanes);
            match v {
                Out::Scalar(u) => for l in lanes { *to.add(*l as usize) = self.s(*u) },
                Out::Outer(c) => {
                    let c = f.add(*c as usize * self.lanes);
                    for l in lanes { *to.add(*l as usize) = *c.add(*l as usize) }
                }
                Out::Inner(c) => for (v, l) in self.col(g, *c, n).iter().zip(lanes) { *to.add(*l as usize) = *v },
            }
        }
    }

    /// All at once: a destination may be a later copy's source.
    unsafe fn copy(&self, c: &Copies, from: *mut f64, to: *mut f64, n: usize) {
        let clash = c.iter().enumerate().any(|(i, (d, _))| c[i + 1..].iter().any(|(_, s)| s == d));
        if !clash {
            return self.copy_between(c, from, to, n);
        }
        let mut held: Vec<f64> = vec![];
        for (_, s) in c {
            match s {
                Arg::U(s) => held.push(self.s(*s)),
                Arg::V(s) => held.extend_from_slice(self.col(from, *s, n)),
            }
        }
        let mut at = 0;
        for (d, s) in c {
            let w = if matches!(s, Arg::U(_)) { 1 } else { n };
            let v = &held[at..at + w];
            at += w;
            match d {
                Arg::U(d) => *self.s.add(*d as usize) = v[0],
                Arg::V(d) if w == 1 => self.col(to, *d, n).fill(v[0]),
                Arg::V(d) => self.col(to, *d, n).copy_from_slice(v),
            }
        }
    }

    unsafe fn copy_between(&self, c: &Copies, from: *mut f64, to: *mut f64, n: usize) {
        for (d, s) in c {
            match (d, s) {
                (Arg::U(d), Arg::U(s)) => *self.s.add(*d as usize) = self.s(*s),
                (Arg::V(d), Arg::U(s)) => self.col(to, *d, n).fill(self.s(*s)),
                (Arg::V(d), Arg::V(s)) => {
                    let (s, d) = (from.add(*s as usize * self.lanes), to.add(*d as usize * self.lanes));
                    if s != d {
                        std::ptr::copy_nonoverlapping(s, d, n);
                    }
                }
                (Arg::U(_), Arg::V(_)) => unreachable!("a scalar set from a column"),
            }
        }
    }

    #[inline(always)]
    unsafe fn one(&self, d: &mut [f64], a: &[Arg; 3], f: *mut f64, g: impl Fn(f64) -> f64) {
        if let Arg::V(a) = a[0] {
            let a = &*self.col(f, a, d.len());
            for (d, a) in d.iter_mut().zip(a) {
                *d = g(*a);
            }
        }
    }

    #[inline(always)]
    unsafe fn two(&self, d: &mut [f64], a: &[Arg; 3], f: *mut f64, g: impl Fn(f64, f64) -> f64) {
        let n = d.len();
        match (a[0], a[1]) {
            (Arg::V(a), Arg::V(b)) => {
                let (a, b) = (&*self.col(f, a, n), &*self.col(f, b, n));
                for ((d, a), b) in d.iter_mut().zip(a).zip(b) {
                    *d = g(*a, *b);
                }
            }
            (Arg::V(a), Arg::U(b)) => {
                let (a, b) = (&*self.col(f, a, n), self.s(b));
                for (d, a) in d.iter_mut().zip(a) {
                    *d = g(*a, b);
                }
            }
            (Arg::U(a), Arg::V(b)) => {
                let (a, b) = (self.s(a), &*self.col(f, b, n));
                for (d, b) in d.iter_mut().zip(b) {
                    *d = g(a, *b);
                }
            }
            _ => {}
        }
    }

    #[inline(always)]
    unsafe fn three(&self, d: &mut [f64], a: &[Arg; 3], f: *mut f64, g: impl Fn(f64, f64, f64) -> f64) {
        let n = d.len();
        match (a[0], a[1], a[2]) {
            (Arg::V(a), Arg::V(b), Arg::U(c)) => {
                let (a, b, c) = (&*self.col(f, a, n), &*self.col(f, b, n), self.s(c));
                for ((d, a), b) in d.iter_mut().zip(a).zip(b) {
                    *d = g(*a, *b, c);
                }
            }
            _ => {
                // A scalar operand is read through a step of zero.
                let at = |a: Arg| match a {
                    Arg::V(s) => (f.add(s as usize * self.lanes) as *const f64, 1),
                    Arg::U(s) => (self.s.add(s as usize) as *const f64, 0),
                };
                let ((a, i), (b, j), (c, k)) = (at(a[0]), at(a[1]), at(a[2]));
                for (l, d) in d.iter_mut().enumerate() {
                    *d = g(*a.add(l * i), *b.add(l * j), *c.add(l * k));
                }
            }
        }
    }

    unsafe fn lanes_op(&self, op: Op, d: &mut [f64], a: &[Arg; 3], f: *mut f64, _n: usize) {
        macro_rules! each {
            ($($run:ident $def:ident: $($o:ident)*;)*) => {
                match op {
                    $($(Op::$o => each!(@ $run $def $o),)*)*
                }
            };
            (@ one $def:ident $o:ident) => { self.one(d, a, f, |x| $def(Op::$o, x)) };
            (@ two $def:ident $o:ident) => { self.two(d, a, f, |x, y| $def(Op::$o, x, y)) };
            (@ three $def:ident $o:ident) => { self.three(d, a, f, |x, y, z| $def(Op::$o, x, y, z)) };
        }
        each! {
            one op1: Copy Neg Abs Sqrt Sin Cos Tan Asin Acos Atan Exp Log Floor Ceil Trunc RoundEven Sign Not ToU32 ToI32;
            two op2: Add Sub Mul Div Min Max Hypot Atan2 Pow Lt Le Gt Ge Eq Ne And Or UAdd USub UMul UDiv URem
                IAdd ISub IMul IDiv IRem BitAnd BitOr BitXor Shl Shr;
            three op3: Select Union Subtract Intersect;
        }
    }
}
