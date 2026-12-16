//! A shorter [`Flat`] that gives the same f64 values inside one box, for one
//! set of parameters: loops unrolled, settled branches taken, and the side of a
//! min, max or blend that can't win dropped.
use crate::interval::{iv, Bounder, Iv, ANY, TURNS};
use crate::lower::{prune, Flat, Node, Reg};
use crate::ops::Op;
use std::collections::HashMap;

/// Instructions before giving up and keeping the program as it was.
const LIMIT: usize = 40_000;

struct Special<'a> {
    b: Bounder<'a>,
    /// Where each old register's value is now.
    now: Vec<Reg>,
    out: Vec<Node>,
    made: usize,
    n: u32,
    consts: HashMap<u64, Reg>,
}

/// The program for this box and its bounds there. None if it would be too long.
pub fn specialise(f: &Flat, params: &[f64], b: [Iv; 3]) -> Option<(Flat, Iv)> {
    let mut s = Special {
        b: Bounder::new(f, params), now: vec![u32::MAX; f.n_regs as usize], out: vec![], made: 0, n: 3, consts: HashMap::new(),
    };
    s.b.v[..3].copy_from_slice(&b);
    for r in 0..3 {
        s.now[r] = r as u32;
    }
    for (r, v) in &f.consts {
        s.now[*r as usize] = s.c(*v);
    }
    if !s.run(&f.nodes) {
        return None;
    }
    let mut consts: Vec<(Reg, f64)> = s.consts.iter().map(|(v, r)| (*r, f64::from_bits(*v))).collect();
    consts.sort_by_key(|c| c.0);
    let mut g = Flat { nodes: s.out, consts, n_regs: s.n, n_params: f.n_params, result: s.now[f.result as usize] };
    prune(&mut g);
    Some((g, s.b.get(f.result)))
}

impl<'a> Special<'a> {
    fn c(&mut self, v: f64) -> Reg {
        let n = &mut self.n;
        *self.consts.entry(v.to_bits()).or_insert_with(|| { *n += 1; *n - 1 })
    }

    fn fresh(&mut self) -> Reg {
        self.n += 1;
        self.n - 1
    }

    fn set(&mut self, r: Reg, v: Iv, at: Reg) {
        self.b.v[r as usize] = v;
        self.now[r as usize] = if v.is_point() { self.c(v.lo) } else { at };
    }

    fn at(&self, r: Reg) -> Reg {
        self.now[r as usize]
    }

    fn emit(&mut self, op: Op, args: [Reg; 3]) -> Reg {
        let dst = self.fresh();
        self.made += 1;
        self.out.push(Node::Op { op, dst, args });
        dst
    }

    /// False if the result would be too long.
    fn run(&mut self, nodes: &'a [Node]) -> bool {
        for n in nodes {
            if self.made > LIMIT {
                return false;
            }
            match n {
                Node::Op { op, dst, args } => {
                    let v = self.b.step(*op, args);
                    let at = if v.is_point() { 0 } else { self.op(*op, args) };
                    self.set(*dst, v, at);
                }
                Node::Param { dst, index } => {
                    let v = self.b.param(*index);
                    let mut at = 0;
                    if !v.is_point() {
                        at = self.fresh();
                        self.out.push(Node::Param { dst: at, index: self.at(*index) });
                    }
                    self.set(*dst, v, at);
                }
                Node::If { cond, then, other, merge } => match self.b.get(*cond).truth() {
                    Some(c) => {
                        if !self.run(if c { then } else { other }) {
                            return false;
                        }
                        for m in merge {
                            let from = m[if c { 1 } else { 2 }];
                            self.set(m[0], self.b.get(from), self.at(from));
                        }
                    }
                    None => {
                        let outer = std::mem::take(&mut self.out);
                        let mut sides: [(Vec<Node>, Vec<(Iv, Reg)>); 2] = Default::default();
                        for (i, side) in [then, other].into_iter().enumerate() {
                            let mut undo = vec![];
                            self.b.assume(*cond, i == 0, &mut undo);
                            if !self.run(side) {
                                return false;
                            }
                            let ends = merge.iter().map(|m| (self.b.get(m[1 + i]), self.at(m[1 + i]))).collect();
                            sides[i] = (std::mem::take(&mut self.out), ends);
                            self.b.restore(undo);
                        }
                        self.out = outer;
                        let [(then, a), (other, b)] = sides;
                        let mut kept = vec![];
                        for (m, (a, b)) in merge.iter().zip(a.into_iter().zip(b)) {
                            let v = a.0.hull(b.0);
                            let at = if a.1 == b.1 {
                                a.1
                            } else {
                                let r = self.fresh();
                                kept.push([r, a.1, b.1]);
                                r
                            };
                            self.set(m[0], v, at);
                        }
                        self.made += 1;
                        self.out.push(Node::If { cond: self.at(*cond), then, other, merge: kept });
                    }
                },
                Node::Loop { init, body, brk, out, next, step } => {
                    let (kept, made) = (self.out.len(), self.made);
                    self.move_all(init);
                    let mut turns = 0;
                    loop {
                        if !self.run(body) {
                            return false;
                        }
                        match self.b.get(*brk).truth() {
                            Some(true) => {
                                self.move_all(out);
                                break;
                            }
                            Some(false) if turns < TURNS => {
                                turns += 1;
                                if !self.run(next) {
                                    return false;
                                }
                                self.move_all(step);
                            }
                            _ => {
                                self.out.truncate(kept);
                                self.made = made;
                                if !self.keep_loop(n) {
                                    return false;
                                }
                                break;
                            }
                        }
                    }
                }
            }
        }
        true
    }

    /// A loop whose end depends on the point stays a loop.
    fn keep_loop(&mut self, n: &'a Node) -> bool {
        let Node::Loop { init, body, brk, out, next, step } = n else { unreachable!() };
        if !self.b.run(std::slice::from_ref(n)) {
            return false;
        }
        let bounds: Vec<Iv> = out.iter().map(|o| self.b.get(o[0])).collect();
        let outer = std::mem::take(&mut self.out);
        let start: Vec<[Reg; 2]> = init.iter().map(|m| [self.fresh(), self.at(m[1])]).collect();
        for (m, s) in init.iter().zip(&start) {
            // Any turn's value: nothing is known of it.
            self.b.v[m[0] as usize] = ANY;
            self.now[m[0] as usize] = s[0];
        }
        if !self.run(body) {
            return false;
        }
        let stop = self.at(*brk);
        let body = std::mem::take(&mut self.out);
        let ends: Vec<Reg> = out.iter().map(|o| self.at(o[1])).collect();
        if !self.run(next) {
            return false;
        }
        let next = std::mem::replace(&mut self.out, outer);
        let step = step.iter().map(|m| {
            let i = init.iter().position(|x| x[0] == m[0]).unwrap();
            [start[i][0], self.at(m[1])]
        }).collect();
        let mut left = vec![];
        for ((o, v), from) in out.iter().zip(bounds).zip(ends) {
            let r = self.fresh();
            left.push([r, from]);
            self.b.v[o[0] as usize] = v;
            self.now[o[0] as usize] = r;
        }
        self.out.push(Node::Loop { init: start, body, brk: stop, out: left, next, step });
        true
    }

    fn move_all(&mut self, pairs: &[[Reg; 2]]) {
        let v: Vec<(Iv, Reg)> = pairs.iter().map(|p| (self.b.get(p[1]), self.at(p[1]))).collect();
        for (p, (v, at)) in pairs.iter().zip(v) {
            self.set(p[0], v, at);
        }
    }

    fn op(&mut self, op: Op, args: &[Reg; 3]) -> Reg {
        let [a, b, c] = args.map(|r| self.b.get(r));
        let at = args.map(|r| self.at(r));
        let known = !a.is_any() && !b.is_any();
        match op {
            Op::Min if known && a.hi < b.lo => at[0],
            Op::Min if known && b.hi < a.lo => at[1],
            Op::Max if known && a.lo > b.hi => at[0],
            Op::Max if known && b.lo > a.hi => at[1],
            Op::Select => match c.truth() {
                Some(true) => at[1],
                Some(false) => at[0],
                None => self.emit(op, at),
            },
            Op::Union | Op::Subtract | Op::Intersect if known && c.is_point() && a.lo.is_finite() && a.hi.is_finite() && b.lo.is_finite() && b.hi.is_finite() => {
                let k = c.lo.max(0.0);
                // Beyond k of each other the blend is exactly one side; the margin
                // covers the rounding of the mixing factor at its ends.
                let size = a.lo.abs().max(a.hi.abs()).max(b.lo.abs()).max(b.hi.abs()).max(k);
                let far = k + 64.0 * f64::EPSILON * size + f64::MIN_POSITIVE;
                let gap = if op == Op::Subtract { iv(a.lo + b.lo, a.hi + b.hi) } else { iv(b.lo - a.hi, b.hi - a.lo) };
                // `gap`: how far d2 (for a cut, -d2) lies from d1
                let first = match op {
                    Op::Union => if gap.lo > far { Some(true) } else if gap.hi < -far { Some(false) } else { None },
                    Op::Intersect => if gap.hi < -far { Some(true) } else if gap.lo > far { Some(false) } else { None },
                    _ => if gap.lo > far { Some(true) } else if gap.hi < -far { Some(false) } else { None },
                };
                match first {
                    Some(true) => at[0],
                    Some(false) if op == Op::Subtract => self.emit(Op::Neg, [at[1]; 3]),
                    Some(false) => at[1],
                    None => self.emit(op, at),
                }
            }
            _ => self.emit(op, at),
        }
    }
}
