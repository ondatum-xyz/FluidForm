//! Bounds of a formula over a box: the same [`Flat`] run on ranges.
//!
//! The promise: the f64 value at every point of the box lies in the range, or
//! the range is [`ANY`]. Additions, products, roots and the like round the same
//! way at the ends as inside, so their ends need no widening; library functions
//! and blends are widened by more than their rounding error.
use crate::lower::{Flat, Node, Reg};
use crate::ops::{self, blend, Op};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Iv {
    pub lo: f64,
    pub hi: f64,
}

/// Nothing known, not even that the value is a number.
pub const ANY: Iv = Iv { lo: f64::NAN, hi: f64::NAN };
const BOTH: Iv = Iv { lo: 0.0, hi: 1.0 };
/// Turns of a loop before giving up on it.
pub(crate) const TURNS: usize = 100_000;

pub fn iv(lo: f64, hi: f64) -> Iv {
    Iv { lo, hi }
}

impl Iv {
    pub fn point(v: f64) -> Iv {
        iv(v, v)
    }
    pub fn is_any(self) -> bool {
        self.lo.is_nan() || self.hi.is_nan()
    }
    /// Might be zero or either side of it.
    pub fn may_cross(self) -> bool {
        !(self.lo > 0.0 || self.hi < 0.0)
    }
    pub(crate) fn is_point(self) -> bool {
        self.lo.to_bits() == self.hi.to_bits()
    }
    pub(crate) fn hull(self, o: Iv) -> Iv {
        if self.is_any() || o.is_any() { ANY } else { iv(self.lo.min(o.lo), self.hi.max(o.hi)) }
    }
    pub(crate) fn truth(self) -> Option<bool> {
        if self.is_any() {
            None
        } else if self.lo > 0.0 || self.hi < 0.0 {
            Some(true)
        } else if self.lo == 0.0 && self.hi == 0.0 {
            Some(false)
        } else {
            None
        }
    }
    fn widen(self, by: f64) -> Iv {
        iv(self.lo - by, self.hi + by)
    }
}

const ULPS: f64 = 8.0 * f64::EPSILON;

fn of(b: Option<bool>) -> Iv {
    match b {
        Some(true) => Iv::point(1.0),
        Some(false) => Iv::point(0.0),
        None => BOTH,
    }
}

/// Sine over a range, from the quarter turns it passes.
fn wave(a: Iv, shift: f64, f: impl Fn(f64) -> f64) -> Iv {
    use std::f64::consts::PI;
    if !(a.lo.abs() < 1e9 && a.hi.abs() < 1e9) {
        return if a.lo.is_finite() && a.hi.is_finite() { iv(-1.0, 1.0) } else { ANY };
    }
    if a.hi - a.lo >= 2.0 * PI {
        return iv(-1.0, 1.0);
    }
    let (x, y) = (f(a.lo), f(a.hi));
    let mut r = iv(x.min(y), x.max(y));
    // Peaks of sin(t + shift) at t + shift = pi/2 + n pi, with room for rounding
    let slack = 1e-12 * (1.0 + a.lo.abs().max(a.hi.abs()));
    let q = |t: f64| (t + shift - PI / 2.0) / PI;
    let (first, last) = (q(a.lo - slack).ceil(), q(a.hi + slack).floor());
    if first <= last {
        let even = first.rem_euclid(2.0) == 0.0;
        if even || last > first { r.hi = 1.0 }
        if !even || last > first { r.lo = -1.0 }
    }
    r = r.widen(ULPS);
    iv(r.lo.max(-1.0), r.hi.min(1.0))
}

fn rising(a: Iv, f: impl Fn(f64) -> f64) -> Iv {
    let r = iv(f(a.lo), f(a.hi));
    r.widen(ULPS * r.lo.abs().max(r.hi.abs()))
}

pub fn apply(op: Op, a: Iv, b: Iv, c: Iv, same: bool) -> Iv {
    let n = op.arity();
    if matches!(op, Op::Lt | Op::Le | Op::Gt | Op::Ge | Op::Eq | Op::Ne) {
        if a.is_any() || b.is_any() {
            return BOTH;
        }
        let less = |a: Iv, b: Iv| if a.hi < b.lo { Some(true) } else if a.lo >= b.hi { Some(false) } else { None };
        let eq = if a.is_point() && b.is_point() && a.lo == b.lo { Some(true) } else if a.hi < b.lo || b.hi < a.lo { Some(false) } else { None };
        return of(match op {
            Op::Lt => less(a, b),
            Op::Gt => less(b, a),
            Op::Le => less(b, a).map(|x| !x),
            Op::Ge => less(a, b).map(|x| !x),
            Op::Eq => eq,
            _ => eq.map(|x| !x),
        });
    }
    match op {
        Op::Not => return of(a.truth().map(|x| !x)),
        Op::And => return of(match (a.truth(), b.truth()) {
            (Some(false), _) | (_, Some(false)) => Some(false),
            (Some(true), Some(true)) => Some(true),
            _ => None,
        }),
        Op::Or => return of(match (a.truth(), b.truth()) {
            (Some(true), _) | (_, Some(true)) => Some(true),
            (Some(false), Some(false)) => Some(false),
            _ => None,
        }),
        Op::Select => return match c.truth() {
            Some(true) => b,
            Some(false) => a,
            None => a.hull(b),
        },
        _ => {}
    }
    if a.is_any() || (n > 1 && b.is_any()) || (n > 2 && c.is_any()) {
        return ANY;
    }
    // Exact on points: no widening to pass on.
    if a.is_point() && (n < 2 || b.is_point()) && (n < 3 || c.is_point()) {
        return Iv::point(match n {
            1 => ops::op1(op, a.lo),
            2 => ops::op2(op, a.lo, b.lo),
            _ => ops::op3(op, a.lo, b.lo, c.lo),
        });
    }
    let four = |f: &dyn Fn(f64, f64) -> f64| {
        let v = [f(a.lo, b.lo), f(a.lo, b.hi), f(a.hi, b.lo), f(a.hi, b.hi)];
        // 0 * inf at an end: nothing is known
        if v.iter().any(|x| x.is_nan()) { ANY } else { iv(v.iter().copied().fold(f64::INFINITY, f64::min), v.iter().copied().fold(f64::NEG_INFINITY, f64::max)) }
    };
    let abs = |a: Iv| if a.lo >= 0.0 { a } else if a.hi <= 0.0 { iv(-a.hi, -a.lo) } else { iv(0.0, a.hi.max(-a.lo)) };
    let exact = |f: &dyn Fn(f64) -> f64| iv(f(a.lo), f(a.hi));
    match op {
        Op::Copy => a,
        Op::Neg => iv(-a.hi, -a.lo),
        Op::Abs => abs(a),
        Op::Sqrt => if a.lo < 0.0 { ANY } else { iv(a.lo.sqrt(), a.hi.sqrt()) },
        Op::Sin => wave(a, 0.0, f64::sin),
        Op::Cos => wave(a, std::f64::consts::FRAC_PI_2, f64::cos),
        Op::Asin => if a.lo < -1.0 || a.hi > 1.0 { ANY } else { rising(a, f64::asin) },
        Op::Acos => if a.lo < -1.0 || a.hi > 1.0 { ANY } else { let r = rising(iv(-a.hi, -a.lo), |x| (-x).acos()); iv(r.lo, r.hi) },
        Op::Atan => rising(a, f64::atan),
        Op::Exp => rising(a, f64::exp),
        Op::Log => if a.lo < 0.0 { ANY } else { rising(a, f64::ln) },
        Op::Floor | Op::Ceil | Op::Trunc | Op::RoundEven | Op::Sign | Op::ToU32 | Op::ToI32 => exact(&|x| ops::op1(op, x)),
        Op::Add => if (a.lo + b.lo).is_nan() || (a.hi + b.hi).is_nan() { ANY } else { iv(a.lo + b.lo, a.hi + b.hi) },
        Op::Sub => if same { Iv::point(0.0) } else if (a.lo - b.hi).is_nan() || (a.hi - b.lo).is_nan() { ANY } else { iv(a.lo - b.hi, a.hi - b.lo) },
        Op::Mul => if same { let m = abs(a); iv(m.lo * m.lo, m.hi * m.hi) } else { four(&|x, y| x * y) },
        Op::Div => if b.lo > 0.0 || b.hi < 0.0 { four(&|x, y| x / y) } else if a.lo > 0.0 || a.hi < 0.0 { iv(f64::NEG_INFINITY, f64::INFINITY) } else { ANY },
        Op::Min => iv(a.lo.min(b.lo), a.hi.min(b.hi)),
        Op::Max => iv(a.lo.max(b.lo), a.hi.max(b.hi)),
        Op::Hypot => {
            let (x, y) = (abs(a), abs(b));
            let r = iv(x.lo.hypot(y.lo), x.hi.hypot(y.hi));
            iv(r.lo * (1.0 - ULPS), r.hi * (1.0 + ULPS))
        }
        Op::Atan2 => {
            use std::f64::consts::PI;
            // Off the cut and the origin, the extremes are at the corners.
            if b.lo > 0.0 || a.lo > 0.0 || a.hi < 0.0 { four(&|y, x| y.atan2(x)).widen(ULPS * PI) } else { iv(-PI, PI) }
        }
        Op::Pow => if a.lo > 0.0 { let r = four(&|x, y| x.powf(y)); r.widen(ULPS * r.hi.abs()) } else { ANY },
        Op::Union | Op::Subtract | Op::Intersect => {
            // Never decreasing in d1; in d2 and k the sense depends on the blend.
            let (b, k) = match op {
                Op::Union => (b, iv(c.hi, c.lo)),
                Op::Intersect => (b, c),
                _ => (iv(b.hi, b.lo), c),
            };
            let r = iv(blend(op, a.lo, b.lo, k.lo), blend(op, a.hi, b.hi, k.hi));
            if r.is_any() {
                return ANY;
            }
            let size = [a.lo, a.hi, b.lo, b.hi, c.lo, c.hi].iter().fold(0.0f64, |m, x| m.max(x.abs()));
            r.widen(ULPS * size)
        }
        // Whole numbers that depend on the point
        Op::UAdd | Op::IAdd if a.lo >= 0.0 && b.lo >= 0.0 && a.hi + b.hi < 2147483648.0 => iv(a.lo + b.lo, a.hi + b.hi),
        Op::USub | Op::ISub if a.lo >= b.hi && b.lo >= 0.0 && a.hi < 2147483648.0 => iv(a.lo - b.hi, a.hi - b.lo),
        Op::UMul | Op::IMul if a.lo >= 0.0 && b.lo >= 0.0 && a.hi * b.hi < 2147483648.0 => iv(a.lo * b.lo, a.hi * b.hi),
        _ => ANY,
    }
}

pub struct Bounder<'a> {
    f: &'a Flat,
    pub(crate) v: Vec<Iv>,
    /// How each register is made, to read what a condition says about its operands.
    made: Vec<Option<(Op, [Reg; 3])>>,
    /// Known not to be zero in the branch being run, though the range may span it.
    nonzero: Vec<bool>,
    params: &'a [f64],
}

impl<'a> Bounder<'a> {
    pub fn new(f: &'a Flat, params: &'a [f64]) -> Self {
        assert_eq!(params.len(), f.n_params as usize, "wrong number of parameters");
        let mut v = vec![ANY; f.n_regs as usize];
        for (r, c) in &f.consts {
            v[*r as usize] = Iv::point(*c);
        }
        let mut made = vec![None; f.n_regs as usize];
        note(&f.nodes, &mut made);
        Bounder { f, v, made, nonzero: vec![false; f.n_regs as usize], params }
    }

    pub fn bound(&mut self, b: [Iv; 3]) -> Iv {
        self.v[..3].copy_from_slice(&b);
        if self.run(&self.f.nodes) { self.v[self.f.result as usize] } else { ANY }
    }

    pub(crate) fn get(&self, r: Reg) -> Iv {
        self.v[r as usize]
    }

    pub(crate) fn step(&self, op: Op, args: &[Reg; 3]) -> Iv {
        let (a, b) = (self.get(args[0]), self.get(args[1]));
        if op == Op::Div && self.nonzero[args[1] as usize] && b.may_cross() {
            // Either side of zero but never zero: unbounded, and still a number.
            return if a.lo.is_finite() && a.hi.is_finite() && !b.is_any() { iv(f64::NEG_INFINITY, f64::INFINITY) } else { ANY };
        }
        apply(op, a, b, self.get(args[2]), args[0] == args[1])
    }

    pub(crate) fn param(&self, index: Reg) -> Iv {
        let i = self.get(index);
        let last = self.params.len().saturating_sub(1);
        if self.params.is_empty() {
            Iv::point(0.0)
        } else if i.is_any() {
            ANY
        } else {
            let (a, b) = ((i.lo as usize).min(last), (i.hi as usize).min(last));
            self.params[a..=b].iter().map(|v| Iv::point(*v)).reduce(Iv::hull).unwrap()
        }
    }

    /// Narrow what `cond` being `is` says about the values it compares.
    pub(crate) fn assume(&mut self, cond: Reg, is: bool, undo: &mut Vec<(Reg, Iv, bool)>) {
        let Some((op, [a, b, _])) = self.made[cond as usize] else { return };
        let (op, a, b) = match (op, is) {
            (Op::Not, _) => return self.assume(a, !is, undo),
            (Op::And, true) | (Op::Or, false) => {
                self.assume(a, is, undo);
                return self.assume(b, is, undo);
            }
            // A failed comparison says nothing if either side may not be a number.
            (Op::Lt | Op::Le | Op::Gt | Op::Ge, false) if self.get(a).is_any() || self.get(b).is_any() => return,
            (Op::Lt, true) | (Op::Ge, false) => (Op::Lt, a, b),
            (Op::Gt, true) | (Op::Le, false) => (Op::Lt, b, a),
            (Op::Le, true) | (Op::Gt, false) => (Op::Le, a, b),
            (Op::Ge, true) | (Op::Lt, false) => (Op::Le, b, a),
            _ => return,
        };
        // Now a < b, or a <= b.
        let (x, y) = (self.get(a), self.get(b));
        if x.is_any() || y.is_any() {
            return;
        }
        if op == Op::Lt && x.lo >= 0.0 {
            self.not_zero(b, undo);
        }
        if op == Op::Lt && y.hi <= 0.0 {
            self.not_zero(a, undo);
        }
        self.narrow(a, iv(x.lo, x.hi.min(y.hi)), undo);
        self.narrow(b, iv(y.lo.max(x.lo), y.hi), undo);
    }

    pub(crate) fn restore(&mut self, undo: Vec<(Reg, Iv, bool)>) {
        for (r, v, z) in undo.into_iter().rev() {
            self.v[r as usize] = v;
            self.nonzero[r as usize] = z;
        }
    }

    fn narrow(&mut self, r: Reg, v: Iv, undo: &mut Vec<(Reg, Iv, bool)>) {
        if v.lo <= v.hi {
            undo.push((r, self.get(r), self.nonzero[r as usize]));
            self.v[r as usize] = v;
        }
    }

    fn not_zero(&mut self, r: Reg, undo: &mut Vec<(Reg, Iv, bool)>) {
        undo.push((r, self.get(r), self.nonzero[r as usize]));
        self.nonzero[r as usize] = true;
        if let Some((Op::Abs | Op::Neg | Op::Sqrt, a)) = self.made[r as usize] {
            self.not_zero(a[0], undo);
        }
    }

    /// False if a loop would not end.
    pub(crate) fn run(&mut self, nodes: &'a [Node]) -> bool {
        for n in nodes {
            match n {
                Node::Op { op, dst, args } => self.v[*dst as usize] = self.step(*op, args),
                Node::Param { dst, index } => self.v[*dst as usize] = self.param(*index),
                Node::If { cond, then, other, merge } => match self.get(*cond).truth() {
                    Some(c) => {
                        if !self.run(if c { then } else { other }) {
                            return false;
                        }
                        for m in merge {
                            self.v[m[0] as usize] = self.get(m[if c { 1 } else { 2 }]);
                        }
                    }
                    None => {
                        let mut sides: [Vec<Iv>; 2] = Default::default();
                        for (i, side) in [then, other].into_iter().enumerate() {
                            let mut undo = vec![];
                            self.assume(*cond, i == 0, &mut undo);
                            if !self.run(side) {
                                return false;
                            }
                            sides[i] = merge.iter().map(|m| self.get(m[1 + i])).collect();
                            self.restore(undo);
                        }
                        for (i, m) in merge.iter().enumerate() {
                            self.v[m[0] as usize] = sides[0][i].hull(sides[1][i]);
                        }
                    }
                },
                Node::Loop { init, body, brk, out, next, step } => {
                    self.set(init);
                    let mut left: Option<Vec<Iv>> = None;
                    let mut turns = 0;
                    loop {
                        if !self.run(body) {
                            return false;
                        }
                        let stop = self.get(*brk).truth();
                        if stop != Some(false) {
                            let now = out.iter().map(|o| self.get(o[1]));
                            left = Some(match left {
                                None => now.collect(),
                                Some(l) => l.into_iter().zip(now).map(|(a, b)| a.hull(b)).collect(),
                            });
                        }
                        if stop == Some(true) {
                            break;
                        }
                        turns += 1;
                        if turns > TURNS || !self.run(next) {
                            return false;
                        }
                        self.set(step);
                    }
                    for (o, v) in out.iter().zip(left.unwrap()) {
                        self.v[o[0] as usize] = v;
                    }
                }
            }
        }
        true
    }

    fn set(&mut self, pairs: &[[Reg; 2]]) {
        let v: Vec<Iv> = pairs.iter().map(|p| self.get(p[1])).collect();
        for (p, v) in pairs.iter().zip(v) {
            self.v[p[0] as usize] = v;
        }
    }
}

fn note(nodes: &[Node], made: &mut [Option<(Op, [Reg; 3])>]) {
    for n in nodes {
        match n {
            Node::Op { op, dst, args } => made[*dst as usize] = Some((*op, *args)),
            Node::If { then, other, .. } => {
                note(then, made);
                note(other, made);
            }
            Node::Loop { body, next, .. } => {
                note(body, made);
                note(next, made);
            }
            _ => {}
        }
    }
}
