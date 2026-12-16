//! [`Flat`] to instructions over lanes of points.
//!
//! Registers that are the same for every point (parameters, loop counters,
//! what is worked out from them) are scalars, computed once per chunk. The rest
//! are columns in a frame. A branch or loop that points take differently gets a
//! frame of its own holding only the points that take it, closed up.
use crate::lower::{Flat, Node, Reg};
use crate::ops::Op;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Arg {
    /// Column of the current frame
    V(u32),
    /// Scalar
    U(u32),
}

pub type Copies = Vec<(Arg, Arg)>;

#[derive(Debug)]
pub enum Ins {
    Scalar { op: Op, dst: u32, args: [u32; 3] },
    ScalarParam { dst: u32, index: u32 },
    Lanes { op: Op, dst: u32, args: [Arg; 3] },
    LanesParam { dst: u32, index: u32 },
    If { cond: u32, then: Vec<Ins>, other: Vec<Ins> },
    Loop { body: Vec<Ins>, brk: u32, next: Vec<Ins> },
    Copy(Copies),
    /// Split the points by a column and run each side on its own.
    Split { cond: u32, then: Side, other: Side },
    /// A loop the points leave at different times.
    Drain {
        slots: u32,
        /// (column here, column there), then the carried values' starts
        gather: Vec<(u32, u32)>,
        start: Vec<(Arg, Arg)>,
        body: Vec<Ins>,
        brk: u32,
        /// (column here, value there)
        out: Vec<(u32, Arg)>,
        /// Columns still wanted after a point leaves
        keep: Vec<u32>,
        next: Vec<Ins>,
        step: Copies,
    },
}

#[derive(Debug, Default)]
pub struct Side {
    pub slots: u32,
    pub gather: Vec<(u32, u32)>,
    pub code: Vec<Ins>,
    pub out: Vec<(u32, Out)>,
}

#[derive(Debug, Clone, Copy)]
pub enum Out {
    Inner(u32),
    Outer(u32),
    Scalar(u32),
}

#[derive(Debug)]
pub struct Tape {
    pub code: Vec<Ins>,
    pub slots: u32,
    pub scalars: u32,
    pub consts: Vec<(u32, f64)>,
    pub n_params: u32,
    pub point: [Option<u32>; 3],
    pub result: Arg,
    /// Columns in the deepest nest of frames
    pub depth: u32,
}

/// A varying If with at most this many instructions runs both sides and selects.
const SMALL: usize = 12;

pub fn compile(f: &Flat) -> Tape {
    let mut f = f.clone();
    let mut vary = vec![false; f.n_regs as usize];
    vary[..3].fill(true);
    while varying(&f.nodes, &mut vary) {}
    flatten(&mut f.nodes, &vary);

    let mut scalar = vec![u32::MAX; f.n_regs as usize];
    let mut n = 0;
    for r in 0..f.n_regs as usize {
        if !vary[r] {
            scalar[r] = n;
            n += 1;
        }
    }
    let c = Compiler { vary: &vary, scalar: &scalar };
    let mut frame = Frame::new(&c, &[&f.nodes], &[], &[f.result], false);
    for r in 0..3 {
        frame.begin(r, 0);
    }
    frame.assign();
    let code = c.list(&f.nodes, &frame);
    let depth = frame.n + depth(&code);
    Tape {
        slots: frame.n,
        scalars: n,
        consts: f.consts.iter().map(|c| (scalar[c.0 as usize], c.1)).collect(),
        n_params: f.n_params,
        point: [0, 1, 2].map(|r| frame.slot.get(&r).copied()),
        result: c.arg(f.result, &frame),
        code,
        depth,
    }
}

fn depth(code: &[Ins]) -> u32 {
    code.iter().map(|i| match i {
        Ins::If { then, other, .. } => depth(then).max(depth(other)),
        Ins::Loop { body, next, .. } => depth(body).max(depth(next)),
        Ins::Split { then, other, .. } => (then.slots + depth(&then.code)).max(other.slots + depth(&other.code)),
        Ins::Drain { slots, body, next, .. } => slots + depth(body).max(depth(next)),
        _ => 0,
    }).max().unwrap_or(0)
}

fn varying(nodes: &[Node], v: &mut [bool]) -> bool {
    let mut changed = false;
    let mut set = |v: &mut [bool], r: Reg, on: bool| changed |= on && !std::mem::replace(&mut v[r as usize], true);
    for n in nodes {
        match n {
            Node::Op { op, dst, args } => {
                let on = args[..op.arity()].iter().any(|a| v[*a as usize]);
                set(v, *dst, on)
            }
            Node::Param { dst, index } => { let on = v[*index as usize]; set(v, *dst, on) }
            Node::If { cond, then, other, merge } => {
                let inner = varying(then, v) | varying(other, v);
                for m in merge {
                    let on = [*cond, m[1], m[2]].iter().any(|r| v[*r as usize]);
                    set(v, m[0], on);
                }
                set(&mut [false], 0, inner);
            }
            Node::Loop { init, body, brk, out, next, step } => {
                for [m, w] in init.iter().chain(step) {
                    let on = v[*w as usize];
                    set(v, *m, on);
                }
                let inner = varying(body, v) | varying(next, v);
                for [o, w] in out {
                    let on = v[*brk as usize] || v[*w as usize];
                    set(v, *o, on);
                }
                set(&mut [false], 0, inner);
            }
        }
    }
    changed
}

/// Turn small varying Ifs into selects.
fn flatten(nodes: &mut Vec<Node>, vary: &[bool]) {
    let mut out = vec![];
    for mut n in nodes.drain(..) {
        match &mut n {
            Node::If { cond, then, other, merge } => {
                flatten(then, vary);
                flatten(other, vary);
                let plain = |s: &[Node]| s.iter().all(|n| match n {
                    Node::Op { op, .. } => !matches!(op, Op::Sin | Op::Cos | Op::Tan | Op::Asin | Op::Acos | Op::Atan | Op::Exp
                        | Op::Log | Op::Hypot | Op::Atan2 | Op::Pow),
                    Node::Param { index, .. } => !vary[*index as usize],
                    _ => false,
                });
                if vary[*cond as usize] && then.len() + other.len() <= SMALL && plain(then) && plain(other) {
                    out.append(then);
                    out.append(other);
                    out.extend(merge.iter().map(|m| Node::Op { op: Op::Select, dst: m[0], args: [m[2], m[1], *cond] }));
                    continue;
                }
            }
            Node::Loop { body, next, .. } => {
                flatten(body, vary);
                flatten(next, vary);
            }
            _ => {}
        }
        out.push(n);
    }
    *nodes = out;
}

struct Compiler<'a> {
    vary: &'a [bool],
    scalar: &'a [u32],
}

/// Which column each varying register of one frame lives in. Lifetimes run over
/// positions in the code; a column is reused only after its last reader, so an
/// instruction never writes over its own operands.
struct Frame<'a, 'c> {
    c: &'a Compiler<'c>,
    life: std::collections::BTreeMap<Reg, (usize, usize)>,
    loops: Vec<(usize, usize)>,
    uses: Vec<(Reg, usize)>,
    slot: std::collections::HashMap<Reg, u32>,
    n: u32,
    at: usize,
}

impl<'a, 'c> Frame<'a, 'c> {
    /// `given` are columns filled before the code runs, `wanted` are read after it.
    /// `around`: the code is the body of a loop, so `given` must outlast it.
    fn new(c: &'a Compiler<'c>, parts: &[&[Node]], given: &[Reg], wanted: &[Reg], around: bool) -> Self {
        let mut f = Frame { c, life: Default::default(), loops: vec![], uses: vec![], slot: Default::default(), n: 0, at: 1 };
        for r in given {
            f.begin(*r, 0);
        }
        for p in parts {
            f.walk(p);
        }
        let end = f.at;
        for r in wanted {
            f.uses.push((*r, end));
        }
        if around {
            for r in given {
                f.uses.push((*r, end));
            }
        }
        f
    }

    fn begin(&mut self, r: Reg, at: usize) {
        if self.c.vary[r as usize] {
            self.life.entry(r).or_insert((at, at));
        }
    }

    fn walk(&mut self, nodes: &[Node]) {
        for n in nodes {
            self.at += 1;
            let at = self.at;
            match n {
                Node::Op { op, dst, args } => {
                    self.uses.extend(args[..op.arity()].iter().map(|a| (*a, at)));
                    self.begin(*dst, at);
                }
                Node::Param { dst, index } => {
                    self.uses.push((*index, at));
                    self.begin(*dst, at);
                }
                Node::If { cond, then, other, merge } => {
                    self.uses.push((*cond, at));
                    for m in merge {
                        self.begin(m[0], at);
                    }
                    if self.c.vary[*cond as usize] {
                        let mut r = vec![];
                        reads(then, &mut r);
                        reads(other, &mut r);
                        self.uses.extend(r.into_iter().chain(merge.iter().flat_map(|m| [m[1], m[2]])).map(|r| (r, at)));
                    } else {
                        self.walk(then);
                        self.at += 1;
                        let e = self.at;
                        self.uses.extend(merge.iter().map(|m| (m[1], e)));
                        self.walk(other);
                        self.at += 1;
                        let e = self.at;
                        self.uses.extend(merge.iter().map(|m| (m[2], e)));
                    }
                }
                Node::Loop { init, body, brk, out, next, step } => {
                    if self.c.vary[*brk as usize] {
                        let mut r = vec![];
                        reads(body, &mut r);
                        reads(next, &mut r);
                        self.uses.extend(r.into_iter().chain(init.iter().map(|m| m[1])).map(|r| (r, at)));
                        self.uses.extend(out.iter().chain(step).map(|m| (m[1], at)));
                        for m in out {
                            self.begin(m[0], at);
                        }
                        continue;
                    }
                    self.uses.extend(init.iter().map(|m| (m[1], at)));
                    for m in init {
                        self.begin(m[0], at);
                    }
                    self.walk(body);
                    self.walk(next);
                    self.at += 1;
                    let end = self.at;
                    self.loops.push((at, end));
                    self.uses.extend(init.iter().map(|m| (m[0], end)));
                    self.uses.extend(out.iter().chain(step).map(|m| (m[1], end)));
                    for m in out {
                        // Written before the loop's last values are done with.
                        self.begin(m[0], at);
                        self.uses.push((m[0], end));
                    }
                }
            }
        }
    }

    fn assign(&mut self) {
        for &(r, at) in &self.uses {
            // A register from outside this frame is the parent's business.
            let Some(l) = self.life.get_mut(&r) else { continue };
            let mut end = at;
            for &(s, e) in &self.loops {
                // Read in a loop it was made before: it must last for every turn.
                if l.0 < s && s <= at && at <= e {
                    end = end.max(e);
                }
            }
            l.1 = l.1.max(end);
        }
        let mut order: Vec<(usize, usize, Reg)> = self.life.iter().map(|(r, l)| (l.0, l.1, *r)).collect();
        order.sort();
        let mut busy: std::collections::BinaryHeap<std::cmp::Reverse<(usize, u32)>> = Default::default();
        let mut free: Vec<u32> = vec![];
        for (s, e, r) in order {
            while let Some(&std::cmp::Reverse((end, slot))) = busy.peek() {
                if end >= s {
                    break;
                }
                busy.pop();
                free.push(slot);
            }
            let slot = free.pop().unwrap_or_else(|| { self.n += 1; self.n - 1 });
            self.slot.insert(r, slot);
            busy.push(std::cmp::Reverse((e, slot)));
        }
    }
}

/// Every register read by the nodes (some are also made by them).
fn reads(nodes: &[Node], out: &mut Vec<Reg>) {
    for n in nodes {
        match n {
            Node::Op { op, args, .. } => out.extend(&args[..op.arity()]),
            Node::Param { index, .. } => out.push(*index),
            Node::If { cond, then, other, merge } => {
                out.push(*cond);
                reads(then, out);
                reads(other, out);
                out.extend(merge.iter().flat_map(|m| [m[1], m[2]]));
            }
            Node::Loop { init, body, brk, out: o, next, step } => {
                out.push(*brk);
                reads(body, out);
                reads(next, out);
                out.extend(init.iter().chain(o).chain(step).map(|m| m[1]));
            }
        }
    }
}

fn makes(nodes: &[Node], out: &mut std::collections::HashSet<Reg>) {
    for n in nodes {
        match n {
            Node::Op { dst, .. } | Node::Param { dst, .. } => { out.insert(*dst); }
            Node::If { then, other, merge, .. } => {
                makes(then, out);
                makes(other, out);
                out.extend(merge.iter().map(|m| m[0]));
            }
            Node::Loop { init, body, out: o, next, .. } => {
                makes(body, out);
                makes(next, out);
                out.extend(init.iter().chain(o).map(|m| m[0]));
            }
        }
    }
}

impl Compiler<'_> {
    fn arg(&self, r: Reg, f: &Frame) -> Arg {
        if self.vary[r as usize] { Arg::V(f.slot[&r]) } else { Arg::U(self.scalar[r as usize]) }
    }

    /// Varying registers the nodes read but don't make, in order, once each.
    fn inputs(&self, parts: &[&[Node]], also: &[Reg], made: &std::collections::HashSet<Reg>) -> Vec<Reg> {
        let mut r = also.to_vec();
        for p in parts {
            reads(p, &mut r);
        }
        r.sort();
        r.dedup();
        r.retain(|r| self.vary[*r as usize] && !made.contains(r));
        r
    }

    fn list(&self, nodes: &[Node], f: &Frame) -> Vec<Ins> {
        let mut code = vec![];
        let col = |r: Reg, f: &Frame| f.slot[&r];
        for n in nodes {
            match n {
                Node::Op { op, dst, args } => code.push(if self.vary[*dst as usize] {
                    let mut a = [Arg::U(0); 3];
                    for i in 0..3 {
                        a[i] = self.arg(args[if i < op.arity() { i } else { 0 }], f);
                    }
                    Ins::Lanes { op: *op, dst: col(*dst, f), args: a }
                } else {
                    Ins::Scalar { op: *op, dst: self.scalar[*dst as usize], args: args.map(|a| self.scalar[a as usize]) }
                }),
                Node::Param { dst, index } => code.push(if self.vary[*dst as usize] {
                    Ins::LanesParam { dst: col(*dst, f), index: col(*index, f) }
                } else {
                    Ins::ScalarParam { dst: self.scalar[*dst as usize], index: self.scalar[*index as usize] }
                }),
                Node::If { cond, then, other, merge } if self.vary[*cond as usize] => code.push(Ins::Split {
                    cond: col(*cond, f),
                    then: self.side(then, merge, 1, f),
                    other: self.side(other, merge, 2, f),
                }),
                Node::If { cond, then, other, merge } => {
                    let (mut a, mut b) = (self.list(then, f), self.list(other, f));
                    a.push(Ins::Copy(merge.iter().map(|m| (self.arg(m[0], f), self.arg(m[1], f))).collect()));
                    b.push(Ins::Copy(merge.iter().map(|m| (self.arg(m[0], f), self.arg(m[2], f))).collect()));
                    code.push(Ins::If { cond: self.scalar[*cond as usize], then: a, other: b });
                }
                Node::Loop { init, body, brk, out, next, step } if self.vary[*brk as usize] => {
                    let mut made = Default::default();
                    makes(body, &mut made);
                    makes(next, &mut made);
                    made.extend(init.iter().map(|m| m[0]));
                    let mut ends: Vec<Reg> = out.iter().chain(step).map(|m| m[1]).collect();
                    ends.push(*brk);
                    let inputs = self.inputs(&[body, next], &ends, &made);
                    let mut given = inputs.clone();
                    given.extend(init.iter().map(|m| m[0]));
                    let mut g = Frame::new(self, &[body, next], &given, &ends, true);
                    g.assign();
                    // What `next` and the following turn still read
                    let mut later = Default::default();
                    makes(next, &mut later);
                    let after: Vec<Reg> = step.iter().map(|m| m[1]).collect();
                    let mut keep = self.inputs(&[next], &after, &later);
                    keep.extend(&inputs);
                    keep.sort();
                    keep.dedup();
                    code.push(Ins::Drain {
                        slots: g.n,
                        gather: inputs.iter().map(|r| (col(*r, f), col(*r, &g))).collect(),
                        start: init.iter().map(|m| (self.arg(m[0], &g), self.arg(m[1], f))).collect(),
                        body: self.list(body, &g),
                        brk: col(*brk, &g),
                        out: out.iter().map(|m| (col(m[0], f), self.arg(m[1], &g))).collect(),
                        keep: keep.iter().map(|r| col(*r, &g)).collect(),
                        next: self.list(next, &g),
                        step: step.iter().map(|m| (self.arg(m[0], &g), self.arg(m[1], &g))).collect(),
                    });
                }
                Node::Loop { init, body, brk, out, next, step } => {
                    let copies = |v: &Vec<[Reg; 2]>| Ins::Copy(v.iter().map(|m| (self.arg(m[0], f), self.arg(m[1], f))).collect());
                    code.push(copies(init));
                    let mut b = self.list(body, f);
                    b.push(copies(out));
                    let mut n = self.list(next, f);
                    n.push(copies(step));
                    code.push(Ins::Loop { body: b, brk: self.scalar[*brk as usize], next: n });
                }
            }
        }
        code
    }

    fn side(&self, nodes: &[Node], merge: &[[Reg; 3]], which: usize, f: &Frame) -> Side {
        let mut made = Default::default();
        makes(nodes, &mut made);
        let inputs = self.inputs(&[nodes], &[], &made);
        let ends: Vec<Reg> = merge.iter().map(|m| m[which]).collect();
        let mut g = Frame::new(self, &[nodes], &inputs, &ends, false);
        g.assign();
        Side {
            slots: g.n,
            gather: inputs.iter().map(|r| (f.slot[r], g.slot[r])).collect(),
            code: self.list(nodes, &g),
            out: merge.iter().map(|m| {
                let r = m[which];
                (f.slot[&m[0]], if !self.vary[r as usize] {
                    Out::Scalar(self.scalar[r as usize])
                } else if made.contains(&r) {
                    Out::Inner(g.slot[&r])
                } else {
                    Out::Outer(f.slot[&r])
                })
            }).collect(),
        }
    }
}
