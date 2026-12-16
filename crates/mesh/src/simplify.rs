//! Edge collapse in order of cost, every collapse checked before it is made.
//!
//! Promises, each checked at the moment of the collapse (`Simplifier::check`):
//! * the moved vertex is within `tolerance`, in root mean square, of the planes
//!   of the original triangles it stands for (Garland and Heckbert's quadrics,
//!   divided by the number of planes);
//! * the moved vertex, and the centroid and edge midpoints of every triangle
//!   changed, read within `tolerance` of zero on the sampled grid;
//! * the link condition, so the mesh stays manifold and keeps its genus;
//! * no surviving triangle turns more than `max_turn_deg` or becomes a sliver;
//! * a vertex on an edge with other than two triangles never moves.
//!
//! An edge that fails a check is set aside and tried again once a triangle near
//! it has changed, so the result does not depend on when an edge came up first.
use crate::grid::Grid;

type V3 = [f64; 3];

#[inline]
fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
#[inline]
fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
fn mid(a: V3, b: V3) -> V3 {
    [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), 0.5 * (a[2] + b[2])]
}

#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub tolerance: f64,
    pub max_turn_deg: f64,
    /// Keep the list of collapses, for a test to replay.
    pub log: bool,
}

/// One collapse: `gone` was merged into `kept`, which moved to `at`.
#[derive(Clone, Copy, Debug)]
pub struct Collapse {
    pub kept: u32,
    pub gone: u32,
    pub at: V3,
}

/// How often each check was the first to refuse an edge.
#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    pub tried: u64,
    pub collapsed: u64,
    pub link: u64,
    pub turn: u64,
    pub sliver: u64,
    pub probe: u64,
}

pub struct Output {
    pub vertices: Vec<V3>,
    pub faces: Vec<[u32; 3]>,
    /// For each output vertex, the input vertex it was.
    pub kept: Vec<u32>,
    pub log: Vec<Collapse>,
    pub stats: Stats,
}

/// The sum of squared distances to a set of planes: a symmetric 4x4, and how many.
#[derive(Clone, Copy, Default)]
struct Quadric {
    m: [f64; 10],
    planes: f64,
}

impl Quadric {
    fn plane(n: V3, d: f64) -> Self {
        let [a, b, c] = n;
        Quadric { m: [a * a, a * b, a * c, a * d, b * b, b * c, b * d, c * c, c * d, d * d], planes: 1.0 }
    }
    #[inline]
    fn plus(&self, o: &Self) -> Self {
        let mut r = *self;
        for (x, y) in r.m.iter_mut().zip(o.m) {
            *x += y;
        }
        r.planes += o.planes;
        r
    }
    /// Mean squared distance of `p` to the planes.
    #[inline]
    fn mean_square(&self, p: V3) -> f64 {
        let [x, y, z] = p;
        let m = &self.m;
        let s = m[0] * x * x + m[4] * y * y + m[7] * z * z + m[9]
            + 2.0 * (m[1] * x * y + m[2] * x * z + m[5] * y * z + m[3] * x + m[6] * y + m[8] * z);
        s.max(0.0) / self.planes.max(1.0)
    }
}

/// An edge waiting to be tried. `age` is the sum of its ends' ages when it was
/// costed: ages only grow, so it matches exactly while neither end has changed.
#[derive(Clone, Copy)]
struct Entry {
    u: u32,
    v: u32,
    age: u32,
    bucket: u32,
}

/// A priority queue with the priority rounded into `BUCKETS` steps, first in
/// first out within a step, so pushing and popping cost the same however many
/// edges wait. (A binary heap of every edge spent most of the run in cache
/// misses.) Steps are even in the fourth root of the priority: a fine mesh has
/// nearly all its costs far below the tolerance squared.
struct Queue {
    buckets: Vec<(Vec<Entry>, usize)>,
    first: usize,
    top: f64,
}

const BUCKETS: usize = 1024;

/// What an edge's squared length adds to its priority. Only the order depends
/// on it, not what is allowed. Without it a flat region, where every collapse
/// costs nothing, feeds one vertex until it has a hundred long thin triangles.
/// At 1e-2 and above, curved shapes end with up to 14% more triangles
/// (`bench/count_sweep.py`).
const PER_LENGTH2: f64 = 1e-4;

impl Queue {
    fn new(top: f64) -> Self {
        Queue { buckets: (0..BUCKETS).map(|_| (vec![], 0)).collect(), first: BUCKETS, top }
    }
    #[inline]
    fn bucket(&self, priority: f64) -> u32 {
        ((priority / self.top).sqrt().sqrt() * (BUCKETS - 1) as f64).min((BUCKETS - 1) as f64) as u32
    }
    #[inline]
    fn push(&mut self, e: Entry) {
        self.first = self.first.min(e.bucket as usize);
        self.buckets[e.bucket as usize].0.push(e);
    }
    #[inline]
    fn pop(&mut self) -> Option<Entry> {
        while let Some((b, at)) = self.buckets.get_mut(self.first) {
            if let Some(&e) = b.get(*at) {
                *at += 1;
                return Some(e);
            }
            b.clear();
            *at = 0;
            self.first += 1;
        }
        None
    }
}

const NONE: u32 = u32::MAX;

/// An edge that failed a check, in a list at each of its two ends.
#[derive(Clone, Copy)]
struct Parked {
    entry: Entry,
    next: [u32; 2],
    waiting: bool,
}

struct Simplifier<'a> {
    grid: Grid<'a>,
    tol: f64,
    tol2: f64,
    cos_turn: f64,
    centre: V3,
    v: Vec<V3>,
    q: Vec<Quadric>,
    f: Vec<[u32; 3]>,
    face_alive: Vec<bool>,
    locked: Vec<bool>,
    alive: Vec<bool>,
    age: Vec<u32>,
    /// Each vertex's triangles: `refs[start..start + len]`. A merged vertex's
    /// list is written afresh at the end.
    start: Vec<u32>,
    len: Vec<u32>,
    refs: Vec<u32>,
    mark: Vec<u32>,
    epoch: u32,
    queue: Queue,
    parked: Vec<Parked>,
    parked_at: Vec<u32>,
    ring: Vec<u32>,
    stats: Stats,
}

enum Refused {
    Link,
    Turn,
    Sliver,
    /// The new vertex itself is off the surface: no change nearby can cure that.
    Vertex,
    Probe,
}

/// Simplify a triangle mesh against the grid it was cut from.
pub fn simplify(vertices: &[V3], faces: &[[u32; 3]], grid: Grid, opt: &Options) -> Result<Output, String> {
    let n = vertices.len();
    if n >= NONE as usize || faces.len() >= (NONE / 4) as usize {
        return Err("mesh too large for 32-bit indices".into());
    }
    if let Some(t) = faces.iter().find(|t| t.iter().any(|&i| i as usize >= n)) {
        return Err(format!("triangle {t:?} names a vertex past the {n} given"));
    }
    if vertices.iter().flatten().any(|x| !x.is_finite()) {
        return Err("a vertex is not finite".into());
    }
    if opt.tolerance.is_nan() || opt.max_turn_deg.is_nan() {
        return Err("tolerance and max_turn_deg must be numbers".into());
    }
    if faces.is_empty() || opt.tolerance <= 0.0 {
        return Ok(Output { vertices: vertices.to_vec(), faces: faces.to_vec(), kept: (0..n as u32).collect(),
                           log: vec![], stats: Stats::default() });
    }
    let mut s = Simplifier::new(vertices, faces, grid, opt);
    let mut log = vec![];
    s.run(if opt.log { Some(&mut log) } else { None });
    Ok(s.finish(log))
}

impl<'a> Simplifier<'a> {
    fn new(vertices: &[V3], faces: &[[u32; 3]], grid: Grid<'a>, opt: &Options) -> Self {
        let n = vertices.len();
        // A triangle that names a vertex twice has no area and no place in the topology.
        let f: Vec<[u32; 3]> = faces.iter().copied().filter(|t| t[0] != t[1] && t[1] != t[2] && t[2] != t[0]).collect();

        let mut len = vec![0u32; n];
        for &i in f.iter().flatten() {
            len[i as usize] += 1;
        }
        let mut start = vec![0u32; n];
        let mut at = 0;
        for (s, l) in start.iter_mut().zip(&len) {
            *s = at;
            at += l;
        }
        let mut fill = start.clone();
        let mut refs = vec![0u32; at as usize];
        refs.reserve(at as usize);
        for (k, t) in f.iter().enumerate() {
            for &i in t {
                refs[fill[i as usize] as usize] = k as u32;
                fill[i as usize] += 1;
            }
        }

        // Quadrics about the middle of the mesh, so a part far from the origin loses no precision.
        let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for p in vertices {
            for a in 0..3 {
                lo[a] = lo[a].min(p[a]);
                hi[a] = hi[a].max(p[a]);
            }
        }
        let centre = mid(lo, hi);
        let mut q = vec![Quadric::default(); n];
        for t in &f {
            let [a, b, c] = t.map(|i| sub(vertices[i as usize], centre));
            let nn = cross(sub(b, a), sub(c, a));
            let l = dot(nn, nn).sqrt();
            let mut plane = Quadric { planes: 1.0, ..Default::default() }; // no area: counted, but holds nothing
            if l >= 1e-300 {
                let nn = nn.map(|x| x / l);
                plane = Quadric::plane(nn, -dot(nn, a));
            }
            for &i in t {
                q[i as usize] = q[i as usize].plus(&plane);
            }
        }
        let tol = opt.tolerance;
        Simplifier {
            grid, tol, tol2: tol * tol, cos_turn: opt.max_turn_deg.to_radians().cos(), centre,
            v: vertices.to_vec(), q, face_alive: vec![true; f.len()], f,
            locked: vec![false; n], alive: vec![true; n], age: vec![0; n],
            start, len, refs, mark: vec![0; n], epoch: 0,
            queue: Queue::new(tol * tol), parked: vec![], parked_at: vec![NONE; n], ring: vec![], stats: Stats::default(),
        }
    }

    #[inline]
    fn faces_of(&self, u: u32) -> &[u32] {
        let s = self.start[u as usize] as usize;
        &self.refs[s..s + self.len[u as usize] as usize]
    }

    /// The neighbours of `u`, each once, into `self.ring`.
    fn gather_ring(&mut self, u: u32) {
        self.epoch += 1;
        self.ring.clear();
        let s = self.start[u as usize] as usize;
        for k in s..s + self.len[u as usize] as usize {
            for w in self.f[self.refs[k] as usize] {
                if w != u && self.mark[w as usize] != self.epoch {
                    self.mark[w as usize] = self.epoch;
                    self.ring.push(w);
                }
            }
        }
    }

    /// Lock the ends of every edge with other than two triangles.
    fn lock(&mut self) {
        let mut uses = vec![0u8; self.v.len()];
        for u in 0..self.v.len() as u32 {
            self.gather_ring(u);
            for &k in self.faces_of(u) {
                for w in self.f[k as usize] {
                    uses[w as usize] = uses[w as usize].saturating_add(1);
                }
            }
            if self.ring.iter().any(|&w| uses[w as usize] != 2) {
                self.locked[u as usize] = true; // the other end finds the same edge from its side
            }
            uses[u as usize] = 0;
            for &w in &self.ring {
                uses[w as usize] = 0;
            }
        }
    }

    /// (u, v, where, mean square error): v merges into u. A locked end is u, and stays put.
    #[inline]
    fn plan(&self, a: u32, b: u32) -> Option<(u32, u32, V3, f64)> {
        let (la, lb) = (self.locked[a as usize], self.locked[b as usize]);
        if la && lb {
            return None;
        }
        let (u, v) = if lb || (!la && b < a) { (b, a) } else { (a, b) };
        let q = self.q[u as usize].plus(&self.q[v as usize]);
        let (pu, pv) = (self.v[u as usize], self.v[v as usize]);
        let cu = q.mean_square(sub(pu, self.centre));
        if la || lb {
            return Some((u, v, pu, cu));
        }
        let pm = mid(pu, pv);
        let cv = q.mean_square(sub(pv, self.centre));
        let cm = q.mean_square(sub(pm, self.centre));
        Some(if cm <= cu && cm <= cv { (u, v, pm, cm) } else if cv < cu { (u, v, pv, cv) } else { (u, v, pu, cu) })
    }

    #[inline]
    fn entry(&self, a: u32, b: u32) -> Option<Entry> {
        let (u, v, _, cost) = self.plan(a, b)?;
        if cost > self.tol2 {
            return None;
        }
        let d = sub(self.v[u as usize], self.v[v as usize]);
        let bucket = self.queue.bucket(cost + PER_LENGTH2 * dot(d, d));
        Some(Entry { u, v, age: self.age[u as usize].wrapping_add(self.age[v as usize]), bucket })
    }

    #[inline]
    fn current(&self, e: &Entry) -> bool {
        self.alive[e.u as usize] && self.alive[e.v as usize]
            && self.age[e.u as usize].wrapping_add(self.age[e.v as usize]) == e.age
    }

    fn run(&mut self, mut log: Option<&mut Vec<Collapse>>) {
        self.lock();
        for k in 0..self.f.len() {
            let t = self.f[k];
            for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                // Consistent winding: an inner edge comes up once each way round.
                if a < b {
                    if let Some(e) = self.entry(a, b) {
                        self.queue.push(e);
                    }
                }
            }
        }
        while let Some(e) = self.queue.pop() {
            if !self.current(&e) {
                continue;
            }
            let Some((u, v, p, _)) = self.plan(e.u, e.v) else { continue };
            self.stats.tried += 1;
            match self.check(u, v, p) {
                Ok(()) => {
                    self.collapse(u, v, p);
                    if let Some(l) = log.as_deref_mut() {
                        l.push(Collapse { kept: u, gone: v, at: p });
                    }
                }
                Err(why) => {
                    match why {
                        Refused::Link => self.stats.link += 1,
                        Refused::Turn => self.stats.turn += 1,
                        Refused::Sliver => self.stats.sliver += 1,
                        Refused::Vertex => {
                            self.stats.probe += 1;
                            continue;
                        }
                        Refused::Probe => self.stats.probe += 1,
                    }
                    self.park(e);
                }
            }
        }
    }

    fn check(&mut self, u: u32, v: u32, p: V3) -> Result<(), Refused> {
        let near = |x: f64| x.abs() <= self.tol; // false for NaN
        if !near(self.grid.at(p)) {
            return Err(Refused::Vertex);
        }
        // Link condition: exactly two common neighbours ...
        self.epoch += 2;
        let (at_u, shared) = (self.epoch - 1, self.epoch);
        for k in 0..self.len[u as usize] {
            for w in self.f[self.refs[(self.start[u as usize] + k) as usize] as usize] {
                self.mark[w as usize] = at_u;
            }
        }
        self.mark[u as usize] = 0;
        self.mark[v as usize] = 0;
        let mut common = 0;
        for k in 0..self.len[v as usize] {
            for w in self.f[self.refs[(self.start[v as usize] + k) as usize] as usize] {
                if self.mark[w as usize] == at_u {
                    self.mark[w as usize] = shared;
                    common += 1;
                }
            }
        }
        if common != 2 {
            return Err(Refused::Link);
        }
        // ... and no triangle on those two at both ends (a tetrahedron would fold flat).
        let caps = |x: u32| self.faces_of(x).iter().any(|&k| {
            self.f[k as usize].iter().filter(|&&w| self.mark[w as usize] == shared).count() == 2
        });
        if caps(u) && caps(v) {
            return Err(Refused::Link);
        }

        // Shape first (cheap), then the grid.
        for x in [u, v] {
            let other = if x == u { v } else { u };
            for &k in self.faces_of(x) {
                let t = self.f[k as usize];
                if t.contains(&other) {
                    continue; // goes with the edge
                }
                let old = t.map(|i| self.v[i as usize]);
                let new = [0, 1, 2].map(|i| if t[i] == x { p } else { old[i] });
                let a = cross(sub(old[1], old[0]), sub(old[2], old[0]));
                let b = cross(sub(new[1], new[0]), sub(new[2], new[0]));
                let (la, lb) = (dot(a, a).sqrt(), dot(b, b).sqrt());
                if lb < 1e-6 * la.max(1e-300) {
                    return Err(Refused::Sliver);
                }
                if dot(a, b) / (la * lb).max(1e-300) < self.cos_turn {
                    return Err(Refused::Turn);
                }
            }
        }
        for x in [u, v] {
            let other = if x == u { v } else { u };
            for &k in self.faces_of(x) {
                let t = self.f[k as usize];
                if t.contains(&other) {
                    continue;
                }
                let [a, b, c] = t.map(|i| if i == x { p } else { self.v[i as usize] });
                let centroid = [0, 1, 2].map(|i| (a[i] + b[i] + c[i]) / 3.0);
                if !(near(self.grid.at(centroid)) && near(self.grid.at(mid(a, b)))
                    && near(self.grid.at(mid(b, c))) && near(self.grid.at(mid(c, a)))) {
                    return Err(Refused::Probe);
                }
            }
        }
        Ok(())
    }

    fn collapse(&mut self, u: u32, v: u32, p: V3) {
        self.stats.collapsed += 1;
        let (ui, vi) = (u as usize, v as usize);
        self.q[ui] = self.q[ui].plus(&self.q[vi]);
        self.v[ui] = p;
        self.alive[vi] = false;
        self.age[ui] += 1;
        let begin = self.refs.len() as u32;
        for x in [u, v] {
            let s = self.start[x as usize] as usize;
            for at in s..s + self.len[x as usize] as usize {
                let k = self.refs[at];
                let t = self.f[k as usize];
                if t.contains(&u) && t.contains(&v) {
                    if x == u {
                        self.face_alive[k as usize] = false;
                        for w in t {
                            if w != u && w != v {
                                self.drop_ref(w, k);
                            }
                        }
                    }
                } else {
                    if x == v {
                        for w in self.f[k as usize].iter_mut() {
                            if *w == v {
                                *w = u;
                            }
                        }
                    }
                    self.refs.push(k);
                }
            }
        }
        self.start[ui] = begin;
        self.len[ui] = self.refs.len() as u32 - begin;

        self.gather_ring(u);
        let ring = std::mem::take(&mut self.ring);
        for &w in &ring {
            if let Some(e) = self.entry(u, w) {
                self.queue.push(e);
            }
            self.unpark(w);
        }
        self.ring = ring;
    }

    fn drop_ref(&mut self, w: u32, k: u32) {
        let s = self.start[w as usize] as usize;
        let n = self.len[w as usize] as usize;
        if let Some(i) = self.refs[s..s + n].iter().position(|&x| x == k) {
            self.refs.swap(s + i, s + n - 1);
            self.len[w as usize] -= 1;
        }
    }

    fn park(&mut self, entry: Entry) {
        let id = self.parked.len() as u32;
        let next = [self.parked_at[entry.u as usize], self.parked_at[entry.v as usize]];
        self.parked.push(Parked { entry, next, waiting: true });
        self.parked_at[entry.u as usize] = id;
        self.parked_at[entry.v as usize] = id;
    }

    /// A triangle at `w` changed: try the edges that failed there again.
    fn unpark(&mut self, w: u32) {
        let mut id = std::mem::replace(&mut self.parked_at[w as usize], NONE);
        while id != NONE {
            let k = &mut self.parked[id as usize];
            id = k.next[(k.entry.v == w) as usize];
            let entry = k.entry;
            if std::mem::replace(&mut k.waiting, false) && self.current(&entry) {
                self.queue.push(entry);
            }
        }
    }

    fn finish(self, log: Vec<Collapse>) -> Output {
        let mut index = vec![NONE; self.v.len()];
        let (mut vertices, mut kept) = (vec![], vec![]);
        for (i, &a) in self.alive.iter().enumerate() {
            if a {
                index[i] = kept.len() as u32;
                kept.push(i as u32);
                vertices.push(self.v[i]);
            }
        }
        let faces = self.f.iter().zip(&self.face_alive).filter(|(_, &a)| a)
            .map(|(t, _)| t.map(|i| index[i as usize])).collect();
        Output { vertices, faces, kept, log, stats: self.stats }
    }
}
