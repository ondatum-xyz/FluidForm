//! Sampling a formula on a grid, leaving out the blocks its surface can't reach.
use crate::exec::LANES;
use crate::interval::{iv, Bounder, Iv};
use crate::lower::Flat;
use crate::special::specialise;
use crate::tape::{compile, Tape};
use rayon::prelude::*;

/// Cells along a block, the unit that is sampled or left out.
pub const BLOCK: usize = 8;
/// Blocks along a tile, the unit that gets its own shortened program.
const TILE: usize = 4;

#[derive(Clone, Copy, Debug)]
pub struct Lattice {
    pub origin: [f64; 3],
    pub step: [f64; 3],
    /// Samples along each axis; the last varies fastest.
    pub shape: [usize; 3],
}

impl Lattice {
    pub fn at(&self, axis: usize, i: usize) -> f64 {
        self.origin[axis] + self.step[axis] * i as f64
    }
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Plan {
    /// Sample everything.
    pub full: bool,
    /// Keep every block that may hold a value this close to zero, not only a
    /// change of sign: what the simplifier needs to judge by `tolerance`.
    pub band: f64,
    /// A bound on the formula's slope, if one was declared.
    pub lipschitz: Option<f64>,
}

pub struct Sampled {
    /// Where a block was left out: a bound of the formula there, of its sign and beyond `band`.
    pub values: Vec<f32>,
    pub blocks: usize,
    pub kept: usize,
    /// Samples worked out
    pub points: usize,
}

struct Tile {
    tape: Option<Tape>,
    /// For each of its blocks: None to sample, or the value to leave.
    blocks: Vec<Option<f32>>,
}

/// Round away from zero, so a bound stays one.
fn outward(v: f64) -> f32 {
    let f = v as f32;
    if (f as f64).abs() < v.abs() { if f > 0.0 { f.next_up() } else { f.next_down() } } else { f }
}

struct Out(*mut f32);
// SAFETY: tiles own disjoint samples, so no two threads write one place.
unsafe impl Sync for Out {}

pub fn sample(f: &Flat, params: &[f64], g: &Lattice, plan: &Plan) -> Sampled {
    assert!(g.shape.iter().all(|s| *s >= 2), "a grid needs two samples along each axis");
    let whole = compile(f);
    let nb = g.shape.map(|s| (s - 1).div_ceil(BLOCK));
    let nt = nb.map(|b| b.div_ceil(TILE));
    let split = |t: usize, n: [usize; 3]| [t / (n[1] * n[2]), t / n[2] % n[1], t % n[2]];
    let span = |axis: usize, from: usize, cells: usize| {
        let last = (from + cells).min(g.shape[axis] - 1);
        iv(g.at(axis, from), g.at(axis, last))
    };
    let leave = |b: Iv| {
        if b.lo > plan.band { Some(b.lo) } else if b.hi < -plan.band { Some(b.hi) } else { None }
            // A bound may be infinite; a grid is easier to use without that.
            .map(|v: f64| outward(v.clamp(-1e30, 1e30)))
    };

    let tiles: Vec<Tile> = (0..nt.iter().product()).into_par_iter().map(|t| {
        let t = split(t, nt);
        let size = [0, 1, 2].map(|a| TILE.min(nb[a] - t[a] * TILE));
        let n: usize = size.iter().product();
        if plan.full {
            return Tile { tape: None, blocks: vec![None; n] };
        }
        let b = [0, 1, 2].map(|a| span(a, t[a] * TILE * BLOCK, TILE * BLOCK));
        let short = specialise(f, params, b);
        if let Some((_, bound)) = &short {
            if let Some(v) = leave(*bound) {
                return Tile { tape: None, blocks: vec![Some(v); n] };
            }
        }
        let flat = short.as_ref().map_or(f, |s| &s.0);
        let tape = short.as_ref().map(|s| compile(&s.0));
        let mut bounder = Bounder::new(flat, params);
        let boxes: Vec<[Iv; 3]> = (0..n).map(|i| {
            let c = split(i, size);
            [0, 1, 2].map(|a| span(a, (t[a] * TILE + c[a]) * BLOCK, BLOCK))
        }).collect();
        let mut blocks: Vec<Option<f32>> = boxes.iter().map(|b| leave(bounder.bound(*b))).collect();
        if let Some(l) = plan.lipschitz {
            let left: Vec<usize> = (0..n).filter(|i| blocks[*i].is_none()).collect();
            let mid = |a: usize| left.iter().map(|i| 0.5 * (boxes[*i][a].lo + boxes[*i][a].hi)).collect::<Vec<f64>>();
            let mut d = vec![0.0; left.len()];
            tape.as_ref().unwrap_or(&whole).eval([&mid(0), &mid(1), &mid(2)], params, &mut d);
            for (i, d) in left.into_iter().zip(d) {
                let r = boxes[i].iter().map(|s| (0.5 * (s.hi - s.lo)).powi(2)).sum::<f64>().sqrt() * l * (1.0 + 1e-9);
                blocks[i] = leave(iv(d - r, d + r));
            }
        }
        Tile { tape, blocks }
    }).collect();

    // A sample is needed if any block it lies on is.
    let block = |b: [usize; 3]| {
        let t = b.map(|x| x / TILE);
        let size = [0, 1, 2].map(|a| TILE.min(nb[a] - t[a] * TILE));
        let c = b.map(|x| x % TILE);
        tiles[(t[0] * nt[1] + t[1]) * nt[2] + t[2]].blocks[(c[0] * size[1] + c[1]) * size[2] + c[2]]
    };
    let touching = |a: usize, i: usize| {
        let hi = (i / BLOCK).min(nb[a] - 1);
        (if i % BLOCK == 0 && i > 0 { i / BLOCK - 1 } else { hi }, hi)
    };
    let mut values = vec![0f32; g.len()];
    let out = Out(values.as_mut_ptr());
    let points = (0..tiles.len()).into_par_iter().map_init(Vec::new, |cache: &mut Vec<f64>, n| {
        let out = &out;
        let t = split(n, nt);
        let tape = tiles[n].tape.as_ref().unwrap_or(&whole);
        // This tile's own samples; the far faces are the next tile's, if there is one.
        let own = [0, 1, 2].map(|a| {
            let from = t[a] * TILE * BLOCK;
            from..if t[a] + 1 == nt[a] { g.shape[a] } else { from + TILE * BLOCK }
        });
        let (mut p, mut at): ([Vec<f64>; 3], Vec<usize>) = Default::default();
        for i in own[0].clone() {
            let (x0, x1) = touching(0, i);
            for j in own[1].clone() {
                let (y0, y1) = touching(1, j);
                let row = (i * g.shape[1] + j) * g.shape[2];
                for k in own[2].clone() {
                    let (z0, z1) = touching(2, k);
                    let needed = (x0..=x1).any(|x| (y0..=y1).any(|y| (z0..=z1).any(|z| block([x, y, z]).is_none())));
                    if needed {
                        p[0].push(g.at(0, i));
                        p[1].push(g.at(1, j));
                        p[2].push(g.at(2, k));
                        at.push(row + k);
                    } else {
                        unsafe { *out.0.add(row + k) = block([x1, y1, z1]).unwrap() };
                    }
                }
            }
        }
        if !at.is_empty() {
            cache.resize(at.len(), 0.0);
            let mut m = tape.scratch(LANES);
            tape.eval_with(&mut m, [&p[0], &p[1], &p[2]], params, &mut cache[..at.len()]);
            for (at, v) in at.iter().zip(cache.iter()) {
                unsafe { *out.0.add(*at) = *v as f32 };
            }
        }
        at.len()
    }).sum();
    let kept = tiles.iter().flat_map(|t| &t.blocks).filter(|b| b.is_none()).count();
    Sampled { values, blocks: nb.iter().product(), kept, points }
}
