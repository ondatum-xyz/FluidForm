//! How long the manifold's program is once shortened to boxes of a few sizes.
mod common;
use ff_core::{interval::iv, lower::{Flat, Node}, special::specialise};
use std::time::Instant;
fn count(n: &[Node]) -> usize {
    n.iter().map(|n| match n { Node::If { then, other, .. } => 1 + count(then) + count(other), Node::Loop { body, next, .. } => 1 + count(body) + count(next), _ => 1 }).sum()
}
fn main() {
    let s = common::load("manifold");
    for (cells, n) in [(256usize, 1usize), (64, 4), (32, 8), (16, 16), (8, 32)] {
        let (mut len, mut none, mut gone) = (vec![], 0, 0);
        let t = Instant::now();
        for i in 0..n * n * n {
            let c = [i / n / n, i / n % n, i % n];
            let b = [0, 1, 2].map(|a| { let w = (s.hi[a] - s.lo[a]) / n as f64; iv(s.lo[a] + w * c[a] as f64, s.lo[a] + w * (c[a] + 1) as f64) });
            match specialise(&s.flat, &s.params, b) {
                None => none += 1,
                Some((_, v)) if !v.may_cross() => gone += 1,
                Some((f, _)) => { let f: Flat = f; len.push(count(&f.nodes)) }
            }
        }
        len.sort();
        if len.is_empty() { println!("{cells}: none {none}"); continue; }
        println!("{cells} cells: {} boxes, {gone} gone, {none} too long; length median {}, 90% {}, max {}; {:.2} ms each", n * n * n, len[len.len() / 2], len[len.len() * 9 / 10], len[len.len() - 1], t.elapsed().as_secs_f64() * 1e3 / (n * n * n) as f64);
    }
    println!("as written: {}", count(&s.flat.nodes));
}
