//! Full against pruned sampling on the real shapes.
mod common;
use ff_core::sample::{sample, Lattice, Plan};
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let res: usize = args[0].parse().unwrap();
    for name in &args[1..] {
        let s = common::load(name);
        let pad = [0, 1, 2].map(|a| 0.02 * (s.hi[a] - s.lo[a]));
        let g = Lattice { origin: [0, 1, 2].map(|a| s.lo[a] - pad[a]), step: [0, 1, 2].map(|a| (s.hi[a] - s.lo[a] + 2.0 * pad[a]) / res as f64), shape: [res + 1; 3] };
        let time = |plan: Plan| {
            let t = Instant::now();
            let r = sample(&s.flat, &s.params, &g, &plan);
            (r, t.elapsed().as_secs_f64())
        };
        let (full, tf) = time(Plan { full: true, ..Default::default() });
        for (what, plan) in [("intervals", Plan::default()), ("with Lipschitz", Plan { lipschitz: Some(s.lipschitz), ..Default::default() }), ("band 0.05", Plan { band: 0.05, ..Default::default() })] {
            let (r, t) = time(plan);
            let sign = full.values.iter().zip(&r.values).filter(|(a, b)| (**a > 0.0) != (**b > 0.0)).count();
            let same = full.values.iter().zip(&r.values).filter(|(a, b)| a.to_bits() == b.to_bits()).count();
            let near = full.values.iter().zip(&r.values).filter(|(a, b)| a != b && a.abs() <= plan.band as f32).count();
            println!("{name} {res}^3 {what}: full {tf:.3} s, pruned {t:.3} s ({:.1}x); blocks kept {:.1}%, points {:.1}%; same {}, sampled {}, signs wrong {sign}, in band but left out {near}",
                tf / t, 100.0 * r.kept as f64 / r.blocks as f64, 100.0 * r.points as f64 / full.points as f64, same, r.points);
        }
    }
}
