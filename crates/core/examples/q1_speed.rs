//! Unknown 1: a user's WGSL on one thread in f64, against its NumPy twin's values.
mod common;
use std::time::Instant;

fn main() {
    let name = std::env::args().nth(1).unwrap_or("manifold".into());
    let t = Instant::now();
    let s = common::load(&name);
    println!("{name}: parsed and compiled in {:.1} ms; {} columns, {} scalars", t.elapsed().as_secs_f64() * 1e3, s.tape.depth, s.tape.scalars);
    let v = common::floats(&if name == "manifold" { "manifold_1m.f64".into() } else { format!("{name}_ref.f64") });
    let n = v.len() / 4;
    let p = [&v[..n], &v[n..2 * n], &v[2 * n..3 * n]];
    let want = &v[3 * n..];
    let mut d = vec![0.0; n];
    for lanes in [64, 128, 256, 512, 1024, 4096] {
        let mut m = s.tape.scratch(lanes);
        let best = (0..3).map(|_| {
            let t = Instant::now();
            s.tape.eval_with(&mut m, p, &s.params, &mut d);
            t.elapsed().as_secs_f64()
        }).fold(f64::INFINITY, f64::min);
        println!("  {lanes:5} lanes: {best:.3} s for {n} points ({:.0} ns each)", best / n as f64 * 1e9);
    }
    let mut e: Vec<(f64, usize)> = d.iter().zip(want).map(|(a, b)| if a == b || (a.is_nan() && b.is_nan()) { 0.0 } else { let e = (a - b).abs(); if e.is_nan() { f64::INFINITY } else { e } }).zip(0..).collect();
    e.sort_by(|a, b| b.0.total_cmp(&a.0));
    println!("  worst error {:.3e}, over 1e-4: {}, median {:.1e}", e[0].0, e.iter().filter(|e| e.0 > 1e-4).count(), e[n / 2].0);
    for &(x, i) in &e[..3] {
        println!("    {x:.3e} at ({:.4}, {:.4}, {:.4}): {} against {}", p[0][i], p[1][i], p[2][i], d[i], want[i]);
    }
}
