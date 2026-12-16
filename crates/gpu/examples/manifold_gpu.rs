//! The manifold's f32 error on the GPU against f64, on the benchmark points.
use ff_core::{lower::lower, naga_in, tape::compile};
use std::time::Instant;
fn main() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../bench/data/");
    for name in std::env::args().skip(1) {
    let f = |n: &str| -> Vec<f64> { std::fs::read(format!("{dir}{n}")).unwrap().chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().unwrap())).collect() };
    let t = |n: &str| std::fs::read_to_string(format!("{dir}{name}.{n}.wgsl")).unwrap();
    let params = f(&format!("{name}.f64"))[7..].to_vec();
    let v = f(&if name == "manifold" { "manifold_1m.f64".into() } else { format!("{name}_ref.f64") });
    let n = v.len() / 4;
    let program = naga_in::parse(&t("body"), &t("helpers"), params.len() as u32).unwrap();
    // The CPU gets the points the GPU can hold, so only the arithmetic differs.
    let p: Vec<[f32; 3]> = (0..n).map(|i| [v[i] as f32, v[n + i] as f32, v[2 * n + i] as f32]).collect();
    let c = |a: usize| p.iter().map(|p| p[a] as f64).collect::<Vec<f64>>();
    let mut want = vec![0.0; n];
    compile(&lower(&program)).eval([&c(0), &c(1), &c(2)], &params, &mut want);
    let mut gpu = pollster::block_on(ff_gpu::Gpu::new()).unwrap();
    let t0 = Instant::now();
    let d = pollster::block_on(gpu.eval(&program, &params, &p)).unwrap();
    let first = t0.elapsed();
    let t0 = Instant::now();
    pollster::block_on(gpu.eval(&program, &params, &p)).unwrap();
    let second = t0.elapsed();
    let mut e: Vec<f64> = d.iter().zip(&want).map(|(a, b)| (*a as f64 - b).abs()).collect();
    let over = e.iter().zip(&want).filter(|(e, d)| **e > 2e-4 + 2e-5 * d.abs()).count();
    e.sort_by(f64::total_cmp);
    println!("{name} on {}: {n} points, first {first:.2?}, again {second:.2?}, shaders {}; error median {:.1e}, 99.9% {:.1e}, max {:.2e}; over 2e-4 + 2e-5|d|: {over}",
        gpu.adapter.get_info().name, gpu.compiled, e[n / 2], e[n * 999 / 1000], e[n - 1]);
    }
}
