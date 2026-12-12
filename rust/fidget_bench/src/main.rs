//! Calibration: run a FluidForm tape (dumped by bench/fidget_dump.py) through fidget's
//! VM and JIT float-slice evaluators (f32). Usage: fidget_bench tape.txt points.f64 out.f32
use fidget::context::{Context, Node};
use fidget::jit::JitShape;
use fidget::shape::{EzShape, Shape};
use fidget::vm::VmShape;
use rayon::prelude::*;
use std::time::Instant;

fn build(ctx: &mut Context, text: &str) -> Node {
    let mut lines = text.lines();
    let hdr: Vec<usize> = lines.next().unwrap().split_whitespace().map(|s| s.parse().unwrap()).collect();
    let (n_slots, out) = (hdr[0], hdr[1]);
    let mut slot: Vec<Option<Node>> = vec![None; n_slots];
    slot[0] = Some(ctx.x());
    slot[1] = Some(ctx.y());
    slot[2] = Some(ctx.z());
    for l in lines {
        let f: Vec<&str> = l.split_whitespace().collect();
        if f[0] == "c" {
            let s: usize = f[1].parse().unwrap();
            slot[s] = Some(ctx.constant(f[2].parse::<f64>().unwrap() as f32));
            continue;
        }
        let op: u32 = f[0].parse().unwrap();
        let (d, a, b, c): (usize, usize, usize, usize) = (f[1].parse().unwrap(), f[2].parse().unwrap(), f[3].parse().unwrap(), f[4].parse().unwrap());
        let imm = ctx.constant(f[5].parse::<f64>().unwrap() as f32);
        let get = |k: usize| slot[k].unwrap();
        let (x, y) = if op & 0x100 != 0 { (get(a), imm) } else if op & 0x200 != 0 { (imm, get(b)) } else { (get(a), if b < n_slots { get(b) } else { imm }) };
        let r = match op & 0xFF {
            0 => ctx.add(x, y), 1 => ctx.sub(x, y), 2 => ctx.mul(x, y), 3 => ctx.div(x, y),
            4 => ctx.neg(x), 5 => ctx.abs(x), 6 => ctx.sqrt(x), 7 => ctx.sin(x), 8 => ctx.cos(x),
            9 => ctx.floor(x), 10 => ctx.exp(x), 11 => ctx.atan2(x, y), 12 => ctx.min(x, y), 13 => ctx.max(x, y),
            14 => { let xx = ctx.square(x).unwrap(); let yy = ctx.square(y).unwrap(); let s = ctx.add(xx, yy).unwrap(); ctx.sqrt(s) }
            15 => ctx.less_than(x, y), 16 => ctx.less_than_or_equal(x, y),
            17 => ctx.less_than(y, x), 18 => ctx.less_than_or_equal(y, x),
            19 => ctx.and(x, y), 20 => ctx.or(x, y), 21 => ctx.not(x),
            22 => { let (cc, t, e) = (get(a), get(b), get(c)); let ct = ctx.and(cc, t).unwrap(); let nc = ctx.not(cc).unwrap(); let ne = ctx.and(nc, e).unwrap(); ctx.or(ct, ne) }
            23 => Ok(x),
            _ => panic!("op"),
        }.unwrap();
        slot[d] = Some(r);
    }
    slot[out].unwrap()
}

fn bench<F: fidget::eval::Function + Clone + Send + Sync>(name: &str, shape: &Shape<F>, xs: &[f32], ys: &[f32], zs: &[f32], out: &mut [f32])
where <F as fidget::eval::Function>::FloatSliceEval: Send {
    const C: usize = 4096;
    for threads in [1usize, 0] {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(if threads == 0 { std::thread::available_parallelism().unwrap().get() } else { 1 }).build().unwrap();
        let mut best = f64::MAX;
        for _ in 0..3 {
            let t0 = Instant::now();
            pool.install(|| {
                out.par_chunks_mut(C).enumerate().for_each_init(
                    || (Shape::<F>::new_float_slice_eval(), shape.ez_float_slice_tape()),
                    |(ev, tape), (i, o)| {
                        let r = i * C..(i * C + o.len());
                        let v = ev.eval(tape, &xs[r.clone()], &ys[r.clone()], &zs[r]).unwrap();
                        o.copy_from_slice(v);
                    })
            });
            best = best.min(t0.elapsed().as_secs_f64());
        }
        println!("{name} threads={} best wall {:.4}s", if threads == 0 { "all".to_string() } else { "1".into() }, best);
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let text = std::fs::read_to_string(&args[1]).unwrap();
    let raw = std::fs::read(&args[2]).unwrap();
    let pts: Vec<f64> = raw.chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().unwrap())).collect();
    let n = pts.len() / 3;
    let xs: Vec<f32> = (0..n).map(|i| pts[3 * i] as f32).collect();
    let ys: Vec<f32> = (0..n).map(|i| pts[3 * i + 1] as f32).collect();
    let zs: Vec<f32> = (0..n).map(|i| pts[3 * i + 2] as f32).collect();
    let mut ctx = Context::new();
    let t0 = Instant::now();
    let root = build(&mut ctx, &text);
    let vm = VmShape::new(&ctx, root).unwrap();
    let t1 = t0.elapsed().as_secs_f64();
    let t0 = Instant::now();
    let jit = JitShape::new(&ctx, root).unwrap();
    println!("build: ctx+vm {:.1} ms, jit compile {:.1} ms, vm tape len {}", t1 * 1e3, t0.elapsed().as_secs_f64() * 1e3, vm.size());
    let mut out = vec![0f32; n];
    bench("vm ", &vm, &xs, &ys, &zs, &mut out);
    bench("jit", &jit, &xs, &ys, &zs, &mut out);
    let bytes: Vec<u8> = out.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(&args[3], bytes).unwrap();
}
