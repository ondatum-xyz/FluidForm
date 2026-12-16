//! Unknown 2: the share of 8-cell blocks that still has to be sampled at 256 cells an axis.
mod common;
use ff_core::interval::{iv, Bounder};
use std::time::Instant;

fn main() {
    let cubic = std::env::args().any(|a| a == "--cubic");
    for name in std::env::args().skip(1).filter(|a| !a.starts_with('-')) {
        let s = common::load(&name);
        let (lo, hi): (Vec<f64>, Vec<f64>) = (0..3).map(|a| { let pad = 0.02 * (s.hi[a] - s.lo[a]); (s.lo[a] - pad, s.hi[a] + pad) }).unzip();
        let longest = (0..3).map(|a| hi[a] - lo[a]).fold(0.0, f64::max);
        let blocks: Vec<usize> = (0..3).map(|a| if cubic { ((hi[a] - lo[a]) / longest * 32.0).ceil() as usize } else { 32 }).collect();
        let h: Vec<f64> = (0..3).map(|a| if cubic { longest / 256.0 } else { (hi[a] - lo[a]) / 256.0 }).collect();
        let total = blocks.iter().product::<usize>();
        let at = |a: usize, i: usize| lo[a] + h[a] * i as f64;

        // The answer: which blocks really have both signs among their samples.
        let n: Vec<usize> = blocks.iter().map(|b| b * 8 + 1).collect();
        let t = Instant::now();
        let slabs: Vec<usize> = (0..n[0]).collect();
        let d: Vec<f64> = std::thread::scope(|sc| {
            let hs: Vec<_> = slabs.chunks(n[0].div_ceil(8)).map(|c| { let (s, n, at) = (&s, &n, &at); sc.spawn(move || {
                let mut out = vec![];
                for &i in c {
                    let m = n[1] * n[2];
                    let x = vec![at(0, i); m];
                    let (y, z): (Vec<f64>, Vec<f64>) = (0..m).map(|q| (at(1, q / n[2]), at(2, q % n[2]))).unzip();
                    let mut d = vec![0.0; m];
                    s.tape.eval([&x, &y, &z], &s.params, &mut d);
                    out.extend(d);
                }
                out
            })}).collect();
            hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
        });
        let full = t.elapsed().as_secs_f64();

        let mut centres = [vec![], vec![], vec![]];
        let mut boxes = vec![];
        for i in 0..total {
            let c = [i / (blocks[1] * blocks[2]), i / blocks[2] % blocks[1], i % blocks[2]];
            let b = [0, 1, 2].map(|a| iv(at(a, c[a] * 8), at(a, c[a] * 8 + 8)));
            for a in 0..3 { centres[a].push(0.5 * (b[a].lo + b[a].hi)); }
            boxes.push((c, b));
        }
        let t = Instant::now();
        let mut b = Bounder::new(&s.flat, &s.params);
        let bounds: Vec<_> = boxes.iter().map(|x| b.bound(x.1)).collect();
        let bound_s = t.elapsed().as_secs_f64();
        let mut dc = vec![0.0; total];
        s.tape.eval([&centres[0], &centres[1], &centres[2]], &s.params, &mut dc);
        let reach = s.lipschitz * 4.0 * (h[0] * h[0] + h[1] * h[1] + h[2] * h[2]).sqrt();
        let (mut need, mut by_iv, mut by_l, mut by_both, mut lost_iv, mut lost_l, mut outside, mut any) = (0, 0, 0, 0, 0, 0, 0, 0);
        for (q, (c, _)) in boxes.iter().enumerate() {
            let (mut neg, mut pos) = (false, false);
            let r = bounds[q];
            any += r.is_any() as usize;
            for i in 0..9 { for j in 0..9 { for k in 0..9 {
                let v = d[((c[0] * 8 + i) * n[1] + c[1] * 8 + j) * n[2] + c[2] * 8 + k];
                if v < 0.0 { neg = true } else { pos = true }
                outside += (!r.is_any() && !(r.lo <= v && v <= r.hi)) as usize;
            }}}
            let real = neg && pos;
            let (a, l) = (r.may_cross(), !(dc[q].abs() > reach));
            need += real as usize;
            by_iv += a as usize;
            by_l += l as usize;
            by_both += (a && l) as usize;
            lost_iv += (real && !a) as usize;
            lost_l += (real && !l) as usize;
        }
        let pc = |x: usize| 100.0 * x as f64 / total as f64;
        println!("{name}{}: {:?} blocks; needed {:.1}%, intervals {:.1}%, Lipschitz {} {:.1}%, both {:.1}%", if cubic { " (cubic cells)" } else { "" }, blocks, pc(need), pc(by_iv), s.lipschitz, pc(by_l), pc(by_both));
        println!("   missed surface blocks: intervals {lost_iv}, Lipschitz {lost_l}; samples outside their interval: {outside}; unbounded blocks {:.1}%", pc(any));
        println!("   full sampling {full:.2} s on 8 threads; one interval {:.1} us on 1", bound_s / total as f64 * 1e6);
    }
}
