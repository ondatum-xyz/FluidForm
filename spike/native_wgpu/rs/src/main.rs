//! Native-host baseline: FluidForm's own WGSL kernels driven by the `wgpu` crate.
//! Usage: wgpu_bench <kernels_dir> <scene> <points.f32> [nonce] [--compile-only]
use std::time::Instant;
#[cfg(feature = "v29")]
extern crate wgpu29 as wgpu;
use wgpu::util::DeviceExt;

const WG: u32 = 64;
const TAG: &str = if cfg!(feature = "v29") { "rust29" } else { "rust" };

fn ms(t: Instant) -> f64 { t.elapsed().as_secs_f64() * 1e3 }

struct Ctx { dev: wgpu::Device, q: wgpu::Queue }

impl Ctx {
    fn readback(&self, src: &wgpu::Buffer, bytes: u64) -> Vec<f32> {
        // what wgpu-py's queue.read_buffer does: new staging buffer, copy, map, copy out, unmap
        let st = self.dev.create_buffer(&wgpu::BufferDescriptor { label: None, size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut e = self.dev.create_command_encoder(&Default::default());
        e.copy_buffer_to_buffer(src, 0, &st, 0, bytes);
        self.q.submit([e.finish()]);
        self.map_copy(&st, bytes)
    }
    fn map_copy(&self, st: &wgpu::Buffer, bytes: u64) -> Vec<f32> {
        let s = st.slice(0..bytes);
        s.map_async(wgpu::MapMode::Read, |r| r.unwrap());
        self.dev.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        #[cfg(feature = "v29")] let v = bytemuck::cast_slice::<u8, f32>(&s.get_mapped_range()).to_vec();
        #[cfg(not(feature = "v29"))] let v = bytemuck::cast_slice::<u8, f32>(&s.get_mapped_range().unwrap()).to_vec();
        st.unmap();
        v
    }
}

fn pad(pts: &[f32]) -> Vec<f32> {
    let n = pts.len() / 3;
    let mut p = vec![0f32; n * 4];
    for i in 0..n { p[4 * i..4 * i + 3].copy_from_slice(&pts[3 * i..3 * i + 3]); }
    p
}

/// FluidForm-style evaluation: new input/output buffers, bind group, staging readback per call.
fn eval_ff(c: &Ctx, pipe: &wgpu::ComputePipeline, params: &wgpu::Buffer, pts: &[f32]) -> Vec<f32> {
    let n = (pts.len() / 3) as u64;
    let padded = pad(pts);
    let bin = c.dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None,
        contents: bytemuck::cast_slice(&padded), usage: wgpu::BufferUsages::STORAGE });
    let bout = c.dev.create_buffer(&wgpu::BufferDescriptor { label: None, size: 4 * n,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
    let bg = c.dev.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipe.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry { binding: 0, resource: params.as_entire_binding() },
                   wgpu::BindGroupEntry { binding: 1, resource: bin.as_entire_binding() },
                   wgpu::BindGroupEntry { binding: 2, resource: bout.as_entire_binding() }] });
    let mut e = c.dev.create_command_encoder(&Default::default());
    { let mut p = e.begin_compute_pass(&Default::default());
      p.set_pipeline(pipe); p.set_bind_group(0, &bg, &[]);
      p.dispatch_workgroups(((n as u32) + WG - 1) / WG, 1, 1); }
    c.q.submit([e.finish()]);
    c.readback(&bout, 4 * n)
}

/// Reused buffers: persistent input/output/staging sized for `cap` points; one submit (dispatch + copy).
struct Reuse { bin: wgpu::Buffer, bout: wgpu::Buffer, st: wgpu::Buffer, cap: u64 }
impl Reuse {
    fn new(c: &Ctx, cap: u64) -> Self {
        let mk = |size, usage| c.dev.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage, mapped_at_creation: false });
        use wgpu::BufferUsages as U;
        Reuse { bin: mk(16 * cap, U::STORAGE | U::COPY_DST), bout: mk(4 * cap, U::STORAGE | U::COPY_SRC),
                st: mk(4 * cap, U::MAP_READ | U::COPY_DST), cap }
    }
    fn eval(&self, c: &Ctx, pipe: &wgpu::ComputePipeline, params: &wgpu::Buffer, pts: &[f32]) -> Vec<f32> {
        let n = (pts.len() / 3) as u64;
        assert!(n <= self.cap);
        c.q.write_buffer(&self.bin, 0, bytemuck::cast_slice(&pad(pts)));
        let bg = c.dev.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipe.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: params.as_entire_binding() },
                       wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &self.bin, offset: 0, size: std::num::NonZeroU64::new(16 * n) }) },
                       wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &self.bout, offset: 0, size: std::num::NonZeroU64::new(4 * n) }) }] });
        let mut e = c.dev.create_command_encoder(&Default::default());
        { let mut p = e.begin_compute_pass(&Default::default());
          p.set_pipeline(pipe); p.set_bind_group(0, &bg, &[]);
          p.dispatch_workgroups(((n as u32) + WG - 1) / WG, 1, 1); }
        e.copy_buffer_to_buffer(&self.bout, 0, &self.st, 0, 4 * n);
        c.q.submit([e.finish()]);
        c.map_copy(&self.st, 4 * n)
    }
}

/// FluidForm's sample_grid_union for one tree, without ids (dist + owner buffers made per call).
fn grid_ff(c: &Ctx, pipe: &wgpu::ComputePipeline, params: &wgpu::Buffer, dims: [u32; 3], reuse: Option<&(wgpu::Buffer, wgpu::Buffer, wgpu::Buffer)>) -> Vec<f32> {
    let total = (dims[0] * dims[1] * dims[2]) as u64;
    let mut cfg = [0u32; 16];
    let o = [-25f32, -25., -25.]; let s = 50f32 / (dims[0] - 1) as f32;
    for k in 0..3 { cfg[k] = o[k].to_bits(); cfg[4 + k] = s.to_bits(); cfg[8 + k] = dims[k]; }
    cfg[12] = 0; cfg[13] = total as u32; cfg[14] = 0; cfg[15] = 1;
    use wgpu::BufferUsages as U;
    let mk = |size, usage| c.dev.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage, mapped_at_creation: false });
    let owned;
    let (bd, bi) = match reuse { Some(r) => (&r.0, &r.1), None => { owned = (mk(4 * total, U::STORAGE | U::COPY_SRC), mk(4 * total, U::STORAGE | U::COPY_SRC)); (&owned.0, &owned.1) } };
    let bcfg = c.dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(&cfg), usage: U::UNIFORM });
    let bg = c.dev.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipe.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry { binding: 0, resource: params.as_entire_binding() },
                   wgpu::BindGroupEntry { binding: 1, resource: bcfg.as_entire_binding() },
                   wgpu::BindGroupEntry { binding: 2, resource: bd.as_entire_binding() },
                   wgpu::BindGroupEntry { binding: 3, resource: bi.as_entire_binding() }] });
    let groups = ((total as u32) + WG - 1) / WG; let gx = groups.min(65535); let gy = (groups + gx - 1) / gx;
    let mut e = c.dev.create_command_encoder(&Default::default());
    { let mut p = e.begin_compute_pass(&Default::default());
      p.set_pipeline(pipe); p.set_bind_group(0, &bg, &[]); p.dispatch_workgroups(gx, gy, 1); }
    match reuse {
        Some(r) => { e.copy_buffer_to_buffer(bd, 0, &r.2, 0, 4 * total); c.q.submit([e.finish()]); c.map_copy(&r.2, 4 * total) }
        None => { c.q.submit([e.finish()]); c.readback(bd, 4 * total) }
    }
}

fn stats(name: &str, mut v: Vec<f64>) {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!("RESULT {TAG} {name} best_ms={:.3} med_ms={:.3}", v[0], v[v.len() / 2]);
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (dir, scene, ptsf) = (&a[1], &a[2], &a[3]);
    let nonce: Option<u32> = a.get(4).and_then(|s| s.parse().ok());
    let compile_only = a.iter().any(|s| s == "--compile-only");
    let mut eval_src = std::fs::read_to_string(format!("{dir}/{scene}_eval.wgsl")).unwrap();
    let mut grid_src = std::fs::read_to_string(format!("{dir}/{scene}_grid.wgsl")).unwrap();
    if let Some(nv) = nonce { // defeat Metal's on-disk shader cache with a live but never-taken store
        eval_src = eval_src.replace("out[i] = ir_sdf(pts[i].xyz, 0u);", &format!("out[i] = ir_sdf(pts[i].xyz, 0u); if (i == 0xFFFFFFFFu) {{ out[0] = {nv}.0; }}"));
        grid_src = grid_src.replace("let d = ir_sdf(p, 0u);", &format!("let d = ir_sdf(p, 0u); if (i == 0xFFFFFFFFu) {{ dist[0] = {nv}.0; }}"));
    }
    let params_bytes = std::fs::read(format!("{dir}/{scene}_params.f32")).unwrap();

    let t = Instant::now();
    let inst = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(inst.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() })).unwrap();
    let al = adapter.limits();
    let limits = wgpu::Limits { max_storage_buffers_per_shader_stage: al.max_storage_buffers_per_shader_stage,
        max_storage_buffer_binding_size: al.max_storage_buffer_binding_size, max_buffer_size: al.max_buffer_size, ..Default::default() };
    let (dev, q) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { required_limits: limits, ..Default::default() })).unwrap();
    println!("RESULT {TAG} device_create best_ms={:.3} med_ms={:.3}", ms(t), ms(t));
    let info = adapter.get_info();
    println!("# adapter {} {:?} driver {}", info.name, info.backend, info.driver_info);
    let c = Ctx { dev, q };

    let compile = |src: &str| {
        let t0 = Instant::now();
        let m = c.dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(src.into()) });
        let t_mod = ms(t0);
        let t1 = Instant::now();
        let p = c.dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: None, layout: None, module: &m,
            entry_point: Some("main"), compilation_options: Default::default(), cache: None });
        (p, t_mod, ms(t1))
    };
    let (pe, m1, p1) = compile(&eval_src);
    println!("RESULT {TAG} compile_eval_module best_ms={m1:.3} med_ms={m1:.3}");
    println!("RESULT {TAG} compile_eval_pipeline best_ms={p1:.3} med_ms={p1:.3}");
    let (pg, m2, p2) = compile(&grid_src);
    println!("RESULT {TAG} compile_grid_module best_ms={m2:.3} med_ms={m2:.3}");
    println!("RESULT {TAG} compile_grid_pipeline best_ms={p2:.3} med_ms={p2:.3}");
    if compile_only { return; }

    let params = c.dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: &params_bytes, usage: wgpu::BufferUsages::STORAGE });
    let raw = std::fs::read(ptsf).unwrap();
    let all: Vec<f32> = bytemuck::cast_slice::<u8, f32>(&raw).to_vec();
    // correctness vs FluidForm's own GPU output
    {
        let rp = std::fs::read(format!("{dir}/{scene}_ref_pts.f32")).unwrap();
        let rd = std::fs::read(format!("{dir}/{scene}_ref_d.f32")).unwrap();
        let got = eval_ff(&c, &pe, &params, bytemuck::cast_slice(&rp));
        let want: &[f32] = bytemuck::cast_slice(&rd);
        let err = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        println!("# check max|rust - fluidform| = {err:e}");
    }
    let reps = 7;
    let reuse = Reuse::new(&c, 1 << 22);
    for &n in &[1_000usize, 100_000, 4_194_304 / 2, 4_000_000] {
        let pts = &all[..3 * n.min(all.len() / 3)];
        let n = pts.len() / 3;
        // FluidForm chunks at 2^21 points
        let chunk = 1usize << 21;
        let mut tf = vec![]; let mut tr = vec![];
        eval_ff(&c, &pe, &params, &pts[..3 * n.min(chunk)]); reuse.eval(&c, &pe, &params, &pts[..3 * n.min(chunk)]);
        for _ in 0..reps {
            let t = Instant::now();
            for s in (0..n).step_by(chunk) { let e = (s + chunk).min(n); std::hint::black_box(eval_ff(&c, &pe, &params, &pts[3 * s..3 * e])); }
            tf.push(ms(t));
            let t = Instant::now();
            for s in (0..n).step_by(chunk) { let e = (s + chunk).min(n); std::hint::black_box(reuse.eval(&c, &pe, &params, &pts[3 * s..3 * e])); }
            tr.push(ms(t));
        }
        stats(&format!("eval_{n}_ffstyle"), tf); stats(&format!("eval_{n}_reused"), tr);
    }
    // many small: 200 calls x 10k points
    {
        let pts = &all[..30_000];
        let mut tf = vec![]; let mut tr = vec![];
        for _ in 0..reps {
            let t = Instant::now(); for _ in 0..200 { std::hint::black_box(eval_ff(&c, &pe, &params, pts)); } tf.push(ms(t));
            let t = Instant::now(); for _ in 0..200 { std::hint::black_box(reuse.eval(&c, &pe, &params, pts)); } tr.push(ms(t));
        }
        stats("loop200x10k_ffstyle", tf); stats("loop200x10k_reused", tr);
    }
    // 256^3 grid
    {
        let dims = [256u32; 3]; let total = 256u64.pow(3);
        use wgpu::BufferUsages as U;
        let mk = |size, usage| c.dev.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage, mapped_at_creation: false });
        let r = (mk(4 * total, U::STORAGE | U::COPY_SRC), mk(4 * total, U::STORAGE | U::COPY_SRC), mk(4 * total, U::MAP_READ | U::COPY_DST));
        grid_ff(&c, &pg, &params, dims, None); grid_ff(&c, &pg, &params, dims, Some(&r));
        let mut tf = vec![]; let mut tr = vec![];
        for _ in 0..reps {
            let t = Instant::now(); std::hint::black_box(grid_ff(&c, &pg, &params, dims, None)); tf.push(ms(t));
            let t = Instant::now(); std::hint::black_box(grid_ff(&c, &pg, &params, dims, Some(&r))); tr.push(ms(t));
        }
        stats("grid256_ffstyle", tf); stats("grid256_reused", tr);
        let g = grid_ff(&c, &pg, &params, dims, None);
        std::fs::write(format!("{dir}/{scene}_grid256_rust.f32"), bytemuck::cast_slice(&g)).unwrap();
    }
}
