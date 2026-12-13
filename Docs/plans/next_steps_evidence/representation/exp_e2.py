"""E2: lookup against formula with nothing uploaded per point: both kernels make their own points
(a lattice offset by 0.37 of a step, so lookups are not at vertices) and only the result is read back.
usage: exp_e2.py case [case...]"""
import sys, time, numpy as np, wgpu, rep_lib as R
from fluidform import grid_store
from fluidform.ir import wgsl_run
from fluidform.ir.wgsl_scene import SCENE_GRID_FN

MAIN = """
struct Box { gmin: vec4<f32>, gmax: vec4<f32>, gsize: vec4<f32>, res: vec4<i32>, origin: vec4<f32>, step: vec4<f32>, shape: vec4<u32> };
@group(0) @binding(0) var<uniform> U: Box;
@group(0) @binding(1) var<storage, read> GRID: array<f32>;
@group(0) @binding(2) var<storage, read_write> OUT: array<f32>;
{grid_fn}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x + gid.y * 4194240u;
    if (i >= arrayLength(&OUT)) { return; }
    let nz = U.shape.z; let ny = U.shape.y;
    let k = i % nz; let j = (i / nz) % ny; let a = i / (nz * ny);
    let p = U.origin.xyz + vec3<f32>(f32(a), f32(j), f32(k)) * U.step.xyz;
    OUT[i] = sample_scene_grid(p, U.gmin.xyz, U.gmax.xyz, U.gsize.xyz, U.res.xyz, U.res.w);
}
""".replace("{grid_fn}", SCENE_GRID_FN)

dev = wgsl_run._get_device()
pipe = dev.create_compute_pipeline(layout="auto", compute={"module": dev.create_shader_module(code=MAIN), "entry_point": "main"})

def lookup_grid(st, gmin, gmax, origin, step, shape):
    total = int(np.prod(shape))
    u = np.zeros(28, np.float32)
    u[0:3], u[4:7], u[8:11] = gmin, gmax, np.asarray(gmax, np.float32) - np.asarray(gmin, np.float32)
    u[12:16] = np.array([*st.shape, st.factor], np.int32).view(np.float32)
    u[16:19], u[20:23] = origin, step
    u[24:28] = np.array([*shape, 0], np.uint32).view(np.float32)
    b_u = dev.create_buffer_with_data(data=u, usage=wgpu.BufferUsage.UNIFORM)
    b_o = dev.create_buffer(size=4 * total, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC)
    grp = dev.create_bind_group(layout=pipe.get_bind_group_layout(0), entries=[{"binding": i, "resource": {"buffer": b}} for i, b in enumerate((b_u, st.buffer(dev), b_o))])
    enc = dev.create_command_encoder(); cp = enc.begin_compute_pass(); cp.set_pipeline(pipe); cp.set_bind_group(0, grp)
    groups = (total + 63) // 64
    cp.dispatch_workgroups(min(groups, 65535), (groups + 65534) // 65535); cp.end()
    dev.queue.submit([enc.finish()])
    out = np.frombuffer(dev.queue.read_buffer(b_o), np.float32)
    b_o.destroy(); b_u.destroy()
    return out

def best(fn, reps=5):
    fn(); ts = []
    for _ in range(reps):
        t = time.perf_counter(); fn(); ts.append(time.perf_counter() - t)
    return min(ts)

for name in sys.argv[1:]:
    c = R.cases({name})[name]
    for N in (256, 512):
        R.guard()
        grid, gmin, h, gmax = c.sample(N)
        st = grid_store.GridStore(grid.shape); st.set(grid)
        for M in (256, 512):                     # the lattice being filled
            o, hm, shape, _ = c.grid_spec(M)
            shape = tuple(s - 1 for s in shape)
            org = o + 0.37 * hm
            total = int(np.prod(shape))
            a = lookup_grid(st, gmin, gmax, org, (hm,) * 3, shape)
            # check the kernel against the NumPy lookup at a few points
            idx = np.random.default_rng(0).integers(0, total, 2000)
            ijk = np.stack(np.unravel_index(idx, shape), 1)
            ref = R.scene_sampling.grid_values(grid, gmin, gmax, org + ijk * hm)
            err = float(np.abs(a[idx] - ref).max())
            tl = best(lambda: lookup_grid(st, gmin, gmax, org, (hm,) * 3, shape))
            tf = best(lambda: wgsl_run.sample_grid_union(c.trees, [0] * len(c.trees), org, (hm,) * 3, shape))
            R.emit("e2_kernel", case=name, grid_N=N, filled_lattice=list(shape), points=total, lookup_s=tl, formula_s=tf,
                   lookup_ns=tl / total * 1e9, formula_ns=tf / total * 1e9, formula_over_lookup=tf / tl, kernel_check_max_abs=err)
        if N == 256:
            det = grid_store.bake_detail(grid, gmin, gmax, 4, c.gpu, max_bytes=4 << 30)
            if det is not None:
                st.set_detail(det)
                o, hm, shape, _ = c.grid_spec(512); shape = tuple(s - 1 for s in shape); org = o + 0.37 * hm; total = int(np.prod(shape))
                tl = best(lambda: lookup_grid(st, gmin, gmax, org, (hm,) * 3, shape))
                R.emit("e2_kernel", case=name, grid_N="256 + detail f=4", filled_lattice=list(shape), points=total, lookup_s=tl, lookup_ns=tl / total * 1e9)
        st._gpu = None
        del grid, st
