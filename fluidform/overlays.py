"""Things drawn over a scene's picture: lines, slices through a field, and the field as a cloud.

    scene.overlays = [LineSet(points, starts, colours, times, radius=0.1),       # [] takes them off
                      FieldSlice(corner, across, up, image),
                      FieldVolume(lo, hi, values, density, ramp)]

They are a layer over the path-traced picture, not objects in the scene: they cost the
renderer nothing, cast no shadow and show in no reflection, and changing them doesn't
restart it. Solid parts hide what lies behind them (a `LineSet` can let some through); glass
doesn't. Lines and slices hide each other as they should; a cloud lies behind both.
With ``times``, pulses run along a `LineSet`'s lines, each stretch at its own speed.

`OverlayLayer` is the GPU side, on the device of the WGSL renderer. ``viewer.Viewer`` and
``Scene.render_image`` use it; :mod:`fluidform.physics.flow` fills it with a flow.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

__all__ = ["LineSet", "FieldSlice", "FieldVolume", "OverlayLayer"]


@dataclass(eq=False)
class LineSet:
    """Polylines with a colour at every point.

    ``points`` (n, 3) in mm, one line after another; ``starts`` the first point of each line;
    ``colours`` (n, 3), 0 to 1, as they should look on screen. ``times`` (n,): when a pulse
    passes each point, in seconds of ``Scene`` time, and ``period`` the seconds between pulses
    (None: plain lines). ``radius`` in mm; ``behind``: how much shows through a solid part, 0 to 1.
    Make a new one to change it: a window compares by identity, as it does the other overlays."""
    points: np.ndarray
    starts: np.ndarray
    colours: np.ndarray
    times: Optional[np.ndarray] = None
    period: float = 1.5
    radius: float = 0.1
    behind: float = 0.12

    def __post_init__(self):
        self.points = np.asarray(self.points, np.float32).reshape(-1, 3)
        self.colours = np.broadcast_to(np.asarray(self.colours, np.float32), self.points.shape)
        self.starts = np.asarray(self.starts, np.int64).reshape(-1)
        n = len(self.points)
        if len(self.starts) and (self.starts[0] != 0 or (np.diff(self.starts) < 1).any() or self.starts[-1] >= max(n, 1)):
            raise ValueError("starts must begin at 0 and rise, each the first point of a line")
        if self.times is not None:
            self.times = np.asarray(self.times, np.float32).reshape(-1)
            if len(self.times) != n:
                raise ValueError("one time for each point")
        if not np.isfinite(self.points).all():
            raise ValueError("points must be finite")

    def __len__(self):
        return len(self.starts)

    def packed(self):
        """(points, segments) for the GPU: 12 floats a point (place and time, direction and
        the line's own phase, colour) and the first point of each segment."""
        n = len(self.points)
        line = np.zeros(n, np.int64)
        line[self.starts[1:]] = 1
        line = np.cumsum(line)
        joined = np.flatnonzero(line[1:] == line[:-1])           # point i to i + 1 of one line
        step = self.points[joined + 1] - self.points[joined]
        step /= np.maximum(np.linalg.norm(step, axis=1, keepdims=True), 1e-12)
        way = np.zeros((n, 3), np.float32)
        np.add.at(way, joined, step)
        np.add.at(way, joined + 1, step)
        way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-12)
        out = np.zeros((max(n, 1), 12), np.float32)
        out[:n, :3], out[:n, 4:7], out[:n, 8:11] = self.points, way, self.colours
        out[:n, 3] = 0.0 if self.times is None else self.times
        out[:n, 7] = (line * 0.6180339887) % 1.0                 # neighbours' pulses out of step
        return out, joined.astype(np.uint32)


@dataclass(eq=False)
class FieldSlice:
    """A flat picture in space: ``image`` (rows, columns, 4) in 0 to 1, with straight alpha,
    on the rectangle from ``corner`` along ``across`` (its columns) and ``up`` (its rows), mm."""
    corner: tuple
    across: tuple
    up: tuple
    image: np.ndarray

    def __post_init__(self):
        self.image = np.asarray(self.image, np.float32)
        if self.image.ndim != 3 or self.image.shape[2] != 4:
            raise ValueError("image must be (rows, columns, 4)")


@dataclass(eq=False)
class FieldVolume:
    """A cloud over the box ``lo`` to ``hi`` (mm). ``values`` (nx, ny, nz) in 0 to 1 at the points of a grid
    from corner to corner pick a colour from ``ramp`` (n, 3); ``density`` (nx, ny, nz), per mm, is how fast the
    cloud thickens: light crossing 1 mm of density 1 keeps 37 % of itself."""
    lo: tuple
    hi: tuple
    values: np.ndarray
    density: np.ndarray
    ramp: np.ndarray

    def __post_init__(self):
        self.values, self.density = np.asarray(self.values, np.float32), np.asarray(self.density, np.float32)
        self.ramp = np.asarray(self.ramp, np.float32).reshape(-1, 3)
        if self.values.ndim != 3 or self.values.shape != self.density.shape:
            raise ValueError("values and density must both be (nx, ny, nz)")


# Shared by the three shaders: the camera, and what the scene's own rays met at a pixel.
_VIEW_WGSL = """
// cam.w: ribbon half-width (mm); right.w: pixels high; up.w: pixels wide; fwd.w: the clock (s)
// a: period (0: no pulses), behind, depth slack (mm), the narrowest half-width (pixels)
// b: the depth buffer's width and height
struct U { cam: vec4<f32>, right: vec4<f32>, up: vec4<f32>, fwd: vec4<f32>, a: vec4<f32>, b: vec4<f32> };
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(3) var<storage, read> DEPTH: array<vec4<f32>>;     // the trace kernel's: distance, object
@group(0) @binding(4) var<storage, read> CLEAR: array<u32>;           // 1 for a glass object

// The picture's pixel i looks along (i - W/2) / H: half a pixel left of its middle here. Depth is 1 at NEAR, 0 far off.
fn place(p: vec3<f32>) -> vec4<f32> {
    let e = p - u.cam.xyz;
    let ez = dot(e, u.fwd.xyz);
    return vec4<f32>(vec2(dot(e, u.right.xyz), dot(e, u.up.xyz)) * 3.0 * vec2(u.right.w / u.up.w, 1.0) + ez / u.b.xy, NEAR, ez);
}
// How far the scene lets this pixel see, mm.
fn sight(pos: vec2<f32>) -> f32 {
    let px = vec2<u32>(min(pos * u.b.xy / vec2(u.up.w, u.right.w), u.b.xy - vec2(1.0)));
    let h = u32(u.b.y);
    let hit = DEPTH[px.x * h + (h - 1u - px.y)];
    if (hit.x < 0.0 || CLEAR[u32(max(hit.y, 0.0))] != 0u) { return 1e30; }
    return hit.x;
}
"""

SLICE_WGSL = _VIEW_WGSL + """
struct Q { corner: vec4<f32>, across: vec4<f32>, up: vec4<f32> };
@group(1) @binding(0) var<uniform> q: Q;
@group(1) @binding(1) var IMG: texture_2d<f32>;
@group(1) @binding(2) var SMP: sampler;
struct V { @builtin(position) pos: vec4<f32>, @location(0) p: vec3<f32>, @location(1) uv: vec2<f32> };
@vertex fn vs(@builtin(vertex_index) i: u32) -> V {
    var o: V;
    o.uv = vec2(f32(i & 1u), f32(i >> 1u));
    o.p = q.corner.xyz + q.across.xyz * o.uv.x + q.up.xyz * o.uv.y;
    o.pos = place(o.p);
    return o;
}
@fragment fn fs(v: V) -> @location(0) vec4<f32> {
    let n = vec2<f32>(textureDimensions(IMG));
    let c = textureSampleLevel(IMG, SMP, (v.uv * (n - 1.0) + 0.5) / n, 0.0);      // the first and last samples lie on the edges
    if (c.w < 0.01 || length(v.p - u.cam.xyz) > sight(v.pos.xy) + u.a.z) { discard; }
    return vec4(c.xyz * c.w, c.w);
}
"""

CLOUD_WGSL = _VIEW_WGSL + """
struct Q { lo: vec4<f32>, hi: vec4<f32> };        // lo.w: the step, mm
@group(1) @binding(0) var<uniform> q: Q;
@group(1) @binding(1) var VOL: texture_3d<f32>;       // colour, density over hi.w, already times the colour
@group(1) @binding(2) var SMP: sampler;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    var p = array<vec2<f32>, 3>(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    return vec4(p[i], 0.0, 1.0);
}
@fragment fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let xy = (pos.xy / vec2(u.up.w, u.right.w) * 2.0 - 1.0) * vec2(1.0, -1.0) - 1.0 / u.b.xy;
    let rd = normalize(u.fwd.xyz * 3.0 + u.right.xyz * xy.x * u.up.w / u.right.w + u.up.xyz * xy.y);
    let s = select(rd, vec3<f32>(1e-9), abs(rd) < vec3<f32>(1e-9));
    let a = (q.lo.xyz - u.cam.xyz) / s;
    let b = (q.hi.xyz - u.cam.xyz) / s;
    let t0 = max(max(max(min(a.x, b.x), min(a.y, b.y)), min(a.z, b.z)), 0.0);
    let t1 = min(min(min(max(a.x, b.x), max(a.y, b.y)), max(a.z, b.z)), sight(pos.xy));
    if (t1 <= t0) { discard; }
    let n = vec3<f32>(textureDimensions(VOL));
    let trips = min(ceil((t1 - t0) / q.lo.w), 512.0);
    let h = (t1 - t0) / trips;
    var c = vec4<f32>(0.0);
    // start each pixel a different fraction of a step in: grain, where there would be bands
    var t = t0 + h * fract(52.9829189 * fract(dot(floor(pos.xy), vec2(0.06711056, 0.00583715))));
    for (var i = 0.0; i < trips; i = i + 1.0) {
        let w = (u.cam.xyz + rd * t - q.lo.xyz) / (q.hi.xyz - q.lo.xyz);
        let v = textureSampleLevel(VOL, SMP, (w * (n - 1.0) + 0.5) / n, 0.0);
        if (v.w > 0.0) {
            let e = 1.0 - exp(-v.w * q.hi.w * h);
            c = c + (1.0 - c.w) * e * vec4(v.xyz / v.w, 1.0);
            if (c.w > 0.99) { break; }
        }
        t = t + h;
    }
    return c;
}
"""

LINES_WGSL = _VIEW_WGSL + """
struct Pt { at: vec4<f32>, way: vec4<f32>, col: vec4<f32> };
@group(0) @binding(1) var<storage, read> PTS: array<Pt>;
@group(0) @binding(2) var<storage, read> SEG: array<u32>;
struct V { @builtin(position) pos: vec4<f32>, @location(0) p: vec3<f32>, @location(1) col: vec3<f32>,
           @location(2) s: vec3<f32>, @location(3) across: f32 };     // s: time, phase, how much of the width is real

@vertex fn vs(@builtin(vertex_index) i: u32, @builtin(instance_index) k: u32) -> V {
    let q = PTS[SEG[k] + (i >> 1u)];
    let side = f32(i & 1u) * 2.0 - 1.0;
    let d = q.at.xyz - u.cam.xyz;
    let z = dot(d, u.fwd.xyz);
    let pixel = max(z, 1e-6) / (1.5 * u.right.w);                     // mm across one pixel there
    let w = max(u.cam.w, u.a.w * pixel);
    let c = cross(q.way.xyz, d);
    let l = length(c);
    let out = select(u.right.xyz, c / l, l > 1e-6 * length(d));
    let p = q.at.xyz + out * side * w;
    var o: V;
    o.pos = place(p);
    o.p = p; o.col = q.col.xyz; o.s = vec3(q.at.w, q.way.w, min(u.cam.w / w, 1.0)); o.across = side;
    return o;
}

@fragment fn fs(v: V) -> @location(0) vec4<f32> {
    let round_ = sqrt(max(1.0 - v.across * v.across, 0.0));           // a tube's face, lit from the eye
    var c = v.col * (0.45 + 0.55 * round_);
    var a = v.s.z;
    if (u.a.x > 0.0) {
        let f = fract((u.fwd.w - v.s.x) / u.a.x + v.s.y);             // 0 at the pulse's head, then its tail
        let glow = exp(-5.0 * f);
        c = mix(c * 0.8, min(c * 1.25 + 0.3, vec3(1.0)), glow);
        a = a * (0.35 + 0.65 * glow);
    }
    if (length(v.p - u.cam.xyz) > sight(v.pos.xy) + u.a.z) { a = a * u.a.y; }
    if (a < 0.004) { discard; }
    return vec4(c * a, a);
}
"""


class OverlayLayer:
    """Draws overlays as the scene's camera sees them, to a texture the size of the window:
    premultiplied RGBA, clear where there is nothing."""
    SAMPLES = 4
    FORMAT = "rgba8unorm"

    def __init__(self, device):
        import wgpu
        self._wgpu, self.device = wgpu, device
        S = wgpu.ShaderStage
        both, ro = S.VERTEX | S.FRAGMENT, {"type": "read-only-storage"}
        group = lambda *e: device.create_bind_group_layout(entries=[dict(binding=i, visibility=v, **k) for i, v, k in e])
        shared = [(0, both, {"buffer": {"type": "uniform"}}), (3, S.FRAGMENT, {"buffer": ro}), (4, S.FRAGMENT, {"buffer": ro})]
        image = lambda d: group((0, both, {"buffer": {"type": "uniform"}}), (1, S.FRAGMENT, {"texture": {"sample_type": "float", "view_dimension": d}}),
                                (2, S.FRAGMENT, {"sampler": {"type": "filtering"}}))
        points = [(1, S.VERTEX, {"buffer": ro}), (2, S.VERTEX, {"buffer": ro})]
        self._groups = {LineSet: [group(*shared, *points)], FieldSlice: [group(*shared), image("2d")], FieldVolume: [group(*shared), image("3d")]}
        self._pipes = {}
        self._sampler = device.create_sampler(mag_filter="linear", min_filter="linear")
        self._made, self._size, self._depth_key = {}, None, None

    def _pipe(self, kind):
        """The pipeline for one kind of overlay, compiled when the first is drawn."""
        if kind not in self._pipes:
            code, shape, deep = {LineSet: (LINES_WGSL, "triangle-strip", True), FieldSlice: (SLICE_WGSL, "triangle-strip", True),
                                 FieldVolume: (CLOUD_WGSL, "triangle-list", False)}[kind]
            module = self.device.create_shader_module(code=code.replace("NEAR", "0.01"))
            over = {"src_factor": "one", "dst_factor": "one-minus-src-alpha", "operation": "add"}
            self._pipes[kind] = self.device.create_render_pipeline(
                layout=self.device.create_pipeline_layout(bind_group_layouts=self._groups[kind]),
                vertex={"module": module, "entry_point": "vs"},
                fragment={"module": module, "entry_point": "fs",
                          "targets": [{"format": self.FORMAT, "blend": {"color": over, "alpha": over}}]},
                primitive={"topology": shape}, multisample={"count": self.SAMPLES},
                depth_stencil={"format": "depth32float", "depth_write_enabled": deep, "depth_compare": "greater" if deep else "always"})
        return self._pipes[kind]

    def _load(self, it):
        """What ``it`` needs on the GPU, made once: its buffers or its second bind group, and what to draw."""
        dev, w = self.device, self._wgpu
        B, T = w.BufferUsage, w.TextureUsage
        ub = lambda: dev.create_buffer(size=96, usage=B.UNIFORM | B.COPY_DST)
        if isinstance(it, LineSet):
            pts, seg = it.packed()
            bufs = [dev.create_buffer_with_data(data=a, usage=B.STORAGE) for a in (pts, seg if len(seg) else np.zeros(1, np.uint32))]
            return dict(ub=ub(), bufs=bufs, group=None, draw=(4, len(seg)))
        if isinstance(it, FieldSlice):
            rows = np.clip(it.image * 255 + 0.5, 0, 255).astype(np.uint8)
            place, size, dim = [*it.corner, 0, *it.across, 0, *it.up, 0], (rows.shape[1], rows.shape[0], 1), "2d"
        elif isinstance(it, FieldVolume):
            most = max(float(it.density.max()), 1e-12)
            x = np.clip(it.values, 0, 1) * (len(it.ramp) - 1)
            col = np.stack([np.interp(x, np.arange(len(it.ramp)), it.ramp[:, k]) for k in range(3)], -1)
            a = (np.clip(it.density, 0, None) / most)[..., None]
            rows = (np.concatenate([col * a, a], -1) * 255 + 0.5).astype(np.uint8).transpose(2, 1, 0, 3)
            lo, hi = np.asarray(it.lo, float), np.asarray(it.hi, float)
            step = float(((hi - lo) / np.maximum(np.array(it.values.shape) - 1, 1)).min())
            place, size, dim = [*lo, step, *hi, most], it.values.shape, "3d"
        else:
            raise TypeError(f"an overlay is a LineSet, FieldSlice or FieldVolume, not {type(it).__name__}")
        tex = dev.create_texture(size=size, dimension=dim, format="rgba8unorm", usage=T.TEXTURE_BINDING | T.COPY_DST)
        rows = np.ascontiguousarray(rows)
        dev.queue.write_texture({"texture": tex}, rows, {"bytes_per_row": 4 * size[0], "rows_per_image": size[1]}, size)
        at = dev.create_buffer_with_data(data=np.array(place, np.float32), usage=B.UNIFORM)
        group = dev.create_bind_group(layout=self._groups[type(it)][1], entries=[
            {"binding": 0, "resource": {"buffer": at, "offset": 0, "size": at.size}},
            {"binding": 1, "resource": tex.create_view()}, {"binding": 2, "resource": self._sampler}])
        return dict(ub=ub(), bufs=[], group=group, draw=(4, 1) if dim == "2d" else (3, 1))

    def _targets(self, size):
        T = self._wgpu.TextureUsage
        make = lambda n, use, f=self.FORMAT: self.device.create_texture(size=(*size, 1), sample_count=n, format=f, usage=use)
        self._near = make(self.SAMPLES, T.RENDER_ATTACHMENT, "depth32float").create_view()
        self._many = make(self.SAMPLES, T.RENDER_ATTACHMENT).create_view()
        self.texture = make(1, T.RENDER_ATTACHMENT | T.TEXTURE_BINDING | T.COPY_SRC)
        self.view, self._size = self.texture.create_view(), size

    def draw(self, overlays, ws, cam, target, res, size, clock=0.0, glass=(), version=0):
        """Draw ``overlays`` as the camera at ``cam`` sees them, ``size`` pixels, and return the
        texture's view. ``ws`` is the WgslScene that hides them, traced at ``res`` again only when
        the camera or the scene moved (``version`` changed). ``glass``: for each object, whether to see through it."""
        order = (FieldVolume, FieldSlice, LineSet)
        for it in overlays:
            if it not in self._made:
                self._made[it] = self._load(it)
        self._made = {it: self._made[it] for it in overlays}
        size = (max(int(size[0]), 1), max(int(size[1]), 1))
        if size != self._size:
            self._targets(size)
        cfg = ws._camera_cfg(cam, target, res, ws.reach(cam), 1e-3, 512)
        key = (ws, version, cfg.tobytes(), tuple(glass))
        if key != self._depth_key:
            tiles = ws._build_tiles(cfg, res) if ws.leaf_lists and ws.layout.n_nodes else None
            self._depth = ws._encode("trace", cfg, res[0] * res[1], ray_aware=ws.ray_aware, lists=tiles is not None, tiles_buf=tiles)
            clear = np.append(np.asarray(glass, np.uint32), np.zeros(1, np.uint32))
            self._clear = self.device.create_buffer_with_data(data=clear, usage=self._wgpu.BufferUsage.STORAGE)
            self._depth_key = key
        enc = self.device.create_command_encoder()
        rp = enc.begin_render_pass(color_attachments=[{"view": self._many, "resolve_target": self.view, "load_op": "clear",
                                                       "store_op": "discard", "clear_value": (0, 0, 0, 0)}],
                                   depth_stencil_attachment={"view": self._near, "depth_load_op": "clear", "depth_store_op": "discard",
                                                             "depth_clear_value": 0.0})
        for it in sorted(overlays, key=lambda o: order.index(type(o))):
            got, r, period, behind = self._made[it], 0.0, 0.0, 0.0
            if isinstance(it, LineSet):
                r, behind, period = it.radius, it.behind, 0.0 if it.times is None else float(it.period)
            if not got["draw"][1]:
                continue
            self.device.queue.write_buffer(got["ub"], 0, np.array(
                [*cfg[0:3], r, *cfg[4:7], size[1], *cfg[8:11], size[0], *cfg[12:15], clock,
                 period, behind, r + 1e-3, 0.6, res[0], res[1], 0, 0], np.float32).tobytes())
            bound = {0: got["ub"], 3: self._depth, 4: self._clear, **dict(enumerate(got["bufs"], 1))}
            rp.set_pipeline(self._pipe(type(it)))
            rp.set_bind_group(0, self.device.create_bind_group(layout=self._groups[type(it)][0], entries=[
                {"binding": i, "resource": {"buffer": b, "offset": 0, "size": b.size}} for i, b in bound.items()]))
            if got["group"] is not None:
                rp.set_bind_group(1, got["group"])
            rp.draw(*got["draw"])
        rp.end()
        self.device.queue.submit([enc.finish()])
        return self.view

    def image(self):
        """The layer last drawn, (H, W, 4) in 0 to 1, premultiplied, top row first."""
        W, H = self._size
        data = self.device.queue.read_texture({"texture": self.texture}, {"bytes_per_row": W * 4, "rows_per_image": H}, (W, H, 1))
        return np.frombuffer(data, np.uint8).reshape(H, W, 4).astype(np.float32) / 255.0
