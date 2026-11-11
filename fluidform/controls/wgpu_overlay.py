"""The controls panel's layer rasterised on wgpu: ``canvas.UIOverlay`` without Taichi.

Same producers and the same primitive records (``canvas.DrawList``, binned into
bands by ``canvas.bin_bands``); the raster kernel is ``canvas._raster`` in WGSL.
The layer is a storage buffer of packed premultiplied RGBA8, one u32 per window
pixel, rows top-down (``LAYER[y * W + x]``), which a presenter blends over the
picture as ``canvas._present`` does (see ``viewer.PRESENT_WGSL``). Unlike the
Taichi layer it can be reallocated, so it follows the window's size.
"""

import numpy as np

from .canvas import BAND_H, NF, TEXT_GAMMA, bin_bands

RASTER_WGSL = """
@group(0) @binding(0) var<storage, read_write> LAYER: array<u32>;
@group(0) @binding(1) var<storage, read> ATLAS: array<u32>;
@group(0) @binding(2) var<storage, read> PR: array<f32>;
@group(0) @binding(3) var<storage, read> BS: array<i32>;
@group(0) @binding(4) var<storage, read> BI: array<i32>;
// x0, y0, w, h of the region; layer width; atlas width; band height; text gamma
@group(0) @binding(5) var<storage, read> CF: array<f32>;

fn pr(q: i32, c: i32) -> f32 { return PR[u32(q * NF + c)]; }

fn hsv2rgb(h: f32, s: f32, v: f32) -> vec3<f32> {
    let k = vec3<f32>(0.0, 4.0, 2.0);
    let x = (vec3<f32>(h * 6.0) + k) - 6.0 * floor((vec3<f32>(h * 6.0) + k) / 6.0);
    let rgb = min(max(abs(x - 3.0) - 1.0, vec3<f32>(0.0)), vec3<f32>(1.0));
    return v * (1.0 + s * (rgb - 1.0));
}

fn round_box(px: f32, py: f32, x0: f32, y0: f32, x1: f32, y1: f32, rad: f32) -> f32 {
    let hx = (x1 - x0) * 0.5;
    let hy = (y1 - y0) * 0.5;
    let r = min(rad, min(hx, hy));
    let qx = abs(px - (x0 + hx)) - hx + r;
    let qy = abs(py - (y0 + hy)) - hy + r;
    return sqrt(max(qx, 0.0) * max(qx, 0.0) + max(qy, 0.0) * max(qy, 0.0)) + min(max(qx, qy), 0.0) - r;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = i32(CF[2]);
    let h = i32(CF[3]);
    if (i32(gid.x) >= w || i32(gid.y) >= h) { return; }
    let X = i32(CF[0]) + i32(gid.x);
    let Y = i32(CF[1]) + i32(gid.y);
    let px = f32(X) + 0.5;
    let py = f32(Y) + 0.5;
    let band = Y / i32(CF[6]);
    var acc = vec4<f32>(0.0);
    for (var k = BS[band]; k < BS[band + 1]; k = k + 1) {
        let q = BI[k];
        if (px < pr(q, 10) || py < pr(q, 11) || px >= pr(q, 12) || py >= pr(q, 13)) { continue; }
        let soft = pr(q, 18);
        if (px < pr(q, 1) - soft - 1.0 || px > pr(q, 3) + soft + 1.0
                || py < pr(q, 2) - soft - 1.0 || py > pr(q, 4) + soft + 1.0) { continue; }
        let kind = i32(pr(q, 0));
        var col = vec3<f32>(pr(q, 6), pr(q, 7), pr(q, 8));
        var cov = 0.0;
        if (kind == 1) {
            if (px >= pr(q, 1) && px < pr(q, 3) && py >= pr(q, 2) && py < pr(q, 4)) {
                let u = i32(pr(q, 14)) + (X - i32(pr(q, 1)));
                let v = i32(pr(q, 15)) + (Y - i32(pr(q, 2)));
                cov = pow(f32(ATLAS[u32(v * i32(CF[5]) + u)]) / 255.0, CF[7]);
            }
        } else if (kind == 2) {
            let ax = pr(q, 14);
            let ay = pr(q, 15);
            let bx = pr(q, 16) - ax;
            let by = pr(q, 17) - ay;
            let l2 = max(bx * bx + by * by, 1e-6);
            let t = min(max(((px - ax) * bx + (py - ay) * by) / l2, 0.0), 1.0);
            let dx = px - ax - bx * t;
            let dy = py - ay - by * t;
            cov = min(max(0.5 - (sqrt(dx * dx + dy * dy) - pr(q, 19) * 0.5), 0.0), 1.0);
        } else {
            var sd = round_box(px, py, pr(q, 1), pr(q, 2), pr(q, 3), pr(q, 4), pr(q, 5));
            let stroke = pr(q, 19);
            if (stroke > 0.0) { sd = abs(sd + stroke * 0.5) - stroke * 0.5; }
            if (soft > 0.0) {
                let c = min(max(0.5 - sd / soft, 0.0), 1.0);
                cov = c * c * (3.0 - 2.0 * c);
            } else {
                cov = min(max(0.5 - sd, 0.0), 1.0);
            }
            if (kind == 3) {
                let s = (px - pr(q, 1)) / max(pr(q, 3) - pr(q, 1), 1.0);
                let v = 1.0 - (py - pr(q, 2)) / max(pr(q, 4) - pr(q, 2), 1.0);
                col = hsv2rgb(pr(q, 14), min(max(s, 0.0), 1.0), min(max(v, 0.0), 1.0));
            } else if (kind == 4) {
                let hh = (px - pr(q, 1)) / max(pr(q, 3) - pr(q, 1), 1.0);
                col = hsv2rgb(min(max(hh, 0.0), 0.9999), 1.0, 1.0);
            } else if (kind == 5) {
                let tr = min(max((px - pr(q, 1)) / max(pr(q, 3) - pr(q, 1), 1e-3), 0.0), 1.0);
                col = col + (vec3<f32>(pr(q, 14), pr(q, 15), pr(q, 16)) - col) * tr;
            }
        }
        let al = pr(q, 9) * cov;
        if (al > 0.0) {
            acc = vec4<f32>(col * al + acc.xyz * (1.0 - al), al + acc.w * (1.0 - al));
        }
    }
    let b = vec4<u32>(min(max(acc, vec4<f32>(0.0)), vec4<f32>(1.0)) * 255.0 + 0.5);
    LAYER[u32(Y) * u32(CF[4]) + u32(X)] = b.x | (b.y << 8u) | (b.z << 16u) | (b.w << 24u);
}
""".replace("NF", str(NF))


class WgpuOverlay:
    """``canvas.UIOverlay`` on a wgpu device: ``submit``/``remove`` producers'
    primitives, ``flush`` re-rasters the layer when they changed, and ``layer``
    is the buffer a presenter reads (``bbox`` is the screen box it covers)."""

    ORDER = ("panel", "hud")

    def __init__(self, device, res, atlas):
        import wgpu
        self._wgpu, self.device, self.atlas = wgpu, device, atlas
        self._layers = {}
        self._dirty = False
        self._bbox = None
        self.raster_count = 0
        self._atlas_buf = None
        self._atlas_shape = None
        module = device.create_shader_module(code=RASTER_WGSL)
        self._pipe = device.create_compute_pipeline(layout="auto", compute={"module": module, "entry_point": "main"})
        self.resize(res)

    def resize(self, res):
        """A new window size: a new (cleared) layer, re-rastered on the next flush."""
        self.res = (int(res[0]), int(res[1]))
        B = self._wgpu.BufferUsage
        self.layer = self.device.create_buffer(size=4 * self.res[0] * self.res[1],
                                               usage=B.STORAGE | B.COPY_SRC | B.COPY_DST)
        self._bbox = None
        self._dirty = bool(self._layers)

    @property
    def bbox(self):
        return self._bbox

    @property
    def n_bands(self):
        return (self.res[1] + BAND_H - 1) // BAND_H

    def submit(self, name, prims, bbox):
        old = self._layers.get(name)
        if old is not None and old[1] == bbox and old[0].shape == prims.shape and np.array_equal(old[0], prims):
            return
        if prims is None or len(prims) == 0:
            if old is None:
                return
            self._layers.pop(name, None)
        else:
            self._layers[name] = (prims, bbox)
        self._dirty = True

    def remove(self, name):
        if self._layers.pop(name, None) is not None:
            self._dirty = True

    @property
    def visible(self):
        return bool(self._layers) or self._bbox is not None

    def _pixel_bbox(self, b):
        W, H = self.res
        x0, y0 = max(0, int(np.floor(b[0]))), max(0, int(np.floor(b[1])))
        x1, y1 = min(W, int(np.ceil(b[2]))), min(H, int(np.ceil(b[3])))
        return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None

    def _storage(self, arr):
        return self.device.create_buffer_with_data(data=np.ascontiguousarray(arr),
                                                   usage=self._wgpu.BufferUsage.STORAGE)

    def _atlas(self):
        a = self.atlas
        if self._atlas_buf is None or a.dirty or self._atlas_shape != a.pixels.shape:
            self._atlas_buf = self._storage(a.pixels.astype(np.uint32).ravel())
            self._atlas_shape = a.pixels.shape
            a.dirty = False
        return self._atlas_buf

    def flush(self):
        """Re-raster the layer over the old and new boxes if any producer changed."""
        if not self._dirty:
            return
        self._dirty = False
        parts = [self._layers[n] for n in self.ORDER if n in self._layers]
        parts += [v for n, v in self._layers.items() if n not in self.ORDER]
        new_bbox = None
        for _, b in parts:
            pb = self._pixel_bbox(b) if b is not None else None
            if pb is None:
                continue
            new_bbox = pb if new_bbox is None else (min(new_bbox[0], pb[0]), min(new_bbox[1], pb[1]),
                                                    max(new_bbox[2], pb[2]), max(new_bbox[3], pb[3]))
        region = new_bbox
        if self._bbox is not None:
            ob = self._bbox
            region = ob if region is None else (min(region[0], ob[0]), min(region[1], ob[1]),
                                                max(region[2], ob[2]), max(region[3], ob[3]))
        self._bbox = new_bbox
        if region is None:
            return
        prims = np.concatenate([p for p, _ in parts]) if parts else np.zeros((0, NF), np.float32)
        band_start, items = bin_bands(prims, self.n_bands)
        if len(prims) == 0:
            prims = np.zeros((1, NF), np.float32)
        x0, y0, x1, y1 = region
        cfg = np.array([x0, y0, x1 - x0, y1 - y0, self.res[0], self.atlas.pixels.shape[1], BAND_H, TEXT_GAMMA],
                       np.float32)
        bufs = [self.layer, self._atlas(), self._storage(prims.astype(np.float32).ravel()),
                self._storage(band_start.astype(np.int32)), self._storage(items.astype(np.int32)),
                self._storage(cfg)]
        dev = self.device
        group = dev.create_bind_group(layout=self._pipe.get_bind_group_layout(0), entries=[
            {"binding": i, "resource": {"buffer": b}} for i, b in enumerate(bufs)])
        enc = dev.create_command_encoder()
        cp = enc.begin_compute_pass()
        cp.set_pipeline(self._pipe)
        cp.set_bind_group(0, group)
        cp.dispatch_workgroups((x1 - x0 + 7) // 8, (y1 - y0 + 7) // 8)
        cp.end()
        dev.queue.submit([enc.finish()])
        self.raster_count += 1

    def read_region(self, x0, y0, x1, y1):
        """The layer's pixels in rows [y0, y1), columns [x0, x1) as a (y1 - y0, x1 - x0) uint32
        array, top row first (``UIOverlay.read_region``)."""
        W = self.res[0]
        data = np.frombuffer(self.device.queue.read_buffer(self.layer), np.uint32).reshape(self.res[1], W)
        return np.ascontiguousarray(data[y0:y1, x0:x1])
