"""Path-traced renders of the bracket designs with FluidForm, and the stress picture.

The three designs are voxel masks (``parts.Parts.mask``). For drawing, a mask becomes a
signed distance grid (exact Euclidean distance of the voxel solid, lightly smoothed so
walls are not stair-stepped) held in a ``GridSDF`` scene object, which the FluidForm path
tracer treats like any other implicit object. Titanium is a metallic grey with a studio
environment of softboxes; the background is pure black.

Bracket coordinates are z-up; FluidForm's scene is y-up. ``to_scene`` rotates the grid
(x, y, z) -> (x, z, -y), a proper rotation, so nothing is mirrored.

The stress picture is rendered by a small Taichi sphere tracer over the same grid, because
the colour comes from the FEA field, not from a material: each hit takes its colour from the
stress at that point (inferno), shaded by the surface normal and a soft key light.
"""

import math
import time
from pathlib import Path

import numpy as np
import taichi as ti
from scipy import ndimage

from fluidform.geometry_object import GeometryObject


# ── grids ──────────────────────────────────────────────────────────────────────

def sdf_from_mask(mask: np.ndarray, h: float, smooth: float = 0.7) -> np.ndarray:
    """Signed distance (mm, negative inside) of a voxel solid, smoothed by a Gaussian of ``smooth`` voxels."""
    inside = ndimage.distance_transform_edt(mask)
    outside = ndimage.distance_transform_edt(~mask)
    sdf = np.where(mask, -(inside - 0.5), outside - 0.5) * h
    if smooth > 0:
        sdf = ndimage.gaussian_filter(sdf, smooth)
    return sdf.astype(np.float32)


def to_scene(arr: np.ndarray, lo, shape_h) -> tuple:
    """Bracket (x, y, z) array -> scene (x, z, -y) array and its scene-space minimum corner.
    ``lo`` is the bracket-space minimum corner, ``shape_h`` the (nx, ny, nz, h) of the grid."""
    nx, ny, nz, h = shape_h
    out = np.ascontiguousarray(np.transpose(arr, (0, 2, 1))[:, :, ::-1])
    origin = np.array([lo[0], lo[2], -(lo[1] + ny * h)])
    return out, origin


def pad_grid(sdf: np.ndarray, origin, h, pad_cells=4):
    out = np.pad(sdf, pad_cells, mode="edge") + 0.0
    # distance grows outside the padded box so the tracer never steps into the void
    return out, np.asarray(origin) - pad_cells * h


@ti.data_oriented
class GridSDF(GeometryObject):
    """A signed distance grid sampled trilinearly. ``sdf[i, j, k]`` is the value at
    ``origin + (i, j, k) * h`` (node convention)."""

    direct_sdf = True

    def __init__(self, sdf: np.ndarray, origin, h: float, **kwargs):
        super().__init__(**kwargs)
        self.bakeable = False
        self.center = ti.Vector([0.0, 0.0, 0.0])
        self.orientation = ti.Vector([0.0, 0.0, 0.0, 1.0])
        self.res = tuple(int(n) for n in sdf.shape)
        self.h = float(h)
        self.bounds_min = ti.Vector([float(x) for x in origin])
        ext = [float(origin[i] + (self.res[i] - 1) * h) for i in range(3)]
        self.bounds_max = ti.Vector(ext)
        self.padding_min = float(2 * h)
        self.grid = ti.field(dtype=ti.f32, shape=self.res)
        self.grid.from_numpy(np.ascontiguousarray(sdf, dtype=np.float32))

    def aabb_hint(self):
        return ((float(self.bounds_min[0]), float(self.bounds_min[1]), float(self.bounds_min[2])),
                (float(self.bounds_max[0]), float(self.bounds_max[1]), float(self.bounds_max[2])))

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        gp = (p - self.bounds_min) / self.h
        n = ti.Vector([self.res[0], self.res[1], self.res[2]])
        d = 0.0
        inside = (gp >= 0.0).all() and (gp <= ti.cast(n - 1, ti.f32)).all()
        if inside:
            base = ti.cast(ti.floor(gp), ti.i32)
            base = ti.math.clamp(base, 0, n - 2)
            f = gp - ti.cast(base, ti.f32)
            c00 = ti.math.mix(self.grid[base], self.grid[base + ti.Vector([1, 0, 0])], f.x)
            c10 = ti.math.mix(self.grid[base + ti.Vector([0, 1, 0])], self.grid[base + ti.Vector([1, 1, 0])], f.x)
            c01 = ti.math.mix(self.grid[base + ti.Vector([0, 0, 1])], self.grid[base + ti.Vector([1, 0, 1])], f.x)
            c11 = ti.math.mix(self.grid[base + ti.Vector([0, 1, 1])], self.grid[base + ti.Vector([1, 1, 1])], f.x)
            d = ti.math.mix(ti.math.mix(c00, c10, f.y), ti.math.mix(c01, c11, f.y), f.z)
        else:
            center = (self.bounds_min + self.bounds_max) * 0.5
            extent = (self.bounds_max - self.bounds_min) * 0.5
            q = ti.abs(p - center) - extent
            d = ti.Vector([ti.max(q.x, 0.0), ti.max(q.y, 0.0), ti.max(q.z, 0.0)]).norm() + self.padding_min
        return d * 0.9           # trilinear sampling of a distance field slightly overestimates: stay conservative


# ── scene ──────────────────────────────────────────────────────────────────────

def studio_environment(scene, strip_radiance: float = 4.0):
    """Black everywhere the camera looks directly, plus soft overhead and side softboxes for the metal to
    reflect (after ``Renders/generate_renders.py``)."""
    H, W = scene._HDRI_H, scene._HDRI_W
    theta = (np.arange(H) + 0.5) / H * np.pi
    phi = (np.arange(W) + 0.5) / W * 2.0 * np.pi - np.pi
    th, ph = np.meshgrid(theta, phi, indexing="ij")

    def band(x, lo, hi, soft):
        return np.clip((x - lo + soft) / soft, 0, 1) * np.clip((hi + soft - x) / soft, 0, 1)

    def phi_dist(a):
        return np.abs((ph - a + np.pi) % (2.0 * np.pi) - np.pi)

    deg = np.pi / 180.0
    top = sum(band(th, 8 * deg, 40 * deg, 4 * deg) * band(phi_dist(a), 0, 12 * deg, 4 * deg) for a in (np.pi / 2, -np.pi / 2))
    back = sum(band(th, 50 * deg, 105 * deg, 5 * deg) * band(phi_dist(a), 0, 6 * deg, 2 * deg) for a in (45 * deg, 135 * deg))
    sides = sum(band(th, 45 * deg, 110 * deg, 6 * deg) * band(phi_dist(a), 0, 16 * deg, 5 * deg) for a in (0.0, np.pi))
    strips = np.clip(top + back + sides, 0.0, 1.0)[..., None] * strip_radiance
    env = strips * np.array([1.0, 0.98, 0.95], dtype=np.float32)
    scene.hdri_pixels.from_numpy(np.ascontiguousarray(env.transpose(1, 0, 2), dtype=np.float32))
    scene.hdri_enabled[None] = 1
    scene._hdri_loaded = True


def make_scene(objects, res=(2560, 1440), camera_pos=(150.0, 110.0, 190.0), target=(25.0, 30.0, 0.0), strip=4.0):
    from fluidform.scene_renderer import BuildVolume, Camera, Scene
    scene = Scene(name="Bracket", res=res, camera=Camera(pos=camera_pos, target=target),
                  build_volume=BuildVolume(center=[0, 35, 0], size=[400, 200, 300], shape="box"),
                  theme="Dark", objects=objects, show_controls=False, headless=True)
    scene.rt_enabled = True
    scene.show_bbox = False
    scene.show_floor = False
    scene.set_skylight(intensity=0.0)
    studio_environment(scene, strip)
    return scene


def titanium(**kw):
    return dict(color=(0.60, 0.62, 0.66), metallic=1.0, roughness=0.30, **kw)


def render_to_array(scene, min_samples: int = 256, max_seconds: float = 1500.0) -> np.ndarray:
    """Accumulate path-traced samples to ``min_samples`` and return the (x, y, 3) linear array."""
    scene.precompile()
    t0 = time.perf_counter()
    while True:
        scene.render()
        if scene._rt_stride == 1 and scene._rt_frame_count >= min_samples:
            break
        if time.perf_counter() - t0 > max_seconds:
            print(f"  stopped at the {max_seconds:.0f} s budget (samples={scene._rt_frame_count})")
            break
    buf = scene.pixels_accum if scene._accum_count > 1 else scene.pixels
    return buf.to_numpy()


def to_image(pixels: np.ndarray):
    from PIL import Image
    rgb = (np.clip(pixels, 0, 1) * 255.0).round().astype(np.uint8)
    return Image.fromarray(rgb.transpose(1, 0, 2)[::-1], mode="RGB")


def save_jpeg(img, path: Path, max_kb: int = 700, quality: int = 88):
    """JPEG at ``quality``, lowered until it fits ``max_kb``."""
    q = quality
    while True:
        img.save(path, "JPEG", quality=q, optimize=True, subsampling=0 if q >= 85 else 2)
        if path.stat().st_size <= max_kb * 1024 or q <= 60:
            break
        q -= 2
    return q
