"""
Advanced: Working with an Imported Mesh (Lattice Part and Casting Mould)
========================================================================
Once an STL is imported, `MeshObject` turns it into a signed distance field.
From there it is geometry like any other: it can be offset, intersected,
subtracted and evaluated anywhere in space. This example uses the Stanford
Bunny for two jobs it couldn't do as a triangle mesh without a CAD kernel:

  Lattice part (left)
      A lightweight printable bunny: a 2 mm solid skin (the bunny's SDF
      offset inward) round a Gyroid TPMS core. The Gyroid's wall thickness
      is graded by distance to the surface (thick just under the skin where
      the part takes load, thin in the middle), and the core is filleted
      into the skin. Two powder-escape holes through the base let
      unfused powder out after an SLS / SLM build. They open both Gyroid
      labyrinths to the outside; the exported mesh still has about 150
      small sealed pockets (the largest ~2,900 mm³ can trap powder in the
      thin ears and where the skin meets the sheet), so treat it as a
      starting point for a print, not a finished one. A quarter is cut away
      in the view so the lattice shows (exports are whole).

  Casting mould (right)
      A two-part block mould: the bunny subtracted from a block, split by a
      horizontal parting plane at the bunny's widest section into a drag
      (bottom) and a cope (top, lifted off and, in the view, sectioned through
      the sprue so its cavity shows). The pouring sprue and the two
      vents are placed from the mesh itself: the sprue on the highest point
      of the back, the vents on the two ear tips (the highest points, where
      air would otherwise be trapped). Hemispherical registration keys on
      the drag locate the cope. The bunny's ears and head are undercuts for
      this split, so a rigid two-part mould wouldn't release: cast this as a
      flexible (silicone) mould, or add loose pieces.

All parts are `direct_sdf` GeometryObject subclasses that call the imported
bunny's own `SDF(p)`, so there are no grid bakes or voxel booleans: the
skin, lattice and cavity are exact to the import grid's accuracy.

Export
------
    python Examples/Advanced/example_mesh_lattice_mould.py --export

writes `exports/bunny_lattice.stl`, `exports/bunny_mould_drag.stl` and
`exports/bunny_mould_cope.stl` via Marching Cubes, one part each, and exits.
`--res N` sets the samples along each part's longest axis (default 320; the
lattice walls are ~1 mm, so don't go much below 200).

Requires:
    Examples/Models/Stanford_Bunny_sample.stl

Run:
    python Examples/Advanced/example_mesh_lattice_mould.py

Startup: about 6.5 s on a cold kernel cache, about 1.7 s once cached (the
bunny is voxelised on every start); about 21 ms a frame at 1280x720 in
Direct mode.
"""

import argparse
import math
import os

import numpy as np
import taichi as ti

from fluidform.geometry_object import GeometryObject
from fluidform.marching_cubes import MarchingCubes
from fluidform.mesh_object import MeshObject
from fluidform.scene_renderer import BuildVolume, Camera, Scene

STL_PATH = "Examples/Models/Stanford_Bunny_sample.stl"

# Materials, as GeometryObject keyword arguments.
TITANIUM = dict(color=(0.60, 0.58, 0.55), metallic=1.0, roughness=0.45)   # as-printed Ti-6Al-4V
SILICONE = dict(color=(0.42, 0.66, 0.78), metallic=0.0, roughness=0.55)


# ═══════════════════════════════════════════════════════════════════════════
#  Design: read off the mesh
# ═══════════════════════════════════════════════════════════════════════════

def _height_peaks(vertices, cell=4.0, window=2):
    """Local maxima of the mesh's top-down height map, highest first, as
    (height, x, z). A cell is a peak if nothing within `window` cells of it
    is higher."""
    v = vertices
    lo = v[:, [0, 2]].min(axis=0) - cell
    ij = np.floor((v[:, [0, 2]] - lo) / cell).astype(int)
    n = ij.max(axis=0) + 1
    h = np.full(n, -np.inf)
    np.maximum.at(h, (ij[:, 0], ij[:, 1]), v[:, 1])
    peaks = []
    for i, j in zip(*np.nonzero(np.isfinite(h))):
        nb = h[max(i - window, 0):i + window + 1, max(j - window, 0):j + window + 1]
        if h[i, j] >= nb.max():
            peaks.append((float(h[i, j]), float(lo[0] + (i + 0.5) * cell), float(lo[1] + (j + 0.5) * cell)))
    return sorted(peaks, reverse=True)


def _widest_height(vertices, band=4.0):
    """Height of the horizontal band with the largest x-by-z extent: where
    the parting plane goes."""
    v = vertices
    best, best_y = -1.0, 0.5 * (v[:, 1].min() + v[:, 1].max())
    for y in np.arange(v[:, 1].min(), v[:, 1].max(), band):
        s = v[(v[:, 1] >= y) & (v[:, 1] < y + band)]
        if len(s) > 10:
            area = np.ptp(s[:, 0]) * np.ptp(s[:, 2])
            if area > best:
                best, best_y = area, float(y + 0.5 * band)
    return best_y


class _Design:
    def __init__(self, bunny, skin=2.0, cell=12.0, margin=12.0, lift=75.0, gap=70.0):
        v = np.asarray(bunny.mesh.vertices)
        lo, hi = v.min(axis=0), v.max(axis=0)
        self.lo, self.hi = lo, hi
        self.skin, self.cell = skin, cell
        size = hi - lo

        # Lattice part on the left, mould on the right.
        self.lat_x = -(0.5 * size[0] + margin + 0.5 * gap)
        self.mould_x = 0.5 * size[0] + margin + 0.5 * gap
        self.powder_holes = [(sx * 0.18 * size[0], dz) for sx in (-1, 1) for dz in (-10.0, 0.0, 10.0)]

        # Mould block round the bunny, split at its widest section.
        self.margin = margin
        self.b_lo = lo - margin
        self.b_hi = hi + margin
        self.part_y = _widest_height(v)
        self.lift = lift
        peaks = _height_peaks(v)
        if len(peaks) < 3:
            raise RuntimeError("expected two ear tips and a back on the bunny's height map")
        ears = [p for p in peaks[:2]]
        back = next(p for p in peaks[2:]
                    if all(math.hypot(p[1] - e[1], p[2] - e[2]) > 30.0 for e in ears))
        # (height, x, z) of each channel's entry point on the bunny.
        self.vents = ears
        self.sprue = back
        self.sprue_r, self.vent_r = 4.0, 1.5
        self.cup_r, self.cup_h = 10.0, 12.0
        # Registration keys near the block's corners, on the parting plane.
        kx = 0.5 * (self.b_hi[0] - self.b_lo[0]) - 0.6 * margin
        kz = 0.5 * (self.b_hi[2] - self.b_lo[2]) - 0.6 * margin
        cx, cz = 0.5 * (self.b_lo[0] + self.b_hi[0]), 0.5 * (self.b_lo[2] + self.b_hi[2])
        self.keys = [(cx + sx * kx, cz + sz * kz) for sx in (-1, 1) for sz in (-1, 1)]
        self.key_r = 0.4 * margin


# ═══════════════════════════════════════════════════════════════════════════
#  Parts
# ═══════════════════════════════════════════════════════════════════════════

@ti.func
def _smin(a: ti.f32, b: ti.f32, k: ti.f32) -> ti.f32:
    h = ti.max(k - ti.abs(a - b), 0.0) / k
    return ti.min(a, b) - h * h * k * 0.25


@ti.func
def _box(q: ti.math.vec3, b: ti.math.vec3) -> ti.f32:
    d = ti.abs(q) - b
    return ti.max(d, 0.0).norm() + ti.min(ti.max(d.x, ti.max(d.y, d.z)), 0.0)


_LATTICE, _DRAG, _COPE = range(3)


@ti.data_oriented
class BunnyPart(GeometryObject):
    """One part made from the imported bunny's SDF, selected by `part`."""

    direct_sdf = True

    def __init__(self, part, bunny, design, cutaway=True, **kwargs):
        super().__init__(**kwargs)
        g = design
        self.part = part
        self.bunny = bunny
        self.center = ti.Vector([0.0, 0.0, 0.0])
        self.cutaway = 1 if (cutaway and part == _LATTICE) else 0
        self.cope_cut = 1 if (cutaway and part == _COPE) else 0
        self.cut_z = g.sprue[2]
        self.skin = g.skin
        self.k = 2.0 * math.pi / g.cell
        self.powder_holes = g.powder_holes
        self.ox = g.lat_x if part == _LATTICE else g.mould_x
        # The block's underside sits on the build plate (y = 0); the cope is lifted off it.
        self.oy = 0.0 if part == _LATTICE else -float(g.b_lo[1]) + (g.lift if part == _COPE else 0.0)
        self.b_c = [float(c) for c in 0.5 * (g.b_lo + g.b_hi)]
        self.b_h = [float(c) for c in 0.5 * (g.b_hi - g.b_lo)]
        self.b_top = float(g.b_hi[1])
        self.part_y = g.part_y
        self.channels = [(g.sprue[1], g.sprue[2], g.sprue[0], g.sprue_r)] + \
                        [(v[1], v[2], v[0], g.vent_r) for v in g.vents]
        self.cup_r, self.cup_h = g.cup_r, g.cup_h
        self.keys, self.key_r = g.keys, g.key_r
        lo, hi = g.lo, g.hi
        pad = 2.0
        if part == _LATTICE:
            self.bounds_min = (self.ox + lo[0] - pad, lo[1] - pad, lo[2] - pad)
            self.bounds_max = (self.ox + hi[0] + pad, hi[1] + pad, hi[2] + pad)
        elif part == _DRAG:
            self.bounds_min = (self.ox + g.b_lo[0] - pad, g.b_lo[1] + self.oy - pad, g.b_lo[2] - pad)
            self.bounds_max = (self.ox + g.b_hi[0] + pad, g.part_y + g.key_r + self.oy + pad, g.b_hi[2] + pad)
        else:
            self.bounds_min = (self.ox + g.b_lo[0] - pad, g.part_y + self.oy - pad, g.b_lo[2] - pad)
            self.bounds_max = (self.ox + g.b_hi[0] + pad, g.b_hi[1] + self.oy + pad, g.b_hi[2] + pad)

    @ti.func
    def _lattice(self, p: ti.math.vec3) -> ti.f32:
        d = self.bunny.SDF(p)
        skin = ti.max(d, -(d + self.skin))
        # Gyroid sheet, wall graded from ~2.6 mm under the skin to ~1 mm deep inside.
        q = p * self.k
        gy = ti.sin(q.x) * ti.cos(q.y) + ti.sin(q.y) * ti.cos(q.z) + ti.sin(q.z) * ti.cos(q.x)
        tau = 0.35 + 0.25 * ti.exp(ti.min(d + self.skin, 0.0) / 10.0)
        sheet = (ti.abs(gy) - tau) / (self.k * 1.6)
        core = ti.max(sheet, d + self.skin - 0.5)
        solid = _smin(skin, core, 1.2)
        # Powder-escape holes up through the base skin.
        for i in ti.static(range(len(self.powder_holes))):
            hx, hz = self.powder_holes[i]
            hole = ti.max(ti.sqrt((p.x - hx) ** 2 + (p.z - hz) ** 2) - 3.0, p.y - (self.skin + 7.0))
            solid = ti.max(solid, -hole)
        if ti.static(self.cutaway):
            solid = ti.max(solid, ti.min(p.x, p.z))     # remove the +x, +z quarter
        return solid * 0.9      # the Gyroid distance is an estimate

    @ti.func
    def _channels(self, p: ti.math.vec3) -> ti.f32:
        """Sprue (with its pouring cup) and vents, from each entry point on the
        bunny straight up through the top of the block."""
        d = 1e9
        for i in ti.static(range(len(self.channels))):
            cx, cz, y0, r = self.channels[i]
            rr = ti.sqrt((p.x - cx) ** 2 + (p.z - cz) ** 2)
            c = ti.max(rr - r, ti.max(y0 - 2.0 - p.y, p.y - self.b_top - 1.0))
            if ti.static(i == 0):
                # Pouring cup: a cone opening up to cup_r at the block top.
                s = (self.cup_r - r) / self.cup_h
                rc = r + ti.max(p.y - (self.b_top - self.cup_h), 0.0) * s
                c = ti.min(c, ti.max((rr - rc) / ti.sqrt(1.0 + s * s),
                                     ti.max(self.b_top - self.cup_h - p.y, p.y - self.b_top - 1.0)))
            d = ti.min(d, c)
        return d

    @ti.func
    def _keys(self, p: ti.math.vec3) -> ti.f32:
        d = 1e9
        for i in ti.static(range(len(self.keys))):
            kx, kz = self.keys[i]
            d = ti.min(d, (p - ti.Vector([kx, self.part_y, kz])).norm() - self.key_r)
        return d

    @ti.func
    def _mould(self, p: ti.math.vec3) -> ti.f32:
        block = _box(p - ti.Vector(self.b_c), ti.Vector(self.b_h))
        cavity = ti.min(self.bunny.SDF(p), self._channels(p))
        d = ti.max(block, -cavity)
        keys = self._keys(p)
        if ti.static(self.part == _DRAG):
            d = ti.max(d, p.y - self.part_y)
            d = ti.min(d, ti.max(keys, -cavity))       # keys stand proud of the parting face
        else:
            d = ti.max(d, self.part_y - p.y)
            d = ti.max(d, -keys)                       # matching sockets
            if ti.static(self.cope_cut):
                d = ti.max(d, p.z - self.cut_z)        # section through the sprue
        return d

    @ti.func
    def SDF(self, p_world: ti.math.vec3) -> ti.f32:
        p = p_world - ti.Vector([self.ox, self.oy, 0.0])
        d = 0.0
        if ti.static(self.part == _LATTICE):
            d = self._lattice(p)
        else:
            d = self._mould(p)
        return d


# ═══════════════════════════════════════════════════════════════════════════
#  Assembly
# ═══════════════════════════════════════════════════════════════════════════

PART_FILES = {_LATTICE: "bunny_lattice.stl", _DRAG: "bunny_mould_drag.stl", _COPE: "bunny_mould_cope.stl"}


def build_objects(cutaway=True, grid_res=128, **params):
    if not os.path.exists(STL_PATH):
        raise FileNotFoundError(f"Mesh file not found: {STL_PATH}")
    # The bunny itself isn't in the scene: the parts evaluate its SDF.
    bunny = MeshObject(mesh_path=STL_PATH, grid_res=grid_res, up_axis='z', place_on_floor=True)
    g = _Design(bunny, **params)
    print(f"[Bunny] parting plane y = {g.part_y:.1f} mm; sprue at (x {g.sprue[1]:.0f}, z {g.sprue[2]:.0f}), "
          f"vents at " + ", ".join(f"(x {v[1]:.0f}, z {v[2]:.0f})" for v in g.vents))
    objects = [
        BunnyPart(_LATTICE, bunny, g, cutaway=cutaway, name="Lattice bunny",
                  info={"role": f"{g.skin:g} mm skin, graded Gyroid core ({g.cell:g} mm cell)"}, **TITANIUM),
        BunnyPart(_DRAG, bunny, g, name="Mould drag",
                  info={"role": "Bottom half, registration keys"}, **SILICONE),
        BunnyPart(_COPE, bunny, g, cutaway=cutaway, name="Mould cope",
                  info={"role": f"Top half lifted {g.lift:g} mm: sprue, pouring cup, ear vents"}, **SILICONE),
    ]
    return objects, g


def build_scene(headless=False, res=(1280, 720), show_controls=True, cutaway=True, **params):
    objects, g = build_objects(cutaway=cutaway, **params)
    x0 = g.lat_x + g.lo[0] - 10.0
    x1 = g.mould_x + g.b_hi[0] + 10.0
    top = g.b_hi[1] - g.b_lo[1] + g.lift + 10.0
    bv = BuildVolume(center=[0.5 * (x0 + x1), 0.5 * top, 0.0], size=[x1 - x0, top, 2.0 * g.b_hi[2] + 20.0])
    w = x1 - x0
    camera = Camera(pos=(0.5 * (x0 + x1) + 0.1 * w, 0.85 * w, 1.3 * w),
                    target=(0.5 * (x0 + x1), 0.42 * top, 0.0))
    return Scene(name="Mesh Lattice & Mould", res=res, camera=camera, build_volume=bv,
                 theme="Classic", show_controls=show_controls, objects=objects,
                 headless=headless, rt_enabled=False)


def export_parts(scene, out_dir="exports", resolution=256):
    """Marching-cubes each part to its own STL. Returns the paths written."""
    os.makedirs(out_dir, exist_ok=True)
    written = []
    for obj in scene.objects:
        for other in scene.objects:
            other.printed = other is obj
        path = os.path.join(out_dir, PART_FILES[obj.part])
        if MarchingCubes.export_sdf_to_stl(scene, path, resolution=resolution, printed_only=True) is not None:
            written.append(path)
    for o in scene.objects:
        o.printed = True
    return written


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--export", action="store_true", help="write each part to STL and exit")
    ap.add_argument("--res", type=int, default=320, help="marching-cubes samples along the longest axis")
    args = ap.parse_args()
    if args.export:
        export_parts(build_scene(headless=True, cutaway=False), resolution=args.res)
    else:
        build_scene().start()
