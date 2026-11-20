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

All parts are `CustomSDF`s (WGSL plus NumPy, no Taichi) that read the
imported bunny's distance as an input (`sdf_inputs`), so there are no grid
bakes or voxel booleans: the skin, lattice and cavity are exact to the import
grid's accuracy.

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

from fluidform.custom_sdf import CustomSDF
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
#  Parts: WGSL (the renderer) and NumPy (everything else), step for step
# ═══════════════════════════════════════════════════════════════════════════

_LATTICE, _DRAG, _COPE = range(3)


def _f(v):
    """A WGSL f32 literal."""
    s = f"{float(v):.9g}"
    return s if any(c in s for c in ".e") else s + ".0"


_WGSL_HELPERS = """
fn PFX_smin(a: f32, c: f32, k: f32) -> f32 {
    let h = max(k - abs(a - c), 0.0) / k;
    return min(a, c) - h * h * k * 0.25;
}
fn PFX_box(q: vec3<f32>, h: vec3<f32>) -> f32 {
    let d = abs(q) - h;
    return length(max(d, vec3<f32>(0.0))) + min(max(d.x, max(d.y, d.z)), 0.0);
}
"""


def _np_smin(a, c, k):
    h = np.maximum(k - np.abs(a - c), 0.0) / k
    return np.minimum(a, c) - h * h * k * 0.25


def _np_box(q, h):
    d = np.abs(q) - np.asarray(h)
    return np.linalg.norm(np.maximum(d, 0.0), axis=1) + np.minimum(d.max(axis=1), 0.0)


class BunnyPart(CustomSDF):
    """One part made from the imported bunny's SDF (its input), selected by `part`."""

    def __init__(self, part, bunny, design, cutaway=True, **kwargs):
        g = design
        ox = g.lat_x if part == _LATTICE else g.mould_x
        # The block's underside sits on the build plate (y = 0); the cope is lifted off it.
        oy = 0.0 if part == _LATTICE else -float(g.b_lo[1]) + (g.lift if part == _COPE else 0.0)
        super().__init__(center=(ox, oy, 0.0), **kwargs)
        self.part = part
        self.bunny = bunny
        self.ox, self.oy = ox, oy
        self.cutaway = 1 if (cutaway and part == _LATTICE) else 0
        self.cope_cut = 1 if (cutaway and part == _COPE) else 0
        self.cut_z = g.sprue[2]
        self.skin = g.skin
        self.k = 2.0 * math.pi / g.cell
        self.powder_holes = g.powder_holes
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
            bmin = (ox + lo[0] - pad, lo[1] - pad, lo[2] - pad)
            bmax = (ox + hi[0] + pad, hi[1] + pad, hi[2] + pad)
        elif part == _DRAG:
            bmin = (ox + g.b_lo[0] - pad, g.b_lo[1] + oy - pad, g.b_lo[2] - pad)
            bmax = (ox + g.b_hi[0] + pad, g.part_y + g.key_r + oy + pad, g.b_hi[2] + pad)
        else:
            bmin = (ox + g.b_lo[0] - pad, g.part_y + oy - pad, g.b_lo[2] - pad)
            bmax = (ox + g.b_hi[0] + pad, g.b_hi[1] + oy + pad, g.b_hi[2] + pad)
        self.bounds_min, self.bounds_max = tuple(map(float, bmin)), tuple(map(float, bmax))
        self.HELPERS, self.WGSL = _WGSL_HELPERS, self._wgsl()

    # -- the CustomSDF interface ------------------------------------------------

    def sdf_inputs(self):
        return (self.bunny,)   # the bunny sits at the origin of each part's frame

    def sdf_bounds(self):
        o = np.array([self.ox, self.oy, 0.0])
        return tuple(np.array(self.bounds_min) - o), tuple(np.array(self.bounds_max) - o)

    def sdf_numpy(self, p, k, bunny):
        return self._lattice(p, bunny) if self.part == _LATTICE else self._mould(p, bunny)

    # -- WGSL ---------------------------------------------------------------------

    def _wgsl(self):
        F = _f
        if self.part == _LATTICE:
            s = [
                "let d = PFX_in0(p);",
                f"let skin = max(d, -(d + {F(self.skin)}));",
                "// Gyroid sheet, wall graded from ~2.6 mm under the skin to ~1 mm deep inside.",
                f"let q = p * {F(self.k)};",
                "let gy = sin(q.x) * cos(q.y) + sin(q.y) * cos(q.z) + sin(q.z) * cos(q.x);",
                f"let tau = 0.35 + 0.25 * exp(min(d + {F(self.skin)}, 0.0) / 10.0);",
                f"let sheet = (abs(gy) - tau) / {F(self.k * 1.6)};",
                f"let core = max(sheet, d + {F(self.skin)} - 0.5);",
                "var solid = PFX_smin(skin, core, 1.2);",
                "// Powder-escape holes up through the base skin.",
            ]
            for hx, hz in self.powder_holes:
                s.append(f"solid = max(solid, -max(length(vec2<f32>(p.x - {F(hx)}, p.z - {F(hz)})) - 3.0, "
                         f"p.y - {F(self.skin + 7.0)}));")
            if self.cutaway:
                s.append("solid = max(solid, min(p.x, p.z));     // remove the +x, +z quarter")
            s.append("return solid * 0.9;      // the Gyroid distance is an estimate")
            return "\n".join("    " + x for x in s)
        # Sprue (with its pouring cup) and vents, from each entry point straight up through the block top.
        s = ["var ch = 1e9;"]
        top = self.b_top
        for i, (cx, cz, y0, r) in enumerate(self.channels):
            s.append(f"{{ let rr = length(vec2<f32>(p.x - {F(cx)}, p.z - {F(cz)}));")
            s.append(f"  var c = max(rr - {F(r)}, max({F(y0 - 2.0)} - p.y, p.y - {F(top + 1.0)}));")
            if i == 0:
                sl = (self.cup_r - r) / self.cup_h
                s.append(f"  let rc = {F(r)} + max(p.y - {F(top - self.cup_h)}, 0.0) * {F(sl)};")
                s.append(f"  c = min(c, max((rr - rc) / {F(math.sqrt(1.0 + sl * sl))}, "
                         f"max({F(top - self.cup_h)} - p.y, p.y - {F(top + 1.0)})));")
            s.append("  ch = min(ch, c); }")
        s += [f"let block = PFX_box(p - vec3<f32>({F(self.b_c[0])}, {F(self.b_c[1])}, {F(self.b_c[2])}), "
              f"vec3<f32>({F(self.b_h[0])}, {F(self.b_h[1])}, {F(self.b_h[2])}));",
              "let cavity = min(PFX_in0(p), ch);",
              "var d = max(block, -cavity);",
              "var keys = 1e9;"]
        for kx, kz in self.keys:
            s.append(f"keys = min(keys, length(p - vec3<f32>({F(kx)}, {F(self.part_y)}, {F(kz)})) - {F(self.key_r)});")
        if self.part == _DRAG:
            s += [f"d = max(d, p.y - {F(self.part_y)});",
                  "d = min(d, max(keys, -cavity));       // keys stand proud of the parting face"]
        else:
            s += [f"d = max(d, {F(self.part_y)} - p.y);",
                  "d = max(d, -keys);                   // matching sockets"]
            if self.cope_cut:
                s.append(f"d = max(d, p.z - {F(self.cut_z)});        // section through the sprue")
        s.append("return d;")
        return "\n".join("    " + x for x in s)

    # -- NumPy (the same steps) -------------------------------------------------

    def _lattice(self, p, bunny):
        d = bunny(p)
        skin = np.maximum(d, -(d + self.skin))
        q = p * self.k
        gy = np.sin(q[:, 0]) * np.cos(q[:, 1]) + np.sin(q[:, 1]) * np.cos(q[:, 2]) + np.sin(q[:, 2]) * np.cos(q[:, 0])
        tau = 0.35 + 0.25 * np.exp(np.minimum(d + self.skin, 0.0) / 10.0)
        sheet = (np.abs(gy) - tau) / (self.k * 1.6)
        core = np.maximum(sheet, d + self.skin - 0.5)
        solid = _np_smin(skin, core, 1.2)
        for hx, hz in self.powder_holes:
            hole = np.maximum(np.hypot(p[:, 0] - hx, p[:, 2] - hz) - 3.0, p[:, 1] - (self.skin + 7.0))
            solid = np.maximum(solid, -hole)
        if self.cutaway:
            solid = np.maximum(solid, np.minimum(p[:, 0], p[:, 2]))
        return solid * 0.9

    def _channels(self, p):
        d = np.full(len(p), 1e9)
        top = self.b_top
        for i, (cx, cz, y0, r) in enumerate(self.channels):
            rr = np.hypot(p[:, 0] - cx, p[:, 2] - cz)
            c = np.maximum(rr - r, np.maximum(y0 - 2.0 - p[:, 1], p[:, 1] - top - 1.0))
            if i == 0:
                sl = (self.cup_r - r) / self.cup_h
                rc = r + np.maximum(p[:, 1] - (top - self.cup_h), 0.0) * sl
                c = np.minimum(c, np.maximum((rr - rc) / math.sqrt(1.0 + sl * sl),
                                             np.maximum(top - self.cup_h - p[:, 1], p[:, 1] - top - 1.0)))
            d = np.minimum(d, c)
        return d

    def _mould(self, p, bunny):
        block = _np_box(p - np.array(self.b_c), self.b_h)
        cavity = np.minimum(bunny(p), self._channels(p))
        d = np.maximum(block, -cavity)
        keys = np.full(len(p), 1e9)
        for kx, kz in self.keys:
            keys = np.minimum(keys, np.linalg.norm(p - np.array([kx, self.part_y, kz]), axis=1) - self.key_r)
        if self.part == _DRAG:
            d = np.maximum(d, p[:, 1] - self.part_y)
            d = np.minimum(d, np.maximum(keys, -cavity))
        else:
            d = np.maximum(d, self.part_y - p[:, 1])
            d = np.maximum(d, -keys)
            if self.cope_cut:
                d = np.maximum(d, p[:, 2] - self.cut_z)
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
