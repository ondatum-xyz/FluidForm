"""
Pipes, Segments, Splines & Sweeps
==================================
A tour of every path-based / hollow-tube primitive and the CSG tricks used
with them:

  Pipe    — hollow cylindrical shell, constant wall thickness
  Sweep   — extrude any primitive along a Catmull-Rom path
  Spline  — variable-radius tube along a smooth path
  Helix   — analytic helical tube (spring / coil)

Layout (3 rows x 3 columns, back to front):

  Row 1 — Basic pipes:   Straight pipe · Tilted pipe (45° around Z)
                         · Pipe with spherical end-cap (smooth union)
  Row 2 — Pipe segments: Half-pipe (Pipe ∩ Box) · Quarter-pipe · Thick
                         quarter-pipe (heavier wall)
  Row 3 — Path-based:    Helix coil · Sweep-branching trunk (two Sweeps
                         joined with smooth union) · Variable-radius hollow
                         Spline (outer Spline − inner Spline)

Typical engineering uses:
  * Pipe + segment clipping for ducts and hydraulic routing
  * Sweep for branching / welded assemblies
  * Spline for organic fairings and variable cross-sections
  * Helix for springs, worm drives, heat-exchanger coils

Run:
    python Examples/Basic/example_pipes.py
"""

import math

import taichi as ti

from fluidform.Primitives import Pipe, Box, Sphere, Helix, Sweep, Spline
from fluidform.SceneRenderer import Scene, BuildVolume
from fluidform.Assets.Library import MaterialsLibrary

mat_lib = MaterialsLibrary()

Y = 6.0   # shared gallery centre height

# ── Row 1 — Basic pipe forms ────────────────────────────────────────────────

# Straight upright pipe
straight = Pipe(
    center=ti.Vector([-30.0, Y, -20.0]),
    height=12.0, radius=4.0, thickness=0.8,
)
straight.material = mat_lib.copper

# Tilted pipe — 45° rotation around +Z (quat: [0, 0, sin(22.5°), cos(22.5°)])
_rot_z45 = ti.Vector([0.0, 0.0, math.sin(math.radians(22.5)), math.cos(math.radians(22.5))])
tilted = Pipe(
    center=ti.Vector([0.0, Y, -20.0]),
    height=12.0, radius=4.0, thickness=0.8,
    orientation=_rot_z45,
)
tilted.material = mat_lib.stainless_steel

# Pipe with spherical end-cap — pipe body smooth-unioned to a dome sphere.
_cap_c = ti.Vector([30.0, Y, -20.0])
_cap_body = Pipe(center=_cap_c, height=10.0, radius=4.0, thickness=0.8)
_cap_dome = Sphere(center=_cap_c + ti.Vector([0.0, 5.0, 0.0]), radius=4.0)
capped = _cap_body.union(_cap_dome, k=1.5)
capped.material = mat_lib.gold

# ── Row 2 — Angular pipe segments (Pipe ∩ Box) ──────────────────────────────

# Half-pipe — keep only the +X half (Pipe ∩ Box offset to +X)
_half_c = ti.Vector([-30.0, Y, 0.0])
_half_pipe = Pipe(center=_half_c, height=12.0, radius=5.0, thickness=1.0)
_half_clip = Box(center=_half_c + ti.Vector([5.0, 0.0, 0.0]),
                 bounds=ti.Vector([5.0, 7.0, 7.0]))
half_pipe = _half_pipe.intersection(_half_clip, k=0.0)
half_pipe.material = mat_lib.copper

# Quarter-pipe — keep +X +Z quadrant
_qp_c = ti.Vector([0.0, Y, 0.0])
_qp_pipe = Pipe(center=_qp_c, height=12.0, radius=5.0, thickness=1.0)
_qp_clip = Box(center=_qp_c + ti.Vector([2.5, 0.0, 2.5]),
               bounds=ti.Vector([2.5, 7.0, 2.5]))
quarter_pipe = _qp_pipe.intersection(_qp_clip, k=0.0)
quarter_pipe.material = mat_lib.gold

# Thick-walled quarter — same sector, heavier wall
_tq_c = ti.Vector([30.0, Y, 0.0])
_tq_pipe = Pipe(center=_tq_c, height=12.0, radius=5.0, thickness=2.5)
_tq_clip = Box(center=_tq_c + ti.Vector([2.5, 0.0, 2.5]),
               bounds=ti.Vector([2.5, 7.0, 2.5]))
thick_quarter = _tq_pipe.intersection(_tq_clip, k=0.0)
thick_quarter.material = mat_lib.platinum

# ── Row 3 — Path-based primitives ───────────────────────────────────────────

# Helix coil (spring)
helix = Helix(
    center=ti.Vector([-30.0, Y, 20.0]),
    radius=3.5, height=12.0, pitch=2.0, thickness=0.5,
)
helix.material = mat_lib.stainless_steel

# Sweep-branching trunk — two Sweep primitives joined with a smooth union
# (creates a fillet weld at the junction). Rotated pipe cross-section so the
# ring plane aligns with the sweep's normal frame.
_rot_x_neg90 = ti.Vector([-0.7071, 0.0, 0.0, 0.7071])
_sw_offset = ti.Vector([0.0, Y - 6.0, 20.0])   # place base of sweep at (0, Y, 20)
_sw_profile = Pipe(height=1.0, radius=1.2, thickness=0.25, orientation=_rot_x_neg90)
_sw_trunk_path = [
    [0.0 + _sw_offset.x, 0.0 + _sw_offset.y, 0.0 + _sw_offset.z],
    [0.0 + _sw_offset.x, 6.0 + _sw_offset.y, 0.0 + _sw_offset.z],
    [-1.5 + _sw_offset.x, 12.0 + _sw_offset.y, 0.0 + _sw_offset.z],
]
_sw_branch_path = [
    [0.0 + _sw_offset.x, 4.5 + _sw_offset.y, 0.0 + _sw_offset.z],
    [2.5 + _sw_offset.x, 8.5 + _sw_offset.y, 1.5 + _sw_offset.z],
    [5.0 + _sw_offset.x, 11.0 + _sw_offset.y, 2.5 + _sw_offset.z],
]
_sw_trunk  = Sweep(path_points=_sw_trunk_path,  primitive=_sw_profile,
                   closed=False, grid_res=96)
_sw_branch = Sweep(path_points=_sw_branch_path, primitive=_sw_profile,
                   closed=False, grid_res=96)
branching = _sw_trunk.union(_sw_branch, k=1.2)
branching.material = mat_lib.gold

# Variable-radius hollow spline — outer Spline − inner Spline (constant wall).
# Wobbly single-turn helix, scaled down so the pipe fits its gallery slot.
_sp_offset = ti.Vector([30.0, Y - 6.0, 20.0])
_sp_path = []
_sp_r_outer = []
_sp_r_inner = []
for i in range(80):
    t = i / 79.0
    angle = t * 2.0 * math.pi          # one full turn
    ring_r = 3.0 + 0.8 * math.cos(angle * 2.0)
    _sp_path.append([
        _sp_offset.x + ring_r * math.cos(angle),
        _sp_offset.y + t * 12.0,
        _sp_offset.z + ring_r * math.sin(angle),
    ])
    r_out = 1.1 + 0.5 * math.sin(angle * 3.0)
    _sp_r_outer.append(r_out)
    _sp_r_inner.append(r_out - 0.25)   # constant wall
_spline_outer = Spline(points=_sp_path, radii=_sp_r_outer)
_spline_inner = Spline(points=_sp_path, radii=_sp_r_inner)
hollow_spline = _spline_outer.subtraction(_spline_inner, k=0.0)
hollow_spline.material = mat_lib.blue_glass

# ── Scene ───────────────────────────────────────────────────────────────────
bv = BuildVolume(center=[0.0, 15.0, 0.0], size=[100.0, 60.0, 70.0])

objects = [
    straight, tilted, capped,
    half_pipe, quarter_pipe, thick_quarter,
    helix, branching, hollow_spline,
]

renderer = Scene(
    name="Pipes, Segments, Splines & Sweeps",
    res=(1280, 720),
    build_volume=bv,
    show_controls=True,
    objects=objects,
    theme="Classic",
)

is_compiled = False
while renderer.window.running:
    if not is_compiled:
        renderer.precompile()
        is_compiled = True
    else:
        renderer.camera.update(renderer.window, renderer.handle_input)
        renderer.render()
        renderer.show()
