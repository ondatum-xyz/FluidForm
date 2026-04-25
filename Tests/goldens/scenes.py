"""
tests/goldens/scenes.py
=======================
Scene registry for the golden-image regression harness.

Each entry is a SceneSpec with a zero-arg `build` callable that returns
(list_of_objects, background_rgb). Kept small & deterministic:

* Analytic primitives   — one per type_id in the dispatch catalog
* Infills               — one per TPMS/lattice type
* CSG                   — hard union, smooth union, subtract+intersect
* Modifiers             — surface_roughen, tile (domain repetition)
* Non-bakeable          — MeshObject (STL), FluidSystem (single frame)
* Composite             — mixed object scene, multiple materials

Scene callables must be idempotent and side-effect-free at module import
time (they're called by the test driver, not here).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import List, Tuple

from .harness import SceneSpec, Vec3

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _mat(color=(0.8, 0.8, 0.8), alpha=1.0, metallic=0.0,
         roughness=0.5, emissivity=0.0) -> dict:
    return dict(
        color=tuple(color),
        alpha=alpha,
        metallic=metallic,
        roughness=roughness,
        ior=1.5,
        diffusivity=1.0,
        emissivity=emissivity,
        radiance=(1.0, 1.0, 1.0),
    )


_BG: Vec3 = (0.05, 0.05, 0.05)


# ── Scene builders ────────────────────────────────────────────────────────────
# Each builder is a closure-free function so pytest parametrization can pickle
# the spec when running under xdist / forked workers.

def _sphere() -> Tuple[list, Vec3]:
    from fluidform.Primitives import Sphere
    return [Sphere(radius=4.0, center=[0, 0, 0], **_mat())], _BG


def _box() -> Tuple[list, Vec3]:
    from fluidform.Primitives import Box
    return [Box(center=[0, 0, 0], bounds=[3, 3, 3], **_mat())], _BG


def _cylinder() -> Tuple[list, Vec3]:
    from fluidform.Primitives import Cylinder
    return [Cylinder(radius=3.0, height=6.0, center=[0, 0, 0], **_mat())], _BG


def _torus() -> Tuple[list, Vec3]:
    from fluidform.Primitives import Torus
    return [Torus(center=[0, 0, 0], tx=4.0, ty=1.0, **_mat())], _BG


def _capsule() -> Tuple[list, Vec3]:
    from fluidform.Primitives import Capsule
    return [Capsule(height=6.0, radius=2.0, center=[0, 0, 0], **_mat())], _BG


def _cone() -> Tuple[list, Vec3]:
    from fluidform.Primitives import Cone
    return [Cone(radius_1=3.0, radius_2=0.0, height=6.0, center=[0, 0, 0], **_mat())], _BG


def _pipe() -> Tuple[list, Vec3]:
    from fluidform.Primitives import Pipe
    return [Pipe(height=6.0, radius=3.0, thickness=0.5, center=[0, 0, 0], **_mat())], _BG


def _pyramid() -> Tuple[list, Vec3]:
    from fluidform.Primitives import Pyramid
    return [Pyramid(height=5.0, base_size=5.0, center=[0, -2, 0], **_mat())], _BG


def _helix() -> Tuple[list, Vec3]:
    from fluidform.Primitives import Helix
    return [Helix(radius=3.0, height=6.0, pitch=2.0, thickness=0.5,
                  center=[0, 0, 0], **_mat())], _BG


def _rounded_box() -> Tuple[list, Vec3]:
    from fluidform.Primitives import RoundedBox
    return [RoundedBox(center=[0, 0, 0], bounds=[3, 3, 3], radius=0.6, **_mat())], _BG


def _ellipsoid() -> Tuple[list, Vec3]:
    from fluidform.Primitives import Ellipsoid
    return [Ellipsoid(center=[0, 0, 0], radii=[4, 2, 3], **_mat())], _BG


def _hex_prism() -> Tuple[list, Vec3]:
    from fluidform.Primitives import HexPrism
    return [HexPrism(center=[0, 0, 0], radius=3.0, height=5.0, **_mat())], _BG


def _octahedron() -> Tuple[list, Vec3]:
    from fluidform.Primitives import Octahedron
    return [Octahedron(center=[0, 0, 0], size=4.0, **_mat())], _BG


def _rounded_cylinder() -> Tuple[list, Vec3]:
    from fluidform.Primitives import RoundedCylinder
    return [RoundedCylinder(center=[0, 0, 0], radius=3.0, rounding=0.5,
                            height=6.0, **_mat())], _BG


def _link() -> Tuple[list, Vec3]:
    from fluidform.Primitives import Link
    return [Link(center=[0, 0, 0], length=2.0, ring_radius=3.0,
                 tube_radius=0.8, **_mat())], _BG


def _triangular_prism() -> Tuple[list, Vec3]:
    from fluidform.Primitives import TriangularPrism
    return [TriangularPrism(center=[0, 0, 0], base_radius=3.0, height=5.0, **_mat())], _BG


def _cut_sphere() -> Tuple[list, Vec3]:
    from fluidform.Primitives import CutSphere
    return [CutSphere(center=[0, 0, 0], radius=4.0, cut_height=1.5, **_mat())], _BG


def _cut_hollow_sphere() -> Tuple[list, Vec3]:
    from fluidform.Primitives import CutHollowSphere
    return [CutHollowSphere(center=[0, 0, 0], radius=4.0, cut_height=1.5,
                            thickness=0.3, **_mat())], _BG


def _solid_angle() -> Tuple[list, Vec3]:
    from fluidform.Primitives import SolidAngle
    return [SolidAngle(center=[0, 0, 0], radius=4.0, half_angle=1.0, **_mat())], _BG


# ── Infills ───────────────────────────────────────────────────────────────────
# Each infill is clipped to a bounding box via intersection so the ray marcher
# has a finite surface to hit. The intersection also tests CSG for free.

def _bounded(infill, box_bounds: Vec3 = (4, 4, 4)):
    from fluidform.Primitives import Box
    bounds = Box(center=[0, 0, 0], bounds=list(box_bounds), **_mat())
    return bounds.intersection(infill)


def _gyroid() -> Tuple[list, Vec3]:
    from fluidform.Infills import Gyroid
    g = Gyroid(period=3.0, thickness=0.3, center=[0, 0, 0])
    return [_bounded(g)], _BG


def _schwarz_p() -> Tuple[list, Vec3]:
    from fluidform.Infills import SchwarzP
    s = SchwarzP(period=3.0, thickness=0.3, center=[0, 0, 0])
    return [_bounded(s)], _BG


def _schwarz_d() -> Tuple[list, Vec3]:
    from fluidform.Infills import SchwarzD
    s = SchwarzD(period=3.0, thickness=0.3, center=[0, 0, 0])
    return [_bounded(s)], _BG


def _grid_lattice() -> Tuple[list, Vec3]:
    from fluidform.Infills import GridLattice
    g = GridLattice(period=3.0, thickness=0.3, center=[0, 0, 0])
    return [_bounded(g)], _BG


def _lidinoid() -> Tuple[list, Vec3]:
    from fluidform.Infills import Lidinoid
    lid = Lidinoid(period=3.0, thickness=0.3, center=[0, 0, 0])
    return [_bounded(lid)], _BG


def _neovius() -> Tuple[list, Vec3]:
    from fluidform.Infills import Neovius
    n = Neovius(period=3.0, thickness=0.3, center=[0, 0, 0])
    return [_bounded(n)], _BG


# ── CSG ───────────────────────────────────────────────────────────────────────

def _csg_hard_union() -> Tuple[list, Vec3]:
    from fluidform.Primitives import Sphere, Box
    sph = Sphere(radius=3.0, center=[-2, 0, 0], **_mat())
    bx  = Box(center=[2, 0, 0], bounds=[2.5, 2.5, 2.5], **_mat())
    return [sph.union(bx, k=0.0)], _BG


def _csg_smooth_union() -> Tuple[list, Vec3]:
    from fluidform.Primitives import Sphere, Box
    sph = Sphere(radius=3.0, center=[-2, 0, 0], **_mat())
    bx  = Box(center=[2, 0, 0], bounds=[2.5, 2.5, 2.5], **_mat())
    return [sph.union(bx, k=1.0)], _BG


def _csg_subtract_intersect() -> Tuple[list, Vec3]:
    from fluidform.Primitives import Sphere, Box, Cylinder
    bx  = Box(center=[0, 0, 0], bounds=[3, 3, 3], **_mat())
    sph = Sphere(radius=2.0, center=[0, 0, 0], **_mat())
    cyl = Cylinder(radius=2.2, height=8.0, center=[0, 0, 0], **_mat())
    return [bx.subtraction(sph).intersection(cyl)], _BG


# ── Modifiers ─────────────────────────────────────────────────────────────────

def _mod_surface_roughen() -> Tuple[list, Vec3]:
    from fluidform.Primitives import Sphere
    sph = Sphere(radius=4.0, center=[0, 0, 0], **_mat())
    sph.surface_roughen(scale=2.0, magnitude=0.2, octaves=4)
    return [sph], _BG


def _mod_tile() -> Tuple[list, Vec3]:
    from fluidform.Primitives import Sphere, Box
    sph = Sphere(radius=0.8, center=[0, 0, 0], **_mat())
    sph.tile(period_x=3.0, period_y=3.0, period_z=3.0,
             count_x=3, count_y=3, count_z=3)
    # Clip to a box so the test is bounded even if tile bounds drift.
    bounds = Box(center=[0, 0, 0], bounds=[5, 5, 5], **_mat())
    return [bounds.intersection(sph)], _BG


# ── Non-bakeable ──────────────────────────────────────────────────────────────

def _mesh_bunny() -> Tuple[list, Vec3]:
    from fluidform.MeshObject import MeshObject
    path = _REPO_ROOT / "Examples" / "Models" / "Stanford_Bunny_sample.stl"
    bunny = MeshObject(str(path), grid_res=48, **_mat(color=(0.8, 0.4, 0.2)))
    return [bunny], _BG


def _fluid_cube() -> Tuple[list, Vec3]:
    import taichi as ti
    from fluidform.FluidSystem import FluidSystem
    fluid = FluidSystem(max_particles=2000, radius=0.3)
    fluid.spawn_cube(count=1500, center=ti.Vector([0.0, 0.0, 0.0]), size=6.0)
    return [fluid], _BG


def _composite() -> Tuple[list, Vec3]:
    from fluidform.Primitives import Sphere, Box, Cylinder
    a = Sphere(radius=2.5, center=[-5, 0, 0],
               **_mat(color=(0.9, 0.2, 0.2), roughness=0.3))
    b = Box(center=[0, 0, 0], bounds=[2, 2, 2],
            **_mat(color=(0.2, 0.7, 0.2), metallic=0.6, roughness=0.2))
    c = Cylinder(radius=1.5, height=5.0, center=[5, 0, 0],
                 **_mat(color=(0.2, 0.2, 0.9), roughness=0.6))
    return [a, b, c], _BG


# ── Registry ──────────────────────────────────────────────────────────────────
# Order matters only insofar as listing: keep primitives first, then infills,
# then CSG, modifiers, non-bakeable, composite. That grouping also drives
# which phases read them (Phase 2 = first two primitives; Phase 7 = infills).

# Mesh and fluid scenes get looser tolerances: voxelisation + particle
# rendering has slightly more numerical noise than analytic SDFs.
_TOL_FLUID_MAE = 0.015
_TOL_FLUID_MAX = 0.15
_TOL_MESH_MAE  = 0.010
_TOL_MESH_MAX  = 0.10


SCENES: List[SceneSpec] = [
    # Analytic primitives
    SceneSpec("sphere",            _sphere),
    SceneSpec("box",               _box),
    SceneSpec("cylinder",          _cylinder),
    SceneSpec("torus",             _torus),
    SceneSpec("capsule",           _capsule),
    SceneSpec("cone",              _cone),
    SceneSpec("pipe",              _pipe),
    SceneSpec("pyramid",           _pyramid),
    SceneSpec("helix",             _helix),
    SceneSpec("rounded_box",       _rounded_box),
    SceneSpec("ellipsoid",         _ellipsoid),
    SceneSpec("hex_prism",         _hex_prism),
    SceneSpec("octahedron",        _octahedron),
    SceneSpec("rounded_cylinder",  _rounded_cylinder),
    SceneSpec("link",              _link),
    SceneSpec("triangular_prism",  _triangular_prism),
    SceneSpec("cut_sphere",        _cut_sphere),
    SceneSpec("cut_hollow_sphere", _cut_hollow_sphere),
    SceneSpec("solid_angle",       _solid_angle),

    # Infills (all clipped to a box — also doubles as CSG intersection test)
    SceneSpec("infill_gyroid",        _gyroid),
    SceneSpec("infill_schwarz_p",     _schwarz_p),
    SceneSpec("infill_schwarz_d",     _schwarz_d),
    SceneSpec("infill_grid_lattice",  _grid_lattice),
    SceneSpec("infill_lidinoid",      _lidinoid),
    SceneSpec("infill_neovius",       _neovius),

    # CSG
    SceneSpec("csg_hard_union",         _csg_hard_union),
    SceneSpec("csg_smooth_union",       _csg_smooth_union),
    SceneSpec("csg_subtract_intersect", _csg_subtract_intersect),

    # Modifiers
    SceneSpec("mod_surface_roughen", _mod_surface_roughen),
    SceneSpec("mod_tile",            _mod_tile),

    # Non-bakeable
    SceneSpec("mesh_bunny", _mesh_bunny,
              cam_pos=(0.0, 0.0, -2.5),
              tol_mae=_TOL_MESH_MAE,  tol_max=_TOL_MESH_MAX),
    SceneSpec("fluid_cube", _fluid_cube,
              cam_pos=(0.0, 0.0, -20.0),
              tol_mae=_TOL_FLUID_MAE, tol_max=_TOL_FLUID_MAX),

    # Composite
    SceneSpec("composite_three", _composite,
              cam_pos=(0.0, 0.0, -25.0)),
]
