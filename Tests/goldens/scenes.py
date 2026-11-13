"""
tests/goldens/scenes.py
=======================
Scene registry for the golden-image regression harness.

Each entry is a SceneSpec with a zero-arg `build` callable that returns
(list_of_objects, background_rgb). Kept small & deterministic:

* Analytic primitives   — one per type_id in the dispatch catalog, and the
                          Thread fitting (external, and a tapped boss cut away)
* Infills               — one per TPMS/lattice type
* CSG                   — hard union, smooth union, subtract+intersect
* Modifiers             — surface_roughen, tile (domain repetition)
* Non-bakeable          — MeshObject (STL), FluidSystem (single frame)
* Composite             — mixed object scene, multiple materials
* Warps                 — twist & shear (SDF IR step guard, shear bounds)
* Baked grid            — grid edits (offset, shell, fillet, booleans) and the
                          sdf_cache, as the WGSL renderer draws them too
                          (Docs/plans/baked_grid_wgsl.md)

Scene callables must be idempotent and side-effect-free at module import
time (they're called by the test driver, not here).
"""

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
    from fluidform.primitives import Sphere
    return [Sphere(radius=4.0, center=[0, 0, 0], **_mat())], _BG


def _box() -> Tuple[list, Vec3]:
    from fluidform.primitives import Box
    return [Box(center=[0, 0, 0], bounds=[3, 3, 3], **_mat())], _BG


def _cylinder() -> Tuple[list, Vec3]:
    from fluidform.primitives import Cylinder
    return [Cylinder(radius=3.0, height=6.0, center=[0, 0, 0], **_mat())], _BG


def _torus() -> Tuple[list, Vec3]:
    from fluidform.primitives import Torus
    return [Torus(center=[0, 0, 0], tx=4.0, ty=1.0, **_mat())], _BG


def _capsule() -> Tuple[list, Vec3]:
    from fluidform.primitives import Capsule
    return [Capsule(height=6.0, radius=2.0, center=[0, 0, 0], **_mat())], _BG


def _cone() -> Tuple[list, Vec3]:
    from fluidform.primitives import Cone
    return [Cone(radius_1=3.0, radius_2=0.0, height=6.0, center=[0, 0, 0], **_mat())], _BG


def _pipe() -> Tuple[list, Vec3]:
    from fluidform.primitives import Pipe
    return [Pipe(height=6.0, radius=3.0, thickness=0.5, center=[0, 0, 0], **_mat())], _BG


def _pyramid() -> Tuple[list, Vec3]:
    from fluidform.primitives import Pyramid
    return [Pyramid(height=5.0, base_size=5.0, center=[0, -2, 0], **_mat())], _BG


def _helix() -> Tuple[list, Vec3]:
    from fluidform.primitives import Helix
    return [Helix(radius=3.0, height=6.0, pitch=2.0, thickness=0.5,
                  center=[0, 0, 0], **_mat())], _BG


def _thread_external() -> Tuple[list, Vec3]:
    from fluidform.primitives import Thread
    return [Thread("M8", length=9.0, center=[0, 0, 0], **_mat())], _BG


def _thread_internal() -> Tuple[list, Vec3]:
    """A tapped boss cut away on the camera side, so the thread inside shows.

    An internal Thread's field is solid *outside* the bore (a nut of unbounded radius
    and finite length), so the boss is intersected with it; subtracting it would keep
    only the plug."""
    from fluidform.primitives import Box, Cylinder, Thread
    boss = Cylinder(radius=6.0, height=9.0, center=[0, 0, 0], **_mat())
    tap = Thread("M8", length=11.0, external=False, center=[0, 0, 0])
    cut = Box(center=[0, 0, -4.0], bounds=[8, 8, 4.0])
    boss.intersection(tap, k=0).subtraction(cut, k=0)
    return [boss], _BG


def _rounded_box() -> Tuple[list, Vec3]:
    from fluidform.primitives import RoundedBox
    return [RoundedBox(center=[0, 0, 0], bounds=[3, 3, 3], radius=0.6, **_mat())], _BG


def _ellipsoid() -> Tuple[list, Vec3]:
    from fluidform.primitives import Ellipsoid
    return [Ellipsoid(center=[0, 0, 0], radii=[4, 2, 3], **_mat())], _BG


def _hex_prism() -> Tuple[list, Vec3]:
    from fluidform.primitives import HexPrism
    return [HexPrism(center=[0, 0, 0], radius=3.0, height=5.0, **_mat())], _BG


def _octahedron() -> Tuple[list, Vec3]:
    from fluidform.primitives import Octahedron
    return [Octahedron(center=[0, 0, 0], size=4.0, **_mat())], _BG


def _rounded_cylinder() -> Tuple[list, Vec3]:
    from fluidform.primitives import RoundedCylinder
    return [RoundedCylinder(center=[0, 0, 0], radius=3.0, rounding=0.5,
                            height=6.0, **_mat())], _BG


def _link() -> Tuple[list, Vec3]:
    from fluidform.primitives import Link
    return [Link(center=[0, 0, 0], length=2.0, ring_radius=3.0,
                 tube_radius=0.8, **_mat())], _BG


def _triangular_prism() -> Tuple[list, Vec3]:
    from fluidform.primitives import TriangularPrism
    return [TriangularPrism(center=[0, 0, 0], base_radius=3.0, height=5.0, **_mat())], _BG


def _cut_sphere() -> Tuple[list, Vec3]:
    from fluidform.primitives import CutSphere
    return [CutSphere(center=[0, 0, 0], radius=4.0, cut_height=1.5, **_mat())], _BG


def _cut_hollow_sphere() -> Tuple[list, Vec3]:
    from fluidform.primitives import CutHollowSphere
    return [CutHollowSphere(center=[0, 0, 0], radius=4.0, cut_height=1.5,
                            thickness=0.3, **_mat())], _BG


def _solid_angle() -> Tuple[list, Vec3]:
    from fluidform.primitives import SolidAngle
    return [SolidAngle(center=[0, 0, 0], radius=4.0, half_angle=1.0, **_mat())], _BG


# ── Infills ───────────────────────────────────────────────────────────────────
# Each infill is clipped to a bounding box via intersection so the ray marcher
# has a finite surface to hit. The intersection also tests CSG for free.

def _bounded(infill, box_bounds: Vec3 = (4, 4, 4)):
    from fluidform.primitives import Box
    bounds = Box(center=[0, 0, 0], bounds=list(box_bounds), **_mat())
    return bounds.intersection(infill)


def _gyroid() -> Tuple[list, Vec3]:
    from fluidform.infills import Gyroid
    g = Gyroid(period=3.0, thickness=0.3, center=[0, 0, 0])
    return [_bounded(g)], _BG


def _schwarz_p() -> Tuple[list, Vec3]:
    from fluidform.infills import SchwarzP
    s = SchwarzP(period=3.0, thickness=0.3, center=[0, 0, 0])
    return [_bounded(s)], _BG


def _schwarz_d() -> Tuple[list, Vec3]:
    from fluidform.infills import SchwarzD
    s = SchwarzD(period=3.0, thickness=0.3, center=[0, 0, 0])
    return [_bounded(s)], _BG


def _grid_lattice() -> Tuple[list, Vec3]:
    from fluidform.infills import GridLattice
    g = GridLattice(period=3.0, thickness=0.3, center=[0, 0, 0])
    return [_bounded(g)], _BG


def _lidinoid() -> Tuple[list, Vec3]:
    from fluidform.infills import Lidinoid
    lid = Lidinoid(period=3.0, thickness=0.3, center=[0, 0, 0])
    return [_bounded(lid)], _BG


def _neovius() -> Tuple[list, Vec3]:
    from fluidform.infills import Neovius
    n = Neovius(period=3.0, thickness=0.3, center=[0, 0, 0])
    return [_bounded(n)], _BG


# ── CSG ───────────────────────────────────────────────────────────────────────

def _csg_hard_union() -> Tuple[list, Vec3]:
    from fluidform.primitives import Sphere, Box
    sph = Sphere(radius=3.0, center=[-2, 0, 0], **_mat())
    bx  = Box(center=[2, 0, 0], bounds=[2.5, 2.5, 2.5], **_mat())
    return [sph.union(bx, k=0.0)], _BG


def _csg_smooth_union() -> Tuple[list, Vec3]:
    from fluidform.primitives import Sphere, Box
    sph = Sphere(radius=3.0, center=[-2, 0, 0], **_mat())
    bx  = Box(center=[2, 0, 0], bounds=[2.5, 2.5, 2.5], **_mat())
    return [sph.union(bx, k=1.0)], _BG


def _csg_subtract_intersect() -> Tuple[list, Vec3]:
    from fluidform.primitives import Sphere, Box, Cylinder
    bx  = Box(center=[0, 0, 0], bounds=[3, 3, 3], **_mat())
    sph = Sphere(radius=1.4, center=[0, 0.8, -2.2], **_mat())
    cyl = Cylinder(radius=2.2, height=8.0, center=[0, 0, 0], **_mat())
    # (box - sphere), smooth-intersected with the cylinder: two chained ops, one
    # IR tree (the sphere leaves a dimple in the cylinder's face toward the camera).
    bx.subtraction(sph).intersection(cyl, k=0.1)
    return [bx], _BG


# ── Modifiers ─────────────────────────────────────────────────────────────────

def _mod_surface_roughen() -> Tuple[list, Vec3]:
    from fluidform.primitives import Sphere
    sph = Sphere(radius=4.0, center=[0, 0, 0], **_mat())
    sph.surface_roughen(scale=2.0, magnitude=0.2, octaves=4)
    return [sph], _BG


def _mod_tile() -> Tuple[list, Vec3]:
    from fluidform.primitives import Sphere, Box
    sph = Sphere(radius=0.8, center=[0, 0, 0], **_mat())
    sph.tile(period_x=3.0, period_y=3.0, period_z=3.0,
             count_x=3, count_y=3, count_z=3)
    # Clip to a box so the test is bounded even if tile bounds drift.
    bounds = Box(center=[0, 0, 0], bounds=[5, 5, 5], **_mat())
    return [bounds.intersection(sph)], _BG


def _warp_twist_shear() -> Tuple[list, Vec3]:
    """The SDF IR step guard (Docs/SDF_IR.md, phase 3). A twist or shear
    stretches space, so its field overestimates distance; the ribbons are
    thin enough that an unguarded march tunnels through them (holes), which
    this golden catches. The sheared block sits off the origin: shear bounds
    once ignored the pivot and clipped such a block to a fragment."""
    from fluidform.primitives import Box
    objs = [Box(center=[0, y, 0], bounds=[6.0, 0.06, 2.4],
                **_mat(color=(0.85, 0.55, 0.2), roughness=0.4)).apply_twist(0.6, axis=0)
            for y in (2.2, 3.4, 4.6)]
    objs.append(Box(center=[-4, -3.5, 0], bounds=[1.0, 2.5, 1.0],
                    **_mat(color=(0.2, 0.5, 0.85))).apply_twist(0.35, axis=1))
    objs.append(Box(center=[3, -3.5, 0], bounds=[2.0, 2.0, 2.0],
                    **_mat(color=(0.3, 0.75, 0.35))).apply_shear(k_xy=0.4))
    return objs, _BG


# ── Non-bakeable ──────────────────────────────────────────────────────────────

def _mesh_bunny() -> Tuple[list, Vec3]:
    from fluidform.mesh_object import MeshObject
    path = _REPO_ROOT / "Examples" / "Models" / "Stanford_Bunny_sample.stl"
    bunny = MeshObject(str(path), grid_res=48, **_mat(color=(0.8, 0.4, 0.2)))
    return [bunny], _BG


def _fluid_cube() -> Tuple[list, Vec3]:
    import numpy as np
    from fluidform.fluid_system import FluidSystem
    fluid = FluidSystem(max_particles=2000, radius=0.3)
    count = 1500
    # Placed via a seeded numpy RNG rather than FluidSystem.spawn_cube()'s
    # ti.random() kernel: Taichi's RNG isn't seeded reproducibly across
    # process runs, so particle positions (and thus the render) differed
    # golden-to-golden even with no code change, exceeding pixel tolerance.
    offsets = (np.random.default_rng(0).random((count, 3)) - 0.5) * 6.0
    # set_particles also fills the Taichi copy and its spatial hash grid,
    # which FluidSystem.SDF's metaball lookup reads.
    fluid.set_particles(offsets)
    return [fluid], _BG


def _composite() -> Tuple[list, Vec3]:
    from fluidform.primitives import Sphere, Box, Cylinder
    a = Sphere(radius=2.5, center=[-5, 0, 0],
               **_mat(color=(0.9, 0.2, 0.2), roughness=0.3))
    b = Box(center=[0, 0, 0], bounds=[2, 2, 2],
            **_mat(color=(0.2, 0.7, 0.2), metallic=0.6, roughness=0.2))
    c = Cylinder(radius=1.5, height=5.0, center=[5, 0, 0],
                 **_mat(color=(0.2, 0.2, 0.9), roughness=0.6))
    return [a, b, c], _BG


# ── Baked grid ────────────────────────────────────────────────────────────────
# Grid scenes: a build plus an `edit` on the Scene (SceneSpec.edit). A boolean's
# other operand is a Scene of its own, built inside the edit.

def _other(*objs):
    from fluidform.scene_renderer import Scene
    sc = Scene(name="golden_operand", res=(16, 16), objects=list(objs), headless=True)
    sc.sync_objects_to_gpu()
    return sc


def _grid_box() -> Tuple[list, Vec3]:
    from fluidform.primitives import Box
    return [Box(center=[0, 0, 0], bounds=[3.0, 1.6, 2.2], **_mat(color=(0.85, 0.6, 0.3)))], _BG


def _offset_box(sc):
    sc.offset(1.0)


def _grid_sphere() -> Tuple[list, Vec3]:
    from fluidform.primitives import Sphere
    return [Sphere(radius=4.0, center=[0, 0, 0], **_mat(color=(0.5, 0.75, 0.85)))], _BG


def _shell_cut(sc):
    """A shell looks solid from outside: cut a corner off to show the wall."""
    from fluidform.primitives import Box
    sc.shell(0.6)
    sc.bool_subtract(_other(Box(center=[3.0, 3.0, -3.0], bounds=[3.0, 3.0, 3.0])))


def _grid_plate() -> Tuple[list, Vec3]:
    from fluidform.primitives import Box, Cylinder
    plate = Box(center=[0, -1.0, 0], bounds=[5.0, 0.6, 3.5], **_mat(color=(0.7, 0.7, 0.75)))
    boss = Cylinder(radius=1.5, height=3.0, center=[0, 1.0, 0], **_mat(color=(0.7, 0.7, 0.75)))
    return [plate, boss], _BG


def _fillet_plate(sc):
    sc.fillet(0.6)


def _grid_two_material() -> Tuple[list, Vec3]:
    from fluidform.primitives import Box, Sphere
    box = Box(center=[-2.0, 0, 0], bounds=[2.5, 2.5, 2.5], **_mat(color=(0.85, 0.2, 0.15)))
    ball = Sphere(radius=2.0, center=[3.5, 0, 0], **_mat(color=(0.15, 0.3, 0.85)))
    return [box, ball], _BG


def _bite_box(sc):
    """The bite's surface lies inside the red box: it must stay red."""
    from fluidform.primitives import Sphere
    sc.bool_subtract(_other(Sphere(radius=2.2, center=[-0.5, 1.5, -2.0])))


def _icosphere_stl() -> str:
    """A small mesh written on the fly (no file in the repo to go missing)."""
    import tempfile
    import trimesh
    path = Path(tempfile.gettempdir()) / "fluidform_golden_icosphere.stl"
    if not path.exists():
        mesh = trimesh.creation.icosphere(subdivisions=3, radius=2.0)
        mesh.apply_translation([4.0, 0.0, 0.0])
        mesh.export(str(path))
    return str(path)


def _grid_with_mesh() -> Tuple[list, Vec3]:
    """A mesh is not bakeable, so the scene has Taichi's analytic layer: the
    march takes min(grid, every object), so the objects as built override the
    grid's shrinking offset and the scene renders unedited
    (Docs/plans/baked_grid_wgsl.md, risk 2, reproduced)."""
    from fluidform.mesh_object import MeshObject
    from fluidform.primitives import Box
    box = Box(center=[-2.0, 0, 0], bounds=[2.0, 2.0, 2.0], **_mat(color=(0.3, 0.7, 0.35)))
    mesh = MeshObject(_icosphere_stl(), grid_res=48, **_mat(color=(0.8, 0.4, 0.2)))
    return [box, mesh], _BG


def _offset_with_mesh(sc):
    sc.offset(-0.6)


# ── Registry ──────────────────────────────────────────────────────────────────
# Order matters only insofar as listing: keep primitives first, then infills,
# then CSG, modifiers, non-bakeable, composite. That grouping also drives
# which phases read them (Phase 2 = first two primitives; Phase 7 = infills).

# Mesh and fluid scenes get looser tolerances: voxelisation + particle
# rendering has slightly more numerical noise than analytic SDFs.
#
# The WGSL goldens (0.2.0) are seeded per render, so nothing below is
# order-sensitive any more; the history is kept for the Taichi renderer.
#
# mesh_bunny was order_sensitive=True under Taichi (root-caused, not just widened):
# ti.init(random_seed=0) fixes the RNG *seed*, not the runtime *stream
# position* -- every ti.random() draw in every earlier scene's RT sampling
# (jitter, Russian roulette, Fresnel) this session advances one shared
# global stream, so mesh_bunny's own per-pixel jitter depends on exactly
# how many scenes rendered before it. Confirmed by direct repro: a single
# unrelated prelude scene before mesh_bunny in the same session was enough
# to blow max_abs from 0.153 to 0.286 (tol 0.20) -- matching the magnitude
# of the real full-suite failure this test previously had (MAE 0.0088, max
# 0.306). box/infill_gyroid/csg_subtract_intersect were confirmed to have
# the identical dependency (their goldens fail in isolation too), so this
# is inherent to the shared-session design, not unique to mesh_bunny.
#
# The fix isn't chasing the RNG itself -- it's a generation-methodology bug.
# mesh_bunny.png had been regenerated via an isolated `-k mesh_bunny` run
# (zero prior draws), while every other golden -- including the two other
# scenes just named -- was captured as part of a full, unfiltered suite run
# (see the "Verified stable across three independent full-suite runs" note
# in the commit that first generated these PNGs). That made mesh_bunny.png
# the one inconsistent asset: correct in isolation, wrong in the suite it
# actually ships as part of. Regenerating it via the full suite (not `-k`)
# fixed it with no code change to the renderer or harness. See test_golden's
# --regen-goldens branch for the guard that stops this from recurring.
#
# fluid_cube's particle *positions* are seeded deterministically (see
# _fluid_cube below), but a handful of silhouette-edge pixels still flip
# between runs (max diff up to ~0.87 with MAE staying under ~0.015). Root
# cause: SpatialHash.build() (fluidform/spatial_hash.py) assigns each
# particle's slot within a cell via `ti.atomic_add(cell_offsets[...], 1)`,
# so particle_ids order within a cell depends on GPU thread-scheduling
# order and isn't reproducible run-to-run. FluidSystem.SDF's smooth_union
# over a cell's particles is then order-dependent under floating-point
# non-associativity, which only matters within ~1e-4 of a metaball
# boundary -- enough to occasionally flip which side of the surface a
# silhouette pixel lands on. tol_max is widened to cover this rather than
# make SpatialHash deterministic (a bigger change, out of scope here).
_TOL_FLUID_MAE = 0.015
_TOL_FLUID_MAX = 0.90
_TOL_MESH_MAE  = 0.030
_TOL_MESH_MAX  = 0.20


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
    SceneSpec("thread_external",   _thread_external),
    SceneSpec("thread_internal",   _thread_internal),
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
    # Framed on the bunny's own centre, not the origin. The mesh sits at
    # x -23..84, y -42..46, z 5..113 -- centre ~(30, 2, 59) -- so the previous
    # cam_pos=(0,0,-2.5) / target=(0,0,0) put the camera 2.5 units off a
    # 108-unit model and filled the frame with one flat surface patch. That
    # made the reference image unreadable by a human: under issue #86 the
    # bunny's surface was perforated with holes, and the close-up looked
    # like a flat orange field both before and after the fix. The old
    # framing still *detected* #86 (MAE 0.066 vs tol 0.030 -- it was the one
    # failure in the suite); what it could not do was let anyone eyeball a
    # failure and judge whether the new render was better or worse, which is
    # exactly the call you have to make when deciding whether to regenerate.
    #
    # Note the tradeoff: the wider view is mostly background, and background
    # pixels are identical either way, so the same #86 breakage now scores
    # MAE 0.043 rather than 0.066. Still comfortably over tolerance, but the
    # margin is smaller -- this reframe buys legibility, not sensitivity.
    # Don't loosen _TOL_MESH_MAE without re-checking that number.
    #
    # Distance is set from the ray construction in render_visibility:
    # `rd = uv.x*right + uv.y*up + 1.5*fwd` with uv spanning +/-0.5 gives a
    # half-angle of atan(0.5/1.5), so an object of half-extent R needs a
    # camera distance of at least 3R to fit. 215 against the bunny's ~88
    # bounding-sphere radius fills the frame without clipping the silhouette.
    # The view is side-on (world up is +Y, the bunny's own up axis is Z, so
    # it reads lying on its side -- legibility is the goal here, not pose).
    SceneSpec("mesh_bunny", _mesh_bunny,
              cam_pos=(-184.7, 36.9, 59.2),
              cam_target=(30.3, 1.9, 59.2),
              tol_mae=_TOL_MESH_MAE,  tol_max=_TOL_MESH_MAX),
    SceneSpec("fluid_cube", _fluid_cube,
              cam_pos=(0.0, 0.0, -20.0),
              tol_mae=_TOL_FLUID_MAE, tol_max=_TOL_FLUID_MAX),

    # Composite
    SceneSpec("composite_three", _composite,
              cam_pos=(0.0, 0.0, -25.0)),

    # Warps. Appended last so no earlier scene's ti.random() stream position
    # moves (see order_sensitive above).
    SceneSpec("warp_twist_shear", _warp_twist_shear,
              cam_pos=(6.0, 5.0, -23.0)),

    # Baked grid, appended after the warps for the same reason. Their goldens
    # are WGSL renders (SceneSpec.renderer): Taichi's grid render is off its own
    # analytic one. Test_wgsl_path anchors sdf_cache_composite to the Taichi
    # composite_three golden.
    SceneSpec("grid_offset_box", _grid_box, cam_pos=(9.0, 7.0, -18.0), edit=_offset_box,
              renderer="wgsl"),
    SceneSpec("grid_shell_cut", _grid_sphere, cam_pos=(9.0, 8.0, -16.0), edit=_shell_cut,
              renderer="wgsl"),
    SceneSpec("grid_fillet_plate", _grid_plate, cam_pos=(9.0, 8.0, -15.0), edit=_fillet_plate,
              renderer="wgsl"),
    SceneSpec("grid_bool_two_material", _grid_two_material, cam_pos=(5.0, 7.0, -20.0), edit=_bite_box,
              renderer="wgsl"),
    SceneSpec("sdf_cache_composite", _composite, cam_pos=(0.0, 0.0, -25.0), sdf_cache=True,
              renderer="wgsl"),
    SceneSpec("grid_analytic_layer", _grid_with_mesh, cam_pos=(3.0, 5.0, -20.0), edit=_offset_with_mesh,
              renderer="wgsl"),
]
