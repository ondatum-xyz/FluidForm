import logging
import os
import contextlib

import taichi as ti
import numpy as np
import time as _time
import math as _math
import warnings as _warnings

from .geometry_object import Material, GeometryObject
from .references import References, _srgb_to_linear
from .assets.themes import themes
from .point_cloud import PointCloud
from .field import PointCloudField
from .fluid_system import FluidSystem
from .undo_stack import UndoStack
from .window_title import strip_fps_from_window_titles
from . import __version__, grid_ops
from .grid_store import GridStore
from .scene_io import (
    _PRIMITIVE_ATTRS, _extract_material, _SKIP_CLASSES, _vec_to_list,
    _apply_material, _make_obj,
)
from ._runtime import enable_console_logging, ensure_init

log = logging.getLogger("fluidform")

# Class-name → type_id mapping used by evaluate_primitive's compile-time
# branch gating.  Mirror of the dispatch table in sync_objects_to_gpu — keep
# the two in lock-step.  See _collect_used_type_ids() for usage.
# type_id 11 is permanently retired: Capsule used to be its own analytic
# primitive, but it's mathematically a RoundCone with r1 == r2, so
# Primitives.Capsule is now a thin factory that returns a RoundCone (type_id
# 26) instead — no Python object is ever named 'Capsule' at runtime anymore.
# Old saved scenes with "class": "Capsule" still load fine (SceneIO's loader
# calls the factory, which hands back a RoundCone), so the gap is left
# unused rather than renumbering every subsequent id.
_TYPE_ID_MAP = {
    'Box': 0, 'Sphere': 1, 'Cylinder': 2,
    'Gyroid': 3, 'SchwarzP': 4, 'SchwarzD': 5, 'GridLattice': 6,
    'Lidinoid': 7, 'Neovius': 8, 'Thread': 9, 'Torus': 10,
    'Cone': 12, 'Helix': 13, 'Pipe': 14,
    'Pyramid': 15, 'RoundedBox': 16, 'Ellipsoid': 17, 'HexPrism': 18,
    'Octahedron': 19, 'RoundedCylinder': 20, 'Link': 21,
    'TriangularPrism': 22, 'CutSphere': 23, 'CutHollowSphere': 24,
    'SolidAngle': 25, 'RoundCone': 26, 'DeathStar': 27, 'Vesica': 28,
    'FischerKoch': 29, 'SplitP': 30, 'GyroidShell': 31,
    'FluidSystem': 32,
    'Polyhedron': 33, 'Spline': 33, 'Sweep': 33, 'LineSegments': 33,
    'RevolutionSolid': 33, 'MeshObject': 33,
}

# Classes that bake their own private SDF grid at construction time (Python-
# side, via trimesh/quickhull/Catmull-Rom baking) rather than being evaluated
# through evaluate_primitive's per-type analytic branches. They all share
# type_id 33: params.x is an index into Scene.grid_objects, resolved via a
# ti.static-unrolled loop (same pattern as FluidSystem/type_id 32) that calls
# the object's own `SDF(p)` — its private grid lookup — directly.
_GRID_BACKED_TYPE_NAMES = {
    'Polyhedron', 'Spline', 'Sweep', 'LineSegments', 'RevolutionSolid', 'MeshObject',
}


def _is_grid_backed(obj) -> bool:
    """True for objects that must be dispatched via type_id=33 rather than
    an analytic type_id branch: the six classes above, any object that
    opts in via `direct_sdf = True` (see below), OR any object whose `SDF`
    has been replaced by one of GeometryObject's closure-based operators
    (`tile`, `surface_roughen`, `apply_twist`/`apply_bend`/..., `as_surface`/
    `thicken`).

    `direct_sdf` (a class or instance attribute, default False on
    GeometryObject) is the duck-typed escape hatch for third-party analytic
    primitives outside this module's whitelist: a class with its own
    class-level `@ti.func SDF` (not an instance-level closure) that wants
    the same direct-`.SDF(p)` dispatch this project's six grid classes get,
    without being renamed into `_GRID_BACKED_TYPE_NAMES` (which this module
    would have no way to know about) or faked into looking like a
    closure-wrapped object. Such an object must still set its own
    `grid_min`/`grid_max` (or `bounds_min`/`bounds_max`) for `_build_bvh` to
    compute a correct AABB — see the grid-backed branch there.

    Every closure operator does `self.SDF = new_sdf`, which — because no
    primitive class ever assigns `self.SDF` itself (they all define it as
    a class-level @ti.func method) — shows up as `'SDF' in vars(obj)` only
    once an instance has been wrapped. Detecting this matters: analytic
    type_ids (0-31) are dispatched in evaluate_primitive via a hardcoded
    formula reading `params` from obj_buffer — they never call the Python
    object's own `.SDF()` at all, so a plain analytic dispatch silently
    ignores any closure-based wrapping applied to it (confirmed empirically:
    a twisted Box baked byte-identical to a plain Box before this check
    existed). Routing wrapped objects through type_id=33's `.SDF(p)` call
    instead makes the wrapping actually take effect on the GPU.

    Deliberately EXCLUDES `union`/`subtraction`/`intersection`: those also
    reassign `self.SDF`, but CSG already has its own correct, efficient
    GPU-native representation (`obj.csg_type`/`csg_other`, blended in
    `_eval_obj_sdf` via two evaluate_primitive calls on `type_id`/
    `aux_type_id`). Routing a CSG object through type_id=33 as well would
    double-apply the blend — once inside the closure (which itself already
    computes the full union/subtraction/intersection), once again via
    `csg_mode` on top of that — silently producing wrong geometry, on top of
    inlining a full closure chain per CSG object that balloons compile time.
    A CSG aux operand that is itself further CSG-composed gets caught by
    `sync_objects_to_gpu`'s `_csg_sync_error` check before it ever reaches
    here (see `GeometryObject._record_csg_sync_hazard`), so this guard is a
    no-op for aux objects and only matters for the main slot. `direct_sdf`
    objects are subject to the same CSG-on-GPU caveat as the six grid
    classes: a *single* GPU-side CSG op against a `direct_sdf` main object
    would double-apply for the same reason, so callers should not
    boolean-compose `direct_sdf` scene objects — this function doesn't (and
    can't) prevent that, it only handles dispatch.
    """
    if obj.__class__.__name__ in _GRID_BACKED_TYPE_NAMES:
        return True
    if getattr(obj, 'direct_sdf', False):
        return True
    if _ir_rerouted(obj):
        return True
    if getattr(obj, 'csg_type', 0) != 0:
        return False
    return 'SDF' in vars(obj)


def _ir_rerouted(obj) -> bool:
    """A CSG-composed object whose IR-built `.SDF` the obj_buffer CSG slot
    can't express (CSG then a warp, chained CSG, a composed operand — see
    GeometryObject._ir_renders_whole). It renders through type_id 33 with
    its whole `.SDF`; its csg_* attributes are not encoded on the GPU."""
    whole = getattr(obj, '_ir_renders_whole', None)
    return getattr(obj, 'csg_type', 0) != 0 and whole is not None and whole()


# csg_mode offset marking a rerouted object's composition (10 + csg_type):
# its `.SDF` already applies it, so _eval_obj_sdf must not blend again, but
# relaxed tracing still needs to know the field came from a subtraction or
# intersection (see render_visibility's csg_risky).
_IR_CSG_MODE_OFFSET = 10


def _ir_guard_values(tree):
    """analysis.guard_values: the sphere-tracing guard for an IR tree whose
    field overestimates distance (Docs/SDF_IR.md)."""
    from .ir import analysis
    return analysis.guard_values(tree)


def _ir_finite_bounds(tree):
    """analysis.finite_bounds(tree)."""
    from .ir import analysis
    return analysis.finite_bounds(tree)


def _ir_twist_child_lipschitz(tree, region):
    """Lipschitz bound of the child under a root twist stack, over what
    `region` maps to: the region swept round the twist axis (see
    analysis.point_guard_child_lipschitz). The per-point guard multiplies it
    by the stack's own stretch at each point's radius."""
    from .ir import analysis
    return analysis.point_guard_child_lipschitz(tree, region)


# A guard whose region never ends and whose scale is 1: the unguarded field.
_IR_GUARD_OFF = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 1e30, 1.0)


class _IREntry:
    """A grid object whose `.SDF` the IR built, as one Scene renders it.

    `live` (the tree has no Native part): the scene evaluates the tree's
    structure, captured here, with its values read from `Scene.ir_params`
    at [offset, offset + size): PARAMs, then 9 guard slots (lo, hi, margin,
    1/L, child L) when the structure has a twist or shear. `twist_point`
    (the root is a stack of Twists over a child with no warp) makes the guard per point:
    the twist's stretch at each point's radius times child L, capped at L. sync_objects_to_gpu
    rewrites them from `obj.to_ir()`, so moving or re-parameterising the
    object needs no recompile, and `bounds` is always the bounds of what was
    last uploaded, which is what the BVH certifies.

    Not live: a Native part bakes its own values at trace time, like the
    closures. The scene calls `.SDF` as before, with a guard computed at
    trace time from the same attributes, and certifies no bounds (the BVH
    leaf stays unbounded), since later edits can't reach the kernel.
    """

    GUARD_SLOTS = 9

    def __init__(self, obj, offset):
        from .ir import nodes as irn
        self.obj = obj
        self.tree = obj.to_ir()
        self.key = irn.structural_key(self.tree)
        nodes = list(irn.walk(self.tree))
        self.live = not any(isinstance(nd, irn.Native) for nd in nodes)
        self.offset = offset
        self.n_params = len(irn.param_values(self.tree)) if self.live else 0
        self.guarded = self.live and any(isinstance(nd, (irn.Twist, irn.Shear)) for nd in nodes)
        self.size = self.n_params + (self.GUARD_SLOTS if self.guarded else 0)
        from .ir import analysis
        self.twist_point = self.guarded and analysis.point_guard(self.tree) is not None
        self.bounds = None
        self._warned = False

    def current_values(self):
        """(slot values, bounds) from obj's current tree, or None when its
        structure no longer matches the compiled one."""
        from .ir import nodes as irn
        tree = self.obj.to_ir()
        if irn.structural_key(tree) != self.key:
            if not self._warned:
                self._warned = True
                log.warning(
                    f"[FluidForm] {self.obj.display_name}'s composition changed after "
                    f"this scene collected it; it keeps rendering the old one "
                    f"(re-create the scene to pick up the new structure).")
            return None
        values = list(irn.param_values(tree))
        if self.guarded:
            g = _ir_guard_values(tree)
            lo, hi, margin, inv_l = g or _IR_GUARD_OFF
            child_l = 1.0
            if g is not None and self.twist_point:
                region = (np.asarray(lo) - margin, np.asarray(hi) + margin)
                child_l = _ir_twist_child_lipschitz(tree, region)
            values += [*lo, *hi, margin, inv_l, child_l]
        return values, _ir_finite_bounds(tree)


# Offset added to a TPMS lattice's packed `lattice_type` param (params.z)
# when `Lattice.invert` is set. evaluate_primitive strips it before the
# field-driven +10/+20 modes are decoded and flips the level set's sign.
_LATTICE_INVERT_OFFSET = 100.0


def _thread_params(obj):
    """Pack a Thread into evaluate_primitive's 4 float params (type_id 9).

    (major_r, half_len, pitch, taper_r) leaves no slot for the two remaining
    Python-side constants, so they ride on signs (both fields are otherwise
    always positive): major_r < 0 -> internal thread (tapped pocket);
    half_len < 0 -> 55 deg Whitworth/BSP form (depth 2H/3, H = 0.9605p)
    instead of 60 deg ISO/UN (depth 5/8 * sqrt(3)/2 * p).
    """
    whitworth = obj.thread_depth > 0.6 * obj.pitch  # 0.6403p vs 0.5413p
    return (obj.major_r if obj.external else -obj.major_r,
            -obj.half_len if whitworth else obj.half_len,
            obj.pitch, obj.taper_r)


def _lattice_mode_param(obj) -> float:
    """params.z for a TPMS lattice: lattice_type (+10/+20 field modes),
    plus _LATTICE_INVERT_OFFSET when the lattice is inverted, so the GPU
    evaluates the same labyrinth as `Lattice.SDF`."""
    mode = float(obj.lattice_type)
    if getattr(obj, 'invert', 0):
        mode += _LATTICE_INVERT_OFFSET
    return mode


def _quat_rotate_np(q, v):
    """Rotate a numpy vec3 `v` by quaternion `q` = [x, y, z, w] (numpy, CPU-side).

    Mirrors GeometryObject.rotate_vector's @ti.func formula exactly, for use
    in _build_bvh's Python-side AABB computation (no Taichi kernel needed).
    """
    q_xyz = q[:3]
    uv = np.cross(q_xyz, v)
    uuv = np.cross(q_xyz, uv)
    return v + 2.0 * (q[3] * uv + uuv)


def _world_aabb_from_local(center, orientation, local_min, local_max):
    """Rotate+translate a conservative local-frame box (as returned by
    GeometryObject.aabb_hint()) by `center`/`orientation` into a world-space
    axis-aligned box.

    Transforms all 8 corners (rather than e.g. a circumscribing-sphere
    shortcut) so the box stays exactly conservative — no looser than it has
    to be — under an arbitrary rotation, which matters for BVH SAH quality.
    """
    c = np.array([float(center[0]), float(center[1]), float(center[2])])
    lo = np.array([float(local_min[0]), float(local_min[1]), float(local_min[2])])
    hi = np.array([float(local_max[0]), float(local_max[1]), float(local_max[2])])
    if orientation is None:
        return c + lo, c + hi
    q = np.array([float(orientation[0]), float(orientation[1]),
                  float(orientation[2]), float(orientation[3])])
    corners = np.array([
        [lo[0] if bx == 0 else hi[0],
         lo[1] if by == 0 else hi[1],
         lo[2] if bz == 0 else hi[2]]
        for bx in (0, 1) for by in (0, 1) for bz in (0, 1)
    ])
    world_corners = c + np.array([_quat_rotate_np(q, corner) for corner in corners])
    return world_corners.min(axis=0), world_corners.max(axis=0)


def _collect_grid_objects(objects):
    """Grid-backed objects reachable from a scene's object list, including
    CSG aux operands (e.g. `box.union(spline)` — `spline` never appears in
    `self.objects` itself, only as `box.csg_other`, but still needs a slot
    in evaluate_primitive's grid_objects dispatch list). Order must match
    between sync_objects_to_gpu's index assignment and this collector, so
    both Scene.__init__ and Scene.replace_objects call this single function.
    """
    result = []
    seen = set()
    for obj in objects:
        if _is_grid_backed(obj) and id(obj) not in seen:
            result.append(obj)
            seen.add(id(obj))
        aux = getattr(obj, 'csg_other', None)
        if (aux is not None and not _ir_rerouted(obj) and _is_grid_backed(aux)
                and id(aux) not in seen):
            result.append(aux)
            seen.add(id(aux))
    # Issue #59 (finding 5): evaluate_primitive dispatches grid-backed
    # objects through a ti.static-unrolled loop over this list, so kernel
    # code size grows linearly with its length. Taichi's own SyntaxWarning
    # fires past 32 unrolled iterations, and in practice compile time climbs
    # from seconds into the tens of minutes somewhere past ~32-40 entries.
    if len(result) > 32:
        _warnings.warn(
            f"[FluidForm] Scene has {len(result)} grid-backed/direct_sdf objects; "
            "each is ti.static-unrolled into every render kernel, and beyond "
            "~32 compile time grows sharply (possibly to tens of minutes). "
            "Consider merging objects (e.g. one primitive evaluating many "
            "stations in a runtime loop) or reducing the number of distinct "
            "grid-backed objects per scene.",
            stacklevel=3,
        )
    _warn_if_near_metal_buffer_limit(result)
    return result


# Metal binds one buffer per SNode tree that a kernel actually references and
# caps compute-kernel bindings at 31 (indices 0-30). evaluate_primitive's
# type_id=33 branch ti.static-unrolls over every grid-backed object, so ONE
# scene-sampling kernel references all of their fields at once -- their
# distinct SNode trees all count against that single budget, on top of the
# Scene's own fields in the same kernel.
#
# Calibrated on this repo (Taichi 1.7.4, arch=ti.metal, Apple Silicon), with
# a headless Scene sampling N one-tree Splines: 21 grid trees compiles, 22
# fails. The exact ceiling shifts with how many of the Scene's own trees a
# given kernel touches, so warn well below it.
_METAL_GRID_TREE_WARN_AT = 16


def _grid_object_snode_trees(grid_objects):
    """Distinct SNode tree ids spanned by grid-backed objects' Taichi fields.

    This -- not the field count -- is what consumes Metal buffer bindings
    (issue #94). Taichi accumulates ti.field() calls into one pending
    FieldsBuilder and materializes them as a SINGLE tree at the next kernel
    launch or Python-scope field access, so a primitive that allocates ten
    fields up front and then bakes costs one binding, while one that
    interleaves allocate/bake/allocate/bake costs one per round.
    """
    tree_ids = set()
    for obj in grid_objects:
        for value in vars(obj).values():
            snode = getattr(value, "snode", None)
            if snode is None:
                continue
            try:
                tree_ids.add(snode.ptr.get_snode_tree_id())
            except Exception:
                # Diagnostics must never break a render: any Taichi version
                # without this accessor just means no warning.
                continue
    return tree_ids


def _warn_if_near_metal_buffer_limit(grid_objects):
    """Warn before a scene trips Metal's ~31-buffer-per-kernel cap (#94).

    Without this the failure surfaces as a Metal compile error naming
    nothing in this codebase ("'buffer' attribute parameter is out of
    bounds: must be between 0 and 30", then "computeFunction must not be
    nil"), pointing into generated shader source rather than at the scene
    construction that caused it.
    """
    try:
        if ti.lang.impl.current_cfg().arch != ti.metal:
            return  # the cap is a Metal API limit; other backends differ
        n_trees = len(_grid_object_snode_trees(grid_objects))
    except Exception:
        return
    if n_trees >= _METAL_GRID_TREE_WARN_AT:
        _warnings.warn(
            f"[FluidForm] This scene's {len(grid_objects)} grid-backed/direct_sdf "
            f"object(s) span {n_trees} Taichi SNode trees. Metal binds one buffer "
            f"per tree referenced by a kernel and allows at most 31, and the "
            f"scene-sampling kernel references all of them at once -- past ~22 "
            f"(measured) compilation fails inside generated Metal source with "
            f"\"'buffer' attribute parameter is out of bounds\", which names "
            f"nothing in your code. Note this counts SNode TREES, not fields: a "
            f"primitive that allocates all its ti.field()s before its first "
            f"kernel launch / Python-scope field write costs ONE tree no matter "
            f"how many fields it has, while one that interleaves allocate-and-bake "
            f"costs one per round. Allocating up front, or merging many instances "
            f"into a single array-style primitive, both reduce this.",
            stacklevel=4,
        )


def _grid_objects_have_custom_material(grid_objects):
    """Per-entry bool: does this grid_objects[i] override get_material(p)?

    Issue #89: get_object_material's type_id==33 dispatch needs to skip any
    grid object that does NOT define its own get_material (MeshObject/
    Spline/etc. — GeometryObject.get_material has never been called from a
    kernel and comparing `type(obj).get_material is not
    GeometryObject.get_material` directly inside `ti.static(...)` fails to
    compile ("is not" unsupported in Taichi scope even under ti.static), so
    this comparison is done here in plain Python and the resulting bool list
    is what the kernel's ti.static() actually indexes.
    """
    return [type(obj).get_material is not GeometryObject.get_material for obj in grid_objects]


def _estimate_sdf_cost(obj):
    """Relative per-call SDF evaluation cost, used to weight the SAH BVH
    split (issue #59).

    An object can advertise an explicit ``sdf_cost_hint`` (float, roughly
    "how many standard-primitive SDF calls is one call to me worth" — a
    station-loop primitive would report its station count). Without a hint:
    grid-backed / ``direct_sdf`` / closure-wrapped objects (the type_id=33
    dispatch path, whose SDFs are runtime loops or grid fetches rather than
    a handful of FLOPs) and fluids get a conservative default; standard
    analytic primitives cost 1.
    """
    hint = getattr(obj, 'sdf_cost_hint', None)
    if hint is not None:
        try:
            return max(float(hint), 1.0)
        except (TypeError, ValueError):
            pass
    if isinstance(obj, FluidSystem):
        return 8.0
    if obj.__class__.__name__ in _GRID_BACKED_TYPE_NAMES or _is_grid_backed(obj):
        return 4.0
    return 1.0


def _compute_scene_type_info(objects):
    """Derive evaluate_primitive's compile-time gating info from an object list.

    Returns (used_type_ids, has_csg). used_type_ids always includes the
    staple primitives {0, 1, 2} (Box/Sphere/Cylinder) so a scene can gain one
    for debugging without invalidating the kernel cache. Shared by
    Scene.__init__ and Scene.replace_objects so the two stay in lock-step.
    """
    used_ids = {0, 1, 2}
    has_csg = False
    for o in objects:
        # A closure-wrapped object (tile/twist/as_surface/... — see
        # _is_grid_backed) dispatches via type_id=33 regardless of its
        # class's normal _TYPE_ID_MAP entry, so check that first.
        if _is_grid_backed(o):
            used_ids.add(33)
        else:
            tid = _TYPE_ID_MAP.get(o.__class__.__name__)
            if tid is not None:
                used_ids.add(tid)
        if _ir_rerouted(o):
            continue  # whole .SDF via type_id 33: no aux slot, no GPU CSG
        aux = getattr(o, 'csg_other', None)
        if aux is not None:
            if _is_grid_backed(aux):
                used_ids.add(33)
            else:
                aux_tid = _TYPE_ID_MAP.get(aux.__class__.__name__)
                if aux_tid is not None:
                    used_ids.add(aux_tid)
        if getattr(o, 'csg_type', 0) != 0:
            has_csg = True
    return frozenset(used_ids), has_csg

ObjectData = ti.types.struct(
    type_id=ti.i32,
    center=ti.math.vec3,
    orientation=ti.math.vec4,
    params=ti.math.vec4,
    material=Material,
    is_ref=ti.i32,
    is_enabled=ti.i32,
    csg_mode=ti.i32,
    csg_k=ti.f32,
    aux_type_id=ti.i32,
    aux_params=ti.math.vec4,
    aux_center=ti.math.vec3,
    aux_orientation=ti.math.vec4
)

BVHNodeStruct = ti.types.struct(
    min=ti.math.vec3,
    max=ti.math.vec3,
    left=ti.i32,
    right=ti.i32,
    obj_id=ti.i32,
    # Bit 0 (BVH_FLAG_UNBOUNDED): the box is NOT a guaranteed bound on the
    # surface of everything below this node (a TPMS lattice or other
    # aabb_hint()==None object on its fallback box, a FluidSystem, ...).
    # Both ray and point-distance pruning are disabled for such nodes.
    # Bit 1 (BVH_FLAG_POINT_UNSAFE): a finite zero-set enclosure does not
    # prove that box distance is a lower bound on positive field values.
    # Ray/tile pruning remains valid, but exact point queries must evaluate.
    flags=ti.i32
)

BVH_FLAG_UNBOUNDED = 1
BVH_FLAG_POINT_UNSAFE = 2

# Activation tolerance for scene_sdf_ray_bvh: a box is treated as "ray is
# inside it" from RAY_BVH_TOL before its entry to RAY_BVH_TOL past its exit.
# Must stay strictly greater than every march loop's hit epsilon (0.001):
# the empty-space bound the query returns for a box still ahead of the ray
# is always >= this, so it can never be mistaken for a surface hit.
RAY_BVH_TOL = 0.002

# forced_obj value for scene_sdf_ray_bvh: a plain point query (nearest
# object, no ray/tile culling). Issue #143: the id of a grid-only hit,
# whose surface (trilinear, or grown by offset/shell) can lie outside every
# object's box, where the ray-culled query only sees boxes ahead.
RAY_BVH_POINT_QUERY = -2

# Primary-ray tile culling: pixels are grouped into TILE_SIZE² screen tiles,
# each holding up to TILE_CAP BVH leaves whose box can intersect the tile's
# view frustum. A tile that overflows marks itself -1 and its rays fall back
# to the full BVH walk.
TILE_SIZE = 8
TILE_CAP = 32

# Per-ray candidate lists for secondary (bounce/shadow) rays: the BVH leaves a
# ray's segment passes through, collected once when the ray starts. Kept small
# because the list lives in registers for the whole march; a ray crossing more
# boxes than this falls back to the per-step BVH walk.
RAY_LIST_CAP = 8
RAY_LIST_MIN_NODES = 7   # i.e. at least 4 leaves

# Issues #127/#132: sphere-trace samples spent closing in on a surface the
# ray stepped through (secant steps from the two samples either side), in
# the Direct and Ray Traced marchers. The last one is taken as the hit.
REFINE_TRIPS = 5

LightStruct = ti.types.struct(
    pos=ti.math.vec3,
    color=ti.math.vec3,
    intensity=ti.f32,
    type=ti.i32
)

SliceStruct = ti.types.struct(
    data=ti.math.vec4,
    state=ti.i32,
    visuals=ti.i32
)

# Scene-wide uniforms written by sync_uniforms() on the CPU and read inside
# kernels via self.uniforms[None].  Packing these into a struct eliminates the
# 17 extra kernel parameters that were previously causing long compile times
# and a large number of compiled specialisations.
SceneUniforms = ti.types.struct(
    has_bv          = ti.i32,
    bv_center       = ti.math.vec3,
    bv_bounds       = ti.math.vec3,
    bv_shape        = ti.i32,
    bv_bbox_color   = ti.math.vec3,
    bv_floor_color  = ti.math.vec3,
    bv_thickness    = ti.f32,
    bv_bbox_alpha   = ti.f32,
    bv_floor_alpha  = ti.f32,
    show_bbox       = ti.i32,
    show_floor      = ti.i32,
    bg_color        = ti.math.vec3,
    sky_zenith_color = ti.math.vec3,
    slice_color_in  = ti.math.vec3,
    slice_color_out = ti.math.vec3,
    theme_diffuse   = ti.math.vec3,
    theme_specular  = ti.math.vec3,
    use_gradient    = ti.i32,
    slice_sdf_density = ti.f32,
    # Skylight: constant diffuse ambient fill independent of HDRI/bg_color.
    skylight_enabled   = ti.i32,
    skylight_color     = ti.math.vec3,
    skylight_intensity = ti.f32,
)

# ── Overhang overlay colour ramp ────────────────────────────────────────────
# One definition, used by the viewport overlay (Scene.apply_overhang_overlay)
# and sampled for the Build tab's colour bar (overhang_ramp), so the two
# can't drift apart (issue #135).
OVERHANG_OK   = (0.10, 0.90, 0.25)   # green  — self-supporting
OVERHANG_NEAR = (1.00, 0.80, 0.05)   # yellow — near / at the threshold
OVERHANG_OVER = (0.95, 0.10, 0.10)   # red    — needs support


@ti.func
def _overhang_tint(dot_val, sin_thresh):
    """The overlay colour and blend weight (times the overlay's alpha) for a
    face whose normal · build direction is ``dot_val``, against a threshold
    of ``sin_thresh`` = sin(self-supporting angle from vertical).

    Faces up or sideways: a light green tint. Faces down but within the
    threshold: green toward yellow as they near it, half strength. Past it:
    yellow → red with severity, full strength."""
    col_ok   = ti.Vector(OVERHANG_OK)
    col_marg = ti.Vector(OVERHANG_NEAR)
    col_over = ti.Vector(OVERHANG_OVER)
    col = col_ok
    weight = 0.25
    if dot_val < -sin_thresh:
        severity = ti.math.clamp(
            (-dot_val - sin_thresh) / ti.max(1.0 - sin_thresh, 1e-4), 0.0, 1.0)
        col = ti.math.mix(col_marg, col_over, severity)
        weight = 1.0
    elif dot_val < 0.0:
        t_marg = -dot_val / ti.max(sin_thresh, 1e-4)
        col = ti.math.mix(col_ok, col_marg, t_marg * 0.6)
        weight = 0.5
    return col, weight


@ti.kernel
def _sample_overhang_ramp(out: ti.types.ndarray(dtype=ti.f32, ndim=2), threshold: ti.f32):
    n = out.shape[0]
    for k in range(n):
        # Overhang angle past vertical, 0 (a wall) to 90° (a flat ceiling).
        a = ti.cast(k, ti.f32) / ti.cast(ti.max(n - 1, 1), ti.f32) * (0.5 * ti.math.pi)
        col, weight = _overhang_tint(-ti.sin(a), ti.sin(threshold))
        for c in ti.static(range(3)):
            out[k, c] = col[c]
        out[k, 3] = weight


def overhang_ramp(n, threshold):
    """The overlay's colours for ``n`` overhang angles evenly spaced from 0
    (a vertical wall) to 90° (a flat ceiling), against a self-supporting
    angle of ``threshold`` radians: an (n, 4) float32 array of r, g, b and
    the overlay's blend weight (0.25 / 0.5 / 1). Runs the overlay's own
    colour function, ``_overhang_tint``."""
    out = np.zeros((int(n), 4), np.float32)
    _sample_overhang_ramp(out, float(threshold))
    return out


@ti.data_oriented
class BuildVolume:
    """
    Defines the usable print volume of a 3D printer or CNC machine.

    Parameters
    ----------
    center : sequence of 3 floats
        World-space centre of the build volume.
    size : sequence of 3 floats
        Full extents (width, height, depth) in scene units.
    shape : str
        ``'box'`` (default) or ``'cylinder'`` for delta / round-bed printers.
    build_direction : sequence of 3 floats
        Unit vector pointing in the layer-stacking direction (i.e. the
        direction the print head travels away from the bed).
        Default ``(0, 1, 0)`` — upward along the world Y axis.
    self_supporting_angle_deg : float
        Maximum overhang angle, measured from vertical, that the printer
        can produce without support material: a downward-facing surface
        leaning further than this past vertical needs support. Typically
        45° for FFF/FDM; lower for resin, higher for SLS.  Default 45°.
        (A face's angle from horizontal is 90° minus its overhang.)
    layer_height : float
        Nominal layer height in scene units.  Used by PrintabilityAnalyser
        for support-column spacing estimates.  Default 0.2.
    """

    def __init__(self, center, size, shape='box',
                 build_direction=(0, 1, 0),
                 self_supporting_angle_deg=45.0,
                 layer_height=0.2):
        self.center_val = ti.Vector(list(center))
        self.size_val = ti.Vector(list(size))
        self.bounds_val = self.size_val * 0.5
        self.shape_id = 1 if shape == 'cylinder' else 0
        self.line_thickness = 0.25
        self.bbox_alpha = 0.1
        self.floor_alpha = 0.8

        # --- Build direction ---
        bd = list(build_direction)
        mag = _math.sqrt(bd[0]**2 + bd[1]**2 + bd[2]**2)
        if mag < 1e-9:
            mag = 1.0
        self.build_direction = ti.Vector([bd[0]/mag, bd[1]/mag, bd[2]/mag])
        self.self_supporting_angle = _math.radians(self_supporting_angle_deg)
        self.self_supporting_angle_deg = float(self_supporting_angle_deg)
        self.layer_height = float(layer_height)

    def plate_height(self, build_direction=None):
        """Height of the build plate along ``build_direction`` (default the
        volume's own): the volume's lowest extent along that direction,
        i.e. the face the layers stack up from. Heights are ``p · dir``."""
        d = self.build_direction if build_direction is None else build_direction
        d = [float(d[i]) for i in range(3)]
        return sum(float(self.center_val[i]) * d[i] - float(self.bounds_val[i]) * abs(d[i])
                   for i in range(3))

class Camera:
    def __init__(self, pos=(0, 0, 5), target=(0, 0, 0)):
        self.cam = ti.ui.Camera()
        self.cam.position(pos[0], pos[1], pos[2])
        self.cam.lookat(target[0], target[1], target[2])
        self.cam.up(0, 1, 0)

        self.orbit_mode = False

        # Save default positions for reset
        self.default_pos = ti.math.vec3(pos)
        self.default_target = ti.math.vec3(target)  
        
        # Internal state for smooth transitions
        self.last_mouse_pos = None
        self.mouse_over_ui_callback = None
        # Offered every PRESS event before the camera acts on it; returning
        # True consumes it (the controls panel uses this for clicks on the
        # panel and for typing into numeric fields).
        self.ui_event_filter = None
        self.pick_callback = None  # Called on Ctrl+click: pick_callback(norm_x, norm_y)
        self.is_moving = False
        self.is_over_ui = False  # True while mouse hovers over any GUI panel
        self._jumped = False     # set by set_view()/reset_camera(); read by update()

    def update(self, window, event_callback=None):
        """
        Custom input mapping:
        - Zoom: Mouse Wheel or RMB
        - Orbit: LMB
        - Pan: MMB or Shift + LMB
        """
        # A jump requested between updates (a preset view, Reset Camera —
        # usually clicked in the controls panel, where nothing else counts as
        # motion) still has to restart RT accumulation this frame.
        self.is_moving = self._jumped
        self._jumped = False
        
        # 1. Handle "One-Shot" Events (Press)
        for event in window.get_events(ti.ui.PRESS):
            if self.ui_event_filter is not None and self.ui_event_filter(event):
                continue
            if event.key == ti.ui.ESCAPE:
                window.running = False
            elif event.key == 'r':
                self.reset_camera()
            elif event.key == 'o':
                self.orbit_mode = not self.orbit_mode
            elif event.key == ti.ui.LMB and window.is_pressed(ti.ui.CTRL):
                # Ctrl+click: fire the object-picker callback with the cursor position
                if self.pick_callback is not None:
                    pos = window.get_cursor_pos()
                    if pos is not None and 0 <= pos[0] < 1 and 0 <= pos[1] < 1:
                        self.pick_callback(pos[0], pos[1])
            elif event_callback is not None:
                event_callback(event)

        curr_mouse_pos = window.get_cursor_pos()
        if curr_mouse_pos is None:
            self.last_mouse_pos = None
            self.is_over_ui = False
            if self.orbit_mode:
                self._orbit(0.001, 0.0)
                self.is_moving = True
            return
            
        # Check if mouse is over UI (prevent camera movement)
        if self.mouse_over_ui_callback is not None and self.mouse_over_ui_callback(curr_mouse_pos):
            self.is_over_ui = True
            self.last_mouse_pos = None
            return
        self.is_over_ui = False
        
        # Check if the mouse is within the window bounds
        if self.orbit_mode:
            # Automatic Orbiting Mode
            self._orbit(0.001, 0.0)  # Constant slow orbit
            self.is_moving = True
        elif not (0 <= curr_mouse_pos[0] < 1 and 0 <= curr_mouse_pos[1] < 1):
            self.last_mouse_pos = None
            return
            
        # 2. Handle Continuous "Held" Inputs (LMB)
        if self.last_mouse_pos is not None:
            dx = curr_mouse_pos[0] - self.last_mouse_pos[0]
            dy = curr_mouse_pos[1] - self.last_mouse_pos[1]
            
            is_shift = window.is_pressed(ti.ui.SHIFT)
            is_ctrl = window.is_pressed(ti.ui.CTRL)
            
            has_delta = dx != 0.0 or dy != 0.0
            if window.is_pressed(ti.ui.LMB):
                if is_shift:
                    self._pan(dx, dy)
                else:
                    self._orbit(-dx, -dy)
                self.is_moving = has_delta
            elif window.is_pressed(ti.ui.MMB):
                self._pan(dx, dy)
                self.is_moving = has_delta
            elif window.is_pressed(ti.ui.RMB):
                self._zoom(-dy * 5.0)
                self.is_moving = has_delta

         # Update last mouse position for next frame                     
        self.last_mouse_pos = curr_mouse_pos
        


    def _zoom(self, delta):
        # Use list() to ensure Taichi recognizes the input as an array-like object
        pos = ti.math.vec3(list(self.cam.curr_position))
        target = ti.math.vec3(list(self.cam.curr_lookat))
        
        vec = target - pos
        dist = vec.norm()
        
        if dist < 0.001:
            dist = 0.001
            vec = ti.math.vec3([0, 0, 1]) * dist
            
        fwd = vec.normalized()
        
        step_scale = max(dist, 2.0)
        step_scale = dist
        if step_scale < 0.2: step_scale = 0.2
        
        new_pos = pos + fwd * delta * step_scale
        
        if delta > 0:
            dist_to_target = (target - new_pos).dot(fwd)
            if dist_to_target < 2.0:
                new_target = new_pos + fwd * 2.0
            if dist_to_target < 0.5:
                new_target = new_pos + fwd * 0.5
                self.cam.lookat(new_target.x, new_target.y, new_target.z)
        
        self.cam.position(new_pos.x, new_pos.y, new_pos.z)

    def _pan(self, dx, dy):
        pos = ti.math.vec3(list(self.cam.curr_position))
        target = ti.math.vec3(list(self.cam.curr_lookat))
        
        fwd = (target - pos).normalized()
        vec = target - pos
        dist = vec.norm()
        
        if dist < 0.001:
            fwd = ti.math.vec3(0, 0, 1)
        else:
            fwd = vec.normalized()
            
        # Ensure Up is a vec3 for cross product
        up_global = ti.math.vec3(0, 1, 0)
        right = fwd.cross(up_global).normalized()
        up = right.cross(fwd)
        
        # Scale offset by distance to keep panning speed intuitive
        dist = (pos - target).norm()
        offset = (right * -dx + up * -dy) * dist
        
        new_pos = pos + offset
        new_target = target + offset
        
        self.cam.position(new_pos.x, new_pos.y, new_pos.z)
        self.cam.lookat(new_target.x, new_target.y, new_target.z)

    def _orbit(self, dx, dy):
        # 1. Extract position and target as Python-scope math vectors
        # We use list() because GGUI returns an internal vector type that ti.math.vec3 needs to parse
        pos = ti.math.vec3(list(self.cam.curr_position))
        target = ti.math.vec3(list(self.cam.curr_lookat))
        rel_pos = pos - target
        
        # 2. Calculate spherical coordinates
        radius = rel_pos.norm()
        if radius < 0.001: radius = 0.001
        
        # Use Python's math module for Host-scope calculations
        theta = ti.math.atan2(rel_pos.z, rel_pos.x) - dx * 5.0
        phi = ti.math.acos(rel_pos.y / radius) - dy * 5.0
        
        # 3. Numerical Stability: Clamp phi to prevent flipping at poles
        # This prevents the "Gimbal Lock" or jumping artifacts
        # A preset Top/Bottom view (set_view) sits closer to the pole than
        # this clamp; don't yank it out to 0.1 rad on the first drag.
        phi_old = ti.math.acos(rel_pos.y / radius)
        lo = min(0.1, phi_old)
        hi = max(ti.math.pi - 0.1, phi_old)
        phi = max(lo, min(hi, phi))
        
        # 4. Reconstruct Cartesian position
        new_rel_pos = ti.math.vec3(
            radius * ti.math.sin(phi) * ti.math.cos(theta),
            radius * ti.math.cos(phi),
            radius * ti.math.sin(phi) * ti.math.sin(theta)
        )
        
        new_pos = target + new_rel_pos
        
        # 5. Update the GGUI camera
        self.cam.position(new_pos.x, new_pos.y, new_pos.z)

    # Preset views: direction from the target to the camera (+Y up, front
    # faces +Z). Top/Bottom sit 0.001 rad off the pole: the render kernels
    # build the camera basis from a fixed world-up of +Y, which is degenerate
    # exactly on the axis. Their screen-up is -Z / +Z, so the front of the
    # part is at the bottom of the Top view, as in most CAD tools.
    VIEWS = {
        "Front":  (0.0, 0.0, 1.0),
        "Back":   (0.0, 0.0, -1.0),
        "Left":   (-1.0, 0.0, 0.0),
        "Right":  (1.0, 0.0, 0.0),
        "Top":    (0.0, 1.0, 0.001),
        "Bottom": (0.0, -1.0, 0.001),
        "Iso":    (1.0, 0.8164966, 1.0),  # 35.26° elevation: the true isometric angle
    }

    def set_view(self, name):
        """Snap to a preset view around the current target, keeping the
        current distance (zoom). ``name`` is a key of ``Camera.VIEWS``."""
        d = ti.math.vec3(self.VIEWS[name]).normalized()
        pos = ti.math.vec3(list(self.cam.curr_position))
        target = ti.math.vec3(list(self.cam.curr_lookat))
        dist = max((pos - target).norm(), 0.01)
        new_pos = target + d * dist
        self.orbit_mode = False
        self.cam.position(new_pos.x, new_pos.y, new_pos.z)
        self.cam.lookat(target.x, target.y, target.z)
        self.cam.up(0, 1, 0)
        self._jumped = True

    def current_view(self, tol=0.002):
        """Name of the preset view the camera is at, or None."""
        pos = ti.math.vec3(list(self.cam.curr_position))
        target = ti.math.vec3(list(self.cam.curr_lookat))
        rel = pos - target
        if rel.norm() < 1e-6:
            return None
        rel = rel.normalized()
        for name, v in self.VIEWS.items():
            if (rel - ti.math.vec3(v).normalized()).norm() < tol:
                return name
        return None

    def reset_camera(self):
        self.cam.position(self.default_pos.x, self.default_pos.y, self.default_pos.z)
        self.cam.lookat(self.default_target.x, self.default_target.y, self.default_target.z)
        self.cam.up(0, 1, 0)
        self.cam.fov(60)
        self._jumped = True

    @property
    def pos(self): return self.cam.curr_position
    
    @property
    def target(self): return self.cam.curr_lookat

_STARTUP_BANNER = r""" ____  __    __  __  ____  ____  ____  _____  ____  __  __
( ___)(  )  (  )(  )(_  _)(  _ \( ___)(  _  )(  _ \(  \/  )
 )__)  )(__  )(__)(  _)(_  )(_) ))__)  )(_)(  )   / )    (
(__)  (____)(______)(____)(____/(__)  (_____)(_)\_)(_/\/\_)"""


def version_banner():
    """One line naming the FluidForm and Taichi versions and the backend,
    e.g. ``FluidForm 0.1.1 · Taichi 1.7.4 · metal``. Printed under
    _STARTUP_BANNER; the loading card shows the FluidForm version."""
    arch = ti.lang.impl.current_cfg().arch
    taichi = ".".join(map(str, ti.__version__))
    return f"FluidForm {__version__} · Taichi {taichi} · {getattr(arch, 'name', arch)}"


_version_announced = False


def _announce_version():
    """Print version_banner() to the console once per process."""
    global _version_announced
    if not _version_announced:
        _version_announced = True
        log.info(f"[FluidForm] {version_banner()}")



@ti.data_oriented
class Scene:
    def __init__(self, name="Implicit Engine", res=(1280, 720), camera=None, build_volume=None, theme="Classic", lights=None, background_color=None, use_gradient=True, show_controls=False, objects=None, field=None, headless=False, rt_enabled=False, material_selection=False, enable_slicing=True, sdf_cache=False, cell_lists=False, verbose=False, backend=None):
        # backend : kept for old scripts: the only renderer is "wgsl" (the WGSL path
        #           tracer in a wgpu window, fluidform/viewer.py); "taichi" raises.
        #           A headless scene renders on it too (render(), precompile(),
        #           frame_image()), with no window, wherever wgpu finds an adapter.
        # verbose : print the compile-cost breakdown (compile_profile()) at the
        #           top of precompile(). Compile time is driven by *kernel*
        #           complexity — distinct primitive types, CSG, grid-backed
        #           objects — not by object count or render quality, and none
        #           of those are visible from the scene script. See
        #           compile_profile() for what each row costs.
        ensure_init()
        self.verbose = bool(verbose)
        # Every Scene, headless or windowed, declares the version (once per
        # process); a windowed one prints it under the ASCII banner below.
        if headless:
            _announce_version()
        # True when vis_id/vis_depth hold data for the current frame's camera.
        # render_raster only fills them when _needs_visibility(); pick_object_at
        # populates them on demand when it doesn't.
        self._vis_gbuffer_valid = False

        self.res = res
        self.name = name
        self.build_volume = build_volume
        self.show_bbox = True
        self.show_floor = True
        self.oob_mode = 1  # 0: Clip, 1: Red, 2: On
        # Overhang analysis overlay — toggle via scene.show_overhang = True
        self.show_overhang = False
        self.overhang_overlay_alpha = 0.75
        # Minimum-feature overlay (issue #208): scene.check_min_feature(...)
        # runs the check and turns this on.
        self.show_feature_overlay = False
        self.feature_overlay_alpha = 0.85
        self.feature_report = None
        self._feature_view = None       # the same mask for the WGSL window (wgsl_scene.FeatureMask)
        self._feature_mask = None       # ti.ndarray u8: 1 thin wall, 2 narrow gap
        self.background_color = background_color
        self.use_gradient = use_gradient
        self.objects = objects if objects else []
        self.field_obj = field
        self.has_field = field is not None

        # --- Compile-time gating flags (Apr 2026) ---
        # `ti.static()` reads these as Python constants when evaluate_primitive
        # is inlined into each kernel, so unused branches are dead-code
        # eliminated.  Slashes ~30–60s off cold compile when scenes use only a
        # handful of primitive types.  Trade-off: changing scene composition
        # (new type, adding CSG, adding active slices) invalidates the offline
        # kernel cache and triggers a recompile.
        self.used_type_ids, self.has_csg = _compute_scene_type_info(self.objects)
        # Slicing is a runtime UI feature so we leave it always-compiled by
        # default.  Set Scene(..., enable_slicing=False) for a pure-geometry
        # scene to drop the apply_slicing() body.
        self.has_slices = bool(enable_slicing)
        
        self.headless = headless
        # When True, Ctrl+Click object picking and the Material editor tab are
        # available.  Disabled by default to avoid any per-frame overhead from
        # highlight rendering and to keep the UI minimal for programmatic use.
        self.material_selection = material_selection
        if not self.headless:
            # Startup banner — terminal fonts are monospace, so this FIGlet
            # block lettering (unlike GGUI's proportional Go-Regular font,
            # see ControlsWindow/show_loading) renders exactly as laid out.
            enable_console_logging()
            log.info(_STARTUP_BANNER)
            _announce_version()
            # GGUI would append the frame rate to the title; the controls
            # panel already shows it (macOS only; elsewhere it stays).
            strip_fps_from_window_titles()
        self._viewer = None
        self.backend = self._window_backend(backend)
        # a headless scene's viewer is made on its first render (_wgsl_view)
        if not self.headless:
            from . import viewer
            viewer.attach(self, viewer.Window(name, res))
        else:
            self.window = None
            self.canvas = None
            self.gui_scene = None

        self.point_clouds = [obj for obj in self.objects if isinstance(obj, PointCloud)]
        self.fluid_systems = [obj for obj in self.objects if isinstance(obj, FluidSystem)]
        self.grid_objects = _collect_grid_objects(self.objects)
        self._grid_objects_have_custom_material = _grid_objects_have_custom_material(self.grid_objects)
        self.ir_params = None
        self._build_ir_entries()
        self.particle_vertices = None
        self.particle_colors = None
        self._after_alloc(self._prepare_point_clouds)
        # Fluid simulation controls
        self.fluid_paused = False   # pause/resume physics stepping
        self.fluid_speed  = 1.0    # time-scale multiplier (0.1 = slow-mo, 2.0 = fast)
        
        self.show_controls = show_controls
        self._controls_window = None  # Set by _open_controls_window() after full init
        self._ui_ctx = None           # Shared custom-UI drawing state (controls panel, pick HUD)
        self._pick_hud = None

        # Issue #83 / #94: every Python-scope write to a Taichi field
        # materialises all fields allocated so far into a new SNode tree.
        # Writing each field's default right after allocating it split a
        # Scene into 26 trees — which both hits Taichi's per-process tree
        # cap after ~20 Scene()s (the exit-139 crash in the long RT test
        # suites) and eats into Metal's 31-buffers-per-kernel budget. So
        # __init__ queues those writes (_init_set / _after_alloc) and replays
        # them in order at _flush_init(), after the fields they touch exist.
        self._init_queue = []

        self.max_objects = 128
        self.obj_buffer = ObjectData.field(shape=(self.max_objects,))
        self.num_objects = ti.field(dtype=ti.i32, shape=())
        self.root_idx = ti.field(dtype=ti.i32, shape=())
        
        self.max_bvh_nodes = self.max_objects * 2
        self.bvh_nodes = BVHNodeStruct.field(shape=self.max_bvh_nodes)

        # Per-screen-tile primary-ray candidate lists (see _build_tile_lists /
        # scene_sdf_ray_bvh's `tile` argument). Rebuilt at the top of every
        # primary-ray kernel from the current camera, so they never go stale.
        self.tile_size = TILE_SIZE
        self.tile_cap  = TILE_CAP
        self.tile_dims = ((res[0] + TILE_SIZE - 1) // TILE_SIZE,
                          (res[1] + TILE_SIZE - 1) // TILE_SIZE)
        self.tile_count = ti.field(ti.i32, shape=self.tile_dims)
        # Runtime copy of num_bvh_nodes: that Python int is baked into
        # kernels at first trace, so a loop bound over live nodes must read
        # this instead or it would go stale after objects are added.
        self.bvh_node_count = ti.field(ti.i32, shape=())
        self.tile_list  = ti.field(ti.i32, shape=self.tile_dims + (TILE_CAP,))

        # Phase 22 (#40): scratch field for GPU-side FluidSystem particle
        # AABB reduction — read back is 2 vec3s (24 bytes) instead of a full
        # obj.pos.to_numpy() transfer of the entire max_particles buffer.
        self._fluid_aabb = ti.Vector.field(3, ti.f32, shape=2)

        # BVH construction moved into Scene
        self.nodes = []
        self.num_bvh_nodes = 0
        self._bvh_dirty = True
        # Phase 20: _bvh_dirty alone means "needs some update" (refit or
        # rebuild); _bvh_topology_dirty means the object set/bounds actually
        # changed and a full sort-and-split rebuild is required. Only a
        # FluidSystem's particle AABB changing (render()'s physics-step path)
        # sets _bvh_dirty without _bvh_topology_dirty, which permits a cheap
        # bottom-up refit instead. _bvh_parent/_bvh_leaf_of_obj are populated
        # by a full rebuild and consumed by the refit path.
        self._bvh_topology_dirty = True
        self._bvh_parent = None
        self._bvh_leaf_of_obj = {}

        # --- Issue #65 Phase C: per-cell candidate lists ---------------------
        # Off by default, like sdf_cache — an exact-but-experimental alternate
        # accelerator to scene_sdf_with_id_bvh's per-sample BVH walk. Where the
        # BVH culls per query by AABB, this culls per *region* by actual SDF
        # proximity, which is where the BVH is weakest: objects like Spline/
        # Sweep/Helix/LineSegments have AABBs enclosing far more volume than
        # their geometry, so many BVH leaves get visited (and each pays a full
        # evaluate_primitive dispatch) for objects that are nowhere near a
        # given query point. Candidate lists are built once at BVH-rebuild
        # time by sampling each object's actual SDF at each cell's centre
        # (Lipschitz-1 bound for exact analytic primitives; TPMS lattices,
        # type_id=33 grid-backed/closure objects, and CSG-composed objects are
        # marked "always include" rather than trusting an unverified Lipschitz
        # constant — see _cell_always_include). Correctness: a cell's omitted
        # object has no surface inside it, so distance from any point in the
        # cell to that surface is at least the distance to the cell's own
        # boundary — the query path returns min(candidates, boundary distance)
        # and therefore never overestimates, keeping sphere tracing sound; it
        # can only underestimate (costing steps), never break the invariant.
        # Dim/cap are internal tuning constants, not part of the public API.
        self.cell_lists_dim = 12
        self.cell_lists_cap = 16
        D = self.cell_lists_dim
        self.cell_domain_min = ti.Vector.field(3, dtype=ti.f32, shape=())
        self.cell_domain_max = ti.Vector.field(3, dtype=ti.f32, shape=())
        self.cell_step       = ti.Vector.field(3, dtype=ti.f32, shape=())
        self.cell_count      = ti.field(dtype=ti.i32, shape=(D, D, D))
        self.cell_overflow   = ti.field(dtype=ti.i32, shape=(D, D, D))
        self.cell_candidates = ti.field(dtype=ti.i32, shape=(D, D, D, self.cell_lists_cap))
        self.use_cell_lists  = ti.field(dtype=ti.i32, shape=())
        self._init_set(self.use_cell_lists, 0)
        self._cell_lists_pref = bool(cell_lists)
        self._warned_cell_lists_fluid = False
        # _build_cell_lists' kernel calls into evaluate_primitive, which
        # touches scene-state fields (e.g. enable_field_influence) not
        # allocated until later in __init__ — this bootstrap _build_bvh()
        # call happens before that. Gate the actual candidate-list build out
        # until __init__ finishes (set True just after sync_objects_to_gpu()
        # below); every later _build_bvh() call (the only ones that matter —
        # render()/precompile()/ray_cast()/etc. all call it after a Scene is
        # fully constructed) runs with this True.
        self._cell_lists_ready = False

        self._after_alloc(self._build_bvh)
        
        self.show_references = ti.field(dtype=ti.i32, shape=())
        self._init_set(self.show_references, 1) # Default to shown

        # Object Picker — Ctrl+click to identify and highlight a scene object.
        # highlight_obj_id: GPU field read by _apply_highlight_overlay; -1 = no selection.
        # picked_object_id: Python int (index into self.objects), -1 = none.
        # picked_object   : the GeometryObject instance last clicked, or None.
        self.highlight_obj_id = ti.field(dtype=ti.i32, shape=())
        self._init_set(self.highlight_obj_id, -1)
        self.picked_object_id = -1
        self.picked_object    = None

        # --- Unified render-quality tier (raster direct-lit → RT) ---
        # 0 = Direct — render_raytrace_motion: unshadowed direct lighting
        #     from the scene's lights + weak ambient IBL, glass stays
        #     opaque and environment-driven. The same kernel used for the RT
        #     camera-movement preview, so this tier looks identical whether
        #     the camera is moving or still. Precompiled at startup so
        #     there's no first-use hitch.
        # 1 = Ray Traced  — full progressive multi-bounce path tracer
        #     (render_mode=1: one-time JIT compile + accumulation).
        # Tier and render_mode are the same value now that Single Surface
        # (the old tier 0) is gone: 0 stays on render_mode=0 (instant
        # raster), 1 switches render_mode to 1. See set_render_tier().

        self._fps = 0.0
        self._last_frame_time = _time.perf_counter()
        self.target_fps = 60  # Set to 0 to disable the cap
        self._still_timer = 0.0  # Seconds the camera has been stationary
        self._has_settled_frame = False  # True once pixels_accum holds a valid frame
        self._sdf_cache_baked = False   # True once SDF grid is baked for glass paths
        
        if camera is None:
            if self.build_volume:
                c = self.build_volume.center_val
                s = self.build_volume.size_val
                max_dim = max(s[0], s[1], s[2])
                self.camera = Camera(pos=(c[0], c[1] + max_dim, c[2] + max_dim * 2.0), target=(c[0], c[1], c[2]))
            else:
                self.camera = Camera()
        else:
            self.camera = camera
            
        # --- Undo / Redo ---
        # Stores lightweight per-object state snapshots (center, material, params).
        # Call push_undo_state() before any mutating operation.  Keyboard: 'z'/'y'.
        self._undo_stack = UndoStack(max_depth=32)
        self.push_undo_state()  # seed the stack with the initial scene state

        # Bind the UI-overlap check unconditionally (needed by pan/orbit to avoid
        # camera moves while the cursor is over the controls panel).
        # The object-picker callback is only wired when material_selection=True;
        # leaving it None disables Ctrl+Click picking entirely, which avoids any
        # per-frame highlight-overlay cost on scenes where editing is not needed.
        self.camera.mouse_over_ui_callback = self.is_mouse_over_ui
        if self.material_selection:
            self.camera.pick_callback = self.pick_object_at
            
        # --- Themes Setup ---
        self.themes = themes
        
        # --- Lighting Setup ---
        self.num_lights = 3
        self.lights = LightStruct.field(shape=self.num_lights)
        
        # Default initialization to prevent AttributeError if theme is missing
        self.active_theme_bg = ti.Vector([0.0, 0.0, 0.0])
        self.active_theme_sky = ti.Vector([0.0, 0.0, 0.0])
        self.active_theme_floor = ti.Vector([0.5, 0.5, 0.5])
        self.active_theme_bbox = ti.Vector([0.8, 0.8, 0.8])
        self.active_theme_slice_in = ti.Vector([1.0, 0.5, 0.0])
        self.active_theme_slice_out = ti.Vector([0.0, 0.5, 1.0])
        self.active_theme_diffuse = ti.Vector([1.0, 1.0, 1.0])
        self.active_theme_specular = ti.Vector([1.0, 1.0, 1.0])

        # --- Render Mode ---
        # 0 = Standard (cel-shaded, no compile delay)
        # 1 = Ray Trace (progressive path-traced accumulation)
        self.render_mode = ti.field(dtype=ti.i32, shape=())
        self._init_set(self.render_mode, 0)  # Default: Standard (instant startup)

        # ── Skylight (constant diffuse ambient) ────────────────────────────
        # A soft, omnidirectional fill that's always present regardless of
        # HDRI state.  When HDRI is off and bg_color is dark, the skylight is
        # the primary source of ambient illumination — without it the scene
        # falls into total black.  When HDRI is on, the skylight stacks on
        # top as a gentle base lift (helps shadow areas read in product viz).
        # Declared here (before set_theme() runs) so set_theme() can populate
        # it from the theme's own 'skylight_color'/'skylight_intensity' —
        # previously this defaulted to a hardcoded cool grey regardless of
        # theme, fighting every warm theme's palette (e.g. Classic's warm
        # background reading cold once the skylight was added on top).
        self.skylight_enabled       = ti.field(dtype=ti.i32, shape=())
        self._init_set(self.skylight_enabled, 1)
        self.skylight_color         = ti.Vector.field(3, dtype=ti.f32, shape=())
        self._init_set(self.skylight_color, ti.Vector([0.55, 0.62, 0.72]))
        self.skylight_intensity       = ti.field(dtype=ti.f32, shape=())
        self._init_set(self.skylight_intensity, 0.40)

        self.current_theme = theme
        self._after_alloc(self.set_theme, theme)
        # Note: set_theme() above already populates all 3 lights from the
        # theme's 'lights' list — do NOT also call set_sun_lighting() here.
        # It used to run unconditionally after set_theme() and silently
        # overwrote every theme's tuned lighting with its own generic
        # sun/sky-fill/ground-bounce defaults, since every theme fully
        # populates 3 lights already. set_sun_lighting() remains available
        # as an explicit opt-in for callers who want that generic preset.

        # Override lights if provided explicitly in init
        if lights is not None:
            def _override_lights():
                for i, light in enumerate(lights):
                    if i < self.num_lights:
                        self.lights[i].pos = light['pos']
                        self.lights[i].color = light['color']
                        self.lights[i].intensity = light.get('intensity', 1.0)
                        l_type = light.get('type', 'point')
                        self.lights[i].type = 1 if l_type == 'directional' else 0
            self._after_alloc(_override_lights)

        self.pixels = ti.Vector.field(3, dtype=ti.f32, shape=res)
        # TAA: accumulation buffer blends successive still-camera frames for free AA
        self.pixels_accum = ti.Vector.field(3, dtype=ti.f32, shape=res)
        self.taa_jitter = ti.Vector.field(2, dtype=ti.f32, shape=())
        self._accum_count = 0
        # Scratch buffer for overlays composited on top of pixels_accum
        # (currently: picked-object highlight, reference image). Written by
        # _apply_highlight_overlay / _composite_reference_image.
        self.pixels_overlay = ti.Vector.field(3, dtype=ti.f32, shape=res)

        # --- Reference image overlay (import_reference_image) ---
        # A picture-in-picture overlay for tracing profiles / matching
        # materials against a source image while modelling. None until
        # import_reference_image() is called.
        self.ref_image_pixels  = None  # ti.Vector.ndarray(4, f32, shape=(h, w)), RGBA in [0, 1]
        self.ref_image_w       = 0
        self.ref_image_h       = 0
        self.show_ref_image    = False
        self.ref_image_scale   = 1.0
        self.ref_image_opacity = 0.9
        self.ref_image_offset  = [0.0, 0.0]  # pixels, from the bottom-left margin

        # --- OPTIMIZATION: G-Buffers for Deferred Shading ---
        self.vis_id = ti.field(dtype=ti.i32, shape=res)
        self.vis_depth = ti.field(dtype=ti.f32, shape=res)
        # Overhang overlay: 1 for objects that aren't part of the print (an
        # object's `printed = False`, e.g. a fluid), indexed like vis_id.
        # Zero-initialised, so every object is checked until
        # sync_objects_to_gpu() uploads the flags.
        self.overhang_skip = ti.field(dtype=ti.i32, shape=self.max_objects)

        # --- Auto-relaxed sphere tracing (issue #67) ---
        # Runtime toggle, not a ti.static flag, so relaxation ON and OFF share
        # a single compiled kernel — the A/B has to be measurable without a
        # recompile between configs (same method as the #65 Phase 0 bench).
        self.relax_enabled = ti.field(dtype=ti.i32, shape=())
        self._init_set(self.relax_enabled, 1)
        # Ceiling on the relaxation factor, kept as a field (not a Python
        # constant) so Tests/bench_issue67_relaxed_tracing.py can sweep it
        # without a recompile per configuration. The paper's family works in
        # [1, 2); the lower ceiling here buys margin against the non-exact
        # SDFs this renderer has (TPMS level sets, smooth-min CSG), whose
        # overestimated distances weaken the overlap test's guarantee. The
        # sweep showed 1.9 buys ~5pp more step reduction while landing closer
        # to that boundary on CSG scenes — not a good trade for an
        # acceleration whose whole value is being exact.
        self.relax_omega_max = ti.field(dtype=ti.f32, shape=())
        self._init_set(self.relax_omega_max, 1.6)
        # Shrink factor on the overlap test's assumed-empty region.
        #
        # Superseded as the fix for CSG intersection/subtraction's
        # non-conservative max(dA, ±dB) bound — see the csg_risky guard in
        # render_visibility and relaxed_tracing's docstring — but kept as a
        # knob rather than deleted: a percentage margin was measured against
        # that specific failure and rejected (the tunneling pixel only
        # cleared at 0.8, by which point a TPMS scene needed *more* steps
        # than plain tracing), yet the overlap test's assumed-empty region
        # is only as good as whatever SDF produced d in general — a future
        # non-conservative primitive/modifier the csg_risky guard doesn't
        # know about would have no other lever. Defaults to 1.0, the paper's
        # unmodified condition. See Tests/bench_issue67_relaxed_tracing.py
        # --sweep for the measurement that ruled it out for the CSG case.
        self.relax_safety = ti.field(dtype=ti.f32, shape=())
        self._init_set(self.relax_safety, 1.0)
        # Per-pixel sphere-trace step count for the visibility pass. Step counts
        # are deterministic where wall-clock timing on this project is not
        # (see #65 Phase A/B), so this is the primary acceptance measurement.
        self.vis_steps = ti.field(dtype=ti.i32, shape=res)

        # --- Ray Trace Accumulation ---
        # Each pixel accumulates summed radiance across samples; divided at display time.
        self.rt_accum        = ti.Vector.field(3, dtype=ti.f32, shape=res)
        self.rt_sample_count = ti.field(dtype=ti.i32, shape=res)
        # Adaptive sampling: Welford online variance + tile-aggregated convergence mask.
        # rt_m2[i,j]             — running M2 per RGB channel (Welford algorithm).
        # rt_tile_converged[a,b] — 1 once every pixel in the NxN tile (a,b) has
        #   settled. Aggregated to tile granularity (rather than per-pixel) so a
        #   converged tile's pixels stay warp-aligned: a scattered per-pixel mask
        #   still forces every GPU warp touching a noisy pixel to run the full
        #   path-trace for its entire lane group, so per-pixel skipping saved
        #   little real time. Whole tiles converging together let entire warps
        #   exit early.
        self.rt_m2           = ti.Vector.field(3, dtype=ti.f32, shape=res)
        # Primary-ray hit distance written by render_raytrace_motion, read by
        # composite_overlays (issue #81). The build-volume/slice overlay used
        # to be composited inside the motion kernel, which pulled a full copy
        # of render_overlays — and with it a third copy of the BVH walk — into
        # the tier-0 kernel's IR (13.4 s of a 25.2 s cold compile). Running it
        # as a separate pass over rt_accum needs only the depth the motion
        # kernel already computed, so the overlay is pixel-identical.
        self.rt_primary_depth = ti.field(dtype=ti.f32, shape=res)
        self.rt_tile         = 8  # NxN block size for tile-aggregated convergence
        self._rt_tile_res    = ((res[0] + self.rt_tile - 1) // self.rt_tile,
                                 (res[1] + self.rt_tile - 1) // self.rt_tile)
        self.rt_tile_converged = ti.field(dtype=ti.i32, shape=self._rt_tile_res)
        # Global convergence tracking: rt_converged_count is bumped once per
        # tile the first time it settles (see _rt_mark_converged), so
        # checking "has the whole frame converged" is an O(1) scalar
        # readback instead of a full tile-buffer scan. render() uses
        # _rt_fully_converged to skip re-sampling/tonemapping work
        # once nothing left to do would change the displayed image.
        self.rt_converged_count = ti.field(dtype=ti.i32, shape=())
        self._init_set(self.rt_converged_count, 0)
        self._rt_total_tiles    = int(self._rt_tile_res[0] * self._rt_tile_res[1])
        self._rt_fully_converged = False
        self._rt_frame_count = 0   # total samples accumulated (all strides combined)
        self._rt_stride      = 4   # current refinement stride: 4 → 2 → 1
        self._rt_phase_count = 0   # frames rendered at the current stride
        self._rt_compiled    = False  # True after first render_raytrace_sample JIT compile
        self._rt_motion_compiled = False  # True after first render_raytrace_motion JIT compile
        # Issue #153: which `grid_on` instances of render_raytrace_motion and
        # whether render_visibility have compiled — a first use outside
        # precompile() (e.g. the SDF cache switched on mid-session, #160)
        # goes through the live loading screen instead of a silent stall.
        self._motion_variants = set()
        self._vis_compiled = False
        self._boot = None
        # Variance threshold below which a pixel is considered converged.
        # Lower = more aggressive early-out; higher = fewer pixels skipped.
        self.rt_adaptive_threshold = 0.001

        # Real-time RT tunables (Apr 2026 perf package).
        # rt_max_bounces : path depth for the still-frame quality pass.  Lowered
        #                  from 8 → 3 because beyond bounce 3 most paths are RR-
        #                  killed anyway and the contribution is dominated by
        #                  noise.  Glass with > 3 surface crossings will lose
        #                  some inner reflections — accept the trade for ~2×
        #                  speedup.  Bounce 0 is the primary hit, so 3 = up to
        #                  2 indirect bounces.
        # rt_motion_max_bounces : depth for the cheap motion-preview kernel
        #                         used while the camera is panning / zooming.
        # rt_motion_max_steps   : sphere-trace step budget for the motion kernel
        #                         (vs 256 for the quality kernel).
        self.rt_max_bounces        = 3
        self.rt_motion_max_bounces = 1
        self.rt_motion_max_steps   = 128

        # Phase 8: RT dynamic scene support.
        # _scene_dirty is set by sync_objects_to_gpu() when objects change.
        # render() consumes the flag once to restart progressive accumulation
        # gracefully (stride=4) instead of calling _rt_clear() mid-frame.
        # _anim_mode activates when objects change on consecutive frames so the
        # renderer stays at stride=4 (live preview) until the scene settles.
        self._scene_dirty      = False
        self._anim_mode        = False   # True while objects change every frame
        self._anim_dirty_count = 0       # consecutive frames with _scene_dirty

        if rt_enabled:
            self._after_alloc(self.set_render_mode, 1)

        # --- Phase 14: Image-Based Lighting (HDRI) ---
        # Equirectangular HDRI texture sampled by RT missed rays and ambient terms.
        # Fixed internal resolution: 1024×512 (standard lat-long map).
        # load_hdri(path) resamples any HDRI to this resolution.
        self._HDRI_W = 1024
        self._HDRI_H = 512
        self.hdri_pixels  = ti.Vector.field(3, dtype=ti.f32,
                                            shape=(self._HDRI_W, self._HDRI_H))
        self.hdri_enabled = ti.field(dtype=ti.i32, shape=())
        # Off until load_hdri() actually populates hdri_pixels. This defaulted
        # to 1 for a while (7c8cc9d) with no explanation and no default bake —
        # get_background()/the ambient IBL terms in every render kernel read
        # hdri_enabled and, when it's 1, sample hdri_pixels unconditionally
        # (see sample_hdri()); with no HDRI ever loaded that field is all
        # zeros, so bg_color and the sky gradient were silently discarded and
        # replaced with black on every scene that never calls load_hdri().
        self._init_set(self.hdri_enabled, 0)
        self.hdri_exposure = ti.field(dtype=ti.f32, shape=())
        self._init_set(self.hdri_exposure, 1.0)
        # Python-side flag so the Controls UI can warn when HDRI is enabled
        # but load_hdri() was never called (issue #50) — hdri_pixels being
        # all-zero is otherwise indistinguishable from a loaded black image.
        self._hdri_loaded = False

        # --- Phase 15: Temporal Denoiser + MIS groundwork ---
        # Temporal EMA denoiser blends successive tonemapped RT frames so that
        # noisy single-sample orbit previews smooth out over a handful of frames.
        # Alpha = 0 → hard overwrite (classic behaviour); alpha = 1 → no update.
        self.td_enabled      = ti.field(dtype=ti.i32, shape=())
        self._init_set(self.td_enabled, 0)
        self.td_alpha_motion = ti.field(dtype=ti.f32, shape=())
        self._init_set(self.td_alpha_motion, 0.1)   # 10 frames to ~63% blend (orbit / pan)
        self.td_alpha_static = ti.field(dtype=ti.f32, shape=())
        self._init_set(self.td_alpha_static, 0.05)  # 20 frames to ~63% blend (still)

        # MIS / NEE groundwork: flag controls whether future MIS weights are
        # applied to direct-light (NEE) and BSDF-scatter contributions.
        self.nee_enabled      = ti.field(dtype=ti.i32, shape=())
        self._init_set(self.nee_enabled, 0)

        # Phase 12 (freeze_fluid): pre-allocated 128³ scratch grid avoids
        # allocating a new ti.field (and triggering Taichi JIT recompilation)
        # on every freeze_fluid() call at the default resolution.
        self._FREEZE_RES = 128
        self._freeze_grid = ti.field(dtype=ti.f32,
                                     shape=(self._FREEZE_RES,
                                            self._FREEZE_RES,
                                            self._FREEZE_RES))

        # Initialize background color vector for kernel
        if self.background_color is not None:
            # Queued, not assigned: it must land after the queued set_theme()
            # above, which sets active_theme_bg from the theme.
            self._after_alloc(setattr, self, 'active_theme_bg', ti.Vector(self.background_color))
            
        # --- Slicing Setup ---
        self.num_slices = 6
        self.slices = SliceStruct.field(shape=self.num_slices)
        
        self.slice_sdf_density = 10.0

        # The slice auto-fit below reads the bootstrap BVH, so replay the
        # queued writes now: everything allocated so far lands in one tree.
        self._flush_init(final=False)

        # --- Auto-fit slicing bounds ---
        scene_min_y = -10.0
        scene_max_y = 10.0
        has_bounds = False
        
        # 1. Get bounds from objects via BVH root
        if self.num_bvh_nodes > 0 and self.root_idx[None] != -1:
            root_node = self.temp_nodes[self.root_idx[None]]
            scene_min_y = root_node['min'].y
            scene_max_y = root_node['max'].y
            has_bounds = True

        # 2. Get bounds from BuildVolume and merge with object bounds
        if self.build_volume:
            bv_min_y = self.build_volume.center_val.y - self.build_volume.bounds_val.y
            bv_max_y = self.build_volume.center_val.y + self.build_volume.bounds_val.y
            if has_bounds:
                scene_min_y = min(scene_min_y, bv_min_y)
                scene_max_y = max(scene_max_y, bv_max_y)
            else: # No objects, just use build volume
                scene_min_y = bv_min_y
                scene_max_y = bv_max_y
            has_bounds = True

        # 3. Set slider parameters based on combined scene bounds
        self.default_slice_pos = scene_min_y
        self.slice_height_max = scene_max_y - scene_min_y
        
        if not has_bounds or self.slice_height_max <= 0:
            self.default_slice_pos = 0.0
            self.slice_height_max = 50.0
            
        # Grid bounds are runtime-mutable Taichi fields so the SDF cache can be
        # baked over a tight BVH-derived AABB rather than the (often much
        # larger) build volume.  Updated by _update_grid_bounds() before each
        # bake — voxel size shrinks proportionally when geometry occupies only
        # a fraction of the build volume, killing trilinear ripple artifacts on
        # small primitives.  Backwards-compat: the old `.grid_bounds_min` etc.
        # Python attributes are mirrored as fallbacks for external callers
        # (MarchingCubes) that read them directly.
        self.grid_bounds_min = ti.Vector.field(3, dtype=ti.f32, shape=())
        self.grid_bounds_max = ti.Vector.field(3, dtype=ti.f32, shape=())
        self.grid_size       = ti.Vector.field(3, dtype=ti.f32, shape=())

        # Pre-allocated result buffer for ray_cast()/_ray_cast_kernel().
        # Allocating a fresh ti.Vector.field on every call is expensive once
        # Taichi has materialized (field allocation isn't a cheap op) and
        # accumulates across repeated ray_cast() calls; reuse one field.
        self._ray_cast_result = ti.Vector.field(3, dtype=ti.f32, shape=3)

        # Initial values: full build volume (or ±50 fallback).  Overwritten by
        # _update_grid_bounds() right before the first bake.
        _gmin = ti.Vector([-50.0, -50.0, -50.0])
        _gmax = ti.Vector([50.0, 50.0, 50.0])
        if self.build_volume:
             _gmin = self.build_volume.center_val - self.build_volume.bounds_val
             _gmax = self.build_volume.center_val + self.build_volume.bounds_val
        self._init_set(self.grid_bounds_min, _gmin)
        self._init_set(self.grid_bounds_max, _gmax)
        self._init_set(self.grid_size, _gmax - _gmin)
        # Stash the build-volume bounds for _update_grid_bounds() to clamp
        # against (we never want the grid to extend outside the build volume).
        self._grid_bv_min = _gmin
        self._grid_bv_max = _gmax

        # Derive scene extent for SDF density: prefer BVH bounds when no build
        # volume, so contour-line spacing is proportional to object size.
        _gsize_init = (_gmax - _gmin)
        if self.build_volume:
            bbox_max = max(_gsize_init.to_numpy()) if _gsize_init.norm() > 0 else 50.0
        elif has_bounds:
            bvh_extent = scene_max_y - scene_min_y
            bbox_max = max(bvh_extent, 1.0)
        else:
            bbox_max = 50.0
        self.slice_sdf_density_nom = 60.0 / bbox_max
        # Issue #26: slice_sdf_density was hardcoded to 10.0 above regardless
        # of scene scale, while slice_sdf_density_nom (scene-size-aware) was
        # only ever used to bound the UI slider's range -- a scene much
        # larger or smaller than the constant's implicit assumption got a
        # badly mismatched initial density (contour lines far too dense or
        # sparse relative to feature size) until a user manually touched the
        # slider. Apply the nominal value as the actual starting density.
        self.slice_sdf_density = self.slice_sdf_density_nom

        # --- SDF Voxel Grid (RISC Phase 2) ---
        # The grid caches the scene's SDF so render kernels can replace
        # per-step analytic dispatch with a single trilinear sample.
        # `_grid_dirty` tracks staleness; `render()` auto-rebakes lazily.
        self.use_sdf_cache = ti.field(dtype=ti.i32, shape=())
        self._init_set(self.use_sdf_cache, 0)
        # Issue #59: Python-side persistent preference behind use_sdf_cache.
        # The GPU flag is re-derived from this on every sync_objects_to_gpu()
        # and set_render_mode() call, so an opt-in (Scene(sdf_cache=True),
        # the scene.sdf_cache property, or the controls checkbox) survives
        # scene edits and tier switches instead of being stomped back to 0.
        self._sdf_cache_pref = bool(sdf_cache)
        self._grid_dirty = True   # Phase 2: paired with _bvh_dirty
        # Grid-level edits (shell/offset/booleans/filters) applied since the
        # last bake, in order. They live only in sdf_grid: a rebake from the
        # objects discards them, so while this is non-empty the exports
        # (MarchingCubes, Voxelizer, export_step) read the grid, not the
        # objects (issue #99).
        self._grid_edits = []
        # Room baked into the grid past the objects' box for an edit that
        # grows the surface (offset, shell), so it isn't clipped at the
        # grid's edge. 0 for a plain bake.
        self._grid_pad = 0.0
        # GPU-side flag: 1 when the scene contains non-bakeable objects that
        # need the analytic BVH alongside the grid. Set in sync_objects_to_gpu.
        self.has_analytic_layer = ti.field(dtype=ti.i32, shape=())
        self._init_set(self.has_analytic_layer, 0)

        # SDF voxel grid — dense 256³ (RISC Phase 2/3 operators).
        # ti.root.pointer (sparse) is not supported on Metal/CPU backends,
        # so we use a plain dense field.
        # sdf_scratch: pre-allocated 256³ temp buffer for filter ops.
        _n = 256
        self.grid_res = (_n, _n, _n)
        self.sdf_grid    = ti.field(dtype=ti.f32, shape=self.grid_res)
        self.sdf_scratch = ti.field(dtype=ti.f32, shape=self.grid_res)
        # The grid on the CPU (bakes, edits, exports and the WGSL renderer
        # read it; the Taichi kernels read sdf_grid). See grid_store.py.
        self.grid_store = GridStore(self.sdf_grid)
        
        # --- Volumetric Field Visualization ---
        self.show_field_volumetric = ti.field(dtype=ti.i32, shape=())
        self._init_set(self.show_field_volumetric, 0)
        self.field_viz_density = ti.field(dtype=ti.f32, shape=())
        self._init_set(self.field_viz_density, 0.2)
        self.enable_field_influence = ti.field(dtype=ti.i32, shape=())
        self._init_set(self.enable_field_influence, 1)
        self.field_influence_strength = ti.field(dtype=ti.f32, shape=())
        self._init_set(self.field_influence_strength, 1.0)

        # Initialize slices
        def _init_slices():
            for i in range(self.num_slices):
                self.slices[i].data = ti.Vector([0.0, 1.0, 0.0, self.default_slice_pos])
                self.slices[i].state = 0
                self.slices[i].visuals = 1 # Show Plane by default
        self._after_alloc(_init_slices)
            
        self.selected_slice = 0

        # Uniforms field — populated each frame by sync_uniforms()
        self.uniforms = SceneUniforms.field(shape=())

        self.is_initialized = False
        self.lines_data = None
        # Accumulating boot-sequence log for show_loading() — list of
        # {"message", "detail", "progress"} dicts, newest last.
        self._boot_log = []
        # Fields allocated since the first flush become the second tree.
        self._flush_init(final=True)
        self._cell_lists_ready = True
        self.sync_objects_to_gpu()
        if self._cell_lists_pref:
            # sync_objects_to_gpu() marks the BVH dirty but doesn't rebuild
            # it — normally harmless (the next real _build_bvh() call picks
            # it up before any query can observe staleness), but candidate
            # lists were skipped during the bootstrap _build_bvh() above
            # (state _build_cell_lists' kernel depends on wasn't allocated
            # yet), so an opted-in scene needs one more real rebuild here to
            # actually populate them before Scene() returns.
            self._build_bvh()

        if self.show_controls and not self.headless:
            self._open_controls_window()

    def _after_alloc(self, fn, *args):
        """Run fn(*args) now, or — while Scene.__init__ is still allocating
        fields — queue it for _flush_init() (see the note at the top of
        __init__ on SNode-tree batching)."""
        if getattr(self, '_init_queue', None) is not None:
            self._init_queue.append((fn, args))
        else:
            fn(*args)

    def _init_set(self, field, value):
        """`field[None] = value`, deferred the same way as _after_alloc."""
        self._after_alloc(field.__setitem__, None, value)

    def _flush_init(self, final: bool):
        """Replay queued init writes in their original order. With
        final=False the queue stays active for the rest of __init__."""
        queue, self._init_queue = self._init_queue, None
        for fn, args in queue:
            fn(*args)
        if not final:
            self._init_queue = []

    # ── SDF grid baking ───────────────────────────────────────────────────────

    @ti.kernel
    def _bake_dense_pass(self):
        """Bake the full 256³ SDF grid via BVH queries."""
        res_f = ti.Vector([float(self.grid_res[0]),
                           float(self.grid_res[1]),
                           float(self.grid_res[2])])
        gmin  = self.grid_bounds_min[None]
        gsize = self.grid_size[None]
        for i, j, k in ti.ndrange(self.grid_res[0], self.grid_res[1], self.grid_res[2]):
            uvw = ti.Vector([float(i), float(j), float(k)]) / (res_f - 1.0)
            pos = gmin + uvw * gsize
            dist, _ = self.scene_sdf_with_id_bvh(pos, 0, 0.0)
            self.sdf_grid[i, j, k] = dist

    def bake_sdf_grid(self):
        """(Re)bake the SDF grid from scratch. BVH must be up to date.

        The bake kernel is traced without the IR step guard: grid edits
        (offset, shell, smoothen) read the grid as distances, and near the
        surface a twisted field is close to one while the guard's single
        1/L is not (offset(0.1) on a twist of 1.2 rad/unit grew ~0.2 with
        it). Marching through the cached grid is therefore as before phase
        3 for warped objects; analytic marching is guarded.
        """
        self._ir_guard_on = False
        try:
            self._bake_dense_pass()
        finally:
            self._ir_guard_on = True
            self.grid_store.baked()

    def _update_grid_bounds(self, pad=0.0):
        """Tighten grid_bounds to the BVH AABB before each bake, plus `pad`
        on every side (room for a grid edit that grows the surface).

        The build volume is often much larger than the geometry it contains;
        baking 256³ over the build volume wastes resolution on empty space and
        produces visible trilinear ripple artifacts on small primitives.
        Shrinking the grid to the BVH AABB (with a small inflate margin so
        sphere-tracing samples just outside the surface still get useful
        distances) recovers that resolution.

        For example_box.py: 60×25×20 build volume → ~17×7×6 BVH AABB → voxel
        size shrinks from ~0.10 to ~0.03, killing the contour-ring artifact.
        """
        if not self.objects or self.num_bvh_nodes == 0 or self.root_idx[None] < 0:
            # Fallback: no geometry → leave bounds at the build-volume defaults.
            return

        root = self.temp_nodes[self.root_idx[None]]
        b_min = root['min']
        b_max = root['max']

        # Inflate by 2 voxels worth — that's the trilinear-with-smoothstep
        # reach, so any sample point inside the BVH AABB has 8 valid grid
        # neighbours to interpolate from.  Anything larger wastes resolution.
        # Sphere-trace samples that land *outside* the grid AABB are handled
        # by sample_sdf_grid's else-branch (returns distance-to-grid-AABB), so
        # we don't need extra padding for ray entry.
        extent = b_max - b_min
        max_extent = max(float(extent.x), float(extent.y), float(extent.z), 1e-3)
        inflate = max_extent * (2.0 / 256.0) + float(pad)
        inflate_v = ti.Vector([inflate, inflate, inflate])
        b_min = b_min - inflate_v
        b_max = b_max + inflate_v

        # Clamp to the build volume (unbounded objects like infills would
        # otherwise stretch the grid without limit) -- but widened by `pad`.
        # Issue #174: clamping to the bare build volume left a part resting
        # on the plate no room below it, so an edit that grows the surface
        # (fillet, offset+, shell, smoothen+) hit the grid's bottom face and
        # corrupted the underside. The 2-voxel margin keeps the grown surface
        # off the face itself: with none, a fillet put it exactly on the
        # bottom face, where float rounding (CPU vs Metal) decided whether
        # re-distancing saw it.
        room = max_extent * (2.0 / 256.0) + float(pad) if pad > 0.0 else 0.0
        lo_bv = self._grid_bv_min - ti.Vector([room] * 3)
        hi_bv = self._grid_bv_max + ti.Vector([room] * 3)
        b_min = ti.Vector([max(float(b_min[a]), float(lo_bv[a])) for a in range(3)])
        b_max = ti.Vector([min(float(b_max[a]), float(hi_bv[a])) for a in range(3)])

        self.grid_bounds_min[None] = b_min
        self.grid_bounds_max[None] = b_max
        self.grid_size[None]       = b_max - b_min

    def _ensure_grid_clean(self, pad=0.0):
        """Rebake the SDF grid if stale. Called at the start of render().

        Phase 6: use_sdf_cache is set to 1 whenever the scene contains bakeable
        objects (see sync_objects_to_gpu), so this guard is equivalent to
        "scene has bakeable objects".  Pure analytic scenes skip the bake.
        Grid is rebaked whenever _grid_dirty is set and use_sdf_cache is enabled.
        `pad`: room past the objects' box for a grid edit (see _require_grid).
        """
        if self._grid_dirty and self.use_sdf_cache[None]:
            self._build_bvh()          # grid samples via BVH, so ensure that's fresh
            self._update_grid_bounds(pad)  # tighten grid to BVH AABB before bake
            self.bake_sdf_grid()
            self._grid_dirty = False
            self._grid_edits = []
            self._grid_pad = float(pad)

    @property
    def sdf_cache(self) -> bool:
        """Whether render kernels sample the baked 256³ SDF grid instead of
        evaluating the analytic BVH live at every sphere-trace step.

        Off by default: the grid's trilinear filtering softens sharp edges,
        which reflection/refraction rays amplify into visible fuzz, so the
        crisp analytic path is preferred for typical few-object scenes of
        standard primitives.

        Issue #59: turn this ON for scenes of many expensive loop-based
        custom primitives (each analytic call is O(n_stations), and heavily
        overlapping AABBs defeat BVH pruning) — every march step becomes a
        single O(1) trilinear grid sample, at the cost of the softened
        surface. The setting persists across scene edits and render-tier
        switches; also settable at construction via ``Scene(sdf_cache=True)``
        or interactively via the controls panel's SDF Cache checkbox.

        Note: disabling discards any voxel-op results (offset/shell/
        smoothen/booleans) whose geometry lives only in the grid.
        """
        return bool(self._sdf_cache_pref)

    @sdf_cache.setter
    def sdf_cache(self, value: bool) -> None:
        value = bool(value)
        if value == self._sdf_cache_pref and bool(self.use_sdf_cache[None]) == value:
            return
        self._sdf_cache_pref = value
        self.use_sdf_cache[None] = 1 if value else 0
        # Grid vs. analytic SDF evaluation is read every march step; RT mode
        # accumulates progressively, so restart accumulation rather than
        # blending pre-toggle and post-toggle samples (issue #7). The bake
        # itself happens lazily via _ensure_grid_clean() on the next frame
        # (_grid_dirty is still True from the last sync unless the grid was
        # already baked, in which case no rebake is needed).
        self._scene_dirty = True

    @property
    def cell_lists(self) -> bool:
        """Whether scene_sdf_with_id_bvh accelerates via per-cell candidate
        lists (issue #65 Phase C) instead of relying purely on the BVH's
        per-sample AABB culling.

        Off by default. Unlike sdf_cache, this is exact (no trilinear
        rounding) — it changes which objects get evaluated per query, never
        the returned distance's fidelity — so there's no visual-quality
        tradeoff to opt into. It's off by default anyway because it doesn't
        help every scene: TPMS-lattice-heavy scenes get ~no benefit (lattices
        are marked "always include" in every cell, since they're genuinely
        space-filling — see _cell_always_include), and it does not refit like
        the BVH does, so a scene with a FluidSystem disables it automatically
        (see _build_cell_lists). Best case is scenes with several objects
        whose BVH leaf AABBs are much larger than their actual geometry
        (Spline/Sweep/Helix/LineSegments/RevolutionSolid), especially when
        those AABBs overlap.
        """
        return bool(self._cell_lists_pref)

    @cell_lists.setter
    def cell_lists(self, value: bool) -> None:
        value = bool(value)
        if value == self._cell_lists_pref:
            return
        self._cell_lists_pref = value
        # Candidate lists are rebuilt lazily inside _build_bvh's full-rebuild
        # branch, not eagerly here — force that branch to run next time by
        # marking the BVH dirty (cheap: _build_bvh no-ops if nothing else
        # changed, but this guarantees _build_cell_lists() gets called at
        # least once with the new preference, including turning it back off
        # cleanly if it was on).
        self._bvh_dirty = True
        self._bvh_topology_dirty = True
        self._scene_dirty = True
        # Issue #82 B2: scene_sdf_with_id_bvh gates the whole candidate-list
        # block on ti.static(self._cell_lists_pref). Taichi's kernel cache
        # key is (func, instance_id, autodiff_mode) derived from TEMPLATE
        # ARGUMENTS only (kernel_impl.py) — this._cell_lists_pref is a plain
        # instance attribute, not a template arg, so flipping it here does
        # NOT invalidate or recompile any kernel that already traced
        # scene_sdf_with_id_bvh with the old value baked in. If render() has
        # already run once, this flip is a silent no-op for every
        # already-compiled kernel; it only takes effect if set before the
        # first render/precompile() call. Same contract as used_type_ids and
        # has_csg — see replace_objects().
        log.info(f"[FluidForm] cell_lists set to {value} — this only takes effect "
              f"if no kernel using scene_sdf_with_id_bvh has compiled yet "
              f"(ti.static bakes it at first trace; flipping it later is a "
              f"silent no-op on already-compiled kernels).")

    @property
    def relaxed_tracing(self) -> bool:
        """Whether the visibility pass uses auto-relaxed sphere tracing
        (issue #67, Bán & Valasek 2023) instead of plain sphere tracing.

        On by default. Each march step advances by ``omega * d`` rather than
        ``d``, with ``omega`` adapted from the field's observed local
        behaviour along the ray and clamped to [1, ``relax_omega_max``]. An
        unbounding-sphere overlap test catches overshoot and redoes that step
        unrelaxed. Measured at 21-24% fewer steps per pixel across every
        analytic-primitive and CSG-union scene in Tests/goldens/scenes.py
        (``Tests/bench_issue67_relaxed_tracing.py --goldens``).

        CSG intersection/subtraction objects are excluded from relaxation
        entirely, not merely bounded. Those two modes combine children via
        ``max(dA, dB)`` / ``max(dA, -dB)``, a distance *over*-estimator, so
        the overlap test's "unbounding ball of radius d is empty" premise
        doesn't hold there — ground-truthed via an independent analytic
        march on ``Tests/goldens/scenes.py``'s ``infill_gyroid`` (a
        Box∩Gyroid): relaxation skipped the true nearest wall entirely and
        reported the *second* one, 6.4 units deep. A percentage safety
        margin on the overlap test was tried and rejected (measured: the
        margin needed to close that gap made a TPMS scene need *more* steps
        than plain tracing). Instead, any step whose nearest object has
        ``csg_mode`` Subtraction(2) or Intersection(3) advances with
        ``omega`` pinned to 1 for that step only — verified this restores
        exactness (0 mismatches, 0.00e+00 depth delta) on every
        infill/lattice scene in the golden registry, at the cost of the
        step-count win specifically on those objects. A scene built entirely
        from such objects (most TPMS infill scenes, box-clipped) therefore
        sees **zero** step reduction — that's the guard working, not the
        mechanism failing.

        Plain (relaxation-off) tracing is not ground truth either: it drops
        54 pixels on a sparse test scene whose rays are exactly tangent to a
        box edge (true minimum distance ~1e-6, inside the hit band), which
        relaxation gets right. This is ordinary silhouette-epsilon noise
        (sub-0.05 depth disagreement), not tunneling, and remains present on
        non-CSG objects — it predates #67 and isn't something this guard
        addresses.

        Turning it off restores bit-identical pre-#67 stepping (``omega``
        pinned to 1 makes the step reduce to ``max(d, lod_min)``), which is
        the baseline the A/B benchmark compares against. Only the
        standard-mode visibility march is affected — the shadow and RT loops
        still trace unrelaxed.
        """
        return bool(self.relax_enabled[None])

    @relaxed_tracing.setter
    def relaxed_tracing(self, value: bool) -> None:
        value = bool(value)
        if value == bool(self.relax_enabled[None]):
            return
        self.relax_enabled[None] = 1 if value else 0
        # Runtime flag on an already-compiled kernel — no recompile, but RT
        # accumulation blends samples across frames, so restart it rather
        # than mixing pre- and post-toggle marches (same reasoning as
        # sdf_cache's setter).
        self._scene_dirty = True

    @ti.func
    def _safe_grid_fetch(self, idx):
        """Bounds-guarded grid fetch. Returns 100.0 for out-of-bounds."""
        val = 100.0
        if (idx.x >= 0 and idx.y >= 0 and idx.z >= 0 and
                idx.x < self.grid_res[0] and
                idx.y < self.grid_res[1] and
                idx.z < self.grid_res[2]):
            val = self.sdf_grid[idx]
        return val

    @ti.func
    def sample_sdf_grid(self, p):
        d = 0.0
        # Hoist field reads — `grid_bounds_min/max/size` are now ti.Vector.field
        # so each component access is a memory load.  Reading once per call
        # avoids 9+ redundant loads.
        gmin = self.grid_bounds_min[None]
        gmax = self.grid_bounds_max[None]
        gsize = self.grid_size[None]
        # Check bounds
        if (p.x >= gmin.x and p.x <= gmax.x and
            p.y >= gmin.y and p.y <= gmax.y and
            p.z >= gmin.z and p.z <= gmax.z):

            res_f = ti.Vector([float(self.grid_res[0]),
                               float(self.grid_res[1]),
                               float(self.grid_res[2])])
            uvw = (p - gmin) / gsize
            grid_pos = uvw * (res_f - 1.0)

            base = ti.floor(grid_pos)
            frac = grid_pos - base
            frac = frac * frac * (3.0 - 2.0 * frac)  # Smoothstep for C1 continuity
            base_i = ti.cast(base, ti.i32)

            c000 = self._safe_grid_fetch(base_i)
            c100 = self._safe_grid_fetch(base_i + ti.Vector([1, 0, 0]))
            c010 = self._safe_grid_fetch(base_i + ti.Vector([0, 1, 0]))
            c110 = self._safe_grid_fetch(base_i + ti.Vector([1, 1, 0]))
            c001 = self._safe_grid_fetch(base_i + ti.Vector([0, 0, 1]))
            c101 = self._safe_grid_fetch(base_i + ti.Vector([1, 0, 1]))
            c011 = self._safe_grid_fetch(base_i + ti.Vector([0, 1, 1]))
            c111 = self._safe_grid_fetch(base_i + ti.Vector([1, 1, 1]))

            c00 = ti.math.mix(c000, c100, frac.x)
            c10 = ti.math.mix(c010, c110, frac.x)
            c01 = ti.math.mix(c001, c101, frac.x)
            c11 = ti.math.mix(c011, c111, frac.x)

            c0 = ti.math.mix(c00, c10, frac.y)
            c1 = ti.math.mix(c01, c11, frac.y)

            d = ti.math.mix(c0, c1, frac.z)
        else:
            # Distance to bounding box
            center = (gmin + gmax) * 0.5
            extent = (gmax - gmin) * 0.5
            q = ti.abs(p - center) - extent
            d = ti.Vector([ti.max(q.x, 0.0), ti.max(q.y, 0.0), ti.max(q.z, 0.0)]).norm() + 0.1
        return d

    # ──────────────────────────────────────────────────────────────────────
    # RISC voxel operators  (Phase 3)
    # ──────────────────────────────────────────────────────────────────────
    # All operators require a baked grid (`_ensure_grid_clean()` is called
    # automatically). Each mutates `sdf_grid` in-place via a scratch copy
    # where needed (filters, booleans). The Python API methods ensure the
    # grid is clean before operating and mark it NOT dirty afterwards
    # (the grid IS the source of truth post-op).

    def _require_grid(self, edit=None, grow=0.0):
        """Ensure the grid is baked and cache is active.

        `edit` names the grid op about to run (recorded in _grid_edits after
        the bake, so a rebake here doesn't wipe it); None for a scene whose
        grid is only read, like the `other` operand of a boolean.

        `grow`: how far the op moves the surface outward. The grid is fitted
        to the objects with only a 2-voxel margin, so on a grid holding no
        edits yet it's refitted (and rebaked) with that much room. Once it
        holds edits a rebake would lose them, so a growth past the room left
        is only caught afterwards, by _check_grid_clipping (issue #99).

        Also pins the persistent sdf_cache preference on (issue #59): the
        grid is the source of truth after a voxel op, and before this a
        subsequent sync_objects_to_gpu() would silently flip use_sdf_cache
        back to 0, rendering the pre-op analytic geometry as if the op
        never happened.
        """
        if not self.use_sdf_cache[None]:
            self.use_sdf_cache[None] = 1
            self._grid_dirty = True
        self._sdf_cache_pref = True
        if not self._grid_edits and grow > self._grid_pad:
            self._grid_dirty = True    # refit with room for the growth
        if self._grid_dirty:           # (a rebake drops any edits anyway)
            self._ensure_grid_clean(pad=grow)
        if edit is not None:
            self._grid_edits.append(edit)
            self._edge_inside_before = self._grid_edge_inside_count()

    def _check_grid_clipping(self):
        """Warn when the edit just made (the last in _grid_edits) moved the
        surface out to the grid's edge, where it's cut off: more boundary
        voxels are inside than before it. Unbounded objects (infills)
        clipped to the build volume are inside there already, so they
        don't count."""
        after = self._grid_edge_inside_count()
        if after > self._edge_inside_before:
            gmin = self.grid_bounds_min[None]
            gmax = self.grid_bounds_max[None]
            log.warning(f"[Scene.{self._grid_edits[-1]}] WARNING: the edited surface reaches the edge of "
                  f"the SDF grid ({gmin.x:.3g}, {gmin.y:.3g}, {gmin.z:.3g}) to "
                  f"({gmax.x:.3g}, {gmax.y:.3g}, {gmax.z:.3g}) and is clipped there. The grid "
                  f"is fitted to the objects with room for the first growing edit only "
                  f"(offset/shell); apply the largest growth first, or before other edits.")

    def _grid_edge_inside_count(self) -> int:
        """Inside (negative) voxels on the grid's six faces."""
        return grid_ops.edge_inside_count(self.grid_store.array)

    def _grid_edit(self, fn):
        """Apply ``fn`` (NumPy array -> array) to the baked grid (grid_ops)."""
        self.grid_store.set(fn(self.grid_store.array))

    def _grid_box(self):
        """The baked grid's world-space box, as float64 arrays."""
        return self.grid_bounds()

    # --- Offset / Shell / Smoothen / Fillet ---

    def _grid_offset(self, amount):
        """Shift the isosurface by `amount` mm. Positive = grow, negative = shrink."""
        self._grid_edit(lambda g: grid_ops.offset(g, amount))

    def offset(self, mm: float):
        """Grow (positive) or shrink (negative) the baked surface by `mm`."""
        self._require_grid("offset", grow=max(float(mm), 0.0))
        self._grid_offset(mm)
        self._check_grid_clipping()
        return self

    def shell(self, thickness: float):
        """Hollow the geometry to a wall of `thickness` mm."""
        # The wall is centred on the surface, so half of it lies outside.
        self._require_grid("shell", grow=abs(float(thickness)) * 0.5)
        self._grid_shell(thickness)
        self._check_grid_clipping()
        return self

    def _grid_shell(self, thickness):
        self._grid_edit(lambda g: grid_ops.shell(g, thickness))

    def smoothen(self, mm: float):
        """Double offset (PicoGK pattern), re-distancing after each step.
        Positive mm grows then shrinks (a closing): rounds concave edges
        and fills gaps narrower than about 2*mm. Negative mm shrinks then
        grows (an opening): rounds convex edges and removes features
        thinner than about 2*|mm|."""
        self._require_grid("smoothen", grow=max(float(mm), 0.0))
        self._grid_redistance()
        self._grid_offset(mm)
        self._grid_redistance()
        self._grid_offset(-mm)
        self._check_grid_clipping()
        return self

    def fillet(self, radius: float):
        """Round convex and concave edges to `radius` via triple offset
        (-r, +2r, -r), re-distancing after each step."""
        r = float(radius)
        self._require_grid("fillet", grow=max(r, 0.0))
        self._grid_redistance()
        self._grid_offset(-r)
        self._grid_redistance()
        self._grid_offset(2.0 * r)
        self._grid_redistance()
        self._grid_offset(-r)
        self._check_grid_clipping()
        return self

    # --- Re-distancing (jump flooding) ---
    #
    # _grid_offset only shifts the field by a constant, so offsets in a row
    # cancel unless the field is made a true distance to its new zero level
    # set in between; then features smaller than the offset are gone from
    # the field and don't come back (grid_ops.redistance: jump flooding on
    # the GPU, with a SciPy fallback).

    def _grid_redistance(self):
        """Replace sdf_grid with the distance to its zero level set."""
        lo, hi = self._grid_box()
        self._grid_edit(lambda g: grid_ops.redistance(g, lo, hi))

    # --- Boolean operations (field-level) ---

    # Each scene fits its grid to its own geometry, so voxel I is a
    # different world point in each: `other` is sampled at the world
    # position of self's voxel, never by index.

    _BOOL_UNION, _BOOL_SUBTRACT, _BOOL_INTERSECT = 0, 1, 2

    def bool_add(self, other: 'Scene'):
        """Union: keep the closer surface from either scene's grid. Self's
        grid grows to cover `other` (within the build volume)."""
        other._require_grid()
        self._require_grid()
        self._grid_cover(*other.grid_bounds())
        self._require_grid("bool_add")
        self._grid_bool(other, self._BOOL_UNION)
        self._check_grid_clipping()
        return self

    def bool_subtract(self, other: 'Scene'):
        """Subtraction: carve `other` from `self`."""
        other._require_grid()
        self._require_grid("bool_subtract")
        self._grid_bool(other, self._BOOL_SUBTRACT)
        self._check_grid_clipping()
        return self

    def bool_intersect(self, other: 'Scene'):
        """Intersection: keep only the overlap region."""
        other._require_grid()
        self._require_grid("bool_intersect")
        self._grid_bool(other, self._BOOL_INTERSECT)
        self._check_grid_clipping()
        return self

    def _grid_cover(self, lo, hi):
        """Grow the grid's box to take in [lo, hi] too, clamped to the build
        volume widened by the grid's edit room (_grid_pad, issue #174). A
        fresh bake is redone over the new box; a grid with edits is
        resampled into it (its edits aren't in the objects)."""
        old_lo, old_hi = self.grid_bounds()
        pad = float(getattr(self, "_grid_pad", 0.0))
        bv_lo = np.array([self._grid_bv_min[a] for a in range(3)], dtype=np.float64) - pad
        bv_hi = np.array([self._grid_bv_max[a] for a in range(3)], dtype=np.float64) + pad
        new_lo = np.maximum(np.minimum(old_lo, lo), bv_lo)
        new_hi = np.minimum(np.maximum(old_hi, hi), bv_hi)
        if np.all(new_lo >= old_lo) and np.all(new_hi <= old_hi):
            return
        if self._grid_edits:
            self._grid_resample(ti.Vector(list(new_lo)), ti.Vector(list(new_hi)))
        else:
            self.grid_bounds_min[None] = ti.Vector(list(new_lo))
            self.grid_bounds_max[None] = ti.Vector(list(new_hi))
            self.grid_size[None] = ti.Vector(list(new_hi - new_lo))
            self.bake_sdf_grid()

    def _grid_resample(self, lo, hi):
        """Move the grid to the box [lo, hi], resampling what it holds."""
        lo = np.asarray([float(x) for x in lo], np.float64)
        hi = np.asarray([float(x) for x in hi], np.float64)
        old_lo, old_hi = self._grid_box()
        self._grid_edit(lambda g: grid_ops.resample(g, old_lo, old_hi, lo, hi))
        self.grid_bounds_min[None] = ti.Vector(list(lo))
        self.grid_bounds_max[None] = ti.Vector(list(hi))
        self.grid_size[None] = ti.Vector(list(hi - lo))

    def _grid_bool(self, other, op):
        """Combine `other`'s grid into self's, voxel by world position.
        Outside other's grid, other's lookup is the distance to its
        box (positive), so self is left alone there for every op but
        intersect, which clears it."""
        o_lo, o_hi = other.grid_bounds()
        lo, hi = self._grid_box()
        o_grid = other.grid_store.array
        self._grid_edit(lambda g: grid_ops.boolean(g, lo, hi, o_grid, o_lo, o_hi, op))

    # --- Spatial filters (Gaussian, Mean, Median) ---

    def gaussian(self, sigma: float = 1.0):
        """3D Gaussian blur (separable) on the SDF grid.
        `sigma` is in voxels (not mm). Kernel radius = ceil(3*sigma)."""
        self._require_grid("gaussian")
        self._grid_edit(lambda g: grid_ops.gaussian(g, sigma))
        return self

    def mean(self, radius: int = 1):
        """3D box-average filter. `radius` is in voxels."""
        self._require_grid("mean")
        self._grid_edit(lambda g: grid_ops.mean(g, radius))
        return self

    def median(self, radius: int = 1):
        """3D median filter. `radius` is in voxels."""
        self._require_grid("median")
        self._grid_edit(lambda g: grid_ops.median(g, radius))
        return self

    # ──────────────────────────────────────────────────────────────────────
    # RISC query API  (Phase 5)
    # ──────────────────────────────────────────────────────────────────────
    # Public Python methods backed by the voxel grid (when available) or
    # the analytic BVH fallback. Return plain Python values (not Taichi
    # fields) so they're easy to use in scripts and tools.

    def ray_cast(self, origin, direction, max_dist: float = 5000.0):
        """Cast a ray into the scene and return a dict (hit, point, normal, obj_id, depth).

        Parameters
        ----------
        origin    : 3-tuple or ti.Vector — ray origin in world space.
        direction : 3-tuple or ti.Vector — ray direction (will be normalised).
        max_dist  : float — maximum travel distance.

        Returns
        -------
        dict with keys:
          hit    : bool  — True if a surface was reached.
          point  : tuple — (x, y, z) hit position.
          normal : tuple — (nx, ny, nz) surface normal at hit.
          obj_id : int   — index into self.objects (-1 if miss).
          depth  : float — distance from origin to hit.

        Sphere-traced on the WGSL renderer's scene (it needs wgpu, like ``render_image``).
        """
        from . import viewer
        from .ir import wgsl_run
        from .ir.from_scene import wgsl_inputs
        why = None if wgsl_run.available() else "no wgpu adapter"
        why = why or viewer.unsupported(self)
        if why is not None:
            raise RuntimeError(f"the WGSL renderer can't trace this scene ({why})")
        o = np.array([float(origin[0]), float(origin[1]), float(origin[2])], np.float64)
        d = np.array([float(direction[0]), float(direction[1]), float(direction[2])], np.float64)
        d /= np.linalg.norm(d)
        self.sync_objects_to_gpu()
        ws = wgsl_inputs(self)[0]
        depth, obj = ws.trace_ray(o, d, t_max=float(max_dist))
        if obj < 0 or depth < 0:
            return {'hit': False, 'point': None, 'normal': None, 'obj_id': -1, 'depth': float(max_dist)}
        p = o + d * depth
        h = 1e-3
        stencil = np.array([p + e * h for e in (np.eye(3)[0], -np.eye(3)[0], np.eye(3)[1], -np.eye(3)[1],
                                                np.eye(3)[2], -np.eye(3)[2])], np.float32)
        v = ws.evaluate(stencil)[0].astype(np.float64)
        n = np.array([v[0] - v[1], v[2] - v[3], v[4] - v[5]])
        n = n / (np.linalg.norm(n) or 1.0)
        if obj >= len(self.objects):
            # a baked grid stands in for the grid-backed objects: the hit belongs to
            # whichever of them has the surface at this point
            best, obj = np.inf, -1
            for k, o in enumerate(self.objects):
                try:
                    from .ir import numpy_eval
                    d_o = abs(float(numpy_eval.evaluate(o.to_ir(), p[None, :])[0]))
                except Exception:                                  # noqa: BLE001 (no NumPy form: skip it)
                    continue
                if d_o < best:
                    best, obj = d_o, k
        return {'hit': True, 'point': tuple(float(x) for x in p), 'normal': tuple(float(x) for x in n),
                'obj_id': int(obj), 'depth': float(depth)}


    def closest_point(self, point):
        """Find the closest surface point to `point`.

        Parameters
        ----------
        point : 3-tuple or ti.Vector — query position in world space.

        Returns
        -------
        dict with keys:
          point  : tuple — (x, y, z) closest surface point.
          normal : tuple — (nx, ny, nz) surface normal at that point.
          dist   : float — signed distance from query to surface.
          obj_id : int   — index into self.objects.
        """
        self._build_bvh()
        self._ensure_grid_clean()
        p = ti.Vector([float(point[0]), float(point[1]), float(point[2])])
        result = ti.Vector.field(3, dtype=ti.f32, shape=3)  # [closest_pt, normal, (obj_id, dist, 0)]
        self._closest_point_kernel(p, result)
        cp = result[0].to_numpy()
        n  = result[1].to_numpy()
        meta = result[2].to_numpy()
        return {
            'point': tuple(cp),
            'normal': tuple(n),
            'dist': float(meta[1]),
            'obj_id': int(meta[0]),
        }

    @ti.kernel
    def _closest_point_kernel(self, p: ti.math.vec3, result: ti.template()):
        d, obj_id = self.scene_sdf_with_id_bvh(p, 0, 0.0)
        n = ti.Vector([0.0, 1.0, 0.0])
        if obj_id >= 0:
            n = self.get_normal_optimized(p, obj_id)
        # Project from p along -n by distance d to reach surface
        cp = p - n * d
        result[0] = cp
        result[1] = n
        result[2] = ti.Vector([float(obj_id), d, 0.0])

    def surface_normal(self, point):
        """Compute the surface normal at `point`.

        Parameters
        ----------
        point : 3-tuple or ti.Vector — position in world space (ideally on
                or near a surface).

        Returns
        -------
        tuple — (nx, ny, nz) normalised surface normal.
        """
        self._build_bvh()
        p = ti.Vector([float(point[0]), float(point[1]), float(point[2])])
        result = ti.Vector.field(3, dtype=ti.f32, shape=2)  # [normal, (obj_id, 0, 0)]
        self._surface_normal_kernel(p, result)
        n = result[0].to_numpy()
        return tuple(n)

    @ti.kernel
    def _surface_normal_kernel(self, p: ti.math.vec3, result: ti.template()):
        _, obj_id = self.scene_sdf_with_id_bvh(p, 0, 0.0)
        n = ti.Vector([0.0, 1.0, 0.0])
        if obj_id >= 0:
            n = self.get_normal_optimized(p, obj_id)
        result[0] = n
        result[1] = ti.Vector([float(obj_id), 0.0, 0.0])

    @property
    def has_analytic_objects(self) -> bool:
        """True when any scene object is non-bakeable (fluids, references,
        fine-period TPMS, meshes). Phase 2 uses this to decide whether the
        render inner loop needs the analytic BVH fallback on top of the
        voxel grid sample."""
        return any(not getattr(obj, 'bakeable', True) for obj in self.objects)

    def replace_objects(self, new_objects):
        """Swap the scene's object list and re-upload to GPU.

        Cheap when the *set* of primitive types is unchanged — only obj_buffer
        and the BVH rebuild. If a new primitive type appears, that does NOT
        by itself force a recompile: used_type_ids is a plain instance
        attribute wrapped in ti.static(N in self.used_type_ids) at each
        dispatch site, and Taichi's kernel cache key is derived from template
        arguments only, not instance attributes (kernel_impl.py). So a kernel
        that already traced with the old used_type_ids keeps that baked
        frozenset; a primitive type added afterward will not get a dispatch
        branch until the process starts fresh (or the kernel is re-templated
        with used_type_ids as an explicit ti.template() arg, which it is
        not). Same contract as cell_lists — see its setter.
        """
        new_ids, has_csg = _compute_scene_type_info(new_objects)
        if new_ids != self.used_type_ids:
            log.info(f"[FluidForm] used_type_ids changed {sorted(self.used_type_ids)} → "
                  f"{sorted(new_ids)} — new types will not be renderable by "
                  f"already-compiled kernels in this process (ti.static bakes "
                  f"used_type_ids at first trace).")
            self.used_type_ids = new_ids
        self.has_csg = has_csg
        self.objects = list(new_objects)
        self.point_clouds = [o for o in self.objects if isinstance(o, PointCloud)]
        self.fluid_systems = [o for o in self.objects if isinstance(o, FluidSystem)]
        self.grid_objects = _collect_grid_objects(self.objects)
        self._grid_objects_have_custom_material = _grid_objects_have_custom_material(self.grid_objects)
        self._build_ir_entries()
        self.sync_objects_to_gpu()

    def add_object(self, obj):
        """Append an object to the scene and sync it to the GPU.

        Raises ValueError at capacity — sync_objects_to_gpu() would otherwise
        silently truncate the extra object rather than upload it.
        """
        if len(self.objects) >= self.max_objects:
            raise ValueError(f"Scene is full (max {self.max_objects} objects)")
        self.replace_objects(self.objects + [obj])

    def remove_object(self, index: int):
        """Remove the object at `index` and sync the scene to the GPU."""
        new_objects = list(self.objects)
        new_objects.pop(index)
        self.replace_objects(new_objects)
        if self.picked_object_id == index:
            self.picked_object_id = -1
            self.picked_object = None
        elif self.picked_object_id > index:
            self.picked_object_id -= 1

    def replace_object(self, index: int, obj):
        """Swap the object at `index` for `obj` and sync the scene to the GPU."""
        new_objects = list(self.objects)
        new_objects[index] = obj
        self.replace_objects(new_objects)

    def sync_objects_to_gpu(self):
        self._bvh_dirty  = True
        self._bvh_topology_dirty = True  # Phase 20: object set/bounds changed, force a full rebuild
        self._grid_dirty = True
        # Phase 8: signal render() to restart RT accumulation gracefully.
        # render() will clear buffers and reset to stride=4 on the next frame
        # rather than clearing here (which would wipe samples mid-composite).
        self._scene_dirty = True
        n = min(len(self.objects), self.max_objects)
        self.num_objects[None] = n
        self._sync_ir_params()

        # Phase 21 (#38): stage every per-object field into NumPy arrays here —
        # pure Python/CPU work, no device round-trips — and upload them all to
        # obj_buffer with a single bulk kernel launch (_upload_obj_buffer)
        # after this loop. This replaces what used to be ~20-30 individual
        # Python-scope Taichi field writes per object (self.obj_buffer[i].x =
        # ...), each of which is its own device round-trip: ~1000-1500 round
        # trips per sync at 50 objects, now a single kernel launch.
        # type_id/aux_type_id default to -1 (matches the previous "no match ->
        # -1" fallback below); everything else defaults to zero.
        a_type_id         = np.full(n, -1, dtype=np.int32)
        a_center           = np.zeros((n, 3), dtype=np.float32)
        a_orientation       = np.zeros((n, 4), dtype=np.float32)
        a_params            = np.zeros((n, 4), dtype=np.float32)
        a_mat_color         = np.zeros((n, 3), dtype=np.float32)
        a_mat_alpha         = np.zeros(n, dtype=np.float32)
        a_mat_metallic      = np.zeros(n, dtype=np.float32)
        a_mat_roughness     = np.zeros(n, dtype=np.float32)
        a_mat_ior           = np.zeros(n, dtype=np.float32)
        a_mat_diffusivity   = np.zeros(n, dtype=np.float32)
        a_mat_emissivity    = np.zeros(n, dtype=np.float32)
        a_mat_radiance      = np.zeros((n, 3), dtype=np.float32)
        a_mat_coat          = np.zeros((n, 2), dtype=np.float32)   # coat, coat_roughness
        a_is_ref            = np.zeros(n, dtype=np.int32)
        a_is_enabled        = np.zeros(n, dtype=np.int32)
        a_csg_mode          = np.zeros(n, dtype=np.int32)
        a_csg_k             = np.zeros(n, dtype=np.float32)
        a_aux_type_id       = np.full(n, -1, dtype=np.int32)
        a_aux_params        = np.zeros((n, 4), dtype=np.float32)
        a_aux_center        = np.zeros((n, 3), dtype=np.float32)
        a_aux_orientation   = np.zeros((n, 4), dtype=np.float32)

        for i in range(n):
            obj = self.objects[i]
            c = getattr(obj, 'center', ti.Vector([0.0, 0.0, 0.0]))
            a_center[i] = (float(c[0]), float(c[1]), float(c[2]))
            if hasattr(obj, 'orientation'):
                a_orientation[i] = (float(obj.orientation[0]), float(obj.orientation[1]), float(obj.orientation[2]), float(obj.orientation[3]))
            else:
                a_orientation[i] = (0.0, 0.0, 0.0, 1.0)

            a_mat_color[i]       = (float(obj.material.color[0]), float(obj.material.color[1]), float(obj.material.color[2]))
            a_mat_alpha[i]       = float(obj.material.alpha)
            a_mat_metallic[i]    = float(obj.material.metallic)
            a_mat_roughness[i]   = float(obj.material.roughness)
            a_mat_ior[i]         = float(obj.material.ior)
            a_mat_diffusivity[i] = float(obj.material.diffusivity)
            a_mat_emissivity[i]  = float(obj.material.emissivity)
            a_mat_radiance[i]    = (float(obj.material.radiance[0]), float(obj.material.radiance[1]), float(obj.material.radiance[2]))
            a_mat_coat[i]        = (float(obj.material.coat), float(obj.material.coat_roughness))
            a_is_ref[i]     = 1 if isinstance(obj, References) else 0
            a_is_enabled[i] = 1 if getattr(obj, 'enabled', True) else 0

            # CSG Sync
            #
            # obj_buffer stores exactly one base primitive + one aux operand
            # + one CSG mode per object, so a boolean tree deeper than one
            # op (or an aux operand that is itself CSG-composed) can't be
            # encoded here and would silently render wrong. Composing such
            # an object's .SDF closure (GeometryObject.union/subtraction/
            # intersection) flags this via self._csg_sync_error rather than
            # raising at composition time, since deep .SDF composition is
            # itself correct and used directly by callers that never sync
            # to a Scene. This is where that deferred check actually fires.
            rerouted = self._ir_rerouted(obj)
            if _ir_rerouted(obj) and not rerouted:
                log.warning(
                    f"[FluidForm] {obj.display_name} was composed after this scene "
                    f"collected its objects; only its last CSG op renders. Re-create "
                    f"the scene (or call replace_objects before its first render) to "
                    f"render the whole composition.")
            sync_error = getattr(obj, '_csg_sync_error', None)
            if sync_error and not rerouted:  # rerouted: its .SDF has the whole tree
                raise ValueError(sync_error)

            a_csg_mode[i] = obj.csg_type + (_IR_CSG_MODE_OFFSET if rerouted else 0)
            a_csg_k[i]    = 0.0 if rerouted else obj.csg_k

            if obj.csg_other and not rerouted:
                aux = obj.csg_other
                aux_c = getattr(aux, 'center', ti.Vector([0.0, 0.0, 0.0]))
                a_aux_center[i] = (float(aux_c[0]), float(aux_c[1]), float(aux_c[2]))
                if hasattr(aux, 'orientation'):
                     a_aux_orientation[i] = (float(aux.orientation[0]), float(aux.orientation[1]), float(aux.orientation[2]), float(aux.orientation[3]))
                else:
                     a_aux_orientation[i] = (0.0, 0.0, 0.0, 1.0)

                aux_name = aux.__class__.__name__
                if _is_grid_backed(aux):
                    # Grid-backed class, or a closure-wrapped object (tile/
                    # twist/as_surface/... — see _is_grid_backed) — dispatch
                    # via type_id=33 instead of any analytic branch below.
                    aux_grid_idx = self.grid_objects.index(aux)
                    a_aux_type_id[i] = 33
                    a_aux_params[i] = self._ir_type33_params(aux_grid_idx)
                elif aux_name == 'Box':
                    a_aux_type_id[i] = 0
                    a_aux_params[i] = (float(aux.bounds[0]), float(aux.bounds[1]), float(aux.bounds[2]), 0.0)
                elif aux_name == 'Sphere':
                    a_aux_type_id[i] = 1
                    a_aux_params[i] = (aux.radius, 0.0, 0.0, 0.0)
                elif aux_name == 'Gyroid':
                    a_aux_type_id[i] = 3
                    a_aux_params[i] = (aux.period, aux.thickness, _lattice_mode_param(aux), float(aux.coord_type))
                elif aux_name == 'SchwarzP':
                    a_aux_type_id[i] = 4
                    a_aux_params[i] = (aux.period, aux.thickness, _lattice_mode_param(aux), float(aux.coord_type))
                elif aux_name == 'SchwarzD':
                    a_aux_type_id[i] = 5
                    a_aux_params[i] = (aux.period, aux.thickness, _lattice_mode_param(aux), float(aux.coord_type))
                elif aux_name == 'GridLattice':
                    a_aux_type_id[i] = 6
                    a_aux_params[i] = (aux.period, aux.thickness, float(aux.grid_type_id), float(aux.coord_type))
                elif aux_name == 'Lidinoid':
                    a_aux_type_id[i] = 7
                    a_aux_params[i] = (aux.period, aux.thickness, _lattice_mode_param(aux), float(aux.coord_type))
                elif aux_name == 'Neovius':
                    a_aux_type_id[i] = 8
                    a_aux_params[i] = (aux.period, aux.thickness, _lattice_mode_param(aux), float(aux.coord_type))
                elif aux_name == 'FischerKoch':
                    a_aux_type_id[i] = 29
                    a_aux_params[i] = (aux.period, aux.thickness, _lattice_mode_param(aux), float(aux.coord_type))
                elif aux_name == 'SplitP':
                    a_aux_type_id[i] = 30
                    a_aux_params[i] = (aux.period, aux.thickness, _lattice_mode_param(aux), float(aux.coord_type))
                elif aux_name == 'GyroidShell':
                    a_aux_type_id[i] = 31
                    a_aux_params[i] = (aux.period, aux.thickness, 0.0, float(aux.coord_type))
                elif aux_name == 'Pipe':
                    a_aux_type_id[i] = 14
                    a_aux_params[i] = (aux.height, aux.radius, aux.thickness, 0.0)
                elif aux_name == 'Torus':
                    a_aux_type_id[i] = 10
                    a_aux_params[i] = (float(aux.tx), float(aux.ty), 0.0, 0.0)
                elif aux_name == 'Cone':
                    a_aux_type_id[i] = 12
                    a_aux_params[i] = (float(aux.r1), float(aux.r2), float(aux.h), 0.0)
                elif aux_name == 'Thread':
                    a_aux_type_id[i] = 9
                    a_aux_params[i] = _thread_params(aux)
                elif aux_name == 'Helix':
                    a_aux_type_id[i] = 13
                    a_aux_params[i] = (float(aux.radius), float(aux.height), float(aux.pitch), float(aux.thickness))
                elif aux_name == 'Pyramid':
                    a_aux_type_id[i] = 15
                    a_aux_params[i] = (float(aux.h), float(aux.base), 0.0, 0.0)
                elif aux_name == 'RoundedBox':
                    a_aux_type_id[i] = 16
                    a_aux_params[i] = (float(aux.bounds[0]), float(aux.bounds[1]), float(aux.bounds[2]), float(aux.radius))
                elif aux_name == 'Ellipsoid':
                    a_aux_type_id[i] = 17
                    a_aux_params[i] = (float(aux.radii[0]), float(aux.radii[1]), float(aux.radii[2]), 0.0)
                elif aux_name == 'HexPrism':
                    a_aux_type_id[i] = 18
                    a_aux_params[i] = (float(aux.radius), float(aux.height), 0.0, 0.0)
                elif aux_name == 'Octahedron':
                    a_aux_type_id[i] = 19
                    a_aux_params[i] = (float(aux.size), 0.0, 0.0, 0.0)
                elif aux_name == 'RoundedCylinder':
                    a_aux_type_id[i] = 20
                    a_aux_params[i] = (float(aux.radius), float(aux.rounding), float(aux.height), 0.0)
                elif aux_name == 'Link':
                    a_aux_type_id[i] = 21
                    a_aux_params[i] = (float(aux.length), float(aux.ring_r), float(aux.tube_r), 0.0)
                elif aux_name == 'TriangularPrism':
                    a_aux_type_id[i] = 22
                    a_aux_params[i] = (float(aux.base_radius), float(aux.height), 0.0, 0.0)
                elif aux_name == 'CutSphere':
                    a_aux_type_id[i] = 23
                    a_aux_params[i] = (float(aux.radius), float(aux.cut_height), 0.0, 0.0)
                elif aux_name == 'CutHollowSphere':
                    a_aux_type_id[i] = 24
                    a_aux_params[i] = (float(aux.radius), float(aux.cut_height), float(aux.thickness), 0.0)
                elif aux_name == 'SolidAngle':
                    a_aux_type_id[i] = 25
                    a_aux_params[i] = (float(aux.radius), float(aux.half_angle), 0.0, 0.0)
                elif aux_name == 'RoundCone':
                    a_aux_type_id[i] = 26
                    a_aux_params[i] = (float(aux.r1), float(aux.r2), float(aux.height), 0.0)
                elif aux_name == 'DeathStar':
                    a_aux_type_id[i] = 27
                    a_aux_params[i] = (float(aux.ra), float(aux.rb), float(aux.d), 0.0)
                elif aux_name == 'Vesica':
                    a_aux_type_id[i] = 28
                    a_aux_params[i] = (float(aux.r), float(aux.d), 0.0, 0.0)

            name = obj.__class__.__name__
            if _is_grid_backed(obj) and (rerouted or not _ir_rerouted(obj)):
                # See the aux branch above for why this check comes first.
                grid_idx = self.grid_objects.index(obj)
                a_type_id[i] = 33
                a_params[i] = self._ir_type33_params(grid_idx)
            elif name == 'Box':
                a_type_id[i] = 0
                a_params[i] = (float(obj.bounds[0]), float(obj.bounds[1]), float(obj.bounds[2]), 0.0)
            elif name == 'Sphere':
                a_type_id[i] = 1
                a_params[i] = (obj.radius, 0.0, 0.0, 0.0)
            elif name == 'Cylinder':
                a_type_id[i] = 2
                a_params[i] = (obj.radius, obj.height, 0.0, 0.0)
            elif name == 'Gyroid':
                a_type_id[i] = 3
                a_params[i] = (obj.period, obj.thickness, _lattice_mode_param(obj), float(obj.coord_type))
            elif name == 'SchwarzP':
                a_type_id[i] = 4
                a_params[i] = (obj.period, obj.thickness, _lattice_mode_param(obj), float(obj.coord_type))
            elif name == 'SchwarzD':
                a_type_id[i] = 5
                a_params[i] = (obj.period, obj.thickness, _lattice_mode_param(obj), float(obj.coord_type))
            elif name == 'GridLattice':
                a_type_id[i] = 6
                a_params[i] = (obj.period, obj.thickness, float(obj.grid_type_id), float(obj.coord_type))
            elif name == 'Lidinoid':
                a_type_id[i] = 7
                a_params[i] = (obj.period, obj.thickness, _lattice_mode_param(obj), float(obj.coord_type))
            elif name == 'Neovius':
                a_type_id[i] = 8
                a_params[i] = (obj.period, obj.thickness, _lattice_mode_param(obj), float(obj.coord_type))
            elif name == 'FischerKoch':
                a_type_id[i] = 29
                a_params[i] = (obj.period, obj.thickness, _lattice_mode_param(obj), float(obj.coord_type))
            elif name == 'SplitP':
                a_type_id[i] = 30
                a_params[i] = (obj.period, obj.thickness, _lattice_mode_param(obj), float(obj.coord_type))
            elif name == 'GyroidShell':
                a_type_id[i] = 31
                a_params[i] = (obj.period, obj.thickness, 0.0, float(obj.coord_type))
            elif name == 'Pipe':
                a_type_id[i] = 14
                a_params[i] = (obj.height, obj.radius, obj.thickness, 0.0)
            elif name == 'Thread':
                # type_id 9: [±major_r, ±half_len, pitch, taper_r] — signs carry
                # internal/Whitworth flags, see _thread_params.
                # obj.bounds is already set to (major_r, half_len, major_r) for BVH
                a_type_id[i] = 9
                a_params[i]  = _thread_params(obj)
            elif name == 'Torus':
                a_type_id[i] = 10
                a_params[i] = (float(obj.tx), float(obj.ty), 0.0, 0.0)
            elif name == 'Cone':
                a_type_id[i] = 12
                a_params[i] = (float(obj.r1), float(obj.r2), float(obj.h), 0.0)
            elif name == 'Helix':
                a_type_id[i] = 13
                a_params[i] = (float(obj.radius), float(obj.height), float(obj.pitch), float(obj.thickness))
            elif name == 'Pyramid':
                a_type_id[i] = 15
                a_params[i] = (float(obj.h), float(obj.base), 0.0, 0.0)
            elif name == 'RoundedBox':
                a_type_id[i] = 16
                a_params[i] = (float(obj.bounds[0]), float(obj.bounds[1]), float(obj.bounds[2]), float(obj.radius))
            elif name == 'Ellipsoid':
                a_type_id[i] = 17
                a_params[i] = (float(obj.radii[0]), float(obj.radii[1]), float(obj.radii[2]), 0.0)
            elif name == 'HexPrism':
                a_type_id[i] = 18
                a_params[i] = (float(obj.radius), float(obj.height), 0.0, 0.0)
            elif name == 'Octahedron':
                a_type_id[i] = 19
                a_params[i] = (float(obj.size), 0.0, 0.0, 0.0)
            elif name == 'RoundedCylinder':
                a_type_id[i] = 20
                a_params[i] = (float(obj.radius), float(obj.rounding), float(obj.height), 0.0)
            elif name == 'Link':
                a_type_id[i] = 21
                a_params[i] = (float(obj.length), float(obj.ring_r), float(obj.tube_r), 0.0)
            elif name == 'TriangularPrism':
                a_type_id[i] = 22
                a_params[i] = (float(obj.base_radius), float(obj.height), 0.0, 0.0)
            elif name == 'CutSphere':
                a_type_id[i] = 23
                a_params[i] = (float(obj.radius), float(obj.cut_height), 0.0, 0.0)
            elif name == 'CutHollowSphere':
                a_type_id[i] = 24
                a_params[i] = (float(obj.radius), float(obj.cut_height), float(obj.thickness), 0.0)
            elif name == 'SolidAngle':
                a_type_id[i] = 25
                a_params[i] = (float(obj.radius), float(obj.half_angle), 0.0, 0.0)
            elif name == 'RoundCone':
                a_type_id[i] = 26
                a_params[i] = (float(obj.r1), float(obj.r2), float(obj.height), 0.0)
            elif name == 'DeathStar':
                a_type_id[i] = 27
                a_params[i] = (float(obj.ra), float(obj.rb), float(obj.d), 0.0)
            elif name == 'Vesica':
                a_type_id[i] = 28
                a_params[i] = (float(obj.r), float(obj.d), 0.0, 0.0)
            elif name == 'FluidSystem':
                # Phase 11: Fluid metaball SDF — type_id 32.
                # params.x = index into self.fluid_systems (for ti.static unroll dispatch)
                # params.y = particle radius (informational; AABB inflation reference)
                fluid_idx = self.fluid_systems.index(obj)
                a_type_id[i] = 32
                a_params[i] = (float(fluid_idx), float(obj.radius), 0.0, 0.0)
            else:
                # Default or fallback
                a_type_id[i] = -1
                a_params[i] = (0.0, 0.0, 0.0, 0.0)

        # Single bulk kernel launch replaces the O(N * fields) Python-scope
        # writes this loop used to do directly against obj_buffer.
        if n > 0:
            self._upload_obj_buffer(
                n, a_type_id, a_center, a_orientation, a_params,
                a_mat_color, a_mat_alpha, a_mat_metallic, a_mat_roughness,
                a_mat_ior, a_mat_diffusivity, a_mat_emissivity, a_mat_radiance, a_mat_coat,
                a_is_ref, a_is_enabled, a_csg_mode, a_csg_k,
                a_aux_type_id, a_aux_params, a_aux_center, a_aux_orientation,
            )

        # has_analytic_layer tells render kernels whether to supplement the
        # grid sample with the analytic BVH (needed when non-bakeable
        # refs/meshes/fluids are present).
        has_analytic = self.has_analytic_objects
        self.has_analytic_layer[None] = 1 if has_analytic else 0
        # Default OFF: both render tiers trace reflection/refraction rays,
        # which amplify the SDF cache's trilinear-rounded box edges and
        # lattice ripples into visibly fuzzy surfaces — the analytic path's
        # crisp microfacets are preferred for typical few-object scenes.
        # Issue #59: but this is a preference, not a hardcoded 0 — scenes
        # with many expensive loop-based custom primitives opt in via
        # Scene(sdf_cache=True) / scene.sdf_cache = True / the controls
        # checkbox to turn every march step into an O(1) grid sample, and
        # that choice must survive scene edits. _grid_dirty was set above,
        # so _ensure_grid_clean() rebakes lazily on the next frame.
        self.use_sdf_cache[None] = 1 if self._sdf_cache_pref else 0
        self.sync_overhang_mask()

        # PointCloud objects render via gui_scene.particles(...) — a separate
        # draw path that never touches obj_buffer/evaluate_primitive, so the
        # is_enabled flag set above has no effect on them by itself. Rebuild
        # the concatenated particle buffer (filtering out disabled clouds)
        # every sync so toggling one live actually hides its points.
        self._prepare_point_clouds()

    def sync_overhang_mask(self):
        """Upload which objects the overhang overlay checks: the printed
        ones (an object's `printed` attribute, true by default). Call after
        changing one; sync_objects_to_gpu() calls it too."""
        skip = np.zeros(self.max_objects, dtype=np.int32)
        for i, obj in enumerate(self.objects[:self.max_objects]):
            skip[i] = 0 if getattr(obj, "printed", True) else 1
        self.overhang_skip.from_numpy(skip)

    @contextlib.contextmanager
    def printed_only(self):
        """Within this block, only the printed objects are enabled: objects
        with `printed = False` (fluids, references to the part...) are
        disabled, then re-enabled on exit. For whatever samples the scene
        SDF to make or check the print: overhang analysis, mesh export.
        Costs two sync_objects_to_gpu() calls when anything is left out.

        With grid edits pending (shell, offset...) it leaves the objects
        alone and warns: the edited grid holds every object as it was
        baked, so it can't leave one out, and the syncs would mark the grid
        for a rebake that discards the edits (issue #99)."""
        skipped = [o for o in self.objects
                   if not getattr(o, "printed", True) and getattr(o, "enabled", True)]
        if skipped and self._grid_edits:
            log.warning(f"[Scene] WARNING: grid edits ({', '.join(dict.fromkeys(self._grid_edits))}) "
                  f"hold every object, so {len(skipped)} unprinted object(s) can't be left "
                  f"out: {', '.join(type(o).__name__ for o in skipped)}.")
            skipped = []
        for o in skipped:
            o.enabled = False
        if skipped:
            self.sync_objects_to_gpu()
        try:
            yield
        finally:
            for o in skipped:
                o.enabled = True
            if skipped:
                self.sync_objects_to_gpu()

    @ti.kernel
    def _upload_obj_buffer(
        self,
        n: ti.i32,
        type_id: ti.types.ndarray(),
        center: ti.types.ndarray(),
        orientation: ti.types.ndarray(),
        params: ti.types.ndarray(),
        mat_color: ti.types.ndarray(),
        mat_alpha: ti.types.ndarray(),
        mat_metallic: ti.types.ndarray(),
        mat_roughness: ti.types.ndarray(),
        mat_ior: ti.types.ndarray(),
        mat_diffusivity: ti.types.ndarray(),
        mat_emissivity: ti.types.ndarray(),
        mat_radiance: ti.types.ndarray(),
        mat_coat: ti.types.ndarray(),
        is_ref: ti.types.ndarray(),
        is_enabled: ti.types.ndarray(),
        csg_mode: ti.types.ndarray(),
        csg_k: ti.types.ndarray(),
        aux_type_id: ti.types.ndarray(),
        aux_params: ti.types.ndarray(),
        aux_center: ti.types.ndarray(),
        aux_orientation: ti.types.ndarray(),
    ):
        """Phase 21 (#38): bulk-scatter staged NumPy object data into
        obj_buffer with one kernel launch, instead of O(N * fields)
        Python-scope field writes (each its own device round-trip)."""
        for i in range(n):
            self.obj_buffer[i].type_id = type_id[i]
            self.obj_buffer[i].center = ti.Vector([center[i, 0], center[i, 1], center[i, 2]])
            self.obj_buffer[i].orientation = ti.Vector([orientation[i, 0], orientation[i, 1], orientation[i, 2], orientation[i, 3]])
            self.obj_buffer[i].params = ti.Vector([params[i, 0], params[i, 1], params[i, 2], params[i, 3]])
            self.obj_buffer[i].material.color = ti.Vector([mat_color[i, 0], mat_color[i, 1], mat_color[i, 2]])
            self.obj_buffer[i].material.alpha = mat_alpha[i]
            self.obj_buffer[i].material.metallic = mat_metallic[i]
            self.obj_buffer[i].material.roughness = mat_roughness[i]
            self.obj_buffer[i].material.ior = mat_ior[i]
            self.obj_buffer[i].material.diffusivity = mat_diffusivity[i]
            self.obj_buffer[i].material.emissivity = mat_emissivity[i]
            self.obj_buffer[i].material.radiance = ti.Vector([mat_radiance[i, 0], mat_radiance[i, 1], mat_radiance[i, 2]])
            self.obj_buffer[i].material.coat = mat_coat[i, 0]
            self.obj_buffer[i].material.coat_roughness = mat_coat[i, 1]
            self.obj_buffer[i].is_ref = is_ref[i]
            self.obj_buffer[i].is_enabled = is_enabled[i]
            self.obj_buffer[i].csg_mode = csg_mode[i]
            self.obj_buffer[i].csg_k = csg_k[i]
            self.obj_buffer[i].aux_type_id = aux_type_id[i]
            self.obj_buffer[i].aux_params = ti.Vector([aux_params[i, 0], aux_params[i, 1], aux_params[i, 2], aux_params[i, 3]])
            self.obj_buffer[i].aux_center = ti.Vector([aux_center[i, 0], aux_center[i, 1], aux_center[i, 2]])
            self.obj_buffer[i].aux_orientation = ti.Vector([aux_orientation[i, 0], aux_orientation[i, 1], aux_orientation[i, 2], aux_orientation[i, 3]])

    def sync_materials(self):
        """Phase 21 (#38): cheap material-only sync for live editing (Material
        tab slider drags). Bulk-uploads just the `material` struct fields via
        a single kernel launch — unlike sync_objects_to_gpu() it does NOT
        touch type_id/params/center/csg/aux_* (geometry/topology), and
        crucially does NOT set _bvh_dirty / _bvh_topology_dirty / _grid_dirty:
        a material edit never moves geometry, so neither the BVH (bounds
        unchanged) nor the RISC SDF-cache grid (which stores distances only,
        never material) need to be rebuilt.

        It DOES set _scene_dirty so the RT path tracer restarts accumulation
        on the next frame — the new color/roughness/etc. must show up in the
        path-traced image (see the _scene_dirty comment in
        sync_objects_to_gpu for why this is handled as a flag rather than
        clearing accumulation buffers here).
        """
        self._scene_dirty = True
        n = min(len(self.objects), self.max_objects)
        if n == 0:
            return

        a_mat_color       = np.zeros((n, 3), dtype=np.float32)
        a_mat_alpha        = np.zeros(n, dtype=np.float32)
        a_mat_metallic     = np.zeros(n, dtype=np.float32)
        a_mat_roughness    = np.zeros(n, dtype=np.float32)
        a_mat_ior          = np.zeros(n, dtype=np.float32)
        a_mat_diffusivity  = np.zeros(n, dtype=np.float32)
        a_mat_emissivity   = np.zeros(n, dtype=np.float32)
        a_mat_radiance     = np.zeros((n, 3), dtype=np.float32)
        a_mat_coat         = np.zeros((n, 2), dtype=np.float32)    # coat, coat_roughness

        for i in range(n):
            obj = self.objects[i]
            a_mat_color[i]       = (float(obj.material.color[0]), float(obj.material.color[1]), float(obj.material.color[2]))
            a_mat_alpha[i]       = float(obj.material.alpha)
            a_mat_metallic[i]    = float(obj.material.metallic)
            a_mat_roughness[i]   = float(obj.material.roughness)
            a_mat_ior[i]         = float(obj.material.ior)
            a_mat_diffusivity[i] = float(obj.material.diffusivity)
            a_mat_emissivity[i]  = float(obj.material.emissivity)
            a_mat_radiance[i]    = (float(obj.material.radiance[0]), float(obj.material.radiance[1]), float(obj.material.radiance[2]))
            a_mat_coat[i]        = (float(obj.material.coat), float(obj.material.coat_roughness))

        self._upload_materials(
            n, a_mat_color, a_mat_alpha, a_mat_metallic, a_mat_roughness,
            a_mat_ior, a_mat_diffusivity, a_mat_emissivity, a_mat_radiance, a_mat_coat,
        )

    @ti.kernel
    def _upload_materials(
        self,
        n: ti.i32,
        mat_color: ti.types.ndarray(),
        mat_alpha: ti.types.ndarray(),
        mat_metallic: ti.types.ndarray(),
        mat_roughness: ti.types.ndarray(),
        mat_ior: ti.types.ndarray(),
        mat_diffusivity: ti.types.ndarray(),
        mat_emissivity: ti.types.ndarray(),
        mat_radiance: ti.types.ndarray(),
        mat_coat: ti.types.ndarray(),
    ):
        """Phase 21 (#38): bulk-scatter only the material struct fields into
        obj_buffer — the cheap path used by sync_materials()."""
        for i in range(n):
            self.obj_buffer[i].material.color = ti.Vector([mat_color[i, 0], mat_color[i, 1], mat_color[i, 2]])
            self.obj_buffer[i].material.alpha = mat_alpha[i]
            self.obj_buffer[i].material.metallic = mat_metallic[i]
            self.obj_buffer[i].material.roughness = mat_roughness[i]
            self.obj_buffer[i].material.ior = mat_ior[i]
            self.obj_buffer[i].material.diffusivity = mat_diffusivity[i]
            self.obj_buffer[i].material.emissivity = mat_emissivity[i]
            self.obj_buffer[i].material.radiance = ti.Vector([mat_radiance[i, 0], mat_radiance[i, 1], mat_radiance[i, 2]])
            self.obj_buffer[i].material.coat = mat_coat[i, 0]
            self.obj_buffer[i].material.coat_roughness = mat_coat[i, 1]

    def _prepare_point_clouds(self):
        if not self.point_clouds:
            return

        active_clouds = [pc for pc in self.point_clouds if getattr(pc, 'enabled', True)]

        total_particles = 0
        for pc in active_clouds:
            _, _, count = pc.get_active_particles()
            total_particles += count

        if total_particles > 0:
            self.particle_vertices = ti.Vector.field(3, dtype=ti.f32, shape=total_particles)
            self.particle_colors = ti.Vector.field(3, dtype=ti.f32, shape=total_particles)

            offset = 0
            for pc in active_clouds:
                points, colors, count = pc.get_active_particles()
                if points is not None and count > 0:
                    self._copy_particles(self.particle_vertices, self.particle_colors, points, colors, offset, count)
                    offset += count
        else:
            # All point clouds disabled (or none had active particles) —
            # clear any stale buffer from a previous sync so gui_scene.particles
            # (gated on `self.particle_vertices is not None`) stops drawing.
            self.particle_vertices = None
            self.particle_colors = None

    @ti.kernel
    def _copy_particles(self, dest_pos: ti.template(), dest_col: ti.template(), src_pos: ti.template(), src_col: ti.template(), offset: ti.i32, count: ti.i32):
        for i in range(count):
            dest_pos[offset + i] = src_pos[i]
            dest_col[offset + i] = src_col[i]

    # ── Phase 12: Fluid Particle → SDF Export ────────────────────────────────

    @ti.kernel
    def _fluid_sdf_to_freeze_grid(self, fluid_idx: ti.i32,
                                   b_min_v: ti.types.vector(3, ti.f32),
                                   b_max_v: ti.types.vector(3, ti.f32)):
        """Sample fluid metaball SDF into the pre-allocated _freeze_grid (128³).

        Using a class-level kernel avoids Taichi JIT recompilation on every
        freeze_fluid() call; the first call compiles once and subsequent calls
        reuse the compiled kernel.
        """
        if ti.static(len(self.fluid_systems) > 0):
            res_f = float(self._FREEZE_RES - 1)
            for I in ti.grouped(self._freeze_grid):
                uvw = ti.cast(I, ti.f32) / res_f
                pos = b_min_v + uvw * (b_max_v - b_min_v)
                d   = 1e10
                for fi in ti.static(range(len(self.fluid_systems))):
                    if fluid_idx == fi:
                        d = self.fluid_systems[fi].SDF(pos)
                self._freeze_grid[I] = d

    def freeze_fluid(self, fluid_system, filename=None, resolution=128, bounds=None):
        """Freeze a FluidSystem's current particle state into a static STL mesh.

        Evaluates `fluid_system.SDF(p)` over a dense voxel grid, extracts the
        isosurface at level 0 via marching cubes, and optionally writes an STL.

        Parameters
        ----------
        fluid_system : FluidSystem
            The fluid object whose current particle positions will be frozen.
            The spatial hash must have been built at least once (i.e. the
            simulation must have started).  Call ``fluid_system.grid.build(...)``
            beforehand if needed.
        filename : str or None
            Output STL path.  Pass ``None`` to skip writing (mesh is returned).
        resolution : int
            Voxel grid resolution per axis (default 128).  Higher values give
            finer surface detail at O(resolution³) cost.
        bounds : tuple((x0,y0,z0),(x1,y1,z1)) or None
            World-space bounding box for the sampling domain.  When ``None``,
            computed automatically from the current particle positions padded
            by ``radius + 0.5`` (smooth-union reach).

        Returns
        -------
        trimesh.Trimesh or None
            The extracted mesh on success.  Returns ``None`` when no
            particles are active or no isosurface is found.
        """
        import numpy as np
        try:
            import trimesh as _trimesh
            from skimage import measure as _measure
        except ImportError as exc:
            raise ImportError(
                "freeze_fluid requires 'trimesh' and 'scikit-image'.  "
                "Install them with: pip install trimesh scikit-image"
            ) from exc

        n = int(fluid_system.count)
        if n == 0:
            log.warning("[freeze_fluid] No active particles — nothing to freeze.")
            return None

        # ── Determine sampling bounds ─────────────────────────────────────
        if bounds is not None:
            b_min = np.array(bounds[0], dtype=np.float32)
            b_max = np.array(bounds[1], dtype=np.float32)
        else:
            pos_np   = fluid_system.positions[:n]
            inflate  = float(fluid_system.radius) + 0.5
            b_min    = pos_np.min(axis=0) - inflate
            b_max    = pos_np.max(axis=0) + inflate

        log.info(f"[freeze_fluid] Sampling {n} particles at resolution={resolution}³ …")

        # ── Sample fluid SDF into a grid ─────────────────────────────────
        b_min_v = ti.Vector(b_min.tolist())
        b_max_v = ti.Vector(b_max.tolist())

        if resolution == self._FREEZE_RES and fluid_system in self.fluid_systems:
            # Fast path: reuse the pre-allocated class-level field and kernel.
            # Compiled once on first call; no JIT overhead on subsequent calls.
            fluid_idx = self.fluid_systems.index(fluid_system)
            self._fluid_sdf_to_freeze_grid(fluid_idx, b_min_v, b_max_v)
            ti.sync()
            grid_data = self._freeze_grid.to_numpy()
        else:
            # Slow path: allocate a custom-resolution field.
            # This triggers a one-time JIT compilation per unique resolution.
            temp_grid = ti.field(dtype=ti.f32,
                                 shape=(resolution, resolution, resolution))

            @ti.kernel
            def _sample_fluid_grid(b_min_k: ti.types.vector(3, ti.f32),
                                   b_max_k: ti.types.vector(3, ti.f32)):
                for I in ti.grouped(temp_grid):
                    uvw = ti.cast(I, ti.f32) / (resolution - 1.0)
                    pos = b_min_k + uvw * (b_max_k - b_min_k)
                    temp_grid[I] = fluid_system.SDF(pos)

            _sample_fluid_grid(b_min_v, b_max_v)
            ti.sync()
            grid_data = temp_grid.to_numpy()

        # ── Marching cubes at the zero isocontour ─────────────────────────
        try:
            verts, faces, normals, _ = _measure.marching_cubes(
                grid_data, level=0.0)
        except ValueError:
            log.warning("[freeze_fluid] No isosurface found at level 0.0.")
            return None

        # Transform vertex indices back to world space
        size = b_max - b_min
        step = size / (resolution - 1)
        verts_world = verts * step + b_min

        mesh = _trimesh.Trimesh(vertices=verts_world, faces=faces,
                                vertex_normals=normals)

        # ── Watertightness advisory ───────────────────────────────────────
        if not mesh.is_watertight:
            log.warning("[freeze_fluid] WARNING: exported mesh is not watertight. "
                  "Particles near the sampling boundary may create open edges. "
                  "Consider enlarging the sampling bounds.")

        n_tris = len(faces)
        if filename:
            mesh.export(filename)
            log.info(f"[freeze_fluid] Exported {n_tris:,} triangles → {filename}")
        else:
            log.info(f"[freeze_fluid] Mesh ready ({n_tris:,} triangles). "
                  "Pass filename= to write STL.")

        return mesh

    # ── Phase 13: STEP / BREP Export ─────────────────────────────────────────

    def export_step(self, path: str, resolution: int = 128,
                    analytic: bool | None = None) -> bool:
        """Export the scene to a STEP (.step / .stp) file.

        Two export strategies are available:

        **Analytic path** (``analytic=True`` or auto-detected)
          Writes exact B-Rep geometry (centre and orientation applied) for
          scenes composed entirely of unmodified ``Box``, ``Sphere``, and
          ``Cylinder`` primitives.  No external dependencies required.
          CSG-combined/deformed objects and unsupported primitive types are
          skipped and named in a ``[StepWriter] SKIPPED`` line.

        Grid-level edits (``shell``, ``offset``, ``bool_*``, filters …)
        live only in the baked SDF grid, which the analytic writer can't
        read: while any are pending the default picks the tessellated
        path, which meshes the grid. Forcing ``analytic=True`` then warns
        that they're left out.

        **Tessellated path** (``analytic=False``)
          Meshes the scene with marching cubes (``MarchingCubes.mesh_scene``,
          the same mesh ``export_sdf_to_stl`` writes) and writes it as
          faceted B-rep solids: one planar face per triangle, one solid per
          body, cavities (e.g. from ``shell``) as voids. Exact to the mesh,
          not to the SDF; raise ``resolution`` for finer facets. CAD tools
          import each triangle as a face, so a dense mesh is slow to open
          (OpenCascade: minutes at ~60k triangles); for printing, export
          STL instead. Requires ``trimesh`` and ``scikit-image``.

        When ``analytic=None`` (default), the analytic path is used if
        *all* objects in the scene are supported primitives and there are
        no grid edits; otherwise the tessellated path is attempted.

        Parameters
        ----------
        path       : str   — output file path (e.g. ``"scene.step"``).
        resolution : int   — voxel resolution for the tessellated path (default 128).
        analytic   : bool or None — force analytic (True), tessellated (False),
                     or auto-detect (None).

        Returns
        -------
        bool — True only if a STEP file with at least one solid was written.
        """
        from .step_writer import write_scene_step, step_unsupported_reason

        # Class name alone isn't enough: a Box with a subtraction() is still
        # a Box, but the analytic writer can only emit the bare primitive.
        all_supported = all(
            step_unsupported_reason(obj) is None
            for obj in self.objects if getattr(obj, "enabled", True)
        )

        use_analytic = analytic if analytic is not None else (all_supported and not self._grid_edits)

        if use_analytic:
            if self._grid_edits:
                # The analytic writer emits the objects; the edits are only
                # in sdf_grid (the tessellated path meshes that).
                log.warning(f"[export_step] WARNING: grid edits "
                      f"({', '.join(dict.fromkeys(self._grid_edits))}) are not "
                      f"exported — the file holds the geometry from before them.")
            # write_scene_step names anything it skips.
            ok = write_scene_step(self.objects, path, name=self.name or "Scene")
            if not ok:
                log.warning("[export_step] No supported primitives found — nothing written.")
            return ok

        # ── Tessellated path (issue #175) ─────────────────────────────────
        try:
            import trimesh as _trimesh  # noqa: F401
            from skimage import measure as _measure  # noqa: F401
        except ImportError:
            raise ImportError(
                "export_step tessellated path requires 'trimesh' and "
                "'scikit-image'.  Install them, or use analytic=True for "
                "scenes composed only of Box/Sphere/Cylinder primitives."
            )

        from .marching_cubes import MarchingCubes
        from .step_writer import write_mesh_step
        mesh = MarchingCubes.mesh_scene(self, resolution)
        if mesh is None:
            log.warning("[export_step] MarchingCubes produced no mesh — nothing written.")
            return False
        ok = write_mesh_step(mesh, path, name=self.name or "Scene")
        if not ok:
            log.warning("[export_step] The mesh has no closed bodies — nothing written.")
        return ok

    # -------------------------------------------------------------------------
    # Phase 14: Image-Based Lighting (HDRI)
    # -------------------------------------------------------------------------

    def load_hdri(self, path: str) -> None:
        """Load an equirectangular HDRI/LDR image and upload it to the GPU.

        Supports any format readable by imageio (including .hdr, .exr) or PIL
        (.jpg, .png, .tiff, …).  The image is resampled to the fixed internal
        resolution (1024 × 512) and stored in ``hdri_pixels``.  After the call,
        ``hdri_enabled`` is set to 1 so rendering automatically picks it up.

        HDR/EXR files (float32, values may exceed 1.0) are preserved in linear
        light — their high-dynamic-range values are never clipped.  LDR images
        (8- or 16-bit integer, e.g. PNG/JPEG) are normalised to [0, 1] and
        decoded from sRGB to linear, since the renderer treats the texture as
        linear light and gamma-encodes the final image itself (issue #134).
        """
        import numpy as np

        raw_dtype = None
        img = None
        try:
            import imageio
            raw = imageio.imread(path)
            raw_dtype = raw.dtype
            img = np.asarray(raw, dtype=np.float32)
        except ImportError:
            pass

        if img is None:
            try:
                from PIL import Image as _PIL
                raw = _PIL.open(path).convert("RGB")
                raw_dtype = np.array(raw).dtype
                img = np.asarray(raw, dtype=np.float32)
            except ImportError:
                raise RuntimeError(
                    "[load_hdri] Install 'imageio' (for HDR/EXR) or 'Pillow' "
                    "(for LDR) to load HDRI images."
                )

        # LDR (8/16-bit integer) images: normalise to [0, 1], then decode
        # from sRGB — otherwise the output gamma encode is applied on top of
        # the file's own, washing the sky out (issue #134). Float HDR/EXR
        # images are already linear and unbounded, so they are left untouched.
        ldr = raw_dtype is not None and np.issubdtype(np.dtype(raw_dtype), np.integer)
        if ldr:
            full_scale = np.iinfo(raw_dtype).max
            # Pillow < 10.1 loads 16-bit greyscale PNGs as int32 ("I" mode),
            # so the dtype overstates the range; real images are at most 16-bit.
            if full_scale > 65535 and img.max() <= 65535:
                full_scale = 65535
            img = img / float(full_scale)

        # Ensure (H, W, 3)
        if img.ndim == 2:
            img = np.stack([img, img, img], axis=-1)
        elif img.shape[2] > 3:
            img = img[:, :, :3]
        if ldr:
            img = _srgb_to_linear(img)   # before resampling, so it blends linear light
        img = img.astype(np.float32)

        h_src, w_src = img.shape[:2]
        if h_src != self._HDRI_H or w_src != self._HDRI_W:
            # Bilinear resize that preserves HDR values (no uint8 clipping).
            # Uses scipy.ndimage if available; falls back to numpy nearest-neighbour.
            try:
                from scipy.ndimage import zoom
                zy = self._HDRI_H / h_src
                zx = self._HDRI_W / w_src
                img = zoom(img, (zy, zx, 1.0), order=1).astype(np.float32)
            except ImportError:
                # Nearest-neighbour — HDR values preserved, no clipping
                ys = (np.arange(self._HDRI_H) * h_src / self._HDRI_H).astype(np.int32)
                xs = (np.arange(self._HDRI_W) * w_src / self._HDRI_W).astype(np.int32)
                img = img[np.ix_(ys, xs)]

        img = np.ascontiguousarray(img, dtype=np.float32)

        # hdri_pixels is [x, y] = [col, row]; img is [row, col, 3] — transpose
        self.hdri_pixels.from_numpy(np.ascontiguousarray(np.transpose(img, (1, 0, 2))))
        self.hdri_image = img            # (H, W, 3), as the WGSL renderer takes it (ir.from_scene)
        self._view_dirty = True
        self.hdri_enabled[None] = 1
        self._hdri_loaded = True
        log.info(f"[load_hdri] Loaded '{path}' → {self._HDRI_W}×{self._HDRI_H} HDRI texture.")

    # -------------------------------------------------------------------------
    # Reference image overlay
    # -------------------------------------------------------------------------

    def import_reference_image(self, path: str) -> None:
        """Load an image and display it as a picture-in-picture overlay on
        top of the rendered view — useful for tracing a profile or matching
        a material against a source image while modelling.

        Adjust placement with ``ref_image_scale`` (size), ``ref_image_offset``
        (``[x, y]`` pixels from the bottom-left margin) and ``ref_image_opacity``
        (blend strength), or via the "Reference" tab in the controls window.
        Toggle visibility with ``show_ref_image``.

        Note: Taichi GGUI (1.7.4) has no widget for displaying an arbitrary
        image in a sub-window, so this composites the image directly into
        the display buffer each frame (see ``_composite_reference_image``)
        rather than opening a separate floating window.

        Raises ``FileNotFoundError`` if ``path`` doesn't exist.
        """
        import os
        import numpy as np

        log.info(f"Importing reference image from: {path}")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Reference image not found: {path}")

        img = None
        try:
            import imageio
            raw = imageio.imread(path)
            img = np.asarray(raw, dtype=np.float32)
            if np.asarray(raw).dtype == np.uint8:
                img = img / 255.0
        except ImportError:
            pass

        if img is None:
            try:
                from PIL import Image as _PIL
                raw = _PIL.open(path).convert("RGBA")
                img = np.asarray(raw, dtype=np.float32) / 255.0
            except ImportError as e:
                raise ImportError(
                    "import_reference_image needs 'imageio' or 'Pillow'") from e

        # Ensure (H, W, 4) RGBA in [0, 1]
        if img.ndim == 2:
            img = np.stack([img, img, img], axis=-1)
        h, w, c = img.shape
        if c == 1:
            img = np.repeat(img, 3, axis=-1)
            c = 3
        if c == 3:
            img = np.dstack((img, np.ones((h, w), dtype=np.float32)))
        elif c > 4:
            img = img[:, :, :4]
        img = np.ascontiguousarray(img, dtype=np.float32)

        self.ref_image_pixels = ti.Vector.ndarray(4, dtype=ti.f32, shape=(h, w))
        self.ref_image_pixels.from_numpy(img)
        self.ref_image_h = h
        self.ref_image_w = w
        self.ref_image_scale = 1.0
        self.ref_image_offset = [0.0, 0.0]
        self.show_ref_image = True
        log.info(f"Imported reference image: {path} ({w}×{h})")

    def clear_reference_image(self) -> None:
        """Remove the loaded reference image and hide the overlay."""
        self.ref_image_pixels = None
        self.ref_image_w = 0
        self.ref_image_h = 0
        self.show_ref_image = False


    def clear_hdri(self) -> None:
        """Disable the HDRI map and revert to the solid background colour.

        Also resets ``hdri_exposure`` to 1.0 so the next ``load_hdri`` call
        starts from a neutral exposure rather than inheriting a previous setting.
        """
        self.hdri_enabled[None] = 0
        self.hdri_exposure[None] = 1.0

    def set_skylight(self, color=None, intensity=None, enabled=None) -> None:
        """Configure the diffuse-ambient skylight fill.

        The skylight is a constant, omnidirectional ambient term added to
        every shaded pixel.  Independent of the HDRI: when HDRI is off it is
        the only source of indirect lighting; when HDRI is on it stacks as a
        gentle base lift so shadow areas still read.

        Parameters
        ----------
        color : sequence of 3 floats, optional
            Linear-space RGB tint of the skylight.  Default is a soft cool
            gray ``(0.55, 0.62, 0.72)``.
        intensity : float, optional
            Multiplier on ``color``.  0.0 disables the contribution; 1.0 gives
            full-intensity flat lighting.  Default 0.40.
        enabled : bool, optional
            Hard on/off switch.  Equivalent to setting intensity to 0 but
            preserves the configured colour/intensity for later toggling.
        """
        self._view_dirty = True          # the WGSL window re-reads its Taichi-held settings
        if color is not None:
            self.skylight_color[None] = ti.Vector([float(color[0]),
                                                    float(color[1]),
                                                    float(color[2])])
        if intensity is not None:
            self.skylight_intensity[None] = float(max(intensity, 0.0))
        if enabled is not None:
            self.skylight_enabled[None] = 1 if enabled else 0

    @ti.kernel
    def _reduce_particle_aabb(self, pos: ti.template(), n: ti.i32):
        """Phase 22 (#40): GPU-side min/max reduction over live particles.
        Component-wise ti.atomic_min/max on a Vector.field element is
        supported by Taichi 1.7.4 (verified standalone). Caller must only
        invoke this when n > 0 — with n == 0 the loop body never runs and
        _fluid_aabb is left at its 1e10/-1e10 sentinel init, which would be
        a degenerate (min > max) box if read back as-is."""
        self._fluid_aabb[0] = ti.Vector([1e10, 1e10, 1e10])
        self._fluid_aabb[1] = ti.Vector([-1e10, -1e10, -1e10])
        for i in range(n):
            ti.atomic_min(self._fluid_aabb[0], pos[i])
            ti.atomic_max(self._fluid_aabb[1], pos[i])

    def _compute_fluid_aabb(self, obj):
        """Phase 22 (#40): FluidSystem particle AABB via GPU reduction
        (_reduce_particle_aabb) instead of obj.pos.to_numpy()[:n], which
        copied the entire max_particles buffer GPU->CPU (with a forced
        device sync) every frame the fluid is unpaused, only to slice it
        down to the live n particles and reduce to 6 floats on the CPU.
        Read-back here is 2 vec3s (24 bytes). Returns (pmin, pmax) tuples
        already inflated by the metaball smooth-union reach, matching the
        old NumPy computation's semantics (including the n == 0 placeholder
        box fallback)."""
        n = int(obj.num_particles[None])
        # metaball smooth-union reach ≈ radius + smoothing k (0.35)
        inflate = float(obj.radius) + 0.35
        if n > 0:
            self._reduce_particle_aabb(obj.pos, n)
            raw_min = self._fluid_aabb[0]
            raw_max = self._fluid_aabb[1]
            pmin = (raw_min[0] - inflate, raw_min[1] - inflate, raw_min[2] - inflate)
            pmax = (raw_max[0] + inflate, raw_max[1] + inflate, raw_max[2] + inflate)
        else:
            pmin = (-1.0, -1.0, -1.0)
            pmax = (1.0, 1.0, 1.0)
        return pmin, pmax

    def _unbounded_fallback_aabb_np(self):
        """Sentinel world-space (min, max) numpy arrays for a BVH leaf with
        no finite bound — the scene's build volume if one exists, else a
        large sentinel box. Used for objects with no grid AABB at all and
        for GeometryObject.aabb_hint() returning None (unbounded — TPMS
        lattices, or a type with no derived bound yet; see issue #66)."""
        bv = getattr(self, 'build_volume', None)
        bv_size = getattr(bv, 'size_val', None) if bv is not None else None
        bv_center = getattr(bv, 'center_val', None) if bv is not None else None
        if bv_size is not None:
            half = np.array([float(bv_size[0]), float(bv_size[1]), float(bv_size[2])]) * 0.5
            cen = (np.array([float(bv_center[0]), float(bv_center[1]), float(bv_center[2])])
                   if bv_center is not None else np.zeros(3))
        else:
            half = np.array([1.0e4, 1.0e4, 1.0e4])
            cen = np.zeros(3)
        return cen - half, cen + half

    def _build_bvh(self):
        """BVH construction via cost-weighted sweep SAH (issue #59), with a
        longest-axis-median fallback for depth-capped/degenerate splits —
        see _build_bvh_recursive. N ≤ max_objects=128, so the O(N² log N)
        worst-case sweep is sub-millisecond Python work per full rebuild.

        Phase 20: when only FluidSystem particle positions changed since the
        last full rebuild (_bvh_topology_dirty is False), refits bounds
        bottom-up in place instead — see _can_refit()/_refit_bvh().
        """
        if not self._bvh_dirty:
            return
        if not self.objects:
            self.num_bvh_nodes = 0
            self.bvh_node_count[None] = 0
            self.root_idx[None] = -1
            # Scene just emptied out — a stale use_cell_lists=1 from a prior
            # non-empty build would otherwise leave the query path trusting a
            # cell_domain/candidate table that no longer corresponds to any
            # object in obj_buffer.
            self.use_cell_lists[None] = 0
            return

        if self._can_refit():
            self._refit_bvh()
            self._bvh_dirty = False
            return

        obj_aabbs = []
        for i, obj in enumerate(self.objects):
            # Issue #59: per-object evaluation-cost weight for the SAH split.
            cost_w = _estimate_sdf_cost(obj)
            # Phase 11: FluidSystem AABB from live particle positions.
            if isinstance(obj, FluidSystem):
                pmin, pmax = self._compute_fluid_aabb(obj)
                obj_aabbs.append({
                    'min': ti.Vector([float(pmin[0]), float(pmin[1]), float(pmin[2])]),
                    'max': ti.Vector([float(pmax[0]), float(pmax[1]), float(pmax[2])]),
                    'id': i,
                    'cost': cost_w,
                    # The inflate in _compute_fluid_aabb is a heuristic reach
                    # for a chain of smooth-min metaballs, not a proven bound —
                    # fine for the point cull, not for ray culling.
                    'unbounded': True,
                })
                continue

            wmin, wmax, unbounded = self._object_leaf_aabb(obj)

            obj_aabbs.append({
                'min': ti.Vector([float(wmin[0]), float(wmin[1]), float(wmin[2])]),
                'max': ti.Vector([float(wmax[0]), float(wmax[1]), float(wmax[2])]),
                'id': i,
                'cost': cost_w,
                'unbounded': bool(unbounded),
                # Explicit bounds certify the zero set only. A scaled field
                # can be smaller than box distance outside this enclosure.
                'point_unsafe': self._object_point_bound_unsafe(obj),
            })

        # Clear and rebuild
        self.temp_nodes = []
        root_idx = self._build_bvh_recursive(obj_aabbs)
        self.root_idx[None] = root_idx

        # Flatten to Taichi fields — Phase 21 (#38): stage into NumPy arrays
        # here (pure Python/CPU work) and upload with a single bulk kernel
        # launch below, instead of 5 Python-scope Taichi field writes per
        # node (each its own device round-trip — up to ~255 nodes per full
        # rebuild, i.e. up to ~1275 round-trips before this change).
        self.num_bvh_nodes = len(self.temp_nodes)
        nb = self.num_bvh_nodes
        self.bvh_node_count[None] = nb
        if nb > 0:
            b_min_arr    = np.zeros((nb, 3), dtype=np.float32)
            b_max_arr    = np.zeros((nb, 3), dtype=np.float32)
            b_left_arr   = np.zeros(nb, dtype=np.int32)
            b_right_arr  = np.zeros(nb, dtype=np.int32)
            b_obj_id_arr = np.zeros(nb, dtype=np.int32)
            b_flags_arr  = np.zeros(nb, dtype=np.int32)
            for i, node in enumerate(self.temp_nodes):
                nmin, nmax = node['min'], node['max']
                b_min_arr[i]    = (float(nmin[0]), float(nmin[1]), float(nmin[2]))
                b_max_arr[i]    = (float(nmax[0]), float(nmax[1]), float(nmax[2]))
                b_left_arr[i]   = node['left']
                b_right_arr[i]  = node['right']
                b_obj_id_arr[i] = node['id']
                b_flags_arr[i]  = ((BVH_FLAG_UNBOUNDED if node['unbounded'] else 0)
                                   | (BVH_FLAG_POINT_UNSAFE if node.get('point_unsafe', False) else 0))
            self._upload_bvh_nodes(nb, b_min_arr, b_max_arr, b_left_arr, b_right_arr,
                                   b_obj_id_arr, b_flags_arr)

        # Phase 20: cache parent pointers + leaf-node-per-object lookup so a
        # future fluid-only frame can refit instead of rebuilding. The node
        # struct itself carries no parent field (GPU side never needs one);
        # this is Python-side bookkeeping only, rebuilt every full rebuild.
        self._bvh_parent = [-1] * len(self.temp_nodes)
        self._bvh_leaf_of_obj = {}
        for i, node in enumerate(self.temp_nodes):
            if node['left'] >= 0:
                self._bvh_parent[node['left']] = i
            if node['right'] >= 0:
                self._bvh_parent[node['right']] = i
            if node['id'] >= 0:
                self._bvh_leaf_of_obj[node['id']] = i

        self._bvh_dirty = False
        self._bvh_topology_dirty = False

        self._build_cell_lists()

    def _build_ir_entries(self):
        """One _IREntry per IR-built grid object (None for the others), with
        consecutive slot ranges in `self.ir_params`, (re)allocated when the
        layout outgrows it. Kernels already traced keep the layout they saw,
        the same contract as `grid_objects` itself (see replace_objects)."""
        self._ir_entries, self._ir_entry_of, offset = [], {}, 0
        self._ir_groups, group_of = [], {}
        for obj in self.grid_objects:
            entry = None
            built = getattr(obj, '_ir_built', None)
            if built is not None and built():
                entry = _IREntry(obj, offset)
                offset += entry.size
                self._ir_entry_of[id(obj)] = entry
                if entry.live:
                    # Live entries of one structure (and guard kind) share
                    # one compiled block; each reads its own slot range.
                    gkey = (entry.key, entry.guarded, entry.twist_point)
                    if gkey not in group_of:
                        group_of[gkey] = len(self._ir_groups)
                        self._ir_groups.append(entry)
                    entry.group = group_of[gkey]
            self._ir_entries.append(entry)
        if self.ir_params is None or self.ir_params.shape[0] < max(offset, 1):
            self.ir_params = ti.field(ti.f32, shape=max(offset, 1))

    def _sync_ir_params(self):
        """Upload every live IR entry's current values (one transfer)."""
        buf = None
        for entry in self._ir_entries:
            if entry is None or not entry.live:
                continue
            current = entry.current_values()
            if current is None:
                continue
            values, entry.bounds = current
            if buf is None:
                buf = self.ir_params.to_numpy()
            buf[entry.offset:entry.offset + len(values)] = values
        if buf is not None:
            self.ir_params.from_numpy(buf)

    def _ir_grid_entry(self, gi):
        return self._ir_entries[gi] if gi < len(self._ir_entries) else None

    def _ir_live(self, gi) -> bool:
        entry = self._ir_grid_entry(gi)
        return entry is not None and entry.live

    def _ir_group_sdf(self, grp):
        """Trace time: share group grp's structure as f(p, base), reading
        self.ir_params from a run-time base (params.y)."""
        from .ir import taichi_lower
        return taichi_lower.lower_shared(self._ir_groups[grp].tree, self.ir_params)

    def _ir_type33_params(self, grid_idx):
        """obj_buffer params for a type_id 33 object: (grid index, slot base,
        share group + 1, 0); base and group are 0 unless it is live."""
        entry = self._ir_grid_entry(grid_idx)
        if entry is None or not entry.live:
            return (float(grid_idx), 0.0, 0.0, 0.0)
        return (float(grid_idx), float(entry.offset), float(entry.group + 1), 0.0)

    # Read while a kernel is traced: False only while bake_sdf_grid traces
    # its kernel (see there).
    _ir_guard_on = True

    def _ir_group_guard(self, grp):
        """Trace time: (guarded, per-point twist, guard slot past base, twist
        axis, same-axis depth, per-twist axes or ()) for share group grp. A per-point twist is the root, so its
        PARAMS come first: k at base, pivot at base + 1..3."""
        e = self._ir_groups[grp]
        on = self._ir_guard_on and e.guarded
        from .ir import analysis
        same_axis = e.twist_point and analysis.twist_chain(e.tree) is not None
        depth = len(analysis.twist_chain(e.tree)) if same_axis else 1
        # Twists about different axes: each one's axis, outermost first.
        axes = tuple(t.axis for t in analysis.warp_chain(e.tree)) if e.twist_point and not same_axis else ()
        return (on, on and e.twist_point, e.n_params, e.tree.axis if e.twist_point else 0, depth, axes)

    def _ir_frozen_guard(self, gi):
        """Trace time, for a non-live IR entry: (enabled, lo, hi, margin,
        inv_l) from the same attributes its `.SDF` bakes now. A tuple even
        when off, since kernels can't test `is None`."""
        entry = self._ir_grid_entry(gi)
        g = None
        if self._ir_guard_on and entry is not None and not entry.live:
            g = _ir_guard_values(entry.obj.to_ir())
        return (False,) + _IR_GUARD_OFF if g is None else (True,) + g

    def _ir_rerouted(self, obj):
        """_ir_rerouted, for objects this scene collected as grid objects:
        one composed into that state afterwards keeps its obj_buffer CSG
        encoding until replace_objects() re-collects (see sync)."""
        return _ir_rerouted(obj) and any(g is obj for g in self.grid_objects)

    def _bounds_hint(self, obj):
        """An explicit set_sdf_bounds certificate, else the bounds of what
        this scene last uploaded for a live IR entry. IR bounds from the
        object's current attributes alone could describe something the
        compiled kernels don't render (an edit they can't see)."""
        explicit = obj.sdf_bounds_hint(include_ir=False)
        if explicit is not None:
            return explicit
        entry = self._ir_entry_of.get(id(obj))
        return entry.bounds if entry is not None and entry.live else None

    def _object_point_bound_unsafe(self, obj):
        """A declared zero-set enclosure supplies no exterior field bound.

        Keep this separate from surface boundedness so declared closures still
        participate in ray/tile rejection. Any current CSG certificate operand
        disables point pruning for the whole leaf; no norm-bound contract is
        inferred from native placement or the shape of its grid box.
        """
        if self._bounds_hint(obj) is not None:
            return True
        aux = getattr(obj, 'csg_other', None)
        return (getattr(obj, 'csg_type', 0) != 0 and aux is not None
                and not self._ir_rerouted(obj)
                and self._object_point_bound_unsafe(aux))

    def _object_leaf_aabb(self, obj):
        """World-space (min, max, unbounded) for one non-fluid object,
        including its CSG operand: the box its BVH leaf gets."""
        wmin, wmax, unbounded = self._object_world_aabb(obj)

        # CSG: the GPU evaluates base ∘ aux (see _eval_obj_sdf), so the
        # leaf box has to bound the *combined* surface, not just the base
        # primitive's. Union can reach anywhere either operand reaches,
        # plus up to k/4 of smooth-min bulge; subtraction/intersection can
        # only shrink the base, and an intersection with an unbounded
        # base (Gyroid.intersection(Box)) is bounded by the other operand.
        aux = getattr(obj, 'csg_other', None)
        csg = getattr(obj, 'csg_type', 0)
        if aux is not None and csg != 0 and not self._ir_rerouted(obj):
            amin, amax, a_unb = self._object_world_aabb(aux)
            if csg == 1:
                pad = max(float(getattr(obj, 'csg_k', 0.0)), 0.0) * 0.25
                wmin = np.minimum(wmin, amin) - pad
                wmax = np.maximum(wmax, amax) + pad
                unbounded = unbounded or a_unb
            elif csg == 3 and unbounded and not a_unb:
                wmin, wmax, unbounded = amin, amax, False
        return wmin, wmax, unbounded

    def _object_world_aabb(self, obj):
        """World-space (min, max, unbounded) for one non-fluid object's own
        primitive — CSG operands are combined by the caller (_build_bvh).

        ``unbounded`` is True whenever the box is a stand-in rather than a
        guaranteed bound on the object's surface: aabb_hint() returned None
        (TPMS lattices), a grid-backed object with no grid AABB, or a
        closure-wrapped object (tile/twist/roughen/thicken can all move the
        surface outside the pre-wrap box). The box itself is still what the
        point-distance BVH cull has always used; scene_sdf_ray_bvh just
        refuses to ray-cull through it.
        """
        # Explicit world bounds are tied to the current SDF and placement.
        # Ordinary grid boxes alone still do not certify arbitrary closures.
        declared = self._bounds_hint(obj)
        if declared is not None:
            return np.asarray(declared[0], dtype=np.float64), np.asarray(declared[1], dtype=np.float64), False

        # Closure operators reassign the instance's SDF (see _is_grid_backed);
        # CSG does too but is tracked separately via csg_type.
        wrapped = ('SDF' in vars(obj)) and (getattr(obj, 'csg_type', 0) == 0 or self._ir_rerouted(obj))

        # Grid-backed primitives (Polyhedron/Spline/Sweep/LineSegments/
        # RevolutionSolid/MeshObject, any `direct_sdf=True` object, or a
        # closure-wrapped object routed through the same type_id=33
        # path — see `_is_grid_backed`): the generic center+bounds/radius
        # fallback below is wrong for these — none of them set `bounds`
        # or a representative `radius`, and Spline in particular has no
        # `center` at all, so the fallback silently degenerated to
        # center=[0,0,0] with a near-zero box, dropping most of the
        # object outside the BVH's culling region. Use each object's own
        # baked grid_min/grid_max (world-space already for Spline/Sweep/
        # LineSegments/MeshObject; local-frame for Polyhedron/
        # RevolutionSolid, which apply center+orientation at SDF-eval
        # time — bounded conservatively there via a circumscribing
        # sphere so an arbitrary rotation can't escape the AABB).
        grid = _is_grid_backed(obj) and (self._ir_rerouted(obj) or not _ir_rerouted(obj))
        if obj.__class__.__name__ in _GRID_BACKED_TYPE_NAMES or grid:
            unbounded = wrapped
            gmin = getattr(obj, 'grid_min', None)
            gmax = getattr(obj, 'grid_max', None)
            if gmin is None:
                gmin = getattr(obj, 'bounds_min', None)
                gmax = getattr(obj, 'bounds_max', None)
            if gmin is None:
                # No AABB hint at all (e.g. a bare closure-wrapped object
                # that never set grid_min/bounds_min) — fall back to the
                # scene's build volume if one exists, else a large
                # sentinel box, rather than the degenerate near-zero box
                # this branch exists to avoid in the first place.
                fb_min, fb_max = self._unbounded_fallback_aabb_np()
                gmin, gmax = fb_min.tolist(), fb_max.tolist()
                unbounded = True
            gmin_np = np.array([float(gmin[0]), float(gmin[1]), float(gmin[2])])
            gmax_np = np.array([float(gmax[0]), float(gmax[1]), float(gmax[2])])
            center = getattr(obj, 'center', None)
            if center is None:
                wmin, wmax = gmin_np, gmax_np
            else:
                c = np.array([float(center[0]), float(center[1]), float(center[2])])
                local_mid = (gmin_np + gmax_np) * 0.5
                local_half_radius = float(np.linalg.norm((gmax_np - gmin_np) * 0.5))
                orientation = getattr(obj, 'orientation', None)
                if orientation is not None:
                    q = np.array([float(orientation[0]), float(orientation[1]),
                                  float(orientation[2]), float(orientation[3])])
                    world_mid = c + _quat_rotate_np(q, local_mid)
                else:
                    world_mid = c + local_mid
                wmin = world_mid - local_half_radius
                wmax = world_mid + local_half_radius
            return np.asarray(wmin, dtype=np.float64), np.asarray(wmax, dtype=np.float64), unbounded

        # Issue #66: GeometryObject.aabb_hint() is the single source of
        # truth for a leaf's conservative bound — every concrete
        # analytic primitive overrides it with a derived box; the
        # default (None) means genuinely unbounded (TPMS lattices) or
        # not-yet-bounded, and must never be culled, so it gets the same
        # large-sentinel/build-volume fallback as the grid-backed branch
        # above rather than degenerating to a zero-size point.
        center = getattr(obj, 'center', [0.0, 0.0, 0.0])
        orientation = getattr(obj, 'orientation', None)
        hint = obj.aabb_hint()
        if hint is None:
            wmin, wmax = self._unbounded_fallback_aabb_np()
            unbounded = True
        else:
            local_min, local_max = hint
            wmin, wmax = _world_aabb_from_local(center, orientation, local_min, local_max)
            unbounded = wrapped
        return np.asarray(wmin, dtype=np.float64), np.asarray(wmax, dtype=np.float64), unbounded

    def _build_cell_lists(self):
        """Issue #65 Phase C: (re)build the per-cell candidate lists over the
        just-rebuilt BVH's root AABB. Called only from the full-rebuild branch
        of _build_bvh (never the fluid refit branch), so it always sees a
        fresh obj_buffer/BVH before any query can observe it — same ordering
        guarantee _build_bvh itself already relies on (every render/query
        entry point calls _build_bvh before issuing SDF queries).
        """
        if not self._cell_lists_ready:
            # __init__'s bootstrap _build_bvh() call — scene state the build
            # kernel depends on isn't allocated yet. use_cell_lists is
            # already 0 at this point; leave it and let the next real
            # _build_bvh() (guaranteed to happen after __init__ finishes,
            # before any query) do the actual build.
            return
        if not self._cell_lists_pref:
            self.use_cell_lists[None] = 0
            return
        if self.num_bvh_nodes == 0 or self.root_idx[None] < 0:
            self.use_cell_lists[None] = 0
            return
        if self.fluid_systems:
            # Candidate membership can't track per-frame particle motion (no
            # refit, unlike the BVH's Phase 20 path) — opt out rather than
            # serve stale or silently-wrong lists. Matches this issue's own
            # "dynamic scenes may be net-negative" caveat.
            if not self._warned_cell_lists_fluid:
                _warnings.warn(
                    "[FluidForm] cell_lists is enabled but the scene contains "
                    "a FluidSystem; per-cell candidate lists cannot track "
                    "per-frame particle motion, so cell_lists is disabled "
                    "for this scene.",
                    stacklevel=3,
                )
                self._warned_cell_lists_fluid = True
            self.use_cell_lists[None] = 0
            return

        root = self.temp_nodes[self.root_idx[None]]
        b_min, b_max = root['min'], root['max']
        extent = b_max - b_min
        max_extent = max(float(extent.x), float(extent.y), float(extent.z))
        if max_extent < 1e-4:
            # Degenerate AABB (e.g. a single TPMS object's BVH root can report
            # a zero-extent box) — no safe cell size exists here. This is
            # exactly the failure mode that sank issue #65's Phase B
            # occupancy grid; opt out rather than divide by ~0.
            self.use_cell_lists[None] = 0
            return

        inflate = max_extent * 0.02
        inflate_v = ti.Vector([inflate, inflate, inflate])
        b_min = b_min - inflate_v
        b_max = b_max + inflate_v
        D = self.cell_lists_dim
        raw_step = (b_max - b_min) / float(D)
        step = ti.Vector([
            max(float(raw_step.x), 1e-4),
            max(float(raw_step.y), 1e-4),
            max(float(raw_step.z), 1e-4),
        ])

        self.cell_domain_min[None] = b_min
        self.cell_domain_max[None] = b_max
        self.cell_step[None] = step

        n = int(self.num_objects[None])
        self._build_cell_lists_kernel(n)
        self.use_cell_lists[None] = 1

    @ti.func
    def _cell_always_include(self, type_id: ti.i32, csg_mode: ti.i32) -> ti.i32:
        """True when an object's cell membership can't be trusted to a
        Lipschitz-1 SDF-sampling test, so it's included in every cell rather
        than risk a false exclusion:

        - CSG-composed objects (smooth min/max blending can locally raise the
          effective Lipschitz constant above 1 near the blend region).
        - TPMS lattices (Gyroid=3, SchwarzP=4, SchwarzD=5, GridLattice=6,
          Lidinoid=7, Neovius=8, FischerKoch=29, SplitP=30, GyroidShell=31) —
          genuinely space-filling, so "always include" is also just correct,
          not merely conservative.
        - type_id=33 (grid-backed/direct_sdf/closure-wrapped objects) — no
          general Lipschitz guarantee for an arbitrary closure chain
          (apply_twist/apply_bend/tile/...) or a baked grid's own gradient.
        """
        result = 0
        if csg_mode != 0:
            result = 1
        elif (type_id == 3 or type_id == 4 or type_id == 5 or type_id == 6 or
              type_id == 7 or type_id == 8 or type_id == 29 or type_id == 30 or
              type_id == 31 or type_id == 33):
            result = 1
        return result

    @ti.kernel
    def _build_cell_lists_kernel(self, n: ti.i32):
        dmin = self.cell_domain_min[None]
        step = self.cell_step[None]
        cap = self.cell_lists_cap
        for i, j, k in ti.ndrange(self.cell_lists_dim, self.cell_lists_dim, self.cell_lists_dim):
            cell_min = dmin + ti.Vector([float(i), float(j), float(k)]) * step
            cell_max = cell_min + step
            center = (cell_min + cell_max) * 0.5
            half_diag = (cell_max - cell_min).norm() * 0.5
            cnt = 0
            overflow = 0
            for oi in range(n):
                obj = self.obj_buffer[oi]
                if obj.is_enabled != 0:
                    include = self._cell_always_include(obj.type_id, obj.csg_mode)
                    if include == 0:
                        d = self._eval_obj_sdf(obj, center, 0.0)
                        if d <= half_diag:
                            include = 1
                    if include != 0:
                        if cnt < cap:
                            self.cell_candidates[i, j, k, cnt] = oi
                        else:
                            overflow = 1
                        cnt += 1
            self.cell_count[i, j, k] = ti.min(cnt, cap)
            self.cell_overflow[i, j, k] = overflow

    @ti.kernel
    def _upload_bvh_nodes(
        self,
        n: ti.i32,
        bmin: ti.types.ndarray(),
        bmax: ti.types.ndarray(),
        left: ti.types.ndarray(),
        right: ti.types.ndarray(),
        obj_id: ti.types.ndarray(),
        flags: ti.types.ndarray(),
    ):
        """Phase 21 (#38): bulk-scatter the flattened BVH node arrays into
        bvh_nodes with one kernel launch, instead of 5 Python-scope field
        writes per node."""
        for i in range(n):
            self.bvh_nodes[i].min = ti.Vector([bmin[i, 0], bmin[i, 1], bmin[i, 2]])
            self.bvh_nodes[i].max = ti.Vector([bmax[i, 0], bmax[i, 1], bmax[i, 2]])
            self.bvh_nodes[i].left = left[i]
            self.bvh_nodes[i].right = right[i]
            self.bvh_nodes[i].obj_id = obj_id[i]
            self.bvh_nodes[i].flags = flags[i]

    def _build_bvh_recursive(self, items, depth=0):
        if not items:
            return -1

        n = len(items)
        # Calculate Bounding Box of all items in this branch
        b_min = ti.Vector([min(i['min'].x for i in items), min(i['min'].y for i in items), min(i['min'].z for i in items)])
        b_max = ti.Vector([max(i['max'].x for i in items), max(i['max'].y for i in items), max(i['max'].z for i in items)])

        if n == 1:
            # Create Leaf
            node = {'min': b_min, 'max': b_max, 'left': -1, 'right': -1, 'id': items[0]['id'],
                    'unbounded': items[0].get('unbounded', True),
                    'point_unsafe': items[0].get('point_unsafe', False)}
            self.temp_nodes.append(node)
            return len(self.temp_nodes) - 1

        # ── Cost-weighted sweep SAH (issue #59) ──────────────────────────
        # The old axis-median split can't tell a good partition from a bad
        # one when AABBs overlap heavily, and it treated an 86-station
        # polyline the same as a sphere. Sweep every axis (objects sorted
        # by AABB centroid) minimising
        #     SA(L)·W(L) + SA(R)·W(R)
        # where SA is child surface area and W the summed per-object
        # evaluation cost (_estimate_sdf_cost) — separating an expensive
        # loop primitive from cheap ones is worth more than separating two
        # cheap ones. Near-ties break toward the most balanced split, so
        # degenerate scenes (e.g. 16 fully-overlapping helical channels,
        # where every split costs the same) keep the old median behaviour
        # instead of degrading into a 1-vs-(n-1) chain. Past depth 8 the
        # split is forced to the median: the GPU traversal stack
        # (scene_sdf_with_id_bvh) is 16 deep and silently drops the far
        # child on overflow, and 8 + log2(max_objects=128) = 15 keeps every
        # reachable tree inside it.
        def _sa(mn, mx):
            dx = max(mx[0] - mn[0], 0.0)
            dy = max(mx[1] - mn[1], 0.0)
            dz = max(mx[2] - mn[2], 0.0)
            return 2.0 * (dx * dy + dy * dz + dz * dx)

        best_cost    = float('inf')
        best_balance = float('inf')
        best_split   = -1
        best_sorted  = None

        if depth < 8:
            inf = float('inf')
            for axis in range(3):
                srt = sorted(items, key=lambda it: float(it['min'][axis]) + float(it['max'][axis]))
                # Suffix sweep: bounds/weight of srt[i:] for every i.
                right_sa = [0.0] * (n + 1)
                right_w  = [0.0] * (n + 1)
                mn = [inf, inf, inf]
                mx = [-inf, -inf, -inf]
                w = 0.0
                for i in range(n - 1, 0, -1):
                    it = srt[i]
                    for k in range(3):
                        mn[k] = min(mn[k], float(it['min'][k]))
                        mx[k] = max(mx[k], float(it['max'][k]))
                    w += it['cost']
                    right_sa[i] = _sa(mn, mx)
                    right_w[i]  = w
                # Prefix sweep: evaluate split i ⇒ left = srt[:i], right = srt[i:].
                mn = [inf, inf, inf]
                mx = [-inf, -inf, -inf]
                w = 0.0
                for i in range(1, n):
                    it = srt[i - 1]
                    for k in range(3):
                        mn[k] = min(mn[k], float(it['min'][k]))
                        mx[k] = max(mx[k], float(it['max'][k]))
                    w += it['cost']
                    cost = _sa(mn, mx) * w + right_sa[i] * right_w[i]
                    balance = abs(2 * i - n)
                    # Relative tolerance so "equal cost, more balanced" wins.
                    if (cost < best_cost * (1.0 - 1e-6) - 1e-12 or
                            (cost <= best_cost * (1.0 + 1e-6) + 1e-12 and balance < best_balance)):
                        best_cost    = cost
                        best_balance = balance
                        best_split   = i
                        best_sorted  = srt

        if best_sorted is None:
            # Depth-capped (or degenerate) fallback: longest-axis median,
            # exactly the pre-#59 behaviour.
            extent = b_max - b_min
            axis = 0
            if extent.y > extent.x and extent.y > extent.z: axis = 1
            elif extent.z > extent.x: axis = 2
            best_sorted = sorted(items, key=lambda x: float(x['min'][axis]))
            best_split = n // 2

        curr_idx = len(self.temp_nodes)
        self.temp_nodes.append({}) # Placeholder

        # Recurse
        left_child = self._build_bvh_recursive(best_sorted[:best_split], depth + 1)
        right_child = self._build_bvh_recursive(best_sorted[best_split:], depth + 1)

        # Create Internal Node
        self.temp_nodes[curr_idx] = {'min': b_min, 'max': b_max, 'left': left_child, 'right': right_child, 'id': -1,
                                     'unbounded': any(it.get('unbounded', True) for it in items),
                                     'point_unsafe': any(it.get('point_unsafe', False) for it in items)}
        return curr_idx

    def _can_refit(self):
        """Phase 20: True when a bottom-up refit is valid in place of a full
        rebuild — topology unchanged since the last full rebuild, a parent
        map exists for the current tree, and at least one FluidSystem leaf
        is present to refit from."""
        return (
            not self._bvh_topology_dirty
            and self._bvh_parent is not None
            and len(self._bvh_parent) == self.num_bvh_nodes
            and bool(self.fluid_systems)
        )

    def _refit_bvh(self):
        """Phase 20: recompute bounds bottom-up from each FluidSystem's leaf
        to the root, skipping the sort/split rebuild entirely. Only valid
        when nothing but FluidSystem particle positions changed since the
        last full rebuild (enforced by _can_refit() / _bvh_topology_dirty)."""
        for i, obj in enumerate(self.objects):
            if not isinstance(obj, FluidSystem):
                continue
            leaf_idx = self._bvh_leaf_of_obj.get(i)
            if leaf_idx is None:
                continue

            pmin, pmax = self._compute_fluid_aabb(obj)
            self.bvh_nodes[leaf_idx].min = ti.Vector([float(pmin[0]), float(pmin[1]), float(pmin[2])])
            self.bvh_nodes[leaf_idx].max = ti.Vector([float(pmax[0]), float(pmax[1]), float(pmax[2])])

            # Walk to the root, recomputing each ancestor as the union of its
            # two children's current bounds. Chains from different fluid
            # leaves may share a suffix (a common ancestor) — that's fine,
            # each leaf's walk always reaches the root last-write-correct.
            node_idx = self._bvh_parent[leaf_idx]
            while node_idx != -1:
                left = self.bvh_nodes[node_idx].left
                right = self.bvh_nodes[node_idx].right
                lmin, lmax = self.bvh_nodes[left].min, self.bvh_nodes[left].max
                rmin, rmax = self.bvh_nodes[right].min, self.bvh_nodes[right].max
                self.bvh_nodes[node_idx].min = ti.Vector([
                    min(lmin[0], rmin[0]), min(lmin[1], rmin[1]), min(lmin[2], rmin[2])
                ])
                self.bvh_nodes[node_idx].max = ti.Vector([
                    max(lmax[0], rmax[0]), max(lmax[1], rmax[1]), max(lmax[2], rmax[2])
                ])
                node_idx = self._bvh_parent[node_idx]

    def _open_controls_window(self):
        """Create (or recreate) the controls window."""
        from .controls_window import ControlsWindow
        if self._controls_window and self._controls_window.alive:
            return
        self._controls_window = ControlsWindow(self)

    def set_control_window(self, visible=True):
        self.show_controls = visible
        if visible and not self.headless:
            self._open_controls_window()
        elif not visible and self._controls_window:
            self._controls_window.close()
            self._controls_window = None
        
    def set_theme(self, theme_name):
        if theme_name in self.themes:
            self.current_theme = theme_name
            t = self.themes[theme_name]
            self.active_theme_bg = ti.Vector(t['bg_color'])
            # sky_color is the zenith tone for the horizon->zenith background
            # gradient in get_background(); falls back to bg_color for themes
            # that don't define one so the gradient degenerates to a flat fill.
            self.active_theme_sky = ti.Vector(t.get('sky_color', t['bg_color']))
            self.active_theme_floor = ti.Vector(t['floor_color'])
            self.active_theme_bbox = ti.Vector(t['bbox_color'])
            self.active_theme_slice_in = ti.Vector(t['slice_in'])
            self.active_theme_slice_out = ti.Vector(t['slice_out'])
            self.active_theme_diffuse = ti.Vector(t.get('diffuse', [1.0, 1.0, 1.0]))
            self.active_theme_specular = ti.Vector(t.get('specular', [1.0, 1.0, 1.0]))

            # Skylight: theme-owned so it complements bg_color instead of
            # fighting it. Falls back to the constructor's cool-grey default
            # for themes that don't define one, and set_skylight() can still
            # override afterwards for scene-specific tuning.
            if hasattr(self, 'skylight_color') and 'skylight_color' in t:
                self.skylight_color[None] = ti.Vector(t['skylight_color'])
            if hasattr(self, 'skylight_intensity') and 'skylight_intensity' in t:
                self.skylight_intensity[None] = float(t['skylight_intensity'])

            for i, light in enumerate(t['lights']):
                self.lights[i].pos = light['pos']
                self.lights[i].color = light['color']
                self.lights[i].intensity = light['intensity']
                l_type = light.get('type', 'point')
                self.lights[i].type = 1 if l_type == 'directional' else 0

    def set_sun_lighting(self, direction=(-0.5, 0.8, 0.5), color=(1.0, 0.92, 0.85), intensity=4.5):
        """
        Configures the lighting to simulate a sunny day.
        Light 0 becomes the Sun (Directional).
        Light 1 becomes a Sky Fill.
        Light 2 becomes a Ground Bounce.
        """
        # Light 0: Sun
        self.lights[0].pos = ti.Vector(direction).normalized()
        self.lights[0].color = ti.Vector(color)
        self.lights[0].intensity = intensity
        self.lights[0].type = 1 # Directional
        
        # Light 1: Sky Fill (Cool Blue)
        self.lights[1].pos = ti.Vector([0.0, 100.0, 0.0])
        self.lights[1].color = ti.Vector([0.2, 0.5, 0.9])
        self.lights[1].intensity = 1.2
        self.lights[1].type = 0 # Point
        
        # Light 2: Ground Bounce (Warm Earth)
        self.lights[2].pos = ti.Vector([0.0, -50.0, 0.0])
        self.lights[2].color = ti.Vector([0.7, 0.5, 0.3])
        self.lights[2].intensity = 0.8
        self.lights[2].type = 0 # Point

    def is_mouse_over_ui(self, mouse_pos):
        if self._controls_window and self._controls_window.alive:
             # Check if mouse is within the controls window rect
             return self._controls_window.contains(mouse_pos[0], mouse_pos[1])
        return False

    def show_loading(self, message="Loading...", progress=None, detail=None, elapsed=None):
        if self.headless:
            # No window/canvas/gui to draw a loading overlay onto — precompile()
            # and friends call this unconditionally regardless of mode, so this
            # must no-op rather than raise on self.canvas/self.window being None.
            return
        # Every real call site starts a new boot sequence at progress=None or
        # 0.0 and ends it at 1.0 (precompile()'s 3 stages, the one-time RT
        # kernel compile's 2 calls, the one-shot "Initializing Renderer..."
        # flash) — so a fresh/near-zero progress value is our cue to start
        # accumulating a new log rather than appending to the old one.
        if progress is None or progress <= 0.0:
            self._boot_log = []
        self._boot_log.append({"message": message, "detail": detail, "progress": progress})

        # Drawn on the CPU (controls/loading.py): this screen is up while
        # kernels compile, so it must not need a kernel of its own.
        from taichi.ui.utils import get_field_info
        from .controls import loading
        ctx = self._ui_context()
        self._loading_frame = loading.render(self.res, ctx.fonts, self._boot_log, elapsed, ctx.scale)
        if self._viewer is not None:
            self._viewer.show_frame(self._loading_frame)
            return
        self.canvas.canvas.set_image(get_field_info(self._loading_frame))
        self.window.show()

    # ── Live boot sequence (issue #153) ────────────────────────────────────
    # Taichi compiles each kernel in one GIL-holding C++ call, so nothing can
    # redraw *during* it. These helpers redraw at every boundary we do
    # control — step start and, via _boot_watch_kernels, right before each
    # kernel's C++ compile — with time-based progress estimated from the
    # durations recorded on the previous run.
    _boot_fingerprint = None







    def sync_uniforms(self):
        """Write CPU-side scene state into self.uniforms[None] before kernel dispatch."""
        u = self.uniforms
        bv = self.build_volume
        if bv is not None:
            u[None].has_bv         = 1
            u[None].bv_center      = bv.center_val
            u[None].bv_bounds      = bv.bounds_val
            u[None].bv_shape       = bv.shape_id
            u[None].bv_thickness   = bv.line_thickness
            u[None].bv_bbox_alpha  = bv.bbox_alpha
            u[None].bv_floor_alpha = bv.floor_alpha
            u[None].bv_bbox_color  = self.active_theme_bbox
            u[None].bv_floor_color = self.active_theme_floor
        else:
            u[None].has_bv         = 0
            u[None].bv_center      = ti.Vector([0.0, 0.0, 0.0])
            u[None].bv_bounds      = ti.Vector([0.0, 0.0, 0.0])
            u[None].bv_shape       = 0
            u[None].bv_thickness   = 0.25
            u[None].bv_bbox_alpha  = 1.0
            u[None].bv_floor_alpha = 1.0
            u[None].bv_bbox_color  = ti.Vector([0.0, 0.0, 0.0])
            u[None].bv_floor_color = ti.Vector([0.0, 0.0, 0.0])
        u[None].show_bbox         = int(self.show_bbox)
        u[None].show_floor        = int(self.show_floor)
        u[None].bg_color          = self.active_theme_bg
        u[None].sky_zenith_color  = self.active_theme_sky
        u[None].slice_color_in    = self.active_theme_slice_in
        u[None].slice_color_out   = self.active_theme_slice_out
        u[None].theme_diffuse     = self.active_theme_diffuse
        u[None].theme_specular    = self.active_theme_specular
        u[None].use_gradient      = int(self.use_gradient)
        u[None].slice_sdf_density = float(self.slice_sdf_density)
        u[None].skylight_enabled   = int(self.skylight_enabled[None])
        u[None].skylight_color     = self.skylight_color[None]
        u[None].skylight_intensity = float(self.skylight_intensity[None])

    def set_render_mode(self, mode: int):
        """Deprecated: the renderer has one mode (the progressive path tracer). Stores the
        value (the Build tab and old scripts still read ``render_mode``) and re-derives the
        SDF cache from the persistent ``scene.sdf_cache`` preference (issue #59)."""
        self.render_mode[None]  = mode
        self._rt_frame_count    = 0
        self._rt_stride         = 4
        self._rt_phase_count    = 0
        self._accum_count       = 0
        self._has_settled_frame = False
        if hasattr(self, 'use_sdf_cache'):
            self.use_sdf_cache[None] = 1 if getattr(self, '_sdf_cache_pref', False) else 0

    def set_render_tier(self, tier: int):
        """Deprecated no-op: there is one render tier now (the progressive path tracer),
        so there is nothing to set. Removed in 0.4."""
        import warnings
        warnings.warn("Scene.set_render_tier() does nothing: the window path-traces progressively. "
                      "It will be removed in 0.4.", DeprecationWarning, stacklevel=2)


    @property
    def rt_enabled(self) -> bool:
        """``True`` when the scene is in Ray Trace mode, ``False`` for raster.

        Setting this property is equivalent to calling ``set_render_mode(1)`` or
        ``set_render_mode(0)`` — accumulators are reset and RT buffers are cleared
        automatically. Prefer ``set_render_tier`` for the full 0-1 dial.
        """
        return self.render_mode[None] == 1

    @rt_enabled.setter
    def rt_enabled(self, value: bool) -> None:
        self.set_render_mode(1 if value else 0)

    # Number of textual call sites at which `_eval_obj_sdf` (and with it the
    # whole `evaluate_primitive` dispatch tree) is inlined across the render
    # kernels. Taichi inlines every `@ti.func` at its call site, so one extra
    # *type* in `used_type_ids` adds a branch at each of these — which is why
    # compile time tracks type diversity, not object count. Measured on a
    # 19-type scene: 14.2s vs 6.0s for 250 objects of one type.
    _SDF_INLINE_SITES = 16



    def precompile(self):
        """Triggers compilation of kernels with a loading screen update.

        With ``Scene(preview=True)`` (the default) the flat-shaded preview
        kernel compiles and displays first — geometry appears in ~1-2s and
        stays on screen as the backdrop to the loading panel while the full
        Visibility/Direct kernels compile behind it.
        """
        if self._wgsl_view() is not None:
            return self._viewer.precompile()

    def start(self):
        """Run the standard interactive render loop until the window closes.

        Equivalent to the boilerplate every example repeats:

            is_compiled = False
            while renderer.window.running:
                if not is_compiled:
                    renderer.precompile()
                    is_compiled = True
                else:
                    renderer.camera.update(renderer.window, renderer.handle_input)
                    renderer.render()
                    renderer.show()

        so a script can just call `renderer.start()` instead.
        """
        if self._viewer is not None and not self.headless:
            while self.window.running:
                self.camera.update(self.window, self.handle_input)
                if not self.window.running:
                    break
                self.render()
                self.show()
                if self._rt_idle():
                    _time.sleep(1.0 / 60.0)
            return
        if self.headless or self.window is None:
            raise RuntimeError(
                "Scene.start() drives a live GGUI window loop — it can't run "
                "on a headless Scene (no window was created). Call "
                "precompile()/render() directly instead, or construct the "
                "Scene with headless=False."
            )
        is_compiled = False
        # Idle cadence once render() has nothing left to compute (see
        # _rt_idle()) — input is still polled at this rate every loop
        # iteration, just no longer at an uncapped busy-spin (vsync=False
        # means this loop otherwise runs as fast as the OS will schedule it).
        _IDLE_SLEEP_S = 1.0 / 30.0
        while self.window.running:
            if not is_compiled:
                self.precompile()
                is_compiled = True
            else:
                self.camera.update(self.window, self.handle_input)
                self.render()
                self.show()
                if self._rt_idle():
                    _time.sleep(_IDLE_SLEEP_S)

    def _rt_idle(self) -> bool:
        """True when this frame hit the RT idle fast path in render().

        Mirrors the ``idle`` condition in render()'s render_mode == 1
        branch. start() uses this to stop busy-spinning the CPU loop once
        there is genuinely nothing left to compute until the camera moves
        or a control panel edit changes something.
        """
        if self._viewer is not None:
            return self._viewer.idle and not self.camera.is_over_ui
        return (int(self.render_mode[None]) == 1
                and self._rt_fully_converged
                and self._rt_stride == 1
                and not self.camera.is_moving
                and not self.camera.is_over_ui)

    def render_image(self, samples=64, res=None, camera=None, bounces=None, seed=0, backend=None):
        """Path-trace the scene to an image: float32 (H, W, 3) in [0, 1], top row first.

        Works on a headless Scene (no window needed). ``camera`` is a ``Camera`` or
        ``(pos, target)`` (default: the scene's camera); ``res`` (W, H) defaults to the
        scene's; ``bounces`` to ``rt_max_bounces``. The WGSL path tracer renders it,
        repeatable for a ``seed``; it raises where wgpu has no adapter or the scene has a
        part it can't draw (``viewer.unsupported``). ``backend`` is kept for old scripts
        ("wgsl" only; "taichi" raises).
        """
        from . import viewer
        from .ir import wgsl_run
        if backend is not None:
            viewer.resolve_backend(backend, True)
        if camera is None:
            camera = self.camera
        pos, target = (camera.pos, camera.target) if hasattr(camera, "pos") else camera
        pos = tuple(float(x) for x in pos)
        target = tuple(float(x) for x in target)
        res = tuple(int(x) for x in (res or self.res))
        bounces = int(self.rt_max_bounces if bounces is None else bounces)
        why = None if wgsl_run.available() else "no wgpu adapter"
        why = why or viewer.unsupported(self)
        if why is not None:
            raise RuntimeError(f"the WGSL renderer can't render this scene ({why})")
        from .ir.from_scene import wgsl_inputs
        self.sync_objects_to_gpu()
        ws, mats, lights, env = wgsl_inputs(self)
        img = ws.path_trace(pos, target, mats, lights, env, res, samples=int(samples),
                            max_bounces=bounces, seed=int(seed))
        return np.ascontiguousarray(np.asarray(img, np.float32).transpose(1, 0, 2)[::-1])

    def save_image(self, path, **kw):
        """``render_image(**kw)`` saved as an 8-bit image (PNG, JPEG, ... by extension).
        Returns the float image."""
        from PIL import Image
        img = self.render_image(**kw)
        Image.fromarray((np.clip(img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)).save(path)
        return img

    @ti.func
    def quat_inv(self, q):
        return ti.Vector([-q[0], -q[1], -q[2], q[3]])

    @ti.func
    def rotate_vector(self, v, q):
        q_xyz = ti.Vector([q[0], q[1], q[2]])
        uv = q_xyz.cross(v)
        uuv = q_xyz.cross(uv)
        return v + 2.0 * (q[3] * uv + uuv)

    # ── Per-primitive SDF helpers ─────────────────────────────────────────────
    # Each primitive lives in its own @ti.func so Taichi can share compiled
    # bodies across call sites instead of inlining a 200-line dispatch tree.

    @ti.func
    def _apply_coord_transform(self, p_local: ti.math.vec3, c_type: ti.i32) -> ti.math.vec3:
        """Cylindrical (c_type=1) or spherical (c_type=2) coordinate remap."""
        out = p_local
        if c_type == 1:
            r     = ti.Vector([p_local.x, p_local.z]).norm()
            theta = ti.atan2(p_local.z, p_local.x)
            out   = ti.Vector([r, theta, p_local.y])
        elif c_type == 2:
            r     = p_local.norm()
            theta = ti.atan2(p_local.z, p_local.x)
            phi   = ti.acos(p_local.y / (r + 1e-6))
            out   = ti.Vector([r, theta, phi])
        return out

    @ti.func
    def _coord_safety_factor(self, p_mapped: ti.math.vec3, c_type: ti.i32) -> ti.f32:
        """Conservative distance-scale correction near a cylindrical/polar origin.

        _apply_coord_transform() maps (x,y,z) -> (r, theta, ...); theta is an
        angle, so a fixed change in theta corresponds to a physical
        (Cartesian) arc length of only r*dtheta. Each _sdf_* TPMS function
        below assumes the level-set's Cartesian gradient magnitude is ~freq
        (true for the untransformed Cartesian mapping, where every mapped
        axis is already a Euclidean length), but for the angular axis the
        true gradient is ~freq/r. As r -> 0 that blows up while the formula
        keeps dividing by the constant freq, so the reported "distance"
        becomes a large overestimate close to the axis/center — the sphere
        tracer overshoots and steps clean through lattice walls there,
        rendering the core as falsely solid regardless of thickness (see
        Examples/Basic/example_lattices.py row 3's cylindrical/polar Gyroid).
        Scaling the divisor by max(1, 1/r) keeps the estimate conservative
        (never overshoots) at the cost of smaller/slower steps very close to
        the axis; it does not move the zero-level surface itself.
        """
        safety = 1.0
        if c_type == 1 or c_type == 2:
            r = p_mapped.x
            safety = ti.max(1.0, 1.0 / ti.max(r, 1e-3))
        return safety

    @ti.func
    def _lattice_blend(self, val_raw: ti.f32, thickness: ti.f32,
                       l_type: ti.f32, type_blend: ti.f32, val_sign: ti.f32) -> ti.f32:
        """Apply skeletal/sheet blending for TPMS lattice types.

        `val_sign` is -1 for an inverted lattice (`Lattice.invert`): the
        level set is negated before thresholding, selecting the other
        labyrinth, exactly as `Lattice.SDF` does on the CPU side.
        """
        val = val_raw * val_sign
        d = val - thickness  # default: sheet
        if type_blend >= 0.0:
            d = ti.math.mix(ti.abs(val) - thickness, val - thickness, type_blend)
        else:
            if l_type < 0.5:
                d = ti.abs(val) - thickness  # skeletal
        return d

    @ti.func
    def _sdf_box(self, p_local: ti.math.vec3, params: ti.math.vec4) -> ti.f32:
        bounds = ti.Vector([params.x, params.y, params.z])
        q = ti.abs(p_local) - bounds
        return ti.Vector([ti.max(q.x, 0.0), ti.max(q.y, 0.0), ti.max(q.z, 0.0)]).norm() + ti.min(ti.max(q.x, ti.max(q.y, q.z)), 0.0)

    @ti.func
    def _sdf_sphere(self, p_local: ti.math.vec3, params: ti.math.vec4) -> ti.f32:
        return p_local.norm() - params.x

    @ti.func
    def _sdf_cylinder(self, p_local: ti.math.vec3, params: ti.math.vec4) -> ti.f32:
        d = ti.abs(ti.Vector([ti.Vector([p_local.x, p_local.z]).norm(), p_local.y])) - ti.Vector([params.x, params.y * 0.5])
        return ti.min(ti.max(d.x, d.y), 0.0) + ti.Vector([ti.max(d.x, 0.0), ti.max(d.y, 0.0)]).norm()

    @ti.func
    def _sdf_gyroid(self, p_local: ti.math.vec3, params: ti.math.vec4,
                    thickness_mult: ti.f32, l_mode: ti.f32, type_blend: ti.f32,
                    val_sign: ti.f32) -> ti.f32:
        p_local = self._apply_coord_transform(p_local, int(params.w))
        safety = self._coord_safety_factor(p_local, int(params.w))
        freq = 2.0 * ti.math.pi / params.x
        sp   = p_local * freq
        val  = ti.sin(sp.x) * ti.cos(sp.y) + ti.sin(sp.y) * ti.cos(sp.z) + ti.sin(sp.z) * ti.cos(sp.x)
        return 0.5 * self._lattice_blend(val, params.y * thickness_mult, l_mode, type_blend, val_sign) / (freq * safety)

    @ti.func
    def _sdf_schwarzp(self, p_local: ti.math.vec3, params: ti.math.vec4,
                      thickness_mult: ti.f32, l_mode: ti.f32, type_blend: ti.f32,
                    val_sign: ti.f32) -> ti.f32:
        p_local = self._apply_coord_transform(p_local, int(params.w))
        safety = self._coord_safety_factor(p_local, int(params.w))
        freq = 2.0 * ti.math.pi / params.x
        sp   = p_local * freq
        val  = ti.cos(sp.x) + ti.cos(sp.y) + ti.cos(sp.z)
        return 0.5 * self._lattice_blend(val, params.y * thickness_mult, l_mode, type_blend, val_sign) / (freq * safety)

    @ti.func
    def _sdf_schwarzd(self, p_local: ti.math.vec3, params: ti.math.vec4,
                      thickness_mult: ti.f32, l_mode: ti.f32, type_blend: ti.f32,
                    val_sign: ti.f32) -> ti.f32:
        p_local = self._apply_coord_transform(p_local, int(params.w))
        safety = self._coord_safety_factor(p_local, int(params.w))
        freq = 2.0 * ti.math.pi / params.x
        sp   = p_local * freq
        val  = (ti.sin(sp.x) * ti.sin(sp.y) * ti.sin(sp.z)
                + ti.sin(sp.x) * ti.cos(sp.y) * ti.cos(sp.z)
                + ti.cos(sp.x) * ti.sin(sp.y) * ti.cos(sp.z)
                + ti.cos(sp.x) * ti.cos(sp.y) * ti.sin(sp.z))
        return 0.5 * self._lattice_blend(val, params.y * thickness_mult, l_mode, type_blend, val_sign) / (freq * safety)

    @ti.func
    def _sdf_gridlattice(self, p_local: ti.math.vec3, params: ti.math.vec4,
                         thickness_mult: ti.f32, l_mode: ti.f32) -> ti.f32:
        p_local   = self._apply_coord_transform(p_local, int(params.w))
        period    = params.x
        thickness = params.y * thickness_mult
        grid_type = int(l_mode)
        q  = (ti.math.fract(p_local / period + 0.5) - 0.5) * period
        qa = ti.abs(q)
        d  = 1e10
        if grid_type == 0 or grid_type == 2:
            d = ti.min(d, ti.min(ti.Vector([qa.y, qa.z]).norm(),
                        ti.min(ti.Vector([qa.x, qa.z]).norm(), ti.Vector([qa.x, qa.y]).norm())))
        if grid_type == 1 or grid_type == 2:
            corner = ti.Vector([0.5, 0.5, 0.5]) * period
            h = ti.math.clamp(qa.dot(corner) / corner.dot(corner), 0.0, 1.0)
            d = ti.min(d, (qa - corner * h).norm())
        return d - thickness

    @ti.func
    def _sdf_lidinoid(self, p_local: ti.math.vec3, params: ti.math.vec4,
                      thickness_mult: ti.f32, l_mode: ti.f32, type_blend: ti.f32,
                    val_sign: ti.f32) -> ti.f32:
        p_local = self._apply_coord_transform(p_local, int(params.w))
        safety = self._coord_safety_factor(p_local, int(params.w))
        freq = 2.0 * ti.math.pi / params.x
        sp   = p_local * freq
        sx, sy, sz = ti.sin(sp.x), ti.sin(sp.y), ti.sin(sp.z)
        cx, cy, cz = ti.cos(sp.x), ti.cos(sp.y), ti.cos(sp.z)
        c2x = ti.cos(2.0 * sp.x)
        c2y = ti.cos(2.0 * sp.y)
        c2z = ti.cos(2.0 * sp.z)
        val = 0.5 * (sx*cy*cz + cx*sy*cz + cx*cy*sz) - 0.5 * (c2x*c2y + c2y*c2z + c2z*c2x)
        return 0.5 * self._lattice_blend(val, params.y * thickness_mult, l_mode, type_blend, val_sign) / (freq * safety)

    @ti.func
    def _sdf_neovius(self, p_local: ti.math.vec3, params: ti.math.vec4,
                     thickness_mult: ti.f32, l_mode: ti.f32, type_blend: ti.f32,
                    val_sign: ti.f32) -> ti.f32:
        p_local = self._apply_coord_transform(p_local, int(params.w))
        safety = self._coord_safety_factor(p_local, int(params.w))
        freq = 2.0 * ti.math.pi / params.x
        sp   = p_local * freq
        cx, cy, cz = ti.cos(sp.x), ti.cos(sp.y), ti.cos(sp.z)
        val = 3.0 * (cx + cy + cz) + 4.0 * cx * cy * cz
        return 0.25 * self._lattice_blend(val, params.y * thickness_mult, l_mode, type_blend, val_sign) / (freq * safety)

    @ti.func
    def _sdf_fischerkoch(self, p_local: ti.math.vec3, params: ti.math.vec4,
                         thickness_mult: ti.f32, l_mode: ti.f32, type_blend: ti.f32,
                    val_sign: ti.f32) -> ti.f32:
        # Fischer–Koch S surface. params: [period, thickness, lattice_type, coord_type]
        p_local = self._apply_coord_transform(p_local, int(params.w))
        safety = self._coord_safety_factor(p_local, int(params.w))
        freq = 2.0 * ti.math.pi / params.x
        sp   = p_local * freq
        sx, sy, sz   = ti.sin(sp.x), ti.sin(sp.y), ti.sin(sp.z)
        cx, cy, cz   = ti.cos(sp.x), ti.cos(sp.y), ti.cos(sp.z)
        c2x, c2y, c2z = ti.cos(2.0*sp.x), ti.cos(2.0*sp.y), ti.cos(2.0*sp.z)
        val = c2x*sy*cz + cx*c2y*sz + sx*cy*c2z
        # 0.4 (not the shared 0.5): gradient reaches ~2.44, see FischerKoch._norm_const
        return 0.4 * self._lattice_blend(val, params.y * thickness_mult, l_mode, type_blend, val_sign) / (freq * safety)

    @ti.func
    def _sdf_splitp(self, p_local: ti.math.vec3, params: ti.math.vec4,
                    thickness_mult: ti.f32, l_mode: ti.f32, type_blend: ti.f32,
                    val_sign: ti.f32) -> ti.f32:
        # Split-P surface. params: [period, thickness, lattice_type, coord_type]
        p_local = self._apply_coord_transform(p_local, int(params.w))
        safety = self._coord_safety_factor(p_local, int(params.w))
        freq = 2.0 * ti.math.pi / params.x
        sp   = p_local * freq
        sx, sy, sz = ti.sin(sp.x), ti.sin(sp.y), ti.sin(sp.z)
        cx, cy, cz = ti.cos(sp.x), ti.cos(sp.y), ti.cos(sp.z)
        c2x, c2y, c2z = ti.cos(2.0*sp.x), ti.cos(2.0*sp.y), ti.cos(2.0*sp.z)
        val = (1.1 * (ti.sin(2.0*sp.x)*sz*cy + ti.sin(2.0*sp.y)*sx*cz + ti.sin(2.0*sp.z)*sy*cx)
               - 0.2 * (c2x*c2y + c2y*c2z + c2z*c2x)
               - 0.4 * (c2x + c2y + c2z))
        # 0.25: gradient reaches ~3.6, see SplitP._norm_const
        return 0.25 * self._lattice_blend(val, params.y * thickness_mult, l_mode, type_blend, val_sign) / (freq * safety)

    @ti.func
    def _sdf_gyroidshell(self, p_local: ti.math.vec3, params: ti.math.vec4,
                         thickness_mult: ti.f32) -> ti.f32:
        # Gyroid-Shell: symmetric two-sided membrane. params: [period, thickness, 0, coord_type]
        p_local = self._apply_coord_transform(p_local, int(params.w))
        safety = self._coord_safety_factor(p_local, int(params.w))
        freq = 2.0 * ti.math.pi / params.x
        sp   = p_local * freq
        val  = (ti.sin(sp.x) * ti.cos(sp.y) +
                ti.sin(sp.y) * ti.cos(sp.z) +
                ti.sin(sp.z) * ti.cos(sp.x))
        half_t = params.y * thickness_mult * 0.5
        d = ti.abs(val) - half_t
        return 0.5 * d / (freq * safety)

    @ti.func
    def _sdf_pipe(self, p_local: ti.math.vec3, params: ti.math.vec4) -> ti.f32:
        r     = ti.Vector([p_local.x, p_local.z]).norm()
        # params: [height, radius, thickness, 0]. `radius` is the MEAN radius
        # (middle of the wall), as Pipe.SDF, aabb_hint and the docs have it;
        # this used to treat it as the outer radius (issue #172).
        r_mid = params.y
        d_r   = ti.abs(r - r_mid) - params.z * 0.5
        d_y   = ti.abs(p_local.y) - params.x * 0.5
        d_vec = ti.Vector([d_r, d_y])
        return ti.min(ti.max(d_vec.x, d_vec.y), 0.0) + ti.Vector([ti.max(d_vec.x, 0.0), ti.max(d_vec.y, 0.0)]).norm()

    @ti.func
    def _sdf_torus(self, p_local: ti.math.vec3, params: ti.math.vec4) -> ti.f32:
        # params: [tx (major r), ty (tube r), 0, 0]
        q = ti.Vector([ti.Vector([p_local.x, p_local.z]).norm() - params.x, p_local.y])
        return q.norm() - params.y

    @ti.func
    def _sdf_cone(self, p_local: ti.math.vec3, params: ti.math.vec4) -> ti.f32:
        # params: [r1 (bottom), r2 (top), height, 0]  — IQ sdCappedCone
        r1, r2, h_full = params.x, params.y, params.z
        h = h_full * 0.5
        qx = ti.Vector([p_local.x, p_local.z]).norm()
        qy = p_local.y
        k1x = r2;  k1y = h
        k2x = r2 - r1;  k2y = 2.0 * h
        cax = qx - ti.min(qx, r1 if qy < 0.0 else r2)
        cay = ti.abs(qy) - h
        dot_num = (k1x - qx) * k2x + (k1y - qy) * k2y
        dot_den = k2x * k2x + k2y * k2y
        t = ti.math.clamp(dot_num / (dot_den + 1e-8), 0.0, 1.0)
        # cb = q - k1 + k2 t (IQ sdCappedCone, as Cone.SDF). This once read
        # q - (k1 + k2 t), which drew every Cone as a ghost or a broken block.
        cbx = qx - k1x + k2x * t
        cby = qy - k1y + k2y * t
        s = -1.0 if (cbx < 0.0 and cay < 0.0) else 1.0
        return s * ti.sqrt(ti.min(cax*cax + cay*cay, cbx*cbx + cby*cby))

    @ti.func
    def _sdf_thread(self, p_local: ti.math.vec3, params: ti.math.vec4) -> ti.f32:
        # params: [±major_r, ±half_len, pitch, taper_r] — mirrors Thread.SDF.
        # major_r < 0: internal thread; half_len < 0: 55 deg Whitworth depth.
        major_r = ti.abs(params.x)
        half_len = ti.abs(params.y)
        pitch = params.z
        depth_k = 0.5412658773652741   # 5/8 * sqrt(3)/2  (60 deg ISO/UN)
        if params.y < 0.0:
            depth_k = 0.6403333333333333   # 2/3 * 0.9605     (55 deg Whitworth)
        r = ti.sqrt(p_local.x * p_local.x + p_local.z * p_local.z)
        h = p_local.y
        two_pi = 2.0 * ti.math.pi
        phi = ti.atan2(p_local.z, p_local.x) - (two_pi / pitch) * h
        phi = phi - two_pi * ti.floor(phi / two_pi + 0.5)
        t = ti.abs(phi) / ti.math.pi
        r_surf = major_r + params.w * h - depth_k * pitch * t
        d_radial = r - r_surf
        if params.x < 0.0:
            d_radial = -d_radial
        return ti.max(d_radial, ti.abs(h) - half_len)

    @ti.func
    def _sdf_helix(self, p_local: ti.math.vec3, params: ti.math.vec4) -> ti.f32:
        # params: [radius, height, pitch, thickness]
        radius, height, pitch, thickness = params.x, params.y, params.z, params.w
        d_clip = ti.abs(p_local.y) - height * 0.5
        angle = ti.atan2(p_local.z, p_local.x)
        len_xz = ti.Vector([p_local.x, p_local.z]).norm()
        val = p_local.y / (pitch + 1e-8) - angle / (2.0 * ti.math.pi)
        k = ti.floor(val + 0.5)
        y_dist = p_local.y - (angle + k * 2.0 * ti.math.pi) * pitch / (2.0 * ti.math.pi)
        d_helix = ti.Vector([len_xz - radius, y_dist]).norm() - thickness
        return ti.max(d_helix, d_clip)

    @ti.func
    def _sdf_pyramid(self, p_local: ti.math.vec3, params: ti.math.vec4) -> ti.f32:
        # IQ sdPyramid — params: [height, base_size, 0, 0]
        # Square-base pyramid: base_size × base_size in XZ, apex at y = +height/2,
        # base at y = -height/2 (object centred at origin).
        h = params.x
        b = ti.max(params.y, 1e-6)
        # Normalise into unit-base space (IQ formula assumes base = 1)
        inv_b = 1.0 / b
        h_n = h * inv_b
        # Shift so base sits at y = 0, then scale XZ to unit space
        px = p_local.x * inv_b
        py = (p_local.y + h * 0.5) * inv_b
        pz = p_local.z * inv_b

        m2 = h_n * h_n + 0.25

        # Fold to positive octant and swap so px >= pz
        px = ti.abs(px); pz = ti.abs(pz)
        if pz > px:
            tmp = px; px = pz; pz = tmp
        px -= 0.5; pz -= 0.5

        # Project into the face plane
        qx = pz
        qy = h_n * py - 0.5 * px
        qz = h_n * px + 0.5 * py

        s  = ti.max(-qx, 0.0)
        t  = ti.math.clamp((qy - 0.5 * pz) / (m2 + 0.25), 0.0, 1.0)

        a  = m2 * (qx + s) * (qx + s) + qy * qy
        bv = m2 * (qx + 0.5 * t) * (qx + 0.5 * t) + (qy - m2 * t) * (qy - m2 * t)

        d2 = 0.0
        if ti.min(qy, -qx * m2 - qy * 0.5) <= 0.0:
            d2 = ti.min(a, bv)

        # Inside/outside sign — avoid ti.sign() which doesn't exist in Taichi.
        # Issue #72: this was `ti.max(qy, -py)`, a transcription bug against
        # the IQ reference (`sign(max(q.z, -p.y))` — sign uses q.z, not
        # q.y). qy is one of the two candidate squared-distance terms (`a`/
        # `bv` above), not a signed quantity the outside test can use on its
        # own; using it here let far-exterior points where qy happens to be
        # very negative (e.g. straight out along the base's ridge
        # direction) get classified as "inside", returning a large-
        # magnitude *negative* distance instead of the correct positive
        # one — magnitude was already numerically correct (sqrt term
        # matches the true Euclidean distance), only the sign was wrong.
        val = ti.max(qz, -py)
        sign_val = 1.0
        if val < 0.0:
            sign_val = -1.0
        d = ti.sqrt((d2 + qz * qz) / m2) * sign_val
        # Issue #172: IQ's sdPyramid ignores the base face. Below the base
        # plane the nearest point is on the base square; inside, the base
        # plane may be nearer than any side face.
        if py < 0.0:
            d = ti.sqrt(ti.max(px, 0.0) ** 2 + ti.max(pz, 0.0) ** 2 + py * py)
        elif d < 0.0:
            d = ti.max(d, -py)

        # Scale result back to world units
        return d * b

    @ti.func
    def _sdf_rounded_box(self, p_local: ti.math.vec3, params: ti.math.vec4) -> ti.f32:
        # params: [hx, hy, hz, radius]
        bounds = ti.Vector([params.x, params.y, params.z])
        r = params.w
        q = ti.abs(p_local) - bounds + r
        return (ti.Vector([ti.max(q.x, 0.0), ti.max(q.y, 0.0), ti.max(q.z, 0.0)]).norm()
                + ti.min(ti.max(q.x, ti.max(q.y, q.z)), 0.0) - r)

    @ti.func
    def _sdf_ellipsoid(self, p_local: ti.math.vec3, params: ti.math.vec4) -> ti.f32:
        # params: [rx, ry, rz, 0]  — IQ approximate ellipsoid SDF
        r = ti.Vector([params.x, params.y, params.z])
        k0 = (p_local / r).norm()
        k1 = (p_local / (r * r)).norm()
        return k0 * (k0 - 1.0) / (k1 + 1e-8)

    @ti.func
    def _sdf_hex_prism(self, p_local: ti.math.vec3, params: ti.math.vec4) -> ti.f32:
        # params: [radius, height, 0, 0]  — IQ sdHexPrism, prism along Y
        r = params.x; h = params.y * 0.5
        kx = -0.8660254; ky = 0.5; kz = 0.57735027
        qx = ti.abs(p_local.x); qz = ti.abs(p_local.z)
        dot_val = ti.min(kx * qx + ky * qz, 0.0)
        qx -= 2.0 * dot_val * kx
        qz -= 2.0 * dot_val * ky
        dx = ti.Vector([qx - ti.math.clamp(qx, -kz * r, kz * r), qz - r]).norm() * (1.0 if qz - r > 0.0 else -1.0)
        dy = ti.abs(p_local.y) - h
        return ti.min(ti.max(dx, dy), 0.0) + ti.Vector([ti.max(dx, 0.0), ti.max(dy, 0.0)]).norm()

    @ti.func
    def _sdf_octahedron(self, p_local: ti.math.vec3, params: ti.math.vec4) -> ti.f32:
        # params: [size, 0, 0, 0]  — IQ exact sdOctahedron
        s = params.x
        q = ti.abs(p_local)
        m = q.x + q.y + q.z - s
        dist = m * 0.57735027  # default: interior diagonal case
        if 3.0 * q.x < m:
            qr = ti.Vector([q.x, q.y, q.z])
            k = ti.math.clamp(0.5 * (qr.z - qr.y + s), 0.0, s)
            dist = ti.Vector([qr.x, qr.y - s + k, qr.z - k]).norm()
        elif 3.0 * q.y < m:
            qr = ti.Vector([q.y, q.z, q.x])
            k = ti.math.clamp(0.5 * (qr.z - qr.y + s), 0.0, s)
            dist = ti.Vector([qr.x, qr.y - s + k, qr.z - k]).norm()
        elif 3.0 * q.z < m:
            qr = ti.Vector([q.z, q.x, q.y])
            k = ti.math.clamp(0.5 * (qr.z - qr.y + s), 0.0, s)
            dist = ti.Vector([qr.x, qr.y - s + k, qr.z - k]).norm()
        return dist

    @ti.func
    def _sdf_rounded_cylinder(self, p_local: ti.math.vec3, params: ti.math.vec4) -> ti.f32:
        # params: [radius, rounding, height, 0] — outer radius / total height,
        # rounding inset (issue #171; must match RoundedCylinder.SDF)
        ra = params.x; rb = params.y; h = params.z * 0.5
        d = ti.Vector([ti.Vector([p_local.x, p_local.z]).norm() - ra + rb, ti.abs(p_local.y) - h + rb])
        return (ti.min(ti.max(d.x, d.y), 0.0)
                + ti.Vector([ti.max(d.x, 0.0), ti.max(d.y, 0.0)]).norm() - rb)

    @ti.func
    def _sdf_link(self, p_local: ti.math.vec3, params: ti.math.vec4) -> ti.f32:
        # params: [length (half), ring_r, tube_r, 0]  — IQ sdLink
        le = params.x; ring_r = params.y; tube_r = params.z
        q = ti.Vector([p_local.x, ti.max(ti.abs(p_local.y) - le, 0.0), p_local.z])
        return ti.Vector([ti.Vector([q.x, q.y]).norm() - ring_r, q.z]).norm() - tube_r

    @ti.func
    def _sdf_triangular_prism(self, p_local: ti.math.vec3, params: ti.math.vec4) -> ti.f32:
        # params: [base_radius, height, 0, 0]  — IQ sdTriPrism, triangle in XY, prism along Z
        hx = params.x; hy = params.y * 0.5
        q = ti.abs(p_local)
        d_z = q.z - hy
        d_xy = ti.max(q.x * 0.866025 + p_local.y * 0.5, -p_local.y) - hx * 0.5
        return ti.max(d_z, d_xy)

    @ti.func
    def _sdf_cut_sphere(self, p_local: ti.math.vec3, params: ti.math.vec4) -> ti.f32:
        # params: [radius, cut_height, 0, 0]  — IQ sdCutSphere
        r = params.x; h = params.y
        w = ti.sqrt(ti.max(r * r - h * h, 0.0))
        qx = ti.Vector([p_local.x, p_local.z]).norm()
        qy = p_local.y
        s = (h - r) * qx * qx + w * w * (h + r - 2.0 * qy)
        dist = 0.0
        if s < 0.0:
            dist = ti.sqrt(qx * qx + qy * qy) - r
        elif qx < w:
            dist = h - qy
        else:
            dist = ti.sqrt((qx - w) * (qx - w) + (qy - h) * (qy - h))
        return dist

    @ti.func
    def _sdf_cut_hollow_sphere(self, p_local: ti.math.vec3, params: ti.math.vec4) -> ti.f32:
        # params: [radius, cut_height, thickness, 0]  — IQ sdCutHollowSphere
        r = params.x; h = params.y; t = params.z
        w = ti.sqrt(ti.max(r * r - h * h, 0.0))
        qx = ti.Vector([p_local.x, p_local.z]).norm()
        qy = p_local.y
        d = ti.abs(ti.sqrt(qx * qx + qy * qy) - r)
        if h * qx < w * qy:
            d = ti.sqrt((qx - w) * (qx - w) + (qy - h) * (qy - h))
        return d - t

    @ti.func
    def _sdf_solid_angle(self, p_local: ti.math.vec3, params: ti.math.vec4) -> ti.f32:
        # params: [radius, half_angle, 0, 0]  — IQ sdSolidAngle
        ra = params.x; ha = params.y
        cx = ti.sin(ha); cy = ti.cos(ha)
        qx = ti.Vector([p_local.x, p_local.z]).norm()
        qy = p_local.y
        l = ti.sqrt(qx * qx + qy * qy) - ra
        dot_qc = qx * cx + qy * cy
        clamped = ti.math.clamp(dot_qc, 0.0, ra)
        mx = qx - cx * clamped
        my = qy - cy * clamped
        m = ti.sqrt(mx * mx + my * my)
        sgn = 1.0 if cy * qx - cx * qy > 0.0 else -1.0
        return ti.max(l, m * sgn)

    @ti.func
    def _sdf_round_cone(self, p_local: ti.math.vec3, params: ti.math.vec4) -> ti.f32:
        # IQ sdRoundCone — params: [r1 (base), r2 (apex), height, 0]
        # Axis along Y; base at y = -height/2, apex at y = +height/2.
        r1, r2, h = params.x, params.y, params.z
        b  = (r1 - r2) / h
        a  = ti.sqrt(ti.max(1.0 - b * b, 0.0))
        # Shift so base sits at py = 0
        py = p_local.y + h * 0.5
        qx = ti.Vector([p_local.x, p_local.z]).norm()
        qy = py
        k  = qx * (-b) + qy * a
        dist = qx * a + qy * b - r1  # lateral surface default
        if k < 0.0:
            dist = ti.sqrt(qx * qx + qy * qy) - r1
        elif k > a * h:
            dist = ti.sqrt(qx * qx + (qy - h) * (qy - h)) - r2
        return dist

    @ti.func
    def _sdf_death_star(self, p_local: ti.math.vec3, params: ti.math.vec4) -> ti.f32:
        # IQ sdDeathStar — params: [ra (outer r), rb (cut r), d (separation), 0]
        # Main sphere centred at origin; cutting sphere at (d, 0, 0).
        ra, rb, d = params.x, params.y, params.z
        a  = (ra * ra - rb * rb + d * d) / (2.0 * d)
        b  = ti.sqrt(ti.max(ra * ra - a * a, 0.0))
        px = p_local.x
        py = ti.Vector([p_local.y, p_local.z]).norm()
        # Default: outer shell minus the hollow
        d1 = ti.sqrt(px * px + py * py) - ra
        d2 = ti.sqrt((px - d) * (px - d) + py * py) - rb
        dist = ti.max(d1, -d2)
        if px * b - py * a > d * ti.max(b - py, 0.0):
            dist = ti.sqrt((px - a) * (px - a) + (py - b) * (py - b))
        return dist

    @ti.func
    def _sdf_vesica(self, p_local: ti.math.vec3, params: ti.math.vec4) -> ti.f32:
        # IQ sdVesica — params: [r (sphere r), d (half-separation), 0, 0]
        # Lens formed by two spheres of radius r with centres at ±d on Y axis.
        r, d = params.x, params.y
        b  = ti.sqrt(ti.max(r * r - d * d, 0.0))
        qx = ti.Vector([p_local.x, p_local.z]).norm()
        qy = p_local.y
        # Default: outer sphere distance
        dist = ti.sqrt((qx + d) * (qx + d) + qy * qy) - r
        if (qy - b) * d > qx * b:
            dist = ti.sqrt(qx * qx + (qy - b) * (qy - b))
        return dist

    # ──────────────────────────────────────────────────────────────────────
    # RISC dispatch catalog  (see Docs/ROADMAP.md → RISC Optimisation Overhaul)
    # ──────────────────────────────────────────────────────────────────────
    # The four functions below are the canonical SDF call sites used by every
    # render kernel. Future phases will progressively replace them with a
    # baked narrow-band voxel sample, until only `bake_scene_to_grid` still
    # calls `evaluate_primitive`.
    #
    #   evaluate_primitive(type_id, p, center, orientation, params)
    #       Leaf primitive dispatch — the 32-way if/elif that inlines every
    #       `_sdf_*` body. To be confined to bake-time in Phase 6.
    #
    #   evaluate_single_sdf(obj_idx, p)
    #       One object including its 2-operand CSG. Phase 4 will lift the
    #       2-operand cap into a flat csg_nodes[] tree.
    #
    #   scene_sdf_with_id(p, show_refs)
    #       O(N) linear scan over obj_buffer. Used as the BVH fallback.
    #
    #   scene_sdf_with_id_bvh(p, show_refs)
    #       Canonical scene query — stack-based BVH traversal, falls through
    #       to the linear scan when no BVH is built.
    # ──────────────────────────────────────────────────────────────────────
    @ti.func
    def evaluate_primitive(self, type_id, p, center, orientation, params, d_total: ti.f32):
        """Evaluate the signed-distance function for a single primitive.

        d_total : ignored. It drove the adaptive lattice LOD, removed in
                  October 2026; the argument stays so existing callers
                  (MarchingCubes, user kernels) keep their signatures.
        """
        p_local = self.rotate_vector(p - center, self.quat_inv(orientation))
        dist    = 1e10

        # --- Field influence (lattice thickness / type blending) ---
        field_val = 0.0
        if ti.static(self.has_field):
            if self.enable_field_influence[None]:
                field_val = self.field_obj.sample(p) * self.field_influence_strength[None]

        l_mode         = params.z
        thickness_mult = 1.0
        type_blend     = -1.0
        val_sign       = 1.0

        # Lattice.invert rides on params.z as a +_LATTICE_INVERT_OFFSET
        # (see _lattice_mode_param); strip it before the field modes below.
        if l_mode >= _LATTICE_INVERT_OFFSET - 0.5:
            l_mode -= _LATTICE_INVERT_OFFSET
            val_sign = -1.0

        if l_mode >= 19.5:
            l_mode -= 20.0
            if ti.static(self.has_field) and self.enable_field_influence[None]:
                type_blend = ti.math.clamp(field_val, 0.0, 1.0)
        elif l_mode >= 9.5:
            l_mode -= 10.0
            if ti.static(self.has_field) and self.enable_field_influence[None]:
                thickness_mult = ti.math.clamp(field_val, 0.1, 2.0)

        # Per-type compile-time gating (Apr 2026).  Each branch is wrapped in
        # `ti.static(N in self.used_type_ids)` so types absent from the scene
        # are dead-code eliminated when evaluate_primitive is inlined.  Saves
        # 30–60s on cold compile for typical scenes.  Always-compiled staples
        # (Box/Sphere/Cylinder) are forced into used_type_ids in __init__.
        if ti.static(0 in self.used_type_ids):
            if type_id == 0:
                dist = self._sdf_box(p_local, params)
        if ti.static(1 in self.used_type_ids):
            if type_id == 1:
                dist = self._sdf_sphere(p_local, params)
        if ti.static(2 in self.used_type_ids):
            if type_id == 2:
                dist = self._sdf_cylinder(p_local, params)
        if ti.static(3 in self.used_type_ids):
            if type_id == 3:
                dist = self._sdf_gyroid(p_local, params, thickness_mult, l_mode, type_blend, val_sign)
        if ti.static(4 in self.used_type_ids):
            if type_id == 4:
                dist = self._sdf_schwarzp(p_local, params, thickness_mult, l_mode, type_blend, val_sign)
        if ti.static(5 in self.used_type_ids):
            if type_id == 5:
                dist = self._sdf_schwarzd(p_local, params, thickness_mult, l_mode, type_blend, val_sign)
        if ti.static(6 in self.used_type_ids):
            if type_id == 6:
                dist = self._sdf_gridlattice(p_local, params, thickness_mult, l_mode)
        if ti.static(7 in self.used_type_ids):
            if type_id == 7:
                dist = self._sdf_lidinoid(p_local, params, thickness_mult, l_mode, type_blend, val_sign)
        if ti.static(8 in self.used_type_ids):
            if type_id == 8:
                dist = self._sdf_neovius(p_local, params, thickness_mult, l_mode, type_blend, val_sign)
        if ti.static(9 in self.used_type_ids):
            if type_id == 9:
                dist = self._sdf_thread(p_local, params)
        if ti.static(14 in self.used_type_ids):
            if type_id == 14:
                dist = self._sdf_pipe(p_local, params)
        if ti.static(10 in self.used_type_ids):
            if type_id == 10:
                dist = self._sdf_torus(p_local, params)
        if ti.static(12 in self.used_type_ids):
            if type_id == 12:
                dist = self._sdf_cone(p_local, params)
        if ti.static(13 in self.used_type_ids):
            if type_id == 13:
                dist = self._sdf_helix(p_local, params)
        if ti.static(15 in self.used_type_ids):
            if type_id == 15:
                dist = self._sdf_pyramid(p_local, params)
        if ti.static(16 in self.used_type_ids):
            if type_id == 16:
                dist = self._sdf_rounded_box(p_local, params)
        if ti.static(17 in self.used_type_ids):
            if type_id == 17:
                dist = self._sdf_ellipsoid(p_local, params)
        if ti.static(18 in self.used_type_ids):
            if type_id == 18:
                dist = self._sdf_hex_prism(p_local, params)
        if ti.static(19 in self.used_type_ids):
            if type_id == 19:
                dist = self._sdf_octahedron(p_local, params)
        if ti.static(20 in self.used_type_ids):
            if type_id == 20:
                dist = self._sdf_rounded_cylinder(p_local, params)
        if ti.static(21 in self.used_type_ids):
            if type_id == 21:
                dist = self._sdf_link(p_local, params)
        if ti.static(22 in self.used_type_ids):
            if type_id == 22:
                dist = self._sdf_triangular_prism(p_local, params)
        if ti.static(23 in self.used_type_ids):
            if type_id == 23:
                dist = self._sdf_cut_sphere(p_local, params)
        if ti.static(24 in self.used_type_ids):
            if type_id == 24:
                dist = self._sdf_cut_hollow_sphere(p_local, params)
        if ti.static(25 in self.used_type_ids):
            if type_id == 25:
                dist = self._sdf_solid_angle(p_local, params)
        if ti.static(26 in self.used_type_ids):
            if type_id == 26:
                dist = self._sdf_round_cone(p_local, params)
        if ti.static(27 in self.used_type_ids):
            if type_id == 27:
                dist = self._sdf_death_star(p_local, params)
        if ti.static(28 in self.used_type_ids):
            if type_id == 28:
                dist = self._sdf_vesica(p_local, params)
        if ti.static(29 in self.used_type_ids):
            if type_id == 29:
                dist = self._sdf_fischerkoch(p_local, params, thickness_mult, l_mode, type_blend, val_sign)
        if ti.static(30 in self.used_type_ids):
            if type_id == 30:
                dist = self._sdf_splitp(p_local, params, thickness_mult, l_mode, type_blend, val_sign)
        if ti.static(31 in self.used_type_ids):
            if type_id == 31:
                dist = self._sdf_gyroidshell(p_local, params, thickness_mult)
        if ti.static(32 in self.used_type_ids) and type_id == 32:
            # Phase 11: Fluid metaball SDF.
            # Particle positions are in world space, so query with the original
            # world-space point p (not p_local, which would subtract the fluid
            # center — kept at [0,0,0] so they are equal, but explicit is safer).
            # params.x holds the fluid system index stored at sync time.
            # ti.static unrolls the loop at compile time so each branch is a
            # direct method call with no runtime overhead.
            if ti.static(len(self.fluid_systems) > 0):
                for fi in ti.static(range(len(self.fluid_systems))):
                    if int(params.x) == fi:
                        dist = self.fluid_systems[fi].SDF(p)

        if ti.static(33 in self.used_type_ids) and type_id == 33:
            # Polyhedron/Spline/Sweep/LineSegments/RevolutionSolid/MeshObject —
            # each bakes its own private SDF grid at construction time and
            # implements its own center/orientation handling internally (or,
            # for Spline/Sweep/LineSegments, takes world-space points directly
            # with no center at all) — so query with the original world-space
            # point p, not p_local. params.x holds the index into
            # self.grid_objects assigned at sync time.
            # Live IR entries: one block per share group (structure and
            # guard kind), not per object. Each object reads its values and
            # guard from ir_params at its own base (params.y), so edits need
            # no recompile and repeated structures compile once (_IREntry).
            # Twisted/sheared fields overestimate distance: see
            # _ir_guard_values.
            for grp in ti.static(range(len(self._ir_groups))):
                if int(params.z) == grp + 1:
                    base = int(params.y)
                    dist = ti.static(self._ir_group_sdf(grp))(p, base)
                    gd = ti.static(self._ir_group_guard(grp))
                    if ti.static(gd[0]):
                        g = base + ti.static(gd[2])
                        lo = ti.Vector([self.ir_params[g], self.ir_params[g + 1], self.ir_params[g + 2]])
                        hi = ti.Vector([self.ir_params[g + 3], self.ir_params[g + 4], self.ir_params[g + 5]])
                        outside = ti.max(ti.max(lo - p, p - hi), 0.0).norm()
                        if outside > self.ir_params[g + 6]:
                            dist = outside
                        elif ti.static(gd[1] and len(gd[5]) > 0):
                            # Twists about different axes: carry the point and
                            # the step's radius through the stack, outermost
                            # first. Each twist stretches a ball of radius rho
                            # about q by at most (w + sqrt(w^2 + 4)) / 2,
                            # w = |k| (r + rho), r = q's distance from its axis.
                            q = p
                            rho = ti.abs(dist)
                            l_p = self.ir_params[g + 8]
                            for ti_d in ti.static(range(len(gd[5]))):
                                ax = ti.static(gd[5][ti_d])
                                u = ti.static(0 if ax != 0 else 1)
                                v = ti.static(2 if ax != 2 else 1)
                                kk = self.ir_params[base + 4 * ti_d]
                                c = ti.Vector([self.ir_params[base + 4 * ti_d + 1], self.ir_params[base + 4 * ti_d + 2],
                                               self.ir_params[base + 4 * ti_d + 3]])
                                rr = q - c
                                w = ti.abs(kk) * (ti.sqrt(rr[u] * rr[u] + rr[v] * rr[v]) + rho)
                                l_i = 0.5 * (w + ti.sqrt(w * w + 4.0))
                                l_p *= l_i
                                rho *= l_i
                                ang = kk * rr[ax]
                                cs = ti.cos(ang)
                                sn = ti.sin(ang)
                                q_new = rr
                                q_new[u] = cs * rr[u] - sn * rr[v]
                                q_new[v] = sn * rr[u] + cs * rr[v]
                                q = q_new + c
                            dist /= ti.min(l_p, 1.0 / self.ir_params[g + 7])
                        elif ti.static(gd[1]):
                            # A step of at most |dist| stays within
                            # radius r + |dist| of the twist axis,
                            # where the twist stretches space by at
                            # most (a + sqrt(a^2 + 4)) / 2, a = |k|(r + |dist|).
                            q = p - ti.Vector([self.ir_params[base + 1], self.ir_params[base + 2], self.ir_params[base + 3]])
                            r2 = 0.0
                            for ax in ti.static(range(3)):
                                if ti.static(ax != gd[3]):
                                    r2 += q[ax] * q[ax]
                            # A stack of same-axis twists is one twist of
                            # rate sum(k_i); each twist's PARAMs are 4 slots.
                            k_sum = 0.0
                            for ti_d in ti.static(range(gd[4])):
                                k_sum += self.ir_params[base + 4 * ti_d]
                            a = ti.abs(k_sum) * (ti.sqrt(r2) + ti.abs(dist))
                            l_p = 0.5 * (a + ti.sqrt(a * a + 4.0)) * self.ir_params[g + 8]
                            dist /= ti.min(l_p, 1.0 / self.ir_params[g + 7])
                        else:
                            dist *= self.ir_params[g + 7]
            if ti.static(len(self.grid_objects) > 0):
                for gi in ti.static(range(len(self.grid_objects))):
                    # Anything not live bakes its values in at trace time,
                    # as before: one block per object.
                    if ti.static(not self._ir_live(gi)):
                        if int(params.x) == gi:
                            dist = self.grid_objects[gi].SDF(p)
                            guard = ti.static(self._ir_frozen_guard(gi))
                            if ti.static(guard[0]):
                                lo = ti.Vector(ti.static(guard[1]))
                                hi = ti.Vector(ti.static(guard[2]))
                                outside = ti.max(ti.max(lo - p, p - hi), 0.0).norm()
                                if outside > ti.static(guard[3]):
                                    dist = outside
                                else:
                                    dist *= ti.static(guard[4])

        return dist

    @ti.func
    def _eval_obj_sdf(self, obj, p, d_total: ti.f32):
        """Evaluate a single object's SDF given a pre-fetched ObjectData struct.

        Split from evaluate_single_sdf so callers that need to evaluate the same
        object at multiple points (e.g. the normal stencil) can fetch the
        obj_buffer entry once instead of N times.
        """
        d1 = 1e10
        # Live enable/disable toggle: a disabled object reports "no hit"
        # everywhere. Every SDF query in the renderer (visibility, shadows,
        # reflections/glass, the SDF-cache bake, voxel export) funnels
        # through this one function, so this single check hides the object
        # uniformly across all of them.
        if obj.is_enabled != 0:
            d1 = self.evaluate_primitive(obj.type_id, p, obj.center, obj.orientation, obj.params, d_total)

            # Compile-time gate (Apr 2026): if no object in the scene was
            # constructed with a CSG operation the entire block — including the
            # second evaluate_primitive() call which would otherwise inline the
            # whole 33-branch dispatch a second time — is dead-code eliminated.
            if ti.static(self.has_csg):
                if obj.csg_mode != 0 and obj.csg_mode < _IR_CSG_MODE_OFFSET:
                    d2 = self.evaluate_primitive(obj.aux_type_id, p, obj.aux_center, obj.aux_orientation, obj.aux_params, d_total)
                    k = obj.csg_k
                    if obj.csg_mode == 1: # Union
                        h = ti.math.clamp(0.5 + 0.5 * (d2 - d1) / k, 0.0, 1.0) if k > 0 else 0.0
                        if k > 0: d1 = ti.math.mix(d2, d1, h) - k * h * (1.0 - h)
                        else: d1 = ti.min(d1, d2)
                    elif obj.csg_mode == 2: # Subtraction
                        if k > 0:
                            h = ti.math.clamp(0.5 - 0.5 * (d1 + d2) / k, 0.0, 1.0)
                            d1 = ti.math.mix(d1, -d2, h) + k * h * (1.0 - h)
                        else:
                            d1 = ti.max(d1, -d2)
                    elif obj.csg_mode == 3: # Intersection
                        if k > 0:
                            h = ti.math.clamp(0.5 - 0.5 * (d2 - d1) / k, 0.0, 1.0)
                            d1 = ti.math.mix(d2, d1, h) + k * h * (1.0 - h)
                        else:
                            d1 = ti.max(d1, d2)
        return d1

    @ti.func
    def evaluate_single_sdf(self, obj_idx, p, d_total: ti.f32):
        obj = self.obj_buffer[obj_idx]
        return self._eval_obj_sdf(obj, p, d_total)

    @ti.func
    def get_object_sdf(self, obj_idx: ti.i32, p: ti.math.vec3, d_total: ti.f32):
        # Runtime dispatch via obj_buffer — eliminates ti.static unroll over N objects.
        # d_total: ignored (see evaluate_primitive).
        return self.evaluate_single_sdf(obj_idx, p, d_total)


    @ti.func
    def scene_sdf_with_id(self, p, show_refs: ti.i32, d_total: ti.f32, forced_obj: ti.i32 = -1):
        """Linear scan using runtime obj_buffer dispatch — no ti.static unrolling.

        `ti.loop_config(serialize=True)` is required here: Taichi auto-
        parallelises a range-for across GPU threads whenever it ends up as
        the outermost loop of the compiled kernel — which happens whenever
        this @ti.func is called with no other enclosing loop (e.g. every
        real render path, which always calls this nested inside a march/
        pixel loop, never hit it; but any direct call — object picking,
        tests, tooling — does). Parallel threads then race on the shared
        `min_dist`/`target_id` locals, so on GPU backends the "min" update
        below silently loses every object but the one whichever thread
        wins the race last happens to have (observed: always index 0 on
        Metal). Forcing serial execution makes the reduction well-defined
        regardless of call-site nesting, matching scene_sdf_with_id_bvh's
        while-loop (never auto-parallelised) which was unaffected.
        """
        min_dist  = 1e10
        target_id = -1
        begin, end = 0, self.num_objects[None]
        if forced_obj >= 0:
            begin, end = forced_obj, forced_obj + 1
        ti.loop_config(serialize=True)
        for i in range(begin, end):
            if forced_obj >= 0 or show_refs or self.obj_buffer[i].is_ref == 0:
                d = self.evaluate_single_sdf(i, p, d_total)
                if d < min_dist:
                    min_dist  = d
                    target_id = i
        return min_dist, target_id

    @ti.func
    def apply_slicing(self, d, p):
        # Compile-time gate (Apr 2026): when Scene(enable_slicing=False) the
        # entire 6-iteration loop disappears, removing ~6× plane-eval inlines
        # from every kernel that calls apply_slicing.  Slice state itself is
        # still UI-toggleable at runtime when enabled.
        #
        # `ti.loop_config(serialize=True)` is required here for the same
        # reason as scene_sdf_with_id (#53): this range-for mutates the
        # running `d` across iterations, and becomes the outermost loop of
        # the compiled kernel whenever apply_slicing (directly, or via
        # get_normal_optimized/get_normal_forward_diff) is called with no
        # enclosing loop. That path is live today: _closest_point_kernel
        # and _surface_normal_kernel (used by the public closest_point()/
        # surface_normal() APIs) call get_normal_optimized straight from
        # kernel top-level scope with no wrapping loop, unlike every render
        # path which nests it inside a march/pixel loop. On GPU backends
        # this races the `d` accumulation across slice planes, silently
        # collapsing multi-plane slicing to a single plane's contribution.
        if ti.static(self.has_slices):
            ti.loop_config(serialize=True)
            for i in range(self.num_slices):
                state = self.slices[i].state
                if state != 0:
                    plane = self.slices[i].data
                    n = ti.Vector([plane.x, plane.y, plane.z])
                    dist = plane.w

                    plane_d = p.dot(n) - dist
                    if state == 1: # Normal
                        d = ti.max(d, plane_d)
                    elif state == 2: # Reverse
                        d = ti.max(d, -plane_d)
                    elif state == 3: # Cut
                        d = ti.max(d, ti.abs(plane_d) - 0.025)
        return d

    # --- OPTIMIZATION: Optimized Normal Calculation ---
    @ti.func
    def get_normal_optimized(self, p, obj_idx: ti.i32):
        # Hoist the obj_buffer fetch: the 4 stencil samples all evaluate the
        # same object, so fetching the struct once avoids 3 redundant field
        # reads per normal.
        obj = self.obj_buffer[obj_idx]
        h = 0.0005
        k = ti.Matrix([[1.0, -1.0, -1.0], [-1.0, -1.0, 1.0], [-1.0, 1.0, -1.0], [1.0, 1.0, 1.0]])

        # Issue #61: a runtime loop over the 4 stencil taps instead of 4
        # separately-written calls — the previous form gave the compiler 4
        # independent call sites to `_eval_obj_sdf`, each inlining the full
        # evaluate_primitive() dispatch tree (one branch per type ID plus
        # the grid_objects/fluid_systems ti.static unrolls), quadrupling
        # this function's contribution to compiled IR size at every one of
        # its ~5 call sites project-wide. That duplication is what pushed a
        # large downstream scene over a Taichi-internal AST-transformer
        # crash threshold in the Direct-tier kernel. A real (non-
        # ti.static) loop compiles the body once; `serialize=True` is
        # required because two call sites (_closest_point_kernel,
        # _surface_normal_kernel) invoke this with no enclosing pixel loop,
        # so on GPU backends this loop would otherwise become the kernel's
        # outermost loop and get auto-parallelised, racing the `n`
        # accumulation across threads (same hazard documented on
        # apply_slicing above).
        n = ti.Vector([0.0, 0.0, 0.0])
        ti.loop_config(serialize=True)
        for s in range(4):
            tap = ti.Vector([k[s, 0], k[s, 1], k[s, 2]])
            p_s = p + tap * h
            d_s = self.apply_slicing(self._eval_obj_sdf(obj, p_s, 0.0), p_s)
            n += tap * d_s

        return n.normalized()


    @ti.func
    def point_to_aabb_distance(self, p: ti.math.vec3, box_min: ti.math.vec3, box_max: ti.math.vec3) -> ti.f32:
        """Distance from point p to the surface of an AABB (0 if inside)."""
        dx = ti.max(box_min.x - p.x, p.x - box_max.x, 0.0)
        dy = ti.max(box_min.y - p.y, p.y - box_max.y, 0.0)
        dz = ti.max(box_min.z - p.z, p.z - box_max.z, 0.0)
        return ti.sqrt(dx * dx + dy * dy + dz * dz)

    @ti.func
    def scene_sdf_with_id_bvh(self, p: ti.math.vec3, show_refs: ti.i32, d_total: ti.f32):
        """BVH-accelerated SDF evaluation — stack-based iterative traversal.

        Reduces SDF evaluations from O(N) to O(log N) for well-separated objects.
        Falls back to linear scan when BVH is not built.

        d_total : ignored (see evaluate_primitive).
        """
        min_dist = 1e10
        target_id = -1
        used_cell_path = 0

        # Issue #65 Phase C: opt-in per-cell candidate lists. Off by default
        # (use_cell_lists[None] == 0), in which case this whole block is a
        # single false branch read and falls straight through to the
        # unmodified BVH walk below.
        #
        # Issue #82 B2: _cell_lists_pref is fixed at Scene construction (the
        # cell_lists setter warns it cannot change a kernel already traced —
        # see the setter below), so ti.static(self._cell_lists_pref) is a
        # legitimate compile-time gate, unlike the runtime use_cell_lists[None]
        # check it wraps (which still must stay, since _build_cell_lists can
        # dynamically disable cell lists for fluid scenes, degenerate AABBs,
        # or a missing BVH even when the pref is on). Without this outer
        # ti.static, every one of scene_sdf_with_id_bvh's 16 call sites paid
        # to compile this whole candidate-loop block — including its own
        # copy of _eval_obj_sdf — even though it is dead in every scene that
        # doesn't opt in (the large majority).
        if ti.static(self._cell_lists_pref):
            if self.use_cell_lists[None] != 0:
                dmin = self.cell_domain_min[None]
                dmax = self.cell_domain_max[None]
                if (p.x >= dmin.x and p.x <= dmax.x and
                        p.y >= dmin.y and p.y <= dmax.y and
                        p.z >= dmin.z and p.z <= dmax.z):
                    step = self.cell_step[None]
                    D = self.cell_lists_dim
                    ci = ti.min(ti.cast((p.x - dmin.x) / step.x, ti.i32), D - 1)
                    cj = ti.min(ti.cast((p.y - dmin.y) / step.y, ti.i32), D - 1)
                    ck = ti.min(ti.cast((p.z - dmin.z) / step.z, ti.i32), D - 1)
                    if self.cell_overflow[ci, cj, ck] == 0:
                        cell_min = dmin + ti.Vector([float(ci), float(cj), float(ck)]) * step
                        cell_max = cell_min + step
                        # Correctness floor: any object NOT in this cell's
                        # candidate list has no surface inside the cell, so the
                        # true distance from p to that object's surface is at
                        # least the distance from p to the cell's own boundary.
                        boundary_dist = ti.min(
                            ti.min(p.x - cell_min.x, cell_max.x - p.x),
                            ti.min(
                                ti.min(p.y - cell_min.y, cell_max.y - p.y),
                                ti.min(p.z - cell_min.z, cell_max.z - p.z),
                            ),
                        )
                        min_dist = boundary_dist
                        cnt = self.cell_count[ci, cj, ck]
                        # ti.loop_config(serialize=True) required here for the
                        # same reason as scene_sdf_with_id (#53): this range-for
                        # mutates the running min_dist/target_id across
                        # iterations and becomes the outermost loop of the
                        # compiled kernel whenever this @ti.func is called with
                        # no other enclosing loop (object picking, tests,
                        # ray_cast) — Taichi would otherwise auto-parallelise it
                        # across GPU threads and race the reduction.
                        ti.loop_config(serialize=True)
                        for s in range(cnt):
                            oid = self.cell_candidates[ci, cj, ck, s]
                            obj = self.obj_buffer[oid]
                            if show_refs or obj.is_ref == 0:
                                d = self._eval_obj_sdf(obj, p, d_total)
                                if d < min_dist:
                                    min_dist = d
                                    target_id = oid
                        used_cell_path = 1

        if used_cell_path != 0:
            pass
        elif ti.static(self.num_bvh_nodes == 0):
            # Issue #82 B1: num_bvh_nodes is a baked Python int, so this
            # condition was already a compile-time constant — but without
            # ti.static, Taichi's build_If still traces BOTH branches into
            # the frontend IR (see ast_transformer.py build_If: only a
            # literal ti.static(...) wrapper makes a branch compile-time).
            # That meant every one of scene_sdf_with_id_bvh's 16 call sites
            # was paying to compile a full second copy of _eval_obj_sdf
            # (linear-scan fallback) that can never execute once a BVH
            # exists. ti.static here drops that dead copy from the IR
            # entirely in the (default) BVH-present case.
            min_dist, target_id = self.scene_sdf_with_id(p, show_refs, d_total)
        else:
            # Fixed-size stack (depth 16 handles up to 2^15 objects; max_objects=128 needs ~7)
            stack = ti.Vector([0] * 16, dt=ti.i32)
            stack_ptr = 0
            stack[0] = self.root_idx[None]

            while stack_ptr >= 0:
                node_idx = stack[stack_ptr]
                stack_ptr -= 1

                if node_idx == -1:
                    continue

                node = self.bvh_nodes[node_idx]

                # Cull subtree: if the closest point on the AABB is already farther
                # than our current best distance, no geometry inside can be closer.
                #
                # Issue #71: point_to_aabb_distance is unsigned (0 whenever p is
                # inside the box), but min_dist can be negative (p already found
                # inside some other object's solid interior). Comparing those
                # directly — d_box >= min_dist — would cull this leaf as soon as
                # ANY earlier object reports a negative distance, even though a
                # box-distance of 0 means p is inside THIS leaf's AABB too and its
                # object could report an arbitrarily more negative distance still.
                # Only the d_box > 0 (p strictly outside the box) case is a valid
                # lower bound to cull against; d_box == 0 must always be visited.
                # Unbounded fields and enclosure-only certificates cannot
                # justify this exact-field lower-bound comparison.
                d_box = self.point_to_aabb_distance(p, node.min, node.max)
                if (node.flags & (BVH_FLAG_UNBOUNDED | BVH_FLAG_POINT_UNSAFE)) == 0 and d_box > 0.0 and d_box >= min_dist:
                    continue

                if node.obj_id != -1:
                    # Leaf node: evaluate this object's full SDF
                    obj = self.obj_buffer[node.obj_id]
                    if show_refs or obj.is_ref == 0:
                        d = self._eval_obj_sdf(obj, p, d_total)
                        if d < min_dist:
                            min_dist = d
                            target_id = node.obj_id
                else:
                    # Internal node: push farther child first so nearer pops first (tighter min_dist sooner)
                    d_l = 1e10  # sentinel: -1 child must never win the near comparison
                    if node.left != -1:
                        d_l = self.point_to_aabb_distance(p, self.bvh_nodes[node.left].min, self.bvh_nodes[node.left].max)
                    d_r = 1e10
                    if node.right != -1:
                        d_r = self.point_to_aabb_distance(p, self.bvh_nodes[node.right].min, self.bvh_nodes[node.right].max)

                    near, far = node.left, node.right
                    if d_r < d_l:
                        near, far = node.right, node.left

                    if far != -1 and stack_ptr < 15:
                        stack_ptr += 1
                        stack[stack_ptr] = far
                    if near != -1 and stack_ptr < 15:
                        stack_ptr += 1
                        stack[stack_ptr] = near

        return min_dist, target_id














    # --- PASS 1: VISIBILITY KERNEL (Lean & Fast) ---

    # --- Helper: Render Overlays (Extracted to keep kernel clean) ---




    # ── Rendering Mode Helpers ────────────────────────────────────────────────



    # ── RAY TRACE MODE ────────────────────────────────────────────────────────
    # Progressive path tracer.  Each call shoots one sample per pixel and
    # accumulates into rt_accum / rt_sample_count.  _rt_tonemap() then
    # averages the buffer and writes an ACES-tonemapped result to pixels_accum.
    # The image starts noisy on frame 1 and converges toward photorealism over
    # hundreds of samples (~10 s at 60 fps).







    def _needs_visibility(self) -> bool:
        """True when something will actually read the visibility G-buffer.

        The raster image never does — render_raytrace_motion traces its own
        primary rays. The only *per-frame* consumers of ``vis_id``/``vis_depth``
        are:

          * ``apply_overhang_overlay`` (gated on ``show_overhang`` + a build volume)
          * ``apply_feature_overlay`` (gated on ``show_feature_overlay`` + a check)
          * ``_apply_highlight_overlay`` — only once something is selected;
            with no selection its per-pixel test can never fire (the same
            ``picked_object_id >= 0`` gate the display path already applies).

        All default to off, so the common case skips the pass entirely — saving
        both a full per-frame sphere-trace and, because an uncalled Taichi
        kernel is never traced, roughly half of tier 0's cold compile.

        Issue #81: this used to return True for ``material_selection`` alone,
        i.e. whenever picking was *enabled* rather than whenever anything was
        actually *picked*. That cost such scenes twice over — 9.0 s of cold
        compile warmed at startup (measured, 19-distinct-type scene: 15.0 s
        total vs 5.5 s with the pass skipped) plus a full-resolution
        sphere-trace every frame that nothing read. Picking does not need the
        pass to run speculatively: ``pick_object_at`` populates the G-buffer on
        demand. So the gate is now the selection itself, and the compile is
        deferred to the first click that needs it.

        Deliberately permissive within that: it returns True whenever a
        consumer *could* run this frame, not only when one definitely will, so
        the G-buffer is never stale for something that reads it.
        """
        return bool(
            (self.show_overhang and self.build_volume is not None)
            or self._feature_overlay_ready()
            or self.picked_object_id >= 0
        )






    # ── Printability / Overhang ───────────────────────────────────────────────

    @ti.kernel
    def fill_printability_grid(self,
                               out:  ti.template(),
                               gmin: ti.types.vector(3, ti.f32),
                               cell: ti.types.vector(3, ti.f32),
                               nx: ti.i32, ny: ti.i32, nz: ti.i32):
        """
        Sample the scene SDF at cell centres into *out* (a 3-D ti.field of f32).

        Used by PrintabilityAnalyser to voxelise the scene for overhang
        detection without requiring Python-level SDF access.

        Parameters
        ----------
        out        : ti.field(ti.f32, shape=(N, N, N))
            Output grid — caller allocates with the desired resolution.
        gmin       : vec3   — world-space position of the (0,0,0) corner of the grid.
        cell       : vec3   — cell size in each axis (grid_extent / resolution).
        nx, ny, nz : int    — grid dimensions (must match out.shape).

        Note: explicit nx/ny/nz are used instead of a struct-for loop so that
        Taichi can compile this kernel without a concrete field type (Taichi 1.7
        eager compilation fails on struct-for over a ti.template() placeholder).
        """
        for i, j, k in ti.ndrange(nx, ny, nz):
            p = gmin + (ti.Vector([i, j, k], dt=ti.f32) + 0.5) * cell
            d, _ = self.scene_sdf_with_id_bvh(p, 0, 0.0)
            out[i, j, k] = d

    @ti.func
    def rendered_sdf(self, p):
        """The scene SDF as the render kernels march it: the baked grid when
        the cache is on, with the analytic BVH on top when there are
        non-bakeable objects (or instead, with the cache off). Includes grid
        edits, which the objects' own SDFs don't, so the exports sample
        this while edits are pending (issue #99)."""
        use_grid = self.use_sdf_cache[None]
        d = 1e10
        if use_grid == 1:
            d = self.sample_sdf_grid(p)
        if self.has_analytic_layer[None] == 1 or use_grid == 0:
            d_a, _ = self.scene_sdf_with_id_bvh(p, 0, 0.0)
            d = ti.min(d, d_a)
        return d

    @property
    def has_grid_edits(self) -> bool:
        """True while sdf_grid holds edits (shell, offset, booleans,
        filters) that the objects don't: exports then read the grid."""
        return bool(self._grid_edits)

    def grid_bounds(self):
        """The baked grid's world-space box, as two numpy arrays."""
        return (self.grid_bounds_min[None].to_numpy().astype(np.float64),
                self.grid_bounds_max[None].to_numpy().astype(np.float64))

    @ti.kernel
    def fill_voxel_grid(self,
                        solid:  ti.template(),
                        obj_id: ti.template(),
                        gmin:   ti.types.vector(3, ti.f32),
                        cell:   ti.types.vector(3, ti.f32),
                        nx: ti.i32, ny: ti.i32, nz: ti.i32,
                        from_grid: ti.template()):
        """Voxelise the scene: mark solid voxels and record which object owns them.

        Parameters
        ----------
        solid, obj_id : ti.field(ti.i32, shape=(N,N,N))
        gmin          : vec3  — world-space corner of grid
        cell          : vec3  — cell size per axis
        nx, ny, nz    : int   — grid dimensions (must match field shape)
        from_grid     : bool (compile-time) — take solidity from
                        rendered_sdf (grid edits included) instead of the
                        objects; the owner is still the nearest object.

        Note: explicit nx/ny/nz replace the struct-for so Taichi can compile
        this kernel without a concrete field type (Taichi 1.7 compatibility).
        """
        for i, j, k in ti.ndrange(nx, ny, nz):
            p = gmin + (ti.Vector([i, j, k], dt=ti.f32) + 0.5) * cell
            d, oid = self.scene_sdf_with_id_bvh(p, 0, 0.0)
            if ti.static(from_grid):
                d = self.rendered_sdf(p)
            if d < 0.0:
                solid[i, j, k]  = 1
                obj_id[i, j, k] = oid
            else:
                solid[i, j, k]  = 0
                obj_id[i, j, k] = -1

    @ti.kernel
    def fill_voxel_colors(self,
                          solid:    ti.template(),
                          obj_id:   ti.template(),
                          colors_r: ti.template(),
                          colors_g: ti.template(),
                          colors_b: ti.template(),
                          nx: ti.i32, ny: ti.i32, nz: ti.i32):
        """Look up material colour for every solid voxel on the GPU.

        Note: explicit nx/ny/nz replace the struct-for so Taichi can compile
        this kernel without a concrete field type (Taichi 1.7 compatibility).
        """
        for i, j, k in ti.ndrange(nx, ny, nz):
            if solid[i, j, k] == 1:
                oid = obj_id[i, j, k]
                col = self.obj_buffer[oid].material.color
                colors_r[i, j, k] = col.x
                colors_g[i, j, k] = col.y
                colors_b[i, j, k] = col.z

    def _plate_tolerance(self):
        """How far above the build plate a downward face still rests on it
        (one layer, floored at the ray march's hit precision)."""
        return max(float(self.build_volume.layer_height), 1e-3)


    def _feature_overlay_ready(self) -> bool:
        return bool(self.show_feature_overlay and self._feature_mask is not None)

    def set_feature_report(self, report):
        """Show a ``FeatureSizeReport`` in the viewport: thin walls in
        magenta, narrow gaps in cyan (the faces touching the flagged
        voxels). Clear with ``set_feature_report(None)``."""
        self.feature_report = report
        if report is None:
            self.show_feature_overlay = False
            return
        mask = np.zeros(report.thin_solid.shape, dtype=np.uint8)
        mask[report.thin_gap] = 2
        mask[report.thin_solid] = 1
        if self._feature_mask is None or tuple(self._feature_mask.shape) != mask.shape:
            self._feature_mask = ti.ndarray(ti.u8, mask.shape)
        self._feature_mask.from_numpy(mask)
        from .ir.wgsl_scene import FeatureMask
        self._feature_view = FeatureMask(mask, report.gmin, report.cell)   # the WGSL window's copy
        self.show_feature_overlay = True

    def check_min_feature(self, min_feature_size: float, resolution: int = None, **kwargs):
        """Flag walls and gaps thinner than ``min_feature_size`` (scene
        units) and show them in the viewport (Direct quality). Returns the
        ``FeatureSizeReport``; see ``Printability.FeatureSizeChecker``. Only
        the printed objects count."""
        from .printability import FeatureSizeChecker
        with self.printed_only():
            report = FeatureSizeChecker(self, min_feature_size, resolution=resolution, **kwargs).check()
        self.set_feature_report(report)
        return report


    def render(self, t=0.0, camera=None):
        if self._wgsl_view() is not None:
            return self._viewer.render(camera)

    


    # ── Phase 15: MIS PDF helpers ─────────────────────────────────────────────
    # These functions return the probability density (in solid-angle measure) for
    # sampling direction *l* given surface normal *n*, half-vector *h*, view
    # direction *v*, and surface roughness.  Used by future MIS weight computation
    # to balance BSDF sampling against NEE direct-light sampling.







    @ti.func
    def reflect(self, I, N):
        return I - 2.0 * N.dot(I) * N






    @ti.func
    def sd_box(self, p, b):
        d = ti.abs(p) - b
        return ti.Vector([ti.max(d.x, 0), ti.max(d.y, 0), ti.max(d.z, 0)]).norm() + \
               ti.min(ti.max(d.x, ti.max(d.y, d.z)), 0.0)




    def show(self):
        if self._wgsl_view() is not None:
            return self._viewer.show()


    def _ui_context(self):
        """Shared drawing state for the controls panel and selection HUD."""
        if self._ui_ctx is None:
            from .controls.context import UIContext
            self._ui_ctx = UIContext(self.res, None if self._viewer is None else self._viewer.overlay)
        return self._ui_ctx

    def _wgsl_view(self):
        """The scene's WGSL viewer: a window's, or for a headless scene one made here on
        first use (``viewer.headless``, which raises where it can't render the scene)."""
        if self._viewer is None and self.headless:
            from . import viewer
            self._viewer = viewer.headless(self)
        return self._viewer

    def frame_image(self):
        """The frame ``render()`` last drew, as float32 (H, W, 3) in [0, 1], top row first.
        ``render_image`` renders a converged image in one call; this reads what a loop of
        ``render()`` calls has accumulated so far."""
        if self._viewer is not None and self._viewer.session is not None:
            img = self._viewer.session.image()
        else:
            img = np.zeros((int(self.res[0]), int(self.res[1]), 3), np.float32)      # nothing drawn yet
        return np.ascontiguousarray(np.asarray(img, np.float32).transpose(1, 0, 2)[::-1])

    def _window_backend(self, backend):
        """The renderer (see ``backend`` in ``__init__``): always "wgsl". A window raises for a
        scene it can't draw (a ``direct_sdf`` part with no bounds to bake over); a headless
        scene, which may only be exported or voxelised, raises on its first render instead."""
        from . import viewer
        b = viewer.resolve_backend(backend, self.headless)
        why = None if self.headless else viewer.unsupported(self)
        if why is not None:
            raise RuntimeError(f"the WGSL renderer can't draw this scene ({why})")
        return b

    def _draw_pick_hud(self):
        """Show a small "Selection" card with the picked object's identity
        and `describe()` parameters (controls/hud.py).

        Independent of the main controls window (`_controls_window`) and its
        `show_controls` flag — Ctrl+click picking works whenever
        `material_selection=True`, so the HUD should be visible under the
        same condition rather than requiring the full controls panel to be
        open too. Drawn top-right so it never overlaps the controls
        panel's top-left rect.
        """
        if self.headless or self.window is None:
            return
        if not getattr(self, 'material_selection', False):
            return
        if self._pick_hud is None:
            if self.picked_object is None:
                return
            from .controls.hud import PickHUD
            self._pick_hud = PickHUD(self._ui_context())
        self._pick_hud.update(self)

    def pick_object_at(self, norm_x: float, norm_y: float):
        """Identify the scene object under a normalised screen-space cursor position.

        Sphere-traces the primary ray through the pixel corresponding to *(norm_x, norm_y)*
        and returns the matching GeometryObject.

        Parameters
        ----------
        norm_x, norm_y : float
            Cursor position in [0, 1] normalised screen coordinates, as returned
            by ``window.get_cursor_pos()``.  The y-axis increases upward
            (Taichi convention).

        Returns
        -------
        GeometryObject or None
            The scene object under the cursor, or None if the background was hit.

        Side effects
        ------------
        • Sets ``self.picked_object_id`` (int) and ``self.picked_object``.
        • Sets ``self.highlight_obj_id[None]`` for GPU highlight rendering.
        • Prints a one-line summary to the console.

        """
        px = int(norm_x * self.res[0])
        py = int(norm_y * self.res[1])
        px = max(0, min(px, self.res[0] - 1))
        py = max(0, min(py, self.res[1] - 1))

        obj_id = self._wgsl_view().pick(px, py)
        self.picked_object_id       = obj_id
        self.highlight_obj_id[None] = obj_id

        if obj_id < 0:
            self.picked_object = None
            log.info(f"[Picker] ({px}, {py}) → background")
            return None

        # Look up the matching Python object by its position in self.objects.
        if 0 <= obj_id < len(self.objects):
            obj = self.objects[obj_id]
            self.picked_object = obj
            cx, cy, cz = (0.0, 0.0, 0.0)
            c = getattr(obj, 'center', None)
            if c is not None:
                cx, cy, cz = float(c[0]), float(c[1]), float(c[2])
            name = getattr(obj, 'display_name', None) or type(obj).__name__
            info_str = ""
            describe = getattr(obj, 'describe', None)
            if callable(describe):
                info = describe()
                if info:
                    info_str = "  " + ", ".join(
                        f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                        for k, v in info.items()
                    )
            log.info(f"[Picker] ({px}, {py}) → object {obj_id}: {name} "
                  f"({type(obj).__name__})  centre=({cx:.2f}, {cy:.2f}, {cz:.2f}){info_str}")
            return obj

        self.picked_object = None
        log.warning(f"[Picker] ({px}, {py}) → object_id {obj_id} (out of range)")
        return None

    def clear_pick(self):
        """Deselect the currently picked object and remove the highlight."""
        self.picked_object_id       = -1
        self.picked_object          = None
        self.highlight_obj_id[None] = -1

    # ── Undo / Redo ───────────────────────────────────────────────────────────

    def _snapshot_state(self) -> list:
        """Capture a lightweight snapshot of all serialisable object properties.

        Uses the same per-class attribute list as SceneIO but captures only
        the runtime-mutable properties (center, orientation, material, geometric
        params).  MeshObject / FluidSystem / PointCloud entries are stored as
        ``None`` (their SDF state cannot be cheaply snapshotted).

        Returns
        -------
        list
            One dict per object in ``self.objects``; ``None`` for unsupported types.
        """
        snapshot = []
        for obj in self.objects:
            cls = obj.__class__.__name__
            if cls in _SKIP_CLASSES or cls not in _PRIMITIVE_ATTRS:
                snapshot.append(None)
                continue
            attrs = {}
            for attr in _PRIMITIVE_ATTRS[cls]:
                val = getattr(obj, attr, None)
                if val is None:
                    continue
                try:
                    attrs[attr] = _vec_to_list(val)
                except Exception:
                    attrs[attr] = float(val) if not isinstance(val, (bool, int)) else val
            # Capture CSG state (mirrors _serialise_obj in SceneIO)
            csg_other_snap = None
            if obj.csg_other is not None:
                other = obj.csg_other
                other_cls = other.__class__.__name__
                other_attrs = {}
                for attr in _PRIMITIVE_ATTRS.get(other_cls, []):
                    val = getattr(other, attr, None)
                    if val is None:
                        continue
                    try:
                        other_attrs[attr] = _vec_to_list(val)
                    except Exception:
                        other_attrs[attr] = float(val) if not isinstance(val, (bool, int)) else val
                csg_other_snap = {
                    "class":    other_cls,
                    "attrs":    other_attrs,
                    "material": _extract_material(other.material),
                }
            snapshot.append({
                "class":    cls,
                "attrs":    attrs,
                "material": _extract_material(obj.material),
                "csg_type": obj.csg_type,
                "csg_k":    float(obj.csg_k),
                "csg_other": csg_other_snap,
            })
        return snapshot

    def _restore_state(self, snapshot: list) -> None:
        """Apply a state snapshot in-place without reconstructing objects.

        Restores each object's material and geometric attributes, then calls
        ``sync_objects_to_gpu()`` and rebuilds the BVH.  The render accumulation
        buffers are cleared so the display reflects the restored state immediately.

        Parameters
        ----------
        snapshot : list
            A snapshot previously produced by ``_snapshot_state()``.
        """
        for obj, snap in zip(self.objects, snapshot):
            if snap is None:
                continue
            _apply_material(obj, snap["material"])
            for attr, val in snap["attrs"].items():
                if not hasattr(obj, attr):
                    continue
                current = getattr(obj, attr)
                if hasattr(current, '__len__'):
                    setattr(obj, attr, type(current)(val))
                else:
                    setattr(obj, attr, val)
            # Restore CSG state. Reset first: obj.csg_type may currently hold
            # a *different* pending op than the one being restored (e.g. undo
            # after the user tried union, didn't like it, and the snapshot
            # being restored is an earlier subtraction) — union/subtraction/
            # intersection() below flag _csg_sync_error (raised later at
            # sync_objects_to_gpu, see GeometryObject._record_csg_sync_hazard)
            # if called on an object that already has a pending CSG op, since
            # that guard exists to catch exactly this "re-chain onto an
            # already-composed object" pattern in user code. Here it's not a
            # mistake, it's the restore mechanism deliberately rebuilding a
            # known target state, so clear the current op first.
            #
            # union/subtraction/intersection() also reassign an *instance*
            # `self.SDF` closure over the object's original class-level SDF
            # (see GeometryObject.py). That closure must be dropped here too,
            # not just csg_type/csg_other/csg_k: _is_grid_backed() (used by
            # sync_objects_to_gpu's type_id=33 dispatch) treats any object
            # with `'SDF' in vars(obj)` and csg_type==0 as closure-wrapped,
            # so a stale closure left behind by an undone CSG op gets
            # misclassified as grid-backed and crashes on
            # `self.grid_objects.index(obj)`. Left in place, it would also
            # silently double-compose: a CSG rebuild below reads `self.SDF`
            # as its "base", so a stale closure — not the true primitive SDF
            # — would get wrapped again.
            if 'SDF' in vars(obj):
                del obj.SDF
            obj.csg_type  = 0
            obj.csg_other = None
            obj.csg_k     = 0.0
            obj._csg_sync_error = None
            csg_type = snap.get("csg_type", 0)
            csg_k    = snap.get("csg_k", 0.0)
            other_snap = snap.get("csg_other")
            if csg_type != 0 and other_snap is not None:
                other = _make_obj(other_snap["class"], other_snap["attrs"])
                if other is not None:
                    _apply_material(other, other_snap["material"])
                    if csg_type == 1:
                        obj.union(other, k=csg_k)
                    elif csg_type == 2:
                        obj.subtraction(other, k=csg_k)
                    elif csg_type == 3:
                        obj.intersection(other, k=csg_k)
            else:
                # No CSG in snapshot — clear any active CSG relationship
                obj.csg_type  = 0
                obj.csg_other = None
                obj.csg_k     = 0.0
        self.sync_objects_to_gpu()
        self._build_bvh()
        self._scene_dirty = True          # the window restarts its accumulation
        self._rt_frame_count = 0
        self._accum_count    = 0
        self._has_settled_frame = False

    def push_undo_state(self) -> None:
        """Snapshot the current scene and push it onto the undo stack.

        Call this **before** any mutating operation (moving an object, changing
        material, adding/removing geometry) so the previous state can be restored
        with ``undo()``.

        Example
        -------
        ::

            scene.push_undo_state()
            my_sphere.center = ti.Vector([1.0, 0.0, 0.0])
            scene.sync_objects_to_gpu()
            # later:
            scene.undo()   # restores the sphere to its original position
        """
        self._undo_stack.push(self._snapshot_state())

    def undo(self) -> bool:
        """Restore the previous scene state.

        Returns
        -------
        bool
            True if a state was restored; False if the stack is exhausted.
        """
        state = self._undo_stack.undo()
        if state is not None:
            self._restore_state(state)
            log.info(f"[Undo] Restored state "
                  f"({self._undo_stack.current_index + 1}/{self._undo_stack.depth})")
            return True
        log.info("[Undo] Nothing to undo.")
        return False

    def redo(self) -> bool:
        """Re-apply a previously undone scene state.

        Returns
        -------
        bool
            True if a state was restored; False if no redo states remain.
        """
        state = self._undo_stack.redo()
        if state is not None:
            self._restore_state(state)
            log.info(f"[Redo] Restored state "
                  f"({self._undo_stack.current_index + 1}/{self._undo_stack.depth})")
            return True
        log.info("[Redo] Nothing to redo.")
        return False


    def handle_input(self, event):
        if event.key == 'b':
            self.oob_mode = (self.oob_mode + 1) % 3
        elif event.key == 'l':
            self.show_bbox = not self.show_bbox
        elif event.key == 'p':
            self.show_floor = not self.show_floor
        elif event.key == 'g':
            self.show_references[None] = 1 - self.show_references[None]
        elif event.key == 'x':
            # Clear the object selection / highlight
            self.clear_pick()
        elif event.key == 'z':
            self.undo()
        elif event.key == 'y':
            self.redo()
