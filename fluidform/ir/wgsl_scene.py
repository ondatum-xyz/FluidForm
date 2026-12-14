"""A scene of many IR objects for the WGSL backend: layout and shader text.

No wgpu here; ``wgsl_run.WgslScene`` uploads what this builds:

* **Share groups.** Objects with the same ``(structural key, guarded,
  twist_point)`` share one compiled function, ``g{k}_sdf(p, base)``; each
  object reads its values from its own slot range ``P[base ...]``, so
  repeated structures cost one function and an edit costs a buffer write.
* **Slot layout.** An object's PARAMs in ``nodes.param_values`` order, then,
  for a twisted or sheared tree, 9 guard slots: lo(3), hi(3), margin, 1/L,
  child_l (the same layout as ``Scene``, so the guard maths is shared).
* **Guard.** Inside the solid's bounds grown by ``margin`` the field is
  scaled by 1/L; outside it is the distance to the bounds. A root twist with
  no warp below it divides by the stretch at each point's radius instead
  (the per-point guard of Docs/SDF_IR.md), capped at L.
* **BVH.** Objects with finite IR bounds go in a binary tree (median split);
  objects without go in a flat list that is always evaluated.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import analysis, wgsl_emit
from . import nodes as n

GUARD_SLOTS = 9
BVH_STACK = 32
TILE_SIZE = 8     # screen tile edge, pixels
TILE_CAP = 64     # leaves kept per tile; more means the tile walks the BVH
RAY_CAP = 16      # leaves kept per ray; more means the ray walks the BVH
_PAD = 1e-4  # float32 slack on a bounds box


@dataclass
class Group:
    """One compiled structure."""
    index: int
    tree: n.Node                # a representative: only its structure is used
    n_params: int
    guarded: bool
    twist_point: bool
    axis: int

    @property
    def prefix(self) -> str:
        return f"g{self.index}"


def group_key(tree: n.Node) -> tuple:
    guarded = _guarded(tree)
    return (n.structural_key(tree), guarded, _twist_point(tree, guarded))


def _guarded(tree):
    return any(isinstance(nd, (n.Twist, n.Shear, n.Roughen, n.Finish)) for nd in n.walk(tree))


def _twist_point(tree, guarded):
    return guarded and analysis.point_guard(tree) is not None


def object_values(tree: n.Node, guarded: bool, twist_point: bool) -> list[float]:
    """An object's slot values: PARAMs, then its guard slots if guarded."""
    values = list(n.param_values(tree))
    if guarded:
        g = analysis.guard_values(tree)
        lo, hi, margin, inv_l = g or ((0.0,) * 3, (0.0,) * 3, 1e30, 1.0)
        child_l = 1.0
        if g is not None and twist_point:
            region = (np.asarray(lo) - margin, np.asarray(hi) + margin)
            child_l = _twist_child_lipschitz(tree, region)
        values += [*lo, *hi, margin, inv_l, child_l]
    return values


def _twist_child_lipschitz(tree, region):
    """Lipschitz bound of the child under a root twist stack, over the region
    swept round its axes (analysis.point_guard_child_lipschitz)."""
    return analysis.point_guard_child_lipschitz(tree, region)


@dataclass
class Material:
    """The opaque-surface subset of ``geometry_object.Material``."""
    color: tuple = (0.8, 0.8, 0.8)
    metallic: float = 0.0
    roughness: float = 0.5
    emissivity: float = 0.0
    radiance: tuple = (0.0, 0.0, 0.0)
    alpha: float = 1.0      # < 0.99 is glass (when rendered with glass=True)
    ior: float = 1.45
    coat: float = 0.0           # clearcoat weight over a diffuse base (F0 0.04, GGX)
    coat_roughness: float = 0.0
    paint: object = None        # AxesPaint / ImagePaint / VolumePaint: a material that varies over the surface
    attenuation_distance: float = 0.0   # glass: Beer-Lambert, ``color`` left after this many mm (0: tint once)
    scatter: float = 0.0                # glass: scattering per mm (Henyey-Greenstein)
    anisotropy: float = 0.0             # glass: the phase function's g


@dataclass
class AxesPaint:
    """``references.Gizmo.get_material``: each part its own colour (red X, green
    Y, blue Z, white origin), whichever part is nearest the point."""
    center: tuple
    size: float
    thickness: float


@dataclass
class ImagePaint:
    """``references.RefImage.get_material``: the texture (H, W, 4 linear RGBA, row 0
    the top edge) over the rectangle at ``center`` spanned by ``right`` and ``up``
    (``width`` by ``height``), bilinear; alpha is the texel's times ``opacity``."""
    center: tuple
    right: tuple
    up: tuple
    width: float
    height: float
    opacity: float
    image: object


@dataclass
class VolumePaint:
    """A ``get_material(p)`` override sampled on a grid (``bake.paint``): ``image`` is
    (nx, ny, nz, 3, 4), the three material rows at each vertex of the grid over lo..hi,
    trilinear between them and clamped to the box."""
    lo: tuple
    hi: tuple
    image: object


@dataclass
class Light:
    """``type`` 0 = point at ``pos``, 1 = directional from direction ``pos``."""
    pos: tuple
    color: tuple = (1.0, 1.0, 1.0)
    intensity: float = 1.0
    type: int = 1


@dataclass
class SceneGrid:
    """The scene's baked grid as the WGSL scene draws it (``Scene.sdf_grid``;
    the samples are a ``grid_store.GridStore``'s, bound as GRID). ``gsize`` is
    the box size the lookup divides by, ``res`` the sample counts.
    ``analytic`` is ``Scene.has_analytic_layer``: the march then takes the
    minimum of the grid and the objects in ``objects`` (indices into the
    trees: the ones the grid doesn't hold, ``Scene.analytic_objects``; None
    for every object); without it only the grid is marched. Either way every
    object is kept to say which one owns a grid hit. ``detail`` is the
    factor of the store's detail layer (``grid_store.GridDetail``), 1 without one."""
    lo: tuple
    hi: tuple
    gsize: tuple
    res: tuple = (256, 256, 256)
    analytic: bool = False
    detail: int = 1
    objects: tuple = None

    @property
    def tap(self) -> float:
        """A voxel: the grid normal's central-difference tap (over ``detail``, with a detail layer:
        ``normal_tap``), and what the grid's field adds to the box distance outside the grid."""
        return float(max(np.asarray(self.gsize, np.float32) / (np.asarray(self.res, np.float32) - 1.0)))

    @property
    def normal_tap(self) -> float:
        """The grid normal's central-difference tap: a voxel, or a detail brick's with a detail layer."""
        return self.tap / max(int(self.detail), 1)


GRID_SLOTS = 14   # lo(3) hi(3) gsize(3) res(3) tap detail


@dataclass
class Environment:
    """Background and ambient: horizon colour, zenith
    colour (used when ``use_gradient``), and the skylight fill."""
    bg_color: tuple = (0.05, 0.05, 0.08)
    sky_zenith_color: tuple = (0.0, 0.0, 0.0)
    use_gradient: bool = True
    skylight_enabled: bool = True
    skylight_color: tuple = (0.55, 0.62, 0.72)
    skylight_intensity: float = 0.40
    # An equirectangular HDRI, (H, W, 3) linear RGB, row 0 straight up
    # (Scene.hdri_image), scaled by hdri_exposure; None: the colours above.
    hdri: object = None
    hdri_exposure: float = 1.0
    # The light the scene sits in, apart from the backdrop the camera sees: the
    # colour background (not the HDRI) scales by ``light_env_scale`` wherever it
    # lights something (an escaped bounce, the ambient term). A pale studio
    # backdrop (scale ~0.2) then isn't also a white dome. ``exposure`` multiplies
    # the radiance before the tonemap.
    light_env_scale: float = 1.0
    exposure: float = 1.0
    # The shadow catcher (Scene.shadow_catcher): an invisible floor at y = catcher_height
    # that shows only the shadow the scene casts on it, as alpha (PathSession(alpha=True)).
    shadow_catcher: bool = False
    catcher_height: float = 0.0
    catcher_strength: float = 1.0


@dataclass
class BuildVolume:
    """``scene_renderer.BuildVolume`` as drawn: ``bounds`` are half extents,
    ``shape`` 0 a box, 1 a cylinder (radius ``bounds[0]``, half height
    ``bounds[1]``)."""
    center: tuple = (0.0, 0.0, 0.0)
    bounds: tuple = (1.0, 1.0, 1.0)
    shape: int = 0
    thickness: float = 0.25
    bbox_color: tuple = (0.0, 0.0, 0.0)
    floor_color: tuple = (0.0, 0.0, 0.0)
    bbox_alpha: float = 0.1
    floor_alpha: float = 0.8


@dataclass
class Slice:
    """One ``Scene.slices`` entry: the plane ``dot(p, normal) = pos``.
    ``state`` 1 keeps the side below it, 2 the side above, 3 a 0.025 slab
    round it (0: off); ``visuals`` bit 0 draws the plane, bit 1 the scene's
    distance contours on it (bit 2, the field heatmap, draws as bit 0)."""
    normal: tuple = (0.0, 1.0, 0.0)
    pos: float = 0.0
    state: int = 1
    visuals: int = 1


MAX_SLICES = 6


class FeatureMask:
    """``Scene.feature_report``'s voxels (0 fine, 1 a too-thin wall, 2 a too-narrow gap)
    over the box from ``lo`` in ``cell`` steps. Compares by identity (an editor state
    holding the same report is the same state)."""

    def __init__(self, mask, lo, cell):
        self.mask = np.ascontiguousarray(mask, dtype=np.uint8)
        self.lo = tuple(float(x) for x in lo)
        self.cell = tuple(float(x) for x in cell)


@dataclass
class Printability:
    """The Build tab's tints on the camera ray's hit, blended over the displayed colour:
    the overhang overlay (``Scene.apply_overhang_overlay``: a face's normal against
    ``build_dir``, red past ``sin_threshold``, a downward face within ``plate_tol`` of the
    plate at ``plate_h`` counted as resting on it) and the minimum-feature overlay
    (``Scene.apply_feature_overlay``: magenta / cyan where the hit touches a flagged voxel
    of ``features``). Objects flagged in ``skip`` (not printed) keep their colour."""
    overhang: bool = False
    build_dir: tuple = (0.0, 1.0, 0.0)
    sin_threshold: float = 0.7071067811865476
    plate_h: float = 0.0
    plate_tol: float = 1e-3
    overhang_alpha: float = 0.6
    features: FeatureMask | None = None
    feature_alpha: float = 0.7
    skip: tuple = ()


@dataclass
class FieldView:
    """The scene field's volumetric view (``Scene.render_field_volume``, the Field
    tab's Show Volumetric): ``volume`` (``grids.Volume``) over ``lo..hi`` marched in
    half-cell ``step``s on the camera ray, ``density`` its opacity."""
    volume: object
    lo: tuple
    hi: tuple
    step: float
    density: float = 0.2


@dataclass
class Editor:
    """The editor's view state: the build volume (its frame and floor, and
    with ``clip`` the objects cut to it, ``Scene.oob_mode`` 0, and with ``red``
    their parts outside it tinted red, ``oob_mode`` 1), the slice planes, and the
    picked object tinted on the display (-1: none)."""
    volume: BuildVolume | None = None
    show_bbox: bool = True
    show_floor: bool = True
    clip: bool = False
    slices: tuple = ()
    slice_color_in: tuple = (1.0, 0.5, 0.0)
    slice_color_out: tuple = (0.0, 0.5, 1.0)
    slice_density: float = 10.0
    highlight: int = -1
    field: FieldView | None = None
    printability: Printability | None = None
    red: bool = False

    @property
    def overlays(self) -> bool:
        """Whether the overlay pass draws anything."""
        v = self.volume is not None and (self.show_bbox or self.show_floor)
        return v or self.field is not None or any(s.state and s.visuals & 7 for s in self.slices)


CFG_LEN = 168     # floats in C (C[160..163]: transparent background and the shadow catcher, see _PATH_MAIN)
MAT_ROWS = 5      # material rows per object (MAT)


def paint_flags(materials) -> tuple[bool, bool]:
    """(paint, paint_tex): whether any material has a paint, and an image one."""
    paints = [m.paint for m in materials if m.paint is not None]
    return bool(paints), any(isinstance(q, (ImagePaint, VolumePaint)) for q in paints)


def editor_flags(editor: Editor | None) -> tuple[bool, bool]:
    """(cuts, overlays): whether ``editor`` cuts the objects and whether it
    draws anything, the kernel variants it needs (``emit_scene``)."""
    if editor is None:
        return False, False
    cuts = any(s.state for s in editor.slices) or (editor.volume is not None and editor.clip)
    return cuts, editor.overlays


def print_flags(editor: Editor | None) -> bool:
    """Whether ``editor`` draws a printability tint (the path kernel's PRINT variant)."""
    pr = None if editor is None else editor.printability
    return pr is not None and (pr.overhang or pr.features is not None)


def print_data(editor: Editor | None, n_objects: int) -> np.ndarray:
    """The FEAT buffer: one skip flag per object, then the feature mask (as floats)."""
    pr = None if editor is None else editor.printability
    skip = np.zeros(n_objects, np.float32)
    if pr is not None:
        skip[:len(pr.skip)] = np.asarray(pr.skip, np.float32)[:n_objects]
    mask = (pr.features.mask.astype(np.float32).ravel() if pr is not None and pr.features is not None
            else np.zeros(1, np.float32))
    return np.concatenate([skip, mask])


def editor_cfg(editor: Editor | None, cfg: np.ndarray, layout: "SceneLayout") -> None:
    """Write ``editor`` into C[40 ...] (the layout is in ``_EDIT_FN``)."""
    cfg[40:CFG_LEN] = 0.0
    cfg[62], cfg[63] = -1.0, len(layout.trees)
    if editor is None:
        return
    v = editor.volume
    lo, hi = np.full(3, 1e10), np.full(3, -1e10)
    if v is not None:
        cfg[40], cfg[41], cfg[42], cfg[71] = 1.0, v.shape, float(editor.clip), float(editor.red)
        cfg[44:47], cfg[47], cfg[48:51] = v.center, v.thickness, v.bounds
        cfg[51], cfg[52:55], cfg[55] = float(editor.show_bbox), v.bbox_color, v.bbox_alpha
        cfg[56:59], cfg[59], cfg[60] = v.floor_color, v.floor_alpha, float(editor.show_floor)
        c, b = np.asarray(v.center, np.float64), np.asarray(v.bounds, np.float64)
        lo, hi = c - b, c + b
    if layout.n_nodes:
        lo, hi = np.minimum(lo, layout.nodes[0, 0:3]), np.maximum(hi, layout.nodes[0, 4:7])
    active = [s for s in editor.slices if s.state][:MAX_SLICES]
    cfg[43], cfg[61], cfg[62] = len(active), editor.slice_density, editor.highlight
    cfg[64:67], cfg[67:70], cfg[70] = editor.slice_color_in, editor.slice_color_out, float(editor.overlays)
    for k, s in enumerate(active):
        b = 72 + 6 * k
        cfg[b:b + 3], cfg[b + 3], cfg[b + 4], cfg[b + 5] = s.normal, s.pos, s.state, s.visuals
    if not np.all(lo <= hi):
        lo, hi = np.full(3, -100.0), np.full(3, 100.0)     # nothing bounded: a fixed box
    cfg[108:111], cfg[112:115] = lo - 20.0, hi + 20.0       # with a 20-unit margin
    f = editor.field
    if f is not None and f.volume in layout.grid_offsets:
        cfg[120], cfg[121], cfg[122] = 1.0, f.density, layout.grid_offsets[f.volume][0]
        cfg[123:126], cfg[126], cfg[127] = f.volume.shape, f.step, 128
        cfg[128:131], cfg[132:135] = f.lo, f.hi
    pr = editor.printability
    if pr is not None:
        cfg[136], cfg[137:140], cfg[140] = float(pr.overhang), pr.build_dir, pr.sin_threshold
        cfg[141], cfg[142], cfg[143] = pr.overhang_alpha, pr.plate_h, pr.plate_tol
        f = pr.features
        if f is not None:
            cfg[144], cfg[145:148], cfg[148:151] = 1.0, f.mask.shape, f.lo
            cfg[152:155], cfg[155] = f.cell, pr.feature_alpha
        cfg[156] = len(layout.trees)


class SceneLayout:
    """Groups, slot ranges, parameter values, bounds and BVH for a list of
    trees. Rebuild pieces with :meth:`set_tree` after an edit."""

    def __init__(self, trees, grid: SceneGrid | None = None, volumes=()):
        self.trees = list(trees)
        self.grid = grid
        self.volumes = tuple(volumes)   # data no node reads (the editor's field view)
        if not self.trees:
            raise ValueError("a scene needs at least one object")
        self.groups: list[Group] = []
        self.group_of: list[int] = []   # per object
        self.base: list[int] = []       # per object: first slot
        by_key: dict[tuple, int] = {}
        offset = 0
        for t in self.trees:
            key = group_key(t)
            if key not in by_key:
                by_key[key] = len(self.groups)
                g = key[1]
                self.groups.append(Group(len(self.groups), t, len(n.param_values(t)), g, key[2],
                                         t.axis if key[2] else 0))
            gi = by_key[key]
            self.group_of.append(gi)
            self.base.append(offset)
            offset += self.groups[gi].n_params + (GUARD_SLOTS if self.groups[gi].guarded else 0)
        # The scene grid is object len(trees), with a group (switch case) of its own.
        self.grid_obj = len(self.trees) if grid is not None else None
        self.grid_group = len(self.groups) if grid is not None else None
        self.grid_base = offset
        if grid is not None:
            offset += GRID_SLOTS
        self.n_slots = offset
        # Grid data (GridSDF) follows the slots in the same buffer.
        self.grid_offsets, self.grid_data = wgsl_emit.pack_grids(self.trees, offset, self.volumes)
        self.params = np.zeros(max(offset, 1) + len(self.grid_data), np.float32)
        self.params[offset:offset + len(self.grid_data)] = self.grid_data
        self.bounds: list = [None] * (len(self.trees) + (grid is not None))
        self.hidden = np.zeros(len(self.trees), np.uint32)   # OBJ.w: 1 = not drawn
        self._keys = [group_key(t) for t in self.trees]
        for i, t in enumerate(self.trees):
            self._load(i)
        if grid is not None:
            self._load_grid()
        self.build_bvh()

    @property
    def n_objects(self) -> int:
        """Objects in OBJ (and material rows): the trees, then the grid if any."""
        return len(self.bounds)

    def _load_grid(self) -> None:
        g = self.grid
        lo, hi = np.asarray(g.lo, np.float32), np.asarray(g.hi, np.float32)
        b = self.grid_base
        self.params[b:b + GRID_SLOTS] = [*lo, *hi, *np.asarray(g.gsize, np.float32),
                                         *np.asarray(g.res, np.float32), g.tap, float(g.detail)]
        self.bounds[self.grid_obj] = (lo - _PAD, hi + _PAD)

    def set_grid(self, grid: SceneGrid) -> None:
        """A new box (or mode) for the scene grid: reloads its slots and the
        BVH. The samples are the GRID buffer's; pipelines are unaffected."""
        if self.grid is None:
            raise ValueError("a scene without a grid needs a new layout")
        self.grid = grid
        self._load_grid()
        self.build_bvh()

    def _load(self, i):
        g = self.groups[self.group_of[i]]
        v = object_values(self.trees[i], g.guarded, g.twist_point)
        self.params[self.base[i]:self.base[i] + len(v)] = v
        b = analysis.finite_bounds(self.trees[i])
        self.bounds[i] = None if b is None else (np.asarray(b[0]) - _PAD, np.asarray(b[1]) + _PAD)

    def refresh(self) -> None:
        """Re-pack the data behind point sets and field volumes (fixed capacity,
        so the layout is unchanged) and reload the bounds of the objects that
        hold a point set."""
        _, data = wgsl_emit.pack_grids(self.trees, self.n_slots, self.volumes)
        self.params[self.n_slots:self.n_slots + len(data)] = data
        for i, t in enumerate(self.trees):
            if any(isinstance(x, (n.PointSet, n.FluidSet)) for x in n.walk(t)):
                self._load(i)
        self.build_bvh()

    def set_hidden(self, hidden) -> None:
        """Which objects are not drawn (one flag per tree): OBJ.w, no rebuild."""
        self.hidden = np.asarray(hidden, np.uint32).reshape(len(self.trees))
        self.obj_table[:len(self.trees), 3] = self.hidden

    def set_tree(self, i: int, tree: n.Node) -> None:
        """Replace object ``i`` by a tree of the same structure; reloads its
        slots and bounds and rebuilds the BVH. Pipelines are unaffected."""
        if group_key(tree) != self._keys[i]:
            raise ValueError("a different structure needs a new scene")
        self.trees[i] = tree
        self._load(i)
        self.build_bvh()

    # --- BVH --------------------------------------------------------------
    def build_bvh(self) -> None:
        """Median-split tree over the bounded objects. ``nodes`` is
        (N, 8) float32: lo(3), a, hi(3), b with a, b int32 bit patterns;
        a leaf has a = -1 and b = object index, an interior node a, b =
        children. ``unbounded`` lists the objects with no finite bounds.

        With a scene grid: the first ``n_nodes`` rows (root 0) and the first
        ``n_unbounded`` entries are what is marched (the grid, plus the
        objects beside it when ``grid.analytic``); after them follows a tree over the
        objects alone (root ``resolve_root``, -1 if none, and ``n_resolve_unb``
        unbounded ones), the point query that says which object owns a grid hit."""
        march = list(range(len(self.trees)))
        if self.grid is not None:
            if not self.grid.analytic:
                march = []
            elif self.grid.objects is not None:
                march = [int(i) for i in self.grid.objects if 0 <= int(i) < len(self.trees)]
            march = march + [self.grid_obj]
        rows: list = []

        def build(ids):
            at = len(rows)
            rows.append(None)
            lo = np.min([self.bounds[i][0] for i in ids], axis=0)
            hi = np.max([self.bounds[i][1] for i in ids], axis=0)
            if len(ids) == 1:
                rows[at] = (lo, -1, hi, ids[0])
                return at
            c = np.asarray([(self.bounds[i][0] + self.bounds[i][1]) / 2 for i in ids])
            axis = int(np.argmax(c.max(axis=0) - c.min(axis=0)))
            order = [ids[k] for k in np.argsort(c[:, axis], kind="stable")]
            mid = len(order) // 2
            left = build(order[:mid])
            right = build(order[mid:])
            rows[at] = (lo, left, hi, right)
            return at

        bounded = [i for i in march if self.bounds[i] is not None]
        unbounded = [i for i in march if self.bounds[i] is None]
        if bounded:
            build(bounded)
        self.n_nodes = len(rows)
        self.n_unbounded = len(unbounded)
        self.resolve_root, self.n_resolve_unb = -1, 0
        if self.grid is not None:
            objs = range(len(self.trees))
            resolve = [i for i in objs if self.bounds[i] is not None]
            self.n_resolve_unb = sum(self.bounds[i] is None for i in objs)
            unbounded += [i for i in objs if self.bounds[i] is None]
            if resolve:
                self.resolve_root = build(resolve)
        self.unbounded = np.asarray(unbounded, np.uint32)
        arr = np.zeros((max(len(rows), 1), 8), np.float32)
        ints = arr.view(np.int32)
        for k, (lo, a, hi, b) in enumerate(rows):
            arr[k, 0:3], arr[k, 4:7] = lo, hi
            ints[k, 3], ints[k, 7] = a, b
        self.nodes = arr
        self.obj_table = np.zeros((self.n_objects, 4), np.uint32)
        nt = len(self.trees)
        self.obj_table[:nt, 0] = self.group_of
        self.obj_table[:nt, 1] = self.base
        self.obj_table[:nt, 3] = self.hidden
        # 1: the tree intersects or subtracts, whose max() overestimates distance;
        # relaxed tracing must not relax a step it sets.
        self.obj_table[:nt, 2] = [int(any(isinstance(nd, (n.Subtract, n.Intersect)) for nd in n.walk(t)))
                                  for t in self.trees]
        if self.grid is not None:
            # The grid's trilinear field is not relaxed either.
            self.obj_table[nt] = (self.grid_group, self.grid_base, 1, 0)


# --- WGSL ------------------------------------------------------------------

def _chain_guard(chain, gi) -> list[str]:
    """Per-point guard for twists about different axes: carry the point and the
    step's radius through the stack, outermost first. Each twist stretches a
    ball of radius rho about q by at most (a + sqrt(a^2 + 4)) / 2, a = |k| (r + rho),
    r = q's distance from that twist's axis; the ball stays a ball about the
    twisted q, so rho grows by that factor and the product bounds the stack."""
    a = "xyz"
    out = ["        var q = p;", "        var rho = abs(d);", "        var l_p = P[g + 8u];"]
    for i, t in enumerate(chain):
        o = 4 * i
        u, v = [c for c in range(3) if c != t.axis]
        r2 = f"r.{a[u]} * r.{a[u]} + r.{a[v]} * r.{a[v]}"
        q = ["r.x", "r.y", "r.z"]
        q[u] = f"cs * r.{a[u]} - sn * r.{a[v]}"
        q[v] = f"sn * r.{a[u]} + cs * r.{a[v]}"
        out += [f"        {{",
                f"            let c = vec3<f32>(P[b + {o + 1}u], P[b + {o + 2}u], P[b + {o + 3}u]);",
                "            let r = q - c;",
                f"            let w = abs(P[b + {o}u]) * (sqrt({r2}) + rho);",
                "            let l_i = 0.5 * (w + sqrt(w * w + 4.0));",
                "            l_p = l_p * l_i;",
                "            rho = rho * l_i;",
                f"            let ang = P[b + {o}u] * r.{a[t.axis]};",
                "            let cs = cos(ang);",
                "            let sn = sin(ang);",
                f"            q = vec3<f32>({q[0]}, {q[1]}, {q[2]}) + c;",
                "        }"]
    out.append("        d = d / min(l_p, 1.0 / P[g + 7u]);")
    return out


def _group_fn(g: Group) -> str:
    """g{k}(p, b): the group's field with its step guard applied."""
    body = [f"fn {g.prefix}_field(p: vec3<f32>, b: u32) -> f32 {{",
            f"    var d = {g.prefix}_sdf(p, b);"]
    if g.guarded:
        gi = g.n_params
        a = "xyz"
        r2 = " + ".join(f"q.{a[i]} * q.{a[i]}" for i in range(3) if i != g.axis)
        # A stack of same-axis twists is one twist of rate sum(k_i); each
        # twist's PARAMs are (k, pivot x3), the next twist's following.
        same_axis = g.twist_point and analysis.twist_chain(g.tree) is not None
        depth = len(analysis.twist_chain(g.tree)) if same_axis else 1
        k_sum = " + ".join(f"P[b + {4 * i}u]" for i in range(depth))
        body += [
            f"    let g = b + {gi}u;",
            "    let lo = vec3<f32>(P[g], P[g + 1u], P[g + 2u]);",
            "    let hi = vec3<f32>(P[g + 3u], P[g + 4u], P[g + 5u]);",
            "    let outside = length(max(max(lo - p, p - hi), vec3<f32>(0.0)));",
            "    if (outside > P[g + 6u]) {",
            "        d = outside;",
        ]
        if g.twist_point and not same_axis:
            body += ["    } else {"] + _chain_guard(analysis.warp_chain(g.tree), g.n_params)
            body += ["    }"]
        elif g.twist_point:
            body += [
                "    } else {",
                "        // A step of at most |d| stays within radius r + |d| of the twist axis,",
                "        // where the twist stretches space by at most (a + sqrt(a^2 + 4)) / 2.",
                "        let q = p - vec3<f32>(P[b + 1u], P[b + 2u], P[b + 3u]);",
                f"        let r2 = {r2};",
                f"        let a = abs({k_sum}) * (sqrt(r2) + abs(d));",
                "        let l_p = 0.5 * (a + sqrt(a * a + 4.0)) * P[g + 8u];",
                "        d = d / min(l_p, 1.0 / P[g + 7u]);",
                "    }",
            ]
        else:
            body += ["    } else {", "        d = d * P[g + 7u];", "    }"]
    body += ["    return d;", "}", ""]
    return "\n".join(body)


_BINDINGS = """\
struct Node {{ lo: vec3<f32>, a: i32, hi: vec3<f32>, b: i32 }}

@group(0) @binding(0) var<storage, read> P: array<f32>;
@group(0) @binding(1) var<storage, read> OBJ: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> NODES: array<Node>;
@group(0) @binding(3) var<storage, read> UNB: array<u32>;
@group(0) @binding(4) var<storage, read> C: array<f32>;
{inp}{out}{tiles}{shade_bindings}"""

_OUT_BINDING = "@group(0) @binding(6) var<storage, read_write> OUT: array<vec4<f32>>;\n"
_TILES_READ = "@group(0) @binding(9) var<storage, read> TILES: array<i32>;\n"
_TILES_WRITE = "@group(0) @binding(9) var<storage, read_write> TILES: array<i32>;\n"

# One buffer for the materials and the environment (the WebGPU default is 8
# storage buffers per stage; wgsl_run asks for the adapter's limit, but the
# fewer the better): the environment rows follow the 3 * n_objects material
# rows, at C[27].
_SHADE_BINDINGS = """\
@group(0) @binding(7) var<storage, read> MAT: array<vec4<f32>>;
fn env(k: u32) -> vec4<f32> { return MAT[u32(C[27]) + k]; }
"""

# The editor's cuts (``Editor``, ``editor_cfg``): every object's field is cut by
# the active slice planes (``Scene.apply_slicing``) and, with C[42], by the build
# volume (``oob_mode`` 0). Cutting each object is cutting their union, and it
# only raises a field, so every box bound below stays a lower bound.
# C[40] a volume, C[41] its shape, C[42] clip to it, C[43] slices, C[44..46] its
# centre, C[47] frame thickness, C[48..50] half extents, C[51] show frame,
# C[52..54] frame colour, C[55] its alpha, C[56..58] floor colour, C[59] its
# alpha, C[60] show floor, C[61] contour density, C[62] the picked object (-1),
# C[63] objects, C[64..66] / C[67..69] contour colours in / out, C[70] overlays
# on, C[71] tint outside the volume red (``oob_mode`` 1), C[72 + 6k ...] slice k: normal(3), pos, state, visuals, C[108..110] and
# C[112..114] the scene's box (the BVH root's and the volume's, grown by 20),
# C[120] the field's volumetric view on, C[121] its
# density, C[122] its samples' offset in P, C[123..125] their shape, C[126] the
# step, C[127] the most steps (128), C[128..130] / C[132..134] its box.
# Printability (PRINT kernels, ``print_tint``): C[136]
# the overhang tint on, C[137..139] the build direction, C[140] sin(threshold),
# C[141] its alpha, C[142] the plate height, C[143] its tolerance; C[144] the
# feature tint on, C[145..147] the mask's shape, C[148..150] its corner,
# C[152..154] its cell, C[155] its alpha; C[156] where the mask starts in FEAT
# (after one skip flag per object). C[157] the exposure (progressive kernels), C[158] the
# low-resolution look (``material``, the path kernel).
# Plain WGSL.
_EDIT_FN = """
fn sd_box(p: vec3<f32>, b: vec3<f32>) -> f32 {
    let d = abs(p) - b;
    return length(max(d, vec3<f32>(0.0))) + min(max(d.x, max(d.y, d.z)), 0.0);
}

fn sd_cylinder(p: vec3<f32>, h: f32, r: f32) -> f32 {
    let d = abs(vec2<f32>(length(p.xz), p.y)) - vec2<f32>(r, h);
    return min(max(d.x, d.y), 0.0) + length(max(d, vec2<f32>(0.0)));
}

fn volume_dist(p: vec3<f32>) -> f32 {
    let q = p - vec3<f32>(C[44], C[45], C[46]);
    if (C[41] > 0.5) { return sd_cylinder(q, C[49], C[48]); }
    return sd_box(q, vec3<f32>(C[48], C[49], C[50]));
}

fn cut(p: vec3<f32>, d: f32) -> f32 {
    if (!CUTS) { return d; }
    var r = d;
    for (var k = 0u; k < u32(C[43]); k = k + 1u) {
        let b = 72u + 6u * k;
        let pd = dot(p, vec3<f32>(C[b], C[b + 1u], C[b + 2u])) - C[b + 3u];
        let state = C[b + 4u];
        if (state < 1.5) { r = max(r, pd); }
        else if (state < 2.5) { r = max(r, -pd); }
        else { r = max(r, abs(pd) - 0.025); }
    }
    if (C[42] > 0.5) { r = max(r, volume_dist(p)); }
    return r;
}
"""

# The editor's overlay on a camera ray (``Scene.render_overlays``): the build
# volume's frame and floor and the slice planes, marched from the scene box
# up to the hit at t_scene and blended over col. A plane with visuals bit 1
# shows the objects' uncut distance as contours, normalised by its gradient.
# Plain WGSL; needs _EDIT_FN and eval_obj_bare.
_OVERLAY_FN = """
fn sd_box_ext(v: vec3<f32>) -> f32 {
    return length(max(v, vec3<f32>(0.0))) + min(max(v.x, max(v.y, v.z)), 0.0);
}

fn sd_box_frame(p0: vec3<f32>, b: vec3<f32>, e: f32) -> f32 {
    let p = abs(p0) - b;
    let q = abs(p + vec3<f32>(e)) - vec3<f32>(e);
    return min(sd_box_ext(vec3<f32>(p.x, q.y, q.z)),
               min(sd_box_ext(vec3<f32>(q.x, p.y, q.z)), sd_box_ext(vec3<f32>(q.x, q.y, p.z))));
}

fn sd_cylinder_frame(p: vec3<f32>, h: f32, r: f32, t: f32) -> f32 {
    let d_ring = length(vec2<f32>(length(p.xz) - r, abs(p.y) - h)) - t;
    let ax = abs(p.x);
    let az = abs(p.z);
    let d_xz = min(length(vec2<f32>(ax - r, az)), length(vec2<f32>(ax, az - r))) - t;
    let d_y = abs(p.y) - h;
    let d_strut = length(max(vec2<f32>(d_xz, d_y), vec2<f32>(0.0))) + min(max(d_xz, d_y), 0.0);
    return min(d_ring, d_strut);
}

fn editor_objects(p: vec3<f32>) -> f32 {
    var d = 1e30;
    for (var o = 0u; o < u32(C[63]); o = o + 1u) { d = min(d, eval_obj_bare(o, p)); }
    return d;
}

// Scene.render_field_volume: the field as a heat map (blue, green, red for 0, 1,
// 2), front to back over its box up to the hit, 128 steps at most.
fn field_volume(ro: vec3<f32>, rd: vec3<f32>, t_scene: f32, col: vec3<f32>) -> vec3<f32> {
    let lo = vec3<f32>(C[128], C[129], C[130]);
    let hi = vec3<f32>(C[132], C[133], C[134]);
    let n = vec3<i32>(i32(C[123]), i32(C[124]), i32(C[125]));
    let s = select(rd, vec3<f32>(1e-6), abs(rd) < vec3<f32>(1e-6));
    let t0 = (lo - ro) / s;
    let t1 = (hi - ro) / s;
    let t_in = max(max(min(t0.x, t1.x), min(t0.y, t1.y)), min(t0.z, t1.z));
    let t_out = min(min(max(t0.x, t1.x), max(t0.y, t1.y)), max(t0.z, t1.z));
    let t_end = min(t_scene, t_out);
    var t = max(0.0, t_in);
    var acc = vec3<f32>(0.0);
    var alpha = 0.0;
    for (var k = 0; k < i32(C[127]); k = k + 1) {     // 128, read at run time: a constant bound is unrolled (a 45 s compile on Metal)
        if (t >= t_end) { break; }
        let v = ir_volume(u32(C[122]), n, lo, hi, ro + rd * t);
        if (v > 0.05) {
            let tv = clamp(v, 0.0, 2.0);
            var c = mix(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 1.0, 0.0), tv);
            if (tv >= 1.0) { c = mix(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), tv - 1.0); }
            let a = 1.0 - exp(-v * C[121] * C[126]);
            acc = acc + c * a * (1.0 - alpha);
            alpha = alpha + a * (1.0 - alpha);
            if (alpha > 0.98) { break; }
        }
        t = t + C[126];
    }
    return col * (1.0 - alpha) + acc;
}

fn overlay(ro: vec3<f32>, rd: vec3<f32>, t_scene: f32, col_in: vec3<f32>) -> vec3<f32> {
    var col = col_in;
    if (C[120] > 0.5) { col = field_volume(ro, rd, t_scene, col); }
    let lo = vec3<f32>(C[108], C[109], C[110]);
    let hi = vec3<f32>(C[112], C[113], C[114]);
    var s = rd;
    if (abs(s.x) < 1e-6) { s.x = 1e-6; }
    if (abs(s.y) < 1e-6) { s.y = 1e-6; }
    if (abs(s.z) < 1e-6) { s.z = 1e-6; }
    let t0 = (lo - ro) / s;
    let t1 = (hi - ro) / s;
    let sl = vec2<f32>(max(max(min(t0.x, t1.x), min(t0.y, t1.y)), min(t0.z, t1.z)),
                       min(min(max(t0.x, t1.x), max(t0.y, t1.y)), max(t0.z, t1.z)));
    var t = max(0.0, sl.x);
    if (sl.x > sl.y) { return col; }
    let vol = C[40] > 0.5;
    let cyl = C[41] > 0.5;
    let c = vec3<f32>(C[44], C[45], C[46]);
    let b = vec3<f32>(C[48], C[49], C[50]);
    let f_c = c - vec3<f32>(0.0, b.y, 0.0);
    for (var step = 0; step < 256; step = step + 1) {
        let p = ro + rd * t;
        var d_bbox = 10000.0;
        var d_floor = 10000.0;
        var d_slice = 10000.0;
        var hit_slice = 0u;
        if (vol) {
            if (cyl) {
                if (C[51] > 0.5) { d_bbox = sd_cylinder_frame(p - c, b.y, b.x, C[47]); }
                if (C[60] > 0.5) { d_floor = sd_cylinder(p - f_c, 0.1, b.x); }
            } else {
                if (C[51] > 0.5) { d_bbox = sd_box_frame(p - c, b, C[47]); }
                if (C[60] > 0.5) { d_floor = sd_box(p - f_c, vec3<f32>(b.x, 0.1, b.z)); }
            }
        }
        for (var k = 0u; k < u32(C[43]); k = k + 1u) {
            let sb = 72u + 6u * k;
            if ((u32(C[sb + 5u]) & 7u) == 0u) { continue; }
            var d_p = abs(dot(p, vec3<f32>(C[sb], C[sb + 1u], C[sb + 2u])) - C[sb + 3u]) - 0.005;
            if (vol) { d_p = max(d_p, volume_dist(p)); }
            else { d_p = max(d_p, sd_box(p - (lo + hi) * 0.5, (hi - lo) * 0.5)); }
            if (d_p < d_slice) { d_slice = d_p; hit_slice = sb; }
        }
        let d = min(d_slice, min(d_bbox, d_floor));
        if (d < 0.001) {
            if (t >= t_scene + 0.002) { return col; }
            var oc = vec3<f32>(0.0);
            var alpha = 0.0;
            if (d_slice < d_bbox && d_slice < d_floor) {
                oc = vec3<f32>(0.1, 0.5, 0.9);
                alpha = 0.2;
                if ((u32(C[hit_slice + 5u]) & 2u) != 0u) {
                    let h = 0.001;
                    let v = editor_objects(p);
                    let g = vec3<f32>(editor_objects(p + vec3<f32>(h, 0.0, 0.0)) - v,
                                      editor_objects(p + vec3<f32>(0.0, h, 0.0)) - v,
                                      editor_objects(p + vec3<f32>(0.0, 0.0, h)) - v);
                    let dist = v / max(length(g) / h, 0.25) * C[61];
                    let is_line = 1.0 - smoothstep(0.0, 0.1, abs(dist - floor(dist + 0.5)));
                    var base = vec3<f32>(C[67], C[68], C[69]);
                    if (v < 0.0) { base = vec3<f32>(C[64], C[65], C[66]); }
                    oc = mix(base, vec3<f32>(1.0), is_line);
                    alpha = 1.0;
                }
            } else if (d_bbox < d_floor) {
                oc = vec3<f32>(C[52], C[53], C[54]);
                alpha = C[55];
            } else {
                oc = vec3<f32>(C[56], C[57], C[58]);
                alpha = C[59];
                let l = p.xz - c.xz;
                let dd = l - floor(l / 5.0 + 0.5) * 5.0;
                if (dot(dd, dd) < 0.1) { oc = oc * 0.5; }
            }
            return col * (1.0 - alpha) + oc * alpha;
        }
        t = t + d;
        if (t > t_scene || t > sl.y || t > 5000.0) { break; }
    }
    return col;
}
"""

# C: cam(0..2) right(4..6) up(8..10) fwd(12..14) w h t_max eps max_steps (16..20)
#    n_unbounded(21) n_nodes(22)
_FIELD = """
fn eval_obj_open(i: u32, p: vec3<f32>) -> f32 {{
    let o = OBJ[i];
    if (o.w != 0u) {{ return 1e30; }}      // hidden
    switch o.x {{
{cases}        default: {{ return 1e30; }}
    }}
}}

fn eval_obj(i: u32, p: vec3<f32>) -> f32 {{ return cut(p, eval_obj_open(i, p)); }}

fn slab(lo: vec3<f32>, hi: vec3<f32>, ro: vec3<f32>, inv: vec3<f32>) -> vec2<f32> {{
    let t0 = (lo - ro) * inv;
    let t1 = (hi - ro) * inv;
    let tn = min(t0, t1);
    let tf = max(t0, t1);
    return vec2<f32>(max(max(tn.x, tn.y), tn.z), min(min(tf.x, tf.y), tf.z));
}}

fn box_dist(lo: vec3<f32>, hi: vec3<f32>, p: vec3<f32>) -> f32 {{
    return length(max(max(lo - p, p - hi), vec3<f32>(0.0)));
}}

// Lower bound for node `nd` as seen from p (or from the ray at t when
// RAY_AWARE): a miss is 1e30, so the node is dropped.
fn node_bound(nd: Node, p: vec3<f32>, ro: vec3<f32>, inv: vec3<f32>, t: f32) -> f32 {{
    if (RAY_AWARE) {{
        let s = slab(nd.lo, nd.hi, ro, inv);
        if (s.y < t || s.x > s.y) {{ return 1e30; }}
        return max(s.x - t, 0.0);
    }}
    return box_dist(nd.lo, nd.hi, p);
}}

// Scene field at p: (distance, object id). With RAY_AWARE, boxes the ray
// misses are dropped and boxes ahead of it bound the step by their entry
// distance (id -1: not a hit candidate), so the result is a bound along
// this ray only.
fn scene_field(p: vec3<f32>, ro: vec3<f32>, inv: vec3<f32>, t: f32, eps: f32) -> vec2<f32> {{
    var best = 1e30;
    var best_id = -1.0;
    let n_unb = u32(C[21]);
    for (var k = 0u; k < n_unb; k = k + 1u) {{
        let o = UNB[k];
        let d = eval_obj(o, p);
        if (d < best) {{ best = d; best_id = f32(o); }}
    }}
    if (C[22] > 0.5) {{
        var stack: array<i32, {stack}>;
        var bound: array<f32, {stack}>;
        var sp = 1;
        stack[0] = 0;
        bound[0] = node_bound(NODES[0], p, ro, inv, t);
        loop {{
            if (sp == 0) {{ break; }}
            sp = sp - 1;
            if (bound[sp] >= best) {{ continue; }}
            let nd = NODES[stack[sp]];
            if (nd.a < 0) {{
                if (RAY_AWARE && bound[sp] > eps) {{
                    best = bound[sp];
                    best_id = -1.0;
                }} else {{
                    let o = u32(nd.b);
                    let d = eval_obj(o, p);
                    if (d < best) {{ best = d; best_id = f32(o); }}
                }}
            }} else {{
                let ca = NODES[nd.a];
                let cb = NODES[nd.b];
                let ba = node_bound(ca, p, ro, inv, t);
                let bb = node_bound(cb, p, ro, inv, t);
                // Push the farther child first so the nearer pops first.
                if (ba <= bb) {{
                    if (bb < best) {{ stack[sp] = nd.b; bound[sp] = bb; sp = sp + 1; }}
                    if (ba < best) {{ stack[sp] = nd.a; bound[sp] = ba; sp = sp + 1; }}
                }} else {{
                    if (ba < best) {{ stack[sp] = nd.a; bound[sp] = ba; sp = sp + 1; }}
                    if (bb < best) {{ stack[sp] = nd.b; bound[sp] = bb; sp = sp + 1; }}
                }}
            }}
        }}
    }}
    return vec2<f32>(best, best_id);
}}
"""

_EVAL_MAIN = """
@compute @workgroup_size({wg})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.x;
    if (i >= arrayLength(&OUT)) {{ return; }}
    let r = scene_field(IN[i].xyz, vec3<f32>(0.0), vec3<f32>(1.0), 0.0, 0.0);
    OUT[i] = vec4<f32>(r.x, r.y, 0.0, 0.0);
}}
"""

_TRACE_MAIN = """
@compute @workgroup_size({wg})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let idx = gid.x;
    let w = u32(C[16]);
    let h = u32(C[17]);
    if (idx >= w * h) {{ return; }}
    let i = idx / h;
    let j = idx % h;
    let cam = vec3<f32>(C[0], C[1], C[2]);
    let right = vec3<f32>(C[4], C[5], C[6]);
    let up = vec3<f32>(C[8], C[9], C[10]);
    let fwd = vec3<f32>(C[12], C[13], C[14]);
    let u = (f32(i) - 0.5 * C[16]) / C[17];
    let v = (f32(j) - 0.5 * C[17]) / C[17];
    let rd = normalize(u * right + v * up + 1.5 * fwd);
    var s = rd;
    if (abs(s.x) < 1e-20) {{ s.x = 1e-20; }}
    if (abs(s.y) < 1e-20) {{ s.y = 1e-20; }}
    if (abs(s.z) < 1e-20) {{ s.z = 1e-20; }}
    let inv = vec3<f32>(1.0) / s;
    let t_max = C[18];
    let eps = C[19];
    var t = 0.0;
    var hit = -1.0;
    var hit_id = -1.0;
    var steps = 0u;
    // Per-ray leaf list from this pixel's tile list (see wgsl_scene.TILE_CAP):
    // (object, entry, exit) for every leaf box the ray crosses. -1: too many
    // (or no tile list), walk the BVH instead.
    var rl: array<vec4<f32>, {ray_cap}>;
    var rcnt = -1;
    if (USE_LISTS) {{
        let nx = u32(C[25]);
        let base = u32(C[35]) + ((j / {ts}u) * nx + (i / {ts}u)) * (1u + {tile_cap}u);
        let tc = TILES[base];
        if (tc >= 0) {{
            rcnt = 0;
            for (var q = 0; q < tc; q = q + 1) {{
                let nd = NODES[u32(TILES[base + 1u + u32(q)])];
                let sl = slab(nd.lo, nd.hi, cam, inv);
                if (sl.y >= 0.0 && sl.x <= sl.y && sl.x <= t_max) {{
                    if (rcnt < {ray_cap}) {{ rl[rcnt] = vec4<f32>(f32(nd.b), sl.x, sl.y, 0.0); }}
                    rcnt = rcnt + 1;
                }}
            }}
            if (rcnt > {ray_cap}) {{ rcnt = -1; }}
        }}
    }}
    let n_unb = u32(C[21]);
    // Auto-relaxed sphere tracing (RELAX; Ban & Valasek 2023):
    // advance by omega * d, omega adapted from 1 + d / prev_d along the ray, and a
    // step whose unbounding spheres no longer overlap the next sample's is rewound
    // to the unrelaxed advance without a hit test. Every d is a real object field
    // (no ray-only box bounds), so the spheres mean what the test assumes.
    var omega = 1.0;
    var prev_d = 0.0;
    var prev_step = 0.0;
    var prev_base = 0.0;
    // A sample under the surface after one over it (a field that overestimates distance:
    // a baked grid's trilinear samples, a mesh's, a blend) brackets the surface: close in
    // on it by secant steps (REFINE_TRIPS, as march), keeping the bracket [a_t, b_t].
    var a_t = -1.0;
    var a_d = 0.0;
    var b_t = 0.0;
    var b_d = 0.0;
    var refining = 0;
    for (var k = 0u; k < u32(C[20]); k = k + 1u) {{
        steps = steps + 1u;
        let p = cam + t * rd;
        var r = vec2<f32>(1e30, -1.0);
        if (rcnt >= 0) {{
            for (var q = 0u; q < n_unb; q = q + 1u) {{
                let o = UNB[q];
                let d = eval_obj(o, p);
                if (d < r.x) {{ r = vec2<f32>(d, f32(o)); }}
            }}
            for (var q = 0; q < rcnt; q = q + 1) {{
                let e = rl[q];
                // Relaxed: the step just taken began at t - prev_step, and its overlap test
                // needs every object the ray was still in or ahead of there.
                if (e.z < t - select(0.0, prev_step, RELAX)) {{ continue; }}
                let bd = max(e.y - t, 0.0);
                if (!RELAX && bd >= r.x) {{ continue; }}
                if (!RELAX && bd > eps) {{
                    r = vec2<f32>(bd, -1.0);
                }} else {{
                    let d = eval_obj(u32(e.x), p);
                    if (d < r.x) {{ r = vec2<f32>(d, e.x); }}
                }}
            }}
        }} else {{
            r = scene_field(p, cam, inv, t, eps);
        }}
        if (refining > 0) {{
            if (r.x < 0.0 && r.y >= 0.0) {{ b_t = t; b_d = r.x; hit_id = r.y; }}
            else if (r.x < 1e20) {{ a_t = t; a_d = r.x; }}
            if (refining == REFINE_TRIPS || (r.y >= 0.0 && abs(r.x) < eps)) {{ hit = t; break; }}
            refining = refining + 1;
            t = a_t + a_d * (b_t - a_t) / (a_d - b_d);
            continue;
        }}
        if (RELAX && prev_step > prev_base && prev_step > prev_d + r.x) {{
            t = t - (prev_step - prev_base);
            prev_step = prev_base;
            omega = 1.0;
            continue;
        }}
        if (r.x < eps && r.y >= 0.0) {{
            hit_id = r.y;
            if (r.x >= 0.0 || a_t < 0.0) {{ hit = t; break; }}
            b_t = t;
            b_d = r.x;
            refining = 1;
            t = a_t + a_d * (b_t - a_t) / (a_d - b_d);
            continue;
        }}
        if (r.x < 1e20) {{ a_t = t; a_d = r.x; }}   // a box bound is a lower bound: over it too
        var step = max(r.x, eps);
        if (RELAX) {{
            var risky = false;
            if (r.y >= 0.0) {{ risky = OBJ[u32(r.y)].z != 0u; }}
            if (!risky && prev_d > 1e-6) {{
                omega = clamp(0.65 * omega + 0.35 * (1.0 + r.x / prev_d), 1.0, C[29]);
            }}
            let base = step;
            step = max(select(omega, 1.0, risky) * r.x, base);
            prev_d = r.x;
            prev_base = base;
            prev_step = step;
        }}
        t = t + step;
        if (t > t_max) {{ break; }}
    }}
    if (refining > 0 && hit < 0.0) {{ hit = t; }}   // out of steps mid-refine: the last estimate
    OUT[idx] = vec4<f32>(hit, hit_id, f32(steps), 0.0);
}}
"""


# C (continued): tiles across (25), tiles down (26), env offset (27), max bounces (28), omega_max (29)
_TILES_MAIN = """
@compute @workgroup_size({wg})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let tile = gid.x;
    let nx = u32(C[25]);
    let ny = u32(C[26]);
    if (tile >= nx * ny) {{ return; }}
    let tx = tile % nx;
    let ty = tile / nx;
    let cam = vec3<f32>(C[0], C[1], C[2]);
    let right = vec3<f32>(C[4], C[5], C[6]);
    let up = vec3<f32>(C[8], C[9], C[10]);
    let fwd = vec3<f32>(C[12], C[13], C[14]);
    let wd = C[16];
    let ht = C[17];
    let m = 1.0;
    let ts = f32({ts});
    let u0 = (f32(tx) * ts - m - 0.5 * wd) / ht;
    let u1 = (f32(tx) * ts + ts - 1.0 + m - 0.5 * wd) / ht;
    let v0 = (f32(ty) * ts - m - 0.5 * ht) / ht;
    let v1 = (f32(ty) * ts + ts - 1.0 + m - 0.5 * ht) / ht;
    let d00 = u0 * right + v0 * up + 1.5 * fwd;
    let d10 = u1 * right + v0 * up + 1.5 * fwd;
    let d11 = u1 * right + v1 * up + 1.5 * fwd;
    let d01 = u0 * right + v1 * up + 1.5 * fwd;
    let inner = d00 + d10 + d11 + d01;
    var planes: array<vec3<f32>, 5>;
    planes[0] = cross(d00, d10);
    planes[1] = cross(d10, d11);
    planes[2] = cross(d11, d01);
    planes[3] = cross(d01, d00);
    planes[4] = fwd;
    for (var k = 0u; k < 4u; k = k + 1u) {{
        if (dot(planes[k], inner) < 0.0) {{ planes[k] = -planes[k]; }}
    }}
    let base = u32(C[35]) + tile * (1u + {cap}u);
    var cnt = 0u;
    var overflow = false;
    for (var k = 0u; k < u32(C[22]); k = k + 1u) {{
        let nd = NODES[k];
        if (nd.a >= 0) {{ continue; }}
        var keep = true;
        for (var q = 0u; q < 5u; q = q + 1u) {{
            let nrm = planes[q];
            let pv = select(nd.lo, nd.hi, nrm > vec3<f32>(0.0));
            if (dot(nrm, pv - cam) < 0.0) {{ keep = false; }}
        }}
        if (keep) {{
            if (cnt < {cap}u) {{ TILES[base + 1u + cnt] = i32(k); cnt = cnt + 1u; }} else {{ overflow = true; }}
        }}
    }}
    TILES[base] = select(i32(cnt), -1, overflow);
}}
"""

SHADOW_STEPS = 256   # a runtime loop bound: rays stop at the light or an occluder long before
SHADOW_CAP = 8      # leaves kept per shadow ray; more means the ray walks the BVH
SHADOW_BIAS = 0.01   # origin offset along the normal, scene units
SHADOW_MIN_STEP = 0.004
SHADOW_EXHAUSTED = 0.0  # a ray still short of the light after SHADOW_STEPS: shadowed (#286)

# Hard shadow ray: sphere-trace the guarded scene field toward the light,
# with a per-ray leaf list (as the trace's), bounded by the light's distance (or the scene's t_max for a sun). It is
# binary, and keeps a small minimum step and many steps so thin occluders are
# not stepped over. Any
# object sample under the surface (a sign change since the last one: a field
# that overestimates distance can land a step inside a thin wall) is an
# occluder. A ray that runs out of steps before ``reach`` is still grazing
# geometry, and counts as shadowed (SHADOW_EXHAUSTED; counted lit at 48
# steps, it leaked light through lattices, #286 / #218); SHADOW_STEPS is a
# runtime loop bound, so raising it costs no compile time.
# The BVH leaves a segment [0, reach] crosses, in no order, as (object, entry,
# exit); more than ``cap`` returns -1 and the caller walks the BVH instead.
_LEAVES_FN = """
fn {name}(ro: vec3<f32>, inv: vec3<f32>, reach: f32, rl: ptr<function, array<vec4<f32>, {cap}>>) -> i32 {{
    var cnt = 0;
    if (C[22] < 0.5) {{ return 0; }}
    var stack: array<i32, {stack}>;
    var sp = 1;
    stack[0] = 0;
    loop {{
        if (sp == 0) {{ break; }}
        sp = sp - 1;
        let nd = NODES[stack[sp]];
        let sl = slab(nd.lo, nd.hi, ro, inv);
        if (sl.y < 0.0 || sl.x > sl.y || sl.x > reach) {{ continue; }}
        if (nd.a < 0) {{
            if (cnt >= {cap}) {{ return -1; }}
            (*rl)[cnt] = vec4<f32>(f32(nd.b), sl.x, sl.y, 0.0);
            cnt = cnt + 1;
        }} else {{
            stack[sp] = nd.a; sp = sp + 1;
            stack[sp] = nd.b; sp = sp + 1;
        }}
    }}
    return cnt;
}}
"""

_SHADOW_FN = """
fn shadow(ro: vec3<f32>, rd: vec3<f32>, reach: f32) -> f32 {{
    var s = rd;
    if (abs(s.x) < 1e-20) {{ s.x = 1e-20; }}
    if (abs(s.y) < 1e-20) {{ s.y = 1e-20; }}
    if (abs(s.z) < 1e-20) {{ s.z = 1e-20; }}
    let inv = vec3<f32>(1.0) / s;
    var rl: array<vec4<f32>, {cap}>;
    let rcnt = shadow_leaves(ro, inv, reach, &rl);
    let n_unb = u32(C[21]);
    var t = 0.0;
    for (var k = 0; k < {steps}; k = k + 1) {{
        if (t >= reach) {{ break; }}
        let p = ro + rd * t;
        var r = vec2<f32>(1e30, -1.0);
        if (rcnt >= 0) {{
            for (var q = 0u; q < n_unb; q = q + 1u) {{
                let o = UNB[q];
                let d = eval_obj(o, p);
                if (d < r.x) {{ r = vec2<f32>(d, f32(o)); }}
            }}
            for (var q = 0; q < rcnt; q = q + 1) {{
                let e = rl[q];
                if (e.z < t) {{ continue; }}
                let bd = max(e.y - t, 0.0);
                if (bd >= r.x) {{ continue; }}
                if (bd > 0.001) {{
                    r = vec2<f32>(bd, -1.0);
                }} else {{
                    let d = eval_obj(u32(e.x), p);
                    if (d < r.x) {{ r = vec2<f32>(d, e.x); }}
                }}
            }}
        }} else {{
            r = scene_field(p, ro, inv, t, 0.001);
        }}
        if (r.x < 0.001 && r.y >= 0.0) {{ return 0.0; }}   // at or under the surface
        t = t + max(r.x, {min_step});
    }}
    if (t >= reach) {{ return 1.0; }}
    return {exhausted};
}}
"""

_RAW = """
fn eval_obj_bare(i: u32, p: vec3<f32>) -> f32 {{
    let o = OBJ[i];
    if (o.w != 0u) {{ return 1e30; }}      // hidden
    switch o.x {{
{raw_cases}        default: {{ return 1e30; }}
    }}
}}

fn eval_obj_raw(i: u32, p: vec3<f32>) -> f32 {{ return cut(p, eval_obj_bare(i, p)); }}
"""

# The scene's baked grid (``Scene.sdf_grid``, ``grid_store.GridStore``):
# GRID is the (res.x, res.y, res.z) vertex samples over the closed box
# gmin..gmax in C order. Smoothstep-trilinear inside the box, 100 for a
# neighbour past the last index, the distance to the box + 0.1 outside it.
# gsize is passed rather than derived, as the box size the lookup divides by.
# With a detail layer (detail > 1, grid_store.GridDetail) GRID continues with one
# value a cell (its brick's row, or -1) and then the bricks, (detail + 1)^3 vertex
# samples each; a cell with a brick is plain trilinear in it.
# Plain WGSL (no format braces).
SCENE_GRID_FN = """
fn scene_grid_fetch(I: vec3<i32>, res: vec3<i32>) -> f32 {
    if (any(I < vec3<i32>(0)) || any(I >= res)) { return 100.0; }
    return GRID[u32((I.x * res.y + I.y) * res.z + I.z)];
}

fn scene_grid_brick(at: u32, n1: u32, u: vec3<f32>) -> f32 {
    let top = f32(n1) - 2.0;
    let b = clamp(floor(u), vec3<f32>(0.0), vec3<f32>(top));
    let f = u - b;
    let k = at + (u32(b.x) * n1 + u32(b.y)) * n1 + u32(b.z);
    let c00 = mix(GRID[k], GRID[k + n1 * n1], f.x);
    let c10 = mix(GRID[k + n1], GRID[k + n1 * n1 + n1], f.x);
    let c01 = mix(GRID[k + 1u], GRID[k + n1 * n1 + 1u], f.x);
    let c11 = mix(GRID[k + n1 + 1u], GRID[k + n1 * n1 + n1 + 1u], f.x);
    return mix(mix(c00, c10, f.y), mix(c01, c11, f.y), f.z);
}

fn sample_scene_grid(p: vec3<f32>, gmin: vec3<f32>, gmax: vec3<f32>, gsize: vec3<f32>,
                     res: vec3<i32>, detail: i32) -> f32 {
    if (all(p >= gmin) && all(p <= gmax)) {
        let gp = (p - gmin) / gsize * (vec3<f32>(res) - 1.0);
        // The cell holding p, the last one for a point on the top faces: no weight, however
        // small, then falls on a sample past the grid.
        let base = clamp(floor(gp), vec3<f32>(0.0), vec3<f32>(res) - 2.0);
        if (detail > 1) {
            let cells = res - vec3<i32>(1);
            let c = clamp(vec3<i32>(base), vec3<i32>(0), cells - vec3<i32>(1));
            let n_grid = u32(res.x) * u32(res.y) * u32(res.z);
            let row = GRID[n_grid + (u32(c.x) * u32(cells.y) + u32(c.y)) * u32(cells.z) + u32(c.z)];
            if (row >= 0.0) {
                let n1 = u32(detail) + 1u;
                let at = n_grid + u32(cells.x) * u32(cells.y) * u32(cells.z) + u32(row) * n1 * n1 * n1;
                return scene_grid_brick(at, n1, (gp - vec3<f32>(c)) * f32(detail));
            }
        }
        // Plain trilinear, the interpolant every other reader of a grid uses (GridSDF, the
        // exporter's marching cubes, the simplifier): the surface drawn is the surface exported.
        let f = gp - base;
        let b = vec3<i32>(base);
        let c00 = mix(scene_grid_fetch(b, res), scene_grid_fetch(b + vec3<i32>(1, 0, 0), res), f.x);
        let c10 = mix(scene_grid_fetch(b + vec3<i32>(0, 1, 0), res), scene_grid_fetch(b + vec3<i32>(1, 1, 0), res), f.x);
        let c01 = mix(scene_grid_fetch(b + vec3<i32>(0, 0, 1), res), scene_grid_fetch(b + vec3<i32>(1, 0, 1), res), f.x);
        let c11 = mix(scene_grid_fetch(b + vec3<i32>(0, 1, 1), res), scene_grid_fetch(b + vec3<i32>(1, 1, 1), res), f.x);
        return mix(mix(c00, c10, f.y), mix(c01, c11, f.y), f.z);
    }
    let q = abs(p - (gmin + gmax) * 0.5) - (gmax - gmin) * 0.5;
    return length(max(q, vec3<f32>(0.0))) + 0.1;
}
"""

# A scene grid's object: its box in slots P[b ...] (SceneLayout._load_grid).
# Outside the box it is the box distance + one voxel (P[b + 12]), not
# + 0.1: a ray stepped to the box's entry can round to just outside
# it, and a 0.1 step from there jumps the grid's 2-voxel margin into a surface
# near the face; with nothing added it would read as a hit there.
_GRID_OBJ_FN = """
@group(0) @binding(10) var<storage, read> GRID: array<f32>;
const GRID_OBJ: u32 = {grid_obj}u;

fn scene_grid_obj(p: vec3<f32>, b: u32) -> f32 {{
    let lo = vec3<f32>(P[b], P[b + 1u], P[b + 2u]);
    let hi = vec3<f32>(P[b + 3u], P[b + 4u], P[b + 5u]);
    let q = max(max(lo - p, p - hi), vec3<f32>(0.0));
    if (any(q > vec3<f32>(0.0))) {{ return length(q) + P[b + 12u]; }}
    return sample_scene_grid(p, vec3<f32>(P[b], P[b + 1u], P[b + 2u]), vec3<f32>(P[b + 3u], P[b + 4u], P[b + 5u]),
                             vec3<f32>(P[b + 6u], P[b + 7u], P[b + 8u]),
                             vec3<i32>(i32(P[b + 9u]), i32(P[b + 10u]), i32(P[b + 11u])), i32(P[b + 13u]));
}}
"""

# What a hit id becomes in shading: the object whose material and normal it
# takes. Without a scene grid that is the hit object itself.
_HIT_PLAIN = """
fn hit_owner(id: u32, p: vec3<f32>) -> u32 { return id; }
fn hit_normal(id: u32, o: u32, p: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> { return surface_normal(o, p, fallback); }
"""

# A grid hit (the resolving trip, #143): the nearest object by its own
# field owns it, found by a point query over the objects' own tree (root
# C[37]; the C[38] unbounded ones follow the marched ones in UNB). Its normal
# is a central difference a voxel wide (P[b + 12]) of the grid: the objects
# marched beside it (an analytic layer, C[39]) are not in it, and a hit of
# theirs takes their own normal.
_HIT_GRID = """
fn resolve_point(p: vec3<f32>) -> vec2<f32> {{
    var best = 1e30;
    var owner = -1.0;
    let off = u32(C[21]);
    for (var k = 0u; k < u32(C[38]); k = k + 1u) {{
        let o = UNB[off + k];
        let d = eval_obj_raw(o, p);
        if (d < best) {{ best = d; owner = f32(o); }}
    }}
    let root = i32(C[37]);
    if (root >= 0) {{
        var stack: array<i32, {stack}>;
        var sp = 1;
        stack[0] = root;
        loop {{
            if (sp == 0) {{ break; }}
            sp = sp - 1;
            let nd = NODES[stack[sp]];
            if (length(max(max(nd.lo - p, p - nd.hi), vec3<f32>(0.0))) >= best) {{ continue; }}
            if (nd.a < 0) {{
                let d = eval_obj_raw(u32(nd.b), p);
                if (d < best) {{ best = d; owner = f32(nd.b); }}
            }} else {{
                stack[sp] = nd.a; sp = sp + 1;
                stack[sp] = nd.b; sp = sp + 1;
            }}
        }}
    }}
    return vec2<f32>(best, owner);
}}

fn hit_owner(id: u32, p: vec3<f32>) -> u32 {{
    if (id != GRID_OBJ) {{ return id; }}
    let r = resolve_point(p);
    if (r.y < 0.0) {{ return GRID_OBJ; }}
    return u32(r.y);
}}

fn grid_tap_field(p: vec3<f32>) -> f32 {{
    return scene_grid_obj(p, OBJ[GRID_OBJ].y);
}}

fn hit_normal(id: u32, o: u32, p: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {{
    if (id != GRID_OBJ) {{ return surface_normal(o, p, fallback); }}
    let h = P[OBJ[GRID_OBJ].y + 12u] / max(P[OBJ[GRID_OBJ].y + 13u], 1.0);   // a voxel, or a detail brick's
    let g = vec3<f32>(
        grid_tap_field(p + vec3<f32>(h, 0.0, 0.0)) - grid_tap_field(p - vec3<f32>(h, 0.0, 0.0)),
        grid_tap_field(p + vec3<f32>(0.0, h, 0.0)) - grid_tap_field(p - vec3<f32>(0.0, h, 0.0)),
        grid_tap_field(p + vec3<f32>(0.0, 0.0, h)) - grid_tap_field(p - vec3<f32>(0.0, 0.0, h)));
    if (dot(g, g) < 1e-20) {{ return fallback; }}
    return normalize(g);
}}
"""

# ENV: [0] bg_color, use_gradient  [1] zenith, skylight_enabled
#      [2] skylight colour * intensity, has_visible_environment  [3] n_lights
#      [4] light_env_scale, exposure
#      then per light: (pos, type), (colour * intensity, 0), (colour, 0)
# MAT: per object (colour, metallic), (emission radiance * emissivity * 10, roughness),
#      (alpha, ior, coat, coat roughness), (paint kind, its first row, 0, 0),
#      (glass medium: scatter per mm, attenuation distance, anisotropy, 0); the
#      paints' rows follow the environment's. ``material(obj, p)`` reads them.
# The HDRI (``Scene.sample_hdri``): equirectangular, bilinear, unscaled. HDRI is
# (H, W) RGB triplets, row-major; env(3).y is H (0: none), env(3).z the exposure,
# env(3).w W. Plain WGSL.
_HDRI_FN = """
@group(0) @binding(11) var<storage, read> HDRI: array<f32>;

fn hdri_px(x: i32, y: i32, w: i32) -> vec3<f32> {
    let k = u32(y * w + x) * 3u;
    return vec3<f32>(HDRI[k], HDRI[k + 1u], HDRI[k + 2u]);
}

fn sample_hdri(rd: vec3<f32>) -> vec3<f32> {
    let w = env(3u).w;
    let h = env(3u).y;
    let theta = acos(clamp(rd.y, -1.0, 1.0));
    let phi = atan2(rd.z, rd.x);
    let fx = clamp((phi + 3.14159265358979) / 6.28318530717958 * (w - 1.0), 0.0, w - 1.0);
    let fy = clamp(theta / 3.14159265358979 * (h - 1.0), 0.0, h - 1.0);
    let iw = i32(w);
    let x0 = i32(floor(fx));
    let y0 = i32(floor(fy));
    let x1 = min(x0 + 1, iw - 1);
    let y1 = min(y0 + 1, i32(h) - 1);
    let tx = fx - floor(fx);
    let ty = fy - floor(fy);
    return (hdri_px(x0, y0, iw) * (1.0 - tx) + hdri_px(x1, y0, iw) * tx) * (1.0 - ty)
         + (hdri_px(x0, y1, iw) * (1.0 - tx) + hdri_px(x1, y1, iw) * tx) * ty;
}
"""
_HDRI_STUB = "fn sample_hdri(rd: vec3<f32>) -> vec3<f32> { return vec3<f32>(0.0); }\n"

_PAINT_LIB = """
struct Mat {{ a: vec4<f32>, b: vec4<f32>, c: vec4<f32> }}

// A paint's material: Material(color, alpha) with the reference objects' fixed rest
// (metallic 0, ior 1.5, no emission or coat; roughness 0.5 for the axes, 1 for an image).
fn painted(col: vec3<f32>, alpha: f32, rough: f32) -> Mat {{
    return Mat(vec4<f32>(col, 0.0), vec4<f32>(0.0, 0.0, 0.0, rough), vec4<f32>(alpha, 1.5, 0.0, 0.0));
}}

fn paint_arrow(radial: f32, axial: f32, h: f32, r: f32) -> f32 {{
    let q = vec2<f32>(radial, axial);
    let k = vec2<f32>(-r, h);
    let w = vec2<f32>(q.x - r, q.y);
    let t = clamp(dot(w, k) / dot(k, k), 0.0, 1.0);
    var d = length(q - (vec2<f32>(r, 0.0) + k * t));
    if (q.y < 0.0) {{
        if (q.x < r) {{ d = -q.y; }} else {{ d = length(vec2<f32>(q.x - r, q.y)); }}
    }}
    return d;
}}

// Gizmo.SDF_with_material's choice: the nearest of the X, Y, Z axes (line and head) and the origin.
fn paint_axes(row: u32, p: vec3<f32>) -> Mat {{
    let r0 = MAT[row];
    let q = p - r0.xyz;
    let size = r0.w;
    let t = MAT[row + 1u].x;
    let h = t * 10.0;
    let rr = t * 2.5;
    let dx = min(length(q - vec3<f32>(clamp(q.x, 0.0, size), 0.0, 0.0)) - t, paint_arrow(length(q.yz), q.x - size, h, rr));
    let dy = min(length(q - vec3<f32>(0.0, clamp(q.y, 0.0, size), 0.0)) - t, paint_arrow(length(q.xz), q.y - size, h, rr));
    let dz = min(length(q - vec3<f32>(0.0, 0.0, clamp(q.z, 0.0, size))) - t, paint_arrow(length(q.xy), q.z - size, h, rr));
    var best = dx;
    var col = vec3<f32>(0.8, 0.1, 0.1);
    if (dy < best) {{ best = dy; col = vec3<f32>(0.1, 0.8, 0.1); }}
    if (dz < best) {{ best = dz; col = vec3<f32>(0.1, 0.1, 0.9); }}
    if (length(q) - t * 2.0 < best) {{ col = vec3<f32>(0.9, 0.9, 0.9); }}
    return painted(col, 1.0, 0.5);
}}

{tex_fn}

const OOB_RED: vec3<f32> = vec3<f32>(1.0, 0.08, 0.08);

fn material_full(obj: u32, p: vec3<f32>) -> Mat {{
    let k = MAT_ROWS * obj;     // MAT_ROWS
    if (PAINT) {{
        let pr = MAT[k + 3u];
        if (pr.x > 0.5 && pr.x < 1.5) {{ return paint_axes(u32(pr.y), p); }}
        if (pr.x > 1.5 && pr.x < 2.5) {{ return paint_image(u32(pr.y), p); }}
        if (pr.x > 2.5) {{ return paint_volume(u32(pr.y), p); }}
    }}
    var a = MAT[k];
    if (C[71] > 0.5 && volume_dist(p) > 0.0) {{       // outside the build volume (oob_mode 1)
        a = vec4<f32>(mix(a.xyz, OOB_RED, 0.8), a.w);
    }}
    return Mat(a, MAT[k + 1u], MAT[k + 2u]);
}}

// C[158] > 0: the low-resolution look (``Scene.render_mode = "low"``): every surface
// opaque, non-metallic and uncoated, so it shades as plain Lambert plus ambient. A
// reference image (paint kind 2) keeps its see-through opacity.
fn material(obj: u32, p: vec3<f32>) -> Mat {{
    var m = material_full(obj, p);
    if (C[158] > 0.5 && !(PAINT && abs(MAT[MAT_ROWS * obj + 3u].x - 2.0) < 0.5)) {{
        m.a.w = 0.0;
        m.c = vec4<f32>(1.0, m.c.y, 0.0, 0.0);
    }}
    return m;
}}
"""
_TEX_FN = """
@group(0) @binding(12) var<storage, read> TEX: array<vec4<f32>>;

// RefImage.get_material: rows (centre, width), (right, height), (up, opacity),
// (texture width, height, first texel, 0).
fn paint_image(row: u32, p: vec3<f32>) -> Mat {
    let r0 = MAT[row];
    let r1 = MAT[row + 1u];
    let r2 = MAT[row + 2u];
    let r3 = MAT[row + 3u];
    let d = p - r0.xyz;
    let qx = dot(d, r1.xyz);
    let qy = dot(d, r2.xyz);
    let tw = i32(r3.x);
    let th = i32(r3.y);
    let u = clamp(qx / r0.w + 0.5, 0.0, 1.0);
    let v = clamp(0.5 - qy / r1.w, 0.0, 1.0);
    let xf = u * f32(tw - 1);
    let yf = v * f32(th - 1);
    let x0 = max(min(i32(floor(xf)), tw - 2), 0);
    let y0 = max(min(i32(floor(yf)), th - 2), 0);
    let fx = xf - f32(x0);
    let fy = yf - f32(y0);
    let b = u32(r3.z);
    let c00 = TEX[b + u32(y0 * tw + x0)];
    let c10 = TEX[b + u32(y0 * tw + x0 + 1)];
    let c01 = TEX[b + u32((y0 + 1) * tw + x0)];
    let c11 = TEX[b + u32((y0 + 1) * tw + x0 + 1)];
    let c = mix(mix(c00, c10, fx), mix(c01, c11, fx), fy);
    return painted(c.xyz, c.w * r2.w, 1.0);
}

// A baked get_material (VolumePaint): rows (lo, 0), (hi, 0), (nx, ny, nz, first texel);
// three texels (the Mat rows) per grid vertex, x-major. Trilinear, clamped to the box.
fn paint_volume(row: u32, p: vec3<f32>) -> Mat {
    let lo = MAT[row].xyz;
    let hi = MAT[row + 1u].xyz;
    let r2 = MAT[row + 2u];
    let n = vec3<i32>(i32(r2.x), i32(r2.y), i32(r2.z));
    let f = clamp((p - lo) / (hi - lo), vec3<f32>(0.0), vec3<f32>(1.0)) * vec3<f32>(n - vec3<i32>(1));
    let i0 = max(min(vec3<i32>(floor(f)), n - vec3<i32>(2)), vec3<i32>(0));
    let t = f - vec3<f32>(i0);
    var a = vec4<f32>(0.0);
    var b = vec4<f32>(0.0);
    var c = vec4<f32>(0.0);
    for (var k = 0u; k < 8u; k = k + 1u) {
        let o = vec3<i32>(i32(k & 1u), i32((k >> 1u) & 1u), i32((k >> 2u) & 1u));
        let w3 = select(vec3<f32>(1.0) - t, t, o == vec3<i32>(1));
        let w = w3.x * w3.y * w3.z;
        let v = i0 + o;
        let at = u32(r2.w) + 3u * u32((v.x * n.y + v.y) * n.z + v.z);
        a = a + w * TEX[at];
        b = b + w * TEX[at + 1u];
        c = c + w * TEX[at + 2u];
    }
    return Mat(a, b, c);
}
"""
_TEX_STUB = ("fn paint_image(row: u32, p: vec3<f32>) -> Mat { return Mat(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0)); }\n"
             "fn paint_volume(row: u32, p: vec3<f32>) -> Mat { return Mat(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0)); }\n")

_SHADE_LIB = """
const SH_PI: f32 = 3.14159;

{hdri_fn}

fn ambient_env(dir: vec3<f32>, bg: vec3<f32>, zen: vec3<f32>, grad: f32) -> vec3<f32> {{
    var result = bg;
    if (grad > 0.5) {{
        let t = pow(clamp(dir.y, 0.0, 1.0), 0.6);
        result = bg * (1.0 - t) + zen * t;
    }}
    return result;
}}

fn sun_disc(bg0: vec3<f32>, rd: vec3<f32>) -> vec3<f32> {{
    var bg = bg0;
    if (u32(env(3).x) > 0u && env(5).w > 0.5) {{
        let sun_dir = normalize(env(5).xyz);
        let sun_dot = dot(rd, sun_dir);
        if (sun_dot > 0.9985) {{
            bg = env(7).xyz * 5.0;
        }} else if (sun_dot > 0.98) {{
            bg = bg + env(7).xyz * ((sun_dot - 0.98) / (0.9985 - 0.98)) * 0.5;
        }}
    }}
    return bg;
}}

// What the camera sees where a ray escapes: the backdrop alone.
fn background(rd: vec3<f32>) -> vec3<f32> {{
    let bg0 = env(0);
    var bg = ambient_env(rd, bg0.xyz, env(1).xyz, bg0.w);
    if (SKY_MAP && env(3).y > 0.5) {{ bg = sample_hdri(rd) * env(3).z; }}
    return sun_disc(bg, rd);
}}

// What an escaped bounce lights the scene with: the backdrop's colours scaled
// by light_env_scale (an HDRI is its own light, unscaled), plus the skylight.
fn light_background(rd: vec3<f32>) -> vec3<f32> {{
    let bg0 = env(0);
    var bg = ambient_env(rd, bg0.xyz, env(1).xyz, bg0.w) * env(4).x;
    if (SKY_MAP && env(3).y > 0.5) {{ bg = sample_hdri(rd) * env(3).z; }}
    if (env(1).w > 0.5 && env(2).w > 0.5) {{ bg = bg + env(2).xyz; }}
    return sun_disc(bg, rd);
}}

fn fresnel_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {{
    return f0 + (vec3<f32>(1.0) - f0) * pow(max(1.0 - cos_theta, 0.0), 5.0);
}}

fn distribution_ggx(n: vec3<f32>, h: vec3<f32>, roughness: f32) -> f32 {{
    let a = roughness * roughness;
    let a2 = a * a;
    let n_dot_h = max(dot(n, h), 0.0);
    let denom = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    return a2 / (SH_PI * denom * denom);
}}

fn geometry_smith(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, roughness: f32) -> f32 {{
    let r = roughness + 1.0;
    let k = (r * r) / 8.0;
    let n_dot_v = max(dot(n, v), 0.0);
    let n_dot_l = max(dot(n, l), 0.0);
    return (n_dot_l / (n_dot_l * (1.0 - k) + k)) * (n_dot_v / (n_dot_v * (1.0 - k) + k));
}}

fn aces(x: vec3<f32>) -> vec3<f32> {{
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3<f32>(0.0), vec3<f32>(1.0));
}}

// The picked object's tint (``Scene._apply_highlight_overlay``), on the displayed colour.
fn picked(c: vec3<f32>) -> vec3<f32> {{ return c * 0.5 + vec3<f32>(1.0, 0.82, 0.22) * 0.5; }}

fn surface_normal(o: u32, p: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {{
    let h = 0.001;
    let g = vec3<f32>(
        eval_obj_raw(o, p + vec3<f32>(h, 0.0, 0.0)) - eval_obj_raw(o, p - vec3<f32>(h, 0.0, 0.0)),
        eval_obj_raw(o, p + vec3<f32>(0.0, h, 0.0)) - eval_obj_raw(o, p - vec3<f32>(0.0, h, 0.0)),
        eval_obj_raw(o, p + vec3<f32>(0.0, 0.0, h)) - eval_obj_raw(o, p - vec3<f32>(0.0, 0.0, h)));
    if (dot(g, g) < 1e-20) {{ return fallback; }}
    return normalize(g);
}}

{hit_fns}
{shadow_fn}
{glass_fn}

// Everything a hit contributes, before tone mapping: emission, per-light
// direct lighting (shadowed when SHADOWS), the 0.15-weighted ambient.
const LOW_SHADOW: f32 = 0.5;     // light a cast shadow keeps in the low-resolution look
const LOW_AMBIENT: f32 = 0.45;   // its ambient weight (0.15 in the full look)

fn shade_surface(obj: u32, p: vec3<f32>, rd: vec3<f32>, n: vec3<f32>) -> vec3<f32> {{
    var color = vec3<f32>(0.0);
    let view_dir = -rd;
    let n_dot_v = max(dot(n, view_dir), 0.0001);
    let refl_dir = normalize(2.0 * n_dot_v * n - view_dir);
    let mt = material(obj, p);
    let m0 = mt.a;
    let m1 = mt.b;
    let albedo = m0.xyz;
    let metallic = m0.w;
    let roughness = m1.w;
    let bg0 = env(0u);
    var ibl_diff = ambient_env(n, bg0.xyz, env(1u).xyz, bg0.w) * env(4u).x;
    var ibl_spec = ambient_env(refl_dir, bg0.xyz, env(1u).xyz, bg0.w) * env(4u).x;
    if (SKY_MAP && env(3u).y > 0.5) {{
        ibl_diff = sample_hdri(n) * env(3u).z;
        ibl_spec = sample_hdri(refl_dir) * env(3u).z;
    }}
    color = color + m1.xyz;
    let sky_on = env(1u).w > 0.5;
    if (sky_on) {{
        ibl_diff = ibl_diff + env(2u).xyz;
        ibl_spec = ibl_spec + env(2u).xyz * 0.5;
    }}
    let n_lights = u32(env(3u).x);
    for (var l = 0u; l < n_lights; l = l + 1u) {{
        let lp = env(5u + 3u * l);
        var radiance = env(6u + 3u * l).xyz;
        var l_dir = vec3<f32>(0.0, 0.0, 1.0);
        if (lp.w > 0.5) {{
            l_dir = normalize(lp.xyz);
        }} else {{
            l_dir = normalize(lp.xyz - p);
            radiance = radiance / max(dot(lp.xyz - p, lp.xyz - p), 0.0001);
        }}
        let n_dot_l = max(dot(n, l_dir), 0.0);
        if (SHADOWS && n_dot_l > 0.0) {{
            var reach = C[18];
            if (lp.w < 0.5) {{ reach = length(lp.xyz - p); }}
            var lit = shadow(p + n * SHADOW_BIAS, l_dir, reach);
            // the low-resolution look has no bounced fill light: a cast shadow keeps LOW_SHADOW of the light
            if (C[158] > 0.5) {{ lit = mix(LOW_SHADOW, 1.0, lit); }}
            radiance = radiance * lit;
        }}
        if (metallic > 0.5) {{
            let hv = normalize(view_dir + l_dir);
            let d = distribution_ggx(n, hv, max(roughness, 0.05));
            let g = geometry_smith(n, view_dir, l_dir, roughness);
            let f = fresnel_schlick(max(dot(view_dir, hv), 0.0), albedo);
            let denom = 4.0 * n_dot_v * max(n_dot_l, 0.001);
            color = color + f * d * g * n_dot_l * radiance / denom;
        }} else {{
            // Lambertian under an optional clearcoat (Scene._coat_direct)
            var direct = (albedo / SH_PI) * radiance * n_dot_l;
            let m2 = mt.c;
            if (m2.z > 0.0) {{
                let hv = normalize(view_dir + l_dir);
                let f = 0.04 + 0.96 * pow(max(1.0 - dot(view_dir, hv), 0.0), 5.0);
                let d = distribution_ggx(n, hv, max(m2.w, 0.05));
                let g = geometry_smith(n, view_dir, l_dir, max(m2.w, 0.05));
                let spec = f * d * g / (4.0 * n_dot_v * max(n_dot_l, 0.001));
                let f_v = 0.04 + 0.96 * pow(max(1.0 - n_dot_v, 0.0), 5.0);
                direct = direct * (1.0 - m2.z * f_v) + m2.z * spec * radiance * n_dot_l;
            }}
            color = color + direct;
        }}
    }}
    if (sky_on) {{
        // the low-resolution look lifts the ambient (LOW_AMBIENT for 0.15) to stand in for bounced light
        let amb = select(0.15, LOW_AMBIENT, C[158] > 0.5);
        if (metallic > 0.5) {{
            color = color + ibl_spec * fresnel_schlick(n_dot_v, albedo) * 0.15;
        }} else {{
            let f_d = fresnel_schlick(n_dot_v, vec3<f32>(0.04));
            color = color + ibl_diff * albedo * (vec3<f32>(1.0) - f_d) * amb;
        }}
    }}
    return color;
}}

"""

_SHADE_ENTRY = """
@compute @workgroup_size({wg})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let idx = gid.x;
    let w = u32(C[16]);
    let h = u32(C[17]);
    if (idx >= w * h) {{ return; }}
    let i = idx / h;
    let j = idx % h;
    let cam = vec3<f32>(C[0], C[1], C[2]);
    let right = vec3<f32>(C[4], C[5], C[6]);
    let up = vec3<f32>(C[8], C[9], C[10]);
    let fwd = vec3<f32>(C[12], C[13], C[14]);
    let u = (f32(i) - 0.5 * C[16]) / C[17];
    let v = (f32(j) - 0.5 * C[17]) / C[17];
    let rd = normalize(u * right + v * up + 1.5 * fwd);
    let hit = IN[idx];
    var color = vec3<f32>(0.0);
    var owner = -1.0;
    var t_hit = 1e30;
    if (hit.y < 0.0) {{
        color = background(rd);
    }} else {{
        t_hit = hit.x;
        let p = cam + rd * hit.x;
        let obj = hit_owner(u32(hit.y), p);
        owner = f32(obj);
        let n = hit_normal(u32(hit.y), obj, p, -rd);
        if (GLASS && material(obj, p).c.x < 0.99) {{
            color = glass_color(obj, p, rd, n);
        }} else {{
            color = shade_surface(obj, p, rd, n);
        }}
    }}
    if (OVERLAYS && C[70] > 0.5) {{ color = overlay(cam, rd, t_hit, color); }}
    var mapped = pow(max(aces(color * env(4u).y), vec3<f32>(0.0)), vec3<f32>(1.0 / 2.2));
    if (C[62] >= 0.0 && owner == C[62]) {{ mapped = picked(mapped); }}
    OUT[idx] = vec4<f32>(mapped, 1.0);
}}
"""

_SHADOW_STUB = "fn shadow(ro: vec3<f32>, rd: vec3<f32>, reach: f32) -> f32 { return 1.0; }\n"
GLASS_STACK = 8     # pending reflected rays; bounds max_bounces
GLASS_STEPS = 256
REFINE_TRIPS = 5    # secant samples closing in on a crossed surface
GLASS_CAP = 16      # leaves kept per glass ray; more means the ray walks the BVH
GLASS_BIAS = 0.005  # origin offset off the interface

# Glass, mirroring the opaque-object-free part of ``render_raytrace_sample``
# without its randomness: at a glass hit the Fresnel split is followed both
# ways (the reflected ray goes on a small stack, the refracted ray continues),
# weighted by the reflectance instead of chosen by a coin, so the result is
# the Monte-Carlo estimate's expectation. Tint applies on exit only, or at
# an opaque surface the ray meets before it exits (``medium``): two baked
# parts that touch overlap by a fraction of a cell (trilinear samples shrink a
# thin channel and grow the solid round it), so a ray in a glass channel meets
# the wall before the channel's own surface and would skip its tint. Total
# internal reflection reflects with full weight, a ray that has used its
# ``max_bounces`` interactions adds the background along its direction, and
# an escaped secondary ray adds it only when the skylight is on. An opaque
# hit is shaded by ``shade_surface`` and ends the path (no diffuse GI). A
# medium (``Material.attenuation_distance``) absorbs along every segment inside
# it (``absorb``) instead; its scattering is left to the path tracer.
# The camera ray's leaves from its pixel's tile list: the leaf boxes the ray crosses; more than
# the cap (or an overflowed tile, -1) falls back to the per-ray BVH walk.
_TILE_BLOCK = """\
        if (tile_base >= 0) {{
            let tc = TL[tile_base];
            if (tc >= 0) {{
                rcnt = 0;
                for (var q = 0; q < tc; q = q + 1) {{
                    let nd = NODES[u32(TL[tile_base + 1 + q])];
                    let sl = slab(nd.lo, nd.hi, ro, inv);
                    if (sl.y >= 0.0 && sl.x <= sl.y && sl.x <= t_max) {{
                        if (rcnt < {cap}) {{ rl[rcnt] = vec4<f32>(f32(nd.b), sl.x, sl.y, 0.0); }}
                        rcnt = rcnt + 1;
                    }}
                }}
                if (rcnt > {cap}) {{ rcnt = -1; }}
            }}
        }}
"""

_MARCH_FN = """
fn march(ro: vec3<f32>, rd: vec3<f32>, tile_base: i32) -> vec2<f32> {{
    var s = rd;
    if (abs(s.x) < 1e-20) {{ s.x = 1e-20; }}
    if (abs(s.y) < 1e-20) {{ s.y = 1e-20; }}
    if (abs(s.z) < 1e-20) {{ s.z = 1e-20; }}
    let inv = vec3<f32>(1.0) / s;
    let t_max = C[18];
    // Per-ray leaf list (see GLASS_CAP): the leaves this ray crosses, so the
    // march slab-tests each box once instead of walking the BVH every step.
    var rl: array<vec4<f32>, {cap}>;
    var rcnt = -1;
    if (GLASS_LISTS) {{
{tile_block}        if (rcnt < 0) {{ rcnt = glass_leaves(ro, inv, t_max, &rl); }}
    }}
    let n_unb = u32(C[21]);
    var t = 0.0;
    var prev = 1.0;         // the last object field sampled, and where
    var prev_t = 0.0;
    var hit_id = -1.0;
    var refining = 0;       // secant samples taken; REFINE_TRIPS: take this one
    var n_march = 0;
    for (var k = 0; k < {steps} + REFINE_TRIPS; k = k + 1) {{
        if (refining == 0 && n_march == {steps}) {{
            // out of steps: a camera ray within half a pixel of a surface takes its next sample
            if (tile_base >= 0 && hit_id >= 0.0 && prev > 0.0 && prev < prev_t / (3.0 * C[17])) {{
                refining = REFINE_TRIPS;
            }} else {{
                break;
            }}
        }}
        var r = vec2<f32>(1e30, -1.0);
        if (rcnt >= 0) {{
            for (var q = 0u; q < n_unb; q = q + 1u) {{
                let o = UNB[q];
                let d = eval_obj(o, ro + rd * t);
                if (d < r.x) {{ r = vec2<f32>(d, f32(o)); }}
            }}
            for (var q = 0; q < rcnt; q = q + 1) {{
                let e = rl[q];
                if (e.z < t) {{ continue; }}
                let bd = max(e.y - t, 0.0);
                if (bd >= r.x) {{ continue; }}
                if (bd > 0.001) {{
                    r = vec2<f32>(bd, -1.0);
                }} else {{
                    let d = eval_obj(u32(e.x), ro + rd * t);
                    if (d < r.x) {{ r = vec2<f32>(d, e.x); }}
                }}
            }}
        }} else {{
            r = scene_field(ro + rd * t, ro, inv, t, 0.001);
        }}
        // |d|: a ray inside glass sees a negative field. A sign change since the last
        // sample means the surface lies between them (a field that overestimates distance,
        // as a mesh's samples or an edited scene grid's, can step over it, and
        // |d| would carry the ray on through the solid): close in on it by secant steps,
        // the last taken as the hit (Scene.render_raytrace_sample, issues #127/#132).
        if (r.y >= 0.0) {{ hit_id = r.y; }}
        if ((r.y >= 0.0 && abs(r.x) < 0.001) || (hit_id >= 0.0 && refining == REFINE_TRIPS)) {{
            return vec2<f32>(t, hit_id);
        }}
        if (r.y >= 0.0 && (refining > 0 || (n_march > 0 && (r.x < 0.0) != (prev < 0.0)))) {{
            var t_next = t;
            if (r.x != prev) {{ t_next = t - r.x * (t - prev_t) / (r.x - prev); }}
            prev = r.x;
            prev_t = t;
            t = t_next;
            refining = refining + 1;
            continue;
        }}
        if (r.y >= 0.0) {{ prev = r.x; prev_t = t; }}
        t = t + max(abs(r.x), 0.001);
        n_march = n_march + 1;
        if (t > t_max) {{ break; }}
    }}
    return vec2<f32>(-1.0, -1.0);
}}
"""

_GLASS_COLOR_FN = """
fn glass_color(obj0: u32, p0: vec3<f32>, rd0: vec3<f32>, n0: vec3<f32>) -> vec3<f32> {{
    let max_b = u32(C[28]);
    let sky_on = env(1u).w > 0.5;
    var total = vec3<f32>(0.0);
    var s_ro: array<vec3<f32>, {stack}>;
    var s_rd: array<vec3<f32>, {stack}>;
    var s_w: array<vec3<f32>, {stack}>;
    var s_d: array<u32, {stack}>;
    var s_m: array<vec3<f32>, {stack}>;
    var s_a: array<vec3<f32>, {stack}>;
    var absorb = vec3<f32>(0.0);
    var sp = 0;
    var have_hit = true;
    var have_ray = false;
    var ro = vec3<f32>(0.0);
    var rd = rd0;
    var wgt = vec3<f32>(1.0);
    var medium = vec3<f32>(1.0);
    var depth = 0u;
    var obj = obj0;
    var p = p0;
    var n = n0;
    for (var guard = 0; guard < 96; guard = guard + 1) {{
        if (!have_hit) {{
            if (!have_ray) {{
                if (sp == 0) {{ break; }}
                sp = sp - 1;
                ro = s_ro[sp]; rd = s_rd[sp]; wgt = s_w[sp]; depth = s_d[sp]; medium = s_m[sp]; absorb = s_a[sp];
            }}
            have_ray = false;
            let r = march(ro, rd, -1);
            if (r.y >= 0.0) {{ wgt = wgt * exp(-absorb * r.x); }}
            if (r.y < 0.0) {{
                if (sky_on) {{ total = total + wgt * background(rd); }}
                continue;
            }}
            p = ro + rd * r.x;
            obj = hit_owner(u32(r.y), p);
            n = hit_normal(u32(r.y), obj, p, -rd);
        }}
        have_hit = false;
        let mt = material(obj, p);
        let m2 = mt.c;
        if (m2.x >= 0.99) {{
            total = total + wgt * medium * shade_surface(obj, p, rd, n);
            continue;
        }}
        let m0 = mt.a;
        total = total + wgt * mt.b.xyz;
        let entering = dot(rd, n) < 0.0;
        var nl = -n;
        var eta = m2.y;
        if (entering) {{ nl = n; eta = 1.0 / m2.y; }}
        let cos_i = abs(dot(rd, nl));
        var r0 = (1.0 - m2.y) / (1.0 + m2.y);
        r0 = r0 * r0;
        let fr = r0 + (1.0 - r0) * pow(max(1.0 - cos_i, 0.0), 5.0);
        let refl = (1.0 - m0.w) * vec3<f32>(fr) + m0.w * fresnel_schlick(cos_i, m0.xyz);
        // refract (zero vector on total internal reflection, as GLSL's refract)
        let k = 1.0 - eta * eta * (1.0 - dot(rd, nl) * dot(rd, nl));
        var rd_refr = vec3<f32>(0.0);
        if (k >= 0.0) {{ rd_refr = eta * rd - (eta * dot(rd, nl) + sqrt(k)) * nl; }}
        let rd_refl = rd - 2.0 * dot(nl, rd) * nl;
        let last = depth + 1u >= max_b;
        var w_refl = wgt * refl;
        if (dot(rd_refr, rd_refr) < 0.01) {{ w_refl = wgt; }}
        // reflected branch
        if (max(w_refl.x, max(w_refl.y, w_refl.z)) > 1e-4) {{
            if (last) {{
                total = total + w_refl * background(rd_refl);
            }} else if (sp < {stack}) {{
                s_ro[sp] = p + nl * {bias}; s_rd[sp] = rd_refl; s_w[sp] = w_refl; s_d[sp] = depth + 1u; s_m[sp] = medium; s_a[sp] = absorb;
                sp = sp + 1;
            }}
        }}
        if (dot(rd_refr, rd_refr) < 0.01) {{ continue; }}
        // refracted branch (tinted on exit only)
        var w_t = wgt * (vec3<f32>(1.0) - refl);
        var m_t = vec3<f32>(1.0);
        var a_t = vec3<f32>(0.0);
        let vol = MAT[MAT_ROWS * obj + 4u];    // (scatter, attenuation distance, g, 0)
        if (vol.x > 0.0 || vol.y > 0.0) {{
            if (entering && vol.y > 0.0) {{ a_t = -log(max(m0.xyz, vec3<f32>(1e-4))) / vol.y; }}
        }} else {{
            if (!entering) {{ w_t = w_t * m0.xyz; }}
            if (entering) {{ m_t = m0.xyz; }}
        }}
        if (max(w_t.x, max(w_t.y, w_t.z)) <= 1e-4) {{ continue; }}
        if (last) {{
            // into an absorbing medium the backdrop would skip the glass still to cross
            if (a_t.x + a_t.y + a_t.z <= 0.0) {{ total = total + w_t * background(rd_refr); }}
            continue;
        }}
        ro = p - nl * {bias};
        rd = rd_refr;
        wgt = w_t;
        medium = m_t;
        absorb = a_t;
        depth = depth + 1u;
        have_ray = true;
    }}
    return total;
}}
"""

# A path-traced sample per pixel, accumulated into OUT (rgb sum, sample count),
# mirroring ``Scene.render_raytrace_sample``: sub-pixel jitter, cosine-weighted
# diffuse scatter (global illumination), metal scatter by linear roughness,
# Fresnel-split glass chosen by a coin, Russian roulette from the second
# bounce, direct light and ambient at every opaque hit (``shade_surface``), a
# scattered ray that escapes adds the background only when the skylight is on,
# and a path that runs out of bounces adds the background along its last ray.
# C[30] is the sample index and C[31] the seed; each pixel's stream is its own.
_PATH_BINDINGS = """\
@group(0) @binding(8) var<storage, read_write> M2: array<vec4<f32>>;
@group(0) @binding(9) var<storage, read> TL: array<i32>;   // CONV flags, then the tile lists (offset C[35])
"""

# The printability tints (``Scene.apply_overhang_overlay``, ``apply_feature_overlay``) of
# the camera ray's hit, premultiplied (rgb * a, a), for the display to blend over the
# tone-mapped colour: OVL per pixel, written with the pixel's first sample. FEAT: a skip
# flag per object, then the feature mask (C[156] on). Colours: OVERHANG_* in scene_renderer.
_PRINT_BINDINGS = """\
@group(0) @binding(13) var<storage, read_write> OVL: array<vec4<f32>>;
@group(0) @binding(14) var<storage, read> FEAT: array<f32>;
"""

# The denoiser's guides (``PathSession(aov=True)``): per pixel two vec4, summed over its
# samples like ACC: the albedo of the camera ray's first surface (rgb, count), then its
# normal (xyz, 0). Glass and other specular surfaces count as albedo 1 (Open Image
# Denoise's convention); a miss reads the backdrop's colour, clamped to 1, and no normal.
_AOV_STORE = ("AUX[2u * idx] = AUX[2u * idx] + vec4<f32>(alb0, 1.0);\n"
              "        AUX[2u * idx + 1u] = AUX[2u * idx + 1u] + vec4<f32>(nrm0, {cov});")
_AOV_BINDINGS = """\
@group(0) @binding(15) var<storage, read_write> AUX: array<vec4<f32>>;
"""

_PRINT_FN = """
fn print_tint(obj: u32, p: vec3<f32>, n: vec3<f32>) -> vec4<f32> {
    if (FEAT[obj] > 0.5) { return vec4<f32>(0.0); }
    var acc = vec4<f32>(0.0);
    if (C[136] > 0.5) {
        let ok = vec3<f32>(0.10, 0.90, 0.25);
        let near = vec3<f32>(1.00, 0.80, 0.05);
        let over = vec3<f32>(0.95, 0.10, 0.10);
        let bd = vec3<f32>(C[137], C[138], C[139]);
        let st = C[140];
        let d = dot(n, bd);
        var col = ok;
        var wgt = 0.25;
        if (d < -st) {
            col = mix(near, over, clamp((-d - st) / max(1.0 - st, 1e-4), 0.0, 1.0));
            wgt = 1.0;
        } else if (d < 0.0) {
            col = mix(ok, near, -d / max(st, 1e-4) * 0.6);
            wgt = 0.5;
        }
        if (d < 0.0 && dot(p, bd) - C[142] <= C[143]) { col = ok; wgt = 0.25; }   // on the plate
        let a = C[141] * wgt;
        acc = vec4<f32>(col * a, a);
    }
    if (C[144] > 0.5) {
        let dims = vec3<i32>(i32(C[145]), i32(C[146]), i32(C[147]));
        let q = (p - vec3<f32>(C[148], C[149], C[150])) / vec3<f32>(C[152], C[153], C[154]);
        let c = vec3<i32>(floor(q));
        var thin = false;
        var gap = false;
        // the surface sits on a voxel face: look one voxel round
        for (var di = -1; di <= 1; di = di + 1) {
            for (var dj = -1; dj <= 1; dj = dj + 1) {
                for (var dk = -1; dk <= 1; dk = dk + 1) {
                    let v = c + vec3<i32>(di, dj, dk);
                    if (any(v < vec3<i32>(0)) || any(v >= dims)) { continue; }
                    let m = FEAT[u32(C[156]) + (u32(v.x) * u32(dims.y) + u32(v.y)) * u32(dims.z) + u32(v.z)];
                    if (m > 0.5 && m < 1.5) { thin = true; } else if (m > 1.5) { gap = true; }
                }
            }
        }
        if (thin || gap) {
            var col = vec3<f32>(0.05, 0.80, 0.95);
            if (thin) { col = vec3<f32>(0.95, 0.10, 0.80); }
            let a = C[155];
            acc = vec4<f32>(acc.xyz * (1.0 - a) + col * a, 1.0 - (1.0 - acc.w) * (1.0 - a));
        }
    }
    return acc;
}
"""
_PRINT_STUB = "fn print_tint(obj: u32, p: vec3<f32>, n: vec3<f32>) -> vec4<f32> { return vec4<f32>(0.0); }\n"

# A transparent background (``emit_scene(alpha=True)``, PathSession(alpha=True)): compiled
# in only for it, so the default path kernel is unchanged. C[160] turns it on, C[161..163]
# are the shadow catcher (on, floor height, strength).
_ALPHA_FN = """
// The shadow catcher (C[161] on): where the camera ray ``rd`` from ``ro`` meets the
// invisible floor y = C[162], the share of the light the floor would get that the scene
// blocks, times C[163]. Each light is weighed by the luminance it brings to an upward
// face and tested with one shadow ray; the sky by its luminance straight up, tested with
// one cosine-distributed ray. 0 where the ray doesn't reach the floor.
fn catcher_alpha(ro: vec3<f32>, rd: vec3<f32>) -> f32 {
    if (C[161] < 0.5 || rd.y > -1e-6) { return 0.0; }
    let t = (C[162] - ro.y) / rd.y;
    if (t <= 0.0) { return 0.0; }
    let p = ro + rd * t;
    let n = vec3<f32>(0.0, 1.0, 0.0);
    let q = p + n * SHADOW_BIAS;
    let lum = vec3<f32>(0.2126, 0.7152, 0.0722);
    var total = 0.0;
    var seen = 0.0;
    let n_lights = u32(env(3u).x);
    for (var l = 0u; l < n_lights; l = l + 1u) {
        let lp = env(5u + 3u * l);
        var radiance = env(6u + 3u * l).xyz;
        var l_dir = vec3<f32>(0.0, 1.0, 0.0);
        var reach = C[18];
        if (lp.w > 0.5) {
            l_dir = normalize(lp.xyz);
        } else {
            l_dir = normalize(lp.xyz - p);
            radiance = radiance / max(dot(lp.xyz - p, lp.xyz - p), 0.0001);
            reach = length(lp.xyz - p);
        }
        let w = dot(radiance, lum) * max(l_dir.y, 0.0);
        if (w > 0.0) {
            total = total + w;
            seen = seen + w * shadow(q, l_dir, reach);
        }
    }
    let bg0 = env(0u);
    var sky = ambient_env(n, bg0.xyz, env(1u).xyz, bg0.w) * env(4u).x;
    if (SKY_MAP && env(3u).y > 0.5) { sky = sample_hdri(n) * env(3u).z; }
    if (env(1u).w > 0.5) { sky = sky + env(2u).xyz; }
    let ws = dot(sky, lum);
    if (ws > 0.0) {
        total = total + ws;
        seen = seen + ws * shadow(q, cosine_hemisphere(n), C[18]);
    }
    if (total <= 0.0) { return 0.0; }
    return clamp(C[163] * (1.0 - seen / total), 0.0, 1.0);
}
"""
_ALPHA_DECL = """    // the camera ray's coverage, for a transparent background (C[160]): 1 on the scene,
    // the shadow catcher's alpha on the floor, 0 elsewhere (summed in AUX with the guides)
    var cov0 = 1.0;
    let clear_bg = C[160] > 0.5;
"""
_ALPHA_MISS = """            if (clear_bg && bounce == 0u) {
                // a transparent background: the miss adds no colour; the floor's shadow is alpha
                cov0 = catcher_alpha(ro, rd);
                terminated = true;
                break;
            }
"""

_PATH_MAIN = """
var<private> rng: u32;

fn pcg(v: u32) -> u32 {{
    let s = v * 747796405u + 2891336453u;
    let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}}

fn rand() -> f32 {{
    rng = pcg(rng);
    return f32(rng >> 8u) * (1.0 / 16777216.0);
}}

fn cosine_hemisphere(n: vec3<f32>) -> vec3<f32> {{
    let r1 = rand();
    let r2 = rand();
    let st = sqrt(r1);
    let ct = sqrt(max(1.0 - r1, 0.0));
    let phi = 6.28318531 * r2;
    var up = vec3<f32>(0.0, 1.0, 0.0);
    if (abs(n.y) > 0.99) {{ up = vec3<f32>(1.0, 0.0, 0.0); }}
    let tg = normalize(cross(n, up));
    let bt = cross(n, tg);
    return normalize(st * cos(phi) * tg + st * sin(phi) * bt + ct * n);
}}

// A direction scattered from ``d`` by the Henyey-Greenstein phase function of g
// (g > 0 forward): cos theta by inverting its CDF, phi uniform.
fn sample_hg(d: vec3<f32>, g: f32) -> vec3<f32> {{
    let u1 = rand();
    let u2 = rand();
    var ct = 1.0 - 2.0 * u1;
    if (abs(g) > 1e-3) {{
        let s = (1.0 - g * g) / (1.0 - g + 2.0 * g * u1);
        ct = clamp((1.0 + g * g - s * s) / (2.0 * g), -1.0, 1.0);
    }}
    let st = sqrt(max(1.0 - ct * ct, 0.0));
    let phi = 6.28318530718 * u2;
    var a = vec3<f32>(1.0, 0.0, 0.0);
    if (abs(d.x) > 0.9) {{ a = vec3<f32>(0.0, 1.0, 0.0); }}
    let tg = normalize(cross(d, a));
    let bt = cross(d, tg);
    return normalize(st * cos(phi) * tg + st * sin(phi) * bt + ct * d);
}}

fn phase_hg(cos_t: f32, g: f32) -> f32 {{
    let d = 1.0 + g * g - 2.0 * g * cos_t;
    return (1.0 - g * g) / (12.5663706144 * d * sqrt(max(d, 1e-6)));
}}

// The lights' direct contribution at a scattering point p inside the glass
// object obj, for a ray going along d: the way out of obj toward each light (its
// own field), extinction exp(-sig_t t) along it, the Fresnel transmission at
// normal incidence and the scene's shadow beyond; times the phase function. The
// light is not bent at the surface (it reaches the point along a straight line).
fn medium_direct(obj: u32, p: vec3<f32>, d: vec3<f32>, g: f32, sig_t: vec3<f32>, ior: f32) -> vec3<f32> {{
    var sum = vec3<f32>(0.0);
    var r0 = (1.0 - ior) / (1.0 + ior);
    r0 = r0 * r0;
    let n_lights = u32(env(3u).x);
    for (var l = 0u; l < n_lights; l = l + 1u) {{
        let lp = env(5u + 3u * l);
        var radiance = env(6u + 3u * l).xyz;
        var l_dir = vec3<f32>(0.0, 0.0, 1.0);
        var reach = C[18];
        if (lp.w > 0.5) {{
            l_dir = normalize(lp.xyz);
        }} else {{
            l_dir = normalize(lp.xyz - p);
            reach = length(lp.xyz - p);
            radiance = radiance / max(dot(lp.xyz - p, lp.xyz - p), 0.0001);
        }}
        var t = 0.0;
        for (var k = 0; k < 96; k = k + 1) {{
            let dd = eval_obj(obj, p + l_dir * t);
            if (dd >= 0.0 || t > reach) {{ break; }}
            t = t + max(-dd, 0.01);
        }}
        let lit = shadow(p + l_dir * (t + SHADOW_BIAS), l_dir, max(reach - t, 0.0));
        sum = sum + radiance * lit * (1.0 - r0) * exp(-sig_t * t) * phase_hg(dot(d, l_dir), g);
    }}
    return sum;
}}

// Emissive objects as lights (``WgslScene._emitter_rows``): env(4).z emitters from
// env row env(4).w, each (box lo, object), (box hi, probability). A diffuse hit aims
// one ray at a point picked uniformly in a picked emitter's bounding box; it and
// the BSDF's own ray are weighted by the power heuristic, so the emitter's light
// is counted once. The density of a direction is the box's volume along it:
// the integral of t^2 / V over the chord [t0, t1], (t1^3 - t0^3) / (3 V).

// The solid-angle density of direction d from p toward emitter rows r, r + 1, the
// pick included (0 if d misses the box).
fn emitter_pdf(r: u32, p: vec3<f32>, d: vec3<f32>) -> f32 {{
    let lo = env(r).xyz;
    let hi = env(r + 1u).xyz;
    var s = d;
    if (abs(s.x) < 1e-20) {{ s.x = 1e-20; }}
    if (abs(s.y) < 1e-20) {{ s.y = 1e-20; }}
    if (abs(s.z) < 1e-20) {{ s.z = 1e-20; }}
    let ta = (lo - p) / s;
    let tb = (hi - p) / s;
    let tn = min(ta, tb);
    let tf = max(ta, tb);
    let t0 = max(max(tn.x, max(tn.y, tn.z)), 0.0);
    let t1 = min(tf.x, min(tf.y, tf.z));
    if (t1 <= t0) {{ return 0.0; }}
    let e = hi - lo;
    let vol = max(e.x * e.y * e.z, 1e-30);
    return env(r + 1u).w * (t1 - t0) * (t1 * t1 + t1 * t0 + t0 * t0) / (3.0 * vol);
}}

// The power heuristic's weight of a strategy of density a against one of density b.
fn power_mis(a: f32, b: f32) -> f32 {{ return a * a / max(a * a + b * b, 1e-30); }}

// The light emitters send a diffuse surface at p (normal n, albedo) along one
// sampled direction, MIS-weighted against the cosine-weighted BSDF ray, which
// leaves with probability keep (the rest goes to the coat's own ray).
fn emitter_direct(p: vec3<f32>, n: vec3<f32>, albedo: vec3<f32>, keep: f32) -> vec3<f32> {{
    let count = u32(env(4u).z);
    let first = u32(env(4u).w);
    let u = rand();
    var r = first + 2u * (count - 1u);
    var acc = 0.0;
    for (var k = 0u; k < count; k = k + 1u) {{
        acc = acc + env(first + 2u * k + 1u).w;
        if (u < acc) {{ r = first + 2u * k; break; }}
    }}
    let lo = env(r).xyz;
    let hi = env(r + 1u).xyz;
    let aim = lo + (hi - lo) * vec3<f32>(rand(), rand(), rand());
    let to_t = aim - p;
    if (dot(to_t, to_t) < 1e-12) {{ return vec3<f32>(0.0); }}
    let dir = normalize(to_t);
    let cos_n = dot(n, dir);
    if (cos_n <= 0.0) {{ return vec3<f32>(0.0); }}
    let o0 = p + n * {bias};
    let hit = march(o0, dir, -1);
    if (hit.y < 0.0) {{ return vec3<f32>(0.0); }}
    let q = o0 + dir * hit.x;
    let o = hit_owner(u32(hit.y), q);
    if (o != u32(env(r).w)) {{ return vec3<f32>(0.0); }}
    let pl = emitter_pdf(r, p, dir);
    if (pl <= 0.0) {{ return vec3<f32>(0.0); }}
    let pb = keep * cos_n / 3.14159265359;
    return material(o, q).b.xyz * albedo * (keep / 3.14159265359) * cos_n / pl * power_mis(pl, pb);
}}

@compute @workgroup_size({wg})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let idx = gid.x;
    let w = u32(C[16]);
    let h = u32(C[17]);
    if (idx >= w * h) {{ return; }}
    let i = idx / h;
    let j = idx % h;
    // C[32] stride (a coarse pass renders every stride-th pixel each way); C[33] > 0 skips
    // the tiles CONV marks converged (full resolution only); C[25] tiles across.
    let stride = max(u32(C[32]), 1u);
    if (stride > 1u && ((i % stride) != 0u || (j % stride) != 0u)) {{ return; }}
    if (stride == 1u && C[33] > 0.5 && TL[(j / {ts}u) * u32(C[25]) + i / {ts}u] == 1) {{ return; }}
    rng = pcg(idx + pcg(u32(C[30]) * 9781u + u32(C[31]) * 6271u + 1u));
    let jx = (rand() - 0.5) / C[17];
    let jy = (rand() - 0.5) / C[17];
    let cam = vec3<f32>(C[0], C[1], C[2]);
    let right = vec3<f32>(C[4], C[5], C[6]);
    let up = vec3<f32>(C[8], C[9], C[10]);
    let fwd = vec3<f32>(C[12], C[13], C[14]);
    let u = (f32(i) - 0.5 * C[16]) / C[17] + jx;
    let v = (f32(j) - 0.5 * C[17]) / C[17] + jy;
    var rd = normalize(u * right + v * up + 1.5 * fwd);
    let rd0 = rd;
    var t0 = 1e30;
    var owner0 = -1.0;
    var tint0 = vec4<f32>(0.0);
    var alb0 = vec3<f32>(0.0);
    var nrm0 = vec3<f32>(0.0);
{alpha_decl}    var ro = cam;
    let max_b = u32(C[28]);
    let sky_on = env(1u).w > 0.5;
    var color = vec3<f32>(0.0);
    var thr = vec3<f32>(1.0);
    var medium = vec3<f32>(1.0);    // the tint of the glass the ray is in (see _GLASS_COLOR_FN)
    // a glass medium the ray is in (MAT row 4): absorption per mm, scattering per mm, g
    var med_a = vec3<f32>(0.0);
    var med_s = 0.0;
    var med_g = 0.0;
    var med_obj = 0u;
    var med_ior = 1.5;
    var terminated = false;
    var see_bg = true;    // still the camera's ray or only refracted: it sees the backdrop, not the lighting
    // the last bounce, if it was a diffuse one: where it left and the density of its direction,
    // to weigh an emitter it hits against the light sample taken there (0: no weight)
    var prev_p = vec3<f32>(0.0);
    var prev_pdf = 0.0;
    let n_emit = u32(env(4u).z);
    // bounce counts surface events (up to C[28]); scattering inside a medium has its own
    // budget, C[159] events, so a cloudy object doesn't use up the surface bounces
    var bounce = 0u;
    var n_scat = 0u;
    let max_s = u32(C[159]);
    for (var it = 0u; bounce < max_b && it <= max_b + max_s; it = it + 1u) {{
        // the camera ray reads its pixel's tile list (see the tile kernel); later rays walk the BVH
        var tile_base = -1;
        if (bounce == 0u) {{ tile_base = i32(u32(C[35]) + ((j / {ts}u) * u32(C[25]) + i / {ts}u) * (1u + {tile_cap}u)); }}
        let r = march(ro, rd, tile_base);
        // inside a medium: a free flight shorter than the way to the next surface
        // scatters there (Henyey-Greenstein); the path to wherever the ray goes
        // next is absorbed (Beer-Lambert)
        if (med_s > 0.0 || med_a.x + med_a.y + med_a.z > 0.0) {{
            let seg = select(1e30, r.x, r.y >= 0.0);
            var fly = 1e30;
            if (med_s > 0.0) {{ fly = -log(max(rand(), 1e-7)) / med_s; }}
            if (fly < seg) {{
                // past the scattering budget the path ends where it would scatter (the
                // light it would carry on is dropped, as a path past max_bounces is)
                if (n_scat >= max_s) {{ terminated = true; break; }}
                n_scat = n_scat + 1u;
                thr = thr * exp(-med_a * fly);
                ro = ro + rd * fly;
                color = color + thr * medium_direct(med_obj, ro, rd, med_g, med_a + vec3<f32>(med_s), med_ior);
                rd = sample_hg(rd, med_g);
                see_bg = false;
                prev_pdf = 0.0;
                if (bounce >= 1u) {{
                    let rr_m = max(max(thr.x, max(thr.y, thr.z)), 0.05);
                    if (rand() > rr_m) {{ terminated = true; break; }}
                    thr = thr / rr_m;
                }}
                continue;
            }}
            if (r.y >= 0.0) {{ thr = thr * exp(-med_a * seg); }}
        }}
        if (r.y < 0.0) {{
{alpha_miss}            if (AOV && bounce == 0u) {{ alb0 = min(background(rd), vec3<f32>(1.0)); }}
            if (see_bg && (bounce == 0u || sky_on)) {{ color = color + thr * background(rd); }}
            else if (!see_bg && sky_on) {{ color = color + thr * light_background(rd); }}
            terminated = true;
            break;
        }}
        let p = ro + rd * r.x;
        let obj = hit_owner(u32(r.y), p);
        if (bounce == 0u) {{ t0 = r.x; owner0 = f32(obj); }}
        let n = hit_normal(u32(r.y), obj, p, -rd);
        if (PRINT && bounce == 0u) {{ tint0 = print_tint(obj, p, n); }}
        let mt = material(obj, p);
        let m0 = mt.a;
        let m1 = mt.b;
        let m2 = mt.c;
        if (AOV && bounce == 0u) {{
            nrm0 = n;
            alb0 = select(vec3<f32>(1.0), clamp(m0.xyz, vec3<f32>(0.0), vec3<f32>(1.0)), m2.x >= 0.99);
        }}
        if (m2.x >= 0.99) {{
            thr = thr * medium;
            medium = vec3<f32>(1.0);
            // an opaque object inside the medium (a core in cloudy glass): the path stays in
            // it after the bounce; one outside it ends it (a ray that lost its exit)
            if ((med_s > 0.0 || med_a.x + med_a.y + med_a.z > 0.0) && eval_obj(med_obj, p) >= 0.0) {{
                med_a = vec3<f32>(0.0);
                med_s = 0.0;
            }}
            var shade = shade_surface(obj, p, rd, n);
            // an emitter reached by a diffuse bounce keeps the share the light sample didn't take
            let em_row = MAT[MAT_ROWS * obj + 4u].w;
            if (prev_pdf > 0.0 && em_row > 0.5) {{
                let pl = emitter_pdf(u32(env(4u).w) + 2u * (u32(em_row) - 1u), prev_p, rd);
                shade = shade - m1.xyz * power_mis(pl, prev_pdf);
            }}
            color = color + thr * shade;
            // the low-resolution look (C[158]): direct light and ambient only, no bounce
            if (C[158] > 0.5) {{ terminated = true; break; }}
        }} else {{
            color = color + thr * m1.xyz;
        }}
        prev_pdf = 0.0;
        var rr_scale = 1.0;
        if (bounce >= 1u) {{
            let rr_p = max(max(thr.x, max(thr.y, thr.z)), 0.05);
            if (rand() > rr_p) {{ terminated = true; break; }}
            rr_scale = 1.0 / rr_p;
        }}
        if (m2.x < 0.99) {{
            let entering = dot(rd, n) < 0.0;
            var nl = -n;
            var eta = m2.y;
            if (entering) {{ nl = n; eta = 1.0 / m2.y; }}
            let cos_i = abs(dot(rd, nl));
            var r0 = (1.0 - m2.y) / (1.0 + m2.y);
            r0 = r0 * r0;
            let fr = r0 + (1.0 - r0) * pow(max(1.0 - cos_i, 0.0), 5.0);
            let k = 1.0 - eta * eta * (1.0 - dot(rd, nl) * dot(rd, nl));
            var rd_refr = vec3<f32>(0.0);
            if (k >= 0.0) {{ rd_refr = eta * rd - (eta * dot(rd, nl) + sqrt(k)) * nl; }}
            let refl = (1.0 - m0.w) * vec3<f32>(fr) + m0.w * fresnel_schlick(cos_i, m0.xyz);
            let refl_p = max(refl.x, max(refl.y, refl.z));
            let u_refl = rand();
            if (dot(rd_refr, rd_refr) < 0.01) {{
                rd = rd - 2.0 * dot(nl, rd) * nl;
                ro = p + nl * {bias};
                see_bg = false;
            }} else if (u_refl < refl_p) {{
                rd = rd - 2.0 * dot(nl, rd) * nl;
                ro = p + nl * {bias};
                thr = thr * refl / max(refl_p, 1e-6);
                see_bg = false;
            }} else {{
                thr = thr * (vec3<f32>(1.0) - refl) / max(1.0 - refl_p, 1e-6);
                rd = rd_refr;
                ro = p - nl * {bias};
                let vol = MAT[MAT_ROWS * obj + 4u];    // (scatter, attenuation distance, g, 0)
                if (vol.x > 0.0 || vol.y > 0.0) {{
                    // a medium: absorbed along the way (or not at all, with no
                    // attenuation distance) instead of tinted once on the way out
                    if (entering) {{
                        med_s = vol.x;
                        med_g = vol.z;
                        med_obj = obj;
                        med_ior = m2.y;
                        med_a = vec3<f32>(0.0);
                        if (vol.y > 0.0) {{ med_a = -log(max(m0.xyz, vec3<f32>(1e-4))) / vol.y; }}
                    }} else {{
                        med_a = vec3<f32>(0.0);
                        med_s = 0.0;
                    }}
                    medium = vec3<f32>(1.0);
                }} else if (entering) {{ medium = m0.xyz; }} else {{ thr = thr * m0.xyz; medium = vec3<f32>(1.0); }}
            }}
        }} else if (m0.w > 0.5) {{
            let cos_i = max(dot(n, -rd), 0.0);
            let f = fresnel_schlick(cos_i, m0.xyz);
            let rd_r = rd - 2.0 * dot(n, rd) * n;
            let a = m1.w;
            rd = normalize((1.0 - a) * rd_r + a * cosine_hemisphere(n));
            ro = p + n * {bias};
            thr = thr * f;
            see_bg = false;
        }} else {{
            // diffuse, under an optional clearcoat that reflects with probability
            // coat * Fresnel (F0 0.04), so neither branch is reweighted; with no coat no
            // random number is drawn
            see_bg = false;
            var coat_p = 0.0;
            if (m2.z > 0.0) {{
                let cos_c = max(dot(n, -rd), 0.0);
                coat_p = m2.z * (0.04 + 0.96 * pow(max(1.0 - cos_c, 0.0), 5.0));
            }}
            // the emitters' light on the diffuse lobe (the coat's glossy lobe is left to its own ray)
            if (n_emit > 0u && m0.x + m0.y + m0.z > 0.0) {{
                color = color + thr * rr_scale * emitter_direct(p, n, m0.xyz, 1.0 - coat_p);
            }}
            var coat_hit = false;
            if (m2.z > 0.0) {{ coat_hit = rand() < coat_p; }}
            if (coat_hit) {{
                rd = normalize((1.0 - m2.w) * (rd - 2.0 * dot(n, rd) * n) + m2.w * cosine_hemisphere(n));
            }} else {{
                rd = cosine_hemisphere(n);
                thr = thr * m0.xyz;
                prev_p = p;
                prev_pdf = (1.0 - coat_p) * max(dot(n, rd), 0.0) / 3.14159265359;
            }}
            ro = p + n * {bias};
        }}
        thr = thr * rr_scale;
        bounce = bounce + 1u;
    }}
    // a path that ran out of bounces still inside a medium hasn't escaped: it adds nothing
    // (adding the backdrop would skip the glass still to cross)
    let in_medium = med_s > 0.0 || med_a.x + med_a.y + med_a.z > 0.0;
    if (!terminated && !in_medium) {{ color = color + thr * select(light_background(rd), background(rd), see_bg); }}
    if (OVERLAYS && C[70] > 0.5) {{
        color = overlay(cam, rd0, t0, color);
        // the denoiser keeps what its albedo guide shows: draw the overlay there too
        if (AOV) {{ alb0 = clamp(overlay(cam, rd0, t0, alb0), vec3<f32>(0.0), vec3<f32>(1.0)); }}
    }}
    if (color.x == color.x && color.y == color.y && color.z == color.z) {{
        // Welford: M2 = sum (x - mean_prev)(x - mean_new), so variance = M2 / (n - 1).
        // M2.w: the first sample's camera-ray object + 1 (0: none), for the pick tint.
        let old = OUT[idx];
        let sum = old.xyz + color;
        OUT[idx] = vec4<f32>(sum, old.w + 1.0);
        {aov_store}
        if (old.w > 0.0) {{
            let mean_old = old.xyz / old.w;
            let mean_new = sum / (old.w + 1.0);
            M2[idx] = M2[idx] + vec4<f32>((color - mean_old) * (color - mean_new), 0.0);
        }} else {{
            M2[idx] = vec4<f32>(0.0, 0.0, 0.0, owner0 + 1.0);
            {print_store}
        }}
    }}
}}
"""


# Display and convergence for the progressive path tracer. ACC holds (rgb sum,
# count) per pixel, as the path kernel leaves it; pixel idx = i * h + j.
_PROG_HEAD = """
@group(0) @binding(4) var<storage, read> C: array<f32>;
@group(0) @binding(5) var<storage, read> ACC: array<vec4<f32>>;
"""

# Mean, ACES, gamma 2.2: ``_rt_tonemap``; with C[32] = stride > 1 each pixel reads the nearest
# stride-aligned source, ``_rt_fill_blocks``.
_TONEMAP_MAIN = """
@group(0) @binding(6) var<storage, read_write> DISP: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> PREV: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read> M2: array<vec4<f32>>;   // .w: the camera ray's object + 1

fn aces(x: vec3<f32>) -> vec3<f32> {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3<f32>(0.0), vec3<f32>(1.0));
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let w = u32(C[16]);
    let h = u32(C[17]);
    if (idx >= w * h) { return; }
    let stride = max(u32(C[32]), 1u);
    // a pixel shows its own samples; one a coarse pass has not reached yet shows the nearest
    // stride-aligned pixel's (so the picture never drops below what has been sampled)
    var a = ACC[idx];
    var src = idx;
    if (stride > 1u && a.w <= 0.0) {
        let si = min((idx / h / stride) * stride, w - 1u);
        let sj = min(((idx % h) / stride) * stride, h - 1u);
        src = si * h + sj;
        a = ACC[src];
    }
    var col = vec3<f32>(0.0);
    if (a.w > 0.0) { col = a.xyz / a.w; }
    var shown = pow(max(aces(col * select(1.0, C[157], C[157] > 0.0)), vec3<f32>(0.0)), vec3<f32>(1.0 / 2.2));
    // C[36] > 0: the camera just stopped; fade from the last moving frame (PREV) to the
    // accumulation as the pixel's samples build up (full weight at 8)
    if (C[36] > 0.5) { shown = mix(PREV[idx].xyz, shown, clamp(a.w / 8.0, 0.0, 1.0)); }
    // PRINT_BLEND
    // the picked object's tint (Scene._apply_highlight_overlay)
    if (C[62] >= 0.0 && a.w > 0.0 && M2[src].w == C[62] + 1.0) {
        shown = shown * 0.5 + vec3<f32>(1.0, 0.82, 0.22) * 0.5;
    }
    DISP[idx] = vec4<f32>(shown, 1.0);
}
"""

# One thread per tile: converged once every pixel has more than 8 samples and the
# noisiest one's per-channel variance M2/(n-1) is under C[34] (``_rt_mark_converged``).
_CONVERGE_MAIN = """
@group(0) @binding(8) var<storage, read> M2: array<vec4<f32>>;
@group(0) @binding(9) var<storage, read_write> CONV: array<i32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tile = gid.x;
    let w = u32(C[16]);
    let h = u32(C[17]);
    let nx = u32(C[25]);
    let ny = (h + {ts}u - 1u) / {ts}u;
    if (tile >= nx * ny) { return; }
    if (CONV[tile] == 1) { return; }
    let i0 = (tile % nx) * {ts}u;
    let j0 = (tile / nx) * {ts}u;
    var worst = 0.0;
    var settled = true;
    for (var di = 0u; di < {ts}u; di = di + 1u) {
        for (var dj = 0u; dj < {ts}u; dj = dj + 1u) {
            let i = i0 + di;
            let j = j0 + dj;
            if (i < w && j < h) {
                let a = ACC[i * h + j];
                if (a.w <= 8.0) {
                    settled = false;
                } else {
                    let v = M2[i * h + j].xyz / (a.w - 1.0);
                    worst = max(worst, max(v.x, max(v.y, v.z)));
                }
            }
        }
    }
    if (settled && worst < C[34]) { CONV[tile] = 1; }
}
"""


def emit_progressive(kind: str, printing: bool = False) -> str:
    """The module for ``kind``: 'tonemap' or 'converge'; ``printing`` blends the
    printability tints (OVL, binding 10) into the display."""
    if kind == "tonemap":
        if not printing:
            return _PROG_HEAD + _TONEMAP_MAIN
        # the printability tints (premultiplied), blended after tone mapping
        blend = "    if (a.w > 0.0) { let o = OVL[src]; shown = shown * (1.0 - o.w) + o.xyz; }\n"
        return (_PROG_HEAD + "@group(0) @binding(10) var<storage, read> OVL: array<vec4<f32>>;\n"
                + _TONEMAP_MAIN.replace("    // PRINT_BLEND\n", blend))
    return _PROG_HEAD + _CONVERGE_MAIN.replace("{ts}", str(TILE_SIZE))


def emit_scene(layout: SceneLayout, kind: str, ray_aware: bool = True, workgroup: int = 64,
               lists: bool = False, shadows: bool = False, glass: bool = False,
               glass_lists: bool = True, relaxed: bool = False, cuts: bool = False,
               overlays: bool = False, hdri: bool = False, paint: bool = False,
               paint_tex: bool = False, printing: bool = False, aov: bool = False,
               alpha: bool = False) -> str:
    """The module for ``kind``: 'eval', 'trace', 'shade', or 'tiles' (the
    per-tile leaf lists a 'trace' built with ``lists=True`` reads). Helpers,
    every group's functions, the field, and the kernel. ``cuts`` and
    ``overlays`` compile in the editor's cuts and overlay pass (``editor_flags``):
    without them a kernel ignores C[40 ...] but the pick. ``hdri`` binds an
    HDRI (binding 11) for the shading kernels' sky and ambient. ``paint``
    compiles in the materials' paints, ``paint_tex`` their textures (binding 12).
    ``printing`` (path only) compiles in the printability tints (bindings 13, 14); ``aov``
    (path only) the denoiser's albedo and normal guides (binding 15)."""
    parts = [wgsl_emit.PRELUDE]
    cases = raw_cases = ""
    for g in layout.groups:
        if kind != "tiles":
            parts.append(wgsl_emit.emit_nodes(g.tree, g.prefix, layout.grid_offsets))
            parts.append(_group_fn(g))
        cases += f"        case {g.index}u: {{ return {g.prefix}_field(p, o.y); }}\n"
        raw_cases += f"        case {g.index}u: {{ return {g.prefix}_sdf(p, o.y); }}\n"
    gridded = layout.grid is not None and kind != "tiles"
    parts.append(_EDIT_FN)
    if gridded:
        grid_case = f"        case {layout.grid_group}u: {{ return scene_grid_obj(p, o.y); }}\n"
        cases += grid_case
        raw_cases += grid_case
        parts += [SCENE_GRID_FN, _GRID_OBJ_FN.format(grid_obj=layout.grid_obj)]
    has_in = kind in ("eval", "shade")
    pathing = kind == "path"
    inp = "@group(0) @binding(5) var<storage, read> IN: array<vec4<f32>>;\n" if has_in else ""
    out = _OUT_BINDING if kind != "tiles" else ""
    tiles = _TILES_WRITE if kind == "tiles" else (_TILES_READ if kind == "trace" else "")
    printing = printing and pathing
    if pathing:
        tiles = _PATH_BINDINGS + (_PRINT_BINDINGS if printing else "") + (_AOV_BINDINGS if aov else "")
    head = _BINDINGS.format(inp=inp, out=out, tiles=tiles,
                            shade_bindings=_SHADE_BINDINGS if kind in ("shade", "path") else "")
    shadowing = (shadows and kind == "shade") or pathing
    glassy = (glass and kind == "shade") or pathing
    relax = relaxed and kind == "trace"
    # Relaxed steps need isotropic bounds: no ray-aware culling in the BVH walk.
    ra_on = (((ray_aware or lists) and kind == 'trace') and not relax) or shadowing or glassy
    flag = (f"const RAY_AWARE: bool = {'true' if ra_on else 'false'};\n"
            f"const RELAX: bool = {'true' if relax else 'false'};\n"
            f"const GLASS: bool = {'true' if glassy else 'false'};\n"
            f"const SHADOWS: bool = {'true' if shadowing else 'false'};\n"
            f"const GLASS_LISTS: bool = {'true' if glassy and glass_lists else 'false'};\n"
            f"const SHADOW_BIAS: f32 = {SHADOW_BIAS};\n"
            f"const REFINE_TRIPS: i32 = {REFINE_TRIPS};\n"
            f"const USE_LISTS: bool = {'true' if (lists and kind == 'trace') else 'false'};\n"
            f"const CUTS: bool = {'true' if cuts else 'false'};\n"
            f"const OVERLAYS: bool = {'true' if overlays else 'false'};\n"
            f"const SKY_MAP: bool = {'true' if hdri and kind in ('shade', 'path') else 'false'};\n"
            f"const PAINT: bool = {'true' if paint and kind in ('shade', 'path') else 'false'};\n"
            f"const PRINT: bool = {'true' if printing else 'false'};\n"
            f"const AOV: bool = {'true' if aov and pathing else 'false'};\n"
            f"const MAT_ROWS: u32 = {MAT_ROWS}u;\n")
    field = _FIELD.format(cases=cases, stack=BVH_STACK)
    if kind in ("shade", "path"):
        # The shading kernel only needs the raw per-object fields, not the BVH.
        field = _RAW.format(raw_cases=raw_cases)
        shadow_fn = "fn shadow(ro: vec3<f32>, rd: vec3<f32>, reach: f32) -> f32 { return 1.0; }\n"
        glass_fn = ("fn glass_color(obj0: u32, p0: vec3<f32>, rd0: vec3<f32>, n0: vec3<f32>) -> vec3<f32> "
                    "{ return vec3<f32>(0.0); }\n")
        if shadowing or glassy:
            field = _FIELD.format(cases=cases, stack=BVH_STACK) + field
            shadow_fn = _LEAVES_FN.format(name="shadow_leaves", cap=SHADOW_CAP, stack=BVH_STACK) \
                + _SHADOW_FN.format(steps=SHADOW_STEPS, min_step=SHADOW_MIN_STEP, cap=SHADOW_CAP,
                                  exhausted=SHADOW_EXHAUSTED)
        if shadowing is False:
            shadow_fn = ("fn shadow(ro: vec3<f32>, rd: vec3<f32>, reach: f32) -> f32 { return 1.0; }\n"
                         if not glassy else _SHADOW_STUB)
        if glassy:
            glass_fn = _LEAVES_FN.format(name="glass_leaves", cap=GLASS_CAP, stack=BVH_STACK) \
                + _MARCH_FN.format(steps=GLASS_STEPS, cap=GLASS_CAP,
                                  tile_block=_TILE_BLOCK.format(cap=GLASS_CAP) if pathing else "")
            if not pathing:
                glass_fn += _GLASS_COLOR_FN.format(stack=GLASS_STACK, bias=GLASS_BIAS)
        hit_fns = _HIT_GRID.format(stack=BVH_STACK) if gridded else _HIT_PLAIN
        paint_lib = _PAINT_LIB.format(tex_fn=_TEX_FN if paint and paint_tex else _TEX_STUB)
        main = _OVERLAY_FN + _SHADE_LIB.format(shadow_fn=shadow_fn, glass_fn=glass_fn, hit_fns=hit_fns,
                                               hdri_fn=paint_lib + (_HDRI_FN if hdri else _HDRI_STUB))
        if pathing:
            main += _PRINT_FN if printing else _PRINT_STUB
            if alpha:
                main += _ALPHA_FN
        main += (_PATH_MAIN.format(wg=workgroup, bias=GLASS_BIAS, ts=TILE_SIZE, tile_cap=TILE_CAP,
                                   print_store="OVL[idx] = tint0;" if printing else "",
                                   aov_store=_AOV_STORE.format(cov="cov0" if alpha else "0.0") if aov else "",
                                   alpha_decl=_ALPHA_DECL if alpha else "",
                                   alpha_miss=_ALPHA_MISS if alpha else "") if pathing
                 else _SHADE_ENTRY.format(wg=workgroup))
    elif kind == "tiles":
        field = ""
        main = _TILES_MAIN.format(wg=workgroup, ts=TILE_SIZE, cap=TILE_CAP)
        parts = []
    else:
        main = (_EVAL_MAIN if kind == "eval" else _TRACE_MAIN).format(
            wg=workgroup, ts=TILE_SIZE, tile_cap=TILE_CAP, ray_cap=RAY_CAP)
    return head + flag + "\n".join(parts) + field + main
