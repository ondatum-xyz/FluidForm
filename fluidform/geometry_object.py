import logging
import math
from dataclasses import dataclass, fields
from typing import Any, Dict, Optional, Tuple

import numpy as np

from .ir import nodes as _irn
from .vec import Vec, as_vec

log = logging.getLogger("fluidform")


_MAT_VECTORS = ("color", "radiance")


def _mat_value(name, value):
    """A Material field as stored: colours as a Vec (or an (N, 3) array, for a
    per-point ``get_material``), numbers as float (or an (N,) array)."""
    if name in _MAT_VECTORS:
        if np.ndim(value.to_numpy() if hasattr(value, "to_numpy") else value) == 2:
            return np.asarray(value, dtype=np.float64)
        return as_vec(value, 3)
    if np.ndim(value) == 0:
        return float(value)
    return np.asarray(value, dtype=np.float64)


@dataclass(eq=False)
class Material:
    """An object's surface: base colour, opacity, metal/roughness, index of
    refraction, emission and a clear coat. Every field defaults to zero
    (``GeometryObject`` passes its own defaults).

    ``color`` and ``radiance`` are stored as :class:`~fluidform.vec.Vec` (a
    tuple, list or array is accepted); the rest as floats.

    Clearcoat: a clear dielectric layer (F0 = 0.04) over the base, e.g. a glossy
    glaze over ceramic. ``coat`` = layer weight (0 = off, the default);
    ``coat_roughness`` = its GGX roughness. Only used on opaque, non-metal
    materials.

    The inside of a glass object (``alpha`` below 0.99), in the path tracer
    (``render_mode = "full"``): with ``attenuation_distance`` 0 (the default) the
    light that passes through is tinted by ``color`` once, however far it went.
    With ``attenuation_distance`` > 0 it is absorbed along its path (Beer-Lambert):
    after that many mm what is left is ``color``, so thick parts are deeper in
    colour than thin ones. ``scatter`` (per mm) scatters it inside, as in milky
    glass, jade or resin; ``anisotropy`` (-1 to 1, Henyey-Greenstein) sends it
    back (< 0) or on (> 0) at each scattering. See ``GeometryObject.set_medium``.
    """
    color: Any = (0.0, 0.0, 0.0)
    alpha: float = 0.0
    metallic: float = 0.0
    roughness: float = 0.0
    ior: float = 0.0
    diffusivity: float = 0.0
    emissivity: float = 0.0
    radiance: Any = (0.0, 0.0, 0.0)
    coat: float = 0.0
    coat_roughness: float = 0.0
    attenuation_distance: float = 0.0
    scatter: float = 0.0
    anisotropy: float = 0.0

    def __setattr__(self, name, value):
        object.__setattr__(self, name, _mat_value(name, value))

    def __eq__(self, other):
        if not isinstance(other, Material):
            return NotImplemented
        return all(np.array_equal(getattr(self, f.name), getattr(other, f.name)) for f in fields(self))

    def copy(self) -> "Material":
        return Material(**{f.name: np.copy(getattr(self, f.name)) for f in fields(self)})


#: Attributes stored as a Vec when set to a vector (a tuple, list or 1-D array):
#: ``obj.center = (1, 2, 3)`` then reads back as ``obj.center.x``.
VECTOR_ATTRS = frozenset({
    "center", "orientation", "position", "bounds", "radii", "normal", "start", "end",
    "grid_min", "grid_max", "grid_size", "inv_grid_size", "bounds_min", "bounds_max",
    "clip_center", "clip_size", "basis_r", "basis_u", "basis_n"})


def _as_stored_vec(value):
    if value is None or type(value) is Vec:
        return value
    if hasattr(value, "to_numpy") and callable(value.to_numpy):
        return as_vec(value)
    if isinstance(value, (list, tuple, np.ndarray)) and np.ndim(value) == 1:
        try:
            return as_vec(value)
        except (TypeError, ValueError):
            return value
    return value


def _same_state(a, b) -> bool:
    """Whether two ``_ir_state()`` values are the same composition."""
    return a[0] is b[0] and len(a[1]) == len(b[1]) and all(x is y for x, y in zip(a[1], b[1]))


class GeometryObject:
    """Base class of every shape: a signed distance field with a material.

    Every keyword below is accepted by every shape's constructor, and sets the
    object's `Material` and label. Shapes combine with ``union``,
    ``subtraction`` and ``intersection`` (and their smooth forms), and take
    operators such as ``shell``, ``twist`` and ``bend``; each returns the
    object, so calls chain.

    Args:
        color: Base colour, RGB in 0 to 1.
        alpha: Opacity. Below 0.99 the object renders as glass.
        metallic: 0 for a non-metal, 1 for a metal.
        roughness: Surface roughness, 0 (mirror) to 1 (matt).
        ior: Index of refraction, used for glass.
        diffusivity: Stored on the material.
        emissivity: Strength of emitted light.
        radiance: Colour of emitted light.
        name: A label shown when the object is picked. Defaults to the class name.
        info: A dict of your own data, returned by ``describe()``.
    """

    # True for the library classes whose box comes from a grid or table of
    # their own (references, point clouds, sections, the fractal manifold);
    # the scene reads their grid_min/grid_max (or bounds_min/bounds_max).
    # A user class can't evaluate through a Taichi SDF of its own any more:
    # write it as a CustomSDF (Docs/DIRECT_SDF_TO_IR.md).
    direct_sdf = False

    # Mechanical properties for structural analysis (fluidform.physics,
    # issue #114): a MechanicalMaterial, or None when unset. Python-side
    # only, like `name`/`info` — never read by the renderer.
    mechanical = None

    # SDF IR (Docs/SDF_IR.md): every operator appends a function (base node ->
    # node) to `_ir_ops`; `to_ir()` applies them to the class shape. An `.SDF`
    # set on an object (a Taichi function of the user's own) makes to_ir()
    # raise the direct_sdf error.
    _ir_ops = ()
    # One entry per `_ir_ops` entry: the public call that recorded it, as
    # {"method", "kwargs"} (plus "operand"/"operand_calls" for CSG), or None
    # for an operator with no public call to replay. scene_io saves and
    # replays these; nothing else reads them.
    _ir_calls = ()

    def __setattr__(self, name, value):
        if name in VECTOR_ATTRS:
            value = _as_stored_vec(value)
        super().__setattr__(name, value)

    def __init__(
        self,
        color: Tuple[float, float, float] = (0.7, 0.7, 0.7),
        alpha: float = 1.0,
        metallic: float = 0.0,
        roughness: float = 0.5,
        ior: float = 1.45,
        diffusivity: float = 1.0,
        emissivity: float = 0.0,
        radiance: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        name: Optional[str] = None,
        info: Optional[Dict[str, Any]] = None,
    ) -> None:

        self.position = Vec(0.0, 0.0, 0.0)
        self.orientation = Vec(0.0, 0.0, 0.0, 1.0)

        # Identity for interrogation / picking. Purely a Python-side label —
        # never read by the renderer.
        # `name=None` falls back to the class name via `display_name`, so
        # every object is describable even if the caller never sets one.
        self.name = name
        self.info: Dict[str, Any] = dict(info) if info else {}
        
        self.material = Material(
            color=color,
            # Material properties
            # Alpha: 0.0 (transparent) to 1.0 (opaque)
            # Metallic: 0.0 (non-reflective) to 1.0 (reflective)
            # Roughness: 0.0 (smooth) to 1.0 (rough)
            # IOR: Index of Refraction
            # Diffusivity: 0.0 (non-diffuse) to 1.0 (diffuse)
            # Emissivity: 0.0 (non-emissive) to 1.0 (emissive)
            # Radiance: Emission color
            alpha=alpha,
            metallic=metallic,
            roughness=roughness,
            ior=ior,
            diffusivity=diffusivity,
            emissivity=emissivity,
            radiance=radiance,
        )

        # bakeable: whether the scene's SDF grid may stand in for this object
        # when the renderer's cache is on (see the property).
        self.bakeable = True

        # A production finish (fluidform.finishes): drawn by the renderer only,
        # never part of to_ir(), so the exports keep the designed surface.
        self.finish = None

        self.csg_type = 0 # 0: None, 1: Union, 2: Subtraction, 3: Intersection
        self.csg_other = None
        self.csg_k = 0.0
        # Live scene visibility toggle (runtime-only — not persisted by
        # SceneIO). When False, the renderer doesn't draw this object
        # (ir.from_scene.hidden), and the grid sampling behind the SDF-cache
        # bake and the exports (scene_sampling) leaves it out, without
        # removing it from the scene.
        # Call scene.sync_objects_to_gpu() after changing this for it to
        # take effect, same as any other live object edit.
        self.enabled = True

    def aabb_hint(self) -> Optional[Tuple[Tuple[float, float, float], Tuple[float, float, float]]]:
        """Conservative local-frame bounding box for the scene box:
        ``((min_x, min_y, min_z), (max_x, max_y, max_z))``, expressed before
        `center`/`orientation` are applied (Scene._object_world_aabb rotates
        and translates it into world space).

        Default is ``None``, meaning *unbounded* — the caller must never cull
        this leaf. This is the fail-safe default (see issue #66): a subclass
        that doesn't override this is either genuinely space-filling (a TPMS
        lattice — no finite box is correct) or simply hasn't had a bound
        derived for it yet. Either way, treating it as boundable-but-wrong
        (e.g. defaulting to a zero-size point) silently breaks the
        sphere-tracing invariant (BVH distance must never exceed the true
        SDF distance) and lets the marcher step through solid geometry.
        Every concrete analytic primitive with a finite extent overrides
        this with its own conservative box; infinite/periodic types (the
        TPMS lattices in Infills.py) intentionally leave it as None.
        """
        return None

    def _sdf_bounds_pose(self):
        return tuple(tuple(float(v) for v in getattr(self, name))
                     if hasattr(self, name) else None
                     for name in ("center", "orientation"))

    def set_sdf_bounds(self, minimum, maximum):
        """Declare conservative WORLD-space bounds for the current SDF.

        The caller must bound the entire non-positive region, including all
        Boolean operands and smooth-blend growth. This explicit declaration
        allows ray/tile culling of otherwise untrusted closure-wrapped fields.
        It is not inferred from grid bounds. Changing the SDF or placement
        invalidates the declaration; changes to captured dimensions/field data
        require the caller to recertify it and sync the scene.
        """
        lo, hi = tuple(map(float, minimum)), tuple(map(float, maximum))
        if len(lo) != 3 or len(hi) != 3 or not all(math.isfinite(v) for v in lo + hi):
            raise ValueError("SDF bounds must contain three finite coordinates")
        if any(a >= b for a, b in zip(lo, hi)):
            raise ValueError("SDF bounds must have positive extent")
        self._sdf_bounds = (self._ir_state(), lo, hi, self._sdf_bounds_pose())
        return self

    def sdf_bounds_hint(self, include_ir=True):
        """Current declared world bounds, or None after SDF/placement edits.

        Without a valid declaration, an object rendered from its IR-built
        SDF gets the bounds the IR proves for it (`_ir_bounds`), recomputed
        from its current attributes on every call, unless `include_ir` is
        False.
        """
        certificate = getattr(self, "_sdf_bounds", None)
        if (certificate is None or not _same_state(certificate[0], self._ir_state())
                or certificate[3] != self._sdf_bounds_pose()):
            return self._ir_bounds() if include_ir else None
        return certificate[1], certificate[2]

    @property
    def display_name(self) -> str:
        """Human-readable identity for picking/HUD/panel display: the
        explicit `name` if one was given, else the class name."""
        return self.name or self.__class__.__name__

    def describe(self) -> Dict[str, Any]:
        """Key/value parameters shown in the pick HUD and available for
        scripted interrogation. Default implementation just returns the
        `info` dict passed at construction (or set later); subclasses that
        carry richer construction data (e.g. a station-based primitive)
        should override this to report derived quantities (length, taper
        range, etc.) computed from that data."""
        return dict(self.info)

    def enable(self) -> "GeometryObject":
        """Make this object visible again. Call scene.sync_objects_to_gpu() afterward."""
        self.enabled = True
        return self

    def disable(self) -> "GeometryObject":
        """Hide this object from the scene without removing it. Call
        scene.sync_objects_to_gpu() afterward."""
        self.enabled = False
        return self

    def get_material(self, p):
        """The material at ``p``: by default ``self.material`` everywhere.

        A subclass may override it for a material that varies over the part.
        The override is NumPy: ``p`` is an (N, 3) float64 array of world points
        and it returns a ``Material`` whose fields are either single values or
        one per point ((N,) for numbers, (N, 3) for ``color`` / ``radiance``).
        The WGSL renderer bakes it to a grid over the part (``ir.bake.paint``).
        """
        return self.material

    def sample(self, p):
        """The signed distance at ``p`` (one point, or an (N, 3) array), on NumPy
        through the IR (see ``evaluate``)."""
        pts = np.asarray(p.to_numpy() if hasattr(p, "to_numpy") else p, dtype=np.float64)
        d = self.evaluate(pts.reshape(-1, 3))
        return float(d[0]) if pts.ndim == 1 else d

    # --- SDF IR ---

    def to_ir(self) -> "_irn.Node":
        """This object's SDF as an IR tree (fluidform.ir), read from its
        current attributes. Raises TypeError for a shape only a Taichi
        function describes (a user ``direct_sdf`` class): write it as a
        ``CustomSDF`` instead (Docs/DIRECT_SDF_TO_IR.md)."""
        return self._ir_snapshot()()

    def evaluate(self, points, backend: str = "numpy"):
        """Signed distance at each row of ``points`` (shape (N, 3)), through
        the IR on NumPy (float64) or, with
        ``backend="wgsl"``, on the GPU through wgpu (float32). ``backend="auto"``
        uses the GPU when there is an adapter and NumPy otherwise (or when the GPU
        can't compile the shape). On NumPy a large ``points``
        is evaluated in chunks on a few threads (``fluidform.cpu_parallel``), with
        the same result bitwise."""
        return evaluate_tree(self.to_ir(), points, backend)

    def _ir_state(self):
        """(native, ops) for the SDF as composed right now: ``native`` is an
        ``.SDF`` set on the object (no IR form) or None for its class shape."""
        return vars(self).get("SDF"), tuple(self._ir_ops)

    def _ir_snapshot(self):
        """A builder for the tree as composed *now*: later operators on this
        object don't change it, but attributes are read when it's called."""
        return self._ir_builder(*self._ir_state())

    def _ir_builder(self, native, ops):
        def build():
            from .ir import from_objects
            if native is not None:
                raise from_objects.direct_sdf_error(self, "has an .SDF function of its own set on it")
            node = from_objects.primitive(self)
            for op in ops:
                node = op(node)
            return node
        return build

    def _ir_reset(self) -> None:
        """Back to the class shape: drop every operator (and an `.SDF` set on the object)."""
        self._ir_ops = ()
        self._ir_calls = ()
        vars(self).pop("SDF", None)

    @property
    def bakeable(self) -> bool:
        """Whether the scene's SDF grid may stand in for this object while the
        renderer's cache is on. False for an object the grid can't hold
        faithfully (a lattice finer than the grid resolves, a mesh or scan
        that is a grid already) or that changes every frame: the renderer
        then evaluates it beside the grid, and grid edits don't act on it.
        A composition is bakeable only if
        every operand is, whichever side of the operator each was on."""
        return self._bakeable_with(set())

    @bakeable.setter
    def bakeable(self, value: bool) -> None:
        self._bakeable = bool(value)

    def _bakeable_own(self) -> bool:
        """This object's own answer, before its CSG operands'."""
        return bool(self.__dict__.get("_bakeable", True))

    def _bakeable_with(self, seen) -> bool:
        if id(self) in seen:
            return True
        seen.add(id(self))
        if not self._bakeable_own():
            return False
        for call in self.__dict__.get("_ir_calls", ()):
            op = call.get("operand") if call else None
            if isinstance(op, GeometryObject) and not op._bakeable_with(seen):
                return False
        return True

    @staticmethod
    def _ir_operand(other):
        """Builder for a CSG operand's tree, captured at composition time."""
        if isinstance(other, GeometryObject):
            from .ir import from_objects
            from_objects.prepare(other)  # caches its grid / section data before to_ir()
            return other._ir_snapshot()
        if callable(getattr(other, "to_ir", None)):
            return other.to_ir
        from .ir import from_objects
        raise from_objects.direct_sdf_error(other, "is not a GeometryObject (a CSG operand needs an IR form)")

    def _ir_pivot(self):
        """Pivot for twist/bend/shear: the object's `center`, or the origin."""
        if hasattr(self, "center"):
            return tuple(float(v) for v in self.center)
        return (0.0, 0.0, 0.0)

    def _ir_built(self) -> bool:
        """Whether an operator has been applied (and no `.SDF` of the user's own set)."""
        return bool(self._ir_ops) and "SDF" not in vars(self)

    def _ir_bounds(self):
        """World (lo, hi) of the solid, proven from `to_ir()`, once an
        operator has been applied; else None."""
        if not self._ir_built():
            return None
        from .ir import analysis
        b = analysis.bounds(self.to_ir())
        if b is None:
            return None
        lo, hi = tuple(float(v) for v in b[0]), tuple(float(v) for v in b[1])
        if not all(math.isfinite(v) for v in lo + hi) or any(a >= c for a, c in zip(lo, hi)):
            return None
        return lo, hi

    def _ir_record(self, op, method=None, operand=None, **kwargs) -> None:
        """Compose `op` (a function: base node -> node) onto this object's SDF.

        `method` and `kwargs` name the public call that made it (and
        `operand` the CSG operand), so scene_io can save and replay it."""
        from .ir import from_objects
        from_objects.prepare(self)
        self._ir_ops = tuple(self._ir_ops) + (op,)
        call = None
        if method is not None:
            call = {"method": method, "kwargs": kwargs}
            if operand is not None:
                # The operand's tree is captured now; its later operators
                # aren't part of this one.
                call["operand"] = operand
                call["operand_calls"] = len(getattr(operand, "_ir_calls", ()))
        self._ir_calls = tuple(self._ir_calls) + (call,)

    def union(self, other: "GeometryObject", k: float = 0.1) -> "GeometryObject":
        """Return self modified to be the smooth union of self and *other*.

        Parameters
        ----------
        other : GeometryObject — the shape to merge with.
        k     : float — blend radius. Defaults to 0.1 (a small visible fillet);
                pass 0 for the hard min(d1, d2) fallback, or a larger value for
                a more pronounced blend.
        """
        self.csg_type = 1
        self.csg_other = other
        self.csg_k = k
        operand, k_ = self._ir_operand(other), float(k)
        self._ir_record(lambda base: _irn.Union(base, operand(), k_),
                         "union", other, k=k_)
        return self

    def subtraction(self, other: "GeometryObject", k: float = 0.1) -> "GeometryObject":
        """Return self modified to subtract *other* from self.

        Parameters
        ----------
        other : GeometryObject — the shape to cut away.
        k     : float — blend radius. Defaults to 0.1 (a small visible fillet)
                to avoid shading artifacts along the cut surface where the two
                SDFs are exactly coincident; pass 0 for the pure max(d1,-d2)
                fallback, or a larger value for a more pronounced fillet.
        """
        self.csg_type = 2
        self.csg_other = other
        self.csg_k = k
        operand, k_ = self._ir_operand(other), float(k)
        self._ir_record(lambda base: _irn.Subtract(base, operand(), k_),
                         "subtraction", other, k=k_)
        return self

    def intersection(self, other: "GeometryObject", k: float = 0.1) -> "GeometryObject":
        """Return self modified to be the smooth intersection of self and *other*.

        Parameters
        ----------
        other : GeometryObject — the shape to intersect with.
        k     : float — blend radius. Defaults to 0.1 (a small visible fillet);
                pass 0 for the hard max(d1, d2) fallback, or a larger value for
                a more pronounced blend.
        """
        self.csg_type = 3
        self.csg_other = other
        self.csg_k = k
        operand, k_ = self._ir_operand(other), float(k)
        self._ir_record(lambda base: _irn.Intersect(base, operand(), k_),
                         "intersection", other, k=k_)
        return self

    # --- Surface Modulators ---

    def set_finish(self, finish) -> "GeometryObject":
        """Render this object with a production method's surface
        (``fluidform.finishes``: ``FDMFinish``, ``PowderBedFinish``,
        ``ResinFinish``, ``MachinedFinish``), or ``None`` for the designed
        surface. Render only: ``to_ir()``, ``evaluate`` and every export keep the
        designed surface."""
        from .finishes import ProductionFinish
        if finish is not None and not isinstance(finish, ProductionFinish):
            raise TypeError(f"set_finish wants a fluidform.finishes finish or None, got {type(finish).__name__}")
        self.finish = finish
        return self

    def check_production(self, finish=None, cell=None, show: bool = True, max_cells: int = 160):
        """Check this part against its production method's limits (``finish``,
        default ``self.finish``): overhangs, thin walls, narrow gaps, trapped
        powder or resin, a mill's reach. Returns a ``production.ProductionReport``.

        With ``show`` (and the check run against ``self.finish``) the renderer
        tints the violations and draws the part as the method makes it, until
        the part or its finish changes or ``clear_production_check()``. The
        design itself is unchanged."""
        from . import production
        report = production.check_production(self, finish, cell=cell, max_cells=max_cells)
        if show and (finish is None or finish is self.finish):
            self.__dict__["_production"] = report
        return report

    def clear_production_check(self) -> "GeometryObject":
        """Render without the last ``check_production`` (no tint, the designed shape)."""
        self.__dict__.pop("_production", None)
        return self

    def as_made(self, surface: bool = True, cell=None):
        """A new object: this part as its finish's method makes it, to export or
        compare. A mill leaves its corners, undercuts and deep pockets solid
        (from a ``check_production``, run now if none matches); with
        ``surface`` the finish's layers and texture are part of the shape too.
        This object is unchanged."""
        from . import production
        if self.finish is None:
            raise ValueError("as_made needs a finish: set one with set_finish(...)")
        report = production.current(self)
        if report is None:
            report = production.check_production(self, cell=cell)
        tree = report.made(report.design)
        if surface:
            tree = self.finish.node(tree)
        return production.AsMade(tree, self, report)

    def optimise_for_production(self, finish=None, **kw):
        """A version of this part its production method (``finish``, default
        ``self.finish``) can make: the best build direction, overhangs filled
        to be self-supporting, thin walls thickened, narrow gaps widened, drain
        holes for trapped powder or resin, a mill's corners and undercuts.
        Returns a ``production.ProductionOptimisation`` whose ``part`` is a new
        object; this one is unchanged. Keywords: see
        ``production.optimise_for_production``."""
        from . import production
        return production.optimise_for_production(self, finish, **kw)

    def surface_roughen(self, scale: float = 1.0, magnitude: float = 0.1, octaves: int = 4) -> "GeometryObject":
        """Apply procedural fBm roughness displacement to the surface.

        Parameters
        ----------
        scale     : float — spatial frequency of the noise.
        magnitude : float — peak displacement amplitude (world units).
        octaves   : int   — number of noise octaves; higher = finer detail.
        """
        scale_, magnitude_, octaves_ = float(scale), float(magnitude), int(octaves)
        self._ir_record(lambda base: _irn.Roughen(base, scale_, magnitude_, float(octaves_)),
                         "surface_roughen", scale=scale_, magnitude=magnitude_, octaves=octaves_)
        return self
    
    def displace(self, pattern, depth: float = 0.4, size=4.0, mapping: str = "triplanar", axis="z",
                 angle: float = 0.0, offset=(0.0, 0.0), radius: float = None,
                 sharpness: float = 4.0) -> "GeometryObject":
        """Texture the surface with a height map: it moves out along its normal by
        ``depth`` (mm) times the height, in for a negative ``depth``. The texture is
        part of the shape, so it renders, combines and exports.

        The surface steps a little more finely near the texture: the field is
        divided by a bound on the texture's slope there, so it stays a true
        lower bound on the distance. A soft map (``HeightMap.blurred``) traces faster.

        Parameters
        ----------
        pattern : a ``fluidform.textures.HeightMap`` (``knurl()``, ``hexagons()``,
                  ``text("ABC")``, ``image(path)``, ...), or a pattern's name ("knurl").
        depth   : mm at height 1: positive raises the pattern, negative engraves it.
        size    : a tile's width in mm, or (width, height); a number keeps the
                  map's aspect. For text and pictures, their width.
        mapping : "triplanar" (every face, blended at the edges), "planar" (faces
                  turned toward ``axis``: a label, a logo on a lid) or "cylindrical"
                  (round ``axis``: a knurled knob; a pattern fits whole tiles round
                  the circumference, text and pictures keep their width).
        axis    : "x", "y", "z", "-z", ... or a vector, in the object's own frame.
        angle   : degrees the pattern turns about ``axis``.
        offset  : (u, v) mm the pattern moves across the plane (planar) or along
                  the axis (cylindrical v).
        radius  : the cylinder's radius for "cylindrical" (default: from the
                  object's box).
        sharpness : how quickly "triplanar" hands over between faces.

        """
        from . import textures
        from .ir import analysis
        from .ir import displace as _disp
        if isinstance(pattern, str):
            hm = textures.from_spec({"kind": pattern})
        elif isinstance(pattern, dict):
            hm = textures.from_spec(pattern)
        elif isinstance(pattern, textures.HeightMap):
            hm = pattern
        else:
            raise TypeError("pattern is a HeightMap, a pattern name or a HeightMap.spec")
        if mapping not in _irn.Displace.MAPPINGS:
            raise ValueError(f"mapping must be one of {_irn.Displace.MAPPINGS}, got {mapping!r}")
        if np.ndim(size) == 0:
            su = float(size)
            sv = su * hm.aspect
        else:
            su, sv = (float(v) for v in size)
        if su <= 0 or sv <= 0:
            raise ValueError("size must be positive")
        depth_ = float(depth)
        if depth_ == 0.0:
            raise ValueError("depth must not be 0")
        tap = max(4.0 * abs(depth_), 1e-3)
        slope, texels = hm.slope(), hm.shape
        frame = _displace_frame(axis, float(angle))
        offset_ = tuple(float(v) for v in offset)
        radius_ = None if radius is None else float(radius)
        sharp = float(sharpness)

        def op(base):
            q = tuple(float(v) for v in getattr(self, "orientation", (0.0, 0.0, 0.0, 1.0)))
            rows = analysis._rotate(np.asarray(frame), q)           # the frame's axes, in the world
            c = np.asarray(self._ir_pivot(), np.float64) + offset_[0] * rows[0] + offset_[1] * rows[1]
            R0 = radius_
            if mapping == "cylindrical" and R0 is None:
                b = analysis.bounds(base)
                if b is None:
                    raise ValueError("give displace a radius: the object's box is unknown")
                local = (analysis._corners(*b) - c) @ rows.T
                R0 = 0.25 * float(np.ptp(local[:, 0]) + np.ptp(local[:, 1]))
            R0 = 1.0 if R0 is None else R0
            lip = _disp.lipschitz(mapping, depth_, tap, (su, sv), slope, texels, sharp, R0, hm.repeat)
            return _irn.Displace(base, hm.volume, tuple(c), tuple(rows.ravel()), (su, sv), depth_, sharp, R0,
                                 tap, tap, lip, mapping, int(hm.repeat))

        self._ir_record(op, "displace", pattern=hm.spec if hm.spec is not None else hm, depth=depth_,
                        size=(su, sv), mapping=mapping, axis=axis if isinstance(axis, str) else tuple(axis),
                        angle=float(angle), offset=offset_, radius=radius_, sharpness=sharp)
        return self

    def set_medium(self, attenuation_distance: float = None, scatter: float = 0.0, anisotropy: float = 0.0,
                   color=None) -> "GeometryObject":
        """Fill a glass object with a coloured, cloudy medium (the path tracer,
        ``render_mode = "full"``). Makes the object glass if it isn't (alpha 0.5).

        Parameters
        ----------
        attenuation_distance : mm after which the light left is ``color``
                  (Beer-Lambert): thick parts are deeper in colour than thin ones.
                  None or 0: no absorption along the path.
        scatter : scattering per mm. About 1 / (the distance a ray goes before it
                  scatters): 0.05 is a light haze in a 20 mm part, 1 milky.
        anisotropy : -1 to 1: where scattered light goes (Henyey-Greenstein):
                  0 every way, > 0 mostly on (smoke, milk), < 0 mostly back.
        color   : the colour light takes on (the material's colour if None), each
                  channel 0 to 1.
        """
        import math
        vals = [float(anisotropy), float(scatter)] + ([] if attenuation_distance is None
                                                      else [float(attenuation_distance)])
        if not all(math.isfinite(v) for v in vals):
            raise ValueError("set_medium's arguments must be finite numbers")
        if not -0.99 <= float(anisotropy) <= 0.99:
            raise ValueError("anisotropy is between -0.99 and 0.99")
        if float(scatter) < 0 or (attenuation_distance is not None and float(attenuation_distance) < 0):
            raise ValueError("scatter and attenuation_distance can't be negative")
        if color is not None:
            c = [float(x) for x in color]
            # absorption is -log(color) / distance: a channel above 1 would add light
            if len(c) != 3 or not all(math.isfinite(x) and 0.0 <= x <= 1.0 for x in c):
                raise ValueError("color is three numbers from 0 to 1")
        m = self.material
        if color is not None:
            m.color = tuple(c)
        if float(m.alpha) >= 0.99:
            m.alpha = 0.5
        m.attenuation_distance = 0.0 if attenuation_distance is None else float(attenuation_distance)
        m.scatter = float(scatter)
        m.anisotropy = float(anisotropy)
        return self

    # ── Domain Repetition / Instancing ────────────────────────────────────────

    def tile(self, period_x: float = None, period_y: float = None,
             period_z: float = None,
             count_x: int = None, count_y: int = None,
             count_z: int = None) -> "GeometryObject":
        """Tile (instance) this object infinitely or a finite number of times
        using domain repetition — one BVH entry, infinite copies.

        Domain repetition folds space so that a single SDF evaluation covers
        all copies.  This is O(1) regardless of how many tiles are requested —
        far cheaper than adding N separate objects to the scene.

        Parameters
        ----------
        period_x / y / z : float or None
            Repetition spacing along each axis.  ``None`` means no repetition
            along that axis (the original extent is preserved).
        count_x / y / z  : int or None
            Maximum number of tiles in each direction (centred on the original
            object).  ``None`` means infinite repetition.  Requires the
            corresponding ``period_*`` to be set.

        Returns
        -------
        self — the original object with its SDF replaced.

        Examples
        --------
        # Infinite 10×10×10 grid of spheres (one BVH node):
        sphere = Sphere(center=[0,0,0], radius=2)
        sphere.tile(period_x=10, period_y=10, period_z=10)

        # 5 columns of cylinders spaced 8mm apart in X, unlimited in Z:
        cyl.tile(period_x=8, count_x=5, period_z=8)
        """
        px = float(period_x) if period_x is not None else 0.0
        py = float(period_y) if period_y is not None else 0.0
        pz = float(period_z) if period_z is not None else 0.0
        # (count - 1) / 2 copies each side of the origin; an even count has its extra copy on the
        # negative side. -1 = infinite.
        cx = (max(int(count_x), 1) - 1) / 2.0 if count_x is not None else -1
        cy = (max(int(count_y), 1) - 1) / 2.0 if count_y is not None else -1
        cz = (max(int(count_z), 1) - 1) / 2.0 if count_z is not None else -1

        self._ir_record(lambda base: _irn.Tile(base, (px, py, pz), (float(cx), float(cy), float(cz))),
                         "tile", period_x=period_x, period_y=period_y, period_z=period_z,
                         count_x=count_x, count_y=count_y, count_z=count_z)
        return self

    # ── Domain warps (recorded as IR) ─────────────────────────────────────────

    def apply_twist(self, k: float, axis: int = 1) -> "GeometryObject":
        """Twist space along an axis before evaluating the SDF.

        Pivot: about the object's own `center` (world-aligned axes) when it has
        one, else the world origin.

        Parameters
        ----------
        k    : float — twist rate (radians per world unit along the axis).
        axis : int   — 0=X, 1=Y (default), 2=Z.
        """
        k_ = float(k)
        axis_ = int(axis)
        self._ir_record(lambda base: _irn.Twist(base, k_, self._ir_pivot(), axis_),
                         "apply_twist", k=k_, axis=axis_)
        return self

    def apply_bend(self, k: float) -> "GeometryObject":
        """Bend the object so a bar along X becomes an arc in the XY plane.

        The centre of curvature is at (0, 1/k) relative to the object's
        centre: for k > 0 the ends of an X-aligned bar curve toward +Y.

        Parameters
        ----------
        k : float — curvature (1/radius of the bend); 0 leaves the shape flat.
            Keep the object's half-length along X below pi/|k|.

        Notes
        -----
        Warp pivot: like twist/shear, bend is about the object's own `center`
        (when it has one) using world-aligned axes, so moving the object moves
        its bend; objects without a `center` warp about the world origin.
        """
        k_ = float(k)
        self._ir_record(lambda base: _irn.Bend(base, k_, self._ir_pivot()), "apply_bend", k=k_)
        return self

    def apply_shear(self, k_xy: float = 0.0, k_xz: float = 0.0, k_yx: float = 0.0,
                     k_yz: float = 0.0, k_zx: float = 0.0, k_zy: float = 0.0) -> "GeometryObject":
        """Shear space before evaluating the SDF. Each k_ab offsets axis a by
        k_ab * (coordinate b). Shears about the object's own `center` (world
        axes), like twist and bend."""
        a, b, c, d, e, f = float(k_xy), float(k_xz), float(k_yx), float(k_yz), float(k_zx), float(k_zy)
        self._ir_record(lambda base: _irn.Shear(base, (a, b, c, d, e, f), self._ir_pivot()),
                         "apply_shear", k_xy=a, k_xz=b, k_yx=c, k_yz=d, k_zx=e, k_zy=f)
        return self

    def apply_pattern_linear(self, direction: Tuple[float, float, float],
                              spacing: float, count: int) -> "GeometryObject":
        """Repeat this object along a direction vector, `count` copies spaced
        `spacing` apart (finite — unlike tile(), which repeats infinitely)."""
        dir_t = (float(direction[0]), float(direction[1]), float(direction[2]))
        spacing_ = float(spacing)
        count_ = int(count)
        self._ir_record(lambda base: _irn.PatternLinear(base, dir_t, spacing_, float(count_)),
                         "apply_pattern_linear", direction=dir_t, spacing=spacing_, count=count_)
        return self

    def apply_pattern_grid(self, spacing: Tuple[float, float, float],
                            count: Tuple[int, int, int]) -> "GeometryObject":
        """Repeat this object on a finite rectangular grid."""
        sp_t = (float(spacing[0]), float(spacing[1]), float(spacing[2]))
        cnt_t = (float(count[0]), float(count[1]), float(count[2]))
        self._ir_record(lambda base: _irn.PatternGrid(base, sp_t, cnt_t),
                         "apply_pattern_grid", spacing=sp_t, count=tuple(int(c) for c in count))
        return self

    def apply_pattern_circular(self, count: int) -> "GeometryObject":
        """Repeat this object `count` times around the Y axis."""
        count_ = float(count)
        self._ir_record(lambda base: _irn.PatternCircular(base, count_),
                         "apply_pattern_circular", count=int(count))
        return self

    # ── Surfaces (visualization-only, zero-thickness) ──────────────────────────
    #
    # Every SDF operator above produces a *solid*: a well-defined inside and
    # outside. Sphere tracing doesn't actually require that — it only cares
    # about the marched distance, not its sign — so `abs(d(p))` is a valid
    # field to march against even though it has no "inside" at all. Its zero
    # crossing is the same surface `d(p)` describes, but approached from
    # either side gives a positive distance: a double-sided, zero-thickness
    # surface, useful for visualizing a boundary or a TPMS level-set without
    # committing to a solid interpretation of it.
    #
    # This is not a new trick — Infills.py's `skeletal` lattice mode and
    # GyroidShell already do exactly this internally (`abs(val) - thickness`)
    # for TPMS strut/shell networks. `as_surface()` / `thicken()` generalise
    # it to any object's SDF.

    def as_surface(self) -> "GeometryObject":
        """Turn this object's boundary into a double-sided, zero-thickness
        surface for visualization: `d'(p) = |d(p)|`.

        Has no "inside" — not manufacturable on its own. Chain `.thicken(t)`
        afterward to convert it back into a printable solid shell.

        Forces `material.alpha = 1.0` if it wasn't already opaque: glass/
        refraction shading assumes a well-defined inside to refract into,
        which a surface with no volume can't provide.
        """
        if self.material.alpha < 1.0:
            log.info(f"[FluidForm] as_surface(): forcing alpha 1.0 -> was "
                  f"{self.material.alpha:.2f} — a zero-thickness surface has "
                  f"no 'inside' for glass/refraction shading to use.")
            self.material.alpha = 1.0
        self._ir_record(lambda base: _irn.Shell(base, 0.0), "as_surface")
        return self

    def thicken(self, thickness: float) -> "GeometryObject":
        """Convert a surface into a printable solid shell of the given
        thickness, symmetric around the original zero-crossing:
        `d'(p) = |d(p)| - thickness / 2`.

        Works whether or not `as_surface()` was called first — `abs(abs(d))
        == abs(d)` — so `thicken(t)` alone is equivalent to
        `as_surface().thicken(t)`.
        """
        half_t = float(thickness) * 0.5
        self._ir_record(lambda base: _irn.Shell(base, half_t), "thicken", thickness=float(thickness))
        return self


_DISPLACE_U = {"z": (1, 0, 0), "+z": (1, 0, 0), "-z": (-1, 0, 0), "y": (1, 0, 0), "+y": (1, 0, 0),
               "-y": (1, 0, 0), "x": (0, 0, -1), "+x": (0, 0, -1), "-x": (0, 0, 1)}


def _displace_frame(axis, angle_deg):
    """Rows (3, 3): the pattern's u, v and normal axes in the object's frame."""
    if isinstance(axis, str):
        a = axis.strip().lower()
        if a not in _DISPLACE_U:
            raise ValueError(f"axis is one of {sorted(_DISPLACE_U)} or a vector, got {axis!r}")
        z = np.zeros(3)
        z["xyz".index(a[-1])] = -1.0 if a.startswith("-") else 1.0
        # u as a reader facing the face sees "right": up is +y on the side faces
        # and away from +z on the top and bottom
        x = np.asarray(_DISPLACE_U[a], np.float64)
    else:
        z = np.asarray(axis, np.float64)
        z = z / np.linalg.norm(z)
        helper = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        x = helper - z * float(helper @ z)
        x /= np.linalg.norm(x)
    y = np.cross(z, x)
    t = math.radians(angle_deg)
    x, y = math.cos(t) * x + math.sin(t) * y, -math.sin(t) * x + math.cos(t) * y
    return np.stack([x, y, z])


def evaluate_tree(tree, points, backend: str = "numpy"):
    """``GeometryObject.evaluate`` for an IR tree: "numpy", "wgsl" or "auto"."""
    if backend == "auto":
        from .ir import wgsl_run
        if wgsl_run.available():
            try:
                return wgsl_run.compile(tree).evaluate(points)
            except Exception as e:   # a tree the GPU path can't take: NumPy is exact, only slower
                log.info(f"[FluidForm] evaluating on NumPy ({e})")
        backend = "numpy"
    if backend == "numpy":
        from . import cpu_parallel
        return cpu_parallel.evaluate(tree, points)
    if backend == "wgsl":
        from .ir import wgsl_run
        return wgsl_run.compile(tree).evaluate(points)
    raise ValueError(f"backend must be 'numpy', 'wgsl' or 'auto', got {backend!r}")
