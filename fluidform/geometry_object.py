import logging
import math
from typing import Any, Dict, Optional, Tuple, TYPE_CHECKING
import taichi as ti
from ._runtime import ensure_init
from . import ir as _ir
from .ir import nodes as _irn
from .ir import taichi_lower as _irt

log = logging.getLogger("fluidform")

if TYPE_CHECKING:
    # Only used by type checkers (mypy, pyright) — never evaluated at runtime,
    # so no conflict with Taichi's eager annotation inspection on @ti.func.
    from fluidform.geometry_object import GeometryObject as _GeometryObjectHint

Material = ti.types.struct(
    color=ti.types.vector(3, ti.f32),
    alpha=ti.f32,
    metallic=ti.f32,
    roughness=ti.f32,
    ior=ti.f32,
    diffusivity=ti.f32,
    emissivity=ti.f32,
    radiance=ti.types.vector(3, ti.f32),
    # Clearcoat: a clear dielectric layer (F0 = 0.04) over the base, e.g. a glossy
    # glaze over ceramic. coat = layer weight (0 = off, the default); coat_roughness
    # = its GGX roughness. Only used on opaque, non-metal materials.
    coat=ti.f32,
    coat_roughness=ti.f32,
)

@ti.data_oriented
class GeometryObject:

    # RISC/direct-SDF dispatch: False for every stock analytic primitive
    # (Box, Sphere, Cylinder, ...), which are dispatched on the GPU by
    # reading `params` out of `obj_buffer` via a hardcoded type_id switch —
    # `evaluate_primitive` never calls their Python `.SDF`. Subclasses whose
    # `.SDF` is the *only* correct way to evaluate them (a custom analytic
    # primitive with a class-level `@ti.func SDF`, e.g. a native-Taichi-loop
    # primitive baking arbitrarily many stations/points) set this True to
    # request the same `type_id=33` direct-`.SDF(p)` dispatch that
    # Polyhedron/Spline/Sweep/LineSegments/RevolutionSolid/MeshObject and
    # closure-wrapped objects already get (see SceneRenderer._is_grid_backed
    # and _collect_grid_objects) — the object's own `grid_min`/`grid_max`
    # (or `bounds_min`/`bounds_max`) must be set for a correct BVH AABB.
    direct_sdf = False

    # Mechanical properties for structural analysis (fluidform.physics,
    # issue #114): a MechanicalMaterial, or None when unset. Python-side
    # only, like `name`/`info` — never uploaded to obj_buffer or read by a
    # render kernel.
    mechanical = None

    # SDF IR (Docs/SDF_IR.md). Operators the IR can describe append to
    # `_ir_ops` and point `self.SDF` at a func lowered from `to_ir()`,
    # instead of wrapping it in a closure. `_ir_native` is the closure-built
    # SDF the ops apply to, when an operator the IR can't describe (tile,
    # bend, ...) came first; None means this object's class-level SDF.
    _ir_ops = ()
    _ir_native = None
    _ir_sdf_func = None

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

        ensure_init()
        self.position = ti.Vector([0.0, 0.0, 0.0])
        self.orientation = ti.Vector([0.0, 0.0, 0.0, 1.0])

        # Identity for interrogation / picking. Purely a Python-side label —
        # never uploaded to the GPU obj_buffer, never read by any kernel.
        # `name=None` falls back to the class name via `display_name`, so
        # every object is describable even if the caller never sets one.
        self.name = name
        self.info: Dict[str, Any] = dict(info) if info else {}
        
        self.material = Material(
            color=ti.Vector(color),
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
            radiance=ti.Vector(radiance)
        )

        self.SDF: ti.func

        # RISC overhaul (Phase 1): bakeable=True means this object's analytic
        # SDF can be sampled into a voxel narrow-band grid at scene-prep time,
        # so the render inner loop never has to dispatch on its type. Subclasses
        # that depend on per-frame Python state (fluids, references) or that
        # have features finer than the bake grid (sub-voxel TPMS) override this
        # to False and force the analytic BVH fallback.
        self.bakeable = True

        self.csg_type = 0 # 0: None, 1: Union, 2: Subtraction, 3: Intersection
        self.csg_other = None
        self.csg_k = 0.0
        # Set by _record_csg_sync_hazard when a union()/subtraction()/
        # intersection() call composes something the GPU obj_buffer can't
        # represent (a chained second op, or a composed operand). Sticky —
        # SceneRenderer.sync_objects_to_gpu raises this if it ever encounters
        # a flagged object; direct .SDF sampling never checks it.
        self._csg_sync_error = None

        # Live scene visibility toggle (runtime-only — not persisted by
        # SceneIO). When False, this object is skipped by every SDF query
        # (visibility, shadows, reflections/glass, the SDF-cache bake, and
        # voxel export all funnel through Scene._eval_obj_sdf, so a single
        # flag there covers all of them) without removing it from the scene.
        # Call scene.sync_objects_to_gpu() after changing this for it to
        # take effect, same as any other live object edit.
        self.enabled = True

    def aabb_hint(self) -> Optional[Tuple[Tuple[float, float, float], Tuple[float, float, float]]]:
        """Conservative local-frame bounding box for BVH leaf construction:
        ``((min_x, min_y, min_z), (max_x, max_y, max_z))``, expressed before
        `center`/`orientation` are applied (SceneRenderer._build_bvh rotates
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
        self._sdf_bounds = (self.SDF, lo, hi, self._sdf_bounds_pose())
        return self

    def sdf_bounds_hint(self, include_ir=True):
        """Current declared world bounds, or None after SDF/placement edits.

        Without a valid declaration, an object rendered from its IR-built
        SDF gets the bounds the IR proves for it (`_ir_bounds`), recomputed
        from its current attributes on every call, unless `include_ir` is
        False.
        """
        certificate = getattr(self, "_sdf_bounds", None)
        if certificate is None or certificate[0] != self.SDF or certificate[3] != self._sdf_bounds_pose():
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

    @ti.func
    def get_material(self, p: ti.math.vec3) -> Material:
        """Returns the material at point p. Can be overridden for spatially varying materials."""
        return self.material
    
    @ti.func
    def sample(self, p: ti.math.vec3) -> ti.f32:
        """Alias for SDF, providing a consistent interface for sampling fields."""
        return self.SDF(p)


    @ti.func
    def quat_inv(self, q):
        return ti.Vector([-q[0], -q[1], -q[2], q[3]])

    @ti.func
    def rotate_vector(self, v, q):
        q_xyz = ti.Vector([q[0], q[1], q[2]])
        uv = q_xyz.cross(v)
        uuv = q_xyz.cross(uv)
        return v + 2.0 * (q[3] * uv + uuv)
    
    # --- Update spatial properties ---
    @ti.func
    def translate(self, p: ti.math.vec3, translation: ti.math.vec3) -> ti.math.vec3:
        return p - translation
    
    @ti.func
    def rotate(self, p: ti.math.vec3, orientation: ti.math.vec4) -> ti.math.vec3:
        return self.rotate_vector(p, self.quat_inv(orientation))
    
    @ti.func
    def scale(self, p: ti.math.vec3, scale: ti.math.vec3) -> ti.math.vec3:
        return p * scale
    
    @ti.func
    def to_local(self, p, center, orientation):
        """Transform a world-space point into this object's local frame
        (inverse-translate then inverse-rotate). Shared by every primitive
        and lattice SDF instead of each re-deriving this inline.

        Deliberately left untyped, like rotate_vector()/quat_inv() below:
        `center`/`orientation` are Python-level ti.Vector object attributes
        (compile-time constants), not traced kernel values, and typing this
        signature as ti.math.vec3/vec4 makes Taichi reject them with a
        MatrixType mismatch even though the values are structurally
        identical. This is almost certainly why position() (to_local's
        original name, previously typed the same way) went unused despite
        implementing the exact transform every primitive re-derives inline."""
        return self.rotate_vector(p - center, self.quat_inv(orientation))
    
    # --- Boolean Operations ---
    @ti.func
    def smooth_union(self, d1: ti.f32, d2: ti.f32, k = 0) -> ti.f32:
        """
        Union (Smooth Min) of two SDFs.
        d1: Signed distance to shape 1
        d2: Signed distance to shape 2
        k: Smoothing factor (radius of the blend)
        """
        res = 0.0
        if k > 0.0:
            # Calculate interpolation factor h.
            # This maps the difference (d2 - d1) into the [0, 1] range based on k.
            h = ti.math.clamp(0.5 + 0.5 * (d2 - d1) / k, 0.0, 1.0)
            # Linear interpolation (mix) between d2 and d1.
            # The term k * h * (1.0 - h) creates the quadratic smoothing arc.
            res = ti.math.mix(d2, d1, h) - k * h * (1.0 - h)
        else:
            # Fallback to hard union (min) if k is too small
            res = ti.min(d1, d2)
        return res

    @ti.func
    def smooth_subtraction(self, d1: ti.f32, d2: ti.f32, k = 0) -> ti.f32:
        """
        Subtraction of d2 from d1.
        """
        res = 0.0
        if k > 0.0:
            # Smooth subtraction is effectively Smooth Intersection(d1, -d2).
            h = ti.math.clamp(0.5 - 0.5 * (d1 + d2) / k, 0.0, 1.0)
            res = ti.math.mix(d1, -d2, h) + k * h * (1.0 - h)
        else:
            # Fallback to hard subtraction
            res = ti.max(d1, -d2)
        return res

    @ti.func
    def smooth_intersection(self, d1: ti.f32, d2: ti.f32, k = 0) -> ti.f32:
        """
        Intersection (Smooth Max) of two SDFs.
        """
        res = 0.0
        if k > 0.0:
            h = ti.math.clamp(0.5 - 0.5 * (d2 - d1) / k, 0.0, 1.0)
            res = ti.math.mix(d2, d1, h) + k * h * (1.0 - h)
        else:
            # Fallback to hard intersection
            res = ti.max(d1, d2)
        return res
    
    @ti.func
    def partition(self, d1: ti.f32, d2: ti.f32, mask: ti.f32, k = 0) -> ti.f32:
        """
        Combines d1 and d2 based on a mask SDF.
        Where mask < 0, d1 is used.
        Where mask > 0, d2 is used.
        """
        return self.smooth_union(self.smooth_intersection(d1, mask, k), self.smooth_intersection(d2, -mask, k), k)

    _CSG_OP_NAMES = {0: "none", 1: "union", 2: "subtraction", 3: "intersection"}

    def _record_csg_sync_hazard(self, op_name: str, other: "GeometryObject") -> None:
        """Flag CSG compositions that the GPU scene format cannot represent.

        The GPU scene representation (``obj_buffer`` in SceneRenderer) stores,
        per object, exactly one base primitive + one "aux" operand + one CSG
        mode — it does not encode an arbitrary boolean tree. ``union`` /
        ``subtraction`` / ``intersection`` below overwrite ``self.csg_type`` /
        ``self.csg_other`` / ``self.csg_k`` in place, so chaining a second
        operation onto an already-composed object (e.g.
        ``a.intersection(b).subtraction(c)``) would silently discard the
        first operation once synced to the GPU — only the *last* call in the
        chain would ever be rendered. Likewise, passing an *other* that is
        itself already CSG-composed only bakes its bare base primitive into
        the aux slot, discarding whatever it was combined with.

        This only matters for objects that actually reach the GPU scene
        buffer (``Scene.sync_objects_to_gpu``); composing the ``.SDF``
        closure directly (as ``union``/``subtraction``/``intersection`` do
        below, and as callers who sample ``.SDF`` themselves rely on) stays
        correct to arbitrary depth. So rather than raising here at
        composition time — which would also reject perfectly valid deep
        ``.SDF`` compositions that are never synced to a ``Scene`` — this
        just records the hazard; ``SceneRenderer.sync_objects_to_gpu`` raises
        if it actually encounters a flagged object.
        """
        if self.csg_type != 0:
            prior = self._CSG_OP_NAMES[self.csg_type]
            self._csg_sync_error = (
                f"Cannot sync an object to the GPU scene that chained "
                f"{op_name}() onto an already-pending {prior}() — the GPU "
                f"scene format only stores one CSG operation per object, so "
                f"this second call would silently overwrite and discard the "
                f"{prior}() and its operand once synced to the renderer. "
                f"Combine into a single boolean op, or keep intermediate "
                f"results as separate scene objects instead of re-chaining "
                f"onto the same instance. (Sampling this object's composed "
                f".SDF directly, without adding it to a Scene, is unaffected "
                f"and remains correct.)"
            )
            return
        if getattr(other, 'csg_type', 0) != 0:
            other_op = self._CSG_OP_NAMES[other.csg_type]
            self._csg_sync_error = (
                f"Cannot sync an object to the GPU scene that {op_name}()'d "
                f"with an operand that is itself already CSG-composed (a "
                f"pending {other_op}()) — the GPU aux slot only stores the "
                f"operand's bare base primitive, so its own {other_op}() "
                f"would be silently dropped once synced to the renderer. "
                f"Flatten the operand to a single boolean op first, or "
                f"restructure the composition order. (Sampling this "
                f"object's composed .SDF directly, without adding it to a "
                f"Scene, is unaffected and remains correct.)"
            )

    # --- SDF IR ---

    def to_ir(self) -> "_irn.Node":
        """This object's SDF as an IR tree (fluidform.ir), read from its
        current attributes. Parts the IR can't describe yet are `Native`
        nodes wrapping the Taichi function that computes them."""
        return self._ir_snapshot()()

    def evaluate(self, points, backend: str = "numpy"):
        """Signed distance at each row of ``points`` (shape (N, 3)), without
        Taichi: through the IR on NumPy (float64) or, with
        ``backend="wgsl"``, on the GPU through wgpu. Raises for an object
        with a ``Native`` part (a user ``direct_sdf`` class), which only
        Taichi can evaluate."""
        from .ir import nodes as _n
        tree = self.to_ir()
        if any(isinstance(nd, _n.Native) for nd in _n.walk(tree)):
            raise NotImplementedError(
                f"{type(self).__name__} has a Native (Taichi-only) part; "
                "describe it with IR nodes (Docs/DIRECT_SDF_TO_IR.md) to evaluate it here")
        if backend == "numpy":
            from .ir import numpy_eval
            return numpy_eval.evaluate(tree, points)
        if backend == "wgsl":
            from .ir import wgsl_run
            return wgsl_run.compile(tree).evaluate(points)
        raise ValueError(f"backend must be 'numpy' or 'wgsl', got {backend!r}")

    def _ir_state(self):
        """(native base, ops) for the SDF as composed right now."""
        current = vars(self).get("SDF")
        if current is None:
            # The class SDF, whatever ops are left over: undo resets an
            # object with `del obj.SDF` (SceneRenderer's snapshot restore).
            return None, ()
        if current is not self._ir_sdf_func:
            # A closure operator wrapped whatever was here: it is the base.
            return current, ()
        return self._ir_native, tuple(self._ir_ops)

    def _ir_snapshot(self):
        """A builder for the tree as composed *now*, like the `base_sdf` a
        closure operator captures: later operators on this object don't
        change it, but attributes are read when it's called (at kernel trace
        time, when the closures read them too)."""
        return self._ir_builder(*self._ir_state())

    def _ir_builder(self, native, ops):
        def build():
            from .ir import from_objects
            node = _irn.Native(native) if native is not None else from_objects.primitive(self)
            for op in ops:
                node = op(node)
            return node
        return build

    @staticmethod
    def _ir_operand(other):
        """Builder for a CSG operand's tree, captured at composition time."""
        if isinstance(other, GeometryObject):
            from .ir import from_objects
            from_objects.prepare(other)  # its tree is built at kernel trace time
            return other._ir_snapshot()
        sdf = other.SDF
        return lambda: _irn.Native(sdf)

    def _ir_pivot(self):
        """Pivot for twist/shear, like `_warp_center`: `center`, or the origin."""
        if hasattr(self, "center"):
            return tuple(float(v) for v in self.center)
        return (0.0, 0.0, 0.0)

    def _ir_built(self) -> bool:
        """Whether `.SDF` is the function lowered from `to_ir()`."""
        sdf = vars(self).get("SDF")
        return sdf is not None and sdf is self._ir_sdf_func

    def _ir_gpu_csg(self) -> bool:
        """Whether the renderer's obj_buffer CSG slot (this object's class
        SDF composed with one bare operand) describes this object exactly:
        a single CSG op, nothing before or after it."""
        native, ops = self._ir_state()
        return native is None and len(ops) == 1 and getattr(ops[0], "gpu_csg", False)

    def _ir_renders_whole(self) -> bool:
        """Whether the renderer should evaluate this object's IR-built `.SDF`
        as a whole (type_id 33) rather than through the obj_buffer CSG slot,
        because the slot can't express it: CSG followed by a warp, chained
        CSG, an operand that is itself CSG-composed. Those used to render
        the slot's base ∘ operand only, dropping the rest."""
        return self._ir_built() and not (self.csg_type != 0 and self._ir_gpu_csg())

    def _ir_bounds(self):
        """World (lo, hi) of the solid, proven from `to_ir()`, when the
        renderer evaluates this IR-built SDF as a whole; else None."""
        if not self._ir_renders_whole():
            return None
        from .ir import analysis
        b = analysis.bounds(self.to_ir())
        if b is None:
            return None
        lo, hi = tuple(float(v) for v in b[0]), tuple(float(v) for v in b[1])
        if not all(math.isfinite(v) for v in lo + hi) or any(a >= c for a, c in zip(lo, hi)):
            return None
        return lo, hi

    @staticmethod
    def _ir_csg_op(other, fn):
        """Mark a CSG op the obj_buffer slot can hold: a bare operand."""
        fn.gpu_csg = getattr(other, "csg_type", 0) == 0
        return fn

    def _ir_record(self, op) -> bool:
        """Compose `op` (a function: base node -> node) onto this object's SDF.

        Returns False, changing nothing, when IR routing is off: the caller
        then builds its closure as before.
        """
        if not _ir.routing_enabled():
            return False
        from .ir import from_objects
        from_objects.prepare(self)
        native, ops = self._ir_state()
        self._ir_native, self._ir_ops = native, ops + (op,)
        # Not _ir_snapshot(): self.SDF still holds what op wraps until below.
        build = self._ir_builder(self._ir_native, self._ir_ops)

        @ti.func
        def ir_sdf(p: ti.math.vec3) -> ti.f32:
            return ti.static(_irt.lower_constant(build()))(p)

        self._ir_sdf_func = ir_sdf
        self.SDF = ir_sdf
        return True

    def union(self, other: "GeometryObject", k: float = 0.1) -> "GeometryObject":
        """Return self modified to be the smooth union of self and *other*.

        Parameters
        ----------
        other : GeometryObject — the shape to merge with.
        k     : float — blend radius. Defaults to 0.1 (a small visible fillet);
                pass 0 for the hard min(d1, d2) fallback, or a larger value for
                a more pronounced blend.
        """
        self._record_csg_sync_hazard("union", other)
        self.csg_type = 1
        self.csg_other = other
        self.csg_k = k
        operand, k_ = self._ir_operand(other), float(k)
        if self._ir_record(self._ir_csg_op(other, lambda base: _irn.Union(base, operand(), k_))):
            return self
        base_sdf = self.SDF
        other_sdf = other.SDF
        @ti.func
        def new_sdf(p: ti.math.vec3) -> ti.f32:
            return self.smooth_union(base_sdf(p), other_sdf(p), k)
        self.SDF = new_sdf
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
        self._record_csg_sync_hazard("subtraction", other)
        self.csg_type = 2
        self.csg_other = other
        self.csg_k = k
        operand, k_ = self._ir_operand(other), float(k)
        if self._ir_record(self._ir_csg_op(other, lambda base: _irn.Subtract(base, operand(), k_))):
            return self
        base_sdf = self.SDF
        other_sdf = other.SDF
        @ti.func
        def new_sdf(p: ti.math.vec3) -> ti.f32:
            return self.smooth_subtraction(base_sdf(p), other_sdf(p), k)
        self.SDF = new_sdf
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
        self._record_csg_sync_hazard("intersection", other)
        self.csg_type = 3
        self.csg_other = other
        self.csg_k = k
        operand, k_ = self._ir_operand(other), float(k)
        if self._ir_record(self._ir_csg_op(other, lambda base: _irn.Intersect(base, operand(), k_))):
            return self
        base_sdf = self.SDF
        other_sdf = other.SDF
        @ti.func
        def new_sdf(p: ti.math.vec3) -> ti.f32:
            return self.smooth_intersection(base_sdf(p), other_sdf(p), k)
        self.SDF = new_sdf
        return self

    # --- Noise & Displacement ---
    @ti.func
    def hash13(self, p):
        p3 = ti.math.fract(p * 0.1031)
        p3 += p3.dot(p3.yzx + 33.33)
        return ti.math.fract((p3.x + p3.y) * p3.z)

    @ti.func
    def noise(self, p):
        i = ti.floor(p)
        f = ti.math.fract(p)
        f = f * f * (3.0 - 2.0 * f)
        
        return ti.math.mix(
            ti.math.mix(
                ti.math.mix(self.hash13(i + ti.Vector([0, 0, 0])), self.hash13(i + ti.Vector([1, 0, 0])), f.x),
                ti.math.mix(self.hash13(i + ti.Vector([0, 1, 0])), self.hash13(i + ti.Vector([1, 1, 0])), f.x),
                f.y
            ),
            ti.math.mix(
                ti.math.mix(self.hash13(i + ti.Vector([0, 0, 1])), self.hash13(i + ti.Vector([1, 0, 1])), f.x),
                ti.math.mix(self.hash13(i + ti.Vector([0, 1, 1])), self.hash13(i + ti.Vector([1, 1, 1])), f.x),
                f.y
            ),
            f.z
        )

    @ti.func
    def fbm(self, p, octaves):
        val = 0.0
        amp = 1.0
        freq = 1.0
        for i in range(octaves):
            val += amp * self.noise(p * freq)
            freq *= 2.0
            amp *= 0.5
        return val

    # --- Surface Modulators ---

    @ti.func
    def roughen(self, p: ti.math.vec3, d: ti.f32, scale: ti.f32 = 1.0, magnitude: ti.f32 = 0.1, octaves: int = 4) -> ti.f32:
        return d + self.fbm(p * scale, octaves) * magnitude
    
    def surface_roughen(self, scale: float = 1.0, magnitude: float = 0.1, octaves: int = 4) -> "GeometryObject":
        """Apply procedural fBm roughness displacement to the surface.

        Parameters
        ----------
        scale     : float — spatial frequency of the noise.
        magnitude : float — peak displacement amplitude (world units).
        octaves   : int   — number of noise octaves; higher = finer detail.
        """
        scale_, magnitude_, octaves_ = float(scale), float(magnitude), int(octaves)
        if self._ir_record(lambda base: _irn.Roughen(base, scale_, magnitude_, float(octaves_))):
            return self
        base_sdf = self.SDF
        @ti.func
        def new_sdf(p: ti.math.vec3) -> ti.f32:
            d = base_sdf(p)
            return self.roughen(p, d, scale, magnitude, octaves)
        self.SDF = new_sdf
        return self
    
    @ti.func
    def get_bump_offset(self, p: ti.math.vec3, strength: ti.f32, scale: ti.f32) -> ti.math.vec3:
        """
        Calculates a normal perturbation based on a noise gradient.
        Add this to your existing normal in the render_kernel.
        """
        eps = 0.01
        # Gradient of the noise function
        nx = self.noise((p + ti.Vector([eps, 0, 0])) * scale) - self.noise((p - ti.Vector([eps, 0, 0])) * scale)
        ny = self.noise((p + ti.Vector([0, eps, 0])) * scale) - self.noise((p - ti.Vector([0, eps, 0])) * scale)
        nz = self.noise((p + ti.Vector([0, 0, eps])) * scale) - self.noise((p - ti.Vector([0, 0, eps])) * scale)
        return ti.Vector([nx, ny, nz]) * (strength / (2.0 * eps))

    @ti.func
    def pattern_checkered(self, p: ti.math.vec3, scale: ti.f32) -> ti.f32:
        """Returns 0 or 1 in a 3D grid pattern."""
        s = ti.floor(p * scale)
        return ti.math.mod(s.x + s.y + s.z, 2.0)

    @ti.func
    def pattern_voronoi(self, p: ti.math.vec3):
        """Standard Voronoi distance for 'hammered metal' or 'cellular' looks."""
        i = ti.floor(p)
        f = ti.math.fract(p)
        min_dist = 1.0
        for x in range(-1, 2):
            for y in range(-1, 2):
                for z in range(-1, 2):
                    neighbor = ti.Vector([float(x), float(y), float(z)])
                    point = self.hash13(i + neighbor)
                    diff = neighbor + point - f
                    dist = diff.norm()
                    min_dist = ti.min(min_dist, dist)
        return min_dist

    # --- Transformations ---
    @ti.func
    def shear(self, p: ti.math.vec3, k_xy: ti.f32, k_xz: ti.f32, k_yx: ti.f32, k_yz: ti.f32, k_zx: ti.f32, k_zy: ti.f32) -> ti.math.vec3:
        """
        Shear transformation.
        """
        return ti.Vector([
            p.x + p.y * k_xy + p.z * k_xz,
            p.y + p.x * k_yx + p.z * k_yz,
            p.z + p.x * k_zx + p.y * k_zy
        ])

    @ti.func
    def twist(self, p: ti.math.vec3, k: ti.f32, axis: int = 1) -> ti.math.vec3:
        """
        Twist space along an axis.
        axis: 0=X, 1=Y, 2=Z
        """
        q = p
        if axis == 0:
            c, s = ti.cos(k * p.x), ti.sin(k * p.x)
            q = ti.Vector([p.x, c * p.y - s * p.z, s * p.y + c * p.z])
        elif axis == 1:
            c, s = ti.cos(k * p.y), ti.sin(k * p.y)
            q = ti.Vector([c * p.x - s * p.z, p.y, s * p.x + c * p.z])
        else:
            c, s = ti.cos(k * p.z), ti.sin(k * p.z)
            q = ti.Vector([c * p.x - s * p.y, s * p.x + c * p.y, p.z])
        return q

    @ti.func
    def bend(self, p: ti.math.vec3, k: ti.f32) -> ti.math.vec3:
        """
        Bend space about the Z axis so a bar along X becomes an arc in the XY plane.

        k is the curvature (1/radius). The centre of curvature sits at
        (0, 1/k, 0): a straight bar along X through the origin curves toward +Y
        for k > 0 and toward -Y for k < 0. The mapping is the exact polar
        inverse (query point -> straight-space point): the radial distance from
        the centre gives y, the polar angle times the radius gives arc length
        x, and z is untouched. Valid for bar half-lengths below pi/|k|; past
        that the angle wraps. Pair with `bend_lipschitz` to keep the SDF a
        valid distance bound on the concave side.
        """
        res = p
        if ti.abs(k) > 1e-6:
            kk = ti.select(ti.abs(k) > 1e-6, k, 1.0)  # keep the dead branch division-safe
            s = 1.0 if kk > 0.0 else -1.0
            vx = p.x
            vy = p.y - 1.0 / kk
            r = ti.sqrt(vx * vx + vy * vy)
            res = ti.Vector([ti.atan2(vx, -s * vy) / ti.abs(kk), 1.0 / kk - s * r, p.z])
        return res

    @ti.func
    def bend_lipschitz(self, p: ti.math.vec3, k: ti.f32) -> ti.f32:
        """
        Distance scale for `bend`: world distance along the arc is r/R of the
        straight-space distance, so inside the bend (r < R) the evaluated SDF
        overestimates. Multiplying by min(1, r*|k|) restores a conservative
        bound; floored at 0.25 so the field never collapses to zero near the
        centre of curvature (where there is no geometry anyway). Beyond the
        bar's end caps the arc-length x slightly overestimates the chord
        distance (a few %), which sphere tracing tolerates.
        """
        f = 1.0
        if ti.abs(k) > 1e-6:
            kk = ti.select(ti.abs(k) > 1e-6, k, 1.0)
            r = ti.sqrt(p.x * p.x + (p.y - 1.0 / kk) * (p.y - 1.0 / kk))
            f = ti.math.clamp(r * ti.abs(kk), 0.25, 1.0)
        return f

    @ti.func
    def warp_affine(self, p: ti.math.vec3, matrix: ti.math.mat4) -> ti.math.vec3:
        """
        Apply an affine transformation matrix.
        Note: For SDFs, pass the inverse transformation matrix.
        """
        v = ti.Vector([p.x, p.y, p.z, 1.0])
        res = matrix @ v
        return ti.Vector([res.x, res.y, res.z])

    # --- Patterns ---
    @ti.func
    def pattern_linear(self, p: ti.math.vec3, direction: ti.math.vec3, spacing: ti.f32, count: ti.i32) -> ti.math.vec3:
        """
        Repeat along a direction vector.
        """
        dir_n = direction.normalized()
        dist = p.dot(dir_n)
        idx = ti.round(dist / spacing)
        # Copies run floor(-(count-1)/2) .. floor((count-1)/2): `count` of them,
        # centred for odd counts and one extra on the negative side for even
        # ones. (Integer `//` truncates in Taichi, which dropped a copy.)
        c = ti.cast(count, ti.f32)
        idx = ti.math.clamp(idx, ti.floor(-(c - 1.0) / 2.0), ti.floor((c - 1.0) / 2.0))
        return p - dir_n * (idx * spacing)

    @ti.func
    def pattern_grid(self, p: ti.math.vec3, spacing: ti.math.vec3, count: ti.math.vec3) -> ti.math.vec3:
        """
        Rectangular grid pattern.
        """
        idx = ti.round(p / spacing)
        lim = (count - 1) / 2
        idx = ti.Vector([
            ti.math.clamp(idx.x, -lim.x, lim.x),
            ti.math.clamp(idx.y, -lim.y, lim.y),
            ti.math.clamp(idx.z, -lim.z, lim.z)
        ])
        return p - spacing * idx

    @ti.func
    def pattern_circular(self, p: ti.math.vec3, count: ti.f32) -> ti.math.vec3:
        """
        Circular repetition around Y axis.
        """
        r = ti.Vector([p.x, p.z]).norm()
        angle = ti.atan2(p.z, p.x)
        sector = 2.0 * math.pi / count
        idx = ti.floor(angle / sector + 0.5)
        angle = angle - idx * sector
        s, c = ti.sin(angle), ti.cos(angle)
        return ti.Vector([r * c, p.y, r * s])

    # --- Additional Operation ---

    @ti.func
    def offset(self, d: ti.f32, k: ti.f32) -> ti.f32:
        """
        Applies an offset to the SDF.
        This operation rounds the corners of the shape by subtracting k.
        """
        return d - k

    @ti.func
    def is_outside_box(self, p, center, bounds):
        d = ti.abs(p - center) - bounds
        return d.x > 0 or d.y > 0 or d.z > 0

    @ti.func
    def mix_materials(self, m1: Material, m2: Material, h: ti.f32) -> Material:
        return Material(
            color=ti.math.mix(m1.color, m2.color, h),
            alpha=ti.math.mix(m1.alpha, m2.alpha, h),
            metallic=ti.math.mix(m1.metallic, m2.metallic, h),
            roughness=ti.math.mix(m1.roughness, m2.roughness, h),
            ior=ti.math.mix(m1.ior, m2.ior, h),
            diffusivity=ti.math.mix(m1.diffusivity, m2.diffusivity, h),
            emissivity=ti.math.mix(m1.emissivity, m2.emissivity, h),
            radiance=ti.math.mix(m1.radiance, m2.radiance, h)
        )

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
        cx = int(count_x) // 2 if count_x is not None else -1   # -1 = infinite
        cy = int(count_y) // 2 if count_y is not None else -1
        cz = int(count_z) // 2 if count_z is not None else -1

        if self._ir_record(lambda base: _irn.Tile(base, (px, py, pz), (float(cx), float(cy), float(cz)))):
            return self
        base_sdf = self.SDF

        @ti.func
        def new_sdf(p: ti.math.vec3) -> ti.f32:
            q = p
            if px > 0.0:
                rx = ti.math.fract(p.x / px + 0.5) - 0.5
                if cx >= 0:
                    rx = p.x / px
                    rx = rx - ti.math.clamp(ti.round(rx), float(-cx), float(cx))
                q = ti.Vector([rx * px, q.y, q.z])
            if py > 0.0:
                ry = ti.math.fract(p.y / py + 0.5) - 0.5
                if cy >= 0:
                    ry = p.y / py
                    ry = ry - ti.math.clamp(ti.round(ry), float(-cy), float(cy))
                q = ti.Vector([q.x, ry * py, q.z])
            if pz > 0.0:
                rz = ti.math.fract(p.z / pz + 0.5) - 0.5
                if cz >= 0:
                    rz = p.z / pz
                    rz = rz - ti.math.clamp(ti.round(rz), float(-cz), float(cz))
                q = ti.Vector([q.x, q.y, rz * pz])
            return base_sdf(q)

        self.SDF = new_sdf
        return self

    # ── Python wrappers for domain-warp @ti.func operators ─────────────────────
    # The @ti.func versions above (twist/bend/shear/pattern_*) are only
    # reachable from hand-written SDF closures — there was no way to call them
    # from user code, unlike tile()/surface_roughen(). These wrap the same
    # operators as SDF-closure transforms (mirrors tile()'s pattern) under an
    # `apply_` prefix so they don't shadow the @ti.func of the same name.

    @property
    def _warp_center(self):
        """Compile-time pivot for apply_twist/bend/shear: a @ti.func returning
        the object's current `center` (live, so moving the object moves the
        warp), or the world origin for objects without one."""
        if hasattr(self, "center"):
            @ti.func
            def c():
                return ti.Vector([self.center[0], self.center[1], self.center[2]])
        else:
            @ti.func
            def c():
                return ti.Vector([0.0, 0.0, 0.0])
        return c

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
        if self._ir_record(lambda base: _irn.Twist(base, k_, self._ir_pivot(), axis_)):
            return self
        base_sdf = self.SDF
        c = self._warp_center
        @ti.func
        def new_sdf(p: ti.math.vec3) -> ti.f32:
            return base_sdf(self.twist(p - c(), k_, axis_) + c())
        self.SDF = new_sdf
        return self

    def apply_bend(self, k: float) -> "GeometryObject":
        """Bend the object so a bar along X becomes an arc in the XY plane.

        The centre of curvature is at (0, 1/k) relative to the object's
        centre: for k > 0 the ends of an X-aligned bar curve toward +Y.

        Parameters
        ----------
        k : float — curvature (1/radius of the bend); 0 leaves the shape flat.
            Keep the object's half-length along X below pi/|k|.

        Warp pivot: like twist/shear, bend is about the object's own `center`
        (when it has one) using world-aligned axes, so moving the object moves
        its bend; objects without a `center` warp about the world origin.
        """
        k_ = float(k)
        if self._ir_record(lambda base: _irn.Bend(base, k_, self._ir_pivot())):
            return self
        base_sdf = self.SDF
        c = self._warp_center
        @ti.func
        def new_sdf(p: ti.math.vec3) -> ti.f32:
            q = p - c()
            return base_sdf(self.bend(q, k_) + c()) * self.bend_lipschitz(q, k_)
        self.SDF = new_sdf
        return self

    def apply_shear(self, k_xy: float = 0.0, k_xz: float = 0.0, k_yx: float = 0.0,
                     k_yz: float = 0.0, k_zx: float = 0.0, k_zy: float = 0.0) -> "GeometryObject":
        """Shear space before evaluating the SDF. Each k_ab offsets axis a by
        k_ab * (coordinate b). Shears about the object's own `center` (world
        axes), like twist and bend."""
        a, b, c, d, e, f = float(k_xy), float(k_xz), float(k_yx), float(k_yz), float(k_zx), float(k_zy)
        if self._ir_record(lambda base: _irn.Shear(base, (a, b, c, d, e, f), self._ir_pivot())):
            return self
        base_sdf = self.SDF
        cen = self._warp_center
        @ti.func
        def new_sdf(p: ti.math.vec3) -> ti.f32:
            return base_sdf(self.shear(p - cen(), a, b, c, d, e, f) + cen())
        self.SDF = new_sdf
        return self

    def apply_pattern_linear(self, direction: Tuple[float, float, float],
                              spacing: float, count: int) -> "GeometryObject":
        """Repeat this object along a direction vector, `count` copies spaced
        `spacing` apart (finite — unlike tile(), which repeats infinitely)."""
        dir_t = (float(direction[0]), float(direction[1]), float(direction[2]))
        spacing_ = float(spacing)
        count_ = int(count)
        if self._ir_record(lambda base: _irn.PatternLinear(base, dir_t, spacing_, float(count_))):
            return self
        base_sdf = self.SDF
        dir_v = ti.Vector(dir_t)
        @ti.func
        def new_sdf(p: ti.math.vec3) -> ti.f32:
            return base_sdf(self.pattern_linear(p, dir_v, spacing_, count_))
        self.SDF = new_sdf
        return self

    def apply_pattern_grid(self, spacing: Tuple[float, float, float],
                            count: Tuple[int, int, int]) -> "GeometryObject":
        """Repeat this object on a finite rectangular grid."""
        sp_t = (float(spacing[0]), float(spacing[1]), float(spacing[2]))
        cnt_t = (float(count[0]), float(count[1]), float(count[2]))
        if self._ir_record(lambda base: _irn.PatternGrid(base, sp_t, cnt_t)):
            return self
        base_sdf = self.SDF
        spacing_v = ti.Vector(sp_t)
        count_v = ti.Vector(cnt_t)
        @ti.func
        def new_sdf(p: ti.math.vec3) -> ti.f32:
            return base_sdf(self.pattern_grid(p, spacing_v, count_v))
        self.SDF = new_sdf
        return self

    def apply_pattern_circular(self, count: int) -> "GeometryObject":
        """Repeat this object `count` times around the Y axis."""
        count_ = float(count)
        if self._ir_record(lambda base: _irn.PatternCircular(base, count_)):
            return self
        base_sdf = self.SDF
        @ti.func
        def new_sdf(p: ti.math.vec3) -> ti.f32:
            return base_sdf(self.pattern_circular(p, count_))
        self.SDF = new_sdf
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
        if self._ir_record(lambda base: _irn.Shell(base, 0.0)):
            return self
        base_sdf = self.SDF
        @ti.func
        def new_sdf(p: ti.math.vec3) -> ti.f32:
            return ti.abs(base_sdf(p))
        self.SDF = new_sdf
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
        if self._ir_record(lambda base: _irn.Shell(base, half_t)):
            return self
        base_sdf = self.SDF
        @ti.func
        def new_sdf(p: ti.math.vec3) -> ti.f32:
            return ti.abs(base_sdf(p)) - half_t
        self.SDF = new_sdf
        return self