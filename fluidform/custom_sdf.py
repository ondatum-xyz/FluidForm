"""Your own shape: a formula written once in Python, or twice (WGSL and NumPy).

A subclass of :class:`CustomSDF` supplies the formula. The GPU renderer needs
it as WGSL and everything that runs on the CPU (the grid bake of small scenes,
``closest_point``, ``evaluate``, the STL export) needs it in NumPy. The object
becomes one :class:`~fluidform.ir.nodes.Custom` node, so IR operators
(``apply_twist``, ``union``, ``tile``, ...) compose on top of it, and it is
drawn exactly, not from a baked grid.

**Once, in Python.** Define ``sdf_formula(self, p, k)`` with the functions of
:mod:`fluidform.formula`. The one function runs on NumPy arrays and is traced
into the WGSL, so the two cannot disagree:

    from fluidform.formula import length, max

    class Washer(CustomSDF):
        def __init__(self, outer, inner, height, **kw):
            super().__init__(**kw)
            self.outer, self.inner, self.height = outer, inner, height

        def sdf_params(self):
            return (self.outer, self.inner, self.height)

        def sdf_formula(self, p, k):
            r = length(p.xz)
            return max(max(r - k[0], k[1] - r), abs(p.y) - k[2] * 0.5)

        def sdf_bounds(self):
            return (-self.outer, -self.height / 2, -self.outer), (self.outer, self.height / 2, self.outer)

``p`` is the point in the object's own frame (``p.x``, ``p.xz`` ...) and ``k``
the tuple of ``sdf_params()``. A choice that depends on the point or on ``k``
is ``select(if_false, if_true, condition)``; a Python ``if`` there raises an
error that says so. Anything else the function reads, an attribute of the
object or a loop count, is a plain Python value: it is baked into the WGSL, so
changing it recompiles, where changing a parameter does not. Inputs
(``sdf_inputs()``) arrive as extra arguments, each a function of a point:
``def sdf_formula(self, p, k, mesh): d = mesh(p) ...``.

**Twice, as WGSL and NumPy**, for a formula the Python form can't express (a
loop whose count depends on the point, say):

    class Washer(CustomSDF):
        HELPERS = '''
        fn PFX_cyl(q: vec3<f32>, r: f32, hh: f32) -> f32 {
            let d = abs(vec2<f32>(length(q.xz), q.y)) - vec2<f32>(r, hh);
            return min(max(d.x, d.y), 0.0) + length(max(d, vec2<f32>(0.0)));
        }'''
        WGSL = "return max(PFX_cyl(p, k[0], k[2] * 0.5), -PFX_cyl(p, k[1], k[2]));"

        def __init__(self, outer, inner, height, **kw):
            super().__init__(**kw)
            self.outer, self.inner, self.height = outer, inner, height

        def sdf_params(self):
            return (self.outer, self.inner, self.height)

        def sdf_numpy(self, p, k):
            ...   # the same formula; p is (N, 3), k the params; return (N,)

        def sdf_bounds(self):
            return (-self.outer, -self.height / 2, -self.outer), (self.outer, self.height / 2, self.outer)

In the WGSL body ``p`` is the point in the object's own frame (``center`` and
``orientation`` are applied for you) and ``k`` is ``array<f32, N>`` of
``sdf_params()``; ``PFX_`` in ``WGSL`` and ``HELPERS`` becomes a prefix unique to
the object, so helper functions never clash. Parameters are live (change an
attribute and the next frame shows it, nothing recompiles); the text is the
structure.

A formula can also read other shapes' distances: ``sdf_inputs()`` returns them
(GeometryObjects or IR nodes, in this object's frame), the WGSL calls
``PFX_in0(q)``, ``PFX_in1(q)``, ... and ``sdf_numpy(p, k, in0, in1, ...)`` gets
one function per input, mapping (M, 3) points to M distances. A gyroid skinned
inside an imported mesh, say:

    class SkinnedGyroid(CustomSDF):
        WGSL = '''
        let d = PFX_in0(p);
        let g = sin(p.x) * cos(p.y) + sin(p.y) * cos(p.z) + sin(p.z) * cos(p.x);
        return max(max(d, -(d + k[0])), abs(g) - 0.3);'''

        def __init__(self, mesh, skin, **kw):
            super().__init__(**kw)
            self.mesh, self.skin = mesh, skin

        def sdf_inputs(self):
            return (self.mesh,)

        def sdf_params(self):
            return (self.skin,)

        def sdf_numpy(self, p, k, mesh):
            d = mesh(p)
            ...   # the same formula

Large CPU evaluations (grid bakes and meshing without a GPU, ``evaluate`` on
many points) run library shapes in chunks on a few threads
(``fluidform.cpu_parallel``). ``sdf_numpy`` is your code and may keep state
between calls, so a scene holding a ``CustomSDF`` is evaluated on one thread
unless the class sets ``THREAD_SAFE = True``: do that when ``sdf_numpy`` only
reads its inputs and attributes (plain NumPy on its arguments is), and the
evaluation gets the same 1.5-1.8x as the library's shapes, with the same result.

Docs/DIRECT_SDF_TO_IR.md has the details.
"""
from .geometry_object import GeometryObject


class CustomSDF(GeometryObject):
    """Base class for a shape written as WGSL plus NumPy; see the module doc."""

    direct_sdf = False         # bounded by aabb_hint (sdf_bounds), like a library primitive

    WGSL = None                # str: the body of fn(p: vec3<f32>) -> f32, with ``k`` (or define sdf_formula)
    HELPERS = ""               # str: WGSL declared before it
    LIPSCHITZ = None           # an upper bound on |grad|, or None if unknown
    EXACT = False              # True if the field is the true distance outside the solid
    THREAD_SAFE = False        # True if sdf_numpy may run on several threads at once (no shared state)

    def __init__(self, center=(0.0, 0.0, 0.0), **kwargs):
        super().__init__(**kwargs)
        self.center = center

    # -- what a subclass provides ------------------------------------------------

    def sdf_params(self):
        """The numbers the formula reads, as a tuple (``k`` in WGSL and NumPy)."""
        return ()

    def sdf_formula(self, p, k, *inputs):
        """The formula, once, written with :mod:`fluidform.formula`: ``p`` the point
        in the object's frame, ``k`` the params, then one function per input
        (point -> distance). Runs on NumPy and is traced into the WGSL. Define this,
        or ``WGSL`` and ``sdf_numpy``."""
        raise NotImplementedError(f"{type(self).__name__}.sdf_formula is not defined")

    def sdf_numpy(self, p, k):
        """The formula in NumPy: ``p`` (N, 3) float64 in the object's frame, ``k`` the
        params; N distances. Needed with ``WGSL``; ``sdf_formula`` replaces both."""
        raise NotImplementedError(f"{type(self).__name__}.sdf_numpy is not defined")

    def sdf_bounds(self):
        """((lo), (hi)) of the solid in the object's frame, or None if unbounded."""
        return None

    def sdf_inputs(self):
        """Shapes whose distances the formula reads (``PFX_in0`` ... in WGSL, extra
        arguments to ``sdf_numpy``): GeometryObjects or IR nodes, in this object's
        frame. An object's own placement applies, so for this object centred at the
        origin and unrotated, its frame is the world's."""
        return ()

    # -- the glue ------------------------------------------------------------------

    def aabb_hint(self):
        return self.sdf_bounds()

    def custom_ir(self):
        """The ``ir.Custom`` node for the solid, in the local frame."""
        from .ir import nodes as n
        cls = type(self)
        params = tuple(self.sdf_params())
        b = self.sdf_bounds()
        ins = tuple(x if isinstance(x, n.Node) else x.to_ir() for x in self.sdf_inputs())
        traced = cls.sdf_formula is not CustomSDF.sdf_formula
        if traced and self.WGSL is not None:
            raise TypeError(f"{cls.__name__} defines both sdf_formula and WGSL: give the formula one way")
        if traced:
            wgsl, fn = self._traced_formula(len(params), len(ins))
        elif isinstance(self.WGSL, str):
            wgsl, fn = self.WGSL, cls.sdf_numpy.__get__(self, cls)
        else:
            raise TypeError(f"{cls.__name__} has no formula: define sdf_formula(self, p, k), "
                            f"or WGSL (a string) and sdf_numpy")
        return n.Custom(wgsl, fn, params, self.HELPERS,
                        None if b is None else (tuple(map(float, b[0])), tuple(map(float, b[1]))),
                        self.LIPSCHITZ, bool(self.EXACT), ins)

    def _traced_formula(self, n_params, n_inputs):
        """``(WGSL body, NumPy function)`` of ``sdf_formula``. The trace runs on every
        call, so a changed attribute the formula reads gives new text (a recompile);
        the NumPy function is one object per instance, so unchanged text is an
        unchanged node."""
        from .ir import formula
        try:
            wgsl = formula.custom_body(self.sdf_formula, n_params, n_inputs)
        except formula.TraceError as e:
            raise formula.TraceError(f"{type(self).__name__}.sdf_formula: {e}") from None
        fn = self.__dict__.get("_sdf_formula_numpy")
        if fn is None:
            fn = self.__dict__["_sdf_formula_numpy"] = formula.custom_numpy(
                lambda p, k, *ins: self.sdf_formula(p, k, *ins))
            fn.__qualname__ = f"{type(self).__qualname__}.sdf_formula"
        return wgsl, fn
