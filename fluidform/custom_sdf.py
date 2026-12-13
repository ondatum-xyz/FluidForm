"""Your own shape, without Taichi: a formula written twice (WGSL and NumPy).

A subclass of :class:`CustomSDF` supplies the formula as WGSL text for the GPU
renderer and as a NumPy function for everything that runs on the CPU (the grid
bake of small scenes, ``closest_point``, ``evaluate``, the STL export). The
object becomes one :class:`~fluidform.ir.nodes.Custom` node, so IR operators
(``apply_twist``, ``union``, ``tile``, ...) compose on top of it, and it is
drawn exactly, not from a baked grid.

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

    WGSL = None                # str: the body of fn(p: vec3<f32>) -> f32, with ``k``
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

    def sdf_numpy(self, p, k):
        """The formula in NumPy: ``p`` (N, 3) float64 in the object's frame, ``k`` the
        params; N distances."""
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
        if not isinstance(self.WGSL, str):
            raise TypeError(f"{type(self).__name__}.WGSL must be a WGSL string")
        cls = type(self)
        fn = cls.sdf_numpy.__get__(self, cls)
        b = self.sdf_bounds()
        ins = tuple(x if isinstance(x, n.Node) else x.to_ir() for x in self.sdf_inputs())
        return n.Custom(self.WGSL, fn, tuple(self.sdf_params()), self.HELPERS,
                        None if b is None else (tuple(map(float, b[0])), tuple(map(float, b[1]))),
                        self.LIPSCHITZ, bool(self.EXACT), ins)
