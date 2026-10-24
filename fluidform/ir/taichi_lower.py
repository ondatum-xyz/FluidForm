"""Lower an SDF IR tree to Taichi.

``compile(node)`` returns a :class:`Program`: a ``@ti.func`` for the
whole tree, plus a kernel that evaluates it at a batch of points. The tree's
*structure* (node types and STATIC fields) is baked into the generated
code; every PARAM is read from the program's parameter field at run time.
Programs are cached by :func:`nodes.structural_key`, so changing a radius,
a blend or a twist rate reuses the compiled kernel and only rewrites the
parameter field, where the existing closure API re-traces and recompiles.

This is the first backend: it lets the IR replace closure tracing while
FluidForm still runs on Taichi. A WGSL or Slang backend would implement the
same per-node rules as text emitters.

No ``from __future__ import annotations`` here: Taichi needs real
annotation objects on ``@ti.func`` arguments, not strings.
"""
import numpy as np
import taichi as ti

from .. import _runtime
from . import nodes as n

_cache: dict[tuple, "Program"] = {}


class Program:
    """A compiled tree structure. Re-use with :meth:`set_params`.

    ``specialize=True`` bakes the PARAM values into the code as constants
    instead: faster to evaluate (the compiler can fold them), but every
    value change is a new program and a new compile, as with closures.
    """

    def __init__(self, node: n.Node, specialize: bool = False):
        _runtime.ensure_init()
        self.specialize = specialize
        self.key = n.structural_key(node)
        values = n.param_values(node)
        self.n_params = len(values)
        if specialize:
            self.key = (self.key, tuple(values))
            self.params = tuple(values)  # indexed at trace time: constants
        else:
            self.params = ti.field(ti.f32, shape=max(self.n_params, 1))
        f, used = _lower(node, self.params, 0)
        self.sdf = _bind(f, 0)
        assert used == self.n_params
        sdf = self.sdf

        @ti.kernel
        def _evaluate(pts: ti.types.ndarray(dtype=ti.math.vec3, ndim=1),
                      out: ti.types.ndarray(dtype=ti.f32, ndim=1)):
            for i in range(pts.shape[0]):
                out[i] = sdf(pts[i])

        self._kernel = _evaluate
        self.set_params(node)

    def set_params(self, node: n.Node) -> None:
        """Load ``node``'s PARAMs. It must have this program's structure."""
        if self.specialize:
            if (n.structural_key(node), tuple(n.param_values(node))) != self.key:
                raise ValueError("a specialized program's values are fixed; use compile()")
            return
        if n.structural_key(node) != self.key:
            raise ValueError("node has a different structure; use compile()")
        if self.n_params:
            self.params.from_numpy(np.asarray(n.param_values(node), dtype=np.float32))

    def evaluate(self, points) -> np.ndarray:
        pts = np.ascontiguousarray(points, dtype=np.float32)
        out = np.empty(len(pts), dtype=np.float32)
        self._kernel(pts, out)
        return out

    @property
    def compile_count(self) -> int:
        """Kernel instances Taichi has compiled for this program."""
        return len(self._kernel._primal.compiled_kernels)


def compile(node: n.Node, specialize: bool = False) -> Program:
    """The cached Program for ``node``'s structure, loaded with its params.

    With ``specialize`` the cache key includes the values too (see Program).
    """
    key = n.structural_key(node)
    if specialize:
        key = (key, tuple(n.param_values(node)))
    prog = _cache.get(key)
    if prog is None:
        prog = _cache[key] = Program(node, specialize)
    else:
        prog.set_params(node)
    return prog


def lower_constant(node: n.Node):
    """The tree's ``@ti.func`` with every PARAM baked in as a constant.

    This is what the existing closure operators compile to, so
    ``GeometryObject`` uses it for ``.SDF``. No kernel and no cache: call it
    while a kernel is being traced (``ti.static(lower_constant(tree))(p)``).
    """
    f, _ = _lower(node, tuple(n.param_values(node)), 0)
    return _bind(f, 0)


def lower_into(node: n.Node, field, offset: int):
    """The tree's ``@ti.func`` reading its PARAMs from ``field`` (1-D f32),
    in ``nodes.param_values`` order starting at slot ``offset``. Rewriting
    those slots changes the shape without recompiling; the Scene keeps one
    such field for all its live IR-built objects."""
    f, _ = _lower(node, field, 0)
    return _bind(f, offset)


def lower_shared(node: n.Node, field):
    """The tree's ``@ti.func f(p, base)`` reading its PARAMs from ``field``
    starting at a run-time slot ``base``: one function for every object of
    this structure, each with its own slot range. The Scene compiles one
    per structure instead of one per object."""
    f, _ = _lower(node, field, 0)
    return f


def _bind(f, b):
    """f(p, b) with b fixed: the one-argument SDF every caller expects."""
    @ti.func
    def g(p: ti.math.vec3) -> ti.f32:
        return f(p, b)
    return g


# --- Per-node lowering ---------------------------------------------------
# Each rule takes (node, params, first slot) and returns the node's
# @ti.func f(p, b) and the next free slot. A PARAM is read at P[b + slot]: b
# is a Python int (folded at trace time) for lower_into / lower_constant /
# Program, or a run-time base for lower_shared. ``params`` is a ti.field (values read at run time)
# or, specialized, a tuple of floats (indexed during tracing: constants). Slots follow nodes.param_values order:
# the node's own PARAMS, then each child's.


def _lower(node, P, o):
    return _RULES[type(node)](node, P, o)


@ti.func
def _rotate(v, q):
    """GeometryObject.rotate_vector."""
    q_xyz = ti.Vector([q[0], q[1], q[2]])
    uv = q_xyz.cross(v)
    uuv = q_xyz.cross(uv)
    return v + 2.0 * (q[3] * uv + uuv)


def _sphere(node, P, o):
    @ti.func
    def f(p: ti.math.vec3, b: ti.template()) -> ti.f32:
        return p.norm() - P[b + o]
    return f, o + 1


def _box(node, P, o):
    @ti.func
    def f(p: ti.math.vec3, b: ti.template()) -> ti.f32:
        d = ti.abs(p) - ti.Vector([P[b + o], P[b + o + 1], P[b + o + 2]])
        return ti.max(d, 0.0).norm() + ti.min(ti.max(d.x, ti.max(d.y, d.z)), 0.0)
    return f, o + 3


def _gyroid(node, P, o):
    sheet, invert = bool(node.sheet), bool(node.invert)

    @ti.func
    def f(p: ti.math.vec3, b: ti.template()) -> ti.f32:
        freq = 2.0 * ti.math.pi / P[b + o]
        sp = p * freq
        val = (ti.sin(sp.x) * ti.cos(sp.y) + ti.sin(sp.y) * ti.cos(sp.z)
               + ti.sin(sp.z) * ti.cos(sp.x))
        if ti.static(invert):
            val = -val
        d = 0.0
        if ti.static(sheet):
            d = val - P[b + o + 1]
        else:
            d = ti.abs(val) - P[b + o + 1]
        return 0.5 * d / freq
    return f, o + 2


def _transform(node, P, o):
    child, end = _lower(node.child, P, o + 7)

    @ti.func
    def f(p: ti.math.vec3, b: ti.template()) -> ti.f32:
        q_inv = ti.Vector([-P[b + o + 3], -P[b + o + 4], -P[b + o + 5], P[b + o + 6]])
        return child(_rotate(p - ti.Vector([P[b + o], P[b + o + 1], P[b + o + 2]]), q_inv), b)
    return f, end


def _twist(node, P, o):
    axis = node.axis
    child, end = _lower(node.child, P, o + 4)

    @ti.func
    def f(p: ti.math.vec3, b: ti.template()) -> ti.f32:
        c = ti.Vector([P[b + o + 1], P[b + o + 2], P[b + o + 3]])
        r = p - c
        a = P[b + o] * r[axis]
        cs, sn = ti.cos(a), ti.sin(a)
        q = r
        if ti.static(axis == 0):
            q = ti.Vector([r.x, cs * r.y - sn * r.z, sn * r.y + cs * r.z])
        elif ti.static(axis == 1):
            q = ti.Vector([cs * r.x - sn * r.z, r.y, sn * r.x + cs * r.z])
        else:
            q = ti.Vector([cs * r.x - sn * r.y, sn * r.x + cs * r.y, r.z])
        return child(q + c, b)
    return f, end


def _shear(node, P, o):
    child, end = _lower(node.child, P, o + 9)

    @ti.func
    def f(p: ti.math.vec3, b: ti.template()) -> ti.f32:
        c = ti.Vector([P[b + o + 6], P[b + o + 7], P[b + o + 8]])
        r = p - c
        # GeometryObject.shear's term order, so results match bit for bit.
        q = ti.Vector([r.x + r.y * P[b + o] + r.z * P[b + o + 1],
                       r.y + r.x * P[b + o + 2] + r.z * P[b + o + 3],
                       r.z + r.x * P[b + o + 4] + r.y * P[b + o + 5]])
        return child(q + c, b)
    return f, end


def _shell(node, P, o):
    child, end = _lower(node.child, P, o + 1)

    @ti.func
    def f(p: ti.math.vec3, b: ti.template()) -> ti.f32:
        return ti.abs(child(p, b)) - P[b + o]
    return f, end


def _native(node, P, o):
    native = node.func

    @ti.func
    def f(p: ti.math.vec3, b: ti.template()) -> ti.f32:
        return native(p)
    return f, o


def _binary(blend):
    def rule(node, P, o):
        fa, mid = _lower(node.a, P, o + 1)
        fb, end = _lower(node.b, P, mid)

        @ti.func
        def f(p: ti.math.vec3, b: ti.template()) -> ti.f32:
            return blend(fa(p, b), fb(p, b), P[b + o])
        return f, end
    return rule


@ti.func
def _union(d1, d2, k):
    res = ti.min(d1, d2)
    if k > 0.0:
        h = ti.math.clamp(0.5 + 0.5 * (d2 - d1) / k, 0.0, 1.0)
        res = ti.math.mix(d2, d1, h) - k * h * (1.0 - h)
    return res


@ti.func
def _subtract(d1, d2, k):
    res = ti.max(d1, -d2)
    if k > 0.0:
        h = ti.math.clamp(0.5 - 0.5 * (d1 + d2) / k, 0.0, 1.0)
        res = ti.math.mix(d1, -d2, h) + k * h * (1.0 - h)
    return res


@ti.func
def _intersect(d1, d2, k):
    res = ti.max(d1, d2)
    if k > 0.0:
        h = ti.math.clamp(0.5 - 0.5 * (d2 - d1) / k, 0.0, 1.0)
        res = ti.math.mix(d2, d1, h) + k * h * (1.0 - h)
    return res


_RULES = {
    n.Sphere: _sphere, n.Box: _box, n.Gyroid: _gyroid,
    n.Transform: _transform, n.Twist: _twist, n.Shear: _shear,
    n.Shell: _shell, n.Native: _native,
    n.Union: _binary(_union), n.Subtract: _binary(_subtract),
    n.Intersect: _binary(_intersect),
}
