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
import math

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

    def instance(self, node: n.Node) -> "Instance":
        """A handle on this program that owns ``node``'s values."""
        return Instance(self, node)

    @property
    def compile_count(self) -> int:
        """Kernel instances Taichi has compiled for this program."""
        return len(self._kernel._primal.compiled_kernels)


class Instance:
    """One object's view of a cached :class:`Program`: the compiled kernel is
    shared by every tree of the structure, the values are this handle's own.
    Evaluating loads them into the program's field first, so two handles of
    one structure never see each other's ``set_params``."""

    def __init__(self, program: Program, node: n.Node):
        self.program = program
        self.set_params(node)

    def set_params(self, node: n.Node) -> None:
        """Take ``node``'s PARAMs. It must have this program's structure."""
        prog = self.program
        if prog.specialize:
            prog.set_params(node)  # validates: a specialized program's values are fixed
            self._values = None
            return
        if n.structural_key(node) != prog.key:
            raise ValueError("node has a different structure; use compile()")
        self._values = np.asarray(n.param_values(node), dtype=np.float32)

    def evaluate(self, points) -> np.ndarray:
        if self._values is not None and self.program.n_params:
            self.program.params.from_numpy(self._values)
        return self.program.evaluate(points)

    @property
    def compile_count(self) -> int:
        return self.program.compile_count

    @property
    def sdf(self):
        return self.program.sdf


def compile(node: n.Node, specialize: bool = False) -> Instance:
    """A handle on the cached Program for ``node``'s structure, holding its params.

    With ``specialize`` the cache key includes the values too (see Program).
    Handles of one structure share the compiled kernel but not the values.
    """
    key = n.structural_key(node)
    if specialize:
        key = (key, tuple(n.param_values(node)))
    prog = _cache.get(key)
    if prog is None:
        prog = _cache[key] = Program(node, specialize)
    return prog.instance(node)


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


@ti.func
def _ls_gyroid(sp):
    return ti.sin(sp.x) * ti.cos(sp.y) + ti.sin(sp.y) * ti.cos(sp.z) + ti.sin(sp.z) * ti.cos(sp.x)


@ti.func
def _ls_schwarz_p(sp):
    return ti.cos(sp.x) + ti.cos(sp.y) + ti.cos(sp.z)


@ti.func
def _ls_schwarz_d(sp):
    return (ti.sin(sp.x) * ti.sin(sp.y) * ti.sin(sp.z) +
            ti.sin(sp.x) * ti.cos(sp.y) * ti.cos(sp.z) +
            ti.cos(sp.x) * ti.sin(sp.y) * ti.cos(sp.z) +
            ti.cos(sp.x) * ti.cos(sp.y) * ti.sin(sp.z))


@ti.func
def _ls_lidinoid(sp):
    sx, sy, sz = ti.sin(sp.x), ti.sin(sp.y), ti.sin(sp.z)
    cx, cy, cz = ti.cos(sp.x), ti.cos(sp.y), ti.cos(sp.z)
    c2x, c2y, c2z = ti.cos(2.0 * sp.x), ti.cos(2.0 * sp.y), ti.cos(2.0 * sp.z)
    return 0.5 * (sx * cy * cz + cx * sy * cz + cx * cy * sz) - 0.5 * (c2x * c2y + c2y * c2z + c2z * c2x)


@ti.func
def _ls_neovius(sp):
    cx, cy, cz = ti.cos(sp.x), ti.cos(sp.y), ti.cos(sp.z)
    return 3.0 * (cx + cy + cz) + 4.0 * cx * cy * cz


@ti.func
def _ls_fischer_koch(sp):
    sx, sy, sz = ti.sin(sp.x), ti.sin(sp.y), ti.sin(sp.z)
    cx, cy, cz = ti.cos(sp.x), ti.cos(sp.y), ti.cos(sp.z)
    c2x, c2y, c2z = ti.cos(2.0 * sp.x), ti.cos(2.0 * sp.y), ti.cos(2.0 * sp.z)
    return c2x * sy * cz + cx * c2y * sz + sx * cy * c2z


@ti.func
def _ls_split_p(sp):
    sx, sy, sz = ti.sin(sp.x), ti.sin(sp.y), ti.sin(sp.z)
    cx, cy, cz = ti.cos(sp.x), ti.cos(sp.y), ti.cos(sp.z)
    c2x, c2y, c2z = ti.cos(2.0 * sp.x), ti.cos(2.0 * sp.y), ti.cos(2.0 * sp.z)
    return (1.1 * (ti.sin(2.0 * sp.x) * sz * cy + ti.sin(2.0 * sp.y) * sx * cz + ti.sin(2.0 * sp.z) * sy * cx)
            - 0.2 * (c2x * c2y + c2y * c2z + c2z * c2x)
            - 0.4 * (c2x + c2y + c2z))


_LEVEL_SETS = {
    n.Gyroid: _ls_gyroid, n.SchwarzP: _ls_schwarz_p, n.SchwarzD: _ls_schwarz_d,
    n.Lidinoid: _ls_lidinoid, n.Neovius: _ls_neovius,
    n.FischerKoch: _ls_fischer_koch, n.SplitP: _ls_split_p,
    n.GyroidShell: _ls_gyroid,
}


@ti.func
def _map_coords(p, coords: ti.template()):
    """Lattice.apply_coords for a baked coordinate system."""
    res = p
    if ti.static(coords == 1):
        res = ti.Vector([ti.Vector([p.x, p.z]).norm(), ti.atan2(p.z, p.x), p.y])
    elif ti.static(coords == 2):
        r = p.norm()
        res = ti.Vector([r, ti.atan2(p.z, p.x), ti.acos(p.y / (r + 1e-6))])
    return res


def _tpms(node, P, o):
    sheet, invert, coords = bool(node.sheet), bool(node.invert), int(node.coords)
    shell = type(node) is n.GyroidShell
    level_set, norm = _LEVEL_SETS[type(node)], float(node.NORM)

    @ti.func
    def f(p: ti.math.vec3, b: ti.template()) -> ti.f32:
        pm = _map_coords(p, coords)
        safety = 1.0
        if ti.static(coords != 0):
            safety = ti.max(1.0, 1.0 / ti.max(pm.x, 1e-3))
        freq = 2.0 * ti.math.pi / P[b + o]
        val = ti.static(level_set)(pm * freq)
        d = 0.0
        if ti.static(shell):
            d = ti.abs(val) - P[b + o + 1] * 0.5
        else:
            if ti.static(invert):
                val = -val
            if ti.static(sheet):
                d = val - P[b + o + 1]
            else:
                d = ti.abs(val) - P[b + o + 1]
        return norm * d / (freq * safety)
    return f, o + 2


@ti.func
def _trilinear(field: ti.template(), base_i, frac):
    c000 = field[base_i]
    c100 = field[base_i + ti.Vector([1, 0, 0])]
    c010 = field[base_i + ti.Vector([0, 1, 0])]
    c110 = field[base_i + ti.Vector([1, 1, 0])]
    c001 = field[base_i + ti.Vector([0, 0, 1])]
    c101 = field[base_i + ti.Vector([1, 0, 1])]
    c011 = field[base_i + ti.Vector([0, 1, 1])]
    c111 = field[base_i + ti.Vector([1, 1, 1])]
    c00 = ti.math.mix(c000, c100, frac.x)
    c10 = ti.math.mix(c010, c110, frac.x)
    c01 = ti.math.mix(c001, c101, frac.x)
    c11 = ti.math.mix(c011, c111, frac.x)
    c0 = ti.math.mix(c00, c10, frac.y)
    c1 = ti.math.mix(c01, c11, frac.y)
    return ti.math.mix(c0, c1, frac.z)


def _grid_sdf(node, P, o):
    """The trilinear sample ``Spline``/``Polyhedron``/``RevolutionSolid`` take
    of their baked field, with the same border and fallback rules."""
    grid, mode = node.grid, int(node.mode)
    field = grid.taichi_field()
    dx, dy, dz = grid.shape
    plane_n, plane_d = grid.plane_fields() if mode == 1 else (None, None)
    n_planes = grid.n_planes

    @ti.func
    def f(p: ti.math.vec3, b: ti.template()) -> ti.f32:
        gmin = ti.Vector([P[b + o], P[b + o + 1], P[b + o + 2]])
        gscale = ti.Vector([P[b + o + 3], P[b + o + 4], P[b + o + 5]])
        gmax = ti.Vector([P[b + o + 6], P[b + o + 7], P[b + o + 8]])
        d = 0.0
        if ti.static(mode == 2):
            if (p.x >= gmin.x and p.x <= gmax.x and p.y >= gmin.y and p.y <= gmax.y
                    and p.z >= gmin.z and p.z <= gmax.z):
                frac = (p - gmin) * gscale
                base_i = ti.cast(ti.floor(frac), ti.i32)
                frac = frac - ti.cast(base_i, ti.f32)
                base_i = ti.math.clamp(base_i, 0, ti.Vector([dx - 2, dy - 2, dz - 2]))
                d = _trilinear(field, base_i, frac)
            else:
                q = ti.abs(p - (gmin + gmax) * 0.5) - (gmax - gmin) * 0.5
                d = ti.Vector([ti.max(q.x, 0.0), ti.max(q.y, 0.0), ti.max(q.z, 0.0)]).norm() + P[b + o + 9]
        else:
            pg = (p - gmin) * gscale
            if (pg.x >= 0.5 and pg.x < dx - 1.5 and pg.y >= 0.5 and pg.y < dy - 1.5
                    and pg.z >= 0.5 and pg.z < dz - 1.5):
                base = ti.floor(pg - 0.5)
                d = _trilinear(field, ti.cast(base, ti.i32), pg - 0.5 - base)
            elif ti.static(mode == 1):
                d = -1e10
                for i in range(n_planes):
                    d = ti.max(d, p.dot(plane_n[i]) - plane_d[i])
            else:
                q = ti.abs(p - (gmin + gmax) * 0.5) - (gmax - gmin) * 0.5
                d = ti.Vector([ti.max(q.x, 0.0), ti.max(q.y, 0.0), ti.max(q.z, 0.0)]).norm() + P[b + o + 9]
        return d
    return f, o + 10


# The curvilinear gyroid fields (moved here from infills.py in plan step 5;
# NumPy's are in numpy_eval, WGSL's in wgsl_emit).

@ti.func
def _gyroid_abc(a: ti.f32, b: ti.f32, c: ti.f32):
    """(G, dG/da, dG/db, dG/dc) of the gyroid level set."""
    sa, ca = ti.sin(a), ti.cos(a)
    sb, cb = ti.sin(b), ti.cos(b)
    sc, cc = ti.sin(c), ti.cos(c)
    return ti.Vector([sa * cb + sb * cc + sc * ca,
                      ca * cb - sc * sa,
                      cb * cc - sa * sb,
                      cc * ca - sb * sc])


@ti.func
def gyroid_planar_field(p: ti.math.vec3, f: ti.f32) -> ti.math.vec2:
    """Planar gyroid at frequency f (rad/mm): (G, |grad G|)."""
    q = _gyroid_abc(p.x * f, p.y * f, p.z * f)
    return ti.Vector([q[0], f * ti.sqrt(q[1] * q[1] + q[2] * q[2] + q[3] * q[3])])


@ti.func
def gyroid_cylindrical_field(p: ti.math.vec3, f: ti.f32, n_theta: ti.f32,
                             axis_floor: ti.f32) -> ti.math.vec2:
    """Cylindrical gyroid about the y axis: (G, |grad G|).

    n_theta is the (integer-valued) number of gyroid periods round the axis.
    """
    r = ti.sqrt(p.x * p.x + p.z * p.z)
    theta = ti.atan2(p.z, p.x)
    q = _gyroid_abc(r * f, n_theta * theta, p.y * f)
    gt = n_theta / ti.max(r, axis_floor)
    return ti.Vector([q[0], ti.sqrt((q[1] * f) ** 2 + (q[2] * gt) ** 2 + (q[3] * f) ** 2)])


@ti.func
def gyroid_spherical_field(p: ti.math.vec3, f: ti.f32, n_theta: ti.f32, m_phi: ti.f32,
                           axis_floor: ti.f32) -> ti.math.vec2:
    """Spherical gyroid about the origin, pole along +y: (G, |grad G|).

    n_theta (integer-valued) periods in azimuth, m_phi periods per radian of
    polar angle.
    """
    rho = ti.sqrt(p.x * p.x + p.y * p.y + p.z * p.z) + 1e-6
    d_axis = ti.sqrt(p.x * p.x + p.z * p.z)
    theta = ti.atan2(p.z, p.x)
    phi = ti.atan2(d_axis, p.y)
    q = _gyroid_abc(rho * f, n_theta * theta, m_phi * phi)
    gt = n_theta / ti.max(d_axis, axis_floor)
    gp = m_phi / rho
    return ti.Vector([q[0], ti.sqrt((q[1] * f) ** 2 + (q[2] * gt) ** 2 + (q[3] * gp) ** 2)])


def _curvilinear(node, P, o):
    mask, sheet, invert = int(node.mask), bool(node.sheet), bool(node.invert)
    trust = float(node.TRUST)

    @ti.func
    def f(p: ti.math.vec3, b: ti.template()) -> ti.f32:
        freq = 2.0 * ti.math.pi / P[b + o]
        fg = ti.Vector([0.0, 0.0])
        if ti.static(mask & 1):
            fg += P[b + o + 5] * gyroid_planar_field(p, freq)
        if ti.static(mask & 2):
            fg += P[b + o + 6] * gyroid_cylindrical_field(p, freq, P[b + o + 2], P[b + o + 4])
        if ti.static(mask & 4):
            fg += P[b + o + 7] * gyroid_spherical_field(p, freq, P[b + o + 2], P[b + o + 3], P[b + o + 4])
        val = fg.x
        if ti.static(invert):
            val = -val
        d = 0.0
        if ti.static(sheet):
            d = val - P[b + o + 1]
        else:
            d = ti.abs(val) - P[b + o + 1]
        return trust * d / ti.max(fg.y, 0.5 * freq)
    return f, o + 8


def _grid_lattice(node, P, o):
    ortho, diag, coords = node.kind in (0, 2), node.kind in (1, 2), int(node.coords)

    @ti.func
    def f(p: ti.math.vec3, b: ti.template()) -> ti.f32:
        per = P[b + o]
        p = _map_coords(p, coords)
        qa = ti.abs((ti.math.fract(p / per + 0.5) - 0.5) * per)
        dist = 1e10
        if ti.static(ortho):
            dist = ti.min(dist, ti.min(ti.Vector([qa.y, qa.z]).norm(),
                                       ti.min(ti.Vector([qa.x, qa.z]).norm(),
                                              ti.Vector([qa.x, qa.y]).norm())))
        if ti.static(diag):
            corner = ti.Vector([0.5, 0.5, 0.5]) * per
            h = ti.math.clamp(qa.dot(corner) / corner.dot(corner), 0.0, 1.0)
            dist = ti.min(dist, (qa - corner * h).norm())
        return dist - P[b + o + 1]
    return f, o + 2


# --- Closed-form primitives. Each helper is the body of the matching
# ``fluidform.primitives`` SDF, expression for expression (so a routed object
# agrees with its class to the last bit), taking the local point and the
# node's PARAMS as a vector ``w`` in slot order. ---

@ti.func
def _sd_torus(p, w):
    q = ti.math.vec2(ti.math.vec2(p.x, p.z).norm() - w[0], p.y)
    return q.norm() - w[1]


@ti.func
def _sd_cylinder(p, w):
    d = ti.abs(ti.Vector([ti.Vector([p.x, p.z]).norm(), p.y])) - ti.Vector([w[0], w[1] * 0.5])
    return ti.min(ti.max(d.x, d.y), 0.0) + ti.Vector([ti.max(d.x, 0.0), ti.max(d.y, 0.0)]).norm()


@ti.func
def _sd_pipe(p, w):
    r = ti.Vector([p.x, p.z]).norm()
    d_r = ti.abs(r - w[1]) - w[2] * 0.5
    d_y = ti.abs(p.y) - w[0] * 0.5
    d = ti.Vector([d_r, d_y])
    return ti.min(ti.max(d.x, d.y), 0.0) + ti.Vector([ti.max(d.x, 0.0), ti.max(d.y, 0.0)]).norm()


@ti.func
def _sd_rounded_box(p, w):
    q = ti.abs(p) - ti.Vector([w[0], w[1], w[2]]) + w[3]
    return (ti.Vector([ti.max(q.x, 0.0), ti.max(q.y, 0.0), ti.max(q.z, 0.0)]).norm()
            + ti.min(ti.max(q.x, ti.max(q.y, q.z)), 0.0) - w[3])


@ti.func
def _sd_ellipsoid(p, w):
    r = ti.Vector([w[0], w[1], w[2]])
    k0 = (p / r).norm()
    k1 = (p / (r * r)).norm()
    return k0 * (k0 - 1.0) / k1


@ti.func
def _sd_helix(p, w):
    two_pi = 2.0 * math.pi
    angle = ti.atan2(p.z, p.x)
    val = p.y / w[2] - angle / two_pi
    k = ti.floor(val + 0.5)
    y_dist = p.y - (angle + k * two_pi) * w[2] / two_pi
    d_helix = ti.Vector([ti.Vector([p.x, p.z]).norm() - w[0], y_dist]).norm() - w[3]
    return ti.max(d_helix, ti.abs(p.y) - w[1] * 0.5)


@ti.func
def _thread_d(p, w):
    # radial term of Thread.SDF for an external thread, and the axial clip
    two_pi = 2.0 * math.pi
    r = ti.sqrt(p.x * p.x + p.z * p.z)
    phi = ti.atan2(p.z, p.x) - (two_pi / w[2]) * p.y
    phi = phi - two_pi * ti.floor(phi / two_pi + 0.5)
    r_surf = w[0] + w[3] * p.y - w[4] * (ti.abs(phi) / math.pi)
    return ti.Vector([r - r_surf, ti.abs(p.y) - w[1]])


@ti.func
def _sd_thread_external(p, w):
    d = _thread_d(p, w)
    return ti.max(d[0], d[1])


@ti.func
def _sd_thread_internal(p, w):
    d = _thread_d(p, w)
    return ti.max(-d[0], d[1])


@ti.func
def _sd_rounded_cylinder(p, w):
    ra, rb, h = w[0], w[1], w[2] * 0.5
    d = ti.Vector([ti.Vector([p.x, p.z]).norm() - ra + rb, ti.abs(p.y) - h + rb])
    return (ti.min(ti.max(d.x, d.y), 0.0)
            + ti.Vector([ti.max(d.x, 0.0), ti.max(d.y, 0.0)]).norm() - rb)


@ti.func
def _sd_link(p, w):
    q = ti.Vector([p.x, ti.max(ti.abs(p.y) - w[0], 0.0), p.z])
    return ti.Vector([ti.Vector([q.x, q.y]).norm() - w[1], q.z]).norm() - w[2]


@ti.func
def _sd_round_cone(p, w):
    r1, r2, h = w[0], w[1], w[2]
    py = p.y + h * 0.5
    b = (r1 - r2) / h
    a = ti.sqrt(ti.max(1.0 - b * b, 0.0))
    qx = ti.Vector([p.x, p.z]).norm()
    qy = py
    k = qx * (-b) + qy * a
    dist = 0.0
    if k < 0.0:
        dist = ti.sqrt(qx * qx + qy * qy) - r1
    elif k > a * h:
        dist = ti.sqrt(qx * qx + (qy - h) * (qy - h)) - r2
    else:
        dist = qx * a + qy * b - r1
    return dist


@ti.func
def _sd_cone(p, w):
    q = ti.Vector([ti.Vector([p.x, p.z]).norm(), p.y])
    h = w[2] * 0.5
    r1, r2 = w[0], w[1]
    k1 = ti.Vector([r2, h])
    k2 = ti.Vector([r2 - r1, 2.0 * h])
    ca = ti.Vector([q.x - ti.min(q.x, r1 if q.y < 0.0 else r2), ti.abs(q.y) - h])
    cb = q - k1 + k2 * ti.math.clamp((k1 - q).dot(k2) / k2.dot(k2), 0.0, 1.0)
    s = -1.0 if (cb.x < 0.0 and ca.y < 0.0) else 1.0
    return s * ti.sqrt(ti.min(ca.norm_sqr(), cb.norm_sqr()))


@ti.func
def _sd_pyramid(p, w):
    h = w[0]
    b = ti.max(w[1], 1e-6)
    inv_b = 1.0 / b
    h_n = h * inv_b
    px = ti.abs(p.x * inv_b)
    py = (p.y + h * 0.5) * inv_b
    pz = ti.abs(p.z * inv_b)
    m2 = h_n * h_n + 0.25
    if pz > px:
        tmp = px
        px = pz
        pz = tmp
    px -= 0.5
    pz -= 0.5
    qx = pz
    qy = h_n * py - 0.5 * px
    qz = h_n * px + 0.5 * py
    s = ti.max(-qx, 0.0)
    t = ti.math.clamp((qy - 0.5 * pz) / (m2 + 0.25), 0.0, 1.0)
    a = m2 * (qx + s) * (qx + s) + qy * qy
    bv = m2 * (qx + 0.5 * t) * (qx + 0.5 * t) + (qy - m2 * t) * (qy - m2 * t)
    d2 = 0.0
    if ti.min(qy, -qx * m2 - qy * 0.5) <= 0.0:
        d2 = ti.min(a, bv)
    sign_val = 1.0
    if ti.max(qz, -py) < 0.0:
        sign_val = -1.0
    d = ti.sqrt((d2 + qz * qz) / m2) * sign_val
    if py < 0.0:
        d = ti.sqrt(ti.max(px, 0.0) ** 2 + ti.max(pz, 0.0) ** 2 + py * py)
    elif d < 0.0:
        d = ti.max(d, -py)
    return d * b


@ti.func
def _sd_hex_prism(p, w):
    kx = -0.8660254
    ky = 0.5
    kz = 0.57735027
    qx = ti.abs(p.x)
    qz = ti.abs(p.z)
    dot_val = ti.min(kx * qx + ky * qz, 0.0)
    qx = qx - 2.0 * dot_val * kx
    qz = qz - 2.0 * dot_val * ky
    r = w[0]
    dx = ti.Vector([qx - ti.math.clamp(qx, -kz * r, kz * r),
                    qz - r]).norm() * (1.0 if qz - r > 0.0 else -1.0)
    dy = ti.abs(p.y) - w[1] * 0.5
    return ti.min(ti.max(dx, dy), 0.0) + ti.Vector([ti.max(dx, 0.0), ti.max(dy, 0.0)]).norm()


@ti.func
def _sd_octahedron(p, w):
    q = ti.abs(p)
    s = w[0]
    m = q.x + q.y + q.z - s
    dist = m * 0.57735027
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
def _sd_triangular_prism(p, w):
    hx = w[0]
    hy = w[1] * 0.5
    q = ti.abs(p)
    return ti.max(q.z - hy, ti.max(q.x * 0.866025 + p.y * 0.5, -p.y) - hx * 0.5)


@ti.func
def _sd_cut_sphere(p, w):
    r, h = w[0], w[1]
    ww = ti.sqrt(r * r - h * h)
    qx = ti.Vector([p.x, p.z]).norm()
    qy = p.y
    s = (h - r) * qx * qx + ww * ww * (h + r - 2.0 * qy)
    result = 0.0
    if s < 0.0:
        result = ti.sqrt(qx * qx + qy * qy) - r
    elif qx < ww:
        result = h - qy
    else:
        result = ti.sqrt((qx - ww) * (qx - ww) + (qy - h) * (qy - h))
    return result


@ti.func
def _sd_cut_hollow_sphere(p, w):
    r, h, t = w[0], w[1], w[2]
    ww = ti.sqrt(r * r - h * h)
    qx = ti.Vector([p.x, p.z]).norm()
    qy = p.y
    result = 0.0
    if h * qx < ww * qy:
        dx = qx - ww
        dy = qy - h
        result = ti.sqrt(dx * dx + dy * dy) - t
    else:
        result = ti.abs(ti.sqrt(qx * qx + qy * qy) - r) - t
    return result


@ti.func
def _sd_solid_angle(p, w):
    ra = w[0]
    cx = ti.sin(w[1])
    cy = ti.cos(w[1])
    qx = ti.Vector([p.x, p.z]).norm()
    qy = p.y
    l = ti.sqrt(qx * qx + qy * qy) - ra
    dot_qc = ti.math.clamp(qx * cx + qy * cy, 0.0, ra)
    mx = qx - cx * dot_qc
    my = qy - cy * dot_qc
    m = ti.sqrt(mx * mx + my * my)
    sgn = 1.0 if (cy * qx - cx * qy) > 0.0 else -1.0
    return ti.max(l, m * sgn)


@ti.func
def _sd_death_star(p, w):
    ra, rb, d = w[0], w[1], w[2]
    a = (ra * ra - rb * rb + d * d) / (2.0 * d)
    b = ti.sqrt(ti.max(ra * ra - a * a, 0.0))
    px = p.x
    py = ti.Vector([p.y, p.z]).norm()
    dist = 0.0
    if px * b - py * a > d * ti.max(b - py, 0.0):
        dist = ti.sqrt((px - a) * (px - a) + (py - b) * (py - b))
    else:
        d1 = ti.sqrt(px * px + py * py) - ra
        d2 = ti.sqrt((px - d) * (px - d) + py * py) - rb
        dist = ti.max(d1, -d2)
    return dist


@ti.func
def _sd_vesica(p, w):
    r, d = w[0], w[1]
    b = ti.sqrt(ti.max(r * r - d * d, 0.0))
    qx = ti.Vector([p.x, p.z]).norm()
    qy = p.y
    dist = 0.0
    if (qy - b) * d > qx * b:
        dist = ti.sqrt(qx * qx + (qy - b) * (qy - b))
    else:
        dist = ti.sqrt((qx + d) * (qx + d) + qy * qy) - r
    return dist


_PRIMITIVES = {
    n.Torus: _sd_torus, n.Cylinder: _sd_cylinder, n.Pipe: _sd_pipe,
    n.RoundedBox: _sd_rounded_box, n.Ellipsoid: _sd_ellipsoid,
    n.Helix: _sd_helix, n.Thread: _sd_thread_external,
    n.RoundedCylinder: _sd_rounded_cylinder, n.Link: _sd_link,
    n.RoundCone: _sd_round_cone, n.Cone: _sd_cone, n.Pyramid: _sd_pyramid,
    n.HexPrism: _sd_hex_prism, n.Octahedron: _sd_octahedron,
    n.TriangularPrism: _sd_triangular_prism, n.CutSphere: _sd_cut_sphere,
    n.CutHollowSphere: _sd_cut_hollow_sphere, n.SolidAngle: _sd_solid_angle,
    n.DeathStar: _sd_death_star, n.Vesica: _sd_vesica,
}


def _primitive(node, P, o):
    sdf, k = _PRIMITIVES[type(node)], node.n_params
    if type(node) is n.Thread and not node.external:
        sdf = _sd_thread_internal

    @ti.func
    def f(p: ti.math.vec3, b: ti.template()) -> ti.f32:
        w = ti.Vector.zero(ti.f32, k)
        for i in ti.static(range(k)):
            w[i] = P[b + o + i]
        return ti.static(sdf)(p, w)
    return f, o + k


def _transform(node, P, o):
    child, end = _lower(node.child, P, o + 7)

    @ti.func
    def f(p: ti.math.vec3, b: ti.template()) -> ti.f32:
        q_inv = ti.Vector([-P[b + o + 3], -P[b + o + 4], -P[b + o + 5], P[b + o + 6]])
        return child(_rotate(p - ti.Vector([P[b + o], P[b + o + 1], P[b + o + 2]]), q_inv), b)
    return f, end


def _field_sampler(node, P, o):
    """``strength`` times the scene field at a point (``PointCloudField.sample``),
    reading lo, hi and strength from P[b + o + 7 ...]."""
    vol = node.field.taichi_field()
    nx, ny, nz = node.field.shape

    @ti.func
    def fetch(i: ti.i32, j: ti.i32, k: ti.i32) -> ti.f32:
        v = 0.0
        if 0 <= i < nx and 0 <= j < ny and 0 <= k < nz:
            v = vol[i, j, k]
        return v

    @ti.func
    def sample(p: ti.math.vec3, b: ti.template()) -> ti.f32:
        lo = ti.Vector([P[b + o + 7], P[b + o + 8], P[b + o + 9]])
        hi = ti.Vector([P[b + o + 10], P[b + o + 11], P[b + o + 12]])
        pg = (p - lo) / (hi - lo) * ti.Vector([float(nx), float(ny), float(nz)]) - 0.5
        base = ti.floor(pg)
        fr = pg - base
        fr = fr * fr * (3.0 - 2.0 * fr)
        i, j, k = int(base.x), int(base.y), int(base.z)
        c00 = ti.math.mix(fetch(i, j, k), fetch(i + 1, j, k), fr.x)
        c10 = ti.math.mix(fetch(i, j + 1, k), fetch(i + 1, j + 1, k), fr.x)
        c01 = ti.math.mix(fetch(i, j, k + 1), fetch(i + 1, j, k + 1), fr.x)
        c11 = ti.math.mix(fetch(i, j + 1, k + 1), fetch(i + 1, j + 1, k + 1), fr.x)
        return P[b + o + 13] * ti.math.mix(ti.math.mix(c00, c10, fr.y), ti.math.mix(c01, c11, fr.y), fr.z)
    return sample


def _field_local(P, o):
    """The node's own frame: p less ``center``, rotated by ``quat``'s inverse."""
    @ti.func
    def local(p: ti.math.vec3, b: ti.template()) -> ti.math.vec3:
        q_inv = ti.Vector([-P[b + o + 3], -P[b + o + 4], -P[b + o + 5], P[b + o + 6]])
        return _rotate(p - ti.Vector([P[b + o], P[b + o + 1], P[b + o + 2]]), q_inv)
    return local


def _field_thickness(node, P, o):
    c = node.child
    child, end = _lower(c, P, o + 14)
    has_field, grid = node.field is not None, isinstance(c, n.GridLattice)
    sample = _field_sampler(node, P, o) if has_field else None
    scale, coords, oc = float(n.field_scale(c)), int(c.coords), o + 14
    local = _field_local(P, o)

    @ti.func
    def f(p: ti.math.vec3, b: ti.template()) -> ti.f32:
        q = local(p, b)
        d = child(q, b)
        if ti.static(has_field):
            m = ti.math.clamp(sample(p, b), 0.1, 2.0)
            k = P[b + oc + 1]
            if ti.static(not grid):
                pm = _map_coords(q, coords)
                safety = 1.0
                if ti.static(coords != 0):
                    safety = ti.max(1.0, 1.0 / ti.max(pm.x, 1e-3))
                k = scale * P[b + oc + 1] / (2.0 * ti.math.pi / P[b + oc] * safety)
            d -= (m - 1.0) * k
        return d
    return f, end


def _field_blend(node, P, o):
    skel, mid = _lower(node.skeletal, P, o + 14)
    sheet, end = _lower(node.sheet, P, mid)
    has_field, base = node.field is not None, int(node.base)
    sample = _field_sampler(node, P, o) if has_field else None
    local = _field_local(P, o)

    @ti.func
    def f(p: ti.math.vec3, b: ti.template()) -> ti.f32:
        q = local(p, b)
        d = 0.0
        if ti.static(has_field):
            t = ti.math.clamp(sample(p, b), 0.0, 1.0)
            d = ti.math.mix(skel(q, b), sheet(q, b), t)
        elif ti.static(base == 1):
            d = sheet(q, b)
        else:
            d = skel(q, b)
        return d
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


@ti.func
def _rnd(x: ti.f32) -> ti.f32:
    """C round(): halves away from zero, on every backend."""
    return ti.select(x < 0.0, -1.0, 1.0) * ti.floor(ti.abs(x) + 0.5)


@ti.func
def _hash13(p: ti.math.vec3) -> ti.f32:
    p3 = ti.math.fract(p * 0.1031)
    p3 += p3.dot(p3.yzx + 33.33)
    return ti.math.fract((p3.x + p3.y) * p3.z)


@ti.func
def _noise(p: ti.math.vec3) -> ti.f32:
    """GeometryObject.noise: smoothstep-blended value noise in [0, 1]."""
    i = ti.floor(p)
    f = ti.math.fract(p)
    f = f * f * (3.0 - 2.0 * f)
    return ti.math.mix(
        ti.math.mix(ti.math.mix(_hash13(i), _hash13(i + ti.Vector([1.0, 0.0, 0.0])), f.x),
                    ti.math.mix(_hash13(i + ti.Vector([0.0, 1.0, 0.0])), _hash13(i + ti.Vector([1.0, 1.0, 0.0])), f.x),
                    f.y),
        ti.math.mix(ti.math.mix(_hash13(i + ti.Vector([0.0, 0.0, 1.0])), _hash13(i + ti.Vector([1.0, 0.0, 1.0])), f.x),
                    ti.math.mix(_hash13(i + ti.Vector([0.0, 1.0, 1.0])), _hash13(i + ti.Vector([1.0, 1.0, 1.0])), f.x),
                    f.y),
        f.z)


def _roughen(node, P, o):
    child, end = _lower(node.child, P, o + 3)

    @ti.func
    def f(p: ti.math.vec3, b: ti.template()) -> ti.f32:
        d = child(p, b)
        val = ti.f32(0.0)
        amp = ti.f32(1.0)
        freq = ti.f32(1.0)
        for _ in range(ti.cast(ti.round(P[b + o + 2]), ti.i32)):
            val += amp * _noise(p * (P[b + o] * freq))
            freq *= 2.0
            amp *= 0.5
        return d + val * P[b + o + 1]
    return f, end


def _bend(node, P, o):
    child, end = _lower(node.child, P, o + 4)

    @ti.func
    def f(p: ti.math.vec3, b: ti.template()) -> ti.f32:
        c = ti.Vector([P[b + o + 1], P[b + o + 2], P[b + o + 3]])
        q = p - c
        k = P[b + o]
        s = ti.select(k > 0.0, 1.0, -1.0)
        qq = q
        fac = ti.f32(1.0)
        if ti.abs(k) > 1e-6:
            vy = q.y - 1.0 / k
            r = ti.sqrt(q.x * q.x + vy * vy)
            qq = ti.Vector([ti.atan2(q.x, -s * vy) / ti.abs(k), 1.0 / k - s * r, q.z])
            fac = ti.math.clamp(r * ti.abs(k), 0.25, 1.0)
        return child(qq + c, b) * fac
    return f, end


def _tile(node, P, o):
    child, end = _lower(node.child, P, o + 6)

    @ti.func
    def f(p: ti.math.vec3, b: ti.template()) -> ti.f32:
        q = p
        for i in ti.static(range(3)):
            per = P[b + o + i]
            half = P[b + o + 3 + i]
            if per > 0.0:
                r = ti.f32(0.0)
                if half >= 0.0:
                    t = p[i] / per
                    r = t - ti.math.clamp(_rnd(t), -half, half)
                else:
                    t = p[i] / per + 0.5
                    r = (t - ti.floor(t)) - 0.5
                q[i] = r * per
        return child(q, b)
    return f, end


def _pattern_linear(node, P, o):
    child, end = _lower(node.child, P, o + 5)

    @ti.func
    def f(p: ti.math.vec3, b: ti.template()) -> ti.f32:
        d = ti.Vector([P[b + o], P[b + o + 1], P[b + o + 2]]).normalized()
        sp = P[b + o + 3]
        c = P[b + o + 4]
        idx = ti.math.clamp(_rnd(p.dot(d) / sp), ti.floor(-(c - 1.0) / 2.0), ti.floor((c - 1.0) / 2.0))
        return child(p - d * (idx * sp), b)
    return f, end


def _pattern_grid(node, P, o):
    child, end = _lower(node.child, P, o + 6)

    @ti.func
    def f(p: ti.math.vec3, b: ti.template()) -> ti.f32:
        q = p
        for i in ti.static(range(3)):
            sp = P[b + o + i]
            lim = (P[b + o + 3 + i] - 1.0) / 2.0
            q[i] = p[i] - sp * ti.math.clamp(_rnd(p[i] / sp), -lim, lim)
        return child(q, b)
    return f, end


def _pattern_circular(node, P, o):
    child, end = _lower(node.child, P, o + 1)

    @ti.func
    def f(p: ti.math.vec3, b: ti.template()) -> ti.f32:
        r = ti.sqrt(p.x * p.x + p.z * p.z)
        sector = 2.0 * math.pi / P[b + o]
        a = ti.atan2(p.z, p.x)
        a = a - ti.floor(a / sector + 0.5) * sector
        return child(ti.Vector([r * ti.cos(a), p.y, r * ti.sin(a)]), b)
    return f, end


def _shell(node, P, o):
    child, end = _lower(node.child, P, o + 1)

    @ti.func
    def f(p: ti.math.vec3, b: ti.template()) -> ti.f32:
        return ti.abs(child(p, b)) - P[b + o]
    return f, end


def _custom(node, P, o):
    raise NotImplementedError(
        f"{node!r} is a Custom (WGSL + NumPy) formula: it has no Taichi form")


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
    n.Sphere: _sphere, n.Box: _box, n.GridLattice: _grid_lattice,
    n.Transform: _transform, n.Twist: _twist, n.Shear: _shear,
    n.Bend: _bend, n.Roughen: _roughen, n.Tile: _tile, n.PatternLinear: _pattern_linear,
    n.PatternGrid: _pattern_grid, n.PatternCircular: _pattern_circular,
    n.Shell: _shell, n.Custom: _custom,
    n.Union: _binary(_union), n.Subtract: _binary(_subtract),
    n.Intersect: _binary(_intersect),
}
_RULES.update({t: _tpms for t in _LEVEL_SETS})
_RULES[n.CurvilinearGyroid] = _curvilinear
_RULES[n.GridSDF] = _grid_sdf
_RULES[n.FieldThickness] = _field_thickness
_RULES[n.FieldBlend] = _field_blend


def _section_solid(node, P, o):
    solid = node.spec.solid

    @ti.func
    def f(p: ti.math.vec3, b: ti.template()) -> ti.f32:
        return solid.local_sdf(p)
    return f, o


_RULES[n.SectionSolid] = _section_solid


def _fractal_tree(node, P, o):
    from ..fractal_manifold import _segment, _smin, _soft_abs
    levels, mirror, blend = int(node.levels), bool(node.mirror), float(node.blend)
    root_y, end_y, leaf_y = float(node.root_y), float(node.end_y), float(node.leaf_y)
    stem_r, tube_r, stem_len = float(node.stem_r), float(node.tube_r), float(node.stem_len)
    steps, radii = [tuple(float(x) for x in s) for s in node.steps], [float(r) for r in node.radii]

    @ti.func
    def f(q: ti.math.vec3, b: ti.template()) -> ti.f32:
        u = ti.Vector([q.x, q.y, q.z])
        if ti.static(mirror):
            u.y = ti.abs(u.y)
        y_abs = u.y
        u.y -= root_y
        d = _segment(u, ti.Vector([0.0, stem_len, 0.0]), stem_r)
        for k in ti.static(range(levels)):
            r = ti.static(radii[k])
            e = ti.static(blend * r)
            if ti.static(e > 0.0):
                if ti.static(k % 2 == 0):
                    u.x = _soft_abs(u.x, e)
                else:
                    u.z = _soft_abs(u.z, e)
            else:
                if ti.static(k % 2 == 0):
                    u.x = ti.abs(u.x)
                else:
                    u.z = ti.abs(u.z)
            step = ti.Vector(ti.static(steps[k]))
            branch = _segment(u, step, r)
            if ti.static(e > 0.0):
                d = _smin(d, branch, e)
            else:
                d = ti.min(d, branch)
            u -= step
        tube = _segment(u, ti.Vector([0.0, -(leaf_y + tube_r), 0.0]), tube_r)
        if ti.static(blend > 0.0):
            d = _smin(d, tube, blend * tube_r)
        else:
            d = ti.min(d, tube)
        d = ti.max(d, y_abs - end_y)
        if ti.static(not mirror):
            d = ti.max(d, -q.y)
        return d
    return f, o


_RULES[n.FractalTree] = _fractal_tree


def _point_set(node, P, o):
    points, count = node.cloud.points, node.cloud.count_field

    @ti.func
    def f(p: ti.math.vec3, b: ti.template()) -> ti.f32:
        k = P[b + o] * 0.5
        sum_exp = 0.0
        for i in range(count[None]):
            dist = (p - points[i]).norm() - P[b + o]
            sum_exp += ti.exp(-dist / k)
        return -k * ti.log(sum_exp)
    return f, o + 1


_RULES[n.PointSet] = _point_set


def _fluid_set(node, P, o):
    system = node.particles.system
    grid, pos = system.grid, system.pos
    spacing, k, background = node.particles.spacing, n.FLUID_K, n.FLUID_BACKGROUND
    origin = node.particles.origin

    @ti.func
    def f(p: ti.math.vec3, b: ti.template()) -> ti.f32:
        # The library's loop (FluidSystem.SDF) over the system's own cell lists.
        gp = (p - ti.Vector(origin)) * (1.0 / spacing)
        base = ti.floor(gp, ti.i32)
        margin = 1e30
        for ax in ti.static(range(3)):
            margin = ti.min(margin, ti.min(gp[ax] - (base[ax] - 1.0), (base[ax] + 2.0) - gp[ax]))
        d = ti.min(background, margin * spacing - P[b + o])
        for i in ti.static(range(-1, 2)):
            for j in ti.static(range(-1, 2)):
                for m in ti.static(range(-1, 2)):
                    coord = base + ti.Vector([i, j, m])
                    if (coord >= 0).all() and (coord < grid.grid_res).all():
                        idx = grid.get_cell_idx(coord)
                        start = grid.cell_offsets[idx]
                        for q in range(grid.cell_counts[idx]):
                            dist = (p - pos[grid.particle_ids[start + q]]).norm() - P[b + o]
                            h = ti.math.clamp(0.5 + 0.5 * (dist - d) / k, 0.0, 1.0)
                            d = ti.math.mix(dist, d, h) - k * h * (1.0 - h)
        return d
    return f, o + 1


_RULES[n.FluidSet] = _fluid_set


def _slab(node, P, o):
    @ti.func
    def f(p: ti.math.vec3, b: ti.template()) -> ti.f32:
        return ti.abs(p.y) - P[b + o]
    return f, o + 1


_RULES[n.Slab] = _slab


@ti.func
def _gizmo_arrow(p, radial: ti.f32, axial: ti.f32, base: ti.f32, h: ti.f32, r: ti.f32) -> ti.f32:
    q = ti.Vector([radial, axial - base])
    k = ti.Vector([-r, h])
    w = ti.Vector([q.x - r, q.y])
    t = ti.math.clamp(w.dot(k) / k.norm_sqr(), 0.0, 1.0)
    d = (q - (ti.Vector([r, 0.0]) + k * t)).norm()
    if q.y < 0.0:
        if q.x < r:
            d = -q.y
        else:
            d = ti.Vector([q.x - r, q.y]).norm()
    return d


def _gizmo(node, P, o):
    @ti.func
    def f(p: ti.math.vec3, b: ti.template()) -> ti.f32:
        size, t = P[b + o], P[b + o + 1]
        h, r = t * 10.0, t * 2.5
        d = p.norm() - t * 2.0
        for a in ti.static(range(3)):
            c = ti.Vector([0.0, 0.0, 0.0])
            c[a] = ti.math.clamp(p[a], 0.0, size)
            line = (p - c).norm() - t
            radial = ti.Vector([p[(a + 1) % 3], p[(a + 2) % 3]]).norm()
            d = ti.min(d, ti.min(line, _gizmo_arrow(p, radial, p[a], size, h, r)))
        return d
    return f, o + 2


_RULES[n.GizmoAxes] = _gizmo
_RULES.update({t: _primitive for t in _PRIMITIVES})
