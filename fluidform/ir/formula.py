"""One definition per SDF formula: a WGSL-named vocabulary, traced.

A formula is a plain Python function written with the names below (``length``,
``abs``, ``min``, ``max``, ``clamp``, ``mix``, ``sqrt``, ``sin``, ``cos``,
``atan2``, ``floor``, ``dot``, ``cross``, ``select``, ``vec2``/``vec3``/``vec4``,
swizzles such as ``p.xz`` and the arithmetic operators). It runs two ways:

- **On NumPy values** every name computes at once in float64. A vector is an
  :class:`NVec`, a tuple of ``(N,)`` arrays or floats (struct of arrays, so
  ``p.xz`` costs nothing and ``length(vec2(a, b))`` is ``np.hypot``); a scalar
  is an ``(N,)`` array or a float. This *is* the NumPy evaluator.
- **On symbolic values** (:class:`Sym`) every name records itself in a small
  expression graph (hash-consed, so a repeated subexpression is one node), and
  :func:`emit_wgsl` prints the graph as a WGSL function: the formula's own local
  variable names become ``let`` s, any other node used twice becomes ``let tN``.

Branches are ``select(f, t, cond)`` (``np.where`` / WGSL ``select``). A branch
may be a zero-argument callable: when the condition is a plain Python bool (a
test on parameters during NumPy evaluation) only the side taken is computed.
A Python ``if`` (or ``and``/``or``/``not``) on a traced value raises
:class:`TraceError`. A Python loop unrolls.

Formulas register with a *kind*, which says how the node's children combine
with the formula:

- :func:`leaf`, a primitive: ``fn(p, *params) -> f32``;
- :func:`blend`, a boolean: ``fn(d1, d2, k) -> f32`` on the children's distances;
- :func:`point_map`, a domain operator: ``fn(p, *params) -> vec3``, the point
  the child is evaluated at;
- :func:`map_scale`, a domain operator that also rescales the child's
  distance: ``fn(p, *params) -> (q, fac)``, the node's distance is
  ``child(q) * fac``;
- :func:`unary`, a function of the one child's distance: ``fn(d, *params) -> f32``.

Shared pieces register with :func:`helper` (emitted as their own WGSL function
and called by name).

**Library mode and static mode.** A node class without ``STATIC`` fields gets
one WGSL library function per formula (``ir_sd_torus(p, major, minor)``),
which the emitter calls with the parameters read from ``P[b + o]``. A node
class with ``STATIC`` fields is in *static mode*: its formula takes the static
fields as extra trailing arguments, named as in ``node_cls.STATIC``, after the
parameters. They are plain Python values in both modes, so a Python ``if`` on
one is fine. The formula is traced per node, once per combination of static
values (the node's own part of ``structural_key``), into the node's whole WGSL
function ``fn <prefix>_nK(p: vec3<f32>, b: u32) -> f32``: the statics are baked
in, the parameters are read from ``P[b + o]`` and the children are called by
name (:meth:`Formula.node_wgsl`). The definitions live in
:mod:`fluidform.ir.formulas`.
"""
from __future__ import annotations

import builtins
import operator
import re
import sys
import types

import numpy as np

# =============================================================================
# NumPy vectors
# =============================================================================

_SWZ = {"x": 0, "y": 1, "z": 2, "w": 3}


class NVec:
    """A NumPy-side vector: a tuple of components, each an ``(N,)`` array or a float."""
    __slots__ = ("c",)
    __array_ufunc__ = None   # ndarray (op) NVec defers to NVec's reflected operator

    def __init__(self, comps):
        self.c = tuple(comps)

    def __getitem__(self, key):
        raise TypeError("a formula's point is not indexed (p[:, 0]): its components are p.x, p.y, p.z, "
                        "and p.xz, p.zyx ... give vectors")

    def __getattr__(self, name):
        if name and len(name) <= 4 and all(ch in _SWZ for ch in name):
            idx = [_SWZ[ch] for ch in name]
            if builtins.max(idx) >= len(self.c):
                raise AttributeError(f"swizzle .{name} on a vec{len(self.c)}")
            return self.c[idx[0]] if len(idx) == 1 else NVec(self.c[i] for i in idx)
        raise AttributeError(name)

    def _zip(self, other, f, reflect=False):
        if isinstance(other, NVec):
            if len(other.c) != len(self.c):
                raise TypeError(f"vec{len(self.c)} and vec{len(other.c)} mixed")
            pairs = zip(self.c, other.c)
        else:
            pairs = ((a, other) for a in self.c)
        if reflect:
            return NVec(f(b, a) for a, b in pairs)
        return NVec(f(a, b) for a, b in pairs)

    def __add__(self, o): return self._zip(o, lambda a, b: a + b)
    def __radd__(self, o): return self._zip(o, lambda a, b: a + b, True)
    def __sub__(self, o): return self._zip(o, lambda a, b: a - b)
    def __rsub__(self, o): return self._zip(o, lambda a, b: a - b, True)
    def __mul__(self, o): return self._zip(o, lambda a, b: a * b)
    def __rmul__(self, o): return self._zip(o, lambda a, b: a * b, True)
    def __truediv__(self, o): return self._zip(o, lambda a, b: a / b)
    def __rtruediv__(self, o): return self._zip(o, lambda a, b: a / b, True)
    def __neg__(self): return NVec(-a for a in self.c)
    def __abs__(self): return NVec(np.abs(a) for a in self.c)

    def __repr__(self):
        return f"NVec({len(self.c)})"


def as_vec(a) -> NVec:
    """An ``(N, k)`` array (or a length-k sequence) as an :class:`NVec`."""
    if isinstance(a, NVec):
        return a
    arr = np.asarray(a, dtype=np.float64)
    if arr.ndim == 1:
        return NVec(float(v) for v in arr)
    return NVec(arr[:, i] for i in range(arr.shape[1]))


def as_array(v, n: int | None = None) -> np.ndarray:
    """An :class:`NVec` as an ``(N, k)`` float64 array (a scalar result as ``(N,)``)."""
    if isinstance(v, NVec):
        if n is None:
            n = next((len(c) for c in v.c if np.ndim(c)), 1)
        out = np.empty((n, len(v.c)))
        for i, c in enumerate(v.c):
            out[:, i] = c
        return out
    v = np.asarray(v, dtype=np.float64)
    return v if n is None or v.ndim else np.full(n, float(v))


# =============================================================================
# Symbolic values
# =============================================================================

class TraceError(TypeError):
    """A formula did something the tracer cannot record."""


_BRANCH_MSG = ("a traced value has no Python truth value: write select(f, t, cond) instead of "
               "`if`/`x if c else y`, and `&`, `|`, `~` instead of `and`, `or`, `not`")

_TY_WGSL = {"f32": "f32", "bool": "bool", "vec2": "vec2<f32>", "vec3": "vec3<f32>", "vec4": "vec4<f32>"}


def _dim(ty: str) -> int:
    return int(ty[3]) if ty.startswith("vec") else 1


def _vec_ty(k: int) -> str:
    return "f32" if k == 1 else f"vec{k}"


class Sym:
    """A node of the traced expression graph (made by the vocabulary, never directly)."""
    __slots__ = ("op", "ty", "args", "extra", "__weakref__")

    def __init__(self, op, ty, args, extra):
        self.op, self.ty, self.args, self.extra = op, ty, args, extra

    # -- NumPy on a traced value: arithmetic with a NumPy number works, anything else says what to use
    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        op = _UFUNC_OPS.get(ufunc.__name__)
        if op is not None and method == "__call__" and len(inputs) == 2 and not kwargs:
            return op(*inputs) if inputs[0] is self else _UFUNC_REFLECTED[ufunc.__name__](self, inputs[0])
        raise TraceError(f"np.{ufunc.__name__} was called on a traced value. A formula is written with the "
                         f"functions of fluidform.formula (sin, max, length, select ...), which run on NumPy "
                         f"and on the GPU; NumPy's own run on NumPy only.")

    def __array__(self, *args, **kwargs):
        raise TraceError("a NumPy function was called on a traced value. A formula is written with the "
                         "functions of fluidform.formula (sin, max, length, select ...), which run on NumPy "
                         "and on the GPU; NumPy's own run on NumPy only.")

    def __getitem__(self, key):
        raise TraceError("a traced point is not indexed (p[:, 0]): its components are p.x, p.y, p.z, "
                         "and p.xz, p.zyx ... give vectors")

    # -- no Python control flow on traced values
    def __bool__(self):
        raise TraceError(_BRANCH_MSG)

    def __float__(self):
        raise TraceError("a traced value has no float value (it is only known on the GPU)")

    __int__ = __index__ = __float__

    def __iter__(self):
        raise TraceError("a traced vector cannot be unpacked: use swizzles (p.x, p.yz)")

    def __getattr__(self, name):
        if name and len(name) <= 4 and all(ch in _SWZ for ch in name) and self.ty.startswith("vec"):
            if builtins.max(_SWZ[ch] for ch in name) >= _dim(self.ty):
                raise AttributeError(f"swizzle .{name} on a {self.ty}")
            return _mk("swz", _vec_ty(len(name)), (self,), name)
        raise AttributeError(name)

    def __add__(self, o): return _arith("+", self, o)
    def __radd__(self, o): return _arith("+", o, self)
    def __sub__(self, o): return _arith("-", self, o)
    def __rsub__(self, o): return _arith("-", o, self)
    def __mul__(self, o): return _arith("*", self, o)
    def __rmul__(self, o): return _arith("*", o, self)
    def __truediv__(self, o): return _arith("/", self, o)
    def __rtruediv__(self, o): return _arith("/", o, self)
    def __neg__(self): return _mk("neg", self.ty, (self,), None)
    def __abs__(self): return _call("abs", self)
    def __lt__(self, o): return _compare("<", self, o)
    def __le__(self, o): return _compare("<=", self, o)
    def __gt__(self, o): return _compare(">", self, o)
    def __ge__(self, o): return _compare(">=", self, o)
    def __and__(self, o): return _logic("&&", self, o)
    def __rand__(self, o): return _logic("&&", o, self)
    def __or__(self, o): return _logic("||", self, o)
    def __ror__(self, o): return _logic("||", o, self)

    def __invert__(self):
        if self.ty != "bool":
            raise TraceError("~ needs a condition")
        return _mk("not", "bool", (self,), None)

    def __repr__(self):
        return f"Sym({self.op}, {self.ty})"


class _Trace:
    """One function being traced: the hash-consing table and the named locals."""

    def __init__(self):
        self.table: dict = {}
        self.names: dict[int, str] = {}
        self.order: list[Sym] = []


_STACK: list[_Trace] = []


def _const(v) -> Sym:
    if isinstance(v, (bool, np.bool_)):
        return _mk("const", "bool", (), bool(v))
    return _mk("const", "f32", (), float(v))


_UFUNC_OPS = {"add": operator.add, "subtract": operator.sub, "multiply": operator.mul, "true_divide": operator.truediv,
              "divide": operator.truediv, "less": operator.lt, "less_equal": operator.le, "greater": operator.gt,
              "greater_equal": operator.ge}
#: the same with the traced value second: ``number (op) traced``
_UFUNC_REFLECTED = {"add": lambda s, o: s.__radd__(o), "subtract": lambda s, o: s.__rsub__(o),
                    "multiply": lambda s, o: s.__rmul__(o), "true_divide": lambda s, o: s.__rtruediv__(o),
                    "divide": lambda s, o: s.__rtruediv__(o), "less": lambda s, o: s > o,
                    "less_equal": lambda s, o: s >= o, "greater": lambda s, o: s < o,
                    "greater_equal": lambda s, o: s <= o}


def _lift(v) -> Sym:
    if isinstance(v, Sym):
        return v
    if isinstance(v, NVec):   # a vector of plain numbers (a static field, say): a constant
        if len(v.c) in (2, 3, 4) and builtins.all(isinstance(x, (int, float, np.floating, np.integer)) for x in v.c):
            return _mk("vec", f"vec{len(v.c)}", tuple(_const(x) for x in v.c), None)
        raise TraceError("a NumPy vector reached a traced formula")
    if isinstance(v, (int, float, np.floating, np.integer, bool, np.bool_)):
        return _const(v)
    if isinstance(v, np.ndarray):
        raise TraceError("a NumPy array reached a traced formula. Arrays have no place in the GPU's copy of "
                         "the formula: use numbers, the parameters k[i] and the point p")
    raise TraceError(f"cannot trace a {type(v).__name__}: formulas use floats and the vocabulary only")


def _mk(op, ty, args, extra) -> Sym:
    if not _STACK:
        raise TraceError("symbolic value used outside a trace")
    t = _STACK[-1]
    key = (op, ty, tuple(id(a) for a in args), repr(extra) if op == "const" else extra)
    s = t.table.get(key)
    if s is None:
        s = Sym(op, ty, tuple(args), extra)
        t.table[key] = s
        t.order.append(s)   # keeps args alive, so ids stay unique
    return s


def _wider(*tys) -> str:
    vecs = {ty for ty in tys if ty.startswith("vec")}
    if len(vecs) > 1:
        raise TraceError(f"mixed vector sizes {sorted(vecs)}")
    if "bool" in tys:
        raise TraceError("a condition used as a number")
    return vecs.pop() if vecs else "f32"


def _arith(op, a, b) -> Sym:
    a, b = _lift(a), _lift(b)
    return _mk(op, _wider(a.ty, b.ty), (a, b), None)


def _compare(op, a, b) -> Sym:
    a, b = _lift(a), _lift(b)
    if _wider(a.ty, b.ty) != "f32":
        raise TraceError("comparisons are scalar only (compare components)")
    return _mk(op, "bool", (a, b), None)


def _logic(op, a, b) -> Sym:
    a, b = _lift(a), _lift(b)
    if a.ty != "bool" or b.ty != "bool":
        raise TraceError(f"{op} needs two conditions")
    return _mk(op, "bool", (a, b), None)


#: builtin -> result type rule: "wide" (the widest argument), or a fixed type
_CALL_TY = {"length": "f32", "dot": "f32", "cross": "vec3"}
#: builtins whose scalar arguments must be splatted to the vector type in WGSL
_SPLAT = {"min", "max", "clamp", "select", "atan2", "step", "pow", "smoothstep"}


def _call(name, *args) -> Sym:
    args = tuple(_lift(a) for a in args)
    if name == "select":
        if args[2].ty != "bool":
            raise TraceError("select's third argument must be a condition")
        ty = _wider(args[0].ty, args[1].ty)
    elif name == "mix":
        ty = _wider(args[0].ty, args[1].ty)
        if args[2].ty == "bool":
            raise TraceError("mix's weight must be a number")
    elif name == "normalize":
        ty = args[0].ty
    else:
        ty = _CALL_TY.get(name) or _wider(*(a.ty for a in args))
    return _mk("call", ty, args, name)


# =============================================================================
# The vocabulary
# =============================================================================

def _has(cls, args):
    return builtins.any(isinstance(a, cls) for a in args)


def _componentwise(name, npfn):
    def f(*args):
        if _has(Sym, args):
            return _call(name, *args)
        if _has(NVec, args):
            k = next(len(a.c) for a in args if isinstance(a, NVec))
            cols = [a.c if isinstance(a, NVec) else (a,) * k for a in args]
            return NVec(npfn(*parts) for parts in zip(*cols))
        return npfn(*args)
    f.__name__ = name
    f.__doc__ = f"WGSL ``{name}``, componentwise on vectors."
    return f


abs = _componentwise("abs", np.abs)
sqrt = _componentwise("sqrt", np.sqrt)
sin = _componentwise("sin", np.sin)
cos = _componentwise("cos", np.cos)
floor = _componentwise("floor", np.floor)
acos = _componentwise("acos", np.arccos)
fract = _componentwise("fract", lambda x: x - np.floor(x))   # WGSL defines fract(x) as x - floor(x)
exp = _componentwise("exp", np.exp)
atan2 = _componentwise("atan2", np.arctan2)
min = _componentwise("min", np.minimum)
max = _componentwise("max", np.maximum)
clamp = _componentwise("clamp", np.clip)
mix = _componentwise("mix", lambda a, b, t: a * (1.0 - t) + b * t)
tan = _componentwise("tan", np.tan)
asin = _componentwise("asin", np.arcsin)
atan = _componentwise("atan", np.arctan)
log = _componentwise("log", np.log)
sign = _componentwise("sign", np.sign)
pow = _componentwise("pow", np.power)
step = _componentwise("step", lambda edge, x: np.where(np.asarray(x) >= edge, 1.0, 0.0))   # 1 where x >= edge


def _np_smoothstep(lo, hi, x):
    t = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


smoothstep = _componentwise("smoothstep", _np_smoothstep)   # (low, high, x), as in WGSL


def _c_round(x):
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def ir_round(x):
    """C ``round()``: halves away from zero, componentwise on vectors.

    Not WGSL's ``round``, which (like ``np.round``) takes halves to even:
    ``round(2.5)`` is 2, ``ir_round(2.5)`` is 3. The node formulas were ported
    with C rounding, so the vocabulary keeps it under its own name. In NumPy it
    is ``sign(x) * floor(|x| + 0.5)``; traced, a call of the WGSL function
    ``ir_round`` (:data:`NATIVE_WGSL`), ``select(1.0, -1.0, x < 0.0) * floor(abs(x) + 0.5)``.
    The two agree everywhere except the sign of a zero result for ``x = -0.0``."""
    if isinstance(x, Sym):
        if x.ty.startswith("vec"):
            return _mk("vec", x.ty, tuple(_call("ir_round", getattr(x, c)) for c in "xyzw"[:_dim(x.ty)]), None)
        return _call("ir_round", x)
    if isinstance(x, NVec):
        return NVec(_c_round(c) for c in x.c)
    return _c_round(x)


#: Vocabulary functions written in WGSL rather than traced (the head of :func:`wgsl_library`).
NATIVE_WGSL = """\
// C round(): halves away from zero (WGSL's round() goes to even)
fn ir_round(x: f32) -> f32 {
    return select(1.0, -1.0, x < 0.0) * floor(abs(x) + 0.5);
}
"""


def length(v):
    """WGSL ``length``: ``np.hypot`` for a vec2, the root of the sum of squares otherwise."""
    if isinstance(v, Sym):
        return _call("length", v)
    if isinstance(v, NVec):
        c = v.c
        if len(c) == 2:
            return np.hypot(c[0], c[1])
        s = c[0] * c[0]
        for x in c[1:]:
            s = s + x * x
        return np.sqrt(s)
    return np.abs(v)


def dot(a, b):
    """WGSL ``dot``: the products summed in component order."""
    if _has(Sym, (a, b)):
        return _call("dot", a, b)
    s = a.c[0] * b.c[0]
    for x, y in zip(a.c[1:], b.c[1:]):
        s = s + x * y
    return s


def cross(a, b):
    """WGSL ``cross`` (the components ``np.cross`` computes)."""
    if _has(Sym, (a, b)):
        return _call("cross", a, b)
    (a0, a1, a2), (b0, b1, b2) = a.c, b.c
    return NVec((a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0))


def normalize(v):
    """WGSL ``normalize``."""
    if isinstance(v, Sym):
        return _call("normalize", v)
    return v / length(v)


def _vec(k):
    def f(*args):
        if _has(Sym, args):
            args = tuple(_lift(a) for a in args)
            got = builtins.sum(_dim(a.ty) for a in args)
            if got not in (1, k):
                raise TraceError(f"vec{k} built from {got} components")
            return _mk("vec", f"vec{k}", args, None)
        comps = []
        for a in args:
            comps.extend(a.c if isinstance(a, NVec) else (a,))
        if len(comps) == 1:
            comps = comps * k
        if len(comps) != k:
            raise TypeError(f"vec{k} built from {len(comps)} components")
        return NVec(comps)
    f.__name__ = f"vec{k}"
    f.__doc__ = f"WGSL ``vec{k}<f32>(...)`` (one argument splats)."
    return f


vec2, vec3, vec4 = _vec(2), _vec(3), _vec(4)


def _is_uniform_bool(c):
    return isinstance(c, (bool, np.bool_))


def select(f, t, cond):
    """WGSL ``select(f, t, cond)``: ``t`` where ``cond``, else ``f`` (``np.where``).

    ``f`` and ``t`` may be zero-argument callables. When ``cond`` is a plain
    bool (a test on parameter values in NumPy) only the side taken is called;
    otherwise both are and the result is chosen per point."""
    if _is_uniform_bool(cond):
        side = t if cond else f
        return side() if callable(side) else side
    f = f() if callable(f) else f
    t = t() if callable(t) else t
    if _has(Sym, (f, t, cond)):
        return _call("select", f, t, cond)
    if _has(NVec, (f, t)):
        k = next(len(a.c) for a in (f, t) if isinstance(a, NVec))
        fs = f.c if isinstance(f, NVec) else (f,) * k
        ts = t.c if isinstance(t, NVec) else (t,) * k
        return NVec(np.where(cond, b, a) for a, b in zip(fs, ts))
    return np.where(cond, t, f)


# =============================================================================
# Registration
# =============================================================================

_PARAM_TY = {1: "f32", 2: "vec2", 3: "vec3", 4: "vec4"}

#: Placeholders in a cached static-mode template: the node's function name,
#: a slot offset relative to the node's first slot, and a child's function name.
_FNAME = "\x03"
_SLOT = re.compile("\x01(\\d+)\x01")
_CHILD = re.compile("\x02(\\d+)\x02")


class Formula:
    """A registered formula: its Python function, WGSL name, kind and argument types.

    ``kind`` is ``"leaf"``, ``"blend"``, ``"map"``, ``"map_scale"``, ``"unary"``
    or ``"helper"``. ``static`` is the node class's ``STATIC`` field names; when
    there are any, the formula is in static mode (traced per node, see
    :meth:`node_wgsl`) and has no library function. So is a formula with a
    parameter wider than a vec4 (``per_node``): the parameter arrives as a tuple
    of scalars (``k[0]`` ...), which a WGSL function could not take as one argument."""

    def __init__(self, fn, wgsl_name, kind, arg_types, node=None):
        self.fn, self.name, self.kind, self.node = fn, wgsl_name, kind, node
        self.arg_types = arg_types          # None for a helper: typed at first symbolic call
        self._wgsl = None
        self.calls: set[str] = set()        # helpers this one calls
        self.static: tuple[str, ...] = ()
        if node is not None:
            sizes = tuple(s for _, s in node.PARAMS)
            self._params = tuple(name for name, _ in node.PARAMS)
            self._sizes = sizes
            self._vec = tuple(s > 1 for s in sizes)
            self.static = tuple(node.STATIC)
        #: traced per node (static mode): STATIC fields, or a parameter too wide for one WGSL argument
        self.per_node = node is not None and (bool(self.static) or builtins.any(s not in _PARAM_TY for s in self._sizes))
        self._node_cache: dict[tuple, str] = {}

    def __call__(self, *args):
        return self.fn(*args)

    # -- NumPy
    def numpy_args(self, node):
        """The node's PARAM values as the formula's arguments (floats, NVecs of floats)."""
        out = []
        for name, is_vec in zip(self._params, self._vec):
            v = getattr(node, name)
            if is_vec and len(v) not in _PARAM_TY:
                out.append(tuple(float(x) for x in v))
            else:
                out.append(NVec(float(x) for x in v) if is_vec else float(v))
        return out

    def numpy_leaf(self, node, p):
        d = self.fn(as_vec(p), *self.numpy_args(node))
        return as_array(d, len(p))

    def numpy_map(self, node, p):
        return as_array(self.fn(as_vec(p), *self.numpy_args(node)), len(p))

    def numpy_node(self, node, p, evaluate):
        """The node's distance at the ``(N, 3)`` points ``p``, any kind, statics passed
        as plain values; ``evaluate(child, points)`` evaluates a child."""
        kids = node.children()
        n_pts = len(p)
        pv = as_vec(p)
        args = self.numpy_args(node) + [getattr(node, s) for s in self.static]
        d = self._compose(pv, args, lambda i, q: evaluate(kids[i], p if q is pv else as_array(q, n_pts)))
        return as_array(d, n_pts)

    def _compose(self, p, args, child):
        """The node's distance from the formula, by kind (``child(i, q)``: child ``i`` at ``q``)."""
        k = self.kind
        if k == "leaf":
            return self.fn(p, *args)
        if k == "map":
            return child(0, self.fn(p, *args))
        if k == "map_scale":
            q, fac = self.fn(p, *args)
            return child(0, q) * fac
        if k == "unary":
            return self.fn(child(0, p), *args)
        if k == "blend":
            return self.fn(child(0, p), child(1, p), *args)
        raise TypeError(f"{self.name}: a {k} has no node rule")

    # -- WGSL
    def wgsl(self) -> str:
        """The library function (library mode only)."""
        if self.per_node:
            raise TypeError(f"{self.name} is in static mode: it is traced per node (node_wgsl)")
        if self._wgsl is None:
            self._wgsl = emit_wgsl(self, self.arg_types)
        return self._wgsl

    def node_wgsl(self, node, fname: str, o: int, children: list[str]) -> str:
        """Static mode: the whole WGSL function ``fn fname(p: vec3<f32>, b: u32) -> f32`` of
        ``node``, whose parameters start at slot ``o`` and whose children's functions are
        ``children``. Traced once per combination of static values, then cached."""
        key = tuple(getattr(node, s) for s in self.static)
        text = self._node_cache.get(key)
        if text is None:
            text = self._node_cache[key] = self._trace_node(key)
        text = text.replace(_FNAME, fname)
        text = _SLOT.sub(lambda m: str(o + int(m[1])), text)
        return _CHILD.sub(lambda m: children[int(m[1])], text)

    def _trace_node(self, statics) -> str:
        def body(p):
            args, slot = [], 0
            for size in self._sizes:
                if size in _PARAM_TY:
                    args.append(_mk("param", _PARAM_TY[size], (), (slot, size)))
                else:   # wider than a vec4: a tuple of scalars
                    args.append(tuple(_mk("param", "f32", (), (slot + i, 1)) for i in range(size)))
                slot += size
            return self._compose(p, args + list(statics),
                                 lambda i, q: _mk("child", "f32", (_lift(q),), i))
        out, _, names, t, calls = trace(body, [("p", "vec3")], name_fns=(self.fn,))
        self.calls |= calls
        if out.ty != "f32":
            raise TraceError(f"{self.name}: a {self.kind} must give a distance (f32), got {out.ty}")
        return _print_function(_FNAME, "p: vec3<f32>, b: u32", out, names, t, {"p", "b"})


#: Registered formulas, in definition order: node class -> Formula. The first five
#: hold library-mode formulas, by kind; STATIC_NODES every static-mode one.
LEAVES: dict = {}
BLENDS: dict = {}
MAPS: dict = {}
SCALE_MAPS: dict = {}
UNARIES: dict = {}
STATIC_NODES: dict = {}
#: WGSL name -> Formula for every library function (helpers too), in definition order
FUNCTIONS: dict[str, Formula] = {}


def node_formula(node_cls):
    """The formula registered for ``node_cls`` (any kind or mode), or None."""
    for reg in (LEAVES, BLENDS, MAPS, SCALE_MAPS, UNARIES, STATIC_NODES):
        f = reg.get(node_cls)
        if f is not None:
            return f
    return None


def _register(f: Formula):
    if f.name in FUNCTIONS or builtins.any(g.name == f.name for g in STATIC_NODES.values()):
        raise ValueError(f"WGSL function {f.name} defined twice")
    if f.per_node:
        STATIC_NODES[f.node] = f
    else:
        FUNCTIONS[f.name] = f
    return f


def _arg_names(fn):
    code = fn.__code__
    return code.co_varnames[:code.co_argcount]


def _node_kind(kind, registry, lead, node_cls, wgsl_name):
    """The decorator for one kind: ``lead`` are the leading (name, type) arguments
    before the parameters (and, in static mode, the static fields)."""
    def deco(fn):
        names = _arg_names(fn)
        n_par, static = len(node_cls.PARAMS), tuple(node_cls.STATIC)
        want = [nm for nm, _ in lead] + [nm for nm, _ in node_cls.PARAMS] + list(static)
        if len(names) != len(want) or (static and tuple(names[len(names) - len(static):]) != static):
            raise TypeError(f"{fn.__name__}: wants ({', '.join(want)})"
                            + (" (the static fields last, by those names)" if static else ""))
        tys = [(nm, ty) for nm, (_, ty) in zip(names, lead)]
        tys += [(a, _PARAM_TY.get(s)) for a, (_, s) in zip(names[len(lead):len(lead) + n_par], node_cls.PARAMS)]
        f = _register(Formula(fn, wgsl_name, kind, tys, node_cls))
        if not f.per_node:
            registry[node_cls] = f
        return f
    return deco


def leaf(node_cls, wgsl_name):
    """Register a primitive: ``fn(p, *params) -> f32``, params in ``node_cls.PARAMS`` order
    (then the ``STATIC`` fields, in static mode)."""
    return _node_kind("leaf", LEAVES, [("p", "vec3")], node_cls, wgsl_name)


def point_map(node_cls, wgsl_name):
    """Register a domain operator: ``fn(p, *params) -> vec3``, the point its child is evaluated at."""
    return _node_kind("map", MAPS, [("p", "vec3")], node_cls, wgsl_name)


def map_scale(node_cls, wgsl_name):
    """Register a domain operator that also rescales its child's distance:
    ``fn(p, *params) -> (q, fac)``; the node's distance is ``child(q) * fac``.

    In library mode the WGSL function returns ``vec4<f32>(q, fac)`` and the node's
    function is ``let m = name(p, ...); return child(m.xyz, b) * m.w;``."""
    return _node_kind("map_scale", SCALE_MAPS, [("p", "vec3")], node_cls, wgsl_name)


def unary(node_cls, wgsl_name):
    """Register a function of the one child's distance: ``fn(d, *params) -> f32``
    (``abs(d) - half``, say); the child is evaluated at the node's own point."""
    return _node_kind("unary", UNARIES, [("d", "f32")], node_cls, wgsl_name)


def blend(node_cls, wgsl_name):
    """Register a boolean: ``fn(d1, d2, k) -> f32`` on the two children's distances."""
    return _node_kind("blend", BLENDS, [("d1", "f32"), ("d2", "f32")], node_cls, wgsl_name)


class _Helper(Formula):
    def __call__(self, *args):
        if not _has(Sym, args):
            return self.fn(*args)
        args = tuple(_lift(a) for a in args)
        tys = [(nm, a.ty) for nm, a in zip(_arg_names(self.fn), args)]
        if self.arg_types is None:
            if _LIBRARY_BUILT:
                raise TraceError(f"helper {self.name} is first called after the WGSL library was built, so "
                                 f"it would be missing from the shader: give its argument types, "
                                 f"@helper({self.name!r}, {', '.join(repr(t) for _, t in tys)})")
            self.arg_types = tys
        elif [t for _, t in self.arg_types] != [t for _, t in tys]:
            raise TraceError(f"{self.name} called with {tys}, first traced with {self.arg_types}")
        _ensure_traced(self)
        if _CALLS:
            _CALLS[-1].add(self.name)
        return _mk("fn", self._ret_ty, args, self.name)


_CALLS: list[set] = []
#: Set once the library has been printed (wgsl_emit.PRELUDE): a helper first typed
#: after that (by a static-mode trace) would be missing from the shader.
_LIBRARY_BUILT = False


def helper(wgsl_name, *arg_types):
    """Register a shared piece: a function of its own in WGSL.

    It is typed from its first traced call, or by ``arg_types`` (``"f32"``,
    ``"vec3"`` ...) when given. A helper that only static-mode formulas call
    needs ``arg_types``: they are traced after the library is built."""
    def deco(fn):
        h = _register(_Helper(fn, wgsl_name, "helper", None))
        if arg_types:
            names = _arg_names(fn)
            if len(names) != len(arg_types):
                raise TypeError(f"{fn.__name__}: {len(names)} arguments, {len(arg_types)} types")
            h.arg_types = list(zip(names, arg_types))
        return h
    return deco


def _ensure_traced(h: _Helper):
    if h._wgsl is None:
        h._wgsl = emit_wgsl(h, h.arg_types)


# =============================================================================
# Tracing and printing
# =============================================================================

def _code_objects(fn):
    out, todo = set(), [fn.__code__]
    while todo:
        c = todo.pop()
        out.add(c)
        todo.extend(k for k in c.co_consts if isinstance(k, types.CodeType))
    return out


def trace(fn, arg_types, name_fns=None):
    """Run ``fn`` on symbolic arguments: ``(result Sym, args, {id: local name}, trace, helpers called)``.

    The ``let`` names are read from the locals of ``name_fns`` (default ``fn``)."""
    t = _Trace()
    _STACK.append(t)
    _CALLS.append(set())
    codes = set().union(*(_code_objects(g) for g in (name_fns or (fn,))))
    found: list[dict] = []

    def prof(frame, event, arg):
        if event == "return" and frame.f_code in codes:
            found.append(dict(frame.f_locals))

    old = sys.getprofile()
    try:
        args = [_mk("arg", ty, (), name) for name, ty in arg_types]
        sys.setprofile(prof)
        try:
            out = fn(*args)
        finally:
            sys.setprofile(old)
        out = _lift(out)
    finally:
        _STACK.pop()
        calls = _CALLS.pop()
    names = {}
    for loc in reversed(found):          # the outer function returns last: its names win
        for nm, v in loc.items():
            if isinstance(v, Sym) and v.op not in ("arg", "const") and id(v) not in names:
                names[id(v)] = nm
    return out, args, names, t, calls


_PREC = {"||": 1, "&&": 2, "<": 3, "<=": 3, ">": 3, ">=": 3, "+": 4, "-": 4, "*": 5, "/": 5}
_ATOM = 9
_WGSL_RESERVED = {"let", "var", "fn", "if", "else", "for", "loop", "return", "select", "true", "false",
                  "const", "struct", "switch", "case", "default", "break", "continue", "while", "P", "override", "enable", "alias", "discard", "f32", "i32", "u32", "bool", "vec2", "vec3",
                  "vec4", "mat2x2", "mat3x3", "mat4x4", "ptr", "array", "sampler", "texture", "_"}


def _fmt_float(v: float) -> str:
    if v != v or v in (float("inf"), float("-inf")):
        raise TraceError(f"a {v} constant has no WGSL literal")
    s = repr(float(v))
    if "e" not in s and "." not in s:
        s += ".0"
    return s


def emit_wgsl(f: Formula, arg_types) -> str:
    """The WGSL function for formula ``f`` traced on ``arg_types`` (``[(name, type)]``)."""
    if f.kind == "map_scale":   # library mode: (q, fac) as one vec4
        out, args, local_names, t, calls = trace(lambda *a: vec4(*f.fn(*a)), arg_types, name_fns=(f.fn,))
    else:
        out, args, local_names, t, calls = trace(f.fn, arg_types)
    f.calls = calls
    if isinstance(f, _Helper):
        f._ret_ty = out.ty
    sig = ", ".join(f"{name}: {_TY_WGSL[ty]}" for name, ty in arg_types)
    return _print_function(f.name, sig, out, local_names, t, {name for name, _ in arg_types})


def _print_function(fname, sig, out, local_names, t, arg_names) -> str:
    """Print the traced graph ``out`` as ``fn fname(sig) -> type { ... }``."""
    # reference counts over the graph reachable from the result
    refs: dict[int, int] = {}
    order: list[Sym] = []
    seen = set()
    stack = [(out, False)]
    while stack:
        s, done = stack.pop()
        if done:
            order.append(s)
            continue
        if id(s) in seen:
            continue
        seen.add(id(s))
        stack.append((s, True))
        for a in reversed(s.args):
            stack.append((a, False))
    for s in order:
        for a in s.args:
            refs[id(a)] = refs.get(id(a), 0) + 1

    def trivial(s):
        return (s.op in ("arg", "const") or (s.op == "param" and s.ty == "f32")
                or (s.op == "swz" and s.args[0].op == "arg"))

    created = {id(s): i for i, s in enumerate(t.order)}
    order.sort(key=lambda s: created[id(s)])   # source order (a topological order too)
    taken = set(arg_names) | _WGSL_RESERVED
    bound: dict[int, str] = {}
    lets: list[tuple[str, Sym]] = []
    counter = 0
    for s in order:
        if s is out or trivial(s):
            continue
        name = local_names.get(id(s))
        if name is None and refs.get(id(s), 0) < 2:
            continue
        if name is None or name in taken:
            base = name or "t"
            k = counter if name is None else 1
            while f"{base}{k}" in taken:
                k += 1
            if name is None:
                counter = k + 1
            name = f"{base}{k}"
        taken.add(name)
        bound[id(s)] = name
        lets.append((name, s))

    def expr(s, top=False) -> tuple[str, int]:
        if not top and id(s) in bound:
            return bound[id(s)], _ATOM
        op = s.op
        if op == "arg":
            return s.extra, _ATOM
        if op == "const":
            if s.ty == "bool":
                return ("true" if s.extra else "false"), _ATOM
            txt = _fmt_float(s.extra)
            return txt, (7 if txt.startswith("-") else _ATOM)
        if op == "param":   # static mode: a parameter slot, relative to the node's first
            slot, size = s.extra
            reads = [f"P[b + \x01{slot + i}\x01u]" for i in range(size)]
            return (reads[0] if size == 1 else f"{_TY_WGSL[s.ty]}({', '.join(reads)})"), _ATOM
        if op == "child":   # static mode: a child's function at a point
            return f"\x02{s.extra}\x02({expr(s.args[0])[0]}, b)", _ATOM
        if op == "swz":
            a, pa = expr(s.args[0])
            return (f"{a}.{s.extra}" if pa >= _ATOM else f"({a}).{s.extra}"), _ATOM
        if op == "neg" or op == "not":
            a, pa = expr(s.args[0])
            sym = "-" if op == "neg" else "!"
            return (f"{sym}{a}" if pa >= _ATOM else f"{sym}({a})"), 7
        if op in _PREC:
            pr = _PREC[op]
            (a, pa), (b, pb) = expr(s.args[0]), expr(s.args[1])
            logic = op in ("&&", "||")
            def wrap(txt, p, right):
                need = p < pr or (right and p == pr) or (pr == 3 and p == 3)
                if logic and p in (1, 2) and p != pr:
                    need = True
                return f"({txt})" if need else txt
            return f"{wrap(a, pa, False)} {op} {wrap(b, pb, True)}", pr
        if op == "vec":
            return f"{_TY_WGSL[s.ty]}({', '.join(expr(a)[0] for a in s.args)})", _ATOM
        if op in ("call", "fn"):
            parts = []
            for a in s.args:
                txt = expr(a)[0]
                if op == "call" and s.extra in _SPLAT and s.ty.startswith("vec") and a.ty == "f32":
                    txt = f"{_TY_WGSL[s.ty]}({txt})"
                parts.append(txt)
            return f"{s.extra}({', '.join(parts)})", _ATOM
        raise TraceError(f"cannot print {op}")

    body = [f"    let {name} = {expr(s, top=True)[0]};" for name, s in lets]
    body.append(f"    return {expr(out, top=True)[0]};")
    return f"fn {fname}({sig}) -> {_TY_WGSL[out.ty]} {{\n" + "\n".join(body) + "\n}\n"


def custom_body(fn, n_params: int, n_inputs: int = 0) -> str:
    """The WGSL body of an ``ir.Custom`` node, traced from ``fn(p, k, *inputs)``.

    ``p`` is the point (a vec3), ``k`` a tuple of the ``n_params`` parameters
    (``k[0]`` ...; printed as ``k[i]``, which the emitter reads from the
    parameter buffer) and each input a function from a point to that input's
    distance (printed as ``PFX_in0(q)`` ...). Other values ``fn`` reads (an
    attribute of its object, say) are baked in as constants."""
    def body(p):
        k = tuple(_mk("arg", "f32", (), f"k[{i}]") for i in range(n_params))
        ins = tuple((lambda q, i=i: _mk("fn", "f32", (_as_point(q),), f"PFX_in{i}")) for i in range(n_inputs))
        return fn(p, k, *ins)
    out, _, names, t, _ = trace(body, [("p", "vec3")], name_fns=(fn,))
    if out.ty != "f32":
        raise TraceError(f"a formula returns a distance (one number per point), not a {out.ty}")
    text = _print_function("f", "", out, names, t, {"p", "b", "k"})
    return text[text.index("{\n") + 2:text.rindex("}")].rstrip("\n")


def _as_point(q) -> Sym:
    q = _lift(q)
    if q.ty != "vec3":
        raise TraceError(f"an input shape is evaluated at a point (a vec3), not a {q.ty}")
    return q


def custom_numpy(fn):
    """``fn(p, k, *inputs)`` as the NumPy function an ``ir.Custom`` calls:
    ``(N, 3)`` points, the parameters and one ``(M, 3) -> (M,)`` function per input."""
    def run(p, k, *inputs):
        p = np.asarray(p, dtype=np.float64).reshape(-1, 3)
        n_pts = len(p)
        ins = tuple((lambda q, f=f: f(as_array(q, n_pts))) for f in inputs)
        return as_array(fn(as_vec(p), tuple(float(x) for x in k), *ins), n_pts)
    return run


def wgsl_library() -> str:
    """The vocabulary's own WGSL functions, then every library function: helpers
    first. Static-mode formulas have none (they are traced per node)."""
    global _LIBRARY_BUILT
    for f in FUNCTIONS.values():
        if isinstance(f, _Helper):
            if f.arg_types is not None:
                _ensure_traced(f)
        else:
            f.wgsl()
    _LIBRARY_BUILT = True
    helpers = [f for f in FUNCTIONS.values() if isinstance(f, _Helper) and f._wgsl is not None]
    rest = [f for f in FUNCTIONS.values() if not isinstance(f, _Helper)]
    return NATIVE_WGSL + "\n" + "\n".join(f._wgsl for f in helpers + rest)
