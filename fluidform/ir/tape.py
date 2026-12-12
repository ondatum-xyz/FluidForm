"""A whole scene's SDF as a flat scalar tape (spike: the Rust CPU evaluator).

The tree is traced once with the formula tracer (:mod:`fluidform.ir.formula`):
every node's formula runs on symbolic values, scalar parameters as Python
floats (so parameter arithmetic folds exactly as in the NumPy evaluator, which
also sees floats) and vector parameters as constant vectors. Helpers are
inlined. The resulting graph is lowered to scalar SSA (vectors split into
components), constant folded with NumPy scalar arithmetic, CSE'd, and given
registers by a linear scan, so a chunk of points needs only a few slots.

The tape is ``ops`` (an ``(n, 5)`` uint32 array: opcode, dst, a, b, c),
``imms`` (one float64 per instruction) and ``consts`` (slot, value) pairs. A
binary op with one constant operand carries it as the immediate (flag
``IMM_B``: ``a op imm``, ``IMM_A``: ``imm op b``); other constants live in
slots filled once per buffer. Slots 0, 1, 2 hold x, y, z on entry; the
result is in ``out_slot``. ``dst`` is never one of its own operands.
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass

import numpy as np

from . import formula as F
from . import formulas  # noqa: F401  (registers the formulas)
from . import nodes as n

# opcode table (keep in step with rust/src/lib.rs)
OPS = ["add", "sub", "mul", "div", "neg", "abs", "sqrt", "sin", "cos", "floor", "exp",
       "atan2", "min", "max", "hypot", "lt", "le", "gt", "ge", "and", "or", "not", "select", "copy"]
OPC = {o: i for i, o in enumerate(OPS)}
BINARY = {"add", "sub", "mul", "div", "atan2", "min", "max", "hypot", "lt", "le", "gt", "ge", "and", "or"}
IMM_B, IMM_A = 0x100, 0x200


class Unsupported(TypeError):
    pass


# --- Sphere and Box: the hand-written NumPy, as formulas (same order of operations) ---

def _sphere(p, radius):
    return F.length(p) - radius          # np.linalg.norm: sqrt((x*x + y*y) + z*z)


def _box(p, half):
    d = abs(p) - half
    return F.length(F.max(d, 0.0)) + F.min(F.max(F.max(d.x, d.y), d.z), 0.0)


_EXTRA_LEAVES = {n.Sphere: (_sphere, (("radius", 1),)), n.Box: (_box, (("half", 3),))}


@contextlib.contextmanager
def _inline_helpers():
    old = F._Helper.__call__
    F._Helper.__call__ = lambda self, *a: self.fn(*a)
    try:
        yield
    finally:
        F._Helper.__call__ = old


# Parameters-as-slots (spike prototype): while _PARAMS is a list, every scalar
# node parameter is traced as a symbolic argument and lowered to a constant slot,
# so the tape's ops depend only on the scene's structure and an edit only
# rewrites the ``consts`` values (see build(params_as_slots=True)).
_PARAMS: list | None = None


def _param(node, name, size):
    v = getattr(node, name)
    if _PARAMS is not None:
        vals = [float(v)] if size == 1 else [float(x) for x in v]
        syms = []
        for x in vals:
            syms.append(F._mk("arg", "f32", (), ("k", len(_PARAMS))))
            _PARAMS.append(x)
        return syms[0] if size == 1 else F._mk("vec", f"vec{size}", tuple(syms), None)
    if size == 1:
        return float(v)
    return F._mk("vec", f"vec{size}", tuple(F._const(float(x)) for x in v), None)


def _args(node, params):
    return [_param(node, nm, sz) for nm, sz in params]


def _sdf(node, p):
    t = type(node)
    if t in _EXTRA_LEAVES:
        fn, params = _EXTRA_LEAVES[t]
        return fn(p, *_args(node, params))
    if t in F.LEAVES:
        return F.LEAVES[t].fn(p, *_args(node, node.PARAMS))
    if t in F.BLENDS:
        a, b = _sdf(node.a, p), _sdf(node.b, p)
        return F.BLENDS[t].fn(a, b, _param(node, "k", 1))
    if t in F.MAPS:
        return _sdf(node.child, F.MAPS[t].fn(p, *_args(node, node.PARAMS)))
    raise Unsupported(f"{t.__name__} has no traced formula")


def trace_scene(node):
    """The scene's distance as one symbolic graph: ``(result Sym, p Sym)``."""
    t = F._Trace()
    F._STACK.append(t)
    try:
        with _inline_helpers():
            p = F._mk("arg", "vec3", (), "p")
            out = F._lift(_sdf(node, p))
    finally:
        F._STACK.pop()
    return out, p, t


# --- lowering to scalar SSA -----------------------------------------------------

_FOLD = {
    "add": lambda a, b: a + b, "sub": lambda a, b: a - b, "mul": lambda a, b: a * b,
    "div": lambda a, b: a / b, "neg": lambda a: -a, "abs": np.abs, "sqrt": np.sqrt,
    "sin": np.sin, "cos": np.cos, "floor": np.floor, "exp": np.exp, "atan2": np.arctan2,
    "min": np.minimum, "max": np.maximum, "hypot": np.hypot,
    "lt": lambda a, b: float(a < b), "le": lambda a, b: float(a <= b),
    "gt": lambda a, b: float(a > b), "ge": lambda a, b: float(a >= b),
    "and": lambda a, b: float(bool(a) and bool(b)), "or": lambda a, b: float(bool(a) or bool(b)),
    "not": lambda a: float(not a), "select": lambda c, t, f: t if c else f,
}
_ARITH = {"+": "add", "-": "sub", "*": "mul", "/": "div",
          "<": "lt", "<=": "le", ">": "gt", ">=": "ge", "&&": "and", "||": "or"}


class _Lower:
    def __init__(self):
        self.instrs: list[tuple] = []     # (op, operands) ; operand = ("c", v) | ("s", i)
        self.cse: dict = {}

    def emit(self, op, *args):
        if all(a[0] == "c" for a in args):
            with np.errstate(all="ignore"):
                return ("c", float(np.float64(_FOLD[op](*(np.float64(a[1]) for a in args)))))
        if op == "select" and args[0][0] == "c":
            return args[1] if args[0][1] else args[2]
        key = (op, args)
        r = self.cse.get(key)
        if r is None:
            self.instrs.append((op, args))
            r = ("s", len(self.instrs) - 1)
            self.cse[key] = r
        return r

    def splat(self, comps, k):
        return comps * k if len(comps) == 1 else comps

    def zipk(self, op, *cs):
        k = max(len(c) for c in cs)
        cs = [self.splat(c, k) for c in cs]
        return [self.emit(op, *parts) for parts in zip(*cs)]

    def length(self, c):
        if len(c) == 1:
            return [self.emit("abs", c[0])]
        if len(c) == 2:
            return [self.emit("hypot", c[0], c[1])]
        s = self.emit("mul", c[0], c[0])
        for x in c[1:]:
            s = self.emit("add", s, self.emit("mul", x, x))
        return [self.emit("sqrt", s)]

    def dot(self, a, b):
        s = self.emit("mul", a[0], b[0])
        for x, y in zip(a[1:], b[1:]):
            s = self.emit("add", s, self.emit("mul", x, y))
        return s

    def lower(self, out, p, xyz):
        memo = {id(p): xyz}
        order, seen, stack = [], set(), [(out, False)]
        while stack:
            s, done = stack.pop()
            if done:
                order.append(s)
                continue
            if id(s) in seen:
                continue
            seen.add(id(s))
            stack.append((s, True))
            stack.extend((a, False) for a in reversed(s.args))
        for s in order:
            if id(s) in memo:
                continue
            memo[id(s)] = self.node(s, [memo[id(a)] for a in s.args])
        return memo[id(out)][0]

    def node(self, s, a):
        op = s.op
        if op == "const":
            return [("c", float(s.extra))]
        if op == "arg" and isinstance(s.extra, tuple):
            return [("p", s.extra[1])]
        if op == "arg":
            raise Unsupported(f"stray argument {s.extra}")
        if op == "swz":
            return [a[0][F._SWZ[ch]] for ch in s.extra]
        if op == "vec":
            comps = [c for x in a for c in x]
            return comps * F._dim(s.ty) if len(comps) == 1 else comps
        if op == "neg":
            return self.zipk("neg", a[0])
        if op == "not":
            return self.zipk("not", a[0])
        if op in _ARITH:
            return self.zipk(_ARITH[op], a[0], a[1])
        if op == "call":
            nm = s.extra
            if nm in ("abs", "sqrt", "sin", "cos", "floor", "exp", "atan2", "min", "max"):
                return self.zipk(nm, *a)
            if nm == "clamp":   # np.clip: maximum then minimum
                return self.zipk("min", self.zipk("max", a[0], a[1]), a[2])
            if nm == "mix":     # a * (1 - t) + b * t
                one_t = self.zipk("sub", [("c", 1.0)], a[2])
                return self.zipk("add", self.zipk("mul", a[0], one_t), self.zipk("mul", a[1], a[2]))
            if nm == "select":
                k = max(len(a[0]), len(a[1]))
                return [self.emit("select", a[2][0], t, f)
                        for f, t in zip(self.splat(a[0], k), self.splat(a[1], k))]
            if nm == "length":
                return self.length(a[0])
            if nm == "dot":
                return [self.dot(a[0], a[1])]
            if nm == "cross":
                (a0, a1, a2), (b0, b1, b2) = a
                m = lambda u, v: self.emit("mul", u, v)
                return [self.emit("sub", m(a1, b2), m(a2, b1)), self.emit("sub", m(a2, b0), m(a0, b2)),
                        self.emit("sub", m(a0, b1), m(a1, b0))]
            if nm == "normalize":
                ln = self.length(a[0])
                return self.zipk("div", a[0], ln)
        raise Unsupported(f"cannot lower {op} {s.extra}")


@dataclass
class Tape:
    ops: np.ndarray       # (n, 5) uint32: opcode, dst, a, b, c
    imms: np.ndarray      # (n,) float64 immediates
    consts: np.ndarray    # (m, 2) float64: slot, value
    n_slots: int
    out_slot: int
    n_ssa: int
    param_rows: np.ndarray = None   # rows of consts that hold parameters (params_as_slots)
    param_index: np.ndarray = None  # which parameter each of those rows holds
    n_params: int = 0

    def __len__(self):
        return len(self.ops)


def param_values(node) -> list:
    """The parameter values of ``node`` in the order build(params_as_slots=True) slots
    them (no tracing: a walk mirroring _sdf)."""
    out = []
    def put(v, size):
        out.extend([float(v)] if size == 1 else [float(x) for x in v])
    def walk(nd):
        t = type(nd)
        if t in _EXTRA_LEAVES:
            for nm, sz in _EXTRA_LEAVES[t][1]:
                put(getattr(nd, nm), sz)
        elif t in F.LEAVES:
            for nm, sz in nd.PARAMS:
                put(getattr(nd, nm), sz)
        elif t in F.BLENDS:
            walk(nd.a); walk(nd.b); put(nd.k, 1)
        elif t in F.MAPS:
            for nm, sz in nd.PARAMS:
                put(getattr(nd, nm), sz)
            walk(nd.child)
        else:
            raise Unsupported(t.__name__)
    walk(node)
    return out


def with_params(tape: "Tape", values) -> np.ndarray:
    """``tape.consts`` with the parameter slots refilled from ``values``."""
    c = tape.consts.copy()
    v = np.asarray(values, np.float64)
    c[tape.param_rows, 1] = v[tape.param_index]
    return c


def build(node, params_as_slots: bool = False) -> Tape:
    global _PARAMS
    _PARAMS = [] if params_as_slots else None
    try:
        out, p, _t = trace_scene(node)
        pvals = _PARAMS
    finally:
        _PARAMS = None
    lw = _Lower()
    xyz = [("s", -1), ("s", -2), ("s", -3)]
    res = lw.lower(out, p, xyz)
    if res[0] == "c":   # a constant scene
        res = lw.emit("add", xyz[0], ("c", 0.0))   # never taken in practice
    instrs = lw.instrs
    n_in = len(instrs)
    # last use of every value
    last = {}
    for i, (_op, args) in enumerate(instrs):
        for a in args:
            if a[0] == "s":
                last[a[1]] = i
    last[res[1]] = n_in
    # slots: 0..2 inputs, then constants, then registers
    const_slot: dict[float, int] = {}

    def imm_form(op, args):
        if op in BINARY and len(args) == 2:
            if args[1][0] == "c":
                return IMM_B, args[1][1]
            if args[0][0] == "c":
                return IMM_A, args[0][1]
        return 0, 0.0

    for op, args in instrs:
        imm = imm_form(op, args)[0]
        for a in args:
            if a[0] == "p" or (a[0] == "c" and not imm):
                key = a if a[0] == "p" else (a[1] if a[1] == a[1] else "nan")
                if key not in const_slot:
                    const_slot[key] = 3 + len(const_slot)
    first_reg = 3 + len(const_slot)
    free: list[int] = []
    slot = {-1: 0, -2: 1, -3: 2}
    next_reg = first_reg
    rows = []
    imms = []

    def operand(a):
        if a[0] == "p":
            return const_slot[a]
        if a[0] == "c":
            return const_slot[a[1] if a[1] == a[1] else "nan"]
        return slot[a[1]]

    for v in (-1, -2, -3):
        if v not in last:
            free.append(slot[v])
    for i, (op, args) in enumerate(instrs):
        flag, imm = imm_form(op, args)
        srcs = [0 if (flag and a[0] == "c") else operand(a) for a in args]
        # allocate dst before freeing operands: dst never aliases an operand
        if free:
            d = free.pop()
        else:
            d = next_reg
            next_reg += 1
        slot[i] = d
        for a in set(a for a in args if a[0] == "s"):
            if last[a[1]] == i:
                free.append(slot[a[1]])
        srcs += [0] * (3 - len(srcs))
        rows.append((OPC[op] | flag, d, *srcs))
        imms.append(imm)
    def cval(k):
        if isinstance(k, tuple):
            return pvals[k[1]]
        return float("nan") if k == "nan" else k
    consts = np.array([(s, cval(k)) for k, s in const_slot.items()], dtype=np.float64).reshape(-1, 2)
    keys = list(const_slot)
    prow = np.array([i for i, k in enumerate(keys) if isinstance(k, tuple)], dtype=np.intp)
    pidx = np.array([keys[i][1] for i in prow], dtype=np.intp)
    return Tape(np.array(rows, dtype=np.uint32).reshape(-1, 5), np.array(imms, dtype=np.float64), consts, next_reg,
                slot[res[1]], n_in, prow, pidx, len(pvals) if pvals is not None else 0)


def eval_numpy(tape: Tape, points) -> np.ndarray:
    """The tape interpreted with NumPy (a check on the lowering, not a fast path)."""
    p = np.asarray(points, dtype=np.float64)
    reg = [None] * tape.n_slots
    reg[0], reg[1], reg[2] = p[:, 0], p[:, 1], p[:, 2]
    for s, v in tape.consts:
        reg[int(s)] = np.float64(v)
    with np.errstate(all="ignore"):
        for (op, d, a, b, c), imm in zip(tape.ops, tape.imms):
            o = OPS[op & 0xFF]
            if op & (IMM_A | IMM_B):   # the immediate goes in dst first (dst is no operand)
                reg[d] = np.float64(imm)
                if op & IMM_B:
                    b = d
                else:
                    a = d
            if o == "select":
                reg[d] = np.where(reg[a] != 0, reg[b], reg[c])
            elif o in ("neg", "abs", "sqrt", "sin", "cos", "floor", "exp", "not", "copy"):
                reg[d] = _FOLD[o](reg[a]) if o not in ("not", "copy") else (
                    (reg[a] == 0).astype(np.float64) if o == "not" else reg[a])
            elif o in ("lt", "le", "gt", "ge"):
                reg[d] = {"lt": np.less, "le": np.less_equal, "gt": np.greater,
                          "ge": np.greater_equal}[o](reg[a], reg[b]).astype(np.float64)
            elif o in ("and", "or"):
                f = np.logical_and if o == "and" else np.logical_or
                reg[d] = f(reg[a] != 0, reg[b] != 0).astype(np.float64)
            else:
                reg[d] = _FOLD[o](reg[a], reg[b])
    return np.broadcast_to(reg[tape.out_slot], (len(p),)).copy()
