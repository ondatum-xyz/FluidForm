"""Counterfactual: run the spike's scalar tape (fluidform/ir/tape.py) with existing
pip packages instead of our own Rust wheel.

* numexpr: the tape compiled to numexpr expressions (single-use values inlined,
  multi-use values materialised), evaluated on whole arrays or in blocks.
* numba interpreter: @njit(parallel=True) SoA chunk interpreter, the Rust design.
* numba codegen: Python source generated per scene (straight-line scalar code
  per point inside a prange), compiled by numba.
"""
from __future__ import annotations

import math
import numpy as np
from fluidform.ir import tape as T

OPS, IMM_A, IMM_B = T.OPS, T.IMM_A, T.IMM_B
UNARY = {"neg", "abs", "sqrt", "sin", "cos", "floor", "exp", "not", "copy"}


def ssa(tp: T.Tape):
    """Rebuild SSA from the register tape: list of (op, operand-refs), out ref.

    A ref is ("in", k) for x/y/z, ("c", value) for constants/immediates, ("v", i)
    for the result of instruction i."""
    cur = {0: ("in", 0), 1: ("in", 1), 2: ("in", 2)}
    for s, v in tp.consts:
        cur[int(s)] = ("c", float(v))
    prog = []
    for i, ((op, d, a, b, c), imm) in enumerate(zip(tp.ops.tolist(), tp.imms.tolist())):
        o = OPS[op & 0xFF]
        if o in UNARY:
            args = [cur[a]]
        elif o == "select":
            args = [cur[a], cur[b], cur[c]]
        else:
            ra = ("c", imm) if op & IMM_A else cur[a]
            rb = ("c", imm) if op & IMM_B else cur[b]
            args = [ra, rb]
        prog.append((o, args))
        cur[d] = ("v", i)
    return prog, cur[tp.out_slot]


# ------------------------------------------------------------------ numexpr

def _lit(v):
    if v != v or v in (math.inf, -math.inf):
        return None
    r = repr(float(v))
    return f"({r})" if v < 0 or r.startswith("-") else r


_NE_BIN = {"add": "({} + {})", "sub": "({} - {})", "mul": "({} * {})", "div": "({} / {})",
           "atan2": "arctan2({}, {})", "min": "minimum({}, {})", "max": "maximum({}, {})",
           "hypot": "hypot({}, {})",
           "lt": "where({} < {}, 1.0, 0.0)", "le": "where({} <= {}, 1.0, 0.0)",
           "gt": "where({} > {}, 1.0, 0.0)", "ge": "where({} >= {}, 1.0, 0.0)",
           "and": "where(({} != 0) & ({} != 0), 1.0, 0.0)", "or": "where(({} != 0) | ({} != 0), 1.0, 0.0)"}
_NE_UN = {"neg": "(-{})", "abs": "abs({})", "sqrt": "sqrt({})", "sin": "sin({})", "cos": "cos({})",
          "floor": "floor({})", "exp": "exp({})", "not": "where({} == 0, 1.0, 0.0)", "copy": "{}"}


class NumexprTape:
    """max_ops bounds the size of one expression (numexpr has <=255 registers)."""

    def __init__(self, tp: T.Tape, max_ops=60, max_inputs=24, opt="none"):
        self.opt = opt
        import numexpr as ne
        prog, out = ssa(tp)
        uses = [0] * len(prog)
        for _o, args in prog:
            for r in args:
                if r[0] == "v":
                    uses[r[1]] += 1
        uses_out = out
        if out[0] == "v":
            uses[out[1]] += 1
        self.special = {}   # name -> value for inf/nan constants
        expr = {}           # i -> (string, n_ops, set(input names))
        steps = []          # (name, NumExpr, input names)
        names = {("in", 0): "x", ("in", 1): "y", ("in", 2): "z"}

        def ref(r):
            if r[0] == "c":
                s = _lit(r[1])
                if s is None:
                    nm = f"k{len(self.special)}"
                    self.special[nm] = np.float64(r[1])
                    return nm, 0, {nm}
                return s, 0, set()
            if r[0] == "in":
                return names[r], 0, {names[r]}
            return expr[r[1]]

        def materialise(i):
            s, _n, ins = expr[i]
            nm = f"v{i}"
            steps.append((nm, s, sorted(ins)))
            expr[i] = (nm, 0, {nm})

        for i, (o, args) in enumerate(prog):
            parts = [ref(r) for r in args]
            if o == "select":
                (c, nc, ic), (t, nt, it), (f, nf, if_) = parts
                s = f"where({c} != 0, {t}, {f})"
                expr[i] = (s, nc + nt + nf + 1, ic | it | if_)
            elif o in _NE_UN:
                expr[i] = (_NE_UN[o].format(parts[0][0]), parts[0][1] + 1, set(parts[0][2]))
            else:
                expr[i] = (_NE_BIN[o].format(parts[0][0], parts[1][0]), parts[0][1] + parts[1][1] + 1,
                           parts[0][2] | parts[1][2])
            if uses[i] != 1 or expr[i][1] >= max_ops or len(expr[i][2]) >= max_inputs:
                materialise(i)
        if out[0] == "v":
            if expr[out[1]][0] != f"v{out[1]}":
                materialise(out[1])
            self.out = f"v{out[1]}"
        else:
            self.out = names[out]
        # last use of every materialised name -> free early
        last = {}
        for k, (_nm, _s, ins) in enumerate(steps):
            for v in ins:
                last[v] = k
        self.steps, self.srcs = [], []
        for k, (nm, s, ins) in enumerate(steps):
            sig = [(v, np.float64) for v in ins]
            # optimization="none": the default "moderate" rewrites x / c as x * (1/c) (not bitwise)
            fn = ne.NumExpr(s, signature=sig, optimization=self.opt)
            dead = [v for v in ins if last[v] == k and v not in ("x", "y", "z") and v != self.out]
            self.steps.append((nm, fn, ins, dead))
            self.srcs.append(s)
        self.n_ops = len(prog)

    def eval(self, pts, block=None):
        pts = np.asarray(pts, dtype=np.float64)
        if block is None:
            return self._eval(pts)
        out = np.empty(len(pts))
        for s in range(0, len(pts), block):
            out[s:s + block] = self._eval(pts[s:s + block])
        return out

    def _eval(self, pts):
        env = {"x": np.ascontiguousarray(pts[:, 0]), "y": np.ascontiguousarray(pts[:, 1]),
               "z": np.ascontiguousarray(pts[:, 2])}
        for k, v in self.special.items():
            env[k] = np.full(len(pts), v)
        for nm, fn, ins, dead in self.steps:
            env[nm] = fn(*[env[v] for v in ins])
            for v in dead:
                del env[v]
        r = env[self.out]
        return np.broadcast_to(r, (len(pts),)).copy() if r.ndim == 0 else r


# ------------------------------------------------------------------ numba interpreter

CH = 256
TASK = 16
_numba_interp = None


def _build_interp():
    import numba as nb
    from numba import njit, prange

    @njit(inline="always")
    def np_min(a, b):
        if a < b or a != a:
            return a
        if b != b or b <= a:
            return b
        return a

    @njit(inline="always")
    def np_max(a, b):
        if a > b or a != a:
            return a
        if b != b or b >= a:
            return b
        return a

    @njit(fastmath=False, boundscheck=False, error_model="numpy")
    def run_chunk(ops, imms, buf, pts, out, start, m, out_slot):
        for i in range(m):
            buf[0, i] = pts[start + i, 0]
            buf[1, i] = pts[start + i, 1]
            buf[2, i] = pts[start + i, 2]
        for k in range(ops.shape[0]):
            op = ops[k, 0]
            code = op & 0xFF
            d = buf[ops[k, 1]]
            imm = imms[k]
            ia = op & 0x200
            ib = op & 0x100
            a = buf[ops[k, 2]]
            b = buf[ops[k, 3]]
            if code <= 3 or (code >= 11 and code <= 20):
                if code == 0:
                    if ib:
                        for i in range(CH): d[i] = a[i] + imm
                    elif ia:
                        for i in range(CH): d[i] = imm + b[i]
                    else:
                        for i in range(CH): d[i] = a[i] + b[i]
                elif code == 1:
                    if ib:
                        for i in range(CH): d[i] = a[i] - imm
                    elif ia:
                        for i in range(CH): d[i] = imm - b[i]
                    else:
                        for i in range(CH): d[i] = a[i] - b[i]
                elif code == 2:
                    if ib:
                        for i in range(CH): d[i] = a[i] * imm
                    elif ia:
                        for i in range(CH): d[i] = imm * b[i]
                    else:
                        for i in range(CH): d[i] = a[i] * b[i]
                elif code == 3:
                    if ib:
                        for i in range(CH): d[i] = a[i] / imm
                    elif ia:
                        for i in range(CH): d[i] = imm / b[i]
                    else:
                        for i in range(CH): d[i] = a[i] / b[i]
                else:
                    for i in range(CH):
                        x = imm if ia else a[i]
                        y = imm if ib else b[i]
                        if code == 11:
                            r = math.atan2(x, y)
                        elif code == 12:
                            r = np_min(x, y)
                        elif code == 13:
                            r = np_max(x, y)
                        elif code == 14:
                            r = math.hypot(x, y)
                        elif code == 15:
                            r = 1.0 if x < y else 0.0
                        elif code == 16:
                            r = 1.0 if x <= y else 0.0
                        elif code == 17:
                            r = 1.0 if x > y else 0.0
                        elif code == 18:
                            r = 1.0 if x >= y else 0.0
                        elif code == 19:
                            r = 1.0 if (x != 0.0 and y != 0.0) else 0.0
                        else:
                            r = 1.0 if (x != 0.0 or y != 0.0) else 0.0
                        d[i] = r
            elif code == 4:
                for i in range(CH): d[i] = -a[i]
            elif code == 5:
                for i in range(CH): d[i] = abs(a[i])
            elif code == 6:
                for i in range(CH): d[i] = math.sqrt(a[i])
            elif code == 7:
                for i in range(CH): d[i] = math.sin(a[i])
            elif code == 8:
                for i in range(CH): d[i] = math.cos(a[i])
            elif code == 9:
                for i in range(CH): d[i] = math.floor(a[i])
            elif code == 10:
                for i in range(CH): d[i] = math.exp(a[i])
            elif code == 21:
                for i in range(CH): d[i] = 1.0 if a[i] == 0.0 else 0.0
            elif code == 22:
                c = buf[ops[k, 4]]
                for i in range(CH): d[i] = b[i] if a[i] != 0.0 else c[i]
            else:
                for i in range(CH): d[i] = a[i]
        for i in range(m):
            out[start + i] = buf[out_slot, i]

    @njit(parallel=True, fastmath=False, boundscheck=False, error_model="numpy")
    def run(ops, imms, cslots, cvals, n_slots, out_slot, pts, out):
        n = pts.shape[0]
        nch = (n + CH - 1) // CH
        ntask = (nch + TASK - 1) // TASK
        for t in prange(ntask):
            buf = np.zeros((n_slots, CH))
            for j in range(cslots.shape[0]):
                buf[cslots[j], :] = cvals[j]
            for c in range(t * TASK, min(nch, (t + 1) * TASK)):
                start = c * CH
                m = min(CH, n - start)
                run_chunk(ops, imms, buf, pts, out, start, m, out_slot)

    return run


class NumbaInterp:
    def __init__(self, tp: T.Tape):
        global _numba_interp
        if _numba_interp is None:
            _numba_interp = _build_interp()
        self.run = _numba_interp
        self.ops = np.ascontiguousarray(tp.ops.astype(np.int64))
        self.imms = np.ascontiguousarray(tp.imms)
        self.cslots = tp.consts[:, 0].astype(np.int64).copy()
        self.cvals = tp.consts[:, 1].copy()
        self.n_slots, self.out_slot = tp.n_slots, tp.out_slot

    def eval(self, pts):
        out = np.empty(len(pts))
        self.run(self.ops, self.imms, self.cslots, self.cvals, self.n_slots, self.out_slot,
                 np.ascontiguousarray(pts, dtype=np.float64), out)
        return out


# ------------------------------------------------------------------ numba codegen

_PY_BIN = {"add": "{} + {}", "sub": "{} - {}", "mul": "{} * {}", "div": "{} / {}",
           "atan2": "math.atan2({}, {})", "min": "np_min({}, {})", "max": "np_max({}, {})",
           "hypot": "math.hypot({}, {})", "lt": "1.0 if {} < {} else 0.0", "le": "1.0 if {} <= {} else 0.0",
           "gt": "1.0 if {} > {} else 0.0", "ge": "1.0 if {} >= {} else 0.0",
           "and": "1.0 if ({} != 0.0 and {} != 0.0) else 0.0", "or": "1.0 if ({} != 0.0 or {} != 0.0) else 0.0"}
_PY_UN = {"neg": "-{}", "abs": "abs({})", "sqrt": "_sqrt({})", "sin": "math.sin({})", "cos": "math.cos({})",
          "floor": "math.floor({})", "exp": "math.exp({})", "not": "1.0 if {} == 0.0 else 0.0", "copy": "{}"}


def codegen_source(tp: T.Tape):
    prog, out = ssa(tp)
    consts = {}

    def r(x):
        if x[0] == "in":
            return "xyz"[x[1]]
        if x[0] == "v":
            return f"v{x[1]}"
        v = x[1]
        if v != v or v in (math.inf, -math.inf):
            nm = f"K{len(consts)}"
            consts[nm] = v
            return nm
        return f"({float(v)!r})"

    body = []
    for i, (o, args) in enumerate(prog):
        a = [r(x) for x in args]
        if o == "select":
            s = f"{a[1]} if {a[0]} != 0.0 else {a[2]}"
        elif o in _PY_UN:
            s = _PY_UN[o].format(*a)
        else:
            s = _PY_BIN[o].format(*a)
        body.append(f"        v{i} = {s}")
    res = r(out)
    kdefs = "".join(f"    {k} = {v!r}\n".replace("nan", "np.nan").replace("inf", "np.inf") for k, v in consts.items())
    src = (f"def kernel(pts, out):\n{kdefs}"
           f"    for i in prange(pts.shape[0]):\n"
           f"        x = pts[i, 0]\n        y = pts[i, 1]\n        z = pts[i, 2]\n"
           + "\n".join(body) + f"\n        out[i] = {res}\n")
    return src


class NumbaCodegen:
    def __init__(self, tp: T.Tape, parallel=True):
        import numba as nb
        src = codegen_source(tp)

        @nb.njit(inline="always")
        def np_min(a, b):
            if a < b or a != a:
                return a
            if b != b or b <= a:
                return b
            return a

        @nb.njit(inline="always")
        def np_max(a, b):
            if a > b or a != a:
                return a
            if b != b or b >= a:
                return b
            return a

        @nb.njit(inline="always", error_model="numpy")
        def _sqrt(a):
            return math.sqrt(a)

        g = {"math": math, "np": np, "prange": nb.prange, "np_min": np_min, "np_max": np_max, "_sqrt": _sqrt}
        exec(compile(src, f"<tape-{len(tp)}>", "exec"), g)
        self.kernel = nb.njit(parallel=parallel, fastmath=False, boundscheck=False, error_model="numpy")(g["kernel"])
        self.src_lines = src.count("\n")

    def compile(self, pts):
        self.eval(pts[:16])

    def eval(self, pts):
        out = np.empty(len(pts))
        self.kernel(np.ascontiguousarray(pts, dtype=np.float64), out)
        return out
