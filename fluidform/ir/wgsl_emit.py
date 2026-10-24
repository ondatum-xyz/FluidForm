"""Emit an SDF IR tree as WGSL.

The second backend (phase 4 of Docs/SDF_IR.md): text generation only, so it
imports neither Taichi nor wgpu. The rules mirror ``taichi_lower`` node for
node: the tree's *structure* (node types and STATIC fields) becomes code, and
every PARAM is read from a storage buffer ``P`` at ``P[b + slot]``, with
slots in ``nodes.param_values`` order and ``b`` a run-time base. Two trees of
one structure therefore emit identical text, whatever their values.

The emitted text defines, for a tree:

    fn ir_sdf(p: vec3<f32>, b: u32) -> f32

and expects the host module to declare ``P`` (``wgsl_run`` does). ``Native``
has no WGSL form: :func:`emit_sdf` raises ``NotImplementedError`` for it.
"""
from __future__ import annotations

from . import nodes as n

#: Declared by the host module; the emitted functions read their PARAMs here.
PARAM_BUFFER = "P"

PRELUDE = """\
const IR_PI: f32 = 3.14159265358979;

fn ir_rotate(v: vec3<f32>, q: vec4<f32>) -> vec3<f32> {
    let uv = cross(q.xyz, v);
    let uuv = cross(q.xyz, uv);
    return v + 2.0 * (q.w * uv + uuv);
}

fn ir_union(d1: f32, d2: f32, k: f32) -> f32 {
    var res = min(d1, d2);
    if (k > 0.0) {
        let h = clamp(0.5 + 0.5 * (d2 - d1) / k, 0.0, 1.0);
        res = mix(d2, d1, h) - k * h * (1.0 - h);
    }
    return res;
}

fn ir_subtract(d1: f32, d2: f32, k: f32) -> f32 {
    var res = max(d1, -d2);
    if (k > 0.0) {
        let h = clamp(0.5 - 0.5 * (d1 + d2) / k, 0.0, 1.0);
        res = mix(d1, -d2, h) + k * h * (1.0 - h);
    }
    return res;
}

fn ir_intersect(d1: f32, d2: f32, k: f32) -> f32 {
    var res = max(d1, d2);
    if (k > 0.0) {
        let h = clamp(0.5 - 0.5 * (d2 - d1) / k, 0.0, 1.0);
        res = mix(d2, d1, h) + k * h * (1.0 - h);
    }
    return res;
}
"""

_AXIS = "xyz"


def emit_sdf(tree: n.Node) -> str:
    """WGSL for ``tree``: the shared helpers, one function per node, and
    ``ir_sdf(p, b)``. Needs ``P`` declared by the host module."""
    return PRELUDE + "\n" + emit_nodes(tree, "ir")


def emit_nodes(tree: n.Node, prefix: str) -> str:
    """Just ``tree``'s functions, named ``{prefix}_n0`` ... and the root
    ``{prefix}_sdf(p, b)``, for a module that holds several trees (a scene's
    share groups). The shared helpers (``PRELUDE``) are the caller's to add,
    once."""
    parts: list[str] = []
    _emit(tree, 0, [0], parts, prefix)
    return ("\n".join(parts)
            + f"\nfn {prefix}_sdf(p: vec3<f32>, b: u32) -> f32 {{ return {prefix}_n0(p, b); }}\n")


def supported(tree: n.Node) -> bool:
    """Whether every node of ``tree`` has a WGSL form (no ``Native``)."""
    return not any(isinstance(nd, n.Native) for nd in n.walk(tree))


def _p(o: int) -> str:
    return f"{PARAM_BUFFER}[b + {o}u]"


def _vec3(o: int) -> str:
    return f"vec3<f32>({_p(o)}, {_p(o + 1)}, {_p(o + 2)})"


def _emit(node: n.Node, o: int, counter: list[int], out: list[str],
          prefix: str) -> tuple[str, int]:
    """Append node's function to ``out``; return (its name, next free slot).
    Function names count nodes in pre-order, so they follow structure only."""
    name = f"{prefix}_n{counter[0]}"
    counter[0] += 1
    sig = f"fn {name}(p: vec3<f32>, b: u32) -> f32"
    t = type(node)
    if t is n.Native:
        raise NotImplementedError(
            f"{node!r} is an opaque Taichi function: it has no WGSL form")
    if t is n.Sphere:
        out.append(f"{sig} {{ return length(p) - {_p(o)}; }}\n")
        return name, o + 1
    if t is n.Box:
        out.append(f"{sig} {{\n"
                   f"    let d = abs(p) - {_vec3(o)};\n"
                   f"    return length(max(d, vec3<f32>(0.0))) + min(max(d.x, max(d.y, d.z)), 0.0);\n"
                   f"}}\n")
        return name, o + 3
    if t is n.Gyroid:
        val = "-val" if node.invert else "val"
        d = f"{val} - {_p(o + 1)}" if node.sheet else f"abs({val}) - {_p(o + 1)}"
        out.append(f"{sig} {{\n"
                   f"    let freq = 2.0 * IR_PI / {_p(o)};\n"
                   f"    let sp = p * freq;\n"
                   f"    let val = sin(sp.x) * cos(sp.y) + sin(sp.y) * cos(sp.z) + sin(sp.z) * cos(sp.x);\n"
                   f"    return 0.5 * ({d}) / freq;\n"
                   f"}}\n")
        return name, o + 2
    if t is n.Transform:
        child, end = _emit(node.child, o + 7, counter, out, prefix)
        out.append(f"{sig} {{\n"
                   f"    let q_inv = vec4<f32>(-{_p(o + 3)}, -{_p(o + 4)}, -{_p(o + 5)}, {_p(o + 6)});\n"
                   f"    return {child}(ir_rotate(p - {_vec3(o)}, q_inv), b);\n"
                   f"}}\n")
        return name, end
    if t is n.Twist:
        child, end = _emit(node.child, o + 4, counter, out, prefix)
        ax = node.axis
        i, j = [c for c in range(3) if c != ax]
        u, v = _AXIS[i], _AXIS[j]
        # q[i] = c*r[i] - s*r[j]; q[j] = s*r[i] + c*r[j] (GeometryObject.twist)
        q = ["r.x", "r.y", "r.z"]
        q[i] = f"cs * r.{u} - sn * r.{v}"
        q[j] = f"sn * r.{u} + cs * r.{v}"
        out.append(f"{sig} {{\n"
                   f"    let c = {_vec3(o + 1)};\n"
                   f"    let r = p - c;\n"
                   f"    let a = {_p(o)} * r.{_AXIS[ax]};\n"
                   f"    let cs = cos(a);\n"
                   f"    let sn = sin(a);\n"
                   f"    return {child}(vec3<f32>({q[0]}, {q[1]}, {q[2]}) + c, b);\n"
                   f"}}\n")
        return name, end
    if t is n.Shear:
        child, end = _emit(node.child, o + 9, counter, out, prefix)
        out.append(f"{sig} {{\n"
                   f"    let c = {_vec3(o + 6)};\n"
                   f"    let r = p - c;\n"
                   f"    let q = vec3<f32>(r.x + r.y * {_p(o)} + r.z * {_p(o + 1)},\n"
                   f"                      r.y + r.x * {_p(o + 2)} + r.z * {_p(o + 3)},\n"
                   f"                      r.z + r.x * {_p(o + 4)} + r.y * {_p(o + 5)});\n"
                   f"    return {child}(q + c, b);\n"
                   f"}}\n")
        return name, end
    if t is n.Shell:
        child, end = _emit(node.child, o + 1, counter, out, prefix)
        out.append(f"{sig} {{ return abs({child}(p, b)) - {_p(o)}; }}\n")
        return name, end
    if t in _BLEND:
        fa, mid = _emit(node.a, o + 1, counter, out, prefix)
        fb, end = _emit(node.b, mid, counter, out, prefix)
        out.append(f"{sig} {{ return {_BLEND[t]}({fa}(p, b), {fb}(p, b), {_p(o)}); }}\n")
        return name, end
    raise TypeError(f"no WGSL rule for {t.__name__}")


_BLEND = {n.Union: "ir_union", n.Subtract: "ir_subtract", n.Intersect: "ir_intersect"}
