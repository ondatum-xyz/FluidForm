"""Emit an SDF IR tree as Slang.

The third backend: Slang compiles to Metal, CUDA, HLSL, SPIR-V and more, so
one emitted text reaches targets WGSL does not. Text generation only, so it
imports neither Taichi nor slangpy.

The rules are not written a third time. ``wgsl_emit`` already says, node by
node, what each shape evaluates to, and everything it emits comes from a small
fixed vocabulary (``fn``, ``let`` and ``var``, ``select``, ``vecN<T>``, a few
builtins, an ``array<f32, N>`` and one struct). :func:`translate` rewrites that
vocabulary into Slang, so the two backends cannot drift apart: a new node needs
a WGSL rule and nothing else. A construct the translator does not know is left
alone, and Slang's front end rejects it, which the tests would catch.

The emitted text defines, for a tree, ``float ir_sdf(float3 p, uint b)`` and
expects the host module to declare ``StructuredBuffer<float> P`` before it
(``slang_run`` does).
"""
from __future__ import annotations

import re

from . import nodes as n
from . import wgsl_emit

#: Words that are fine in WGSL but are types, keywords or intrinsics in Slang.
_RESERVED = ("half", "line", "point", "triangle", "sample", "centroid", "linear", "precise", "shared",
             "texture", "buffer", "vector", "matrix", "sampler", "target", "extern", "static", "uniform",
             "fixed", "string", "template", "class", "auto", "export", "double", "signed", "unsigned",
             "packed", "interface", "namespace", "register", "inline", "discard", "in", "out", "inout")

_TYPES = (
    (re.compile(r"\bvec([234])<f32>"), r"float\1"),
    (re.compile(r"\bvec([234])<i32>"), r"int\1"),
    (re.compile(r"\bvec([234])<u32>"), r"uint\1"),
    (re.compile(r"\bvec([234])<bool>"), r"bool\1"),
    (re.compile(r"\bf32\b"), "float"),
    (re.compile(r"\bi32\b"), "int"),
    (re.compile(r"\bu32\b"), "uint"),
)

_RENAMES = (
    (re.compile(r"(?<![\w.])mix\("), "lerp("),
    (re.compile(r"(?<![\w.])fract\("), "frac("),
    (re.compile(r"(?<![\w.])sign\("), "ir_sign("),
    (re.compile(r"(?<![\w.])inverseSqrt\("), "rsqrt("),
)

PRELUDE = """\
float ir_sign(float x) { return x > 0.0 ? 1.0 : (x < 0.0 ? -1.0 : 0.0); }
"""


def _split_args(s: str, start: int):
    """The top-level comma-separated arguments of the call whose '(' is at
    ``start - 1``; returns (args, index just past the closing paren)."""
    depth, args, cur, i = 1, [], [], start
    while True:
        c = s[i]
        if c in "([":
            depth += 1
        elif c in ")]":
            depth -= 1
            if depth == 0:
                break
        if c == "," and depth == 1:
            args.append("".join(cur).strip())
            cur = []
        else:
            cur.append(c)
        i += 1
    args.append("".join(cur).strip())
    return args, i + 1


def _selects(s: str) -> str:
    """WGSL ``select(f, t, c)`` -> Slang ``select(c, t, f)`` (argument order, and
    a vector condition works where ``?:`` is deprecated), innermost first."""
    pat = re.compile(r"(?<![\w.])select\(")
    while True:
        m = None
        for m in pat.finditer(s):
            pass  # the last one: nothing after it has a select inside
        if m is None:
            return s.replace("SEL_(", "select(")
        args, end = _split_args(s, m.end())
        if len(args) != 3:
            raise ValueError(f"select needs 3 arguments: {s[m.start():end]}")
        s = s[:m.start()] + f"SEL_({args[2]}, {args[1]}, {args[0]})" + s[end:]


def _params(text: str) -> str:
    out, depth, cur = [], 0, []
    for c in text:
        if c in "<(":
            depth += 1
        elif c in ">)":
            depth -= 1
        if c == "," and depth == 0:
            out.append("".join(cur))
            cur = []
        else:
            cur.append(c)
    out.append("".join(cur))
    parts = []
    for p in out:
        p = p.strip()
        if not p:
            continue
        name, typ = (x.strip() for x in p.split(":", 1))
        m = re.fullmatch(r"ARR_(\d+)_(.+)", typ)
        parts.append(f"inout {m.group(2)} {name}[{m.group(1)}]" if m else f"{typ} {name}")
    return ", ".join(parts)


def translate(wgsl: str) -> str:
    """The Slang for WGSL emitted by ``wgsl_emit`` (see the module docstring)."""
    s = wgsl
    for w in _RESERVED:  # first: the rewrites below introduce some of these words
        s = re.sub(rf"(?<![\w.]){w}(?![\w(])", w + "_", s)
    # module-level const
    s = re.sub(r"^const (\w+): ([\w<>]+) = ([^;]+);", lambda m: f"static const {m.group(2)} {m.group(1)} = {m.group(3)};",
               s, flags=re.M)
    # structs: fields "a: T," -> "T a;"
    def struct(m):
        fields = [f.strip() for f in m.group(2).split(",") if f.strip()]
        body = " ".join(f"{t.strip()} {n_.strip()};" for n_, t in (f.split(":", 1) for f in fields))
        return f"struct {m.group(1)} {{ {body} }};"
    s = re.sub(r"struct (\w+)\s*\{([^}]*)\}", struct, s)
    # arrays: var name: array<T, N>;
    s = re.sub(r"\bvar (\w+): array<([\w<>]+), (\d+)>;", r"\2 \1[\3] = {};", s)
    # a pointer to an array, as a parameter: the array itself, passed by reference
    s = re.sub(r"(\w+): ptr<function, array<([\w<>]+), (\d+)>>", r"\1: ARR_\3_\2", s)
    s = re.sub(r"(?<!&)&(?=[a-z_])", "", s)
    s = re.sub(r"\(\*(\w+)\)\[", r"\1[", s)
    s = re.sub(r"\bloop \{", "while (true) {", s)
    s = re.sub(r"\bswitch ([\w.]+) \{", r"switch (\1) {", s)
    # functions
    def fn(m):
        ret = m.group(3).strip() if m.group(3) else "void"
        return f"{ret} {m.group(1)}({_params(m.group(2))})"
    s = re.sub(r"\bfn (\w+)\(([^{]*?)\)\s*(?:->\s*([\w<>, ]+?))?\s*(?=\{)", lambda m: fn(m) + " ", s)
    for pat, rep in _TYPES:
        s = pat.sub(rep, s)
    s = _selects(s)
    for pat, rep in _RENAMES:
        s = pat.sub(rep, s)
    return s


def emit_sdf(tree: n.Node, grids: dict | None = None) -> str:
    """Slang for ``tree``: the shared helpers, one function per node and
    ``ir_sdf(p, b)``. Needs ``StructuredBuffer<float> P`` declared by the host
    first. A tree with grids, tables or point sets needs ``grids`` from
    :func:`wgsl_emit.pack_grids`."""
    return PRELUDE + translate(wgsl_emit.emit_sdf(tree, grids))


_BINDING = re.compile(r"@group\(0\) @binding\(\d+\) var<storage, (read|read_write)> (\w+): array<([\w<>]+)>;")
_ENTRY = re.compile(r"@compute\s+@workgroup_size\((\d+)\)\s*fn main\(@builtin\(global_invocation_id\) (\w+): vec3<u32>\)")

#: The kernel's entry point per kind of scene module.
ENTRY = {"eval": "evalMain", "trace": "traceMain", "shade": "shadeMain", "tiles": "tilesMain"}

#: ``C[EVAL_COUNT]`` carries the point count to the eval kernel (WGSL asks the buffer for its length).
EVAL_COUNT = 30


def translate_scene(wgsl: str, kind: str) -> str:
    """Slang for a module from ``wgsl_scene.emit_scene``: the buffer bindings
    become global ``StructuredBuffer``s (the host sets them by name), the
    entry point a Slang compute kernel."""
    s = _BINDING.sub(lambda m: f"{'RWStructuredBuffer' if m.group(1) == 'read_write' else 'StructuredBuffer'}"
                               f"<{m.group(3)}> {m.group(2)};", wgsl)
    s = _ENTRY.sub(lambda m: f'[shader("compute")]\n[numthreads({m.group(1)}, 1, 1)]\n'
                             f"void {ENTRY[kind]}(uint3 {m.group(2)} : SV_DispatchThreadID)", s)
    s = s.replace("arrayLength(&OUT)", f"u32(C[{EVAL_COUNT}])")
    return PRELUDE + translate(s)


def emit_scene(layout, kind: str, **flags) -> str:
    """The Slang module for ``kind`` ('eval', 'trace', 'shade' or 'tiles');
    ``flags`` are those of ``wgsl_scene.emit_scene``."""
    from . import wgsl_scene
    return translate_scene(wgsl_scene.emit_scene(layout, kind, **flags), kind)
