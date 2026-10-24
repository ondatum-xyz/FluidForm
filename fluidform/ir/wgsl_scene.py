"""A scene of many IR objects for the WGSL backend: layout and shader text.

No wgpu or Taichi here; ``wgsl_run.WgslScene`` uploads what this builds. It
mirrors what ``Scene`` does for IR-built grid objects on the Taichi side:

* **Share groups.** Objects with the same ``(structural key, guarded,
  twist_point)`` share one compiled function, ``g{k}_sdf(p, base)``; each
  object reads its values from its own slot range ``P[base ...]``, so
  repeated structures cost one function and an edit costs a buffer write.
* **Slot layout.** An object's PARAMs in ``nodes.param_values`` order, then,
  for a twisted or sheared tree, 9 guard slots: lo(3), hi(3), margin, 1/L,
  child_l (the same layout as ``Scene``, so the guard maths is shared).
* **Guard.** Inside the solid's bounds grown by ``margin`` the field is
  scaled by 1/L; outside it is the distance to the bounds. A root twist with
  no warp below it divides by the stretch at each point's radius instead
  (the per-point guard of Docs/SDF_IR.md), capped at L.
* **BVH.** Objects with finite IR bounds go in a binary tree (median split);
  objects without go in a flat list that is always evaluated.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import analysis, wgsl_emit
from . import nodes as n

GUARD_SLOTS = 9
BVH_STACK = 32
_PAD = 1e-4  # float32 slack on a bounds box


@dataclass
class Group:
    """One compiled structure."""
    index: int
    tree: n.Node                # a representative: only its structure is used
    n_params: int
    guarded: bool
    twist_point: bool
    axis: int

    @property
    def prefix(self) -> str:
        return f"g{self.index}"


def group_key(tree: n.Node) -> tuple:
    guarded = _guarded(tree)
    return (n.structural_key(tree), guarded, _twist_point(tree, guarded))


def _guarded(tree):
    return any(isinstance(nd, (n.Twist, n.Shear)) for nd in n.walk(tree))


def _twist_point(tree, guarded):
    return (guarded and isinstance(tree, n.Twist)
            and not any(isinstance(nd, (n.Twist, n.Shear)) for nd in n.walk(tree.child)))


def object_values(tree: n.Node, guarded: bool, twist_point: bool) -> list[float]:
    """An object's slot values: PARAMs, then its guard slots if guarded."""
    values = list(n.param_values(tree))
    if guarded:
        g = analysis.guard_values(tree)
        lo, hi, margin, inv_l = g or ((0.0,) * 3, (0.0,) * 3, 1e30, 1.0)
        child_l = 1.0
        if g is not None and twist_point:
            region = (np.asarray(lo) - margin, np.asarray(hi) + margin)
            child_l = _twist_child_lipschitz(tree, region)
        values += [*lo, *hi, margin, inv_l, child_l]
    return values


def _twist_child_lipschitz(tree, region):
    """Lipschitz bound of a root twist's child over the region swept round
    its axis (the same rule as analysis.lipschitz)."""
    c = np.asarray(tree.pivot, dtype=float)
    r = analysis._radius_from_axis(region, c, tree.axis)
    lo, hi = np.array(region[0], dtype=float), np.array(region[1], dtype=float)
    for i in range(3):
        if i != tree.axis:
            lo[i], hi[i] = c[i] - r, c[i] + r
    return float(analysis.lipschitz(tree.child, (lo, hi), native=1.0))


class SceneLayout:
    """Groups, slot ranges, parameter values, bounds and BVH for a list of
    trees. Rebuild pieces with :meth:`set_tree` after an edit."""

    def __init__(self, trees):
        self.trees = list(trees)
        if not self.trees:
            raise ValueError("a scene needs at least one object")
        for i, t in enumerate(self.trees):
            if not wgsl_emit.supported(t):
                raise NotImplementedError(f"object {i} has a Native part: no WGSL form")
        self.groups: list[Group] = []
        self.group_of: list[int] = []   # per object
        self.base: list[int] = []       # per object: first slot
        by_key: dict[tuple, int] = {}
        offset = 0
        for t in self.trees:
            key = group_key(t)
            if key not in by_key:
                by_key[key] = len(self.groups)
                g = key[1]
                self.groups.append(Group(len(self.groups), t, len(n.param_values(t)), g, key[2],
                                         t.axis if key[2] else 0))
            gi = by_key[key]
            self.group_of.append(gi)
            self.base.append(offset)
            offset += self.groups[gi].n_params + (GUARD_SLOTS if self.groups[gi].guarded else 0)
        self.n_slots = offset
        self.params = np.zeros(max(offset, 1), np.float32)
        self.bounds: list = [None] * len(self.trees)
        self._keys = [group_key(t) for t in self.trees]
        for i, t in enumerate(self.trees):
            self._load(i)
        self.build_bvh()

    def _load(self, i):
        g = self.groups[self.group_of[i]]
        v = object_values(self.trees[i], g.guarded, g.twist_point)
        self.params[self.base[i]:self.base[i] + len(v)] = v
        b = analysis.finite_bounds(self.trees[i])
        self.bounds[i] = None if b is None else (np.asarray(b[0]) - _PAD, np.asarray(b[1]) + _PAD)

    def set_tree(self, i: int, tree: n.Node) -> None:
        """Replace object ``i`` by a tree of the same structure; reloads its
        slots and bounds and rebuilds the BVH. Pipelines are unaffected."""
        if group_key(tree) != self._keys[i]:
            raise ValueError("a different structure needs a new scene")
        self.trees[i] = tree
        self._load(i)
        self.build_bvh()

    # --- BVH --------------------------------------------------------------
    def build_bvh(self) -> None:
        """Median-split tree over the bounded objects. ``nodes`` is
        (N, 8) float32: lo(3), a, hi(3), b with a, b int32 bit patterns;
        a leaf has a = -1 and b = object index, an interior node a, b =
        children. ``unbounded`` lists the objects with no finite bounds."""
        bounded = [i for i, b in enumerate(self.bounds) if b is not None]
        self.unbounded = np.asarray([i for i, b in enumerate(self.bounds) if b is None],
                                    np.uint32)
        rows: list = []

        def build(ids):
            at = len(rows)
            rows.append(None)
            lo = np.min([self.bounds[i][0] for i in ids], axis=0)
            hi = np.max([self.bounds[i][1] for i in ids], axis=0)
            if len(ids) == 1:
                rows[at] = (lo, -1, hi, ids[0])
                return at
            c = np.asarray([(self.bounds[i][0] + self.bounds[i][1]) / 2 for i in ids])
            axis = int(np.argmax(c.max(axis=0) - c.min(axis=0)))
            order = [ids[k] for k in np.argsort(c[:, axis], kind="stable")]
            mid = len(order) // 2
            left = build(order[:mid])
            right = build(order[mid:])
            rows[at] = (lo, left, hi, right)
            return at

        if bounded:
            build(bounded)
        self.n_nodes = len(rows)
        arr = np.zeros((max(len(rows), 1), 8), np.float32)
        ints = arr.view(np.int32)
        for k, (lo, a, hi, b) in enumerate(rows):
            arr[k, 0:3], arr[k, 4:7] = lo, hi
            ints[k, 3], ints[k, 7] = a, b
        self.nodes = arr
        self.obj_table = np.zeros((len(self.trees), 4), np.uint32)
        self.obj_table[:, 0] = self.group_of
        self.obj_table[:, 1] = self.base


# --- WGSL ------------------------------------------------------------------

def _group_fn(g: Group) -> str:
    """g{k}(p, b): the group's field with its step guard applied."""
    body = [f"fn {g.prefix}_field(p: vec3<f32>, b: u32) -> f32 {{",
            f"    var d = {g.prefix}_sdf(p, b);"]
    if g.guarded:
        gi = g.n_params
        a = "xyz"
        r2 = " + ".join(f"q.{a[i]} * q.{a[i]}" for i in range(3) if i != g.axis)
        body += [
            f"    let g = b + {gi}u;",
            "    let lo = vec3<f32>(P[g], P[g + 1u], P[g + 2u]);",
            "    let hi = vec3<f32>(P[g + 3u], P[g + 4u], P[g + 5u]);",
            "    let outside = length(max(max(lo - p, p - hi), vec3<f32>(0.0)));",
            "    if (outside > P[g + 6u]) {",
            "        d = outside;",
        ]
        if g.twist_point:
            body += [
                "    } else {",
                "        // A step of at most |d| stays within radius r + |d| of the twist axis,",
                "        // where the twist stretches space by at most (a + sqrt(a^2 + 4)) / 2.",
                "        let q = p - vec3<f32>(P[b + 1u], P[b + 2u], P[b + 3u]);",
                f"        let r2 = {r2};",
                "        let a = abs(P[b]) * (sqrt(r2) + abs(d));",
                "        let l_p = 0.5 * (a + sqrt(a * a + 4.0)) * P[g + 8u];",
                "        d = d / min(l_p, 1.0 / P[g + 7u]);",
                "    }",
            ]
        else:
            body += ["    } else {", "        d = d * P[g + 7u];", "    }"]
    body += ["    return d;", "}", ""]
    return "\n".join(body)


_BINDINGS = """\
struct Node {{ lo: vec3<f32>, a: i32, hi: vec3<f32>, b: i32 }}

@group(0) @binding(0) var<storage, read> P: array<f32>;
@group(0) @binding(1) var<storage, read> OBJ: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> NODES: array<Node>;
@group(0) @binding(3) var<storage, read> UNB: array<u32>;
@group(0) @binding(4) var<storage, read> C: array<f32>;
{inp}@group(0) @binding(6) var<storage, read_write> OUT: array<vec4<f32>>;
"""

# C: cam(0..2) right(4..6) up(8..10) fwd(12..14) w h t_max eps max_steps (16..20)
#    n_unbounded(21) n_nodes(22)
_FIELD = """
fn eval_obj(i: u32, p: vec3<f32>) -> f32 {{
    let o = OBJ[i];
    switch o.x {{
{cases}        default: {{ return 1e30; }}
    }}
}}

fn slab(lo: vec3<f32>, hi: vec3<f32>, ro: vec3<f32>, inv: vec3<f32>) -> vec2<f32> {{
    let t0 = (lo - ro) * inv;
    let t1 = (hi - ro) * inv;
    let tn = min(t0, t1);
    let tf = max(t0, t1);
    return vec2<f32>(max(max(tn.x, tn.y), tn.z), min(min(tf.x, tf.y), tf.z));
}}

fn box_dist(lo: vec3<f32>, hi: vec3<f32>, p: vec3<f32>) -> f32 {{
    return length(max(max(lo - p, p - hi), vec3<f32>(0.0)));
}}

// Lower bound for node `nd` as seen from p (or from the ray at t when
// RAY_AWARE): a miss is 1e30, so the node is dropped.
fn node_bound(nd: Node, p: vec3<f32>, ro: vec3<f32>, inv: vec3<f32>, t: f32) -> f32 {{
    if (RAY_AWARE) {{
        let s = slab(nd.lo, nd.hi, ro, inv);
        if (s.y < t || s.x > s.y) {{ return 1e30; }}
        return max(s.x - t, 0.0);
    }}
    return box_dist(nd.lo, nd.hi, p);
}}

// Scene field at p: (distance, object id). With RAY_AWARE, boxes the ray
// misses are dropped and boxes ahead of it bound the step by their entry
// distance (id -1: not a hit candidate), so the result is a bound along
// this ray only.
fn scene_field(p: vec3<f32>, ro: vec3<f32>, inv: vec3<f32>, t: f32, eps: f32) -> vec2<f32> {{
    var best = 1e30;
    var best_id = -1.0;
    let n_unb = u32(C[21]);
    for (var k = 0u; k < n_unb; k = k + 1u) {{
        let o = UNB[k];
        let d = eval_obj(o, p);
        if (d < best) {{ best = d; best_id = f32(o); }}
    }}
    if (C[22] > 0.5) {{
        var stack: array<i32, {stack}>;
        var bound: array<f32, {stack}>;
        var sp = 1;
        stack[0] = 0;
        bound[0] = node_bound(NODES[0], p, ro, inv, t);
        loop {{
            if (sp == 0) {{ break; }}
            sp = sp - 1;
            if (bound[sp] >= best) {{ continue; }}
            let nd = NODES[stack[sp]];
            if (nd.a < 0) {{
                if (RAY_AWARE && bound[sp] > eps) {{
                    best = bound[sp];
                    best_id = -1.0;
                }} else {{
                    let o = u32(nd.b);
                    let d = eval_obj(o, p);
                    if (d < best) {{ best = d; best_id = f32(o); }}
                }}
            }} else {{
                let ca = NODES[nd.a];
                let cb = NODES[nd.b];
                let ba = node_bound(ca, p, ro, inv, t);
                let bb = node_bound(cb, p, ro, inv, t);
                // Push the farther child first so the nearer pops first.
                if (ba <= bb) {{
                    if (bb < best) {{ stack[sp] = nd.b; bound[sp] = bb; sp = sp + 1; }}
                    if (ba < best) {{ stack[sp] = nd.a; bound[sp] = ba; sp = sp + 1; }}
                }} else {{
                    if (ba < best) {{ stack[sp] = nd.a; bound[sp] = ba; sp = sp + 1; }}
                    if (bb < best) {{ stack[sp] = nd.b; bound[sp] = bb; sp = sp + 1; }}
                }}
            }}
        }}
    }}
    return vec2<f32>(best, best_id);
}}
"""

_EVAL_MAIN = """
@compute @workgroup_size({wg})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.x;
    if (i >= arrayLength(&OUT)) {{ return; }}
    let r = scene_field(IN[i].xyz, vec3<f32>(0.0), vec3<f32>(1.0), 0.0, 0.0);
    OUT[i] = vec4<f32>(r.x, r.y, 0.0, 0.0);
}}
"""

_TRACE_MAIN = """
@compute @workgroup_size({wg})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let idx = gid.x;
    let w = u32(C[16]);
    let h = u32(C[17]);
    if (idx >= w * h) {{ return; }}
    let i = idx / h;
    let j = idx % h;
    let cam = vec3<f32>(C[0], C[1], C[2]);
    let right = vec3<f32>(C[4], C[5], C[6]);
    let up = vec3<f32>(C[8], C[9], C[10]);
    let fwd = vec3<f32>(C[12], C[13], C[14]);
    let u = (f32(i) - 0.5 * C[16]) / C[17];
    let v = (f32(j) - 0.5 * C[17]) / C[17];
    let rd = normalize(u * right + v * up + 1.5 * fwd);
    var s = rd;
    if (abs(s.x) < 1e-20) {{ s.x = 1e-20; }}
    if (abs(s.y) < 1e-20) {{ s.y = 1e-20; }}
    if (abs(s.z) < 1e-20) {{ s.z = 1e-20; }}
    let inv = vec3<f32>(1.0) / s;
    let t_max = C[18];
    let eps = C[19];
    var t = 0.0;
    var hit = -1.0;
    var hit_id = -1.0;
    var steps = 0u;
    for (var k = 0u; k < u32(C[20]); k = k + 1u) {{
        steps = steps + 1u;
        let r = scene_field(cam + t * rd, cam, inv, t, eps);
        if (r.x < eps && r.y >= 0.0) {{ hit = t; hit_id = r.y; break; }}
        t = t + max(r.x, eps);
        if (t > t_max) {{ break; }}
    }}
    OUT[idx] = vec4<f32>(hit, hit_id, f32(steps), 0.0);
}}
"""


def emit_scene(layout: SceneLayout, kind: str, ray_aware: bool = True, workgroup: int = 64) -> str:
    """The module for ``kind`` ('eval' or 'trace'): helpers, every group's
    functions, the field, and the kernel."""
    parts = [wgsl_emit.PRELUDE]
    cases = ""
    for g in layout.groups:
        parts.append(wgsl_emit.emit_nodes(g.tree, g.prefix))
        parts.append(_group_fn(g))
        cases += f"        case {g.index}u: {{ return {g.prefix}_field(p, o.y); }}\n"
    inp = "@group(0) @binding(5) var<storage, read> IN: array<vec4<f32>>;\n" if kind == "eval" else ""
    head = _BINDINGS.format(inp=inp)
    flag = f"const RAY_AWARE: bool = {'true' if (ray_aware and kind == 'trace') else 'false'};\n"
    field = _FIELD.format(cases=cases, stack=BVH_STACK)
    main = (_EVAL_MAIN if kind == "eval" else _TRACE_MAIN).format(wg=workgroup)
    return head + flag + "\n".join(parts) + field + main
