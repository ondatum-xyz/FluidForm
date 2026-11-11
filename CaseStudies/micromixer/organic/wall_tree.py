"""Size the reagent (B) tree for slots that are mirror-symmetric at the channel walls, and add it to organic_design.json.

Stripes of A and B at the channel's inlet mix evenly only if the wall sits where a mirror image continues the
pattern: through the middle of a slot. With A on the pitch lam (width f lam) and B filling the rest, that puts half a
B slot at each wall: 9 B slots (a half, seven whole, a half) beside A's 8. Half a slot carries half the flow, so the
reagent tree has 9 leaves, the two end ones at half flow:

    leaf flow   .5   1   1   1   1   1   1   1   .5      (centre leaf straight on from the root)

The tree splits 3.5 | 1 | 3.5 at the root, each 3.5 into 1.5 (the half leaf and a whole) and 2 (two whole leaves).
Branch radii follow the optimiser's own law (radius ~ flow^0.737, from its level-to-level ratio of 0.6 per halving of
flow); each leaf's radius is then solved so every root-to-leaf path drops the same pressure, and the whole tree is
scaled so its resistance equals the optimised 8-leaf tree's, which keeps A:B at 1:3 against the unchanged A tree.

    python wall_tree.py [scale]

`scale` (default 1) multiplies every radius of the tree afterwards. The design model counts only the straight tubes;
in the built geometry each leaf opens into a slot wider than its tube, which lowers the tree's resistance, so CFD of
the real surface (tree_cfd.py) calibrates this one factor until the trees deliver 1 : 3 (see the README).
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

from organic_model import L_LEAF, Spec, tube_resistance

HERE = Path(__file__).resolve().parent
EXPONENT = math.log(0.6) / math.log(0.5)         # the optimiser's radius ~ flow^EXPONENT
DX = (0.7, 0.3, 0.15)                            # run of each fork level along the flow, mm
HALF = 0.5                                       # flow of the end leaves, in whole-leaf units


def build(g):
    lam = g["lam_mm"]
    # leaf centres across the channel (mm): a half slot at each wall, whole B slots between A's
    z = np.array([-4.0 + 0.375 / 2.0] + [k for k in range(-3, 4)] + [4.0 - 0.375 / 2.0])
    z = z * lam
    z[1:-1] = np.arange(-3, 4) * lam
    z[0], z[-1] = -4.0 * lam + 0.1875 * lam, 4.0 * lam - 0.1875 * lam
    flow = np.array([HALF, 1, 1, 1, 1, 1, 1, 1, HALF])
    fork = sum(DX)
    # a node is (x, z, flow); children are listed with the run to reach them
    leaf = lambda i: dict(x=fork, z=z[i], q=flow[i], leaf=i, kids=[])

    def node(idx, level):
        qs = flow[idx].sum()
        zc = (z[idx] * flow[idx]).sum() / qs
        return dict(x=sum(DX[:level]), z=zc, q=qs, kids=[], idx=idx)

    root = dict(x=0.0, z=0.0, q=flow.sum(), kids=[])
    sides = []
    for idx_pair, sign in (((0, 1, 2, 3), -1), ((5, 6, 7, 8), 1)):
        idx = list(idx_pair)
        if sign > 0:
            idx = idx[::-1]
        side = node(idx, 1)
        a = node(idx[:2], 2)
        a["kids"] = [leaf(i) for i in idx[:2]]
        b = node(idx[2:], 2)
        b["kids"] = [leaf(i) for i in idx[2:]]
        side["kids"] = [a, b]
        sides.append(side)
    centre = leaf(4)
    root["kids"] = [sides[0], centre, sides[1]]
    return root, z, flow


def segments(root):
    out = []

    def walk(n, parent, path):
        if parent is not None:
            out.append(dict(a=(parent["x"], parent["z"]), b=(n["x"], n["z"]), q=n["q"], path=path, leaf=n.get("leaf")))
        for k in n["kids"]:
            walk(k, n, path)

    walk(root, None, None)
    return out


def solve(g):
    root, z, flow = build(g)
    mu = g["spec"]["mu_b"] if "spec" in g else Spec().mu_b
    segs = segments(root)
    fork = sum(DX)
    # path of each leaf: list of segment indices from the root down
    parent = {}

    def index(n, par):
        for k in n["kids"]:
            parent[id(k)] = n
            index(k, n)

    index(root, None)
    # extend: every leaf continues straight for L_LEAF (the model's leaf length), at its own radius
    for s in segs:
        s["len"] = math.hypot(s["b"][0] - s["a"][0], s["b"][1] - s["a"][1])
    # Q unit: one whole leaf
    qleaf = g["Q_ul_min"] * 1e-9 / 60.0 * (1.0 - g["f"]) / 8.0
    stem_len = g["stem_mm"][1]
    # target resistance: the optimised 8-leaf tree
    from organic_model import Tree
    old = Tree(3, g["lam_mm"] * 1e-3 * 8, np.asarray(g["b_diam_mm"]) * 1e-3, mu, stem=stem_len * 1e-3)
    dp_target = old.resistance() * qleaf * 8.0

    def radii(s_scale):
        """Radius (m) of each segment from the power law (leaf segments are solved afterwards)."""
        return [s_scale * s["q"] ** EXPONENT for s in segs]

    def path_dp(i_leaf, s_scale):
        """Pressure drop (Pa) from the stem's start to the junction of leaf i, excluding the leaf run."""
        rs = radii(s_scale)
        tot = tube_resistance(2 * s_scale * flow.sum() ** EXPONENT, stem_len * 1e-3, mu) * flow.sum() * qleaf
        for s, r in zip(segs, rs):
            pass
        return tot

    # which segments lie on each leaf's path
    def chain(leaf_i):
        seq = []
        for si, s in enumerate(segs):
            if s["leaf"] == leaf_i:
                seq.append(si)
        return seq

    # build ancestry via coordinates: walk the tree again collecting segment indices per leaf
    idx_of = {}
    counter = [0]

    def walk(n, trail):
        for k in n["kids"]:
            si = counter[0]
            counter[0] += 1
            t = trail + [si]
            if "leaf" in k:
                idx_of[k["leaf"]] = t
            walk(k, t)

    walk(root, [])

    def leaf_radii(s_scale):
        rs = radii(s_scale)
        out = []
        for i in range(9):
            trail = idx_of[i]
            up = tube_resistance(2 * s_scale * flow.sum() ** EXPONENT, stem_len * 1e-3, mu) * flow.sum() * qleaf
            for si in trail[:-1]:
                s = segs[si]
                up += tube_resistance(2 * rs[si], s["len"] * 1e-3, mu) * s["q"] * qleaf
            # the leaf's own branch (last segment) runs its model length L_LEAF further, at one radius
            last = segs[trail[-1]]
            length = (last["len"] + L_LEAF * 1e3) * 1e-3
            left = dp_target - up
            if left <= 0:
                out.append(float("nan"))
                continue
            d4 = 128.0 * mu * length * last["q"] * qleaf / (math.pi * left)
            out.append(0.5 * d4 ** 0.25)
        return np.array(out)

    # scale: the centre leaf's radius must equal the power law's at that scale
    lo, hi = 20e-6, 80e-6
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        r_c = leaf_radii(mid)[4]
        if np.isnan(r_c) or r_c > mid * 1.0:
            lo = mid
        else:
            hi = mid
    s_scale = 0.5 * (lo + hi)
    lr = leaf_radii(s_scale)
    rs = radii(s_scale)
    return dict(root=root, segs=segs, rs=rs, leaf_r=lr, leaf_z=z, flow=flow, s_scale=s_scale, dp=dp_target, idx_of=idx_of,
                stem_r=s_scale * flow.sum() ** EXPONENT, fork=fork)


def main():
    path = HERE / "organic_design.json"
    g = json.loads(path.read_text())
    scale = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    r = solve(g)
    r["rs"] = [v * scale for v in r["rs"]]
    r["leaf_r"] = r["leaf_r"] * scale
    r["stem_r"] = r["stem_r"] * scale
    segs = []
    for i, (s, rad) in enumerate(zip(r["segs"], r["rs"])):
        leaf = s["leaf"]
        rad_mm = (r["leaf_r"][leaf] if leaf is not None else rad) * 1e3
        segs.append([s["a"][0], s["a"][1], s["b"][0], s["b"][1], rad_mm])
    lam = g["lam_mm"]
    g["b_tree"] = dict(
        fork_mm=r["fork"], stem_r_mm=r["stem_r"] * 1e3, leaf_z_mm=[float(v) for v in r["leaf_z"]],
        leaf_r_mm=[float(v * 1e3) for v in r["leaf_r"]], leaf_flow=[float(v) for v in r["flow"]],
        scale=scale, slot_w_mm=[float(v * lam) for v in (0.375, 0.75, 0.75, 0.75, 0.75, 0.75, 0.75, 0.75, 0.375)], segs=segs)
    path.write_text(json.dumps(g, indent=1))
    print("pressure drop %.1f Pa   scale %.1f um   stem r %.1f um" % (r["dp"], r["s_scale"] * 1e6, r["stem_r"] * 1e6))
    print("leaf radii um:", np.round(r["leaf_r"] * 1e6, 1))
    print("old leaf radius %.1f um" % (g["b_diam_mm"][-1] * 500))


if __name__ == "__main__":
    main()
