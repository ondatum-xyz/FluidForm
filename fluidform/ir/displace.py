"""The :class:`~fluidform.ir.nodes.Displace` node's height on NumPy, and the bound
on its gradient that keeps the displaced field a 1-Lipschitz lower bound.

``wgsl_emit`` writes the same arithmetic in WGSL; ``numpy_eval`` calls
:func:`evaluate` here.
"""
from __future__ import annotations

import functools
import math

import numpy as np

from . import nodes as n

# A regular tetrahedron's corners: sum k k^T = 4 I, so sum k d(p + e k) / (4 e)
# is the exact gradient of a linear d.
TETRA = np.array([[1.0, -1.0, -1.0], [-1.0, -1.0, 1.0], [-1.0, 1.0, -1.0], [1.0, 1.0, 1.0]])
G_FLOOR = 0.5           # the normal is g / max(|g|, G_FLOOR)
FADE_LO, FADE_HI = 0.5, 0.75   # cylindrical: faded in between these fractions of the radius


def triplanar_floor(k: float) -> float:
    """The least sum |n_i|^k over unit vectors (at the diagonal): below it the
    missing weight is shared evenly, so short normals don't blow the weights up."""
    return 3.0 ** (1.0 - 0.5 * k)


def triplanar_weights(nl: np.ndarray, k: float) -> np.ndarray:
    """(M, 3) weights of the three projections for frame normals ``nl`` (|nl| <= 1)."""
    a = np.abs(nl) ** k
    s = a.sum(axis=1, keepdims=True)
    s0 = triplanar_floor(k)
    w = a / np.maximum(s, s0)
    return w + (1.0 - w.sum(axis=1, keepdims=True)) / 3.0


def height_at(arr: np.ndarray, u, v, repeat: bool) -> np.ndarray:
    """Bilinear heights of ``arr`` (nu, nv) at tile coordinates (wrapped, or zero outside)."""
    nu, nv = arr.shape
    x = np.asarray(u, np.float64) * nu - 0.5
    y = np.asarray(v, np.float64) * nv - 0.5
    i0, j0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    fx, fy = x - i0, y - j0

    def at(i, j):
        if repeat:
            return arr[np.mod(i, nu), np.mod(j, nv)]
        ok = (i >= 0) & (i < nu) & (j >= 0) & (j < nv)
        return np.where(ok, arr[np.clip(i, 0, nu - 1), np.clip(j, 0, nv - 1)], 0.0)

    a = at(i0, j0) * (1 - fx) + at(i0 + 1, j0) * fx
    b = at(i0, j0 + 1) * (1 - fx) + at(i0 + 1, j0 + 1) * fx
    return a * (1 - fy) + b * fy


def cyl_count(radius: float, size_u: float, repeat: bool = True) -> float:
    """Tiles round a cylinder of ``radius``: a whole number for a repeating
    pattern, so it closes up; for a picture placed once, its true width (no
    rounding, so lettering keeps the size it was given)."""
    if not repeat:
        return 2.0 * math.pi * radius / size_u
    return max(float(np.round(2.0 * math.pi * radius / size_u)), 1.0)


def cyl_seam(ang: np.ndarray, radius: float, tap: float) -> np.ndarray:
    """A picture placed once round a cylinder: 1, falling to 0 over ``tap`` (of
    arc at ``radius``) toward the atan2 seam behind it, where a picture wider
    than the circumference would otherwise jump from one edge to the other."""
    return np.clip((math.pi - np.abs(ang)) * radius / tap, 0.0, 1.0)


def seam_clear(radius: float, size_u: float, nu: int, tap: float) -> bool:
    """True when a picture placed once round a cylinder (zero beyond half a texel
    past its edges) stops at least ``tap`` short of the seam on both sides, so
    the seam fade never touches it."""
    gap = 2.0 * math.pi * radius - size_u * (1.0 + 1.0 / nu)
    return gap >= 2.0 * tap


def height(node: n.Displace, q: np.ndarray, nrm: np.ndarray) -> np.ndarray:
    """H in [0, 1] at world points ``q`` with child normals ``nrm`` (both (M, 3))."""
    arr = np.asarray(node.height.array(), np.float64)[:, :, 0]
    R = np.asarray(node.rot, np.float64).reshape(3, 3)
    ql = np.einsum("mj,ij->mi", q - np.asarray(node.center), R)
    nl = np.einsum("mj,ij->mi", nrm, R)
    su, sv = node.size
    rep = bool(node.repeat)
    if node.mapping == "planar":
        w = np.clip(nl[:, 2], 0.0, 1.0)
        return w * height_at(arr, ql[:, 0] / su + 0.5, ql[:, 1] / sv + 0.5, rep)
    if node.mapping == "triplanar":
        w = triplanar_weights(nl, node.sharp)
        hx = height_at(arr, ql[:, 1] / su + 0.5, ql[:, 2] / sv + 0.5, rep)
        hy = height_at(arr, ql[:, 2] / su + 0.5, ql[:, 0] / sv + 0.5, rep)
        hz = height_at(arr, ql[:, 0] / su + 0.5, ql[:, 1] / sv + 0.5, rep)
        return w[:, 0] * hx + w[:, 1] * hy + w[:, 2] * hz
    # cylindrical
    R0 = node.radius
    r = np.hypot(ql[:, 0], ql[:, 1])
    ang = np.arctan2(ql[:, 1], ql[:, 0])
    u = ang / (2.0 * math.pi) * cyl_count(R0, su, rep) + 0.5
    v = ql[:, 2] / sv + 0.5
    rs = np.maximum(r, 1e-9)
    facing = np.clip((nl[:, 0] * ql[:, 0] + nl[:, 1] * ql[:, 1]) / rs, 0.0, 1.0)
    fade = np.clip((r - FADE_LO * R0) / ((FADE_HI - FADE_LO) * R0), 0.0, 1.0)
    if not rep:
        fade = fade * cyl_seam(ang, R0, node.tap)
    return facing * fade * height_at(arr, u, v, rep)


def evaluate(node: n.Displace, p: np.ndarray, child_eval) -> np.ndarray:
    """The node's value at ``p`` (M, 3); ``child_eval(points)`` evaluates the child."""
    d = child_eval(p)
    out = np.where(d > 0.0, d - max(node.depth, 0.0), d + max(-node.depth, 0.0))
    near = np.abs(d) < node.band
    if near.any():
        q = p[near]
        e = node.tap
        g = np.zeros_like(q)
        for k in TETRA:
            g += np.outer(child_eval(q + e * k), k)
        g /= 4.0 * e
        nrm = g / np.maximum(np.linalg.norm(g, axis=1), G_FLOOR)[:, None]
        g_in = (d[near] - node.depth * height(node, q, nrm)) / node.lip
        # both g_in and the shifted child are lower bounds (in magnitude), so the
        # tighter one is too; with tap = band = 4 |depth| and lip >= 5/3 the
        # shifted child wins at the band's edge, so the field is continuous
        out[near] = np.where(g_in >= 0.0, np.maximum(g_in, d[near] - max(node.depth, 0.0)),
                             np.minimum(g_in, d[near] + max(-node.depth, 0.0)))
    return out


@functools.lru_cache(maxsize=16)
def triplanar_spread(k: float) -> float:
    """max over |n| <= 1 of sum_i |grad_n w_i|: how fast the triplanar weights
    change with the normal (measured on a dense sample of the ball, plus 10 %)."""
    rng = np.random.default_rng(1)
    dirs = rng.normal(size=(20000, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    radii = np.concatenate([np.ones(10000), rng.random(10000) ** (1 / 3)])
    pts = dirs * radii[:, None]
    h = 1e-5
    jac = np.zeros((len(pts), 3, 3))
    for j in range(3):
        dp = np.zeros(3)
        dp[j] = h
        jac[:, :, j] = (triplanar_weights(pts + dp, k) - triplanar_weights(pts - dp, k)) / (2 * h)
    return float(np.linalg.norm(jac, axis=2).sum(axis=1).max()) * 1.1


def lipschitz(mapping: str, depth: float, tap: float, size, slope, texels, sharp: float = 4.0,
              radius: float = 1.0, repeat: bool = True) -> float:
    """A bound on |grad (d - depth H)| near the surface, for a 1-Lipschitz child:
    1 + |depth| |grad H|, with ``slope`` the map's largest neighbour difference
    along u and v and ``texels`` its (nu, nv). A picture placed once round a
    cylinder that reaches the seam fades over ``tap`` of arc there: its weight's
    slope is at most 1 / (FADE_LO radius) * radius / tap."""
    su, sv = size
    du, dv = slope
    nu, nv = texels
    cn = 2.0 * math.sqrt(3.0) / tap            # |grad n|: |grad g| <= sqrt(3) / tap, over |g| >= 1/2
    if mapping == "cylindrical":
        gu = du * nu * cyl_count(radius, su, repeat) / (2.0 * math.pi * FADE_LO * radius)
        gh = math.hypot(gu, dv * nv / sv)
        gw = cn + 1.0 / (FADE_LO * radius) + 1.0 / ((FADE_HI - FADE_LO) * radius)
        if not repeat and not seam_clear(radius, su, nu, tap):
            gw += 1.0 / (FADE_LO * tap)
        grad_h = gh + gw
    else:
        gh = math.hypot(du * nu / su, dv * nv / sv)
        if mapping == "planar":
            grad_h = gh + cn
        else:
            # sum_i w_i grad h_i + sum_i (h_i - 1/2) grad w_i, as sum_i grad w_i = 0
            grad_h = gh + 0.5 * triplanar_spread(float(sharp)) * cn
    # at least 5/3: the band's edge then sits where the shifted child is the
    # tighter bound, so the node is continuous (nodes.Displace)
    return max(1.0 + abs(depth) * grad_h, 5.0 / 3.0)
