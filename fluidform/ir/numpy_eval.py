"""Reference CPU evaluator for the SDF IR.

Vectorised NumPy, float64, no Taichi. Every backend is checked against
this, so the formulas here mirror the existing Taichi ones exactly
(``primitives.Box.SDF``, ``infills.Lattice.SDF``,
``GeometryObject.twist`` / ``smooth_*``) rather than improving on them.
"""
from __future__ import annotations

import numpy as np

from . import nodes as n


def evaluate(node: n.Node, points) -> np.ndarray:
    """Signed distance of ``node`` at each row of ``points`` (shape (N, 3))."""
    p = np.asarray(points, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 3:
        raise ValueError(f"points must have shape (N, 3), got {p.shape}")
    return _EVAL[type(node)](node, p)


def _rotate(v, q):
    """GeometryObject.rotate_vector for a batch of vectors."""
    qv = np.asarray(q[:3])
    uv = np.cross(qv, v)
    uuv = np.cross(qv, uv)
    return v + 2.0 * (q[3] * uv + uuv)


def _sphere(node, p):
    return np.linalg.norm(p, axis=1) - node.radius


def _box(node, p):
    d = np.abs(p) - np.asarray(node.half)
    return (np.linalg.norm(np.maximum(d, 0.0), axis=1)
            + np.minimum(d.max(axis=1), 0.0))


def _gyroid(node, p):
    freq = 2.0 * np.pi / node.period
    x, y, z = (p * freq).T
    val = np.sin(x) * np.cos(y) + np.sin(y) * np.cos(z) + np.sin(z) * np.cos(x)
    if node.invert:
        val = -val
    d = val - node.thickness if node.sheet else np.abs(val) - node.thickness
    return 0.5 * d / freq


def _transform(node, p):
    q = node.quat
    q_inv = (-q[0], -q[1], -q[2], q[3])
    return evaluate(node.child, _rotate(p - np.asarray(node.center), q_inv))


def twist_points(p, k, axis):
    """GeometryObject.twist for a batch of points."""
    a = k * p[:, axis]
    c, s = np.cos(a), np.sin(a)
    q = p.copy()
    if axis == 0:
        q[:, 1], q[:, 2] = c * p[:, 1] - s * p[:, 2], s * p[:, 1] + c * p[:, 2]
    elif axis == 1:
        q[:, 0], q[:, 2] = c * p[:, 0] - s * p[:, 2], s * p[:, 0] + c * p[:, 2]
    else:
        q[:, 0], q[:, 1] = c * p[:, 0] - s * p[:, 1], s * p[:, 0] + c * p[:, 1]
    return q


def _twist(node, p):
    c = np.asarray(node.pivot)
    return evaluate(node.child, twist_points(p - c, node.k, node.axis) + c)


def _shear(node, p):
    c = np.asarray(node.pivot)
    return evaluate(node.child, (p - c) @ np.asarray(node.matrix()).T + c)


def _shell(node, p):
    return np.abs(evaluate(node.child, p)) - node.half


def _native(node, p):
    raise NotImplementedError(
        f"{node!r} is an opaque Taichi function; only the Taichi backend runs it")


def _mix(x, y, h):
    return x * (1.0 - h) + y * h


def _union(node, p):
    d1, d2, k = evaluate(node.a, p), evaluate(node.b, p), node.k
    if k <= 0.0:
        return np.minimum(d1, d2)
    h = np.clip(0.5 + 0.5 * (d2 - d1) / k, 0.0, 1.0)
    return _mix(d2, d1, h) - k * h * (1.0 - h)


def _subtract(node, p):
    d1, d2, k = evaluate(node.a, p), evaluate(node.b, p), node.k
    if k <= 0.0:
        return np.maximum(d1, -d2)
    h = np.clip(0.5 - 0.5 * (d1 + d2) / k, 0.0, 1.0)
    return _mix(d1, -d2, h) + k * h * (1.0 - h)


def _intersect(node, p):
    d1, d2, k = evaluate(node.a, p), evaluate(node.b, p), node.k
    if k <= 0.0:
        return np.maximum(d1, d2)
    h = np.clip(0.5 - 0.5 * (d2 - d1) / k, 0.0, 1.0)
    return _mix(d2, d1, h) + k * h * (1.0 - h)


_EVAL = {
    n.Sphere: _sphere, n.Box: _box, n.Gyroid: _gyroid,
    n.Transform: _transform, n.Twist: _twist, n.Shear: _shear,
    n.Shell: _shell, n.Native: _native,
    n.Union: _union, n.Subtract: _subtract, n.Intersect: _intersect,
}
