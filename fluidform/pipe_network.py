"""
fluidform/pipe_network.py
========================
Python-side utility to auto-connect ``Pipe`` primitives at joints.

No GPU kernels are invoked; this module purely constructs geometry specs
(pure Python / NumPy) and, when requested, wraps them in
``GeometryObject`` instances that can be added to a scene.

Separation of concerns
-----------------------
``_compute_specs()`` is pure Python (no Taichi).  All geometry maths live
there and can be tested without ``ti.init()``.

``build()`` calls ``_compute_specs()`` and then creates ``Pipe`` /
``Sphere`` Taichi objects.  It requires ``ti.init()`` to have been called
first.

Usage
-----
::

    import taichi as ti
    ti.init(arch=ti.cpu)

    from fluidform.pipe_network import PipeNetworkBuilder

    net = PipeNetworkBuilder(outer_radius=0.1, wall_thickness=0.02)
    n0 = net.add_node([0.0, 0.0, 0.0])
    n1 = net.add_node([1.0, 0.0, 0.0])
    n2 = net.add_node([1.0, 1.0, 0.0])
    net.add_edge(n0, n1)
    net.add_edge(n1, n2)

    segments, joints = net.build()
    for obj in segments + joints:
        scene.add_object(obj)

Geometry notes
--------------
* Each edge → one :class:`~fluidform.primitives.Pipe` segment, oriented
  along the edge direction, centred at the edge midpoint.
* Each node connected to **two or more** edges → one
  :class:`~fluidform.primitives.Sphere` joint whose radius equals
  ``outer_radius``, masking the open pipe ends cleanly.
* The ``Pipe`` primitive uses a *mean radius* (distance from the local
  Y-axis to the centre of the tube wall).  Given ``outer_radius`` *R* and
  ``wall_thickness`` *t*:

  .. code-block:: text

      mean_radius  = R - t / 2
      inner_radius = R - t      (must be > 0)

* The orientation quaternion ``[x, y, z, w]`` that rotates the canonical
  Y-axis (the pipe's axial direction in local space) to the world-space
  edge direction is computed analytically in :func:`_direction_to_quat`.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Segment / joint spec types (plain dicts — no Taichi dependency)
# ---------------------------------------------------------------------------

# A segment spec has:
#   'center'      : list[float] of length 3
#   'orientation' : list[float] of length 4  (quaternion [x,y,z,w])
#   'height'      : float
#   'mean_radius' : float   (Pipe 'radius' parameter)
#   'thickness'   : float

# A joint spec has:
#   'center' : list[float] of length 3
#   'radius' : float


class PipeNetworkBuilder:
    """
    Build a network of connected :class:`~fluidform.primitives.Pipe`
    primitives.

    Parameters
    ----------
    outer_radius : float
        Outer radius of every pipe in the network (world units).
    wall_thickness : float
        Wall thickness.  Must satisfy ``0 < wall_thickness < outer_radius``
        so that the pipe has a non-zero bore.
    **material_kwargs
        Forwarded verbatim to every ``Pipe`` and ``Sphere`` constructor
        (e.g. ``color``, ``metallic``, ``roughness``).
    """

    def __init__(
        self,
        outer_radius: float = 0.05,
        wall_thickness: float = 0.01,
        **material_kwargs: Any,
    ) -> None:
        if wall_thickness <= 0:
            raise ValueError("wall_thickness must be positive")
        if wall_thickness >= outer_radius:
            raise ValueError(
                "wall_thickness must be strictly less than outer_radius"
            )
        self._outer_radius = float(outer_radius)
        self._wall_thickness = float(wall_thickness)
        self._material_kwargs = material_kwargs
        self._nodes: List[np.ndarray] = []
        self._edges: List[Tuple[int, int]] = []

    # ── Public API ─────────────────────────────────────────────────────────────

    def add_node(self, position: Sequence[float]) -> int:
        """Add a node at *position* and return its zero-based index."""
        arr = np.asarray(position, dtype=float).ravel()
        if arr.shape != (3,):
            raise ValueError("position must be a 3-element sequence")
        self._nodes.append(arr)
        return len(self._nodes) - 1

    def add_edge(self, node_a: int, node_b: int) -> None:
        """Connect *node_a* to *node_b* with a pipe segment."""
        n = len(self._nodes)
        if not (0 <= node_a < n and 0 <= node_b < n):
            raise IndexError(
                f"Node indices ({node_a}, {node_b}) out of range "
                f"(have {n} nodes, valid range 0–{n - 1})"
            )
        if node_a == node_b:
            raise ValueError("Self-loops are not allowed (node_a == node_b)")
        self._edges.append((int(node_a), int(node_b)))

    # ── Pure-Python geometry ────────────────────────────────────────────────────

    def _compute_specs(
        self,
    ) -> Tuple[List[Dict], List[Dict]]:
        """
        Compute segment and joint geometry as plain Python dicts.

        No Taichi dependency — safe to call without ``ti.init()``.

        Returns
        -------
        segment_specs : list[dict]
            Keys: ``center``, ``orientation``, ``height``,
            ``mean_radius``, ``thickness``.
        joint_specs : list[dict]
            Keys: ``center``, ``radius``.
            Only nodes with degree ≥ 2 produce a joint.
        """
        # Node degree
        degree: Dict[int, int] = {i: 0 for i in range(len(self._nodes))}
        for a, b in self._edges:
            degree[a] += 1
            degree[b] += 1

        mean_radius = self._outer_radius - self._wall_thickness / 2.0

        # Segment specs
        segment_specs: List[Dict] = []
        for a, b in self._edges:
            pa, pb = self._nodes[a], self._nodes[b]
            diff = pb - pa
            length = float(np.linalg.norm(diff))
            if length < 1e-10:
                raise ValueError(
                    f"Nodes {a} and {b} are coincident "
                    f"(distance {length:.2e}); cannot create a segment"
                )
            center = ((pa + pb) / 2.0).tolist()
            orientation = _direction_to_quat(diff)
            segment_specs.append({
                "center":      center,
                "orientation": orientation,
                "height":      length,
                "mean_radius": mean_radius,
                "thickness":   self._wall_thickness,
            })

        # Joint specs (multi-connected nodes only)
        joint_specs: List[Dict] = []
        for idx, deg in degree.items():
            if deg >= 2:
                joint_specs.append({
                    "center": self._nodes[idx].tolist(),
                    "radius": self._outer_radius,
                })

        return segment_specs, joint_specs

    # ── Taichi object construction ──────────────────────────────────────────────

    def build(self):
        """
        Construct all ``Pipe`` segments and ``Sphere`` joints as Taichi
        ``GeometryObject`` instances.

        Must be called **after** ``ti.init()`` has been executed.

        Returns
        -------
        segments : list[Pipe]
            One ``Pipe`` per edge.
        joints : list[Sphere]
            One ``Sphere`` per node with ≥ 2 incident edges.
        """
        # Lazy import so the module is importable before ti.init.
        import taichi as ti
        from .primitives import Pipe, Sphere

        segment_specs, joint_specs = self._compute_specs()

        segments = [
            Pipe(
                height=s["height"],
                radius=s["mean_radius"],
                thickness=s["thickness"],
                center=ti.Vector(s["center"]),
                orientation=ti.Vector(s["orientation"]),
                **self._material_kwargs,
            )
            for s in segment_specs
        ]

        joints = [
            Sphere(
                center=ti.Vector(j["center"]),
                radius=j["radius"],
                **self._material_kwargs,
            )
            for j in joint_specs
        ]

        return segments, joints

    # ── Properties ─────────────────────────────────────────────────────────────

    @property
    def node_count(self) -> int:
        """Number of nodes currently registered."""
        return len(self._nodes)

    @property
    def edge_count(self) -> int:
        """Number of edges currently registered."""
        return len(self._edges)

    # ── Convenience ────────────────────────────────────────────────────────────

    def clear(self) -> None:
        """Remove all nodes and edges."""
        self._nodes.clear()
        self._edges.clear()


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _direction_to_quat(direction) -> list:
    """
    Return the quaternion **[x, y, z, w]** that rotates the canonical Y-axis
    ``(0, 1, 0)`` onto *direction*.

    Parameters
    ----------
    direction : array-like, shape (3,)
        Target direction vector (need not be unit-length).

    Returns
    -------
    list[float]
        Quaternion ``[x, y, z, w]`` (matching the Taichi convention used
        throughout FluidForm).

    Notes
    -----
    Special cases:
    * ``direction`` ∥ ``+Y`` → identity quaternion ``[0, 0, 0, 1]``.
    * ``direction`` ∥ ``−Y`` → 180° rotation around X ``[1, 0, 0, 0]``.
    """
    d = np.asarray(direction, dtype=float).ravel()
    norm = float(np.linalg.norm(d))
    if norm < 1e-10:
        raise ValueError("direction vector has near-zero length")
    d = d / norm

    y = np.array([0.0, 1.0, 0.0])
    dot = float(np.dot(y, d))

    if dot > 1.0 - 1e-8:
        return [0.0, 0.0, 0.0, 1.0]

    if dot < -1.0 + 1e-8:
        # 180° around X-axis: q = [sin(π/2), 0, 0, cos(π/2)] = [1, 0, 0, 0]
        return [1.0, 0.0, 0.0, 0.0]

    cross = np.cross(y, d)
    axis = cross / float(np.linalg.norm(cross))
    half = math.acos(max(-1.0, min(1.0, dot))) / 2.0
    s = math.sin(half)
    c = math.cos(half)
    return [axis[0] * s, axis[1] * s, axis[2] * s, c]
