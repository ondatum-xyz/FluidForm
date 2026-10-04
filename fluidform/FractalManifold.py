"""
fluidform/FractalManifold.py
============================
A self-similar branching flow manifold: one inlet that splits in two, again
and again, into a bank of parallel tubes, optionally recombined by a
mirror-image collector into one outlet. It's the hot-side channel network of
a fractal heat exchanger, and a constant-path-length flow distributor in its
own right.

Geometry
--------
The tree is an H-tree that descends as it spreads::

    inlet stem (radius r_s), down the local -Y axis to node 0
    level k = 0 .. K-1: every node splits into two branches, along local X
        for even k and local Z for odd k, each running out L_k and down h_k
    leaves: 2**K straight tubes, down to the mid-plane y = 0
    mirror=True: the whole tree reflected through y = 0 (the collector)

* ``L_k = L_0 * 2**(-k/2)`` — the area-filling H-tree ratio. The tubes land
  on a uniform grid covering a sqrt(2):1 rectangle (the A-paper ratio, and
  for the same reason), and every subtree stays strictly in its own half
  of the parent's mirror plane, which is what makes the folded SDF exact.
* ``h_k = L_k * tan(branch_angle)`` — every branch descends at the same
  angle from horizontal. 45° or more prints without support.
* ``r_k = r_s * 2**(-(k+1)/n)`` — Murray's law, ``r_parent**n = sum of
  r_child**n`` with n = 3. For laminar (Hagen–Poiseuille) flow through a
  fixed channel volume, these are the radii that minimise the pressure
  drop: the optimum puts r**6 proportional to the flow per branch over the
  branch count, and halving the flow at each split gives exactly 2**(-1/3).
  The tubes keep the last level's radius.

Every path from the inlet to a tube has the same length and the same
radii, so the flow splits evenly between all 2**K tubes, with no
maldistribution to design out. That's the property fractal distributors
are used for in chemical reactors.

The SDF: O(levels), not O(branches)
-----------------------------------
A tree with K levels has 2**(K+1) - 1 branch segments, but the SDF
evaluates only K + 2 capsules. At each level the point is folded across the
node's mirror plane (``a -> |a|``), which maps both children's subtrees
onto one, and then moved into the kept child's frame. The fold is exact
because each subtree's skeleton lies strictly on its own side of the plane
(it reaches back toward the plane by ``L_{k+2} + L_{k+4} + ... < L_k``),
so for any point the nearest branch is always on the same side as the
point.

``blend`` (a fraction of the local channel radius) rounds the geometry:

* a *soft* fold, ``|a|`` replaced by a C1 parabola within ``blend * r`` of
  the plane, fills each bifurcation's crotch with a rounded flow divider
  (like the carina in a lung) instead of a sharp V; and
* a cubic smooth-min fillets each child into its parent.

Both keep the SDF 1-Lipschitz, so it stays safe to sphere-trace. Real
bifurcations are rounded for the same reason: it lowers the minor loss at
each split. ``blend = 0`` gives the exact union of capsules (used by the
tests to check the fold against a brute-force sum over every segment).

Separation of concerns
----------------------
``FractalTreeSpec`` is pure Python/NumPy: dimensions, every segment, the
clearance between channels, and the channels' length, wetted area and
volume. It's safe to use without ``ti.init()``. (It's geometry only: the
fractal heat exchanger example adds a laminar flow estimate on top.) ``FractalManifold`` wraps a spec as a
``direct_sdf`` geometry object.

Usage
-----
::

    from fluidform.FractalManifold import FractalManifold

    tree = FractalManifold(levels=6, inlet_diameter=12.0, width=64.0,
                           tube_length=40.0, inlet_length=30.0)
    print(tree.spec.summary())
    scene.add_object(tree)
"""


import math
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Pure-Python spec
# ---------------------------------------------------------------------------

@dataclass
class FractalTreeSpec:
    """Dimensions of a fractal manifold (all lengths in scene units, mm).

    Parameters
    ----------
    levels : int
        Number of bifurcation levels K. The tree feeds ``2**levels`` tubes.
    inlet_diameter : float
        Inlet stem diameter.
    width : float
        Centre-to-centre span of the tube grid along local X. Its span along
        Z follows from the H-tree: about ``width / sqrt(2)``.
    branch_angle_deg : float
        Every branch's descent from horizontal, in degrees.
    tube_length : float
        Length of the straight tube bank, leaf node to leaf node (mirrored),
        or leaf node to the mid-plane (not mirrored) times two.
    inlet_length : float
        Length of the inlet stem above the first split (and of the outlet
        stem below the last join, when mirrored).
    murray_exponent : float
        n in Murray's law ``r_parent**n = sum(r_child**n)``. 3 is the
        laminar optimum; ~2.33 suits turbulent flow; 2 keeps the total
        cross-section (and so the mean velocity) constant.
    blend : float
        Junction rounding, as a fraction of the local channel radius.
        0 = sharp union of capsules.
    mirror : bool
        Add the mirrored collector tree below y = 0. Without it the tubes
        end flat at y = 0.
    """

    levels: int = 6
    inlet_diameter: float = 12.0
    width: float = 64.0
    branch_angle_deg: float = 45.0
    tube_length: float = 40.0
    inlet_length: float = 20.0
    murray_exponent: float = 3.0
    blend: float = 0.6
    mirror: bool = True

    # Derived (filled by __post_init__)
    lengths: List[float] = field(init=False)
    drops: List[float] = field(init=False)
    radii: List[float] = field(init=False)
    axes: List[int] = field(init=False)

    def __post_init__(self) -> None:
        K = int(self.levels)
        if K < 1:
            raise ValueError("levels must be at least 1")
        if not (0.0 < self.branch_angle_deg < 90.0):
            raise ValueError("branch_angle_deg must be between 0 and 90")
        if self.inlet_diameter <= 0 or self.width <= 0:
            raise ValueError("inlet_diameter and width must be positive")
        if self.tube_length <= 0 or self.inlet_length <= 0:
            raise ValueError("tube_length and inlet_length must be positive")
        if self.murray_exponent <= 0:
            raise ValueError("murray_exponent must be positive")
        self.levels = K

        ratios = [2.0 ** (-0.5 * k) for k in range(K)]
        x_sum = sum(ratios[k] for k in range(0, K, 2))
        L0 = 0.5 * self.width / x_sum
        tan_a = math.tan(math.radians(self.branch_angle_deg))
        self.lengths = [L0 * s for s in ratios]
        self.drops = [L * tan_a for L in self.lengths]
        self.axes = [0 if k % 2 == 0 else 2 for k in range(K)]  # 0 = X, 2 = Z
        r_s = 0.5 * self.inlet_diameter
        self.radii = [r_s * 2.0 ** (-(k + 1) / self.murray_exponent) for k in range(K)]

    # ── Key dimensions ─────────────────────────────────────────────────────

    @property
    def stem_radius(self) -> float:
        return 0.5 * self.inlet_diameter

    @property
    def tube_radius(self) -> float:
        return self.radii[-1]

    @property
    def tube_count(self) -> int:
        return 2 ** self.levels

    @property
    def leaf_y(self) -> float:
        """Height of the leaf nodes, where the tubes start."""
        return 0.5 * self.tube_length

    @property
    def root_y(self) -> float:
        """Height of node 0, the first split."""
        return self.leaf_y + sum(self.drops)

    @property
    def end_y(self) -> float:
        """Height of the inlet's end face (and -end_y the outlet's)."""
        return self.root_y + self.inlet_length

    @property
    def half_extent(self) -> Tuple[float, float]:
        """Half-span of the tube centres along X and Z."""
        hx = sum(L for L, a in zip(self.lengths, self.axes) if a == 0)
        hz = sum(L for L, a in zip(self.lengths, self.axes) if a == 2)
        return hx, hz

    @property
    def tube_pitch(self) -> Tuple[float, float]:
        """Centre-to-centre tube spacing along X and Z (0 if one column)."""
        last = {a: 2.0 * L for L, a in zip(self.lengths, self.axes)}
        return last.get(0, 0.0), last.get(2, 0.0)

    def bounds(self) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
        """Conservative local-frame AABB of the channels."""
        hx, hz = self.half_extent
        r = self.stem_radius
        y_lo = -self.end_y if self.mirror else 0.0
        return ((-hx - r, y_lo - r, -hz - r), (hx + r, self.end_y + r, hz + r))

    # ── Segments ───────────────────────────────────────────────────────────

    def segments(self, collector: bool = True) -> List[Dict]:
        """Every channel segment as a capsule: dicts with ``a``, ``b``
        (endpoints, np arrays), ``r`` (radius), ``level`` (-1 stem, K tube).

        The tubes run leaf node to leaf node when mirrored. With
        ``collector=False`` (or ``mirror=False``) only the top tree and the
        top half of each tube (down to y = 0) are returned. The stem and
        tube capsules overshoot their flat ends, as in the SDF, which
        then cuts them off at ``|y| = end_y`` (and ``y = 0`` unmirrored).
        """
        K = self.levels
        segs: List[Dict] = []
        root = np.array([0.0, self.root_y, 0.0])
        segs.append(dict(a=root, b=np.array([0.0, self.end_y + self.stem_radius, 0.0]),
                         r=self.stem_radius, level=-1))
        mirrored = self.mirror and collector
        tube_end = -self.leaf_y if mirrored else -self.tube_radius

        def grow(node: np.ndarray, k: int) -> None:
            for s in (1.0, -1.0):
                step = np.zeros(3)
                step[self.axes[k]] = s * self.lengths[k]
                step[1] = -self.drops[k]
                child = node + step
                segs.append(dict(a=node, b=child, r=self.radii[k], level=k))
                if k + 1 < K:
                    grow(child, k + 1)
                else:
                    segs.append(dict(a=child, b=np.array([child[0], tube_end, child[2]]),
                                     r=self.tube_radius, level=K))

        grow(root, 0)
        if mirrored:
            flip = np.array([1.0, -1.0, 1.0])
            for s in [s for s in segs if s["level"] != K]:
                segs.append(dict(a=s["a"] * flip, b=s["b"] * flip, r=s["r"], level=s["level"]))
        return segs

    def tube_positions(self) -> np.ndarray:
        """(x, z) of every tube, shape (2**K, 2)."""
        tubes = [s for s in self.segments(collector=False) if s["level"] == self.levels]
        return np.array([[t["a"][0], t["a"][2]] for t in tubes])

    def path_length(self) -> float:
        """Channel length from the inlet face to any tube's mid-point (the
        same for every tube)."""
        return (self.inlet_length
                + sum(math.hypot(L, h) for L, h in zip(self.lengths, self.drops))
                + self.leaf_y)

    def min_clearance(self, samples: int = 24) -> float:
        """Smallest surface-to-surface gap between two unrelated channels,
        over the top tree and the tubes. Negative means they intersect.

        Channels within one junction of each other (sharing a node, or both
        joined to a common channel, like a branch and its grandchildren)
        are skipped: they meet in a bifurcation's crotch, where their walls
        are meant to merge into one web. Sampled along each segment, so
        it's accurate to about a segment length / samples."""
        segs = self.segments(collector=False)
        A = np.array([s["a"] for s in segs])
        B = np.array([s["b"] for s in segs])
        R = np.array([s["r"] for s in segs])
        n = len(segs)

        # Joined: share an endpoint, directly or through one other channel.
        ends = np.concatenate([A, B])
        idx = np.concatenate([np.arange(n), np.arange(n)])
        joined = np.zeros((n, n), bool)
        d_end = np.linalg.norm(ends[:, None] - ends[None], axis=-1) < 1e-6
        ii, jj = np.nonzero(d_end)
        joined[idx[ii], idx[jj]] = True
        joined = (joined.astype(int) @ joined.astype(int)) > 0

        t = np.linspace(0.0, 1.0, samples)
        pts = A[:, None] + (B - A)[:, None] * t[None, :, None]  # (n, s, 3)
        best = math.inf
        for j in range(n):
            ab = B[j] - A[j]
            ap = pts - A[j]
            h = np.clip((ap @ ab) / (ab @ ab), 0.0, 1.0)
            d = np.linalg.norm(ap - h[..., None] * ab, axis=-1).min(axis=1)  # (n,)
            gap = d - R - R[j]
            gap[joined[j]] = math.inf
            best = min(best, float(gap.min()))
        return best

    # ── Channel measures ───────────────────────────────────────────────────

    def generations(self) -> List[Dict]:
        """Channel generations along one inlet-to-outlet path: dicts with
        ``name``, ``count`` (parallel channels), ``length`` and ``radius``
        (each channel), ``share`` (each channel's fraction of the inlet
        flow: every split halves it, and the equal paths keep it even),
        ``passes`` (2 if it's met in both trees, else 1)."""
        passes = 2 if self.mirror else 1
        gens = [dict(name="stem", count=1, length=self.inlet_length,
                     radius=self.stem_radius, share=1.0, passes=passes)]
        for k, (L, h, r) in enumerate(zip(self.lengths, self.drops, self.radii)):
            gens.append(dict(name=f"level {k}", count=2 ** (k + 1), length=math.hypot(L, h),
                             radius=r, share=2.0 ** -(k + 1), passes=passes))
        gens.append(dict(name="tubes", count=self.tube_count,
                         length=self.tube_length if self.mirror else self.leaf_y,
                         radius=self.tube_radius, share=1.0 / self.tube_count, passes=1))
        return gens

    def channel_length(self) -> float:
        """Total centreline length of every channel (junction overlaps
        not deducted)."""
        return sum(g["count"] * g["passes"] * g["length"] for g in self.generations())

    def channel_area(self) -> float:
        """Total wetted (lumen) area: the heat-transfer surface on the
        channels' side."""
        return sum(g["count"] * g["passes"] * 2.0 * math.pi * g["radius"] * g["length"]
                   for g in self.generations())

    def channel_volume(self) -> float:
        """Total lumen volume: the hold-up."""
        return sum(g["count"] * g["passes"] * math.pi * g["radius"] ** 2 * g["length"]
                   for g in self.generations())

    def summary(self) -> str:
        """Human-readable dimension table."""
        px, pz = self.tube_pitch
        lines = [
            f"Fractal manifold: {self.levels} levels, {self.tube_count} tubes"
            f"{' (distributor + collector)' if self.mirror else ''}",
            f"  Murray exponent {self.murray_exponent:g}, branch angle {self.branch_angle_deg:g}°,"
            f" every path {self.path_length():.1f} mm to mid-bank",
            f"  tube grid {2 * self.half_extent[0]:.1f} x {2 * self.half_extent[1]:.1f} mm,"
            f" pitch {px:.2f} x {pz:.2f} mm",
            "  generation      n     length   diameter",
        ]
        for g in self.generations():
            lines.append(f"  {g['name']:<12}{g['count']:>5}  {g['length']:7.2f}   {2 * g['radius']:7.2f}")
        lines.append(f"  channels: {self.channel_length() / 1000:.2f} m long, "
                     f"{self.channel_area() / 100:.0f} cm² wetted, {self.channel_volume() / 1000:.1f} mL")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Taichi geometry object
# ---------------------------------------------------------------------------
# Imported after the spec so the spec stays usable without Taichi kernels.

import taichi as ti  # noqa: E402

from .GeometryObject import GeometryObject  # noqa: E402


@ti.func
def _segment(p, b, r: ti.f32) -> ti.f32:
    """Capsule from the origin to `b` (a compile-time vector), radius r."""
    h = ti.math.clamp(p.dot(b) / b.dot(b), 0.0, 1.0)
    return (p - b * h).norm() - r


@ti.func
def _soft_abs(x: ti.f32, e: ti.f32) -> ti.f32:
    """|x|, with the corner at 0 replaced by a parabola over |x| < e. C1,
    1-Lipschitz, and exact for |x| >= e."""
    a = ti.abs(x)
    if a < e:
        a = 0.5 * (x * x / e + e)
    return a


@ti.func
def _smin(a: ti.f32, b: ti.f32, k: ti.f32) -> ti.f32:
    """Cubic smooth min (a fillet over ~k); never more than min(a, b)."""
    h = ti.max(k - ti.abs(a - b), 0.0) / k
    return ti.min(a, b) - h * h * h * k / 6.0


@ti.data_oriented
class FractalManifold(GeometryObject):
    """Fractal branching manifold (see the module docstring).

    Parameters
    ----------
    center, orientation
        Placement: the local frame's origin is the middle of the tube bank,
        with the inlet up the local +Y axis.
    spec : FractalTreeSpec, optional
        A prepared spec. If omitted, one is built from the keyword
        arguments ``levels``, ``inlet_diameter``, ``width``,
        ``branch_angle_deg``, ``tube_length``, ``inlet_length``,
        ``murray_exponent``, ``blend``, ``mirror``.
    **kwargs
        Any other keyword goes to ``GeometryObject`` (material, name, ...).

    ``channel(q)`` is the SDF in the local frame, for composing the manifold
    into other parts (a wall around it is ``max(d - t, -d)``).
    """

    direct_sdf = True

    _SPEC_KEYS = ("levels", "inlet_diameter", "width", "branch_angle_deg", "tube_length",
                  "inlet_length", "murray_exponent", "blend", "mirror")

    def __init__(self, center=None, orientation=None, spec: FractalTreeSpec = None, **kwargs):
        spec_kwargs = {k: kwargs.pop(k) for k in self._SPEC_KEYS if k in kwargs}
        if spec is not None and spec_kwargs:
            raise TypeError("pass either spec= or its keyword arguments, not both")
        super().__init__(**kwargs)
        self.spec = spec if spec is not None else FractalTreeSpec(**spec_kwargs)
        s = self.spec
        self.center = center if center is not None else ti.Vector([0.0, 0.0, 0.0])
        self.orientation = orientation if orientation is not None else ti.Vector([0.0, 0.0, 0.0, 1.0])

        # Flat Python constants for the @ti.func body (compile-time).
        self.levels = s.levels
        self.mirror = 1 if s.mirror else 0
        self.root_y, self.end_y, self.leaf_y = s.root_y, s.end_y, s.leaf_y
        self.stem_r, self.tube_r = s.stem_radius, s.tube_radius
        self.stem_len = s.end_y - s.root_y + s.stem_radius
        self.blend = float(s.blend)
        self.steps = []
        for k in range(s.levels):
            v = [0.0, -s.drops[k], 0.0]
            v[s.axes[k]] = s.lengths[k]
            self.steps.append(v)
        self.radii = list(s.radii)
        self.bounds_min, self.bounds_max = s.bounds()

    def aabb_hint(self):
        return self.bounds_min, self.bounds_max

    def describe(self):
        info = dict(self.info)
        info.update({
            "levels": self.levels,
            "tubes": self.spec.tube_count,
            "inlet Ø (mm)": round(self.spec.inlet_diameter, 2),
            "tube Ø (mm)": round(2 * self.tube_r, 2),
            "wetted area (cm²)": round(self.spec.channel_area() / 100, 1),
            "volume (mL)": round(self.spec.channel_volume() / 1000, 2),
        })
        return info

    @ti.func
    def channel(self, q: ti.math.vec3) -> ti.f32:
        """Signed distance to the channels, `q` in the local frame."""
        u = ti.Vector([q.x, q.y, q.z])
        if ti.static(self.mirror):
            u.y = ti.abs(u.y)
        y_abs = u.y
        u.y -= self.root_y
        d = _segment(u, ti.Vector([0.0, self.stem_len, 0.0]), self.stem_r)
        for k in ti.static(range(self.levels)):
            r = ti.static(self.radii[k])
            e = ti.static(self.blend * r)
            if ti.static(e > 0.0):
                if ti.static(k % 2 == 0):
                    u.x = _soft_abs(u.x, e)
                else:
                    u.z = _soft_abs(u.z, e)
            else:
                if ti.static(k % 2 == 0):
                    u.x = ti.abs(u.x)
                else:
                    u.z = ti.abs(u.z)
            step = ti.Vector(ti.static(self.steps[k]))
            branch = _segment(u, step, r)
            if ti.static(e > 0.0):
                d = _smin(d, branch, e)
            else:
                d = ti.min(d, branch)
            u -= step
        # Tube: from the leaf node down past the mid-plane.
        tube = _segment(u, ti.Vector([0.0, -(self.leaf_y + self.tube_r), 0.0]), self.tube_r)
        if ti.static(self.blend > 0.0):
            d = _smin(d, tube, self.blend * self.tube_r)
        else:
            d = ti.min(d, tube)
        # Flat inlet / outlet faces, and (unmirrored) flat tube ends at y = 0.
        d = ti.max(d, y_abs - self.end_y)
        if ti.static(not self.mirror):
            d = ti.max(d, -q.y)
        return d

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        return self.channel(self.to_local(p, self.center, self.orientation))
