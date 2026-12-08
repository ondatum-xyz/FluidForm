"""Static analysis of an SDF IR tree, without evaluating it.

``bounds(node)``: a conservative world-space AABB of the solid (the
region where the SDF can be <= 0), or ``None`` when it is unbounded (a bare
lattice). ``bounds(node, level)`` bounds the region where it is <= level. This replaces hand-set ``grid_min``/``grid_max`` and
``aabb_hint`` for anything built from IR nodes, including warped shapes.

``lipschitz(node)``: an upper bound on |grad SDF| inside ``bounds(node)``.
1 means a true distance bound, so a sphere tracer can step the full value;
above 1 the field overestimates distance and a tracer stepping ``d``
can overshoot the surface. Dividing by this value makes the step safe.
"""
from __future__ import annotations

import math
from itertools import product

import numpy as np

from . import nodes as n

AABB = tuple  # (lo: np.ndarray(3), hi: np.ndarray(3)) or None (unbounded)



def _corners(lo, hi):
    return np.array([[(lo, hi)[b][i] for i, b in enumerate(bits)]
                     for bits in product((0, 1), repeat=3)])


def _rotate(v, q):
    qv = np.asarray(q[:3])
    uv = np.cross(qv, v)
    return v + 2.0 * (q[3] * uv + np.cross(qv, uv))


_TPMS = (n.Gyroid, n.GyroidShell, n.SchwarzP, n.SchwarzD, n.Lidinoid, n.Neovius, n.FischerKoch, n.SplitP)

# Local-frame box (lo, hi) of the solid, for the primitives whose SDF is an
# exact distance (so its sublevel sets are offsets of the solid).
_HEX_VERTEX = 2.0 / math.sqrt(3.0)


_EXACT_HALF = {
    n.Torus: lambda x: ((-(x.major + x.minor), -x.minor, -(x.major + x.minor)),
                        (x.major + x.minor, x.minor, x.major + x.minor)),
    n.Cylinder: lambda x: ((-x.radius, -x.height / 2, -x.radius), (x.radius, x.height / 2, x.radius)),
    n.Pipe: lambda x: (lambda r: ((-r, -x.height / 2, -r), (r, x.height / 2, r)))(x.radius + x.thickness / 2),
    n.RoundedBox: lambda x: (tuple(-v for v in x.half), x.half),
    n.RoundedCylinder: lambda x: ((-x.radius, -x.height / 2, -x.radius), (x.radius, x.height / 2, x.radius)),
    n.Link: lambda x: ((-(x.ring_radius + x.tube_radius), -(x.length + x.ring_radius + x.tube_radius), -x.tube_radius),
                       (x.ring_radius + x.tube_radius, x.length + x.ring_radius + x.tube_radius, x.tube_radius)),
    n.RoundCone: lambda x: (lambda r: ((-r, -x.height / 2 - x.r1, -r), (r, x.height / 2 + x.r2, r)))(max(x.r1, x.r2)),
    n.Cone: lambda x: (lambda r: ((-r, -x.height / 2, -r), (r, x.height / 2, r)))(max(x.r1, x.r2)),
    n.Pyramid: lambda x: ((-x.base / 2, -x.height / 2, -x.base / 2), (x.base / 2, x.height / 2, x.base / 2)),
    # `radius` is the hexagon's apothem (its flat sides are at |z| = radius):
    # the vertices on the x axis are 2 / sqrt(3) times farther out.
    n.HexPrism: lambda x: ((-x.radius * _HEX_VERTEX, -x.height / 2, -x.radius),
                           (x.radius * _HEX_VERTEX, x.height / 2, x.radius)),
    n.Octahedron: lambda x: ((-x.size,) * 3, (x.size,) * 3),
    n.CutSphere: lambda x: ((-x.radius,) * 3, (x.radius,) * 3),
    n.CutHollowSphere: lambda x: ((-(x.radius + x.thickness),) * 3, (x.radius + x.thickness,) * 3),
    n.SolidAngle: lambda x: ((-x.radius,) * 3, (x.radius,) * 3),
    n.DeathStar: lambda x: ((-x.ra,) * 3, (x.ra,) * 3),
}


def _readable(cloud) -> bool:
    try:
        cloud.count_field[None]
        return True
    except (AssertionError, RuntimeError, TypeError):
        return False


def bounds(node: n.Node, level: float = 0.0) -> AABB:
    """AABB containing every point where the SDF is <= ``level``.

    Working on sublevel sets rather than just the solid makes every rule
    provable from its operator alone: a smooth union is at most k/4 below
    min(d1, d2), so its solid lies in its children's {d <= k/4} sets.
    """
    t = type(node)
    if t is n.Sphere:
        r = node.radius + level
        return np.full(3, -r), np.full(3, r)
    if t is n.Box:
        # Exact SDF: {d <= level} is the box offset by level, which sits in
        # the box grown by level along every axis.
        h = np.asarray(node.half) + level
        return -h, h
    if t in _TPMS or t in (n.GridLattice, n.CurvilinearGyroid, n.FieldThickness, n.FieldBlend):
        return None
    if t is n.GridSDF:
        # Inside the grid the samples are the shape; outside it the field is
        # the distance to the grid's box plus 1, so {d <= level} stays in the
        # box grown by level. A polyhedron's exact planes (outside the grid)
        # reach farther at sharp corners, and a trilinear sample of a convex
        # function is never below it (Jensen along each axis), so inside the
        # grid it stays within the same set: the box of the shifted planes.
        lo, hi = np.asarray(node.gmin), np.asarray(node.gmax)
        if node.mode == 1:
            from . import grids
            key = round(float(level), 9)
            cache = node.grid._bounds_cache
            if key not in cache:
                cache[key] = grids.polyhedron_box(node.grid.planes, level)
            pb = cache[key]
            return pb
        return lo - level, hi + level
    if t is n.Slab:
        return None
    if t is n.GizmoAxes:
        # Sphere 2t, lines t, arrow heads up to 10t past `size` and 2.5t wide.
        # The head's field is its surface distance, so {d <= level} is inside
        # the hint box grown by level.
        lo = -2.5 * node.thickness - max(level, 0.0)
        hi = node.size + 10.0 * node.thickness + max(level, 0.0)
        return np.full(3, lo), np.full(3, hi)
    if t is n.FluidSet:
        # Each fold step is res = y - k h^2 (y the new term, h = (1 + u) / 2,
        # u = (y - x) / k in (-1, 1)), or x when y >= x + k, or y when
        # y <= x - k, so it never undercuts min(x, y) by more than k / 4 and
        # the running value x stays at or above M - k, M the smaller of the
        # background and every term so far (induction: if y <= x the step is
        # >= y - k / 4; if y > x it is x - k (1 - u)^2 / 4 and x >= M - k, with
        # y >= M leaving s - s^2 / 4k >= 0 of slack s = x - M + k <= 4k, and
        # a larger s absorbing the k / 4). The start value is d0 = min(
        # background, margin - radius) >= B = min(background, spacing -
        # radius), the margin being the distance to the searched block's
        # boundary (>= spacing). So {d <= level} for level below B - k needs a
        # searched particle with |p - q| - radius <= level + k: the points'
        # box grown by radius + level + k. From B - k up the start value
        # (no particle near) can satisfy it: unbounded. This is the library's
        # own "radius + 0.35" inflation, now proven.
        if level >= min(n.FLUID_BACKGROUND, node.particles.spacing - node.radius) - n.FLUID_K:
            return None
        ext = node.particles.extent()
        if ext is None:
            return np.zeros(3), np.zeros(3)
        reach = node.radius + max(level, 0.0) + n.FLUID_K
        return ext[0] - reach, ext[1] + reach
    if t is n.PointSet:
        # -k log sum_i exp(-a_i / k) lies within k ln N below min_i a_i (and
        # never above it), so {d <= level} is in the points' box grown by
        # radius + level + k ln N. The points are read live; none means an
        # empty field.
        ext = node.cloud.extent()
        if ext is None:
            return np.zeros(3), np.zeros(3)
        if node.cells:
            # Far from every point a hashed field is the constant
            # max(c - r - k ln n, k) (c >= cutoff, n <= capacity): a level at
            # or past its smallest value has an unbounded sublevel set.
            floor = max(node.cutoff - node.radius - 0.5 * node.radius * math.log(max(node.cloud.capacity, 1)),
                        0.5 * node.radius)
            if level >= floor:
                return None
        count = max(int(node.cloud.count_field[None]), 1) if _readable(node.cloud) else node.cloud.capacity
        g = node.radius + max(level, 0.0) + 0.5 * node.radius * math.log(max(count, 1))
        return ext[0] - g, ext[1] + g
    if t is n.FractalTree:
        # Segments, the slab and the folds are exact or 1-Lipschitz; a cubic
        # smooth min is at most k / 6 below the min, so {d <= level} sits in
        # the hint box grown by level + k_max / 6.
        lo, hi = (np.asarray(v, float) for v in node.box)
        kmax = node.blend * max(max(node.radii), node.tube_r)
        g = max(level, 0.0) + kmax / 6.0
        return lo - g, hi + g
    if t is n.SectionSolid:
        # The generator's own hint box; a level grows the axis range by
        # exactly level (the ends are an exact slab) and the radius by
        # level times the envelope's slope factor (sampled).
        sol = node.spec.solid
        lo, hi = np.asarray(sol.bounds_min, float), np.asarray(sol.bounds_max, float)
        k = max(level, 0.0)
        r = k * node.spec.reach
        return lo - np.array([r, k, r]), hi + np.array([r, k, r])
    if t is n.Helix:
        # |(rho - radius, y_dist)| - thickness <= level bounds rho; the clip
        # bounds |y|. Both grow by exactly `level`.
        r, hh = node.radius + node.thickness + level, node.height / 2 + level
        return np.array([-r, -hh, -r]), np.array([r, hh, r])
    if t is n.Thread:
        if not node.external:
            return None  # r_surf - r <= level holds at every radius past the pocket
        hh = node.half_len + level
        r = node.major_r + abs(node.taper) * hh + level
        return np.array([-r, -hh, -r]), np.array([r, hh, r])
    if t is n.Ellipsoid:
        # f = k0 (k0 - 1) / k1 >= rmin (k0 - 1), so f <= level puts the point
        # inside the ellipsoid with every radius scaled by 1 + level / rmin.
        r = np.asarray(node.radii)
        h = r * (1.0 + max(level, 0.0) / float(r.min()))
        return -h, h
    if t is n.TriangularPrism:
        # f = max(|z| - hy, max(0.866 |x| + 0.5 y, -y) - hx / 2) <= level:
        # y >= -(hx / 2 + level), then 0.5 y and 0.866 |x| are bounded in turn.
        m = node.base_radius / 2.0 + level
        hy = node.height / 2.0 + level
        x = 1.5 * m / 0.866025
        return np.array([-x, -m, -hy]), np.array([x, 2.0 * m, hy])
    if t is n.Vesica:
        # The lens reaches r - d across its axis and sqrt(r^2 - d^2) along
        # it. Its SDF has no abs(y), so beyond the lower tip it is only the
        # distance to the full circle, a lower bound: d <= level there means
        # sqrt(d^2 + y^2) - r <= level, which bounds |y| at every level.
        y = math.sqrt(max((node.r + level) ** 2 - node.d ** 2, 0.0))
        x = node.r - node.d + level
        return np.array([-x, -y, -x]), np.array([x, y, x])
    if t in _EXACT_HALF:
        # An exact SDF: {d <= level} is the solid offset by level, which sits
        # in the solid's box grown by level along every axis.
        lo, hi = _EXACT_HALF[t](node)
        return np.asarray(lo, dtype=float) - level, np.asarray(hi, dtype=float) + level
    if t is n.Transform:
        b = bounds(node.child, level)
        if b is None:
            return None
        # The child's local frame is placed by rotating by quat, then
        # translating by center (the inverse of what the SDF applies to p).
        world = _rotate(_corners(*b), node.quat) + np.asarray(node.center)
        return world.min(axis=0), world.max(axis=0)
    if t is n.Twist:
        b = bounds(node.child, level)
        if b is None:
            return None
        # Twist preserves the axis coordinate and the distance to the
        # axis, so the child's box sweeps a cylinder about the pivot.
        c = np.asarray(node.pivot)
        r = _radius_from_axis(b, c, node.axis)
        lo, hi = b[0] - c, b[1] - c
        for i in range(3):
            if i != node.axis:
                lo[i], hi[i] = -r, r
        return lo + c, hi + c
    if t is n.Shear:
        b = bounds(node.child, level)
        S = np.asarray(node.matrix())
        if b is None or abs(np.linalg.det(S)) < 1e-12:
            return None
        # p is in the set iff S (p - pivot) is in the child's: map the
        # child's box corners back through S^-1.
        c = np.asarray(node.pivot)
        world = (_corners(*b) - c) @ np.linalg.inv(S).T + c
        return world.min(axis=0), world.max(axis=0)
    if t is n.Finish:
        # With the child scaled to s c (1-Lipschitz), the field is at least
        # s c - L/2 inside the union of layers and at least (s c - L/2) / sqrt(2)
        # outside it (the grooves, ridges and grain only raise it); scallops
        # lower it by at most the cusp height.
        lev = max(level, math.sqrt(2.0) * level) + _finish_growth(node)
        return bounds(node.child, lev * max(float(node.child_lip), 1.0))
    if t is n.Displace:
        # Out of the band the value is d - max(depth, 0) (or more); in it,
        # (d - depth H) / lip <= level gives d <= lip level + max(depth, 0)
        # (H in [0, 1]), and lip level <= level when level < 0.
        lv = node.lip * level if level > 0.0 else level
        return bounds(node.child, lv + max(node.depth, 0.0))
    if t is n.Roughen:
        # The noise sum is in [0, A) with A = 2 - 2^(1 - octaves): a positive
        # magnitude only raises the field (the set shrinks), a negative one
        # lowers it by at most |magnitude| A.
        return bounds(node.child, level + max(-node.magnitude, 0.0) * _noise_sum(node))
    if t is n.Bend:
        # The rescale is in [0.25, 1], so d * f <= level (> 0) puts the
        # straight-space point in the child's box at 4 * level.
        b = bounds(node.child, 4.0 * level if level > 0.0 else level)
        if b is None:
            return None
        c = np.asarray(node.pivot)
        lo, hi = _bend_box((b[0] - c, b[1] - c), node.k)  # the bend is about the pivot
        return lo + c, hi + c
    if t is n.Tile:
        b = bounds(node.child, level)
        if b is None:
            return None
        lo, hi = b[0].copy(), b[1].copy()
        for i in range(3):
            if node.period[i] > 0.0:
                if node.half[i] < 0.0:
                    return None  # infinite along this axis
                lo[i] -= math.ceil(node.half[i]) * node.period[i]      # an even count: one more below
                hi[i] += math.floor(node.half[i]) * node.period[i]
        return lo, hi
    if t is n.PatternLinear:
        b = bounds(node.child, level)
        if b is None:
            return None
        d = np.asarray(node.direction) / np.linalg.norm(node.direction)
        c = node.count
        shifts = [d * node.spacing * s for s in (math.floor(-(c - 1.0) / 2.0), math.floor((c - 1.0) / 2.0))]
        world = np.concatenate([_corners(*b) + s for s in shifts])
        return world.min(axis=0), world.max(axis=0)
    if t is n.PatternGrid:
        b = bounds(node.child, level)
        if b is None:
            return None
        ext = np.ceil(np.maximum((np.asarray(node.count) - 1.0) / 2.0, 0.0)) * np.abs(node.spacing)
        return b[0] - ext, b[1] + ext     # an even count has one more copy on one side: cover both
    if t is n.PatternCircular:
        b = bounds(node.child, level)
        if b is None:
            return None
        # Copies are rotations about Y: the child's box sweeps a cylinder.
        r = math.hypot(max(abs(b[0][0]), abs(b[1][0])), max(abs(b[0][2]), abs(b[1][2])))
        return np.array([-r, b[0][1], -r]), np.array([r, b[1][1], r])
    if t is n.Shell:
        # |d| - h <= level implies d <= level + h.
        return bounds(node.child, level + max(node.half, 0.0))
    if t is n.Custom and node.bounds is not None and node.exact:
        lo, hi = node.bounds
        return np.asarray(lo, dtype=float) - max(level, 0.0), np.asarray(hi, dtype=float) + max(level, 0.0)
    if t is n.Custom:
        # Only the solid's own box is known: nothing about {d <= level > 0}.
        if node.bounds is None or level > 0.0:
            return None
        lo, hi = node.bounds
        return np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
    if t is n.Union:
        # The polynomial smooth-min sits at most k/4 below min(d1, d2).
        lv = level + max(node.k, 0.0) / 4.0
        a, b = bounds(node.a, lv), bounds(node.b, lv)
        if a is None or b is None:
            return None
        return np.minimum(a[0], b[0]), np.maximum(a[1], b[1])
    if t is n.Intersect:
        # Smooth-max is >= max(d1, d2), so it only shrinks the set.
        a, b = bounds(node.a, level), bounds(node.b, level)
        if a is None:
            return b
        if b is None:
            return a
        lo, hi = np.maximum(a[0], b[0]), np.minimum(a[1], b[1])
        return lo, np.maximum(hi, lo)  # disjoint operands: an empty box
    if t is n.Subtract:
        # Smooth subtraction is >= max(d1, -d2): never larger than a.
        return bounds(node.a, level)
    raise TypeError(f"no bounds rule for {t.__name__}")


def _noise_sum(node):
    """Upper bound on sum(amp_i * noise_i): 1 + 1/2 + ... over the octaves."""
    return 2.0 - 2.0 ** (1 - max(int(round(node.octaves)), 0)) if node.octaves >= 1 else 0.0


def _finish_growth(node):
    """How far ``Finish`` can move its child's surface outward."""
    if node.method == "cnc":
        r, s = abs(node.ridge), abs(node.width)
        return r - math.sqrt(max(r * r - 0.25 * s * s, 0.0))
    return 0.5 * max(node.layer, 0.0)


def _finish_slope(node):
    """Upper bound on what ``Finish`` adds to the gradient of its layered field
    (which is 1-Lipschitz: see ``numpy_eval._finish``). |grad n| <= 2 sqrt(3) / tap
    for the floored normals.

    - the groove seam * 4 t^2: 4 seam / layer;
    - FDM ridges, ridge * (profile pi / width, loops-to-raster ramp 1 / width,
      skin ramp 2 / layer, the ramp to zero halfway between layer lines 4 / layer,
      the band's fade 4 / (3 layer));
    - powder grain, of values below 1.75: three octaves of value noise times
      1 + downskin, the downskin weight's turn, and the band's fade;
    - scallops: the steepest flank, plus the cusp times the smoothstep on the
      normal (5 |grad n|) and the band's fade."""
    from .numpy_eval import finish_tap
    cn = 2.0 * math.sqrt(3.0) / max(finish_tap(node), 1e-9)
    if node.method == "cnc":
        r, s = abs(node.ridge), abs(node.width)
        u = min(0.5 * s, 0.999 * r)
        cusp = r - math.sqrt(max(r * r - u * u, 0.0))
        return u / math.sqrt(max(r * r - u * u, 1e-12)) + cusp * (5.0 * cn + 1.0 / (2.0 * max(s, 1e-9)))
    L = node.layer
    if L <= 0.0:
        return 0.0
    out = 4.0 * abs(node.seam) / L
    if node.method == "fdm" and node.ridge > 0.0 and node.width > 0.0:
        out += abs(node.ridge) * ((math.pi + 1.0) / node.width + 2.0 / L + 4.0 / L + 4.0 / (3.0 * L))
    if node.method == "powder" and node.rough > 0.0:
        rough, ds = abs(node.rough), abs(node.downskin)
        B = L + 4.0 * rough * (1.0 + ds)
        out += (rough * (1.0 + ds) * abs(node.rough_scale) * 1.5 * math.sqrt(3.0) * 3
                + rough * 1.75 * ds * cn + rough * 1.75 * (1.0 + ds) / (0.5 * B))
    return out


def _noise_slope(node):
    """Upper bound on |grad| of the fractal noise term: a unit value-noise cell
    has partials of at most 1.5 (6 f (1 - f) times a difference below 1), so
    its gradient norm is at most 1.5 sqrt(3); every octave's amplitude times
    frequency is 1."""
    return abs(node.magnitude) * node.scale * 1.5 * math.sqrt(3.0) * max(int(round(node.octaves)), 0)


def _bend_box(b, k):
    """Box of a straight-space box ``b`` bent by curvature ``k`` (pivot at the origin):
    the annular sector r in R - s y, theta in |k| x (clipped to +-pi)."""
    if abs(k) <= 1e-6:
        return b
    R, s = 1.0 / abs(k), (1.0 if k > 0 else -1.0)
    r0, r1 = sorted((R - s * b[0][1], R - s * b[1][1]))
    r0, r1 = max(r0, 0.0), max(r1, 0.0)
    t0, t1 = b[0][0] * abs(k), b[1][0] * abs(k)
    if t1 - t0 >= 2.0 * math.pi or t0 < -math.pi or t1 > math.pi:
        t0, t1 = -math.pi, math.pi  # the angle wraps: every direction
    ts = [t0, t1] + [m * math.pi / 2 for m in range(-2, 3) if t0 < m * math.pi / 2 < t1]
    pts = [(r * math.sin(t), s * (R - r * math.cos(t))) for r in (r0, r1) for t in ts]
    xs, ys = zip(*pts)
    lo = np.array([min(xs), min(ys), b[0][2]])
    hi = np.array([max(xs), max(ys), b[1][2]])
    return lo, hi


def _fold_region(node, region):
    """The box the child sees when ``region`` (world, about the origin) is
    folded by a domain repetition: each fold moves a point toward the origin
    (|q_i| <= |p_i|), and a periodic tile keeps it within half a period."""
    m = (np.full(3, math.inf) if region is None
         else np.maximum(np.abs(region[0]), np.abs(region[1])))
    t = type(node)
    if t is n.Tile:
        for i in range(3):
            if node.period[i] > 0.0 and node.half[i] < 0.0:
                m[i] = min(m[i], node.period[i] / 2.0)
    elif t is n.PatternLinear:
        m[:] = float(np.linalg.norm(m))
    elif t is n.PatternCircular:
        m[0] = m[2] = math.hypot(m[0], m[2])
    return -m, m


def _radius_from_axis(b, pivot, axis):
    """Largest distance from the axis through ``pivot`` over box ``b``."""
    return math.sqrt(sum(max((b[0][i] - pivot[i]) ** 2, (b[1][i] - pivot[i]) ** 2)
                         for i in range(3) if i != axis))


def _shear_norm(a):
    """Largest singular value of [[1, a], [0, 1]]: the twist Jacobian's
    norm at distance r from the axis, with a = |k| r."""
    return (a + math.sqrt(a * a + 4.0)) / 2.0


def _twist_region(region, node):
    """The region a twist's child sees: ``region`` swept round the axis."""
    c = np.asarray(node.pivot, dtype=float)
    r = _radius_from_axis(region, c, node.axis)
    lo, hi = np.array(region[0], dtype=float) - c, np.array(region[1], dtype=float) - c
    for i in range(3):
        if i != node.axis:
            lo[i], hi[i] = -r, r
    return lo + c, hi + c


def lipschitz(node: n.Node, region: AABB = None, native: float = math.inf) -> float:
    """Upper bound on |grad SDF| at every point of ``region`` (a world AABB;
    default ``bounds(node)``). ``math.inf`` when no bound is known.

    Domain operations carry the region into their child's frame, so a twist
    is charged for the largest radius the region reaches, not the solid's.
    ``native`` is the value assumed for a node with no proven constant
    (unknown by default); 1.0 measures only the stretch the IR's own
    operators add on top of however far such a field is already trusted.
    """
    if region is None:
        region = bounds(node)
    t = type(node)
    if t in (n.Sphere, n.Box, n.FractalTree, n.PointSet, n.Slab):
        return 1.0  # (a log-sum-exp's gradient is a convex combination of unit vectors)
    if t in _TPMS or t is n.GridLattice:
        if node.coords != 0:
            # theta (and phi) are angles: the gradient grows like 1 / r toward
            # the axis and the atan2 seam is a jump, so nothing is proven.
            return native
        return node.NORM * node.GRAD if t in _TPMS else 1.0
    if t in (n.TriangularPrism, n.Vesica) or t in _EXACT_HALF:
        return 1.0  # exact distances, or a max of unit-gradient planes
    if t in (n.FieldThickness, n.FieldBlend) and node.field is None:
        return lipschitz(node.children()[getattr(node, "base", 0)], None, native)
    if t in (n.FieldThickness, n.FieldBlend):
        # The thickness (or blend) follows the field, whose gradient adds to the
        # lattice's: nothing is proven.
        return native
    if t is n.Custom:
        return native if node.lipschitz is None else float(node.lipschitz)
    if t in (n.Ellipsoid, n.Helix, n.Thread, n.CurvilinearGyroid, n.GridSDF, n.SectionSolid, n.GizmoAxes, n.FluidSet):
        # IQ's ellipsoid is only approximate and its interior is steep
        # (gradients of 3 to 300 for 2:1 to 10:1 radii): no proven constant.
        # Helix and Thread measure along a helix, so the angular term has a
        # gradient of order pitch / (2 pi rho), unbounded toward the axis. The
        # curvilinear gyroids divide by a first-order gradient estimate.
        return native
    if t is n.Finish:
        # The layered field is 1-Lipschitz in the scaled child, which is
        # lipschitz(child) / max(child_lip, 1).
        child = lipschitz(node.child, region, native) / max(float(node.child_lip), 1.0)
        return max(child, 1.0) + _finish_slope(node)
    if t is n.Roughen:
        return lipschitz(node.child, region, native) + _noise_slope(node)
    if t is n.Displace:
        # Near the surface the value is divided by a bound on its own gradient
        # for a 1-Lipschitz child, so it is 1-Lipschitz there however gentle the
        # child (a child steeper than 1 scales the bound up with it); farther
        # out it is the child's, shifted.
        return max(lipschitz(node.child, region, native), 1.0)
    if t is n.Bend:
        # The library rescales the child's distance by clamp(r k, 0.25, 1),
        # whose slope times |d| grows with the distance: nothing is proven.
        return native
    if t in (n.Shell, n.Union, n.Intersect, n.Subtract):
        # |d| - h keeps |grad|. Hard min/max, and the smooth blends (a
        # convex combination of the two gradients plus a term that vanishes
        # where they're equal), are no steeper than the steeper operand.
        return max(lipschitz(c, region, native) for c in node.children())
    if t in (n.Tile, n.PatternLinear, n.PatternGrid, n.PatternCircular):
        # The folds are piecewise isometries: the child's constant, over the
        # folded region (None when that is unbounded).
        folded = _fold_region(node, region)
        return lipschitz(node.child, folded if np.isfinite(folded[1]).all() else None, native)
    if t is n.Transform and region is None:
        return lipschitz(node.child, None, native)  # a rigid placement stretches nothing
    if region is None:
        return math.inf  # a warp's stretch depends on where it's evaluated
    corners = _corners(*region)
    if t is n.Transform:
        q = node.quat
        local = _rotate(corners - np.asarray(node.center), (-q[0], -q[1], -q[2], q[3]))
        return lipschitz(node.child, (local.min(axis=0), local.max(axis=0)), native)
    if t is n.Twist:
        # Twisting keeps the axis coordinate and the radius, so the child
        # sees the region swept round the axis.
        swept = _twist_region(region, node)
        r = _radius_from_axis(region, np.asarray(node.pivot), node.axis)
        return lipschitz(node.child, swept, native) * _shear_norm(abs(node.k) * r)
    if t is n.Shear:
        S = np.asarray(node.matrix())
        c = np.asarray(node.pivot)
        child = (corners - c) @ S.T + c
        return (lipschitz(node.child, (child.min(axis=0), child.max(axis=0)), native)
                * float(np.linalg.norm(S, 2)))
    raise TypeError(f"no Lipschitz rule for {t.__name__}")


def twist_chain(tree):
    """The root twists of ``tree`` when the field is a stack of same-axis
    twists over a child with no warp: ``[outer, ..., inner]``, else None.

    About one axis line the stack is a single twist of rate sum(k_i): the
    axis coordinate and the radius are preserved, and the pivots' offsets
    along the axis only add a constant rotation, which is an isometry. That
    needs the pivots on one line; see :func:`twist_chain_child_lipschitz`.
    """
    chain, nd = [], tree
    while isinstance(nd, n.Twist):
        if chain and nd.axis != chain[0].axis:
            return None
        chain.append(nd)
        nd = nd.child
    if not chain or any(isinstance(x, (n.Twist, n.Shear)) for x in n.walk(nd)):
        return None
    return chain


def twist_chain_child_lipschitz(tree, region):
    """Lipschitz bound of the non-warp child under a :func:`twist_chain`, over
    the region swept round the axis. Pivots that are not on one axis line
    (their values can change at run time) leave the radius unpreserved: the
    result is then 1e30, which the per-point guard caps at the constant L."""
    chain = twist_chain(tree)
    axis = chain[0].axis
    c = np.asarray(chain[0].pivot, dtype=float)
    for t in chain[1:]:
        off = np.asarray(t.pivot, dtype=float) - c
        off[axis] = 0.0
        if np.abs(off).max() > 1e-6:
            return 1e30
    r = _radius_from_axis(region, c, axis)
    lo, hi = np.array(region[0], dtype=float), np.array(region[1], dtype=float)
    for i in range(3):
        if i != axis:
            lo[i], hi[i] = c[i] - r, c[i] + r
    return float(lipschitz(chain[-1].child, (lo, hi), native=1.0))


def warp_chain(tree):
    """The root twists of ``tree`` when it is a stack of twists, about any
    axes, over a child with no warp: ``[outer, ..., inner]``, else None."""
    chain, nd = [], tree
    while isinstance(nd, n.Twist):
        chain.append(nd)
        nd = nd.child
    if not chain or any(isinstance(x, (n.Twist, n.Shear)) for x in n.walk(nd)):
        return None
    return chain


def warp_chain_child_lipschitz(tree, region):
    """Lipschitz bound of the non-warp child under a :func:`warp_chain`, over
    ``region`` swept round each twist's axis in turn, outermost first."""
    chain = warp_chain(tree)
    for t in chain:
        region = _twist_region(region, t)
    return float(lipschitz(chain[-1].child, region, native=1.0))


def point_guard(tree):
    """Which per-point step guard ``tree`` gets: ``"axis"`` for a stack of
    same-axis twists (one twist of rate sum(k_i)), ``"chain"`` for twists
    about different axes (each one's stretch applied in turn), else None."""
    if twist_chain(tree) is not None:
        return "axis"
    return "chain" if warp_chain(tree) is not None else None


def point_guard_child_lipschitz(tree, region):
    """The child bound for whichever per-point guard :func:`point_guard` names."""
    if twist_chain(tree) is not None:
        return twist_chain_child_lipschitz(tree, region)
    return warp_chain_child_lipschitz(tree, region)


def guard_values(tree):
    """Sphere-tracing guard for an IR tree whose field overestimates
    distance because a twist or shear stretches space (Docs/SDF_IR.md).

    Returns None (no correction needed or possible), or (lo, hi, margin,
    inv_l): within the solid's IR bounds [lo, hi] grown by `margin` the field
    is scaled by inv_l = 1/L, L its Lipschitz bound over that region; outside
    it the distance to [lo, hi] is used, which bounds the distance to
    anything inside. Parts with no proven constant count as L = 1: only the
    stretch the IR's own operators add is corrected, on top of however far
    the renderer already trusts them.
    """
    b = finite_bounds(tree)
    if b is None:
        return None
    lo, hi = np.asarray(b[0]), np.asarray(b[1])
    margin = 0.05 * float(np.linalg.norm(hi - lo)) + 1e-3
    lips = lipschitz(tree, (lo - margin, hi + margin), native=1.0)
    if not (1.0 + 1e-6 < lips < math.inf):
        return None
    return tuple(map(float, lo)), tuple(map(float, hi)), margin, 1.0 / lips


def finite_bounds(tree):
    """bounds(tree) as float tuples, or None unless finite and
    non-empty (the same conditions set_sdf_bounds accepts)."""
    b = bounds(tree)
    if b is None:
        return None
    lo, hi = tuple(float(v) for v in b[0]), tuple(float(v) for v in b[1])
    if not all(math.isfinite(v) for v in lo + hi) or any(a >= c for a, c in zip(lo, hi)):
        return None
    return lo, hi


