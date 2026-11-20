"""
fluidform/evolving_section.py
============================
Solids whose 2D cross-section evolves continuously along an axis: one
round channel that buds into dozens, or a plain interface between two
fluids that grows fingers on fingers. Coral-like channel networks for heat
exchangers, manifolds and mixers.

The idea
--------
A *section generator* is a 2D signed field ``F(x, z; s)`` over the cross-
section plane, with ``s`` running 0 → 1 along the part's axis (local +Y,
``s = y / length``). An ``EvolvingSection`` turns it into a 3D solid by
thresholding: the solid is where ``lo <= F <= hi`` (its ``band``). The
same generator, thresholded three ways, gives three parts that tile space
exactly and can't overlap::

    channels / hot fluid   band = (None, 0)       F <= 0
    wall                   band = (0, t)          0 <= F <= t
    outside / cold fluid   band = (t, None)       F >= t

(For a two-fluid generator, centre the wall on the interface instead:
``(None, -t/2)``, ``(-t/2, t/2)``, ``(t/2, None)``.)

Each generator also returns its gradient magnitudes ``|∇xy F|`` and
``|∂F/∂s|``. The band's faces are offsets in the section, ``F / |∇xy F| =
lo, hi``, so a wall ``hi - lo`` thick is that thick in every cross-section
however hard the section is stretched: printed axis-up, that's the width
each layer prints. The 3D distance divides the in-section one by
``sqrt(1 + lean²)``, ``lean = |∂F/∂s| / (length |∇xy F|)`` being how far
the face moves per mm of axis, so it stays safe to sphere-trace however
fast the section evolves.

Generators
----------
``SplittingSection``
    Coral budding. One channel pinches into a peanut and divides in two,
    then each child divides, alternating directions (an H-tree in section),
    until ``2**levels`` channels sit on a uniform grid. Each split happens
    over its own stretch of the axis, so the section evolves continuously.
    Channel radii follow Murray's law (2**(-1/3) per split for laminar
    flow). The field folds the section plane once per level, as
    ``FractalManifold`` does, so it costs O(levels), not O(channels), and
    it's exact while each split is in progress. One fluid in the channels,
    the other round them. ``arity`` 2, 3 or 4 sets how many children each
    channel buds (kaleidoscopic folds); ``symmetric`` re-merges them in
    mirror image so both ends are one channel. 2-way splits get a pointed
    crotch (a rhombus web that closes at a finite slope), so they print
    axis-up without support; 3- and 4-way splits, and every merge (an
    upside-down split), need support.

``DiscSplittingSection``
    Budding that fills a circle. ``SplittingSection`` buds along alternating
    axes, so its channels sit on a grid and fill a rectangle. This variant
    bisects the unit disc into equal areas, again and again, along each
    region's principal axis; the channels are the final cells' centroids,
    and every split's two children are at +-delta from their parent (the
    centroid of the pair). Same 2-way pointed crotches, so it prints
    axis-up; no re-merge. No mirror symmetry to fold, so the field is the
    exact distance to every channel and web (O(2**levels), loops at run
    time).

``TransitionSection``
    A vent adapter: a `DiscSplittingSection` budding into a round core,
    then the channels glide (by optimal assignment, so they never collide)
    to the sites of a rectangular layout while the envelope morphs from a
    circle to a rounded rectangle. A section may supply its own envelope
    shape with ``envelope_dist(p, s) -> (d, rate)``; `EvolvingSection` then
    uses it instead of a radius.

``MazeSection``
    Coral growth into a labyrinth. A random spanning tree on a grid grows
    tip-first from a central hub, each branch over its own stretch of the
    axis, until its corridors fill the section as a perfect maze. Hot is
    within half a corridor of the tree, cold the maze's walls: both stay
    one connected piece (a thickened tree, and the complement of something
    with no loops). The field is the exact distance to the tree, from a
    3 x 3 cell lookup. With ``symmetric`` it retracts again, tip-first,
    so both ends are the hub: printable axis-up both ways.

    Maze growth rules: ``straightness`` (corridors keep their heading) and
    ``grain`` (corridors lie along X or Z) change the tree's character
    without changing its guarantees.

``ChainSection``
    A chain of two rules: a ``SplittingSection`` buds one channel into
    ``arity**levels``, then every bud grows its own ``MazeSection`` in its
    own cell. The budding field folds the plane into the nearest bud's
    frame; the maze is grown in that frame, so neighbouring mazes are
    mirror images that never touch. Each fluid stays connected (a trunk of
    buds, each rooted in a loopless tree; the cold side is their
    complement). It only grows, so it prints axis-up; it can't retract.

``FingeringSection``
    Labyrinth growth for two fluids. The section starts as a disc split
    down the middle: one fluid each side of a straight interface. Along the
    axis, a hierarchy of nested vortices (one big one, ``branching``
    smaller ones inside it, and so on) twists that interface into spirals
    with spirals on them. Each vortex is a *twist map*: it rotates the
    plane inside its disc by an angle that falls smoothly to zero at its
    rim. That's a diffeomorphism that's the identity outside the disc, and
    every disc is inside the envelope. So however wild the interface gets,
    **each fluid stays one connected region in every cross-section**: no
    isolated pockets (dead zones, powder traps) can nucleate, which is what
    goes wrong if you grow a labyrinth by fading in noise octaves. With
    ``symmetric=True`` the vortices ramp up and back down, so both ends are
    plain halves: one simple port per fluid at each end.

Your own
    Any ``@ti.data_oriented`` object with

    * ``@ti.func eval(self, p: vec2, s: f32) -> vec3``: ``(F, |∇xy F|,
      |∂F/∂s|)`` at section point ``p = (x, z)``;
    * ``@ti.func envelope(self, s: f32) -> vec2``: ``(R, dR/ds)``, the
      outer radius the section is meant to fill;
    * ``max_radius``: a float bounding ``R`` (for the AABB);
    * ``exact``: True if ``F / |∇F|`` never overshoots the true distance
      by much (then ``safety``, default 1, scales it). Otherwise also
      ``level_index(c)`` and ``@ti.func level_distance(self, p, s, i, d) ->
      vec3``: lower and upper bounds on the in-section distance to the
      level set ``F / |∇F| = c`` (each band face), and a bound on how fast
      it moves (mm per unit s), valid within ``bake_cell`` mm and
      ``bake_ds`` of the point. ``d`` is ``F / |∇F|`` at the point, which
      the caller has already evaluated (so the generator needn't again).
      See ``FingeringSection`` for why and how.

``SectionStrip`` lays a row of thin slices of a generator at evenly spaced
stations side by side, as one object: a filmstrip of how the section
evolves.
"""

import math

import numpy as np
import taichi as ti

from .geometry_object import GeometryObject
from ._runtime import ensure_init


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

@ti.func
def _ramp(a: ti.f32, b: ti.f32, s: ti.f32) -> ti.math.vec2:
    """Smoothstep from a to b and its derivative: (w, dw/ds)."""
    t = ti.math.clamp((s - a) / (b - a), 0.0, 1.0)
    return ti.Vector([t * t * (3.0 - 2.0 * t), 6.0 * t * (1.0 - t) / (b - a)])


def _ramp_np(a, b, s):
    t = np.clip((np.asarray(s, float) - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t), 6.0 * t * (1.0 - t) / (b - a)


@ti.func
def _rhombus(p: ti.math.vec2, b: ti.math.vec2) -> ti.f32:
    """Exact SDF of a rhombus with half-diagonals b (Quilez)."""
    q = ti.abs(p)
    nd = b.x * (b.x - 2.0 * q.x) - b.y * (b.y - 2.0 * q.y)
    h = ti.math.clamp(nd / b.dot(b), -1.0, 1.0)
    d = (q - 0.5 * b * ti.Vector([1.0 - h, 1.0 + h])).norm()
    return d * ti.math.sign(q.x * b.y + q.y * b.x - b.x * b.y)


@ti.func
def _with_lift(d: ti.f32, web: ti.f32, gs: ti.f32, r: ti.f32, wg: ti.f32) -> ti.f32:
    """SplittingSection's axis rate for min(d, web): a closed web's lift (rate
    wg) counts only where that web is the nearest surface, so the far field
    keeps its rate (r is unused, kept for the twins' signature)."""
    out = gs
    if web < d:
        out += wg
    return out


@ti.func
def _soft_abs(x: ti.f32, e: ti.f32) -> ti.f32:
    """|x|, its corner at 0 replaced by a parabola over |x| < e (exact |x|
    for e = 0). C1 and 1-Lipschitz."""
    a = ti.abs(x)
    if e > 1e-6 and a < e:
        a = 0.5 * (x * x / ti.max(e, 1e-6) + e)
    return a


# ---------------------------------------------------------------------------
# SplittingSection — coral budding
# ---------------------------------------------------------------------------

_MOTIFS = {"circle": 0, "lobed": 1}


@ti.func
def _progress(a: ti.f32, b: ti.f32, s: ti.f32, symmetric: ti.template()) -> ti.math.vec2:
    """A split's progress (w, dw/ds): up over [a, b]; with `symmetric`,
    back down over [1 - b, 1 - a] too."""
    w = _ramp(a, b, s)
    if ti.static(symmetric):
        dn = _ramp(a, b, 1.0 - s)
        w = ti.Vector([w.x * dn.x, w.y * dn.x - w.x * dn.y])
    return w


def _progress_np(a, b, s, symmetric):
    w, dw = _ramp_np(a, b, s)
    if symmetric:
        d, dd = _ramp_np(a, b, 1.0 - np.asarray(s, float))
        w, dw = w * d, dw * d - w * dd
    return w, dw


# Per-arity fold: the mirror normals applied each level (a point is folded
# to the side where p·n >= 0) and the direction of the kept child.
_S60, _C60 = math.sin(math.pi / 3.0), math.cos(math.pi / 3.0)
_FOLDS = {
    # Two children, alternating X and Z: an H-tree.
    2: ([[(1.0, 0.0)], [(0.0, 1.0)]], [(1.0, 0.0), (0.0, 1.0)]),
    # Four children on the diagonals.
    4: ([[(1.0, 0.0), (0.0, 1.0)]], [(1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0))]),
    # Three children at 120°: fold into the 0..60° wedge (mirror in X,
    # reflect across the 60° line, mirror again); the kept child is at 0°.
    3: ([[(0.0, 1.0), (_S60, -_C60), (0.0, 1.0)]], [(1.0, 0.0)]),
}
_DEFAULT_RATIO = {2: 2.0 ** -0.5, 3: 0.45, 4: 0.5}


@ti.data_oriented
class SplittingSection:
    """Channels that pinch and divide along the axis (see the module
    docstring).

    Parameters
    ----------
    levels : int
        Number of splits; ``arity**levels`` channels at the end.
    arity : 2, 3 or 4
        Children per split. 2: an H-tree, alternating X and Z, on a square
        grid. 4: four children on the diagonals, on a square grid. 3: three
        children at 120° — a clustered, coral-like pattern.
    start_diameter : float
        The single channel's diameter at s = 0.
    width : float
        Span of the final channel centres along x.
    ratio : float, optional
        Each level's child offset / the previous level's. Default: 2**-0.5
        (arity 2) or 0.5 (arity 4), which fill the area evenly, and 0.45
        for arity 3, near the largest that keeps each subtree in its own
        120° wedge (sin 60° / (1 + sin 60°) = 0.464), as the fold needs.
    murray_exponent : float
        Each split shrinks the radius by ``arity**(-1/n)``. 3 = Murray's law
        for laminar flow; 2 keeps the total channel area constant.
    motif : "circle" or "lobed"
        Channel shape. ``lobed`` scallops the circle with ``lobes`` lobes
        (use an even number, so mirrored children match) of relative depth
        ``lobe_depth``: more perimeter per channel.
    s_start, s_end : float
        The stretch of the axis (0..1) over which the splits happen.
    symmetric : bool
        Re-merge in mirror image over ``1 - s_end .. 1 - s_start``, so both
        ends are one round channel (needs ``s_end <= 0.5``).

    Printing axis-up: 2-way splits (pointed) print without support. 3- and
    4-way splits don't: with round children, the centre of a cluster is
    the point farthest from all of them, so it opens before the gaps
    between them, and the wall round it starts as an island in mid-air.
    (Simultaneous splits also pass briefly through a ring of children
    round a pocket of the outer fluid; it's open at one end, a blind
    dimple, unless the finished channels end too close together.)
    overlap : float, 0..1
        How much each split's stretch overlaps the next one's.
    blend : float
        Rounds each pinching neck, as a fraction of the channel radius
        (3- and 4-way splits).
    pointed : bool
        2-way splits only (the default for them): instead of rounding the
        neck, join the two children with a rhombus-shaped web whose width
        shrinks linearly, closing at `web_close` of the split's progress.
        Two round channels pinch apart with a vertical tangent, so the top
        of a round crotch is a flat arch, unsupported when printed
        axis-up; the web closes it at a finite slope, like a gothic arch.
        Once it has closed, the bare line it leaves between the children is
        lifted off over the rest of the split (a smoothstep in the split's
        progress), so the distance never jumps where a web ends.
    gap : float, optional
        Clearance from the outermost channels to the envelope. Default: the
        final channel radius.
    """

    # F is a distance already (a fold of circles), up to the lobes'
    # approximate normalisation: measured within 4% of the true distance,
    # so a 0.9 safety factor covers it.
    exact = True
    safety = 0.9

    def __init__(self, levels=6, start_diameter=12.0, width=56.0, murray_exponent=3.0,
                 motif="circle", lobes=4, lobe_depth=0.15, s_start=0.1, s_end=0.85,
                 overlap=0.6, blend=0.5, gap=None, arity=2, ratio=None, symmetric=False,
                 pointed=None, web_close=0.75):
        ensure_init()
        K = int(levels)
        if K < 1:
            raise ValueError("levels must be at least 1")
        if arity not in _FOLDS:
            raise ValueError("arity must be 2, 3 or 4")
        if motif not in _MOTIFS:
            raise ValueError(f"motif must be one of {sorted(_MOTIFS)}")
        if not 0.0 <= s_start < s_end <= 1.0:
            raise ValueError("need 0 <= s_start < s_end <= 1")
        if symmetric and s_end > 0.5:
            raise ValueError("symmetric sections need s_end <= 0.5")
        if not 0.0 <= overlap <= 1.0:
            raise ValueError("overlap must be in 0..1 (a split may not reach past the next one)")
        self.levels, self.arity = K, int(arity)
        self.symmetric = 1 if symmetric else 0
        q = float(ratio) if ratio is not None else _DEFAULT_RATIO[self.arity]
        folds, dirs = _FOLDS[self.arity]
        self.folds = [folds[k % len(folds)] for k in range(K)]
        self.dirs = [dirs[k % len(dirs)] for k in range(K)]
        # The fold is exact only if each child's subtree stays on its side
        # of every mirror: it reaches back towards it by the later offsets
        # along the mirror's normal (every other level for arity 2, which
        # alternates axes; every level otherwise), and its mirrors are
        # `room` x its own offset away.
        reach = q * q / (1.0 - q * q) if self.arity == 2 else q / (1.0 - q)
        room = _S60 if self.arity == 3 else 1.0
        if reach > room + 1e-9:
            limit = math.sqrt(room / (1.0 + room)) if self.arity == 2 else room / (1.0 + room)
            raise ValueError(f"ratio {q:g} is too large for arity {self.arity}: subtrees would cross "
                             f"their mirrors (need ratio <= {limit:.3f})")
        self.ratio = q
        unit = [q ** k for k in range(K)]
        span = np.abs(self._centers(unit, np.ones(K))[:, 0]).max()
        L0 = 0.5 * width / span
        self.lengths = [L0 * u for u in unit]
        step = (s_end - s_start) / K
        w = step * (1.0 + overlap)
        self.zones = [(s_start + k * step, min(s_start + k * step + w, s_end)) for k in range(K)]
        self.r0 = 0.5 * start_diameter
        self.murray_exponent = float(murray_exponent)
        self.shrink = math.log(self.arity) / self.murray_exponent   # radius = r0 exp(-shrink * sum w)
        self.r_end = self.r0 * self.arity ** (-K / self.murray_exponent)
        self.motif = _MOTIFS[motif]
        self.lobes = int(lobes)
        self.lobe_depth = float(lobe_depth) if motif == "lobed" else 0.0
        self.blend = float(blend)
        self.pointed = 1 if (pointed if pointed is not None else self.arity == 2) else 0
        if self.pointed and self.arity != 2:
            raise ValueError("pointed crotches are for 2-way splits")
        self.web_close = float(web_close)
        if not 0.0 < self.web_close < 1.0:
            raise ValueError("web_close must be in (0, 1)")
        self.gap = float(gap) if gap is not None else self.r_end
        self.max_radius = float(max(self.envelope_py(s)[0] for s in np.linspace(0.0, 1.0, 201)))
        # Per-level constants for the kernels, in a field rather than baked
        # in: the level loops then compile once, not once per level at each
        # of the (many) places the scene inlines this section. Row k:
        # zone a, b, length, child direction (2), then the fold normals.
        self.n_folds = len(self.folds[0])
        rows = np.zeros((K, 5 + 2 * self.n_folds), np.float32)
        for k in range(K):
            rows[k, :5] = [*self.zones[k], self.lengths[k], *self.dirs[k]]
            rows[k, 5:] = np.array(self.folds[k], float).ravel()
        self._lv = ti.field(ti.f32, shape=rows.shape)
        self._lv.from_numpy(rows)

    # ── Python twins (tests, sizing) ────────────────────────────────────────

    def _centers(self, lengths, w):
        """Channel centres for per-level offsets lengths[k] * w[k]."""
        pts = [(np.zeros(2), 0.0)]               # (centre, frame angle)
        for k in range(self.levels):
            o = lengths[k] * w[k]
            nxt = []
            for c, ang in pts:
                if self.arity == 2:
                    d = np.array(self.dirs[k])
                    nxt += [(c + o * d, ang), (c - o * d, ang)]
                elif self.arity == 4:
                    for sx in (1, -1):
                        for sz in (1, -1):
                            nxt.append((c + o / math.sqrt(2.0) * np.array([sx, sz]), ang))
                else:
                    for j in range(3):
                        a = ang + 2.0 * math.pi * j / 3.0
                        nxt.append((c + o * np.array([math.cos(a), math.sin(a)]), a))
            pts = nxt
        return np.array([c for c, _ in pts])

    def progress_py(self, s):
        """Per-split progress w_k(s) in 0..1 and its derivative."""
        return [_progress_np(a, b, s, self.symmetric) for a, b in self.zones]

    def radius_py(self, s) -> float:
        """Channel radius at s."""
        return self.r0 * math.exp(-self.shrink * sum(p[0] for p in self.progress_py(s)))

    def centers_py(self, s) -> np.ndarray:
        """Every channel centre at s (arity**levels of them, coincident
        before their split), shape (arity**levels, 2)."""
        return self._centers(self.lengths, [p[0] for p in self.progress_py(s)])

    def _extent(self, w, dw):
        if self.arity == 2:
            ex = sum(self.lengths[k] * w[k] for k in range(0, self.levels, 2))
            ez = sum(self.lengths[k] * w[k] for k in range(1, self.levels, 2))
            dex = sum(self.lengths[k] * dw[k] for k in range(0, self.levels, 2))
            dez = sum(self.lengths[k] * dw[k] for k in range(1, self.levels, 2))
            e = math.hypot(ex, ez)
            return e, ((ex * dex + ez * dez) / e if e > 1e-9 else 0.0)
        return (sum(L * a for L, a in zip(self.lengths, w)),
                sum(L * a for L, a in zip(self.lengths, dw)))

    def envelope_py(self, s):
        """(R, dR/ds) at s, as `envelope`."""
        prog = self.progress_py(s)
        w, dw = [float(p[0]) for p in prog], [float(p[1]) for p in prog]
        r = self.r0 * math.exp(-self.shrink * sum(w))
        dr = -r * self.shrink * sum(dw)
        e, de = self._extent(w, dw)
        k = 1.0 + self.lobe_depth
        return e + r * k + self.gap, de + dr * k

    def min_gap_py(self, s) -> float:
        """Smallest surface-to-surface gap between channels at s that have
        finished separating (negative while a split is still pinching)."""
        c = self.centers_py(s)
        r = self.radius_py(s) * (1.0 + self.lobe_depth)
        d = np.linalg.norm(c[:, None] - c[None], axis=-1)
        d = d[d > 1e-6]
        return float(d.min() - 2.0 * r) if len(d) else math.inf

    # ── Taichi ─────────────────────────────────────────────────────────────

    @ti.func
    def _radius(self, s: ti.f32) -> ti.math.vec2:
        w, dw = 0.0, 0.0
        for k in range(self.levels):
            p = _progress(self._lv[k, 0], self._lv[k, 1], s, self.symmetric)
            w += p.x
            dw += ti.abs(p.y)
        r = self.r0 * ti.exp(-self.shrink * w)
        return ti.Vector([r, r * self.shrink * dw])

    @ti.func
    def envelope(self, s: ti.f32) -> ti.math.vec2:
        e, de = 0.0, 0.0
        if ti.static(self.arity == 2):
            ex, ez, dex, dez = 0.0, 0.0, 0.0, 0.0
            for k in range(self.levels):
                p = _progress(self._lv[k, 0], self._lv[k, 1], s, self.symmetric)
                if k % 2 == 0:
                    ex += self._lv[k, 2] * p.x
                    dex += self._lv[k, 2] * p.y
                else:
                    ez += self._lv[k, 2] * p.x
                    dez += self._lv[k, 2] * p.y
            e = ti.sqrt(ex * ex + ez * ez)
            if e > 1e-6:
                de = (ex * dex + ez * dez) / e
        else:
            for k in range(self.levels):
                p = _progress(self._lv[k, 0], self._lv[k, 1], s, self.symmetric)
                e += self._lv[k, 2] * p.x
                de += self._lv[k, 2] * p.y
        rr = self._radius(s)
        k = 1.0 + self.lobe_depth
        return ti.Vector([e + rr.x * k + self.gap, de - rr.y * k])

    @ti.func
    def _fold(self, p: ti.math.vec2, s: ti.f32) -> ti.types.vector(6, ti.f32):
        """Fold `p` into the frame of its nearest channel: (u.x, u.z, web,
        |∂F/∂s| bound, channel radius, the closed webs' lift rate). `eval` is
        a distance in that frame; ChainSection grows a maze in it. The lift
        rate counts only where the web is the nearest surface:
        `_with_lift`."""
        rr = self._radius(s)
        r = rr.x
        u = ti.Vector([p.x, p.y])
        gs = rr.y * (1.0 + self.lobe_depth)
        web = 1e9
        wg = 0.0
        for k in range(self.levels):
            pr = _progress(self._lv[k, 0], self._lv[k, 1], s, self.symmetric)
            length = self._lv[k, 2]
            o = length * pr.x
            dirk = ti.Vector([self._lv[k, 3], self._lv[k, 4]])
            if ti.static(self.pointed):
                for f in ti.static(range(self.n_folds)):
                    nn = ti.Vector([self._lv[k, 5 + 2 * f], self._lv[k, 6 + 2 * f]])
                    d = u.dot(nn)
                    u += (ti.abs(d) - d) * nn
                # The web: a rhombus across the split, from child centre to
                # child centre, its width shrinking linearly to nothing. Once
                # closed it is the bare segment between the children, lifted
                # off by up to length + r over the rest of the split, so it
                # never vanishes in one step.
                half = r * (1.0 - pr.x / self.web_close)
                lf = _ramp(self.web_close, 1.0, pr.x)
                if o > 1e-4 and lf.x < 1.0:
                    n0 = dirk
                    t0 = ti.Vector([-n0.y, n0.x])
                    rb = ti.Vector([u.dot(n0), u.dot(t0)])
                    wd = 0.0
                    if half > 0.0:
                        wd = _rhombus(rb, ti.Vector([o, half]))
                    else:
                        wd = ti.Vector([ti.max(ti.abs(rb.x) - o, 0.0), rb.y]).norm() + lf.x * (length + r)
                    web = ti.min(web, wd)
                gs += (length + r / self.web_close) * ti.abs(pr.y) + rr.y
                wg += ti.abs(lf.y * pr.y) * (length + r)
            else:
                # Soft folds only while the split is under way: before it,
                # the channel is untouched; after it, the children are apart.
                e = self.blend * r * pr.x * (1.0 - pr.x) * 4.0
                for f in ti.static(range(self.n_folds)):
                    nn = ti.Vector([self._lv[k, 5 + 2 * f], self._lv[k, 6 + 2 * f]])
                    d = u.dot(nn)
                    u += (_soft_abs(d, e) - d) * nn
                gs += self.n_folds * 2.0 * self.blend * (r * ti.abs(pr.y) + rr.y)
            u -= dirk * o
            gs += length * ti.abs(pr.y)
        return ti.Vector([u.x, u.y, web, gs, r, wg])

    @ti.func
    def eval(self, p: ti.math.vec2, s: ti.f32) -> ti.math.vec3:
        fo = self._fold(p, s)
        u, web, gs, r = ti.Vector([fo[0], fo[1]]), fo[2], fo[3], fo[4]
        rho = u.norm()
        d = rho - r
        if ti.static(self.motif == 1):
            th = ti.atan2(u.y, u.x)
            amp = r * self.lobe_depth
            d = (rho - r - amp * ti.cos(self.lobes * th)) / ti.sqrt(
                1.0 + (amp * self.lobes / ti.max(rho, 0.5 * r)) ** 2)
        return ti.Vector([ti.min(d, web), 1.0, _with_lift(d, web, gs, r, fo[5])])


# ---------------------------------------------------------------------------
# MazeSection — coral growth into a labyrinth
# ---------------------------------------------------------------------------

@ti.data_oriented
class MazeSection:
    """One channel that grows coral-like branches until it fills the
    section as a maze (see the module docstring).

    A random spanning tree on a square grid of `cell` mm, rooted at a
    central hub. Each branch grows tip-first from its parent's cell centre
    to its own, over its own stretch of the axis, in order of depth from
    the hub, so the growth front moves continuously outward. Hot fluid is
    within `channel_width / 2` of the grown tree; at full growth that's a
    perfect maze's corridors, and the cold side is its walls.

    Both fluids stay one connected piece in every section, by
    construction: the hot side is a thickened tree, and the cold side is
    the complement of a set with no loops (neighbouring corridors that
    aren't joined stay `cell - channel_width` apart). The field is the
    exact distance to the tree, found from the 3 x 3 cells round a point,
    so no baking is needed.

    Parameters
    ----------
    radius : float
        Envelope radius.
    cell : float
        Maze grid pitch.
    channel_width : float
        Corridor (hot channel) width. ``cell - channel_width`` is left for
        the walls and the cold passages between corridors.
    hub_diameter : float
        The central channel the tree grows from: the hot inlet's bore.
    branchiness : float, 0..1
        How bushy the tree is: 0 grows long winding corridors (depth-first),
        1 short, branching ones (random Prim).
    straightness : float, 0..1
        How strongly a corridor keeps its heading when it extends: 0 turns
        at random, 1 mostly runs straight (long hallways, few kinks).
    grain : float, -1..1
        Bias towards one axis: > 0 grows along X (corridors lie along X, so
        the cold passages between them do too), < 0 along Z. Anisotropic
        mazes give the flow a preferred direction across the section.
    seed : int
        Maze seed.
    s_start, s_end : float
        The stretch of the axis over which the tree grows.
    symmetric : bool
        Shrink back to the hub in mirror image (needs ``s_end <= 0.5``), so
        both ends are the hub alone.
    """

    exact = True
    safety = 1.0

    def __init__(self, radius=24.0, cell=3.6, channel_width=1.4, hub_diameter=8.0, branchiness=0.6,
                 straightness=0.0, grain=0.0, seed=1, s_start=0.05, s_end=0.45, symmetric=True):
        ensure_init()
        if not 0.0 < channel_width < cell:
            raise ValueError("need 0 < channel_width < cell")
        if not 0.0 <= s_start < s_end <= 1.0:
            raise ValueError("need 0 <= s_start < s_end <= 1")
        if symmetric and s_end > 0.5:
            raise ValueError("symmetric sections need s_end <= 0.5")
        if not 0.0 <= straightness <= 1.0:
            raise ValueError("straightness must be in 0..1")
        if not -1.0 < grain < 1.0:
            raise ValueError("grain must be in (-1, 1)")
        if hub_diameter < channel_width:
            raise ValueError("hub_diameter must be at least channel_width")
        self.radius = self.max_radius = float(radius)
        self.cell, self.half_w = float(cell), 0.5 * float(channel_width)
        self.hub_r = 0.5 * float(hub_diameter)
        self.symmetric = 1 if symmetric else 0
        n = int(math.ceil(radius / cell)) + 1
        self.n = n
        rng = np.random.default_rng(seed)

        # Cells whose corridor fits inside the envelope with a cold gap
        # (as wide as the gaps between corridors) outside it.
        def centre(i, j):
            return np.array([i * cell, j * cell])
        limit = radius - (cell - self.half_w)
        cells = {(i, j) for i in range(-n, n + 1) for j in range(-n, n + 1)
                 if np.linalg.norm(centre(i, j)) <= limit}
        # Cells swallowed by the hub, and the ring attached straight to it.
        hub_core = self.hub_r - self.half_w
        swallowed = {c for c in cells if np.linalg.norm(centre(*c)) + self.half_w <= self.hub_r}
        attached = [c for c in cells - swallowed if np.linalg.norm(centre(*c)) <= self.hub_r + 0.9 * cell]
        parent, depth, heading = {}, {}, {}
        for c in attached:
            v = centre(*c)
            parent[c] = v / max(np.linalg.norm(v), 1e-9) * hub_core     # a point on the hub
            depth[c] = 1
            heading[c] = None
        # Growing-tree maze from the attached ring: take the newest frontier
        # cell (a long winding corridor) or a random one (a bushy tree).
        active = list(attached)
        rng.shuffle(active)
        while active:
            k = len(active) - 1 if rng.random() > branchiness else int(rng.integers(len(active)))
            c = active[k]
            nbrs = [(c[0] + a, c[1] + b) for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1))]
            nbrs = [m for m in nbrs if m in cells and m not in swallowed and m not in parent]
            if not nbrs:
                active.pop(k)
                continue
            if straightness == 0.0 and grain == 0.0:
                m = nbrs[int(rng.integers(len(nbrs)))]
            else:
                wts = np.array([(1.0 + grain if m[1] == c[1] else 1.0 - grain)
                                * (1.0 + 16.0 * straightness if heading[c] == (m[0] - c[0], m[1] - c[1]) else 1.0)
                                for m in nbrs])
                m = nbrs[int(rng.choice(len(nbrs), p=wts / wts.sum()))]
            parent[m] = centre(*c)
            depth[m] = depth[c] + 1
            heading[m] = (m[0] - c[0], m[1] - c[1])
            active.append(m)
        self.depth = max(depth.values()) if depth else 1
        step = (s_end - s_start) / self.depth
        self.windows = {c: (s_start + (d - 1) * step, s_start + d * step) for c, d in depth.items()}
        self.parents = parent
        self.cells = sorted(parent)
        # One record per grid cell: (parent x, parent z, grow start, end);
        # start < 0 marks a cell with no branch.
        rec = np.full((2 * n + 1, 2 * n + 1, 4), -1.0, np.float32)
        for c, pt in parent.items():
            a, b = self.windows[c]
            rec[c[0] + n, c[1] + n] = (pt[0], pt[1], a, b)
        self._rec = ti.Vector.field(4, ti.f32, shape=(2 * n + 1, 2 * n + 1))
        self._rec.from_numpy(rec)
        self.tip_speed = cell / step      # mm per unit s while a branch grows

    # ── Python twins ───────────────────────────────────────────────────────

    def growth_py(self, s) -> float:
        return min(s, 1.0 - s) if self.symmetric else s

    def segments_py(self, s):
        """The grown tree at s: [(a, b)] segments (the hub is separate)."""
        g = self.growth_py(s)
        out = []
        for c, pt in self.parents.items():
            a, b = self.windows[c]
            t = min(max((g - a) / (b - a), 0.0), 1.0)
            if t > 0.0:
                cc = np.array([c[0] * self.cell, c[1] * self.cell])
                out.append((pt, pt + t * (cc - pt)))
        return out

    # ── Taichi ─────────────────────────────────────────────────────────────

    @ti.func
    def envelope(self, s: ti.f32) -> ti.math.vec2:
        return ti.Vector([self.radius, 0.0])

    @ti.func
    def eval(self, p: ti.math.vec2, s: ti.f32) -> ti.math.vec3:
        g = s
        if ti.static(self.symmetric):
            g = ti.min(s, 1.0 - s)
        # The hub, then the branches recorded in the 3 x 3 cells round p
        # (each cell records the branch growing into it). Anything further
        # is at least a cell away, so the distance is capped there.
        d = ti.min(p.norm() - (self.hub_r - self.half_w), self.cell)
        i0 = ti.cast(ti.round(p.x / self.cell), ti.i32)
        j0 = ti.cast(ti.round(p.y / self.cell), ti.i32)
        growing = 0.0
        n = ti.static(self.n)
        for k in range(9):
            i, j = i0 + k // 3 - 1, j0 + k % 3 - 1
            if -n <= i <= n and -n <= j <= n:
                r = self._rec[i + n, j + n]
                if r.z >= 0.0:
                    t = ti.math.clamp((g - r.z) / (r.w - r.z), 0.0, 1.0)
                    if t > 0.0:
                        pa = ti.Vector([r.x, r.y])
                        tip = pa + t * (ti.Vector([i, j]) * self.cell - pa)
                        ab = tip - pa
                        h = ti.math.clamp((p - pa).dot(ab) / ti.max(ab.dot(ab), 1e-12), 0.0, 1.0)
                        d = ti.min(d, (p - pa - ab * h).norm())
                        if t < 1.0:
                            growing = 1.0
        return ti.Vector([d - self.half_w, 1.0, growing * self.tip_speed])


# ---------------------------------------------------------------------------
# DiscSplittingSection — coral budding that fills a circle
# ---------------------------------------------------------------------------

def _bisect_disc(levels):
    """Recursive equal-area bisection of the unit disc: at each node, cut
    through the median of the region along its principal axis (alternating
    when the region is round). Returns, in breadth-first order, the nodes'
    centroids and each internal node's child offset, and the leaves' paths.

    Because the halves have equal area, a node's centroid is the midpoint of
    its children's: the two children sit at +-delta from it.
    """
    n = 400
    xs = (np.arange(n) + 0.5) / n * 2.0 - 1.0
    X, Z = np.meshgrid(xs, xs, indexing="ij")
    m = X * X + Z * Z <= 1.0
    pts = np.column_stack([X[m], Z[m]])
    # level -> list of (points, previous cut axis)
    frontier = [(pts, np.array([0.0, 1.0]))]
    deltas = []                 # per internal node, BFS order: child offset (2,)
    for _ in range(levels):
        nxt = []
        for P, prev in frontier:
            c = P.mean(axis=0)
            Q = P - c
            w, v = np.linalg.eigh(np.cov(Q.T))
            ax = v[:, 1] if w[1] > 1.05 * w[0] else np.array([-prev[1], prev[0]])
            t = Q @ ax
            med = np.median(t)
            A, B = P[t <= med], P[t > med]
            deltas.append(0.5 * (B.mean(axis=0) - A.mean(axis=0)))     # A is at -delta, B at +delta
            nxt += [(A, ax), (B, ax)]
        frontier = nxt
    return np.array(deltas)


@ti.data_oriented
class DiscSplittingSection:
    """Coral budding that fills a circular cross-section.

    `SplittingSection` buds along alternating axes, so its channels sit on a
    grid and fill a rectangle; a round skin round it leaves empty corners.
    This variant lays the ``2**levels`` finished channels out to fill a
    disc: the disc is cut in two equal areas along its principal axis, each
    half again, and so on, and the channels are the final cells' centroids.
    Each split's two children are at +-delta from their parent (a parent is
    the centroid of its children), so the budding follows the bisection:
    one channel pinches and divides into two, then each of those, until
    ``2**levels`` channels, each in an equal-area cell. Every split is
    2-way with the same pointed crotch as `SplittingSection`, so it prints
    axis-up without support. (It can't re-merge: that's an upside-down
    split.)

    The layout has no mirror symmetry to fold, so the field is the exact
    distance to the union of the channels and webs, evaluated for every
    channel: O(2**levels) per sample against `SplittingSection`'s
    O(levels). The level loops, and the channel and web loops, run at run
    time, so it doesn't cost compile time to match.

    Parameters
    ----------
    levels : number of splits (``2**levels`` channels).
    radius : the disc being filled: the channels' cells tile it. (Channel
        centres reach 0.88 of it at 6 levels; the envelope is the outermost
        channel plus ``gap``.)
    start_diameter : the first channel's diameter. Radii follow Murray's
        law as in `SplittingSection`.
    s_start, s_end, overlap : when the splits happen (as `SplittingSection`).
    gap : cold fluid between the outermost channel and the envelope
        (default: the finished radius).
    pointed, web_close : the pointed crotch (as `SplittingSection`). Once a
        web has closed, the bare line it leaves between the two children is
        lifted off the field over the rest of its split window (a
        smoothstep), so the distance never jumps where a web ends.
    """

    exact = True
    safety = 0.9

    def __init__(self, levels=6, radius=26.0, start_diameter=8.0, murray_exponent=3.0, s_start=0.08,
                 s_end=0.85, overlap=0.6, gap=None, pointed=True, web_close=0.75):
        ensure_init()
        K = int(levels)
        if not 1 <= K <= 8:
            raise ValueError("levels must be between 1 and 8")
        if not 0.0 <= s_start < s_end <= 1.0:
            raise ValueError("need 0 <= s_start < s_end <= 1")
        if not 0.0 <= overlap <= 1.0:
            raise ValueError("overlap must be in 0..1")
        self.levels, self.radius = K, float(radius)
        self.murray_exponent = float(murray_exponent)
        self.pointed = 1 if pointed else 0
        self.web_close = float(web_close)
        # Where in its split window a web closes: smoothstep(t) = web_close.
        lo_t, hi_t = 0.0, 1.0
        for _ in range(60):
            mid_t = 0.5 * (lo_t + hi_t)
            lo_t, hi_t = (mid_t, hi_t) if mid_t * mid_t * (3.0 - 2.0 * mid_t) < self.web_close else (lo_t, mid_t)
        self.t_close = 0.5 * (lo_t + hi_t)
        self.r0 = 0.5 * float(start_diameter)
        self.shrink = math.log(2.0) / self.murray_exponent
        self.r_end = self.r0 * 2.0 ** (-K / self.murray_exponent)
        self.gap = float(gap) if gap is not None else self.r_end
        step = (s_end - s_start) / K
        w = step * (1.0 + overlap)
        self.zones = [(s_start + k * step, min(s_start + k * step + w, s_end)) for k in range(K)]
        # Layout: delta per internal node (BFS), scaled to the disc.
        self.deltas = _bisect_disc(K) * self.radius                 # (2**K - 1, 2)
        N = 2 ** K
        # Per leaf j and level k: the displacement its ancestor at level k
        # applies (+-delta of that ancestor, by which side j is on).
        off = np.zeros((N, K, 2))
        for j in range(N):
            for k in range(K):
                node = (1 << k) - 1 + (j >> (K - k))
                side = 1.0 if (j >> (K - k - 1)) & 1 else -1.0
                off[j, k] = side * self.deltas[node]
        self.offsets = off
        # First leaf under each internal node, to find the node's own centre.
        self.node_first = np.array([((i + 1 - (1 << (i + 1).bit_length() - 1)) << (K - ((i + 1).bit_length() - 1)))
                                    for i in range(N - 1)], np.int32)
        self.max_delta = [float(np.linalg.norm(self.deltas[(1 << k) - 1:(1 << (k + 1)) - 1], axis=1).max())
                          for k in range(K)]
        self.max_radius = 0.0                                       # set below, from the table
        # Envelope: tabulated (it has no closed form), linearly interpolated.
        self._env_n = 257
        ss = np.linspace(0.0, 1.0, self._env_n)
        env = np.array([self._envelope_exact(x) for x in ss], np.float32)
        self.max_radius = float(env.max())
        self._off = ti.field(ti.f32, shape=off.shape)
        self._off.from_numpy(off.astype(np.float32))
        self._nodes = ti.Vector.field(3, ti.f32, shape=N - 1)
        self._nodes.from_numpy(np.column_stack([self.node_first, self.deltas]).astype(np.float32))
        self._env = ti.field(ti.f32, shape=self._env_n)
        self._env.from_numpy(env)
        # Per level: split window a, b, and the largest child offset.
        self._lvl = ti.field(ti.f32, shape=(K, 3))
        self._lvl.from_numpy(np.array([[a, b, md] for (a, b), md in zip(self.zones, self.max_delta)], np.float32))

    # ── Python twins ───────────────────────────────────────────────────────

    def progress_py(self, s):
        return [_progress_np(a, b, s, 0) for a, b in self.zones]

    def radius_py(self, s) -> float:
        return self.r0 * math.exp(-self.shrink * sum(float(p[0]) for p in self.progress_py(s)))

    def centers_py(self, s) -> np.ndarray:
        """Every channel centre at s, shape (2**levels, 2)."""
        w = np.array([float(p[0]) for p in self.progress_py(s)])
        return np.einsum("k,jkc->jc", w, self.offsets)

    def _envelope_exact(self, s) -> float:
        return float(np.linalg.norm(self.centers_py(s), axis=1).max()) + self.radius_py(s) * 1.0 + self.gap

    def envelope_py(self, s):
        ss = np.linspace(0.0, 1.0, self._env_n)
        env = np.array([self._envelope_exact(x) for x in ss])
        i = min(int(s * (self._env_n - 1)), self._env_n - 2)
        return float(np.interp(s, ss, env)), float((env[i + 1] - env[i]) * (self._env_n - 1))

    def min_gap_py(self, s=1.0) -> float:
        """Smallest surface-to-surface gap between channels at s."""
        c = self.centers_py(s)
        d = np.linalg.norm(c[:, None] - c[None], axis=-1)
        d = d[d > 1e-6]
        return float(d.min() - 2.0 * self.radius_py(s)) if len(d) else math.inf

    # ── Taichi ─────────────────────────────────────────────────────────────

    @ti.func
    def envelope(self, s: ti.f32) -> ti.math.vec2:
        n = ti.static(self._env_n - 1)
        t = ti.math.clamp(s, 0.0, 1.0) * n
        i = ti.min(ti.cast(t, ti.i32), n - 1)
        a, b = self._env[i], self._env[i + 1]
        return ti.Vector([a + (b - a) * (t - i), (b - a) * n])

    @ti.func
    def eval(self, p: ti.math.vec2, s: ti.f32) -> ti.math.vec3:
        K = self.levels
        wsum, dwsum, gs = 0.0, 0.0, 0.0
        for k in range(K):
            w = _ramp(self._lvl[k, 0], self._lvl[k, 1], s)
            wsum += w.x
            dwsum += ti.abs(w.y)
        r = self.r0 * ti.exp(-self.shrink * wsum)
        gs = r * self.shrink * dwsum
        for k in range(K):
            w = _ramp(self._lvl[k, 0], self._lvl[k, 1], s)
            gs += ti.abs(w.y) * (self._lvl[k, 2] + r / self.web_close)
            gs += ti.abs(self._lift(k, s).y) * (self._lvl[k, 2] + r)
        d = 1e9
        for j in range(2 ** K):
            c = ti.Vector([0.0, 0.0])
            for k in range(K):
                w = _ramp(self._lvl[k, 0], self._lvl[k, 1], s)
                c += w.x * ti.Vector([self._off[j, k, 0], self._off[j, k, 1]])
            d = ti.min(d, (p - c).norm() - r)
        if ti.static(self.pointed):
            for k in range(K):
                wk = _ramp(self._lvl[k, 0], self._lvl[k, 1], s).x
                half = r * (1.0 - wk / self.web_close)
                lift = self._lift(k, s).x
                if wk > 1e-4 and lift < 1.0:
                    for n in range((1 << k) - 1, (2 << k) - 1):
                        nd = self._nodes[n]
                        first = ti.cast(nd.x, ti.i32)
                        c = ti.Vector([0.0, 0.0])
                        for i in range(k):
                            wi = _ramp(self._lvl[i, 0], self._lvl[i, 1], s).x
                            c += wi * ti.Vector([self._off[first, i, 0], self._off[first, i, 1]])
                        dl = ti.Vector([nd.y, nd.z])
                        ln = dl.norm()
                        u = dl / ti.max(ln, 1e-9)
                        q = p - c
                        qr = ti.Vector([q.dot(u), q.dot(ti.Vector([-u.y, u.x]))])
                        wd = 0.0
                        if half > 0.0:
                            wd = _rhombus(qr, ti.Vector([ln * wk, half]))
                        else:
                            # closed: the bare segment, lifted by up to ln + r (then clear of everything)
                            wd = ti.Vector([ti.max(ti.abs(qr.x) - ln * wk, 0.0), qr.y]).norm() + lift * (ln + r)
                        d = ti.min(d, wd)
        return ti.Vector([d, 1.0, gs])

    @ti.func
    def _lift(self, k, s: ti.f32) -> ti.math.vec2:
        """How far level k's closed webs have been lifted off (0..1), and its rate."""
        a, b = self._lvl[k, 0], self._lvl[k, 1]
        sc = a + self.t_close * (b - a)
        return _ramp(sc, b, s)


# ---------------------------------------------------------------------------
# TransitionSection — a round coral core becomes a rectangular one
# ---------------------------------------------------------------------------

def _rrect_np(P, hx, hz, rc):
    q = np.abs(P) - np.array([hx, hz]) + rc
    return np.linalg.norm(np.maximum(q, 0.0), axis=-1) + np.minimum(np.maximum(q[..., 0], q[..., 1]), 0.0) - rc


@ti.func
def _rrect(p: ti.math.vec2, hx: ti.f32, hz: ti.f32, rc: ti.f32) -> ti.f32:
    q = ti.Vector([ti.abs(p.x) - hx + rc, ti.abs(p.y) - hz + rc])
    return ti.Vector([ti.max(q.x, 0.0), ti.max(q.y, 0.0)]).norm() + ti.min(ti.max(q.x, q.y), 0.0) - rc


@ti.data_oriented
class TransitionSection:
    """A round coral core that becomes a rectangular one: the shape of a
    vent adapter. One channel buds into 2**K channels filling a circle
    (a `DiscSplittingSection`); then the channels glide, each in a straight
    line, to the sites of a rectangular layout (a `SplittingSection`'s
    finished channels, or any points), while the housing's envelope morphs
    from a circle to a rounded rectangle.

    * Channels are matched to sites by the assignment that minimises the
      total squared distance moved (Hungarian). For such an optimal
      transport plan, the straight paths never cross, so no two channels
      collide; the example's tests check the gap stays open all the way.
    * The field is the exact distance to the channel circles during the
      move (the budding is the disc section's own field, webs and all).
    * The envelope is the circle's and the rectangle's signed distances,
      blended by the move's progress, and inflated by whatever it takes to
      hold every channel (tabulated); it is `envelope_dist`, a general
      envelope shape, which `EvolvingSection` and `SectionStrip` use in
      place of a radius. (It is untwisted: don't combine it with `twist`.)

    Printing axis-up: the move is lateral and slow (lean is the move
    length over the stretch of axis it takes); the budding is 2-way and
    pointed. Like the disc core, it can't re-merge.

    Parameters
    ----------
    disc : DiscSplittingSection (the round end).
    target : the rectangular layout: a `SplittingSection` (its finished
        centres) or an array of shape (2**K, 2).
    morph_start, morph_end : the stretch of the axis (0..1) over which the
        channels and the envelope move. Default start: when the budding
        ends.
    corner : the rectangle's corner radius.
    gap : cold fluid between the outermost channels and the envelope
        (default: the disc section's).
    full_start : the envelope is the full round duct from the start (a
        vent's inlet), instead of flaring out as the channels bud (the
        coral core's look).
    """

    exact = True
    safety = 0.9

    def __init__(self, disc, target, morph_start=None, morph_end=0.9, corner=6.0, gap=None, full_start=True):
        ensure_init()
        try:
            from scipy.optimize import linear_sum_assignment
        except ImportError as e:
            raise ImportError("TransitionSection needs scipy (to match channels to sites)") from e
        self.disc = disc
        ca = disc.centers_py(1.0)
        tgt = np.asarray(target.centers_py(1.0) if hasattr(target, "centers_py") else target, float)
        if tgt.shape != ca.shape:
            raise ValueError(f"the target layout needs {len(ca)} sites, shape {ca.shape}; got {tgt.shape}")
        cost = ((ca[:, None] - tgt[None]) ** 2).sum(-1)
        _, col = linear_sum_assignment(cost)
        cb = tgt[col]
        self.ca, self.cb = ca, cb
        ends = max(b for _, b in disc.zones)
        self.morph_start = float(ends if morph_start is None else morph_start)
        self.morph_end = float(morph_end)
        if not ends <= self.morph_start < self.morph_end <= 1.0:
            raise ValueError(f"need budding end ({ends:g}) <= morph_start < morph_end <= 1")
        self.r = disc.r_end
        self.gap = float(disc.gap if gap is None else gap)
        self.max_move = float(np.linalg.norm(cb - ca, axis=1).max())
        self.R_disc = float(disc.envelope_py(1.0)[0])
        self.full_start = 1 if full_start else 0
        self.hx = float(np.abs(cb[:, 0]).max() + self.r + self.gap)
        self.hz = float(np.abs(cb[:, 1]).max() + self.r + self.gap)
        self.corner = float(min(corner, self.hx, self.hz))
        # Inflation that holds every channel inside the blended envelope.
        self._n_tab = 257
        ss = np.linspace(0.0, 1.0, self._n_tab)
        delta = np.array([self._inflation(x) for x in ss], np.float32)
        # Linear interpolation between samples could dip under the true
        # inflation by a hair: take the larger of each sample's neighbours.
        delta = np.maximum(delta, np.maximum(np.roll(delta, 1), np.roll(delta, -1)))
        self._delta_np = delta.astype(float)
        self.delta_max = float(delta.max())
        self.max_radius = float(max(disc.max_radius, math.hypot(self.hx, self.hz) + self.delta_max)) + 0.5
        self.radius = self.max_radius
        N = len(ca)
        self.leaf_count = N
        self._ca = ti.Vector.field(2, ti.f32, shape=N)
        self._cb = ti.Vector.field(2, ti.f32, shape=N)
        self._ca.from_numpy(ca.astype(np.float32))
        self._cb.from_numpy(cb.astype(np.float32))
        self._delta = ti.field(ti.f32, shape=self._n_tab)
        self._delta.from_numpy(delta)

    # ── Python twins ───────────────────────────────────────────────────────

    def morph_py(self, s) -> float:
        """Progress of the move (0..1) at s."""
        return float(_ramp_np(self.morph_start, self.morph_end, s)[0])

    def centers_py(self, s) -> np.ndarray:
        if s <= self.morph_start:
            return self.disc.centers_py(s)
        m = self.morph_py(s)
        return (1.0 - m) * self.ca + m * self.cb

    def radius_py(self, s) -> float:
        return self.disc.radius_py(s)

    def min_gap_py(self, s=1.0) -> float:
        c = self.centers_py(s)
        d = np.linalg.norm(c[:, None] - c[None], axis=-1)
        d = d[d > 1e-6]
        return float(d.min() - 2.0 * self.radius_py(s)) if len(d) else math.inf

    def _blend_py(self, P, s):
        m = self.morph_py(s)
        return (1.0 - m) * (np.linalg.norm(P, axis=-1) - self.R_disc) + m * _rrect_np(P, self.hx, self.hz, self.corner)

    def _inflation(self, s) -> float:
        if s <= self.morph_start:
            return 0.0
        c = self.centers_py(s)
        return max(0.0, float((self._blend_py(c, s) + self.radius_py(s) + self.gap).max()))

    def envelope_dist_py(self, P, s):
        """Signed distance-like field of the envelope at points P (n, 2)."""
        P = np.asarray(P, float)
        if s <= self.morph_start:
            return np.linalg.norm(P, axis=-1) - (self.R_disc if self.full_start else self.disc.envelope_py(s)[0])
        delta = np.interp(s, np.linspace(0.0, 1.0, self._n_tab), self._delta_np)
        return self._blend_py(P, s) - delta

    # ── Taichi ─────────────────────────────────────────────────────────────

    @ti.func
    def envelope(self, s: ti.f32) -> ti.math.vec2:
        """A circle holding the envelope (for callers that want a radius)."""
        return ti.Vector([self.max_radius, 0.0])

    @ti.func
    def envelope_dist(self, p: ti.math.vec2, s: ti.f32) -> ti.math.vec2:
        """(d, rate): the envelope's field at p (negative inside) and how
        fast it changes along the axis, per unit s."""
        out = ti.Vector([0.0, 0.0])
        if s <= self.morph_start:
            e = self.disc.envelope(s)
            if ti.static(self.full_start):
                e = ti.Vector([self.R_disc, 0.0])
            out = ti.Vector([p.norm() - e.x, e.y])
        else:
            m = _ramp(self.morph_start, self.morph_end, s)
            n = ti.static(self._n_tab - 1)
            t = ti.math.clamp(s, 0.0, 1.0) * n
            i = ti.min(ti.cast(t, ti.i32), n - 1)
            a, b = self._delta[i], self._delta[i + 1]
            dc = p.norm() - self.R_disc
            dr = _rrect(p, self.hx, self.hz, self.corner)
            out = ti.Vector([(1.0 - m.x) * dc + m.x * dr - (a + (b - a) * (t - i)),
                             ti.abs(dr - dc) * m.y + ti.abs(b - a) * n])
        return out

    @ti.func
    def eval(self, p: ti.math.vec2, s: ti.f32) -> ti.math.vec3:
        out = ti.Vector([0.0, 1.0, 0.0])
        if s <= self.morph_start:
            out = self.disc.eval(p, s)
        else:
            m = _ramp(self.morph_start, self.morph_end, s)
            d = 1e9
            for j in range(self.leaf_count):
                c = self._ca[j] + m.x * (self._cb[j] - self._ca[j])
                d = ti.min(d, (p - c).norm() - self.r)
            out = ti.Vector([d, 1.0, self.max_move * m.y])
        return out


# ---------------------------------------------------------------------------
# ChainSection — budding, then a labyrinth in every bud
# ---------------------------------------------------------------------------

@ti.data_oriented
class ChainSection:
    """Two growth rules in a row: one channel buds into ``arity**levels``
    (a `SplittingSection`), then every bud grows its own maze (a
    `MazeSection`) inside its own cell of the section.

    The splitting field folds the plane into the frame of the nearest
    bud; once the budding is over, the maze is grown in that frame. The
    folds are mirrors on the cell boundaries, so neighbouring mazes are
    mirror images of each other, and, since each maze is kept inside its
    cell with a gap to the boundary, they never touch.

    Both fluids stay connected: the hot side is the budded trunk with a
    thickened tree on each bud (every tree is rooted in its bud's channel),
    and the cold side is the complement of those trees, which are loopless
    and apart. Nothing ever pinches off after the budding.

    Printing axis-up: 2-way splits are pointed (self-supporting) and the
    mazes only grow, so it prints without support. It cannot retract (a
    merge is a split upside down), so it has no symmetric twin; use it
    as a distributor with a mixing or reacting end, not a through-flow
    exchanger.

    Parameters
    ----------
    split : SplittingSection
        The budding, with ``symmetric=False`` and a plain circular motif.
        Its last split sets the cell: ``cell_radius`` is half the closest
        spacing of the finished channels.
    cell, channel_width, branchiness, straightness, grain, seed
        As for `MazeSection`. The maze's hub is the bud's channel.
    maze_start : float
        Where the mazes start to grow (0..1), at or after the budding
        ends. Default: when it ends.
    """

    exact = True

    def __init__(self, split, cell=2.0, channel_width=0.9, branchiness=0.6, straightness=0.0,
                 grain=0.0, seed=1, maze_start=None):
        if split.symmetric:
            raise ValueError("a ChainSection cannot re-merge: use a non-symmetric SplittingSection")
        if split.motif != 0:
            raise ValueError("a ChainSection needs a plain circular SplittingSection (motif='circle')")
        self.split = split
        ends = split.zones[-1][1]
        self.maze_start = float(ends if maze_start is None else maze_start)
        if not ends <= self.maze_start < 1.0:
            raise ValueError(f"maze_start must be in [{ends:g}, 1): the budding is not over before it")
        c = split.centers_py(1.0)
        d = np.linalg.norm(c[:, None] - c[None], axis=-1)
        self.cell_radius = float(0.5 * d[d > 1e-6].min())
        self.maze = MazeSection(radius=self.cell_radius, cell=cell, channel_width=channel_width,
                                hub_diameter=2.0 * split.r_end, branchiness=branchiness,
                                straightness=straightness, grain=grain, seed=seed,
                                s_start=0.0, s_end=1.0, symmetric=False)
        self.safety = split.safety
        # The envelope must hold every maze from the moment it starts to
        # grow, or it would cut the trees in two: leave the outermost buds
        # a whole cell of room (the split's `gap` is raised to that).
        split.gap = max(split.gap, self.cell_radius - split.r_end)
        split.max_radius = float(max(split.envelope_py(x)[0] for x in np.linspace(0.0, 1.0, 201)))
        self.max_radius = self.radius = split.max_radius

    # ── Python twins ───────────────────────────────────────────────────────

    def growth_py(self, s) -> float:
        """Maze growth progress (0..1) at s."""
        return min(max((s - self.maze_start) / (1.0 - self.maze_start), 0.0), 1.0)

    def envelope_py(self, s):
        e, de = self.split.envelope_py(min(s, self.maze_start))
        return e, (de if s < self.maze_start else 0.0)

    # ── Taichi ─────────────────────────────────────────────────────────────

    @ti.func
    def envelope(self, s: ti.f32) -> ti.math.vec2:
        e = self.split.envelope(ti.min(s, self.maze_start))
        return ti.Vector([e.x, e.y if s < self.maze_start else 0.0])

    @ti.func
    def eval(self, p: ti.math.vec2, s: ti.f32) -> ti.math.vec3:
        fo = self.split._fold(p, ti.min(s, self.maze_start))
        out = ti.Vector([0.0, 1.0, 0.0])
        if s <= self.maze_start:
            u = ti.Vector([fo[0], fo[1]])
            dc = u.norm() - fo[4]
            out = ti.Vector([ti.min(dc, fo[2]), 1.0, _with_lift(dc, fo[2], fo[3], fo[4], fo[5])])
        else:
            m = self.maze.eval(ti.Vector([fo[0], fo[1]]), (s - self.maze_start) / (1.0 - self.maze_start))
            out = ti.Vector([m.x, m.y, m.z / (1.0 - self.maze_start)])
        return out


# ---------------------------------------------------------------------------
# FingeringSection — two fluids, fingers on fingers
# ---------------------------------------------------------------------------

@ti.data_oriented
class FingeringSection:
    """An interface between two fluids, twisted into a fractal labyrinth by
    nested vortices (see the module docstring).

    Parameters
    ----------
    radius : float
        Envelope radius: the section is a disc, split by the interface.
    levels : int
        Vortex generations. Generation 0 is one vortex filling the disc;
        each vortex has ``branching`` children inside it, ``scale`` times
        its size.
    branching : int
        Children per vortex.
    swirl : float
        Peak twist of the generation-0 vortex, in turns. Each generation's
        twist is ``decay`` times its parent's, in the opposite sense.
    decay : float
        Twist ratio from one generation to the next.
    scale : float
        Child vortex radius / parent radius (children sit half a parent
        radius from its centre, so ``scale <= 0.45`` keeps them inside it).
    s_start, s_end : float
        The stretch of the axis over which the generations ramp on, coarse
        first. With ``symmetric``, they ramp off again in mirror image over
        ``1 - s_end .. 1 - s_start``.
    symmetric : bool
        Plain interface at both ends (one port per fluid at each end), the
        labyrinth in the middle. Otherwise plain at s = 0 only.
    interface_angle : float
        Direction of the interface's normal at the ends, in radians.
    bake_levels : tuple of float
        The values of F / |∇F| that EvolvingSection bands built on this
        section may use as faces: ±half the wall thickness for a wall
        centred on the interface (the default suits a 0.7 mm wall). Their
        distances are baked (see "Distance bounds" below). Needs scipy.
    bake_res, bake_stations : int
        Resolution of the bake: grid cells across the disc, and stations
        along the axis.

    The defaults suit a 48 mm disc with 0.8 mm walls: the interface grows
    about 6x longer mid-way, and once a wall is carved round it, each fluid
    is still one piece at every station. Twist harder (more ``swirl``,
    ``decay`` nearer 1, more ``branching`` or ``levels``) and the stripes
    get thinner than the wall, which then pinches the fluids into pieces:
    check with the fractal-cores example's ``section_report``.
    """

    def __init__(self, radius=24.0, levels=3, branching=4, swirl=1.0, decay=0.5, scale=0.4,
                 s_start=0.05, s_end=0.45, symmetric=True, interface_angle=0.0,
                 bake_levels=(-0.35, 0.35), bake_res=256, bake_stations=81):
        ensure_init()
        if levels < 1 or branching < 1:
            raise ValueError("levels and branching must be at least 1")
        if not 0.0 < scale <= 0.45:
            raise ValueError("scale must be in (0, 0.45] so each child stays inside its parent")
        if not 0.0 <= s_start < s_end <= 1.0:
            raise ValueError("need 0 <= s_start < s_end <= 1")
        if symmetric and s_end > 0.5:
            raise ValueError("symmetric sections need s_end <= 0.5")
        self.radius = float(radius)
        self.max_radius = self.radius
        self.symmetric = 1 if symmetric else 0
        self.normal = (math.cos(interface_angle), math.sin(interface_angle))

        # Vortex tree: (cx, cz, rho, peak angle in radians, generation).
        step = (s_end - s_start) / levels
        vort = []
        frontier = [(0.0, 0.0, 0.92 * self.radius, 2.0 * math.pi * swirl)]
        for g in range(levels):
            vort += [v + (g,) for v in frontier]
            nxt = []
            for cx, cz, rho, ang in frontier:
                for j in range(branching):
                    phi = 2.0 * math.pi * (j + 0.5 * g) / branching
                    nxt.append((cx + 0.5 * rho * math.cos(phi), cz + 0.5 * rho * math.sin(phi),
                                scale * rho, -decay * ang))
            frontier = nxt
        # Finest first: a point passes through the fine vortices, then the
        # coarse ones. So the coarse vortices deform the interface first and
        # the fine ones add their spirals on top, where they sit in space.
        vort.sort(key=lambda v: -v[4])
        self.vortices = vort
        self.windows = [(s_start + g * step, min(s_start + (g + 1.5) * step, s_end)) for g in range(levels)]
        self.n = len(vort)
        self._vort = ti.Vector.field(4, ti.f32, shape=self.n)
        self._win = ti.Vector.field(2, ti.f32, shape=self.n)
        self._vort.from_numpy(np.array([v[:4] for v in vort], np.float32))
        self._win.from_numpy(np.array([self.windows[v[4]] for v in vort], np.float32))
        self._bake(bake_levels, bake_res, bake_stations)

    # ── Distance bounds ────────────────────────────────────────────────────
    # F here is "how far across the interface this point would be with the
    # twisting undone", so F / |∇F| is only a fair distance right next to
    # a surface. A point 0.1 mm from a tightly folded interface can have
    # |F| = 15 (F / |∇F| then overshoots up to 200x mid-labyrinth), and the
    # estimate can just as well undershoot, so a wall face drawn at
    # F / |∇F| = 0.35 can sit 1.6 mm from the interface. So `exact = False`,
    # and the faces' distances are baked: at stations along the axis, the
    # exact in-section distance (a Euclidean distance transform) to each
    # level set F / |∇F| = c in `bake_levels`, the values EvolvingSection
    # bands may use as faces. Its parts look these up, less the grid's
    # error, and use F / |∇F| only within that error of a face.
    exact = False

    def _bake(self, levels, res, stations):
        try:
            from scipy import ndimage
        except ImportError as e:
            raise ImportError("FingeringSection bakes its distance field with scipy "
                              "(pip install scipy)") from e
        cell = 16                                   # pixels per speed cell
        if res % cell:
            raise ValueError(f"bake_res must be a multiple of {cell}")
        self.bake_levels = tuple(float(c) for c in levels)
        nl, nc = len(self.bake_levels), res // cell
        self._bake_r = 1.02 * self.radius
        self._bake_h = 2.0 * self._bake_r / res
        self._bake_n, self._bake_ns, self._bake_nc = res, stations, nc
        self.bake_cell = cell * self._bake_h
        self.bake_ds = 1.0 / (stations - 1)

        dgf = ti.field(ti.f32, shape=(res, res))
        spf = ti.field(ti.f32, shape=(res, res))
        dist = np.zeros((nl, res, res, stations), np.float32)
        speed = np.zeros((nc, nc, stations), np.float32)
        for k in range(stations):
            self._bake_slice(dgf, spf, k * self.bake_ds)
            dg, sp = dgf.to_numpy(), spf.to_numpy()
            near = np.zeros_like(dg, bool)
            for li, c in enumerate(self.bake_levels):
                pos = dg > c
                dist[li, :, :, k] = np.where(pos, ndimage.distance_transform_edt(pos),
                                             -ndimage.distance_transform_edt(~pos)) * self._bake_h
                near |= np.abs(dist[li, :, :, k]) < 1.5
            # How fast the faces move along the axis (|dF/ds| / |∇F|, mm per
            # unit s), near them, per cell.
            speed[:, :, k] = np.where(near, sp, 0.0).reshape(nc, cell, nc, cell).max(axis=(1, 3))
        self._dist = ti.field(ti.f32, shape=(nl, res, res, stations))
        self._dist.from_numpy(dist)
        # Max over each cell's 3 x 3 x 3 neighbourhood, with a margin for
        # sampling: it holds within `bake_cell` mm and one station of any
        # point in the cell.
        pad = np.pad(speed, 1, mode="edge")
        dil = np.zeros_like(speed)
        for a in range(3):
            for b in range(3):
                for c in range(3):
                    dil = np.maximum(dil, pad[a:a + nc, b:b + nc, c:c + stations])
        self._spd = ti.field(ti.f32, shape=(nc, nc, stations))
        self._spd.from_numpy(1.5 * dil)
        self.face_speed = float(1.5 * speed.max())

    def level_index(self, c: float) -> int:
        """Index of the baked level F / |∇F| = c (for EvolvingSection)."""
        for i, v in enumerate(self.bake_levels):
            if abs(v - c) < 1e-6:
                return i
        raise ValueError(f"band face {c:g} isn't baked: pass bake_levels={tuple(sorted(set(self.bake_levels + (c,))))} "
                         f"to FingeringSection (the band's faces must be baked)")

    @ti.kernel
    def _bake_slice(self, dgf: ti.template(), spf: ti.template(), s: ti.f32):
        for i, j in dgf:
            p = (ti.Vector([i, j]) + 0.5) * self._bake_h - self._bake_r
            f = self.eval(p, s)
            dgf[i, j] = f.x / ti.max(f.y, 1e-6)
            spf[i, j] = f.z / ti.max(f.y, 1e-6)

    @ti.func
    def level_distance(self, p: ti.math.vec2, s: ti.f32, li: ti.template(), dg: ti.f32) -> ti.math.vec3:
        """(lo, hi, v) for the baked level `li`: lo <= d <= hi, d the
        in-section distance from p to that level set at s, signed positive
        where F / |∇F| is above the level; and a bound on how fast
        the level set moves (mm per unit s) within `bake_cell` mm and
        `bake_ds` of (p, s)."""
        out = ti.Vector([0.0, 0.0, 0.0])
        n, ns, nc = ti.static(self._bake_n, self._bake_ns, self._bake_nc)
        if ti.abs(p.x) < self._bake_r and ti.abs(p.y) < self._bake_r:
            g = ti.math.clamp((p + self._bake_r) / self._bake_h - 0.5, 0.0, n - 1.001)
            t = ti.min(ti.math.clamp(s, 0.0, 1.0) * (ns - 1), ns - 1.001)
            i, j, k = ti.cast(g.x, ti.i32), ti.cast(g.y, ti.i32), ti.cast(t, ti.i32)
            fx, fy, fs = g.x - i, g.y - j, t - k
            v = 0.0
            for corner in range(8):     # a runtime loop: unrolled, it costs compile time per call site
                a, b, c = corner & 1, (corner >> 1) & 1, (corner >> 2) & 1
                w = (fx if a else 1.0 - fx) * (fy if b else 1.0 - fy) * (fs if c else 1.0 - fs)
                v += w * self._dist[li, i + a, j + b, k + c]
            ci = ti.math.clamp(ti.cast((p.x + self._bake_r) / self.bake_cell, ti.i32), 0, nc - 1)
            cj = ti.math.clamp(ti.cast((p.y + self._bake_r) / self.bake_cell, ti.i32), 0, nc - 1)
            ck = ti.cast(ti.round(ti.math.clamp(s, 0.0, 1.0) * (ns - 1)), ti.i32)
            speed = self._spd[ci, cj, ck]
            # Slack: a pixel (EDT of pixel-centre signs), half a pixel
            # diagonal (interpolation), half a station of movement.
            err = self._bake_h * 1.71 + 0.5 * speed * self.bake_ds
            out = ti.Vector([v - err, v + err, speed])
        else:
            # Outside the vortices the map is the identity, F / |∇F| - c is
            # the exact distance to the straight part of the level set, and
            # the twisted part is at least |p| - 0.92 R - |c| away: the true
            # distance is between those, on the same side.
            c = ti.static(self.bake_levels[li])
            d = dg - c
            near = ti.min(ti.abs(d), ti.max(p.norm() - 0.92 * self.radius - ti.abs(c), 0.0))
            out = ti.Vector([d, ti.math.sign(d) * near, 0.0])
            if d > 0.0:
                out = ti.Vector([near, d, 0.0])
        return out

    @ti.func
    def envelope(self, s: ti.f32) -> ti.math.vec2:
        return ti.Vector([self.radius, 0.0])

    @ti.func
    def eval(self, p: ti.math.vec2, s: ti.f32) -> ti.math.vec3:
        u = ti.Vector([p.x, p.y])
        J = ti.Matrix([[1.0, 0.0], [0.0, 1.0]])   # d u / d p
        us = ti.Vector([0.0, 0.0])                # d u / d s
        for i in range(self.n):
            v = self._vort[i]
            d = u - ti.Vector([v.x, v.y])
            r2 = d.dot(d)
            rho2 = v.z * v.z
            if r2 < rho2:
                win = self._win[i]
                w = _ramp(win.x, win.y, s)
                if ti.static(self.symmetric):
                    dn = _ramp(win.x, win.y, 1.0 - s)
                    w = ti.Vector([w.x * dn.x, w.y * dn.x - w.x * dn.y])
                if w.x > 0.0 or w.y != 0.0:
                    x = r2 / rho2
                    g = (1.0 - x) * (1.0 - x)
                    g_r_over_r = -4.0 * (1.0 - x) / rho2      # g'(r) / r
                    alpha = v.w * w.x * g
                    ca, sa = ti.cos(alpha), ti.sin(alpha)
                    q = ti.Vector([ca * d.x - sa * d.y, sa * d.x + ca * d.y])
                    dq = ti.Vector([-q.y, q.x])               # d q / d alpha
                    ga = v.w * w.x * g_r_over_r * d           # grad alpha
                    M = ti.Matrix([[ca + dq.x * ga.x, -sa + dq.x * ga.y],
                                   [sa + dq.y * ga.x, ca + dq.y * ga.y]])
                    J = M @ J
                    us = M @ us + dq * (v.w * w.y * g)
                    u = ti.Vector([v.x, v.y]) + q
        n = ti.Vector([self.normal[0], self.normal[1]])
        grad = J.transpose() @ n
        return ti.Vector([u.dot(n), grad.norm(), ti.abs(us.dot(n))])


# ---------------------------------------------------------------------------
# Geometry objects
# ---------------------------------------------------------------------------

def _band(band):
    lo, hi = band
    return (0 if lo is None else 1, float(lo or 0.0), 0 if hi is None else 1, float(hi or 0.0))


class _BandMixin:
    """Conservative distance to the band region ``lo <= F <= hi`` (negative
    inside), shared by EvolvingSection and SectionStrip."""

    # Within the bake's error of a face, where the bake can't say which side
    # of it a point is, the local estimate F / |∇F| is used, halved and
    # capped at _NEAR_CAP mm a step. That's the one place the distance can
    # overshoot, and by at most _NEAR_CAP (a seventh of a 0.7 mm wall).
    _NEAR_SAFETY = 0.5
    _NEAR_CAP = 0.1

    def _setup_band(self, section, band):
        self.has_lo, self.lo, self.has_hi, self.hi = _band(band)
        self.exact = 1 if getattr(section, "exact", True) else 0
        self.safety = float(getattr(section, "safety", 1.0))
        self.lo_i = self.hi_i = 0
        if not self.exact:
            if self.has_lo:
                self.lo_i = section.level_index(self.lo)
            if self.has_hi:
                self.hi_i = section.level_index(self.hi)

    @ti.func
    def _band_distance(self, p: ti.math.vec2, s: ti.f32, inv_len: ti.f32, twist: ti.f32) -> ti.f32:
        # The band's faces are offsets *in the section*: F / |∇xy F| = lo,
        # hi. So a wall is (hi - lo) thick in every cross-section, which,
        # printed axis-up, is the width every layer prints. Where the faces
        # lean along the axis, the distance to them in 3D is the
        # in-section distance over sqrt(1 + lean²).
        f = self.section.eval(p, s)
        rate = f.z + ti.abs(twist) * p.norm() * f.y
        gxy = ti.max(f.y, 1e-6)
        dg = f.x / gxy
        lean_here = rate * inv_len / gxy
        band = -1e9
        if ti.static(self.has_lo):
            band = ti.max(band, self.lo - dg)
        if ti.static(self.has_hi):
            band = ti.max(band, dg - self.hi)
        out = band * self.safety / ti.sqrt(1.0 + lean_here * lean_here)
        if ti.static(not self.exact):
            # Baked in-section bounds on the distance to the band region:
            # max(-d_lo, d_hi) over its faces, as for any intersection.
            lo_b, hi_b, speed = -1e9, -1e9, 0.0
            if ti.static(self.has_lo):
                r = self.section.level_distance(p, s, self.lo_i, dg)
                lo_b, hi_b, speed = ti.max(lo_b, -r.y), ti.max(hi_b, -r.x), ti.max(speed, r.z)
            if ti.static(self.has_hi):
                r = self.section.level_distance(p, s, self.hi_i, dg)
                lo_b, hi_b, speed = ti.max(lo_b, r.x), ti.max(hi_b, r.y), ti.max(speed, r.z)
            # lo_b <= in-section signed distance <= hi_b. Into 3D: the bound
            # on face speed holds within one cell (and one station), so the
            # step is capped there, and divided by the faces' lean.
            cap = ti.min(self.section.bake_cell, self.section.bake_ds / ti.max(inv_len, 1e-9))
            lean = (ti.max(speed, rate / gxy) + ti.abs(twist) * (p.norm() + cap)) * inv_len
            k = 1.0 / ti.sqrt(1.0 + lean * lean)
            if lo_b > 0.0:
                out = ti.min(lo_b, cap) * k
            elif hi_b < 0.0:
                out = -ti.min(-hi_b, cap) * k
            else:
                # Within the bake's error of a face: the local estimate,
                # never beyond what the bake allows, in short steps.
                out = ti.math.clamp(band * self._NEAR_SAFETY, ti.max(lo_b, -self._NEAR_CAP),
                                    ti.min(hi_b, self._NEAR_CAP)) * k
        return out


@ti.data_oriented
class EvolvingSection(_BandMixin, GeometryObject):
    """A solid whose cross-section evolves along its axis (local +Y, from
    y = 0 to y = length; see the module docstring).

    Parameters
    ----------
    section : section generator
        ``SplittingSection``, ``FingeringSection`` or your own.
    length : float
        Axial length.
    band : (lo, hi)
        The solid is where ``lo <= F <= hi``; ``None`` is unbounded.
    envelope : bool or float
        Clip to the generator's envelope (a solid of revolution of radius
        ``R(s)``), or, given a float, to a plain cylinder of that radius
        (e.g. ``section.max_radius``, to leave room round a budding core's
        ends).
    skin : float
        Add a shell this thick just outside the envelope (the housing wall).
    twist : float
        Rotate the section by this many radians over the length (stored as
        ``section_twist``: ``twist`` is the ``GeometryObject`` warp method).

    For a section view, use the scene's slice planes (``scene.slices``):
    a plane across the axis, dragged along it, shows the section evolving.
    """

    direct_sdf = True

    def __init__(self, section, length, band=(None, 0.0), envelope=True, skin=0.0, twist=0.0,
                 center=None, orientation=None, **kwargs):
        super().__init__(**kwargs)
        if length <= 0:
            raise ValueError("length must be positive")
        self.section = section
        self.length = float(length)
        self._setup_band(section, band)
        self.use_envelope = 1 if envelope is not False else 0
        self.fixed_radius = float(envelope) if not isinstance(envelope, bool) else -1.0
        # A section with its own envelope shape (not a circle): see `envelope_dist`.
        self.custom_env = 1 if hasattr(section, "envelope_dist") else 0
        self.skin = float(skin)
        self.section_twist = float(twist)
        self.center = center if center is not None else ti.Vector([0.0, 0.0, 0.0])
        self.orientation = orientation if orientation is not None else ti.Vector([0.0, 0.0, 0.0, 1.0])
        R = max(section.max_radius, self.fixed_radius) + self.skin + 0.5
        self.bounds_min = (-R, -0.5, -R)
        self.bounds_max = (R, self.length + 0.5, R)

    def aabb_hint(self):
        return self.bounds_min, self.bounds_max

    @ti.func
    def band_distance(self, q: ti.math.vec3) -> ti.f32:
        """Conservative distance to the band region, `q` in the local
        frame (ignoring the envelope and the ends)."""
        s = ti.math.clamp(q.y / self.length, 0.0, 1.0)
        p = ti.Vector([q.x, q.z])
        if ti.static(self.section_twist != 0.0):
            a = -self.section_twist * s
            p = ti.Vector([ti.cos(a) * p.x - ti.sin(a) * p.y, ti.sin(a) * p.x + ti.cos(a) * p.y])
        return self._band_distance(p, s, 1.0 / self.length, self.section_twist)

    @ti.func
    def envelope_distance(self, q: ti.math.vec3) -> ti.f32:
        d = 0.0
        if ti.static(self.fixed_radius > 0.0):
            d = ti.Vector([q.x, q.z]).norm() - self.fixed_radius
        elif ti.static(self.custom_env):
            # The section's own shape: (d, rate of d along the axis, per unit s).
            # |∇d| <= 1, so dividing by sqrt(1 + (rate / length)²) is conservative.
            s = ti.math.clamp(q.y / self.length, 0.0, 1.0)
            e = self.section.envelope_dist(ti.Vector([q.x, q.z]), s)
            d = e.x / ti.sqrt(1.0 + (e.y / self.length) ** 2)
        else:
            s = ti.math.clamp(q.y / self.length, 0.0, 1.0)
            e = self.section.envelope(s)
            d = (ti.Vector([q.x, q.z]).norm() - e.x) / ti.sqrt(1.0 + (e.y / self.length) ** 2)
        return d

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        return self.local_sdf(self.to_local(p, self.center, self.orientation))

    @ti.func
    def local_sdf(self, q: ti.math.vec3) -> ti.f32:
        """The solid's distance at `q`, in its local frame (the SDF IR places it)."""
        d = -1e9
        if ti.static(self.has_lo or self.has_hi):
            d = self.band_distance(q)
        if ti.static(self.use_envelope or self.skin > 0.0):
            env = self.envelope_distance(q)
            if ti.static(self.use_envelope):
                d = ti.max(d, env)
            if ti.static(self.skin > 0.0):
                d = ti.min(d, ti.max(env - self.skin, -env))
        return ti.max(d, ti.abs(q.y - 0.5 * self.length) - 0.5 * self.length)


@ti.data_oriented
class SectionStrip(_BandMixin, GeometryObject):
    """A filmstrip: thin slices of a section generator at ``count`` evenly
    spaced stations from ``s_first`` to ``s_last``, laid side by side along
    local X, each a slab ``thickness`` thick lying in the local XZ plane,
    shown at ``scale``. ``band``, ``envelope`` and ``skin`` as for
    ``EvolvingSection``."""

    direct_sdf = True

    def __init__(self, section, count=6, s_first=0.0, s_last=1.0, spacing=None, thickness=1.0,
                 scale=1.0, band=(0.0, 1.0), envelope=True, skin=0.0, center=None, **kwargs):
        super().__init__(**kwargs)
        if count < 2:
            raise ValueError("count must be at least 2")
        self.section = section
        self.count = int(count)
        self.s_first = float(s_first)
        self.ds = (float(s_last) - float(s_first)) / (self.count - 1)
        self.scale = float(scale)
        R = section.max_radius + skin
        self.spacing = float(spacing) if spacing is not None else (2.0 * R + 4.0) * self.scale
        if self.spacing < 2.0 * R * self.scale:
            raise ValueError("spacing is too small: neighbouring slices would overlap")
        self.half_t = 0.5 * float(thickness)
        self._setup_band(section, band)
        self.use_envelope = 1 if envelope else 0
        self.custom_env = 1 if hasattr(section, "envelope_dist") else 0
        self.skin = float(skin)
        self.center = center if center is not None else ti.Vector([0.0, 0.0, 0.0])
        half = 0.5 * (self.count - 1) * self.spacing + R * self.scale + 0.5
        self.bounds_min = (-half, -self.half_t - 0.5, -R * self.scale - 0.5)
        self.bounds_max = (half, self.half_t + 0.5, R * self.scale + 0.5)

    def aabb_hint(self):
        return self.bounds_min, self.bounds_max

    def station(self, i: int) -> float:
        return self.s_first + i * self.ds

    @ti.func
    def _slice(self, q: ti.math.vec3, i: ti.i32) -> ti.f32:
        s = self.s_first + i * self.ds
        x0 = (i - 0.5 * (self.count - 1)) * self.spacing
        p = ti.Vector([q.x - x0, q.z]) / self.scale
        d = -1e9
        if ti.static(self.has_lo or self.has_hi):
            d = self._band_distance(p, s, 0.0, 0.0)
        if ti.static(self.use_envelope or self.skin > 0.0):
            env = p.norm() - self.section.envelope(s).x
            if ti.static(self.custom_env):
                env = self.section.envelope_dist(p, s).x
            if ti.static(self.use_envelope):
                d = ti.max(d, env)
            if ti.static(self.skin > 0.0):
                d = ti.min(d, ti.max(env - self.skin, -env))
        return ti.max(d * self.scale, ti.abs(q.y) - self.half_t)

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        return self.local_sdf(p - self.center)

    @ti.func
    def local_sdf(self, q: ti.math.vec3) -> ti.f32:
        t = q.x / self.spacing + 0.5 * (self.count - 1)
        i = ti.math.clamp(ti.cast(ti.round(t), ti.i32), 0, self.count - 1)
        # The nearest slice, and its neighbour on the point's side.
        j = ti.math.clamp(i + (1 if t > i else -1), 0, self.count - 1)
        return ti.min(self._slice(q, i), self._slice(q, j))
