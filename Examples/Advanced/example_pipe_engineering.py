"""
Printed Distribution Header
===========================
A DN50 PN16 water distribution header for a cooling loop: one DN50 inlet
feeding three DN25 outlets, printed in one piece in 316L. It replaces the
header a pipe shop fabricates for the same job, with the same interfaces:
the same EN 1092-1 flanges in the same places, and feet on the same bolt
pattern. The fabricated header (`FabricatedHeader`, drawn beside it) is a
Sch 40 DN50 run with a welded end cap and three set-on DN25 branches, each
with a weld-neck flange: nine welds.

What printing changes is inside. The fabricated header's branches are
holes cut in the run, so the water turns 90 deg through a sharp-edged hole,
and the cap leaves a dead end past the last branch. In the printed one:

  - each branch leaves the run at 50 deg as a swept lateral and curves up
    to its flange (radius 2 D), and its bore is 32 mm through the junction,
    narrowing gently to the 26.6 mm flange bore, so the water turns slower;
  - the run narrows after each branch to keep the water at the same speed
    (no slowing, no pressure recovery to unbalance the outlets);
  - the last outlet is the run itself turning up through a long-radius
    elbow, so there is no dead end.

Against the fabricated header, at 4.2 L/s: 2.3-3.9x less pressure lost
from the inlet flange to every outlet flange (`compare()`), and no welds
for nine.

Printable by construction (LPBF, standing as it is installed)
-------------------------------------------------------------
  - Horizontal bores have a teardrop crown, so no ceiling overhangs more
    than 45 deg; the crown fades out as the run turns up the elbow. The
    outside of every horizontal tube has a keel (a teardrop pointing down),
    and the keel sits on a web with 45 deg pointed windows, which carries
    the run down to two mounting feet and the plate.
  - The inlet flange stands upright on a 45 deg chin; its bolt holes are
    teardrops. The outlet flanges face up, each on one 45 deg cone round
    its axis in place of the weld-neck hub; the nut seats under them are spot-faced after
    printing.
  - Gasket faces are printed flat with 1 mm of stock and the raised faces
    turned after printing. The gauge port and the foot holes are printed
    under the tap drill and drilled and tapped after printing. Every bore
    is open at a flange, so the powder drains; there are no sealed pockets
    (the foot holes open onto the plate and drain when the part is cut off).

Numbers and assumptions
-----------------------
    water       20 C: nu = 1.004 mm^2/s, rho = 998 kg/m^3; 4.2 L/s in,
                1.4 L/s to each outlet (1.9 m/s in the DN50, 2.5 m/s in
                each DN25 flange bore)
    losses      Darcy friction (Churchill 1977) plus Darby's 3-K fittings
                (Darby 2001), total pressure from the inlet flange face to
                each outlet flange face. Fabricated: Sch 40 bores, a stub-in
                tee through the branch, a stub-in tee straight through for
                each branch passed. Printed: a long-radius tee used as an
                elbow for each branch (pessimistic: the lateral turns
                through a wider, slower bend), a flanged tee straight
                through for each branch passed (pessimistic: more than the
                fabricated stub-in), a long-radius 90 deg elbow for the last
                outlet, and Crane's gradual contraction (TP-410,
                K2 = 0.8 sin(theta/2) (1 - beta^2) / beta^4) for every
                narrowing. Printed bores are taken as round (the crown only
                adds area). Roughness 45 um drawn pipe, 50 um as-printed.
    material    316L both: 7.99 g/cm^3. Printed wall 3 mm: hoop stress
                p r / t = 14 MPa at 16 bar in the 52.5 mm run, 8x under a
                115 MPa allowable (Barlow wants 0.4 mm; 3 mm is for handling
                and the flanges' bolt loads). Mass is reported, not claimed:
                about 12 kg each, most of it flanges.
    flanges     EN 1092-1 Type 11 PN16 (DN50 and DN25 are the same as PN40):
                rounded table values, check the standard before cutting
                metal. Gauge port G1/4 (ISO 228-1). Feet: 2 x M10 each.
    envelope    484 x 287 x 165 mm (length x height x width), standing
                on the inlet flange's chin and the feet: fits a 500 x 365
                x 280 mm build volume.

Run:
    python Examples/Advanced/example_pipe_engineering.py
    python Examples/Advanced/example_pipe_engineering.py --render header.png
    python Examples/Advanced/example_pipe_engineering.py --stl header.stl
"""

import math
import sys

import numpy as np
import taichi as ti

from fluidform.custom_sdf import CustomSDF
from fluidform.primitives import Box
from fluidform.scene_renderer import BuildVolume, Camera, Scene

# ═══════════════════════════════════════════════════════════════════════════
#  Catalogue data (rounded: check the standards before cutting metal)
# ═══════════════════════════════════════════════════════════════════════════

# ASME B36.10 / B36.19 pipe: DN -> (outside diameter, schedule 40 wall), mm.
PIPE_SCH40 = {25: (33.4, 3.38), 50: (60.3, 3.91)}

# EN 1092-1 Type 11 (weld-neck) PN16 flanges: DN -> dict, mm.
#   D  flange OD      K  bolt PCD     n  bolts      L  hole diameter
#   C  flange thickness   d1 raised-face OD   f1 raised-face height
#   N1 hub OD at the flange   H  hub length behind the flange
FLANGES_PN16 = {
    50: dict(D=165.0, K=125.0, n=4, L=18.0, C=18.0, d1=102.0, f1=2.0, N1=74.0, H=27.0, bolt="M16"),
    25: dict(D=115.0, K=85.0, n=4, L=14.0, C=18.0, d1=68.0, f1=2.0, N1=42.0, H=20.0, bolt="M12"),
}

G14_TAP_DRILL = 11.8      # ISO 228-1 G1/4 (minor 11.445): tap drill, mm
M10_TAP_DRILL = 8.5

# ── Process ───────────────────────────────────────────────────────────────────
WALL = 3.0                # mm, printed tube wall (bore offset)
OVERHANG = 45.0           # deg from horizontal: the steepest overhang that prints unsupported
H_MAX = 1.5               # teardrop crown height / radius at full crown (48 deg flanks)
CROWN_MARGIN = 1.06       # crowns 6% taller than the bare 45 deg needs
STOCK = 1.0               # mm, machining stock on the gasket faces
HOLE_STOCK = 1.0          # mm on diameter under a tap drill
FILLET = 8.0              # mm, blend where a branch leaves the run
RIM = 10.0                # mm: an outlet flange's underside leaves its rim this far above the standard
                          # flange back and falls at 45 deg to the axis (11 mm at the rim, 26 under a nut)
ENVELOPE = (500.0, 365.0, 280.0)   # build volume x (length), y (height), z (width)

# ── Fluid and materials ──────────────────────────────────────────────────────
NU = 1.004e-6             # m^2/s, water at 20 C
RHO = 998.0               # kg/m^3
Q_TOTAL = 4.2e-3          # m^3/s
ROUGH_DRAWN = 0.045       # mm
ROUGH_PRINTED = 0.050     # mm
RHO_316 = 7.99            # g/cm^3
ALLOWABLE_MPA = 115.0
P_DESIGN_BAR = 16.0

# Darby 3-K fittings (K1, Ki, Kd); K = K1/Re + Ki (1 + Kd / D_in^0.3)
K_STUB_BRANCH = (1000.0, 0.34, 4.0)  # stub-in (set-on) tee through the branch
K_STUB_RUN = (100.0, 0.0, 0.0)       # stub-in tee straight through
K_RUN_FLANGED = (150.0, 0.05, 4.0)   # flanged / long-radius tee straight through
K_TEE_LR = (800.0, 0.14, 4.0)        # long-radius tee used as an elbow
K_BEND_45 = (500.0, 0.052, 4.0)      # long-radius elbow, 45 deg
K_BEND_90 = (800.0, 0.056, 3.9)      # long-radius elbow (r/D >= 1.5), 90 deg

STAINLESS = dict(color=(0.80, 0.80, 0.82), metallic=1.0, roughness=0.32)
PRINTED = dict(color=(0.62, 0.63, 0.66), metallic=1.0, roughness=0.55)


def _pipe(dn):
    od, t = PIPE_SCH40[dn]
    return 0.5 * od, 0.5 * od - t


def _crown(t):
    """Teardrop weight from a segment's unit direction t: 0 where it climbs at
    OVERHANG or steeper, rising so the crown flanks never overhang more than
    OVERHANG. A round bore tilted by alpha has a ceiling normal cos(alpha) off
    vertical; a crown of height h has cos(phi) cos(alpha), cos(phi) = r / h."""
    cos_a = math.sqrt(max(1.0 - t[1] * t[1], 0.0))
    need = CROWN_MARGIN * cos_a / math.cos(math.radians(OVERHANG))
    return min(max((need - 1.0) / (H_MAX - 1.0), 0.0), 1.0)


CAP_W = min((CROWN_MARGIN * math.sqrt(2.0) - 1.0) / (H_MAX - 1.0), 1.0)   # a joint's crown


# ═══════════════════════════════════════════════════════════════════════════
#  Design: every dimension
# ═══════════════════════════════════════════════════════════════════════════

class HeaderDesign:
    """The layout, in the print frame: y up (the build direction, and up as
    installed), the inlet's finished gasket face on x = 0, the build plate on
    y = 0, everything centred on z = 0."""

    def __init__(self, q_total=Q_TOTAL):
        self.q = q_total
        self.f50, self.f25 = FLANGES_PN16[50], FLANGES_PN16[25]
        self.R50, self.R25 = 0.5 * self.f50["D"], 0.5 * self.f25["D"]
        self.ro50, self.ri50 = _pipe(50)
        self.ro25, self.ri25 = _pipe(25)
        self.n_out = 3
        # Printed outlet flanges are lobed: a disc over the raised face and a boss
        # round each bolt, reaching the standard OD (D/2 = PCD/2 + r_boss).
        self.r_disc = 0.5 * self.f25["d1"] + 4.0
        self.r_boss = self.R25 - 0.5 * self.f25["K"]
        self.H0 = self.R50 + 3.0                   # run axis height: the inlet flange clears the plate
        self.X = [175.0, 300.0, 425.0]             # outlet axes (125 pitch: 10 mm between flanges)
        self.YF = self.H0 + 200.0                  # outlet finished gasket faces
        self.y_top = self.YF + STOCK
        # Printed run: bore radius keeps the speed constant (area in step with the flow).
        self.r_run = [self.ri50, self.ri50 * math.sqrt(2.0 / 3.0), self.ri50 * math.sqrt(1.0 / 3.0)]
        self.r_jct = 16.0                          # branch bore through the junction (32 mm)
        self.beta = math.radians(50.0)             # lateral angle off the run
        self.rb_branch = 2.0 * 2.0 * self.r_jct    # branch bend radius 2 D
        self.rb_end = 60.0                         # the run's elbow into the last outlet (2 D)
        self.y_lead = self.YF - 70.0               # branches vertical from here up
        self.taper = 50.0                          # length of each narrowing
        self.x_end_bend = self.X[2] - self.rb_end  # the run turns up here
        # Branch junctions on the run axis, from the bend geometry.
        self.J = []
        for x in self.X[:2]:
            sy = self.y_lead - self.rb_branch * math.cos(self.beta)
            sx = x - self.rb_branch * (1.0 - math.sin(self.beta))
            t = (sy - self.H0) / math.sin(self.beta)
            self.J.append(sx - t * math.cos(self.beta))
        # Narrowings start once each branch's opening has passed.
        self.taper_x = [self.J[0] + 50.0, self.J[1] + 45.0]
        # Web, feet, gauge port.
        self.web_t = 6.0
        self.web_x0 = self.f50["f1"] + self.f50["C"]
        self.web_x1 = self.x_end_bend + self.rb_end * math.sin(math.radians(45.0))
        self.windows = [145.0 + 45.0 * i for i in range(5)]   # 45 deg pointed windows
        self.win_w, self.win_spring = 30.0, 18.0
        self.feet = [95.0, 380.0]                  # foot centres (x)
        self.foot = (18.0, 17.0, 32.0)             # half-length x, height, half-width z
        self.foot_hole_z = 22.0
        self.foot_hole_r = 0.5 * (M10_TAP_DRILL - HOLE_STOCK)
        self.foot_hole_depth = 10.0
        self.gauge_x = 60.0
        self.gauge_r = 12.0
        self.gauge_top = self.H0 + 48.0
        self.gauge_hole_r = 0.5 * (G14_TAP_DRILL - HOLE_STOCK)

    # -- centrelines: (points, bore radii) per path; path 0 is the run ---------

    def paths(self):
        H0, rr = self.H0, self.r_run
        tx0, tx1, L = self.taper_x[0], self.taper_x[1], self.taper
        run = [((-STOCK - 2.0, H0), rr[0]), ((self.J[0], H0), rr[0]), ((tx0, H0), rr[0]),
               ((tx0 + L, H0), rr[1]), ((self.J[1], H0), rr[1]), ((tx1, H0), rr[1]),
               ((tx1 + L, H0), rr[2]), ((self.x_end_bend, H0), rr[2])]
        for k in range(1, 13):
            a = math.radians(7.5 * k)
            run.append(((self.x_end_bend + self.rb_end * math.sin(a), H0 + self.rb_end * (1.0 - math.cos(a))), rr[2]))
        yv = H0 + self.rb_end
        run += [((self.X[2], yv + 55.0), rr[2]), ((self.X[2], yv + 95.0), self.ri25),
                ((self.X[2], self.y_top + 2.0), self.ri25)]
        out = [run]
        for x, j in zip(self.X[:2], self.J):
            rb, b = self.rb_branch, self.beta
            cx, cy = x - rb, self.y_lead                  # bend centre
            pts = [((j, H0), self.r_jct)]
            for k in range(7):
                a = b + (math.pi / 2.0 - b) * k / 6.0     # tangent direction
                pts.append(((cx + rb * math.sin(a), cy - rb * math.cos(a)), self.r_jct))
            pts += [((x, self.y_lead + 40.0), self.ri25), ((x, self.y_top + 2.0), self.ri25)]
            out.append(pts)
        return out

    def flows(self):
        """Flow (m^3/s) in each segment of each path."""
        q = self.q
        res = []
        for i, pts in enumerate(self.paths()):
            f = []
            for (a, _), (b, _) in zip(pts[:-1], pts[1:]):
                if i > 0:
                    f.append(q / 3.0)
                else:
                    xm = 0.5 * (a[0] + b[0])
                    f.append(q if xm < self.J[0] else (2.0 * q / 3.0 if xm < self.J[1] else q / 3.0))
            res.append(f)
        return res

    def segments(self):
        """(M, 10): a, b (3 each), ra, rb, crown weight, path."""
        segs = []
        for i, pts in enumerate(self.paths()):
            for ((a, ra), (b, rb)) in zip(pts[:-1], pts[1:]):
                t = np.array([b[0] - a[0], b[1] - a[1], 0.0])
                t /= np.linalg.norm(t)
                segs.append([a[0], a[1], 0.0, b[0], b[1], 0.0, ra, rb, _crown(t), float(i)])
        return np.array(segs)

    def caps(self):
        """(C, 6): each interior node: centre (3), radius, crown weight, path.
        A cap's crown is at least the 45 deg crown of a level bore (CAP_W)."""
        segs = self.segments()
        caps = []
        for s0, s1 in zip(segs[:-1], segs[1:]):
            if s0[9] == s1[9]:
                caps.append([s0[3], s0[4], s0[5], s0[7], max(s0[8], s1[8], CAP_W), s0[9]])
        for s in segs:                            # branch roots, inside the run
            if s[9] > 0 and abs(s[1] - self.H0) < 1e-9:
                caps.append([s[0], s[1], s[2], s[6], max(s[8], CAP_W), s[9]])
        return np.array(caps)

    def bounds(self):
        return (-STOCK, 0.0, -self.R50), (self.X[2] + self.R25, self.y_top, self.R50)


# ═══════════════════════════════════════════════════════════════════════════
#  The printed header: NumPy
# ═══════════════════════════════════════════════════════════════════════════

def _hyp(u, v):
    return np.sqrt(u * u + v * v)


def _smin(a, b, k):
    h = np.maximum(k - np.abs(a - b), 0.0) / k
    return np.minimum(a, b) - h * h * k * 0.25


def _tear(u, v, r, w):
    """2D teardrop, crown up (+v): a circle of radius r with tangent flanks
    meeting at height r (1 + w (H_MAX - 1)). u >= 0."""
    hh = r * (1.0 + w * (H_MAX - 1.0))
    c = r / hh
    s = np.sqrt(np.maximum(1.0 - c * c, 0.0))
    e = s * v - c * u
    circle = np.sqrt(u * u + v * v) - r
    apex = np.sqrt(u * u + (v - hh) ** 2)
    flank = s * u + c * v - r
    return np.where(e <= 0.0, circle, np.where(e >= hh * s, apex, flank))


def _box3(q, h):
    d = np.abs(q) - h
    return np.linalg.norm(np.maximum(d, 0.0), axis=-1) + np.minimum(d.max(axis=-1), 0.0)


def tube_fields(P, segs, caps, n_paths=3):
    """Per path, the bore field and the outer field (the bore offset by WALL,
    with a keel under it where the path runs flatter than 45 deg). A segment
    or cap is skipped at points where it can't beat the minimum so far (its
    teardrop lies within H_MAX r of its axis), which leaves the result exact."""
    N = len(P)
    bore = np.full((n_paths, N), 1e9)
    outer = np.full((n_paths, N), 1e9)
    X, Yc, Z = P[:, 0], P[:, 1], P[:, 2]
    for s in segs:
        a, b = s[0:3], s[3:6]
        ra, rb, w, path = s[6], s[7], s[8], int(s[9])
        ba = b - a
        ln = math.sqrt(float(ba @ ba))
        t = ba / ln
        pa0, pa1, pa2 = X - a[0], Yc - a[1], Z - a[2]
        hr = (pa0 * ba[0] + pa1 * ba[1] + pa2 * ba[2]) / (ln * ln)
        h = np.clip(hr, 0.0, 1.0)
        cap = np.sqrt((pa0 - h * ba[0]) ** 2 + (pa1 - h * ba[1]) ** 2 + (pa2 - h * ba[2]) ** 2)
        rm = max(ra, rb)
        m = np.nonzero((cap - rm * H_MAX < bore[path]) | (cap - (rm + WALL) * H_MAX < outer[path]))[0]
        if len(m) == 0:
            continue
        hr, h = hr[m], h[m]
        v = np.stack([pa0[m], pa1[m], pa2[m]], 1) - hr[:, None] * ba
        up = np.array([0.0, 1.0, 0.0]) - t[1] * t
        ul = np.linalg.norm(up)
        if ul < 1e-4:
            up, w = np.array([1.0, 0.0, 0.0]), 0.0
        else:
            up = up / ul
        qv = v[:, 0] * up[0] + v[:, 1] * up[1] + v[:, 2] * up[2]
        qu = np.linalg.norm(v - qv[:, None] * up, axis=1)
        r = ra + h * (rb - ra)
        ex = (np.abs(hr - 0.5) - 0.5) * ln
        d2 = _tear(qu, qv, r, w)
        tb = np.minimum(np.maximum(d2, ex), 0.0) + _hyp(np.maximum(d2, 0.0), np.maximum(ex, 0.0))
        dk = _tear(qu, -qv, r + WALL, w)
        tk = np.minimum(np.maximum(dk, ex), 0.0) + _hyp(np.maximum(dk, 0.0), np.maximum(ex, 0.0))
        bore[path, m] = np.minimum(bore[path, m], tb)
        outer[path, m] = np.minimum(outer[path, m], np.minimum(tb - WALL, tk))
    for c in caps:
        r, w, path = c[3], c[4], int(c[5])
        d = P - c[0:3]
        dist = np.sqrt((d * d).sum(1))
        m = np.nonzero((dist - r * H_MAX < bore[path]) | (dist - (r + WALL) * H_MAX < outer[path]))[0]
        d = d[m]
        rho = _hyp(d[:, 0], d[:, 2])
        cb = _tear(rho, d[:, 1], r, w)
        bore[path, m] = np.minimum(bore[path, m], cb)
        outer[path, m] = np.minimum(outer[path, m], np.minimum(cb - WALL, _tear(rho, -d[:, 1], r + WALL, w)))
    return bore, outer


def header_parts(P, g, segs, caps):
    """The printed header's pieces, each a field over P (N, 3): a dict of
    'solid' (everything unioned), 'bore', 'holes' (all machined or bolt
    holes), and the field itself, 'part'."""
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    bore_p, outer_p = tube_fields(P, segs, caps)
    bore = bore_p.min(axis=0)
    tubes = _smin(_smin(outer_p[0], outer_p[1], FILLET), outer_p[2], FILLET)

    # Gauge port boss, on top of the run.
    rho = _hyp(x - g.gauge_x, z)
    boss = np.maximum(rho - g.gauge_r, np.maximum(y - g.gauge_top, g.H0 - y))
    tubes = _smin(tubes, boss, 4.0)
    holes = np.maximum(rho - g.gauge_hole_r, g.H0 - y)

    # Inlet flange: an upright disc on a 45 deg chin, the hub keeled.
    f = g.f50
    Y, az = y - g.H0, np.abs(z)
    xm, xh = 0.5 * (f["f1"] + f["C"] - STOCK), 0.5 * (f["f1"] + f["C"] + STOCK)
    disc = np.maximum(_tear(az, -Y, g.R50, 1.0), np.abs(x - xm) - xh)
    a = x - (f["f1"] + f["C"])
    r0 = g.r_run[0] + WALL
    tp = (0.5 * f["N1"] - r0) / f["H"]
    r_hub = 0.5 * f["N1"] - tp * np.clip(a, 0.0, f["H"])
    hub = np.maximum(_tear(az, -Y, r_hub, 1.0) / math.sqrt(1.0 + tp * tp), np.abs(a - 0.5 * f["H"]) - 0.5 * f["H"] - 0.5)
    inlet = _smin(disc, hub, 4.0)
    kh = 0.5 * f["K"] * math.sqrt(0.5)
    u = np.abs(az - kh)
    bolt = np.minimum(_tear(u, Y - kh, 0.5 * f["L"], 1.0), _tear(u, Y + kh, 0.5 * f["L"], 1.0))
    holes = np.minimum(holes, np.maximum(bolt, np.abs(x - xm) - xh - 1.0))

    # Outlet flanges: facing up, each on a 45 deg cone.
    f = g.f25
    y_db = g.YF - f["f1"] - f["C"]
    kh = 0.5 * f["K"] * math.sqrt(0.5)
    outlets = np.full(len(P), 1e9)
    for xo in g.X:
        ax = np.abs(x - xo)
        d2 = np.minimum(_hyp(x - xo, z) - g.r_disc, _hyp(ax - kh, az - kh) - g.r_boss)   # lobed outline
        # One 45 deg cone round the outlet axis under the whole flange: a cone per lobe would
        # bottom out under each bolt hole, a ring with nothing beneath it.
        outlets = np.minimum(outlets, np.maximum(d2, (_hyp(x - xo, z) - g.R25 + y_db + RIM - y) * math.sqrt(0.5)))
        hole = _hyp(ax - kh, az - kh) - 0.5 * f["L"]
        holes = np.minimum(holes, np.maximum(hole, y_db - 25.0 - y))

    # Web with pointed windows, and the feet.
    xc = np.minimum(x, g.web_x1)
    dx = np.maximum(xc - g.x_end_bend, 0.0)
    yc = g.H0 + g.rb_end - np.sqrt(np.maximum(g.rb_end ** 2 - dx * dx, 0.0))
    web = np.maximum(np.maximum(az - 0.5 * g.web_t, -y),
                     np.maximum(np.maximum(g.web_x0 - x, x - g.web_x1), (y - yc) * math.sqrt(0.5)))
    win = np.full(len(P), 1e9)
    for c in g.windows:
        ax = np.abs(x - c)
        win = np.minimum(win, np.maximum(ax - 0.5 * g.win_w, (y - g.win_spring - 0.5 * g.win_w + ax) * math.sqrt(0.5)))
    web = np.maximum(web, -win)
    fl, fh, fw = g.foot
    for xf in g.feet:
        q = np.stack([x - xf, y - 0.5 * fh, z], axis=1)
        web = _smin(web, _box3(q, np.array([fl, 0.5 * fh, fw])), 5.0)
        rho = _hyp(x - xf, az - g.foot_hole_z)
        holes = np.minimum(holes, np.maximum(rho - g.foot_hole_r,
                                             (rho + y - g.foot_hole_depth - g.foot_hole_r) * math.sqrt(0.5)))

    solid = np.minimum(np.minimum(_smin(tubes, web, 3.0), inlet), outlets)
    part = np.maximum(np.maximum(solid, -bore), -holes)
    part = np.maximum(part, np.maximum(-y, np.maximum(-STOCK - x, y - g.y_top)))
    return {"solid": solid, "bore": bore, "holes": holes, "part": part, "bore_paths": bore_p}


# ═══════════════════════════════════════════════════════════════════════════
#  The printed header: WGSL (the same formula)
# ═══════════════════════════════════════════════════════════════════════════

def _f(v):
    return repr(float(v))


def _header_wgsl(g, n_seg, n_cap):
    f50, f25 = g.f50, g.f25
    c = dict(WALL=WALL, HM=H_MAX - 1.0, FIL=FILLET, STOCK=STOCK, H0=g.H0, R50=g.R50, R25=g.R25,
             YTOP=g.y_top, GX=g.gauge_x, GR=g.gauge_r, GTOP=g.gauge_top, GHR=g.gauge_hole_r,
             IXM=0.5 * (f50["f1"] + f50["C"] - STOCK), IXH=0.5 * (f50["f1"] + f50["C"] + STOCK),
             IA0=f50["f1"] + f50["C"], N1=0.5 * f50["N1"], HH=f50["H"],
             TP=(0.5 * f50["N1"] - (g.r_run[0] + WALL)) / f50["H"],
             IKH=0.5 * f50["K"] * math.sqrt(0.5), IL=0.5 * f50["L"],
             YDB=g.YF - f25["f1"] - f25["C"], RIM=RIM, RDISC=g.r_disc, RBOSS=g.r_boss, ROUT=g.R25, OKH=0.5 * f25["K"] * math.sqrt(0.5), OL=0.5 * f25["L"],
             WEBT=0.5 * g.web_t, WX0=g.web_x0, WX1=g.web_x1, XEB=g.x_end_bend, RBE=g.rb_end,
             WINW=0.5 * g.win_w, WINS=g.win_spring, FL=g.foot[0], FH=0.5 * g.foot[1], FW=g.foot[2],
             FHZ=g.foot_hole_z, FHR=g.foot_hole_r, FHD=g.foot_hole_depth)
    consts = "".join(f"const PFX_{k}: f32 = {_f(v)};\n" for k, v in c.items())
    outlets = "".join(f"""
    {{
        let ax = abs(p.x - {_f(xo)});
        let d2 = min(length(vec2<f32>(p.x - {_f(xo)}, p.z)) - PFX_RDISC, length(vec2<f32>(ax - PFX_OKH, az - PFX_OKH)) - PFX_RBOSS);
        outlets = min(outlets, max(d2, (length(vec2<f32>(p.x - {_f(xo)}, p.z)) - PFX_ROUT + PFX_YDB + PFX_RIM - p.y) * 0.70710678));
        let hole = length(vec2<f32>(ax - PFX_OKH, az - PFX_OKH)) - PFX_OL;
        holes = min(holes, max(hole, PFX_YDB - 25.0 - p.y));
    }}""" for xo in g.X)
    windows = "".join(f"""
    {{
        let ax = abs(p.x - {_f(cw)});
        win = min(win, max(ax - PFX_WINW, (p.y - PFX_WINS - PFX_WINW + ax) * 0.70710678));
    }}""" for cw in g.windows)
    feet = "".join(f"""
    {{
        web = PFX_smin(web, PFX_box3(vec3<f32>(p.x - {_f(xf)}, p.y - PFX_FH, p.z), vec3<f32>(PFX_FL, PFX_FH, PFX_FW)), 5.0);
        let rho = length(vec2<f32>(p.x - {_f(xf)}, az - PFX_FHZ));
        holes = min(holes, max(rho - PFX_FHR, (rho + p.y - PFX_FHD - PFX_FHR) * 0.70710678));
    }}""" for xf in g.feet)
    helpers = consts + """
fn PFX_smin(a: f32, b: f32, kk: f32) -> f32 {
    let h = max(kk - abs(a - b), 0.0) / kk;
    return min(a, b) - h * h * kk * 0.25;
}
fn PFX_tear(u: f32, v: f32, r: f32, w: f32) -> f32 {
    let hh = r * (1.0 + w * PFX_HM);
    let c = r / hh;
    let s = sqrt(max(1.0 - c * c, 0.0));
    let e = s * v - c * u;
    if (e <= 0.0) { return sqrt(u * u + v * v) - r; }
    if (e >= hh * s) { return sqrt(u * u + (v - hh) * (v - hh)); }
    return s * u + c * v - r;
}
fn PFX_box3(q: vec3<f32>, h: vec3<f32>) -> f32 {
    let d = abs(q) - h;
    return length(max(d, vec3<f32>(0.0))) + min(max(d.x, max(d.y, d.z)), 0.0);
}
"""
    body = f"""
    var bore = array<f32, 3>(1e9, 1e9, 1e9);
    var outer = array<f32, 3>(1e9, 1e9, 1e9);
    for (var i = 0u; i < {n_seg}u; i++) {{
        let o = i * 10u;
        let a = vec3<f32>(k[o], k[o + 1u], k[o + 2u]);
        let ba = vec3<f32>(k[o + 3u], k[o + 4u], k[o + 5u]) - a;
        let ra = k[o + 6u]; let rb = k[o + 7u];
        var w = k[o + 8u];
        let pi = u32(k[o + 9u]);
        let ln = sqrt(dot(ba, ba));
        let t = ba / ln;
        let pa = p - a;
        let hr = dot(pa, ba) / (ln * ln);
        let h = clamp(hr, 0.0, 1.0);
        let v = pa - hr * ba;
        var up = vec3<f32>(0.0, 1.0, 0.0) - t.y * t;
        let ul = length(up);
        if (ul < 1e-4) {{ up = vec3<f32>(1.0, 0.0, 0.0); w = 0.0; }} else {{ up = up / ul; }}
        let qv = dot(v, up);
        let qu = length(v - qv * up);
        let r = ra + h * (rb - ra);
        let ex = (abs(hr - 0.5) - 0.5) * ln;
        let d2 = PFX_tear(qu, qv, r, w);
        let tb = min(max(d2, ex), 0.0) + length(vec2<f32>(max(d2, 0.0), max(ex, 0.0)));
        let dk = PFX_tear(qu, -qv, r + PFX_WALL, w);
        let tk = min(max(dk, ex), 0.0) + length(vec2<f32>(max(dk, 0.0), max(ex, 0.0)));
        bore[pi] = min(bore[pi], tb);
        outer[pi] = min(outer[pi], min(tb - PFX_WALL, tk));
    }}
    for (var i = 0u; i < {n_cap}u; i++) {{
        let o = {10 * n_seg}u + i * 6u;
        let d = p - vec3<f32>(k[o], k[o + 1u], k[o + 2u]);
        let rho = length(d.xz);
        let r = k[o + 3u]; let w = k[o + 4u];
        let pi = u32(k[o + 5u]);
        let cb = PFX_tear(rho, d.y, r, w);
        bore[pi] = min(bore[pi], cb);
        outer[pi] = min(outer[pi], min(cb - PFX_WALL, PFX_tear(rho, -d.y, r + PFX_WALL, w)));
    }}
    let bo = min(bore[0], min(bore[1], bore[2]));
    var tubes = PFX_smin(PFX_smin(outer[0], outer[1], PFX_FIL), outer[2], PFX_FIL);
    let az = abs(p.z);

    var rho = length(vec2<f32>(p.x - PFX_GX, p.z));
    let boss = max(rho - PFX_GR, max(p.y - PFX_GTOP, PFX_H0 - p.y));
    tubes = PFX_smin(tubes, boss, 4.0);
    var holes = max(rho - PFX_GHR, PFX_H0 - p.y);

    let Y = p.y - PFX_H0;
    let disc = max(PFX_tear(az, -Y, PFX_R50, 1.0), abs(p.x - PFX_IXM) - PFX_IXH);
    let a = p.x - PFX_IA0;
    let r_hub = PFX_N1 - PFX_TP * clamp(a, 0.0, PFX_HH);
    let hub = max(PFX_tear(az, -Y, r_hub, 1.0) / sqrt(1.0 + PFX_TP * PFX_TP), abs(a - 0.5 * PFX_HH) - 0.5 * PFX_HH - 0.5);
    let inlet = PFX_smin(disc, hub, 4.0);
    let u = abs(az - PFX_IKH);
    let bolt = min(PFX_tear(u, Y - PFX_IKH, PFX_IL, 1.0), PFX_tear(u, Y + PFX_IKH, PFX_IL, 1.0));
    holes = min(holes, max(bolt, abs(p.x - PFX_IXM) - PFX_IXH - 1.0));

    var outlets = 1e9;{outlets}

    let xc = min(p.x, PFX_WX1);
    let dx = max(xc - PFX_XEB, 0.0);
    let yc = PFX_H0 + PFX_RBE - sqrt(max(PFX_RBE * PFX_RBE - dx * dx, 0.0));
    var web = max(max(az - PFX_WEBT, -p.y), max(max(PFX_WX0 - p.x, p.x - PFX_WX1), (p.y - yc) * 0.70710678));
    var win = 1e9;{windows}
    web = max(web, -win);{feet}

    let solid = min(min(PFX_smin(tubes, web, 3.0), inlet), outlets);
    var part = max(max(solid, -bo), -holes);
    return max(part, max(-p.y, max(-PFX_STOCK - p.x, p.y - PFX_YTOP)));
"""
    return helpers, body


class PrintedHeader(CustomSDF):
    """The printed DN50 header, one CustomSDF (WGSL and NumPy the same formula)."""

    LIPSCHITZ = 1.1             # measured about 1.0 (Tests/test_pipe_engineering.py, S8)

    def __init__(self, design=None, **kw):
        kw.setdefault("name", "Printed header")
        kw.setdefault("info", {"role": "DN50 PN16 header, 3 x DN25, printed 316L"})
        for k, v in PRINTED.items():
            kw.setdefault(k, v)
        super().__init__(**kw)
        self.g = design or HeaderDesign()
        self.segs, self.caps = self.g.segments(), self.g.caps()
        self.HELPERS, self.WGSL = _header_wgsl(self.g, len(self.segs), len(self.caps))

    def sdf_params(self):
        return tuple(np.concatenate([self.segs.ravel(), self.caps.ravel()]).tolist())

    def sdf_numpy(self, p, k):
        return self.parts(p)["part"]

    def parts(self, P):
        return header_parts(np.asarray(P, float), self.g, self.segs, self.caps)

    def sdf_bounds(self):
        return self.g.bounds()


# ═══════════════════════════════════════════════════════════════════════════
#  The fabricated header it replaces
# ═══════════════════════════════════════════════════════════════════════════

def _run(a, u, v, a0, a1, r):
    return np.maximum(_hyp(u, v) - r, np.abs(a - 0.5 * (a0 + a1)) - 0.5 * (a1 - a0))


def _wn_flange(a, u, v, f, r_pipe):
    """Weld-neck flange without its bore; a from the gasket face toward the
    pipe, (u, v) the section; bolt holes at 45 deg off the centrelines."""
    r = _hyp(u, v)
    face = np.maximum(r - 0.5 * f["d1"], np.abs(a - 0.5 * f["f1"]) - 0.5 * f["f1"])
    disc = np.maximum(r - 0.5 * f["D"], np.abs(a - (f["f1"] + 0.5 * f["C"])) - 0.5 * f["C"])
    a_hub = a - (f["f1"] + f["C"])
    taper = (0.5 * f["N1"] - r_pipe) / f["H"]
    r_hub = 0.5 * f["N1"] - taper * np.clip(a_hub, 0.0, f["H"])
    hub = np.maximum((r - r_hub) / math.sqrt(1.0 + taper * taper), np.abs(a_hub - 0.5 * f["H"]) - 0.5 * f["H"] - 0.5)
    body = _smin(np.minimum(face, disc), hub, 4.0)
    kh = 0.5 * f["K"] * math.sqrt(0.5)
    return np.maximum(body, -(_hyp(np.abs(u) - kh, np.abs(v) - kh) - 0.5 * f["L"]))


class FabricatedHeader(CustomSDF):
    """The conventional header with the same interfaces: Sch 40 DN50 run, a
    2:1 welded cap, three set-on Sch 40 DN25 branches with weld-neck flanges,
    welded pipe shoes on the same feet. Nine welds; outside fillets only (the
    bores are cut after the union, as a set-on branch is)."""

    LIPSCHITZ = 1.1

    def __init__(self, design=None, **kw):
        kw.setdefault("name", "Fabricated header")
        kw.setdefault("info", {"role": "Sch 40 DN50 run, set-on DN25 branches, 9 welds"})
        for k, v in STAINLESS.items():
            kw.setdefault(k, v)
        super().__init__(**kw)
        g = self.g = design or HeaderDesign()
        self.x_cap = g.X[2] + 40.0               # run ends, cap welded on
        self.cap_depth = 38.0                    # ASME B16.9 DN50 cap length (rounded)
        self.HELPERS, self.WGSL = self._wgsl()

    def sdf_params(self):
        return ()

    def sdf_bounds(self):
        g = self.g
        return (0.0, 0.0, -g.R50), (max(self.x_cap + self.cap_depth, g.X[2] + g.R25), g.YF, g.R50)

    def sdf_numpy(self, P, k=()):
        g = self.g
        P = np.asarray(P, float)
        x, y, z = P[:, 0], P[:, 1], P[:, 2]
        Y = y - g.H0
        f50, f25 = g.f50, g.f25
        l50 = f50["f1"] + f50["C"] + f50["H"]
        outer = _run(x, Y, z, l50 - 1.0, self.x_cap, g.ro50)
        bore = _run(x, Y, z, -1.0, self.x_cap, g.ri50)
        cx = np.maximum(x - self.x_cap, 0.0)
        outer = np.minimum(outer, np.maximum(_hyp(_hyp(Y, z), cx * g.ro50 / self.cap_depth) - g.ro50, self.x_cap - 1.0 - x))
        ci = self.cap_depth - (g.ro50 - g.ri50)
        bore = np.minimum(bore, np.maximum(_hyp(_hyp(Y, z), cx * g.ri50 / ci) - g.ri50, self.x_cap - 1.0 - x))
        l25 = f25["f1"] + f25["C"] + f25["H"]
        for xo in g.X:
            outer = _smin(outer, _run(y, x - xo, z, g.H0, g.YF - l25 + 1.0, g.ro25), 5.0)
            bore = np.minimum(bore, _run(y, x - xo, z, g.H0, g.YF + 1.0, g.ri25))
            outer = np.minimum(outer, _wn_flange(g.YF - y, x - xo, z, f25, g.ro25))
        outer = np.minimum(outer, _wn_flange(x, Y, z, f50, g.ro50))
        fl, fh, fw = g.foot
        for xf in g.feet:            # pipe shoe: web plate and base, under the run
            web = np.maximum(_box3(np.stack([x - xf, y - 0.5 * g.H0, z], 1), np.array([4.0, 0.5 * g.H0, 0.5 * g.ro50 + 8.0])),
                             g.ro50 - 1.0 - _hyp(Y, z))
            base = _box3(np.stack([x - xf, y - 5.0, z], 1), np.array([fl, 5.0, fw]))
            outer = np.minimum(outer, np.minimum(web, base))
        return np.maximum(outer, -bore)

    def _wgsl(self):
        g = self.g
        f50, f25 = g.f50, g.f25
        consts = dict(H0=g.H0, YF=g.YF, XCAP=self.x_cap, CAPD=self.cap_depth, RO50=g.ro50, RI50=g.ri50,
                      RO25=g.ro25, RI25=g.ri25, L50=f50["f1"] + f50["C"] + f50["H"],
                      L25=f25["f1"] + f25["C"] + f25["H"], FL=g.foot[0], FW=g.foot[2])
        h = "".join(f"const PFX_{k}: f32 = {_f(v)};\n" for k, v in consts.items())
        h += """
fn PFX_smin(a: f32, b: f32, kk: f32) -> f32 {
    let h = max(kk - abs(a - b), 0.0) / kk;
    return min(a, b) - h * h * kk * 0.25;
}
fn PFX_run(a: f32, u: f32, v: f32, a0: f32, a1: f32, r: f32) -> f32 {
    return max(length(vec2<f32>(u, v)) - r, abs(a - 0.5 * (a0 + a1)) - 0.5 * (a1 - a0));
}
fn PFX_box3(q: vec3<f32>, h: vec3<f32>) -> f32 {
    let d = abs(q) - h;
    return length(max(d, vec3<f32>(0.0))) + min(max(d.x, max(d.y, d.z)), 0.0);
}
"""
        for dn, f in ((50, f50), (25, f25)):
            rp = g.ro50 if dn == 50 else g.ro25
            tp = (0.5 * f["N1"] - rp) / f["H"]
            h += f"""
fn PFX_fl{dn}(a: f32, u: f32, v: f32) -> f32 {{
    let r = length(vec2<f32>(u, v));
    let face = max(r - {_f(0.5 * f["d1"])}, abs(a - {_f(0.5 * f["f1"])}) - {_f(0.5 * f["f1"])});
    let disc = max(r - {_f(0.5 * f["D"])}, abs(a - {_f(f["f1"] + 0.5 * f["C"])}) - {_f(0.5 * f["C"])});
    let a_hub = a - {_f(f["f1"] + f["C"])};
    let r_hub = {_f(0.5 * f["N1"])} - {_f(tp)} * clamp(a_hub, 0.0, {_f(f["H"])});
    let hub = max((r - r_hub) / {_f(math.sqrt(1.0 + tp * tp))}, abs(a_hub - {_f(0.5 * f["H"])}) - {_f(0.5 * f["H"] + 0.5)});
    let body = PFX_smin(min(face, disc), hub, 4.0);
    let kh = {_f(0.5 * f["K"] * math.sqrt(0.5))};
    return max(body, -(length(vec2<f32>(abs(u) - kh, abs(v) - kh)) - {_f(0.5 * f["L"])}));
}}
"""
        branches = "".join(f"""
    outer = PFX_smin(outer, PFX_run(p.y, p.x - {_f(xo)}, p.z, PFX_H0, PFX_YF - PFX_L25 + 1.0, PFX_RO25), 5.0);
    bore = min(bore, PFX_run(p.y, p.x - {_f(xo)}, p.z, PFX_H0, PFX_YF + 1.0, PFX_RI25));
    outer = min(outer, PFX_fl25(PFX_YF - p.y, p.x - {_f(xo)}, p.z));""" for xo in g.X)
        shoes = "".join(f"""
    {{
        let web = max(PFX_box3(vec3<f32>(p.x - {_f(xf)}, p.y - 0.5 * PFX_H0, p.z), vec3<f32>(4.0, 0.5 * PFX_H0, 0.5 * PFX_RO50 + 8.0)),
                      PFX_RO50 - 1.0 - length(vec2<f32>(Y, p.z)));
        let base = PFX_box3(vec3<f32>(p.x - {_f(xf)}, p.y - 5.0, p.z), vec3<f32>(PFX_FL, 5.0, PFX_FW));
        outer = min(outer, min(web, base));
    }}""" for xf in g.feet)
        ci = self.cap_depth - (g.ro50 - g.ri50)
        body = f"""
    let Y = p.y - PFX_H0;
    var outer = PFX_run(p.x, Y, p.z, PFX_L50 - 1.0, PFX_XCAP, PFX_RO50);
    var bore = PFX_run(p.x, Y, p.z, -1.0, PFX_XCAP, PFX_RI50);
    let cx = max(p.x - PFX_XCAP, 0.0);
    let ryz = length(vec2<f32>(Y, p.z));
    outer = min(outer, max(length(vec2<f32>(ryz, cx * {_f(g.ro50 / self.cap_depth)})) - PFX_RO50, PFX_XCAP - 1.0 - p.x));
    bore = min(bore, max(length(vec2<f32>(ryz, cx * {_f(g.ri50 / ci)})) - PFX_RI50, PFX_XCAP - 1.0 - p.x));{branches}
    outer = min(outer, PFX_fl50(p.x, Y, p.z));{shoes}
    return max(outer, -bore);
"""
        return h, body


# ═══════════════════════════════════════════════════════════════════════════
#  Hydraulics: the reduced-order model
# ═══════════════════════════════════════════════════════════════════════════

def _churchill(re, rel):
    """Darcy friction factor, all regimes (Churchill 1977)."""
    a = (2.457 * math.log(1.0 / ((7.0 / re) ** 0.9 + 0.27 * rel))) ** 16
    b = (37530.0 / re) ** 16
    return 8.0 * ((8.0 / re) ** 12 + 1.0 / (a + b) ** 1.5) ** (1.0 / 12.0)


def _v_re(q, d_mm):
    v = q / (math.pi * (d_mm * 1e-3) ** 2 / 4.0)
    return v, v * d_mm * 1e-3 / NU


def pipe_loss(q, d_mm, l_mm, rough_mm):
    v, re = _v_re(q, d_mm)
    return _churchill(re, rough_mm / d_mm) * (l_mm / d_mm) * 0.5 * RHO * v * v


def fitting_loss(K, q, d_mm):
    """Darby 3-K: K = K1/Re + Ki (1 + Kd / D^0.3), D in inches, on the velocity in d_mm."""
    v, re = _v_re(q, d_mm)
    K1, Ki, Kd = K
    return (K1 / re + Ki * (1.0 + Kd / (d_mm / 25.4) ** 0.3)) * 0.5 * RHO * v * v


def contraction_loss(q, d1_mm, d2_mm, l_mm):
    """Crane TP-410 gradual contraction (theta <= 45 deg), on the small bore's velocity."""
    beta = d2_mm / d1_mm
    theta = 2.0 * math.atan(0.5 * (d1_mm - d2_mm) / l_mm)
    v, _ = _v_re(q, d2_mm)
    return 0.8 * math.sin(0.5 * theta) * (1.0 - beta * beta) / beta ** 4 * 0.5 * RHO * v * v


def fabricated_losses(g):
    """Pressure lost (Pa) from the inlet face to each outlet face of the
    fabricated header, and its welds."""
    q, d50, d25 = g.q, 2.0 * g.ri50, 2.0 * g.ri25
    out = []
    for i, xo in enumerate(g.X):
        dp, x0 = 0.0, 0.0
        for j in range(i + 1):
            qh = q * (g.n_out - j) / g.n_out
            dp += pipe_loss(qh, d50, g.X[j] - x0, ROUGH_DRAWN)
            if j < i:
                dp += fitting_loss(K_STUB_RUN, qh, d50)
            x0 = g.X[j]
        dp += fitting_loss(K_STUB_BRANCH, q / g.n_out, d25)
        dp += pipe_loss(q / g.n_out, d25, g.YF - g.H0, ROUGH_DRAWN)
        out.append(dp)
    return out


def printed_losses(g):
    """Pressure lost (Pa) from the inlet face to each outlet face of the
    printed header: friction along every centreline segment at its own bore
    and flow, plus the fittings listed in the module doc."""
    paths, flows = g.paths(), g.flows()

    def friction(pts, fl, upto=None):
        dp = 0.0
        for ((a, ra), (b, rb)), qq in zip(zip(pts[:-1], pts[1:]), fl):
            if upto is not None and a[0] >= upto - 1e-9 and pts is paths[0]:
                break
            a0 = max(a[0], 0.0) if pts is paths[0] else a[0]
            L = math.hypot(b[0] - a0, b[1] - a[1])
            dp += pipe_loss(qq, ra + rb, L, ROUGH_PRINTED)
        return dp

    run, q = paths[0], g.q
    d_run = [2.0 * r for r in g.r_run]
    out = []
    for i in range(g.n_out):
        if i < g.n_out - 1:
            dp = friction(run, flows[0], upto=g.J[i])
            for j in range(i):                    # branches passed, and the narrowing after each
                dp += fitting_loss(K_RUN_FLANGED, q * (g.n_out - j) / g.n_out, d_run[j])
                dp += contraction_loss(q * (g.n_out - j - 1) / g.n_out, d_run[j], d_run[j + 1], g.taper)
            dp += fitting_loss(K_TEE_LR, q / g.n_out, 2.0 * g.r_jct)
            dp += friction(paths[i + 1], flows[i + 1])
            dp += contraction_loss(q / g.n_out, 2.0 * g.r_jct, 2.0 * g.ri25, 40.0)
        else:
            dp = friction(run, flows[0])
            for j in range(g.n_out - 1):
                dp += fitting_loss(K_RUN_FLANGED, q * (g.n_out - j) / g.n_out, d_run[j])
                dp += contraction_loss(q * (g.n_out - j - 1) / g.n_out, d_run[j], d_run[j + 1], g.taper)
            dp += fitting_loss(K_BEND_90, q / g.n_out, d_run[-1])
            dp += contraction_loss(q / g.n_out, d_run[-1], 2.0 * g.ri25, 40.0)
        out.append(dp)
    return out


def volume_cm3(obj, samples=400_000, seed=0, backend="numpy"):
    lo, hi = map(np.asarray, obj.sdf_bounds())
    P = lo + np.random.default_rng(seed).random((samples, 3)) * (hi - lo)
    d = np.concatenate([np.asarray(obj.evaluate(P[i:i + 1_000_000], backend=backend), float)
                        for i in range(0, samples, 1_000_000)])
    return float((d < 0).mean() * np.prod(hi - lo) / 1000.0)


def compare(printed=None, fabricated=None, samples=400_000, backend="numpy"):
    """The report: losses per outlet and their ratios, masses, welds."""
    printed = printed or PrintedHeader()
    g = printed.g
    fabricated = fabricated or FabricatedHeader(g)
    lp, lf = printed_losses(g), fabricated_losses(g)
    mp = volume_cm3(printed, samples, backend=backend) * RHO_316
    mf = volume_cm3(fabricated, samples, backend=backend) * RHO_316
    return {"loss_printed_kpa": [v / 1e3 for v in lp], "loss_fabricated_kpa": [v / 1e3 for v in lf],
            "loss_ratio": [a / b for a, b in zip(lf, lp)], "mass_printed_kg": mp / 1e3,
            "mass_fabricated_kg": mf / 1e3, "welds": (0, 2 * g.n_out + 3)}


def wall_checks(g):
    p = P_DESIGN_BAR * 0.1
    lines = []
    for name, d, t in (("printed run", 2.0 * g.r_run[0], WALL), ("Sch 40 DN50", 2.0 * g.ro50, g.ro50 - g.ri50),
                       ("Sch 40 DN25", 2.0 * g.ro25, g.ro25 - g.ri25)):
        t_req = p * d / (2.0 * ALLOWABLE_MPA)
        lines.append(f"    {name:12s} wall {t:4.2f} mm, Barlow at {P_DESIGN_BAR:g} bar needs {t_req:4.2f} mm ({t / t_req:4.1f}x)")
    return lines


def print_report(cmp=None):
    cmp = cmp or compare()
    g = HeaderDesign()
    print(f"  Printed DN50 header, {g.n_out} x DN25, at {g.q * 1e3:.1f} L/s of water:")
    print("  Pressure lost, inlet face to outlet face (kPa), fabricated -> printed:")
    for i, (a, b, r) in enumerate(zip(cmp["loss_fabricated_kpa"], cmp["loss_printed_kpa"], cmp["loss_ratio"])):
        print(f"    outlet {i + 1}: {a:5.2f} -> {b:5.2f}  ({r:.1f}x less)")
    print(f"  Mass (316L): fabricated {cmp['mass_fabricated_kg']:.2f} kg, printed {cmp['mass_printed_kg']:.2f} kg; "
          f"welds {cmp['welds'][1]} -> {cmp['welds'][0]}")
    for line in wall_checks(g):
        print(line)


# ═══════════════════════════════════════════════════════════════════════════
#  Scene, render, export
# ═══════════════════════════════════════════════════════════════════════════

BASELINE_OFFSET = 600.0          # the fabricated header stands this far along x


def build_scene(headless=False, res=(1280, 720), show_controls=True, section=True, baseline=True, report=True):
    """The printed header and (baseline=True) the fabricated one beside it,
    both cut at z = 0 (section=True) to show their bores."""
    printed = PrintedHeader()
    g = printed.g
    objects = [printed]
    span = g.X[2] + g.R25
    if baseline:
        objects.append(FabricatedHeader(g, center=(BASELINE_OFFSET, 0.0, 0.0)))
        span = BASELINE_OFFSET + g.X[2] + g.R25
    if section:
        # Cut away the half facing the camera (z > 0) so the bores show. A cut in the
        # geometry, not a slice plane: the headless path tracer draws it too.
        big = 2.0 * span
        for o in objects:
            o.subtraction(Box(center=ti.Vector([0.5 * span, 0.5 * g.y_top, 0.5 * big]),
                              bounds=ti.Vector([big, big, 0.5 * big])), k=0)
    if report:
        print_report()
    bv = BuildVolume(center=[0.5 * span, 0.5 * g.y_top + 5.0, 0.0], size=[span + 60.0, g.y_top + 10.0, 2.0 * g.R50 + 60.0],
                     shape="box", self_supporting_angle_deg=OVERHANG)
    camera = Camera(pos=(0.5 * span, 0.55 * span, 0.82 * span), target=(0.5 * span, 0.25 * g.y_top, 0.0))
    scene = Scene(name="Printed Distribution Header", res=res, camera=camera, build_volume=bv, theme="Classic",
                  show_controls=show_controls, objects=objects, headless=headless, rt_enabled=False)
    return scene


def render(path, samples=96, res=(1600, 800)):
    scene = build_scene(headless=True, res=res, show_controls=False)
    scene.save_image(path, samples=samples)
    return path


def export_stl(path, step=0.6, backend=None):
    """Mesh the printed header (marching cubes at `step` mm) and write an STL."""
    import trimesh
    from skimage import measure
    m = PrintedHeader()
    lo, hi = map(np.asarray, m.sdf_bounds())
    lo, hi = lo - 2 * step, hi + 2 * step
    shape = np.ceil((hi - lo) / step).astype(int) + 1
    axes = [lo[a] + step * np.arange(shape[a]) for a in range(3)]
    P = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    if backend is None:
        try:
            from fluidform.ir import wgsl_run
            backend = "wgsl" if wgsl_run.available() else "numpy"
        except Exception:
            backend = "numpy"
    d = np.concatenate([np.asarray(m.evaluate(P[i:i + 2_000_000], backend=backend), np.float32)
                        for i in range(0, len(P), 2_000_000)]).reshape(shape)
    verts, faces, _, _ = measure.marching_cubes(d, 0.0, spacing=(step,) * 3)
    mesh = trimesh.Trimesh(verts + lo, faces[:, ::-1])
    mesh.export(path)
    return mesh


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--render" in args:
        print("wrote", render(args[args.index("--render") + 1]))
    elif "--stl" in args:
        print_report()
        mesh = export_stl(args[args.index("--stl") + 1])
        print(f"  wrote {len(mesh.faces):,} triangles")
    else:
        build_scene().start()
