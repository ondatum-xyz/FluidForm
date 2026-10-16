"""
Advanced: Pipe Engineering
==========================
Five pieces of pipework an engineer would recognise, sized from (abridged)
standard tables and laid out in one row with their axes on the z = 0 plane.
A slice plane at z = 0 removes the front half of the row, so every bore,
wall, weld fillet and reinforcement pad is shown in section.

  Manifold      DN50 header with three DN25 branch tees, a long-radius
                elbow turning down to a floor flange, and a flange on the
                open end. Branches are joined with a weld fillet on the
                outside only: the bores are subtracted after the union, so
                every joint keeps a clean, full-bore opening.
  Flanged spool DN50 pipe between two PN16 weld-neck flanges (EN 1092-1
                Type 11 dimensions): raised face, tapered hub, four bolt
                holes on the 125 mm PCD, straddling the centrelines as is
                standard practice.
  Coil in shell A copper DN15 helical coil inside a stainless DN150 shell,
                with the coil's inlet and outlet stubs passing out through
                the shell wall and two shell-side ports on the far side.
  Duct          A Ø100 round duct rising off a floor ring, a 90° bend, and
                a round-to-rectangular transition (160 × 60) ending in a
                bolted rectangular flange frame. The transition blends the
                round and rectangular cross-section distances along the run.
  Vessel nozzle A DN250 horizontal vessel with 2:1 ellipsoidal heads on
                two saddles, and a DN50 nozzle with a curved reinforcement
                pad (with its telltale hole) and a PN16 flange.

Engineering checks are printed at startup: the pressure design wall for
each pipe (Barlow, t = P·D / (2·S·E)) against its schedule wall, and a
simplified area-replacement check for the nozzle (required d·t_r against
the excess shell, nozzle and pad areas). They use the `pressure_bar` and
`allowable_mpa` arguments and are illustrations, not code calculations:
no corrosion allowance, mill tolerance, weld areas or temperature derating.

Every part is a `direct_sdf` GeometryObject subclass (as in
example_mechanical_assembly.py): plain-float dimensions folded into the
kernel, `ti.static` picking each part's branch, no grid bakes.

Driving parameters (build_scene keyword arguments)
--------------------------------------------------
  pressure_bar   design pressure for the checks, bar    default 16
  allowable_mpa  allowable stress for the checks, MPa   default 115
  section        cut the row at z = 0 with slice 0      default True

Run:
    python Examples/Advanced/example_pipe_engineering.py

Turn the section off in the Slicing tab (slice 0, State: Off) to see the
parts whole.

Startup: about 4 s on a cold kernel cache, under 1 s once cached; about
20 ms a frame at 1280x720 in Direct mode.
"""

import math

import taichi as ti

from fluidform.geometry_object import GeometryObject
from fluidform.scene_renderer import BuildVolume, Camera, Scene


# ═══════════════════════════════════════════════════════════════════════════
#  Catalogue data
# ═══════════════════════════════════════════════════════════════════════════

# ASME B36.10 / B36.19 pipe: DN -> (outside diameter, schedule 40 wall), mm.
PIPE_SCH40 = {15: (21.3, 2.77), 25: (33.4, 3.38), 50: (60.3, 3.91),
              150: (168.3, 7.11), 250: (273.0, 9.27)}

# EN 1092-1 Type 11 (weld-neck) PN16 flanges, abridged: DN -> dict, mm.
#   D  flange OD      K  bolt PCD     n  bolts      L  hole diameter
#   C  flange thickness   d1 raised-face OD   f1 raised-face height
#   N1 hub OD at the flange   H  hub length behind the flange
FLANGES_PN16 = {
    50: dict(D=165.0, K=125.0, n=4, L=18.0, C=18.0, d1=102.0, f1=2.0, N1=74.0, H=27.0, bolt="M16"),
}

# Materials, as GeometryObject keyword arguments.
STAINLESS = dict(color=(0.78, 0.78, 0.80), metallic=1.0, roughness=0.25)
CARBON_STEEL = dict(color=(0.32, 0.32, 0.34), metallic=0.8, roughness=0.55)
COPPER = dict(color=(0.86, 0.50, 0.32), metallic=1.0, roughness=0.3)
GALVANISED = dict(color=(0.70, 0.72, 0.74), metallic=1.0, roughness=0.5)
PRIMER = dict(color=(0.45, 0.18, 0.12), metallic=0.0, roughness=0.75)   # red-oxide saddles


def _pipe(dn):
    od, t = PIPE_SCH40[dn]
    return 0.5 * od, 0.5 * od - t


# ═══════════════════════════════════════════════════════════════════════════
#  SDF building blocks
# ═══════════════════════════════════════════════════════════════════════════

@ti.func
def _smin(a: ti.f32, b: ti.f32, k: ti.f32) -> ti.f32:
    """Polynomial smooth minimum: a weld fillet of size ~k at the junction."""
    h = ti.max(k - ti.abs(a - b), 0.0) / k
    return ti.min(a, b) - h * h * k * 0.25


@ti.func
def _box2(x: ti.f32, y: ti.f32, hx: ti.f32, hy: ti.f32) -> ti.f32:
    dx = ti.abs(x) - hx
    dy = ti.abs(y) - hy
    return ti.sqrt(ti.max(dx, 0.0) ** 2 + ti.max(dy, 0.0) ** 2) + ti.min(ti.max(dx, dy), 0.0)


@ti.func
def _rbox2(x: ti.f32, y: ti.f32, hx: ti.f32, hy: ti.f32, r: ti.f32) -> ti.f32:
    """Rounded rectangle, half-sizes hx, hy, corner radius r."""
    return _box2(x, y, hx - r, hy - r) - r


@ti.func
def _run(a: ti.f32, u: ti.f32, v: ti.f32, a0: ti.f32, a1: ti.f32, r: ti.f32) -> ti.f32:
    """Straight solid cylinder of radius r along the local axis a, from a0 to
    a1; (u, v) are the cross-section coordinates."""
    return ti.max(ti.sqrt(u * u + v * v) - r, ti.abs(a - 0.5 * (a0 + a1)) - 0.5 * (a1 - a0))


@ti.func
def _bend(x: ti.f32, y: ti.f32, z: ti.f32, rb: ti.f32, r: ti.f32) -> ti.f32:
    """Quarter torus: a 90° bend of centreline radius rb and tube radius r,
    in the local quadrant x >= 0, y >= 0 of its own frame (bend centre at the
    origin, bend plane z = 0)."""
    ring = ti.sqrt((ti.sqrt(x * x + y * y) - rb) ** 2 + z * z) - r
    return ti.max(ring, ti.max(-x, -y))


@ti.func
def _flange(a: ti.f32, u: ti.f32, v: ti.f32, D: ti.f32, K: ti.f32, L: ti.f32, C: ti.f32,
            d1: ti.f32, f1: ti.f32, N1: ti.f32, H: ti.f32, r_pipe: ti.f32) -> ti.f32:
    """Four-bolt weld-neck flange, without its bore. a is the axial distance
    from the gasket face, increasing toward the pipe; (u, v) the
    cross-section. Bolt holes sit at 45° off the u/v centrelines."""
    r = ti.sqrt(u * u + v * v)
    face = ti.max(r - 0.5 * d1, ti.abs(a - 0.5 * f1) - 0.5 * f1)
    disc = ti.max(r - 0.5 * D, ti.abs(a - (f1 + 0.5 * C)) - 0.5 * C)
    # Hub: a cone from N1 at the back of the disc to the pipe OD over H.
    a_hub = a - (f1 + C)
    taper = (0.5 * N1 - r_pipe) / H
    r_hub = 0.5 * N1 - taper * ti.min(ti.max(a_hub, 0.0), H)
    hub = ti.max((r - r_hub) / ti.sqrt(1.0 + taper * taper), ti.abs(a_hub - 0.5 * H) - 0.5 * H - 0.5)
    body = _smin(ti.min(face, disc), hub, 4.0)
    # Fold into one quadrant: the four holes sit at (±k, ±k).
    k = 0.5 * K * 0.70710678
    hole = ti.sqrt((ti.abs(u) - k) ** 2 + (ti.abs(v) - k) ** 2) - 0.5 * L
    return ti.max(body, -hole)


@ti.func
def _ellipsoid(x: ti.f32, y: ti.f32, z: ti.f32, a: ti.f32, b: ti.f32, c: ti.f32) -> ti.f32:
    """Approximate ellipsoid distance (good near the surface, which is all a
    vessel head needs)."""
    k0 = ti.sqrt((x / a) ** 2 + (y / b) ** 2 + (z / c) ** 2)
    k1 = ti.sqrt((x / (a * a)) ** 2 + (y / (b * b)) ** 2 + (z / (c * c)) ** 2)
    return k0 * (k0 - 1.0) / ti.max(k1, 1e-6)


# Part selectors.
_MANIFOLD, _SPOOL, _SHELL, _COIL, _DUCT, _VESSEL, _SADDLES = range(7)


# ═══════════════════════════════════════════════════════════════════════════
#  Design: every dimension, from the tables above
# ═══════════════════════════════════════════════════════════════════════════

class _Design:
    def __init__(self, pressure_bar=16.0, allowable_mpa=115.0):
        self.P = pressure_bar * 0.1       # MPa
        self.S = allowable_mpa
        f = FLANGES_PN16[50]
        self.fl = (f["D"], f["K"], f["L"], f["C"], f["d1"], f["f1"], f["N1"], f["H"])
        self.fl_D = f["D"]
        self.fl_len = f["f1"] + f["C"] + f["H"]     # face to weld bevel
        self.r50, self.ri50 = _pipe(50)
        self.r25, self.ri25 = _pipe(25)
        self.r15, self.ri15 = _pipe(15)
        self.r150, self.ri150 = _pipe(150)
        self.r250, self.ri250 = _pipe(250)
        gap = 70.0

        # --- Manifold (local frame: header along x at height mh) ---------
        self.m_h = 0.5 * f["D"] + 30.0                 # header axis height
        self.m_x0 = 0.0                                # open-end flange face
        self.m_x1 = 330.0                              # start of the elbow
        self.m_rb = 1.5 * 2.0 * self.r50               # long-radius: 1.5 D
        self.m_drop_x = self.m_x1 + self.m_rb          # drop leg axis x
        self.m_branches = [80.0, 165.0, 250.0]         # DN25 tee positions
        self.m_branch_top = self.m_h + 110.0
        self.m_fillet = 6.0
        m_w = self.m_drop_x + 0.5 * f["D"]
        self.m_ox = 0.0

        # --- Spool (local frame: centred at x = 0) ----------------------
        self.s_len = 300.0                             # face to face
        self.s_h = 0.5 * f["D"]                        # sits on its flanges
        self.s_ox = m_w + gap + 0.5 * self.s_len

        # --- Coil in shell (local frame: shell axis at x = 0) -----------
        self.c_top = 300.0                             # shell top plate
        self.c_plate = 10.0                            # end-plate thickness
        self.c_rc = 55.0                               # coil centreline radius
        self.c_pitch = 32.0
        self.c_turns = 6
        self.c_y0 = 54.0                               # coil start height
        self.c_y1 = self.c_y0 + self.c_turns * self.c_pitch
        self.c_stub = self.r150 + 45.0                 # stub / port reach
        self.c_ports = (self.c_y0 + 10.0, self.c_y1 - 10.0)   # shell-side ports (-x)
        self.c_ox = self.s_ox + 0.5 * self.s_len + gap + self.c_stub

        # --- Duct (local frame: riser axis at x = 0) --------------------
        self.d_a = 50.0                                # round duct radius
        self.d_wall = 2.0
        self.d_riser = 100.0                           # riser top / bend start
        self.d_rb = 100.0                              # bend centreline radius
        self.d_y = self.d_riser + self.d_rb            # horizontal run axis
        self.d_x0 = self.d_rb                          # transition start
        self.d_len = 220.0
        self.d_x1 = self.d_x0 + self.d_len             # transition end / flange
        self.d_hw, self.d_hh, self.d_rr = 80.0, 30.0, 10.0   # rect half-sizes, corner r
        self.d_frame = (100.0, 50.0, 8.0)              # flange frame half-w, half-h, thickness
        self.d_ring = (70.0, 6.0)                      # floor ring radius, thickness
        self.d_ox = self.c_ox + self.c_stub + gap + self.d_ring[0]

        # --- Vessel (local frame: centred at x = 0) ---------------------
        self.v_len = 360.0                             # tangent to tangent
        self.v_hi = 0.5 * self.ri250                   # 2:1 head inner depth
        self.v_t = self.r250 - self.ri250
        self.v_axis = self.r250 + 45.0                 # axis height on the saddles
        self.v_saddle_x = 0.3 * self.v_len
        self.v_saddle = (6.0, 0.4 * 2.0 * self.r250, 10.0)   # web half-thick, half-width, base t
        self.n_r, self.n_ri = self.r50, self.r50 - 5.54  # nozzle neck: DN50 schedule 80
        self.n_face = self.v_axis + self.r250 + 110.0  # nozzle flange face height
        self.pad_r = 2.0 * self.n_r                    # pad OD = 2 x nozzle OD
        self.pad_t = self.v_t
        v_w = 0.5 * self.v_len + self.v_hi + self.v_t
        self.v_ox = self.d_ox + self.d_x1 + gap + v_w

        self.width = self.v_ox + v_w

    # --- engineering checks (printed, not used by the geometry) ---------

    def checks(self):
        P, S = self.P, self.S
        lines = []
        for dn in (15, 25, 50, 150, 250):
            od, t = PIPE_SCH40[dn]
            t_req = P * od / (2.0 * S)
            lines.append(f"  DN{dn:<3} Ø{od:5.1f} sch40 wall {t:4.2f} mm, pressure design "
                         f"{t_req:4.2f} mm  ({t / t_req:4.1f}x)")
        # Area replacement for the nozzle, simplified (E = 1, no CA, no
        # weld areas, nozzle limit 2.5 t either side).
        d = 2.0 * self.n_ri
        t, tn = self.v_t, self.n_r - self.n_ri
        tr = P * self.ri250 / (S - 0.6 * P)
        trn = P * self.n_ri / (S - 0.6 * P)
        a_req = d * tr
        a1 = d * (t - tr)
        a2 = 2.0 * 2.5 * t * (tn - trn)
        a5 = (2.0 * self.pad_r - 2.0 * self.n_r) * self.pad_t
        ok = "ok" if a1 + a2 + a5 >= a_req else "SHORT"
        lines.append(f"  Nozzle: required {a_req:6.0f} mm², available shell {a1:.0f} + "
                     f"nozzle {a2:.0f} + pad {a5:.0f} = {a1 + a2 + a5:.0f} mm²  [{ok}]")
        return lines


# ═══════════════════════════════════════════════════════════════════════════
#  Parts
# ═══════════════════════════════════════════════════════════════════════════

@ti.data_oriented
class PipePart(GeometryObject):
    """One piece of pipework, selected by `part`. Every dimension is a
    Python float folded into the kernel; `ti.static` picks the part's branch,
    so each instance compiles only its own geometry."""

    direct_sdf = True

    def __init__(self, part, design, bounds, **kwargs):
        super().__init__(**kwargs)
        g = design
        self.part = part
        self.center = ti.Vector([0.0, 0.0, 0.0])
        self.bounds_min, self.bounds_max = bounds
        self.ox = {_MANIFOLD: g.m_ox, _SPOOL: g.s_ox, _SHELL: g.c_ox, _COIL: g.c_ox,
                   _DUCT: g.d_ox, _VESSEL: g.v_ox, _SADDLES: g.v_ox}[part]
        self.fl = g.fl
        self.fl_D, self.fl_len = g.fl_D, g.fl_len
        self.r50, self.ri50 = g.r50, g.ri50
        self.r25, self.ri25 = g.r25, g.ri25
        self.r15, self.ri15 = g.r15, g.ri15
        self.r150, self.ri150 = g.r150, g.ri150
        self.r250, self.ri250 = g.r250, g.ri250
        # Manifold
        self.m_h, self.m_x0, self.m_x1, self.m_rb = g.m_h, g.m_x0, g.m_x1, g.m_rb
        self.m_drop_x, self.m_branches, self.m_branch_top = g.m_drop_x, g.m_branches, g.m_branch_top
        self.m_fillet = g.m_fillet
        # Spool
        self.s_half, self.s_h = 0.5 * g.s_len, g.s_h
        # Coil / shell
        self.c_top, self.c_plate, self.c_rc, self.c_pitch = g.c_top, g.c_plate, g.c_rc, g.c_pitch
        self.c_turns, self.c_y0, self.c_y1 = g.c_turns, g.c_y0, g.c_y1
        self.c_stub, self.c_ports = g.c_stub, g.c_ports
        self.c_ends = [g.c_y0, g.c_y1]
        self.c_turns_f = float(g.c_turns)
        self.c_cos = 1.0 / math.sqrt(1.0 + (g.c_pitch / (2.0 * math.pi * g.c_rc)) ** 2)
        # Duct
        self.d_a, self.d_wall, self.d_riser, self.d_rb = g.d_a, g.d_wall, g.d_riser, g.d_rb
        self.d_y, self.d_x0, self.d_len, self.d_x1 = g.d_y, g.d_x0, g.d_len, g.d_x1
        self.d_hw, self.d_hh, self.d_rr = g.d_hw, g.d_hh, g.d_rr
        self.d_frame, self.d_ring = g.d_frame, g.d_ring
        # Vessel
        self.v_len, self.v_hi, self.v_t, self.v_axis = g.v_len, g.v_hi, g.v_t, g.v_axis
        self.v_saddle_x, self.v_saddle = g.v_saddle_x, g.v_saddle
        self.n_r, self.n_ri, self.n_face = g.n_r, g.n_ri, g.n_face
        self.pad_r, self.pad_t = g.pad_r, g.pad_t

    @ti.func
    def _fl(self, a: ti.f32, u: ti.f32, v: ti.f32, r_pipe: ti.f32) -> ti.f32:
        fl = self.fl
        return _flange(a, u, v, fl[0], fl[1], fl[2], fl[3], fl[4], fl[5], fl[6], fl[7], r_pipe)

    # --- manifold --------------------------------------------------------

    @ti.func
    def _manifold(self, p: ti.math.vec3) -> ti.f32:
        x, y, z = p.x, p.y - self.m_h, p.z
        ro, ri = self.r50, self.ri50
        # Header: from behind the end flange's weld bevel to the elbow.
        outer = _run(x, y, z, self.m_x0 + self.fl_len - 1.0, self.m_x1, ro)
        bore = _run(x, y, z, self.m_x0 - 1.0, self.m_x1 + 0.5, ri)
        # Elbow: bend centre below the header end, turning down.
        bx, by = y + self.m_rb, x - self.m_x1      # local: +x' up the start leg, +y' along the run
        outer = ti.min(outer, _bend(bx, by, z, self.m_rb, ro))
        bore = ti.min(bore, _bend(bx, by, z, self.m_rb, ri))
        # Drop leg from the elbow down to the floor flange.
        dx = x - self.m_drop_x
        y_abs = p.y
        outer = ti.min(outer, _run(y_abs, dx, z, self.fl_len - 1.0, self.m_h - self.m_rb, ro))
        bore = ti.min(bore, _run(y_abs, dx, z, -1.0, self.m_h - self.m_rb + 0.5, ri))
        # Branch tees: welded on with an outside fillet only.
        for i in ti.static(range(len(self.m_branches))):
            bxi = x - self.m_branches[i]
            outer = _smin(outer, _run(p.y, bxi, z, self.m_h, self.m_branch_top, self.r25), self.m_fillet)
            bore = ti.min(bore, _run(p.y, bxi, z, self.m_h, self.m_branch_top + 1.0, self.ri25))
        # Flanges: on the open end (axis x) and the drop's floor end (axis y).
        outer = ti.min(outer, self._fl(x - self.m_x0, y, z, ro))
        outer = ti.min(outer, self._fl(p.y, dx, z, ro))
        return ti.max(outer, -bore)

    # --- spool -----------------------------------------------------------

    @ti.func
    def _spool(self, p: ti.math.vec3) -> ti.f32:
        x, y, z = p.x, p.y - self.s_h, p.z
        a = self.s_half - ti.abs(x)                 # both ends at once
        outer = ti.min(_run(x, y, z, -self.s_half + self.fl_len - 1.0, self.s_half - self.fl_len + 1.0, self.r50),
                       self._fl(a, y, z, self.r50))
        bore = ti.sqrt(y * y + z * z) - self.ri50
        return ti.max(outer, -bore)

    # --- coil in shell ---------------------------------------------------

    @ti.func
    def _shell(self, p: ti.math.vec3) -> ti.f32:
        x, y, z = p.x, p.y, p.z
        r = ti.sqrt(x * x + z * z)
        body = ti.max(r - self.r150, ti.abs(y - 0.5 * self.c_top) - 0.5 * self.c_top)
        cavity = ti.max(r - self.ri150, ti.abs(y - 0.5 * self.c_top) - (0.5 * self.c_top - self.c_plate))
        d = ti.max(body, -cavity)
        bore = 1e9
        for i in ti.static(range(2)):
            # Shell-side DN25 ports on the -x side.
            yp = self.c_ports[i]
            d = _smin(d, _run(-x, y - yp, z, self.ri150, self.c_stub, self.r25), 4.0)
            bore = ti.min(bore, _run(-x, y - yp, z, 0.0, self.c_stub + 1.0, self.ri25))
            # Clearance for the coil stubs on the +x side.
            bore = ti.min(bore, _run(x, y - self.c_ends[i], z, 0.0, self.c_stub + 1.0, self.r15))
        return ti.max(d, -bore)

    @ti.func
    def _helix_dist(self, p: ti.math.vec3) -> ti.f32:
        """Distance to the coil centreline: turns 0..N-1 from (rc, y0, 0),
        anticlockwise seen from above, rising one pitch per turn. The ends
        are the true 3D distance to the end points."""
        r = ti.sqrt(p.x * p.x + p.z * p.z)
        th = ti.atan2(p.z, p.x)
        th = th + 2.0 * math.pi * ti.cast(th < 0.0, ti.f32)
        f = th / (2.0 * math.pi)
        v = (p.y - self.c_y0) / self.c_pitch - f
        d = 1e9
        for j in ti.static(range(2)):
            u = ti.floor(v) + j + f
            uc = ti.min(ti.max(u, 0.0), self.c_turns_f)
            dd = 0.0
            if uc == u:
                dy = p.y - (self.c_y0 + self.c_pitch * u)
                dd = ti.sqrt((r - self.c_rc) ** 2 + (dy * self.c_cos) ** 2)
            else:
                ang = 2.0 * math.pi * uc
                h = ti.Vector([self.c_rc * ti.cos(ang), self.c_y0 + self.c_pitch * uc, self.c_rc * ti.sin(ang)])
                dd = (p - h).norm()
            d = ti.min(d, dd)
        return d

    @ti.func
    def _coil(self, p: ti.math.vec3) -> ti.f32:
        hd = self._helix_dist(p)
        outer = hd - self.r15
        bore = hd - self.ri15
        for i in ti.static(range(2)):
            yc = self.c_ends[i]
            outer = ti.min(outer, _run(p.x, p.y - yc, p.z, self.c_rc, self.c_stub, self.r15))
            bore = ti.min(bore, _run(p.x, p.y - yc, p.z, self.c_rc, self.c_stub + 1.0, self.ri15))
        return ti.max(outer, -bore) * 0.95

    # --- duct ------------------------------------------------------------

    @ti.func
    def _duct(self, p: ti.math.vec3) -> ti.f32:
        x, y, z = p.x, p.y, p.z
        a, w = self.d_a, self.d_wall
        # Riser and bend: round section.
        outer = _run(y, x, z, 0.0, self.d_riser, a + w)
        bore = _run(y, x, z, -1.0, self.d_riser + 0.5, a)
        # Bend centre at (rb, riser): +x' toward the riser, +y' up.
        bx, by = self.d_rb - x, y - self.d_riser
        outer = ti.min(outer, _bend(bx, by, z, self.d_rb, a + w))
        bore = ti.min(bore, _bend(bx, by, z, self.d_rb, a))
        # Transition: blend the round and rectangular section distances.
        s = ti.min(ti.max((x - self.d_x0) / self.d_len, 0.0), 1.0)
        t = s * s * (3.0 - 2.0 * s)
        yl = y - self.d_y
        prof = (1.0 - t) * (ti.sqrt(yl * yl + z * z) - a) + t * _rbox2(z, yl, self.d_hw, self.d_hh, self.d_rr)
        along = ti.abs(x - (self.d_x0 + 0.5 * self.d_len)) - 0.5 * self.d_len
        outer = ti.min(outer, ti.max(prof - w, along))
        bore = ti.min(bore, ti.max(prof, along - 1.0))
        # Rectangular flange frame at the outlet.
        fw, fh, ft = self.d_frame[0], self.d_frame[1], self.d_frame[2]
        frame = ti.max(_rbox2(z, yl, fw, fh, 6.0), ti.abs(x - (self.d_x1 - 0.5 * ft)) - 0.5 * ft)
        holes = ti.sqrt((ti.abs(z) - (fw - 9.0)) ** 2 + (ti.abs(yl) - (fh - 9.0)) ** 2) - 3.5
        outer = ti.min(outer, ti.max(frame, -holes))
        # Floor ring flange under the riser.
        rr, rt = self.d_ring[0], self.d_ring[1]
        ring = ti.max(ti.sqrt(x * x + z * z) - rr, ti.abs(y - 0.5 * rt) - 0.5 * rt)
        k = (rr - 9.0) * 0.70710678
        rholes = ti.sqrt((ti.abs(x) - k) ** 2 + (ti.abs(z) - k) ** 2) - 3.5
        outer = _smin(outer, ti.max(ring, -rholes), 3.0)
        # The blended section distance is slightly over-steep along the run.
        return ti.max(outer, -bore) * 0.9

    # --- vessel ----------------------------------------------------------

    @ti.func
    def _vessel(self, p: ti.math.vec3) -> ti.f32:
        x, y, z = p.x, p.y - self.v_axis, p.z
        ax = ti.abs(x)
        ryz = ti.sqrt(y * y + z * z)
        half = 0.5 * self.v_len
        hx = ax - half
        outer = ti.min(ti.max(ryz - self.r250, hx),
                       _ellipsoid(hx, y, z, self.v_hi + self.v_t, self.r250, self.r250))
        cavity = ti.min(ti.max(ryz - self.ri250, hx),
                        _ellipsoid(hx, y, z, self.v_hi, self.ri250, self.ri250))
        # Nozzle on top, at x = 0, with a pad curved to the shell.
        rn = ti.sqrt(x * x + z * z)
        neck = _run(y, x, z, 0.0, self.n_face - self.v_axis - self.fl_len + 1.0, self.n_r)
        pad = ti.max(rn - self.pad_r, ti.abs(ryz - (self.r250 + 0.5 * self.pad_t)) - 0.5 * self.pad_t)
        pad = ti.max(pad, -y)
        # Telltale hole: a small radial vent through the pad only.
        tell = ti.sqrt((x - 0.5 * (self.n_r + self.pad_r)) ** 2 + z * z) - 3.0
        pad = ti.max(pad, -tell)
        d = ti.max(outer, -cavity)
        d = _smin(d, pad, 3.0)
        d = _smin(d, ti.max(neck, self.ri250 - ryz), 5.0)
        d = ti.min(d, self._fl(self.n_face - p.y, x, z, self.n_r))
        bore = _run(y, x, z, 0.0, self.n_face - self.v_axis + 1.0, self.n_ri)
        return ti.max(d, -bore)

    @ti.func
    def _saddles(self, p: ti.math.vec3) -> ti.f32:
        x, y, z = p.x, p.y, p.z
        web_t, half_w, base_t = self.v_saddle[0], self.v_saddle[1], self.v_saddle[2]
        xs = ti.abs(x) - self.v_saddle_x
        ryz = ti.sqrt((y - self.v_axis) ** 2 + z * z)
        # Web up to just under the vessel's equator, cradling it.
        web = ti.max(_box2(xs, z, web_t, half_w), y - (self.v_axis - 0.35 * self.r250))
        web = ti.max(web, -y)
        base = ti.max(_box2(xs, z, 8.0 * web_t, half_w + 10.0), ti.abs(y - 0.5 * base_t) - 0.5 * base_t)
        d = _smin(web, base, 4.0)
        return ti.max(d, self.r250 - ryz)

    @ti.func
    def SDF(self, p_world: ti.math.vec3) -> ti.f32:
        p = p_world - ti.Vector([self.ox, 0.0, 0.0])
        d = 0.0
        if ti.static(self.part == _MANIFOLD):
            d = self._manifold(p)
        elif ti.static(self.part == _SPOOL):
            d = self._spool(p)
        elif ti.static(self.part == _SHELL):
            d = self._shell(p)
        elif ti.static(self.part == _COIL):
            d = self._coil(p)
        elif ti.static(self.part == _DUCT):
            d = self._duct(p)
        elif ti.static(self.part == _VESSEL):
            d = self._vessel(p)
        else:
            d = self._saddles(p)
        return d


# ═══════════════════════════════════════════════════════════════════════════
#  Assembly
# ═══════════════════════════════════════════════════════════════════════════

def build_pipe_objects(pressure_bar=16.0, allowable_mpa=115.0):
    """Build every part. Returns (objects, design)."""
    g = _Design(pressure_bar, allowable_mpa)
    R = 0.5 * g.fl_D + 1.0

    def box(ox, lo, hi):
        return ((ox + lo[0], lo[1], lo[2]), (ox + hi[0], hi[1], hi[2]))

    vessel_top = g.n_face + 1.0
    v_half = 0.5 * g.v_len + g.v_hi + g.v_t + 1.0
    parts = [
        (_MANIFOLD, "Manifold", STAINLESS,
         box(g.m_ox, (-1.0, -1.0, -R), (g.m_drop_x + R, max(g.m_branch_top, g.m_h + R) + 1.0, R)),
         "DN50 header, 3 x DN25 tees, 1.5D elbow, PN16 flanges"),
        (_SPOOL, "Flanged spool", CARBON_STEEL,
         box(g.s_ox, (-0.5 * g.s_len - 1.0, -1.0, -R), (0.5 * g.s_len + 1.0, 2.0 * R, R)),
         "DN50 x 300 face-to-face, EN 1092-1 Type 11 PN16 weld-necks"),
        (_SHELL, "Shell", STAINLESS,
         box(g.c_ox, (-g.c_stub - 1.0, -1.0, -g.r150 - 1.0), (g.r150 + 1.0, g.c_top + 1.0, g.r150 + 1.0)),
         "DN150 shell, two DN25 shell-side ports"),
        (_COIL, "Coil", COPPER,
         box(g.c_ox, (-g.c_rc - g.r15 - 1.0, g.c_y0 - g.r15 - 1.0, -g.c_rc - g.r15 - 1.0),
             (g.c_stub + 1.0, g.c_y1 + g.r15 + 1.0, g.c_rc + g.r15 + 1.0)),
         f"DN15 copper coil, {g.c_turns} turns at {g.c_pitch:g} mm pitch"),
        (_DUCT, "Duct", GALVANISED,
         box(g.d_ox, (-g.d_ring[0] - 1.0, -1.0, -g.d_frame[0] - 1.0),
             (g.d_x1 + 1.0, g.d_y + g.d_frame[1] + 1.0, g.d_frame[0] + 1.0)),
         "Ø100 round, 90° bend, transition to 160 x 60 rectangular"),
        (_VESSEL, "Vessel", STAINLESS,
         box(g.v_ox, (-v_half, g.v_axis - g.r250 - 1.0, -g.r250 - 1.0),
             (v_half, vessel_top, g.r250 + 1.0)),
         "DN250 vessel, 2:1 heads, DN50 nozzle with reinforcement pad"),
        (_SADDLES, "Saddles", PRIMER,
         box(g.v_ox, (-g.v_saddle_x - 60.0, -1.0, -g.v_saddle[1] - 12.0),
             (g.v_saddle_x + 60.0, g.v_axis + 1.0, g.v_saddle[1] + 12.0)),
         "Two saddle supports"),
    ]
    objects = [PipePart(part, g, bounds, name=name, info={"role": role}, **mat)
               for part, name, mat, bounds, role in parts]
    return objects, g


def build_scene(headless=False, res=(1280, 720), show_controls=True, section=True, **params):
    """The pipe-engineering scene. Extra keyword arguments go to
    build_pipe_objects()."""
    objects, g = build_pipe_objects(**params)
    print(f"[Pipes] wall checks at {g.P * 10.0:g} bar, S = {g.S:g} MPa (illustrative):")
    for line in g.checks():
        print(line)

    w = g.width
    bv = BuildVolume(center=[0.5 * w, 0.5 * g.n_face + 5.0, 0.0], size=[w + 60.0, g.n_face + 10.0, 400.0])
    # The row is ~2.2 m long and low: seen square-on it is a thin strip, so
    # look along it from in front of the manifold end, into the section plane.
    camera = Camera(pos=(-0.2 * w, 0.3 * w, 0.62 * w), target=(0.46 * w, 0.3 * g.n_face, 0.0))
    scene = Scene(name="Pipe Engineering", res=res, camera=camera, build_volume=bv,
                  theme="Classic", show_controls=show_controls, objects=objects,
                  headless=headless, rt_enabled=False)
    if section:
        # Slice 0, Normal: keep z <= 0, i.e. remove the half facing the camera.
        scene.slices[0].data = ti.Vector([0.0, 0.0, 1.0, 0.0])
        scene.slices[0].state = 1
        scene.slices[0].visuals = 0
    return scene


if __name__ == "__main__":
    build_scene().start()
