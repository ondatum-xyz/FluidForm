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

Every part is a `CustomSDF`: its formula once in WGSL (drawn exactly by the
renderer) and once in NumPy (evaluate, export, closest_point), with the
design's dimensions as WGSL constants. No Taichi, no grid bakes.

Driving parameters (build_scene keyword arguments)
--------------------------------------------------
  pressure_bar   design pressure for the checks, bar    default 16
  allowable_mpa  allowable stress for the checks, MPa   default 115
  section        cut the row at z = 0 with slice 0      default True

Run:
    python Examples/Advanced/example_pipe_engineering.py

Turn the section off in the Slicing tab (slice 0, State: Off) to see the
parts whole.

"""

import math

import numpy as np
import taichi as ti

from fluidform.custom_sdf import CustomSDF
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
#  SDF building blocks, in WGSL (the renderer) and NumPy (everything else)
# ═══════════════════════════════════════════════════════════════════════════

_WGSL_BLOCKS = """
// Polynomial smooth minimum: a weld fillet of size ~kk at the junction.
fn PFX_smin(a: f32, c: f32, kk: f32) -> f32 {
    let h = max(kk - abs(a - c), 0.0) / kk;
    return min(a, c) - h * h * kk * 0.25;
}
fn PFX_box2(x: f32, y: f32, hx: f32, hy: f32) -> f32 {
    let dx = abs(x) - hx;
    let dy = abs(y) - hy;
    return length(vec2<f32>(max(dx, 0.0), max(dy, 0.0))) + min(max(dx, dy), 0.0);
}
// Rounded rectangle, half-sizes hx, hy, corner radius r.
fn PFX_rbox2(x: f32, y: f32, hx: f32, hy: f32, r: f32) -> f32 { return PFX_box2(x, y, hx - r, hy - r) - r; }
// Straight solid cylinder of radius r along the local axis a, from a0 to a1; (u, v) the section.
fn PFX_run(a: f32, u: f32, v: f32, a0: f32, a1: f32, r: f32) -> f32 {
    return max(length(vec2<f32>(u, v)) - r, abs(a - 0.5 * (a0 + a1)) - 0.5 * (a1 - a0));
}
// Quarter torus: a 90 degree bend of centreline radius rb and tube radius r, in the
// quadrant x >= 0, y >= 0 of its own frame (bend centre at the origin, bend plane z = 0).
fn PFX_bend(x: f32, y: f32, z: f32, rb: f32, r: f32) -> f32 {
    let ring = length(vec2<f32>(length(vec2<f32>(x, y)) - rb, z)) - r;
    return max(ring, max(-x, -y));
}
// Four-bolt weld-neck flange without its bore: a is the axial distance from the
// gasket face, increasing toward the pipe; (u, v) the section. Holes at 45 degrees.
fn PFX_flange(a: f32, u: f32, v: f32, r_pipe: f32) -> f32 {
    let r = length(vec2<f32>(u, v));
    let face = max(r - 0.5 * PFX_fl_d1, abs(a - 0.5 * PFX_fl_f1) - 0.5 * PFX_fl_f1);
    let disc = max(r - 0.5 * PFX_fl_D, abs(a - (PFX_fl_f1 + 0.5 * PFX_fl_C)) - 0.5 * PFX_fl_C);
    // Hub: a cone from N1 at the back of the disc to the pipe OD over H.
    let a_hub = a - (PFX_fl_f1 + PFX_fl_C);
    let taper = (0.5 * PFX_fl_N1 - r_pipe) / PFX_fl_H;
    let r_hub = 0.5 * PFX_fl_N1 - taper * min(max(a_hub, 0.0), PFX_fl_H);
    let hub = max((r - r_hub) / sqrt(1.0 + taper * taper), abs(a_hub - 0.5 * PFX_fl_H) - 0.5 * PFX_fl_H - 0.5);
    let body = PFX_smin(min(face, disc), hub, 4.0);
    let kh = 0.5 * PFX_fl_K * 0.70710678;
    let hole = length(vec2<f32>(abs(u) - kh, abs(v) - kh)) - 0.5 * PFX_fl_L;
    return max(body, -hole);
}
// Approximate ellipsoid distance (good near the surface, which is all a vessel head needs).
fn PFX_ellipsoid(x: f32, y: f32, z: f32, ea: f32, eb: f32, ec: f32) -> f32 {
    let k0 = length(vec3<f32>(x / ea, y / eb, z / ec));
    let k1 = length(vec3<f32>(x / (ea * ea), y / (eb * eb), z / (ec * ec)));
    return k0 * (k0 - 1.0) / max(k1, 1e-6);
}
"""


def _hyp(u, v):
    return np.sqrt(u * u + v * v)


def _smin(a, b, k):
    """Polynomial smooth minimum: a weld fillet of size ~k at the junction."""
    h = np.maximum(k - np.abs(a - b), 0.0) / k
    return np.minimum(a, b) - h * h * k * 0.25


def _box2(x, y, hx, hy):
    dx = np.abs(x) - hx
    dy = np.abs(y) - hy
    return _hyp(np.maximum(dx, 0.0), np.maximum(dy, 0.0)) + np.minimum(np.maximum(dx, dy), 0.0)


def _rbox2(x, y, hx, hy, r):
    """Rounded rectangle, half-sizes hx, hy, corner radius r."""
    return _box2(x, y, hx - r, hy - r) - r


def _run(a, u, v, a0, a1, r):
    """Straight solid cylinder of radius r along the local axis a, from a0 to
    a1; (u, v) are the cross-section coordinates."""
    return np.maximum(_hyp(u, v) - r, np.abs(a - 0.5 * (a0 + a1)) - 0.5 * (a1 - a0))


def _bend(x, y, z, rb, r):
    """Quarter torus: a 90° bend of centreline radius rb and tube radius r,
    in the local quadrant x >= 0, y >= 0 of its own frame (bend centre at the
    origin, bend plane z = 0)."""
    ring = _hyp(_hyp(x, y) - rb, z) - r
    return np.maximum(ring, np.maximum(-x, -y))


def _flange(a, u, v, fl, r_pipe):
    """Four-bolt weld-neck flange, without its bore. a is the axial distance
    from the gasket face, increasing toward the pipe; (u, v) the
    cross-section. Bolt holes sit at 45° off the u/v centrelines."""
    D, K, L, C, d1, f1, N1, H = fl
    r = _hyp(u, v)
    face = np.maximum(r - 0.5 * d1, np.abs(a - 0.5 * f1) - 0.5 * f1)
    disc = np.maximum(r - 0.5 * D, np.abs(a - (f1 + 0.5 * C)) - 0.5 * C)
    # Hub: a cone from N1 at the back of the disc to the pipe OD over H.
    a_hub = a - (f1 + C)
    taper = (0.5 * N1 - r_pipe) / H
    r_hub = 0.5 * N1 - taper * np.clip(a_hub, 0.0, H)
    hub = np.maximum((r - r_hub) / math.sqrt(1.0 + taper * taper), np.abs(a_hub - 0.5 * H) - 0.5 * H - 0.5)
    body = _smin(np.minimum(face, disc), hub, 4.0)
    # Fold into one quadrant: the four holes sit at (±k, ±k).
    k = 0.5 * K * 0.70710678
    hole = _hyp(np.abs(u) - k, np.abs(v) - k) - 0.5 * L
    return np.maximum(body, -hole)


def _ellipsoid(x, y, z, a, b, c):
    """Approximate ellipsoid distance (good near the surface, which is all a
    vessel head needs)."""
    k0 = np.sqrt((x / a) ** 2 + (y / b) ** 2 + (z / c) ** 2)
    k1 = np.sqrt((x / (a * a)) ** 2 + (y / (b * b)) ** 2 + (z / (c * c)) ** 2)
    return k0 * (k0 - 1.0) / np.maximum(k1, 1e-6)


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

def _design_consts(g):
    """The design's dimensions as WGSL module constants ``PFX_<name>``."""
    v = dict(
        fl_D=g.fl[0], fl_K=g.fl[1], fl_L=g.fl[2], fl_C=g.fl[3], fl_d1=g.fl[4], fl_f1=g.fl[5],
        fl_N1=g.fl[6], fl_H=g.fl[7], fl_len=g.fl_len,
        r50=g.r50, ri50=g.ri50, r25=g.r25, ri25=g.ri25, r15=g.r15, ri15=g.ri15,
        r150=g.r150, ri150=g.ri150, r250=g.r250, ri250=g.ri250,
        m_h=g.m_h, m_x0=g.m_x0, m_x1=g.m_x1, m_rb=g.m_rb, m_drop_x=g.m_drop_x,
        m_branch_top=g.m_branch_top, m_fillet=g.m_fillet,
        s_half=0.5 * g.s_len, s_h=g.s_h,
        c_top=g.c_top, c_plate=g.c_plate, c_rc=g.c_rc, c_pitch=g.c_pitch, c_turns=float(g.c_turns),
        c_y0=g.c_y0, c_y1=g.c_y1, c_stub=g.c_stub, c_port0=g.c_ports[0], c_port1=g.c_ports[1],
        c_cos=1.0 / math.sqrt(1.0 + (g.c_pitch / (2.0 * math.pi * g.c_rc)) ** 2),
        d_a=g.d_a, d_wall=g.d_wall, d_riser=g.d_riser, d_rb=g.d_rb, d_y=g.d_y, d_x0=g.d_x0,
        d_len=g.d_len, d_x1=g.d_x1, d_hw=g.d_hw, d_hh=g.d_hh, d_rr=g.d_rr,
        d_fw=g.d_frame[0], d_fh=g.d_frame[1], d_ft=g.d_frame[2], d_ring_r=g.d_ring[0], d_ring_t=g.d_ring[1],
        v_len=g.v_len, v_hi=g.v_hi, v_t=g.v_t, v_axis=g.v_axis, v_saddle_x=g.v_saddle_x,
        v_web_t=g.v_saddle[0], v_half_w=g.v_saddle[1], v_base_t=g.v_saddle[2],
        n_r=g.n_r, n_ri=g.n_ri, n_face=g.n_face, pad_r=g.pad_r, pad_t=g.pad_t,
    )
    return "".join(f"const PFX_{k}: f32 = {float(x)!r};\n" for k, x in v.items())


class PipePart(CustomSDF):
    """One piece of pipework, a CustomSDF: the subclass's WGSL (``PART``) and
    ``part_numpy`` are the same formula. Dimensions come from the design, as
    WGSL constants and Python floats; the part sits at ``x = ox`` (its
    ``center``), so each part's formula is in its own local frame."""

    PART = ""                       # WGSL helper defining fn PFX_part(p) -> f32
    WGSL = "return PFX_part(p);"

    def __init__(self, design, ox, bounds, **kwargs):
        super().__init__(center=(ox, 0.0, 0.0), **kwargs)
        self.g, self.ox = design, ox
        lo, hi = bounds
        self.bounds_min = (lo[0] - ox, lo[1], lo[2])
        self.bounds_max = (hi[0] - ox, hi[1], hi[2])
        self.HELPERS = _design_consts(design) + _WGSL_BLOCKS + self.PART

    def sdf_bounds(self):
        return self.bounds_min, self.bounds_max

    def sdf_numpy(self, p, k):
        return self.part_numpy(p[:, 0], p[:, 1], p[:, 2])

    def _fl(self, a, u, v, r_pipe):
        return _flange(a, u, v, self.g.fl, r_pipe)


class Manifold(PipePart):
    PART = """
fn PFX_part(p: vec3<f32>) -> f32 {
    let x = p.x; let y = p.y - PFX_m_h; let z = p.z;
    // Header: from behind the end flange's weld bevel to the elbow.
    var outer = PFX_run(x, y, z, PFX_m_x0 + PFX_fl_len - 1.0, PFX_m_x1, PFX_r50);
    var bore = PFX_run(x, y, z, PFX_m_x0 - 1.0, PFX_m_x1 + 0.5, PFX_ri50);
    // Elbow: bend centre below the header end, turning down.
    let ex = y + PFX_m_rb; let ey = x - PFX_m_x1;
    outer = min(outer, PFX_bend(ex, ey, z, PFX_m_rb, PFX_r50));
    bore = min(bore, PFX_bend(ex, ey, z, PFX_m_rb, PFX_ri50));
    // Drop leg from the elbow down to the floor flange.
    let dx = x - PFX_m_drop_x;
    outer = min(outer, PFX_run(p.y, dx, z, PFX_fl_len - 1.0, PFX_m_h - PFX_m_rb, PFX_r50));
    bore = min(bore, PFX_run(p.y, dx, z, -1.0, PFX_m_h - PFX_m_rb + 0.5, PFX_ri50));
    // Branch tees: welded on with an outside fillet only.
    for (var i = 0u; i < 3u; i++) {
        let bxi = x - PFX_BRANCH[i];
        outer = PFX_smin(outer, PFX_run(p.y, bxi, z, PFX_m_h, PFX_m_branch_top, PFX_r25), PFX_m_fillet);
        bore = min(bore, PFX_run(p.y, bxi, z, PFX_m_h, PFX_m_branch_top + 1.0, PFX_ri25));
    }
    // Flanges: on the open end (axis x) and the drop's floor end (axis y).
    outer = min(outer, PFX_flange(x - PFX_m_x0, y, z, PFX_r50));
    outer = min(outer, PFX_flange(p.y, dx, z, PFX_r50));
    return max(outer, -bore);
}"""

    def __init__(self, design, ox, bounds, **kwargs):
        if len(design.m_branches) != 3:
            raise ValueError("the manifold's WGSL has three branch tees")
        super().__init__(design, ox, bounds, **kwargs)
        br = ", ".join(repr(float(v)) for v in design.m_branches)
        self.HELPERS += f"\nvar<private> PFX_BRANCH: array<f32, 3> = array<f32, 3>({br});\n"

    def part_numpy(self, x, py, z):
        g = self.g
        y = py - g.m_h
        outer = _run(x, y, z, g.m_x0 + g.fl_len - 1.0, g.m_x1, g.r50)
        bore = _run(x, y, z, g.m_x0 - 1.0, g.m_x1 + 0.5, g.ri50)
        ex, ey = y + g.m_rb, x - g.m_x1
        outer = np.minimum(outer, _bend(ex, ey, z, g.m_rb, g.r50))
        bore = np.minimum(bore, _bend(ex, ey, z, g.m_rb, g.ri50))
        dx = x - g.m_drop_x
        outer = np.minimum(outer, _run(py, dx, z, g.fl_len - 1.0, g.m_h - g.m_rb, g.r50))
        bore = np.minimum(bore, _run(py, dx, z, -1.0, g.m_h - g.m_rb + 0.5, g.ri50))
        for xb in g.m_branches:
            outer = _smin(outer, _run(py, x - xb, z, g.m_h, g.m_branch_top, g.r25), g.m_fillet)
            bore = np.minimum(bore, _run(py, x - xb, z, g.m_h, g.m_branch_top + 1.0, g.ri25))
        outer = np.minimum(outer, self._fl(x - g.m_x0, y, z, g.r50))
        outer = np.minimum(outer, self._fl(py, dx, z, g.r50))
        return np.maximum(outer, -bore)


class Spool(PipePart):
    PART = """
fn PFX_part(p: vec3<f32>) -> f32 {
    let x = p.x; let y = p.y - PFX_s_h; let z = p.z;
    let a = PFX_s_half - abs(x);                 // both ends at once
    let outer = min(PFX_run(x, y, z, -PFX_s_half + PFX_fl_len - 1.0, PFX_s_half - PFX_fl_len + 1.0, PFX_r50),
                    PFX_flange(a, y, z, PFX_r50));
    return max(outer, -(length(vec2<f32>(y, z)) - PFX_ri50));
}"""

    def part_numpy(self, x, py, z):
        g = self.g
        y, h = py - g.s_h, 0.5 * g.s_len
        outer = np.minimum(_run(x, y, z, -h + g.fl_len - 1.0, h - g.fl_len + 1.0, g.r50),
                           self._fl(h - np.abs(x), y, z, g.r50))
        return np.maximum(outer, -(_hyp(y, z) - g.ri50))


class Shell(PipePart):
    PART = """
fn PFX_port(x: f32, y: f32, z: f32, yp: f32, ye: f32, d: ptr<function, f32>, bore: ptr<function, f32>) {
    // A shell-side DN25 port on the -x side, and clearance for a coil stub on +x.
    *d = PFX_smin(*d, PFX_run(-x, y - yp, z, PFX_ri150, PFX_c_stub, PFX_r25), 4.0);
    *bore = min(*bore, PFX_run(-x, y - yp, z, 0.0, PFX_c_stub + 1.0, PFX_ri25));
    *bore = min(*bore, PFX_run(x, y - ye, z, 0.0, PFX_c_stub + 1.0, PFX_r15));
}
fn PFX_part(p: vec3<f32>) -> f32 {
    let r = length(p.xz);
    let body = max(r - PFX_r150, abs(p.y - 0.5 * PFX_c_top) - 0.5 * PFX_c_top);
    let cavity = max(r - PFX_ri150, abs(p.y - 0.5 * PFX_c_top) - (0.5 * PFX_c_top - PFX_c_plate));
    var d = max(body, -cavity);
    var bore = 1e9;
    PFX_port(p.x, p.y, p.z, PFX_c_port0, PFX_c_y0, &d, &bore);
    PFX_port(p.x, p.y, p.z, PFX_c_port1, PFX_c_y1, &d, &bore);
    return max(d, -bore);
}"""

    def part_numpy(self, x, y, z):
        g = self.g
        r = _hyp(x, z)
        body = np.maximum(r - g.r150, np.abs(y - 0.5 * g.c_top) - 0.5 * g.c_top)
        cavity = np.maximum(r - g.ri150, np.abs(y - 0.5 * g.c_top) - (0.5 * g.c_top - g.c_plate))
        d = np.maximum(body, -cavity)
        bore = np.full_like(x, 1e9)
        for yp, ye in zip(g.c_ports, (g.c_y0, g.c_y1)):
            d = _smin(d, _run(-x, y - yp, z, g.ri150, g.c_stub, g.r25), 4.0)
            bore = np.minimum(bore, _run(-x, y - yp, z, 0.0, g.c_stub + 1.0, g.ri25))
            bore = np.minimum(bore, _run(x, y - ye, z, 0.0, g.c_stub + 1.0, g.r15))
        return np.maximum(d, -bore)


class Coil(PipePart):
    PART = """
// Distance to the coil centreline: turns 0..N-1 from (rc, y0, 0), anticlockwise seen
// from above, rising one pitch per turn. The ends are the true 3D distance to the end points.
fn PFX_helix(p: vec3<f32>) -> f32 {
    let r = length(p.xz);
    var th = atan2(p.z, p.x);
    if (th < 0.0) { th = th + 6.283185307179586; }
    let f = th / 6.283185307179586;
    let v = (p.y - PFX_c_y0) / PFX_c_pitch - f;
    var d = 1e9;
    for (var j = 0; j < 2; j++) {
        let u = floor(v) + f32(j) + f;
        let uc = min(max(u, 0.0), PFX_c_turns);
        var dd = 0.0;
        if (uc == u) {
            let dy = p.y - (PFX_c_y0 + PFX_c_pitch * u);
            dd = length(vec2<f32>(r - PFX_c_rc, dy * PFX_c_cos));
        } else {
            let ang = 6.283185307179586 * uc;
            dd = length(p - vec3<f32>(PFX_c_rc * cos(ang), PFX_c_y0 + PFX_c_pitch * uc, PFX_c_rc * sin(ang)));
        }
        d = min(d, dd);
    }
    return d;
}
fn PFX_part(p: vec3<f32>) -> f32 {
    let hd = PFX_helix(p);
    var outer = hd - PFX_r15;
    var bore = hd - PFX_ri15;
    outer = min(outer, PFX_run(p.x, p.y - PFX_c_y0, p.z, PFX_c_rc, PFX_c_stub, PFX_r15));
    bore = min(bore, PFX_run(p.x, p.y - PFX_c_y0, p.z, PFX_c_rc, PFX_c_stub + 1.0, PFX_ri15));
    outer = min(outer, PFX_run(p.x, p.y - PFX_c_y1, p.z, PFX_c_rc, PFX_c_stub, PFX_r15));
    bore = min(bore, PFX_run(p.x, p.y - PFX_c_y1, p.z, PFX_c_rc, PFX_c_stub + 1.0, PFX_ri15));
    return max(outer, -bore) * 0.95;
}"""

    def _helix(self, x, y, z):
        g = self.g
        r = _hyp(x, z)
        th = np.arctan2(z, x)
        th = th + 2.0 * math.pi * (th < 0.0)
        f = th / (2.0 * math.pi)
        v = (y - g.c_y0) / g.c_pitch - f
        cos_lead = 1.0 / math.sqrt(1.0 + (g.c_pitch / (2.0 * math.pi * g.c_rc)) ** 2)
        d = np.full_like(x, 1e9)
        for j in (0, 1):
            u = np.floor(v) + j + f
            uc = np.clip(u, 0.0, float(g.c_turns))
            on = np.hypot(r - g.c_rc, (y - (g.c_y0 + g.c_pitch * u)) * cos_lead)
            ang = 2.0 * math.pi * uc
            end = np.sqrt((x - g.c_rc * np.cos(ang)) ** 2 + (y - (g.c_y0 + g.c_pitch * uc)) ** 2
                          + (z - g.c_rc * np.sin(ang)) ** 2)
            d = np.minimum(d, np.where(uc == u, on, end))
        return d

    def part_numpy(self, x, y, z):
        g = self.g
        hd = self._helix(x, y, z)
        outer, bore = hd - g.r15, hd - g.ri15
        for yc in (g.c_y0, g.c_y1):
            outer = np.minimum(outer, _run(x, y - yc, z, g.c_rc, g.c_stub, g.r15))
            bore = np.minimum(bore, _run(x, y - yc, z, g.c_rc, g.c_stub + 1.0, g.ri15))
        return np.maximum(outer, -bore) * 0.95


class Duct(PipePart):
    PART = """
fn PFX_part(p: vec3<f32>) -> f32 {
    let x = p.x; let y = p.y; let z = p.z;
    let a = PFX_d_a; let w = PFX_d_wall;
    // Riser and bend: round section.
    var outer = PFX_run(y, x, z, 0.0, PFX_d_riser, a + w);
    var bore = PFX_run(y, x, z, -1.0, PFX_d_riser + 0.5, a);
    // Bend centre at (rb, riser): +x' toward the riser, +y' up.
    let ex = PFX_d_rb - x; let ey = y - PFX_d_riser;
    outer = min(outer, PFX_bend(ex, ey, z, PFX_d_rb, a + w));
    bore = min(bore, PFX_bend(ex, ey, z, PFX_d_rb, a));
    // Transition: blend the round and rectangular section distances.
    let s = min(max((x - PFX_d_x0) / PFX_d_len, 0.0), 1.0);
    let t = s * s * (3.0 - 2.0 * s);
    let yl = y - PFX_d_y;
    let prof = (1.0 - t) * (length(vec2<f32>(yl, z)) - a) + t * PFX_rbox2(z, yl, PFX_d_hw, PFX_d_hh, PFX_d_rr);
    let along = abs(x - (PFX_d_x0 + 0.5 * PFX_d_len)) - 0.5 * PFX_d_len;
    outer = min(outer, max(prof - w, along));
    bore = min(bore, max(prof, along - 1.0));
    // Rectangular flange frame at the outlet.
    let frame = max(PFX_rbox2(z, yl, PFX_d_fw, PFX_d_fh, 6.0), abs(x - (PFX_d_x1 - 0.5 * PFX_d_ft)) - 0.5 * PFX_d_ft);
    let holes = length(vec2<f32>(abs(z) - (PFX_d_fw - 9.0), abs(yl) - (PFX_d_fh - 9.0))) - 3.5;
    outer = min(outer, max(frame, -holes));
    // Floor ring flange under the riser.
    let ring = max(length(vec2<f32>(x, z)) - PFX_d_ring_r, abs(y - 0.5 * PFX_d_ring_t) - 0.5 * PFX_d_ring_t);
    let kr = (PFX_d_ring_r - 9.0) * 0.70710678;
    let rholes = length(vec2<f32>(abs(x) - kr, abs(z) - kr)) - 3.5;
    outer = PFX_smin(outer, max(ring, -rholes), 3.0);
    // The blended section distance is slightly over-steep along the run.
    return max(outer, -bore) * 0.9;
}"""

    def part_numpy(self, x, y, z):
        g = self.g
        a, w = g.d_a, g.d_wall
        outer = _run(y, x, z, 0.0, g.d_riser, a + w)
        bore = _run(y, x, z, -1.0, g.d_riser + 0.5, a)
        ex, ey = g.d_rb - x, y - g.d_riser
        outer = np.minimum(outer, _bend(ex, ey, z, g.d_rb, a + w))
        bore = np.minimum(bore, _bend(ex, ey, z, g.d_rb, a))
        s = np.clip((x - g.d_x0) / g.d_len, 0.0, 1.0)
        t = s * s * (3.0 - 2.0 * s)
        yl = y - g.d_y
        prof = (1.0 - t) * (_hyp(yl, z) - a) + t * _rbox2(z, yl, g.d_hw, g.d_hh, g.d_rr)
        along = np.abs(x - (g.d_x0 + 0.5 * g.d_len)) - 0.5 * g.d_len
        outer = np.minimum(outer, np.maximum(prof - w, along))
        bore = np.minimum(bore, np.maximum(prof, along - 1.0))
        fw, fh, ft = g.d_frame
        frame = np.maximum(_rbox2(z, yl, fw, fh, 6.0), np.abs(x - (g.d_x1 - 0.5 * ft)) - 0.5 * ft)
        holes = _hyp(np.abs(z) - (fw - 9.0), np.abs(yl) - (fh - 9.0)) - 3.5
        outer = np.minimum(outer, np.maximum(frame, -holes))
        rr, rt = g.d_ring
        ring = np.maximum(_hyp(x, z) - rr, np.abs(y - 0.5 * rt) - 0.5 * rt)
        k = (rr - 9.0) * 0.70710678
        rholes = _hyp(np.abs(x) - k, np.abs(z) - k) - 3.5
        outer = _smin(outer, np.maximum(ring, -rholes), 3.0)
        return np.maximum(outer, -bore) * 0.9


class Vessel(PipePart):
    PART = """
fn PFX_part(p: vec3<f32>) -> f32 {
    let x = p.x; let y = p.y - PFX_v_axis; let z = p.z;
    let ryz = length(vec2<f32>(y, z));
    let hx = abs(x) - 0.5 * PFX_v_len;
    let outer = min(max(ryz - PFX_r250, hx), PFX_ellipsoid(hx, y, z, PFX_v_hi + PFX_v_t, PFX_r250, PFX_r250));
    let cavity = min(max(ryz - PFX_ri250, hx), PFX_ellipsoid(hx, y, z, PFX_v_hi, PFX_ri250, PFX_ri250));
    // Nozzle on top, at x = 0, with a pad curved to the shell.
    let rn = length(vec2<f32>(x, z));
    let neck = PFX_run(y, x, z, 0.0, PFX_n_face - PFX_v_axis - PFX_fl_len + 1.0, PFX_n_r);
    var pad = max(rn - PFX_pad_r, abs(ryz - (PFX_r250 + 0.5 * PFX_pad_t)) - 0.5 * PFX_pad_t);
    pad = max(pad, -y);
    // Telltale hole: a small radial vent through the pad only.
    let tell = length(vec2<f32>(x - 0.5 * (PFX_n_r + PFX_pad_r), z)) - 3.0;
    pad = max(pad, -tell);
    var d = max(outer, -cavity);
    d = PFX_smin(d, pad, 3.0);
    d = PFX_smin(d, max(neck, PFX_ri250 - ryz), 5.0);
    d = min(d, PFX_flange(PFX_n_face - p.y, x, z, PFX_n_r));
    let bore = PFX_run(y, x, z, 0.0, PFX_n_face - PFX_v_axis + 1.0, PFX_n_ri);
    return max(d, -bore);
}"""

    def part_numpy(self, x, py, z):
        g = self.g
        y = py - g.v_axis
        ryz = _hyp(y, z)
        hx = np.abs(x) - 0.5 * g.v_len
        outer = np.minimum(np.maximum(ryz - g.r250, hx), _ellipsoid(hx, y, z, g.v_hi + g.v_t, g.r250, g.r250))
        cavity = np.minimum(np.maximum(ryz - g.ri250, hx), _ellipsoid(hx, y, z, g.v_hi, g.ri250, g.ri250))
        rn = _hyp(x, z)
        neck = _run(y, x, z, 0.0, g.n_face - g.v_axis - g.fl_len + 1.0, g.n_r)
        pad = np.maximum(rn - g.pad_r, np.abs(ryz - (g.r250 + 0.5 * g.pad_t)) - 0.5 * g.pad_t)
        pad = np.maximum(pad, -y)
        tell = _hyp(x - 0.5 * (g.n_r + g.pad_r), z) - 3.0
        pad = np.maximum(pad, -tell)
        d = np.maximum(outer, -cavity)
        d = _smin(d, pad, 3.0)
        d = _smin(d, np.maximum(neck, g.ri250 - ryz), 5.0)
        d = np.minimum(d, self._fl(g.n_face - py, x, z, g.n_r))
        bore = _run(y, x, z, 0.0, g.n_face - g.v_axis + 1.0, g.n_ri)
        return np.maximum(d, -bore)


class Saddles(PipePart):
    PART = """
fn PFX_part(p: vec3<f32>) -> f32 {
    let xs = abs(p.x) - PFX_v_saddle_x;
    let ryz = length(vec2<f32>(p.y - PFX_v_axis, p.z));
    // Web up to just under the vessel's equator, cradling it.
    var web = max(PFX_box2(xs, p.z, PFX_v_web_t, PFX_v_half_w), p.y - (PFX_v_axis - 0.35 * PFX_r250));
    web = max(web, -p.y);
    let base = max(PFX_box2(xs, p.z, 8.0 * PFX_v_web_t, PFX_v_half_w + 10.0), abs(p.y - 0.5 * PFX_v_base_t) - 0.5 * PFX_v_base_t);
    return max(PFX_smin(web, base, 4.0), PFX_r250 - ryz);
}"""

    def part_numpy(self, x, y, z):
        g = self.g
        web_t, half_w, base_t = g.v_saddle
        xs = np.abs(x) - g.v_saddle_x
        ryz = _hyp(y - g.v_axis, z)
        web = np.maximum(_box2(xs, z, web_t, half_w), y - (g.v_axis - 0.35 * g.r250))
        web = np.maximum(web, -y)
        base = np.maximum(_box2(xs, z, 8.0 * web_t, half_w + 10.0), np.abs(y - 0.5 * base_t) - 0.5 * base_t)
        return np.maximum(_smin(web, base, 4.0), g.r250 - ryz)


_PART_CLASS = {_MANIFOLD: Manifold, _SPOOL: Spool, _SHELL: Shell, _COIL: Coil,
               _DUCT: Duct, _VESSEL: Vessel, _SADDLES: Saddles}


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
    ox = {_MANIFOLD: g.m_ox, _SPOOL: g.s_ox, _SHELL: g.c_ox, _COIL: g.c_ox,
          _DUCT: g.d_ox, _VESSEL: g.v_ox, _SADDLES: g.v_ox}
    objects = [_PART_CLASS[part](g, ox[part], bounds, name=name, info={"role": role}, **mat)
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
