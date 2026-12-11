"""
Graded Lattice Midsole
======================
A printed running-shoe midsole for a right foot, about US men's 9: 272 mm
long, 107 mm across the ball, 72 mm at the waist and 81 mm at the heel. It is
shaped like a real one: a heel cup whose rim stands 10 mm above the
footbed, a medial arch that rises 9 mm out of the sidewall, an 8 mm
heel-to-toe drop, a rocker (the toe springs up 14 mm and the back of the
heel is bevelled 6 mm), and an outline with a straight lateral edge and the
arch curving in on the medial side. Its core is one TPU strut gyroid between
a footbed skin and an outsole skin; round the sides the lattice is open.

The lattice is graded from a plantar pressure map: each point gets the solid
fraction that makes it compress by the same 30 % under its own peak
pressure, so the struts are thick under the heel and the ball of the foot,
thin under the arch, and the whole sole sinks evenly.

Against a uniform lattice of the same TPU and the same mass, the graded heel
carries 2.5x as much load before it bottoms out: 1.9x the runner's peak heel
pressure, where the uniform lattice bottoms out under it (0.75x). A uniform
lattice that doesn't bottom out is 1.5x the mass. A moulded EVA sole tuned
to the same peak compression is lighter, but sinks 3.9x unevenly and stores
about half the energy at heel strike. `--compare` prints the table.

How it is graded
----------------
    pressure  peak plantar pressure over a running stride, p(x, z), a sum of
              Gaussians: heel, lateral midfoot, the metatarsal heads in three
              groups, hallux and lesser toes, on a light baseline. Shaped
              like published plantar maps of running and scaled with body
              mass. Illustrative, not measured: `--pressure grid.csv` swaps in
              a pressure-plate scan.
    stiffness a strut (network) gyroid bends: E / E_s = phi^2 (Gibson-Ashby,
              C = 1, assumed).
    phi       phi = sqrt(p / (strain E_s)), clamped to [0.10, 0.34]. 0.10
              keeps the thinnest strut 1.3 mm at 8 mm cells.
    threshold the lattice is solid where G > t(phi), G the gyroid; t(phi) is
              a polynomial fitted to the gyroid's value distribution, so the
              lattice drawn has the solid fraction asked for.
The cells follow the bottom of the sole, so they ride up the toe spring and
round the heel bevel with it.

The comparison
--------------
Every sole has the same outline and stack and takes the same pressure map.
Each point of the plan is a column of core that compresses linearly
(strain = p / E) until it reaches the densification strain 1 - 1.4 rho
(Gibson-Ashby, rho its relative density), where it bottoms out. The load to
bottom out is how many times its own peak pressure a column carries before
that happens. The energy is the elastic energy stored at heel strike (the
plan behind z = 100 mm under its peak pressures), counted only up to
bottoming.
    uniform, same mass   one solid fraction (0.17) everywhere, the graded
                         sole's mass. It bottoms out under the heel and the
                         ball, about 9 % of the plan. It stores more energy
                         only by sinking 23 mm at the heel.
    uniform, sized       one solid fraction (0.33) stiff enough that nothing
                         compresses more than 30 %: 1.5x the mass.
    EVA                  a moulded EVA midsole (0.20 g/cm^3), its modulus
                         picked for the same 30 % peak compression. It is
                         lighter and, being less dense, has more travel
                         before it bottoms out than the TPU lattice. But
                         like every uniform sole it sinks unevenly: 3.9x
                         more where the foot presses hardest than where it
                         presses least (over the plan loaded above 100 kPa).
                         The graded heel sinks 30 % wherever the foot loads
                         it, so at heel strike it stores 1.8x EVA's energy.
What else a printed sole has over EVA (TPU's energy return and resistance to
compression set, a sole graded for each runner without a new mould) is
outside this model, and the report doesn't claim it.

The picture
-----------
`--render` cuts the sole lengthwise along the line of pressure peaks (the
heel, between the first and second metatarsal heads, the hallux) and keeps
the medial part, seen from the lateral side: the cut face runs through the
densest and the thinnest lattice, with the heel cup and the arch wall behind
it. The cut face is tinted by the solid fraction drawn there, pale where the
struts are thin and amber where they are thick (`Midsole.get_material`,
which the renderer bakes to a grid about 2 mm apart, so the tint reaches a
couple of millimetres into the struts behind the face). The rest is the
sole's dark blue TPU.

Printing
--------
SLS or MJF in TPU (E_s 12 MPa, a soft 85A grade, assumed; 1.2 g/cm^3), heel
down. The strut gyroid is self-supporting at any angle, and the powder drains
out of the open sides.

Run:
    python Examples/Advanced/example_midsole.py              # the sole, with the report
    python Examples/Advanced/example_midsole.py --cut        # cut along the pressure peaks
    python Examples/Advanced/example_midsole.py --compare    # the comparison only
    python Examples/Advanced/example_midsole.py --render out.png [--quick]
    python Examples/Advanced/example_midsole.py --pressure grid.csv [--compare | --render out.png]

`--pressure` reads a pressure-plate grid: the first row holds x (mm), the
first column z (mm), the cells peak pressure (kPa), in the sole's frame (heel
at z ~ 0, medial side at +x). It is fitted with the shader's Gaussians and
taken as the measured runner's own (no body-mass scaling).

The sole is one `CustomSDF`, written in WGSL for the GPU and in NumPy for
everything else. Its numbers, the cut among them, are live parameters, so a
heavier runner or a softer target strain redraws without recompiling.
"""

import math
import re
import sys
from dataclasses import dataclass, replace

import numpy as np

from fluidform import BuildVolume, Camera, CustomSDF, Material, Scene

# ── Material and load ────────────────────────────────────────────────────────
TPU_MODULUS_MPA = 12.0        # soft TPU (Shore ~85A), assumed
TPU_DENSITY = 1.2e-3          # g / mm^3
REFERENCE_MASS_KG = 75.0      # the pressure map below is for this runner

EVA_DENSITY = 0.20e-3         # g / mm^3, a moulded EVA midsole
EVA_SOLID_DENSITY = 0.95e-3   # g / mm^3, solid EVA (for the foam's relative density)
DENSIFICATION = 1.4           # a lattice or foam bottoms out at strain 1 - 1.4 rho (Gibson-Ashby)

PHI_MIN, PHI_MAX = 0.10, 0.34
CELL = 8.0                    # gyroid cell (mm)

# t(phi) for a strut gyroid, solid where G > t: fitted to the quantiles of G
# sampled uniformly over a cell (max error 5e-4 on phi in [0.04, 0.5]).
T_POLY = (6.599001622892993, -10.752681477054907, 7.493099604459064,
          -3.1090990011209807, -2.2877355253440586, 1.4515589564632103)

# Peak plantar pressure over a running stride (kPa), as Gaussians
# (x, z, sigma_x, sigma_z, peak). x across the foot (medial is +x), z from
# the back of the heel. The heel at strike, the metatarsal heads and hallux at
# push-off; the arch barely touches.
PRESSURE_BASE_KPA = 25.0
PRESSURE_PEAKS = (
    (0.0, 42.0, 19.0, 24.0, 330.0),       # heel
    (-20.0, 118.0, 13.0, 32.0, 70.0),     # lateral midfoot
    (30.0, 190.0, 13.0, 14.0, 240.0),     # 1st metatarsal head
    (8.0, 198.0, 13.0, 14.0, 290.0),      # 2nd-3rd
    (-19.0, 184.0, 13.0, 14.0, 170.0),    # 4th-5th
    (31.0, 250.0, 12.0, 13.0, 260.0),     # hallux
    (-4.0, 244.0, 18.0, 10.0, 100.0),     # lesser toes
)

HEEL_STRIKE_Z = 100.0         # the plan behind this loads at heel strike (the energy row)


@dataclass
class MidsoleDesign:
    """Every dimension in mm. The plan is in (x, z): heel at z ~ 0, toe at
    z ~ 280, medial side at +x. y is up, 0 at the lowest point of the sole."""
    # Outline: disks (cx, cz, r) and a waist capsule (ax, az, bx, bz, r),
    # blended with a smooth min. The capsule sits lateral: a straight outside
    # edge, and the arch curving in on the inside.
    heel: tuple = (-2.0, 42.0, 35.0)
    ball: tuple = (4.0, 188.0, 50.0)
    toe: tuple = (13.0, 238.0, 42.0)
    waist: tuple = (-10.0, 70.0, -10.0, 160.0, 35.0)
    blend: float = 36.0
    # Profile
    heel_stack: float = 34.0      # footbed over the ground, mid-heel
    fore_stack: float = 26.0      # and under the ball: an 8 mm drop
    drop_z: tuple = (60.0, 200.0)
    toe_spring: float = 14.0      # the rocker: the outsole curves up ahead of rocker_z
    rocker_z: float = 175.0
    heel_bevel: float = 8.0       # and behind bevel_z
    bevel_z: float = 50.0
    rim_heel: float = 10.0        # the heel cup: the edge stands this far above the footbed
    rim_fore: float = 3.0         # round the forefoot
    rim_z: tuple = (70.0, 170.0)  # where the rim falls from one to the other
    rim_width: float = 20.0       # it rises over this width, in from the edge
    arch: tuple = (34.0, 118.0, 16.0, 36.0, 9.0)   # medial arch (x, z, sx, sz, height)
    top_skin: float = 1.6
    bottom_skin: float = 2.0
    # Lattice
    cell: float = CELL
    body_mass: float = REFERENCE_MASS_KG
    strain: float = 0.30          # compression of every point under its own peak pressure
    modulus: float = TPU_MODULUS_MPA
    phi_range: tuple = (PHI_MIN, PHI_MAX)
    peaks: tuple = PRESSURE_PEAKS
    base_kpa: float = PRESSURE_BASE_KPA
    # The lengthwise cut (--cut, --render): x = c(z), from cut_x[0] behind
    # cut_z[0] to cut_x[1] ahead of cut_z[1], a smoothstep between. It runs
    # through the heel peak, between the 1st and 2nd metatarsal heads, and
    # through the hallux; the medial side (x > c) is kept.
    cut_x: tuple = (0.0, 31.0)
    cut_z: tuple = (70.0, 250.0)


# ── The formula, twice ───────────────────────────────────────────────────────
# The parameter vector k, by name: `K(name)` in the WGSL below is k[i].
PARAMS = ("heel_x heel_z heel_r ball_x ball_z ball_r toe_x toe_z toe_r "
          "waist_ax waist_az waist_bx waist_bz waist_r blend "
          "heel_stack fore_stack drop_z0 drop_z1 toe_spring rocker_z tip_z heel_bevel bevel_z "
          "rim_heel rim_fore rim_z0 rim_z1 rim_width arch_x arch_z arch_sx arch_sz arch_h "
          "top_skin bottom_skin freq scale phi_min phi_max base_kpa t0 t1 t2 t3 t4 t5 "
          "cut_on cut_x0 cut_x1 cut_z0 cut_z1 cut_norm").split()
IX = {n: i for i, n in enumerate(PARAMS)}
N_FIXED = len(PARAMS)          # then the pressure peaks, 5 numbers each

# The profile's terms are divided by SLOPE, a bound on sqrt(1 + |grad h|^2) over
# the heights h (Tests/test_midsole.py checks it), and the lattice term by
# freq * GYROID_LIP, a bound on |grad G| / freq with the cells following the
# rocker and the threshold's grading: so the field is 1-Lipschitz and the
# tracer can't tunnel. (|G| / |grad G| would be closer to the true distance
# near the surface, but it blows up where grad G is small.)
SLOPE = 1.45
GYROID_LIP = 2.0

_HELPERS = """
fn PFX_smin(a: f32, b: f32, kk: f32) -> f32 {
    let h = max(kk - abs(a - b), 0.0) / kk;
    return min(a, b) - h * h * kk * 0.25;
}
fn PFX_sstep(a: f32, b: f32, x: f32) -> f32 {
    let t = clamp((x - a) / (b - a), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}
fn PFX_disk(q: vec2<f32>, cx: f32, cz: f32, r: f32) -> f32 { return length(q - vec2<f32>(cx, cz)) - r; }
fn PFX_capsule(q: vec2<f32>, a: vec2<f32>, b: vec2<f32>, r: f32) -> f32 {
    let pa = q - a; let ba = b - a;
    let h = clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0);
    return length(pa - ba * h) - r;
}
"""

_WGSL = """
let q = p.xz;
let z = p.z;
var plan = PFX_smin(PFX_disk(q, K(heel_x), K(heel_z), K(heel_r)),
                    PFX_disk(q, K(ball_x), K(ball_z), K(ball_r)), K(blend));
plan = PFX_smin(plan, PFX_disk(q, K(toe_x), K(toe_z), K(toe_r)), K(blend));
let wa = vec2<f32>(K(waist_ax), K(waist_az)); let wb = vec2<f32>(K(waist_bx), K(waist_bz));
plan = PFX_smin(plan, PFX_capsule(q, wa, wb, K(waist_r)), K(blend));

// Profile: the rocker under it, the stack, the heel cup's rim and the arch on top.
let ur = max(z - K(rocker_z), 0.0) / max(K(tip_z) - K(rocker_z), 1.0);
let ub = max(K(bevel_z) - z, 0.0) / K(bevel_z);
let yb = K(toe_spring) * ur * ur + K(heel_bevel) * ub * ub;
let stack = K(fore_stack) + (K(heel_stack) - K(fore_stack)) * (1.0 - PFX_sstep(K(drop_z0), K(drop_z1), z));
let rim = K(rim_fore) + (K(rim_heel) - K(rim_fore)) * (1.0 - PFX_sstep(K(rim_z0), K(rim_z1), z));
let ax = (p.x - K(arch_x)) / K(arch_sx); let az = (z - K(arch_z)) / K(arch_sz);
let yt = yb + stack + rim * (1.0 - PFX_sstep(0.0, K(rim_width), -plan)) + K(arch_h) * exp(-(ax * ax + az * az));
var outer = max(plan, max(yb - p.y, p.y - yt) / SLOPE_K);
if (K(cut_on) > 0.5) {
    outer = max(outer, (K(cut_x0) + (K(cut_x1) - K(cut_x0)) * PFX_sstep(K(cut_z0), K(cut_z1), z) - p.x) * K(cut_norm));
}

// Peak pressure -> solid fraction -> gyroid threshold.
var press = K(base_kpa);
for (var i = 0u; i < NPEAKS; i++) {
    let o = N_FIXEDu + 5u * i;
    let dx = (p.x - k[o]) / k[o + 2u]; let dz = (z - k[o + 1u]) / k[o + 3u];
    press += k[o + 4u] * exp(-0.5 * (dx * dx + dz * dz));
}
let phi = clamp(sqrt(press * K(scale)), K(phi_min), K(phi_max));
let t = ((((K(t0) * phi + K(t1)) * phi + K(t2)) * phi + K(t3)) * phi + K(t4)) * phi + K(t5);

let f = K(freq);
let qa = p.x * f; let qb = (p.y - yb) * f; let qc = z * f;
let sa = sin(qa); let ca = cos(qa); let sb = sin(qb); let cb = cos(qb); let sc = sin(qc); let cc = cos(qc);
let G = sa * cb + sb * cc + sc * ca;
let lattice = (t - G) / (f * GYROID_LIP_K);
let skins = min(p.y - (yb + K(bottom_skin)), (yt - K(top_skin)) - p.y) / SLOPE_K;
return max(outer, min(lattice, skins));
"""


def _wgsl(n_peaks: int) -> str:
    body = re.sub(r"K\((\w+)\)", lambda m: f"k[{IX[m.group(1)]}]", _WGSL)
    return (body.replace("NPEAKS", f"{n_peaks}u").replace("N_FIXEDu", f"{N_FIXED}u")
            .replace("SLOPE_K", f"{SLOPE:.4f}").replace("GYROID_LIP_K", f"{GYROID_LIP:.4f}"))


class _K:
    """k by name, for the NumPy side: K.heel_x is k[IX['heel_x']]."""
    __slots__ = ("k",)

    def __init__(self, k):
        self.k = k

    def __getattr__(self, name):
        return self.k[IX[name]]


def _smin(a, b, kk):
    h = np.maximum(kk - np.abs(a - b), 0.0) / kk
    return np.minimum(a, b) - h * h * kk * 0.25


def _sstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _disk(x, z, cx, cz, r):
    return np.hypot(x - cx, z - cz) - r


def _capsule(x, z, ax, az, bx, bz, r):
    px, pz, bax, baz = x - ax, z - az, bx - ax, bz - az
    h = np.clip((px * bax + pz * baz) / (bax * bax + baz * baz), 0.0, 1.0)
    return np.hypot(px - bax * h, pz - baz * h) - r


def plan_sdf(x, z, k):
    """Signed distance to the sole's outline in plan (numpy)."""
    K = _K(k)
    plan = _smin(_disk(x, z, K.heel_x, K.heel_z, K.heel_r), _disk(x, z, K.ball_x, K.ball_z, K.ball_r), K.blend)
    plan = _smin(plan, _disk(x, z, K.toe_x, K.toe_z, K.toe_r), K.blend)
    return _smin(plan, _capsule(x, z, K.waist_ax, K.waist_az, K.waist_bx, K.waist_bz, K.waist_r), K.blend)


def bottom(z, k):
    """Height of the outsole (the rocker: toe spring and heel bevel), numpy."""
    K = _K(k)
    ur = np.maximum(z - K.rocker_z, 0.0) / max(K.tip_z - K.rocker_z, 1.0)
    ub = np.maximum(K.bevel_z - z, 0.0) / K.bevel_z
    return K.toe_spring * ur * ur + K.heel_bevel * ub * ub


def profile(x, z, plan, k):
    """(bottom, top) heights of the sole at plan points (numpy)."""
    K = _K(k)
    yb = bottom(z, k)
    stack = K.fore_stack + (K.heel_stack - K.fore_stack) * (1.0 - _sstep(K.drop_z0, K.drop_z1, z))
    rim = K.rim_fore + (K.rim_heel - K.rim_fore) * (1.0 - _sstep(K.rim_z0, K.rim_z1, z))
    ax, az = (x - K.arch_x) / K.arch_sx, (z - K.arch_z) / K.arch_sz
    yt = yb + stack + rim * (1.0 - _sstep(0.0, K.rim_width, -plan)) + K.arch_h * np.exp(-(ax * ax + az * az))
    return yb, yt


def cut_line(z, k):
    """x of the lengthwise cut at z (numpy)."""
    K = _K(k)
    return K.cut_x0 + (K.cut_x1 - K.cut_x0) * _sstep(K.cut_z0, K.cut_z1, z)


def pressure(x, z, k):
    """Peak plantar pressure (kPa) at plan points (numpy)."""
    press = np.full(np.shape(x), float(k[IX["base_kpa"]]))
    for i in range((len(k) - N_FIXED) // 5):
        o = N_FIXED + 5 * i
        dx, dz = (x - k[o]) / k[o + 2], (z - k[o + 1]) / k[o + 3]
        press = press + k[o + 4] * np.exp(-0.5 * (dx * dx + dz * dz))
    return press


def solid_fraction(x, z, k):
    K = _K(k)
    return np.clip(np.sqrt(pressure(x, z, k) * K.scale), K.phi_min, K.phi_max)


def threshold(phi, k):
    return np.polyval(np.asarray(k[IX["t0"]:IX["t5"] + 1]), phi)


# The cut face's tint, by solid fraction: pale where the struts are thinnest,
# amber where they are thickest. The sole itself is dark blue TPU.
TPU_COLOUR = (0.10, 0.20, 0.36)
TPU_ROUGHNESS = 0.6
FACE_THIN = (0.80, 0.80, 0.74)
FACE_THICK = (1.00, 0.36, 0.04)
FACE_DEPTH = 2.5               # mm behind the cut face that take the tint


class Midsole(CustomSDF):
    """The midsole: outline, profile, skins and the graded strut gyroid."""
    HELPERS = _HELPERS
    EXACT = False
    LIPSCHITZ = 1.0         # measured (Tests/test_midsole.py)

    def __init__(self, design: MidsoleDesign = None, cut: bool = False, tint_cut: bool = True, **kw):
        super().__init__(**kw)
        self.design = design or MidsoleDesign()
        self.cut = cut              # a live parameter: the WGSL is the same either way
        self.tint_cut = tint_cut
        self.WGSL = _wgsl(len(self.design.peaks))

    def sdf_params(self):
        d = self.design
        scale = (d.body_mass / REFERENCE_MASS_KG) / (d.strain * d.modulus * 1000.0)   # 1/kPa
        slope = 1.5 * abs(d.cut_x[1] - d.cut_x[0]) / (d.cut_z[1] - d.cut_z[0])       # max |c'(z)|
        vals = dict(zip("heel_x heel_z heel_r".split(), d.heel), **dict(zip("ball_x ball_z ball_r".split(), d.ball)),
                    **dict(zip("toe_x toe_z toe_r".split(), d.toe)),
                    **dict(zip("waist_ax waist_az waist_bx waist_bz waist_r".split(), d.waist)),
                    blend=d.blend, heel_stack=d.heel_stack, fore_stack=d.fore_stack,
                    drop_z0=d.drop_z[0], drop_z1=d.drop_z[1], toe_spring=d.toe_spring, rocker_z=d.rocker_z,
                    tip_z=d.toe[1] + d.toe[2], heel_bevel=d.heel_bevel, bevel_z=d.bevel_z,
                    rim_heel=d.rim_heel, rim_fore=d.rim_fore, rim_z0=d.rim_z[0], rim_z1=d.rim_z[1],
                    rim_width=d.rim_width, **dict(zip("arch_x arch_z arch_sx arch_sz arch_h".split(), d.arch)),
                    top_skin=d.top_skin, bottom_skin=d.bottom_skin, freq=2.0 * math.pi / d.cell, scale=scale,
                    phi_min=d.phi_range[0], phi_max=d.phi_range[1], base_kpa=d.base_kpa,
                    **{f"t{i}": c for i, c in enumerate(T_POLY)},
                    cut_on=1.0 if self.cut else 0.0, cut_x0=d.cut_x[0], cut_x1=d.cut_x[1],
                    cut_z0=d.cut_z[0], cut_z1=d.cut_z[1], cut_norm=1.0 / math.sqrt(1.0 + slope * slope))
        return (*(float(vals[n]) for n in PARAMS), *(float(v) for pk in d.peaks for v in pk))

    def sdf_numpy(self, p, k):
        K = _K(k)
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        plan = plan_sdf(x, z, k)
        yb, yt = profile(x, z, plan, k)
        outer = np.maximum(plan, np.maximum(yb - y, y - yt) / SLOPE)
        if K.cut_on > 0.5:
            outer = np.maximum(outer, (cut_line(z, k) - x) * K.cut_norm)
        t = threshold(solid_fraction(x, z, k), k)
        f = K.freq
        a, b, c = x * f, (y - yb) * f, z * f
        sa, ca, sb, cb, sc, cc = np.sin(a), np.cos(a), np.sin(b), np.cos(b), np.sin(c), np.cos(c)
        G = sa * cb + sb * cc + sc * ca
        lattice = (t - G) / (f * GYROID_LIP)
        skins = np.minimum(y - (yb + K.bottom_skin), (yt - K.top_skin) - y) / SLOPE
        return np.maximum(outer, np.minimum(lattice, skins))

    def sdf_bounds(self):
        d = self.design
        ax, az, bx, bz, wr = d.waist
        disks = (d.heel, d.ball, d.toe, (ax, az, wr), (bx, bz, wr))
        m = 0.25 * d.blend + 1.0       # the smooth min bulges out by up to blend / 4
        lo_x = min(cx - r for cx, _, r in disks) - m
        hi_x = max(cx + r for cx, _, r in disks) + m
        lo_z = min(cz - r for _, cz, r in disks) - m
        hi_z = max(cz + r for _, cz, r in disks) + m
        top = max(d.toe_spring, d.heel_bevel) + d.heel_stack + d.rim_heel + d.arch[4] + 1.0
        return (lo_x, -1.0, lo_z), (hi_x, top, hi_z)

    def get_material(self, p):
        """The TPU, with the cut face tinted by the solid fraction drawn
        there (only when the sole is cut and `tint_cut` is on)."""
        if not (self.cut and self.tint_cut):
            return self.material
        k = np.asarray(self.sdf_params(), np.float64)
        x, z = p[:, 0], p[:, 2]
        lo, hi = self.design.phi_range
        u = np.clip((solid_fraction(x, z, k) - lo) / (hi - lo), 0.0, 1.0)[:, None]
        face = np.asarray(FACE_THIN) * (1.0 - u) + np.asarray(FACE_THICK) * u
        behind = (x - cut_line(z, k)) * k[IX["cut_norm"]]          # mm into the kept side
        w = np.clip((FACE_DEPTH - behind) / FACE_DEPTH, 0.0, 1.0)[:, None]
        color = np.asarray(TPU_COLOUR) * (1.0 - w) + face * w
        return replace(self.material, color=color)

    # -- the design, in numbers -------------------------------------------------

    def plan_maps(self, h: float = 1.0):
        """Plan grid (x, z), inside mask, pressure (kPa) and solid fraction."""
        k = np.asarray(self.sdf_params(), np.float64)
        (x0, _, z0), (x1, _, z1) = self.sdf_bounds()
        xs, zs = np.arange(x0, x1, h) + 0.5 * h, np.arange(z0, z1, h) + 0.5 * h
        X, Z = np.meshgrid(xs, zs, indexing="ij")
        inside = plan_sdf(X, Z, k) < 0.0
        return X, Z, inside, pressure(X, Z, k), solid_fraction(X, Z, k)

    def summary(self, samples: int = 400_000, seed: int = 1) -> dict:
        """Footprint, profile, the grading's range and the printed mass (Monte Carlo)."""
        d = self.design
        k = np.asarray(self.sdf_params(), np.float64)
        X, Z, inside, press, phi = self.plan_maps()
        lo, hi = map(np.asarray, self.sdf_bounds())
        P = lo + np.random.default_rng(seed).random((samples, 3)) * (hi - lo)
        vol = float(np.prod(hi - lo)) * float((self.sdf_numpy(P, k) < 0.0).mean())
        xs, zs = X[inside], Z[inside]
        width = lambda z0, z1: float(np.ptp(xs[(zs > z0) & (zs < z1)]))
        z_back, z_tip = float(zs.min()), float(zs.max())
        yb = bottom(np.array([z_back, z_tip]), k)
        return dict(length=z_tip - z_back, heel_width=width(37.0, 47.0), waist_width=width(115.0, 125.0),
                    ball_width=width(183.0, 193.0), toe_spring=float(yb[1]), heel_bevel=float(yb[0]),
                    cup_depth=d.rim_heel, phi_min=float(phi[inside].min()), phi_max=float(phi[inside].max()),
                    p_max=float(press[inside].max()), clamped=float((phi[inside] <= k[IX["phi_min"]] + 1e-9).mean()),
                    volume_cm3=vol / 1000.0, mass_g=vol * TPU_DENSITY)


# ── Against the conventional soles ───────────────────────────────────────────
# Plan points where the test and the report read the strain.
STATIONS = {"heel": (0.0, 42.0), "arch": (12.0, 118.0), "ball": (8.0, 196.0)}


def compare(sole: Midsole, h: float = 1.0) -> dict:
    """The graded sole against a uniform lattice of the same mass, a uniform
    lattice sized for the heel, and an EVA foam sole, all of the same outline
    and stack under the same pressure map. Integrated over the plan on an
    `h` mm grid: each point is a column of core between the two skins (the
    whole stack, for EVA) that compresses linearly until it bottoms out."""
    d = sole.design
    k = np.asarray(sole.sdf_params(), np.float64)
    X, Z, inside, press, phi = sole.plan_maps(h=h)
    plan = plan_sdf(X, Z, k)
    yb, yt = profile(X, Z, plan, k)
    m = inside
    stack = np.maximum(yt - yb, 0.0)[m]
    core = np.maximum(yt - yb - d.top_skin - d.bottom_skin, 0.0)[m]
    load = (press * d.body_mass / REFERENCE_MASS_KG)[m]          # kPa, the runner's own
    phi, zm = phi[m], Z[m]
    area = h * h
    es = d.modulus * 1000.0                                      # kPa
    skins = float(m.sum()) * area * (d.top_skin + d.bottom_skin) * TPU_DENSITY
    loaded = load > 100.0                                        # under the foot's load, not the arch rim
    heel = zm < HEEL_STRIKE_Z
    at = {name: np.argmin((X[m] - x) ** 2 + (Z[m] - z) ** 2) for name, (x, z) in STATIONS.items()}

    def sole_row(modulus, rel, thick, mass):
        modulus, rel = np.broadcast_to(modulus, load.shape), np.broadcast_to(rel, load.shape)
        linear = load / modulus                                  # strain if it never bottomed out
        dens = 1.0 - DENSIFICATION * rel                         # where it does
        strain = np.minimum(linear, dens)
        reserve = dens / linear                                  # x its peak load it carries before bottoming
        energy = 0.5 * np.minimum(load, modulus * dens) * strain * thick * area * 1e-6   # J (kPa mm^3 = 1e-6 J)
        return dict(mass_g=mass, **{f"strain_{n}": float(strain[i]) for n, i in at.items()},
                    strain_max=float(strain.max()), sink_heel_mm=float(strain[at["heel"]] * thick[at["heel"]]),
                    reserve_heel=float(reserve[at["heel"]]), reserve_ball=float(reserve[at["ball"]]),
                    reserve_min=float(reserve.min()), bottomed=float((linear >= dens).mean()),
                    energy_heel_j=float(energy[heel].sum()),
                    spread=float(strain[loaded].max() / strain[loaded].min()))

    def lattice(ph):
        ph = np.broadcast_to(ph, load.shape)
        return sole_row(es * ph * ph, ph, core, skins + float((ph * core).sum()) * area * TPU_DENSITY)

    phi_same = float((phi * core).sum() / core.sum())
    phi_sized = float(phi.max())
    e_eva = float(load.max()) / d.strain                         # kPa: the peak sinks by the target strain
    eva = sole_row(e_eva, EVA_DENSITY / EVA_SOLID_DENSITY, stack, float(stack.sum()) * area * EVA_DENSITY)
    r = dict(graded=lattice(phi), same_mass=lattice(phi_same), sized=lattice(phi_sized), eva=eva,
             phi_same=phi_same, phi_sized=phi_sized, eva_modulus_mpa=e_eva / 1000.0)
    r["reserve_ratio"] = r["graded"]["reserve_heel"] / r["same_mass"]["reserve_heel"]
    r["sized_mass_ratio"] = r["sized"]["mass_g"] / r["graded"]["mass_g"]
    r["eva_energy_ratio"] = r["graded"]["energy_heel_j"] / r["eva"]["energy_heel_j"]
    return r


def print_compare(sole: Midsole) -> dict:
    r = compare(sole)
    cols = ("graded", "same_mass", "sized", "eva")
    head = ("graded", f"uniform {r['phi_same']:.2f}", f"uniform {r['phi_sized']:.2f}",
            f"EVA {r['eva_modulus_mpa']:.1f} MPa")
    row = "    {:<34}" + "{:>15}" * 4
    print("\n  Against soles of the same outline and stack, under the same pressure map:")
    print(row.format("", *head))
    for label, key, fmt, scale in (("mass (g)", "mass_g", "{:.0f}", 1.0),
                                   ("peak strain", "strain_max", "{:.2f}", 1.0),
                                   ("strain under the heel", "strain_heel", "{:.2f}", 1.0),
                                   ("strain under the ball", "strain_ball", "{:.2f}", 1.0),
                                   ("strain under the arch", "strain_arch", "{:.2f}", 1.0),
                                   ("heel sinks (mm)", "sink_heel_mm", "{:.1f}", 1.0),
                                   ("load to bottom out, heel (x peak)", "reserve_heel", "{:.2f}", 1.0),
                                   ("load to bottom out, ball (x peak)", "reserve_ball", "{:.2f}", 1.0),
                                   ("plan bottomed out (%)", "bottomed", "{:.1f}", 100.0),
                                   ("energy stored, heel strike (J)", "energy_heel_j", "{:.2f}", 1.0),
                                   ("strain spread, loaded area", "spread", "{:.1f}x", 1.0)):
        print(row.format(label, *(fmt.format(r[c][key] * scale) for c in cols)))
    g, u = r["graded"], r["same_mass"]
    print(f"    At the same mass the graded heel carries {g['reserve_heel']:.1f}x the runner's peak load before it "
          f"bottoms out, the uniform lattice {u['reserve_heel']:.2f}x; {r['reserve_ratio']:.1f}x the margin. "
          f"A uniform lattice that doesn't bottom out is {r['sized_mass_ratio']:.1f}x the mass. EVA is lighter "
          f"but sinks {r['eva']['spread']:.1f}x unevenly; at heel strike the graded sole stores "
          f"{r['eva_energy_ratio']:.1f}x its energy.")
    return r


# ── A measured pressure map ──────────────────────────────────────────────────

def read_pressure_csv(path):
    """A pressure-plate grid: first row x (mm), first column z (mm), cells kPa."""
    a = np.genfromtxt(path, delimiter=",")
    return a[0, 1:], a[1:, 0], a[1:, 1:].T          # xs, zs, P[x, z]


def fit_pressure(xs, zs, grid, seeds=PRESSURE_PEAKS):
    """Fit `base + sum of Gaussians` (the shader's form) to a pressure grid,
    started from `seeds`. Returns (peaks, base_kpa, rms_kpa)."""
    from scipy.optimize import least_squares
    X, Z = np.meshgrid(xs, zs, indexing="ij")
    x, z, g = X.ravel(), Z.ravel(), np.asarray(grid, np.float64).ravel()
    ok = np.isfinite(g)
    x, z, g = x[ok], z[ok], g[ok]

    def model(v):
        out = np.full(x.shape, v[0])
        for o in range(1, len(v), 5):
            cx, cz, sx, sz, pk = v[o:o + 5]
            out += pk * np.exp(-0.5 * (((x - cx) / sx) ** 2 + ((z - cz) / sz) ** 2))
        return out

    v0 = np.concatenate([[max(float(np.percentile(g, 10)), 0.0)], np.ravel(seeds)])
    lo = np.concatenate([[0.0], np.tile([-np.inf, -np.inf, 4.0, 4.0, 0.0], len(seeds))])
    fit = least_squares(lambda v: model(v) - g, v0, bounds=(lo, np.inf))
    v = fit.x
    peaks = tuple(tuple(float(c) for c in v[o:o + 5]) for o in range(1, len(v), 5))
    return peaks, float(v[0]), float(np.sqrt(np.mean(fit.fun ** 2)))


# ── Scene ────────────────────────────────────────────────────────────────────

def build_midsole(cut: bool = False, **design) -> Midsole:
    sole = Midsole(MidsoleDesign(**design), cut=cut, name="Midsole",
                   info={"role": "Graded strut-gyroid midsole, TPU"})
    sole.material = Material(color=TPU_COLOUR, alpha=1.0, metallic=0.0, roughness=TPU_ROUGHNESS, ior=1.5)
    return sole


def print_design(sole: Midsole) -> None:
    s = sole.summary()
    d = sole.design
    print(f"  Midsole, right foot: {s['length']:.0f} mm long, {s['ball_width']:.0f} mm across the ball, "
          f"{s['waist_width']:.0f} at the waist, {s['heel_width']:.0f} at the heel")
    print(f"  Stack {d.heel_stack:g}/{d.fore_stack:g} mm, a heel cup {s['cup_depth']:g} mm deep, a "
          f"{d.arch[4]:g} mm medial arch; rocker: {s['toe_spring']:.0f} mm toe spring, "
          f"{s['heel_bevel']:.0f} mm heel bevel")
    print(f"  Grading for a {d.body_mass:g} kg runner at {100 * d.strain:.0f}% strain: peak pressure "
          f"{s['p_max']:.0f} kPa, solid fraction {s['phi_min']:.2f}-{s['phi_max']:.2f} "
          f"({100 * s['clamped']:.0f}% of the plan at the printable minimum)")
    print(f"  {s['volume_cm3']:.0f} cm^3 of TPU, about {s['mass_g']:.0f} g" + (" (the part left by the cut)"
                                                                              if sole.cut else ""))


def build_midsole_scene(*, res=(1280, 720), show_controls=False, headless=False, theme="Classic",
                        cut=False, report=True, **design) -> Scene:
    sole = build_midsole(cut=cut, **design)
    if report:
        print_design(sole)
        print_compare(build_midsole(**design) if cut else sole)
    (x0, y0, z0), (x1, y1, z1) = sole.sdf_bounds()
    cx, cz = 0.5 * (x0 + x1), 0.5 * (z0 + z1)
    build_volume = BuildVolume(center=[cx, 0.5 * (y1 - 1.0), cz], size=[x1 - x0 + 20.0, y1 + 10.0, z1 - z0 + 20.0],
                               shape="box", self_supporting_angle_deg=45.0)
    # From the lateral side, a little above and in front: the open lattice
    # down the side, the heel cup and the arch (or the cut face).
    camera = Camera(pos=(cx - 240.0, 150.0, cz + 120.0), target=(cx, 18.0, cz + 10.0))
    return Scene(name="Graded Lattice Midsole", res=res, camera=camera, build_volume=build_volume,
                 theme=theme, show_controls=show_controls, objects=[sole], rt_enabled=False,
                 headless=headless)


def render_camera(sole: Midsole) -> Camera:
    """Three-quarter view of the cut face from the lateral side, above and a
    little ahead of the heel, so the heel cup and the arch wall show behind it."""
    (x0, y0, z0), (x1, y1, z1) = sole.sdf_bounds()
    cz = 0.5 * (z0 + z1)
    return Camera(pos=(-240.0, 240.0, cz - 114.0), target=(16.0, 6.0, cz - 12.0))


def render(path, quick=False, **design):
    """A headless path-traced picture: the sole cut lengthwise along the
    pressure peaks, its cut face tinted by solid fraction."""
    res, spp = ((800, 500), 24) if quick else ((1600, 1000), 256)
    sole = build_midsole(cut=True, **design)
    print_design(sole)
    scene = Scene(name="Graded Lattice Midsole", res=res, camera=render_camera(sole), objects=[sole],
                  headless=True, build_volume=None, background_color=(0.02, 0.02, 0.03), use_gradient=False,
                  rt_enabled=False)
    scene.show_bbox = False
    scene.show_floor = False
    scene.set_skylight(color=(0.8, 0.85, 0.9), intensity=0.35)
    scene.set_sun_lighting(direction=(0.6, 0.75, -0.3), color=(1.0, 0.97, 0.92), intensity=3.0)
    scene.render_mode = "full"            # bounced light (the window opens in "low")
    scene.save_image(path, samples=spp, bounces=4)
    print(f"  wrote {path}")
    return scene


def _design_args(args) -> dict:
    """--pressure grid.csv: a measured map, fitted, taken as the runner's own."""
    if "--pressure" not in args:
        return {}
    xs, zs, grid = read_pressure_csv(args[args.index("--pressure") + 1])
    peaks, base, rms = fit_pressure(xs, zs, grid)
    print(f"  Pressure map: {len(zs)} x {len(xs)} grid, peak {np.nanmax(grid):.0f} kPa, fitted with "
          f"{len(peaks)} Gaussians to {rms:.1f} kPa RMS")
    return dict(peaks=peaks, base_kpa=base, body_mass=REFERENCE_MASS_KG)   # no rescaling


if __name__ == "__main__":
    args = sys.argv[1:]
    design = _design_args(args)
    if "--compare" in args:
        sole = build_midsole(**design)
        print_design(sole)
        print_compare(sole)
    elif "--render" in args:
        render(args[args.index("--render") + 1], quick="--quick" in args, **design)
    else:
        build_midsole_scene(show_controls=True, cut="--cut" in args, **design).start()
