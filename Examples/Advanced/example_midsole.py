"""
Graded Lattice Midsole
======================
A running-shoe midsole (right foot, about US men's 9) whose core is one gyroid
lattice, stiff where the foot presses hard and soft where it doesn't. A thin
footbed skin on top and an outsole skin underneath hold it together; round
the sides the lattice is open.

The lattice is graded from a plantar pressure map: the peak pressure each
part of the sole sees over a running stride (heel strike, then the metatarsal
heads and the big toe at push-off). Each point is given the solid fraction
that makes it compress by the same strain under its own peak pressure, so
the heel and the ball of the foot get thick struts and the arch thin ones,
and the whole sole sinks evenly instead of bottoming out under the heel.

How the grading is worked out
-----------------------------
    pressure p(x, z)   a sum of Gaussians: heel, lateral midfoot, the five
                       metatarsal heads in three groups, hallux, lesser toes,
                       on a light baseline. Shaped like published plantar
                       maps of running, scaled with body mass. Illustrative,
                       not measured data: swap in a real pressure-plate scan.
    stiffness          a strut (network) gyroid is bending-dominated:
                       E / E_s ~ phi^2 (Gibson-Ashby, C = 1, assumed).
    solid fraction     phi = sqrt(p / (strain * E_s)), clamped to
                       [PHI_MIN, PHI_MAX]. PHI_MIN keeps the thinnest strut
                       printable (1.3 mm at 8 mm cells).
    threshold          the lattice is solid where G > t(phi), G the gyroid;
                       t(phi) is a polynomial fitted to the gyroid's own
                       value distribution, so the solid fraction drawn is the
                       one asked for (Tests/test_midsole.py checks it).

The cells follow the bottom of the sole (they ride up the toe spring with it).
The shape and the grading are one `CustomSDF`, written in WGSL for the GPU
and in NumPy for everything else; the numbers it reads are live parameters,
so a different body mass or target strain redraws without recompiling.

Printing
--------
SLS or MJF in TPU (assumed E_s = 12 MPa, a soft 85A grade; 1.2 g/cm3), heel
down. The strut gyroid is self-supporting at any angle; powder drains out of
the open sides.

Run:
    python Examples/Advanced/example_midsole.py
    python Examples/Advanced/example_midsole.py --cut      # lateral half cut away
"""

import math
import sys
from dataclasses import dataclass

import numpy as np
import taichi as ti

from fluidform.custom_sdf import CustomSDF
from fluidform.geometry_object import Material
from fluidform.scene_renderer import BuildVolume, Camera, Scene

# ── Material and load ────────────────────────────────────────────────────────
TPU_MODULUS_MPA = 12.0        # soft TPU (Shore ~85A), assumed
TPU_DENSITY = 1.2e-3          # g / mm^3
REFERENCE_MASS_KG = 75.0      # the pressure map below is for this runner

PHI_MIN, PHI_MAX = 0.10, 0.34
CELL = 8.0                    # gyroid cell (mm)

# t(phi) for a strut gyroid, solid where G > t: fitted to the quantiles of G
# sampled uniformly over a cell (max error 5e-4 on phi in [0.04, 0.5]).
T_POLY = (6.599001622892993, -10.752681477054907, 7.493099604459064,
          -3.1090990011209807, -2.2877355253440586, 1.4515589564632103)

# Peak plantar pressure over a running stride (kPa), as Gaussians
# (x, z, sigma_x, sigma_z, peak). x across the foot (medial is -x), z from
# the back of the heel. The heel at strike, the metatarsal heads and hallux at
# push-off; the arch barely touches.
PRESSURE_BASE_KPA = 25.0
PRESSURE_PEAKS = (
    (0.0, 42.0, 19.0, 24.0, 330.0),       # heel
    (20.0, 118.0, 13.0, 32.0, 70.0),      # lateral midfoot
    (-30.0, 190.0, 13.0, 14.0, 240.0),    # 1st metatarsal head
    (-8.0, 198.0, 13.0, 14.0, 290.0),     # 2nd-3rd
    (19.0, 184.0, 13.0, 14.0, 170.0),     # 4th-5th
    (-31.0, 250.0, 12.0, 13.0, 260.0),    # hallux
    (4.0, 244.0, 18.0, 10.0, 100.0),      # lesser toes
)


@dataclass
class MidsoleDesign:
    """Every dimension in mm. The plan is in (x, z): heel at z ~ 0, toe at
    z ~ 285, medial side at -x. y is up, 0 at the lowest point of the sole."""
    # Plan: disks (cx, cz, r) blended with a smooth min, and a waist capsule.
    heel: tuple = (0.0, 40.0, 34.0)
    ball: tuple = (-4.0, 192.0, 52.0)
    toe: tuple = (-14.0, 238.0, 42.0)
    waist: tuple = (10.0, 45.0, 16.0, 180.0, 31.0)   # capsule (ax, az, bx, bz, r), set lateral: a straight
                                                     # outside edge and the arch curving in on the inside
    blend: float = 28.0
    # Profile
    heel_stack: float = 34.0
    fore_stack: float = 26.0      # 8 mm drop
    drop_z: tuple = (60.0, 200.0)
    toe_spring: float = 12.0
    rocker_z: float = 185.0
    heel_bevel: float = 4.0
    bevel_z: float = 35.0
    rim: float = 4.0              # the footbed's edge stands this much above its centre
    rim_width: float = 14.0
    arch: tuple = (-30.0, 120.0, 18.0, 35.0, 5.0)   # medial arch support (x, z, sx, sz, height)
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


# ── The formula, twice ───────────────────────────────────────────────────────
# Param layout (k): see Midsole.sdf_params.
#  0-2 heel (cx, cz, r)   3-5 ball   6-8 toe   9 waist r   10 blend
# 11 heel stack 12 fore stack 13-14 drop z0, z1 15 toe spring 16 rocker z
# 17 heel bevel 18 bevel z 19 rim 20 rim width 21-25 arch (x, z, sx, sz, h)
# 26 top skin 27 bottom skin 28 gyroid frequency 29 pressure scale
#    (1 / (strain * E_s), with the body-mass factor, in 1/kPa) 30 phi min
# 31 phi max 32 base kPa 33-38 T_POLY 39-42 waist capsule ends 43.. peaks (5 each)
N_FIXED = 43
SLOPE = 1.25        # bound on |grad| of the profile's height terms (the test checks it)
# |grad G| <= sqrt(3) for the unit gyroid; dividing by a constant just above it keeps the
# lattice term 1-Lipschitz everywhere (with the small slope the threshold grading and the
# toe spring add). A first-order |G| / |grad G| would be closer to the true distance near
# the surface but blows up where grad G is small, and the tracer tunnels.
GYROID_LIP = 1.85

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
var plan = PFX_smin(PFX_disk(q, k[0], k[1], k[2]), PFX_disk(q, k[3], k[4], k[5]), k[10]);
plan = PFX_smin(plan, PFX_disk(q, k[6], k[7], k[8]), k[10]);
plan = PFX_smin(plan, PFX_capsule(q, vec2<f32>(k[39], k[40]), vec2<f32>(k[41], k[42]), k[9]), k[10]);

let z = p.z;
let ur = max(z - k[16], 0.0) / max(k[7] + k[8] - k[16], 1.0);
let ub = max(k[18] - z, 0.0) / k[18];
let yb = k[15] * ur * ur + k[17] * ub * ub;
let stack = k[12] + (k[11] - k[12]) * (1.0 - PFX_sstep(k[13], k[14], z));
let ax = (p.x - k[21]) / k[23]; let az = (z - k[22]) / k[24];
let yt = yb + stack - k[19] * PFX_sstep(0.0, k[20], -plan) + k[25] * exp(-(ax * ax + az * az));
let outer = max(plan, max(yb - p.y, p.y - yt) / SLOPE_K);

// Peak pressure -> solid fraction -> gyroid threshold.
var press = k[32];
for (var i = 0u; i < NPEAKS; i++) {
    let o = 43u + 5u * i;
    let dx = (p.x - k[o]) / k[o + 2u]; let dz = (z - k[o + 1u]) / k[o + 3u];
    press += k[o + 4u] * exp(-0.5 * (dx * dx + dz * dz));
}
let phi = clamp(sqrt(press * k[29]), k[30], k[31]);
let t = ((((k[33] * phi + k[34]) * phi + k[35]) * phi + k[36]) * phi + k[37]) * phi + k[38];

let f = k[28];
let qa = p.x * f; let qb = (p.y - yb) * f; let qc = z * f;
let sa = sin(qa); let ca = cos(qa); let sb = sin(qb); let cb = cos(qb); let sc = sin(qc); let cc = cos(qc);
let G = sa * cb + sb * cc + sc * ca;
let lattice = (t - G) / (f * GYROID_LIP_K);
let skins = min(p.y - (yb + k[27]), (yt - k[26]) - p.y) / SLOPE_K;
return max(outer, min(lattice, skins));
"""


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
    plan = _smin(_disk(x, z, k[0], k[1], k[2]), _disk(x, z, k[3], k[4], k[5]), k[10])
    plan = _smin(plan, _disk(x, z, k[6], k[7], k[8]), k[10])
    return _smin(plan, _capsule(x, z, k[39], k[40], k[41], k[42], k[9]), k[10])


def profile(x, z, plan, k):
    """(bottom, top) heights of the sole at plan points (numpy)."""
    ur = np.maximum(z - k[16], 0.0) / max(k[7] + k[8] - k[16], 1.0)
    ub = np.maximum(k[18] - z, 0.0) / k[18]
    yb = k[15] * ur * ur + k[17] * ub * ub
    stack = k[12] + (k[11] - k[12]) * (1.0 - _sstep(k[13], k[14], z))
    ax, az = (x - k[21]) / k[23], (z - k[22]) / k[24]
    yt = yb + stack - k[19] * _sstep(0.0, k[20], -plan) + k[25] * np.exp(-(ax * ax + az * az))
    return yb, yt


def pressure(x, z, k):
    """Peak plantar pressure (kPa) at plan points (numpy)."""
    press = np.full(np.shape(x), float(k[32]))
    for i in range((len(k) - N_FIXED) // 5):
        o = N_FIXED + 5 * i
        dx, dz = (x - k[o]) / k[o + 2], (z - k[o + 1]) / k[o + 3]
        press = press + k[o + 4] * np.exp(-0.5 * (dx * dx + dz * dz))
    return press


def solid_fraction(x, z, k):
    return np.clip(np.sqrt(pressure(x, z, k) * k[29]), k[30], k[31])


def threshold(phi, k):
    return np.polyval(np.asarray(k[33:39]), phi)


class Midsole(CustomSDF):
    """The midsole: outline, profile, skins and the graded strut gyroid."""
    HELPERS = _HELPERS
    EXACT = False
    LIPSCHITZ = 1.0         # measured (Tests/test_midsole.py)

    def __init__(self, design: MidsoleDesign = None, cut: bool = False, **kw):
        super().__init__(**kw)
        self.design = design or MidsoleDesign()
        self.cut = cut
        self.WGSL = (_WGSL.replace("NPEAKS", f"{len(self.design.peaks)}u")
                     .replace("SLOPE_K", f"{SLOPE:.4f}").replace("GYROID_LIP_K", f"{GYROID_LIP:.4f}"))
        if cut:      # the lateral half (x > 0) cut away, to show the grading in section
            self.WGSL = self.WGSL.replace("return max(outer, min(lattice, skins));",
                                          "return max(max(outer, p.x), min(lattice, skins));")

    def sdf_params(self):
        d = self.design
        scale = (d.body_mass / REFERENCE_MASS_KG) / (d.strain * d.modulus * 1000.0)   # 1/kPa
        return (*d.heel, *d.ball, *d.toe, d.waist[4], d.blend,
                d.heel_stack, d.fore_stack, *d.drop_z, d.toe_spring, d.rocker_z, d.heel_bevel, d.bevel_z,
                d.rim, d.rim_width, *d.arch, d.top_skin, d.bottom_skin,
                2.0 * math.pi / d.cell, scale, d.phi_range[0], d.phi_range[1], d.base_kpa,
                *T_POLY, *d.waist[:4], *(v for pk in d.peaks for v in pk))

    def sdf_numpy(self, p, k):
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        plan = plan_sdf(x, z, k)
        yb, yt = profile(x, z, plan, k)
        outer = np.maximum(plan, np.maximum(yb - y, y - yt) / SLOPE)
        if self.cut:
            outer = np.maximum(outer, x)
        t = threshold(solid_fraction(x, z, k), k)
        f = k[28]
        a, b, c = x * f, (y - yb) * f, z * f
        sa, ca, sb, cb, sc, cc = np.sin(a), np.cos(a), np.sin(b), np.cos(b), np.sin(c), np.cos(c)
        G = sa * cb + sb * cc + sc * ca
        lattice = (t - G) / (f * GYROID_LIP)
        skins = np.minimum(y - (yb + k[27]), (yt - k[26]) - y) / SLOPE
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
        top = d.toe_spring + d.heel_bevel + d.heel_stack + d.arch[4] + 1.0
        return (lo_x, -1.0, lo_z), (hi_x, top, hi_z)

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
        """Footprint size, the grading's range and the printed mass (Monte Carlo)."""
        k = np.asarray(self.sdf_params(), np.float64)
        X, Z, inside, press, phi = self.plan_maps()
        lo, hi = map(np.asarray, self.sdf_bounds())
        P = lo + np.random.default_rng(seed).random((samples, 3)) * (hi - lo)
        vol = float(np.prod(hi - lo)) * float((self.sdf_numpy(P, k) < 0.0).mean())
        xs, zs = X[inside], Z[inside]
        width = lambda z0, z1: float(np.ptp(xs[(zs > z0) & (zs < z1)]))
        return dict(length=float(np.ptp(zs)), heel_width=width(35.0, 45.0), ball_width=width(185.0, 195.0),
                    phi_min=float(phi[inside].min()), phi_max=float(phi[inside].max()),
                    p_max=float(press[inside].max()), clamped=float((phi[inside] <= k[30] + 1e-9).mean()),
                    volume_cm3=vol / 1000.0, mass_g=vol * TPU_DENSITY)


# ── Scene ────────────────────────────────────────────────────────────────────
TPU_COLOUR = (0.95, 0.42, 0.18)


def build_midsole(cut: bool = False, **design) -> Midsole:
    sole = Midsole(MidsoleDesign(**design), cut=cut, name="Midsole",
                   info={"role": "Graded strut-gyroid midsole, TPU"})
    sole.material = Material(color=ti.Vector(list(TPU_COLOUR)), alpha=1.0, metallic=0.0, roughness=0.55, ior=1.5)
    return sole


def print_design(sole: Midsole) -> None:
    s = sole.summary()
    d = sole.design
    print(f"  Midsole: {s['length']:.0f} mm long, {s['ball_width']:.0f} mm across the ball, "
          f"{s['heel_width']:.0f} mm at the heel; {d.heel_stack:g}/{d.fore_stack:g} mm stack")
    print(f"  Grading for a {d.body_mass:g} kg runner at {100 * d.strain:.0f}% strain: peak pressure "
          f"{s['p_max']:.0f} kPa, solid fraction {s['phi_min']:.2f}-{s['phi_max']:.2f} "
          f"({100 * s['clamped']:.0f}% of the plan at the printable minimum)")
    print(f"  {s['volume_cm3']:.0f} cm^3 of TPU, about {s['mass_g']:.0f} g")


def build_midsole_scene(*, res=(1280, 720), show_controls=False, headless=False, theme="Classic",
                        cut=False, **design) -> Scene:
    sole = build_midsole(cut=cut, **design)
    print_design(sole)
    (x0, y0, z0), (x1, y1, z1) = sole.sdf_bounds()
    cx, cz = 0.5 * (x0 + x1), 0.5 * (z0 + z1)
    build_volume = BuildVolume(center=[cx, 0.5 * (y1 - 1.0), cz], size=[x1 - x0 + 20.0, y1 + 10.0, z1 - z0 + 20.0],
                               shape="box", self_supporting_angle_deg=45.0)
    # From the lateral side and a little in front, where the open lattice (or the cut) shows.
    camera = Camera(pos=(cx + 240.0, 105.0, cz + 140.0), target=(cx, 14.0, cz + 10.0))
    return Scene(name="Graded Lattice Midsole", res=res, camera=camera, build_volume=build_volume,
                 theme=theme, show_controls=show_controls, objects=[sole], rt_enabled=False,
                 headless=headless)


if __name__ == "__main__":
    build_midsole_scene(show_controls=True, cut="--cut" in sys.argv).start()
