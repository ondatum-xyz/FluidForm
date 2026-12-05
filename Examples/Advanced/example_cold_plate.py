"""
Lattice Cold Plate
==================
A printed copper liquid cold plate for a 300 W accelerator package: a
60 x 60 x 8 mm plate whose 4 mm coolant cavity is filled with a skeletal
gyroid, with an open plenum along each side and a G1/8-style port boss at
each end. Water crosses the lattice from the inlet plenum to the outlet
plenum; the lattice walls tie the base to the lid, so every wall is a fin
fed from both faces.

The lattice is graded towards the hot spot: over the die (a 40 x 40 mm
footprint) the walls are thicker, where conduction along the fin limits how
much of its area works, and towards the edges they thin out to open the
channels and cut the pressure drop.

How it's modelled
-----------------
The lattice is a porous medium whose porosity and wetted area per volume
come from `analyse_lattice` (lattice metrology) on each zone's gyroid:

    heat transfer   Wakao & Kaguei, Nu_p = 2 + 1.1 Re_p^0.6 Pr^(1/3),
                    d_p = 6 (1 - eps) / a_v (as the heat-exchanger example)
    pressure        Ergun
    fin efficiency  the lattice as a porous fin between base and lid,
                    tanh(mH)/(mH) with m = sqrt(h a_v / k_eff),
                    k_eff = k_s (1 - eps) / 3 (an isotropic network)
    coolant         effectiveness-NTU, q = m cp (1 - exp(-NTU)) dT_in

The baseline is a skived-fin plate in the same envelope (0.4 mm copper fins
on a 0.8 mm pitch, 4 mm tall, the channels running inlet to outlet):
laminar rectangular ducts, Nu and f Re from Shah & London for the channel
aspect ratio, and the same fin and coolant model with straight fins.
Entry and header losses are left out of both.

These are reduced-order estimates for comparing designs, not a validation:
issue #308 tracks checking them against CFD. Run with --report.

Numbers and assumptions
-----------------------
    load        300 W over the 40 x 40 mm die, base 2 mm copper
    coolant     water, 1.0 L/min, in at 30 C (rho 996, mu 0.798 mPa s,
                k 0.615 W/m K, cp 4178 J/kg K, Pr 5.42)
    copper      k = 350 W/m K (L-PBF Cu, below wrought 390)

Printing
--------
Laser powder bed fusion in copper, base down. The gyroid is self-supporting;
the lid over the plenums is a 4 mm bridge (print the plenums' roofs at 45
deg or accept the dross). The two plenums and the port bores let the powder
out; the report checks the smallest pore against a 0.5 mm powder-removal
limit and the median strut against 0.3 mm.

Run
---
    python Examples/Advanced/example_cold_plate.py                  # interactive
    python Examples/Advanced/example_cold_plate.py --report         # thermal and hydraulic report
    python Examples/Advanced/example_cold_plate.py --render out.png [--quick]
    python Examples/Advanced/example_cold_plate.py --stl plate.stl  # with a build record beside it
    python Examples/Advanced/example_cold_plate.py --3mf plate.3mf  # print resolution, with a build record

--3mf samples every 0.1 mm and simplifies to 0.01 mm (about six minutes):
1.5 million triangles, a 16 MB file, watertight, where the unsimplified
mesh is 9.6 million (an 87 MB 3MF, about 480 MB as STL). On struts 0.3 mm
across, a 0.1 mm grid puts the surface within about 0.01 mm, a third of an
L-PBF layer.
"""

import math
import sys
from dataclasses import dataclass

import numpy as np

from fluidform import (BuildVolume, Box, Camera, Cylinder, Gyroid, MarchingCubes, Material, RoundedBox,
                       Scene, analyse_lattice)

# ── Design ──────────────────────────────────────────────────────────────────

PLATE_HALF = (30.0, 4.0, 30.0)       # 60 x 8 x 60 mm, y = 0..8
PLATE_CENTER = (0.0, 4.0, 0.0)
BASE = 2.0                           # mm, floor (die side) and lid thickness
CAVITY_H = 4.0                       # mm, coolant height (y = 2..6)
LATTICE_HALF = (22.0, 26.0)          # lattice region: 44 mm along the flow (x), 52 across (z)
PLENUM = 4.0                         # mm, open plenum width each side
PORT_BORE = 2.5                      # mm radius
PORT_BOSS = 4.5                      # mm radius
PORT_LENGTH = 6.0                    # mm the boss stands out

PERIOD = 2.5                         # mm, gyroid cell
HOT_RADIUS = 14.0                    # mm, the zone over the die
# zone -> target porosity: thicker walls over the die, thinner outside
ZONES = {"over die": 0.58, "outer": 0.66}

DIE = 40.0                           # mm square
LOAD = 300.0                         # W
FLOW_LPM = 1.0
T_IN = 30.0

WATER = dict(rho=996.0, mu=0.798e-3, k=0.615, cp=4178.0, pr=5.42)
K_CU = 350.0

# skived-fin baseline
FIN_T, FIN_PITCH = 0.4e-3, 0.8e-3

COPPER = Material(color=(0.85, 0.48, 0.32), alpha=1.0, metallic=1.0, roughness=0.32, ior=1.5)
CHIP = Material(color=(0.08, 0.10, 0.09), alpha=1.0, metallic=0.0, roughness=0.6, ior=1.5)


# ── Sizing ──────────────────────────────────────────────────────────────────

def thickness_for_porosity(porosity: float, period: float = PERIOD) -> float:
    """Level-set thickness of a skeletal gyroid with this porosity."""
    pts = np.random.default_rng(3).uniform(0.0, period, size=(40000, 3))
    lo, hi = 0.0, 1.5
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        solid = float((Gyroid(period=period, thickness=mid).evaluate(pts) < 0.0).mean())
        lo, hi = (mid, hi) if solid < 1.0 - porosity else (lo, mid)
    return 0.5 * (lo + hi)


# ── Parts ───────────────────────────────────────────────────────────────────

@dataclass
class Plate:
    objects: list            # printed parts
    chip: object             # the package under the plate (not printed)
    thickness: dict          # zone -> gyroid thickness


def _cy():
    return BASE + 0.5 * CAVITY_H


def build_plate(cut: bool = False) -> Plate:
    """The plate: housing with plenums and ports, two lattice zones, and the
    chip package under it. With ``cut`` the lid is removed so the lattice
    shows."""
    cx, _, cz = PLATE_CENTER
    cy = _cy()
    lx, lz = LATTICE_HALF
    thickness = {name: thickness_for_porosity(p) for name, p in ZONES.items()}

    housing = RoundedBox(center=PLATE_CENTER, bounds=PLATE_HALF, radius=1.5, name="Housing")
    x_port = PLATE_HALF[0] + 0.5 * PORT_LENGTH
    turn_x = (0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5))      # cylinder axis along x
    for sx in (-1, 1):
        housing.union(Cylinder(radius=PORT_BOSS, height=PORT_LENGTH + 2.0, center=(sx * x_port, cy, cz),
                               orientation=turn_x), k=0.8)
    cavity = Box(center=(cx, cy, cz), bounds=(lx + PLENUM, 0.5 * CAVITY_H, lz))
    housing.subtraction(cavity, k=0)
    for sx in (-1, 1):
        housing.subtraction(Cylinder(radius=PORT_BORE, height=2 * PORT_LENGTH + 8.0,
                                     center=(sx * (x_port + 2.0), cy, cz), orientation=turn_x), k=0)

    region = lambda: Box(center=(cx, cy, cz), bounds=(lx, 0.5 * CAVITY_H, lz))        # noqa: E731
    hot = lambda: Cylinder(radius=HOT_RADIUS, height=CAVITY_H, center=(cx, cy, cz))  # noqa: E731
    gyroid = lambda t: Gyroid(period=PERIOD, thickness=t, center=(cx, cy, cz))       # noqa: E731
    over_die = region().intersection(hot(), k=0).intersection(gyroid(thickness["over die"]), k=0)
    outer = region().subtraction(hot(), k=0).intersection(gyroid(thickness["outer"]), k=0)
    over_die.name, outer.name = "Lattice over the die", "Lattice outer"

    parts = [housing, over_die, outer]
    if cut:
        # Lid off: keep the housing just below the cavity roof (a cut on the
        # roof itself leaves coincident faces the tracer stops on).
        housing.intersection(Box(center=(cx, 0.0, cz), bounds=(40.0, BASE + CAVITY_H - 0.3, 40.0)), k=0)
    for p in parts:
        p.material = COPPER
    chip = Box(center=(cx, -0.75, cz), bounds=(0.5 * DIE, 0.75, 0.5 * DIE), name="Package (not printed)")
    chip.material = CHIP
    chip.printed = False
    return Plate(objects=parts, chip=chip, thickness=thickness)


# ── Thermal and hydraulic model ─────────────────────────────────────────────

def lattice_properties(thickness: dict, resolution: int = 96) -> dict:
    """Porosity, wetted area per volume (1/m), median strut and smallest pore
    (mm) of each zone's gyroid, measured over two cells."""
    out = {}
    for name, t in thickness.items():
        r = analyse_lattice(Gyroid(period=PERIOD, thickness=t), region=((0, 0, 0), (2 * PERIOD,) * 3),
                            resolution=resolution)
        out[name] = {"thickness": t, "porosity": r.porosity, "a_v": r.surface_density * 1e3,
                     "strut": r.strut_thickness.median, "pore_min": r.pore_size.p10,
                     "pore": r.pore_size.median}
    return out


def _coolant(ua: float) -> dict:
    m_dot = FLOW_LPM / 60e3 * WATER["rho"]
    c = m_dot * WATER["cp"]
    ntu = ua / c
    eff = 1.0 - math.exp(-ntu)
    return {"m_dot": m_dot, "ntu": ntu, "r_conv": 1.0 / (c * eff)}


def _r_base() -> float:
    return BASE * 1e-3 / (K_CU * (DIE * 1e-3) ** 2)


def lattice_model(props: dict) -> dict:
    """Thermal resistance (die to coolant inlet) and pressure drop of the lattice plate."""
    w, length, h = 2 * LATTICE_HALF[1] * 1e-3, 2 * LATTICE_HALF[0] * 1e-3, CAVITY_H * 1e-3
    q = FLOW_LPM / 60e3
    u = q / (w * h)                                     # superficial velocity
    # Zone areas in plan: the disc over the die and the rest.
    a_hot = math.pi * (HOT_RADIUS * 1e-3) ** 2
    a_all = w * length
    share = {"over die": a_hot / a_all, "outer": 1.0 - a_hot / a_all}
    ua, dpl, zones = 0.0, 0.0, {}
    for name, p in props.items():
        eps, a_v = p["porosity"], p["a_v"]
        d_p = 6.0 * (1.0 - eps) / a_v
        re_p = WATER["rho"] * u * d_p / WATER["mu"]
        nu = 2.0 + 1.1 * re_p ** 0.6 * WATER["pr"] ** (1.0 / 3.0)
        hc = nu * WATER["k"] / d_p
        k_eff = K_CU * (1.0 - eps) / 3.0
        m = math.sqrt(hc * a_v / k_eff)
        half = 0.5 * h                                  # fed from base and lid: half-height fins
        eta = math.tanh(m * half) / (m * half)
        vol = share[name] * a_all * h
        ua += hc * a_v * vol * eta
        grad = (150.0 * WATER["mu"] * (1 - eps) ** 2 * u / (eps ** 3 * d_p ** 2)
                + 1.75 * WATER["rho"] * (1 - eps) * u ** 2 / (eps ** 3 * d_p))
        dpl += share[name] * grad                       # zones side by side across the flow: mean gradient
        zones[name] = {"d_p_mm": d_p * 1e3, "re_p": re_p, "h": hc, "fin_eff": eta}
    cool = _coolant(ua)
    r = _r_base() + cool["r_conv"]
    return {"ua": ua, "r_th": r, "dT": LOAD * r, "dp": dpl * length, "u": u, "zones": zones, **cool}


def skived_model() -> dict:
    """The same numbers for a skived straight-fin plate in the same envelope."""
    w, length, h = 2 * LATTICE_HALF[1] * 1e-3, 2 * LATTICE_HALF[0] * 1e-3, CAVITY_H * 1e-3
    gap = FIN_PITCH - FIN_T
    n = int(w / FIN_PITCH)
    q = FLOW_LPM / 60e3
    u = q / (n * gap * h)
    alpha = gap / h
    # Shah & London, rectangular ducts (H1 boundary): Nu and Darcy f Re by aspect ratio.
    nu = 8.235 * (1 - 2.0421 * alpha + 3.0853 * alpha ** 2 - 2.4765 * alpha ** 3
                  + 1.0578 * alpha ** 4 - 0.1861 * alpha ** 5)
    fre = 96.0 * (1 - 1.3553 * alpha + 1.9467 * alpha ** 2 - 1.7012 * alpha ** 3
                  + 0.9564 * alpha ** 4 - 0.2537 * alpha ** 5)
    d_h = 2 * gap * h / (gap + h)
    re = WATER["rho"] * u * d_h / WATER["mu"]
    hc = nu * WATER["k"] / d_h
    m = math.sqrt(2 * hc / (K_CU * FIN_T))
    half = 0.5 * h
    eta = math.tanh(m * half) / (m * half)
    area_fins = 2 * h * length * n
    area_base = 2 * gap * length * n                    # floor and lid between fins
    ua = hc * (eta * area_fins + area_base)
    cool = _coolant(ua)
    r = _r_base() + cool["r_conv"]
    dp = fre / re * (length / d_h) * 0.5 * WATER["rho"] * u ** 2
    return {"ua": ua, "r_th": r, "dT": LOAD * r, "dp": dp, "u": u, "re": re, "nu": nu, "h": hc,
            "fin_eff": eta, "channels": n, **cool}


def report(resolution: int = 96) -> dict:
    plate = build_plate()
    props = lattice_properties(plate.thickness, resolution)
    lat, ski = lattice_model(props), skived_model()
    a_v = sum(p["a_v"] for p in props.values()) / len(props)
    ski_a_v = (2 * CAVITY_H * 1e-3) / (FIN_PITCH * CAVITY_H * 1e-3)
    return {
        "zones": props, "lattice": lat, "skived": ski,
        "area_per_volume": {"lattice": a_v, "skived": ski_a_v},
        "checks": {
            "struts printable (>= 0.3 mm)": all(p["strut"] >= 0.3 for p in props.values()),
            "powder escapes (pores >= 0.5 mm)": all(p["pore_min"] >= 0.5 for p in props.values()),
            "walls thicker over the die": props["over die"]["porosity"] < props["outer"]["porosity"],
        },
    }


def print_report(out: dict) -> None:
    lat, ski = out["lattice"], out["skived"]
    print("\n  Lattice cold plate: 300 W over 40 x 40 mm, water 1.0 L/min at 30 C, copper")
    print("  Reduced-order estimates for comparing designs (no CFD yet: issue #308)\n")
    print(f"  {'zone':<10}{'porosity':>9}{'a_v 1/mm':>10}{'strut mm':>10}{'pore mm':>9}{'h W/m2K':>9}{'fin eff':>9}")
    for name, p in out["zones"].items():
        z = lat["zones"][name]
        print(f"  {name:<10}{p['porosity']:>9.3f}{p['a_v'] / 1e3:>10.2f}{p['strut']:>10.2f}{p['pore']:>9.2f}"
              f"{z['h']:>9.0f}{z['fin_eff']:>9.2f}")
    print(f"\n  {'':<22}{'lattice':>12}{'skived fins':>14}")
    rows = [("wetted area / volume", out["area_per_volume"]["lattice"] / 1e3, out["area_per_volume"]["skived"] / 1e3, "1/mm", 2),
            ("UA", lat["ua"], ski["ua"], "W/K", 0),
            ("thermal resistance", lat["r_th"], ski["r_th"], "K/W", 4),
            ("die rise over inlet", lat["dT"], ski["dT"], "K", 2),
            ("pressure drop", lat["dp"] / 1e3, ski["dp"] / 1e3, "kPa", 2)]
    for label, a, b, unit, dp in rows:
        print(f"  {label:<22}{a:>12.{dp}f}{b:>14.{dp}f}  {unit}")
    floor = 1.0 / (lat["m_dot"] * WATER["cp"]) + _r_base()
    print(f"  {'floor (base + coolant)':<22}{floor:>12.4f}{floor:>14.4f}  K/W: at {FLOW_LPM:g} L/min the water's own "
          "heat capacity sets most of it")
    better_r = "lattice" if lat["r_th"] < ski["r_th"] else "skived fins"
    better_p = "lattice" if lat["dp"] < ski["dp"] else "skived fins"
    print(f"\n  Lower thermal resistance: {better_r} ({abs(1 - lat['r_th'] / ski['r_th']) * 100:.0f}% apart); "
          f"lower pressure drop: {better_p} ({max(lat['dp'], ski['dp']) / min(lat['dp'], ski['dp']):.1f}x)")
    print("\n  Checks")
    for label, ok in out["checks"].items():
        print(f"    {'✓' if ok else '✗'} {label}")
    print()


# ── Scenes ──────────────────────────────────────────────────────────────────

def build_scene(*, res=(1280, 720), show_controls=False, headless=False, theme="Classic", cut=False) -> Scene:
    plate = build_plate(cut=cut)
    build_volume = BuildVolume(center=[0.0, 5.0, 0.0], size=[80.0, 14.0, 66.0], shape="box",
                               self_supporting_angle_deg=45.0)
    camera = Camera(pos=(55.0, 60.0, 75.0), target=(0.0, 3.0, 0.0))
    return Scene(name="Lattice Cold Plate", res=res, camera=camera, build_volume=build_volume, theme=theme,
                 show_controls=show_controls, objects=plate.objects + [plate.chip], rt_enabled=False,
                 headless=headless)


def render(path, quick=False):
    """A headless path-traced picture: lid off, so the graded lattice shows."""
    res, spp = ((800, 500), 24) if quick else ((1600, 1000), 256)
    plate = build_plate(cut=True)
    camera = Camera(pos=(45.0, 55.0, 70.0), target=(0.0, 2.0, -4.0))
    scene = Scene(name="Lattice Cold Plate", res=res, camera=camera, objects=plate.objects + [plate.chip],
                  headless=True, build_volume=None, background_color=(0.02, 0.02, 0.03), use_gradient=False)
    scene.show_bbox = False
    scene.show_floor = False
    scene.set_skylight(color=(0.8, 0.85, 0.9), intensity=0.35)
    scene.set_sun_lighting(direction=(0.4, 0.8, 0.5), color=(1.0, 0.97, 0.92), intensity=3.0)
    scene.render_mode = "full"
    scene.save_image(path, samples=spp, bounces=4)
    print(f"  wrote {path}")


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--report" in args:
        print_report(report())
    elif "--render" in args:
        render(args[args.index("--render") + 1], quick="--quick" in args)
    elif "--3mf" in args:
        plate = build_plate()
        scene = Scene(headless=True, objects=plate.objects, name="Lattice Cold Plate")
        MarchingCubes.export_3mf(scene, args[args.index("--3mf") + 1], voxel=0.1, tolerance=0.01, record=True)
    elif "--stl" in args:
        plate = build_plate()
        scene = Scene(headless=True, objects=plate.objects)
        MarchingCubes.export_sdf_to_stl(scene, args[args.index("--stl") + 1], resolution=320, record=True)
    else:
        build_scene(show_controls=True, cut="--cut" in args).start()
