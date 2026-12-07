"""
Porous Implant Design Studies
=============================
Two titanium lattice parts of the kind printed for bone ingrowth, sized and
checked with `analyse_lattice` (lattice metrology):

1. **Graded bone scaffold.** A 10 mm x 12 mm cylinder of skeletal (wall)
   gyroid, dense at the rim and open in the core: three radial zones whose
   porosity steps from 50% at the rim to 66% at the centre, as cortical bone
   gives way to cancellous. The rim carries the load; the open core lets
   bone and blood vessels grow in.
2. **Lattice interbody cage.** A spinal-fusion-style block, 26 x 10 x 11 mm (10 mm tall):
   a solid frame (smooth faces to bear on and to grip), a lattice core open
   top and bottom so bone can bridge the two vertebrae through it, and a
   threaded-tool hole in the insertion end.

**These are design studies, not medical devices.** Nothing here has been
mechanically tested, cleaned, sterilised or cleared by a regulator; the
targets are typical published ranges, not a specification.

How the zones are sized
-----------------------
For a skeletal gyroid, porosity is set by the level-set thickness and the
pore and strut sizes scale with the period. `thickness_for_porosity` finds
the thickness for each zone's target porosity (bisection on the lattice's own
sampled solid fraction), and `zone_metrics` measures the zone's lattice over
two unit cells with `analyse_lattice`: porosity, pore size and strut
thickness (local thickness), surface density, interconnectivity.

The period (2.7 mm) is the compromise the targets force: struts thin out as
porosity rises and pores grow with the period, so a much finer period gives
unprintable core struts and a much coarser one gives rim pores too big for
bone to bridge.

Targets (typical published ranges for porous titanium, indicative only)
----------------------------------------------------------------------
    porosity            50-80%     (rim to core)
    pore size           0.3-1.0 mm (median), bone ingrowth and vascularisation
    strut thickness     >= 0.3 mm  (median), the finest a Ti-6Al-4V L-PBF
                                    strut reliably prints
    interconnectivity   100%       every pore reachable: powder out, bone in
    closed pores        none       a sealed pocket traps powder

Printing
--------
Laser powder bed fusion in Ti-6Al-4V (4.43 g/cm^3), the scaffold axis
vertical. The gyroid is self-supporting at any angle and its two channel
networks both open to the outside, so loose powder drains.

Run
---
    python Examples/Advanced/example_porous_implant.py                 # interactive
    python Examples/Advanced/example_porous_implant.py --report        # metrology vs targets
    python Examples/Advanced/example_porous_implant.py --render out.png [--quick]
"""

import math
import sys
from dataclasses import dataclass

import numpy as np

from fluidform import (BuildVolume, Camera, Cylinder, Gyroid, Material, RoundedBox, Scene,
                       Box, analyse_lattice)

# ── Design ──────────────────────────────────────────────────────────────────

PERIOD = 2.7                    # mm, gyroid unit cell (both parts)
TI_DENSITY = 4.43               # g/cm^3, Ti-6Al-4V

SCAFFOLD_RADIUS = 5.0           # mm
SCAFFOLD_HEIGHT = 12.0          # mm
SCAFFOLD_CENTER = (-10.0, 6.0, 0.0)
# (name, inner radius, outer radius, target porosity), core outwards.
SCAFFOLD_ZONES = (
    ("core", 0.0, 2.5, 0.66),
    ("transition", 2.5, 3.75, 0.60),
    ("rim", 3.75, 5.0, 0.50),
)

CAGE_CENTER = (10.0, 5.0, 0.0)
CAGE_HALF = (13.0, 5.0, 5.5)    # half-extents: 26 x 10 x 11 mm
CAGE_ROUND = 1.5                # mm, edge rounding of the body
CAGE_WALL = 1.2                 # mm, frame wall round the lattice window
CAGE_POROSITY = 0.65
TOOL_HOLE_RADIUS = 1.25         # mm (an M3-ish insertion thread, drawn plain)
TOOL_HOLE_DEPTH = 4.0           # mm

TARGETS = {
    "porosity": (0.50, 0.80),
    "pore_size": (0.30, 1.00),
    "strut_thickness_min": 0.30,
}

TITANIUM = Material(color=(0.63, 0.61, 0.58), alpha=1.0, metallic=1.0, roughness=0.42, ior=1.5)


# ── Sizing ──────────────────────────────────────────────────────────────────

def _solid_fraction(thickness: float, period: float = PERIOD, n: int = 40000) -> float:
    """The skeletal gyroid's solid fraction at this thickness, sampled over
    one unit cell (the same points every call, so bisection is smooth)."""
    pts = np.random.default_rng(7).uniform(0.0, period, size=(n, 3))
    return float((Gyroid(period=period, thickness=thickness).evaluate(pts) < 0.0).mean())


def thickness_for_porosity(porosity: float, period: float = PERIOD) -> float:
    """Level-set thickness of a skeletal gyroid with this porosity."""
    target = 1.0 - porosity
    lo, hi = 0.0, 1.5
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if _solid_fraction(mid, period) < target else (lo, mid)
    return 0.5 * (lo + hi)


def zone_metrics(thickness: float, period: float = PERIOD, resolution: int = 96):
    """The zone's lattice measured over two unit cells (a `LatticeReport`)."""
    lattice = Gyroid(period=period, thickness=thickness)
    return analyse_lattice(lattice, region=((0, 0, 0), (2 * period,) * 3), resolution=resolution)


# ── Parts ───────────────────────────────────────────────────────────────────

@dataclass
class Parts:
    scaffold: list          # one object per zone
    cage: list              # frame, lattice core
    thickness: dict         # zone name (and "cage") -> gyroid thickness


def _gyroid(thickness, center):
    return Gyroid(period=PERIOD, thickness=thickness, center=center)


def build_scaffold(thickness: dict, cut: bool = False) -> list:
    """The graded scaffold: one object per zone, the zones' gyroids sharing
    a centre so their walls line up across the zone boundaries. With ``cut``
    the front half (+z) is removed to show the grading."""
    cx, cy, cz = SCAFFOLD_CENTER
    zones = []
    for name, r0, r1, _ in SCAFFOLD_ZONES:
        part = Cylinder(radius=r1, height=SCAFFOLD_HEIGHT, center=SCAFFOLD_CENTER, name=f"Scaffold {name}")
        if r0 > 0:
            part.subtraction(Cylinder(radius=r0, height=SCAFFOLD_HEIGHT + 2.0, center=SCAFFOLD_CENTER), k=0)
        part.intersection(_gyroid(thickness[name], SCAFFOLD_CENTER), k=0)
        if cut:
            part.intersection(Box(center=(cx, cy, cz - 10.0), bounds=(10.0, 10.0, 10.0)), k=0)
        part.material = TITANIUM
        zones.append(part)
    return zones


def _cage_body():
    return RoundedBox(center=CAGE_CENTER, bounds=CAGE_HALF, radius=CAGE_ROUND)


def _cage_window():
    hx, hy, hz = CAGE_HALF
    # Taller than the body, so the lattice reaches the top and bottom faces.
    return RoundedBox(center=CAGE_CENTER, bounds=(hx - CAGE_WALL, hy + 1.0, hz - CAGE_WALL), radius=1.0)


def build_cage(thickness: float) -> list:
    """The interbody cage: a solid frame with a tool hole in its +x end, and
    a lattice core open through the top and bottom faces."""
    cx, cy, cz = CAGE_CENTER
    hole = Cylinder(radius=TOOL_HOLE_RADIUS, height=2 * TOOL_HOLE_DEPTH,
                    center=(cx + CAGE_HALF[0], cy, cz), orientation=(0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5)))
    frame = _cage_body().subtraction(_cage_window(), k=0).subtraction(hole, k=0)
    frame.name = "Cage frame"
    core = (_cage_body().intersection(_cage_window(), k=0)
            .intersection(_gyroid(thickness, CAGE_CENTER), k=0).subtraction(hole, k=0))
    core.name = "Cage lattice"
    for part in (frame, core):
        part.material = TITANIUM
    return [frame, core]


def build_parts(cut: bool = False) -> Parts:
    thickness = {name: thickness_for_porosity(p) for name, _, _, p in SCAFFOLD_ZONES}
    thickness["cage"] = thickness_for_porosity(CAGE_POROSITY)
    return Parts(scaffold=build_scaffold(thickness, cut=cut), cage=build_cage(thickness["cage"]),
                 thickness=thickness)


# ── Report ──────────────────────────────────────────────────────────────────

def _part_volume(objects, lo, hi, resolution=128):
    """Solid volume (mm^3) and closed pores of the union of ``objects``."""
    scene = Scene(headless=True, objects=list(objects))
    r = analyse_lattice(scene, region=(lo, hi), resolution=resolution, margin=0.0)
    return r.solid_fraction * float(np.prod(np.subtract(hi, lo))), r


def report(parts: Parts = None, resolution: int = 96) -> dict:
    """Measure every zone's lattice and both parts, against the targets."""
    parts = parts or build_parts()
    out = {"zones": {}, "checks": {}}
    rows = [(name, parts.thickness[name], porosity) for name, _, _, porosity in SCAFFOLD_ZONES]
    rows.append(("cage", parts.thickness["cage"], CAGE_POROSITY))
    for name, t, target in rows:
        m = zone_metrics(t, resolution=resolution)
        out["zones"][name] = {
            "thickness": t, "target_porosity": target, "porosity": m.porosity,
            "pore_median": m.pore_size.median, "strut_median": m.strut_thickness.median,
            "surface_density": m.surface_density, "interconnectivity": m.interconnectivity,
            "closed_pores": m.n_closed_pores,
        }

    r, h = SCAFFOLD_RADIUS, SCAFFOLD_HEIGHT
    cx, cy, cz = SCAFFOLD_CENTER
    vol, whole = _part_volume(parts.scaffold, (cx - r, cy - h / 2, cz - r), (cx + r, cy + h / 2, cz + r))
    out["scaffold"] = {"volume_mm3": vol, "mass_g": vol * TI_DENSITY / 1000.0,
                       "porosity": 1.0 - vol / (math.pi * r * r * h),
                       "closed_pores": whole.n_closed_pores}
    hx, hy, hz = CAGE_HALF
    gx, gy, gz = CAGE_CENTER
    vol, whole = _part_volume(parts.cage, (gx - hx, gy - hy, gz - hz), (gx + hx, gy + hy, gz + hz))
    out["cage"] = {"volume_mm3": vol, "mass_g": vol * TI_DENSITY / 1000.0,
                   "closed_pores": whole.n_closed_pores}

    zs = out["zones"].values()
    lo_p, hi_p = TARGETS["porosity"]
    lo_d, hi_d = TARGETS["pore_size"]
    out["checks"] = {
        "porosity in range": all(lo_p - 0.02 <= z["porosity"] <= hi_p + 0.02 for z in zs),
        "porosity on target": all(abs(z["porosity"] - z["target_porosity"]) < 0.02 for z in zs),
        "pore size in range": all(lo_d <= z["pore_median"] <= hi_d for z in zs),
        "struts printable": all(z["strut_median"] >= TARGETS["strut_thickness_min"] for z in zs),
        "rim denser than core": out["zones"]["rim"]["porosity"] < out["zones"]["core"]["porosity"],
        "every pore open": all(z["interconnectivity"] == 1.0 for z in zs),
        "no closed pores": out["scaffold"]["closed_pores"] == 0 and out["cage"]["closed_pores"] == 0,
    }
    return out


def print_report(out: dict) -> None:
    print("\n  Porous implant design studies (not medical devices)")
    print(f"  Gyroid period {PERIOD:g} mm, Ti-6Al-4V L-PBF\n")
    print(f"  {'zone':<11}{'thick.':>7}{'porosity':>10}{'target':>8}{'pore mm':>9}{'strut mm':>10}{'BS/TV /mm':>11}")
    for name, z in out["zones"].items():
        print(f"  {name:<11}{z['thickness']:>7.3f}{z['porosity']:>10.3f}{z['target_porosity']:>8.2f}"
              f"{z['pore_median']:>9.2f}{z['strut_median']:>10.2f}{z['surface_density']:>11.2f}")
    s, c = out["scaffold"], out["cage"]
    print(f"\n  Scaffold: {s['volume_mm3']:.0f} mm^3, {s['mass_g']:.2f} g, overall porosity {s['porosity']:.2f}")
    print(f"  Cage:     {c['volume_mm3']:.0f} mm^3, {c['mass_g']:.2f} g")
    print("\n  Checks")
    for label, ok in out["checks"].items():
        print(f"    {'✓' if ok else '✗'} {label}")
    print()


# ── Scenes ──────────────────────────────────────────────────────────────────

def build_scene(*, res=(1280, 720), show_controls=False, headless=False, theme="Classic", cut=False) -> Scene:
    parts = build_parts(cut=cut)
    build_volume = BuildVolume(center=[0.0, 7.0, 0.0], size=[56.0, 16.0, 24.0], shape="box",
                               self_supporting_angle_deg=45.0)
    camera = Camera(pos=(0.0, 30.0, 52.0), target=(0.0, 5.0, 0.0))
    return Scene(name="Porous Implant Design Studies", res=res, camera=camera, build_volume=build_volume,
                 theme=theme, show_controls=show_controls, objects=parts.scaffold + parts.cage,
                 rt_enabled=False, headless=headless)


def render(path, quick=False):
    """A headless path-traced picture: the scaffold cut in half to show the
    grading, beside the cage."""
    res, spp = ((800, 500), 24) if quick else ((1600, 1000), 256)
    parts = build_parts(cut=True)
    camera = Camera(pos=(4.0, 40.0, 46.0), target=(4.0, 3.0, 0.0))
    scene = Scene(name="Porous Implant Design Studies", res=res, camera=camera,
                  objects=parts.scaffold + parts.cage, headless=True, build_volume=None,
                  background_color=(0.02, 0.02, 0.03), use_gradient=False)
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
    else:
        build_scene(show_controls=True, cut="--cut" in args).start()
