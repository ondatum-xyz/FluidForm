"""Art direction for the advanced examples' showcase renders (0.5.1 plan, B4).

Each example's ``render()`` builds its picture's objects (cutaways, sections, poses,
which parts show). This file says how that picture is shot: the camera's yaw and
pitch for ``studio.stage``, how much of the frame the part fills, and the finish of
each object, from the studio palette in ``MaterialsLibrary``, and the studio preset
(``sweep`` for the glass-bodied ones). ``pose`` (optional) turns
the parts. ``shows`` is what the picture is for; the camera and the materials serve it.

Previews, before an example's ``render()`` adopts its direction:

    python Renders/art_direction.py                       # all twelve, a contact sheet
    python Renders/art_direction.py heat_exchanger midsole --samples 96

The script runs each example's own ``render()`` up to its ``save_image`` call, takes the
scene it built, and restages it here, so the previews and the examples cannot disagree
about the geometry.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)

from fluidform import Material, MaterialsLibrary  # noqa: E402

L = MaterialsLibrary()

# A few finishes the palette does not have, for one example each.
SAND = Material(color=(0.42, 0.33, 0.23), alpha=1.0, metallic=0.0, roughness=0.95, ior=1.5)
CABLE = Material(color=(0.95, 0.55, 0.12), alpha=1.0, metallic=0.0, roughness=0.55, ior=1.5)
OIL = Material(color=(0.96, 0.56, 0.12), alpha=1.0, metallic=0.0, roughness=0.3, ior=1.5)
# The two streams of the micromixer as opaque channels, and their mix between them.
SAMPLE = Material(color=(0.96, 0.52, 0.10), alpha=1.0, metallic=0.0, roughness=0.25, ior=1.5)
REAGENT = Material(color=(0.08, 0.62, 0.68), alpha=1.0, metallic=0.0, roughness=0.25, ior=1.5)
MIXED = Material(color=(0.55, 0.60, 0.40), alpha=1.0, metallic=0.0, roughness=0.25, ior=1.5)
TPU_BLUE = Material(color=(0.10, 0.20, 0.36), alpha=1.0, metallic=0.0, roughness=0.6, ior=1.5)
BONE = Material(color=(0.90, 0.86, 0.77), alpha=1.0, metallic=0.0, roughness=0.6, ior=1.5)
CHIP = Material(color=(0.07, 0.08, 0.08), alpha=1.0, metallic=0.0, roughness=0.45, ior=1.5)

DIRECTIONS = {
    "am_showcase": dict(
        shows="The arm link's printed cable channel: the bundle runs inside the link from one actuator to the next.",
        yaw=30, pitch=24,
        materials={"Arm link": L.anodised_aluminium, "Shoulder and elbow actuators": L.smoked_glass,
                   "Cable bundle": CABLE}),
    "cold_plate": dict(
        shows="The graded lattice under the lid: dense over the die, open at the edges.",
        yaw=30, pitch=42,
        materials={"Housing": L.satin_copper, "Lattice over the die": L.satin_copper,
                   "Lattice outer": L.satin_copper, "Package (not printed)": CHIP}),
    "conformal_cooling": dict(
        shows="Coolant following the core's surface, inside the graded gyroid, with the moulded tray it cools.",
        yaw=40, pitch=26,
        materials={"Core insert": L.anodised_aluminium, "Graded gyroid": L.blasted_titanium,
                   "Coolant": L.cold_fluid, "Fittings & dowels": L.brass, "Moulded tray": L.pa12_white}),
    "coral_vent": dict(
        shows="Fuel and air splitting from two pipes into 64 interleaved channels along the injector.",
        # laid flat along x, flange on the left, tips on the right (the example tilts it 50 deg);
        # the cut is the plane z = const, so its face still looks at a camera on +z
        pose=lambda scene: _turn_about_z(scene, -90.0),
        yaw=15, pitch=18, fill=0.8,
        materials={"Fuel": L.hot_fluid, "Air": L.cold_fluid, "Body": L.blasted_titanium,
                   "DN80 flange": L.blasted_titanium, "Outlet frame": L.blasted_titanium}),
    "ct_vertebra": dict(
        shows="A scan turned into a part: the vertebra's printed skin, cut open on its lattice core.",
        yaw=40, pitch=24,
        materials={"skin": BONE, "lattice core": L.blasted_titanium}),
    "heat_exchanger": dict(
        shows="Hot and cold streams interleaved through one gyroid wall, the housing cut on its axis.",
        yaw=-30, pitch=28,
        materials={"Hot fluid": L.hot_fluid, "Cold fluid": L.cold_fluid, "Housing": L.anodised_aluminium,
                   "Gyroid wall": L.smoked_glass}),
    "manifold": dict(
        shows="The routed oil channels, seen through a clear body: smooth bends where drilling has cross-holes.",
        preset="sweep", yaw=35, pitch=30,
        materials={"ISO 4401-03 two-station manifold": L.studio_glass, "Flow volume": OIL}),
    "mechanical_assembly": dict(
        shows="The gear mesh inside the printed housing, the front-right quarter cut away.",
        # low and square to the cut, so the mesh, not the fins on top, fills the frame
        yaw=48, pitch=10, fill=0.85,
        materials={"Housing": L.anodised_aluminium, "Lid": L.anodised_aluminium, "Pinion": L.brass,
                   "Wheel": L.anodised_graphite, "Shafts": L.stainless_steel, "Keys": L.black_anodized,
                   "Bearings": L.platinum, "Fasteners": L.black_anodized}),
    "micromixer": dict(
        shows="Two streams splitting into lamination trees and meeting in the serpentine, inside a clear chip.",
        preset="sweep", yaw=0, pitch=55, fill=0.82,
        materials={"Sample": SAMPLE, "Reagent": REAGENT, "Mixed": MIXED, "Chip": L.studio_glass}),
    "midsole": dict(
        shows="The lattice's density following the foot's pressure, in the cut-open sole.",
        yaw=70, pitch=22, fill=0.8,
        materials={"Midsole": TPU_BLUE}),
    "porous_implant": dict(
        shows="Two porous implants, cut open: the scaffold's graded pores and the cage's lattice.",
        yaw=35, pitch=30,
        materials={"Scaffold core": L.blasted_titanium, "Scaffold transition": L.blasted_titanium,
                   "Scaffold rim": L.blasted_titanium, "Cage frame": L.blasted_titanium,
                   "Cage lattice": L.blasted_titanium}),
    "scan_to_casting": dict(
        shows="The printed sand mould opened: the cope's cavity, the drag, and the casting lifted out between.",
        # the example stands the cope 260 mm to the right, leaving every part small: moved in beside the drag
        pose=lambda scene: _move(scene, "Mould cope", x=185.0),
        yaw=30, pitch=34, fill=0.8,
        materials={"Mould drag": SAND, "Mould cope": SAND, "Casting as poured (A356)": L.anodised_aluminium}),
}


def _turn_about_z(scene, degrees):
    """Set every object's orientation to a turn of ``degrees`` about +z (objects centred on the origin)."""
    import math
    a = math.radians(degrees)
    for o in scene.objects:
        o.orientation = (0.0, 0.0, math.sin(0.5 * a), math.cos(0.5 * a))


def _hide(scene, *names):
    """Leave the named objects out of the picture."""
    for o in scene.objects:
        if getattr(o, "name", None) in names:
            o.enabled = False


def _move(scene, name, x=None, y=None, z=None):
    """Set one coordinate or more of the named object's offset."""
    for o in scene.objects:
        if getattr(o, "name", None) == name:
            ox, oy, oz = (float(v) for v in o.offset)
            o.offset = (ox if x is None else x, oy if y is None else y, oz if z is None else z)


class _Captured(Exception):
    pass


def capture(name):
    """The scene the example's ``render()`` builds, taken at its ``save_image`` call."""
    import fluidform.scene_renderer as sr
    spec = importlib.util.spec_from_file_location(name, os.path.join(REPO, "Examples", "Advanced",
                                                                      f"example_{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    original = sr.Scene.save_image

    def grab(self, *a, **k):
        raise _Captured(self)

    sr.Scene.save_image = grab
    try:
        module.render(os.devnull, quick=True)
    except _Captured as c:
        return c.args[0]
    finally:
        sr.Scene.save_image = original
    raise RuntimeError(f"example_{name}.render() did not call save_image")


def direct(scene, name):
    """Apply an example's direction to its scene: the finishes, then the studio."""
    import studio
    d = DIRECTIONS[name]
    if d.get("pose"):
        d["pose"](scene)
    for o in scene.objects:
        m = d["materials"].get(getattr(o, "name", None))
        if m is not None:
            o.material = m
    scene._view_dirty = True
    studio.stage(scene, yaw=d["yaw"], pitch=d["pitch"], fill=d.get("fill", 0.72),
                 preset=d.get("preset", "product"))
    return scene


def preview(name, out_dir, samples=48, res=(800, 500)):
    """A transparent preview of one example, as directed: returns (path, rgba, seconds)."""
    import studio
    scene = capture(name)
    if tuple(scene.res) != tuple(res):
        scene.res = res
    direct(scene, name)
    path = os.path.join(out_dir, f"{name}.webp")
    t = time.time()
    img = studio.render(scene, path, samples=samples, bounces=5)
    return path, img, time.time() - t


def contact_sheet(items, path, page=None, cols=3):
    """A sheet of previews on a light page, each labelled with its name and what it shows."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    import studio
    page = studio.LIGHT_PAGE if page is None else page
    h, w = items[0][1].shape[:2]
    pad, label = 24, 54
    rows = (len(items) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * w + (cols + 1) * pad, rows * (h + label) + (rows + 1) * pad),
                      tuple(int(c * 255) for c in page))
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 17)
        small = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 13)
    except OSError:
        font = small = ImageFont.load_default()
    for k, (name, img) in enumerate(items):
        r, c = divmod(k, cols)
        x, y = pad + c * (w + pad), pad + r * (h + label + pad)
        rgb = studio.composite(img, studio.backdrop((w, h), page, 0.035))
        sheet.paste(Image.fromarray((np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)), (x, y))
        draw.text((x + 4, y + h + 6), name, fill=(30, 30, 34), font=font)
        shows = DIRECTIONS[name]["shows"]
        draw.text((x + 4, y + h + 28), shows if len(shows) <= 118 else shows[:115] + "...",
                  fill=(95, 95, 102), font=small)
    sheet.save(path, quality=88)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("names", nargs="*", help="examples (default: all)")
    ap.add_argument("--out", default="art_direction_previews")
    ap.add_argument("--samples", type=int, default=48)
    args = ap.parse_args(argv)
    names = args.names or list(DIRECTIONS)
    os.makedirs(args.out, exist_ok=True)
    items = []
    for name in names:
        try:
            path, img, secs = preview(name, args.out, args.samples)
        except Exception as e:      # one broken example shouldn't lose the sheet
            print(f"  {name}: FAILED ({type(e).__name__}: {e})")
            continue
        print(f"  {name}: {path} ({secs:.1f} s)")
        items.append((name, img))
    if items:
        print("  sheet:", contact_sheet(items, os.path.join(args.out, "sheet.jpg")))


if __name__ == "__main__":
    main()
