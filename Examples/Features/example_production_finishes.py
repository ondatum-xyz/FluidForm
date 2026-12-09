"""
Production finishes
===================
One part, five times: as designed, then as it would come off an FDM printer, a
powder bed fusion machine, a resin printer and a CNC mill (``fluidform.finishes``).

A finish is drawn by the renderer only. ``obj.to_ir()``, ``evaluate`` and the
exports keep the designed surface, so the STL from any of these five parts is
the same file.

Run:
    python Examples/Features/example_production_finishes.py

Startup: about 5 s.
"""

from fluidform import (Box, Cylinder, FDMFinish, MachinedFinish, PowderBedFinish, ResinFinish, Scene, Sphere,
                       Camera)

SPACING = 26.0

FINISHES = [
    ("As designed", None, dict(color=(0.75, 0.75, 0.78), roughness=0.45)),
    ("FDM, 0.3 mm layers", FDMFinish(layer_height=0.3, line_width=0.45), dict(color=(0.95, 0.45, 0.12), roughness=0.45)),
    ("Powder bed (MJF)", PowderBedFinish(layer_height=0.08, grain_size=0.06, roughness=0.012),
     dict(color=(0.35, 0.35, 0.37), roughness=0.9)),
    ("Resin (MSLA)", ResinFinish(layer_height=0.05), dict(color=(0.55, 0.62, 0.70), roughness=0.2)),
    ("Machined, 6 mm ball", MachinedFinish(tool_radius=3.0, stepover=0.9, path_angle=20),
     dict(color=(0.82, 0.83, 0.85), roughness=0.3, metallic=1.0)),
]


def make_part(x, finish=None, color=(0.8, 0.8, 0.8), roughness=0.5, metallic=0.0):
    """A dome on a plinth with a counterbored hole: flats, slopes, a wall and an overhang."""
    part = Box(center=(x, 2.5, 0.0), bounds=(10.0, 2.5, 10.0), color=color, roughness=roughness, metallic=metallic)
    part.union(Sphere(center=(x, 5.0, 0.0), radius=8.0), k=1.5)
    part.intersection(Box(center=(x, 6.0, 0.0), bounds=(10.0, 6.0, 10.0)), k=0.0)
    part.subtraction(Cylinder(center=(x, 6.0, 0.0), radius=2.0, height=14.0), k=0.0)
    part.subtraction(Cylinder(center=(x, 12.0, 0.0), radius=3.5, height=3.0), k=0.0)
    part.name = "part"
    return part.set_finish(finish)


def build_scene(**scene_kw):
    objs = []
    for i, (name, finish, mat) in enumerate(FINISHES):
        p = make_part((i - (len(FINISHES) - 1) / 2) * SPACING, finish, **mat)
        p.name = name
        objs.append(p)
    scene_kw.setdefault("res", (1600, 700))
    scene = Scene(name="Production finishes", objects=objs,
                  camera=Camera((0.0, 55.0, 98.0), (0.0, 3.0, 0.0)), **scene_kw)
    scene.set_sun_lighting(direction=(0.55, 0.75, 0.35), color=(1.0, 0.97, 0.92), intensity=3.0)
    return scene


if __name__ == "__main__":
    build_scene().show()
