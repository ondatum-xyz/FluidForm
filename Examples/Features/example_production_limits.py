"""
Production limits
=================
One awkward part checked against three production methods
(``obj.check_production()``, ``fluidform.production``). Left to right:

- FDM: the cap's underside overhangs (orange), the fin is thinner than two
  line widths (magenta) and the slot narrower than a line (cyan).
- Powder bed: no overhang limit, but the fin and slot again, and the closed
  void inside the base keeps its powder (yellow; hidden inside the base).
- CNC, as designed, with the machined finish only.
- CNC, after the check: the part as a 3 mm ball-end mill working from above
  would leave it. The undercut beneath the cap stays solid (violet), and the
  slot and the corners narrower than the tool are filled (blue).

The design never changes: ``to_ir()`` and the exports keep it.
``part.as_made()`` returns the part as made, to export on purpose, and
``part.optimise_for_production()`` a repaired version each method can make
(run with ``--optimise`` to print what it would change).

Run:
    python Examples/Features/example_production_limits.py

Startup: about 10 s (four checks on a grid of about 160^3).
"""

from fluidform import Box, Camera, FDMFinish, MachinedFinish, PowderBedFinish, Scene, Sphere

SPACING = 24.0
MATERIAL = dict(color=(0.8, 0.8, 0.82), roughness=0.5)


def make_part(x):
    """A base with a capped pillar, a 0.3 mm fin, a 0.2 mm slot and a closed void."""
    part = Box(center=(x, 2.0, 0.0), bounds=(8.0, 2.0, 8.0), **MATERIAL)
    part.union(Box(center=(x, 6.0, 0.0), bounds=(1.5, 2.0, 1.5)))           # pillar
    part.union(Box(center=(x, 9.0, 0.0), bounds=(5.0, 1.0, 5.0)))           # cap: overhang, undercut
    part.union(Box(center=(x + 6.5, 6.0, 0.0), bounds=(0.15, 2.0, 3.0)))    # thin fin
    part.subtraction(Sphere(center=(x - 5.0, 2.0, -5.0), radius=1.2))       # closed void
    part.subtraction(Box(center=(x, 3.0, 6.0), bounds=(5.0, 1.5, 0.1)))     # narrow slot
    part.name = "part"
    return part


def build_scene(check=True, **scene_kw):
    mill = dict(tool_radius=1.5, stepover=0.5)
    finishes = [FDMFinish(), PowderBedFinish(), MachinedFinish(**mill), MachinedFinish(**mill)]
    names = ["FDM, checked", "Powder bed, checked", "CNC, as designed", "CNC, as made"]
    objs = []
    for i, (fin, name) in enumerate(zip(finishes, names)):
        p = make_part((i - 1.5) * SPACING).set_finish(fin)
        p.name = name
        if check and i != 2:
            print(p.check_production().summary())
        objs.append(p)
    scene_kw.setdefault("res", (1600, 600))
    scene = Scene(name="Production limits", objects=objs,
                  camera=Camera((0.0, 24.0, 78.0), (0.0, 4.0, 0.0)), **scene_kw)
    scene.set_sun_lighting(direction=(0.55, 0.75, 0.35), color=(1.0, 0.97, 0.92), intensity=3.0)
    return scene


if __name__ == "__main__":
    import sys
    if "--optimise" in sys.argv:
        for fin in (FDMFinish(), PowderBedFinish(), MachinedFinish(tool_radius=1.5, stepover=0.5)):
            print(make_part(0.0).set_finish(fin).optimise_for_production().summary())
    build_scene().show()
