"""
Fractal Manifold
================
A flow distributor that splits one inlet evenly into many tubes: a
`FractalManifold`. The inlet comes down and splits in two, then each branch
splits again (alternating X and Z, an H-tree), LEVELS times, into a bank
of 2**LEVELS parallel tubes standing on the plate.

Every path from the inlet to a tube has the same length and the same
radii, so the flow divides equally between the tubes. The radii follow
Murray's law: each split's two children have r_child = r_parent * 2**(-1/3),
so r_parent**3 = 2 r_child**3, which minimises the pressure drop for
laminar flow through a given channel volume. Each branch descends at
BRANCH_ANGLE from horizontal: 45 deg or more prints without support.

The shape is the channel network itself (the fluid volume, or a sacrificial
core). Its SDF folds the point across each split's mirror plane, so it
costs O(levels), not O(branches). Startup prints the generation table and
checks Murray's law at every split.

Advanced/example_fractal_mixer.py and the heat exchanger build walls
round trees like this one.

Run:
    python Examples/Basic/example_fractal_manifold.py

Startup: about 3.8 s on a cold kernel cache, about 0.8 s once cached; about
18 ms a frame at 1280x720 in Direct mode.
"""

import taichi as ti

from fluidform.assets.library import MaterialsLibrary
from fluidform.fractal_manifold import FractalManifold
from fluidform.scene_renderer import BuildVolume, Camera, Scene

LEVELS = 4              # 2**4 = 16 tubes
INLET_D = 10.0          # mm
WIDTH = 48.0            # tube bank, centre to centre along X
BRANCH_ANGLE = 50.0     # descent from horizontal, deg
TUBE_LENGTH = 30.0      # tubes from the leaf nodes down to the plate, x2


def build_manifold():
    # mirror=False: one tree, its tubes ending flat on the plate at y = 0.
    tree = FractalManifold(levels=LEVELS, inlet_diameter=INLET_D, width=WIDTH,
                           branch_angle_deg=BRANCH_ANGLE, tube_length=TUBE_LENGTH,
                           inlet_length=15.0, mirror=False, name="Fractal manifold")
    tree.material = MaterialsLibrary().copper
    return tree


def report(spec):
    print(spec.summary())
    radii = [spec.stem_radius] + list(spec.radii)
    print("  Murray's law at each split, r_parent**3 / (2 r_child**3):")
    for k in range(spec.levels):
        print(f"    level {k}: r {radii[k]:.3f} -> 2 x {radii[k + 1]:.3f} mm,"
              f" ratio {radii[k] ** 3 / (2 * radii[k + 1] ** 3):.4f}")


def build_scene(headless=False, res=(1280, 720)):
    tree = build_manifold()
    report(tree.spec)
    lo, hi = tree.bounds_min, tree.bounds_max
    bv = BuildVolume(center=[0.0, 0.5 * hi[1], 0.0],
                     size=[hi[0] - lo[0] + 12.0, hi[1] + 4.0, hi[2] - lo[2] + 12.0],
                     shape="box", self_supporting_angle_deg=45.0)
    scene = Scene(name="Fractal Manifold", res=res, build_volume=bv, objects=[tree],
                  camera=Camera(pos=(98.0, 95.0, 130.0), target=(0.0, 0.46 * hi[1], 0.0)),
                  show_controls=not headless, headless=headless)
    return scene


if __name__ == "__main__":
    build_scene().start()
