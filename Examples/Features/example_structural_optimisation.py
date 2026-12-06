"""Structural optimisation: a topology-optimised bridge and a stress-graded lattice beam.

Two ways of putting material only where the loads need it (``fluidform.physics``):

- **Topology optimisation** (front): a 120 x 30 x 20 mm block resting on its two
  bottom ends (a pin and a roller), pressed down in the middle of its top by 1 kN. ``optimise_topology``
  keeps the stiffest 30% of it. With ``--printable`` the design is also kept
  self-supporting for printing upright (every overhang within 45°), which costs a
  little stiffness.
- **Graded lattice** (behind): a cantilever beam filled with a gyroid whose walls are sized from place to place by ``grade_lattice`` so they stay
  half the yield stress of PLA: dense at the root's top and bottom fibres, thin at
  the neutral axis and the tip.

Both results are ordinary objects: they render, combine and export like any other.

    python Examples/Features/example_structural_optimisation.py            # the viewer
    python Examples/Features/example_structural_optimisation.py --report   # the numbers only
    python Examples/Features/example_structural_optimisation.py --render out.png [--quick]
    python Examples/Features/example_structural_optimisation.py --printable

The optimisation takes a minute or two on the CPU (``--quick`` runs coarser).
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np  # noqa: E402

from fluidform import Box, Camera, Gyroid, Scene  # noqa: E402
from fluidform.physics import PLA, FixedSupport, Force, LoadCase, analyse, grade_lattice, optimise_topology  # noqa: E402

L, H, W = 60.0, 15.0, 10.0          # the bridge block's half sizes, mm
LOAD = 1000.0                       # N, down at the middle of the top
BEAM_Z = -45.0                      # the lattice beam sits behind the bridge


def bridge(quick=False, printable=False):
    space = Box(center=(0, 0, 0), bounds=(L, H, W))
    case = LoadCase("bridge").add(
        # the two bottom ends rest on supports 8 mm long: a pin at the left, a roller
        # at the right (free to slide), so the supports take no thrust and the
        # design needs a tie along the bottom, as a bridge on bearings does
        FixedSupport(lambda p: np.maximum(p[:, 1] + H - 0.1, (L - 8.0) + p[:, 0]), name="pin"),
        FixedSupport(lambda p: np.maximum(p[:, 1] + H - 0.1, (L - 8.0) - p[:, 0]), dofs="y", name="roller"),
        Force(lambda p: np.maximum(H - 0.1 - p[:, 1], np.abs(p[:, 0]) - 5.0), (0.0, -LOAD, 0.0), name="load"),
    )
    result = optimise_topology(space, case, PLA, volume_fraction=0.3, cell=3.0 if quick else 2.0,
                               filter_radius=4.0, build_direction="+y" if printable else None)
    return result, case


def beam(quick=False):
    block = Box(center=(0, 0, BEAM_Z), bounds=(40.0, 10.0, 8.0))
    case = LoadCase("beam").add(
        FixedSupport(lambda p: p[:, 0] + 39.9, name="wall"),
        Force(lambda p: 39.9 - p[:, 0], (0.0, -60.0, 0.0), name="tip load"),
    )
    graded = grade_lattice(block, Gyroid(period=5.0, thickness=0.5, center=(0, 0, BEAM_Z)), case, PLA,
                           safety=2.0, density_range=(0.12, 0.6), resolution=32 if quick else 48)
    return graded, case


def report(quick=False, printable=False):
    topo, case = bridge(quick, printable)
    print(topo)
    part = topo.to_object()
    check = analyse(part, case, cell=topo.grid.cell[0])
    print(f"  the optimised part, analysed as a shape: {check.summary()}")
    print(f"  its mass: {topo.history[-1]['volume']:.0%} of the block")
    graded, _ = beam(quick)
    print(graded)
    return topo, graded


def build_objects(quick=False, printable=False):
    topo, graded = report(quick, printable)
    bridge_obj = topo.to_object(color=(0.85, 0.42, 0.18), roughness=0.45, smooth=0.75)
    beam_obj = graded.to_object(color=(0.25, 0.55, 0.85), roughness=0.4)
    return [bridge_obj, beam_obj]


def _camera():
    return Camera(pos=(95.0, 70.0, 120.0), target=(0.0, -4.0, -20.0))


def build_scene(*, res=(1280, 720), headless=False, show_controls=False, quick=False, printable=False):
    return Scene(name="Structural optimisation", res=res, camera=_camera(),
                 objects=build_objects(quick, printable), show_controls=show_controls, headless=headless,
                 build_volume=None)


def render(path, quick=False, printable=False):
    res, spp = ((800, 450), 16) if quick else ((1600, 900), 128)
    scene = Scene(name="Structural optimisation", res=res, camera=_camera(), objects=build_objects(quick, printable),
                  headless=True, build_volume=None, background_color=(0.93, 0.94, 0.95), use_gradient=False)
    scene.show_bbox = False
    scene.set_sun_lighting(direction=(0.5, 0.9, 0.6), color=(1.0, 0.97, 0.92), intensity=4.0)
    scene.render_mode = "full"
    scene.save_image(path, samples=spp, bounces=4)
    print(f"  wrote {path}")


def export_stl(path, quick=False, printable=False):
    from fluidform import MarchingCubes
    topo, _ = bridge(quick, printable)
    scene = Scene(name="bridge", objects=[topo.to_object()], headless=True, build_volume=None)
    MarchingCubes.export_sdf_to_stl(scene, path, resolution=160)
    print(f"  wrote {path}")


if __name__ == "__main__":
    args = sys.argv[1:]
    quick, printable = "--quick" in args, "--printable" in args
    if "--render" in args:
        render(args[args.index("--render") + 1], quick, printable)
    elif "--stl" in args:
        export_stl(args[args.index("--stl") + 1], quick, printable)
    elif "--report" in args:
        report(quick, printable)
    else:
        build_scene(show_controls=True, quick=quick, printable=printable).start()
