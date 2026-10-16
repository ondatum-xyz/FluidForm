"""
Evolving Section
================
A solid whose cross-section changes along its axis. An `EvolvingSection`
takes a 2D *section generator* F(x, z; s), with s running 0 -> 1 up the
part, and keeps the band of it you ask for: `band=(None, 0)` is inside the
channels, `band=(0, WALL)` the wall round them.

Here one `TransitionSection`: a round duct whose single channel buds into
16 (a `DiscSplittingSection`), then the 16 glide to a rectangular grid (a
`SplittingSection`'s layout) while the duct morphs from a circle to a
rounded rectangle: a vent adapter. Copper is the wall (with a skin round
it), blue the channels. Slice 0 cuts it lengthwise through a row of
channels; drag it in the Slicing tab, or add a slice across the axis
(normal (0, 1, 0)) to watch the section turn from round to rectangular.

Advanced/example_coral_vent.py is the full version: 64 channels, flanges
and a section filmstrip.

Run:
    python Examples/Basic/example_evolving_section.py

Startup: about 5.3 s on a cold kernel cache, about 1.1 s once cached; about
20 ms a frame at 1280x720 in Direct mode.
"""

import numpy as np
import taichi as ti

from fluidform.assets.library import MaterialsLibrary
from fluidform.evolving_section import (DiscSplittingSection, EvolvingSection, SplittingSection,
                                       TransitionSection)
from fluidform.geometry_object import Material
from fluidform.scene_renderer import BuildVolume, Camera, Scene

LENGTH = 100.0   # mm, along +Y
RADIUS = 16.0    # round end: channels fill this disc
WIDTH = 30.0     # rectangular end: channel grid this wide
LEVELS = 4       # 2**4 = 16 channels
WALL = 0.8
SKIN = 1.6


def build_section() -> TransitionSection:
    # One 8 mm channel buds over s = 0.05..0.40, then the channels move
    # over s = 0.45..0.90; the last stretch is straight.
    disc = DiscSplittingSection(levels=LEVELS, radius=RADIUS, start_diameter=8.0, s_start=0.05, s_end=0.40)
    grid = SplittingSection(levels=LEVELS, start_diameter=8.0, width=WIDTH)
    return TransitionSection(disc, grid, morph_start=0.45, morph_end=0.90, corner=5.0)


def build_objects(section):
    mat = MaterialsLibrary()
    wall = EvolvingSection(section, LENGTH, band=(0.0, WALL), skin=SKIN, name="Wall")
    wall.material = mat.copper
    channels = EvolvingSection(section, LENGTH, band=(None, 0.0), name="Channels")
    channels.material = Material(color=ti.Vector([0.25, 0.5, 0.9]), alpha=1.0, metallic=0.0,
                                 roughness=0.4, ior=1.45)
    channels.printed = False   # the fluid, not part of the print
    return [wall, channels]


def report(section):
    gap = min(section.min_gap_py(s) for s in np.linspace(section.morph_start, 1.0, 51))
    print(f"{section.leaf_count} channels, each moving up to {section.max_move:.1f} mm; "
          f"never closer than {gap:.2f} mm wall to wall on the way")


def build_scene(headless=False, res=(1280, 720)):
    section = build_section()
    report(section)
    R = section.max_radius + SKIN
    bv = BuildVolume(center=[0.0, 0.5 * LENGTH, 0.0], size=[2 * R + 10.0, LENGTH + 4.0, 2 * R + 10.0],
                     shape="box", self_supporting_angle_deg=45.0)
    scene = Scene(name="Evolving Section", res=res, build_volume=bv, objects=build_objects(section),
                  camera=Camera(pos=(105.0, 150.0, 150.0), target=(0.0, 0.52 * LENGTH, 0.0)),
                  show_controls=not headless, headless=headless)
    # Cut lengthwise through the row of channels nearest the axis (the
    # grid has an even number of rows, so z = 0 runs between two).
    z = -float(np.abs(section.cb[:, 1]).min())
    scene.slices[0].data = ti.Vector([0.0, 0.0, 1.0, z])   # keep z <= the row
    scene.slices[0].state = 1
    scene.slices[0].visuals = 0
    return scene


if __name__ == "__main__":
    build_scene().start()
