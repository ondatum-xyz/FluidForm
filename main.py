"""Interactive FluidForm Gyroid heat-exchanger showcase.

A single Gyroid TPMS field carves one block into a red-glass hot channel
network, a cyan-glass cool channel network, and the copper membrane that
separates them — hot flows through along Z, cool flows through along the
perpendicular X.
"""
import taichi as ti

ti.init(arch=ti.gpu, offline_cache=False, device_memory_fraction=0.9)

from Examples.Advanced.example_heat_exchanger import build_gyroid_heat_exchanger_scene

renderer = build_gyroid_heat_exchanger_scene(
    name="Gyroid Heat Exchanger",
    res=(1280, 720),
    theme="Dark",
    show_controls=True,
)
renderer.start()
