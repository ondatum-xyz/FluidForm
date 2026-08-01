"""Interactive FluidForm counterflow heat-exchanger showcase.

Red glass marks the hot circuit, cyan glass marks the cool circuit, and a
copper Gyroid core exposes the high-area surface between them.
"""
import taichi as ti

ti.init(arch=ti.gpu, offline_cache=False, device_memory_fraction=0.9)

from Examples.Advanced.example_heat_exchanger import build_counterflow_heat_exchanger_scene

renderer = build_counterflow_heat_exchanger_scene(
    name="Counterflow Heat Exchanger",
    res=(1280, 720),
    theme="Dark",
    show_controls=True,
)
renderer.start()
