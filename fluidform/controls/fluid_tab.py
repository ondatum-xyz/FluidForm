"""Fluid tab — physics playback and particle spawn controls."""

import taichi as ti

from .widgets import section, slider, slider_int, DANGER


def draw(gui, renderer, state, spawn_state):
    r = renderer

    if section(gui, state, "fluid_physics", "Physics"):
        r.fluid_paused = gui.checkbox("Paused", r.fluid_paused)

        if r.fluid_paused:
            if gui.button("Step"):
                dt = (1.0 / 30.0) * r.fluid_speed
                for fs in r.fluid_systems:
                    fs.update(dt)

        r.fluid_speed = slider(gui, "Speed", r.fluid_speed, 0.1, 3.0, unit="×")

    if section(gui, state, "fluid_spawn", "Spawn Controls"):
        spawn_state["count"] = gui.slider_int("Count", spawn_state["count"], 50, 1000)
        spawn_state["height"] = slider(gui, "Height", spawn_state["height"], 1.0, 15.0, unit="mm")
        spawn_state["size"] = slider(gui, "Size", spawn_state["size"], 0.5, 5.0, unit="mm")

        if gui.button("Spawn Particles"):
            center = ti.Vector([0.0, spawn_state["height"], 0.0])
            for fs in r.fluid_systems:
                fs.spawn_cube(spawn_state["count"], center, spawn_state["size"])

        gui.text("Removes all spawned particles", color=DANGER)
        if gui.button("Reset Particles"):
            for fs in r.fluid_systems:
                fs.reset()
