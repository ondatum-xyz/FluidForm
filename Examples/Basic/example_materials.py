"""
Materials
=========
Every material family FluidForm supports, applied to identical spheres so
the only thing that changes from one to the next is the material.

A material is eight numbers: `color, alpha, metallic, roughness, ior,
diffusivity, emissivity, radiance`. You can set them two ways:

  * raw kwargs on any primitive — Sphere(..., metallic=1.0, roughness=0.2)
  * a preset from MaterialsLibrary — obj.material = mat.gold
    (each preset access returns a fresh copy, so you can tweak its fields
    afterwards without affecting other objects)

Layout (4 rows x 5 spheres, back to front):

  Row 1 — Dielectric:  roughness sweep 0.0 → 1.0 (glossy plastic → chalk)
  Row 2 — Metal:       gold · copper · stainless presets, then a raw-kwarg
                       steel at mirror and brushed roughness
  Row 3 — Glass:       clear · red presets, raw tinted, frosted, high-IOR
  Row 4 — Emissive:    emissivity sweep (warm white) + coloured emitters

Glass refraction, metal reflections and emitted light are path-traced, so
they look best in Ray Trace mode (R key or the controls panel). The default
raster mode approximates them.

Run:
    python Examples/Basic/example_materials.py

Startup: about 3.5 s on a cold kernel cache, under 1 s once cached.
"""

import taichi as ti

from fluidform.primitives import Sphere
from fluidform.scene_renderer import Scene, BuildVolume, Camera
from fluidform.assets.library import MaterialsLibrary

mat = MaterialsLibrary()

R = 4.0                                   # every sphere is the same size
Y = R                                     # resting on the floor
XS = [-30.0, -15.0, 0.0, 15.0, 30.0]      # column positions


def ball(x, z, **material):
    return Sphere(center=ti.Vector([x, Y, z]), radius=R, **material)


# ── Row 1 — Dielectric (non-metal) roughness sweep ──────────────────────────
# metallic=0 → light is split into a white specular highlight plus diffuse
# body colour. Roughness spreads the highlight: 0 is a sharp glint, 1 matte.
row1 = [
    ball(x, -30.0, color=(0.85, 0.30, 0.20), metallic=0.0, roughness=r)
    for x, r in zip(XS, [0.0, 0.25, 0.5, 0.75, 1.0])
]

# ── Row 2 — Metals ──────────────────────────────────────────────────────────
# metallic=1 → no diffuse term; `color` tints the reflection itself (it is
# the conductor's F0), which is what makes gold look gold.
gold = ball(XS[0], -10.0)
gold.material = mat.gold
copper = ball(XS[1], -10.0)
copper.material = mat.copper              # aged copper, roughness 0.55
steel = ball(XS[2], -10.0)
steel.material = mat.stainless_steel

# Same steel colour via raw kwargs — only roughness differs.
mirror = ball(XS[3], -10.0, color=(0.9, 0.9, 0.92), metallic=1.0, roughness=0.02)
brushed = ball(XS[4], -10.0, color=(0.9, 0.9, 0.92), metallic=1.0, roughness=0.6)
row2 = [gold, copper, steel, mirror, brushed]

# ── Row 3 — Glass ───────────────────────────────────────────────────────────
# alpha < 1 makes an object transmissive; `ior` sets how strongly it bends
# light (1.0 = air, 1.33 water, 1.5 glass, 2.4 diamond). `color` tints the
# light passing through.
clear = ball(XS[0], 10.0)
clear.material = mat.clear_glass
red = ball(XS[1], 10.0)
red.material = mat.red_glass

tinted = ball(XS[2], 10.0, color=(0.2, 0.5, 0.9), alpha=0.3, roughness=0.0, ior=1.5)
# Frosted = glass + roughness: transmitted rays scatter, blurring what's behind.
frosted = ball(XS[3], 10.0, color=(0.95, 0.95, 0.95), alpha=0.2, roughness=0.35, ior=1.5)
# Preset + override: start from clear glass, push the IOR to diamond.
diamond = ball(XS[4], 10.0)
diamond.material = mat.clear_glass
diamond.material.ior = 2.4
row3 = [clear, red, tinted, frosted, diamond]

# ── Row 4 — Emissive ────────────────────────────────────────────────────────
# Emitted light = radiance * emissivity * 10, so small emissivity values are
# already bright. In Ray Trace mode emitters also light their neighbours.
warm = (1.0, 0.85, 0.6)
row4 = [
    ball(XS[0], 30.0, color=warm, roughness=1.0, emissivity=0.02, radiance=warm),
    ball(XS[1], 30.0, color=warm, roughness=1.0, emissivity=0.05, radiance=warm),
    ball(XS[2], 30.0, color=warm, roughness=1.0, emissivity=0.15, radiance=warm),
    ball(XS[3], 30.0, color=(0.2, 0.9, 1.0), roughness=1.0, emissivity=0.1, radiance=(0.2, 0.9, 1.0)),
    ball(XS[4], 30.0, color=(1.0, 0.2, 0.6), roughness=1.0, emissivity=0.1, radiance=(1.0, 0.2, 0.6)),
]

# ── Scene ────────────────────────────────────────────────────────────────────
bv = BuildVolume(center=[0.0, 20.0, 0.0], size=[90.0, 40.0, 90.0], shape='box')

renderer = Scene(
    name="Materials",
    res=(1280, 720),
    build_volume=bv,
    camera=Camera(pos=(0.0, 66.0, 82.0), target=(0.0, 0.0, 4.0)),
    show_controls=True,
    objects=row1 + row2 + row3 + row4,
)

renderer.start()
