"""
Lens Refraction — Glass Lenses in Front of a Reference Image
============================================================
Three glass lenses stand in front of a test chart (Library/Images/
Lens_test_chart.png: a square grid with a bold "F" behind each lens), so what
each lens does to the picture behind it is easy to read:

  Biconvex       (left)   — converging. Out at ~2 focal lengths from the chart
                            it turns the "F" upside down; it then glides in
                            toward the chart, and once inside its focal length
                            the "F" is upright and magnified.
  Plano-concave  (middle) — diverging: an upright, shrunken "F", bowed grid.
  Ball lens      (right)  — a glass sphere: inverted, fisheye-squeezed "F".

"F" is used because it has no symmetry: any flip or rotation shows.

The chart is a RefImage: a real object with a world position, fixed in the
scene behind the lenses, so the refraction changes as you orbit around it.

Dynamic scene: the biconvex lens moves by mutating its spheres' centres and
calling scene.sync_objects_to_gpu() — the pattern for animating any object
from your own loop. Each sync restarts Ray Trace accumulation, so the lens
glides, then holds still for a few seconds while the image converges.

Refraction only reads in Ray Trace mode, so the example starts in it (the
path tracer compiles on first use — expect a one-off wait on the first run).
The Direct tier (controls panel → Render) draws glass as almost solid.

Controls (standard):
  LMB drag  — orbit camera
  Scroll    — zoom
  O         — toggle auto-orbit
  R         — reset camera

Run:
    python Examples/Features/example_lens_refraction.py

Startup: about 80 s on a cold kernel cache, most of it the Ray Trace
compile; about 2 s once cached.
"""

import math
import os
import time

import taichi as ti

from fluidform.primitives import Sphere, Cylinder
from fluidform.references import RefImage
from fluidform.scene_renderer import Scene, Camera
from fluidform.assets.library import MaterialsLibrary

mat = MaterialsLibrary()

glass = mat.clear_glass
glass.roughness = 0.0   # crisp refraction

CHART_Z = -30.0       # the chart's plane; lenses stand in front of it
CHART_W = 160.0       # chart width; its "F"s sit at x = 0 and +-CHART_W / 4
CAMERA_POS = (0.0, 0.0, 120.0)
CAMERA_TARGET = (0.0, 0.0, -5.0)


def sight_x(z):
    """x of the camera's line of sight to an outer "F", at depth z.

    Lenses nearer the camera than the chart sit a little further in, so each
    one stays centred on its "F".
    """
    return (CHART_W / 4.0) * (CAMERA_POS[2] - z) / (CAMERA_POS[2] - CHART_Z)


LENS_X = sight_x(0.0)

# ── Reference image (the thing the lenses look at) ──────────────────────────
_repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
chart = RefImage(
    os.path.join(_repo, "Library", "Images", "Lens_test_chart.png"),
    center=ti.Vector([0.0, 0.0, CHART_Z]),
    width=CHART_W,                            # 2:1 image, so 80 tall
    normal=ti.Vector([0.0, 0.0, 1.0]),        # faces the camera (+Z)
    up=ti.Vector([0.0, 1.0, 0.0]),
)

# ── Biconvex — intersection of two spheres offset along the optical axis ───
# R = 20, centres 16 either side: aperture 24 across, 8 thick, focal
# length ~20. It glides between NEAR_Z (inside the focal length: upright,
# magnified) and FAR_Z (beyond it: inverted), along its line of sight.
BI_R, BI_OFFSET = 20.0, 16.0
BI_FAR_Z, BI_NEAR_Z = 12.0, CHART_Z + 6.0
_bi_front = Sphere(center=ti.Vector([0.0, 0.0, 0.0]), radius=BI_R)
_bi_back  = Sphere(center=ti.Vector([0.0, 0.0, 0.0]), radius=BI_R)
biconvex = _bi_front.intersection(_bi_back, k=0.0)
biconvex.material = glass


def place_biconvex(z):
    x = -sight_x(z)
    _bi_front.center = ti.Vector([x, 0.0, z - BI_OFFSET])
    _bi_back.center  = ti.Vector([x, 0.0, z + BI_OFFSET])


place_biconvex(BI_FAR_Z)


# ── Plano-concave — a disc with a spherical dish cut into its front face ───
# (See Examples/Features/example_lenses.py for why a full biconcave lens
# isn't representable in one CSG op.)
PC_HALF_T, PC_CUT_R, PC_DISH = 3.0, 14.0, 2.5
_pc_body = Cylinder(
    center=ti.Vector([0.0, 0.0, 0.0]), radius=10.0, height=2.0 * PC_HALF_T,
    orientation=ti.Vector([0.707, 0.0, 0.0, 0.707]),   # axis along z
)
_pc_cutter = Sphere(center=ti.Vector([0.0, 0.0, PC_HALF_T + PC_CUT_R - PC_DISH]),
                    radius=PC_CUT_R)
plano_concave = _pc_body.subtraction(_pc_cutter, k=0.0)
plano_concave.material = glass

# ── Ball lens — a plain glass sphere ────────────────────────────────────────
ball = Sphere(center=ti.Vector([LENS_X, 0.0, 0.0]), radius=9.0)
ball.material = glass

OBJECTS = [chart, biconvex, plano_concave, ball]

# ── Animation timing ────────────────────────────────────────────────────────
HOLD_S, GLIDE_S = 6.0, 3.0   # hold at each end, then glide to the other


def biconvex_z(t):
    """Glide/hold cycle: FAR, glide to NEAR, hold, glide back, hold."""
    period = 2.0 * (HOLD_S + GLIDE_S)
    s = t % period
    if s < HOLD_S:
        a = 0.0
    elif s < HOLD_S + GLIDE_S:
        a = (s - HOLD_S) / GLIDE_S
    elif s < 2.0 * HOLD_S + GLIDE_S:
        a = 1.0
    else:
        a = 1.0 - (s - 2.0 * HOLD_S - GLIDE_S) / GLIDE_S
    a = 0.5 - 0.5 * math.cos(math.pi * a)   # ease in/out
    return BI_FAR_Z + (BI_NEAR_Z - BI_FAR_Z) * a


if __name__ == "__main__":
    scene = Scene(
        name="Lens Refraction",
        res=(1280, 720),
        camera=Camera(pos=CAMERA_POS, target=CAMERA_TARGET),
        objects=OBJECTS,
        show_controls=True,
    )

    scene.precompile()
    scene.set_render_tier(1)   # Ray Traced — refraction needs the path tracer

    t, prev, last_z = 0.0, time.perf_counter(), None
    while scene.window.running:
        now = time.perf_counter()
        t += min(now - prev, 1.0 / 30.0)   # don't jump past the RT compile stall
        prev = now

        z = biconvex_z(t)
        if z != last_z:
            place_biconvex(z)
            # Push the new positions to the GPU (and rebuild the BVH). Only
            # when something moved: every sync restarts RT accumulation.
            scene.sync_objects_to_gpu()
            last_z = z

        scene.camera.update(scene.window, scene.handle_input)
        scene.render()
        scene.show()
