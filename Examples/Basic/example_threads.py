"""
Threads
=======
The Thread primitive: real thread standards as analytic SDF geometry.

  Thread("M8")                      external thread boss (a bolt shank)
  Thread("1/4 NPT")                 tapered pipe thread, the taper is visible
  block.subtraction(Thread(...))    a tapped hole: subtract the thread from a
                                    block and the negative is left behind
  list_threads("AN")                every designation a standard provides

Layout (back to front):

  Back row  — Six external threads, one per standard family, all standing on
              short pedestals: ISO metric, UNC, UNF, NPT (tapered), BSP and
              AN aerospace. Compare the pitch and the NPT taper.
  Front row — A tapped M10 hole in an aluminium block, and a matching M10
              bolt (Thread + hex head) standing beside it; then a second block
              with a tilted thread cut to show `orientation=`.

Thread axis is local +Y. Use a quaternion `orientation=` to point it
elsewhere. `length` defaults to five full turns.

Run:
    python Examples/Basic/example_threads.py

Startup: about 4.5 s on a cold kernel cache, under 1 s once cached.
"""

import math

import taichi as ti

from fluidform.primitives import Thread, Cylinder, Box, HexPrism, list_threads
from fluidform.scene_renderer import Scene, BuildVolume, Camera
from fluidform.assets.library import MaterialsLibrary

mat = MaterialsLibrary()

# Discover valid designations.
print("AN threads:   ", list_threads("AN"))
print("NPT threads:  ", list_threads("NPT"))
print("Metric (M1x): ", list_threads("M1"))

Y = 0.0            # floor height
SPACING = 22.0
LEN = 16.0         # engagement length of each external thread
PED_H = 3.0

# ── Back row — one external thread per standard ─────────────────────────────

families = [
    ("M8",         mat.stainless_steel),   # ISO metric coarse
    ("1/4-20",     mat.stainless_steel),   # Unified coarse (UNC)
    ("1/4-28 UNF", mat.copper),            # Unified fine, tighter pitch
    ("1/4 NPT",    mat.copper),            # tapered pipe thread
    ("G1/4 BSP",   mat.gold),              # Whitworth 55° parallel pipe
    ("AN6",        mat.aluminum),          # aerospace flare fitting
]

objects = []
x0 = -SPACING * (len(families) - 1) / 2.0
for i, (designation, material) in enumerate(families):
    x = x0 + i * SPACING
    t = Thread(designation, length=LEN,
               center=ti.Vector([x, Y + PED_H + LEN / 2.0, -26.0]))
    t.material = material
    ped = Cylinder(radius=t.major_r + 2.0, height=PED_H,
                   center=ti.Vector([x, Y + PED_H / 2.0, -26.0]))
    ped.material = mat.aluminum
    objects += [t, ped]

# ── Front row — tapped hole (CSG) and a matching bolt ───────────────────────

# The thread solid is subtracted from the block, leaving the thread's negative
# as the tapped hole. The cutter is a little longer than the block so the hole
# breaks through both faces.
BLOCK_H = 8.0
block_c = ti.Vector([-26.0, Y + BLOCK_H / 2.0, 28.0])
block = Box(center=block_c, bounds=ti.Vector([11.0, BLOCK_H / 2.0, 11.0]))
block.material = mat.aluminum
block.subtraction(Thread("M10", length=BLOCK_H + 4.0, center=block_c))
objects.append(block)

# The matching M10 bolt: threaded shank on a hex head.
bolt_x, shank_len = 0.0, 14.0
bolt = Thread("M10", length=shank_len,
              center=ti.Vector([bolt_x, Y + shank_len / 2.0, 28.0]))
bolt.material = mat.stainless_steel
head = HexPrism(center=ti.Vector([bolt_x, Y + shank_len + 2.5, 28.0]),
                radius=7.0, height=5.0)
head.material = mat.stainless_steel
objects += [bolt, head]

# A second tapped block with the thread tilted 30° about Z, showing the
# `orientation=` quaternion. The cutter and its axis tilt together.
tilt = math.radians(30.0)
q_tilt = ti.Vector([0.0, 0.0, math.sin(tilt / 2.0), math.cos(tilt / 2.0)])
block2_c = ti.Vector([26.0, Y + BLOCK_H / 2.0, 28.0])
block2 = Box(center=block2_c, bounds=ti.Vector([11.0, BLOCK_H / 2.0, 11.0]))
block2.material = mat.copper
block2.subtraction(Thread("M8", length=BLOCK_H + 10.0, center=block2_c,
                          orientation=q_tilt))
objects.append(block2)

# ── Scene ───────────────────────────────────────────────────────────────────

bv = BuildVolume(center=[0.0, 12.0, 0.0], size=[160.0, 40.0, 90.0])

scene = Scene(
    name="Threads",
    res=(1280, 720),
    build_volume=bv,
    camera=Camera(pos=(0.0, 58.0, 96.0), target=(0.0, 6.0, 4.0)),
    show_controls=True,
    objects=objects,
    theme="Classic",
)

scene.start()
