"""
Rocket Injector Head — Thread Primitive Showcase
=================================================
Showcase of the Thread primitive across all supported standards.

Three sections are presented side-by-side in the same scene:

  Section 1 — Thread Family Comparison (rear)
      External bosses from each standard: ISO metric, UNC, UNF,
      NPT tapered pipe, BSP parallel/tapered, and AN aerospace.
      The thread pitch and taper are directly visible in the geometry.

  Section 2 — CSG Tapped Holes (centre)
      The same thread profile subtracted from an aluminium block,
      creating a tapped bore.  This is the typical workflow for
      modelling female thread interfaces in a rocket engine body.

  Section 3 — Rocket Injector Head Assembly (front)
      A compact injector head with:
        • AN-8  (1/2-20 UNF) fuel inlet  — left flank, +X face
        • AN-6  (3/8-24 UNF) oxidiser inlet — right flank, -X face
        • 1/8 NPT instrumentation / pressure-transducer port — top
        • 4× M5 structural mounting bosses — corners, pointing +Y

Console output:
  print_spec() is called for a representative selection of threads.
  list_threads() examples are printed for each family.

Run:
    python Examples/Advanced/example_injector_head.py

Startup: about 5 s on a cold kernel cache, about 1 s once cached.
"""

import math
import taichi as ti

from fluidform.Primitives import (
    Thread, Cylinder, Box, list_threads, lookup_thread,
)
from fluidform.SceneRenderer import Scene, BuildVolume
from fluidform.Assets.Library import MaterialsLibrary

mat = MaterialsLibrary()

# ─────────────────────────────────────────────────────────────────────────────
#  Console: spec printout and catalogue listing
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "═" * 60)
print("  Thread Primitive — Specifications")
print("═" * 60)

Thread("M10").print_spec()
Thread("AN6").print_spec()
Thread("1/4 NPT").print_spec()
Thread("G1/4 BSP").print_spec()
Thread("1/4-28 UNF").print_spec()

print("  Available metric threads :", list_threads("M")[:10], "…")
print("  Available NPT threads    :", list_threads("NPT"))
print("  Available AN threads     :", list_threads("AN"))
print("  Available BSP threads    :", list_threads("BSP")[:6], "…")
print()

# ─────────────────────────────────────────────────────────────────────────────
#  Shared rotation quaternions
# ─────────────────────────────────────────────────────────────────────────────

# Identity (thread axis = +Y, pointing up)
Q_UP    = ti.Vector([0.0, 0.0, 0.0, 1.0])

# +90° around Z axis  → thread axis points in +X direction
Q_POS_X = ti.Vector([0.0, 0.0,  math.sin(math.pi/4), math.cos(math.pi/4)])

# −90° around Z axis  → thread axis points in -X direction
Q_NEG_X = ti.Vector([0.0, 0.0, -math.sin(math.pi/4), math.cos(math.pi/4)])

# +90° around X axis  → thread axis points in +Z direction
Q_POS_Z = ti.Vector([ math.sin(math.pi/4), 0.0, 0.0, math.cos(math.pi/4)])


# ═════════════════════════════════════════════════════════════════════════════
#  SECTION 1 — External thread bosses (standard comparison)
#
#  Arranged in two rows:
#    Row A (z = -55):  Metric + Unified   (most common fastener types)
#    Row B (z = -30):  Pipe + AN          (common in fluid-system plumbing)
#
#  Each thread sits on a short cylinder pedestal so the lead-in / run-out
#  geometry is clearly visible.
# ═════════════════════════════════════════════════════════════════════════════

X_SPACING = 22.0   # mm between thread centres within a row
Z_ROW_A   = -55.0
Z_ROW_B   = -30.0
Y_FLOOR   =   0.0

THREAD_LEN = 20.0  # engagement length for all showcase threads
PEDESTAL_H =  5.0  # height of the display pedestal cylinder

objects = []

# ── Row A: Metric (M6, M8, M10, M12, M16) + UNC (1/4-20) + UNF (1/4-28) ──

row_a_threads = [
    ("M6",        -3 * X_SPACING, mat.stainless_steel, "Metric M6 coarse"),
    ("M8",        -2 * X_SPACING, mat.stainless_steel, "Metric M8 coarse"),
    ("M10",       -1 * X_SPACING, mat.stainless_steel, "Metric M10 coarse"),
    ("M16",        0 * X_SPACING, mat.stainless_steel, "Metric M16 coarse"),
    ("1/4-20",    +1 * X_SPACING, mat.copper,          "1/4-20 UNC"),
    ("1/4-28 UNF",+2 * X_SPACING, mat.copper,          "1/4-28 UNF (finer pitch)"),
    ("#10-32 UNF",+3 * X_SPACING, mat.copper,          "#10-32 UNF (AN small)"),
]

for desig, x, material, label in row_a_threads:
    spec = lookup_thread(desig)
    # Pedestal — diameter = thread major diameter, so threads visually emerge from it
    ped_r = spec.nominal_dia_mm / 2.0 + 1.0
    ped_cy = ti.Vector([x, Y_FLOOR + PEDESTAL_H / 2.0, Z_ROW_A])
    pedestal = Cylinder(radius=ped_r, height=PEDESTAL_H, center=ped_cy)
    pedestal.material = mat.aluminum
    objects.append(pedestal)

    # External thread boss sitting on top of the pedestal
    t_cy = ti.Vector([x, Y_FLOOR + PEDESTAL_H + THREAD_LEN / 2.0, Z_ROW_A])
    boss = Thread(desig, length=THREAD_LEN, center=t_cy)
    boss.material = material
    objects.append(boss)

# ── Row B: Pipe threads (1/8 NPT, 1/4 NPT, G1/4 BSP, R1/4 BSPT) + AN ────

row_b_threads = [
    ("1/8 NPT",    -3 * X_SPACING, mat.copper,         "1/8 NPT (tapered)"),
    ("1/4 NPT",    -1 * X_SPACING, mat.copper,         "1/4 NPT (tapered)"),
    ("G1/4 BSP",   +1 * X_SPACING, mat.stainless_steel,"G1/4 BSP (parallel, 55°)"),
    ("R1/4 BSPT",  +3 * X_SPACING, mat.stainless_steel,"R1/4 BSPT (tapered, 55°)"),
]

for desig, x, material, label in row_b_threads:
    spec = lookup_thread(desig)
    ped_r = spec.nominal_dia_mm / 2.0 + 1.5
    ped_cy = ti.Vector([x, Y_FLOOR + PEDESTAL_H / 2.0, Z_ROW_B])
    pedestal = Cylinder(radius=ped_r, height=PEDESTAL_H, center=ped_cy)
    pedestal.material = mat.aluminum
    objects.append(pedestal)

    t_cy = ti.Vector([x, Y_FLOOR + PEDESTAL_H + THREAD_LEN / 2.0, Z_ROW_B])
    boss = Thread(desig, length=THREAD_LEN, center=t_cy)
    boss.material = material
    objects.append(boss)

# ── Row B continued: AN aerospace (AN4, AN6, AN8, AN12) ───────────────────

an_threads = [
    ("AN4",  -1 * X_SPACING + X_SPACING * 6.5, mat.aluminum, "AN4 (1/4-28 UNF)"),
    ("AN6",  -1 * X_SPACING + X_SPACING * 7.5, mat.aluminum, "AN6 (3/8-24 UNF)"),
    ("AN8",  -1 * X_SPACING + X_SPACING * 8.5, mat.aluminum, "AN8 (1/2-20 UNF)"),
    ("AN12", -1 * X_SPACING + X_SPACING * 9.5, mat.aluminum, "AN12 (3/4-16 UNF)"),
]

# Recenter the AN group
an_xs = [-1.5 * X_SPACING, -0.5 * X_SPACING, 0.5 * X_SPACING, 1.5 * X_SPACING]
an_desigs = ["AN4", "AN6", "AN8", "AN12"]
an_mats   = [mat.aluminum] * 4

for desig, x in zip(an_desigs, an_xs):
    spec = lookup_thread(desig)
    ped_r = spec.nominal_dia_mm / 2.0 + 1.5
    ped_cy = ti.Vector([x + 3.5 * X_SPACING, Y_FLOOR + PEDESTAL_H / 2.0, Z_ROW_B])
    pedestal = Cylinder(radius=ped_r, height=PEDESTAL_H, center=ped_cy)
    pedestal.material = mat.aluminum
    objects.append(pedestal)

    t_cy = ti.Vector([x + 3.5 * X_SPACING, Y_FLOOR + PEDESTAL_H + THREAD_LEN / 2.0, Z_ROW_B])
    boss = Thread(desig, length=THREAD_LEN, center=t_cy)
    boss.material = mat.aluminum
    objects.append(boss)


# ═════════════════════════════════════════════════════════════════════════════
#  SECTION 2 — CSG: Tapped holes cut into aluminium blocks
#
#  Technique: Thread(external=True, ...) used as the CSG subtraction operand.
#  The external thread solid is subtracted from the block, leaving behind the
#  negative-space tapped bore — the "female" thread geometry.
# ═════════════════════════════════════════════════════════════════════════════

Z_CSG     = 0.0
BLOCK_W   = 16.0   # block half-width
BLOCK_H   = 28.0   # block half-height
BLOCK_D   = 10.0   # block half-depth
TAP_LEN   = 22.0   # tap engagement (slightly longer than block to guarantee full cutthrough)

csg_pairs = [
    ("M8",        -2.5 * X_SPACING, "M8 tapped bore"),
    ("M12",       -0.5 * X_SPACING, "M12 tapped bore"),
    ("AN6",       +1.5 * X_SPACING, "AN6 tapped port"),
    ("1/4 NPT",   +3.5 * X_SPACING, "1/4 NPT port (tapered)"),
]

for desig, x, label in csg_pairs:
    block_centre = ti.Vector([x, Y_FLOOR + BLOCK_H, Z_CSG])
    block = Box(
        center=block_centre,
        bounds=ti.Vector([BLOCK_W, BLOCK_H, BLOCK_D]),
    )
    block.material = mat.aluminum

    # The cutting tool: same centre as the block, thread runs up through it
    cut = Thread(desig, length=TAP_LEN, external=True, center=block_centre)
    block.subtraction(cut)   # block - thread_solid  →  tapped bore
    objects.append(block)


# ═════════════════════════════════════════════════════════════════════════════
#  SECTION 3 — Rocket Injector Head Assembly
#
#  Compact cylindrical injector head with:
#    • AN-8  fuel inlet    (left,  thread axis in +X direction)
#    • AN-6  oxidiser inlet (right, thread axis in -X direction)
#    • 1/8 NPT pressure / thermocouple port (top, thread axis in +Y)
#    • 4 × M5 structural mounting bosses (corners, thread axis in +Y)
#
#  All threads are external bosses protruding from the body surface.
#  Subtract each from the injector body to create the female port, then
#  union a mating fitting Thread to show the external boss simultaneously.
# ═════════════════════════════════════════════════════════════════════════════

Z_INJECTOR   = 45.0
IJ_RADIUS    = 30.0   # injector body outer radius (mm)
IJ_HEIGHT    = 35.0   # injector body axial length (mm)
IJ_CENTRE    = ti.Vector([0.0, IJ_HEIGHT / 2.0, Z_INJECTOR])

AN8_LEN  = 22.0   # AN-8 thread engagement
AN6_LEN  = 18.0   # AN-6 thread engagement
NPT_LEN  = 12.0   # 1/8 NPT engagement
M5_LEN   = 10.0   # M5 boss length

# ── Injector body (cylindrical) ────────────────────────────────────────────

injector_body = Cylinder(
    radius=IJ_RADIUS,
    height=IJ_HEIGHT,
    center=IJ_CENTRE,
)
injector_body.material = mat.stainless_steel
objects.append(injector_body)

# ── AN-8 Fuel Inlet — left face (+X thread boss protruding from -X flank) ─
# Thread axis must point in +X (= rotate 90° around Z = Q_NEG_X for -X face)
# The boss sits at x = -IJ_RADIUS, y = mid-height, and protrudes leftward

AN8_SPEC = lookup_thread("AN8")
fuel_boss_centre = ti.Vector([
    -(IJ_RADIUS + AN8_LEN / 2.0),
    IJ_HEIGHT * 0.55,
    Z_INJECTOR,
])
fuel_boss = Thread(
    "AN8",
    length=AN8_LEN,
    center=fuel_boss_centre,
    orientation=Q_NEG_X,    # thread axis = -X direction (points away from body)
    color=(0.2, 0.55, 1.0),
    roughness=0.25,
    metallic=0.9,
)
objects.append(fuel_boss)

# ── AN-6 Oxidiser Inlet — right face (+X protrusion from +X flank) ─────────

AN6_SPEC = lookup_thread("AN6")
ox_boss_centre = ti.Vector([
    +(IJ_RADIUS + AN6_LEN / 2.0),
    IJ_HEIGHT * 0.55,
    Z_INJECTOR,
])
ox_boss = Thread(
    "AN6",
    length=AN6_LEN,
    center=ox_boss_centre,
    orientation=Q_POS_X,    # thread axis = +X direction
    color=(0.85, 0.25, 0.15),
    roughness=0.25,
    metallic=0.9,
)
objects.append(ox_boss)

# ── 1/8 NPT Pressure / Instrumentation Port — top (+Y, default orientation) ─

npt_centre = ti.Vector([0.0, IJ_HEIGHT + NPT_LEN / 2.0, Z_INJECTOR])
npt_port = Thread(
    "1/8 NPT",
    length=NPT_LEN,
    center=npt_centre,
    orientation=Q_UP,
    color=(0.75, 0.75, 0.78),
    roughness=0.3,
    metallic=0.85,
)
objects.append(npt_port)

# ── 4 × M5 Structural Mounting Bosses (corner positions, pointing +Y) ──────

M5_BOSS_R  = IJ_RADIUS * 0.72   # radial offset from body axis
M5_ANGLES  = [45.0, 135.0, 225.0, 315.0]   # degrees around Y axis

for angle_deg in M5_ANGLES:
    a = math.radians(angle_deg)
    bx = M5_BOSS_R * math.cos(a)
    bz = M5_BOSS_R * math.sin(a) + Z_INJECTOR
    by = IJ_HEIGHT + M5_LEN / 2.0
    m5_centre = ti.Vector([bx, by, bz])
    m5_boss = Thread(
        "M5",
        length=M5_LEN,
        center=m5_centre,
        orientation=Q_UP,
        color=(0.8, 0.8, 0.82),
        roughness=0.35,
        metallic=0.8,
    )
    objects.append(m5_boss)

# ── Injector face plate (thin disc closing the bottom) ────────────────────

face_plate = Cylinder(
    radius=IJ_RADIUS,
    height=4.0,
    center=ti.Vector([0.0, -2.0, Z_INJECTOR]),
)
face_plate.material = mat.stainless_steel
objects.append(face_plate)


# ─────────────────────────────────────────────────────────────────────────────
#  Metric / Fine comparison pair — bonus (between sections 1 and 2, z = -15)
#
#  M10 coarse  vs  M10×1.0 fine — same major diameter, visibly different pitch
# ─────────────────────────────────────────────────────────────────────────────

Z_COMPARE  = -15.0
for desig, x, material in [
    ("M10",    -4.0, mat.gold),
    ("M10x1",  +4.0, mat.gold),
]:
    spec = lookup_thread(desig)
    ped_cy = ti.Vector([x, Y_FLOOR + PEDESTAL_H / 2.0, Z_COMPARE])
    pedestal = Cylinder(radius=spec.nominal_dia_mm / 2.0 + 1.0,
                        height=PEDESTAL_H, center=ped_cy)
    pedestal.material = mat.aluminum
    objects.append(pedestal)

    t_cy = ti.Vector([x, Y_FLOOR + PEDESTAL_H + 25.0 / 2.0, Z_COMPARE])
    boss = Thread(desig, length=25.0, center=t_cy)
    boss.material = material
    objects.append(boss)


# ─────────────────────────────────────────────────────────────────────────────
#  Scene setup
# ─────────────────────────────────────────────────────────────────────────────

bv = BuildVolume(
    center=[0.0, 35.0, 0.0],
    size=[160.0, 90.0, 130.0],
    shape='box',
    build_direction=[0, 1, 0],
    self_supporting_angle_deg=45.0,
    layer_height=0.2,
)

renderer = Scene(
    name="Rocket Injector Head — Thread Showcase",
    res=(1280, 720),
    build_volume=bv,
    show_controls=True,
    objects=objects,
    theme="Classic",
)

print(f"  Scene contains {len(objects)} objects.\n")

# ─────────────────────────────────────────────────────────────────────────────
#  Render loop
# ─────────────────────────────────────────────────────────────────────────────

is_compiled = False

while renderer.window.running:
    if not is_compiled:
        renderer.precompile()
        is_compiled = True
    else:
        renderer.camera.update(renderer.window, renderer.handle_input)
        renderer.render()
        renderer.show()
