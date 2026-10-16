"""
Optical Lenses — CSG Boolean Operations
========================================
Lens profiles built entirely from SDF boolean operations (intersection,
subtraction) — plus a second row of related specialty shapes (Ball lens,
Vesica piscis, dome, bowl) constructed the same way.

Layout (2 rows x 4 columns):

  Row 1 — Classic CSG lenses (optical axis along z):
      Biconvex · Plano-Concave · Plano-Convex · Meniscus
  Row 2 — Specialty variants:
      Ball lens · Vesica piscis · CutSphere dome · CutHollowSphere bowl

A red background sphere sits behind the gallery so you can see real
refraction through each lens — in Ray Trace mode (IOR 1.52, roughness 0.0)
the image of the red sphere inverts / shifts / smears characteristically
per lens type.

Run:
    python Examples/Features/example_lenses.py

Startup: about 6 s on a cold kernel cache, about 1 s once cached.
"""

import taichi as ti

from fluidform.primitives import (
    Sphere, Box, Cylinder, CutSphere, CutHollowSphere,
)
from fluidform.scene_renderer import Scene, BuildVolume
from fluidform.assets.library import MaterialsLibrary

mat_lib = MaterialsLibrary()

# Clear glass variant — zero roughness for perfectly crisp refraction
glass = mat_lib.clear_glass
glass.roughness = 0.0

Y = 8.0   # gallery height
# Row z positions — row 1 back (negative z), row 2 front (positive z)
Z_ROW_1 = -12.0
Z_ROW_2 =  12.0

# ── Row 1 — Classic CSG lenses (optical axis along +z) ──────────────────────

# 1. Biconvex — intersection of two spheres offset along the optical axis.
_bi_c = ti.Vector([-30.0, Y, Z_ROW_1])
_bi_a = Sphere(center=_bi_c + ti.Vector([0.0, 0.0, -6.0]), radius=8.0)
_bi_b = Sphere(center=_bi_c + ti.Vector([0.0, 0.0,  6.0]), radius=8.0)
biconvex = _bi_a.intersection(_bi_b, k=0.0)
biconvex.material = glass

# 2. Plano-concave — cylinder body, flat front face, one spherical cut into
#    the back face. A true double-concave "biconcave" lens needs a flat
#    body plus two independent spherical cutters on opposite faces — three
#    shapes combined with two boolean ops — but the GPU scene format stores
#    only one CSG op per object (see GeometryObject._check_csg_chain_depth),
#    and a single cutter centred on the lens axis would drill straight
#    through rather than leaving the thin solid web a real biconcave lens
#    needs at its centre. This is the closest lens actually representable
#    in one op.
_pcv_c = ti.Vector([-10.0, Y, Z_ROW_1])
# Cylinder oriented with its axis along z (rotate 90° about X).
_pcv_body = Cylinder(
    center=_pcv_c, radius=5.0, height=4.0,
    orientation=ti.Vector([0.707, 0.0, 0.0, 0.707]),
)
_pcv_cutter = Sphere(center=_pcv_c + ti.Vector([0.0, 0.0, 8.0]), radius=7.5)
plano_concave = _pcv_body.subtraction(_pcv_cutter, k=0.0)
plano_concave.material = glass

# 3. Plano-convex — sphere intersected with a flat-backed box.
_pc_c = ti.Vector([10.0, Y, Z_ROW_1])
_pc_sphere = Sphere(center=_pc_c + ti.Vector([0.0, 0.0, -4.0]), radius=8.0)
_pc_plane  = Box(center=_pc_c + ti.Vector([0.0, 0.0, 2.0]),
                 bounds=ti.Vector([6.0, 6.0, 4.0]))
plano_convex = _pc_sphere.intersection(_pc_plane, k=0.0)
plano_convex.material = glass

# 4. Meniscus — convex front, concave rear (sphere minus an offset cutter).
#    The cutter's centre is on the +z side, radius larger than the body, so
#    subtracting it carves a concave dish into the lens's back face.
_me_c = ti.Vector([30.0, Y, Z_ROW_1])
_me_body   = Sphere(center=_me_c + ti.Vector([0.0, 0.0, -3.0]), radius=6.0)
_me_cutter = Sphere(center=_me_c + ti.Vector([0.0, 0.0, 10.0]), radius=12.0)
meniscus = _me_body.subtraction(_me_cutter, k=0.0)
meniscus.material = glass

# ── Row 2 — Specialty variants ──────────────────────────────────────────────

# 5. Ball lens — a plain sphere; used in fibre-optic coupling / endoscopy.
ball = Sphere(center=ti.Vector([-30.0, Y, Z_ROW_2]), radius=4.0)
ball.material = glass

# 6. Vesica piscis — a very thin biconvex lens (deeper sphere overlap).
_v_c = ti.Vector([-10.0, Y, Z_ROW_2])
_v_a = Sphere(center=_v_c + ti.Vector([0.0, 0.0, -3.0]), radius=6.0)
_v_b = Sphere(center=_v_c + ti.Vector([0.0, 0.0,  3.0]), radius=6.0)
vesica = _v_a.intersection(_v_b, k=0.0)
vesica.material = mat_lib.cyan_glass

# 7. CutSphere — sphere with a flat cap (a single-primitive plano-convex dome).
dome = CutSphere(
    center=ti.Vector([10.0, Y, Z_ROW_2]),
    radius=5.0,
    cut_height=2.0,
)
dome.material = mat_lib.blue_glass

# 8. CutHollowSphere — thin-walled bowl / meniscus shell.
bowl = CutHollowSphere(
    center=ti.Vector([30.0, Y, Z_ROW_2]),
    radius=5.0,
    cut_height=1.0,
    thickness=0.4,
)
bowl.material = mat_lib.orange_glass

# ── Background — a red sphere behind the gallery so refraction is visible ──
bg_sphere = Sphere(center=ti.Vector([0.0, Y, -45.0]), radius=10.0)
bg_sphere.material = mat_lib.default_grey
bg_sphere.material.color = ti.Vector([0.9, 0.1, 0.1])   # bright red
bg_sphere.material.roughness = 0.2

# ── Scene ───────────────────────────────────────────────────────────────────
bv = BuildVolume(center=[0.0, Y, 0.0], size=[100.0, 50.0, 60.0])

renderer = Scene(
    name="Glass Lenses Showcase",
    res=(1280, 720),
    build_volume=bv,
    show_controls=True,
    objects=[
        biconvex, plano_concave, plano_convex, meniscus,
        ball, vesica, dome, bowl,
        bg_sphere,
    ],
    theme="Classic",
)

is_compiled = False
while renderer.window.running:
    if not is_compiled:
        renderer.precompile()
        is_compiled = True
    else:
        renderer.camera.update(renderer.window, renderer.handle_input)
        renderer.render()
        renderer.show()
