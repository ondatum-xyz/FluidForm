"""
ShapeKernel — Implicit Superellipsoid
=======================================
FluidForm equivalent of Ex_ImplicitSuperEllipsoid.cs

A superellipsoid is parameterised by ε₁, ε₂ ∈ (0, ∞):
  |x/a|^(2/ε₁) + |y/b|^(2/ε₁) + |z/c|^(2/ε₂) = 1

  ε → 0  : cube / octahedron family
  ε = 1  : exact sphere (or ellipsoid)
  ε → ∞  : flat disc / cylinder

FluidForm doesn't have a superellipsoid primitive, but provides exact SDFs for
the same key shapes in the spectrum:

  Octahedron   ≈ ε = 0.1  (sharp, diamond-like)
  Ellipsoid    ≈ ε = 1.0  (smooth, sphere-like)
  RoundedBox   ≈ ε = 2.0  (cube with smooth edges)

Three shapes are displayed — matching the three epsilon values in Ex_ImplicitSuperEllipsoid.cs.

Run:
    python Examples/ShapeKernel/example_superellipsoid.py
"""

import taichi as ti

from fluidform.Primitives import Octahedron, Ellipsoid, RoundedBox
from fluidform.SceneRenderer import Scene, BuildVolume, Camera
from fluidform.Assets.Library import MaterialsLibrary

mat = MaterialsLibrary()

# ε ≈ 0.1 — sharp, polyhedral: Octahedron
#   IQ sdOctahedron is an exact SDF for a regular octahedron
octa = Octahedron(
    center=ti.Vector([-20.0, 6.0, 0.0]),
    size=7.0,
)
octa.material = mat.stainless_steel

# ε = 1.0 — smooth sphere-like: Ellipsoid
#   Ellipsoid with equal radii = sphere; stretch one axis for variation
ellipsoid = Ellipsoid(
    center=ti.Vector([0.0, 6.0, 0.0]),
    radii=ti.Vector([5.0, 7.0, 5.0]),   # slightly elongated vertically
)
ellipsoid.material = mat.copper

# ε ≈ 2.0 — cube-like with smooth edges: RoundedBox
#   radius = corner/edge rounding; larger radius → more sphere-like
rounded = RoundedBox(
    center=ti.Vector([20.0, 6.0, 0.0]),
    bounds=ti.Vector([5.0, 5.0, 5.0]),
    radius=2.0,   # large rounding ≈ high ε
)
rounded.material = mat.gold

bv = BuildVolume(center=[0.0, 7.0, 0.0], size=[55.0, 22.0, 18.0], shape='box')
camera = Camera(pos=(0, 22, 52), target=(0, 6, 0))

scene = Scene(
    name="ShapeKernel — Superellipsoid Family",
    res=(1280, 720),
    build_volume=bv,
    camera=camera,
    show_controls=True,
    objects=[octa, ellipsoid, rounded],
)

is_compiled = False
while scene.window.running:
    if not is_compiled:
        scene.precompile()
        is_compiled = True
    else:
        scene.camera.update(scene.window, scene.handle_input)
        scene.render()
        scene.show()
