"""Edit this file while example_hot_reload.py is running — saves trigger live updates.

Keep the *types* of primitives stable to avoid kernel recompiles.  Changing
positions, sizes, materials, CSG params is instant.  Adding a new primitive
type (e.g. first Helix in the scene) will recompile on the next frame.
"""
import taichi as ti

from fluidform.Primitives import Box, Sphere, Cylinder
from fluidform.Assets.Library import MaterialsLibrary

mat = MaterialsLibrary()


def build():
    a = Box(center=ti.Vector([-12.0, 6.0, 0.0]), bounds=ti.Vector([5.0, 6.0, 5.0]))
    a.material = mat.stainless_steel

    b = Sphere(center=ti.Vector([0.0, 6.0, 0.0]), radius=6.0)
    b.material = mat.cyan_glass

    c = Cylinder(center=ti.Vector([12.0, 6.0, 0.0]), radius=3.0, height=10.0)
    c.material = mat.clear_glass

    return [a, b, c]
