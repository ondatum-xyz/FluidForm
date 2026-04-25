import taichi as ti
ti.init(arch=ti.gpu, offline_cache=True)

from fluidform.GeometryObject import GeometryObject, Material
from fluidform.Infills import Gyroid, SchwarzP, GridLattice
from fluidform.Primitives import Box
from fluidform.SceneRenderer import Scene, Camera, BuildVolume
from fluidform.Assets.Library import MaterialsLibrary
from fluidform.References import Gizmo, RefPlane

# Instantiate objects
geo = GeometryObject()
mat = MaterialsLibrary()

# 1. Sheet-based Gyroid (Solid volume)
gyroid_sheet = Gyroid(period=10.0, thickness=0.5, lattice_type='sheet')

# 2. Skeletal Schwarz P (Thickened surface)
schwarz_skeletal = SchwarzP(period=10.0, thickness=0.5, lattice_type='skeletal')

box_1 = Box(center=ti.Vector([-12.5, 25.0, 0.0]), bounds=ti.Vector([25.0, 25.0, 25.0]))
box_2 = Box(center=ti.Vector([12.5, 25.0, 0.0]), bounds=ti.Vector([25.0, 25.0, 25.0]))
box_3 = Box(center=ti.Vector([0.0, 25.0, 0.0]), bounds=ti.Vector([25.0, 25.0, 25.0]))

# Define Build Volume (e.g., 100x100x100 (x,y,z) printing area)
rectangular_chamber = BuildVolume(center=[0.0, 50.0, 0.0], size=[100.0, 100.0, 100.0], shape='box')

box_1.material = mat.red_glass
box_2.material = mat.cyan_glass
box_3.material = mat.copper

# Boolean operations
box_1 = box_1.intersection(gyroid_sheet) # Intersection with solid sheet
box_2 = box_2.subtraction(gyroid_sheet) # Union with skeletal lattice

box_3 = box_3.intersection(schwarz_skeletal) # Difference with skeletal lattice
box_3 = box_3.subtraction(box_1) # Subtract box_1 from box_3
box_3 = box_3.subtraction(box_2) # Subtract box_2 from box_3

# Surface roughening
# box_1 = box_1.surface_roughen(scale=0.1, magnitude=0.1, octaves=3)
# box_2 = box_2.surface_roughen(scale=0.1, magnitude=0.1, octaves=3)
# box_3 = box_3.surface_roughen(scale=0.25, magnitude=0.25, octaves=3)

# Add fluid points
# TODO: Implement fluid point generation within the void spaces of the lattice structures

# Initialize our components
renderer = Scene(name="Implicit Engine",
                 res=(1280, 720),
                 camera=None,
                 build_volume=rectangular_chamber,
                 theme="Classic",
                 show_controls=True,
                 objects=[box_1, box_2, box_3])

# Default to physically-based Ray Trace mode so metallic / roughness on copper,
# bronze, etc. actually drive the look.  Standard mode is cel-shading and
# ignores PBR material parameters — switch to it via the controls UI.
renderer.rt_enabled = True

# Boilerplate for the execution loop
# --- Setup ---
is_compiled = False

while renderer.window.running:
    if not is_compiled:
        renderer.precompile()
        is_compiled = True
    else:
        # 3. Normal high-speed rendering
        renderer.camera.update(renderer.window, renderer.handle_input)
        renderer.render()
        renderer.show()