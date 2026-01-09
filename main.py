import taichi as ti

from fluidform.GeometryObject import GeometryObject, Material
from fluidform.Infills import Gyroid, SchwarzP, GridLattice
from fluidform.Primitives import Box
from fluidform.SceneRenderer import Scene, Camera, BuildVolume
from fluidform.Library import MaterialsLibrary
from fluidform.References import Gizmo, RefPlane

# Instantiate objects
geo = GeometryObject()
mat = MaterialsLibrary()

# 1. Sheet-based Gyroid (Solid volume)
gyroid_sheet = Gyroid(period=16.0, thickness=0.2, lattice_type='sheet')

# 2. Skeletal Schwarz P (Thickened surface)
schwarz_skeletal = SchwarzP(period=12.0, thickness=1.0, lattice_type='skeletal')

box_1 = Box(center=ti.Vector([-12.5, 25.0, 0.0]), bounds=ti.Vector([25.0, 25.0, 25.0]))
box_2 = Box(center=ti.Vector([12.5, 25.0, 0.0]), bounds=ti.Vector([25.0, 25.0, 25.0]))

# Define Build Volume (e.g., 100x100x100 (x,y,z) printing area)
rectangular_chamber = BuildVolume(center=[0.0, 50.0, 0.0], size=[100.0, 100.0, 100.0], shape='box')

box_1.material = mat.red_glass
box_2.material = mat.cyan_glass

# Boolean operations
box_1 = box_1.intersection(gyroid_sheet) # Intersection with solid sheet
box_2 = box_2.intersection(schwarz_skeletal) # Intersection with skeletal lattice

# Initialize our components
renderer = Scene(name="Implicit Engine", res=(1280, 720), camera=None, build_volume=rectangular_chamber, theme="Light", show_controls=True, objects=[box_1, box_2])

# Boilerplate for the execution loop
# --- Setup ---
is_compiled = False

while renderer.window.running:
    if not is_compiled:
        # 1. Show a simple loading screen (fast, no heavy kernel)
        renderer.canvas.set_background_color((0.1, 0.1, 0.1))
        gui = renderer.window.get_gui()
        with gui.sub_window("Loading", 0.4, 0.4, 0.2, 0.1) as w:
            w.text("Compiling GPU Kernels...")
        
        renderer.window.show()
        
        # 2. Trigger the compilation by calling the kernel once
        # This will freeze the window for 5-10 seconds, but the user sees the text above.
        renderer.render(0.0) 
        is_compiled = True
    else:
        # 3. Normal high-speed rendering
        renderer.camera.update(renderer.window, renderer.handle_input)
        renderer.render(0.0)
        renderer.show()