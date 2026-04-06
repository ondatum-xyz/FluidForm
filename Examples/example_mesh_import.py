"""
Mesh Import & Round-Trip Workflow
==================================
Demonstrates importing existing STL / 3MF files into the FluidForm SDF
pipeline and exporting the result back to a polygon mesh.

Workflow:
  1. Load STL (Stanford Bunny) and 3MF (torus) via MeshObject — voxelises
     the mesh into a 128³ SDF grid, enabling ray-march rendering and CSG.
  2. Apply boolean operations on the imported SDF (e.g. intersect with
     a lattice or subtract a cavity).
  3. Export the combined scene SDF back to STL via MarchingCubes — ready
     for slicing and 3D printing.

Requires model files in Examples/Models/:
    Stanford_Bunny_sample.stl
    torus_proc.3mf

Run:
    python Examples/example_mesh_import.py
"""

import taichi as ti
import os

from fluidform.SceneRenderer import Scene, Camera, BuildVolume
from fluidform.MeshObject import MeshObject
from fluidform.GeometryObject import Material
from fluidform.MarchingCubes import MarchingCubes

# 1. Configuration
stl_filename = "Examples/Models/Stanford_Bunny_sample.stl"
mf_filename = "Examples/Models/torus_proc.3mf"

# Check if the STL file exists
if not os.path.exists(stl_filename):
    print(f"Error: '{stl_filename}' not found.")
    print("Please download the Stanford Bunny STL and place it in this directory.")
else:
    print(f"Loading and Voxelizing {stl_filename}...")
    print("This converts the explicit mesh triangles into an Implicit SDF Grid.")

    # 2. Create the MeshObject
    # The MeshObject automatically handles loading the STL and baking the SDF.
    bunny = MeshObject(
        mesh_path=stl_filename,
        grid_res=128,  # Resolution of the voxel grid (e.g., 64, 128, 256)
        material=Material(
            color=[0.85, 0.75, 0.65], # Ceramic-like color
            roughness=0.2,
            metallic=0.0,
            ior=1.45 # Slight porcelain look
        )
    )
    
    # 3. Initialize Scene

    # Define Build Volume (e.g., 100x100x100 (x,y,z) printing area)
    rectangular_chamber = BuildVolume(center=[0.0, 50.0, 0.0], size=[100.0, 100.0, 100.0], shape='box')

    scene = Scene(
        name="Implicit Bunny Viewer",
        res=(1280, 720),
        objects=[bunny],
        build_volume=rectangular_chamber,
        theme="Classic",
        show_controls=True
    )
    
    print("Scene Initialized.")
    print("------------------------------------------------")
    print(" Controls:")
    print("  [LMB] Orbit Camera")
    print("  [RMB] Zoom")
    print("  [MMB] Pan")
    print("  [E]   Export current Implicit SDF back to STL")
    print("  [ESC] Quit")
    print("------------------------------------------------")

    # Boilerplate for the execution loop
    # --- Setup ---
    is_compiled = False

    while scene.window.running:
        if not is_compiled:
            scene.precompile()
            is_compiled = True
        else:
            # Handle Input
            if scene.window.get_event(ti.ui.PRESS):
                if scene.window.event.key == ti.ui.ESCAPE:
                    scene.window.running = False
                elif scene.window.event.key == 'e':
                    # Demonstrate the Marching Cubes export
                    output_file = "bunny_implicit_export.stl"
                    MarchingCubes.export_sdf_to_stl(scene, output_file, resolution=128)

            # Update Camera & Render
            scene.camera.update(scene.window, scene.handle_input)
            scene.render()
            scene.show()

