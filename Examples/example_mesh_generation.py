import taichi as ti
import os
import sys

from fluidform.SceneRenderer import Scene, Camera
from fluidform.MarchingCubes import MarchingCubes
from fluidform.Infills import Gyroid
from fluidform.Primitives import Box
from fluidform.Assets.Library import MaterialsLibrary
from fluidform.MeshObject import MeshObject

def trace_lines(frame, event, arg):
    if event != 'line':
        return trace_lines
    co = frame.f_code
    if 'MeshObject' in co.co_filename:
        print(f"[{os.path.basename(co.co_filename)}:{frame.f_lineno}] {co.co_name}")
    return trace_lines

def main():
    """
    This example demonstrates the full cycle of creating an implicit object,
    generating an explicit mesh (STL) from it, and then viewing that mesh.
    """
    ti.init(arch=ti.gpu, offline_cache=True)

    # --- Part 1: Define the Implicit Object to be Meshed ---
    print("Defining the implicit object (a Gyroid inside a Box)...")
    mat_lib = MaterialsLibrary()
    
    # A sheet gyroid creates a solid volume with internal channels
    gyroid = Gyroid(period=15.0, thickness=1.0, lattice_type='sheet')
    
    # Bound it within a box to give it a defined shape
    bounds = Box(center=ti.Vector([0.0, 15.0, 0.0]), bounds=ti.Vector([20.0, 15.0, 20.0]))
    
    # The final implicit object is the intersection of the box and the gyroid
    implicit_object = bounds.intersection(gyroid)
    implicit_object.material = mat_lib.copper

    # Create a temporary, non-rendering scene just to hold the object for meshing
    # The MarchingCubes function needs a Scene object to sample from.
    temp_scene = Scene(objects=[implicit_object], headless=True)

    # --- Part 2: Generate the Mesh using Marching Cubes ---
    output_filename = "generated_gyroid.stl"
    print(f"\nGenerating mesh from the implicit object...")
    print(f"This will sample the SDF at a 128^3 resolution and create '{output_filename}'.")

    # This static method handles the entire process:
    # 1. Creates a voxel grid in memory.
    # 2. Samples the scene's SDF into that grid.
    # 3. Runs the Marching Cubes algorithm to create triangles.
    # 4. Exports the result to an STL file.
    MarchingCubes.export_sdf_to_stl(temp_scene, output_filename, resolution=256)

    print("\nMesh generation complete.")

    # --- Part 3: Display the Generated Mesh ---
    print(f"Loading '{output_filename}' to display the result.")

    if not os.path.exists(output_filename):
        print("Error: The output file was not created.")
        return
    
    # Load the newly created STL file as a MeshObject.
    # This voxelizes it again, but this time for rendering purposes.
    generated_mesh = MeshObject(
        mesh_path=output_filename,
        grid_res=64,
        material=mat_lib.platinum # Give it a different material to show it's a new object
    )

    # Setup camera to view the new mesh automatically
    center = (generated_mesh.bounds_min + generated_mesh.bounds_max) * 0.5
    size = generated_mesh.bounds_max - generated_mesh.bounds_min
    max_dim = max(size[0], size[1], size[2])
    cam_pos = center + ti.Vector([0.0, max_dim * 0.5, max_dim * 2.0])
    camera = Camera(pos=cam_pos, target=center)

    # Create the final scene for viewing the explicit mesh
    viewer_scene = Scene(
        name="Generated Mesh Viewer",
        res=(1280, 720),
        objects=[generated_mesh],
        camera=camera,
        theme="Classic",
        show_controls=True
    )

    print("\n--- Displaying Generated Mesh. Close the window to exit. ---")
    
    while viewer_scene.window.running:
        viewer_scene.camera.update(viewer_scene.window)
        viewer_scene.render()
        viewer_scene.show()

if __name__ == "__main__":
    main()
