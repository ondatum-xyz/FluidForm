import sys
import os

# Add parent directory to path to allow imports from root
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import taichi as ti
from Infills import Gyroid
from Primitives import Box
from SceneRenderer import Scene, BuildVolume
from Library import MaterialsLibrary

def main():
    # Define Build Volume parameters (200mm cube)
    bv_size = 200.0
    bv_center_vec = ti.Vector([0.0, bv_size / 2.0, 0.0])
    
    # Create Build Volume visualization
    build_vol = BuildVolume(center=bv_center_vec, size=[bv_size, bv_size, bv_size], shape='box')

    # Materials
    mat_lib = MaterialsLibrary()
    
    # Create the container box (Full volume)
    # Bounds are half-extents
    container = Box(center=bv_center_vec, bounds=ti.Vector([bv_size/2.0, bv_size/2.0, bv_size/2.0]))
    container.material = mat_lib.copper # Complex reflection

    # Create dense Gyroid infill
    # Period = 8.0mm, Thickness = 1.5mm
    gyroid = Gyroid(period=8.0, thickness=1.5, center=bv_center_vec)

    # Boolean Intersection: Box AND Gyroid
    # This clips the infinite gyroid to the box
    benchmark_obj = container.intersection(gyroid)

    # Setup Scene
    # Resolution set to 1080p for benchmarking load
    scene = Scene(
        name="Benchmark: Complex Gyroid Infill",
        res=(1920, 1080),
        build_volume=build_vol,
        theme="Dark",
        objects=[benchmark_obj]
    )

    # Set initial camera position to view the whole volume
    scene.camera.cam.position(0, bv_size * 1.5, bv_size * 2.5)
    scene.camera.cam.lookat(0, bv_size / 2.0, 0)

    print("Starting Benchmark Loop...")
    
    is_compiled = False
    while scene.window.running:
        if not is_compiled:
            # Render once to trigger JIT compilation
            scene.show_loading("Compiling Benchmark Kernels...")
            scene.render(0.0)
            is_compiled = True
        else:
            scene.camera.update(scene.window, scene.handle_input)
            scene.render(0.0)
            scene.show()

if __name__ == "__main__":
    main()