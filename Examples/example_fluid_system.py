import sys
import os
import taichi as ti

# Add the parent directory to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fluidform.FluidSystem import FluidSystem
from fluidform.SceneRenderer import Scene, BuildVolume
from fluidform.Primitives import Box
from fluidform.Assets.Library import MaterialsLibrary

def main():
    # Initialize Taichi
    ti.init(arch=ti.gpu)

    # Create Fluid System
    # Max particles 50k
    fluid = FluidSystem(max_particles=50000, radius=0.15)
    
    # Spawn a block of fluid
    print("Spawning Fluid...")
    # Spawning 20k particles in a cube shape
    fluid.spawn_cube(count=50000, center=ti.Vector([0.0, 15.0, 0.0]), size=10.0)

    # Create a container box (visual only)
    # The physics bounds are currently hardcoded in FluidSystem.py to +/- 20 in X/Z and 0 in Y
    # We create a glass box to visualize these boundaries
    container = Box(center=ti.Vector([0.0, 10.0, 0.0]), bounds=ti.Vector([20.0, 10.0, 20.0]))
    mat_lib = MaterialsLibrary()
    container.material = mat_lib.clear_glass

    # Define Build Volume
    bv = BuildVolume(center=[0.0, 10.0, 0.0], size=[40.0, 20.0, 40.0], shape='box')

    # Initialize Scene
    # We pass the fluid object. SceneRenderer detects it's a FluidSystem and handles it.
    renderer = Scene(
        name="Fluid System Example", 
        res=(1280, 720), 
        build_volume=bv, 
        show_controls=True,
        objects=[fluid, container]
    )
    
    renderer.camera.cam.position(0, 30, 60)
    renderer.camera.cam.lookat(0, 10, 0)
    
    # Simulation Loop
    while renderer.window.running:
        # 1. Handle Input & Camera
        renderer.camera.update(renderer.window, renderer.handle_input)
        
        # 2. Physics Step
        # Run multiple sub-steps for stability
        for _ in range(3):
            fluid.update(dt=0.01)
            
        # 3. Render Scene (Raymarching for static objects)
        renderer.render(0.0)
        
        # 4. Show (Composites Fluid Particles via GGUI)
        renderer.show()

if __name__ == "__main__":
    main()