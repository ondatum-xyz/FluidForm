import sys
import os
import taichi as ti

# Add the parent directory to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fluidform.FluidSystem import FluidSystem
from fluidform.Infills import Gyroid
from fluidform.Primitives import Box
from fluidform.SceneRenderer import Scene, BuildVolume
from fluidform.Assets.Library import MaterialsLibrary

def main():
    ti.init(arch=ti.gpu)

    # 1. Setup Fluid
    # Slightly smaller radius for better flow through gaps
    fluid = FluidSystem(max_particles=60000, radius=0.12)
    
    # Spawn fluid above the gyroid
    fluid.spawn_cube(count=50000, center=ti.Vector([0.0, 55.0, 0.0]), size=10.0)

    # 2. Setup Gyroid Obstacle
    # A sheet gyroid creates nice channels for flow. 
    # Thickness 1.0 ensures walls are thick enough to collide reliably.
    gyroid = Gyroid(period=15.0, thickness=1.0, lattice_type='sheet')
    
    # Bound it within a box so we can see the fluid flow out the bottom
    # We place it in the path of the falling fluid
    bounds = Box(center=ti.Vector([0.0, 15.0, 0.0]), bounds=ti.Vector([20.0, 15.0, 20.0]))
    
    # The visual object (and collision object)
    obstacle = bounds.intersection(gyroid)
    
    mat_lib = MaterialsLibrary()
    obstacle.material = mat_lib.copper

    # 3. Setup Scene
    bv = BuildVolume(center=[0.0, 20.0, 0.0], size=[50.0, 60.0, 50.0])
    
    renderer = Scene(
        name="Fluid in Gyroid",
        res=(1280, 720),
        build_volume=bv,
        show_controls=True,
        objects=[fluid, obstacle]
    )
    
    renderer.camera.cam.position(0, 40, 70)
    renderer.camera.cam.lookat(0, 15, 0)
    
    # 4. Simulation Loop
    while renderer.window.running:
        renderer.camera.update(renderer.window, renderer.handle_input)
        
        # Update physics with the obstacle
        for _ in range(3):
            fluid.update(dt=0.01, obstacle=obstacle)
            
        renderer.render(0.0)
        renderer.show()

if __name__ == "__main__":
    main()