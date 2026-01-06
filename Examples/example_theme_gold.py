import sys
import os
import taichi as ti

# Add the parent directory to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from SceneRenderer import Scene, BuildVolume
from Primitives import Box
from Library import MaterialsLibrary

def main():
    # Define a custom theme with specific diffuse/specular multipliers
    # This theme boosts specular highlights significantly to emphasize the metallic gold
    gold_theme = {
        'bg_color': [0.05, 0.05, 0.08],
        'floor_color': [0.1, 0.1, 0.1],
        'bbox_color': [0.3, 0.3, 0.3],
        'slice_in': [1.0, 0.5, 0.0],
        'slice_out': [0.0, 0.5, 1.0],
        # Theme-controlled lighting multipliers
        'diffuse': [1.0, 0.95, 0.9],  # Slight warm tint to diffuse
        'specular': [2.5, 2.5, 2.0],  # Strong boost to specular for extra shine
        'lights': [
            {'pos': [0.5, 1.0, 0.5], 'color': [1.0, 0.95, 0.9], 'intensity': 4.0, 'type': 'directional'},
            {'pos': [-20.0, 10.0, 20.0], 'color': [0.2, 0.2, 0.5], 'intensity': 1.5, 'type': 'point'},
            {'pos': [20.0, 5.0, -20.0], 'color': [0.5, 0.3, 0.1], 'intensity': 1.0, 'type': 'point'}
        ]
    }

    # Create a Golden Cube
    mat_lib = MaterialsLibrary()
    cube = Box(center=ti.Vector([0.0, 5.0, 0.0]), bounds=ti.Vector([5.0, 5.0, 5.0]))
    cube.material = mat_lib.gold
    
    # Setup Scene
    bv = BuildVolume(center=[0.0, 10.0, 0.0], size=[30.0, 20.0, 30.0])
    
    renderer = Scene(
        name="Theme Lighting Demo",
        res=(1280, 720),
        build_volume=bv,
        show_controls=True,
        objects=[cube]
    )
    
    # Inject and set the custom theme
    renderer.themes['Gold Showcase'] = gold_theme
    renderer.set_theme('Gold Showcase')
    
    # Position camera
    renderer.camera.cam.position(0, 20, 35)
    renderer.camera.cam.lookat(0, 5, 0)
    
    while renderer.window.running:
        renderer.camera.update(renderer.window, renderer.handle_input)
        renderer.render(0.0)
        renderer.show()

if __name__ == "__main__":
    main()