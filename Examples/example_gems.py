import sys
import os
import math
import taichi as ti

# Add the parent directory to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from FluidForm.GeometryObject import GeometryObject
from FluidForm.Primitives import Polyhedron
from FluidForm.SceneRenderer import Scene, BuildVolume
from FluidForm.Library import MaterialsLibrary



# Global fields
time_field = ti.field(dtype=ti.f32, shape=())

geo = GeometryObject()
mat_lib = MaterialsLibrary()

# --- Point Generators ---
def create_brilliant_cut_points():
    points = []
    # Culet (Bottom tip)
    points.append([0.0, -1.5, 0.0])
    # Girdle (Widest part)
    for i in range(8):
        angle = (i / 8) * 2 * math.pi
        points.append([1.5 * math.cos(angle), 0.5, 1.5 * math.sin(angle)])
    # Table (Top flat area)
    for i in range(8):
        angle = (i / 8) * 2 * math.pi
        points.append([0.8 * math.cos(angle), 1.0, 0.8 * math.sin(angle)])
    return points

def create_icosahedron_points():
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    points = []
    # (0, ±1, ±phi)
    points.append([0, 1, phi]); points.append([0, 1, -phi])
    points.append([0, -1, phi]); points.append([0, -1, -phi])
    # (±1, ±phi, 0)
    points.append([1, phi, 0]); points.append([1, -phi, 0])
    points.append([-1, phi, 0]); points.append([-1, -phi, 0])
    # (±phi, 0, ±1)
    points.append([phi, 0, 1]); points.append([phi, 0, -1])
    points.append([-phi, 0, 1]); points.append([-phi, 0, -1])
    return points

def create_octahedron_points():
    return [
        [1.5, 0, 0], [-1.5, 0, 0],
        [0, 1.5, 0], [0, -1.5, 0],
        [0, 0, 1.5], [0, 0, -1.5]
    ]

def create_emerald_cut_points():
    points = []
    h, w, d = 2.0, 1.0, 1.5
    cut = 0.3
    for y in [-h, h]:
        # Chamfered rectangle corners
        points.append([w - cut, y, d])
        points.append([w, y, d - cut])
        points.append([w, y, -d + cut])
        points.append([w - cut, y, -d])
        points.append([-w + cut, y, -d])
        points.append([-w, y, -d + cut])
        points.append([-w, y, d - cut])
        points.append([-w + cut, y, d])
    return points

def create_bipyramid_points(n=6):
    points = []
    points.append([0, 2.0, 0]) # Top
    points.append([0, -2.0, 0]) # Bottom
    for i in range(n):
        angle = (i / n) * 2 * math.pi
        points.append([1.5 * math.cos(angle), 0, 1.5 * math.sin(angle)])
    return points


# --- Instantiate Gems ---
gems = [
    Polyhedron(points=create_brilliant_cut_points(), center=ti.Vector([0.0, 5.0, 0.0])),
    Polyhedron(points=create_icosahedron_points(), center=ti.Vector([-10.0, 5.0, 5.0])),
    Polyhedron(points=create_bipyramid_points(8), center=ti.Vector([10.0, 5.0, 5.0])),
    Polyhedron(points=create_emerald_cut_points(), center=ti.Vector([-5.0, 5.0, -8.0])),
    Polyhedron(points=create_octahedron_points(), center=ti.Vector([5.0, 5.0, -8.0]))
]

# Assign materials
gems[0].material = mat_lib.clear_glass
gems[0].material.ior = 2.42
gems[0].material.emissivity = 0.5
gems[0].material.radiance = ti.Vector([1.0, 1.0, 1.0]) * 2.0

gems[1].material = mat_lib.red_glass
gems[1].material.ior = 1.77
gems[1].material.emissivity = 0.5
gems[1].material.radiance = ti.Vector([1.0, 0.1, 0.1]) * 3.0

gems[2].material = mat_lib.blue_glass
gems[2].material.ior = 1.77
gems[2].material.emissivity = 0.5
gems[2].material.radiance = ti.Vector([0.1, 0.2, 1.0]) * 3.0

gems[3].material = mat_lib.green_glass
gems[3].material.ior = 1.57
gems[3].material.emissivity = 0.5
gems[3].material.radiance = ti.Vector([0.1, 1.0, 0.2]) * 3.0

gems[4].material = mat_lib.purple_glass
gems[4].material.ior = 1.54
gems[4].material.emissivity = 0.5
gems[4].material.radiance = ti.Vector([0.8, 0.1, 1.0]) * 3.0


# Define Build Volume
bv = BuildVolume(center=[0.0, 10.0, 0.0], size=[40.0, 20.0, 40.0], shape='box')

@ti.func
def scene_fn(p):
    d_min = 1e10
    mat_min = gems[0].material # dummy init
    
    for i in ti.static(range(len(gems))):
        d = gems[i].SDF(p)
        if d < d_min:
            d_min = d
            mat_min = gems[i].material
            
    return d_min, mat_min

def main():
    renderer = Scene(name="Gemstones Collection",
                     res=(1280, 720),
                     build_volume=bv,
                     show_controls=True)
    renderer.camera.cam.position(0, 25, 35)
    renderer.camera.cam.lookat(0, 5, 0)
    
    # Add critical lighting to the scene
    renderer.set_sun_lighting(direction=(0.5, 0.4, 0.5), color=(1.0, 0.9, 0.8), intensity=5.0)
    # Add a ring of point lights
    num_lights = 8
    radius = 200.0
    for i in range(num_lights):
        angle = (i / num_lights) * 2 * math.pi
        light_pos = ti.Vector([radius * math.cos(angle), 10.0, radius * math.sin(angle)])
        #renderer.add_light(position=light_pos, color=(1.0, 0.9, 0.8), intensity=3.0)
    
    t = 0.0
    while renderer.window.running:
        renderer.camera.update(renderer.window, renderer.handle_input)
        t += 0.01
        time_field[None] = t
        
        # Update object orientations for animation
        #angle = t
        #q = ti.Vector([0.0, ti.sin(angle/2.0), 0.0, ti.cos(angle/2.0)])
        #for gem in gems:
        #    gem.orientation = q

        renderer.render(t, scene_fn)
        renderer.show()


if __name__ == "__main__":
    main()