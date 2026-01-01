import sys
import os
import math
import taichi as ti

# Add the parent directory to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from GeometryObject import GeometryObject
from Primitives import Polyhedron
from SceneRenderer import Scene, BuildVolume
from Library import MaterialsLibrary

ti.init(arch=ti.gpu)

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
# 1. Diamond (Center)
diamond = Polyhedron(points=create_brilliant_cut_points(), center=ti.Vector([0.0, 5.0, 0.0]))
diamond.material = mat_lib.clear_glass
diamond.material.ior = 2.42 # High IOR for sparkle

# 2. Ruby (Left)
ruby = Polyhedron(points=create_icosahedron_points(), center=ti.Vector([-10.0, 5.0, 5.0]))
ruby.material = mat_lib.red_glass
ruby.material.ior = 1.77

# 3. Sapphire (Right)
sapphire = Polyhedron(points=create_bipyramid_points(8), center=ti.Vector([10.0, 5.0, 5.0]))
sapphire.material = mat_lib.blue_glass
sapphire.material.ior = 1.77

# 4. Emerald (Back Left)
emerald = Polyhedron(points=create_emerald_cut_points(), center=ti.Vector([-5.0, 5.0, -8.0]))
emerald.material = mat_lib.green_glass
emerald.material.ior = 1.57

# 5. Amethyst (Back Right)
amethyst = Polyhedron(points=create_octahedron_points(), center=ti.Vector([5.0, 5.0, -8.0]))
amethyst.material = mat_lib.purple_glass
amethyst.material.ior = 1.54

# Define Build Volume
bv = BuildVolume(center=[0.0, 10.0, 0.0], size=[40.0, 20.0, 40.0], shape='box')

@ti.func
def rotate_around(p, center, q):
    p_rel = p - center
    q_inv = ti.Vector([-q.x, -q.y, -q.z, q.w])
    return geo.rotate_vector(p_rel, q_inv) + center

@ti.func
def scene_fn(p):
    t = time_field[None]
    
    # Rotation Quaternion (Y-axis)
    angle = t
    q = ti.Vector([0.0, ti.sin(angle), 0.0, ti.cos(angle)])
    
    d_min = 10000.0
    mat_min = diamond.material
    
    # Render Gems with Rotation
    # Diamond
    d = diamond.SDF(rotate_around(p, diamond.center, q))
    if d < d_min: d_min, mat_min = d, diamond.material
        
    # Ruby
    d = ruby.SDF(rotate_around(p, ruby.center, q))
    if d < d_min: d_min, mat_min = d, ruby.material
        
    # Sapphire
    d = sapphire.SDF(rotate_around(p, sapphire.center, q))
    if d < d_min: d_min, mat_min = d, sapphire.material
        
    # Emerald
    d = emerald.SDF(rotate_around(p, emerald.center, q))
    if d < d_min: d_min, mat_min = d, emerald.material
        
    # Amethyst
    d = amethyst.SDF(rotate_around(p, amethyst.center, q))
    if d < d_min: d_min, mat_min = d, amethyst.material
        
    return d_min, mat_min

def main():
    renderer = Scene(name="Gemstones Collection",
                     res=(1280, 720),
                     build_volume=bv,
                     show_controls=True)
    renderer.camera.cam.position(0, 25, 35)
    renderer.camera.cam.lookat(0, 5, 0)
    
    t = 0.0
    while renderer.window.running:
        renderer.camera.update(renderer.window, renderer.handle_input)
        t += 0.01
        time_field[None] = t
        renderer.render(t, scene_fn)
        renderer.show()

if __name__ == "__main__":
    main()