import sys
import os

import taichi as ti
import random

# Add the parent directory to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from GeometryObject import GeometryObject, Material
from Primitives import Spline
from SceneRenderer import Scene, BuildVolume
from Library import MaterialsLibrary

ti.init(arch=ti.gpu)

# Initialize Geometry and Materials
geo = GeometryObject()
mat_lib = MaterialsLibrary()

# Define a custom wood material
wood_mat = Material(
    color=ti.Vector([0.55, 0.27, 0.07]), # Saddle Brown
    alpha=1.0,
    metallic=0.0,
    roughness=0.9,
    ior=1.45
)

# --- Procedural Tree Generation ---

def random_vector_in_cone(direction, angle_rad):
    """Generates a random vector within a cone around 'direction'."""
    # Create an orthogonal basis
    direction = direction.normalized()
    
    # Find a vector not parallel to direction
    helper = ti.Vector([1.0, 0.0, 0.0])
    if abs(direction.dot(helper)) > 0.9:
        helper = ti.Vector([0.0, 1.0, 0.0])
        
    u = direction.cross(helper).normalized()
    v = direction.cross(u).normalized()
    
    # Random polar coordinates
    phi = random.uniform(0, 2 * ti.math.pi)
    r = random.uniform(0, ti.math.tan(angle_rad))
    
    # Construct perturbation in local basis
    perturb = u * (r * ti.math.cos(phi)) + v * (r * ti.math.sin(phi))
    
    return (direction + perturb).normalized()

splines = []

def generate_branch(start_pos, direction, length, radius, depth):
    if depth == 0:
        return

    # Generate control points for this branch
    points = []
    radii = []
    
    num_segments = 6
    curr_pos = start_pos
    curr_dir = direction.normalized()
    
    # Curvature parameters: Tendency to droop (gravity)
    gravity = ti.Vector([0.0, -0.3, 0.0]) * (4 - depth) 
    
    points.append([curr_pos.x, curr_pos.y, curr_pos.z])
    radii.append(radius)
    
    segment_len = length / num_segments
    
    for i in range(num_segments):
        # Perturb direction slightly for organic look (random walk)
        wiggle = ti.Vector([random.uniform(-0.2, 0.2), random.uniform(-0.1, 0.1), random.uniform(-0.2, 0.2)])
        curr_dir = (curr_dir + wiggle + gravity * 0.05).normalized()
        
        curr_pos += curr_dir * segment_len
        
        points.append([curr_pos.x, curr_pos.y, curr_pos.z])
        # Taper radius
        r = radius * (1.0 - 0.5 * ((i + 1) / num_segments))
        radii.append(r)

    # Create Spline
    # Use lower grid resolution for smaller branches to save memory/time
    res = 64 if depth > 2 else 32
    s = Spline(points=points, radii=radii, closed=False, subdivisions=10, grid_res=res, adaptive=True)
    splines.append(s)
    
    # Spawn children
    num_branches = random.randint(2, 3) if depth > 1 else random.randint(1, 2)
    
    for _ in range(num_branches):
        # Spread out
        spread_angle = 1.0 # radians, ~60 degrees
        new_dir = random_vector_in_cone(curr_dir, spread_angle)
        
        # Ensure it's not pointing back too much
        if new_dir.dot(curr_dir) < 0.2:
            new_dir = (new_dir + curr_dir).normalized()
            
        # Flatten out for sprawling look (dampen Y for side branches)
        if depth <= 3:
            new_dir.y *= 0.3
            new_dir = new_dir.normalized()
            
        new_len = length * random.uniform(0.6, 0.8)
        new_rad = radii[-1] * random.uniform(0.7, 0.9) # Start from end radius
        
        generate_branch(curr_pos, new_dir, new_len, new_rad, depth - 1)

# Seed for reproducibility
random.seed(12345)

print("Generating Tree...")
# Root Trunk
root_start = ti.Vector([0.0, 0.0, 0.0])
root_dir = ti.Vector([0.0, 1.0, 0.0])
generate_branch(root_start, root_dir, length=20.0, radius=3.0, depth=4)

print(f"Generated {len(splines)} branch segments.")

# Define Build Volume
bv = BuildVolume(center=[0.0, 25.0, 0.0], size=[80.0, 60.0, 80.0], shape='box')

@ti.func
def scene_fn(p):
    d = 1000.0
    
    # Union all splines
    # Note: Unrolling a loop of ~40 items is fine for Taichi
    for i in ti.static(range(len(splines))):
        d_branch = splines[i].SDF(p)
        d = geo.union(d, d_branch, 1.2) # Smooth blending
        
    return d, wood_mat

def main():
    renderer = Scene(
        name="Sprawling Tree Example", 
        res=(1280, 720), 
        build_volume=bv, 
        show_controls=True,
        theme="Dark"
    )
    
    renderer.camera.cam.position(0, 40, 90)
    renderer.camera.cam.lookat(0, 20, 0)
    
    while renderer.window.running:
        renderer.camera.update(renderer.window, renderer.handle_input)
        renderer.render(0.0, scene_fn)
        renderer.show()

if __name__ == "__main__":
    main()