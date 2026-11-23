"""
Procedural Tree — Recursive SDF Branching
==========================================
Generates a complex branching tree structure entirely from SDF primitives
using recursive growth rules — no mesh, no triangles.

Each branch is a tapered LineSegment; branching angle, taper ratio, and
segment length decay are all parameterised. The result is a dense fractal
canopy rendered in real time via sphere tracing.

Highlights:
  - Hundreds of individual SDF primitives composed into a single scene
  - BVH acceleration keeps frame rate interactive despite scene complexity
  - Demonstrates the scalability of implicit geometry vs polygon meshes

Run:
    python Examples/Features/example_procedural_tree.py

Startup: about 4 s (the branches' distance grids bake on the GPU; about
25 s without one, where they bake in NumPy).
"""

import sys
import os
import numpy as np
import math

from fluidform.primitives import LineSegments
from fluidform.scene_renderer import Scene, BuildVolume
from fluidform.assets.library import MaterialsLibrary
from fluidform.geometry_object import Material

def main():
    mat_lib = MaterialsLibrary()
    
    # Define local emerald material
    emerald = Material(
        color=(0.1, 0.7, 0.3),
        alpha=0.6,
        metallic=0.0,
        roughness=0.1,
        ior=1.5,
        diffusivity=0.2,
        emissivity=0.0,
        radiance=(0.0, 0.0, 0.0)
    )

    # Dictionary to store segments by level: level -> list of (start_pos, end_pos)
    segments_by_level = {}



    # --- Fractal Generation Parameters ---
    max_depth = 10
    trunk_length = 15.0
    trunk_thickness = 1.5
    length_decay = 0.75
    thickness_decay = 0.7
    branch_angle = np.radians(25)
    
    # Dictionary to store segments by level: level -> list of (start_pos, end_pos)
    segments_by_level = {}

    def rotation_matrix(axis, theta):
        """
        Return the rotation matrix associated with counterclockwise rotation about
        the given axis by theta radians.
        """
        axis = axis / np.sqrt(np.dot(axis, axis))
        a = np.cos(theta / 2.0)
        b, c, d = -axis * np.sin(theta / 2.0)
        aa, bb, cc, dd = a * a, b * b, c * c, d * d
        bc, ad, ac, ab, bd, cd = b * c, a * d, a * c, a * b, b * d, c * d
        return np.array([[aa + bb - cc - dd, 2 * (bc - ad), 2 * (bd + ac)],
                         [2 * (bc + ad), aa + cc - bb - dd, 2 * (cd - ab)],
                         [2 * (bd - ac), 2 * (cd + ab), aa + dd - bb - cc]])

    def generate_tree(start, direction, length, thickness, level):
        if level >= max_depth:
            return

        end = start + direction * length

        # Store segment
        if level not in segments_by_level:
            segments_by_level[level] = []
        segments_by_level[level].append((start, end))

        # Calculate coordinate frame for branching
        # Arbitrary up vector to define a local frame
        up = np.array([0.0, 1.0, 0.0])
        if abs(np.dot(direction, up)) > 0.9:
            up = np.array([0.0, 0.0, 1.0])
        
        right = np.cross(direction, up)
        right /= np.linalg.norm(right)
        
        # Symmetric Branching
        # Generate N branches distributed radially
        num_branches = 3 if level < 2 else 2
        
        # Offset start for children to blend better (overlap)
        child_start = end - direction * (thickness * 0.5)
        
        new_len = length * length_decay
        new_thick = thickness * thickness_decay
        
        for i in range(num_branches):
            # Rotate around 'right' to pitch out
            rot = rotation_matrix(right, branch_angle)
            
            # Rotate around 'direction' to distribute radially
            # Add a phase shift based on level to avoid planar look if num_branches=2
            phase = np.pi / 2.0 if num_branches == 2 else 0.0
            angle_offset = (i / num_branches) * 2 * np.pi + phase
            twist = rotation_matrix(direction, angle_offset)
            
            new_dir = np.dot(twist, np.dot(rot, direction))
            
            generate_tree(child_start, new_dir, new_len, new_thick, level + 1)

    print("Generating Symmetric Fractal Tree...")
    start_pos = np.array([0.0, 0.0, 0.0])
    start_dir = np.array([0.0, 1.0, 0.0])
    generate_tree(start_pos, start_dir, trunk_length, trunk_thickness, 0)

    # --- Create Scene Objects ---
    scene_objects = []
    
    # The finest levels all clamp to the same thickness (below), so they share
    # one baked grid: each grid is an exact bake (a GPU compute pass, or NumPy
    # where there is no GPU), and its cost grows with the cube of its resolution.
    merge_from = 7
    for level in range(merge_from + 1, max_depth):
        segments_by_level[merge_from] += segments_by_level.pop(level)

    print("Baking SDFs for each level...")
    for level in sorted(segments_by_level.keys()):
        segs = segments_by_level[level]
        
        vertices = []
        indices = []
        idx_counter = 0
        
        for start, end in segs:
            vertices.append(start)
            vertices.append(end)
            indices.append([idx_counter, idx_counter + 1])
            idx_counter += 2
            
        # Calculate thickness for this level
        # Clamp minimum thickness to avoid aliasing artifacts on the grid
        thickness = max(trunk_thickness * (thickness_decay ** level), 0.12)
        
        # Create LineSegments object
        # We use a higher grid resolution for finer branches to ensure they don't disappear
        res = 96
        if level >= 4: res = 160
        if level >= merge_from: res = 256
        
        lines_obj = LineSegments(vertices=vertices, indices=indices, thickness=thickness, grid_res=res)
        
        # All one material: Emerald
        lines_obj.material = emerald
        
        # Make leaves slightly emissive for a magical look
        if level == merge_from:
            lines_obj.material.emissivity = 0.2
            lines_obj.material.radiance = (0.0, 0.3, 0.1)

        scene_objects.append(lines_obj)

    print(f"Tree generated with {len(scene_objects)} layers.")

    # --- Setup Scene ---
    bv = BuildVolume(center=[0.0, 25.0, 0.0], size=[60.0, 60.0, 60.0])
    
    renderer = Scene(
        name="Fractal Tree Example",
        res=(1280, 720),
        build_volume=bv,
        show_controls=True,
        objects=scene_objects,
        theme="Classic"
    )
    
    renderer.camera.cam.position(0, 40, 80)
    renderer.camera.cam.lookat(0, 20, 0)
    
    # Lighting
    renderer.set_sun_lighting(direction=(0.5, 0.8, 0.5), intensity=2.0)
    
    while renderer.window.running:
        renderer.camera.update(renderer.window, renderer.handle_input)
        renderer.render()
        renderer.show()

if __name__ == "__main__":
    main()
