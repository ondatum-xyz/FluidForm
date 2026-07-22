# FluidForm

<img width="2672" height="1431" alt="FluidForm — Boolean ops with glass and gyroid infill" src="https://github.com/user-attachments/assets/85bbb387-b92e-4d28-a77f-bd7b5c480e0d" />

**GPU-accelerated implicit geometry for 3D printing and visualisation.**
FluidForm is a Python library that represents every shape as a Signed Distance Field (SDF), evaluated in real-time on the GPU via [Taichi](https://taichi-lang.org/). Combine primitives, lattices, and meshes with boolean operations, then render with physically-based ray marching at interactive frame rates.

---

## Features

- **TPMS lattice library** — Gyroid, Schwarz P/D, Lidinoid, Neovius, GridLattice with skeletal and sheet modes
- **Boolean CSG** — union, intersection, subtraction, smooth-blend variants
- **Coordinate warping** — Cartesian, cylindrical, and polar TPMS mapping
- **PBR materials** — metallic, roughness, IOR, glass refraction, emissivity, transparency
- **Surface roughening** — procedural fractal displacement for texturing
- **Mesh import** — STL/3MF → SDF voxel grid (via Trimesh + marching cubes bake)
- **Field-driven geometry** — point cloud density fields that modulate infill thickness
- **Sweep & spline primitives** — paths with variable cross-section radius
- **GPU ray marcher** — BVH spatial acceleration, deferred shading, adaptive LOD, TAA
- **Rendering modes** — Cartoon (instant cel-shading, default) and Ray Trace (progressive path tracer, 5-bounce, ACES tonemapped)
- **Interactive controls** — orbit/pan/zoom, live slice planes, rendering mode switch, video capture

---

## Installation

```bash
git clone https://github.com/GibbinsJosh/FluidForm.git
cd FluidForm
pip install -e .
```

**Requirements:** Python 3.9+, a CUDA / Metal / Vulkan-capable GPU.
Taichi will automatically select the best backend at startup.

---

## Quickstart

```python
import taichi as ti
from fluidform.Primitives import Box
from fluidform.Infills import Gyroid
from fluidform.SceneRenderer import Scene, BuildVolume
from fluidform.Assets.Library import MaterialsLibrary

mat = MaterialsLibrary()

box    = Box(center=ti.Vector([0, 25, 0]), bounds=ti.Vector([20, 20, 20]))
gyroid = Gyroid(period=10.0, thickness=0.8, lattice_type='skeletal')
part   = box.intersection(gyroid)
part.material = mat.copper

bv = BuildVolume(center=[0, 25, 0], size=[60, 60, 60])
scene = Scene(name="Hello FluidForm", res=(1280, 720),
              build_volume=bv, show_controls=True, objects=[part])

is_compiled = False
while scene.window.running:
    if not is_compiled:
        scene.precompile()
        is_compiled = True
    else:
        scene.camera.update(scene.window, scene.handle_input)
        scene.render()
        scene.show()
```

---

## Gallery

### TPMS Lattice Showcase
*8 lattice types — skeletal and sheet modes, glass and metal materials, cylindrical and polar coordinate warping.*

<!-- screenshot: Examples/Basic/example_lattices.py -->

```python
from fluidform.Infills import Gyroid, SchwarzP, SchwarzD, GridLattice
from fluidform.Primitives import Box, Cylinder, Sphere

# Gyroid confined to a copper box — skeletal mode
box     = Box(center=ti.Vector([-25, 5, -20]), bounds=ti.Vector([8, 8, 8]))
gyroid  = Gyroid(period=10.0, thickness=1.5, lattice_type='skeletal')
obj     = box.intersection(gyroid)
obj.material = mat.copper

# Cylindrical Gyroid — warps the lattice around a cylinder axis
cyl        = Cylinder(radius=8.0, height=16.0, center=ti.Vector([-15, 5, 30]))
gyroid_cyl = Gyroid(period=4.0, thickness=1.0).set_cylindrical()
obj_cyl    = cyl.intersection(gyroid_cyl)
obj_cyl.material = mat.orange_glass
```

```
python Examples/Basic/example_lattices.py
```

---

### Lidinoid Heat Exchanger
*Cutaway housing reveals a Lidinoid TPMS core — the same workflow used for metal AM heat exchanger design.*

<!-- screenshot: Examples/Advanced/example_heat_exchanger.py -->

```python
from fluidform.Infills import Lidinoid

core_box = Box(center=ti.Vector([0, 20, 0]), bounds=ti.Vector([15, 20, 15]))
lattice  = Lidinoid(period=8.0, thickness=0.5, lattice_type='skeletal')
core     = core_box.intersection(lattice)
core.material = mat.copper

# Housing shell with corner cutaway to reveal the interior
housing_outer = Box(center=ti.Vector([0, 20, 0]), bounds=ti.Vector([16, 21, 16]))
housing_inner = Box(center=ti.Vector([0, 20, 0]), bounds=ti.Vector([15, 20, 15]))
cutout        = Box(center=ti.Vector([15, 30, 15]), bounds=ti.Vector([10, 15, 10]))
housing       = housing_outer.subtraction(housing_inner).subtraction(cutout)
housing.material = mat.stainless_steel
```

```
python Examples/Advanced/example_heat_exchanger.py
```

---

### Glass Optics — Biconvex, Plano-Concave & Plano-Convex Lenses
*CSG boolean operations build physically accurate lens shapes. The ray marcher renders refraction through each geometry type.*

<!-- screenshot: Examples/Advanced/example_lenses.py -->

```python
# Biconvex lens — intersection of two offset spheres
sphere1      = Sphere(center=center + ti.Vector([0, 0, -8]), radius=15.0)
sphere2      = Sphere(center=center + ti.Vector([0, 0,  8]), radius=15.0)
convex_lens  = sphere1.intersection(sphere2)
convex_lens.material = mat.clear_glass

# Plano-concave lens — subtract one sphere from a cylinder (the GPU scene
# format stores only one CSG op per object, so a symmetric double-concave
# cut needs a different construction — see example_lenses.py)
lens_body    = Cylinder(radius=8.0, height=10.0, center=center,
                        orientation=ti.Vector([0.707, 0, 0, 0.707]))
concave_lens = lens_body.subtraction(cutter)
concave_lens.material = mat.clear_glass
```

```
python Examples/Advanced/example_lenses.py
```

---

### Frosted Glass & Surface Roughening
*Procedural fractal displacement applied at render time — no texture maps needed. Roughness scales from clear to heavily frosted.*

<!-- screenshot: Examples/Advanced/example_glass_materials.py -->

```python
# Clear control sphere
sphere_clear = Sphere(center=ti.Vector([-25, 15, 0]), radius=10.0)
sphere_clear.material = mat.clear_glass

# Light frost — 5-octave noise, small magnitude
sphere_frosted = Sphere(center=ti.Vector([0, 15, 0]), radius=10.0)
sphere_frosted.surface_roughen(scale=1.0, magnitude=0.1, octaves=5)
sphere_frosted.material = mat.clear_glass

# Heavy frost on glass box — tinted blue like arctic ice
box_frost = Box(center=ti.Vector([25, 15, 0]), bounds=ti.Vector([8, 10, 8]))
box_frost.surface_roughen(scale=1.0, magnitude=0.15, octaves=5)
box_frost.material.color = ti.Vector([0.7, 0.85, 1.0])  # Ice tint
```

```
python Examples/Advanced/example_glass_materials.py
```

---

### Swept Pipes & Variable-Radius Splines
*Three pipe construction methods: straight primitive, smooth-union branching sweep, and a helical variable-radius spline pipe.*

<!-- screenshot: Examples/Basic/example_pipes.py -->

```python
from fluidform.Primitives import Pipe, Spline, Sweep

# Branching pipe with smooth fillet at junction (k=3.0)
trunk       = Sweep(path_points=path_1, primitive=pipe_profile, closed=False)
branch      = Sweep(path_points=path_2, primitive=pipe_profile, closed=False)
swept_pipe  = trunk.union(branch, k=3.0)   # smooth blend radius
swept_pipe.material = mat.gold

# Helical variable-radius spline pipe — 3 turns, oscillating wall diameter
outer_spline = Spline(points=helix_path, radii=radii_outer)
inner_spline = Spline(points=helix_path, radii=radii_inner)
csg_pipe     = outer_spline.subtraction(inner_spline)
csg_pipe.material = mat.blue_glass
```

```
python Examples/Basic/example_pipes.py
```

---

### Procedural Fractal Tree
*10-level recursive branching geometry built from `LineSegments` primitives. Leaves use emissive emerald glass for a bioluminescent look.*

<!-- screenshot: Examples/Advanced/example_procedural_tree.py -->

```python
# Each tree level is a separate LineSegments object with its own thickness
lines_obj = LineSegments(vertices=vertices, indices=indices,
                         thickness=max(trunk_thickness * decay**level, 0.12),
                         grid_res=384)  # Fine resolution for thin branches
lines_obj.material = emerald  # alpha=0.6, ior=1.5, roughness=0.1

# Leaf level — slight emissivity for a glowing canopy
if level == max_depth - 1:
    lines_obj.material.emissivity = 0.2
    lines_obj.material.radiance   = ti.Vector([0.0, 0.3, 0.1])
```

```
python Examples/Advanced/example_procedural_tree.py
```

---

### Field-Driven Infill
*A point cloud density field drives the strut thickness of a Gyroid infill — dense regions get thicker walls, sparse regions get thinner. Volumetric field visualisation and live slice planes included.*

<!-- screenshot: Examples/Advanced/example_field_infill.py -->

```python
from fluidform.PointCloud import PointCloud
from fluidform.Field import PointCloudField

# 500-point Gaussian cloud — dense core, sparse edges
pc_field = PointCloudField(res=(64,64,64),
                           bounds_min=(-40,-40,-40),
                           bounds_max=( 40, 40, 40), sigma=3.0)
pc_field.update_field(pc.points, pc.current_count[None])

# Gyroid with field-modulated thickness
gyroid = Gyroid(period=8.0, thickness=0.5)
gyroid.set_field_driven()          # thickness multiplied by field value
obj    = container.intersection(gyroid)
obj.material = mat.platinum
```

```
python Examples/Advanced/example_field_infill.py
```

---

### Mesh Import → Implicit SDF
*STL and 3MF meshes are voxelised into an SDF grid, then rendered with the same ray marcher and PBR materials as native implicit geometry. Export back to STL via marching cubes.*

<!-- screenshot: Examples/Basic/example_mesh_import.py -->

```python
from fluidform.MeshObject import MeshObject
from fluidform.MarchingCubes import MarchingCubes

bunny = MeshObject(
    mesh_path="Examples/Models/Stanford_Bunny_sample.stl",
    grid_res=128,
    material=Material(color=[0.85, 0.75, 0.65], roughness=0.2)  # Ceramic
)

# Round-trip: implicit SDF → mesh export
MarchingCubes.export_sdf_to_stl(scene, "bunny_export.stl", resolution=128)
```

```
python Examples/Basic/example_mesh_import.py
```

---

## All Examples

`Examples/` is split into two tiers — see [Examples/README.md](Examples/README.md) for full descriptions.

| File | What it demonstrates |
|------|----------------------|
| `main.py` | Boolean ops — glass + copper + gyroid sheet |

### Basic — functionality reference (`Examples/Basic/`)

| File | What it demonstrates |
|------|----------------------|
| `example_primitives.py` | All built-in primitives with glass materials |
| `example_lattices.py` | All TPMS types, skeletal/sheet, cylindrical/polar warping |
| `example_pipes.py` | Straight pipe, sweep branching, helical spline |
| `example_mesh_import.py` | STL/3MF import, marching cubes export |
| `example_dynamic_spheres.py` | Real-time GPU sync — solid vs gyroidal spheres in motion |
| `example_references.py` | Reference planes and gizmos |
| `example_sphere_merge_controls.py` | Second GGUI panel driving a live CSG smooth-union merge |

### Advanced — engineering design & beauty (`Examples/Advanced/`)

| File | What it demonstrates |
|------|----------------------|
| `example_heat_exchanger.py` | Lidinoid core in cutaway housing |
| `example_injector_head.py` | Rocket injector head — Thread primitive across all standards |
| `example_procedural_tree.py` | Procedural fractal tree, emissive glass |
| `example_glass_materials.py` | Surface roughening, frosted/tinted glass materials |
| `example_lenses.py` | CSG optical lenses, glass refraction |
| `example_field_infill.py` | Point cloud field → variable-density infill |
| `example_fluid_system.py` | Particle fluid simulation |
| `example_fluid_gyroid.py` | Fluid particles flowing through a gyroid lattice |
| `example_pointcloud.py` | Point cloud rendering and field sampling |
| `example_voxelizer.py` | Scene → solid voxel grid, GPU voxelisation |
| `example_polyhex_meshing.py` | Implicit SDF → hex/polyhedral volume mesh |
| `example_reference_image.py` | Reference image overlay for tracing/matching |

---

## Controls

| Input | Action |
|-------|--------|
| `LMB drag` | Orbit camera |
| `Shift + LMB` / `MMB` | Pan |
| `RMB drag` / scroll | Zoom |
| `R` | Reset camera |
| `O` | Toggle auto-orbit |
| `B` | Cycle out-of-bounds mode |
| `L` / `P` | Toggle bounding box / floor |
| `G` | Toggle reference objects |
| `ESC` | Quit |

The **Controls panel** (opened with `show_controls=True`) provides live access to rendering mode (Cartoon / Ray Trace), slice planes, SDF cache, and video capture.

---

## Performance Notes

FluidForm has two rendering modes selectable at runtime:

**Cartoon mode** (default) — cel-shading with 3-band tone quantisation. Renders in a single visibility pass + shading kernel. TAA accumulation builds anti-aliased frames at no extra per-frame cost when the camera is still. The BVH spatial structure reduces SDF evaluations from O(N) to O(log N).

**Ray Trace mode** — unidirectional path tracer with up to 5 bounces per ray, cosine-weighted hemisphere sampling, and ACES tonemapping. Progressive refinement: each still frame adds one sample; result converges over time. First activation compiles the RT kernel (one-time, ~10–30 s); subsequent mode switches are instant.

| Mode | FPS (1280×720, complex lattice scene) |
|------|--------------------------------------|
| Cartoon (moving) | 30–60 FPS |
| Cartoon (still, TAA) | 30–60 FPS, converges in ~16 frames |
| Ray Trace (per sample) | 0.5–5 FPS depending on scene complexity |

---

## License

MIT
