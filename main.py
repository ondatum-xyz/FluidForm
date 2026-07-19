import taichi as ti
ti.init(arch=ti.gpu, offline_cache=True)

import math

from fluidform.GeometryObject import GeometryObject, Material
from fluidform.Infills import Gyroid, SchwarzP, GridLattice
from fluidform.Primitives import Box
from fluidform.SceneRenderer import Scene, Camera, BuildVolume
from fluidform.Assets.Library import MaterialsLibrary
from fluidform.References import Gizmo, RefPlane

# Instantiate objects
geo = GeometryObject()
mat = MaterialsLibrary()

# 1. Sheet-based Gyroid (Solid volume)
gyroid_sheet = Gyroid(period=10.0, thickness=0.5, lattice_type='sheet')

# 2. Skeletal Schwarz P (Thickened surface)
schwarz_skeletal = SchwarzP(period=10.0, thickness=0.5, lattice_type='skeletal')

# Each box gets its own non-overlapping 25-unit-wide slice of X so the three
# material regions tile side by side without needing a second boolean op to
# carve away the neighbours' overlap (the GPU scene format supports only one
# CSG operation per object — see GeometryObject.union/subtraction/intersection).
# Order: red glass, copper, cyan glass — copper in the middle, the two glass
# boxes on opposite ends.
box_1 = Box(center=ti.Vector([-25.0, 25.0, 0.0]), bounds=ti.Vector([12.5, 25.0, 25.0]))
box_2 = Box(center=ti.Vector([25.0, 25.0, 0.0]), bounds=ti.Vector([12.5, 25.0, 25.0]))
box_3 = Box(center=ti.Vector([0.0, 25.0, 0.0]), bounds=ti.Vector([12.5, 25.0, 25.0]))

# Define Build Volume (e.g., 100x100x100 (x,y,z) printing area)
rectangular_chamber = BuildVolume(center=[0.0, 50.0, 0.0], size=[100.0, 100.0, 100.0], shape='box')
# The floor overlay is an unlit flat tint (BuildVolume default alpha 0.8) blended
# over the background — at full alpha it read as a bright, glary plate under the
# golden-hour theme. Dropping it lets more of the (darker) background show through.
rectangular_chamber.floor_alpha = 0.5

box_1.material = mat.red_glass
box_2.material = mat.cyan_glass
box_3.material = mat.copper

# Boolean operations — exactly one op per object (see comment above).
box_1 = box_1.intersection(gyroid_sheet) # Intersection with solid sheet
box_2 = box_2.subtraction(gyroid_sheet) # Subtract the lattice, leaving its voids
box_3 = box_3.intersection(schwarz_skeletal) # Intersection with skeletal lattice

# Surface roughening
# box_1 = box_1.surface_roughen(scale=0.1, magnitude=0.1, octaves=3)
# box_2 = box_2.surface_roughen(scale=0.1, magnitude=0.1, octaves=3)
# box_3 = box_3.surface_roughen(scale=0.25, magnitude=0.25, octaves=3)

# Add fluid points
# TODO: Implement fluid point generation within the void spaces of the lattice structures

# Golden Hour's key light points toward (0.7, 0.25, 0.35) (see Themes.py) —
# the default auto-framed camera (straight down -Z) faces away from it, which
# would leave the sun and god rays entirely out of frame. This camera instead
# sits on the opposite side of the scene from the sun (mirroring its X/Z) and
# looks back across it, so the sun sits high in the background behind the
# objects (backlit/rim look) instead of behind the camera. Elevation (Y) is
# picked independently rather than scaled along the sun direction — doing
# that naively (cam.y = target.y - sun_dir.y * distance) puts the camera
# below the y=0 build plate at any distance long enough to frame the whole
# scene, since sun_dir.y is small relative to its X/Z components.
_sun_dir = (0.7, 0.25, 0.35)
_sun_mag = math.sqrt(_sun_dir[0]**2 + _sun_dir[2]**2)  # horizontal-only
_sun_dir_xz = (_sun_dir[0] / _sun_mag, _sun_dir[2] / _sun_mag)
_cam_target = (0.0, 25.0, 0.0)
_cam_horiz_dist = 145.0
_cam_height = 55.0
hero_camera = Camera(
    pos=(_cam_target[0] - _sun_dir_xz[0] * _cam_horiz_dist,
         _cam_height,
         _cam_target[2] - _sun_dir_xz[1] * _cam_horiz_dist),
    target=_cam_target,
)

# Initialize our components
renderer = Scene(name="Implicit Engine",
                 res=(1280, 720),
                 camera=hero_camera,
                 build_volume=rectangular_chamber,
                 theme="Golden Hour",
                 show_controls=True,
                 objects=[box_1, box_2, box_3])

# Default to physically-based Ray Trace mode so metallic / roughness on copper,
# bronze, etc. actually drive the look.  Standard mode is cel-shading and
# ignores PBR material parameters — switch to it via the controls UI.
renderer.rt_enabled = True

# Skylight is now theme-owned (see Themes.py "Golden Hour" -> skylight_color/
# skylight_intensity) — set_theme() applies it automatically, so no explicit
# override is needed here. Call renderer.set_skylight(...) if a scene needs
# to deviate from the theme's default.

# God rays: radial light shafts from Light 0 (the sun), only visible when
# Light 0 is directional and facing the camera, and only rendered on the
# still/converging RT path (skipped during camera motion for interactivity).
# Tuned to a soft accent rather than an overpowering blown-out sky.
renderer.set_god_rays(
    color=(1.0, 0.85, 0.6),
    intensity=0.35,
    decay=0.96,
    weight=0.6,
    num_samples=48,
    enabled=True,
)

# Boilerplate for the execution loop
# --- Setup ---
is_compiled = False

while renderer.window.running:
    if not is_compiled:
        renderer.precompile()
        is_compiled = True
    else:
        # 3. Normal high-speed rendering
        renderer.camera.update(renderer.window, renderer.handle_input)
        renderer.render()
        renderer.show()