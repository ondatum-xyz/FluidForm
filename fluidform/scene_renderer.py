import logging
import os
import contextlib

import taichi as ti
import numpy as np
import time as _time
import math as _math
import warnings as _warnings

from .geometry_object import Material, GeometryObject
from .references import References, _srgb_to_linear
from .assets.themes import themes
from .point_cloud import PointCloud
from .fluid_system import FluidSystem
from .undo_stack import UndoStack
from .window_title import strip_fps_from_window_titles
from . import __version__, grid_ops, scene_sampling
from .grid_store import GridStore
from .scene_io import (
    _PRIMITIVE_ATTRS, _extract_material, _SKIP_CLASSES, _vec_to_list,
    _apply_material, _make_obj,
)
from ._runtime import enable_console_logging, ensure_init

log = logging.getLogger("fluidform")

# Classes whose SDF reads a grid or table of their own baked at construction
# (Python-side, via trimesh/quickhull/Catmull-Rom baking). Their box comes
# from that grid's grid_min/grid_max (or bounds_min/bounds_max).
_GRID_BACKED_TYPE_NAMES = {
    'Polyhedron', 'Spline', 'Sweep', 'LineSegments', 'RevolutionSolid', 'MeshObject',
}


def _is_grid_backed(obj) -> bool:
    """True for the classes above and any library object that sets
    `direct_sdf = True` (references, point clouds, evolving sections, the
    fractal manifold): their box is their own grid_min/grid_max."""
    return obj.__class__.__name__ in _GRID_BACKED_TYPE_NAMES or bool(getattr(obj, 'direct_sdf', False))


def _is_composed(obj) -> bool:
    """True once an operator (CSG, a warp, tile...) has been applied: the
    object's box is then the one proven from its IR."""
    built = getattr(obj, '_ir_built', None)
    return bool(built is not None and built())


def _require_ir(objects):
    """Raise for an object FluidForm can't evaluate (a user class with a
    Taichi `.SDF` of its own): the error names CustomSDF. Other failures
    are left for the viewer to report."""
    from .ir.from_objects import DirectSDFError
    for obj in objects:
        try:
            obj.to_ir()
        except DirectSDFError:
            raise
        except Exception:
            pass


def _ir_finite_bounds(tree):
    """analysis.finite_bounds(tree)."""
    from .ir import analysis
    return analysis.finite_bounds(tree)


def _quat_rotate_np(q, v):
    """Rotate a numpy vec3 `v` by quaternion `q` = [x, y, z, w] (numpy, CPU-side).

    Mirrors GeometryObject.rotate_vector's @ti.func formula exactly, for use
    in _update_bounds' Python-side box computation.
    """
    q_xyz = q[:3]
    uv = np.cross(q_xyz, v)
    uuv = np.cross(q_xyz, uv)
    return v + 2.0 * (q[3] * uv + uuv)


def _world_aabb_from_local(center, orientation, local_min, local_max):
    """Rotate+translate a conservative local-frame box (as returned by
    GeometryObject.aabb_hint()) by `center`/`orientation` into a world-space
    axis-aligned box.

    Transforms all 8 corners (rather than e.g. a circumscribing-sphere
    shortcut) so the box stays exactly conservative — no looser than it has
    to be — under an arbitrary rotation.
    """
    c = np.array([float(center[0]), float(center[1]), float(center[2])])
    lo = np.array([float(local_min[0]), float(local_min[1]), float(local_min[2])])
    hi = np.array([float(local_max[0]), float(local_max[1]), float(local_max[2])])
    if orientation is None:
        return c + lo, c + hi
    q = np.array([float(orientation[0]), float(orientation[1]),
                  float(orientation[2]), float(orientation[3])])
    corners = np.array([
        [lo[0] if bx == 0 else hi[0],
         lo[1] if by == 0 else hi[1],
         lo[2] if bz == 0 else hi[2]]
        for bx in (0, 1) for by in (0, 1) for bz in (0, 1)
    ])
    world_corners = c + np.array([_quat_rotate_np(q, corner) for corner in corners])
    return world_corners.min(axis=0), world_corners.max(axis=0)


LightStruct = ti.types.struct(
    pos=ti.math.vec3,
    color=ti.math.vec3,
    intensity=ti.f32,
    type=ti.i32
)

SliceStruct = ti.types.struct(
    data=ti.math.vec4,
    state=ti.i32,
    visuals=ti.i32
)

# Scene-wide uniforms written by sync_uniforms() on the CPU and read inside
# kernels via self.uniforms[None].  Packing these into a struct eliminates the
# 17 extra kernel parameters that were previously causing long compile times
# and a large number of compiled specialisations.
SceneUniforms = ti.types.struct(
    has_bv          = ti.i32,
    bv_center       = ti.math.vec3,
    bv_bounds       = ti.math.vec3,
    bv_shape        = ti.i32,
    bv_bbox_color   = ti.math.vec3,
    bv_floor_color  = ti.math.vec3,
    bv_thickness    = ti.f32,
    bv_bbox_alpha   = ti.f32,
    bv_floor_alpha  = ti.f32,
    show_bbox       = ti.i32,
    show_floor      = ti.i32,
    bg_color        = ti.math.vec3,
    sky_zenith_color = ti.math.vec3,
    slice_color_in  = ti.math.vec3,
    slice_color_out = ti.math.vec3,
    theme_diffuse   = ti.math.vec3,
    theme_specular  = ti.math.vec3,
    use_gradient    = ti.i32,
    slice_sdf_density = ti.f32,
    # Skylight: constant diffuse ambient fill independent of HDRI/bg_color.
    skylight_enabled   = ti.i32,
    skylight_color     = ti.math.vec3,
    skylight_intensity = ti.f32,
)

# ── Overhang overlay colour ramp ────────────────────────────────────────────
# One definition, used by the viewport overlay (Scene.apply_overhang_overlay)
# and sampled for the Build tab's colour bar (overhang_ramp), so the two
# can't drift apart (issue #135).
OVERHANG_OK   = (0.10, 0.90, 0.25)   # green  — self-supporting
OVERHANG_NEAR = (1.00, 0.80, 0.05)   # yellow — near / at the threshold
OVERHANG_OVER = (0.95, 0.10, 0.10)   # red    — needs support


def _overhang_tint(dot_val, sin_thresh):
    """The overlay colour and blend weight (times the overlay's alpha) for faces
    whose normal · build direction is ``dot_val`` (an array), against a threshold
    of ``sin_thresh`` = sin(self-supporting angle from vertical): an (n, 3) colour
    array and an (n,) weight array. The WGSL overlay (``wgsl_scene``) is the same
    function.

    Faces up or sideways: a light green tint. Faces down but within the
    threshold: green toward yellow as they near it, half strength. Past it:
    yellow → red with severity, full strength."""
    dot_val = np.asarray(dot_val, np.float64)
    ok, marg, over = (np.array(c, np.float64) for c in (OVERHANG_OK, OVERHANG_NEAR, OVERHANG_OVER))
    col = np.tile(ok, (dot_val.size, 1))
    weight = np.full(dot_val.size, 0.25)
    past = dot_val < -sin_thresh
    near = ~past & (dot_val < 0.0)
    severity = np.clip((-dot_val - sin_thresh) / max(1.0 - sin_thresh, 1e-4), 0.0, 1.0)[past, None]
    col[past] = marg + (over - marg) * severity
    weight[past] = 1.0
    t_marg = (-dot_val[near] / max(sin_thresh, 1e-4))[:, None]
    col[near] = ok + (marg - ok) * (t_marg * 0.6)
    weight[near] = 0.5
    return col, weight


def overhang_ramp(n, threshold):
    """The overlay's colours for ``n`` overhang angles evenly spaced from 0
    (a vertical wall) to 90° (a flat ceiling), against a self-supporting
    angle of ``threshold`` radians: an (n, 4) float32 array of r, g, b and
    the overlay's blend weight (0.25 / 0.5 / 1). Runs the overlay's own
    colour function, ``_overhang_tint``."""
    n = int(n)
    # Overhang angle past vertical, 0 (a wall) to 90° (a flat ceiling).
    a = np.arange(n, dtype=np.float64) / max(n - 1, 1) * (0.5 * np.pi)
    col, weight = _overhang_tint(-np.sin(a), np.sin(float(threshold)))
    return np.concatenate([col, weight[:, None]], axis=1).astype(np.float32)


@ti.data_oriented
class BuildVolume:
    """
    Defines the usable print volume of a 3D printer or CNC machine.

    Parameters
    ----------
    center : sequence of 3 floats
        World-space centre of the build volume.
    size : sequence of 3 floats
        Full extents (width, height, depth) in scene units.
    shape : str
        ``'box'`` (default) or ``'cylinder'`` for delta / round-bed printers.
    build_direction : sequence of 3 floats
        Unit vector pointing in the layer-stacking direction (i.e. the
        direction the print head travels away from the bed).
        Default ``(0, 1, 0)`` — upward along the world Y axis.
    self_supporting_angle_deg : float
        Maximum overhang angle, measured from vertical, that the printer
        can produce without support material: a downward-facing surface
        leaning further than this past vertical needs support. Typically
        45° for FFF/FDM; lower for resin, higher for SLS.  Default 45°.
        (A face's angle from horizontal is 90° minus its overhang.)
    layer_height : float
        Nominal layer height in scene units.  Used by PrintabilityAnalyser
        for support-column spacing estimates.  Default 0.2.
    """

    def __init__(self, center, size, shape='box',
                 build_direction=(0, 1, 0),
                 self_supporting_angle_deg=45.0,
                 layer_height=0.2):
        self.center_val = ti.Vector(list(center))
        self.size_val = ti.Vector(list(size))
        self.bounds_val = self.size_val * 0.5
        self.shape_id = 1 if shape == 'cylinder' else 0
        self.line_thickness = 0.25
        self.bbox_alpha = 0.1
        self.floor_alpha = 0.8

        # --- Build direction ---
        bd = list(build_direction)
        mag = _math.sqrt(bd[0]**2 + bd[1]**2 + bd[2]**2)
        if mag < 1e-9:
            mag = 1.0
        self.build_direction = ti.Vector([bd[0]/mag, bd[1]/mag, bd[2]/mag])
        self.self_supporting_angle = _math.radians(self_supporting_angle_deg)
        self.self_supporting_angle_deg = float(self_supporting_angle_deg)
        self.layer_height = float(layer_height)

    def plate_height(self, build_direction=None):
        """Height of the build plate along ``build_direction`` (default the
        volume's own): the volume's lowest extent along that direction,
        i.e. the face the layers stack up from. Heights are ``p · dir``."""
        d = self.build_direction if build_direction is None else build_direction
        d = [float(d[i]) for i in range(3)]
        return sum(float(self.center_val[i]) * d[i] - float(self.bounds_val[i]) * abs(d[i])
                   for i in range(3))

class Camera:
    def __init__(self, pos=(0, 0, 5), target=(0, 0, 0)):
        self.cam = ti.ui.Camera()
        self.cam.position(pos[0], pos[1], pos[2])
        self.cam.lookat(target[0], target[1], target[2])
        self.cam.up(0, 1, 0)

        self.orbit_mode = False

        # Save default positions for reset
        self.default_pos = ti.math.vec3(pos)
        self.default_target = ti.math.vec3(target)  
        
        # Internal state for smooth transitions
        self.last_mouse_pos = None
        self.mouse_over_ui_callback = None
        # Offered every PRESS event before the camera acts on it; returning
        # True consumes it (the controls panel uses this for clicks on the
        # panel and for typing into numeric fields).
        self.ui_event_filter = None
        self.pick_callback = None  # Called on Ctrl+click: pick_callback(norm_x, norm_y)
        self.is_moving = False
        self.is_over_ui = False  # True while mouse hovers over any GUI panel
        self._jumped = False     # set by set_view()/reset_camera(); read by update()

    def update(self, window, event_callback=None):
        """
        Custom input mapping:
        - Zoom: Mouse Wheel or RMB
        - Orbit: LMB
        - Pan: MMB or Shift + LMB
        """
        # A jump requested between updates (a preset view, Reset Camera —
        # usually clicked in the controls panel, where nothing else counts as
        # motion) still has to restart RT accumulation this frame.
        self.is_moving = self._jumped
        self._jumped = False
        
        # 1. Handle "One-Shot" Events (Press)
        for event in window.get_events(ti.ui.PRESS):
            if self.ui_event_filter is not None and self.ui_event_filter(event):
                continue
            if event.key == ti.ui.ESCAPE:
                window.running = False
            elif event.key == 'r':
                self.reset_camera()
            elif event.key == 'o':
                self.orbit_mode = not self.orbit_mode
            elif event.key == ti.ui.LMB and window.is_pressed(ti.ui.CTRL):
                # Ctrl+click: fire the object-picker callback with the cursor position
                if self.pick_callback is not None:
                    pos = window.get_cursor_pos()
                    if pos is not None and 0 <= pos[0] < 1 and 0 <= pos[1] < 1:
                        self.pick_callback(pos[0], pos[1])
            elif event_callback is not None:
                event_callback(event)

        curr_mouse_pos = window.get_cursor_pos()
        if curr_mouse_pos is None:
            self.last_mouse_pos = None
            self.is_over_ui = False
            if self.orbit_mode:
                self._orbit(0.001, 0.0)
                self.is_moving = True
            return
            
        # Check if mouse is over UI (prevent camera movement)
        if self.mouse_over_ui_callback is not None and self.mouse_over_ui_callback(curr_mouse_pos):
            self.is_over_ui = True
            self.last_mouse_pos = None
            return
        self.is_over_ui = False
        
        # Check if the mouse is within the window bounds
        if self.orbit_mode:
            # Automatic Orbiting Mode
            self._orbit(0.001, 0.0)  # Constant slow orbit
            self.is_moving = True
        elif not (0 <= curr_mouse_pos[0] < 1 and 0 <= curr_mouse_pos[1] < 1):
            self.last_mouse_pos = None
            return
            
        # 2. Handle Continuous "Held" Inputs (LMB)
        if self.last_mouse_pos is not None:
            dx = curr_mouse_pos[0] - self.last_mouse_pos[0]
            dy = curr_mouse_pos[1] - self.last_mouse_pos[1]
            
            is_shift = window.is_pressed(ti.ui.SHIFT)
            
            has_delta = dx != 0.0 or dy != 0.0
            if window.is_pressed(ti.ui.LMB):
                if is_shift:
                    self._pan(dx, dy)
                else:
                    self._orbit(-dx, -dy)
                self.is_moving = has_delta
            elif window.is_pressed(ti.ui.MMB):
                self._pan(dx, dy)
                self.is_moving = has_delta
            elif window.is_pressed(ti.ui.RMB):
                self._zoom(-dy * 5.0)
                self.is_moving = has_delta

         # Update last mouse position for next frame                     
        self.last_mouse_pos = curr_mouse_pos
        

    def _zoom(self, delta):
        # Use list() to ensure Taichi recognizes the input as an array-like object
        pos = ti.math.vec3(list(self.cam.curr_position))
        target = ti.math.vec3(list(self.cam.curr_lookat))
        
        vec = target - pos
        dist = vec.norm()
        
        if dist < 0.001:
            dist = 0.001
            vec = ti.math.vec3([0, 0, 1]) * dist
            
        fwd = vec.normalized()
        
        step_scale = max(dist, 2.0)
        step_scale = dist
        if step_scale < 0.2: step_scale = 0.2
        
        new_pos = pos + fwd * delta * step_scale
        
        if delta > 0:
            dist_to_target = (target - new_pos).dot(fwd)
            if dist_to_target < 2.0:
                new_target = new_pos + fwd * 2.0
            if dist_to_target < 0.5:
                new_target = new_pos + fwd * 0.5
                self.cam.lookat(new_target.x, new_target.y, new_target.z)
        
        self.cam.position(new_pos.x, new_pos.y, new_pos.z)

    def _pan(self, dx, dy):
        pos = ti.math.vec3(list(self.cam.curr_position))
        target = ti.math.vec3(list(self.cam.curr_lookat))
        
        fwd = (target - pos).normalized()
        vec = target - pos
        dist = vec.norm()
        
        if dist < 0.001:
            fwd = ti.math.vec3(0, 0, 1)
        else:
            fwd = vec.normalized()
            
        # Ensure Up is a vec3 for cross product
        up_global = ti.math.vec3(0, 1, 0)
        right = fwd.cross(up_global).normalized()
        up = right.cross(fwd)
        
        # Scale offset by distance to keep panning speed intuitive
        dist = (pos - target).norm()
        offset = (right * -dx + up * -dy) * dist
        
        new_pos = pos + offset
        new_target = target + offset
        
        self.cam.position(new_pos.x, new_pos.y, new_pos.z)
        self.cam.lookat(new_target.x, new_target.y, new_target.z)

    def _orbit(self, dx, dy):
        # 1. Extract position and target as Python-scope math vectors
        # We use list() because GGUI returns an internal vector type that ti.math.vec3 needs to parse
        pos = ti.math.vec3(list(self.cam.curr_position))
        target = ti.math.vec3(list(self.cam.curr_lookat))
        rel_pos = pos - target
        
        # 2. Calculate spherical coordinates
        radius = rel_pos.norm()
        if radius < 0.001: radius = 0.001
        
        # Use Python's math module for Host-scope calculations
        theta = ti.math.atan2(rel_pos.z, rel_pos.x) - dx * 5.0
        phi = ti.math.acos(rel_pos.y / radius) - dy * 5.0
        
        # 3. Numerical Stability: Clamp phi to prevent flipping at poles
        # This prevents the "Gimbal Lock" or jumping artifacts
        # A preset Top/Bottom view (set_view) sits closer to the pole than
        # this clamp; don't yank it out to 0.1 rad on the first drag.
        phi_old = ti.math.acos(rel_pos.y / radius)
        lo = min(0.1, phi_old)
        hi = max(ti.math.pi - 0.1, phi_old)
        phi = max(lo, min(hi, phi))
        
        # 4. Reconstruct Cartesian position
        new_rel_pos = ti.math.vec3(
            radius * ti.math.sin(phi) * ti.math.cos(theta),
            radius * ti.math.cos(phi),
            radius * ti.math.sin(phi) * ti.math.sin(theta)
        )
        
        new_pos = target + new_rel_pos
        
        # 5. Update the GGUI camera
        self.cam.position(new_pos.x, new_pos.y, new_pos.z)

    # Preset views: direction from the target to the camera (+Y up, front
    # faces +Z). Top/Bottom sit 0.001 rad off the pole: the render kernels
    # build the camera basis from a fixed world-up of +Y, which is degenerate
    # exactly on the axis. Their screen-up is -Z / +Z, so the front of the
    # part is at the bottom of the Top view, as in most CAD tools.
    VIEWS = {
        "Front":  (0.0, 0.0, 1.0),
        "Back":   (0.0, 0.0, -1.0),
        "Left":   (-1.0, 0.0, 0.0),
        "Right":  (1.0, 0.0, 0.0),
        "Top":    (0.0, 1.0, 0.001),
        "Bottom": (0.0, -1.0, 0.001),
        "Iso":    (1.0, 0.8164966, 1.0),  # 35.26° elevation: the true isometric angle
    }

    def set_view(self, name):
        """Snap to a preset view around the current target, keeping the
        current distance (zoom). ``name`` is a key of ``Camera.VIEWS``."""
        d = ti.math.vec3(self.VIEWS[name]).normalized()
        pos = ti.math.vec3(list(self.cam.curr_position))
        target = ti.math.vec3(list(self.cam.curr_lookat))
        dist = max((pos - target).norm(), 0.01)
        new_pos = target + d * dist
        self.orbit_mode = False
        self.cam.position(new_pos.x, new_pos.y, new_pos.z)
        self.cam.lookat(target.x, target.y, target.z)
        self.cam.up(0, 1, 0)
        self._jumped = True

    def current_view(self, tol=0.002):
        """Name of the preset view the camera is at, or None."""
        pos = ti.math.vec3(list(self.cam.curr_position))
        target = ti.math.vec3(list(self.cam.curr_lookat))
        rel = pos - target
        if rel.norm() < 1e-6:
            return None
        rel = rel.normalized()
        for name, v in self.VIEWS.items():
            if (rel - ti.math.vec3(v).normalized()).norm() < tol:
                return name
        return None

    def reset_camera(self):
        self.cam.position(self.default_pos.x, self.default_pos.y, self.default_pos.z)
        self.cam.lookat(self.default_target.x, self.default_target.y, self.default_target.z)
        self.cam.up(0, 1, 0)
        self.cam.fov(60)
        self._jumped = True

    @property
    def pos(self): return self.cam.curr_position
    
    @property
    def target(self): return self.cam.curr_lookat

_STARTUP_BANNER = r""" ____  __    __  __  ____  ____  ____  _____  ____  __  __
( ___)(  )  (  )(  )(_  _)(  _ \( ___)(  _  )(  _ \(  \/  )
 )__)  )(__  )(__)(  _)(_  )(_) ))__)  )(_)(  )   / )    (
(__)  (____)(______)(____)(____/(__)  (_____)(_)\_)(_/\/\_)"""


def version_banner():
    """One line naming the FluidForm and Taichi versions and the backend,
    e.g. ``FluidForm 0.1.1 · Taichi 1.7.4 · metal``. Printed under
    _STARTUP_BANNER; the loading card shows the FluidForm version."""
    arch = ti.lang.impl.current_cfg().arch
    taichi = ".".join(map(str, ti.__version__))
    return f"FluidForm {__version__} · Taichi {taichi} · {getattr(arch, 'name', arch)}"


_version_announced = False


def _announce_version():
    """Print version_banner() to the console once per process."""
    global _version_announced
    if not _version_announced:
        _version_announced = True
        log.info(f"[FluidForm] {version_banner()}")


@ti.data_oriented
class Scene:
    def __init__(self, name="Implicit Engine", res=(1280, 720), camera=None, build_volume=None, theme="Classic", lights=None, background_color=None, use_gradient=True, show_controls=False, objects=None, field=None, headless=False, rt_enabled=False, material_selection=False, enable_slicing=True, sdf_cache=False, cell_lists=False, verbose=False, backend=None):
        # backend : kept for old scripts: the only renderer is "wgsl" (the WGSL path
        #           tracer in a wgpu window, fluidform/viewer.py); "taichi" raises.
        #           A headless scene renders on it too (render(), precompile(),
        #           frame_image()), with no window, wherever wgpu finds an adapter.
        # verbose : print the compile-cost breakdown (compile_profile()) at the
        #           top of precompile(). Compile time is driven by *kernel*
        #           complexity — distinct primitive types, CSG, grid-backed
        #           objects — not by object count or render quality, and none
        #           of those are visible from the scene script. See
        #           compile_profile() for what each row costs.
        ensure_init()
        self.verbose = bool(verbose)
        # Every Scene, headless or windowed, declares the version (once per
        # process); a windowed one prints it under the ASCII banner below.
        if headless:
            _announce_version()

        self.res = res
        self.name = name
        self.build_volume = build_volume
        self.show_bbox = True
        self.show_floor = True
        self.oob_mode = 1  # 0: Clip, 1: Red, 2: On
        # Overhang analysis overlay — toggle via scene.show_overhang = True
        self.show_overhang = False
        self.overhang_overlay_alpha = 0.75
        # Minimum-feature overlay (issue #208): scene.check_min_feature(...)
        # runs the check and turns this on.
        self.show_feature_overlay = False
        self.feature_overlay_alpha = 0.85
        self.feature_report = None
        self._feature_view = None       # the same mask for the WGSL window (wgsl_scene.FeatureMask)
        self._feature_mask = None       # ti.ndarray u8: 1 thin wall, 2 narrow gap
        self.background_color = background_color
        self.use_gradient = use_gradient
        self.objects = objects if objects else []
        self.field_obj = field
        self.has_field = field is not None

        # Slicing is a runtime UI feature; Scene(..., enable_slicing=False)
        # turns it off for a pure-geometry scene.
        self.has_slices = bool(enable_slicing)
        
        self.headless = headless
        # When True, Ctrl+Click object picking and the Material editor tab are
        # available.  Disabled by default to avoid any per-frame overhead from
        # highlight rendering and to keep the UI minimal for programmatic use.
        self.material_selection = material_selection
        if not self.headless:
            # Startup banner — terminal fonts are monospace, so this FIGlet
            # block lettering (unlike GGUI's proportional Go-Regular font,
            # see ControlsWindow/show_loading) renders exactly as laid out.
            enable_console_logging()
            log.info(_STARTUP_BANNER)
            _announce_version()
            # GGUI would append the frame rate to the title; the controls
            # panel already shows it (macOS only; elsewhere it stays).
            strip_fps_from_window_titles()
        self._viewer = None
        self.backend = self._window_backend(backend)
        # a headless scene's viewer is made on its first render (_wgsl_view)
        if not self.headless:
            from . import viewer
            viewer.attach(self, viewer.Window(name, res))
        else:
            self.window = None
            self.canvas = None
            self.gui_scene = None

        self.point_clouds = [obj for obj in self.objects if isinstance(obj, PointCloud)]
        self.fluid_systems = [obj for obj in self.objects if isinstance(obj, FluidSystem)]
        _require_ir(self.objects)
        self.particle_vertices = None
        self.particle_colors = None
        self._after_alloc(self._prepare_point_clouds)
        # Fluid simulation controls
        self.fluid_paused = False   # pause/resume physics stepping
        self.fluid_speed  = 1.0    # time-scale multiplier (0.1 = slow-mo, 2.0 = fast)
        
        self.show_controls = show_controls
        self._controls_window = None  # Set by _open_controls_window() after full init
        self._ui_ctx = None           # Shared custom-UI drawing state (controls panel, pick HUD)
        self._pick_hud = None

        # Issue #83 / #94: every Python-scope write to a Taichi field
        # materialises all fields allocated so far into a new SNode tree.
        # Writing each field's default right after allocating it split a
        # Scene into 26 trees — which both hits Taichi's per-process tree
        # cap after ~20 Scene()s (the exit-139 crash in the long RT test
        # suites) and eats into Metal's 31-buffers-per-kernel budget. So
        # __init__ queues those writes (_init_set / _after_alloc) and replays
        # them in order at _flush_init(), after the fields they touch exist.
        self._init_queue = []

        # Size of the Taichi overhang_skip field only (the overhang flags of
        # the first max_objects objects; the WGSL renderer reads `printed`
        # from the objects themselves). Not a limit on the scene: goes with
        # the field in plan step 8.
        self.max_objects = 128
        # The scene's box: the union of every object's box (_update_bounds),
        # on the CPU; None for an empty scene. The grid bake fits it.
        self.scene_aabb = None
        self._bounds_dirty = True
        self._after_alloc(self._update_bounds)

        self.show_references = ti.field(dtype=ti.i32, shape=())
        self._init_set(self.show_references, 1) # Default to shown

        # Object Picker — Ctrl+click to identify and highlight a scene object.
        # highlight_obj_id: the Object tab's hover highlight; -1 = no selection.
        # picked_object_id: Python int (index into self.objects), -1 = none.
        # picked_object   : the GeometryObject instance last clicked, or None.
        self.highlight_obj_id = ti.field(dtype=ti.i32, shape=())
        self._init_set(self.highlight_obj_id, -1)
        self.picked_object_id = -1
        self.picked_object    = None

        self._fps = 0.0
        self._last_frame_time = _time.perf_counter()
        
        if camera is None:
            if self.build_volume:
                c = self.build_volume.center_val
                s = self.build_volume.size_val
                max_dim = max(s[0], s[1], s[2])
                self.camera = Camera(pos=(c[0], c[1] + max_dim, c[2] + max_dim * 2.0), target=(c[0], c[1], c[2]))
            else:
                self.camera = Camera()
        else:
            self.camera = camera
            
        # --- Undo / Redo ---
        # Stores lightweight per-object state snapshots (center, material, params).
        # Call push_undo_state() before any mutating operation.  Keyboard: 'z'/'y'.
        self._undo_stack = UndoStack(max_depth=32)
        self.push_undo_state()  # seed the stack with the initial scene state

        # Bind the UI-overlap check unconditionally (needed by pan/orbit to avoid
        # camera moves while the cursor is over the controls panel).
        # The object-picker callback is only wired when material_selection=True;
        # leaving it None disables Ctrl+Click picking entirely, which avoids any
        # per-frame highlight-overlay cost on scenes where editing is not needed.
        self.camera.mouse_over_ui_callback = self.is_mouse_over_ui
        if self.material_selection:
            self.camera.pick_callback = self.pick_object_at
            
        # --- Themes Setup ---
        self.themes = themes
        
        # --- Lighting Setup ---
        self.num_lights = 3
        self.lights = LightStruct.field(shape=self.num_lights)
        
        # Default initialization to prevent AttributeError if theme is missing
        self.active_theme_bg = ti.Vector([0.0, 0.0, 0.0])
        self.active_theme_sky = ti.Vector([0.0, 0.0, 0.0])
        self.active_theme_floor = ti.Vector([0.5, 0.5, 0.5])
        self.active_theme_bbox = ti.Vector([0.8, 0.8, 0.8])
        self.active_theme_slice_in = ti.Vector([1.0, 0.5, 0.0])
        self.active_theme_slice_out = ti.Vector([0.0, 0.5, 1.0])
        self.active_theme_diffuse = ti.Vector([1.0, 1.0, 1.0])
        self.active_theme_specular = ti.Vector([1.0, 1.0, 1.0])

        # --- Render Mode ---
        # 0 = Standard (cel-shaded, no compile delay)
        # 1 = Ray Trace (progressive path-traced accumulation)

        # ── Skylight (constant diffuse ambient) ────────────────────────────
        # A soft, omnidirectional fill that's always present regardless of
        # HDRI state.  When HDRI is off and bg_color is dark, the skylight is
        # the primary source of ambient illumination — without it the scene
        # falls into total black.  When HDRI is on, the skylight stacks on
        # top as a gentle base lift (helps shadow areas read in product viz).
        # Declared here (before set_theme() runs) so set_theme() can populate
        # it from the theme's own 'skylight_color'/'skylight_intensity' —
        # previously this defaulted to a hardcoded cool grey regardless of
        # theme, fighting every warm theme's palette (e.g. Classic's warm
        # background reading cold once the skylight was added on top).
        self.skylight_enabled       = ti.field(dtype=ti.i32, shape=())
        self._init_set(self.skylight_enabled, 1)
        self.skylight_color         = ti.Vector.field(3, dtype=ti.f32, shape=())
        self._init_set(self.skylight_color, ti.Vector([0.55, 0.62, 0.72]))
        self.skylight_intensity       = ti.field(dtype=ti.f32, shape=())
        self._init_set(self.skylight_intensity, 0.40)

        # The light the scene sits in, apart from the backdrop the camera sees
        # (the WGSL renderer; theme key 'light_env'), and the exposure before
        # the tonemap. Plain floats: the viewer re-reads them with the rest.
        self.light_env_scale = 1.0
        self.exposure = 1.0

        self.current_theme = theme
        self._after_alloc(self.set_theme, theme)
        # Note: set_theme() above already populates all 3 lights from the
        # theme's 'lights' list — do NOT also call set_sun_lighting() here.
        # It used to run unconditionally after set_theme() and silently
        # overwrote every theme's tuned lighting with its own generic
        # sun/sky-fill/ground-bounce defaults, since every theme fully
        # populates 3 lights already. set_sun_lighting() remains available
        # as an explicit opt-in for callers who want that generic preset.

        # Override lights if provided explicitly in init
        if lights is not None:
            def _override_lights():
                for i, light in enumerate(lights):
                    if i < self.num_lights:
                        self.lights[i].pos = light['pos']
                        self.lights[i].color = light['color']
                        self.lights[i].intensity = light.get('intensity', 1.0)
                        l_type = light.get('type', 'point')
                        self.lights[i].type = 1 if l_type == 'directional' else 0
            self._after_alloc(_override_lights)

        # TAA: accumulation buffer blends successive still-camera frames for free AA
        self._accum_count = 0

        # --- Reference image overlay (import_reference_image) ---
        # A picture-in-picture overlay for tracing profiles / matching
        # materials against a source image while modelling. None until
        # import_reference_image() is called.
        self.ref_image_pixels  = None  # (h, w, 4) float32 RGBA in [0, 1], top row first
        self._ref_image_version = 0    # bumped when the picture changes: the viewer re-uploads it
        self.ref_image_w       = 0
        self.ref_image_h       = 0
        self.show_ref_image    = False
        self.ref_image_scale   = 1.0
        self.ref_image_opacity = 0.9
        self.ref_image_offset  = [0.0, 0.0]  # pixels, from the bottom-left margin

        # Overhang overlay: 1 for objects that aren't part of the print (an
        # object's `printed = False`, e.g. a fluid), indexed like vis_id.
        # Zero-initialised, so every object is checked until
        # sync_objects_to_gpu() uploads the flags.
        self.overhang_skip = ti.field(dtype=ti.i32, shape=self.max_objects)


        # --- Ray Trace Accumulation ---
        # Each pixel accumulates summed radiance across samples; divided at display time.
        # Adaptive sampling: Welford online variance + tile-aggregated convergence mask.
        # rt_m2[i,j]             — running M2 per RGB channel (Welford algorithm).
        # rt_tile_converged[a,b] — 1 once every pixel in the NxN tile (a,b) has
        #   settled. Aggregated to tile granularity (rather than per-pixel) so a
        #   converged tile's pixels stay warp-aligned: a scattered per-pixel mask
        #   still forces every GPU warp touching a noisy pixel to run the full
        #   path-trace for its entire lane group, so per-pixel skipping saved
        #   little real time. Whole tiles converging together let entire warps
        #   exit early.
        # Primary-ray hit distance written by render_raytrace_motion, read by
        # composite_overlays (issue #81). The build-volume/slice overlay used
        # to be composited inside the motion kernel, which pulled a full copy
        # of render_overlays — and with it a third copy of the BVH walk — into
        # the tier-0 kernel's IR (13.4 s of a 25.2 s cold compile). Running it
        # as a separate pass over rt_accum needs only the depth the motion
        # kernel already computed, so the overlay is pixel-identical.
        self.rt_tile         = 8  # NxN block size for tile-aggregated convergence
        self._rt_tile_res    = ((res[0] + self.rt_tile - 1) // self.rt_tile,
                                 (res[1] + self.rt_tile - 1) // self.rt_tile)
        # Global convergence tracking: rt_converged_count is bumped once per
        # tile the first time it settles (see _rt_mark_converged), so
        # checking "has the whole frame converged" is an O(1) scalar
        # readback instead of a full tile-buffer scan. render() uses
        # _rt_fully_converged to skip re-sampling/tonemapping work
        # once nothing left to do would change the displayed image.
        self._rt_frame_count = 0   # total samples accumulated (all strides combined)
        self._rt_compiled    = False  # True after first render_raytrace_sample JIT compile
        # Variance threshold below which a pixel is considered converged.
        # Lower = more aggressive early-out; higher = fewer pixels skipped.

        # Real-time RT tunables (Apr 2026 perf package).
        # rt_max_bounces : path depth for the still-frame quality pass.  Lowered
        #                  from 8 → 3 because beyond bounce 3 most paths are RR-
        #                  killed anyway and the contribution is dominated by
        #                  noise.  Glass with > 3 surface crossings will lose
        #                  some inner reflections — accept the trade for ~2×
        #                  speedup.  Bounce 0 is the primary hit, so 3 = up to
        #                  2 indirect bounces.
        # rt_motion_max_bounces : depth for the cheap motion-preview kernel
        #                         used while the camera is panning / zooming.
        # rt_motion_max_steps   : sphere-trace step budget for the motion kernel
        #                         (vs 256 for the quality kernel).
        self.rt_max_bounces        = 3
        self.rt_motion_max_bounces = 1

        # Phase 8: RT dynamic scene support.
        # _scene_dirty is set by sync_objects_to_gpu() when objects change.
        # render() consumes the flag once to restart progressive accumulation
        # gracefully (stride=4) instead of calling _rt_clear() mid-frame.
        # _anim_mode activates when objects change on consecutive frames so the
        # renderer stays at stride=4 (live preview) until the scene settles.
        self._scene_dirty      = False


        # --- Phase 14: Image-Based Lighting (HDRI) ---
        # Equirectangular HDRI texture sampled by RT missed rays and ambient terms.
        # Fixed internal resolution: 1024×512 (standard lat-long map).
        # load_hdri(path) resamples any HDRI to this resolution.
        self._HDRI_W = 1024
        self._HDRI_H = 512
        self.hdri_pixels  = ti.Vector.field(3, dtype=ti.f32,
                                            shape=(self._HDRI_W, self._HDRI_H))
        self.hdri_enabled = ti.field(dtype=ti.i32, shape=())
        # Off until load_hdri() actually populates hdri_pixels. This defaulted
        # to 1 for a while (7c8cc9d) with no explanation and no default bake —
        # get_background()/the ambient IBL terms in every render kernel read
        # hdri_enabled and, when it's 1, sample hdri_pixels unconditionally
        # (see sample_hdri()); with no HDRI ever loaded that field is all
        # zeros, so bg_color and the sky gradient were silently discarded and
        # replaced with black on every scene that never calls load_hdri().
        self._init_set(self.hdri_enabled, 0)
        self.hdri_exposure = ti.field(dtype=ti.f32, shape=())
        self._init_set(self.hdri_exposure, 1.0)
        # Python-side flag so the Controls UI can warn when HDRI is enabled
        # but load_hdri() was never called (issue #50) — hdri_pixels being
        # all-zero is otherwise indistinguishable from a loaded black image.
        self._hdri_loaded = False

        # --- Phase 15: Temporal Denoiser + MIS groundwork ---
        # Temporal EMA denoiser blends successive tonemapped RT frames so that
        # noisy single-sample orbit previews smooth out over a handful of frames.
        # Alpha = 0 → hard overwrite (classic behaviour); alpha = 1 → no update.

        # MIS / NEE groundwork: flag controls whether future MIS weights are
        # applied to direct-light (NEE) and BSDF-scatter contributions.

        # Initialize background color vector for kernel
        if self.background_color is not None:
            # Queued, not assigned: it must land after the queued set_theme()
            # above, which sets active_theme_bg from the theme.
            self._after_alloc(setattr, self, 'active_theme_bg', ti.Vector(self.background_color))
            
        # --- Slicing Setup ---
        self.num_slices = 6
        self.slices = SliceStruct.field(shape=self.num_slices)
        
        self.slice_sdf_density = 10.0

        # The slice auto-fit below reads the scene box, so replay the
        # queued writes now: everything allocated so far lands in one tree.
        self._flush_init(final=False)

        # --- Auto-fit slicing bounds ---
        scene_min_y = -10.0
        scene_max_y = 10.0
        has_bounds = False

        # 1. Bounds of the objects
        if self.scene_aabb is not None:
            scene_min_y = float(self.scene_aabb[0][1])
            scene_max_y = float(self.scene_aabb[1][1])
            has_bounds = True

        # 2. Get bounds from BuildVolume and merge with object bounds
        if self.build_volume:
            bv_min_y = self.build_volume.center_val.y - self.build_volume.bounds_val.y
            bv_max_y = self.build_volume.center_val.y + self.build_volume.bounds_val.y
            if has_bounds:
                scene_min_y = min(scene_min_y, bv_min_y)
                scene_max_y = max(scene_max_y, bv_max_y)
            else: # No objects, just use build volume
                scene_min_y = bv_min_y
                scene_max_y = bv_max_y
            has_bounds = True

        # 3. Set slider parameters based on combined scene bounds
        self.default_slice_pos = scene_min_y
        self.slice_height_max = scene_max_y - scene_min_y
        
        if not has_bounds or self.slice_height_max <= 0:
            self.default_slice_pos = 0.0
            self.slice_height_max = 50.0
            
        # Grid bounds are runtime-mutable Taichi fields so the SDF cache can be
        # baked over the tight scene box rather than the (often much
        # larger) build volume.  Updated by _update_grid_bounds() before each
        # bake — voxel size shrinks proportionally when geometry occupies only
        # a fraction of the build volume, killing trilinear ripple artifacts on
        # small primitives.  Backwards-compat: the old `.grid_bounds_min` etc.
        # Python attributes are mirrored as fallbacks for external callers
        # (MarchingCubes) that read them directly.
        self.grid_bounds_min = ti.Vector.field(3, dtype=ti.f32, shape=())
        self.grid_bounds_max = ti.Vector.field(3, dtype=ti.f32, shape=())
        self.grid_size       = ti.Vector.field(3, dtype=ti.f32, shape=())

        # Pre-allocated result buffer for ray_cast()/_ray_cast_kernel().
        # Allocating a fresh ti.Vector.field on every call is expensive once
        # Taichi has materialized (field allocation isn't a cheap op) and
        # accumulates across repeated ray_cast() calls; reuse one field.

        # Initial values: full build volume (or ±50 fallback).  Overwritten by
        # _update_grid_bounds() right before the first bake.
        _gmin = ti.Vector([-50.0, -50.0, -50.0])
        _gmax = ti.Vector([50.0, 50.0, 50.0])
        if self.build_volume:
             _gmin = self.build_volume.center_val - self.build_volume.bounds_val
             _gmax = self.build_volume.center_val + self.build_volume.bounds_val
        self._init_set(self.grid_bounds_min, _gmin)
        self._init_set(self.grid_bounds_max, _gmax)
        self._init_set(self.grid_size, _gmax - _gmin)
        # Stash the build-volume bounds for _update_grid_bounds() to clamp
        # against (we never want the grid to extend outside the build volume).
        self._grid_bv_min = _gmin
        self._grid_bv_max = _gmax

        # Derive scene extent for SDF density: prefer the scene box when no build
        # volume, so contour-line spacing is proportional to object size.
        _gsize_init = (_gmax - _gmin)
        if self.build_volume:
            bbox_max = max(_gsize_init.to_numpy()) if _gsize_init.norm() > 0 else 50.0
        elif has_bounds:
            extent_y = scene_max_y - scene_min_y
            bbox_max = max(extent_y, 1.0)
        else:
            bbox_max = 50.0
        self.slice_sdf_density_nom = 60.0 / bbox_max
        # Issue #26: slice_sdf_density was hardcoded to 10.0 above regardless
        # of scene scale, while slice_sdf_density_nom (scene-size-aware) was
        # only ever used to bound the UI slider's range -- a scene much
        # larger or smaller than the constant's implicit assumption got a
        # badly mismatched initial density (contour lines far too dense or
        # sparse relative to feature size) until a user manually touched the
        # slider. Apply the nominal value as the actual starting density.
        self.slice_sdf_density = self.slice_sdf_density_nom

        # --- SDF Voxel Grid (RISC Phase 2) ---
        # The grid caches the scene's SDF so render kernels can replace
        # per-step analytic dispatch with a single trilinear sample.
        # `_grid_dirty` tracks staleness; `render()` auto-rebakes lazily.
        self.use_sdf_cache = ti.field(dtype=ti.i32, shape=())
        self._init_set(self.use_sdf_cache, 0)
        # Issue #59: Python-side persistent preference behind use_sdf_cache.
        # The GPU flag is re-derived from this on every sync_objects_to_gpu()
        # call, so an opt-in (Scene(sdf_cache=True),
        # the scene.sdf_cache property, or the controls checkbox) survives
        # scene edits and tier switches instead of being stomped back to 0.
        self._sdf_cache_pref = bool(sdf_cache)
        self._grid_dirty = True   # paired with _bounds_dirty
        # Grid-level edits (shell/offset/booleans/filters) applied since the
        # last bake, in order. They live only in sdf_grid: a rebake from the
        # objects discards them, so while this is non-empty the exports
        # (MarchingCubes, Voxelizer, export_step) read the grid, not the
        # objects (issue #99).
        self._grid_edits = []
        # Room baked into the grid past the objects' box for an edit that
        # grows the surface (offset, shell), so it isn't clipped at the
        # grid's edge. 0 for a plain bake.
        self._grid_pad = 0.0
        # GPU-side flag: 1 when the scene contains non-bakeable objects that
        # the analytic layer alongside the grid. Set in sync_objects_to_gpu.
        self.has_analytic_layer = ti.field(dtype=ti.i32, shape=())
        self._init_set(self.has_analytic_layer, 0)

        # SDF voxel grid — dense 256³ (RISC Phase 2/3 operators).
        # ti.root.pointer (sparse) is not supported on Metal/CPU backends,
        # so we use a plain dense field.
        _n = 256
        self.grid_res = (_n, _n, _n)
        self.sdf_grid    = ti.field(dtype=ti.f32, shape=self.grid_res)
        # The grid on the CPU (bakes, edits, exports and the WGSL renderer
        # read it; the Taichi kernels read sdf_grid). See grid_store.py.
        self.grid_store = GridStore(self.sdf_grid)
        
        # --- Volumetric Field Visualization ---
        self.show_field_volumetric = ti.field(dtype=ti.i32, shape=())
        self._init_set(self.show_field_volumetric, 0)
        self.field_viz_density = ti.field(dtype=ti.f32, shape=())
        self._init_set(self.field_viz_density, 0.2)
        self.enable_field_influence = ti.field(dtype=ti.i32, shape=())
        self._init_set(self.enable_field_influence, 1)
        self.field_influence_strength = ti.field(dtype=ti.f32, shape=())
        self._init_set(self.field_influence_strength, 1.0)

        # Initialize slices
        def _init_slices():
            for i in range(self.num_slices):
                self.slices[i].data = ti.Vector([0.0, 1.0, 0.0, self.default_slice_pos])
                self.slices[i].state = 0
                self.slices[i].visuals = 1 # Show Plane by default
        self._after_alloc(_init_slices)
            
        self.selected_slice = 0

        # Uniforms field — populated each frame by sync_uniforms()
        self.uniforms = SceneUniforms.field(shape=())

        # Accumulating boot-sequence log for show_loading() — list of
        # {"message", "detail", "progress"} dicts, newest last.
        self._boot_log = []
        # Fields allocated since the first flush become the second tree.
        self._flush_init(final=True)
        self.sync_objects_to_gpu()

        if self.show_controls and not self.headless:
            self._open_controls_window()

    def _after_alloc(self, fn, *args):
        """Run fn(*args) now, or — while Scene.__init__ is still allocating
        fields — queue it for _flush_init() (see the note at the top of
        __init__ on SNode-tree batching)."""
        if getattr(self, '_init_queue', None) is not None:
            self._init_queue.append((fn, args))
        else:
            fn(*args)

    def _init_set(self, field, value):
        """`field[None] = value`, deferred the same way as _after_alloc."""
        self._after_alloc(field.__setitem__, None, value)

    def _flush_init(self, final: bool):
        """Replay queued init writes in their original order. With
        final=False the queue stays active for the rest of __init__."""
        queue, self._init_queue = self._init_queue, None
        for fn, args in queue:
            fn(*args)
        if not final:
            self._init_queue = []

    # ── SDF grid baking ───────────────────────────────────────────────────────

    def bake_sdf_grid(self):
        """(Re)bake the SDF grid from scratch over the current grid bounds:
        the objects' IR on NumPy, exact (unguarded) distances. Grid edits
        (offset, shell, smoothen) read the grid as distances."""
        gmin = self.grid_bounds_min[None].to_numpy().astype(np.float64)
        gsize = self.grid_size[None].to_numpy().astype(np.float64)
        res = tuple(self.grid_res)
        self.grid_store.set(scene_sampling.sample_grid(self, gmin, gsize / (np.array(res) - 1.0), res))

    def _update_grid_bounds(self, pad=0.0):
        """Tighten grid_bounds to the scene box before each bake, plus `pad`
        on every side (room for a grid edit that grows the surface).

        The build volume is often much larger than the geometry it contains;
        baking 256³ over the build volume wastes resolution on empty space and
        produces visible trilinear ripple artifacts on small primitives.
        Shrinking the grid to the scene box (with a small inflate margin so
        sphere-tracing samples just outside the surface still get useful
        distances) recovers that resolution.

        For example_box.py: 60×25×20 build volume → ~17×7×6 scene box → voxel
        size shrinks from ~0.10 to ~0.03, killing the contour-ring artifact.
        """
        self._update_bounds()
        if not self.objects or self.scene_aabb is None:
            # Fallback: no geometry → leave bounds at the build-volume defaults.
            return

        b_min = ti.Vector([float(v) for v in self.scene_aabb[0]])
        b_max = ti.Vector([float(v) for v in self.scene_aabb[1]])

        # Inflate by 2 voxels worth — that's the trilinear-with-smoothstep
        # reach, so any sample point inside the scene box has 8 valid grid
        # neighbours to interpolate from.  Anything larger wastes resolution.
        extent = b_max - b_min
        max_extent = max(float(extent.x), float(extent.y), float(extent.z), 1e-3)
        inflate = max_extent * (2.0 / 256.0) + float(pad)
        inflate_v = ti.Vector([inflate, inflate, inflate])
        b_min = b_min - inflate_v
        b_max = b_max + inflate_v

        # Clamp to the build volume (unbounded objects like infills would
        # otherwise stretch the grid without limit) -- but widened by `pad`.
        # Issue #174: clamping to the bare build volume left a part resting
        # on the plate no room below it, so an edit that grows the surface
        # (fillet, offset+, shell, smoothen+) hit the grid's bottom face and
        # corrupted the underside. The 2-voxel margin keeps the grown surface
        # off the face itself: with none, a fillet put it exactly on the
        # bottom face, where float rounding (CPU vs Metal) decided whether
        # re-distancing saw it.
        room = max_extent * (2.0 / 256.0) + float(pad) if pad > 0.0 else 0.0
        lo_bv = self._grid_bv_min - ti.Vector([room] * 3)
        hi_bv = self._grid_bv_max + ti.Vector([room] * 3)
        b_min = ti.Vector([max(float(b_min[a]), float(lo_bv[a])) for a in range(3)])
        b_max = ti.Vector([min(float(b_max[a]), float(hi_bv[a])) for a in range(3)])

        self.grid_bounds_min[None] = b_min
        self.grid_bounds_max[None] = b_max
        self.grid_size[None]       = b_max - b_min

    def _ensure_grid_clean(self, pad=0.0):
        """Rebake the SDF grid if stale. Called at the start of render().

        Phase 6: use_sdf_cache is set to 1 whenever the scene contains bakeable
        objects (see sync_objects_to_gpu), so this guard is equivalent to
        "scene has bakeable objects".  Pure analytic scenes skip the bake.
        Grid is rebaked whenever _grid_dirty is set and use_sdf_cache is enabled.
        `pad`: room past the objects' box for a grid edit (see _require_grid).
        """
        if self._grid_dirty and self.use_sdf_cache[None]:
            self._update_grid_bounds(pad)  # tighten grid to the scene box before bake
            self.bake_sdf_grid()
            self._grid_dirty = False
            self._grid_edits = []
            self._grid_pad = float(pad)

    @property
    def sdf_cache(self) -> bool:
        """Whether render kernels sample the baked 256³ SDF grid instead of
        evaluating the analytic BVH live at every sphere-trace step.

        Off by default: the grid's trilinear filtering softens sharp edges,
        which reflection/refraction rays amplify into visible fuzz, so the
        crisp analytic path is preferred for typical few-object scenes of
        standard primitives.

        Issue #59: turn this ON for scenes of many expensive loop-based
        custom primitives (each analytic call is O(n_stations), and heavily
        overlapping AABBs defeat BVH pruning) — every march step becomes a
        single O(1) trilinear grid sample, at the cost of the softened
        surface. The setting persists across scene edits and render-tier
        switches; also settable at construction via ``Scene(sdf_cache=True)``
        or interactively via the controls panel's SDF Cache checkbox.

        Note: disabling discards any voxel-op results (offset/shell/
        smoothen/booleans) whose geometry lives only in the grid.
        """
        return bool(self._sdf_cache_pref)

    @sdf_cache.setter
    def sdf_cache(self, value: bool) -> None:
        value = bool(value)
        if value == self._sdf_cache_pref and bool(self.use_sdf_cache[None]) == value:
            return
        self._sdf_cache_pref = value
        self.use_sdf_cache[None] = 1 if value else 0
        # Grid vs. analytic SDF evaluation is read every march step; RT mode
        # accumulates progressively, so restart accumulation rather than
        # blending pre-toggle and post-toggle samples (issue #7). The bake
        # itself happens lazily via _ensure_grid_clean() on the next frame
        # (_grid_dirty is still True from the last sync unless the grid was
        # already baked, in which case no rebake is needed).
        self._scene_dirty = True


    # ──────────────────────────────────────────────────────────────────────
    # RISC voxel operators  (Phase 3)
    # ──────────────────────────────────────────────────────────────────────
    # All operators require a baked grid (`_ensure_grid_clean()` is called
    # automatically). Each mutates `sdf_grid` in-place via a scratch copy
    # where needed (filters, booleans). The Python API methods ensure the
    # grid is clean before operating and mark it NOT dirty afterwards
    # (the grid IS the source of truth post-op).

    def _require_grid(self, edit=None, grow=0.0):
        """Ensure the grid is baked and cache is active.

        `edit` names the grid op about to run (recorded in _grid_edits after
        the bake, so a rebake here doesn't wipe it); None for a scene whose
        grid is only read, like the `other` operand of a boolean.

        `grow`: how far the op moves the surface outward. The grid is fitted
        to the objects with only a 2-voxel margin, so on a grid holding no
        edits yet it's refitted (and rebaked) with that much room. Once it
        holds edits a rebake would lose them, so a growth past the room left
        is only caught afterwards, by _check_grid_clipping (issue #99).

        Also pins the persistent sdf_cache preference on (issue #59): the
        grid is the source of truth after a voxel op, and before this a
        subsequent sync_objects_to_gpu() would silently flip use_sdf_cache
        back to 0, rendering the pre-op analytic geometry as if the op
        never happened.
        """
        if not self.use_sdf_cache[None]:
            self.use_sdf_cache[None] = 1
            self._grid_dirty = True
        self._sdf_cache_pref = True
        if not self._grid_edits and grow > self._grid_pad:
            self._grid_dirty = True    # refit with room for the growth
        if self._grid_dirty:           # (a rebake drops any edits anyway)
            self._ensure_grid_clean(pad=grow)
        if edit is not None:
            self._grid_edits.append(edit)
            self._edge_inside_before = self._grid_edge_inside_count()

    def _check_grid_clipping(self):
        """Warn when the edit just made (the last in _grid_edits) moved the
        surface out to the grid's edge, where it's cut off: more boundary
        voxels are inside than before it. Unbounded objects (infills)
        clipped to the build volume are inside there already, so they
        don't count."""
        after = self._grid_edge_inside_count()
        if after > self._edge_inside_before:
            gmin = self.grid_bounds_min[None]
            gmax = self.grid_bounds_max[None]
            log.warning(f"[Scene.{self._grid_edits[-1]}] WARNING: the edited surface reaches the edge of "
                  f"the SDF grid ({gmin.x:.3g}, {gmin.y:.3g}, {gmin.z:.3g}) to "
                  f"({gmax.x:.3g}, {gmax.y:.3g}, {gmax.z:.3g}) and is clipped there. The grid "
                  f"is fitted to the objects with room for the first growing edit only "
                  f"(offset/shell); apply the largest growth first, or before other edits.")

    def _grid_edge_inside_count(self) -> int:
        """Inside (negative) voxels on the grid's six faces."""
        return grid_ops.edge_inside_count(self.grid_store.array)

    def _grid_edit(self, fn):
        """Apply ``fn`` (NumPy array -> array) to the baked grid (grid_ops)."""
        self.grid_store.set(fn(self.grid_store.array))

    def _grid_box(self):
        """The baked grid's world-space box, as float64 arrays."""
        return self.grid_bounds()

    # --- Offset / Shell / Smoothen / Fillet ---

    def _grid_offset(self, amount):
        """Shift the isosurface by `amount` mm. Positive = grow, negative = shrink."""
        self._grid_edit(lambda g: grid_ops.offset(g, amount))

    def offset(self, mm: float):
        """Grow (positive) or shrink (negative) the baked surface by `mm`."""
        self._require_grid("offset", grow=max(float(mm), 0.0))
        self._grid_offset(mm)
        self._check_grid_clipping()
        return self

    def shell(self, thickness: float):
        """Hollow the geometry to a wall of `thickness` mm."""
        # The wall is centred on the surface, so half of it lies outside.
        self._require_grid("shell", grow=abs(float(thickness)) * 0.5)
        self._grid_shell(thickness)
        self._check_grid_clipping()
        return self

    def _grid_shell(self, thickness):
        self._grid_edit(lambda g: grid_ops.shell(g, thickness))

    def smoothen(self, mm: float):
        """Double offset (PicoGK pattern), re-distancing after each step.
        Positive mm grows then shrinks (a closing): rounds concave edges
        and fills gaps narrower than about 2*mm. Negative mm shrinks then
        grows (an opening): rounds convex edges and removes features
        thinner than about 2*|mm|."""
        self._require_grid("smoothen", grow=max(float(mm), 0.0))
        self._grid_redistance()
        self._grid_offset(mm)
        self._grid_redistance()
        self._grid_offset(-mm)
        self._check_grid_clipping()
        return self

    def fillet(self, radius: float):
        """Round convex and concave edges to `radius` via triple offset
        (-r, +2r, -r), re-distancing after each step."""
        r = float(radius)
        self._require_grid("fillet", grow=max(r, 0.0))
        self._grid_redistance()
        self._grid_offset(-r)
        self._grid_redistance()
        self._grid_offset(2.0 * r)
        self._grid_redistance()
        self._grid_offset(-r)
        self._check_grid_clipping()
        return self

    # --- Re-distancing (jump flooding) ---
    #
    # _grid_offset only shifts the field by a constant, so offsets in a row
    # cancel unless the field is made a true distance to its new zero level
    # set in between; then features smaller than the offset are gone from
    # the field and don't come back (grid_ops.redistance: jump flooding on
    # the GPU, with a SciPy fallback).

    def _grid_redistance(self):
        """Replace sdf_grid with the distance to its zero level set."""
        lo, hi = self._grid_box()
        self._grid_edit(lambda g: grid_ops.redistance(g, lo, hi))

    # --- Boolean operations (field-level) ---

    # Each scene fits its grid to its own geometry, so voxel I is a
    # different world point in each: `other` is sampled at the world
    # position of self's voxel, never by index.

    _BOOL_UNION, _BOOL_SUBTRACT, _BOOL_INTERSECT = 0, 1, 2

    def bool_add(self, other: 'Scene'):
        """Union: keep the closer surface from either scene's grid. Self's
        grid grows to cover `other` (within the build volume)."""
        other._require_grid()
        self._require_grid()
        self._grid_cover(*other.grid_bounds())
        self._require_grid("bool_add")
        self._grid_bool(other, self._BOOL_UNION)
        self._check_grid_clipping()
        return self

    def bool_subtract(self, other: 'Scene'):
        """Subtraction: carve `other` from `self`."""
        other._require_grid()
        self._require_grid("bool_subtract")
        self._grid_bool(other, self._BOOL_SUBTRACT)
        self._check_grid_clipping()
        return self

    def bool_intersect(self, other: 'Scene'):
        """Intersection: keep only the overlap region."""
        other._require_grid()
        self._require_grid("bool_intersect")
        self._grid_bool(other, self._BOOL_INTERSECT)
        self._check_grid_clipping()
        return self

    def _grid_cover(self, lo, hi):
        """Grow the grid's box to take in [lo, hi] too, clamped to the build
        volume widened by the grid's edit room (_grid_pad, issue #174). A
        fresh bake is redone over the new box; a grid with edits is
        resampled into it (its edits aren't in the objects)."""
        old_lo, old_hi = self.grid_bounds()
        pad = float(getattr(self, "_grid_pad", 0.0))
        bv_lo = np.array([self._grid_bv_min[a] for a in range(3)], dtype=np.float64) - pad
        bv_hi = np.array([self._grid_bv_max[a] for a in range(3)], dtype=np.float64) + pad
        new_lo = np.maximum(np.minimum(old_lo, lo), bv_lo)
        new_hi = np.minimum(np.maximum(old_hi, hi), bv_hi)
        if np.all(new_lo >= old_lo) and np.all(new_hi <= old_hi):
            return
        if self._grid_edits:
            self._grid_resample(ti.Vector(list(new_lo)), ti.Vector(list(new_hi)))
        else:
            self.grid_bounds_min[None] = ti.Vector(list(new_lo))
            self.grid_bounds_max[None] = ti.Vector(list(new_hi))
            self.grid_size[None] = ti.Vector(list(new_hi - new_lo))
            self.bake_sdf_grid()

    def _grid_resample(self, lo, hi):
        """Move the grid to the box [lo, hi], resampling what it holds."""
        lo = np.asarray([float(x) for x in lo], np.float64)
        hi = np.asarray([float(x) for x in hi], np.float64)
        old_lo, old_hi = self._grid_box()
        self._grid_edit(lambda g: grid_ops.resample(g, old_lo, old_hi, lo, hi))
        self.grid_bounds_min[None] = ti.Vector(list(lo))
        self.grid_bounds_max[None] = ti.Vector(list(hi))
        self.grid_size[None] = ti.Vector(list(hi - lo))

    def _grid_bool(self, other, op):
        """Combine `other`'s grid into self's, voxel by world position.
        Outside other's grid, other's lookup is the distance to its
        box (positive), so self is left alone there for every op but
        intersect, which clears it."""
        o_lo, o_hi = other.grid_bounds()
        lo, hi = self._grid_box()
        o_grid = other.grid_store.array
        self._grid_edit(lambda g: grid_ops.boolean(g, lo, hi, o_grid, o_lo, o_hi, op))

    # --- Spatial filters (Gaussian, Mean, Median) ---

    def gaussian(self, sigma: float = 1.0):
        """3D Gaussian blur (separable) on the SDF grid.
        `sigma` is in voxels (not mm). Kernel radius = ceil(3*sigma)."""
        self._require_grid("gaussian")
        self._grid_edit(lambda g: grid_ops.gaussian(g, sigma))
        return self

    def mean(self, radius: int = 1):
        """3D box-average filter. `radius` is in voxels."""
        self._require_grid("mean")
        self._grid_edit(lambda g: grid_ops.mean(g, radius))
        return self

    def median(self, radius: int = 1):
        """3D median filter. `radius` is in voxels."""
        self._require_grid("median")
        self._grid_edit(lambda g: grid_ops.median(g, radius))
        return self

    # ──────────────────────────────────────────────────────────────────────
    # RISC query API  (Phase 5)
    # ──────────────────────────────────────────────────────────────────────
    # Public Python methods on the objects' IR (NumPy) or the WGSL scene.
    # Return plain Python values (not Taichi
    # fields) so they're easy to use in scripts and tools.

    def ray_cast(self, origin, direction, max_dist: float = 5000.0):
        """Cast a ray into the scene and return a dict (hit, point, normal, obj_id, depth).

        Parameters
        ----------
        origin    : 3-tuple or ti.Vector — ray origin in world space.
        direction : 3-tuple or ti.Vector — ray direction (will be normalised).
        max_dist  : float — maximum travel distance.

        Returns
        -------
        dict with keys:
          hit    : bool  — True if a surface was reached.
          point  : tuple — (x, y, z) hit position.
          normal : tuple — (nx, ny, nz) surface normal at hit.
          obj_id : int   — index into self.objects (-1 if miss).
          depth  : float — distance from origin to hit.

        Sphere-traced on the WGSL renderer's scene (it needs wgpu, like ``render_image``).
        """
        from . import viewer
        from .ir import wgsl_run
        from .ir.from_scene import wgsl_inputs
        why = None if wgsl_run.available() else "no wgpu adapter"
        why = why or viewer.unsupported(self)
        if why is not None:
            raise RuntimeError(f"the WGSL renderer can't trace this scene ({why})")
        o = np.array([float(origin[0]), float(origin[1]), float(origin[2])], np.float64)
        d = np.array([float(direction[0]), float(direction[1]), float(direction[2])], np.float64)
        d /= np.linalg.norm(d)
        self.sync_objects_to_gpu()
        ws = wgsl_inputs(self)[0]
        depth, obj = ws.trace_ray(o, d, t_max=float(max_dist))
        if obj < 0 or depth < 0:
            return {'hit': False, 'point': None, 'normal': None, 'obj_id': -1, 'depth': float(max_dist)}
        p = o + d * depth
        h = 1e-3
        stencil = np.array([p + e * h for e in (np.eye(3)[0], -np.eye(3)[0], np.eye(3)[1], -np.eye(3)[1],
                                                np.eye(3)[2], -np.eye(3)[2])], np.float32)
        v = ws.evaluate(stencil)[0].astype(np.float64)
        n = np.array([v[0] - v[1], v[2] - v[3], v[4] - v[5]])
        n = n / (np.linalg.norm(n) or 1.0)
        if obj >= len(self.objects):
            obj = self._grid_hit_owner(p)
        return {'hit': True, 'point': tuple(float(x) for x in p), 'normal': tuple(float(x) for x in n),
                'obj_id': int(obj), 'depth': float(depth)}


    def _grid_hit_owner(self, point) -> int:
        """The object whose surface is nearest ``point``, for a trace that hit the baked grid
        (it reports an id past the last object, since one grid stands in for every grid-backed
        object); -1 if none has a NumPy form to measure."""
        from .ir import numpy_eval
        best, owner = np.inf, -1
        for k, obj in enumerate(self.objects):
            try:
                d = abs(float(numpy_eval.evaluate(obj.to_ir(), np.asarray(point, np.float64)[None, :])[0]))
            except Exception:                                      # noqa: BLE001 (no NumPy form: skip it)
                continue
            if d < best:
                best, owner = d, k
        return owner

    def closest_point(self, point):
        """Find the closest surface point to `point`.

        Parameters
        ----------
        point : 3-tuple or ti.Vector — query position in world space.

        Returns
        -------
        dict with keys:
          point  : tuple — (x, y, z) closest surface point.
          normal : tuple — (nx, ny, nz) surface normal at that point.
          dist   : float — signed distance from query to surface.
          obj_id : int   — index into self.objects.
        """
        q = np.array([float(point[0]), float(point[1]), float(point[2])], np.float64)
        d, ids = scene_sampling.sample_points(self, q[None, :], backend="numpy", with_ids=True)
        d, ids = float(d[0]), int(ids[0])
        n = self._object_normal(q, ids) if ids >= 0 else np.array([0.0, 1.0, 0.0])
        return {'point': tuple(float(x) for x in q - n * d), 'normal': tuple(float(x) for x in n),
                'dist': d, 'obj_id': ids}

    def _object_normal(self, p, obj_idx):
        """Unit normal of ``self.objects[obj_idx]`` at ``p``: the tetrahedral 4-tap gradient
        the renderer uses (h = 0.0005), on the object's IR in NumPy."""
        from .ir import numpy_eval, scene_field
        tree = scene_field.with_field(self.objects[obj_idx].to_ir(), self, scene_field.state(self))
        k = np.array([[1.0, -1.0, -1.0], [-1.0, -1.0, 1.0], [-1.0, 1.0, -1.0], [1.0, 1.0, 1.0]])
        h = 0.0005
        v = np.asarray(numpy_eval.evaluate(tree, np.asarray(p, np.float64)[None, :] + k * h), np.float64)
        n = (k * v[:, None]).sum(axis=0)
        return n / (np.linalg.norm(n) or 1.0)

    def surface_normal(self, point):
        """Compute the surface normal at `point`.

        Parameters
        ----------
        point : 3-tuple or ti.Vector — position in world space (ideally on
                or near a surface).

        Returns
        -------
        tuple — (nx, ny, nz) normalised surface normal.
        """
        q = np.array([float(point[0]), float(point[1]), float(point[2])], np.float64)
        _, ids = scene_sampling.sample_points(self, q[None, :], backend="numpy", with_ids=True)
        ids = int(ids[0])
        n = self._object_normal(q, ids) if ids >= 0 else np.array([0.0, 1.0, 0.0])
        return tuple(float(x) for x in n)

    @property
    def has_analytic_objects(self) -> bool:
        """True when any scene object is non-bakeable (fluids, references,
        fine-period TPMS, meshes): the renderer then evaluates the objects
        alongside the voxel grid sample."""
        return any(not getattr(obj, 'bakeable', True) for obj in self.objects)

    def replace_objects(self, new_objects):
        """Swap the scene's object list and resync. Every object must have
        an IR form (a user `.SDF` of its own raises; see CustomSDF)."""
        _require_ir(new_objects)
        self.objects = list(new_objects)
        self.point_clouds = [o for o in self.objects if isinstance(o, PointCloud)]
        self.fluid_systems = [o for o in self.objects if isinstance(o, FluidSystem)]
        self.sync_objects_to_gpu()

    def add_object(self, obj):
        """Append an object to the scene and sync it."""
        self.replace_objects(self.objects + [obj])

    def remove_object(self, index: int):
        """Remove the object at `index` and sync the scene to the GPU."""
        new_objects = list(self.objects)
        new_objects.pop(index)
        self.replace_objects(new_objects)
        if self.picked_object_id == index:
            self.picked_object_id = -1
            self.picked_object = None
        elif self.picked_object_id > index:
            self.picked_object_id -= 1

    def replace_object(self, index: int, obj):
        """Swap the object at `index` for `obj` and sync the scene to the GPU."""
        new_objects = list(self.objects)
        new_objects[index] = obj
        self.replace_objects(new_objects)

    def sync_objects_to_gpu(self):
        """Mark the objects changed: the scene box, the SDF grid and the
        renderer's accumulation are rebuilt from the objects' IR lazily."""
        self._bounds_dirty = True
        self._grid_dirty = True
        # Phase 8: signal render() to restart RT accumulation gracefully.
        self._scene_dirty = True

        # has_analytic_layer tells render kernels whether to supplement the
        # grid sample with the objects themselves (needed when non-bakeable
        # refs/meshes/fluids are present).
        has_analytic = self.has_analytic_objects
        self.has_analytic_layer[None] = 1 if has_analytic else 0
        # Default OFF: both render tiers trace reflection/refraction rays,
        # which amplify the SDF cache's trilinear-rounded box edges and
        # lattice ripples into visibly fuzzy surfaces — the analytic path's
        # crisp microfacets are preferred for typical few-object scenes.
        # Issue #59: but this is a preference, not a hardcoded 0 — scenes
        # with many expensive loop-based custom primitives opt in via
        # Scene(sdf_cache=True) / scene.sdf_cache = True / the controls
        # checkbox to turn every march step into an O(1) grid sample, and
        # that choice must survive scene edits. _grid_dirty was set above,
        # so _ensure_grid_clean() rebakes lazily on the next frame.
        self.use_sdf_cache[None] = 1 if self._sdf_cache_pref else 0
        self.sync_overhang_mask()

        # Rebuild the concatenated particle buffer (filtering out disabled
        # clouds) every sync so toggling one live actually hides its points.
        self._prepare_point_clouds()

    def sync_overhang_mask(self):
        """Upload which objects the overhang overlay checks: the printed
        ones (an object's `printed` attribute, true by default). Call after
        changing one; sync_objects_to_gpu() calls it too."""
        skip = np.zeros(self.max_objects, dtype=np.int32)
        for i, obj in enumerate(self.objects[:self.max_objects]):
            skip[i] = 0 if getattr(obj, "printed", True) else 1
        self.overhang_skip.from_numpy(skip)

    @contextlib.contextmanager
    def printed_only(self):
        """Within this block, only the printed objects are enabled: objects
        with `printed = False` (fluids, references to the part...) are
        disabled, then re-enabled on exit. For whatever samples the scene
        SDF to make or check the print: overhang analysis, mesh export.
        Costs two sync_objects_to_gpu() calls when anything is left out.

        With grid edits pending (shell, offset...) it leaves the objects
        alone and warns: the edited grid holds every object as it was
        baked, so it can't leave one out, and the syncs would mark the grid
        for a rebake that discards the edits (issue #99)."""
        skipped = [o for o in self.objects
                   if not getattr(o, "printed", True) and getattr(o, "enabled", True)]
        if skipped and self._grid_edits:
            log.warning(f"[Scene] WARNING: grid edits ({', '.join(dict.fromkeys(self._grid_edits))}) "
                  f"hold every object, so {len(skipped)} unprinted object(s) can't be left "
                  f"out: {', '.join(type(o).__name__ for o in skipped)}.")
            skipped = []
        for o in skipped:
            o.enabled = False
        if skipped:
            self.sync_objects_to_gpu()
        try:
            yield
        finally:
            for o in skipped:
                o.enabled = True
            if skipped:
                self.sync_objects_to_gpu()

    def sync_materials(self):
        """Cheap material-only sync for live editing (Material tab slider
        drags): restarts the renderer's accumulation without marking the
        scene box or the SDF grid (which holds distances only) stale."""
        self._scene_dirty = True

    def _prepare_point_clouds(self):
        if not self.point_clouds:
            return

        active_clouds = [pc for pc in self.point_clouds if getattr(pc, 'enabled', True)]

        total_particles = 0
        for pc in active_clouds:
            _, _, count = pc.get_active_particles()
            total_particles += count

        if total_particles > 0:
            self.particle_vertices = ti.Vector.field(3, dtype=ti.f32, shape=total_particles)
            self.particle_colors = ti.Vector.field(3, dtype=ti.f32, shape=total_particles)

            offset = 0
            for pc in active_clouds:
                points, colors, count = pc.get_active_particles()
                if points is not None and count > 0:
                    self._copy_particles(self.particle_vertices, self.particle_colors, points, colors, offset, count)
                    offset += count
        else:
            # All point clouds disabled (or none had active particles) —
            # clear any stale buffer from a previous sync so gui_scene.particles
            # (gated on `self.particle_vertices is not None`) stops drawing.
            self.particle_vertices = None
            self.particle_colors = None

    @ti.kernel
    def _copy_particles(self, dest_pos: ti.template(), dest_col: ti.template(), src_pos: ti.template(), src_col: ti.template(), offset: ti.i32, count: ti.i32):
        for i in range(count):
            dest_pos[offset + i] = src_pos[i]
            dest_col[offset + i] = src_col[i]

    # ── Phase 12: Fluid Particle → SDF Export ────────────────────────────────

    def freeze_fluid(self, fluid_system, filename=None, resolution=128, bounds=None):
        """Freeze a FluidSystem's current particle state into a static STL mesh.

        Evaluates `fluid_system.SDF(p)` over a dense voxel grid, extracts the
        isosurface at level 0 via marching cubes, and optionally writes an STL.

        Parameters
        ----------
        fluid_system : FluidSystem
            The fluid object whose current particle positions will be frozen.
            The spatial hash must have been built at least once (i.e. the
            simulation must have started).  Call ``fluid_system.grid.build(...)``
            beforehand if needed.
        filename : str or None
            Output STL path.  Pass ``None`` to skip writing (mesh is returned).
        resolution : int
            Voxel grid resolution per axis (default 128).  Higher values give
            finer surface detail at O(resolution³) cost.
        bounds : tuple((x0,y0,z0),(x1,y1,z1)) or None
            World-space bounding box for the sampling domain.  When ``None``,
            computed automatically from the current particle positions padded
            by ``radius + 0.5`` (smooth-union reach).

        Returns
        -------
        trimesh.Trimesh or None
            The extracted mesh on success.  Returns ``None`` when no
            particles are active or no isosurface is found.
        """
        import numpy as np
        try:
            import trimesh as _trimesh
            from skimage import measure as _measure
        except ImportError as exc:
            raise ImportError(
                "freeze_fluid requires 'trimesh' and 'scikit-image'.  "
                "Install them with: pip install trimesh scikit-image"
            ) from exc

        n = int(fluid_system.count)
        if n == 0:
            log.warning("[freeze_fluid] No active particles — nothing to freeze.")
            return None

        # ── Determine sampling bounds ─────────────────────────────────────
        if bounds is not None:
            b_min = np.array(bounds[0], dtype=np.float32)
            b_max = np.array(bounds[1], dtype=np.float32)
        else:
            pos_np   = fluid_system.positions[:n]
            inflate  = float(fluid_system.radius) + 0.5
            b_min    = pos_np.min(axis=0) - inflate
            b_max    = pos_np.max(axis=0) + inflate

        log.info(f"[freeze_fluid] Sampling {n} particles at resolution={resolution}³ …")

        # ── Sample fluid SDF into a grid (its IR, on NumPy) ──────────────
        axes = [np.linspace(float(b_min[a]), float(b_max[a]), resolution) for a in range(3)]
        pts = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
        grid_data = np.asarray(fluid_system.evaluate(pts), np.float32).reshape((resolution,) * 3)

        # ── Marching cubes at the zero isocontour ─────────────────────────
        try:
            verts, faces, normals, _ = _measure.marching_cubes(
                grid_data, level=0.0)
        except ValueError:
            log.warning("[freeze_fluid] No isosurface found at level 0.0.")
            return None

        # Transform vertex indices back to world space
        size = b_max - b_min
        step = size / (resolution - 1)
        verts_world = verts * step + b_min

        mesh = _trimesh.Trimesh(vertices=verts_world, faces=faces,
                                vertex_normals=normals)

        # ── Watertightness advisory ───────────────────────────────────────
        if not mesh.is_watertight:
            log.warning("[freeze_fluid] WARNING: exported mesh is not watertight. "
                  "Particles near the sampling boundary may create open edges. "
                  "Consider enlarging the sampling bounds.")

        n_tris = len(faces)
        if filename:
            mesh.export(filename)
            log.info(f"[freeze_fluid] Exported {n_tris:,} triangles → {filename}")
        else:
            log.info(f"[freeze_fluid] Mesh ready ({n_tris:,} triangles). "
                  "Pass filename= to write STL.")

        return mesh

    # ── Phase 13: STEP / BREP Export ─────────────────────────────────────────

    def export_step(self, path: str, resolution: int = 128,
                    analytic: bool | None = None) -> bool:
        """Export the scene to a STEP (.step / .stp) file.

        Two export strategies are available:

        **Analytic path** (``analytic=True`` or auto-detected)
          Writes exact B-Rep geometry (centre and orientation applied) for
          scenes composed entirely of unmodified ``Box``, ``Sphere``, and
          ``Cylinder`` primitives.  No external dependencies required.
          CSG-combined/deformed objects and unsupported primitive types are
          skipped and named in a ``[StepWriter] SKIPPED`` line.

        Grid-level edits (``shell``, ``offset``, ``bool_*``, filters …)
        live only in the baked SDF grid, which the analytic writer can't
        read: while any are pending the default picks the tessellated
        path, which meshes the grid. Forcing ``analytic=True`` then warns
        that they're left out.

        **Tessellated path** (``analytic=False``)
          Meshes the scene with marching cubes (``MarchingCubes.mesh_scene``,
          the same mesh ``export_sdf_to_stl`` writes) and writes it as
          faceted B-rep solids: one planar face per triangle, one solid per
          body, cavities (e.g. from ``shell``) as voids. Exact to the mesh,
          not to the SDF; raise ``resolution`` for finer facets. CAD tools
          import each triangle as a face, so a dense mesh is slow to open
          (OpenCascade: minutes at ~60k triangles); for printing, export
          STL instead. Requires ``trimesh`` and ``scikit-image``.

        When ``analytic=None`` (default), the analytic path is used if
        *all* objects in the scene are supported primitives and there are
        no grid edits; otherwise the tessellated path is attempted.

        Parameters
        ----------
        path       : str   — output file path (e.g. ``"scene.step"``).
        resolution : int   — voxel resolution for the tessellated path (default 128).
        analytic   : bool or None — force analytic (True), tessellated (False),
                     or auto-detect (None).

        Returns
        -------
        bool — True only if a STEP file with at least one solid was written.
        """
        from .step_writer import write_scene_step, step_unsupported_reason

        # Class name alone isn't enough: a Box with a subtraction() is still
        # a Box, but the analytic writer can only emit the bare primitive.
        all_supported = all(
            step_unsupported_reason(obj) is None
            for obj in self.objects if getattr(obj, "enabled", True)
        )

        use_analytic = analytic if analytic is not None else (all_supported and not self._grid_edits)

        if use_analytic:
            if self._grid_edits:
                # The analytic writer emits the objects; the edits are only
                # in sdf_grid (the tessellated path meshes that).
                log.warning(f"[export_step] WARNING: grid edits "
                      f"({', '.join(dict.fromkeys(self._grid_edits))}) are not "
                      f"exported — the file holds the geometry from before them.")
            # write_scene_step names anything it skips.
            ok = write_scene_step(self.objects, path, name=self.name or "Scene")
            if not ok:
                log.warning("[export_step] No supported primitives found — nothing written.")
            return ok

        # ── Tessellated path (issue #175) ─────────────────────────────────
        try:
            import trimesh as _trimesh  # noqa: F401
            from skimage import measure as _measure  # noqa: F401
        except ImportError:
            raise ImportError(
                "export_step tessellated path requires 'trimesh' and "
                "'scikit-image'.  Install them, or use analytic=True for "
                "scenes composed only of Box/Sphere/Cylinder primitives."
            )

        from .marching_cubes import MarchingCubes
        from .step_writer import write_mesh_step
        mesh = MarchingCubes.mesh_scene(self, resolution)
        if mesh is None:
            log.warning("[export_step] MarchingCubes produced no mesh — nothing written.")
            return False
        ok = write_mesh_step(mesh, path, name=self.name or "Scene")
        if not ok:
            log.warning("[export_step] The mesh has no closed bodies — nothing written.")
        return ok

    # -------------------------------------------------------------------------
    # Phase 14: Image-Based Lighting (HDRI)
    # -------------------------------------------------------------------------

    def load_hdri(self, path: str) -> None:
        """Load an equirectangular HDRI/LDR image and upload it to the GPU.

        Supports any format readable by imageio (including .hdr, .exr) or PIL
        (.jpg, .png, .tiff, …).  The image is resampled to the fixed internal
        resolution (1024 × 512) and stored in ``hdri_pixels``.  After the call,
        ``hdri_enabled`` is set to 1 so rendering automatically picks it up.

        HDR/EXR files (float32, values may exceed 1.0) are preserved in linear
        light — their high-dynamic-range values are never clipped.  LDR images
        (8- or 16-bit integer, e.g. PNG/JPEG) are normalised to [0, 1] and
        decoded from sRGB to linear, since the renderer treats the texture as
        linear light and gamma-encodes the final image itself (issue #134).
        """
        import numpy as np

        raw_dtype = None
        img = None
        try:
            import imageio
            raw = imageio.imread(path)
            raw_dtype = raw.dtype
            img = np.asarray(raw, dtype=np.float32)
        except ImportError:
            pass

        if img is None:
            try:
                from PIL import Image as _PIL
                raw = _PIL.open(path).convert("RGB")
                raw_dtype = np.array(raw).dtype
                img = np.asarray(raw, dtype=np.float32)
            except ImportError:
                raise RuntimeError(
                    "[load_hdri] Install 'imageio' (for HDR/EXR) or 'Pillow' "
                    "(for LDR) to load HDRI images."
                )

        # LDR (8/16-bit integer) images: normalise to [0, 1], then decode
        # from sRGB — otherwise the output gamma encode is applied on top of
        # the file's own, washing the sky out (issue #134). Float HDR/EXR
        # images are already linear and unbounded, so they are left untouched.
        ldr = raw_dtype is not None and np.issubdtype(np.dtype(raw_dtype), np.integer)
        if ldr:
            full_scale = np.iinfo(raw_dtype).max
            # Pillow < 10.1 loads 16-bit greyscale PNGs as int32 ("I" mode),
            # so the dtype overstates the range; real images are at most 16-bit.
            if full_scale > 65535 and img.max() <= 65535:
                full_scale = 65535
            img = img / float(full_scale)

        # Ensure (H, W, 3)
        if img.ndim == 2:
            img = np.stack([img, img, img], axis=-1)
        elif img.shape[2] > 3:
            img = img[:, :, :3]
        if ldr:
            img = _srgb_to_linear(img)   # before resampling, so it blends linear light
        img = img.astype(np.float32)

        h_src, w_src = img.shape[:2]
        if h_src != self._HDRI_H or w_src != self._HDRI_W:
            # Bilinear resize that preserves HDR values (no uint8 clipping).
            # Uses scipy.ndimage if available; falls back to numpy nearest-neighbour.
            try:
                from scipy.ndimage import zoom
                zy = self._HDRI_H / h_src
                zx = self._HDRI_W / w_src
                img = zoom(img, (zy, zx, 1.0), order=1).astype(np.float32)
            except ImportError:
                # Nearest-neighbour — HDR values preserved, no clipping
                ys = (np.arange(self._HDRI_H) * h_src / self._HDRI_H).astype(np.int32)
                xs = (np.arange(self._HDRI_W) * w_src / self._HDRI_W).astype(np.int32)
                img = img[np.ix_(ys, xs)]

        img = np.ascontiguousarray(img, dtype=np.float32)

        # hdri_pixels is [x, y] = [col, row]; img is [row, col, 3] — transpose
        self.hdri_pixels.from_numpy(np.ascontiguousarray(np.transpose(img, (1, 0, 2))))
        self.hdri_image = img            # (H, W, 3), as the WGSL renderer takes it (ir.from_scene)
        self._view_dirty = True
        self.hdri_enabled[None] = 1
        self._hdri_loaded = True
        log.info(f"[load_hdri] Loaded '{path}' → {self._HDRI_W}×{self._HDRI_H} HDRI texture.")

    # -------------------------------------------------------------------------
    # Reference image overlay
    # -------------------------------------------------------------------------

    def import_reference_image(self, path: str) -> None:
        """Load an image and display it as a picture-in-picture overlay on
        top of the rendered view — useful for tracing a profile or matching
        a material against a source image while modelling.

        Adjust placement with ``ref_image_scale`` (size), ``ref_image_offset``
        (``[x, y]`` pixels from the bottom-left margin) and ``ref_image_opacity``
        (blend strength), or via the "Reference" tab in the controls window.
        Toggle visibility with ``show_ref_image``.

        The WGSL window blends the image into the picture under the panel
        (``viewer.PRESENT_WGSL``); ``render_image`` does not draw it. See
        ``reference_box`` for where it lands.

        Raises ``FileNotFoundError`` if ``path`` doesn't exist.
        """
        import os
        import numpy as np

        log.info(f"Importing reference image from: {path}")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Reference image not found: {path}")

        img = None
        try:
            import imageio
            raw = imageio.imread(path)
            img = np.asarray(raw, dtype=np.float32)
            if np.asarray(raw).dtype == np.uint8:
                img = img / 255.0
        except ImportError:
            pass

        if img is None:
            try:
                from PIL import Image as _PIL
                raw = _PIL.open(path).convert("RGBA")
                img = np.asarray(raw, dtype=np.float32) / 255.0
            except ImportError as e:
                raise ImportError(
                    "import_reference_image needs 'imageio' or 'Pillow'") from e

        # Ensure (H, W, 4) RGBA in [0, 1]
        if img.ndim == 2:
            img = np.stack([img, img, img], axis=-1)
        h, w, c = img.shape
        if c == 1:
            img = np.repeat(img, 3, axis=-1)
            c = 3
        if c == 3:
            img = np.dstack((img, np.ones((h, w), dtype=np.float32)))
        elif c > 4:
            img = img[:, :, :4]
        img = np.ascontiguousarray(img, dtype=np.float32)

        self.ref_image_pixels = img
        self._ref_image_version += 1
        self.ref_image_h = h
        self.ref_image_w = w
        self.ref_image_scale = 1.0
        self.ref_image_offset = [0.0, 0.0]
        self.show_ref_image = True
        log.info(f"Imported reference image: {path} ({w}×{h})")

    def clear_reference_image(self) -> None:
        """Remove the loaded reference image and hide the overlay."""
        self.ref_image_pixels = None
        self._ref_image_version += 1
        self.ref_image_w = 0
        self.ref_image_h = 0
        self.show_ref_image = False

    def reference_box(self):
        """Where the reference image sits in the window: ``(x0, y0, w, h)`` in render
        pixels, y up from the bottom edge. A box 35% of the window's height (times
        ``ref_image_scale``) with the picture's aspect ratio, 24 px in from the
        bottom-left corner and panned by ``ref_image_offset``."""
        box_h = self.res[1] * 0.35 * self.ref_image_scale
        box_w = box_h * self.ref_image_w / max(self.ref_image_h, 1)
        return (24.0 + self.ref_image_offset[0], 24.0 + self.ref_image_offset[1], box_w, box_h)

    def clear_hdri(self) -> None:
        """Disable the HDRI map and revert to the solid background colour.

        Also resets ``hdri_exposure`` to 1.0 so the next ``load_hdri`` call
        starts from a neutral exposure rather than inheriting a previous setting.
        """
        self.hdri_enabled[None] = 0
        self.hdri_exposure[None] = 1.0

    def set_skylight(self, color=None, intensity=None, enabled=None) -> None:
        """Configure the diffuse-ambient skylight fill.

        The skylight is a constant, omnidirectional ambient term added to
        every shaded pixel.  Independent of the HDRI: when HDRI is off it is
        the only source of indirect lighting; when HDRI is on it stacks as a
        gentle base lift so shadow areas still read.

        Parameters
        ----------
        color : sequence of 3 floats, optional
            Linear-space RGB tint of the skylight.  Default is a soft cool
            gray ``(0.55, 0.62, 0.72)``.
        intensity : float, optional
            Multiplier on ``color``.  0.0 disables the contribution; 1.0 gives
            full-intensity flat lighting.  Default 0.40.
        enabled : bool, optional
            Hard on/off switch.  Equivalent to setting intensity to 0 but
            preserves the configured colour/intensity for later toggling.
        """
        self._view_dirty = True          # the WGSL window re-reads its Taichi-held settings
        if color is not None:
            self.skylight_color[None] = ti.Vector([float(color[0]),
                                                    float(color[1]),
                                                    float(color[2])])
        if intensity is not None:
            self.skylight_intensity[None] = float(max(intensity, 0.0))
        if enabled is not None:
            self.skylight_enabled[None] = 1 if enabled else 0

    def set_light_env(self, scale):
        """How much of the background colour lights the scene (WGSL renderer).

        The backdrop the camera sees and the light an escaped bounce or the
        ambient term takes from it are separate: ``scale`` multiplies the
        colour background (not an HDRI) for the second. 1.0 lights the scene
        with the full backdrop; a pale studio backdrop wants about 0.2, or the
        scene sits in a white dome and washes out. Themes set it with the
        ``'light_env'`` key.
        """
        self.light_env_scale = float(max(scale, 0.0))
        self._view_dirty = True

    def set_exposure(self, exposure):
        """Multiplier on the radiance before the tonemap (WGSL renderer); 1.0 is neutral."""
        self.exposure = float(max(exposure, 0.0))
        self._view_dirty = True

    def _compute_fluid_aabb(self, obj):
        """FluidSystem particle box, inflated by the metaball smooth-union
        reach; a placeholder box with no particles."""
        n = int(obj.count)
        inflate = float(obj.radius) + 0.35   # radius + smoothing k (0.35)
        if n > 0:
            pos = np.asarray(obj.positions[:n], np.float64)
            return tuple(pos.min(axis=0) - inflate), tuple(pos.max(axis=0) + inflate)
        return (-1.0, -1.0, -1.0), (1.0, 1.0, 1.0)

    def _unbounded_fallback_aabb_np(self):
        """Sentinel world-space (min, max) numpy arrays for an object with
        no finite bound — the scene's build volume if one exists, else a
        large sentinel box. Used for objects with no grid AABB at all and
        for GeometryObject.aabb_hint() returning None (unbounded — TPMS
        lattices, or a type with no derived bound yet; see issue #66)."""
        bv = getattr(self, 'build_volume', None)
        bv_size = getattr(bv, 'size_val', None) if bv is not None else None
        bv_center = getattr(bv, 'center_val', None) if bv is not None else None
        if bv_size is not None:
            half = np.array([float(bv_size[0]), float(bv_size[1]), float(bv_size[2])]) * 0.5
            cen = (np.array([float(bv_center[0]), float(bv_center[1]), float(bv_center[2])])
                   if bv_center is not None else np.zeros(3))
        else:
            half = np.array([1.0e4, 1.0e4, 1.0e4])
            cen = np.zeros(3)
        return cen - half, cen + half

    def _update_bounds(self):
        """Recompute `scene_aabb`, the union of every object's box (see
        _object_leaf_aabb), when the objects changed. The grid bake and the
        exports fit it."""
        if not self._bounds_dirty:
            return
        self._bounds_dirty = False
        boxes = []
        for obj in self.objects:
            if isinstance(obj, FluidSystem):
                boxes.append(tuple(np.asarray(v, np.float64) for v in self._compute_fluid_aabb(obj)))
            else:
                boxes.append(self._object_leaf_aabb(obj)[:2])
        if not boxes:
            self.scene_aabb = None
            return
        self.scene_aabb = (np.min([b[0] for b in boxes], axis=0), np.max([b[1] for b in boxes], axis=0))

    def _object_leaf_aabb(self, obj):
        """World-space (min, max, unbounded) for one non-fluid object.

        ``unbounded`` is True when the box is a stand-in rather than a
        bound on the surface: no box could be derived (TPMS lattices), or
        an operator's IR bounds aren't finite. An explicit set_sdf_bounds
        certificate wins; a composed object (CSG, warps...) gets the bounds
        proven from its IR."""
        explicit = obj.sdf_bounds_hint(include_ir=False)
        if explicit is not None:
            return np.asarray(explicit[0], np.float64), np.asarray(explicit[1], np.float64), False
        if _is_composed(obj):
            b = _ir_finite_bounds(obj.to_ir())
            if b is not None:
                return np.asarray(b[0], np.float64), np.asarray(b[1], np.float64), False
            lo, hi = self._unbounded_fallback_aabb_np()
            return lo, hi, True
        return self._object_world_aabb(obj)

    def _object_world_aabb(self, obj):
        """World-space (min, max, unbounded) for one bare (uncomposed)
        object: its own grid's box for a grid-backed object, else its
        aabb_hint() placed by center/orientation."""
        if _is_grid_backed(obj):
            unbounded = False
            gmin = getattr(obj, 'grid_min', None)
            gmax = getattr(obj, 'grid_max', None)
            if gmin is None:
                gmin = getattr(obj, 'bounds_min', None)
                gmax = getattr(obj, 'bounds_max', None)
            if gmin is None:
                fb_min, fb_max = self._unbounded_fallback_aabb_np()
                gmin, gmax = fb_min.tolist(), fb_max.tolist()
                unbounded = True
            gmin_np = np.array([float(gmin[0]), float(gmin[1]), float(gmin[2])])
            gmax_np = np.array([float(gmax[0]), float(gmax[1]), float(gmax[2])])
            center = getattr(obj, 'center', None)
            if center is None:
                # world-space already (Spline/Sweep/LineSegments/MeshObject)
                wmin, wmax = gmin_np, gmax_np
            else:
                # local-frame (Polyhedron/RevolutionSolid): a circumscribing
                # sphere, so an arbitrary rotation can't escape the box
                c = np.array([float(center[0]), float(center[1]), float(center[2])])
                local_mid = (gmin_np + gmax_np) * 0.5
                local_half_radius = float(np.linalg.norm((gmax_np - gmin_np) * 0.5))
                orientation = getattr(obj, 'orientation', None)
                if orientation is not None:
                    q = np.array([float(orientation[0]), float(orientation[1]),
                                  float(orientation[2]), float(orientation[3])])
                    world_mid = c + _quat_rotate_np(q, local_mid)
                else:
                    world_mid = c + local_mid
                wmin = world_mid - local_half_radius
                wmax = world_mid + local_half_radius
            return np.asarray(wmin, dtype=np.float64), np.asarray(wmax, dtype=np.float64), unbounded

        # Issue #66: aabb_hint() is the conservative bound of every analytic
        # primitive; None means unbounded (TPMS lattices), which gets the
        # build-volume/sentinel fallback rather than a zero-size point.
        center = getattr(obj, 'center', [0.0, 0.0, 0.0])
        orientation = getattr(obj, 'orientation', None)
        hint = obj.aabb_hint()
        if hint is None:
            wmin, wmax = self._unbounded_fallback_aabb_np()
            unbounded = True
        else:
            local_min, local_max = hint
            wmin, wmax = _world_aabb_from_local(center, orientation, local_min, local_max)
            unbounded = False
        return np.asarray(wmin, dtype=np.float64), np.asarray(wmax, dtype=np.float64), unbounded

    def _open_controls_window(self):
        """Create (or recreate) the controls window."""
        from .controls_window import ControlsWindow
        if self._controls_window and self._controls_window.alive:
            return
        self._controls_window = ControlsWindow(self)

    def set_control_window(self, visible=True):
        self.show_controls = visible
        if visible and not self.headless:
            self._open_controls_window()
        elif not visible and self._controls_window:
            self._controls_window.close()
            self._controls_window = None
        
    def set_theme(self, theme_name):
        if theme_name in self.themes:
            self.current_theme = theme_name
            t = self.themes[theme_name]
            self.active_theme_bg = ti.Vector(t['bg_color'])
            # sky_color is the zenith tone for the horizon->zenith background
            # gradient in get_background(); falls back to bg_color for themes
            # that don't define one so the gradient degenerates to a flat fill.
            self.active_theme_sky = ti.Vector(t.get('sky_color', t['bg_color']))
            self.active_theme_floor = ti.Vector(t['floor_color'])
            self.active_theme_bbox = ti.Vector(t['bbox_color'])
            self.active_theme_slice_in = ti.Vector(t['slice_in'])
            self.active_theme_slice_out = ti.Vector(t['slice_out'])
            self.active_theme_diffuse = ti.Vector(t.get('diffuse', [1.0, 1.0, 1.0]))
            self.active_theme_specular = ti.Vector(t.get('specular', [1.0, 1.0, 1.0]))

            # Skylight: theme-owned so it complements bg_color instead of
            # fighting it. Falls back to the constructor's cool-grey default
            # for themes that don't define one, and set_skylight() can still
            # override afterwards for scene-specific tuning.
            if hasattr(self, 'skylight_color') and 'skylight_color' in t:
                self.skylight_color[None] = ti.Vector(t['skylight_color'])
            if hasattr(self, 'skylight_intensity') and 'skylight_intensity' in t:
                self.skylight_intensity[None] = float(t['skylight_intensity'])
            self.light_env_scale = float(t.get('light_env', 1.0))
            self._view_dirty = True

            for i, light in enumerate(t['lights']):
                self.lights[i].pos = light['pos']
                self.lights[i].color = light['color']
                self.lights[i].intensity = light['intensity']
                l_type = light.get('type', 'point')
                self.lights[i].type = 1 if l_type == 'directional' else 0

    def set_sun_lighting(self, direction=(-0.5, 0.8, 0.5), color=(1.0, 0.92, 0.85), intensity=4.5):
        """
        Configures the lighting to simulate a sunny day.
        Light 0 becomes the Sun (Directional).
        Light 1 becomes a Sky Fill.
        Light 2 becomes a Ground Bounce.
        """
        # Light 0: Sun
        self.lights[0].pos = ti.Vector(direction).normalized()
        self.lights[0].color = ti.Vector(color)
        self.lights[0].intensity = intensity
        self.lights[0].type = 1 # Directional
        
        # Light 1: Sky Fill (Cool Blue)
        self.lights[1].pos = ti.Vector([0.0, 100.0, 0.0])
        self.lights[1].color = ti.Vector([0.2, 0.5, 0.9])
        self.lights[1].intensity = 1.2
        self.lights[1].type = 0 # Point
        
        # Light 2: Ground Bounce (Warm Earth)
        self.lights[2].pos = ti.Vector([0.0, -50.0, 0.0])
        self.lights[2].color = ti.Vector([0.7, 0.5, 0.3])
        self.lights[2].intensity = 0.8
        self.lights[2].type = 0 # Point

    def is_mouse_over_ui(self, mouse_pos):
        if self._controls_window and self._controls_window.alive:
             # Check if mouse is within the controls window rect
             return self._controls_window.contains(mouse_pos[0], mouse_pos[1])
        return False

    def show_loading(self, message="Loading...", progress=None, detail=None, elapsed=None):
        if self.headless:
            # No window/canvas/gui to draw a loading overlay onto — precompile()
            # and friends call this unconditionally regardless of mode, so this
            # must no-op rather than raise on self.canvas/self.window being None.
            return
        # Every real call site starts a new boot sequence at progress=None or
        # 0.0 and ends it at 1.0 (precompile()'s 3 stages, the one-time RT
        # kernel compile's 2 calls, the one-shot "Initializing Renderer..."
        # flash) — so a fresh/near-zero progress value is our cue to start
        # accumulating a new log rather than appending to the old one.
        if progress is None or progress <= 0.0:
            self._boot_log = []
        self._boot_log.append({"message": message, "detail": detail, "progress": progress})

        # Drawn on the CPU (controls/loading.py): this screen is up while
        # kernels compile, so it must not need a kernel of its own.
        from taichi.ui.utils import get_field_info
        from .controls import loading
        ctx = self._ui_context()
        self._loading_frame = loading.render(self.res, ctx.fonts, self._boot_log, elapsed, ctx.scale)
        if self._viewer is not None:
            self._viewer.show_frame(self._loading_frame)
            return
        self.canvas.canvas.set_image(get_field_info(self._loading_frame))
        self.window.show()

    # ── Live boot sequence (issue #153) ────────────────────────────────────
    # Taichi compiles each kernel in one GIL-holding C++ call, so nothing can
    # redraw *during* it. These helpers redraw at every boundary we do
    # control — step start and, via _boot_watch_kernels, right before each
    # kernel's C++ compile — with time-based progress estimated from the
    # durations recorded on the previous run.
    _boot_fingerprint = None


    def sync_uniforms(self):
        """Write CPU-side scene state into self.uniforms[None] before kernel dispatch."""
        u = self.uniforms
        bv = self.build_volume
        if bv is not None:
            u[None].has_bv         = 1
            u[None].bv_center      = bv.center_val
            u[None].bv_bounds      = bv.bounds_val
            u[None].bv_shape       = bv.shape_id
            u[None].bv_thickness   = bv.line_thickness
            u[None].bv_bbox_alpha  = bv.bbox_alpha
            u[None].bv_floor_alpha = bv.floor_alpha
            u[None].bv_bbox_color  = self.active_theme_bbox
            u[None].bv_floor_color = self.active_theme_floor
        else:
            u[None].has_bv         = 0
            u[None].bv_center      = ti.Vector([0.0, 0.0, 0.0])
            u[None].bv_bounds      = ti.Vector([0.0, 0.0, 0.0])
            u[None].bv_shape       = 0
            u[None].bv_thickness   = 0.25
            u[None].bv_bbox_alpha  = 1.0
            u[None].bv_floor_alpha = 1.0
            u[None].bv_bbox_color  = ti.Vector([0.0, 0.0, 0.0])
            u[None].bv_floor_color = ti.Vector([0.0, 0.0, 0.0])
        u[None].show_bbox         = int(self.show_bbox)
        u[None].show_floor        = int(self.show_floor)
        u[None].bg_color          = self.active_theme_bg
        u[None].sky_zenith_color  = self.active_theme_sky
        u[None].slice_color_in    = self.active_theme_slice_in
        u[None].slice_color_out   = self.active_theme_slice_out
        u[None].theme_diffuse     = self.active_theme_diffuse
        u[None].theme_specular    = self.active_theme_specular
        u[None].use_gradient      = int(self.use_gradient)
        u[None].slice_sdf_density = float(self.slice_sdf_density)
        u[None].skylight_enabled   = int(self.skylight_enabled[None])
        u[None].skylight_color     = self.skylight_color[None]
        u[None].skylight_intensity = float(self.skylight_intensity[None])


    def set_render_tier(self, tier: int):
        """Deprecated no-op: there is one render tier now (the progressive path tracer),
        so there is nothing to set. Removed in 0.4."""
        import warnings
        warnings.warn("Scene.set_render_tier() does nothing: the window path-traces progressively. "
                      "It will be removed in 0.4.", DeprecationWarning, stacklevel=2)


    def precompile(self):
        """Triggers compilation of kernels with a loading screen update.

        With ``Scene(preview=True)`` (the default) the flat-shaded preview
        kernel compiles and displays first — geometry appears in ~1-2s and
        stays on screen as the backdrop to the loading panel while the full
        Visibility/Direct kernels compile behind it.
        """
        if self._wgsl_view() is not None:
            return self._viewer.precompile()

    def start(self):
        """Run the standard interactive render loop until the window closes.

        Equivalent to the boilerplate every example repeats:

            is_compiled = False
            while renderer.window.running:
                if not is_compiled:
                    renderer.precompile()
                    is_compiled = True
                else:
                    renderer.camera.update(renderer.window, renderer.handle_input)
                    renderer.render()
                    renderer.show()

        so a script can just call `renderer.start()` instead.
        """
        if not self.headless:
            while self.window.running:
                self.camera.update(self.window, self.handle_input)
                if not self.window.running:
                    break
                self.render()
                self.show()
                if self._rt_idle():
                    _time.sleep(1.0 / 60.0)
            return
        raise RuntimeError(
            "Scene.start() drives a live window loop: it can't run on a headless Scene. "
            "Call precompile()/render() directly instead, or construct the Scene with headless=False."
        )

    def _rt_idle(self) -> bool:
        """True when the last frame had nothing left to compute: ``start()`` uses it to stop
        busy-spinning the CPU loop until the camera moves or a control panel edit changes
        something."""
        return self._viewer.idle and not self.camera.is_over_ui

    def render_image(self, samples=64, res=None, camera=None, bounces=None, seed=0, backend=None):
        """Path-trace the scene to an image: float32 (H, W, 3) in [0, 1], top row first.

        Works on a headless Scene (no window needed). ``camera`` is a ``Camera`` or
        ``(pos, target)`` (default: the scene's camera); ``res`` (W, H) defaults to the
        scene's; ``bounces`` to ``rt_max_bounces``. The WGSL path tracer renders it,
        repeatable for a ``seed``; it raises where wgpu has no adapter or the scene has a
        part it can't draw (``viewer.unsupported``). ``backend`` is kept for old scripts
        ("wgsl" only; "taichi" raises).
        """
        from . import viewer
        from .ir import wgsl_run
        if backend is not None:
            viewer.resolve_backend(backend, True)
        if camera is None:
            camera = self.camera
        pos, target = (camera.pos, camera.target) if hasattr(camera, "pos") else camera
        pos = tuple(float(x) for x in pos)
        target = tuple(float(x) for x in target)
        res = tuple(int(x) for x in (res or self.res))
        bounces = int(self.rt_max_bounces if bounces is None else bounces)
        why = None if wgsl_run.available() else "no wgpu adapter"
        why = why or viewer.unsupported(self)
        if why is not None:
            raise RuntimeError(f"the WGSL renderer can't render this scene ({why})")
        from .ir.from_scene import wgsl_inputs
        self.sync_objects_to_gpu()
        ws, mats, lights, env = wgsl_inputs(self)
        img = ws.path_trace(pos, target, mats, lights, env, res, samples=int(samples),
                            max_bounces=bounces, seed=int(seed))
        return np.ascontiguousarray(np.asarray(img, np.float32).transpose(1, 0, 2)[::-1])

    def save_image(self, path, **kw):
        """``render_image(**kw)`` saved as an 8-bit image (PNG, JPEG, ... by extension).
        Returns the float image."""
        from PIL import Image
        img = self.render_image(**kw)
        Image.fromarray((np.clip(img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)).save(path)
        return img

    # ── Per-primitive SDF helpers ─────────────────────────────────────────────
    # Each primitive lives in its own @ti.func so Taichi can share compiled
    # bodies across call sites instead of inlining a 200-line dispatch tree.


    # --- PASS 1: VISIBILITY KERNEL (Lean & Fast) ---

    # --- Helper: Render Overlays (Extracted to keep kernel clean) ---


    # ── Rendering Mode Helpers ────────────────────────────────────────────────


    # ── RAY TRACE MODE ────────────────────────────────────────────────────────
    # Progressive path tracer.  Each call shoots one sample per pixel and
    # accumulates into rt_accum / rt_sample_count.  _rt_tonemap() then
    # averages the buffer and writes an ACES-tonemapped result to pixels_accum.
    # The image starts noisy on frame 1 and converges toward photorealism over
    # hundreds of samples (~10 s at 60 fps).


    # ── Printability / Overhang ───────────────────────────────────────────────

    @property
    def has_grid_edits(self) -> bool:
        """True while sdf_grid holds edits (shell, offset, booleans,
        filters) that the objects don't: exports then read the grid."""
        return bool(self._grid_edits)

    def grid_bounds(self):
        """The baked grid's world-space box, as two numpy arrays."""
        return (self.grid_bounds_min[None].to_numpy().astype(np.float64),
                self.grid_bounds_max[None].to_numpy().astype(np.float64))

    def _plate_tolerance(self):
        """How far above the build plate a downward face still rests on it
        (one layer, floored at the ray march's hit precision)."""
        return max(float(self.build_volume.layer_height), 1e-3)


    def _feature_overlay_ready(self) -> bool:
        return bool(self.show_feature_overlay and self._feature_mask is not None)

    def set_feature_report(self, report):
        """Show a ``FeatureSizeReport`` in the viewport: thin walls in
        magenta, narrow gaps in cyan (the faces touching the flagged
        voxels). Clear with ``set_feature_report(None)``."""
        self.feature_report = report
        if report is None:
            self.show_feature_overlay = False
            return
        mask = np.zeros(report.thin_solid.shape, dtype=np.uint8)
        mask[report.thin_gap] = 2
        mask[report.thin_solid] = 1
        if self._feature_mask is None or tuple(self._feature_mask.shape) != mask.shape:
            self._feature_mask = ti.ndarray(ti.u8, mask.shape)
        self._feature_mask.from_numpy(mask)
        from .ir.wgsl_scene import FeatureMask
        self._feature_view = FeatureMask(mask, report.gmin, report.cell)   # the WGSL window's copy
        self.show_feature_overlay = True

    def check_min_feature(self, min_feature_size: float, resolution: int = None, **kwargs):
        """Flag walls and gaps thinner than ``min_feature_size`` (scene
        units) and show them in the viewport (Direct quality). Returns the
        ``FeatureSizeReport``; see ``Printability.FeatureSizeChecker``. Only
        the printed objects count."""
        from .printability import FeatureSizeChecker
        with self.printed_only():
            report = FeatureSizeChecker(self, min_feature_size, resolution=resolution, **kwargs).check()
        self.set_feature_report(report)
        return report


    def render(self, t=0.0, camera=None):
        if self._wgsl_view() is not None:
            return self._viewer.render(camera)

    
    # ── Phase 15: MIS PDF helpers ─────────────────────────────────────────────
    # These functions return the probability density (in solid-angle measure) for
    # sampling direction *l* given surface normal *n*, half-vector *h*, view
    # direction *v*, and surface roughness.  Used by future MIS weight computation
    # to balance BSDF sampling against NEE direct-light sampling.


    def show(self):
        if self._wgsl_view() is not None:
            return self._viewer.show()


    def _ui_context(self):
        """Shared drawing state for the controls panel and selection HUD."""
        if self._ui_ctx is None:
            from .controls.context import UIContext
            self._ui_ctx = UIContext(self.res, None if self._viewer is None else self._viewer.overlay)
        return self._ui_ctx

    def _wgsl_view(self):
        """The scene's WGSL viewer: a window's, or for a headless scene one made here on
        first use (``viewer.headless``, which raises where it can't render the scene)."""
        if self._viewer is None and self.headless:
            from . import viewer
            self._viewer = viewer.headless(self)
        return self._viewer

    def frame_image(self):
        """The frame ``render()`` last drew, as float32 (H, W, 3) in [0, 1], top row first.
        ``render_image`` renders a converged image in one call; this reads what a loop of
        ``render()`` calls has accumulated so far."""
        if self._viewer is not None and self._viewer.session is not None:
            img = self._viewer.session.image()
        else:
            img = np.zeros((int(self.res[0]), int(self.res[1]), 3), np.float32)      # nothing drawn yet
        return np.ascontiguousarray(np.asarray(img, np.float32).transpose(1, 0, 2)[::-1])

    def _window_backend(self, backend):
        """The renderer (see ``backend`` in ``__init__``): always "wgsl". A window raises for a
        scene it can't draw (a ``direct_sdf`` part with no bounds to bake over); a headless
        scene, which may only be exported or voxelised, raises on its first render instead."""
        from . import viewer
        b = viewer.resolve_backend(backend, self.headless)
        why = None if self.headless else viewer.unsupported(self)
        if why is not None:
            raise RuntimeError(f"the WGSL renderer can't draw this scene ({why})")
        return b

    def _draw_pick_hud(self):
        """Show a small "Selection" card with the picked object's identity
        and `describe()` parameters (controls/hud.py).

        Independent of the main controls window (`_controls_window`) and its
        `show_controls` flag — Ctrl+click picking works whenever
        `material_selection=True`, so the HUD should be visible under the
        same condition rather than requiring the full controls panel to be
        open too. Drawn top-right so it never overlaps the controls
        panel's top-left rect.
        """
        if self.headless or self.window is None:
            return
        if not getattr(self, 'material_selection', False):
            return
        if self._pick_hud is None:
            if self.picked_object is None:
                return
            from .controls.hud import PickHUD
            self._pick_hud = PickHUD(self._ui_context())
        self._pick_hud.update(self)

    def pick_object_at(self, norm_x: float, norm_y: float):
        """Identify the scene object under a normalised screen-space cursor position.

        Sphere-traces the primary ray through the pixel corresponding to *(norm_x, norm_y)*
        and returns the matching GeometryObject.

        Parameters
        ----------
        norm_x, norm_y : float
            Cursor position in [0, 1] normalised screen coordinates, as returned
            by ``window.get_cursor_pos()``.  The y-axis increases upward
            (Taichi convention).

        Returns
        -------
        GeometryObject or None
            The scene object under the cursor, or None if the background was hit.

        Side effects
        ------------
        • Sets ``self.picked_object_id`` (int) and ``self.picked_object``.
        • Sets ``self.highlight_obj_id[None]`` for GPU highlight rendering.
        • Prints a one-line summary to the console.

        """
        px = int(norm_x * self.res[0])
        py = int(norm_y * self.res[1])
        px = max(0, min(px, self.res[0] - 1))
        py = max(0, min(py, self.res[1] - 1))

        obj_id = self._wgsl_view().pick(px, py)
        self.picked_object_id       = obj_id
        self.highlight_obj_id[None] = obj_id

        if obj_id < 0:
            self.picked_object = None
            log.info(f"[Picker] ({px}, {py}) → background")
            return None

        # Look up the matching Python object by its position in self.objects.
        if 0 <= obj_id < len(self.objects):
            obj = self.objects[obj_id]
            self.picked_object = obj
            cx, cy, cz = (0.0, 0.0, 0.0)
            c = getattr(obj, 'center', None)
            if c is not None:
                cx, cy, cz = float(c[0]), float(c[1]), float(c[2])
            name = getattr(obj, 'display_name', None) or type(obj).__name__
            info_str = ""
            describe = getattr(obj, 'describe', None)
            if callable(describe):
                info = describe()
                if info:
                    info_str = "  " + ", ".join(
                        f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                        for k, v in info.items()
                    )
            log.info(f"[Picker] ({px}, {py}) → object {obj_id}: {name} "
                  f"({type(obj).__name__})  centre=({cx:.2f}, {cy:.2f}, {cz:.2f}){info_str}")
            return obj

        self.picked_object = None
        log.warning(f"[Picker] ({px}, {py}) → object_id {obj_id} (out of range)")
        return None

    def clear_pick(self):
        """Deselect the currently picked object and remove the highlight."""
        self.picked_object_id       = -1
        self.picked_object          = None
        self.highlight_obj_id[None] = -1

    # ── Undo / Redo ───────────────────────────────────────────────────────────

    def _snapshot_state(self) -> list:
        """Capture a lightweight snapshot of all serialisable object properties.

        Uses the same per-class attribute list as SceneIO but captures only
        the runtime-mutable properties (center, orientation, material, geometric
        params).  MeshObject / FluidSystem / PointCloud entries are stored as
        ``None`` (their SDF state cannot be cheaply snapshotted).

        Returns
        -------
        list
            One dict per object in ``self.objects``; ``None`` for unsupported types.
        """
        snapshot = []
        for obj in self.objects:
            cls = obj.__class__.__name__
            if cls in _SKIP_CLASSES or cls not in _PRIMITIVE_ATTRS:
                snapshot.append(None)
                continue
            attrs = {}
            for attr in _PRIMITIVE_ATTRS[cls]:
                val = getattr(obj, attr, None)
                if val is None:
                    continue
                try:
                    attrs[attr] = _vec_to_list(val)
                except Exception:
                    attrs[attr] = float(val) if not isinstance(val, (bool, int)) else val
            # Capture CSG state (mirrors _serialise_obj in SceneIO)
            csg_other_snap = None
            if obj.csg_other is not None:
                other = obj.csg_other
                other_cls = other.__class__.__name__
                other_attrs = {}
                for attr in _PRIMITIVE_ATTRS.get(other_cls, []):
                    val = getattr(other, attr, None)
                    if val is None:
                        continue
                    try:
                        other_attrs[attr] = _vec_to_list(val)
                    except Exception:
                        other_attrs[attr] = float(val) if not isinstance(val, (bool, int)) else val
                csg_other_snap = {
                    "class":    other_cls,
                    "attrs":    other_attrs,
                    "material": _extract_material(other.material),
                }
            snapshot.append({
                "class":    cls,
                "attrs":    attrs,
                "material": _extract_material(obj.material),
                "csg_type": obj.csg_type,
                "csg_k":    float(obj.csg_k),
                "csg_other": csg_other_snap,
            })
        return snapshot

    def _restore_state(self, snapshot: list) -> None:
        """Apply a state snapshot in-place without reconstructing objects.

        Restores each object's material and geometric attributes, then calls
        ``sync_objects_to_gpu()``.  The render accumulation
        buffers are cleared so the display reflects the restored state immediately.

        Parameters
        ----------
        snapshot : list
            A snapshot previously produced by ``_snapshot_state()``.
        """
        for obj, snap in zip(self.objects, snapshot):
            if snap is None:
                continue
            _apply_material(obj, snap["material"])
            for attr, val in snap["attrs"].items():
                if not hasattr(obj, attr):
                    continue
                current = getattr(obj, attr)
                if hasattr(current, '__len__'):
                    setattr(obj, attr, type(current)(val))
                else:
                    setattr(obj, attr, val)
            # Restore CSG state. Reset first: obj may hold a different
            # composed op than the snapshot's. Dropping the instance `.SDF`
            # (the func lowered from to_ir()) returns the object to its
            # class shape (GeometryObject._ir_state), so the CSG rebuild
            # below composes onto the primitive, not onto a stale tree.
            if 'SDF' in vars(obj):
                del obj.SDF
            obj.csg_type  = 0
            obj.csg_other = None
            obj.csg_k     = 0.0
            csg_type = snap.get("csg_type", 0)
            csg_k    = snap.get("csg_k", 0.0)
            other_snap = snap.get("csg_other")
            if csg_type != 0 and other_snap is not None:
                other = _make_obj(other_snap["class"], other_snap["attrs"])
                if other is not None:
                    _apply_material(other, other_snap["material"])
                    if csg_type == 1:
                        obj.union(other, k=csg_k)
                    elif csg_type == 2:
                        obj.subtraction(other, k=csg_k)
                    elif csg_type == 3:
                        obj.intersection(other, k=csg_k)
            else:
                # No CSG in snapshot — clear any active CSG relationship
                obj.csg_type  = 0
                obj.csg_other = None
                obj.csg_k     = 0.0
        self.sync_objects_to_gpu()
        self._scene_dirty = True          # the window restarts its accumulation
        self._rt_frame_count = 0
        self._accum_count    = 0

    def push_undo_state(self) -> None:
        """Snapshot the current scene and push it onto the undo stack.

        Call this **before** any mutating operation (moving an object, changing
        material, adding/removing geometry) so the previous state can be restored
        with ``undo()``.

        Example
        -------
        ::

            scene.push_undo_state()
            my_sphere.center = ti.Vector([1.0, 0.0, 0.0])
            scene.sync_objects_to_gpu()
            # later:
            scene.undo()   # restores the sphere to its original position
        """
        self._undo_stack.push(self._snapshot_state())

    def undo(self) -> bool:
        """Restore the previous scene state.

        Returns
        -------
        bool
            True if a state was restored; False if the stack is exhausted.
        """
        state = self._undo_stack.undo()
        if state is not None:
            self._restore_state(state)
            log.info(f"[Undo] Restored state "
                  f"({self._undo_stack.current_index + 1}/{self._undo_stack.depth})")
            return True
        log.info("[Undo] Nothing to undo.")
        return False

    def redo(self) -> bool:
        """Re-apply a previously undone scene state.

        Returns
        -------
        bool
            True if a state was restored; False if no redo states remain.
        """
        state = self._undo_stack.redo()
        if state is not None:
            self._restore_state(state)
            log.info(f"[Redo] Restored state "
                  f"({self._undo_stack.current_index + 1}/{self._undo_stack.depth})")
            return True
        log.info("[Redo] Nothing to redo.")
        return False


    def handle_input(self, event):
        if event.key == 'b':
            self.oob_mode = (self.oob_mode + 1) % 3
        elif event.key == 'l':
            self.show_bbox = not self.show_bbox
        elif event.key == 'p':
            self.show_floor = not self.show_floor
        elif event.key == 'g':
            self.show_references[None] = 1 - self.show_references[None]
        elif event.key == 'x':
            # Clear the object selection / highlight
            self.clear_pick()
        elif event.key == 'z':
            self.undo()
        elif event.key == 'y':
            self.redo()
