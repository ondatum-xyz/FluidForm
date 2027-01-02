import logging
import copy
import os
import contextlib

import numpy as np
import time as _time
import math as _math
import warnings as _warnings

from ._deprecation import renamed_argument as _renamed_argument
from .references import References, _srgb_to_linear
from .assets.themes import themes
from .point_cloud import PointCloud
from .fluid_system import FluidSystem
from .ir.nodes import FLUID_K
from .undo_stack import UndoStack
from . import __version__, grid_ops, scene_sampling
from .grid_store import DETAIL_MAX_BYTES, GridStore
from .scene_io import (
    _PRIMITIVE_ATTRS, _extract_material, _SKIP_CLASSES, _vec_to_list,
    _apply_material,
)
from ._runtime import enable_console_logging
from .vec import Vec, as_vec

log = logging.getLogger("fluidform")

# Classes whose SDF reads a grid or table of their own baked at construction
# (Python-side, via trimesh/quickhull/Catmull-Rom baking). Their box comes
# from that grid's grid_min/grid_max (or bounds_min/bounds_max).
_GRID_BACKED_TYPE_NAMES = {
    'Polyhedron', 'Spline', 'Sweep', 'LineSegments', 'RevolutionSolid', 'MeshObject',
    'ScanObject',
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

    Mirrors GeometryObject.rotate_vector's formula exactly, for use in
    _update_bounds' box computation.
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


class SceneLight:
    """One of ``Scene.lights``: ``pos`` (a point light's position, or the direction a
    directional light comes from), ``color``, ``intensity`` and ``type`` (0 point,
    1 directional). Plain Python state: assign tuples, lists or arrays."""

    __slots__ = ("_pos", "_color", "_intensity", "_type")

    def __init__(self, pos=(0.0, 0.0, 0.0), color=(1.0, 1.0, 1.0), intensity=1.0, type=0):
        self.pos, self.color, self.intensity, self.type = pos, color, intensity, type

    pos = property(lambda s: s._pos, lambda s, v: setattr(s, "_pos", as_vec(v, 3)))
    color = property(lambda s: s._color, lambda s, v: setattr(s, "_color", as_vec(v, 3)))
    intensity = property(lambda s: s._intensity, lambda s, v: setattr(s, "_intensity", float(v)))
    type = property(lambda s: s._type, lambda s, v: setattr(s, "_type", int(v)))

    def __repr__(self):
        return (f"SceneLight(pos={self.pos.to_list()}, color={self.color.to_list()}, "
                f"intensity={self.intensity}, type={self.type})")


class SceneSlice:
    """One of ``Scene.slices``: ``data`` = (nx, ny, nz, pos), the plane
    ``dot(p, n) = pos``; ``state`` 0 off, 1 normal, 2 reverse, 3 cut; ``visuals``
    bits 1 plane, 2 SDF contours, 4 field."""

    __slots__ = ("_data", "_state", "_visuals")

    def __init__(self, data=(0.0, 1.0, 0.0, 0.0), state=0, visuals=1):
        self.data, self.state, self.visuals = data, state, visuals

    data = property(lambda s: s._data, lambda s, v: setattr(s, "_data", as_vec(v, 4)))
    state = property(lambda s: s._state, lambda s, v: setattr(s, "_state", int(v)))
    visuals = property(lambda s: s._visuals, lambda s, v: setattr(s, "_visuals", int(v)))

    def __repr__(self):
        return f"SceneSlice(data={self.data.to_list()}, state={self.state}, visuals={self.visuals})"


def _f32vec(v):
    """``v`` rounded to float32, as a Vec: the grid box is drawn in float32 on the GPU,
    so the CPU bake samples the same points."""
    return Vec(np.asarray([float(x) for x in v], np.float32))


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
        self.center_val = as_vec(center, 3)
        self.size_val = as_vec(size, 3)
        self.bounds_val = self.size_val * 0.5
        self.shape_id = 1 if shape == 'cylinder' else 0
        self.line_thickness = 0.25
        self.bbox_alpha = 0.1
        self.floor_alpha = 0.8

        # --- Build direction ---
        bd = [float(v) for v in as_vec(build_direction, 3)]
        mag = _math.sqrt(bd[0]**2 + bd[1]**2 + bd[2]**2)
        if mag < 1e-9:
            mag = 1.0
        self.build_direction = Vec(bd[0]/mag, bd[1]/mag, bd[2]/mag)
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

class CameraState:
    """Where the camera is: position, look-at point, up vector and field of view.

    The setters and ``curr_*`` readers are those ``ti.ui.Camera`` had, so scripts
    that write ``scene.camera.cam.position(x, y, z)`` keep working."""

    def __init__(self, pos=(0.0, 0.0, 5.0), target=(0.0, 0.0, 0.0), up=(0.0, 1.0, 0.0), fov=60.0):
        self.curr_position = as_vec(pos, 3)
        self.curr_lookat = as_vec(target, 3)
        self.curr_up = as_vec(up, 3)
        self.curr_fov = float(fov)

    def position(self, x, y, z):
        self.curr_position = Vec(float(x), float(y), float(z))

    def lookat(self, x, y, z):
        self.curr_lookat = Vec(float(x), float(y), float(z))

    def up(self, x, y, z):
        self.curr_up = Vec(float(x), float(y), float(z))

    def fov(self, fov):
        self.curr_fov = float(fov)


# Key and button names as the window reports them (viewer.InputState; GGUI's names)
_PRESS, _ESCAPE, _CTRL, _SHIFT = "Press", "Escape", "Control", "Shift"
_LMB, _MMB, _RMB = "LMB", "MMB", "RMB"


class Camera:
    """An orbit camera: ``pos`` and ``target``, moved by orbit/pan/zoom, preset views
    (``set_view``) and ``reset_camera``. ``update(window)`` maps a window's mouse and
    keys onto it once per frame (the WGSL window, ``viewer.Window``)."""

    def __init__(self, pos=(0, 0, 5), target=(0, 0, 0)):
        self.cam = CameraState(pos, target)

        self.orbit_mode = False
        self.orbit_speed = 1.0         # auto-orbit's speed, as a multiple of the default
        self._orbit_off = False        # O went down while orbiting: stop when it comes up

        # Save default positions for reset
        self.default_pos = as_vec(pos, 3)
        self.default_target = as_vec(target, 3)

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
        - Auto-orbit: O; hold it and turn the wheel for the speed (viewer.Viewer.render)
        """
        # A jump requested between updates (a preset view, Reset Camera —
        # usually clicked in the controls panel, where nothing else counts as
        # motion) still has to restart RT accumulation this frame.
        self.is_moving = self._jumped
        self._jumped = False

        # 1. Handle "One-Shot" Events (Press)
        for event in window.get_events(_PRESS):
            if self.ui_event_filter is not None and self.ui_event_filter(event):
                continue
            if event.key == _ESCAPE:
                window.running = False
            elif event.key == 'r':
                self.reset_camera()
            elif event.key == 'o':
                if self.orbit_mode:
                    self._orbit_off = True
                else:
                    self.orbit_mode = True
            elif event.key == _LMB and window.is_pressed(_CTRL):
                # Ctrl+click: fire the object-picker callback with the cursor position
                if self.pick_callback is not None:
                    pos = window.get_cursor_pos()
                    if pos is not None and 0 <= pos[0] < 1 and 0 <= pos[1] < 1:
                        self.pick_callback(pos[0], pos[1])
            elif event_callback is not None:
                event_callback(event)

        if self._orbit_off and not window.is_pressed('o'):
            self.orbit_mode = self._orbit_off = False

        curr_mouse_pos = window.get_cursor_pos()
        if curr_mouse_pos is None:
            self.last_mouse_pos = None
            self.is_over_ui = False
            if self.orbit_mode:
                self._orbit(0.001 * self.orbit_speed, 0.0)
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
            self._orbit(0.001 * self.orbit_speed, 0.0)
            self.is_moving = True
        elif not (0 <= curr_mouse_pos[0] < 1 and 0 <= curr_mouse_pos[1] < 1):
            self.last_mouse_pos = None
            return

        # 2. Handle Continuous "Held" Inputs (LMB)
        if self.last_mouse_pos is not None:
            dx = curr_mouse_pos[0] - self.last_mouse_pos[0]
            dy = curr_mouse_pos[1] - self.last_mouse_pos[1]

            is_shift = window.is_pressed(_SHIFT)

            has_delta = dx != 0.0 or dy != 0.0
            if window.is_pressed(_LMB):
                if is_shift:
                    self._pan(dx, dy)
                else:
                    self._orbit(-dx, -dy)
                self.is_moving = has_delta
            elif window.is_pressed(_MMB):
                self._pan(dx, dy)
                self.is_moving = has_delta
            elif window.is_pressed(_RMB):
                self._zoom(-dy * 5.0)
                self.is_moving = has_delta

        # Update last mouse position for next frame
        self.last_mouse_pos = curr_mouse_pos

    ORBIT_SPEEDS = (0.1, 10.0)  # the range the wheel and the panel's slider cover

    def scale_orbit_speed(self, factor):
        """Multiply ``orbit_speed``, within ORBIT_SPEEDS, and orbit (O held with the wheel)."""
        lo, hi = self.ORBIT_SPEEDS
        self.orbit_speed = max(lo, min(hi, self.orbit_speed * factor))
        self.orbit_mode, self._orbit_off = True, False

    def _zoom(self, delta):
        pos, target = self.cam.curr_position, self.cam.curr_lookat

        vec = target - pos
        dist = vec.norm()

        if dist < 0.001:
            dist = 0.001
            vec = Vec(0.0, 0.0, 1.0) * dist

        fwd = vec.normalized()

        step_scale = dist
        if step_scale < 0.2: step_scale = 0.2

        new_pos = pos + fwd * delta * step_scale

        if delta > 0:
            dist_to_target = (target - new_pos).dot(fwd)
            if dist_to_target < 0.5:
                new_target = new_pos + fwd * 0.5
                self.cam.lookat(new_target.x, new_target.y, new_target.z)

        self.cam.position(new_pos.x, new_pos.y, new_pos.z)

    def _pan(self, dx, dy):
        pos, target = self.cam.curr_position, self.cam.curr_lookat

        vec = target - pos
        dist = vec.norm()

        if dist < 0.001:
            fwd = Vec(0.0, 0.0, 1.0)
        else:
            fwd = vec.normalized()

        up_global = Vec(0.0, 1.0, 0.0)
        right = fwd.cross(up_global).normalized()
        up = right.cross(fwd)

        # Scale offset by distance to keep panning speed intuitive
        offset = (right * -dx + up * -dy) * dist

        new_pos = pos + offset
        new_target = target + offset

        self.cam.position(new_pos.x, new_pos.y, new_pos.z)
        self.cam.lookat(new_target.x, new_target.y, new_target.z)

    def _orbit(self, dx, dy):
        pos, target = self.cam.curr_position, self.cam.curr_lookat
        rel_pos = pos - target

        # Spherical coordinates
        radius = rel_pos.norm()
        if radius < 0.001: radius = 0.001

        theta = _math.atan2(rel_pos.z, rel_pos.x) - dx * 5.0
        phi_old = _math.acos(max(-1.0, min(1.0, rel_pos.y / radius)))
        phi = phi_old - dy * 5.0

        # Clamp phi to prevent flipping at the poles. A preset Top/Bottom
        # view (set_view) sits closer to the pole than this clamp; don't yank
        # it out to 0.1 rad on the first drag.
        lo = min(0.1, phi_old)
        hi = max(_math.pi - 0.1, phi_old)
        phi = max(lo, min(hi, phi))

        new_rel_pos = Vec(
            radius * _math.sin(phi) * _math.cos(theta),
            radius * _math.cos(phi),
            radius * _math.sin(phi) * _math.sin(theta)
        )

        new_pos = target + new_rel_pos
        self.cam.position(new_pos.x, new_pos.y, new_pos.z)

    # Preset views: direction from the target to the camera (+Y up, front
    # faces +Z). Top/Bottom sit 0.001 rad off the pole: the renderer builds
    # the camera basis from a fixed world-up of +Y, which is degenerate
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
        d = Vec(self.VIEWS[name]).normalized()
        pos, target = self.cam.curr_position, self.cam.curr_lookat
        dist = max((pos - target).norm(), 0.01)
        new_pos = target + d * dist
        self.orbit_mode = False
        self.cam.position(new_pos.x, new_pos.y, new_pos.z)
        self.cam.lookat(target.x, target.y, target.z)
        self.cam.up(0, 1, 0)
        self._jumped = True

    def current_view(self, tol=0.002):
        """Name of the preset view the camera is at, or None."""
        rel = self.cam.curr_position - self.cam.curr_lookat
        if rel.norm() < 1e-6:
            return None
        rel = rel.normalized()
        for name, v in self.VIEWS.items():
            if (rel - Vec(v).normalized()).norm() < tol:
                return name
        return None

    def reset_camera(self):
        self.cam.position(self.default_pos.x, self.default_pos.y, self.default_pos.z)
        self.cam.lookat(self.default_target.x, self.default_target.y, self.default_target.z)
        self.cam.up(0, 1, 0)
        self.cam.fov(60)
        self._jumped = True

    @property
    def pos(self):
        return self.cam.curr_position

    @pos.setter
    def pos(self, value):
        self.cam.position(*as_vec(value, 3))

    @property
    def target(self):
        return self.cam.curr_lookat

    @target.setter
    def target(self, value):
        self.cam.lookat(*as_vec(value, 3))


_STARTUP_BANNER = r""" ____  __    __  __  ____  ____  ____  _____  ____  __  __
( ___)(  )  (  )(  )(_  _)(  _ \( ___)(  _  )(  _ \(  \/  )
 )__)  )(__  )(__)(  _)(_  )(_) ))__)  )(_)(  )   / )    (
(__)  (____)(______)(____)(____/(__)  (_____)(_)\_)(_/\/\_)"""


def version_banner():
    """One line naming the FluidForm version and the renderer, e.g.
    ``FluidForm 0.4.0 · wgpu 0.19.3``. Printed under _STARTUP_BANNER; the
    loading card shows the FluidForm version. Doesn't open a GPU device."""
    try:
        from importlib.metadata import version
        wgpu = f"wgpu {version('wgpu')}"
    except Exception:                                   # noqa: BLE001 (not installed)
        wgpu = "wgpu not installed"
    return f"FluidForm {__version__} · {wgpu}"


_version_announced = False


def _announce_version():
    """Print version_banner() to the console once per process."""
    global _version_announced
    if not _version_announced:
        _version_announced = True
        log.info(f"[FluidForm] {version_banner()}")


class Scene:
    """A set of objects, with the camera, lights and build volume that show them.

    A scene opens a window (``scene.run()``), renders images headless
    (``Scene(headless=True)``, then ``save_image``) and is what the exporters
    sample. It is drawn by the WGSL path tracer; with no GPU adapter the
    geometry still evaluates and exports on NumPy.

    Args:
        name: Window title.
        res: Window or image size, ``(width, height)``.
        camera: A `Camera`. If omitted, one is placed to see the build volume.
        build_volume: A `BuildVolume`, or None.
        theme: Colours and lighting: ``"Classic"``, ``"Dark"`` or ``"Golden Hour"``.
        lights: Up to three lights that replace the theme's, each a dict with
            ``pos``, ``color`` and optionally ``intensity`` and ``type``
            (``"point"`` or ``"directional"``).
        background_color: An RGB colour that overrides the theme's background.
        use_gradient: Draw the background as a gradient.
        show_controls: Open the controls panel.
        objects: The objects to draw.
        field: A point-cloud field (`PointCloudField`).
        headless: Create no window; for scripts that render images or export.
        rt_enabled: Deprecated and ignored; passing it warns. It will be removed.
        material_selection: Allow Ctrl+click picking and material editing.
        enable_slicing: Enable the slice planes.
        sdf_cache: Render from a baked voxel grid of the scene.
        grid_detail: Refinement factor of the baked grid's detail layer (1 is off).
        cell_lists: Deprecated and ignored; passing it warns. It will be removed.
        verbose: Kept for old scripts; ignored.
        backend: Kept for old scripts: ``"wgsl"`` is the only renderer.
        render_mode: ``"low"`` (opaque, direct light only) or ``"full"``
            (the path-traced look).
    """
    def __init__(self, name="FluidForm", res=(1280, 720), camera=None, build_volume=None, theme="Classic", lights=None, background_color=None, use_gradient=True, show_controls=False, objects=None, field=None, headless=False, rt_enabled=None, material_selection=False, enable_slicing=True, sdf_cache=False, grid_detail=1, cell_lists=None, verbose=False, backend=None, render_mode="low"):
        # render_mode : "low" (the default: the low-resolution look, opaque,
        #               unreflective, direct light only) or "full" (the path-traced
        #               look); see the render_mode property.
        self.render_mode = render_mode
        for _name, _value in (("rt_enabled", rt_enabled), ("cell_lists", cell_lists)):
            if _value is not None:
                import warnings
                warnings.warn(f"Scene({_name}=...) does nothing and will be removed: leave it out.",
                              DeprecationWarning, stacklevel=2)
        # backend : kept for old scripts: the only renderer is "wgsl" (the WGSL path
        #           tracer in a wgpu window, fluidform/viewer.py); "taichi" raises.
        #           A headless scene renders on it too (render(), precompile(),
        #           frame_image()), with no window, wherever wgpu finds an adapter.
        # verbose : kept for old scripts; nothing reads it now (it printed the
        #           Taichi renderer's compile-cost breakdown).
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
        self._feature_mask = None       # uint8 array: 1 thin wall, 2 narrow gap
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
        self.particle_vertices = None   # the enabled point clouds' points, (n, 3) float32
        self.particle_colors = None
        # Fluid simulation controls
        self.fluid_paused = False   # pause/resume physics stepping
        self.fluid_speed  = 1.0    # time-scale multiplier (0.1 = slow-mo, 2.0 = fast)
        
        self.show_controls = show_controls
        self._controls_window = None  # Set by _open_controls_window() after full init
        self._ui_ctx = None           # Shared custom-UI drawing state (controls panel, pick HUD)
        self._pick_hud = None

        # The scene's box: the union of every object's box (_update_bounds),
        # on the CPU; None for an empty scene. The grid bake fits it.
        self.scene_aabb = None
        self._bounds_dirty = True
        self._update_bounds()

        # Whether references (gizmos, reference images) are drawn: 1 shown, 0 hidden
        self.show_references = 1

        # Object Picker — Ctrl+click to identify and highlight a scene object.
        # highlight_obj_id: the Object tab's hover highlight; -1 = no selection.
        # picked_object_id: Python int (index into self.objects), -1 = none.
        # picked_object   : the GeometryObject instance last clicked, or None.
        self.highlight_obj_id = -1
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
        # Call push_undo_state() after each mutating operation.  Keyboard: 'z'/'y'.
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
        self.lights = [SceneLight() for _ in range(self.num_lights)]

        # Default initialization to prevent AttributeError if theme is missing
        self.active_theme_bg = Vec(0.0, 0.0, 0.0)
        self.active_theme_sky = Vec(0.0, 0.0, 0.0)
        self.active_theme_floor = Vec(0.5, 0.5, 0.5)
        self.active_theme_bbox = Vec(0.8, 0.8, 0.8)
        self.active_theme_slice_in = Vec(1.0, 0.5, 0.0)
        self.active_theme_slice_out = Vec(0.0, 0.5, 1.0)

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
        self.skylight_enabled   = 1
        self.skylight_color     = Vec(0.55, 0.62, 0.72)
        self.skylight_intensity = 0.40

        # The light the scene sits in, apart from the backdrop the camera sees
        # (the WGSL renderer; theme key 'light_env'), and the exposure before
        # the tonemap. Plain floats: the viewer re-reads them with the rest.
        self.light_env_scale = 1.0
        self.exposure = 1.0

        # The shadow catcher: with a transparent background (render_image(alpha=True)),
        # an invisible floor at y = shadow_catcher_height (None: the bottom of the scene's
        # box) shows the shadow the scene casts on it, as alpha, scaled by the strength.
        self.shadow_catcher = False
        self.shadow_catcher_height = None
        self.shadow_catcher_strength = 1.0

        self.current_theme = theme
        self.set_theme(theme)
        # Note: set_theme() above already populates all 3 lights from the
        # theme's 'lights' list — do NOT also call set_sun_lighting() here.
        # It used to run unconditionally after set_theme() and silently
        # overwrote every theme's tuned lighting with its own generic
        # sun/sky-fill/ground-bounce defaults, since every theme fully
        # populates 3 lights already. set_sun_lighting() remains available
        # as an explicit opt-in for callers who want that generic preset.

        # Override lights if provided explicitly in init. The scene has
        # num_lights (3) slots: the lights given replace the theme's first
        # ones, and any slots left keep the theme's lights.
        if lights is not None:
            lights = list(lights)
            if len(lights) > self.num_lights:
                _warnings.warn(
                    f"Scene(lights=...): {len(lights)} lights given but a scene has "
                    f"{self.num_lights}; only the first {self.num_lights} are used",
                    stacklevel=2)
            elif len(lights) < self.num_lights:
                log.info(f"[Scene] {len(lights)} light(s) given: the theme's lights fill "
                         f"the other {self.num_lights - len(lights)} slot(s)")
            for i, light in enumerate(lights):
                if i < self.num_lights:
                    self.lights[i].pos = light['pos']
                    self.lights[i].color = light['color']
                    self.lights[i].intensity = light.get('intensity', 1.0)
                    l_type = light.get('type', 'point')
                    self.lights[i].type = 1 if l_type == 'directional' else 0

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
        self.overlays = []              # overlays.LineSet, FieldSlice and FieldVolume objects drawn over the picture
        self.extra_tabs = []            # tabs of the controls panel that a library draws (see `extensions`)
        self.overlay_clock = None       # seconds the lines' pulses have run; None: a window's own clock, 0 in an image
        self.ref_image_offset  = [0.0, 0.0]  # pixels, from the bottom-left margin

        # Overhang overlay: 1 for objects that aren't part of the print (an
        # object's `printed = False`, e.g. a fluid), one per object; set by
        # sync_overhang_mask().
        self.overhang_skip = np.zeros(0, np.int32)


        # --- Ray trace accumulation ---
        self._rt_frame_count = 0   # total samples accumulated (all strides combined)

        # Real-time RT tunables (Apr 2026 perf package).
        # rt_max_bounces : path depth for the still-frame quality pass.  Lowered
        #                  from 8 → 3 because beyond bounce 3 most paths are RR-
        #                  killed anyway and the contribution is dominated by
        #                  noise.  Glass with > 3 surface crossings will lose
        #                  some inner reflections — accept the trade for ~2×
        #                  speedup.  Bounce 0 is the primary hit, so 3 = up to
        #                  2 indirect bounces.
        # rt_motion_max_bounces : depth for the cheap motion preview used
        #                         while the camera is panning / zooming.
        self.rt_max_bounces        = 3
        # rt_denoise : the viewer denoises the path-traced picture as it refines (Open Image
        # Denoise, the ``denoise`` extra): False, True ("high") or "balanced" / "fast".
        self.rt_denoise            = False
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
        # The HDRI as (H, W, 3) float32 linear RGB, row 0 straight up; None until
        # load_hdri(). hdri_enabled stays 0 until then: on with no image, the
        # background would be black.
        self.hdri_image = None
        self.hdri_enabled = 0
        self.hdri_exposure = 1.0
        # Python-side flag so the Controls UI can warn when HDRI is enabled
        # but load_hdri() was never called (issue #50).
        self._hdri_loaded = False

        # --- Phase 15: Temporal Denoiser + MIS groundwork ---
        # Temporal EMA denoiser blends successive tonemapped RT frames so that
        # noisy single-sample orbit previews smooth out over a handful of frames.
        # Alpha = 0 → hard overwrite (classic behaviour); alpha = 1 → no update.

        # MIS / NEE groundwork: flag controls whether future MIS weights are
        # applied to direct-light (NEE) and BSDF-scatter contributions.

        # Background colour (an explicit one overrides the theme's)
        if self.background_color is not None:
            # After set_theme() above, which sets active_theme_bg from the theme.
            self.active_theme_bg = as_vec(self.background_color, 3)

        # --- Slicing Setup ---
        self.num_slices = 6
        self.slice_sdf_density = 10.0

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
            
        # The SDF grid's box (Vecs, float32-rounded) so the cache can be
        # baked over the tight scene box rather than the (often much
        # larger) build volume.  Updated by _update_grid_bounds() before each
        # bake — voxel size shrinks proportionally when geometry occupies only
        # a fraction of the build volume, killing trilinear ripple artifacts on
        # small primitives. grid_bounds() returns the box as arrays.
        # Initial values: full build volume (or ±50 fallback).
        _gmin = Vec(-50.0, -50.0, -50.0)
        _gmax = Vec(50.0, 50.0, 50.0)
        if self.build_volume:
             _gmin = self.build_volume.center_val - self.build_volume.bounds_val
             _gmax = self.build_volume.center_val + self.build_volume.bounds_val
        self._set_grid_box(_gmin, _gmax)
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
        # The grid caches the scene's SDF so the renderer can replace
        # per-step analytic evaluation with a single trilinear sample.
        # `_grid_dirty` tracks staleness; `render()` auto-rebakes lazily.
        self.use_sdf_cache = 0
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

        # SDF voxel grid — dense 256³ (RISC Phase 2/3 operators), held on the
        # CPU (bakes, edits, exports; the WGSL renderer uploads it). See grid_store.py.
        _n = 256
        self.grid_res = (_n, _n, _n)
        self.grid_store = GridStore(self.grid_res)
        self._grid_detail = 1
        self.grid_detail = grid_detail
        self.grid_detail_max_bytes = DETAIL_MAX_BYTES   # most memory a detail layer may take

        # --- Volumetric Field Visualization (the Field tab) ---
        self.show_field_volumetric = 0
        self.field_viz_density = 0.2
        self.enable_field_influence = 1
        self.field_influence_strength = 1.0

        # Slices: off, showing their plane once turned on
        self.slices = [SceneSlice((0.0, 1.0, 0.0, self.default_slice_pos), 0, 1)
                       for _ in range(self.num_slices)]
        self.selected_slice = 0

        # Accumulating boot-sequence log for show_loading() — list of
        # {"message", "detail", "progress"} dicts, newest last.
        self._boot_log = []
        self.sync_objects_to_gpu()

        if self.show_controls and not self.headless:
            self._open_controls_window()

    @property
    def sdf_grid(self):
        """The baked SDF grid as a float32 array of shape ``grid_res`` (read-only;
        edits go through ``grid_store.set``)."""
        return self.grid_store.array

    def _set_grid_box(self, lo, hi):
        """Move the grid's box to [lo, hi] (float32-rounded, as the GPU reads it)."""
        self.grid_bounds_min = _f32vec(lo)
        self.grid_bounds_max = _f32vec(hi)
        self.grid_size = _f32vec(np.asarray([float(x) for x in hi]) - np.asarray([float(x) for x in lo]))

    # ── SDF grid baking ───────────────────────────────────────────────────────

    def grid_objects(self):
        """Indices in ``self.objects`` of the objects a bake puts in the SDF
        grid: the enabled ones that are ``bakeable``. The renderer and
        ``sample_grid(rendered=True)`` evaluate the others beside the grid
        (``analytic_objects``), and grid edits don't act on those."""
        return tuple(i for i, o in enumerate(self.objects)
                     if getattr(o, "enabled", True) and getattr(o, "bakeable", True))

    def bake_sdf_grid(self):
        """(Re)bake the SDF grid from scratch over the current grid bounds:
        the IR of the bakeable objects (``grid_objects``) on NumPy, exact
        (unguarded) distances. Grid edits (offset, shell, smoothen) read
        the grid as distances."""
        gmin = np.asarray(self.grid_bounds_min, np.float64)
        gsize = np.asarray(self.grid_size, np.float64)
        res = tuple(self.grid_res)
        self.grid_store.set(scene_sampling.sample_grid(self, gmin, gsize / (np.array(res) - 1.0), res,
                                                       only=self.grid_objects()))
        if self._grid_detail > 1:
            self.bake_grid_detail()

    def bake_grid_detail(self):
        """Bake the grid's detail layer (``grid_detail``) from the objects, over the grid as just baked."""
        from . import grid_store
        gmin, gmax = self.grid_bounds()
        trees, idx = scene_sampling._trees(self, self.grid_objects())
        # A sampled cell has a corner within a cell diagonal of the surface, so the union is under two
        # diagonals anywhere in it: an object whose box is further than that is not the nearest there.
        reach = 2.0 * float(np.linalg.norm((gmax - gmin) / (np.array(self.grid_res) - 1.0)))
        evaluate = lambda pts: scene_sampling._evaluate_points(self, trees, idx, pts, "auto", False, reach)[0]
        self.grid_store.set_detail(
            grid_store.bake_detail(self.grid_store.array, gmin, gmax, self._grid_detail, evaluate,
                                   max_bytes=self.grid_detail_max_bytes))

    @property
    def grid_detail(self) -> int:
        """How many times finer than the SDF grid the renderer draws the surface (1: the grid alone).

        With the SDF cache on, a march step is one grid sample whatever the scene, but the surface is only
        as sharp as the grid's pitch, and a finer grid costs memory and bake time with the cube of the
        refinement, nearly all of it spent on empty space and solid interiors. ``grid_detail = f`` keeps the
        grid as it is and adds, in the cells the surface passes through, bricks of samples at 1/f of its
        pitch (``grid_store.bake_detail``): the surface is drawn at that pitch, for memory that grows with
        the surface's area. The bricks describe the objects: a grid edit (offset, shell, a boolean) drops
        them, and the next bake from the objects restores them. Setting a new factor rebakes the grid from
        the objects, like any other change to them, so grid edits made before it are lost. A layer that
        would take more than ``grid_detail_max_bytes`` is not kept (a warning says so) and the grid is drawn
        alone: a lattice that fills the grid has surface in nearly every cell. The bake takes the objects'
        fields as distance bounds; where one overstates distance (a strong twist or bend, noise) a surface
        cell can be missed and is then drawn from the grid alone. The factor is not saved in scene files."""
        return self._grid_detail

    @grid_detail.setter
    def grid_detail(self, value) -> None:
        value = int(value)
        if value < 1:
            raise ValueError(f"grid_detail must be >= 1, got {value}")
        if value != self._grid_detail:
            self._grid_detail = value
            self._grid_dirty = True
            self._scene_dirty = True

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

        b_min = Vec(self.scene_aabb[0])
        b_max = Vec(self.scene_aabb[1])

        # Inflate by 2 voxels worth — that's the trilinear lookup's
        # reach, so any sample point inside the scene box has 8 valid grid
        # neighbours to interpolate from.  Anything larger wastes resolution.
        extent = b_max - b_min
        max_extent = max(float(extent.x), float(extent.y), float(extent.z), 1e-3)
        inflate = max_extent * (2.0 / 256.0) + float(pad)
        inflate_v = Vec(inflate, inflate, inflate)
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
        lo_bv = self._grid_bv_min - room
        hi_bv = self._grid_bv_max + room
        self._set_grid_box(np.maximum(b_min, lo_bv), np.minimum(b_max, hi_bv))

    def _ensure_grid_clean(self, pad=0.0):
        """Rebake the SDF grid if stale. Called at the start of render().

        Phase 6: use_sdf_cache is set to 1 whenever the scene contains bakeable
        objects (see sync_objects_to_gpu), so this guard is equivalent to
        "scene has bakeable objects".  Pure analytic scenes skip the bake.
        Grid is rebaked whenever _grid_dirty is set and use_sdf_cache is enabled.
        `pad`: room past the objects' box for a grid edit (see _require_grid).
        """
        if self._grid_dirty and self.use_sdf_cache:
            self._update_grid_bounds(pad)  # tighten grid to the scene box before bake
            self.bake_sdf_grid()
            self._grid_dirty = False
            self._grid_edits = []
            self._grid_pad = float(pad)

    @property
    def sdf_cache(self) -> bool:
        """Whether the renderer samples the baked 256³ SDF grid instead of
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
        if value == self._sdf_cache_pref and bool(self.use_sdf_cache) == value:
            return
        self._sdf_cache_pref = value
        self.use_sdf_cache = 1 if value else 0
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
        if not self.use_sdf_cache:
            self.use_sdf_cache = 1
            self._grid_dirty = True
        self._sdf_cache_pref = True
        if not self._grid_edits and grow > self._grid_pad:
            self._grid_dirty = True    # refit with room for the growth
        if self._grid_dirty:           # (a rebake drops any edits anyway)
            self._ensure_grid_clean(pad=grow)
        if edit is not None and not self._grid_edits:
            left = [o for i, o in enumerate(self.objects) if i in self.analytic_objects()
                    and getattr(o, "enabled", True) and not isinstance(o, References)]
            if left:
                log.warning(f"[Scene.{edit}] WARNING: grid edits act on the baked objects only. "
                            f"{len(left)} object(s) are not baked (a mesh or scan, a point cloud or fluid, a "
                            f"lattice finer than the grid resolves) and stay as they are: "
                            f"{', '.join(dict.fromkeys(type(o).__name__ for o in left))}.")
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
            gmin = self.grid_bounds_min
            gmax = self.grid_bounds_max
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
        # The renderer's record of the grid follows on the next frame: the edit dropped any detail layer, and
        # a growing edit refitted the grid's box before it (_require_grid).
        self._scene_dirty = True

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
            self._grid_resample(new_lo, new_hi)
        else:
            self._set_grid_box(new_lo, new_hi)
            self.bake_sdf_grid()

    def _grid_resample(self, lo, hi):
        """Move the grid to the box [lo, hi], resampling what it holds."""
        lo = np.asarray([float(x) for x in lo], np.float64)
        hi = np.asarray([float(x) for x in hi], np.float64)
        old_lo, old_hi = self._grid_box()
        self._grid_edit(lambda g: grid_ops.resample(g, old_lo, old_hi, lo, hi))
        self._set_grid_box(lo, hi)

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
    # Return plain Python values so they're easy to use in scripts and tools.

    def ray_cast(self, origin, direction, max_dist: float = 5000.0):
        """Cast a ray into the scene and return a dict (hit, point, normal, obj_id, depth).

        Parameters
        ----------
        origin    : 3-tuple or array — ray origin in world space.
        direction : 3-tuple or array — ray direction (will be normalised).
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
        self.sync_objects_to_gpu(_keep_grid_edits=True)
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

        Measured on the objects: grid edits (offset, shell...) are not included.

        Parameters
        ----------
        point : 3-tuple or array — query position in world space.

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
        point : 3-tuple or array — position in world space (ideally on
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
        """True when some object is not bakeable (fluids, references,
        fine-period TPMS, meshes): the renderer then evaluates those objects
        beside the grid sample."""
        return bool(self.analytic_objects())

    @property
    def has_analytic_layer(self) -> int:
        """1 when the renderer evaluates objects beside the grid
        (``has_analytic_objects``), else 0."""
        return 1 if self.has_analytic_objects else 0

    def analytic_objects(self):
        """Indices in ``self.objects`` of the objects the SDF grid never
        holds: the ones that aren't ``bakeable``."""
        return tuple(i for i, o in enumerate(self.objects) if not getattr(o, "bakeable", True))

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

    def sync_objects_to_gpu(self, _keep_grid_edits=False):
        """Mark the objects changed: the scene box, the SDF grid and the
        renderer's accumulation are rebuilt from the objects' IR lazily.

        A rebake of the grid discards its edits (offset, shell...).
        ``_keep_grid_edits`` is for the renderer's own sync before a first
        frame or an image, where nothing changed the objects: a grid that
        holds edits is then left as it is."""
        self._bounds_dirty = True
        if not (_keep_grid_edits and self._grid_edits):
            self._grid_dirty = True
        # Phase 8: signal render() to restart RT accumulation gracefully.
        self._scene_dirty = True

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
        self.use_sdf_cache = 1 if self._sdf_cache_pref else 0
        self.sync_overhang_mask()

        # Rebuild the concatenated particle buffer (filtering out disabled
        # clouds) every sync so toggling one live actually hides its points.
        self._prepare_point_clouds()

    def sync_overhang_mask(self):
        """Record which objects the overhang overlay checks: the printed
        ones (an object's `printed` attribute, true by default), as
        ``overhang_skip`` (1 = skipped). Call after changing one;
        sync_objects_to_gpu() calls it too."""
        self.overhang_skip = np.array([0 if getattr(obj, "printed", True) else 1 for obj in self.objects],
                                      dtype=np.int32)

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
        """``particle_vertices``/``particle_colors``: the enabled point clouds'
        active points and colours, concatenated ((n, 3) float32), or None."""
        pts, cols = [], []
        for pc in self.point_clouds:
            if not getattr(pc, 'enabled', True):
                continue
            points, colors, count = pc.get_active_particles()
            if points is None or not count:
                continue
            as_np = lambda a: np.asarray(a.to_numpy() if hasattr(a, "to_numpy") else a, np.float32)
            pts.append(as_np(points).reshape(-1, 3)[:count])
            cols.append(as_np(colors).reshape(-1, 3)[:count])
        if pts:
            self.particle_vertices = np.concatenate(pts)
            self.particle_colors = np.concatenate(cols)
        else:
            self.particle_vertices = None
            self.particle_colors = None

    # ── Phase 12: Fluid Particle → SDF Export ────────────────────────────────

    @_renamed_argument("filename", "path")
    def freeze_fluid(self, fluid_system, path=None, resolution=128, bounds=None):
        """Freeze a FluidSystem's current particle state into a static STL mesh.

        Evaluates the fluid's IR over a dense voxel grid, extracts the
        isosurface at level 0 via marching cubes, and optionally writes an STL.

        Parameters
        ----------
        fluid_system : FluidSystem
            The fluid object whose current particle positions will be frozen.
            The spatial hash must have been built at least once (i.e. the
            simulation must have started).  Call ``fluid_system.grid.build(...)``
            beforehand if needed.
        path : str or None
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
        if path:
            mesh.export(path)
            log.info(f"[freeze_fluid] Exported {n_tris:,} triangles → {path}")
        else:
            log.info(f"[freeze_fluid] Mesh ready ({n_tris:,} triangles). "
                  "Pass path= to write STL.")

        return mesh

    # ── Phase 13: STEP / BREP Export ─────────────────────────────────────────

    def export_step(self, path: str, resolution: int = 128,
                    analytic: bool | str | None = None, record=False,
                    tolerance: float | None = None, voxel: float | None = None, domain=None,
                    method: str = "marching_cubes") -> bool:
        """Export the scene to a STEP (.step / .stp) file.

        Two export strategies are available:

        **Analytic path** (``analytic=True`` or auto-detected)
          Writes exact B-Rep geometry (centre and orientation applied) for
          scenes composed entirely of unmodified primitives: ``Box``,
          ``Sphere``, ``Cylinder``, ``Cone`` (a frustum), ``Torus``, ``Pipe``
          and ``Capsule``.  No external dependencies required.
          CSG-combined/deformed objects and unsupported primitive types are
          skipped and named in a ``[StepWriter] SKIPPED`` line.

        **Mixed** (``analytic="mixed"``)
          Exact solids for the objects the analytic path can write, and the
          rest (a lattice, a CSG body) meshed and written as tessellated
          solids in the same file: a lattice part's envelope opens in CAD as
          editable faces, the lattice beside it as a faceted body. They are
          separate, overlapping bodies; union them in CAD for one. With grid
          edits pending it falls back to the tessellated path.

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
        analytic   : bool, "mixed" or None — force analytic (True), tessellated
                     (False), exact where possible and tessellated for the rest
                     ("mixed"), or auto-detect (None).
        tolerance  : float — simplify the tessellated mesh to this many mm off
                     the sampled surface (``MarchingCubes.export_sdf_to_stl``):
                     far fewer faces for CAD to read.
        voxel      : float — sample spacing in mm for the tessellated mesh,
                     instead of ``resolution``.
        domain     : SampledDomain — a grid of this scene and the samples
                     already taken on it, for the tessellated path: given the
                     domain an STL or 3MF export used, the scene isn't sampled
                     again. ``resolution`` and ``voxel`` are then the domain's.
                     The mixed path samples for itself (it meshes only the
                     objects it can't write exactly).
        method     : str   — "marching_cubes", or "dual_contouring"
                     (experimental) to keep the tessellated mesh's sharp edges.
        record     : bool or str — also write a build record
                     (``fluidform.build_record``): True for
                     ``<path>.build.json``, or a path.

        Returns
        -------
        bool — True only if a STEP file with at least one solid was written.
        """
        if domain is not None:
            resolution, voxel = domain.resolution, domain.voxel
        ok = self._export_step(path, resolution, analytic, tolerance, voxel, domain, method)
        if ok and record:
            import os
            from .build_record import record_export
            from .marching_cubes import _mesh_settings
            record_export(self, [path], dict({"kind": "step", "file": os.path.basename(path),
                                              "resolution": int(resolution), "analytic": analytic},
                                             **_mesh_settings(tolerance, voxel, method)), record)
        return ok

    @contextlib.contextmanager
    def _switched_off(self, objects):
        """Within this block the given (enabled) objects are disabled."""
        objects = [o for o in objects if getattr(o, "enabled", True)]
        for o in objects:
            o.enabled = False
        if objects:
            self.sync_objects_to_gpu()
        try:
            yield
        finally:
            for o in objects:
                o.enabled = True
            if objects:
                self.sync_objects_to_gpu()

    def _export_step(self, path: str, resolution: int, analytic, tolerance=None, voxel=None, domain=None,
                     method="marching_cubes") -> bool:
        from .marching_cubes import _check_method
        from .step_writer import write_scene_step, step_unsupported_reason
        _check_method(method)

        # Class name alone isn't enough: a Box with a subtraction() is still
        # a Box, but the analytic writer can only emit the bare primitive.
        all_supported = all(
            step_unsupported_reason(obj) is None
            for obj in self.objects if getattr(obj, "enabled", True)
        )

        if analytic == "mixed":
            if self._grid_edits:
                log.warning("[export_step] grid edits are pending, so the part can't be split into "
                            "exact and tessellated solids: writing it tessellated.")
                analytic = False
            else:
                return self._export_step_mixed(path, resolution, tolerance, voxel, method)
        elif isinstance(analytic, str):
            raise ValueError(f"analytic must be True, False, None or 'mixed', not {analytic!r}")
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
        mesh = MarchingCubes.mesh_scene(self, resolution, domain.printed_only if domain is not None else False,
                                        tolerance=tolerance, voxel=voxel, domain=domain, method=method)
        if mesh is None:
            log.warning("[export_step] MarchingCubes produced no mesh — nothing written.")
            return False
        ok = write_mesh_step(mesh, path, name=self.name or "Scene")
        if not ok:
            log.warning("[export_step] The mesh has no closed bodies — nothing written.")
        return ok

    def _export_step_mixed(self, path, resolution, tolerance, voxel, method) -> bool:
        from .marching_cubes import MarchingCubes
        from .step_writer import step_unsupported_reason, write_mixed_step
        live = [o for o in self.objects if getattr(o, "enabled", True)]
        exact = [o for o in live if step_unsupported_reason(o) is None]
        rest = [o for o in live if step_unsupported_reason(o) is not None]
        mesh = None
        if rest:
            with self._switched_off(exact):
                mesh = MarchingCubes.mesh_scene(self, resolution, tolerance=tolerance, voxel=voxel, method=method)
        ok = write_mixed_step(exact, mesh, path, name=self.name or "Scene")
        if not ok:
            log.warning("[export_step] Nothing to write.")
        return ok

    # -------------------------------------------------------------------------
    # Phase 14: Image-Based Lighting (HDRI)
    # -------------------------------------------------------------------------

    def load_hdri(self, path: str) -> None:
        """Load an equirectangular HDRI/LDR image and upload it to the GPU.

        Supports any format readable by imageio (including .hdr, .exr) or PIL
        (.jpg, .png, .tiff, …).  The image is resampled to the fixed internal
        resolution (1024 × 512) and stored in ``hdri_image``.  After the call,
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
            import imageio.v2 as imageio          # the v2 call: plain `imageio.imread` is deprecated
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

        self.hdri_image = img            # (H, W, 3), as the WGSL renderer takes it (ir.from_scene)
        self._view_dirty = True
        self.hdri_enabled = 1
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
            import imageio.v2 as imageio          # the v2 call: plain `imageio.imread` is deprecated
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
        self.hdri_enabled = 0
        self.hdri_exposure = 1.0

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
        self._view_dirty = True
        if color is not None:
            self.skylight_color = as_vec(color, 3)
        if intensity is not None:
            self.skylight_intensity = float(max(intensity, 0.0))
        if enabled is not None:
            self.skylight_enabled = 1 if enabled else 0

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

    def set_studio_environment(self, preset="product", rotation=0.0, exposure=1.0, **kw):
        """Light the scene with a procedural photographic studio (``fluidform.studio``):
        softboxes over a dim gradient, installed as the HDRI (``hdri_image``) with no file.
        ``preset`` is "product", "dramatic" or "soft"; ``rotation`` turns the studio about
        +y in degrees; ``exposure`` scales it (``hdri_exposure``). ``softboxes``,
        ``ceiling``, ``horizon`` and ``floor`` are passed to
        :func:`fluidform.studio.studio_environment`. ``clear_hdri()`` removes it.

        The path tracer reads the environment where a bounced ray escapes only while the
        skylight is on, so this turns the skylight on with no light of its own (intensity
        0): the studio is the fill. ``set_skylight`` can add a flat fill on top."""
        from .studio import studio_environment
        self.skylight_enabled = 1
        self.skylight_intensity = 0.0
        self.hdri_image = studio_environment(preset, rotation=rotation,
                                             size=(self._HDRI_W, self._HDRI_H), **kw)
        self.hdri_exposure = float(exposure)
        self.hdri_enabled = 1
        self._hdri_loaded = True
        self._view_dirty = True

    def _shadow_catcher_height(self) -> float:
        """Where the shadow catcher's floor is: ``shadow_catcher_height``, or the bottom
        of the scene's box (0 for an empty scene)."""
        if self.shadow_catcher_height is not None:
            return float(self.shadow_catcher_height)
        self._update_bounds()
        return 0.0 if self.scene_aabb is None else float(self.scene_aabb[0][1])

    def set_exposure(self, exposure):
        """Multiplier on the radiance before the tonemap (WGSL renderer); 1.0 is neutral."""
        self.exposure = float(max(exposure, 0.0))
        self._view_dirty = True

    def _compute_fluid_aabb(self, obj):
        """FluidSystem particle box, inflated by the metaball smooth-union
        reach; a placeholder box with no particles."""
        n = int(obj.count)
        inflate = float(obj.radius) + FLUID_K   # radius + the smooth-union width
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
                # local-frame (Polyhedron, RevolutionSolid, evolving sections,
                # the fractal manifold): the box's 8 corners placed by
                # center/orientation -- the exact box unrotated. (It was a
                # circumscribing sphere's cube whatever the rotation, up to
                # 5x the volume: #177.)
                wmin, wmax = _world_aabb_from_local(center, getattr(obj, 'orientation', None),
                                                    gmin_np, gmax_np)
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
            self.active_theme_bg = as_vec(t['bg_color'], 3)
            # sky_color is the zenith tone for the horizon->zenith background
            # gradient in get_background(); falls back to bg_color for themes
            # that don't define one so the gradient degenerates to a flat fill.
            self.active_theme_sky = as_vec(t.get('sky_color', t['bg_color']), 3)
            self.active_theme_floor = as_vec(t['floor_color'], 3)
            self.active_theme_bbox = as_vec(t['bbox_color'], 3)
            self.active_theme_slice_in = as_vec(t['slice_in'], 3)
            self.active_theme_slice_out = as_vec(t['slice_out'], 3)

            # Skylight: theme-owned so it complements bg_color instead of
            # fighting it. Falls back to the constructor's cool-grey default
            # for themes that don't define one, and set_skylight() can still
            # override afterwards for scene-specific tuning.
            if 'skylight_color' in t:
                self.skylight_color = as_vec(t['skylight_color'], 3)
            if 'skylight_intensity' in t:
                self.skylight_intensity = float(t['skylight_intensity'])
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
        self.lights[0].pos = as_vec(direction, 3).normalized()
        self.lights[0].color = color
        self.lights[0].intensity = intensity
        self.lights[0].type = 1 # Directional
        
        # Light 1: Sky Fill (Cool Blue)
        self.lights[1].pos = (0.0, 100.0, 0.0)
        self.lights[1].color = (0.2, 0.5, 0.9)
        self.lights[1].intensity = 1.2
        self.lights[1].type = 0 # Point
        
        # Light 2: Ground Bounce (Warm Earth)
        self.lights[2].pos = (0.0, -50.0, 0.0)
        self.lights[2].color = (0.7, 0.5, 0.3)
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
        # Every call site starts a new boot sequence at progress=None or 0.0
        # and ends it at 1.0 (viewer.Viewer.precompile's two calls), so a
        # fresh/near-zero progress value is our cue to start accumulating a
        # new log rather than appending to the old one.
        if progress is None or progress <= 0.0:
            self._boot_log = []
        self._boot_log.append({"message": message, "detail": detail, "progress": progress})

        # Drawn on the CPU (controls/loading.py): this screen is up while
        # shaders compile, so it must not need a shader of its own.
        from .controls import loading
        ctx = self._ui_context()
        self._loading_frame = loading.render(self.res, ctx.fonts, self._boot_log, elapsed, ctx.scale)
        if self._viewer is not None:
            self._viewer.show_frame(self._loading_frame)

    RENDER_MODES = ("full", "low")

    @property
    def render_mode(self) -> str:
        """How the path tracer shades the scene: ``"low"`` (the default) or ``"full"``.

        ``"low"`` is the low-resolution look, a cheap preview: every surface is drawn
        opaque, non-metallic and without clearcoat (no glass, refraction or reflections),
        and each path stops at its first hit, so a pixel is direct light (with shadows)
        plus ambient. The image settles in a few samples. Materials are not changed:
        set ``"full"`` for glass, reflections and bounced light. A reference image keeps its opacity.
        """
        return self._render_mode

    @render_mode.setter
    def render_mode(self, mode):
        mode = str(mode).lower()
        if mode not in self.RENDER_MODES:
            raise ValueError(f"render_mode must be one of {self.RENDER_MODES}, not {mode!r}")
        self._render_mode = mode

    def precompile(self):
        """Compile the WGSL renderer's shaders now (behind the loading screen
        in a window) rather than on the first frame. Does nothing once compiled,
        or where there is no wgpu adapter (nothing to compile: geometry, export and
        the checks run on NumPy there).
        """
        from .ir import wgsl_run
        if not wgsl_run.available():
            return None
        if self._wgsl_view() is not None:
            return self._viewer.precompile()

    def start(self):
        """Run the standard interactive render loop until the window closes.

        Equivalent to:

            while scene.window.running:
                scene.camera.update(scene.window, scene.handle_input)
                scene.render()
                scene.show()

        The shaders compile on the first frame; call ``precompile()`` first
        to pay that cost before the window loop starts.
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

    def render_image(self, samples=64, res=None, camera=None, bounces=None, seed=0, backend=None,
                     denoise=False, alpha=False):
        """Path-trace the scene to an image: float32 (H, W, 3) in [0, 1], top row first.
        ``alpha`` renders the background transparent and returns (H, W, 4) with straight
        alpha: 1 on the scene, 0 where the camera sees past it, and, with
        ``shadow_catcher`` on, the shadow the scene casts on the floor. Glass is opaque in
        alpha and shows the environment (an HDRI or ``set_studio_environment``) through
        itself.

        Works on a headless Scene (no window needed). ``camera`` is a ``Camera`` or
        ``(pos, target)`` (default: the scene's camera); ``res`` (W, H) defaults to the
        scene's; ``bounces`` to ``rt_max_bounces``. ``render_mode`` applies (``"low"``
        needs only a few samples). The WGSL path tracer renders it,
        repeatable for a ``seed``; it raises where wgpu has no adapter or the scene has a
        part it can't draw (``viewer.unsupported``). ``backend`` is kept for old scripts
        ("wgsl" only; "taichi" raises).

        ``denoise`` runs Intel Open Image Denoise over the result, guided by each pixel's
        albedo and normal (``fluidform.denoise``; ``pip install fluidform[denoise]``): True
        for its "high" quality, or "balanced" / "fast". A few dozen samples then give a clean
        picture; it raises ``ImportError`` without the package.
        """
        from . import viewer
        from .ir import wgsl_run
        quality = ("high" if denoise is True else denoise) if denoise else None
        if quality is not None:
            from . import denoise as dn
            if quality not in dn.QUALITIES:
                raise ValueError(f"denoise must be True, False or one of {dn.QUALITIES}")
            dn._oidn()                  # fail before rendering, not after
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
        self.sync_objects_to_gpu(_keep_grid_edits=True)
        ws, mats, lights, env = wgsl_inputs(self)
        img = ws.path_trace(pos, target, mats, lights, env, res, samples=int(samples),
                            max_bounces=bounces, seed=int(seed), low=self.render_mode == "low",
                            denoise=quality, alpha=bool(alpha))
        img = np.ascontiguousarray(np.asarray(img, np.float32).transpose(1, 0, 2)[::-1])
        return self._with_overlays(img, ws, pos, target)

    def _glass_parts(self):
        """For each object, whether overlays behind it show at full strength."""
        return tuple(float(getattr(getattr(o, "material", None), "alpha", 1.0)) < 0.99 for o in self.objects)

    def _with_overlays(self, img, ws, pos, target):
        """An image (H, W, 3 or 4) of ``ws`` seen from ``pos``, with ``overlays`` over it."""
        if not self.overlays:
            return img
        from .overlays import OverlayLayer
        res = (img.shape[1], img.shape[0])
        layer = OverlayLayer(ws.device)
        layer.draw(self.overlays, ws, pos, target, res, res, self.overlay_clock or 0.0, self._glass_parts())
        over = layer.image()
        a = over[..., 3:]
        if img.shape[2] == 3:
            return over[..., :3] + img * (1 - a)
        alpha = a + img[..., 3:] * (1 - a)                      # straight alpha in and out
        col = (over[..., :3] + img[..., :3] * img[..., 3:] * (1 - a)) / np.maximum(alpha, 1e-6)
        return np.concatenate([col, alpha], axis=2)

    def save_image(self, path, quality=None, **kw):
        """``render_image(**kw)`` saved as an 8-bit image (PNG, JPEG, WebP, ... by extension).
        With ``alpha=True`` the file keeps the transparent background: PNG and WebP hold it;
        JPEG can't, so it raises ``ValueError``. ``quality`` (1 to 100) is passed to Pillow
        for lossy formats (JPEG, WebP; WebP keeps the alpha exact). Returns the float image."""
        from PIL import Image
        ext = os.path.splitext(str(path))[1].lower()
        if kw.get("alpha") and ext in (".jpg", ".jpeg"):
            raise ValueError("JPEG has no alpha channel: save a transparent render as .png or .webp")
        img = self.render_image(**kw)
        pixels = (np.clip(img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        opts = {} if quality is None else {"quality": int(quality)}
        if ext == ".webp" and img.shape[-1] == 4:
            opts["exact"] = True             # keep the colour under transparent pixels as rendered
        Image.fromarray(pixels, "RGBA" if img.shape[-1] == 4 else "RGB").save(path, **opts)
        return img

    # ── Printability / Overhang ───────────────────────────────────────────────

    @property
    def has_grid_edits(self) -> bool:
        """True while sdf_grid holds edits (shell, offset, booleans,
        filters) that the objects don't: exports then read the grid."""
        return bool(self._grid_edits)

    def grid_bounds(self):
        """The baked grid's world-space box, as two numpy arrays (copies:
        callers pad them in place, which mustn't move the scene's box)."""
        return (np.array(self.grid_bounds_min, np.float64),
                np.array(self.grid_bounds_max, np.float64))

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
        self._feature_mask = mask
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
        img = np.ascontiguousarray(np.asarray(img, np.float32).transpose(1, 0, 2)[::-1])
        seen = self._viewer.session._cam if self._viewer is not None and self._viewer.session is not None else None
        return img if seen is None else self._with_overlays(img, self._viewer.sync.ws, *seen)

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
            by ``window.get_cursor_pos()``.  The y-axis increases upward.

        Returns
        -------
        GeometryObject or None
            The scene object under the cursor, or None if the background was hit.

        Side effects
        ------------
        • Sets ``self.picked_object_id`` (int) and ``self.picked_object``.
        • Sets ``self.highlight_obj_id`` for the highlight.
        • Prints a one-line summary to the console.

        """
        px = int(norm_x * self.res[0])
        py = int(norm_y * self.res[1])
        px = max(0, min(px, self.res[0] - 1))
        py = max(0, min(py, self.res[1] - 1))

        obj_id = self._wgsl_view().pick(px, py)
        self.picked_object_id       = obj_id
        self.highlight_obj_id = obj_id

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
        self.highlight_obj_id = -1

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
            snapshot.append({
                "class":    cls,
                "attrs":    attrs,
                "material": _extract_material(obj.material),
                # The composed SDF as it is now: every operator (CSG and
                # deformations, operands captured at composition), not just
                # the last CSG, so undo can't strip earlier operators.
                "ir": (tuple(obj._ir_ops), tuple(obj._ir_calls), vars(obj).get("SDF"),
                       obj.csg_type, obj.csg_other, obj.csg_k),
                "finish": None if getattr(obj, "finish", None) is None else copy.copy(obj.finish),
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
            if "finish" in snap:
                obj.finish = None if snap["finish"] is None else copy.copy(snap["finish"])
            for attr, val in snap["attrs"].items():
                if not hasattr(obj, attr):
                    continue
                current = getattr(obj, attr)
                if hasattr(current, '__len__'):
                    setattr(obj, attr, type(current)(val))
                else:
                    setattr(obj, attr, val)
            # Restore the composed SDF exactly as snapshotted (the operator
            # tuples are immutable, and their operands were captured when
            # composed, so sharing them is safe).
            obj._ir_reset()
            ops, calls, native, obj.csg_type, obj.csg_other, obj.csg_k = snap["ir"]
            obj._ir_ops, obj._ir_calls = ops, calls
            if native is not None:
                obj.SDF = native
        self.sync_objects_to_gpu()
        self._scene_dirty = True          # the window restarts its accumulation
        self._rt_frame_count = 0
        self._accum_count    = 0

    def push_undo_state(self) -> None:
        """Snapshot the current scene and push it onto the undo stack.

        Call this **after** each change you want to be able to step back from
        (moving an object, changing a material, adding or removing geometry).
        The constructor pushes the initial state, so ``undo()`` returns to the
        snapshot before the latest one and ``redo()`` steps forward again.
        Nothing is recorded automatically: edits with no push in between are
        undone together.

        Example
        -------
        ::

            my_sphere.center = (1.0, 0.0, 0.0)
            scene.sync_objects_to_gpu()
            scene.push_undo_state()
            # later:
            scene.undo()   # restores the sphere to its original position
            scene.redo()   # moves it back to (1, 0, 0)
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
            self.show_references = 1 - int(self.show_references)
        elif event.key == 'x':
            # Clear the object selection / highlight
            self.clear_pick()
        elif event.key == 'z':
            self.undo()
        elif event.key == 'y':
            self.redo()
