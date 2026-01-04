import taichi as ti
import numpy as np
from GeometryObject import Material
from References import References
from Assets.Themes import themes
from PointCloud import PointCloud

ti.init(arch=ti.gpu, offline_cache=True)

@ti.data_oriented
class BuildVolume:
    def __init__(self, center, size, shape='box'):
        self.center_val = ti.Vector(center)
        self.size_val = ti.Vector(size)
        self.bounds_val = self.size_val * 0.5
        self.shape_id = 1 if shape == 'cylinder' else 0
        self.line_thickness = 0.25
        self.bbox_alpha = 0.1
        self.floor_alpha = 0.8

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
        self.is_moving = False

    def update(self, window, event_callback=None):
        """
        Custom input mapping:
        - Zoom: Mouse Wheel or RMB
        - Orbit: LMB
        - Pan: MMB or Shift + LMB
        """
        self.is_moving = False
        
        # 1. Handle "One-Shot" Events (Press)
        for event in window.get_events(ti.ui.PRESS):
            if event.key == ti.ui.ESCAPE:
                window.running = False
            elif event.key == 'r':
                self.reset_camera()
            elif event.key == 'o':
                self.orbit_mode = not self.orbit_mode
            elif event_callback is not None:
                event_callback(event)

        curr_mouse_pos = window.get_cursor_pos()
        if curr_mouse_pos is None:
            self.last_mouse_pos = None
            if self.orbit_mode:
                self._orbit(0.001, 0.0)
            return
            
        # Check if mouse is over UI (prevent camera movement)
        if self.mouse_over_ui_callback is not None and self.mouse_over_ui_callback(curr_mouse_pos):
            self.last_mouse_pos = None
            return
        
        # Check if the mouse is within the window bounds
        if self.orbit_mode:
            # Automatic Orbiting Mode
            self._orbit(0.001, 0.0)  # Constant slow orbit
        elif not (0 <= curr_mouse_pos[0] < 1 and 0 <= curr_mouse_pos[1] < 1):
            self.last_mouse_pos = None
            return
            
        # 2. Handle Continuous "Held" Inputs (LMB)
        if self.last_mouse_pos is not None:
            dx = curr_mouse_pos[0] - self.last_mouse_pos[0]
            dy = curr_mouse_pos[1] - self.last_mouse_pos[1]
            
            is_shift = window.is_pressed(ti.ui.SHIFT)
            is_ctrl = window.is_pressed(ti.ui.CTRL)
            
            if window.is_pressed(ti.ui.LMB):
                if is_shift:
                    self._pan(dx, dy)
                else:
                    self._orbit(-dx, -dy)
                self.is_moving = True
            elif window.is_pressed(ti.ui.MMB):
                self._pan(dx, dy)
                self.is_moving = True
            elif window.is_pressed(ti.ui.RMB):
                self._zoom(-dy * 5.0)
                self.is_moving = True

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
        phi = max(0.1, min(ti.math.pi - 0.1, phi))
        
        # 4. Reconstruct Cartesian position
        new_rel_pos = ti.math.vec3(
            radius * ti.math.sin(phi) * ti.math.cos(theta),
            radius * ti.math.cos(phi),
            radius * ti.math.sin(phi) * ti.math.sin(theta)
        )
        
        new_pos = target + new_rel_pos
        
        # 5. Update the GGUI camera
        self.cam.position(new_pos.x, new_pos.y, new_pos.z)

    def reset_camera(self):
        self.cam.position(self.default_pos.x, self.default_pos.y, self.default_pos.z)
        self.cam.lookat(self.default_target.x, self.default_target.y, self.default_target.z)
        self.cam.up(0, 1, 0)
        self.cam.fov(60)

    @property
    def pos(self): return self.cam.curr_position
    
    @property
    def target(self): return self.cam.curr_lookat

@ti.data_oriented
class Scene:
    def __init__(self, name="Implicit Engine", res=(1280, 720), camera=None, build_volume=None, theme="Light", lights=None, background_color=None, use_gradient=False, show_controls=False, objects=None):
        
        self.res = res
        self.name = name
        self.build_volume = build_volume
        self.show_bbox = True
        self.show_floor = True
        self.show_overlap = False
        self.oob_mode = 1 # 0: Clip, 1: Red, 2: On
        self.background_color = background_color
        self.use_gradient = use_gradient
        self.objects = objects if objects else []
        
        self.window = ti.ui.Window(name, res=res, fps_limit=60)
        self.canvas = self.window.get_canvas()
        self.gui_scene = self.window.get_scene()

        self.point_clouds = [obj for obj in self.objects if isinstance(obj, PointCloud)]
        self.particle_vertices = None
        self.particle_colors = None
        self._prepare_point_clouds()
        
        self.show_controls = show_controls
        
        # BVH construction moved into Scene
        self.nodes = []
        self._build_bvh()
        
        # Identify reference objects for toggling
        num_objs = len(self.objects)
        self.obj_is_ref = ti.field(dtype=ti.i32, shape=num_objs if num_objs > 0 else 1)
        if num_objs > 0:
            for i, obj in enumerate(self.objects):
                self.obj_is_ref[i] = 1 if isinstance(obj, References) else 0
        
        self.show_references = ti.field(dtype=ti.i32, shape=())
        self.show_references[None] = 1 # Default to shown
        
        self.quality = ti.field(dtype=ti.i32, shape=())
        self.quality[None] = 2 # Default to High
        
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
            
        # Bind the UI check callback
        self.camera.mouse_over_ui_callback = self.is_mouse_over_ui
            
        # --- Themes Setup ---
        self.themes = themes
        
        # --- Lighting Setup ---
        self.num_lights = 3
        self.light_pos_field = ti.Vector.field(3, dtype=ti.f32, shape=self.num_lights)
        self.light_color_field = ti.Vector.field(3, dtype=ti.f32, shape=self.num_lights)
        self.light_intensity_field = ti.field(dtype=ti.f32, shape=self.num_lights)
        self.light_type_field = ti.field(dtype=ti.i32, shape=self.num_lights) # 0: Point, 1: Directional
        
        # Default initialization to prevent AttributeError if theme is missing
        self.active_theme_bg = ti.Vector([0.0, 0.0, 0.0])
        self.active_theme_floor = ti.Vector([0.5, 0.5, 0.5])
        self.active_theme_bbox = ti.Vector([0.8, 0.8, 0.8])
        self.active_theme_slice_in = ti.Vector([1.0, 0.5, 0.0])
        self.active_theme_slice_out = ti.Vector([0.0, 0.5, 1.0])

        self.current_theme = theme
        self.set_theme(theme)
        
        # Set default sun lighting
        self.set_sun_lighting()
        
        # Override lights if provided explicitly in init
        if lights is not None:
            for i, light in enumerate(lights):
                if i < self.num_lights:
                    self.light_pos_field[i] = light['pos']
                    self.light_color_field[i] = light['color']
                    self.light_intensity_field[i] = light.get('intensity', 1.0)
                    l_type = light.get('type', 'point')
                    self.light_type_field[i] = 1 if l_type == 'directional' else 0

        self.pixels = ti.Vector.field(3, dtype=ti.f32, shape=res)

        # Initialize background color vector for kernel
        if self.background_color is not None:
            self.active_theme_bg = ti.Vector(self.background_color)
            
        # --- Slicing Setup ---
        self.num_slices = 6
        self.slice_data = ti.Vector.field(4, dtype=ti.f32, shape=self.num_slices) # nx, ny, nz, pos
        self.slice_state = ti.field(dtype=ti.i32, shape=self.num_slices) # 0: Off, 1: Cut, 2: Flip
        self.slice_visuals = ti.field(dtype=ti.i32, shape=self.num_slices) # Bit 0: Plane, Bit 1: SDF
        
        self.slice_sdf_density = 10.0
        
        bbox_max = 50.0
        b_y = 50.0
        self.default_slice_pos = 0.0
        if self.build_volume:
            b = self.build_volume.bounds_val
            c = self.build_volume.center_val
            bbox_max = max(b[0], b[1], b[2])
            b_y = b[1]
            self.default_slice_pos = c.y - b.y
            
        self.slice_sdf_density_nom = 60.0 / bbox_max
        self.slice_height_max = b_y
        
        # Initialize slices
        for i in range(self.num_slices):
            self.slice_data[i] = ti.Vector([0.0, 1.0, 0.0, self.default_slice_pos])
            self.slice_state[i] = 0
            self.slice_visuals[i] = 1 # Show Plane by default
            
        self.selected_slice = 0
        self.is_initialized = False

    def _prepare_point_clouds(self):
        if not self.point_clouds:
            return

        total_particles = 0
        all_vertices_np = []
        all_colors_np = []

        for pc in self.point_clouds:
            vertices, colors = pc.get_active_particles()
            if vertices is not None:
                total_particles += vertices.shape[0]
                all_vertices_np.append(vertices.to_numpy())
                all_colors_np.append(colors.to_numpy())

        if total_particles > 0:
            # Concatenate numpy arrays
            combined_vertices = np.concatenate(all_vertices_np)
            combined_colors = np.concatenate(all_colors_np)

            self.particle_vertices = ti.Vector.field(3, dtype=ti.f32, shape=total_particles)
            self.particle_colors = ti.Vector.field(3, dtype=ti.f32, shape=total_particles)
            
            self.particle_vertices.from_numpy(combined_vertices)
            self.particle_colors.from_numpy(combined_colors)

    def _build_bvh(self):
        if not self.objects:
            return

        # For each object, compute its AABB
        obj_aabbs = []
        for i, obj in enumerate(self.objects):
            min_b, max_b = None, None
            if hasattr(obj, 'grid_min') and hasattr(obj, 'grid_max'):
                min_b = obj.grid_min + obj.center
                max_b = obj.grid_max + obj.center
            elif hasattr(obj, 'bounds') and hasattr(obj, 'center'):
                min_b = obj.center - obj.bounds
                max_b = obj.center + obj.bounds
            
            if min_b is not None and max_b is not None:
                obj_aabbs.append({'min': min_b, 'max': max_b, 'id': i})

        if not obj_aabbs:
            return

        self.nodes, root_node_idx = self._build_bvh_recursive(obj_aabbs)

        # Flatten to Taichi fields
        num_nodes = len(self.nodes)
        if num_nodes == 0:
            return

        self.bvh_min = ti.Vector.field(3, dtype=ti.f32, shape=num_nodes)
        self.bvh_max = ti.Vector.field(3, dtype=ti.f32, shape=num_nodes)
        self.bvh_left = ti.field(dtype=ti.i32, shape=num_nodes)
        self.bvh_right = ti.field(dtype=ti.i32, shape=num_nodes)
        self.bvh_obj_id = ti.field(dtype=ti.i32, shape=num_nodes)

        for i, node in enumerate(self.nodes):
            self.bvh_min[i] = node['min']
            self.bvh_max[i] = node['max']
            self.bvh_left[i] = node['left']
            self.bvh_right[i] = node['right']
            self.bvh_obj_id[i] = node['id']

    def _build_bvh_recursive(self, items):
        if not items:
            return [], -1

        # Compute bounds of this node
        node_min = ti.Vector([1e10, 1e10, 1e10])
        node_max = ti.Vector([-1e10, -1e10, -1e10])
        for item in items:
            for k in range(3):
                node_min[k] = min(node_min[k], item['min'][k])
                node_max[k] = max(node_max[k], item['max'][k])

        # Leaf node
        if len(items) == 1:
            node = {'min': node_min, 'max': node_max, 'left': -1, 'right': -1, 'id': items[0]['id']}
            return [node], 0

        # Split (Longest Axis)
        extent = node_max - node_min
        axis = 0
        if extent.y > extent.x and extent.y > extent.z: axis = 1
        if extent.z > extent.x and extent.z > extent.y: axis = 2
        
        items.sort(key=lambda x: (x['min'][axis] + x['max'][axis]) * 0.5)
        mid = len(items) // 2

        left_nodes, left_idx = self._build_bvh_recursive(items[:mid])
        right_nodes, right_idx = self._build_bvh_recursive(items[mid:])
        
        nodes = left_nodes + right_nodes
        
        if left_idx != -1: left_idx += 0
        if right_idx != -1: right_idx += len(left_nodes)

        node_idx = len(nodes)
        nodes.append({'min': node_min, 'max': node_max, 'left': left_idx, 'right': right_idx, 'id': -1})

        return nodes, node_idx

    def set_control_window(self, visible=True):
        self.show_controls = visible
        
    def set_theme(self, theme_name):
        if theme_name in self.themes:
            self.current_theme = theme_name
            t = self.themes[theme_name]
            self.active_theme_bg = ti.Vector(t['bg_color'])
            self.active_theme_floor = ti.Vector(t['floor_color'])
            self.active_theme_bbox = ti.Vector(t['bbox_color'])
            self.active_theme_slice_in = ti.Vector(t['slice_in'])
            self.active_theme_slice_out = ti.Vector(t['slice_out'])
            
            for i, light in enumerate(t['lights']):
                self.light_pos_field[i] = light['pos']
                self.light_color_field[i] = light['color']
                self.light_intensity_field[i] = light['intensity']
                l_type = light.get('type', 'point')
                self.light_type_field[i] = 1 if l_type == 'directional' else 0

    def set_sun_lighting(self, direction=(-0.5, 0.8, 0.5), color=(1.0, 0.92, 0.85), intensity=4.5):
        """
        Configures the lighting to simulate a sunny day.
        Light 0 becomes the Sun (Directional).
        Light 1 becomes a Sky Fill.
        Light 2 becomes a Ground Bounce.
        """
        # Light 0: Sun
        self.light_pos_field[0] = ti.Vector(direction).normalized()
        self.light_color_field[0] = ti.Vector(color)
        self.light_intensity_field[0] = intensity
        self.light_type_field[0] = 1 # Directional
        
        # Light 1: Sky Fill (Cool Blue)
        self.light_pos_field[1] = ti.Vector([0.0, 100.0, 0.0])
        self.light_color_field[1] = ti.Vector([0.2, 0.5, 0.9])
        self.light_intensity_field[1] = 1.2
        self.light_type_field[1] = 0 # Point
        
        # Light 2: Ground Bounce (Warm Earth)
        self.light_pos_field[2] = ti.Vector([0.0, -50.0, 0.0])
        self.light_color_field[2] = ti.Vector([0.7, 0.5, 0.3])
        self.light_intensity_field[2] = 0.8
        self.light_type_field[2] = 0 # Point

    def is_mouse_over_ui(self, mouse_pos):
        if not self.show_controls:
            return False
        
        mx, my = mouse_pos
        # Taichi GUI mouse coordinates are bottom-left (0,0) to top-right (1,1)
        # Sub-window coordinates are typically top-left relative
        my_from_top = 1.0 - my
        
        # Controls Window: x=0.025, y=0.025, w=0.25, h=0.45
        if (0.025 <= mx <= 0.025 + 0.25) and (0.025 <= my_from_top <= 0.025 + 0.45):
            return True
            
        # Slicing Window: x=0.025, y=0.50, w=0.25, h=0.25
        if (0.025 <= mx <= 0.025 + 0.25) and (0.50 <= my_from_top <= 0.50 + 0.25):
            return True
            
        return False

    def show_loading(self, message="Loading...", progress=None):
        self.canvas.set_background_color((0.1, 0.1, 0.1))
        gui = self.window.get_gui()
        
        # Center the loading window
        w_w, w_h = 0.4, 0.15
        w_x, w_y = (1.0 - w_w) / 2, (1.0 - w_h) / 2
        
        with gui.sub_window("System Status", w_x, w_y, w_w, w_h) as w:
            w.text(message)
            if progress is not None:
                w.text(f"Progress: {int(progress * 100)}%")
        
        self.window.show()

    def render(self, t, camera=None):
        """
        Wrapper function to handle Camera logic before kernel execution.
        """
        # Use the internal camera if none is provided
        active_camera = camera if camera is not None else self.camera
        
        # Auto-show loading on first frame to cover JIT compilation time
        if not self.is_initialized:
            self.show_loading("Initializing Renderer & Compiling Kernels...")
            self.is_initialized = True
        
        # Prepare Build Volume data
        has_bv = 0
        bv_center = ti.Vector([0.0, 0.0, 0.0])
        bv_bounds = ti.Vector([0.0, 0.0, 0.0])
        bv_shape = 0
        bv_bbox_color = ti.Vector([0.0, 0.0, 0.0])
        bv_floor_color = ti.Vector([0.0, 0.0, 0.0])
        bv_thickness = 0.25
        bv_bbox_alpha = 1.0
        bv_floor_alpha = 1.0

        if self.build_volume is not None:
            has_bv = 1
            bv_center = self.build_volume.center_val
            bv_bounds = self.build_volume.bounds_val
            bv_shape = self.build_volume.shape_id
            bv_thickness = self.build_volume.line_thickness
            bv_bbox_alpha = self.build_volume.bbox_alpha
            bv_floor_alpha = self.build_volume.floor_alpha
            
            # Use Theme colors
            bv_bbox_color = self.active_theme_bbox
            bv_floor_color = self.active_theme_floor
            
        # Adaptive Rendering: Lower resolution when moving
        pixel_stride = 1
        if active_camera.is_moving:
            pixel_stride = 4

        # Dispatch to the optimized GPU kernel
        if self.objects:
            self._render_kernel_bvh(t, tuple(self.objects), active_camera.pos, active_camera.target, self.oob_mode, self.show_bbox, self.show_floor, self.show_overlap, has_bv, bv_center, bv_bounds, bv_shape, bv_bbox_color, bv_floor_color, bv_thickness, bv_bbox_alpha, bv_floor_alpha, self.active_theme_bg, self.active_theme_slice_in, self.active_theme_slice_out, self.use_gradient, self.slice_sdf_density, pixel_stride, self.quality[None], self.show_references[None], self.obj_is_ref)
        else:
            self._render_kernel_legacy(t, self._empty_scene_sdf, active_camera.pos, active_camera.target, self.oob_mode, self.show_bbox, self.show_floor, has_bv, bv_center, bv_bounds, bv_shape, bv_bbox_color, bv_floor_color, bv_thickness, bv_bbox_alpha, bv_floor_alpha, self.active_theme_bg, self.active_theme_slice_in, self.active_theme_slice_out, self.use_gradient, self.slice_sdf_density, pixel_stride, self.quality[None])


    @ti.func
    def intersect_aabb(self, ro, rd, box_min, box_max):
        t_min = 0.0
        t_max = 100000.0
        
        for i in ti.static(range(3)):
            if ti.abs(rd[i]) < 1e-6:
                if ro[i] < box_min[i] or ro[i] > box_max[i]:
                    t_min = 1e10
                    t_max = -1e10
            else:
                inv_d = 1.0 / rd[i]
                t0 = (box_min[i] - ro[i]) * inv_d
                t1 = (box_max[i] - ro[i]) * inv_d
                t_min = ti.max(t_min, ti.min(t0, t1))
                t_max = ti.min(t_max, ti.max(t0, t1))
        return t_min, t_max

    @ti.func
    def intersect_scene(self, p, objects: ti.template(), obj_is_ref: ti.template(), show_refs: ti.i32, check_overlap: ti.i32):
        min_dist = 1e10
        second_min_dist = 1e10
        mat = Material(color=ti.Vector([0.0, 0.0, 0.0]), alpha=1.0, metallic=0.0, roughness=0.5, ior=1.5, diffusivity=1.0, emissivity=0.0, radiance=ti.Vector([0.0, 0.0, 0.0]))
        
        for i in ti.static(range(len(objects))):
            # Check visibility: Render if show_refs is True OR object is not a reference
            if show_refs or obj_is_ref[i] == 0:
                d = objects[i].SDF(p)
                if d < min_dist:
                    second_min_dist = min_dist
                    min_dist = d
                    mat = objects[i].get_material(p)
                elif d < second_min_dist:
                    second_min_dist = d
        
        if check_overlap and second_min_dist < 0.002:
            mat.color = ti.Vector([1.0, 0.0, 0.0])
            mat.radiance = ti.Vector([0.5, 0.0, 0.0])
            mat.emissivity = 0.5
            mat.alpha = 1.0

        return min_dist, mat

    @ti.func
    def _empty_scene_sdf(self, p):
        return 10000.0, Material(ti.Vector([0.0, 0.0, 0.0]), 1.0, 0.0, 0.5, 1.5)

    @ti.func
    def apply_slicing(self, d, p):
        for i in range(self.num_slices):
            state = self.slice_state[i]
            if state != 0:
                plane = self.slice_data[i]
                n = ti.Vector([plane.x, plane.y, plane.z])
                dist = plane.w
                
                plane_d = p.dot(n) - dist
                if state == 2: # Flip
                    plane_d = -plane_d
                d = ti.max(d, plane_d)
        return d

    @ti.func
    def get_normal_bvh(self, p, objects: ti.template(), obj_is_ref: ti.template(), show_refs: ti.i32):
        k0 = ti.Vector([1.0, -1.0, -1.0])
        k1 = ti.Vector([-1.0, -1.0, 1.0])
        k2 = ti.Vector([-1.0, 1.0, -1.0])
        k3 = ti.Vector([1.0, 1.0, 1.0])
        
        h = 0.0005
        d0, _ = self.intersect_scene(p + k0 * h, objects, obj_is_ref, show_refs, 0)
        d0 = self.apply_slicing(d0, p + k0 * h)
        d1, _ = self.intersect_scene(p + k1 * h, objects, obj_is_ref, show_refs, 0)
        d1 = self.apply_slicing(d1, p + k1 * h)
        d2, _ = self.intersect_scene(p + k2 * h, objects, obj_is_ref, show_refs, 0)
        d2 = self.apply_slicing(d2, p + k2 * h)
        d3, _ = self.intersect_scene(p + k3 * h, objects, obj_is_ref, show_refs, 0)
        d3 = self.apply_slicing(d3, p + k3 * h)
        
        return (k0 * d0 + k1 * d1 + k2 * d2 + k3 * d3).normalized()

    @ti.kernel
    def _render_kernel_bvh(self, t: ti.f32, objects: ti.template(),
                       cam_pos: ti.types.vector(3, ti.f32), 
                       cam_target: ti.types.vector(3, ti.f32),
                       oob_mode: ti.i32,
                       show_bbox: ti.i32,
                       show_floor: ti.i32,
                       show_overlap: ti.i32,
                       has_bv: ti.i32, bv_center: ti.types.vector(3, ti.f32), bv_bounds: ti.types.vector(3, ti.f32), bv_shape: ti.i32,
                       bv_bbox_color: ti.types.vector(3, ti.f32), bv_floor_color: ti.types.vector(3, ti.f32), bv_thickness: ti.f32,
                       bv_bbox_alpha: ti.f32, bv_floor_alpha: ti.f32,
                       bg_color: ti.types.vector(3, ti.f32), slice_color_in: ti.types.vector(3, ti.f32), slice_color_out: ti.types.vector(3, ti.f32),
                       use_gradient: ti.i32, slice_sdf_density: ti.f32,
                       pixel_stride: ti.i32, quality: ti.i32, show_refs: ti.i32, obj_is_ref: ti.template()):
        for I in ti.grouped(self.pixels):
            # ... ray generation ...
            uv = ti.Vector([(I[0] - 0.5 * self.res[0]) / self.res[1], (I[1] - 0.5 * self.res[1]) / self.res[1]])
            ro = cam_pos
            target = cam_target
            fwd = (target - ro).normalized()
            right = fwd.cross(ti.Vector([0, 1, 0])).normalized()
            up = right.cross(fwd)
            rd = (uv.x * right + uv.y * up + 1.5 * fwd).normalized()

            t_scene = 10000.0
            scene_color = bg_color

            max_steps = 64
            if quality == 1:
                max_steps = 128
            elif quality == 2:
                max_steps = 256

            d_total = 0.0
            for step in range(max_steps):
                p = ro + rd * d_total
                d, mat = self.intersect_scene(p, objects, obj_is_ref, show_refs, show_overlap)
                d = self.apply_slicing(d, p)
                
                if d < 0.001:
                    t_scene = d_total
                    n = self.get_normal_bvh(p, objects, obj_is_ref, show_refs)
                    view_dir = (ro - p).normalized()
                    
                    albedo = mat.color
                    if use_gradient: albedo = self.get_gradient_color(p)
                    metallic = mat.metallic
                    roughness = mat.roughness
                    emission = mat.radiance * mat.emissivity
                    
                    diffuse_acc = ti.Vector([0.0, 0.0, 0.0])
                    specular_acc = ti.Vector([0.0, 0.0, 0.0])
                    
                    for l_idx in range(self.num_lights):
                        shadow = 1.0
                        if quality > 0:
                            if self.light_type_field[l_idx] == 1:
                                l_dir = self.light_pos_field[l_idx].normalized()
                                shadow = self.calc_soft_shadow_objects(p + n * 0.01, l_dir, 0.02, 50.0, 16.0, objects, obj_is_ref, show_refs)
                        
                        diff, spec = self.calculate_lighting(p, n, view_dir, albedo, metallic, roughness, self.light_pos_field[l_idx], self.light_color_field[l_idx], self.light_intensity_field[l_idx], self.light_type_field[l_idx])
                        diffuse_acc += diff * shadow
                        specular_acc += spec * shadow
                    
                    if mat.alpha < 0.99 and quality > 0:
                        # --- Glass Rendering ---
                        ior = mat.ior
                        rd_in = self.refract(rd, n, 1.0 / ior)
                        p_in = p - n * 0.005
                        t_in = 0.0
                        glass_steps = 64 if quality > 1 else 32
                        
                        for step_in in range(glass_steps):
                            p_curr = p_in + rd_in * t_in
                            d_in, _ = self.intersect_scene(p_curr, objects, obj_is_ref, show_refs, 0)
                            d_in = self.apply_slicing(d_in, p_curr)
                            if d_in > -0.001: break
                            t_in -= d_in
                            if t_in > 100.0: break
                        
                        p_exit = p_in + rd_in * t_in
                        n_exit = -self.get_normal_bvh(p_exit, objects, obj_is_ref, show_refs)
                        rd_out = self.refract(rd_in, n_exit, ior)
                        
                        t_out = 0.05
                        hit_behind = False
                        col_behind = ti.Vector([0.0, 0.0, 0.0])
                        
                        for step_out in range(glass_steps):
                            p_out = p_exit + rd_out * t_out
                            d_out, mat_out = self.intersect_scene(p_out, objects, obj_is_ref, show_refs, 0)
                            d_out = self.apply_slicing(d_out, p_out)
                            
                            if d_out < 0.001:
                                hit_behind = True
                                n_out = self.get_normal_bvh(p_out, objects, obj_is_ref, show_refs)
                                albedo_out = mat_out.color
                                if use_gradient: albedo_out = self.get_gradient_color(p_out)
                                
                                diff_acc_out = ti.Vector([0.0, 0.0, 0.0])
                                spec_acc_out = ti.Vector([0.0, 0.0, 0.0])
                                for l_idx in range(self.num_lights):
                                    shadow_out = 1.0
                                    if self.light_type_field[l_idx] == 1:
                                        l_dir = self.light_pos_field[l_idx].normalized()
                                        shadow_out = self.calc_soft_shadow_objects(p_out + n_out * 0.01, l_dir, 0.02, 50.0, 16.0, objects, obj_is_ref, show_refs)
                                    diff, spec = self.calculate_lighting(p_out, n_out, -rd_out, albedo_out, mat_out.metallic, mat_out.roughness, self.light_pos_field[l_idx], self.light_color_field[l_idx], self.light_intensity_field[l_idx], self.light_type_field[l_idx])
                                    diff_acc_out += diff * shadow_out
                                    spec_acc_out += spec * shadow_out
                                
                                col_obj = diff_acc_out + spec_acc_out + albedo_out * 0.1
                                if mat_out.alpha < 0.99:
                                    bg_behind = self.get_background(p_out, rd_out, bg_color, show_bbox, show_floor, has_bv, bv_center, bv_bounds, bv_shape, bv_bbox_color, bv_floor_color, bv_thickness, bv_bbox_alpha, bv_floor_alpha)
                                    col_behind = col_obj * mat_out.alpha + bg_behind * (1.0 - mat_out.alpha)
                                else:
                                    col_behind = col_obj
                                break
                            t_out += d_out
                            if t_out > 100.0: break
                            
                        bg_refracted = col_behind
                        if not hit_behind:
                            bg_refracted = self.get_background(p_exit, rd_out, bg_color, show_bbox, show_floor, has_bv, bv_center, bv_bounds, bv_shape, bv_bbox_color, bv_floor_color, bv_thickness, bv_bbox_alpha, bv_floor_alpha)
                            
                        absorb_coeff = (ti.Vector([1.0, 1.0, 1.0]) - mat.color) * 0.15
                        transmission = ti.exp(-absorb_coeff * t_in)
                        F0 = 0.04
                        F = self.fresnel_schlick(ti.max(n.dot(view_dir), 0.0), F0)
                        scene_color = specular_acc + bg_refracted * transmission * (1.0 - F) + diffuse_acc * 0.1 + emission
                    else:
                        # --- Opaque Rendering ---
                        if quality > 0:
                            ref_dir = self.reflect(rd, n)
                            ro_ref = p + n * 0.002
                            t_ref = 0.0
                            hit_ref = False
                            col_ref = ti.Vector([0.0, 0.0, 0.0])
                            
                            reflection_steps = 48 if quality > 1 else 24
                            for step_ref in range(reflection_steps):
                                p_ref = ro_ref + ref_dir * t_ref
                                d_ref, mat_ref = self.intersect_scene(p_ref, objects, obj_is_ref, show_refs, 0)
                                d_ref = self.apply_slicing(d_ref, p_ref)
                                if d_ref < 0.001:
                                    hit_ref = True
                                    n_ref = self.get_normal_bvh(p_ref, objects, obj_is_ref, show_refs)
                                    l_dir = self.light_pos_field[0].normalized()
                                    diff_ref = ti.max(n_ref.dot(l_dir), 0.0)
                                    col_ref = mat_ref.color * (diff_ref * self.light_intensity_field[0] + 0.1)
                                    break
                                t_ref += d_ref
                                if t_ref > 50.0: break
                            
                            if not hit_ref:
                                col_ref = self.get_background(ro_ref, ref_dir, bg_color, show_bbox, show_floor, has_bv, bv_center, bv_bounds, bv_shape, bv_bbox_color, bv_floor_color, bv_thickness, bv_bbox_alpha, bv_floor_alpha)
                            
                            F0 = ti.Vector([0.04, 0.04, 0.04])
                            F0 = ti.math.mix(F0, albedo, metallic)
                            F_env = self.fresnel_schlick(ti.max(n.dot(view_dir), 0.0), F0)
                            kD_env = (ti.Vector([1.0, 1.0, 1.0]) - F_env) * (1.0 - metallic)
                            ambient = bg_color * albedo * 0.2 * kD_env
                            specular_ambient = col_ref * F_env
                            scene_color = diffuse_acc + specular_acc + ambient + specular_ambient + emission
                        else:
                            scene_color = diffuse_acc + specular_acc + emission
                    break
                
                d_total += d
                if d_total > 5000.0:
                    break

            # --- Pass 2: Transparent Objects (BBox & Floor) ---
            final_color = scene_color
            
            if (has_bv and (show_bbox or show_floor)) or True:
                d_total = 0.0
                for step in range(256):
                    p = ro + rd * d_total
                    
                    d_bbox = 10000.0
                    d_floor = 10000.0
                    d_slice = 10000.0
                    
                    if has_bv:
                        if bv_shape == 0: # Box
                            if show_bbox: d_bbox = self.sd_box_frame(p - bv_center, bv_bounds, bv_thickness)
                            if show_floor:
                                f_c = bv_center - ti.Vector([0.0, bv_bounds.y, 0.0])
                                f_b = ti.Vector([bv_bounds.x, 0.1, bv_bounds.z])
                                d_floor = self.sd_box(p - f_c, f_b)
                        else: # Cylinder
                            if show_bbox: d_bbox = self.sd_cylinder_frame(p - bv_center, bv_bounds.y, bv_bounds.x, bv_thickness)
                            if show_floor:
                                f_c = bv_center - ti.Vector([0.0, bv_bounds.y, 0.0])
                                d_floor = self.sd_cylinder(p - f_c, 0.1, bv_bounds.x)
                    
                    # Slice Plane Visualization
                    slice_hit_idx = -1
                    for s_i in range(self.num_slices):
                        if self.slice_state[s_i] != 0 and (self.slice_visuals[s_i] & 1):
                            plane = self.slice_data[s_i]
                            n = ti.Vector([plane.x, plane.y, plane.z])
                            pos = plane.w
                            d_p = ti.abs(p.dot(n) - pos) - 0.005
                            if has_bv:
                                d_clip = 0.0
                                if bv_shape == 0: d_clip = self.sd_box(p - bv_center, bv_bounds)
                                else: d_clip = self.sd_cylinder(p - bv_center, bv_bounds.y, bv_bounds.x)
                                d_p = ti.max(d_p, d_clip)
                            if d_p < d_slice:
                                d_slice = d_p
                                slice_hit_idx = s_i

                    d = ti.min(d_slice, ti.min(d_bbox, d_floor))
                    
                    if d < 0.001:
                        if d_total < t_scene:
                            col = ti.Vector([0.0, 0.0, 0.0])
                            alpha = 0.0
                            if d_slice < d_bbox and d_slice < d_floor:
                                col = ti.Vector([0.1, 0.5, 0.9])
                                alpha = 0.2
                            elif d_bbox < d_floor:
                                col = bv_bbox_color
                                alpha = bv_bbox_alpha
                            else:
                                col = bv_floor_color
                                alpha = bv_floor_alpha
                            final_color = final_color * (1.0 - alpha) + col * alpha
                        break
                    
                    d_total += d
                    if d_total > t_scene: break
                    if d_total > 5000.0: break
            
            self.pixels[I] = final_color


    @ti.kernel
    def _render_kernel_legacy(self, t: ti.f32, scene_fn: ti.template(), 
                       cam_pos: ti.types.vector(3, ti.f32), 
                       cam_target: ti.types.vector(3, ti.f32),
                       oob_mode: ti.i32,
                       show_bbox: ti.i32,
                       show_floor: ti.i32,
                       has_bv: ti.i32, bv_center: ti.types.vector(3, ti.f32), bv_bounds: ti.types.vector(3, ti.f32), bv_shape: ti.i32,
                       bv_bbox_color: ti.types.vector(3, ti.f32), bv_floor_color: ti.types.vector(3, ti.f32), bv_thickness: ti.f32,
                       bv_bbox_alpha: ti.f32, bv_floor_alpha: ti.f32,
                       bg_color: ti.types.vector(3, ti.f32), slice_color_in: ti.types.vector(3, ti.f32), slice_color_out: ti.types.vector(3, ti.f32),
                       use_gradient: ti.i32, slice_sdf_density: ti.f32,
                       pixel_stride: ti.i32, quality: ti.i32):
        
        # Adaptive Rendering Loop: Iterate over blocks defined by pixel_stride
        for I in ti.grouped(ti.ndrange((0, (self.res[0] + pixel_stride - 1) // pixel_stride), (0, (self.res[1] + pixel_stride - 1) // pixel_stride))):
            i = I[0] * pixel_stride
            j = I[1] * pixel_stride
            
            if i >= self.res[0] or j >= self.res[1]: continue
            
            uv = ti.Vector([(i - 0.5 * self.res[0]) / self.res[1], 
                           (j - 0.5 * self.res[1]) / self.res[1]])
            
            ro = cam_pos
            target = cam_target
            
            # --- Standard Ray Generation ---
            fwd = (target - ro).normalized()
            right = fwd.cross(ti.Vector([0, 1, 0])).normalized()
            up = right.cross(fwd)
            rd = (uv.x * right + uv.y * up + 1.5 * fwd).normalized()

            # --- Pass 1: Sphere Tracing Scene ---
            d_total = 0.0
            t_scene = 10000.0
            t_limit = 50000.0
            scene_color = ti.Vector([0.0, 0.0, 0.0])
            scene_color = bg_color
            
            t_out_clip = 100000.0
            # Adaptive Space Skipping: Jump to Build Volume
            if has_bv and oob_mode == 0:
                aabb_min = bv_center - bv_bounds
                aabb_max = bv_center + bv_bounds
                if bv_shape == 1: # Cylinder correction
                     aabb_min = bv_center - ti.Vector([bv_bounds.x, bv_bounds.y, bv_bounds.x])
                     aabb_max = bv_center + ti.Vector([bv_bounds.x, bv_bounds.y, bv_bounds.x])
                
                t_in, t_out = self.intersect_aabb(ro, rd, aabb_min, aabb_max)
                
                if t_in <= t_out and t_out > 0.0:
                    d_total = ti.max(0.0, t_in)
                    t_out_clip = t_out
                else:
                    d_total = t_limit + 1.0 # Skip marching
            
            max_steps = 64
            if quality == 1:
                max_steps = 128
            elif quality == 2:
                max_steps = 256

            for step in range(max_steps):
                if d_total > t_limit: break
                if has_bv and oob_mode == 0 and d_total > t_out_clip: break
                p = ro + rd * d_total
                d, mat = self.get_sdf_with_slice(p, scene_fn)
                
                if d < 0.001:
                    t_scene = d_total
                    
                    # Normal calculation (Finite Difference)
                    n = self.get_normal(p, scene_fn)
                    view_dir = (ro - p).normalized()
                    
                    # PBR Lighting
                    # Material properties from the SDF return
                    albedo = mat.color
                    metallic = mat.metallic
                    roughness = mat.roughness
                    emission = mat.radiance * mat.emissivity
                    
                    # Apply Gradient if enabled
                    if use_gradient:
                        albedo = self.get_gradient_color(p)
                    
                    # Accumulate lighting from all sources
                    diffuse_acc = ti.Vector([0.0, 0.0, 0.0])
                    specular_acc = ti.Vector([0.0, 0.0, 0.0])
                    
                    # Optimization: Use dynamic loop instead of unrolled (ti.static) to reduce kernel size and compile time
                    for l_idx in range(self.num_lights):
                        shadow = 1.0
                        if quality > 0: # Disable soft shadows on Low
                            shadow_steps = 16
                            if quality == 1: # Medium quality shadows
                                shadow_steps = 8
                            if self.light_type_field[l_idx] == 1: # Directional Light (Sun)
                                l_dir = self.light_pos_field[l_idx].normalized()
                                shadow = self.calc_soft_shadow(p + n * 0.01, l_dir, 0.02, 50.0, shadow_steps, scene_fn)
                        
                        diff, spec = self.calculate_lighting(p, n, view_dir, albedo, metallic, roughness, self.light_pos_field[l_idx], self.light_color_field[l_idx], self.light_intensity_field[l_idx], self.light_type_field[l_idx])
                        diffuse_acc += diff * shadow
                        specular_acc += spec * shadow
                    
                    if mat.alpha < 0.99 and quality > 0: # Disable glass on Low
                        # --- Realistic Glass Rendering ---
                        # 1. Refraction (Snell's Law)
                        ior = mat.ior
                        rd_in = self.refract(rd, n, 1.0 / ior)
                        
                        # 2. March Inside Volume
                        # Enter the object slightly
                        p_in = p - n * 0.005
                        t_in = 0.0
                        
                        glass_steps = 64
                        if quality == 1:
                            glass_steps = 32

                        for step_in in range(glass_steps):
                            p_curr = p_in + rd_in * t_in
                            d, _ = self.get_sdf_with_slice(p_curr, scene_fn)
                            
                            if d > -0.001: # Exit
                                break
                            
                            t_in -= d
                            if t_in > 100.0: break
                        
                        p_exit = p_in + rd_in * t_in
                        
                        # 3. Refract Out
                        n_exit = -self.get_normal(p_exit, scene_fn) # Normal points out
                        rd_out = self.refract(rd_in, n_exit, ior)
                        
                        # 4. Raymarch Scene Behind Glass
                        t_out = 0.05
                        hit_behind = False
                        col_behind = ti.Vector([0.0, 0.0, 0.0])
                        
                        for step_out in range(glass_steps):
                            p_out = p_exit + rd_out * t_out
                            d_out, mat_out = self.get_sdf_with_slice(p_out, scene_fn)
                            
                            if d_out < 0.001:
                                hit_behind = True
                                n_out = self.get_normal(p_out, scene_fn)
                                
                                albedo_out = mat_out.color
                                if use_gradient: albedo_out = self.get_gradient_color(p_out)
                                
                                diff_acc_out = ti.Vector([0.0, 0.0, 0.0])
                                spec_acc_out = ti.Vector([0.0, 0.0, 0.0])
                                
                                for l_idx in range(self.num_lights):
                                    shadow_out = 1.0
                                    if self.light_type_field[l_idx] == 1:
                                        l_dir = self.light_pos_field[l_idx].normalized()
                                        shadow_out = self.calc_soft_shadow(p_out + n_out * 0.01, l_dir, 0.02, 50.0, 16.0, scene_fn)
                                    
                                    diff, spec = self.calculate_lighting(p_out, n_out, -rd_out, albedo_out, mat_out.metallic, mat_out.roughness, self.light_pos_field[l_idx], self.light_color_field[l_idx], self.light_intensity_field[l_idx], self.light_type_field[l_idx])
                                    diff_acc_out += diff * shadow_out
                                    spec_acc_out += spec * shadow_out
                                
                                col_obj = diff_acc_out + spec_acc_out + albedo_out * 0.1
                                if mat_out.alpha < 0.99:
                                    bg_behind = self.get_background(p_out, rd_out, bg_color, show_bbox, show_floor, has_bv, bv_center, bv_bounds, bv_shape, bv_bbox_color, bv_floor_color, bv_thickness, bv_bbox_alpha, bv_floor_alpha)
                                    col_behind = col_obj * mat_out.alpha + bg_behind * (1.0 - mat_out.alpha)
                                else:
                                    col_behind = col_obj
                                break
                            
                            t_out += d_out
                            if t_out > 100.0: break
                        
                        bg_refracted = col_behind
                        if not hit_behind:
                            bg_refracted = self.get_background(p_exit, rd_out, bg_color, show_bbox, show_floor, has_bv, bv_center, bv_bounds, bv_shape, bv_bbox_color, bv_floor_color, bv_thickness, bv_bbox_alpha, bv_floor_alpha)
                        
                        # 5. Absorption (Beer's Law)
                        # Use material color as absorption tint. Thicker = darker/more colored.
                        absorb_coeff = (ti.Vector([1.0, 1.0, 1.0]) - mat.color) * 0.15
                        transmission = ti.exp(-absorb_coeff * t_in)
                        
                        # 6. Fresnel Blend
                        F0 = 0.04 # Typical dielectric
                        F = self.fresnel_schlick(ti.max(n.dot(view_dir), 0.0), F0)
                        
                        # Final Composition: Reflection + Transmission
                        scene_color = specular_acc + bg_refracted * transmission * (1.0 - F) + diffuse_acc * 0.1 + emission
                    else:
                        # --- Opaque Rendering ---
                        # Environment Reflection
                        if quality > 0: # Disable reflections on Low
                            ref_dir = self.reflect(rd, n)
                            
                            # Secondary Raymarch for Reflections
                            ro_ref = p + n * 0.002
                            rd_ref = ref_dir
                            t_ref = 0.0
                            hit_ref = False
                            col_ref = ti.Vector([0.0, 0.0, 0.0])
                            
                            reflection_steps = 48
                            if quality == 1:
                                reflection_steps = 24

                            for step_ref in range(reflection_steps):
                                p_ref = ro_ref + rd_ref * t_ref
                                d_ref, mat_ref = self.get_sdf_with_slice(p_ref, scene_fn)
                                
                                if d_ref < 0.001:
                                    hit_ref = True
                                    n_ref = self.get_normal(p_ref, scene_fn)
                                    l_dir = self.light_pos_field[0].normalized()
                                    diff_ref = ti.max(n_ref.dot(l_dir), 0.0)
                                    col_ref = mat_ref.color * (diff_ref * self.light_intensity_field[0] + 0.1)
                                    break
                                t_ref += d_ref
                                if t_ref > 50.0: break
                                
                            if not hit_ref:
                                col_ref = self.get_background(ro_ref, rd_ref, bg_color, show_bbox, show_floor, has_bv, bv_center, bv_bounds, bv_shape, bv_bbox_color, bv_floor_color, bv_thickness, bv_bbox_alpha, bv_floor_alpha)
                            
                            env_color = col_ref
                            
                            # Fresnel for Ambient Reflection
                            F0 = ti.Vector([0.04, 0.04, 0.04])
                            F0 = ti.math.mix(F0, albedo, metallic)
                            F_env = self.fresnel_schlick(ti.max(n.dot(view_dir), 0.0), F0)
                            
                            # Ambient Diffuse
                            kD_env = (ti.Vector([1.0, 1.0, 1.0]) - F_env) * (1.0 - metallic)
                            ambient = bg_color * albedo * 0.2 * kD_env
                            
                            # Ambient Specular (Reflection)
                            specular_ambient = env_color * F_env
                            
                            scene_color = diffuse_acc + specular_acc + ambient + specular_ambient + emission
                        else: # No reflections on low quality
                            scene_color = diffuse_acc + specular_acc + emission

                    # --- Build Volume Visualization (OOB) ---
                    if has_bv:
                        # Check if point is outside the box
                        is_outside = False
                        if bv_shape == 0:
                            dist_vec = ti.abs(p - bv_center) - bv_bounds
                            is_outside = (dist_vec.x > 0) or (dist_vec.y > 0) or (dist_vec.z > 0)
                        else:
                            d_cyl = self.sd_cylinder(p - bv_center, bv_bounds.y, bv_bounds.x)
                            is_outside = d_cyl > 0.0

                        if is_outside:
                            if oob_mode == 0:
                                # Optimization: Step by distance to BV instead of small fixed step
                                d_bv = 0.0
                                if bv_shape == 0:
                                    d_bv = self.sd_box(p - bv_center, bv_bounds)
                                else:
                                    d_bv = self.sd_cylinder(p - bv_center, bv_bounds.y, bv_bounds.x)
                                
                                # Ensure we make some progress even if d_bv is tiny
                                d_total += ti.max(d_bv, 0.01)
                                continue
                            elif oob_mode == 1:
                                # Render as light transparent red (simulated with reddish tint)
                                light_dir = ti.Vector([0.5, 1.0, 0.5]).normalized()
                                diff = ti.max(n.dot(light_dir), 0.0)
                                scene_color = ti.Vector([1.0, 0.3, 0.3]) * (diff + 0.4)
                    break
                
                d_total += d
            
            # --- Pass 2: Transparent Objects (BBox & Floor) ---
            final_color = scene_color
            
            if (has_bv and (show_bbox or show_floor)) or True: # Always check slices if active
                d_total = 0.0
                for step in range(256):
                    p = ro + rd * d_total
                    
                    d_bbox = 10000.0
                    d_floor = 10000.0
                    d_slice = 10000.0
                    
                    if has_bv:
                        if bv_shape == 0: # Box
                            if show_bbox: d_bbox = self.sd_box_frame(p - bv_center, bv_bounds, bv_thickness)
                            if show_floor:
                                f_c = bv_center - ti.Vector([0.0, bv_bounds.y, 0.0])
                                f_b = ti.Vector([bv_bounds.x, 0.1, bv_bounds.z])
                                d_floor = self.sd_box(p - f_c, f_b)
                        else: # Cylinder
                            if show_bbox: d_bbox = self.sd_cylinder_frame(p - bv_center, bv_bounds.y, bv_bounds.x, bv_thickness)
                            if show_floor:
                                f_c = bv_center - ti.Vector([0.0, bv_bounds.y, 0.0])
                                d_floor = self.sd_cylinder(p - f_c, 0.1, bv_bounds.x)
                    
                    # Slice Plane Visualization
                    slice_hit_idx = -1
                    for s_i in range(self.num_slices):
                        if self.slice_state[s_i] != 0 and (self.slice_visuals[s_i] & 1):
                            plane = self.slice_data[s_i]
                            n = ti.Vector([plane.x, plane.y, plane.z])
                            pos = plane.w
                            d_p = ti.abs(p.dot(n) - pos) - 0.005
                            
                            if has_bv:
                                d_clip = 0.0
                                if bv_shape == 0: d_clip = self.sd_box(p - bv_center, bv_bounds)
                                else: d_clip = self.sd_cylinder(p - bv_center, bv_bounds.y, bv_bounds.x)
                                d_p = ti.max(d_p, d_clip)
                            
                            if d_p < d_slice:
                                d_slice = d_p
                                slice_hit_idx = s_i

                    d = ti.min(d_slice, ti.min(d_bbox, d_floor))
                    
                    if d < 0.001:
                        if d_total < t_scene:
                            # Hit transparent object in front of scene
                            
                            col = ti.Vector([0.0, 0.0, 0.0])
                            alpha = 0.0
                            
                            if d_slice < d_bbox and d_slice < d_floor:
                                # Slice Plane Hit (Blueish)
                                if (self.slice_visuals[slice_hit_idx] & 2): # Show SDF
                                    val, _ = scene_fn(p)
                                    
                                    # Color Palette
                                    c_in = slice_color_in
                                    c_out = slice_color_out
                                    
                                    base = c_in if val < 0 else c_out
                                    
                                    # Isolines
                                    dist = ti.abs(val)
                                    lines = 0.5 + 0.5 * ti.sin(dist * slice_sdf_density)
                                    lines = ti.pow(lines, 0.5)
                                    
                                    col = base * (0.5 + 0.5 * lines)
                                    
                                    if dist < 0.02:
                                        col = ti.Vector([1.0, 1.0, 1.0])
                                        alpha = 0.9
                                    else:
                                        alpha = 0.8
                                else:
                                    col = ti.Vector([0.1, 0.5, 0.9])
                                    alpha = 0.2
                            elif d_bbox < d_floor:
                                col = bv_bbox_color
                                alpha = bv_bbox_alpha
                            else:
                                n = ti.Vector([0.0, 1.0, 0.0])
                                light_dir = ti.Vector([0.5, 1.0, 0.5]).normalized()
                                diff = ti.max(n.dot(light_dir), 0.0)
                                col = bv_floor_color * (diff + 0.1)
                                alpha = bv_floor_alpha
                                
                                # Dot Pattern
                                spacing = 5.0
                                lx = p.x - bv_center.x
                                lz = p.z - bv_center.z
                                dx = lx - ti.floor(lx / spacing + 0.5) * spacing
                                dz = lz - ti.floor(lz / spacing + 0.5) * spacing
                                if dx*dx + dz*dz < 0.1:
                                    col *= 0.5
                            
                            # Alpha blend: src over dst
                            final_color = final_color * (1.0 - alpha) + col * alpha
                        break
                    
                    d_total += d
                    if d_total > t_scene: break # Optimization: behind scene
                    if d_total > t_limit: break

            # Fill the pixel block (Adaptive Resolution)
            for off_x in range(pixel_stride):
                for off_y in range(pixel_stride):
                    if i + off_x < self.res[0] and j + off_y < self.res[1]:
                        self.pixels[i + off_x, j + off_y] = final_color

    @ti.func
    def fresnel_schlick(self, cos_theta, F0):
        return F0 + (1.0 - F0) * ti.pow(1.0 - cos_theta, 5.0)

    @ti.func
    def distribution_ggx(self, N, H, roughness):
        a = roughness * roughness
        a2 = a * a
        NdotH = ti.max(N.dot(H), 0.0)
        NdotH2 = NdotH * NdotH
        
        num = a2
        denom = (NdotH2 * (a2 - 1.0) + 1.0)
        denom = 3.14159 * denom * denom
        return num / denom

    @ti.func
    def geometry_smith(self, N, V, L, roughness):
        r = (roughness + 1.0)
        k = (r * r) / 8.0
        
        NdotV = ti.max(N.dot(V), 0.0)
        NdotL = ti.max(N.dot(L), 0.0)
        
        ggx2 = NdotV / (NdotV * (1.0 - k) + k)
        ggx1 = NdotL / (NdotL * (1.0 - k) + k)
        return ggx1 * ggx2

    @ti.func
    def get_gradient_color(self, p):
        # Gradient direction: Bottom-Left to Top-Right
        # Map position roughly from [-1.5, -1.5] to [1.5, 1.5] into 0..1
        t = (p.x + p.y + 2.0) / 4.0 
        t = ti.math.clamp(t, 0.0, 1.0)
        
        # Colors based on prompt:
        # Deep Blue/Purple -> Cyan -> Green/Yellow -> Orange/Red
        c1 = ti.Vector([0.2, 0.0, 0.5]) # Deep Purple/Blue
        c2 = ti.Vector([0.0, 0.8, 0.8]) # Cyan
        c3 = ti.Vector([0.8, 0.9, 0.2]) # Yellow/Green
        c4 = ti.Vector([1.0, 0.2, 0.0]) # Red/Orange
        
        res = ti.Vector([0.0, 0.0, 0.0])
        if t < 0.33:
            res = ti.math.mix(c1, c2, t / 0.33)
        elif t < 0.66:
            res = ti.math.mix(c2, c3, (t - 0.33) / 0.33)
        else:
            res = ti.math.mix(c3, c4, (t - 0.66) / 0.34)
        return res

    @ti.func
    def reflect(self, I, N):
        return I - 2.0 * N.dot(I) * N

    @ti.func
    def refract(self, I, N, eta):
        k = 1.0 - eta * eta * (1.0 - I.dot(N)**2)
        result = ti.Vector([0.0, 0.0, 0.0])
        if k >= 0.0:
            result = eta * I - (eta * I.dot(N) + ti.sqrt(k)) * N
        return result

    @ti.func
    def calculate_lighting(self, p, n, view_dir, albedo, metallic, roughness, light_pos, light_color, light_intensity, light_type):
        # light_color contains intensity (Power)
        
        L = ti.Vector([0.0, 0.0, 0.0])
        attenuation = 1.0
        
        if light_type == 0: # Point Light
            dist = (light_pos - p).norm()
            L = (light_pos - p).normalized()
            attenuation = 1.0 / (dist * dist)
        else: # Directional Light (Sun)
            L = light_pos.normalized() # light_pos acts as direction vector
            attenuation = 1.0 # No distance attenuation for sun
            
        H = (view_dir + L).normalized()
        radiance = light_color * light_intensity * attenuation
        
        F0 = ti.Vector([0.04, 0.04, 0.04])
        F0 = ti.math.mix(F0, albedo, metallic)
        
        NDF = self.distribution_ggx(n, H, roughness)
        G = self.geometry_smith(n, view_dir, L, roughness)
        F = self.fresnel_schlick(ti.max(H.dot(view_dir), 0.0), F0)
        
        numerator = NDF * G * F
        denominator = 4.0 * ti.max(n.dot(view_dir), 0.0) * ti.max(n.dot(L), 0.0) + 0.0001
        specular = numerator / denominator
        
        kS = F
        kD = (ti.Vector([1.0, 1.0, 1.0]) - kS) * (1.0 - metallic)
        
        NdotL = ti.max(n.dot(L), 0.0)
        
        diffuse_out = (kD * albedo / 3.14159) * radiance * NdotL
        specular_out = specular * radiance * NdotL
        
        return diffuse_out, specular_out

    @ti.func
    def get_background(self, ro, rd, bg_color, show_bbox, show_floor, has_bv, bv_center, bv_bounds, bv_shape, bv_bbox_color, bv_floor_color, bv_thickness, bv_bbox_alpha, bv_floor_alpha):
        
        # --- Sun Visualization ---
        # If Light 0 is directional (Sun), render it in the sky
        if self.light_type_field[0] == 1:
            sun_dir = self.light_pos_field[0].normalized()
            sun_dot = rd.dot(sun_dir)
            
            if sun_dot > 0.9985: # Sun Disk
                bg_color = self.light_color_field[0] * 5.0
            elif sun_dot > 0.98: # Sun Glow
                glow = (sun_dot - 0.98) / (0.9985 - 0.98)
                bg_color += self.light_color_field[0] * glow * 0.5
            
        # Check Floor/BBox intersection
        if has_bv and (show_bbox or show_floor):
            t_bg = 0.0
            for step in range(64):
                p = ro + rd * t_bg
                d_bbox = 10000.0
                d_floor = 10000.0
                
                if bv_shape == 0: # Box
                    if show_bbox: d_bbox = self.sd_box_frame(p - bv_center, bv_bounds, bv_thickness)
                    if show_floor:
                        f_c = bv_center - ti.Vector([0.0, bv_bounds.y, 0.0])
                        f_b = ti.Vector([bv_bounds.x, 0.1, bv_bounds.z])
                        d_floor = self.sd_box(p - f_c, f_b)
                # (Cylinder case omitted for brevity in background lookup to save perf, usually box is default)
                
                d = ti.min(d_bbox, d_floor)
                if d < 0.001:
                    # Hit floor/bbox
                    is_bbox = d_bbox < d_floor
                    col = bv_bbox_color if is_bbox else bv_floor_color
                    alpha = bv_bbox_alpha if is_bbox else bv_floor_alpha
                    
                    # Dot pattern for floor
                    if not is_bbox:
                        spacing = 5.0
                        lx = p.x - bv_center.x
                        lz = p.z - bv_center.z
                        dx = lx - ti.floor(lx / spacing + 0.5) * spacing
                        dz = lz - ti.floor(lz / spacing + 0.5) * spacing
                        if dx*dx + dz*dz < 0.1:
                            col *= 0.5
                            
                    bg_color = bg_color * (1.0 - alpha) + col * alpha
                    break
                t_bg += d
                if t_bg > 5000.0: break
        
        return bg_color

    @ti.func
    def sd_box(self, p, b):
        d = ti.abs(p) - b
        return ti.Vector([ti.max(d.x, 0), ti.max(d.y, 0), ti.max(d.z, 0)]).norm() + \
               ti.min(ti.max(d.x, ti.max(d.y, d.z)), 0.0)

    @ti.func
    def sd_box_frame(self, p, b, e):
        p = ti.abs(p) - b
        q = ti.abs(p + e) - e
        
        d1_vec = ti.Vector([p.x, q.y, q.z])
        d1 = ti.Vector([ti.max(d1_vec.x, 0), ti.max(d1_vec.y, 0), ti.max(d1_vec.z, 0)]).norm() + \
             ti.min(ti.max(d1_vec.x, ti.max(d1_vec.y, d1_vec.z)), 0.0)
             
        d2_vec = ti.Vector([q.x, p.y, q.z])
        d2 = ti.Vector([ti.max(d2_vec.x, 0), ti.max(d2_vec.y, 0), ti.max(d2_vec.z, 0)]).norm() + \
             ti.min(ti.max(d2_vec.x, ti.max(d2_vec.y, d2_vec.z)), 0.0)
             
        d3_vec = ti.Vector([q.x, q.y, p.z])
        d3 = ti.Vector([ti.max(d3_vec.x, 0), ti.max(d3_vec.y, 0), ti.max(d3_vec.z, 0)]).norm() + \
             ti.min(ti.max(d3_vec.x, ti.max(d3_vec.y, d3_vec.z)), 0.0)
             
        return ti.min(d1, ti.min(d2, d3))

    @ti.func
    def sd_cylinder(self, p, h, r):
        d = ti.abs(ti.Vector([ti.Vector([p.x, p.z]).norm(), p.y])) - ti.Vector([r, h])
        return ti.min(ti.max(d.x, d.y), 0.0) + ti.Vector([ti.max(d.x, 0.0), ti.max(d.y, 0.0)]).norm()

    @ti.func
    def sd_cylinder_frame(self, p, h, r, t):
        # Rings at y = +/- h
        d_ring = ti.Vector([ti.Vector([p.x, p.z]).norm() - r, ti.abs(p.y) - h]).norm() - t
        
        # 4 Vertical Struts at (r, 0) and (0, r) in XZ
        ax = ti.abs(p.x)
        az = ti.abs(p.z)
        d_s1 = ti.Vector([ax - r, az]).norm()
        d_s2 = ti.Vector([ax, az - r]).norm()
        d_strut_xz = ti.min(d_s1, d_s2) - t
        
        d_strut_y = ti.abs(p.y) - h
        d_strut = ti.Vector([ti.max(d_strut_xz, 0.0), ti.max(d_strut_y, 0.0)]).norm() + \
                  ti.min(ti.max(d_strut_xz, d_strut_y), 0.0)
                  
        return ti.min(d_ring, d_strut)

    def show(self):
        self.canvas.set_image(self.pixels)

        if self.particle_vertices is not None:
            self.gui_scene.set_camera(self.camera.cam)
            self.gui_scene.ambient_light((0.8, 0.8, 0.8))
            self.gui_scene.particles(self.particle_vertices, radius=0.05, per_vertex_color=self.particle_colors)
            self.canvas.scene(self.gui_scene)
        
        if self.show_controls:
            gui = self.window.get_gui()
            
            with gui.sub_window("Controls", 0.025, 0.025, 0.25, 0.45) as w:
                oob_text = "OOB: Clip"
                if self.oob_mode == 1: oob_text = "OOB: Red"
                elif self.oob_mode == 2: oob_text = "OOB: On"
                
                if w.button(f"Toggle Out-of-Bounds (B) [{oob_text}]"): self.oob_mode = (self.oob_mode + 1) % 3
                if w.button(f"Toggle Overlap (V) [{'ON' if self.show_overlap else 'OFF'}]"): self.show_overlap = not self.show_overlap
                if w.button("Toggle Lines (L)"): self.show_bbox = not self.show_bbox
                if w.button("Toggle Plate (P)"): self.show_floor = not self.show_floor
                if w.button(f"Toggle Refs {'[ON]' if self.show_references[None] else '[OFF]'} (G)"): self.show_references[None] = 1 - self.show_references[None]
                
                w.text("Quality")
                quality_text = "Low"
                if self.quality[None] == 1: quality_text = "Medium"
                elif self.quality[None] == 2: quality_text = "High"
                self.quality[None] = w.slider_int(f"Quality Level [{quality_text}]", self.quality[None], 0, 2)
                
                w.text("Camera")
                if w.button("Reset Camera (R)"): self.camera.reset_camera()
                if w.button("Toggle Orbit (O)"): self.camera.orbit_mode = not self.camera.orbit_mode
                
            with gui.sub_window("Slicing", 0.305, 0.0250, 0.25, 0.25) as w:
                self.selected_slice = w.slider_int("Slice Index", self.selected_slice, 0, self.num_slices - 1)
                idx = self.selected_slice
                
                state = self.slice_state[idx]
                state_str = "Off"
                if state == 1: state_str = "Cut"
                elif state == 2: state_str = "Flip"
                
                if w.button(f"State: {state_str}"):
                    self.slice_state[idx] = (state + 1) % 3
                    
                vis = self.slice_visuals[idx]
                show_plane = (vis & 1) != 0
                show_sdf = (vis & 2) != 0
                
                if w.checkbox("Show Plane", show_plane): self.slice_visuals[idx] |= 1
                else: self.slice_visuals[idx] &= ~1
                
                if w.checkbox("Show SDF", show_sdf): self.slice_visuals[idx] |= 2
                else: self.slice_visuals[idx] &= ~2

                if show_sdf:
                    self.slice_sdf_density = w.slider_float("Density", self.slice_sdf_density, 0.1 * self.slice_sdf_density_nom, 10* self.slice_sdf_density_nom)
                
                pos = self.slice_data[idx].w
                new_pos = w.slider_float("Position", pos, self.default_slice_pos - 10.0, self.default_slice_pos + self.slice_height_max)

                w.text("Normal Direction")
                nx = w.slider_float("X", self.slice_data[idx].x, -1.0, 1.0)
                ny = w.slider_float("Y", self.slice_data[idx].y, -1.0, 1.0)
                nz = w.slider_float("Z", self.slice_data[idx].z, -1.0, 1.0)
                
                n = ti.Vector([nx, ny, nz])
                if n.norm_sqr() > 0.001: n = n.normalized()
                self.slice_data[idx] = ti.Vector([n.x, n.y, n.z, new_pos])
                
                if w.button("Reset Slice"):
                    self.slice_data[idx] = ti.Vector([0.0, 1.0, 0.0, self.default_slice_pos])
                    self.slice_state[idx] = 0
            
        self.window.show()

    def handle_input(self, event):
        if event.key == 'b':
            self.oob_mode = (self.oob_mode + 1) % 3
        elif event.key == 'v':
            self.show_overlap = not self.show_overlap
        elif event.key == 'l':
            self.show_bbox = not self.show_bbox
        elif event.key == 'p':
            self.show_floor = not self.show_floor
        elif event.key == 'g':
            self.show_references[None] = 1 - self.show_references[None]

    @ti.func
    def calc_soft_shadow(self, ro, rd, t_min, t_max, k, scene_fn: ti.template()):
        res = 1.0
        t = t_min
        for i in range(64):
            if t >= t_max: break
            
            d, _ = self.get_sdf_with_slice(ro + rd * t, scene_fn)

            if d < 0.001:
                res = 0.0
                break
            res = ti.min(res, k * d / t)
            t += d
        return res

    @ti.func
    def calc_soft_shadow_objects(self, ro, rd, t_min, t_max, k, objects: ti.template(), obj_is_ref: ti.template(), show_refs: ti.i32):
        res = 1.0
        t = t_min
        for i in range(64):
            if t >= t_max: break
            
            d, _ = self.intersect_scene(ro + rd * t, objects, obj_is_ref, show_refs, 0)
            d = self.apply_slicing(d, ro + rd * t)

            if d < 0.001:
                res = 0.0
                break
            res = ti.min(res, k * d / t)
            t += d
        return res

    @ti.func
    def get_sdf_with_slice(self, p, scene_fn: ti.template()):
        d, mat = scene_fn(p)
        d = self.apply_slicing(d, p)
        return d, mat

    @ti.func
    def get_normal(self, p, scene_fn: ti.template()):
        # Optimization: Tetrahedron technique (4 taps instead of 6)
        k0 = ti.Vector([1.0, -1.0, -1.0])
        k1 = ti.Vector([-1.0, -1.0, 1.0])
        k2 = ti.Vector([-1.0, 1.0, -1.0])
        k3 = ti.Vector([1.0, 1.0, 1.0])
        
        h = 0.0005
        d0, _ = self.get_sdf_with_slice(p + k0 * h, scene_fn)
        d1, _ = self.get_sdf_with_slice(p + k1 * h, scene_fn)
        d2, _ = self.get_sdf_with_slice(p + k2 * h, scene_fn)
        d3, _ = self.get_sdf_with_slice(p + k3 * h, scene_fn)
        
        return (k0 * d0 + k1 * d1 + k2 * d2 + k3 * d3).normalized()