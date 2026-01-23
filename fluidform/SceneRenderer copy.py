import taichi as ti
import numpy as np
import os
from .GeometryObject import Material
from .References import References
from .Assets.Themes import themes
from .PointCloud import PointCloud
from .Field import PointCloudField
from .FluidSystem import FluidSystem

ti.init(arch=ti.gpu, offline_cache=True)

ObjectData = ti.types.struct(
    type_id=ti.i32,
    center=ti.math.vec3,
    orientation=ti.math.vec4,
    params=ti.math.vec4,
    material=Material,
    is_ref=ti.i32,
    csg_mode=ti.i32,
    csg_k=ti.f32,
    aux_type_id=ti.i32,
    aux_params=ti.math.vec4,
    aux_center=ti.math.vec3,
    aux_orientation=ti.math.vec4
)

@ti.data_oriented
class BuildVolume:
    def __init__(self, center, size, shape='box'):
        self.center_val = ti.Vector(list(center))
        self.size_val = ti.Vector(list(size))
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
    def __init__(self, name="Implicit Engine", res=(1280, 720), camera=None, build_volume=None, theme="Light", lights=None, background_color=None, use_gradient=False, show_controls=False, objects=None, field=None, headless=False):
        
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
        self.field_obj = field
        self.has_field = field is not None
        
        self.headless = headless
        if not self.headless:
            self.window = ti.ui.Window(name, res=res, vsync=True)
            self.canvas = self.window.get_canvas()
            self.gui_scene = self.window.get_scene()
        else:
            self.window = None
            self.canvas = None
            self.gui_scene = None

        self.point_clouds = [obj for obj in self.objects if isinstance(obj, PointCloud)]
        self.fluid_systems = [obj for obj in self.objects if isinstance(obj, FluidSystem)]
        self.particle_vertices = None
        self.particle_colors = None
        self._prepare_point_clouds()
        
        self.show_controls = show_controls
        
        self.max_objects = 128
        self.obj_buffer = ObjectData.field(shape=(self.max_objects,))
        self.num_objects = ti.field(dtype=ti.i32, shape=())
        self.root_idx = ti.field(dtype=ti.i32, shape=())
        
        self.max_bvh_nodes = self.max_objects * 2
        self.bvh_min = ti.Vector.field(3, dtype=ti.f32, shape=self.max_bvh_nodes)
        self.bvh_max = ti.Vector.field(3, dtype=ti.f32, shape=self.max_bvh_nodes)
        self.bvh_left = ti.field(dtype=ti.i32, shape=self.max_bvh_nodes)
        self.bvh_right = ti.field(dtype=ti.i32, shape=self.max_bvh_nodes)
        self.bvh_obj_id = ti.field(dtype=ti.i32, shape=self.max_bvh_nodes)

        # BVH construction moved into Scene
        self.nodes = []
        self.num_bvh_nodes = 0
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
        self.active_theme_diffuse = ti.Vector([1.0, 1.0, 1.0])
        self.active_theme_specular = ti.Vector([1.0, 1.0, 1.0])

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
        
        # --- OPTIMIZATION: G-Buffers for Deferred Shading ---
        self.vis_id = ti.field(dtype=ti.i32, shape=res)
        self.vis_depth = ti.field(dtype=ti.f32, shape=res)

        # --- TAA / Accumulation Buffers ---
        self.accumulation_buffer = ti.Vector.field(3, dtype=ti.f32, shape=res)
        self.frame_index = ti.field(dtype=ti.i32, shape=())
        self.frame_index[None] = 0

        # --- DoF Parameters ---
        self.aperture = ti.field(dtype=ti.f32, shape=())
        self.aperture[None] = 0.0
        self.focus_dist = ti.field(dtype=ti.f32, shape=())
        self.focus_dist[None] = 10.0
        self.auto_focus = ti.field(dtype=ti.i32, shape=())
        self.auto_focus[None] = 1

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
        
        # --- SDF Caching & Spatial Partitioning ---
        self.use_sdf_cache = ti.field(dtype=ti.i32, shape=())
        self.use_sdf_cache[None] = 0
        self.grid_res = ti.Vector([128, 128, 128])
        self.sdf_grid = ti.field(dtype=ti.f32, shape=self.grid_res)
        
        self.grid_bounds_min = ti.Vector([-50.0, -50.0, -50.0])
        self.grid_bounds_max = ti.Vector([50.0, 50.0, 50.0])
        if self.build_volume:
             self.grid_bounds_min = self.build_volume.center_val - self.build_volume.bounds_val
             self.grid_bounds_max = self.build_volume.center_val + self.build_volume.bounds_val
        self.grid_size = self.grid_bounds_max - self.grid_bounds_min
        
        # --- Volumetric Field Visualization ---
        self.show_field_volumetric = ti.field(dtype=ti.i32, shape=())
        self.show_field_volumetric[None] = 0
        self.field_viz_density = ti.field(dtype=ti.f32, shape=())
        self.field_viz_density[None] = 0.2
        self.enable_field_influence = ti.field(dtype=ti.i32, shape=())
        self.enable_field_influence[None] = 1

        # Initialize slices
        for i in range(self.num_slices):
            self.slice_data[i] = ti.Vector([0.0, 1.0, 0.0, self.default_slice_pos])
            self.slice_state[i] = 0
            self.slice_visuals[i] = 1 # Show Plane by default
            
        self.selected_slice = 0
        self.is_initialized = False
        self.is_recording = False
        self.video_manager = None
        self.lines_data = None
        self.ref_image_display = None
        self.ref_image_source = None
        self.show_ref_image = False
        self.show_lights = ti.field(dtype=ti.i32, shape=())
        self.show_lights[None] = 1
        self.ref_image_scale = 1.0
        self.ref_image_offset = ti.Vector([0.0, 0.0])
        self.sync_objects_to_gpu()

    @ti.kernel
    def bake_sdf_grid(self):
        for I in ti.grouped(self.sdf_grid):
            uvw = ti.cast(I, ti.f32) / (ti.cast(self.grid_res, ti.f32) - 1.0)
            pos = self.grid_bounds_min + uvw * self.grid_size
            dist, _ = self.scene_sdf_with_id(pos, 0) 
            self.sdf_grid[I] = dist

    def import_reference_image(self, path):
        print(f"Importing reference image from: {path}")
        if not os.path.exists(path):
            print(f"Error: Image file not found at {path}")
            return

        try:
            img_np = ti.tools.imread(path)
            
            if img_np.dtype == np.uint8:
                img_np = img_np.astype(np.float32) / 255.0
            
            # Ensure RGBA
            h, w = img_np.shape[:2]
            c = 1 if len(img_np.shape) == 2 else img_np.shape[2]
            
            if c == 1: img_np = np.stack([img_np]*3, axis=-1); c = 3
            if c == 3: img_np = np.dstack((img_np, np.ones((h, w), dtype=np.float32)))
            
            img_np = np.ascontiguousarray(img_np)
            # Use ndarray for dynamic allocation after kernel compilation
            self.ref_image_source = ti.Vector.ndarray(4, dtype=ti.f32, shape=(h, w))
            self.ref_image_source.from_numpy(img_np)
            self.ref_image_display = ti.Vector.ndarray(4, dtype=ti.f32, shape=(h, w))
            self.ref_image_display.copy_from(self.ref_image_source)
            self.ref_image_scale = 1.0
            self.ref_image_offset = ti.Vector([0.0, 0.0])
            self.show_ref_image = True
            print(f"Imported reference image: {path}")
            
        except Exception as e:
            print(f"Failed to load image: {e}")

    @ti.kernel
    def _resample_image(self, dest: ti.template(), src: ti.template(), scale: ti.f32, off_x: ti.f32, off_y: ti.f32):
        res = ti.Vector([dest.shape[0], dest.shape[1]])
        for I in ti.grouped(dest):
            # UV in [0, 1]
            uv = (ti.cast(I, ti.f32) + 0.5) / ti.cast(res, ti.f32)
            
            # Transform: Zoom around center (0.5, 0.5)
            center = ti.Vector([0.5, 0.5])
            offset = ti.Vector([off_x, off_y])
            
            uv_src = (uv - center) / scale + center - offset
            
            # Map back to pixel coordinates
            src_idx = ti.cast(uv_src * ti.cast(res, ti.f32), ti.i32)
            
            val = ti.Vector([0.0, 0.0, 0.0, 0.0])
            
            # Bounds check
            if (src_idx.x >= 0) and (src_idx.x < res.x) and \
               (src_idx.y >= 0) and (src_idx.y < res.y):
                val = src[src_idx]
            
            dest[I] = val

    @ti.func
    def _safe_grid_fetch(self, idx):
        val = 100.0
        if (idx >= 0).all() and (idx < self.grid_res).all():
            val = self.sdf_grid[idx]
        return val

    @ti.func
    def sample_sdf_grid(self, p):
        d = 0.0
        # Check bounds with small margin
        if (p.x >= self.grid_bounds_min.x and p.x <= self.grid_bounds_max.x and 
            p.y >= self.grid_bounds_min.y and p.y <= self.grid_bounds_max.y and 
            p.z >= self.grid_bounds_min.z and p.z <= self.grid_bounds_max.z):
            
            uvw = (p - self.grid_bounds_min) / self.grid_size
            grid_pos = uvw * (ti.cast(self.grid_res, ti.f32) - 1.0)
            
            base = ti.floor(grid_pos)
            frac = grid_pos - base
            frac = frac * frac * (3.0 - 2.0 * frac) # Smoothstep for C1 continuity
            base_i = ti.cast(base, ti.i32)
            
            c000 = self._safe_grid_fetch(base_i)
            c100 = self._safe_grid_fetch(base_i + ti.Vector([1, 0, 0]))
            c010 = self._safe_grid_fetch(base_i + ti.Vector([0, 1, 0]))
            c110 = self._safe_grid_fetch(base_i + ti.Vector([1, 1, 0]))
            c001 = self._safe_grid_fetch(base_i + ti.Vector([0, 0, 1]))
            c101 = self._safe_grid_fetch(base_i + ti.Vector([1, 0, 1]))
            c011 = self._safe_grid_fetch(base_i + ti.Vector([0, 1, 1]))
            c111 = self._safe_grid_fetch(base_i + ti.Vector([1, 1, 1]))
            
            c00 = ti.math.mix(c000, c100, frac.x)
            c10 = ti.math.mix(c010, c110, frac.x)
            c01 = ti.math.mix(c001, c101, frac.x)
            c11 = ti.math.mix(c011, c111, frac.x)
            
            c0 = ti.math.mix(c00, c10, frac.y)
            c1 = ti.math.mix(c01, c11, frac.y)
            
            d = ti.math.mix(c0, c1, frac.z)
        else:
            # Distance to bounding box
            center = (self.grid_bounds_min + self.grid_bounds_max) * 0.5
            extent = (self.grid_bounds_max - self.grid_bounds_min) * 0.5
            q = ti.abs(p - center) - extent
            d = ti.Vector([ti.max(q.x, 0.0), ti.max(q.y, 0.0), ti.max(q.z, 0.0)]).norm() + 0.1
        return d

    def _get_layout(self):
        # Dynamic layout calculation
        # Arranges windows in a row at the top with consistent spacing
        gap = 0.01
        y_top = 0.025
        w_std = 0.25
        
        layout = {
            'controls': (gap, y_top, w_std, 0.45),
            'slicing': (gap + w_std + gap, y_top, w_std, 0.25),
            'capture': (gap + 2 * (w_std + gap), y_top, w_std, 0.15)
        }
        if self.has_field:
            layout['field'] = (gap + 3 * (w_std + gap), y_top, w_std, 0.20)
        return layout

    def sync_objects_to_gpu(self):
        self.num_objects[None] = min(len(self.objects), self.max_objects)
        for i in range(self.num_objects[None]):
            obj = self.objects[i]
            c = getattr(obj, 'center', ti.Vector([0.0, 0.0, 0.0]))
            self.obj_buffer[i].center = ti.Vector([c[0], c[1], c[2]])
            if hasattr(obj, 'orientation'):
                self.obj_buffer[i].orientation = ti.Vector([obj.orientation[0], obj.orientation[1], obj.orientation[2], obj.orientation[3]])
            else:
                self.obj_buffer[i].orientation = ti.Vector([0.0, 0.0, 0.0, 1.0])
            
            self.obj_buffer[i].material.color = ti.Vector([obj.material.color[0], obj.material.color[1], obj.material.color[2]])
            self.obj_buffer[i].material.alpha = obj.material.alpha
            self.obj_buffer[i].material.metallic = obj.material.metallic
            self.obj_buffer[i].material.roughness = obj.material.roughness
            self.obj_buffer[i].material.ior = obj.material.ior
            self.obj_buffer[i].material.diffusivity = obj.material.diffusivity
            self.obj_buffer[i].material.emissivity = obj.material.emissivity
            self.obj_buffer[i].material.radiance = ti.Vector([obj.material.radiance[0], obj.material.radiance[1], obj.material.radiance[2]])
            self.obj_buffer[i].is_ref = 1 if isinstance(obj, References) else 0
            
            # CSG Sync
            self.obj_buffer[i].csg_mode = obj.csg_type
            self.obj_buffer[i].csg_k = obj.csg_k
            
            if obj.csg_other:
                aux = obj.csg_other
                aux_c = getattr(aux, 'center', ti.Vector([0.0, 0.0, 0.0]))
                self.obj_buffer[i].aux_center = ti.Vector([aux_c[0], aux_c[1], aux_c[2]])
                if hasattr(aux, 'orientation'):
                     self.obj_buffer[i].aux_orientation = ti.Vector([aux.orientation[0], aux.orientation[1], aux.orientation[2], aux.orientation[3]])
                else:
                     self.obj_buffer[i].aux_orientation = ti.Vector([0.0, 0.0, 0.0, 1.0])
                
                aux_name = aux.__class__.__name__
                if aux_name == 'Box':
                    self.obj_buffer[i].aux_type_id = 0
                    self.obj_buffer[i].aux_params = ti.Vector([aux.bounds.x, aux.bounds.y, aux.bounds.z, 0.0])
                elif aux_name == 'Sphere':
                    self.obj_buffer[i].aux_type_id = 1
                    self.obj_buffer[i].aux_params = ti.Vector([aux.radius, 0.0, 0.0, 0.0])
                elif aux_name == 'Gyroid':
                    self.obj_buffer[i].aux_type_id = 3
                    self.obj_buffer[i].aux_params = ti.Vector([aux.period, aux.thickness, float(aux.lattice_type), float(aux.coord_type)])
                elif aux_name == 'SchwarzP':
                    self.obj_buffer[i].aux_type_id = 4
                    self.obj_buffer[i].aux_params = ti.Vector([aux.period, aux.thickness, float(aux.lattice_type), float(aux.coord_type)])
                elif aux_name == 'SchwarzD':
                    self.obj_buffer[i].aux_type_id = 5
                    self.obj_buffer[i].aux_params = ti.Vector([aux.period, aux.thickness, float(aux.lattice_type), float(aux.coord_type)])
                elif aux_name == 'GridLattice':
                    self.obj_buffer[i].aux_type_id = 6
                    self.obj_buffer[i].aux_params = ti.Vector([aux.period, aux.thickness, float(aux.grid_type_id), float(aux.coord_type)])
                elif aux_name == 'Lidinoid':
                    self.obj_buffer[i].aux_type_id = 7
                    self.obj_buffer[i].aux_params = ti.Vector([aux.period, aux.thickness, float(aux.lattice_type), float(aux.coord_type)])
                elif aux_name == 'Neovius':
                    self.obj_buffer[i].aux_type_id = 8
                    self.obj_buffer[i].aux_params = ti.Vector([aux.period, aux.thickness, float(aux.lattice_type), float(aux.coord_type)])
            
            name = obj.__class__.__name__
            if name == 'Box':
                self.obj_buffer[i].type_id = 0
                self.obj_buffer[i].params = ti.Vector([obj.bounds.x, obj.bounds.y, obj.bounds.z, 0.0])
            elif name == 'Sphere':
                self.obj_buffer[i].type_id = 1
                self.obj_buffer[i].params = ti.Vector([obj.radius, 0.0, 0.0, 0.0])
            elif name == 'Cylinder':
                self.obj_buffer[i].type_id = 2
                self.obj_buffer[i].params = ti.Vector([obj.radius, obj.height, 0.0, 0.0])
            elif name == 'Gyroid':
                self.obj_buffer[i].type_id = 3
                self.obj_buffer[i].params = ti.Vector([obj.period, obj.thickness, float(obj.lattice_type), float(obj.coord_type)])
            elif name == 'SchwarzP':
                self.obj_buffer[i].type_id = 4
                self.obj_buffer[i].params = ti.Vector([obj.period, obj.thickness, float(obj.lattice_type), float(obj.coord_type)])
            elif name == 'SchwarzD':
                self.obj_buffer[i].type_id = 5
                self.obj_buffer[i].params = ti.Vector([obj.period, obj.thickness, float(obj.lattice_type), float(obj.coord_type)])
            elif name == 'GridLattice':
                self.obj_buffer[i].type_id = 6
                self.obj_buffer[i].params = ti.Vector([obj.period, obj.thickness, float(obj.grid_type_id), float(obj.coord_type)])
            elif name == 'Lidinoid':
                self.obj_buffer[i].type_id = 7
                self.obj_buffer[i].params = ti.Vector([obj.period, obj.thickness, float(obj.lattice_type), float(obj.coord_type)])
            elif name == 'Neovius':
                self.obj_buffer[i].type_id = 8
                self.obj_buffer[i].params = ti.Vector([obj.period, obj.thickness, float(obj.lattice_type), float(obj.coord_type)])
            elif name == 'Torus':
                self.obj_buffer[i].type_id = 9
                self.obj_buffer[i].params = ti.Vector([obj.tx, obj.ty, 0.0, 0.0])
            elif name == 'Capsule':
                self.obj_buffer[i].type_id = 10
                self.obj_buffer[i].params = ti.Vector([obj.height, obj.radius, 0.0, 0.0])
            elif name == 'Cone':
                self.obj_buffer[i].type_id = 11
                self.obj_buffer[i].params = ti.Vector([obj.r1, obj.r2, obj.h, 0.0])
            elif name == 'Helix':
                self.obj_buffer[i].type_id = 12
                self.obj_buffer[i].params = ti.Vector([obj.radius, obj.height, obj.pitch, obj.thickness])
            elif name == 'Pyramid':
                self.obj_buffer[i].type_id = 13
                self.obj_buffer[i].params = ti.Vector([obj.h, obj.base, 0.0, 0.0])
            else:
                # Default or fallback
                self.obj_buffer[i].type_id = -1
                self.obj_buffer[i].params = ti.Vector([0.0, 0.0, 0.0, 0.0])

    def _prepare_point_clouds(self):
        if not self.point_clouds:
            return

        total_particles = 0
        for pc in self.point_clouds:
            _, _, count = pc.get_active_particles()
            total_particles += count

        if total_particles > 0:
            self.particle_vertices = ti.Vector.field(3, dtype=ti.f32, shape=total_particles)
            self.particle_colors = ti.Vector.field(3, dtype=ti.f32, shape=total_particles)
            
            offset = 0
            for pc in self.point_clouds:
                points, colors, count = pc.get_active_particles()
                if points is not None and count > 0:
                    self._copy_particles(self.particle_vertices, self.particle_colors, points, colors, offset, count)
                    offset += count

    @ti.kernel
    def _copy_particles(self, dest_pos: ti.template(), dest_col: ti.template(), src_pos: ti.template(), src_col: ti.template(), offset: ti.i32, count: ti.i32):
        for i in range(count):
            dest_pos[offset + i] = src_pos[i]
            dest_col[offset + i] = src_col[i]

    def _build_bvh(self):
        """O(N log N) BVH Construction using Axis-Median Splitting"""
        if not self.objects:
            self.num_bvh_nodes = 0
            self.root_idx[None] = -1
            return

        obj_aabbs = []
        for i, obj in enumerate(self.objects):
            # Ensure we use consistent bounding logic
            c = getattr(obj, 'center', ti.Vector([0.0, 0.0, 0.0]))
            b = obj.bounds if hasattr(obj, 'bounds') else (ti.Vector([obj.radius, obj.radius, obj.radius]) if hasattr(obj, 'radius') else ti.Vector([0.0, 0.0, 0.0]))
            obj_aabbs.append({'min': c - b, 'max': c + b, 'id': i})

        # Clear and rebuild
        self.temp_nodes = [] 
        root_idx = self._build_bvh_recursive(obj_aabbs)
        self.root_idx[None] = root_idx
        
        # Flatten to Taichi fields
        self.num_bvh_nodes = len(self.temp_nodes)
        for i, node in enumerate(self.temp_nodes):
            self.bvh_min[i] = node['min']
            self.bvh_max[i] = node['max']
            self.bvh_left[i] = node['left']
            self.bvh_right[i] = node['right']
            self.bvh_obj_id[i] = node['id']

    def _build_bvh_recursive(self, items):
        if not items:
            return -1
            
        n = len(items)
        # Calculate Bounding Box of all items in this branch
        b_min = ti.Vector([min(i['min'].x for i in items), min(i['min'].y for i in items), min(i['min'].z for i in items)])
        b_max = ti.Vector([max(i['max'].x for i in items), max(i['max'].y for i in items), max(i['max'].z for i in items)])

        if n == 1:
            # Create Leaf
            node = {'min': b_min, 'max': b_max, 'left': -1, 'right': -1, 'id': items[0]['id']}
            self.temp_nodes.append(node)
            return len(self.temp_nodes) - 1

        # Optimization: Split along the longest axis to keep nodes cubic (minimizes overlap)
        extent = b_max - b_min
        axis = 0
        if extent.y > extent.x and extent.y > extent.z: axis = 1
        elif extent.z > extent.x: axis = 2
        
        items.sort(key=lambda x: x['min'][axis])
        mid = n // 2

        curr_idx = len(self.temp_nodes)
        self.temp_nodes.append({}) # Placeholder
        
        # Recurse
        left_child = self._build_bvh_recursive(items[:mid])
        right_child = self._build_bvh_recursive(items[mid:])

        # Create Internal Node
        self.temp_nodes[curr_idx] = {'min': b_min, 'max': b_max, 'left': left_child, 'right': right_child, 'id': -1}
        return curr_idx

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
            self.active_theme_diffuse = ti.Vector(t.get('diffuse', [1.0, 1.0, 1.0]))
            self.active_theme_specular = ti.Vector(t.get('specular', [1.0, 1.0, 1.0]))
            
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
        
        layout = self._get_layout()
        
        # Check all windows in layout
        for name, (x, y, w, h) in layout.items():
            # Only check visible windows (Video/Capture might be conditional, but here we check all defined)
            # Note: Capture window is always drawn if show_controls is True in current logic
            if (x <= mx <= x + w) and (y <= my_from_top <= y + h):
                return True
            
        return False

    def show_loading(self, message="Loading...", progress=None):
        self.canvas.set_background_color((0.1, 0.1, 0.1))
        gui = self.window.get_gui()
        
        # Center the loading window
        w_w, w_h = 0.5, 0.2
        w_x, w_y = (1.0 - w_w) / 2, (1.0 - w_h) / 2
        
        with gui.sub_window("System Status", w_x, w_y, w_w, w_h) as w:
            w.text(message)
            if progress is not None:
                # Visual Progress Bar
                bar_len = 25
                filled = int(progress * bar_len)
                bar = "[" + "=" * filled + " " * (bar_len - filled) + "]"
                w.text(f"{bar} {int(progress * 100)}%")
        
        self.window.show()

    def precompile(self):
        """
        Triggers compilation of kernels with a loading screen update.
        """
        active_camera = self.camera
        
        # Prepare arguments (Logic duplicated from render to ensure consistency)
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
            bv_bbox_color = self.active_theme_bbox
            bv_floor_color = self.active_theme_floor

        pixel_stride = 1 

        # Step 1: Visibility
        self.show_loading("Compiling Visibility Kernel...", 0.1)
        self.render_visibility(active_camera.pos, active_camera.target, self.oob_mode, has_bv, bv_center, bv_bounds, pixel_stride, self.quality[None], self.show_references[None], ti.Vector([0.0, 0.0]), 0, 0.0, 10.0)
        
        # Step 2: Shading
        self.show_loading("Compiling Shading Kernel...", 0.5)
        self.render_shading(active_camera.pos, active_camera.target, self.show_bbox, self.show_floor, has_bv, bv_center, bv_bounds, bv_shape, bv_bbox_color, bv_floor_color, bv_thickness, bv_bbox_alpha, bv_floor_alpha, self.active_theme_bg, self.active_theme_slice_in, self.active_theme_slice_out, self.active_theme_diffuse, self.active_theme_specular, self.use_gradient, self.slice_sdf_density, pixel_stride, self.quality[None], self.show_references[None], ti.Vector([0.0, 0.0]), 0, 0.0, 10.0)
        
        self.show_loading("Compilation Complete!", 1.0)
        self.is_initialized = True

    @ti.func
    def quat_inv(self, q):
        return ti.Vector([-q[0], -q[1], -q[2], q[3]])

    @ti.func
    def rotate_vector(self, v, q):
        q_xyz = ti.Vector([q[0], q[1], q[2]])
        uv = q_xyz.cross(v)
        uuv = q_xyz.cross(uv)
        return v + 2.0 * (q[3] * uv + uuv)

    @ti.func
    def evaluate_primitive(self, type_id, p, center, orientation, params):
        p_rel = p - center
        p_local = self.rotate_vector(p_rel, self.quat_inv(orientation))
        dist = 1e10
        
        # --- Field Logic ---
        field_val = 0.0
        if ti.static(self.has_field):
            if self.enable_field_influence[None]:
                field_val = self.field_obj.sample(p)

        # Decode params.z (Lattice Mode)
        # < 10: Static
        # 10-19: Field Thickness (Multiplier)
        # 20-29: Field Type (Blend Skeletal/Sheet)
        l_mode = params.z
        thickness_mult = 1.0
        type_blend = -1.0 # < 0 means no blending

        if l_mode >= 19.5: # 20+
            l_mode -= 20.0
            if ti.static(self.has_field) and self.enable_field_influence[None]:
                type_blend = ti.math.clamp(field_val, 0.0, 1.0)
        elif l_mode >= 9.5: # 10+
            l_mode -= 10.0
            if ti.static(self.has_field) and self.enable_field_influence[None]:
                thickness_mult = ti.math.clamp(field_val, 0.1, 2.0)
        
        if type_id == 0: # Box
            bounds = ti.Vector([params.x, params.y, params.z])
            q = ti.abs(p_local) - bounds
            dist = ti.Vector([ti.max(q.x, 0), ti.max(q.y, 0), ti.max(q.z, 0)]).norm() + ti.min(ti.max(q.x, ti.max(q.y, q.z)), 0.0)
        elif type_id == 1: # Sphere
            dist = p_local.norm() - params.x
        elif type_id == 2: # Cylinder
            radius = params.x
            height = params.y
            d = ti.abs(ti.Vector([ti.Vector([p_local.x, p_local.z]).norm(), p_local.y])) - ti.Vector([radius, height * 0.5])
            dist = ti.min(ti.max(d.x, d.y), 0.0) + ti.Vector([ti.max(d.x, 0.0), ti.max(d.y, 0.0)]).norm()
        elif type_id == 3: # Gyroid
            period = params.x
            thickness = params.y * thickness_mult
            l_type = l_mode # 0: Skeletal, 1: Sheet
            c_type = int(params.w)
            if c_type == 1:
                r = ti.Vector([p_local.x, p_local.z]).norm()
                theta = ti.atan2(p_local.z, p_local.x)
                p_local = ti.Vector([r, theta, p_local.y])
            elif c_type == 2:
                r = p_local.norm()
                theta = ti.atan2(p_local.z, p_local.x)
                phi = ti.acos(p_local.y / (r + 1e-6))
                p_local = ti.Vector([r, theta, phi])
            freq = 2.0 * ti.math.pi / period
            sp = p_local * freq
            val = ti.sin(sp.x) * ti.cos(sp.y) + ti.sin(sp.y) * ti.cos(sp.z) + ti.sin(sp.z) * ti.cos(sp.x)
            
            d_val = val
            if type_blend >= 0.0:
                # Blend between Skeletal (abs) and Sheet (raw)
                d_val = ti.math.mix(ti.abs(val) - thickness, val - thickness, type_blend)
            else:
                if l_type < 0.5: d_val = ti.abs(val) - thickness
                else: d_val = val - thickness
            dist = 0.5 * d_val / freq
        elif type_id == 4: # SchwarzP
            period = params.x
            thickness = params.y * thickness_mult
            l_type = l_mode
            c_type = int(params.w)
            if c_type == 1:
                r = ti.Vector([p_local.x, p_local.z]).norm()
                theta = ti.atan2(p_local.z, p_local.x)
                p_local = ti.Vector([r, theta, p_local.y])
            elif c_type == 2:
                r = p_local.norm()
                theta = ti.atan2(p_local.z, p_local.x)
                phi = ti.acos(p_local.y / (r + 1e-6))
                p_local = ti.Vector([r, theta, phi])
            freq = 2.0 * ti.math.pi / period
            sp = p_local * freq
            val = ti.cos(sp.x) + ti.cos(sp.y) + ti.cos(sp.z)
            d_val = val
            if type_blend >= 0.0:
                d_val = ti.math.mix(ti.abs(val) - thickness, val - thickness, type_blend)
            else:
                if l_type < 0.5: d_val = ti.abs(val) - thickness
                else: d_val = val - thickness
            dist = 0.5 * d_val / freq
        elif type_id == 5: # SchwarzD
            period = params.x
            thickness = params.y * thickness_mult
            l_type = l_mode
            c_type = int(params.w)
            if c_type == 1:
                r = ti.Vector([p_local.x, p_local.z]).norm()
                theta = ti.atan2(p_local.z, p_local.x)
                p_local = ti.Vector([r, theta, p_local.y])
            elif c_type == 2:
                r = p_local.norm()
                theta = ti.atan2(p_local.z, p_local.x)
                phi = ti.acos(p_local.y / (r + 1e-6))
                p_local = ti.Vector([r, theta, phi])
            freq = 2.0 * ti.math.pi / period
            sp = p_local * freq
            val = ti.sin(sp.x) * ti.sin(sp.y) * ti.sin(sp.z) + ti.sin(sp.x) * ti.cos(sp.y) * ti.cos(sp.z) + ti.cos(sp.x) * ti.sin(sp.y) * ti.cos(sp.z) + ti.cos(sp.x) * ti.cos(sp.y) * ti.sin(sp.z)
            d_val = val
            if type_blend >= 0.0:
                d_val = ti.math.mix(ti.abs(val) - thickness, val - thickness, type_blend)
            else:
                if l_type < 0.5: d_val = ti.abs(val) - thickness
                else: d_val = val - thickness
            dist = 0.5 * d_val / freq
        elif type_id == 6: # GridLattice
            period = params.x
            thickness = params.y * thickness_mult
            grid_type = int(l_mode)
            c_type = int(params.w)
            if c_type == 1:
                r = ti.Vector([p_local.x, p_local.z]).norm()
                theta = ti.atan2(p_local.z, p_local.x)
                p_local = ti.Vector([r, theta, p_local.y])
            elif c_type == 2:
                r = p_local.norm()
                theta = ti.atan2(p_local.z, p_local.x)
                phi = ti.acos(p_local.y / (r + 1e-6))
                p_local = ti.Vector([r, theta, phi])
            
            q = (ti.math.fract(p_local / period + 0.5) - 0.5) * period
            qa = ti.abs(q)
            dist = 1e10
            
            if grid_type == 0 or grid_type == 2: # Orthogonal
                dist = ti.min(dist, ti.min(ti.Vector([qa.y, qa.z]).norm(), ti.min(ti.Vector([qa.x, qa.z]).norm(), ti.Vector([qa.x, qa.y]).norm())))
            
            if grid_type == 1 or grid_type == 2: # Diagonal
                corner = ti.Vector([0.5, 0.5, 0.5]) * period
                h = ti.math.clamp(qa.dot(corner) / corner.dot(corner), 0.0, 1.0)
                dist = ti.min(dist, (qa - corner * h).norm())
                
            dist -= thickness
        elif type_id == 7: # Lidinoid
            period = params.x
            thickness = params.y * thickness_mult
            l_type = l_mode
            c_type = int(params.w)
            if c_type == 1:
                r = ti.Vector([p_local.x, p_local.z]).norm()
                theta = ti.atan2(p_local.z, p_local.x)
                p_local = ti.Vector([r, theta, p_local.y])
            elif c_type == 2:
                r = p_local.norm()
                theta = ti.atan2(p_local.z, p_local.x)
                phi = ti.acos(p_local.y / (r + 1e-6))
                p_local = ti.Vector([r, theta, phi])
            freq = 2.0 * ti.math.pi / period
            sp = p_local * freq
            sx, sy, sz = ti.sin(sp.x), ti.sin(sp.y), ti.sin(sp.z)
            cx, cy, cz = ti.cos(sp.x), ti.cos(sp.y), ti.cos(sp.z)
            c2x, c2y, c2z = ti.cos(2.0*sp.x), ti.cos(2.0*sp.y), ti.cos(2.0*sp.z)
            val = 0.5 * (sx*cy*cz + cx*sy*cz + cx*cy*sz) - 0.5 * (c2x*c2y + c2y*c2z + c2z*c2x)
            d_val = val
            if type_blend >= 0.0:
                d_val = ti.math.mix(ti.abs(val) - thickness, val - thickness, type_blend)
            else:
                if l_type < 0.5: d_val = ti.abs(val) - thickness
                else: d_val = val - thickness
            dist = 0.5 * d_val / freq
        elif type_id == 8: # Neovius
            period = params.x
            thickness = params.y * thickness_mult
            l_type = l_mode
            c_type = int(params.w)
            if c_type == 1:
                r = ti.Vector([p_local.x, p_local.z]).norm()
                theta = ti.atan2(p_local.z, p_local.x)
                p_local = ti.Vector([r, theta, p_local.y])
            elif c_type == 2:
                r = p_local.norm()
                theta = ti.atan2(p_local.z, p_local.x)
                phi = ti.acos(p_local.y / (r + 1e-6))
                p_local = ti.Vector([r, theta, phi])
            freq = 2.0 * ti.math.pi / period
            sp = p_local * freq
            cx, cy, cz = ti.cos(sp.x), ti.cos(sp.y), ti.cos(sp.z)
            val = 3.0 * (cx + cy + cz) + 4.0 * cx * cy * cz
            d_val = val
            if type_blend >= 0.0:
                d_val = ti.math.mix(ti.abs(val) - thickness, val - thickness, type_blend)
            else:
                if l_type < 0.5: d_val = ti.abs(val) - thickness
                else: d_val = val - thickness
            dist = 0.25 * d_val / freq
        elif type_id == 9: # Torus
            tx = params.x
            ty = params.y
            q = ti.math.vec2(ti.math.vec2(p_local.x, p_local.z).norm() - tx, p_local.y)
            dist = q.norm() - ty
        elif type_id == 10: # Capsule
            height = params.x
            radius = params.y
            a = ti.Vector([0.0, -height * 0.5, 0.0])
            b = ti.Vector([0.0, height * 0.5, 0.0])
            pa = p_local - a
            ba = b - a
            h = ti.math.clamp(pa.dot(ba) / (ba.dot(ba) + 1e-8), 0.0, 1.0)
            dist = (pa - ba * h).norm() - radius
        elif type_id == 11: # Cone
            r1 = params.x
            r2 = params.y
            h = params.z
            q = ti.Vector([ti.Vector([p_local.x, p_local.z]).norm(), p_local.y])
            k1 = ti.Vector([r2, h * 0.5])
            k2 = ti.Vector([r2 - r1, 2.0 * h * 0.5])
            ca = ti.Vector([q.x - ti.min(q.x, r1 if q.y < 0.0 else r2), ti.abs(q.y) - h * 0.5])
            cb = q - k1 + k2 * ti.math.clamp( (k1 - q).dot(k2) / k2.dot(k2), 0.0, 1.0 )
            s = -1.0 if (cb.x < 0.0 and ca.y < 0.0) else 1.0
            dist = s * ti.sqrt(ti.min(ca.norm_sqr(), cb.norm_sqr()))
        elif type_id == 12: # Helix
            radius = params.x
            height = params.y
            pitch = params.z
            thickness = params.w
            d_clip = ti.abs(p_local.y) - height * 0.5
            angle = ti.atan2(p_local.z, p_local.x)
            len_xz = ti.Vector([p_local.x, p_local.z]).norm()
            val = p_local.y / pitch - angle / (2.0 * 3.14159)
            k = ti.floor(val + 0.5)
            y_dist = p_local.y - (angle + k * 2.0 * 3.14159) * pitch / (2.0 * 3.14159)
            d_helix = ti.Vector([len_xz - radius, y_dist]).norm() - thickness
            dist = ti.max(d_helix, d_clip)
        elif type_id == 13: # Pyramid
            h = params.x
            base = params.y
            py = p_local.y + h * 0.5
            d_base = -py
            n = ti.Vector([h, base, 0.0]).normalized()
            px = ti.abs(p_local.x)
            pz = ti.abs(p_local.z)
            if pz > px:
                tmp = px; px = pz; pz = tmp
            px -= base
            pz -= base
            d_side = (px * n.x + py * n.y - base * n.x)
            d_top = py - h
            dist = ti.max(d_base, ti.max(d_side, d_top))

        return dist

    @ti.func
    def evaluate_single_sdf(self, obj_idx, p):
        obj = self.obj_buffer[obj_idx]
        d1 = self.evaluate_primitive(obj.type_id, p, obj.center, obj.orientation, obj.params)
        
        if obj.csg_mode != 0:
            d2 = self.evaluate_primitive(obj.aux_type_id, p, obj.aux_center, obj.aux_orientation, obj.aux_params)
            k = obj.csg_k
            if obj.csg_mode == 1: # Union
                h = ti.math.clamp(0.5 + 0.5 * (d2 - d1) / k, 0.0, 1.0) if k > 0 else 0.0
                if k > 0: d1 = ti.math.mix(d2, d1, h) - k * h * (1.0 - h)
                else: d1 = ti.min(d1, d2)
            elif obj.csg_mode == 2: # Subtraction
                if k > 0:
                    h = ti.math.clamp(0.5 - 0.5 * (d1 + d2) / k, 0.0, 1.0)
                    d1 = ti.math.mix(d1, -d2, h) + k * h * (1.0 - h)
                else:
                    d1 = ti.max(d1, -d2)
            elif obj.csg_mode == 3: # Intersection
                if k > 0:
                    h = ti.math.clamp(0.5 - 0.5 * (d2 - d1) / k, 0.0, 1.0)
                    d1 = ti.math.mix(d2, d1, h) + k * h * (1.0 - h)
                else:
                    d1 = ti.max(d1, d2)
        return d1

    @ti.func
    def get_object_sdf(self, obj_idx: ti.i32, p: ti.math.vec3):
        d = 0.0
        for i in ti.static(range(len(self.objects))):
            if i == obj_idx:
                d = self.objects[i].SDF(p)
        return d

    @ti.func
    def get_object_material(self, obj_idx: ti.i32, p: ti.math.vec3):
        return self.obj_buffer[obj_idx].material

    @ti.func
    def eval_sdf_by_id(self, idx: ti.i32, p: ti.math.vec3):
        d = 1e10
        # Fast path for data-oriented primitives
        type_id = self.obj_buffer[idx].type_id
        if type_id != -1:
             d = self.evaluate_single_sdf(idx, p)
        else:
             # Slow path for complex objects (Splines, Meshes, Deep CSG)
             for i in ti.static(range(len(self.objects))):
                 if i == idx:
                     d = self.objects[i].SDF(p)
        return d

    @ti.func
    def scene_sdf_with_id(self, p, show_refs: ti.i32):
        """
        Optimized BVH Traversal.
        Reduced stack size to 24 to lower register pressure and increase occupancy.
        """
        min_dist = 1e10
        target_id = -1
        
        # Use simple loop for small counts to avoid stack overhead entirely
        if ti.static(len(self.objects) < 8):
            for i in ti.static(range(len(self.objects))):
                # Prefetch is_ref to avoid branch divergence later if possible
                is_ref = self.obj_buffer[i].is_ref
                if show_refs or is_ref == 0:
                    d = self.eval_sdf_by_id(i, p)
                    if d < min_dist:
                        min_dist = d
                        target_id = i
        else:
            # OPTIMIZATION: Reduced stack size from 32 to 24. 
            # 2^24 is enough depth for virtually any scene this engine handles.
            # This frees up registers for the heavy math in evaluate_primitive.
            stack = ti.Vector([0] * 24) 
            stack_ptr = 1
            stack[0] = self.root_idx[None]
            
            while stack_ptr > 0:
                stack_ptr -= 1
                node_idx = stack[stack_ptr]
                
                if node_idx != -1:
                    mn = self.bvh_min[node_idx]
                    mx = self.bvh_max[node_idx]
                    
                    # Fast AABB Distance
                    center = (mn + mx) * 0.5
                    extent = (mx - mn) * 0.5
                    q = ti.abs(p - center) - extent
                    d_box = ti.Vector([ti.max(q.x, 0.0), ti.max(q.y, 0.0), ti.max(q.z, 0.0)]).norm()
                    
                    if d_box < min_dist:
                        obj_id = self.bvh_obj_id[node_idx]
                        if obj_id != -1:
                            if show_refs or self.obj_buffer[obj_id].is_ref == 0:
                                d = self.eval_sdf_by_id(obj_id, p)
                                if d < min_dist:
                                    min_dist = d
                                    target_id = obj_id
                        else:
                            # Heuristic: Push further node first (standard optimization)
                            # Here we just push standard order as heuristics require expensive sorting
                            l = self.bvh_left[node_idx]
                            r = self.bvh_right[node_idx]
                            
                            # Safety check for stack overflow, though unlikely with 24
                            if stack_ptr < 22:
                                stack[stack_ptr] = r
                                stack[stack_ptr+1] = l
                                stack_ptr += 2
                    
        return min_dist, target_id

    @ti.func
    def apply_slicing(self, d, p):
        for i in range(self.num_slices):
            state = self.slice_state[i]
            if state != 0:
                plane = self.slice_data[i]
                n = ti.Vector([plane.x, plane.y, plane.z])
                dist = plane.w
                
                plane_d = p.dot(n) - dist
                if state == 1: # Normal
                    d = ti.max(d, plane_d)
                elif state == 2: # Reverse
                    d = ti.max(d, -plane_d)
                elif state == 3: # Cut
                    d = ti.max(d, ti.abs(plane_d) - 0.025)
        return d

    # --- OPTIMIZATION: Optimized Normal Calculation ---
    @ti.func
    def get_normal_optimized(self, p, obj_idx: ti.i32):
        h = 0.0005
        # Optimization: Parallel computation hint (Taichi compiler often unrolls this)
        k = ti.Matrix([[1.0, -1.0, -1.0], [-1.0, -1.0, 1.0], [-1.0, 1.0, -1.0], [1.0, 1.0, 1.0]])
        
        d0 = self.apply_slicing(self.get_object_sdf(obj_idx, p + ti.Vector([k[0,0], k[0,1], k[0,2]]) * h), p)
        d1 = self.apply_slicing(self.get_object_sdf(obj_idx, p + ti.Vector([k[1,0], k[1,1], k[1,2]]) * h), p)
        d2 = self.apply_slicing(self.get_object_sdf(obj_idx, p + ti.Vector([k[2,0], k[2,1], k[2,2]]) * h), p)
        d3 = self.apply_slicing(self.get_object_sdf(obj_idx, p + ti.Vector([k[3,0], k[3,1], k[3,2]]) * h), p)
        
        n = ti.Vector([k[0,0], k[0,1], k[0,2]]) * d0 + \
            ti.Vector([k[1,0], k[1,1], k[1,2]]) * d1 + \
            ti.Vector([k[2,0], k[2,1], k[2,2]]) * d2 + \
            ti.Vector([k[3,0], k[3,1], k[3,2]]) * d3
            
        return n.normalized()

    @ti.func
    def intersect_aabb(self, ro, rd, box_min, box_max):
        t_min = -1e10
        t_max = 1e10
        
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
    def get_scene_bounds(self, has_bv, bv_center, bv_bounds):
        mn = ti.Vector([1e10, 1e10, 1e10])
        mx = ti.Vector([-1e10, -1e10, -1e10])
        found = 0
        
        if has_bv:
            mn = ti.min(mn, bv_center - bv_bounds)
            mx = ti.max(mx, bv_center + bv_bounds)
            found = 1
            
        if self.num_bvh_nodes > 0:
            root = self.root_idx[None]
            if root != -1:
                mn = ti.min(mn, self.bvh_min[root])
                mx = ti.max(mx, self.bvh_max[root])
                found = 1
        
        if found == 0:
            mn = ti.Vector([-100.0, -100.0, -100.0])
            mx = ti.Vector([100.0, 100.0, 100.0])
            
        return mn - 5.0, mx + 5.0

    @ti.func
    def render_field_volume(self, ro, rd, t_max):
        acc_col = ti.Vector([0.0, 0.0, 0.0])
        acc_alpha = 0.0
        
        if ti.static(self.has_field):
            if self.show_field_volumetric[None]:
                # Intersect Box
                b_min = self.field_obj.bounds_min
                b_max = self.field_obj.bounds_max
                t_enter, t_exit = self.intersect_aabb(ro, rd, b_min, b_max)
                
                t_start = ti.max(0.0, t_enter)
                t_end = ti.min(t_max, t_exit)
                
                if t_start < t_end:
                    # Adaptive step size based on field resolution
                    step_size = self.field_obj.grid_size[0] * 0.5
                    num_steps = 128
                    
                    t = t_start
                    for _ in range(num_steps):
                        if t >= t_end: break
                        
                        p = ro + rd * t
                        val = self.field_obj.sample(p)
                        
                        if val > 0.05:
                            density = val * self.field_viz_density[None]
                            
                            # Heatmap color
                            c_low = ti.Vector([0.0, 0.0, 1.0])
                            c_mid = ti.Vector([0.0, 1.0, 0.0])
                            c_high = ti.Vector([1.0, 0.0, 0.0])
                            t_val = ti.math.clamp(val, 0.0, 2.0)
                            col = ti.Vector([0.0, 0.0, 0.0])
                            if t_val < 1.0:
                                col = ti.math.mix(c_low, c_mid, t_val)
                            else:
                                col = ti.math.mix(c_mid, c_high, t_val - 1.0)
                            
                            a = 1.0 - ti.exp(-density * step_size)
                            
                            acc_col += col * a * (1.0 - acc_alpha)
                            acc_alpha += a * (1.0 - acc_alpha)
                            
                            if acc_alpha > 0.98: break
                            
                        t += step_size
                        
        return acc_col, acc_alpha

    @ti.func
    def rand_hash2(self, i, j, frame):
        p = ti.Vector([i, j, frame])
        x = ti.sin(p.dot(ti.Vector([12.9898, 78.233, 0.535]))) * 43758.5453
        y = ti.sin(p.dot(ti.Vector([39.346, 11.135, 0.867]))) * 43758.5453
        return ti.Vector([x - ti.floor(x), y - ti.floor(y)])

    @ti.func
    def get_camera_ray(self, i, j, cam_pos, cam_target, jitter, aperture, focus_dist, frame_idx):
        uv = ti.Vector([(i - 0.5 * self.res[0] + jitter.x) / self.res[1], (j - 0.5 * self.res[1] + jitter.y) / self.res[1]])
        fwd = (cam_target - cam_pos).normalized()
        right = fwd.cross(ti.Vector([0, 1, 0])).normalized()
        up = right.cross(fwd)
        rd_pinhole = (uv.x * right + uv.y * up + 1.5 * fwd).normalized()
        ro = cam_pos
        rd = rd_pinhole

        if aperture > 0.0:
            ft = focus_dist / rd_pinhole.dot(fwd)
            p_focus = ro + rd_pinhole * ft
            rnd = self.rand_hash2(i, j, frame_idx)
            r = aperture * ti.sqrt(rnd.x)
            theta = rnd.y * 2.0 * 3.14159
            lens_offset = ti.Vector([r * ti.cos(theta), r * ti.sin(theta)])
            ro_new = ro + right * lens_offset.x + up * lens_offset.y
            rd_new = (p_focus - ro_new).normalized()
            ro = ro_new
            rd = rd_new
            
        return ro, rd

    # --- PASS 1: VISIBILITY KERNEL (Lean & Fast) ---
    @ti.kernel
    def render_visibility(self, 
                       cam_pos: ti.types.vector(3, ti.f32), 
                       cam_target: ti.types.vector(3, ti.f32),
                       oob_mode: ti.i32,
                       has_bv: ti.i32, bv_center: ti.types.vector(3, ti.f32), bv_bounds: ti.types.vector(3, ti.f32),
                       pixel_stride: ti.i32, quality: ti.i32, show_refs: ti.i32, jitter: ti.types.vector(2, ti.f32), frame_idx: ti.i32, aperture: ti.f32, focus_dist: ti.f32):
        
        # OPTIMIZATION: Over-relaxation factor
        omega = 1.3 

        for i, j in self.vis_id:
            # Skip pixels based on stride
            if (i % pixel_stride == 0) and (j % pixel_stride == 0):
                ro, rd = self.get_camera_ray(i, j, cam_pos, cam_target, jitter, aperture, focus_dist, frame_idx)

                # Optimization: Limit steps based on movement
                max_steps = 128
                if pixel_stride > 1: max_steps = 64 # Faster when moving
                elif quality == 2: max_steps = 256

                scene_mn, scene_mx = self.get_scene_bounds(has_bv, bv_center, bv_bounds)
                t_enter, t_exit = self.intersect_aabb(ro, rd, scene_mn, scene_mx)

                d_total = ti.max(0.0, t_enter)
                hit_id = -1
                
                # Pre-calculate flags to avoid field lookups in loop
                use_cache = self.use_sdf_cache[None]

                if t_enter <= t_exit:
                    prev_d = 1e20
                    for step in range(max_steps):
                        p = ro + rd * d_total
                        d = 0.0
                        obj_id = -1
                        
                        if use_cache:
                            d = self.sample_sdf_grid(p)
                        else:
                            d, obj_id = self.scene_sdf_with_id(p, show_refs)
                        
                        # Apply slicing inline to avoid function overhead if possible, 
                        # but keeping function for maintainability
                        d = self.apply_slicing(d, p)
                        
                        # Hit condition
                        if ti.abs(d) < 0.001:
                            if use_cache:
                                _, hit_id = self.scene_sdf_with_id(p, show_refs)
                            else:
                                hit_id = obj_id
                            break
                        
                        # OPTIMIZATION: Over-Relaxation logic
                        # If we are getting closer, step faster. If we overshot (d increased), fall back.
                        step_dist = d * omega
                        d_total += step_dist
                        
                        if d_total > t_exit or d_total > 5000.0: break
                
                # Write to G-Buffer
                self.vis_id[i, j] = hit_id
                self.vis_depth[i, j] = d_total

    # --- PASS 2: SHADING KERNEL (Heavy but Sparse) ---
    @ti.kernel
    def render_shading(self, 
                       cam_pos: ti.types.vector(3, ti.f32), 
                       cam_target: ti.types.vector(3, ti.f32),
                       show_bbox: ti.i32, show_floor: ti.i32,
                       has_bv: ti.i32, bv_center: ti.types.vector(3, ti.f32), bv_bounds: ti.types.vector(3, ti.f32), bv_shape: ti.i32,
                       bv_bbox_color: ti.types.vector(3, ti.f32), bv_floor_color: ti.types.vector(3, ti.f32), bv_thickness: ti.f32,
                       bv_bbox_alpha: ti.f32, bv_floor_alpha: ti.f32,
                       bg_color: ti.types.vector(3, ti.f32), slice_color_in: ti.types.vector(3, ti.f32), slice_color_out: ti.types.vector(3, ti.f32),
                       theme_diffuse: ti.types.vector(3, ti.f32), theme_specular: ti.types.vector(3, ti.f32),
                       use_gradient: ti.i32, slice_sdf_density: ti.f32,
                       pixel_stride: ti.i32, quality: ti.i32, show_refs: ti.i32, jitter: ti.types.vector(2, ti.f32), frame_idx: ti.i32, aperture: ti.f32, focus_dist: ti.f32):
        
        # Pre-fetch accumulation buffer to register to avoid repeated global atomic access pattern
        # though strictly Taichi handles fields well, explicit control flow helps.
        
        for i, j in self.pixels:
            if (i % pixel_stride == 0) and (j % pixel_stride == 0):
                # 1. Reconstruct Ray
                ro, rd = self.get_camera_ray(i, j, cam_pos, cam_target, jitter, aperture, focus_dist, frame_idx)

                # 2. Read G-Buffer
                hit_id = self.vis_id[i, j]
                t_scene = self.vis_depth[i, j]
                
                scene_color = bg_color
                
                if hit_id != -1:
                    p = ro + rd * t_scene
                    # Calculate Normal once
                    n = self.get_normal_optimized(p, hit_id)
                    
                    # Fetch material once
                    mat = self.get_object_material(hit_id, p)
                    view_dir = (ro - p).normalized()
                    
                    albedo = mat.color
                    if use_gradient: albedo = self.get_gradient_color(p)
                    
                    # Lighting Accumulators
                    diffuse_acc = ti.Vector([0.0, 0.0, 0.0])
                    specular_acc = ti.Vector([0.0, 0.0, 0.0])
                    
                    # Unroll light loop for small N (Ti might do this auto, but let's be safe)
                    for l_idx in ti.static(range(3)): # Assuming num_lights is constant-ish
                        if l_idx < self.num_lights:
                            # Shadow
                            shadow = 1.0
                            if quality > 0 and self.light_type_field[l_idx] == 1:
                                l_dir = self.light_pos_field[l_idx].normalized()
                                # Offset start pos slightly more to prevent self-shadow acne
                                shadow = self.calc_soft_shadow_optimized(p + n * 0.015, l_dir, 0.02, 50.0, 16.0, show_refs)
                            
                            # Only compute lighting if not in full shadow or if it's ambient
                            if shadow > 0.001:
                                diff, spec = self.calculate_lighting(p, n, view_dir, albedo, mat.metallic, mat.roughness, self.light_pos_field[l_idx], self.light_color_field[l_idx], self.light_intensity_field[l_idx], self.light_type_field[l_idx])
                                diffuse_acc += diff * shadow
                                specular_acc += spec * shadow
                    
                    # --- Glass / Transparent Path ---
                    if mat.alpha < 0.99 and quality > 0:
                        ior = mat.ior
                        rd_in = self.refract(rd, n, 1.0 / ior)
                        p_in = p - n * 0.01 # Push in
                        t_in = 0.0
                        
                        # Optimization: Reduced glass steps
                        glass_steps = 48 if quality > 1 else 24
                        
                        # March through volume
                        for step_in in range(glass_steps):
                            p_curr = p_in + rd_in * t_in
                            d_in = 0.0
                            if self.use_sdf_cache[None]: d_in = self.sample_sdf_grid(p_curr)
                            else: d_in, _ = self.scene_sdf_with_id(p_curr, show_refs)
                            
                            d_in = self.apply_slicing(d_in, p_curr)
                            
                            # Exit condition: We left the object (d becomes positive)
                            if d_in > 0.001: break
                            t_in -= ti.min(d_in, -0.01) # Ensure forward progress
                            if t_in > 50.0: break
                        
                        p_exit = p_in + rd_in * t_in
                        # Approximate exit normal
                        n_exit = -self.get_normal_optimized(p_exit, hit_id) 
                        rd_out = self.refract(rd_in, n_exit, ior)
                        
                        # Optimization: Single step background lookup for refraction if not hitting anything close
                        col_behind = self.get_background(p_exit, rd_out, bg_color, show_bbox, show_floor, has_bv, bv_center, bv_bounds, bv_shape, bv_bbox_color, bv_floor_color, bv_thickness, bv_bbox_alpha, bv_floor_alpha)

                        # Beer's Law Absorption
                        absorb_coeff = (ti.Vector([1.0, 1.0, 1.0]) - mat.color) * 0.15
                        transmission = ti.exp(-absorb_coeff * t_in)
                        
                        F0 = 0.04
                        F = self.fresnel_schlick(ti.max(n.dot(view_dir), 0.0), F0)
                        
                        scene_color = (specular_acc * theme_specular) + col_behind * transmission * (1.0 - F) + (diffuse_acc * theme_diffuse) * 0.1 + (mat.radiance * mat.emissivity)
                        
                    # --- Opaque / Reflection Path ---
                    else:
                        emission = mat.radiance * mat.emissivity
                        
                        specular_ambient = ti.Vector([0.0, 0.0, 0.0])
                        
                        # OPTIMIZATION: Only trace reflections for smoothish materials
                        if quality > 0 and mat.roughness < 0.8:
                            ref_dir = self.reflect(rd, n)
                            ro_ref = p + n * 0.01
                            
                            hit_ref = False
                            col_ref = ti.Vector([0.0, 0.0, 0.0])
                            t_ref = 0.0
                            
                            reflection_steps = 32 if quality > 1 else 16
                            
                            for step_ref in range(reflection_steps):
                                p_ref = ro_ref + ref_dir * t_ref
                                d_ref = 0.0
                                obj_id_ref = -1
                                
                                if self.use_sdf_cache[None]:
                                    d_ref = self.sample_sdf_grid(p_ref)
                                else:
                                    d_ref, obj_id_ref = self.scene_sdf_with_id(p_ref, show_refs)
                                
                                d_ref = self.apply_slicing(d_ref, p_ref)
                                
                                if d_ref < 0.001:
                                    # Hit reflection
                                    hit_ref = True
                                    if not self.use_sdf_cache[None]:
                                        mat_ref = self.get_object_material(obj_id_ref, p_ref)
                                        # Cheap lighting for reflection (only Sun)
                                        n_ref = self.get_normal_optimized(p_ref, obj_id_ref)
                                        l_dir = self.light_pos_field[0].normalized()
                                        diff_ref = ti.max(n_ref.dot(l_dir), 0.0)
                                        col_ref = mat_ref.color * (diff_ref * self.light_intensity_field[0] + 0.2)
                                    break
                                
                                # Relaxed step
                                t_ref += ti.max(d_ref, 0.02)
                                if t_ref > 50.0: break
                            
                            if not hit_ref:
                                col_ref = self.get_background(ro_ref, ref_dir, bg_color, show_bbox, show_floor, has_bv, bv_center, bv_bounds, bv_shape, bv_bbox_color, bv_floor_color, bv_thickness, bv_bbox_alpha, bv_floor_alpha)
                            
                            F0 = ti.Vector([0.04, 0.04, 0.04])
                            F0 = ti.math.mix(F0, albedo, metallic)
                            F_env = self.fresnel_schlick(ti.max(n.dot(view_dir), 0.0), F0)
                            specular_ambient = col_ref * F_env

                        scene_color = (diffuse_acc * theme_diffuse) + (specular_acc * theme_specular) + specular_ambient + emission

                # Volumetric Field Overlay
                if ti.static(self.has_field):
                     if self.show_field_volumetric[None]:
                        vol_col, vol_alpha = self.render_field_volume(ro, rd, t_scene)
                        scene_color = vol_col + scene_color * (1.0 - vol_alpha)

                # Overlays
                final_color = scene_color
                if (has_bv and (show_bbox or show_floor or self.show_lights[None])):
                    final_color = self.render_overlays(ro, rd, t_scene, scene_color, show_bbox, show_floor, has_bv, bv_center, bv_bounds, bv_shape, bv_bbox_color, bv_floor_color, bv_thickness, bv_bbox_alpha, bv_floor_alpha, slice_color_in, slice_color_out, slice_sdf_density, show_refs, self.show_lights[None])

                # TAA Accumulation
                acc_color = final_color
                if frame_idx > 0:
                    prev = self.accumulation_buffer[i, j]


    # --- PASS 2: SHADING KERNEL (Heavy but Sparse) ---
    @ti.kernel
    def render_shading(self, 
                       cam_pos: ti.types.vector(3, ti.f32), 
                       cam_target: ti.types.vector(3, ti.f32),
                       show_bbox: ti.i32, show_floor: ti.i32,
                       has_bv: ti.i32, bv_center: ti.types.vector(3, ti.f32), bv_bounds: ti.types.vector(3, ti.f32), bv_shape: ti.i32,
                       bv_bbox_color: ti.types.vector(3, ti.f32), bv_floor_color: ti.types.vector(3, ti.f32), bv_thickness: ti.f32,
                       bv_bbox_alpha: ti.f32, bv_floor_alpha: ti.f32,
                       bg_color: ti.types.vector(3, ti.f32), slice_color_in: ti.types.vector(3, ti.f32), slice_color_out: ti.types.vector(3, ti.f32),
                       theme_diffuse: ti.types.vector(3, ti.f32), theme_specular: ti.types.vector(3, ti.f32),
                       use_gradient: ti.i32, slice_sdf_density: ti.f32,
                       pixel_stride: ti.i32, quality: ti.i32, show_refs: ti.i32, jitter: ti.types.vector(2, ti.f32), frame_idx: ti.i32, aperture: ti.f32, focus_dist: ti.f32):
        
        for i, j in self.pixels:
            if (i % pixel_stride == 0) and (j % pixel_stride == 0):
                # 1. Reconstruct Ray
                ro, rd = self.get_camera_ray(i, j, cam_pos, cam_target, jitter, aperture, focus_dist, frame_idx)

                # 2. Read G-Buffer
                hit_id = self.vis_id[i, j]
                t_scene = self.vis_depth[i, j]
                
                scene_color = bg_color
                
                # 3. Compute Shading (Only if hit)
                if hit_id != -1:
                    p = ro + rd * t_scene
                    n = self.get_normal_optimized(p, hit_id)
                    mat = self.get_object_material(hit_id, p)
                    view_dir = (ro - p).normalized()
                    
                    albedo = mat.color
                    if use_gradient: albedo = self.get_gradient_color(p)
                    
                    diffuse_acc = ti.Vector([0.0, 0.0, 0.0])
                    specular_acc = ti.Vector([0.0, 0.0, 0.0])
                    
                    # Light Loop
                    for l_idx in range(self.num_lights):
                        shadow = 1.0
                        if quality > 0 and self.light_type_field[l_idx] == 1:
                            l_dir = self.light_pos_field[l_idx].normalized()
                            # Shadow Ray optimization: 16-32 steps max
                            shadow = self.calc_soft_shadow_optimized(p + n * 0.01, l_dir, 0.02, 50.0, 16.0, show_refs)
                        
                        diff, spec = self.calculate_lighting(p, n, view_dir, albedo, mat.metallic, mat.roughness, self.light_pos_field[l_idx], self.light_color_field[l_idx], self.light_intensity_field[l_idx], self.light_type_field[l_idx])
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
                            d_in = 0.0
                            if self.use_sdf_cache[None]:
                                d_in = self.sample_sdf_grid(p_curr)
                            else:
                                d_in, _ = self.scene_sdf_with_id(p_curr, show_refs)
                            d_in = self.apply_slicing(d_in, p_curr)
                            if d_in > -0.001: break
                            t_in -= d_in
                            if t_in > 100.0: break
                        
                        p_exit = p_in + rd_in * t_in
                        n_exit = -self.get_normal_optimized(p_exit, hit_id) # Approx normal from same object
                        rd_out = self.refract(rd_in, n_exit, ior)
                        
                        t_out = 0.05
                        hit_behind = False
                        col_behind = ti.Vector([0.0, 0.0, 0.0])
                        
                        for step_out in range(glass_steps):
                            p_out = p_exit + rd_out * t_out
                            d_out = 0.0
                            obj_id_out = -1
                            if self.use_sdf_cache[None]:
                                d_out = self.sample_sdf_grid(p_out)
                            else:
                                d_out, obj_id_out = self.scene_sdf_with_id(p_out, show_refs)
                            d_out = self.apply_slicing(d_out, p_out)
                            
                            if d_out < 0.001:
                                if self.use_sdf_cache[None]:
                                    _, obj_id_out = self.scene_sdf_with_id(p_out, show_refs)
                                hit_behind = True
                                mat_out = self.get_object_material(obj_id_out, p_out)
                                n_out = self.get_normal_optimized(p_out, obj_id_out)
                                albedo_out = mat_out.color
                                if use_gradient: albedo_out = self.get_gradient_color(p_out)
                                
                                diff_acc_out = ti.Vector([0.0, 0.0, 0.0])
                                spec_acc_out = ti.Vector([0.0, 0.0, 0.0])
                                for l_idx in range(self.num_lights):
                                    shadow_out = 1.0
                                    if self.light_type_field[l_idx] == 1:
                                        l_dir = self.light_pos_field[l_idx].normalized()
                                        shadow_out = self.calc_soft_shadow_optimized(p_out + n_out * 0.01, l_dir, 0.02, 50.0, 16.0, show_refs)
                                    diff, spec = self.calculate_lighting(p_out, n_out, -rd_out, albedo_out, mat_out.metallic, mat_out.roughness, self.light_pos_field[l_idx], self.light_color_field[l_idx], self.light_intensity_field[l_idx], self.light_type_field[l_idx])
                                    diff_acc_out += diff * shadow_out
                                    spec_acc_out += spec * shadow_out
                                
                                diff_acc_out *= theme_diffuse
                                spec_acc_out *= theme_specular
                                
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
                        scene_color = (specular_acc * theme_specular) + bg_refracted * transmission * (1.0 - F) + (diffuse_acc * theme_diffuse) * 0.1 + (mat.radiance * mat.emissivity)
                    else:
                        # --- Opaque Rendering ---
                        emission = mat.radiance * mat.emissivity
                        if quality > 0:
                            ref_dir = self.reflect(rd, n)
                            ro_ref = p + n * 0.002
                            t_ref = 0.0
                            hit_ref = False
                            col_ref = ti.Vector([0.0, 0.0, 0.0])
                            
                            ref_alpha_acc = 0.0
                            reflection_steps = 48 if quality > 1 else 24
                            for step_ref in range(reflection_steps):
                                p_ref = ro_ref + ref_dir * t_ref
                                d_ref = 0.0
                                obj_id_ref = -1
                                if self.use_sdf_cache[None]:
                                    d_ref = self.sample_sdf_grid(p_ref)
                                else:
                                    d_ref, obj_id_ref = self.scene_sdf_with_id(p_ref, show_refs)
                                d_ref = self.apply_slicing(d_ref, p_ref)
                                
                                if ti.abs(d_ref) < 0.001:
                                    if self.use_sdf_cache[None]:
                                        _, obj_id_ref = self.scene_sdf_with_id(p_ref, show_refs)
                                    mat_ref = self.get_object_material(obj_id_ref, p_ref)
                                    
                                    if quality == 2 and mat_ref.alpha < 0.99:
                                        col_ref += mat_ref.color * mat_ref.alpha * (1.0 - ref_alpha_acc)
                                        ref_alpha_acc += mat_ref.alpha * (1.0 - ref_alpha_acc)
                                        if ref_alpha_acc > 0.98:
                                            hit_ref = True
                                            break
                                        t_ref += 0.02
                                        continue
                                    else:
                                        hit_ref = True
                                        n_ref = self.get_normal_optimized(p_ref, obj_id_ref)
                                        l_dir = self.light_pos_field[0].normalized()
                                        diff_ref = ti.max(n_ref.dot(l_dir), 0.0)
                                        col_opaque = mat_ref.color * (diff_ref * self.light_intensity_field[0] + 0.1)
                                        col_ref += col_opaque * (1.0 - ref_alpha_acc)
                                        break
                                t_ref += ti.max(ti.abs(d_ref), 0.002)
                                if t_ref > 50.0: break
                            
                            if not hit_ref:
                                bg_ref = self.get_background(ro_ref, ref_dir, bg_color, show_bbox, show_floor, has_bv, bv_center, bv_bounds, bv_shape, bv_bbox_color, bv_floor_color, bv_thickness, bv_bbox_alpha, bv_floor_alpha)
                                col_ref += bg_ref * (1.0 - ref_alpha_acc)
                            
                            F0 = ti.Vector([0.04, 0.04, 0.04])
                            F0 = ti.math.mix(F0, albedo, mat.metallic)
                            F_env = self.fresnel_schlick(ti.max(n.dot(view_dir), 0.0), F0)
                            kD_env = (ti.Vector([1.0, 1.0, 1.0]) - F_env) * (1.0 - mat.metallic)
                            ambient = bg_color * albedo * 0.2 * kD_env
                            specular_ambient = col_ref * F_env
                            scene_color = (diffuse_acc * theme_diffuse) + (specular_acc * theme_specular) + ambient + specular_ambient + emission
                        else:
                            ambient = bg_color * albedo * 0.2
                            scene_color = (diffuse_acc * theme_diffuse) + (specular_acc * theme_specular) + ambient + emission

                # 3.5 Volumetric Field Overlay
                vol_col, vol_alpha = self.render_field_volume(ro, rd, t_scene)
                scene_color = vol_col + scene_color * (1.0 - vol_alpha)

                # 4. Visualization Overlays (BBox/Floor)
                final_color = scene_color
                if (has_bv and (show_bbox or show_floor or self.show_lights[None])):
                    final_color = self.render_overlays(ro, rd, t_scene, scene_color, show_bbox, show_floor, has_bv, bv_center, bv_bounds, bv_shape, bv_bbox_color, bv_floor_color, bv_thickness, bv_bbox_alpha, bv_floor_alpha, slice_color_in, slice_color_out, slice_sdf_density, show_refs, self.show_lights[None])

                # 5. TAA Accumulation
                acc_color = final_color
                if frame_idx > 0:
                    prev = self.accumulation_buffer[i, j]
                    acc_color = prev + (final_color - prev) / (frame_idx + 1)
                
                self.accumulation_buffer[i, j] = acc_color
                self.pixels[i, j] = acc_color
            else:
                # Temporal/Spatial Upscaling for stride
                self.pixels[i, j] = self.pixels[i - (i % pixel_stride), j - (j % pixel_stride)]

    # --- Helper: Render Overlays (Extracted to keep kernel clean) ---
    @ti.func
    def render_overlays(self, ro, rd, t_scene, bg_col, show_bbox, show_floor, has_bv, bv_center, bv_bounds, bv_shape, bv_bbox_color, bv_floor_color, bv_thickness, bv_bbox_alpha, bv_floor_alpha, slice_color_in, slice_color_out, slice_sdf_density, show_refs, show_lights):
        final_color = bg_col
        scene_mn, scene_mx = self.get_scene_bounds(has_bv, bv_center, bv_bounds)
        
        t_enter_vis, t_exit_vis = self.intersect_aabb(ro, rd, scene_mn, scene_mx)
        d_total = ti.max(0.0, t_enter_vis)
        if t_enter_vis > t_exit_vis: d_total = 6000.0

        for step in range(256):
            p = ro + rd * d_total
            
            d_bbox = 10000.0
            d_floor = 10000.0
            d_slice = 10000.0
            d_lights = 10000.0
            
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
                if self.slice_state[s_i] != 0 and (self.slice_visuals[s_i] & 7):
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
            
            # Light Visualization
            light_hit_idx = -1
            if show_lights:
                for l_i in range(self.num_lights):
                    d_l = 10000.0
                    if self.light_type_field[l_i] == 0: # Point Light
                        # Visual radius 0.5
                        d_l = (p - self.light_pos_field[l_i]).norm() - 0.5
                    elif self.light_type_field[l_i] == 1: # Directional Light (Sun)
                        # Visualize as a sphere at the edge of the build volume in the light direction
                        l_dir = self.light_pos_field[l_i].normalized()
                        sun_pos = bv_center + l_dir * (bv_bounds.norm() + 2.0)
                        d_l = (p - sun_pos).norm() - 1.0
                    
                    if d_l < d_lights:
                        d_lights = d_l
                        light_hit_idx = l_i

            d = ti.min(d_slice, ti.min(d_bbox, ti.min(d_floor, d_lights)))
            
            if d < 0.001:
                if d_total < t_scene + 0.002:
                    col = ti.Vector([0.0, 0.0, 0.0])
                    alpha = 0.0
                    if d_lights < d_slice and d_lights < d_bbox and d_lights < d_floor:
                        col = self.light_color_field[light_hit_idx]
                        col = col / ti.max(col.max(), 0.1) # Normalize brightness
                        alpha = 1.0
                    elif d_slice < d_bbox and d_slice < d_floor:
                        rendered_field = 0
                        if ti.static(self.has_field):
                            if (self.slice_visuals[slice_hit_idx] & 4) != 0:
                                rendered_field = 1
                                val = self.field_obj.sample(p)
                                # Heatmap: Blue (0) -> Green (1) -> Red (2)
                                c_low = ti.Vector([0.0, 0.0, 1.0])
                                c_mid = ti.Vector([0.0, 1.0, 0.0])
                                c_high = ti.Vector([1.0, 0.0, 0.0])
                                t_val = ti.math.clamp(val, 0.0, 2.0)
                                if t_val < 1.0:
                                    col = ti.math.mix(c_low, c_mid, t_val)
                                else:
                                    col = ti.math.mix(c_mid, c_high, t_val - 1.0)
                                alpha = 0.8
                        if rendered_field == 0 and (self.slice_visuals[slice_hit_idx] & 2) != 0:
                            sdf_val, _ = self.scene_sdf_with_id(p, show_refs)
                            dist = sdf_val * slice_sdf_density
                            line_dist = ti.abs(dist - ti.floor(dist + 0.5))
                            is_line = 1.0 - ti.math.smoothstep(0.0, 0.1, line_dist)
                            base_col = slice_color_in if sdf_val < 0 else slice_color_out
                            col = ti.math.mix(base_col, ti.Vector([1.0, 1.0, 1.0]), is_line)
                            alpha = 1.0
                        else:
                            col = ti.Vector([0.1, 0.5, 0.9])
                            alpha = 0.2
                    elif d_bbox < d_floor:
                        col = bv_bbox_color
                        alpha = bv_bbox_alpha
                    else:
                        col = bv_floor_color
                        alpha = bv_floor_alpha
                        
                        # Dot pattern for floor
                        spacing = 5.0
                        lx = p.x - bv_center.x
                        lz = p.z - bv_center.z
                        dx = lx - ti.floor(lx / spacing + 0.5) * spacing
                        dz = lz - ti.floor(lz / spacing + 0.5) * spacing
                        if dx*dx + dz*dz < 0.1:
                            col *= 0.5
                    final_color = final_color * (1.0 - alpha) + col * alpha
                break
            
            d_total += d
            if d_total > t_scene: break
            if d_total > t_exit_vis: break
            if d_total > 5000.0: break
            
        return final_color

    @ti.func
    def calc_soft_shadow_optimized(self, ro, rd, t_min, t_max, k, show_refs: ti.i32):
        """
        Optimized Shadow Marching.
        Includes Early Exit strategies.
        """
        res = 1.0
        t = t_min
        ph = 1e10 # previous h
        
        for i in range(32):
            if t >= t_max: break
            
            h, _ = self.scene_sdf_with_id(ro + rd * t, show_refs)
            
            # OPTIMIZATION: Quadratic Soft Shadows (technique by iq)
            # Produces smoother shadows and reduces banding
            y = h * h / (2.0 * ph) 
            d = ti.sqrt(h * h - y * y)
            res = ti.min(res, k * d / ti.max(0.0, t - y))
            ph = h

            if res < 0.005: 
                res = 0.0
                break # OPTIMIZATION: Early exit if fully shadowed
            
            # Clamp step size to avoid overshooting into objects
            t += ti.max(h, 0.01) 
            
        return res

    def render(self, t=0.0, camera=None):
        active_camera = camera if camera is not None else self.camera
        
        if not self.is_initialized:
            self.show_loading("Initializing Renderer...")
            self.is_initialized = True
        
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
            bv_bbox_color = self.active_theme_bbox
            bv_floor_color = self.active_theme_floor

        pixel_stride = 1
        if active_camera.is_moving and self.quality[None] < 2:
            pixel_stride = 4

        # TAA Logic: Reset if moving or low quality stride
        if active_camera.is_moving or pixel_stride > 1:
            self.frame_index[None] = 0
        
        # Calculate Jitter (Halton-like or Random)
        jitter = ti.Vector([0.0, 0.0])
        if self.frame_index[None] > 0:
            # Sub-pixel jitter [-0.5, 0.5]
            jitter = ti.Vector([np.random.uniform(-0.5, 0.5), np.random.uniform(-0.5, 0.5)])

        # Auto Focus
        if self.auto_focus[None]:
            self.focus_dist[None] = (active_camera.target - active_camera.pos).norm()

        # 1. Pass 1: Visibility
        self.render_visibility(active_camera.pos, active_camera.target, self.oob_mode, has_bv, bv_center, bv_bounds, pixel_stride, self.quality[None], self.show_references[None], jitter, self.frame_index[None], self.aperture[None], self.focus_dist[None])
        
        # 2. Pass 2: Shading
        self.render_shading(active_camera.pos, active_camera.target, self.show_bbox, self.show_floor, has_bv, bv_center, bv_bounds, bv_shape, bv_bbox_color, bv_floor_color, bv_thickness, bv_bbox_alpha, bv_floor_alpha, self.active_theme_bg, self.active_theme_slice_in, self.active_theme_slice_out, self.active_theme_diffuse, self.active_theme_specular, self.use_gradient, self.slice_sdf_density, pixel_stride, self.quality[None], self.show_references[None], jitter, self.frame_index[None], self.aperture[None], self.focus_dist[None])

        if not active_camera.is_moving and pixel_stride == 1:
            self.frame_index[None] += 1
    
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
        
        if self.is_recording and self.video_manager:
            self.video_manager.write_frame(self.pixels.to_numpy())

        self.gui_scene.set_camera(self.camera.cam)
        self.gui_scene.ambient_light((0.8, 0.8, 0.8))

        if self.particle_vertices is not None:
            radius = self.point_clouds[0].radius if self.point_clouds else 0.1
            self.gui_scene.particles(self.particle_vertices, radius=radius, per_vertex_color=self.particle_colors)

        for fs in self.fluid_systems:
            r = getattr(fs, 'radius', 0.1)
            self.gui_scene.particles(fs.pos, radius=r, per_vertex_color=fs.colors, index_count=fs.num_particles[None])

        if self.lines_data and self.lines_data['count'] > 0:
            self.gui_scene.lines(self.lines_data['vertices'], width=self.lines_data['width'], per_vertex_color=self.lines_data['colors'], vertex_count=self.lines_data['count'] * 2)

        self.canvas.scene(self.gui_scene)
        
        if self.show_controls:
            gui = self.window.get_gui()
            layout = self._get_layout()
            
            # Controls Window
            cx, cy, cw, ch = layout['controls']
            with gui.sub_window("Controls", cx, cy, cw, ch) as w:
                oob_text = "OOB: Clip"
                if self.oob_mode == 1: oob_text = "OOB: Red"
                elif self.oob_mode == 2: oob_text = "OOB: On"
                
                if w.button(f"Toggle Out-of-Bounds (B) [{oob_text}]"): self.oob_mode = (self.oob_mode + 1) % 3
                if w.button(f"Toggle Overlap (V) [{'ON' if self.show_overlap else 'OFF'}]"): self.show_overlap = not self.show_overlap
                if w.button("Toggle Lines (L)"): self.show_bbox = not self.show_bbox
                if w.button("Toggle Plate (P)"): self.show_floor = not self.show_floor
                if w.button(f"Toggle Lights [{'ON' if self.show_lights[None] else 'OFF'}]"): self.show_lights[None] = 1 - self.show_lights[None]
                if w.button(f"Toggle Refs {{'[ON]' if self.show_references[None] else '[OFF]'}} (G)"): self.show_references[None] = 1 - self.show_references[None]
                
                if w.button(f"Toggle SDF Cache [{'ON' if self.use_sdf_cache[None] else 'OFF'}]"):
                    self.use_sdf_cache[None] = 1 - self.use_sdf_cache[None]
                    if self.use_sdf_cache[None]: self.bake_sdf_grid()

                q_val = self.quality[None]
                q_str = "Low"
                if q_val == 1: q_str = "Medium"
                elif q_val == 2: q_str = "High"
                
                if w.button(f"Quality: {q_str}"):
                    self.quality[None] = (self.quality[None] + 1) % 3
                
                w.text("Camera")
                if w.button("Reset Camera (R)"): self.camera.reset_camera()
                if w.button("Toggle Orbit (O)"): self.camera.orbit_mode = not self.camera.orbit_mode

                w.text("Depth of Field")
                self.aperture[None] = w.slider_float("Aperture", self.aperture[None], 0.0, 2.0)
                
                is_af = self.auto_focus[None]
                if w.checkbox("Auto Focus", is_af): self.auto_focus[None] = 1
                else: self.auto_focus[None] = 0
                
                if not self.auto_focus[None]:
                    self.focus_dist[None] = w.slider_float("Focus Dist", self.focus_dist[None], 1.0, 100.0)

                if self.ref_image_display is not None:
                    if w.button(f"Ref Image [{'ON' if self.show_ref_image else 'OFF'}]"):
                        self.show_ref_image = not self.show_ref_image
                
            # Slicing Window
            sx, sy, sw, sh = layout['slicing']
            with gui.sub_window("Slicing", sx, sy, sw, sh) as w:
                self.selected_slice = w.slider_int("Slice Index", self.selected_slice, 0, self.num_slices - 1)
                idx = self.selected_slice
                
                state = self.slice_state[idx]
                state_str = "Off"
                if state == 1: state_str = "Normal"
                elif state == 2: state_str = "Reverse"
                elif state == 3: state_str = "Cut"
                
                if w.button(f"State: {state_str}"): self.slice_state[idx] = (state + 1) % 4
                    
                vis = self.slice_visuals[idx]
                show_plane = (vis & 1) != 0
                show_sdf = (vis & 2) != 0
                
                if w.checkbox("Show Plane", show_plane): self.slice_visuals[idx] |= 1
                else: self.slice_visuals[idx] &= ~1
                
                if w.checkbox("Show SDF", show_sdf): self.slice_visuals[idx] |= 2
                else: self.slice_visuals[idx] &= ~2

                show_field = (vis & 4) != 0
                if w.checkbox("Show Field", show_field): self.slice_visuals[idx] |= 4
                else: self.slice_visuals[idx] &= ~4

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
            
            # Capture / Video Window
            vx, vy, vw, vh = layout['capture']
            with gui.sub_window("Capture", vx, vy, vw, vh) as w:
                if not self.is_recording:
                    if w.button("Start Recording"):
                        self.video_manager = ti.tools.VideoManager(output_dir="./video_output", framerate=24, automatic_build=False)
                        self.is_recording = True
                else:
                    if w.button("Stop Recording"):
                        self.is_recording = False
                        self.video_manager.make_video(gif=True, mp4=True)
            
            if self.has_field:
                fx, fy, fw, fh = layout['field']
                with gui.sub_window("Field Controls", fx, fy, fw, fh) as w:
                    is_vol = self.show_field_volumetric[None]
                    if w.checkbox("Show Volumetric", is_vol):
                        self.show_field_volumetric[None] = 1
                    else:
                        self.show_field_volumetric[None] = 0
                    
                    self.field_viz_density[None] = w.slider_float("Viz Density", self.field_viz_density[None], 0.01, 2.0)

                    is_active = self.enable_field_influence[None]
                    if w.checkbox("Apply to Geometry", is_active):
                        self.enable_field_influence[None] = 1
                    else:
                        self.enable_field_influence[None] = 0
            
            if self.ref_image_display is not None and self.show_ref_image:
                with gui.sub_window("Reference Image", 0.7, 0.05, 0.25, 0.25) as w:
                    w.image(self.ref_image_display.to_numpy())
                    
                    old_scale = self.ref_image_scale
                    old_off_x = self.ref_image_offset[0]
                    old_off_y = self.ref_image_offset[1]
                    
                    self.ref_image_scale = w.slider_float("Scale", self.ref_image_scale, 0.1, 5.0)
                    self.ref_image_offset[0] = w.slider_float("Pan X", self.ref_image_offset[0], -1.0, 1.0)
                    self.ref_image_offset[1] = w.slider_float("Pan Y", self.ref_image_offset[1], -1.0, 1.0)
                    
                    if self.ref_image_scale != old_scale or self.ref_image_offset[0] != old_off_x or self.ref_image_offset[1] != old_off_y:
                        self._resample_image(self.ref_image_display, self.ref_image_source, self.ref_image_scale, self.ref_image_offset[0], self.ref_image_offset[1])

        self.window.show()

    def set_lines(self, vertices, colors, count, width=1.0):
        self.lines_data = {'vertices': vertices, 'colors': colors, 'count': count, 'width': width}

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
