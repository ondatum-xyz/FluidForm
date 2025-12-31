import taichi as ti

@ti.data_oriented
class BuildVolume:
    def __init__(self, center, size, shape='box', 
                 bbox_color_dark=(0.8, 0.8, 0.8), bbox_color_light=(0.1, 0.1, 0.1),
                 floor_color_dark=(0.5, 0.5, 0.5), floor_color_light=(0.6, 0.6, 0.6),
                 line_thickness=0.1,
                 bbox_alpha=0.5, floor_alpha=0.5):
        self.center_val = ti.Vector(center)
        self.size_val = ti.Vector(size)
        self.bounds_val = self.size_val * 0.5
        self.shape = shape
        self.shape_id = 1 if shape == 'cylinder' else 0
        self.shape_field = ti.field(dtype=ti.i32, shape=())
        self.shape_field[None] = self.shape_id
        self.bbox_color_dark = ti.Vector(bbox_color_dark)
        self.bbox_color_light = ti.Vector(bbox_color_light)
        self.floor_color_dark = ti.Vector(floor_color_dark)
        self.floor_color_light = ti.Vector(floor_color_light)
        self.line_thickness = line_thickness
        self.bbox_alpha = bbox_alpha
        self.floor_alpha = floor_alpha
        
    @ti.func
    def sdf(self, p):
        res = 0.0
        if self.shape_field[None] == 0:
            # Box
            d = ti.abs(p - self.center_val) - self.bounds_val
            res = ti.Vector([ti.max(d.x, 0), ti.max(d.y, 0), ti.max(d.z, 0)]).norm() + \
                   ti.min(ti.max(d.x, ti.max(d.y, d.z)), 0.0)
        else:
            # Cylinder
            # bounds.x = radius, bounds.y = half height
            p_local = p - self.center_val
            h = self.bounds_val.y
            r = self.bounds_val.x
            d = ti.abs(ti.Vector([ti.Vector([p_local.x, p_local.z]).norm(), p_local.y])) - ti.Vector([r, h])
            res = ti.min(ti.max(d.x, d.y), 0.0) + ti.Vector([ti.max(d.x, 0.0), ti.max(d.y, 0.0)]).norm()
        return res

    @ti.func
    def intersect_sdf(self, d_obj, p):
        return ti.max(d_obj, self.sdf(p))

@ti.data_oriented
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

    def update(self, window, event_callback=None):
        """
        Custom input mapping:
        - Zoom: Mouse Wheel or Ctrl + Shift + MMB
        - Pan: MMB
        - Orbit: Shift + MMB
        """
        curr_mouse_pos = window.get_cursor_pos()
        # Check if the mouse is within the window bounds
        if self.orbit_mode:
            # Automatic Orbiting Mode
            self._orbit(0.001, 0.0)  # Constant slow orbit
        elif not (0 <= curr_mouse_pos[0] <= 1 and 0 <= curr_mouse_pos[1] <= 1):
            self.last_mouse_pos = None
            return
        
        # 1. Handle "One-Shot" Events (Press)
        while window.get_event(ti.ui.PRESS):
            if window.event.key == ti.GUI.ESCAPE:
                window.running = False
            elif window.event.key == 'r':
                self.reset_camera()
            elif window.event.key == 'o':
                self.orbit_mode = not self.orbit_mode
            elif event_callback is not None:
                event_callback(window.event)
            
        # 2. Handle Continuous "Held" Inputs (LMB)
        # Note: We use ti.GUI constants for consistency throughout the legacy system
        if self.last_mouse_pos is not None:
            dx = curr_mouse_pos[0] - self.last_mouse_pos[0]
            dy = curr_mouse_pos[1] - self.last_mouse_pos[1]
            
            is_shift = window.is_pressed(ti.GUI.SHIFT)
            is_ctrl = window.is_pressed(ti.GUI.CTRL)
            
            if window.is_pressed(ti.GUI.LMB):
                self._pan(dx, dy)
            elif window.is_pressed(ti.GUI.MMB):
                if is_shift:
                    self._zoom(-dy * 5.0)
                else:
                    self._orbit(-dx, -dy)

         # Update last mouse position for next frame                     
        self.last_mouse_pos = curr_mouse_pos
        


    def _zoom(self, delta):
        # Use list() to ensure Taichi recognizes the input as an array-like object
        pos = ti.math.vec3(list(self.cam.curr_position))
        target = ti.math.vec3(list(self.cam.curr_lookat))
        
        direction = (target - pos)
        new_pos = pos + direction * delta
        
        # Set the camera back using the new coordinates
        self.cam.position(new_pos.x, new_pos.y, new_pos.z)

    def _pan(self, dx, dy):
        pos = ti.math.vec3(list(self.cam.curr_position))
        target = ti.math.vec3(list(self.cam.curr_lookat))
        
        fwd = (target - pos).normalized()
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
    def __init__(self, name="Implicit Engine", res=(1280, 720), camera=None, build_volume=None, darkMode=True):
        self.res = res
        self.name = name
        self.build_volume = build_volume
        self.show_bbox = True
        self.show_floor = True
        self.show_out_of_bounds = True
        self.darkMode = darkMode
        
        self.window = ti.ui.Window(name, res=res, fps_limit=60)
        self.canvas = self.window.get_canvas()
        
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
            
        self.pixels = ti.Vector.field(3, dtype=ti.f32, shape=res)

    def render(self, t, scene_fn, camera=None):
        """
        Wrapper function to handle Camera logic before kernel execution.
        """
        # Use the internal camera if none is provided
        active_camera = camera if camera is not None else self.camera
        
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
            if self.darkMode:
                bv_bbox_color = self.build_volume.bbox_color_dark
                bv_floor_color = self.build_volume.floor_color_dark
            else:
                bv_bbox_color = self.build_volume.bbox_color_light
                bv_floor_color = self.build_volume.floor_color_light

        # Dispatch to the optimized GPU kernel
        self._render_kernel(t, scene_fn, active_camera.pos, active_camera.target, self.darkMode, self.show_out_of_bounds, self.show_bbox, self.show_floor, has_bv, bv_center, bv_bounds, bv_shape, bv_bbox_color, bv_floor_color, bv_thickness, bv_bbox_alpha, bv_floor_alpha)

    @ti.kernel
    def _render_kernel(self, t: ti.f32, scene_fn: ti.template(), 
                       cam_pos: ti.types.vector(3, ti.f32), 
                       cam_target: ti.types.vector(3, ti.f32),
                       darkMode: ti.i32,
                       show_oob: ti.i32,
                       show_bbox: ti.i32,
                       show_floor: ti.i32,
                       has_bv: ti.i32, bv_center: ti.types.vector(3, ti.f32), bv_bounds: ti.types.vector(3, ti.f32), bv_shape: ti.i32,
                       bv_bbox_color: ti.types.vector(3, ti.f32), bv_floor_color: ti.types.vector(3, ti.f32), bv_thickness: ti.f32,
                       bv_bbox_alpha: ti.f32, bv_floor_alpha: ti.f32):
        
        for i, j in self.pixels:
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
            scene_color = ti.Vector([0.0, 0.0, 0.0])
            
            if darkMode:
                scene_color = ti.Vector([0.05, 0.05, 0.08]) # Dark background
            else:
                scene_color = ti.Vector([0.9, 0.9, 0.95]) # Light background
            
            for step in range(256):
                p = ro + rd * d_total
                d = scene_fn(p)
                
                if d < 0.001:
                    t_scene = d_total
                    
                    # Normal calculation (Finite Difference)
                    n = self.get_normal(p, scene_fn)
                    
                    # Simple Lighting
                    light_dir = ti.Vector([0.5, 1.0, 0.5]).normalized()
                    diff = ti.max(n.dot(light_dir), 0.0)
                    
                    # Material Color
                    base_color = ti.Vector([0.7, 0.7, 0.7])
                    scene_color = base_color * (diff + 0.1)

                    # --- Build Volume Visualization (OOB) ---
                    if has_bv and show_oob:
                        # Check if point is outside the box
                        is_outside = False
                        if bv_shape == 0:
                            dist_vec = ti.abs(p - bv_center) - bv_bounds
                            is_outside = (dist_vec.x > 0) or (dist_vec.y > 0) or (dist_vec.z > 0)
                        else:
                            d_cyl = self.sd_cylinder(p - bv_center, bv_bounds.y, bv_bounds.x)
                            is_outside = d_cyl > 0.0

                        if is_outside:
                            # Render as light transparent red (simulated with reddish tint)
                            scene_color = ti.Vector([1.0, 0.3, 0.3]) * (diff + 0.4)
                    break
                
                d_total += d
                if d_total > 1000.0: break
            
            # --- Pass 2: Transparent Objects (BBox & Floor) ---
            final_color = scene_color
            
            if has_bv and (show_bbox or show_floor):
                d_total = 0.0
                for step in range(256):
                    p = ro + rd * d_total
                    
                    d_bbox = 10000.0
                    d_floor = 10000.0
                    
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
                    
                    d = ti.min(d_bbox, d_floor)
                    
                    if d < 0.001:
                        if d_total < t_scene:
                            # Hit transparent object in front of scene
                            is_bbox = d_bbox < d_floor
                            
                            col = ti.Vector([0.0, 0.0, 0.0])
                            alpha = 0.0
                            
                            if is_bbox:
                                col = bv_bbox_color
                                alpha = bv_bbox_alpha
                            else:
                                n = ti.Vector([0.0, 1.0, 0.0])
                                light_dir = ti.Vector([0.5, 1.0, 0.5]).normalized()
                                diff = ti.max(n.dot(light_dir), 0.0)
                                col = bv_floor_color * (diff + 0.1)
                                alpha = bv_floor_alpha
                            
                            # Alpha blend: src over dst
                            final_color = final_color * (1.0 - alpha) + col * alpha
                        break
                    
                    d_total += d
                    if d_total > t_scene: break # Optimization: behind scene
                    if d_total > 1000.0: break

            self.pixels[i, j] = final_color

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
        
        gui = self.window.get_gui()
        with gui.sub_window("Controls", 0.025, 0.025, 0.25, 0.45) as w:
            if w.button("Toggle Out-of-Bounds (B)"): self.show_out_of_bounds = not self.show_out_of_bounds
            if w.button("Toggle Lines (L)"): self.show_bbox = not self.show_bbox
            if w.button("Toggle Plate (P)"): self.show_floor = not self.show_floor
            if w.button("Toggle Dark Mode (M)"): self.darkMode = not self.darkMode
            if w.button("Reset Camera (R)"): self.camera.reset_camera()
            if w.button("Toggle Orbit (O)"): self.camera.orbit_mode = not self.camera.orbit_mode
        
        self.window.show()

    def handle_input(self, event):
        if event.key == 'b':
            self.show_out_of_bounds = not self.show_out_of_bounds
        elif event.key == 'l':
            self.show_bbox = not self.show_bbox
        elif event.key == 'p':
            self.show_floor = not self.show_floor
        elif event.key == 'm':
            self.darkMode = not self.darkMode

    @ti.func
    def get_normal(self, p, scene_fn: ti.template()):
        eps = 0.0005
        return ti.Vector([
            scene_fn(p + ti.Vector([eps, 0, 0])) - scene_fn(p - ti.Vector([eps, 0, 0])),
            scene_fn(p + ti.Vector([0, eps, 0])) - scene_fn(p - ti.Vector([0, eps, 0])),
            scene_fn(p + ti.Vector([0, 0, eps])) - scene_fn(p - ti.Vector([0, 0, eps]))
        ]).normalized()