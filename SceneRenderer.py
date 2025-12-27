import taichi as ti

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

    def update(self, window):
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

        if window.is_pressed('r'):
            self.orbit_mode = False
            self.reset_camera()
            
            return

        elif window.is_pressed('o'):
            # Begin orbitting mode to spin the camera around the target
            # Set orbit flag to True (handled in continuous section)
            self.orbit_mode = not self.orbit_mode
            
            return

        elif window.is_pressed(ti.GUI.ESCAPE):
            window.running = False
            return
            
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

        # 3. Handle Zooming (Mouse Wheel)
        # if window.get_event(ti.GUI.MOTION):
        #     self._zoom(window.event.delta[1] * 0.1)
        
         # Update last mouse position for next frame                     
        self.last_mouse_pos = curr_mouse_pos
            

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

    @property
    def pos(self): return self.cam.curr_position
    
    @property
    def target(self): return self.cam.curr_lookat

@ti.data_oriented
class SceneRenderer:
    def __init__(self, res=(800, 600)):
        self.res = res
        self.pixels = ti.Vector.field(3, dtype=ti.f32, shape=res)

    def render(self, t, scene_fn, camera=None):
        """
        Wrapper function to handle Camera logic before kernel execution.
        """
        
        if camera is not None:
            cam_pos = camera.pos
            cam_target = camera.target
            use_default = False
        else:
            # Default values if no camera is provided
            cam_pos = ti.Vector([0.0, 0.0, 0.0])
            cam_target = ti.Vector([0.0, 0.0, 0.0])
            use_default = True
            
        # Dispatch to the optimized GPU kernel
        self._render_kernel(t, scene_fn, cam_pos, cam_target, use_default)

    def set_lighting(self, light_dir):
        self.light_dir = light_dir.normalized()


    @ti.kernel
    def _render_kernel(self, t: ti.f32, scene_fn: ti.template(), 
                       cam_pos: ti.types.vector(3, ti.f32), 
                       cam_target: ti.types.vector(3, ti.f32), 
                       use_default: bool):
        
        for i, j in self.pixels:
            uv = ti.Vector([(i - 0.5 * self.res[0]) / self.res[1], 
                           (j - 0.5 * self.res[1]) / self.res[1]])
            
            # Unpack camera or calculate orbiting default
            ro = cam_pos
            target = cam_target
            
            if use_default:
                # Principal Scientist Note: Orbiting logic is computed per-pixel here, 
                # but because t is uniform, the GPU optimizes this effectively.
                ro = ti.Vector([4.0 * ti.sin(t), 2.5, 4.0 * ti.cos(t)])
                target = ti.Vector([0.0, 0.0, 0.0])
            
            # --- Standard Ray Generation ---
            fwd = (target - ro).normalized()
            right = fwd.cross(ti.Vector([0, 1, 0])).normalized()
            up = right.cross(fwd)
            rd = (uv.x * right + uv.y * up + 1.2 * fwd).normalized()

            # --- Sphere Tracing ---
            d_total = 0.0
            color = ti.Vector([0.02, 0.02, 0.05])
            for step in range(256):
                p = ro + rd * d_total
                d = scene_fn(p)
                if d < 0.001:
                    # Normal calculation (Finite Difference)
                    n = self.get_normal(p, scene_fn)
                    diff = ti.max(n.dot(ti.Vector([1, 1, 1]).normalized()), 0.0)
                    color = ti.Vector([0.4, 0.7, 1.0]) * diff + 0.1
                    break
                d_total += d * 0.5 # Handle non-Eikonal TPMS gradients
                if d_total > 20.0: break
                
            self.pixels[i, j] = color

    @ti.func
    def get_normal(self, p, scene_fn: ti.template()):
        eps = 0.0005
        return ti.Vector([
            scene_fn(p + ti.Vector([eps, 0, 0])) - scene_fn(p - ti.Vector([eps, 0, 0])),
            scene_fn(p + ti.Vector([0, eps, 0])) - scene_fn(p - ti.Vector([0, eps, 0])),
            scene_fn(p + ti.Vector([0, 0, eps])) - scene_fn(p - ti.Vector([0, 0, eps]))
        ]).normalized()