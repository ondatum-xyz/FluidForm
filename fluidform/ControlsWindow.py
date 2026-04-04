"""ControlsWindow — Taichi GGUI-based controls panel for FluidForm.

Replaces the previous tkinter implementation to avoid library conflicts and
unify the UI stack.
"""

import taichi as ti


class ControlsWindow:
    """Taichi GGUI controls window, updated from the main render thread."""

    def __init__(self, renderer):
        self.renderer = renderer
        self.rect = (0.02, 0.02, 0.25, 0.6) # x, y, w, h
        
        self.current_tab = "Controls"
        self.tabs = ["Controls", "Slicing", "Capture"]
        if self.renderer.has_field:
            self.tabs.append("Field")
        
        self.visible = True

    @property
    def alive(self):
        return self.visible

    def close(self):
        self.visible = False

    def contains(self, x, y):
        """Check if coordinates (0..1) are inside the control window."""
        if not self.visible: return False
        rx, ry, rw, rh = self.rect
        return (rx <= x <= rx + rw) and (ry <= y <= ry + rh)

    def update(self):
        """Draw and update the controls window. Must be called once per frame."""
        if not self.visible:
            return

        # Get main GUI
        gui = self.renderer.window.get_gui()

        # Draw as sub-window
        with gui.sub_window("FluidForm Controls", *self.rect) as w:
            # 1. Draw Tab Navigation
            w.text("Navigation")
            for tab_name in self.tabs:
                if w.button(tab_name):
                    self.current_tab = tab_name
            
            w.text(f"Current: {self.current_tab}")
            w.text("--------------------------------")

            # 2. Draw Content based on Tab
            if self.current_tab == "Controls":
                self._draw_controls(w)
            elif self.current_tab == "Slicing":
                self._draw_slicing(w)
            elif self.current_tab == "Capture":
                self._draw_capture(w)
            elif self.current_tab == "Field":
                self._draw_field(w)

    def _draw_controls(self, gui):
        r = self.renderer
        
        # FPS
        gui.text(f"FPS: {r._fps:.1f}")

        # Render Mode
        gui.text("Render Mode")
        if gui.button("Standard"):   r.set_render_mode(0)
        if gui.button("Ray Trace"): r.set_render_mode(1)
        mode_names = ["Standard", "Ray Trace"]
        gui.text(f"Mode: {mode_names[r.render_mode[None]]}")
        if r.render_mode[None] == 1:
            if not r._rt_compiled:
                gui.text("RT: compiling on first use...")
            else:
                gui.text(f"Samples: {r._rt_frame_count}")
        
        # OOB Mode
        gui.text("OOB Mode")
        modes = ["Clip", "Red", "On"]
        if gui.button(f"Mode: {modes[r.oob_mode]}"):
            r.oob_mode = (r.oob_mode + 1) % 3
            
        # Toggles
        gui.text("Visibility")
        r.show_overlap = gui.checkbox("Show Overlap", r.show_overlap)
        r.show_bbox = gui.checkbox("Show BBox", r.show_bbox)
        r.show_floor = gui.checkbox("Show Floor", r.show_floor)
        
        refs = bool(r.show_references[None])
        if gui.checkbox("Show References", refs):
            r.show_references[None] = 1
        else:
            r.show_references[None] = 0
            
        use_cache = bool(r.use_sdf_cache[None])
        new_cache = gui.checkbox("SDF Cache", use_cache)
        if new_cache != use_cache:
            r.use_sdf_cache[None] = int(new_cache)
            if new_cache:
                r.bake_sdf_grid()
                
        # Camera
        gui.text("Camera")
        if gui.button("Reset Camera"):
            r.camera.reset_camera()
        r.camera.orbit_mode = gui.checkbox("Auto-Orbit", r.camera.orbit_mode)

    def _draw_slicing(self, gui):
        r = self.renderer
        
        gui.text("Slice Selection")
        r.selected_slice = gui.slider_int("Index", r.selected_slice, 0, r.num_slices - 1)
        
        idx = r.selected_slice
        
        # State
        states = ["Off", "Normal", "Reverse", "Cut"]
        curr_state = r.slices[idx].state
        if gui.button(f"State: {states[curr_state]}"):
            r.slices[idx].state = (curr_state + 1) % 4
            
        # Visuals
        gui.text("Visuals")
        vis = r.slices[idx].visuals
        v_plane = bool(vis & 1)
        v_sdf = bool(vis & 2)
        v_field = bool(vis & 4)
        
        if gui.checkbox("Show Plane", v_plane): vis |= 1
        else: vis &= ~1
        
        if gui.checkbox("Show SDF", v_sdf): vis |= 2
        else: vis &= ~2
        
        if gui.checkbox("Show Field", v_field): vis |= 4
        else: vis &= ~4
        
        r.slices[idx].visuals = vis
        
        # Parameters
        gui.text("Parameters")
        r.slice_sdf_density = gui.slider_float("SDF Density", r.slice_sdf_density, 
                                                    r.slice_sdf_density_nom * 0.1, 
                                                    r.slice_sdf_density_nom * 10.0)
                                                    
        # Data vector: [nx, ny, nz, pos]
        d = r.slices[idx].data
        pos = d.w
        nx, ny, nz = d.x, d.y, d.z
        
        new_pos = gui.slider_float("Position", pos, 
                                        r.default_slice_pos - 10.0, 
                                        r.default_slice_pos + r.slice_height_max)
                                        
        gui.text("Normal Direction")
        nx = gui.slider_float("X", nx, -1.0, 1.0)
        ny = gui.slider_float("Y", ny, -1.0, 1.0)
        nz = gui.slider_float("Z", nz, -1.0, 1.0)
        
        # Normalize
        n = ti.Vector([nx, ny, nz])
        if n.norm_sqr() > 0.001:
            n = n.normalized()
            
        r.slices[idx].data = ti.Vector([n.x, n.y, n.z, new_pos])
        
        if gui.button("Reset Slice"):
            r.slices[idx].data = ti.Vector([0.0, 1.0, 0.0, r.default_slice_pos])
            r.slices[idx].state = 0

    def _draw_capture(self, gui):
        r = self.renderer
        gui.text("Video Capture")
        
        label = "Stop Recording" if r.is_recording else "Start Recording"
        if gui.button(label):
            if not r.is_recording:
                r.video_manager = ti.tools.VideoManager(
                    output_dir="./video_output", framerate=24, automatic_build=False)
                r.is_recording = True
            else:
                r.is_recording = False
                r.video_manager.make_video(gif=True, mp4=True)

    def _draw_field(self, gui):
        r = self.renderer
        gui.text("Field Visualization")
        
        vol = bool(r.show_field_volumetric[None])
        if gui.checkbox("Show Volumetric", vol):
            r.show_field_volumetric[None] = 1
        else:
            r.show_field_volumetric[None] = 0
            
        val = float(r.field_viz_density[None])
        new_val = gui.slider_float("Viz Density", val, 0.01, 2.0)
        r.field_viz_density[None] = new_val
        
        active = bool(r.enable_field_influence[None])
        if gui.checkbox("Apply to Geometry", active):
            r.enable_field_influence[None] = 1
        else:
            r.enable_field_influence[None] = 0
