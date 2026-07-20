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
        self.tabs = ["Controls", "Slicing"]
        if self.renderer.has_field:
            self.tabs.append("Field")
        # Material editor tab is opt-in: requires material_selection=True on the
        # Scene so that the object picker is also active (tab is useless without it).
        if getattr(self.renderer, "material_selection", False):
            self.tabs.append("Material")
        if self.renderer.fluid_systems:
            self.tabs.append("Fluid")

        # Fluid spawn parameters (persistent UI state)
        self._fluid_spawn_count = 200
        self._fluid_spawn_height = 5.0
        self._fluid_spawn_size  = 2.0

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
            elif self.current_tab == "Field":
                self._draw_field(w)
            elif self.current_tab == "Material":
                self._draw_material(w)
            elif self.current_tab == "Fluid":
                self._draw_fluid(w)

    def _draw_controls(self, gui):
        r = self.renderer
        
        # FPS
        gui.text(f"FPS: {r._fps:.1f}")

        # Render Quality — single slider from instant single-surface shading
        # up to the full progressive multi-bounce path tracer.
        gui.text("Render Quality")
        tier_names = ["Single Surface", "Reflections", "High Detail", "Ray Traced"]
        current_tier = 3 if r.render_mode[None] == 1 else int(r.raster_quality[None])
        new_tier = gui.slider_int("Quality", current_tier, 0, 3)
        if new_tier != current_tier:
            r.set_render_tier(new_tier)
        gui.text(f"Tier: {tier_names[current_tier]}")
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
                
        # Skylight (diffuse ambient fill)
        gui.text("Skylight")
        sky_on = bool(r.skylight_enabled[None])
        new_sky = gui.checkbox("Skylight Enabled", sky_on)
        if new_sky != sky_on:
            r.skylight_enabled[None] = int(new_sky)
        if new_sky:
            r.skylight_intensity[None] = gui.slider_float(
                "Skylight Intensity",
                float(r.skylight_intensity[None]), 0.0, 2.0)

        # Phase 10: Adaptive LOD
        gui.text("Lattice LOD")
        lod_on = bool(r.lod_enabled[None])
        if gui.checkbox("LOD Enabled", lod_on):
            r.lod_enabled[None] = 1
        else:
            r.lod_enabled[None] = 0
        if lod_on:
            r.lod_factor[None] = gui.slider_float("LOD Factor", float(r.lod_factor[None]), 0.0, 2.0)
            r.lod_near[None]   = gui.slider_float("LOD Near",   float(r.lod_near[None]),   0.0, 50.0)
            r.lod_far[None]    = gui.slider_float("LOD Far",    float(r.lod_far[None]),     1.0, 200.0)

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

        strength = float(r.field_influence_strength[None])
        new_strength = gui.slider_float("Influence Strength", strength, 0.0, 2.0)
        r.field_influence_strength[None] = new_strength

    @staticmethod
    def _f32_eq(a: float, b: float) -> bool:
        """Compare two floats with f32 epsilon tolerance.

        Taichi GGUI sliders return values with float32 precision.  Reading
        material properties from Python gives float64.  A direct ``!=``
        comparison can return True every frame even when no slider has moved
        (due to the f32→f64 round-trip), causing a spurious sync_objects_to_gpu
        call and full BVH rebuild on every render() call.
        """
        return abs(a - b) < 1e-6

    def _draw_material(self, gui):
        from fluidform.GeometryObject import Material
        r = self.renderer

        obj = r.picked_object
        if obj is None:
            gui.text("No object selected.")
            gui.text("Ctrl+Click to select.")
            return

        gui.text(f"[{r.picked_object_id}] {obj.__class__.__name__}")
        gui.text("---")

        mat = obj.material
        cr          = float(mat.color[0])
        cg          = float(mat.color[1])
        cb          = float(mat.color[2])
        alpha       = float(mat.alpha)
        metallic    = float(mat.metallic)
        roughness   = float(mat.roughness)
        ior         = float(mat.ior)
        diffusivity = float(mat.diffusivity)
        emissivity  = float(mat.emissivity)
        rr          = float(mat.radiance[0])
        rg          = float(mat.radiance[1])
        rb          = float(mat.radiance[2])

        gui.text("Color")
        new_cr  = gui.slider_float("Color R",    cr,          0.0, 1.0)
        new_cg  = gui.slider_float("Color G",    cg,          0.0, 1.0)
        new_cb  = gui.slider_float("Color B",    cb,          0.0, 1.0)
        new_alpha       = gui.slider_float("Alpha",       alpha,       0.0, 1.0)
        new_metallic    = gui.slider_float("Metallic",    metallic,    0.0, 1.0)
        new_roughness   = gui.slider_float("Roughness",   roughness,   0.0, 1.0)
        new_ior         = gui.slider_float("IOR",         ior,         1.0, 3.0)
        new_diffusivity = gui.slider_float("Diffusivity", diffusivity, 0.0, 1.0)
        new_emissivity  = gui.slider_float("Emissivity",  emissivity,  0.0, 1.0)
        gui.text("Radiance")
        new_rr  = gui.slider_float("Rad R",      rr,          0.0, 5.0)
        new_rg  = gui.slider_float("Rad G",      rg,          0.0, 5.0)
        new_rb  = gui.slider_float("Rad B",      rb,          0.0, 5.0)

        eq = self._f32_eq
        changed = (
            not eq(new_cr, cr) or not eq(new_cg, cg) or not eq(new_cb, cb)
            or not eq(new_alpha, alpha) or not eq(new_metallic, metallic)
            or not eq(new_roughness, roughness) or not eq(new_ior, ior)
            or not eq(new_diffusivity, diffusivity) or not eq(new_emissivity, emissivity)
            or not eq(new_rr, rr) or not eq(new_rg, rg) or not eq(new_rb, rb)
        )
        if changed:
            obj.material = Material(
                color       = ti.Vector([new_cr, new_cg, new_cb]),
                alpha       = new_alpha,
                metallic    = new_metallic,
                roughness   = new_roughness,
                ior         = new_ior,
                diffusivity = new_diffusivity,
                emissivity  = new_emissivity,
                radiance    = ti.Vector([new_rr, new_rg, new_rb]),
            )
            r.sync_objects_to_gpu()
            # _rt_clear() no longer called here: sync_objects_to_gpu sets
            # _scene_dirty, and render() restarts accumulation gracefully on
            # the next frame (Phase 8 RT dynamic scene support).

    def _draw_fluid(self, gui):
        r = self.renderer

        # --- Physics controls ---
        gui.text("Physics")
        r.fluid_paused = gui.checkbox("Paused", r.fluid_paused)

        if r.fluid_paused:
            if gui.button("Step"):
                dt = (1.0 / 30.0) * r.fluid_speed
                for fs in r.fluid_systems:
                    fs.update(dt)

        new_speed = gui.slider_float("Speed", r.fluid_speed, 0.1, 3.0)
        r.fluid_speed = new_speed

        gui.text("--------------------------------")

        # --- Spawn controls ---
        gui.text("Spawn Controls")
        self._fluid_spawn_count  = gui.slider_int(  "Count",  self._fluid_spawn_count,  50, 1000)
        self._fluid_spawn_height = gui.slider_float("Height", self._fluid_spawn_height, 1.0, 15.0)
        self._fluid_spawn_size   = gui.slider_float("Size",   self._fluid_spawn_size,   0.5,  5.0)

        if gui.button("Spawn Particles"):
            center = ti.Vector([0.0, self._fluid_spawn_height, 0.0])
            for fs in r.fluid_systems:
                fs.spawn_cube(self._fluid_spawn_count, center, self._fluid_spawn_size)

        if gui.button("Reset Particles"):
            for fs in r.fluid_systems:
                fs.reset()
