"""Material tab — live material editor for the picked object."""

from .widgets import f32_eq, hint, heading, FORM


def draw(gui, renderer, state):
    from fluidform.geometry_object import Material
    r = renderer

    obj = r.picked_object
    if obj is None:
        heading(gui, "No object selected.")
        hint(gui, "Ctrl+Click an object, or click its name in the Object tab.")
        return

    gui.text(f"[{r.picked_object_id}] {getattr(obj, 'display_name', obj.__class__.__name__)}", color=FORM)

    mat = obj.material
    cr          = float(mat.color[0])
    cg          = float(mat.color[1])
    cb          = float(mat.color[2])
    alpha       = float(mat.alpha)
    metallic    = float(mat.metallic)
    roughness   = float(mat.roughness)
    ior         = float(mat.ior)
    emissivity  = float(mat.emissivity)
    rr          = float(mat.radiance[0])
    rg          = float(mat.radiance[1])
    rb          = float(mat.radiance[2])

    heading(gui, "Color")
    new_cr, new_cg, new_cb = gui.color_edit_3("Color", (cr, cg, cb))
    new_alpha       = gui.slider_float("Alpha",       alpha,       0.0, 1.0)
    new_metallic    = gui.slider_float("Metallic",    metallic,    0.0, 1.0)
    new_roughness   = gui.slider_float("Roughness",   roughness,   0.0, 1.0)
    new_ior         = gui.slider_float("IOR",         ior,         1.0, 3.0)
    if new_alpha >= 0.99:
        hint(gui, "IOR only affects refraction — Alpha is opaque, so it's a no-op", caution=True)
    new_emissivity  = gui.slider_float("Emissivity",  emissivity,  0.0, 1.0)
    heading(gui, "Radiance")
    new_rr, new_rg, new_rb = gui.color_edit_3("Radiance", (rr, rg, rb))
    if new_emissivity <= 0.001:
        hint(gui, "Radiance only contributes when Emissivity > 0", caution=True)

    changed = (
        not f32_eq(new_cr, cr) or not f32_eq(new_cg, cg) or not f32_eq(new_cb, cb)
        or not f32_eq(new_alpha, alpha) or not f32_eq(new_metallic, metallic)
        or not f32_eq(new_roughness, roughness) or not f32_eq(new_ior, ior)
        or not f32_eq(new_emissivity, emissivity)
        or not f32_eq(new_rr, rr) or not f32_eq(new_rg, rg) or not f32_eq(new_rb, rb)
    )
    if changed:
        obj.material = Material(
            color       = (new_cr, new_cg, new_cb),
            alpha       = new_alpha,
            metallic    = new_metallic,
            roughness   = new_roughness,
            ior         = new_ior,
            diffusivity = mat.diffusivity,
            emissivity  = new_emissivity,
            radiance    = (new_rr, new_rg, new_rb),
            coat        = mat.coat,              # no sliders for these: keep them
            coat_roughness = mat.coat_roughness,
            attenuation_distance = mat.attenuation_distance,
            scatter     = mat.scatter,
            anisotropy  = mat.anisotropy,
        )
        # Phase 21 (#38): material-only edit — cheap path bulk-uploads just
        # the material struct fields and skips BVH/grid invalidation (no
        # bounds changed). _rt_clear() is not called here: sync_materials()
        # sets _scene_dirty, and render() restarts accumulation gracefully on
        # the next frame (Phase 8 RT dynamic scene support).
        r.sync_materials()
