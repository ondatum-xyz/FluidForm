"""Build tab — preparing the part to print: overhangs, analysis, export.

Printability shows the build-direction overhang overlay and its settings,
and runs PrintabilityAnalyser on demand. Structure analyses the parts that
have a ``load_case`` (finite elements) and shows their stress on the
surface: ``fluidform.physics`` draws it through the extension hook
(``fluidform.extensions``), since core never imports a domain library.
Printed Objects sets which objects
are the part (each object's ``printed`` flag, e.g. the heat exchanger's
fluids aren't): the overlay, the analysis and the exports all use it.
Export writes the printed part to files under ``exports/`` in the working
directory (GGUI has no file picker) and reports what it wrote.
"""

import math
import os
import re
import traceback

from .. import extensions
from ..vec import Vec
from .widgets import colour_bar, cycle_button, f32_eq, hint, item_row, readout, section, slider

# Build directions the Printability section offers (GGUI has no dropdown).
_AXES = [("+Y", (0.0, 1.0, 0.0)), ("-Y", (0.0, -1.0, 0.0)),
         ("+X", (1.0, 0.0, 0.0)), ("-X", (-1.0, 0.0, 0.0)),
         ("+Z", (0.0, 0.0, 1.0)), ("-Z", (0.0, 0.0, -1.0))]
# Samples of the overlay's colour ramp the Build tab's colour bar is drawn
# from, 0° (a wall) to 90° (a flat ceiling): enough that the bar's linear
# ramps between them match the overlay's curves.
_RAMP_SAMPLES = 46
# Export resolutions: samples along the part's longest axis. A fixed set,
# not a slider, so a session compiles and allocates for a handful at most.
_RESOLUTIONS = [128, 256, 384, 512]
EXPORT_DIR = "exports"


def draw(gui, renderer, state):
    r = renderer
    _printability(gui, r, state)
    _min_feature(gui, r, state)
    _library_sections(gui, r, state)
    _printed_objects(gui, r, state)
    _export(gui, r, state)


# --- Printability -------------------------------------------------------

def _printability(gui, r, state):
    """Overhang analysis: the build-direction overlay and its settings.

    The overlay is drawn by the Direct tier only, and needs a build volume
    (it supplies the build direction and the self-supporting angle). Both
    prerequisites stay visible as hints rather than hiding the toggle
    (issue #51)."""
    bv = r.build_volume
    on = bool(r.show_overhang)
    if not section(gui, state, "printability", "Printability", default_open=bv is not None,
                   summary="Overhangs on" if on else "Overhangs off"):
        return
    new_on = gui.checkbox("Show Overhangs", on)
    if new_on != on:
        r.show_overhang = new_on
    if bv is None:
        hint(gui, "No build volume in this scene, so there's nothing to check against", caution=True)
        return

    deg = float(bv.self_supporting_angle_deg)
    new_deg = slider(gui, "Max Overhang", deg, 20.0, 70.0, unit="°", digits=0)
    if not f32_eq(new_deg, deg):
        bv.self_supporting_angle_deg = float(new_deg)
        bv.self_supporting_angle = math.radians(float(new_deg))
    hint(gui, "From vertical: a face leaning further than this past vertical needs support")

    alpha = float(r.overhang_overlay_alpha)
    new_alpha = slider(gui, "Opacity", alpha, 0.1, 1.0)
    if not f32_eq(new_alpha, alpha):
        r.overhang_overlay_alpha = float(new_alpha)

    d = bv.build_direction
    current = max(range(len(_AXES)), key=lambda k: sum(a * b for a, b in zip(_AXES[k][1], (d[0], d[1], d[2]))))
    picked = cycle_button(gui, current, [name for name, _ in _AXES], prefix="Build Direction: ")
    if picked != current:
        bv.build_direction = Vec(_AXES[picked][1])

    if on:
        _overhang_scale(gui, deg, state)

    if gui.button("Analyse"):
        _analyse(r)
    report = getattr(r, "printability_report", None)
    if report is not None:
        if report.n_surface_voxels == 0:
            hint(gui, "Nothing to analyse: no printed object in the build volume", caution=True)
        else:
            frac = report.overhang_fraction
            readout(gui, f"Needs Support: {frac * 100:.1f}% of surface" if frac > 0 else "Needs Support: None")
            if frac > 0:
                readout(gui, f"Worst Overhang: {report.max_overhang_angle_deg:.0f}° past the limit")
            readout(gui, f"Part Height: {report.build_height:.1f} mm")
            if r._printability_key != _analysis_key(r):
                hint(gui, "Settings have changed since this analysis", caution=True)
            hint(gui, "Approximate: sampled on a 64³ grid across the build volume."
                      " Faces resting on the build plate don't count")


def _overhang_scale(gui, deg, state):
    """The overlay's colour scale, from a vertical face (0°) to a flat
    ceiling (90°), with the self-supporting limit marked. The colours come
    from the overlay's own colour function (scene_renderer.overhang_ramp),
    re-sampled only when the limit changes."""
    cached = state.get("_overhang_ramp")
    if cached is None or not f32_eq(cached[0], deg):
        from ..scene_renderer import OVERHANG_NEAR, OVERHANG_OK, OVERHANG_OVER, overhang_ramp
        ramp = overhang_ramp(_RAMP_SAMPLES, math.radians(deg))
        fallback = [("Faces up or sideways", OVERHANG_OK),
                    ("Faces down but prints, yellower near the limit", OVERHANG_NEAR),
                    ("Overhang that needs support, redder when flatter", OVERHANG_OVER)]
        cached = (deg, [tuple(float(c) for c in row[:3]) for row in ramp], fallback)
        state["_overhang_ramp"] = cached
    colour_bar(gui, cached[1], marks=[(deg / 90.0, f"{deg:.0f}°")],
               above=("Self-supporting", "Needs support"), below=("0°", "90°"), fallback=cached[2])
    hint(gui, "Overhang from vertical: up to the mark prints unsupported, past it needs support."
              " Faces up or sideways get the lightest green")


def _analysis_key(r):
    """What a printability analysis depends on, to tell when it's stale."""
    bv = r.build_volume
    d = bv.build_direction
    return (round(float(bv.self_supporting_angle_deg), 3), (float(d[0]), float(d[1]), float(d[2])),
            tuple((bool(getattr(o, "printed", True)), bool(getattr(o, "enabled", True)))
                  for o in r.objects))


def _analyse(r):
    """Run PrintabilityAnalyser over the printed objects and keep its report
    on the scene. The analyser is made once per build volume and reused."""
    from ..printability import PrintabilityAnalyser
    analyser = getattr(r, "_printability_analyser", None)
    if analyser is None or analyser._bv is not r.build_volume:
        analyser = r._printability_analyser = PrintabilityAnalyser(r)
    r.printability_report = analyser.analyse(printed_only=True)
    r._printability_key = _analysis_key(r)


# --- Minimum Feature ----------------------------------------------------

def _min_feature(gui, r, state):
    """Walls and gaps below the smallest size the printer can make (issue
    #208): Check runs Printability.FeatureSizeChecker over the printed
    objects and the viewport tints the offenders (Direct quality only)."""
    report = r.feature_report
    on = bool(r.show_feature_overlay)
    if not section(gui, state, "min_feature", "Minimum Feature", default_open=False,
                   summary="Overlay on" if on else "Overlay off"):
        return
    size = float(state.get("min_feature", 0.4))
    new_size = slider(gui, "Min Size", size, 0.1, 5.0, unit=" mm", digits=2)
    if not f32_eq(new_size, size):
        state["min_feature"] = float(new_size)
        size = float(new_size)
    hint(gui, "Smallest wall or gap the printer can make, e.g. the nozzle width")
    if gui.button("Check"):
        state["min_feature_msg"] = _check_features(r, size)
    if report is not None:
        new_on = gui.checkbox("Show Flagged Features", on)
        if new_on != on:
            r.show_feature_overlay = new_on
        if report.is_ok:
            readout(gui, f"All features at least {report.min_feature_size:g} mm")
        else:
            readout(gui, f"Thin Walls: {len(report.regions_of('thin_solid'))} regions")
            readout(gui, f"Narrow Gaps: {len(report.regions_of('thin_gap'))} regions")
            hint(gui, "Walls are magenta, gaps cyan in the viewport")
        if not report.resolution_ok:
            hint(gui, f"Too coarse to be reliable: needs {report.recommended_resolution}³", caution=True)
        if abs(report.min_feature_size - size) > 1e-6:
            hint(gui, "Min Size has changed since this check", caution=True)
    msg = state.get("min_feature_msg")
    if msg:
        hint(gui, msg, caution=msg.startswith("Check failed"))


def _check_features(r, size):
    """Run the check; returns a message to show on failure, else None."""
    try:
        r.check_min_feature(size)
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        return f"Check failed: {type(exc).__name__}: {exc}"
    return None


# --- Library sections ----------------------------------------------------

def _library_sections(gui, r, state):
    """Sections a domain library adds to this tab (Structure, from
    ``fluidform.physics``), through the extension hook: the library is imported
    here, the first time the tab is drawn, never by core itself."""
    for s in extensions.panel_sections("build"):
        s.draw(gui, r, state)


def _structure(gui, r, state):
    """The Structure section alone (``fluidform.physics.panel.draw_structure``)."""
    s = extensions.panel_section("build", "structure")
    if s is not None:
        s.draw(gui, r, state)


# --- Printed Objects ----------------------------------------------------

def _printed_objects(gui, r, state):
    if not r.objects:
        return
    printed = [bool(getattr(o, "printed", True)) for o in r.objects]
    if not section(gui, state, "printed_objects", "Printed Objects", default_open=False,
                   summary=f"{sum(printed)} of {len(printed)}"):
        return
    hint(gui, "The part: overhangs, analysis and export use these. Leave out fluids and the like")
    changed = False
    for i, obj in enumerate(r.objects):
        name = getattr(obj, "display_name", None) or getattr(obj, "name", None) or obj.__class__.__name__
        now, _ = item_row(gui, i, name, printed[i])
        if now != printed[i]:
            obj.printed = now
            changed = True
    if changed:
        r.sync_overhang_mask()


# --- Export -------------------------------------------------------------

def _export(gui, r, state):
    if not section(gui, state, "export", "Export", default_open=False):
        return
    res_i = state.get("export_res", 1)
    state["export_res"] = cycle_button(gui, res_i, [str(n) for n in _RESOLUTIONS], prefix="Resolution: ")
    resolution = _RESOLUTIONS[state["export_res"]]
    hint(gui, "Samples along the part's longest side; higher is finer and slower")

    base = os.path.join(EXPORT_DIR, _slug(getattr(r, "name", "") or "scene"))
    if gui.button("Export STL"):
        state["export_msg"] = _run(lambda: _stl(r, base + ".stl", resolution))
    if gui.button("Export Material STLs"):
        state["export_msg"] = _run(lambda: _stl_per_material(r, base, resolution))

    printed = [o for o in r.objects if getattr(o, "printed", True) and getattr(o, "enabled", True)]
    from ..step_writer import step_unsupported_reason
    if getattr(r, "has_grid_edits", False):
        hint(gui, "STEP can't hold this part's grid edits (shell, offset...); export STL instead")
    elif printed and all(step_unsupported_reason(o) is None for o in printed):
        if gui.button("Export STEP"):
            state["export_msg"] = _run(lambda: _step(r, base + ".step"))
    else:
        hint(gui, "STEP needs a part made only of plain Box, Sphere and Cylinder primitives;"
                  " export STL instead")

    from ..scene_io import can_save
    savable = sum(1 for o in r.objects if can_save(o))
    if savable:
        if gui.button("Save Scene"):
            state["export_msg"] = _run(lambda: _save(r, base + ".json", savable))
        if savable < len(r.objects):
            hint(gui, f"A scene file holds {savable} of {len(r.objects)} objects; the others are custom types",
                 caution=True)
    else:
        hint(gui, "None of this scene's objects can go in a scene file: they're custom types")

    msg = state.get("export_msg")
    if msg:
        ok, text = msg
        hint(gui, text, caution=not ok)


def _saved(path, detail=""):
    """A short confirmation: the file's name, then where it is (relative to
    the working directory when that's short). A long path is one word the
    panel can't wrap."""
    folder = os.path.dirname(os.path.abspath(path))
    rel = os.path.relpath(folder)
    where = rel if not rel.startswith("..") and len(rel) <= 24 else os.path.basename(folder)
    return f"Saved {os.path.basename(path)}{detail} in {where}/"


def _slug(name):
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "scene"


def _run(action):
    """Run an export; returns (ok, message) for the panel. Failures are
    reported there (and the traceback printed), not raised into the UI."""
    try:
        os.makedirs(EXPORT_DIR, exist_ok=True)
        return action()
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        return False, f"Export failed: {type(exc).__name__}: {exc}"


def _stl(r, path, resolution):
    from ..marching_cubes import MarchingCubes
    mesh = MarchingCubes.export_sdf_to_stl(r, path, resolution=resolution, printed_only=True)
    if mesh is None:
        return False, "Nothing to export: no printed surface in the scene"
    return True, _saved(path, f", {len(mesh.faces):,} triangles,")


def _stl_per_material(r, base, resolution):
    from ..marching_cubes import MarchingCubes
    written = MarchingCubes.export_multi_material_stl(r, base, resolution=resolution, printed_only=True)
    if not written:
        return False, "Nothing to export: no printed surface in the scene"
    return True, _saved(base + "_mat*.stl", f", {len(written)} files,")


def _step(r, path):
    with r.printed_only():
        ok = r.export_step(path, analytic=True)
    return (True, _saved(path)) if ok else (False, "Nothing to export: no printed primitives")


def _save(r, path, savable):
    from ..scene_io import save_scene
    save_scene(r, path)
    return True, _saved(path, f", {savable} of {len(r.objects)} objects,")
