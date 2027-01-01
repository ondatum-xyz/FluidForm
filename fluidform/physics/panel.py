"""The Structure section of the controls panel's Build tab (``fluidform.physics``).

A stress analysis of the parts that have a ``load_case`` (finite elements):
Analyse runs it, the readouts give the stress, safety factor and deflection,
and Show Stress colours the parts by von Mises stress. Core's Build tab draws
it through the extension hook (``fluidform.extensions``): `register` is listed
in ``fluidform._libraries.EXTENSIONS``, so this library is imported only when
the panel draws its Build tab.
"""

import traceback

import numpy as np

from ..controls.widgets import colour_bar, cycle_button, hint, readout, section


def register():
    """Register the Structure section with the extension hook."""
    from .. import extensions
    extensions.register_panel_section("build", "structure", draw_structure)
    from .flow_panel import draw_flow
    extensions.register_panel_section("flow", "flow", draw_flow)          # a tab of its own, once a scene has a flow


# Voxels along a part's longest side for the Structure analysis.
_FEA_RES = [32, 48, 64, 96]


def draw_structure(gui, r, state):
    """A stress analysis of the parts with a load case (``part.load_case``, set in
    the script with ``part.mechanical``): Analyse runs it (the solve on a worker
    thread, with its progress shown), the readouts give the stress, safety
    factor and deflection, and Show Stress colours the parts by von Mises
    stress, red at the yield stress. A part edited since its analysis loses it."""
    parts = [o for o in r.objects if getattr(o, "load_case", None) is not None]
    _collect(r, parts, state)
    _drop_stale(r, parts, state)
    results = getattr(r, "structure_results", None) or {}
    done = [results[id(o)] for o in parts if id(o) in results]
    job = state.get("structure_job")
    running = job is not None and job.running
    if not parts:
        summary = "No load case"
    elif running:
        summary = "Analysing"
    elif done:
        summary = f"Safety {min(x.percentile_safety(1.0) for x in done):.2g}"
    else:
        summary = "Not analysed"
    if not section(gui, state, "structure", "Structure", default_open=bool(parts), summary=summary):
        return
    if not parts:
        hint(gui, "To analyse a part here, give it a material and a load case in the script:",
             "part.mechanical = PLA; part.load_case = LoadCase(...)")
        return
    k = int(state.get("structure_res", 1))
    picked = cycle_button(gui, k, [str(n) for n in _FEA_RES], prefix="Resolution: ")
    if picked != k:
        state["structure_res"] = picked
    hint(gui, "Voxels along each part's longest side: finer is slower and more accurate")
    if running:
        readout(gui, job.status())
    elif gui.button("Analyse"):
        state["structure_msg"] = _start_structure(parts, _FEA_RES[int(state.get("structure_res", 1))], state)
        _collect(r, parts, state)                  # inline (tests), or a job that failed at once
        results = getattr(r, "structure_results", None) or {}
        done = [results[id(o)] for o in parts if id(o) in results]
        job = state.get("structure_job")
        if job is not None and job.running:
            readout(gui, job.status())
    for o in parts:
        res = results.get(id(o))
        if res is None:
            continue
        name = getattr(o, "display_name", None) or getattr(o, "name", None) or type(o).__name__
        if len(parts) > 1:
            readout(gui, f"{name}:")
        readout(gui, f"Peak Stress: {res.percentile_von_mises(99):.3g} MPa (99th pct; yield "
                     f"{res.material.yield_strength:g})")
        readout(gui, f"Safety Factor: {res.percentile_safety(1.0):.2g} (1st pct; worst voxel "
                     f"{res.safety_factor:.2g})")
        readout(gui, f"Max Deflection: {res.max_displacement:.3g} mm")
        if not res.converged:
            hint(gui, "The solve didn't converge: do the supports hold the part?", caution=True)
    if done:
        on = bool(state.get("structure_overlay", False))
        new_on = gui.checkbox("Show Stress", on)
        if new_on != on:
            state["structure_overlay"] = new_on
            _overlay(r, parts, new_on)
        if new_on:
            from .view import stress_ramp
            top = max(x.material.yield_strength for x in done)
            colours = [tuple(float(c) for c in row) for row in stress_ramp(np.linspace(0.0, 1.0, 21))]
            colour_bar(gui, colours, above=("Low stress", "Yield"), below=("0", f"{top:g} MPa"),
                       fallback=[("Low stress", colours[0]), ("Half the yield stress", colours[10]),
                                 ("At or past yield", colours[-1])])
        hint(gui, "Peak stress and safety are percentiles (99th, 1st): a voxel model's stress is singular"
                  " at sharp steps and point loads; the worst voxel is the strict figure")
    msg = state.get("structure_msg")
    if msg:
        hint(gui, msg, caution=True)


# Solve on a worker thread (the tests turn it off to run inline).
BACKGROUND = True


def _part_key(o):
    """What an analysis of ``o`` depends on: its shape (IR structure and
    parameters), its material and its load case. A changed key drops the result."""
    from ..ir import nodes
    from ..ir.from_scene import _fingerprint

    def region(x):
        return _fingerprint((nodes.structural_key(x.to_ir()), nodes.param_values(x.to_ir()))) \
            if hasattr(x, "to_ir") else x

    tree = o.to_ir()
    case = getattr(o, "load_case", None)
    items = tuple((type(i).__name__, _fingerprint(tuple(region(v) if f == "region" else v
                                                        for f, v in vars(i).items())))
                  for i in getattr(case, "items", ()))
    return _fingerprint((nodes.structural_key(tree), nodes.param_values(tree),
                         getattr(o, "mechanical", None), id(case), items))


class _StructureJob:
    """One Analyse press: each part voxelised and loaded on the UI thread (the
    voxeliser may use the GPU), then solved on a worker thread (NumPy only)."""

    def __init__(self, parts, resolution):
        from .fea import prepare_analysis
        self.items = [(o, _part_key(o), prepare_analysis(o, o.load_case, resolution=resolution)) for o in parts]
        self.results, self.error = {}, None
        self.at = (0, 0, float("nan"))          # (part index, iteration, residual)
        self.thread = None

    def start(self, background):
        if background:
            import threading
            self.thread = threading.Thread(target=self._run, name="fluidform-fea", daemon=True)
            self.thread.start()
        else:
            self._run()

    def _run(self):
        try:
            for k, (o, key, prep) in enumerate(self.items):
                def tick(it, res, k=k):
                    self.at = (k, it, res)
                self.results[id(o)] = (key, prep.run(progress=tick))
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            self.error = f"Analysis failed: {type(exc).__name__}: {exc}"

    @property
    def running(self):
        return self.thread is not None and self.thread.is_alive()

    def status(self):
        k, it, res = self.at
        part = f"part {k + 1} of {len(self.items)}, " if len(self.items) > 1 else ""
        return f"Analysing: {part}iteration {it}, residual {res:.1e}" if it else "Analysing: starting"


def _start_structure(parts, resolution, state):
    """Prepare and start an analysis; returns a message on failure, else None."""
    try:
        job = _StructureJob(parts, resolution)
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        return f"Analysis failed: {type(exc).__name__}: {exc}"
    state["structure_job"] = job
    job.start(BACKGROUND)
    return None


def _collect(r, parts, state):
    """Take a finished job's results (the part's key goes with each)."""
    job = state.get("structure_job")
    if job is None or job.running:
        return
    state.pop("structure_job")
    results = dict(getattr(r, "structure_results", None) or {})
    keys = dict(getattr(r, "structure_keys", None) or {})
    for oid, (key, res) in job.results.items():
        results[oid], keys[oid] = res, key
    r.structure_results, r.structure_keys = results, keys
    if job.error:
        state["structure_msg"] = job.error
    if state.get("structure_overlay"):
        _overlay(r, parts, True)


def _drop_stale(r, parts, state):
    """Forget the results of parts edited (shape, material or load case) since
    their analysis, and of parts no longer in the scene or loaded."""
    results = getattr(r, "structure_results", None)
    if not results:
        return
    keys = getattr(r, "structure_keys", None) or {}
    live = {id(o): o for o in parts}
    stale = [oid for oid in results if oid not in live or keys.get(oid) != _part_key(live[oid])]
    if not stale:
        return
    for oid in stale:
        results.pop(oid, None)
        keys.pop(oid, None)
        if oid in live:
            from .view import clear_stress
            clear_stress(live[oid])
    if any(oid in live for oid in stale):
        state["structure_msg"] = "A part changed since its analysis: Analyse again"
        r.sync_materials()


def _overlay(r, parts, on):
    from .view import clear_stress, show_stress
    results = getattr(r, "structure_results", None) or {}
    for o in parts:
        if on and id(o) in results:
            show_stress(o, results[id(o)], vmax="yield")
        else:
            clear_stress(o)
    r.sync_materials()
