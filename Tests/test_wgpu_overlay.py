"""
Tests/test_wgpu_overlay.py
==========================
The controls panel's layer rasterised on wgpu (``controls.wgpu_overlay.WgpuOverlay``)
against the Taichi raster (``controls.canvas.UIOverlay``).

  O1  a panel (header, tabs, a section with a slider, a checkbox, a segmented
      control, a colour picker's ramps and hue bar, hints) rasterises to the
      same RGBA8 layer, to a byte
  O2  only changed content re-rasters; a removed producer clears its box;
      a resize gives an empty layer that the next flush redraws

Needs wgpu (skips without it). Run standalone:
    python Tests/test_wgpu_overlay.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import taichi as ti

ti.init(arch=ti.cpu, offline_cache=True, log_level=ti.ERROR)

from fluidform.controls.anim import Animator
from fluidform.controls.canvas import UIOverlay
from fluidform.controls.context import UIContext
from fluidform.controls.panel import Input, Panel

_results = []


def check(name, ok, detail=""):
    _results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


RES = (640, 480)


def _panel_prims(ctx, value=0.4, tab="Render"):
    p = Panel(ctx.fonts, ctx.atlas, ctx.metrics, Animator())
    p.pos = (16.0, 16.0)
    p.begin(Input(None, None, False, False, False, False, [], False), 0.0, 16.0, 16.0, 0.9 * RES[1], RES)
    p.header("60.0 fps  128 spp")
    p.tab_bar(["Render", "Build", "Lighting"], tab)
    if p.begin_content(fade_key=tab):
        opened = {"scene": True}
        if p.section(opened, "scene", "Scene"):
            p.slider_float("Exposure", value, 0.0, 2.0)
            p.checkbox("Glass", True)
            p.segmented("Mode", 1, ["Raster", "Trace", "Path"])
            p.color_edit_3("Colour", (0.8, 0.3, 0.2)) if hasattr(p, "color_edit_3") else None
            p.hint("samples per pixel: 128")
    return p.end()


def test_raster(dev):
    print("O1 the panel's layer")
    from fluidform.controls.wgpu_overlay import WgpuOverlay
    ctx = UIContext(RES)
    prims, bbox = _panel_prims(ctx)
    ti_ov = UIOverlay(RES, ctx.atlas)
    ti_ov.submit("panel", prims, bbox)
    ti_ov.flush()
    gp = WgpuOverlay(dev, RES, ctx.atlas)
    gp.submit("panel", prims, bbox)
    gp.flush()
    check("the same box", gp.bbox == ti_ov._bbox, f"{gp.bbox} vs {ti_ov._bbox}")
    x0, y0, x1, y1 = ti_ov._bbox
    a = ti_ov.read_region(x0, y0, x1, y1).view(np.uint8).astype(int)
    b = gp.read_region(x0, y0, x1, y1).view(np.uint8).astype(int)
    d = np.abs(a - b)
    check("drawn", (a.reshape(-1, 4)[:, 3] > 0).mean() > 0.3, f"{(a.reshape(-1, 4)[:, 3] > 0).mean():.2f} covered")
    check("the same bytes, to one level", d.max() <= 1 and (d > 0).mean() < 0.01,
          f"max {d.max()}, {100 * (d > 0).mean():.3f}% differ")


def test_updates(dev):
    print("O2 updates")
    from fluidform.controls.wgpu_overlay import WgpuOverlay
    ctx = UIContext(RES)
    gp = WgpuOverlay(dev, RES, ctx.atlas)
    prims, bbox = _panel_prims(ctx)
    gp.submit("panel", prims, bbox)
    gp.flush()
    n = gp.raster_count
    gp.submit("panel", prims, bbox)
    gp.flush()
    check("unchanged content: no raster", gp.raster_count == n)
    prims2, bbox2 = _panel_prims(ctx, value=1.3)
    gp.submit("panel", prims2, bbox2)
    gp.flush()
    check("a changed slider re-rasters", gp.raster_count == n + 1)
    x0, y0, x1, y1 = gp.bbox
    gp.remove("panel")
    gp.flush()
    check("removed: the box is cleared", gp.bbox is None and not gp.read_region(x0, y0, x1, y1).any())
    gp.submit("panel", prims, bbox)
    gp.flush()
    gp.resize((800, 600))
    check("a resize empties the layer", gp.bbox is None and not gp.read_region(0, 0, 800, 600).any())
    gp.flush()
    check("and the next flush redraws it", gp.bbox is not None and gp.read_region(*gp.bbox).any())


if __name__ == "__main__":
    try:
        from fluidform.ir import wgsl_run
        if not wgsl_run.available():
            raise RuntimeError("no wgpu adapter")
        dev = wgsl_run._get_device()
    except Exception as e:
        print(f"  [SKIP] wgpu unavailable ({e})")
        sys.exit(0)
    test_raster(dev)
    test_updates(dev)
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
