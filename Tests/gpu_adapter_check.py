"""
Tests/gpu_adapter_check.py
==========================
Helpers for the GPU jobs (.github/workflows/gpu-software.yml, gpu-metal.yml).

    python Tests/gpu_adapter_check.py Vulkan   # FluidForm's adapter is on Vulkan, or exit 1
    python Tests/gpu_adapter_check.py --suites # the suites that run on wgpu, for run_tests.py

The check opens the device the way the renderer does (``wgsl_run._get_device``),
prints the adapter and its limits, and runs one small evaluation and one small
render, so a backend that can't build the pipelines fails here first.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Tests"))

# Suites that render or evaluate on wgpu but carry no gpu tag.
_WGSL_PREFIXES = ("wgsl_", "wgpu_")
_SKIP_TAGS = {"slow", "macos", "timing"}


def gpu_suites() -> list[str]:
    import run_tests
    out = []
    for s in run_tests.SUITES:
        tags = set(s.get("tags", ()))
        if tags & _SKIP_TAGS:
            continue
        if tags & {"gpu", "needs_gpu"} or s["name"].startswith(_WGSL_PREFIXES):
            out.append(s["name"])
    return out


def check(backend: str) -> int:
    import numpy as np
    from fluidform.ir import wgsl_run

    dev = wgsl_run._get_device()
    info = dict(dev.adapter.info)
    print("adapter:", info)
    keys = ("max-storage-buffers-per-shader-stage", "max-storage-buffer-binding-size",
            "max-buffer-size", "max-compute-workgroup-size-x", "max-compute-invocations-per-workgroup")
    print("limits: ", {k: dev.limits[k] for k in keys if k in dev.limits})
    if info.get("backend_type") != backend:
        print(f"FAIL: wanted {backend}, got {info.get('backend_type')}")
        return 1

    from fluidform import Box, Camera, Gyroid, Scene, Sphere
    s = Sphere(center=(0.0, 0.0, 0.0), radius=10.0)
    pts = np.array([[0, 0, 0], [10, 0, 0], [20, 0, 0]], dtype=np.float32)
    got = np.asarray(wgsl_run.compile(s.to_ir()).evaluate(pts))
    print("sphere at 0, 10, 20 mm:", np.round(got, 4))
    if not np.allclose(got, [-10, 0, 10], atol=1e-3):
        print("FAIL: wrong distances")
        return 1

    part = Box(center=(0.0, 0.0, 0.0), bounds=(8.0, 8.0, 8.0))
    part.intersection(Gyroid(period=6.0, thickness=0.5), k=0.0)
    scene = Scene(name="check", res=(64, 64), objects=[part], headless=True,
                  camera=Camera((20.0, 16.0, 24.0), (0.0, 0.0, 0.0)))
    img = np.asarray(scene.render_image(samples=4, res=(64, 64)))
    print("render:", img.shape, img.dtype, "mean", float(img.mean()))
    if not np.isfinite(img).all() or float(img.std()) == 0.0:
        print("FAIL: blank or non-finite render")
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    if sys.argv[1:] == ["--suites"]:
        print(" ".join(gpu_suites()))
        sys.exit(0)
    sys.exit(check(sys.argv[1]))
