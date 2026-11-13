"""
Tests/tripwire/sitecustomize.py
===============================
The plan's step-3 gate ("every registered suite passes with FLUIDFORM_BACKEND=wgsl
forced and no render kernel called"): put this directory first on PYTHONPATH and
``fluidform.scene_renderer.Scene``'s Taichi render kernels raise ``TaichiRenderCalled``
when called. ``Tests/tripwire/run.sh`` runs the suite that way.

Not imported by anything else; Python imports ``sitecustomize`` at startup.
"""
import importlib.abc
import importlib.machinery
import os
import sys

if os.environ.get("FLUIDFORM_RENDER_TRIPWIRE") == "1":
    TRIPPED = ("render_raster", "render_visibility", "render_raytrace_sample", "render_raytrace_motion",
               "composite_overlays", "_blend_accum", "_rt_clear", "_rt_tonemap", "_rt_tonemap_ema",
               "apply_overhang_overlay", "apply_feature_overlay", "_apply_highlight_overlay")

    class TaichiRenderCalled(RuntimeError):
        pass

    def _arm(module):
        scene = module.Scene
        for name in TRIPPED:
            if name not in scene.__dict__:
                continue

            def tripped(self, *a, _name=name, **k):
                raise TaichiRenderCalled(f"Scene.{_name}: Taichi's renderer ran with FLUIDFORM_BACKEND=wgsl forced")
            setattr(scene, name, tripped)

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname != "fluidform.scene_renderer":
                return None
            sys.meta_path.remove(self)
            spec = importlib.util.find_spec(fullname)
            sys.meta_path.insert(0, self)
            if spec is None or spec.loader is None:
                return spec
            loader = spec.loader
            orig_exec = loader.exec_module

            def exec_module(module):
                orig_exec(module)
                _arm(module)
            loader.exec_module = exec_module
            return spec

    import importlib.util
    sys.meta_path.insert(0, _Finder())
