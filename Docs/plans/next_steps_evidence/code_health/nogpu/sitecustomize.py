"""Hide every wgpu adapter: put this folder first on PYTHONPATH.
wgpu.gpu.request_adapter_sync (and friends) raise RuntimeError, as wgpu does on a
machine with no adapter, so fluidform.ir.wgsl_run.available() is False."""
import os
if os.environ.get("FF_HIDE_GPU", "1") == "1":
    try:
        import wgpu
        def _no_adapter(*a, **k):
            raise RuntimeError("No adapter (hidden by code_health/nogpu/sitecustomize.py)")
        for name in ("request_adapter_sync", "request_adapter_async", "enumerate_adapters_sync",
                     "enumerate_adapters_async"):
            if hasattr(wgpu.gpu, name):
                setattr(wgpu.gpu, name, _no_adapter)
    except ImportError:
        pass
