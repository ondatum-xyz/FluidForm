"""Denoising path-traced images with Intel Open Image Denoise (OIDN).

Optional: ``pip install fluidform[denoise]`` installs the ``pyoidn`` binding, which
ships the OIDN library. Everything else in FluidForm works without it; asking for a
denoised render without it raises an ``ImportError`` saying what to install.

The path tracer feeds it linear radiance (before exposure and tone mapping) with two
guides, the albedo and the normal of each pixel's first surface, which keep edges,
textures and fine lattice struts sharp (``wgsl_run.PathSession.denoise``). Use it
through ``Scene.render_image(denoise=True)`` / ``save_image``, or the Render tab's
Denoise toggle in the viewer.

OIDN runs on the GPU where it can (Metal on Apple silicon; CUDA, HIP or SYCL where the
library has them), else on the CPU: on an M-series Mac a 1600 x 900 frame takes about
0.1 s on Metal against 1 s on the CPU. :func:`device_name` says which one it uses.

Experimental: this module's API may change between minor releases, and it may move
to a separate package. If it moves, the old import keeps working, with a deprecation
warning, for at least one release.
"""
import threading

import numpy as np

__all__ = ["available", "device_name", "denoise"]

QUALITIES = ("high", "balanced", "fast")

_INSTALL = "denoising needs Open Image Denoise: pip install 'fluidform[denoise]' (the pyoidn package)"

_available = None
_lock = threading.Lock()
_state = {}     # kind -> _Runner, created on first use


def available() -> bool:
    """True if Open Image Denoise can be loaded (checked once per process)."""
    global _available
    if _available is None:
        try:
            _oidn()
            _available = True
        except ImportError:
            _available = False
    return _available


def _oidn():
    try:
        import pyoidn
    except ImportError as e:  # missing, or its OIDN library won't load
        raise ImportError(_INSTALL) from e
    return pyoidn


class _Runner:
    """One OIDN device with a filter and buffers, rebuilt when the image size or the
    guides change. GPU devices take device buffers (written and read here); the CPU one
    reads and writes the arrays in place."""

    def __init__(self, oidn, kind):
        self.oidn, self.kind = oidn, kind
        self.device = oidn.Device(kind)
        err = self.device.get_error()  # "unsupported device type: …"
        if err:
            raise RuntimeError(err)
        self.device.commit()
        err = self.device.get_error()
        if err:
            raise RuntimeError(err)
        self.filter = None
        self.key = None
        self.bufs = {}

    def _setup(self, shape, names, quality):
        o = self.oidn
        key = (shape, names, quality)
        if key == self.key:
            return
        self.release_images()
        h, w = shape[:2]
        self.filter = o.Filter(self.device, o.OIDN_FILTER_TYPE_RT)
        nbytes = h * w * 12
        for name in names + ("output",):
            if self.kind != o.OIDN_DEVICE_TYPE_CPU:
                self.bufs[name] = o.Buffer(self.device, nbytes)
                self.filter.set_image(name, self.bufs[name], o.OIDN_FORMAT_FLOAT3, w, h)
        self.filter.set_bool("hdr", True)
        self.filter.set_quality({"high": o.OIDN_QUALITY_HIGH, "balanced": o.OIDN_QUALITY_BALANCED,
                                 "fast": o.OIDN_QUALITY_FAST}[quality])
        if self.kind != o.OIDN_DEVICE_TYPE_CPU:
            self.filter.commit()
        self.key = key

    def run(self, images, quality):
        o = self.oidn
        names = tuple(images)
        shape = images["color"].shape
        self._setup(shape, names, quality)
        out = np.empty(shape, np.float32)
        if self.kind == o.OIDN_DEVICE_TYPE_CPU:
            for name, a in images.items():
                self.filter.set_image(name, a, o.OIDN_FORMAT_FLOAT3)
            self.filter.set_image("output", out, o.OIDN_FORMAT_FLOAT3)
            self.filter.commit()
            self.filter.execute()
        else:
            for name, a in images.items():
                self.bufs[name].write(0, a.nbytes, a)
            self.filter.execute()
            self.bufs["output"].read(0, out.nbytes, out)
        err = self.device.get_error()
        if err:
            raise RuntimeError(f"Open Image Denoise failed: {err}")
        return out

    def release_images(self):
        if self.filter is not None:
            self.filter.release()
            self.filter = None
        for b in self.bufs.values():
            b.release()
        self.bufs = {}
        self.key = None


def _runner(device):
    """The runner for ``device`` ("auto": the first GPU device OIDN can make, else the CPU)."""
    o = _oidn()
    gpus = [o.OIDN_DEVICE_TYPE_METAL, o.OIDN_DEVICE_TYPE_CUDA, o.OIDN_DEVICE_TYPE_HIP, o.OIDN_DEVICE_TYPE_SYCL]
    kinds = {"auto": gpus + [o.OIDN_DEVICE_TYPE_CPU], "gpu": gpus, "cpu": [o.OIDN_DEVICE_TYPE_CPU]}[device]
    if device in _state:
        return _state[device]
    last = None
    for kind in kinds:
        try:
            r = _Runner(o, kind)
        except Exception as e:  # this build or machine has no such device
            last = e
            continue
        _state[device] = r
        return r
    raise RuntimeError(f"Open Image Denoise has no {device} device here ({last})")


def device_name(device="auto") -> str:
    """The OIDN device :func:`denoise` uses: "metal", "cuda", "hip", "sycl" or "cpu"."""
    o = _oidn()
    names = {o.OIDN_DEVICE_TYPE_METAL: "metal", o.OIDN_DEVICE_TYPE_CUDA: "cuda", o.OIDN_DEVICE_TYPE_HIP: "hip",
             o.OIDN_DEVICE_TYPE_SYCL: "sycl", o.OIDN_DEVICE_TYPE_CPU: "cpu"}
    with _lock:
        return names[_runner(device).kind]


def denoise(color, albedo=None, normal=None, quality="high", device="auto"):
    """``color`` denoised: an (h, w, 3) float32 array like it.

    ``color`` is linear HDR radiance (any non-negative values; not tone mapped).
    ``albedo`` (in [0, 1]) and ``normal`` (in [-1, 1]) are optional guides of the same
    shape; ``normal`` needs ``albedo``. Both are taken as noisy (averaged over the same
    jittered samples as the colour), which OIDN prefilters. ``quality``: "high",
    "balanced" or "fast". ``device``: "auto" (a GPU if there is one, else the CPU),
    "gpu" or "cpu"."""
    if quality not in QUALITIES:
        raise ValueError(f"quality must be one of {QUALITIES}, not {quality!r}")
    if device not in ("auto", "gpu", "cpu"):
        raise ValueError(f"device must be 'auto', 'gpu' or 'cpu', not {device!r}")
    if normal is not None and albedo is None:
        raise ValueError("a normal guide needs an albedo guide too")
    color = np.asarray(color, np.float32)
    if color.ndim != 3 or color.shape[2] != 3 or min(color.shape[:2]) == 0:
        raise ValueError(f"color must be (h, w, 3), not {color.shape}")
    images = {"color": color}
    for name, a in (("albedo", albedo), ("normal", normal)):
        if a is not None:
            if np.shape(a) != color.shape:
                raise ValueError(f"{name} has shape {np.shape(a)}, the colour {color.shape}")
            images[name] = a
    clean = {k: np.ascontiguousarray(np.nan_to_num(np.asarray(a, np.float32), nan=0.0, posinf=0.0, neginf=0.0))
             for k, a in images.items()}
    clean["color"] = np.maximum(clean["color"], 0.0)
    with _lock:
        return _runner(device).run(clean, quality)
