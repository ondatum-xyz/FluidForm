"""Runtime set-up: logging, and the deprecated Taichi initialisation.

FluidForm's geometry no longer uses Taichi: :func:`init` and :func:`ensure_init`
do nothing and stay importable for one release (0.4.x). :func:`ensure_taichi` is
private, for the modules that still allocate Taichi fields until they move off it.
"""
import logging
import warnings

log = logging.getLogger("fluidform")


def init(**kwargs):
    """Deprecated: does nothing. FluidForm no longer uses Taichi."""
    warnings.warn("FluidForm no longer uses Taichi; init() does nothing and will be removed",
                  DeprecationWarning, stacklevel=2)


def ensure_init():
    """Deprecated no-op (FluidForm's geometry needs no runtime initialisation)."""


def is_initialised():
    """Whether Taichi is initialised (False when it isn't installed or imported)."""
    import sys
    ti = sys.modules.get("taichi")
    if ti is None:
        return False
    return ti.lang.impl.get_runtime().prog is not None


def ensure_taichi():
    """Initialise Taichi (``arch=ti.gpu, offline_cache=True``) unless it already is.
    Only for the modules not yet off Taichi; goes with the last of them."""
    if not is_initialised():
        import taichi as ti
        log.debug("Initialising Taichi")
        ti.init(arch=ti.gpu, offline_cache=True)


def enable_console_logging(level=logging.INFO):
    """Print FluidForm's log messages to stderr.

    The interactive viewer (``Scene.show``/``Scene.precompile``) calls this
    so its startup progress is visible; scripts can call it too. Does nothing
    if the host has already configured logging (a handler on the root or
    ``fluidform`` logger).
    """
    if logging.getLogger().handlers or any(
            not isinstance(h, logging.NullHandler) for h in log.handlers):
        return
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(handler)
    log.setLevel(level)
