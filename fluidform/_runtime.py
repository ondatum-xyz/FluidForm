"""Taichi runtime initialisation.

FluidForm no longer calls ``ti.init()`` when it's imported. Taichi is
initialised the first time something allocates GPU memory (a ``Scene``, a
primitive, a mesh, ...) via :func:`ensure_init`, and only if the host
application hasn't initialised it already. Call :func:`init` first to pick
the backend yourself.
"""
import logging

import taichi as ti

log = logging.getLogger("fluidform")

DEFAULT_INIT = {"arch": ti.gpu, "offline_cache": True}


def is_initialised():
    return ti.lang.impl.get_runtime().prog is not None


def init(**kwargs):
    """Initialise Taichi for FluidForm.

    Keyword arguments are passed to ``ti.init`` on top of the defaults
    (``arch=ti.gpu, offline_cache=True``). Raises ``RuntimeError`` if Taichi
    is already initialised, since a second ``ti.init`` would silently
    discard every field allocated so far.
    """
    if is_initialised():
        raise RuntimeError(
            "Taichi is already initialised; call fluidform.init() before "
            "creating any FluidForm object, or initialise Taichi yourself.")
    ti.init(**{**DEFAULT_INIT, **kwargs})


def ensure_init():
    """Initialise Taichi with FluidForm's defaults unless it already is."""
    if not is_initialised():
        log.debug("Initialising Taichi with %s", DEFAULT_INIT)
        ti.init(**DEFAULT_INIT)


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
