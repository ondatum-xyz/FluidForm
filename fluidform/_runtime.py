"""Runtime set-up: logging."""
import logging

log = logging.getLogger("fluidform")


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
