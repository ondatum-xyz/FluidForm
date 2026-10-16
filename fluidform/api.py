"""Deprecated alias for the top-level ``fluidform`` package.

``from fluidform.api import Scene`` still works; new code should use
``from fluidform import Scene``.
"""
import fluidform as _ff

__all__ = [n for n in _ff.__all__ if n != "__version__"]


def __getattr__(name):
    return getattr(_ff, name)
