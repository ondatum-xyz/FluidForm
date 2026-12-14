"""Deprecated alias for the top-level ``fluidform`` package, removed in 1.0.

``from fluidform.api import Scene`` still works and warns; use
``from fluidform import Scene``.
"""
import warnings

import fluidform as _ff

warnings.warn("'fluidform.api' is deprecated and will be removed in 1.0; import from 'fluidform' instead",
              DeprecationWarning, stacklevel=2)

__all__ = [n for n in _ff.__all__ if n != "__version__"]


def __getattr__(name):
    return getattr(_ff, name)
