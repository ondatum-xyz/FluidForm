"""Euclidean distance transforms, through the optional ``edt`` package.

``distance_transform_edt(mask, sampling)`` returns what
``scipy.ndimage.distance_transform_edt(mask, sampling=sampling)`` does (the
distances only, float64): each voxel's distance to the nearest zero voxel.
scipy's builds the full feature transform on one thread; the ``edt`` package
(``pip install 'fluidform[edt]'``, LGPL-3.0-or-later, an optional extra and
never required) computes the distances alone, about ten times faster. Without
it, or for inputs it doesn't take, scipy's runs.

The results:

* **unit voxels** (``sampling`` None or all 1): bitwise scipy's. ``edt``
  returns squared distances, which on a unit grid are integers, exact in
  float32 below 2**24, and their float64 square roots are scipy's.
* **anisotropic voxels**: ``edt`` works in float32, so distances differ from
  scipy's in about the seventh significant figure. Use the unit grid where a
  result is compared against a threshold with no tolerance.

A mask with no zero voxel goes to scipy (``edt`` gives infinity there, scipy
a finite value), so that case matches too. scipy's ``return_indices`` (the
nearest zero voxel itself) has no ``edt`` equivalent: call scipy for it.
"""

import numpy as np

_edt = False   # the edt module, None when it isn't installed; False: not looked for


def _module():
    global _edt
    if _edt is False:
        try:
            import edt as _edt
        except ImportError:
            _edt = None
    return _edt


def distance_transform_edt(mask, sampling=None) -> np.ndarray:
    """scipy's ``distance_transform_edt(mask, sampling=sampling)``, through
    ``edt`` when it's installed (see the module docstring)."""
    mask = np.asarray(mask, dtype=bool)
    edt = _module()
    if edt is None or mask.ndim not in (2, 3) or mask.size == 0 or mask.all():
        from scipy import ndimage as ndi
        return ndi.distance_transform_edt(mask, sampling=sampling)
    unit = sampling is None or bool(np.all(np.asarray(sampling, dtype=np.float64) == 1.0))
    if unit and sum(n * n for n in mask.shape) >= 2 ** 24:
        unit = False   # squared distances past float32's exact integers
    m = np.ascontiguousarray(mask)
    if unit:
        sq = edt.edtsq(m, black_border=False, parallel=1)
    else:
        aniso = tuple(float(s) for s in np.broadcast_to(np.asarray(sampling, dtype=np.float64), (m.ndim,)))
        sq = edt.edtsq(m, anisotropy=aniso, black_border=False, parallel=1)
    return np.sqrt(sq.astype(np.float64))
