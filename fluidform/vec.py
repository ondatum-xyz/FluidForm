"""Small fixed-size vectors: what FluidForm stores ``center``, ``orientation``,
``bounds``, material colours and the like as.

:class:`Vec` is a 1-D float64 ``numpy.ndarray`` with the conveniences
``ti.Vector`` had in Python scope, so code written against Taichi vectors keeps
working::

    v = vec3(1, 2, 3)
    v.x, v[1], v * 2, v + (1, 0, 0), v.norm(), v.normalized(), v.to_numpy()

It is float64 because the values are set and read from Python (a float64
vector hands back exactly the float it was given) and FluidForm's CPU evaluator
is float64; they become float32 only where they go to the GPU.

:func:`as_vec` turns a tuple, list, NumPy array, ``Vec`` or anything with a
``to_numpy()`` (a ``ti.Vector``, say) into a ``Vec``, without importing Taichi.
"""
from __future__ import annotations

import numpy as np

__all__ = ["Vec", "vec3", "vec4", "as_vec"]

_SWIZZLE = {"x": 0, "y": 1, "z": 2, "w": 3, "r": 0, "g": 1, "b": 2, "a": 3}


def _array(value) -> np.ndarray:
    """``value`` as a 1-D float64 array (duck-typed: ``to_numpy()``, then iteration)."""
    if isinstance(value, np.ndarray):
        arr = value
    elif hasattr(value, "to_numpy") and callable(value.to_numpy):
        arr = value.to_numpy()          # a ti.Vector, or anything like one
    elif np.isscalar(value):
        arr = [value]
    else:
        arr = [float(v) for v in value]
    return np.array(arr, dtype=np.float64).reshape(-1)


class Vec(np.ndarray):
    """A 1-D float64 vector: ``Vec(1, 2, 3)`` or ``Vec([1, 2, 3])``.

    Arithmetic, indexing and NumPy functions work as on any array; a result
    that isn't a 1-D float vector (a reduction, a comparison, broadcasting
    against a batch of points) comes back as a plain scalar or ndarray.
    """

    def __new__(cls, *values):
        arr = _array(values[0]) if len(values) == 1 else np.array(values, dtype=np.float64).reshape(-1)
        return arr.view(cls)

    def __array_wrap__(self, obj, context=None, return_scalar=False):
        if return_scalar or obj.ndim == 0:
            return obj[()]
        if obj.ndim != 1 or obj.dtype.kind != "f":
            return obj.view(np.ndarray)
        return obj.view(Vec) if type(obj) is not Vec else obj

    def __getitem__(self, key):
        out = super().__getitem__(key)
        if isinstance(out, Vec) and out.ndim != 1:
            return out.view(np.ndarray)
        return out

    def __repr__(self):
        return f"Vec({[float(v) for v in self]})"

    __str__ = __repr__

    def __reduce__(self):
        return (Vec, ([float(v) for v in self],))

    # -- components ------------------------------------------------------------

    def _component(i):
        def get(self):
            return float(np.ndarray.__getitem__(self, i))

        def set(self, value):
            np.ndarray.__setitem__(self, i, value)
        return property(get, set)

    x, y, z, w = _component(0), _component(1), _component(2), _component(3)
    r, g, b, a = _component(0), _component(1), _component(2), _component(3)
    del _component

    def __getattr__(self, name):
        # Swizzles: v.xy, v.xz, v.zyx ... (ti.Vector has them)
        if 2 <= len(name) <= 4 and all(c in _SWIZZLE for c in name):
            return Vec([float(np.ndarray.__getitem__(self, _SWIZZLE[c])) for c in name])
        raise AttributeError(f"'Vec' object has no attribute {name!r}")

    @property
    def n(self) -> int:
        """The number of components (as ``ti.Vector.n``)."""
        return int(self.shape[0])

    # -- ti.Vector's methods ---------------------------------------------------

    def norm(self, eps: float = 0.0) -> float:
        return float(np.sqrt(np.dot(self, self) + eps))

    def norm_sqr(self) -> float:
        return float(np.dot(self, self))

    def normalized(self, eps: float = 0.0) -> "Vec":
        return Vec(np.asarray(self) * (1.0 / np.sqrt(np.dot(self, self) + eps)))

    def dot(self, other) -> float:
        return float(np.dot(np.asarray(self), _array(other)))

    def cross(self, other) -> "Vec":
        return Vec(np.cross(np.asarray(self), _array(other)))

    def to_numpy(self) -> np.ndarray:
        """A plain float64 copy."""
        return np.array(self, dtype=np.float64)

    def to_list(self) -> list:
        return [float(v) for v in self]


def as_vec(value, n: int | None = None) -> Vec:
    """``value`` as a :class:`Vec`: a tuple, list, NumPy array, ``Vec`` or anything
    with ``to_numpy()`` (a ``ti.Vector``). With ``n``, it must have ``n`` components."""
    if value is None:
        raise TypeError("expected a vector, got None")
    v = value if type(value) is Vec else Vec(value)
    if n is not None and v.shape[0] != n:
        raise ValueError(f"expected {n} components, got {v.shape[0]}")
    return v


def vec3(*values) -> Vec:
    """A 3-vector: ``vec3(x, y, z)`` or ``vec3((x, y, z))``."""
    return as_vec(values[0] if len(values) == 1 else values, 3)


def vec4(*values) -> Vec:
    """A 4-vector (a quaternion x, y, z, w, say): ``vec4(x, y, z, w)`` or ``vec4((x, y, z, w))``."""
    return as_vec(values[0] if len(values) == 1 else values, 4)
