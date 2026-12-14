"""The functions a :class:`~fluidform.CustomSDF` formula is written with.

A formula written with these names runs two ways from one definition: on NumPy
arrays, for everything on the CPU, and traced into WGSL for the GPU renderer.
They are named as in WGSL and act componentwise on vectors::

    from fluidform import CustomSDF
    from fluidform.formula import length, max, vec2

    class Washer(CustomSDF):
        def sdf_formula(self, p, k):
            outer, inner, half = k
            r = length(p.xz)
            return max(max(r - outer, inner - r), abs(p.y) - half)

- The point ``p`` is a vector: ``p.x``, ``p.y``, ``p.z`` are its components and
  ``p.xz``, ``p.zyx`` ... are vectors (swizzles). Build one with ``vec2``,
  ``vec3`` or ``vec4``. Arithmetic (``+ - * /``, unary ``-``, ``abs()``) works
  between vectors and numbers.
- A choice that depends on the point or a parameter is ``select(if_false,
  if_true, condition)``. A Python ``if`` on such a value raises an error that
  says so; a Python ``if`` or loop on an ordinary Python value (an attribute of
  your object, a loop counter) is fine, and a loop unrolls.
- ``mix(a, b, t)`` is ``a * (1 - t) + b * t``; ``clamp(x, lo, hi)``;
  ``smoothstep(lo, hi, x)``; ``step(edge, x)`` is 1 where ``x >= edge``;
  ``fract(x)`` is ``x - floor(x)``; ``ir_round`` rounds halves away from zero
  (WGSL's own ``round`` takes them to even).

See the manual's Custom SDFs page.
"""
from .ir.formula import (TraceError, abs, acos, asin, atan, atan2, clamp, cos, cross, dot, exp, floor, fract,  # noqa: F401
                         ir_round, length, log, max, min, mix, normalize, pow, select, sign, sin, smoothstep, sqrt,
                         step, tan, vec2, vec3, vec4)

__all__ = ["TraceError", "abs", "acos", "asin", "atan", "atan2", "clamp", "cos", "cross", "dot", "exp", "floor",
           "fract", "ir_round", "length", "log", "max", "min", "mix", "normalize", "pow", "select", "sign", "sin",
           "smoothstep", "sqrt", "step", "tan", "vec2", "vec3", "vec4"]
