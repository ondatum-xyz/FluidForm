"""Backend-neutral SDF intermediate representation (prototype, phase 1).

Shapes are trees of immutable nodes (:mod:`.nodes`) that describe *what* to
evaluate; backends decide *how*:

- :mod:`.numpy_eval`: float64 CPU reference evaluator, no Taichi.
- :mod:`.taichi_lower`: lowers a tree to a cached Taichi program whose
  values live in a parameter field, so value changes don't recompile.
- :mod:`.analysis`: bounds and Lipschitz constants derived from the tree.

Importing this package doesn't import Taichi; only ``taichi_lower`` does.
See Docs/SDF_IR.md.
"""
from .nodes import (Box, Gyroid, Intersect, Node, Sphere, Subtract, Transform,
                    Twist, Union, param_values, structural_key, walk)

__all__ = ["Node", "Sphere", "Box", "Gyroid", "Transform", "Twist", "Union",
           "Subtract", "Intersect", "structural_key", "param_values", "walk"]
