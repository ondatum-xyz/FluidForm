"""Backend-neutral SDF intermediate representation (prototype, phase 1).

Shapes are trees of immutable nodes (:mod:`.nodes`) that describe *what* to
evaluate; backends decide *how*:

- :mod:`.numpy_eval`: float64 CPU reference evaluator, no Taichi.
- :mod:`.taichi_lower`: lowers a tree to a cached Taichi program whose
  values live in a parameter field, so value changes don't recompile.
- :mod:`.wgsl_emit` / :mod:`.wgsl_run`: WGSL text for a tree, and an
  optional (``wgpu``) runner: the second, non-Taichi backend.
- :mod:`.analysis`: bounds and Lipschitz constants derived from the tree.

Importing this package doesn't import Taichi; only ``taichi_lower`` does
(``wgsl_run`` imports wgpu).
See Docs/SDF_IR.md.

``GeometryObject`` operators (``union``, ``apply_twist``, ``thicken``, ...)
record IR nodes; ``obj.to_ir()`` returns the tree.
"""
from .nodes import (Bend, Roughen, Box, PatternCircular, PatternGrid, PatternLinear, Tile, Cone, CurvilinearGyroid, CutHollowSphere, CutSphere, Cylinder, DeathStar,
                    Ellipsoid, FieldBlend, FieldThickness, FischerKoch, Gyroid, GridLattice, GridSDF, FractalTree, Slab, GizmoAxes, PointSet, FluidSet, SectionSolid, GyroidShell, Helix, HexPrism, Intersect, Custom,
                    Lidinoid, Link, Neovius, Node, Octahedron, Pipe, Pyramid,
                    RoundCone, RoundedBox, RoundedCylinder, SchwarzD, SchwarzP, Shear,
                    Shell, SolidAngle, Sphere, SplitP, Subtract, Thread, Torus, Transform,
                    TriangularPrism, Twist, Union, Vesica, param_values,
                    structural_key, walk)

__all__ = ["Node", "Sphere", "Box", "Transform", "Twist", "Shear", "Shell", "Custom",
           "Bend", "Roughen", "Tile", "PatternLinear", "PatternGrid", "PatternCircular",
           "Union", "Subtract", "Intersect", "structural_key", "param_values", "walk",
           # primitives
           "Torus", "Cylinder", "Pipe", "RoundedBox", "Ellipsoid", "RoundedCylinder",
           "Link", "RoundCone", "Cone", "Pyramid", "HexPrism", "Octahedron",
           "TriangularPrism", "CutSphere", "CutHollowSphere", "SolidAngle",
           "DeathStar", "Vesica", "Helix", "Thread", "GyroidShell", "CurvilinearGyroid", "GridSDF", "FieldThickness", "FieldBlend", "FractalTree", "Slab", "GizmoAxes", "PointSet", "FluidSet", "SectionSolid",
           # lattices
           "Gyroid", "SchwarzP", "SchwarzD", "Lidinoid", "Neovius", "FischerKoch",
           "SplitP", "GridLattice"]
