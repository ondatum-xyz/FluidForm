"""SDF IR node types.

A shape is a tree of immutable nodes. Each node has three kinds of field:

- ``CHILDREN``: sub-shapes (other nodes).
- ``STATIC``: values that change the generated code (an axis, a mode
  flag). Changing one is a different *structure* and needs a new compile.
- ``PARAMS``: numbers the generated code reads from a parameter buffer at
  run time (a radius, a blend radius, a transform). Changing one never
  recompiles.

A field in none of the three (``Native.bounds``) is metadata for the
analyses: it never reaches generated code.

``structural_key(node)`` hashes only the node types and STATIC values, so
two shapes that differ only in PARAMS share one compiled program.
``param_values(node)`` flattens the PARAMS in the same order every backend
uses to assign buffer slots: a node's own params, then each child's, in
pre-order.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from typing import ClassVar, Iterator

IDENTITY_QUAT = (0.0, 0.0, 0.0, 1.0)


def _vec(v, n, name):
    t = tuple(float(x) for x in v)
    if len(t) != n:
        raise ValueError(f"{name} needs {n} components, got {len(t)}")
    return t


@dataclass(frozen=True)
class Node:
    """Base class. Subclasses list their fields in the three ClassVars."""
    CHILDREN: ClassVar[tuple[str, ...]] = ()
    STATIC: ClassVar[tuple[str, ...]] = ()
    # (name, number of floats). Size 1 is stored as a float, >1 as a tuple.
    PARAMS: ClassVar[tuple[tuple[str, int], ...]] = ()

    def __post_init__(self):
        for name, size in self.PARAMS:
            v = getattr(self, name)
            object.__setattr__(self, name, float(v) if size == 1 else _vec(v, size, name))
        for name in self.CHILDREN:
            if not isinstance(getattr(self, name), Node):
                raise TypeError(f"{type(self).__name__}.{name} must be a Node")

    def children(self) -> tuple[Node, ...]:
        return tuple(getattr(self, n) for n in self.CHILDREN)

    @property
    def n_params(self) -> int:
        return sum(size for _, size in self.PARAMS)

    # --- Builders, so trees read like the existing GeometryObject API ---
    def at(self, center, quat=IDENTITY_QUAT) -> Transform:
        return Transform(self, center, quat)

    def twist(self, k, axis=1, pivot=(0.0, 0.0, 0.0)) -> Twist:
        return Twist(self, k, pivot, axis)

    def shear(self, k, pivot=(0.0, 0.0, 0.0)) -> Shear:
        return Shear(self, k, pivot)

    def shell(self, half=0.0) -> Shell:
        return Shell(self, half)

    def union(self, other, k=0.0) -> Union:
        return Union(self, other, k)

    def subtract(self, other, k=0.0) -> Subtract:
        return Subtract(self, other, k)

    def intersect(self, other, k=0.0) -> Intersect:
        return Intersect(self, other, k)

    def __repr__(self):
        args = [repr(getattr(self, f.name)) for f in fields(self)]
        return f"{type(self).__name__}({', '.join(args)})"


# --- Primitives (local frame, centred on the origin) ---

@dataclass(frozen=True, repr=False)
class Sphere(Node):
    radius: float
    PARAMS = (("radius", 1),)


@dataclass(frozen=True, repr=False)
class Box(Node):
    half: tuple  # half-extents, like Box(bounds=...)
    PARAMS = (("half", 3),)


@dataclass(frozen=True, repr=False)
class Gyroid(Node):
    """Cartesian gyroid, as ``infills.Gyroid`` (``sheet`` = lattice_type 'sheet')."""
    period: float
    thickness: float
    sheet: bool = False
    invert: bool = False
    STATIC = ("sheet", "invert")
    PARAMS = (("period", 1), ("thickness", 1))


# --- Domain operations (warp the point, then evaluate the child) ---

@dataclass(frozen=True, repr=False)
class Transform(Node):
    """Rigid placement: child evaluated at rotate(p - center, quat^-1)."""
    child: Node
    center: tuple
    quat: tuple = IDENTITY_QUAT  # (x, y, z, w), as GeometryObject.orientation
    CHILDREN = ("child",)
    PARAMS = (("center", 3), ("quat", 4))


@dataclass(frozen=True, repr=False)
class Twist(Node):
    """``GeometryObject.apply_twist``: rotate the plane normal to ``axis`` by
    ``k`` radians per unit along it, about ``pivot``."""
    child: Node
    k: float
    pivot: tuple = (0.0, 0.0, 0.0)
    axis: int = 1
    CHILDREN = ("child",)
    STATIC = ("axis",)
    PARAMS = (("k", 1), ("pivot", 3))

    def __post_init__(self):
        super().__post_init__()
        if self.axis not in (0, 1, 2):
            raise ValueError(f"axis must be 0, 1 or 2, got {self.axis}")


@dataclass(frozen=True, repr=False)
class Shear(Node):
    """``GeometryObject.apply_shear`` about ``pivot``. ``k`` is
    (k_xy, k_xz, k_yx, k_yz, k_zx, k_zy): axis a moves by k_ab * coordinate b."""
    child: Node
    k: tuple
    pivot: tuple = (0.0, 0.0, 0.0)
    CHILDREN = ("child",)
    PARAMS = (("k", 6), ("pivot", 3))

    def matrix(self):
        """The 3x3 map applied to (p - pivot), as nested tuples."""
        xy, xz, yx, yz, zx, zy = self.k
        return ((1.0, xy, xz), (yx, 1.0, yz), (zx, zy, 1.0))


# --- Distance operations ---

@dataclass(frozen=True, repr=False)
class Shell(Node):
    """|d| - half: ``as_surface`` (half = 0) and ``thicken`` (half = t / 2)."""
    child: Node
    half: float = 0.0
    CHILDREN = ("child",)
    PARAMS = (("half", 1),)


# --- Escape hatch ---

@dataclass(frozen=True, repr=False)
class Native(Node):
    """An opaque ``@ti.func SDF(p) -> f32``: a primitive or operator the IR
    doesn't describe yet, or user code. Runs on the Taichi backend only;
    the analyses know only the optional world ``bounds`` (lo, hi) of its
    solid, and nothing about its Lipschitz constant."""
    func: object
    bounds: object = None  # metadata only
    STATIC = ("func",)

    def __repr__(self):
        name = getattr(self.func, "__qualname__", type(self.func).__name__)
        return f"Native({name})"


# --- Combiners (k > 0 is the polynomial smooth blend, k <= 0 is hard) ---

@dataclass(frozen=True, repr=False)
class _Binary(Node):
    a: Node
    b: Node
    k: float = 0.0
    CHILDREN = ("a", "b")
    PARAMS = (("k", 1),)


class Union(_Binary):
    pass


class Subtract(_Binary):
    """``a`` with ``b`` cut away."""


class Intersect(_Binary):
    pass


# --- Tree utilities ---

def walk(node: Node) -> Iterator[Node]:
    """Pre-order traversal: the order PARAMS are assigned buffer slots."""
    yield node
    for c in node.children():
        yield from walk(c)


def structural_key(node: Node) -> tuple:
    """Hashable description of everything that changes generated code."""
    return (type(node).__name__,
            tuple(getattr(node, s) for s in node.STATIC),
            tuple(structural_key(c) for c in node.children()))


def param_values(node: Node) -> list[float]:
    """Every PARAM in the tree, flattened in slot order."""
    out: list[float] = []
    for n in walk(node):
        for name, size in n.PARAMS:
            v = getattr(n, name)
            out.extend([v] if size == 1 else v)
    return out
