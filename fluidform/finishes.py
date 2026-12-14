"""Production finishes: render-only surfaces that make a part read as made by
a production method.

Set one on any object with ``obj.set_finish(...)`` (or ``obj.finish = ...``).
The renderer draws the finished surface; ``obj.to_ir()``, ``evaluate``, the
voxel bakes and every export (STL, 3MF, STEP) keep the designed surface, so a
finish never changes what gets printed or machined.

>>> part.set_finish(FDMFinish(layer_height=0.2, line_width=0.45))

Each finish is an analytic change to the part's distance field
(``ir.nodes.Finish``), so it renders at any zoom without meshing:

- :class:`FDMFinish`: layers extruded from the part's mid-layer section (stair
  steps on slopes), a groove at each layer line, and perimeter loops and a
  raster on exposed top and bottom skins.
- :class:`PowderBedFinish`: fine layers and granular roughness, heavier on
  faces turned down (SLS, MJF, L-PBF / DMLS).
- :class:`ResinFinish`: very fine layer lines (SLA, DLP, MSLA).
- :class:`MachinedFinish`: ball-end-mill scallops on faces turned toward the
  tool.

Units are the scene's (millimetres in the examples); angles are degrees. The
build direction defaults to +Y, as ``BuildVolume.build_direction``; ``origin``
is the height of the build plate along it, where the first layer starts.

The finish is drawn from the analytic objects: with the SDF cache on
(``Scene(sdf_cache=True)``) the renderer draws the baked grid instead, and
finishes are not shown. The finished field is continuous, with a Lipschitz
bound (``ir.analysis.lipschitz``) a little above the part's own, so the tracer
takes shorter steps near a finished part and never steps through it.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import ClassVar

from .ir import nodes as _n

__all__ = ["ProductionFinish", "FDMFinish", "PowderBedFinish", "ResinFinish", "MachinedFinish",
           "finish_from_dict"]


def _axis(v):
    t = tuple(float(x) for x in v)
    if len(t) != 3 or math.sqrt(sum(x * x for x in t)) < 1e-9:
        raise ValueError(f"a direction needs 3 components, not all zero; got {v!r}")
    return t


def _positive(name, v):
    v = float(v)
    if not v > 0.0:
        raise ValueError(f"{name} must be positive, got {v}")
    return v


def _non_negative(name, v):
    v = float(v)
    if v < 0.0:
        raise ValueError(f"{name} must not be negative, got {v}")
    return v


def _child_lip(tree) -> float:
    """``tree``'s Lipschitz bound (at least 1), which ``Finish`` divides by; 1 when unknown."""
    from .ir import analysis
    try:
        v = float(analysis.lipschitz(tree, native=1.0))
    except Exception:
        return 1.0
    return v if 1.0 < v < math.inf else 1.0


def _limit(name, v):
    """A size limit; 0 (stored as such, so a saved scene keeps it off) turns the check off."""
    return 0.0 if v is None or float(v) == 0.0 else _positive(name, v)


def _angle(name, v):
    if v is None:
        return None
    v = float(v)
    if not 0.0 <= v <= 90.0:
        raise ValueError(f"{name} must be between 0 and 90 degrees, got {v}")
    return v


@dataclass
class ProductionFinish:
    """Base class: a render-only surface model around an object's IR tree."""
    build_direction: tuple = (0.0, 1.0, 0.0)
    origin: float = 0.0
    METHOD: ClassVar[str] = ""

    def __post_init__(self):
        self.build_direction = _axis(self.build_direction)
        self.origin = float(self.origin)

    def node(self, tree: _n.Node) -> _n.Finish:
        """``tree`` as the renderer draws it with this finish."""
        raise NotImplementedError

    def limit_sizes(self) -> list:
        """The size limits the production check resolves (its grid follows the smallest)."""
        return [getattr(self, k, None) for k in ("min_wall", "min_gap")]

    def to_dict(self) -> dict:
        """A JSON-ready record (``finish_from_dict`` reads it back)."""
        d = asdict(self)
        d["build_direction"] = list(d["build_direction"])
        return {"type": type(self).__name__, **d}


@dataclass
class FDMFinish(ProductionFinish):
    """Fused filament (FDM / FFF).

    layer_height : layer thickness.
    line_width   : extrusion width: the pitch of the skin's perimeter loops and raster.
    seam_depth   : depth of the groove at each layer line (default 12% of a layer).
    ridge_height : height of the skin's extrusion ridges (default 7% of a line width).
    perimeters   : perimeter loops inside the outline on top and bottom skins.
    infill_angle : raster direction on the skins, degrees across the build
                   direction; alternate layers turn 90 degrees.

    Limits (``check_production``; 0 turns a size off, None an angle):

    max_overhang : steepest overhang printed without supports, degrees from
                   the build direction (default 45).
    min_wall     : thinnest wall (default two line widths).
    min_gap      : narrowest gap that stays open (default one line width).
    """
    layer_height: float = 0.2
    line_width: float = 0.45
    seam_depth: float | None = None
    ridge_height: float | None = None
    perimeters: int = 2
    infill_angle: float = 45.0
    max_overhang: float | None = 45.0
    min_wall: float | None = None
    min_gap: float | None = None
    METHOD: ClassVar[str] = "fdm"

    def __post_init__(self):
        super().__post_init__()
        self.layer_height = _positive("layer_height", self.layer_height)
        self.line_width = _positive("line_width", self.line_width)
        self.seam_depth = 0.12 * self.layer_height if self.seam_depth is None else _non_negative("seam_depth", self.seam_depth)
        self.ridge_height = (0.07 * self.line_width if self.ridge_height is None
                             else _non_negative("ridge_height", self.ridge_height))
        self.perimeters = int(_non_negative("perimeters", self.perimeters))
        self.infill_angle = float(self.infill_angle)
        self.max_overhang = _angle("max_overhang", self.max_overhang)
        self.min_wall = 2.0 * self.line_width if self.min_wall is None else _limit("min_wall", self.min_wall)
        self.min_gap = self.line_width if self.min_gap is None else _limit("min_gap", self.min_gap)

    def node(self, tree):
        return _n.Finish(tree, "fdm", self.build_direction, self.origin, self.layer_height, self.seam_depth,
                         self.ridge_height, self.line_width, float(self.perimeters), math.radians(self.infill_angle),
                         child_lip=_child_lip(tree))


@dataclass
class PowderBedFinish(ProductionFinish):
    """Powder bed fusion (SLS, MJF, L-PBF / DMLS).

    layer_height : layer thickness.
    grain_size   : size of the surface grain (about the powder's particle size).
    roughness    : height of the grain.
    downskin     : extra grain on faces turned down (partly sintered powder):
                   the grain is ``1 + downskin`` times as high on a face
                   pointing straight down.
    seam_depth   : depth of the groove at each layer line (default none).

    Limits (``check_production``; 0 turns a size off, None an angle):

    max_overhang  : steepest overhang without supports, degrees from the build
                    direction (default None: polymer powder holds the part up;
                    use about 45 for metal, L-PBF / DMLS).
    min_wall      : thinnest wall (default 0.7).
    min_gap       : narrowest gap the powder clears from (default 0.5).
    check_trapped : flag closed voids, which keep their powder (default True).
    """
    layer_height: float = 0.1
    grain_size: float = 0.08
    roughness: float = 0.01
    downskin: float = 1.5
    seam_depth: float = 0.0
    max_overhang: float | None = None
    min_wall: float | None = 0.7
    min_gap: float | None = 0.5
    check_trapped: bool = True
    METHOD: ClassVar[str] = "powder"

    def __post_init__(self):
        super().__post_init__()
        self.layer_height = _positive("layer_height", self.layer_height)
        self.grain_size = _positive("grain_size", self.grain_size)
        self.roughness = _non_negative("roughness", self.roughness)
        self.downskin = _non_negative("downskin", self.downskin)
        self.seam_depth = _non_negative("seam_depth", self.seam_depth)
        self.max_overhang = _angle("max_overhang", self.max_overhang)
        self.min_wall = _limit("min_wall", self.min_wall)
        self.min_gap = _limit("min_gap", self.min_gap)
        self.check_trapped = bool(self.check_trapped)

    def node(self, tree):
        return _n.Finish(tree, "powder", self.build_direction, self.origin, self.layer_height, self.seam_depth,
                         rough=self.roughness, rough_scale=1.0 / self.grain_size, downskin=self.downskin,
                         child_lip=_child_lip(tree))


@dataclass
class ResinFinish(ProductionFinish):
    """Vat photopolymerisation (SLA, DLP, MSLA).

    layer_height : layer thickness.
    seam_depth   : depth of the groove at each layer line (default 10% of a layer).

    Limits (``check_production``; 0 turns a size off, None an angle):

    max_overhang  : steepest overhang without supports, degrees from the build
                    direction (default None: supports are planned separately).
    min_wall      : thinnest wall (default 0.4).
    min_gap       : narrowest gap that drains and stays open (default 0.3).
    check_trapped : flag closed voids, which keep their liquid resin (default True).
    """
    layer_height: float = 0.05
    seam_depth: float | None = None
    max_overhang: float | None = None
    min_wall: float | None = 0.4
    min_gap: float | None = 0.3
    check_trapped: bool = True
    METHOD: ClassVar[str] = "resin"

    def __post_init__(self):
        super().__post_init__()
        self.layer_height = _positive("layer_height", self.layer_height)
        self.seam_depth = 0.1 * self.layer_height if self.seam_depth is None else _non_negative("seam_depth", self.seam_depth)
        self.max_overhang = _angle("max_overhang", self.max_overhang)
        self.min_wall = _limit("min_wall", self.min_wall)
        self.min_gap = _limit("min_gap", self.min_gap)
        self.check_trapped = bool(self.check_trapped)

    def node(self, tree):
        return _n.Finish(tree, "resin", self.build_direction, self.origin, self.layer_height, self.seam_depth,
                         child_lip=_child_lip(tree))


@dataclass
class MachinedFinish(ProductionFinish):
    """CNC milling with a ball-end mill: scallops between tool passes.

    tool_radius : the ball's radius.
    stepover    : spacing between passes; the cusps stand
                  ``tool_radius - sqrt(tool_radius^2 - stepover^2 / 4)`` proud.
    path_angle  : pass direction, degrees across the tool axis.
    ``build_direction`` is the tool axis here (default +Y), pointing from the
    part toward the spindle: faces turned toward it get the scallops, walls
    stay as designed. ``origin`` is unused.

    Limits (``check_production``; 0 turns a size off, None an angle). The mill works from
    above only, from a block the size of the part's box:

    max_depth : deepest the tool's tip goes below the part's top (default four
                tool diameters).
    min_wall  : thinnest wall that survives cutting (default 0.5).

    The tool radius is a limit of its own: internal corners come out rounded
    to it, and slots, holes and undercuts the ball can't reach are left solid.
    """
    tool_radius: float = 3.0
    stepover: float = 0.5
    path_angle: float = 0.0
    max_depth: float | None = None
    min_wall: float | None = 0.5
    METHOD: ClassVar[str] = "cnc"

    def __post_init__(self):
        super().__post_init__()
        self.tool_radius = _positive("tool_radius", self.tool_radius)
        self.stepover = _positive("stepover", self.stepover)
        if self.stepover >= 2.0 * self.tool_radius:
            raise ValueError(f"stepover ({self.stepover}) must be less than the tool's diameter ({2 * self.tool_radius})")
        self.path_angle = float(self.path_angle)
        self.max_depth = 8.0 * self.tool_radius if self.max_depth is None else _limit("max_depth", self.max_depth)
        self.min_wall = _limit("min_wall", self.min_wall)

    def limit_sizes(self):
        return [self.min_wall, self.tool_radius]

    @property
    def cusp_height(self) -> float:
        """How far the cusps between passes stand proud of the designed surface."""
        r, s = self.tool_radius, self.stepover
        return r - math.sqrt(r * r - 0.25 * s * s)

    def node(self, tree):
        return _n.Finish(tree, "cnc", self.build_direction, self.origin, 0.0, 0.0, self.tool_radius, self.stepover,
                         0.0, math.radians(self.path_angle), child_lip=_child_lip(tree))


_TYPES = {c.__name__: c for c in (FDMFinish, PowderBedFinish, ResinFinish, MachinedFinish)}


def finish_from_dict(d: dict) -> ProductionFinish:
    """The finish a ``ProductionFinish.to_dict`` record describes."""
    d = dict(d)
    cls = _TYPES.get(d.pop("type", None))
    if cls is None:
        raise ValueError(f"unknown finish record {d!r}")
    return cls(**d)
