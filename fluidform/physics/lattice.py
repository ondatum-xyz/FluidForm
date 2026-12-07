"""Stress-graded lattices (structural optimisation, S4).

A lattice infill too fine to resolve voxel by voxel is analysed as a
continuum: each voxel gets the lattice's *effective* stiffness at its local
relative density rho (the solid fraction), and the stress the voxel carries
is turned into the peak stress inside the lattice's walls. Both come from
finite-element runs on one unit cell of the lattice (``fit_lattice``),
fitted to Gibson-Ashby power laws:

    E* / E  = C rho^n               (effective stiffness)
    sigma_peak / sigma = A rho^-b   (stress in the walls per stress carried)

``grade_lattice`` then sizes the lattice from place to place: analyse, set
each voxel's density so its walls reach yield / ``safety`` (a fully stressed
design), re-analyse, repeat. The result is a density field, a thickness field
(through the lattice's own density-thickness curve) and ``to_object()``: the
lattice with its thickness varying through the part, clipped to the part,
with an optional solid skin. It renders and exports like any other object.

    from fluidform import Box, Gyroid
    from fluidform.physics import LoadCase, FixedSupport, Force, PLA, grade_lattice

    block = Box(center=(0, 0, 0), bounds=(40, 10, 10))
    case = LoadCase().add(FixedSupport(lambda p: p[:, 0] + 39.9),
                          Force(lambda p: 39.9 - p[:, 0], (0, -300, 0)))
    graded = grade_lattice(block, Gyroid(period=6.0, thickness=0.5), case, PLA, safety=2.0, skin=1.0)
    part = graded.to_object()

The fits are periodic homogenisation: the unit cell's opposite faces share
nodes, so it behaves as one cell of an endless lattice (a solid cell gives
back E and nu exactly). Near the part's surface a real lattice's cut cells
are softer than that, which a ``skin`` covers. The peak wall stress is the
99th percentile of the cell's von Mises stress, so a design graded to
``safety`` has its walls at about yield / safety, short of the stress
concentrations at a few voxel steps. Units: mm, N, MPa.
"""

from __future__ import annotations

import copy
import dataclasses
import logging
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from .fea import FEAResult, solve, voxelise, _distance
from .loads import FixedSupport, Force, LoadCase, ScaledLoads, VoxelGrid, region_distance
from .materials import MechanicalMaterial, PLA

log = logging.getLogger(__name__)

__all__ = ["LatticeFit", "fit_lattice", "lattice_fit", "density_curve", "grade_lattice", "GradedLattice"]


# ═══════════════════════════════════════════════════════════════════════════
#  The unit cell
# ═══════════════════════════════════════════════════════════════════════════

def _local(lattice, thickness: Optional[float] = None):
    """A copy of ``lattice`` at the origin, unrotated (and at ``thickness``)."""
    lat = copy.deepcopy(lattice)
    lat.center = (0.0, 0.0, 0.0)
    if hasattr(lat, "orientation"):
        lat.orientation = (0.0, 0.0, 0.0, 1.0)
    if thickness is not None:
        lat.thickness = float(thickness)
    return lat


def _cell_points(period: float, n: int) -> np.ndarray:
    idx = np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), axis=-1).reshape(-1, 3)
    return (idx + 0.5) * (period / n)


def _thickness_slope(lattice, pts):
    """A lattice's distance is linear in its thickness: (d at thickness 0, d per unit thickness)."""
    d0 = _distance(_local(lattice, 0.0), pts)
    d1 = _distance(_local(lattice, 1.0), pts)
    return d0, d1 - d0


def density_curve(lattice, n: int = 48, samples: int = 64):
    """(thickness, relative density) of ``lattice``, from empty to solid,
    sampled on an n^3 grid over one period. A skeletal lattice's thickness
    runs from 0; a sheet lattice's from negative (one labyrinth's sliver) up."""
    pts = _cell_points(float(lattice.period), n)
    d0, k = _thickness_slope(lattice, pts)
    # solid where d0 + k t <= 0, k < 0: each sample turns solid at t = -d0 / k
    t_on = np.where(k < 0, -d0 / np.where(k < 0, k, -1.0), np.inf)
    finite = t_on[np.isfinite(t_on)]
    if not finite.size:
        raise ValueError(f"{type(lattice).__name__}: its distance doesn't vary with thickness")
    t_lo = min(0.0, float(finite.min()))
    t_max = float(np.percentile(finite, 99.5))
    ts = np.linspace(t_lo, t_max, samples)
    rho = np.array([(t_on <= t).mean() for t in ts])
    return ts, rho


@dataclass
class LatticeFit:
    """A lattice's homogenised properties, from unit-cell finite elements.

    E* / E = C rho^n; peak wall stress / carried stress = A rho^-b.
    ``t`` and ``rho`` are the lattice's density curve (thickness -> density).
    """
    name: str
    period: float
    C: float
    n: float
    A: float
    b: float
    t: np.ndarray
    rho: np.ndarray
    samples: List[dict] = field(default_factory=list)

    def stiffness(self, rho):
        """E* / E at relative density rho (1 for solid)."""
        r = np.clip(np.asarray(rho, float), 1e-6, 1.0)
        return np.where(r >= 1.0, 1.0, np.minimum(self.C * r ** self.n, 1.0))

    def stress_factor(self, rho):
        """Peak stress in the walls per stress the lattice carries (1 for solid)."""
        r = np.clip(np.asarray(rho, float), 1e-6, 1.0)
        return np.where(r >= 1.0, 1.0, np.maximum(self.A * r ** -self.b, 1.0))

    def density_for_stress(self, stress, allowable):
        """The density whose walls see ``allowable`` when the lattice carries ``stress``."""
        s = np.maximum(np.asarray(stress, float), 0.0)
        return (self.A * s / float(allowable)) ** (1.0 / self.b)

    def thickness(self, rho):
        """The lattice thickness parameter for relative density rho, scaled to this lattice's period."""
        return np.interp(np.asarray(rho, float), self.rho, self.t)

    def density(self, thickness):
        return np.interp(np.asarray(thickness, float), self.t, self.rho)

    def summary(self) -> str:
        return (f"{self.name}: E*/E = {self.C:.3g} rho^{self.n:.3g}, "
                f"peak/carried stress = {self.A:.3g} rho^-{self.b:.3g}")

    __str__ = summary


def _periodic_solid(solid):
    """The cell's largest piece, connected through its periodic faces (a voxel
    joins its neighbours across a face, edge or corner, as elements sharing a
    node do): a cell tiled 2 x 2 x 2 is labelled and each voxel kept if any of
    its copies is in the largest piece."""
    from scipy import ndimage
    tiled = np.tile(solid, (2, 2, 2))
    lab, k = ndimage.label(tiled, structure=np.ones((3, 3, 3), bool))
    if k <= 1:
        return solid
    sizes = ndimage.sum(tiled, lab, range(1, k + 1))
    big = lab == (1 + int(np.argmax(sizes)))
    n0, n1, n2 = solid.shape
    keep = np.zeros_like(solid)
    for i in (0, 1):
        for j in (0, 1):
            for l in (0, 1):
                keep |= big[i * n0:(i + 1) * n0, j * n1:(j + 1) * n1, l * n2:(l + 1) * n2]
    return solid & keep


def _cell_solve(lattice, thickness, n, material, tol=1e-6):
    """Periodic homogenisation of one unit cell (n voxels a side): (relative
    density, E*/E, peak wall stress per carried stress).

    The displacement is a macroscopic strain plus a periodic fluctuation:
    opposite faces of the cell share nodes, so the cell behaves as one cell of
    an endless lattice. A unit strain along x gives C11 and C12 (the mean
    stresses); the lattice is cubic, so E* = (C11 - C12)(C11 + 2 C12) / (C11 + C12)
    and nu* = C12 / (C11 + C12). A second solve under uniaxial macroscopic
    stress gives the walls' von Mises stress (99th percentile) per unit stress.
    """
    from .fea import _CORNERS, _strain_matrix, elasticity_matrix, hex_stiffness, von_mises
    P = float(lattice.period)
    h = P / n
    pts = _cell_points(P, n)
    solid = (_distance(_local(lattice, thickness), pts) <= 0.0).reshape((n,) * 3)
    rho = float(solid.mean())
    solid = _periodic_solid(solid)
    e = np.argwhere(solid)
    corners = e[:, None, :] + _CORNERS[None]                      # unwrapped node indices (Ne, 8, 3)
    wrapped = corners % n
    nid = (wrapped[..., 0] * n + wrapped[..., 1]) * n + wrapped[..., 2]
    dofs = (3 * nid[..., None] + np.arange(3)).reshape(len(e), 24)
    ndof = 3 * n ** 3
    nu = float(material.poisson_ratio)
    Es = float(material.youngs_modulus)
    Ke = hex_stiffness((h, h, h), nu)                              # E = 1
    used = np.zeros(ndof, bool)
    used[dofs.ravel()] = True
    free = used.copy()
    free[dofs[0, :3]] = False                                      # pin one node: no rigid translation
    diag = np.bincount(dofs.ravel(), np.tile(np.diag(Ke), len(e)), minlength=ndof)
    inv_d = np.where(free & (diag > 0), 1.0 / np.where(diag > 0, diag, 1.0), 0.0)
    xyz = corners.reshape(len(e), 8, 3) * h                        # unwrapped positions

    def apply(u):
        out = np.bincount(dofs.ravel(), (u[dofs] @ Ke).ravel(), minlength=ndof)
        out[~free] = 0.0
        return out

    B0 = _strain_matrix((h, h, h), 0.0, 0.0, 0.0)
    D = elasticity_matrix(Es, nu)

    def run(eps):
        """Total element strains for a macroscopic Voigt strain ``eps``."""
        E3 = np.array([[eps[0], eps[5] / 2, eps[4] / 2], [eps[5] / 2, eps[1], eps[3] / 2],
                       [eps[4] / 2, eps[3] / 2, eps[2]]])
        ua = (xyz @ E3.T).reshape(len(e), 24)                      # affine part at the element nodes
        f = -np.bincount(dofs.ravel(), (ua @ Ke).ravel(), minlength=ndof)
        f[~free] = 0.0
        u = np.zeros(ndof)
        r = f.copy()
        z = inv_d * r
        p_ = z.copy()
        rz = float(r @ z)
        nf = float(np.linalg.norm(f)) or 1.0
        for _ in range(20 * n * 4):
            Ap = apply(p_)
            a = rz / float(p_ @ Ap)
            u += a * p_
            r -= a * Ap
            if np.linalg.norm(r) / nf < tol:
                break
            z = inv_d * r
            rz2 = float(r @ z)
            p_ = z + (rz2 / rz) * p_
            rz = rz2
        else:
            log.warning("[FluidForm] unit-cell homogenisation did not converge")
        return (ua + u[dofs]) @ B0.T                               # (Ne, 6)

    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        strain = run(np.array([1.0, 0, 0, 0, 0, 0]))
        mean_s = (strain @ D.T).sum(axis=0) / n ** 3               # void voxels carry nothing
        C11, C12 = float(mean_s[0]), float(mean_s[1])
        E_star = (C11 - C12) * (C11 + 2 * C12) / (C11 + C12)
        nu_star = C12 / (C11 + C12)
        # unit uniaxial macroscopic stress along x
        strain = run(np.array([1.0, -nu_star, -nu_star, 0, 0, 0]) / E_star)
        vm = von_mises(strain @ D.T)
    return rho, E_star / Es, float(np.percentile(vm, 99.0)), nu_star


_DENSITIES = (0.15, 0.2, 0.27, 0.36, 0.48)


def fit_lattice(lattice, densities: Sequence[float] = _DENSITIES, cells: int = 48,
                material: MechanicalMaterial = PLA) -> LatticeFit:
    """Fit Gibson-Ashby laws to unit-cell runs of ``lattice`` at ``densities``,
    each cell ``cells`` voxels across (a wall at density 0.15 is then about
    two voxels thick; the laws extrapolate below that). Ten to twenty seconds
    a lattice."""
    t, rho = density_curve(lattice)
    rows = []
    for target in densities:
        th = float(np.interp(target, rho, t))
        r, e, k, nu_ = _cell_solve(lattice, th, cells, material)
        rows.append({"thickness": th, "rho": r, "E_ratio": e, "stress_factor": k, "poisson": nu_})
    lr = np.log([s["rho"] for s in rows])
    n_, logC = np.polyfit(lr, np.log([s["E_ratio"] for s in rows]), 1)
    mb, logA = np.polyfit(lr, np.log([s["stress_factor"] for s in rows]), 1)
    name = type(lattice).__name__ + (" sheet" if getattr(lattice, "lattice_type", 0) % 10 >= 0.5 else "")
    return LatticeFit(name, float(lattice.period), float(math.exp(logC)), float(n_), float(math.exp(logA)),
                      float(-mb), t, rho, rows)


_FITS: Dict[tuple, LatticeFit] = {}

# fit_lattice(cls(period=1, ...)) with the defaults (48 voxels a cell, PLA's
# Poisson's ratio): (C, n, A, b). Tests/test_issue114_s4_lattice.py refits one
# and checks it against this table. Other lattices are fitted on first use.
FITTED = {
    ("Gyroid", 0, False): (0.596, 1.348, 2.352, 1.162),
    ("SchwarzP", 0, False): (0.786, 1.792, 2.167, 1.318),
    ("SchwarzD", 0, False): (0.587, 1.207, 2.620, 1.033),
}


def lattice_fit(lattice, material: Optional[MechanicalMaterial] = None,
                densities: Sequence[float] = _DENSITIES, cells: int = 48) -> LatticeFit:
    """``fit_lattice``, cached per lattice class, type, Poisson's ratio
    (``material``'s, default PLA's: the only material property the
    homogenised ratios depend on) and fitting settings. The laws don't depend
    on the period; the density curve scales with it."""
    nu = float((material or PLA).poisson_ratio)
    shape = (type(lattice).__name__, int(getattr(lattice, "lattice_type", 0) % 10 >= 0.5),
             bool(getattr(lattice, "invert", 0)))
    dens = tuple(float(d) for d in densities)
    key = shape + (round(nu, 6), dens, int(cells))
    fit = _FITS.get(key)
    P = float(lattice.period)
    if fit is None:
        unit = _local(lattice)
        unit.period = 1.0
        stored = (shape in FITTED and abs(nu - PLA.poisson_ratio) < 1e-9
                  and dens == _DENSITIES and int(cells) == 48)
        if stored:
            t, rho = density_curve(unit)
            name = shape[0] + (" sheet" if shape[1] else "")
            fit = LatticeFit(name, 1.0, *FITTED[shape], t, rho)
        else:
            fit = fit_lattice(unit, densities=dens, cells=int(cells), material=material or PLA)
        _FITS[key] = fit
    # the laws and the density curve don't depend on the period (the thickness
    # parameter is a level-set offset, not a length)
    return dataclasses.replace(fit, period=P)


# ═══════════════════════════════════════════════════════════════════════════
#  Grading
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class GradedLattice:
    """What ``grade_lattice`` found.

    density : (nx, ny, nz) relative density of the lattice (1 in the skin and
              kept regions; 0 outside the part).
    safety  : (nx, ny, nz) yield over the peak wall stress, per voxel.
    fea     : the last analysis (homogenised).
    """
    part: object
    lattice: object
    fit: LatticeFit
    grid: VoxelGrid
    material: MechanicalMaterial
    density: np.ndarray
    solid: np.ndarray
    safety: np.ndarray
    fea: FEAResult
    target_safety: float
    density_range: tuple
    skin: float
    history: List[dict]
    converged: bool
    keep: tuple = ()                            # the kept regions, as given (objects or callables)
    keep_mask: Optional[np.ndarray] = None      # (nx, ny, nz) voxels the kept regions hold solid
    keep_voxel_mask: Optional[np.ndarray] = None  # those held by callables: exported as voxels

    @property
    def min_safety(self) -> float:
        s = self.safety[np.isfinite(self.safety)]
        return float(s.min()) if s.size else math.inf

    def safety_percentile(self, q: float = 1.0) -> float:
        """A low percentile of the safety factor: ignores the few voxels at load and
        support edges, where a voxel model's stress is singular."""
        s = self.safety[np.isfinite(self.safety)]
        return float(np.percentile(s, q)) if s.size else math.inf

    @property
    def mass_fraction(self) -> float:
        """The part's mass as graded, over the mass if it were solid."""
        dom = self.grid.solid
        return float(np.where(self.solid, 1.0, self.density)[dom].mean())

    @property
    def feasible(self) -> bool:
        """Whether the part reaches the target safety (at its 1st percentile, so
        a few voxels at load and support edges don't count). False when the
        lattice tops out at the density range, or a skin or kept region is
        itself overstressed: widen the range, thicken the skin, or keep that
        region solid."""
        return self.safety_percentile(1.0) >= 0.95 * self.target_safety

    def summary(self) -> str:
        return (f"{self.fit.name} graded to safety {self.target_safety:g}: density "
                f"{self.density[self.grid.solid & ~self.solid].min():.2f}-"
                f"{self.density[self.grid.solid & ~self.solid].max():.2f}, mass {self.mass_fraction:.2f} of solid, "
                f"safety {self.safety_percentile():.2f} (1st percentile), "
                f"{'feasible' if self.feasible else 'NOT feasible in the density range'}, "
                f"{len(self.history)} analyses")

    __str__ = summary

    def print_summary(self):
        print(self.summary())

    def thickness(self) -> np.ndarray:
        """The lattice thickness parameter per voxel (the lattice's own units)."""
        return self.fit.thickness(self.density)

    def to_object(self, name: Optional[str] = None, **material_kw):
        """The graded lattice clipped to the part, with its skin, as a
        GeometryObject. ``material_kw`` (color, ...) go to the object."""
        obj = _graded_class()(self, name=name or f"graded {self.fit.name}", **material_kw)
        obj.mechanical = self.material
        return obj

    def ir(self):
        """The graded part as an IR node, world coordinates."""
        from ..ir import grids, nodes as n
        g = self.grid
        lat_obj = copy.deepcopy(self.lattice)
        lat_obj.set_field_driven()
        node = lat_obj.to_ir()
        if not isinstance(node, n.FieldThickness):
            raise TypeError(f"{type(self.lattice).__name__} can't be graded (no field-driven thickness)")
        th = self.thickness()
        lat = g.solid & ~self.solid
        t_hi = float(th[lat].max()) if lat.any() else float(self.lattice.thickness)
        t0 = 0.5 * t_hi                                    # FieldThickness scales by m in [0.1, 2]
        m = np.where(lat, th / t0, 2.0)
        # pad by two cells with the edge values: the volume reads zero past its box
        m = np.pad(m, 2, mode="edge")
        lo = tuple(float(v) for v in g.origin - 2 * g.cell)
        hi = tuple(float(v) for v in g.origin + (np.array(g.shape) + 2) * g.cell)
        child = dataclasses.replace(node.child, thickness=t0)
        graded = dataclasses.replace(node, child=child, lo=lo, hi=hi, strength=1.0,
                                     field=grids.Volume(array=np.clip(m, 0.1, 2.0)))
        part = self.part.to_ir()
        inside = graded
        if self.skin > 0:
            inside = n.Union(inside, n.Shell(part, float(self.skin)))
        # kept regions are solid in the analysis, so solid in the part: an
        # object's own shape; a callable's kept voxels as a distance grid
        if self.keep_voxel_mask is not None and self.keep_voxel_mask.any():
            inside = n.Union(inside, _mask_sdf(self.keep_voxel_mask, g))
        for r in self.keep:
            if hasattr(r, "to_ir"):
                inside = n.Union(inside, r.to_ir())
        return n.Intersect(part, inside)


def _mask_sdf(mask: np.ndarray, grid: VoxelGrid, refine: int = 4):
    """A distance-grid IR node whose solid covers ``mask``'s voxels (whole
    cubes). Sampled ``refine`` times finer than the grid over the mask's box
    (two voxels of void all round), zero on the voxels' faces; trilinear
    interpolation rounds a convex corner inwards by up to 0.62 of a sample
    spacing, so the field is lowered by 0.65 of one: the solid then holds every
    kept voxel whole and reaches past its faces by under a sixth of a voxel."""
    from scipy import ndimage
    from ..ir import grids, nodes as n
    pad, r = 2, max(int(refine), 1)
    idx = np.argwhere(mask)
    i0 = idx.min(axis=0) - pad
    i1 = idx.max(axis=0) + 1 + pad
    m = np.zeros(tuple(i1 - i0), bool)
    lo_i, hi_i = np.maximum(i0, 0), np.minimum(i1, mask.shape)
    m[tuple(slice(a - b, c - b) for a, b, c in zip(lo_i, i0, hi_i))] = mask[tuple(slice(a, c) for a, c in
                                                                                zip(lo_i, hi_i))]
    for ax in range(3):
        m = np.repeat(m, r, axis=ax)
    h = grid.cell / r
    d_out = ndimage.distance_transform_edt(~m, sampling=h)
    d_in = ndimage.distance_transform_edt(m, sampling=h)
    half = 0.5 * float(h.min())
    d = (np.where(m, -(d_in - half), d_out - half) - 0.65 * float(h.min())).astype(np.float32)
    lo = grid.origin + i0 * grid.cell + 0.5 * h                 # the first sample's centre
    hi = lo + h * (np.array(m.shape) - 1)
    return n.GridSDF(tuple(float(v) for v in lo), tuple(float(1.0 / c) for c in h),
                     tuple(float(v) for v in hi), grids.Grid(array=np.ascontiguousarray(d)), 2, 0.0)


def _graded_class():
    from ..geometry_object import GeometryObject

    class GradedLatticeShape(GeometryObject):
        """A stress-graded lattice clipped to its part."""

        def __init__(self, graded, **kw):
            super().__init__(**kw)
            self.center = (0.0, 0.0, 0.0)
            self.graded = graded
            self._tree = graded.ir()

        def custom_ir(self):
            return self._tree

    return GradedLatticeShape


def _local_max(field_, domain, radius_cells):
    """The maximum over a ball of ``radius_cells`` within the domain."""
    from scipy import ndimage
    k = max(int(round(radius_cells)), 0)
    if k == 0:
        return field_
    ax = np.arange(-k, k + 1)
    ball = sum(a ** 2 for a in np.meshgrid(ax, ax, ax, indexing="ij")) <= k * k
    return np.where(domain, ndimage.maximum_filter(np.where(domain, field_, 0.0), footprint=ball,
                                                   mode="constant"), 0.0)


def _smooth(field_, domain, radius_cells):
    """A cone-weighted mean over the domain (radius in cells)."""
    from scipy import ndimage
    r = max(float(radius_cells), 1.0)
    k = int(math.ceil(r))
    ax = np.arange(-k, k + 1)
    d = np.sqrt(sum(a ** 2 for a in np.meshgrid(ax, ax, ax, indexing="ij")))
    w = np.maximum(0.0, r - d)
    num = ndimage.correlate(np.where(domain, field_, 0.0), w, mode="constant")
    den = ndimage.correlate(domain.astype(float), w, mode="constant")
    return np.where(domain, num / np.maximum(den, 1e-12), 0.0)


def grade_lattice(part, lattice, case: LoadCase, material: Optional[MechanicalMaterial] = None,
                  safety: float = 2.0, density_range=(0.1, 0.5), resolution: int = 48,
                  cell: Optional[float] = None, skin: float = 0.0, keep=None, smooth: Optional[float] = None,
                  iterations: int = 12, tol: float = 0.01, fit: Optional[LatticeFit] = None,
                  verbose: bool = False) -> GradedLattice:
    """Size ``lattice`` through ``part`` so its walls stay ``safety`` below yield.

    part          : the solid to fill (any FluidForm object).
    lattice       : a TPMS lattice (Gyroid, SchwarzP, SchwarzD, ...): its type,
                    period and orientation are kept; its thickness is graded.
    case          : a ``LoadCase``; supports and loads act on the part's surface.
                    ``Gravity`` weighs each voxel at the material's density
                    times its relative density (1 in the skin and kept regions).
    material      : default ``part.mechanical``.
    safety        : the target yield / peak-stress ratio in the lattice's walls.
    density_range : the lightest and densest lattice allowed (relative density).
    skin          : mm of solid wall at the part's surface (0: none).
    keep          : regions (objects or callables) kept solid, in the analysis
                    and in ``to_object()``: an object as its own shape, a
                    callable as the voxels it selects.
    smooth        : mm over which the density is averaged (default one lattice
                    period: a lattice can't change much within a cell).
    fit           : a ``LatticeFit`` (default: fitted once per lattice type
                    and Poisson's ratio).
    """
    if material is None:
        material = getattr(part, "mechanical", None)
        if material is None:
            raise ValueError("give the part a mechanical material (part.mechanical = PLA) or pass material=")
    lo_r, hi_r = float(density_range[0]), float(density_range[1])
    if not 0.0 < lo_r < hi_r <= 1.0:
        raise ValueError("density_range must be 0 < low < high <= 1")
    if getattr(lattice, "lattice_type", 0) % 10 >= 0.5:
        raise ValueError("grade a skeletal lattice: a sheet lattice's thinnest walls need a negative "
                         "thickness, which the field-driven thickness can't reach")
    fit = fit or lattice_fit(lattice, material)
    grid, _, _ = voxelise(part, resolution, cell)
    h = float(grid.cell.min())
    dom = grid.solid
    solid = np.zeros(grid.shape, bool)
    if skin > 0:
        d = _distance(part, grid.centres().reshape(-1, 3)).reshape(grid.shape)
        solid |= dom & (d > -float(skin))
    keeps = () if keep is None else tuple(keep if isinstance(keep, (list, tuple)) else [keep])
    keep_mask = np.zeros(grid.shape, bool)
    keep_voxels = np.zeros(grid.shape, bool)
    if keeps:
        pts = grid.centres().reshape(-1, 3)
        for r in keeps:
            m = dom & (region_distance(r, pts) <= 0.0).reshape(grid.shape)
            keep_mask |= m
            if not hasattr(r, "to_ir"):
                keep_voxels |= m
    solid |= keep_mask
    lat = dom & ~solid
    if not lat.any():
        raise ValueError("the skin and kept regions fill the whole part: nothing left to grade")
    radius = (float(smooth) if smooth else float(lattice.period)) / h
    # self-weight follows the graded density: the skin and kept regions weigh
    # the material's density, the lattice that times its relative density
    scaled = ScaledLoads(case, grid, material)
    allow = material.yield_strength / float(safety)
    rho = np.where(lat, hi_r, 0.0)
    history, converged, res = [], False, None
    for it in range(1, iterations + 1):
        stiff = np.where(solid, 1.0, np.where(lat, fit.stiffness(rho), 0.0))
        loads = scaled.at(np.where(solid, 1.0, rho))
        res = solve(grid, loads, material, stiffness=stiff, x0=None if res is None else res.displacement)
        vm = np.nan_to_num(res.von_mises)
        need = np.clip(fit.density_for_stress(vm, allow), lo_r, hi_r)
        # smoothed, but never below what a region needs: the local maximum over
        # half the radius first, then the cone average
        need = _local_max(need, lat, 0.5 * radius)
        need = np.clip(_smooth(need, lat, 0.5 * radius), lo_r, hi_r)
        new = np.where(lat, np.sqrt(rho * need), 0.0)          # damped: the stresses move as the stiffness does
        change = float(np.abs(new - rho)[lat].max())
        sf = _safety(vm, rho, solid, lat, fit, material)
        history.append({"change": change, "mass": float(np.where(solid, 1.0, rho)[dom].mean()),
                        "safety_p1": float(np.percentile(sf[np.isfinite(sf)], 1.0)),
                        "compliance": res.compliance})
        if verbose:
            print(f"  [grade] {it:2d}: change {change:.3f}, mass {history[-1]['mass']:.3f}, "
                  f"safety (1st pct) {history[-1]['safety_p1']:.2f}")
        rho = new
        if change < tol:
            converged = True
            break
    # the final density's analysis
    stiff = np.where(solid, 1.0, np.where(lat, fit.stiffness(rho), 0.0))
    res = solve(grid, scaled.at(np.where(solid, 1.0, rho)), material, stiffness=stiff, x0=res.displacement)
    vm = np.nan_to_num(res.von_mises)
    sf = _safety(vm, rho, solid, lat, fit, material)
    return GradedLattice(part, lattice, fit, grid, material, np.where(solid, 1.0, rho), solid, sf, res,
                         float(safety), (lo_r, hi_r), float(skin), history, converged,
                         keeps, keep_mask, keep_voxels)


def _safety(vm, rho, solid, lat, fit, material):
    peak = np.where(lat, vm * fit.stress_factor(rho), vm)
    sf = np.full(vm.shape, np.inf)
    on = (solid | lat) & (peak > 0)
    sf[on] = material.yield_strength / peak[on]
    sf[~(solid | lat)] = np.nan
    return sf
