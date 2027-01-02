"""Topology optimisation (structural optimisation, S5).

Given a design space (any FluidForm object), a load case and a material,
``optimise_topology`` finds where material should go: the stiffest part that
uses a given fraction of the space. It is SIMP (solid isotropic material with
penalisation) on the voxel grid of :mod:`.fea`:

- each voxel of the design space has a density x in [0, 1];
- a density filter (a cone of radius ``filter_radius``) smooths it, which
  sets the smallest member and stops checkerboards;
- an optional overhang filter (Langelaar's additive-manufacturing filter)
  keeps only material that rests on material below it, within 45° of the
  build direction, so the result prints without supports;
- the voxel stiffness is E (Emin + (1 - Emin) rho^p), p = 3, which makes
  grey densities poor value, so the design goes to solid and void;
- the compliance f . u (the work the loads do: lower is stiffer) is
  minimised under the volume limit, by optimality criteria, with the
  sensitivities from each solve's element strain energies.

    import numpy as np
    from fluidform import Box
    from fluidform.physics import LoadCase, FixedSupport, Force, PLA, optimise_topology

    space = Box(center=(0, 0, 0), bounds=(60, 20, 10))  # 120 x 40 x 20 mm (half-extents)
    case = LoadCase().add(FixedSupport(lambda p: p[:, 0] + 59.9),         # the x = -60 face
                          Force(lambda p: np.abs(p[:, 0] - 60) - 0.1, (0, -500, 0)))
    result = optimise_topology(space, case, PLA, volume_fraction=0.3, resolution=60)
    part = result.to_object()           # a GeometryObject: render, export, analyse
    result.fea.print_summary()          # the final design's stresses

Several load cases (``case`` a list of ``LoadCase``) are optimised together:
the objective is their weighted sum of compliances (``weights``, default 1
each), the usual way to design one part for loads that never act at once. A
case's weight sets how much its stiffness counts; ``case_weights`` divides
each by its compliance on the filled space, so they count alike.

The result is a shape (``to_object``), drawn from the density field's
``iso`` level set with a smoothed distance, so it renders, exports and
combines like any other object. ``keep`` and ``avoid`` regions fix material
on (mounting pads, load faces) or off (clearances, a bore); the faces where
supports and loads act are kept solid by default.

Units: mm, N, MPa. The solver is the CPU multigrid of :mod:`.fea`: a 60 x 20
x 10 design takes a few seconds, 120 x 40 x 20 a minute or two.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence

import numpy as np

from .fea import FEAResult, get_solver, solve, voxelise
from .loads import LoadCase, ScaledLoads, VoxelGrid, region_distance
from .materials import MechanicalMaterial

log = logging.getLogger(__name__)

__all__ = ["optimise_topology", "TopologyResult", "TopologyProblem", "case_weights"]

_AXES = {"+x": (0, 1), "-x": (0, -1), "+y": (1, 1), "-y": (1, -1), "+z": (2, 1), "-z": (2, -1)}


def _build_axis(direction):
    """(axis, sign) of a build direction: "+z", "-y", ... or a vector along an axis."""
    if direction is None:
        return None
    if isinstance(direction, str):
        if direction not in _AXES:
            raise ValueError(f"build direction must be one of {sorted(_AXES)}, got {direction!r}")
        return _AXES[direction]
    v = np.asarray(direction, dtype=np.float64).reshape(3)
    a = int(np.argmax(np.abs(v)))
    n = float(np.linalg.norm(v))
    if n == 0.0:
        raise ValueError("build direction must not be zero")
    if abs(v[a]) < 0.999 * n:
        raise ValueError("the overhang filter needs a build direction along a grid axis, e.g. (0, 0, 1)")
    return a, (1 if v[a] > 0 else -1)


# ═══════════════════════════════════════════════════════════════════════════
#  Filters
# ═══════════════════════════════════════════════════════════════════════════

class _DensityFilter:
    """rho = (W x) / (W 1) over the design space, W a cone of radius r cells."""

    def __init__(self, domain: np.ndarray, radius_cells: float):
        from scipy import ndimage
        self._nd = ndimage
        r = max(float(radius_cells), 1.0)
        k = int(math.ceil(r)) - 1 if float(r).is_integer() else int(math.floor(r))
        ax = np.arange(-k, k + 1)
        d = np.sqrt(sum(np.meshgrid(ax, ax, ax, indexing="ij")[i] ** 2 for i in range(3)))
        self.w = np.maximum(0.0, r - d)
        self.domain = domain
        self.norm = self._conv(domain.astype(np.float64))
        self.norm[~domain] = 1.0

    def _conv(self, a):
        return self._nd.correlate(a, self.w, mode="constant", cval=0.0)

    def forward(self, x):
        return np.where(self.domain, self._conv(np.where(self.domain, x, 0.0)) / self.norm, 0.0)

    def backward(self, g):
        """d/dx of sum(g * forward(x)): the kernel is symmetric, so W^T = W."""
        return np.where(self.domain, self._conv(np.where(self.domain, g / self.norm, 0.0)), 0.0)


class _Projection:
    """Heaviside projection (Wang, Lazarov and Sigmund 2011): pushes filtered
    densities towards 0 and 1 around a threshold ``eta``, sharper as ``beta``
    grows, so the design ends crisp rather than grey."""

    def __init__(self, beta: float = 1.0, eta: float = 0.5):
        self.beta, self.eta = float(beta), float(eta)

    def forward(self, rho):
        b, e = self.beta, self.eta
        self._rho = rho
        den = math.tanh(b * e) + math.tanh(b * (1.0 - e))
        return (math.tanh(b * e) + np.tanh(b * (rho - e))) / den

    def backward(self, g):
        b, e = self.beta, self.eta
        den = math.tanh(b * e) + math.tanh(b * (1.0 - e))
        return g * b * (1.0 - np.tanh(b * (self._rho - e)) ** 2) / den


class _OverhangFilter:
    """Langelaar's AM filter (2017), layer by layer up the build direction: a
    voxel keeps the smooth minimum of its own density and the smooth maximum
    of the five voxels below it (itself and its four side neighbours, i.e. a
    45° cone on a cubic grid). The first layer rests on the build plate."""

    P = 40.0
    EPS = 1e-4
    XI0 = 0.5

    def __init__(self, axis: int, sign: int):
        self.axis, self.sign = axis, sign
        self.Q = self.P + math.log(5.0) / math.log(self.XI0)

    def _to_layers(self, a):
        a = np.moveaxis(a, self.axis, 0)
        return a[::-1] if self.sign < 0 else a

    def _from_layers(self, a):
        a = a[::-1] if self.sign < 0 else a
        return np.moveaxis(a, 0, self.axis)

    @staticmethod
    def _stack(s):
        """The layer and its four side neighbours, zero past the edges: (5, ny, nz)."""
        p = np.pad(s, 1)
        return np.stack([p[1:-1, 1:-1], p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]])

    @staticmethod
    def _unstack(g):
        """The transpose of ``_stack``: (5, ny, nz) back onto one layer."""
        ny, nz = g.shape[1:]
        out = np.zeros((ny + 2, nz + 2))
        out[1:-1, 1:-1] += g[0]
        out[:-2, 1:-1] += g[1]
        out[2:, 1:-1] += g[2]
        out[1:-1, :-2] += g[3]
        out[1:-1, 2:] += g[4]
        return out[1:-1, 1:-1]

    def forward(self, rho):
        x = self._to_layers(rho)
        xi = np.empty_like(x)
        self._cache = []
        xi[0] = x[0]
        e = self.EPS
        for k in range(1, len(x)):
            s = self._stack(xi[k - 1])
            sp = np.sum(s ** self.P, axis=0) + 1e-30
            big = sp ** (1.0 / self.Q)                                   # smooth max below
            dd = x[k] - big
            root = np.sqrt(dd * dd + e)
            xi[k] = 0.5 * (x[k] + big - root + math.sqrt(e))              # smooth min
            self._cache.append((s, sp, big, dd, root))
        return self._from_layers(xi)

    def backward(self, g):
        """d/drho of sum(g * forward(rho)), from the last forward call."""
        lam = self._to_layers(g).copy()
        out = np.zeros_like(lam)
        for k in range(len(lam) - 1, 0, -1):
            s, sp, big, dd, root = self._cache[k - 1]
            dx = 0.5 * (1.0 - dd / root)
            dbig = 0.5 * (1.0 + dd / root)
            out[k] += lam[k] * dx
            gb = lam[k] * dbig * (self.P / self.Q) * sp ** (1.0 / self.Q - 1.0)
            lam[k - 1] += self._unstack(gb[None] * s ** (self.P - 1.0))
        out[0] += lam[0]
        return self._from_layers(out)


# ═══════════════════════════════════════════════════════════════════════════
#  The problem
# ═══════════════════════════════════════════════════════════════════════════

class TopologyProblem:
    """Design variables -> physical densities -> compliance, with gradients.

    ``optimise_topology`` drives it; it is public so a different optimiser
    (or a gradient check) can use the same model.
    """

    def __init__(self, grid: VoxelGrid, case, material: MechanicalMaterial,
                 volume_fraction: float, filter_radius: float, penal: float = 3.0,
                 e_min: float = 1e-6, keep: Optional[np.ndarray] = None, avoid: Optional[np.ndarray] = None,
                 build_direction=None, solve_tol: float = 1e-5, weights: Optional[Sequence[float]] = None,
                 solver="cpu"):
        """``case``: a ``LoadCase``, or a list of them, whose compliances are
        summed with ``weights`` (default 1 each). ``solver``: "cpu",
        "streamwise" or a callable (``fea.get_solver``)."""
        self.grid = grid
        self.solve = get_solver(solver)
        self.domain = grid.solid.copy()
        self.material = material
        self.volume_fraction = float(volume_fraction)
        self.penal = float(penal)
        self.e_min = float(e_min)
        # self-weight follows the design: each voxel weighs the material's
        # density times its own (see ``mass``)
        self.cases = _as_cases(case)
        self.weights = _check_weights(weights, len(self.cases))
        self.scaled_cases = [ScaledLoads(c, grid, material) for c in self.cases]
        self.scaled = self.scaled_cases[0]
        self.loads = self.scaled.base
        self.solve_tol = solve_tol
        self.keep = np.zeros(grid.shape, bool) if keep is None else (keep & self.domain)
        self.avoid = np.zeros(grid.shape, bool) if avoid is None else (avoid & self.domain & ~self.keep)
        self.free = self.domain & ~self.keep & ~self.avoid
        self.n_domain = int(self.domain.sum())
        # each voxel's share of the space's volume: equal, or by its fill fraction
        self.share = np.where(self.domain, 1.0 / self.n_domain, 0.0)
        if grid.fraction is not None:
            self.share = np.where(self.domain, grid.fraction, 0.0) / float(grid.fraction[self.domain].sum())
        h = float(grid.cell.min())
        self.filter = _DensityFilter(self.domain, filter_radius / h)
        self.projection = _Projection(1.0)
        ba = _build_axis(build_direction)
        self.overhang = None if ba is None else _OverhangFilter(*ba)
        self._u = [None] * len(self.cases)

    # -- design -> physical ---------------------------------------------------------

    def physical(self, x):
        rho = self.projection.forward(self.filter.forward(x))
        if self.overhang is not None:
            rho = self.overhang.forward(rho)
        rho = np.where(self.keep, 1.0, np.where(self.avoid, 0.0, rho))
        return np.where(self.domain, rho, 0.0)

    def shape_density(self, x):
        """The density to draw the part from: filtered but not projected (and
        through the overhang filter). Its 0.5 level is the projected design's
        (the projection's threshold is 0.5), but it varies smoothly, so the
        surface has no voxel steps."""
        rho = self.filter.forward(x)
        if self.overhang is not None:
            rho = self.overhang.forward(rho)
        rho = np.where(self.keep, 1.0, np.where(self.avoid, 0.0, rho))
        return np.where(self.domain, rho, 0.0)

    def _back(self, g):
        """Chain a gradient wrt the physical densities back to the design variables
        (uses the last ``physical`` call's state)."""
        g = np.where(self.free, g, 0.0)
        if self.overhang is not None:
            g = self.overhang.backward(g)
        return np.where(self.free, self.filter.backward(self.projection.backward(g)), 0.0)

    def volume(self, rho) -> float:
        """Material used, as a fraction of the design space."""
        if self.grid.fraction is None:
            return float(rho[self.domain].sum()) / self.n_domain
        return float((rho * self.share).sum())

    #: below this density a voxel's self-weight falls as rho^penal, like its
    #: stiffness, so near-void voxels can't carry weight they can't hold up
    #: (the "parasitic" self-weight of SIMP); at and above it, rho exactly
    MASS_KNEE = 0.1

    def mass(self, rho):
        """(the self-weight scale per voxel, its derivative wrt rho): rho above
        ``MASS_KNEE``, rho^p knee^(1 - p) below, continuous at the knee."""
        r = np.clip(rho, 0.0, 1.0)
        k, p = self.MASS_KNEE, self.penal
        low = r < k
        w = np.where(low, r ** p * k ** (1.0 - p), r)
        dw = np.where(low, p * r ** (p - 1.0) * k ** (1.0 - p), 1.0)
        return np.where(self.domain, w, 0.0), np.where(self.domain, dw, 0.0)

    def stiffness(self, rho):
        return np.where(self.domain, self.e_min + (1.0 - self.e_min) * np.clip(rho, 0.0, 1.0) ** self.penal, 0.0)

    # -- analysis ---------------------------------------------------------------------

    def evaluate(self, x, warm: bool = True):
        """(compliance, d compliance / dx, volume, d volume / dx, physical density, FEAResult).

        With several load cases the compliance is their weighted sum and the
        FEAResult the first case's; ``self.results`` and ``self.compliances``
        (unweighted) hold every case's."""
        rho = self.physical(x)
        scale = self.stiffness(rho)
        w, dw = self.mass(rho)
        dscale = (1.0 - self.e_min) * self.penal * np.clip(rho, 0.0, 1.0) ** (self.penal - 1.0)
        c_total, dc_drho, results = 0.0, np.zeros(self.grid.shape), []
        for k, (scaled, wk) in enumerate(zip(self.scaled_cases, self.weights)):
            loads = scaled.at(w)
            res = self.solve(self.grid, loads, self.material, stiffness=scale, tol=self.solve_tol,
                             x0=self._u[k] if warm else None)
            self._u[k] = res.displacement
            # c = f.u, dc/dscale_e = -u_e^T (E K0) u_e = -2 energy_e / scale_e; with
            # self-weight the load depends on the design too: + 2 u . df/dw_e
            dc_dscale = np.where(self.domain, -2.0 * res.energy / np.where(scale > 0, scale, 1.0), 0.0)
            g = dc_dscale * dscale
            if scaled.per_voxel is not None:
                g = g + 2.0 * scaled.work_gradient(res.displacement) * dw
            dc_drho += wk * g
            c_total += wk * res.compliance
            results.append(res)
            if k == 0:
                self.loads = loads
        self.results = results
        self.compliances = [r.compliance for r in results]
        dc = self._back(dc_drho)
        rho_again = self.physical(x)          # re-runs the overhang filter's cache for the volume pass
        dv = self._back(self.share)
        return c_total, dc, self.volume(rho_again), dv, rho, results[0]

    # -- first mode -------------------------------------------------------------------

    #: below ``MASS_KNEE`` a voxel's mass in the modal analysis falls as
    #: rho^MODAL_POWER: faster than its stiffness (rho^penal), so near-void
    #: regions don't ring at low frequencies of their own (Pedersen 2000)
    MODAL_POWER = 6.0

    def modal_mass(self, rho):
        """(the mass scale per voxel for the modal analysis, its derivative wrt rho)."""
        r = np.clip(rho, 0.0, 1.0)
        k, q = self.MASS_KNEE, self.MODAL_POWER
        low = r < k
        w = np.where(low, r ** q * k ** (1.0 - q), r)
        dw = np.where(low, q * r ** (q - 1.0) * k ** (1.0 - q), 1.0)
        return np.where(self.domain, w, 0.0), np.where(self.domain, dw, 0.0)

    def frequency(self, x, gradient: bool = True, tol: float = 1e-4):
        """(the design's first natural frequency in Hz, d frequency / dx, the
        ``ModalResult``): the part on its supports (the first load case's),
        with its own mass and every ``RemoteMass`` of that case. A frequency
        floor is the constraint ``frequency(x)[0] >= floor``; its gradient
        assumes the first mode is not a repeated one."""
        from .modal import natural_frequencies
        rho = self.physical(x)
        w, dw = self.modal_mass(rho)
        modes = natural_frequencies(self.grid, self.scaled.base, self.material, stiffness=self.stiffness(rho),
                                    mass=w, tol=tol)
        if not gradient:
            return modes.frequency, None, modes
        dk, dm = modes.sensitivity(0)
        dscale = (1.0 - self.e_min) * self.penal * np.clip(rho, 0.0, 1.0) ** (self.penal - 1.0)
        return modes.frequency, self._back(dk * dscale + dm * dw), modes


# ═══════════════════════════════════════════════════════════════════════════
#  Result
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class TopologyResult:
    """What ``optimise_topology`` found.

    density    : (nx, ny, nz) physical densities in [0, 1] (0 outside the space).
    grid       : the design space's ``VoxelGrid``.
    fea        : the last solve (on the SIMP-penalised densities); with
                 several load cases, the first case's (``feas`` has them all).
    history    : per iteration, {"compliance", "volume", "change"}; with
                 several load cases, also "compliances" (each case's, unweighted).
    """
    density: np.ndarray
    grid: VoxelGrid
    material: MechanicalMaterial
    fea: FEAResult
    history: List[dict]
    volume_fraction: float
    converged: bool
    seconds: float
    build_direction: object = None
    case: Optional[LoadCase] = None
    smooth_density: Optional[np.ndarray] = None   # filtered, unprojected: what the shape is drawn from
    cases: Optional[list] = None                  # every load case
    feas: Optional[list] = None                   # the last solve of each case
    weights: Optional[list] = None                # each case's weight in the objective
    frequency: Optional[float] = None             # the design's first natural frequency, Hz (if asked for)

    @property
    def compliance(self) -> float:
        return float(self.history[-1]["compliance"]) if self.history else math.nan

    @property
    def iterations(self) -> int:
        return len(self.history)

    def summary(self) -> str:
        return (f"topology: {self.iterations} iterations ({'converged' if self.converged else 'stopped'}), "
                f"volume {self.history[-1]['volume']:.3f} of the space (target {self.volume_fraction:.3f}), "
                f"compliance {self.compliance:.4g} N mm, "
                + (f"first mode {self.frequency:.4g} Hz, " if self.frequency is not None else "")
                + f"{self.seconds:.1f} s")

    def print_summary(self):
        print(self.summary())

    __str__ = summary

    def solid(self, iso: float = 0.5) -> np.ndarray:
        """The voxels at or above ``iso``."""
        return self.density >= iso

    def distance(self, iso: float = 0.5, refine: Optional[int] = None, smooth: float = 0.25,
                 one_piece: bool = False, printable: bool = False):
        """A signed distance field of the ``iso`` level set, sampled on the grid's
        voxel centres refined ``refine`` times: (values, origin, spacing). The
        density (``smooth_density``, the filtered field whose 0.5 level is the
        design's surface, else ``density``) is interpolated (cubic) onto the finer
        grid (``refine`` None: up to 4 times, about 16 million samples at most),
        thresholded, turned into a distance by an exact
        Euclidean distance transform and smoothed by a Gaussian of ``smooth``
        voxels of the design grid. Raising it to about 0.75 takes out the
        voxel-scale ripples the projection leaves on the surface, but it rounds
        corners and thins walls only a few voxels thick (a normalised positive kernel keeps the field 1-Lipschitz, so it
        never overstates the distance to the surface).

        Two clean-ups on the refined solid, before the distance transform, for
        a part to be made: ``one_piece`` keeps only its largest connected piece
        (the level set of a grey density can leave specks that carry nothing);
        ``printable`` (needs the result's ``build_direction``) fills every
        overhang the surface drawn between voxel centres still has (the
        overhang filter supports each design voxel, but the interpolated
        surface, and its meeting with ``keep`` regions, can dip into small
        ceilings) with a 45 degree cone under it. Both change the shape by
        less than a design voxel; ``printable`` only adds material. The
        smoothing afterwards can round a crown where two 45 degree flanks meet
        back into a short ceiling of about ``smooth`` voxels."""
        from scipy import ndimage
        g = self.grid
        # the density at the voxel centres, with two voxels of void all round so
        # the surface closes at the design space's faces; linear between centres,
        # so a solid/void step puts the 0.5 level on the voxel face
        pad = 2
        src = self.density if self.smooth_density is None else self.smooth_density
        dens = np.pad(src, pad)
        if refine is None:
            refine = int(np.clip(np.floor((16e6 / dens.size) ** (1.0 / 3.0)), 1, 4))
        r = max(int(refine), 1)
        # samples on the voxel faces' lattice, refined r times, so the field's box
        # lines up with the grid it came from: sample k of an axis sits at voxel
        # index k / r - 0.5 of the padded density (centres at whole indices)
        fine = dens
        for ax in range(3):
            m = (dens.shape[ax]) * r + 1
            W = _catmull_rom(dens.shape[ax], np.arange(m) / r - 0.5)
            fine = np.moveaxis(np.tensordot(W, np.moveaxis(fine, ax, 0), axes=(1, 0)), 0, ax)
        origin = g.origin - pad * g.cell
        spacing = g.cell / r
        inside = fine >= iso
        if printable and self.build_direction is None:
            raise ValueError("printable needs the result's build_direction")
        half = 0.5 * float(spacing.min())
        for _ in range(4):
            if one_piece:
                inside = _largest_piece(inside)
            if printable:
                inside = _fill_overhangs(inside, *_build_axis(self.build_direction))
            d_out = ndimage.distance_transform_edt(~inside, sampling=spacing)
            d_in = ndimage.distance_transform_edt(inside, sampling=spacing)
            d = np.where(inside, -(d_in - half), d_out - half)
            if smooth > 0:
                d = ndimage.gaussian_filter(d, smooth * r, mode="nearest")
            if not one_piece:
                break
            # smoothing can cut a thin neck and strand what hung on it: drop
            # those strays (and the neck) and go again
            solid = d < 0
            stray = solid & ~_largest_piece(solid)
            if not stray.any():
                break
            inside = inside & ~ndimage.binary_dilation(stray, iterations=max(2, int(math.ceil(2 * smooth * r))))
        return d, origin, spacing

    def to_object(self, iso: float = 0.5, refine: Optional[int] = None, smooth: float = 0.25, name: str = "topology",
                  one_piece: bool = False, printable: bool = False, **material_kw):
        """The design as a GeometryObject (a baked distance grid in world
        coordinates): render it, export it, ``analyse`` it, or combine it with
        other shapes. ``one_piece``, ``printable``: see ``distance``.
        ``material_kw`` (color, roughness, ...) go to the object."""
        d, origin, spacing = self.distance(iso, refine, smooth, one_piece, printable)
        obj = _topology_class()(d, origin, spacing, name=name, **material_kw)
        obj.mechanical = self.material
        obj.topology = self
        return obj


def _largest_piece(mask: np.ndarray) -> np.ndarray:
    """``mask`` with only its largest face-connected piece."""
    from scipy import ndimage
    lab, n = ndimage.label(mask)
    if n <= 1:
        return mask
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    return lab == int(np.argmax(sizes))


def _fill_overhangs(mask: np.ndarray, axis: int, sign: int) -> np.ndarray:
    """``mask`` with a 45 degree cone of solid under every overhang: from the
    top layer down (along ``sign`` of ``axis``), each layer gains the layer
    above it eroded by one voxel (its four side neighbours), and what is
    still unsupported (a ridge too thin to erode) straight below, so every
    solid voxel rests on one of the five below it."""
    a = np.moveaxis(mask, axis, 0)
    a = (a[::-1] if sign < 0 else a).copy()

    def cross(m, erode):
        out = m.copy()
        for dst, src in (((slice(1, None), slice(None)), (slice(None, -1), slice(None))),
                         ((slice(None, -1), slice(None)), (slice(1, None), slice(None))),
                         ((slice(None), slice(1, None)), (slice(None), slice(None, -1))),
                         ((slice(None), slice(None, -1)), (slice(None), slice(1, None)))):
            if erode:
                out[dst] &= m[src]
            else:
                out[dst] |= m[src]
        if erode:
            out[0, :] = out[-1, :] = False
            out[:, 0] = out[:, -1] = False
        return out

    for k in range(a.shape[0] - 2, -1, -1):
        up = a[k + 1]
        a[k] |= cross(up, True)
        a[k] |= up & ~cross(a[k], False)
    a = a[::-1] if sign < 0 else a
    return np.moveaxis(a, 0, axis)


def _catmull_rom(n: int, pos: np.ndarray) -> np.ndarray:
    """(len(pos), n) Catmull-Rom interpolation weights at fractional indices
    ``pos`` of n samples (indices past the ends clamp to them)."""
    i0 = np.floor(pos).astype(int)
    t = pos - i0
    w = np.stack([(-t ** 3 + 2 * t ** 2 - t) / 2, (3 * t ** 3 - 5 * t ** 2 + 2) / 2,
                  (-3 * t ** 3 + 4 * t ** 2 + t) / 2, (t ** 3 - t ** 2) / 2], axis=1)
    W = np.zeros((len(pos), n))
    rows = np.arange(len(pos))
    for j in range(4):
        np.add.at(W, (rows, np.clip(i0 - 1 + j, 0, n - 1)), w[:, j])
    return W


def _topology_class():
    from ..geometry_object import GeometryObject

    class TopologyShape(GeometryObject):
        """A topology-optimisation result: a distance field sampled on a grid."""

        def __init__(self, values, origin, spacing, **kw):
            super().__init__(**kw)
            self.center = (0.0, 0.0, 0.0)
            self._values = np.ascontiguousarray(values, dtype=np.float32)
            self._origin = np.asarray(origin, np.float64)
            self._spacing = np.asarray(spacing, np.float64)
            self._ir_grid = None

        def custom_ir(self):
            from ..ir import grids, nodes as n
            if self._ir_grid is None:       # one Grid per shape: a new one is a new structure, compiled and kept again
                self._ir_grid = grids.Grid(array=self._values)
            v = self._values
            lo = tuple(float(a) for a in self._origin)
            hi = tuple(float(a + s * (k - 1)) for a, s, k in zip(self._origin, self._spacing, v.shape))
            scale = tuple(float(1.0 / s) for s in self._spacing)
            border = np.concatenate([v[[0, -1]].ravel(), v[:, [0, -1]].ravel(), v[:, :, [0, -1]].ravel()])
            margin = max(float(border.min()), 0.0)
            return n.GridSDF(lo, scale, hi, self._ir_grid, 2, margin)

        def aabb_hint(self):
            v = self._values
            hi = self._origin + self._spacing * (np.array(v.shape) - 1)
            return tuple(self._origin), tuple(hi)

    return TopologyShape


# ═══════════════════════════════════════════════════════════════════════════
#  The optimiser
# ═══════════════════════════════════════════════════════════════════════════

def _region_mask(region, grid: VoxelGrid) -> np.ndarray:
    """Voxels whose centres are inside ``region`` (an object, callable or list of them)."""
    if region is None:
        return np.zeros(grid.shape, bool)
    regions = region if isinstance(region, (list, tuple)) else [region]
    pts = grid.centres().reshape(-1, 3)
    out = np.zeros(len(pts), bool)
    for r in regions:
        out |= region_distance(r, pts) <= 0.0
    return out.reshape(grid.shape)


def _as_cases(case) -> list:
    """A LoadCase or a sequence of them, as a non-empty list."""
    cases = list(case) if isinstance(case, (list, tuple)) else [case]
    if not cases:
        raise ValueError("give at least one load case")
    for c in cases:
        if not isinstance(c, LoadCase):
            raise TypeError(f"expected a LoadCase, got {type(c).__name__}")
    return cases


def _check_weights(weights, n) -> list:
    if weights is None:
        return [1.0] * n
    w = [float(v) for v in weights]
    if len(w) != n:
        raise ValueError(f"{len(w)} weights for {n} load cases")
    if any(not math.isfinite(v) or v < 0.0 for v in w) or sum(w) <= 0.0:
        raise ValueError("weights must be finite, non-negative and not all zero")
    return w


def case_weights(space, cases, material: Optional[MechanicalMaterial] = None, resolution: int = 48,
                 cell: Optional[float] = None) -> List[float]:
    """Weights that make each load case count alike in a multi-case
    ``optimise_topology``: 1 / (the case's compliance on ``space`` filled
    solid, voxelised as the optimiser voxelises it). Each case's term then
    starts near the same size, so a heavy load doesn't drown a light one."""
    cases = _as_cases(cases)
    if material is None:
        objs = space if isinstance(space, (list, tuple)) else [space]
        material = next((getattr(o, "mechanical", None) for o in objs if getattr(o, "mechanical", None)), None)
        if material is None:
            raise ValueError("pass material= or give the space a mechanical material")
    grid, _, _ = voxelise(space, resolution, cell)
    out = []
    for c in cases:
        res = solve(grid, ScaledLoads(c, grid, material).at(grid.solid.astype(float)), material, tol=1e-6)
        if not res.compliance > 0.0:
            raise ValueError(f"load case {c.name!r} does no work on the space")
        out.append(1.0 / res.compliance)
    return out


def _loaded_voxels(problem_loads, grid: VoxelGrid) -> np.ndarray:
    """Solid voxels with a loaded or fixed node: kept solid so supports and loads
    always act on material."""
    nodal = np.abs(problem_loads.force).sum(axis=-1) > 0
    nodal |= problem_loads.fixed.any(axis=-1)
    for c in getattr(problem_loads, "remote", ()):      # a carried mass's fastener faces, loaded or not
        nodal.reshape(-1)[c.nodes] = True
    v = np.zeros(grid.shape, bool)
    for i in (0, 1):
        for j in (0, 1):
            for k in (0, 1):
                v |= nodal[i:i + grid.shape[0], j:j + grid.shape[1], k:k + grid.shape[2]]
    return v & grid.solid


def optimise_topology(space, case, material: Optional[MechanicalMaterial] = None,
                      volume_fraction: float = 0.3, resolution: int = 48, cell: Optional[float] = None,
                      filter_radius: Optional[float] = None, keep=None, avoid=None, keep_loaded: bool = True,
                      build_direction=None, penal: float = 3.0, iterations: int = 150, move: Optional[float] = None,
                      projection: bool = True, beta_max: float = 16.0, beta_every: int = 20,
                      tol: float = 0.01, ctol: float = 1e-3, e_min: float = 1e-4, solve_tol: float = 1e-5,
                      callback: Optional[Callable[[int, np.ndarray, dict], None]] = None,
                      verbose: bool = False, weights: Optional[Sequence[float]] = None,
                      solver="cpu", partial: bool = False, min_frequency: Optional[float] = None,
                      frequency_every: int = 0) -> TopologyResult:
    """The stiffest part inside ``space`` that uses ``volume_fraction`` of it.

    space           : the design space, any FluidForm object (or a list of them).
    case            : a ``LoadCase``; supports and loads act on the space's surface.
                      Or a list of them: the design minimises their compliances'
                      weighted sum (``weights``, default 1 each; ``case_weights``
                      makes each case count alike).
                      ``Gravity`` weighs each voxel at the material's density
                      times its design density (see ``TopologyProblem.mass``).
    material        : default ``space.mechanical``.
    volume_fraction : the share of the space to fill, 0 < f < 1.
    resolution, cell: voxels along the space's longest side, or the voxel size in mm.
    filter_radius   : mm; the smallest member is about twice this. Default 1.5 voxels.
    keep, avoid     : regions (objects or callables) forced solid or empty.
    keep_loaded     : keep the voxels where supports and loads act (default True).
    build_direction : "+z", "-y", (0, 0, 1), ...: with it, every voxel rests on
                      one below it within 45°, so the part prints unsupported
                      (Langelaar's overhang filter); the design space should
                      reach the build plate.
    penal, e_min    : the SIMP exponent and the void's relative stiffness (1e-4:
                      lower barely changes the design but slows the solver).
    iterations, move, tol, ctol : at most ``iterations`` updates of at most
                      ``move`` each (default 0.2, or 0.05 with a build direction:
                      the overhang filter makes larger steps oscillate); stop when the physical densities change by
                      less than ``tol``, or the compliance by less than ``ctol``
                      (relative) over five iterations, at full sharpness.
    projection, beta_max, beta_every : Heaviside projection of the filtered
                      density, its sharpness doubling every ``beta_every``
                      iterations (or sooner, once the design settles) up to
                      ``beta_max``, so the result is solid and void rather than grey.
    callback        : called as callback(iteration, density, info) each iteration.
    solver          : the linear solver: "cpu" (default, ``fea.solve``),
                      "streamwise" (the GPU solver, if installed: its cubes
                      bend correctly in walls two or three voxels thick), or a
                      callable with ``solve``'s signature. Each iteration
                      starts from the last one's displacements with either.
    partial         : voxels the space's surface crosses carry the share of
                      them it fills (``voxelise``), in stiffness, weight and
                      the volume fraction, so a curved space is no staircase.
    min_frequency, frequency_every : a floor in Hz on the first natural
                      frequency (the part on the first case's supports, with
                      its own mass and the case's ``RemoteMass`` items). It is
                      checked, not enforced: the final design's frequency is
                      ``result.frequency``, with a warning when it is below
                      the floor; every ``frequency_every`` iterations (0:
                      never) it is also measured into ``info["frequency"]``
                      for the callback. Optimality criteria carry one
                      constraint, the volume; to hold a floor, raise
                      ``volume_fraction`` until it is met, or drive
                      ``TopologyProblem.frequency`` (value and gradient) from
                      an optimiser that takes constraints.
    """
    t0 = time.perf_counter()
    if move is None:
        move = 0.05 if build_direction is not None else 0.2
    if not 0.0 < volume_fraction < 1.0:
        raise ValueError("volume_fraction must be between 0 and 1")
    if material is None:
        objs = space if isinstance(space, (list, tuple)) else [space]
        material = next((getattr(o, "mechanical", None) for o in objs if getattr(o, "mechanical", None)), None)
        if material is None:
            raise ValueError("give the space a mechanical material (space.mechanical = PLA) or pass material=")
    grid, _, _ = voxelise(space, resolution, cell, partial=partial)
    h = float(grid.cell.min())
    radius = float(filter_radius) if filter_radius else 1.5 * h
    keep_mask = _region_mask(keep, grid)
    cases = _as_cases(case)
    if keep_loaded:
        for c in cases:      # supports and surface loads (not self-weight)
            keep_mask |= _loaded_voxels(ScaledLoads(c, grid, material).base, grid)
    avoid_mask = _region_mask(avoid, grid)
    prob = TopologyProblem(grid, cases, material, volume_fraction, radius, penal, e_min,
                           keep_mask, avoid_mask, build_direction, solve_tol, weights, solver)
    multi = len(cases) > 1
    if not projection:
        prob.projection.beta = 1e-6   # tanh(b t) / tanh(b) -> t: the identity
    if prob.keep.sum() > volume_fraction * prob.n_domain:
        raise ValueError(f"the kept regions alone fill {prob.keep.sum() / prob.n_domain:.2f} of the space, "
                         f"more than volume_fraction={volume_fraction}")

    x = np.where(prob.free, volume_fraction, 0.0)
    x = np.where(prob.keep, 1.0, x)
    history, converged, res, since, rho_prev = [], False, None, 0, None
    for it in range(1, iterations + 1):
        c, dc, v, dv, rho, res = prob.evaluate(x)
        x_eval = x
        x = _oc_update(prob, x, dc, dv, move)
        # progress is judged on the physical design: once the projection is
        # sharp, design variables can swing at the move limit without changing it
        change = 1.0 if rho_prev is None else float(np.abs(rho - rho_prev)[prob.domain].max())
        rho_prev = rho
        info = {"compliance": c, "volume": v, "change": change, "beta": prob.projection.beta}
        if multi:
            info["compliances"] = list(prob.compliances)
        if frequency_every and it % frequency_every == 0:
            info["frequency"] = prob.frequency(x_eval, gradient=False)[0]
        history.append(info)
        if verbose:
            print(f"  [topology] {it:3d}: compliance {c:.5g}, volume {v:.3f}, change {change:.3f}, "
                  f"cg {res.iterations}, beta {prob.projection.beta:g}")
        if callback is not None:
            callback(it, rho, info)
        recent = [h["compliance"] for h in history[-6:]]
        plateau = (len(recent) == 6 and since >= 5
                   and (max(recent) - min(recent)) <= ctol * abs(recent[-1]))
        settled = change < tol or plateau
        # optimality criteria can fall into a two-cycle (compliance up, down, up,
        # down): halve the move limit each time it does
        if len(history) >= 5:
            steps = np.diff([h["compliance"] for h in history[-5:]])
            if np.all(steps[1:] * steps[:-1] < 0):
                move = max(0.5 * move, 0.005)
        at_max = not projection or prob.projection.beta >= beta_max
        if settled and at_max:
            converged = True
            break
        since += 1
        if projection and not at_max and (settled or since >= beta_every):
            prob.projection.beta = min(2.0 * prob.projection.beta, beta_max)
            since = 0
    # the final design's analysis
    c, _, v, _, rho, res = prob.evaluate(x)
    last = {"compliance": c, "volume": v, "change": 0.0}
    if multi:
        last["compliances"] = list(prob.compliances)
    history.append(last)
    f1 = None
    if min_frequency is not None or frequency_every:
        f1 = prob.frequency(x, gradient=False)[0]
        last["frequency"] = f1
        if min_frequency is not None and f1 < min_frequency:
            log.warning(f"[FluidForm] topology: the first mode is {f1:.4g} Hz, below the {min_frequency:.4g} Hz asked for: "
                        f"raise volume_fraction")
    return TopologyResult(rho, grid, material, res, history, volume_fraction, converged,
                          time.perf_counter() - t0, build_direction, cases[0], prob.shape_density(x),
                          cases=cases, feas=list(prob.results), weights=list(prob.weights), frequency=f1)


def _oc_update(prob: TopologyProblem, x, dc, dv, move):
    """Optimality criteria: x <- x sqrt(-dc / (lambda dv)), within the move limit,
    with lambda found by bisection so the physical volume meets the target."""
    free = prob.free
    # the overhang filter can make a sensitivity slightly positive or a volume
    # sensitivity vanish (a voxel nothing supports): keep the ratio defined
    neg = np.maximum(-dc, 1e-12 * max(float(np.abs(dc[free]).max()) if free.any() else 1.0, 1e-30))
    vol = np.maximum(dv, 1e-12 * max(float(np.abs(dv[free]).max()) if free.any() else 1.0, 1e-30))
    ratio = np.where(free, neg / vol, 0.0)
    lo, hi = 1e-30, max(float(ratio.max()), 1e-30) * 1e4
    lo_x, hi_x = np.maximum(x - move, 0.0), np.minimum(x + move, 1.0)
    x_new = x
    for _ in range(80):
        lam = math.sqrt(lo * hi)
        cand = np.where(free, np.clip(x * np.sqrt(ratio / lam), lo_x, hi_x), x)
        if prob.volume(prob.physical(cand)) > prob.volume_fraction:
            lo = lam
        else:
            hi = lam
        x_new = cand
        if hi / lo < 1.0 + 1e-4:
            break
    return x_new
