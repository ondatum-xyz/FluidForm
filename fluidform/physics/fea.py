"""Linear-elastic finite elements on a voxel grid (structural optimisation, S2).

Every solid voxel is an 8-node hexahedral (trilinear brick) element. The grid
is regular, so all elements share one stiffness matrix, scaled per element by
a stiffness multiplier (1 for a solid part; a relative density for a graded
lattice or a topology-optimisation design). The global stiffness matrix is
never assembled: each conjugate-gradient iteration gathers the elements'
displacements, multiplies them by the one element matrix in a single batched
product and scatters the forces back.

    from fluidform.physics import PLA, LoadCase, FixedSupport, Force, VoxelGrid, solve

    grid = VoxelGrid.from_voxelizer(vox)
    loads = LoadCase().add(FixedSupport(wall), Force(hook, (0, -200, 0))).rasterise(grid)
    result = solve(grid, loads, PLA)
    result.max_von_mises, result.safety_factor, result.max_displacement

Units: mm, N, MPa (displacements in mm). Accuracy: trilinear bricks are stiff
in bending when a wall is only a few voxels thick (shear locking), so give
thin walls four or more voxels across, or check convergence with resolution
(``Tests/test_issue114_s2_fea.py`` measures it against closed-form cases).
The solver runs on the CPU (NumPy and SciPy): about a second per hundred
thousand elements per hundred iterations.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from .loads import RasterisedLoads, VoxelGrid, _ALL_CORNERS
from .materials import MechanicalMaterial

log = logging.getLogger(__name__)

__all__ = ["solve", "analyse", "voxelise", "FEAResult", "hex_stiffness", "elasticity_matrix", "von_mises",
           "streamwise_solve", "get_solver"]

_CORNERS = np.array(_ALL_CORNERS, dtype=np.int64)          # (8, 3): node offsets of a voxel's corners
_GAUSS = (-1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0))


def elasticity_matrix(E: float, nu: float) -> np.ndarray:
    """The isotropic 6x6 elasticity matrix, Voigt order (xx, yy, zz, yz, xz, xy)
    with engineering shear strains."""
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = E / (2.0 * (1.0 + nu))
    D = np.zeros((6, 6))
    D[:3, :3] = lam
    D[np.arange(3), np.arange(3)] += 2.0 * mu
    D[np.arange(3, 6), np.arange(3, 6)] = mu
    return D


def _strain_matrix(cell, xi, eta, zeta) -> np.ndarray:
    """B (6x24) of a brick of size ``cell`` at local coordinates (xi, eta, zeta) in [-1, 1]."""
    s = 2.0 * _CORNERS - 1.0                                  # corner signs
    loc = np.array([xi, eta, zeta])
    f = 1.0 + s * loc                                         # (8, 3)
    dN = np.empty((8, 3))
    dN[:, 0] = s[:, 0] * f[:, 1] * f[:, 2] / 8.0 * (2.0 / cell[0])
    dN[:, 1] = s[:, 1] * f[:, 0] * f[:, 2] / 8.0 * (2.0 / cell[1])
    dN[:, 2] = s[:, 2] * f[:, 0] * f[:, 1] / 8.0 * (2.0 / cell[2])
    B = np.zeros((6, 24))
    for n in range(8):
        x, y, z = dN[n]
        c = 3 * n
        B[0, c], B[1, c + 1], B[2, c + 2] = x, y, z
        B[3, c + 1], B[3, c + 2] = z, y
        B[4, c], B[4, c + 2] = z, x
        B[5, c], B[5, c + 1] = y, x
    return B


def hex_stiffness(cell, nu: float, E: float = 1.0) -> np.ndarray:
    """The 24x24 stiffness matrix of a brick of size ``cell`` (2x2x2 Gauss
    points; dof 3 n + c is component c of corner n, corners in
    ``loads._ALL_CORNERS`` order)."""
    cell = np.broadcast_to(np.asarray(cell, float), (3,))
    D = elasticity_matrix(E, nu)
    detJ = float(np.prod(cell)) / 8.0
    K = np.zeros((24, 24))
    for xi in _GAUSS:
        for eta in _GAUSS:
            for zeta in _GAUSS:
                B = _strain_matrix(cell, xi, eta, zeta)
                with np.errstate(**_QUIET):
                    K += B.T @ D @ B * detJ
    return K


def von_mises(s: np.ndarray) -> np.ndarray:
    """Von Mises stress of (..., 6) Voigt stresses."""
    xx, yy, zz, yz, xz, xy = (s[..., i] for i in range(6))
    return np.sqrt(0.5 * ((xx - yy) ** 2 + (yy - zz) ** 2 + (zz - xx) ** 2) + 3.0 * (yz ** 2 + xz ** 2 + xy ** 2))


@dataclass
class FEAResult:
    """A linear-elastic solve on ``grid``.

    displacement : (nx+1, ny+1, nz+1, 3) nodal displacements, mm.
    stress       : (nx, ny, nz, 6) stress at each element's centre, MPa (Voigt
                   order xx, yy, zz, yz, xz, xy); zero outside the part.
    von_mises    : (nx, ny, nz) von Mises stress, MPa; NaN outside the part.
    energy       : (nx, ny, nz) strain energy per element, N mm (mJ).
    compliance   : f . u, N mm: twice the strain energy; lower is stiffer.
    yield_strength : (nx, ny, nz) each voxel's yield stress, MPa, when the parts
                   differ (from ``analyse``); None: ``material``'s throughout.
    unsupported  : how many solid voxels were left out of the solve because no
                   face-to-face path joins them to a support (see ``solve``).
    """
    grid: VoxelGrid
    material: MechanicalMaterial
    displacement: np.ndarray
    stress: np.ndarray
    von_mises: np.ndarray
    energy: np.ndarray
    compliance: float
    iterations: int
    residual: float
    converged: bool
    seconds: float
    owner: Optional[np.ndarray] = None    # from ``analyse``: which part owns each voxel (-1 none)
    parts: Optional[list] = None          # from ``analyse``: the parts, in owner order
    yield_strength: Optional[np.ndarray] = None
    unsupported: int = 0

    @property
    def max_von_mises(self) -> float:
        return float(np.nanmax(self.von_mises)) if np.isfinite(self.von_mises).any() else 0.0

    def percentile_von_mises(self, q: float = 99.0) -> float:
        """A percentile of the element stresses: a peak that ignores the few
        elements at voxel steps and point loads, where a voxel model's stress
        is singular."""
        v = self.von_mises[np.isfinite(self.von_mises)]
        return float(np.percentile(v, q)) if v.size else 0.0

    @property
    def max_displacement(self) -> float:
        return float(np.linalg.norm(self.displacement, axis=-1).max())

    def safety(self) -> np.ndarray:
        """(nx, ny, nz) each voxel's own yield strength over its von Mises
        stress: inf where unstressed, NaN outside the part."""
        ys = self.material.yield_strength if self.yield_strength is None else self.yield_strength
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.asarray(ys, float) / self.von_mises

    @property
    def safety_factor(self) -> float:
        """The lowest safety factor of any voxel: its own material's yield
        strength over its von Mises stress (inf with no stress). One material:
        yield over the peak stress."""
        s = self.safety()
        s = s[~np.isnan(s)]
        return float(s.min()) if s.size else math.inf

    def percentile_safety(self, q: float = 1.0) -> float:
        """A low percentile of the voxels' safety factors: like
        ``percentile_von_mises``, it ignores the few voxels at sharp steps and
        point loads (with one material, yield over the 99th-percentile stress
        for q = 1)."""
        s = self.safety()
        s = s[~np.isnan(s)]
        return float(np.percentile(s, q)) if s.size else math.inf

    def summary(self) -> str:
        return (f"{self.material.name}: peak von Mises {self.max_von_mises:.3g} MPa "
                f"(99th percentile {self.percentile_von_mises():.3g}), safety factor {self.safety_factor:.3g}, "
                f"max displacement {self.max_displacement:.3g} mm, compliance {self.compliance:.4g} N mm; "
                f"{self.iterations} iterations, {'converged' if self.converged else 'NOT converged'} "
                f"({self.seconds:.1f} s)"
                + (f"; {self.unsupported} voxels not joined to a support were left out" if self.unsupported else ""))

    def print_summary(self):
        print(self.summary())

    __str__ = summary

    def displacement_at(self, points) -> np.ndarray:
        """Trilinear displacement at world points (M, 3)."""
        g = self.grid
        p = (np.asarray(points, float) - g.origin) / g.cell
        n = np.array(g.node_shape) - 1
        i0 = np.clip(np.floor(p).astype(int), 0, n - 1)
        t = np.clip(p - i0, 0.0, 1.0)
        out = np.zeros((len(p), 3))
        for di, dj, dk in _ALL_CORNERS:
            w = ((t[:, 0] if di else 1 - t[:, 0]) * (t[:, 1] if dj else 1 - t[:, 1])
                 * (t[:, 2] if dk else 1 - t[:, 2]))
            out += w[:, None] * self.displacement[i0[:, 0] + di, i0[:, 1] + dj, i0[:, 2] + dk]
        return out


def _voxel_nodes(voxels: np.ndarray) -> np.ndarray:
    """(nx+1, ny+1, nz+1) mask of the nodes of the voxels in the mask ``voxels``."""
    out = np.zeros(tuple(s + 1 for s in voxels.shape), bool)
    for i, j, k in _CORNERS:
        out[i:i + voxels.shape[0], j:j + voxels.shape[1], k:k + voxels.shape[2]] |= voxels
    return out


def _wall_voxels(active: np.ndarray) -> float:
    """The typical wall thickness of the solid, in voxels: twice the 90th
    percentile of the solid voxels' depth below the surface (voxel centres,
    so a wall one voxel thick reads 1)."""
    from scipy import ndimage
    depth = ndimage.distance_transform_edt(np.pad(active, 1))[1:-1, 1:-1, 1:-1][active]
    return float(2.0 * np.percentile(depth, 90) - 1.0) if depth.size else 0.0


def _unsupported(active: np.ndarray, fixed: np.ndarray):
    """(mask of the active voxels that no face-to-face path of active voxels
    joins to a voxel with a fixed node, how many pieces they form). Voxels
    that only share an edge or a corner are a hinge, not a joint."""
    from scipy import ndimage
    held_node = np.asarray(fixed, bool).reshape(tuple(s + 1 for s in active.shape) + (-1,)).any(-1)
    touch = np.zeros(active.shape, bool)
    for i, j, k in _CORNERS:
        touch |= held_node[i:i + active.shape[0], j:j + active.shape[1], k:k + active.shape[2]]
    lab, n = ndimage.label(active)
    held = np.zeros(n + 1, bool)
    held[np.unique(lab[touch & active])] = True
    held[0] = True
    return ~held[lab], int((~held).sum())


class _System:
    """The element connectivity of a grid's active voxels and the matrix-free
    operator over the free degrees of freedom."""

    def __init__(self, grid: VoxelGrid, loads: RasterisedLoads, nu: float, stiffness: np.ndarray,
                 Kel: Optional[np.ndarray] = None):
        self.grid = grid
        nx, ny, nz = grid.shape
        NY, NZ = ny + 1, nz + 1
        active = grid.solid & (stiffness > 0)
        self.active = active
        e = np.argwhere(active)                                       # (Ne, 3)
        if len(e) == 0:
            raise ValueError("no solid voxels to analyse")
        nodes = e[:, None, :] + _CORNERS[None]                        # (Ne, 8, 3)
        nid = (nodes[..., 0] * NY + nodes[..., 1]) * NZ + nodes[..., 2]
        self.dofs = (3 * nid[..., None] + np.arange(3)).reshape(len(e), 24)
        self.ndof = 3 * int(np.prod(grid.node_shape))
        self.scale = stiffness[active].astype(np.float64)
        self.Ke = hex_stiffness(grid.cell, nu)
        # per-element matrices (Ne, 24, 24), for a multigrid coarse level; else the
        # one shared matrix times each element's stiffness
        self.Kel = Kel
        used = np.zeros(self.ndof, bool)
        used[self.dofs.ravel()] = True
        fixed = loads.fixed.reshape(-1).astype(bool)
        self.free = used & ~fixed
        self.f = np.where(self.free, loads.force.reshape(-1), 0.0)
        el_diag = (self.scale[:, None] * np.diag(self.Ke)[None]) if Kel is None else \
            np.diagonal(Kel, axis1=1, axis2=2)
        diag = np.bincount(self.dofs.ravel(), el_diag.ravel(), minlength=self.ndof)
        self.inv_diag = np.where(self.free & (diag > 0), 1.0 / np.where(diag > 0, diag, 1.0), 0.0)

    def apply(self, u: np.ndarray) -> np.ndarray:
        """K u over the free dofs (u is zero on the fixed ones)."""
        ue = u[self.dofs]                                             # (Ne, 24)
        if self.Kel is None:
            fe = (ue @ self.Ke) * self.scale[:, None]
        else:
            fe = np.einsum("ei,eij->ej", ue, self.Kel, optimize=True)
        out = np.bincount(self.dofs.ravel(), fe.ravel(), minlength=self.ndof)
        out[~self.free] = 0.0
        return out


# -- multigrid preconditioner -------------------------------------------------------------

def _prolong(c: np.ndarray, fine_nodes, axes=(0, 1, 2)) -> np.ndarray:
    """Trilinear interpolation of coarse nodal values (Nc..., 3) onto the fine
    nodes (2 Nc - 1 along each coarsened axis in ``axes``, cropped to ``fine_nodes``)."""
    out = c
    for ax in axes:
        n = out.shape[ax]
        shape = list(out.shape)
        shape[ax] = 2 * n - 1
        f = np.zeros(shape)
        sl = [slice(None)] * 4
        sl[ax] = slice(0, None, 2)
        f[tuple(sl)] = out
        a, b, m = [slice(None)] * 4, [slice(None)] * 4, [slice(None)] * 4
        a[ax], b[ax], m[ax] = slice(0, -1), slice(1, None), slice(1, None, 2)
        f[tuple(m)] = 0.5 * (out[tuple(a)] + out[tuple(b)])
        out = f
    return out[:fine_nodes[0], :fine_nodes[1], :fine_nodes[2]]


def _restrict(f: np.ndarray, coarse_nodes, axes=(0, 1, 2)) -> np.ndarray:
    """The transpose of ``_prolong``: fine nodal values onto the coarse nodes."""
    out = f
    for ax in axes:
        nc = coarse_nodes[ax]
        need = 2 * nc - 1
        if out.shape[ax] < need:   # the fine grid was padded to an even voxel count
            pad = [(0, 0)] * 4
            pad[ax] = (0, need - out.shape[ax])
            out = np.pad(out, pad)
        sl = [slice(None)] * 4
        sl[ax] = slice(0, need, 2)
        c = out[tuple(sl)].copy()
        odd = [slice(None)] * 4
        odd[ax] = slice(1, need, 2)
        o = 0.5 * out[tuple(odd)]
        lo, hi = [slice(None)] * 4, [slice(None)] * 4
        lo[ax], hi[ax] = slice(0, nc - 1), slice(1, nc)
        c[tuple(lo)] += o
        c[tuple(hi)] += o
        out = c
    return out


def _child_prolongation(pos, fac) -> np.ndarray:
    """(24, 24): the corner displacements of the fine element at offset ``pos``
    inside a coarse cell (``fac`` fine voxels per axis), trilinear in the coarse
    cell's corner displacements."""
    P = np.zeros((8, 8))
    for a, fc in enumerate(_CORNERS):
        xi = [(pos[d] + fc[d]) / fac[d] for d in range(3)]
        for b, cc in enumerate(_CORNERS):
            P[a, b] = np.prod([xi[d] if cc[d] else 1.0 - xi[d] for d in range(3)])
    return np.kron(P, np.eye(3))


class _Level:
    """One grid of the hierarchy: its operator, its free dofs and their Jacobi diagonal."""

    def __init__(self, solid, Kel, cell, fixed_nodes, nu):
        self.shape = solid.shape
        self.node_shape = tuple(n + 1 for n in solid.shape)
        grid = VoxelGrid(solid, (0.0, 0.0, 0.0), cell)
        loads = RasterisedLoads(np.zeros(self.node_shape + (3,)), fixed_nodes, [])
        self.sys = _System(grid, loads, nu, solid.astype(np.float64), Kel=Kel)
        self.cell = np.asarray(cell, float)

    def coarsen(self, nu):
        """The next level: 2x2x2 voxels merged (an axis two voxels or fewer
        thick is left as it is). Each coarse element's matrix is the Galerkin
        product P^T K P summed over its children: every fine element lies in one
        coarse cell, so the trilinear prolongation acts element by element and the
        coarse operator stays matrix-free. Unlike averaging the stiffness, this
        keeps a thin solid member next to void as stiff on the coarse grid as it
        is on the fine one, so the V-cycle still works on topology-optimisation
        and graded-lattice designs."""
        axes = tuple(ax for ax in range(3) if self.shape[ax] > 2)
        fac = [2 if ax in axes else 1 for ax in range(3)]
        cs = tuple((n + f - 1) // f for n, f in zip(self.shape, fac))
        s = self.sys
        e = np.argwhere(s.active)                                     # fine elements, in the system's order
        ce, pos = e // fac, e % fac
        cid = np.ravel_multi_index(ce.T, cs)
        active_c = np.zeros(int(np.prod(cs)), bool)
        active_c[cid] = True
        slot = np.cumsum(active_c) - 1                                 # coarse element index of each cell
        Kc = np.zeros((int(active_c.sum()), 24, 24))
        for p in np.ndindex(*fac):
            sel = np.all(pos == p, axis=1)
            if not sel.any():
                continue
            P = _child_prolongation(p, fac)
            if s.Kel is None:
                contrib = s.scale[sel][:, None, None] * (P.T @ s.Ke @ P)[None]
            else:
                contrib = np.einsum("ia,eij,jb->eab", P, s.Kel[sel], P, optimize=True)
            Kc[slot[cid[sel]]] += contrib       # one child per position: the indices are unique
        # a coarse node is held if any fine node it interpolates to is held
        fx = s.free.reshape(self.node_shape + (3,))
        used = np.zeros(fx.size, bool)
        used[s.dofs.ravel()] = True
        held = ((~fx) & used.reshape(fx.shape)).astype(float)
        cn = tuple(c + 1 for c in cs)
        hc = _restrict(held, cn, axes) > 0
        lvl = _Level(active_c.reshape(cs), Kc, self.cell * np.array(fac, float), hc, nu)
        lvl.axes = axes      # the axes coarsened from the level above
        return lvl

    def smooth(self, u, b, steps, omega=0.5):
        # damped Jacobi: omega above about 0.5 lets the V-cycle amplify some
        # modes of high-contrast designs (solid next to near-void), and CG then
        # needs ten times the iterations
        for _ in range(steps):
            u = u + omega * self.sys.inv_diag * (b - self.sys.apply(u))
        return u


# Coarsest multigrid level. It is factorised directly (SuperLU), and topology
# optimisation rebuilds the hierarchy, so refactorises it, on every iteration:
# that factorisation used to be about half of a topology run.
#
# Elements below which a level is solved directly instead of coarsened further.
_MG_COARSEST = 6000
# A part whose levels are still 3D (every axis more than two voxels thick) keeps
# coarsening down to this many elements: the direct solve's cost grows quickly
# with size. Each extra level roughly doubles the CG iterations, though, so a
# coarse level already this small is cheaper to factorise than to coarsen
# again (at 500 the structural-optimisation bridge, coarse level 1200
# elements, ran slower). A plate (an axis two voxels or fewer) stops at
# _MG_COARSEST: coarser, nearly 2D levels make its CG take many more
# iterations (the thin-plate test went from 24 to 186).
_MG_COARSEST_3D = 2000
# How SuperLU factorises the coarse level. The stiffness matrix is symmetric
# positive definite, so: minimum-degree ordering on A^T + A (a symmetric
# ordering, against the default COLAMD's column-only one), and pivots taken on
# the diagonal (SymmetricMode, threshold 0) so the factor keeps the fill that
# ordering predicts. With partial pivoting the high-contrast designs of later
# topology iterations pivot off the diagonal and the fill doubles. Together
# about half the default's factorisation time, same solution to rounding.
_MG_COARSE_SPLU = dict(permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                       options=dict(SymmetricMode=True))


class _Multigrid:
    """A geometric multigrid V-cycle, used as the conjugate-gradient preconditioner."""

    def __init__(self, sysm: _System, grid: VoxelGrid, nu):
        self.levels = [_Level.__new__(_Level)]
        top = self.levels[0]
        top.sys, top.shape, top.node_shape, top.cell = sysm, grid.shape, grid.node_shape, grid.cell
        while self._coarsen_further(self.levels[-1]):
            self.levels.append(self.levels[-1].coarsen(nu))
        self._factor()

    @staticmethod
    def _coarsen_further(level) -> bool:
        if max(level.shape) <= 2:
            return False
        n = len(level.sys.scale)
        return n > _MG_COARSEST or (n > _MG_COARSEST_3D and min(level.shape) > 2)

    def _factor(self):
        import scipy.sparse as sp
        import scipy.sparse.linalg as spla
        s = self.levels[-1].sys
        rows = np.repeat(s.dofs, 24, axis=1).ravel()
        cols = np.tile(s.dofs, (1, 24)).ravel()
        vals = (s.scale[:, None, None] * s.Ke[None]).ravel() if s.Kel is None else s.Kel.ravel()
        K = sp.coo_matrix((vals, (rows, cols)), shape=(s.ndof, s.ndof)).tocsc()
        self.cfree = np.nonzero(s.free)[0]
        Kf = K[self.cfree][:, self.cfree].tocsc()
        self.lu = spla.splu(Kf, **_MG_COARSE_SPLU) if len(self.cfree) else None

    def _cycle(self, lvl, b):
        L = self.levels[lvl]
        if lvl == len(self.levels) - 1:
            u = np.zeros_like(b)
            if self.lu is not None:
                u[self.cfree] = self.lu.solve(b[self.cfree])
            return u
        u = L.smooth(np.zeros_like(b), b, 2)
        r = b - L.sys.apply(u)
        C = self.levels[lvl + 1]
        rc = _restrict(r.reshape(L.node_shape + (3,)), C.node_shape, C.axes).reshape(-1)
        rc[~C.sys.free] = 0.0
        ec = self._cycle(lvl + 1, rc)
        e = _prolong(ec.reshape(C.node_shape + (3,)), L.node_shape, C.axes).reshape(-1)
        e[~L.sys.free] = 0.0
        u = u + e
        return L.smooth(u, b, 2)

    def __call__(self, r):
        return self._cycle(0, r)


# Some BLAS builds raise spurious divide/overflow warnings from matmul on large
# arrays; the solver checks its result is finite instead.
_QUIET = dict(divide="ignore", over="ignore", invalid="ignore")


def solve(grid: VoxelGrid, loads: RasterisedLoads, material: MechanicalMaterial,
          stiffness: Optional[np.ndarray] = None, tol: float = 1e-6, max_iter: Optional[int] = None,
          x0: Optional[np.ndarray] = None, precondition: str = "multigrid",
          progress: Optional[Callable[[int, float], None]] = None) -> FEAResult:
    """Solve K u = f for the part on ``grid`` under ``loads`` (``LoadCase.rasterise``).

    material  : the part's ``MechanicalMaterial`` (E, nu, yield).
    stiffness : optional (nx, ny, nz) multiplier of E per voxel (default 1 on
                the solid; voxels at 0 are left out). Graded lattices and
                topology optimisation pass relative stiffness here. A grid
                with fill fractions (``voxelise(..., partial=True)``) scales
                each voxel's stiffness by its fraction as well; the stresses
                are those in the material, not averaged over the voxel.
    tol       : relative residual |f - K u| / |f| to stop at.
    max_iter  : default 20 x the grid's largest side, at least 1000.
    x0        : a starting displacement (nodal, as ``FEAResult.displacement``),
                e.g. the previous solve's when a design changes a little.
    precondition : "multigrid" (default: a geometric multigrid V-cycle, so the
                iterations hardly grow with resolution) or "jacobi".
    progress  : called as progress(iteration, relative residual) after each
                iteration (the Build tab's readout).

    A part that the supports don't hold (free to move or spin) has no
    solution: the solve then stops at ``max_iter`` with ``converged`` False.
    Pieces of the solid that no face-to-face path of voxels joins to a
    support are such parts, and are left out with a warning that counts them
    (``FEAResult.unsupported``). They appear when walls are thinner than a
    voxel (a fine lattice at a coarse resolution breaks into specks): raise
    the resolution until the count is zero before trusting the result.
    """
    with np.errstate(**_QUIET):
        result = _solve(grid, loads, material, stiffness, tol, max_iter, x0, precondition, progress)
    if not np.isfinite(result.displacement).all():
        raise FloatingPointError("the FEA solve produced non-finite displacements")
    return result


def _solve(grid, loads, material, stiffness, tol, max_iter, x0, precondition, progress=None):
    t0 = time.perf_counter()
    if stiffness is None:
        stiffness = grid.solid.astype(np.float64)
    stiffness = np.asarray(stiffness, dtype=np.float64)
    if stiffness.shape != grid.shape:
        raise ValueError(f"stiffness must have the grid's shape {grid.shape}, got {stiffness.shape}")
    material_scale = stiffness                       # the material's own stiffness ratio, for the stresses
    if grid.fraction is not None:
        stiffness = stiffness * grid.fraction
    unsupported = 0
    if not loads.fixed.any():
        log.warning("[FluidForm] no supports: the part is free to move and the solve can't converge")
    else:
        loose, pieces = _unsupported(grid.solid & (stiffness > 0), loads.fixed)
        unsupported = int(loose.sum())
        if unsupported:
            active = grid.solid & (stiffness > 0)
            total = int(active.sum())
            only_loose = _voxel_nodes(loose) & ~_voxel_nodes(active & ~loose)
            lost = float(np.abs(loads.force.reshape(grid.node_shape + (3,))[only_loose]).sum()) > 0.0
            log.warning(f"[FluidForm] FEA: {unsupported} of {total} solid voxels ({100.0 * unsupported / total:.0f}%), "
                        f"in {pieces} piece(s), are not joined face to face to a support and are left out"
                        f"{', with the load on them' if lost else ''}. Walls thinner than a voxel "
                        f"({float(np.max(grid.cell)):.3g} mm here) break up like this: raise the resolution.")
            stiffness = np.where(loose, 0.0, stiffness)
    sysm = _System(grid, loads, float(material.poisson_ratio), stiffness)
    E = float(material.youngs_modulus)
    f = sysm.f / E                                    # solve with E = 1, scale u after
    nf = float(np.linalg.norm(f))
    max_iter = max_iter or max(1000, 20 * max(grid.shape))
    # (E K1) u = f is K1 u = f / E: the same u, in mm, so a previous result starts it directly
    u = np.zeros(sysm.ndof) if x0 is None else np.where(sysm.free, np.asarray(x0, float).reshape(-1), 0.0)
    it, res, converged = 0, 0.0, nf == 0.0
    if not converged:
        # conjugate gradients on the free dofs, preconditioned by a multigrid
        # V-cycle (a direct solve when the grid is too small to coarsen), or the diagonal
        if precondition == "multigrid":   # on a grid too small to coarsen: one direct solve
            M = _Multigrid(sysm, grid, float(material.poisson_ratio))
        else:
            M = lambda v: sysm.inv_diag * v      # noqa: E731
        r = f - sysm.apply(u)
        z = M(r)
        p = z.copy()
        rz = float(r @ z)
        for it in range(1, max_iter + 1):
            Ap = sysm.apply(p)
            pAp = float(p @ Ap)
            if pAp <= 0.0:   # a mechanism: nothing holds part of it
                break
            a = rz / pAp
            u += a * p
            r -= a * Ap
            res = float(np.linalg.norm(r)) / nf
            if progress is not None:
                progress(it, res)
            if res < tol:
                converged = True
                break
            z = M(r)
            rz_new = float(r @ z)
            p = z + (rz_new / rz) * p
            rz = rz_new
    if not converged and nf > 0.0:
        thick = _wall_voxels(sysm.active)
        why = (f"walls are about {thick:.0f} voxel(s) thick at this resolution and the solver needs 4 or more: "
               f"raise the resolution" if thick < 4.0 else "is the part held by its supports?")
        log.warning(f"[FluidForm] FEA did not converge: residual {res:.2e} after {it} iterations ({why})")
    elif nf == 0.0 and unsupported:
        log.warning("[FluidForm] FEA: no load reaches the supported part, so nothing moves: the result is all zeros")
    disp = u.reshape(grid.node_shape + (3,))
    # stresses at element centres
    B0 = _strain_matrix(grid.cell, 0.0, 0.0, 0.0)
    D = elasticity_matrix(E, float(material.poisson_ratio))
    ue = u[sysm.dofs]
    strain = ue @ B0.T                                  # (Ne, 6)
    s_el = (strain @ D.T) * material_scale[sysm.active][:, None]
    stress = np.zeros(grid.shape + (6,))
    stress[sysm.active] = s_el
    vm = np.full(grid.shape, np.nan)
    vm[sysm.active] = von_mises(s_el)
    energy = np.zeros(grid.shape)
    energy[sysm.active] = 0.5 * np.einsum("ei,ij,ej->e", ue, sysm.Ke, ue) * sysm.scale * E
    compliance = float(sysm.f @ u)
    return FEAResult(grid, material, disp, stress, vm, energy, compliance, it, res, bool(converged),
                     time.perf_counter() - t0, unsupported=unsupported)


# -- other solvers ------------------------------------------------------------------------

def streamwise_solve(grid: VoxelGrid, loads: RasterisedLoads, material: MechanicalMaterial,
                     stiffness: Optional[np.ndarray] = None, tol: float = 1e-6,
                     x0: Optional[np.ndarray] = None) -> FEAResult:
    """``solve`` on the GPU, by Streamwise (an optional dependency): the same
    grid, loads, stiffness multipliers, fill fractions and warm start, and the
    same ``FEAResult`` back. Its cubes carry bending modes, so walls two or
    three voxels thick bend correctly where ``solve`` needs four or more; the
    voxels must be cubes.

    Raises:
        ImportError: Streamwise isn't installed (or is too old to take a grid).
    """
    try:
        import streamwise  # noqa: F401
        from streamwise.easy import stress_grid
    except ModuleNotFoundError as e:
        if e.name != "streamwise":
            raise
        raise ImportError('solver="streamwise" needs the Streamwise solver (the streamwise package), '
                          'which is not installed') from e
    except ImportError as e:
        raise ImportError('solver="streamwise" needs a newer Streamwise (one with streamwise.easy.stress_grid)') from e
    return stress_grid(grid, loads, material, stiffness, tol, x0=x0)


def get_solver(solver="cpu") -> Callable:
    """The linear solver a name stands for: "cpu" (``solve``), "streamwise"
    (``streamwise_solve``), or a callable with ``solve``'s signature
    ``f(grid, loads, material, stiffness=, tol=, x0=) -> FEAResult``, returned as it is."""
    if solver is None or solver == "cpu":
        return solve
    if solver == "streamwise":
        return streamwise_solve
    if callable(solver):
        return solver
    raise ValueError(f'solver must be "cpu", "streamwise" or a callable, got {solver!r}')


# -- from parts ---------------------------------------------------------------------------

#: with ``partial``, a voxel the part fills less than this share of is left out
LEAST_FILL = 0.02


def voxelise(parts, resolution: int = 96, cell: Optional[float] = None, padding: float = 0.0,
             partial: bool = False, fine: int = 4):
    """A ``VoxelGrid`` of ``parts`` (an object, a list of them, or a Scene) and an
    (nx, ny, nz) array of which part owns each voxel (-1 for none). A voxel is
    solid where its centre is inside a part. ``cell`` (mm) sets the voxel size;
    otherwise ``resolution`` voxels span the longest side of the parts' box.

    ``partial``: also measure the share of each voxel the parts fill
    (``grid.fraction``), from ``fine``^3 points in every voxel the surface may
    cross; a voxel is then solid where that share is ``LEAST_FILL`` or more,
    and the solvers scale its stiffness and weight by it."""
    from ..ir import analysis
    objs = list(getattr(parts, "objects", parts if isinstance(parts, (list, tuple)) else [parts]))
    objs = [o for o in objs if getattr(o, "enabled", True) and getattr(o, "printed", True)]
    if not objs:
        raise ValueError("nothing to voxelise")
    boxes = [analysis.bounds(o.to_ir()) for o in objs]
    if any(b is None for b in boxes):
        raise ValueError("every part needs finite bounds to be voxelised")
    lo = np.min([b[0] for b in boxes], axis=0) - padding
    hi = np.max([b[1] for b in boxes], axis=0) + padding
    ext = hi - lo
    h = float(cell) if cell else float(ext.max()) / resolution
    shape = tuple(int(max(1, math.ceil(e / h))) for e in ext)
    origin = 0.5 * (lo + hi) - 0.5 * np.array(shape) * h
    idx = np.stack(np.meshgrid(*[np.arange(n) for n in shape], indexing="ij"), axis=-1).reshape(-1, 3)
    pts = origin + (idx + 0.5) * h
    best = np.full(len(pts), np.inf)
    owner = np.full(len(pts), -1, np.int64)
    nearest = np.full(len(pts), np.inf)                 # the union's distance, and whose it is
    nearest_owner = np.zeros(len(pts), np.int64)
    for i, o in enumerate(objs):
        d = _distance(o, pts)
        take = (d < 0.0) & (d < best)
        best[take], owner[take] = d[take], i
        closer = d < nearest
        nearest[closer], nearest_owner[closer] = d[closer], i
    if not partial:
        owner = owner.reshape(shape)
        return VoxelGrid(owner >= 0, origin, h), owner, objs
    fraction = (nearest < 0.0).astype(np.float64)
    near = np.flatnonzero(np.abs(nearest) < h)          # the surface can cross a cube within sqrt(3)/2 h of its centre
    if len(near):
        t = (np.arange(fine) + 0.5) / fine - 0.5
        off = np.stack(np.meshgrid(t, t, t, indexing="ij"), axis=-1).reshape(-1, 3) * h
        sub = (pts[near][:, None, :] + off[None]).reshape(-1, 3)
        g = np.min([_distance(o, sub) for o in objs], axis=0).reshape(len(near), -1)
        fraction[near] = np.clip(0.5 - g / (h / fine), 0.0, 1.0).mean(axis=1)
    fraction[fraction < LEAST_FILL] = 0.0
    owner = np.where(fraction > 0.0, np.where(owner >= 0, owner, nearest_owner), -1).reshape(shape)
    return VoxelGrid(owner >= 0, origin, h, fraction=fraction.reshape(shape)), owner, objs


def _distance(obj, pts):
    """Signed distance of ``obj`` at ``pts``, float64: on the GPU when wgpu is there, else NumPy."""
    return np.asarray(obj.evaluate(pts, backend="auto"), np.float64)


def analyse(parts, case, material: Optional[MechanicalMaterial] = None, resolution: int = 96,
            cell: Optional[float] = None, partial: bool = False, **solve_kw) -> FEAResult:
    """Voxelise ``parts`` (an object, a list, or a Scene), apply ``case`` (a
    ``LoadCase``) and solve. Each part's stiffness comes from its
    ``mechanical`` material (else ``material``): the solve uses the first
    part's material (or ``material``) for Poisson's ratio, and the others'
    Young's moduli as stiffness ratios; each voxel's safety factor uses its own
    part's yield strength. ``partial``: voxels the surface crosses carry the
    share of them the parts fill (``voxelise``). ``solve_kw`` goes to ``solve``.
    The result's ``owner`` array says which part each voxel belongs to."""
    return prepare_analysis(parts, case, material, resolution, cell, partial).run(**solve_kw)


class PreparedAnalysis:
    """An analysis voxelised and loaded, not yet solved (``prepare_analysis``).
    ``run`` is NumPy and SciPy only, so it can go on a worker thread while the
    voxelising (which may use the GPU) stays on the caller's."""

    def __init__(self, grid, loads, ref, stiffness, owner, objs, yield_strength):
        self.grid, self.loads, self.material = grid, loads, ref
        self.stiffness, self.owner, self.parts = stiffness, owner, objs
        self.yield_strength = yield_strength

    def run(self, **solve_kw) -> FEAResult:
        result = solve(self.grid, self.loads, self.material, stiffness=self.stiffness, **solve_kw)
        result.owner = self.owner
        result.parts = self.parts
        result.yield_strength = self.yield_strength
        return result


def prepare_analysis(parts, case, material: Optional[MechanicalMaterial] = None, resolution: int = 96,
                     cell: Optional[float] = None, partial: bool = False) -> PreparedAnalysis:
    """``analyse`` up to the solve: voxelise ``parts`` and rasterise ``case``."""
    grid, owner, objs = voxelise(parts, resolution, cell, partial=partial)
    mats = [getattr(o, "mechanical", None) or material for o in objs]
    if any(m is None for m in mats):
        raise ValueError("give each part a mechanical material (obj.mechanical = PLA) or pass material=")
    ref = material or mats[0]
    stiffness = np.zeros(grid.shape)
    for i, m in enumerate(mats):
        stiffness[owner == i] = m.youngs_modulus / ref.youngs_modulus
    grid.assign_density(ref)
    for i, m in enumerate(mats):
        grid.density[owner == i] = m.density
    ys = None
    if any(m.yield_strength != ref.yield_strength for m in mats):
        ys = np.full(grid.shape, float(ref.yield_strength))
        for i, m in enumerate(mats):
            ys[owner == i] = m.yield_strength
    return PreparedAnalysis(grid, case.rasterise(grid), ref, stiffness, owner, objs, ys)
