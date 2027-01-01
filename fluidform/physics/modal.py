"""Natural frequencies of a supported part on the voxel grid of :mod:`.fea`.

``natural_frequencies`` finds the lowest modes of K phi = omega^2 M phi: K the
voxel stiffness of ``fea.solve`` (never assembled), M the part's own mass
lumped at the voxel corners plus every ``RemoteMass`` of the load case,
carried through its distributing coupling (the mass moves as the weighted
mean of its fastener nodes and adds no stiffness, as in the static solve).
It is LOBPCG, preconditioned by the static solver's multigrid V-cycle and
started from the part's sag under its own inertia along x, y and z.

    from fluidform.physics import LoadCase, FixedSupport, RemoteMass, natural_frequencies

    loads = LoadCase().add(FixedSupport(wall), RemoteMass(holes, 2.5, cg)).rasterise(grid)
    modes = natural_frequencies(grid, loads, material)
    modes.frequency            # the first mode, Hz

Units: mm, N, MPa, with mass in tonnes inside (kg and g/cm³ at the interface),
so frequencies are in Hz. A point mass has no rotary inertia of its own. The
accuracy is the static solver's: trilinear bricks are too stiff in bending in
walls under four voxels thick, so the frequency reads high there.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .fea import _Multigrid, _System, _unsupported, _QUIET
from .loads import RasterisedLoads, VoxelGrid, _ALL_CORNERS
from .materials import MechanicalMaterial

log = logging.getLogger(__name__)

__all__ = ["natural_frequencies", "ModalResult"]


@dataclass
class ModalResult:
    """The lowest modes of a part.

    frequencies : (n,) Hz, ascending.
    shapes      : (n, nx+1, ny+1, nz+1, 3) mode shapes, each with unit modal
                  mass (phi^T M phi = 1, in tonnes and mm).
    residuals   : (n,) |K phi - lambda M phi| / (lambda |M phi|) of each mode.
    """
    grid: VoxelGrid
    frequencies: np.ndarray
    shapes: np.ndarray
    residuals: np.ndarray
    iterations: int
    converged: bool
    seconds: float
    _Ke: Optional[np.ndarray] = None          # the unit element matrix times E
    _voxel_mass: Optional[np.ndarray] = None  # tonnes per voxel at mass multiplier 1

    @property
    def frequency(self) -> float:
        """The first natural frequency, Hz."""
        return float(self.frequencies[0])

    def sensitivity(self, mode: int = 0):
        """(d f / d stiffness, d f / d mass) per voxel, (nx, ny, nz) each, in
        Hz: how mode ``mode``'s frequency changes with each voxel's stiffness
        and mass multipliers (as passed to ``natural_frequencies``). For a
        mode that is not repeated: d lambda = phi^T (dK - lambda dM) phi."""
        g = self.grid
        nx, ny, nz = g.shape
        phi = self.shapes[mode]
        f = float(self.frequencies[mode])
        lam = (2.0 * math.pi * f) ** 2
        ue = np.stack([phi[i:i + nx, j:j + ny, k:k + nz] for i, j, k in _ALL_CORNERS], axis=-2).reshape(nx, ny, nz, 24)
        with np.errstate(**_QUIET):
            dk = np.einsum("...i,ij,...j->...", ue, self._Ke, ue) * g.fill
        dm = -lam * self._voxel_mass / 8.0 * (ue * ue).sum(-1)
        to_hz = 1.0 / (8.0 * math.pi ** 2 * f) if f > 0 else 0.0
        return dk * to_hz, dm * to_hz

    def summary(self) -> str:
        return ("modes: " + ", ".join(f"{f:.4g}" for f in self.frequencies) + f" Hz; {self.iterations} iterations, "
                f"{'converged' if self.converged else 'NOT converged'} ({self.seconds:.1f} s)")

    __str__ = summary


def natural_frequencies(grid: VoxelGrid, loads: RasterisedLoads, material: MechanicalMaterial,
                        stiffness: Optional[np.ndarray] = None, mass: Optional[np.ndarray] = None,
                        n: int = 1, tol: float = 1e-4, max_iter: int = 200) -> ModalResult:
    """The ``n`` lowest natural frequencies of the part on ``grid``, held by
    the supports of ``loads`` and carrying its remote masses.

    stiffness : (nx, ny, nz) multiplier of E per voxel, as ``solve``'s (a
                topology design's penalised density); default 1 on the solid.
    mass      : (nx, ny, nz) multiplier of each voxel's mass (a topology
                design's density); default 1 on the solid. A voxel's mass is
                its volume times ``grid.density`` (else the material's) times
                its fill fraction times this.
    tol       : each mode's relative residual to stop at; the frequency's own
                error is about the square of it.
    """
    with np.errstate(**_QUIET):
        out = _modes(grid, loads, material, stiffness, mass, int(n), tol, max_iter)
        if not out.converged:        # a block that breaks down (two equal first modes can do it): once more, wider
            wider = _modes(grid, loads, material, stiffness, mass, int(n), tol, max_iter, extra=2)
            if wider.converged or wider.frequency < out.frequency:
                out = wider
        return out


def _modes(grid, loads, material, stiffness, mass, n, tol, max_iter, extra=0):
    from scipy.sparse.linalg import LinearOperator, lobpcg
    t0 = time.perf_counter()
    solid = grid.solid.astype(np.float64)
    stiffness = solid if stiffness is None else np.asarray(stiffness, np.float64)
    mass = solid if mass is None else np.asarray(mass, np.float64)
    if not loads.fixed.any():
        raise ValueError("no supports: a free part's first modes are its rigid motions, at 0 Hz")
    stiffness = stiffness * grid.fill
    loose, _ = _unsupported(grid.solid & (stiffness > 0), loads.fixed)
    if loose.any():
        log.warning(f"[FluidForm] modal: {int(loose.sum())} solid voxels not joined to a support are left out")
        stiffness = np.where(loose, 0.0, stiffness)
    nu, E = float(material.poisson_ratio), float(material.youngs_modulus)
    sysm = _System(grid, loads, nu, stiffness)
    free = np.flatnonzero(sysm.free)
    density = np.full(grid.shape, float(material.density)) if grid.density is None else grid.density
    voxel_mass = np.where(grid.solid, density, 0.0) * 1e-9 * grid.voxel_volume * grid.fill    # tonnes
    m_el = (voxel_mass * mass)[sysm.active] / 8.0
    md = np.bincount(sysm.dofs.ravel(), np.repeat(m_el, 24), minlength=sysm.ndof)
    md = np.maximum(md, 1e-12 * md.max() if md.max() > 0 else 1e-30)[free]       # a massless node would make M singular
    # each coupling as a dense (3, 3 n) block over its own dofs, zero at the held ones
    couplings = []
    for c in loads.remote:
        dofs = (3 * c.nodes[:, None] + np.arange(3)).ravel()
        Gc = c.G.transpose(1, 0, 2).reshape(3, -1) * sysm.free[dofs]
        slot = np.searchsorted(free, dofs)
        keep = sysm.free[dofs]
        couplings.append((slot[keep], Gc[:, keep], c.mass))
    # K is the E = 1 operator and M is divided by s: K1 phi = mu (M / s) phi, lambda = mu E / s
    s = float(md.max()) or 1.0

    def expand(v):
        out = np.zeros(sysm.ndof)
        out[free] = v
        return out

    def K(X):
        X = X.reshape(len(free), -1)
        return np.stack([sysm.apply(expand(x))[free] for x in X.T], axis=1)

    def M(X):
        X = X.reshape(len(free), -1)
        out = md[:, None] * X
        for slot, Gc, m in couplings:
            out[slot] += m * (Gc.T @ (Gc @ X[slot]))
        return out / s

    mg = _Multigrid(sysm, grid, nu)

    def P(X):
        X = X.reshape(len(free), -1)
        return np.stack([mg(expand(x))[free] for x in X.T], axis=1)

    N = len(free)
    k = min(max(n + 2, 3) + extra, N)
    # start from the sag under the part's own inertia along each axis (one
    # V-cycle of K^-1 M e), which is close to the first bending modes
    X = np.zeros((N, k))
    comp = free % 3
    rng = np.random.default_rng(0)
    for j in range(k):
        e = (comp == j).astype(float) if j < 3 else rng.standard_normal(N)
        X[:, j] = P(M(e[:, None]))[:, 0]
    op = lambda f: LinearOperator((N, N), matvec=f, matmat=f, dtype=np.float64)    # noqa: E731
    if N <= 3 * k + 2:           # too small for LOBPCG: dense
        import scipy.linalg as sla
        I = np.eye(N)
        mu, V = sla.eigh(K(I), M(I))
        mu, V, its, hist = mu[:k], V[:, :k], 0, None
    else:
        import warnings
        # its tolerance is on |K x - mu M x| for x of unit modal mass: make ours
        # relative, by the softest of the starting vectors
        KX, MX = K(X), M(X)
        mm = np.einsum("ij,ij->j", X, MX)
        absolute = 0.3 * tol * float(np.min(np.einsum("ij,ij->j", X, KX) / mm * np.linalg.norm(MX, axis=0) / np.sqrt(mm)))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)        # it reports its own stopping; we measure the residuals
            mu, V, _, hist = lobpcg(op(K), X, B=op(M), M=op(P), tol=absolute, maxiter=max_iter, largest=False,
                                    retLambdaHistory=True, retResidualNormsHistory=True)
        its = len(hist) - 1
    order = np.argsort(mu)[:n]
    mu, V = mu[order], V[:, order]
    MV = M(V)
    V = V / np.sqrt(np.einsum("ij,ij->j", V, MV) * s)             # unit modal mass in tonnes
    R = K(V) - M(V) * mu
    res = np.linalg.norm(R, axis=0) / np.maximum(np.abs(mu) * np.linalg.norm(M(V), axis=0), 1e-300)
    lam = np.maximum(mu, 0.0) * E / s
    shapes = np.zeros((n, sysm.ndof))
    shapes[:, free] = V.T
    converged = bool((res <= tol).all())
    if not converged:
        log.warning(f"[FluidForm] modal: residual {float(res.max()):.1e} after {its} iterations (wanted {tol:.0e})")
    return ModalResult(grid, np.sqrt(lam) / (2.0 * math.pi), shapes.reshape((n,) + grid.node_shape + (3,)), res, its,
                       converged, time.perf_counter() - t0, sysm.Ke * E, voxel_mass)
