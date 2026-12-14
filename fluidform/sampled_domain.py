"""One sampling of a scene, shared by the things that read it.

Exporting a part to STL, then 3MF, then STEP samples the scene's distance
field three times on the same grid. A :class:`SampledDomain` fixes that grid
once and keeps what is sampled on it, so the second and third reader get the
arrays the first one made::

    domain = SampledDomain(scene, resolution=256)
    MarchingCubes.export_sdf_to_stl(scene, "part.stl", domain=domain)
    MarchingCubes.export_3mf(scene, "part.3mf", domain=domain)       # no new samples
    scene.export_step("part.step", domain=domain)                    # none here either

**The grid.** Sample ``(i, j, k)`` is at ``origin + (i, j, k) * step``: samples
are at the grid's vertices and the cells are cubes of side ``step`` (mm). The
box is the one the exporters use (the scene's geometry plus 5%, clipped to the
build volume; the baked grid's box while grid edits are pending).

**What it keeps.** Each request for samples (the whole grid, or one block of a
grid too large to mesh in one piece) is kept by what was asked for, so the same
request is answered from memory and a different one is sampled. Memory follows
what the readers ask for: 4 bytes a sample, 64 MB for a whole 256^3 grid.

**It is a snapshot.** A domain belongs to the scene as it was when the domain
was made. Reading it after the scene changed (an object moved, added, switched
off, a grid edit) raises ``ValueError``: make a new one.
"""
from __future__ import annotations

import contextlib

import numpy as np

from . import scene_sampling


class SampledDomain:
    """The export grid of ``scene`` and the samples taken on it.

    Parameters
    ----------
    scene : Scene
    resolution : int
        Samples along the geometry's longest axis (default 128).
    voxel : float, optional
        Sample spacing in mm, instead of ``resolution``.
    printed_only : bool
        Leave out objects with ``printed = False`` (see ``Scene.printed_only``).

    Attributes
    ----------
    origin : numpy.ndarray
        World position of sample ``(0, 0, 0)``.
    step : float
        Sample spacing in mm, the same along each axis.
    shape : tuple
        Samples along X, Y and Z.
    samples_taken, samples_reused : int
        How many samples were evaluated, and how many were answered from memory.
    """

    def __init__(self, scene, resolution: int = 128, voxel: float | None = None, printed_only: bool = False):
        from .marching_cubes import _sampling_grid
        self.scene = scene
        self.resolution = int(resolution)
        self.voxel = None if voxel is None else float(voxel)
        self.printed_only = bool(printed_only)
        with self._visible():
            origin, step, shape = _sampling_grid(scene, self.resolution, self.voxel)
            self._stamp = self._scene_stamp()
        self._origin32, self._step32 = origin, step      # as the exporters pass them on
        self.origin = np.asarray(origin, np.float64)
        self.step = float(step[0])
        self.shape = tuple(int(n) for n in shape)
        self._kept: dict = {}
        self.samples_taken = 0
        self.samples_reused = 0

    # -- the grid ------------------------------------------------------------------

    @property
    def lattice(self):
        """``(origin, step, shape)`` as the meshing functions take them."""
        return self._origin32, self._step32, self.shape

    @property
    def bounds(self):
        """``(lo, hi)``: the first and last sample positions."""
        return self.origin.copy(), self.origin + (np.array(self.shape) - 1) * self.step

    def points(self) -> np.ndarray:
        """World positions of every sample, ``shape + (3,)``. 24 bytes a sample."""
        ijk = np.stack(np.meshgrid(*(np.arange(n) for n in self.shape), indexing="ij"), -1)
        return self.origin + ijk * self.step

    @property
    def nbytes(self) -> int:
        """Bytes held by the kept samples."""
        return int(sum(a.nbytes for v in self._kept.values() for a in (v if isinstance(v, tuple) else (v,))))

    def clear(self) -> None:
        """Drop the kept samples (the grid stays)."""
        self._kept.clear()

    # -- samples -------------------------------------------------------------------

    @property
    def sdf(self) -> np.ndarray:
        """The scene's signed distance at every sample, as exported (grid edits
        included): a read-only float32 array of ``shape``."""
        return self.sample(rendered=True)

    def sample(self, origin=None, step=None, shape=None, *, only=None, rendered=False, with_ids=False):
        """``scene_sampling.sample_grid`` on this domain's scene, kept: the same
        request again returns the same (read-only) array. With no ``origin``,
        ``step`` and ``shape``, the whole grid."""
        if origin is None:
            origin, step, shape = self.lattice
        with self._visible():
            self._check()
            only, rendered = self._normalised(only, rendered)
            shape = tuple(int(n) for n in shape)
            key = (np.asarray(origin, np.float64).tobytes(), np.asarray(step, np.float64).tobytes(), shape,
                   only, rendered, bool(with_ids))
            got = self._kept.get(key)
            count = int(np.prod(shape))
            if got is not None:
                self.samples_reused += count
                return got
            got = scene_sampling.sample_grid(self.scene, origin, step, shape, only=None if only is None else set(only),
                                             rendered=rendered, with_ids=with_ids)
            for a in (got if isinstance(got, tuple) else (got,)):
                a.flags.writeable = False
            self._kept[key] = got
            self.samples_taken += count
            return got

    def value(self, points) -> np.ndarray:
        """The exported field at world ``points`` (N, 3), trilinear in the whole
        grid's samples (a point outside the grid takes the nearest cell's)."""
        from .marching_cubes import _trilinear
        return _trilinear(self.sdf, self.origin, self.step)(np.asarray(points, np.float64).reshape(-1, 3))

    def matches(self, scene) -> bool:
        """Whether ``scene`` is the one this domain was sampled from, unchanged."""
        if scene is not self.scene:
            return False
        with self._visible():
            return self._scene_stamp() == self._stamp

    # -- internals -----------------------------------------------------------------

    def _visible(self):
        return self.scene.printed_only() if self.printed_only else contextlib.nullcontext()

    def _scene_stamp(self):
        """What the samples depend on: each visible object's tree (structure and
        parameter values) and the baked grid's edits."""
        scene = self.scene
        trees, idx = scene_sampling._trees(scene)
        edits = bool(scene.has_grid_edits)
        return (tuple(idx), tuple(trees), edits, scene.grid_store.version if edits else None,
                bool(int(scene.use_sdf_cache)))

    def _check(self):
        if self._scene_stamp() != self._stamp:
            raise ValueError("the scene changed since this SampledDomain was made (an object moved, was added or "
                             "switched off, or the grid was edited): its samples are of the old scene. "
                             "Make a new SampledDomain.")

    def _normalised(self, only, rendered):
        """Requests that give the same samples share one key: every visible
        object is the same as no selection, and ``rendered`` only differs from
        the objects' union while grid edits are pending."""
        if only is not None:
            only = frozenset(int(i) for i in only)
            if only == frozenset(self._stamp[0]):
                only = None
        return only, bool(rendered and self._stamp[2])

    def __repr__(self):
        nx, ny, nz = self.shape
        return (f"SampledDomain({nx} x {ny} x {nz} samples, step {self.step:.4g} mm, "
                f"{self.nbytes / 2**20:.0f} MB kept)")
