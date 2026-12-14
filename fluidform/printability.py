"""
3D printing feasibility analysis for FluidForm scenes.

Usage
-----
    from fluidform.scene_renderer import Scene, BuildVolume
    from fluidform.printability import PrintabilityAnalyser

    bv = BuildVolume(
        center=[0, 0, 0], size=[200, 200, 200],
        build_direction=[0, 1, 0],
        self_supporting_angle_deg=45.0,
        layer_height=0.2,
    )
    scene = Scene(..., build_volume=bv)
    scene.sync_objects_to_gpu()

    analyser = PrintabilityAnalyser(scene)
    report = analyser.analyse()
    report.print_summary()

    # Find the orientation with the least support material:
    best_dir, best_report = analyser.optimise_orientation(n_candidates=200)
    best_report.print_summary()

    # Visualise overhangs in the live viewport:
    scene.show_overhang = True

    # Get support pillar objects to add to the scene:
    pillars = analyser.support_pillars()
    scene.objects.extend(pillars)
    scene.sync_objects_to_gpu()

    # Flag walls / gaps thinner than the printer can make (issue #208):
    from fluidform.printability import FeatureSizeChecker
    fr = FeatureSizeChecker(scene, min_feature_size=0.4).check()
    fr.print_summary()
"""

import contextlib
import dataclasses
import math
import types
from typing import List, Optional, Tuple

import numpy as np

from ._deprecation import renamed_method


# ─────────────────────────────────────────────────────────────────────────────
# PrintabilityReport
# ─────────────────────────────────────────────────────────────────────────────

@dataclasses.dataclass
class PrintabilityReport:
    """
    Results of a printability analysis for a specific build direction.

    Attributes
    ----------
    n_surface_voxels : int
        Number of grid voxels identified as surface voxels (|d| < 2·cell).
    n_overhang_voxels : int
        Surface voxels whose outward normal makes an angle > threshold from
        vertical — i.e. faces that need support material. Faces resting
        on the build plate aren't counted.
    overhang_fraction : float
        ``n_overhang / n_surface``.  0.0 = fully printable, 1.0 = entirely
        unsupported overhangs.
    max_overhang_angle_deg : float
        Worst-case angle *beyond* the self-supporting threshold (degrees).
        0 when no overhangs exist.
    build_height : float
        The part's extent along the build direction (scene units).
    build_footprint_area : float
        Area of the part's bounding box across the build direction
        (scene units²).
    self_supporting_angle_deg : float
        Threshold used for this analysis (copied from ``BuildVolume``).
    build_direction : tuple of 3 floats
        The unit vector used as the build direction for this report.
    """

    n_surface_voxels: int = 0
    n_overhang_voxels: int = 0
    overhang_fraction: float = 0.0
    max_overhang_angle_deg: float = 0.0
    build_height: float = 0.0
    build_footprint_area: float = 0.0
    self_supporting_angle_deg: float = 45.0
    build_direction: tuple = (0.0, 1.0, 0.0)

    @property
    def is_printable(self) -> bool:
        """True when no surface voxels exceed the self-supporting threshold."""
        return self.n_overhang_voxels == 0

    @property
    def printability_score(self) -> float:
        """1.0 = fully printable without supports, 0.0 = entirely unsupported."""
        return 1.0 - self.overhang_fraction

    def print_summary(self):
        bar = "─" * 62
        bd  = tuple(f"{v:.2f}" for v in self.build_direction)
        status = ("✓ PRINTABLE — no supports needed"
                  if self.is_printable
                  else f"✗ {self.overhang_fraction*100:.1f}% of surface needs support")
        print(f"\n{bar}")
        print(f"  Printability Report  [build dir {bd}]")
        print(bar)
        print(f"  Self-supporting angle  : {self.self_supporting_angle_deg:.1f}°")
        print(f"  Surface voxels sampled : {self.n_surface_voxels}")
        print(f"  Overhang voxels        : {self.n_overhang_voxels}")
        print(f"  Overhang fraction      : {self.overhang_fraction * 100:.1f}%")
        print(f"  Max overhang beyond ϑ  : {self.max_overhang_angle_deg:.1f}°")
        print(f"  Printability score     : {self.printability_score:.3f}  (1.0 = ideal)")
        print(f"  Build height           : {self.build_height:.1f} units")
        print(f"  Status                 : {status}")
        print(bar + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# PrintabilityAnalyser
# ─────────────────────────────────────────────────────────────────────────────

class PrintabilityAnalyser:
    """
    SDF-grid-based printability analyser for FluidForm scenes.

    The analyser voxelises the scene SDF at a configurable grid resolution,
    locates surface voxels via sign-change detection, computes their outward
    normals via central differences, and classifies them as self-supporting
    or overhang relative to a build direction.

    Parameters
    ----------
    scene : Scene
        Fully initialised FluidForm scene (``sync_objects_to_gpu()`` must
        have been called before ``analyse()``).
    build_volume : BuildVolume, optional
        Overrides the scene's build volume.  Required when the scene has no
        attached ``BuildVolume``.
    resolution : int
        Cells along each axis of the build volume (default 64, at least 4).
        Higher values improve accuracy at the cost of longer sampling time
        and more memory (both scale as N³).

    Notes
    -----
    The scene is sampled as the renderer shows it, so pending grid edits
    (``offset``, ``shell``, ``fillet``, booleans) are analysed too.
    """

    def __init__(self, scene, build_volume=None, resolution: int = 64):
        if isinstance(resolution, bool) or int(resolution) != resolution or int(resolution) < 4:
            raise ValueError(f"resolution must be an integer >= 4, got {resolution!r}")
        self._res = int(resolution)
        self._scene = scene
        self._bv    = build_volume or scene.build_volume

        if self._bv is None:
            raise ValueError(
                "PrintabilityAnalyser requires a BuildVolume either via the "
                "`build_volume` argument or attached to the scene."
            )

        # Grids, on NumPy.
        self._sdf   = np.zeros((self._res,) * 3, np.float32)
        self._state = np.zeros((self._res,) * 3, np.int32)    # 0=bulk 1=ok 2=overhang
        self._angle = np.zeros((self._res,) * 3, np.float32)  # overhang angle beyond θ

        # Grid geometry (Python-side numpy)
        c  = [float(self._bv.center_val[i]) for i in range(3)]
        b  = [float(self._bv.bounds_val[i]) for i in range(3)]
        self._gmin = np.array([c[i] - b[i] for i in range(3)], dtype=np.float32)
        self._gmax = np.array([c[i] + b[i] for i in range(3)], dtype=np.float32)
        self._cell = (self._gmax - self._gmin) / self._res


        cell_diag = float(np.linalg.norm(self._cell))
        self._eps_sq = np.float32((cell_diag * 1.5) ** 2)

        self._build_dir_np = np.array(
            [float(self._bv.build_direction[i]) for i in range(3)],
            dtype=np.float32,
        )
        self._threshold = float(self._bv.self_supporting_angle)
        self._analysed  = False
        self._geom = None   # _sampled_geometry() of the current self._sdf

    # ── Classification ────────────────────────────────────────────────────────

    def _classify(self, build_dir, threshold):
        """
        Classify each surface voxel as self-supporting (state=1) or
        overhang (state=2) based on the outward surface normal.
        """
        f32 = np.float32
        geom = self._sampled_geometry()
        near = geom.near
        dot = geom.unit @ np.asarray(build_dir, f32)
        sin_t = f32(math.sin(threshold))
        over = near & (dot < -sin_t)
        state = np.zeros(near.shape, np.int32)
        state[near] = 1
        state[over] = 2
        # Overhang: excess angle in radians, how far the normal sits inside the
        # unsupported cone around -build_dir (0 at the limit, pi/2 - threshold
        # for a flat ceiling).
        excess = (f32(math.pi * 0.5 - threshold)
                  - np.arccos(np.clip(-dot, f32(-1.0), f32(1.0))).astype(f32))
        self._state = state
        self._angle = np.where(over, excess, f32(0.0)).astype(f32)

    def _sample_sdf(self, scene, bd):
        """The scene's SDF at the grid's cell centres, into ``self._sdf``: the
        field as rendered, which is the objects' union unless grid edits are
        pending (then the edited grid)."""
        from . import scene_sampling
        n = (self._res,) * 3
        d = scene_sampling.sample_grid(scene, self._gmin + 0.5 * self._cell, self._cell, n, rendered=True)
        self._sdf = np.asarray(d, np.float32)
        self._geom = None

    def _sampled_geometry(self):
        """What the analysis needs from the sampled SDF that doesn't depend on
        the build direction, worked out once per sampling (so
        ``optimise_orientation`` pays for it once, not per candidate):

        * ``near``: surface voxels (within 1.5 cell diagonals of the surface,
          with a usable gradient);
        * ``unit``: each voxel's unit outward normal, from central
          differences (indices clamped at the grid's faces);
        * ``surface_pts``: each surface voxel's centre moved back along its
          normal by its distance, onto the surface (``np.gradient`` normals);
        * ``solid_c``: the centres of the solid voxels (of the surface
          voxels when nothing samples inside).
        """
        if self._geom is not None:
            return self._geom
        f32 = np.float32
        sdf = self._sdf
        pad = np.pad(sdf, 1, mode="edge")
        g = np.stack([pad[2:, 1:-1, 1:-1] - pad[:-2, 1:-1, 1:-1],
                      pad[1:-1, 2:, 1:-1] - pad[1:-1, :-2, 1:-1],
                      pad[1:-1, 1:-1, 2:] - pad[1:-1, 1:-1, :-2]], -1)
        n_len = np.linalg.norm(g, axis=-1)
        near = (sdf * sdf < self._eps_sq) & (n_len > 1e-6)
        unit = g / np.where(n_len > 1e-6, n_len, f32(1.0))[..., None]
        surface_pts = solid_c = None
        if near.any():
            # Scene SDFs are often conservative (they underestimate distance
            # away from the surface), so the part's extent comes from its
            # solid voxels (to within a cell), not the projected points.
            solid = np.argwhere(sdf < 0.0)
            if len(solid) == 0:
                solid = np.argwhere(near)
            solid_c = self._gmin + (solid + 0.5) * self._cell
            gs = np.stack(np.gradient(sdf, *self._cell.tolist()), -1)[near]
            gs /= np.linalg.norm(gs, axis=-1, keepdims=True) + 1e-12
            centre = self._gmin + (np.argwhere(near) + 0.5) * self._cell
            surface_pts = centre - sdf[near][:, None] * gs
        self._geom = types.SimpleNamespace(near=near, unit=unit,
                                           surface_pts=surface_pts, solid_c=solid_c)
        return self._geom

    def _direction(self, build_direction):
        """``build_direction`` (normalised), or the build volume's."""
        if build_direction is not None:
            bd = np.array(build_direction, dtype=np.float32)
            bd /= max(float(np.linalg.norm(bd)), 1e-9)
            return bd
        return np.array([float(self._bv.build_direction[i]) for i in range(3)], dtype=np.float32)

    # ── Python API ────────────────────────────────────────────────────────────

    # A downward face rests on the bed (so isn't an overhang) when it's on
    # the build plate: within a layer height of it, or within _BED_TOL_CELLS
    # of a cell (along the build axis) whatever its angle, or within
    # _BED_FLAT_TOL_CELLS if it's within _BED_FLAT_DEG of facing straight
    # down. The cell tolerances cover the sampling: bottom edges' sampled
    # normals come out diagonal (central differences straddle the edge),
    # and whole flat undersides land up to half a cell off.
    _BED_TOL_CELLS = 0.25
    _BED_FLAT_DEG = 3.0
    _BED_FLAT_TOL_CELLS = 0.5

    def analyse(self, build_direction=None, printed_only: bool = False,
                drop_to_bed: bool = False) -> PrintabilityReport:
        """
        Voxelise the scene SDF and classify surface normals.

        A downward face on the build plate (the build volume's lowest face
        along the build direction, ``BuildVolume.plate_height``) is the
        first layer and isn't counted as an overhang. A part raised off the
        plate has its underside counted, as the viewport overlay shows it.

        Parameters
        ----------
        build_direction : array-like of 3 floats, optional
            Override the build direction for this call without modifying the
            ``BuildVolume``.  Defaults to ``build_volume.build_direction``,
            read now (as is its self-supporting angle), so later changes to
            the build volume apply to the next call.
        printed_only : bool
            Analyse only the printed objects (``printed`` attribute true,
            the default), via ``Scene.printed_only()``, so unprinted parts
            like fluids don't count.
        drop_to_bed : bool
            Take the plate to be at the part's lowest point instead, as a
            slicer drops a part onto the bed. ``optimise_orientation`` uses
            this: its candidate directions are hypothetical re-orientations
            of the part, which wouldn't sit on the volume's plate.

        Returns
        -------
        PrintabilityReport
        """
        bd = self._direction(build_direction)
        self._threshold = float(self._bv.self_supporting_angle)

        scene = self._scene
        with scene.printed_only() if printed_only else contextlib.nullcontext():
            self._sample_sdf(scene, bd)
        return self._report(bd, drop_to_bed)

    def _report(self, bd, drop_to_bed: bool) -> PrintabilityReport:
        """``analyse`` on the SDF already sampled, for build direction ``bd``
        (normalised)."""
        # Classify surface normals
        self._classify(bd, float(self._threshold))

        state_np = self._state
        angle_np = self._angle

        surface = state_np >= 1
        n_surface = int(np.sum(surface))
        if n_surface == 0:
            self._analysed = True
            return PrintabilityReport(
                self_supporting_angle_deg=math.degrees(self._threshold),
                build_direction=tuple(float(x) for x in bd))

        geom = self._sampled_geometry()
        cell_along = float(np.abs(self._cell @ bd))
        solid_c = geom.solid_c
        solid_h = solid_c @ bd

        # Each surface voxel's height at the surface, to find faces on the bed.
        heights = geom.surface_pts @ bd

        if drop_to_bed:
            # The part's lowest point: its lowest projected surface point,
            # kept within the cell below its lowest solid voxel centre (a
            # conservative SDF projects short, so too low).
            lowest = float(solid_h.min())
            h_low = min(max(float(heights.min()), lowest - cell_along), lowest)
        else:
            h_low = float(self._bv.plate_height(bd))
        layer = float(getattr(self._bv, "layer_height", 0.0))

        # Overhangs resting on the bed.
        flat_excess = math.radians(90.0) - self._threshold - math.radians(self._BED_FLAT_DEG)
        above_bed = heights - h_low
        on_bed = (state_np[surface] == 2) & (
            (above_bed <= max(self._BED_TOL_CELLS * cell_along, layer))
            | ((angle_np[surface] >= flat_excess)
               & (above_bed <= max(self._BED_FLAT_TOL_CELLS * cell_along, layer))))
        overhang = (state_np[surface] == 2) & ~on_bed

        n_overhang = int(np.sum(overhang))
        overhang_fraction = n_overhang / max(n_surface, 1)
        max_angle_deg = (math.degrees(float(np.max(angle_np[surface][overhang])))
                         if n_overhang > 0 else 0.0)

        # The part's extent along the build direction, and the area of its
        # bounding box across it (solid voxel centres, plus a cell).
        build_height = float(solid_h.max() - solid_h.min()) + cell_along
        helper = np.array([1.0, 0.0, 0.0] if abs(bd[0]) < 0.9 else [0.0, 1.0, 0.0], dtype=np.float32)
        u = np.cross(bd, helper); u /= np.linalg.norm(u)
        v = np.cross(bd, u)
        pu, pv = solid_c @ u, solid_c @ v
        footprint = float((np.ptp(pu) + float(np.abs(self._cell @ u)))
                          * (np.ptp(pv) + float(np.abs(self._cell @ v))))

        self._analysed = True
        return PrintabilityReport(
            n_surface_voxels=n_surface,
            n_overhang_voxels=n_overhang,
            overhang_fraction=overhang_fraction,
            max_overhang_angle_deg=max_angle_deg,
            build_height=build_height,
            build_footprint_area=footprint,
            self_supporting_angle_deg=math.degrees(self._threshold),
            build_direction=tuple(float(x) for x in bd),
        )

    optimize_orientation = renamed_method("optimize_orientation", "optimise_orientation")

    def optimise_orientation(
        self,
        n_candidates: int = 200,
        seed: int = 0,
    ) -> Tuple[np.ndarray, PrintabilityReport]:
        """
        Search over candidate build directions to minimise support material.

        Uses a Fibonacci lattice to cover the unit sphere uniformly, then
        evaluates each direction with ``analyse()``.

        Parameters
        ----------
        n_candidates : int
            Number of build directions to test (default 200 ≈ full SO(3)
            coverage; increase for higher precision).
        seed : int
            Unused (reserved for future stochastic refinement).

        Returns
        -------
        (best_direction, best_report) : (ndarray shape (3,), PrintabilityReport)
        """
        golden = (1.0 + math.sqrt(5.0)) / 2.0
        directions = []
        for i in range(n_candidates):
            theta = 2.0 * math.pi * i / golden
            phi   = math.acos(1.0 - 2.0 * (i + 0.5) / n_candidates)
            directions.append(np.array([
                math.sin(phi) * math.cos(theta),
                math.cos(phi),
                math.sin(phi) * math.sin(theta),
            ], dtype=np.float32))

        best_score  = 2.0
        best_dir    = self._build_dir_np.copy()
        best_report: Optional[PrintabilityReport] = None

        # The sampled SDF doesn't depend on the build direction: sample once
        # and classify it for each candidate (as analyse(build_direction=bd,
        # drop_to_bed=True) would, without resampling).
        self._threshold = float(self._bv.self_supporting_angle)
        self._sample_sdf(self._scene, best_dir)

        print(f"  [PrintabilityAnalyser] Evaluating {n_candidates} build directions…")
        for idx, d in enumerate(directions):
            bd = self._direction(d)
            report = self._report(bd, drop_to_bed=True)
            if report.overhang_fraction < best_score:
                best_score  = report.overhang_fraction
                best_dir    = bd.copy()
                best_report = report
            if (idx + 1) % 50 == 0 or idx == 0:
                print(f"    [{idx+1:3d}/{n_candidates}]  best overhang: "
                      f"{best_score*100:.1f}%  "
                      f"dir=({best_dir[0]:.2f}, {best_dir[1]:.2f}, {best_dir[2]:.2f})")

        if best_report is None:
            best_dir = self._direction(best_dir)
            best_report = self._report(best_dir, drop_to_bed=True)

        print(f"  [PrintabilityAnalyser] Optimum: "
              f"{best_report.overhang_fraction*100:.1f}% overhang  "
              f"dir=({best_dir[0]:.2f}, {best_dir[1]:.2f}, {best_dir[2]:.2f})\n")
        return best_dir, best_report

    def support_pillars(self, pillar_radius: float = None) -> List:
        """
        Generate Cylinder objects representing minimal vertical support pillars
        under identified overhang regions.

        Each pillar spans from the build-plate floor to the overhang voxel
        directly above it.  Pillar positions are de-duplicated so no two
        pillars are closer than ``2 × pillar_radius``.

        Parameters
        ----------
        pillar_radius : float, optional
            Pillar radius in scene units.  Defaults to 1.5 × cell diagonal.

        Returns
        -------
        list of Cylinder
            Ready to append to ``scene.objects``.  Rendered in semi-transparent
            orange to distinguish supports from the main geometry.

        Notes
        -----
        ``analyse()`` must be called at least once before calling this method.
        """
        from .primitives import Cylinder

        if not self._analysed:
            self.analyse()

        state_np = self._state
        if not np.any(state_np == 2):
            return []

        if pillar_radius is None:
            pillar_radius = float(np.linalg.norm(self._cell)) * 1.5

        bd   = self._build_dir_np / np.linalg.norm(self._build_dir_np)
        bmin = self._gmin
        cell = self._cell

        # World positions of overhang voxel centres
        ijk       = np.argwhere(state_np == 2).astype(np.float32)
        positions = bmin + (ijk + 0.5) * cell   # shape (N, 3)

        if len(positions) == 0:
            return []

        # Deduplicate: skip any pillar too close to an already-selected one
        min_sep_sq = (2.0 * pillar_radius) ** 2
        selected: List[np.ndarray] = []
        for pos in positions:
            if not any(float(np.dot(pos - s, pos - s)) < min_sep_sq
                       for s in selected):
                selected.append(pos)

        # Build-plate floor = grid min projected along build dir
        floor_h = float(np.dot(bmin, bd))

        pillars = []
        for pos in selected:
            h_dist = float(np.dot(pos, bd)) - floor_h
            if h_dist < pillar_radius * 2:
                continue
            # Pillar midpoint — halfway between floor and overhang
            floor_pt = pos - bd * h_dist
            mid_pt   = floor_pt + bd * (h_dist * 0.5)

            # Rotate +Y axis to build direction for pillar orientation
            y_axis  = np.array([0.0, 1.0, 0.0])
            cross   = np.cross(y_axis, bd)
            c_len   = np.linalg.norm(cross)
            if c_len < 1e-6:
                quat = ([0.0, 0.0, 0.0, 1.0] if np.dot(y_axis, bd) > 0
                        else [1.0, 0.0, 0.0, 0.0])
            else:
                axis  = cross / c_len
                ang   = math.acos(float(np.clip(np.dot(y_axis, bd), -1.0, 1.0)))
                h     = ang / 2.0
                quat  = [axis[0]*math.sin(h), axis[1]*math.sin(h),
                         axis[2]*math.sin(h), math.cos(h)]

            cyl = Cylinder(
                radius=pillar_radius,
                height=h_dist,
                center=tuple(float(x) for x in mid_pt),
                orientation=tuple(float(x) for x in quat),
                color=(1.0, 0.55, 0.1),
                alpha=0.55,
                roughness=0.7,
            )
            pillars.append(cyl)

        return pillars


# ─────────────────────────────────────────────────────────────────────────────
# Minimum feature size check (issue #208)
# ─────────────────────────────────────────────────────────────────────────────

@dataclasses.dataclass
class FeatureRegion:
    """One connected group of flagged voxels."""
    kind: str                 # "thin_solid" (wall too thin) or "thin_gap" (void too narrow)
    n_voxels: int
    center: tuple             # world-space centroid
    bbox_min: tuple           # world-space bounding box of the region
    bbox_max: tuple
    approx_size: float        # estimated thickness of the region's thickest point


@dataclasses.dataclass
class FeatureSizeReport:
    """
    Result of :meth:`FeatureSizeChecker.check`.

    ``thin_solid`` / ``thin_gap`` are (N, N, N) bool masks over the voxel
    grid whose origin is ``gmin`` and voxel size ``cell`` (world units).
    ``regions`` lists connected flagged groups, largest first.
    """
    min_feature_size: float
    resolution: int
    cell: tuple
    gmin: tuple
    n_solid_voxels: int = 0
    n_thin_solid_voxels: int = 0
    n_thin_gap_voxels: int = 0
    resolution_ok: bool = True
    recommended_resolution: int = 0
    regions: list = dataclasses.field(default_factory=list)
    thin_solid: Optional[np.ndarray] = None
    thin_gap: Optional[np.ndarray] = None

    @property
    def is_ok(self) -> bool:
        """True when no wall or gap is below the minimum feature size."""
        return self.n_thin_solid_voxels == 0 and self.n_thin_gap_voxels == 0

    @property
    def thin_solid_fraction(self) -> float:
        """Share of the part's solid voxels that sit in a too-thin wall."""
        return self.n_thin_solid_voxels / max(self.n_solid_voxels, 1)

    def regions_of(self, kind: str) -> list:
        return [r for r in self.regions if r.kind == kind]

    def to_csv(self, path: str):
        """Write the flagged voxel centres as ``x,y,z,kind`` (0 = thin wall, 1 = thin gap)."""
        rows = []
        for kind, mask in ((0, self.thin_solid), (1, self.thin_gap)):
            if mask is None:
                continue
            idx = np.argwhere(mask)
            c = np.asarray(self.gmin) + (idx + 0.5) * np.asarray(self.cell)
            rows.append(np.hstack([c, np.full((len(c), 1), kind)]))
        data = np.vstack(rows) if rows else np.zeros((0, 4))
        np.savetxt(path, data, delimiter=",", header="x,y,z,kind", comments="",
                   fmt=["%.6f", "%.6f", "%.6f", "%d"])

    def print_summary(self):
        bar = "─" * 62
        print(f"\n{bar}")
        print(f"  Minimum feature size check  [min {self.min_feature_size:g}]")
        print(bar)
        print(f"  Voxel grid             : {self.resolution}³, cell "
              f"{max(self.cell):.4g}")
        if not self.resolution_ok:
            print(f"  ! Resolution too coarse for this size — features near the "
                  f"minimum can be missed. Use resolution >= {self.recommended_resolution}.")
        print(f"  Thin wall voxels       : {self.n_thin_solid_voxels} "
              f"({self.thin_solid_fraction * 100:.2f}% of solid)")
        print(f"  Narrow gap voxels      : {self.n_thin_gap_voxels}")
        for r in self.regions[:10]:
            print(f"    {r.kind:<10} {r.n_voxels:>7} voxels  ~{r.approx_size:.3g} thick  "
                  f"at ({r.center[0]:.2f}, {r.center[1]:.2f}, {r.center[2]:.2f})")
        if len(self.regions) > 10:
            print(f"    … and {len(self.regions) - 10} more regions")
        print(f"  Status                 : "
              f"{'✓ all features at or above the minimum' if self.is_ok else '✗ features below the minimum found'}")
        print(bar + "\n")


def _thin_mask(mask: np.ndarray, cell: np.ndarray, min_size: float,
               corner_tolerance: float):
    """Voxels of ``mask`` that belong to a part thinner than ``min_size``.

    A morphological opening with a ball of diameter ``min_size`` (via exact
    Euclidean distance transforms, honouring anisotropic voxels): whatever
    the ball cannot cover is too thin. The covering ball is grown by
    ``corner_tolerance`` × radius so convex edges and corners of thick parts
    (which an opening always rounds off) are not flagged. Returns
    ``(thin, edt)`` where ``edt`` is the distance of each voxel centre to the
    nearest voxel outside ``mask``.
    """
    from ._edt import distance_transform_edt

    r = 0.5 * min_size
    reach = r * (1.0 + corner_tolerance) + 0.5 * float(cell.min())
    # Continue the grid outward past its border (replicating the edge
    # voxels) by more than the reach: a part clipped by the grid has no free
    # face there, and the margin of void round the part (narrower than the
    # minimum, with the default padding) isn't a gap.
    pad = tuple((int(math.ceil(reach / c)) + 2,) * 2 for c in cell)
    m = np.pad(mask, pad, mode="edge")
    # Through the edt package when installed: float32 distances, within
    # about 1e-7 of scipy's (fluidform/_edt.py).
    edt = distance_transform_edt(m, sampling=cell)
    core = edt >= r - 1e-6
    if core.any():
        covered = distance_transform_edt(~core, sampling=cell) <= reach
    else:
        covered = np.zeros_like(m)
    sl = tuple(slice(p[0], -p[0]) for p in pad)
    return (m & ~covered)[sl], edt[sl]


class FeatureSizeChecker:
    """
    Flag features below a minimum printable size (issue #208).

    Voxelises the scene (``SceneVoxelizer``) and reports

    * **thin walls** — solid thinner than ``min_feature_size``
      (lattice struts, skins, fins, knife edges);
    * **narrow gaps** — void narrower than ``min_feature_size``
      (clearances, coolant channels, lattice pores, tight wedges).

    Parameters
    ----------
    scene : Scene
        Scene with its objects added (as for ``SceneVoxelizer``).
    min_feature_size : float
        Smallest wall / gap the printer can make, in scene units (e.g. the
        nozzle diameter).
    resolution : int, optional
        Voxels per axis. Default: the smallest that gives about three voxels
        across ``min_feature_size`` (at least 64, at most ``max_resolution``).
    max_resolution : int
        Cap for the automatic resolution (default 256).
    padding : float
        Fractional padding around the scene bounds (as ``SceneVoxelizer``).
    corner_tolerance : float
        How far, as a fraction of the minimum radius, convex edges and
        corners of thick parts are forgiven (default 0.75).
    min_region_voxels : int
        Ignore flagged groups smaller than this many voxels (default 1).

    Notes
    -----
    Accuracy is about one voxel: a wall within one voxel of the minimum can
    land either side. A feature much thinner than a voxel can fall between
    the voxel centres and is not seen at all, hence ``resolution_ok`` /
    ``recommended_resolution`` on the report.
    """

    def __init__(self, scene, min_feature_size: float, resolution: int = None,
                 max_resolution: int = 256, padding: float = 0.05,
                 corner_tolerance: float = 0.75, min_region_voxels: int = 1):
        if not min_feature_size > 0:
            raise ValueError("min_feature_size must be positive")
        self._scene = scene
        self.min_feature_size = float(min_feature_size)
        self.resolution = resolution
        self.max_resolution = int(max_resolution)
        self.padding = padding
        self.corner_tolerance = float(corner_tolerance)
        self.min_region_voxels = int(min_region_voxels)

    def _auto_resolution(self, extent: np.ndarray) -> int:
        need = int(math.ceil(3.0 * float(extent.max()) / self.min_feature_size))
        return max(64, min(need, self.max_resolution))

    def check(self) -> FeatureSizeReport:
        from .voxelizer import SceneVoxelizer

        vox = SceneVoxelizer(self._scene, resolution=self.resolution or 64,
                             padding=self.padding)
        if self.resolution is None:
            self.resolution = self._auto_resolution(
                np.subtract(*vox._compute_bounds()[::-1]))
            vox = SceneVoxelizer(self._scene, resolution=self.resolution,
                                 padding=self.padding)
        vox.voxelise()
        return self.check_grid(vox.solid, vox.gmin, vox.cell)

    def check_grid(self, solid: np.ndarray, gmin, cell) -> FeatureSizeReport:
        """Run the check on an existing boolean voxel grid (no scene needed)."""
        from scipy import ndimage as ndi

        solid = np.asarray(solid, dtype=bool)
        cell = np.broadcast_to(np.asarray(cell, dtype=np.float64), (3,)).copy()
        gmin = np.asarray(gmin, dtype=np.float64)
        n = solid.shape[0]

        thin_solid, edt_s = _thin_mask(solid, cell, self.min_feature_size,
                                       self.corner_tolerance)
        thin_gap, edt_v = _thin_mask(~solid, cell, self.min_feature_size,
                                     self.corner_tolerance)

        recommended = int(math.ceil(3.0 * float((cell * n).max()) / self.min_feature_size))
        report = FeatureSizeReport(
            min_feature_size=self.min_feature_size, resolution=n,
            cell=tuple(float(c) for c in cell), gmin=tuple(float(g) for g in gmin),
            n_solid_voxels=int(solid.sum()),
            resolution_ok=bool(self.min_feature_size >= 2.0 * float(cell.max())),
            recommended_resolution=recommended)

        regions = []
        for kind, mask, edt in (("thin_solid", thin_solid, edt_s),
                                ("thin_gap", thin_gap, edt_v)):
            labels, count = ndi.label(mask, structure=np.ones((3, 3, 3)))
            if count == 0:
                continue
            sizes = np.bincount(labels.ravel())[1:]
            keep = np.flatnonzero(sizes >= self.min_region_voxels) + 1
            if len(keep) == 0:
                continue
            kept = np.zeros(count + 1, dtype=bool)
            kept[keep] = True
            mask = kept[labels]
            if kind == "thin_solid":
                report.thin_solid = mask
                report.n_thin_solid_voxels = int(mask.sum())
            else:
                report.thin_gap = mask
                report.n_thin_gap_voxels = int(mask.sum())
            # Each region is measured inside its own bounding box, not by a
            # scan of the whole grid per region (a lattice has thousands).
            boxes = ndi.find_objects(labels)
            for lab in keep:
                box = boxes[lab - 1]
                inside = labels[box] == lab
                idx = np.argwhere(inside) + [s.start for s in box]
                lo, hi = idx.min(0), idx.max(0)
                size = float(max(2.0 * edt[box][inside].max() - float(cell.min()), 0.0))
                regions.append(FeatureRegion(
                    kind=kind, n_voxels=len(idx),
                    center=tuple(float(v) for v in gmin + (idx.mean(0) + 0.5) * cell),
                    bbox_min=tuple(float(v) for v in gmin + lo * cell),
                    bbox_max=tuple(float(v) for v in gmin + (hi + 1) * cell),
                    approx_size=size))
        regions.sort(key=lambda r: -r.n_voxels)
        report.regions = regions
        if report.thin_solid is None:
            report.thin_solid = np.zeros(solid.shape, dtype=bool)
        if report.thin_gap is None:
            report.thin_gap = np.zeros(solid.shape, dtype=bool)
        return report
