"""
3D printing feasibility analysis for FluidForm scenes.

Usage
-----
    from fluidform.SceneRenderer import Scene, BuildVolume
    from fluidform.Printability import PrintabilityAnalyser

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
    best_dir, best_report = analyser.optimize_orientation(n_candidates=200)
    best_report.print_summary()

    # Visualise overhangs in the live viewport:
    scene.show_overhang = True

    # Get support pillar objects to add to the scene:
    pillars = analyser.support_pillars()
    scene.objects.extend(pillars)
    scene.sync_objects_to_gpu()
"""

import contextlib
import dataclasses
import math
from typing import List, Optional, Tuple

import numpy as np
import taichi as ti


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

@ti.data_oriented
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
        SDF sampling resolution (default 64).  Higher values improve
        accuracy at the cost of longer sampling time (scales as N³).
    """

    _RES = 64  # fixed compile-time field size

    def __init__(self, scene, build_volume=None, resolution: int = 64):
        self._scene = scene
        self._bv    = build_volume or scene.build_volume

        if self._bv is None:
            raise ValueError(
                "PrintabilityAnalyser requires a BuildVolume either via the "
                "`build_volume` argument or attached to the scene."
            )

        # Taichi fields (fixed resolution; crop/pad if user asks for != _RES)
        self._sdf   = ti.field(ti.f32, shape=(self._RES,) * 3)
        self._state = ti.field(ti.i32, shape=(self._RES,) * 3)  # 0=bulk 1=ok 2=overhang
        self._angle = ti.field(ti.f32, shape=(self._RES,) * 3)  # overhang angle beyond θ
        self._eps_sq = ti.field(ti.f32, shape=())

        # Grid geometry (Python-side numpy)
        c  = [float(self._bv.center_val[i]) for i in range(3)]
        b  = [float(self._bv.bounds_val[i]) for i in range(3)]
        self._gmin = np.array([c[i] - b[i] for i in range(3)], dtype=np.float32)
        self._gmax = np.array([c[i] + b[i] for i in range(3)], dtype=np.float32)
        self._cell = (self._gmax - self._gmin) / self._RES

        self._gmin_v  = ti.math.vec3(*self._gmin.tolist())
        self._cell_v  = ti.math.vec3(*self._cell.tolist())

        cell_diag = float(np.linalg.norm(self._cell))
        self._eps_sq[None] = (cell_diag * 1.5) ** 2

        self._build_dir_np = np.array(
            [float(self._bv.build_direction[i]) for i in range(3)],
            dtype=np.float32,
        )
        self._threshold = float(self._bv.self_supporting_angle)
        self._analysed  = False

    # ── Taichi kernels ────────────────────────────────────────────────────────

    @ti.kernel
    def _classify(self,
                  res:       ti.i32,
                  build_dir: ti.types.vector(3, ti.f32),
                  threshold: ti.f32):
        """
        Classify each surface voxel as self-supporting (state=1) or
        overhang (state=2) based on the outward surface normal.
        """
        for i, j, k in self._sdf:
            self._state[i, j, k] = 0
            self._angle[i, j, k] = 0.0

            d = self._sdf[i, j, k]
            if d * d < self._eps_sq[None]:
                # Central-difference gradient → approximate surface normal
                im = ti.max(i - 1, 0);     ip = ti.min(i + 1, res - 1)
                jm = ti.max(j - 1, 0);     jp = ti.min(j + 1, res - 1)
                km = ti.max(k - 1, 0);     kp = ti.min(k + 1, res - 1)

                gx = self._sdf[ip, j,  k ] - self._sdf[im, j,  k ]
                gy = self._sdf[i,  jp, k ] - self._sdf[i,  jm, k ]
                gz = self._sdf[i,  j,  kp] - self._sdf[i,  j,  km]

                n     = ti.Vector([gx, gy, gz])
                n_len = n.norm()

                if n_len > 1e-6:
                    n /= n_len
                    dot = n.dot(build_dir)
                    sin_t = ti.sin(threshold)

                    if dot < -sin_t:
                        # Overhang — store excess angle in radians: how far the
                        # normal sits inside the unsupported cone around -build_dir
                        # (0 at the limit, pi/2 - threshold for a flat ceiling).
                        clamped = ti.min(1.0, ti.max(-1.0, -dot))
                        excess  = (ti.static(math.pi) * 0.5 - threshold) - ti.acos(clamped)
                        self._state[i, j, k] = 2
                        self._angle[i, j, k] = excess
                    else:
                        self._state[i, j, k] = 1  # self-supporting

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
            slicer drops a part onto the bed. ``optimize_orientation`` uses
            this: its candidate directions are hypothetical re-orientations
            of the part, which wouldn't sit on the volume's plate.

        Returns
        -------
        PrintabilityReport
        """
        if build_direction is not None:
            bd = np.asarray(build_direction, dtype=np.float32)
            bd /= max(float(np.linalg.norm(bd)), 1e-9)
        else:
            bd = np.array([float(self._bv.build_direction[i]) for i in range(3)], dtype=np.float32)
        self._threshold = float(self._bv.self_supporting_angle)

        scene = self._scene
        with scene.printed_only() if printed_only else contextlib.nullcontext():
            # Fill the SDF grid via Scene kernel (no Python-level SDF access needed)
            scene.fill_printability_grid(
                self._sdf, self._gmin_v, self._cell_v,
                self._RES, self._RES, self._RES,
            )

        # Classify surface normals
        self._classify(self._RES, ti.math.vec3(*bd.tolist()), float(self._threshold))

        state_np = self._state.to_numpy()
        angle_np = self._angle.to_numpy()
        sdf_np = self._sdf.to_numpy()

        surface = state_np >= 1
        n_surface = int(np.sum(surface))
        if n_surface == 0:
            self._analysed = True
            return PrintabilityReport(
                self_supporting_angle_deg=math.degrees(self._threshold),
                build_direction=tuple(float(x) for x in bd))

        # The part's extent comes from its solid voxels (to within a cell):
        # surface points projected from the sampled SDF aren't reliable,
        # since scene SDFs are often conservative (they underestimate
        # distance away from the surface).
        cell_along = float(np.abs(self._cell @ bd))
        solid = np.argwhere(sdf_np < 0.0)
        if len(solid) == 0:
            solid = np.argwhere(surface)
        solid_c = self._gmin + (solid + 0.5) * self._cell
        solid_h = solid_c @ bd

        # Each surface voxel's height at the surface (centre moved back
        # along its normal by its distance), to find faces on the bed.
        g = np.stack(np.gradient(sdf_np, *self._cell.tolist()), -1)[surface]
        g /= np.linalg.norm(g, axis=-1, keepdims=True) + 1e-12
        centre = self._gmin + (np.argwhere(surface) + 0.5) * self._cell
        heights = (centre - sdf_np[surface][:, None] * g) @ bd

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

    def optimize_orientation(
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

        print(f"  [PrintabilityAnalyser] Evaluating {n_candidates} build directions…")
        for idx, bd in enumerate(directions):
            report = self.analyse(build_direction=bd, drop_to_bed=True)
            if report.overhang_fraction < best_score:
                best_score  = report.overhang_fraction
                best_dir    = bd.copy()
                best_report = report
            if (idx + 1) % 50 == 0 or idx == 0:
                print(f"    [{idx+1:3d}/{n_candidates}]  best overhang: "
                      f"{best_score*100:.1f}%  "
                      f"dir=({best_dir[0]:.2f}, {best_dir[1]:.2f}, {best_dir[2]:.2f})")

        if best_report is None:
            best_report = self.analyse(build_direction=best_dir, drop_to_bed=True)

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
        from .Primitives import Cylinder

        if not self._analysed:
            self.analyse()

        state_np = self._state.to_numpy()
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
                center=ti.Vector(mid_pt.tolist()),
                orientation=ti.Vector(quat),
                color=(1.0, 0.55, 0.1),
                alpha=0.55,
                roughness=0.7,
            )
            pillars.append(cyl)

        return pillars
