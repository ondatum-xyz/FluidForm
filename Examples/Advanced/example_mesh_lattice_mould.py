"""
Advanced: From a Scan to Two Production Parts (Lattice Part and Sand Mould)
===========================================================================
An imported STL (the Stanford Bunny, standing in for any 3D scan) becomes a
signed distance field through `MeshObject`, and from there it is geometry like
any other: offset, intersected, scaled, evaluated anywhere. This example turns
the one scan into two parts a bureau would actually make, each against the
conventional way of making it:

  Lightweight part, SLS nylon (left)
      A PA12 bunny for selective laser sintering: a 2 mm skin (the scan's SDF
      offset inward) round a *skeletal* gyroid core whose struts thicken
      towards the skin, filleted into it. Two 8 mm powder-escape holes in the
      base, and two bosses for M4 heat-set inserts so it bolts to a plinth.
      Against the same bunny sintered solid: about 2.5x lighter, and at least
      as stiff per gram in bending and in compression (a slice-by-slice
      sandwich model, Gibson-Ashby for the core). Zero sealed powder pockets:
      a skeletal gyroid's void is one connected labyrinth, where a sheet
      gyroid's two labyrinths are cut by the skin into dead ends.

  Printed sand mould for an aluminium casting (right)
      A binder-jetted sand mould (drag and cope) to gravity-cast the bunny in
      A356, poured upside down: ears down, base up. The cavity is the scan
      grown by the alloy's pattern-maker's shrinkage, plus machining stock on
      the base. Metal goes in through a basin, a Bernoulli-tapered sprue, a
      standard 50 x 50 x 22 mm ceramic foam filter and a runner in the drag,
      and rises into the head from below through two ingates sized to keep
      the metal under Campbell's 0.5 m/s critical velocity. A blind,
      dome-topped riser in an insulating sleeve, sized by Chvorinov's rule,
      stands on the base face over the thickest section, so it comes off
      when the base is faced and leaves no scar on the bunny; vents rise from
      the one air trap in this pose (under the chin) and the base face.
      Against
      the conventional top-poured two-part block mould (a sprue straight down
      into the back, which is where an earlier version of this example
      poured): nearly 4x slower metal entering the cavity, so no surface
      turbulence folding oxide films into the casting, and a fed casting
      instead of an unfed one. Printing the mould is what makes this gating
      possible without patterns or cores, and the scan's undercuts (ears,
      head) don't matter: the mould is broken off the casting.

The middle object is the casting as poured: metal in every cavity and channel,
the shape that comes out of the sand before the gating and riser are cut off.

All parts are `CustomSDF`s (WGSL plus NumPy, no Taichi) that read the
imported bunny's distance as an input (`sdf_inputs`): no grid bakes or voxel
booleans, so the skin, lattice and cavity are as accurate as the import grid.

Numbers and assumptions
-----------------------
    SLS part    PA12 (EOS PA 2200 class): 0.93 g/cm^3, E = 1.7 GPa as
                sintered. Smallest feature 0.8 mm, escape holes at least 5 mm,
                two or more (common bureau guidance; check your bureau's).
                Overhangs don't apply: the powder bed holds the part up. A
                void thinner than about 0.5 mm (the laser spot) fuses shut, so
                the powder check counts sealed voids at least that thick.
    import      the bunny's field is exact within 4 voxels of the surface and
                a lower bound within about one voxel diagonal deeper in (the
                skin and the strut grading read it 2-30 mm deep). Off the
                import grid the mould takes the larger of the nearest grid value
                and the box bound, so the field stays 1.25-Lipschitz.
    lattice     skeletal gyroid, 12 mm cell; solid where g > tau, tau = 1.0
                deep inside (17% dense) falling to 0.7 under the skin (27%).
    stiffness   each 1 mm horizontal slice is a section: skin at the PA12
                modulus, core homogenised with Gibson & Ashby's open-cell
                (bending-dominated) law E*/Es = C1 (rho*/rho_s)^2, C1 = 1
                (Cellular Solids, 2nd ed. 1997, eq. 5.6). Cantilever from the
                base with a sideways load at the top (two directions), and
                vertical compression; stiffness per gram against the solid part.
    inserts     M4 heat-set inserts: 5.6 mm hole, 8 mm deep, in 14 mm solid
                bosses (typical insert-maker values; check the insert's table),
                filleted 1.5 mm into the lattice: enough to fill the corner
                slivers where powder lodges, short of closing a labyrinth throat.
    casting     A356, 2.68 g/cm^3 solid, 2.38 g/cm^3 liquid. Pattern-maker's
                shrinkage 1.3% (cavity scaled by 1.013); 2 mm machining stock
                on the base, faced flat after casting (ISO 8062-3 RMA grade
                range for a 100 mm sand-cast part: check the standard before
                cutting metal).
    gating      Campbell's critical velocity 0.5 m/s (Castings, 2nd ed. 2003):
                a free surface faster than this folds its oxide skin into the
                metal; the ingates are sized for 0.4 m/s at the start of the
                pour, when the head is highest. Sprue tapered so its area
                follows Bernoulli (A ~ h^-1/2) with discharge coefficient 0.8.
                Fill time 8 s. Filter: 50 x 50 x 22 mm ceramic foam (a standard
                size; check your supplier's) in a 0.5 mm clearance seat.
    feeding     Chvorinov t = B (V/A)^2: riser modulus at least 1.2x the
                casting's (Wlodawer); feed volume for 5% volumetric
                solidification shrinkage at 14% riser efficiency (plain sand
                feeder, Campbell) as the conventional mould would need; here the
                riser sits in an insulating sleeve instead: 30% efficiency and
                a modulus extension factor of 1.25 (typical insulating-sleeve
                values; check the sleeve maker's data), M = V / (A_bare +
                A_sleeved / 1.25). It is blind and dome-topped (a sphere is the
                most modulus for its volume) and stands wholly on the base face,
                its axis within its radius less 8 mm of the hot spot's, which is
                about 30 mm under the face. A printed pencil core through the sleeve's
                crown keeps it open to the air. Smallest diameter first, then
                lowest.
    mould       printed silica sand, 1.5 g/cm^3; at least 20 mm of sand round
                every cavity and channel. Cope lift from the metal
                F = rho g (A H - V) (projected area A, head H above the
                parting plane, metal volume V in the cope).
    baseline    the conventional mould is the earlier version of this
                example: a block 12 mm larger than the bunny, split at its
                widest section, top-poured through a sprue onto the highest
                point of the back. Metal entering its cavity falls from the
                basin level to the cavity floor under the sprue.

Export
------
    python Examples/Advanced/example_mesh_lattice_mould.py --export

writes `exports/bunny_lattice.stl`, `exports/bunny_mould_drag.stl` and
`exports/bunny_mould_cope.stl` via Marching Cubes and exits. `--res N` sets the
samples along each part's longest axis (default 320; the struts are about
2.6 mm at their thinnest, so don't go much below 200). `--render out.png` path-traces the scene.

Requires:
    Examples/Models/Stanford_Bunny_sample.stl

Run (from the repository root; the bunny's path is relative to it):
    python Examples/Advanced/example_mesh_lattice_mould.py                       # viewer
    python Examples/Advanced/example_mesh_lattice_mould.py --export [--res 320]  # STLs of the printed parts, in exports/
    python Examples/Advanced/example_mesh_lattice_mould.py --render out.png [--samples 128]
"""

import argparse
import math
import os

import numpy as np

from fluidform import (
    BuildVolume, Camera, CustomSDF, MarchingCubes, MeshObject, Scene,
)

STL_PATH = "Examples/Models/Stanford_Bunny_sample.stl"

# ── Lightweight part: SLS PA12 ───────────────────────────────────────────────
SKIN = 2.0              # mm, solid skin
CELL = 12.0             # mm, gyroid cell
TAU_DEEP = 1.0          # strut level set deep inside (17% dense)
TAU_GRADE = 0.3         # how much lower it falls just under the skin (thicker struts)
GRADE_LEN = 8.0         # mm, e-folding depth of that grading
FILLET = 1.0            # mm, strut-to-skin fillet
ESCAPE_D = 8.0          # mm, powder-escape holes (two)
MIN_FEATURE = 0.8       # mm, SLS PA12 smallest wall / strut
INSERT_D, INSERT_DEPTH = 5.6, 8.0     # mm, M4 heat-set insert hole
BOSS_D, BOSS_H = 14.0, 14.0           # mm, solid boss round each insert
BOSS_FILLET = 1.5                     # mm, boss-to-lattice fillet: fills the corner slivers where
                                      # powder would lodge, short of closing a labyrinth throat
RHO_PA12 = 0.93         # g/cm^3
E_PA12 = 1700.0         # MPa
GA_C1 = 1.0             # Gibson-Ashby open-cell coefficient
_K = 2.0 * math.pi / CELL
_GN = math.sqrt(3.0) * _K   # max |grad g|: dividing by it keeps the strut field 1-Lipschitz

# ── Casting: A356 in printed sand ────────────────────────────────────────────
SHRINK = 1.013          # pattern-maker's shrinkage
STOCK = 2.0             # mm, machining stock on the base
RHO_AL, RHO_AL_LIQ = 2.68, 2.38    # g/cm^3
V_CRIT = 0.5            # m/s, Campbell's critical velocity
V_GATE = 0.4            # m/s, design ingate velocity at the highest head
CD = 0.8                # sprue discharge coefficient
T_FILL = 8.0            # s
G = 9.81                # m/s^2
SHRINK_VOL = 0.05       # volumetric solidification shrinkage
SLEEVE_EFF = 0.30       # feeding efficiency of a riser in an insulating sleeve (plain sand: 0.14)
SLEEVE_MEF = 1.25       # the sleeve's modulus extension factor (check the sleeve maker's data)
SLEEVE_T = 8.0          # mm, sleeve wall (side and dome)
PENCIL_DEPTH, PENCIL_R = 0.3, 6.0   # Williams pencil core: depth into the dome (x D), radius at the apex
MOD_FACTOR = 1.2        # riser modulus / casting modulus
FILTER = (50.0, 22.0)   # mm, ceramic foam filter: square side, thickness
FILTER_CLEAR = 0.5      # mm, seat clearance
FILTER_LEDGE = 5.0      # mm, the filter rests on this ledge round the well
WELL_H = 12.0           # mm, well under the filter
CHAMBER_H = 10.0        # mm, chamber over the filter (the sprue's exit)
RUNNER_H = 12.0         # mm
GATE_W = 12.0           # mm, ingate width (x)
SAND_WALL = 20.0        # mm, least sand round any cavity or channel
RHO_SAND = 1.5          # g/cm^3
BASIN_H, BASIN_R = 30.0, 28.0      # mm, raised pouring basin on the cope
VENT_R = 2.0            # mm
KEY_R0, KEY_R1, KEY_H = 10.0, 2.0, 8.0   # mm, 45 deg locating cones on the drag
KEY_CLEAR = 0.5         # mm
CONV_MARGIN = 12.0      # mm, the conventional block's margin round the bunny

# Materials, as GeometryObject keyword arguments.
NYLON = dict(color=(0.86, 0.85, 0.80), metallic=0.0, roughness=0.75)   # as-sintered PA12
SAND = dict(color=(0.72, 0.62, 0.47), metallic=0.0, roughness=0.95)
ALUMINIUM = dict(color=(0.80, 0.81, 0.83), metallic=1.0, roughness=0.35)


# ═══════════════════════════════════════════════════════════════════════════
#  Design: read off the scan
# ═══════════════════════════════════════════════════════════════════════════

def _height_peaks(vertices, cell=4.0, window=2):
    """Local maxima of the mesh's top-down height map, highest first, as
    (height, x, z). A cell is a peak if nothing within `window` cells of it
    is higher."""
    v = vertices
    lo = v[:, [0, 2]].min(axis=0) - cell
    ij = np.floor((v[:, [0, 2]] - lo) / cell).astype(int)
    n = ij.max(axis=0) + 1
    h = np.full(n, -np.inf)
    np.maximum.at(h, (ij[:, 0], ij[:, 1]), v[:, 1])
    peaks = []
    for i, j in zip(*np.nonzero(np.isfinite(h))):
        nb = h[max(i - window, 0):i + window + 1, max(j - window, 0):j + window + 1]
        if h[i, j] >= nb.max():
            peaks.append((float(h[i, j]), float(lo[0] + (i + 0.5) * cell), float(lo[1] + (j + 0.5) * cell)))
    return sorted(peaks, reverse=True)


def _farthest_pair(pts):
    d = np.linalg.norm(pts[:, None] - pts[None], axis=2)
    i, j = np.unravel_index(np.argmax(d), d.shape)
    return pts[i], pts[j]


def _bunny_fn(bunny):
    return lambda q: np.asarray(bunny.evaluate(np.asarray(q, np.float64)), np.float64)


def flip(q, flip_h):
    """The bunny's frame to the pouring pose and back (its own inverse): turned
    180 deg about x, so the base (y = 0) goes to the top (y = flip_h)."""
    return np.asarray(q, np.float64) * np.array([1.0, -1.0, -1.0]) + np.array([0.0, flip_h, 0.0])


def cavity_field(bunny_fn, u):
    """The cavity in the bunny's frame (unscaled): the scan, plus the machining
    stock under the base (its footprint run STOCK down)."""
    up = np.array([0.0, STOCK, 0.0])
    return np.minimum(bunny_fn(u), np.maximum(bunny_fn(u + up), u[:, 1] - 0.5))


def riser_modulus(d, neck, hc):
    """Effective modulus (mm) and volume (mm^3) of the riser above the casting: a
    bare neck of height `neck`, then, inside the sleeve, a cylinder of height
    `hc` under a hemispherical dome, all of diameter d. The sleeve's surfaces
    cool as if SLEEVE_MEF smaller in modulus terms: M = V / (A_bare + A_sleeve / MEF)."""
    r = 0.5 * d
    v = math.pi * r * r * (neck + hc) + 2.0 / 3.0 * math.pi * r ** 3
    a = 2.0 * math.pi * r * neck + (2.0 * math.pi * r * hc + 2.0 * math.pi * r * r) / SLEEVE_MEF
    return v / a, v


class Design:
    """Everything placed from the scan: lattice features, the gating system and
    its sizes (from the casting models), the mould blocks."""

    def __init__(self, bunny, h=1.0):
        self.bunny = bunny
        B = _bunny_fn(bunny)
        v = np.asarray(bunny.mesh.vertices)
        self.lo, self.hi = v.min(axis=0), v.max(axis=0)
        self.volume_mm3 = float(abs(bunny.mesh.volume))
        self.area_mm2 = float(bunny.mesh.area)
        self.h = h
        ax = [np.arange(self.lo[i] + 0.5 * h, self.hi[i], h) for i in range(3)]
        self.axes = ax
        P = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
        self.D = B(P).reshape(len(ax[0]), len(ax[1]), len(ax[2]))   # the scan's field on a 1 mm grid
        self._lattice_features()
        self._casting()

    # -- lattice part ----------------------------------------------------------
    def _lattice_features(self):
        """Two escape holes and two insert bosses in the base, where the part is
        deep enough above them: bosses as far apart as possible, holes as far
        apart as possible clear of the bosses."""
        from scipy import ndimage
        D, h, ax = self.D, self.h, self.axes
        X, Z = np.meshgrid(ax[0], ax[2], indexing="ij")
        xz = np.stack([X.ravel(), Z.ravel()], 1)
        clear = (ndimage.distance_transform_edt(D[:, 0, :] < 0) * h).ravel()   # to the footprint's edge

        def depth_at(y):
            return -D[:, min(int(y / h), D.shape[1] - 1), :].ravel()

        ok_boss = (clear >= 0.5 * BOSS_D + 2.0) & (depth_at(BOSS_H) >= 0.5 * BOSS_D + 2.0)
        ok_hole = (clear >= 0.5 * ESCAPE_D + 2.0) & (depth_at(SKIN + 6.0) >= SKIN + 4.0)
        if ok_boss.sum() < 2 or ok_hole.sum() < 2:
            raise RuntimeError("the base is too small for two bosses and two escape holes")
        self.bosses = list(_farthest_pair(xz[ok_boss]))
        far = np.min([np.linalg.norm(xz - b, axis=1) for b in self.bosses], axis=0) > 0.5 * (BOSS_D + ESCAPE_D) + 8.0
        cand = xz[ok_hole & far]
        if len(cand) < 2:
            raise RuntimeError("no room for the escape holes clear of the bosses")
        self.holes = list(_farthest_pair(cand))

    # -- casting and mould -------------------------------------------------------
    def _casting(self):
        """The mould is poured with the bunny upside down: ears down, base (and its
        machining stock) up. The riser then sits on the flat base face, where it is
        cut off when the base is faced, and the metal comes in low, into the head."""
        from scipy import ndimage
        s, h = SHRINK, self.h
        # Casting (room temperature) and cavity volumes; the stock adds the base slice.
        foot = self.D[:, 0, :] < 0
        self.stock_mm3 = float(foot.sum() * h * h * STOCK)
        self.v_cast = self.volume_mm3 + self.stock_mm3                  # mm^3, as machined + stock
        self.v_cavity = self.v_cast * s ** 3
        self.modulus = (self.volume_mm3 / self.area_mm2)                # mm, V/A of the casting

        # The cavity's field (scan + stock, bunny units) on a grid in the pouring pose.
        lo, hi = self.lo, self.hi
        self.flip_h = float(lo[1] + hi[1])
        cax = [np.arange(lo[0] + 0.5 * h, hi[0], h),
               np.arange(lo[1] - 1.5, hi[1] + STOCK + 1.5, h),
               np.arange(-hi[2] + 0.5 * h, -lo[2], h)]
        P = np.stack(np.meshgrid(*cax, indexing="ij"), -1).reshape(-1, 3)
        self.cax = cax
        self.Dc = cavity_field(_bunny_fn(self.bunny), flip(P, self.flip_h)).reshape(tuple(len(a) for a in cax))
        inside = self.Dc < 0
        ny = inside.shape[1]
        self._col_top = np.where(inside.any(axis=1), cax[1][ny - 1 - np.argmax(inside[:, ::-1, :], axis=1)], -np.inf)
        self.clo = np.array([lo[0], self.flip_h - hi[1], -hi[2]]) * s   # the cavity's box, mould frame
        self.chi = np.array([hi[0], self.flip_h - lo[1] + STOCK, -lo[2]]) * s
        self.y_p = float(self.clo[1])                                   # parting plane: the ear tips

        # Riser: blind, dome-topped, in an insulating sleeve, on the base face over the
        # thickest section (the deepest point of the scan).
        i, j, k = np.unravel_index(np.argmin(self.Dc), self.Dc.shape)
        self.hot = np.array([cax[0][i], cax[1][j], cax[2][k]]) * s
        self.hot_depth = float(-self.Dc[i, j, k] * s)
        self._size_riser()

        # Vents: from every local high point of the cavity's ceiling below the base face
        # (an air trap: in this pose, under the chin), and from the base face's corner
        # farthest from the riser.
        X, Z = np.meshgrid(cax[0], cax[2], indexing="ij")
        top = self._col_top
        face = float(top.max())
        peak = (top == ndimage.maximum_filter(top, size=9)) & np.isfinite(top) & (top < face - 1.0)
        lab, n = ndimage.label(peak)
        self.vents = []
        for c in ndimage.center_of_mass(peak, lab, range(1, n + 1)):
            a, b = int(round(c[0])), int(round(c[1]))
            self.vents.append((cax[0][a] * s, cax[2][b] * s, top[a, b] * s))
        clear = ndimage.distance_transform_edt(top >= face - 0.5) * h
        far = np.where(clear >= VENT_R + 2.0, np.hypot(X * s - self.riser_xz[0], Z * s - self.riser_xz[1]), -1.0)
        a, b = np.unravel_index(np.argmax(far), far.shape)
        self.vents.append((cax[0][a] * s, cax[2][b] * s, face * s))     # (x, z, y tip)

        # Heights.
        self.cope_top = max(self.chi[1], self.riser_apex + SLEEVE_T) + SAND_WALL
        self.basin_top = self.cope_top + BASIN_H
        self.y_level = self.basin_top - 5.0                             # metal level in the basin
        fs, ft = FILTER
        self.seat_h = ft + FILTER_CLEAR
        self.y_chamber_top = self.y_p + CHAMBER_H
        self.y_choke = self.y_chamber_top                               # the sprue's exit
        self.y_well_bot = self.y_p - self.seat_h - WELL_H
        self.drag_bot = self.y_well_bot - SAND_WALL

        # Ingates: vertical, up from the runner into the cavity's underside where it is
        # lowest and roomy enough for the gate (in this pose, the head), two of them
        # spread in z on the side nearest the sprue.
        self._size_gating()
        hx = (0.5 * GATE_W + 3.0) / s
        hz = (0.5 * self.gate_l + 3.0) / s
        st = np.ones((2 * int(math.ceil(hx / h)) + 1, 2 * int(math.ceil(hz / h)) + 1), bool)
        fit_y = np.full(top.shape, np.inf)
        for jj in range(ny):
            fit = ndimage.binary_erosion(inside[:, jj, :], st)
            fit_y = np.where(fit & np.isinf(fit_y), cax[1][jj], fit_y)
        ok = np.isfinite(fit_y)
        if not ok.any():
            raise RuntimeError("no room for the ingates")
        ok &= fit_y <= fit_y[ok].min() + 10.0
        cand = np.argwhere(ok)
        cx = cax[0][cand[:, 0]]
        sel = cand[cx <= cx.min() + 6.0]
        zz = cax[2][sel[:, 1]]
        pair = (sel[np.argmin(zz)], sel[np.argmax(zz)])
        self.gates = [(cax[0][a] * s, cax[2][b] * s) for a, b in pair]
        self.gate_tops = [float(fit_y[a, b] * s + 1.0) for a, b in pair]

        # Sprue and filter beyond the casting's -x end, level with the ingates in z.
        self.sprue_z = 0.5 * (self.gates[0][1] + self.gates[1][1])
        self.sprue_x = self.clo[0] - SAND_WALL - 0.5 * fs - FILTER_CLEAR

        # Mould block: SAND_WALL round the cavity and every channel.
        x0 = self.sprue_x - 0.5 * fs - FILTER_CLEAR - SAND_WALL
        rs = 0.5 * self.riser_d + SLEEVE_T
        x1 = max(self.chi[0], self.riser_xz[0] + rs) + SAND_WALL
        z0 = min(self.clo[2], self.sprue_z - 0.5 * fs, self.riser_xz[1] - rs) - SAND_WALL
        z1 = max(self.chi[2], self.sprue_z + 0.5 * fs, self.riser_xz[1] + rs) + SAND_WALL
        self.block_lo = np.array([x0, self.drag_bot, z0])
        self.block_hi = np.array([x1, self.cope_top, z1])
        kx, kz = KEY_R0 + 6.0, KEY_R0 + 6.0
        self.keys = [(x, z) for x in (x0 + kx, x1 - kx) for z in (z0 + kz, z1 - kz)]
        self.prims = self._primitives()

    def _size_riser(self):
        """The smallest-diameter, then lowest, riser that out-lasts the casting
        (modulus MOD_FACTOR x its own) and holds the feed metal. It stands on the
        base face, wholly on it, with its axis within its radius less 8 mm of the
        hot spot's, so it sits over the thickest section; the sleeve rests on the
        face too, and nothing of the riser reaches below it."""
        s, h, ax = SHRINK, self.h, self.cax
        X, Z = np.meshgrid(ax[0] * s, ax[2] * s, indexing="ij")
        top = self._col_top * s
        face = float(top.max())
        need_m = MOD_FACTOR * self.modulus
        need_v = SHRINK_VOL * self.v_cavity / (SLEEVE_EFF - SHRINK_VOL)
        best = None
        for d_r in np.arange(30.0, 100.0, 5.0):
            r = 0.5 * d_r
            for hc in (0.0, 0.25 * d_r, 0.5 * d_r, 0.75 * d_r):
                m, v = riser_modulus(d_r, 0.0, hc)
                if m < need_m or v < need_v:
                    continue
                for dx in np.arange(-15.0, 15.1, 2.5):
                    for dz in np.arange(-15.0, 15.1, 2.5):
                        if math.hypot(dx, dz) > r - 8.0:
                            continue
                        cx, cz = self.hot[0] + dx, self.hot[2] + dz
                        if top[np.hypot(X - cx, Z - cz) <= r + h].min() < face - 0.5:
                            continue                                    # it would hang off the face
                        key = (hc, math.hypot(dx, dz))
                        if best is None or key < best[0]:
                            best = (key, cx, cz, hc, m, v)
            if best is not None:
                break
        if best is None:
            raise RuntimeError("no riser fits on the base face over the thickest section")
        _, cx, cz, hc, m, v = best
        face = float(self.chi[1])                                        # the stock's top face, exactly
        self.riser_d = float(d_r)
        self.riser_xz = (float(cx), float(cz))
        self.riser_sleeve_y = face                                       # the base face: the sleeve's foot
        self.riser_y0 = face - 1.0                                       # the riser starts just inside the casting
        self.riser_shoulder = face + hc                                  # where the dome starts
        self.riser_apex = self.riser_shoulder + 0.5 * d_r
        self.riser_modulus, self.riser_volume, self.feed_need = m, v, need_v

    def _riser_area(self, y):
        """Riser radius at height y (0 outside it)."""
        r = 0.5 * self.riser_d
        if y < self.riser_y0 or y > self.riser_apex:
            return 0.0
        return r if y <= self.riser_shoulder else math.sqrt(max(r * r - (y - self.riser_shoulder) ** 2, 0.0))

    def _area_profile(self, dy=1.0):
        """Metal cross-section area (mm^2) against height above the parting
        plane: the cavity (scaled scan + stock, pouring pose) union the riser."""
        s, h, ax = SHRINK, self.h, self.cax
        X, Z = np.meshgrid(ax[0] * s, ax[2] * s, indexing="ij")
        rr = np.hypot(X - self.riser_xz[0], Z - self.riser_xz[1])
        ys = np.arange(self.y_p + 0.5 * dy, self.cope_top, dy)
        area = []
        for y in ys:
            j = int(round((y / s - ax[1][0]) / h))
            sec = self.Dc[:, j, :] < 0 if 0 <= j < len(ax[1]) else np.zeros(rr.shape, bool)
            area.append((sec | (rr <= self._riser_area(y))).sum() * (h * s) ** 2)
        return ys, np.array(area)

    def _size_gating(self):
        """Choke for an 8 s fill (integrating the falling head as the metal
        rises), ingates for V_GATE at the highest head, Bernoulli sprue taper."""
        ys, area = self._area_profile()
        dy = ys[1] - ys[0]

        def fill_time(a_c):
            head = np.maximum(self.y_level - np.maximum(ys, self.y_choke), 1e-3) * 1e-3   # m
            q = CD * a_c * 1e-6 * np.sqrt(2.0 * G * head) * 1e9                         # mm^3/s
            return float(np.sum(area * dy / q))

        t1 = fill_time(100.0)
        self.a_choke = 100.0 * t1 / T_FILL                              # t ~ 1 / A_c
        self.fill_time = fill_time(self.a_choke)
        self.head0 = self.y_level - self.y_choke
        self.q_max = CD * self.a_choke * math.sqrt(2.0 * G * self.head0 * 1e-3) * 1e3   # mm^3/s
        self.a_gates = self.q_max / (V_GATE * 1e3)                      # mm^2, both ingates
        self.gate_l = max(self.a_gates / 2.0 / GATE_W, 4.0)
        self.r_choke = math.sqrt(self.a_choke / math.pi)
        self.r_sprue_top = self.r_choke * (self.head0 / (self.y_level - self.cope_top)) ** 0.25
        self.runner_w = max(max(self.a_gates, 2.0 * self.a_choke) / RUNNER_H, 8.0)

    def _primitives(self):
        """Gating and mould features as simple solids, in the mould frame.
        Groups: cope voids, drag voids, keys, basin boss."""
        fs = 0.5 * FILTER[0] + FILTER_CLEAR
        well = 0.5 * FILTER[0] - FILTER_LEDGE
        sx, sz = self.sprue_x, self.sprue_z
        yp, ywb = self.y_p, self.y_well_bot
        cope, drag = [], []
        # Cope: riser, vents, sprue, chamber over the filter, basin cup.
        (rx, rz), r = self.riser_xz, 0.5 * self.riser_d
        cope.append(("dome", (rx, rz, self.riser_y0, self.riser_shoulder, r)))
        # The sleeve's seat (the sleeve fills it; it never reaches into the cavity), and the
        # pencil core: a sand point through the sleeve's crown into the dome, so the blind riser
        # stays open to the air through the permeable sand and keeps feeding.
        seat = [("dome", (rx, rz, self.riser_sleeve_y, self.riser_shoulder, r + SLEEVE_T))]
        ya = self.riser_apex
        y0 = ya - PENCIL_DEPTH * self.riser_d
        sl = (PENCIL_R - 1.5) / (ya - y0)
        pencil = [("cone", (rx, rz, y0, ya + SLEEVE_T + 1.0, 1.5, PENCIL_R + sl * (SLEEVE_T + 1.0)))]
        for vx, vz, vy in self.vents:
            cope.append(("cyl", (vx, vz, vy - 3.0, self.cope_top + 2.0, VENT_R)))
        cope.append(("cone", (sx, sz, self.y_choke - 1.0, self.cope_top + 0.5, self.r_choke, self.r_sprue_top)))
        cope.append(("box", (sx, yp + 0.5 * CHAMBER_H - 0.5, sz, well, 0.5 * CHAMBER_H + 0.5, well)))
        cope.append(("cone", (sx, sz, self.cope_top, self.basin_top + 1.0, self.r_sprue_top,
                              self.r_sprue_top + (BASIN_R - self.r_sprue_top) * (BASIN_H + 1.0) / BASIN_H)))
        # Drag: filter seat, well, runner, ingates.
        drag.append(("box", (sx, yp - 0.5 * self.seat_h + 0.5, sz, fs, 0.5 * self.seat_h + 0.5, fs)))
        drag.append(("box", (sx, ywb + 0.5 * (WELL_H + 1.0), sz, well, 0.5 * (WELL_H + 1.0), well)))
        gx = self.gates[0][0]
        rw = 0.5 * self.runner_w
        ry = ywb + 0.5 * RUNNER_H
        drag.append(("box", (0.5 * (sx + gx), ry, sz, 0.5 * (gx - sx) + rw, 0.5 * RUNNER_H, rw)))
        z0, z1 = min(sz, *[g[1] for g in self.gates]), max(sz, *[g[1] for g in self.gates])
        drag.append(("box", (gx, ry, 0.5 * (z0 + z1), rw, 0.5 * RUNNER_H, 0.5 * (z1 - z0) + rw)))
        for (x, z), y1 in zip(self.gates, self.gate_tops):
            y0 = ywb + RUNNER_H - 1.0
            gate = ("box", (x, 0.5 * (y0 + y1), z, 0.5 * GATE_W, 0.5 * (y1 - y0), 0.5 * self.gate_l))
            drag.append(gate)
            cope.append(gate)                   # it rises past the parting plane into the cavity
        keys = [("cone", (x, z, yp - 1.0, yp + KEY_H, KEY_R0 + 1.0, KEY_R1)) for x, z in self.keys]
        boss = [("cyl", (sx, sz, self.cope_top - 1.0, self.basin_top, BASIN_R + 12.0))]
        return {"cope": cope, "drag": drag, "keys": keys, "boss": boss, "seat": seat, "pencil": pencil}


# ═══════════════════════════════════════════════════════════════════════════
#  Parts: WGSL (the renderer) and NumPy (everything else), step for step
# ═══════════════════════════════════════════════════════════════════════════

LATTICE, DRAG, COPE, CASTING = range(4)


def _f(v):
    """A WGSL f32 literal."""
    s = f"{float(v):.9g}"
    return s if any(c in s for c in ".e") else s + ".0"


_WGSL_HELPERS = """
fn PFX_smin(a: f32, c: f32, k: f32) -> f32 {
    let h = max(k - abs(a - c), 0.0) / k;
    return min(a, c) - h * h * k * 0.25;
}
fn PFX_box(q: vec3<f32>, h: vec3<f32>) -> f32 {
    let d = abs(q) - h;
    return length(max(d, vec3<f32>(0.0))) + min(max(d.x, max(d.y, d.z)), 0.0);
}
fn PFX_cyl(p: vec3<f32>, cx: f32, cz: f32, y0: f32, y1: f32, r: f32) -> f32 {
    return max(length(vec2<f32>(p.x - cx, p.z - cz)) - r, max(y0 - p.y, p.y - y1));
}
fn PFX_dome(p: vec3<f32>, cx: f32, cz: f32, y0: f32, ys: f32, r: f32) -> f32 {
    let q = vec2<f32>(p.x - cx, p.z - cz);
    if (p.y > ys) { return length(vec3<f32>(q.x, p.y - ys, q.y)) - r; }
    return max(length(q) - r, y0 - p.y);
}
fn PFX_cone(p: vec3<f32>, cx: f32, cz: f32, y0: f32, y1: f32, r0: f32, r1: f32) -> f32 {
    let sl = (r1 - r0) / (y1 - y0);
    let r = r0 + (p.y - y0) * sl;
    return max((length(vec2<f32>(p.x - cx, p.z - cz)) - r) / sqrt(1.0 + sl * sl), max(y0 - p.y, p.y - y1));
}
"""


def _np_smin(a, c, k):
    h = np.maximum(k - np.abs(a - c), 0.0) / k
    return np.minimum(a, c) - h * h * k * 0.25


def _prim_np(kind, a, p):
    if kind == "box":
        d = np.abs(p - np.array(a[:3])) - np.array(a[3:])
        return np.linalg.norm(np.maximum(d, 0.0), axis=1) + np.minimum(d.max(axis=1), 0.0)
    rr = np.hypot(p[:, 0] - a[0], p[:, 2] - a[1])
    cap = np.maximum(a[2] - p[:, 1], p[:, 1] - a[3])
    if kind == "cyl":
        return np.maximum(rr - a[4], cap)
    if kind == "dome":
        ball = np.sqrt(rr * rr + (p[:, 1] - a[3]) ** 2) - a[4]
        return np.where(p[:, 1] > a[3], ball, np.maximum(rr - a[4], a[2] - p[:, 1]))
    sl = (a[5] - a[4]) / (a[3] - a[2])
    return np.maximum((rr - (a[4] + (p[:, 1] - a[2]) * sl)) / math.sqrt(1.0 + sl * sl), cap)


def _prim_wgsl(kind, a):
    F = _f
    if kind == "box":
        return (f"PFX_box(p - vec3<f32>({F(a[0])}, {F(a[1])}, {F(a[2])}), "
                f"vec3<f32>({F(a[3])}, {F(a[4])}, {F(a[5])}))")
    return f"PFX_{kind}(p, " + ", ".join(F(x) for x in a) + ")"


def _group_np(prims, p):
    d = np.full(len(p), 1e9)
    for kind, a in prims:
        d = np.minimum(d, _prim_np(kind, a, p))
    return d


def _group_wgsl(name, prims):
    s = [f"var {name} = 1e9;"]
    s += [f"{name} = min({name}, {_prim_wgsl(kind, a)});" for kind, a in prims]
    return s


class BunnyPart(CustomSDF):
    """One part made from the imported bunny's SDF (its input), selected by `part`."""

    # The imported field itself measures up to 1.18 (the trilinear distance transform beyond the
    # exact band); the strut term is divided by its own gradient bound and the grading adds 4%.
    LIPSCHITZ = 1.25

    def __init__(self, part, design, offset, cutaway=True, **kwargs):
        super().__init__(center=tuple(float(c) for c in offset), **kwargs)
        self.offset = np.array(offset, np.float64)
        g = design
        self.part, self.design, self.bunny = part, g, g.bunny
        self.cutaway = bool(cutaway) and part in (LATTICE, COPE)
        pad = 2.0
        if part == LATTICE:
            lo, hi = g.lo - pad, g.hi + pad
        elif part == CASTING:
            lo = np.array([g.block_lo[0], g.y_well_bot, g.block_lo[2]]) - pad
            hi = np.array([g.block_hi[0], g.y_level, g.block_hi[2]]) + pad
        else:
            lo, hi = g.block_lo - pad, g.block_hi + pad
            if part == DRAG:
                hi = hi.copy()
                hi[1] = g.y_p + KEY_H + pad
            else:
                lo = lo.copy()
                lo[1] = g.y_p - pad
                hi = hi.copy()
                hi[1] = g.basin_top + pad
        self._lo, self._hi = tuple(map(float, lo)), tuple(map(float, hi))
        self.cut_z = float(g.sprue_z)
        # The import grid: inside it the bunny field is sampled; the mould reaches well beyond it.
        b = g.bunny
        self._glo = np.asarray(b.bounds_min, np.float64) + 1e-3
        self._ghi = np.asarray(b.bounds_max, np.float64) - 1e-3
        # Off it, the bunny is at least the box distance plus the least distance at the box:
        # the padding, or less if a border sample says so (it then meets the grid continuously).
        gr = b.mesh_sdf_grid
        border = min(gr[0].min(), gr[-1].min(), gr[:, 0].min(), gr[:, -1].min(), gr[:, :, 0].min(), gr[:, :, -1].min())
        self._gpad = float(min(b.padding_min, border))
        self.HELPERS, self.WGSL = _WGSL_HELPERS, self._wgsl()

    # -- the CustomSDF interface ------------------------------------------------

    def sdf_inputs(self):
        return (self.bunny,)

    def sdf_bounds(self):
        return self._lo, self._hi

    def sdf_numpy(self, p, k, bunny):
        p = np.asarray(p, np.float64)
        if self.part == LATTICE:
            return self._lattice_np(p, bunny)
        return self._mould_np(p, bunny)

    def local(self, p, backend="numpy"):
        """The field at points given in the part's own frame."""
        p = np.asarray(p, np.float64)
        if backend == "numpy":
            return self.sdf_numpy(p, None, _bunny_fn(self.bunny))
        return np.concatenate([np.asarray(self.evaluate(p[i:i + 2_000_000] + self.offset, backend=backend), np.float64)
                               for i in range(0, len(p), 2_000_000)])

    # -- lattice ----------------------------------------------------------------

    def _lattice_wgsl(self):
        F, g = _f, self.design
        s = [
            "let d = PFX_in0(p);",
            f"let skin = max(d, -(d + {F(SKIN)}));",
            "// Skeletal gyroid: solid where g > tau; tau falls (struts thicken) towards the skin.",
            f"let q = p * {F(_K)};",
            "let gy = sin(q.x) * cos(q.y) + sin(q.y) * cos(q.z) + sin(q.z) * cos(q.x);",
            f"let tau = {F(TAU_DEEP)} - {F(TAU_GRADE)} * exp(min(d + {F(SKIN)}, 0.0) / {F(GRADE_LEN)});",
            f"let core = max((tau - gy) / {F(_GN)}, d);",
            f"var solid = PFX_smin(skin, core, {F(FILLET)});",
            "// Insert bosses, then their holes and the powder-escape holes, all from the base.",
        ]
        for x, z in g.bosses:
            s.append(f"solid = max(PFX_smin(solid, PFX_cyl(p, {F(x)}, {F(z)}, -1.0, {F(BOSS_H)}, {F(0.5 * BOSS_D)}), {F(BOSS_FILLET)}), d);")
        for x, z in g.bosses:
            s.append(f"solid = max(solid, -PFX_cyl(p, {F(x)}, {F(z)}, -1.0, {F(INSERT_DEPTH)}, {F(0.5 * INSERT_D)}));")
        for x, z in g.holes:
            s.append(f"solid = max(solid, -PFX_cyl(p, {F(x)}, {F(z)}, -1.0, {F(SKIN + 3.0)}, {F(0.5 * ESCAPE_D)}));")
        if self.cutaway:
            s.append("solid = max(solid, min(p.x, p.z));     // view only: remove the +x, +z quarter")
        s.append("return solid;")
        return s

    def _lattice_np(self, p, bunny):
        g = self.design
        d = bunny(p)
        skin = np.maximum(d, -(d + SKIN))
        q = p * _K
        gy = np.sin(q[:, 0]) * np.cos(q[:, 1]) + np.sin(q[:, 1]) * np.cos(q[:, 2]) + np.sin(q[:, 2]) * np.cos(q[:, 0])
        tau = TAU_DEEP - TAU_GRADE * np.exp(np.minimum(d + SKIN, 0.0) / GRADE_LEN)
        core = np.maximum((tau - gy) / _GN, d)
        solid = _np_smin(skin, core, FILLET)
        for x, z in g.bosses:
            solid = np.maximum(_np_smin(solid, _prim_np("cyl", (x, z, -1.0, BOSS_H, 0.5 * BOSS_D), p), BOSS_FILLET), d)
        for x, z in g.bosses:
            solid = np.maximum(solid, -_prim_np("cyl", (x, z, -1.0, INSERT_DEPTH, 0.5 * INSERT_D), p))
        for x, z in g.holes:
            solid = np.maximum(solid, -_prim_np("cyl", (x, z, -1.0, SKIN + 3.0, 0.5 * ESCAPE_D), p))
        if self.cutaway:
            solid = np.maximum(solid, np.minimum(p[:, 0], p[:, 2]))
        return solid

    # -- mould and casting -------------------------------------------------------

    def _far_bunny_wgsl(self, name, q):
        F, lo, hi = _f, self._glo, self._ghi
        c, e = 0.5 * (lo + hi), 0.5 * (hi - lo)
        v = lambda a: f"vec3<f32>({F(a[0])}, {F(a[1])}, {F(a[2])})"
        return [f"let {name}c = clamp({q}, {v(lo)}, {v(hi)});",
                f"let {name}n = PFX_in0({name}c);",
                f"let {name} = select({name}n, max({name}n, "
                f"length(max(abs({q} - {v(c)}) - {v(e)}, vec3<f32>(0.0))) + {F(self._gpad)}), "
                f"any({q} != {name}c));"]

    def _mould_wgsl(self):
        F, g, pr = _f, self.design, self.design.prims
        s = ["// The cavity: the scan grown by the shrinkage, plus the machining stock under the base,",
             "// poured upside down (turned 180 deg about x).",
             f"let sp = p / {F(SHRINK)};",
             f"let u = vec3<f32>(sp.x, {F(g.flip_h)} - sp.y, -sp.z);",
             f"let su = u + vec3<f32>(0.0, {F(STOCK)}, 0.0);"]
        s += self._far_bunny_wgsl("b0", "u") + self._far_bunny_wgsl("b1", "su")
        s.append(f"let cav = min(b0, max(b1, u.y - 0.5)) * {F(SHRINK)};")
        s += _group_wgsl("cv", pr["cope"])
        s += _group_wgsl("dv", pr["drag"])
        s += _group_wgsl("seat", pr["seat"])
        s += _group_wgsl("pencil", pr["pencil"])
        s.append("let metal = max(min(cav, cv), -pencil);")
        s.append("let cope_void = max(min(metal, seat), -pencil);")
        lo, hi = g.block_lo, g.block_hi
        c, h = 0.5 * (lo + hi), 0.5 * (hi - lo)
        s.append(f"let block = PFX_box(p - vec3<f32>({F(c[0])}, {F(c[1])}, {F(c[2])}), "
                 f"vec3<f32>({F(h[0])}, {F(h[1])}, {F(h[2])}));")
        if self.part == CASTING:
            s.append(f"return max(min(metal, dv), p.y - {F(g.y_level)});")
            return s
        s += _group_wgsl("keys", pr["keys"])
        if self.part == DRAG:
            s += [f"var d = max(block, p.y - {F(g.y_p)});",
                  "d = max(d, -dv);",
                  "d = min(d, keys);                    // locating cones stand on the parting face"]
        else:
            s += _group_wgsl("boss", pr["boss"])
            s += [f"var d = min(max(block, {F(g.y_p)} - p.y), boss);",
                  "d = max(d, -cope_void);",
                  f"d = max(d, -(keys - {F(KEY_CLEAR)}));        // their sockets"]
            if self.cutaway:
                s.append(f"d = max(d, p.z - {F(self.cut_z)});        // view only: section through the sprue")
        s.append("return d;")
        return s

    def _far_bunny(self, bunny):
        """The bunny field anywhere. Off the import grid, the larger of two lower bounds: the
        value at the nearest point of the grid (projecting onto the grid's box brings a point no
        nearer anything inside it), and the box distance plus the least value on the box.
        MeshObject's own fallback is only the second, with the padding for that least value, so
        it steps down at the grid's edge, which breaks the Lipschitz bound."""
        lo, hi, c, e = self._glo, self._ghi, 0.5 * (self._glo + self._ghi), 0.5 * (self._ghi - self._glo)
        def f(q):
            qc = np.clip(q, lo, hi)
            box = np.linalg.norm(np.maximum(np.abs(q - c) - e, 0.0), axis=1) + self._gpad
            near = bunny(qc)
            return np.where((q != qc).any(axis=1), np.maximum(near, box), near)
        return f

    def _mould_np(self, p, bunny):
        g, pr = self.design, self.design.prims
        cav = cavity_field(self._far_bunny(bunny), flip(p / SHRINK, g.flip_h)) * SHRINK
        pencil = _group_np(pr["pencil"], p)
        metal = np.maximum(np.minimum(cav, _group_np(pr["cope"], p)), -pencil)
        cope_void = np.maximum(np.minimum(metal, _group_np(pr["seat"], p)), -pencil)
        dv = _group_np(pr["drag"], p)
        lo, hi = g.block_lo, g.block_hi
        block = _prim_np("box", tuple(0.5 * (lo + hi)) + tuple(0.5 * (hi - lo)), p)
        if self.part == CASTING:
            return np.maximum(np.minimum(metal, dv), p[:, 1] - g.y_level)
        keys = _group_np(pr["keys"], p)
        if self.part == DRAG:
            d = np.maximum(block, p[:, 1] - g.y_p)
            d = np.maximum(d, -dv)
            return np.minimum(d, keys)
        d = np.minimum(np.maximum(block, g.y_p - p[:, 1]), _group_np(pr["boss"], p))
        d = np.maximum(d, -cope_void)
        d = np.maximum(d, -(keys - KEY_CLEAR))
        if self.cutaway:
            d = np.maximum(d, p[:, 2] - self.cut_z)
        return d

    def _wgsl(self):
        body = self._lattice_wgsl() if self.part == LATTICE else self._mould_wgsl()
        return "\n".join("    " + x for x in body)


# ═══════════════════════════════════════════════════════════════════════════
#  Models: the lattice part against solid, the mould against top pouring
# ═══════════════════════════════════════════════════════════════════════════

def _gyroid_fraction():
    """Solid fraction of {g > tau} against tau, for the homogenised core."""
    u = np.random.default_rng(1).random((400_000, 3)) * 2.0 * math.pi
    g = np.sin(u[:, 0]) * np.cos(u[:, 1]) + np.sin(u[:, 1]) * np.cos(u[:, 2]) + np.sin(u[:, 2]) * np.cos(u[:, 0])
    taus = np.linspace(0.0, 1.5, 61)
    return taus, np.array([(g > t).mean() for t in taus])


def lattice_model(design, h=1.0, homogenised=False):
    """Mass and stiffness of the lattice part against the same bunny solid.

    Mass from the part's own field, whole (or, with `homogenised`, from the
    core's solid fraction).
    Stiffness: each horizontal slice of h is a section; skin voxels carry the
    PA12 modulus, core voxels Gibson-Ashby's C1 rho^2 of it. Bending: a
    cantilever from the base with a unit load at the top, compliance
    sum (H - y)^2 / EI(y) dy about each horizontal axis; compression: sum dy / EA.
    """
    g = design
    B = _bunny_fn(g.bunny)
    ax = [np.arange(g.lo[i] + 0.5 * h, g.hi[i], h) for i in range(3)]
    P = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
    shape = (len(ax[0]), len(ax[1]), len(ax[2]))
    d = B(P)
    inside = d < 0
    taus, phis = _gyroid_fraction()
    tau = TAU_DEEP - TAU_GRADE * np.exp(np.minimum(d + SKIN, 0.0) / GRADE_LEN)
    phi = np.interp(tau, taus, phis)
    skin = d > -(SKIN + 0.25 * FILLET)
    rho = np.where(skin, 1.0, phi) * inside
    E_lat = (np.where(skin, E_PA12, E_PA12 * GA_C1 * phi ** 2) * inside).reshape(shape)
    E_sol = (E_PA12 * inside).reshape(shape)
    if homogenised:
        m_lat = float(rho.sum()) * h ** 3 * RHO_PA12 * 1e-3
    else:
        whole = BunnyPart(LATTICE, g, (0.0, 0.0, 0.0), cutaway=False)
        m_lat = float((whole.local(P) < 0).sum()) * h ** 3 * RHO_PA12 * 1e-3
    m_sol = float(inside.sum()) * h ** 3 * RHO_PA12 * 1e-3

    def stiffness(E):
        H = g.hi[1]
        X, Z = np.meshgrid(ax[0], ax[2], indexing="ij")
        cx = cz = ca = 0.0
        for j, y in enumerate(ax[1]):
            e = E[:, j, :]
            if e.sum() <= 0:
                continue
            xc, zc = (e * X).sum() / e.sum(), (e * Z).sum() / e.sum()
            cx += (H - y) ** 2 / ((e * (X - xc) ** 2).sum() * h * h) * h
            cz += (H - y) ** 2 / ((e * (Z - zc) ** 2).sum() * h * h) * h
            ca += h / (e.sum() * h * h)
        return {"bend_x": 1.0 / cx, "bend_z": 1.0 / cz, "axial": 1.0 / ca}

    k_lat, k_sol = stiffness(E_lat), stiffness(E_sol)
    ratio = {c: k_lat[c] / k_sol[c] for c in k_lat}
    return {"mass_g": m_lat, "solid_mass_g": m_sol, "mass_ratio": m_sol / m_lat,
            "stiffness_ratio": ratio, "specific_ratio": {c: ratio[c] * m_sol / m_lat for c in ratio},
            "density_deep": float(np.interp(TAU_DEEP, taus, phis)),
            "density_skin": float(np.interp(TAU_DEEP - TAU_GRADE, taus, phis))}


def conventional_top_pour(design):
    """The baseline: a block CONV_MARGIN larger than the bunny, poured through
    a sprue onto the highest point of the back. Returns the fall from the
    basin level to the cavity floor under the sprue and the speed it gives."""
    g = design
    s = SHRINK
    B = _bunny_fn(g.bunny)
    peaks = _height_peaks(np.asarray(g.bunny.mesh.vertices))
    ears = peaks[:2]
    back = next(p for p in peaks[2:] if all(math.hypot(p[1] - e[1], p[2] - e[2]) > 30.0 for e in ears))
    y_entry, x, z = back
    ys = np.arange(y_entry - 0.5, -1.0, -0.25)
    d = B(np.stack([np.full_like(ys, x), ys, np.full_like(ys, z)], 1))
    out = np.nonzero(d > 0)[0]
    y_floor = ys[out[0]] if len(out) else 0.0     # first exit going down: the floor the stream lands on
    basin = (g.hi[1] + CONV_MARGIN) * s
    fall = basin - y_floor * s
    return {"sprue_xz": (x * s, z * s), "y_floor": y_floor * s, "basin": basin, "fall_mm": fall,
            "v_entry": math.sqrt(2.0 * G * fall * 1e-3)}


def casting_model(design):
    """Fill, feeding and lift of the printed mould, and the baseline."""
    g = design
    base = conventional_top_pour(g)
    v_gate = g.q_max / (g.a_gates * 1e3)                       # m/s at the highest head
    m_r, v_riser, feed_need = g.riser_modulus, g.riser_volume, g.feed_need
    # Cope lift: projected area of the metal on the parting plane, head over it, metal volume in the cope.
    X, Z = np.meshgrid(g.cax[0] * SHRINK, g.cax[2] * SHRINK, indexing="ij")
    riser_disc = np.hypot(X - g.riser_xz[0], Z - g.riser_xz[1]) <= 0.5 * g.riser_d
    proj = ((g.Dc < 0).any(axis=1) | riser_disc).sum() * (g.h * SHRINK) ** 2
    head = g.y_level - g.y_p
    v_cope_metal = g.v_cavity + v_riser
    lift_n = RHO_AL_LIQ * 1e-6 * G * (proj * head - v_cope_metal)   # kg/mm^3 * m/s^2 * mm^3 = N
    lo, hi = g.block_lo, g.block_hi
    v_cope_box = (hi[0] - lo[0]) * (hi[2] - lo[2]) * (g.cope_top - g.y_p)
    w_cope = RHO_SAND * 1e-3 * (v_cope_box - v_cope_metal) * G * 1e-3      # N
    poured = (g.v_cavity + v_riser) * RHO_AL_LIQ * 1e-3
    return {"v_gate": v_gate, "v_baseline": base["v_entry"], "velocity_ratio": base["v_entry"] / v_gate,
            "baseline": base, "fill_time": g.fill_time, "q_max_cm3s": g.q_max * 1e-3,
            "modulus_cast": g.modulus, "modulus_riser": m_r, "riser_volume": v_riser, "feed_need": feed_need,
            "casting_g": g.v_cast * RHO_AL * 1e-3, "poured_g": poured,
            "lift_n": lift_n, "cope_weight_n": w_cope, "clamp_n": max(0.0, 1.5 * lift_n - w_cope)}


def print_report(design, lat=None, cast=None):
    g = design
    lat = lat or lattice_model(g)
    cast = cast or casting_model(g)
    print("  Lightweight part (SLS PA12) against the same bunny sintered solid:")
    print(f"    mass {lat['mass_g']:.0f} g vs {lat['solid_mass_g']:.0f} g ({lat['mass_ratio']:.1f}x lighter); "
          f"core {100 * lat['density_skin']:.0f}% dense under the skin, {100 * lat['density_deep']:.0f}% deep")
    for c, name in (("bend_x", "bending (x)"), ("bend_z", "bending (z)"), ("axial", "compression")):
        print(f"    {name:12s} {100 * lat['stiffness_ratio'][c]:3.0f}% of solid's stiffness, "
              f"{lat['specific_ratio'][c]:.2f}x per gram")
    print(f"    escape holes 2 x {ESCAPE_D:g} mm; inserts 2 x M4 ({INSERT_D:g} mm x {INSERT_DEPTH:g} mm)")
    b = cast["baseline"]
    print("  Sand mould (A356) against the conventional top-poured block mould:")
    print(f"    metal entering the cavity {cast['v_gate']:.2f} m/s (bottom gated, filtered) vs "
          f"{cast['v_baseline']:.2f} m/s falling {b['fall_mm']:.0f} mm ({cast['velocity_ratio']:.1f}x slower; "
          f"critical {V_CRIT} m/s)")
    print(f"    fill {cast['fill_time']:.1f} s at up to {cast['q_max_cm3s']:.0f} cm^3/s; choke "
          f"{2 * g.r_choke:.1f} mm, sprue top {2 * g.r_sprue_top:.1f} mm, ingates 2 x {GATE_W:g} x {g.gate_l:.1f} mm")
    print(f"    riser {g.riser_d:g} mm, dome-topped in an insulating sleeve ({SLEEVE_T:g} mm wall), on the base face: "
          f"modulus {cast['modulus_riser']:.1f} mm vs casting "
          f"{cast['modulus_cast']:.1f} mm, feeds {cast['riser_volume'] / 1e3:.0f} cm^3 (needs "
          f"{cast['feed_need'] / 1e3:.0f}); baseline unfed")
    print(f"    casting {cast['casting_g']:.0f} g, poured {cast['poured_g']:.0f} g; cope lift "
          f"{cast['lift_n']:.0f} N vs cope weight {cast['cope_weight_n']:.0f} N: clamp {cast['clamp_n']:.0f} N")


# ═══════════════════════════════════════════════════════════════════════════
#  Assembly
# ═══════════════════════════════════════════════════════════════════════════

PART_FILES = {LATTICE: "bunny_lattice.stl", DRAG: "bunny_mould_drag.stl", COPE: "bunny_mould_cope.stl"}
LIFT = 90.0     # mm, the cope lifted off the drag in the view


def build_design(grid_res=128):
    if not os.path.exists(STL_PATH):
        raise FileNotFoundError(f"Mesh file not found: {STL_PATH}")
    # The bunny itself isn't in the scene: the parts evaluate its SDF.
    bunny = MeshObject(mesh_path=STL_PATH, grid_res=grid_res, up_axis='z', place_on_floor=True)
    return Design(bunny)


def layout(g, gap=40.0):
    """World offsets of the parts: lattice, casting, then the mould (drag on
    the plate, cope lifted)."""
    w_lat = g.hi[0] - g.lo[0]
    x_lat = 0.0
    x_cast = x_lat + g.hi[0] + gap - g.block_lo[0]
    x_mould = x_cast + (g.block_hi[0] - g.block_lo[0]) + gap
    y_mould = -g.drag_bot
    return {LATTICE: (x_lat, 0.0, 0.0), CASTING: (x_cast, -g.y_well_bot, 0.0),
            DRAG: (x_mould, y_mould, 0.0), COPE: (x_mould, y_mould + LIFT, 0.0), "width": w_lat}


def build_objects(cutaway=True, design=None):
    g = design or build_design()
    off = layout(g)
    return [
        BunnyPart(LATTICE, g, off[LATTICE], cutaway=cutaway, name="Lattice bunny (SLS PA12)",
                  info={"role": f"{SKIN:g} mm skin, skeletal gyroid core ({CELL:g} mm cell), 2 escape holes, 2 M4 inserts"},
                  **NYLON),
        BunnyPart(CASTING, g, off[CASTING], name="Casting as poured (A356)",
                  info={"role": "Metal in the cavity, riser, vents and gating, poured upside down"}, **ALUMINIUM),
        BunnyPart(DRAG, g, off[DRAG], name="Mould drag",
                  info={"role": "Filter seat, runner, ingates, locating cones"}, **SAND),
        BunnyPart(COPE, g, off[COPE], cutaway=cutaway, name="Mould cope",
                  info={"role": f"Cavity (bunny upside down), sleeved riser, vents, sprue, basin; lifted {LIFT:g} mm"}, **SAND),
    ], g


def build_scene(headless=False, res=(1280, 720), show_controls=True, cutaway=True, design=None):
    objects, g = build_objects(cutaway=cutaway, design=design)
    off = layout(g)
    x0 = off[LATTICE][0] + g.lo[0] - 10.0
    x1 = off[DRAG][0] + g.block_hi[0] + 10.0
    top = off[COPE][1] + g.basin_top + 10.0
    zh = max(g.block_hi[2], -g.block_lo[2]) + 10.0
    bv = BuildVolume(center=[0.5 * (x0 + x1), 0.5 * top, 0.0], size=[x1 - x0, top, 2.0 * zh])
    w = x1 - x0
    camera = Camera(pos=(0.5 * (x0 + x1) + 0.05 * w, 0.62 * w, 1.05 * w),
                    target=(0.5 * (x0 + x1), 0.40 * top, 0.0))
    return Scene(name="Scan to Lattice Part & Sand Mould", res=res, camera=camera, build_volume=bv,
                 theme="Classic", show_controls=show_controls, objects=objects,
                 headless=headless, rt_enabled=False)


def export_parts(scene, out_dir="exports", resolution=256):
    """Marching-cubes each printed part to its own STL. Returns the paths written."""
    os.makedirs(out_dir, exist_ok=True)
    written = []
    printed = [o for o in scene.objects if o.part in PART_FILES]
    for obj in printed:
        for other in scene.objects:
            other.printed = other is obj
        path = os.path.join(out_dir, PART_FILES[obj.part])
        if MarchingCubes.export_sdf_to_stl(scene, path, resolution=resolution, printed_only=True) is not None:
            written.append(path)
    for o in scene.objects:
        o.printed = True
    return written


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--export", action="store_true", help="write each printed part to STL and exit")
    ap.add_argument("--res", type=int, default=320, help="marching-cubes samples along the longest axis")
    ap.add_argument("--render", metavar="PNG", help="path-trace the scene to an image and exit")
    ap.add_argument("--samples", type=int, default=128, help="path-tracing samples per pixel for --render")
    args = ap.parse_args()
    if args.export:
        export_parts(build_scene(headless=True, cutaway=False), resolution=args.res)
    elif args.render:
        scene = build_scene(headless=True, show_controls=False)
        print_report(scene.objects[0].design)
        scene.render_mode = "full"            # glass, metal and bounced light (the window opens in "low")
        scene.save_image(args.render, samples=args.samples)
        print(f"  wrote {args.render}")
    else:
        scene = build_scene()
        print_report(scene.objects[0].design)
        scene.start()
