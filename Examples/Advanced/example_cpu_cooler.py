"""CPU cooler with an optimised variable gyroid lattice.

A 92 mm top-down CPU cooler, printed in AlSi10Mg in one piece: a solid
spreader plate, a gyroid fin block above it, and a 92 mm fan frame on top.
Every 2 mm cell of the fin block has its own solid fraction and gyroid cell
size, and a gradient-based optimiser picks all ~38 000 pairs of them to
minimise the die temperature, for a fixed mass of metal.

    * Spreader (4 mm)   — sits on the CPU. A 16 x 16 mm die under its
                          centre puts `POWER_W` into its underside. Four round
                          pads take the socket's retention screws (`SOCKET`,
                          AM4: 54 x 90 mm), each with an access well through
                          the fins and frame.
    * Fin block (36 mm) — a skeletal gyroid. Solid fraction phi (0.08–0.50)
                          and cell size L (5–10 mm) vary cell by cell.
    * Fan frame (3 mm)  — 92 mm fan, holes on a 82.5 mm square. It closes
                          the top outside the fan's annulus, so the air goes
                          in through the blades and leaves through the sides.

The model (reduced order, not CFD)
----------------------------------
Two coupled linear problems on a 2 mm grid.

Airflow, Darcy flow through the lattice:
    div(kappa grad p) = 0,   kappa = (1 - phi)^3 L^2 / 191  (Kozeny–Carman,
                                     wetted area 6.18/L for a gyroid)
    p = P_fan under the fan's annulus (hub and frame closed), p = 0 at the
    open sides. P_fan is where the fan's curve, P = P_MAX (1 - Q / Q_MAX),
    meets the block's resistance: a denser lattice gets less air overall.
    Local air speed u = kappa |grad p| / mu.

Heat, conduction plus convection to that air:
    div(k grad T) - hA (T - T_air) + Q = 0
    k  = k_solid phi^1.3
    hA = h(u) (6.18 / L) dx^3,   h(u) = H_REF (u / 1 m/s)^0.6

Dense metal conducts well but blocks the air; fine cells have more area but
let less air through. The optimiser has to trade those against each other,
which a rule of thumb can't do.

The optimisation
----------------
Objective: mean die temperature. Gradients for every cell come from the
adjoint method: one extra thermal solve and one extra pressure solve per
iteration, plus one for the fan's operating point, whatever the number
of cells. They pass through the air model,
so making a cell denser is charged for the air it takes from cells
downstream. Updates are projected gradient steps with move limits, with
phi's Lagrange multiplier found by bisection so the mean solid fraction
stays at `MEAN_PHI`. The design is density-filtered (Gaussian, 2 mm), so
it stays smooth enough to print and to ray-march.

The baseline is the best *uniform* gyroid with the same metal: a sweep over
cell size at phi = MEAN_PHI. The optimisation starts from it, and the report
compares the two. The result is cached in the temp directory; `--fresh`
re-runs it (about 15 s, 100 iterations).

Gyroid types: each cell also has weights (planar, cylindrical, spherical)
saying which gyroid it is. The cylindrical and spherical ones are the same
gyroid G(a, b, c) on curvilinear coordinates, (r, N theta, y) about the fan
axis and (rho, N theta, M phi) about the die, so the surface keeps its
topology and only the cells bend: spokes round the fan axis, shells and
meridians round the die. N is a whole number (a seam otherwise), and near
the axis, where the angular cells would shrink below printable size, they
fade to planar. (The optimiser does not choose these yet: the reduced model
gives every type the same permeability and wetted area, so `START_W` sets
them. Between types the blend is of level-set values, which gives a denser
seam where they hand over.)

Turning phi into geometry: the lattice is solid where |G| / |grad G| < tau,
the first-order distance to the gyroid surface, so tau is the wall's
half-thickness in mm and a wall stays the same width where cells stretch.
tau is set cell by cell (`calibrate_tau`) to the phi-quantile of the real
blended field sampled in that cell, so the drawn lattice has the solid
fraction the optimiser chose whatever the blend. A wall is never thinner
than `MIN_WALL`: that floors the solid fraction near 0.3 at 5 mm cells, so
the thinnest cells are heavier than the model's phi says.

Printing: spreader on the bed, no supports. A skeletal gyroid is
self-supporting, and the fan frame sits on its top face.

Fitting a commercial CPU (`--fit`, or `fit_report`): it voxelises the real part and
checks it against Intel LGA1700/1851 (78 x 78 mm holes, 950 g and 25.4 mm
centre of gravity reportedly), LGA1200/115x (75 x 75) and AM4 (54 x 90), from
public sources, not the vendors' own documents. `SOCKET` picks the one the
cooler is built for (AM4):
  * The screw holes are the socket's pattern, at (+-27, +-45): 1 mm inside the
    footprint edge, so each sits in a round pad that stands out past the
    plate, and a 9 mm well is cut through the fins and the frame above it so
    a spring screw can be driven (it notches the frame's edge). The wells are
    14.7 mm from the fan's corner screw holes, so the fan still mounts.
  * 401 g (base 92, fin block 301, frame 8) plus the fan; centre of gravity
    17 mm above the base. No AM4 mass limit was found, so none is checked.
  * Intel's square patterns can't take this layout: their holes land 3.2 mm
    (LGA1700) or 5.3 mm (LGA1200) from the fan's corner screw holes, because
    the 92 mm fan's 82.5 mm square and the CPU's 75-78 mm square lie on the
    same diagonals. Setting `SOCKET` to one of them builds it, and the
    report flags the conflict.
Not checked: the AM4 backplate and standoffs, the spring load (the part has
to carry it through the pads), clearance to RAM, VRM heatsinks and the case
(it is 43 mm tall, 92 x 92 mm), the heat spreader's flatness against the base,
and the die being modelled as a 16 mm square (a real package spreads it).

Closed pockets: blending two gyroids with varying thresholds can pinch off
a void with no route out: it would trap unfused powder and carry no air.
Every build voxelises the part at 0.3 mm on the GPU, labels the voids, and
fills any that can't reach the outside with a solid plug, then re-scans
(`seal_closed_pockets`, a few seconds; the report says how many).

Field plots: every build also writes Renders/cpu_cooler_fields.png. It shows
the air velocity (speed + streamlines), metal temperature and conducted heat
flux (magnitude + heat paths), each as a section through the die and a plan
slice.

Evolution video: `--video` renders Renders/cpu_cooler_evolution.mp4, the
lattice morphing from the best uniform gyroid to the optimum. The optimiser
keeps 40 keyframes (spaced geometrically, since the design moves fastest
early on); consecutive keyframes are blended with easing while the camera
orbits, with a caption and a running chart of die temperature.

Run:
    python Examples/Advanced/example_cpu_cooler.py            # cached design
    python Examples/Advanced/example_cpu_cooler.py --fresh    # re-optimise
    python Examples/Advanced/example_cpu_cooler.py --video    # evolution .mp4
    python Examples/Advanced/example_cpu_cooler.py --fit      # fit against commercial CPU sockets

Needs scipy.
"""

import hashlib
import math
import sys
import tempfile
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import taichi as ti

from fluidform.assets.library import MaterialsLibrary
from fluidform.geometry_object import GeometryObject
from fluidform.infills import (even_periods, gyroid_cylindrical_field, gyroid_planar_field,
                               gyroid_spherical_field)
from fluidform.scene_renderer import BuildVolume, Camera, Scene

# numpy on Apple's Accelerate BLAS raises stale floating-point flags as
# spurious 'encountered in matmul' warnings on finite inputs.
warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)

# ── Design inputs ────────────────────────────────────────────────────────────
POWER_W = 95.0          # CPU package power
DIE = 16.0              # die edge (mm), centred under the spreader
T_AIR = 25.0            # inlet air (°C)
P_MAX = 25.0            # fan curve: static pressure at zero flow (Pa)   — a typical 92 mm fan
Q_MAX = 43.0 / 2118.88  # fan curve: free-air flow (m³/s, 43 CFM)
H_REF = 60.0            # convection coefficient at 1 m/s (W/m²K)
K_SOLID = 0.13          # AlSi10Mg as built, laser powder-bed fused (W/mm·K = 130 W/m·K)
DENSITY = 2.68e-3       # AlSi10Mg (g/mm³)
MU_AIR = 1.8e-5         # Pa·s

HALF = 46.0             # half footprint (mm): 92 mm fan
BASE_T = 4.0            # spreader thickness
FIN_H = 36.0            # fin block height
FRAME_T = 3.0           # fan frame thickness
FAN_HOLE = 41.25        # fan screw holes at (±, ±) this
FAN_HUB_R = 19.0        # fan hub radius (closed)
FAN_TIP_R = 44.0        # blade tip radius

# ── Mounting ─────────────────────────────────────────────────────────────────
# Cooler mounting patterns and limits, from public sources (not the vendors'
# own documents, so check them against the real thermal-mechanical spec before
# cutting metal). None = not found, so not checked. AM5 is left out: sources
# disagree on whether it is AM4's 54 x 90 mm or 66 x 66 mm.
SOCKETS = {
    "LGA1700 / LGA1851": dict(holes=(78.0, 78.0), max_mass_g=950.0, cog_max_mm=25.4,
                              note="max mass and CoG height from a reproduction of Intel's spec table"),
    "LGA1200 / LGA115x": dict(holes=(75.0, 75.0), max_mass_g=None, cog_max_mm=None, note=""),
    "AM4":               dict(holes=(54.0, 90.0), max_mass_g=None, cog_max_mm=None, note=""),
}
SOCKET = "AM4"          # the socket this cooler is built for: sets the screw pattern
# Screw holes at (+-MOUNT_X, +-MOUNT_Z): the socket's pattern, its longer side along z.
MOUNT_X, MOUNT_Z = (0.5 * v for v in sorted(SOCKETS[SOCKET]["holes"]))
MOUNT_HOLE_R = 2.25     # 4.5 mm screw holes (a #6-32 screw is 3.5 mm)
PAD_R = 6.0             # a round pad of base plate round each hole, outside the footprint where it must be
WELL_R = 4.5            # screw access well through the fins and frame: room for a spring (about 7 mm) and a driver

L_FINE, L_COARSE = 5.0, 10.0    # gyroid cell sizes (mm); 2x so the blend stays periodic
START_PHI = 0.50                # the optimiser starts from a dense block (50% infill)
MASS_WEIGHT = 40.0              # objective = die rise (K) + MASS_WEIGHT * fin mass (kg): 1 K per 25 g
PHI_MIN, PHI_MAX = 0.08, 1.0    # allow full range from solid to sparse
# A mass limit, not just a mass weight: sockets cap the cooler's weight (Intel's
# spec table reportedly gives 950 g for LGA1700 / LGA1851, fan included). Set
# MAX_COOLER_G (grams, cooler without its fan) and the optimiser holds to it:
# leave room for the fan (about 100-150 g, an assumption: use your fan's real
# mass) and for what the reduced model doesn't see (the printed fin block comes
# out about 9% heavier than the model's mass). In aluminium the lightest fin block
# (10 mm cells at the 0.5 mm wall floor) is 127 g, 252 g at 5 mm: the cap is easy
# to meet. (In copper it was not: 421 g and 840 g, on a 304 g plate.) Off by default.
MAX_COOLER_G = None             # off by default: see below
BASE_FRAME_G = 335.0            # base plate 304 g + fan frame 30 g, as measured by fit_report
MIN_WALL = 0.5                  # thinnest printable wall (mm)

# Gyroid type blend weights (planar, cylindrical, spherical) - sum to 1
START_W = np.array([1.0, 0.0, 0.0])  # start with pure planar

# Curvilinear gyroids (see fluidform.infills): whole numbers of periods round
# the fan axis. The fine lattice uses N, the coarse one N/2, so N is even and
# g can blend the two. Cells are about L across at the reference radius, and
# narrower inside it, wider outside.
CYL_REF_R = 28.0                       # mm
SPH_AXIS_R = 25.0                      # mm, azimuth reference radius
SPH_REF_R = 30.0                       # mm, polar reference radius
N_CYL = even_periods(CYL_REF_R, L_FINE)           # periods round the axis, cylindrical
N_SPH = even_periods(SPH_AXIS_R, L_FINE)          # periods in azimuth, spherical
M_SPH = 2.0 * math.pi * SPH_REF_R / L_FINE        # periods per radian of polar angle
AXIS_CORE = 8.0                        # mm: the angular types fade to planar between
                                       # AXIS_CORE and 2 * AXIS_CORE of the axis, where
                                       # their cells would shrink below printable size
TRUST = 0.25                           # fraction of the first-order distance to trust (see test: 0.6 tunnels ~7% of rays, 0.25 ~1-4%)
SAMPLES_PER_CELL = 64                  # wall calibration samples per design cell (over a window one period wide)
SOLID_PHI, SOLID_TAU = 0.97, 20.0         # cells at or above this solid fraction are filled (tau in mm)

DX = 2.0                        # grid spacing (mm)
FILTER_SIGMA = 1.0              # density filter (cells)
MAX_ITERATIONS = 600
CONVERGED_K = 0.02              # stop when 15 accepted steps gain less than this (K)
KEYFRAMES = 40                  # designs kept along the way, for the evolution video

# Gyroid properties by type
# Planar: standard gyroid, AREA/L wetted area, KC Kozeny-Carman
# Circular: radial symmetry, similar properties
# Spherical: centered on die, similar properties
# For simplicity, use same AREA and KC for all types (good approximation)
AREA = 6.18                     # gyroid wetted area per volume = AREA / L
EPS_MIN = 0.05                  # residual porosity of a 'solid' cell, for the airflow solve
KC = 191.0                      # Kozeny–Carman: kappa = eps^3 L^2 / KC
U_FROM_DARCY = 1e-3 / MU_AIR    # (mm² · Pa/mm) -> m/s
U0 = 0.05                       # m/s, keeps h(u) smooth at u = 0
Q_OUT = U_FROM_DARCY / (0.5 * DX) * DX * DX * 1e-6   # outflow through a side face per (mm² of kappa · Pa), m³/s


# ── Sparse helpers ───────────────────────────────────────────────────────────
def _faces(shape):
    """Index pairs (a, b) of every interior face of a C-ordered grid."""
    idx = np.arange(int(np.prod(shape))).reshape(shape)
    a = [idx[:-1].ravel(), idx[:, :-1].ravel(), idx[:, :, :-1].ravel()]
    b = [idx[1:].ravel(), idx[:, 1:].ravel(), idx[:, :, 1:].ravel()]
    return np.concatenate(a), np.concatenate(b)


def _grad_ops(shape, dx):
    """Sparse d/dx, d/dy, d/dz matching np.gradient (one-sided at the ends)."""
    import scipy.sparse as sp

    def d1(n):
        m = sp.lil_matrix((n, n))
        m[0, 0], m[0, 1] = -1.0 / dx, 1.0 / dx
        m[n - 1, n - 2], m[n - 1, n - 1] = -1.0 / dx, 1.0 / dx
        for i in range(1, n - 1):
            m[i, i - 1], m[i, i + 1] = -0.5 / dx, 0.5 / dx
        return m.tocsr()

    eye = [sp.identity(n, format="csr") for n in shape]
    return (sp.kron(sp.kron(d1(shape[0]), eye[1]), eye[2]).tocsr(),
            sp.kron(sp.kron(eye[0], d1(shape[1])), eye[2]).tocsr(),
            sp.kron(sp.kron(eye[0], eye[1]), d1(shape[2])).tocsr())


def _harmonic(ka, kb):
    """Harmonic-mean face conductance and its partials."""
    s = ka + kb + 1e-30
    return 2.0 * ka * kb / s, 2.0 * kb * kb / (s * s), 2.0 * ka * ka / (s * s)


def _laplacian(n, a, b, G, diag):
    import scipy.sparse as sp
    rows = np.concatenate([a, b, a, b])
    cols = np.concatenate([b, a, a, b])
    vals = np.concatenate([-G, -G, G, G])
    return sp.csr_matrix((vals, (rows, cols)), shape=(n, n)) + sp.diags(diag)


def _solve(A, b, x0=None):
    import scipy.sparse as sp
    from scipy.sparse.linalg import cg
    if x0 is not None and not np.all(np.isfinite(x0)):
        x0 = None               # a bad solve must not poison the next one through its warm start
    x, info = cg(A, b, x0=x0, rtol=1e-11, maxiter=6000, M=sp.diags(1.0 / A.diagonal()))
    if info != 0:
        print(f"[cooler] warning: CG stopped early (info={info})")
    return x


def _smoothstep(a, b, x):
    s = np.clip((x - a) / (b - a), 0.0, 1.0)
    return s * s * (3.0 - 2.0 * s)


# ── Physics + adjoint ────────────────────────────────────────────────────────
@dataclass
class Evaluation:
    J: float                 # mean die temperature rise (K)
    t_die: float             # hottest spreader cell (°C)
    r_th: float              # (t_die - T_air) / P (K/W)
    cfm: float               # airflow through the block
    u: np.ndarray            # air speed per fin cell (m/s)
    T: np.ndarray            # temperature, full grid (°C)
    dphi: np.ndarray = None  # dJ/dphi per fin cell
    dg: np.ndarray = None    # dJ/dg per fin cell
    dw: np.ndarray = None    # dJ/dw per fin cell (3 weights)
    p: np.ndarray = None     # air pressure per fin cell (Pa)
    kap: np.ndarray = None   # permeability per fin cell (mm²)
    k: np.ndarray = None     # conductivity, full grid (W/mm·K)


def _stretch_basis(shape):
    """Effective cell-size stretch of each gyroid type at every fin cell: (Nf, 3) for
    [planar, cylindrical, spherical].

    A curvilinear gyroid has one cell dimension that grows with radius (the azimuthal
    cell is 2 pi r / N wide) while the others stay L, so its cells are bigger or smaller
    than a planar gyroid's by s = (product of the three cell widths / L^3)^(1/3). To
    first order a lattice then behaves like a planar one of cell size L * s: wetted area
    ~ 1 / s, permeability ~ s^2. Checked against voxelised lattices in an annular sector
    at equal solid fraction: cylindrical predicted 0.97 / 1.06 (area / K), measured
    0.97 / 1.01; spherical predicted 0.87 / 1.36, measured 0.85 / 1.37. It is isotropic
    (the directional permeability differs by only 10-15%) and, like the field, fades to
    planar within AXIS_CORE .. 2 AXIS_CORE of the fan axis.
    """
    nx, ny, nz = shape
    ii, jj, kk = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    x, z = (ii.ravel() + 0.5) * DX - HALF, (kk.ravel() + 0.5) * DX - HALF
    y = BASE_T + (jj.ravel() + 0.5) * DX
    r = np.maximum(np.hypot(x, z), AXIS_FLOOR)
    rho = np.sqrt(r ** 2 + y ** 2)
    t = np.clip((r - AXIS_CORE) / AXIS_CORE, 0.0, 1.0)
    fade = t * t * (3.0 - 2.0 * t)
    s_cyl = (2.0 * math.pi * r / (N_CYL * L_FINE)) ** (1.0 / 3.0)
    s_sph = ((2.0 * math.pi * r / (N_SPH * L_FINE)) * (2.0 * math.pi * rho / (M_SPH * L_FINE))) ** (1.0 / 3.0)
    return np.stack([np.ones_like(r), 1.0 + fade * (s_cyl - 1.0), 1.0 + fade * (s_sph - 1.0)], axis=1)


class CoolerPhysics:
    """Darcy airflow + conduction/convection, with adjoint gradients.

    The full grid (spreader + fin block) carries heat; the fin grid carries
    air and the design. Arrays are C-ordered (x, y, z), y up.
    """

    def __init__(self):
        self.nx = self.nz = int(round(2 * HALF / DX))
        self.nb = int(round(BASE_T / DX))
        self.nf = int(round(FIN_H / DX))
        self.full = (self.nx, self.nb + self.nf, self.nz)
        self.fin = (self.nx, self.nf, self.nz)
        self.N, self.Nf = int(np.prod(self.full)), int(np.prod(self.fin))
        idx = np.arange(self.N).reshape(self.full)
        self.fin_ids = idx[:, self.nb:, :].ravel()

        c = (np.arange(self.nx) + 0.5) * DX - HALF
        X, Z = np.meshgrid(c, c, indexing="ij")
        r = np.hypot(X, Z)

        # Heat input: the die, on the spreader's bottom layer.
        die = (np.abs(X) < DIE / 2) & (np.abs(Z) < DIE / 2)
        Q = np.zeros(self.full)
        Q[:, 0, :][die] = POWER_W / die.sum()
        self.Q = Q.ravel()
        cvec = np.zeros(self.full)
        cvec[:, 0, :][die] = 1.0 / die.sum()
        self.c = cvec.ravel()
        self.die_mask = cvec.ravel() > 0

        # Air boundaries on the fin grid: inlet under the fan annulus (top
        # layer), outlet through the four open sides (one count per face).
        w_in = np.zeros(self.fin)
        w_in[:, -1, :] = _smoothstep(FAN_HUB_R - 2, FAN_HUB_R + 2, r) * (1 - _smoothstep(FAN_TIP_R - 2, FAN_TIP_R + 2, r))
        n_out = np.zeros(self.fin)
        n_out[0] += 1
        n_out[-1] += 1
        n_out[:, :, 0] += 1
        n_out[:, :, -1] += 1
        self.w_in, self.n_out = w_in.ravel(), n_out.ravel()

        self.aT, self.bT = _faces(self.full)
        self.aP, self.bP = _faces(self.fin)
        self.Gx, self.Gy, self.Gz = _grad_ops(self.fin, DX)
        self._warm = {}
        self.S = _stretch_basis(self.fin)

    def type_stretch(self, w):
        """Effective cell-size stretch per cell for type weights w (Nf, 3)."""
        return (np.asarray(w) * self.S).sum(axis=1)

    def evaluate(self, phi, g, w=None, gradient=False) -> Evaluation:
        """phi, g, w: flat arrays over the fin grid.
        w: shape (Nf, 3) - weights for [planar, circular, spherical], sum to 1.
           If None, uses pure planar (backward compatible).
        """
        # Gyroid type weights. The types differ in how their cells stretch (see
        # _stretch_basis), which acts as an effective cell size: L = L(g) * stretch.
        if w is None:
            w = np.tile(np.array([1.0, 0.0, 0.0]), (self.Nf, 1))
        stretch = self.type_stretch(w)          # not `s`: that is the fan's operating pressure below
        L_g = L_FINE + (L_COARSE - L_FINE) * g
        L = L_g * stretch
        # A fully solid cell still gets a sliver of porosity: with none, a solid
        # trunk leaves the pressure matrix singular (pure-Neumann cells) and the
        # solve returns NaN.
        eps = np.maximum(1.0 - phi, EPS_MIN)
        kap = eps ** 3 * L * L / KC
        k = np.full(self.N, K_SOLID)
        k[self.fin_ids] = K_SOLID * phi ** 1.3

        # Airflow. Flow is linear in the fan pressure, so solve at 1 Pa (p1),
        # read off the block's flow per pascal (Q1) and put the fan where its
        # linear curve P = P_MAX (1 - Q / Q_MAX) meets the block's.
        Gp, dGpa, dGpb = _harmonic(kap[self.aP], kap[self.bP])
        bnd = 2.0 * DX * (self.w_in + self.n_out)
        A_p = _laplacian(self.Nf, self.aP, self.bP, Gp * DX, bnd * kap)
        p1 = _solve(A_p, 2.0 * DX * kap * self.w_in, self._warm.get("p1"))
        qvec = Q_OUT * kap * self.n_out          # outflow per cell = qvec * p (m³/s)
        Q1 = float(qvec @ p1)
        s = P_MAX / (1.0 + P_MAX * Q1 / Q_MAX)    # operating pressure (Pa)
        p = s * p1
        gx, gy, gz = self.Gx @ p, self.Gy @ p, self.Gz @ p
        n = np.sqrt(gx * gx + gy * gy + gz * gz + 1e-12)
        u = U_FROM_DARCY * kap * n

        # Heat.
        h = H_REF * ((u + U0) / 1.0) ** 0.6
        hA = h * 1e-6 * (AREA / L) * DX ** 3
        hA_full = np.zeros(self.N)
        hA_full[self.fin_ids] = hA
        GT, dGTa, dGTb = _harmonic(k[self.aT], k[self.bT])
        A_T = _laplacian(self.N, self.aT, self.bT, GT * DX, hA_full)
        dT = _solve(A_T, self.Q, self._warm.get("T"))
        self._warm.update(p1=p1, T=dT)

        ev = Evaluation(J=float(self.c @ dT), t_die=float(dT.reshape(self.full)[:, : self.nb].max()) + T_AIR,
                        r_th=0.0, cfm=s * Q1 * 2118.88, u=u,
                        T=(dT + T_AIR).reshape(self.full))
        ev.r_th = (ev.t_die - T_AIR) / POWER_W
        ev.p, ev.kap, ev.k = p, kap, k
        if not gradient:
            return ev

        # Thermal adjoint: A_T lam = c  (A_T is symmetric).
        lam = _solve(A_T, self.c, self._warm.get("lam"))
        dl = (lam[self.bT] - lam[self.aT]) * (dT[self.bT] - dT[self.aT]) * DX
        dJ_dk = -(np.bincount(self.aT, dGTa * dl, self.N) + np.bincount(self.bT, dGTb * dl, self.N))[self.fin_ids]
        dJ_dhA = -(lam * dT)[self.fin_ids]
        dJ_du = dJ_dhA * hA * 0.6 / (u + U0)
        dJ_dL = -dJ_dhA * hA / L

        # Pressure adjoint: A_p mu = dJ/dp, through u = c kap |grad p|.
        v = dJ_du * U_FROM_DARCY * kap / n
        rhs = self.Gx.T @ (v * gx) + self.Gy.T @ (v * gy) + self.Gz.T @ (v * gz)
        mu = _solve(A_p, rhs, self._warm.get("mu"))
        self._warm.update(lam=lam, mu=mu)
        dm = (mu[self.bP] - mu[self.aP]) * (p[self.bP] - p[self.aP]) * DX
        dJ_dkap = (dJ_du * U_FROM_DARCY * n
                   - (np.bincount(self.aP, dGpa * dm, self.Nf) + np.bincount(self.bP, dGpb * dm, self.Nf))
                   - mu * 2.0 * DX * ((self.w_in + self.n_out) * p - self.w_in * s))

        # Through the fan's operating point: p = s p1, s = s(Q1(kappa)).
        # Q1 needs its own adjoint, A_p nu = dQ1/dp1.
        nu = _solve(A_p, qvec, self._warm.get("nu"))
        self._warm.update(nu=nu)
        dn = (nu[self.bP] - nu[self.aP]) * (p1[self.bP] - p1[self.aP]) * DX
        dQ1 = (Q_OUT * self.n_out * p1
               - (np.bincount(self.aP, dGpa * dn, self.Nf) + np.bincount(self.bP, dGpb * dn, self.Nf))
               - nu * 2.0 * DX * ((self.w_in + self.n_out) * p1 - self.w_in))
        dJ_dkap += float(rhs @ p1) * (-s * s / Q_MAX) * dQ1

        ev.dphi = dJ_dk * 1.3 * K_SOLID * phi ** 0.3 + dJ_dkap * (-3.0 * eps * eps * L * L / KC)
        # dJ/dL_eff, where L_eff = L(g) * s(w): through the wetted area (hA ~ 1/L) and the
        # permeability (kappa ~ L^2). Then g moves L(g), and each type weight moves s.
        dJ_dLeff = dJ_dL + dJ_dkap * 2.0 * kap / L
        ev.dg = dJ_dLeff * stretch * (L_COARSE - L_FINE)
        ev.dw = dJ_dLeff[:, None] * L_g[:, None] * self.S
        return ev


# ── Optimiser ────────────────────────────────────────────────────────────────
def _filter(x, shape):
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(x.reshape(shape), FILTER_SIGMA, mode="reflect").ravel()


def _phi_floor(g, s=None):
    """Lowest solid fraction a cell can really have: the walls can't be thinner
    than MIN_WALL, and a gyroid's wall area per volume is AREA / 2 / L, so
    phi >= AREA * (MIN_WALL / 2) / L (0.31 at 5 mm cells, 0.15 at 10 mm).
    Without this the optimiser thinks sparse cells are cheap and the part
    comes out about 2.5 times heavier than its model says."""
    L = (L_FINE + (L_COARSE - L_FINE) * np.asarray(g)) * (1.0 if s is None else s)
    return AREA * 0.5 * MIN_WALL / L


def _effective_phi(phi, g, s=None):
    """phi as it will actually print: raised to the floor for its cell size (s: the
    gyroid type's effective cell-size stretch, if any)."""
    return np.maximum(phi, _phi_floor(g, s))


def _enforce_mass_cap(xphi, xg, shape, fin_cap_kg, s=None):
    """(xphi, xg, effective phi) after taking the least material off that keeps
    the fin block under its mass cap. First thin the walls (lower xphi); once phi
    is at its min-wall floor, coarsen the cells (raise xg), since the floor falls
    as 1 / cell size. Each is a bisection on one shift, with the density filter
    and the floor inside it, so the mass measured is the mass that prints. If
    even the coarsest cells at the floor are too heavy, returns that and the
    caller says the cap can't be met."""
    def build(lam, mu):
        gx = np.clip(xg + mu, 0.0, 1.0)
        phi = _effective_phi(_filter(np.clip(xphi + lam, PHI_MIN, PHI_MAX), shape), _filter(gx, shape), s)
        return gx, phi

    def heavy(lam, mu):
        return _fin_mass_kg(build(lam, mu)[1]) > fin_cap_kg

    if not heavy(0.0, 0.0):
        return xphi, *build(0.0, 0.0)
    if not heavy(-1.0, 0.0):                              # stage 1: thin the walls
        lo, hi = -1.0, 0.0
        for _ in range(25):
            mid = 0.5 * (lo + hi)
            lo, hi = (lo, mid) if heavy(mid, 0.0) else (mid, hi)
        return (np.clip(xphi + lo, PHI_MIN, PHI_MAX), *build(lo, 0.0))
    xp = np.clip(xphi - 1.0, PHI_MIN, PHI_MAX)             # stage 2: phi is at its floor; coarsen
    if heavy(-1.0, 1.0):
        return xp, *build(-1.0, 1.0)
    lo, hi = 0.0, 1.0
    for _ in range(25):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if heavy(-1.0, mid) else (lo, mid)
    return xp, *build(-1.0, hi)


def _fin_mass_kg(phi):
    return float(phi.sum()) * DX ** 3 * DENSITY * 1e-3


def _best_uniform(model, phi_value, label):
    """Best uniform gyroid (over cell size) at one solid fraction."""
    best = None
    for g in np.linspace(0.0, 1.0, 6):
        if _phi_floor(g) > phi_value + 1e-9 and g < 1.0:
            continue            # walls this thin can't be printed at this cell size
        w = np.tile([1.0, 0.0, 0.0], (model.Nf, 1))          # the baseline is always planar
        ev = model.evaluate(np.full(model.Nf, phi_value), np.full(model.Nf, g), w)
        if best is None or ev.J < best[1].J:
            best = (g, ev)
    g, ev = best
    print(f"[cooler] best uniform ({label}): phi {phi_value:.3f}, L {L_FINE + (L_COARSE - L_FINE) * g:.1f} mm, "
          f"die {ev.t_die:.1f} °C, R_th {ev.r_th:.3f} K/W, fin {1e3 * _fin_mass_kg(np.full(model.Nf, phi_value)):.0f} g")
    return g, ev


def optimise(model: CoolerPhysics, freeze_w=False, start_w=None):
    """Minimise die rise (K) + MASS_WEIGHT (K/kg) * fin mass (kg).
    
    The optimiser decides how much metal is worth it. Comparison baseline is
    the best uniform gyroid at the optimiser's final mass.

    The gyroid type weights w move too (the model sees them as an effective cell
    size), unless freeze_w; start_w sets where they start (default START_W).
    """
    shape = model.fin
    dmass = DX ** 3 * DENSITY * 1e-3 * MASS_WEIGHT          # d(objective)/d(phi), per cell

    fin_cap_kg = None
    if MAX_COOLER_G is not None:
        fin_cap_kg = (MAX_COOLER_G - BASE_FRAME_G) * 1e-3
        floor_kg = _fin_mass_kg(_phi_floor(np.ones(model.Nf)))
        print(f"[cooler] mass cap: {MAX_COOLER_G:.0f} g cooler, so at most {1e3 * fin_cap_kg:.0f} g of fin block "
              f"(the lightest it can be, 10 mm cells at {MIN_WALL} mm walls, is {1e3 * floor_kg:.0f} g)")
        if fin_cap_kg < floor_kg:
            print("[cooler] WARNING: that cap can't be met; the design will be the lightest the walls allow")
    g0, start = _best_uniform(model, START_PHI, "start")
    xphi = np.full(model.Nf, START_PHI)
    xg = np.full(model.Nf, g0)
    xw = np.tile(START_W if start_w is None else np.asarray(start_w, float), (model.Nf, 1))
    phi, g = _filter(xphi, shape), _filter(xg, shape)
    w = np.array([_filter(xw[:, i], shape) for i in range(3)]).T  # (Nf, 3)
    # Normalize weights to sum to 1
    w_sum = w.sum(axis=1, keepdims=True)
    w = w / (w_sum + 1e-12)
    phi = _effective_phi(phi, g, model.type_stretch(w))
    if fin_cap_kg is not None and _fin_mass_kg(phi) > fin_cap_kg:
        # Start feasible. Otherwise the first step, which must drop the mass to the cap and
        # so costs temperature, can score worse than the heavy start and be rejected every
        # time, and the optimiser never leaves a design that breaks the cap.
        xphi, xg, phi = _enforce_mass_cap(xphi, xg, shape, fin_cap_kg, model.type_stretch(w))
        g = _filter(xg, shape)

    ev = model.evaluate(phi, g, w, gradient=True)
    F = ev.J + MASS_WEIGHT * _fin_mass_kg(phi)
    record = lambda it: (it, phi.astype(np.float16), g.astype(np.float16), w.astype(np.float16), ev.t_die, ev.r_th, _fin_mass_kg(phi), F)
    history = [record(0)]
    move = 0.06
    it = 0
    for it in range(1, MAX_ITERATIONS + 1):
        # Chain through the (symmetric) density filter.
        sphi, sg = _filter(ev.dphi + dmass, shape), _filter(ev.dg, shape)
        step_phi = move * sphi / (np.abs(sphi).max() + 1e-30)
        step_g = move * sg / (np.abs(sg).max() + 1e-30)
        
        # The type weights follow dJ/dw (the effective-cell-size gradient), projected on the simplex.
        sw = np.zeros_like(xw)
        for i in range(3):
            sw[:, i] = _filter(ev.dw[:, i], shape)
        step_w = 0.02 * sw / (np.abs(sw).max() + 1e-30)
        if freeze_w:
            step_w = 0.0 * step_w

        xphi_new = np.clip(xphi - step_phi, PHI_MIN, PHI_MAX)
        xg_new = np.clip(xg - 4.0 * step_g, 0.0, 1.0)
        xw_new = xw - step_w
        # Project to simplex (weights sum to 1, non-negative)
        xw_new = np.maximum(xw_new, 0)
        xw_sum = xw_new.sum(axis=1, keepdims=True)
        xw_new = xw_new / (xw_sum + 1e-12)
        w_new = np.array([_filter(xw_new[:, i], shape) for i in range(3)]).T
        w_sum = w_new.sum(axis=1, keepdims=True)
        w_new = w_new / (w_sum + 1e-12)
        s_new = model.type_stretch(w_new)

        if fin_cap_kg is not None:
            xphi_new, xg_new, phi_new = _enforce_mass_cap(xphi_new, xg_new, shape, fin_cap_kg, s_new)
            g_new = _filter(xg_new, shape)
        else:
            phi_new, g_new = _filter(xphi_new, shape), _filter(xg_new, shape)
            phi_new = _effective_phi(phi_new, g_new, s_new)

        trial = model.evaluate(phi_new, g_new, w_new, gradient=True)
        F_new = trial.J + MASS_WEIGHT * _fin_mass_kg(phi_new)
        if F_new < F:
            xphi, xg, xw = xphi_new, xg_new, xw_new
            phi, g, w = phi_new, g_new, w_new
            ev, F = trial, F_new
            move = min(move * 1.15, 0.12)
            history.append(record(it))
            if it % 10 == 0 or it == 1:
                w_planar, w_circular, w_spherical = w.mean(axis=0)
                print(f"[cooler] iter {it:3d}: die {ev.t_die:5.2f} °C  fin {1e3 * _fin_mass_kg(phi):4.0f} g  "
                      f"objective {F:6.3f}  {ev.cfm:4.1f} CFM  move {move:.3f}  "
                      f"w={w_planar:.2f}/{w_circular:.2f}/{w_spherical:.2f}")
            # Converged: the last 15 accepted steps together gained < CONVERGED_K.
            # history = (it, phi, g, w, t_die, r_th, mass, F): index 7 is the objective.
            if len(history) > 15 and history[-16][7] - F < CONVERGED_K:
                print(f"[cooler] converged at iteration {it} "
                      f"(last 15 steps gained {history[-16][7] - F:.3f} K of objective)")
                break
        else:
            move *= 0.5
            if move < 1e-3:
                print(f"[cooler] converged at iteration {it} (no improving step left)")
                break
    else:
        print(f"[cooler] stopped at MAX_ITERATIONS = {MAX_ITERATIONS} before converging")

    # Baseline: best uniform gyroid at the optimiser's FINAL mean phi
    final_phi_mean = float(phi.mean())
    g_base, baseline = _best_uniform(model, final_phi_mean, f"baseline (phi={final_phi_mean:.3f})")
    final_mass_kg = _fin_mass_kg(phi)
    w_planar, w_circular, w_spherical = w.mean(axis=0)
    print(f"[cooler] optimised: die {ev.t_die:.1f} °C, fin {1e3 * final_mass_kg:.0f} g "
          f"(start {1e3 * _fin_mass_kg(np.full(model.Nf, START_PHI)):.0f} g); "
          f"R_th {ev.r_th:.3f} K/W vs {baseline.r_th:.3f} best uniform at same mass "
          f"({100 * (baseline.r_th - ev.r_th) / baseline.r_th:+.1f}%); "
          f"phi {phi.min():.2f}–{phi.max():.2f}, L {L_FINE + 5 * g.min():.1f}–{L_FINE + 5 * g.max():.1f} mm, "
          f"w={w_planar:.2f}/{w_circular:.2f}/{w_spherical:.2f}")
    # Keyframes for the video: geometrically spaced, since the design moves
    # fastest early on, always including the start and the optimum.
    pick = np.unique(np.round(np.geomspace(1, len(history), KEYFRAMES)).astype(int) - 1)
    keys = [history[i] for i in pick]
    frames = dict(iters=np.array([k[0] for k in keys]), phi=np.stack([k[1] for k in keys]),
                  g=np.stack([k[2] for k in keys]), w=np.stack([k[3] for k in keys]),
                  t_die=np.array([k[4] for k in keys]), r_th=np.array([k[5] for k in keys]),
                  mass=np.array([k[6] for k in keys]),
                  all_t_die=np.array([h[4] for h in history]), all_iters=np.array([h[0] for h in history]),
                  all_mass=np.array([h[6] for h in history]))
    return phi, g, w, ev, baseline, frames, final_mass_kg


def _cache_path():
    names = [k for k, v in globals().items() if k.isupper() and isinstance(v, (int, float))]
    # Key on the inputs and the code that computes the design, not the whole
    # file, so editing the geometry or the plots doesn't force a re-run.
    src = Path(__file__).read_text()
    physics = src[src.index("# ── Sparse helpers"):src.index("# ── Gyroid: wall calibration")]
    key = repr(sorted((k, globals()[k]) for k in names)) + repr(list(START_W)) + physics
    return Path(tempfile.gettempdir()) / f"fluidform_cpu_cooler_{hashlib.sha1(key.encode()).hexdigest()[:12]}.npz"


_SUMMARY = ("t_die", "r_th", "cfm", "base_t_die", "base_r_th", "base_cfm", "base_mass")


def design(fresh=False):
    """Run (or load) the optimisation. Returns the model, fin-grid phi, g, w,
    a summary dict, and the keyframes of the evolution (see optimise)."""
    model = CoolerPhysics()
    path = _cache_path()
    if path.exists() and not fresh:
        d = np.load(path)
        # Check if cache has w field (new format)
        if "w" in d and "f_w" in d.files:
            print(f"[cooler] loaded optimised design from {path.name} (--fresh to re-run)")
            summary = {k: float(d[k]) for k in _SUMMARY}
            frames = {k[2:]: d[k] for k in d.files if k.startswith("f_")}
            return model, d["phi"], d["g"], d["w"], summary, frames
        else:
            print(f"[cooler] cache format outdated, re-optimising (--fresh to re-run)")
    phi, g, w, ev, base, frames, final_mass_kg = optimise(model)
    summary = dict(t_die=ev.t_die, r_th=ev.r_th, cfm=ev.cfm,
                   base_t_die=base.t_die, base_r_th=base.r_th, base_cfm=base.cfm,
                   base_mass=final_mass_kg)
    np.savez(path, phi=phi, g=g, w=w, **summary, **{f"f_{k}": v for k, v in frames.items()})
    return model, phi, g, w, summary, frames


# ── Gyroid: wall calibration ─────────────────────────────────────────────────
# The lattice is solid where |G| / |grad G| < tau: the first-order distance to
# the gyroid surface, so tau is the wall's half-thickness in mm. The solid
# fraction that gives depends on which gyroid types are blended and how their
# cells stretch, so there is no closed-form table (the old one was planar
# only). Instead tau is set cell by cell to the phi-quantile of the actual
# field sampled inside that cell: the drawn lattice has the solid fraction
# the optimiser asked for, whatever the blend. numpy mirrors the GPU field.
def _abc_np(a, b, c):
    sa, ca, sb, cb, sc, cc = np.sin(a), np.cos(a), np.sin(b), np.cos(b), np.sin(c), np.cos(c)
    return sa * cb + sb * cc + sc * ca, ca * cb - sc * sa, cb * cc - sa * sb, cc * ca - sb * sc


def _planar_np(P, f):
    G, ga, gb, gc = _abc_np(P[:, 0] * f, P[:, 1] * f, P[:, 2] * f)
    return G, f * np.sqrt(ga * ga + gb * gb + gc * gc)


def _cylindrical_np(P, f, n_theta, floor):
    r = np.hypot(P[:, 0], P[:, 2])
    G, ga, gb, gc = _abc_np(r * f, n_theta * np.arctan2(P[:, 2], P[:, 0]), P[:, 1] * f)
    gt = n_theta / np.maximum(r, floor)
    return G, np.sqrt((ga * f) ** 2 + (gb * gt) ** 2 + (gc * f) ** 2)


def _spherical_np(P, f, n_theta, m_phi, floor):
    d_axis = np.hypot(P[:, 0], P[:, 2])
    rho = np.sqrt(d_axis ** 2 + P[:, 1] ** 2) + 1e-6
    G, ga, gb, gc = _abc_np(rho * f, n_theta * np.arctan2(P[:, 2], P[:, 0]), m_phi * np.arctan2(d_axis, P[:, 1]))
    gt, gp = n_theta / np.maximum(d_axis, floor), m_phi / rho
    return G, np.sqrt((ga * f) ** 2 + (gb * gt) ** 2 + (gc * gp) ** 2)


AXIS_FLOOR = 0.25 * L_FINE

# The blend weight beta(g). The lattice is (1 - beta) * fine + beta * coarse, and the model
# says the cell size is L = L_FINE + (L_COARSE - L_FINE) * g. Blending the two fields does
# NOT behave like that with beta = g: measured on the real lattice at equal solid fraction,
# the wetted area stays at the fine value until g ~ 0.3, falls between 0.4 and 0.8, and is
# at the coarse value from ~0.85, so g did nothing on 0-0.3 and 0.85-1 and the model's
# L(g) was wrong in between by up to 2x. These nodes are the beta that makes the measured
# wetted area fall as L_FINE / L(g) = 1 / (1 + g), so g does what the model says
# (CaseStudies/cpu-cooler/tools/measure_gyroid_type_geometry.py, then invert the area curve).
G_NODES = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
BETA_NODES = (0.0, 0.426, 0.491, 0.535, 0.571, 0.602, 0.639, 0.671, 0.701, 0.771, 1.0)


def blend_weight(g):
    """Weight of the coarse gyroid in the blend, for the control variable g (numpy)."""
    return np.interp(g, G_NODES, BETA_NODES)

GRAD_FLOOR = 0.25 * (2.0 * math.pi / L_FINE)      # |grad G| is never trusted below this (rad/mm)


def _field_np(P, wp, wc, ws, g):
    """numpy mirror of the GPU's _lattice_field: (G, |grad G|) at points P."""
    t = np.clip((np.hypot(P[:, 0], P[:, 2]) - AXIS_CORE) / AXIS_CORE, 0.0, 1.0)
    fade = t * t * (3.0 - 2.0 * t)
    wc_e, ws_e = wc * fade, ws * fade
    wp_e = wp + (wc - wc_e) + (ws - ws_e)
    out = []
    for f, k in ((2.0 * math.pi / L_FINE, 1.0), (2.0 * math.pi / L_COARSE, 0.5)):
        val, grad = np.zeros(len(P)), np.zeros(len(P))
        for wt, fn in ((wp_e, lambda: _planar_np(P, f)),
                       (wc_e, lambda: _cylindrical_np(P, f, N_CYL * k, AXIS_FLOOR)),
                       (ws_e, lambda: _spherical_np(P, f, N_SPH * k, M_SPH * k, AXIS_FLOOR))):
            if np.any(wt > 1e-6):
                v, gr = fn()
                val += wt * v
                grad += wt * gr
        out.append((val, grad))
    (vf, gf), (vc, gc) = out
    g = blend_weight(g)
    return (1.0 - g) * vf + g * vc, (1.0 - g) * gf + g * gc


def _halton(n, dims=3):
    primes, out = (2, 3, 5)[:dims], np.zeros((n, dims))
    for d, b in enumerate(primes):
        for i in range(n):
            f, x, k = 1.0, 0.0, i + 1
            while k:
                f /= b
                x += f * (k % b)
                k //= b
            out[i, d] = x
    return out


def calibrate_tau(phi, g, w, shape, samples=SAMPLES_PER_CELL):
    """Wall half-thickness tau (mm) per design cell: the phi-quantile of the
    first-order surface distance |G| / |grad G| over `samples` points in the
    cell. Smoothed one cell, floored at MIN_WALL / 2."""
    from scipy.ndimage import gaussian_filter
    nx, ny, nz = shape
    phi, g = np.asarray(phi, np.float64).ravel(), np.asarray(g, np.float64).ravel()
    w = np.asarray(w, np.float64).reshape(-1, 3)
    ii, jj, kk = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    centre = np.stack([(ii.ravel() + 0.5) * DX - HALF, BASE_T + (jj.ravel() + 0.5) * DX,
                       (kk.ravel() + 0.5) * DX - HALF], axis=1)
    # Sample a window at least one gyroid period wide, not just the 2 mm cell: a 10 mm
    # period spans five cells, and a cell that sits in a channel centre would otherwise
    # ask for its solid fraction where there is no wall to thicken, and over-thicken.
    # (The coarse part of the blend has period L_COARSE once its weight is past ~0.3.) Curvilinear
    # types stretch the cell, so the window does too.
    unit = _halton(samples) - 0.5
    stretch = np.maximum(1.0, (w * _stretch_basis(shape)).sum(axis=1))
    win = np.maximum(DX, (L_FINE + (L_COARSE - L_FINE) * np.minimum(1.0, blend_weight(g) / 0.35)) * stretch)
    tau = np.empty(phi.size)
    step = 3000
    for a in range(0, phi.size, step):
        sl = slice(a, a + step)
        n = len(centre[sl])
        P = (centre[sl][:, None, :] + unit[None] * win[sl][:, None, None]).reshape(-1, 3)
        rep_ = lambda x: np.repeat(x, samples)
        val, grad = _field_np(P, rep_(w[sl, 0]), rep_(w[sl, 1]), rep_(w[sl, 2]), rep_(g[sl]))
        dn = np.sort((np.abs(val) / np.maximum(grad, GRAD_FLOOR)).reshape(n, samples), axis=1)
        x = np.clip(phi[sl], 0.0, 1.0) * (samples - 1)
        lo = np.minimum(x.astype(int), samples - 2)
        fr = x - lo
        rows = np.arange(n)
        tau[sl] = dn[rows, lo] * (1.0 - fr) + dn[rows, lo + 1] * fr
    # A cell that is (all but) fully solid is solid: asking for the 100th
    # percentile leaves no margin, and the smoothing below would then pull tau
    # under the farthest samples and speckle the solid trunk with voids.
    tau = np.where(phi >= SOLID_PHI, SOLID_TAU, tau)
    tau = gaussian_filter(tau.reshape(shape), 1.0, mode="nearest")
    return np.maximum(tau, 0.5 * MIN_WALL)


# ── Field plots ──────────────────────────────────────────────────────────────
FIELDS_PNG = Path(__file__).resolve().parents[2] / "Renders" / "cpu_cooler_fields.png"


def plot_fields(model: CoolerPhysics, phi, g, path: Path = FIELDS_PNG) -> Path:
    """Air velocity, temperature and heat flux of the optimised design, as a
    vertical section through the die (left) and a horizontal one (right)."""
    import matplotlib
    matplotlib.use("Agg")            # never open a window next to the Taichi one
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.patches import Rectangle

    ev = model.evaluate(phi, g)
    nx, nb, nf = model.nx, model.nb, model.nf
    c = (np.arange(nx) + 0.5) * DX - HALF
    y_fin = BASE_T + (np.arange(nf) + 0.5) * DX
    y_all = (np.arange(nb + nf) + 0.5) * DX
    mid = nx // 2

    # Darcy velocity u = -kappa grad p / mu (m/s), heat flux q = -k grad T (W/cm²).
    P = ev.p.reshape(model.fin)
    kap = ev.kap.reshape(model.fin)
    ux, uy, uz = (-U_FROM_DARCY * kap * gr for gr in np.gradient(P, DX))
    speed = np.sqrt(ux ** 2 + uy ** 2 + uz ** 2)
    T = ev.T
    k = ev.k.reshape(model.full)
    qx, qy, qz = (-k * gr * 100.0 for gr in np.gradient(T, DX))
    qmag = np.sqrt(qx ** 2 + qy ** 2 + qz ** 2)

    def vsec(a):    # x–y section through the die centre, rows = y
        return 0.5 * (a[:, :, mid - 1] + a[:, :, mid]).T

    j_mid = nf // 2                  # horizontal slice through the fin block
    j_low = nb                       # first fin layer, just above the spreader

    fig, axes = plt.subplots(3, 2, figsize=(13, 14), constrained_layout=True,
                             gridspec_kw=dict(width_ratios=[1.25, 1]))
    fig.suptitle(f"Optimised CPU cooler — {POWER_W:.0f} W, die {ev.t_die:.1f} °C, "
                 f"R_th {ev.r_th:.3f} K/W, {ev.cfm:.1f} CFM", fontsize=14)

    def outline(ax):
        # The spreader is metal too: outline it, so its own field shows.
        ax.add_patch(Rectangle((-HALF, 0), 2 * HALF, BASE_T, fill=False, ec="#555555", lw=0.8, ls="--"))
        top = BASE_T + FIN_H
        for x0, x1 in ((-HALF, -FAN_TIP_R), (FAN_TIP_R, HALF)):
            ax.add_patch(Rectangle((x0, top), x1 - x0, FRAME_T, fc="#d9d9d9", ec="#555555", lw=0.8))
        ax.add_patch(Rectangle((-FAN_HUB_R, top), 2 * FAN_HUB_R, FRAME_T, fc="#999999", ec="#555555", lw=0.8))
        ax.add_patch(Rectangle((-DIE / 2, -1.2), DIE, 1.2, fc="#333333"))
        ax.set(xlim=(-HALF - 2, HALF + 2), ylim=(-2, BASE_T + FIN_H + FRAME_T + 2), aspect="equal",
               xlabel="x (mm)", ylabel="height (mm)")

    def plan(ax, title):
        ax.set(aspect="equal", xlabel="x (mm)", ylabel="z (mm)", title=title)
        ax.add_patch(plt.Circle((0, 0), FAN_TIP_R, fill=False, ec="#555555", lw=0.8, ls="--"))
        ax.add_patch(plt.Circle((0, 0), FAN_HUB_R, fill=False, ec="#555555", lw=0.8, ls="--"))

    # Row 1: air velocity.
    ax = axes[0, 0]
    im = ax.pcolormesh(c, y_fin, vsec(speed), cmap="Blues", shading="auto")
    ax.streamplot(c, y_fin, vsec(ux), vsec(uy), color="#1f2a44", linewidth=0.6, density=1.4, arrowsize=0.7)
    outline(ax)
    ax.set_title("Air speed, section through the die (streamlines: flow)")
    fig.colorbar(im, ax=ax, label="air speed (m/s)", shrink=0.8)
    ax = axes[0, 1]
    im = ax.pcolormesh(c, c, speed[:, j_mid, :].T, cmap="Blues", shading="auto")
    sl = slice(1, None, 3)
    ax.quiver(c[sl], c[sl], ux[sl, j_mid, sl].T, uz[sl, j_mid, sl].T, color="#1f2a44", width=0.003)
    plan(ax, f"Air speed at {y_fin[j_mid]:.0f} mm (arrows: in-plane flow)")
    fig.colorbar(im, ax=ax, label="air speed (m/s)", shrink=0.8)

    # Row 2: temperature.
    ax = axes[1, 0]
    im = ax.pcolormesh(c, y_all, vsec(T), cmap="Oranges", shading="auto")
    cs = ax.contour(c, y_all, vsec(T), levels=8, colors="#5a2a00", linewidths=0.5)
    ax.clabel(cs, fmt="%.0f", fontsize=7)
    outline(ax)
    ax.set_title("Metal temperature, section through the die")
    fig.colorbar(im, ax=ax, label="temperature (°C)", shrink=0.8)
    ax = axes[1, 1]
    im = ax.pcolormesh(c, c, T[:, j_low, :].T, cmap="Oranges", shading="auto")
    plan(ax, f"Metal temperature at {y_all[j_low]:.0f} mm (first fin layer)")
    fig.colorbar(im, ax=ax, label="temperature (°C)", shrink=0.8)

    # Row 3: heat flux.
    ax = axes[2, 0]
    qv = vsec(qmag)
    im = ax.pcolormesh(c, y_all, qv, cmap="Purples", shading="auto",
                       norm=LogNorm(vmin=max(qv.max() * 1e-3, 1e-4), vmax=qv.max()))
    ax.streamplot(c, y_all, vsec(qx), vsec(qy), color="#2d1846", linewidth=0.6, density=1.4, arrowsize=0.7)
    outline(ax)
    ax.set_title("Conducted heat flux, section through the die (streamlines: heat path)")
    fig.colorbar(im, ax=ax, label="heat flux (W/cm²)", shrink=0.8)
    ax = axes[2, 1]
    qh = qmag[:, j_low, :].T
    im = ax.pcolormesh(c, c, qh, cmap="Purples", shading="auto",
                       norm=LogNorm(vmin=max(qh.max() * 1e-3, 1e-4), vmax=qh.max()))
    plan(ax, f"Conducted heat flux at {y_all[j_low]:.0f} mm")
    fig.colorbar(im, ax=ax, label="heat flux (W/cm²)", shrink=0.8)

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"[cooler] wrote field plots to {path}")
    return path


# ── Geometry ────────────────────────────────────────────────────────────────
@ti.func
def _round_rect(q: ti.math.vec2, half: ti.f32, r: ti.f32) -> ti.f32:
    d = ti.abs(q) - (half - r)
    return ti.Vector([ti.max(d.x, 0.0), ti.max(d.y, 0.0)]).norm() + ti.min(ti.max(d.x, d.y), 0.0) - r


@ti.func
def _box(p: ti.math.vec3, b: ti.math.vec3, r: ti.f32) -> ti.f32:
    d = ti.abs(p) - (b - r)
    return ti.Vector([ti.max(d.x, 0.0), ti.max(d.y, 0.0), ti.max(d.z, 0.0)]).norm() \
        + ti.min(ti.max(d.x, ti.max(d.y, d.z)), 0.0) - r


@ti.func
def _blend_weight(g: ti.f32) -> ti.f32:
    """blend_weight on the GPU: piecewise linear through (G_NODES, BETA_NODES)."""
    b = BETA_NODES[len(BETA_NODES) - 1]
    for k in ti.static(range(len(G_NODES) - 1)):
        if g <= G_NODES[k + 1] and g >= G_NODES[k]:
            b = BETA_NODES[k] + (g - G_NODES[k]) / (G_NODES[k + 1] - G_NODES[k]) * (BETA_NODES[k + 1] - BETA_NODES[k])
    return b


@ti.func
def _lattice_field(p: ti.math.vec3, wp: ti.f32, wc: ti.f32, ws: ti.f32, g: ti.f32) -> ti.math.vec2:
    """Blended gyroid (G, |grad G|) at p: planar / cylindrical / spherical
    weights (wp, wc, ws), fine-to-coarse blend g. Mirrors _field_np.

    The angular types fade to planar near the fan axis, where their cells
    would shrink below printable size.
    """
    t = ti.math.clamp((ti.sqrt(p.x * p.x + p.z * p.z) - AXIS_CORE) / AXIS_CORE, 0.0, 1.0)
    fade = t * t * (3.0 - 2.0 * t)
    wc_e = wc * fade
    ws_e = ws * fade
    wp_e = wp + (wc - wc_e) + (ws - ws_e)
    fg = ti.Vector([0.0, 0.0])
    g = _blend_weight(g)                        # from here on g is the coarse weight beta(g)
    if g < 0.999:                               # fine lattice
        f = 2.0 * math.pi / L_FINE
        a = wp_e * gyroid_planar_field(p, f)
        if wc_e > 1e-4:
            a += wc_e * gyroid_cylindrical_field(p, f, N_CYL, AXIS_FLOOR)
        if ws_e > 1e-4:
            a += ws_e * gyroid_spherical_field(p, f, N_SPH, M_SPH, AXIS_FLOOR)
        fg += (1.0 - g) * a
    if g > 0.001:                               # coarse lattice: half the counts
        f = 2.0 * math.pi / L_COARSE
        a = wp_e * gyroid_planar_field(p, f)
        if wc_e > 1e-4:
            a += wc_e * gyroid_cylindrical_field(p, f, 0.5 * N_CYL, AXIS_FLOOR)
        if ws_e > 1e-4:
            a += ws_e * gyroid_spherical_field(p, f, 0.5 * N_SPH, 0.5 * M_SPH, AXIS_FLOOR)
        fg += g * a
    return fg


@ti.data_oriented
class OptimisedCooler(GeometryObject):
    """The whole printed cooler as one analytic SDF.

    The lattice reads a (t, g, w) design grid over the fin block from the GPU:
    t is the gyroid threshold (from the optimiser's solid fraction), g
    blends the fine and coarse cell sizes, w = (w_planar, w_circular, w_spherical)
    blends the three gyroid types.
    """

    direct_sdf = True
    MAX_PLUGS = 2048
    # Plugs are binned on a 4 mm grid, so an SDF call tests only the few
    # spheres in its own bin instead of all of them.
    PLUG_CELL = 4.0
    PLUG_LO = (-HALF - 1.0, -1.0, -HALF - 1.0)
    PLUG_DIMS = (int(math.ceil((2 * HALF + 2.0) / 4.0)),
                 int(math.ceil((BASE_T + FIN_H + FRAME_T + 2.0) / 4.0)),
                 int(math.ceil((2 * HALF + 2.0) / 4.0)))

    def __init__(self, fin_shape, phi: np.ndarray, g: np.ndarray, w: np.ndarray = None, **kwargs):
        super().__init__(**kwargs)
        self.center = ti.Vector([0.0, 0.0, 0.0])
        self.orientation = ti.Vector([0.0, 0.0, 0.0, 1.0])

        self.nx, self.ny, self.nz = fin_shape
        # Per design cell: (tau, g, w_planar, w_cylindrical, w_spherical).
        self.design = ti.Vector.field(5, ti.f32, shape=fin_shape)
        self._tau_key = None
        self.set_design(phi, g, w)

        self.f_fine = 2.0 * math.pi / L_FINE
        self.f_coarse = 2.0 * math.pi / L_COARSE
        self.top = BASE_T + FIN_H
        ext_x, ext_z = max(HALF, MOUNT_X + PAD_R) + 0.5, max(HALF, MOUNT_Z + PAD_R) + 0.5
        self.bounds_min = ti.Vector([-ext_x, 0.0, -ext_z])
        self.bounds_max = ti.Vector([ext_x, self.top + FRAME_T + 0.5, ext_z])

        # Solid spheres that fill closed pockets (see seal_closed_pockets).
        # plug_count is the on/off switch (0 disables them all, the evolution
        # video does that for the frames before the optimum).
        self.plug = ti.Vector.field(4, ti.f32, shape=self.MAX_PLUGS)
        self.plug_count = ti.field(ti.i32, shape=())
        self.plug_start = ti.field(ti.i32, shape=int(np.prod(self.PLUG_DIMS)) + 1)
        self.plug_idx = ti.field(ti.i32, shape=self.MAX_PLUGS * 8)
        self.plugs = []

    def aabb_hint(self):
        return self.bounds_min, self.bounds_max

    def set_design(self, phi, g, w=None, tau=None):
        """Upload a (phi, g, w) design. Runtime data: no recompile, so the video
        can morph the lattice frame by frame.

        `tau` (wall half-thickness, mm) is calibrated from phi unless given:
        that is the slow step (a second or two), so callers that morph between
        designs calibrate their keyframes once and blend tau as well.
        """
        shape = (self.nx, self.ny, self.nz)
        phi = np.asarray(phi, np.float64).ravel()
        g = np.asarray(g, np.float64).ravel()
        w = np.tile([1.0, 0.0, 0.0], (phi.size, 1)) if w is None else np.asarray(w, np.float64).reshape(-1, 3)
        if tau is None:
            key = hash((phi.tobytes(), g.tobytes(), w.tobytes()))
            if key != self._tau_key:
                self._tau, self._tau_key = calibrate_tau(phi, g, w, shape), key
            tau = self._tau
        tau = np.asarray(tau, np.float64).reshape(shape)
        self.t_range = (float(tau.min()), float(tau.max()))      # wall half-thickness, mm
        up = np.concatenate([tau.reshape(-1, 1), g.reshape(-1, 1), w], axis=1)
        self.design.from_numpy(up.reshape(*shape, 5).astype(np.float32))

    @ti.func
    def _sample(self, p: ti.math.vec3):
        """Trilinear (tau, g, w_planar, w_cyl, w_sph). Clamped, so the outer
        half-cell of the block keeps its edge cell's values."""
        u = ti.Vector([(p.x + HALF) / DX - 0.5, (p.y - BASE_T) / DX - 0.5, (p.z + HALF) / DX - 0.5])
        u = ti.math.clamp(u, ti.Vector([0.0, 0.0, 0.0]),
                          ti.Vector([self.nx - 1.001, self.ny - 1.001, self.nz - 1.001]))
        i = ti.cast(ti.floor(u), ti.i32)
        f = u - ti.cast(i, ti.f32)
        c00 = self.design[i.x, i.y, i.z] * (1 - f.x) + self.design[i.x + 1, i.y, i.z] * f.x
        c10 = self.design[i.x, i.y + 1, i.z] * (1 - f.x) + self.design[i.x + 1, i.y + 1, i.z] * f.x
        c01 = self.design[i.x, i.y, i.z + 1] * (1 - f.x) + self.design[i.x + 1, i.y, i.z + 1] * f.x
        c11 = self.design[i.x, i.y + 1, i.z + 1] * (1 - f.x) + self.design[i.x + 1, i.y + 1, i.z + 1] * f.x
        return (c00 * (1 - f.y) + c10 * f.y) * (1 - f.z) + (c01 * (1 - f.y) + c11 * f.y) * f.z

    @ti.func
    def _lattice(self, p: ti.math.vec3) -> ti.f32:
        env = ti.max(_round_rect(ti.Vector([p.x, p.z]), HALF, 8.0),
                     ti.abs(p.y - 0.5 * (BASE_T + self.top)) - 0.5 * FIN_H - 0.5)
        d = env
        # Only pay for the lattice near the block (env < 2 mm)
        if env < 2.0:
            s = self._sample(p)
            fg = _lattice_field(p, s[2], s[3], s[4], s[1])
            # Solid where the first-order surface distance |G| / |grad G| < tau
            # (the wall's half-thickness, mm); trust only part of it as a step.
            dn = ti.abs(fg.x) / ti.max(fg.y, GRAD_FLOOR)
            d = ti.max(ti.max(TRUST * (dn - s[0]), env), self._well(p))
        return d

    @ti.func
    def _spreader(self, p: ti.math.vec3) -> ti.f32:
        plate = ti.max(_round_rect(ti.Vector([p.x, p.z]), HALF, 6.0), ti.abs(p.y - 0.5 * BASE_T) - 0.5 * BASE_T)
        # A round pad of plate round each screw hole (it stands outside the
        # footprint where the socket's holes are at its edge), and the hole itself.
        d_pad = 1e10
        hole_d = 1e10
        for sx in ti.static([-1, 1]):
            for sz in ti.static([-1, 1]):
                r = (ti.Vector([p.x, p.z]) - ti.Vector([sx * MOUNT_X, sz * MOUNT_Z])).norm()
                d_pad = ti.min(d_pad, ti.max(r - PAD_R, ti.abs(p.y - 0.5 * BASE_T) - 0.5 * BASE_T))
                hole_d = ti.min(hole_d, r - MOUNT_HOLE_R)
        return ti.max(ti.min(plate, d_pad), -hole_d)

    @ti.func
    def _well(self, p: ti.math.vec3) -> ti.f32:
        """Positive inside a screw access well: a vertical cylinder round each
        mounting hole, cut through the fins and the frame (not the plate)."""
        w = -1e10
        for sx in ti.static([-1, 1]):
            for sz in ti.static([-1, 1]):
                r = (ti.Vector([p.x, p.z]) - ti.Vector([sx * MOUNT_X, sz * MOUNT_Z])).norm()
                w = ti.max(w, WELL_R - r)
        return w

    @ti.func
    def _frame(self, p: ti.math.vec3) -> ti.f32:
        q = ti.Vector([p.x, p.z])
        r = q.norm()
        
        # Topology-optimized fan frame: only material where needed
        # Frame is a ring outside fan tip radius (44 mm) to 46 mm
        # Add radial ribs for bracket load transfer
        
        # Base ring: outer square with rounded corners, inner circle at fan tip
        outer = _round_rect(q, HALF, 4.0)
        inner = (FAN_TIP_R + 0.5) - r
        ring = ti.max(outer, inner)
        
        # Mounting holes at corners
        hole_dist = ti.max(ti.abs(q.x) - FAN_HOLE, ti.abs(q.y) - FAN_HOLE)
        holes = 2.2 - hole_dist  # 4.4 mm diameter holes
        
        # Vertical extent
        vertical = ti.abs(p.y - (self.top + 0.5 * FRAME_T)) - 0.5 * FRAME_T
        
        # Combine ring with holes
        d = ti.max(ring, holes)
        d = ti.max(d, vertical)
        
        # Four radial ribs from the hub to the ring, along the axes (3 mm wide, as
        # thick as the frame). They are proper 3D boxes in the field, not only
        # counted inside their own slab: a ray from above must see the distance
        # to a thin rib, or it steps over it and the rib looks speckled.
        yc = self.top + 0.5 * FRAME_T
        mid = 0.5 * (FAN_HUB_R + 2.0 + HALF)
        half_len = 0.5 * (HALF - FAN_HUB_R - 2.0)
        dy = ti.abs(p.y - yc) - 0.5 * FRAME_T
        ax = ti.abs(ti.abs(p.x) - mid) - half_len        # a rib along x: mirrored to +-x
        az = ti.abs(p.z) - 1.5
        rib_x = ti.Vector([ti.max(ax, 0.0), ti.max(dy, 0.0), ti.max(az, 0.0)]).norm() + ti.min(ti.max(ax, ti.max(dy, az)), 0.0)
        bx = ti.abs(ti.abs(p.z) - mid) - half_len        # a rib along z: mirrored to +-z
        bz = ti.abs(p.x) - 1.5
        rib_z = ti.Vector([ti.max(bx, 0.0), ti.max(dy, 0.0), ti.max(bz, 0.0)]).norm() + ti.min(ti.max(bx, ti.max(dy, bz)), 0.0)
        d = ti.min(d, ti.min(rib_x, rib_z))

        return ti.max(d, self._well(p))

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        d_spreader = self._spreader(p)
        d_frame = self._frame(p)
        d = ti.min(d_spreader, d_frame)
        # The lattice is always in the field, not only inside the block's box: a
        # ray outside it must see the distance to the block, or the sphere tracer
        # is told the nearest surface is the plate or the frame (10+ mm away) and
        # leaps over the outer layers of lattice. _lattice culls itself (it returns
        # the envelope distance beyond 2 mm) and _sample clamps, so this is cheap
        # and safe everywhere.
        d = ti.min(d, self._lattice(p))
        d = self._with_plugs(p, d)
        return d

    @ti.func
    def _with_plugs(self, p: ti.math.vec3, d: ti.f32) -> ti.f32:
        """d, united with the plug spheres binned at p."""
        if self.plug_count[None] > 0:
            c = ti.cast(ti.floor((p - ti.Vector(self.PLUG_LO)) / self.PLUG_CELL), ti.i32)
            if (c.x >= 0) & (c.y >= 0) & (c.z >= 0) & (c.x < self.PLUG_DIMS[0]) & \
                    (c.y < self.PLUG_DIMS[1]) & (c.z < self.PLUG_DIMS[2]):
                cid = (c.x * self.PLUG_DIMS[1] + c.y) * self.PLUG_DIMS[2] + c.z
                for k in range(self.plug_start[cid], self.plug_start[cid + 1]):
                    s = self.plug[self.plug_idx[k]]
                    d = ti.min(d, (p - ti.Vector([s.x, s.y, s.z])).norm() - s.w)
        return d

    # ── Closed pockets ──────────────────────────────────────────────────────
    @ti.func
    def _sdf_for_scan(self, p: ti.math.vec3) -> ti.f32:
        """Simplified SDF for pocket scanning: only evaluates lattice in fin block region."""
        d_spreader = self._spreader(p)
        d_frame = self._frame(p)
        d = ti.min(d_spreader, d_frame)
        # The lattice is always in the field, not only inside the block's box: a
        # ray outside it must see the distance to the block, or the sphere tracer
        # is told the nearest surface is the plate or the frame (10+ mm away) and
        # leaps over the outer layers of lattice. _lattice culls itself (it returns
        # the envelope distance beyond 2 mm) and _sample clamps, so this is cheap
        # and safe everywhere.
        d = ti.min(d, self._lattice(p))
        d = self._with_plugs(p, d)
        return d

    @ti.kernel
    def _scan(self, grid: ti.types.ndarray(dtype=ti.u8, ndim=3), x0: ti.f32, y0: ti.f32, z0: ti.f32, h: ti.f32):
        for i, j, k in ti.ndrange(grid.shape[0], grid.shape[1], grid.shape[2]):
            p = ti.Vector([x0 + (i + 0.5) * h, y0 + (j + 0.5) * h, z0 + (k + 0.5) * h])
            grid[i, j, k] = ti.u8(1) if self._sdf_for_scan(p) > 0.0 else ti.u8(0)

    def _upload_plugs(self):
        """Upload the plug spheres and bin them on the grid: each sphere goes
        in every bin its bounding cube touches."""
        arr = np.zeros((self.MAX_PLUGS, 4), np.float32)
        arr[: len(self.plugs)] = self.plugs
        lo, dims = np.array(self.PLUG_LO), np.array(self.PLUG_DIMS)
        bins = [[] for _ in range(int(dims.prod()))]
        for i, (x, y, z, r) in enumerate(self.plugs):
            c0 = np.floor((np.array([x, y, z]) - r - lo) / self.PLUG_CELL).astype(int)
            c1 = np.floor((np.array([x, y, z]) + r - lo) / self.PLUG_CELL).astype(int)
            for cx in range(max(c0[0], 0), min(c1[0], dims[0] - 1) + 1):
                for cy in range(max(c0[1], 0), min(c1[1], dims[1] - 1) + 1):
                    for cz in range(max(c0[2], 0), min(c1[2], dims[2] - 1) + 1):
                        bins[(cx * dims[1] + cy) * dims[2] + cz].append(i)
        start = np.zeros(len(bins) + 1, np.int32)
        start[1:] = np.cumsum([len(b) for b in bins])
        idx = np.zeros(self.MAX_PLUGS * 8, np.int32)
        flat = [i for b in bins for i in b]
        if len(flat) > len(idx):
            raise RuntimeError(f"{len(flat)} plug bin entries; at most {len(idx)}")
        idx[: len(flat)] = flat
        self.plug.from_numpy(arr)
        self.plug_start.from_numpy(start)
        self.plug_idx.from_numpy(idx)
        self.plug_count[None] = len(self.plugs)

    def seal_closed_pockets(self, h: float = 0.3, rounds: int = 3):
        """Find voids with no route to the outside and fill each with a plug.

        A closed pocket can't be cleared of unfused powder and carries no
        air. The cooler is voxelised at `h` mm on the GPU (a 1 mm margin
        of open air all round), voids are labelled with face connectivity
        (powder can't squeeze through a corner contact, so this is the
        strict reading), and any void that doesn't reach the margin is
        sealed: a solid sphere round it joins the SDF. Re-scans after
        plugging in case a plug cut a pocket off a neighbour. Runs on every
        build; returns the plugs as (x, y, z, r).
        """
        from scipy import ndimage
        lo = np.array([-HALF - 1.0, -1.0, -HALF - 1.0])
        hi = np.array([HALF + 1.0, self.top + FRAME_T + 1.0, HALF + 1.0])
        n = np.ceil((hi - lo) / h).astype(int)
        grid = np.zeros(n, np.uint8)
        for rnd in range(rounds):
            self._scan(grid, *map(float, lo), h)
            lab, count = ndimage.label(grid)
            border = np.unique(np.concatenate([lab[0].ravel(), lab[-1].ravel(), lab[:, 0].ravel(),
                                               lab[:, -1].ravel(), lab[:, :, 0].ravel(), lab[:, :, -1].ravel()]))
            open_ = np.zeros(count + 1, bool)
            open_[border] = True
            found = []
            for cid, box in enumerate(ndimage.find_objects(lab), start=1):
                if open_[cid] or box is None:
                    continue
                idx = np.argwhere(lab[box] == cid) + [sl.start for sl in box]
                pts = lo + (idx + 0.5) * h
                centre = pts.mean(0)
                found.append((*map(float, centre), float(np.linalg.norm(pts - centre, axis=1).max()) + h))
            if rnd == 0:
                print(f"[cooler] pocket scan ({h} mm, {grid.size / 1e6:.0f}M voxels): {count} void regions, "
                      f"{len(found)} closed")
            if not found:
                return self.plugs
            self.plugs += found
            if len(self.plugs) > self.MAX_PLUGS:
                raise RuntimeError(f"{len(self.plugs)} closed pockets to plug; at most {self.MAX_PLUGS}")
            self._upload_plugs()
            print(f"[cooler] sealed {len(found)} closed pocket(s), largest plug r = "
                  f"{max(f[3] for f in found):.2f} mm; re-scanning")
        raise RuntimeError(f"closed pockets left after {rounds} rounds of sealing")


# ── Commercial CPU fit ───────────────────────────────────────────────────────


def fit_report(cooler, h: float = 0.5, verbose: bool = True) -> dict:
    """Measure the real part against commercial CPU sockets.

    Mass and centre of gravity come from voxelising the actual SDF (so the
    thin cells' wall-thickness floor is counted, which the optimiser's model
    is not), centre of gravity measured up from the base, which sits on the
    heat spreader. Then, for each socket: does the part's screw pattern match
    it, and, if the holes were moved to the socket's, where would they land
    (inside the fin block? on top of the fan's screw holes?).
    """
    ext_x, ext_z = max(HALF, MOUNT_X + PAD_R) + 0.5, max(HALF, MOUNT_Z + PAD_R) + 0.5
    lo = np.array([-ext_x, -0.5, -ext_z])
    hi = np.array([ext_x, BASE_T + FIN_H + FRAME_T + 0.5, ext_z])
    n = np.ceil((hi - lo) / h).astype(int)
    grid = np.zeros(n, np.uint8)
    cooler._scan(grid, *map(float, lo), h)
    solid = grid == 0
    vol = float(solid.sum()) * h ** 3
    y = lo[1] + (np.nonzero(solid.any(axis=(0, 2)))[0] + 0.5) * h
    layer = solid.sum(axis=(0, 2))[solid.any(axis=(0, 2))]
    per_layer = solid.sum(axis=(0, 2)) * h ** 3 * DENSITY
    yc = lo[1] + (np.arange(n[1]) + 0.5) * h
    part_g = dict(base=float(per_layer[yc < BASE_T].sum()),
                  fin_block=float(per_layer[(yc >= BASE_T) & (yc < BASE_T + FIN_H)].sum()),
                  frame=float(per_layer[yc >= BASE_T + FIN_H].sum()))
    out = dict(mass_g=vol * DENSITY, parts_g=part_g, cog_mm=float((layer * y).sum() / layer.sum()),
               height_mm=BASE_T + FIN_H + FRAME_T, footprint_mm=2 * HALF,
               holes_mm=(2 * MOUNT_X, 2 * MOUNT_Z), socket=SOCKET, sockets={})
    fan = np.array([[sx * FAN_HOLE, sz * FAN_HOLE] for sx in (-1, 1) for sz in (-1, 1)])
    mine = np.array([[sx * MOUNT_X, sz * MOUNT_Z] for sx in (-1, 1) for sz in (-1, 1)])
    out["fan_gap_mm"] = float(np.min(np.linalg.norm(mine[:, None] - fan[None], axis=2)))
    out["fan_conflict"] = out["fan_gap_mm"] < WELL_R + 1.6                 # well vs a 3.2 mm self-tapping pilot
    out["edge_margin_mm"] = float(HALF - np.abs(mine).max())
    for name, sk in SOCKETS.items():
        a, b = sk["holes"]
        r = dict(pattern_ok=bool(np.allclose(sorted(out["holes_mm"]), sorted(sk["holes"]), atol=0.5)),
                 mass_ok=None if sk["max_mass_g"] is None else out["mass_g"] <= sk["max_mass_g"],
                 cog_ok=None if sk["cog_max_mm"] is None else out["cog_mm"] <= sk["cog_max_mm"])
        pts = np.array([[sx * a / 2, sz * b / 2] for sx in (-1, 1) for sz in (-1, 1)])
        r["edge_margin_mm"] = float(HALF - np.abs(pts).max())            # < 0: the hole is outside the footprint
        r["to_fan_hole_mm"] = float(np.min(np.linalg.norm(pts[:, None] - fan[None], axis=2)))
        r["fan_conflict"] = r["to_fan_hole_mm"] < WELL_R + 1.6            # well vs a 3.2 mm self-tapping pilot
        out["sockets"][name] = r
    if verbose:
        print(f"[cooler] FIT  {out['footprint_mm']:.0f} x {out['footprint_mm']:.0f} mm footprint, "
              f"{out['height_mm']:.0f} mm tall (without the fan), "
              f"{out['mass_g']:.0f} g as printed (plus the fan), centre of gravity {out['cog_mm']:.1f} mm above the base")
        p = out["parts_g"]
        print(f"[cooler] FIT  mass by part: base {p['base']:.0f} g, fin block {p['fin_block']:.0f} g, frame {p['frame']:.0f} g")
        print(f"[cooler] FIT  built for {SOCKET}: screw holes {out['holes_mm'][0]:.0f} x {out['holes_mm'][1]:.0f} mm, "
              f"{abs(out['edge_margin_mm']):.1f} mm {'inside' if out['edge_margin_mm'] >= 0 else 'outside'} the footprint edge, "
              f"{out['fan_gap_mm']:.1f} mm from a fan screw hole{' (CONFLICT)' if out['fan_conflict'] else ' (clear)'}")
        for name, r in out["sockets"].items():
            sk = SOCKETS[name]
            mark = lambda v: "n/a" if v is None else ("ok" if v else "FAIL")
            print(f"[cooler] FIT {'>' if name == SOCKET or SOCKET in name else ' '} {name:18s} needs {sk['holes'][0]:.0f} x {sk['holes'][1]:.0f}: "
                  f"pattern {mark(r['pattern_ok'])}, mass {mark(r['mass_ok'])}, CoG {mark(r['cog_ok'])}; "
                  f"if moved there: {abs(r['edge_margin_mm']):.1f} mm {'inside' if r['edge_margin_mm'] >= 0 else 'outside'} the edge, "
                  f"{r['to_fan_hole_mm']:.1f} mm from a fan screw hole{' (CONFLICT)' if r['fan_conflict'] else ''}")
    return out


def build_cooler_scene(*, res=(1280, 720), show_controls=True, headless=False, fresh=False,
                       plots=True, fit=False) -> Scene:
    model, phi, g, w, s, frames = design(fresh=fresh)

    solid_vol = float(phi.sum()) * DX ** 3 + (2 * HALF) ** 2 * BASE_T
    cooler = OptimisedCooler(
        model.fin, phi, g, w, name="Optimised CPU cooler",
        info={
            "power (W)": POWER_W,
            "die temp (°C)": round(s["t_die"], 1),
            "R_th (K/W)": round(s["r_th"], 3),
            "R_th best uniform (K/W)": round(s["base_r_th"], 3),
            "airflow (CFM)": round(s["cfm"], 1),
            "mass, approx. (g)": round(solid_vol * DENSITY, 1),
        })
    cooler.material = MaterialsLibrary().printed_aluminum
    cooler.seal_closed_pockets()
    cooler.info["closed pockets sealed"] = len(cooler.plugs)
    if fit:
        cooler.info["fit"] = fit_report(cooler)
    if plots:
        plot_fields(model, phi, g)
    print(f"[cooler] die {s['t_die']:.1f} °C (best uniform {s['base_t_die']:.1f} °C), "
          f"wall half-thickness {cooler.t_range[0]:.2f}–{cooler.t_range[1]:.2f} mm, approx. mass {solid_vol * DENSITY:.0f} g")

    top = BASE_T + FIN_H + FRAME_T
    scene = Scene(
        name="Optimised CPU Cooler",
        res=res,
        camera=Camera(pos=(115.0, 95.0, 135.0), target=(0.0, 16.0, 0.0)),
        build_volume=BuildVolume(center=[0.0, top * 0.5, 0.0], size=[140.0, top + 6.0, 110.0], shape="box"),
        theme="Classic",
        objects=[cooler],
        show_controls=show_controls,
        headless=headless,
    )
    scene.cooler, scene.cooler_frames, scene.cooler_final = cooler, frames, (phi, g, w, s)
    scene.cooler_model = model  # store physics model for video rendering
    
    # Evolution playback state (for interactive controls)
    scene.evo_state = {
        "frame": 0,
        "playing": False,
        "phi_k": frames["phi"].astype(np.float64),
        "g_k": frames["g"].astype(np.float64),
        "w_k": frames["w"].astype(np.float64),
        "iters": frames["iters"],
        "t_k": frames["t_die"],
        "r_k": frames["r_th"],
        "mass_k": frames["mass"],
        "plugs": cooler.plug_count[None],
    }
    
    # Add custom Evolution tab to controls window
    if show_controls and not headless:
        _add_evolution_tab(scene)
    
    return scene


def _add_evolution_tab(scene):
    """Add an Evolution tab to the controls window for interactive playback."""
    cw = getattr(scene, "_controls_window", None)
    if cw is None:
        # Controls window not yet created; it will be created on first update
        # We'll patch it after creation by wrapping the update method
        original_open = scene._open_controls_window
        def wrapped_open():
            original_open()
            if scene._controls_window:
                _patch_controls_window(scene)
        scene._open_controls_window = wrapped_open
    else:
        _patch_controls_window(scene)


def _patch_controls_window(scene):
    """Add Evolution tab and handler to the controls window."""
    cw = scene._controls_window
    if "Evolution" not in cw.tabs:
        cw.tabs.append("Evolution")
    
    # Store original _draw_tab
    original_draw_tab = cw._draw_tab
    
    def custom_draw_tab(w):
        tab = cw.current_tab
        if tab == "Evolution":
            _draw_evolution_tab(w, scene, cw)
        else:
            original_draw_tab(w)
    
    cw._draw_tab = custom_draw_tab


def _draw_evolution_tab(w, scene, cw):
    """Draw the Evolution tab with frame slider and play button."""
    from fluidform.controls.widgets import f32_eq, hint, section, readout
    import time
    
    evo = scene.evo_state
    n_frames = len(evo["phi_k"])
    n_keyframes = len(evo["iters"])
    
    # Use the section state from controls window
    section_state = cw._section_open
    
    # Play/pause button
    playing = evo["playing"]
    label = "Pause" if playing else "Play"
    if w.button(label):
        evo["playing"] = not playing
        playing = evo["playing"]
    
    if section(w, section_state, "evo_controls", "Evolution Controls", default_open=True):
        # Frame slider
        frame_f = float(evo["frame"])
        new_frame_f = w.slider_float("Frame", frame_f, 0.0, float(n_frames - 1), unit="", digits=0)
        new_frame = int(round(new_frame_f))
        if new_frame != evo["frame"]:
            evo["frame"] = new_frame
            _update_cooler_from_frame(scene, new_frame)
        
        # Keyframe info
        if n_keyframes > 0:
            # Find which keyframe interval we're in
            u = evo["frame"] / max(n_frames - 1, 1) * (n_keyframes - 1)
            i = min(int(u), n_keyframes - 2)
            a = u - i
            it = (1 - a) * evo["iters"][i] + a * evo["iters"][i + 1]
            t_die = (1 - a) * evo["t_k"][i] + a * evo["t_k"][i + 1]
            r_th = (1 - a) * evo["r_k"][i] + a * evo["r_k"][i + 1]
            mass_g = ((1 - a) * evo["mass_k"][i] + a * evo["mass_k"][i + 1]) * 1e3
            
            readout(w, f"Iteration: {it:.1f}")
            readout(w, f"Die temp: {t_die:.1f} °C")
            readout(w, f"R_th: {r_th:.3f} K/W")
            readout(w, f"Fin mass: {mass_g:.0f} g")
            readout(w, f"Keyframe interval: {i} → {i+1} (blend {a:.0%})")
    
    # Auto-advance when playing
    if playing:
        # Advance ~30 fps
        now = time.perf_counter()
        if "_last_advance" not in evo or now - evo["_last_advance"] > 1/30:
            evo["frame"] = min(evo["frame"] + 1, n_frames - 1)
            _update_cooler_from_frame(scene, evo["frame"])
            evo["_last_advance"] = now
            # Force controls window to redraw
            cw._force = True
            if evo["frame"] >= n_frames - 1:
                evo["playing"] = False

    # Continue evolution (run more optimization iterations)
    if section(w, section_state, "evo_continue", "Continue Optimization", default_open=True):
        readout(w, "Run more iterations from current optimum.")
        if "continue_state" not in evo:
            evo["continue_state"] = "idle"  # idle, running, done
        
        if evo["continue_state"] == "idle":
            if w.button("Continue Evolution (50 iters)"):
                evo["continue_state"] = "running"
                evo["continue_iters"] = 50
                evo["continue_done"] = 0
                # Store current design as starting point
                evo["continue_phi"] = evo["phi_k"][-1].copy()
                evo["continue_g"] = evo["g_k"][-1].copy()
                cw._force = True
        elif evo["continue_state"] == "running":
            readout(w, f"Running... {evo['continue_done']}/{evo['continue_iters']} iterations")
            # Run one iteration per frame to keep UI responsive
            _run_continue_iteration(scene, evo, cw)
        elif evo["continue_state"] == "done":
            if w.button("Done - Update Keyframes"):
                # Append new keyframes and refresh
                _finalize_continue_evolution(scene, evo)
                evo["continue_state"] = "idle"
                cw._force = True
            if w.button("Discard"):
                evo["continue_state"] = "idle"
                cw._force = True


def _update_cooler_from_frame(scene, frame_idx):
    """Update the cooler's design to match the given evolution frame."""
    evo = scene.evo_state
    cooler = scene.cooler
    phi_k, g_k, w_k = evo["phi_k"], evo["g_k"], evo["w_k"]
    iters, t_k, r_k = evo["iters"], evo["t_k"], evo["r_k"]
    mass_k = evo["mass_k"]
    n_keyframes = len(iters)
    
    u = frame_idx / max(len(phi_k) - 1, 1) * (n_keyframes - 1)
    i = min(int(u), n_keyframes - 2)
    a = u - i
    phi = (1 - a) * phi_k[i] + a * phi_k[i + 1]
    g = (1 - a) * g_k[i] + a * g_k[i + 1]
    w = (1 - a) * w_k[i] + a * w_k[i + 1]
    
    cooler.set_design(phi, g, w)
    cooler.plug_count[None] = 0 if frame_idx < len(phi_k) - 1 else evo["plugs"]


def _run_continue_iteration(scene, evo, cw):
    """Run one optimization iteration for continued evolution."""
    import numpy as np
    from fluidform.controls.widgets import readout
    from example_cpu_cooler import CoolerPhysics, _effective_phi, _filter, _fin_mass_kg, MASS_WEIGHT, DX, DENSITY, FILTER_SIGMA, PHI_MIN, PHI_MAX, START_W
    
    model = scene.cooler_model
    cooler = scene.cooler
    shape = model.fin
    
    # Initialize from stored state
    phi = evo["continue_phi"].copy()
    g = evo["continue_g"].copy()
    w = evo.get("continue_w", np.tile(START_W, (phi.size, 1))).copy()
    
    # Evaluate with gradient
    ev = model.evaluate(phi, g, w, gradient=True)
    F = ev.J + MASS_WEIGHT * _fin_mass_kg(phi)
    
    # Gradient step (same as optimise function)
    dmass = DX ** 3 * DENSITY * 1e-3 * MASS_WEIGHT
    sphi, sg = _filter(ev.dphi + dmass, shape), _filter(ev.dg, shape)
    move = 0.06  # starting move size
    step_phi = move * sphi / (np.abs(sphi).max() + 1e-30)
    step_g = move * sg / (np.abs(sg).max() + 1e-30)
    
    # w gradient step (dw is zero in reduced model, so just small exploration)
    sw = np.zeros_like(w)
    for i in range(3):
        sw[:, i] = _filter(ev.dw[:, i], shape)
    step_w = 0.02 * sw / (np.abs(sw).max() + 1e-30)
    
    xphi = phi.copy()  # unfiltered
    xg = g.copy()
    xw = w.copy()
    
    # We need the unfiltered versions; approximate from filtered
    # For simplicity, just use the filtered phi/g and step
    phi_new = np.clip(phi - step_phi, PHI_MIN, PHI_MAX)
    g_new = np.clip(g - 4.0 * step_g, 0.0, 1.0)
    phi_new = _filter(phi_new, shape)
    g_new = _filter(g_new, shape)
    phi_new = _effective_phi(phi_new, g_new)
    
    xw_new = xw - step_w
    xw_new = np.maximum(xw_new, 0)
    xw_sum = xw_new.sum(axis=1, keepdims=True)
    xw_new = xw_new / (xw_sum + 1e-12)
    w_new = np.array([_filter(xw_new[:, i], shape) for i in range(3)]).T
    w_sum = w_new.sum(axis=1, keepdims=True)
    w_new = w_new / (w_sum + 1e-12)
    
    trial = model.evaluate(phi_new, g_new, w_new, gradient=True)
    F_new = trial.J + MASS_WEIGHT * _fin_mass_kg(phi_new)
    
    if F_new < F:
        phi, g, w = phi_new, g_new, w_new
        ev = trial
        move = min(move * 1.15, 0.12)
    else:
        move *= 0.5
    
    evo["continue_phi"] = phi
    evo["continue_g"] = g
    evo["continue_w"] = w
    evo["continue_done"] += 1
    
    # Store intermediate design for frame interpolation
    if "continue_intermediate" not in evo:
        evo["continue_intermediate"] = []
    evo["continue_intermediate"].append((phi.copy(), g.copy(), w.copy(), float(phi.sum()) * DX ** 3 * DENSITY * 1e-3, ev.t_die, ev.r_th))
    
    # Update cooler display
    cooler.set_design(phi, g, w)
    cooler.plug_count[None] = 0
    
    if evo["continue_done"] >= evo["continue_iters"]:
        evo["continue_state"] = "done"
    cw._force = True


def _finalize_continue_evolution(scene, evo):
    """Append new iterations to keyframes and update evolution data with interpolated frames."""
    # The new design is in evo["continue_phi"], evo["continue_g"], evo["continue_w"]
    # Get intermediate designs
    intermediates = evo.get("continue_intermediate", [])
    
    if not intermediates:
        # No intermediates, just add final as single keyframe
        _add_single_keyframe(scene, evo)
        return
    
    # Evaluate final state
    model = scene.cooler_model
    phi_new = evo["continue_phi"]
    g_new = evo["continue_g"]
    w_new = evo["continue_w"]
    ev = model.evaluate(phi_new, g_new, w_new)
    
    # Build new keyframe arrays by interpolating between old final and each intermediate
    old_phi_k = evo["phi_k"]
    old_g_k = evo["g_k"]
    old_w_k = evo["w_k"]
    old_iters = evo["iters"]
    old_t_k = evo["t_k"]
    old_r_k = evo["r_k"]
    old_mass_k = evo["mass_k"]
    
    new_phi_k = [old_phi_k]
    new_g_k = [old_g_k]
    new_w_k = [old_w_k]
    new_iters = [old_iters]
    new_t_k = [old_t_k]
    new_r_k = [old_r_k]
    new_mass_k = [old_mass_k]
    
    # For each intermediate, add as new keyframe with interpolated frames
    for idx, (phi_i, g_i, w_i, mass_i, t_die_i, r_th_i) in enumerate(intermediates):
        new_iter = old_iters[-1] + idx + 1
        new_phi_k.append(phi_i[None, :])
        new_g_k.append(g_i[None, :])
        new_w_k.append(w_i[None, :])
        new_iters.append(np.array([new_iter]))
        new_t_k.append(np.array([t_die_i]))
        new_r_k.append(np.array([r_th_i]))
        new_mass_k.append(np.array([mass_i]))
    
    # Also add the final if it's different from last intermediate
    if len(intermediates) > 0:
        last_phi, last_g, last_w = intermediates[-1][0], intermediates[-1][1], intermediates[-1][2]
        if (not np.allclose(last_phi, phi_new) or 
            not np.allclose(last_g, g_new) or 
            not np.allclose(last_w, w_new)):
            new_phi_k.append(phi_new[None, :])
            new_g_k.append(g_new[None, :])
            new_w_k.append(w_new[None, :])
            new_iters.append(np.array([old_iters[-1] + len(intermediates) + 1]))
            new_t_k.append(np.array([ev.t_die]))
            new_r_k.append(np.array([ev.r_th]))
            new_mass_k.append(np.array([float(phi_new.sum()) * DX ** 3 * DENSITY * 1e-3]))
    
    # Concatenate all keyframes
    evo["phi_k"] = np.vstack(new_phi_k)
    evo["g_k"] = np.vstack(new_g_k)
    evo["w_k"] = np.vstack(new_w_k)
    evo["iters"] = np.concatenate(new_iters)
    evo["t_k"] = np.concatenate(new_t_k)
    evo["r_k"] = np.concatenate(new_r_k)
    evo["mass_k"] = np.concatenate(new_mass_k)
    
    # Interpolate frames between keyframes for smooth playback
    # The total number of frames should span all keyframes
    n_keyframes = len(evo["iters"])
    frames_per_interval = 15  # frames between keyframes
    evo["frame"] = (n_keyframes - 1) * frames_per_interval
    
    scene.cooler.set_design(phi_new, g_new, w_new)
    scene.cooler.plug_count[None] = evo["plugs"]
    
    # Clear intermediate storage
    evo["continue_intermediate"] = []


def _add_single_keyframe(scene, evo):
    """Fallback: add final design as single keyframe."""
    model = scene.cooler_model
    phi_new = evo["continue_phi"]
    g_new = evo["continue_g"]
    w_new = evo["continue_w"]
    ev = model.evaluate(phi_new, g_new, w_new)
    
    new_iter = evo["iters"][-1] + evo["continue_done"]
    evo["phi_k"] = np.vstack([evo["phi_k"], phi_new[None, :]])
    evo["g_k"] = np.vstack([evo["g_k"], g_new[None, :]])
    evo["w_k"] = np.vstack([evo["w_k"], w_new[None, :]])
    evo["iters"] = np.append(evo["iters"], new_iter)
    evo["t_k"] = np.append(evo["t_k"], ev.t_die)
    evo["r_k"] = np.append(evo["r_k"], ev.r_th)
    evo["mass_k"] = np.append(evo["mass_k"], float(phi_new.sum()) * DX ** 3 * DENSITY * 1e-3)
    
    evo["frame"] = len(evo["phi_k"]) - 1
    scene.cooler.set_design(phi_new, g_new, w_new)
    scene.cooler.plug_count[None] = evo["plugs"]


# ── Evolution video ──────────────────────────────────────────────────────────
VIDEO_MP4 = Path(__file__).resolve().parents[2] / "Renders" / "cpu_cooler_evolution.mp4"


def _ease(a):
    return a * a * (3.0 - 2.0 * a)


def _render_cross_section(cooler, phi, g, model, base_t, nx=960, nz=720, hud=None, size=(1920, 1080)):
    """Render one frame: a vertical cross-section at x=0 (through the die) as three
    panels (geometry as SDF distance, temperature + heat flux, air velocity),
    and, with `hud`, a row of three charts under them (die temperature and fin
    mass against iteration, and the trade-off between them).

    The whole frame is one matplotlib figure of exactly `size` pixels, so
    nothing is drawn over anything else. `hud` is a dict, see render_evolution.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    
    # Evaluate physics for this design
    ev = model.evaluate(phi, g)
    T_full = ev.T  # (nx, nb+nf, nz) in °C
    
    # Airflow data
    u_full = ev.u.reshape(model.fin)  # (nx, nf, nz) m/s
    p_full = ev.p.reshape(model.fin)  # (nx, nf, nz) Pa
    
    # Cross-section at x = 0 (middle of grid)
    mid_x = model.nx // 2
    
    # Geometry SDF slice: compute SDF on a fine grid at x=0
    y_coords = np.linspace(-2, BASE_T + FIN_H + FRAME_T + 2, nz)
    z_coords = np.linspace(-HALF - 2, HALF + 2, nx)
    Z, Y = np.meshgrid(z_coords, y_coords, indexing='xy')
    X = np.full_like(Z, 0.0)
    pts = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    
    # Evaluate SDF
    @ti.kernel
    def _eval_sdf(pts: ti.types.ndarray(dtype=ti.math.vec3, ndim=1),
                  out: ti.types.ndarray(dtype=ti.f32, ndim=1)):
        for i in range(pts.shape[0]):
            out[i] = cooler.SDF(pts[i])
    
    pts_taichi = np.ascontiguousarray(pts, np.float32)
    d = np.zeros(len(pts), np.float32)
    _eval_sdf(pts_taichi, d)
    sdf_slice = d.reshape(nz, nx)
    
    # Temperature slice (interpolate from model grid)
    y_model = (np.arange(model.nb + model.nf) + 0.5) * DX
    z_model = (np.arange(model.nz) + 0.5) * DX - HALF
    T_mid = T_full[mid_x, :, :]  # (nb+nf, nz)
    
    from scipy.interpolate import RegularGridInterpolator
    interp_T = RegularGridInterpolator((y_model, z_model), T_mid, 
                                      bounds_error=False, fill_value=T_AIR)
    T_slice = interp_T(np.column_stack([Y.ravel(), Z.ravel()])).reshape(nz, nx)
    
    # Airflow velocity slice (interpolate from fin grid)
    y_fin = BASE_T + (np.arange(model.nf) + 0.5) * DX
    u_mid = u_full[mid_x, :, :]  # (nf, nz)
    interp_u = RegularGridInterpolator((y_fin, z_model), u_mid,
                                       bounds_error=False, fill_value=0.0)
    u_slice = interp_u(np.column_stack([Y.ravel(), Z.ravel()])).reshape(nz, nx)
    
    # Pressure slice for streamlines
    p_mid = p_full[mid_x, :, :]
    interp_p = RegularGridInterpolator((y_fin, z_model), p_mid,
                                       bounds_error=False, fill_value=0.0)
    p_slice = interp_p(np.column_stack([Y.ravel(), Z.ravel()])).reshape(nz, nx)
    
    # Heat flux: q = -k grad T
    k_full = ev.k.reshape(model.full)
    k_mid = k_full[mid_x, :, :]
    interp_k = RegularGridInterpolator((y_model, z_model), k_mid,
                                       bounds_error=False, fill_value=K_SOLID)
    k_slice = interp_k(np.column_stack([Y.ravel(), Z.ravel()])).reshape(nz, nx)
    
    # Temperature gradient for heat flux
    dT_dy = np.gradient(T_slice, y_coords[1] - y_coords[0], axis=0)
    dT_dz = np.gradient(T_slice, z_coords[1] - z_coords[0], axis=1)
    qy = -k_slice * dT_dy * 100.0  # W/cm²
    qz = -k_slice * dT_dz * 100.0  # W/cm²
    qmag = np.sqrt(qy**2 + qz**2)
    
    # Create figure with 3 panels
    dpi = 100
    fig = plt.figure(figsize=(size[0] / dpi, size[1] / dpi), dpi=dpi, constrained_layout=True)
    gs = fig.add_gridspec(2 if hud else 1, 3, height_ratios=[3.0, 1.35] if hud else [1.0])
    ax1, ax2, ax3 = (fig.add_subplot(gs[0, i]) for i in range(3))
    
    # ===== Panel 1: Geometry (SDF distance) =====
    # Show SDF as signed distance: blue=solid (negative), red=air (positive)
    vmin_geo, vmax_geo = -3.0, 3.0
    cmap_geo = plt.cm.RdBu_r
    im1 = ax1.imshow(sdf_slice, extent=[-HALF-2, HALF+2, -2, BASE_T+FIN_H+FRAME_T+2],
                     origin='lower', cmap=cmap_geo, aspect='auto', 
                     vmin=vmin_geo, vmax=vmax_geo, alpha=0.9)
    # Zero contour
    ax1.contour(Z, Y, sdf_slice, levels=[0], colors='k', linewidths=0.8)
    # Highlight die
    ax1.add_patch(plt.Rectangle((-DIE/2, -1.2), DIE, 1.2, fc='#333333', ec='#555555'))
    # Fan annotations
    top = BASE_T + FIN_H
    ax1.add_patch(plt.Circle((0, top + 0.5*FRAME_T), FAN_HUB_R, fill=False, ec='#555555', ls='--', lw=0.8))
    ax1.add_patch(plt.Circle((0, top + 0.5*FRAME_T), FAN_TIP_R, fill=False, ec='#555555', ls='--', lw=0.8))
    ax1.add_patch(plt.Rectangle((-HALF, top), 2*HALF, FRAME_T, fill=False, ec='#555555', lw=0.8))
    
    ax1.set_xlabel('z (mm)')
    ax1.set_ylabel('height (mm)')
    ax1.set_title('Geometry: SDF distance (mm)')
    ax1.set_xlim(-HALF-2, HALF+2)
    ax1.set_ylim(-2, BASE_T+FIN_H+FRAME_T+2)
    cbar1 = fig.colorbar(im1, ax=ax1, label='SDF (mm)', shrink=0.8)
    
    # ===== Panel 2: Temperature + heat flux =====
    vmin_T, vmax_T = T_AIR, max(T_slice.max(), base_t + 2)
    im2 = ax2.imshow(T_slice, extent=[-HALF-2, HALF+2, -2, BASE_T+FIN_H+FRAME_T+2],
                     origin='lower', cmap='inferno', aspect='auto', vmin=vmin_T, vmax=vmax_T)
    # Temperature contours
    cs = ax2.contour(Z, Y, T_slice, levels=10, colors='white', linewidths=0.4, alpha=0.6)
    ax2.clabel(cs, fmt='%.0f', fontsize=5)
    # Heat flux streamlines (sample every 8th point for clarity)
    step = 8
    ax2.streamplot(z_coords[::step], y_coords[::step], 
                   qz[::step, ::step], -qy[::step, ::step],
                   color='cyan', linewidth=0.5, density=1.5, arrowsize=0.7)
    # Same annotations
    ax2.add_patch(plt.Rectangle((-DIE/2, -1.2), DIE, 1.2, fc='#333333', ec='white', lw=0.5))
    ax2.add_patch(plt.Circle((0, top + 0.5*FRAME_T), FAN_HUB_R, fill=False, ec='white', ls='--', lw=0.5))
    ax2.add_patch(plt.Circle((0, top + 0.5*FRAME_T), FAN_TIP_R, fill=False, ec='white', ls='--', lw=0.5))
    ax2.add_patch(plt.Rectangle((-HALF, top), 2*HALF, FRAME_T, fill=False, ec='white', lw=0.5))
    
    ax2.set_xlabel('z (mm)')
    ax2.set_ylabel('height (mm)')
    ax2.set_title('Temperature (°C) + heat flux')
    ax2.set_xlim(-HALF-2, HALF+2)
    ax2.set_ylim(-2, BASE_T+FIN_H+FRAME_T+2)
    cbar2 = fig.colorbar(im2, ax=ax2, label='Temperature (°C)', shrink=0.8)
    
    # ===== Panel 3: Airflow velocity =====
    # Air velocity magnitude
    vmin_u, vmax_u = 0, max(u_slice.max(), 5.0)
    im3 = ax3.imshow(u_slice, extent=[-HALF-2, HALF+2, -2, BASE_T+FIN_H+FRAME_T+2],
                     origin='lower', cmap='Blues', aspect='auto', vmin=vmin_u, vmax=vmax_u)
    # Pressure streamlines (air flows from high to low pressure)
    step = 8
    # Pressure gradient gives flow direction
    dp_dy = np.gradient(p_slice, y_coords[1] - y_coords[0], axis=0)
    dp_dz = np.gradient(p_slice, z_coords[1] - z_coords[0], axis=1)
    ax3.streamplot(z_coords[::step], y_coords[::step],
                   -dp_dz[::step, ::step], dp_dy[::step, ::step],
                   color='#1f2a44', linewidth=0.5, density=1.5, arrowsize=0.7)
    # Annotations
    ax3.add_patch(plt.Rectangle((-DIE/2, -1.2), DIE, 1.2, fc='#333333', ec='white', lw=0.5))
    ax3.add_patch(plt.Circle((0, top + 0.5*FRAME_T), FAN_HUB_R, fill=False, ec='white', ls='--', lw=0.5))
    ax3.add_patch(plt.Circle((0, top + 0.5*FRAME_T), FAN_TIP_R, fill=False, ec='white', ls='--', lw=0.5))
    ax3.add_patch(plt.Rectangle((-HALF, top), 2*HALF, FRAME_T, fill=False, ec='white', lw=0.5))
    # Mark fan annulus inlet region
    ax3.add_patch(plt.Circle((0, top + 0.5*FRAME_T), FAN_TIP_R, fill=False, ec='#1f2a44', ls=':', lw=0.8))
    
    ax3.set_xlabel('z (mm)')
    ax3.set_ylabel('height (mm)')
    ax3.set_title('Air velocity (m/s) + streamlines')
    ax3.set_xlim(-HALF-2, HALF+2)
    ax3.set_ylim(-2, BASE_T+FIN_H+FRAME_T+2)
    cbar3 = fig.colorbar(im3, ax=ax3, label='Velocity (m/s)', shrink=0.8)
    
    # Header: what this frame is.
    obj_val = ev.J + MASS_WEIGHT * _fin_mass_kg(phi)
    if hud:
        label = "optimum" if hud["final"] else f"iteration {int(round(hud['it']))}"
        fig.suptitle("Optimised CPU cooler — aluminium gyroid (mass–temperature trade-off)\n"
                     f"{label}   ·   die {ev.t_die:.1f} °C   ·   R_th {ev.r_th:.3f} K/W   ·   "
                     f"fin {1e3 * _fin_mass_kg(phi):.0f} g   ·   {ev.cfm:.1f} CFM   ·   "
                     f"objective {obj_val:.2f} (ΔT + {MASS_WEIGHT:g} × mass_kg)", fontsize=13)
        _draw_hud_charts(fig, gs, hud, ev.t_die, 1e3 * _fin_mass_kg(phi))
    else:
        fig.suptitle(f"Optimised CPU Cooler — objective {obj_val:.2f}  Die {ev.t_die:.1f}°C  "
                     f"Mass {1e3 * _fin_mass_kg(phi):.0f}g  R_th {ev.r_th:.3f} K/W  CFM {ev.cfm:.1f}", fontsize=12)

    # Convert to RGB array
    fig.canvas.draw()
    buf = fig.canvas.tostring_argb()
    rgb = np.frombuffer(buf, dtype=np.uint8)
    w, h = fig.canvas.get_width_height()
    rgb = rgb.reshape(h, w, 4)[:, :, 1:]  # Drop alpha channel (ARGB -> RGB)
    plt.close(fig)
    assert (w, h) == tuple(size), f"frame is {w}x{h}, expected {size[0]}x{size[1]}"
    return rgb


def _draw_hud_charts(fig, gs, h, t_now, mass_now):
    """The chart row: die temperature and fin mass against iteration, and the
    trade-off between them (fixed axes, so nothing jitters as it fills in).

    h: it, final, all_iters, all_t, all_mass (kg), base_t, base_mass (kg).
    t_now, mass_now (g): the current, interpolated values, so the line moves
    smoothly between keyframes.
    """
    muted, orange, blue, green = "#60606a", "#c4622d", "#2d78c4", "#1f9d5c"
    iters, temps, mass = h["all_iters"], h["all_t"], h["all_mass"] * 1e3
    base_t, base_m = h["base_t"], h["base_mass"] * 1e3
    last = max(iters[-1], 1)
    keep = iters <= h["it"]
    xi = np.append(iters[keep], h["it"])
    xt, xm = np.append(temps[keep], t_now), np.append(mass[keep], mass_now)

    def style(ax, title, xlabel, ylabel):
        ax.set_title(title, fontsize=11, loc="left")
        ax.set_xlabel(xlabel, fontsize=9, color=muted)
        ax.set_ylabel(ylabel, fontsize=9, color=muted)
        ax.tick_params(labelsize=8, colors=muted)
        ax.grid(alpha=0.25, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    pad_t = 0.04 * (max(temps.max(), base_t) - min(temps.min(), base_t) + 1.0)
    pad_m = 0.04 * (max(mass.max(), base_m) - min(mass.min(), base_m) + 1.0)
    t_lim = (min(temps.min(), base_t) - pad_t, max(temps.max(), base_t) + pad_t)
    m_lim = (min(mass.min(), base_m) - pad_m, max(mass.max(), base_m) + pad_m)

    ax = fig.add_subplot(gs[1, 0])
    ax.axhline(base_t, color="#969696", lw=1, ls="--")
    ax.text(1.03 * last, base_t, f"best uniform at the final mass, {base_t:.1f} °C ", ha="right", va="bottom", fontsize=8, color=muted)
    ax.plot(xi, xt, color=orange, lw=2)
    ax.plot(xi[-1:], xt[-1:], "o", color=orange, mec="white", ms=7, zorder=5)
    ax.set(xlim=(0, 1.03 * last), ylim=t_lim)
    style(ax, "Die temperature", "iteration", "°C")

    ax = fig.add_subplot(gs[1, 1])
    ax.axhline(base_m, color="#969696", lw=1, ls="--")
    ax.text(1.03 * last, base_m, f"best uniform, {base_m:.0f} g ", ha="right", va="bottom", fontsize=8, color=muted)
    ax.plot(xi, xm, color=blue, lw=2)
    ax.plot(xi[-1:], xm[-1:], "o", color=blue, mec="white", ms=7, zorder=5)
    ax.set(xlim=(0, 1.03 * last), ylim=m_lim)
    style(ax, "Fin mass", "iteration", "g")

    ax = fig.add_subplot(gs[1, 2])
    ax.plot(xm, xt, color=orange, lw=2)
    ax.plot(base_m, base_t, "o", color="#969696", mec="#646464", ms=8, zorder=4)
    ax.annotate(f"best uniform\n{base_m:.0f} g, {base_t:.1f} °C", (base_m, base_t), xytext=(8, -26),
                textcoords="offset points", fontsize=8, color=muted)
    ax.plot(xm[-1:], xt[-1:], "o", color=green, mec="white", ms=9, zorder=5)
    ax.annotate("better", xy=(0.06, 0.08), xytext=(0.22, 0.24), xycoords="axes fraction", fontsize=9, color=green,
                arrowprops=dict(arrowstyle="->", color=green, lw=1.4), ha="left")
    ax.set(xlim=m_lim, ylim=t_lim)
    style(ax, "Trade-off", "fin mass (g)", "die temperature (°C)")


def render_evolution(path: Path = VIDEO_MP4, res=(1920, 1080), fps=30, seconds=20.0, hold=4.0):
    """Render the lattice evolving from a near-solid block to the optimum.

    Static cross-section view at x=0 (through die center). Three panels:
    left = geometry SDF, middle = temperature + heat flux, right = airflow.
    Charts at bottom: die temp vs iter, fin mass vs iter, Pareto trade-off.
    The optimiser trades off die temperature against fin mass (MASS_WEIGHT = 40 K/kg).
    Comparison is against the best uniform gyroid at the optimiser's final mass.
    Starts from START_PHI (a uniform block).
    """
    import imageio

    scene = build_cooler_scene(res=res, show_controls=False, headless=True, plots=False)
    cooler, fr = scene.cooler, scene.cooler_frames
    model = scene.cooler_model  # physics model for temperature evaluation
    phi_k, g_k, w_k = fr["phi"].astype(np.float64), fr["g"].astype(np.float64), fr["w"].astype(np.float64)
    iters, t_k, r_k = fr["iters"], fr["t_die"], fr["r_th"]
    mass_k = fr["mass"]
    base_t = float(scene.cooler_final[3]["base_t_die"])
    base_mass = float(scene.cooler_final[3].get("base_mass", mass_k[-1]))
    plugs = cooler.plug_count[None]
    scene.precompile()

    n = int(round(seconds * fps))
    n_evolve = n - int(round(hold * fps))
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(str(path), fps=fps, codec="libx264", quality=8, macro_block_size=None)
    print(f"[cooler] rendering {n} frames ({len(iters)} keyframes, iterations 0–{iters[-1]}) to {path}")
    try:
        for f in range(n):
            if f < n_evolve:
                u = f / max(n_evolve - 1, 1) * (len(iters) - 1)
                i = min(int(u), len(iters) - 2)
                a = _ease(u - i)
                phi = (1 - a) * phi_k[i] + a * phi_k[i + 1]
                g = (1 - a) * g_k[i] + a * g_k[i + 1]
                w = (1 - a) * w_k[i] + a * w_k[i + 1]
                it = (1 - a) * iters[i] + a * iters[i + 1]
                t_die = (1 - a) * t_k[i] + a * t_k[i + 1]
                r_th = (1 - a) * r_k[i] + a * r_k[i + 1]
                mass_g = (1 - a) * mass_k[i] * 1e3 + a * mass_k[i + 1] * 1e3
                cooler.plug_count[None] = 0
                final = False
            else:
                phi, g, w, s = scene.cooler_final
                it, t_die, r_th = iters[-1], t_k[-1], r_k[-1]
                mass_g = mass_k[-1] * 1e3
                cooler.plug_count[None] = plugs
                final = True
            cooler.set_design(phi, g, w)

            # One figure per frame: cross-section panels and the chart row.
            hud = dict(it=it, final=final, all_iters=fr["all_iters"], all_t=fr["all_t_die"],
                       all_mass=fr["all_mass"], base_t=base_t, base_mass=base_mass)
            rgb = _render_cross_section(cooler, phi, g, model, base_t, hud=hud, size=tuple(res))
            writer.append_data(np.ascontiguousarray(rgb))
            if f % 30 == 0:
                print(f"[cooler]   frame {f}/{n}")
    finally:
        writer.close()
    print(f"[cooler] wrote {path}")
    return path


if __name__ == "__main__":
    if "--fit" in sys.argv:
        build_cooler_scene(headless=True, plots=False, fit=True)
    elif "--video" in sys.argv:
        if "--fresh" in sys.argv:
            design(fresh=True)
        render_evolution()
    else:
        build_cooler_scene(fresh="--fresh" in sys.argv).start()
