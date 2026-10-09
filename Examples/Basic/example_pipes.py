"""
Pipes and Paths
===============
Tubes, and tubes that follow a path. Four ways to make one:

  Pipe                hollow cylinder: a mean radius and a wall thickness
  Helix               a coil (spring, heat-exchanger coil, worm)
  Spline              a tube along a smooth curve through points, with a
                      radius at every point, so it can swell and pinch
  PipeNetworkBuilder  nodes and edges in, connected Pipe objects out

Layout (2 rows x 3, back to front):

  Back row  — Pipe (upright) · Pipe (tilted 45° with orientation=) · Helix
  Front row — hollow Spline (outer minus inner) · branching Splines
              (smooth union) · a small pipe network: a header and risers

Run:
    python Examples/Basic/example_pipes.py

Startup: about 16 s on a cold kernel cache, about 4.5 s once cached (most
of the cached start is building the Splines, which happens on every run).
"""

import math

import taichi as ti

from fluidform.Primitives import Pipe, Helix, Spline
from fluidform.PipeNetwork import PipeNetworkBuilder
from fluidform.SceneRenderer import Scene, BuildVolume, Camera
from fluidform.Assets.Library import MaterialsLibrary

H = 12.0                      # every piece is about this tall
BACK, FRONT = -12.0, 12.0     # row z positions
XS = [-24.0, 0.0, 24.0]       # column x positions

# The wobbly coil the hollow Spline follows: one full turn through ten
# points, its radius and the tube's radius both varying round the turn.
COIL_PATH, COIL_R = [], []
for i in range(10):
    a = 2.0 * math.pi * i / 9.0
    ring = 3.0 + 0.8 * math.cos(2.0 * a)
    COIL_PATH.append([XS[0] + ring * math.cos(a), 1.5 + H * i / 9.0, FRONT + ring * math.sin(a)])
    COIL_R.append(1.1 + 0.5 * math.sin(3.0 * a))
WALL = 0.3

# The pipe network: a header along x with two risers.
NODES = [[XS[2] - 7.0, 2.0, FRONT],      # 0 header, left end
         [XS[2] - 2.0, 2.0, FRONT],      # 1 tee for the first riser
         [XS[2] + 3.0, 2.0, FRONT],      # 2 elbow into the second riser
         [XS[2] - 2.0, H - 1.0, FRONT],  # 3 top of riser 1
         [XS[2] + 3.0, H - 3.0, FRONT]]  # 4 top of riser 2
EDGES = [(0, 1), (1, 2), (1, 3), (2, 4)]


def quat_z(deg):
    """Unit quaternion (x, y, z, w) for a rotation of `deg` about the Z axis."""
    h = math.radians(deg) / 2.0
    return ti.Vector([0.0, 0.0, math.sin(h), math.cos(h)])


def extend(pts, by=2.0):
    """The same path, carried `by` further straight out of each end."""
    def out(end, prev):
        d = [e - p for e, p in zip(end, prev)]
        n = math.sqrt(sum(c * c for c in d))
        return [e + by * c / n for e, c in zip(end, d)]
    return [out(pts[0], pts[1])] + pts + [out(pts[-1], pts[-2])]


def build_pipe_objects():
    """Every object in the scene, as a list."""
    mat = MaterialsLibrary()

    # ── Back row ────────────────────────────────────────────────────────────
    # Pipe: `radius` is the MEAN radius (the middle of the wall), so this one
    # is 4.4 outside and 3.6 inside. The axis is local +Y.
    upright = Pipe(center=ti.Vector([XS[0], H / 2, BACK]), height=H, radius=4.0, thickness=0.8)
    upright.material = mat.copper

    # orientation= turns the local +Y axis: here 45 degrees about Z. Lifted
    # 0.7 so its lowest rim just touches the plate.
    tilted = Pipe(center=ti.Vector([XS[1], H / 2 + 0.7, BACK]), height=H, radius=3.0, thickness=0.8,
                  orientation=quat_z(45.0))
    tilted.material = mat.stainless_steel

    # Helix: coil radius, total height, rise per turn (pitch), wire thickness.
    coil = Helix(center=ti.Vector([XS[2], H / 2, BACK]), radius=3.5, height=H, pitch=2.0, thickness=0.5)
    coil.material = mat.bronze

    # ── Front row ───────────────────────────────────────────────────────────
    # Spline: a smooth Catmull-Rom curve through the points, with a radius
    # at each one. `subdivisions` sets how finely the curve is cut between
    # points (more = smoother, slower to build); `grid_res` is the size of
    # the grid its distance field is baked into (more = smoother surface).
    # A hollow tube is the same curve twice, the inner one WALL thinner,
    # with one subtraction. Spline ends are rounded, so the inner curve runs
    # a little past both ends to open them.
    r_inner = [r - WALL for r in COIL_R]
    tube = Spline(points=COIL_PATH, radii=COIL_R, subdivisions=16, grid_res=128)
    tube.subtraction(Spline(points=extend(COIL_PATH), radii=[r_inner[0]] + r_inner + [r_inner[-1]],
                            subdivisions=16, grid_res=128))
    tube.material = mat.copper

    # Two Splines joined with a smooth union (k = blend radius) make a branch
    # with a filleted crotch, like a cast or welded Y. The trunk tapers.
    x = XS[1]
    trunk = Spline(points=[[x, 0.0, FRONT], [x, 6.0, FRONT], [x - 2.0, H, FRONT]], radii=[1.6, 1.3, 1.0])
    branch = Spline(points=[[x, 4.5, FRONT], [x + 3.0, 8.5, FRONT + 1.0], [x + 6.0, 10.5, FRONT + 2.0]],
                    radii=[1.1, 0.9, 0.8])
    trunk.union(branch, k=1.2)
    trunk.material = mat.gold

    # PipeNetworkBuilder: give it nodes and edges; build() returns one Pipe
    # per edge, plus a sphere at every node where two or more edges meet,
    # which rounds over the joint (the sphere is solid: joints are plugged).
    net = PipeNetworkBuilder(outer_radius=1.0, wall_thickness=0.25)
    for p in NODES:
        net.add_node(p)
    for e in EDGES:
        net.add_edge(*e)
    segments, joints = net.build()
    for obj in segments + joints:
        obj.material = mat.stainless_steel

    return [upright, tilted, coil, tube, trunk, *segments, *joints]


if __name__ == "__main__":
    scene = Scene(
        name="Pipes and Paths",
        res=(1280, 720),
        build_volume=BuildVolume(center=[0.0, 10.0, 0.0], size=[80.0, 20.0, 50.0], shape='box'),
        camera=Camera(pos=(10.0, 40.0, 62.0), target=(0.0, 5.0, 0.0)),
        show_controls=True,
        objects=build_pipe_objects(),
    )
    scene.start()
