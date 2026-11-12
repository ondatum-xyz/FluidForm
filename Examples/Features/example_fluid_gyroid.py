"""
Gyroid Packed-Bed Filter
========================
A recirculating test rig for a gyroid-lattice filter cartridge. Particle
fluid leaves a feed nozzle, hits a spray deflector, runs down an inlet
funnel, trickles through a gyroid packed bed inside a glass housing and
drains into a sump, where a "pump" lifts the settled fluid back up to the
nozzle so the flow keeps running.

The gyroid is both visual geometry and a physics obstacle: the particles
collide with the same lattice SDF the renderer draws.

What it demonstrates
--------------------
  - FluidSystem stepped by the Scene itself: render() advances the particle
    physics every frame (the controls panel's pause / speed apply to it)
  - A composite collision obstacle. FluidSystem.obstacle takes one object
    with an `evaluate(points)` distance, and `obj.evaluate` is that object's
    own primitive only (CSG is blended by the Scene, not inside it), so
    `FilterRig` below combines the lattice, housing, funnel, deflector, nozzle and sump itself
  - Extra per-frame process physics written as small Taichi kernels over
    the fluid's own fields: Darcy-style drag and dispersion inside the bed,
    a metered feed, and a pump that recycles settled sump fluid
  - Derived geometry: the bed bore, height and cells-across set the gyroid
    period; the funnel, flanges, sump and nozzle all follow from them

Key parameters
--------------
  BED_RADIUS, BED_HEIGHT    packed bed bore and length (mm)
  CELLS_ACROSS              gyroid unit cells across the bore -> period
  GYROID_THICKNESS          wall thickness in level-set units ('skeletal')
  BED_DRAG                  Darcy drag rate in the bed (1/s); sets the
                            superficial velocity g / BED_DRAG
  POOL_SIZE, FEED_RATE      particles in the loop and nozzle flow (1/s)

Layout limits: FluidSystem's spatial hash starts at the origin and its walls
clamp |x|, |z| <= 20, so the rig sits in the +x/+z quadrant around (10, 10).

Run:
    python Examples/Features/example_fluid_gyroid.py

Startup: about 45 s on the first (cold) run while Taichi compiles the
metaball fluid, glass and lattice shaders; about 2.5 s once cached.
About 67 ms a frame at 1280x720 in Direct mode.

build_rig() returns everything a headless script needs; step_process() is
the per-frame process step the run loop below calls before render().
"""

import math
import time

import numpy as np

import taichi as ti

from fluidform.fluid_system import FluidSystem
from fluidform.infills import Gyroid
from fluidform.primitives import Cone, Cylinder, Pipe, Torus
from fluidform.scene_renderer import Scene, BuildVolume, Camera
from fluidform.assets.library import MaterialsLibrary


# ═══════════════════════════════════════════════════════════════════════════
#  Parameters, mm. Everything else is derived from these.
# ═══════════════════════════════════════════════════════════════════════════

AXIS_X, AXIS_Z = 10.0, 10.0   # rig axis (must stay inside FluidSystem's 0..20 band)

BED_RADIUS = 5.0              # bore of the cartridge housing
BED_HEIGHT = 15.0
CELLS_ACROSS = 2.5            # gyroid cells across the bore
GYROID_THICKNESS = 0.25       # 'skeletal' = thin double-sided wall, two open channel sets

WALL = 0.5                    # housing / funnel / sump wall
SUMP_RADIUS = 8.5             # also the funnel mouth radius
SUMP_HEIGHT = 3.0
DRAIN_GAP = 2.0               # free fall from bed outlet to sump rim
FUNNEL_HEIGHT = 5.0
NOZZLE_RADIUS = 1.5
NOZZLE_GAP = 4.0              # nozzle exit above the funnel mouth

PARTICLE_RADIUS = 0.15
POOL_SIZE = 7000              # total particles circulating in the loop
FEED_RATE = 1000.0            # particles per second through the nozzle
BED_DRAG = 3.0                # 1/s -> terminal speed in the bed ~ 9.8 / 3 = 3.3 mm/s
DISPERSION = 1.5              # mm/s random sideways kick per 1/30 s step in the bed

# Derived
GYROID_PERIOD = 2.0 * BED_RADIUS / CELLS_ACROSS     # 4.0 mm at the defaults
BED_BOTTOM = SUMP_HEIGHT + DRAIN_GAP
BED_TOP = BED_BOTTOM + BED_HEIGHT
FUNNEL_TOP = BED_TOP + FUNNEL_HEIGHT
NOZZLE_EXIT = FUNNEL_TOP + NOZZLE_GAP
NOZZLE_LENGTH = 6.0
DEFLECTOR_HEIGHT = 2.0
DEFLECTOR_RADIUS = 0.4 * BED_RADIUS
DEFLECTOR_DROP = 0.4 * FUNNEL_HEIGHT    # tip depth below the funnel mouth

# Settled-sump test for the pump and the drag band reaching just above the bed
# so particles arriving from the funnel are already slow at the first wall.
SETTLE_HEIGHT = 0.6
SETTLE_SPEED = 1.0
DRAG_ABOVE_BED = 1.0


def _at(y):
    """World position on the rig axis at height y."""
    return ti.Vector([AXIS_X, y, AXIS_Z])


class FilterRig:
    """Collision geometry plus the rig's process steps.

    `evaluate(points)` is the union of every wetted surface, written out
    explicitly because an object's own distance ignores the CSG the Scene
    blends in at render time. FluidSystem.update() calls it on the particles
    (NumPy, or the GPU for big counts) to collide them with the rig.
    """

    def __init__(self, **parts):
        for name, obj in parts.items():
            setattr(self, name, obj)
        self.rng = np.random.default_rng(0)

    def evaluate(self, p, backend="numpy"):
        e = lambda o: o.evaluate(p, backend=backend)
        lattice = np.maximum(e(self.bed_bound), e(self.gyroid))
        funnel = np.maximum(e(self.funnel), -e(self.funnel_bore))
        d = np.minimum(lattice, e(self.housing))
        d = np.minimum(d, funnel)
        d = np.minimum(d, e(self.deflector))
        d = np.minimum(d, e(self.nozzle))
        return np.minimum(d, e(self.sump))

    def bed_flow(self, fluid, damp, kick):
        # Darcy drag: in a packed bed the resistance is linear in velocity,
        # so each step decays velocity towards the terminal g / BED_DRAG.
        # The sideways kick stands in for mechanical dispersion; without it
        # particles (which don't push on each other) settle for good on the
        # flat cut tops of the lattice walls.
        n = fluid.count
        p, v = fluid.positions[:n], fluid.velocities[:n]
        r = np.hypot(p[:, 0] - AXIS_X, p[:, 2] - AXIS_Z)
        inside = np.nonzero((r < BED_RADIUS) & (p[:, 1] > BED_BOTTOM) & (p[:, 1] < BED_TOP + DRAG_ABOVE_BED))[0]
        v[inside] *= damp
        v[inside, 0] += (self.rng.random(len(inside)) - 0.5) * 2.0 * kick
        v[inside, 2] += (self.rng.random(len(inside)) - 0.5) * 2.0 * kick

    def pump(self, fluid, quota):
        # Lift up to `quota` settled sump particles back into the nozzle.
        n = fluid.count
        p, v = fluid.positions[:n], fluid.velocities[:n]
        settled = np.nonzero((p[:, 1] < SETTLE_HEIGHT) & (np.linalg.norm(v, axis=1) < SETTLE_SPEED))[0][:quota]
        jitter = self.rng.random((len(settled), 3)) - (0.5, 0.0, 0.5)
        p[settled] = np.array([AXIS_X, NOZZLE_EXIT + 0.5, AXIS_Z]) + jitter * (NOZZLE_RADIUS, 1.5, NOZZLE_RADIUS)
        v[settled] = (0.0, -3.0, 0.0)


def build_rig():
    """Build the rig. Returns (objects, build_volume, fluid, rig)."""
    mat = MaterialsLibrary()

    # ── Packed bed: gyroid clipped to the housing bore ─────────────────────
    bed_mid = BED_BOTTOM + 0.5 * BED_HEIGHT
    bed_bound = Cylinder(radius=BED_RADIUS, height=BED_HEIGHT, center=_at(bed_mid))
    gyroid = Gyroid(period=GYROID_PERIOD, thickness=GYROID_THICKNESS,
                    center=_at(bed_mid), lattice_type='skeletal')
    bed = bed_bound.intersection(gyroid)
    bed.material = mat.copper

    # ── Glass housing and its end flanges ──────────────────────────────────
    # Flush with the bed top so it leaves no ledge inside the funnel throat;
    # the extra 0.5 below hides the lattice's cut edge behind the flange.
    housing = Pipe(height=BED_HEIGHT + 0.5, radius=BED_RADIUS + 0.5 * WALL,
                   thickness=WALL, center=_at(bed_mid - 0.25))
    housing.material = mat.clear_glass

    flange_r = BED_RADIUS + WALL + 0.4
    flanges = [Torus(center=_at(y), tx=flange_r, ty=0.6) for y in (BED_BOTTOM, BED_TOP)]
    for f in flanges:
        f.material = mat.stainless_steel

    # ── Inlet funnel: hollow cone from housing bore up to the sump radius ──
    funnel_mid = BED_TOP + 0.5 * FUNNEL_HEIGHT
    funnel = Cone(radius_1=BED_RADIUS + WALL, radius_2=SUMP_RADIUS + WALL,
                  height=FUNNEL_HEIGHT, center=_at(funnel_mid))
    # The bore runs well past both ends along the same slope. A bore only
    # just taller than the cone leaves max(cone, -bore) a few tenths above
    # zero across each opening: a phantom lid the particles would sit on.
    ext = 1.5
    slope = (SUMP_RADIUS - BED_RADIUS) / FUNNEL_HEIGHT
    funnel_bore = Cone(radius_1=BED_RADIUS - ext * slope, radius_2=SUMP_RADIUS + ext * slope,
                       height=FUNNEL_HEIGHT + 2.0 * ext, center=_at(funnel_mid))
    funnel.subtraction(funnel_bore, k=0.0)
    funnel.material = mat.stainless_steel

    # ── Spray deflector: tip-up cone that throws the jet onto the funnel ───
    # Its tip sits below the funnel mouth so the spray can't clear the rim.
    deflector = Cone(radius_1=DEFLECTOR_RADIUS, radius_2=0.05, height=DEFLECTOR_HEIGHT,
                     center=_at(FUNNEL_TOP - DEFLECTOR_DROP - 0.5 * DEFLECTOR_HEIGHT))
    deflector.material = mat.gold

    # ── Feed nozzle ────────────────────────────────────────────────────────
    nozzle = Pipe(height=NOZZLE_LENGTH, radius=NOZZLE_RADIUS + 0.5 * WALL, thickness=WALL,
                  center=_at(NOZZLE_EXIT + 0.5 * NOZZLE_LENGTH))
    nozzle.material = mat.stainless_steel

    # ── Sump: an open ring on the floor (the fluid floor is y = 0) ─────────
    sump = Pipe(height=SUMP_HEIGHT, radius=SUMP_RADIUS + 0.5 * WALL, thickness=WALL,
                center=_at(0.5 * SUMP_HEIGHT))
    sump.material = mat.black_anodized

    # Support legs from sump rim to the lower flange (visual only).
    legs = []
    for k in range(3):
        a = 2.0 * math.pi * k / 3.0
        r = flange_r
        leg = Cylinder(radius=0.35, height=DRAIN_GAP,
                       center=ti.Vector([AXIS_X + r * math.cos(a), SUMP_HEIGHT + 0.5 * DRAIN_GAP,
                                         AXIS_Z + r * math.sin(a)]))
        leg.material = mat.black_anodized
        legs.append(leg)

    # ── Fluid ──────────────────────────────────────────────────────────────
    # Hash domain just covers the rig (x, z in 0..20, y up to the nozzle):
    # the hash rebuild scans every cell each frame, so smaller is cheaper.
    fluid = FluidSystem(max_particles=POOL_SIZE,
                        domain_size=(20, int(NOZZLE_EXIT + NOZZLE_LENGTH) + 2, 20),
                        radius=PARTICLE_RADIUS)

    rig = FilterRig(bed_bound=bed_bound, gyroid=gyroid, housing=housing,
                    funnel=funnel, funnel_bore=funnel_bore, deflector=deflector,
                    nozzle=nozzle, sump=sump)
    fluid.obstacle = rig
    rig.fed = 0          # particles spawned so far
    rig.pump_carry = 0.0  # fractional pump quota carried between frames

    objects = [fluid, bed, housing, funnel, deflector, nozzle, sump] + flanges + legs
    bv = BuildVolume(center=[AXIS_X, 0.5 * (NOZZLE_EXIT + NOZZLE_LENGTH), AXIS_Z],
                     size=[2.5 * SUMP_RADIUS, NOZZLE_EXIT + NOZZLE_LENGTH + 2.0, 2.5 * SUMP_RADIUS])
    return objects, bv, fluid, rig


def step_process(fluid, rig, dt):
    """Feed, bed drag/dispersion and pump for one frame of length dt (seconds).

    The gravity/collision step itself is done by Scene.render() (or by
    fluid.update(dt) in a script without a Scene).
    """
    n_new = int(FEED_RATE * dt)
    # Fill the loop from the nozzle until the pool is used up, then the
    # pump takes over at the same rate. spawn_cube doesn't clamp its count.
    n_new = min(n_new, POOL_SIZE - rig.fed)
    if n_new > 0:
        fluid.spawn_cube(n_new, _at(NOZZLE_EXIT + 1.0), 1.8)
        rig.fed += n_new
    else:
        rig.pump_carry += FEED_RATE * dt
        quota = int(rig.pump_carry)
        rig.pump_carry -= quota
        if quota > 0:
            rig.pump(fluid, quota)
    rig.bed_flow(fluid, math.exp(-BED_DRAG * dt), DISPERSION * math.sqrt(dt * 30.0))


if __name__ == "__main__":
    objects, build_volume, fluid, rig = build_rig()

    renderer = Scene(
        name="Gyroid Packed-Bed Filter",
        res=(1280, 720),
        camera=Camera(pos=(AXIS_X + 34.0, 24.0, AXIS_Z + 34.0),
                      target=(AXIS_X, 0.45 * NOZZLE_EXIT, AXIS_Z)),
        build_volume=build_volume,
        show_controls=True,
        objects=objects,
    )

    is_compiled = False
    prev = time.perf_counter()
    while renderer.window.running:
        if not is_compiled:
            renderer.precompile()
            is_compiled = True
            prev = time.perf_counter()
            continue
        now = time.perf_counter()
        # Same clamp and speed scaling render() applies to the fluid step.
        dt = min(now - prev, 1.0 / 30.0) * renderer.fluid_speed
        prev = now
        if not renderer.fluid_paused:
            step_process(fluid, rig, dt)
        renderer.camera.update(renderer.window, renderer.handle_input)
        renderer.render()
        renderer.show()
