"""Coral heat-exchanger cores: cross-sections that evolve along the axis.

Two cores built from `fluidform.evolving_section`, a solid whose 2D
cross-section changes continuously along its length, side by side. Two of
the scene's slice planes section them: one lengthwise (z = 0), one across
the axis. Drag the second (Slicing tab, slice 1) up and down the cores to
watch the cross-section evolve; `--sections` also lays a filmstrip of each
core's sections in front of it.

    * Budding coral (left) — one circuit plus a shell. A single round
      channel pinches and divides, again and again, into 64 lobed channels
      (`SplittingSection`). Hot fluid (red) in the channels, cold fluid
      (blue) round them inside the flaring skin, copper walls between.
      Channel diameters follow Murray's law at every split, and a slow
      twist spirals the bundle like a coral branch. One round inlet at the
      bottom, a face of channels at the top: the photo-style manifold.

    * Vortex labyrinth (right) — two interleaved circuits. The section
      starts as a disc split down the middle, hot one side and cold the
      other. Up the axis, nested vortices twist the interface into spirals
      with spirals on them (`FingeringSection`), then untwist it, so both
      ends are plain halves again: one simple port per fluid at each end,
      counterflow, and a labyrinth in between. The vortices are twist maps,
      continuous and invertible, so each fluid stays one connected region in
      every section: there's nowhere for a dead pocket to form. It twists
      harder than the first version (swirl 1.25 turns, not 1.0, with a
      0.55 mm wall, not 0.7): the interface peaks at 7.2x its plain length
      (was 5.4x), in a 240 mm core (was 230 mm, set by the 45° lean limit).
      Past this the stripes outgrow the wall and pinch a fluid into pieces.

    * Budding that fills a circle (`disc`, optional) — the budding core's
      channels sit on a grid and fill a rectangle in a round skin; this
      one lays the 64 out to fill the circle (`DiscSplittingSection`).

    * Coral maze — one circuit. A channel grows branches tip-first until it
      fills the section as a maze, then retracts (`MazeSection`).

    * Budding into mazes (`chain`, optional) — one channel buds into 8,
      then every bud grows its own maze in its own cell (`ChainSection`).
      Both fluids stay connected; it can't retract, so it's one-way.

Name cores on the command line (`budding maze labyrinth tri chain`) to
choose; the default is the first three (`budding maze labyrinth`; the others are `tri`, `chain`, `disc`).

The same generator gives every part of a core, thresholded three ways
(channels F < 0, wall 0..t, the rest), so the parts can never overlap or
leave a gap.

At startup each core prints a section report: at each station, how many
pieces each fluid is in (after the wall is carved), and the wetted
perimeter, the interface length that the wall spans. The perimeter
integrated along the axis is the heat-transfer area. The startup report
samples at 0.1 mm (`REPORT_RESOLUTION`) to start quickly; the default 0.05 mm
is twice as fine on the wall thickness.
Use `section_report` to check your own settings: a fluid that splits into
more pieces than it should means the section has been pushed past what the
wall thickness allows.

Printing: each core prints axis-up, and is long enough that its walls
lean at most ~41° from the axis (the report's last column). The walls are
`wall` thick in every cross-section, i.e. in every printed layer.

Why this is a Basic example (a feature demo, not an engineering claim):
it used to sit in Examples/Advanced, where every example has to beat a
conventional part by at least 2x on a modelled metric. As oil coolers
(ISO VG 46 oil against 50/50 water-glycol, Shah & London laminar
developing-flow Nu and apparent friction, epsilon-NTU, TEMA fouling) these
cores don't, against a 1/4"-tube shell-and-tube in the same envelope:

    * the vortex labyrinth: about 7x WORSE. Its passages bottom out at a
      hydraulic diameter of about 12 mm in the 48 mm disc (UA ~5.6 W/K vs
      ~39 W/K). Twisting harder pinches each fluid into 80-2000 pieces
      once the 0.7 mm wall is carved.
    * the budding core, tuned to 256 Murray channels, 0.7 mm walls and 1 mm
      coolant gaps in a square shell (UA ~35 W/K in 71 x 71 x 300 mm):
      about 1.4x per volume against a Kern-method shell-and-tube, and about
      2x only if the baseline is derated with Bell-Delaware leakage
      factors.

Laminar viscous oil in straight ducts, plus a printable 0.7 mm wall, caps
the surface density near a shell-and-tube's. What budding does win at,
splitting one flow evenly into many, is the subject of
Advanced/example_coral_vent.py.

Run:
    python Examples/Basic/example_coral_cores.py              # cores
    python Examples/Basic/example_coral_cores.py --sections   # + filmstrips

Startup: about 30 s, most of it the section reports (NumPy) and the
labyrinth's distance-table bake (about 20 s) on every start.
"""

import math

import numpy as np

from fluidform.evolving_section import (ChainSection, DiscSplittingSection, EvolvingSection, FingeringSection, MazeSection, SectionStrip,
                                       SplittingSection)
from fluidform.geometry_object import Material
from fluidform.ir.sections import _GENS
from fluidform.scene_renderer import BuildVolume, Camera, Scene

# ── Materials (as the other heat-exchanger examples) ─────────────────────────
HOT = dict(color=(0.85, 0.08, 0.08), ior=1.33)
COLD = dict(color=(0.08, 0.22, 0.90), ior=1.33)


def _glass(color, ior) -> Material:
    return Material(color=tuple(color), alpha=0.3, metallic=0.0, roughness=0.0, ior=ior)


def _copper() -> Material:
    return Material(color=(0.86, 0.45, 0.28), alpha=1.0, metallic=1.0, roughness=0.3, ior=1.45)


# ── Cores ────────────────────────────────────────────────────────────────────

def budding_section(levels=6, start_diameter=14.0, width=64.0, lobes=4, lobe_depth=0.15):
    """One channel budding into 2**levels lobed channels."""
    return SplittingSection(levels=levels, start_diameter=start_diameter, width=width,
                            motif="lobed", lobes=lobes, lobe_depth=lobe_depth,
                            s_start=0.08, s_end=0.85, overlap=0.6)


def maze_section(radius=24.0, seed=1):
    """One channel growing coral-like branches into a maze, and back."""
    return MazeSection(radius=radius, seed=seed, symmetric=True)


def chain_section(wall=0.7, levels=3, width=56.0, channel=0.9, seed=3):
    """One channel budding into 8, then a maze growing in each bud's own
    cell. Corridors are `channel` wide and a cell is wide enough to leave
    the cold passages (0.6 mm) between corridors once walled."""
    bud = SplittingSection(levels=levels, start_diameter=8.0, width=width, s_start=0.05, s_end=0.4)
    return ChainSection(bud, cell=channel + 2.0 * wall + 0.6, channel_width=channel, branchiness=0.5,
                        straightness=0.3, seed=seed, maze_start=0.45)


def disc_section(levels=6, radius=26.0):
    """One channel budding into 64, laid out to fill a circle (an equal-
    area bisection of the disc) instead of the budding core's rectangle."""
    return DiscSplittingSection(levels=levels, radius=radius, start_diameter=8.0, s_start=0.08, s_end=0.85)


def tri_section(levels=3, width=72.0):
    """One channel budding into 27 by 3-way splits, in clusters. (Not
    self-supporting axis-up: see SplittingSection.)"""
    return SplittingSection(levels=levels, arity=3, start_diameter=14.0, width=width, motif="lobed",
                            lobes=6, lobe_depth=0.12, s_start=0.08, s_end=0.85)


def labyrinth_section(radius=24.0, levels=3, branching=4, swirl=1.25, decay=0.5, wall=0.55):
    """Two fluids either side of an interface that grows nested spirals,
    with its wall's faces (±wall/2) baked for the distance bound."""
    return FingeringSection(radius=radius, levels=levels, branching=branching, swirl=swirl,
                            decay=decay, symmetric=True, bake_levels=(-0.5 * wall, 0.5 * wall))


def core_parts(section, length, wall, skin, two_fluid, x, twist=0.0):
    """Hot fluid, wall (with the skin) and cold fluid of one core, standing
    on the floor at (x, 0, 0). One circuit: channels are F < 0, the wall
    is outside them. Two circuits: the wall is centred on the interface."""
    lo, hi = (-0.5 * wall, 0.5 * wall) if two_fluid else (0.0, wall)
    common = dict(length=length, twist=twist, center=(x, 0.0, 0.0))
    hot = EvolvingSection(section, band=(None, lo), name="Hot fluid", **common)
    walls = EvolvingSection(section, band=(lo, hi), skin=skin, name="Wall", **common)
    cold = EvolvingSection(section, band=(hi, None), name="Cold fluid", **common)
    hot.material, walls.material, cold.material = _glass(**HOT), _copper(), _glass(**COLD)
    hot.printed = cold.printed = False
    return [hot, walls, cold], (lo, hi)


# ── Section report ───────────────────────────────────────────────────────────

REPORT_RESOLUTION = 0.1     # mm: the startup report's grid (section_report's default is 0.05)

def section_report(section, band, length, twist=0.0, stations=11, resolution=0.05):
    """Sample the section at `stations` points along the axis on a grid of
    `resolution` mm (keep it well under the wall thickness). For each,
    return s, the pieces each fluid is in once the wall `band = (lo, hi)`
    is carved out, the wetted perimeter (mm) of each fluid's side of the
    wall, and `thinnest_wall` / `thickest_wall`: the 1st / 99th-percentile
    wall thickness in mm (twice the distance to the wall's edge along its
    centre ridge, good to about one `resolution`). The wall follows a
    distance *estimate*, which tight curls can run ahead of or behind, so
    it can come out thinner or thicker than `hi - lo`. Needs scipy for the pieces and the wall (-1 without it).
    Also `lean`: the steepest the wall leans from the axis, in degrees, for
    a core of `length` (with `twist`). Printed axis-up, over 45° is an
    overhang: lengthen the core or slow the section's evolution."""
    try:
        from scipy import ndimage
    except ImportError:
        ndimage = None
    R = section.max_radius
    n = int(math.ceil(2.0 * R / resolution)) + 2
    h = 2.0 * R / (n - 2)
    lo, hi = band

    gen = _GENS[type(section)](section)
    ij = (np.arange(n) - 0.5 * (n - 1)) * h
    pts = np.stack(np.meshgrid(ij, ij, indexing="ij"), axis=-1).reshape(-1, 2)
    rho = np.linalg.norm(pts, axis=1)
    custom_env = hasattr(section, "envelope_dist_py")

    def sample(s):
        """F / |grad F|, the envelope distance and the wall's lean on the grid at
        station s. The generator runs only inside the envelope, and the lean only
        on the wall, which is all the report reads."""
        sv = np.full(len(pts), s)
        env = gen.np_envelope_dist(pts, sv)[0] if custom_env else rho - gen.np_envelope(np.array([s]))[0][0]
        inside = env < -h
        q = pts[inside]
        f, g, _ = gen.np_eval(q, sv[:len(q)])
        g = np.maximum(g, 1e-6)
        d = np.full(len(pts), np.nan)
        d[inside] = f / g
        # How far the wall's faces move per mm of axis: the actual rate
        # of change of F along the axis (by central difference; a
        # generator's own |dF/ds| may be a loose bound), over its
        # in-section slope. Twist moves points |p| per radian.
        wall = (d[inside] >= lo) & (d[inside] <= hi)
        qw, gw = q[wall], g[wall]
        s0, s1 = max(s - 1e-3, 0.0), min(s + 1e-3, 1.0)
        df = (gen.np_eval(qw, np.full(len(qw), s1))[0] - gen.np_eval(qw, np.full(len(qw), s0))[0]) / (s1 - s0)
        lean = np.zeros(len(pts))
        idx = np.flatnonzero(inside)[wall]
        lean[idx] = (np.abs(df) + abs(twist) * rho[idx] * gw) / gw / length
        return d.reshape(n, n), env.reshape(n, n), lean.reshape(n, n)

    rows = []
    for s in np.linspace(0.0, 1.0, stations):
        d, env, lean = sample(float(s))
        inside = env < -h
        hot, cold = inside & (d < lo), inside & (d > hi)
        # 8-connected: a finger tip narrower than a grid cell touches its
        # finger only diagonally. (A wall is several cells thick, so this
        # can't join the fluids across one.)
        pieces = [ndimage.label(m, structure=np.ones((3, 3)))[1] if ndimage else -1
                  for m in (hot, cold)]
        # Perimeter of each wall face, from the area of a thin band round it.
        band_w = 2.0 * h
        per = [(inside & (np.abs(d - v) < 0.5 * band_w)).sum() * h * h / band_w for v in (lo, hi)]
        thinnest = thickest = -1.0
        wall = inside & (d >= lo) & (d <= hi)
        if ndimage and wall.any():
            dt = ndimage.distance_transform_edt(wall) * h
            ridge = wall & (dt >= ndimage.maximum_filter(dt, 3) - 1e-9) & (env < -(hi - lo) - 2 * h)
            if ridge.any():
                thinnest, thickest = (float(v) for v in np.quantile(2.0 * dt[ridge], [0.01, 0.99]))
        on_wall = inside & (d >= lo) & (d <= hi)
        steepest = float(np.degrees(np.arctan(lean[on_wall].max()))) if on_wall.any() else 0.0
        rows.append(dict(s=float(s), hot_pieces=pieces[0], cold_pieces=pieces[1],
                         hot_perimeter=per[0], cold_perimeter=per[1], thinnest_wall=thinnest,
                         thickest_wall=thickest, lean=steepest))
    return rows


def print_report(title, rows, length):
    print(f"\n{title}")
    print("     s   pieces hot / cold   wetted perimeter hot / cold (mm)   wall (mm) p1 / p99   lean (°)")
    for r in rows:
        print(f"  {r['s']:4.2f}   {r['hot_pieces']:6d} / {r['cold_pieces']:<6d}"
              f"   {r['hot_perimeter']:12.0f} / {r['cold_perimeter']:<6.0f}"
              f"            {r['thinnest_wall']:4.2f} / {r['thickest_wall']:<4.2f}       {r['lean']:4.0f}")
    s = np.array([r["s"] for r in rows])
    per = np.array([r["hot_perimeter"] for r in rows])
    trapezoid = getattr(np, "trapezoid", None) or np.trapz
    area = trapezoid(per, s * length)
    print(f"  hot-side wetted area ≈ {area / 100:.0f} cm² over {length:g} mm "
          f"({per.max() / max(per[0], 1e-9):.1f}x the inlet's perimeter at its peak)")


# ── Scene ────────────────────────────────────────────────────────────────────

# name: (section factory, two fluids?, length mm, twist rad, title, filmstrip s range)
# Wall thickness a core wants when it isn't given one (mm); the others use build_coral_objects' `wall`.
# The labyrinth's finer stripes need a thinner wall (see labyrinth_section).
CORE_WALL = {"labyrinth": 0.55}

CORES = {
    "budding": (lambda wall: budding_section(), False, 160.0, 0.5,
                "Budding coral: one circuit + shell", (0.0, 1.0)),
    "maze": (lambda wall: maze_section(), False, 180.0, 0.0,
             "Coral maze: one channel grown into a labyrinth, and back", (0.0, 0.5)),
    "labyrinth": (lambda wall: labyrinth_section(wall=wall), True, 240.0, 0.0,
                  "Vortex labyrinth: two circuits", (0.0, 0.5)),
    "disc": (lambda wall: disc_section(), False, 120.0, 0.0,
             "Budding coral that fills a circle: 64 channels in equal-area cells", (0.0, 1.0)),
    "chain": (lambda wall: chain_section(wall=wall), False, 170.0, 0.0,
              "Budding into mazes: a maze in every bud (no re-merge: print axis-up, one way)", (0.0, 1.0)),
    "tri": (lambda wall: tri_section(), False, 140.0, 0.0,
            "3-way budding (not self-supporting axis-up)", (0.0, 1.0)),
}


def build_coral_objects(cores=("budding", "maze", "labyrinth"), wall=None, skin=1.6, sections=False,
                        report=True):
    """The chosen cores (see CORES) in a row along X, and with `sections`
    a filmstrip of each lying in front of it. Each core is long enough
    that its walls lean at most ~41° from the axis."""
    objects, strips, x = [], [], 0.0
    built = []
    for name in cores:
        make, two, length, twist, title, film = CORES[name]
        w = wall if wall is not None else CORE_WALL.get(name, 0.7)
        sec = make(w)
        built.append((name, sec, two, length, twist, title, film, w))
    width = sum(2.0 * (b[1].max_radius + skin) for b in built) + 14.0 * (len(built) - 1)
    x = -0.5 * width
    for k, (name, sec, two, length, twist, title, film, w) in enumerate(built):
        x += sec.max_radius + skin
        parts, band = core_parts(sec, length, w, skin, two, x, twist=twist)
        for o in parts:
            o.info["core"] = title
        objects += parts
        if sections:
            # Filmstrips lie flat in front of the cores. (They double the
            # cold compile: the slice planes show the same, live.)
            strip = SectionStrip(sec, count=6, s_first=film[0], s_last=film[1], thickness=1.2,
                                 scale=0.45, band=band, skin=skin,
                                 center=(0.0, 0.6, 70.0 + 38.0 * k), name=f"Sections: {name}")
            strip.material = _copper()
            strips.append(strip)
        if report:
            print_report(title, section_report(sec, band, length, twist, resolution=REPORT_RESOLUTION), length)
        x += sec.max_radius + skin + 14.0
    return objects + strips


def build_coral_scene(*, res=(1280, 720), show_controls=False, headless=False, theme="Classic",
                      section_height=88.0, **params):
    """The cores on the floor, sectioned by slice 0 (lengthwise, keeping
    z <= 0; off with `sections`, whose filmstrips lie in front, at z > 0)
    and slice 1 (across the axis at `section_height` mm, keeping what's
    below it; None leaves it off)."""
    objects = build_coral_objects(**params)
    sections = params.get("sections", False)
    cores = params.get("cores", ("budding", "maze", "labyrinth"))
    height = max(CORES[c][2] for c in cores)
    width = max(o.bounds_max[0] + float(o.center[0]) for o in objects) * 2.0
    build_volume = BuildVolume(center=[0.0, height * 0.5, 40.0 if sections else 0.0],
                               size=[width + 20.0, height + 4.0, 200.0 if sections else 120.0],
                               shape="box", self_supporting_angle_deg=45.0)
    top = section_height if section_height is not None else height
    # Well above the section plane, so its faces read.
    back = max(200.0, 0.9 * width)
    camera = Camera(pos=(30.0, top + 0.9 * back, back + (100.0 if sections else 0.0)),
                    target=(0.0, 0.5 * top, 30.0 if sections else 0.0))
    scene = Scene(name="Coral Heat-Exchanger Cores", res=res, camera=camera, build_volume=build_volume,
                  theme=theme, show_controls=show_controls, objects=objects, rt_enabled=False,
                  headless=headless)
    if not sections:
        scene.slices[0].data = (0.0, 0.0, 1.0, 0.0)      # keep z <= 0
        scene.slices[0].state = 1
        scene.slices[0].visuals = 0
    if section_height is not None:
        scene.slices[1].data = (0.0, 1.0, 0.0, float(section_height))  # keep y <= h
        scene.slices[1].state = 1
        scene.slices[1].visuals = 0
    return scene


if __name__ == "__main__":
    import sys
    chosen = [a for a in sys.argv[1:] if a in CORES] or ["budding", "maze", "labyrinth"]
    build_coral_scene(show_controls=True, cores=tuple(chosen), sections="--sections" in sys.argv).start()
