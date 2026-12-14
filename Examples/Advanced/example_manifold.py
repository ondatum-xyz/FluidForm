"""
Auto-routed Hydraulic Manifold
==============================
A two-station ISO 4401-03 (CETOP 3, NG6) valve manifold whose oil channels
are routed by a solver rather than drilled. Same block envelope, same port
positions and the same valve pads as the drilled aluminium block it replaces;
inside, every channel is a smooth tube that takes its own path from port to
port, the tubes merge where they run side by side, and the part is only as big
as the tubes, the pads and the port bosses. The side ports are ISO 6149 O-ring
boss ports sized to their fittings, and four feet on the base carry tapped
holes for bolting it to the machine.

Against the drilled 6061 block (`drilled_block()`, same ports and flows):
about 2.7x lighter, and 2.4x to 8.8x less pressure lost per path (smooth
bends instead of drilled cross-holes with dead-end turns).

How it is generated (after LEAP 71's ManyManifolds process)
-----------------------------------------------------------
1. Setup     a bounding volume and pairs of ports; each channel starts as a
             straight line between its ports. A port holds its channel straight
             along the port axis for a lead-in (through the boss or the pad).
2. Routing   an optimisation over the nodes of every channel (polylines
             2 mm apart, the lead-ins fixed): L-BFGS-B minimises length (less
             friction) plus bending (wide bends), with penalties for a bend
             tighter than 1.5 diameters and for two nets closer than
             r_a + r_b + web, the bores' teardrop crowns included. Nodes are
             bounded inside the volume, and the valve bolt holes are fixed
             obstacles. It runs in rounds: each stiffens the penalties 4x and
             resamples the curves to the node spacing, so a channel lengthens
             where it is pushed aside. Channels of one net (P to both stations,
             both stations to T) don't repel: they share a trunk and branch in
             a smooth Y.
3. Shaping   the bore is round where the channel climbs at 45 deg or more and
             grows a teardrop crown where it runs flatter, just enough that
             its ceiling never overhangs more than 45 deg (prints without
             support inside). The tube wall is the bore offset by WALL.
4. Supports  struts drop from the underside of the tubes wherever the tube
             runs flatter than 45 deg: at every low point and then at a spacing
             set by the tube radius and how flat it runs, down to the next
             tube or the build plate. Horizontal port bosses get a keel
             (a teardrop pointing down) and a strut under it; the valve pads sit
             on 45 deg hoppers.
5. Mounting  each side port is a boss as wide as its ISO 6149 spot face, with
             a printed teardrop pre-bore drawn inside the tap-drill circle (the
             drill takes it all, so nothing printed is left in the O-ring seal);
             the router keeps other nets a wall clear of the tapped hole. Four
             feet on the base, one per quadrant and as far out as the bores
             allow, each a disc and a column up into the part with an M8 hole
             tapped from below.
6. Booleans  the walls, pads, bosses, feet and struts are unioned, clipped to the
             volume, and the flow volumes (and the valve bolt, port and foot
             holes) are subtracted, so `export_stl` gives a print-ready part.

`random_spec(seed)` swaps the valve stack for random port pairs on the faces of
a box; `--batch N` routes and exports N of them (LEAP 71 quote 25 manifolds
in about 10 minutes).

Numbers and assumptions
-----------------------
    oil         ISO VG 46 at 50 C: nu = 28 mm^2/s, rho = 860 kg/m^3
    flow        20 L/min per valve station (40 in the P and T trunks)
    losses      Darcy friction (Churchill) plus Darby's 3-K fittings: drilled
                cross-holes are stub-in tees and mitred (dead-end) turns, the
                printed bends long-radius elbows scaled by their turning
                angle, the printed Y a long-radius tee used as an elbow
                (pessimistic). Roughness 3 um drilled, 15 um as-printed.
    material    printed AlSi10Mg (2.67 g/cm^3), WALL = 2.5 mm: hoop stress
                p r / t = 42 MPa at 210 bar in the 10 mm trunk, over 5x margin
                on its yield; the drilled block 6061-T6 (2.70 g/cm^3).
    fatigue     cycled 0 -> 210 bar every shift, Goodman for infinite life:
                the printed Y (Lame hoop stress times Kt 2.5, against an
                as-built endurance limit of 60 MPa) reaches 0.75, so the
                printed part is rated for infinite life up to about 150 bar of
                cycling and 210 bar static; the drilled cross-holes (Kt 3,
                machined 6061-T6) take about 490 bar. Machining the bores
                (abrasive flow) or a thicker trunk wall would lift it; the
                report prints both pressures.
    ports       pad ports from ISO 4401-03, side ports ISO 6149-1 (P and T
                M18x1.5, A and B M14x1.5) and M8 mounting holes, all drilled
                and tapped after printing (check the standards before cutting
                metal).

Run:
    python Examples/Advanced/example_manifold.py
    python Examples/Advanced/example_manifold.py --part-only    # without the flow volume beside it
    python Examples/Advanced/example_manifold.py --render out.png [--quick]   # glass body, oil inside
    python Examples/Advanced/example_manifold.py --stl manifold.stl
    python Examples/Advanced/example_manifold.py --batch 25 --stl-dir out/
"""

import math
import sys
import time
from dataclasses import dataclass, field

import numpy as np

from fluidform import BuildVolume, Camera, CustomSDF, Material, Scene

# ── Process and material ─────────────────────────────────────────────────────
WALL = 2.5            # mm, tube wall (bore offset)
WEB = 3.0             # mm, least metal routed between two bores (WALL + margin)
OVERHANG = 45.0       # deg from horizontal: the steepest overhang that prints unsupported
H_MAX = 1.5           # teardrop crown height / bore radius at full teardrop (48 deg flanks)
CROWN_MARGIN = 1.06     # crowns 6% taller than the bare 45 deg needs: bends between nodes
TAPER = 0.5             # share of a channel's free curve over which its bore narrows to the smaller port
BLEND = 3.0           # mm, fillet where struts, bosses and pads meet the tubes
DS = 2.0              # mm, node spacing along a channel
RHO_PRINT = 2.67      # g/cm^3, AlSi10Mg
RHO_BAR = 2.70        # g/cm^3, 6061-T6
NU = 28e-6            # m^2/s, ISO VG 46 at 50 C
RHO_OIL = 860.0       # kg/m^3
ROUGH_DRILLED = 3e-3  # mm
ROUGH_PRINTED = 15e-3  # mm
ALLOY = (0.72, 0.74, 0.78)
OIL = (0.95, 0.55, 0.12)

# Darby 3-K fittings (K1, Ki, Kd); K = K1/Re + Ki (1 + Kd / D_in^0.3)
K_MITRE = (1000.0, 0.27, 4.0)       # mitred 90 deg: a drilled corner
K_STUB_BRANCH = (1000.0, 0.34, 4.0)  # stub-in tee through the branch: a drilled cross-hole
K_STUB_RUN = (100.0, 0.0, 0.0)       # stub-in tee straight through
K_BEND_45 = (500.0, 0.052, 4.0)      # long-radius elbow, 45 deg
K_BEND_90 = (800.0, 0.056, 3.9)      # long-radius elbow (r/D >= 1.5), 90 deg
K_BEND_180 = (1000.0, 0.10, 4.0)     # long-radius return bend
K_TEE_LR = (800.0, 0.14, 4.0)        # long-radius tee used as an elbow: the printed Y
BEND_GAP = 2.0                       # straight shorter than this many diameters joins two bends into one


# ── The problem: a volume, ports and channels ────────────────────────────────
# Side ports: ISO 6149-1 metric O-ring boss ports (values rounded; check the
# standard before cutting metal). The printed pre-bore is a teardrop drawn
# inside the tap-drill circle (crown tip MACHINE_STOCK under it), so it prints
# without support and the drill takes all of it, crown too, before the port is
# spot-faced and tapped: nothing printed is left in the O-ring seal.
#   (largest bore radius, thread, major, pitch, full-thread depth, spot-face radius)
PORT_THREADS = (
    (2.5, "M10x1",   10.0, 1.0,  9.0, 10.0),
    (3.5, "M14x1.5", 14.0, 1.5, 11.5, 12.5),
    (4.5, "M16x1.5", 16.0, 1.5, 13.0, 14.0),
    (5.5, "M18x1.5", 18.0, 1.5, 14.5, 15.0),
    (7.0, "M22x1.5", 22.0, 1.5, 15.5, 17.0),
)
MACHINE_STOCK = 0.4     # mm left on a printed pre-bore for the drill
BOSS_MARGIN = 1.5       # mm of boss beyond the spot face

# Mounting: feet on the build-plate face, each a disc with a column up into the
# part and a tapped hole from below (printed as a pre-bore, then tapped).
MOUNT_THREAD = ("M8", 8.0, 1.25, 14.0)   # thread, major, pitch, depth
FOOT_R, FOOT_H, COLUMN_R = 9.0, 6.0, 5.0


def port_thread(r: float) -> dict:
    """The ISO 6149 port for a bore of radius r: thread name, printed pre-bore
    radius, tap-drill radius, thread depth, spot-face and boss radii, and the
    lead-in it needs."""
    for rmax, name, major, pitch, depth, spot in PORT_THREADS:
        if r <= rmax + 1e-9:
            break
    drill_r = 0.5 * (major - pitch)
    rt = max((drill_r - MACHINE_STOCK) / H_MAX, r)
    return {"name": name, "rt": rt, "drill_r": drill_r, "depth": depth, "spot_r": spot, "boss_r": spot + BOSS_MARGIN,
            "lead": depth + (rt - r) + 2.0}


def side_port(name, point, inward, r) -> "Port":
    """A port through a side face: a threaded boss port sized from its bore."""
    t = port_thread(r)
    return Port(name, point, inward, r, t["boss_r"], t["lead"])


@dataclass
class Port:
    name: str
    point: tuple          # on a face of the volume, mm
    inward: tuple         # unit vector into the part
    r: float              # bore radius
    boss_r: float = 0.0   # port boss radius; 0 for a port in a valve pad
    lead: float = 14.0    # straight lead-in held along `inward`


@dataclass
class Channel:
    net: str
    a: str                # port names
    b: str
    q: float = 20.0       # L/min


@dataclass
class Pad:
    """A valve mounting pad on the top face: a plate on a 45 deg hopper, with
    tapped holes for the valve bolts."""
    cx: float
    cz: float
    hx: float
    hz: float
    t: float = 9.0                      # plate thickness under the seal face
    bolts: tuple = ()                   # (x, z) of the bolt holes
    bolt_r: float = 2.1                 # M5 tap drill
    bolt_depth: float = 11.0


@dataclass
class ManifoldSpec:
    name: str
    lo: tuple
    hi: tuple
    ports: dict
    channels: list
    pads: list = field(default_factory=list)


ISO_PORTS = {"P": (21.5, 25.9), "A": (12.7, 15.5), "B": (30.2, 15.5), "T": (21.5, 5.1)}
ISO_BOLTS = ((0.0, 0.0), (40.5, -0.75), (40.5, 31.75), (0.0, 31.0))
STATIONS = (20.0, 80.0)        # x of each station's bolt origin; z = 20
BLOCK = (140.0, 50.0, 70.0)    # x, y (up), z


def iso4401_two_station(q: float = 20.0) -> ManifoldSpec:
    """Two CETOP 3 stations on top; P in at the x = 0 end, T out at the x = 140
    end, each station's A on the front face (z = 0) and B on the back (z = 70)."""
    X, Y, Z = BLOCK
    ports = {
        "P": side_port("P", (0.0, 26.0, 49.0), (1, 0, 0), 5.0),
        "T": side_port("T", (X, 26.0, 21.0), (-1, 0, 0), 5.0),
    }
    channels, pads = [], []
    for s, x0 in enumerate(STATIONS, 1):
        z0 = 20.0
        for name, (u, v) in ISO_PORTS.items():
            ports[f"{s}{name}"] = Port(f"{s}{name}", (x0 + u, Y, z0 + v), (0, -1, 0), 3.5, 0.0, 12.0)
        ports[f"A{s}"] = side_port(f"A{s}", (x0 + 12.7, 13.0, 0.0), (0, 0, 1), 3.5)
        ports[f"B{s}"] = side_port(f"B{s}", (x0 + 30.2, 13.0, Z), (0, 0, -1), 3.5)
        channels += [Channel("P", "P", f"{s}P", q), Channel("T", f"{s}T", "T", q),
                     Channel(f"A{s}", f"A{s}", f"{s}A", q), Channel(f"B{s}", f"B{s}", f"{s}B", q)]
        pads.append(Pad(x0 + 20.25, z0 + 15.5, 26.0, 22.0,
                        bolts=tuple((x0 + u, z0 + v) for u, v in ISO_BOLTS)))
    return ManifoldSpec("ISO 4401-03 two-station manifold", (0.0, 0.0, 0.0), BLOCK, ports, channels, pads)


_FACES = ((0, -1), (0, 1), (2, -1), (2, 1), (1, 1))   # (axis, side): no ports on the build plate


def random_spec(seed: int, n_channels: int = 6, size=(120.0, 60.0, 90.0)) -> ManifoldSpec:
    """Random port pairs on the faces of a box (not the bottom: that's the build
    plate), one net per channel, bores 3-5 mm radius. Ports are placed so their
    bosses don't overlap and their lead-ins keep routing clearance."""
    rng = np.random.default_rng(seed)
    size = np.asarray(size, float)
    ports, channels = {}, []
    placed = []                        # (point, inward, boss radius, bore radius, lead)

    def lead_pts(p, n, lead):
        return p + n * np.linspace(0.0, lead, 8)[:, None]

    def fits(pt, n, R, r, lead):
        for q, nq, Rq, rq, lq in placed:
            if np.linalg.norm(pt - q) < R + Rq + 4.0:
                return False
            gap = np.linalg.norm(lead_pts(pt, n, lead)[:, None] - lead_pts(q, nq, lq)[None], axis=2).min()
            if gap < H_MAX * (r + rq) + WEB + 2.0:
                return False
        return True

    for c in range(n_channels):
        names = []
        r = float(rng.choice([3.0, 4.0, 5.0]))
        th = port_thread(r)
        R, lead = th["boss_r"], th["lead"]
        used = []
        for _ in range(2):
            for _try in range(2000):
                f = int(rng.integers(len(_FACES)))
                if f in used:
                    continue
                axis, side = _FACES[f]
                pt = np.empty(3)
                for a in range(3):
                    if a == axis:
                        pt[a] = 0.0 if side < 0 else size[a]
                    elif a == 1:
                        pt[a] = rng.uniform(th["spot_r"] + 0.5, size[1] - R - 2.0)   # spot face clear of the base
                    else:
                        pt[a] = rng.uniform(R + 2.0, size[a] - R - 2.0)
                n = np.zeros(3)
                n[axis] = 1.0 if side < 0 else -1.0
                if fits(pt, n, R, r, lead):
                    break
            else:
                raise RuntimeError(f"seed {seed}: no room for channel {c}; try fewer channels or a bigger box")
            used.append(f)
            placed.append((pt, n, R, r, lead))
            name = f"c{c}{'ab'[len(names)]}"
            ports[name] = side_port(name, tuple(pt), tuple(n), r)
            names.append(name)
        channels.append(Channel(f"n{c}", names[0], names[1]))
    return ManifoldSpec(f"random manifold {seed}", (0.0, 0.0, 0.0), tuple(size), ports, channels)


# ── Routing ──────────────────────────────────────────────────────────────────
def _crown(t: np.ndarray) -> np.ndarray:
    """Teardrop weight from the channel direction: 0 where it climbs at OVERHANG
    or steeper, rising so the crown flanks never overhang more than OVERHANG.
    A round bore tilted by alpha has a ceiling normal cos(alpha) off vertical;
    a crown of height h has cos(phi) cos(alpha) with cos(phi) = r / h."""
    cos_a = np.sqrt(np.clip(1.0 - t[..., 1] ** 2, 0.0, 1.0))
    need = CROWN_MARGIN * cos_a / math.cos(math.radians(OVERHANG))
    return np.clip((need - 1.0) / (H_MAX - 1.0), 0.0, 1.0)


def _seg_crown(x: np.ndarray) -> np.ndarray:
    """Crown weight of each segment, from its own slope, stored at its first
    node (the last node repeats the last segment's). Constant along a segment:
    a crown that shrank along a climbing segment would tilt its ceiling flatter."""
    e = np.diff(x, axis=0)
    c = _crown(e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12))
    return np.concatenate([c, c[-1:]])


def _node_crown(x: np.ndarray) -> np.ndarray:
    """The tallest crown at each node (of the segments either side): the crown the
    bore blends between along each segment, and the clearance while routing."""
    c = _seg_crown(x)
    return np.maximum(c, np.concatenate([c[:1], c[:-1]]))


def _bore_crown(x: np.ndarray) -> np.ndarray:
    """The crown weight the bore is drawn with at each node. The bore blends the
    node crowns smoothly, so where a climb steepens the crown shrinks along the
    bore as it rises, and a crown shrinking uphill tilts the ceiling back towards
    the flat. So a node takes the crown of the nodes up to two below it: the crown
    fades two segments further up the climb, and is never larger going down."""
    c = _node_crown(x)
    y = x[:, 1]
    for _ in range(2):
        prev = np.where(y > np.concatenate([y[:1], y[:-1]]), np.concatenate([c[:1], c[:-1]]), 0.0)
        nxt = np.where(y > np.concatenate([y[1:], y[-1:]]), np.concatenate([c[1:], c[-1:]]), 0.0)
        c = np.maximum(c, np.maximum(prev, nxt))
    return c


def _tangents(x: np.ndarray) -> np.ndarray:
    t = np.empty_like(x)
    t[1:-1] = x[2:] - x[:-2]
    t[0], t[-1] = x[1] - x[0], x[-1] - x[-2]
    return t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)


def _resample(x: np.ndarray, ds: float) -> np.ndarray:
    seg = np.linalg.norm(np.diff(x, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    n = max(int(math.ceil(s[-1] / ds)), 2)
    si = np.linspace(0.0, s[-1], n + 1)
    return np.stack([np.interp(si, s, x[:, a]) for a in range(3)], 1)


def _hermite(a, ta, b, tb, n=64):
    """A cubic from a (leaving along ta) to b (arriving along tb): the straight
    path between the ports, bent only enough to leave and enter each lead-in
    tangentially."""
    L = np.linalg.norm(b - a)
    s = np.linspace(0.0, 1.0, n)[:, None]
    h00, h10 = 2 * s ** 3 - 3 * s ** 2 + 1, s ** 3 - 2 * s ** 2 + s
    h01, h11 = -2 * s ** 3 + 3 * s ** 2, s ** 3 - s ** 2
    return h00 * a + h10 * ta * L + h01 * b + h11 * tb * L


def _turns(x):
    """Turning angle (rad) at each interior node of a polyline."""
    t = np.diff(x, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    return np.arccos(np.clip((t[1:] * t[:-1]).sum(1), -1.0, 1.0))


MIN_BEND = 1.5        # least bend radius over bore diameter (Darby's long-radius elbows)


@dataclass
class Route:
    """One routed channel: nodes (outside extension, lead-in, free curve,
    lead-in, outside extension) with the bore radius and crown weight at each."""
    channel: Channel
    x: np.ndarray
    r: np.ndarray
    w: np.ndarray
    n_lead: tuple         # fixed nodes at each end


class Router:
    """Optimisation router: straight lines in, collision-free smooth channels
    out (length + bending, with clearance and bend-radius penalties that
    stiffen each round)."""

    def __init__(self, spec: ManifoldSpec, ds: float = DS, seed: int = 0):
        self.spec, self.ds = spec, ds
        self.lo, self.hi = np.asarray(spec.lo, float), np.asarray(spec.hi, float)
        rng = np.random.default_rng(seed)
        self.lead_a, self.lead_b, self.free = [], [], []
        for ch in spec.channels:
            pa, pb = spec.ports[ch.a], spec.ports[ch.b]
            la, lb = self._lead(pa), self._lead(pb)[::-1]
            line = _resample(_hermite(la[-1], np.asarray(pa.inward, float), lb[0], -np.asarray(pb.inward, float)), ds)
            line[1:-1] += rng.normal(scale=0.05, size=line[1:-1].shape)   # break exact symmetry
            self.lead_a.append(la)
            self.lead_b.append(lb)
            self.free.append(line)
        # the valve bolt holes are obstacles: fixed points down each hole
        obs = []
        for pad in spec.pads:
            for bx, bz in pad.bolts:
                for y in np.arange(self.hi[1] - pad.bolt_depth - 1.0, self.hi[1] + 0.01, ds):
                    obs.append((bx, y, bz, pad.bolt_r))
        self.obstacles = np.asarray(obs, float).reshape(-1, 4)

    def _lead(self, port: Port) -> np.ndarray:
        """Fixed nodes: 2 mm outside the face (so the bore opens cleanly), then
        along the port axis for the lead-in."""
        p, n = np.asarray(port.point, float), np.asarray(port.inward, float)
        k = max(int(math.ceil(port.lead / self.ds)), 1)
        return np.concatenate([[p - 2.0 * n], p + n * np.linspace(0.0, port.lead, k + 1)[:, None]])

    def _widen_for_ports(self, xs, reff):
        """Lead-in nodes inside a threaded port's pre-bore keep clear of it, not
        just of the bore (in place on reff, the concatenated clearance radii)."""
        off = 0
        for i, x in enumerate(xs):
            ch = self.spec.channels[i]
            for port in (self.spec.ports[ch.a], self.spec.ports[ch.b]):
                if port.boss_r <= 0:
                    continue
                t = port_thread(port.r)
                s = (x - np.asarray(port.point, float)) @ np.asarray(port.inward, float)
                near = np.linalg.norm(x - np.asarray(port.point, float), axis=1) <= t["depth"] + t["rt"] + 2.0
                inside = near & (s <= t["depth"] + (t["rt"] - port.r))
                reff[off:off + len(x)][inside] = np.maximum(reff[off:off + len(x)][inside], t["rt"] * H_MAX)
            off += len(x)

    def _radius(self, i: int, n_free: int) -> np.ndarray:
        """Bore radius along channel i: each port's radius through its lead-in;
        along the free curve the larger of the two, narrowing smoothly to the
        smaller port over the last TAPER of the curve (a drill can't do that)."""
        ch = self.spec.channels[i]
        ra, rb = self.spec.ports[ch.a].r, self.spec.ports[ch.b].r
        la, lb = len(self.lead_a[i]), len(self.lead_b[i])
        u = np.linspace(0.0, 1.0, n_free)
        if rb > ra:
            u = 1.0 - u
        g = np.clip((u - (1.0 - TAPER)) / TAPER, 0.0, 1.0)
        free = max(ra, rb) - abs(ra - rb) * g * g * (3.0 - 2.0 * g)
        return np.concatenate([np.full(la - 1, ra), free, np.full(lb - 1, rb)])

    def _assemble(self):
        xs, rs, own, net, fixed = [], [], [], [], []
        nets = {}
        for i, ch in enumerate(self.spec.channels):
            x = np.concatenate([self.lead_a[i][:-1], self.free[i], self.lead_b[i][1:]])
            r = self._radius(i, len(self.free[i]))
            f = np.ones(len(x), bool)
            f[len(self.lead_a[i]):len(x) - len(self.lead_b[i])] = False
            xs.append(x)
            rs.append(r)
            own.append(np.full(len(x), i))
            net.append(np.full(len(x), nets.setdefault(ch.net, len(nets))))
            fixed.append(f)
        return xs, rs, np.concatenate(own), np.concatenate(net), np.concatenate(fixed)

    def _energy(self, z, shapes, fixed_parts, reff, routs, wc):
        """Length, bending, clearance and bend-radius terms, and their gradient
        with respect to the free nodes (flattened in z)."""
        E, G, off = 0.0, [], 0
        xs = []
        for i, n in enumerate(shapes):
            f = z[off:off + 3 * n].reshape(n, 3)
            off += 3 * n
            la, lb = fixed_parts[i]
            xs.append(np.concatenate([la, f, lb]))
        X = np.concatenate(xs)
        grad = np.zeros_like(X)
        start = 0
        for i, x in enumerate(xs):
            g = grad[start:start + len(x)]
            e = np.diff(x, axis=0)                              # length: sum |e|^2
            E += self.w_len * (e * e).sum()
            g[:-1] -= 2 * self.w_len * e
            g[1:] += 2 * self.w_len * e
            v = x[:-2] - 2 * x[1:-1] + x[2:]                    # bending: sum |v|^2
            E += self.w_bend * (v * v).sum()
            gv = 2 * self.w_bend * v
            # bend radius cap: curvature |v| / l^2 <= 1 / (MIN_BEND D), l^2 the mean of the two segments' squares
            vn = np.linalg.norm(v, axis=1)
            c = 1.0 / (2.0 * 1.15 * MIN_BEND * self._r_nodes[i][1:-1])     # 15% margin
            ex = np.maximum(vn - c * 0.5 * ((e[:-1] ** 2).sum(1) + (e[1:] ** 2).sum(1)), 0.0)
            E += self.w_cap * (ex * ex).sum()
            gx = 2 * self.w_cap * ex
            gv += (gx / np.maximum(vn, 1e-12))[:, None] * v
            g[:-2] += gv
            g[1:-1] -= 2 * gv
            g[2:] += gv
            ge = (gx * c)[:, None]                               # minus d(cap)/dx through the segment lengths
            g[:-2] += ge * e[:-1]
            g[1:-1] -= ge * e[:-1]
            g[1:-1] += ge * e[1:]
            g[2:] -= ge * e[1:]
            start += len(x)
        # clearance between nets, and from the bolt holes
        P = np.concatenate([X, self.obstacles[:, :3]])
        Rp = np.concatenate([reff, self.obstacles[:, 3]])
        netp = np.concatenate([self._net, np.full(len(self.obstacles), -1)])
        d = X[:, None, :] - P[None]
        dist = np.sqrt((d * d).sum(2)) + 1e-12
        over = np.maximum(reff[:, None] + Rp[None] + WEB - dist, 0.0)
        over[netp[None, :] == self._net[:, None]] = 0.0
        over[:, :len(X)] *= np.triu(np.ones((len(X), len(X)), bool), 1)   # each node pair once
        E += wc * (over * over).sum()
        gp = (-2 * wc * over / dist)[:, :, None] * d
        grad += gp.sum(1)
        grad -= gp[:, :len(X)].sum(0)
        # keep the free nodes only
        G, start = [], 0
        for i, x in enumerate(xs):
            la, lb = fixed_parts[i]
            G.append(grad[start + len(la):start + len(x) - len(lb)].ravel())
            start += len(x)
        return E, np.concatenate(G)

    def solve(self, rounds: int = 5, w_len: float = 1.0, w_bend: float = 4.0, w_cap: float = 4000.0,
              verbose: bool = False):
        """Minimise length + bending subject to clearance and the bend-radius
        cap (as penalties that stiffen each round); between rounds the curves
        are resampled to the node spacing, so they grow where pushed out."""
        from scipy.optimize import minimize
        self.w_len, self.w_bend, self.w_cap = w_len, w_bend, w_cap
        self.iterations = 0
        for rnd in range(rounds):
            wc = 30.0 * 4.0 ** rnd
            self.w_cap = w_cap * 2.0 ** rnd         # the cap stiffens too, or the clearance outweighs it late on
            self.free = [_resample(f, self.ds) for f in self.free]
            xs, rs, own, net, fixed = self._assemble()
            self._net = net
            self._r_nodes = rs
            w = np.concatenate([_bore_crown(x) for x in xs])
            reff = np.concatenate(rs) * (1.0 + w * (H_MAX - 1.0))
            self._widen_for_ports(xs, reff)
            shapes, parts, z0, lo_b, hi_b = [], [], [], [], []
            for i, x in enumerate(xs):
                la = len(self.lead_a[i])
                lb = len(self.lead_b[i])
                f = x[la:len(x) - lb]
                shapes.append(len(f))
                parts.append((x[:la], x[len(x) - lb:]))
                z0.append(f.ravel())
                rout = rs[i][la:len(x) - lb][:, None] + WALL
                lo_b.append(np.broadcast_to(self.lo + rout, f.shape).ravel())
                hi_b.append(np.broadcast_to(self.hi - rout, f.shape).ravel())
            z0 = np.clip(np.concatenate(z0), np.concatenate(lo_b), np.concatenate(hi_b))
            res = minimize(self._energy, z0, args=(shapes, parts, reff, None, wc), jac=True, method="L-BFGS-B",
                           bounds=list(zip(np.concatenate(lo_b), np.concatenate(hi_b))),
                           options={"maxiter": 800})
            self.iterations += res.nit
            off = 0
            for i, n in enumerate(shapes):
                f = res.x[off:off + 3 * n].reshape(n, 3)
                off += 3 * n
                self.free[i] = np.concatenate([self.lead_a[i][-1:], f, self.lead_b[i][:1]])
            if verbose:
                g = geometry_checks_routes(self.routes())
                print(f"    round {rnd}: {res.nit} steps, web {g['web']:.2f} mm, bend r/D {g['bend_r_over_d']:.2f}")
        return self.routes(simplify=True)

    def routes(self, simplify: bool = False) -> list:
        """The channels as Routes. simplify drops the nodes inside the straight
        lead-ins (they only mattered for clearance while routing), which keeps
        the part's parameter block small."""
        out = []
        for i, ch in enumerate(self.spec.channels):
            la, lb = self.lead_a[i], self.lead_b[i]
            x = np.concatenate([la[:-1], self.free[i], lb[1:]])
            r = self._radius(i, len(self.free[i]))
            w = _bore_crown(x)
            n_a, n_b = len(la), len(lb)
            if simplify:
                keep = np.ones(len(x), bool)
                keep[2:n_a - 1] = False                       # ext, port, ..., tip
                keep[len(x) - n_b + 1:len(x) - 2] = False     # tip, ..., port, ext
                x, r, w = x[keep], r[keep], w[keep]
                n_a, n_b = min(n_a, 3), min(n_b, 3)
            out.append(Route(ch, x, r, w, (n_a, n_b)))
        return out


# ── Supports ─────────────────────────────────────────────────────────────────
def strut_candidates(routes, spec):
    """Points on the underside of the part that need holding up: (x, y, z, R).
    Tubes: wherever they run flatter than OVERHANG, at every low point and then
    every 4 R (1 + 2 sin(alpha) / sin(OVERHANG)) along the run. Horizontal port
    bosses: under the keel. Pads: along the bottom of the hopper."""
    out = []
    lim = math.sin(math.radians(OVERHANG))
    for rt in routes:
        x, r = rt.x, rt.r
        t = _tangents(x)
        sin_a = np.abs(t[:, 1])
        R = r + WALL
        flat = sin_a < lim
        flat[:2] = flat[-2:] = False                # outside the face
        s_since = 1e9
        for i in range(2, len(x) - 2):
            if not flat[i]:
                s_since = 1e9
                continue
            low = x[i, 1] <= x[i - 1, 1] and x[i, 1] <= x[i + 1, 1]
            gap = 4.0 * R[i] * (1.0 + 2.0 * sin_a[i] / lim)
            s_since += np.linalg.norm(x[i] - x[i - 1])
            if low or s_since >= gap:
                out.append((x[i, 0], x[i, 1] - R[i] * 0.98, x[i, 2], R[i]))
                s_since = 0.0
    for p in spec.ports.values():
        n = np.asarray(p.inward, float)
        if p.boss_r > 0 and abs(n[1]) < 0.5:
            c = np.asarray(p.point, float) + n * 0.45 * p.lead
            out.append((c[0], c[1] - p.boss_r * H_MAX * 0.98, c[2], p.boss_r * 0.5))
    for pad in spec.pads:
        y = spec.hi[1] - pad.t - min(pad.hx, pad.hz)
        half = abs(pad.hx - pad.hz)
        along = 0 if pad.hx >= pad.hz else 2
        for u in (-half, 0.0, half):
            c = [pad.cx, y + 0.5, pad.cz]
            c[along] += u
            out.append((c[0], c[1], c[2], 6.0))
    return np.asarray(out, float).reshape(-1, 4)


def place_struts(routes, spec, body_fn, step=0.5):
    """Drop a strut from each candidate to the first solid below (or the build
    plate). body_fn(P) is the part without struts."""
    cand = strut_candidates(routes, spec)
    floor = spec.lo[1]
    struts = []
    if not len(cand):
        return np.zeros((0, 5))
    ys = np.arange(spec.hi[1], floor - step, -step)
    for x, y, z, R in cand:
        col = ys[ys < y - 0.3]
        if len(col) == 0:
            continue
        solid = body_fn(np.stack([np.full_like(col, x), col, np.full_like(col, z)], 1)) < -0.3
        on = int(np.argmin(solid)) if not solid.all() else len(solid)
        if on * step > 1.0:              # already sits on metal (another tube's wall): nothing to hold
            continue
        hit = on + np.flatnonzero(solid[on:])
        y_bot = col[hit[0]] - 0.5 if len(hit) else floor - 1.0
        if y - y_bot < 1.5:
            continue
        rs = float(np.clip(0.3 * R, 1.2, 2.5))
        struts.append((x, z, y + 0.6 * rs, y_bot, rs))
    return np.asarray(struts, float).reshape(-1, 5)


def place_feet(spec, body_fn, bore_fn, inset=12.0, step=2.0):
    """Four mounting feet on the build-plate face, one per quadrant, each as far
    out as it can go where its column reaches the part and its tapped hole and
    disc keep a wall's clearance from every bore. body_fn(P) is the part without
    feet, bore_fn(P) the bore field. Rows are (x, z, column top, column r, foot r,
    hole r, hole depth)."""
    _, major, pitch, depth = MOUNT_THREAD
    rh = 0.5 * (major - pitch) - MACHINE_STOCK
    lo, hi = np.asarray(spec.lo, float), np.asarray(spec.hi, float)
    mid = 0.5 * (lo + hi)
    ys = np.arange(lo[1] + 0.25, hi[1], 0.5)
    # clearance probes, relative to the foot centre: the hole wall up to its cone
    # tip, and the disc (foot radius, foot height) over the plate
    ang = np.linspace(0.0, 2.0 * math.pi, 12, endpoint=False)
    ring = lambda r, y: np.stack([r * np.cos(ang), np.full_like(ang, y), r * np.sin(ang)], 1)
    probe = np.concatenate([ring(rh, y) for y in np.arange(0.0, depth + rh + 0.1, 1.0)]
                           + [ring(r, y) for r in (FOOT_R - 2.0, FOOT_R) for y in (0.5, FOOT_H)]
                           + [np.array([[0.0, depth + rh, 0.0]])])
    feet = []
    for sx in (-1, 1):
        for sz in (-1, 1):
            best = None
            for x in np.arange(lo[0] + inset, hi[0] - inset + 1e-6, step):
                for z in np.arange(lo[2] + inset, hi[2] - inset + 1e-6, step):
                    if (x - mid[0]) * sx <= 0 or (z - mid[2]) * sz <= 0:
                        continue
                    col = np.stack([np.full_like(ys, x), ys, np.full_like(ys, z)], 1)
                    solid = body_fn(col) < -0.3
                    if not solid.any():
                        continue
                    y_hit = ys[np.argmax(solid)]
                    top = max(y_hit + COLUMN_R, lo[1] + depth + rh + 2.0)
                    P = probe + np.array([x, lo[1], z])
                    if top > hi[1] - 2.0 or bore_fn(P).min() < WALL:
                        continue
                    # spread wide, but not on a tall column (1 mm of column ~ 1% of spread)
                    score = np.hypot((x - mid[0]) / (hi[0] - lo[0]), (z - mid[2]) / (hi[2] - lo[2])) - 0.01 * (top - lo[1])
                    if best is None or score > best[0]:
                        best = (score, (x, z, top, COLUMN_R, FOOT_R, rh, depth))
            if best is not None:
                feet.append(best[1])
    return np.asarray(feet, float).reshape(-1, 7)


# ── The part ─────────────────────────────────────────────────────────────────
N_HEAD = 20


def pack_params(routes, spec, struts, blend=BLEND, flow=False, feet=None):
    """Params: a header of counts, then per channel (first node, node count,
    bounding box of its bore), the nodes (x, y, z, r, w), struts (x, z, y top,
    y bottom, r), pads (cx, cz, y top, hx, hz, plate, depth, 0), bosses (point,
    axis, R, length, keel weight, threaded pre-bore radius, thread depth), bolt
    holes (x, z, y top, r, depth) and mounting feet (x, z, column top, column r,
    foot r, hole r, hole depth)."""
    k = [0.0] * N_HEAD
    lo, hi = spec.lo, spec.hi
    bosses = [p for p in spec.ports.values() if p.boss_r > 0]
    bolts = [(bx, bz, hi[1], pad.bolt_r, pad.bolt_depth) for pad in spec.pads for bx, bz in pad.bolts]
    k[0:8] = [WALL, len(routes), len(struts), len(spec.pads), len(bosses), len(bolts), blend, H_MAX - 1.0]
    k[8:14] = [*lo, *hi]
    k[14] = 1.0 if flow else 0.0      # 1: draw the flow volume (the oil) instead of the part
    k[15] = cap_weight(H_MAX - 1.0)
    feet = np.zeros((0, 7)) if feet is None else np.asarray(feet, float).reshape(-1, 7)
    k[16] = len(feet)
    table, nodes = [], []
    start = 0
    for rt in routes:
        ext = rt.r * H_MAX
        blo = (rt.x - ext[:, None]).min(0)
        bhi = (rt.x + ext[:, None]).max(0)
        table += [start, len(rt.x), *blo, *bhi]
        nodes += np.column_stack([rt.x, rt.r, rt.w]).ravel().tolist()
        start += len(rt.x)
    k += table + nodes
    k += np.asarray(struts, float).ravel().tolist()
    for pad in spec.pads:
        k += [pad.cx, pad.cz, hi[1], pad.hx, pad.hz, pad.t, pad.t + min(pad.hx, pad.hz), 0.0]
    for p in bosses:
        n = np.asarray(p.inward, float)
        t = port_thread(p.r)
        k += [*p.point, *n, p.boss_r, p.lead, 1.0 if abs(n[1]) < 0.5 else 0.0, t["rt"], t["depth"]]
    for b in bolts:
        k += list(b)
    k += feet.ravel().tolist()
    return k


def _smin(a, b, k):
    h = np.maximum(k - np.abs(a - b), 0.0) / k
    return np.minimum(a, b) - h * h * k * 0.25


def _tear(u, v, r, w, hm):
    """2D teardrop, crown up: a circle of radius r with tangent flanks meeting at
    height r (1 + w hm)."""
    hh = r * (1.0 + w * hm)
    c = r / hh
    s = np.sqrt(np.maximum(1.0 - c * c, 0.0))
    e = s * v - c * u
    circle = np.sqrt(u * u + v * v) - r
    apex = np.sqrt(u * u + (v - hh) ** 2)
    flank = s * u + c * v - r
    return np.where(e <= 0.0, circle, np.where(e >= hh * s, apex, flank))


def cap_weight(hm):
    """Least crown weight of a joint cap: the 45 deg crown a level bore gets."""
    return min((CROWN_MARGIN * math.sqrt(2.0) - 1.0) / hm, 1.0)


def _prism(P, q, t, r, g, w, hm):
    """The teardrop prism through q along the unit direction t, unbounded, of
    crown weight w and radius r at q changing by g per mm along t (a taper
    carried on): P (N, 3); q, t (M, 3) -> (N, M)."""
    v = P[:, None, :] - q[None]
    s = (v * t[None]).sum(2)
    v = v - s[..., None] * t[None]
    up = np.array([0.0, 1.0, 0.0])[None] - t[:, 1:2] * t
    ul = np.linalg.norm(up, axis=1)
    deg = ul < 1e-4
    up = np.where(deg[:, None], np.array([1.0, 0.0, 0.0]), up / np.maximum(ul, 1e-12)[:, None])
    qv = (v * up[None]).sum(2)
    qu = np.linalg.norm(v - qv[..., None] * up[None], axis=2)
    return _tear(qu, qv, np.maximum(r[None] + g[None] * s, 0.05), np.broadcast_to(w[None], qv.shape) * (~deg)[None], hm)


def _node_tangents(x):
    """Unit tangent at each node: the bisector of the segments either side (the
    segment's own direction at a channel's ends)."""
    e = np.diff(x, axis=0)
    e = e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12)
    t = np.concatenate([e[:1], e[:-1] + e[1:], e[-1:]])
    return t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)


def _crown_blend(h, wp, wa, wb, wn):
    """Crown weight through a segment: a cubic through the node weights wa, wb
    with slopes from their neighbours wp, wn (Catmull-Rom), held between wa and
    wb so it never drops below either (each is the taller need of the segments
    meeting at its node). A straight blend kinked at every node, and where a
    crown grew or faded over a few nodes the wall showed bands."""
    h2, h3 = h * h, h * h * h
    ma, mb = 0.5 * (wb - wp), 0.5 * (wn - wa)
    w = (2 * h3 - 3 * h2 + 1) * wa + (h3 - 2 * h2 + h) * ma + (-2 * h3 + 3 * h2) * wb + (h3 - h2) * mb
    return np.clip(w, np.minimum(wa, wb), np.maximum(wa, wb))


def _seg_bore(P, a, b, ra, rb, wa, wb, hm, wc, ta, tb, first, last, wp=None, wn=None, far=6.5):
    """Distance to the bore of each segment: P (N, 3); a, b and the node
    tangents ta, tb (M, 3) -> (N, M).

    The bore is swept, not built from straight pieces: through a segment the
    cross-section plane turns from the plane normal to ta (the bisector of the
    bend at a) to the one normal to tb, with the radius and crown weight blended
    between the nodes, so neighbouring segments meet on a shared plane with the
    same section and the wall has no crease at the nodes. Pieces cut square at
    the nodes, joined by caps, left a crease and a sliver at every node of a bend
    and a step at every node of a taper: the ripples. A point's plane is the one
    through it: (P - c(h)) . (ta + h (tb - ta)) = 0, with the centre c(h) on the
    Hermite curve through a and b with tangents ta, tb, solved by two Newton
    steps from the root for a straight chord (a quadratic); its distance is the teardrop's in that plane (exact for a torus). Past an
    end plane the neighbour's value is exact, so the segment stands aside (past
    a channel's end: the distance to the end section); farther off, a lower bound: the distance to the wedge between
    the segment's two planes and to the capsule of its tallest section. A channel's first and last nodes get a cap: the teardrop
    spun about the vertical (it never overhangs) clipped to the segment's prism,
    so it closes a dead end without standing proud of the bore."""
    ba = b - a
    l2 = np.maximum((ba * ba).sum(1), 1e-12)
    ln = np.sqrt(l2)
    pa = P[:, None, :] - a[None]
    dt = tb - ta
    A = (pa * ta[None]).sum(2)
    B = (pa * dt[None]).sum(2) - (ba * ta).sum(1)[None]
    C = -(ba * dt).sum(1)[None]
    disc = B * B - 4.0 * A * C
    den = B + np.where(B < 0.0, -1.0, 1.0) * np.sqrt(np.maximum(disc, 0.0))
    h = np.where(np.abs(den) > 1e-12, -2.0 * A / np.where(np.abs(den) > 1e-12, den, 1.0), -1.0)
    # the centre runs on the Hermite curve through a and b with tangents ta, tb (a straight chord made
    # the wall flat along each segment, kinked at the nodes): two Newton steps on its plane equation
    La, Lb = ln[:, None] * ta, ln[:, None] * tb
    for _ in range(2):
        hh = np.clip(h, -0.5, 1.5)[..., None]
        h2, h3 = hh * hh, hh * hh * hh
        cen = (2 * h3 - 3 * h2 + 1) * a[None] + (h3 - 2 * h2 + hh) * La[None] + (-2 * h3 + 3 * h2) * b[None] + (h3 - h2) * Lb[None]
        dcen = (6 * h2 - 6 * hh) * (a - b)[None] + (3 * h2 - 4 * hh + 1) * La[None] + (3 * h2 - 2 * hh) * Lb[None]
        Th = ta[None] + hh * dt[None]
        q = P[:, None, :] - cen
        fv = (q * Th).sum(2)
        fd = -(dcen * Th).sum(2) + (q * dt[None]).sum(2)
        h = np.where(np.abs(fd) > 1e-9, hh[..., 0] - fv / np.where(np.abs(fd) > 1e-9, fd, 1.0), hh[..., 0])
    hc = np.clip(h, 0.0, 1.0)[..., None]
    h2, h3 = hc * hc, hc * hc * hc
    cen = (2 * h3 - 3 * h2 + 1) * a[None] + (h3 - 2 * h2 + hc) * La[None] + (-2 * h3 + 3 * h2) * b[None] + (h3 - h2) * Lb[None]
    hc = hc[..., 0]
    T = ta[None] + hc[..., None] * dt[None]
    T = T / np.maximum(np.linalg.norm(T, axis=2, keepdims=True), 1e-12)
    v = P[:, None, :] - cen
    v = v - (v * T).sum(2)[..., None] * T
    up = np.array([0.0, 1.0, 0.0]) - T[..., 1:2] * T
    ul = np.linalg.norm(up, axis=2)
    deg = ul < 1e-4
    up = np.where(deg[..., None], np.array([1.0, 0.0, 0.0]), up / np.maximum(ul, 1e-12)[..., None])
    qv = (v * up).sum(2)
    qu = np.linalg.norm(v - qv[..., None] * up, axis=2)
    rr = ra[None] + hc * (rb - ra)[None]
    wp = wa if wp is None else wp
    wn = wb if wn is None else wn
    w = _crown_blend(hc, wp[None], wa[None], wb[None], wn[None]) * (~deg)
    d2 = _tear(qu, qv, rr, w, hm)
    # lower bound: the piece lies in the wedge between its planes and inside the capsule of its tallest section
    reach = np.maximum(ra, rb)[None] * (1.0 + hm) + 0.125 * (ln * np.linalg.norm(dt, axis=1))[None]  # + the curve's bow
    hs = np.clip((pa * ba[None]).sum(2) / l2[None], 0.0, 1.0)
    rad = np.linalg.norm(pa - hs[..., None] * ba[None], axis=2)
    pb = P[:, None, :] - b[None]
    first, last = np.asarray(first, bool)[None], np.asarray(last, bool)[None]
    eb = (pb * tb[None]).sum(2)
    ex = np.maximum(-A, eb)                              # past the segment's end planes
    lb = np.maximum(rad - reach, ex)
    # the exact distance holds out to far past the crown (the wall and its blends read it there); it is
    # capped by lb + (edge - rad), which meets lb at the edge, so the field stays continuous
    edge = reach + far
    near = rad < edge
    inside = near & (disc >= 0.0) & (h >= -1e-3) & (h <= 1.001)   # tolerance: a point on a node plane
    # just past a plane inside the channel the neighbour's value is exact: leave it to that (cap_far; an
    # estimate here undercut it on the inside of a bend and bent the wall's normals at every node). Past a
    # channel's end: the distance to the end section, beside the cap.
    open_end = ((-A > 0.0) & first) | ((eb > 0.0) & last)
    past = np.where(d2 > 0.0, np.hypot(np.maximum(d2, 0.0), np.maximum(ex, 0.0)), np.maximum(ex, 0.0))
    cap_far = lb + edge - rad
    # (cap_far >= far wherever the point is outside the segment's slab: it never undercuts a neighbour's
    # exact value at the wall or its blends)
    tube = np.where(inside, np.minimum(d2, cap_far), np.where(near, np.where(open_end, np.minimum(past, cap_far), cap_far), lb))

    def cap(e, te, re, we, g):
        d = P[:, None, :] - e[None]
        c = _tear(np.sqrt(d[..., 0] ** 2 + d[..., 2] ** 2), d[..., 1], re, np.maximum(we, wc), hm)
        return np.maximum(c, _prism(P, e, te, re, g, we, hm))
    g = (rb - ra) / ln
    tube = np.where(first, np.minimum(tube, cap(a, ta, ra, wa, g)), tube)
    return np.where(last, np.minimum(tube, cap(b, tb, rb, wb, g)), tube)


def _chunk_bore(P, nd, j, hm, wc, far=6.5):
    """_seg_bore for segments j .. j+63 of one channel's nodes nd (n, 5); far: how
    far past the crown the distance must be exact (the wall plus its blend)."""
    i = np.arange(j, min(j + 64, len(nd) - 1))
    tn = _node_tangents(nd[:, :3])
    a, b = nd[i], nd[i + 1]
    wp, wn = nd[np.maximum(i - 1, 0), 4], nd[np.minimum(i + 2, len(nd) - 1), 4]
    return _seg_bore(P, a[:, :3], b[:, :3], a[:, 3], b[:, 3], a[:, 4], b[:, 4], hm, wc,
                     tn[i], tn[i + 1], i == 0, i == len(nd) - 2, wp, wn, far)


def _boss(P, o, ax, R, L, w, hm):
    v = P - o
    al = (v * ax).sum(1)
    up = np.array([0.0, 1.0, 0.0]) - ax[1] * ax
    ul = np.linalg.norm(up)
    if ul < 1e-4:
        up, w = np.array([1.0, 0.0, 0.0]), 0.0
    else:
        up = up / ul
    qv = (v * up).sum(1)
    side = v - al[:, None] * ax - qv[:, None] * up
    d2 = _tear(np.linalg.norm(side, axis=1), -qv, R, w, hm)
    return np.maximum(np.maximum(d2, (d2 + al - L) * math.sqrt(0.5)), -al - 2.0)


def _port_hole(P, o, ax, rt, depth, w, hm):
    """A threaded port's printed pre-bore: a teardrop (crown up) of radius rt to
    the thread depth, ending in a 45 deg cone, open 2 mm out of the face."""
    v = P - o
    al = (v * ax).sum(1)
    up = np.array([0.0, 1.0, 0.0]) - ax[1] * ax
    ul = np.linalg.norm(up)
    if ul < 1e-4:
        up, w = np.array([1.0, 0.0, 0.0]), 0.0
    else:
        up = up / ul
    qv = (v * up).sum(1)
    side = v - al[:, None] * ax - qv[:, None] * up
    d2 = _tear(np.linalg.norm(side, axis=1), qv, rt, w, hm)
    return np.maximum(np.maximum(d2, (d2 + al - depth) * math.sqrt(0.5)), -al - 2.0)


def _foot(P, ft, lo_y):
    """A mounting foot: a disc on the plate with a 45 deg shoulder up to a column."""
    x, z, ytop, rc, rf = ft[:5]
    rad = np.sqrt((P[:, 0] - x) ** 2 + (P[:, 2] - z) ** 2)
    yy = np.clip(P[:, 1], lo_y - 1.0, ytop)
    column = np.sqrt(rad ** 2 + (P[:, 1] - yy) ** 2) - rc
    disc = np.maximum(np.maximum(rad - rf, (rad - rf + P[:, 1] - lo_y - FOOT_H) * math.sqrt(0.5)), lo_y - 1.0 - P[:, 1])
    return np.minimum(column, disc)


def _foot_hole(P, ft, lo_y):
    """The foot's tapped hole, from below: pre-bore to the depth, 45 deg cone end."""
    x, z, _, _, _, rh, depth = ft
    d = np.sqrt((P[:, 0] - x) ** 2 + (P[:, 2] - z) ** 2) - rh
    return np.maximum(np.maximum(d, (d + P[:, 1] - lo_y - depth) * math.sqrt(0.5)), lo_y - 2.0 - P[:, 1])


def manifold_sdf(P, k, parts=("struts", "pads", "bosses", "bolts", "feet")):
    """The part: tube walls (the bore field offset by WALL), with struts, pads
    and bosses blended on, clipped to the volume, minus the bores and bolt holes."""
    P = np.asarray(P, float)
    k = np.asarray(k, float)
    wall, nch, nst, npd, nbs, nbl, kb, hm = k[0], *k[1:6].astype(int), k[6], k[7]
    nft = int(k[16])
    lo, hi = k[8:11], k[11:14]
    oc = N_HEAD
    on = oc + 8 * nch
    nn = int(k[oc + 8 * (nch - 1)] + k[oc + 8 * (nch - 1) + 1]) if nch else 0
    os_ = on + 5 * nn
    op = os_ + 5 * nst
    ob = op + 8 * npd
    ol = ob + 11 * nbs
    of = ol + 5 * nbl
    nodes = k[on:os_].reshape(-1, 5)
    bore = np.full(len(P), 1e9)
    for c in range(nch):
        t = oc + 8 * c
        blo, bhi = k[t + 2:t + 5], k[t + 5:t + 8]
        dq = np.maximum(np.maximum(blo - P, P - bhi), 0.0)
        # the box holds the bore: skip a channel whose box is farther than the nearest bore so far
        # (never from inside the box, where bores of one net overlap and the deepest must win)
        live = np.linalg.norm(dq, axis=1) <= np.maximum(bore, 0.0)
        if not live.any():
            continue
        s0, n = int(k[t]), int(k[t + 1])
        nd = nodes[s0:s0 + n]
        Q = P[live]
        best = bore[live]
        for j in range(0, n - 1, 64):                      # chunks keep the (N, M) arrays small
            d = _chunk_bore(Q, nd, j, hm, k[15], k[0] + k[6] + 1.0)
            best = np.minimum(best, d.min(1))
        bore[live] = best
    q = np.abs(P - 0.5 * (lo + hi)) - 0.5 * (hi - lo)
    env = np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(q.max(1), 0.0)
    if k[14] > 0.5:
        return np.maximum(bore, env)
    body = bore - wall
    if "struts" in parts:
        for s in k[os_:op].reshape(-1, 5):
            yy = np.clip(P[:, 1], s[3], s[2])
            d = np.sqrt((P[:, 0] - s[0]) ** 2 + (P[:, 1] - yy) ** 2 + (P[:, 2] - s[1]) ** 2) - s[4]
            body = _smin(body, d, kb)
    if "pads" in parts:
        for pd in k[op:ob].reshape(-1, 8):
            cx, cz, ytop, hx, hz, tp, depth = pd[:7]
            q = np.abs(P - np.array([cx, ytop - 0.5 * depth, cz])) - np.array([hx, 0.5 * depth, hz])
            box = np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(q.max(1), 0.0)
            yf = ytop - tp
            hop_x = ((np.abs(P[:, 0] - cx) - hx) - (P[:, 1] - yf)) * math.sqrt(0.5)
            hop_z = ((np.abs(P[:, 2] - cz) - hz) - (P[:, 1] - yf)) * math.sqrt(0.5)
            body = _smin(body, np.maximum(box, np.maximum(hop_x, hop_z)), kb)
    if "bosses" in parts:
        for bs in k[ob:ol].reshape(-1, 11):
            body = _smin(body, _boss(P, bs[0:3], bs[3:6], bs[6], bs[7], bs[8], hm), kb)
    if "feet" in parts:
        for ft in k[of:of + 7 * nft].reshape(-1, 7):
            body = _smin(body, _foot(P, ft, lo[1]), kb)
    body = np.maximum(body, env)
    holes = bore
    if "bolts" in parts:
        for bl in k[ol:ol + 5 * nbl].reshape(-1, 5):
            x, z, ytop, r, depth = bl
            d = np.maximum(np.sqrt((P[:, 0] - x) ** 2 + (P[:, 2] - z) ** 2) - r,
                           np.maximum(ytop - depth - P[:, 1], P[:, 1] - ytop - 1.0))
            holes = np.minimum(holes, d)
    if "bosses" in parts:
        for bs in k[ob:ol].reshape(-1, 11):
            if bs[9] > 0.0:
                holes = np.minimum(holes, _port_hole(P, bs[0:3], bs[3:6], bs[9], bs[10], k[15], hm))
    if "feet" in parts:
        for ft in k[of:of + 7 * nft].reshape(-1, 7):
            holes = np.minimum(holes, _foot_hole(P, ft, lo[1]))
    # deep in the metal the holes only bound the depth: capping them a millimetre past
    # the wall keeps the estimate conservative and drops the sweep's error near bend centres
    return np.maximum(body, -np.minimum(holes, wall + 1.0))


def bore_field(P, k):
    """The flow volume alone (negative in the oil), from the packed params."""
    P = np.asarray(P, float)
    k = np.asarray(k, float)
    nch = int(k[1])
    oc = N_HEAD
    on = oc + 8 * nch
    nn = int(k[oc + 8 * (nch - 1)] + k[oc + 8 * (nch - 1) + 1])
    nodes = k[on:on + 5 * nn].reshape(-1, 5)
    bore = np.full(len(P), 1e9)
    for c in range(nch):
        t = oc + 8 * c
        s0, n = int(k[t]), int(k[t + 1])
        nd = nodes[s0:s0 + n]
        for j in range(0, n - 1, 64):
            d = _chunk_bore(P, nd, j, k[7], k[15], k[0] + k[6] + 1.0)
            bore = np.minimum(bore, d.min(1))
    return bore


WGSL_HELPERS = """
fn PFX_tear(u: f32, v: f32, r: f32, w: f32, hm: f32) -> f32 {
    let hh = r * (1.0 + w * hm);
    let c = r / hh;
    let s = sqrt(max(1.0 - c * c, 0.0));
    let e = s * v - c * u;
    if (e <= 0.0) { return length(vec2<f32>(u, v)) - r; }
    if (e >= hh * s) { return length(vec2<f32>(u, v - hh)); }
    return s * u + c * v - r;
}

fn PFX_cap(p: vec3<f32>, q: vec3<f32>, r: f32, w: f32, hm: f32) -> f32 {
    let d = p - q;
    return PFX_tear(length(d.xz), d.y, r, w, hm);
}

fn PFX_prism(p: vec3<f32>, q: vec3<f32>, t: vec3<f32>, r: f32, g: f32, w0: f32, hm: f32) -> f32 {
    let d = p - q;
    let s = dot(d, t);
    let v = d - s * t;
    var up = vec3<f32>(0.0, 1.0, 0.0) - t.y * t;
    let ul = length(up);
    var w = w0;
    if (ul < 1e-4) { up = vec3<f32>(1.0, 0.0, 0.0); w = 0.0; } else { up = up / ul; }
    let qv = dot(v, up);
    return PFX_tear(length(v - qv * up), qv, max(r + g * s, 0.05), w, hm);
}

fn PFX_seg(p: vec3<f32>, qa: vec3<f32>, qb: vec3<f32>, ra: f32, rb: f32, wa: f32, wb: f32, hm: f32, wc: f32,
           ta: vec3<f32>, tb: vec3<f32>, first: bool, last: bool, wp: f32, wn: f32, far: f32) -> f32 {
    // the swept segment (see _seg_bore)
    let ba = qb - qa;
    let l2 = max(dot(ba, ba), 1e-12);
    let pa = p - qa;
    let dt = tb - ta;
    let A = dot(pa, ta);
    let B = dot(pa, dt) - dot(ba, ta);
    let C = -dot(ba, dt);
    let disc = B * B - 4.0 * A * C;
    var sg = 1.0;
    if (B < 0.0) { sg = -1.0; }
    let den = B + sg * sqrt(max(disc, 0.0));
    var h = -1.0;
    if (abs(den) > 1e-12) { h = -2.0 * A / den; }
    // the centre on the Hermite curve through qa, qb with tangents ta, tb: two Newton steps (see _seg_bore)
    let ln = sqrt(l2);
    let La = ln * ta;
    let Lb = ln * tb;
    for (var it = 0; it < 2; it = it + 1) {
        let x = clamp(h, -0.5, 1.5);
        let x2 = x * x;
        let x3 = x2 * x;
        let cen = (2.0 * x3 - 3.0 * x2 + 1.0) * qa + (x3 - 2.0 * x2 + x) * La + (-2.0 * x3 + 3.0 * x2) * qb + (x3 - x2) * Lb;
        let dcen = (6.0 * x2 - 6.0 * x) * (qa - qb) + (3.0 * x2 - 4.0 * x + 1.0) * La + (3.0 * x2 - 2.0 * x) * Lb;
        let Th = ta + x * dt;
        let q = p - cen;
        let fd = -dot(dcen, Th) + dot(q, dt);
        h = x;
        if (abs(fd) > 1e-9) { h = x - dot(q, Th) / fd; }
    }
    let hc = clamp(h, 0.0, 1.0);
    let c2 = hc * hc;
    let c3 = c2 * hc;
    let cen = (2.0 * c3 - 3.0 * c2 + 1.0) * qa + (c3 - 2.0 * c2 + hc) * La + (-2.0 * c3 + 3.0 * c2) * qb + (c3 - c2) * Lb;
    let T = normalize(ta + hc * dt);
    var v = p - cen;
    v = v - dot(v, T) * T;
    var up = vec3<f32>(0.0, 1.0, 0.0) - T.y * T;
    let ul = length(up);
    // crown weight: Catmull-Rom through the nodes, held between wa and wb (see _crown_blend)
    let h2 = hc * hc;
    let h3 = h2 * hc;
    var w = (2.0 * h3 - 3.0 * h2 + 1.0) * wa + (h3 - 2.0 * h2 + hc) * 0.5 * (wb - wp)
          + (-2.0 * h3 + 3.0 * h2) * wb + (h3 - h2) * 0.5 * (wn - wa);
    w = clamp(w, min(wa, wb), max(wa, wb));
    if (ul < 1e-4) { up = vec3<f32>(1.0, 0.0, 0.0); w = 0.0; } else { up = up / ul; }
    let qv = dot(v, up);
    let d2 = PFX_tear(length(v - qv * up), qv, ra + hc * (rb - ra), w, hm);
    let reach = max(ra, rb) * (1.0 + hm) + 0.125 * ln * length(dt);
    let hs = clamp(dot(pa, ba) / l2, 0.0, 1.0);
    let rad = length(pa - hs * ba);
    let eb = dot(p - qb, tb);
    let ex = max(-A, eb);
    let lb = max(rad - reach, ex);
    var res = lb;
    let edge = reach + far;
    let near = rad < edge;
    if (near && disc >= 0.0 && h >= -1e-3 && h <= 1.001) {
        res = min(d2, lb + edge - rad);
    } else if (near) {
        res = lb + edge - rad;      // >= far: the neighbour's value is exact here
        if ((-A > 0.0 && first) || (eb > 0.0 && last)) {
            res = min(select(ex, length(vec2<f32>(d2, ex)), d2 > 0.0), lb + edge - rad);
        }
    }
    let g = (rb - ra) / ln;
    if (first) {
        res = min(res, max(PFX_cap(p, qa, ra, max(wa, wc), hm), PFX_prism(p, qa, ta, ra, g, wa, hm)));
    }
    if (last) {
        res = min(res, max(PFX_cap(p, qb, rb, max(wb, wc), hm), PFX_prism(p, qb, tb, rb, g, wb, hm)));
    }
    return res;
}

fn PFX_smin(a: f32, c: f32, k: f32) -> f32 {
    let h = max(k - abs(a - c), 0.0) / k;
    return min(a, c) - h * h * k * 0.25;
}

fn PFX_boss(p: vec3<f32>, o: vec3<f32>, ax: vec3<f32>, R: f32, L: f32, w0: f32, hm: f32) -> f32 {
    let v = p - o;
    let al = dot(v, ax);
    var up = vec3<f32>(0.0, 1.0, 0.0) - ax.y * ax;
    let ul = length(up);
    var w = w0;
    if (ul < 1e-4) { up = vec3<f32>(1.0, 0.0, 0.0); w = 0.0; } else { up = up / ul; }
    let qv = dot(v, up);
    let side = v - al * ax - qv * up;
    let d2 = PFX_tear(length(side), -qv, R, w, hm);
    return max(max(d2, (d2 + al - L) * 0.70710678), -al - 2.0);
}

fn PFX_port_hole(p: vec3<f32>, o: vec3<f32>, ax: vec3<f32>, rt: f32, depth: f32, w0: f32, hm: f32) -> f32 {
    let v = p - o;
    let al = dot(v, ax);
    var up = vec3<f32>(0.0, 1.0, 0.0) - ax.y * ax;
    let ul = length(up);
    var w = w0;
    if (ul < 1e-4) { up = vec3<f32>(1.0, 0.0, 0.0); w = 0.0; } else { up = up / ul; }
    let qv = dot(v, up);
    let side = v - al * ax - qv * up;
    let d2 = PFX_tear(length(side), qv, rt, w, hm);
    return max(max(d2, (d2 + al - depth) * 0.70710678), -al - 2.0);
}
"""

WGSL_BODY = """
    let wall = k[0];
    let nch = u32(k[1]);
    let nst = u32(k[2]);
    let npd = u32(k[3]);
    let nbs = u32(k[4]);
    let nbl = u32(k[5]);
    let kb = k[6];
    let hm = k[7];
    let wc = k[15];
    let lo = vec3<f32>(k[8], k[9], k[10]);
    let hi = vec3<f32>(k[11], k[12], k[13]);
    let nft = u32(k[16]);
    let oc = 20u;
    let on = oc + 8u * nch;
    var nn = 0u;
    if (nch > 0u) { nn = u32(k[oc + 8u * (nch - 1u)]) + u32(k[oc + 8u * (nch - 1u) + 1u]); }
    let os = on + 5u * nn;
    let op = os + 5u * nst;
    let ob = op + 8u * npd;
    let ol = ob + 11u * nbs;
    let oft = ol + 5u * nbl;
    var bore = 1e9;
    for (var c = 0u; c < nch; c = c + 1u) {
        let t = oc + 8u * c;
        let blo = vec3<f32>(k[t + 2u], k[t + 3u], k[t + 4u]);
        let bhi = vec3<f32>(k[t + 5u], k[t + 6u], k[t + 7u]);
        let dq = max(max(blo - p, p - bhi), vec3<f32>(0.0));
        if (length(dq) > max(bore, 0.0)) { continue; }
        let s0 = u32(k[t]);
        let n = u32(k[t + 1u]);
        for (var i = s0; i + 1u < s0 + n; i = i + 1u) {
            let ia = on + 5u * i;
            let ib = ia + 5u;
            let qa = vec3<f32>(k[ia], k[ia + 1u], k[ia + 2u]);
            let qb = vec3<f32>(k[ib], k[ib + 1u], k[ib + 2u]);
            let ra = k[ia + 3u];
            let rb = k[ib + 3u];
            // a sphere round the segment holds its bore: skip it if it can't win (never changes the min)
            if (length(p - 0.5 * (qa + qb)) - 0.5 * length(qb - qa) - max(ra, rb) * (1.0 + hm) > max(bore, 0.0)) {
                continue;
            }
            // node tangents: the bisector of the bend at each node, the segment itself at a channel's ends
            let e = normalize(qb - qa);
            var ta = e;
            var tb = e;
            if (i > s0) { ta = normalize(e + normalize(qa - vec3<f32>(k[ia - 5u], k[ia - 4u], k[ia - 3u]))); }
            if (i + 2u < s0 + n) { tb = normalize(e + normalize(vec3<f32>(k[ib + 5u], k[ib + 6u], k[ib + 7u]) - qb)); }
            var wp = k[ia + 4u];
            var wn = k[ib + 4u];
            if (i > s0) { wp = k[ia - 1u]; }
            if (i + 2u < s0 + n) { wn = k[ib + 9u]; }
            bore = min(bore, PFX_seg(p, qa, qb, ra, rb, k[ia + 4u], k[ib + 4u], hm, wc, ta, tb, i == s0, i + 2u == s0 + n,
                                     wp, wn, k[0] + k[6] + 1.0));
        }
    }
    let qe = abs(p - 0.5 * (lo + hi)) - 0.5 * (hi - lo);
    let env = length(max(qe, vec3<f32>(0.0))) + min(max(qe.x, max(qe.y, qe.z)), 0.0);
    if (k[14] > 0.5) { return max(bore, env); }
    var body = bore - wall;
    for (var i = 0u; i < nst; i = i + 1u) {
        let s = os + 5u * i;
        let yy = clamp(p.y, k[s + 3u], k[s + 2u]);
        let d = length(vec3<f32>(p.x - k[s], p.y - yy, p.z - k[s + 1u])) - k[s + 4u];
        body = PFX_smin(body, d, kb);
    }
    for (var i = 0u; i < npd; i = i + 1u) {
        let s = op + 8u * i;
        let cx = k[s];
        let cz = k[s + 1u];
        let ytop = k[s + 2u];
        let hx = k[s + 3u];
        let hz = k[s + 4u];
        let depth = k[s + 6u];
        let q = abs(p - vec3<f32>(cx, ytop - 0.5 * depth, cz)) - vec3<f32>(hx, 0.5 * depth, hz);
        let bx = length(max(q, vec3<f32>(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
        let yf = ytop - k[s + 5u];
        let hop_x = ((abs(p.x - cx) - hx) - (p.y - yf)) * 0.70710678;
        let hop_z = ((abs(p.z - cz) - hz) - (p.y - yf)) * 0.70710678;
        body = PFX_smin(body, max(bx, max(hop_x, hop_z)), kb);
    }
    for (var i = 0u; i < nbs; i = i + 1u) {
        let s = ob + 11u * i;
        let d = PFX_boss(p, vec3<f32>(k[s], k[s + 1u], k[s + 2u]), vec3<f32>(k[s + 3u], k[s + 4u], k[s + 5u]),
                         k[s + 6u], k[s + 7u], k[s + 8u], hm);
        body = PFX_smin(body, d, kb);
    }
    for (var i = 0u; i < nft; i = i + 1u) {
        let s = oft + 7u * i;
        let rad = length(vec2<f32>(p.x - k[s], p.z - k[s + 1u]));
        let yy = clamp(p.y, lo.y - 1.0, k[s + 2u]);
        let column = length(vec2<f32>(rad, p.y - yy)) - k[s + 3u];
        let rf = k[s + 4u];
        let disc = max(max(rad - rf, (rad - rf + p.y - lo.y - 6.0) * 0.70710678), lo.y - 1.0 - p.y);
        body = PFX_smin(body, min(column, disc), kb);
    }
    body = max(body, env);
    var holes = bore;
    for (var i = 0u; i < nbl; i = i + 1u) {
        let s = ol + 5u * i;
        let d = max(length(vec2<f32>(p.x - k[s], p.z - k[s + 1u])) - k[s + 3u],
                    max(k[s + 2u] - k[s + 4u] - p.y, p.y - k[s + 2u] - 1.0));
        holes = min(holes, d);
    }
    for (var i = 0u; i < nbs; i = i + 1u) {
        let s = ob + 11u * i;
        if (k[s + 9u] > 0.0) {
            holes = min(holes, PFX_port_hole(p, vec3<f32>(k[s], k[s + 1u], k[s + 2u]),
                                             vec3<f32>(k[s + 3u], k[s + 4u], k[s + 5u]), k[s + 9u], k[s + 10u], wc, hm));
        }
    }
    for (var i = 0u; i < nft; i = i + 1u) {
        let s = oft + 7u * i;
        let d = length(vec2<f32>(p.x - k[s], p.z - k[s + 1u])) - k[s + 5u];
        holes = min(holes, max(max(d, (d + p.y - lo.y - k[s + 6u]) * 0.70710678), lo.y - 2.0 - p.y));
    }
    return max(body, -min(holes, wall + 1.0));
"""




class Manifold(CustomSDF):
    """A routed manifold: tube walls, struts, pads and bosses, minus the bores."""
    WGSL = WGSL_BODY
    HELPERS = WGSL_HELPERS
    # The swept bore reads its distance in the section plane, which overestimates on
    # the inside of a bend whose section narrows or loses its crown: measured 1.27 on
    # the default part, in the bends down into the valve pads (inside the pads' metal).
    LIPSCHITZ = 1.35

    def __init__(self, spec: ManifoldSpec, routes, struts, flow=False, feet=None, **kw):
        super().__init__(**kw)
        self.spec, self.routes, self.struts = spec, routes, struts
        self.feet = np.zeros((0, 7)) if feet is None else np.asarray(feet, float).reshape(-1, 7)
        self.iterations = 0              # optimiser steps that routed it (build_manifold sets it)
        self._k = pack_params(routes, spec, struts, flow=flow, feet=self.feet)

    def flow_volume(self, **kw) -> "Manifold":
        """The oil: the bores alone, clipped to the volume (same formula, one flag)."""
        f = Manifold(self.spec, self.routes, self.struts, flow=True, feet=self.feet, name="Flow volume", **kw)
        f.material = Material(color=tuple(OIL), alpha=1.0, metallic=0.0, roughness=0.35, ior=1.5)
        return f

    def sdf_params(self):
        return self._k

    def sdf_numpy(self, p, k):
        return manifold_sdf(p, k)

    def sdf_bounds(self):
        return tuple(self.spec.lo), tuple(self.spec.hi)

    # -- analysis --
    def volume_cm3(self, samples: int = 200_000, seed: int = 0, backend: str = "numpy") -> float:
        lo, hi = map(np.asarray, self.sdf_bounds())
        P = lo + np.random.default_rng(seed).random((samples, 3)) * (hi - lo)
        d = manifold_sdf(P, self._k) if backend == "numpy" else np.asarray(self.evaluate(P, backend=backend))
        return float((d < 0).mean() * np.prod(hi - lo) / 1000.0)


def build_manifold(spec: ManifoldSpec | None = None, verbose: bool = False, **kw) -> Manifold:
    spec = spec or iso4401_two_station()
    router = Router(spec)
    routes = router.solve(verbose=verbose)
    k0 = pack_params(routes, spec, np.zeros((0, 5)))
    struts = place_struts(routes, spec, lambda P: manifold_sdf(P, k0, parts=("pads", "bosses")))
    k1 = pack_params(routes, spec, struts)
    feet = place_feet(spec, lambda P: manifold_sdf(P, k1, parts=("struts", "pads", "bosses", "bolts")),
                      lambda P: bore_field(P, k1))
    m = Manifold(spec, routes, struts, feet=feet, name=spec.name, info={"role": "Auto-routed manifold, AlSi10Mg"},
                 **kw)
    m.iterations = router.iterations
    m.material = Material(color=tuple(ALLOY), alpha=1.0, metallic=0.9, roughness=0.45, ior=1.5)
    return m


# ── Hydraulics ───────────────────────────────────────────────────────────────
def _churchill(re, rel):
    a = (2.457 * math.log(1.0 / ((7.0 / re) ** 0.9 + 0.27 * rel))) ** 16
    b = (37530.0 / re) ** 16
    return 8.0 * ((8.0 / re) ** 12 + 1.0 / (a + b) ** 1.5) ** (1.0 / 12.0)


def _vel_re(q_lpm, d_mm):
    v = q_lpm / 60000.0 / (math.pi * (d_mm * 1e-3) ** 2 / 4.0)
    return v, v * d_mm * 1e-3 / NU


def pipe_loss(q_lpm, d_mm, l_mm, rough_mm):
    v, re = _vel_re(q_lpm, d_mm)
    return _churchill(re, rough_mm / d_mm) * (l_mm / d_mm) * 0.5 * RHO_OIL * v * v


def fitting_loss(K, q_lpm, d_mm):
    v, re = _vel_re(q_lpm, d_mm)
    K1, Ki, Kd = K
    return (K1 / re + Ki * (1.0 + Kd / (d_mm / 25.4) ** 0.3)) * 0.5 * RHO_OIL * v * v


def _bend_K(theta_deg):
    """Long-radius bend of total turn theta: Darby's 45, 90 and 180 deg values,
    interpolated (and linear to zero below 45)."""
    th = np.array([0.0, 45.0, 90.0, 180.0])
    tab = np.array([[0.0, 0.0, 4.0], K_BEND_45, K_BEND_90, K_BEND_180])
    t = min(theta_deg, 180.0)
    return tuple(float(np.interp(t, th, tab[:, j])) for j in range(3))


def _path_flow(routes, i):
    """Flow multiplier at each node of route i: channels of one net that run on
    top of each other from a shared port (the P and T trunks) carry both flows."""
    rt = routes[i]
    mult = np.ones(len(rt.x))
    for j, other in enumerate(routes):
        if j == i or other.channel.net != rt.channel.net:
            continue
        for end in (0, -1):
            xs = rt.x if end == 0 else rt.x[::-1]
            ys = other.x if (other.channel.a == rt.channel.a) == (end == 0) else other.x[::-1]
            if np.linalg.norm(xs[0] - ys[0]) > 1e-6:
                continue
            m = min(len(xs), len(ys))
            same = np.linalg.norm(xs[:m] - ys[:m], axis=1) < 0.3 * rt.r.min()
            n = int(np.argmin(same)) if not same.all() else m
            if end == 0:
                mult[:n] += 1
            else:
                mult[len(mult) - n:] += 1
    return mult


def printed_loss(routes, i, rough=ROUGH_PRINTED):
    """Pressure lost along route i (bar): friction in every segment at its own
    diameter and flow, a long-radius bend for each run of turning, and a Y where
    a shared trunk branches."""
    rt = routes[i]
    q = rt.channel.q
    mult = _path_flow(routes, i)
    x = rt.x[1:-1]                    # face to face
    r, mult = rt.r[1:-1], mult[1:-1]
    seg = np.linalg.norm(np.diff(x, axis=0), axis=1)
    dp = 0.0
    for j, L in enumerate(seg):
        dp += pipe_loss(q * mult[j], 2.0 * 0.5 * (r[j] + r[j + 1]), L, rough)
    t = np.diff(x, axis=0) / np.maximum(seg[:, None], 1e-12)
    turn = np.degrees(np.arccos(np.clip((t[1:] * t[:-1]).sum(1), -1.0, 1.0)))
    # One fitting per bend: turning nodes separated by less than BEND_GAP
    # diameters of straight are one close-coupled bend, so a node that happens
    # to sit almost straight partway round a turn doesn't split it in two
    bend_nodes = np.flatnonzero(turn > 0.5)
    groups = []
    for n in bend_nodes:
        if groups and seg[groups[-1][-1] + 1:n + 1].sum() < BEND_GAP * 2.0 * r[n + 1]:
            groups[-1].append(n)
        else:
            groups.append([n])
    for g in groups:
        total = turn[g[0]:g[-1] + 1].sum()
        mid = (g[0] + g[-1]) // 2 + 1
        dp += fitting_loss(_bend_K(total), q * mult[mid], 2.0 * r[mid])
    for j in range(1, len(mult)):
        if mult[j] != mult[j - 1]:
            dp += fitting_loss(K_TEE_LR, q, 2.0 * r[j])
    return dp / 1e5


def drilled_block():
    """The conventional block it replaces: 6061, same envelope, ports and pads.
    P and T galleries (10 mm) drilled in from their end ports, 7 mm cross-holes
    down from each pad port; A and B drilled in from the front and back faces at
    13 mm and met by a cross-hole from the pad. Returns the holes (diameter,
    length) and the losses along each path at 20 L/min per station."""
    q, R = 20.0, ROUGH_DRILLED
    holes = [(10.0, 104.0), (10.0, 101.0)]            # P and T galleries
    holes += [(7.0, 24.0)] * 4                        # P and T cross-holes, pad to gallery
    holes += [(7.0, 41.5)] * 4 + [(7.0, 39.0)] * 2 + [(7.0, 38.0)] * 2   # A, B: down and across
    holes += [(4.2, 11.0)] * 8                        # valve bolt holes
    paths = {
        "1P": [("p", 2 * q, 10, 41.5), ("k", K_STUB_BRANCH, q, 7), ("p", q, 7, 24)],
        "2P": [("p", 2 * q, 10, 41.5), ("k", K_STUB_RUN, 2 * q, 10), ("p", q, 10, 60),
               ("k", K_MITRE, q, 7), ("p", q, 7, 24)],
        "1T": [("p", q, 7, 24), ("k", K_MITRE, q, 7), ("p", q, 10, 60), ("k", K_STUB_RUN, 2 * q, 10),
               ("p", 2 * q, 10, 38.5)],
        "2T": [("p", q, 7, 24), ("k", K_STUB_BRANCH, q, 7), ("p", 2 * q, 10, 38.5)],
        "1A": [("p", q, 7, 37), ("k", K_MITRE, q, 7), ("p", q, 7, 35.5)],
        "1B": [("p", q, 7, 37), ("k", K_MITRE, q, 7), ("p", q, 7, 34.5)],
    }
    paths["2A"], paths["2B"] = paths["1A"], paths["1B"]
    loss = {}
    for name, els in paths.items():
        dp = 0.0
        for e in els:
            dp += pipe_loss(e[1], e[2], e[3], R) if e[0] == "p" else fitting_loss(e[1], e[2], e[3])
        loss[name] = dp / 1e5
    vol = np.prod(BLOCK) / 1000.0 - sum(math.pi * d * d / 4.0 * L for d, L in holes) / 1000.0
    return {"volume_cm3": vol, "mass_g": vol * RHO_BAR, "loss_bar": loss}


# Fatigue: pressure cycled 0 -> P_CYCLE with every valve shift (R = 0).
P_CYCLE = 210.0       # bar, the system pressure the block is sold for
KT_Y = 2.5            # stress concentration at a printed, blended Y (cross-bore values, Peterson's
                      # Stress Concentration Factors, Pilkey 3rd ed.; a blended Y sits at their low end)
KT_CROSS = 3.0        # a drilled cross-hole meeting a gallery (same source)
SE_PRINT = 60.0       # MPa, AlSi10Mg LPBF endurance at 1e7, as-built (unmachined) surface, stress-relieved
                      # (Brandl et al., Mater. Des. 34 (2012) 159): the bores can't be machined
SU_PRINT = 350.0      # MPa, AlSi10Mg stress-relieved UTS
SE_BAR = 97.0         # MPa, 6061-T6 endurance at 5e8, machined (ASM Handbook vol. 2)
SU_BAR = 310.0        # MPa, 6061-T6 UTS


def _goodman(peak, se, su):
    """Goodman safety factor for a stress cycled 0 -> peak (alternating and
    mean are each half of it)."""
    s = 0.5 * peak
    return 1.0 / (s / se + s / su)


def fatigue(routes=None, p_bar: float = P_CYCLE) -> dict:
    """Infinite-life check at the worst junction, pressure cycled 0 -> p_bar.
    Printed: the Y where the P and T trunks branch, a tube of the trunk's bore
    and WALL, hoop stress by Lame (thick wall) times KT_Y, against the as-built
    endurance limit. Drilled: a cross-hole into a gallery deep in the block
    (hoop stress = p at the bore of a hole in a large block) times KT_CROSS,
    against machined 6061-T6. Also the pressure each design can cycle for
    infinite life at a factor of 1. The teardrop crowns are not in this
    (the junctions run round in the trunk)."""
    if routes is None:
        r = 5.0
    else:
        r = max(float(rt.r.max()) for rt in routes if rt.channel.net in ("P", "T"))
    ro = r + WALL
    lame = (ro * ro + r * r) / (ro * ro - r * r)       # hoop stress at the bore / p
    p = p_bar / 10.0                                    # MPa
    printed = KT_Y * lame * p
    drilled = KT_CROSS * 1.0 * p
    n_p, n_d = _goodman(printed, SE_PRINT, SU_PRINT), _goodman(drilled, SE_BAR, SU_BAR)
    return {"p_bar": p_bar, "bore_r": r, "printed_peak": printed, "printed_n": n_p,
            "drilled_peak": drilled, "drilled_n": n_d,
            "printed_p_inf": p_bar * n_p, "drilled_p_inf": p_bar * n_d}


def _pad_port(rt):
    """The valve-side port name of a route ('1P', '2A', ...), or its b port."""
    ch = rt.channel
    return ch.b if ch.b[0].isdigit() else ch.a


def compare(m: Manifold, samples: int = 200_000, backend: str = "numpy") -> dict:
    vol = m.volume_cm3(samples, backend=backend)
    drilled = drilled_block()
    loss = {_pad_port(rt): printed_loss(m.routes, i) for i, rt in enumerate(m.routes)}
    return {"volume_cm3": vol, "mass_g": vol * RHO_PRINT, "loss_bar": loss, "drilled": drilled,
            "mass_ratio": drilled["mass_g"] / (vol * RHO_PRINT),
            "loss_ratio": {p: drilled["loss_bar"][p] / loss[p] for p in loss}}


def geometry_checks(m: Manifold) -> dict:
    """Least web between bores of different nets, and the tightest bend
    (radius over diameter) on any channel."""
    return geometry_checks_routes(m.routes)


def geometry_checks_routes(rts) -> dict:
    web, bend = 1e9, 1e9
    for i, a in enumerate(rts):
        for j, b in enumerate(rts):
            if j <= i or a.channel.net == b.channel.net:
                continue
            d = np.linalg.norm(a.x[:, None] - b.x[None], axis=2)
            ra = a.r * (1.0 + a.w * (H_MAX - 1.0))
            rb = b.r * (1.0 + b.w * (H_MAX - 1.0))
            web = min(web, float((d - ra[:, None] - rb[None]).min()))
        x = a.x[1:-1]                               # face to face
        if len(x) > 4:
            for s in range(1, len(x) - 1):
                p0, p1, p2 = x[s - 1], x[s], x[s + 1]
                ang = math.acos(np.clip(np.dot(p1 - p0, p2 - p1) / (np.linalg.norm(p1 - p0) * np.linalg.norm(p2 - p1)), -1, 1))
                if ang > 1e-3:
                    R = 0.5 * (np.linalg.norm(p1 - p0) + np.linalg.norm(p2 - p1)) / ang
                    bend = min(bend, R / (2.0 * a.r[s + 1]))
    return {"web": web, "bend_r_over_d": bend}


def print_report(m: Manifold, cmp: dict | None = None) -> None:
    cmp = cmp or compare(m)
    d = cmp["drilled"]
    g = geometry_checks(m)
    print(f"  {m.spec.name}: {len(m.routes)} channels routed in {m.iterations} steps, "
          f"{len(m.struts)} struts; least web {g['web']:.1f} mm, tightest bend r/D {g['bend_r_over_d']:.1f}")
    print(f"  Mass: {cmp['mass_g']:.0f} g printed vs {d['mass_g']:.0f} g drilled "
          f"({cmp['mass_ratio']:.1f}x lighter)")
    ports = sorted({f"{p.name} {port_thread(p.r)['name']}" for p in m.spec.ports.values() if p.boss_r > 0})
    print(f"  Side ports (ISO 6149, drill and tap after printing): {', '.join(ports)}")
    if len(m.feet):
        xz = ", ".join(f"({x:.0f}, {z:.0f})" for x, z in m.feet[:, :2])
        print(f"  Mounting: {len(m.feet)} x {MOUNT_THREAD[0]} x {MOUNT_THREAD[3]:.0f} tapped from the base at x, z = {xz}")
    print("  Pressure lost at 20 L/min per station (bar), drilled -> printed:")
    for p in sorted(cmp["loss_bar"]):
        print(f"    {p}: {d['loss_bar'][p]:.3f} -> {cmp['loss_bar'][p]:.3f}  ({cmp['loss_ratio'][p]:.1f}x)")
    f = fatigue(m.routes)
    print(f"  Fatigue, 0 -> {f['p_bar']:.0f} bar every shift (Goodman, infinite life): worst Y "
          f"{f['printed_peak']:.0f} MPa peak, factor {f['printed_n']:.2f} (drilled cross-hole "
          f"{f['drilled_peak']:.0f} MPa, {f['drilled_n']:.2f}); infinite life up to "
          f"{f['printed_p_inf']:.0f} bar printed, {f['drilled_p_inf']:.0f} bar drilled")


# ── Scene, export, batch ─────────────────────────────────────────────────────
def build_manifold_scene(*, res=(1280, 720), show_controls=False, headless=False, theme="Classic",
                         spec=None, manifold=None, flow=True) -> Scene:
    """The part, and (flow=True) its flow volume beside it, behind the part."""
    m = manifold or build_manifold(spec)
    if m.spec.pads:
        print_report(m)
    lo, hi = map(np.asarray, m.sdf_bounds())
    size = hi - lo
    objects = [m]
    span = size.copy()
    if flow:
        gap = size[2] + 25.0
        objects.append(m.flow_volume(center=(0.0, 0.0, gap)))
        span[2] += gap
    c = lo + 0.5 * span
    build_volume = BuildVolume(center=[c[0], 0.5 * hi[1] + 5.0, c[2]], size=[span[0] + 30, hi[1] + 10, span[2] + 30],
                               shape="box", self_supporting_angle_deg=OVERHANG)
    d = max(span[0], span[2])
    camera = Camera(pos=(c[0] + 0.75 * d, hi[1] + 0.8 * d, lo[2] - 0.9 * d), target=(c[0], 0.3 * hi[1], c[2]))
    return Scene(name="Auto-routed Hydraulic Manifold", res=res, camera=camera, build_volume=build_volume,
                 theme=theme, show_controls=show_controls, objects=objects, rt_enabled=False, headless=headless)


def render(path, quick=False):
    """A headless path-traced picture of the whole part from a little below
    its valve pads: the body in smoky glass, the oil inside it opaque, so the
    routed channels show end to end."""
    res, spp = ((800, 500), 24) if quick else ((1600, 1000), 256)
    m = build_manifold()
    print_report(m)
    m.material = Material(color=(0.62, 0.66, 0.72), alpha=0.25, metallic=0.2, roughness=0.05, ior=1.12)
    oil = m.flow_volume()
    lo, hi = map(np.asarray, m.sdf_bounds())
    c = 0.5 * (lo + hi)
    camera = Camera(pos=(c[0] - 95.0, c[1] + 22.0, lo[2] - 150.0), target=(c[0] + 4.0, c[1] - 2.0, c[2]))
    scene = Scene(name="Auto-routed Hydraulic Manifold", res=res, camera=camera, objects=[m, oil], headless=True,
                  build_volume=None, background_color=(0.02, 0.02, 0.03), use_gradient=False)
    scene.show_bbox = False
    scene.show_floor = False
    scene.set_skylight(color=(0.8, 0.85, 0.9), intensity=0.35)
    scene.set_sun_lighting(direction=(-0.4, 0.8, -0.5), color=(1.0, 0.97, 0.92), intensity=3.0)
    scene.render_mode = "full"            # glass, metal and bounced light (the window opens in "low")
    scene.save_image(path, samples=spp, bounces=6)
    print(f"  wrote {path}")


def export_stl(m: Manifold, path: str, step: float = 0.5, backend: str | None = None):
    """Mesh the part (marching cubes at `step` mm) and write an STL."""
    import trimesh
    from skimage import measure
    lo, hi = map(np.asarray, m.sdf_bounds())
    # Two and a half steps of margin: the half step keeps the faces that sit on round coordinates off
    # the sample planes at the default step, where marching cubes would make slivers of them.
    lo, hi = lo - 2.5 * step, hi + 2.5 * step
    shape = np.ceil((hi - lo) / step).astype(int) + 1
    axes = [lo[a] + step * np.arange(shape[a]) for a in range(3)]
    P = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    if backend is None:
        try:
            from fluidform.ir import wgsl_run
            backend = "wgsl" if wgsl_run.available() else "numpy"
        except Exception:
            backend = "numpy"
    d = np.concatenate([np.asarray(m.evaluate(P[i:i + 2_000_000], backend=backend), np.float32)
                        for i in range(0, len(P), 2_000_000)]).reshape(shape)
    d[np.abs(d) < 1e-6] = 1e-6       # a sample on a face is 0 on NumPy and +-1e-8 on the GPU: call both outside
    verts, faces, _, _ = measure.marching_cubes(d, 0.0, spacing=(step,) * 3)
    mesh = trimesh.Trimesh(verts + lo, faces[:, ::-1])
    mesh.export(path)
    return mesh


def batch(n: int, stl_dir: str | None = None, start_seed: int = 0) -> list:
    """Route n random manifolds (and export each if stl_dir); returns a row per one."""
    import os
    rows = []
    t_all = time.time()
    for seed in range(start_seed, start_seed + n):
        t0 = time.time()
        m = build_manifold(random_spec(seed))
        g = geometry_checks(m)
        row = {"seed": seed, "steps": m.iterations, "struts": len(m.struts), "web": g["web"],
               "bend": g["bend_r_over_d"], "mass_g": m.volume_cm3(60_000) * RHO_PRINT}
        if stl_dir:
            os.makedirs(stl_dir, exist_ok=True)
            export_stl(m, os.path.join(stl_dir, f"manifold_{seed:03d}.stl"), step=0.6)
        row["seconds"] = time.time() - t0
        rows.append(row)
        ok = ("ok" if g["bend_r_over_d"] >= MIN_BEND - 0.05 else "TIGHT BEND") if g["web"] >= WALL - 0.05 else "CLASH"
        print(f"  seed {seed:3d}: {row['steps']:4d} steps, {row['struts']:2d} struts, web {g['web']:.1f} mm, "
              f"bend r/D {g['bend_r_over_d']:.1f}, {row['mass_g']:.0f} g, {row['seconds']:.1f} s  {ok}")
    print(f"  {n} manifolds in {time.time() - t_all:.0f} s")
    return rows


if __name__ == "__main__":
    args = sys.argv[1:]

    def _opt(name, default=None):
        return args[args.index(name) + 1] if name in args else default

    if "--batch" in args:
        batch(int(_opt("--batch")), _opt("--stl-dir"))
    elif "--render" in args:
        render(_opt("--render"), quick="--quick" in args)
    elif "--stl" in args:
        m = build_manifold()
        print_report(m)
        mesh = export_stl(m, _opt("--stl"))
        print(f"  wrote {_opt('--stl')}: {len(mesh.faces):,} triangles")
    else:
        build_manifold_scene(show_controls=True, flow="--part-only" not in args).start()
