"""The bracket: our own four-bolt clevis envelope, and the GE challenge load cases on it.

Only the *load cases* are GE's (the 2013 GE jet engine bracket challenge). The
envelope below is ours: a base with four bolts and a clevis of two lugs and a
3/4 inch pin, at roughly the size of the real part. Nothing here is the
challenge CAD, so nothing computed on it can be compared with the winners.

Coordinates, mm. x runs from the bolts towards the pin, y across the width,
z up from the mounting plane (z = 0 is the face the bolts clamp). The pin
axis is y; the loads act in the x-z plane through the pin centre.

All shapes are boolean functions of points (numpy, any broadcastable
arrays), so the same definition voxelises at any resolution.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np

LBF = 4.4482216152605       # N
IN = 25.4                   # mm


@dataclass(frozen=True)
class Params:
    # side profile in the x-z plane (convex): the envelope's outline
    profile: Tuple[Tuple[float, float], ...] = ((-50.0, 0.0), (105.0, 0.0), (105.0, 70.0), (60.0, 70.0), (-50.0, 12.0))
    half_width_base: float = 35.0       # |y| limit of the body, x < clevis_x0
    half_width_clevis: float = 22.0     # |y| limit at the clevis
    clevis_x0: float = 62.0
    gap_half: float = 10.0              # half the gap between the lugs
    gap_z0: float = 22.0                # the gap is cut from here up
    pin_x: float = 82.0
    pin_z: float = 44.0
    bore_r: float = 0.75 * IN / 2.0     # 3/4 inch pin, 9.525 mm
    lug_r: float = 17.5                 # outer radius of the lugs' non-design ring
    bolts: Tuple[Tuple[float, float], ...] = ((-40.0, -25.0), (-40.0, 25.0), (30.0, -25.0), (30.0, 25.0))
    bolt_hole_r: float = 4.5            # M8 clearance
    bolt_head_r: float = 7.0            # access above the boss
    boss_r: float = 11.0                # washer / boss radius
    boss_h: float = 10.0
    material_density: float = 4.43      # g/cm3, Ti-6Al-4V


P = Params()

# ── GE challenge load cases ────────────────────────────────────────────────

GE_SOURCE = ("GE jet engine bracket challenge (GrabCAD, 2013): https://grabcad.com/challenges/ge-jet-engine-bracket-challenge ; "
             "the challenge text, read in the CAESS case-study reproduction "
             "https://mail.caess.eu/site/docs/casestudy/Caess_GE_Bracket.pdf: "
             "'Max static linear load of 8,000 lbs vertical up'; '8,500 lbs horizontal out'; "
             "'9,500 lbs 42 degrees from vertical'; 'Max static torsional load of 5,000 lb-in' "
             "at the intersection of the pin centreline and the midpoint between the clevis arms; "
             "Ti-6Al-4V, 'yield strength is 131 ksi'.")

CASES = {
    "vertical": {"label": "8,000 lbf vertical, up", "force_n": (0.0, 0.0, 8000.0 * LBF), "moment_nmm": (0.0, 0.0, 0.0)},
    "horizontal": {"label": "8,500 lbf horizontal, out", "force_n": (8500.0 * LBF, 0.0, 0.0), "moment_nmm": (0.0, 0.0, 0.0)},
    "diagonal": {"label": "9,500 lbf, 42° from vertical",
                 "force_n": (9500.0 * LBF * np.sin(np.radians(42.0)), 0.0, 9500.0 * LBF * np.cos(np.radians(42.0))),
                 "moment_nmm": (0.0, 0.0, 0.0)},
    "torsion": {"label": "5,000 lbf·in torsion about the vertical axis", "force_n": (0.0, 0.0, 0.0),
                "moment_nmm": (0.0, 0.0, 5000.0 * LBF * IN)},
}


# ── Shapes ──────────────────────────────────────────────────────────────────

def _in_profile(X, Z, prof):
    """Convex polygon in the x-z plane: all half-plane tests (counter-clockwise vertices)."""
    ok = np.ones(np.broadcast(X, Z).shape, bool)
    n = len(prof)
    for i in range(n):
        x0, z0 = prof[i]
        x1, z1 = prof[(i + 1) % n]
        ok &= (x1 - x0) * (Z - z0) - (z1 - z0) * (X - x0) >= 0.0
    return ok


def envelope(X, Y, Z, p: Params = P):
    """The outer envelope (the most the part may occupy), before keep-outs."""
    y_lim = np.where(X < p.clevis_x0, p.half_width_base, p.half_width_clevis)
    return _in_profile(X, Z, p.profile) & (np.abs(Y) <= y_lim)


def keepout(X, Y, Z, p: Params = P):
    """Where there must be no material: the lug gap, the pin bore, the bolt holes and head clearance."""
    gap = (X >= p.clevis_x0) & (np.abs(Y) < p.gap_half) & (Z >= p.gap_z0)
    bore = (X - p.pin_x) ** 2 + (Z - p.pin_z) ** 2 < p.bore_r ** 2
    out = gap | bore
    for bx, by in p.bolts:
        r2 = (X - bx) ** 2 + (Y - by) ** 2
        out |= (r2 < p.bolt_hole_r ** 2) & (Z < p.boss_h)
        out |= (r2 < p.bolt_head_r ** 2) & (Z >= p.boss_h)
    return out


def fixed_solid(X, Y, Z, p: Params = P):
    """Material that is not the optimiser's to remove: bolt bosses and the bearing ring of each lug."""
    out = np.zeros(np.broadcast(X, Y, Z).shape, bool)
    for bx, by in p.bolts:
        out |= ((X - bx) ** 2 + (Y - by) ** 2 < p.boss_r ** 2) & (Z < p.boss_h)
    r2 = (X - p.pin_x) ** 2 + (Z - p.pin_z) ** 2
    lug = (r2 < p.lug_r ** 2) & (np.abs(Y) >= p.gap_half) & (np.abs(Y) <= p.half_width_clevis)
    out |= lug
    return out & envelope(X, Y, Z, p)


def part_masks(X, Y, Z, p: Params = P) -> Dict[str, np.ndarray]:
    """Boolean masks at points: design, solid (fixed), void (everything not allowed)."""
    env = envelope(X, Y, Z, p)
    ko = keepout(X, Y, Z, p)
    solid = fixed_solid(X, Y, Z, p) & ~ko
    design = env & ~ko & ~solid
    return {"envelope": env, "keepout": ko, "solid": solid, "design": design}


# ── Grid helpers ────────────────────────────────────────────────────────────

def grid_box(p: Params = P, pad: float = 0.0):
    """(origin, extent) of the box that bounds the envelope."""
    xs = [v[0] for v in p.profile]
    zs = [v[1] for v in p.profile]
    lo = np.array([min(xs) - pad, -p.half_width_base - pad, min(zs) - pad])
    hi = np.array([max(xs) + pad, p.half_width_base + pad, max(zs) + pad])
    return lo, hi


def voxel_masks(h: float, p: Params = P):
    """Masks on a grid of cell h covering the envelope: dict of arrays plus origin and shape.
    Samples at voxel centres, in slabs (memory)."""
    lo, hi = grid_box(p)
    shape = tuple(int(np.ceil((hi[i] - lo[i]) / h)) for i in range(3))
    out = {k: np.zeros(shape, bool) for k in ("envelope", "keepout", "solid", "design")}
    cy = lo[1] + (np.arange(shape[1]) + 0.5) * h
    cz = lo[2] + (np.arange(shape[2]) + 0.5) * h
    for i0 in range(0, shape[0], 32):
        i1 = min(i0 + 32, shape[0])
        cx = lo[0] + (np.arange(i0, i1) + 0.5) * h
        X, Y, Z = np.meshgrid(cx, cy, cz, indexing="ij")
        m = part_masks(X, Y, Z, p)
        for k in out:
            out[k][i0:i1] = m[k]
    return out, lo, shape


# ── Loads and supports on a grid ────────────────────────────────────────────

def pin_centre(p: Params = P):
    return np.array([p.pin_x, 0.0, p.pin_z])


def _bore_faces(solid: np.ndarray, origin, h: float, p: Params = P):
    """Boundary faces of the bore: (centre (M, 3), outward normal (M, 3) pointing into the bore, area, node
    indices (M, 4, 3)). Faces of solid voxels with an empty neighbour whose centre is within the bore radius + a cell."""
    nx, ny, nz = solid.shape
    faces_c, faces_n, nodes = [], [], []
    for axis in range(3):
        for sign in (-1, 1):
            nb = np.zeros_like(solid)
            src = [slice(None)] * 3
            dst = [slice(None)] * 3
            if sign > 0:
                src[axis], dst[axis] = slice(1, None), slice(None, -1)
            else:
                src[axis], dst[axis] = slice(None, -1), slice(1, None)
            nb[tuple(dst)] = solid[tuple(src)]
            bnd = solid & ~nb
            idx = np.argwhere(bnd)
            if len(idx) == 0:
                continue
            c = origin + (idx + 0.5) * h
            c[:, axis] += 0.5 * sign * h
            d = np.sqrt((c[:, 0] - p.pin_x) ** 2 + (c[:, 2] - p.pin_z) ** 2)
            inlug = (np.abs(c[:, 1]) >= p.gap_half - 1e-6) & (np.abs(c[:, 1]) <= p.half_width_clevis + 1e-6)
            sel = (d <= p.bore_r + 1.25 * h) & inlug & (axis != 1)
            idx, c = idx[sel], c[sel]
            if len(idx) == 0:
                continue
            n = np.zeros((len(idx), 3))
            n[:, axis] = sign
            corners = []
            others = [a for a in range(3) if a != axis]
            for a in (0, 1):
                for b in (0, 1):
                    o = np.zeros(3, int)
                    o[axis] = 1 if sign > 0 else 0
                    o[others[0]], o[others[1]] = a, b
                    corners.append(idx + o)
            faces_c.append(c)
            faces_n.append(n)
            nodes.append(np.stack(corners, axis=1))
    return np.concatenate(faces_c), np.concatenate(faces_n), np.concatenate(nodes)


def pin_loads(solid: np.ndarray, origin, h: float, force, moment, p: Params = P) -> np.ndarray:
    """Nodal forces (nx+1, ny+1, nz+1, 3) for a pin load: net ``force`` (N) as a directional bearing
    load over the half of the bore that faces it (weight ~ cosine to the load), ``moment`` (N·mm) about
    the pin centre as tangential forces proportional to distance from the vertical axis through it.
    The nodal forces sum to the force and moment asked for (checked by ``net_force_moment``)."""
    origin = np.asarray(origin, float)
    fc, fn, fnodes = _bore_faces(solid, origin, h, p)
    area = h * h
    f_nodal = np.zeros(tuple(n + 1 for n in solid.shape) + (3,))
    F = np.asarray(force, float)
    M = np.asarray(moment, float)
    per_face = np.zeros((len(fc), 3))
    if np.linalg.norm(F) > 0:
        Fh = F / np.linalg.norm(F)
        w = np.maximum(0.0, -(fn @ Fh)) * area
        per_face += F[None, :] * (w / w.sum())[:, None]
    if np.linalg.norm(M) > 0:
        r = fc - pin_centre(p)
        Mh = M / np.linalg.norm(M)
        rp = r - np.outer(r @ Mh, Mh)
        denom = (area * (rp ** 2).sum(axis=1)).sum()
        per_face += np.cross(M[None, :], r) * area / denom
    for k in range(4):
        ii = fnodes[:, k, :]
        np.add.at(f_nodal, (ii[:, 0], ii[:, 1], ii[:, 2]), per_face * 0.25)
    return f_nodal


def net_force_moment(f_nodal: np.ndarray, origin, h: float, p: Params = P):
    """Total force and moment about the pin centre of a nodal force array."""
    idx = np.argwhere(np.abs(f_nodal).sum(axis=-1) > 0)
    pos = np.asarray(origin) + idx * h
    f = f_nodal[idx[:, 0], idx[:, 1], idx[:, 2]]
    return f.sum(axis=0), np.cross(pos - pin_centre(p), f).sum(axis=0)


def bolt_supports(solid: np.ndarray, origin, h: float, p: Params = P) -> np.ndarray:
    """Fixed nodes (bool, nodes grid x 3): all dofs on the mounting plane (z = 0) inside each washer
    ring (bolt-hole radius to boss radius), where the clamp holds the base."""
    nx, ny, nz = solid.shape
    fixed = np.zeros((nx + 1, ny + 1, nz + 1, 3), bool)
    xs = origin[0] + np.arange(nx + 1) * h
    ys = origin[1] + np.arange(ny + 1) * h
    z0 = int(round((0.0 - origin[2]) / h))
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    for bx, by in p.bolts:
        r2 = (X - bx) ** 2 + (Y - by) ** 2
        ring = (r2 >= (p.bolt_hole_r - 0.5 * h) ** 2) & (r2 <= p.boss_r ** 2)
        fixed[:, :, z0, :] |= ring[..., None]
    return fixed


def load_cases_on_grid(solid: np.ndarray, origin, h: float, p: Params = P):
    """The four GE load cases as ``(name, force, fixed)`` on a grid whose ``solid`` mask is the fixed
    ring plus design space (the bore voxels must be empty)."""
    fixed = bolt_supports(solid, origin, h, p)
    out = []
    for name, c in CASES.items():
        out.append((name, pin_loads(solid, origin, h, c["force_n"], c["moment_nmm"], p), fixed))
    return out
