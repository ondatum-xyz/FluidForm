"""StepWriter — Pure-Python ISO 10303-21 AP214 STEP file writer.

Supports exact B-Rep geometry for Box, Sphere, and Cylinder primitives.
No external dependencies required.

Investigation note (Phase 13):
  CadQuery is not available in this environment.  The mesh-based path
  (MarchingCubes → trimesh → cadquery → STEP) therefore falls back to this
  pure-Python analytic writer for scenes composed of the supported
  primitive types.  For unsupported or CSG-composed geometry the caller
  should use MarchingCubes.export_sdf_to_stl() and convert externally.
"""

from __future__ import annotations
import logging
import math
import datetime
from typing import List, Optional, Tuple

log = logging.getLogger("fluidform")


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _f(v: float) -> str:
    """Format a float for STEP (up to 10 significant figures, no trailing zeros)."""
    s = f"{v:.10g}"
    return s if s else "0."


def _refs(*ids: int) -> str:
    return ",".join(f"#{i}" for i in ids)


def _list_refs(ids) -> str:
    return f"({_refs(*ids)})"


Mat3 = Tuple[Tuple[float, float, float], ...]


def _quat_matrix(q) -> Mat3:
    """Rotation matrix of quaternion (x, y, z, w) — the same active rotation
    GeometryObject.rotate_vector applies (local → world)."""
    x, y, z, w = (float(q[0]), float(q[1]), float(q[2]), float(q[3]))
    n = math.sqrt(x*x + y*y + z*z + w*w) or 1.0
    x, y, z, w = x/n, y/n, z/n, w/n
    return ((1 - 2*(y*y + z*z), 2*(x*y - z*w),     2*(x*z + y*w)),
            (2*(x*y + z*w),     1 - 2*(x*x + z*z), 2*(y*z - x*w)),
            (2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x*x + y*y)))


def _mat_mul(a: Mat3, b: Mat3) -> Mat3:
    return tuple(tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3))
                 for i in range(3))


def _mat_vec(m: Mat3, x, y, z) -> Tuple[float, float, float]:
    return (m[0][0]*x + m[0][1]*y + m[0][2]*z,
            m[1][0]*x + m[1][1]*y + m[1][2]*z,
            m[2][0]*x + m[2][1]*y + m[2][2]*z)


#: The cylinder builder extrudes along +z; FluidForm's Cylinder extrudes along
#: local +y. Rotating -90° about x maps (x, y, z) → (x, z, -y), i.e. +z → +y.
_Z_TO_Y: Mat3 = ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, -1.0, 0.0))


# ─────────────────────────────────────────────────────────────────────────────
# Core entity accumulator
# ─────────────────────────────────────────────────────────────────────────────

class _StepFile:
    """Accumulates STEP DATA section entities with auto-incrementing IDs."""

    def __init__(self):
        self._edge_vertex = {}          # EDGE_CURVE id -> its start VERTEX_POINT
        self._lines: List[str] = []
        self._id = 0
        self.set_frame()

    # ── placement: builders emit object-local coordinates, pt()/dir() map
    # them into world space (rotate, then translate to the object's centre) ──
    def set_frame(self, center=(0.0, 0.0, 0.0), rot: Optional[Mat3] = None) -> None:
        self._origin = tuple(float(c) for c in center)
        self._rot = rot

    # ── raw entity writer ──────────────────────────────────────────────────
    def e(self, type_name: str, args: str) -> int:
        self._id += 1
        self._lines.append(f"#{self._id}={type_name}({args});")
        return self._id

    # ── geometry primitives ───────────────────────────────────────────────
    def pt(self, x, y, z) -> int:
        if self._rot is not None:
            x, y, z = _mat_vec(self._rot, x, y, z)
        ox, oy, oz = self._origin
        x, y, z = x + ox, y + oy, z + oz
        return self.e("CARTESIAN_POINT", f"'',({_f(x)},{_f(y)},{_f(z)})")

    def dir(self, x, y, z) -> int:
        if self._rot is not None:
            x, y, z = _mat_vec(self._rot, x, y, z)
        return self.e("DIRECTION", f"'',({_f(x)},{_f(y)},{_f(z)})")

    def vec(self, d: int, mag: float) -> int:
        return self.e("VECTOR", f"'',#{d},{_f(mag)}")

    def line(self, p: int, v: int) -> int:
        return self.e("LINE", f"'',#{p},#{v}")

    def circle(self, a2: int, r: float) -> int:
        return self.e("CIRCLE", f"'',#{a2},{_f(r)}")

    def vertex(self, p: int) -> int:
        return self.e("VERTEX_POINT", f"'',#{p}")

    def edge_curve(self, v1: int, v2: int, c: int) -> int:
        eid = self.e("EDGE_CURVE", f"'',#{v1},#{v2},#{c},.T.")
        self._edge_vertex[eid] = v1
        return eid

    def oriented_edge(self, e: int, sense: bool) -> int:
        s = ".T." if sense else ".F."
        return self.e("ORIENTED_EDGE", f"'',*,*,#{e},{s}")

    def edge_loop(self, oes: List[int]) -> int:
        return self.e("EDGE_LOOP", f"'',{_list_refs(oes)}")

    def face_outer_bound(self, loop: int) -> int:
        return self.e("FACE_OUTER_BOUND", f"'',#{loop},.T.")

    def axis2(self, pt: int, axis: int, ref: int) -> int:
        return self.e("AXIS2_PLACEMENT_3D", f"'',#{pt},#{axis},#{ref}")

    def plane(self, a2: int) -> int:
        return self.e("PLANE", f"'',#{a2}")

    def spherical_surface(self, a2: int, r: float) -> int:
        return self.e("SPHERICAL_SURFACE", f"'',#{a2},{_f(r)}")

    def cylindrical_surface(self, a2: int, r: float) -> int:
        return self.e("CYLINDRICAL_SURFACE", f"'',#{a2},{_f(r)}")

    def conical_surface(self, a2: int, r: float, half_ang: float) -> int:
        return self.e("CONICAL_SURFACE", f"'',#{a2},{_f(r)},{_f(half_ang)}")

    def advanced_face(self, bounds: List[int], surf: int, sense: bool) -> int:
        s = ".T." if sense else ".F."
        return self.e("ADVANCED_FACE", f"'',{_list_refs(bounds)},#{surf},{s}")

    def closed_shell(self, faces: List[int]) -> int:
        return self.e("CLOSED_SHELL", f"'',{_list_refs(faces)}")

    def manifold_solid(self, shell: int) -> int:
        return self.e("MANIFOLD_SOLID_BREP", f"'solid',#{shell}")

    # ── representation units (AP214 mandatory boilerplate) ─────────────────
    def write_units(self) -> Tuple[int, int]:
        """Write SI millimetre + radian units context. Returns (rep_ctx_id, length_unit_id)."""
        # Complex entity instances list their parts in alphabetical order,
        # and SI_UNIT is (prefix, name). Issue #175: the length unit was
        # written SI_UNIT($,.MILLI.) -- no prefix, a unit named "MILLI" --
        # so readers fell back to metres and every FluidForm STEP file
        # opened 1000x too large.
        def _complex(text: str) -> int:
            self._id += 1
            self._lines.append(f"#{self._id}={text};")
            return self._id

        len_unit = _complex("(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.))")
        ang_unit = _complex("(NAMED_UNIT(*)PLANE_ANGLE_UNIT()SI_UNIT($,.RADIAN.))")
        sol_unit = _complex("(NAMED_UNIT(*)SI_UNIT($,.STERADIAN.)SOLID_ANGLE_UNIT())")

        uncert      = self.e("UNCERTAINTY_MEASURE_WITH_UNIT",
                             f"LENGTH_MEASURE(1.E-7),#{len_unit},"
                             f"'DISTANCE_ACCURACY_VALUE','Maximum model space distance'")

        rep_ctx = self._id + 1
        self._id += 1
        self._lines.append(
            f"#{rep_ctx}=(GEOMETRIC_REPRESENTATION_CONTEXT(3)"
            f"GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#{uncert}))"
            f"GLOBAL_UNIT_ASSIGNED_CONTEXT((#{len_unit},#{ang_unit},#{sol_unit}))"
            f"REPRESENTATION_CONTEXT('Context #1','3D Context with UNIT and UNCERTAINTY'));")

        return rep_ctx, len_unit

    def data_section(self) -> str:
        return "\n".join(self._lines)


# ─────────────────────────────────────────────────────────────────────────────
# Primitive B-Rep builders
# ─────────────────────────────────────────────────────────────────────────────

def _build_box(sf: _StepFile, cx, cy, cz, hx, hy, hz) -> int:
    """Build a box BREP centered at (cx,cy,cz) with half-extents (hx,hy,hz).
    Returns MANIFOLD_SOLID_BREP entity id."""
    x0, x1 = cx - hx, cx + hx
    y0, y1 = cy - hy, cy + hy
    z0, z1 = cz - hz, cz + hz

    # 8 corners: v[i] = (xi, yi, zi) using binary encoding
    corners = [
        (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),  # bottom
        (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),  # top
    ]
    cp = [sf.pt(*c) for c in corners]
    vp = [sf.vertex(p) for p in cp]

    # 12 edges: (start_vertex_idx, end_vertex_idx)
    edge_def: List[Tuple[int, int]] = [
        (0, 1), (1, 2), (2, 3), (3, 0),  # bottom ring
        (4, 5), (5, 6), (6, 7), (7, 4),  # top ring
        (0, 4), (1, 5), (2, 6), (3, 7),  # verticals
    ]
    ec_ids = []
    for i, j in edge_def:
        dx = corners[j][0] - corners[i][0]
        dy = corners[j][1] - corners[i][1]
        dz = corners[j][2] - corners[i][2]
        L  = math.sqrt(dx*dx + dy*dy + dz*dz)
        p  = sf.pt(*corners[i])
        d  = sf.dir(dx/L, dy/L, dz/L)
        v  = sf.vec(d, L)
        li = sf.line(p, v)
        ec_ids.append(sf.edge_curve(vp[i], vp[j], li))

    # edge_map: (i,j) → (ec_id, forward_sense)
    edge_map = {}
    for k, (i, j) in enumerate(edge_def):
        edge_map[(i, j)] = (ec_ids[k], True)
        edge_map[(j, i)] = (ec_ids[k], False)

    def _plane_face(loop_verts, normal, ref_dir) -> int:
        oes = []
        for a in range(len(loop_verts)):
            vi = loop_verts[a]
            vj = loop_verts[(a + 1) % len(loop_verts)]
            eid, sense = edge_map[(vi, vj)]
            oes.append(sf.oriented_edge(eid, sense))
        lp  = sf.edge_loop(oes)
        fob = sf.face_outer_bound(lp)
        mx  = sum(corners[v][0] for v in loop_verts) / len(loop_verts)
        my  = sum(corners[v][1] for v in loop_verts) / len(loop_verts)
        mz  = sum(corners[v][2] for v in loop_verts) / len(loop_verts)
        fpt = sf.pt(mx, my, mz)
        fn  = sf.dir(*normal)
        fr  = sf.dir(*ref_dir)
        a2  = sf.axis2(fpt, fn, fr)
        pl  = sf.plane(a2)
        return sf.advanced_face([fob], pl, True)

    # 6 faces — winding verified by right-hand rule (outward normals)
    f_bot   = _plane_face([0, 3, 2, 1], (0, 0, -1), (1, 0, 0))
    f_top   = _plane_face([4, 5, 6, 7], (0, 0,  1), (1, 0, 0))
    f_front = _plane_face([0, 1, 5, 4], (0, -1, 0), (1, 0, 0))
    f_back  = _plane_face([2, 3, 7, 6], (0,  1, 0), (1, 0, 0))
    f_left  = _plane_face([0, 4, 7, 3], (-1, 0, 0), (0, 1, 0))
    f_right = _plane_face([1, 2, 6, 5], ( 1, 0, 0), (0, 1, 0))

    shell = sf.closed_shell([f_bot, f_top, f_front, f_back, f_left, f_right])
    return sf.manifold_solid(shell)


def _build_sphere(sf: _StepFile, cx, cy, cz, r) -> int:
    """Build a sphere BREP. Returns MANIFOLD_SOLID_BREP entity id."""
    # Two hemispheres sharing an equator circle edge.
    # Seam vertex at (cx+r, cy, cz).
    seam_pt = sf.pt(cx + r, cy, cz)
    seam_v  = sf.vertex(seam_pt)

    # Sphere surface (both hemispheres reference the same SPHERICAL_SURFACE)
    sph_pt  = sf.pt(cx, cy, cz)
    sph_ax  = sf.dir(0, 0, 1)
    sph_ref = sf.dir(1, 0, 0)
    sph_a2  = sf.axis2(sph_pt, sph_ax, sph_ref)
    sph_srf = sf.spherical_surface(sph_a2, r)

    # Equator circle (at z=cz, full circle, seam at +x)
    eq_pt  = sf.pt(cx, cy, cz)
    eq_ax  = sf.dir(0, 0, 1)
    eq_ref = sf.dir(1, 0, 0)
    eq_a2  = sf.axis2(eq_pt, eq_ax, eq_ref)
    eq_c   = sf.circle(eq_a2, r)
    eq_ec  = sf.edge_curve(seam_v, seam_v, eq_c)  # degenerate full-circle edge

    # North hemisphere (z ≥ cz) — equator loop forward (.T.)
    n_oe   = sf.oriented_edge(eq_ec, True)
    n_loop = sf.edge_loop([n_oe])
    n_fob  = sf.face_outer_bound(n_loop)
    n_face = sf.advanced_face([n_fob], sph_srf, True)

    # South hemisphere (z ≤ cz) — equator loop reversed (.F.). Same sense as
    # the north: a sphere's normal points out on both halves (with .F. here
    # the halves cancelled and CAD read a solid of no volume, #309).
    s_oe   = sf.oriented_edge(eq_ec, False)
    s_loop = sf.edge_loop([s_oe])
    s_fob  = sf.face_outer_bound(s_loop)
    s_face = sf.advanced_face([s_fob], sph_srf, True)

    shell = sf.closed_shell([n_face, s_face])
    return sf.manifold_solid(shell)


def _build_cylinder(sf: _StepFile, cx, cy, cz, r, h) -> int:
    """Build a cylinder BREP centred at (cx,cy,cz), axis +z, height h.
    Returns MANIFOLD_SOLID_BREP entity id."""
    z_bot = cz - h / 2.0
    z_top = cz + h / 2.0

    # Seam vertices on the +x side of the cylinder
    bot_pt = sf.pt(cx + r, cy, z_bot)
    top_pt = sf.pt(cx + r, cy, z_top)
    bot_v  = sf.vertex(bot_pt)
    top_v  = sf.vertex(top_pt)

    # Bottom circle (z = z_bot, axis -z for outward normal downward)
    bc_pt  = sf.pt(cx, cy, z_bot)
    bc_ax  = sf.dir(0, 0, -1)
    bc_ref = sf.dir(1, 0, 0)
    bc_a2  = sf.axis2(bc_pt, bc_ax, bc_ref)
    bc_c   = sf.circle(bc_a2, r)
    bot_ec = sf.edge_curve(bot_v, bot_v, bc_c)   # full-circle edge

    # Top circle (z = z_top, axis +z for outward normal upward)
    tc_pt  = sf.pt(cx, cy, z_top)
    tc_ax  = sf.dir(0, 0, 1)
    tc_ref = sf.dir(1, 0, 0)
    tc_a2  = sf.axis2(tc_pt, tc_ax, tc_ref)
    tc_c   = sf.circle(tc_a2, r)
    top_ec = sf.edge_curve(top_v, top_v, tc_c)   # full-circle edge

    # Seam line (straight edge on the +x meridian from bottom to top)
    sl_pt  = sf.pt(cx + r, cy, z_bot)
    sl_dir = sf.dir(0, 0, 1)
    sl_mag = sf.vec(sl_dir, h)
    sl_ln  = sf.line(sl_pt, sl_mag)
    seam_ec = sf.edge_curve(bot_v, top_v, sl_ln)

    # Cylindrical surface (axis +z, ref +x)
    cs_pt  = sf.pt(cx, cy, cz)
    cs_ax  = sf.dir(0, 0, 1)
    cs_ref = sf.dir(1, 0, 0)
    cs_a2  = sf.axis2(cs_pt, cs_ax, cs_ref)
    cyl_srf = sf.cylindrical_surface(cs_a2, r)

    # ── Bottom cap face (normal -z, outward) ──
    # Equator circle axis is -z → forward direction is CW from above = CCW from below ✓
    b_oe   = sf.oriented_edge(bot_ec, True)
    b_loop = sf.edge_loop([b_oe])
    b_fob  = sf.face_outer_bound(b_loop)
    bot_face = sf.advanced_face([b_fob], sf.plane(bc_a2), True)

    # ── Top cap face (normal +z, outward) ──
    t_oe   = sf.oriented_edge(top_ec, True)
    t_loop = sf.edge_loop([t_oe])
    t_fob  = sf.face_outer_bound(t_loop)
    top_face = sf.advanced_face([t_fob], sf.plane(tc_a2), True)

    side_face = _side_face(sf, cyl_srf, bot_ec, top_ec, seam_ec)
    shell = sf.closed_shell([bot_face, top_face, side_face])
    return sf.manifold_solid(shell)


def _side_face(sf: _StepFile, surf: int, bot_ec: int, top_ec: int, seam_ec: int, sense: bool = True) -> int:
    """The face of a surface of revolution about +z between a bottom circle
    (axis -z) and a top circle (axis +z), cut along a seam line from bottom
    to top. Each circle runs the other way round from its cap, as every edge
    of a closed shell must (#309: with the bottom circle the same way round
    as its cap, the loop wound round the surface twice and CAD dropped the
    face). In (angle, height), unwrapped and seen from outside: down the
    seam, along the bottom, up the seam, back along the top."""
    loop = sf.edge_loop([sf.oriented_edge(seam_ec, False), sf.oriented_edge(bot_ec, False),
                         sf.oriented_edge(seam_ec, True), sf.oriented_edge(top_ec, False)])
    return sf.advanced_face([sf.face_outer_bound(loop)], surf, sense)


def _circle_edge(sf: _StepFile, z: float, r: float, up: bool) -> Tuple[int, int]:
    """A full circle of radius r round the z axis at height z, its axis +z
    (``up``) or -z, as an edge from and to one vertex at (r, 0, z).
    Returns (edge, axis2 of the circle)."""
    v = sf.vertex(sf.pt(r, 0.0, z))
    a2 = sf.axis2(sf.pt(0.0, 0.0, z), sf.dir(0, 0, 1 if up else -1), sf.dir(1, 0, 0))
    return sf.edge_curve(v, v, sf.circle(a2, r)), a2


def _seam_edge(sf: _StepFile, bot_ec: int, top_ec: int, r0: float, z0: float, r1: float, z1: float) -> int:
    """The straight seam from (r0, 0, z0) to (r1, 0, z1), between the
    vertices of two circle edges."""
    v0 = sf._edge_vertex[bot_ec]
    v1 = sf._edge_vertex[top_ec]
    dx, dz = r1 - r0, z1 - z0
    ln = math.hypot(dx, dz)
    line = sf.line(sf.pt(r0, 0.0, z0), sf.vec(sf.dir(dx / ln, 0.0, dz / ln), ln))
    return sf.edge_curve(v0, v1, line)


def _cap(sf: _StepFile, a2: int, outer: int, hole: Optional[int] = None) -> int:
    """A flat cap: the plane of circle ``a2`` (normal along its axis), bounded
    by the circle edge ``outer`` and, for an annulus, the hole's edge."""
    bounds = [sf.face_outer_bound(sf.edge_loop([sf.oriented_edge(outer, True)]))]
    if hole is not None:
        bounds.append(sf.e("FACE_BOUND", f"'',#{sf.edge_loop([sf.oriented_edge(hole, False)])},.T."))
    return sf.advanced_face(bounds, sf.plane(a2), True)


def _build_frustum(sf: _StepFile, r1: float, r2: float, h: float) -> int:
    """A cone frustum about +z: radius r1 at z = -h/2, r2 at +h/2 (both > 0,
    unequal)."""
    hh = 0.5 * h
    bot, bot_a2 = _circle_edge(sf, -hh, r1, up=False)
    top, top_a2 = _circle_edge(sf, hh, r2, up=True)
    seam = _seam_edge(sf, bot, top, r1, -hh, r2, hh)
    # STEP's cone widens along its axis from the radius at its origin; put the
    # origin at the narrow end and point the axis to the wide one.
    if r2 > r1:
        a2 = sf.axis2(sf.pt(0, 0, -hh), sf.dir(0, 0, 1), sf.dir(1, 0, 0))
        surf = sf.conical_surface(a2, r1, math.atan((r2 - r1) / h))
    else:
        a2 = sf.axis2(sf.pt(0, 0, hh), sf.dir(0, 0, -1), sf.dir(1, 0, 0))
        surf = sf.conical_surface(a2, r2, math.atan((r1 - r2) / h))
    faces = [_cap(sf, bot_a2, bot), _cap(sf, top_a2, top), _side_face(sf, surf, bot, top, seam)]
    return sf.manifold_solid(sf.closed_shell(faces))


def _build_capsule(sf: _StepFile, r: float, h: float) -> int:
    """A capsule about +z: a cylinder of radius r between z = ±h/2 with a
    hemisphere on each end."""
    hh = 0.5 * h
    bot, _ = _circle_edge(sf, -hh, r, up=False)
    top, _ = _circle_edge(sf, hh, r, up=True)
    seam = _seam_edge(sf, bot, top, r, -hh, r, hh)
    side = _side_face(sf, sf.cylindrical_surface(sf.axis2(sf.pt(0, 0, 0), sf.dir(0, 0, 1), sf.dir(1, 0, 0)), r),
                      bot, top, seam)
    faces = [side]
    for z, edge in ((hh, top), (-hh, bot)):
        sph = sf.spherical_surface(sf.axis2(sf.pt(0, 0, z), sf.dir(0, 0, 1), sf.dir(1, 0, 0)), r)
        faces.append(sf.advanced_face([sf.face_outer_bound(sf.edge_loop([sf.oriented_edge(edge, True)]))],
                                      sph, True))
    return sf.manifold_solid(sf.closed_shell(faces))


def _build_pipe(sf: _StepFile, r_in: float, r_out: float, h: float) -> int:
    """A tube about +z between z = ±h/2, radii r_in < r_out."""
    hh = 0.5 * h
    ob, ob_a2 = _circle_edge(sf, -hh, r_out, up=False)
    ot, ot_a2 = _circle_edge(sf, hh, r_out, up=True)
    ib, _ = _circle_edge(sf, -hh, r_in, up=False)
    it, _ = _circle_edge(sf, hh, r_in, up=True)
    o_seam = _seam_edge(sf, ob, ot, r_out, -hh, r_out, hh)
    i_seam = _seam_edge(sf, ib, it, r_in, -hh, r_in, hh)
    axis = sf.axis2(sf.pt(0, 0, 0), sf.dir(0, 0, 1), sf.dir(1, 0, 0))
    outer = _side_face(sf, sf.cylindrical_surface(axis, r_out), ob, ot, o_seam)
    # The bore faces the axis: against the cylinder's normal, and each edge
    # the other way round from the outer face's pattern.
    loop = sf.edge_loop([sf.oriented_edge(ib, True), sf.oriented_edge(i_seam, True),
                         sf.oriented_edge(it, True), sf.oriented_edge(i_seam, False)])
    inner = sf.advanced_face([sf.face_outer_bound(loop)], sf.cylindrical_surface(axis, r_in), False)
    faces = [_cap(sf, ob_a2, ob, ib), _cap(sf, ot_a2, ot, it), outer, inner]
    return sf.manifold_solid(sf.closed_shell(faces))


def _build_torus(sf: _StepFile, R: float, r: float) -> int:
    """A torus about +z: ring radius R, tube radius r (r < R). One face,
    cut along the outer equator and one meridian, which meet at (R + r, 0, 0)."""
    v = sf.vertex(sf.pt(R + r, 0.0, 0.0))
    equator = sf.edge_curve(v, v, sf.circle(sf.axis2(sf.pt(0, 0, 0), sf.dir(0, 0, 1), sf.dir(1, 0, 0)), R + r))
    # The meridian's axis is -y, so it runs from +x up over the tube (+z):
    # the direction the torus's own v parameter runs.
    meridian = sf.edge_curve(v, v, sf.circle(sf.axis2(sf.pt(R, 0, 0), sf.dir(0, -1, 0), sf.dir(1, 0, 0)), r))
    surf = sf.e("TOROIDAL_SURFACE", f"'',#{sf.axis2(sf.pt(0, 0, 0), sf.dir(0, 0, 1), sf.dir(1, 0, 0))},{_f(R)},{_f(r)}")
    # (u, v) unwrapped: along the equator, up the meridian, back, down.
    loop = sf.edge_loop([sf.oriented_edge(equator, True), sf.oriented_edge(meridian, True),
                         sf.oriented_edge(equator, False), sf.oriented_edge(meridian, False)])
    face = sf.advanced_face([sf.face_outer_bound(loop)], surf, True)
    return sf.manifold_solid(sf.closed_shell([face]))


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

#: Primitive class names that this writer handles analytically.
SUPPORTED_PRIMITIVES = frozenset({"Box", "Sphere", "Cylinder", "Torus", "Cone", "RoundCone", "Pipe"})


def step_unsupported_reason(obj) -> Optional[str]:
    """Why *obj* cannot be written exactly as a STEP solid, or None if it can.

    A supported class is not enough: union/subtraction/intersection, the
    apply_* deformations, tile() and surface_roughen() all rewrite the
    object's SDF in place (an IR operator in ``_ir_ops``) without changing
    its class, and writing the bare primitive would drop them. Some
    parameters have no exact solid here either: a cone to a point, a round
    cone with unequal ends (only the capsule is written), a torus whose
    tube passes through its axis, a pipe with no bore.
    """
    cls = obj.__class__.__name__
    if cls not in SUPPORTED_PRIMITIVES:
        return "unsupported type"
    if getattr(obj, "_ir_ops", ()) or "SDF" in vars(obj):
        return "modified by CSG/deformation"
    if cls == "Cone" and min(float(obj.r1), float(obj.r2)) <= 0:
        return "a cone to a point"
    if cls == "RoundCone" and abs(float(obj.r1) - float(obj.r2)) > 1e-12:
        return "a round cone with unequal ends (only the capsule is written)"
    if cls == "Torus" and not 0 < float(obj.ty) < float(obj.tx):
        return "a torus whose tube reaches its axis"
    if cls == "Pipe" and float(obj.radius) - 0.5 * float(obj.thickness) <= 0:
        return "a pipe with no bore"
    return None


def _build_primitive(sf: _StepFile, obj) -> int:
    """The MANIFOLD_SOLID_BREP of a supported primitive, in its local frame."""
    cls = obj.__class__.__name__
    if cls == "Box":
        b = obj.bounds
        return _build_box(sf, 0.0, 0.0, 0.0, float(b[0]), float(b[1]), float(b[2]))
    if cls == "Sphere":
        return _build_sphere(sf, 0.0, 0.0, 0.0, float(obj.radius))
    if cls == "Cylinder":
        return _build_cylinder(sf, 0.0, 0.0, 0.0, float(obj.radius), float(obj.height))
    if cls == "Cone":
        r1, r2, h = float(obj.r1), float(obj.r2), float(obj.h)
        if abs(r1 - r2) < 1e-12:
            return _build_cylinder(sf, 0.0, 0.0, 0.0, r1, h)
        return _build_frustum(sf, r1, r2, h)
    if cls == "RoundCone":
        return _build_capsule(sf, float(obj.r1), float(obj.height))
    if cls == "Pipe":
        r, t = float(obj.radius), float(obj.thickness)
        return _build_pipe(sf, r - 0.5 * t, r + 0.5 * t, float(obj.height))
    if cls == "Torus":
        return _build_torus(sf, float(obj.tx), float(obj.ty))
    raise ValueError(f"no STEP builder for {cls}")


def _label(obj) -> str:
    cls = obj.__class__.__name__
    name = getattr(obj, "name", None)
    return f"{cls} '{name}'" if name else cls


def write_scene_step(objects: list, path: str, name: str = "FluidForm Scene",
                     strict: bool = False) -> bool:
    """Write a minimal AP214 STEP file for a list of FluidForm geometry objects.

    Only unmodified primitives in ``SUPPORTED_PRIMITIVES`` (``Box``,
    ``Sphere``, ``Cylinder``, ``Cone``, ``Torus``, ``Pipe`` and the capsule,
    a ``RoundCone`` with equal ends) are written (centre and orientation applied). Anything else — other types, or
    a supported primitive modified by CSG/deformation (see
    ``step_unsupported_reason``) — is skipped and named in a
    ``[StepWriter] SKIPPED`` line. Disabled objects are left out, as in the
    renderer.

    Parameters
    ----------
    objects : list of GeometryObject
        Scene objects to export.
    path    : str
        Output ``.step`` / ``.stp`` file path.
    name    : str
        Scene name embedded in the file header.
    strict  : bool
        If True, raise ``ValueError`` instead of writing a partial file when
        any enabled object would be skipped.

    Returns
    -------
    bool
        True if at least one solid was written, False if nothing writable.
        True does not mean every object was written — use ``strict=True``
        or check ``step_unsupported_reason`` up front for that.
    """
    reasons = [(o, step_unsupported_reason(o)) for o in objects
               if getattr(o, "enabled", True)]
    skipped = [(o, r) for o, r in reasons if r is not None]
    writable = [o for o, r in reasons if r is None]
    if skipped:
        listing = ", ".join(f"{_label(o)} ({r})" for o, r in skipped)
        if strict:
            raise ValueError(
                f"write_scene_step(strict=True): {len(skipped)} object(s) "
                f"cannot be written exactly: {listing}")
        log.warning(f"[StepWriter] SKIPPED {len(skipped)} object(s): {listing}")

    # ── Mandatory AP214 product/context boilerplate ─────────────────────────
    sf, rep_ctx, app_ctx = _begin()
    solid_ids = _primitive_items(sf, writable)
    solid_labels = [o.__class__.__name__ for o in writable]
    if not solid_ids:
        return False

    _finish(sf, path, name, "ADVANCED_BREP_SHAPE_REPRESENTATION", solid_ids, rep_ctx, app_ctx)

    n = len(solid_ids)
    kinds = ", ".join(solid_labels)
    log.info(f"[StepWriter] Wrote {n} solid(s) ({kinds}) → {path}")
    return True


def _primitive_items(sf: _StepFile, objects) -> List[int]:
    """A MANIFOLD_SOLID_BREP for each (writable) primitive, placed in the world."""
    ids = []
    for obj in objects:
        cls = obj.__class__.__name__
        q = getattr(obj, "orientation", None)
        rot = _quat_matrix(q) if q is not None else None
        if cls not in ("Box", "Sphere"):
            # Builders of round solids work about +z; these primitives' axis is local +y.
            rot = _mat_mul(rot, _Z_TO_Y) if rot is not None else _Z_TO_Y
        sf.set_frame(obj.center, rot)          # builders work in the local frame
        ids.append(_build_primitive(sf, obj))
    sf.set_frame()
    return ids


def _begin() -> Tuple[_StepFile, int, int]:
    """A _StepFile with the AP214 units and application context written.
    Returns (sf, rep_ctx, app_ctx)."""
    sf = _StepFile()
    rep_ctx, _len_unit = sf.write_units()
    app_ctx = sf.e("APPLICATION_CONTEXT",
                   "'core data for automotive mechanical design processes'")
    sf.e("APPLICATION_PROTOCOL_DEFINITION",
         f"'INTERNATIONAL STANDARD','automotive_design',2000,#{app_ctx}")
    return sf, rep_ctx, app_ctx


def _finish(sf: _StepFile, path: str, name: str, rep_type: str,
            items: List[int], rep_ctx: int, app_ctx: int) -> None:
    """Wire `items` into a product via a `rep_type` shape representation and
    write the file."""
    shape_rep = sf.e(rep_type, f"'{_repr_safe(name)}',{_list_refs(items)},#{rep_ctx}")

    prod_name = _repr_safe(name)
    prod      = sf.e("PRODUCT", f"'{prod_name}','{prod_name}','{prod_name}',(#{app_ctx})")
    sf.e("PRODUCT_CONTEXT", f"'',#{app_ctx},'mechanical'")
    pdf       = sf.e("PRODUCT_DEFINITION_FORMATION", f"'','',#{prod}")
    pdc       = sf.e("PRODUCT_DEFINITION_CONTEXT", f"'',#{app_ctx},'design'")
    pd        = sf.e("PRODUCT_DEFINITION", f"'design','',#{pdf},#{pdc}")
    pds       = sf.e("PRODUCT_DEFINITION_SHAPE", f"'','',#{pd}")
    sf.e("SHAPE_DEFINITION_REPRESENTATION", f"#{pds},#{shape_rep}")

    now = datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%S")
    header = (
        "ISO-10303-21;\n"
        "HEADER;\n"
        f"FILE_DESCRIPTION(('{_repr_safe(name)}'),'2;1');\n"
        f"FILE_NAME('{_repr_safe(str(path))}','{now}',('FluidForm'),(''),"
        f"'FluidForm StepWriter','','');\n"
        "FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));\n"
        "ENDSEC;\n"
        "DATA;\n"
    )
    footer = "ENDSEC;\nEND-ISO-10303-21;\n"
    with open(path, "w", encoding="ascii") as fh:
        fh.write(header)
        fh.write(sf.data_section())
        fh.write("\n")
        fh.write(footer)


# ─────────────────────────────────────────────────────────────────────────────
# Tessellated (faceted) solids — issue #175
# ─────────────────────────────────────────────────────────────────────────────

def _plane_fit(pts):
    """(unit normal, centroid) of the least-squares plane through pts."""
    import numpy as np
    c = pts.mean(axis=0)
    return np.linalg.svd(pts - c, full_matrices=False)[2][2], c


def _coplanar_faces(verts, tris):
    """Group a closed mesh's triangles into planar polygon faces (#202).

    Marching cubes leaves flat parts of a surface as many exactly coplanar
    triangles (to float32 rounding). Each face here is a set of triangles
    joined across shared edges whose vertices all lie within a tight
    tolerance (1e-6 of the part's size) of one least-squares plane, bounded
    by a single outer loop and any number of holes. A set that fails any
    check (a vertex the boundary passes twice, more than one outer loop,
    loop areas that don't add up) stays as triangles.

    Returns (faces, singles): faces as (normal, point, loops) with loops
    lists of mesh vertex indices, the outer loop first (anticlockwise about
    the normal, holes clockwise: the face is on each loop's left), and
    singles the indices of the triangles left as they are.
    """
    import numpy as np
    m = len(tris)
    scale = max(float(np.abs(verts).max()), 1.0)
    tight, loose = 1e-6 * scale, 1e-4 * scale
    p = verts[tris]
    nrm = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    area2 = np.linalg.norm(nrm, axis=1)
    good = area2 > 1e-12
    unit = np.where(good[:, None], nrm / np.maximum(area2, 1e-300)[:, None], 0.0)

    # Pairs of triangles across each edge (a closed mesh: two per edge).
    nv = len(verts)
    a = tris.reshape(-1)
    b = tris[:, [1, 2, 0]].reshape(-1)
    opp = tris[:, [2, 0, 1]].reshape(-1)            # the vertex off each edge
    tri = np.repeat(np.arange(m), 3)
    key = np.minimum(a, b).astype(np.int64) * nv + np.maximum(a, b)
    order = np.argsort(key, kind="stable")
    ks = key[order]
    same = np.nonzero(ks[1:] == ks[:-1])[0]
    e1, e2 = order[same], order[same + 1]
    t1, t2 = tri[e1], tri[e2]
    # Candidates: each triangle's far vertex near the other's plane, normals agreeing.
    d12 = np.abs(np.einsum("ij,ij->i", unit[t1], verts[opp[e2]] - p[t1, 0]))
    d21 = np.abs(np.einsum("ij,ij->i", unit[t2], verts[opp[e1]] - p[t2, 0]))
    cand = (d12 < loose) & (d21 < loose) & (np.einsum("ij,ij->i", unit[t1], unit[t2]) > 0.0)
    t1, t2 = t1[cand], t2[cand]
    if not len(t1):
        return [], np.arange(m)
    nbr = [[] for _ in range(m)]
    for x, y in zip(t1.tolist(), t2.tolist()):
        nbr[x].append(y)
        nbr[y].append(x)

    def grow(seed, n, c, allowed):
        """Triangles reachable from seed through candidates, every vertex within tight of the plane."""
        off = lambda t: np.abs((verts[tris[t]] - c) @ n).max() <= tight
        if not off(seed):
            return [seed]
        out, seen, stack = [seed], {seed}, [seed]
        while stack:
            t = stack.pop()
            for u in nbr[t]:
                if u not in seen and u in allowed:
                    seen.add(u)
                    if off(u):
                        out.append(u)
                        stack.append(u)
        return out

    faces, singles = [], []
    assigned = np.zeros(m, bool)
    for start in np.nonzero([len(x) > 0 for x in nbr])[0].tolist():
        if assigned[start]:
            continue
        # The candidate component, then planar regions inside it.
        comp, stack = {start}, [start]
        while stack:
            for u in nbr[stack.pop()]:
                if u not in comp:
                    comp.add(u)
                    stack.append(u)
        assigned[list(comp)] = True
        left = set(comp)
        while left:
            seed = max(left, key=lambda t: area2[t])
            n, c = unit[seed], p[seed, 0]
            region = [seed]
            for _ in range(4):                  # refit until the region stops growing
                n, c = _plane_fit(verts[np.unique(tris[region])])
                grown = grow(seed, n, c, left)
                if len(grown) <= len(region):
                    break
                region = grown
            left.difference_update(region)
            face = _polygon(verts, tris, region, n, c, unit, area2) if len(region) > 1 else None
            if face is None:
                singles.extend(region)
            else:
                faces.append(face)
    singles.extend(np.nonzero(~assigned)[0].tolist())
    return faces, np.asarray(sorted(singles), dtype=np.int64)


def _polygon(verts, tris, region, n, c, unit, area2):
    """(normal, point, loops) of a planar triangle set, or None (see _coplanar_faces)."""
    import numpy as np
    region = np.asarray(region)
    if float(unit[region].sum(axis=0) @ n) < 0.0:
        n = -n                                  # the triangles' side
    t = tris[region]
    da = np.concatenate([t[:, 0], t[:, 1], t[:, 2]])
    db = np.concatenate([t[:, 1], t[:, 2], t[:, 0]])
    inner = set(zip(da.tolist(), db.tolist()))
    nxt = {}
    for x, y in zip(da.tolist(), db.tolist()):
        if (y, x) not in inner:                 # a boundary edge, face on its left
            if x in nxt:
                return None                     # the boundary passes x twice
            nxt[x] = y
    loops = []
    while nxt:
        v0, v = next(iter(nxt.items()))
        loop = [v0]
        del nxt[v0]
        while v != v0:
            loop.append(v)
            v = nxt.pop(v, None)
            if v is None:
                return None
        loops.append(loop)
    u = np.cross(n, (1.0, 0.0, 0.0) if abs(n[0]) < 0.9 else (0.0, 1.0, 0.0))
    u /= np.linalg.norm(u)
    w = np.cross(n, u)

    def signed_area(loop):
        q = verts[loop] - c
        x, y = q @ u, q @ w
        return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))

    areas = [signed_area(lp) for lp in loops]
    outer = [i for i, s in enumerate(areas) if s > 0.0]
    total = 0.5 * float(area2[region].sum())
    if len(outer) != 1 or abs(sum(areas) - total) > 1e-6 * max(total, 1e-12) + 1e-12:
        return None
    k = outer[0]
    return n, c, [loops[k]] + loops[:k] + loops[k + 1:]


def _faceted_shell(sf: _StepFile, verts, tris, flip: bool, merge: bool = True) -> int:
    """CLOSED_SHELL of planar ADVANCED_FACEs with shared topology: one
    VERTEX_POINT per mesh vertex and one EDGE_CURVE per mesh edge, used by
    both faces on it. Readers then get a connected B-rep and don't have to
    sew ~10^5 loose faces back together (OpenCascade took minutes on
    POLY_LOOP faces; seconds on this).

    With ``merge`` the coplanar triangles of flat regions become one
    polygon face each (_coplanar_faces, #202); the rest stay triangles."""
    import numpy as np
    pids = {}                          # mesh vertex -> CARTESIAN_POINT id
    vids = {}                          # mesh vertex -> VERTEX_POINT id
    edges = {}                         # (lo, hi) -> EDGE_CURVE id, oriented lo -> hi

    def point(i):
        p = pids.get(i)
        if p is None:
            x, y, z = verts[i]
            p = pids[i] = sf.e("CARTESIAN_POINT", f"'',({_f(x)},{_f(y)},{_f(z)})")
        return p

    def vertex(i):
        v = vids.get(i)
        if v is None:
            v = vids[i] = sf.vertex(point(i))
        return v

    def edge(i, j):
        key = (i, j) if i < j else (j, i)
        e = edges.get(key)
        if e is None:
            lo, hi = key
            d = verts[hi] - verts[lo]
            ln = float(np.linalg.norm(d))
            u = d / ln
            line = sf.line(point(lo), sf.vec(sf.e("DIRECTION", f"'',({_f(u[0])},{_f(u[1])},{_f(u[2])})"), ln))
            e = edges[key] = sf.edge_curve(vertex(lo), vertex(hi), line)
        return sf.oriented_edge(e, i < j)

    def direction(v):
        return sf.e("DIRECTION", f"'',({_f(v[0])},{_f(v[1])},{_f(v[2])})")

    tris = np.asarray(tris, dtype=np.int64)
    if flip:
        tris = tris[:, [0, 2, 1]]
    faces = []
    if merge:
        polys, singles = _coplanar_faces(verts, tris)
        for n, c, loops in polys:
            bounds = []
            for k, loop in enumerate(loops):
                el = sf.edge_loop([edge(loop[i], loop[(i + 1) % len(loop)]) for i in range(len(loop))])
                bounds.append(sf.face_outer_bound(el) if k == 0 else sf.e("FACE_BOUND", f"'',#{el},.T."))
            u = np.cross(n, (1.0, 0.0, 0.0) if abs(n[0]) < 0.9 else (0.0, 1.0, 0.0))
            u /= np.linalg.norm(u)
            origin = sf.e("CARTESIAN_POINT", f"'',({_f(c[0])},{_f(c[1])},{_f(c[2])})")
            faces.append(sf.advanced_face(bounds, sf.plane(sf.axis2(origin, direction(n), direction(u))), True))
        tris = tris[singles]
    for t in tris:
        a, b, c = int(t[0]), int(t[1]), int(t[2])
        pa, pb, pc = verts[a], verts[b], verts[c]
        n = np.cross(pb - pa, pc - pa)
        ln = float(np.linalg.norm(n))
        if ln < 1e-12:
            continue                      # degenerate sliver
        n = n / ln
        u = (pb - pa) / float(np.linalg.norm(pb - pa))
        loop = sf.edge_loop([edge(a, b), edge(b, c), edge(c, a)])
        nd = sf.e("DIRECTION", f"'',({_f(n[0])},{_f(n[1])},{_f(n[2])})")
        ud = sf.e("DIRECTION", f"'',({_f(u[0])},{_f(u[1])},{_f(u[2])})")
        pl = sf.plane(sf.axis2(point(a), nd, ud))
        faces.append(sf.advanced_face([sf.face_outer_bound(loop)], pl, True))
    return sf.closed_shell(faces)


def _mesh_items(sf: _StepFile, mesh, merge_coplanar: bool = True):
    """The B-rep items for a closed triangle mesh: one solid per body,
    cavities as voids. Returns (items, outer bodies, voids written,
    triangles), or None when the mesh has no closed bodies."""
    import numpy as np

    bodies = [b for b in mesh.split(only_watertight=False) if len(b.faces)]
    closed = [b for b in bodies if b.is_watertight]
    if len(closed) < len(bodies):
        log.warning(f"[StepWriter] {len(bodies) - len(closed)} open mesh body(ies) left out "
              f"(not watertight).")
    if not closed:
        return None

    # Marching cubes gives normals pointing out of the material, so a
    # cavity's surface has negative signed volume.
    outers = [b for b in closed if b.volume > 0]
    voids = [b for b in closed if b.volume <= 0]
    owner = {}
    for vi, v in enumerate(voids):
        probe = v.vertices[:1]
        hits = [oi for oi, o in enumerate(outers) if o.contains(probe)[0]]
        # innermost enclosing body: the smallest one that contains it
        owner[vi] = min(hits, key=lambda oi: outers[oi].volume) if hits else None

    items = []
    for oi, o in enumerate(outers):
        verts = np.asarray(o.vertices, dtype=np.float64)
        shell = _faceted_shell(sf, verts, o.faces, flip=False, merge=merge_coplanar)
        mine = [vi for vi, owner_i in owner.items() if owner_i == oi]
        if not mine:
            items.append(sf.manifold_solid(shell))
            continue
        void_refs = []
        for vi in mine:
            v = voids[vi]
            # A void's CLOSED_SHELL is written facing out of the cavity
            # (flipped from the mesh), then referenced reversed.
            vs = _faceted_shell(sf, np.asarray(v.vertices, dtype=np.float64), v.faces, flip=True,
                                 merge=merge_coplanar)
            void_refs.append(sf.e("ORIENTED_CLOSED_SHELL", f"'',*,#{vs},.F."))
        items.append(sf.e("BREP_WITH_VOIDS", f"'solid',#{shell},{_list_refs(void_refs)}"))
    orphans = [vi for vi, oi in owner.items() if oi is None]
    if orphans:
        log.warning(f"[StepWriter] {len(orphans)} cavity surface(s) with no body around them left out.")
    n_tri = int(sum(len(b.faces) for b in closed))
    return items, len(outers), len(voids) - len(orphans), n_tri


def write_mesh_step(mesh, path: str, name: str = "FluidForm Scene", merge_coplanar: bool = True) -> bool:
    """Write a closed triangle mesh (trimesh.Trimesh, outward normals) as a
    tessellated STEP file: one B-rep solid per body, every triangle a planar
    face, inner surfaces (cavities, e.g. after Scene.shell) as voids of the
    body around them.

    The file is exact to the mesh and uses only the entities the analytic
    writer does (MANIFOLD_SOLID_BREP / BREP_WITH_VOIDS of ADVANCED_FACEs),
    so CAD tools import it as ordinary solids. Returns False when the mesh
    has no closed bodies.

    ``merge_coplanar`` (default) writes each flat region's coplanar
    triangles as one polygon face (#202): a shelled cube's 262k triangles
    become a few thousand faces, mostly the rounded edges. False writes
    one face per triangle.
    """
    sf, rep_ctx, app_ctx = _begin()
    made = _mesh_items(sf, mesh, merge_coplanar)
    if made is None:
        return False
    items, n_out, n_void, n_tri = made
    _finish(sf, path, name, "ADVANCED_BREP_SHAPE_REPRESENTATION", items, rep_ctx, app_ctx)
    log.info(f"[StepWriter] Wrote {n_out} tessellated solid(s), {n_void} "
          f"void(s), {n_tri:,} triangles → {path}")
    return True


def write_mixed_step(objects: list, mesh, path: str, name: str = "FluidForm Scene",
                     merge_coplanar: bool = True) -> bool:
    """Write exact solids for ``objects`` (writable primitives: see
    `step_unsupported_reason`) and tessellated solids for ``mesh`` (the rest
    of the part, e.g. its lattice, or None) in one STEP file (#309).

    A lattice part's envelope (a box, a cylinder, a tube) then opens in CAD
    as editable faces, with the lattice beside it as a faceted body. The
    solids are separate bodies: where the lattice meets the envelope they
    overlap, and a CAD user unions them if one body is wanted. Returns
    False when nothing was written.
    """
    sf, rep_ctx, app_ctx = _begin()
    items = _primitive_items(sf, objects)
    n_tri = 0
    if mesh is not None:
        made = _mesh_items(sf, mesh, merge_coplanar)
        if made is not None:
            items += made[0]
            n_tri = made[3]
    if not items:
        return False
    _finish(sf, path, name, "ADVANCED_BREP_SHAPE_REPRESENTATION", items, rep_ctx, app_ctx)
    log.info(f"[StepWriter] Wrote {len(objects)} exact solid(s) and {len(items) - len(objects)} "
             f"tessellated solid(s) ({n_tri:,} triangles) → {path}")
    return True


def _repr_safe(s: str) -> str:
    """Escape single quotes for STEP string literals."""
    return s.replace("'", "''")
