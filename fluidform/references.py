import taichi as ti

from .geometry_object import GeometryObject, Material
from ._runtime import ensure_init

@ti.data_oriented
class References(GeometryObject):
    """
    Base class for reference geometries used in CAD-like workflows.
    These objects are typically used for visual guides and spatial reference.
    """
    # SceneRenderer's `_is_grid_backed` duck-typed escape hatch (issue #85,
    # same fix as PointCloud.py:13): every References subclass defines its
    # `SDF` at class level (not per-instance), so `_is_grid_backed` couldn't
    # detect it and `sync_objects_to_gpu` left type_id at its pre-filled -1 --
    # dispatched nowhere, so RefPlane/RefLine/Gizmo never rendered (issue #89)
    # regardless of scene or camera state. This opts them into the same
    # type_id=33 direct-SDF dispatch grid-backed objects use.
    direct_sdf = True

    def __init__(self, **kwargs):
        ensure_init()
        super().__init__(**kwargs)
        self.bakeable = False  # visual guides, not baked geometry

@ti.data_oriented
class RefPlane(References):
    """
    A reference plane defined by a center point and a normal vector.
    Rendered as a thin infinite sheet.
    """
    def __init__(self, center=ti.Vector([0.0, 0.0, 0.0]), normal=ti.Vector([0.0, 1.0, 0.0]), thickness=0.01, clip_center=None, clip_size=None, **kwargs):
        super().__init__(**kwargs)
        self.center = center
        self.normal = normal.normalized()
        self.thickness = thickness
        self.clip_center = clip_center
        self.clip_size = clip_size
        self.has_clip = clip_size is not None
        self.has_clip_center = clip_center is not None

        # Scene-box bound (Scene._object_world_aabb, grid-backed branch): RefPlane
        # HAS a `center` attribute, so bounds_min/bounds_max here are read as
        # LOCAL (re-offset by center + circumscribed-sphere expansion), not
        # world space. Only set them when clipped -- an unclipped plane is a
        # genuinely infinite slab, and the sentinel/build-volume fallback
        # (used when no bounds attrs are present at all) is the correct,
        # honest answer for that case, not something to fake a box for.
        if self.has_clip:
            c = self.center
            if self.has_clip_center:
                c = self.clip_center
            cc = [float(c[0]), float(c[1]), float(c[2])]
            ctr = [float(self.center[0]), float(self.center[1]), float(self.center[2])]
            half = [float(self.clip_size[0]) * 0.5, float(self.clip_size[1]) * 0.5, float(self.clip_size[2]) * 0.5]
            local_center = [cc[i] - ctr[i] for i in range(3)]
            self.bounds_min = (local_center[0] - half[0], local_center[1] - half[1], local_center[2] - half[2])
            self.bounds_max = (local_center[0] + half[0], local_center[1] + half[1], local_center[2] + half[2])

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        d_plane = ti.abs((p - self.center).dot(self.normal)) - self.thickness
        
        if ti.static(self.has_clip):
            c = self.center
            if ti.static(self.has_clip_center):
                c = self.clip_center
            d_box = self.sd_box(p - c, self.clip_size * 0.5)
            d_plane = ti.max(d_plane, d_box)
            
        return d_plane

    @ti.func
    def cut(self, p: ti.math.vec3, d_obj: ti.f32, invert: int = 0) -> ti.f32:
        h = (p - self.center).dot(self.normal)
        if invert: h = -h
        return ti.max(d_obj, h)

    @ti.func
    def sd_box(self, p, b):
        d = ti.abs(p) - b
        return ti.Vector([ti.max(d.x, 0), ti.max(d.y, 0), ti.max(d.z, 0)]).norm() + \
               ti.min(ti.max(d.x, ti.max(d.y, d.z)), 0.0)

@ti.data_oriented
class RefLine(References):
    """
    A reference line segment defined by start and end points.
    """
    def __init__(self, start=ti.Vector([0.0, 0.0, 0.0]), end=ti.Vector([0.0, 1.0, 0.0]), thickness=0.02, **kwargs):
        super().__init__(**kwargs)
        self.start = start
        self.end = end
        self.thickness = thickness

        # Scene-box bound: RefLine has NO `center` attribute, so
        # Scene._object_world_aabb's grid-backed branch reads bounds_min/max
        # directly as WORLD space (not re-offset) -- this is the exact
        # capsule AABB, not a local-frame box.
        sx, sy, sz = float(start[0]), float(start[1]), float(start[2])
        ex, ey, ez = float(end[0]), float(end[1]), float(end[2])
        t = float(thickness)
        self.bounds_min = (min(sx, ex) - t, min(sy, ey) - t, min(sz, ez) - t)
        self.bounds_max = (max(sx, ex) + t, max(sy, ey) + t, max(sz, ez) + t)

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        pa = p - self.start
        ba = self.end - self.start
        h = ti.math.clamp(pa.dot(ba) / (ba.dot(ba) + 1e-6), 0.0, 1.0)
        return (pa - ba * h).norm() - self.thickness

@ti.data_oriented
class Gizmo(References):
    """
    A coordinate frame gizmo with X, Y, Z axes.
    """
    def __init__(self, center=ti.Vector([0.0, 0.0, 0.0]), size=1.0, thickness=0.02, **kwargs):
        super().__init__(**kwargs)
        self.center = center
        self.size = size
        self.thickness = thickness
        
        # Axis Materials: Red (X), Green (Y), Blue (Z)
        self.mat_x = Material(color=ti.Vector([0.8, 0.1, 0.1]), alpha=1.0, metallic=0.0, roughness=0.5, ior=1.5, diffusivity=1.0, emissivity=0.0, radiance=ti.Vector([0.0, 0.0, 0.0]))
        self.mat_y = Material(color=ti.Vector([0.1, 0.8, 0.1]), alpha=1.0, metallic=0.0, roughness=0.5, ior=1.5, diffusivity=1.0, emissivity=0.0, radiance=ti.Vector([0.0, 0.0, 0.0]))
        self.mat_z = Material(color=ti.Vector([0.1, 0.1, 0.9]), alpha=1.0, metallic=0.0, roughness=0.5, ior=1.5, diffusivity=1.0, emissivity=0.0, radiance=ti.Vector([0.0, 0.0, 0.0]))
        self.mat_origin = Material(color=ti.Vector([0.9, 0.9, 0.9]), alpha=1.0, metallic=0.0, roughness=0.5, ior=1.5, diffusivity=1.0, emissivity=0.0, radiance=ti.Vector([0.0, 0.0, 0.0]))

        # Scene-box bound: Gizmo HAS a `center` attribute, so
        # Scene._object_world_aabb's grid-backed branch reads bounds_min/max
        # as LOCAL (re-offset by center + circumscribed-sphere expansion).
        # -2.5*thickness..size+10*thickness per axis conservatively covers
        # the origin sphere (radius 2*thickness) and each arrow tip. The
        # 10*thickness/2.5*thickness constants MUST match arrow_h/arrow_r
        # derived inside SDF_with_material below -- keep them in sync.
        t = float(thickness)
        s = float(size)
        lo = -2.5 * t
        hi = s + 10.0 * t
        self.bounds_min = (lo, lo, lo)
        self.bounds_max = (hi, hi, hi)

    @ti.func
    def sd_arrow(self, p, axis, base, h, r):
        # Transform to local frame: Cone base at (0,0,0), pointing +Y
        q_pos = ti.Vector([0.0, 0.0, 0.0])
        if axis == 0: # X
            q_pos = ti.Vector([p.y, p.x - base, p.z])
        elif axis == 1: # Y
            q_pos = ti.Vector([p.x, p.y - base, p.z])
        else: # Z
            q_pos = ti.Vector([p.x, p.z - base, p.y])
            
        # 2D Profile: x=radial, y=axial
        q = ti.Vector([ti.Vector([q_pos.x, q_pos.z]).norm(), q_pos.y])
        
        # Distance to segment (r,0)-(0,h)
        k = ti.Vector([-r, h])
        w = ti.Vector([q.x - r, q.y])
        
        t = ti.math.clamp(w.dot(k) / k.norm_sqr(), 0.0, 1.0)
        closest = ti.Vector([r, 0.0]) + k * t
        d = (ti.Vector([q.x, q.y]) - closest).norm()
        
        # Cap at base (y < 0)
        if q.y < 0.0:
            if q.x < r:
                d = -q.y
            else:
                d = ti.Vector([q.x - r, q.y]).norm()
        return d

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        d, _ = self.SDF_with_material(p)
        return d

    @ti.func
    def get_material(self, p: ti.math.vec3) -> Material:
        _, mat = self.SDF_with_material(p)
        return mat

    @ti.func
    def SDF_with_material(self, p: ti.math.vec3):
        p_rel = p - self.center
        
        # Origin Sphere
        d_origin = p_rel.norm() - self.thickness * 2.0
        
        # Arrow Params -- kept in sync with bounds_min/bounds_max in __init__.
        arrow_h = self.thickness * 10.0
        arrow_r = self.thickness * 2.5
        
        # X Axis
        px = p_rel - ti.Vector([ti.math.clamp(p_rel.x, 0.0, self.size), 0.0, 0.0])
        dx_line = px.norm() - self.thickness
        dx_arrow = self.sd_arrow(p_rel, 0, self.size, arrow_h, arrow_r)
        dx = ti.min(dx_line, dx_arrow)
        
        # Y Axis
        py = p_rel - ti.Vector([0.0, ti.math.clamp(p_rel.y, 0.0, self.size), 0.0])
        dy_line = py.norm() - self.thickness
        dy_arrow = self.sd_arrow(p_rel, 1, self.size, arrow_h, arrow_r)
        dy = ti.min(dy_line, dy_arrow)
        
        # Z Axis
        pz = p_rel - ti.Vector([0.0, 0.0, ti.math.clamp(p_rel.z, 0.0, self.size)])
        dz_line = pz.norm() - self.thickness
        dz_arrow = self.sd_arrow(p_rel, 2, self.size, arrow_h, arrow_r)
        dz = ti.min(dz_line, dz_arrow)
        
        res_d = dx
        res_m = self.mat_x
        
        if dy < res_d:
            res_d = dy
            res_m = self.mat_y
            
        if dz < res_d:
            res_d = dz
            res_m = self.mat_z
            
        if d_origin < res_d:
            res_d = d_origin
            res_m = self.mat_origin
            
        return res_d, res_m

def _srgb_to_linear(c):
    """sRGB-encoded values in [0, 1] -> linear light (the standard sRGB curve)."""
    import numpy as np
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _load_rgba(path):
    """Read an image file as a float32 (H, W, 4) RGBA array in [0, 1].

    RGB is decoded from sRGB to linear, because the texture is used as an
    albedo and the renderer lights, tonemaps and gamma-encodes it like any
    other material colour (without the decode, black renders mid-grey and
    colours wash out). Alpha is stored linearly already and is left as is.
    """
    import os
    import numpy as np
    if not os.path.exists(path):
        raise FileNotFoundError(f"Reference image not found: {path}")
    from PIL import Image
    img = np.asarray(Image.open(path).convert("RGBA"), dtype=np.float32) / 255.0
    img = img.copy()
    img[..., :3] = _srgb_to_linear(img[..., :3])
    return np.ascontiguousarray(img, dtype=np.float32)


@ti.data_oriented
class RefImage(References):
    """
    A reference image fixed in the scene: a thin textured rectangle with a
    world position and orientation, so it stays put as the camera orbits —
    unlike ``Scene.import_reference_image``, which composites a picture onto
    the screen. Use it to pin an engineering drawing, a photo or a material
    swatch next to the geometry it describes (e.g. a side-view drawing
    standing behind the part, or a plan view lying on the build plate).

    Parameters
    ----------
    path : str
        Image file (anything Pillow reads). Its colours are taken as sRGB,
        as ordinary PNG/JPEG images are, and decoded to linear on load.
    center : ti.Vector
        World position of the image centre.
    width : float
        World width of the image; height follows the image's aspect ratio
        unless `height` is given.
    normal : ti.Vector
        Direction the image faces (default +Z). The image reads correctly
        when viewed from the side the normal points to; from behind it is
        mirrored.
    up : ti.Vector
        Which way is "up" in the image (default +Y). Re-orthogonalised
        against `normal`; if it is (anti)parallel to `normal` (e.g. an image
        lying flat facing +Y) pass the direction the image's top edge should
        point to instead, such as -Z.
    thickness : float
        Half-thickness of the slab (a visual detail, default 0.05).
    opacity : float
        1 = opaque; lower values blend with the background (best in Ray
        Trace mode).
    """
    def __init__(self, path, center=ti.Vector([0.0, 0.0, 0.0]), width=40.0, height=None,
                 normal=ti.Vector([0.0, 0.0, 1.0]), up=ti.Vector([0.0, 1.0, 0.0]),
                 thickness=0.05, opacity=1.0, **kwargs):
        ensure_init()
        super().__init__(**kwargs)
        import numpy as np

        img = _load_rgba(path)
        h_px, w_px = img.shape[:2]
        self.center = center
        self.width = float(width)
        self.height = float(height) if height is not None else float(width) * h_px / w_px
        self.thickness = float(thickness)
        self.opacity = float(opacity)
        self.tex_w = w_px
        self.tex_h = h_px

        n = np.array([float(normal[0]), float(normal[1]), float(normal[2])])
        n = n / np.linalg.norm(n)
        u = np.array([float(up[0]), float(up[1]), float(up[2])])
        u = u - n * float(np.dot(u, n))
        if np.linalg.norm(u) < 1e-6:
            raise ValueError("RefImage: `up` must not be parallel to `normal`")
        u = u / np.linalg.norm(u)
        r = np.cross(u, n)  # image "right" as seen from the side the normal faces
        self.basis_n = ti.Vector([float(n[0]), float(n[1]), float(n[2])])
        self.basis_u = ti.Vector([float(u[0]), float(u[1]), float(u[2])])
        self.basis_r = ti.Vector([float(r[0]), float(r[1]), float(r[2])])

        self.texture = ti.Vector.field(4, dtype=ti.f32, shape=(h_px, w_px))
        self.texture.from_numpy(img)
        self.texture_image = img        # the same pixels on the CPU (the WGSL renderer's paint)

        # Scene-box bound: RefImage HAS a `center`, so bounds are LOCAL and get
        # re-offset by center + circumscribed-sphere expansion. A sphere-
        # radius cube is a conservative bound for any orientation.
        rad = 0.5 * float(np.sqrt(self.width ** 2 + self.height ** 2)) + self.thickness
        self.bounds_min = (-rad, -rad, -rad)
        self.bounds_max = (rad, rad, rad)

    @ti.func
    def _local(self, p: ti.math.vec3):
        q = p - self.center
        return ti.Vector([q.dot(self.basis_r), q.dot(self.basis_u), q.dot(self.basis_n)])

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        q = self._local(p)
        b = ti.Vector([self.width * 0.5, self.height * 0.5, self.thickness])
        d = ti.abs(q) - b
        return ti.Vector([ti.max(d.x, 0.0), ti.max(d.y, 0.0), ti.max(d.z, 0.0)]).norm() + \
               ti.min(ti.max(d.x, ti.max(d.y, d.z)), 0.0)

    @ti.func
    def get_material(self, p: ti.math.vec3) -> Material:
        q = self._local(p)
        # Image row 0 is the top edge.
        u = ti.math.clamp(q.x / self.width + 0.5, 0.0, 1.0)
        v = ti.math.clamp(0.5 - q.y / self.height, 0.0, 1.0)
        xf = u * (self.tex_w - 1)
        yf = v * (self.tex_h - 1)
        x0 = ti.min(ti.cast(ti.floor(xf), ti.i32), self.tex_w - 2)
        y0 = ti.min(ti.cast(ti.floor(yf), ti.i32), self.tex_h - 2)
        x0 = ti.max(x0, 0)
        y0 = ti.max(y0, 0)
        fx = xf - x0
        fy = yf - y0
        c00 = self.texture[y0, x0]
        c10 = self.texture[y0, x0 + 1]
        c01 = self.texture[y0 + 1, x0]
        c11 = self.texture[y0 + 1, x0 + 1]
        c = ti.math.mix(ti.math.mix(c00, c10, fx), ti.math.mix(c01, c11, fx), fy)
        return Material(color=ti.Vector([c.x, c.y, c.z]), alpha=c.w * self.opacity,
                        metallic=0.0, roughness=1.0, ior=1.5, diffusivity=1.0,
                        emissivity=0.0, radiance=ti.Vector([0.0, 0.0, 0.0]))
