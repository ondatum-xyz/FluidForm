import numpy as np

from .geometry_object import GeometryObject, Material
from .vec import Vec, as_vec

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
        super().__init__(**kwargs)
        self.bakeable = False  # visual guides, not baked geometry

class RefPlane(References):
    """
    A reference plane defined by a center point and a normal vector.
    Rendered as a thin infinite sheet.
    """
    def __init__(self, center=(0.0, 0.0, 0.0), normal=(0.0, 1.0, 0.0), thickness=0.01, clip_center=None, clip_size=None, **kwargs):
        super().__init__(**kwargs)
        self.center = center
        self.normal = as_vec(normal, 3).normalized()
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

class RefLine(References):
    """
    A reference line segment defined by start and end points.
    """
    def __init__(self, start=(0.0, 0.0, 0.0), end=(0.0, 1.0, 0.0), thickness=0.02, **kwargs):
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

class Gizmo(References):
    """
    A coordinate frame gizmo with X, Y, Z axes.
    """
    def __init__(self, center=(0.0, 0.0, 0.0), size=1.0, thickness=0.02, **kwargs):
        super().__init__(**kwargs)
        self.center = center
        self.size = size
        self.thickness = thickness
        
        # Axis Materials: Red (X), Green (Y), Blue (Z)
        self.mat_x = Material(color=(0.8, 0.1, 0.1), alpha=1.0, metallic=0.0, roughness=0.5, ior=1.5, diffusivity=1.0, emissivity=0.0, radiance=(0.0, 0.0, 0.0))
        self.mat_y = Material(color=(0.1, 0.8, 0.1), alpha=1.0, metallic=0.0, roughness=0.5, ior=1.5, diffusivity=1.0, emissivity=0.0, radiance=(0.0, 0.0, 0.0))
        self.mat_z = Material(color=(0.1, 0.1, 0.9), alpha=1.0, metallic=0.0, roughness=0.5, ior=1.5, diffusivity=1.0, emissivity=0.0, radiance=(0.0, 0.0, 0.0))
        self.mat_origin = Material(color=(0.9, 0.9, 0.9), alpha=1.0, metallic=0.0, roughness=0.5, ior=1.5, diffusivity=1.0, emissivity=0.0, radiance=(0.0, 0.0, 0.0))

        # Scene-box bound: Gizmo HAS a `center` attribute, so
        # Scene._object_world_aabb's grid-backed branch reads bounds_min/max
        # as LOCAL (re-offset by center + circumscribed-sphere expansion).
        # -2.5*thickness..size+10*thickness per axis conservatively covers
        # the origin sphere (radius 2*thickness) and each arrow tip. The
        # 10*thickness/2.5*thickness constants MUST match arrow_h/arrow_r
        # in the IR's GizmoAxes (ir/nodes.py) -- keep them in sync.
        t = float(thickness)
        s = float(size)
        lo = -2.5 * t
        hi = s + 10.0 * t
        self.bounds_min = (lo, lo, lo)
        self.bounds_max = (hi, hi, hi)

    def get_material(self, p):
        """The axis colours (red X, green Y, blue Z, grey origin): at each point
        ``p`` (N, 3), the material of the nearest part."""
        from .ir.numpy_eval import _gizmo_arrow
        p = np.asarray(p, np.float64).reshape(-1, 3) - np.asarray(self.center, np.float64)
        t, s = float(self.thickness), float(self.size)
        # Arrow params -- kept in sync with bounds_min/bounds_max in __init__.
        parts = []
        for k in range(3):
            along = np.zeros_like(p)
            along[:, k] = np.clip(p[:, k], 0.0, s)
            line = np.linalg.norm(p - along, axis=1) - t
            parts.append(np.minimum(line, _gizmo_arrow(p, k, s, 10.0 * t, 2.5 * t)))
        parts.append(np.linalg.norm(p, axis=1) - 2.0 * t)
        pick = np.argmin(np.stack(parts, axis=1), axis=1)   # ties go to the earlier part
        mats = (self.mat_x, self.mat_y, self.mat_z, self.mat_origin)
        out = self.mat_origin.copy()
        for f in ("color", "radiance"):
            setattr(out, f, np.stack([np.asarray(getattr(m, f), np.float64) for m in mats])[pick])
        for f in ("alpha", "metallic", "roughness", "ior", "diffusivity", "emissivity", "coat", "coat_roughness"):
            setattr(out, f, np.array([float(getattr(m, f)) for m in mats])[pick])
        return out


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
    center : (x, y, z)
        World position of the image centre.
    width : float
        World width of the image; height follows the image's aspect ratio
        unless `height` is given.
    normal : (x, y, z)
        Direction the image faces (default +Z). The image reads correctly
        when viewed from the side the normal points to; from behind it is
        mirrored.
    up : (x, y, z)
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
    def __init__(self, path, center=(0.0, 0.0, 0.0), width=40.0, height=None,
                 normal=(0.0, 0.0, 1.0), up=(0.0, 1.0, 0.0),
                 thickness=0.05, opacity=1.0, **kwargs):
        super().__init__(**kwargs)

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
        self.basis_n = Vec(n)
        self.basis_u = Vec(u)
        self.basis_r = Vec(r)

        self.texture_image = img        # (H, W, 4) float32 RGBA, linear (the WGSL renderer's paint)

        # Scene-box bound: RefImage HAS a `center`, so bounds are LOCAL and get
        # re-offset by center + circumscribed-sphere expansion. A sphere-
        # radius cube is a conservative bound for any orientation.
        rad = 0.5 * float(np.sqrt(self.width ** 2 + self.height ** 2)) + self.thickness
        self.bounds_min = (-rad, -rad, -rad)
        self.bounds_max = (rad, rad, rad)

    @property
    def texture(self):
        """The image pixels, (H, W, 4) float32 RGBA (linear)."""
        return self.texture_image

    def _local(self, p):
        q = np.asarray(p, np.float64).reshape(-1, 3) - np.asarray(self.center, np.float64)
        return np.stack([q @ np.asarray(self.basis_r), q @ np.asarray(self.basis_u),
                         q @ np.asarray(self.basis_n)], axis=1)

    def get_material(self, p):
        """The image's colour (bilinear) and alpha at each point ``p`` (N, 3),
        projected along the normal onto the picture."""
        q = self._local(p)
        tex = self.texture_image
        # Image row 0 is the top edge.
        u = np.clip(q[:, 0] / self.width + 0.5, 0.0, 1.0)
        v = np.clip(0.5 - q[:, 1] / self.height, 0.0, 1.0)
        xf, yf = u * (self.tex_w - 1), v * (self.tex_h - 1)
        x0 = np.maximum(np.minimum(np.floor(xf).astype(np.int64), self.tex_w - 2), 0)
        y0 = np.maximum(np.minimum(np.floor(yf).astype(np.int64), self.tex_h - 2), 0)
        x1, y1 = np.minimum(x0 + 1, self.tex_w - 1), np.minimum(y0 + 1, self.tex_h - 1)
        fx, fy = (xf - x0)[:, None], (yf - y0)[:, None]
        c = ((tex[y0, x0] * (1 - fx) + tex[y0, x1] * fx) * (1 - fy)
             + (tex[y1, x0] * (1 - fx) + tex[y1, x1] * fx) * fy)
        return Material(color=c[:, :3], alpha=c[:, 3] * self.opacity, metallic=0.0, roughness=1.0,
                        ior=1.5, diffusivity=1.0, emissivity=0.0, radiance=(0.0, 0.0, 0.0))
