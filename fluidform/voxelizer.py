"""
FluidForm Scene Voxelizer
=========================
Converts the composite SDF scene into a solid-fill voxel grid with per-voxel
colours, then provides numpy export and an interactive 3-D visualisation.

Usage
-----
    from fluidform.voxelizer import SceneVoxeliser

    vox = SceneVoxeliser(scene, resolution=128)
    result = vox.voxelise()                           # voxelisation (the IR)
    vox.show()                                        # a 3-D preview image
    vox.to_csv("output.csv")                          # x,y,z,r,g,b export
    vox.to_slice_png("slices/", axis='z')             # layer-by-layer PNGs
"""

import logging

import numpy as np
from . import scene_sampling
from ._deprecation import renamed_method, warn_renamed

log = logging.getLogger("fluidform")


_DEFAULT_COLOR = (0.7, 0.7, 0.7)   # GeometryObject's default colour


class SceneVoxeliser:
    """Voxelise a FluidForm Scene into a solid-fill grid with material colours.

    Parameters
    ----------
    scene : fluidform.scene_renderer.Scene
        An initialised Scene with objects already added.
    resolution : int
        Number of voxels along each axis (default 128).
    padding : float
        Fractional padding added around the scene AABB (default 0.05 = 5 %).
    """

    def __init__(self, scene, resolution: int = 128, padding: float = 0.05):
        self.scene = scene
        self.resolution = resolution
        self.padding = padding

        # Numpy results populated by voxelise()
        self.solid = None       # (N,N,N) bool
        self.obj_ids = None     # (N,N,N) int32
        self.colors = None      # (N,N,N,3) float32 RGB [0-1]
        self.gmin = None        # vec3 world-space origin
        self.cell = None        # vec3 cell size
        self.gmax = None        # vec3 world-space far corner

    # ------------------------------------------------------------------
    # Core
    # ------------------------------------------------------------------

    def _compute_bounds(self):
        """Determine world-space AABB from build volume or the scene box (the
        baked grid's box with grid edits pending: an edit can move the
        surface past the objects' boxes)."""
        scene = self.scene
        mn = np.array([-10.0, -10.0, -10.0])
        mx = np.array([10.0, 10.0, 10.0])

        if scene.has_grid_edits and scene.build_volume is None:
            mn, mx = scene.grid_bounds()
        elif scene.build_volume is not None:
            c = np.array(scene.build_volume.center_val)
            b = np.array(scene.build_volume.bounds_val)
            mn = c - b
            mx = c + b
        else:
            scene._update_bounds()
            if scene.scene_aabb is not None:
                mn, mx = (np.array(v, np.float64) for v in scene.scene_aabb)

        # Apply padding
        pad = (mx - mn) * self.padding
        mn -= pad
        mx += pad
        return mn, mx

    def voxelise(self):
        """Run the voxelisation and colour lookup.

        Returns
        -------
        dict with keys: solid, obj_ids, colors, gmin, gmax, cell, resolution
        """
        scene = self.scene
        N = self.resolution

        # Resync the objects first. With grid edits
        # pending, don't sync: that marks the grid for a rebake from the
        # objects, which would discard the edits (issue #99). The voxels
        # come from the edited grid instead.
        from_grid = scene.has_grid_edits
        if from_grid:
            log.info(f"[Voxelizer] Voxelising the edited SDF grid "
                  f"({', '.join(dict.fromkeys(scene._grid_edits))})")
        else:
            scene.sync_objects_to_gpu()

        mn, mx = self._compute_bounds()
        cell = (mx - mn) / N
        self.gmin = mn
        self.gmax = mx
        self.cell = cell

        import time
        t0 = time.time()

        # Through the IR: each solid voxel's owner is the object with the
        # lowest value there, its colour that object's material colour.
        d, ids = scene_sampling.sample_grid(
            scene, mn + 0.5 * cell, cell, (N, N, N), with_ids=True, rendered=from_grid)
        solid = d < 0.0
        ids = np.where(solid, ids, -1).astype(np.int32)
        palette = np.array([[float(c) for c in o.material.color] for o in scene.objects],
                           np.float32).reshape(-1, 3)
        colors = np.zeros((N, N, N, 3), np.float32)
        # A solid voxel with no owning object (grid edits beside no enabled
        # object) gets the default material grey, not a wrapped palette index.
        known = solid & (ids >= 0) & (ids < len(palette))
        colors[known] = palette[ids[known]]
        colors[solid & ~known] = _DEFAULT_COLOR
        log.info(f"[Voxelizer] Voxelised scene at {N}³ in {time.time() - t0:.2f}s")
        return self._finish(solid, ids, colors, N)

    voxelize = renamed_method("voxelize", "voxelise")

    def _finish(self, solid, obj_ids, colors, N):
        self.solid, self.obj_ids, self.colors = solid, obj_ids, colors

        n_solid = int(self.solid.sum())
        pct = 100.0 * n_solid / self.solid.size
        log.info(f"[Voxelizer] {n_solid:,} solid voxels ({pct:.1f}%)")

        return {
            "solid":      self.solid,
            "obj_ids":    self.obj_ids,
            "colors":     self.colors,
            "gmin":       self.gmin,
            "gmax":       self.gmax,
            "cell":       self.cell,
            "resolution": N,
        }

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------

    def to_numpy_rgba(self) -> np.ndarray:
        """Return (N,N,N,4) uint8 array (RGBA, A=255 for solid, 0 for empty)."""
        if self.solid is None:
            raise RuntimeError("Call voxelise() first")
        N = self.resolution
        rgba = np.zeros((N, N, N, 4), dtype=np.uint8)
        rgba[..., :3] = (np.clip(self.colors, 0.0, 1.0) * 255).astype(np.uint8)
        rgba[..., 3]  = (self.solid * 255).astype(np.uint8)
        return rgba

    def to_slice_png(self, output_dir: str, axis: str = 'z',
                     resolution: int = None, colormap: str = 'material') -> list:
        """Export cross-section PNG images for each layer along an axis.

        Generates one PNG per slice (layer), suitable for layer-by-layer review
        or slicing software that accepts image stacks.

        Parameters
        ----------
        output_dir : str   — directory to write images into (created if absent).
        axis       : str   — slice axis: ``'x'``, ``'y'``, or ``'z'`` (default).
        resolution : int   — 2-D image resolution in pixels; defaults to the
                             voxelizer's grid ``resolution``.
        colormap   : str   — ``'material'`` (per-object RGB) or
                             ``'solid'`` (white=solid, black=void).

        Returns
        -------
        list[str] — sorted list of written PNG file paths.
        """
        try:
            from PIL import Image
        except ImportError:
            raise ImportError(
                "Pillow is required for PNG export: pip install Pillow"
            )
        import os

        if self.solid is None:
            raise RuntimeError("Call voxelise() first")

        os.makedirs(output_dir, exist_ok=True)
        N = self.resolution
        res = resolution or N

        axis_map = {'x': 0, 'y': 1, 'z': 2}
        if axis not in axis_map:
            raise ValueError(f"axis must be 'x', 'y' or 'z', got '{axis}'")
        ax = axis_map[axis]
        n_slices = self.solid.shape[ax]

        written = []
        for layer_idx in range(n_slices):
            # Extract 2-D slice
            sl = [slice(None)] * 3
            sl[ax] = layer_idx
            sl_tuple = tuple(sl)

            solid_layer = self.solid[sl_tuple]   # (N, N) bool
            color_layer = self.colors[sl_tuple]  # (N, N, 3) float32

            # Build RGBA image
            if colormap == 'material':
                rgb = (np.clip(color_layer, 0.0, 1.0) * 255).astype(np.uint8)
                alpha = (solid_layer * 255).astype(np.uint8)
                img_arr = np.dstack([rgb, alpha])           # (N, N, 4)
            else:  # 'solid'
                grey = (solid_layer * 255).astype(np.uint8)
                img_arr = np.dstack([grey, grey, grey])      # (N, N, 3)

            # Resize if requested
            pil_img = Image.fromarray(img_arr)
            if res != N:
                pil_img = pil_img.resize((res, res), Image.NEAREST)

            # Flip Y so slice 0 is at the bottom of the image
            pil_img = pil_img.transpose(Image.FLIP_TOP_BOTTOM)

            path = os.path.join(output_dir, f"slice_{axis}{layer_idx:04d}.png")
            pil_img.save(path)
            written.append(path)

        log.info(f"[Voxelizer] Wrote {len(written)} slice PNGs to '{output_dir}/'")
        return written

    def to_csv(self, path: str):
        """Write solid voxels as ``x,y,z,r,g,b`` CSV (world-space centres)."""
        if self.solid is None:
            raise RuntimeError("Call voxelise() first")
        idxs = np.argwhere(self.solid)  # (M, 3)
        centres = self.gmin + (idxs + 0.5) * self.cell
        cols = self.colors[self.solid]   # (M, 3)
        data = np.hstack([centres, cols])
        np.savetxt(path, data, delimiter=",",
                   header="x,y,z,r,g,b", comments="", fmt="%.6f")
        log.info(f"[Voxelizer] Wrote {len(idxs):,} voxels to {path}")

    # ------------------------------------------------------------------
    # Visualisation
    # ------------------------------------------------------------------

    def show(self, angle: float = 35.0, elevation: float = 25.0, size: int = 800, open_viewer: bool = True):
        """A preview of the solid voxels: a perspective point render, ``angle``
        degrees about Y and ``elevation`` degrees down, nearer voxels drawn over
        farther ones, on a ``size`` px square. Opens it in the system image
        viewer (``open_viewer``) and returns it as a ``PIL.Image``; None when
        no voxel is solid."""
        if self.solid is None:
            raise RuntimeError("Call voxelise() first")
        img = self.render_preview(angle, elevation, size)
        if img is None:
            log.warning("[Voxelizer] No solid voxels to display.")
        elif open_viewer:
            img.show(title="FluidForm voxels")
        return img

    def render_preview(self, angle: float = 35.0, elevation: float = 25.0, size: int = 800):
        """The image :meth:`show` opens (a ``PIL.Image``), or None with no solid voxel."""
        from PIL import Image
        from scipy import ndimage
        # Only the shell can be seen: solid voxels with an empty face neighbour.
        shell = self.solid & ~ndimage.binary_erosion(self.solid, border_value=0)
        idxs = np.argwhere(shell)
        if len(idxs) == 0:
            return None
        N = self.resolution
        p = (idxs.astype(np.float64) - (N - 1) / 2.0) / (N / 2.0)        # [-1, 1]
        cols = self.colors[shell]
        a, e = np.radians(angle), np.radians(elevation)
        x = p[:, 0] * np.cos(a) + p[:, 2] * np.sin(a)
        z = -p[:, 0] * np.sin(a) + p[:, 2] * np.cos(a)
        y = p[:, 1] * np.cos(e) - z * np.sin(e)
        z = p[:, 1] * np.sin(e) + z * np.cos(e)
        d = 3.0 - z                                                       # depth from the eye
        scale = 0.42 * size * 2.6
        px = np.round(x / d * scale + size / 2).astype(np.int64)
        py = np.round(size / 2 - y / d * scale).astype(np.int64)
        # Simple depth cue: farther voxels a little darker.
        shade = np.clip(1.15 - 0.25 * (d - 2.0), 0.55, 1.0)[:, None]
        rgb = (np.clip(cols * shade, 0.0, 1.0) * 255).astype(np.uint8)
        img = np.empty((size, size, 3), np.uint8)
        img[...] = (31, 31, 36)
        r = max(1, int(round(size / (N * 1.6))))                         # splat radius, px
        order = np.argsort(-d, kind="stable")                             # far first, near overwrite
        px, py, rgb = px[order], py[order], rgb[order]
        for dx in range(-r + 1, r):
            for dy in range(-r + 1, r):
                qx, qy = px + dx, py + dy
                ok = (qx >= 0) & (qx < size) & (qy >= 0) & (qy < size)
                img[qy[ok], qx[ok]] = rgb[ok]
        return Image.fromarray(img)


def __getattr__(name):
    if name == "SceneVoxelizer":       # the old spelling, until 1.0
        warn_renamed("SceneVoxelizer", "SceneVoxeliser")
        return SceneVoxeliser
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
