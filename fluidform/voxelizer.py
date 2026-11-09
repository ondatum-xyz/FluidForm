"""
FluidForm Scene Voxelizer
=========================
Converts the composite SDF scene into a solid-fill voxel grid with per-voxel
colours, then provides numpy export and an interactive 3-D visualisation.

Usage
-----
    from fluidform.voxelizer import SceneVoxelizer

    vox = SceneVoxelizer(scene, resolution=128)
    result = vox.voxelize()                           # GPU voxelisation
    vox.show()                                        # interactive 3-D viewer
    vox.to_csv("output.csv")                          # x,y,z,r,g,b export
    vox.to_slice_png("slices/", axis='z')             # layer-by-layer PNGs
"""

import logging

import taichi as ti
import numpy as np
from . import scene_sampling
from ._runtime import ensure_init

log = logging.getLogger("fluidform")


class SceneVoxelizer:
    """Voxelise a FluidForm Scene into a solid-fill grid with material colours.

    Parameters
    ----------
    scene : fluidform.scene_renderer.Scene
        An initialised Scene with objects already added and BVH built.
    resolution : int
        Number of voxels along each axis (default 128).
    padding : float
        Fractional padding added around the scene AABB (default 0.05 = 5 %).
    """

    def __init__(self, scene, resolution: int = 128, padding: float = 0.05):
        ensure_init()
        self.scene = scene
        self.resolution = resolution
        self.padding = padding

        # Taichi fields allocated lazily in voxelize()
        self._solid = None
        self._obj_id = None
        self._colors_r = None
        self._colors_g = None
        self._colors_b = None

        # Numpy results populated by voxelize()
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
        """Determine world-space AABB from build volume or BVH root (the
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
        elif scene.num_bvh_nodes > 0:
            root = scene.root_idx[None]
            if root >= 0:
                r = scene.bvh_nodes[root]
                mn = np.array([r.min.x, r.min.y, r.min.z])
                mx = np.array([r.max.x, r.max.y, r.max.z])

        # Apply padding
        pad = (mx - mn) * self.padding
        mn -= pad
        mx += pad
        return mn, mx

    def voxelize(self):
        """Run the GPU voxelisation and colour lookup.

        Returns
        -------
        dict with keys: solid, obj_ids, colors, gmin, gmax, cell, resolution
        """
        scene = self.scene
        N = self.resolution

        # Ensure BVH and GPU buffers are up to date. With grid edits
        # pending, don't sync: that marks the grid for a rebake from the
        # objects, which would discard the edits (issue #99). The voxels
        # come from the edited grid instead.
        from_grid = scene.has_grid_edits
        if from_grid:
            log.info(f"[Voxelizer] Voxelising the edited SDF grid "
                  f"({', '.join(dict.fromkeys(scene._grid_edits))})")
        else:
            scene.sync_objects_to_gpu()
        scene._build_bvh()

        mn, mx = self._compute_bounds()
        cell = (mx - mn) / N
        self.gmin = mn
        self.gmax = mx
        self.cell = cell

        import time
        t0 = time.time()

        sampled = None if from_grid else scene_sampling.sample_grid(
            scene, mn + 0.5 * cell, cell, (N, N, N), with_ids=True)
        if sampled is not None:
            # Through the IR: no Taichi fields or kernels. Each solid voxel's
            # owner is the object with the lowest value there, its colour that
            # object's material colour.
            d, ids = sampled
            solid = d < 0.0
            ids = np.where(solid, ids, -1).astype(np.int32)
            palette = np.array([[float(c) for c in o.material.color] for o in scene.objects], np.float32)
            colors = np.zeros((N, N, N, 3), np.float32)
            colors[solid] = palette[ids[solid]]
            log.info(f"[Voxelizer] Voxelised scene at {N}³ through the IR in {time.time() - t0:.2f}s")
            return self._finish(solid, ids, colors, N)

        gmin_v = ti.Vector(mn.tolist())
        cell_v = ti.Vector(cell.tolist())

        # Allocate Taichi fields
        self._solid    = ti.field(ti.i32, shape=(N, N, N))
        self._obj_id   = ti.field(ti.i32, shape=(N, N, N))
        self._colors_r = ti.field(ti.f32, shape=(N, N, N))
        self._colors_g = ti.field(ti.f32, shape=(N, N, N))
        self._colors_b = ti.field(ti.f32, shape=(N, N, N))

        log.info(f"[Voxelizer] Voxelising scene at {N}³ ({N**3:,} voxels) …")

        scene.fill_voxel_grid(self._solid, self._obj_id, gmin_v, cell_v, N, N, N, from_grid)
        scene.fill_voxel_colors(
            self._solid, self._obj_id,
            self._colors_r, self._colors_g, self._colors_b,
            N, N, N,
        )
        ti.sync()

        elapsed = time.time() - t0
        log.info(f"[Voxelizer] Done in {elapsed:.2f}s")

        # Copy to numpy
        r = self._colors_r.to_numpy()
        g = self._colors_g.to_numpy()
        b = self._colors_b.to_numpy()
        return self._finish(self._solid.to_numpy().astype(bool), self._obj_id.to_numpy(),
                            np.stack([r, g, b], axis=-1), N)  # colours (N,N,N,3)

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
            raise RuntimeError("Call voxelize() first")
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
            raise RuntimeError("Call voxelize() first")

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
            raise RuntimeError("Call voxelize() first")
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

    def show(self):
        """Open an interactive Taichi GUI window showing the voxel grid.

        Renders a top-down orthographic slice sweep or a 3-D point-cloud
        projection.  Press Q / ESC to close.
        """
        if self.solid is None:
            raise RuntimeError("Call voxelize() first")
        self._show_pointcloud()

    def _show_pointcloud(self):
        """Render solid voxels as a rotating 3-D point cloud in a Taichi window."""
        idxs = np.argwhere(self.solid).astype(np.float32)  # (M, 3)
        if len(idxs) == 0:
            log.warning("[Voxelizer] No solid voxels to display.")
            return

        cols = self.colors[self.solid].astype(np.float32)  # (M, 3)
        N = self.resolution

        # Normalise positions to [-1, 1]
        centres = (idxs - N / 2.0) / (N / 2.0)

        n_pts = len(centres)
        pos_field   = ti.Vector.field(3, dtype=ti.f32, shape=n_pts)
        color_field = ti.Vector.field(3, dtype=ti.f32, shape=n_pts)
        proj_field  = ti.Vector.field(2, dtype=ti.f32, shape=n_pts)
        depth_field = ti.field(dtype=ti.f32, shape=n_pts)

        pos_field.from_numpy(centres)
        color_field.from_numpy(cols)

        win_res = 800

        @ti.kernel
        def project(angle: ti.f32):
            ca = ti.cos(angle)
            sa = ti.sin(angle)
            for i in range(n_pts):
                p = pos_field[i]
                # Rotate around Y axis
                rx = p.x * ca + p.z * sa
                rz = -p.x * sa + p.z * ca
                ry = p.y
                # Simple perspective
                d = 3.0 - rz
                sx = rx / d * 1.2 + 0.5
                sy = ry / d * 1.2 + 0.5
                proj_field[i] = ti.Vector([sx, sy])
                depth_field[i] = d

        window = ti.ui.Window("FluidForm Voxel Viewer", (win_res, win_res))
        canvas = window.get_canvas()

        angle = 0.0
        while window.running:
            for e in window.get_events(ti.ui.PRESS):
                if e.key in [ti.ui.ESCAPE, 'q']:
                    window.running = False

            angle += 0.01
            project(angle)

            canvas.set_background_color((0.12, 0.12, 0.14))
            canvas.circles(proj_field, radius=0.002, per_vertex_color=color_field)
            window.show()

        # Clean up window (Taichi handles this on garbage collection)
        log.info("[Voxelizer] Viewer closed.")
