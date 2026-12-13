"""E. Voxeliser: SceneVoxelizer.voxelize() time by resolution, the share spent sampling the formula, and
what reading the renderer's baked 256^3 grid at the same voxel centres would give instead.
usage: e_voxeliser.py <scene> <N,N,...>"""
import sys, time
import numpy as np
import common as C

name = sys.argv[1]
Ns = [int(x) for x in sys.argv[2].split(",")]
C.open_results("e_voxeliser")
from fluidform import scene_sampling
from fluidform.voxelizer import SceneVoxelizer

sc = C.make_scene(name)
# the baked grid, for the comparison (baked once, like the renderer's cache)
t0 = time.perf_counter()
sc._update_grid_bounds(); sc.bake_sdf_grid()
bake_s = time.perf_counter() - t0
g = sc.grid_store.array.copy(); glo, ghi = sc.grid_bounds()
gh = (ghi - glo) / (np.array(g.shape) - 1.0)

for N in Ns:
    rec = dict(scene=name, N=N, n_objects=len(sc.objects), bake256_s=round(bake_s, 3), grid_voxel_mm=[round(float(x), 4) for x in gh])
    try:
        vox = SceneVoxelizer(sc, resolution=N)
        t0 = time.perf_counter(); out = vox.voxelize(); first = time.perf_counter() - t0
        best, _, out = C.timed(lambda: SceneVoxelizer(sc, resolution=N).voxelize(), 2)
        solid = out["solid"]
        mn, mx = vox.gmin, vox.gmax; cell = vox.cell
        rec.update(voxelize_first_s=round(first, 3), voxelize_s=round(best, 3), cell_mm=[round(float(x), 4) for x in cell],
                   solid=int(solid.sum()))
        b2, _, (d, ids) = C.timed(lambda: scene_sampling.sample_grid(sc, mn + 0.5 * cell, cell, (N, N, N), with_ids=True), 2)
        rec["sample_formula_s"] = round(b2, 3); rec["sample_share"] = round(b2 / best, 3)
        b3, _, d0 = C.timed(lambda: scene_sampling.sample_grid(sc, mn + 0.5 * cell, cell, (N, N, N)), 2)
        rec["sample_formula_no_ids_s"] = round(b3, 3)
        del d0, ids
        # the same voxels from the baked grid
        def from_grid():
            o = np.empty((N, N, N), bool)
            for lo in range(0, N, 16):
                hi = min(lo + 16, N)
                ijk = np.stack(np.meshgrid(np.arange(lo, hi), np.arange(N), np.arange(N), indexing="ij"), -1).reshape(-1, 3)
                o[lo:hi] = (scene_sampling.grid_values(g, glo.astype(np.float32), ghi.astype(np.float32),
                                                       mn + (ijk + 0.5) * cell) < 0).reshape(hi - lo, N, N)
            return o
        b4, _, sg = C.timed(from_grid, 1)
        rec["from_grid_s"] = round(b4, 3)
        x = int((sg != solid).sum())
        rec["grid_vs_formula_voxels_differ"] = x
        rec["differ_frac_of_solid"] = round(x / max(int(solid.sum()), 1), 5)
        # surface voxels: those with a face neighbour of the other state
        s = solid
        surf = np.zeros_like(s)
        for ax in range(3):
            a = np.swapaxes(s, 0, ax); m = a[1:] != a[:-1]
            sv = np.swapaxes(surf, 0, ax); sv[1:] |= m; sv[:-1] |= m
        rec["surface_voxels"] = int(surf.sum()); rec["differ_frac_of_surface"] = round(x / max(int(surf.sum()), 1), 5)
        del out, solid, sg, d, surf
    except Exception as e:
        import traceback; traceback.print_exc()
        rec["error"] = f"{type(e).__name__}: {e}"[:300]
    C.emit("e_voxeliser", rec)
