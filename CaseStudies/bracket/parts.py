"""The three designs as geometry: solid baseline, solid topology, graded lattice.

Each is a boolean function of points, built from the optimisers' fields (design grid
arrays, sampled trilinearly) plus the analytic fixed solids and keep-outs, so the same
part voxelises at any resolution: the design grid sets the layout, the drawn part is
resolved by whatever voxel size the check uses.

Lattice: inside the outline, a skin ``SKIN_T`` thick, and a sheet gyroid ``|phi| <= t(rho)``
whose relative density rho(x) is the optimiser's field. The wall is solid, the cell is open.
"""

import numpy as np
from scipy import ndimage

import bracket as B
from fluidform.physics import lattice as L

KIND = "gyroid"


def _sample(field, origin, cell, X, Y, Z):
    """Trilinear sample of an element-centred field at points (arrays, any shape)."""
    idx = [(np.asarray(c) - origin[i]) / cell - 0.5 for i, c in enumerate((X, Y, Z))]
    return ndimage.map_coordinates(field, idx, order=1, mode="nearest")


class Parts:
    """Holds the design-grid fields; ``mask(design, h)`` voxelises a design.

    Parameters
    ----------
    simp : dict      'filtered' (design-grid field), 'threshold', 'origin', 'h' of the solid topology
    shape : dict     the same for the outline the lattice fills
    graded : dict    'rho_filtered' (design grid), 'h', 'origin'
    """

    def __init__(self, simp=None, shape=None, graded=None, period=10.0, skin_t=1.0):
        self.simp, self.shape, self.graded = simp, shape, graded
        self.period, self.skin_t = period, skin_t

    # -- fields ---------------------------------------------------------------------
    def _inside(self, spec, X, Y, Z):
        f = _sample(spec["filtered"], spec["origin"], spec["h"], X, Y, Z)
        return f >= spec["threshold"]

    def _slab(self, h, slab_x, lo, shape):
        i0, i1 = slab_x
        cx = lo[0] + (np.arange(i0, i1) + 0.5) * h
        cy = lo[1] + (np.arange(shape[1]) + 0.5) * h
        cz = lo[2] + (np.arange(shape[2]) + 0.5) * h
        return np.meshgrid(cx, cy, cz, indexing="ij")

    def mask(self, design: str, h: float, p: B.Params = B.P):
        """Boolean voxel mask of ``design`` ('solid', 'topology' or 'lattice') at voxel size h, and (lo, shape)."""
        lo, hi = B.grid_box(p)
        shape = tuple(int(np.ceil((hi[i] - lo[i]) / h)) for i in range(3))
        out = np.zeros(shape, bool)
        if design == "lattice":
            outline = np.zeros(shape, bool)
            for i0 in range(0, shape[0], 32):
                X, Y, Z = self._slab(h, (i0, min(i0 + 32, shape[0])), lo, shape)
                m = B.part_masks(X, Y, Z, p)
                outline[i0:i0 + X.shape[0]] = m["design"] & self._inside(self.shape, X, Y, Z)
            # distance from the outline's surface, inward: skin where it is within SKIN_T
            dist = ndimage.distance_transform_edt(outline) * h
            skin = outline & (dist <= self.skin_t + 0.5 * h * 0.0)
            for i0 in range(0, shape[0], 32):
                X, Y, Z = self._slab(h, (i0, min(i0 + 32, shape[0])), lo, shape)
                sl = slice(i0, i0 + X.shape[0])
                m = B.part_masks(X, Y, Z, p)
                rho = _sample(self.graded["rho_filtered"], self.graded["origin"], self.graded["h"], X, Y, Z)
                rho = np.clip(rho, 0.05, 0.95)
                cell = L.lattice_solid(KIND, X, Y, Z, self.period, rho)
                out[sl] = m["solid"] | (outline[sl] & (skin[sl] | cell))
            return out, lo, shape
        for i0 in range(0, shape[0], 32):
            X, Y, Z = self._slab(h, (i0, min(i0 + 32, shape[0])), lo, shape)
            sl = slice(i0, i0 + X.shape[0])
            m = B.part_masks(X, Y, Z, p)
            if design == "solid":
                out[sl] = m["solid"] | m["design"]
            elif design == "topology":
                out[sl] = m["solid"] | (m["design"] & self._inside(self.simp, X, Y, Z))
            else:
                raise ValueError(design)
        return out, lo, shape

    def mass_g(self, mask: np.ndarray, h: float, density: float = 4.43) -> float:
        return float(mask.sum() * h ** 3 * density * 1e-3)


def lattice_domain(parts: Parts, h_design: float, ratio: int = 4, p: B.Params = B.P):
    """What the graded-lattice optimiser needs on the design grid: ``DesignDomain`` and the skin fraction.

    The outline (the load-path shape, inside the design space) and its skin are voxelised at
    ``h_design / ratio``; a design element holds lattice if at least half of it is inside the
    outline, and its skin share is the skin's fraction of the occupied part."""
    from fluidform.physics import DesignDomain
    hf = h_design / ratio
    lo, hi = B.grid_box(p)
    shape_d = tuple(int(np.ceil((hi[i] - lo[i]) / h_design)) for i in range(3))
    shape_f = tuple(n * ratio for n in shape_d)
    outline = np.zeros(shape_f, bool)
    for i0 in range(0, shape_f[0], 32):
        i1 = min(i0 + 32, shape_f[0])
        cx = lo[0] + (np.arange(i0, i1) + 0.5) * hf
        cy = lo[1] + (np.arange(shape_f[1]) + 0.5) * hf
        cz = lo[2] + (np.arange(shape_f[2]) + 0.5) * hf
        X, Y, Z = np.meshgrid(cx, cy, cz, indexing="ij")
        m = B.part_masks(X, Y, Z, p)
        outline[i0:i1] = m["design"] & parts._inside(parts.shape, X, Y, Z)
    dist = ndimage.distance_transform_edt(outline) * hf
    skin_f = outline & (dist <= parts.skin_t)

    def block(a):
        n = a.shape
        return a.reshape(n[0] // ratio, ratio, n[1] // ratio, ratio, n[2] // ratio, ratio).mean(axis=(1, 3, 5))

    occ = block(outline.astype(float))
    skin_abs = block(skin_f.astype(float))
    md, _, _ = B.voxel_masks(h_design, p)
    design = (occ >= 0.5) & md["design"]
    skin = np.where(design, np.clip(skin_abs / np.maximum(occ, 1e-6), 0.0, 1.0), 0.0)
    dom = DesignDomain(design, md["solid"], md["keepout"] | ~md["envelope"] | (md["design"] & ~design))
    return dom, skin, lo
