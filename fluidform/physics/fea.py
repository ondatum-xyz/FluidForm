"""Voxel linear-elastic finite elements on the GPU (structural optimisation, S2).

One 8-node hexahedral element per voxel, all sharing one 24x24 element
stiffness matrix (the grid is regular), solved matrix-free with Jacobi
preconditioned conjugate gradients in Taichi: the global stiffness matrix is
never assembled. The product K·u is a *node gather* (each node sums the
contributions of the eight elements around it), so it needs no atomics and
gives the same answer on every backend.

    fea = VoxelFEA(stiffness, cell=0.5, material=TI6AL4V)       # stiffness: (nx, ny, nz)
    res = fea.solve(loads.force, loads.fixed)                    # from LoadCase.rasterise
    res.compliance, res.max_von_mises, res.safety_factor(880.0)

``stiffness`` is each element's Young's modulus as a fraction of the
material's: 1 for solid, 0 for empty (no element at all), anything between
for a homogenised lattice or a SIMP density. Units: mm, N, MPa.

Outputs: nodal displacement, element von Mises stress (at the element centre
and the largest over its 2x2x2 Gauss points), strain energy (compliance
``f·u``), the unit-stiffness strain energy of each element (the compliance
sensitivity that SIMP and the graded-lattice optimiser need), safety factor
against yield.

``periodic=True`` wraps the node grid, for the unit-cell homogenisation of
a lattice (``solve_periodic`` imposes a macroscopic strain).

Arrays are ``ti.ndarray``, not fields (each field is a new SNode tree, 512
per process). Everything is float32; the PCG residual is checked against the
right-hand side, so a case that stagnates says so instead of returning
silently (``FEAResult.converged``).
"""

import time
import types
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import taichi as ti

from .._runtime import ensure_init
from .materials import MechanicalMaterial

_VEC3 = ti.math.vec3
_GP = 1.0 / np.sqrt(3.0)
# 8 Gauss points, then the element centre.
_GAUSS_PTS = [(a * _GP, b * _GP, c * _GP) for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)] + [(0.0, 0.0, 0.0)]


# ═══════════════════════════════════════════════════════════════════════════
#  Element matrices (numpy, once per material)
# ═══════════════════════════════════════════════════════════════════════════

def elasticity_matrix(E: float, nu: float) -> np.ndarray:
    """6x6 isotropic D, Voigt order [xx yy zz yz xz xy], engineering shear."""
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    mu = E / (2 * (1 + nu))
    D = np.zeros((6, 6))
    D[:3, :3] = lam
    D[0, 0] = D[1, 1] = D[2, 2] = lam + 2 * mu
    D[3, 3] = D[4, 4] = D[5, 5] = mu
    return D


def _corner(m: int):
    return (m >> 2) & 1, (m >> 1) & 1, m & 1


def _b_matrix(xi: float, eta: float, zeta: float, h: float = 1.0) -> np.ndarray:
    """6x24 strain-displacement matrix at a natural point, cube side h."""
    B = np.zeros((6, 24))
    for m in range(8):
        a, b, c = _corner(m)
        sx, sy, sz = 2 * a - 1, 2 * b - 1, 2 * c - 1
        fx, fy, fz = 1 + sx * xi, 1 + sy * eta, 1 + sz * zeta
        dN = np.array([sx * fy * fz, fx * sy * fz, fx * fy * sz]) / 8.0 * (2.0 / h)
        B[0, 3 * m] = dN[0]
        B[1, 3 * m + 1] = dN[1]
        B[2, 3 * m + 2] = dN[2]
        B[3, 3 * m + 1], B[3, 3 * m + 2] = dN[2], dN[1]
        B[4, 3 * m], B[4, 3 * m + 2] = dN[2], dN[0]
        B[5, 3 * m], B[5, 3 * m + 1] = dN[1], dN[0]
    return B


def _b_enhanced(xi: float, eta: float, zeta: float, h: float = 1.0) -> np.ndarray:
    """6x9 strain matrix of the incompatible modes (1-xi^2, 1-eta^2, 1-zeta^2),
    each along x, y and z: column 3 k + d."""
    Ba = np.zeros((6, 9))
    nat = (xi, eta, zeta)
    for k in range(3):
        g = np.zeros(3)
        g[k] = -4.0 * nat[k] / h
        for d in range(3):
            col = 3 * k + d
            if d == 0:
                Ba[0, col], Ba[5, col], Ba[4, col] = g[0], g[1], g[2]
            elif d == 1:
                Ba[1, col], Ba[5, col], Ba[3, col] = g[1], g[0], g[2]
            else:
                Ba[2, col], Ba[4, col], Ba[3, col] = g[2], g[0], g[1]
    return Ba


def _hex8_blocks(E: float, nu: float, h: float):
    D = elasticity_matrix(E, nu)
    Kuu, Kua, Kaa = np.zeros((24, 24)), np.zeros((24, 9)), np.zeros((9, 9))
    w = h ** 3 / 8.0
    for xi in (-_GP, _GP):
        for eta in (-_GP, _GP):
            for zeta in (-_GP, _GP):
                B = _b_matrix(xi, eta, zeta, h)
                Ba = _b_enhanced(xi, eta, zeta, h)
                Kuu += B.T @ D @ B * w
                Kua += B.T @ D @ Ba * w
                Kaa += Ba.T @ D @ Ba * w
    return Kuu, Kua, Kaa


def hex8_stiffness(E: float, nu: float, h: float = 1.0, enhanced: bool = True) -> np.ndarray:
    """24x24 stiffness of a cube of side h (2x2x2 Gauss). Node m = 4a+2b+c,
    (a, b, c) its offsets along x, y, z; dofs 3m..3m+2.

    ``enhanced`` adds the nine incompatible modes of Taylor, Beresford and
    Wilson, condensed out at the element level, so the element is still one
    constant 24x24 matrix. Plain trilinear hexahedra lock in bending (a beam
    two elements deep comes out about 14 % too stiff, four deep 4 %); the
    modes remove most of that, which matters when a lattice wall is two or
    three voxels thick."""
    Kuu, Kua, Kaa = _hex8_blocks(E, nu, h)
    K = Kuu - Kua @ np.linalg.solve(Kaa, Kua.T) if enhanced else Kuu
    return 0.5 * (K + K.T)


def enhanced_strain_correction(nu: float, h: float = 1.0) -> np.ndarray:
    """(9, 6, 24): at each of the 8 Gauss points and the centre, the strain the
    condensed incompatible modes add to B u, as a matrix on the nodal
    displacements (-Ba Kaa^-1 Kua'), for h = 1; scale by 1/h."""
    _, Kua, Kaa = _hex8_blocks(1.0, nu, 1.0)
    T = -np.linalg.solve(Kaa, Kua.T)                  # (9, 24): alpha = T u
    pts = [(a * _GP, b * _GP, c * _GP) for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)] + [(0.0, 0.0, 0.0)]
    return np.stack([_b_enhanced(*p) @ T for p in pts])


def _von_mises_voigt(s):
    """Von Mises from [xx yy zz yz xz xy] (numpy, last axis 6)."""
    s = np.asarray(s)
    return np.sqrt(np.maximum(0.0, 0.5 * ((s[..., 0] - s[..., 1]) ** 2 + (s[..., 1] - s[..., 2]) ** 2
                                          + (s[..., 2] - s[..., 0]) ** 2)
                              + 3.0 * (s[..., 3] ** 2 + s[..., 4] ** 2 + s[..., 5] ** 2)))


# ═══════════════════════════════════════════════════════════════════════════
#  Kernels
# ═══════════════════════════════════════════════════════════════════════════

_KERNEL_CACHE = {}


def _kernels(fp):
    """The kernel set for float type ``fp`` (ti.f32 or ti.f64), built once."""
    if fp in _KERNEL_CACHE:
        return _KERNEL_CACHE[fp]
    vec3 = ti.types.vector(3, fp)

    @ti.func
    def _wrap(i, n, periodic):
        """(index, valid): wrapped for a periodic grid, bounds-checked otherwise."""
        ok = True
        r = i
        if periodic == 1:
            r = (i % n + n) % n
        else:
            ok = (i >= 0) and (i < n)
        return r, ok


    @ti.kernel
    def _k_matvec(stiff: ti.types.ndarray(dtype=fp, ndim=3), ke: ti.types.ndarray(dtype=fp, ndim=2),
                  x: ti.types.ndarray(dtype=vec3, ndim=3), y: ti.types.ndarray(dtype=vec3, ndim=3),
                  free: ti.types.ndarray(dtype=vec3, ndim=3), periodic: ti.i32,
                  acc: ti.types.ndarray(dtype=fp, ndim=1), accum_index: ti.i32):
        """y = free * (K x) at every node; acc[accum_index] += x . y."""
        nx, ny, nz = stiff.shape[0], stiff.shape[1], stiff.shape[2]
        for i, j in ti.ndrange(y.shape[0], y.shape[1]):
          part = ti.cast(0.0, fp)
          for k in range(y.shape[2]):
            out = ti.Vector.zero(fp, 3)
            fr = free[i, j, k]
            if fr[0] + fr[1] + fr[2] > 0.0:
                for a, b, c in ti.static(ti.ndrange(2, 2, 2)):
                    ei, oki = _wrap(i - a, nx, periodic)
                    ej, okj = _wrap(j - b, ny, periodic)
                    ek, okk = _wrap(k - c, nz, periodic)
                    if oki and okj and okk:
                        s = stiff[ei, ej, ek]
                        if s > 0.0:
                            lc = a * 4 + b * 2 + c
                            for m in ti.static(range(8)):
                                ma, mb, mc = m // 4, (m // 2) % 2, m % 2
                                ni, _ = _wrap(ei + ma, y.shape[0], periodic)
                                nj, _ = _wrap(ej + mb, y.shape[1], periodic)
                                nk, _ = _wrap(ek + mc, y.shape[2], periodic)
                                u = x[ni, nj, nk]
                                for d in ti.static(range(3)):
                                    out[d] += s * (ke[3 * lc + d, 3 * m] * u[0] + ke[3 * lc + d, 3 * m + 1] * u[1]
                                                   + ke[3 * lc + d, 3 * m + 2] * u[2])
                out = out * fr
            y[i, j, k] = out
            part += x[i, j, k].dot(out)
          ti.atomic_add(acc[accum_index], part)


    @ti.kernel
    def _k_diag(stiff: ti.types.ndarray(dtype=fp, ndim=3), ke: ti.types.ndarray(dtype=fp, ndim=2),
                free: ti.types.ndarray(dtype=vec3, ndim=3), inv: ti.types.ndarray(dtype=vec3, ndim=3),
                periodic: ti.i32):
        nx, ny, nz = stiff.shape[0], stiff.shape[1], stiff.shape[2]
        for i, j, k in ti.ndrange(inv.shape[0], inv.shape[1], inv.shape[2]):
            dg = ti.Vector.zero(fp, 3)
            for a, b, c in ti.static(ti.ndrange(2, 2, 2)):
                ei, oki = _wrap(i - a, nx, periodic)
                ej, okj = _wrap(j - b, ny, periodic)
                ek, okk = _wrap(k - c, nz, periodic)
                if oki and okj and okk:
                    s = stiff[ei, ej, ek]
                    lc = a * 4 + b * 2 + c
                    for d in ti.static(range(3)):
                        dg[d] += s * ke[3 * lc + d, 3 * lc + d]
            fr = free[i, j, k]
            iv = ti.Vector.zero(fp, 3)
            for d in ti.static(range(3)):
                if fr[d] > 0.0 and dg[d] > 0.0:
                    iv[d] = 1.0 / dg[d]
            inv[i, j, k] = iv


    @ti.kernel
    def _k_dot(a: ti.types.ndarray(dtype=vec3, ndim=3), b: ti.types.ndarray(dtype=vec3, ndim=3),
               s: ti.types.ndarray(dtype=fp, ndim=1), idx: ti.i32):
        for i, j in ti.ndrange(a.shape[0], a.shape[1]):
            part = ti.cast(0.0, fp)
            for k in range(a.shape[2]):
                part += a[i, j, k].dot(b[i, j, k])
            ti.atomic_add(s[idx], part)


    @ti.kernel
    def _k_scale(inv: ti.types.ndarray(dtype=vec3, ndim=3), r: ti.types.ndarray(dtype=vec3, ndim=3),
                 z: ti.types.ndarray(dtype=vec3, ndim=3)):
        for i, j, k in ti.ndrange(r.shape[0], r.shape[1], r.shape[2]):
            z[i, j, k] = r[i, j, k] * inv[i, j, k]


    @ti.kernel
    def _k_res(b: ti.types.ndarray(dtype=vec3, ndim=3), ax: ti.types.ndarray(dtype=vec3, ndim=3),
               out: ti.types.ndarray(dtype=vec3, ndim=3), free: ti.types.ndarray(dtype=vec3, ndim=3)):
        """out = free * (b - ax)."""
        for i, j, k in ti.ndrange(b.shape[0], b.shape[1], b.shape[2]):
            out[i, j, k] = (b[i, j, k] - ax[i, j, k]) * free[i, j, k]


    @ti.kernel
    def _k_xr(x: ti.types.ndarray(dtype=vec3, ndim=3), r: ti.types.ndarray(dtype=vec3, ndim=3),
              p: ti.types.ndarray(dtype=vec3, ndim=3), ap: ti.types.ndarray(dtype=vec3, ndim=3),
              s: ti.types.ndarray(dtype=fp, ndim=1)):
        alpha = s[0] / s[1]
        for i, j in ti.ndrange(x.shape[0], x.shape[1]):
            part = ti.cast(0.0, fp)
            for k in range(x.shape[2]):
                x[i, j, k] += alpha * p[i, j, k]
                rr = r[i, j, k] - alpha * ap[i, j, k]
                r[i, j, k] = rr
                part += rr.dot(rr)
            ti.atomic_add(s[3], part)


    @ti.kernel
    def _k_jac0(inv: ti.types.ndarray(dtype=vec3, ndim=3), b: ti.types.ndarray(dtype=vec3, ndim=3),
                x: ti.types.ndarray(dtype=vec3, ndim=3), omega: fp):
        for i, j, k in ti.ndrange(x.shape[0], x.shape[1], x.shape[2]):
            x[i, j, k] = omega * inv[i, j, k] * b[i, j, k]


    @ti.kernel
    def _k_jac(inv: ti.types.ndarray(dtype=vec3, ndim=3), b: ti.types.ndarray(dtype=vec3, ndim=3),
               ax: ti.types.ndarray(dtype=vec3, ndim=3), x: ti.types.ndarray(dtype=vec3, ndim=3), omega: fp):
        for i, j, k in ti.ndrange(x.shape[0], x.shape[1], x.shape[2]):
            x[i, j, k] += omega * inv[i, j, k] * (b[i, j, k] - ax[i, j, k])


    @ti.kernel
    def _k_restrict(rf: ti.types.ndarray(dtype=vec3, ndim=3), rc: ti.types.ndarray(dtype=vec3, ndim=3),
                    free_c: ti.types.ndarray(dtype=vec3, ndim=3)):
        """Full-weighting restriction (the transpose of trilinear prolongation) of nodal residuals."""
        for I, J, K in ti.ndrange(rc.shape[0], rc.shape[1], rc.shape[2]):
            acc = ti.Vector.zero(fp, 3)
            for di, dj, dk in ti.static(ti.ndrange(3, 3, 3)):
                i, j, k = 2 * I + di - 1, 2 * J + dj - 1, 2 * K + dk - 1
                if i >= 0 and i < rf.shape[0] and j >= 0 and j < rf.shape[1] and k >= 0 and k < rf.shape[2]:
                    w = (1.0 if di == 1 else 0.5) * (1.0 if dj == 1 else 0.5) * (1.0 if dk == 1 else 0.5)
                    acc += w * rf[i, j, k]
            rc[I, J, K] = acc * free_c[I, J, K]


    @ti.kernel
    def _k_prolong(xc: ti.types.ndarray(dtype=vec3, ndim=3), xf: ti.types.ndarray(dtype=vec3, ndim=3),
                   free_f: ti.types.ndarray(dtype=vec3, ndim=3)):
        """xf += free * trilinear interpolation of xc."""
        for i, j, k in ti.ndrange(xf.shape[0], xf.shape[1], xf.shape[2]):
            acc = ti.Vector.zero(fp, 3)
            i0, j0, k0 = i // 2, j // 2, k // 2
            for di, dj, dk in ti.static(ti.ndrange(2, 2, 2)):
                ci, cj, ck = i0 + di, j0 + dj, k0 + dk
                wi = 1.0 if (i % 2 == 0 and di == 0) else (0.5 if i % 2 == 1 else 0.0)
                wj = 1.0 if (j % 2 == 0 and dj == 0) else (0.5 if j % 2 == 1 else 0.0)
                wk = 1.0 if (k % 2 == 0 and dk == 0) else (0.5 if k % 2 == 1 else 0.0)
                w = wi * wj * wk
                if w > 0.0:
                    acc += w * xc[ci, cj, ck]
            xf[i, j, k] += acc * free_f[i, j, k]


    @ti.kernel
    def _k_copy(src: ti.types.ndarray(dtype=vec3, ndim=3), dst: ti.types.ndarray(dtype=vec3, ndim=3)):
        for i, j, k in ti.ndrange(src.shape[0], src.shape[1], src.shape[2]):
            dst[i, j, k] = src[i, j, k]


    @ti.kernel
    def _k_dir(p: ti.types.ndarray(dtype=vec3, ndim=3), z: ti.types.ndarray(dtype=vec3, ndim=3),
               s: ti.types.ndarray(dtype=fp, ndim=1)):
        beta = s[2] / s[0]
        for i, j, k in ti.ndrange(p.shape[0], p.shape[1], p.shape[2]):
            p[i, j, k] = z[i, j, k] + beta * p[i, j, k]


    @ti.kernel
    def _k_reset(s: ti.types.ndarray(dtype=fp, ndim=1)):
        s[0] = s[2]
        s[1] = 0.0
        s[2] = 0.0
        s[3] = 0.0


    @ti.kernel
    def _k_zero_at(s: ti.types.ndarray(dtype=fp, ndim=1), idx: ti.i32):
        s[idx] = 0.0


    @ti.kernel
    def _k_zero(s: ti.types.ndarray(dtype=fp, ndim=1)):
        for i in range(s.shape[0]):
            s[i] = 0.0


    @ti.kernel
    def _k_stress(stiff: ti.types.ndarray(dtype=fp, ndim=3), u: ti.types.ndarray(dtype=vec3, ndim=3),
                  dmat: ti.types.ndarray(dtype=fp, ndim=2), ecorr: ti.types.ndarray(dtype=fp, ndim=3), periodic: ti.i32,
                  eps_macro: ti.types.ndarray(dtype=fp, ndim=1), h: fp,
                  vm_c: ti.types.ndarray(dtype=fp, ndim=3), vm_g: ti.types.ndarray(dtype=fp, ndim=3),
                  energy: ti.types.ndarray(dtype=fp, ndim=3), sig: ti.types.ndarray(dtype=fp, ndim=4)):
        """Per element: von Mises at the centre and its max over the 2x2x2 Gauss
        points, the unit-stiffness strain energy (the integral of eps'D eps, which
        is u'Ke u), and the centre stress tensor. Stress in MPa, times the
        element's relative stiffness. ``eps_macro`` is added to every strain
        (periodic homogenisation)."""
        n = ti.Vector([u.shape[0], u.shape[1], u.shape[2]])
        for i, j, k in ti.ndrange(stiff.shape[0], stiff.shape[1], stiff.shape[2]):
            s = stiff[i, j, k]
            if s > 0.0:
                ux = ti.Matrix.zero(fp, 8)
                uy = ti.Matrix.zero(fp, 8)
                uz = ti.Matrix.zero(fp, 8)
                for m in ti.static(range(8)):
                    ma, mb, mc = m // 4, (m // 2) % 2, m % 2
                    ni, _ = _wrap(i + ma, n[0], periodic)
                    nj, _ = _wrap(j + mb, n[1], periodic)
                    nk, _ = _wrap(k + mc, n[2], periodic)
                    v = u[ni, nj, nk]
                    ux[m], uy[m], uz[m] = v[0], v[1], v[2]
                en = fp(0.0)
                vmax = fp(0.0)
                for g in ti.static(range(9)):
                    xi = _GAUSS_PTS[g][0]
                    eta = _GAUSS_PTS[g][1]
                    zeta = _GAUSS_PTS[g][2]
                    G = ti.Matrix.zero(fp, 3, 3)             # G[a, b] = d u_a / d x_b
                    for m in ti.static(range(8)):
                        sx = 2.0 * (m // 4) - 1.0
                        sy = 2.0 * ((m // 2) % 2) - 1.0
                        sz = 2.0 * (m % 2) - 1.0
                        fx = 1.0 + sx * xi
                        fy = 1.0 + sy * eta
                        fz = 1.0 + sz * zeta
                        dx = sx * fy * fz / (4.0 * h)
                        dy = fx * sy * fz / (4.0 * h)
                        dz = fx * fy * sz / (4.0 * h)
                        G[0, 0] += dx * ux[m]
                        G[0, 1] += dy * ux[m]
                        G[0, 2] += dz * ux[m]
                        G[1, 0] += dx * uy[m]
                        G[1, 1] += dy * uy[m]
                        G[1, 2] += dz * uy[m]
                        G[2, 0] += dx * uz[m]
                        G[2, 1] += dy * uz[m]
                        G[2, 2] += dz * uz[m]
                    eps = ti.Vector([G[0, 0] + eps_macro[0], G[1, 1] + eps_macro[1], G[2, 2] + eps_macro[2],
                                     G[1, 2] + G[2, 1] + eps_macro[3], G[0, 2] + G[2, 0] + eps_macro[4],
                                     G[0, 1] + G[1, 0] + eps_macro[5]])
                    if g < 8:                            # incompatible modes' share of the strain
                        for r in ti.static(range(6)):
                            t = fp(0.0)
                            for m in ti.static(range(8)):
                                t += ecorr[g, r, 3 * m] * ux[m] + ecorr[g, r, 3 * m + 1] * uy[m] + ecorr[g, r, 3 * m + 2] * uz[m]
                            eps[r] += t / h
                    sg = ti.Vector.zero(fp, 6)
                    for r in ti.static(range(6)):
                        t = fp(0.0)
                        for c in ti.static(range(6)):
                            t += dmat[r, c] * eps[c]
                        sg[r] = t
                    if g < 8:
                        en += (h * h * h / 8.0) * (sg.dot(eps))
                    sg = sg * s
                    vm = ti.sqrt(ti.max(0.0, 0.5 * ((sg[0] - sg[1]) ** 2 + (sg[1] - sg[2]) ** 2 + (sg[2] - sg[0]) ** 2)
                                        + 3.0 * (sg[3] ** 2 + sg[4] ** 2 + sg[5] ** 2)))
                    if g < 8:
                        vmax = ti.max(vmax, vm)
                    else:
                        vm_c[i, j, k] = vm
                        for r in ti.static(range(6)):
                            sig[i, j, k, r] = sg[r]
                energy[i, j, k] = en
                vm_g[i, j, k] = vmax

    @ti.kernel
    def _k_vm_force(stiff: ti.types.ndarray(dtype=fp, ndim=3), u: ti.types.ndarray(dtype=vec3, ndim=3),
                    dmat: ti.types.ndarray(dtype=fp, ndim=2), coef: ti.types.ndarray(dtype=fp, ndim=3),
                    h: fp, fe: ti.types.ndarray(dtype=fp, ndim=4)):
        """Per element, the 24 nodal forces coef * d(vm)/du, where vm is the
        element-centre von Mises stress of unit stiffness (D eps, no modulus
        factor): the right-hand side of the stress adjoint."""
        for i, j, k in ti.ndrange(stiff.shape[0], stiff.shape[1], stiff.shape[2]):
            if stiff[i, j, k] > 0.0:
                G = ti.Matrix.zero(fp, 3, 3)
                for m in ti.static(range(8)):
                    sx = 2.0 * (m // 4) - 1.0
                    sy = 2.0 * ((m // 2) % 2) - 1.0
                    sz = 2.0 * (m % 2) - 1.0
                    v = u[i + m // 4, j + (m // 2) % 2, k + m % 2]
                    dx = sx / (4.0 * h)
                    dy = sy / (4.0 * h)
                    dz = sz / (4.0 * h)
                    for a in ti.static(range(3)):
                        G[a, 0] += dx * v[a]
                        G[a, 1] += dy * v[a]
                        G[a, 2] += dz * v[a]
                eps = ti.Vector([G[0, 0], G[1, 1], G[2, 2], G[1, 2] + G[2, 1], G[0, 2] + G[2, 0], G[0, 1] + G[1, 0]])
                sg = ti.Vector.zero(fp, 6)
                for r in ti.static(range(6)):
                    t = fp(0.0)
                    for c in ti.static(range(6)):
                        t += dmat[r, c] * eps[c]
                    sg[r] = t
                vm = ti.sqrt(ti.max(1e-30, 0.5 * ((sg[0] - sg[1]) ** 2 + (sg[1] - sg[2]) ** 2 + (sg[2] - sg[0]) ** 2)
                                    + 3.0 * (sg[3] ** 2 + sg[4] ** 2 + sg[5] ** 2)))
                # Vm sigma, with Vm the von Mises form: vm^2 = sigma' Vm sigma.
                vs = ti.Vector([sg[0] - 0.5 * sg[1] - 0.5 * sg[2], sg[1] - 0.5 * sg[0] - 0.5 * sg[2],
                                sg[2] - 0.5 * sg[0] - 0.5 * sg[1], 3.0 * sg[3], 3.0 * sg[4], 3.0 * sg[5]])
                w = ti.Vector.zero(fp, 6)
                for r in ti.static(range(6)):
                    t = fp(0.0)
                    for c in ti.static(range(6)):
                        t += dmat[c, r] * vs[c]
                    w[r] = t
                cf = coef[i, j, k] / vm
                for m in ti.static(range(8)):
                    sx = 2.0 * (m // 4) - 1.0
                    sy = 2.0 * ((m // 2) % 2) - 1.0
                    sz = 2.0 * (m % 2) - 1.0
                    dx = sx / (4.0 * h)
                    dy = sy / (4.0 * h)
                    dz = sz / (4.0 * h)
                    fe[i, j, k, 3 * m] = cf * (dx * w[0] + dz * w[4] + dy * w[5])
                    fe[i, j, k, 3 * m + 1] = cf * (dy * w[1] + dz * w[3] + dx * w[5])
                    fe[i, j, k, 3 * m + 2] = cf * (dz * w[2] + dy * w[3] + dx * w[4])

    @ti.kernel
    def _k_gather(fe: ti.types.ndarray(dtype=fp, ndim=4), out: ti.types.ndarray(dtype=vec3, ndim=3)):
        """Sum the element force vectors onto their nodes."""
        for i, j, k in ti.ndrange(out.shape[0], out.shape[1], out.shape[2]):
            acc = ti.Vector.zero(fp, 3)
            for a, b, c in ti.static(ti.ndrange(2, 2, 2)):
                ei, ej, ek = i - a, j - b, k - c
                if ei >= 0 and ei < fe.shape[0] and ej >= 0 and ej < fe.shape[1] and ek >= 0 and ek < fe.shape[2]:
                    lc = a * 4 + b * 2 + c
                    for d in ti.static(range(3)):
                        acc[d] += fe[ei, ej, ek, 3 * lc + d]
            out[i, j, k] = acc

    _KERNEL_CACHE[fp] =  types.SimpleNamespace(
        wrap=_wrap,
        matvec=_k_matvec,
        diag=_k_diag,
        dot=_k_dot,
        scale=_k_scale,
        res=_k_res,
        xr=_k_xr,
        jac0=_k_jac0,
        jac=_k_jac,
        restrict=_k_restrict,
        prolong=_k_prolong,
        copy=_k_copy,
        dir=_k_dir,
        reset=_k_reset,
        zero_at=_k_zero_at,
        zero=_k_zero,
        stress=_k_stress,
        vm_force=_k_vm_force,
        gather=_k_gather,
    )
    return _KERNEL_CACHE[fp]


# ═══════════════════════════════════════════════════════════════════════════
#  Solver
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class FEAResult:
    """One solve. Arrays are numpy on the host: ``u`` (nx+1, ny+1, nz+1, 3)
    in mm; the rest per element (nx, ny, nz), zero where empty."""

    u: np.ndarray
    compliance: float                 # f.u in N·mm
    von_mises: np.ndarray             # at the element centre, MPa
    von_mises_gauss_max: np.ndarray   # largest over the element's 8 Gauss points, MPa
    energy_unit: np.ndarray           # u'Ke0 u of each element (sensitivity of compliance)
    stress: np.ndarray                # centre stress tensor (nx, ny, nz, 6): xx yy zz yz xz xy
    iterations: int
    residual: float                   # |r| / |b|
    converged: bool
    solve_time_s: float
    solid: np.ndarray = field(repr=False, default=None)

    @property
    def max_von_mises(self) -> float:
        """Largest element-centre von Mises stress, MPa (the quantity every design is judged by)."""
        return float(self.von_mises.max())

    @property
    def max_von_mises_gauss(self) -> float:
        """Largest von Mises stress at any Gauss point, MPa: higher, and more sensitive to a single voxel corner."""
        return float(self.von_mises_gauss_max.max())

    def percentile_von_mises(self, q: float = 99.9) -> float:
        """Percentile of the element-centre von Mises over solid elements:
        a stress that one badly-meshed voxel corner cannot set."""
        return float(np.percentile(self.von_mises[self.solid], q))

    def max_displacement(self) -> float:
        return float(np.linalg.norm(self.u, axis=-1).max())

    def safety_factor(self, yield_strength: float, stress: Optional[float] = None) -> float:
        s = self.max_von_mises if stress is None else stress
        return float(yield_strength / s) if s > 0 else float("inf")


class _Level:
    """One multigrid level: element stiffness, node vectors, Jacobi diagonal."""

    def __init__(self, st: np.ndarray, ke_scale: float, ke0: np.ndarray, node_shape, fp, vec3, npdt):
        self.st_np = np.ascontiguousarray(st, dtype=npdt)
        self.shape = self.st_np.shape
        self.node_shape = node_shape
        self.stiff = ti.ndarray(fp, shape=self.shape)
        self.stiff.from_numpy(self.st_np)
        self.ke = ti.ndarray(fp, shape=(24, 24))
        self.ke.from_numpy((ke0 * ke_scale).astype(npdt))
        self.x = ti.ndarray(vec3, shape=node_shape)
        self.b = ti.ndarray(vec3, shape=node_shape)
        self.t = ti.ndarray(vec3, shape=node_shape)
        self.inv = ti.ndarray(vec3, shape=node_shape)
        self.free = ti.ndarray(vec3, shape=node_shape)

    def touched(self) -> np.ndarray:
        t = np.zeros(self.node_shape, dtype=bool)
        nx, ny, nz = self.shape
        solid = self.st_np > 0
        for a in (0, 1):
            for b in (0, 1):
                for c in (0, 1):
                    t[a:a + nx, b:b + ny, c:c + nz] |= solid
        return t


class VoxelFEA:
    """Matrix-free voxel finite elements.

    Parameters
    ----------
    stiffness : (nx, ny, nz) array
        Element Young's modulus as a fraction of the material's (0 = empty).
    cell : float
        Voxel edge, mm.
    material : MechanicalMaterial
        Gives E and nu (the same for every element: the grid scales E only).
    periodic : bool
        Wrap the node grid (unit-cell homogenisation); Jacobi-preconditioned.
    precision : "f32", "f64" or "auto"
        Float type of the solve. float32 loses digits on badly conditioned
        problems (slender or thin-walled parts: errors of a few percent were
        measured on a beam), so "auto" is float64 on the CPU backend and
        float32 on the GPU, where Metal has no double. Check a GPU model against a
        float64 CPU solve of the same model when the number matters.
    multigrid : bool or None
        Precondition with a geometric multigrid V-cycle (damped Jacobi smoother,
        stiffness averaged onto coarser grids), several times fewer iterations
        than Jacobi alone and far less sensitive to slender parts. Default: on
        for non-periodic grids at least 8 elements across. The grid is padded
        with empty elements to a multiple of the coarsest level's factor.
    """

    OMEGA = 0.4                  # Jacobi damping in the smoother
    PRE, POST, COARSE = 2, 2, 12

    def __init__(self, stiffness: np.ndarray, cell: float, material: MechanicalMaterial, periodic: bool = False,
                 multigrid: Optional[bool] = None, levels: int = 5, precision: str = "auto"):
        ensure_init()
        self._set_precision(precision)
        st = np.ascontiguousarray(stiffness, dtype=self.npdt)
        if st.ndim != 3:
            raise ValueError("stiffness must be a 3D array")
        self.shape = st.shape
        self.cell = float(cell)
        self.material = material
        self.periodic = bool(periodic)
        self.E0, self.nu = material.youngs_modulus, material.poisson_ratio
        self.ke0 = hex8_stiffness(self.E0, self.nu, self.cell)
        self.D0 = elasticity_matrix(self.E0, self.nu)
        use_mg = (not self.periodic and min(self.shape) >= 8) if multigrid is None else bool(multigrid)
        if self.periodic and use_mg:
            raise ValueError("multigrid is not available on a periodic grid")
        nl = 1
        if use_mg:
            nl = max(1, min(levels, int(np.floor(np.log2(min(self.shape) / 2.0)))))
        self.n_levels = nl
        mult = 2 ** (nl - 1)
        self.pshape = tuple(int(-(-n // mult) * mult) for n in self.shape)
        self.node_shape = self.pshape if self.periodic else tuple(n + 1 for n in self.pshape)
        self._allocated = False
        self._build_levels(st)

    def _set_precision(self, precision: str):
        cpu = ti.cfg.arch in (ti.cpu, ti.x64, ti.arm64)
        if precision == "auto":
            precision = "f64" if cpu else "f32"
        if precision == "f64" and not (cpu or ti.cfg.arch == ti.cuda):
            raise RuntimeError("float64 needs the CPU or CUDA backend (Metal has no double precision)")
        self.precision = precision
        self.fp = ti.f64 if precision == "f64" else ti.f32
        self.npdt = np.float64 if precision == "f64" else np.float32
        self.vec3 = ti.types.vector(3, self.fp)
        self.K = _kernels(self.fp)

    def _build_levels(self, st: np.ndarray):
        pad = [(0, p - n) for p, n in zip(self.pshape, self.shape)]
        stp = np.pad(st, pad)
        self.levels = []
        cur = stp
        for l in range(self.n_levels):
            ns = cur.shape if self.periodic else tuple(n + 1 for n in cur.shape)
            self.levels.append(_Level(cur, float(2 ** l), self.ke0, ns, self.fp, self.vec3, self.npdt))
            if l + 1 < self.n_levels:
                nx, ny, nz = cur.shape
                cur = cur.reshape(nx // 2, 2, ny // 2, 2, nz // 2, 2).mean(axis=(1, 3, 5))
        self._st_np = self.levels[0].st_np
        self._stiff = self.levels[0].stiff
        self._ke = self.levels[0].ke
        self._touched = [lv.touched() if not self.periodic else None for lv in self.levels]

    def update_stiffness(self, stiffness: np.ndarray):
        """Replace the element stiffness (same grid) without reallocating."""
        st = np.ascontiguousarray(stiffness, dtype=self.npdt)
        if st.shape != self.shape:
            raise ValueError("stiffness has a different shape")
        pad = [(0, p - n) for p, n in zip(self.pshape, self.shape)]
        cur = np.pad(st, pad)
        for l, lv in enumerate(self.levels):
            lv.st_np = np.ascontiguousarray(cur, dtype=self.npdt)
            lv.stiff.from_numpy(lv.st_np)
            self._touched[l] = lv.touched() if not self.periodic else None
            if l + 1 < self.n_levels:
                nx, ny, nz = cur.shape
                cur = cur.reshape(nx // 2, 2, ny // 2, 2, nz // 2, 2).mean(axis=(1, 3, 5))
        self._st_np = self.levels[0].st_np

    # -- helpers -----------------------------------------------------------
    def _vec(self):
        return ti.ndarray(self.vec3, shape=self.node_shape)

    def _free_mask(self, fixed: Optional[np.ndarray]) -> np.ndarray:
        """1.0 where a dof is free: not fixed by the caller and touching at
        least one element (a node with no stiffness around it is singular)."""
        if self.periodic:
            touched = np.zeros(self.node_shape, dtype=bool)
            solid = self._st_np > 0
            for a in (0, 1):
                for b in (0, 1):
                    for c in (0, 1):
                        touched |= np.roll(solid, (a, b, c), axis=(0, 1, 2))
        else:
            touched = self._touched[0]
        free = np.repeat(touched[..., None], 3, axis=-1).astype(self.npdt)
        if fixed is not None:
            free[np.asarray(fixed, dtype=bool)] = 0.0
        return free

    def _alloc(self):
        if self._allocated:
            return
        lv0 = self.levels[0]
        self.x, self.r, self.z, self.p, self.ap, self.b, self.xbest = (self._vec() for _ in range(7))
        self.inv, self.freev = lv0.inv, lv0.free
        self.s = ti.ndarray(self.fp, shape=(8,))
        self._allocated = True

    # -- preconditioner ----------------------------------------------------
    def _matvec(self, lv, x, y, acc_idx=7):
        self.K.matvec(lv.stiff, lv.ke, x, y, lv.free, 1 if self.periodic else 0, self.s, acc_idx)

    def _setup_levels(self, free0: np.ndarray):
        """Per-level free masks and Jacobi inverse diagonals."""
        per = 1 if self.periodic else 0
        free = free0
        for l, lv in enumerate(self.levels):
            if l > 0:
                free = free[::2, ::2, ::2] * np.repeat(self._touched[l][..., None], 3, axis=-1)
                free = np.ascontiguousarray(free, dtype=self.npdt)
            lv.free.from_numpy(free)
            self.K.diag(lv.stiff, lv.ke, lv.free, lv.inv, per)

    def _vcycle(self, l: int):
        lv = self.levels[l]
        if l == self.n_levels - 1:
            self.K.jac0(lv.inv, lv.b, lv.x, self.OMEGA)
            for _ in range(self.COARSE):
                self._matvec(lv, lv.x, lv.t)
                self.K.jac(lv.inv, lv.b, lv.t, lv.x, self.OMEGA)
            return
        nxt = self.levels[l + 1]
        self.K.jac0(lv.inv, lv.b, lv.x, self.OMEGA)
        for _ in range(self.PRE - 1):
            self._matvec(lv, lv.x, lv.t)
            self.K.jac(lv.inv, lv.b, lv.t, lv.x, self.OMEGA)
        self._matvec(lv, lv.x, lv.t)
        self.K.res(lv.b, lv.t, lv.t, lv.free)
        self.K.restrict(lv.t, nxt.b, nxt.free)
        self._vcycle(l + 1)
        self.K.prolong(nxt.x, lv.x, lv.free)
        for _ in range(self.POST):
            self._matvec(lv, lv.x, lv.t)
            self.K.jac(lv.inv, lv.b, lv.t, lv.x, self.OMEGA)

    def _precond(self):
        """z = M r."""
        if self.n_levels == 1:
            self.K.scale(self.inv, self.r, self.z)
            return
        # level 0 works directly on r (as b) and z (as x)
        lv0 = self.levels[0]
        lv0.b, lv0.x = self.r, self.z
        self._vcycle(0)

    # -- PCG ---------------------------------------------------------------
    def _refresh(self, per: int):
        """r = b - A x (the true residual), z = M r, s[2] = r.z, s[3] = r.r."""
        lv0 = self.levels[0]
        self.K.zero_at(self.s, 2)
        self.K.zero_at(self.s, 3)
        self._matvec(lv0, self.x, self.ap)
        self.K.res(self.b, self.ap, self.r, self.freev)
        self.K.dot(self.r, self.r, self.s, 3)
        self._precond()
        self.K.dot(self.r, self.z, self.s, 2)

    def _pcg(self, b_np: np.ndarray, free_np: np.ndarray, x0: Optional[np.ndarray], tol: float,
             max_iter: int, check_every: int = 10, verbose: bool = False):
        self._alloc()
        t0 = time.perf_counter()
        per = 1 if self.periodic else 0
        self._setup_levels(free_np)
        self.b.from_numpy((b_np * free_np).astype(self.npdt))
        lv0 = self.levels[0]
        if x0 is None:
            self.x.from_numpy(np.zeros(self.node_shape + (3,), self.npdt))
        else:
            self.x.from_numpy((x0 * free_np).astype(self.npdt))
        self.K.zero(self.s)
        self.K.dot(self.b, self.b, self.s, 4)
        bnorm = float(np.sqrt(self.s.to_numpy()[4])) or 1.0
        self._refresh(per)
        res, it = float(np.sqrt(self.s.to_numpy()[3])) / bnorm, 0
        self.K.copy(self.z, self.p)
        self.K.reset(self.s)                      # s0 = r.z
        refresh = 100 if self.n_levels == 1 else 25
        best, stalled, since = float("inf"), False, 0
        self.K.copy(self.x, self.xbest)
        for _attempt in range(8):
            while it < max_iter and res > tol:
                self._matvec(lv0, self.p, self.ap, 1)
                self.K.xr(self.x, self.r, self.p, self.ap, self.s)
                it += 1
                if it % refresh == 0:
                    # True residual: float32 recurrences drift on ill-conditioned problems.
                    self._refresh(per)
                    tr = float(np.sqrt(max(self.s.to_numpy()[3], 0.0))) / bnorm
                    since = 0 if (np.isfinite(tr) and tr < 0.95 * best) else since + 1
                    if since > 12:
                        res, stalled = min(best, tr), True      # no progress: float32 floor
                        if tr > best:
                            self.K.copy(self.xbest, self.x)
                        break
                    if np.isfinite(tr) and tr < best:
                        best = tr
                        self.K.copy(self.x, self.xbest)
                    elif not np.isfinite(tr) or tr > 50.0 * best:
                        self.K.copy(self.xbest, self.x)       # float32 stagnated and broke down: keep the best
                        res, stalled = best, True
                        break
                    res = tr
                else:
                    self._precond()
                    self.K.zero_at(self.s, 2)
                    self.K.dot(self.r, self.z, self.s, 2)
                    if it % check_every == 0:
                        res = float(np.sqrt(self.s.to_numpy()[3])) / bnorm
                        if verbose:
                            print(f"    pcg {it:5d}  |r|/|b| = {res:.2e}")
                        if not np.isfinite(res):
                            stalled = True
                            break
                self.K.dir(self.p, self.z, self.s)
                self.K.reset(self.s)
            if stalled:
                break
            self._refresh(per)                # the reported residual is the true one
            res = float(np.sqrt(self.s.to_numpy()[3])) / bnorm
            if res <= tol or it >= max_iter or not np.isfinite(res):
                break
            self.K.copy(self.z, self.p)
            self.K.reset(self.s)
        u = self.x.to_numpy().astype(np.float64)
        return u, it, res, time.perf_counter() - t0

    # -- public ------------------------------------------------------------
    def _pad_nodes(self, a: np.ndarray, fill=0.0):
        pads = [(0, q - n) for q, n in zip(self.node_shape, a.shape[:3])] + [(0, 0)]
        return np.pad(a, pads, constant_values=fill)

    def solve(self, force: np.ndarray, fixed: Optional[np.ndarray] = None, tol: float = 1e-4,
              max_iter: int = 20000, x0: Optional[np.ndarray] = None, verbose: bool = False) -> FEAResult:
        """Solve K u = f. ``force`` (nx+1, ny+1, nz+1, 3) in N and ``fixed``
        (same shape, bool) are what ``LoadCase.rasterise`` returns."""
        if self.periodic:
            raise ValueError("use solve_periodic for a periodic cell")
        nn = tuple(n + 1 for n in self.shape)
        f = self._pad_nodes(np.asarray(force, dtype=np.float64))
        fx = None if fixed is None else self._pad_nodes(np.asarray(fixed, dtype=bool), False)
        free = self._free_mask(fx)
        x0p = None if x0 is None else self._pad_nodes(np.asarray(x0, dtype=np.float64))
        u, it, res, dt = self._pcg(f, free, x0p, tol, max_iter, verbose=verbose)
        comp = float((f * free).ravel() @ u.ravel())
        return self._post(u, comp, it, res, dt, tol)

    def solve_periodic(self, macro_strain, tol: float = 1e-4, max_iter: int = 20000,
                       verbose: bool = False) -> FEAResult:
        """Unit-cell solve under a macroscopic strain (xx yy zz yz xz xy,
        engineering shear): the fluctuation field is periodic. Element
        strains are macro + fluctuation; ``stress`` is the total stress."""
        if not self.periodic:
            raise ValueError("build the solver with periodic=True")
        eps = np.asarray(macro_strain, dtype=np.float64).reshape(6)
        # Right-hand side: -∫ B' D eps over each element, gathered to the nodes.
        fe = np.zeros(24)
        for xi in (-_GP, _GP):
            for eta in (-_GP, _GP):
                for zeta in (-_GP, _GP):
                    B = _b_matrix(xi, eta, zeta, self.cell)
                    fe += B.T @ (self.D0 @ eps) * (self.cell ** 3 / 8.0)
        f = np.zeros(self.node_shape + (3,))
        s = self._st_np.astype(np.float64)
        for m in range(8):
            a, b, c = _corner(m)
            for d in range(3):
                f[..., d] -= np.roll(s * fe[3 * m + d], (a, b, c), axis=(0, 1, 2))
        free = self._free_mask(None)
        free[0, 0, 0, :] = 0.0                               # remove the rigid translation
        u, it, res, dt = self._pcg(f, free, None, tol, max_iter, verbose=verbose)
        return self._post(u, 0.0, it, res, dt, tol, eps_macro=eps)

    def _post(self, u: np.ndarray, compliance: float, it: int, res: float, dt: float, tol: float,
              eps_macro=None) -> FEAResult:
        self._alloc()
        per = 1 if self.periodic else 0
        shp = self.pshape
        vm_c = ti.ndarray(self.fp, shape=shp)
        vm_g = ti.ndarray(self.fp, shape=shp)
        en = ti.ndarray(self.fp, shape=shp)
        sig = ti.ndarray(self.fp, shape=shp + (6,))
        for a in (vm_c, vm_g, en, sig):
            a.fill(0.0)
        dm = ti.ndarray(self.fp, shape=(6, 6))
        dm.from_numpy(self.D0.astype(self.npdt))
        em = ti.ndarray(self.fp, shape=(6,))
        em.from_numpy(np.zeros(6, self.npdt) if eps_macro is None else eps_macro.astype(self.npdt))
        self.x.from_numpy(u.astype(self.npdt))
        ec = ti.ndarray(self.fp, shape=(9, 6, 24))
        ec.from_numpy(enhanced_strain_correction(self.nu).astype(self.npdt))
        self.K.stress(self._stiff, self.x, dm, ec, per, em, self.cell, vm_c, vm_g, en, sig)
        nx, ny, nz = self.shape
        un = nn = u if self.periodic else u[:nx + 1, :ny + 1, :nz + 1]
        crop = (slice(0, nx), slice(0, ny), slice(0, nz))
        return FEAResult(u=un, compliance=compliance, von_mises=vm_c.to_numpy()[crop],
                         von_mises_gauss_max=vm_g.to_numpy()[crop], energy_unit=en.to_numpy()[crop],
                         stress=sig.to_numpy()[crop], iterations=it, residual=res,
                         converged=bool(res <= tol * 1.0001), solve_time_s=dt,
                         solid=self._st_np[crop] > 0)

    # -- adjoint helpers (for stress-constrained optimisation) ----------------------
    def element_energy(self, u: np.ndarray) -> np.ndarray:
        """u'Ke0 u of every element for a nodal displacement field ``u``
        (nx+1, ny+1, nz+1, 3): the unit-stiffness strain energy. For two fields,
        ``u'Ke0 v = (E(u+v) - E(u) - E(v)) / 2``."""
        self._alloc()
        pad = self._pad_nodes(np.asarray(u, dtype=np.float64))
        return self._post(pad, 0.0, 0, 0.0, 0.0, 1.0).energy_unit

    def vm_adjoint_rhs(self, u: np.ndarray, coef: np.ndarray) -> np.ndarray:
        """Nodal force vector sum_e coef_e * d(vm_e)/du, vm_e the element-centre von Mises
        stress of unit stiffness; (nx+1, ny+1, nz+1, 3). The right-hand side of the stress adjoint."""
        self._alloc()
        pu = self._pad_nodes(np.asarray(u, dtype=np.float64)).astype(self.npdt)
        self.x.from_numpy(pu)
        cf = ti.ndarray(self.fp, shape=self.pshape)
        cf.from_numpy(np.pad(np.asarray(coef), [(0, p - n) for p, n in zip(self.pshape, self.shape)]).astype(self.npdt))
        dm = ti.ndarray(self.fp, shape=(6, 6))
        dm.from_numpy(self.D0.astype(self.npdt))
        fe = ti.ndarray(self.fp, shape=self.pshape + (24,))
        fe.fill(0.0)
        self.K.vm_force(self._stiff, self.x, dm, cf, self.cell, fe)
        out = ti.ndarray(self.vec3, shape=self.node_shape)
        self.K.gather(fe, out)
        nx, ny, nz = self.shape
        return out.to_numpy().astype(np.float64)[:nx + 1, :ny + 1, :nz + 1]
