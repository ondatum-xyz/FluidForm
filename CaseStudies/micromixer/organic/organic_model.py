"""Model of a two-fluid micromixer with two organic branching trees of round tubes (Hagen-Poiseuille resistance).

The chip is one etch depth ``H`` everywhere, so a design is its channel
widths. Fluid A and fluid B (different viscosities) are driven from one shared
inlet pressure, each through a planar binary tree of ``K`` forks into
``N = 2**K`` leaf channels. The leaves interleave across the mixing channel,
so the two fluids enter as ``N`` thin lamellae side by side and mix by
diffusion across them.

Three pieces of physics, all closed-form:

* hydraulic resistance of a rectangular channel (exact series, not the
  parallel-plate or Shah-London shortcuts);
* the flow split between the two trees, which at a shared pressure is the
  inverse ratio of their resistances (so viscosity sets the delivered ratio);
* diffusive mixing of a periodic lamella pair, by Fourier series.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import brentq

H = 100e-6                 # etch depth, m (the "2.5D" constant)
ANGLE = math.radians(45.0)  # fork half-angle from the tree axis
L_STEM = 3.0e-3            # straight stem from the port to the first fork, m
L_LEAF = 1.5e-3            # straight leaf channels before they meet, m
L_MIX = 30.0e-3            # the plain straight mixing channel the first design used, m
TAPER_MAX = math.radians(30.0)   # steepest half-angle of the focusing taper
WALL = 40e-6               # minimum wall between channels, m
PORT_MARGIN = 0.9e-3       # from the end of the mixing section to B's port, m
W_MIN, W_MAX = 40e-6, 1000e-6
D0 = 1.0e-9                # solute diffusivity at 1 mPa s, m^2/s (Stokes-Einstein: D ~ 1/mu)


# ── Hydraulics ───────────────────────────────────────────────────────────────

def tube_resistance(d, length, mu):
    """Hagen-Poiseuille resistance (Pa s / m^3) of a round tube of diameter d: 128 mu L / (pi d^4)."""
    return 128.0 * mu * length / (math.pi * np.asarray(d, float) ** 4)


def resistance(w, length, mu, h=H):
    """Hydraulic resistance (Pa s / m^3) of a w x h rectangular channel.

    R = 12 mu L / (a^3 b [1 - (192 a / pi^5 b) sum_odd tanh(n pi b / 2a) / n^5]),
    a = the shorter side, b = the longer. Exact for laminar flow; the series
    converges in a few terms.
    """
    w = np.asarray(w, float)
    a, b = np.minimum(w, h), np.maximum(w, h)
    s = sum(np.tanh(n * math.pi * b / (2 * a)) / n ** 5 for n in (1, 3, 5, 7, 9))
    return 12.0 * mu * length / (a ** 3 * b * (1.0 - 192.0 * a / (math.pi ** 5 * b) * s))


def mix_viscosity(mu_a, mu_b, f):
    """Viscosity of the mixed stream (Arrhenius log-mixing by volume fraction)."""
    return math.exp(f * math.log(mu_a) + (1.0 - f) * math.log(mu_b))


# ── Planar tree ──────────────────────────────────────────────────────────────

@dataclass
class Tree:
    """One distributor. ``widths`` = [stem, level 0 ... level K-1]; the last
    level's branches continue straight as the leaves, so level K-1's width is
    the leaf width."""
    K: int
    span: float                      # width the leaves cover across the mixing channel
    widths: np.ndarray
    mu: float
    stem: float = L_STEM             # straight stem from the port to the first fork

    @property
    def leaves(self): return 2 ** self.K

    def level_geometry(self):
        """(count, length) of the segments at each level 0..K-1."""
        out = []
        for k in range(self.K):
            dv = self.span / 2 ** (k + 2)
            out.append((2 ** (k + 1), math.hypot(dv / math.tan(ANGLE), dv)))
        return out

    def segments(self):
        """(width, length, count) of every segment class, stem to leaves."""
        seg = [(self.widths[0], self.stem, 1)]
        for k, (n, L) in enumerate(self.level_geometry()):
            seg.append((self.widths[1 + k], L, n))
        seg.append((self.widths[-1], L_LEAF, self.leaves))
        return seg

    def resistance(self):
        return sum(tube_resistance(w, L, self.mu) / n for w, L, n in self.segments())

    def volume(self):
        return sum(math.pi / 4.0 * w * w * L * n for w, L, n in self.segments())

    def clearance(self):
        """Smallest wall between sibling branches at each fork level."""
        return np.array([2.0 * self.span / 2 ** (k + 2) - self.widths[1 + k] for k in range(self.K)])


# ── Device ───────────────────────────────────────────────────────────────────

@dataclass
class Spec:
    mu_a: float = 1.2e-3         # fluid A (sample), Pa s
    mu_b: float = 4.0e-3         # fluid B (reagent), Pa s
    ratio: float = 1.0 / 3.0     # wanted volumes, A : B
    V_budget_ul: float = 5.0     # most priming volume (both trees + mixing channel) to spend, uL
    q_ul_min: float = 30.0       # total flow wanted, uL/min
    mix_target: float = 0.99     # mixing index to reach by the end of the mixing section
    L_budget_mm: float = 8.0     # longest mixing section (taper + straight) allowed, mm
    W_max_mm: float = 2.5        # widest the chip may be where the leaves meet, mm

    @property
    def f(self): return self.ratio / (1.0 + self.ratio)       # A's share of the flow


@dataclass
class Design:
    spec: Spec
    K: int
    lam: float                    # lamella pair period (one A + one B leaf), m
    wa: np.ndarray
    wb: np.ndarray
    Wn: float = None              # narrow width the mixing channel is focused down to (None: no taper)
    Lt: float = 0.0               # taper length
    Ls: float = L_MIX             # straight length after the taper
    tree_a: Tree = field(init=False)
    tree_b: Tree = field(init=False)

    def __post_init__(self):
        span = self.lam * 2 ** self.K
        self.tree_a = Tree(self.K, span, np.asarray(self.wa, float), self.spec.mu_a)
        self.tree_b = Tree(self.K, span, np.asarray(self.wb, float), self.spec.mu_b)
        # both trunks enter from the left, A in the lower layer and B in the upper, so the stems are the same length
        self.tree_b.stem = L_STEM

    @property
    def W_mix(self): return self.lam * 2 ** self.K

    @property
    def W_narrow(self): return self.W_mix if self.Wn is None else self.Wn

    @property
    def L_total(self): return self.Lt + self.Ls

    def slices(self, n=40):
        """The mixing section as (width, length) slices: a linear taper from W_mix to W_narrow, then straight."""
        out = []
        if self.Lt > 0 and self.Wn is not None:
            xs = np.linspace(0.0, self.Lt, n + 1)
            ws = self.W_mix + (self.W_narrow - self.W_mix) * 0.5 * (xs[1:] + xs[:-1]) / self.Lt
            out += [(w, self.Lt / n) for w in ws]
        out.append((self.W_narrow, self.Ls))
        return out

    def R_mix(self):
        mu = mix_viscosity(self.spec.mu_a, self.spec.mu_b, self.spec.f)
        return sum(resistance(w, L, mu) for w, L in self.slices())

    def mix_volume(self):
        return sum(w * H * L for w, L in self.slices())

    def mix_integral(self, x=None):
        """I = integral of dx / W(x) over the mixing section (to distance x if given). Stripes of period
        lam * W(x)/W_mix thin as the channel narrows, so what sets the mixing is this integral, not the length."""
        Wm, Wn = self.W_mix, self.W_narrow
        Lt = self.Lt if self.Wn is not None else 0.0
        x = self.L_total if x is None else x
        xt = min(x, Lt)
        i = 0.0
        if xt > 0:
            w_end = Wm + (Wn - Wm) * xt / Lt
            i += xt / Wm if abs(Wm - Wn) < 1e-12 else (Lt / (Wm - Wn)) * math.log(Wm / w_end)
        if x > Lt:
            i += (x - Lt) / Wn
        return i

    def width_at(self, x):
        if self.Wn is not None and self.Lt > 0 and x < self.Lt:
            return self.W_mix + (self.W_narrow - self.W_mix) * x / self.Lt
        return self.W_narrow

    def flows(self, P=None):
        """Q_a, Q_b, Q_total (m^3/s) when both inlets sit at the same pressure ``P``
        (default: the pressure this design needs to pass the wanted flow)."""
        Ra, Rb = self.tree_a.resistance(), self.tree_b.resistance()
        Rm = self.R_mix()
        if P is None:
            P = self.pressure_needed()
        q = P / (Rm + 1.0 / (1.0 / Ra + 1.0 / Rb))
        pj = q * Rm
        qa, qb = (P - pj) / Ra, (P - pj) / Rb
        return qa, qb, qa + qb

    @property
    def q_wanted(self): return self.spec.q_ul_min * 1e-9 / 60.0

    def pressure_needed(self):
        """Shared pressure at which this design passes the wanted total flow."""
        Ra, Rb = self.tree_a.resistance(), self.tree_b.resistance()
        return self.q_wanted * (self.R_mix() + 1.0 / (1.0 / Ra + 1.0 / Rb))

    def delivered_ratio(self):
        qa, qb, _ = self.flows()
        return qa / qb

    def volume(self):
        """Priming volume of both trees plus the mixing channel, m^3."""
        return self.tree_a.volume() + self.tree_b.volume() + self.mix_volume()

    def mixing(self, P=None):
        """(time the mixing needs, equivalent time the section gives), s. For a straight channel the second is
        the residence time; in a taper it is W_mix^2 H I / Q, the time a straight W_mix channel would need to
        give the same diffusion across the stripes."""
        qa, qb, q = self.flows(P)
        f = qa / q
        D = D0 * 1e-3 / mix_viscosity(self.spec.mu_a, self.spec.mu_b, f)
        t_need = mixing_time(f, self.lam, D, self.spec.mix_target)
        t_eq = self.W_mix ** 2 * H * self.mix_integral() / q
        return t_need, t_eq


# ── Diffusive mixing of a lamella pair ───────────────────────────────────────

def intensity(f, lam, D, t, nterms=200):
    """Remaining segregation sigma(t)/sigma(0) for a periodic pair: width f*lam of A
    (c = 1) beside (1-f)*lam of B (c = 0), no flux between periods."""
    n = np.arange(1, nterms + 1)
    var = np.sum(2.0 * np.sin(n * math.pi * f) ** 2 / (n * math.pi) ** 2
                 * np.exp(-8.0 * math.pi ** 2 * n ** 2 * D * t / lam ** 2))
    return math.sqrt(max(var, 0.0) / (f * (1.0 - f)))


def mixing_time(f, lam, D, target=0.95):
    """Time for the mixing index 1 - sigma/sigma0 to reach ``target``."""
    g = lambda t: 1.0 - intensity(f, lam, D, t) - target
    hi = lam ** 2 / D
    while g(hi) < 0:
        hi *= 2
    return brentq(g, 1e-12, hi, xtol=1e-12)


def concentration(f, lam, D, y, t, nterms=200):
    """Fluid-A fraction at transverse offset ``y`` (0 = centre of an A lamella)."""
    n = np.arange(1, nterms + 1)[:, None]
    return f + np.sum(2.0 / (n * math.pi) * np.sin(n * math.pi * f)
                      * np.cos(2 * math.pi * n * y / lam) * np.exp(-4 * math.pi ** 2 * n ** 2 * D * t / lam ** 2), axis=0)
