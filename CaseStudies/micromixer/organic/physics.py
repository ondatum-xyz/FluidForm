"""Closed-form pieces shared by the micromixer designs: duct resistance, mixed-fluid viscosity,
and diffusive mixing of a striped stream (Fourier series)."""
import math
import numpy as np
from scipy.optimize import brentq

H = 100e-6        # etch depth, m (the "2.5D" constant)
D0 = 1.0e-9       # solute diffusivity at 1 mPa s, m^2/s (Stokes-Einstein: D ~ 1/mu)
W_MIN, W_MAX = 40e-6, 1000e-6
WALL = 40e-6


def resistance(w, length, mu, h=H):
    """Hydraulic resistance (Pa s / m^3) of a w x h rectangular channel: the exact series
    R = 12 mu L / (a^3 b [1 - (192 a / pi^5 b) sum_odd tanh(n pi b / 2a) / n^5]), a = shorter side, b = longer."""
    w = np.asarray(w, float)
    a, b = np.minimum(w, h), np.maximum(w, h)
    s = sum(np.tanh(n * math.pi * b / (2 * a)) / n ** 5 for n in (1, 3, 5, 7, 9))
    return 12.0 * mu * length / (a ** 3 * b * (1.0 - 192.0 * a / (math.pi ** 5 * b) * s))


def mix_viscosity(mu_a, mu_b, f):
    """Viscosity of the mixed stream (Arrhenius log-mixing by volume fraction)."""
    return math.exp(f * math.log(mu_a) + (1.0 - f) * math.log(mu_b))


def intensity(f, period, D, t, nterms=200):
    """Remaining segregation sigma(t)/sigma(0) of a stripe pattern of the given period: width f*period of A
    (c = 1) in the middle, B (c = 0) either side, no flux across the cell edges."""
    n = np.arange(1, nterms + 1)
    var = np.sum(2.0 * np.sin(n * math.pi * f) ** 2 / (n * math.pi) ** 2
                 * np.exp(-8.0 * math.pi ** 2 * n ** 2 * D * t / period ** 2))
    return math.sqrt(max(var, 0.0) / (f * (1.0 - f)))


def mixing_time(f, period, D, target=0.99):
    """Time for the mixing index 1 - sigma/sigma0 to reach ``target``."""
    g = lambda t: 1.0 - intensity(f, period, D, t) - target
    hi = period ** 2 / D
    while g(hi) < 0:
        hi *= 2
    return brentq(g, 1e-12, hi, xtol=1e-12)
