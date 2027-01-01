"""Coolant channels like those in a combustion chamber's wall, solved and checked against published answers.

    python Tests/bench/validate_cooling_channels.py [laminar] [turbulent] [curved] [coiled] [throat]

laminar    straight rectangular channels, 1:1 to 8:1: friction and heat far from the entrance against the exact
           values (Shah and London's fits for walls at one temperature)
turbulent  the same in water at Reynolds number 20,000: friction against Petukhov, with Jones's equivalent
           diameter for rectangles, and heat against Gnielinski
curved     a round helical passage, whose curve drives the swirl that a throat's does: friction against White and
           Mishra-Gupta
coiled     the same passage in water at Reynolds number 20,000: friction and heat against Gnielinski's laws for coils
throat     one channel along a converging-diverging wall, narrowest at the throat, no exact answer: against a
           station-by-station estimate, and against itself on a finer mesh

Each goes through fluidform.physics.flow as a FluidForm part, but the helix as a function: at this pitch the Helix
primitive is not round (it measures along its axis, not square to the coil). All walls are at one temperature, which a chamber's are not:
this checks pressure drop and mean heat transfer, not heating from the hot-gas side.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np

from fluidform import Box, CustomSDF
from fluidform.formula import abs as fabs, max as fmax, sqrt
from fluidform.openfoam import Fluid
from fluidform.physics import flow

OIL = Fluid("oil", 1000.0, 1e-2, 0.5, 100.0)            # Prandtl number 2
WATER = Fluid()


def row(what, got, want, unit=""):
    print(f"    {what:<34}{got:>10.4g}{want:>10.4g} {unit:<8}{got / want - 1:+7.1%}", flush=True)


def said(r):
    print(f"  {r}\n    lost {r.lost:.1e}, wall layers {bool(r.mesh.layers)}\n    {'':<34}{'solved':>10}{'reference':>10}", flush=True)


def petukhov(Re):
    return (0.79 * np.log(Re) - 1.64) ** -2


def gnielinski(Re, Pr):
    f = petukhov(Re) / 8
    return f * (Re - 1000) * Pr / (1 + 12.7 * f ** 0.5 * (Pr ** (2 / 3) - 1))


def shah_f(a):
    """Darcy friction x Reynolds number, laminar, short side / long side ``a``."""
    return 96 * (1 - 1.3553 * a + 1.9467 * a**2 - 1.7012 * a**3 + 0.9564 * a**4 - 0.2537 * a**5)


def shah_nu(a):
    """Nusselt number, laminar, all four walls at one temperature."""
    return 7.541 * (1 - 2.610 * a + 4.970 * a**2 - 5.119 * a**3 + 2.702 * a**4 - 0.548 * a**5)


def straight(ratio, fluid, Re, long, across, between):
    """A 1 mm wide channel ``ratio`` mm high along y; friction and Nusselt number between two stations (in diameters)."""
    w, h = 1.0, float(ratio)
    D = 2 * w * h / (w + h)
    L = long * D
    part = Box((0, 0, 0), (w, L / 2 / 0.98, h / 2 + 0.5))
    part.subtraction(Box((0, 0, 0), (w / 2, L, h / 2)))
    U = Re * fluid.mu / fluid.rho / (D * 1e-3)
    r = flow.analyse(part, U, along="y", fluid=fluid, across=across)
    a, b = (r.at(-L / 2 + s * D) for s in between)
    dx = between[1] - between[0]
    f = (a["p"] - b["p"]) / dx / (0.5 * fluid.rho * U * U)
    Nu = np.log((1 - a["warm"]) / (1 - b["warm"])) * Re * fluid.mu * fluid.cp / fluid.k / 4 / dx
    return r, f, Nu, a["area"] * 1e6


def laminar():
    print("\nlaminar rectangular channels, Reynolds number 50")
    for ratio in (1, 2, 4, 8):
        for across in (16, 24):
            print(f"  -- {ratio}:1, across={across}")
            r, f, Nu, A = straight(ratio, OIL, 50, 14, across, (7, 12))
            said(r)
            row("friction x Re", f * 50, shah_f(1 / ratio)), row("Nusselt number", Nu, shah_nu(1 / ratio)), row("area", A, ratio, "mm2")


def turbulent():
    Re, Pr = 2e4, WATER.mu * WATER.cp / WATER.k
    print("\nturbulent rectangular channels, water, Reynolds number 20,000")
    for ratio in (1, 2, 4, 8):
        print(f"  -- {ratio}:1")
        r, f, Nu, A = straight(ratio, WATER, Re, 40, 16, (24, 36))
        said(r)
        row("friction (Petukhov, Jones)", f, petukhov(Re * 64 / shah_f(1 / ratio)))
        row("friction (Petukhov, plain)", f, petukhov(Re)), row("Nusselt number (Gnielinski)", Nu, gnielinski(Re, Pr))


def helix(R, b, rad):
    """Metal round an exactly round passage of radius ``rad`` about the helix (R cos t, b t, R sin t)."""
    def sdf(p):
        r, phi, y = np.hypot(p[:, 0], p[:, 2]), np.arctan2(p[:, 2], p[:, 0]), p[:, 1]
        far = lambda t: R * R + r * r - 2 * R * r * np.cos(t - phi) + (b * t - y) ** 2
        tries = y / b + np.linspace(-np.pi, np.pi, 25)[:, None]
        t = tries[far(tries).argmin(0), np.arange(len(p))]
        for _ in range(6):
            bend = R * r * np.cos(t - phi) + b * b
            t -= np.clip((R * r * np.sin(t - phi) + b * (b * t - y)) / np.where(np.abs(bend) < 1e-3, 1e-3, np.abs(bend)), -0.2, 0.2)
        return rad - np.sqrt(np.maximum(far(t), 0))
    return sdf


def curved():
    print("\nhelical passage: radius 1 mm, coil radius 5 mm, 45 degree lead")
    R, rad, b, L = 5.0, 1.0, 5.0, 44.0
    k = R / (R**2 + b**2)
    for Re in (100, 400):
        for across in (16, 24):
            print(f"  -- Re {Re}, across={across}")
            mean = Re * OIL.mu / OIL.rho / 2e-3
            r = flow.analyse(helix(R, b, rad), mdot=OIL.rho * mean * np.pi * 1e-6, along="y", fluid=OIL, across=across,
                             box=((-6.5, -L / 2, -6.5), (6.5, L / 2, 6.5)))
            one, two = r.at(4), r.at(18)
            f = (one["p"] - two["p"]) / (14 * 2**0.5) * 2 / (0.5 * OIL.rho * mean**2)
            De = Re * (rad * k) ** 0.5
            said(r)
            print(f"    Dean number {De:.0f}; straight pipe {64 / Re:.4g}")
            row("friction (White)", f, 64 / Re / (1 - (1 - (11.6 / De) ** 0.45) ** 2.2))
            row("friction (Mishra-Gupta)", f, 64 / Re * (1 + 0.033 * np.log10(De) ** 4))
            row("area across y", one["area"] * 1e6, np.pi * 2**0.5, "mm2")


def coiled(meshes=(16, 24)):
    """The same helix, longer, with water at Reynolds number 20,000: past 14 diameters from the inlet, where the flow has developed."""
    print("\nhelical passage, turbulent: radius 1 mm, coil radius 5 mm, 45 degree lead, water, Reynolds number 20,000")
    Re, Pr, L, bend = 2e4, WATER.mu * WATER.cp / WATER.k, 50.0, 0.1                # bend: pipe's radius to the bend's own
    mean = Re * WATER.mu / WATER.rho / 2e-3
    g = (0.3164 * Re**-0.25 + 0.03 * bend**0.5) / 8
    for across in meshes:
        print(f"  -- across={across}")
        r = flow.analyse(helix(5.0, 5.0, 1.0), mdot=WATER.rho * mean * np.pi * 1e-6, along="y", fluid=WATER, across=across,
                         box=((-6.5, -L / 2, -6.5), (6.5, L / 2, 6.5)))
        one, two = (r.at(-L / 2 + n * 2**0.5) for n in (14, 32))
        said(r)
        row("friction (Gnielinski, coils)", (one["p"] - two["p"]) / 18 / (0.5 * WATER.rho * mean**2), 8 * g)
        row("friction (Ito)", (one["p"] - two["p"]) / 18 / (0.5 * WATER.rho * mean**2), 0.304 * Re**-0.25 + 0.029 * bend**0.5)
        row("Nusselt number (Gnielinski, coils)", np.log((1 - one["warm"]) / (1 - two["warm"])) * Re * Pr / 4 / 18,
            g * Re * Pr / (1 + 12.7 * g**0.5 * (Pr ** (2 / 3) - 1)))


class ThroatChannel(CustomSDF):
    """A channel along y following z = t (sqrt(y^2 + (R t)^2) - R t): slope t far out, radius of curvature R at the throat.
    1 mm wide; ``tall`` far from the throat and ``low`` in it."""
    THREAD_SAFE = True

    def __init__(self, R=12.0, t=0.5, tall=4.0, low=2.0, reach=8.0, long=80.0, **kw):
        super().__init__(**kw)
        self.R, self.t, self.tall, self.low, self.reach, self.long = R, t, tall, low, reach, long

    def sdf_params(self):
        return (self.R * self.t, self.t, self.tall, self.low, self.reach, self.long / 2)

    def shape(self, y):
        """Middle, slope and height (square to the path) at ``y``."""
        a, t, tall, low, reach = self.sdf_params()[:5]
        s = np.sqrt(y * y + a * a)
        return t * (s - a), t * y / s, low + (tall - low) * y * y / (y * y + reach**2)

    def sdf_formula(self, p, k):
        s = sqrt(p.y * p.y + k[0] * k[0])
        slope = k[1] * p.y / s
        high = k[3] + (k[2] - k[3]) * p.y * p.y / (p.y * p.y + k[4] * k[4])
        d = fabs(p.z - k[1] * (s - k[0])) / sqrt(1.0 + slope * slope) - 0.5 * high
        return fmax(fmax(d, fabs(p.x) - 0.5), fabs(p.y) - k[5])

    def sdf_bounds(self):
        top = self.t * self.long / 2 + self.tall
        return (-0.5, -self.long / 2, -self.tall), (0.5, self.long / 2, top)


def throat_part(L=60.0):
    part = Box((0, 0, 5.0), (1.0, L / 2 / 0.98, 10.0), color=(0.72, 0.45, 0.30))
    channel = ThroatChannel()
    part.subtraction(channel)
    return part, channel


def throat():
    print("\nchannel along a converging-diverging wall: 1 mm wide, 4 mm high, 2 mm at the throat, water")
    part, ch = throat_part()
    y = np.linspace(-30, 30, 6001)
    _, slope, h = ch.shape(y)
    ds, mdot = np.sqrt(1 + slope**2), 0.02
    A, D = h * 1e-6, 2 * h / (1 + h) * 1e-3
    u = mdot / WATER.rho / A
    Re = WATER.rho * u * D / WATER.mu
    grad = petukhov(Re * 64 / shah_f(1 / h)) / D * 0.5 * WATER.rho * u**2 * ds * 1e-3
    film = gnielinski(Re, WATER.mu * WATER.cp / WATER.k) * WATER.k / D
    wall = 2 * (1 + h) * ds
    cum = lambda v: np.r_[0, np.cumsum(0.5 * (v[1:] + v[:-1]) * np.diff(y))]
    fric, ntu = cum(grad), cum(film * wall * 1e-6) / (mdot * WATER.cp)
    still = 0.5 * WATER.rho * u**2
    print(f"  {u.min():.1f} to {u.max():.1f} m/s, Reynolds number {Re.min():.0f} to {Re.max():.0f}")
    for across in (12, 16, 22):
        print(f"  -- across={across}")
        r = flow.analyse(part, mdot=mdot, along="y", fluid=WATER, across=across)
        said(r)
        s = {q: r.at(q) for q in (-20, 0, 20)}
        i = {q: int(np.argmin(np.abs(y - q))) for q in s}
        drop = lambda a, b: (fric[i[b]] - fric[i[a]] + still[i[b]] - still[i[a]]) / 1e3
        row("pressure, -20 mm to throat", (s[-20]["p"] - s[0]["p"]) / 1e3, drop(-20, 0), "kPa")
        row("pressure, -20 to +20 mm", (s[-20]["p"] - s[20]["p"]) / 1e3, drop(-20, 20), "kPa")
        got = lambda a, b: np.log((1 - s[a]["warm"]) / (1 - s[b]["warm"]))
        row("heat units, -20 mm to throat", got(-20, 0), ntu[i[0]] - ntu[i[-20]])
        row("heat units, throat to +20 mm", got(0, 20), ntu[i[20]] - ntu[i[0]])
    return part, r


if __name__ == "__main__":
    for name in sys.argv[1:] or ("laminar", "turbulent", "curved", "coiled", "throat"):
        {"laminar": laminar, "turbulent": turbulent, "curved": curved, "coiled": coiled, "throat": throat}[name]()
