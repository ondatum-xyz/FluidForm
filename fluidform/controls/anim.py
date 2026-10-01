"""Time-based animation for the controls panel.

Every animated quantity is a critically damped spring stepped with the
exact closed-form solution, so motion depends only on elapsed wall time:
a 250 ms expand takes 250 ms at 240 fps or 8 fps, and a retarget mid-flight
keeps its velocity instead of snapping (no easing-curve restarts).
"""

import math


class Spring:
    __slots__ = ("x", "v", "target", "t", "omega", "eps")

    def __init__(self, x: float, omega: float, eps: float = 0.002):
        self.x = float(x)
        self.v = 0.0
        self.target = float(x)
        self.t = None
        self.omega = omega
        self.eps = eps  # settle threshold, in the spring's own units

    @property
    def at_rest(self) -> bool:
        return self.v == 0.0 and self.x == self.target

    def step(self, target: float, now: float) -> float:
        target = float(target)
        if self.at_rest:
            if target == self.x:
                self.t = now
                return self.x
            # Starting from rest: the previous step may be arbitrarily old
            # (the panel stops redrawing when idle), so begin the motion now
            # instead of integrating over the idle gap and arriving instantly.
            self.t = now - 1.0 / 120.0
        dt = max(0.0, min(now - (self.t if self.t is not None else now), 0.25))
        self.t = now
        self.target = target
        w = self.omega
        y = self.x - target
        c = self.v + w * y
        e = math.exp(-w * dt)
        y_new = (y + c * dt) * e
        self.v = (c - w * (y + c * dt)) * e
        self.x = target + y_new
        if abs(y_new) < self.eps and abs(self.v) < self.eps * 10.0:
            self.x, self.v = target, 0.0
        return self.x


class Animator:
    """Keyed springs; ``active`` reports whether anything moved this pass."""

    def __init__(self):
        self._springs = {}
        self.active = False

    def begin(self):
        self.active = False

    def value(self, key, target: float, now: float, omega: float,
              eps: float = 0.002, snap: bool = False) -> float:
        """Step spring ``key`` toward ``target``; pass ``eps=0.2`` for pixels."""
        s = self._springs.get(key)
        if s is None or snap:
            s = self._springs[key] = Spring(target, omega, eps)
            s.t = now
            return s.x
        s.omega = omega
        x = s.step(target, now)
        if not s.at_rest:
            self.active = True
        return x

    def peek(self, key, default=None):
        s = self._springs.get(key)
        return default if s is None else s.x

    def prune(self, keep):
        """Drop springs not touched this pass (widgets that disappeared)."""
        for k in [k for k in self._springs if k not in keep]:
            del self._springs[k]
