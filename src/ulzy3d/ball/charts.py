"""Charts: how a sign drawn flat is laid on the sphere's top, and how high each radius of it
is seen there."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

import numpy as np


def _seen(r, R: float, k: float):
    """Height whose twist each radius is turned back by: the ball's top, sqrt(R^2 - r^2),
    until it falls `k` mm per mm; from there on, a straight line as steep. Undoing the
    whole fall near the rim would shear the strips there thin. So the top view is exact
    out to that radius, and a little turned beyond it, where the ball is seen aslant."""
    r = np.asarray(r, float)
    r_k = R * k / math.sqrt(1 + k * k)
    top = np.sqrt(np.clip(R * R - r * r, 0, None))
    return np.where(r <= r_k, top, math.sqrt(R * R - r_k * r_k) - k * (r - r_k))


class Chart(Protocol):
    def radial(self, r: np.ndarray, edge: float, R: float) -> np.ndarray:
        """mm from the axis on the sign -> mm in the section; `edge` stays where it is."""
        ...

    def seen(self, r: np.ndarray, R: float) -> np.ndarray:
        """Height on a ball of radius R each section radius r is seen at."""
        ...


@dataclass(frozen=True)
class Orthographic:
    """Straight down: the sign as drawn. steep: the steepest the top may fall, per mm out,
    where it is undone."""
    steep: float = 1.0

    def radial(self, r, edge: float, R: float):
        return r

    def seen(self, r, R: float):
        return _seen(r, R, self.steep)


@dataclass(frozen=True)
class Stereographic:
    """From the bottom pole of a sphere of radius R' that meets the ball at the sign's edge:
    angles kept, the middle drawn smaller, out to the edge, which stays."""
    steep: float = 1.0

    def radial(self, r, edge: float, R: float):
        r = np.asarray(r, float)
        theta_e = math.asin(edge / R)
        R_ = edge / (2 * math.tan(theta_e / 2))
        return R * np.sin(2 * np.arctan(r / (2 * R_)))

    def seen(self, r, R: float):
        return _seen(r, R, self.steep)
