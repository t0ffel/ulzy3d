"""RollerBearing: flat print-in-place roller bearing (manifold3d)."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from manifold3d import CrossSection, Manifold, OpType

from .base import Joint
from ..limits import DEFAULT_LIMITS, PrintLimits

HIT = 1e-3      # mm^3, overlap that counts as a collision


@dataclass(frozen=True)
class RollerBearing(Joint):
    """Two races round a ring of rollers, axis along z, printed flat with no cage.

    The rollers are fat in the middle and run in a groove in either race, so the races cannot
    leave each other along the axis. The rollers nearly fill the ring: however they bunch up,
    there are some on every side.
    """
    height: float = 8.0
    n_rollers: int = 18
    r_mid: float = 2.9              # roller radius at its middle ...
    r_end: float = 1.8              # ... and at its ends
    end: float = 1.6                # height of either straight end: rollers that widen lower down
                                    #   (1.0) look top-heavy to the slicer, which wants support
    flank: float = 1.2              # height of the slope from end to middle
    gap: float = 0.3                # roller to race, radially
    between: float = 0.4            # roller to roller
    wall: float = 2.25              # thinnest wall of either race
    foot: float = 0.3               # the first layers' edges along the gaps are drawn back this
                                    #   much, so that squashed first layers do not weld
    max_play: float = 1.0           # most the races may shift along the axis
    segments: int = 160

    @property
    def pitch_r(self) -> float:
        """Radius of the circle through the rollers' axes."""
        return float((2 * self.r_mid + self.between) / (2 * np.sin(np.pi / self.n_rollers)))

    @property
    def bore_r(self) -> float:
        """Radius of the hole through the inner race."""
        return self.pitch_r - self.r_mid - self.gap - self.wall

    @property
    def outer_r(self) -> float:
        return self.pitch_r + self.r_mid + self.gap + self.wall

    @property
    def flank_deg(self) -> float:
        """Overhang of the flanks, deg from vertical."""
        return float(np.degrees(np.arctan2(self.r_mid - self.r_end, self.flank)))

    @property
    def widest_deg(self) -> float:
        """Angle between two neighbouring rollers' axes when all the others are pushed together."""
        touching = 2 * np.degrees(np.arcsin(self.r_mid / self.pitch_r))
        return float(360 - (self.n_rollers - 1) * touching)

    # ---------------------------------------------------------- geometry

    def _side(self, gap: float, foot: float) -> list[tuple[float, float]]:
        """(distance from the roller's axis, z), bed to top."""
        h, mid = self.height, self.end + self.flank
        return [(r + gap, z) for r, z in [
            (self.r_end + foot, 0), (self.r_end, self.foot), (self.r_end, self.end),
            (self.r_mid, mid), (self.r_mid, h - mid), (self.r_end, h - self.end), (self.r_end, h)]]

    def build(self) -> tuple[Manifold, Manifold, list[Manifold]]:
        """(inner race, outer race, rollers), standing on z = 0 about the z axis."""
        p, h = self.pitch_r, self.height
        side = self._side(self.gap, self.foot)
        inner = [(self.bore_r, 0), *[(p - d, z) for d, z in side], (self.bore_r, h)]
        outer = [(self.outer_r, h), *[(p + d, z) for d, z in side[::-1]], (self.outer_r, 0)]
        roller = Manifold.revolve(
            CrossSection([[(0, 0), *self._side(0.0, -self.foot), (0, h)]]), 64)
        step = 360 / self.n_rollers
        return (Manifold.revolve(CrossSection([inner]), self.segments),
                Manifold.revolve(CrossSection([outer]), self.segments),
                [roller.translate((p, 0, 0)).rotate((0, 0, k * step))
                 for k in range(self.n_rollers)])

    # ------------------------------------------------------ verification

    def check_invariants(self, limits: PrintLimits = DEFAULT_LIMITS) -> list[str]:
        errs = []
        across = self.gap * np.cos(np.radians(self.flank_deg))
        if across < limits.min_gap - 1e-6:
            errs.append(f"gap {across:.2f} mm across the flanks < min_gap {limits.min_gap:.2f} mm")
        if self.between < limits.min_gap - 1e-6:
            errs.append(f"rollers {self.between:.2f} mm apart < min_gap {limits.min_gap:.2f} mm")
        if self.wall < limits.min_xy_wall - 1e-6:
            errs.append(f"race wall {self.wall:.2f} mm < min_xy_wall {limits.min_xy_wall:.2f} mm")
        if self.bore_r <= 0:
            errs.append("no room for the inner race: more or fatter rollers needed")
        if self.flank_deg > limits.max_slope_deg:
            errs.append(f"flanks overhang {self.flank_deg:.0f} deg > {limits.max_slope_deg:.0f} deg")
        if 2 * (self.end + self.flank) >= self.height:
            errs.append("ends and flanks leave the rollers no middle to roll on")
        if 2 * (self.r_end - self.foot) < limits.min_bed_contact:
            errs.append("rollers' feet too small to stick to the bed")
        if self.r_mid - self.r_end <= 2 * self.gap:
            errs.append(f"rollers {self.r_mid - self.r_end:.2f} mm fatter in the middle do not "
                        f"catch: the gaps on both sides add up to {2 * self.gap:.2f} mm")
        if self.widest_deg > 90:
            errs.append(f"rollers can bunch up and leave {self.widest_deg:.0f} deg without any")
        return errs

    def _escape(self, inner: Manifold, outer: Manifold, roller: Manifold, way: int,
                push_race: bool) -> float | None:
        """How far the inner race (or else the roller alone) goes along the axis before it is
        stopped, to 0.1 mm, None if never. The roller, at angle 0, dodges as well as it can."""
        slack = np.linspace(-2 * self.gap, 2 * self.gap, 9)
        for d in np.arange(0.1, self.height, 0.1):
            race = inner.translate((0, 0, way * d)) if push_race else inner
            shares = np.linspace(0, 1, 9) if push_race else [1.0]
            if not any((r ^ race).volume() < HIT and (r ^ outer).volume() < HIT
                       for f in shares for x in slack
                       for r in [roller.translate((x, 0, way * d * f))]):
                return float(d)
        return None

    def check_mechanics(self, inner: Manifold, outer: Manifold, rollers: Sequence[Manifold], *,
                        limits: PrintLimits = DEFAULT_LIMITS) -> list[str]:
        """outer: the outer race with whatever is built onto it."""
        if len(rollers) != self.n_rollers:
            return [f"expected {self.n_rollers} rollers, got {len(rollers)}"]
        errs = []
        named = {"inner race": inner, "outer race": outer,
                 **{f"roller {k}": r for k, r in enumerate(rollers)}}
        errs += [f"{n} is in pieces or empty" for n, m in named.items() if len(m.decompose()) != 1]

        def near(a, b):
            g = named[a].min_gap(named[b], 1.0)
            if g >= limits.min_gap - 1e-3:
                return []
            return [f"{a} to {b}: {g:.2f} mm < {limits.min_gap:.2f} mm"]

        errs += near("inner race", "outer race")
        for k in range(self.n_rollers):
            errs += near(f"roller {k}", "inner race") + near(f"roller {k}", "outer race")
            errs += near(f"roller {k}", f"roller {(k + 1) % self.n_rollers}")

        still = Manifold.batch_boolean([inner, *rollers], OpType.Add)
        for deg in np.arange(5.0, 360.0, 5.0):
            if (outer.rotate((0, 0, deg)) ^ still).volume() > HIT:
                errs.append(f"outer race jams when turned {deg:.0f} deg")
                break

        for way, name in ((1, "up"), (-1, "down")):
            play = self._escape(inner, outer, rollers[0], way, push_race=True)
            if play is None:
                errs.append(f"inner race falls out {name}")
            elif play > self.max_play:
                errs.append(f"inner race slides {play:.1f} mm {name} > {self.max_play:.1f} mm")
            if self._escape(inner, outer, rollers[0], way, push_race=False) is None:
                errs.append(f"rollers fall out {name}")
        return errs
