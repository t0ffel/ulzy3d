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

    The rollers are hourglasses: a ridge round either race runs in their waists, so the races
    cannot leave each other along the axis. Whichever way up, a roller hangs on the ridges by its
    upper end, its weight below. (Barrels in grooves stand on their lower slope instead, top-heavy:
    printed, they fell over along the ring.) The rollers nearly fill the ring: however they bunch
    up, there are some on every side.

    With flank 0 the rollers are 8s: the waist a flat-sided groove riding on a flat rail, `lip`
    above and below it. Sloped flanks slide past each other as a roller leans along the ring;
    flat ones meet, and hold it within a few degrees. The steps overhang flat, so they are short.
    """
    height: float = 8.0
    n_rollers: int = 18
    r_mid: float = 1.8              # roller radius at its waist ...
    r_end: float = 2.9              # ... and at its ends
    end: float = 1.6                # height of either straight end
    flank: float = 1.2              # height of the slope from end to waist
    gap: float = 0.3                # roller to race, radially
    lip: float = 0.0                # roller to race, along the axis, where the waist begins: with
                                    #   flank 0 the waist is a flat-sided groove on a flat rail
    between: float = 0.4            # roller to roller
    wall: float = 2.25              # thinnest wall of either race
    foot: float = 0.3               # the first layers' edges along the gaps are drawn back this
                                    #   much, so that squashed first layers do not weld
    max_play: float = 1.0           # most the races may shift along the axis
    max_lean: int = 22              # deg, most a roller may lean over along the ring
    segments: int = 160

    @property
    def r_max(self) -> float:
        """Radius of a roller where it is widest."""
        return max(self.r_mid, self.r_end)

    @property
    def pitch_r(self) -> float:
        """Radius of the circle through the rollers' axes."""
        return float((2 * self.r_max + self.between) / (2 * np.sin(np.pi / self.n_rollers)))

    @property
    def bore_r(self) -> float:
        """Radius of the hole through the inner race."""
        return self.pitch_r - self.r_max - self.gap - self.wall

    @property
    def outer_r(self) -> float:
        return self.pitch_r + self.r_max + self.gap + self.wall

    @property
    def flank_deg(self) -> float:
        """Overhang of the flanks, deg from vertical."""
        return float(np.degrees(np.arctan2(abs(self.r_end - self.r_mid), self.flank)))

    @property
    def widest_deg(self) -> float:
        """Angle between two neighbouring rollers' axes when all the others are pushed together."""
        touching = 2 * np.degrees(np.arcsin(self.r_max / self.pitch_r))
        return float(360 - (self.n_rollers - 1) * touching)

    @property
    def bunched_gap(self) -> float:
        """Straight across between two rollers' ends, all the others pushed together, mm."""
        return float(2 * self.pitch_r * np.sin(np.radians(self.widest_deg) / 2) - 2 * self.r_max)

    @property
    def shift(self) -> float:
        """How far the inner race slides sideways into the gap the bunched rollers leave: until
        it squeezes the rollers at either edge of the gap against the outer race."""
        return float(2 * self.gap / np.cos(np.radians(self.widest_deg) / 2))

    @property
    def hold(self) -> float:
        """How far a roller's ends reach over the two ridges together on the far side from the
        gap, the inner race shifted: to get out the roller must clear both. With the first
        printed spinner's hourglasses 0.96 mm, half a millimetre a side up 42 deg flanks: a push
        along the axis rode them up and out."""
        return float(2 * (self.r_end - self.r_mid - self.gap) - self.shift)

    # ---------------------------------------------------------- geometry

    def _side(self, gap: float, foot: float, lip: float = 0.0) -> list[tuple[float, float]]:
        """(distance from the roller's axis, z), bed to top; lip moves the waist's steps
        towards its middle."""
        h, mid, e = self.height, self.end + self.flank, self.end
        return [(r + gap, z) for r, z in [
            (self.r_end + foot, 0), (self.r_end, self.foot), (self.r_end, e + lip),
            (self.r_mid, mid + lip), (self.r_mid, h - mid - lip), (self.r_end, h - e - lip),
            (self.r_end, h)]]

    def build(self) -> tuple[Manifold, Manifold, list[Manifold]]:
        """(inner race, outer race, rollers), standing on z = 0 about the z axis."""
        p, h = self.pitch_r, self.height
        side = self._side(self.gap, self.foot, self.lip)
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
        if self.flank > 0:
            across = self.gap * np.cos(np.radians(self.flank_deg))
            if across < limits.min_gap - 1e-6:
                errs.append(f"gap {across:.2f} mm across the flanks < min_gap "
                            f"{limits.min_gap:.2f} mm")
            if self.flank_deg > limits.max_slope_deg:
                errs.append(f"flanks overhang {self.flank_deg:.0f} deg > "
                            f"{limits.max_slope_deg:.0f} deg")
        else:       # flat steps: the waist a groove on a rail, both overhanging flat
            if self.gap < limits.min_gap - 1e-6:
                errs.append(f"gap {self.gap:.2f} mm < min_gap {limits.min_gap:.2f} mm")
            if self.lip < 2 * limits.layer - 1e-6:
                errs.append(f"lip {self.lip:.2f} mm over the flat steps < two layers: they fuse")
            step = self.r_end - self.r_mid
            if step > limits.max_cantilever + 1e-6:
                errs.append(f"flat steps overhang {step:.2f} mm > max_cantilever "
                            f"{limits.max_cantilever:.2f} mm")
        if self.between < limits.min_gap - 1e-6:
            errs.append(f"rollers {self.between:.2f} mm apart < min_gap {limits.min_gap:.2f} mm")
        if self.wall < limits.min_xy_wall - 1e-6:
            errs.append(f"race wall {self.wall:.2f} mm < min_xy_wall {limits.min_xy_wall:.2f} mm")
        if self.bore_r <= 0:
            errs.append("no room for the inner race: more or fatter rollers needed")
        if 2 * (self.end + self.flank + self.lip) >= self.height:
            errs.append("ends and flanks leave the rollers no waist")
        if 2 * (self.r_end - self.foot) < limits.min_bed_contact:
            errs.append("rollers' feet too small to stick to the bed")
        if 2 * self.r_mid < limits.min_xy_wall:
            errs.append(f"rollers' waists {2 * self.r_mid:.2f} mm < min_xy_wall "
                        f"{limits.min_xy_wall:.2f} mm")
        if self.r_end - self.r_mid <= 2 * self.gap:
            errs.append(f"rollers {self.r_end - self.r_mid:.2f} mm slimmer at the waist do not "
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

    def _lean(self, inner: Manifold, outer: Manifold, roller: Manifold) -> int:
        """How far (whole deg) the races let the roller, at angle 0, lean over along the ring.
        Its neighbours do not count: they can bunch up elsewhere and leave it room to fall.
        Leaning, its middle may move as well, in towards the axis or out and up or down: about
        any point it leans as about its middle and moved. (Along the ring the races are the same
        everywhere.)"""
        races = inner + outer
        centred = roller.translate((-self.pitch_r, 0, -self.height / 2))
        reach = 2 * (self.gap + self.lip)
        moves = [(x, 0, z) for x in np.linspace(-2 * self.gap, 2 * self.gap, 17)
                 for z in np.linspace(-reach, reach, 9)]
        for deg in range(1, 91):
            leaning = centred.rotate((deg, 0, 0)).translate((self.pitch_r, 0, self.height / 2))
            if not any((leaning.translate(m) ^ races).volume() < HIT for m in moves):
                return deg - 1
        return 90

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
        lean = self._lean(inner, outer, rollers[0])
        if lean > self.max_lean:
            errs.append(f"rollers lean over {lean} deg > {self.max_lean} deg")
        return errs
