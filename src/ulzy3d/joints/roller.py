"""RollerBearing: flat print-in-place roller bearing (manifold3d)."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from manifold3d import CrossSection, Manifold

from .base import Mechanism
from .motion import CollisionPair, Motion, MotionResult, Parts, RestGap, run_motion
from ..limits import DEFAULT_LIMITS, PrintLimits

HIT = 1e-3      # mm^3, overlap that counts as a collision


@dataclass(frozen=True)
class RollerBearing(Mechanism):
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

    def part_names(self) -> tuple[str, ...]:
        return ("inner", "outer", *(f"roller{k}" for k in range(self.n_rollers)))

    def rest_gaps(self, limits: PrintLimits = DEFAULT_LIMITS) -> list[RestGap]:
        gaps = [RestGap("inner", "outer", limits.min_gap, tol=1e-3, look=1.0)]
        for k in range(self.n_rollers):
            r = f"roller{k}"
            rn = f"roller{(k + 1) % self.n_rollers}"
            gaps.append(RestGap(r, "inner", limits.min_gap, tol=1e-3, look=1.0))
            gaps.append(RestGap(r, "outer", limits.min_gap, tol=1e-3, look=1.0))
            gaps.append(RestGap(r, rn, limits.min_gap, tol=1e-3, look=1.0))
        return gaps

    def collision_pairs(self) -> list[CollisionPair]:
        rollers = tuple(f"roller{k}" for k in range(self.n_rollers))
        return [("outer", ("inner", *rollers))]

    def _lean_motion(self) -> Motion:
        """How far (whole deg) the races let roller0 lean over along the ring.
        Its neighbours do not count: they can bunch up elsewhere and leave it room to fall.
        Leaning, its middle may move as well, in towards the axis or out and up or down: about
        any point it leans as about its middle and moved. (Along the ring the races are the same
        everywhere.)"""
        reach = 2 * (self.gap + self.lip)
        moves = [(float(x), float(z)) for x in np.linspace(-2 * self.gap, 2 * self.gap, 17)
                 for z in np.linspace(-reach, reach, 9)]
        p, h = self.pitch_r, self.height

        def lean_pose(parts: Parts, deg: float, s: tuple[float, float]) -> dict[str, Manifold]:
            x, z = s
            centred = parts["roller0"].translate((-p, 0, -h / 2))
            leaning = centred.rotate((deg, 0, 0)).translate((p + x, 0, h / 2 + z))
            return {"inner": parts["inner"], "outer": parts["outer"], "roller0": leaning}

        return Motion(
            name="lean",
            samples=range(1, 91),
            pose=lean_pose,
            kind="blocked",
            pairs=[("roller0", ("inner", "outer"))],
            hit_vol=HIT,
            max_travel=self.max_lean + 1,
            slack=moves,
        )

    def motions(self, *args, **kwargs) -> list[Motion]:
        rollers = tuple(f"roller{k}" for k in range(self.n_rollers))
        x_slack = np.linspace(-2 * self.gap, 2 * self.gap, 9)
        pull_slack = [(float(x), float(f)) for f in np.linspace(0, 1, 9) for x in x_slack]
        roller_slack = [float(x) for x in x_slack]
        samples = np.arange(0.1, self.height, 0.1)
        escape_pairs: list[CollisionPair] = [("roller0", "inner"), ("roller0", "outer")]

        def pull_pose(way: int):
            def pose(parts: Parts, d: float, s: tuple[float, float]) -> dict[str, Manifold]:
                x, f = s
                return {
                    "inner": parts["inner"].translate((0, 0, way * d)),
                    "outer": parts["outer"],
                    "roller0": parts["roller0"].translate((x, 0, way * d * f)),
                }
            return pose

        def roller_pose(way: int):
            def pose(parts: Parts, d: float, x: float) -> dict[str, Manifold]:
                return {
                    "inner": parts["inner"],
                    "outer": parts["outer"],
                    "roller0": parts["roller0"].translate((x, 0, way * d)),
                }
            return pose

        return [
            Motion(
                name="spin",
                samples=np.arange(5.0, 360.0, 5.0),
                pose=lambda p, deg, _s: {**p, "outer": p["outer"].rotate((0, 0, deg))},
                kind="clear",
                pairs=[("outer", ("inner", *rollers))],
                hit_vol=HIT,
            ),
            Motion(
                name="pull_up",
                samples=samples,
                pose=pull_pose(1),
                kind="blocked",
                pairs=escape_pairs,
                hit_vol=HIT,
                max_travel=self.max_play,
                slack=pull_slack,
            ),
            Motion(
                name="roller_up",
                samples=samples,
                pose=roller_pose(1),
                kind="blocked",
                pairs=escape_pairs,
                hit_vol=HIT,
                slack=roller_slack,
            ),
            Motion(
                name="pull_down",
                samples=samples,
                pose=pull_pose(-1),
                kind="blocked",
                pairs=escape_pairs,
                hit_vol=HIT,
                max_travel=self.max_play,
                slack=pull_slack,
            ),
            Motion(
                name="roller_down",
                samples=samples,
                pose=roller_pose(-1),
                kind="blocked",
                pairs=escape_pairs,
                hit_vol=HIT,
                slack=roller_slack,
            ),
            self._lean_motion(),
        ]

    def describe(self, motion: Motion, result: MotionResult) -> list[str]:
        if motion.name == "spin":
            return [f"outer race jams when turned {result.fail_q:.0f} deg"]
        if motion.name.startswith("pull_"):
            way = motion.name.removeprefix("pull_")
            if result.stop_q is None:
                return [f"inner race falls out {way}"]
            return [f"inner race slides {result.stop_q:.1f} mm {way} > {self.max_play:.1f} mm"]
        if motion.name.startswith("roller_"):
            way = motion.name.removeprefix("roller_")
            if result.stop_q is None:
                return [f"rollers fall out {way}"]
            return [f"rollers slide {result.stop_q:.1f} mm {way} > {self.max_play:.1f} mm"]
        if motion.name == "lean":
            lean = 90 if result.stop_q is None else int(result.stop_q) - 1
            return [f"rollers lean over {lean} deg > {self.max_lean} deg"]
        return super().describe(motion, result)

    def _lean(self, inner: Manifold, outer: Manifold, roller: Manifold) -> int:
        """How far (whole deg) the races let the roller, at angle 0, lean over along the ring."""
        res = run_motion(
            self._lean_motion(),
            {"inner": inner, "outer": outer, "roller0": roller},
            self.collision_pairs(),
        )
        return 90 if res.stop_q is None else int(res.stop_q) - 1

    def check_mechanics(
        self,
        parts: Parts,
        *,
        limits: PrintLimits = DEFAULT_LIMITS,
    ) -> list[str]:
        """parts: 'inner', 'outer' (with whatever is built onto it), and 'roller0'..'rollerN-1'."""
        if isinstance(parts, Mapping) and "inner" in parts and "outer" in parts:
            roller_keys = [k for k in parts if k.startswith("roller")]
            if len(roller_keys) != self.n_rollers and len(roller_keys) + 2 == len(parts):
                return [f"expected {self.n_rollers} rollers, got {len(roller_keys)}"]
        return super().check_mechanics(parts, limits=limits)
