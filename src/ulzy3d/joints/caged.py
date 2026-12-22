"""CagedRollerBearing: flat print-in-place roller bearing with a cage (manifold3d)."""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from manifold3d import CrossSection, JoinType, Manifold, OpType

from .base import Mechanism
from .lathe import lathe
from .motion import CollisionPair, Motion, MotionResult, Parts, RestGap
from ..limits import DEFAULT_LIMITS, PrintLimits

HIT = 1e-3      # mm^3, overlap that counts as a collision
LEAN_STEP = 0.5     # deg


@dataclass(frozen=True)
class CagedRollerBearing(Mechanism):
    """Two races round a ring of rollers that a cage keeps apart, axis along z, printed flat.

    Races and rollers are RollerBearing's on flat rails: the rollers' waists run on a rail round
    either race. Without a cage such rollers bunch up, and as neighbours lean opposite ways, 2 deg
    each, they fill the ring and lock it. Here a comb holds them: a bar between each two, all
    hanging from a ring over the rollers. Nothing passes under the rollers, which print on the bed.

    The bars swell into the waists, so the rollers keep the cage in as the rails keep the rollers.
    The rollers are lower than the races, to leave the ring its room: nothing stands above.
    """
    height: float = 8.0             # of the races and the cage
    n_rollers: int = 14
    r_mid: float = 1.585            # roller radius at its waist ...
    r_end: float = 2.985            # ... and at its ends
    end: float = 1.6                # height of either end
    gap: float = 0.3                # roller to race, and cage to race, radially
    lip: float = 0.4                # empty above and below whatever overhangs flat
    cage_gap: float = 0.25          # roller to bar
    swell: float = 1.0              # how far the bars reach into the waists
    ring: float = 0.8               # thickness of the cage's ring
    bar: float = 1.47               # the bars where thinnest, between two rollers' ends
    wall: float = 2.16              # thinnest wall of either race
    foot: float = 0.3               # the first layers' edges along the gaps are drawn back this
                                    #   much, so that squashed first layers do not weld
    max_play: float = 1.0           # most the inner race or the cage may shift along the axis
    max_lean: float = 5.0           # deg, most a roller may lean over along the ring in its cage
    segments: int = 160

    @property
    def roller_h(self) -> float:
        return self.height - self.ring - self.lip

    @property
    def pitch_r(self) -> float:
        """Radius of the circle through the rollers' axes."""
        return float((2 * (self.r_end + self.cage_gap) + self.bar)
                     / (2 * np.sin(np.pi / self.n_rollers)))

    @property
    def bore_r(self) -> float:
        """Radius of the hole through the inner race."""
        return self.pitch_r - self.r_end - self.gap - self.wall

    @property
    def outer_r(self) -> float:
        return self.pitch_r + self.r_end + self.gap + self.wall

    @property
    def widest_deg(self) -> float:
        """Angle between two neighbouring rollers' axes, each gone as far as its bars let it."""
        return float(360 / self.n_rollers + 2 * np.degrees(self.cage_gap / self.pitch_r))

    @property
    def shift(self) -> float:
        """How far the inner race slides sideways, until it squeezes two rollers."""
        return float(2 * self.gap / np.cos(np.radians(self.widest_deg) / 2))

    @property
    def hold(self) -> float:
        """How far a roller's ends reach over the two rails together, the inner race shifted away
        from it: to get out the roller must clear both. See RollerBearing.hold."""
        return float(2 * (self.r_end - self.r_mid - self.gap) - self.shift)

    # ---------------------------------------------------------- geometry

    def _side(self, waist: float, gap: float, foot: float, lip: float) -> list[tuple[float, float]]:
        """(distance from the roller's axis, z), bed to the rollers' top; `waist`: radius there."""
        r, w, h = self.r_end + gap, waist + gap, self.roller_h
        lo, hi = self.end + lip, self.roller_h - self.end - lip
        return [(r + foot, 0), (r, self.foot), (r, lo), (w, lo), (w, hi), (r, hi), (r, h)]

    def _round(self, m: Manifold) -> list[Manifold]:
        """m, about the origin, at every roller's place."""
        return [m.translate((self.pitch_r, 0, 0)).rotate((0, 0, k * 360 / self.n_rollers))
                for k in range(self.n_rollers)]

    def build(self) -> tuple[Manifold, Manifold, Manifold, list[Manifold]]:
        """(inner race, outer race, cage, rollers), standing on z = 0 about the z axis."""
        p, h, top = self.pitch_r, self.height, self.roller_h + self.lip
        side = self._side(self.r_mid, self.gap, self.foot, self.lip)[:-1] + [(self.r_end + self.gap, h)]
        inner = lathe([(self.bore_r, 0), *[(p - d, z) for d, z in side], (self.bore_r, h)], self.segments)
        outer = lathe([(self.outer_r, 0), *[(p + d, z) for d, z in side], (self.outer_r, h)], self.segments)
        roller = lathe([(0, 0), *self._side(self.r_mid, 0.0, -self.foot, 0.0), (0, self.roller_h)], 64)
        # the cage is as wide as the waists: the gap clear of the rails
        half = self.r_mid
        side = self._side(self.r_end - self.swell, self.cage_gap, self.foot, self.lip)
        room = lathe([(0, -1), (side[0][0], -1), *side[:-1], (side[-1][0], top), (0, top)], 64)
        cage = (lathe([(p - half, 0), (p + half, 0), (p + half, h), (p - half, h)], self.segments)
                - Manifold.batch_boolean(self._round(room), OpType.Add))
        return inner, outer, cage, self._round(roller)

    # ------------------------------------------------------ verification

    def _shoulder(self) -> float:
        """How far the bars' swelling overhangs, at its corners the most, to 0.05 mm."""
        def bars(r: float) -> CrossSection:
            circle = CrossSection.circle(self.pitch_r + self.r_mid, self.segments)
            hole = CrossSection.circle(self.pitch_r - self.r_mid, self.segments)
            rooms = [CrossSection.circle(r, 64).translate((self.pitch_r, 0)).rotate(k * 360 / self.n_rollers)
                     for k in range(self.n_rollers)]
            return circle - hole - CrossSection.batch_boolean(rooms, OpType.Add)
        thin = bars(self.r_end + self.cage_gap)
        thick = bars(self.r_end + self.cage_gap - self.swell)
        for reach in np.arange(0.0, self.r_end, 0.05):
            if (thick - thin.offset(reach, JoinType.Round)).area() < 0.01:
                return float(reach)
        return float("inf")

    def check_invariants(self, limits: PrintLimits = DEFAULT_LIMITS) -> list[str]:
        errs = []

        def least(what: str, value: float, name: str, limit: float) -> bool:
            if value < limit - 1e-6:
                errs.append(f"{what} {value:.2f} mm < {name} {limit:.2f} mm")
                return False
            return True

        least("gap", self.gap, "min_gap", limits.min_gap)
        least("cage gap", self.cage_gap, "min_gap", limits.min_gap)
        least("lip", self.lip, "two layers, or flat steps fuse:", 2 * limits.layer)
        least("race wall", self.wall, "min_xy_wall", limits.min_xy_wall)
        least("cage's ring", self.ring, "load_z_wall", limits.load_z_wall)
        least("rollers' waists", 2 * self.r_mid, "min_xy_wall", limits.min_xy_wall)
        least("rollers' feet", 2 * (self.r_end - self.foot), "min_bed_contact", limits.min_bed_contact)
        bars = least("bars", self.bar, "min_xy_wall", limits.min_xy_wall)
        bars &= least("bars' feet", self.bar - 2 * self.foot, "min_bed_contact", limits.min_bed_contact)
        step = self.r_end - self.r_mid
        if step > limits.max_cantilever + 1e-6:
            errs.append(f"rails overhang {step:.2f} mm > max_cantilever {limits.max_cantilever:.2f} mm")
        if step <= 2 * self.gap:
            errs.append(f"rollers {step:.2f} mm slimmer at the waist do not catch: the gaps on both "
                        f"sides add up to {2 * self.gap:.2f} mm")
        if self.swell <= 2 * self.cage_gap:
            errs.append(f"bars swell {self.swell:.2f} mm, too little to catch: the gaps on both sides "
                        f"add up to {2 * self.cage_gap:.2f} mm")
        if self.swell > step + 1e-6:
            errs.append(f"bars swell {self.swell:.2f} mm into waists {step:.2f} mm deep")
        elif bars and (over := self._shoulder()) > limits.max_cantilever + 1e-6:
            errs.append(f"bars' swelling overhangs {over:.2f} mm > max_cantilever "
                        f"{limits.max_cantilever:.2f} mm")
        if (span := 2 * (self.r_end + self.cage_gap)) > limits.max_bridge:
            errs.append(f"cage's ring bridges {span:.2f} mm > max_bridge {limits.max_bridge:.2f} mm")
        if self.bore_r <= 0:
            errs.append("no room for the inner race: more or fatter rollers needed")
        if self.roller_h - 2 * (self.end + self.lip) < limits.min_z_wall:
            errs.append("ends leave the rollers no waist")
        return errs

    @cached_property
    def _rollers(self) -> tuple[str, ...]:
        return tuple(f"roller{k}" for k in range(self.n_rollers))

    def part_names(self) -> tuple[str, ...]:
        return ("inner", "outer", "cage", *self._rollers)

    def rest_gaps(self, limits: PrintLimits = DEFAULT_LIMITS) -> list[RestGap]:
        pairs = [("inner", "outer"), ("cage", "inner"), ("cage", "outer")]
        pairs += [(r, other) for r in self._rollers for other in ("inner", "outer", "cage")]
        return [RestGap(a, b, limits.min_gap, tol=1e-3, look=1.0) for a, b in pairs]

    def collision_pairs(self) -> list[CollisionPair]:
        return [("outer", ("inner", "cage", *self._rollers))]

    def _leaning(self, roller: Manifold, deg: float, x: float, y: float, z: float) -> Manifold:
        """roller0 leaning over along the ring, its middle moved."""
        p, half = self.pitch_r, self.roller_h / 2
        return roller.translate((-p, 0, -half)).rotate((deg, 0, 0)).translate((p + x, y, half + z))

    def motions(self, *args, **kwargs) -> list[Motion]:
        """roller0 stands for all. It may dodge as far as the gaps go: x in or out, y along the
        ring, z up or down."""
        out = [float(x) for x in np.linspace(-2 * self.gap, 2 * self.gap, 9)]
        along = [float(y) for y in np.linspace(-2 * self.cage_gap, 2 * self.cage_gap, 5)]
        shares = [float(f) for f in np.linspace(0, 1, 9)]
        travel = np.arange(0.1, self.height, 0.1)
        in_races: list[CollisionPair] = [("roller0", "inner"), ("roller0", "outer")]
        in_all: list[CollisionPair] = [("roller0", "cage"), *in_races]

        def pull(way: int):
            return lambda parts, d, s: {
                **parts, "inner": parts["inner"].translate((0, 0, way * d)),
                "roller0": parts["roller0"].translate((s[0], 0, way * d * s[1]))}

        def roller(way: int):
            return lambda parts, d, x: {**parts, "roller0": parts["roller0"].translate((x, 0, way * d))}

        def cage(way: int):     # the roller rides along, as far as the rails let it
            return lambda parts, d, s: {
                **parts, "cage": parts["cage"].translate((0, 0, way * d)),
                "roller0": parts["roller0"].translate((s[0], s[1], way * s[2]))}

        def lean(parts: Parts, deg: float, s: tuple[float, float, float]) -> dict[str, Manifold]:
            return {**parts, "roller0": self._leaning(parts["roller0"], deg, *s)}

        def blocked(name, pose, pairs, slack, samples=travel, most=None) -> Motion:
            return Motion(name=name, samples=samples, pose=pose, kind="blocked", pairs=pairs,
                          hit_vol=HIT, max_travel=most, slack=slack)

        riding = [(x, y, float(z)) for z in np.linspace(self.lip, 0, 5) for x in out[2:7] for y in along]
        leaning = [(x, y, float(z)) for z in np.linspace(-self.lip, self.lip, 5)
                   for x in out[2:7] for y in along]
        leaning.sort(key=lambda s: sum(map(abs, s)))        # likely ones first
        motions = [Motion(name="spin", samples=np.arange(5.0, 360.0, 5.0),
                          pose=lambda parts, deg, _s: {**parts, "outer": parts["outer"].rotate((0, 0, deg))},
                          kind="clear", pairs=self.collision_pairs(), hit_vol=HIT)]
        for way, name in ((1, "up"), (-1, "down")):
            motions += [
                blocked(f"pull_{name}", pull(way), in_races, [(x, f) for f in shares for x in out],
                        most=self.max_play),
                blocked(f"roller_{name}", roller(way), in_races, out),
                blocked(f"cage_{name}", cage(way), in_all, riding, most=self.max_play),
            ]
        # a step more than it may lean is where it must be blocked
        return [*motions, blocked("lean", lean, in_all, leaning, most=self.max_lean + LEAN_STEP,
                                  samples=np.arange(LEAN_STEP, 45, LEAN_STEP))]

    def describe(self, motion: Motion, result: MotionResult) -> list[str]:
        what, _, way = motion.name.partition("_")
        if what == "spin":
            return [f"outer race jams when turned {result.fail_q:.0f} deg"]
        if what == "lean":
            lean = 45 if result.stop_q is None else result.stop_q - LEAN_STEP
            return [f"rollers lean over {lean:.1f} deg > {self.max_lean:.1f} deg"]
        who = {"pull": "inner race", "roller": "roller", "cage": "cage"}[what]
        if result.stop_q is None:
            return [f"{who} falls out {way}"]
        return [f"{who} slides {result.stop_q:.1f} mm {way} > {self.max_play:.1f} mm"]
