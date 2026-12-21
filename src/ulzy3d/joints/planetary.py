"""PlanetaryGears: flat print-in-place planetary gear set (manifold3d)."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from manifold3d import CrossSection, JoinType, Manifold

from .base import Mechanism
from .lathe import lathe
from .motion import CollisionPair, Motion, MotionResult, Parts, RestGap
from ..limits import DEFAULT_LIMITS, PrintLimits

HIT = 1e-3      # mm^3, overlap that counts as a collision
JAM = 0.02      # mm^3, the same for parts pressed against each other


def _involute(a):
    return np.tan(a) - a


@dataclass(frozen=True)
class PlanetaryGears(Mechanism):
    """A toothed hub, planets round it and a ring gear, axis along z, printed flat, no carrier.

    The teeth are herringbone: they lean one way up to mid height and back again above it, so
    no gear can leave the others along the axis. Hold the hub and the ring turns, the planets
    rolling between them.
    """
    height: float = 8.0
    module: float = 1.2             # mm of pitch diameter per tooth
    hub_teeth: int = 15
    planet_teeth: int = 9
    n_planets: int = 6
    pressure_deg: float = 25.0      # 9 teeth are not undercut, and tips still a bead wide
    gap: float = 0.25               # between flanks, seen from above
    tooth: float = 0.9              # tooth above the pitch circle, in modules ...
    root: float = 0.15              # ... and how much deeper, in mm, the spaces are
    helix_deg: float = 30.0         # lean of the teeth: also their flanks' overhang
    foot: float = 0.2               # the first foot_h mm are drawn back this much from every
    foot_h: float = 0.3             #   flank, so that squashed first layers do not weld
    wall: float = 2.25              # hub and ring behind the teeth
    hub_up: float = 1.5             # hub stands above the gears, to pinch it clear of them
    dish: float = 1.0               # chamfer of the hub's hole: a finger tip sits in it
    bore: float = 3.0               # planets' hex hole, across the flats
    bevel: float = 0.6              # ring's upper outside edge
    min_tip: float = 0.4            # thinnest tooth tip: about a bead
    max_play: float = 1.2           # most the hub may shift along the axis
    segments: int = 160

    @property
    def ring_teeth(self) -> int:
        return self.hub_teeth + 2 * self.planet_teeth

    def pitch_radius(self, teeth: int) -> float:
        return self.module * teeth / 2

    @property
    def orbit_r(self) -> float:
        """Radius of the circle through the planets' axes."""
        return self.pitch_radius(self.hub_teeth + self.planet_teeth)

    @property
    def _add(self) -> float:
        return self.tooth * self.module

    @property
    def _ded(self) -> float:
        return self._add + self.root

    def root_radius(self, teeth: int) -> float:
        """Radius of a hub's or planet's body, between its teeth."""
        return self.pitch_radius(teeth) - self._ded - self.gap / 2

    @property
    def bore_r(self) -> float:
        """Radius of the hole through the hub."""
        return self.root_radius(self.hub_teeth) - self.wall

    @property
    def outer_r(self) -> float:
        return self.pitch_radius(self.ring_teeth) + self._ded + self.gap / 2 + self.wall

    def _half_tooth(self, teeth: int, r):
        """Half the angle (rad) an ideal tooth takes up at radius r."""
        a = np.radians(self.pressure_deg)
        base = self.pitch_radius(teeth) * np.cos(a)
        return (np.pi / (2 * teeth) + _involute(a)
                - _involute(np.arccos(np.minimum(base / r, 1))))

    def tip_width(self, teeth: int) -> float:
        """Thickness of a hub's or planet's tooth at its tip, as built."""
        r = self.pitch_radius(teeth) + self._add
        return float(2 * r * self._half_tooth(teeth, r) - self.gap)

    # ---------------------------------------------------------- geometry

    def _outline(self, teeth: int, add: float, ded: float) -> np.ndarray:
        """Points of an external gear with no backlash, a tooth on the x axis."""
        r0 = self.pitch_radius(teeth)
        base = r0 * np.cos(np.radians(self.pressure_deg))
        r = np.linspace(max(base, r0 - ded), r0 + add, 10)
        th = self._half_tooth(teeth, r)
        if r[0] > r0 - ded:
            r, th = np.r_[r0 - ded, r], np.r_[th[0], th]
        r, th = np.r_[r, r[::-1]], np.r_[-th, th[::-1]]
        a = (th + 2 * np.pi * np.arange(teeth)[:, None] / teeth).ravel()
        return np.c_[np.tile(r, teeth) * np.cos(a), np.tile(r, teeth) * np.sin(a)]

    def _gear(self, teeth: int, hand: int, ring: bool = False) -> Manifold:
        """Herringbone gear, or with ring the cavity of a ring gear, gap / 2 from the ideal
        flanks. hand: which way the teeth lean first."""
        add, ded = (self._ded, self._add) if ring else (self._add, self._ded)
        s = CrossSection([self._outline(teeth, add, ded)])
        s = s.offset((1 if ring else -1) * self.gap / 2, JoinType.Miter, 2).simplify(0.004)
        # up: a straight foot, one way to mid height, the other way to the top
        half, foot = self.height / 2, self.foot_h
        lean = hand * np.degrees(np.tan(np.radians(self.helix_deg)) / self.pitch_radius(teeth))
        turn = lean * (half - foot)
        body = (s.extrude(half - foot, 16, turn).translate((0, 0, foot))
                + s.rotate(turn).extrude(half, 16, -lean * half).translate((0, 0, half)))
        # the foot drawn back from every flank
        cone = Manifold.cylinder(foot, self.foot, 0.0, 16)
        if ring:
            return body + s.extrude(foot) + s.extrude(1e-3).minkowski_sum(cone)
        around = CrossSection.circle(self.module * teeth, self.segments) - s
        cut = around.extrude(1e-3).translate((0, 0, -1e-3))
        return body + (s.extrude(foot) - cut.minkowski_sum(cone))

    def _tips(self, teeth: int) -> Manifold:
        """Everything inside a gear's tips, broken 0.5 mm at the top."""
        r, h = self.pitch_radius(teeth) + self._add, self.height
        return lathe([(0, -1), (r + 1, -1), (r + 1, h - 1.5), (r - 0.5, h), (0, h)], self.segments)

    def _orbit_deg(self, k: int) -> float:
        return 360 * k / self.n_planets

    def build(self) -> tuple[Manifold, Manifold, list[Manifold]]:
        """(hub, ring, planets), standing on z = 0 about the z axis."""
        h, top = self.height, self.height + self.hub_up
        r, hole, dish = self.root_radius(self.hub_teeth), self.bore_r, self.dish
        hub = (self._gear(self.hub_teeth, 1) ^ self._tips(self.hub_teeth)) + lathe(
            [(0, self.foot_h), (r, self.foot_h), (r, top - 0.5), (r - 0.5, top), (0, top)],
            self.segments)
        hub -= lathe([(0, -1), (hole + dish + 1, -1), (hole, dish), (hole, top - dish),
                      (hole + dish + 1, top + 1), (0, top + 1)], self.segments)
        bore = CrossSection.circle(self.bore / np.sqrt(3), 6).extrude(h + 2).translate((0, 0, -1))
        planet = (self._gear(self.planet_teeth, -1) ^ self._tips(self.planet_teeth)) - bore
        out, b = self.outer_r, self.bevel
        ring = (lathe([(0, 0), (out, 0), (out, h - b), (out - b, h), (0, h)], self.segments)
                - self._gear(self.ring_teeth, -1, ring=True))
        ratio = self.hub_teeth / self.planet_teeth
        return hub, ring, [planet.rotate((0, 0, a * ratio)).translate((self.orbit_r, 0, 0))
                           .rotate((0, 0, a)) for a in map(self._orbit_deg, range(self.n_planets))]

    # ------------------------------------------------------------ motion

    def ring_turn(self, orbit: float) -> float:
        """Deg the ring turns while the planets go `orbit` deg round the hub, which is held."""
        return orbit * (1 + self.hub_teeth / self.ring_teeth)

    def rolled(self, planet: Manifold, k: int, orbit: float) -> Manifold:
        """Planet k, as built, after rolling `orbit` deg round the hub."""
        a = self._orbit_deg(k)
        spin = orbit * self.hub_teeth / self.planet_teeth
        return (planet.rotate((0, 0, -a)).translate((-self.orbit_r, 0, 0)).rotate((0, 0, spin))
                .translate((self.orbit_r, 0, 0)).rotate((0, 0, a + orbit)))

    # ------------------------------------------------------ verification

    def check_invariants(self, limits: PrintLimits = DEFAULT_LIMITS) -> list[str]:
        errs = []
        if (self.hub_teeth + self.ring_teeth) % self.n_planets:
            errs.append(f"{self.n_planets} planets do not sit evenly: hub and ring teeth add up "
                        f"to {self.hub_teeth + self.ring_teeth}")
        if self.planet_teeth % 2 == 0:
            errs.append("an even number of planet teeth: tooth would meet tooth at the hub")
        across = self.gap * np.cos(np.radians(self.helix_deg))
        if across < limits.min_gap - 1e-6:
            errs.append(f"gap {across:.2f} mm across the flanks < min_gap {limits.min_gap:.2f} mm")
        apart = (2 * self.orbit_r * np.sin(np.pi / self.n_planets)
                 - 2 * (self.pitch_radius(self.planet_teeth) + self._add) + self.gap)
        if apart < limits.min_gap - 1e-6:
            errs.append(f"planets {apart:.2f} mm apart < min_gap {limits.min_gap:.2f} mm")
        if self.wall < limits.min_xy_wall - 1e-6:
            errs.append(f"wall {self.wall:.2f} mm < min_xy_wall {limits.min_xy_wall:.2f} mm")
        planet_wall = self.root_radius(self.planet_teeth) - self.bore / np.sqrt(3)
        if planet_wall < limits.min_xy_wall - 1e-6:
            errs.append(f"planet body {planet_wall:.2f} mm < min_xy_wall {limits.min_xy_wall:.2f} mm")
        if self.bore_r <= 0:
            errs.append("no room for a hole in the hub")
        if self.helix_deg > limits.max_slope_deg:
            errs.append(f"teeth overhang {self.helix_deg:.0f} deg > {limits.max_slope_deg:.0f} deg")
        tip = min(self.tip_width(self.hub_teeth), self.tip_width(self.planet_teeth))
        if tip < self.min_tip - 1e-6:
            errs.append(f"tooth tips {tip:.2f} mm wide < {self.min_tip:.2f} mm")
        lean = self.height / 2 * np.tan(np.radians(self.helix_deg))
        if lean <= 2 * self.gap:
            errs.append(f"teeth lean {lean:.2f} mm, too little to lock: the gaps on both sides "
                        f"add up to {2 * self.gap:.2f} mm")
        return errs

    def part_names(self) -> tuple[str, ...]:
        return ("hub", "ring", *(f"planet{k}" for k in range(self.n_planets)))

    def rest_gaps(self, limits: PrintLimits = DEFAULT_LIMITS) -> list[RestGap]:
        gaps = [RestGap("hub", "ring", limits.min_gap, tol=1e-3, look=1.0)]
        for k in range(self.n_planets):
            p = f"planet{k}"
            pn = f"planet{(k + 1) % self.n_planets}"
            gaps.append(RestGap(p, "hub", limits.min_gap, tol=1e-3, look=1.0))
            gaps.append(RestGap(p, "ring", limits.min_gap, tol=1e-3, look=1.0))
            gaps.append(RestGap(p, pn, limits.min_gap, tol=1e-3, look=1.0))
        return gaps

    def collision_pairs(self) -> list[CollisionPair]:
        pairs: list[CollisionPair] = [("hub", "ring")]
        for k in range(self.n_planets):
            p = f"planet{k}"
            pn = f"planet{(k + 1) % self.n_planets}"
            pairs.append((p, "hub"))
            pairs.append((p, "ring"))
            pairs.append((p, pn))
        return pairs

    def motions(self, *args, **kwargs) -> list[Motion]:
        planets = tuple(f"planet{k}" for k in range(self.n_planets))
        dodges = [(float(x), float(s)) for x in np.linspace(-0.8, 0.8, 9)
                  for s in np.linspace(-6, 6, 7)]
        dodges.sort(key=lambda d: abs(d[0]) + abs(d[1]) / 10)       # likely ones first
        shares = [0.4, 0.6, 0.2, 0.8, 0.0, 1.0]
        pull_slack = [(f, x, s) for f in shares for x, s in dodges]
        planet_slack = [(1.0, x, s) for x, s in dodges]
        escape_samples = np.arange(0.1, self.height, 0.1)
        escape_pairs: list[CollisionPair] = [("planet0", "hub"), ("planet0", "ring")]

        _turned_cache: dict[float, Manifold] = {}
        _cached_planet: list[Manifold | None] = [None]

        def _get_turned(planet0: Manifold, spin: float) -> Manifold:
            if _cached_planet[0] is not planet0:
                _turned_cache.clear()
                _cached_planet[0] = planet0
            if spin not in _turned_cache:
                _turned_cache[spin] = planet0.translate((-self.orbit_r, 0, 0)).rotate((0, 0, spin))
            return _turned_cache[spin]

        def tooth_pose(parts: Parts, orbit: float, _s) -> dict[str, Manifold]:
            return {
                "hub": parts["hub"],
                "ring": parts["ring"].rotate((0, 0, self.ring_turn(orbit))),
                "planet0": self.rolled(parts["planet0"], 0, orbit),
            }

        def ring_pose(parts: Parts, orbit: float, _s) -> dict[str, Manifold]:
            return {
                "hub": parts["hub"],
                "ring": parts["ring"].rotate((0, 0, self.ring_turn(orbit))),
                **{f"planet{k}": self.rolled(parts[f"planet{k}"], k, orbit)
                   for k in range(self.n_planets)},
            }

        def escape_pose(way: int, push_hub: bool):
            def pose(parts: Parts, d: float,
                     slack: tuple[float, float, float]) -> dict[str, Manifold]:
                f, x, spin = slack
                pushed = parts["hub"].translate((0, 0, way * d)) if push_hub else parts["hub"]
                p = _get_turned(parts["planet0"], spin).translate(
                    (self.orbit_r + x, 0, way * d * f))
                return {"hub": pushed, "ring": parts["ring"], "planet0": p}
            return pose

        return [
            Motion(
                name="tooth_mesh",
                samples=np.linspace(0, 360 / self.hub_teeth, 13)[1:],
                pose=tooth_pose,
                kind="clear",
                pairs=[("planet0", "hub"), ("planet0", "ring")],
                hit_vol=HIT,
            ),
            Motion(
                name="ring_turn",
                samples=np.linspace(0, 360 / self.ring_turn(1.0), 37)[1:-1],
                pose=ring_pose,
                kind="clear",
                pairs=[("ring", ("hub", *planets))],
                hit_vol=HIT,
            ),
            Motion(
                name="pull_up",
                samples=escape_samples,
                pose=escape_pose(1, push_hub=True),
                kind="blocked",
                pairs=escape_pairs,
                hit_vol=JAM,
                max_travel=self.max_play,
                slack=pull_slack,
            ),
            Motion(
                name="planet_up",
                samples=escape_samples,
                pose=escape_pose(1, push_hub=False),
                kind="blocked",
                pairs=escape_pairs,
                hit_vol=JAM,
                slack=planet_slack,
            ),
            Motion(
                name="pull_down",
                samples=escape_samples,
                pose=escape_pose(-1, push_hub=True),
                kind="blocked",
                pairs=escape_pairs,
                hit_vol=JAM,
                max_travel=self.max_play,
                slack=pull_slack,
            ),
            Motion(
                name="planet_down",
                samples=escape_samples,
                pose=escape_pose(-1, push_hub=False),
                kind="blocked",
                pairs=escape_pairs,
                hit_vol=JAM,
                slack=planet_slack,
            ),
        ]

    def describe(self, motion: Motion, result: MotionResult) -> list[str]:
        if motion.name == "tooth_mesh":
            return [f"gears jam when a planet has rolled {result.fail_q:.0f} deg"]
        if motion.name == "ring_turn":
            return [f"ring jams when turned {self.ring_turn(result.fail_q):.0f} deg"]
        if motion.name.startswith("pull_"):
            way = motion.name.removeprefix("pull_")
            if result.stop_q is None:
                return [f"hub falls out {way}"]
            return [f"hub slides {result.stop_q:.1f} mm {way} > {self.max_play:.1f} mm"]
        if motion.name.startswith("planet_"):
            way = motion.name.removeprefix("planet_")
            if result.stop_q is None:
                return [f"planets fall out {way}"]
            return [f"planets slide {result.stop_q:.1f} mm {way} > {self.max_play:.1f} mm"]
        return super().describe(motion, result)

    def check_mechanics(
        self,
        parts: Parts,
        *,
        limits: PrintLimits = DEFAULT_LIMITS,
    ) -> list[str]:
        """parts: 'hub', 'ring' (with whatever is built onto it), and 'planet0'..'planetN-1'."""
        if isinstance(parts, Mapping) and "hub" in parts and "ring" in parts:
            planet_keys = [k for k in parts if k.startswith("planet")]
            if len(planet_keys) != self.n_planets and len(planet_keys) + 2 == len(parts):
                return [f"expected {self.n_planets} planets, got {len(planet_keys)}"]
        return super().check_mechanics(parts, limits=limits)
