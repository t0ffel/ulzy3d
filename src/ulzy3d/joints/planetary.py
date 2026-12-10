"""PlanetaryGears: flat print-in-place planetary gear set (manifold3d)."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from manifold3d import CrossSection, JoinType, Manifold, OpType

from .base import Joint
from .lathe import lathe
from ..limits import DEFAULT_LIMITS, PrintLimits

HIT = 1e-3      # mm^3, overlap that counts as a collision
JAM = 0.02      # mm^3, the same for parts pressed against each other


def _involute(a):
    return np.tan(a) - a


@dataclass(frozen=True)
class PlanetaryGears(Joint):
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

    def _escape(self, hub: Manifold, ring: Manifold, planet: Manifold, way: int,
                push_hub: bool) -> float | None:
        """How far the hub (or else the planet alone) goes along the axis before it is stopped,
        to 0.1 mm, None if never. The planet, at angle 0, dodges as well as it can."""
        dodges = [(x, s) for x in np.linspace(-0.8, 0.8, 9) for s in np.linspace(-6, 6, 7)]
        dodges.sort(key=lambda d: abs(d[0]) + abs(d[1]) / 10)       # likely ones first
        shares = [0.4, 0.6, 0.2, 0.8, 0.0, 1.0] if push_hub else [1.0]
        centred = planet.translate((-self.orbit_r, 0, 0))
        turned = {s: centred.rotate((0, 0, s)) for _, s in dodges}
        for d in np.arange(0.1, self.height, 0.1):
            pushed = hub.translate((0, 0, way * d)) if push_hub else hub
            if not any((p ^ pushed).volume() < JAM and (p ^ ring).volume() < JAM
                       for f in shares for x, s in dodges
                       for p in [turned[s].translate((self.orbit_r + x, 0, way * d * f))]):
                return float(d)
        return None

    def check_mechanics(self, hub: Manifold, ring: Manifold, planets: Sequence[Manifold], *,
                        limits: PrintLimits = DEFAULT_LIMITS) -> list[str]:
        """ring: the ring gear with whatever is built onto it."""
        n = self.n_planets
        if len(planets) != n:
            return [f"expected {n} planets, got {len(planets)}"]
        errs = []
        named = {"hub": hub, "ring": ring, **{f"planet {k}": p for k, p in enumerate(planets)}}
        errs += [f"{name} is in pieces or empty" for name, m in named.items()
                 if len(m.decompose()) != 1]

        pairs = [("hub", "ring")]
        for k in range(n):
            pairs += [(f"planet {k}", "hub"), (f"planet {k}", "ring"),
                      (f"planet {k}", f"planet {(k + 1) % n}")]
        for a, b in pairs:
            g = named[a].min_gap(named[b], 1.0)
            if g < limits.min_gap - 1e-3:
                errs.append(f"{a} to {b}: {g:.2f} mm < {limits.min_gap:.2f} mm")

        # the teeth: one planet rolls on by a tooth of the hub, in small steps
        for orbit in np.linspace(0, 360 / self.hub_teeth, 13)[1:]:
            p, r = self.rolled(planets[0], 0, orbit), ring.rotate((0, 0, self.ring_turn(orbit)))
            if (p ^ hub).volume() > HIT or (p ^ r).volume() > HIT:
                errs.append(f"gears jam when a planet has rolled {orbit:.0f} deg")
                break
        # what is built onto the ring: a whole turn
        for orbit in np.linspace(0, 360 / self.ring_turn(1.0), 37)[1:-1]:
            rest = Manifold.batch_boolean(
                [hub, *(self.rolled(p, k, orbit) for k, p in enumerate(planets))], OpType.Add)
            if (ring.rotate((0, 0, self.ring_turn(orbit))) ^ rest).volume() > HIT:
                errs.append(f"ring jams when turned {self.ring_turn(orbit):.0f} deg")
                break

        for way, name in ((1, "up"), (-1, "down")):
            play = self._escape(hub, ring, planets[0], way, push_hub=True)
            if play is None:
                errs.append(f"hub falls out {name}")
            elif play > self.max_play + 1e-6:
                errs.append(f"hub slides {play:.1f} mm {name} > {self.max_play:.1f} mm")
            if self._escape(hub, ring, planets[0], way, push_hub=False) is None:
                errs.append(f"planets fall out {name}")
        return errs
