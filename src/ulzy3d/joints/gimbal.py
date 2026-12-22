"""GimbalRings: rings one inside the other, each turning on two pins, printed flat in place."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from manifold3d import Manifold

from .base import Mechanism
from .lathe import lathe
from .motion import CollisionPair, Motion, MotionResult, Parts, RestGap
from ..limits import DEFAULT_LIMITS, PrintLimits

HIT = 1e-3          # mm^3, overlap that counts as a collision
SUNK = 1.0          # mm, a pin's cone runs on into its ring, so that the two are one solid
STEP = 0.05         # mm, between the places a ring is pushed to
LATE = 0.05         # mm over the play worked out: faces are flat, and a touch counts from HIT only
CONE = 64           # sides of a pin


@dataclass(frozen=True)
class GimbalRings(Mechanism):
    """A fixed hoop and `n_rings` rings in it, the middle open. Each ring turns right round on two
    pins in the next one out; every pair of pins is square to the last, the first along y.

    Outside and inside each ring is a slice of a ball about the common centre, so that the gap is
    the same however it is turned. The pins are 45 deg cones in conical sockets: lying down they
    print without supports. A cone moves `play` before it touches, more than its own gap; the
    rings' gap is wider than that, so that only pins ever rub."""
    outer_r: float = 22.0           # the hoop, outside: a plain cylinder
    height: float = 10.0            # of hoop and rings
    n_rings: int = 3                # that turn
    wall: float = 3.5               # of hoop and rings, from the centre outward, at mid height
    edge: float = 1.6               # the innermost ring's wall at its edges: it holds no socket
    pin: float = 2.0                # how far a cone stands out of its ring, and its radius there
    pin_gap: float = 0.3            # pin to socket, square to the cone
    gap: float = 0.52               # ring to ring, from the centre outward
    foot: float = 0.3               # the first layer's edges along the gaps stand back this much
    segments: int = 160

    @property
    def play(self) -> float:
        """How far a ring moves before its pins stop it, along them or across."""
        return float(self.pin_gap * np.sqrt(2))

    @property
    def skin(self) -> float:
        """What is left of the wall behind a socket's point."""
        return self.wall - (self.pin + self.play - self.gap)

    @property
    def over_pin(self) -> float:
        """What is left of a ring over and under a socket's mouth."""
        return self.height / 2 - (self.pin + self.play - self.gap)

    @property
    def grip(self) -> float:
        """How far a pin still reaches into its socket when its ring is pushed off it."""
        return self.pin - self.gap - self.play

    @property
    def cavities(self) -> list[float]:
        """Radii of the balls the hoop and all rings but the innermost are open to."""
        return [self.outer_r - self.wall - k * (self.wall + self.gap) for k in range(self.n_rings)]

    @property
    def balls(self) -> list[float]:
        """The rings' radii, outside, from the outermost in."""
        return [r - self.gap for r in self.cavities]

    @property
    def bore_r(self) -> float:
        """Radius of the open middle: straight, as a small ball's slice would overhang."""
        if not self.balls:
            return self.outer_r - self.wall
        r, mid = self.balls[-1], self.height / 2
        return float(np.sqrt(r * r - mid * mid) - self.edge) if r > mid else -self.edge

    @property
    def slope_deg(self) -> float:
        """Overhang of the innermost ring at its foot, the steepest, deg from vertical."""
        return float(np.degrees(np.arcsin(min(1.0, self.height / 2 / max(self.balls[-1], 1e-9)))))

    # ---------------------------------------------------------- geometry

    def _slice(self, r: float, foot: float) -> Manifold:
        """A ball's slice about the origin, its edge on the bed `foot` back."""
        mid = self.height / 2
        a = np.arcsin(mid / r)
        z = abs(foot) - mid
        side = [(r * np.cos(t), r * np.sin(t)) for t in np.linspace(-a, a, 65)]
        return lathe([(0, -mid), (side[0][0] - foot, -mid), (np.sqrt(r * r - z * z), z),
                      *(p for p in side if p[1] > z + 1e-6), (0, mid)], self.segments)

    def _cavity(self, r: float) -> Manifold:
        """What a ring is cut with: the slice, wider at the foot, and open above and below."""
        mid = self.height / 2
        rim = float(np.sqrt(r * r - mid * mid))
        return (self._slice(r, -self.foot) + self._disc(rim, mid - 1e-3, mid + 1)
                + self._disc(rim, -mid - 1, -mid + 1e-3))

    def _disc(self, r: float, z0: float, z1: float) -> Manifold:
        return Manifold.cylinder(z1 - z0, r, r, self.segments).translate((0, 0, z0))

    def pins(self, k: int, wider: float = 0.0) -> Manifold:
        """The k-th ring's two cones about the origin; `wider` all round, its sockets."""
        tall = self.pin + wider * np.sqrt(2) + SUNK
        cone = (Manifold.cylinder(tall, tall, 0, CONE).translate((0, 0, self.balls[k] - SUNK))
                .rotate((-90, 0, 0) if self.axis(k) == "y" else (0, 90, 0)))
        return cone + cone.rotate((0, 0, 180))

    @staticmethod
    def axis(k: int) -> str:
        """What the k-th ring turns about."""
        return "yx"[k % 2]

    def build(self) -> tuple[Manifold, list[Manifold]]:
        """(hoop, rings from the outermost in), standing on z = 0 about the z axis."""
        mid = self.height / 2
        solids = [self._disc(self.outer_r, -mid, mid), *(self._slice(r, self.foot) for r in self.balls)]
        for k, cavity in enumerate(self.cavities):
            solids[k] = solids[k] - self._cavity(cavity) - self.pins(k, self.pin_gap)
            solids[k + 1] = solids[k + 1] + self.pins(k)
        bore, foot = self.bore_r, 2 * self.foot
        solids[-1] -= (self._disc(bore, -mid - 1, mid + 1)
                       + Manifold.cylinder(foot, bore + foot, bore, self.segments)
                       .translate((0, 0, -mid - self.foot)))
        hoop, *rings = (m.translate((0, 0, mid)) for m in solids)
        return hoop, rings

    def tumbled(self, rings: list[Manifold], degs: list[float]) -> list[Manifold]:
        """The rings of `build`, each turned on its own pins, carrying all inside it."""
        mid, frame, out = self.height / 2, np.eye(3), []
        for k, (ring, deg) in enumerate(zip(rings, degs, strict=True)):
            c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
            frame = frame @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]] if self.axis(k) == "y"
                                     else [[1, 0, 0], [0, c, -s], [0, s, c]])
            out.append(ring.translate((0, 0, -mid)).transform(np.c_[frame, np.zeros(3)])
                       .translate((0, 0, mid)))
        return out

    # ------------------------------------------------------ verification

    def check_invariants(self, limits: PrintLimits = DEFAULT_LIMITS) -> list[str]:
        errs = []

        def least(what: str, value: float, name: str) -> None:
            need = getattr(limits, name)
            if value < need - 1e-6:
                errs.append(f"{what} {value:.2f} mm < {name} {need:.2f} mm")
        if self.n_rings < 1:
            return ["no ring to turn"]
        least("pin gap", self.pin_gap, "min_gap")
        least("wall behind a socket", self.skin, "min_xy_wall")
        least("ring over a socket", self.over_pin, "min_xy_wall")
        least("innermost ring's edge", self.edge, "min_xy_wall")
        if self.gap <= self.play:
            errs.append(f"rings {self.gap:.2f} mm apart rub before the pins stop them, "
                        f"at {self.play:.2f} mm")
        if self.grip < limits.bead:
            errs.append(f"pins reach only {self.grip:.2f} mm into their sockets when pushed off")
        if self.bore_r <= 0:
            errs.append("no open middle: fewer or thinner rings needed")
        if self.slope_deg > limits.max_slope_deg + 1e-6:
            errs.append(f"innermost ring overhangs {self.slope_deg:.0f} deg > "
                        f"{limits.max_slope_deg:.0f} deg")
        return errs

    def _names(self) -> list[str]:
        return ["hoop", *(f"ring{k + 1}" for k in range(self.n_rings))]

    def part_names(self) -> tuple[str, ...]:
        return tuple(self._names())

    def collision_pairs(self) -> list[CollisionPair]:
        names = self._names()
        return list(zip(names, names[1:]))

    def rest_gaps(self, limits: PrintLimits = DEFAULT_LIMITS) -> list[RestGap]:
        need = max(limits.min_gap, self.pin_gap)
        return [RestGap(a, b, need, tol=0.01, look=need + 1) for a, b in self.collision_pairs()]

    def motions(self, *args, **kwargs) -> list[Motion]:
        """Each ring in the next one out, on its own: what is inside it stays within its ball."""
        mid, found = self.height / 2, []
        for k, (outer, ring) in enumerate(self.collision_pairs()):
            about = (0, 1, 0) if self.axis(k) == "y" else (1, 0, 0)

            def turn(parts: Parts, deg: float, _s, outer=outer, ring=ring, about=about):
                turned = parts[ring].translate((0, 0, -mid)).rotate(tuple(deg * a for a in about))
                return {outer: parts[outer], ring: turned.translate((0, 0, mid))}
            found.append(Motion(f"{ring} turn", np.arange(5.0, 360.0, 5.0), turn,
                                pairs=[(outer, ring)], hit_vol=HIT))
            for i, axis in enumerate("xyz"):
                for way in (1, -1):
                    def push(parts: Parts, d: float, _s, outer=outer, ring=ring, i=i, way=way):
                        by = [0.0, 0.0, 0.0]
                        by[i] = float(way * d)
                        return {outer: parts[outer], ring: parts[ring].translate(tuple(by))}
                    found.append(Motion(
                        f"{ring} push {'+' if way > 0 else '-'}{axis}",
                        np.arange(STEP, 2 * self.height, STEP), push, kind="blocked",
                        pairs=[(outer, ring)], hit_vol=HIT, max_travel=self.play + LATE))
        return found

    def describe(self, motion: Motion, result: MotionResult) -> list[str]:
        ring, _, way = motion.name.partition(" push ")
        if not way:
            return [f"{ring.removesuffix(' turn')} jams when turned {result.fail_q:.0f} deg"]
        if result.stop_q is None:
            return [f"{ring} falls out {way}"]
        return [f"{ring} moves {result.stop_q:.2f} mm {way} > {motion.max_travel:.2f} mm"]
