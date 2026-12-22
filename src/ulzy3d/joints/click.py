"""ClickRing: a flat print-in-place ring that clicks round a hub (manifold3d)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from manifold3d import CrossSection, Manifold

from ..limits import DEFAULT_LIMITS, SLICER_FOOT, PrintLimits
from .base import Mechanism
from .beam import cantilever_strain
from .lathe import lathe
from .motion import CollisionPair, Motion, MotionResult, Parts, RestGap

HIT = 1e-3              # mm^3, overlap that counts as a collision
FINGERS = 3             # they hold the ring in the middle, whichever way it is pushed
FLAT = 0.1              # mm, the ridge's edge: no knife
BEND_STEP = 0.05        # mm
PLA_E = 3000.0          # N/mm^2, printed PLA, about
FRICTION = 0.25         # PLA on PLA, about


@dataclass(frozen=True)
class ClickRing(Mechanism):
    """A ring round a hub, axis along z, printed flat and in place: hold one, turn the other.

    Three springy fingers, arcs cut from the hub, stand on the bed and reach into teeth inside the
    ring: each tooth that passes bends them in and lets them snap back. Above them the hub slopes
    out at 45 deg, so it prints without supports and its front is closed, and ends in a ridge that
    runs in a groove of the ring and holds it, up and down.

    Radii and heights follow from the ring's: see the properties, outside in.
    """
    outer_r: float = 23.3
    bore_r: float = 12.4            # of the hole through the hub
    n_teeth: int = 36               # clicks a turn
    ring_wall: float = 3.2          # of the ring, behind the teeth
    tooth: float = 1.0              # how deep the teeth are
    gap: float = 0.3                # hub to ring, radially
    rest_gap: float = 0.25          # the fingers' tips to the teeth, at rest
    finger: float = 1.5             # thickness of the fingers: how hard it clicks
    finger_h: float = 2.8           # their height, and the teeth's
    finger_deg: float = 49.0        # how long they are, root to tip
    tip_r: float = 0.9              # radius of their round tips
    shoulder: float = 0.8           # how far the face reaches out over the body
    catch: float = 0.6              # how far the ridge reaches under the ring's edges
    chamfer: float = 0.4            # of the face's edges
    foot: float = 0.2               # the first layers' edges, but the fingers', are drawn back this much ...
    foot_h: float = 0.3             # ... so high up, so that squashed first layers do not weld
    max_play: float = 0.6           # most the ring may shift along the axis
    segments: int = 160

    # ---------------------------------------------------------- outside in

    @property
    def valley_r(self) -> float:
        return self.outer_r - self.ring_wall

    @property
    def peak_r(self) -> float:
        return self.valley_r - self.tooth

    @property
    def slope(self) -> float:
        """Of a tooth's side against the way it runs past the bottom of its valley, rad."""
        half = np.pi / self.n_teeth         # from a valley to a peak
        return float(np.arctan2(self.valley_r - self.peak_r * np.cos(half), self.peak_r * np.sin(half)))

    @property
    def tip_at(self) -> float:
        """Radius the round tips' centres are at: `rest_gap` from both sides of a valley."""
        return float(self.valley_r - (self.tip_r + self.rest_gap) / np.cos(self.slope))

    @property
    def bend(self) -> float:
        """How far a finger bends in to pass a tooth."""
        return self.tip_at + self.tip_r - self.peak_r

    @property
    def body_r(self) -> float:
        return self.peak_r - self.gap

    @property
    def finger_r(self) -> float:
        """The fingers' outside: back from the teeth, which only the tips touch."""
        return self.body_r - self.gap

    @property
    def slot_r(self) -> float:
        """Where the room behind the fingers ends: the gap is left when they are bent."""
        return self.finger_r - self.finger - self.bend - self.gap

    @property
    def face_r(self) -> float:
        return self.body_r + self.shoulder

    @property
    def ridge_r(self) -> float:
        return self.face_r + self.gap + self.catch

    @property
    def ridge_z(self) -> float:
        """45 deg up from the back of the fingers' slots."""
        return self.finger_h + self.ridge_r - self.slot_r

    @property
    def height(self) -> float:
        return self.ridge_z + FLAT + self.ridge_r - self.face_r + self.chamfer

    @property
    def window_deg(self) -> float:
        """What is cut from the body for a finger and its tip."""
        return float(self.finger_deg + np.degrees((self.tip_r + 2 * self.gap) / self.tip_at))

    # ---------------------------------------------------------- the click

    @property
    def lever(self) -> float:
        return float(np.radians(self.finger_deg) * (self.finger_r - self.finger / 2))

    @property
    def push(self) -> float:
        """N, what bends one finger past a tooth. An estimate: a straight beam of PLA."""
        return PLA_E * self.finger_h * self.finger ** 3 * self.bend / (4 * self.lever ** 3)

    @property
    def torque(self) -> float:
        """N mm, about what a click takes, on a tooth's side with friction."""
        return float(FINGERS * self.push * self.peak_r * np.tan(self.slope + np.arctan(FRICTION)))

    # ---------------------------------------------------------- geometry

    def _circle(self, r: float) -> CrossSection:
        return CrossSection.circle(r, self.segments)

    def _round(self, s: CrossSection) -> CrossSection:
        for_all = [s.rotate(k * 360 / FINGERS) for k in range(FINGERS)]
        return for_all[0] + for_all[1] + for_all[2]

    def _windows(self, r: float) -> CrossSection:
        a = np.radians(np.linspace(0, self.window_deg, 40))
        way = np.column_stack([np.cos(a), np.sin(a)])
        return self._round(CrossSection([np.vstack([r * way, self.slot_r * way[::-1]])]))

    def _finger(self, bend: float) -> CrossSection:
        """One, from the x axis on, its tip `bend` mm in: bent as a beam held at the root."""
        u = np.linspace(0, 1, 40)
        a, by = np.radians(self.finger_deg) * u, bend * (3 * u ** 2 - u ** 3) / 2
        way = np.column_stack([np.cos(a), np.sin(a)])
        out, back = (r - by[:, None] for r in (self.finger_r, self.finger_r - self.finger))
        arc = CrossSection([np.vstack([out * way, (back * way)[::-1]])])
        root = CrossSection.square((self.finger, 1)).translate((self.finger_r - self.finger, -0.9))
        tip = CrossSection.circle(self.tip_r, 48).translate(tuple((self.tip_at - bend) * way[-1]))
        return arc + (root ^ self._circle(self.finger_r)) + tip

    def _standing(self, s: CrossSection, height: float) -> Manifold:
        """From the bed, its first layers drawn back. Not for fingers: the slicer draws those back as well,
        and the outer lines of the next layer would lie on air."""
        return (s.offset(-self.foot).extrude(self.foot_h)
                + s.extrude(height - self.foot_h).translate((0, 0, self.foot_h)))

    def hub(self) -> Manifold:
        h, top, c = self.finger_h, self.height, self.chamfer
        fingers = self._round(self._finger(0.0))
        low = self._circle(self.body_r) - self._circle(self.bore_r) - self._windows(self.outer_r) + fingers
        out = self.ridge_r - self.body_r
        upper = lathe([(self.bore_r, h), (self.body_r, h), (self.body_r, self.ridge_z - out),
                       (self.ridge_r, self.ridge_z), (self.ridge_r, self.ridge_z + FLAT),
                       (self.face_r, top - c), (self.face_r - c, top), (self.bore_r + c, top),
                       (self.bore_r, top - c)], self.segments)
        s, far = self.slot_r, self.outer_r
        under = lathe([(s - 1, h - 1), (far, h - 1), (far, h + far - s), (s, h)], self.segments)
        return self._standing(low, h) + fingers.extrude(h) + (upper - (self._windows(self.outer_r).extrude(top) ^ under))

    def ring(self) -> Manifold:
        h, z, g = self.finger_h, self.ridge_z, self.gap
        a = np.radians(self.finger_deg) + np.arange(2 * self.n_teeth) * np.pi / self.n_teeth
        r = np.where(np.arange(2 * self.n_teeth) % 2, self.peak_r, self.valley_r)
        teeth = CrossSection([np.column_stack([r * np.cos(a), r * np.sin(a)])])
        lip, deep, top = self.face_r + g, self.ridge_r + g, self.height
        room = lathe([(0, h), (lip, h), (lip, z - self.catch - g), (deep, z), (deep, z + FLAT),
                      (lip, z + FLAT + deep - lip), (lip, top + 1), (0, top + 1)], self.segments)
        upper = Manifold.cylinder(top - h, self.outer_r, self.outer_r, self.segments).translate((0, 0, h))
        return self._standing(self._circle(self.outer_r) - teeth, h) + (upper - room)

    def build(self) -> tuple[Manifold, Manifold]:
        """(hub, ring), standing on z = 0 about the z axis."""
        return self.hub(), self.ring()

    def bent(self, hub: Manifold, bend: float) -> Manifold:
        """`hub`, whatever is on it, its fingers bent in."""
        room = self._windows(self.outer_r).extrude(self.finger_h)
        return (hub - room) + self._round(self._finger(bend)).extrude(self.finger_h)

    # ------------------------------------------------------ verification

    def check_invariants(self, limits: PrintLimits = DEFAULT_LIMITS) -> list[str]:
        errs = []

        def least(what: str, value: float, name: str, limit: float) -> None:
            if value < limit - 1e-6:
                errs.append(f"{what} {value:.2f} mm < {name} {limit:.2f} mm")

        least("gap", self.gap, "min_gap", limits.min_gap)
        least("gap at the tips", self.rest_gap, "min_gap", limits.min_gap)
        least("tips to the ring's edge over them", self.face_r + self.gap - self.tip_at - self.tip_r,
              "min_gap", limits.min_gap)
        least("fingers", self.finger, "min_xy_wall", limits.min_xy_wall)
        least("fingers' feet", self.finger - 2 * SLICER_FOOT, "min_bed_contact", limits.min_bed_contact)
        least("ring behind the teeth", self.ring_wall, "min_xy_wall", limits.min_xy_wall)
        least("ring behind the ridge", self.outer_r - self.ridge_r - self.gap, "min_xy_wall",
              limits.min_xy_wall)
        least("hub behind the fingers", self.slot_r - self.bore_r, "min_xy_wall", limits.min_xy_wall)
        between = np.radians(360 / FINGERS - self.window_deg) * self.slot_r
        least("hub between the fingers", float(between), "min_xy_wall", limits.min_xy_wall)
        if self.n_teeth % FINGERS:
            errs.append(f"{self.n_teeth} teeth: no multiple of {FINGERS}, the fingers click by turns")
        if self.bend <= self.rest_gap:
            errs.append(f"fingers bend {self.bend:.2f} mm: too little to click")
        if self.catch <= self.gap:
            errs.append(f"ridge catches {self.catch:.2f} mm, no more than the ring slides aside, "
                        f"{self.gap:.2f} mm")
        if (strain := cantilever_strain(self.bend, self.finger, self.lever)) > limits.pla_max_strain:
            errs.append(f"fingers' strain {strain:.2%} > {limits.pla_max_strain:.2%}")
        return errs

    def part_names(self) -> tuple[str, str]:
        return ("hub", "ring")

    def collision_pairs(self) -> list[CollisionPair]:
        return [("hub", "ring")]

    def rest_gaps(self, limits: PrintLimits = DEFAULT_LIMITS) -> list[RestGap]:
        return [RestGap("hub", "ring", limits.min_gap)]

    def motions(self, *args, **kwargs) -> list[Motion]:
        """The slack is how far the fingers are bent; when the ring is pulled, how far it slides
        aside."""
        pitch = 360 / self.n_teeth
        most = self.bend + BEND_STEP
        bends = [float(b) for b in np.arange(0, most + BEND_STEP, BEND_STEP)]
        aside = [(0.0, 0.0), *((float(self.gap * np.cos(a)), float(self.gap * np.sin(a)))
                               for a in np.arange(12) * np.pi / 6)]
        made: dict[float, tuple[Manifold, Manifold]] = {}       # bend: hub, the same bent

        def bent(hub: Manifold, bend: float) -> Manifold:
            if bend not in made or made[bend][0] is not hub:
                made[bend] = hub, self.bent(hub, bend)
            return made[bend][1]

        def turn(parts: Parts, deg: float, bend: float) -> dict[str, Manifold]:
            return {**parts, "hub": bent(parts["hub"], bend), "ring": parts["ring"].rotate((0, 0, deg))}

        def pull(way: int):
            return lambda parts, d, s: {**parts, "hub": bent(parts["hub"], most),
                                        "ring": parts["ring"].translate((*s, way * d))}

        pulls = [Motion(name=f"ring_{name}", samples=np.arange(0.1, self.height, 0.1), pose=pull(way),
                        kind="blocked", pairs=self.collision_pairs(), hit_vol=HIT,
                        max_travel=self.max_play, slack=aside)
                 for way, name in ((1, "up"), (-1, "down"))]
        return [
            Motion(name="click", samples=np.linspace(0, pitch, 21), pose=turn, hit_vol=HIT,
                   slack=bends, search="min", require_peak_slack=True, require_slack_at_end=0.0),
            # by no multiple of the teeth: each time they stand elsewhere
            Motion(name="turn", samples=np.arange(0.7 * pitch, 360, 0.7 * pitch), pose=turn, hit_vol=HIT,
                   slack=(most,)),
            *pulls]

    def check_slack_limit(self, peak_slack: float, motion: Motion, limits: PrintLimits) -> list[str]:
        strain = cantilever_strain(peak_slack, self.finger, self.lever)
        return [] if strain <= limits.pla_max_strain else [
            f"fingers' strain {strain:.2%} > {limits.pla_max_strain:.2%} at a tooth"]

    def describe(self, motion: Motion, result: MotionResult) -> list[str]:
        what, _, way = motion.name.partition("_")
        if what == "click":
            if result.fail_q is not None:
                return [f"ring jams {result.fail_q:.1f} deg into a click"]
            return ["ring does not click: no tooth bends the fingers"]
        if what == "turn":
            return [f"ring jams when turned {result.fail_q:.0f} deg"]
        if result.stop_q is None:
            return [f"ring comes off {way}"]
        return [f"ring slides {result.stop_q:.1f} mm {way} > {self.max_play:.1f} mm"]
