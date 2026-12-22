"""GenevaRing: a dial that steps a ring round it, one slot a turn, one way only (manifold3d)."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from manifold3d import CrossSection, JoinType, Manifold, OpType

from ..limits import DEFAULT_LIMITS, SLICER_FOOT, PrintLimits
from .base import Mechanism
from .beam import cantilever_strain
from .lathe import lathe
from .motion import CollisionPair, Motion, MotionResult, Parts, RestGap

HIT = 1e-3              # mm^3, overlap that counts as a collision
BEND_STEP = 0.1         # mm
PLA_E = 3000.0          # N/mm^2, printed PLA, about
FRICTION = 0.25         # PLA on PLA, about
ROOT, ROOT_STEP = 0.6, 0.2      # lock and pin widen so much where they join the dial, in steps
INTO = 1.5              # deg, how far fingers and tabs run on into what they are cut from
SIDES = 60              # straight sides of a finger


def raised(s: CrossSection, z0: float, z1: float) -> Manifold:
    return s.extrude(z1 - z0).translate((0, 0, z0))


def around(s: CrossSection, n: int) -> CrossSection:
    return CrossSection.batch_boolean([s.rotate(k * 360 / n) for k in range(n)], OpType.Add)


def _polar(r, deg) -> np.ndarray:
    a = np.radians(deg)
    return np.c_[r * np.cos(a), r * np.sin(a)]


def _strip(outer, inner, deg) -> CrossSection:
    """Between two radii, or two lists of them, along `deg`."""
    return CrossSection([np.vstack([_polar(outer, deg), _polar(inner, deg)[::-1]])])


def _eased(s: CrossSection, r: float) -> CrossSection:
    """Its inner corners stay, its outer ones are rounded: of what is cut out, the roots of fingers."""
    return s.offset(-r, JoinType.Round, 2, 32).offset(r, JoinType.Round, 2, 32)


@dataclass(frozen=True)
class GenevaRing(Mechanism):
    """An internal Geneva: a dial in a ring, the wheel, both turning clockwise seen from the front. A
    whole turn of the dial moves the wheel on by one slot, for the most of it, and holds it still for the
    rest. Printed apart, each part flat, and put together by hand: wheel in the case, dial in the wheel,
    lid pressed down over both.

    The pin under the dial runs in the wheel's slots. Between steps the lock, a crescent on the other
    side of the dial, stands in a hollow of the wheel: it is a disc less all that the wheel sweeps. The
    wheel runs on a rail of the case, nearer the middle than its rim: less friction to overcome.

    Springy fingers in the wheel's rim trail behind it and drop into notches of the case, one a step.
    That clicks, and stops it turning back. The lid's edge has springy tabs too, whose teeth snap into a
    groove of the case; a key at the top stops it turning. To open it, a fingernail goes under the lid's
    edge in a notch of the case, across from the key; pulled, the dial's shoulder lifts the lid too.

    The front looks up, the wheel's middle is on the z axis, the dial's below it, at (0, -centre). As
    built it is in the middle of a rest, the pin above the dial's middle. Radii and heights follow from
    the fields: see the properties.
    """
    n_slots: int = 6
    centre: float = 15.0            # wheel's middle to the dial's
    pin_r: float = 1.5
    slot_gap: float = 0.15          # pin to slot, either side
    slot_spare: float = 0.6         # the slots are longer than the pin reaches
    gap: float = 0.2                # lock to wheel
    wall: float = 1.2               # least of the wheel between a hollow and a slot
    wheel_r: float = 37.4
    floor: float = 1.2              # of the case
    plate: float = 2.4              # of the wheel
    dot: float = 0.8                # what stands on the wheel and rubs on the lid, how high ...
    dot_r: float = 1.2              # ... and wide
    lid_gap: float = 0.4            # over it
    lid: float = 2.8
    # the wheel's rail
    rail: float = 1.5               # wide
    rail_h: float = 0.8
    rail_gap: float = 0.2
    rim_gap: float = 0.5            # the rim to the case: it is not to touch
    # the dial
    sun_r: float = 12.0
    flange: float = 1.2             # its shoulder's reach, 45 deg, under the lid
    flange_low: float = 0.2         # of the shoulder's straight edge
    dial_gap: float = 0.2           # round it
    cone_gap: float = 0.3           # over the shoulder
    stands_out: float = 3.0         # over the lid
    chamfer: float = 0.4            # of its front edge
    # the ratchet
    fingers: int = 3
    finger: float = 1.68            # thickness: how hard it clicks
    finger_deg: float = 34.0        # root to tip
    tooth_deg: float = 4.5          # and of that the tooth's slope
    catch: float = 0.8              # how far the tooth stands in its notch
    notch_gap: float = 0.25         # and what is left before it
    slack_deg: float = 2.5          # the tip comes to rest so far past the notch's face: over `lag_deg`
    # the lid's hold
    ledge: float = 1.5              # of the case, under the lid's edge
    lid_fit: float = 0.2
    tabs: int = 6
    tab: float = 1.68               # thickness: how hard the lid snaps
    tab_deg: float = 28.0
    tab_tooth_deg: float = 6.0
    snap: float = 0.8               # how far the teeth stand out
    snap_z: float = 1.2             # height of their middle in the lid
    snap_gap: float = 0.2
    key_w: float = 4.0
    key: float = 0.8
    pry_w: float = 12.0             # the notch for a fingernail ...
    pry: float = 1.0                # ... and how far under the lid it goes
    edge: float = 0.6               # bevel of the case's front edge ...
    edge_low: float = 0.4           # ... and of the one it lies on
    foot: float = 0.2               # wheel's and lid's first layers are drawn back this much, but for arms ...
    foot_h: float = 0.2             # ... so high up, whole layers: squashed, they would close the gaps
    max_twist: float = 3.0          # deg, most the wheel may be twisted in a rest, or turned back
    max_lift: float = 0.6           # mm, most that lid, wheel and dial may rise
    segments: int = 160

    # ---------------------------------------------------------- outlines' sizes

    @property
    def step(self) -> float:
        return 360 / self.n_slots

    @property
    def crank(self) -> float:
        """Radius the pin runs at: so that it enters a slot along it, without a knock."""
        return float(self.centre * np.sin(np.radians(self.step / 2)))

    @property
    def mouth_r(self) -> float:
        """Where it enters, from the wheel's middle."""
        return float(self.centre * np.cos(np.radians(self.step / 2)))

    @property
    def bore_r(self) -> float:
        """The wheel's inside."""
        return self.mouth_r + self.gap

    @property
    def slot(self) -> float:
        """Half its width."""
        return self.pin_r + self.slot_gap

    @property
    def slot_end(self) -> float:
        """How far out the slots reach."""
        return self.centre + self.crank + self.slot_spare + self.slot

    @property
    def lock_r(self) -> float:
        return self.crank - self.slot - self.gap - self.wall

    @property
    def hollow_end(self) -> float:
        """How far out the hollows reach."""
        return self.centre + self.lock_r + self.gap

    @property
    def rail_r(self) -> float:
        """The rail's inside: a wall is left between slots and groove."""
        return self.slot_end + self.wall + self.rail_gap

    @property
    def groove(self) -> tuple[float, float]:
        return self.rail_r - self.rail_gap, self.rail_r + self.rail + self.rail_gap

    @property
    def groove_z(self) -> tuple[float, float]:
        """In the wheel's plate: where its 45 deg roof begins and ends."""
        side = self.rail_h + 0.1
        return side, side + (self.groove[1] - self.groove[0]) / 2 - 0.2

    @property
    def bend(self) -> float:
        """How far a finger's tip goes in to pass from notch to notch."""
        return self.catch + 0.1

    @property
    def lag_deg(self) -> float:
        """How far short of its rest the pin may leave the wheel, with all play against it."""
        return float(np.degrees((self.slot_gap + self.rail_gap + self.dial_gap) / self.mouth_r))

    @property
    def finger_back_r(self) -> float:
        """The wheel behind a finger."""
        return self.wheel_r - self.finger - self.bend - 0.3

    @property
    def dots_at(self) -> float:
        return self.finger_back_r - self.dot_r - 0.1

    @property
    def wall_r(self) -> float:
        return self.wheel_r + self.rim_gap

    @property
    def lid_r(self) -> float:
        return self.wall_r + self.ledge

    @property
    def tab_bend(self) -> float:
        return self.snap - self.lid_fit + 0.1

    @property
    def tab_back_r(self) -> float:
        return self.lid_r - self.tab - self.tab_bend - 0.3

    @property
    def case_r(self) -> float:
        return self.lid_r + self.snap + self.snap_gap + self.wall

    @property
    def lip(self) -> float:
        """Of the case over the lid's groove, at its edge; behind it it is thicker, 45 deg."""
        return self.lid - self.snap_z - 0.3 - (self.snap + self.snap_gap - self.lid_fit)

    @property
    def shoulder_r(self) -> float:
        return self.sun_r + self.flange

    # ---------------------------------------------------------- heights

    @property
    def wheel_z(self) -> float:
        """The wheel's front."""
        return self.floor + self.plate

    @property
    def lid_z(self) -> float:
        return self.wheel_z + self.dot + self.lid_gap

    @property
    def top(self) -> float:
        """The lid's front, and the case's."""
        return self.lid_z + self.lid

    @property
    def shoulder_z(self) -> float:
        """The dial's shoulder; lock and pin under it stand on the case's floor."""
        return self.lid_z + 0.2

    @property
    def cone_z(self) -> float:
        return self.shoulder_z + self.flange_low + self.flange

    @property
    def height(self) -> float:
        return self.top + self.stands_out

    # ---------------------------------------------------------- how hard

    def _push(self, height: float, thick: float, lever: float, bend: float) -> float:
        """N at the tip of a finger. An estimate: a straight beam of PLA."""
        return PLA_E * height * thick ** 3 * bend / (4 * lever ** 3)

    @property
    def finger_lever(self) -> float:
        return float(np.radians(self.finger_deg) * (self.wheel_r - self.finger / 2))

    @property
    def tab_lever(self) -> float:
        return float(np.radians(self.tab_deg) * (self.lid_r - self.tab / 2))

    @property
    def click(self) -> float:
        """N, about what presses each finger out when it is bent most."""
        return self._push(self.plate, self.finger, self.finger_lever, self.bend)

    @property
    def snap_force(self) -> float:
        """N, about what it takes to press the lid on, or to pull it off."""
        each = self._push(self.lid, self.tab, self.tab_lever, self.tab_bend)
        return float(self.tabs * each * np.tan(np.pi / 4 + np.arctan(FRICTION)))

    # ---------------------------------------------------------- how it moves

    def wheel_turn(self, q: float) -> float:
        """Deg the wheel has turned, clockwise, for a dial turned q deg clockwise from mid-rest."""
        half = self.step / 2
        p = np.radians(np.clip(q % 360 - 180, -90 - half, 90 + half))       # 0: pin deepest in its slot
        s = np.sin(np.radians(half))
        return float(self.step * (q // 360) + half + np.degrees(np.arctan2(s * np.sin(p), 1 + s * np.cos(p))))

    def dial_turned(self, dial: Manifold, q: float) -> Manifold:
        c = self.centre
        return dial.translate((0, c, 0)).rotate((0, 0, -float(q))).translate((0, -c, 0))

    # ---------------------------------------------------------- outlines

    def circle(self, r: float) -> CrossSection:
        return CrossSection.circle(r, self.segments)

    def wheel_outline(self) -> CrossSection:
        """Without its ratchet, at rest: a hollow over the dial."""
        c, w, far = self.centre, self.slot, self.slot_end - self.slot
        start = self.bore_r - 3
        slot = CrossSection.square((far - start, 2 * w)).translate((start, -w)) + self.circle(w).translate((far, 0))
        # one slot half a step from the dial, which is below
        slots = around(slot.rotate(-90 + self.step / 2), self.n_slots)
        hollows = around(self.circle(self.lock_r + self.gap).translate((0, -c)), self.n_slots)
        return self.circle(self.wheel_r) - self.circle(self.bore_r) - slots - hollows

    @property
    def lock(self) -> CrossSection:
        """About the dial's middle."""
        return _lock(self.n_slots, self.centre, self.pin_r, self.slot_gap, self.gap, self.wall, self.segments)

    def _stem(self) -> CrossSection:
        return self.lock + self.circle(self.pin_r).translate((0, self.crank))

    @property
    def _finger_tip(self) -> float:
        """Deg; the fingers lie about 0 deg and so on round, each behind its root as the wheel turns."""
        return self.finger_deg / 2

    def finger_room(self) -> CrossSection:
        deg = np.linspace(-self.finger_deg / 2, self._finger_tip + 2, SIDES)
        return around(_eased(_strip(self.wheel_r + 3, self.finger_back_r, deg), 0.6), self.fingers)

    def _fingers(self, bend: float) -> CrossSection:
        """Their tips `bend` mm in: bent as beams held at the root."""
        deg = np.linspace(-self.finger_deg / 2 - INTO, self._finger_tip, SIDES)
        u = np.clip((deg - deg[0] - INTO) / self.finger_deg, 0, 1)
        out = self.wheel_r - bend * (3 * u ** 2 - u ** 3) / 2
        tooth = (self.rim_gap + self.catch) * np.clip((deg - deg[-1]) / self.tooth_deg + 1, 0, 1)
        return around(_strip(out + tooth, out - self.finger, deg), self.fingers)

    def dots(self) -> CrossSection:
        """Half a step from the slots, over the hollows: what rubs on the lid."""
        return around(CrossSection.circle(self.dot_r, 48).translate((self.dots_at, 0)), self.n_slots)

    def _notches(self) -> CrossSection:
        """In the case's wall, one a step: a slope to ride out by, and a face that stops the tip."""
        tip, deep = self._finger_tip, self.wall_r + self.catch + self.notch_gap
        line = _polar(np.array([self.wall_r - 0.1, deep, deep, self.wall_r - 1]),
                      np.array([tip - self.tooth_deg - 1, tip - 0.5, tip + self.slack_deg, tip + self.slack_deg]))
        return around(CrossSection([line]), self.n_slots)

    def _all_tabs(self, one: CrossSection) -> CrossSection:
        """The left a mirror of the right, all tips away from the key: whole beside what is up there, and
        the lowest near the nail's notch. `one`, about 0 deg, has its tip on."""
        back = one.mirror((0, 1))
        turns = [k * 360 / self.tabs for k in range(self.tabs)]
        right = CrossSection.batch_boolean([back.rotate(a) for a in turns if np.cos(np.radians(a)) > 1e-6], OpType.Add)
        return right + right.mirror((1, 0))

    def tab_room(self) -> CrossSection:
        deg = np.linspace(-self.tab_deg / 2, self.tab_deg / 2 + 1.8, SIDES)
        return self._all_tabs(_eased(_strip(self.lid_r + 3, self.tab_back_r, deg), 0.4))

    def _tabs(self, bend: float) -> CrossSection:
        deg = np.linspace(-self.tab_deg / 2 - INTO, self.tab_deg / 2, SIDES)
        u = np.clip((deg - deg[0] - INTO) / self.tab_deg, 0, 1)
        out = self.lid_r - bend * (3 * u ** 2 - u ** 3) / 2
        return self._all_tabs(_strip(out, out - self.tab, deg))

    def _key(self, more: float = 0.0) -> CrossSection:
        """At the top."""
        w, start = self.key_w + 2 * more, self.lid_r - 5
        return CrossSection.square((w, self.lid_r + self.key + more - start)).translate((-w / 2, start))

    # ---------------------------------------------------------- parts

    def _standing(self, s: CrossSection, z0: float, z1: float) -> Manifold:
        """Its first layers drawn back. Not for fingers and tabs: the slicer draws those back as well, and
        the outer lines of the next layer would lie on air. The gaps beside them are wide enough."""
        return raised(s.offset(-self.foot), z0, z0 + self.foot_h) + raised(s, z0 + self.foot_h, z1)

    def _snaps(self, more: float = 0.0, up: float = 0.0) -> Manifold:
        """All round, 45 deg above and below: the tabs' teeth, or `more` out and `up` higher and lower,
        the groove for them."""
        reach, flat, deep = self.snap + more, 0.2 + up, 3.0
        r, z = self.lid_r, self.lid_z + self.snap_z
        return lathe([(r - deep, z - flat - deep - reach), (r + reach, z - flat), (r + reach, z + flat),
                      (r - deep, z + flat + deep + reach)], self.segments)

    def _bent_tabs(self, bend: float) -> Manifold:
        end = self.tab_deg / 2
        at = self._all_tabs(_strip(self.lid_r + 3, self.lid_r - self.tab / 2,
                                   np.linspace(end - self.tab_tooth_deg, end, 12)))
        k = 1 - bend / (self.lid_r + self.snap)         # the teeth go in as far as the tips
        teeth = (self._snaps() ^ raised(at, self.lid_z + self.foot_h, self.top)).scale((k, k, 1))
        return raised(self._tabs(bend), self.lid_z, self.top) + teeth

    def case(self) -> Manifold:
        out = self.circle(self.case_r)
        rail = self.circle(self.rail_r + self.rail) - self.circle(self.rail_r)
        wall = (raised(out - self.circle(self.wall_r) - self._notches(), 0, self.lid_z)
                + raised(out - self.circle(self.lid_r + self.lid_fit) - self._key(self.lid_fit), self.lid_z, self.top))
        groove = self._snaps(self.snap_gap, 0.1) ^ raised(out, self.lid_z, self.top)
        r, e, low = self.case_r, self.edge, self.edge_low
        bevelled = lathe([(0, 0), (r - low, 0), (r, low), (r, self.top - e), (r - e, self.top), (0, self.top)],
                         self.segments)
        pry = CrossSection.square((self.pry_w, 10)).translate((-self.pry_w / 2, -self.wall_r - 9.5))
        whole = raised(out, 0, self.floor) + raised(rail, 0, self.floor + self.rail_h) + (wall - groove)
        return (whole ^ bevelled) - raised(pry, self.lid_z - self.pry, self.top + 1)

    def wheel(self) -> Manifold:
        z, f, (g0, g1), (z0, z1) = self.floor, self.foot, self.groove, self.groove_z
        half = z1 - z0
        low = z + self.foot_h
        groove = lathe([(g0 - f, z - 1), (g1 + f, z - 1), (g1 + f, low), (g1, low), (g1, z + z0),
                        (g1 - half, z + z1), (g0 + half, z + z1), (g0, z + z0), (g0, low), (g0 - f, low)],
                       self.segments)
        fingers = self._fingers(0.0)
        s = self.wheel_outline() - self.finger_room() + fingers
        dots = raised(self.dots(), self.wheel_z - 0.1, self.wheel_z + self.dot)
        return self._standing(s, z, self.wheel_z) + raised(fingers, z, self.wheel_z) - groove + dots

    def dial(self) -> Manifold:
        z, r, c, top = self.shoulder_z, self.sun_r, self.chamfer, self.height
        knob = lathe([(0, z), (self.shoulder_r, z), (self.shoulder_r, z + self.flange_low), (r, self.cone_z),
                      (r, top - c), (r - c, top), (0, top)], self.segments)
        stem = self._stem()
        roots = [raised(stem.offset(float(t + ROOT_STEP), JoinType.Round, 2, 32), z - ROOT + t, z + 0.1)
                 for t in np.arange(0, ROOT - 1e-9, ROOT_STEP)]
        return Manifold.batch_boolean([knob, raised(stem, self.floor, z + 0.1), *roots],
                                      OpType.Add).translate((0, -self.centre, 0))

    def lid_plate(self) -> Manifold:
        g, z = self.dial_gap, self.cone_z - self.dial_gap + self.cone_gap
        r0, r1 = self.shoulder_r + g, self.sun_r + g
        s = self.circle(self.lid_r) - self.tab_room() + self._tabs(0.0) + self._key()
        low = self.lid_z + self.foot_h
        hole = lathe([(0, self.lid_z - 1), (r0 + self.foot, self.lid_z - 1), (r0 + self.foot, low), (r0, low),
                      (r0, z - self.flange), (r1, z), (r1, self.top + 1), (0, self.top + 1)], self.segments)
        return (self._standing(s, self.lid_z, self.top) + self._bent_tabs(0.0)
                - hole.translate((0, -self.centre, 0)))

    def build(self) -> dict[str, Manifold]:
        """The parts by name, put together."""
        return {"case": self.case(), "wheel": self.wheel(), "dial": self.dial(), "lid": self.lid_plate()}

    def bent_wheel(self, wheel: Manifold, bend: float) -> Manifold:
        """`wheel`, whatever is on it, its fingers bent in."""
        return ((wheel - raised(self.finger_room(), self.floor, self.wheel_z))
                + raised(self._fingers(bend), self.floor, self.wheel_z))

    def bent_lid(self, lid: Manifold, bend: float) -> Manifold:
        """`lid`, whatever is on it, its tabs bent in."""
        return (lid - raised(self.tab_room(), self.lid_z, self.top)) + self._bent_tabs(bend)

    # ------------------------------------------------------ verification

    def check_invariants(self, limits: PrintLimits = DEFAULT_LIMITS) -> list[str]:
        errs = []

        def least(what: str, value: float, name: str, limit: float) -> None:
            if value < limit - 1e-6:
                errs.append(f"{what} {value:.2f} mm < {name} {limit:.2f} mm")

        for what, value in (("gap at the lock", self.gap), ("gap at the pin", self.slot_gap),
                            ("gap at the rail", self.rail_gap), ("gap round the dial", self.dial_gap),
                            ("gap at the dial's cone", self.cone_gap * np.sqrt(0.5)),
                            ("gap round the lid", self.lid_fit)):
            least(what, value, "turn_fit", limits.turn_fit)
        wall = limits.min_xy_wall
        least("wheel between hollow and slot", self.wall, "min_xy_wall", wall)
        least("slots' spare length", self.slot_spare, "play of wheel and dial", self.rail_gap + self.dial_gap)
        least("wheel between rail and fingers", self.finger_back_r - self.groove[1], "min_xy_wall", wall)
        least("wheel over the rail", self.plate - self.groove_z[1], "load_z_wall", limits.load_z_wall)
        least("pin, which stands across the layers,", 2 * self.pin_r, "two walls", 2 * wall)
        least("case's floor", self.floor, "load_z_wall", limits.load_z_wall)
        least("fingers", self.finger, "min_xy_wall", wall)
        least("tabs", self.tab, "min_xy_wall", wall)
        for what, thick in (("fingers'", self.finger), ("tabs'", self.tab)):
            least(f"{what} feet", thick - 2 * SLICER_FOOT, "min_bed_contact", limits.min_bed_contact)
        least("rail", self.rail, "min_xy_wall", wall)
        least("case behind the lid's groove", self.case_r - self.lid_r - self.snap - self.snap_gap, "min_xy_wall", wall)
        least("case behind the notches", self.case_r - self.wall_r - self.catch - self.notch_gap, "min_xy_wall", wall)
        least("lid to the wheel's wall, past the dial's shoulder",
              self.tab_back_r - self.centre - self.shoulder_r - self.dial_gap, "min_xy_wall", wall)
        least("dial round the pin", self.shoulder_r - self.crank - self.pin_r, "the pin's root", ROOT)
        least("teeth's hold on the case", self.snap - self.lid_fit, "a line", limits.bead)
        least("case over the lid's groove", self.lip, "min_z_wall", limits.min_z_wall)
        least("nail's notch under the lid", self.pry, "finger_catch", limits.finger_catch)
        least("lid over the wheel, where the nail's notch opens", self.dot + self.lid_gap, "the notch", self.pry)
        if self.tabs % 4 != 2:
            errs.append(f"{self.tabs} tabs: one would be under the key or in the nail's notch, or both sides differ")
        if self.lock_r <= 0 or self.lock.offset(-wall / 2).is_empty():
            errs.append(f"lock thinner than min_xy_wall {wall:.2f} mm")
        if self.slack_deg < self.lag_deg:
            errs.append(f"fingers may stop short of their notches: slack {self.slack_deg:.2f} deg < "
                        f"what the wheel may lag, {self.lag_deg:.2f} deg")
        if self.n_slots % self.fingers:
            errs.append(f"{self.fingers} fingers do not land together in {self.n_slots} notches")
        for what, thick, lever, bend in (("fingers", self.finger, self.finger_lever, self.bend),
                                         ("tabs", self.tab, self.tab_lever, self.tab_bend)):
            if (strain := cantilever_strain(bend, thick, lever)) > limits.pla_max_strain:
                errs.append(f"{what}' strain {strain:.2%} > {limits.pla_max_strain:.2%}")
        return errs

    def part_names(self) -> tuple[str, ...]:
        return ("case", "wheel", "dial", "lid")

    def collision_pairs(self) -> list[CollisionPair]:
        return [("wheel", "case"), ("wheel", "dial"), ("wheel", "lid"), ("dial", "case"), ("dial", "lid")]

    def rest_gaps(self, limits: PrintLimits = DEFAULT_LIMITS) -> list[RestGap]:
        """None: printed apart, they stand on one another."""
        return []

    def motions(self, *args, **kwargs) -> list[Motion]:
        """Slack is how far fingers or tabs are bent; when the wheel is twisted, where the dial is."""
        made: dict[tuple[str, float], tuple[Manifold, Manifold]] = {}      # part, bend: it, the same bent

        def bent(parts: Parts, name: str, bend: float) -> Manifold:
            key, m = (name, bend), parts[name]
            if key not in made or made[key][0] is not m:
                made[key] = m, (self.bent_wheel if name == "wheel" else self.bent_lid)(m, bend)
            return made[key][1]

        def turned(m: Manifold, clockwise: float) -> Manifold:
            return m.rotate((0, 0, -float(clockwise)))

        def turn(parts: Parts, q: float, bend: float) -> dict[str, Manifold]:
            return {**parts, "wheel": turned(bent(parts, "wheel", bend), self.wheel_turn(q)),
                    "dial": self.dial_turned(parts["dial"], q)}

        def ride(parts: Parts, deg: float, bend: float) -> dict[str, Manifold]:
            return {**parts, "wheel": turned(bent(parts, "wheel", bend), deg)}

        def twist(way: int):
            return lambda parts, deg, q: {**parts, "wheel": turned(parts["wheel"], way * deg),
                                          "dial": self.dial_turned(parts["dial"], q)}

        def lift(name: str):
            return lambda parts, d, _: {**parts, name: parts[name].translate((0, 0, float(d)))}

        def press(parts: Parts, d: float, bend: float) -> dict[str, Manifold]:
            return {**parts, "lid": bent(parts, "lid", bend).translate((0, 0, float(d)))}

        def tilt(parts: Parts, deg: float, bend: float) -> dict[str, Manifold]:
            """Lifted at the nail's notch, it tips about the key's outer edge, and takes the loose dial along."""
            at = (0, self.lid_r + self.key, self.lid_z)

            def tipped(m: Manifold) -> Manifold:
                return m.translate([-x for x in at]).rotate((-float(deg), 0, 0)).translate(at)
            return {**parts, "lid": tipped(bent(parts, "lid", bend)), "dial": tipped(parts["dial"])}

        def spun(way: int):
            return lambda parts, deg, _: {**parts, "lid": turned(parts["lid"], way * deg)}

        def bends(most: float) -> list[float]:
            return [float(b) for b in np.append(np.arange(0, most - 1e-9, BEND_STEP), most)]

        half = self.step / 2
        resting = [float(q) for q in np.arange(-(90 - half) + 2, 90 - half, 4)]
        wheel_case, lid_case = [("wheel", "case")], [("lid", "case")]
        ups, twists = np.arange(0.05, 3, 0.05), np.arange(0.25, 12, 0.25)
        return [
            Motion("turn", np.arange(0, 361, 4), turn, hit_vol=HIT, slack=(0.0, self.bend)),
            Motion("click", np.arange(0, self.step + 0.5, 1.0), ride, pairs=wheel_case, hit_vol=HIT,
                   slack=bends(self.bend), search="min", require_peak_slack=True, require_slack_at_end=0.0),
            Motion("turn_back", twists, lambda parts, deg, _: ride(parts, -deg, 0.0), kind="blocked",
                   pairs=wheel_case, hit_vol=HIT, max_travel=self.max_twist),
            *(Motion(f"hold_{name}", twists, twist(way), kind="blocked", pairs=[("wheel", "dial")],
                     hit_vol=HIT, max_travel=self.max_twist, slack=resting)
              for way, name in ((1, "on"), (-1, "back"))),
            Motion("lid_on", np.append(np.arange(self.lid + 1, 0, -0.2), 0.0), press, hit_vol=HIT,
                   pairs=[("lid", "case"), ("lid", "wheel"), ("lid", "dial")], slack=bends(self.tab_bend),
                   search="min", require_peak_slack=True, require_slack_at_end=0.0),
            Motion("lid_off", np.arange(0, 4.1, 0.25), tilt,
                   pairs=[("lid", "case"), ("dial", "wheel"), ("dial", "case")], hit_vol=HIT, slack=bends(self.tab_bend), search="min"),
            Motion("lid_up", ups, lift("lid"), kind="blocked", pairs=lid_case, hit_vol=HIT, max_travel=self.max_lift),
            *(Motion(f"{name}_up", ups, lift(name), kind="blocked", pairs=[(name, "lid")], hit_vol=HIT,
                     max_travel=self.max_lift) for name in ("wheel", "dial")),
            *(Motion(f"lid_turn_{name}", twists, spun(way), kind="blocked", pairs=lid_case, hit_vol=HIT,
                     max_travel=self.max_twist) for way, name in ((1, "on"), (-1, "back"))),
        ]

    def describe(self, motion: Motion, result: MotionResult) -> list[str]:
        name, (what, _, way) = motion.name, motion.name.partition("_")
        if name == "turn":
            return [f"jams with the dial turned {result.fail_q:.0f} deg"]
        if name == "click":
            if result.fail_q is not None:
                return [f"ratchet jams with the wheel turned {result.fail_q:.0f} deg"]
            return ["ratchet does not click: nothing bends the fingers"]
        if name == "lid_off":
            return [f"lid cannot be lifted by its edge: stuck {result.fail_q:.1f} deg up"]
        if name == "lid_on":
            if result.fail_q is not None:
                return [f"lid does not go on: stuck {result.fail_q:.1f} mm up"]
            return ["lid does not snap in: nothing bends its tabs"]
        by = f"{result.stop_q:.2f}" if result.stop_q is not None else ""
        if way == "up":
            return [f"{what} comes off" if not by else f"{what} lifts {by} mm > {self.max_lift:.2f}"]
        if name == "turn_back":
            does = "wheel turns back"
        else:
            does = "lid turns" if what == "lid" else f"wheel is not held at rest, {way}"
        return [does if not by else f"{does}: by {by} deg > {self.max_twist:.2f}"]


@lru_cache(maxsize=64)
def _lock(n_slots: int, centre: float, pin_r: float, slot_gap: float, gap: float, wall: float,
          segments: int) -> CrossSection:
    """A disc less all that the wheel sweeps. Kept: it takes long, and depends on these alone."""
    g = GenevaRing(n_slots=n_slots, centre=centre, pin_r=pin_r, slot_gap=slot_gap, gap=gap, wall=wall,
                   segments=segments)
    left = g.circle(g.lock_r)
    near = g.wheel_outline() ^ g.circle(g.hollow_end + 1)       # no more of the wheel gets to it
    grown = near.offset(gap, JoinType.Round, 2, 32).simplify(1e-3)
    for q in np.arange(90 - g.step / 2, 270 + g.step / 2 + 0.5, 1.0):
        left -= grown.rotate(-g.wheel_turn(q)).translate((0, centre)).rotate(float(q))
    return max(left.decompose(), key=lambda p: p.area(), default=CrossSection())
