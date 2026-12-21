"""BayonetSocket: a ring that holds a ball, closed by a bayonet cap (manifold3d)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from manifold3d import CrossSection, Manifold, OpType

from collections.abc import Mapping

from .base import Mechanism
from .lathe import lathe
from .motion import CollisionPair, Motion, MotionResult, Parts, RestGap
from ..limits import DEFAULT_LIMITS, PrintLimits

HIT = 1e-3      # mm^3, overlap that counts as a collision
REST = 0.01     # mm, the cap is lifted this much off the rim it lies on, to turn it
REACH = 30.0    # mm, ball and cap come down from this far above


def height_to_hold(ball_r: float, gap: float, foot: float, hold: float) -> float:
    """The least height at which the ring still holds the ball with the gap `hold` wider than
    drawn: `BayonetSocket.hold` turned round."""
    return float(2 * (np.sqrt((ball_r + gap + hold) ** 2 - ball_r ** 2) + foot))


@dataclass(frozen=True)
class BayonetSocket(Mechanism):
    """A short ring, axis along z, hollowed to a ball's own curve: narrower at both rims than
    the ball, which turns any way but cannot leave.

    The ring's front is a cap, held as a lens is on a camera. Lugs on its collar go down slots
    in the hoop's rim, then turn clockwise under the ledge, past a bump that clicks. Lug and
    ledge meet on 45 deg cones, so hoop and cap (on its front) print without supports. The
    parts are printed apart and put together by hand.
    """
    ball_r: float = 15.0
    gap: float = 0.2                # ball to ring
    height: float = 9.0
    wall: float = 4.0               # ring where it is thinnest, round the ball's equator
    rim: float = 7.2                # top of the hoop's rim; the cap's flange lies on it
    floor: float = 3.0              # bottom of the hoop's pocket for the collar
    collar: float = 1.5             # thickness of the cap's collar round the ball's equator
    lug: float = 1.0                # how far lugs stand out from the collar
    lug_top: float = 4.4            # height where their cone begins
    fit: float = 0.15               # round collar and lugs
    lift: float = 0.2               # under the collar, and between the cones
    n_lugs: int = 3
    lug_deg: float = 30.0
    slot_deg: float = 34.0
    turn: float = 45.0              # deg from open to closed
    bite: float = 0.12              # a lug squeezes past the bump by this: more is tighter
    bump_at: float = 26.5           # deg from the slot's middle to the bump's
    bump_deg: float = 2.5           # its half width
    foot: float = DEFAULT_LIMITS.elephant_foot  # edges on the bed drawn back against it
    bevel: float = 0.4              # cap's outer front edge
    max_play: float = 1.0           # most the ball may shift along the axis
    segments: int = 160

    @property
    def hollow_r(self) -> float:
        return self.ball_r + self.gap

    @property
    def outer_r(self) -> float:
        return self.hollow_r + self.wall

    @property
    def collar_r(self) -> float:
        return self.hollow_r + self.collar

    @property
    def channel_r(self) -> float:
        """Outer radius of the slots and of the channels the lugs turn in."""
        return self.collar_r + self.lug + self.fit

    @property
    def mouth_r(self) -> float:
        """Radius of the ring's openings, front and back."""
        return float(self.hollow(0.0))

    @property
    def _mouth_z(self) -> float:
        """The mouth's edge above the ring's middle, front and back alike."""
        return self.height / 2 - self.foot

    @property
    def play(self) -> float:
        """How far the ball can shift along the axis, either way, till it meets the mouth's
        edge; infinite where it falls out."""
        z = self._mouth_z
        under = z ** 2 - (self.hollow_r ** 2 - self.ball_r ** 2)
        return float(z - np.sqrt(under)) if z > 0 and under >= 0 else float("inf")

    @property
    def hold(self) -> float:
        """How much wider the gap could get before the ball falls out; below 0 it does as
        drawn."""
        return float(np.hypot(self.ball_r, self._mouth_z) - self.ball_r - self.gap)

    @property
    def _cone(self) -> float:
        """r + z on the ledge's underside."""
        return self.lug_top + self.lift + self.collar_r + self.lug

    def hollow(self, z):
        """Radius at height z of the hollow the ball turns in."""
        return np.sqrt(self.hollow_r ** 2 - (z - self.height / 2) ** 2)

    # ---------------------------------------------------------- geometry

    def _around(self, m: Manifold) -> Manifold:
        return Manifold.batch_boolean([m.rotate((0, 0, 360 * k / self.n_lugs))
                                       for k in range(self.n_lugs)], OpType.Add)

    def bumps(self) -> Manifold:
        """What the lugs click past; part of the hoop."""
        tip, deep = self.collar_r + self.lug - self.bite, self.channel_r
        a = np.radians(-self.bump_at + self.bump_deg * np.array([-1, -0.2, 0.2, 1, 1, -1]))
        q = np.array([deep, tip, tip, deep, deep + 0.4, deep + 0.4])
        bump = CrossSection([np.c_[q * np.cos(a), q * np.sin(a)][::-1]])
        z0, z1 = self.floor - 0.2, self.lug_top + 0.6
        return self._around(bump.extrude(z1 - z0).translate((0, 0, z0)))

    def hoop(self) -> Manifold:
        """The ring's back on z = 0, with pocket, slots, channels and bumps."""
        foot, floor, rim, out = self.foot, self.floor, self.rim, self.outer_r
        z = np.array([0, foot, *np.linspace(0.5, floor, 8)])
        r = self.hollow(z) + np.clip(foot - z, 0, None)
        pocket = self.collar_r + self.fit
        hoop = lathe([(out - foot, 0), (out, foot), (out, rim), (pocket, rim), (pocket, floor),
                      *zip(r[::-1], z[::-1])], self.segments)
        deep, inner, cone = self.channel_r, self.collar_r - 0.3, self._cone
        slot = lathe([(inner, floor), (deep, floor), (deep, rim + 1), (inner, rim + 1)],
                     self.segments, -self.slot_deg / 2, self.slot_deg / 2)
        channel = lathe([(inner, floor), (deep, floor), (deep, cone - deep), (inner, cone - inner)],
                        self.segments, -self.turn - self.lug_deg / 2 - 0.5, self.slot_deg / 2)
        return hoop - self._around(slot + channel) + self.bumps()

    def cap(self) -> Manifold:
        """The ring's front as it sits when closed: flange, collar round the ball, lugs."""
        low, h, foot, b = self.floor + self.lift, self.height, self.foot, self.bevel
        z = np.array([*np.linspace(h / 2, h - foot, 14), h])
        r = self.hollow(z) + np.clip(z - h + foot, 0, None)
        cap = lathe([(self.hollow_r, low), (self.collar_r, low), (self.collar_r, self.rim),
                     (self.outer_r, self.rim), (self.outer_r, h - b), (self.outer_r - b, h),
                     *zip(r[::-1], z[::-1])], self.segments)
        out, inner = self.collar_r + self.lug, self.collar_r - 0.3
        lug = lathe([(inner, low), (out, low), (out, self.lug_top),
                     (inner, self.lug_top + out - inner)], self.segments,
                    -self.turn - self.lug_deg / 2, -self.turn + self.lug_deg / 2)
        return cap + self._around(lug)

    # ------------------------------------------------------ verification

    def check_invariants(self, limits: PrintLimits = DEFAULT_LIMITS) -> list[str]:
        errs = []
        if min(self.gap, self.fit, self.lift) <= 0:
            errs.append("no clearance: gap, fit and lift must be above 0")
        for what, wall in (("hoop behind the lugs", self.outer_r - self.channel_r),
                           ("collar", self.collar)):
            if wall < limits.min_xy_wall - 1e-6:
                errs.append(f"{what} {wall:.2f} mm < min_xy_wall {limits.min_xy_wall:.2f} mm")
        ledge = self.rim - (self._cone - self.collar_r - self.fit)      # at its thin inner edge
        for what, skin in (("cap's flange", self.height - self.rim), ("hoop's floor", self.floor),
                           ("ledge over the lugs", ledge)):
            if skin < limits.load_z_wall - 1e-6:
                errs.append(f"{what} {skin:.2f} mm < load_z_wall {limits.load_z_wall:.2f} mm")
        if self.ball_r - self.mouth_r <= self.gap:
            errs.append(f"ring's mouth only {self.ball_r - self.mouth_r:.2f} mm narrower than the "
                        f"ball: does not hold it")
        if self.lug <= 2 * self.fit:
            errs.append(f"lugs {self.lug:.2f} mm deep do not catch under the ledge")
        if self.slot_deg <= self.lug_deg:
            errs.append("slots no wider than the lugs")
        if self.turn <= (self.slot_deg + self.lug_deg) / 2:
            errs.append("closed lugs still reach into their slots")
        if self.n_lugs * (self.turn + (self.slot_deg + self.lug_deg) / 2) >= 360:
            errs.append("channels run into the next slot")
        if not (self.slot_deg / 2 < self.bump_at - self.bump_deg
                and self.bump_at + self.bump_deg < self.turn - self.lug_deg / 2):
            errs.append("bumps must lie between the slot and the closed lug")
        strain = self.bite / (self.collar_r + self.lug)
        if self.bite <= 0:
            errs.append("bumps do not reach the lugs: no click")
        elif strain > limits.pla_max_strain:
            errs.append(f"bite strains the ring {strain:.1%} > {limits.pla_max_strain:.1%}")
        return errs

    def part_names(self) -> tuple[str, ...]:
        return ("ball", "body", "cap")

    def rest_gaps(self, limits: PrintLimits = DEFAULT_LIMITS) -> list[RestGap]:
        return []

    def collision_pairs(self) -> list[CollisionPair]:
        return [("ball", "body"), ("ball", "cap"), ("cap", "body")]

    def motions(self, *args, **kwargs) -> list[Motion]:
        centre = (0, 0, self.height / 2)
        neg_centre = (0, 0, -self.height / 2)

        def cap_insert_pose(parts: Parts, d: float, _s) -> dict[str, Manifold]:
            return {
                "ball": parts["ball"],
                "body": parts["body"],
                "cap": parts["cap"].rotate((0, 0, self.turn)).translate((0, 0, d)),
            }

        def ball_pull_pose(way: int, tilt_deg: int):
            def pose(parts: Parts, d: float, _s) -> dict[str, Manifold]:
                tilted = parts["ball"].translate(neg_centre).rotate((tilt_deg, 0, 0))
                return {
                    "ball": tilted.translate((0, 0, centre[2] + way * d)),
                    "body": parts["body"],
                    "cap": parts["cap"],
                }
            return pose

        motions_list = [
            Motion(
                name="cap_insert",
                samples=np.arange(REST, REACH, 0.25),
                pose=cap_insert_pose,
                kind="clear",
                pairs=[("cap", ("body", "ball"))],
                hit_vol=HIT,
            ),
        ]
        pull_samples = np.arange(self.max_play, 0, -0.1)
        for way, side in ((1, "front"), (-1, "back")):
            for x in range(0, 91, 15):
                motions_list.append(
                    Motion(
                        name=f"ball_pull_{side}_{x}",
                        samples=pull_samples,
                        pose=ball_pull_pose(way, x),
                        kind="blocked",
                        pairs=[("ball", ("body", "cap"))],
                        hit_vol=HIT,
                        reported_in_extra=True,
                    )
                )
        return motions_list

    def describe(self, motion: Motion, result: MotionResult) -> list[str]:
        if motion.name == "cap_insert":
            return ["cap does not go in from the front"]
        return super().describe(motion, result)

    def check_mechanics(
        self,
        parts: Parts,
        *,
        limits: PrintLimits = DEFAULT_LIMITS,
    ) -> list[str]:
        return super().check_mechanics(parts, limits=limits)

    def check_extra(
        self,
        parts: Parts,
        *args,
        results: Mapping[str, MotionResult],
        limits: PrintLimits = DEFAULT_LIMITS,
        **kwargs,
    ) -> list[str]:
        """`parts['ball']` arrives seated at the socket centre (0, 0, height / 2).
        `parts['body']` is the hoop, `parts['cap']` is the closed cap, each with whatever
        is built onto it."""
        def clash(a, b):
            return (a ^ b).volume() > HIT

        errs: list[str] = []
        seated, body, cap = parts["ball"], parts["body"], parts["cap"]
        centre = (0, 0, self.height / 2)
        ball0 = seated.translate((0, 0, -self.height / 2))

        # ball goes in from the front
        if any(clash(seated.translate((0, 0, d)), body) for d in np.arange(REST, REACH, 0.25)):
            errs.append("ball does not go in from the front")

        # cap twists under the ledge (against body - bumps) and clicks past bumps
        bumps = self.bumps()
        still = (body - bumps) + seated
        turns = np.linspace(self.turn, 0, int(np.ceil(self.turn)) + 1)
        turning = [cap.rotate((0, 0, a)).translate((0, 0, REST)) for a in turns]
        stuck = next((a for a, c in zip(turns, turning) if clash(c, still)), None)
        if stuck is not None:
            errs.append(f"cap jams {stuck:.0f} deg before closed")
        touched = [clash(c, body ^ bumps) for c in turning]
        if not any(touched):
            errs.append("cap does not click: nothing touches the bumps")
        for touches, name in ((touched[0], "open"), (touched[-1], "closed")):
            if touches:
                errs.append(f"bumps press on the {name} cap")

        # closed cap stays put
        if not clash(cap.rotate((0, 0, -2)).translate((0, 0, REST)), body):
            errs.append("closed cap turns on: nothing stops it")
        if not any(clash(cap.translate((0, 0, d)), body)
                   for d in np.arange(0.05, 2 * self.lift + 0.1, 0.05)):
            errs.append("closed cap lifts off")

        # the ball turns any way, and is held both ways
        whole = body + cap
        least = min(whole.min_gap(ball0.rotate((x, 0, z)).translate(centre), 2 * self.gap)
                    for x in range(0, 181, 30) for z in (0, 45, 90))
        if least < self.gap - 0.01:
            errs.append(f"ball comes within {least:.2f} mm of the ring < gap {self.gap:.2f} mm")
        for side in ("front", "back"):
            if any(not results[f"ball_pull_{side}_{x}"].ok for x in range(0, 91, 15)):
                errs.append(f"ball goes {self.max_play:.1f} mm out of the {side} unstopped")
        return errs
