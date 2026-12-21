"""TBarJoint: rigid T-bar toggle in a lip-roofed pocket."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from .base import Joint
from .motion import CollisionPair, Motion, MotionResult, Parts, RestGap
from ..limits import DEFAULT_LIMITS, PrintLimits
from .solids import box, moved, overlap


@dataclass(frozen=True)
class TBarJoint(Joint):
    """Rigid T-bar toggle + underside pocket with end-wall stem channel and roof lips.

    Nothing flexes, so nothing fatigues: the T enters from the open underside, bears
    against `end_wall` under chain tension, and is trapped vertically by `lip` roofs
    while a top window leaves fingertip space to push it back down when slackened.
    """
    thickness: float
    width: float
    end_wall: float = 1.6
    side_wall: float = 1.2
    roof_z: float = 2.6
    lip: float = 1.2
    fit: float = 0.2
    stem_w: float = 3.2
    bar_w: float = 3.0
    chamber_slack: float = 0.4
    pull_slack: float = 0.5
    min_window: float = 3.0
    min_lip_overlap: float = 0.8

    @property
    def yc(self) -> float:
        return self.width / 2

    @property
    def bar_t(self) -> float:
        return self.roof_z - self.fit

    @property
    def channel_w(self) -> float:
        return self.stem_w + 2 * self.fit

    @property
    def chamber_l(self) -> float:
        return self.bar_w + 2 * self.fit + self.chamber_slack

    @property
    def bar_x(self) -> float:
        return self.end_wall + self.fit

    @property
    def pocket_len(self) -> float:
        return self.end_wall + self.chamber_l

    @property
    def chamber_y(self) -> tuple[float, float]:
        return (self.side_wall, self.width - self.side_wall)

    @property
    def bar_y(self) -> tuple[float, float]:
        return (self.side_wall + self.fit, self.width - self.side_wall - self.fit)

    @property
    def win_y(self) -> tuple[float, float]:
        return (self.side_wall + self.lip, self.width - self.side_wall - self.lip)

    @property
    def bearing_width(self) -> float:
        """Solid end-wall overlap per side of the stem channel that the crossbar pulls against."""
        return ((self.bar_y[1] - self.bar_y[0]) - self.channel_w) / 2

    @property
    def lip_overlap(self) -> float:
        """Roof lip width covering each end of the crossbar."""
        return min(self.win_y[0] - self.bar_y[0], self.bar_y[1] - self.win_y[1])

    # ---------------------------------------------------------- geometry

    def cut_pocket(self, body_solid, x_mouth: float):
        """Cut stem channel, crossbar chamber, and top fingertip window from `body_solid`."""
        ch = x_mouth + self.end_wall
        r = body_solid - box(
            x_mouth - 1, ch + 0.1,
            self.yc - self.channel_w / 2, self.yc + self.channel_w / 2,
            -1, self.roof_z,
        )
        r -= box(ch, ch + self.chamber_l, *self.chamber_y, -1, self.roof_z)
        r -= box(ch, ch + self.chamber_l, *self.win_y, -1, self.thickness + 1)
        return r

    def build_tbar(self, x_overlap: float, x_mouth: float):
        """Build rigid stem (from `x_overlap`) + crossbar seated relative to `x_mouth`."""
        b = x_mouth + self.bar_x
        stem = box(
            x_overlap, b + self.bar_w,
            self.yc - self.stem_w / 2, self.yc + self.stem_w / 2,
            0, self.bar_t,
        )
        bar = box(b, b + self.bar_w, *self.bar_y, 0, self.bar_t)
        return stem + bar

    # ------------------------------------------------------ verification

    def check_invariants(self, limits: PrintLimits = DEFAULT_LIMITS) -> list[str]:
        errs = []
        for attr in ("end_wall", "side_wall", "stem_w", "bar_w"):
            val = getattr(self, attr)
            if val < limits.min_xy_wall - 1e-6:
                errs.append(f"{attr} {val:.2f} mm < min_xy_wall {limits.min_xy_wall:.2f} mm")
        roof = self.thickness - self.roof_z
        if roof < limits.load_z_wall - 1e-6:
            errs.append(f"roof thickness {roof:.2f} mm < load_z_wall {limits.load_z_wall:.2f} mm")
        if self.fit < limits.min_gap - 1e-6:
            errs.append(f"fit {self.fit:.2f} mm < min_gap {limits.min_gap:.2f} mm")
        if self.bearing_width < limits.min_xy_wall - 1e-6:
            errs.append(
                f"bar bearing width {self.bearing_width:.2f} mm < "
                f"min_xy_wall {limits.min_xy_wall:.2f} mm"
            )
        if self.lip_overlap < self.min_lip_overlap - 1e-6:
            errs.append(
                f"roof lip overlap {self.lip_overlap:.2f} mm < {self.min_lip_overlap:.2f} mm"
            )
        win_w = self.win_y[1] - self.win_y[0]
        if win_w < self.min_window - 1e-6 or self.chamber_l < self.min_window - 1e-6:
            errs.append(
                f"release window {self.chamber_l:.2f} x {win_w:.2f} mm < "
                f"fingertip {self.min_window:.2f} mm"
            )
        return errs

    def part_names(self) -> tuple[str, str]:
        return ("bar", "pocket")

    def collision_pairs(self) -> list[CollisionPair]:
        return [("bar", "pocket")]

    def rest_gaps(self, limits: PrintLimits = DEFAULT_LIMITS) -> list[RestGap]:
        return []

    def motions(self, *args, step: float = 0.25, **kwargs) -> list[Motion]:
        # Rigid drop-in / underside insertion sweep (dz = 0 also checks closed clearance)
        n_steps = int(self.thickness / step) + 2
        samples = tuple(round(i * step, 4) for i in range(n_steps))
        return [
            Motion(
                name="drop_in",
                samples=samples,
                pose=lambda p, dz, _s: {"pocket": moved(p["pocket"], dz=dz), "bar": p["bar"]},
                kind="clear",
                hit_vol=1e-6,
            ),
            # Chain-tension pull retention (+x)
            Motion(
                name="pull",
                samples=(self.pull_slack,),
                pose=lambda p, dx, _s: {"pocket": moved(p["pocket"], dx), "bar": p["bar"]},
                kind="blocked",
                hit_vol=0.05,
            ),
        ]

    def describe(self, motion: Motion, result: MotionResult) -> list[str]:
        if motion.name == "drop_in":
            return [f"T-bar jams {result.fail_q:.2f} mm along underside insertion path"]
        if motion.name == "pull":
            return ["T-bar pulls out along chain tension direction"]
        return super().describe(motion, result)

    def check_mechanics(
        self,
        parts: Parts,
        *,
        x_mouth_closed: float | None = None,
        step: float = 0.25,
        limits: PrintLimits = DEFAULT_LIMITS,
    ) -> list[str]:
        return super().check_mechanics(
            parts, x_mouth_closed=x_mouth_closed, step=step, limits=limits
        )

    def check_extra(self, parts: Parts, *args,
                    results: Mapping[str, MotionResult],
                    limits: PrintLimits = DEFAULT_LIMITS,
                    x_mouth_closed: float | None = None,
                    **kwargs) -> list[str]:
        errs = []
        # Roof retention (-z on pocket = +z on bar)
        if overlap(moved(parts["pocket"], dz=-0.4), parts["bar"]) <= 0.05:
            errs.append("T-bar escapes upward through pocket roof")

        if x_mouth_closed is not None:
            bx = x_mouth_closed + self.bar_x
            col = box(bx + 0.2, bx + self.bar_w - 0.2, *self.win_y, 0, self.thickness + 1)
            if overlap(parts["pocket"], col) >= 1e-6:
                errs.append("release window obstructed above crossbar")
        return errs
