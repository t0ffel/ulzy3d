"""CantileverSnap and the teeth it catches with: RampBarb, DiamondDetent (build123d)."""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from build123d import Box, Polygon, Pos, Rot, extrude

from .base import Joint
from .beam import cantilever_strain
from ..limits import DEFAULT_LIMITS, PrintLimits
from .solids import box


def squeezes(limit: float, step: float = 0.1) -> list[float]:
    """Candidate inward prong deflections 0..limit at resolution `step`."""
    if limit < 0:
        return [0.0]
    return [round(i * step, 4) for i in range(int(limit / step + 1e-9) + 1)]


# =============================================== Detent / Barb Profiles


@dataclass(frozen=True)
class RampBarb:
    """Asymmetric ramp barb on a cantilever prong edge: vertical catch face at `x_catch`
    standing `height` proud of the prong edge, ramping smoothly back over `length` toward +x."""
    height: float
    length: float
    z_range: tuple[float, float]
    prong_w: float
    fit: float = 0.2

    def barb(self, x_catch: float, y_edge: float, side: int):
        """Build one ramp barb whose root runs through the prong so booleans overlap by volume."""
        x1 = x_catch + self.length
        root = y_edge - side * self.prong_w
        plan = Polygon(
            (x_catch, root),
            (x_catch, y_edge + side * self.height),
            (x1, y_edge),
            (x1, root),
            align=None,
        )
        b = extrude(plan, self.z_range[1] - self.z_range[0], dir=(0, 0, 1))
        return Pos(0, 0, self.z_range[0]) * b

    def check_invariants(self, limits: PrintLimits = DEFAULT_LIMITS) -> list[str]:
        errs = []
        if self.height <= self.fit:
            errs.append(f"barb height {self.height:.2f} mm <= fit {self.fit:.2f} mm (will not catch)")
        if self.z_range[1] - self.z_range[0] < limits.load_z_wall - 1e-6:
            errs.append(
                f"barb Z thickness {self.z_range[1] - self.z_range[0]:.2f} mm < "
                f"load_z_wall {limits.load_z_wall:.2f} mm"
            )
        if self.length < limits.min_xy_wall - 1e-6:
            errs.append(f"barb length {self.length:.2f} mm < min_xy_wall {limits.min_xy_wall:.2f} mm")
        return errs


@dataclass(frozen=True)
class DiamondDetent:
    """45-degree diamond prism tooth + matching groove detent.

    All faces slope at 45 degrees so horizontal teeth and grooves print cleanly without
    supports, while vertical release forces cam the cantilever prongs inward smoothly.
    """
    tooth_h: float = 0.8
    groove_gap: float = 0.3
    length: float = 3.0
    fit: float = 0.2
    thickness: float | None = None

    @property
    def groove_h(self) -> float:
        """Groove half-diagonal."""
        return self.tooth_h + self.groove_gap

    @property
    def normal_gap(self) -> float:
        """Perpendicular clearance between 45-degree tooth and groove faces."""
        return self.groove_gap / math.sqrt(2)

    @staticmethod
    def prism(x0: float, x1: float, y: float, z: float, half: float):
        """Prism along X whose cross-section is a 45-deg square of half-diagonal `half`."""
        s = half * math.sqrt(2)
        return Pos((x0 + x1) / 2, y, z) * Rot(45, 0, 0) * Box(x1 - x0, s, s)

    def tooth(self, x0: float, y_edge: float, zc: float):
        return self.prism(x0, x0 + self.length, y_edge, zc, self.tooth_h)

    def groove(self, x0: float, x1: float, y_wall: float, zc: float):
        return self.prism(x0, x1, y_wall, zc, self.groove_h)

    def check_invariants(self, limits: PrintLimits = DEFAULT_LIMITS) -> list[str]:
        errs = []
        if self.fit < limits.min_gap - 1e-6:
            errs.append(f"detent fit {self.fit:.2f} mm < min_gap {limits.min_gap:.2f} mm")
        if self.normal_gap < limits.min_gap - 1e-6:
            errs.append(
                f"diamond groove normal gap {self.normal_gap:.2f} mm < "
                f"min_gap {limits.min_gap:.2f} mm (teeth would fuse in grooves)"
            )
        if self.tooth_h - self.fit < 0.5 - 1e-6:
            errs.append(
                f"diamond tooth engagement {self.tooth_h - self.fit:.2f} mm < 0.50 mm"
            )
        if self.length < limits.min_xy_wall - 1e-6:
            errs.append(
                f"diamond tooth length {self.length:.2f} mm < min_xy_wall {limits.min_xy_wall:.2f} mm"
            )
        if self.thickness is not None:
            lip = self.thickness / 2 - self.groove_h
            if lip < limits.load_z_wall - 1e-6:
                errs.append(
                    f"groove vertical lip {lip:.2f} mm < load_z_wall {limits.load_z_wall:.2f} mm"
                )
        return errs


# ======================================================== CantileverSnap


@dataclass(frozen=True)
class CantileverSnap(Joint):
    """Symmetric two-prong in-plane cantilever fork with compliant snap simulation.

    Flexes in the XY print plane (loading continuous perimeter extrusions rather than
    Z layer bonds). Pairs with `RampBarb` (linear push-in snap) or `DiamondDetent`
    (linear or rotational fold-over camming snap).
    """
    prong_w: float
    prong_l: float
    prong_t: float
    outer_w: float
    deflection: float
    lever: float
    fit: float = 0.2
    detent: RampBarb | DiamondDetent | None = None
    pull_slack: float = 0.5

    @property
    def slot_width(self) -> float:
        """Clear inner slot between the two prongs available for inward flex."""
        return self.outer_w - 2 * self.prong_w

    @property
    def max_squeeze(self) -> float:
        """Maximum inward travel per prong before the two prongs touch at the centreline."""
        return self.slot_width / 2

    def strain(self, deflection: float | None = None) -> float:
        """Outer-fiber bending strain at `deflection` (defaults to nominal `self.deflection`)."""
        d = self.deflection if deflection is None else deflection
        return cantilever_strain(d, self.prong_w, self.lever)

    # ---------------------------------------------------------- geometry

    def fork(self, x_overlap: float, x_fork: float, yc: float, z0: float = 0.0,
             tooth_fn: Callable[[int, float], object] | None = None, squeeze: float = 0.0):
        """Build the two symmetric prongs from `x_overlap` (inside the root plate so booleans
        fuse by volume) to `x_fork + prong_l`, shifted inward by `squeeze`."""
        prongs = []
        for side in (+1, -1):
            edge = yc + side * self.outer_w / 2
            y0, y1 = sorted((edge, edge - side * self.prong_w))
            prong = box(x_overlap, x_fork + self.prong_l, y0, y1, z0, z0 + self.prong_t)
            if tooth_fn is not None:
                tooth = tooth_fn(side, edge)
                if tooth is not None:
                    prong += tooth
            prongs.append(Pos(0, -side * squeeze, 0) * prong)
        return prongs[0] + prongs[1]

    # ------------------------------------------------------ trajectories

    @staticmethod
    def linear_trajectory(start_dx: float, step: float = 0.25):
        """Linear insertion steps from `dx = start_dx` down to `0.0` (moving catch along +x)."""
        steps = []
        dx = start_dx
        while dx > 1e-9:
            d = round(dx, 4)
            steps.append((d, lambda catch, prong, d=d: (Pos(d, 0, 0) * catch, prong)))
            dx -= step
        steps.append((0.0, lambda catch, prong: (catch, prong)))
        return steps

    @staticmethod
    def fold_trajectory(hinge_x: float, hinge_z: float,
                        angles: Sequence[float] = (-30, -20, -15, -12, -10, -8,
                                                   -7, -6, -5, -4, -3, -2, -1, 0)):
        """Rotational fold-over steps turning the prong piece about `(hinge_x, *, hinge_z)`."""
        def turn(deg: float):
            xf = Pos(hinge_x, 0, hinge_z) * Rot(0, deg, 0) * Pos(-hinge_x, 0, -hinge_z)
            return lambda catch, prong, xf=xf: (catch, xf * prong)

        return [(float(deg), turn(float(deg))) for deg in angles]

    def sweep_insertion(self, catch_closed, prong_fn: Callable[[float], object],
                        trajectory: Sequence[tuple[float, Callable]],
                        squeeze_limit: float | None = None,
                        squeeze_step: float = 0.1) -> list[tuple[float, float | None]]:
        """Record minimum inward prong squeeze required to avoid collision at each pose.

        Returns `[(pose_param, needed_squeeze)]`; `needed_squeeze` is `None` if no allowed
        deflection avoids interference (i.e. the joint jams).
        """
        limit = self.max_squeeze if squeeze_limit is None else min(squeeze_limit, self.max_squeeze)
        candidates = squeezes(limit, squeeze_step)
        cache_prongs: dict[float, object] = {}

        def get_prong(sq: float):
            if sq not in cache_prongs:
                cache_prongs[sq] = prong_fn(sq)
            return cache_prongs[sq]

        def clear(pose: Callable, i: int) -> bool:
            c_pose, p_pose = pose(catch_closed, get_prong(candidates[i]))
            return (c_pose & p_pose).volume < 1e-6

        # The need changes little from pose to pose, so search outwards from the last one
        # (each check is a slow exact boolean). Assumes more squeeze never adds a collision;
        # where that fails the need may come out too high, but a jam is only reported once
        # every candidate collides.
        profile = []
        at = 0
        for param, pose in trajectory:
            if clear(pose, at):
                while at > 0 and clear(pose, at - 1):
                    at -= 1
                need = at
            else:
                others = [*range(at + 1, len(candidates)), *range(at)]
                need = next((i for i in others if clear(pose, i)), None)
                at = at if need is None else need
            profile.append((param, None if need is None else candidates[need]))
        return profile

    # ------------------------------------------------------ verification

    def check_invariants(self, limits: PrintLimits = DEFAULT_LIMITS) -> list[str]:
        errs = []
        if self.prong_w < limits.min_xy_wall - 1e-6:
            errs.append(f"prong_w {self.prong_w:.2f} mm < min_xy_wall {limits.min_xy_wall:.2f} mm")
        if self.prong_t < limits.load_z_wall - 1e-6:
            errs.append(
                f"prong_t {self.prong_t:.2f} mm < load_z_wall {limits.load_z_wall:.2f} mm"
            )
        if self.fit < limits.min_gap - 1e-6:
            errs.append(f"fit {self.fit:.2f} mm < min_gap {limits.min_gap:.2f} mm")
        if self.deflection <= self.fit:
            errs.append(
                f"deflection {self.deflection:.2f} mm <= fit {self.fit:.2f} mm (no positive catch)"
            )
        if self.slot_width < 2 * self.deflection - 1e-6:
            errs.append(
                f"slot_width {self.slot_width:.2f} mm < 2 * deflection {2 * self.deflection:.2f} mm "
                "(prongs collide before clearing barbs/teeth)"
            )
        if self.lever <= 0:
            errs.append(f"lever {self.lever:.2f} mm must be positive")
        else:
            eps = self.strain()
            if eps > limits.pla_max_strain + 1e-9:
                errs.append(
                    f"nominal prong strain {eps:.2%} > pla_max_strain {limits.pla_max_strain:.2%}"
                )
        if self.detent is not None:
            errs.extend(self.detent.check_invariants(limits))
        return errs

    def check_mechanics(self, catch_closed, prong_fn: Callable[[float], object],
                        trajectory: Sequence[tuple[float, Callable]],
                        *,
                        squeeze_limit: float | None = None,
                        squeeze_step: float = 0.1,
                        release_squeeze: float | None = None,
                        release_trajectory: Sequence[tuple[float, Callable]] | None = None,
                        retain_offsets: Sequence[tuple[float, float, float]] | None = None,
                        limits: PrintLimits = DEFAULT_LIMITS) -> list[str]:
        errs = []
        profile = self.sweep_insertion(
            catch_closed, prong_fn, trajectory,
            squeeze_limit=squeeze_limit, squeeze_step=squeeze_step,
        )
        stuck = [p for p, need in profile if need is None]
        if stuck:
            errs.append(f"snap jams along insertion trajectory at poses {stuck[:6]}")
        else:
            needs = [need for _, need in profile if need is not None]
            peak = max(needs)
            if peak <= 0:
                errs.append("prongs never deflect during insertion: snap will not retain")
            if profile[-1][1] != 0:
                errs.append(
                    f"prongs remain squeezed ({profile[-1][1]:.2f} mm) when closed: fails to latch"
                )
            if peak > self.deflection + 1e-6:
                errs.append(
                    f"peak simulated squeeze {peak:.2f} mm > nominal deflection {self.deflection:.2f} mm"
                )
            if self.lever > 0:
                sim_strain = self.strain(peak)
                if sim_strain > limits.pla_max_strain + 1e-9:
                    errs.append(
                        f"simulated prong strain {sim_strain:.2%} > {limits.pla_max_strain:.2%}"
                    )

        # Closed retention against pull and configured transverse escapes
        prong_0 = prong_fn(0.0)
        offsets = list(retain_offsets) if retain_offsets is not None else [(self.pull_slack, 0.0, 0.0)]
        for off in offsets:
            if ((Pos(*off) * catch_closed) & prong_0).volume <= 0.05:
                errs.append(f"closed snap fails to retain against offset {off}")

        # Release sweep when barbs/teeth are pinched or cammed inward
        rel_sq = self.deflection if release_squeeze is None else release_squeeze
        if rel_sq > self.max_squeeze + 1e-6:
            errs.append(
                f"release squeeze {rel_sq:.2f} mm exceeds max_squeeze {self.max_squeeze:.2f} mm"
            )
        else:
            prong_rel = prong_fn(rel_sq)
            if release_trajectory is None:
                stride = max(1, len(trajectory) // 6)
                release_trajectory = list(trajectory[::stride])
                if release_trajectory[-1][0] != trajectory[-1][0]:
                    release_trajectory.append(trajectory[-1])
            for param, pose in release_trajectory:
                c_pose, p_pose = pose(catch_closed, prong_rel)
                vol = (c_pose & p_pose).volume
                if vol >= 1e-6:
                    errs.append(f"cannot release at pose {param} with squeeze={rel_sq:.2f} mm")
                    break
        return errs
