"""CantileverSnap and the teeth it catches with: RampBarb, DiamondDetent."""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass


from .base import Joint
from .beam import cantilever_strain
from .motion import CollisionPair, Motion, MotionResult, Parts, RestGap, run_motion
from ..limits import DEFAULT_LIMITS, PrintLimits
from .solids import box, moved, polygon, prism_x, turned_y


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
        plan = polygon([(x_catch, root), (x_catch, y_edge + side * self.height),
                        (x1, y_edge), (x1, root)])
        return plan.extrude(self.z_range[1] - self.z_range[0]).translate((0, 0, self.z_range[0]))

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
        return prism_x(x0, x1, y, z, half)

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
            prongs.append(moved(prong, dy=-side * squeeze))
        return prongs[0] + prongs[1]

    # ------------------------------------------------------ trajectories

    @staticmethod
    def linear_trajectory(start_dx: float, step: float = 0.25):
        """Linear insertion steps from `dx = start_dx` down to `0.0` (moving catch along +x)."""
        steps = []
        dx = start_dx
        while dx > 1e-9:
            d = round(dx, 4)
            steps.append((d, lambda catch, prong, d=d: (moved(catch, d), prong)))
            dx -= step
        steps.append((0.0, lambda catch, prong: (catch, prong)))
        return steps

    @staticmethod
    def fold_trajectory(hinge_x: float, hinge_z: float,
                        angles: Sequence[float] = (-30, -20, -15, -12, -10, -8,
                                                   -7, -6, -5, -4, -3, -2, -1, 0)):
        """Rotational fold-over steps turning the prong piece about `(hinge_x, *, hinge_z)`."""
        def turn(deg: float):
            return lambda catch, prong: (catch, turned_y(prong, hinge_x, hinge_z, deg))

        return [(float(deg), turn(float(deg))) for deg in angles]

    def part_names(self) -> tuple[str, str]:
        return ("catch", "prong")

    def rest_gaps(self, limits: PrintLimits = DEFAULT_LIMITS) -> list[RestGap]:
        return []

    def collision_pairs(self) -> list[CollisionPair]:
        return [("catch", "prong")]

    def _insert_motion(
        self,
        trajectory: Sequence[tuple[float, Callable]],
        *,
        prong_fn: Callable[[float], object],
        squeeze_limit: float | None = None,
        squeeze_step: float = 0.1,
    ) -> Motion:
        limit = self.max_squeeze if squeeze_limit is None else min(squeeze_limit, self.max_squeeze)
        candidates = squeezes(limit, squeeze_step)
        traj_map = {param: pose for param, pose in trajectory}

        def insert_pose(parts: Parts, q: float, _s: float) -> dict[str, object]:
            c_pose, p_pose = traj_map[q](parts["catch"], parts["prong"])
            return {"catch": c_pose, "prong": p_pose}

        return Motion(
            name="insert",
            samples=tuple(p for p, _ in trajectory),
            pose=insert_pose,
            kind="clear",
            hit_vol=1e-6,
            slack=tuple(candidates),
            slack_parts=lambda sq: {"prong": prong_fn(sq)},
            require_slack_at_end=0.0,
            require_peak_slack=True,
            search="min",
        )

    def motions(
        self,
        trajectory: Sequence[tuple[float, Callable]],
        *,
        squeeze_limit: float | None = None,
        squeeze_step: float = 0.1,
        release_squeeze: float | None = None,
        release_trajectory: Sequence[tuple[float, Callable]] | None = None,
        retain_offsets: Sequence[tuple[float, float, float]] | None = None,
        prong_fn: Callable[[float], object] | None = None,
    ) -> list[Motion]:
        if prong_fn is None:
            raise ValueError("CantileverSnap.motions() requires prong_fn")
        slack_parts = lambda sq: {"prong": prong_fn(sq)}
        motions_list = [
            self._insert_motion(
                trajectory,
                prong_fn=prong_fn,
                squeeze_limit=squeeze_limit,
                squeeze_step=squeeze_step,
            )
        ]

        # Closed retention against pull and configured transverse escapes
        offsets = list(retain_offsets) if retain_offsets is not None else [(self.pull_slack, 0.0, 0.0)]
        for off in offsets:
            def retain_pose(parts: Parts, _q: float, _s: object, off=off) -> dict[str, object]:
                return {"catch": moved(parts["catch"], *off), "prong": parts["prong"]}

            motions_list.append(Motion(
                name=f"retain {off}",
                samples=(0.0,),
                pose=retain_pose,
                kind="blocked",
                hit_vol=0.05,
            ))

        # Release sweep when barbs/teeth are pinched or cammed inward
        rel_sq = self.deflection if release_squeeze is None else release_squeeze
        if rel_sq <= self.max_squeeze + 1e-6:
            if release_trajectory is None:
                stride = max(1, len(trajectory) // 6)
                rel_traj = list(trajectory[::stride])
                if rel_traj[-1][0] != trajectory[-1][0]:
                    rel_traj.append(trajectory[-1])
            else:
                rel_traj = list(release_trajectory)
            rel_map = {param: pose for param, pose in rel_traj}

            def release_pose(parts: Parts, q: float, _s: object, rel_map=rel_map) -> dict[str, object]:
                c_pose, p_pose = rel_map[q](parts["catch"], parts["prong"])
                return {"catch": c_pose, "prong": p_pose}

            motions_list.append(Motion(
                name="release",
                samples=tuple(p for p, _ in rel_traj),
                pose=release_pose,
                kind="clear",
                hit_vol=1e-6,
                slack=(rel_sq,),
                slack_parts=slack_parts,
            ))

        return motions_list

    def sweep_insertion(self, catch_closed, prong_fn: Callable[[float], object],
                        trajectory: Sequence[tuple[float, Callable]],
                        squeeze_limit: float | None = None,
                        squeeze_step: float = 0.1) -> list[tuple[float, float | None]]:
        """Record minimum inward prong squeeze required to avoid collision at each pose.

        Returns `[(pose_param, needed_squeeze)]`; `needed_squeeze` is `None` if no allowed
        deflection avoids interference (i.e. the joint jams).
        """
        motion = self._insert_motion(
            trajectory,
            prong_fn=prong_fn,
            squeeze_limit=squeeze_limit,
            squeeze_step=squeeze_step,
        )
        res = run_motion(
            motion,
            {"catch": catch_closed, "prong": prong_fn(0.0)},
            self.collision_pairs(),
        )
        return list(res.profile)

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

    def describe(self, motion: Motion, result: MotionResult) -> list[str]:
        if motion.name == "insert":
            stuck = [p for p, need in result.profile if need is None]
            if stuck:
                return [f"snap jams along insertion trajectory at poses {stuck[:6]}"]
            errs = []
            if result.peak_slack is not None and result.peak_slack <= 0:
                errs.append("prongs never deflect during insertion: snap will not retain")
            if result.profile and result.profile[-1][1] != 0:
                errs.append(
                    f"prongs remain squeezed ({result.profile[-1][1]:.2f} mm) when closed: fails to latch"
                )
            return errs
        if motion.name.startswith("retain "):
            off = motion.name.removeprefix("retain ")
            return [f"closed snap fails to retain against offset {off}"]
        if motion.name == "release":
            rel_sq = motion.slack[0]
            return [f"cannot release at pose {result.fail_q} with squeeze={rel_sq:.2f} mm"]
        return super().describe(motion, result)

    def check_slack_limit(self, peak_slack: float, motion: Motion, limits: PrintLimits) -> list[str]:
        errs = []
        if peak_slack > self.deflection + 1e-6:
            errs.append(
                f"peak simulated squeeze {peak_slack:.2f} mm > nominal deflection {self.deflection:.2f} mm"
            )
        if self.lever > 0:
            sim_strain = self.strain(peak_slack)
            if sim_strain > limits.pla_max_strain + 1e-9:
                errs.append(
                    f"simulated prong strain {sim_strain:.2%} > {limits.pla_max_strain:.2%}"
                )
        return errs

    def check_extra(
        self,
        parts: Parts,
        *args,
        results,
        limits: PrintLimits = DEFAULT_LIMITS,
        release_squeeze: float | None = None,
        **kwargs,
    ) -> list[str]:
        rel_sq = self.deflection if release_squeeze is None else release_squeeze
        if rel_sq > self.max_squeeze + 1e-6:
            return [
                f"release squeeze {rel_sq:.2f} mm exceeds max_squeeze {self.max_squeeze:.2f} mm"
            ]
        return []

    def check_mechanics(
        self,
        parts: Parts,
        trajectory: Sequence[tuple[float, Callable]],
        *,
        prong_fn: Callable[[float], object],
        squeeze_limit: float | None = None,
        squeeze_step: float = 0.1,
        release_squeeze: float | None = None,
        release_trajectory: Sequence[tuple[float, Callable]] | None = None,
        retain_offsets: Sequence[tuple[float, float, float]] | None = None,
        limits: PrintLimits = DEFAULT_LIMITS,
    ) -> list[str]:
        return super().check_mechanics(
            parts,
            trajectory,
            prong_fn=prong_fn,
            squeeze_limit=squeeze_limit,
            squeeze_step=squeeze_step,
            release_squeeze=release_squeeze,
            release_trajectory=release_trajectory,
            retain_offsets=retain_offsets,
            limits=limits,
        )
