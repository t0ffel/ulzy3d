"""The mechanism and joint interfaces: Mechanism, Joint, BoundMechanism, verify_all.

`base` uses no CAD directly; motion checks live in `motion.py`.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from ..limits import DEFAULT_LIMITS, PrintLimits
from .motion import (
    CollisionPair,
    Motion,
    MotionResult,
    Parts,
    RestGap,
    check_connectivity,
    check_motions,
    check_part_names,
    check_rest_gaps,
)


class Mechanism(ABC):
    """Base interface for named multi-part or compliant mechanisms with motion verification."""

    def part_names(self) -> tuple[str, ...]:
        """Canonical names of the moving bodies expected in `parts`."""
        return ()

    def rest_gaps(self, limits: PrintLimits = DEFAULT_LIMITS) -> list[RestGap]:
        """Pairs of part names that must stay separated at rest."""
        return []

    def collision_pairs(self) -> list[CollisionPair]:
        """Default pairs/groups that must not interpenetrate during motion."""
        return []

    @abstractmethod
    def motions(self, *args, **kwargs) -> list[Motion]:
        """Named motion paths to verify for a given bound placement."""

    def describe(self, motion: Motion, result: MotionResult) -> list[str]:
        """Format errors for a failing MotionResult."""
        if motion.kind == "clear":
            if motion.search == "min":
                if result.fail_q is not None:
                    return [f"{motion.name} jams at {result.fail_q}"]
                if motion.require_peak_slack and (result.peak_slack is None or result.peak_slack <= 0.0):
                    return [f"{motion.name} never uses slack"]
            return [f"{motion.name} collides at {result.fail_q}"]
        if result.stop_q is None:
            return [f"{motion.name} is never blocked"]
        return [f"{motion.name} blocked at {result.stop_q} > {motion.max_travel}"]

    @abstractmethod
    def check_invariants(self, limits: PrintLimits = DEFAULT_LIMITS) -> list[str]:
        """Return parameter, clearance, wall-thickness, and strain violations (empty = ok)."""

    def check_slack_limit(self, peak_slack: Any, motion: Motion, limits: PrintLimits) -> list[str]:
        """Domain-specific limits on the winning slack from a `search='min'` motion."""
        return []

    def check_extra(
        self,
        parts: Parts,
        *args,
        results: Mapping[str, MotionResult],
        limits: PrintLimits = DEFAULT_LIMITS,
        **kwargs,
    ) -> list[str]:
        """Additional mechanism-specific checks beyond the standard motion pipeline."""
        return []

    def check_mechanics(
        self,
        parts: Parts,
        *args,
        limits: PrintLimits = DEFAULT_LIMITS,
        **kwargs,
    ) -> list[str]:
        """Run part-name, connectivity, rest-gap, motion-sweep, and extra checks."""
        errs = check_part_names(self.part_names(), parts)
        if errs:
            return errs
        errs.extend(check_connectivity(parts))
        errs.extend(check_rest_gaps(parts, self.rest_gaps(limits)))
        motions_list = self.motions(*args, **kwargs)
        results = check_motions(motions_list, parts, self.collision_pairs())
        for motion in motions_list:
            res = results[motion.name]
            if not res.ok and not motion.reported_in_extra:
                msgs = self.describe(motion, res)
                errs.extend(msgs if msgs else Mechanism.describe(self, motion, res))
            if motion.search == "min" and res.peak_slack is not None:
                errs.extend(self.check_slack_limit(res.peak_slack, motion, limits))
        errs.extend(self.check_extra(parts, *args, results=results, limits=limits, **kwargs))
        return errs

    def verify_invariants(self, limits: PrintLimits = DEFAULT_LIMITS) -> None:
        errs = self.check_invariants(limits)
        assert not errs, "\n".join(errs)

    def verify_mechanics(self, *args, limits: PrintLimits = DEFAULT_LIMITS, **kwargs) -> None:
        errs = self.check_mechanics(*args, limits=limits, **kwargs)
        assert not errs, "\n".join(errs)

    def verify(self, *args, limits: PrintLimits = DEFAULT_LIMITS, **kwargs) -> None:
        errs = self.check_invariants(limits) + self.check_mechanics(*args, limits=limits, **kwargs)
        assert not errs, "\n".join(errs)

    def bind(self, *args, name: str = "", resolve: Callable[[], tuple[tuple, dict]] | None = None,
             **kwargs) -> BoundMechanism:
        """Attach concrete or lazily-resolved assembly parts/trajectories to this mechanism."""
        if resolve is None:
            resolve = lambda: (args, kwargs)
        return BoundMechanism(name=name or type(self).__name__, joint=self, resolve=resolve)


class Joint(Mechanism):
    """A two-part Mechanism: parts named 'a' and 'b' (or overridden names)."""

    def part_names(self) -> tuple[str, str]:
        return ("a", "b")

    def collision_pairs(self) -> list[CollisionPair]:
        return [("a", "b")]

    def rest_gaps(self, limits: PrintLimits = DEFAULT_LIMITS) -> list[RestGap]:
        return [RestGap("a", "b", limits.min_gap, tol=1e-6, look=limits.min_gap + 1.0)]


@dataclass(frozen=True)
class BoundMechanism:
    """A Mechanism or Joint primitive bound to concrete parts/builders inside an assembly."""
    name: str
    joint: Mechanism
    resolve: Callable[[], tuple[tuple, dict]]

    def check_invariants(self, limits: PrintLimits = DEFAULT_LIMITS) -> list[str]:
        return [f"{self.name}: {e}" for e in self.joint.check_invariants(limits)]

    def check_mechanics(self, limits: PrintLimits = DEFAULT_LIMITS) -> list[str]:
        args, kwargs = self.resolve()
        return [f"{self.name}: {e}"
                for e in self.joint.check_mechanics(*args, limits=limits, **kwargs)]

    def verify_invariants(self, limits: PrintLimits = DEFAULT_LIMITS) -> None:
        errs = self.check_invariants(limits)
        assert not errs, "\n".join(errs)

    def verify_mechanics(self, limits: PrintLimits = DEFAULT_LIMITS) -> None:
        errs = self.check_mechanics(limits)
        assert not errs, "\n".join(errs)

    def verify(self, limits: PrintLimits = DEFAULT_LIMITS) -> None:
        errs = self.check_invariants(limits) + self.check_mechanics(limits)
        assert not errs, "\n".join(errs)


BoundJoint = BoundMechanism


def verify_all(assembly, limits: PrintLimits = DEFAULT_LIMITS) -> None:
    """Run full invariant + mechanical trajectory verification on every joint of `assembly`."""
    joints = list(assembly.joints())
    assert joints, f"{assembly!r} declared no joints to verify"
    errs = []
    for j in joints:
        errs.extend(j.check_invariants(limits))
        errs.extend(j.check_mechanics(limits))
    assert not errs, "\n".join(errs)
