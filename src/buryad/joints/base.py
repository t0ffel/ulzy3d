"""The joint interface: Joint, BoundJoint (a joint tied to an assembly's parts), verify_all.

No CAD: each joint brings its own kernel.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass

from ..limits import DEFAULT_LIMITS, PrintLimits


class Joint(ABC):
    """Base interface for composable mechanical joints with built-in verification."""

    @abstractmethod
    def check_invariants(self, limits: PrintLimits = DEFAULT_LIMITS) -> list[str]:
        """Return parameter, clearance, wall-thickness, and strain violations (empty = ok)."""

    @abstractmethod
    def check_mechanics(self, *args, limits: PrintLimits = DEFAULT_LIMITS, **kwargs) -> list[str]:
        """Return 3D/2D trajectory-sweep, clearance, and retention violations (empty = ok)."""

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
             **kwargs) -> BoundJoint:
        """Attach concrete or lazily-resolved assembly parts/trajectories to this joint."""
        if resolve is None:
            resolve = lambda: (args, kwargs)
        return BoundJoint(name=name or type(self).__name__, joint=self, resolve=resolve)


@dataclass(frozen=True)
class BoundJoint:
    """A Joint primitive bound to concrete parts/builders inside an assembly."""
    name: str
    joint: Joint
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


def verify_all(assembly, limits: PrintLimits = DEFAULT_LIMITS) -> None:
    """Run full invariant + mechanical trajectory verification on every joint of `assembly`."""
    joints = list(assembly.joints())
    assert joints, f"{assembly!r} declared no joints to verify"
    errs = []
    for j in joints:
        errs.extend(j.check_invariants(limits))
        errs.extend(j.check_mechanics(limits))
    assert not errs, "\n".join(errs)
