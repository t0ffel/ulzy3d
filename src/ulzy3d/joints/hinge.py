"""RevoluteHinge: print-in-place barrel hinge."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from .base import Joint
from .motion import CollisionPair, Motion, MotionResult, Parts, RestGap
from ..limits import DEFAULT_LIMITS, PrintLimits
from .solids import box, moved, overlap, rod_y, turned_y


@dataclass(frozen=True)
class RevoluteHinge(Joint):
    """Print-in-place barrel hinge along Y at mid-thickness, knuckles trimmed flush to 0..T.

    `outer_knuckles` and `middle_knuckle` hinge two straight edges. A host with another
    edge shape places `knuckle` and `rod` itself (see gridhinge.GridHinge).
    """
    thickness: float = 3.6
    knuckle_r: float = 2.35
    edge_gap: float = 0.4
    axial_gap: float = 0.4
    pin_r: float = 0.75
    pin_hole_r: float = 1.15

    @property
    def d(self) -> float:
        """Un-recessed piece edge -> hinge axis distance."""
        return self.knuckle_r + self.edge_gap

    @property
    def zc(self) -> float:
        """Hinge axis Z height (mid-thickness)."""
        return self.thickness / 2

    @property
    def radial_pin_clearance(self) -> float:
        return self.pin_hole_r - self.pin_r

    @property
    def knuckle_skin(self) -> float:
        """Horizontal skin above and below the pin clearance hole."""
        return self.zc - self.pin_hole_r

    @property
    def knuckle_wall(self) -> float:
        """Radial knuckle wall beyond the pin clearance hole."""
        return self.knuckle_r - self.pin_hole_r

    def seg(self, span: float) -> float:
        """One third of `span` after taking out the two axial clearance gaps."""
        return (span - 2 * self.axial_gap) / 3

    # ---------------------------------------------------------- geometry

    def rod(self, x: float, y0: float, y1: float, r: float):
        """Cylinder along Y on axis (x, *, zc)."""
        return rod_y(x, self.zc, y0, y1, r)

    def knuckle(self, xc: float, x_edge: float, y0: float, y1: float):
        """Knuckle cylinder on axis `xc` bridged to `x_edge`, trimmed flush to z = 0..T."""
        k = self.rod(xc, y0, y1, self.knuckle_r) + box(*sorted((xc, x_edge)), y0, y1, 0, self.thickness)
        return k ^ box(xc - 2 * self.knuckle_r, xc + 2 * self.knuckle_r, y0, y1, 0, self.thickness)

    def outer_knuckles(self, x_edge: float, width: float):
        """Two outer knuckles on the right edge `x_edge` of a piece of width `width`, plus pin."""
        xc, seg = x_edge + self.d, self.seg(width)
        k = self.knuckle(xc, x_edge - 0.1, 0, seg) + self.knuckle(xc, x_edge - 0.1, width - seg, width)
        return k + self.rod(xc, 0, width, self.pin_r)

    def middle_knuckle(self, x_edge: float, width: float):
        """Middle knuckle on the left edge `x_edge` of a piece of width `width`, with pin hole."""
        xc, seg, gap = x_edge - self.d, self.seg(width), self.axial_gap
        k = self.knuckle(xc, x_edge + 0.1, seg + gap, width - seg - gap)
        return k - self.rod(xc, -1, width + 1, self.pin_hole_r)

    def turned(self, part, axis_x: float, angle_deg: float):
        """`part` turned rigidly by `angle_deg` about hinge axis (axis_x, *, zc)."""
        return turned_y(part, axis_x, self.zc, angle_deg)

    # ------------------------------------------------------ verification

    def check_invariants(self, limits: PrintLimits = DEFAULT_LIMITS) -> list[str]:
        errs = []
        if self.edge_gap < limits.min_gap:
            errs.append(f"edge_gap {self.edge_gap:.2f} mm < min_gap {limits.min_gap:.2f} mm")
        if self.axial_gap < limits.min_gap:
            errs.append(f"axial_gap {self.axial_gap:.2f} mm < min_gap {limits.min_gap:.2f} mm")
        if self.radial_pin_clearance < limits.pin_clearance:
            errs.append(
                f"radial pin clearance {self.radial_pin_clearance:.2f} mm < "
                f"{limits.pin_clearance:.2f} mm (pin will fuse to hole roof)"
            )
        if self.knuckle_skin < limits.load_z_wall:
            errs.append(
                f"knuckle skin {self.knuckle_skin:.2f} mm < load_z_wall {limits.load_z_wall:.2f} mm"
            )
        if self.knuckle_wall < limits.min_xy_wall - 1e-6:
            errs.append(
                f"radial knuckle wall {self.knuckle_wall:.2f} mm < min_xy_wall {limits.min_xy_wall:.2f} mm"
            )
        if 2 * self.pin_r < limits.min_xy_wall - 1e-6:
            errs.append(
                f"pin diameter {2 * self.pin_r:.2f} mm < min_xy_wall {limits.min_xy_wall:.2f} mm"
            )
        return errs

    def part_names(self) -> tuple[str, str]:
        return ("a", "b")

    def collision_pairs(self) -> list[CollisionPair]:
        return [("a", "b")]

    def rest_gaps(self, limits: PrintLimits = DEFAULT_LIMITS) -> list[RestGap]:
        return [RestGap("a", "b", limits.min_gap, tol=1e-6, look=limits.min_gap + 1.0)]

    def motions(self, axis_x: float, max_angle: float = 45.0,
                angles: Sequence[float] | None = None, **kwargs) -> list[Motion]:
        if angles is None:
            angles = (-max_angle, -0.5 * max_angle, 0.5 * max_angle, max_angle)
        return [
            Motion(
                name="swing",
                samples=tuple(angles),
                pose=lambda p, deg, _s: {"a": p["a"], "b": self.turned(p["b"], axis_x, deg)},
                kind="clear",
                hit_vol=1e-6,
            )
        ]

    def describe(self, motion: Motion, result: MotionResult) -> list[str]:
        if motion.name == "swing":
            return [f"hinge jams at {result.fail_q:+.1f} deg (overlap {result.overlap_vol:.4f} mm^3)"]
        return super().describe(motion, result)

    def check_mechanics(
        self,
        parts: Parts,
        axis_x: float,
        max_angle: float = 45.0,
        *,
        angles: Sequence[float] | None = None,
        limits: PrintLimits = DEFAULT_LIMITS,
    ) -> list[str]:
        return super().check_mechanics(
            parts, axis_x, max_angle=max_angle, angles=angles, limits=limits
        )

    def check_extra(self, parts: Parts, axis_x: float, max_angle: float = 45.0, *,
                    results: Mapping[str, MotionResult],
                    limits: PrintLimits = DEFAULT_LIMITS, **kwargs) -> list[str]:
        errs = []
        # 3-axis translational capture: pin holds X and Z, outer knuckles hold Y
        rad_shift = max(0.0, self.radial_pin_clearance) + 0.25
        ax_shift = max(0.0, self.axial_gap) + 0.25
        for axis_label, shift in (("x", (rad_shift, 0, 0)),
                                  ("y", (0, ax_shift, 0)),
                                  ("z", (0, 0, rad_shift))):
            if overlap(parts["a"], moved(parts["b"], *shift)) <= 0.01:
                errs.append(f"hinge not captured along +{axis_label} (shift {shift} did not collide)")
        return errs
