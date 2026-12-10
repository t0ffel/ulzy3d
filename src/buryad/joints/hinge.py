"""RevoluteHinge: print-in-place barrel hinge (build123d)."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from build123d import Cylinder, Pos, Rot

from ..grid import col_runs, connected
from .base import Joint
from .limits import DEFAULT_LIMITS, PrintLimits
from .solids import box


@dataclass(frozen=True)
class RevoluteHinge(Joint):
    """Print-in-place barrel hinge along Y at mid-thickness, knuckles trimmed flush to 0..T.

    Supports both straight-edge hinges (`outer_knuckles`, `middle_knuckle`) and hinges
    recessed into multi-run openwork grid columns (`end_offsets`, `recess_right`, `recess_left`).
    """
    thickness: float = 3.6
    knuckle_r: float = 2.35
    edge_gap: float = 0.4
    axial_gap: float = 0.4
    pin_r: float = 0.75
    pin_hole_r: float = 1.15
    hinge_wall: float = 1.25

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
        return Pos(x, (y0 + y1) / 2, self.zc) * Rot(90, 0, 0) * Cylinder(r, y1 - y0)

    def knuckle(self, xc: float, x_edge: float, y0: float, y1: float):
        """Knuckle cylinder on axis `xc` bridged to `x_edge`, trimmed flush to z = 0..T."""
        k = self.rod(xc, y0, y1, self.knuckle_r) + box(*sorted((xc, x_edge)), y0, y1, 0, self.thickness)
        return k & box(xc - 2 * self.knuckle_r, xc + 2 * self.knuckle_r, y0, y1, 0, self.thickness)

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

    def pocket(self, xc: float, side_sign: int, y0: float, y1: float, reach: float):
        """Rectangular clearance pocket around hinge axis `xc` for a mating knuckle on y0..y1."""
        near = xc - side_sign * self.d
        far = xc + side_sign * (self.d + reach + 5.0)
        return box(*sorted((near, far)), y0, y1, -1, self.thickness + 1)

    def end_offsets(self, section: Sequence[str], module: float) -> tuple[float, float]:
        """(d_left, d_right): signed distance from a grid tile's left/right edge to its
        recessed hinge axis at cell size `module` (negative means inside the tile)."""
        nrows, ncols = len(section), len(section[0])
        d0 = self.d
        d_left = d0 - max(0.0, min(module - self.hinge_wall, d0))
        runs = col_runs([r[-1] for r in section])
        r0, h = max(runs, key=lambda x: x[1])
        y0_r, y1_r = (nrows - r0 - h) * module, (nrows - r0) * module
        seg = max(0.0, self.seg(y1_r - y0_r))
        p_lo, p_hi = y0_r + seg, y1_r - seg
        mid_rows = [r for r in range(nrows)
                    if (nrows - r) * module > p_lo + 1e-6 and (nrows - r - 1) * module < p_hi - 1e-6]
        cut = {(r, ncols - 1) for r in mid_rows}
        absorb_right = (ncols >= 3 and module >= self.edge_gap + 0.25
                        and all(section[r][-2] == "." for r in mid_rows)
                        and connected(section, drop=cut))
        if absorb_right:
            d_right = max(-d0, self.knuckle_r - module)
        else:
            d_right = d0 - max(0.0, min(module - self.hinge_wall, d0))
        return d_left, d_right

    def recess_right(self, part, xc: float, x_inner: float, col: Sequence[str],
                     module: float, width: float):
        """Attach recessed outer knuckles + pin on axis `xc` along solid runs of right `col`."""
        runs = col_runs(col)
        main = max(runs, key=lambda x: x[1])
        for r0, h in runs:
            y0, y1 = width - (r0 + h) * module, width - r0 * module
            if (r0, h) == main:
                seg = self.seg(y1 - y0)
                part -= self.pocket(xc, +1, y0 + seg, y1 - seg, module)
                part += (self.knuckle(xc, x_inner, y0, y0 + seg)
                         + self.knuckle(xc, x_inner, y1 - seg, y1)
                         + self.rod(xc, y0, y1, self.pin_r))
            else:
                part += self.knuckle(xc, x_inner, y0, y1)
        return part

    def recess_left(self, part, xc: float, x_inner: float, col: Sequence[str],
                    module: float, width: float):
        """Attach recessed middle knuckle + hole on axis `xc` along solid runs of left `col`."""
        runs = col_runs(col)
        main = max(runs, key=lambda x: x[1])
        gap = self.axial_gap
        for r0, h in runs:
            y0, y1 = width - (r0 + h) * module, width - r0 * module
            if (r0, h) == main:
                seg = self.seg(y1 - y0)
                part -= self.pocket(xc, -1, y0 - gap, y0 + seg + gap, module)
                part -= self.pocket(xc, -1, y1 - seg - gap, y1 + gap, module)
                part += self.knuckle(xc, x_inner, y0 + seg + gap, y1 - seg - gap)
                part -= self.rod(xc, y0 - 1, y1 + 1, self.pin_hole_r)
            else:
                part -= self.pocket(xc, -1, y0 - gap, y1 + gap, module)
        return part

    def turn_transform(self, axis_x: float, angle_deg: float):
        """Rigid rotation by `angle_deg` about hinge axis (axis_x, *, zc)."""
        return Pos(axis_x, 0, self.zc) * Rot(0, angle_deg, 0) * Pos(-axis_x, 0, -self.zc)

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
        if self.hinge_wall < limits.min_xy_wall - 1e-6:
            errs.append(
                f"hinge_wall {self.hinge_wall:.2f} mm < min_xy_wall {limits.min_xy_wall:.2f} mm"
            )
        if 2 * self.pin_r < limits.min_xy_wall - 1e-6:
            errs.append(
                f"pin diameter {2 * self.pin_r:.2f} mm < min_xy_wall {limits.min_xy_wall:.2f} mm"
            )
        return errs

    def check_mechanics(self, part_a, part_b, axis_x: float, max_angle: float = 45.0,
                        angles: Sequence[float] | None = None,
                        limits: PrintLimits = DEFAULT_LIMITS) -> list[str]:
        errs = []
        rest_overlap = (part_a & part_b).volume
        if rest_overlap >= 1e-6:
            errs.append(f"rest overlap {rest_overlap:.4f} mm^3 between mating hinge parts")
        dist = part_a.distance_to(part_b)
        if dist < limits.min_gap - 1e-6:
            errs.append(f"print-in-place clearance {dist:.3f} mm < min_gap {limits.min_gap:.2f} mm")

        # 3-axis translational capture: pin holds X and Z, outer knuckles hold Y
        rad_shift = max(0.0, self.radial_pin_clearance) + 0.25
        ax_shift = max(0.0, self.axial_gap) + 0.25
        for axis_label, shift in (("x", (rad_shift, 0, 0)),
                                  ("y", (0, ax_shift, 0)),
                                  ("z", (0, 0, rad_shift))):
            if (part_a & (Pos(*shift) * part_b)).volume <= 0.01:
                errs.append(f"hinge not captured along +{axis_label} (shift {shift} did not collide)")

        if angles is None:
            angles = (-max_angle, -0.5 * max_angle, 0.5 * max_angle, max_angle)
        for deg in angles:
            moved = self.turn_transform(axis_x, deg) * part_b
            vol = (part_a & moved).volume
            if vol >= 1e-6:
                errs.append(f"hinge jams at {deg:+.1f} deg (overlap {vol:.4f} mm^3)")
        return errs
