"""GridHinge: a RevoluteHinge recessed into the end columns of a chain's ornament grid."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .grid import col_runs, connected
from .joints import DEFAULT_LIMITS, PrintLimits, RevoluteHinge, box


@dataclass(frozen=True)
class GridHinge(RevoluteHinge):
    """Hinge whose knuckles sit inside the end columns of openwork grid tiles, so that
    neighbouring motifs share one compact divider."""
    hinge_wall: float = 1.25       # minimum vertical bridge left behind a recessed pocket

    # ---------------------------------------------------------- geometry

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

    # ------------------------------------------------------ verification

    def check_invariants(self, limits: PrintLimits = DEFAULT_LIMITS) -> list[str]:
        errs = super().check_invariants(limits)
        if self.hinge_wall < limits.min_xy_wall - 1e-6:
            errs.append(
                f"hinge_wall {self.hinge_wall:.2f} mm < min_xy_wall {limits.min_xy_wall:.2f} mm"
            )
        return errs
