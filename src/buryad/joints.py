"""Composable print-in-place and snap/slide joint primitives with verification contracts.

Each primitive builds both sides of a mechanical joint and carries its own two-tier
verification contract:

  check_invariants(limits)  -- closed-form parameter, print-clearance, wall-thickness,
                               and beam-strain checks (no 3D CAD sweep required)
  check_mechanics(..., limits) -- rigid/compliant motion-trajectory collision sweeps,
                               print-in-place minimum-gap checks, and multi-axis capture

Primitives:
  RevoluteHinge   -- flush or grid-recessed print-in-place barrel hinge (pin + knuckles)
  RampBarb        -- asymmetric ramp barb tooth profile for linear push-in snap forks
  DiamondDetent   -- 45-deg self-supporting diamond tooth + groove camming detent
  CantileverSnap  -- in-plane flexing fork prongs with beam-strain & squeeze-sweep contract
  TBarJoint       -- rigid T-bar toggle + lip-roofed pocket with drop-in & capture contract
  ScrewSlideJoint -- twisted spiral dovetail wedge ring (manifold3d) with helical slide sweep

Assemblies expose bound joints via `obj.joints() -> list[BoundJoint]`; calling
`verify_all(obj)` (or `bound.verify()`) runs every invariant and trajectory simulation.
"""
from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache

import numpy as np
from build123d import Box, Cylinder, Polygon, Pos, Rot, extrude
from manifold3d import CrossSection, JoinType, Manifold

from .grid import col_runs, connected


@dataclass(frozen=True)
class PrintLimits:
    """FDM print and material limits (PLA, 0.4 mm nozzle, 0.2 mm layers)."""
    layer: float = 0.2
    min_xy_wall: float = 1.2
    min_bed_contact: float = 0.8
    min_z_wall: float = 0.4
    load_z_wall: float = 0.6       # 3 * 0.2 mm: load-bearing horizontal skins
    min_gap: float = 0.2           # smallest in-plane print-in-place clearance
    pin_clearance: float = 0.35    # radial clearance so horizontal pin survives layer slicing
    pla_max_strain: float = 0.02   # repeated-flex outer-fiber strain limit for PLA (~yield/2)


DEFAULT_LIMITS = PrintLimits()


def box(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float):
    """Axis-aligned build123d Box from coordinate bounds."""
    return Pos((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2) * Box(x1 - x0, y1 - y0, z1 - z0)


def cantilever_strain(deflection: float, width: float, lever: float) -> float:
    """Outer-fiber bending strain of a rectangular cantilever beam of thickness `width`
    in the plane of bending, deflected transversely by `deflection` under a tip load at
    distance `lever` from its fixed root:

        epsilon_max = (3 / 2) * deflection * width / lever^2
    """
    if lever <= 0 or width <= 0:
        raise ValueError(f"cantilever width ({width}) and lever ({lever}) must be positive")
    return 1.5 * abs(deflection) * width / (lever ** 2)


def max_cantilever_deflection(width: float, lever: float,
                              max_strain: float = DEFAULT_LIMITS.pla_max_strain) -> float:
    """Largest safe transverse deflection at `lever` for a beam of thickness `width`."""
    if lever <= 0 or width <= 0:
        raise ValueError(f"cantilever width ({width}) and lever ({lever}) must be positive")
    return max_strain * (lever ** 2) / (1.5 * width)


def squeezes(limit: float, step: float = 0.1) -> list[float]:
    """Candidate inward prong deflections 0..limit at resolution `step`."""
    if limit < 0:
        return [0.0]
    return [round(i * step, 4) for i in range(int(limit / step + 1e-9) + 1)]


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


# ============================================================ RevoluteHinge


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

        profile = []
        for param, pose in trajectory:
            need = None
            for sq in candidates:
                c_pose, p_pose = pose(catch_closed, get_prong(sq))
                if (c_pose & p_pose).volume < 1e-6:
                    need = sq
                    break
            profile.append((param, need))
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


# ============================================================= TBarJoint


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

    def check_mechanics(self, pocket_closed, tbar_closed, *,
                        x_mouth_closed: float | None = None,
                        step: float = 0.25,
                        limits: PrintLimits = DEFAULT_LIMITS) -> list[str]:
        errs = []
        # Rigid drop-in / underside insertion sweep (dz = 0 also checks closed clearance)
        n_steps = int(self.thickness / step) + 2
        for i in range(n_steps):
            dz = round(i * step, 4)
            vol = ((Pos(0, 0, dz) * pocket_closed) & tbar_closed).volume
            if vol >= 1e-6:
                errs.append(f"T-bar jams {dz:.2f} mm along underside insertion path")
                break

        # Chain-tension pull retention (+x) and roof retention (-z on pocket = +z on bar)
        if ((Pos(self.pull_slack, 0, 0) * pocket_closed) & tbar_closed).volume <= 0.05:
            errs.append("T-bar pulls out along chain tension direction")
        if ((Pos(0, 0, -0.4) * pocket_closed) & tbar_closed).volume <= 0.05:
            errs.append("T-bar escapes upward through pocket roof")

        if x_mouth_closed is not None:
            bx = x_mouth_closed + self.bar_x
            col = box(bx + 0.2, bx + self.bar_w - 0.2, *self.win_y, 0, self.thickness + 1)
            if (pocket_closed & col).volume >= 1e-6:
                errs.append("release window obstructed above crossbar")
        return errs


# ====================================================== ScrewSlideJoint


@dataclass(frozen=True)
class ScrewSlideJoint(Joint):
    """Cyclic ring of twisted spiral dovetail wedges (hooking arrowhead tongues & slots).

    Because every wedge extrudes an identical gap-shrunk, tilt-compensated 2D cell at
    constant screw rate `twist_rate` (deg/mm), translating any wedge by `dz` while
    rotating by `dz * twist_rate` slides smoothly along its neighbours' helical pockets
    while hooking shoulders block radial or tangential separation.
    """
    height: float = 56.0
    n_wedges: int = 12
    twist_rate: float = 2.2
    hole_r: float = 2.0
    sector_r: float = 30.0
    gap: float = 0.4
    joint_r: float = 10.0
    neck_w: float = 1.8
    neck_l: float = 1.8
    head_w: float = 3.6
    head_l: float = 1.6
    head_s: float = 0.8
    segments: int = 128
    max_edge: float = 1.0
    slices_per_mm: float = 2.0

    @property
    def step_deg(self) -> float:
        return 360.0 / self.n_wedges

    @property
    def seam_r0(self) -> float:
        """Outer radius of the dovetail joint zone; plain radial seams widen beyond it."""
        return self.joint_r + self.head_w / 2 + self.gap

    @property
    def n_divisions(self) -> int:
        return max(1, int(round(self.height * self.slices_per_mm)))

    def tilt(self, r: float | np.ndarray) -> float | np.ndarray:
        """1 / cos of a radial seam's helical lean from vertical at radius `r`."""
        return np.sqrt(1 + (r * np.radians(self.twist_rate)) ** 2)

    def seam_axes(self, k: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """Unit vectors `(u, n)` along wedge `k`'s leading radial seam and across it."""
        a = np.radians((k + 1) * self.step_deg)
        return np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])

    # ---------------------------------------------------------- geometry

    def sector(self, k: int) -> np.ndarray:
        """Annular sector `hole_r..sector_r` spanning `[k, k+1] * step_deg`."""
        n_arc = int(np.ceil(self.segments / self.n_wedges)) + 1
        a = np.radians(np.linspace(k * self.step_deg, (k + 1) * self.step_deg, n_arc))
        ring = np.column_stack([np.cos(a), np.sin(a)])
        return np.vstack([self.sector_r * ring, self.hole_r * ring[::-1]])

    def tongue(self, k: int) -> CrossSection:
        """Hooking arrowhead dovetail tongue on sector `k`'s leading seam."""
        u, n = self.seam_axes(k)

        def poly(pts):
            return np.array([self.joint_r * u + du * u + dn * n for du, dn in pts])

        neck = poly([(-self.neck_w / 2, -0.5), (self.neck_w / 2, -0.5),
                     (self.neck_w / 2, self.neck_l), (-self.neck_w / 2, self.neck_l)])
        w, s = self.head_w / 2, self.neck_l + self.head_s
        head = poly([(-w, self.neck_l), (w, self.neck_l), (w, s),
                     (0, self.neck_l + self.head_l), (-w, s)])
        return CrossSection([neck, head])

    def seam_strip(self, deg: float) -> CrossSection:
        """Tilt-compensated clearance strip along radial seam `deg` beyond `seam_r0`."""
        a = np.radians(deg)
        u, n = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
        r = np.linspace(self.seam_r0, self.sector_r + 1, 64)[:, None]
        h = self.gap / 2 * self.tilt(r)
        return CrossSection(np.vstack([r * u - h * n, (r * u + h * n)[::-1]]))

    @staticmethod
    def refine(sec: CrossSection, max_len: float) -> CrossSection:
        """Split polygon edges longer than `max_len` so twisted slice bands do not sag."""
        polys = []
        for p in sec.to_polygons():
            out = []
            for a, b in zip(p, np.roll(p, -1, axis=0)):
                m = max(1, int(np.ceil(np.linalg.norm(b - a) / max_len)))
                out.append(a + (b - a) * (np.arange(m) / m)[:, None])
            polys.append(np.vstack(out))
        return CrossSection(polys)

    @cache
    def wedge_section(self, k: int) -> CrossSection:
        """Wedge `k`'s 2D cross-section, shrunk for 3D helical clearance and edge-refined."""
        k = k % self.n_wedges
        cell = (CrossSection(self.sector(k)) + self.tongue(k)) - self.tongue((k - 1) % self.n_wedges)
        shrink = float(self.gap / 2 * self.tilt(self.seam_r0))
        sec = cell.offset(-shrink, JoinType.Round, quality=self.segments)
        sec = sec - self.seam_strip(k * self.step_deg) - self.seam_strip((k + 1) * self.step_deg)
        return self.refine(sec, self.max_edge)

    def screw(self, part: Manifold, dz: float) -> Manifold:
        """Helical screw motion along the joint axis: `dz` along Z, `dz * twist_rate` deg about Z."""
        return part.translate((0, 0, dz)).rotate((0, 0, dz * self.twist_rate))

    def build_wedges(self, clip_body: Manifold | None = None) -> list[Manifold]:
        """Twist-extrude all `n_wedges` sections over `height`, optionally clipped to `clip_body`."""
        twist = self.height * self.twist_rate
        div = self.n_divisions
        out = [Manifold.extrude(self.wedge_section(k), self.height,
                                n_divisions=div, twist_degrees=twist)
               for k in range(self.n_wedges)]
        if clip_body is not None:
            out = [w ^ clip_body for w in out]
        return out

    # ------------------------------------------------------ verification

    def check_invariants(self, limits: PrintLimits = DEFAULT_LIMITS) -> list[str]:
        errs = []
        if self.n_wedges < 3:
            errs.append(f"n_wedges ({self.n_wedges}) must be >= 3")
        if self.gap < limits.min_gap - 1e-6:
            errs.append(f"gap {self.gap:.2f} mm < min_gap {limits.min_gap:.2f} mm")
        if self.head_w <= self.neck_w + self.gap:
            errs.append(
                f"dovetail head_w ({self.head_w:.2f} mm) <= neck_w + gap "
                f"({self.neck_w + self.gap:.2f} mm): no hooking shoulder"
            )
        if self.joint_r - self.head_w / 2 < self.hole_r + limits.min_xy_wall - 1e-6:
            errs.append("dovetail sits too close to central hole (< min_xy_wall)")

        # 2D cross-section printability & kinematic hook checks
        s0 = self.wedge_section(0)
        eroded = s0.offset(-limits.min_xy_wall / 2)
        if len(eroded.decompose()) != 1 or eroded.area() <= 0:
            errs.append(
                f"2D wedge section fails morphological survival at min_xy_wall={limits.min_xy_wall:.2f} mm"
            )

        s1 = self.wedge_section(1)
        u, n = self.seam_axes(0)
        pull_samples = np.linspace(0.5 * self.neck_l, self.neck_l, 3)
        if not all((s0.translate(tuple(-float(t) * n)) ^ s1).area() > 0.1 for t in pull_samples):
            errs.append("2D dovetail tongue fails to hook slot shoulders when pulled across seam")
        if (s0.translate(tuple(u)) ^ s1).area() <= 0.2:
            errs.append("2D dovetail tongue fails to block +radial slide along seam")
        return errs

    def check_mechanics(self, wedges: Sequence[Manifold], *,
                        slide_offsets: Sequence[float] | None = None,
                        limits: PrintLimits = DEFAULT_LIMITS) -> list[str]:
        errs = []
        if len(wedges) != self.n_wedges:
            return [f"expected {self.n_wedges} wedges, got {len(wedges)}"]

        for k, w in enumerate(wedges):
            if len(w.decompose()) != 1 or w.volume() <= 0:
                errs.append(f"wedge {k} is disconnected or empty")
            elif w.genus() != 0:
                errs.append(f"wedge {k} has unexpected genus {w.genus()}")

        min_allowed = max(limits.min_gap, self.gap - 0.05)
        for k in range(self.n_wedges):
            g = wedges[k].min_gap(wedges[(k + 1) % self.n_wedges], self.gap + 0.6)
            if g < min_allowed - 1e-6:
                errs.append(
                    f"seam {k}->{(k + 1) % self.n_wedges} 3D min_gap {g:.3f} mm < {min_allowed:.2f} mm"
                )

        # Include off-slice-grid offsets (clamped within height) so coarse twist faceting shows
        slice_h = self.height / self.n_divisions
        if slide_offsets is None:
            near = min(0.5 * slice_h, 0.25 * self.height)
            far = min(max(3.25, 1.5 * slice_h), 0.35 * self.height)
            slide_offsets = (-far, -near, near, far)
        for dz in slide_offsets:
            moved = self.screw(wedges[0], float(dz))
            for nb_idx in (1, self.n_wedges - 1):
                vol = (moved ^ wedges[nb_idx]).volume()
                if vol >= 1e-3:
                    errs.append(
                        f"screw slide jams at dz={dz:+.3f} mm against wedge {nb_idx} "
                        f"(overlap {vol:.4f} mm^3)"
                    )

        # 3D radial outward capture
        mid_a = np.radians(0.5 * self.step_deg)
        out = wedges[0].translate((float(np.cos(mid_a)), float(np.sin(mid_a)), 0.0))
        if (out ^ wedges[1]).volume() <= 1.0 and (out ^ wedges[-1]).volume() <= 1.0:
            errs.append("wedge 0 is not captured radially in 3D (1 mm outward shift did not collide)")
        return errs
