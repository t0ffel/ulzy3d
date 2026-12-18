"""ScrewBall: a ball of two parts, an ornament's strokes and its ground, that screw together.

The strokes, drawn in a disc of radius 1, are extruded right through the ball with a constant
twist (`ScrewLattice`). The ink part is the ball inside that extrusion; the ground part is the
ball outside it, less a clearance. Seen from straight above, the two colours draw the ornament
exactly; from below, it is swirled by the twist (with no twist, exact from both ends).

What makes the top view exact: a point of the ornament at radius r is seen where the ball's top
is above it, at height sqrt(R^2 - r^2). The extrusion has turned by a known angle there, so the
section it is extruded from has that point turned back by as much. The section is warped; what
shows on top is not.

The strokes fill a disc a little smaller than the ball. Outside it is ground: a hoop round the
ball's middle that holds the ground together, which the strokes cut into pockets otherwise. Both
sides must each be one piece; the ornament has to be drawn so.

Printed upright on a small flat at the bottom pole, apart. Below the equator the ball's own
underside overhangs, so the slicer's supports hold it there (`supported_below`); above it, and
inside the lattices everywhere, it prints without.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
from manifold3d import CrossSection, JoinType, Manifold, OpType

from . import plate
from .joints import ScrewLattice
from .joints.lattice import slide

SPACE = 6.0         # mm, between the parts on the plate
STEP = 0.25         # mm, between points of an outline before it is warped
REACH = 1.0         # mm, the extrusion runs on past the ball at both ends
RING_END = 0.8      # mm, a part ends where, outside a round seam, it would be thinner than this
GROOVE_STEPS = 12   # steps the V-groove along the seams is built of
BEVEL_STEPS = 4     # and the bevel at the foot
SWEEP_STEPS = 16    # turns the swept hole is joined from
SWEEP_TOL = 0.001   # mm, it is simplified by
DIMPLE_STEP = 0.4   # mm, upright rim of the dish on top


@dataclass(frozen=True, eq=False)
class ScrewBall:
    """name: the figure's. ink: the ornament's strokes in a disc of radius 1, one piece, its
    ground in that disc one piece with the hoop round it."""
    name: str
    ink: CrossSection = field(repr=False)
    radius: float = 20.0        # mm
    twist: float = 90.0         # deg over the ball's height
    gap: float = 0.2            # mm, square to the walls
    inset: float = 0.92         # of the radius: the strokes' disc; outside it, the hoop
    foot_r: float = 8.0         # mm, the flat it stands on
    wall: float | None = None   # mm, narrowest strip or gap; None: the print limit
    groove: float = 0.0         # mm, depth of the V-groove along every seam on the outside
    groove_w: float | None = None   # mm, its half width at the surface; None: as deep (90 deg V)
    rings: tuple[float, ...] = (1.0,)   # radii of the ornament's round seams; 1: the hoop's
    hoop_end: float = RING_END  # mm, the ground outside the outermost seam ends this thick
    band: tuple[str, ...] | None = None  # grid ('.' = ground) of a band round the middle
    band_n: int = 6             # periods round
    band_depth: float = 0.7     # mm, how deep its ground lies
    band_wall: float = 50.0     # deg from flat at least, walls that face down: no overhang
    dimple: float = 0.0         # mm deep, a dish in the ground's top: a thumb pushes the ink out
    dimple_r: float = 7.0       # mm, its radius on the ball
    grip: tuple[float, float] | None = None  # radii (of the strokes' disc) between which to notch
    grip_n: int = 24            # notches round, top and bottom, in the ink
    grip_w: float = 1.0         # mm wide
    grip_d: float = 0.6         # mm deep
    bevel: float = 0.0          # mm, both parts' edges drawn back at the foot, where they meet
    flats: tuple[float, float] | None = None  # radii (of the strokes' disc) of a round band
                                # whose bottom is flat, not the ball's curve
    flat_z: float | None = None  # mm below the centre, that flat; None: where `rings` cut it
    notch: float = 0.0          # mm deep, a groove round the flat band's outside, to pull by
    notch_lip: float = 1.5      # mm, the band left under it
    sweep: float = 0.0          # mm, the hole swept along the screw each way: room for layer steps
    steep: float = 1.0          # the steepest the top may fall, per mm out, where it is undone
    divisions: int = 120        # sections in the twisted extrusion
    segments: int = 192         # round the ball

    loose = True

    # ------------------------------------------------------------------ the screw

    @property
    def rate(self) -> float:
        """Twist, deg per mm."""
        return self.twist / (2 * self.radius)

    @property
    def low(self) -> float:
        """Height of the foot below the centre."""
        return math.sqrt(self.radius ** 2 - self.foot_r ** 2)

    @property
    def lattice(self) -> ScrewLattice:
        return ScrewLattice(rate=self.rate, gap=self.gap, wall_r=self.inset * self.radius + 0.5,
                            travel=2 * self.radius + 1.0, wall=self.wall)

    def turned(self, z):
        """deg the extrusion has turned at height z (it starts REACH below the ball)."""
        return self.rate * (np.asarray(z) + self.radius + REACH)

    def seen(self, r):
        """Height whose twist each radius is turned back by: the ball's top, sqrt(R^2 - r^2),
        until it falls `steep` mm per mm; from there on, a straight line as steep. Undoing the
        whole fall near the rim would shear the strips there thin. So the top view is exact
        out to that radius, and a little turned beyond it, where the ball is seen aslant."""
        R, k = self.radius, self.steep
        r = np.asarray(r, float)
        r_k = R * k / math.sqrt(1 + k * k)
        top = np.sqrt(np.clip(R * R - r * r, 0, None))
        return np.where(r <= r_k, top, math.sqrt(R * R - r_k * r_k) - k * (r - r_k))

    def _unwarp(self, cs: CrossSection) -> CrossSection:
        R = self.radius
        out = []
        for p in cs.to_polygons():
            p = np.asarray(p)
            p = np.vstack([a + (b - a) * np.arange(n)[:, None] / n
                           for a, b in zip(p, np.roll(p, -1, axis=0))
                           for n in [max(1, math.ceil(np.linalg.norm(b - a) / STEP))]])
            r = np.hypot(p[:, 0], p[:, 1])
            top = self.seen(r)
            phi = np.arctan2(p[:, 1], p[:, 0]) - np.radians(self.turned(top))
            out.append(np.column_stack([r * np.cos(phi), r * np.sin(phi)]))
        return CrossSection(out)

    @cached_property
    def sections(self) -> dict[str, CrossSection]:
        """The 2D sections the extrusion starts from, below the ball: every horizontal section of
        either part is its own turned, and cut by the ball's outline."""
        R = self.radius
        ink = self._unwarp(self.ink.scale((self.inset * R, self.inset * R)))
        hole = ink.offset(self.lattice.xy_gap, JoinType.Miter)
        if self.sweep > 0:
            hole = self._swept(hole)
        return {"ink": ink, "hole": hole,
                "ground": CrossSection.circle(R, self.segments) - hole}

    def _swept(self, cs: CrossSection) -> CrossSection:
        """cs swept `sweep` mm along the screw each way: turned by up to rate * sweep either way.

        Printed in layers, a wall that slants steps out from its slope by up to half a layer's
        height times its slant, and once the screw turns, the two parts' steps are out of line
        and rub. A wall slants as far as it faces round the axis and stands out from it: the
        sides of strips near the rim most, round seams not at all. Turning the hole widens the
        gap by just that, r * rate * sweep where a wall faces round, nothing on a round seam.

        The turned copies leave corners microns apart, which an STL's float32 would merge into
        an open mesh: the outline is simplified by SWEEP_TOL. That moves it by more than SWEEP_TOL
        at sharp corners, inward too: on the naslakh ball up to 7 um at sweep 0.05, 3 um at 0.1,
        well inside the 0.01 mm the joint's gap checks allow."""
        a = self.rate * self.sweep
        return CrossSection.batch_boolean(
            [cs.rotate(t) for t in np.linspace(-a, a, SWEEP_STEPS + 1)], OpType.Add
        ).simplify(SWEEP_TOL)

    def _extruded(self, cs: CrossSection) -> Manifold:
        h = 2 * (self.radius + REACH)
        return (cs.extrude(h, n_divisions=self.divisions, twist_degrees=self.rate * h)
                .translate((0, 0, -self.radius - REACH)))

    # ------------------------------------------------------------------ the parts

    @cached_property
    def ball(self) -> Manifold:
        """The whole ball about the origin, its foot cut flat."""
        R = self.radius
        floor = Manifold.cube((3 * R, 3 * R, 2 * R), center=True).translate((0, 0, R - self.low))
        return Manifold.sphere(R, self.segments) ^ floor

    @cached_property
    def ring_ends(self) -> Manifold:
        """Where a part, outside one of the ornament's round seams (`rings`), is thinner than
        RING_END. A round seam's wall is upright and meets the ball at a slant: outside it, above
        and below the middle, the part would thin to a knife edge (28 deg at the hoop, 42 at the
        naslakh's ring) the slicer leaves unprinted. Cut off there, it ends in a small flat
        ledge instead. The hoop, outside the outermost seam, ends `hoop_end` thick: its lower
        ledge stands on supports, and a ledge two beads wide peels off them."""
        R, g = self.radius, self.lattice.xy_gap
        out = Manifold()
        for c in self.rings:
            inner = c * self.inset * R
            end = self.hoop_end if c == max(self.rings) else RING_END
            if inner + g + end >= R:
                continue
            z = math.sqrt(R * R - (inner + g + end) ** 2)
            ring = (CrossSection.circle(R + 1, self.segments)
                    - CrossSection.circle(inner - 0.01, self.segments)).extrude(R)
            out += ring.translate((0, 0, z)) + ring.translate((0, 0, -z - R))
        return out

    @cached_property
    def band_cut(self) -> Manifold:
        """What to cut from the ground to leave the `band` grid raised round the ball's middle,
        `band_n` periods round. Laid out in square cells, Mercator fashion, so that it keeps its
        right angles (as soyombo_ball's meander).

        Cut square to the ball, walls would overhang below the middle; cut at a slant, the lips
        below them would be thin as a knife. What both cuts have in common has neither fault."""
        if not self.band:
            return Manifold()
        rows, cols, R = len(self.band), len(self.band[0]), self.radius
        cell = 2 * math.pi / (self.band_n * cols)
        cells = [CrossSection.square((1, 1)).translate((c, rows - 1 - r))
                 for r, row in enumerate(self.band) for c, ch in enumerate(row) if ch == "."]
        plan = CrossSection.batch_boolean(cells, OpType.Add)

        def wrapped(section, steepest):
            def wrap(q):
                a = q[:, 0] * cell
                lat = np.arctan(np.sinh((q[:, 1] - rows / 2) * cell))
                n = np.c_[np.cos(lat) * np.cos(a), np.cos(lat) * np.sin(a), np.sin(lat)]
                up = np.maximum(np.arcsin(np.clip(n[:, 2], -1, 1)), steepest)
                flat = n[:, :2] / np.maximum(np.hypot(n[:, 0], n[:, 1]), 1e-9)[:, None]
                way = np.c_[flat * np.cos(up)[:, None], np.sin(up)]
                return R * n + (-1.2 + 1.8 * q[:, 2:]) * way
            return section.extrude(1).refine_to_length(0.25).warp_batch(wrap)
        wide = plan.offset(0.02, JoinType.Miter)
        one = wrapped(wide, -math.pi / 2) ^ wrapped(plan, math.radians(self.band_wall))
        whole = Manifold.batch_boolean([one.rotate((0, 0, 360 * k / self.band_n))
                                        for k in range(self.band_n)], OpType.Add)
        return whole - Manifold.sphere(R - self.band_depth, self.segments)

    @cached_property
    def seam_groove(self) -> Manifold:
        """A V-groove, `groove` deep and 2 `groove_w` wide, along every seam where it meets the ball's
        surface, in GROOVE_STEPS steps. Where a strip's wall meets the ball at a slant, the strip
        would end in a knife edge, too thin to print and sharp in the hand; the groove cuts it
        back to a flat. It also draws the seams as lines."""
        if self.groove <= 0:
            return Manifold()
        R, ink, g = self.radius, self.sections["ink"], self.lattice.xy_gap
        out = Manifold()
        for k in range(1, GROOVE_STEPS + 1):
            depth = self.groove * k / GROOVE_STEPS
            half = (self.groove_w or self.groove) * (GROOVE_STEPS - k + 1) / GROOVE_STEPS
            band = ink.offset(g + half, JoinType.Miter) - ink.offset(-half, JoinType.Miter)
            shell = Manifold.sphere(R + 1, self.segments) - Manifold.sphere(R - depth, self.segments)
            out += shell ^ self._extruded(band)
        return out

    @property
    def dimple_rim(self) -> float:
        """Height of the dish's rim, where its upright step meets its floor."""
        return math.sqrt(self.radius ** 2 - self.dimple_r ** 2) - DIMPLE_STEP

    @cached_property
    def dimple_cut(self) -> Manifold:
        """A shallow dish round the top pole, `dimple` deep below its rim and `dimple_r` round,
        cut from the ground only: a thumb pressed into it meets the ink's strokes standing in
        it, and pushes the ink out at the foot while the fingers hold the hoop.

        On top it faces up and prints as top skin. In the foot it was a ceiling over the bed:
        the slicer filled it with support that could not be got out."""
        if self.dimple <= 0:
            return Manifold()
        d, a, R = self.dimple, self.dimple_r, self.radius
        rs = (a * a + d * d) / (2 * d)                      # the dish's sphere
        z = self.dimple_rim
        dish = Manifold.sphere(rs, self.segments).translate((0, 0, z - d + rs))
        above = Manifold.cube((2 * a + 2, 2 * a + 2, R + 1 - z), center=False).translate(
            (-a - 1, -a - 1, z))                            # its rim upright: no knife edge
        return Manifold.cylinder(2 * R + 2, a, a, self.segments).translate(
            (0, 0, -R - 1)) ^ (dish + above)

    @cached_property
    def grip_cut(self) -> Manifold:
        """`grip_n` notches across the ink's round band between the `grip` radii, top and
        bottom, `grip_d` deep and `grip_w` wide: something to turn it by. Upright walls, the
        floor the ball's own curve: no overhang."""
        if not self.grip:
            return Manifold()
        R, d, g = self.radius, self.grip_d, self.lattice.xy_gap
        r0, r1 = (c * self.inset * R for c in self.grip)
        r0, r1 = r0 + RING_END + 0.2, r1 + g + 1.0      # out across the seam; a ledge inside
        w = self.grip_w
        r_ring = self.grip[1] * self.inset * R               # the band's outer seam
        shell = Manifold.sphere(R - d, self.segments)
        white = self._extruded(self.sections["ground"])
        kept = []
        for k in range(self.grip_n):
            turn = (0, 0, 360 * k / self.grip_n)
            for z0, z1 in ((0, R + 1), (-R - 1, 0)):         # top and bottom apart
                notch = Manifold.cube((r1 - r0, w, z1 - z0)).translate((r0, -w / 2, z0))
                beside = Manifold.cube((r_ring - 0.3 - r0, w + 2 * RING_END, z1 - z0)).translate(
                    (r0, -w / 2 - RING_END, z0))
                if ((beside - shell).rotate(turn) ^ white).volume() > 1e-6:
                    continue                                 # by a crossing: would leave a sliver
                kept.append(notch.rotate(turn))
        all_round = Manifold.batch_boolean(kept, OpType.Add)
        return all_round - shell

    @property
    def flat_h(self) -> float:
        """Depth of the band's flat below the centre: by default the height `ring_ends` cuts
        the band to above its inner seam, as deep below."""
        if self.flat_z is not None:
            return self.flat_z
        r = self.flats[0] * self.inset * self.radius + self.lattice.xy_gap + RING_END
        return math.sqrt(self.radius ** 2 - r * r)

    @cached_property
    def flat_band(self) -> dict[str, Manifold]:
        """The `flats` band's underside levelled at `flat_h` below the centre, a short cylinder
        to pull the ink out by: what each part gains above that flat where the ball curves away
        ("ink", "ground": the band's strokes and the ground crossing it, both, so the flat is
        whole), and what is cut ("cut"): below the flat, and a `notch` round the band's outside,
        `notch_lip` above the flat, for a finger to catch. The notch's floor is level, the
        finger pulls on it; its roof slopes up 45 deg out to the band's edge, no overhang.
        All within the band, through the same twisted extrusion: the parts still screw apart
        either way. The top keeps the ball's curve."""
        none = Manifold()
        if not self.flats:
            return {"ink": none, "ground": none, "cut": none}
        R, g, s, h = self.radius, self.lattice.xy_gap, self.inset * self.radius, self.flat_h
        r_a, r_b = self.flats[0] * s - g / 2, self.flats[1] * s + g / 2
        ring = CrossSection.circle(r_b, self.segments) - CrossSection.circle(r_a, self.segments)
        below = ring.extrude(h).translate((0, 0, -h))
        cut = ring.extrude(R).translate((0, 0, -h - R))
        if self.notch > 0:
            d, z = self.notch, -h + self.notch_lip
            out = r_b + 1.0
            profile = CrossSection([[(r_b - d, z), (out, z), (out, z + out - (r_b - d))]])
            cut = cut + Manifold.revolve(profile, self.segments)
        return {"ink": below ^ self._extruded(self.sections["ink"]),
                "ground": below ^ self._extruded(self.sections["ground"]), "cut": cut}

    @cached_property
    def bevels(self) -> dict[str, Manifold]:
        """What to cut from each part so that at the foot their edges stand back from each
        other by `bevel` more, narrowing to nothing `bevel` up: the first layer squashes out,
        and the parts would catch there going together. Built in BEVEL_STEPS steps."""
        if self.bevel <= 0:
            return {"ink": Manifold(), "ground": Manifold()}
        b, n, z0 = self.bevel, BEVEL_STEPS, -self.low
        ink, hole = self.sections["ink"], self.sections["hole"]
        out = {"ink": [], "ground": []}
        for i in range(n):
            w = b * (n - i) / n
            slab = Manifold.cube((4 * self.radius, 4 * self.radius, b * (i + 1) / n + 1)).translate(
                (-2 * self.radius, -2 * self.radius, z0 - 1))
            out["ink"].append(slab - self._extruded(ink.offset(-w, JoinType.Miter)))
            out["ground"].append(slab ^ self._extruded(hole.offset(w, JoinType.Miter)))
        return {k: Manifold.batch_boolean(v, OpType.Add) for k, v in out.items()}

    @cached_property
    def _assembled(self) -> dict[str, Manifold]:
        cut = self.seam_groove
        cut = cut + self.ring_ends
        bev, flat = self.bevels, self.flat_band
        cut = cut + flat["cut"]
        return {"ink": (self.ball ^ self._extruded(self.sections["ink"])) + flat["ink"] - cut
                - self.grip_cut - bev["ink"],
                "ground": ((self.ball - self._extruded(self.sections["hole"])) + flat["ground"])
                - cut - self.band_cut - self.dimple_cut - bev["ground"]}

    def assembled(self) -> dict[str, Manifold]:
        """The closed ball about its centre, by part name."""
        return dict(self._assembled)

    def slid(self, dz: float) -> dict[str, Manifold]:
        """Opened: the ground slid dz mm up its screw."""
        a = self.assembled()
        return {"ink": a["ink"], "ground": slide(a["ground"], dz, self.rate)}

    @cached_property
    def _solids(self) -> dict[str, Manifold]:
        up = (0, 0, self.low)
        a = self._assembled
        return {"ink": a["ink"].translate(up),
                "ground": a["ground"].translate(up).translate((2 * self.radius + SPACE, 0, 0))}

    def solids(self) -> dict[str, Manifold]:
        """The parts by name, as printed: upright on their feet, side by side. On the foot a
        part is many strips, which join only higher up: a brim holds them on the bed."""
        return dict(self._solids)

    # ------------------------------------------------------------------ Piece

    @property
    def supported_below(self) -> float:
        """mm above the bed up to which the slicer's supports hold the parts: the equator."""
        return self.low

    def part_names(self) -> list[str]:
        return list(self._solids)

    def parts(self) -> list[tuple[np.ndarray, np.ndarray]]:
        return [plate.from_manifold(m) for m in self._solids.values()]

    def assembled_parts(self) -> list[tuple[np.ndarray, np.ndarray]]:
        return [plate.from_manifold(m) for m in self._assembled.values()]

    def joints(self):
        def resolve():
            a, s = self._assembled, self.sections
            return (a["ink"], a["ground"]), {"sections": [s["ink"], s["ground"]]}
        return [self.lattice.bind(name=f"{self.name}/screw", resolve=resolve)]

    def summary(self) -> str:
        how = f"{self.twist:.0f} deg of twist" if self.twist else "sliding straight"
        return (f"{self.name}: {2 * self.radius:.0f} mm ball of 2 parts, ornament and ground, "
                f"that screw together, {how}; supports under the lower half")
