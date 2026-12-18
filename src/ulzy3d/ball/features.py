"""Features: what is added to or cut from the ball's parts beyond the seam, each a function of
the steps (the sphere, the seam) and its own sizes. Each is empty when its size is 0 or empty."""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from manifold3d import CrossSection, JoinType, Manifold, OpType

from .seam import Seam
from .sphere import Sphere

RING_END = 0.8      # mm, a part ends where, outside a round seam, it would be thinner than this
GROOVE_STEPS = 12   # steps the V-groove along the seams is built of
BEVEL_STEPS = 4     # and the bevel at the foot
DIMPLE_STEP = 0.4   # mm, upright rim of the dish on top


def ring_ends(sphere: Sphere, seam: Seam, ends: Sequence[tuple[float, float]]) -> Manifold:
    """Where a part, outside one of the ornament's round seams, is thinner than its ledge.
    `ends`: each (the seam's inner radius in mm, the ledge's thickness).

    A round seam's wall is upright and meets the ball at a slant: outside it, above and below
    the middle, the part would thin to a knife edge (28 deg at the hoop, 42 at the naslakh's
    ring) the slicer leaves unprinted. Cut off there, it ends in a small flat ledge instead.
    The hoop, outside the outermost seam, ends thicker: its lower ledge stands on supports,
    and a ledge two beads wide peels off them."""
    R, g = sphere.radius, seam.lattice.xy_gap
    out = Manifold()
    for inner, end in ends:
        if inner + g + end >= R:
            continue
        z = math.sqrt(R * R - (inner + g + end) ** 2)
        ring = (CrossSection.circle(R + 1, sphere.segments)
                - CrossSection.circle(inner - 0.01, sphere.segments)).extrude(R)
        out += ring.translate((0, 0, z)) + ring.translate((0, 0, -z - R))
    return out


def band_cut(sphere: Sphere, grid: Sequence[str] | None, n: int, depth: float,
             wall_deg: float) -> Manifold:
    """What to cut from the ground to leave the `grid` ('.' = ground) raised round the ball's
    middle, `n` periods round, its ground `depth` mm deep. Laid out in square cells, Mercator
    fashion, so that it keeps its right angles (as soyombo_ball's meander).

    Cut square to the ball, walls would overhang below the middle; cut at a slant (`wall_deg`
    from flat at least), the lips below them would be thin as a knife. What both cuts have in
    common has neither fault."""
    if not grid:
        return Manifold()
    rows, cols, R = len(grid), len(grid[0]), sphere.radius
    cell = 2 * math.pi / (n * cols)
    cells = [CrossSection.square((1, 1)).translate((c, rows - 1 - r))
             for r, row in enumerate(grid) for c, ch in enumerate(row) if ch == "."]
    plan = CrossSection.batch_boolean(cells, OpType.Add)

    def wrapped(section, steepest):
        def wrap(q):
            a = q[:, 0] * cell
            lat = np.arctan(np.sinh((q[:, 1] - rows / 2) * cell))
            nv = np.c_[np.cos(lat) * np.cos(a), np.cos(lat) * np.sin(a), np.sin(lat)]
            up = np.maximum(np.arcsin(np.clip(nv[:, 2], -1, 1)), steepest)
            flat = nv[:, :2] / np.maximum(np.hypot(nv[:, 0], nv[:, 1]), 1e-9)[:, None]
            way = np.c_[flat * np.cos(up)[:, None], np.sin(up)]
            return R * nv + (-1.2 + 1.8 * q[:, 2:]) * way
        return section.extrude(1).refine_to_length(0.25).warp_batch(wrap)
    wide = plan.offset(0.02, JoinType.Miter)
    one = wrapped(wide, -math.pi / 2) ^ wrapped(plan, math.radians(wall_deg))
    whole = Manifold.batch_boolean([one.rotate((0, 0, 360 * k / n))
                                    for k in range(n)], OpType.Add)
    return whole - Manifold.sphere(R - depth, sphere.segments)


def seam_groove(sphere: Sphere, seam: Seam, depth: float,
                half_width: float | None = None) -> Manifold:
    """A V-groove, `depth` deep and 2 `half_width` wide (None: as deep, a 90 deg V), along
    every seam where it meets the ball's surface, in GROOVE_STEPS steps. Where a strip's wall
    meets the ball at a slant, the strip would end in a knife edge, too thin to print and sharp
    in the hand; the groove cuts it back to a flat. It also draws the seams as lines."""
    if depth <= 0:
        return Manifold()
    R, ink, g = sphere.radius, seam.sections["ink"], seam.lattice.xy_gap
    out = Manifold()
    for k in range(1, GROOVE_STEPS + 1):
        d = depth * k / GROOVE_STEPS
        half = (half_width or depth) * (GROOVE_STEPS - k + 1) / GROOVE_STEPS
        band = ink.offset(g + half, JoinType.Miter) - ink.offset(-half, JoinType.Miter)
        shell = Manifold.sphere(R + 1, sphere.segments) - Manifold.sphere(R - d, sphere.segments)
        out += shell ^ seam.screw.extrude(band)
    return out


def dimple_rim(sphere: Sphere, radius: float) -> float:
    """Height of the dish's rim, `radius` round, where its upright step meets its floor."""
    return math.sqrt(sphere.radius ** 2 - radius ** 2) - DIMPLE_STEP


def dimple_cut(sphere: Sphere, depth: float, radius: float) -> Manifold:
    """A shallow dish round the top pole, `depth` deep below its rim and `radius` round, cut
    from the ground only: a thumb pressed into it meets the ink's strokes standing in it, and
    pushes the ink out at the foot while the fingers hold the hoop.

    On top it faces up and prints as top skin. In the foot it was a ceiling over the bed: the
    slicer filled it with support that could not be got out."""
    if depth <= 0:
        return Manifold()
    d, a, R = depth, radius, sphere.radius
    rs = (a * a + d * d) / (2 * d)                      # the dish's sphere
    z = dimple_rim(sphere, radius)
    dish = Manifold.sphere(rs, sphere.segments).translate((0, 0, z - d + rs))
    above = Manifold.cube((2 * a + 2, 2 * a + 2, R + 1 - z), center=False).translate(
        (-a - 1, -a - 1, z))                            # its rim upright: no knife edge
    return Manifold.cylinder(2 * R + 2, a, a, sphere.segments).translate(
        (0, 0, -R - 1)) ^ (dish + above)


def grip_cut(sphere: Sphere, seam: Seam, r0: float, r1: float, r_ring: float, n: int, w: float,
             d: float) -> Manifold:
    """`n` notches across the ink's round band between the seams at radii `r0` and `r1` (mm),
    top and bottom, `d` deep and `w` wide: something to turn it by. `r_ring`: the band's outer
    seam. Upright walls, the floor the ball's own curve: no overhang."""
    if n <= 0:
        return Manifold()
    R, g = sphere.radius, seam.lattice.xy_gap
    r0, r1 = r0 + RING_END + 0.2, r1 + g + 1.0      # out across the seam; a ledge inside
    shell = Manifold.sphere(R - d, sphere.segments)
    white = seam.extruded("ground")
    kept = []
    for k in range(n):
        turn = (0, 0, 360 * k / n)
        for z0, z1 in ((0, R + 1), (-R - 1, 0)):         # top and bottom apart
            notch = Manifold.cube((r1 - r0, w, z1 - z0)).translate((r0, -w / 2, z0))
            beside = Manifold.cube((r_ring - 0.3 - r0, w + 2 * RING_END, z1 - z0)).translate(
                (r0, -w / 2 - RING_END, z0))
            if ((beside - shell).rotate(turn) ^ white).volume() > 1e-6:
                continue                                 # by a crossing: would leave a sliver
            kept.append(notch.rotate(turn))
    all_round = Manifold.batch_boolean(kept, OpType.Add)
    return all_round - shell


def flat_depth(sphere: Sphere, seam: Seam, r_in: float, ring_end: float = RING_END) -> float:
    """Depth below the centre of a flat under the band whose inner seam is at `r_in` mm: the
    height `ring_ends` cuts the band to above that seam (`ring_end` thick), as deep below."""
    r = r_in + seam.lattice.xy_gap + ring_end
    return math.sqrt(sphere.radius ** 2 - r * r)


def flat_band(sphere: Sphere, seam: Seam, r_in: float, r_out: float, flat_z: float,
              notch: float = 0.0, lip: float = 1.5) -> dict[str, Manifold]:
    """The round band between the seams at `r_in` and `r_out` (mm) levelled underneath at
    `flat_z` mm below the centre, a short cylinder to pull the ink out by: what each part gains
    above that flat where the ball curves away ("ink", "ground": the band's strokes and the
    ground crossing it, both, so the flat is whole), and what is cut ("cut"): below the flat,
    and a `notch` round the band's outside, `lip` above the flat, for a finger to catch. The
    notch's floor is level, the finger pulls on it; its roof slopes up 45 deg out to the band's
    edge, no overhang. All within the band, through the same twisted extrusion: the parts still
    screw apart either way. The top keeps the ball's curve. Empty if the band is."""
    none = Manifold()
    if r_out <= r_in:
        return {"ink": none, "ground": none, "cut": none}
    R, g, h = sphere.radius, seam.lattice.xy_gap, flat_z
    r_a, r_b = r_in - g / 2, r_out + g / 2
    ring = CrossSection.circle(r_b, sphere.segments) - CrossSection.circle(r_a, sphere.segments)
    below = ring.extrude(h).translate((0, 0, -h))
    cut = ring.extrude(R).translate((0, 0, -h - R))
    if notch > 0:
        d, z = notch, -h + lip
        out = r_b + 1.0
        profile = CrossSection([[(r_b - d, z), (out, z), (out, z + out - (r_b - d))]])
        cut = cut + Manifold.revolve(profile, sphere.segments)
    return {"ink": below ^ seam.extruded("ink"),
            "ground": below ^ seam.extruded("ground"), "cut": cut}


def bevels(sphere: Sphere, seam: Seam, size: float) -> dict[str, Manifold]:
    """What to cut from each part so that at the foot their edges stand back from each other by
    `size` more, narrowing to nothing `size` up: the first layer squashes out, and the parts
    would catch there going together. Built in BEVEL_STEPS steps."""
    if size <= 0:
        return {"ink": Manifold(), "ground": Manifold()}
    b, n, z0, R = size, BEVEL_STEPS, -sphere.low, sphere.radius
    ink, hole = seam.sections["ink"], seam.sections["hole"]
    out = {"ink": [], "ground": []}
    for i in range(n):
        w = b * (n - i) / n
        slab = Manifold.cube((4 * R, 4 * R, b * (i + 1) / n + 1)).translate(
            (-2 * R, -2 * R, z0 - 1))
        out["ink"].append(slab - seam.screw.extrude(ink.offset(-w, JoinType.Miter)))
        out["ground"].append(slab ^ seam.screw.extrude(hole.offset(w, JoinType.Miter)))
    return {k: Manifold.batch_boolean(v, OpType.Add) for k, v in out.items()}
