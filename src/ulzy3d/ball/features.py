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
BEVEL_STEPS = 4     # steps the bevel at the foot is built of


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
