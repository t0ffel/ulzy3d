"""A band cut into a ball, its lines left level with it: right round the middle, or over the top
of a dome. A repeat is laid out flat and wrapped Mercator fashion, so that it keeps its right
angles."""
import math
from collections.abc import Callable

import numpy as np
from manifold3d import CrossSection, JoinType, Manifold, OpType

from .joints.lattice import narrow

Band = tuple[CrossSection, float]   # ground and height, for a repeat 1 long, about y = 0: Drawing.ground()
BAND_STEP = 1 / 48                  # of a repeat, the sides it is bent in
BAND_OVER = 1 / 600                 # of a repeat, how much wider the square cut is than the slanting one
PAST = 0.01                         # of a repeat, how far a run of them goes past its ends


def band_thin(ball_r: float, band: Band, n: int, wall: float) -> list[str]:
    """Where a line of the band, or a groove beside it, is narrower than `wall`: three repeats as
    they are at the band's edge, nearest the poles and so smallest."""
    ground, height = band
    angle = 2 * np.pi / n
    scale = ball_r * angle / np.cosh(height / 2 * angle)
    grooves = _repeated(ground, 0, 3)
    # what they leave of a block larger all round: neither the plain ball nor the cut ends are thin
    lines = CrossSection.square((4, height + 1)).translate((-0.5, -(height + 1) / 2)) - grooves
    return [f"{what}: {e}" for what, section in (("line", lines), ("groove", grooves))
            for e in narrow(section.scale((scale, scale)), wall)]


def band_ground(ball_r: float, band: Band, n: int, depth: float, wall_deg: float, *,
                segments: int) -> Manifold:
    """What to cut from a ball to leave the band round its z axis, all the way, its ground `depth`
    mm deep, `n` repeats, the first beginning at +x. Walls lie `wall_deg` from flat at least."""
    def normal(a, lat):
        return np.c_[np.cos(lat) * np.cos(a), np.cos(lat) * np.sin(a), np.sin(lat)]
    # in two halves: wrapped whole, its two ends would meet
    halves = [_wrapped(ball_r, band, n, first, last, depth, wall_deg, normal)
              for first, last in ((0, n / 2), (n / 2, n))]
    return halves[0] + halves[1] - Manifold.sphere(ball_r - depth, segments)


def band_ground_over(ball_r: float, band: Band, n: int, depth: float, wall_deg: float, *,
                     segments: int) -> Manifold:
    """The same about the y axis, over the top of a dome from edge to edge: half the repeats."""
    def normal(a, lat):
        return np.c_[np.cos(lat) * np.cos(a), -np.sin(lat), np.cos(lat) * np.sin(a)]
    return (_wrapped(ball_r, band, n, 0, n // 2, depth, wall_deg, normal)
            - Manifold.sphere(ball_r - depth, segments))


def band_reach(band: Band, n: int, depth: float, wall_deg: float) -> float:
    """mm, how far in along its slant a wall must go to be past the ground all over the band. At
    worst it slants to the ball's normal by `wall_deg` and the latitude of the band's edge."""
    lat = math.atan(math.sinh(band[1] / 2 * 2 * math.pi / n))
    steep = math.radians(wall_deg) + lat
    if steep >= math.pi / 2:
        raise ValueError(f"a wall at {wall_deg:g} deg never reaches the band's ground at its edge")
    return depth / math.cos(steep) + 0.5


def _repeated(ground: CrossSection, first: int, last: int) -> CrossSection:
    return CrossSection.batch_boolean([ground.translate((k, 0)) for k in range(first, last)],
                                      OpType.Add)


def _wrapped(ball_r: float, band: Band, n: int, first: float, last: float, depth: float,
             wall_deg: float, normal: Callable[[np.ndarray, np.ndarray], np.ndarray]) -> Manifold:
    """The band's ground from repeat `first` to `last`, as a body from under the ground to over the
    ball. `normal`: (angle along the band, latitude off its middle) -> the ball's unit normals.

    Cut square to the ball, walls would overhang low on it; cut at a slant, the lips below them
    would be thin as a knife. What both cuts have in common has neither fault."""
    if not 0 <= depth < ball_r:
        raise ValueError(f"a band's depth of {depth:g} mm is not from 0 to less than the ball's "
                         f"radius, {ball_r:g}")
    ground, height = band
    angle = 2 * np.pi / n               # rad round the ball, a repeat
    below, above = band_reach(band, n, depth, wall_deg), 0.6    # mm, past ground and ball
    # the repeats joined while flat, so that no skin is left where the ground runs on from one to
    # the next; and a little past the ends, where the first and the last would end
    run = CrossSection.square((last - first + 2 * PAST, 2 * height)).translate((first - PAST, -height))
    plan = _repeated(ground, math.floor(first) - 1, math.ceil(last) + 1) ^ run

    def wrapped(section, steepest):
        def wrap(q):
            v = normal(q[:, 0] * angle, np.arctan(np.sinh(q[:, 1] * angle)))
            up = np.maximum(np.arcsin(np.clip(v[:, 2], -1, 1)), steepest)
            flat = v[:, :2] / np.maximum(np.hypot(v[:, 0], v[:, 1]), 1e-9)[:, None]
            way = np.c_[flat * np.cos(up)[:, None], np.sin(up)]
            return ball_r * v + (-below + (below + above) * q[:, 2:] / BAND_STEP) * way
        return section.extrude(BAND_STEP).refine_to_length(BAND_STEP).warp_batch(wrap)
    wide = plan.offset(BAND_OVER, JoinType.Miter)
    return wrapped(wide, -np.pi / 2) ^ wrapped(plan, np.radians(wall_deg))
