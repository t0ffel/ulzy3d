"""The ball Soyombo's four parts, each a function of explicit numbers: sun, ring, moon, flame.
Lengths in mm. None knows of the connectors that hold them together."""
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from manifold3d import CrossSection, Error, JoinType, Manifold, Mesh, OpType
from scipy.spatial import Voronoi

from ulzy3d.emblem import SEGMENTS, disc
from ulzy3d.joints import BayonetSocket
from ulzy3d.joints.lathe import lathe

OUTLINE_STEP = 0.2          # mm, between points on the flame's outline


# ------------------------------------------------------------------ the sun

@dataclass(frozen=True)
class Sun:
    dome: Manifold          # two of them, on its flat face
    pin: Manifold           # standing on z = 0


def sun(ball_r, foot, pin_r, pin_l, pin_deep, pin_play, band: Sequence[str], band_n, band_cut,
        band_wall) -> Sun:
    """pin_r: the six-sided hole's, to its corners; pin_deep: its depth, up to its pointed roof;
    pin_play: pin to hole; band_n: repeats round the ball; band_wall: deg from flat."""
    return Sun(_dome(ball_r, foot, pin_r, pin_deep)
               - band_ground(ball_r, band, int(band_n), band_cut, band_wall),
               _pin(pin_r - pin_play, pin_l))


def _cell(band: Sequence[str], n: int) -> float:
    """Side of the meander's square cells, rad round the ball."""
    return 2 * np.pi / (n * len(band[0]))


def band_cell(ball_r, band: Sequence[str], n: int) -> float:
    """The narrowest cell: its first and last rows, nearest the poles."""
    c = _cell(band, n)
    return float(ball_r * c / np.cosh(len(band) / 2 * c))


def band_ground(ball_r, band: Sequence[str], n: int, cut, wall) -> Manifold:
    """What to cut from a dome to leave its half of the meander, which runs over the top from
    edge to edge. Laid out in square cells, Mercator fashion, so that it keeps its right angles.

    Cut square to the ball, walls would overhang low on the dome; cut at a slant, the lips below
    them would be thin as a knife. What both cuts have in common has neither fault."""
    cols, rows = len(band[0]), len(band)
    cell = _cell(band, n)
    cells = [CrossSection.square((1, 1)).translate((c, rows - 1 - r))
             for r, row in enumerate(band) for c, ch in enumerate(row) if ch == "."]
    plan = CrossSection.batch_boolean(cells, OpType.Add)
    below, above = cut + 0.5, 0.6       # mm, how far the cut's body goes, past ground and ball

    def wrapped(section, k, steepest):
        def wrap(q):
            a = (q[:, 0] - 0.5 + k * cols) * cell       # the domes meet in mid bar
            lat = np.arctan(np.sinh((q[:, 1] - rows / 2) * cell))
            n = np.c_[np.cos(lat) * np.cos(a), -np.sin(lat), np.cos(lat) * np.sin(a)]
            up = np.maximum(np.arcsin(np.clip(n[:, 2], -1, 1)), steepest)
            flat = n[:, :2] / np.maximum(np.hypot(n[:, 0], n[:, 1]), 1e-9)[:, None]
            way = np.c_[flat * np.cos(up)[:, None], np.sin(up)]
            return ball_r * n + (-below + (below + above) * q[:, 2:]) * way
        return section.extrude(1).refine_to_length(0.25).warp_batch(wrap)
    wide = plan.offset(0.02, JoinType.Miter)
    cuts = [wrapped(wide, k, -np.pi / 2) ^ wrapped(plan, k, np.radians(wall))
            for k in range(n // 2)]
    return Manifold.batch_boolean(cuts, OpType.Add) - Manifold.sphere(ball_r - cut, SEGMENTS)


def _dome(ball_r, foot, pin_r, pin_deep) -> Manifold:
    """Half the ball on its flat face, with a blind hole for the pin, roofed to a point."""
    a = np.linspace(np.arcsin(foot / ball_r), np.pi / 2, 49)[:-1]
    side = [(ball_r * np.cos(t), ball_r * np.sin(t)) for t in a]
    half = lathe([(0, 0), (ball_r - foot, 0), *side, (0, ball_r)], SEGMENTS)
    hole = (Manifold.cylinder(pin_deep + 1, pin_r, pin_r, 6).translate((0, 0, -1))
            + Manifold.cylinder(pin_r, pin_r, 0, 6).translate((0, 0, pin_deep))
            + Manifold.cylinder(2 * foot, pin_r + 2 * foot, pin_r, 6).translate((0, 0, -foot)))
    return half - hole


def _pin(r, length) -> Manifold:
    c = 0.5                             # mm, its ends' bevel, to find the hole
    tip = Manifold.cylinder(c, r - 0.6, r, 6)
    return (tip + Manifold.cylinder(length - 2 * c, r, r, 6).translate((0, 0, c))
            + tip.mirror((0, 0, 1)).translate((0, 0, length)))


# ------------------------------------------------------------------ the ring

@dataclass(frozen=True)
class Ring:
    hoop: Manifold
    cap: Manifold           # with rays and halo, as it sits when closed


def ring(socket: BayonetSocket, rays: Manifold, halo_r, halo_d) -> Ring:
    h = socket.height
    halo = lathe([(halo_r - halo_d - 1, h + 1), (halo_r, h - halo_d), (halo_r + halo_d + 1, h + 1)],
                 SEGMENTS)
    inside = Manifold.cylinder(2 * h, halo_r + halo_d + 0.2, -1, SEGMENTS)
    return Ring(socket.hoop(), socket.cap() - halo + (rays - inside))


# ------------------------------------------------------------------ flame and moon

def rounded(section: CrossSection, r) -> CrossSection:
    """Sharp points rounded for the fingers."""
    core = section.offset(-r, JoinType.Round, 2, 48)
    return core.offset(r, JoinType.Round, 2, 48).simplify(0.005)


def along(section: CrossSection, step: float = OUTLINE_STEP) -> np.ndarray:
    """Points evenly along the one outline of a section, counterclockwise."""
    p, = section.to_polygons()
    p = np.vstack([p, p[:1]])
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    at = np.linspace(0, s[-1], int(s[-1] / step), endpoint=False)
    return np.c_[np.interp(at, s, p[:, 0]), np.interp(at, s, p[:, 1])]


def to_edge(p: np.ndarray, edge: np.ndarray) -> np.ndarray:
    """Distance of each point p from the closed line through edge."""
    d = np.roll(edge, -1, 0) - edge
    w = p[:, None] - edge
    t = np.clip((w * d).sum(2) / (d * d).sum(1), 0, 1)
    return np.linalg.norm(w - t[..., None] * d, axis=2).min(1)


def _within(p: np.ndarray, edge: np.ndarray) -> np.ndarray:
    """Which of the points p lie inside the closed line through edge."""
    x, y = p[:, :1], p[:, 1:]
    after = np.roll(edge, -1, 0)
    passes = (edge[:, 1] > y) != (after[:, 1] > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        cross = edge[:, 0] + (y - edge[:, 1]) * (after - edge)[:, 0] / (after - edge)[:, 1]
    return (passes & (x < cross)).sum(1) % 2 == 1


def ridged_flame(outline: np.ndarray, edge, slope) -> Manifold:
    """The flame, its faces rising from `edge` at its outline, by `slope`, until they meet.

    They meet where two parts of the outline are equally near: on the Voronoi diagram of points
    along it. Each point's cell, cut into triangles from that point, is its piece of the face."""
    n, vor = len(outline), Voronoi(outline)
    v, inside = vor.vertices, _within(vor.vertices, outline)
    tris = []
    for (p, q), (a, b) in zip(vor.ridge_points, vor.ridge_vertices):
        if (p - q) % n in (1, n - 1):       # neighbours: the line between them comes in from outside
            p, q = (p, q) if (q - p) % n == 1 else (q, p)
            tris.append((p, q, n + (a if a >= 0 and inside[a] else b)))
        elif a >= 0 and b >= 0 and inside[a] and inside[b]:
            (px, py), (ax, ay) = outline[q] - outline[p], v[b] - v[a]
            a, b = (a, b) if px * ay - py * ax > 0 else (b, a)
            tris += [(p, n + a, n + b), (q, n + b, n + a)]
    plan = np.vstack([outline, v])
    used, tris = np.unique(np.array(tris), return_inverse=True)
    tris, plan = tris.reshape(-1, 3), plan[used]    # the outline's points are all used, so still first
    m, i = len(plan), np.arange(n)
    j = (i + 1) % n
    top = np.c_[plan, edge + slope * to_edge(plan, outline)]
    faces = np.vstack([tris, tris[:, ::-1] + m, np.c_[i, i + m, j + m], np.c_[i, j + m, j]])
    solid = Manifold(Mesh(np.vstack([top, np.c_[plan, np.zeros(m)]]).astype(np.float32),
                          faces.astype(np.uint32)))
    if solid.status() != Error.NoError:
        raise ValueError(f"the flame's faces do not close: {solid.status()}")
    return solid


def hang_hole(at, r, bevel, outline: np.ndarray, edge, slope, height) -> Manifold:
    """What to cut from the flame to hang it by, `height` tall at least. Its front bevel follows
    the faces, as deep on the ridge as beside it."""
    over = 0.2

    def on_faces(q):
        return np.c_[q[:, :2], q[:, 2] + edge + slope * to_edge(q[:, :2], outline)]
    front = Manifold.cylinder(bevel + over, r, r + bevel + over, 48).translate((*at, -bevel))
    back = Manifold.cylinder(bevel + 1, r + bevel + 1, r, 48).translate((*at, -1))
    return (Manifold.cylinder(height + 1, r, r, 48).translate((*at, -1)) + back
            + front.refine_to_length(0.2).warp_batch(on_faces))


def moon_section(circles, round_r) -> CrossSection:
    (yo, ro), (yi, ri) = circles
    return rounded(disc(yo, ro) - disc(yi, ri), round_r)


def ridged_moon(circles, round_r, edge, slope) -> Manifold:
    """The crescent, its faces rising evenly from both edges to a ridge: two cones.
    circles: (centre y, radius) of its outer and its inner edge."""
    (yo, ro), (yi, ri) = circles
    far, top = 2 * ro, edge + slope * 2 * ro + 1        # beyond it, and above
    outer = lathe([(0, 0), (ro + 1, 0), (ro + 1, edge - slope), (0, edge + slope * ro)],
                  SEGMENTS).translate((0, yo, 0))
    inner = lathe([(0, edge - slope * ri), (far, edge + slope * (far - ri)), (far, top), (0, top)],
                  SEGMENTS).translate((0, yi, 0))
    return (moon_section(circles, round_r).extrude(top) ^ outer) - inner
