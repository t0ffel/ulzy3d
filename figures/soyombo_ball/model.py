"""The ball Soyombo: flat, but its sun is a whole ball that turns any way in a short ring.

Flame, moon and the ring's back are one flat body. The ball stands out on both sides, so it
cannot print in place without supports: it prints as two domes on their flat faces, and the
ring's front is a cap with a bayonet lock (`BayonetSocket`). To put it together, no glue:

  1. press the domes into a ball, on the pin
  2. lay the ball in the body, from the front: there the ring is open to its full width
  3. drop the cap in, its three lugs through the three slots, and turn it clockwise until it
     clicks. The other way opens it.

Should the pin ever slip, the closed ring still holds both domes.

The cap's rim is the sun's rays, long and short, which also give the fingers a grip. A meander
band (ornament #1) runs right round the ball at its widest, in sunk relief: the ground is cut
away and the pattern stands level with the ball, so that it still turns. The domes meet across
the band, in the middle of two of its bars; the six-sided pin lines them up. Flame and moon both
rise from their edges to a ridge. A hole in the flame's middle tongue is to hang it by.
"""
from functools import cached_property

import numpy as np
from manifold3d import CrossSection, Error, JoinType, Manifold, Mesh, OpType
from scipy.spatial import Voronoi

from ulzy3d import emblem, plate
from ulzy3d.emblem import BULB, SEGMENTS, disc, moon_circles
from ulzy3d.joints import BayonetSocket
from ulzy3d.joints.lathe import lathe
from ulzy3d.ornaments import ORNAMENT1

# The sun stuck at the least gap, 0.2 mm, all round it: 0.3 mm lets it roll. To hold it as
# firmly, the ring is 2 mm thicker, rim, lugs and the pocket's floor each 1 mm higher.
SOCKET = BayonetSocket(gap=0.3, height=11.0, rim=8.2, lug_top=5.4, floor=4.0)
BALL_R = SOCKET.ball_r  # mm, the sun
R = SOCKET.outer_r      # mm, ring outside: moon and flame follow from it
FOOT = SOCKET.foot      # mm, edges on the bed drawn back against elephant's foot
TIP_R = 0.6             # mm, points of flame and moon rounded for the fingers

RAYS = 12               # long ones, with as many short ones between
RAY_LONG, RAY_SHORT = 5.0, 2.8      # mm, beyond the ring, over flame and moon
RAY_FOOT, RAY_TIP = 2.1, 0.6        # mm, radii at a ray's two ends
HALO_R, HALO_D = 17.6, 0.5          # mm, V groove round the cap's front, inside the rays

BAND = ORNAMENT1[1:-1]  # its edge bars are the plain ball above and below
BAND_N = 6              # periods round the ball, half of them on each dome: even
BAND_CUT = 0.7          # mm, how deep the ground lies
BAND_WALL = 50.0        # deg from flat at least, walls that face down: no overhang

PIN_R, PIN_L = 3.0, 16.0    # mm, six-sided hole, to its corners; pin length
PIN_DEEP = PIN_L / 2 + 0.3  # mm, hole in either dome, up to its pointed roof
PLAY = 0.06             # mm, pin to hole: printed holes come out small, so a push fit

MOON_OUT, MOON_IN = moon_circles(R)     # (centre y, radius)
EDGE, SLOPE = 3.8, 0.75     # mm, height of moon's and flame's edges; rise per mm in, to the ridge

FLAME_SCALE = R / 112       # mm per flame unit
FLAME_GAP = R / 6           # mm, bulb to ring: as the moon, clear of the rays
FLAME_Y = R + FLAME_GAP + BULB * FLAME_SCALE        # mm, the bulb's centre
FLAME_STEP = 0.2            # mm, between points on the flame's outline
HANG = (3.5, 60)            # flame units, hole for a cord: as high as there is room for good walls
HANG_R, HANG_BEVEL = 1.5, 0.4       # mm; both its edges bevelled, to spare the cord

WEB_H = 3.0             # mm, webs across the gaps: from the bed, lower than the edges they join
WEB_MOON, WEB_FLAME = 8.0, 4.0      # mm, half widths

SPACE = 6.0             # mm, between pieces on the plate


# ------------------------------------------------------------------ the sun

def rays() -> Manifold:
    """Drops round the ring, drawn out to a soft point, a long one at the top."""
    bevel, h = SOCKET.bevel, SOCKET.height - SOCKET.rim - SOCKET.bevel

    def button(r, y):
        return (Manifold.cylinder(h, r, r, 32) + Manifold.cylinder(bevel, r, r - bevel, 32)
                .translate((0, 0, h))).translate((0, y, SOCKET.rim))
    foot = button(RAY_FOOT, R - 0.6)
    drops = [Manifold.batch_hull([foot, button(RAY_TIP, R + out - RAY_TIP)])
             for out in (RAY_LONG, RAY_SHORT)]
    return Manifold.batch_boolean([drops[k % 2].rotate((0, 0, 180 * k / RAYS))
                                   for k in range(2 * RAYS)], OpType.Add)


def ring_cap() -> Manifold:
    """The cap with rays and halo, as it sits when closed."""
    h, d = SOCKET.height, HALO_D
    halo = lathe([(HALO_R - d - 1, h + 1), (HALO_R, h - d), (HALO_R + d + 1, h + 1)], SEGMENTS)
    inside = Manifold.cylinder(2 * h, HALO_R + 0.7, -1, SEGMENTS)
    return SOCKET.cap() - halo + (rays() - inside)


def band_ground() -> Manifold:
    """What to cut from a dome to leave its half of the meander, which runs over the top from
    edge to edge. Laid out in square cells, Mercator fashion, so that it keeps its right angles.

    Cut square to the ball, walls would overhang low on the dome; cut at a slant, the lips below
    them would be thin as a knife. What both cuts have in common has neither fault."""
    cols, rows = len(BAND[0]), len(BAND)
    cell = 2 * np.pi / (BAND_N * cols)
    cells = [CrossSection.square((1, 1)).translate((c, rows - 1 - r))
             for r, row in enumerate(BAND) for c, ch in enumerate(row) if ch == "."]
    plan = CrossSection.batch_boolean(cells, OpType.Add)

    def wrapped(section, k, steepest):
        def wrap(q):
            a = (q[:, 0] - 0.5 + k * cols) * cell       # the domes meet in mid bar
            lat = np.arctan(np.sinh((q[:, 1] - rows / 2) * cell))
            n = np.c_[np.cos(lat) * np.cos(a), -np.sin(lat), np.cos(lat) * np.sin(a)]
            up = np.maximum(np.arcsin(np.clip(n[:, 2], -1, 1)), steepest)
            flat = n[:, :2] / np.maximum(np.hypot(n[:, 0], n[:, 1]), 1e-9)[:, None]
            way = np.c_[flat * np.cos(up)[:, None], np.sin(up)]
            return BALL_R * n + (-1.2 + 1.8 * q[:, 2:]) * way
        return section.extrude(1).refine_to_length(0.25).warp_batch(wrap)
    wide = plan.offset(0.02, JoinType.Miter)
    cuts = [wrapped(wide, k, -np.pi / 2) ^ wrapped(plan, k, np.radians(BAND_WALL))
            for k in range(BAND_N // 2)]
    return Manifold.batch_boolean(cuts, OpType.Add) - Manifold.sphere(BALL_R - BAND_CUT, SEGMENTS)


def dome() -> Manifold:
    """Half the ball on its flat face, with a blind hole for the pin, roofed to a point."""
    a = np.linspace(np.arcsin(FOOT / BALL_R), np.pi / 2, 49)[:-1]
    side = [(BALL_R * np.cos(t), BALL_R * np.sin(t)) for t in a]
    half = lathe([(0, 0), (BALL_R - FOOT, 0), *side, (0, BALL_R)], SEGMENTS)
    hole = (Manifold.cylinder(PIN_DEEP + 1, PIN_R, PIN_R, 6).translate((0, 0, -1))
            + Manifold.cylinder(PIN_R, PIN_R, 0, 6).translate((0, 0, PIN_DEEP))
            + Manifold.cylinder(2 * FOOT, PIN_R + 2 * FOOT, PIN_R, 6).translate((0, 0, -FOOT)))
    return half - hole - band_ground()


def pin() -> Manifold:
    """Standing on z = 0."""
    r, c = PIN_R - PLAY, 0.5
    tip = Manifold.cylinder(c, r - 0.6, r, 6)
    return (tip + Manifold.cylinder(PIN_L - 2 * c, r, r, 6).translate((0, 0, c))
            + tip.mirror((0, 0, 1)).translate((0, 0, PIN_L)))


# ------------------------------------------------------------------ flame and moon

def rounded(section: CrossSection) -> CrossSection:
    """Sharp points rounded for the fingers."""
    core = section.offset(-TIP_R, JoinType.Round, 2, 48)
    return core.offset(TIP_R, JoinType.Round, 2, 48).simplify(0.005)


def flame_section() -> CrossSection:
    return rounded(emblem.flame_section(FLAME_SCALE, FLAME_Y))


def flame_outline() -> np.ndarray:
    """Points evenly along the flame's edge, counterclockwise."""
    p, = flame_section().to_polygons()
    p = np.vstack([p, p[:1]])
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    at = np.linspace(0, s[-1], int(s[-1] / FLAME_STEP), endpoint=False)
    return np.c_[np.interp(at, s, p[:, 0]), np.interp(at, s, p[:, 1])]


def to_edge(p: np.ndarray, edge: np.ndarray) -> np.ndarray:
    """Distance of each point p from the closed line through edge."""
    d = np.roll(edge, -1, 0) - edge
    w = p[:, None] - edge
    t = np.clip((w * d).sum(2) / (d * d).sum(1), 0, 1)
    return np.linalg.norm(w - t[..., None] * d, axis=2).min(1)


def within(p: np.ndarray, edge: np.ndarray) -> np.ndarray:
    """Which of the points p lie inside the closed line through edge."""
    x, y = p[:, :1], p[:, 1:]
    after = np.roll(edge, -1, 0)
    passes = (edge[:, 1] > y) != (after[:, 1] > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        cross = edge[:, 0] + (y - edge[:, 1]) * (after - edge)[:, 0] / (after - edge)[:, 1]
    return (passes & (x < cross)).sum(1) % 2 == 1


def ridged_flame() -> Manifold:
    """The flame, its faces rising from the edge at the moon's slope until they meet.

    They meet where two parts of the edge are equally near: on the Voronoi diagram of points
    along the edge. Each point's cell, cut into triangles from that point, is its piece of the
    face."""
    edge = flame_outline()
    n, vor = len(edge), Voronoi(edge)
    v, inside = vor.vertices, within(vor.vertices, edge)
    tris = []
    for (p, q), (a, b) in zip(vor.ridge_points, vor.ridge_vertices):
        if (p - q) % n in (1, n - 1):       # neighbours: the line between them comes in from outside
            p, q = (p, q) if (q - p) % n == 1 else (q, p)
            tris.append((p, q, n + (a if a >= 0 and inside[a] else b)))
        elif a >= 0 and b >= 0 and inside[a] and inside[b]:
            (px, py), (ax, ay) = edge[q] - edge[p], v[b] - v[a]
            a, b = (a, b) if px * ay - py * ax > 0 else (b, a)
            tris += [(p, n + a, n + b), (q, n + b, n + a)]
    plan = np.vstack([edge, v])
    used, tris = np.unique(np.array(tris), return_inverse=True)
    tris, plan = tris.reshape(-1, 3), plan[used]     # the edge's points are all used, so still first
    m, i = len(plan), np.arange(n)
    j = (i + 1) % n
    top = np.c_[plan, EDGE + SLOPE * to_edge(plan, edge)]
    faces = np.vstack([tris, tris[:, ::-1] + m, np.c_[i, i + m, j + m], np.c_[i, j + m, j]])
    solid = Manifold(Mesh(np.vstack([top, np.c_[plan, np.zeros(m)]]).astype(np.float32),
                          faces.astype(np.uint32)))
    if solid.status() != Error.NoError:
        raise ValueError(f"the flame's faces do not close: {solid.status()}")
    return solid


def hang_place() -> np.ndarray:
    """Centre of the hole to hang it by."""
    return np.array(HANG) * FLAME_SCALE + (0, FLAME_Y)


def hang_hole() -> Manifold:
    """Its front bevel follows the faces, as deep on the ridge as beside it."""
    at, r, c, over, edge = hang_place(), HANG_R, HANG_BEVEL, 0.2, flame_outline()

    def on_faces(q):
        return np.c_[q[:, :2], q[:, 2] + EDGE + SLOPE * to_edge(q[:, :2], edge)]
    front = Manifold.cylinder(c + over, r, r + c + over, 48).translate((*at, -c))
    back = Manifold.cylinder(c + 1, r + c + 1, r, 48).translate((*at, -1))
    return (Manifold.cylinder(2 * SOCKET.height, r, r, 48).translate((*at, -1)) + back
            + front.refine_to_length(0.2).warp_batch(on_faces))


def ridged_moon() -> Manifold:
    """The crescent, its faces rising evenly from both edges to a ridge: two cones."""
    (yo, ro), (yi, ri) = MOON_OUT, MOON_IN
    plan = rounded(disc(yo, ro) - disc(yi, ri))
    far = 2 * ro
    outer = lathe([(0, 0), (ro + 1, 0), (ro + 1, EDGE - SLOPE), (0, EDGE + SLOPE * ro)],
                  SEGMENTS).translate((0, yo, 0))
    inner = lathe([(0, EDGE - SLOPE * ri), (far, EDGE + SLOPE * (far - ri)), (far, 99), (0, 99)],
                  SEGMENTS).translate((0, yi, 0))
    return (plan.extrude(50) ^ outer) - inner


def webs() -> Manifold:
    """Low bridges from the ring to the moon and the flame."""
    moon = CrossSection.square((2 * WEB_MOON, 40)).translate((-WEB_MOON, -40))
    flame = CrossSection.square((2 * WEB_FLAME, R + FLAME_GAP + 4)).translate((-WEB_FLAME, 0))
    return ((moon ^ disc(MOON_IN[0] - 1.5, MOON_IN[1])) + flame - disc(0, R - 0.5)).extrude(WEB_H)


# ------------------------------------------------------------------ the piece

class BallSoyombo:
    """Body, ring cap, two halves of the sun and their pin: printed apart, put together by hand."""
    name = "soyombo_ball"
    loose = True
    socket = SOCKET

    @cached_property
    def _built(self) -> dict[str, Manifold]:
        """Body and cap where they belong when closed, dome and pin as their functions make them."""
        body = SOCKET.hoop() + (ridged_flame() - hang_hole()) + ridged_moon() + webs()
        return {"body": body, "cap": ring_cap(), "dome": dome(), "pin": pin()}

    def ball(self) -> Manifold:
        """The sun put together, about the origin, without its pin."""
        half = self._built["dome"]
        return half + half.rotate((0, 180, 0))

    def assembled(self) -> dict[str, Manifold]:
        """The closed figure, by part name."""
        b, mid = self._built, SOCKET.height / 2
        return {"body": b["body"], "cap": b["cap"],
                "sun1": b["dome"].translate((0, 0, mid)),
                "sun2": b["dome"].rotate((0, 180, 0)).translate((0, 0, mid)),
                "pin": b["pin"].translate((0, 0, mid - PIN_L / 2))}

    @cached_property
    def _solids(self) -> dict[str, Manifold]:
        """On the bed, close together. The cap lies on its front. The pin lies down, its layers
        along it: standing it would snap between two of them."""
        body, cap, half, peg = self._built.values()
        _, _, _, right, top, _ = body.bounding_box()
        left, cap_r = right + SPACE, cap.bounding_box()[3]
        low = top - 2 * cap_r - SPACE - BALL_R
        cap_down = cap.rotate((180, 0, 0)).translate((0, 0, SOCKET.height))
        peg_flat = peg.rotate((90, 0, 0)).translate((0, PIN_L / 2, (PIN_R - PLAY) * np.sqrt(0.75)))
        return {"body": body,
                "cap": cap_down.translate((left + cap_r, top - cap_r, 0)),
                "sun1": half.translate((left + BALL_R, low, 0)),
                "sun2": half.translate((left + 3 * BALL_R + SPACE, low, 0)),
                "pin": peg_flat.translate((left + 2 * cap_r + SPACE + PIN_R, top - cap_r, 0))}

    def solids(self) -> dict[str, Manifold]:
        """The parts by name, as printed."""
        return dict(self._solids)

    def part_names(self) -> list[str]:
        return ["body", "cap", "sun1", "sun2", "pin"]

    def parts(self) -> list[tuple[np.ndarray, np.ndarray]]:
        return [plate.from_manifold(m) for m in self._solids.values()]

    def assembled_parts(self) -> list[tuple[np.ndarray, np.ndarray]]:
        return [plate.from_manifold(m) for m in self.assembled().values()]

    def joints(self):
        def resolve():
            return (self.ball(), self._built["body"], self._built["cap"]), {}
        return [self.socket.bind(name=f"{self.name}/socket", resolve=resolve)]

    def summary(self) -> str:
        return (f"{self.name}: flat, its sun a loose {2 * BALL_R:.1f} mm ball, moon "
                f"{2 * MOON_OUT[1]:.1f} mm across, ring {SOCKET.height:.1f} mm thick, "
                f"{len(self.part_names())} parts to put together")


PIECE = BallSoyombo()
