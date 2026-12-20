"""The ball Soyombo's four parts, each a function of explicit numbers: sun, ring, moon, flame.
Lengths in mm. None knows of the connectors that hold them together."""
from dataclasses import dataclass

import numpy as np
from manifold3d import CrossSection, JoinType, Manifold, OpType

from ulzy3d.emblem import SEGMENTS
from ulzy3d.joints import BayonetSocket
from ulzy3d.joints.lattice import narrow
from ulzy3d.joints.lathe import lathe
from ulzy3d.relief import to_edge

Band = tuple[CrossSection, float]   # ground and height of a band round the sun, for a repeat 1 long, about y = 0
BAND_STEP = 1 / 48                  # of a repeat, the sides it is bent in
BAND_OVER = 1 / 600                 # of a repeat, how much wider the square cut is than the slanting one


# ------------------------------------------------------------------ the sun

@dataclass(frozen=True)
class Sun:
    dome: Manifold          # two of them, on its flat face
    pin: Manifold           # standing on z = 0


def sun(ball_r, foot, pin_r, pin_l, pin_deep, pin_play, band: Band, band_n, band_cut, band_wall) -> Sun:
    """pin_r: the six-sided hole's, to its corners; pin_deep: its depth, up to its pointed roof;
    pin_play: pin to hole; band_n: repeats round the ball; band_wall: deg from flat."""
    return Sun(_dome(ball_r, foot, pin_r, pin_deep)
               - band_ground(ball_r, band, int(band_n), band_cut, band_wall),
               _pin(pin_r - pin_play, pin_l))


def band_thin(ball_r, band: Band, n: int, wall) -> list[str]:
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


def _repeated(ground: CrossSection, first: int, last: int) -> CrossSection:
    return CrossSection.batch_boolean([ground.translate((k, 0)) for k in range(first, last)],
                                      OpType.Add)


def band_ground(ball_r, band: Band, n: int, cut, wall) -> Manifold:
    """What to cut from a dome to leave its half of the band, which runs over the top from edge
    to edge. Laid out flat, Mercator fashion, so that it keeps its right angles.

    Cut square to the ball, walls would overhang low on the dome; cut at a slant, the lips below
    them would be thin as a knife. What both cuts have in common has neither fault."""
    angle = 2 * np.pi / n               # rad round the ball, a repeat
    below, above = cut + 0.5, 0.6       # mm, how far the cut's body goes, past ground and ball
    # the repeats joined while flat, so that no skin is left where the ground runs on from one to
    # the next; and a little past the dome's edges, where the first and the last would end
    ground, height = band
    dome = CrossSection.square((n // 2 + 0.02, 2 * height)).translate((-0.01, -height))
    plan = _repeated(ground, -1, n // 2 + 1) ^ dome

    def wrapped(section, steepest):
        def wrap(q):
            a, lat = q[:, 0] * angle, np.arctan(np.sinh(q[:, 1] * angle))
            n = np.c_[np.cos(lat) * np.cos(a), -np.sin(lat), np.cos(lat) * np.sin(a)]
            up = np.maximum(np.arcsin(np.clip(n[:, 2], -1, 1)), steepest)
            flat = n[:, :2] / np.maximum(np.hypot(n[:, 0], n[:, 1]), 1e-9)[:, None]
            way = np.c_[flat * np.cos(up)[:, None], np.sin(up)]
            return ball_r * n + (-below + (below + above) * q[:, 2:] / BAND_STEP) * way
        return section.extrude(BAND_STEP).refine_to_length(BAND_STEP).warp_batch(wrap)
    wide = plan.offset(BAND_OVER, JoinType.Miter)
    return ((wrapped(wide, -np.pi / 2) ^ wrapped(plan, np.radians(wall)))
            - Manifold.sphere(ball_r - cut, SEGMENTS))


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
