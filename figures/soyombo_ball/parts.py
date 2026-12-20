"""The ball Soyombo's four parts, each a function of explicit numbers: sun, ring, moon, flame.
Lengths in mm. None knows of the connectors that hold them together."""
from dataclasses import dataclass

import numpy as np
from manifold3d import Manifold

from ulzy3d.band import Band, band_ground_over
from ulzy3d.emblem import SEGMENTS
from ulzy3d.joints import BayonetSocket
from ulzy3d.joints.lathe import lathe
from ulzy3d.relief import to_edge


# ------------------------------------------------------------------ the sun

@dataclass(frozen=True)
class Sun:
    dome: Manifold          # two of them, on its flat face
    pin: Manifold           # standing on z = 0


def sun(ball_r, foot, pin_r, pin_l, pin_deep, pin_play, band: Band, band_n, band_cut, band_wall) -> Sun:
    """pin_r: the six-sided hole's, to its corners; pin_deep: its depth, up to its pointed roof;
    pin_play: pin to hole; band_n: repeats round the ball; band_wall: deg from flat."""
    return Sun(_dome(ball_r, foot, pin_r, pin_deep)
               - band_ground_over(ball_r, band, int(band_n), band_cut, band_wall,
                                  segments=SEGMENTS),
               _pin(pin_r - pin_play, pin_l))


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
