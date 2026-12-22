"""Sketch: a gyroscope ball. A ball levelled top and bottom, soyombo_ball's meander round its
equator, and in it rings that tumble any way round an open middle, each on two pins square to the
last one's. Prints flat and in place, in one go.

The rings are the engine's GimbalRings; only the hoop's outside is new. All shells stand on the
bed, so all are as tall as the innermost, the steepest at its foot, allows: the height is worked
out from that.

Run by `make sketch FIG=gyro_ball_meander`. Writes build/gyro_ball_meander/sketch.png and .3mf.
"""
import math
from dataclasses import replace
from itertools import combinations
from pathlib import Path

from manifold3d import Manifold
from PIL import Image

from ulzy3d import plate, printcheck, render
from ulzy3d.band import band_ground, band_thin
from ulzy3d.joints.gimbal import GimbalRings
from ulzy3d.limits import DEFAULT_LIMITS as LIMITS
from ulzy3d.ornaments import MEANDER

NAME = "gyro_ball_meander"
OUT = Path(__file__).resolve().parents[2] / "build" / NAME

# picked
BALL_R = 25.0
RINGS = 3               # that turn, in the hoop. Each one more makes the ball about 4.5 mm flatter
GRIP = 0.6              # how far a pin still reaches into its socket, its ring pushed off it
CUT = 0.7               # the meander's ground, below the ball: as on soyombo_ball
WALL_DEG = 50.0         # its walls, from flat: as on soyombo_ball
REPEATS = 6             # of the meander, as on soyombo_ball: 4 fit too, but then hardly two are seen at once
SEGMENTS = 192

# worked out
BAND = MEANDER.ground()


def gimbal() -> GimbalRings:
    """The hoop's sockets lie behind the meander's ground, so it is `CUT` smaller than the ball.
    Pins as short as `GRIP` lets them be, and behind their sockets the least wall that prints."""
    g = GimbalRings(outer_r=BALL_R - CUT, n_rings=RINGS, segments=SEGMENTS)
    pin = GRIP + g.gap + g.play
    g = replace(g, pin=pin, wall=pin + g.play - g.gap + LIMITS.min_xy_wall)
    return replace(g, height=2 * g.balls[-1] * math.sin(math.radians(LIMITS.max_slope_deg)))


G = gimbal()
MID = G.height / 2
BAND_HALF = BALL_R * math.tanh(BAND[1] / 2 * 2 * math.pi / REPEATS)     # how far it reaches over the equator


def ground() -> Manifold:
    """What is cut from the ball, about the origin."""
    return band_ground(BALL_R, BAND, REPEATS, CUT, WALL_DEG, segments=SEGMENTS)


def mechanism() -> dict[str, Manifold]:
    """Hoop and rings, standing on z = 0."""
    hoop, rings = G.build()
    # hollowed to the others' wall; the straight bore stays at its ends, where a ball would overhang
    rings[-1] -= Manifold.sphere(G.balls[-1] - G.wall, SEGMENTS).translate((0, 0, MID))
    inner = Manifold.cylinder(G.height, G.outer_r - 0.01, G.outer_r - 0.01, SEGMENTS)
    outer = Manifold.cylinder(G.height, BALL_R + 1, BALL_R + 1, SEGMENTS)
    ball = G._slice(BALL_R, G.foot)
    hoop = (hoop + (outer - inner)) ^ (ball - ground()).translate((0, 0, MID))
    return dict(zip(G.part_names(), [hoop, *rings], strict=True))


def hits(a, b) -> bool:
    return (a ^ b).volume() > 1e-3


def report(parts):
    print(f"ball {2 * BALL_R:.0f} mm, {G.height:.1f} tall, walls {G.wall:.2f}, open middle {2 * G.bore_r:.1f}; "
          f"meander {REPEATS} repeats, {2 * BAND_HALF:.1f} tall, "
          f"{MID - BAND_HALF:.1f} plain over and under")
    print("joint:", G.check_invariants() or "ok")
    print("meander lines:", band_thin(BALL_R, BAND, REPEATS, LIMITS.min_xy_wall) or "ok")
    print("turns all round, pins hold, gaps:", G.check_mechanics(parts) or "ok")
    print("overlaps:", [p for p in combinations(parts, 2) if hits(parts[p[0]], parts[p[1]])] or "none")
    print("pieces per part:", {n: len(m.decompose()) for n, m in parts.items()})
    for n, m in parts.items():
        p = plate.from_manifold(m)
        bad = printcheck.problems(printcheck.mesh_overhangs(p) + printcheck.floating(p))
        print(f"{n}: {'prints without supports' if not bad else bad}")


GOLD, SILVER, FIRE, DARK = (226, 170, 60), (176, 190, 208), (232, 92, 40), (96, 50, 24)


def main():
    parts = mechanism()
    report(parts)
    hoop, *rings = parts.values()
    colours = [GOLD, *[SILVER, (120, 140, 170)][:RINGS - 1], FIRE, DARK]
    # in the picture only: the meander's ground darkened, to tell it from the lines
    tint = (ground() ^ Manifold.sphere(BALL_R - CUT + 0.05, SEGMENTS)).translate((0, 0, MID))
    tumbled = [hoop, *G.tumbled(rings, [35, 50, 30][:RINGS]), tint]
    # the near half off, through the first ring's pins
    half = Manifold.cube((200, 100, 100)).translate((-100, 0, -1))
    cut = [(m.rotate((0, 0, 90))) ^ half for m in parts.values()]
    shots = [render.picture([plate.from_manifold(m) for m in s], size=800, tilt=t, colours=colours)
             for s, t in (([*parts.values(), tint], 75), (tumbled, 50), (cut, 90))]
    sheet = Image.new("RGB", (sum(s.width for s in shots), max(s.height for s in shots)), render.PAPER)
    x = 0
    for s in shots:
        sheet.paste(s, (x, (sheet.height - s.height) // 2))
        x += s.width
    OUT.mkdir(parents=True, exist_ok=True)
    sheet.save(OUT / "sketch.png")
    plate.export_3mf({NAME: [plate.from_manifold(m) for m in parts.values()]}, OUT / "sketch.3mf")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
