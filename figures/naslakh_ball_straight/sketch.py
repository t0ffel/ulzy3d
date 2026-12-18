"""Sketch: the naslakh ball sliding straight, no twist. The sign is exact from above and from
below (seen from below it is mirrored, and it is symmetric). Kept as a sketch beside
naslakh_ball_twist; a model would be the same ScrewBall with twist=0.

Writes build/naslakh_ball_straight/naslakh_ball_straight.png and .3mf.
"""
from pathlib import Path

from PIL import Image

from ulzy3d import plate, render
from ulzy3d.naslakh import RINGS, naslakh
from ulzy3d.screwball import ScrewBall

BALL = ScrewBall("naslakh_ball_straight", naslakh(joined=True), radius=22.5, twist=0.0,
                 inset=0.88, wall=1.6, rings=RINGS, foot_r=11.0, tie=0.4)
OUT = Path(__file__).resolve().parents[2] / "build" / BALL.name
COLOURS = [(48, 44, 52), (236, 226, 200)]


def main():
    a = BALL.assembled()
    closed = [plate.from_manifold(m) for m in a.values()]
    opened = [plate.from_manifold(m) for m in BALL.slid(1.3 * BALL.radius).values()]
    shots = [render.picture(closed, size=600, tilt=t, colours=COLOURS) for t in (0, 180, 50)]
    shots.append(render.picture(opened, size=600, tilt=65, colours=COLOURS))
    sheet = Image.new("RGB", (sum(s.width for s in shots), max(s.height for s in shots)), render.PAPER)
    x = 0
    for s in shots:
        sheet.paste(s, (x, (sheet.height - s.height) // 2))
        x += s.width
    OUT.mkdir(parents=True, exist_ok=True)
    sheet.save(OUT / f"{BALL.name}.png")
    plate.export_3mf({BALL.name: BALL.parts()}, OUT / f"{BALL.name}.3mf",
                     loose={BALL.name: BALL.part_names()})
    print("wrote", OUT)


if __name__ == "__main__":
    main()
