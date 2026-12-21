"""Sketch: the naslakh ball sliding straight, naslakh_ball_straight: this figure's design without
its twist. The sign is exact from above and from below (seen from below it is mirrored, and it is
symmetric).

Once a ball of its own, it now has all the twisted one has: the meander round the white hoop, the
black ring's flat underside and the notch round it, the sweep for the layer steps, the bevels at
the foot. And its black ring ends at 18.81 mm from the middle, not 19.8.

Run by `make sketch FIG=naslakh_ball_twist`. Writes
build/naslakh_ball_straight/naslakh_ball_straight.png and .3mf.
"""
import sys
from dataclasses import replace
from pathlib import Path

from PIL import Image

from ulzy3d import plate, render

REPO = Path(__file__).resolve().parents[2]
sys.path.append(str(REPO))      # run as a script, it finds only its own folder
from figures.naslakh_ball_twist.design import DESIGN  # noqa: E402

BALL = replace(DESIGN.build(DESIGN, {**DESIGN.lock().env, "twist_deg": 0.0}),
               name="naslakh_ball_straight")
OUT = REPO / "build" / BALL.name
COLOURS = [(48, 44, 52), (236, 226, 200)]


def main():
    a = BALL.assembled()
    closed = [plate.from_manifold(m) for m in a.values()]
    opened = [plate.from_manifold(m) for m in BALL.slid(1.3 * BALL.sphere.radius).values()]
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
