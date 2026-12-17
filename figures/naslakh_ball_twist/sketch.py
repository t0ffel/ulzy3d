"""Sketch: a ball of two parts that screw together; from above, the round Buryat ornament.

The INK part is the ornament's black strokes, twisted columns right through the ball; the
GROUND part is its white ground, the rest of the ball. From above the two together draw the
ornament exactly; the columns are pre-warped so the twist does not smear it. From below it is
swirled ("twist"), or, with no twist, exact again ("straight").

The ground must be one piece, but the bands cut it apart, so the ornament is drawn a little
smaller than the ball and a thin white hoop round the rim joins it.

Disposable, the first draft of the naslakh balls; model.py is the figure now. Writes
build/naslakh_ball_twist/sketch_VARIANT.png and .3mf for each of VARIANTS, or those named.
"""
import sys
from pathlib import Path

import numpy as np
from manifold3d import CrossSection, JoinType, Manifold
from PIL import Image

from ulzy3d import plate, render

R = 20.0            # mm, ball radius
ORN = 0.92 * R      # mm, ornament radius; outside it, the cap's rim hoop
TWIST = 90.0        # deg over the ball's whole height
GAP = 0.2           # mm, clearance, each side
STEP = 0.25         # mm, between points on outlines before warping
OUT = Path(__file__).resolve().parents[2] / "build" / "naslakh_ball_twist"

INK = (48, 44, 52)
GROUND = (236, 226, 200)


# ------------------------------------------------------------------ the ornament, radius 1

def rect(x0, y0, x1, y1):
    return CrossSection([[(x0, y0), (x1, y0), (x1, y1), (x0, y1)]])


def stroke(a, b, w):
    a, b = np.array(a, float), np.array(b, float)
    n = np.array([-(b - a)[1], (b - a)[0]])
    n *= w / 2 / np.linalg.norm(n)
    return CrossSection([[tuple(a - n), tuple(b - n), tuple(b + n), tuple(a + n)]])


def disc(r, n=256):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return CrossSection([np.column_stack([r * np.cos(t), r * np.sin(t)]).tolist()])


def ornament(lower_stub=False):
    """Black strokes of the ornament, in a disc of radius 1, as drawn: ring in four arcs, a
    hooked fret in each quarter, three bands across, a stub joining the upper two (and with
    lower_stub, the lower two: then the strokes are one piece)."""
    ring = disc(1.0) - disc(0.84)
    ring -= rect(-0.045, -2, 0.045, 2)              # gaps at top and bottom
    ring -= rect(-2, -0.174, 2, 0.174)              # gaps beside the middle bands
    upper = (rect(0.045, 0.41, 0.16, 1.1)           # vertical, from the ring down
             + rect(0.045, 0.41, 0.55, 0.53)         # bar out to the side
             + stroke((0.52, 0.47), (0.37, 0.65), 0.11))   # its hook, back up and in, clear of the ring
    upper += upper.mirror((1, 0))
    upper += rect(-1.1, 0.174, 1.1, 0.29)            # band
    lower = upper.mirror((0, 1))
    middle = rect(-1.1, -0.058, 1.1, 0.058) + rect(-0.06, 0.0, 0.06, 0.2)  # band and stub
    if lower_stub:
        middle += rect(-0.06, -0.2, 0.06, 0.0)
    return (ring + upper + lower + middle) ^ disc(1.0)


# ------------------------------------------------------------------ warp against the twist

def turn_at(z, twist):
    """deg the extrusion is turned at height z (extruded from -R to R)."""
    return twist * (z + R) / (2 * R)


def densify(poly):
    out = []
    for a, b in zip(poly, np.roll(poly, -1, axis=0)):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / STEP)))
        out.append(a + (b - a) * np.arange(n)[:, None] / n)
    return np.vstack(out)


def unwarp(cs, twist):
    """The section at the bottom of the twisted extrusion whose top surface shows cs from above:
    a point at radius r is seen where the sphere is, at height sqrt(R^2 - r^2), so turn it back
    by the twist there."""
    polys = []
    for p in cs.to_polygons():
        p = densify(np.asarray(p))
        r = np.hypot(p[:, 0], p[:, 1])
        phi = np.arctan2(p[:, 1], p[:, 0]) - np.radians(turn_at(np.sqrt(np.clip(R * R - r * r, 0, None)), twist))
        polys.append(np.column_stack([r * np.cos(phi), r * np.sin(phi)]).tolist())
    return CrossSection(polys)


def columns(cs, twist):
    return unwarp(cs, twist).extrude(2 * R, n_divisions=120, twist_degrees=twist).translate((0, 0, -R))


# ------------------------------------------------------------------ the two parts

VARIANTS = {
    # name: twist deg. A third, a cap over a solid bowl with the ornament on top only, was
    # dropped.
    "twist": TWIST,                 # bottom swirled
    "straight": 0.0,                # sliding straight: ornament top and bottom
}


def parts(variant):
    twist = VARIANTS[variant]
    black = ornament(lower_stub=True).scale((ORN, ORN))
    ball = Manifold.sphere(R, 192)
    hole = columns(black.offset(GAP, join_type=JoinType.Miter), twist)
    return ball ^ columns(black, twist), ball - hole, twist


def picture(model, tilt, colours=(INK, GROUND)):
    return render.picture(model, size=700, tilt=tilt, colours=list(colours))


def sheet(variant):
    black, white, twist = parts(variant)
    for name, m in (("black", black), ("white", white)):
        print(variant, name, "pieces", len(m.decompose()), "volume", round(m.volume()))
    b, w = plate.from_manifold(black), plate.from_manifold(white)

    # the white part lifted along its screw, turned with it
    lift = 2.3 * R
    w_up = plate.from_manifold(white.rotate((0, 0, twist * lift / (2 * R))).translate((0, 0, lift)))
    shots = [picture([b, w], 0), picture([b, w], 180), picture([b, w], 50),
             picture([b, w_up], 65), picture([b], 35), picture([w], 35, (GROUND,))]
    h = max(s.height for s in shots)
    img = Image.new("RGB", (sum(s.width for s in shots), h), render.PAPER)
    x = 0
    for s in shots:
        img.paste(s, (x, (h - s.height) // 2))
        x += s.width
    OUT.mkdir(parents=True, exist_ok=True)
    img.save(OUT / f"sketch_{variant}.png")
    w_flat = plate.from_manifold(white.rotate((180, 0, 0)))
    plate.export_3mf({"black": [b], "white": [w_flat]}, OUT / f"sketch_{variant}.3mf")


def main():
    for variant in sys.argv[1:] or VARIANTS:
        sheet(variant)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
