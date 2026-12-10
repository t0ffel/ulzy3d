"""Sketch of a flat Soyombo whose sun is a whole ball, turning any way in a short ring.

Flame, moon and ring are one flat body. The ring is hollowed to the ball's own curve, so it is
narrower at both rims than the ball: the ball turns but cannot leave.

The ball stands out on both sides, so it cannot print in place without supports. It prints as
two domes on their flat faces. Neither ball nor dome passes the ring's rims, so the ring is
split at the ball's equator, its front half a cap. To put it together:
  1. glue the domes into a ball, on the pin
  2. lay the ball in the body, from the front: there the ring is open to its full width
  3. glue the cap on, its collar inside the body's rim. No glue near the ball.

    make sketch FIG=soyombo_ball      # build/soyombo_ball/sketch.3mf + .png
"""
from pathlib import Path

import numpy as np
from manifold3d import CrossSection, JoinType, Manifold
from PIL import Image, ImageDraw

from ulzy3d import plate
from ulzy3d.fidget import spline
from ulzy3d.printcheck import floating, mesh_overhangs, problems

SEG = 160
BALL_R = 15.0           # mm, the sun
GAP = 0.2               # mm, ball to ring
RING_H = 9.0            # mm, the short cylinder round it
WALL = 3.2              # mm, ring where it is thinnest, round the ball's equator
OUT_R = BALL_R + GAP + WALL
FLAT = 6.0              # mm, flame and moon
BEVEL = 0.6
COLLAR_R = BALL_R + GAP + 1.6   # mm, the cap's collar sits inside the body's rim
FIT = 0.1               # mm, round and under the collar: the cap seats on the rim
FOOT = 0.3              # mm, edges on the bed drawn back against elephant's foot

PIN_R, PIN_L = 3.0, 16.0    # mm, hole radius and pin length
PRESS = 0.05            # mm, the six-sided pin's corners bite this much into the round hole

# Moon as on the flag of Buryatia, in ring radii: two equal circles half a radius apart,
# a clear gap under the sun, horns ending level with the sun's centre.
MOON_OUT = (-OUT_R / 3, OUT_R * 4 / 3)      # centre y, radius
MOON_IN = (OUT_R / 6, OUT_R * 4 / 3)

# Flame as in the state emblem: a round bulb, drop-shaped notches, wavy tongues, the middle one
# an S. Units: bulb radius 62, bulb centre at the origin.
BULB = 62.0
SIDE_OUT = [(-62, 0), (-59, 18), (-47, 37), (-49, 54), (-39, 74)]   # bulb -> side tip
NOTCH = [(-39, 74), (-37, 58), (-28, 38), (-35, 19), (-36, 8), (-25, -1), (-14, 8), (-14, 20),
         (-21, 45), (-10, 84), (-12, 113), (-2, 135)]                # side tip -> middle tip
NOTCH_R = [(-2, 135), (-1, 119), (12, 97), (24, 53), (14, 20), (14, 8), (25, -1), (36, 8),
           (35, 19), (28, 38), (37, 58), (39, 74)]
FLAME_SCALE = OUT_R / 112   # mm per unit
FLAME_GAP = 1.5         # mm, bulb to ring

WEB_H = 3.0             # mm, webs across the gaps: half the height, from the bed
WEB_MOON, WEB_FLAME = 8.0, 4.0      # mm, half widths


def revolve(pts):
    s = CrossSection([pts])
    return Manifold.revolve(s if s.area() > 0 else CrossSection([pts[::-1]]), SEG)


def ring():
    """Short cylinder, hollowed by a sphere GAP bigger than the ball."""
    z = np.unique([FOOT, RING_H - FOOT, *np.linspace(0, RING_H, 25)])
    r = np.sqrt((BALL_R + GAP) ** 2 - (z - RING_H / 2) ** 2) 
    r += np.clip(FOOT - np.minimum(z, RING_H - z), 0, None)
    return revolve([(OUT_R - FOOT, 0), (OUT_R, FOOT), (OUT_R, RING_H - BEVEL),
                    (OUT_R - BEVEL, RING_H), *zip(r[::-1], z[::-1])])


def split(hoop):
    """The ring's back half, open to the ball's full width, and the cap that closes it."""
    def front(fit):
        return (Manifold.cylinder(RING_H, 2 * OUT_R).translate((0, 0, FLAT))
                + Manifold.cylinder(RING_H, COLLAR_R - fit, COLLAR_R - fit, SEG)
                .translate((0, 0, RING_H / 2 + fit)))
    return hoop - front(0), hoop ^ front(FIT)


def dome():
    """Half the ball on its flat face, with a blind hole for the pin, roofed by a cone."""
    a = np.linspace(np.arcsin(FOOT / BALL_R), np.pi / 2, 49)[:-1]
    side = [(BALL_R * np.cos(t), BALL_R * np.sin(t)) for t in a]
    deep = PIN_L / 2 + 0.3
    return revolve([(PIN_R + FOOT, 0), (BALL_R - FOOT, 0), *side, (0, BALL_R),
                    (0, deep + PIN_R), (PIN_R, deep), (PIN_R, FOOT)])


def pin():
    r, c = PIN_R + PRESS, 0.6
    tip = Manifold.cylinder(c, r - c, r, 6)
    return (tip + Manifold.cylinder(PIN_L - 2 * c, r, r, 6).translate((0, 0, c))
            + tip.mirror((0, 0, 1)).translate((0, 0, PIN_L)))


def disc(y, r):
    return CrossSection.circle(r, SEG).translate((0, y))


def flame_section():
    """Splines between the sharp points, the bulb an arc."""
    def mirrored(pts):
        return [(-x, y) for x, y in pts[::-1]]
    t = np.radians(np.linspace(0, -180, 49))
    runs = [spline(q, 16)[:-1] for q in (SIDE_OUT, NOTCH, NOTCH_R, mirrored(SIDE_OUT))]
    p = np.vstack([*runs, np.c_[np.cos(t), np.sin(t)][:-1] * BULB])[::-1]
    return CrossSection([p * FLAME_SCALE + (0, OUT_R + FLAME_GAP + BULB * FLAME_SCALE)])


def webs():
    """Low bridges from the ring to the moon and the flame."""
    hole = disc(0, OUT_R - 0.5)
    moon = CrossSection.square((2 * WEB_MOON, 40)).translate((-WEB_MOON, -40))
    flame = CrossSection.square((2 * WEB_FLAME, OUT_R + FLAME_GAP + 4)).translate((-WEB_FLAME, 0))
    return ((moon ^ disc(MOON_IN[0] - 1.5, MOON_IN[1])) + flame - hole).extrude(WEB_H)


def moon_section():
    return disc(*MOON_OUT) - disc(*MOON_IN)


def slab(section):
    """Extruded, top edge bevelled, sharp points rounded for the fingers."""
    core = section.offset(-BEVEL, JoinType.Round, 2, 48).simplify(0.02)
    cone = Manifold.cylinder(BEVEL, BEVEL, 0.02, 24)
    return core.extrude(FLAT - BEVEL).minkowski_sum(cone)


def render(parts, size=900, tilt=0.0, turn=0.0, scale=None, centre=(0, 11, 4)):
    """Orthographic z-buffer picture of [(manifold, rgb)]. tilt: deg back from straight down."""
    ss, a, b = 2, np.radians(turn), np.radians(tilt)
    n = size * ss
    rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, np.cos(b), np.sin(b)], [0, -np.sin(b), np.cos(b)]])
    m, k = rx @ rz, (scale or size / 92) * ss
    light = np.array([-0.45, 0.5, 0.74]) / np.linalg.norm([-0.45, 0.5, 0.74])
    img, depth = np.full((n, n, 3), (246, 243, 236), float), np.full((n, n), -1e9)
    for man, rgb in parts:
        v, t = plate.from_manifold(man)
        for tri in ((v - centre) @ m.T)[t]:
            nrm = np.cross(tri[1] - tri[0], tri[2] - tri[0])
            if nrm[2] <= 1e-9:
                continue
            nrm /= np.linalg.norm(nrm)
            px, py = tri[:, 0] * k + n / 2, n / 2 - tri[:, 1] * k
            x0, x1 = max(int(px.min()), 0), min(int(px.max()) + 2, n)
            y0, y1 = max(int(py.min()), 0), min(int(py.max()) + 2, n)
            if x0 >= x1 or y0 >= y1:
                continue
            gx, gy = np.meshgrid(np.arange(x0, x1) + .5, np.arange(y0, y1) + .5)
            d = (py[1] - py[2]) * (px[0] - px[2]) + (px[2] - px[1]) * (py[0] - py[2])
            if abs(d) < 1e-9:
                continue
            u = ((py[1] - py[2]) * (gx - px[2]) + (px[2] - px[1]) * (gy - py[2])) / d
            w = ((py[2] - py[0]) * (gx - px[2]) + (px[0] - px[2]) * (gy - py[2])) / d
            z = u * tri[0, 2] + w * tri[1, 2] + (1 - u - w) * tri[2, 2]
            hit = (u >= -1e-6) & (w >= -1e-6) & (u + w <= 1 + 1e-6) & (z > depth[y0:y1, x0:x1])
            depth[y0:y1, x0:x1][hit] = z[hit]
            img[y0:y1, x0:x1][hit] = np.array(rgb) * (0.35 + 0.7 * max(0, nrm @ light))
    im = Image.fromarray(img.clip(0, 255).astype(np.uint8))
    return im.resize((size, size), Image.LANCZOS)


def main():
    out = Path(__file__).parents[2] / "build" / "soyombo_ball"
    out.mkdir(parents=True, exist_ok=True)
    (hoop, cap), web = split(ring()), webs()
    flame, moon = slab(flame_section()), slab(moon_section())
    body, half, peg = hoop + flame + moon + web, dome(), pin()
    cap_down = cap.rotate((180, 0, 0)).translate((0, 0, RING_H))    # prints on its front

    # as printed: each stands on the bed, no supports
    for name, p in {"body": body, "cap": cap_down, "dome": half, "pin": peg}.items():
        mesh = plate.from_manifold(p)
        plate.check_closed(mesh)
        bad = problems(mesh_overhangs(mesh) + floating(mesh))
        print(f"{name}: {len(p.decompose())} solid, size {np.ptp(mesh[0], axis=0).round(1)} mm, "
              f"problems: {bad}")

    # goes together: ball, then cap, come down from the front and touch nothing on the way
    ball = half + half.mirror((0, 0, 1))
    seated = ball.translate((0, 0, RING_H / 2))
    for name, p, rest in (("ball", seated, body), ("cap", cap, body + seated)):
        hit = max((p.translate((0, 0, d)) ^ rest).volume() for d in np.arange(0, 30, 0.25))
        print(f"{name} goes in:", "yes" if hit < 1e-3 else f"NO, {hit:.2f} mm3 in the way")

    # put together: clear of the ring however it is turned, and held both ways
    centre = (0, 0, RING_H / 2)
    whole = body + cap
    gaps = [whole.min_gap(ball.rotate((x, 0, z)).translate(centre), 2)
            for x in range(0, 181, 30) for z in (0, 45, 90)]
    print(f"ball to body, any way up: {min(gaps):.2f} mm at least")
    for way in (1, -1):
        hit = next((d for d in np.arange(0, 6, 0.05) if
                    (whole ^ ball.translate((0, 0, RING_H / 2 + way * d))).volume() > 1e-3), None)
        print(f"push {'up' if way > 0 else 'down'}:",
              "NOT HELD" if hit is None else f"stops after {hit:.2f} mm")
    rim = np.sqrt((BALL_R + GAP) ** 2 - (RING_H / 2) ** 2)
    print(f"ring mouth {2 * rim:.2f} mm, ball {2 * BALL_R:.2f} mm")

    plate.export_3mf({n: [plate.from_manifold(p)] for n, p in
                      {"soyombo_ball": body, "ring cap": cap_down, "sun half 1": half, "sun half 2": half,
                       "sun pin": peg}.items()}, out / "sketch.3mf")

    # picture: front, tilted with the ball turned, cut open, pulled apart
    fire, silver, gold, dark = (232, 92, 40), (176, 190, 208), (200, 140, 50), (120, 88, 52)
    red = (190, 70, 60)     # the cap
    sun, sun2 = (255, 212, 80), (244, 186, 50)      # the two halves, to see the ball turn

    def placed(*turn):
        return [(p.rotate(turn).translate(centre), c) for p, c in
                ((half, sun), (half.mirror((0, 0, 1)), sun2))]
    base = [(flame, fire), (moon, silver), (hoop, gold), (web, dark)]
    flat = [*base, (cap, red)]
    inside = (peg.translate((0, 0, RING_H / 2 - PIN_L / 2)), dark)
    back = Manifold.cube((200, 100, 80)).translate((-100, 0, -40))
    cut = [(p ^ back, c) for p, c in [*flat, *placed(0, 0, 0), inside]]
    cut = [(p, c) for p, c in cut if not p.is_empty()]
    apart = [*base, *((p.translate((0, 0, d)), c) for (p, c), d in
                      (((half.mirror((0, 0, 1)), sun2), 32), ((peg, dark), 30), ((half, sun), 50),
                       ((cap, red), 72)))]
    views = [("front", render(flat + placed(0, 0, 0))),
             ("ball turned in the ring", render(flat + placed(55, 25, 0), tilt=58, turn=30)),
             ("cut through the sun", render(cut, tilt=80, scale=19, centre=(0, 0, 4.5))),
             ("goes together, from the front", render(apart, tilt=70, scale=8, centre=(0, 5, 38)))]
    sheet = Image.new("RGB", (1800, 1920), (246, 243, 236))
    draw = ImageDraw.Draw(sheet)
    for i, (label, im) in enumerate(views):
        x, y = 900 * (i % 2), 960 * (i // 2)
        sheet.paste(im, (x, y + 60))
        draw.text((x + 450, y + 34), label, (60, 50, 40), anchor="mm", font_size=30)
    sheet.save(out / "sketch.png")


if __name__ == "__main__":
    main()
