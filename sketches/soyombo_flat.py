"""Sketch of a flat Soyombo spinner. Became src/ulzy3d/soyombo_flat.py; kept as it was.

A print-in-place roller bearing lies flat on the bed. The hole through it is the sun, the
rollers round it are the rays. Flame and moon are one body with the outer race and spin
round the sun; the inner race is what you hold.

Moon after the flag of Buryatia, flame after the Mongolian state emblem. There the three
float apart: here low webs, sunk below the front, hold flame and moon across the gaps.

    make sketch SKETCH=soyombo_flat      # build/sketches/soyombo_flat.3mf + .png
"""
from pathlib import Path

import numpy as np
from manifold3d import CrossSection, JoinType, Manifold
from PIL import Image, ImageDraw

from ulzy3d import plate
from ulzy3d.fidget import spline
from ulzy3d.printcheck import floating, mesh_overhangs, problems

SEG = 160
H = 8.0                 # mm, bearing height
FLAT = 6.0              # mm, flame and moon: 2 mm lower than the bearing
WALL = 2.25             # mm, thinnest wall of either race
N, GAP = 18, 0.3        # rollers, clearance roller to race
R_END, R_MID = 1.8, 2.9     # mm, roller radius at its ends / its middle (the fat middle sits
END, FLANK = 1.0, 1.2       #   in both races' grooves and locks all together); heights
BETWEEN = 0.4           # mm, between neighbouring rollers
PITCH = (2 * R_MID + BETWEEN) / (2 * np.sin(np.pi / N))
SUN_R = PITCH - R_MID - GAP - WALL      # mm, the hole: a thumb fits
OUT_R = PITCH + R_MID + GAP + WALL      # mm, outer race outside
FOOT = 0.3              # mm, first layers drawn back: elephant's foot must not weld the gaps
BEVEL = 0.6

# Moon as on the flag of Buryatia, in outer race radii: two equal circles half a radius apart,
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
FLAME_SCALE = 0.2035    # mm per unit: balances the moon about the sun
FLAME_GAP = 1.5         # mm, bulb to outer race

WEB_H = 3.0             # mm, webs across the gaps: half the height, from the bed
WEB_MOON, WEB_FLAME = 10.0, 5.0     # mm, half widths


def roller_profile(grow=0.0):
    """(r, z) up the roller's side, or the races' side of the gap with grow."""
    z = [0, FOOT, END, END + FLANK, H - END - FLANK, H - END, H]
    r = [R_END - FOOT * (1 if grow == 0 else -1), R_END, R_END, R_MID, R_MID, R_END, R_END]
    return [(a + grow, b) for a, b in zip(r, z)]


def revolve(pts):
    s = CrossSection([pts])
    return Manifold.revolve(s if s.area() > 0 else CrossSection([pts[::-1]]), SEG)


def bearing():
    side = roller_profile(GAP)
    inner = revolve([(SUN_R, 0), *[(PITCH - r, z) for r, z in side], (SUN_R, H)])
    outer = revolve([(OUT_R, H), (OUT_R, 0), *[(PITCH + r, z) for r, z in side]])
    one = Manifold.revolve(CrossSection([[(0, 0), *roller_profile(), (0, H)]]), 64)
    rollers = [one.translate((PITCH, 0, 0)).rotate((0, 0, 360 * k / N)) for k in range(N)]
    return inner, outer, rollers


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
    """Low bridges from the outer race to the moon and the flame."""
    ring = disc(0, OUT_R - 0.5)
    moon = CrossSection.square((2 * WEB_MOON, 40)).translate((-WEB_MOON, -40))
    flame = CrossSection.square((2 * WEB_FLAME, OUT_R + FLAME_GAP + 4)).translate((-WEB_FLAME, 0))
    return ((moon ^ disc(MOON_IN[0] - 1.5, MOON_IN[1])) + flame - ring).extrude(WEB_H)


def moon_section():
    return disc(*MOON_OUT) - disc(*MOON_IN)


def slab(section):
    """Extruded, top edge bevelled, sharp points rounded for the fingers."""
    core = section.offset(-BEVEL, JoinType.Round, 2, 48).simplify(0.02)
    cone = Manifold.cylinder(BEVEL, BEVEL, 0.02, 24)
    return core.extrude(FLAT - BEVEL).minkowski_sum(cone)


def render(parts, size=900, tilt=0.0, turn=0.0, scale=None, centre=(0, 13, 0)):
    """Orthographic z-buffer picture of [(manifold, rgb)]. tilt: deg back from straight down."""
    ss, a, b = 2, np.radians(turn), np.radians(tilt)
    n = size * ss
    rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, np.cos(b), np.sin(b)], [0, -np.sin(b), np.cos(b)]])
    m, k = rx @ rz, (scale or size / 114) * ss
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
    out = Path(__file__).parents[1] / "build" / "sketches"
    out.mkdir(parents=True, exist_ok=True)
    inner, race, rollers = bearing()
    flame, moon = slab(flame_section()), slab(moon_section())
    web = webs()
    body = race + flame + moon + web
    parts = {"body": body, "inner race": inner,
             **{f"roller {k}": r for k, r in enumerate(rollers)}}

    # balance about the sun, weight, size
    v, t = plate.from_manifold(body)
    a, b, c = v[t].transpose(1, 0, 2)
    w = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6
    com = ((a + b + c) / 4 * w[:, None]).sum(0) / w.sum()
    ms = list(parts.values())
    print(f"size {np.ptp(v, axis=0).round(1)} mm, pitch {PITCH:.2f}, race walls "
          f"{PITCH - R_MID - GAP - SUN_R:.2f} / {OUT_R - PITCH - R_MID - GAP:.2f}, "
          f"balance y {com[1]:+.2f} mm, {sum(p.volume() for p in ms) * 1.24e-3:.0f} g solid PLA")

    # prints without supports, parts apart
    for name, p in parts.items():
        mesh = plate.from_manifold(p)
        plate.check_closed(mesh)
        bad = problems(mesh_overhangs(mesh) + floating(mesh))
        print(f"{name}: {len(p.decompose())} solid, problems: {bad}")
    gap = min(p.min_gap(q, 2) for i, p in enumerate(ms) for q in ms[i + 1:])
    print(f"smallest gap between parts {gap:.2f} mm")

    # held together: push the inner race up; the roller may take any share of the way and slack
    def blocked(d):
        up = inner.translate((0, 0, d))
        for s in np.linspace(-.6, .6, 13):
            for f in np.linspace(0, 1, 11):
                r = rollers[0].translate((s, 0, d * f))
                if (up ^ r).volume() + (race ^ r).volume() < 1e-3:
                    return False
        return True
    print("axial play", next((f"{d:.1f} mm" for d in np.arange(0, 4, 0.1) if blocked(d)), "NOT HELD"))

    plate.export_3mf({"soyombo_flat": [plate.from_manifold(p) for p in ms]},
                     out / "soyombo_flat.3mf")

    # picture: front, tilted with the body spun on, bearing cut open
    fire, silver, gold, dark = (232, 92, 40), (176, 190, 208), (226, 170, 60), (120, 88, 52)
    rest = [(inner, gold)] + [(r, dark) for r in rollers]
    front = [(flame, fire), (moon, silver), (race, gold), (web, dark), *rest]
    spun = [(p.rotate((0, 0, -50)), c) for p, c in front[:4]] + rest
    half = Manifold.cube((200, 100, 40)).translate((-100, 0, -10))
    cut = [(p ^ half, c) for p, c in front]
    cut = [(p, c) for p, c in cut if not p.is_empty()]
    views = [("front: the hole is the sun", render(front)),
             ("flame + moon spun 50 deg, inner race held", render(spun, tilt=42, centre=(0, 0, 0))),
             ("bearing cut through the middle", render(cut, tilt=68, scale=17, centre=(0, 4, 4)))]
    sheet = Image.new("RGB", (2700, 960), (246, 243, 236))
    draw = ImageDraw.Draw(sheet)
    for i, (label, im) in enumerate(views):
        sheet.paste(im, (900 * i, 60))
        draw.text((900 * i + 450, 34), label, (60, 50, 40), anchor="mm", font_size=30)
    sheet.save(out / "soyombo_flat.png")


if __name__ == "__main__":
    main()
