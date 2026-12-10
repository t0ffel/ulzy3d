"""Throwaway sketch: a flat Soyombo spinner. Not in the catalogue, no tests.

A print-in-place roller bearing lies flat on the bed. The hole through it is the sun, the
rollers round it are the rays. Flame and moon are one body with the outer race and spin
round the sun; the inner race is what you hold.

    uv run python sketches/soyombo_flat.py      # soyombo_flat.3mf + .png beside this file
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
SUN_R = 10.5            # mm, the hole: a fingertip fits
OUT_R = 23.5            # mm, outer race outside
N, GAP = 14, 0.3        # rollers, clearance roller to race
R_END, R_MID = 2.2, 3.6     # mm, roller radius at its ends / its middle (the fat middle sits
END, FLANK = 1.0, 1.5       #   in both races' grooves and locks all together); heights
BETWEEN = 0.4           # mm, between neighbouring rollers
PITCH = (2 * R_MID + BETWEEN) / (2 * np.sin(np.pi / N))
FOOT = 0.3              # mm, first layers drawn back: elephant's foot must not weld the gaps
BEVEL = 1.0

MOON_OUT = (-5.0, 31.0)     # centre y, radius
MOON_IN = (4.2, 27.5)       # overlaps the race a little at the bottom, opens to the horns
FLAME_SCALE = 0.965     # balances the moon about the sun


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


def flame_section(s=FLAME_SCALE):
    """Three tongues, mirror-symmetric: splines between the sharp points."""
    right = np.vstack([
        spline([(8.5, 19.5), (12.6, 25.0), (14.2, 31.0), (13.0, 37.0), (14.0, 43.0)], 16)[:-1],
        spline([(14.0, 43.0), (9.6, 39.5), (7.2, 34.5)], 16)[:-1],
        spline([(7.2, 34.5), (7.6, 39.0), (6.2, 44.5), (2.6, 50.5), (0.0, 59.0)], 16)])
    left = right[::-1][1:] * (-1, 1)
    p = np.vstack([right, left])
    p = (p - (0, OUT_R)) * s + (0, OUT_R)
    return CrossSection([p]) - disc(0, OUT_R - 1)


def moon_section():
    return disc(*MOON_OUT) - disc(*MOON_IN) - disc(0, OUT_R - 1)


def slab(section):
    """Extruded, top edge bevelled, sharp points rounded for the fingers."""
    core = section.offset(-BEVEL, JoinType.Round, 2, 48).simplify(0.02)
    cone = Manifold.cylinder(BEVEL, BEVEL, 0.02, 24)
    return core.extrude(FLAT - BEVEL).minkowski_sum(cone)


def render(parts, size=900, tilt=0.0, turn=0.0, scale=None, centre=(0, 11, 0)):
    """Orthographic z-buffer picture of [(manifold, rgb)]. tilt: deg back from straight down."""
    ss, a, b = 2, np.radians(turn), np.radians(tilt)
    n = size * ss
    rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, np.cos(b), np.sin(b)], [0, -np.sin(b), np.cos(b)]])
    m, k = rx @ rz, (scale or size / 108) * ss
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
    here = Path(__file__).parent
    inner, race, rollers = bearing()
    flame, moon = slab(flame_section()), slab(moon_section())
    bore = Manifold.cylinder(H, OUT_R - 0.5, OUT_R - 0.5, SEG)
    flame, moon = flame - bore, moon - bore
    body = race + flame + moon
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
                     here / "soyombo_flat.3mf")

    # picture: front, tilted with the body spun on, bearing cut open
    fire, silver, gold, dark = (232, 92, 40), (176, 190, 208), (226, 170, 60), (120, 88, 52)
    rest = [(inner, gold)] + [(r, dark) for r in rollers]
    front = [(flame, fire), (moon, silver), (race, gold), *rest]
    spun = [(p.rotate((0, 0, -50)), c) for p, c in front[:3]] + rest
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
    sheet.save(here / "soyombo_flat.png")


if __name__ == "__main__":
    main()
