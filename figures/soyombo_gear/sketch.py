"""Sketch of a geared Soyombo: soyombo_spinner, rebuilt as a machine.
Became model.py; kept as it was.

A print-in-place planetary gear set lies flat on the bed. The toothed hub with the hole is the
sun, six planet gears run round it, flame and moon are one body with the ring gear. The teeth
are herringbone, which locks everything together. Hold the hub, turn the rest.

The moon is a piece of a cog wheel, the flame is cut with straight edges, both with
hex holes in raised collars. A cord through the flame's hangs it.

    make sketch FIG=soyombo_gear      # build/soyombo_gear/sketch.3mf + .png
"""
from pathlib import Path

import numpy as np
from manifold3d import CrossSection, JoinType, Manifold, OpType
from PIL import Image, ImageDraw

from ulzy3d import plate
from ulzy3d.printcheck import floating, mesh_overhangs, problems

SEG = 160
H, FLAT = 8.0, 6.0      # mm, gears / flame and moon
WALL = 2.25             # mm, hub and ring behind the teeth

# Gears. Ring teeth = sun + 2 planet; (sun + ring) / N whole, so the planets sit evenly.
M, ZS, ZP, N = 1.2, 15, 9, 6
ZR = ZS + 2 * ZP
ALPHA = np.radians(25)      # pressure angle: 9 teeth not undercut, tips still a bead wide
GAP = 0.25                  # mm, between flanks
ADD, DED = 0.9 * M, 0.9 * M + 0.15      # mm, tooth above / below the pitch circle
HELIX = np.radians(30)      # V teeth: the flanks overhang this much
FOOT, FOOT_H = 0.2, 0.3     # mm, first layers drawn back: elephant's foot must not weld the gaps
RS, RP, RR = M * ZS / 2, M * ZP / 2, M * ZR / 2
PITCH = RS + RP             # mm, planets' orbit
HOLE = RS - DED - GAP / 2 - WALL
HUB_UP = 1.5                # mm, hub stands above the gears, to pinch it clear of them
DISH = 1.0                  # mm, chamfer of the hole: a finger tip sits in it
R = RR + DED + GAP / 2 + WALL       # mm, ring outside: the emblem's sun disc

MOON_OUT = (-R / 3, R * 4 / 3)      # centre y, radius
MOON_IN = (R / 6, R * 4 / 3)
COG_H, COG_DEG, COG_N = 2.2, 11.0, 13       # moon's teeth: height, pitch, how many

# Flame: tongues of soyombo_spinner, all edges straight. Bulb about 62 units in radius.
FLAME = [(-25, -62), (-62, -25), (-62, 12), (-48, 36), (-50, 54), (-39, 82),
         (-36, 56), (-28, 38), (-36, 16), (-36, 5), (-29, -2), (-21, -2), (-14, 5), (-14, 20),
         (-22, 47), (-9, 84), (-13, 110), (-2, 142),
         (0, 118), (13, 97), (24, 53), (14, 20), (14, 5), (21, -2), (29, -2), (36, 5), (36, 16),
         (28, 38), (36, 56), (39, 82), (50, 54), (48, 36), (62, 12), (62, -25), (25, -62)]
FLAME_SCALE = 0.2130    # mm per unit: balances the moon about the sun
FLAME_GAP = 1.5
# Bushings: hex holes right through moon and flame, each in a raised round collar like a screw's
# head. A cord through the flame's hangs it upright.
HEX, COLLAR_R, COLLAR_H = 2.6, 2.7, 1.4     # mm, across the flats / collar's radius, height
MOON_HOLES = (-138, -114, -90, -66, -42)    # deg, along the middle of the moon
FLAME_HOLE = -32                            # flame units up from the bulb's centre
BEVEL = 0.6
WEB_H = 3.0
GROOVE, GROOVE_IN, GROOVE_D = 0.8, 1.7, 0.6     # mm, engraved line: width, from the edge, depth


def involute(a):
    return np.tan(a) - a


def gear_outline(z, add, ded):
    """Points of an external gear with no backlash, a tooth on the x axis."""
    r0, rb = M * z / 2, M * z / 2 * np.cos(ALPHA)
    r = np.linspace(max(rb, r0 - ded), r0 + add, 10)
    th = np.pi / (2 * z) + involute(ALPHA) - involute(np.arccos(np.minimum(rb / r, 1)))
    if r[0] > r0 - ded:
        r, th = np.r_[r0 - ded, r], np.r_[th[0], th]
    r, th = np.r_[r, r[::-1]], np.r_[-th, th[::-1]]
    a = (th + 2 * np.pi * np.arange(z)[:, None] / z).ravel()
    return np.c_[np.tile(r, z) * np.cos(a), np.tile(r, z) * np.sin(a)]


def gear(z, hand, ring=False):
    """Herringbone gear, or with ring the cavity of a ring gear, GAP / 2 from the ideal flanks."""
    s = CrossSection([gear_outline(z, DED if ring else ADD, ADD if ring else DED)])
    grow = 1 if ring else -1
    s = s.offset(grow * GAP / 2, JoinType.Miter, 2).simplify(0.004)
    # up: a straight foot, one way to mid height, the other way to the top
    half, lean = H / 2, hand * np.degrees(np.tan(HELIX) / (M * z / 2))
    turn = lean * (half - FOOT_H)
    body = (s.extrude(half - FOOT_H, 16, turn).translate((0, 0, FOOT_H))
            + s.rotate(turn).extrude(half, 16, -lean * half).translate((0, 0, half)))
    # the foot drawn back from every flank
    cone = Manifold.cylinder(FOOT_H, FOOT, 0.0, 16)
    if ring:
        return body + s.extrude(FOOT_H) + s.extrude(1e-3).minkowski_sum(cone)
    cut = (CrossSection.circle(M * z, SEG) - s).extrude(1e-3).translate((0, 0, -1e-3))
    return body + (s.extrude(FOOT_H) - cut.minkowski_sum(cone))


def lathe(pts):
    s = CrossSection([pts])
    return Manifold.revolve(s if s.area() > 0 else CrossSection([pts[::-1]]), SEG)


def tip_chamfer(z):
    """Everything inside a gear's tips, broken 0.5 mm at the top."""
    r = M * z / 2 + ADD
    return lathe([(0, -1), (r + 1, -1), (r + 1, H - 1.5), (r - 0.5, H), (0, H)])


def planet_poses(turn=0.0):
    """(spin, orbit) in deg of each planet, hub held, carrier turned."""
    return [(a * ZS / ZP, a) for a in np.arange(N) * 360 / N + turn]


def place(p, pose):
    """Spin about its own axis, then carry round the sun."""
    return p.rotate((0, 0, pose[0])).translate((PITCH, 0, 0)).rotate((0, 0, pose[1]))


def ring_turn(carrier):
    return carrier * (1 + ZS / ZR)


def hexagon(flats):
    return CrossSection.circle(flats / np.sqrt(3), 6)


def gears():
    top = H + HUB_UP
    hub_r = RS - DED - GAP / 2
    hub = (gear(ZS, 1) ^ tip_chamfer(ZS)) + lathe(
        [(0, FOOT_H), (hub_r, FOOT_H), (hub_r, top - 0.5), (hub_r - 0.5, top), (0, top)])
    hub -= lathe([(0, -1), (HOLE + DISH + 1, -1), (HOLE, DISH), (HOLE, top - DISH),
                  (HOLE + DISH + 1, top + 1), (0, top + 1)])
    planet = (gear(ZP, -1) ^ tip_chamfer(ZP)) - hexagon(3.0).extrude(H + 2).translate((0, 0, -1))
    ring = lathe([(0, 0), (R, 0), (R, H - BEVEL), (R - BEVEL, H), (0, H)]) - gear(ZR, -1, ring=True)
    return hub, ring, planet


def disc(y, r):
    return CrossSection.circle(r, SEG).translate((0, y))


def moon_section():
    return disc(*MOON_OUT) - disc(*MOON_IN)


def cog_teeth():
    y, r = MOON_OUT
    tooth = CrossSection([[(r - 1.5, -2.1), (r, -2.1), (r + COG_H, -1.3), (r + COG_H, 1.3),
                           (r, 2.1), (r - 1.5, 2.1)]])
    at = (np.arange(COG_N) - (COG_N - 1) / 2) * COG_DEG - 90
    return CrossSection.batch_boolean([tooth.rotate(a).translate((0, y)) for a in at], OpType.Add)


def flame_section():
    p = np.array(FLAME[::-1], float) * FLAME_SCALE + (0, R + FLAME_GAP + 62 * FLAME_SCALE)
    return CrossSection([p])


def slab(section, panel):
    """Extruded, top edge bevelled, a line engraved inside the panel's edge."""
    core = section.offset(-BEVEL, JoinType.Round, 2, 24).simplify(0.02)
    cone = Manifold.cylinder(BEVEL, BEVEL, 0.02, 16)
    line = panel.offset(-GROOVE_IN, JoinType.Miter, 2)
    line -= panel.offset(-GROOVE_IN - GROOVE, JoinType.Miter, 2)
    return (core.extrude(FLAT - BEVEL).minkowski_sum(cone)
            - line.extrude(2).translate((0, 0, FLAT - GROOVE_D)))


def bushings():
    """(collars, holes): what to add to and then cut out of moon and flame."""
    sink = GROOVE_D + 0.2       # mm, collars reach below the engraved line where they cross it
    h = sink + COLLAR_H
    collar = (Manifold.cylinder(h - 0.4, COLLAR_R, COLLAR_R, 64)
              + Manifold.cylinder(0.4, COLLAR_R, COLLAR_R - 0.4, 64).translate((0, 0, h - 0.4)))
    foot = HEX / np.sqrt(3) + 0.3           # chamfer at the bed
    hole = (hexagon(HEX).extrude(FLAT + COLLAR_H + 2).translate((0, 0, -1))
            + Manifold.cylinder(foot, foot, 0.0, 64))
    mid = (MOON_OUT[0] + MOON_IN[0]) / 2
    at = [(MOON_OUT[1] * np.cos(a), mid + MOON_OUT[1] * np.sin(a)) for a in np.radians(MOON_HOLES)]
    at.append((0, R + FLAME_GAP + (62 + FLAME_HOLE) * FLAME_SCALE))
    return tuple(Manifold.batch_boolean([m.translate((x, y, z)) for x, y in at], OpType.Add)
                 for m, z in ((collar, FLAT - sink), (hole, 0)))


def webs():
    """Low struts from the ring to the moon and the flame."""
    bar = CrossSection.square((5, 40)).translate((-2.5, -40))
    moon = CrossSection.batch_boolean([bar.rotate(a) for a in (-32, 0, 32)], OpType.Add)
    moon ^= disc(MOON_IN[0] - 1.5, MOON_IN[1])
    flame = CrossSection.square((9, R + FLAME_GAP + 4)).translate((-4.5, 0))
    return (moon + flame - disc(0, R - 0.5)).extrude(WEB_H)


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


def play(hub, ring, planet, way):
    """How far the hub goes along (x or z) before the planet on that side is jammed, however it
    dodges. None: never."""
    poses = [(x, f, s) for f in np.linspace(0, 1, 6) for x in np.linspace(-.8, .8, 9)
             for s in np.linspace(-6, 6, 7)]
    for d in np.arange(0.1, 5, 0.1):
        moved = hub.translate(tuple(d * np.array(way)))
        free = False
        for x, f, s in poses:
            p = planet.rotate((0, 0, s)).translate((PITCH + x, 0, d * f * way[2]))
            if (p ^ moved).volume() < 0.02 and (p ^ ring).volume() < 0.02:
                free = True
                break
        if not free:
            return round(float(d), 1)
    return None


def main():
    out = Path(__file__).parents[2] / "build" / "soyombo_gear"
    out.mkdir(parents=True, exist_ok=True)
    hub, ring, planet = gears()
    planets = [place(planet, p) for p in planet_poses()]
    flame = slab(flame_section(), flame_section())
    moon = slab(moon_section() + cog_teeth(), moon_section())
    cavity = Manifold.cylinder(H + 2, R - 1, R - 1, SEG).translate((0, 0, -1))
    collars, holes = bushings()
    flame, moon, collars, web = flame - holes, moon - holes, collars - holes, webs()
    body = ring + ((flame + moon + web + collars) - cavity)
    parts = {"body": body, "hub": hub, **{f"planet {k}": p for k, p in enumerate(planets)}}

    v, t = plate.from_manifold(body)
    a, b, c = v[t].transpose(1, 0, 2)
    w = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6
    com = ((a + b + c) / 4 * w[:, None]).sum(0) / w.sum()
    ms = list(parts.values())
    print(f"size {np.ptp(v, axis=0).round(1)} mm, hole {2 * HOLE:.1f}, ring {2 * R:.1f}, "
          f"teeth {ZS}/{ZP}/{ZR}, balance x {com[0]:+.2f} y {com[1]:+.2f} mm, "
          f"{sum(p.volume() for p in ms) * 1.24e-3:.0f} g solid PLA")

    # prints without supports, parts apart
    for name, p in list(parts.items())[:3]:
        mesh = plate.from_manifold(p)
        plate.check_closed(mesh)
        print(f"{name}: {len(p.decompose())} solid, problems: {problems(mesh_overhangs(mesh) + floating(mesh))}")
    gap = min(p.min_gap(q, 2) for i, p in enumerate(ms) for q in ms[i + 1:])
    print(f"smallest gap between parts {gap:.2f} mm")

    # turns: the gears roll through two sun teeth, hub held
    worst, least = 0.0, 9.0
    for turn in np.linspace(0, 2 * 360 / ZS, 25):
        p = place(planet, planet_poses(turn)[0])
        r = body.rotate((0, 0, ring_turn(turn)))
        worst = max(worst, (p ^ hub).volume(), (p ^ r).volume())
        least = min(least, p.min_gap(hub, 2), p.min_gap(r, 2))
    print(f"turning: overlap {worst:.4f} mm3, smallest gap {least:.2f} mm")
    print("hub play: sideways", play(hub, ring, planet, (1, 0, 0)), "up", play(hub, ring, planet, (0, 0, 1)),
          "down", play(hub, ring, planet, (0, 0, -1)), "mm (None: falls out)")

    plate.export_3mf({"soyombo_gear": [plate.from_manifold(p) for p in ms]}, out / "sketch.3mf")

    # picture: front, turned, gears cut open
    fire, silver, brass, steel = (214, 84, 38), (150, 160, 174), (214, 162, 62), (92, 100, 112)
    fixed = [(flame, fire), (moon, silver), (ring, steel), (web, steel), (collars, brass)]
    front = fixed + [(hub, brass)] + [(p, silver) for p in planets]
    spun = ([(p.rotate((0, 0, ring_turn(-35))), c) for p, c in fixed] + [(hub, brass)]
            + [(place(planet, p), silver) for p in planet_poses(-35)])
    half = Manifold.cube((200, 100, 40)).translate((-100, 0, -10))
    cut = [(p ^ half, c) for p, c in front if p not in (flame, moon, web, collars)]
    cut = [(p, c) for p, c in cut if not p.is_empty()]
    views = [("front: the hub is the sun", render(front, tilt=14)),
             (f"hub held, flame + moon turned {ring_turn(35):.0f} deg", render(spun, tilt=42, centre=(0, 0, 0))),
             ("gears cut through the middle", render(cut, tilt=62, scale=17, centre=(0, 6, 4)))]
    sheet = Image.new("RGB", (2700, 960), (246, 243, 236))
    draw = ImageDraw.Draw(sheet)
    for i, (label, im) in enumerate(views):
        sheet.paste(im, (900 * i, 60))
        draw.text((900 * i + 450, 34), label, (60, 50, 40), anchor="mm", font_size=30)
    sheet.save(out / "sketch.png")


if __name__ == "__main__":
    main()
