"""Sketch of a flat Soyombo whose sun is a whole ball, turning any way in a short ring.

Flame, moon and ring are one flat body. The ring is hollowed to the ball's own curve, so it is
narrower at both rims than the ball: the ball turns but cannot leave.

The ball stands out on both sides, so it cannot print in place without supports. It prints as
two domes on their flat faces. Neither ball nor dome passes the ring's rims, so the front of
the ring is a cap, held by a bayonet lock as on a camera lens. To put it together, no glue:
  1. press the domes into a ball, on the pin
  2. lay the ball in the body, from the front: there the ring is open to its full width
  3. drop the cap in, its three lugs through the three slots, and turn it clockwise until it
     clicks. The other way opens it.
Should the pin ever slip, the closed ring still holds both domes.

The cap's rim is the sun's rays, long and short, which also give the fingers a grip. A meander
band (ornament #1) runs right round the ball at its widest, in sunk relief: the ground is cut away
and the pattern stands level with the ball, so that it still turns. The domes meet across the band,
in the middle of two of its bars; the six-sided pin lines them up. Flame and moon both rise from
their edges to a ridge. A hole in the flame's middle tongue is to hang it by.

    make sketch FIG=soyombo_ball      # build/soyombo_ball/soyombo_ball.3mf + .png

soyombo_ball.3mf has everything on one plate; soyombo_ball_body.3mf and soyombo_ball_sun.3mf are the
same in two, to print each in its own colour.
"""
from pathlib import Path

import numpy as np
from manifold3d import CrossSection, Error, JoinType, Manifold, Mesh, OpType
from PIL import Image, ImageDraw
from scipy.spatial import Voronoi

from ulzy3d import plate
from ulzy3d.fidget import spline
from ulzy3d.ornaments import ORNAMENT1
from ulzy3d.printcheck import floating, mesh_overhangs, problems

SEG = 160
BALL_R = 15.0           # mm, the sun
GAP = 0.2               # mm, ball to ring
RING_H = 9.0            # mm, the short cylinder round it
WALL = 4.0              # mm, ring where it is thinnest, round the ball's equator
OUT_R = BALL_R + GAP + WALL
TIP_R = 0.6             # mm, points of flame and moon rounded for the fingers

# Bayonet. Lugs on the cap's collar go down slots in the body's rim, then turn under its ledge.
# Lug and ledge meet on 45 deg cones: both print without supports.
RIM = 7.2               # mm, top of the body's rim; the cap's flange lies on it
FLOOR = 3.0             # mm, bottom of the pocket for the collar
COLLAR_R = BALL_R + GAP + 1.5
LUG, LUG_TOP = 1.0, 4.4     # mm, how far lugs stand out; height where their cone begins
FIT = 0.15              # mm, round the collar and lugs
LIFT = 0.2              # mm, under the collar, and between the cones
LUG_DEG, SLOT_DEG, TURN = 30, 34, 45    # deg, widths of lug and slot, turn to close
BITE = 0.12             # mm, a lug squeezes past the click bump by this: more is tighter
BUMP_AT, BUMP_DEG = 26.5, 2.5           # deg, middle and half width of the bump

RAYS = 12               # long ones, with as many short ones between
RAY_LONG, RAY_SHORT = 5.0, 2.8      # mm, beyond the ring, over flame and moon
RAY_FOOT, RAY_TIP = 2.1, 0.6        # mm, radii at a ray's two ends
RAY_BEVEL = 0.4
HALO_R = 17.6           # mm, V groove round the cap's front, inside the rays

BAND = ORNAMENT1[1:-1]  # its edge bars are the plain ball above and below
BAND_N = 6              # periods round the ball, half of them on each dome: even
BAND_CUT = 0.7          # mm, how deep the ground lies
BAND_WALL = 50.0        # deg from flat at least, walls that face down: no overhang

FOOT = 0.3              # mm, edges on the bed drawn back against elephant's foot

SPACE = 6.0             # mm, between pieces on the plate

PIN_R, PIN_L = 3.0, 16.0    # mm, six-sided hole, to its corners; pin length
PLAY = 0.06             # mm, pin to hole: printed holes come out small, so a push fit

# Moon as on the flag of Buryatia, in ring radii: two equal circles half a radius apart,
# a clear gap under the sun, horns ending level with the sun's centre.
MOON_OUT = (-OUT_R / 3, OUT_R * 4 / 3)      # centre y, radius
MOON_IN = (OUT_R / 6, OUT_R * 4 / 3)
EDGE, SLOPE = 3.8, 0.75     # mm, height of moon's and flame's edges; rise per mm in, up to the ridge

# Flame as in the state emblem: a round bulb, drop-shaped notches, wavy tongues, the middle one
# an S. Units: bulb radius 62, bulb centre at the origin.
BULB = 62.0
SIDE_OUT = [(-62, 0), (-59, 18), (-47, 37), (-49, 54), (-39, 74)]   # bulb -> side tip
NOTCH = [(-39, 74), (-37, 58), (-28, 38), (-35, 19), (-36, 8), (-25, -1), (-14, 8), (-14, 20),
         (-21, 45), (-10, 84), (-12, 113), (-2, 135)]                # side tip -> middle tip
NOTCH_R = [(-2, 135), (-1, 119), (12, 97), (24, 53), (14, 20), (14, 8), (25, -1), (36, 8),
           (35, 19), (28, 38), (37, 58), (39, 74)]
FLAME_SCALE = OUT_R / 112   # mm per unit
FLAME_GAP = OUT_R / 6   # mm, bulb to ring: as the moon, clear of the rays
HANG = (3.5, 60)        # hole for a cord, as high as the tongue is wide enough for good walls
HANG_R, HANG_BEVEL = 1.5, 0.4       # mm; both its edges bevelled, to spare the cord
FLAME_STEP = 0.2        # mm, between points on the flame's outline

WEB_H = 3.0             # mm, webs across the gaps: from the bed, lower than the edges they join
WEB_MOON, WEB_FLAME = 8.0, 4.0      # mm, half widths


def revolve(pts):
    s = CrossSection([pts])
    return Manifold.revolve(s if s.area() > 0 else CrossSection([pts[::-1]]), SEG)


def cavity(z):
    """Radius of the hollow the ball turns in."""
    return np.sqrt((BALL_R + GAP) ** 2 - (z - RING_H / 2) ** 2)


def arc(pts, a0, a1):
    """(r, z) section swept from a0 to a1 deg."""
    s = CrossSection([pts])
    s = s if s.area() > 0 else CrossSection([pts[::-1]])
    return Manifold.revolve(s, SEG, a1 - a0).rotate((0, 0, a0))


def thrice(m):
    return m + m.rotate((0, 0, 120)) + m.rotate((0, 0, 240))


def hoop_and_bumps():
    """The ring's back, with pocket, slots and channels for the cap; the click bumps apart."""
    z = np.array([0, FOOT, *np.linspace(0.5, FLOOR, 8)])
    r = cavity(z) + np.clip(FOOT - z, 0, None)
    pocket = COLLAR_R + FIT
    hoop = revolve([(OUT_R - FOOT, 0), (OUT_R, FOOT), (OUT_R, RIM), (pocket, RIM),
                    (pocket, FLOOR), *zip(r[::-1], z[::-1])])
    deep, inner = COLLAR_R + LUG + FIT, COLLAR_R - 0.3
    cone = LUG_TOP + LIFT + COLLAR_R + LUG      # r + z on the ledge's underside
    slot = arc([(inner, FLOOR), (deep, FLOOR), (deep, RIM + 1), (inner, RIM + 1)],
               -SLOT_DEG / 2, SLOT_DEG / 2)
    channel = arc([(inner, FLOOR), (deep, FLOOR), (deep, cone - deep), (inner, cone - inner)],
                  -TURN - LUG_DEG / 2 - 0.5, SLOT_DEG / 2)
    a = np.radians(-BUMP_AT + BUMP_DEG * np.array([-1, -0.2, 0.2, 1, 1, -1]))
    q = np.array([deep, *[COLLAR_R + LUG - BITE] * 2, deep, deep + 0.4, deep + 0.4])
    bump = CrossSection([np.c_[q * np.cos(a), q * np.sin(a)][::-1]])
    bump = bump.extrude(LUG_TOP + 0.6 - FLOOR + 0.2).translate((0, 0, FLOOR - 0.2))
    return hoop - thrice(slot + channel), thrice(bump)


def ring_cap():
    """Front of the ring as it sits when closed: flange, collar round the ball, lugs."""
    low, mid = FLOOR + LIFT, RING_H / 2
    z = np.array([*np.linspace(mid, RING_H - FOOT, 14), RING_H])
    r = cavity(z) + np.clip(z - RING_H + FOOT, 0, None)
    cap = revolve([(BALL_R + GAP, low), (COLLAR_R, low), (COLLAR_R, RIM), (OUT_R, RIM),
                   (OUT_R, RING_H - RAY_BEVEL), (OUT_R - RAY_BEVEL, RING_H), (HALO_R + 0.5, RING_H), (HALO_R, RING_H - 0.5),
                   (HALO_R - 0.5, RING_H), *zip(r[::-1], z[::-1])])
    out, inner = COLLAR_R + LUG, COLLAR_R - 0.3
    lug = arc([(inner, low), (out, low), (out, LUG_TOP), (inner, LUG_TOP + out - inner)],
              -TURN - LUG_DEG / 2, -TURN + LUG_DEG / 2)
    return cap + thrice(lug) + (rays() - Manifold.cylinder(2 * RING_H, HALO_R + 0.7, -1, SEG))


def rays():
    """Drops round the ring, drawn out to a soft point, a long one at the top."""
    def button(r, y):
        h = RING_H - RIM - RAY_BEVEL
        return (Manifold.cylinder(h, r, r, 32) + Manifold.cylinder(RAY_BEVEL, r, r - RAY_BEVEL, 32)
                .translate((0, 0, h))).translate((0, y, RIM))
    foot = button(RAY_FOOT, OUT_R - 0.6)
    drops = [Manifold.batch_hull([foot, button(RAY_TIP, OUT_R + out - RAY_TIP)])
             for out in (RAY_LONG, RAY_SHORT)]
    return Manifold.batch_boolean([drops[k % 2].rotate((0, 0, 180 * k / RAYS))
                                   for k in range(2 * RAYS)], OpType.Add)


def band_ground():
    """What to cut from a dome to leave its half of the meander, which runs over the top from
    edge to edge. Laid out in square cells, Mercator fashion, so that it keeps its right angles.

    Cut square to the ball, walls would overhang low on the dome; cut at a slant, the lips below
    them would be thin as a knife. What both cuts have in common has neither fault."""
    cols, rows = len(BAND[0]), len(BAND)
    cell = 2 * np.pi / (BAND_N * cols)
    cells = [CrossSection.square((1, 1)).translate((c, rows - 1 - r))
             for r, row in enumerate(BAND) for c, ch in enumerate(row) if ch == "."]
    plan = CrossSection.batch_boolean(cells, OpType.Add)

    def wrapped(section, k, steepest):
        def wrap(q):
            a = (q[:, 0] - 0.5 + k * cols) * cell       # the domes meet in mid bar
            lat = np.arctan(np.sinh((q[:, 1] - rows / 2) * cell))
            n = np.c_[np.cos(lat) * np.cos(a), -np.sin(lat), np.cos(lat) * np.sin(a)]
            up = np.maximum(np.arcsin(np.clip(n[:, 2], -1, 1)), steepest)
            flat = n[:, :2] / np.maximum(np.hypot(n[:, 0], n[:, 1]), 1e-9)[:, None]
            way = np.c_[flat * np.cos(up)[:, None], np.sin(up)]
            return BALL_R * n + (-1.2 + 1.8 * q[:, 2:]) * way
        return section.extrude(1).refine_to_length(0.25).warp_batch(wrap)
    wide = plan.offset(0.02, JoinType.Miter)
    cuts = [wrapped(wide, k, -np.pi / 2) ^ wrapped(plan, k, np.radians(BAND_WALL))
            for k in range(BAND_N // 2)]
    return Manifold.batch_boolean(cuts, OpType.Add) - Manifold.sphere(BALL_R - BAND_CUT, SEG)


def dome():
    """Half the ball on its flat face, with a blind hole for the pin, roofed to a point."""
    a = np.linspace(np.arcsin(FOOT / BALL_R), np.pi / 2, 49)[:-1]
    side = [(BALL_R * np.cos(t), BALL_R * np.sin(t)) for t in a]
    half = revolve([(0, 0), (BALL_R - FOOT, 0), *side, (0, BALL_R)])
    deep = PIN_L / 2 + 0.3
    hole = (Manifold.cylinder(deep + 1, PIN_R, PIN_R, 6).translate((0, 0, -1))
            + Manifold.cylinder(PIN_R, PIN_R, 0, 6).translate((0, 0, deep))
            + Manifold.cylinder(2 * FOOT, PIN_R + 2 * FOOT, PIN_R, 6).translate((0, 0, -FOOT)))
    return half - hole - band_ground()


def pin():
    r, c = PIN_R - PLAY, 0.5
    tip = Manifold.cylinder(c, r - 0.6, r, 6)
    return (tip + Manifold.cylinder(PIN_L - 2 * c, r, r, 6).translate((0, 0, c))
            + tip.mirror((0, 0, 1)).translate((0, 0, PIN_L)))


def disc(y, r):
    return CrossSection.circle(r, SEG).translate((0, y))


def rounded(section):
    """Sharp points rounded for the fingers."""
    core = section.offset(-TIP_R, JoinType.Round, 2, 48)
    return core.offset(TIP_R, JoinType.Round, 2, 48).simplify(0.005)


def flame_section():
    """Splines between the sharp points, the bulb an arc."""
    def mirrored(pts):
        return [(-x, y) for x, y in pts[::-1]]
    t = np.radians(np.linspace(0, -180, 49))
    runs = [spline(q, 16)[:-1] for q in (SIDE_OUT, NOTCH, NOTCH_R, mirrored(SIDE_OUT))]
    p = np.vstack([*runs, np.c_[np.cos(t), np.sin(t)][:-1] * BULB])[::-1]
    return rounded(CrossSection([p * FLAME_SCALE + (0, OUT_R + FLAME_GAP + BULB * FLAME_SCALE)]))


def flame_outline():
    """Points evenly along the flame's edge, counterclockwise."""
    p, = flame_section().to_polygons()
    p = np.vstack([p, p[:1]])
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    at = np.linspace(0, s[-1], int(s[-1] / FLAME_STEP), endpoint=False)
    return np.c_[np.interp(at, s, p[:, 0]), np.interp(at, s, p[:, 1])]


def ridged_flame():
    """The flame, its faces rising from the edge at the moon's slope until they meet.

    They meet where two parts of the edge are equally near: on the Voronoi diagram of points along
    the edge. Each point's cell, cut into triangles from that point, is its piece of the face."""
    edge = flame_outline()
    n, vor = len(edge), Voronoi(edge)
    v = vor.vertices
    after = np.roll(edge, -1, 0)
    up = (edge[:, 1] > v[:, 1:]) != (after[:, 1] > v[:, 1:])
    with np.errstate(divide="ignore", invalid="ignore"):
        cross = edge[:, 0] + ((v[:, 1:] - edge[:, 1]) * (after - edge)[:, 0] / (after - edge)[:, 1])
    inside = (up & (v[:, :1] < cross)).sum(1) % 2 == 1
    tris = []
    for (p, q), (a, b) in zip(vor.ridge_points, vor.ridge_vertices):
        if (p - q) % n in (1, n - 1):       # neighbours: the line between them comes in from outside
            p, q = (p, q) if (q - p) % n == 1 else (q, p)
            tris.append((p, q, n + (a if a >= 0 and inside[a] else b)))
        elif a >= 0 and b >= 0 and inside[a] and inside[b]:
            (px, py), (ax, ay) = edge[q] - edge[p], v[b] - v[a]
            a, b = (a, b) if px * ay - py * ax > 0 else (b, a)
            tris += [(p, n + a, n + b), (q, n + b, n + a)]
    plan = np.vstack([edge, v])
    used, tris = np.unique(np.array(tris), return_inverse=True)
    tris, plan = tris.reshape(-1, 3), plan[used]     # the edge's points are all used, so still first
    m, i = len(plan), np.arange(n)
    j = (i + 1) % n
    top = np.c_[plan, EDGE + SLOPE * to_edge(plan, edge)]
    faces = np.vstack([tris, tris[:, ::-1] + m, np.c_[i, i + m, j + m], np.c_[i, j + m, j]])
    solid = Manifold(Mesh(np.vstack([top, np.c_[plan, np.zeros(m)]]).astype(np.float32),
                          faces.astype(np.uint32)))
    assert solid.status() == Error.NoError, solid.status()
    return solid


def to_edge(p, edge):
    """Distance of each point p from the closed line through edge."""
    d = np.roll(edge, -1, 0) - edge
    w = p[:, None] - edge
    t = np.clip((w * d).sum(2) / (d * d).sum(1), 0, 1)
    return np.linalg.norm(w - t[..., None] * d, axis=2).min(1)


def hang_hole():
    """Its front bevel follows the faces, as deep on the ridge as beside it."""
    at = np.array(HANG) * FLAME_SCALE + (0, OUT_R + FLAME_GAP + BULB * FLAME_SCALE)
    r, c, over, edge = HANG_R, HANG_BEVEL, 0.2, flame_outline()

    def on_faces(q):
        return np.c_[q[:, :2], q[:, 2] + EDGE + SLOPE * to_edge(q[:, :2], edge)]
    front = Manifold.cylinder(c + over, r, r + c + over, 48).translate((*at, -c))
    back = Manifold.cylinder(c + 1, r + c + 1, r, 48).translate((*at, -1))
    return (Manifold.cylinder(2 * RING_H, r, r, 48).translate((*at, -1)) + back
            + front.refine_to_length(0.2).warp_batch(on_faces))


def webs():
    """Low bridges from the ring to the moon and the flame."""
    hole = disc(0, OUT_R - 0.5)
    moon = CrossSection.square((2 * WEB_MOON, 40)).translate((-WEB_MOON, -40))
    flame = CrossSection.square((2 * WEB_FLAME, OUT_R + FLAME_GAP + 4)).translate((-WEB_FLAME, 0))
    return ((moon ^ disc(MOON_IN[0] - 1.5, MOON_IN[1])) + flame - hole).extrude(WEB_H)


def ridged_moon():
    """The crescent, its faces rising evenly from both edges to a ridge: two cones."""
    (yo, ro), (yi, ri) = MOON_OUT, MOON_IN
    plan = rounded(disc(yo, ro) - disc(yi, ri))
    far = 2 * ro
    outer = revolve([(0, 0), (ro + 1, 0), (ro + 1, EDGE - SLOPE),
                     (0, EDGE + SLOPE * ro)]).translate((0, yo, 0))
    inner = revolve([(0, EDGE - SLOPE * ri), (far, EDGE + SLOPE * (far - ri)),
                     (far, 99), (0, 99)]).translate((0, yi, 0))
    return (plan.extrude(50) ^ outer) - inner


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
    # grooves in shade: darker where the surroundings, 1 mm about, stand nearer the eye
    solid = depth > -1e8
    near = np.where(solid, depth, depth[solid].min())
    w = max(int(k), 1)
    for axis in (0, 1, 0, 1):
        pad = [(w, w) if i == axis else (0, 0) for i in (0, 1)]
        c = np.cumsum(np.pad(near, pad, mode="edge"), axis)
        near = (np.take(c, range(2 * w, n + 2 * w), axis) - np.take(c, range(n), axis)) / (2 * w)
    sunk = np.clip(near - depth, 0, 0.6) * solid
    img *= 1 - 0.9 * sunk[..., None]
    im = Image.fromarray(img.clip(0, 255).astype(np.uint8))
    return im.resize((size, size), Image.LANCZOS)


def main():
    out = Path(__file__).parents[2] / "build" / "soyombo_ball"
    out.mkdir(parents=True, exist_ok=True)
    (smooth, bumps), cap, web = hoop_and_bumps(), ring_cap(), webs()
    flame, moon = ridged_flame() - hang_hole(), ridged_moon()
    hoop = smooth + bumps
    body, half, peg = hoop + flame + moon + web, dome(), pin()
    cap_down = cap.rotate((180, 0, 0)).translate((0, 0, RING_H))    # prints on its front
    peg_flat = peg.rotate((90, 0, 0)).translate((0, PIN_L / 2, (PIN_R - PLAY) * np.sqrt(0.75)))

    # as printed: each stands on the bed, no supports
    for name, p in {"body": body, "cap": cap_down, "dome": half, "pin": peg_flat}.items():
        mesh = plate.from_manifold(p)
        plate.check_closed(mesh)
        bad = problems(mesh_overhangs(mesh) + floating(mesh))
        print(f"{name}: {len(p.decompose())} solid, size {np.ptp(mesh[0], axis=0).round(1)} mm, "
              f"problems: {bad}")

    # goes together: the ball, then the open cap, come down from the front; the cap turns shut
    def clash(a, b):
        return (a ^ b).volume()
    ball = half + half.rotate((0, 180, 0))
    seated = ball.translate((0, 0, RING_H / 2))
    opened = cap.rotate((0, 0, TURN))
    for name, p, rest in (("ball", seated, body), ("cap", opened, body + seated)):
        hit = max(clash(p.translate((0, 0, d)), rest) for d in np.arange(0.01, 30, 0.25))
        print(f"{name} goes in:", "yes" if hit < 1e-3 else f"NO, {hit:.2f} mm3 in the way")
    still = smooth + flame + moon + web + seated
    turns = [cap.rotate((0, 0, a)).translate((0, 0, 0.01)) for a in range(TURN + 1)]
    print(f"cap turns {TURN} deg: in the way but for the bumps "
          f"{max(clash(c, still) for c in turns):.3f} mm3; bumps touch it from "
          f"{[a for a, c in enumerate(turns) if clash(c, bumps) > 1e-4]} deg before closed")
    lift = {n: next((d for d in np.arange(0.01, 8, 0.05) if clash(c.translate((0, 0, d)), body)
                     > 1e-3), None) for n, c in (("closed", cap), ("open", opened))}
    print("cap lifts off by, mm (None: comes off):", lift)
    print("cap closed, turned on by 2 deg, stopped:",
          clash(cap.rotate((0, 0, -2)).translate((0, 0, 0.01)), body) > 1e-3)

    # put together: clear of the ring however it is turned, and held both ways
    centre = (0, 0, RING_H / 2)
    whole = body + cap
    gaps = [whole.min_gap(ball.rotate((x, 0, z)).translate(centre), 2)
            for x in range(0, 181, 30) for z in (0, 45, 90)]
    print(f"ball to body, any way up: {min(gaps):.2f} mm at least")
    for way in (1, -1):
        stops = [next((d for d in np.arange(0, 6, 0.05) if clash(whole, ball.rotate((x, 0, 0))
                       .translate((0, 0, RING_H / 2 + way * d))) > 1e-3), np.inf)
                 for x in range(0, 91, 15)]
        print(f"ball pushed {'up' if way > 0 else 'down'}, any way up (inf: not held): "
              f"stops after {min(stops):.2f} to {max(stops):.2f} mm")
    rim = np.sqrt((BALL_R + GAP) ** 2 - (RING_H / 2) ** 2)
    print(f"ring mouth {2 * rim:.2f} mm, ball {2 * BALL_R:.2f} mm")

    # hangs straight: the hole above the middle of the weight
    hole = hang_hole().bounding_box()
    hx, hy = (hole[0] + hole[3]) / 2, (hole[1] + hole[4]) / 2
    v, t = plate.from_manifold(whole + seated)
    a, b, c = v[t].transpose(1, 0, 2)
    w = np.einsum("ij,ij->i", a, np.cross(b, c))
    com = ((a + b + c) / 4 * w[:, None]).sum(0) / w.sum()
    edge = np.vstack([np.linspace(q, r, 8) for poly in flame_section().to_polygons()
                      for q, r in zip(poly, np.roll(poly, -1, 0))])
    print(f"hole {2 * HANG_R:.1f} mm, wall {np.hypot(*(edge - (hx, hy)).T).min() - HANG_R:.2f} mm, "
          f"{hy - com[1]:.0f} mm above the weight, hangs "
          f"{np.degrees(np.arctan2(hx - com[0], hy - com[1])):.1f} deg off straight")

    # on the plate: close together round its middle. The pin lies down, its layers along it: standing
    # it would snap between two of them
    top, left = body.bounding_box()[4], body.bounding_box()[3] + SPACE
    cap_r, low = cap.bounding_box()[3], top - 2 * cap.bounding_box()[3] - SPACE - BALL_R
    sun_parts = {"ring cap": cap_down.translate((left + cap_r, top - cap_r, 0)),
                 "sun half 1": half.translate((left + BALL_R, low, 0)),
                 "sun half 2": half.translate((left + 3 * BALL_R + SPACE, low, 0)),
                 "sun pin": peg_flat.translate((left + 2 * cap_r + SPACE + PIN_R, top - cap_r, 0))}
    plates = {"soyombo_ball": {"soyombo_ball": body, **sun_parts},
              "soyombo_ball_body": {"soyombo_ball": body},
              "soyombo_ball_sun": sun_parts}
    for file, pieces in plates.items():
        placed_at = plate.place_on_bed([[plate.from_manifold(m)] for m in pieces.values()])
        plate.write_3mf(dict(zip(pieces, placed_at)), out / f"{file}.3mf")
        ms = list(pieces.values())
        apart_by = min((m.min_gap(q, 20) for i, m in enumerate(ms) for q in ms[i + 1:]), default=0)
        lo, hi = plate.bbox([m for model in placed_at for m in model])
        print(f"{file}.3mf: x {lo[0]:.0f} to {hi[0]:.0f}, y {lo[1]:.0f} to {hi[1]:.0f} mm, "
              f"pieces {apart_by:.1f} mm apart or more")

    # picture: front, tilted with the ball turned, cut open through a lug, pulled apart
    blue, deep, gold, dark = (62, 88, 158), (48, 68, 126), (214, 160, 52), (120, 88, 52)
    sun, sun2 = (250, 204, 84), (242, 190, 66)      # the two halves, to see the ball turn

    def placed(*turn):
        return [(p.rotate(turn).translate(centre), c) for p, c in
                ((half, sun), (half.rotate((0, 180, 0)), sun2))]
    base = [(flame, blue), (moon, blue), (hoop, blue), (web, deep)]
    flat = [*base, (cap, gold)]
    inside = (peg.translate((0, 0, RING_H / 2 - PIN_L / 2)), dark)
    back = Manifold.cube((200, 100, 80)).translate((-100, 0, -40))
    cut = [(p.rotate((0, 0, TURN)) ^ back, c) for p, c in [*flat, *placed(0, 0, 0), inside]]
    cut = [(p, c) for p, c in cut if not p.is_empty()]
    apart = [*base, *((p.translate((0, 0, d)), c) for (p, c), d in
                      (((half.rotate((0, 180, 0)), sun2), 32), ((peg, dark), 30), ((half, sun), 50),
                       ((opened, gold), 72)))]
    views = [("front", render(flat + placed(0, 0, 0))),
             ("ball turned in the ring", render(flat + placed(50, 0, -15), tilt=58, turn=30)),
             ("cut through the sun, a lug on the right", render(cut, tilt=80, scale=19, centre=(0, 0, 4.5))),
             ("goes together, from the front", render(apart, tilt=62, scale=8, centre=(0, 5, 38)))]
    sheet = Image.new("RGB", (1800, 1920), (246, 243, 236))
    draw = ImageDraw.Draw(sheet)
    for i, (label, im) in enumerate(views):
        x, y = 900 * (i % 2), 960 * (i // 2)
        sheet.paste(im, (x, y + 60))
        draw.text((x + 450, y + 34), label, (60, 50, 40), anchor="mm", font_size=30)
    sheet.save(out / "soyombo_ball.png")


if __name__ == "__main__":
    main()
