"""Sketch: the gyroscopic Soyombo. The sun is three rings, one inside the other, each turning on two
pins square to the last one's, the middle left open. Prints flat and in place, in one
go: nothing to put together, unlike soyombo_ball.

Every ring is a slice of a ball, outside and inside, so it turns right over within the next at the
same gap all the way. The pins are 45 deg cones in conical sockets: they print lying down without
supports. All is worked out from the few numbers at the top.

Run by `make sketch FIG=soyombo_gyro`. Writes build/soyombo_gyro/sketch.png and .3mf. The model is
`model.py`; this stays as the first draft.
"""
from itertools import combinations
from pathlib import Path

import numpy as np
from manifold3d import CrossSection, Manifold
from PIL import Image

from ulzy3d import plate, printcheck, render
from ulzy3d.emblem import FLAME, MOON, RAYS, SEGMENTS, disc, slab
from ulzy3d.joints.lathe import lathe
from ulzy3d.limits import DEFAULT_LIMITS as LIMITS
from ulzy3d.relief import along, ridge, rounded

NAME = "soyombo_gyro"
OUT = Path(__file__).resolve().parents[2] / "build" / NAME

# picked
RING_R = 22.0           # the fixed hoop, outside: sizes flame, moon and rays
HEIGHT = 10.0           # of hoop and rings
RINGS = 3               # that turn
SKIN = 1.6              # what is left of a ring behind a socket: 1.2 is the least that prints
EDGE = 1.6              # the innermost ring's wall at its edges: it holds no socket, so can be thinner
PIN = 2.0               # a pin's cone: how far it stands out, and its radius at the foot
PIN_GAP = 0.3           # square to the cone's face
SPARE = 0.1             # the rings' gap over the pins' play, so that only the pins ever touch
EDGE_H, SLOPE = 3.8, 0.75       # moon and flame, as on soyombo_ball
RAYS_H, BRIDGE_H = 4.0, 3.0
MOON_BRIDGE, FLAME_BRIDGE = 16.0, 8.0

# worked out
PLAY = PIN_GAP * np.sqrt(2)     # how far a 45 deg cone moves, along its axis or across it
GAP = PLAY + SPARE              # between the balls' faces
WALL = PIN + PLAY - GAP + SKIN      # a socket's depth and what is left behind it
FOOT = LIMITS.elephant_foot
MID = HEIGHT / 2
CAVITIES = [RING_R - WALL - k * (WALL + GAP) for k in range(RINGS)]
BALLS = [c - GAP for c in CAVITIES]
BORE = np.sqrt(BALLS[-1] ** 2 - MID ** 2) - EDGE    # the open middle's radius: straight, so it prints


def ball(r, foot) -> Manifold:
    """A ball's slice, HEIGHT high about the origin, its edge on the bed set back by `foot`
    (out for a cavity, as a negative one)."""
    low = np.arcsin(-MID / r)
    side = [(r * np.cos(t), r * np.sin(t)) for t in np.linspace(low, -low, 65)]
    z = side[0][1] + abs(foot)
    side = [(side[0][0] - foot, -MID), (np.sqrt(r * r - z * z), z), *(p for p in side if p[1] > z)]
    return lathe([(0, -MID), *side, (0, MID)], SEGMENTS)


def cones(r, axis, gap=0.0) -> Manifold:
    """Two cones, their feet on the ball of radius r, points outward; `gap` wider all round."""
    foot, tall, sunk = PIN, PIN + gap * np.sqrt(2), 1.0
    cone = Manifold.cylinder(tall + sunk, foot + gap * np.sqrt(2) + sunk, 0, 64).translate((0, 0, r - sunk))
    out = cone.rotate((0, 90, 0))
    both = out + out.rotate((0, 0, 180))
    return both if axis == "x" else both.rotate((0, 0, 90))


def axis_of(k) -> str:
    """The pins of the k-th from outside; the first upright, as it hangs."""
    return "yx"[k % 2]


def mechanism() -> list[Manifold]:
    """Hoop and rings, about the origin."""
    hoop = Manifold.cylinder(HEIGHT, RING_R, RING_R, SEGMENTS).translate((0, 0, -MID))
    parts = [hoop, *(ball(r, FOOT) for r in BALLS)]
    parts[-1] -= (Manifold.cylinder(2 * HEIGHT, BORE, BORE, SEGMENTS).translate((0, 0, -HEIGHT))
                  + Manifold.cylinder(2 * FOOT, BORE + 2 * FOOT, BORE, SEGMENTS).translate((0, 0, -MID - FOOT)))
    for k, r in enumerate(BALLS):
        axis = axis_of(k)
        parts[k] = parts[k] - ball_cavity(CAVITIES[k]) - cones(r, axis, PIN_GAP)
        parts[k + 1] = parts[k + 1] + cones(r, axis)
    return parts


def ball_cavity(r) -> Manifold:
    """Open above and below."""
    over = Manifold.cylinder(1, (r * r - MID * MID) ** 0.5, -1, SEGMENTS)
    return ball(r, -FOOT) + over.translate((0, 0, MID)) + over.translate((0, 0, -MID - 1))


def body(hoop) -> Manifold:
    flame_on, moon_on = FLAME.on_ring(RING_R, 1.0, "foot"), MOON.on_ring(RING_R, 1.0, "cradle")
    tip = LIMITS.min_xy_wall / 2
    flame = ridge(along(rounded(FLAME.place(*flame_on), tip)), EDGE_H, SLOPE)
    moon = ridge(along(rounded(MOON.place(*moon_on), tip)), EDGE_H, SLOPE)
    x, y = FLAME.spot("cord", *flame_on)
    r = LIMITS.cord_hole / 2
    flame -= Manifold.cylinder(40, r, r, 48).translate((x, y, -1))
    inside = disc(0, RING_R - 0.5)
    rays = slab(RAYS.place(*RAYS.on_ring(RING_R)) - inside, RAYS_H, 0.4)
    far_m, far_f = RING_R + MOON.gap("cradle", RING_R) + 1.5, RING_R + FLAME.gap("foot", RING_R) + 4
    bridges = (CrossSection.square((MOON_BRIDGE, far_m)).translate((-MOON_BRIDGE / 2, -far_m))
               + CrossSection.square((FLAME_BRIDGE, far_f)).translate((-FLAME_BRIDGE / 2, 0)) - inside)
    return hoop.translate((0, 0, MID)) + flame + moon + rays + bridges.extrude(BRIDGE_H)


def posed(parts, angles) -> list[Manifold]:
    """Each turned `angles[k]` deg on its own pins, carrying all inside it. About the origin."""
    turned, frame = [parts[0]], np.eye(3)
    for k, (m, deg) in enumerate(zip(parts[1:], angles, strict=True)):
        c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
        frame = frame @ (np.array([[1, 0, 0], [0, c, -s], [0, s, c]]) if axis_of(k) == "x"
                         else np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]))
        turned.append(m.transform(np.c_[frame, np.zeros(3)]))
    return turned


# ------------------------------------------------------------------ does it work?

def hits(a, b) -> bool:
    return (a ^ b).volume() > 1e-3


def report(parts, whole):
    print(f"walls {WALL:.2f}, open middle {2 * BORE:.1f} across, gap {GAP:.2f}, balls' radii {[round(float(r), 1) for r in BALLS]}")
    for k, (outer, inner) in enumerate(zip(parts, parts[1:])):
        axis = np.array([1, 0, 0] if axis_of(k) == "x" else [0, 1, 0])
        stuck = [d for d in range(0, 360, 5)
                 if hits(outer, inner.rotate(tuple(float(x) for x in axis * d)))]
        # pushed any way, what stops it: with pins and sockets, and by the balls alone
        bare_in, bare_out = inner - cones(BALLS[k], axis_of(k)).scale((1.001,) * 3), outer
        plays, pins_first = [], True
        for way in np.vstack([np.eye(3), -np.eye(3)]):
            s = next((s for s in np.arange(0.02, 3, 0.02) if hits(outer, inner.translate(tuple(way * s)))), None)
            plays.append(s)
            pins_first &= s is not None and not hits(bare_out, bare_in.translate(tuple(way * s)))
        print(f"joint {k + 1}: least gap {outer.min_gap(inner, 2):.2f}, turns "
              f"{'freely' if not stuck else f'NOT at {stuck}'}, play x y z -x -y -z "
              f"{[None if p is None else round(float(p), 2) for p in plays]}, "
              f"{'pins touch first' if pins_first else 'WALLS TOUCH FIRST'}")
    names = list(whole)
    print("overlaps:", [(a, b) for a, b in combinations(names, 2) if hits(whole[a], whole[b])] or "none")
    print("pieces per part:", {n: len(m.decompose()) for n, m in whole.items()})
    for n, m in whole.items():
        p = plate.from_manifold(m)
        bad = printcheck.problems(printcheck.mesh_overhangs(p) + printcheck.floating(p))
        print(f"{n}: {'prints without supports' if not bad else bad}")
    x0, y0, z0, x1, y1, z1 = np.array([m.bounding_box() for m in whole.values()]).T
    print(f"size {x1.max() - x0.min():.0f} x {y1.max() - y0.min():.0f} x {z1.max() - z0.min():.1f} mm")


GOLD, SILVER, STEEL, FIRE = (226, 170, 60), (196, 206, 220), (120, 140, 170), (232, 92, 40)


def main():
    parts = mechanism()
    names = ["body", *(f"ring{k + 1}" for k in range(RINGS))]
    fixed = body(parts[0])

    def at(angles):
        return {n: fixed if n == "body" else m.translate((0, 0, MID))
                for n, m in zip(names, posed(parts, angles))}
    flat = at([0] * RINGS)
    report(parts, flat)

    colours = [GOLD, *([SILVER, STEEL] * RINGS)[:RINGS - 1], FIRE]
    # cut from top to bottom through the first and third pins, seen from the side
    half = Manifold.cylinder(60, RING_R, RING_R, 96) ^ Manifold.cube((50, 100, 60)).translate((-50, -50, 0))
    section = {n: (m ^ half).rotate((0, 0, -90)).rotate((-90, 0, 0))
               for n, m in flat.items()}
    shots = [render.picture([plate.from_manifold(m) for m in s.values()], size=800, tilt=t, colours=colours)
             for s, t in ((flat, 0), (at([35, 40, 30][:RINGS]), 40),
                          (section, 0))]
    sheet = Image.new("RGB", (sum(s.width for s in shots), max(s.height for s in shots)), render.PAPER)
    x = 0
    for s in shots:
        sheet.paste(s, (x, (sheet.height - s.height) // 2))
        x += s.width
    OUT.mkdir(parents=True, exist_ok=True)
    sheet.save(OUT / "sketch.png")
    plate.export_3mf({NAME: [plate.from_manifold(m) for m in flat.values()]}, OUT / "sketch.3mf")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
