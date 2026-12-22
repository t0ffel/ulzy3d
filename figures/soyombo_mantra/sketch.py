"""Sketch: a pocket prayer wheel. The Soyombo's sun is a dial; one turn of it, clockwise, brings the
next of the mantra's six syllables to the window over it, and holds it there for a third of the turn.
Each has its sound under it in Latin capitals.

An internal Geneva does it: a pin under the dial runs in the slots of a ring round it, which so
turns the same way; between steps the lock, a crescent beside the pin, stands in a hollow of the ring.
Four flat parts, put together by hand: wheel in the case, dial in the wheel, lid pressed on six pins.
All is worked out from the few numbers at the top.

Run by `make sketch FIG=soyombo_mantra`. Writes build/soyombo_mantra/sketch.png, .gif and .3mf.
Design: docs/superpowers/specs/2026-12-21-soyombo-mantra-design.md.
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from manifold3d import CrossSection, JoinType, Manifold, OpType
from PIL import Image

from ulzy3d import plate, printcheck, render
from ulzy3d.emblem import FLAME, SEGMENTS, disc, moon_circles, slab
from ulzy3d.limits import DEFAULT_LIMITS as LIMITS

sys.path.insert(0, str(Path(__file__).parent))
from letters import SYLLABLES, UNDER  # noqa: E402

NAME = "soyombo_mantra"
OUT = Path(__file__).resolve().parents[2] / "build" / NAME

# picked, mm; heights are whole layers
CENTRE = 15.0                       # dial's middle under the wheel's
PIN_R, SLOT_GAP, GAP, WALL = 1.5, LIMITS.turn_fit, 0.25, LIMITS.min_xy_wall
WHEEL_R, CASE_R, RIVET_R = 36.0, 42.0, 1.5
FLOOR, PLATE, LETTER, DOT = 1.2, 2.4, 0.6, 0.8      # the dots rub on the lid, not the letters
LID_GAP, LID, REBATE = 0.4, 2.8, 1.6
SUN_R, FLANGE, FLANGE_H, FLANGE_GAP, STANDS_OUT = 10.0, 1.2, 1.2, 0.2, 1.0
LETTER_H, LATIN_H, BETWEEN = 10.0, 3.4, 1.2         # Tibetan, the Latin under it, and between them
WINDOW_W, ROUND, BEVEL = 12.0, 0.5, 0.6             # the window, and what it leaves over and under
FLAME_SCALE, FLAME_IN, FLAME_H = 0.19, 4.0, 6.0
MOON_H = 0.8

# worked out
STEP = 60.0
CRANK = CENTRE * np.sin(np.radians(STEP / 2))
MOUTH = CENTRE * np.cos(np.radians(STEP / 2))       # radius the pin enters the slots at
SLOT = PIN_R + SLOT_GAP
LOCK_R = CRANK - SLOT - GAP - WALL
Z_WHEEL = FLOOR + PLATE
Z_LID = Z_WHEEL + DOT + LID_GAP
Z_REBATE = Z_LID + REBATE
Z_FLANGE = Z_REBATE - FLANGE_GAP - FLANGE_H         # the dial stands on the case's floor
TOP = Z_LID + LID
LOW = CENTRE + LOCK_R + GAP + 0.15 + ROUND          # how far out the Latin starts: past the hollows
LETTERS_AT = LOW + LATIN_H + BETWEEN + LETTER_H / 2
WINDOW_H = LATIN_H + BETWEEN + LETTER_H + 2 * ROUND
WINDOW_AT = LOW - ROUND + WINDOW_H / 2
SUN = (0.0, -CENTRE)


def around(s: CrossSection, n=6, start=0.0) -> CrossSection:
    return CrossSection.batch_boolean([s.rotate(start + k * 360 / n) for k in range(n)], OpType.Add)


def at(r, x=0.0, y=0.0) -> CrossSection:
    return CrossSection.circle(r, SEGMENTS).translate((x, y))


def raised(s: CrossSection, z0, z1) -> Manifold:
    return s.extrude(z1 - z0).translate((0, 0, z0))


def wheel_turn(q) -> float:
    """Deg the wheel has turned, clockwise, for a dial turned q deg clockwise from the middle of a rest."""
    half = STEP / 2
    p = np.radians(np.clip(q % 360 - 180, -90 - half, 90 + half))
    s = np.sin(np.radians(half))
    return float(STEP * (q // 360) + half + np.degrees(np.arctan2(s * np.sin(p), 1 + s * np.cos(p))))


# ------------------------------------------------------------------ outlines; the dial below the middle

def wheel_outline() -> CrossSection:
    slot = (CrossSection.square((CENTRE + CRANK - MOUTH + 3, 2 * SLOT)).translate((MOUTH - 3, -SLOT))
            + at(SLOT, CENTRE + CRANK))
    return at(WHEEL_R) - at(MOUTH + GAP) - around(at(LOCK_R + GAP, CENTRE), start=30) - around(slot)


def to_dial(s: CrossSection, q) -> CrossSection:
    """What stands still, as seen from the dial turned q deg clockwise."""
    return s.translate((0, CENTRE)).rotate(q)


def lock_outline(wheel: CrossSection) -> CrossSection:
    """About the dial's middle: a disc less all that the wheel sweeps, and the gap."""
    grown, lock = wheel.offset(GAP, JoinType.Round, 2, 32), at(LOCK_R)
    for q in np.arange(60, 301, 1.0):
        lock -= to_dial(grown.rotate(-wheel_turn(q)), q)
    return max(lock.decompose(), key=lambda p: p.area())


def letters() -> CrossSection:
    placed = [(s.place(*s.on_ring(LETTER_H / 2)).translate((0, LETTERS_AT))
               + u.place(*u.on_ring(LATIN_H / 2)).translate((0, LOW + LATIN_H / 2))).rotate(STEP * k)
              for k, (s, u) in enumerate(zip(SYLLABLES, UNDER, strict=True))]
    return CrossSection.batch_boolean(placed, OpType.Add)


def window(more=0.0) -> CrossSection:
    w, h = WINDOW_W + 2 * more, WINDOW_H + 2 * more
    return CrossSection.square((w, h)).translate((-w / 2, WINDOW_AT - h / 2))


def rivets(r) -> CrossSection:
    return around(at(r, (WHEEL_R + GAP + CASE_R) / 2))


# ------------------------------------------------------------------ parts, each a dict of what has its own colour

def build() -> dict[str, dict[str, Manifold]]:
    outline = wheel_outline()
    y = CASE_R + 62 * FLAME_SCALE - FLAME_IN
    cord = FLAME.spot("cord", FLAME_SCALE, (0, y))
    flame = slab(FLAME.place(FLAME_SCALE, (0, y)), FLAME_H, 0.6)
    flame -= Manifold.cylinder(20, LIMITS.cord_hole / 2, -1, 48).translate((*map(float, cord), -1))
    flame -= raised(at(CASE_R + 0.2), Z_LID, 20) + raised(at(CASE_R - 0.05), -1, Z_LID)
    case = (raised(at(CASE_R), 0, FLOOR) + raised(at(CASE_R) - at(WHEEL_R + GAP), 0, Z_LID)
            + raised(rivets(RIVET_R), 0, TOP))
    wheel = raised(outline, FLOOR, Z_WHEEL)
    dots = around(at(1.2, WHEEL_R - 3.5))
    # the dial about its own middle; at rest the pin is above it, inside the wheel
    pin = at(PIN_R, 0, CRANK)
    rays = around(CrossSection.square((0.8, 2.2)).translate((-0.4, 6.9)), 12)
    knob = (raised(lock_outline(outline) + pin, FLOOR, Z_FLANGE + 0.1)
            + raised(at(SUN_R + FLANGE), Z_FLANGE, Z_FLANGE + FLANGE_H)
            + slab(at(SUN_R), TOP + STANDS_OUT - Z_FLANGE, 0.4).translate((0, 0, Z_FLANGE))
            - raised(rays, TOP + STANDS_OUT - 0.6, 20)
            - Manifold.cylinder(3, 0, 3, 48).translate((0, 4, TOP + STANDS_OUT - 3 + 0.01)))
    lid = raised(at(CASE_R) - at(SUN_R + GAP, *SUN) - window() - rivets(RIVET_R + LIMITS.push_fit), Z_LID, TOP)
    lid -= raised(at(SUN_R + FLANGE + GAP, *SUN), Z_LID - 1, Z_REBATE)
    for k in range(int(BEVEL / 0.1)):
        lid -= raised(window(BEVEL - 0.1 * k), TOP - 0.1 * (k + 1), 20)
    (oy, r), (iy, _) = moon_circles(SUN_R)
    moon = disc(oy - CENTRE, r) - disc(iy - CENTRE, r)
    return {"case": {"case": case, "flame": flame},
            "wheel": {"wheel": wheel, "letters": raised(letters(), Z_WHEEL, Z_WHEEL + LETTER),
                      "dots": raised(dots, Z_WHEEL, Z_WHEEL + DOT)},
            "dial": {"dial": knob.translate((*SUN, 0))},
            "lid": {"lid": lid, "moon": slab(moon, MOON_H, 0.3).translate((0, 0, TOP))}}


def whole(part: dict[str, Manifold]) -> Manifold:
    return Manifold.batch_boolean(list(part.values()), OpType.Add)


def dial_at(m: Manifold, q) -> Manifold:
    return m.translate((0, CENTRE, 0)).rotate((0, 0, -q)).translate((*SUN, 0))


def posed(parts, q):
    """The dial turned q deg clockwise, the wheel with it."""
    out = {k: dict(p) for k, p in parts.items()}
    out["wheel"] = {k: m.rotate((0, 0, -wheel_turn(q))) for k, m in parts["wheel"].items()}
    out["dial"] = {k: dial_at(m, q) for k, m in parts["dial"].items()}
    return out


def as_printed(parts) -> dict[str, Manifold]:
    """Side by side on the bed, the dial on its face."""
    s = {k: whole(p) for k, p in parts.items()}
    s["dial"] = s["dial"].rotate((180, 0, 0))
    out, x = {}, 0.0
    for k, m in s.items():
        b = m.bounding_box()
        out[k] = m.translate((x - b[0], -(b[1] + b[4]) / 2, -b[2]))
        x += b[3] - b[0] + 5
    return out


# ------------------------------------------------------------------ does it work?

def hits(a, b) -> bool:
    return (a ^ b).volume() > 1e-3


def report(parts):
    s = {k: whole(p) for k, p in parts.items()}
    print(f"crank {CRANK:.2f}, lock radius {LOCK_R:.2f}, {lock_outline(wheel_outline()).area():.1f} mm^2; "
          f"lid {Z_LID:.1f} to {TOP:.1f}, dial from {Z_FLANGE:.1f}")
    print("pieces per part:", {k: len(m.decompose()) for k, m in s.items()})
    names = list(s)
    jams = {(a, b) for q in np.arange(-360, 361, 5) for t in [{k: whole(p) for k, p in posed(parts, q).items()}]
            for i, a in enumerate(names) for b in names[i + 1:] if hits(t[a], t[b])}
    print("a turn either way:", f"JAMS {jams}" if jams else "clear, all parts")
    loose = [next((d for d in np.arange(0.1, 10, 0.1)
                   if hits(dial_at(s["dial"], q), s["wheel"].rotate((0, 0, way * d)))), None)
             for q in range(-55, 56, 11) for way in (1, -1)]
    print("held at rest:", "NOT" if None in loose else f"within {max(loose):.1f} deg")
    lifts = [next((d for d in np.arange(0.1, 3, 0.1) if hits(s["lid"], s[k].translate((0, 0, d)))), None)
             for k in ("wheel", "dial")]
    print("wheel and dial lift by, mm:", [None if d is None else round(float(d), 1) for d in lifts])
    print("lid goes on:", "clear" if not any(hits(s["lid"].translate((0, 0, d)), whole({k: s[k] for k in names[:3]}))
                                              for d in np.arange(0, 6, 0.25)) else "HITS")
    seen = letters() ^ window(5)
    left = (seen - window()).area()
    all_, line = letters(), 0.42
    wide = all_.offset(-line / 2, JoinType.Round, 2, 32).offset(line / 2 + 0.01, JoinType.Round, 2, 32)
    print(f"letters: {(all_ - wide).area() / all_.area():.1%} thinner than a line, "
          f"{(all_ - wheel_outline()).area():.2f} mm^2 off the wheel")
    print(f"first syllable outside the window: {left:.2f} mm^2")
    for k, m in as_printed(parts).items():
        p = plate.from_manifold(m)
        bad = printcheck.problems(printcheck.mesh_overhangs(p) + printcheck.floating(p))
        print(f"{k}: {'prints without supports' if not bad else [str(b) for b in bad]}")
    b = whole(s).bounding_box()
    print(f"size {b[3] - b[0]:.1f} x {b[4] - b[1]:.1f} x {b[5] - b[2]:.1f} mm")


COLOUR = {"case": (52, 96, 168), "flame": (232, 150, 40), "wheel": (240, 228, 200), "letters": (178, 38, 30),
          "dots": (178, 38, 30), "dial": (214, 60, 44), "lid": (70, 120, 196), "moon": (240, 232, 210)}


def shot(parts, tilt=0, size=800) -> Image.Image:
    flat = [(k, m) for p in parts.values() for k, m in p.items()]
    return render.picture([plate.from_manifold(m) for _, m in flat], size=size, tilt=tilt,
                          colours=[COLOUR[k] for k, _ in flat])


def lifted(parts) -> dict[str, dict[str, Manifold]]:
    return {n: {k: m.translate((0, 0, 32.0 * i)) for k, m in p.items()} for i, (n, p) in enumerate(parts.items())}


def row(shots) -> Image.Image:
    sheet = Image.new("RGB", (sum(s.width for s in shots), max(s.height for s in shots)), render.PAPER)
    x = 0
    for s in shots:
        sheet.paste(s, (x, (sheet.height - s.height) // 2))
        x += s.width
    return sheet


def main():
    parts = build()
    report(parts)
    OUT.mkdir(parents=True, exist_ok=True)

    def open_(q):
        return {k: p for k, p in posed(parts, q).items() if k != "lid"}
    row([shot(parts), shot(open_(150)), shot(lifted(parts), 62)]).save(OUT / "sketch.png")
    # one turn, a syllable, the lid on and off
    with ThreadPoolExecutor(4) as pool:
        frames = list(pool.map(lambda q: row([shot(posed(parts, q), size=360), shot(open_(q), size=360)]),
                               range(0, 360, 15)))
    frames[0].save(OUT / "sketch.gif", save_all=True, append_images=frames[1:], duration=110, loop=0)
    flat = as_printed(parts)
    plate.export_3mf({NAME: [plate.from_manifold(m) for m in flat.values()]}, OUT / "sketch.3mf",
                     loose={NAME: list(flat)})
    print("wrote", OUT)


if __name__ == "__main__":
    main()
