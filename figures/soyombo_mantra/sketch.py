"""Sketch: a pocket prayer wheel. The Soyombo's sun is a dial; one turn of it, clockwise, brings the
next of the mantra's six syllables to the window over it, and holds it there for a third of the turn.
Each has its sound under it in Latin capitals.

An internal Geneva does it: a pin under the dial runs in the slots of a ring round it, which so
turns the same way; between steps the lock, a crescent beside the pin, stands in a hollow of the ring.
Four flat parts, put together by hand: wheel in the case, dial in the wheel, lid over it, turned clockwise
under the case's rim till it clicks, as the ball's cap does. Turning the dial clockwise tightens it.

It turns one way only. Three springy fingers in the wheel's rim trail behind it and drop into notches of
the case, six of them, one a syllable: that clicks as a syllable lands, and stops the wheel turning back.
So the lid stays shut too: to open it, turn the dial on, clockwise, while turning the lid back.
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
from ulzy3d.joints.lathe import lathe
from ulzy3d.limits import DEFAULT_LIMITS as LIMITS

sys.path.insert(0, str(Path(__file__).parent))
from letters import SYLLABLES, UNDER  # noqa: E402

NAME = "soyombo_mantra"
OUT = Path(__file__).resolve().parents[2] / "build" / NAME

# picked, mm; heights are whole layers
CENTRE = 15.0                       # dial's middle under the wheel's
PIN_R, SLOT_GAP, GAP, WALL = 1.5, LIMITS.turn_fit, 0.2, LIMITS.min_xy_wall
SLOT_SPARE = 0.6                    # the slots are longer than the pin reaches
RAIL, RAIL_H, RAIL_GAP = 1.5, 0.8, 0.2              # the wheel runs on this, not on its rim
RIM_GAP = 0.5
FLOOR, PLATE, LETTER, DOT = 1.2, 2.4, 0.6, 0.8      # the dots rub on the lid, not the letters
LID_GAP, LID = 0.4, 2.8
SUN_R, FLANGE, FLANGE_LOW, DIAL_GAP, STANDS_OUT = 12.0, 1.2, 0.2, 0.2, 3.0
SCALLOPS, PIT_R, PIT_AT = 12, 3.8, 6.0              # round the dial's edge; for the fingertip
LETTER_H, LATIN_H, BETWEEN = 10.4, 3.4, 1.0         # Tibetan, lowest to highest; the Latin; between them
ROUND, BEVEL = 0.8, 1.2                             # what the window leaves round them; its edge
LEDGE, LUG, LUG_LOW, LID_FIT = 1.5, 1.2, 0.4, 0.2   # lid on the wall; its lugs under the rim, 45 deg on top
LUG_DEG, ENTRY_DEG, TURN_DEG, BITE = 16.0, 19.0, 24.0, 0.12     # they squeeze past a bump by the bite
FINGERS, NOTCHES, FINGER = 3, 6, 4 * 0.42             # the ratchet; the fingers' thickness, whole lines
FINGER_DEG, TOOTH_DEG = 34.0, 4.5                   # root to tip, and of that the tooth's slope
CATCH, NOTCH_GAP, SLACK_DEG = 0.8, 0.25, 2.0        # how far it stands in its notch; what it may turn back
FLAME_SCALE, FLAME_IN = 0.19, 4.0
MOON_H = 0.8

# worked out
STEP = 60.0
CRANK = CENTRE * np.sin(np.radians(STEP / 2))
MOUTH = CENTRE * np.cos(np.radians(STEP / 2))       # radius the pin enters the slots at
SLOT = PIN_R + SLOT_GAP
SLOT_END = CENTRE + CRANK + SLOT_SPARE              # middle of its round end
LOCK_R = CRANK - SLOT - GAP - WALL
RAIL_R = SLOT_END + SLOT + 0.8 + RAIL_GAP           # inside
Z_WHEEL = FLOOR + PLATE
Z_LID = Z_WHEEL + DOT + LID_GAP
Z_FLANGE = Z_LID + 0.2                              # the dial stands on the case's floor
Z_CONE = Z_FLANGE + FLANGE_LOW + FLANGE             # where its 45 deg shoulder ends
TOP = Z_LID + LID
SUN = (0.0, -CENTRE)
LOW = CENTRE + LOCK_R + GAP + 0.4 + ROUND           # how far out the Latin starts: past the hollows
LETTERS_AT = LOW + LATIN_H + BETWEEN + LETTER_H / 2
WINDOW_W = max(s.place(*s.on_ring(h / 2)).bounds()[2] * 2 for a, h in ((SYLLABLES, LETTER_H), (UNDER, LATIN_H))
               for s in a) + 2 * ROUND
WINDOW_H = LATIN_H + BETWEEN + LETTER_H + 2 * ROUND
WINDOW_AT = LOW - ROUND + WINDOW_H / 2
WHEEL_R = float(np.ceil(10 * np.hypot(WINDOW_W / 2, WINDOW_AT + WINDOW_H / 2) + 4) / 10)    # past its corners
WALL_R = WHEEL_R + RIM_GAP
LID_R = WALL_R + LEDGE
BEND = CATCH + 0.1                  # of a finger's tip, to pass from notch to notch
CASE_R = LID_R + LID_FIT + LUG + 0.25 + WALL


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
    slot = (CrossSection.square((SLOT_END - MOUTH + 3, 2 * SLOT)).translate((MOUTH - 3, -SLOT))
            + at(SLOT, SLOT_END))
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


def polar(r, deg) -> np.ndarray:
    a = np.radians(deg)
    return np.c_[r * np.cos(a), r * np.sin(a)]


def rim(outline: CrossSection, bend=0.0) -> CrossSection:
    """The wheel's outline with its fingers, their tips `bend` in: bent as beams held at the root. They
    lie between syllables; the wheel turns clockwise, tips behind."""
    a0, a1 = -FINGER_DEG / 2, FINGER_DEG / 2
    deg = np.linspace(a0, a1, 60)
    u = (deg - a0) / FINGER_DEG
    out = WHEEL_R - bend * (3 * u ** 2 - u ** 3) / 2
    tooth = (RIM_GAP + CATCH) * np.clip((deg - a1) / TOOTH_DEG + 1, 0, 1)
    finger = CrossSection([np.vstack([polar(out + tooth, deg), polar(out - FINGER, deg)[::-1]])])
    room = np.linspace(a0, a1 + 2, 60)
    back = WHEEL_R - FINGER - BEND - 0.3
    cut = CrossSection([np.vstack([polar(WHEEL_R + 3, room), polar(back, room)[::-1]])])
    cut = cut.offset(-0.6, JoinType.Round, 2, 32).offset(0.6, JoinType.Round, 2, 32)        # no sharp root
    return outline - around(cut, FINGERS) + around(finger, FINGERS)


def notches() -> CrossSection:
    """In the case's wall: a slope to ride out by, clockwise, and a face that stops the tip."""
    a1, deep = FINGER_DEG / 2, WALL_R + CATCH + NOTCH_GAP
    face = a1 + SLACK_DEG
    deg = np.array([a1 - TOOTH_DEG - 1, a1 - 0.5, face])
    return around(CrossSection([np.vstack([polar(np.array([WALL_R - 0.1, deep, deep]), deg),
                                           polar(WALL_R - 1, face)])]), NOTCHES)


def bend_at(turn) -> float | None:
    """How far the fingers must bend with the wheel turned `turn` deg clockwise from a rest."""
    wall = at(CASE_R) - at(WALL_R) - notches()
    return next((float(b) for b in np.arange(0, BEND + 0.01, 0.05)
                 if (wall ^ rim(at(WHEEL_R), b).rotate(-turn)).area() < 1e-3), None)


def letters() -> CrossSection:
    placed = [(s.place(*s.on_ring(LETTER_H / 2)).translate((0, LETTERS_AT))
               + u.place(*u.on_ring(LATIN_H / 2)).translate((0, LOW + LATIN_H / 2))).rotate(STEP * k)
              for k, (s, u) in enumerate(zip(SYLLABLES, UNDER, strict=True))]
    return CrossSection.batch_boolean(placed, OpType.Add)


def window(more=0.0) -> CrossSection:
    w, h, r = WINDOW_W + 2 * more, WINDOW_H + 2 * more, 0.6 + max(more, 0)
    return CrossSection.square((w - 2 * r, h - 2 * r)).translate((r - w / 2, WINDOW_AT + r - h / 2)).offset(
        r, JoinType.Round, 2, 48)


def sector(deg0, deg1) -> CrossSection:
    a = np.radians(np.linspace(deg0, deg1, 24))
    return CrossSection([np.vstack([[0, 0], 99 * np.c_[np.cos(a), np.sin(a)]])])


# ------------------------------------------------------------------ parts, each a dict of what has its own colour

LUGS_AT = 30.0                  # their middles, once closed: 30, 150, 270 deg


def lug(out, up=0.0) -> Manifold:
    """All round: what stands out from the lid's edge, `out` more to the side, its slope `up` higher."""
    r, z = LID_R + LUG + out, Z_LID + LUG_LOW + up
    return lathe([(LID_R - 2, Z_LID), (r, Z_LID), (r, z), (LID_R - 2, z + r - LID_R + 2)], SEGMENTS)


def thirds(deg0, deg1) -> CrossSection:
    return around(sector(LUGS_AT + deg0, LUGS_AT + deg1), 3)


def case_wall() -> Manifold:
    """With the way the lugs go: down a slot, then clockwise under the rim, past a bump, to a stop."""
    wall = raised(at(CASE_R) - at(LID_R + LID_FIT), Z_LID, TOP) + raised(at(CASE_R) - at(WALL_R) - notches(), 0, Z_LID)
    half, spare = LUG_DEG / 2, 0.4
    reach = LID_R + LUG + 0.25
    way = lug(0.25, 0.25) ^ raised(thirds(-half - spare, TURN_DEG + ENTRY_DEG / 2), Z_LID, TOP + 1)
    slot = raised(at(reach) ^ thirds(TURN_DEG - ENTRY_DEG / 2, TURN_DEG + ENTRY_DEG / 2), Z_LID, TOP + 1)
    return wall - way - slot + bumps()


def bumps() -> Manifold:
    ring, half = at(LID_R + LUG + 0.35) - at(LID_R + LUG - BITE), LUG_DEG / 2
    return raised(ring ^ thirds(half + 0.6, half + 2.6), Z_LID, Z_LID + LUG_LOW)


def dial() -> Manifold:
    """About its own middle; at rest the pin is above it, inside the wheel."""
    stem, top = lock_outline(wheel_outline()) + at(PIN_R, 0, CRANK), TOP + STANDS_OUT
    knob = lathe([(0, Z_FLANGE), (SUN_R + FLANGE, Z_FLANGE), (SUN_R + FLANGE, Z_FLANGE + FLANGE_LOW),
                  (SUN_R, Z_CONE), (SUN_R, top - 0.4), (SUN_R - 0.4, top), (0, top)], SEGMENTS)
    for k in range(SCALLOPS):
        a = 2 * np.pi * (k + 0.5) / SCALLOPS
        cut = (Manifold.cylinder(1, 1, 2, 48) + Manifold.cylinder(9, 2, 2, 48).translate((0, 0, 1)))
        knob -= cut.translate((13 * np.cos(a), 13 * np.sin(a), TOP + 0.4))
    knob -= Manifold.cylinder(PIT_R, 0, PIT_R, 64).translate((0, PIT_AT, top - PIT_R + 0.01))
    out = raised(stem, FLOOR, Z_FLANGE + 0.1) + knob
    for k in range(3):          # wider at the root, over the letters: where they would break
        out += raised(stem.offset(0.2 * (k + 1), JoinType.Round, 2, 32), Z_FLANGE - 0.6 + 0.2 * k, Z_FLANGE + 0.1)
    return out


def lid() -> Manifold:
    g = DIAL_GAP
    body = raised(at(LID_R), Z_LID, TOP) + (lug(0) ^ raised(thirds(-LUG_DEG / 2, LUG_DEG / 2), Z_LID, TOP))
    hole = lathe([(0, Z_LID - 1), (SUN_R + FLANGE + g, Z_LID - 1), (SUN_R + FLANGE + g, Z_FLANGE + FLANGE_LOW),
                  (SUN_R + g, Z_CONE), (SUN_R + g, TOP + 1), (0, TOP + 1)], SEGMENTS)
    body = body - hole.translate((*SUN, 0)) - raised(window(), 0, 20)
    for k in range(round(BEVEL / 0.1)):
        body -= raised(window(BEVEL - 0.1 * k), TOP - 0.1 * (k + 1), 20)
    return body


def build(bend=0.0) -> dict[str, dict[str, Manifold]]:
    """`bend`: of the wheel's fingers."""
    y = CASE_R + 62 * FLAME_SCALE - FLAME_IN
    cord = FLAME.spot("cord", FLAME_SCALE, (0, y))
    flame = slab(FLAME.place(FLAME_SCALE, (0, y)), TOP, 0.6)        # as high as the rim: no step
    flame -= Manifold.cylinder(20, LIMITS.cord_hole / 2, -1, 48).translate((*map(float, cord), -1))
    flame -= raised(at(CASE_R - 0.05), -1, 20)
    rail = at(RAIL_R + RAIL) - at(RAIL_R)
    case = raised(at(CASE_R), 0, FLOOR) + case_wall() + raised(rail, 0, FLOOR + RAIL_H)
    groove = at(RAIL_R + RAIL + RAIL_GAP) - at(RAIL_R - RAIL_GAP)
    wheel = raised(rim(wheel_outline(), bend), FLOOR, Z_WHEEL) - raised(groove, 0, FLOOR + RAIL_H + 0.2)
    dots = around(at(1.2, WHEEL_R - FINGER - BEND - 2.2))
    (oy, r), (iy, _) = moon_circles(SUN_R)
    moon = disc(oy - CENTRE, r) - disc(iy - CENTRE, r)
    return {"case": {"case": case, "flame": flame},
            "wheel": {"wheel": wheel, "letters": raised(letters(), Z_WHEEL, Z_WHEEL + LETTER),
                      "dots": raised(dots, Z_WHEEL, Z_WHEEL + DOT)},
            "dial": {"dial": dial().translate((*SUN, 0))},
            "lid": {"lid": lid(), "moon": slab(moon, MOON_H, 0.3).translate((0, 0, TOP))}}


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


def most_twist(shift=0.0) -> float:
    """Deg the resting wheel can be turned before the dial stops it, the two `shift` mm closer."""
    wheel, worst = wheel_outline(), 0.0
    stem = lock_outline(wheel) + at(PIN_R, 0, CRANK)
    for q in range(-58, 59, 4):
        d = stem.rotate(-q).translate((0, shift - CENTRE))
        for way in (1, -1):
            worst = max(worst, next((a for a in np.arange(0, 20, 0.1)
                                     if (d ^ wheel.rotate(way * a)).area() > 1e-4), 99.0))
    return float(worst)


def report(parts):
    s = {k: whole(p) for k, p in parts.items()}
    names, spin = list(s), lambda m, a: m.rotate((0, 0, float(a)))
    print(f"case radius {CASE_R:.2f}, wheel {WHEEL_R:.1f}, lid {LID_R:.1f}, rail from {RAIL_R:.2f}; "
          f"lock {lock_outline(wheel_outline()).area():.1f} mm^2; window {WINDOW_W:.1f} x {WINDOW_H:.1f}")
    print("pieces per part:", {k: len(m.decompose()) for k, m in s.items()})
    # clockwise only; between rests the fingers are bent
    bent = whole(build(BEND)["wheel"])
    jams = {(a, b) for q in np.arange(0, 361, 5)
            for t in [{**s, "wheel": spin(bent if wheel_turn(q) % STEP else s["wheel"], -wheel_turn(q)),
                       "dial": dial_at(s["dial"], q)}]
            for i, a in enumerate(names) for b in names[i + 1:] if (a, b) != ("case", "lid") and hits(t[a], t[b])}
    print("a turn clockwise:", f"JAMS {jams}" if jams else "clear, all parts")
    bends = {float(x): bend_at(x) for x in np.arange(0, STEP + 0.1, 1.0)}
    lever = np.radians(FINGER_DEG) * (WHEEL_R - FINGER / 2)
    push = 3000 * PLATE * FINGER ** 3 * BEND / (4 * lever ** 3)
    print(f"ratchet: {'JAMS' if None in bends.values() else 'passes'}, bends {max(b or 0 for b in bends.values()):.2f} mm, "
          f"at rest {bends[0.0]:.2f} and {bends[60.0]:.2f}, lands from {max(x for x, b in bends.items() if b) + 1:.0f} deg on; "
          f"strain {1.5 * FINGER * BEND / lever ** 2:.2%}, {push:.1f} N a finger")
    back = next(d for d in np.arange(0.1, 10, 0.1) if hits(s["case"], spin(s["wheel"], d)))
    print(f"turned back: stops after {back:.1f} deg")
    print(f"twist at rest: at most {most_twist():.1f} deg, {most_twist(RAIL_GAP + DIAL_GAP):.1f} with all play taken up")
    lifts = [next((d for d in np.arange(0.1, 3, 0.1) if hits(s["lid"], s[k].translate((0, 0, d)))), None)
             for k in ("wheel", "dial")]
    print("wheel and dial lift by, mm:", [None if d is None else round(float(d), 1) for d in lifts])

    # the lid: down with all inside, turned as one, then held
    case, lid_ = s["case"], s["lid"]
    down = [d for d in np.arange(0, 6, 0.25) if hits(case, spin(lid_, TURN_DEG).translate((0, 0, d)))]
    turning = [(float(a), (case ^ spin(lid_, a)).volume()) for a in np.arange(0, TURN_DEG + 0.1, 0.5)]
    touch = [a for a, v in turning if v > 1e-3]
    rubs = [a for a, _ in turning if hits(case - bumps(), spin(lid_, a))]
    carried = [a for a in np.arange(0, TURN_DEG + 1, 4) if hits(case, spin(bent + s["dial"], a))]
    # to open it the wheel stays, in its notches, and the dial turns on
    dial_for = {a: float(np.interp(a, [wheel_turn(q) for q in range(60, 301)], range(60, 301)))
                for a in np.arange(0, TURN_DEG + 1, 2)}
    opens = [a for a, q in dial_for.items() for d in [spin(dial_at(s["dial"], q), a)]
             if hits(d, s["wheel"]) or hits(d, case) or hits(d, spin(lid_, a))]
    alone = next(a for a in np.arange(back, 60, 0.5)
                 if hits(spin(s["dial"], a), spin(s["wheel"], back)))
    off = next((d for d in np.arange(0.05, 3, 0.05) if hits(case, lid_.translate((0, 0, d)))), None)
    stop = next((a for a in np.arange(0.1, 5, 0.1) if hits(case, spin(lid_, -a))), None)
    print(f"lid: goes down {'HITS' if down else 'clear'}, turns {'RUBBING' if rubs else 'clear but for the bumps'}, on them from "
          f"{touch[-1]:.1f} to {touch[0]:.1f} deg "
          f"(most {max(v for _, v in turning):.2f} mm^3), wheel and dial go with it {'HIT' if carried else 'clear'}, "
          f"shut lifts {off:.2f} mm, stops after {stop:.1f} deg; strain at the bumps {BITE / LID_R:.2%}")
    print(f"opening it: {'HITS' if opens else 'clear'} with the dial turned on {dial_for[TURN_DEG]:.0f} deg; without, "
          f"the ratchet stops it after {alone:.1f} deg, the bumps hold to {touch[-1]:.0f}")
    all_, line = letters(), 0.42
    wide = all_.offset(-line / 2, JoinType.Round, 2, 32).offset(line / 2 + 0.01, JoinType.Round, 2, 32)
    print(f"letters: {(all_ - wide).area() / all_.area():.1%} thinner than a line, "
          f"{(all_ - wheel_outline()).area():.2f} mm^2 off the wheel")
    first = all_ ^ window(3)
    print(f"in the window at rest: {(first - window()).area():.2f} mm^2 of the syllable hidden, "
          f"{(window() - wheel_outline()).area():.2f} mm^2 beside the wheel")
    for k, m in as_printed(parts).items():
        p = plate.from_manifold(m)
        bad = printcheck.problems(printcheck.mesh_overhangs(p) + printcheck.floating(p))
        print(f"{k}: {'prints without supports' if not bad else [str(b) for b in bad]}")
    b = whole(s).bounding_box()
    print(f"size {b[3] - b[0]:.1f} x {b[4] - b[1]:.1f} x {b[5] - b[2]:.1f} mm")


COLOUR = {"case": (52, 96, 168), "flame": (232, 150, 40), "wheel": (240, 228, 200), "letters": (178, 38, 30),
          "dots": (178, 38, 30), "dial": (214, 60, 44), "lid": (70, 120, 196), "moon": (240, 232, 210)}


def moving(parts, wheels, q):
    """`posed`, its fingers bent as the case makes them."""
    bend = bend_at(wheel_turn(q) % STEP)
    return posed({**parts, "wheel": min(wheels.items(), key=lambda w: abs(w[0] - bend))[1]}, q)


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

    wheels = {b: build(b)["wheel"] for b in (0.0, 0.3, 0.6, BEND)}

    def open_(q):
        return {k: p for k, p in moving(parts, wheels, q).items() if k != "lid"}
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
