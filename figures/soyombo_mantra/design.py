"""The prayer wheel as a design: its variables, the rules it must meet, and what each rests on.

Nothing is searched: what is not picked has a formula. It grows from the inside out: mechanism, then
the letters round it, then the case round them. A name says its unit: _mm, _deg; without one it is a
plain number.
"""
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from manifold3d import JoinType

from ulzy3d.design import Constraint, Design, Measure, calc, choice, choose, derived, limit, minimize
from ulzy3d.design.rules import hanging_tilt, prints, wall_round
from ulzy3d.drawings import Drawing, fingerprint
from ulzy3d.emblem import BULB, FLAME, SEGMENTS, disc, moon_circles
from ulzy3d.flat.solids import LINE
from ulzy3d.joints import GenevaRing
from ulzy3d.limits import DEFAULT_LIMITS
from ulzy3d.relief import along

from .figure import Outlines, Sizes, SoyomboMantra, Window
from .letters import SYLLABLES, UNDER

NAME = "soyombo_mantra"

LIMITS = DEFAULT_LIMITS
STEP = 360 / len(SYLLABLES)
THIN = 0.015            # part of the letters that may be thinner than a line: points and corners
SPECK = 0.01            # mm^2, that is none
MOST_TILT = 1.5         # deg off upright when hung: more is seen
FINGERTIP = 7.0         # mm, a hollow at least so wide takes the edge of one ...
PAD = 4.0               # ... and so high, its slope left out, holds it


@dataclass(frozen=True)
class Drawings:
    """What is drawn, so that any can be swapped."""
    syllables: tuple[Drawing, ...] = SYLLABLES
    under: tuple[Drawing, ...] = UNDER
    flame: Drawing = FLAME

    @property
    def sources(self) -> tuple[Drawing, ...]:
        return *self.syllables, *self.under, self.flame

    def hashes(self) -> dict[str, str]:
        """A short hash of each, for the lock: another if redrawn or its marks moved."""
        return {a.name: fingerprint(a.outline, *(np.r_[m.at, m.r] for _, m in sorted(a.marks.items())))
                for a in self.sources}


# ------------------------------------------------------------------ the piece

def _geneva(env) -> GenevaRing:
    return GenevaRing(
        n_slots=len(SYLLABLES), centre=env["dial_off_middle_mm"], pin_r=env["pin_radius_mm"],
        slot_gap=env["turn_fit"], gap=env["lock_gap_mm"], wall=env["min_xy_wall"], wheel_r=env["wheel_radius_mm"],
        floor=env["floor_mm"], plate=env["wheel_thickness_mm"], dot=env["dot_height_mm"], lid_gap=env["lid_gap_mm"],
        lid=env["lid_thickness_mm"], sun_r=env["sun_radius_mm"], stands_out=env["sun_stands_out_mm"],
        dial_gap=env["dial_gap_mm"], cone_gap=env["cone_gap_mm"], finger=env["finger_mm"],
        finger_deg=env["finger_deg"], catch=env["catch_mm"], slack_deg=env["slack_deg"], tab=env["tab_mm"],
        tab_deg=env["tab_deg"], snap=env["snap_mm"], segments=SEGMENTS)


def _outlines(draw: Drawings, env) -> Outlines:
    both, tall, low = [], env["letter_height_mm"], env["latin_height_mm"]
    for k, (s, u) in enumerate(zip(draw.syllables, draw.under, strict=True)):
        pair = (s.place(*s.on_ring(tall / 2)).translate((0, env["letters_from_middle_mm"]))
                + u.place(*u.on_ring(low / 2)).translate((0, env["latin_from_middle_mm"])))
        both.append(pair.rotate(STEP * k))
    down = env["dial_off_middle_mm"]
    (oy, r), (iy, _) = moon_circles(env["sun_radius_mm"])
    scale, y = env["flame_scale"], env["case_radius_mm"] + BULB * env["flame_scale"] - env["flame_overlap_mm"]
    return Outlines(
        syllables=tuple(both),
        window=Window(env["window_width_mm"], env["window_height_mm"], env["window_from_middle_mm"]),
        moon=disc(oy - down, r) - disc(iy - down, r),
        flame=draw.flame.place(scale, (0, y)), hang_at=draw.flame.spot("cord", scale, (0, y)))


def _builder(draw: Drawings):
    def build(d, env) -> SoyomboMantra:
        return SoyomboMantra(_geneva(env), _outlines(draw, env), Sizes(
            letter=env["letter_relief_mm"], moon=env["moon_relief_mm"], bevel=env["window_bevel_mm"],
            cord_r=env["cord_hole"] / 2, cord_bevel=env["cord_hole_bevel_mm"],
            scallops=int(env["scallops"]), scallop_r=env["scallop_radius_mm"],
            scallop_in=env["scallop_depth_mm"], scallop_round=env["lobe_round_mm"], pit_r=env["pit_radius_mm"], pit_at=env["pit_from_middle_mm"]))
    return build


# ------------------------------------------------------------------ what the rules measure

def _whole(env, b) -> list[str]:
    return [f"{k} = {env[k]:g}" for k in ("finger_lines", "tab_lines", "scallops") if env[k] % 1]


def _layers(env, b) -> list[str]:
    """Where a filament is changed, and every other level, is between two layers; one at least."""
    names = ("floor_mm", "wheel_thickness_mm", "dot_height_mm", "letter_relief_mm", "lid_gap_mm", "lid_thickness_mm",
             "moon_relief_mm")
    return [f"{k} = {env[k]:g}: no whole layers" for k in names
            if env[k] < env["layer"] - 1e-6 or abs(env[k] / env["layer"] - round(env[k] / env["layer"])) > 1e-6]


def _wide(draw: Drawings):
    def rule(env, b) -> list[str]:
        errs = []
        for a, high in [(a, env["letter_height_mm"]) for a in draw.syllables] + [
                (a, env["latin_height_mm"]) for a in draw.under]:
            s = a.place(*a.on_ring(high / 2))
            wide = s.offset(-LINE / 2, JoinType.Round, 2, 32).offset(LINE / 2 + 0.01, JoinType.Round, 2, 32)
            if (thin := (s - wide).area() / s.area()) > THIN:
                errs.append(f"{thin:.1%} of {a.name} thinner than a line, {LINE:g} mm")
        return errs
    return rule


def _in_window(env, b) -> list[str]:
    """Each, when it is its turn, and nothing else: no slot, hollow, rim, dot or neighbour."""
    g, o = b.geneva, b.outlines
    hole, errs = o.window.outline(), []
    for k, s in enumerate(o.syllables):
        here = s.rotate(-STEP * k)
        if (hidden := (here - hole.offset(-0.5, JoinType.Miter)).area()) > SPECK:
            errs.append(f"{hidden:.2f} mm^2 of syllable {k + 1} within 0.5 mm of the window's edge")
        if ((o.letters.rotate(-STEP * k) - here) ^ hole).area() > SPECK:
            errs.append(f"another shows beside syllable {k + 1}")
    if (bare := (hole - g.wheel_outline() + (hole ^ (g.finger_room() + g.dots()))).area()) > SPECK:
        errs.append(f"{bare:.2f} mm^2 of the window beside the wheel, or on a dot")
    return errs


def _on_lid(env, b) -> list[str]:
    """Window and moon, clear of the lid's edge, its tabs, the dial and each other."""
    g, o, errs = b.geneva, b.outlines, []
    lid = g.circle(g.lid_r) - g.tab_room() - disc(-g.centre, g.sun_r + g.dial_gap)
    window, bevelled = o.window.outline(), o.window.outline(env["window_bevel_mm"])
    for what, s, wall, of in (("window", window, LIMITS.min_xy_wall, lid),
                              ("window's bevel", bevelled, LIMITS.bead, lid),
                              ("moon", o.moon, LIMITS.bead, lid - bevelled)):
        if (over := (s.offset(wall, JoinType.Round, 2, 48) - of).area()) > SPECK:
            errs.append(f"{what} less than {wall:g} mm from an edge, {over:.2f} mm^2")
    return errs


def _aslant(env, b) -> float:
    """Deg off square at which the lid begins to hide the letters' lowest or highest edge."""
    g, bevel, spare = b.geneva, env["window_bevel_mm"], env["window_spare_mm"]
    deep = g.top - g.wheel_z - env["letter_relief_mm"]
    return float(np.degrees(min(np.arctan2(spare, deep - bevel), np.arctan2(spare + bevel, deep))))


def _cord_wall(env, b) -> float:
    """Where it is least, at the hole's bevel."""
    return wall_round(b.outlines.hang_at, along(b.outlines.flame), env["cord_hole"] / 2 + env["cord_hole_bevel_mm"])


def _cord_over_case(env, b) -> float:
    return float(b.outlines.hang_at[1]) - env["cord_hole"] / 2 - b.geneva.case_r


def _grip(env, b) -> list[str]:
    """Hollows that take a fingertip; the pit, inside the lobes, and what is left under it."""
    g, errs = b.geneva, []
    deep, r, sun = env["scallop_depth_mm"], env["scallop_radius_mm"], g.sun_r
    at = sun + r - deep
    wide = 2 * sun * np.sqrt(max(0.0, 1 - ((sun ** 2 + at ** 2 - r ** 2) / (2 * sun * at)) ** 2))
    if wide < FINGERTIP:
        errs.append(f"hollows {wide:.1f} mm wide < {FINGERTIP:g}: a fingertip does not get in")
    if (high := g.stands_out - 0.4 - deep - g.chamfer) < PAD - 1e-6:
        errs.append(f"hollows {high:.1f} mm high < {PAD:g}: no hold for a fingertip")
    pit = disc(env["pit_from_middle_mm"], env["pit_radius_mm"] + LIMITS.min_bed_contact)
    if (over := (pit - b.knob()).area()) > SPECK:
        errs.append(f"pit less than {LIMITS.min_bed_contact:g} mm from the dial's edge, {over:.2f} mm^2")
    skin = g.height - env["pit_radius_mm"] - g.shoulder_z
    if skin < LIMITS.min_xy_wall - 1e-6:
        errs.append(f"{skin:.2f} mm under the pit < {LIMITS.min_xy_wall:g}")
    return errs


def _flame_joined(env, b) -> list[str]:
    n = len(b.assembled()["case"].decompose())
    bite = (b.outlines.flame ^ b.geneva.circle(b.geneva.case_r)).bounds()
    wide = 0.0 if n != 1 else bite[2] - bite[0]
    return [] if wide >= 6.0 else [f"held over {wide:.1f} mm < 6"]


def _tilt(env, b) -> float:
    return hanging_tilt(b.assembled().values(), b.outlines.hang_at)


def _works(env, b) -> list[str]:
    return [e for j in b.joints() for e in j.check_mechanics(LIMITS)]


# ------------------------------------------------------------------ the design

def design(*, choices: Mapping[str, float] = {}, draw: Drawings = Drawings()) -> Design:
    """`choices`: other values for what is picked, by name; `draw`: other drawings."""

    def lock_radius(centre, pin, slot_gap, gap, wall) -> float:
        return GenevaRing(centre=centre, pin_r=pin, slot_gap=slot_gap, gap=gap, wall=wall).lock_r

    def widest(letter, latin) -> float:
        """Letters are as wide as they come; the window must take the widest."""
        def width(a: Drawing, high: float) -> float:
            x0, _, x1, _ = a.place(*a.on_ring(high / 2)).bounds()
            return 2 * max(-x0, x1)
        return max(*(width(a, letter) for a in draw.syllables), *(width(a, latin) for a in draw.under))

    def past_corners(width, height, middle, spare) -> float:
        """To the next 0.1 mm."""
        return float(np.ceil(10 * (np.hypot(width / 2, middle + height / 2) + spare) - 1e-6) / 10)

    def over_lag(centre, slot_gap, dial_gap) -> float:
        """To the next 0.1 deg."""
        return float(np.ceil(10 * GenevaRing(centre=centre, slot_gap=slot_gap, dial_gap=dial_gap).lag_deg) / 10)

    def case_radius(wheel, snap, wall) -> float:
        return GenevaRing(wheel_r=wheel, snap=snap, wall=wall).case_r

    # ---- PHYSICAL LIMITS: print, material, hand; not ours to choose ------------------------
    given = {
        "layer": limit(LIMITS, "layer", "mm", "as sliced"),
        "min_xy_wall": limit(LIMITS, "min_xy_wall", "mm", "three beads; the wheel between hollow and slot"),
        "turn_fit": limit(LIMITS, "turn_fit", "mm", "pin to slot, either side: turned by hand"),
        "cord_hole": limit(LIMITS, "cord_hole", "mm", "across; in the flame's middle tongue"),
    }

    # ---- YOURS: decided on purpose, free to change -----------------------------------------
    looks = {
        "letter_height_mm": choice(10.4, "mm", "from the lowest Tibetan sign to the highest, all six at one size. "
                                               "Each mm more makes the disc two wider"),
        "latin_height_mm": choice(3.4, "mm", "the capitals under them, for those who do not read Tibetan"),
        "sun_radius_mm": choice(12.0, "mm", "the dial; the moon is sized from it"),
        "flame_scale": choice(0.19, "", "mm per unit of the flame's drawing"),
        "letter_relief_mm": choice(0.6, "mm", "how far they stand out: raised, for a second colour, and as their lines "
                                              "are too thin to engrave", step=LIMITS.layer),
        "moon_relief_mm": choice(0.8, "mm", "how far it stands out", step=LIMITS.layer),
        "window_bevel_mm": choice(2.0, "mm", "of its edge, most of the lid's thickness: so the letters are read aslant "
                                             "too"),
        "scallops": choice(6, "", "hollows round the dial, so as many rays; thumb and two fingers take every other "
                                  "one. Whole", step=1),
    }
    feel = {
        "sun_stands_out_mm": choice(8.0, "mm", "over the lid: fingertips lie flat against its lobes. At 3 it was very "
                                              "hard to turn"),
        "pit_radius_mm": choice(3.8, "mm", "for a fingertip, 45 deg, as deep as it is wide"),
        "pit_from_middle_mm": choice(5.5, "mm", "the further out, the lighter it turns"),
        "finger_lines": choice(4, "", "how hard it clicks: thickness of the ratchet's fingers, in lines of plastic. "
                                      "3 is soft, 5 firm. Whole", step=1),
        "tab_lines": choice(4, "", "how hard the lid snaps: thickness of its tabs, in lines. Some 10 N to open; 5 "
                                   "takes 20, too much for a nail. Whole", step=1),
    }

    # ---- SETTLED: picked, and any of a range would do --------------------------------------
    settled = {
        "dial_off_middle_mm": choice(15.0, "mm", "the dial's middle under the wheel's; the pin runs at half of it"),
        "pin_radius_mm": choice(1.5, "mm", "thicker, it leaves less of the lock"),
        "lock_gap_mm": choice(0.2, "mm", "less, and it may rub; more, and the wheel rattles at rest"),
        "dial_gap_mm": choice(0.2, "mm", "round the dial, in the lid"),
        "cone_gap_mm": choice(0.3, "mm", "over its 45 deg shoulder, so 0.21 square to it"),
        "floor_mm": choice(1.2, "mm", "of the case", step=LIMITS.layer),
        "wheel_thickness_mm": choice(2.4, "mm", "a rail runs 0.8 deep in its back", step=LIMITS.layer),
        "dot_height_mm": choice(0.8, "mm", "more than the letters: the dots rub on the lid", step=LIMITS.layer),
        "lid_gap_mm": choice(0.4, "mm", "over the dots", step=LIMITS.layer),
        "lid_thickness_mm": choice(2.8, "mm", "takes the dial's shoulder from below", step=LIMITS.layer),
        "finger_deg": choice(34.0, "deg", "how long the ratchet's fingers are, between two syllables"),
        "catch_mm": choice(0.8, "mm", "how far their teeth stand in the notches"),
        "tab_deg": choice(28.0, "deg", "how long the lid's tabs are"),
        "snap_mm": choice(0.8, "mm", "how far their teeth stand out"),
        "line_gap_mm": choice(1.0, "mm", "between Tibetan and Latin"),
        "window_spare_mm": choice(0.8, "mm", "what the window leaves round the widest and the highest"),
        "scallop_radius_mm": choice(4.0, "mm", "of the hollows round the dial: about a fingertip's"),
        "scallop_depth_mm": choice(3.0, "mm", "how far they reach in: fingers push against the lobes, and need not "
                                              "squeeze"),
        "lobe_round_mm": choice(1.0, "mm", "of the corners between the hollows: they are pressed on"),
        "cord_hole_bevel_mm": choice(0.4, "mm", "both its edges: they would wear the cord"),
        "flame_overlap_mm": choice(4.0, "mm", "how far its bulb reaches into the case"),
    }

    # ---- WORKED OUT ------------------------------------------------------------------------
    s, k = settled, looks
    lock = derived(calc(lock_radius, s["dial_off_middle_mm"], s["pin_radius_mm"], given["turn_fit"], s["lock_gap_mm"],
                        given["min_xy_wall"]), "mm", "what pin, gaps and wall leave of the pin's way")
    low = derived(s["dial_off_middle_mm"] + lock + s["lock_gap_mm"] + 0.4 + s["window_spare_mm"], "mm",
                  "from the middle: past the wheel's hollows, which the window is not to show")
    latin = derived(low + k["latin_height_mm"] / 2, "mm", "middle of the Latin, from the wheel's")
    letters = derived(low + k["latin_height_mm"] + s["line_gap_mm"] + k["letter_height_mm"] / 2, "mm",
                      "middle of the Tibetan, from the wheel's")
    width = derived(calc(widest, k["letter_height_mm"], k["latin_height_mm"]) + 2 * s["window_spare_mm"], "mm",
                    "round the widest of them")
    height = derived(k["latin_height_mm"] + s["line_gap_mm"] + k["letter_height_mm"] + 2 * s["window_spare_mm"], "mm",
                     "round Tibetan and Latin")
    middle = derived(low - s["window_spare_mm"] + height / 2, "mm", "of the window, from the wheel's")
    wheel = derived(calc(past_corners, width, height, middle, 0.4), "mm",
                    "past the window's corners: its rim is not to be seen")
    worked = {
        "slack_deg": derived(calc(over_lag, s["dial_off_middle_mm"], given["turn_fit"], s["dial_gap_mm"]), "deg",
                             "the fingers rest so far past the notches' faces: more than the wheel may lag by its "
                             "play, or they would not land"),
        "finger_mm": derived(feel["finger_lines"] * LINE, "mm", "the ratchet's fingers"),
        "tab_mm": derived(feel["tab_lines"] * LINE, "mm", "the lid's tabs"),
        "lock_radius_mm": lock, "latin_low_edge_mm": low, "latin_from_middle_mm": latin,
        "letters_from_middle_mm": letters, "window_width_mm": width, "window_height_mm": height,
        "window_from_middle_mm": middle, "wheel_radius_mm": wheel,
        "case_radius_mm": derived(calc(case_radius, wheel, s["snap_mm"], given["min_xy_wall"]), "mm",
                                  "round the wheel, the lid's edge and its groove"),
    }
    sections = {"Yours: size and looks": looks, "Yours: feel": feel, "Settled": settled, "Worked out": worked,
                "Limits": given}
    # each after those it is worked out from
    v = {**given, **{n: x for title, group in sections.items() if title != "Limits" for n, x in group.items()}}
    choose(NAME, v, choices)

    # ---- RULES -----------------------------------------------------------------------------
    wanted = [
        Constraint("one syllable in the window", "section", _in_window, "whole, and nothing beside it, at each rest"),
        (Measure("read aslant", "section", _aslant) >= 25.0).because(
            "deg: held in the hand, it is seldom square to the eye"),
        (Measure("hangs upright", "mesh", _tilt) < MOST_TILT).because("by the cord's hole"),
        (looks["letter_relief_mm"] < settled["dot_height_mm"]).named("dots over letters").because(
            "they rub on the lid, so that the letters do not wear"),
    ]
    physical = [
        Constraint("whole layers", "algebra", _layers, "a filament is changed between two"),
        Constraint("geneva invariants", "section", lambda env, b: b.geneva.check_invariants(LIMITS),
                   "walls and gaps within the print limits; fingers and tabs that bend, but not too far"),
        Constraint("letters wide enough", "section", _wide(draw), "raised, a line of plastic is the least"),
        Constraint("window and moon on the lid", "section", _on_lid, "with a wall to its edge, tabs and dial"),
        (Measure("wall round the cord", "section", _cord_wall) >= LIMITS.min_xy_wall).because("it hangs by it"),
        (Measure("cord clear of the case", "section", _cord_over_case) >= 6.0).because("to pass it through"),
        (settled["line_gap_mm"] >= 2 * LINE).named("lines apart").because(
            "nearer, Tibetan and Latin would print as one"),
        (settled["scallop_depth_mm"] <= settled["scallop_radius_mm"]).named("scallops open out").because(
            "their floor is 45 deg, no undercut"),
        Constraint("dial's grip", "section", _grip, "fingertips fit the hollows; room round the pit, and plastic under it"),
        Constraint("prints without supports", "mesh", prints(LIMITS), "slopes, shelves and islands"),
    ]
    works = [
        Constraint("whole numbers", "algebra", _whole, "no half lines or scallops"),
        Constraint("drawings keep what they must", "algebra",
                   lambda env, b: [e for a in draw.sources for e in a.check()],
                   "their marks where others look for them"),
        Constraint("flame joined", "mesh", _flame_joined, "one piece with the case, over a good width"),
        Constraint("geneva works", "mesh", _works,
                   "it turns, rests, clicks, does not turn back, and the lid goes on and stays"),
    ]
    cons = [c.on(basis) for basis, rules in (
        ("design", wanted), ("physical", physical), ("function", works)) for c in rules]
    return Design(NAME, v, minimize(worked["case_radius_mm"]), _builder(draw), cons,
                  lock_file=Path(__file__).with_name("solved.lock"),
                  drawn={**draw.hashes(), "joint": repr(GenevaRing()), "segments": SEGMENTS},
                  limits=LIMITS, sections={n: tuple(g) for n, g in sections.items()})


DESIGN = design()
