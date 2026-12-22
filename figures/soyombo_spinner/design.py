"""The Soyombo spinner as a design: its variables, the rules it must meet, and what each rests on.

Nothing is searched: what is not picked has a formula. A name says its unit: _mm, _deg; without
one it is a plain number.
"""
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from ulzy3d.design import (Constraint, Design, Measure, calc, choice, choose, derived, limit, minimize)
from ulzy3d.design.rules import prints
from ulzy3d.emblem import SEGMENTS
from ulzy3d.flat import rules as flat, solids
from ulzy3d.flat.drawings import DRAWINGS, Drawings
from ulzy3d.joints import CagedRollerBearing
from ulzy3d.limits import DEFAULT_LIMITS

from .figure import SoyomboSpinner

NAME = "soyombo_spinner"

LIMITS = DEFAULT_LIMITS
LEAST_HOLD = 1.5        # mm, rollers' ends over the rails: half as much again as came loose


# ------------------------------------------------------------------ formulas

def bar_left(sun_r, wall, gap, roller_r, cage_gap, count) -> float:
    """What two neighbouring rollers' ends leave between them, less the gap to either."""
    pitch = sun_r - wall - gap - roller_r
    return float(2 * pitch * np.sin(np.pi / count) - 2 * (roller_r + cage_gap))


# ------------------------------------------------------------------ the piece

def _bearing(env) -> CagedRollerBearing:
    return CagedRollerBearing(
        height=env["bearing_height_mm"], n_rollers=int(env["roller_count"]),
        r_mid=env["roller_waist_mm"], r_end=env["roller_radius_mm"], end=env["roller_end_mm"],
        gap=env["roller_gap_mm"], lip=env["rail_lip_mm"], cage_gap=env["cage_gap_mm"],
        swell=env["cage_swell_mm"], ring=env["cage_ring_mm"], bar=env["cage_bar_mm"],
        wall=env["race_wall_mm"], foot=env["elephant_foot"], max_lean=env["most_lean_deg"],
        segments=SEGMENTS)


def _builder(draw: Drawings):
    """The solids are made when first asked for: the sections' checks need only the outlines."""
    def build(d, env) -> SoyomboSpinner:
        o = solids.outlines(draw, env)
        return SoyomboSpinner(_bearing(env), o, lambda: solids.flame(draw, env, o) + solids.moon(env, o))
    return build


# ------------------------------------------------------------------ what the rules measure

def _whole(env, b) -> list[str]:
    return [f"{k} = {env[k]:g}" for k in ("roller_count", "engraving_layers") if env[k] % 1]


def _turns(env, b) -> list[str]:
    return [e for j in b.joints() for e in j.check_mechanics(LIMITS)]


# ------------------------------------------------------------------ the design

def design(*, choices: Mapping[str, float] = {}, draw: Drawings = DRAWINGS) -> Design:
    """`choices`: other values for what is picked, by name; `draw`: other drawings."""

    # ---- PHYSICAL LIMITS: print, material, hand; not ours to choose ------------------------
    given = {
        "layer": limit(LIMITS, "layer", "mm", "as sliced"),
        "min_gap": limit(LIMITS, "min_gap", "mm", "least between smooth walls"),
        "min_xy_wall": limit(LIMITS, "min_xy_wall", "mm", "three beads"),
        "load_z_wall": limit(LIMITS, "load_z_wall", "mm", "a level skin that bears a load"),
        "elephant_foot": limit(LIMITS, "elephant_foot", "mm", "the first layers stand back this far "
                                                              "along the bearing's gaps"),
        "cord_hole": limit(LIMITS, "cord_hole", "mm", "across, at the drop's round end"),
    }
    layer = given["layer"]

    # ---- YOURS: decided on purpose, free to change -----------------------------------------
    looks = {
        "sun_radius_mm": choice(23.3, "mm", "the outer race; the emblem is sized from it"),
        "bearing_height_mm": choice(8.0, "mm", "races and rollers"),
        **flat.looks(),
    }
    feel = {
        "roller_count": choice(14, "", "the sun's rays; whole. Without a cage they were 18", step=1),
        "roller_radius_mm": choice(2.985, "mm", "at the rollers' ends"),
        "roller_step_mm": choice(1.4, "mm", "how much slimmer they are at the waist, where the "
                                            "races' rails run: it holds the races together, and "
                                            "the rollers upright. Printed with 1.1, they felt "
                                            "about to fall out"),
        "roller_gap_mm": choice(0.3, "mm", "roller to race"),
        "cage_gap_mm": choice(0.25, "mm", "roller to the cage's bars: what lets a roller lean"),
    }

    # ---- SETTLED: picked, and any of a range would do --------------------------------------
    settled = {
        "roller_end_mm": choice(1.6, "mm", "height of either straight end of a roller"),
        "race_wall_mm": choice(2.16, "mm", "of either race, where thinnest"),
        "cage_swell_mm": choice(1.0, "mm", "how far the cage's bars reach into the rollers' waists, "
                                           "which keep the cage in"),
        "cage_ring_mm": choice(0.8, "mm", "thickness of the ring the bars hang from, over the rollers"),
        "most_lean_deg": choice(5.0, "deg", "a roller may lean along the ring. With no cage they "
                                            "leaned 11, and at 2 the ring can lock"),
        **flat.settled(),
    }

    # ---- WORKED OUT ------------------------------------------------------------------------
    sun_r, roller_r, gap = looks["sun_radius_mm"], feel["roller_radius_mm"], feel["roller_gap_mm"]
    bearing = {
        "roller_waist_mm": derived(roller_r - feel["roller_step_mm"], "mm", "radius there"),
        "cage_bar_mm": derived(calc(bar_left, sun_r, settled["race_wall_mm"], gap, roller_r,
                                    feel["cage_gap_mm"], feel["roller_count"]), "mm",
                               "the cage's bars, where thinnest: what the rollers leave of the ring"),
        "rail_lip_mm": derived(2 * layer, "mm", "empty above and below whatever overhangs flat, or it "
                                                "fuses"),
    }
    emblem = flat.worked_out(draw, given, {**looks, **settled})
    sections = {
        "Yours: size and looks": looks, "Yours: feel": feel, "Settled": settled,
        "Worked out: bearing": bearing, "Worked out: emblem": emblem, "Limits": given,
    }
    # each after those it is worked out from
    v = {**given, **{k: x for title, group in sections.items() if title != "Limits"
                     for k, x in group.items()}}

    choose(NAME, v, choices)

    # ---- RULES -----------------------------------------------------------------------------
    emblem_rules = flat.rules(draw, given, emblem)
    physical = [
        Constraint("bearing invariants", "section", lambda env, b: b.bearing.check_invariants(LIMITS),
                   "the bearing's walls, gaps and steps within the print limits, and its rollers "
                   "slim enough at the waist to catch"),
        (bearing["cage_bar_mm"] >= given["min_xy_wall"]).named("bars thick enough").because(
            "more or fatter rollers leave the cage no bars between them"),
        Constraint("prints without supports", "mesh", prints(LIMITS), "slopes, shelves and islands"),
    ]
    evidence = [
        (Measure("races hold the rollers", "section", lambda env, b: b.bearing.hold) >= LEAST_HOLD).because(
            "measured with the inner race slid aside: the first print, 0.96 mm, came apart, the "
            "next, 0.97, felt about to"),
    ]
    works = [
        Constraint("whole numbers", "algebra", _whole, "no half rollers, no half layers"),
        Constraint("bearing works", "mesh", _turns,
                   "it turns, its rollers and cage stay in, the rollers upright, and the races hold "
                   "each other"),
    ]
    cons = [c.on(basis) for basis, rules in (
        *emblem_rules.items(), ("physical", physical), ("evidence", evidence),
        ("function", works)) for c in rules]
    return Design(NAME, v, minimize(settled["race_wall_mm"]), _builder(draw), cons,
                  lock_file=Path(__file__).with_name("solved.lock"),
                  drawn={**draw.hashes(), "joint": repr(CagedRollerBearing()), "segments": SEGMENTS},
                  limits=LIMITS, sections={k: tuple(g) for k, g in sections.items()})


DESIGN = design()
