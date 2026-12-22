"""The Soyombo spinner as a design: its variables, the rules it must meet, and what each rests on.

Nothing is searched: what is not picked has a formula. A name says its unit: _mm, _deg; without
one it is a plain number.
"""
from collections.abc import Callable, Mapping
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np
from manifold3d import CrossSection, JoinType, Manifold

from ulzy3d import plate
from ulzy3d.design import (Constraint, Design, Measure, calc, choice, choose, derived, limit, minimize)
from ulzy3d.design.rules import prints
from ulzy3d.emblem import SEGMENTS, disc, slab
from ulzy3d.joints import CagedRollerBearing
from ulzy3d.limits import DEFAULT_LIMITS

from . import connectors, parts
from .drawings import DRAWINGS, Drawings
from .figure import Outlines, SoyomboSpinner

NAME = "soyombo_spinner"

LIMITS = DEFAULT_LIMITS
LINE = 0.42             # mm, a line of plastic as sliced
SLIVER = 0.15           # mm^2, of a wedge's tip between two grooves, too thin to print: let pass
GROOVE = 0.6            # mm, an engraved line at least: narrower, it closes up
LICK_SPARE = 0.05       # mm, more than a line of plastic round a lick's end
LEAST_HOLD = 1.5        # mm, rollers' ends over the rails: half as much again as came loose
MOST_OFF = 0.3          # mm, centre of mass to the axis
MOON_OFF = 1 / 720      # of its area, how far the moon of circles may differ from the drawing

# what moon and flame weigh depends on
WEIGHS = ("sun_radius_mm", "flat_thickness_mm", "flame_distance_mm", "edge_bevel_mm",
          "cord_height_in_flame", "cord_bevel_mm", "cord_hole", "min_xy_wall", "small_flame_size", "small_flame_drop",
          "lick_width_mm", "lick_end_mm", "engraving_depth_mm", "web_height_mm")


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


def _licks(draw: Drawings, env) -> list[np.ndarray]:
    """Their lines: each ends where a line of plastic and LICK_SPARE are left round its end, inside
    the bevel; the middle one begins a wall over the cord's hole."""
    end, scale = env["lick_end_mm"], env["flame_scale"]
    tip, up = parts.EYE_TIP
    clear = end / 2 + env["edge_bevel_mm"] + LINE + LICK_SPARE
    over = up + tip + env["cord_bevel_mm"] + env["min_xy_wall"] + end / 2
    return parts.licks(draw.flame, clear=clear / scale,
                       above=env["cord_height_in_flame"] + over / scale)


def _outlines(draw: Drawings, env, scroll: CrossSection | None = None) -> Outlines:
    """`scroll`: where it is made already; the flame's scale does not change it."""
    sun_r, scale = env["sun_radius_mm"], env["flame_scale"]
    y = parts.bulb_y(draw.flame, sun_r, env["flame_distance_mm"], scale)
    flame = parts.flame_section(draw.flame, scale, y)
    return Outlines(
        flame=flame, moon=parts.moon_section(sun_r),
        flame_ornament=parts.flame_ornament(
            flame, scale, y, _licks(draw, env), size=env["small_flame_size"], drop=env["small_flame_drop"],
            width=env["lick_width_mm"], end=env["lick_end_mm"]),
        scroll=scroll or parts.bent(draw.moon_scroll.on_strip(), sun_r),
        eye=parts.eye_section(y + env["cord_height_in_flame"] * scale, env["cord_hole"] / 2),
        clouds=(connectors.cloud(draw.flame_cloud, sun_r), connectors.cloud(draw.moon_cloud, sun_r)))


def _flame(draw: Drawings, env, o: Outlines) -> Manifold:
    """With its hole, its ornament and its web."""
    h, depth, scale = env["flat_thickness_mm"], env["engraving_depth_mm"], env["flame_scale"]
    y = parts.bulb_y(draw.flame, env["sun_radius_mm"], env["flame_distance_mm"], scale)
    hole = parts.eyelet(y + env["cord_height_in_flame"] * scale, env["cord_hole"] / 2,
                        env["cord_bevel_mm"], h)
    flat = slab(o.flame, h, env["edge_bevel_mm"]) - hole
    return parts.engrave(flat, o.flame_ornament, h, depth) + o.clouds[0].solid(env["web_height_mm"], depth)


def _moon(env, o: Outlines) -> Manifold:
    """With its ornament and its web."""
    h, depth = env["flat_thickness_mm"], env["engraving_depth_mm"]
    flat = slab(o.moon, h, env["edge_bevel_mm"])
    return parts.engrave(flat, o.scroll, h, depth) + o.clouds[1].solid(env["web_height_mm"], depth)


def _builder(draw: Drawings):
    """The solids are made when first asked for: the sections' checks need only the outlines."""
    def build(d, env) -> SoyomboSpinner:
        o = _outlines(draw, env)
        return SoyomboSpinner(_bearing(env), o, lambda: _flame(draw, env, o) + _moon(env, o))
    return build


def _moment(m: Manifold) -> tuple[float, float]:
    """(volume, volume times how far up its centre is)."""
    part = plate.from_manifold(m)
    mass = plate.volume(part)
    return mass, float(mass * plate.centre_of_mass(part)[1])


def _off_race(o: Outlines, env) -> Outlines:
    """The webs only as far as they stand out of the race."""
    race = disc(0, env["sun_radius_mm"])
    return replace(o, clouds=tuple(replace(c, web=c.web - race) for c in o.clouds))


def _balance(draw: Drawings, names: tuple[str, ...]) -> Callable[..., float]:
    """The flame's scale of the numbers `names`: the moon's moment about the sun is the flame's.
    The race has none, being round, so it is left out, and what of the webs lies in it."""
    @lru_cache(maxsize=None)            # rules and room ask again and again
    def scale(*values: float) -> float:
        env = dict(zip(names, values))
        near = 0.0087 * env["sun_radius_mm"]        # as today's emblem is; it only starts there
        outlines = _outlines(draw, {**env, "flame_scale": near})
        moons = _moment(_moon(env, _off_race(outlines, env)))

        def offset(s: float) -> float:
            with_s = {**env, "flame_scale": s}
            flame = _flame(draw, with_s, _off_race(_outlines(draw, with_s, outlines.scroll), env))
            mass, its = _moment(flame)
            return (its + moons[1]) / (mass + moons[0])
        return parts.balanced_scale(offset, (near, 1.01 * near))
    return scale


# ------------------------------------------------------------------ what the rules measure

def _whole(env, b) -> list[str]:
    return [f"{k} = {env[k]:g}" for k in ("roller_count", "engraving_layers") if env[k] % 1]


def _moon_as_drawn(draw: Drawings):
    def rule(env, b) -> list[str]:
        r = env["sun_radius_mm"]
        made, drawn = parts.moon_section(r), draw.moon.place(*draw.moon.on_ring(r))
        off = ((made - drawn).area() + (drawn - made).area()) / made.area()
        return [f"{100 * off:.2g}% of it differ"] if off > MOON_OFF else []
    return rule


def _cord_wall(env, b) -> float:
    """From the hole's bevel to the flame's, or to what is engraved; below 0 where it breaks out."""
    o = b.outlines
    x0, y0, x1, y1 = (o.flame + o.eye).bounds()
    around = CrossSection.square((x1 - x0 + 40, y1 - y0 + 40)).translate((x0 - 20, y0 - 20))
    rest = around - o.flame.offset(-env["edge_bevel_mm"]) + o.flame_ornament
    return o.eye.extrude(1).min_gap(rest.extrude(1), 20.0) - env["cord_bevel_mm"]


def _engraved(b):
    o = b.outlines
    return (("moon", o.moon, o.scroll), ("flame", o.flame, o.flame_ornament))


def _rim(env, b) -> list[str]:
    errs = []
    for name, outline, ornament in _engraved(b):
        out = (ornament - outline.offset(-env["edge_bevel_mm"] - LINE)).area()
        if out > 1e-6:
            errs.append(f"{out:.3g} mm^2 of the {name}'s ornament less than a line from the bevel")
    return errs


def _slivers(env, b) -> list[str]:
    """What stands between the grooves, but for the tips of the wedges where two part."""
    errs = []
    for name, outline, ornament in _engraved(b):
        front = outline.offset(-env["edge_bevel_mm"]) - ornament
        printed = front.offset(-LINE / 2, JoinType.Round).offset(LINE / 2 + 0.01, JoinType.Round)
        near = ornament.offset(2 * LINE, JoinType.Round)      # not the horns' own points
        worst = max((c.area() for c in ((front - printed) ^ near).decompose()), default=0.0)
        if worst >= SLIVER:
            errs.append(f"{worst:.2g} mm^2 too thin to print on the {name}'s front")
    return errs


def _hairlines(env, b) -> list[str]:
    """Not of the small flame, which has points on purpose."""
    o, errs = b.outlines, []
    for name, cut in (("scroll", o.scroll), ("clouds' curls", o.clouds[0].curls + o.clouds[1].curls)):
        wide = cut.offset(-GROOVE / 2, JoinType.Round).offset(GROOVE / 2 + 0.01, JoinType.Round)
        worst = max((c.area() for c in (cut - wide).decompose()), default=0.0)
        if worst >= SLIVER:
            errs.append(f"{worst:.2g} mm^2 of the {name} narrower than {GROOVE:g} mm")
    return errs


def _narrowest(env, b) -> float:
    wide = connectors.widths(b.outlines.web, env["sun_radius_mm"])
    if len(wide) < 2:                   # one to the flame, one to the moon
        return 0.0
    o = b.outlines
    return min(*wide, connectors.grip(o.clouds[0].web, o.flame), connectors.grip(o.clouds[1].web, o.moon))


def _islands(env, b) -> list[str]:
    body, h = b.solids()["body"], env["web_height_mm"]
    n = len(body.slice(h + 0.1).decompose())
    return [] if n == 3 else [f"{n} islands over the webs, not flame, race and moon"]


def _joined(env, b) -> list[str]:
    n = len(b.solids()["body"].decompose())
    return [] if n == 1 else [f"body in {n} pieces"]


def _off_axis(env, b) -> float:
    return float(np.hypot(*plate.centre_of_mass(plate.from_manifold(b.solids()["body"]))[:2]))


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
        "flat_thickness_mm": choice(6.0, "mm", "flame and moon: lower than the bearing"),
        "bearing_height_mm": choice(8.0, "mm", "races and rollers"),
        "flame_distance_mm": choice(1.5, "mm", "the flame's bulb to the outer race"),
        "edge_bevel_mm": choice(0.6, "mm", "along the front edges of flame and moon; also the "
                                           "radius of their points"),
        "engraving_layers": choice(4, "", "how deep all ornament is; whole", step=1),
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
        "cord_height_in_flame": choice(50.0, "", "flame units over the bulb's centre: where the "
                                                 "middle tongue is widest"),
        "cord_bevel_mm": choice(0.4, "mm", "at both ends of the hole, to spare the cord"),
        "small_flame_size": choice(0.36, "", "the engraved one, times the flame"),
        "small_flame_drop": choice(30.0, "", "flame units its bulb's centre is under the flame's"),
        "lick_width_mm": choice(1.2, "mm", "the grooves up the tongues, where widest"),
        "lick_end_mm": choice(0.6, "mm", "and at their ends"),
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
    emblem = {
        "engraving_depth_mm": derived(looks["engraving_layers"] * layer, "mm", "of all ornament"),
        "web_height_mm": derived(looks["flat_thickness_mm"] / 2, "mm", "from the bed: sunk below the "
                                                                       "front"),
    }
    weighs = {k: x for group in (looks, settled, emblem, given) for k, x in group.items()
              if k in WEIGHS}
    emblem["flame_scale"] = derived(calc(_balance(draw, tuple(weighs)), *weighs.values()), "",
                                    "mm to a flame unit: the flame balances the moon about the sun")
    sections = {
        "Yours: size and looks": looks, "Yours: feel": feel, "Settled": settled,
        "Worked out: bearing": bearing, "Worked out: emblem": emblem, "Limits": given,
    }
    # each after those it is worked out from
    v = {**given, **{k: x for title, group in sections.items() if title != "Limits"
                     for k, x in group.items()}}

    choose(NAME, v, choices)

    # ---- RULES -----------------------------------------------------------------------------
    wanted = [
        Constraint("apart on the front", "mesh", _islands, "as in the emblem, flame, sun and moon "
                                                           "stand apart over the webs"),
    ]
    physical = [
        Constraint("bearing invariants", "section", lambda env, b: b.bearing.check_invariants(LIMITS),
                   "the bearing's walls, gaps and steps within the print limits, and its rollers "
                   "slim enough at the waist to catch"),
        (Measure("wall round the cord", "section", _cord_wall) >= LIMITS.min_xy_wall).because(
            "it hangs by it; bevels aside, and clear of the ornament"),
        (bearing["cage_bar_mm"] >= given["min_xy_wall"]).named("bars thick enough").because(
            "more or fatter rollers leave the cage no bars between them"),
        Constraint("engraving leaves a rim", "section", _rim,
                   "a line of the front between the ornament and the bevel"),
        Constraint("engraving leaves no slivers", "section", _slivers,
                   "what stands between the grooves is wide enough to print"),
        Constraint("grooves wide enough", "section", _hairlines,
                   "those drawn: the scroll shrinks towards the horns"),
        (emblem["web_height_mm"] - emblem["engraving_depth_mm"] >= given["load_z_wall"]
         ).named("webs bear").because("under their own curls the webs still carry flame and moon"),
        (Measure("webs wide enough", "section", _narrowest) >= 5 * LIMITS.min_xy_wall).because(
            "just outside the race, and half a millimetre into flame and moon: a web that only touches "
            "them snaps off"),
        Constraint("prints without supports", "mesh", prints(LIMITS), "slopes, shelves and islands"),
    ]
    evidence = [
        (Measure("races hold the rollers", "section", lambda env, b: b.bearing.hold) >= LEAST_HOLD).because(
            "measured with the inner race slid aside: the first print, 0.96 mm, came apart, the "
            "next, 0.97, felt about to"),
    ]
    works = [
        Constraint("drawings keep what they must", "algebra",
                   lambda env, b: [e for d in draw.sources for e in d.check()],
                   "their marks, strips and engravings where others look for them"),
        Constraint("flame has three tongues", "algebra",
                   lambda env, b: [] if (n := parts.tongues(draw.flame)) == 3 else [f"{n}"],
                   "a lick runs up each, and the cord's hole is in the middle one"),
        Constraint("moon as drawn", "algebra", _moon_as_drawn(draw),
                   "it is made of two circles, as the scroll is bent round them; a moon redrawn "
                   "otherwise is not followed"),
        Constraint("whole numbers", "algebra", _whole, "no half rollers, no half layers"),
        Constraint("webs join", "mesh", _joined, "race, flame and moon are one body: each cloud is drawn long enough for its gap"),
        (Measure("balanced", "mesh", _off_axis) < MOST_OFF).because(
            "it spins about the sun, and hangs upright"),
        Constraint("bearing works", "mesh", _turns,
                   "it turns, its rollers and cage stay in, the rollers upright, and the races hold "
                   "each other"),
    ]
    cons = [c.on(basis) for basis, rules in (
        ("design", wanted), ("physical", physical), ("evidence", evidence),
        ("function", works)) for c in rules]
    return Design(NAME, v, minimize(settled["race_wall_mm"]), _builder(draw), cons,
                  lock_file=Path(__file__).with_name("solved.lock"),
                  drawn={**draw.hashes(), "joint": repr(CagedRollerBearing()), "segments": SEGMENTS},
                  limits=LIMITS, sections={k: tuple(g) for k, g in sections.items()})


DESIGN = design()
