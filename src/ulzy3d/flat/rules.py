"""The flat Soyombo in a design: its variables, and the rules it must meet, for any figure that has
it. The piece built must have `outlines` (solids.Outlines) and a solid `body`."""
import numpy as np
from manifold3d import CrossSection, JoinType

from .. import plate
from ..design import Constraint, Measure, calc, choice, derived
from ..limits import DEFAULT_LIMITS as LIMITS
from . import connectors, parts
from .drawings import Drawings
from .solids import LINE, balance

SLIVER = 0.15           # mm^2, of a wedge's tip between two grooves, too thin to print: let pass
GROOVE = 0.6            # mm, an engraved line at least: narrower, it closes up
MOST_OFF = 0.3          # mm, centre of mass to the axis
MOON_OFF = 1 / 720      # of its area, how far the moon of circles may differ from the drawing

# what moon and flame weigh depends on
WEIGHS = ("sun_radius_mm", "flat_thickness_mm", "flame_distance_mm", "edge_bevel_mm",
          "cord_height_in_flame", "cord_bevel_mm", "cord_hole", "min_xy_wall", "small_flame_size", "small_flame_drop",
          "lick_width_mm", "lick_end_mm", "engraving_depth_mm", "web_height_mm")


# ------------------------------------------------------------------ the variables

def looks() -> dict:
    """What is picked; the figure picks `sun_radius_mm` itself."""
    return {
        "flat_thickness_mm": choice(6.0, "mm", "flame and moon: lower than the bearing"),
        "flame_distance_mm": choice(1.5, "mm", "the flame's bulb to the sun's ring"),
        "edge_bevel_mm": choice(0.6, "mm", "along the front edges of flame and moon; also the "
                                           "radius of their points"),
        "engraving_layers": choice(4, "", "how deep all ornament is; whole", step=1),
    }


def settled() -> dict:
    """Picked too, and any of a range would do."""
    return {
        "cord_height_in_flame": choice(50.0, "", "flame units over the bulb's centre: where the "
                                                 "middle tongue is widest"),
        "cord_bevel_mm": choice(0.4, "mm", "at both ends of the hole, to spare the cord"),
        "small_flame_size": choice(0.36, "", "the engraved one, times the flame"),
        "small_flame_drop": choice(30.0, "", "flame units its bulb's centre is under the flame's"),
        "lick_width_mm": choice(1.2, "mm", "the grooves up the tongues, where widest"),
        "lick_end_mm": choice(0.6, "mm", "and at their ends"),
    }


def worked_out(draw: Drawings, given: dict, picked: dict) -> dict:
    """`given`: the limits; `picked`: looks, settled and `sun_radius_mm`."""
    emblem = {
        "engraving_depth_mm": derived(picked["engraving_layers"] * given["layer"], "mm", "of all ornament"),
        "web_height_mm": derived(picked["flat_thickness_mm"] / 2, "mm", "from the bed: sunk below the "
                                                                        "front"),
    }
    every = {**picked, **emblem, **given}
    emblem["flame_scale"] = derived(calc(balance(draw, WEIGHS), *(every[k] for k in WEIGHS)), "",
                                    "mm to a flame unit: the flame balances the moon about the sun")
    return emblem


# ------------------------------------------------------------------ what the rules measure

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


# ------------------------------------------------------------------ the rules

def rules(draw: Drawings, given: dict, emblem: dict) -> dict[str, list[Constraint]]:
    """By what they rest on."""
    return {
        "design": [
        Constraint("apart on the front", "mesh", _islands, "as in the emblem, flame, sun and moon "
                                                           "stand apart over the webs"),
        ],
        "physical": [
        (Measure("wall round the cord", "section", _cord_wall) >= LIMITS.min_xy_wall).because(
            "it hangs by it; bevels aside, and clear of the ornament"),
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
        ],
        "function": [
        Constraint("drawings keep what they must", "algebra",
                   lambda env, b: [e for d in draw.sources for e in d.check()],
                   "their marks, strips and engravings where others look for them"),
        Constraint("flame has three tongues", "algebra",
                   lambda env, b: [] if (n := parts.tongues(draw.flame)) == 3 else [f"{n}"],
                   "a lick runs up each, and the cord's hole is in the middle one"),
        Constraint("moon as drawn", "algebra", _moon_as_drawn(draw),
                   "it is made of two circles, as the scroll is bent round them; a moon redrawn "
                   "otherwise is not followed"),
        Constraint("webs join", "mesh", _joined, "race, flame and moon are one body: each cloud is drawn long enough for its gap"),
        (Measure("balanced", "mesh", _off_axis) < MOST_OFF).because(
            "it spins about the sun, and hangs upright"),
        ],
    }
