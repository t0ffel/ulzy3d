"""The ball Soyombo as a design: its variables, the rules it must meet, and what each rests on.

Nothing is searched: what is not picked has a formula. Ten numbers are yours (`Yours`), a few are
settled, the rest follow. A name says its unit: _mm, _deg; without one it is a plain number.
"""
from collections.abc import Mapping
from itertools import combinations
from pathlib import Path

import numpy as np

from ulzy3d import plate
from ulzy3d.design import Constraint, Design, Measure, calc, choice, derived, limit, minimize
from ulzy3d.emblem import SEGMENTS, slab
from ulzy3d.joints import BayonetSocket
from ulzy3d.joints.bayonet import height_to_hold
from ulzy3d.limits import DEFAULT_LIMITS
from ulzy3d.printcheck import check_piece
from ulzy3d.relief import along, ridge, to_edge, within

from . import parts
from .connectors import Bridges
from .drawings import DRAWINGS, Drawings
from .figure import BallSoyombo, Built

NAME = "soyombo_ball"

LIMITS = DEFAULT_LIMITS
JOINT = BayonetSocket()         # its defaults: lift, the teeth's number and angles, turn, click
STUCK_GAP = 0.2                 # mm, round the one printed sun that stuck
MOST_TILT = 1.5                 # deg off upright when hung: more is seen
TOL = 0.02                      # mm, tessellation allowed on what is measured on the solids
# mm over the play worked out, for `check_mechanics`: faces are flat and a touch counts from
# 0.001 mm^3 only, so the solids meet up to 0.009 mm late
LATE = 0.05
HIT = 1e-3                      # mm^3, overlap that counts


# ------------------------------------------------------------------ formulas

def sun_play(ball_r, gap, height, foot) -> float:
    return BayonetSocket(ball_r=ball_r, gap=gap, height=height, foot=foot).play


def whole_layers_up(height, layer) -> float:
    return np.ceil(height / layer - 1e-6) * layer       # less a hair, for rounding


def equal_skins(height, layer) -> float:
    """One of three over each other that fill `height`, to the nearest whole layer."""
    return np.round(height / 3 / layer) * layer


# ------------------------------------------------------------------ the piece

def _socket(env) -> BayonetSocket:
    floor = front = env["front_and_floor_mm"]
    return BayonetSocket(
        ball_r=env["sun_radius_mm"], gap=env["sun_gap_mm"], height=env["ring_height_mm"],
        wall=env["ring_wall_mm"], rim=env["ring_height_mm"] - front, floor=floor,
        collar=env["lock_walls_mm"], lug=env["tooth_reach_mm"],
        lug_top=floor + env["tooth_height_mm"], fit=env["turn_fit"], foot=env["elephant_foot"],
        bevel=env["edge_bevel_mm"], max_play=env["sun_in_out_play_mm"] + LATE, segments=SEGMENTS)


def _pin_deep(env) -> float:
    return env["pin_length_mm"] / 2 + env["pin_end_space_mm"]


def _builder(draw: Drawings):
    """The figure composed from the numbers. Its parts are made when first asked for: the
    sections' checks need only socket, outlines and bridges."""
    def build(d, env) -> BallSoyombo:
        socket, ring_r = _socket(env), env["ring_radius_mm"]
        edge, slope, bevel = env["relief_edge_height_mm"], env["relief_slope"], env["edge_bevel_mm"]
        moon = draw.moon(ring_r, env["moon_size"])
        x0, _, x1, _ = moon.bounds()
        outline = along(parts.rounded(draw.flame(ring_r, env["flame_size"]),
                                      env["tip_rounding_mm"]))
        hang_at = draw.cord(ring_r, env["flame_size"])
        bridges = Bridges(ring_r, env["moon_distance_mm"], env["flame_distance_mm"],
                          env["bridge_thickness_mm"], env["moon_bridge_width_mm"] / 2,
                          env["flame_bridge_width_mm"] / 2)

        def make() -> Built:
            rays = slab(draw.rays(ring_r), socket.height - socket.rim, bevel).translate((0, 0, socket.rim))
            hole = parts.hang_hole(hang_at, env["cord_hole"] / 2, bevel, outline, edge, slope,
                                   2 * socket.height)
            return Built(
                sun=parts.sun(socket.ball_r, socket.foot, env["pin_hole_radius_mm"],
                              env["pin_length_mm"], _pin_deep(env), env["push_fit"], draw.band,
                              env["meander_repeats"], env["meander_depth_mm"],
                              env["meander_wall_deg"]),
                ring=parts.ring(socket, rays, env["halo_radius_mm"], env["halo_depth_mm"]),
                moon=ridge(along(parts.rounded(moon, env["tip_rounding_mm"])), edge, slope),
                flame=ridge(outline, edge, slope) - hole,
                bridges=bridges)
        return BallSoyombo(socket, make, pin_l=env["pin_length_mm"], moon_d=x1 - x0,
                           flame_outline=outline, hang_at=hang_at, bridges=bridges)
    return build


# ------------------------------------------------------------------ what the rules measure

def _cord_wall(env, b) -> float:
    """From the hole's bevel to the flame's edge; below 0 where it breaks out."""
    at = np.array([b.hang_at])
    inside = 1 if within(at, b.flame_outline)[0] else -1
    return inside * float(to_edge(at, b.flame_outline)[0]) - env["cord_hole"] / 2 - env["edge_bevel_mm"]


def _tilt(env, b) -> float:
    """Deg off upright, hung by the cord's hole."""
    solids = [plate.from_manifold(m) for m in b.assembled().values()]
    mass = np.array([plate.volume(p) for p in solids])
    x, y, _ = mass @ np.array([plate.centre_of_mass(p) for p in solids]) / mass.sum()
    return float(abs(np.degrees(np.arctan2(b.hang_at[0] - x, b.hang_at[1] - y))))


def _stands_clear(env, b) -> list[str]:
    errs = []
    for name, m in (("moon", b.built.moon), ("flame", b.built.flame)):
        need = env[f"{name}_distance_mm"]
        gap = b.built.ring.hoop.min_gap(m, need + 1)
        if gap < need - TOL:
            errs.append(f"{name} {gap:.2f} mm from the ring < {need:.2f}")
    return errs


def _joined(env, b) -> list[str]:
    built, errs = b.built, []
    for name, bridge, its in (("moon", built.bridges.moon, built.moon),
                              ("flame", built.bridges.flame, built.flame)):
        errs += [f"{name}'s bridge does not reach the {what}"
                 for what, m in (("ring", built.ring.hoop), (name, its))
                 if (bridge ^ m).volume() <= HIT]
    n = len(built.body.decompose())
    return errs + ([f"body in {n} pieces"] if n != 1 else [])


def _pin_fits(env, b) -> list[str]:
    a = b.assembled()
    halves, pin, errs = a["sun1"] + a["sun2"], a["pin"], []

    def hits(m):
        return (m ^ halves).volume() > HIT
    if hits(pin):
        errs.append("pin does not go in")
    elif not 0 < (gap := halves.min_gap(pin, 1.0)) <= env["push_fit"] + 1e-6:
        errs.append(f"{gap:.3f} mm round the pin, not a push fit")
    if not all(hits(pin.rotate((0, 0, deg))) for deg in (4, -4)):
        errs.append("pin turns in its hole: the halves do not line up")
    return errs


def _rays_clear(env, b) -> list[str]:
    built, need = b.built, b.socket.lift
    around = built.flame + built.moon + built.bridges.moon + built.bridges.flame
    for deg in range(0, int(b.socket.turn) + 1, 3):         # also while the cap is turned shut
        gap = built.ring.cap.rotate((0, 0, deg)).min_gap(around, 1.0)
        if gap < need:
            return [f"rays {gap:.2f} mm from flame or moon < {need:.2f}, {deg} deg before closed"]
    return []


def _apart(env, b) -> list[str]:
    return [f"{p} and {q} overlap" for (p, m), (q, n) in combinations(b.assembled().items(), 2)
            if (m ^ n).volume() >= HIT]


def _turns(env, b) -> list[str]:
    return [e for j in b.joints() for e in j.check_mechanics(LIMITS)]


def _prints(env, b) -> list[str]:
    return [f"{part}: {e}" for part, errs in check_piece(b, LIMITS).items() for e in errs]


# ------------------------------------------------------------------ the design

def design(*, choices: Mapping[str, float] = {}, draw: Drawings = DRAWINGS) -> Design:
    """`choices`: other values for what is picked, by name; `draw`: other drawings."""

    def ring_to_moon(ring_r) -> float:
        return draw.gaps(ring_r)[0]

    def ring_to_flame(ring_r) -> float:
        return draw.gaps(ring_r)[1]

    # ---- PHYSICAL LIMITS: print, material, hand; not ours to choose ------------------------
    given = {
        "layer": limit(LIMITS, "layer", "mm", "as sliced"),
        "bead": limit(LIMITS, "bead", "mm", "one line of plastic"),
        "min_gap": limit(LIMITS, "min_gap", "mm", "least between smooth walls"),
        "min_xy_wall": limit(LIMITS, "min_xy_wall", "mm", "three beads"),
        "load_z_wall": limit(LIMITS, "load_z_wall", "mm", "a level skin that bears a load"),
        "max_slope_deg": limit(LIMITS, "max_slope_deg", "deg", "from upright, without supports"),
        "elephant_foot": limit(LIMITS, "elephant_foot", "mm", "edges on the bed stand back; the "
                                                              "ring's mouths and the domes' rims"),
        "cord_hole": limit(LIMITS, "cord_hole", "mm", "across; in the flame's middle tongue"),
        "push_fit": limit(LIMITS, "push_fit", "mm", "pin to hole: printed holes come out small"),
        "turn_fit": limit(LIMITS, "turn_fit", "mm", "round the lock's sleeve and teeth"),
    }
    layer, min_gap, wall = given["layer"], given["min_gap"], given["min_xy_wall"]
    foot = given["elephant_foot"]

    # ---- YOURS: decided on purpose, free to change -----------------------------------------
    looks = {
        "sun_radius_mm": choice(15.0, "mm", "the ball; everything else is sized from it"),
        "moon_size": choice(1.0, "", "times as drawn against the ring; from 7/8 up, as a smaller "
                                     "one closes round it"),
        "flame_size": choice(1.0, "", "times as drawn against the ring"),
        "ring_wall_mm": choice(4.0, "mm", "how thick the ring looks from the front, sun to outside"),
        "meander_repeats": choice(6, "", "times the meander runs round the sun, half of them on "
                                         "each dome: fewer, larger relief; even", step=2),
        "relief_edge_height_mm": choice(3.8, "mm", "height of moon and flame at their outline"),
        "relief_slope": choice(0.75, "", "mm they rise for each mm in from there, to the ridge; 0 "
                                         "is flat"),
        "halo_depth_mm": choice(0.5, "mm", "the round V groove on the ring's front, inside the rays"),
    }
    feel = {
        "sun_gap_mm": choice(0.3, "mm", "space all round the sun: raise it if a printed sun sticks, "
                             "lower it if loose. The sun stuck at the least gap, 0.2; at 0.3, the "
                             "least gap and half a layer, as a ball's walls are steps, it rolls"),
        "fall_out_margin_mm": choice(0.5, "mm", "safety: the sun must still be held if the space "
                                     "round it comes out this much wider than drawn, by a poor "
                                     "print or by wear. More also lets it shift less in and out, "
                                     "and needs a higher ring"),
    }
    sun_r, gap, ring_wall = looks["sun_radius_mm"], feel["sun_gap_mm"], looks["ring_wall_mm"]
    edge_h = looks["relief_edge_height_mm"]

    # ---- THE RING'S HEIGHT -----------------------------------------------------------------
    height = derived(calc(whole_layers_up, calc(height_to_hold, sun_r, gap, foot,
                                                feel["fall_out_margin_mm"]), layer), "mm",
                     "front to back: the least, in whole layers, at which the sun cannot fall out, "
                     "its margin and all")
    ring_height = {
        "ring_height_mm": height,
        "sun_in_out_play_mm": derived(calc(sun_play, sun_r, gap, height, foot), "mm",
                                      "shown, not set: press the sun, and it shifts this far in "
                                      "or out. If it feels loose, raise the margin"),
    }

    # ---- SETTLED: picked, and any of a range would do --------------------------------------
    settled = {
        "meander_wall_deg": choice(50.0, "deg", "the grooves' sides, from flat: steep enough to "
                                                "print; 44 fails, 45 to 50 pass"),
        "pin_radius_in_suns": choice(0.2, "", "six-sided, to its corners; 0.1 turns in its hole, "
                                              "0.2 to 0.35 pass"),
        "edge_bevel_mm": choice(0.4, "mm", "the ring's front outer edge, for the fingers, and the "
                                           "cord hole's two, to spare the cord"),
    }

    # ---- WORKED OUT ------------------------------------------------------------------------
    sun = {
        "meander_depth_mm": choice(0.7, "mm", "how deep the ground lies"),
    }
    ring_r = derived(sun_r + gap + ring_wall, "mm", "outside: moon and flame follow from it")
    reach = derived(given["turn_fit"] + 2 * given["bead"], "mm",
                    "how far the lock's teeth stand out: two beads of them under the ledge, as one "
                    "alone holds to nothing beside it")
    tooth = derived(2 * given["load_z_wall"] + JOINT.lift, "mm",
                    "a tooth at its edge: two skins that bear a load, and the lock's lift")
    slant = JOINT.lift + reach - given["turn_fit"]      # what the teeth's takes off the ledge
    skin = derived(calc(equal_skins, height - tooth - slant, layer), "mm",
                   "the cap's front and the hoop's floor, as thick as the ledge over the teeth: "
                   "equal shares by choice, no claim of strength")
    ring = {
        "ring_radius_mm": ring_r,
        "tooth_reach_mm": reach,
        "lock_walls_mm": derived((ring_wall - reach - given["turn_fit"]) / 2, "mm",
                                 "the cap's sleeve, and the hoop behind the teeth: equal shares of "
                                 "the ring's wall"),
        "tooth_height_mm": tooth,
        "front_and_floor_mm": skin,
        "ledge_height_mm": derived(height - tooth - 2 * skin, "mm",
                                   "what is left of the height, over the teeth at their edge"),
        "halo_radius_mm": derived(calc(draw.halo_r, ring_r), "mm", "the groove's, as drawn"),
    }
    pin = {
        "pin_hole_radius_mm": derived(settled["pin_radius_in_suns"] * sun_r, "mm",
                                      "to its corners"),
        "pin_length_mm": choice(16.0, "mm", "half in either dome"),
        "pin_end_space_mm": derived(min_gap + layer / 2, "mm", "spare depth at either end, up to "
                                                               "the hole's pointed roof"),
    }
    relief = {
        "moon_distance_mm": derived(calc(ring_to_moon, ring_r), "mm",
                                    "as drawn, from the ring, clear of the rays; the same at any size "
                                    "of the moon"),
        "flame_distance_mm": derived(calc(ring_to_flame, ring_r), "mm",
                                     "as drawn, from the ring, clear of the rays; the same at any size "
                                     "of the flame"),
        "tip_rounding_mm": derived(wall / 2, "mm", "their sharp points end in a curve of this "
                                   "radius: as thin as prints well, and not prickly"),
    }
    bridges = {
        "bridge_thickness_mm": choice(3.0, "mm", "from the bed, lower than the edges they join"),
        "moon_bridge_width_mm": choice(16.0, "mm", "across the gap to the moon"),
        "flame_bridge_width_mm": choice(8.0, "mm", "across the gap to the flame"),
    }
    sections = {
        "Yours: size and looks": looks, "Yours: feel": feel, "Ring height": ring_height,
        "Settled": settled, "Worked out: sun": sun, "Worked out: ring and lock": ring,
        "Worked out: pin": pin, "Worked out: moon and flame": relief,
        "Worked out: bridges": bridges, "Limits": given,
    }
    # each after those it is worked out from
    v = {**given, **{k: x for title, group in sections.items() if title != "Limits"
                     for k, x in group.items()}}

    for k, x in choices.items():
        if k not in v or v[k].source != "choice":
            raise ValueError(f"{NAME}: {k!r} is no choice; those are "
                             f"{[n for n, u in v.items() if u.source == 'choice']}")
        v[k].lo = v[k].hi = v[k].value = x

    # ---- RULES -----------------------------------------------------------------------------
    wanted = [
        (Measure("hangs upright", "mesh", _tilt) < MOST_TILT).because(
            "by the cord's hole, set off the middle to where the weight hangs"),
        (ring["halo_radius_mm"] + looks["halo_depth_mm"] < ring_r - settled["edge_bevel_mm"]
         ).named("halo on the cap's front").because("deeper, the groove runs into the bevel"),
    ]
    physical = [
        Constraint("socket invariants", "section",
                   lambda env, b: b.socket.check_invariants(LIMITS),
                   "the lock's walls, skins, clearances and click within the print limits"),
        Constraint("meander lines", "section", lambda env, b: parts.band_thin(
            env["sun_radius_mm"], draw.band, env["meander_repeats"], LIMITS.min_xy_wall),
            "lines and grooves, where they are narrowest, nearest the poles; this is what stops the "
            "repeats"),
        (Measure("dome over the pin", "section", lambda env, b: env["sun_radius_mm"] - _pin_deep(env)
                 - env["pin_hole_radius_mm"] - env["meander_depth_mm"]) >= LIMITS.min_xy_wall
         ).because("what is left over the hole's roof, under the meander's ground"),
        (Measure("wall round the cord", "section", _cord_wall) >= LIMITS.min_xy_wall).because(
            "it hangs by it; a smaller figure needs a larger flame_size"),
        Constraint("prints without supports", "mesh", _prints, "slopes, shelves and islands"),
    ]
    evidence = [
        (gap > STUCK_GAP).named("gap that rolls").because(
            "a printed sun stuck there; the least that rolls is not known"),
    ]
    works = [
        Constraint("drawings keep what they must", "algebra",
                   lambda env, b: [e for a in draw.sources for e in a.check()],
                   "each one outline, or a band that joins, its marks where others look for them"),
        Constraint("moon stands clear", "mesh", _stands_clear,
                   "moon and flame, all of them, as far from the ring as drawn; a moon under 7/8 "
                   "closes round it"),
        Constraint("bridges join", "mesh", _joined,
                   "each touches the hoop and its own part, and the body is one piece"),
        Constraint("meander meets", "algebra",
                   lambda env, b: [] if env["meander_repeats"] % 2 == 0
                   else [f"{env['meander_repeats']:g} repeats are not even"],
                   "the domes meet in mid bar, each with half the repeats"),
        Constraint("pin push fit", "mesh", _pin_fits, "goes in, holds, and lines up the halves"),
        Constraint("rays clear", "mesh", _rays_clear,
                   "of flame and moon, by the lock's lift, all the way the cap turns"),
        Constraint("parts apart", "mesh", _apart,
                   "closed, cap and body touch at the rim, the halves where they meet"),
        Constraint("socket works", "mesh", _turns,
                   "goes together, clicks, stays shut; the ball turns any way, and the solids stop "
                   "it where the play worked out says"),
    ]
    cons = [c.on(basis) for basis, rules in (
        ("design", wanted), ("physical", physical), ("evidence", evidence),
        ("function", works)) for c in rules]
    return Design(NAME, v, minimize(height), _builder(draw), cons,
                  lock_file=Path(__file__).with_name("solved.lock"),
                  drawn={**draw.hashes(), "joint": repr(JOINT), "segments": SEGMENTS},
                  limits=LIMITS, sections={k: tuple(g) for k, g in sections.items()})


DESIGN = design()
