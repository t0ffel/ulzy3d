"""The gyroscopic Soyombo as a design: its variables, the rules it must meet, and what each rests on.

Nothing is searched: what is not picked has a formula. A name says its unit: _mm, _deg; without one
it is a plain number.
"""
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ulzy3d.bridges import Bridges
from ulzy3d.design import (Constraint, Design, Measure, calc, choice, choose, derived, limit,
                           minimize)
from ulzy3d.design.rules import hanging_tilt, prints, wall_round
from ulzy3d.drawings import Drawing, fingerprint
from ulzy3d.emblem import FLAME, MOON, RAYS, SEGMENTS, disc, slab
from ulzy3d.joints import GimbalRings
from ulzy3d.limits import DEFAULT_LIMITS
from ulzy3d.relief import along, hang_hole, ridge, rounded

from .figure import Attached, GyroSoyombo

NAME = "soyombo_gyro"

LIMITS = DEFAULT_LIMITS
MOST_TILT = 1.5                 # deg off upright when hung: more is seen
TOL = 0.02                      # mm, tessellation allowed on what is measured on the solids
HIT = 1e-3                      # mm^3, overlap that counts
INTO_HOOP = 0.5                 # mm, how far the rays run into it, as the bridges do


@dataclass(frozen=True)
class Drawings:
    """What is drawn, each against the ring round the sun, so that any can be swapped."""
    flame: Drawing = FLAME
    moon: Drawing = MOON
    rays: Drawing = RAYS

    @property
    def sources(self) -> tuple[Drawing, ...]:
        return self.flame, self.moon, self.rays

    def hashes(self) -> dict[str, str]:
        """A short hash of each, for the lock: another if redrawn or its marks moved."""
        return {a.name: fingerprint(a.outline, *(np.r_[m.at, m.r] for _, m in sorted(a.marks.items())))
                for a in self.sources}


# ------------------------------------------------------------------ formulas

def cone_play(pin_gap) -> float:
    """How far a 45 deg cone moves in its socket before it touches."""
    return GimbalRings(pin_gap=pin_gap).play


def open_middle(outer_r, height, n_rings, wall, edge, gap) -> float:
    return 2 * GimbalRings(outer_r=outer_r, height=height, n_rings=int(n_rings), wall=wall,
                           edge=edge, gap=gap).bore_r


# ------------------------------------------------------------------ the piece

def _rings(env) -> GimbalRings:
    return GimbalRings(
        outer_r=env["hoop_radius_mm"], height=env["ring_height_mm"], n_rings=int(env["ring_count"]),
        wall=env["ring_wall_mm"], edge=env["inner_ring_edge_mm"], pin=env["pin_length_mm"],
        pin_gap=env["pin_gap_mm"], gap=env["ring_gap_mm"], foot=env["elephant_foot"],
        segments=SEGMENTS)


def _builder(draw: Drawings):
    def build(d, env) -> GyroSoyombo:
        hoop_r, tip, bevel = env["hoop_radius_mm"], env["tip_rounding_mm"], env["edge_bevel_mm"]
        edge, slope = env["relief_edge_height_mm"], env["relief_slope"]
        flame_on = draw.flame.on_ring(hoop_r, 1.0, "foot")
        moon = draw.moon.place(*draw.moon.on_ring(hoop_r, 1.0, "cradle"))
        x0, _, x1, _ = moon.bounds()
        outline = along(rounded(draw.flame.place(*flame_on), tip))
        hang_at = draw.flame.spot("cord", *flame_on)

        def make() -> Attached:
            hole = hang_hole(hang_at, env["cord_hole"] / 2, bevel, outline, edge, slope,
                             2 * env["ring_height_mm"])
            rays = draw.rays.place(*draw.rays.on_ring(hoop_r)) - disc(0, hoop_r - INTO_HOOP)
            return Attached(
                flame=ridge(outline, edge, slope) - hole,
                moon=ridge(along(rounded(moon, tip)), edge, slope),
                rays=slab(rays, env["ray_height_mm"], bevel),
                bridges=Bridges(hoop_r, env["moon_distance_mm"], env["flame_distance_mm"],
                                env["bridge_thickness_mm"], env["moon_bridge_width_mm"] / 2,
                                env["flame_bridge_width_mm"] / 2))
        return GyroSoyombo(_rings(env), make, moon_d=x1 - x0, flame_outline=outline, hang_at=hang_at)
    return build


# ------------------------------------------------------------------ what the rules measure

def _cord_wall(env, b) -> float:
    """From the hole's bevel to the flame's edge."""
    return wall_round(b.hang_at, b.flame_outline, env["cord_hole"] / 2 + env["edge_bevel_mm"])


def _tilt(env, b) -> float:
    return hanging_tilt(b.solids().values(), b.hang_at)


def _stands_clear(env, b) -> list[str]:
    hoop, errs = b.rings.build()[0], []
    for name, m in (("moon", b.attached.moon), ("flame", b.attached.flame)):
        need = env[f"{name}_distance_mm"]
        gap = hoop.min_gap(m, need + 1)
        if gap < need - TOL:
            errs.append(f"{name} {gap:.2f} mm from the hoop < {need:.2f}")
    return errs


def _joined(env, b) -> list[str]:
    a, hoop, errs = b.attached, b.rings.build()[0], []
    for name, bridge, its in (("moon", a.bridges.moon, a.moon), ("flame", a.bridges.flame, a.flame)):
        errs += [f"{name}'s bridge does not reach the {what}"
                 for what, m in (("hoop", hoop), (name, its)) if (bridge ^ m).volume() <= HIT]
    n = len(b.solids()["body"].decompose())
    return errs + ([f"body in {n} pieces"] if n != 1 else [])


def _turns(env, b) -> list[str]:
    return [e for j in b.joints() for e in j.check_mechanics(LIMITS)]


# ------------------------------------------------------------------ the design

def design(*, choices: Mapping[str, float] = {}, draw: Drawings = Drawings()) -> Design:
    """`choices`: other values for what is picked, by name; `draw`: other drawings."""

    def hoop_to_moon(hoop_r) -> float:
        return draw.moon.gap("cradle", hoop_r)

    def hoop_to_flame(hoop_r) -> float:
        return draw.flame.gap("foot", hoop_r)

    # ---- PHYSICAL LIMITS: print, material, hand; not ours to choose ------------------------
    given = {
        "layer": limit(LIMITS, "layer", "mm", "as sliced"),
        "bead": limit(LIMITS, "bead", "mm", "one line of plastic; the least a pin still reaches in"),
        "min_gap": limit(LIMITS, "min_gap", "mm", "least between parts printed in place"),
        "min_xy_wall": limit(LIMITS, "min_xy_wall", "mm", "three beads"),
        "max_slope_deg": limit(LIMITS, "max_slope_deg", "deg", "from upright, without supports: "
                                                               "the pins' cones are at it"),
        "elephant_foot": limit(LIMITS, "elephant_foot", "mm", "the rings' edges on the bed stand back"),
        "cord_hole": limit(LIMITS, "cord_hole", "mm", "across; in the flame's middle tongue"),
    }

    # ---- YOURS: decided on purpose, free to change -----------------------------------------
    looks = {
        "hoop_radius_mm": choice(22.0, "mm", "outside; flame, moon and rays are sized from it"),
        "ring_count": choice(3, "", "rings that tumble. Two leave a wider middle, but no longer "
                                    "turn any way", step=1),
        "ring_height_mm": choice(10.0, "mm", "front to back, of hoop and rings: high ones look like "
                                             "a ball when tumbled"),
        "ring_wall_mm": choice(3.5, "mm", "from the centre outward, of hoop and rings: slim, yet "
                                          "more than the least behind the pins' sockets"),
        "relief_edge_height_mm": choice(3.8, "mm", "height of moon and flame at their outline"),
        "relief_slope": choice(0.75, "", "mm they rise for each mm in from there, to the ridge; 0 "
                                         "is flat"),
        "ray_height_mm": choice(4.0, "mm", "from the bed; the lower ones run into the moon"),
    }
    feel = {
        "pin_gap_mm": choice(0.3, "mm", "pin to socket: raise it if a printed ring sticks, lower it "
                                        "if loose. Not printed yet; the ball's sun rolls at 0.3"),
    }
    # ---- SETTLED: picked, and any of a range would do --------------------------------------
    settled = {
        "pin_length_mm": choice(2.0, "mm", "how far a pin's cone stands out, and its radius at the "
                                           "foot"),
        "ring_gap_spare_mm": choice(0.1, "mm", "what the rings keep between them when the pins have "
                                               "stopped them"),
        "edge_bevel_mm": choice(0.4, "mm", "the rays' upper edges, for the fingers, and the cord "
                                           "hole's two, to spare the cord"),
        "bridge_thickness_mm": choice(3.0, "mm", "from the bed, lower than the edges they join"),
        "moon_bridge_width_mm": choice(16.0, "mm", "across the gap to the moon"),
        "flame_bridge_width_mm": choice(8.0, "mm", "across the gap to the flame"),
    }
    # ---- WORKED OUT ------------------------------------------------------------------------
    play = derived(calc(cone_play, feel["pin_gap_mm"]), "mm",
                   "how far a ring moves before its pins stop it: more than their gap, as they slope")
    gap = derived(play + settled["ring_gap_spare_mm"], "mm",
                  "ring to ring: over the play, so that only the pins ever rub")
    skin = derived(looks["ring_wall_mm"] - settled["pin_length_mm"] - play + gap, "mm",
                   "what is left behind a socket's point: where it would break")
    rings = {
        "pin_play_mm": play,
        "ring_gap_mm": gap,
        "wall_behind_socket_mm": skin,
        "inner_ring_edge_mm": derived(skin, "mm", "the innermost ring's wall at its edges: it holds "
                                                  "no socket, so as thin as the others behind theirs"),
    }
    rings["open_middle_mm"] = derived(
        calc(open_middle, looks["hoop_radius_mm"], looks["ring_height_mm"], looks["ring_count"],
             looks["ring_wall_mm"], rings["inner_ring_edge_mm"], gap),
        "mm", "shown, not set: across the hole through the sun. Thinner, lower or fewer rings widen it")
    emblem = {
        "moon_distance_mm": derived(calc(hoop_to_moon, looks["hoop_radius_mm"]), "mm",
                                    "as drawn, from the hoop"),
        "flame_distance_mm": derived(calc(hoop_to_flame, looks["hoop_radius_mm"]), "mm",
                                     "as drawn, from the hoop"),
        "tip_rounding_mm": derived(given["min_xy_wall"] / 2, "mm", "their sharp points end in a curve "
                                   "of this radius: as thin as prints well, and not prickly"),
    }
    sections = {"Yours: size and looks": looks, "Yours: feel": feel, "Settled": settled,
                "Worked out: rings": rings, "Worked out: moon and flame": emblem, "Limits": given}
    # each after those it is worked out from
    v = {**given, **{k: x for title, group in sections.items() if title != "Limits"
                     for k, x in group.items()}}
    choose(NAME, v, choices)

    # ---- RULES -----------------------------------------------------------------------------
    wanted = [
        (Measure("hangs upright", "mesh", _tilt) < MOST_TILT).because(
            "by the cord's hole, set off the middle to where the weight hangs"),
        (looks["ray_height_mm"] < looks["ring_height_mm"]).named("hoop over the rays").because(
            "the rays lie at its foot, and the rings stand out"),
    ]
    physical = [
        Constraint("ring invariants", "section", lambda env, b: b.rings.check_invariants(LIMITS),
                   "walls, gaps, overhang and the pins' reach within the print limits"),
        (Measure("wall round the cord", "section", _cord_wall) >= LIMITS.min_xy_wall).because(
            "it hangs by it"),
        Constraint("prints without supports", "mesh", prints(LIMITS), "slopes, shelves and islands"),
    ]
    works = [
        Constraint("drawings keep what they must", "algebra",
                   lambda env, b: [e for a in draw.sources for e in a.check()],
                   "each one outline, its marks where others look for them"),
        Constraint("moon stands clear", "mesh", _stands_clear,
                   "moon and flame, all of them, as far from the hoop as drawn"),
        Constraint("bridges join", "mesh", _joined,
                   "each touches the hoop and its own part, and the body is one piece"),
        Constraint("rings turn", "mesh", _turns,
                   "each right round, and its pins hold it whichever way it is pushed"),
    ]
    cons = [c.on(basis) for basis, rules in (
        ("design", wanted), ("physical", physical), ("function", works)) for c in rules]
    return Design(NAME, v, minimize(gap), _builder(draw), cons,
                  lock_file=Path(__file__).with_name("solved.lock"),
                  drawn={**draw.hashes(), "segments": SEGMENTS},
                  limits=LIMITS, sections={k: tuple(g) for k, g in sections.items()})


DESIGN = design()
