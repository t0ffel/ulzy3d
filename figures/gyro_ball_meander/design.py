"""The gyroscope ball as a design: its variables, the rules it must meet, and what each rests on.

Nothing is searched: what is not picked has a formula. The pins are as short as their grip lets
them be, the shells as thin as the pins let them, and the ball as tall as the innermost ring lets
it. A name says its unit: _mm, _deg; without one it is a plain number.
"""
import math
from collections.abc import Mapping
from pathlib import Path

from ulzy3d.band import band_thin
from ulzy3d.design import Constraint, Design, calc, choice, choose, derived, limit, maximize
from ulzy3d.design.rules import prints
from ulzy3d.drawings import Drawing, fingerprint
from ulzy3d.joints import GimbalRings
from ulzy3d.limits import DEFAULT_LIMITS
from ulzy3d.ornaments import MEANDER

from .figure import GyroBall, Meander

NAME = "gyro_ball_meander"

LIMITS = DEFAULT_LIMITS
SEGMENTS = 192                  # sides of what is round


# ------------------------------------------------------------------ formulas

def cone_play(pin_gap) -> float:
    """How far a 45 deg cone moves in its socket before it touches."""
    return GimbalRings(pin_gap=pin_gap).play


def tallest_slice(ball_r, slope_deg) -> float:
    """Height of a ball's slice that overhangs by `slope_deg` at its foot."""
    return 2 * ball_r * math.sin(math.radians(slope_deg))


def open_middle(inner_r, height, edge) -> float:
    return 2 * (math.sqrt(max(inner_r ** 2 - height ** 2 / 4, 0)) - edge)


# ------------------------------------------------------------------ the piece

def _builder(meander: Drawing):
    band = meander.ground()

    def build(d, env) -> GyroBall:
        rings = GimbalRings(
            outer_r=env["ball_radius_mm"], height=env["height_mm"],
            n_rings=int(env["ring_count"]), wall=env["ring_wall_mm"],
            edge=env["inner_ring_edge_mm"], pin=env["pin_length_mm"], pin_gap=env["pin_gap_mm"],
            gap=env["ring_gap_mm"], foot=env["elephant_foot"], segments=SEGMENTS)
        return GyroBall(rings, env["ball_radius_mm"], Meander(
            band, int(env["meander_repeats"]), env["meander_depth_mm"], env["meander_wall_deg"],
            env["pin_pad_mm"]))
    return build


def _turns(env, b) -> list[str]:
    return [e for j in b.joints() for e in j.check_mechanics(LIMITS)]


# ------------------------------------------------------------------ the design

def design(*, choices: Mapping[str, float] = {}, meander: Drawing = MEANDER) -> Design:
    """`choices`: other values for what is picked, by name; `meander`: another drawing."""
    band = meander.ground()

    def meander_height(ball_r, repeats) -> float:
        return 2 * ball_r * math.tanh(band[1] * math.pi / repeats)

    # ---- PHYSICAL LIMITS: print, material, hand; not ours to choose ------------------------
    given = {
        "min_gap": limit(LIMITS, "min_gap", "mm", "least between parts printed in place"),
        "min_xy_wall": limit(LIMITS, "min_xy_wall", "mm", "three beads"),
        "max_slope_deg": limit(LIMITS, "max_slope_deg", "deg", "from upright, without supports: the "
                                                               "pins' cones and the innermost ring's "
                                                               "foot are at it"),
        "elephant_foot": limit(LIMITS, "elephant_foot", "mm", "the rings' edges on the bed stand back"),
    }

    # ---- YOURS: decided on purpose, free to change -----------------------------------------
    looks = {
        "ball_radius_mm": choice(25.0, "mm", "a handful"),
        "ring_count": choice(2, "", "rings that tumble, so three shells with the ball. Two turn any way "
                                    "already; each one more makes the ball flatter",
                             step=1),
        "meander_repeats": choice(6, "", "times it runs round every shell, as on soyombo_ball: fewer "
                                         "are bolder, but hardly two are seen at once", step=1),
        "meander_depth_mm": choice(0.7, "mm", "how deep the ground lies, on the ball and on the rings, as on "
                                          "soyombo_ball"),
    }
    feel = {
        "pin_gap_mm": choice(0.3, "mm", "pin to socket: raise it if a printed ring sticks, lower it "
                                        "if loose. Printed at 0.3 on soyombo_gyro it feels just right"),
        "pin_grip_mm": choice(1.05, "mm", "how far a pin still reaches into its socket when its ring "
                                          "is pushed off it: as on soyombo_gyro. Printed at 0.6 the "
                                          "shells felt loose. Longer pins thicken all shells"),
        "wall_behind_socket_mm": choice(1.6, "mm", "what is left behind a socket's point, under the "
                                                   "meander's ground: as on soyombo_gyro, so that "
                                                   "the shells give no more than there"),
    }
    # ---- SETTLED: picked, and any of a range would do --------------------------------------
    settled = {
        "ring_gap_spare_mm": choice(0.1, "mm", "what the rings keep between them when the pins have "
                                               "stopped them"),
        "inner_ring_edge_mm": choice(1.6, "mm", "the innermost ring's wall at its two ends, four beads"),
        "meander_wall_deg": choice(50.0, "deg", "the grooves' sides, from flat: steep enough to print"),
        "pin_pad_mm": choice(0.8, "mm", "plain ring left round a pin's foot, two beads: no groove "
                                        "undercuts it"),
    }
    # ---- WORKED OUT ------------------------------------------------------------------------
    play = derived(calc(cone_play, feel["pin_gap_mm"]), "mm",
                   "how far a ring moves before its pins stop it: more than their gap, as they slope")
    gap = derived(play + settled["ring_gap_spare_mm"], "mm",
                  "ring to ring: over the play, so that only the pins ever rub")
    pin = derived(feel["pin_grip_mm"] + gap + play, "mm",
                  "how far a pin's cone stands out, and its radius at the foot: across the gap, and "
                  "its grip is left when pushed off by the play")
    wall = derived(pin + play - gap + feel["wall_behind_socket_mm"] + looks["meander_depth_mm"], "mm",
                   "of every shell, from the centre outward: a socket's depth, the wall behind it, "
                   "and the meander on top")
    inner = derived(looks["ball_radius_mm"] - looks["ring_count"] * (wall + gap), "mm", "the innermost ring, outside")
    height = derived(calc(tallest_slice, inner, given["max_slope_deg"]), "mm",
                     "of all shells, as all stand on the bed: the tallest, and so the most like a "
                     "ball, that the innermost can be without supports")
    inner_tall = derived(calc(meander_height, inner, looks["meander_repeats"]), "mm",
                         "top to bottom, on the innermost ring: smaller in step with it")
    tall = derived(calc(meander_height, looks["ball_radius_mm"], looks["meander_repeats"]), "mm",
                   "top to bottom, as drawn, for its repeats")
    rings = {
        "pin_play_mm": play, "ring_gap_mm": gap, "pin_length_mm": pin, "ring_wall_mm": wall,
        "inner_ring_radius_mm": inner, "height_mm": height,
        "open_middle_mm": derived(calc(open_middle, inner, height, settled["inner_ring_edge_mm"]),
                                  "mm", "shown, not set: across the hole through the middle"),
    }
    outside = {
        "meander_height_mm": tall,
        "inner_meander_height_mm": inner_tall,
        "plain_edge_mm": derived((height - tall) / 2, "mm", "plain ball over and under the meander"),
    }
    sections = {"Yours: size and looks": looks, "Yours: feel": feel, "Settled": settled,
                "Worked out: rings": rings, "Worked out: meander": outside, "Limits": given}
    # each after those it is worked out from
    v = {**given, **{k: x for title, group in sections.items() if title != "Limits"
                     for k, x in group.items()}}
    choose(NAME, v, choices)

    # ---- RULES -----------------------------------------------------------------------------
    physical = [
        (outside["plain_edge_mm"] >= given["min_xy_wall"]).named("meander fits").because(
            "it is framed by plain ball, its outermost lines whole; on the rings it is lower still"),
        (feel["wall_behind_socket_mm"] >= given["min_xy_wall"]).named("wall under the grooves").because(
            "a groove may run right behind a socket"),
        Constraint("ring invariants", "section", lambda env, b: b.rings.check_invariants(LIMITS),
                   "walls, gaps, overhang and the pins' reach within the print limits"),
        Constraint("meander lines", "section", lambda env, b: band_thin(
            env["inner_ring_radius_mm"], band, int(env["meander_repeats"]), LIMITS.min_xy_wall),
            "lines and grooves, where they are narrowest: on the innermost ring, farthest from the equator"),
        Constraint("prints without supports", "mesh", prints(LIMITS), "slopes, shelves and islands"),
    ]
    works = [
        Constraint("rings turn", "mesh", _turns,
                   "each right round, and its pins hold it whichever way it is pushed"),
    ]
    cons = [c.on(basis) for basis, rules in (("physical", physical), ("function", works))
            for c in rules]
    return Design(NAME, v, maximize(height), _builder(meander), cons,
                  lock_file=Path(__file__).with_name("solved.lock"),
                  drawn={meander.name: fingerprint(meander.outline), "segments": SEGMENTS},
                  limits=LIMITS, sections={k: tuple(g) for k, g in sections.items()})


DESIGN = design()
