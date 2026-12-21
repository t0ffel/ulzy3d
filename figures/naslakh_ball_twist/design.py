"""The naslakh ball as a design: its variables, the rules it must meet, and what binds.

`search="twist_deg"` (the ball as printed): the twist is solved: the most the widths allow, 0-120.
`search="ball_radius_mm"` (the question turned round): the twist fixed at the one solved for the
same choices and drawings, the smallest ball that holds. A name says its unit: _mm, _deg; without
one it is a plain number.
"""
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from ulzy3d.ball import BallFigure, Orthographic, Screw, Sphere, carry, project
from ulzy3d.ball.features import bevels, flat_band, flat_depth, ring_ends
from ulzy3d.ball.measure import brim, ledge_width, notched_ring, stands_back
from ulzy3d.band import band_ground, band_thin
from ulzy3d.brim import LEAST
from ulzy3d.design import (Constraint, Design, Measure, choice, choose, derived, free, limit,
                           maximize, minimize, override)
from ulzy3d.design.rules import prints
from ulzy3d.drawings import Drawing, fingerprint
from ulzy3d.joints.lattice import narrow
from ulzy3d.limits import DEFAULT_LIMITS
from ulzy3d.naslakh import NASLAKH, rings, sign_errors
from ulzy3d.ornaments import MEANDER

NAME = "naslakh_ball_twist"

LIMITS = DEFAULT_LIMITS
HOOP_PEELED, BEHIND_PEELED = 2.5, 1.36      # mm, of the one print whose hoop peeled
TOL = 0.02                      # mm, tessellation allowed on what is measured on the built ball

# What is drawn, no number to solve or check:
# The white hoop's band is soyombo_ball's meander, drawn from the middle of a bar; turned by half a
# bar, its bars stand where they always have against the sign:
BAND_TURN = 1 / 24              # of a repeat
# How finely it is made, and how the view from above is undone near the rim:
CHART, DIVISIONS, SEGMENTS = Orthographic(steep=1.0), 120, 192


@dataclass(frozen=True)
class Drawings:
    """What the ball draws, so that either can be swapped."""
    sign: Drawing = NASLAKH
    band: Drawing = MEANDER

    def hashes(self) -> dict[str, str]:
        """A short hash of each, for the lock: the same on any machine, another if redrawn. Of one
        that lost what it must keep, what that is."""
        return {
            "sign": "; ".join(self.sign.check())
                    or fingerprint(self.sign.place(*self.sign.on_ring(100.0))),
            "band": "; ".join(self.band.check()) or fingerprint(*self.band.ground()),
        }


def summary(R: float, twist_deg: float) -> str:
    how = f"{twist_deg:.0f} deg of twist" if twist_deg else "sliding straight"
    return (f"{NAME}: {2 * R:.0f} mm ball of 2 parts, ornament and ground, that screw "
            f"together, {how}; supports under the lower half")


def _build(env, draw: Drawings, seams: tuple[float, float]) -> BallFigure:
    """The ball composed from its steps. seams: radii of the black ring's two edges, of the
    sign's disc. Every radius of a round seam is `top.seam_r(c)`, where the chart puts it. The
    parts are made when first asked for: the sections' checks need only the steps."""
    R, inset = env["ball_radius_mm"], env["sign_in_balls"]
    sphere = Sphere(R, env["foot_radius_mm"], SEGMENTS)
    top = project(draw.sign.place(*draw.sign.on_ring(1.0)), CHART, sphere, inset * R)
    screw = Screw.through(sphere, env["twist_deg"], DIVISIONS)
    seam = carry(top, screw, env["min_gap"], env["sweep_mm"], env["strip_width_mm"])

    def make():
        ends = ring_ends(sphere, seam, [
            (top.seam_r(c), env["hoop_ledge_mm"] if c == max(seams) else env["ring_ledge_mm"])
            for c in seams])
        n = int(env["meander_repeats"])
        band = band_ground(R, draw.band.ground(), n, env["meander_depth_mm"], env["meander_wall_deg"],
                           segments=SEGMENTS).rotate((0, 0, BAND_TURN * 360 / n))
        bev = bevels(sphere, seam, env["foot_bevel_mm"])
        h = flat_depth(sphere, seam, top.seam_r(seams[0]), env["ring_ledge_mm"])
        # cut from half the gap outside the ring: that much deeper, to be `notch_mm` into the ring
        notch = env["notch_mm"] + seam.lattice.xy_gap / 2 if env["notch_mm"] > 0 else 0.0
        flat = flat_band(sphere, seam, top.seam_r(seams[0]), top.seam_r(seams[1]), h, notch,
                         env["lip_mm"])
        shared = ends + flat["cut"]
        ink = seam.part("ink").add(flat["ink"]).cut(shared).cut(bev["ink"])
        ground = seam.part("ground").add(flat["ground"]).cut(shared).cut(band).cut(bev["ground"])
        return [ink, ground], {"ring_ends": ends, "band": band, "flat": flat, "flat_z": h,
                               "bevels": bev}
    return BallFigure(NAME, sphere, top, screw, seam, make, summary(R, env["twist_deg"]))


def _widths(k: str, why: str) -> Constraint:
    return Constraint(f"{k} widths", "section",
                      lambda env, b: narrow(b.seam.sections[k], b.seam.wall), why)


def _one_piece(k: str) -> Constraint:
    return Constraint(f"{k} one piece", "mesh",
                      lambda env, b: [] if len(b.assembled()[k].decompose()) == 1
                      else [f"{len(b.assembled()[k].decompose())} pieces"],
                      f"the {k} part prints as one body")


def _moves(env, b) -> list[str]:
    a, s = b.assembled(), b.seam.sections
    return b.seam.lattice.check_mechanics(a["ink"], a["ground"],
                                          sections=[s["ink"], s["ground"]], limits=LIMITS)


def _flat_above_bed(env, b, ring_in: float) -> float:
    return b.sphere.low - flat_depth(b.sphere, b.seam, b.top.seam_r(ring_in), env["ring_ledge_mm"])


def _notch_room(env, b, ring_in: float, ring_out: float) -> float:
    """mm left between the notch's top and the hoop's lower ledge, both above the ring's flat.
    Where the hoop's ledge would be off the ball, how far off, below 0: there is no ledge to
    measure to."""
    # as far out as `flat_depth` puts the hoop's ledge
    off = b.top.seam_r(ring_out) + b.seam.lattice.xy_gap + env["hoop_ledge_mm"] - b.sphere.radius
    if off > 0:
        return -off
    flat, hoop = (flat_depth(b.sphere, b.seam, b.top.seam_r(c), env[ledge]) for c, ledge in (
        (ring_in, "ring_ledge_mm"), (ring_out, "hoop_ledge_mm")))
    return flat - hoop - env["lip_mm"] - env["notch_mm"]


def _goes_round(env, b) -> list[str]:
    n = env["meander_repeats"]
    return [] if n >= 1 and n == int(n) else [f"{n:g} repeats do not go round"]


def _pulled_ring(env, b, ring_in: float) -> tuple[float, float]:
    return notched_ring(b, b.top.seam_r(ring_in), env["lip_mm"] - b.features["flat_z"])


def design(search: str = "twist_deg", *, choices: Mapping[str, float] = {},
           draw: Drawings = Drawings()) -> Design:
    """`choices`: other values for what is picked, by name; `draw`: other drawings. With the
    radius searched and either given, their twist is solved first, here: about 10 s, and
    `Infeasible` where no twist holds."""
    if search not in ("twist_deg", "ball_radius_mm"):
        raise ValueError(f"search is 'twist_deg' or 'ball_radius_mm', not {search!r}")

    @cache
    def seams() -> tuple[float, float]:
        """Measured when first asked for: a sign without them still makes a design."""
        return rings(draw.sign)

    # ---- PHYSICAL LIMITS: print, material, hand; not ours to choose ------------------------
    given = {
        "layer": limit(LIMITS, "layer", "mm", "as sliced"),
        "bead": limit(LIMITS, "bead", "mm", "one line of plastic"),
        "min_gap": limit(LIMITS, "min_gap", "mm", "square to the helical walls"),
        "min_xy_wall": limit(LIMITS, "min_xy_wall", "mm", "three beads"),
        "load_z_wall": limit(LIMITS, "load_z_wall", "mm", "a level skin that bears a load"),
        "finger_catch": limit(LIMITS, "finger_catch", "mm", "round the ring's side, into the ring: "
                                                            "the ball is pulled apart, not turned"),
        "elephant_foot": limit(LIMITS, "elephant_foot", "mm", "both parts' edges at the foot, "
                                                              "which would catch going together"),
    }
    layer = given["layer"]

    # ---- the search ------------------------------------------------------------------------
    if search == "twist_deg":
        twist = free(0, 120, step=1.0, unit="deg",
                     why="solved: as much twist as the widths allow")
        radius = choice(22.5, "mm", "45 mm across, the reference ball's size; on 40 mm the white "
                                    "channels come out under the `strip_width_mm` chosen near the "
                                    "rim")
        objective, lock = maximize(twist), Path(__file__).with_name("solved.lock")
    else:
        radius = free(18.0, 30.0, step=0.05, unit="mm",
                      why="searched: the smallest ball that keeps the widths at that twist")
        objective, lock = minimize(radius), None

    # ---- YOURS: decided on purpose, free to change -----------------------------------------
    looks = {
        "ball_radius_mm": radius,
        "sign_in_balls": choice(0.88, "", "the sign fills 88% of the ball; outside it the white "
                                          "hoop, 3.5 mm at the middle: more sign, a thinner hoop"),
        "meander_repeats": choice(6, "", "periods of the meander round the hoop: 10 mm tall",
                                  step=1),
        "meander_depth_mm": choice(0.7, "mm", "how far the meander stands out; 0.7 is printed; much "
                                          "deeper is untested: 1.55 still passes, with 1.40 behind "
                                          "it, and a hoop with 1.36 peeled"),
    }
    lip = choice(1.5, "mm", "of ring under the notch, for the finger to pull on")
    feel = {"lip_mm": lip}

    # ---- SETTLED: picked, and any of a range would do --------------------------------------
    strip = override(1.6, LIMITS.min_xy_wall, "mm",
                     "strips and gaps: the ground's strips are tall and thin")
    ring_ledge = override(0.8, LIMITS.min_xy_wall, "mm",
                          "two beads: the ring's ledges, and the ring behind the notch; it is 2 mm "
                          "wide, a finger's catch and 1.2 do not both fit")
    settled = {
        "strip_width_mm": strip,
        "ring_ledge_mm": ring_ledge,
        "meander_wall_deg": choice(50.0, "deg", "the meander's walls, from flat: steeper than the "
                                                "45 that print"),
        "foot_radius_mm": choice(11.0, "mm", "like the reference ball's; smaller, more of the "
                                             "ball on supports, larger, more of it flat"),
    }

    # ---- WORKED OUT ------------------------------------------------------------------------
    worked = {
        "hoop_ledge_mm": derived(given["min_xy_wall"], "mm", "the hoop's ledges, three beads: two "
                                                             "peeled off their supports"),
        "notch_mm": derived(given["finger_catch"], "mm", "round the ring's side, into the ring: "
                                                         "the ball is pulled apart, not turned"),
        "foot_bevel_mm": derived(given["elephant_foot"], "mm", "both parts' edges at the foot, "
                                                               "which would catch going together"),
        "sweep_mm": derived(layer / 2, "mm", "half a layer: a layer is level, so its sides are "
                            "off by up to that along the screw, and rubbed; the hole is swept "
                            "along it as far each way"),
    }
    sections = {
        "Solved": {"twist_deg": twist} if search == "twist_deg" else {"ball_radius_mm": radius},
        "Yours: size and looks": {k: x for k, x in looks.items()
                                  if search == "twist_deg" or k != "ball_radius_mm"},
        "Yours: feel": feel, "Settled": settled,
        "Worked out": worked,
        "Limits": given,
    }
    # each after those it is worked out from
    v = {**given, **{k: x for title, group in sections.items() if title != "Limits"
                     for k, x in group.items()}}

    choose(NAME, v, choices)

    if search == "ball_radius_mm":      # solved only now: a name that is no choice is said at once
        # the twist of the same choices and drawings: today's lock holds for no other
        if not choices and draw.sign is NASLAKH and draw.band is MEANDER:
            base = design().lock().env["twist_deg"]
        else:
            base = design(choices=choices, draw=draw).solve("section").env["twist_deg"]
        v["twist_deg"] = derived(base, "deg", "the twist of the ball as printed, solved for the "
                                              "same choices and drawings: as much as the widths "
                                              "allow")
        sections["Worked out"] = {"twist_deg": v["twist_deg"], **worked}

    # ---- RULES -----------------------------------------------------------------------------
    wanted = [
        _widths("ink", "strokes held to the `strip_width_mm` chosen, at the ball's every section"),
        _widths("ground", "the white strips held to the `strip_width_mm` chosen, not to the print "
                          "limit; this is what stops the twist"),
        (Measure("ring behind notch", "mesh", lambda env, b:
                 _pulled_ring(env, b, seams()[0])[1] - env["ring_ledge_mm"]) >= -TOL).because(
            "the `ring_ledge_mm` chosen is left to pull by"),
        # printed with a 5 mm brim all the same: a rule of thumb, not a limit
        (Measure("stands without a brim", "section", lambda env, b:
                 brim(b, LIMITS.max_speed)) < LEAST).because(
            "the slicer's rule of thumb, from height and first layer; what keeps the foot large"),
    ]
    physical = [
        (ring_ledge >= 2 * LIMITS.bead).named("ring ledges").because(
            "two beads, whatever `ring_ledge_mm` is chosen: one alone holds to nothing beside it"),
        (lip >= LIMITS.load_z_wall).named("lip holds a pull").because(
            "a level skin that bears a load, however thin a `lip_mm` is chosen"),
        Constraint("joint invariants", "section",
                   lambda env, b: b.seam.lattice.check_invariants(LIMITS),
                   "gap, wall and the helix's slope within the print limits (45 deg)"),
        Constraint("meander lines", "section", lambda env, b: band_thin(
            env["ball_radius_mm"], draw.band.ground(), int(env["meander_repeats"]),
            LIMITS.min_xy_wall),
            "lines and grooves, where they are narrowest, nearest the poles; what stops the repeats"),
        (Measure("hoop ledge", "mesh", lambda env, b: ledge_width(
            b, b.top.seam_r(seams()[1]))) >= LIMITS.min_xy_wall - TOL).because(
            "a wall's least width; two-bead ledges peeled off their supports"),
        (Measure("finger catch", "mesh", lambda env, b:
                 _pulled_ring(env, b, seams()[0])[0]) >= LIMITS.finger_catch - TOL).because(
            "less, a finger slips off the notch"),
        (Measure("foot edges", "mesh", lambda env, b:
                 stands_back(b)) >= LIMITS.elephant_foot - TOL).because(
            "the first layer squashes out that far"),
        Constraint("prints without supports above the middle", "mesh", prints(LIMITS),
                   "slopes, shelves and islands; below the middle the supports hold it"),
    ]
    # One print peeled, at these sizes and with 0.8 mm ledges, worst there: which of them did it
    # is not known, nor how much more is enough.
    peeled = "peeled when this thin, with ledges 0.8 wide; the least that holds is not known"
    evidence = [
        (Measure("hoop", "section", lambda env, b: b.sphere.radius - (
            b.top.seam_r(seams()[1]) + b.seam.lattice.xy_gap)) > HOOP_PEELED
         ).because(peeled),
        (Measure("behind meander", "mesh", lambda env, b: b.features["band"].min_gap(
            b.assembled()["ink"], 3.0) - b.seam.lattice.xy_gap) > BEHIND_PEELED
         ).because(peeled),
    ]

    # ---- FUNCTION: what it must do to work at all ------------------------------------------
    works = [
        Constraint("drawings keep what they must", "algebra",
                   lambda env, b: sign_errors(draw.sign) + draw.band.check(),
                   "a sign with a round ring, its two edges found, and a band that joins"),
        Constraint("meander meets", "algebra", _goes_round,
                   "whole repeats, at least one, or the band's two ends do not join"),
        (Measure("notch clear of the hoop", "section", lambda env, b:
                 _notch_room(env, b, *seams())) >= 0).because(
            "geometry only: higher, and the hoop stands before the notch; it does not show that a "
            "finger gets in. Below 0 too where the hoop's ledge would be off the ball: by how far"),
        (Measure("flat above the bed", "section", lambda env, b:
                 _flat_above_bed(env, b, seams()[0])) > 0).because(
            "the foot would cut the ring's flat away; what keeps the foot small"),
        _one_piece("ink"),
        _one_piece("ground"),
        Constraint("moves", "mesh", _moves,
                   "the parts keep the whole gap, slid along the screw either way"),
    ]

    cons = [c.on(basis) for basis, rules in (
        ("design", wanted), ("physical", physical), ("evidence", evidence),
        ("function", works)) for c in rules]
    return Design(NAME, v, objective, lambda d, env: _build(env, draw, seams()), cons,
                  lock_file=lock, variant="base" if search == "twist_deg" else "ball_radius_mm",
                  drawn={"chart": CHART, **draw.hashes(), "band_turn": BAND_TURN,
                         "divisions": DIVISIONS, "segments": SEGMENTS}, limits=LIMITS,
                  sections={k: tuple(g) for k, g in sections.items()})


DESIGN = design()
