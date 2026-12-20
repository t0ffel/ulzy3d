"""The naslakh ball as a design: its variables, the rules it must meet, and what binds.

`search="twist"` (the ball as printed): twist is solved: the most the widths allow, 0-120.
`search="R"` (the question turned round): twist fixed at that solved value, the smallest ball
that holds.
"""
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from ulzy3d.ball import BallFigure, Orthographic, Screw, Sphere, carry, project
from ulzy3d.ball.features import bevels, flat_band, flat_depth, ring_ends
from ulzy3d.ball.measure import brim, ledge_width, notched_ring, stands_back
from ulzy3d.band import band_ground
from ulzy3d.brim import LEAST
from ulzy3d.design import (Constraint, Design, Measure, choice, derived, free, limit, maximize,
                           minimize, override)
from ulzy3d.design.rules import prints
from ulzy3d.drawings import Drawing, fingerprint
from ulzy3d.joints.lattice import narrow
from ulzy3d.limits import DEFAULT_LIMITS
from ulzy3d.naslakh import NASLAKH, rings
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


def summary(R: float, twist: float) -> str:
    how = f"{twist:.0f} deg of twist" if twist else "sliding straight"
    return (f"{NAME}: {2 * R:.0f} mm ball of 2 parts, ornament and ground, that screw "
            f"together, {how}; supports under the lower half")


def _build(env, draw: Drawings, seams: tuple[float, float]) -> BallFigure:
    """The ball composed from its steps. seams: radii of the black ring's two edges, of the
    sign's disc. Every radius of a round seam is `top.seam_r(c)`, where the chart puts it. The
    parts are made when first asked for: the sections' checks need only the steps."""
    R, inset = env["R"], env["inset"]
    sphere = Sphere(R, env["foot_r"], SEGMENTS)
    top = project(draw.sign.place(*draw.sign.on_ring(1.0)), CHART, sphere, inset * R)
    screw = Screw.through(sphere, env["twist"], DIVISIONS)
    seam = carry(top, screw, env["gap"], env["sweep"], env["wall"])

    def make():
        ends = ring_ends(sphere, seam, [
            (top.seam_r(c), env["hoop_end"] if c == max(seams) else env["ring_end"])
            for c in seams])
        n = int(env["band_n"])
        band = band_ground(R, draw.band.ground(), n, env["band_depth"], env["band_wall"],
                           segments=SEGMENTS).rotate((0, 0, BAND_TURN * 360 / n))
        bev = bevels(sphere, seam, env["bevel"])
        h = flat_depth(sphere, seam, top.seam_r(seams[0]), env["ring_end"])
        # cut from half the gap outside the ring: that much deeper, to be `notch` into the ring
        notch = env["notch"] + seam.lattice.xy_gap / 2 if env["notch"] > 0 else 0.0
        flat = flat_band(sphere, seam, top.seam_r(seams[0]), top.seam_r(seams[1]), h, notch,
                         env["lip"])
        shared = ends + flat["cut"]
        ink = seam.part("ink").add(flat["ink"]).cut(shared).cut(bev["ink"])
        ground = seam.part("ground").add(flat["ground"]).cut(shared).cut(band).cut(bev["ground"])
        return [ink, ground], {"ring_ends": ends, "band": band, "flat": flat, "flat_z": h,
                               "bevels": bev}
    return BallFigure(NAME, sphere, top, screw, seam, make, summary(R, env["twist"]))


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
    return b.sphere.low - flat_depth(b.sphere, b.seam, b.top.seam_r(ring_in), env["ring_end"])


def _pulled_ring(env, b, ring_in: float) -> tuple[float, float]:
    return notched_ring(b, b.top.seam_r(ring_in), env["lip"] - b.features["flat_z"])


def design(search: str = "twist", *, draw: Drawings = Drawings()) -> Design:
    """draw: other drawings than the ball's own."""
    if search not in ("twist", "R"):
        raise ValueError(f"search is 'twist' or 'R', not {search!r}")

    @cache
    def seams() -> tuple[float, float]:
        """Measured when first asked for: a sign without them still makes a design."""
        return rings(draw.sign)

    if search == "twist":
        twist = free(0, 120, step=1.0, unit="deg",
                     why="solved: as much twist as the widths allow")
        R = choice(22.5, "mm", "45 mm across, the reference ball's size; on 40 mm the white "
                               "channels come out under the `wall` chosen near the rim")
        objective, lock = maximize(twist), Path(__file__).with_name("solved.lock")
    else:
        base = design("twist", draw=draw).lock().env["twist"]
        twist = derived(base, "deg", "the base design's solved twist (solved.lock): as much as "
                                   "the widths allow")
        R = free(18.0, 30.0, step=0.05, unit="mm",
                 why="searched: the smallest ball that keeps the widths at that twist")
        objective, lock = minimize(R), None

    lip = choice(1.5, "mm", "of ring under the notch, for the finger to pull on")
    ring_end = override(0.8, LIMITS.min_xy_wall, "mm",
                        "two beads: the ring's ledges, and the ring behind the notch; it is 2 mm "
                        "wide, a finger's catch and 1.2 do not both fit")

    # ---- DESIGN CHOICES: decided on purpose, free to change --------------------------------
    chosen = {
        "R": R,
        "inset": choice(0.88, "", "the sign fills 88% of the ball; outside it the white hoop, "
                                  "3.5 mm at the middle: more sign, a thinner hoop"),
        "foot_r": choice(11.0, "mm", "like the reference ball's; smaller, more of the ball on "
                                     "supports, larger, more of it flat"),
        "lip": lip,
        "band_n": choice(6, "", "periods of the meander round the hoop: 10 mm tall"),
        "band_depth": choice(0.7, "mm", "how far the meander stands out"),
        "band_wall": choice(50.0, "deg", "the meander's walls, from flat: steeper than the 45 "
                                         "that print"),
        "wall": override(1.6, LIMITS.min_xy_wall, "mm",
                         "strips and gaps: the ground's strips are tall and thin"),
        "ring_end": ring_end,
    }
    wanted = [
        _widths("ink", "strokes held to the `wall` chosen, at the ball's every section"),
        _widths("ground", "the white strips held to the `wall` chosen, not to the print limit; "
                          "this is what stops the twist"),
        (Measure("ring behind notch", "mesh", lambda env, b:
                 _pulled_ring(env, b, seams()[0])[1] - env["ring_end"]) >= -TOL).because(
            "the `ring_end` chosen is left to pull by"),
        # printed with a 5 mm brim all the same: a rule of thumb, not a limit
        (Measure("stands without a brim", "section", lambda env, b:
                 brim(b, LIMITS.max_speed)) < LEAST).because(
            "the slicer's rule of thumb, from height and first layer; what keeps the foot large"),
    ]

    # ---- PHYSICAL LIMITS: print, material, hand; not ours to choose ------------------------
    layer = limit(LIMITS, "layer", "mm", "as sliced")
    given = {
        "gap": limit(LIMITS, "min_gap", "mm", "square to the helical walls"),
        "layer": layer,
        "hoop_end": limit(LIMITS, "min_xy_wall", "mm", "the hoop's ledges, three beads: two "
                                                       "peeled off their supports"),
        "notch": limit(LIMITS, "finger_catch", "mm", "round the ring's side, into the ring: "
                                                     "the ball is pulled apart, not turned"),
        "bevel": limit(LIMITS, "elephant_foot", "mm", "both parts' edges at the foot, which "
                                                      "would catch going together"),
    }
    sweep = derived(layer / 2, "mm",
                    "half a layer: a layer is level, so its sides are off by up to that along "
                    "the screw, and rubbed; the hole is swept along it as far each way")
    physical = [
        (ring_end >= 2 * LIMITS.bead).named("ring ledges").because(
            "two beads, whatever `ring_end` is chosen: one alone holds to nothing beside it"),
        (lip >= LIMITS.load_z_wall).named("lip holds a pull").because(
            "a level skin that bears a load, however thin a `lip` is chosen"),
        Constraint("joint invariants", "section",
                   lambda env, b: b.seam.lattice.check_invariants(LIMITS),
                   "gap, wall and the helix's slope within the print limits (45 deg)"),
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
        (Measure("flat above the bed", "section", lambda env, b:
                 _flat_above_bed(env, b, seams()[0])) > 0).because(
            "the foot would cut the ring's flat away; what keeps the foot small"),
        _one_piece("ink"),
        _one_piece("ground"),
        Constraint("moves", "mesh", _moves,
                   "the parts keep the whole gap, slid along the screw either way"),
    ]

    v = {"twist": twist, **chosen, **given, "sweep": sweep}
    cons = [c.on(basis) for basis, rules in (
        ("design", wanted), ("physical", physical), ("evidence", evidence),
        ("function", works)) for c in rules]
    return Design(NAME, v, objective, lambda d, env: _build(env, draw, seams()), cons,
                  lock_file=lock, variant="base" if search == "twist" else "R",
                  drawn={"chart": CHART, **draw.hashes(), "band_turn": BAND_TURN,
                         "divisions": DIVISIONS, "segments": SEGMENTS}, limits=LIMITS)


DESIGN = design()
