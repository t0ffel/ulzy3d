"""The naslakh ball as a design: its variables, the rules it must meet, and what binds.

`search="twist"` (the ball as printed): twist is pinned at 75, searched 0-120 for its headroom.
`search="R"` (the question turned round): twist fixed at 75, the smallest ball that holds.
"""
from pathlib import Path

from manifold3d import Manifold

from ulzy3d.ball import BallFigure, Orthographic, Screw, Sphere, carry, project
from ulzy3d.ball.features import RING_END, band_cut, bevels, flat_band, flat_depth, ring_ends
from ulzy3d.design import (Constraint, Design, Measure, fixed, free, maximize, minimize,
                           pinned)
from ulzy3d.joints.lattice import narrow
from ulzy3d.naslakh import RING_IN, naslakh
from ulzy3d.ornaments import ORNAMENT1

NAME = "naslakh_ball_twist"

# Why these values (the ball as printed):
#   ring_out 0.95: the black ring ends at 0.95 of the disc, 0.10 wide like the bands and stems,
#     not 0.15; the white hoop gains 1 mm (3.5 at the middle, 2.5 at most before: its strands
#     peeled off, worst at the lower ledge, which stands on supports).
#   hoop_end 1.2: ledges of three beads, 9.8 mm above and below the middle; two-bead ledges
#     peeled off their supports.
#   foot_r 11: like the reference ball's foot, held on the bed by a brim.
#   flats + notch 1.2 / lip 1.5: the ball comes apart pushed and pulled, not turned; the ring
#     levelled flat as deep as the ledge its inner seam is cut to on top, with a 1.2 mm notch
#     round its side, 1.5 mm above the flat, for a finger to catch; all within the ring, so it
#     still screws through the white.
#   bevel 0.3: both parts' edges at the foot, so the first layer's squish does not catch.
#   band ORNAMENT1[1:-1] x 6 at 0.7 mm: soyombo_ball's square meander on the white hoop, 10 mm
#     tall, 2.35 mm of hoop behind it.
#   sweep 0.1: see the variable below.
RING_OUT = 0.95
RINGS = (RING_IN, RING_OUT)     # of the sign's disc: its round seams, the outer the hoop's
HOOP_END = 1.2                  # mm, the hoop's ledges; the ring's are RING_END
FOOT_R = 11.0
FLATS = (RING_IN, RING_OUT)     # the band levelled flat underneath
NOTCH, LIP = 1.2, 1.5
BEVEL = 0.3
BAND, BAND_N, BAND_DEPTH, BAND_WALL = tuple(ORNAMENT1[1:-1]), 6, 0.7, 50.0
STEEP, DIVISIONS, SEGMENTS = 1.0, 120, 192


def summary(R: float, twist: float) -> str:
    how = f"{twist:.0f} deg of twist" if twist else "sliding straight"
    return (f"{NAME}: {2 * R:.0f} mm ball of 2 parts, ornament and ground, that screw "
            f"together, {how}; supports under the lower half")


def _build(d, env) -> BallFigure:
    """The ball composed from its steps. The ring ends and the flat's depth take their radii as
    c * inset * R, multiplied out in that order, as the meshes were recorded with; the flat band
    was recorded with `top.seam_r(c)`, which is c * (inset * R) and so may differ from those in
    the last bit. The parts are made when first asked for: the sections' checks need only
    the steps."""
    R, inset = env["R"], env["inset"]
    sphere = Sphere(R, FOOT_R, SEGMENTS)
    top = project(naslakh(joined=True, ring_out=RING_OUT), Orthographic(STEEP), sphere,
                  inset * R)
    screw = Screw.through(sphere, env["twist"], DIVISIONS)
    seam = carry(top, screw, env["gap"], env["sweep"], env["wall"])

    # ring ends and flat depth use c * inset * R (byte identity), which is the orthographic seam_r
    if not isinstance(top.chart, Orthographic):
        raise NotImplementedError("ring ends and flat depth use c*inset*R; switch them to "
                                  "top.seam_r(c) for another chart")

    def make():                     # the parts, in the order the meshes were recorded with
        ends = ring_ends(sphere, seam, [
            (c * inset * R, HOOP_END if c == max(RINGS) else RING_END) for c in RINGS])
        band = band_cut(sphere, BAND, BAND_N, BAND_DEPTH, BAND_WALL)
        bev = bevels(sphere, seam, BEVEL)
        h = flat_depth(sphere, seam, FLATS[0] * inset * R, RING_END)
        flat = flat_band(sphere, seam, top.seam_r(FLATS[0]), top.seam_r(FLATS[1]), h, NOTCH, LIP)
        # No seam groove, grip or dimple: each an empty cut, kept where it stood when the meshes
        # were recorded, as without them the booleans come out different in the last bit.
        groove = grip = dimple = Manifold()
        shared = groove + ends + flat["cut"]
        ink = seam.part("ink").add(flat["ink"]).cut(shared).cut(grip).cut(bev["ink"])
        ground = (seam.part("ground").add(flat["ground"])
                  .cut(shared).cut(band).cut(dimple).cut(bev["ground"]))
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
                                          sections=[s["ink"], s["ground"]])


def design(search: str = "twist") -> Design:
    if search not in ("twist", "R"):
        raise ValueError(f"search is 'twist' or 'R', not {search!r}")
    if search == "twist":
        twist = pinned(75.0, 0, 120, step=1.0, unit="deg",
                       why="printed and tested; the solver reports the headroom")
        R = fixed(22.5, "mm", "45 mm across, the reference ball's size; on 40 mm the white "
                             "channels, 2 mm less the clearance, come out under a wall's width "
                             "where the twist is undone near the rim")
        objective, lock = maximize(twist), Path(__file__).with_name("solved.lock")
    else:
        twist = fixed(75.0, "deg", "printed and tested: as steep as the widths allow")
        R = free(18.0, 30.0, step=0.5, unit="mm",
                 why="searched: the smallest ball that holds the hoop")
        objective, lock = minimize(R), None
    v = {
        "twist": twist,
        "R": R,
        "inset": fixed(0.88, "", "the sign fills 88% of the ball; outside it the white hoop, "
                                 "3.5 mm at the middle: more sign, a thinner hoop"),
        "wall": fixed(1.6, "mm", "strips and gaps held to 1.6 mm, not the 1.2 mm print limit: "
                                 "the ground's strips are tall and thin"),
        "gap": fixed(0.2, "mm", "square to the helical walls"),
        "sweep": fixed(0.1, "mm", "the hole swept along the screw each way: the strips' sides "
                                  "far out slant most, their layers step out and rubbed; from "
                                  "0.12 the white strips beside the frets pinch under 1.6 mm, "
                                  "from 0.15 the corners by the ring's cuts sharpen"),
    }
    hoop = Measure("hoop", "section", lambda env, b: b.sphere.radius - (
        b.top.seam_r(max(RINGS)) + b.seam.lattice.xy_gap)) > 3.4
    behind = Measure("behind meander", "mesh", lambda env, b: b.features["band"].min_gap(
        b.assembled()["ink"], 3.0) - b.seam.lattice.xy_gap) >= 2.3
    cons = [
        _widths("ink", "strokes held to the wall width, at the ball's every section"),
        _widths("ground", "the white strips are tall and thin; this is what stops the twist"),
        Constraint("joint invariants", "section",
                   lambda env, b: b.seam.lattice.check_invariants(),
                   "gap, wall and the helix's slope within the print limits (45 deg)"),
        hoop.because("3.5 nominal; 2.5 mm strands peeled off"),
        behind.because("the meander is cut 0.7 deep into the hoop: 2.35 mm behind it"),
        _one_piece("ink"),
        _one_piece("ground"),
        Constraint("moves", "mesh", _moves,
                   "the parts keep the whole gap, slid along the screw either way"),
    ]
    return Design(NAME, v, objective, _build, cons, lock_file=lock,
                  variant="base" if search == "twist" else "R")


DESIGN = design()
