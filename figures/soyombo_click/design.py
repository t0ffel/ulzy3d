"""The clicking Soyombo as a design: its variables, the rules it must meet, and what each rests on.

Nothing is searched: what is not picked has a formula, most of them `ClickRing`'s own. A name says
its unit: _mm, _deg; without one it is a plain number.
"""
from collections.abc import Mapping
from pathlib import Path

from manifold3d import CrossSection, JoinType

from ulzy3d.design import Constraint, Design, Measure, choice, choose, derived, limit, minimize
from ulzy3d.design.rules import prints
from ulzy3d.drawings import fingerprint
from ulzy3d.emblem import SEGMENTS, disc
from ulzy3d.flat import rules as flat, solids
from ulzy3d.flat.drawings import DRAWINGS, Drawings
from ulzy3d.flat.solids import LINE
from ulzy3d.joints import ClickRing
from ulzy3d.limits import DEFAULT_LIMITS
from ulzy3d.ornaments import MEANDER

from .face import ringed
from .figure import SoyomboClick

NAME = "soyombo_click"

LIMITS = DEFAULT_LIMITS
LIGHT = 0.01            # mm^2, seen through the front, that is none


# ------------------------------------------------------------------ the piece

def _click(env) -> ClickRing:
    return ClickRing(
        outer_r=env["sun_radius_mm"], bore_r=env["hole_radius_mm"], n_teeth=int(env["clicks"]),
        ring_wall=env["ring_wall_mm"], tooth=env["tooth_mm"], gap=env["ring_gap_mm"],
        rest_gap=env["tip_gap_mm"], finger=env["finger_mm"], finger_h=env["finger_height_mm"],
        finger_deg=env["finger_deg"], tip_r=env["tip_radius_mm"], catch=env["catch_mm"],
        chamfer=env["sun_chamfer_mm"], segments=SEGMENTS)


def _face(env, c: ClickRing) -> CrossSection:
    """The meander's ground, round the middle of the face."""
    return ringed(MEANDER.ground()[0], int(env["meander_repeats"]), (c.bore_r + c.face_r) / 2)


def _builder(draw: Drawings):
    """The solids are made when first asked for: the sections' checks need only the outlines."""
    def build(d, env) -> SoyomboClick:
        o, c = solids.outlines(draw, env), _click(env)
        return SoyomboClick(c, o, _face(env, c), env["engraving_depth_mm"],
                            lambda: solids.flame(draw, env, o) + solids.moon(env, o))
    return build


# ------------------------------------------------------------------ what the rules measure

def _whole(env, b) -> list[str]:
    return [f"{k} = {env[k]:g}" for k in ("clicks", "finger_lines", "meander_repeats", "engraving_layers")
            if env[k] % 1]


def _face_rim(env, b) -> list[str]:
    if b.face.is_empty():
        return ["no meander"]
    c = b.click
    level = disc(0, c.face_r - c.chamfer - LINE) - disc(0, c.bore_r + c.chamfer + LINE)
    out = (b.face - level).area()
    return [f"{out:.3g} mm^2 of the meander less than a line from the sun's edges"] if out > 1e-3 else []


def _face_lines(env, b) -> list[str]:
    """Grooves and what stands between them."""
    x = b.click
    stands = disc(0, x.face_r - x.chamfer) - disc(0, x.bore_r + x.chamfer) - b.face
    errs = []
    for name, s, least in (("grooves", b.face, flat.GROOVE), ("lines", stands, LINE)):
        wide = s.offset(-least / 2, JoinType.Miter).offset(least / 2 + 0.01, JoinType.Miter)
        worst = max((p.area() for p in (s - wide).decompose()), default=0.0)
        if worst >= flat.SLIVER:
            errs.append(f"{worst:.2g} mm^2 of the meander's {name} narrower than {least:g} mm")
    return errs


def _light(env, b) -> float:
    """mm^2 seen through, between the hole and the ring's outside."""
    c, parts = b.click, b.solids()
    seen = (parts["sun"] + parts["body"]).project()
    return (disc(0, c.outer_r - 0.05) - disc(0, c.bore_r + 0.05) - seen).area()


def _clicks(env, b) -> list[str]:
    return [e for j in b.joints() for e in j.check_mechanics(LIMITS)]


# ------------------------------------------------------------------ the design

def design(*, choices: Mapping[str, float] = {}, draw: Drawings = DRAWINGS) -> Design:
    """`choices`: other values for what is picked, by name; `draw`: other drawings."""

    # ---- PHYSICAL LIMITS: print, material, hand; not ours to choose ------------------------
    given = {
        "layer": limit(LIMITS, "layer", "mm", "as sliced"),
        "min_xy_wall": limit(LIMITS, "min_xy_wall", "mm", "three beads"),
        "load_z_wall": limit(LIMITS, "load_z_wall", "mm", "a level skin that bears a load"),
        "cord_hole": limit(LIMITS, "cord_hole", "mm", "across, at the drop's round end"),
    }

    # ---- YOURS: decided on purpose, free to change -----------------------------------------
    looks = {
        "sun_radius_mm": choice(23.3, "mm", "the ring that turns; the emblem is sized from it"),
        "hole_radius_mm": choice(12.4, "mm", "through the sun, to hold it by"),
        "meander_repeats": choice(12, "", "round the sun's face; whole", step=1),
        **flat.looks(),
    }
    feel = {
        "clicks": choice(36, "", "a turn; whole, and a multiple of the three fingers. Others print 18 to "
                                 "46", step=3),
        "finger_lines": choice(4, "", "how hard it clicks: the fingers' thickness in lines of plastic. 3 "
                                      "is soft, 5 firm. Whole, or they are sliced to another thickness", step=1),
    }

    # ---- SETTLED: picked, and any of a range would do --------------------------------------
    settled = {
        "ring_wall_mm": choice(3.2, "mm", "of the ring behind its teeth; the groove for the ridge is cut "
                                          "in it"),
        "tooth_mm": choice(1.0, "mm", "how deep the teeth are"),
        "ring_gap_mm": choice(0.3, "mm", "sun to ring, as the bearings have it"),
        "tip_gap_mm": choice(0.25, "mm", "fingers to teeth, at rest: more, and it rattles between clicks"),
        "finger_height_mm": choice(2.8, "mm", "from the bed, and the teeth's"),
        "finger_deg": choice(49.0, "deg", "round the sun, how long they are"),
        "tip_radius_mm": choice(0.9, "mm", "of their round tips"),
        "catch_mm": choice(0.6, "mm", "how far the ridge that holds the ring reaches under its edges: "
                                      "twice what the ring slides aside"),
        "sun_chamfer_mm": choice(0.4, "mm", "along the edges of the sun's face"),
        **flat.settled(),
    }

    # ---- WORKED OUT ------------------------------------------------------------------------
    click = {"finger_mm": derived(feel["finger_lines"] * LINE, "mm", "the fingers' thickness")}
    emblem = flat.worked_out(draw, given, {**looks, **settled})
    sections = {
        "Yours: size and looks": looks, "Yours: feel": feel, "Settled": settled,
        "Worked out: click": click, "Worked out: emblem": emblem, "Limits": given,
    }
    # each after those it is worked out from
    v = {**given, **{k: x for title, group in sections.items() if title != "Limits"
                     for k, x in group.items()}}

    choose(NAME, v, choices)

    # ---- RULES -----------------------------------------------------------------------------
    wanted = [
        (Measure("front closed", "mesh", _light) < LIGHT).because(
            "the fingers' windows are not seen, nor light through them"),
    ]
    physical = [
        Constraint("click invariants", "section", lambda env, b: b.click.check_invariants(LIMITS),
                   "walls and gaps within the print limits, and fingers that bend, but not too far"),
        Constraint("meander leaves a rim", "section", _face_rim,
                   "it is there, with a line of the sun's face between it and either edge"),
        Constraint("meander wide enough", "section", _face_lines, "its grooves, and what stands between"),
        Constraint("prints without supports", "mesh", prints(LIMITS), "slopes, shelves and islands"),
    ]
    works = [
        Constraint("whole numbers", "algebra", _whole, "no half clicks, lines, repeats or layers"),
        Constraint("it clicks", "mesh", _clicks,
                   "each tooth bends the fingers and lets them go, it turns all round, and the ring "
                   "stays on"),
    ]
    cons = [c.on(basis) for basis, rules in (
        *flat.rules(draw, given, emblem).items(), ("design", wanted), ("physical", physical),
        ("function", works)) for c in rules]
    return Design(NAME, v, minimize(settled["ring_wall_mm"]), _builder(draw), cons,
                  lock_file=Path(__file__).with_name("solved.lock"),
                  drawn={**draw.hashes(), "meander": fingerprint(MEANDER.ground()[0]),
                         "joint": repr(ClickRing()), "segments": SEGMENTS},
                  limits=LIMITS, sections={k: tuple(g) for k, g in sections.items()})


DESIGN = design()
