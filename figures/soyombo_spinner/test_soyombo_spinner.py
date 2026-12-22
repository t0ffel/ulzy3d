"""The Soyombo spinner. Its bearing and printability are checked in checks/."""
from dataclasses import replace

import numpy as np
import pytest
from manifold3d import CrossSection, JoinType, Manifold

from figures.soyombo_spinner import figure
from figures.soyombo_spinner import model as f
from figures.soyombo_spinner.design import DESIGN, design
from ulzy3d import plate
from ulzy3d.flat import parts
from ulzy3d.flat.drawings import DRAWINGS, Drawings
from ulzy3d.emblem import FLAME, FLAME_CLOUD, MOON, MOON_CLOUD, MOON_SCROLL, moon_circles
from ulzy3d.limits import DEFAULT_LIMITS

E = DESIGN.lock().env
R, OUT = E["sun_radius_mm"], f.PIECE.outlines

# part: volume, surface area. Recorded again when the flame's scale was worked out from the balance,
# 0.2036 for 0.2035, and the sun's radius made 23.3 for 23.3022; before that: body (10556.197933,
# 8237.621932), inner (1880.824144, 1942.670574). And again when the cord's hole became 3 mm across,
# every figure's, for 2.5, and the flame 0.204 to make up for it: body (10555.660986, 8237.971214).
# And when the scroll was read from its drawing and bent, its grooves' edges a little other: body
# (10555.054831, 8245.358743). And when the licks were made to follow the flame's outline: body
# (10555.759533, 8245.205216); and to end by their distance from it: body (10557.347568,
# 8243.377594). And when the races' rails were made 1.4 mm deep, for 1.1, to hold the rollers: body
# (10557.887285, 8242.298823), inner (1879.46006, 1942.439552), roller0 (142.112464, 202.910164). And
# when 14 rollers in a cage took the place of 18 without: body (10707.794618, 8309.713151), inner
# (1998.688202, 2009.592961), roller0 (126.439759, 200.396304).
SHAPES = {
    "body": (10489.202046, 8319.70924),
    "inner": (1836.193832, 1999.146276),
    "cage": (1125.301767, 2422.80402),
    "roller0": (116.9841, 188.450484),
}


def test_shapes_are_todays():
    solids = f.PIECE.solids()
    for part, want in SHAPES.items():
        got = solids[part].volume(), solids[part].surface_area()
        assert got == pytest.approx(want, rel=1e-5), part


def test_names_match_the_solids():
    assert f.PIECE.part_names() == list(f.PIECE.solids())


def test_pieces_are_made_only_when_asked_for():
    def make():
        raise AssertionError("built")
    p = figure.SoyomboSpinner(f.PIECE.bearing, OUT, make)
    assert p.part_names() and p.summary()


def test_sun_is_a_hole():
    b = f.PIECE.bearing
    hole = Manifold.cylinder(20, b.bore_r - 0.1).translate((0, 0, -5))
    assert all((hole ^ m).volume() < 1e-6 for m in f.PIECE.solids().values())
    assert b.bore_r > R / 2


# ------------------------------------------------------------------ flame and moon

def test_moon_horns_end_below_the_suns_centre():
    (_, _, _, top) = OUT.moon.bounds()
    assert -R / 3 < top < 0


def test_flame_is_the_drawing_off_the_race():
    assert OUT.flame.area() == pytest.approx(FLAME.outline.area() * E["flame_scale"] ** 2)
    assert OUT.flame.bounds()[1] == pytest.approx(R + E["flame_distance_mm"], abs=0.01)


def test_flame_has_three_tongues_the_middle_one_tallest():
    flame = OUT.flame
    x0, y0, x1, y1 = flame.bounds()

    def tongues(y):
        return len((flame ^ CrossSection.square((100, 0.1)).translate((-50, y))).decompose())
    middle = flame ^ CrossSection.square((0.3 * (x1 - x0), 99)).translate((-0.15 * (x1 - x0), y0))
    side_tip = (flame - middle).bounds()[3]
    assert middle.bounds()[3] == y1 > side_tip + 5
    assert tongues(side_tip - 2) == 3 and tongues(side_tip + 1) == 1


def test_hangs_upright_by_a_hole_in_the_flame():
    x0, y0, x1, _ = OUT.eye.bounds()
    assert x0 == pytest.approx(-x1) and y0 > R          # over the sun, the centre of mass
    r = E["cord_hole"] / 2
    cord = Manifold.cylinder(20, r - 0.05).translate((0, y0 + r, -5))
    assert all((cord ^ m).volume() < 1e-6 for m in f.PIECE.solids().values())
    around = OUT.eye.offset(E["cord_bevel_mm"] + DEFAULT_LIMITS.min_xy_wall, JoinType.Round)
    assert (around - OUT.flame.offset(-E["edge_bevel_mm"])).area() < 1e-6     # a full wall all round
    assert (around ^ OUT.flame_ornament).area() < 1e-6


# ------------------------------------------------------------------ balance

def test_balanced_scale_finds_the_zero_and_gives_up():
    assert parts.balanced_scale(lambda s: 128 * (s - 0.2), (0.19, 0.22)) == 0.2
    for never in (lambda s: 1 + s * s, lambda s: 1.0, lambda s: s + 5):
        with pytest.raises(ValueError, match="no flame balances"):
            parts.balanced_scale(never, (0.19, 0.22))


@pytest.mark.parametrize("choices", [{}, {"sun_radius_mm": 25.0}, {"flat_thickness_mm": 5.0},
                                     {"flame_distance_mm": 2.0}])
def test_any_spinner_is_balanced(choices):
    d = design(choices=choices)
    body = d.build(d, d._env()).solids()["body"]
    assert abs(plate.centre_of_mass(plate.from_manifold(body))[1]) < 0.02


def test_a_flame_that_cannot_balance_is_refused():
    errs = design(choices={"flame_distance_mm": 1e4}).refused("algebra")
    assert errs and errs[0].startswith("cannot be built")


# ------------------------------------------------------------------ ornament

def test_moon_scroll_is_even_and_shrinks_towards_the_horns():
    assert (OUT.scroll - OUT.scroll.mirror((1, 0))).area() < 1e-3
    _, thick = parts.moon_chart(np.column_stack([np.linspace(0, 4, 9), np.zeros(9)]), R)
    assert (np.diff(thick) < 0).all()


def test_moon_chart_spans_the_moon():
    u = np.linspace(-3, 3, 13)
    for v, (y, r) in zip((-0.5, 0.5), moon_circles(R)):
        p, _ = parts.moon_chart(np.column_stack([u, np.full_like(u, v)]), R)
        assert np.hypot(p[:, 0], p[:, 1] - y) == pytest.approx(r)


def test_licks_run_where_they_were_drawn_by_hand():
    left, right, middle = parts.licks(FLAME, clear=6.5, above=77)
    for line, points in ((left, [(-46, -6), (-46, 16), (-38, 35), (-41, 48)]),
                         (middle, [(4, 80), (3, 90), (-2, 100)])):
        for p in points:
            assert np.hypot(*(line - p).T).min() < 2.5, p
    assert right == pytest.approx(left * (-1, 1), abs=1.0)
    assert left[0, 1] < left[-1, 1] and middle[0, 1] >= 76


def test_a_flame_drawn_elsewhere_is_the_same_spinner():
    by = (30, -20)
    moved = replace(FLAME, outline=FLAME.outline.translate(by),
                    marks={k: replace(m, at=tuple(np.add(m.at, by))) for k, m in FLAME.marks.items()})
    d = design(draw=Drawings(flame=moved))
    assert d._env()["flame_scale"] == E["flame_scale"]
    a, b = d.build(d, d._env()).outlines, OUT
    for one, other in ((a.flame, b.flame), (a.flame_ornament, b.flame_ornament)):
        assert (one - other).area() + (other - one).area() < 0.05


def test_bent_follows_the_moon_and_is_even():
    bar = CrossSection.square((3, 1)).translate((0, -0.5))      # the strip's full height
    got = parts.bent(bar, R)
    assert (got - parts.moon_section(R).offset(0.02)).area() < 0.05
    assert (got - got.mirror((1, 0))).area() < 1e-3
    holed = parts.bent(bar - CrossSection.circle(0.2).translate((1, 0)), R)
    assert 10 < got.area() - holed.area() < 40 and holed.num_contour() == 3


# ------------------------------------------------------------------ the design

def test_every_number_and_rule_says_what_it_rests_on():
    for k, v in DESIGN.vars.items():
        assert v.source != "fixed" and v.why, k
    for c in DESIGN.constraints:
        assert c.basis != "unsaid" and c.why, c.name


def test_names_say_their_units():
    ends = {"mm": "_mm", "deg": "_deg"}
    for k, v in DESIGN.vars.items():
        if v.source != "limit":
            assert k.endswith(ends.get(v.unit, "")) and (v.unit or not k.endswith(tuple(ends.values()))), k


def test_the_race_ends_where_the_sun_does():
    assert f.PIECE.bearing.outer_r == pytest.approx(R, abs=1e-9)


@pytest.mark.slow
def test_lock_meets_every_rule():
    assert DESIGN.refused(**DESIGN.lock().env) == []


def shifted(d, by):
    """Its outline moved, its marks left behind."""
    return replace(d, outline=d.outline.translate(by))


def shorter(cloud, reach=0.5):
    """Cut off `reach` mm from the race."""
    near = CrossSection.circle(cloud.marks["ring"].r * (1 + reach / R), 160)
    return replace(cloud, outline=cloud.outline ^ near, engraving=cloud.engraving ^ near)


def narrow(cloud):
    """Its middle 4 mm alone."""
    strip = CrossSection.square((4 * 100 / R, 999), True)
    return replace(cloud, outline=cloud.outline ^ strip, engraving=cloud.engraving ^ strip)


TWO_TONGUES = replace(FLAME, outline=FLAME.outline - CrossSection.square((40, 200)).translate((-68, 10)))

# what a user can do, a setting or a redrawing; the rule it breaks; the tier to ask up to
SPOILED = [
    (dict(roller_radius_mm=3.3), "bearing invariants", "section"),     # no wall left
    (dict(roller_step_mm=1.7), "bearing invariants", "section"),
    (dict(roller_step_mm=0.5), "bearing invariants", "section"),
    (dict(roller_count=17.5), "whole numbers", "algebra"),
    (dict(engraving_layers=3.5), "whole numbers", "algebra"),
    (dict(engraving_layers=13), "webs bear", "algebra"),
    (dict(cord_height_in_flame=85), "wall round the cord", "section"),
    (dict(edge_bevel_mm=1.6), "engraving leaves a rim", "section"),
    (dict(small_flame_size=0.15), "engraving leaves no slivers", "section"),
    (dict(roller_count=16), "bars thick enough", "algebra"),
    (dict(roller_step_mm=1.1), "races hold the rollers", "section"),       # as printed: loose
    (dict(flame_distance_mm=-0.5), "apart on the front", "mesh"),
    (dict(roller_step_mm=1.7), "prints without supports", "mesh"),
    (Drawings(moon_scroll=replace(MOON_SCROLL, outline=MOON_SCROLL.outline.offset(-3))),
     "grooves wide enough", "section"),
    (Drawings(moon_scroll=shifted(MOON_SCROLL, (0, 40))), "drawings keep what they must", "algebra"),
    (Drawings(flame_cloud=narrow(FLAME_CLOUD)), "webs wide enough", "section"),
    (Drawings(moon_cloud=narrow(MOON_CLOUD)), "webs wide enough", "section"),
    (Drawings(flame_cloud=shorter(FLAME_CLOUD)), "webs join", "mesh"),
    (Drawings(moon_cloud=shorter(MOON_CLOUD)), "webs join", "mesh"),
    (Drawings(flame_cloud=shorter(FLAME_CLOUD, 1.6)), "webs wide enough", "section"),   # it touches
    (Drawings(moon_cloud=shorter(MOON_CLOUD, R / 6 + 0.1)), "webs wide enough", "section"),
    (dict(flame_distance_mm=2.9), "webs wide enough", "section"),
    (Drawings(flame=TWO_TONGUES), "flame has three tongues", "algebra"),
    (dict(flame_distance_mm=6.0), "webs join", "mesh"),     # too far for its cloud
    (dict(most_lean_deg=3), "bearing works", "mesh"),
    (Drawings(moon=replace(MOON, outline=MOON.outline.scale((1.05, 1)))), "moon as drawn", "algebra"),
    (Drawings(flame=shifted(FLAME, (0, 3))), "drawings keep what they must", "algebra"),
]
ONLY_CODE = {"balanced"}       # nothing a user can set breaks these


def refusals(change, upto):
    d = design(choices=change) if isinstance(change, dict) else design(draw=change)
    return d.feasible(d._env(), upto)


@pytest.mark.parametrize("change, rule, upto", SPOILED, ids=[f"{r}-{i}" for i, (_, r, _) in enumerate(SPOILED)])
def test_a_setting_or_a_redrawing_breaks_the_rule_behind_it(change, rule, upto):
    errs = refusals(change, upto)
    assert rule in {e.split(":")[0] for e in errs}, errs


def test_no_rule_is_there_that_nothing_can_break():
    assert {rule for _, rule, _ in SPOILED} | ONLY_CODE == {c.name for c in DESIGN.constraints}


def test_only_a_choice_can_be_chosen():
    for name in ("cage_bar_mm", "min_gap", "R"):
        with pytest.raises(ValueError, match="is no choice"):
            design(choices={name: 1.0})


@pytest.mark.parametrize("choices", [{"sun_radius_mm": 6.0}, {"roller_count": 3}, {"roller_radius_mm": 9.0},
                                     {"flat_thickness_mm": 0.5}, {"roller_gap_mm": 0.0},
                                     {"cord_height_in_flame": 500}])
def test_extreme_settings_are_refused_or_fine_but_never_an_error(choices):
    d = design(choices=choices)
    rules = {c.name for c in d.constraints} | {"cannot be built"}
    assert all(e.split(":")[0] in rules for e in d.refused())


def test_lock_is_stale_when_redrawn():
    wider = replace(FLAME, outline=FLAME.outline.scale((1.01, 1)))
    with pytest.raises(ValueError, match="stale lock"):
        design(draw=Drawings(flame=wider)).lock()


def test_lock_is_stale_when_only_the_strip_is_moved():
    x0, y0, x1, y1 = MOON_SCROLL.strip
    moved = Drawings(moon_scroll=replace(MOON_SCROLL, strip=(x0, y0 + 0.1, x1, y1 + 0.1)))
    assert {k for k, v in moved.hashes().items() if v != DRAWINGS.hashes()[k]} == {"moon_scroll"}


@pytest.mark.parametrize("name, values", [
    ("sun_radius_mm", (23.2, 23.4, 23.7, 24.0, 24.2, 24.5, 25.0, 26.0)),
    ("flame_distance_mm", (1.2, 1.4, 1.6, 1.7, 1.9, 2.0)),
    ("flat_thickness_mm", (5.0, 5.5, 7.0)),
    ("cord_height_in_flame", (47, 49, 51)),
])
def test_what_is_free_to_change_is(name, values):
    refused = {x: errs for x in values if (errs := design(choices={name: x}).refused("section"))}
    assert refused == {}


def test_a_smaller_sun_leaves_the_cages_bars_no_feet():
    """Unless its rollers are slimmer as well."""
    small = {"sun_radius_mm": 23.0}
    assert design(choices=small).refused("section") == [
        "bearing invariants: bars' feet 0.74 mm < min_bed_contact 0.80 mm"]
    assert design(choices={**small, "roller_radius_mm": 2.9}).refused("section") == []


def test_every_drawing_is_checked_and_hashed():
    names = [d.name for d in DRAWINGS.sources]
    assert set(DRAWINGS.hashes()) == set(names) and len(names) == len(set(names))
