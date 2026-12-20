"""The ball Soyombo. Its socket and printability are checked in checks/."""
from dataclasses import replace
from itertools import combinations

import numpy as np
import pytest
from manifold3d import CrossSection, Manifold

from figures.soyombo_ball import connectors, drawings, figure, parts
from figures.soyombo_ball import model as f
from figures.soyombo_ball.design import DESIGN, design
from ulzy3d.drawings import Mark
from ulzy3d.emblem import FLAME, MOON
from ulzy3d.joints import BayonetSocket
from ulzy3d.limits import DEFAULT_LIMITS
from ulzy3d.ornaments import MEANDER
from ulzy3d.relief import disc_chain, ridge

WALL = DEFAULT_LIMITS.min_xy_wall
E = DESIGN.lock().env
BALL_R, BAND_N, BAND_CUT = E["sun_radius_mm"], int(E["meander_repeats"]), E["meander_depth_mm"]
EDGE, SLOPE = E["relief_edge_height_mm"], E["relief_slope"]


def up_the_middle(section):
    """(lowest, highest) y of a section on x = 0."""
    _, low, _, high = (section ^ CrossSection.square((0.01, 999), True)).bounds()
    return low, high


def test_names_match_the_solids():
    assert f.PIECE.part_names() == list(f.PIECE.solids()) == list(f.PIECE.assembled())


# part: volume, surface area. What the closed figure is today, recorded at e3da103. Body and cap
# re-recorded when the ring's height was worked out, 10.6 for 11, and its lock shared out equally;
# before that: body (7443.282974, 5962.053571), cap (2635.828989, 3208.453634). And again when
# flame, moon and rays were read from their files: finer arcs, the rays' bevel in steps.
SHAPES = {
    "body": (7119.534279, 5888.374460),
    "cap": (2714.995718, 3411.017576),
    "sun1": (6727.283125, 2432.992118),
    "sun2": (6727.283125, 2432.992118),
    "pin": (355.036467, 315.896825),
}


def test_shapes_are_todays():
    got = {n: (m.volume(), m.surface_area()) for n, m in f.PIECE.assembled().items()}
    assert got.keys() == SHAPES.keys()
    for part, want in SHAPES.items():
        assert got[part] == pytest.approx(want, rel=1e-5), part


# ------------------------------------------------------------------ on the plate

def test_loose_parts_lie_apart_on_the_bed():
    parts = f.PIECE.solids()
    for (a, p), (b, q) in combinations(parts.items(), 2):
        assert p.min_gap(q, 2 * figure.SPACE) >= figure.SPACE - 0.01, (a, b)
    for name, p in parts.items():
        assert p.bounding_box()[2] == pytest.approx(0, abs=1e-5), name
        assert p.slice(0.1).area() > 40, name             # sticks to the bed


def test_printed_parts_are_those_of_the_closed_figure():
    for name, p in f.PIECE.solids().items():
        assert p.volume() == pytest.approx(f.PIECE.assembled()[name].volume(), rel=1e-5), name


# ------------------------------------------------------------------ the sun

def test_pin_reaches_well_into_both_halves():
    parts = f.PIECE.assembled()
    halves = parts["sun1"] + parts["sun2"]
    for way in (1, -1):
        assert (parts["pin"].translate((0, 0, way)) ^ halves).volume() > 1e-3


def wide(a, by=1.08, up=0.0):
    """Redrawn: wider, and `up` units further from the ring, its marks moved along."""
    marks = {k: v if k == "ring" else Mark((v.at[0] * by, v.at[1] + up), v.r) for k, v in a.marks.items()}
    return replace(a, outline=a.outline.scale((by, 1)).translate((0, up)), marks=marks)


def wave(up):
    """Another band: a curved line 1/12 of its length wide, its ground open at both ends."""
    h = 5 / 12
    x = np.linspace(-0.5, 1.5, 161)
    line = disc_chain(np.c_[x, up * np.sin(2 * np.pi * x)], np.full(len(x), 0.5 / 12))
    tile = CrossSection.square((1, h)).translate((0, -h / 2))
    return replace(MEANDER, outline=line ^ tile, tile=(0, -h / 2, 1, h / 2))


WAVE = wave(0.07)
# the moon no longer made of circles, the flame 0.04 of the ring's radius further off, another band
UNIT = FLAME.marks["ring"].r
REDRAWN = drawings.drawings_of(flame=wide(FLAME, up=0.04 * UNIT), moon=wide(MOON), band=WAVE)

GROUND = parts.band_ground(BALL_R, drawings.DRAWINGS.band, BAND_N, BAND_CUT, E["meander_wall_deg"])


def test_meander_is_level_with_the_ball():
    """Sunk relief: nothing stands out, and no cut is deeper than the ground."""
    ball = f.PIECE.ball()
    assert (ball - Manifold.sphere(BALL_R + 0.01, 256)).volume() < 1e-3
    crust = Manifold.sphere(BALL_R, parts.SEGMENTS) - Manifold.sphere(BALL_R - BAND_CUT, parts.SEGMENTS)
    assert 0.02 < (GROUND ^ crust).volume() / crust.volume() < 0.25
    below = GROUND ^ Manifold.sphere(BALL_R - BAND_CUT - 0.02, parts.SEGMENTS)
    assert below.volume() < 1e-3


def test_meander_runs_on_from_one_half_to_the_other():
    """It repeats all the way round, across both seams."""
    shell = Manifold.sphere(BALL_R - 0.1, 256) - Manifold.sphere(BALL_R - 0.4, 256)
    # clear of the seams' own chamfers; the band runs about the y axis
    band = shell ^ Manifold.cube((99, 8, 99), True)
    ground = band - f.PIECE.ball()
    turned = ground.rotate((0, 360 / BAND_N, 0))
    assert ground.volume() > 10
    assert (ground - turned).volume() < 0.1 * ground.volume()


def test_rays_point_up():
    cap = f.PIECE.assembled()["cap"]
    assert cap.bounding_box()[4] == pytest.approx(
        drawings.DRAWINGS.rays(E["ring_radius_mm"]).bounds()[3], abs=0.01)


# ------------------------------------------------------------------ flame and moon

def test_flame_and_moon_rise_to_a_ridge():
    flame, moon = ridge(f.PIECE.flame_outline, EDGE, SLOPE), f.PIECE.built.moon
    for m in (flame, moon):
        assert m.slice(EDGE - 0.1).area() == pytest.approx(m.slice(0.1).area(), rel=1e-2)
        assert m.bounding_box()[5] > EDGE + 1.5
    low, high = up_the_middle(drawings.DRAWINGS.moon(E["ring_radius_mm"], E["moon_size"]))
    thick = high - low
    assert moon.bounding_box()[5] == pytest.approx(EDGE + SLOPE * thick / 2, abs=0.05)


def test_a_cord_passes_through_the_flame():
    cord = Manifold.cylinder(30, E["cord_hole"] / 2 - 0.05).translate((*f.PIECE.hang_at, -5))
    assert all((cord ^ m).volume() < 1e-6 for m in f.PIECE.assembled().values())


def test_webs_are_strong_enough():
    """To the flame and to the moon."""
    assert min(f.PIECE.bridges.widths().values()) >= 5 * WALL


# ------------------------------------------------------------------ parts and connectors

def test_sun_is_three_pieces_and_ring_two():
    b = f.PIECE.built
    assert [len(m.decompose()) for m in (b.sun.dome, b.sun.pin, b.ring.hoop, b.ring.cap)] == [1] * 4
    assert list(f.PIECE.assembled()) == ["body", "cap", "sun1", "sun2", "pin"]


def test_only_the_bridges_join_the_body():
    b = f.PIECE.built
    assert len((b.ring.hoop + b.moon + b.flame).decompose()) == 3
    assert len(b.body.decompose()) == 1
    for bridge, its, other in ((b.bridges.moon, b.moon, b.flame), (b.bridges.flame, b.flame, b.moon)):
        assert (bridge ^ its).volume() > 1 and (bridge ^ b.ring.hoop).volume() > 1
        assert (bridge ^ other).volume() == 0


def test_a_bridge_is_judged_the_weak_way_too():
    tip = np.array([[0.0, 30.0]])  # straight out: bends, no twist
    weak, strong = 6 * 25 * 30 / (15 * 3**2), 6 * 25 * 30 / (3 * 15**2)
    s = connectors.bridge_stress(15, 3, tip, 25)
    assert s == pytest.approx(np.hypot(weak, strong), rel=0.02) and s > 4 * strong
    assert connectors.bridge_stress(3, 15, tip, 25) == pytest.approx(s, rel=1e-6)


def test_a_bridge_is_judged_by_twist():
    horn = np.array([[25.0, 0.0]])  # level with the bridge's end, off to the side
    twist = 25 * 25 * (3 + 1.8 * 3 / 15) / (15 * 3**2)
    assert connectors.bridge_stress(15, 3, horn, 25) >= np.sqrt(3) * twist * 0.999


def test_least_width_is_infinite_where_none_will_do():
    tip = np.array([[0.0, 37.2]])
    assert connectors.least_width(0.0, tip, (0.0, 3.2), 25, 25) == np.inf
    assert connectors.least_width(3.8, tip, (0.0, 3.2), 25, 0) == np.inf


def test_least_width_just_holds():
    tip = np.array([[0.0, 37.2]])
    w = connectors.least_width(3.8, tip, (0.0, 3.2), 25, 25)
    assert connectors.bridge_stress(w, 3.8, tip, 25) == pytest.approx(25, rel=1e-4)


def test_drawings_follow_the_ring_and_keep_their_distance():
    d = drawings.DRAWINGS
    for ring_r, size in ((19.3, 1.0), (19.3, 0.9), (23.0, 1.2)):
        to_moon, to_flame = d.gaps(ring_r)
        assert up_the_middle(d.moon(ring_r, size))[1] == pytest.approx(-ring_r - to_moon, abs=0.01)
        assert up_the_middle(d.flame(ring_r, size))[0] == pytest.approx(ring_r + to_flame, abs=0.01)
        assert (CrossSection.circle(0.5).translate(tuple(d.cord(ring_r, size))) - d.flame(ring_r, size)).area() == 0
        assert d.gaps(2 * ring_r) == pytest.approx((2 * to_moon, 2 * to_flame))
        assert d.halo_r(ring_r) / ring_r == pytest.approx(d.halo_r(1.0))


def test_every_drawing_is_checked():
    assert [a.name for a in drawings.DRAWINGS.sources] == ["flame", "moon", "rays", "meander"]


def test_a_hash_tells_a_redrawing():
    d = drawings.DRAWINGS
    moved = replace(d, cord=lambda r, s: d.cord(r, s) + (0.1, 0))
    assert {k for k, v in moved.hashes().items() if v != d.hashes()[k]} == {"cord"}
    crooked = replace(d, flame=lambda r, s: d.flame(r, s if s == 1 else 1.0))  # drawn the same, scaled wrongly
    assert {k for k, v in crooked.hashes().items() if v != d.hashes()[k]} == {"flame"}
    assert set(REDRAWN.hashes()) == set(d.hashes())
    assert {k for k, v in REDRAWN.hashes().items() if v != d.hashes()[k]} == {"flame", "cord", "moon", "gaps", "band"}


def test_a_hash_does_not_hang_on_the_last_bits():
    d, rng = drawings.DRAWINGS, np.random.default_rng(1)

    def shaken(r, s):
        return CrossSection([p + rng.normal(0, 1e-11, p.shape) for p in d.flame(r, s).to_polygons()])
    assert all(replace(d, flame=shaken).hashes() == d.hashes() for _ in range(5))


def test_a_band_is_as_thin_as_its_thinnest_line():
    """The meander's lines and grooves are a cell wide: 1.278 mm at the band's edge."""
    band, wall = drawings.DRAWINGS.band, 1.278
    assert not parts.band_thin(15.0, band, 6, wall - 0.01)
    errs = parts.band_thin(15.0, band, 6, wall + 0.01)
    assert {e.split(":")[0] for e in errs} == {"line", "groove"}
    assert parts.band_thin(15.0, band, 8, WALL)
    assert not parts.band_thin(15.0, WAVE.ground(), 6, WALL)
    steep = parts.band_thin(15.0, wave(0.1).ground(), 6, WALL)
    assert steep and all(e.startswith("groove") for e in steep)     # 1.03 mm at its crests


def test_a_ground_that_runs_on_leaves_no_skin():
    """Cut tile by tile, a wall of nothing would stand between two."""
    ground = parts.band_ground(15.0, WAVE.ground(), 6, 0.7, 50.0)
    assert len(ground.decompose()) == 2             # above the wave and below it


def test_pieces_are_made_only_when_asked_for():
    def make():
        raise AssertionError("built")

    p = figure.BallSoyombo(f.PIECE.socket, make, pin_l=16.0, moon_d=51.5, flame_outline=None,
                           hang_at=(0, 0), bridges=None)
    assert p.part_names() and p.summary()


def test_stress_on_a_finished_bar_is_the_bridges():
    """Cut by cut through a plain bar: worst at its foot, by the same formulas."""
    tip = np.array([[4.0, 30.0]])
    bar = Manifold.cube((15, 33, 3)).translate((-7.5, 0, 0))
    for way in (1, -1):
        s, y = connectors.worst_stress(bar.scale((1, way, 1)), tip * (1, way), 0.2 * way, 29 * way, 25)
        want = connectors.bridge_stress(15, 3, tip - (0, 0.2), 25)
        assert (s, y) == (pytest.approx(want, rel=1e-4), 0.2 * way)


# ------------------------------------------------------------------ the design

def test_every_number_and_rule_says_what_it_rests_on():
    for k, v in DESIGN.vars.items():
        assert v.source != "fixed" and v.why, k
    for c in DESIGN.constraints:
        assert c.basis != "unsaid" and c.why, c.name


def test_names_say_their_units():
    ends = {"mm": "_mm", "deg": "_deg", "N": "_n", "MPa": "_mpa"}
    for k, v in DESIGN.vars.items():
        if v.source != "limit":
            assert k.endswith(ends.get(v.unit, "")) and (v.unit or not k.endswith(tuple(ends.values()))), k


def test_lock_is_todays_solution():
    assert DESIGN.lock().env == pytest.approx(DESIGN.solve("section").env, rel=1e-9)


@pytest.mark.slow
def test_lock_meets_every_rule():
    assert DESIGN.refused(**{k: x for k, x in DESIGN.lock().env.items()}) == []


def test_only_a_choice_can_be_chosen():
    assert design(choices={"moon_size": 1.1}).vars["moon_size"].value == 1.1
    for name in ("ring_radius_mm", "layer", "moonsize"):
        with pytest.raises(ValueError, match="is no choice"):
            design(choices={name: 1.0})


D = drawings.DRAWINGS
LONG_RAYS = replace(D, rays=lambda r: D.rays(r).scale((1.25, 1.25)))
LEANING = replace(D, cord=lambda r, s: D.cord(r, s) + ((10 - 3.5) * r / 112 * s, 0))
FAR_OFF = replace(D, flame=lambda r, s: D.flame(r, s).translate((0, 10)),
                  cord=lambda r, s: D.cord(r, s) + (0, 10))
# one unit off the edge. Not a flame with a hole: that one cannot be built at all
LEFT_BEHIND = drawings.drawings_of(flame=replace(FLAME, marks={
    **FLAME.marks, "foot": Mark((0, FLAME.marks["foot"].at[1] + 1), 1.0)}))

SPOILED = [     # only what a user can do: set a choice, or redraw
    ({"moon_size": 0.8}, "moon stands clear"),
    ({"sun_gap_mm": 0.2}, "gap that rolls"),
    ({"ring_wall_mm": 3.2}, "socket invariants"),
    ({"meander_repeats": 8}, "meander lines"),
    ({"meander_repeats": 7}, "meander meets"),
    ({"meander_wall_deg": 44.0}, "prints without supports"),
    ({"pin_radius_in_suns": 0.4}, "dome over the pin"),
    ({"pin_radius_in_suns": 0.1}, "pin push fit"),
    ({"flame_size": 0.8}, "wall round the cord"),
    ({"halo_depth_mm": 1.4}, "halo on the cap's front"),
    ({"relief_edge_height_mm": 7.0}, "parts apart"),
    (LONG_RAYS, "rays clear"),          # tips 30 mm out, not 24
    (LONG_RAYS, "socket works"),        # the cap jams
    (LEANING, "hangs upright"),
    (LEFT_BEHIND, "drawings keep what they must"),
    (FAR_OFF, "bridges join"),          # flame and cord 10 mm further from the ring
]


@pytest.mark.slow
@pytest.mark.parametrize("change, rule", SPOILED, ids=[rule for _, rule in SPOILED])
def test_a_setting_or_a_redrawing_breaks_the_rule_behind_it(change, rule):
    d = design(choices=change) if isinstance(change, dict) else design(draw=change)
    assert rule in {e.split(":")[0] for e in d.feasible(d._env(), "mesh")}


def test_no_rule_is_there_that_nothing_can_break():
    assert {rule for _, rule in SPOILED} == {c.name for c in DESIGN.constraints}


def test_lock_is_stale_when_the_joints_defaults_change():
    assert DESIGN.drawn["joint"] == repr(BayonetSocket())       # recorded at all
    d = replace(design(), drawn={**DESIGN.drawn, "joint": "another"})
    with pytest.raises(ValueError, match="stale lock"):
        d.lock()


@pytest.mark.slow
def test_a_redrawing_goes_through_without_a_change_of_code():
    d = design(draw=REDRAWN)
    assert all(a.check() == [] for a in REDRAWN.sources)
    assert d.refused() == []                        # every rule, on the solids
    env, ring_r = d.solve("section").env, E["ring_radius_mm"]
    assert env["moon_distance_mm"] == pytest.approx(E["moon_distance_mm"])
    assert env["flame_distance_mm"] == pytest.approx(E["flame_distance_mm"] + 0.04 * ring_r)


@pytest.mark.parametrize("draw", [LONG_RAYS, LEANING, FAR_OFF, REDRAWN])
def test_lock_is_stale_when_redrawn(draw):
    with pytest.raises(ValueError, match="stale lock"):
        design(draw=draw).lock()


# ------------------------------------------------------------------ height and lock

def test_the_ring_is_the_least_that_holds_the_ball():
    assert E["ring_height_mm"] == pytest.approx(10.6)
    s = f.PIECE.socket
    assert s.hold >= E["fall_out_margin_mm"] > replace(s, height=s.height - E["layer"]).hold


def test_the_lock_shares_its_height_and_wall_equally():      # a choice, no claim of strength
    s = f.PIECE.socket
    ledge = s.rim - (s._cone - s.collar_r - s.fit)
    assert (s.height - s.rim, ledge, s.floor) == pytest.approx((2.8, 2.6, 2.8))
    assert (s.collar, s.outer_r - s.channel_r) == pytest.approx((1.45, 1.45))


@pytest.mark.parametrize("choices", [{"fall_out_margin_mm": 0.0}, {"sun_radius_mm": 6.0},
                                     {"ring_wall_mm": 2.0}])
def test_extreme_settings_are_refused_or_fine_but_never_an_error(choices):
    d = design(choices=choices)
    rules = {c.name for c in d.constraints} | {"cannot be built"}
    assert all(e.split(":")[0] in rules for e in d.refused())


@pytest.mark.slow
def test_more_margin_is_a_higher_ring_and_less_play():
    env = design(choices={"fall_out_margin_mm": 0.6}).solve().env
    assert env["ring_height_mm"] == pytest.approx(11.2)
    assert env["sun_in_out_play_mm"] == pytest.approx(0.94, abs=0.005)


@pytest.mark.slow
@pytest.mark.parametrize("gap, height", [(0.25, 10.4), (0.35, 11.0), (0.40, 11.2)])
def test_a_wider_gap_is_one_change(gap, height):
    """The case this design is for: the sun's gap alone changed, and the rest follows."""
    env = design(choices={"sun_gap_mm": gap}).solve().env
    assert env["ring_height_mm"] == pytest.approx(height)
    assert env["ring_radius_mm"] == pytest.approx(19 + gap)
    assert all(env[k] == E[k] for k, v in DESIGN.vars.items()
               if v.source == "choice" and k != "sun_gap_mm")
