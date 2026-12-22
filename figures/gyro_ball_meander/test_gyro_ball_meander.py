"""The gyroscope ball. Its rings and printability are checked in checks/."""
from dataclasses import replace

import pytest
from manifold3d import Manifold

from figures.gyro_ball_meander import model as f
from figures.gyro_ball_meander.design import DESIGN, SEGMENTS, design
from ulzy3d.ornaments import MEANDER

E = DESIGN.lock().env
R, MID = E["ball_radius_mm"], E["height_mm"] / 2


def ball(r) -> Manifold:
    return Manifold.sphere(r, SEGMENTS).translate((0, 0, MID))


def test_names_match_the_solids():
    assert f.PIECE.part_names() == list(f.PIECE.solids()) == ["ball", "ring1", "ring2"]


def test_the_middle_is_open():
    hole = Manifold.cylinder(99, E["open_middle_mm"] / 2 - 0.05, -1, 96, True)
    assert all((hole ^ m).volume() == 0 for m in f.PIECE.solids().values())
    assert E["open_middle_mm"] == pytest.approx(2 * f.PIECE.rings.bore_r)


@pytest.mark.parametrize("degs", [(35, 50), (90, 90), (90, 0), (180, 45), (45, 270)])
def test_rings_tumble_within_the_ball(degs):
    outer, *rings = f.PIECE.solids().values()
    solids = [outer, *f.PIECE.rings.tumbled(rings, degs)]
    assert all((a ^ b).volume() < 1e-3 for i, a in enumerate(solids) for b in solids[i + 1:])


def test_meander_goes_round_and_leaves_the_ball_round():
    outer = f.PIECE.solids()["ball"]
    assert (outer - ball(R + 1e-3)).volume() < 1e-6
    skin = outer - ball(R - E["meander_depth_mm"] + 0.05)
    turned = skin.rotate((0, 0, 360 / E["meander_repeats"]))
    assert (skin - turned).volume() < 1e-2 * skin.volume()
    half = skin.rotate((0, 0, 180 / E["meander_repeats"]))
    assert (skin - half).volume() > 0.05 * skin.volume()        # and not just any band


@pytest.mark.parametrize("k", [0, 1])
def test_every_ring_wears_the_meander_and_its_pins_stand_whole(k):
    g, ring = f.PIECE.rings, f.PIECE.solids()[f"ring{k + 1}"]
    grooves = (f.PIECE.grooves(g.balls[k]) - f.PIECE.pads(k)).translate((0, 0, MID))
    assert (grooves ^ ball(g.balls[k])).volume() > 100
    assert (grooves ^ ring).volume() < 1e-3                     # cut in full, but for the pads
    assert (g.pins(k).translate((0, 0, MID)) - ring).volume() < 1e-3


@pytest.mark.parametrize("k", [0, 1])
def test_no_groove_thins_the_wall_behind_a_socket(k):
    """Of the shell the k-th ring turns in."""
    g = f.PIECE.rings
    r = [R, *g.balls][k]
    socket = g.pins(k, g.pin_gap) ^ Manifold.sphere(r - 0.5, SEGMENTS)
    assert socket.min_gap(f.PIECE.grooves(r), 5) >= E["wall_behind_socket_mm"] - 0.02


def test_joint_is_the_one_found_right_in_print():
    """That of soyombo_gyro as printed. In numbers, for a figure may not import another: if that one
    changes, this one need not follow."""
    g = f.PIECE.rings
    assert g.pin_gap == pytest.approx(0.3)
    assert g.play == pytest.approx(0.424, abs=1e-3)
    assert g.gap == pytest.approx(0.524, abs=1e-3)
    assert g.grip == pytest.approx(1.05, abs=0.01)
    assert g.skin - E["meander_depth_mm"] == pytest.approx(1.6)     # wall behind a socket


def test_innermost_ring_is_as_thin_as_the_others():
    inner = f.PIECE.solids()["ring2"]
    assert (inner ^ ball(f.PIECE.hollow_r - 1e-3)).volume() < 1e-6
    assert f.PIECE.hollow_r == pytest.approx(E["inner_ring_radius_mm"] - E["ring_wall_mm"])


# ------------------------------------------------------------------ the design

def test_every_number_and_rule_says_what_it_rests_on():
    for k, v in DESIGN.vars.items():
        assert v.source != "fixed" and v.why, k
    for c in DESIGN.constraints:
        assert c.basis != "unsaid" and c.why, c.name


def test_lock_is_todays_solution():
    assert E == pytest.approx(DESIGN.solve("section").env, rel=1e-9)


@pytest.mark.slow
def test_lock_meets_every_rule():
    assert DESIGN.refused(**E) == []


def test_a_wider_pin_gap_is_one_change():
    """If a print sticks: gaps, pins and walls follow, and the pins keep their grip."""
    env = (d := design(choices={"pin_gap_mm": 0.4})).solve("section").env
    rings = d.build(d, env).rings
    assert rings.grip == pytest.approx(E["pin_grip_mm"])
    assert rings.skin == pytest.approx(E["wall_behind_socket_mm"] + E["meander_depth_mm"])
    assert env["height_mm"] < E["height_mm"]


@pytest.mark.parametrize("choices", [
    *({"pin_grip_mm": x} for x in (0.6, 0.8, 1.0, 1.2, 1.5)),
    *({"pin_gap_mm": x} for x in (0.25, 0.33, 0.35, 0.4)), {"ring_count": 1}])
def test_settings_near_these_are_open(choices):
    """The innermost ring is right at the steepest slope: rounding must not refuse it."""
    assert design(choices=choices).refused("section") == []


SPOILED = [     # only what a user can do: set a choice
    ({"meander_repeats": 3}, "meander fits"),
    ({"wall_behind_socket_mm": 1.0}, "wall under the grooves"),
    ({"pin_grip_mm": 0.3}, "ring invariants"),
    ({"meander_repeats": 12}, "meander lines"),
    ({"meander_wall_deg": 30.0}, "prints without supports"),
    ({"ring_gap_spare_mm": -0.3}, "rings turn"),
]


@pytest.mark.slow
@pytest.mark.parametrize("change, rule", SPOILED, ids=[rule for _, rule in SPOILED])
def test_a_setting_breaks_the_rule_behind_it(change, rule):
    d = design(choices=change)
    assert rule in {e.split(":")[0] for e in d.feasible(d._env(), "mesh")}


def test_no_rule_is_there_that_nothing_can_break():
    assert {rule for _, rule in SPOILED} == {c.name for c in DESIGN.constraints}


@pytest.mark.parametrize("choices", [{"ball_radius_mm": 8.0}, {"ring_count": 0}, {"ring_count": 9},
                                     {"pin_gap_mm": 3.0}, {"meander_depth_mm": 20.0}])
def test_extreme_settings_are_refused_but_never_an_error(choices):
    d = design(choices=choices)
    rules = {c.name for c in d.constraints} | {"cannot be built"}
    errs = d.refused()
    assert errs and all(e.split(":")[0] in rules for e in errs)


def test_lock_is_stale_when_redrawn():
    redrawn = replace(MEANDER, outline=MEANDER.outline.translate((0, 0.1)))
    with pytest.raises(ValueError, match="stale lock"):
        design(meander=redrawn).lock()
