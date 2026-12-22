"""The gyroscopic Soyombo. Its rings and printability are checked in checks/."""
from dataclasses import replace

import numpy as np
import pytest
from manifold3d import Manifold

from figures.soyombo_gyro import figure
from figures.soyombo_gyro import model as f
from figures.soyombo_gyro.design import DESIGN, Drawings, design
from ulzy3d.drawings import Mark
from ulzy3d.emblem import FLAME, MOON
from ulzy3d.limits import DEFAULT_LIMITS

E = DESIGN.lock().env


def test_names_match_the_solids():
    assert f.PIECE.part_names() == list(f.PIECE.solids()) == ["body", "ring1", "ring2", "ring3"]


def test_the_middle_is_open():
    hole = Manifold.cylinder(99, E["open_middle_mm"] / 2 - 0.05, -1, 96, True)
    assert all((hole ^ m).volume() == 0 for m in f.PIECE.solids().values())
    assert E["open_middle_mm"] == pytest.approx(14.0, abs=0.05)


@pytest.mark.parametrize("degs", [(35, 40, 30), (90, 90, 90), (90, 0, 0), (180, 45, 270)])
def test_rings_tumble_within_the_whole_figure(degs):
    body, *rings = f.PIECE.solids().values()
    solids = [body, *f.PIECE.rings.tumbled(rings, degs)]
    assert all((a ^ b).volume() < 1e-3 for i, a in enumerate(solids) for b in solids[i + 1:])


def test_a_cord_passes_through_the_flame():
    cord = Manifold.cylinder(30, E["cord_hole"] / 2 - 0.05).translate((*f.PIECE.hang_at, -5))
    assert all((cord ^ m).volume() < 1e-6 for m in f.PIECE.solids().values())


def test_lower_rays_brace_the_moon():
    assert (f.PIECE.attached.rays ^ f.PIECE.attached.moon).volume() > 1


def test_bridges_do_not_reach_the_sockets():
    a, g = f.PIECE.attached, f.PIECE.rings
    socket = g.pins(0, g.pin_gap).translate((0, 0, g.height / 2))
    assert ((a.bridges.moon + a.bridges.flame + a.rays) ^ socket).volume() == 0


def test_attachments_are_made_only_when_asked_for():
    def make():
        raise AssertionError("built")

    p = figure.GyroSoyombo(f.PIECE.rings, make, moon_d=59.0, flame_outline=None, hang_at=np.zeros(2))
    assert p.part_names() and p.summary()


# ------------------------------------------------------------------ the design

def test_every_number_and_rule_says_what_it_rests_on():
    for k, v in DESIGN.vars.items():
        assert v.source != "fixed" and v.why, k
    for c in DESIGN.constraints:
        assert c.basis != "unsaid" and c.why, c.name


def test_lock_is_todays_solution():
    assert DESIGN.lock().env == pytest.approx(DESIGN.solve("section").env, rel=1e-9)


@pytest.mark.slow
def test_lock_meets_every_rule():
    assert DESIGN.refused(**DESIGN.lock().env) == []


def test_a_wider_pin_gap_is_one_change():
    """If a print sticks: the rings' gap follows, and the pins still stop them first."""
    d = design(choices={"pin_gap_mm": 0.4})
    env = d.solve("section").env
    assert env["ring_gap_mm"] == pytest.approx(0.4 * 2 ** 0.5 + E["ring_gap_spare_mm"])
    assert env["wall_behind_socket_mm"] == pytest.approx(E["wall_behind_socket_mm"])


def moved(a, mark, by):
    m = a.marks[mark]
    return replace(a, marks={**a.marks, mark: Mark((m.at[0] + by[0], m.at[1] + by[1]), m.r)})


UNIT = FLAME.marks["ring"].r
# drawn higher than its foot's mark says: the bridge ends short of it
FAR_OFF = Drawings(flame=replace(
    FLAME, outline=FLAME.outline.translate((0, 0.4 * UNIT)),
    marks={**FLAME.marks, "cord": moved(FLAME, "cord", (0, 0.4 * UNIT)).marks["cord"]}))
# narrower: its horns close in on the hoop
CLOSED = Drawings(moon=replace(MOON, outline=MOON.outline.scale((0.8, 1))))

SPOILED = [     # only what a user can do: set a choice, or redraw
    ({"ring_wall_mm": 3.0}, "ring invariants"),
    ({"ray_height_mm": 10.0}, "hoop over the rays"),
    (Drawings(flame=moved(FLAME, "cord", (0.1 * UNIT, 0))), "wall round the cord"),
    ({"ring_gap_spare_mm": -0.3}, "rings turn"),
    ({"ring_height_mm": 15.0}, "prints without supports"),
    (Drawings(flame=moved(FLAME, "cord", (0.06 * UNIT, 0))), "hangs upright"),
    (Drawings(flame=moved(FLAME, "foot", (0, UNIT / 20))), "drawings keep what they must"),
    (CLOSED, "moon stands clear"),
    (FAR_OFF, "bridges join"),
]


@pytest.mark.slow
@pytest.mark.parametrize("change, rule", SPOILED, ids=[rule for _, rule in SPOILED])
def test_a_setting_or_a_redrawing_breaks_the_rule_behind_it(change, rule):
    d = design(choices=change) if isinstance(change, dict) else design(draw=change)
    assert rule in {e.split(":")[0] for e in d.feasible(d._env(), "mesh")}


@pytest.mark.parametrize("choices", [{"hoop_radius_mm": 12.0}, {"ring_count": 0}, {"ring_count": 6},
                                     {"ring_height_mm": 40.0}, {"pin_length_mm": 0.0}])
def test_extreme_settings_are_refused_but_never_an_error(choices):
    d = design(choices=choices)
    rules = {c.name for c in d.constraints} | {"cannot be built"}
    errs = d.refused()
    assert errs and all(e.split(":")[0] in rules for e in errs)


def test_no_rule_is_there_that_nothing_can_break():
    assert {rule for _, rule in SPOILED} == {c.name for c in DESIGN.constraints}


def test_lock_is_stale_when_redrawn():
    with pytest.raises(ValueError, match="stale lock"):
        design(draw=FAR_OFF).lock()


def test_walls_are_no_thinner_than_prints():
    assert E["wall_behind_socket_mm"] >= DEFAULT_LIMITS.min_xy_wall
