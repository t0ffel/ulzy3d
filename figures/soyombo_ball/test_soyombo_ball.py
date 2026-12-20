"""The ball Soyombo. Its socket and printability are checked in checks/."""
from dataclasses import replace
from itertools import combinations

import numpy as np
import pytest
from manifold3d import CrossSection, Manifold

from figures.soyombo_ball import connectors, drawings, figure, parts
from figures.soyombo_ball import model as f
from ulzy3d import plate
from ulzy3d.limits import DEFAULT_LIMITS

WALL = DEFAULT_LIMITS.min_xy_wall
MID = f.SOCKET.height / 2


def test_names_match_the_solids():
    assert f.PIECE.part_names() == list(f.PIECE.solids()) == list(f.PIECE.assembled())


# part: volume, surface area. What the closed figure is today, recorded at e3da103.
SHAPES = {
    "body": (7443.282974, 5962.053571),
    "cap": (2635.828989, 3208.453634),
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

def test_closed_parts_do_not_overlap():
    """Cap and body touch at the rim, the halves of the sun where they meet."""
    for (a, p), (b, q) in combinations(f.PIECE.assembled().items(), 2):
        assert (p ^ q).volume() < 1e-3, (a, b)


def test_pin_is_a_push_fit_that_lines_up_the_halves():
    parts = f.PIECE.assembled()
    halves, pin = parts["sun1"] + parts["sun2"], parts["pin"]

    def hits(q):
        return (q ^ halves).volume() > 1e-3
    assert not hits(pin)
    assert 0 < halves.min_gap(pin, 1.0) <= f.PLAY
    assert hits(pin.rotate((0, 0, 4))) and hits(pin.rotate((0, 0, -4)))
    for way in (1, -1):                                   # both halves reach well over it
        assert hits(pin.translate((0, 0, way)))
    assert f.BALL_R - f.PIN_DEEP - f.PIN_R - f.BAND_CUT >= WALL


GROUND = parts.band_ground(f.BALL_R, drawings.DRAWINGS.band, f.BAND_N, f.BAND_CUT, f.BAND_WALL)


def test_meander_is_level_with_the_ball():
    """Sunk relief: nothing stands out, and no cut is deeper than the ground."""
    ball = f.PIECE.ball()
    assert (ball - Manifold.sphere(f.BALL_R + 0.01, 256)).volume() < 1e-3
    crust = Manifold.sphere(f.BALL_R, parts.SEGMENTS) - Manifold.sphere(f.BALL_R - f.BAND_CUT, parts.SEGMENTS)
    assert 0.02 < (GROUND ^ crust).volume() / crust.volume() < 0.25
    below = GROUND ^ Manifold.sphere(f.BALL_R - f.BAND_CUT - 0.02, parts.SEGMENTS)
    assert below.volume() < 1e-3


def test_meander_runs_on_from_one_half_to_the_other():
    """It repeats all the way round, across both seams."""
    assert f.BAND_N % 2 == 0
    shell = Manifold.sphere(f.BALL_R - 0.1, 256) - Manifold.sphere(f.BALL_R - 0.4, 256)
    # clear of the seams' own chamfers; the band runs about the y axis
    band = shell ^ Manifold.cube((99, 8, 99), True)
    ground = band - f.PIECE.ball()
    turned = ground.rotate((0, 360 / f.BAND_N, 0))
    assert ground.volume() > 10
    assert (ground - turned).volume() < 0.1 * ground.volume()


def test_rays_point_up_and_stay_clear_of_flame_and_moon():
    cap, around = f.PIECE.assembled()["cap"], f.PIECE.built
    around = around.flame + around.moon + around.bridges.moon + around.bridges.flame
    assert cap.bounding_box()[4] == pytest.approx(f.R + drawings.RAY_LONG, abs=0.01)
    for deg in range(0, int(f.SOCKET.turn) + 1, 3):       # also while it is turned shut
        assert cap.rotate((0, 0, deg)).min_gap(around, 1.0) >= f.SOCKET.lift


# ------------------------------------------------------------------ flame and moon

def test_flame_and_moon_rise_to_a_ridge():
    flame, moon = parts.ridged_flame(f.OUTLINE, f.EDGE, f.SLOPE), f.PIECE.built.moon
    for m in (flame, moon):
        assert m.slice(f.EDGE - 0.1).area() == pytest.approx(m.slice(0.1).area(), rel=1e-2)
        assert m.bounding_box()[5] > f.EDGE + 1.5
    thick = f.MOON[1][0] - f.MOON[0][0]
    assert moon.bounding_box()[5] == pytest.approx(f.EDGE + f.SLOPE * thick / 2, abs=0.05)


def test_hangs_upright_by_a_hole_in_the_flame():
    x, y = f.PIECE.hang_at
    parts = [plate.from_manifold(m) for m in f.PIECE.assembled().values()]
    mass = np.array([plate.volume(p) for p in parts])
    cx, cy, _ = mass @ np.array([plate.centre_of_mass(p) for p in parts]) / mass.sum()
    assert y > cy and abs(np.degrees(np.arctan2(x - cx, y - cy))) < 1.5
    cord = Manifold.cylinder(30, f.HANG_R - 0.05).translate((x, y, -5))
    assert all((cord ^ m).volume() < 1e-6 for m in f.PIECE.assembled().values())
    around = CrossSection.circle(f.HANG_R + f.HANG_BEVEL + WALL, 64).translate((x, y))
    assert (around - CrossSection([f.OUTLINE])).area() < 1e-6     # a full wall all round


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
        assert d.flame(ring_r, size).bounds()[1] == pytest.approx(ring_r * 7 / 6, abs=1e-3)
        (_, _), (y, r) = d.moon(ring_r, size)
        assert y - r == pytest.approx(-ring_r * 7 / 6)
    assert d.cord(19.3, 1.0) == pytest.approx((0.603125, 43.539881), abs=1e-6)
    assert d.halo_r(19.3) == pytest.approx(17.6)


def test_a_hash_tells_a_redrawing():
    d = drawings.DRAWINGS
    moved = replace(d, cord=lambda r, s: d.cord(r, s) + (0.1, 0))
    assert {k for k, v in moved.hashes().items() if v != d.hashes()[k]} == {"cord"}
    crooked = replace(d, flame=lambda r, s: d.flame(r, s if s == 1 else 1.0))  # drawn the same, scaled wrongly
    assert {k for k, v in crooked.hashes().items() if v != d.hashes()[k]} == {"flame"}


def test_a_hash_does_not_hang_on_the_last_bits():
    d, rng = drawings.DRAWINGS, np.random.default_rng(1)

    def shaken(r, s):
        return CrossSection([p + rng.normal(0, 1e-11, p.shape) for p in d.flame(r, s).to_polygons()])
    assert all(replace(d, flame=shaken).hashes() == d.hashes() for _ in range(5))


def test_band_cells():
    assert parts.band_cell(15.0, drawings.DRAWINGS.band, 6) == pytest.approx(1.278, abs=1e-3)
    assert parts.band_cell(15.0, drawings.DRAWINGS.band, 8) == pytest.approx(0.969, abs=1e-3)


def test_pieces_are_made_only_when_asked_for():
    def make():
        raise AssertionError("built")

    p = figure.BallSoyombo(f.SOCKET, make, pin_l=16.0, moon_d=51.5, flame_outline=None,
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
