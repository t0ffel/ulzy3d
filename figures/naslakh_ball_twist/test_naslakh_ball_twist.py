"""The naslakh ball: what is special to it. Its screw, widths and printing are checked in
checks/ through its joint and `supported_below`."""
import hashlib
import json
import math
import os
from dataclasses import replace

import numpy as np
import pytest
from manifold3d import CrossSection, JoinType

from figures.naslakh_ball_twist import design as source
from figures.naslakh_ball_twist import model as f
from figures.naslakh_ball_twist.design import DESIGN, Drawings, design
from ulzy3d.ball import Stereographic
from ulzy3d.design import Infeasible, scan
from ulzy3d.drawings import Mark
from ulzy3d.joints.lattice import _thickest, narrow
from ulzy3d.naslakh import NASLAKH, rings
from ulzy3d.ornaments import MEANDER

P = f.PIECE
R = P.sphere.radius
RING_IN, RING_OUT = rings(NASLAKH)


def built(**env):
    """The ball through its design, with some of its variables changed."""
    return DESIGN.build(DESIGN, {**DESIGN.lock().env, **env})


def mesh_hashes(piece) -> dict[str, str]:
    """Part name -> first 16 hex of sha256(vertices + triangles), C-contiguous."""
    return {
        name: hashlib.sha256(np.ascontiguousarray(v).tobytes()
                             + np.ascontiguousarray(t).tobytes()).hexdigest()[:16]
        for name, (v, t) in zip(piece.part_names(), piece.parts())
    }


@pytest.mark.skipif(bool(os.environ.get("CI")),
                    reason="byte hashes hold only on the machine that recorded them")
def test_meshes_are_todays():
    # Both re-recorded when the sign became a drawing, the sign's arcs read at 160 sides; before
    # that: 84798de42777bf56/b46ff5299633b33d. Ground when the meander's ground became as deep low
    # down as in the middle; before that: d3e899b2fd6412de. Both when the notch became a finger's
    # catch, 1 mm into the ring (it was 1.08); before that, at twist 76:
    # c4752764d7e279c4/edeacc61aa145d0d; at 75: 48cef9b80ae9a444/581d9781f1b2c89d, recorded when
    # the empty cuts left the composition; before that, at 62713cf: 67452386.../64ba598f...
    assert mesh_hashes(P) == {"ink": "81d9fc0f61ae9bf7", "ground": "955aefd31ea05028"}


def test_shapes_are_todays():
    """Volume and surface area of each part: what the hashes above check, on any machine.
    Both re-recorded when the sign became a drawing, the sign's arcs read at 160 sides; before
    that: ink (17802.349629, 19940.268249), ground (23794.831244, 22835.837302). Ground when the
    meander's ground became 0.7 deep all over, 0.60 low down until then; before that:
    (23808.150641, 22815.876333). Both when the notch became 1 mm into the ring; before that, at
    twist 76: ink (17793.79626, 19949.763293), ground (23807.142802, 22815.963764); at 75
    (recorded at 45e8f56 before the split): ink (17794.022842, 19928.897024), ground
    (23828.237194, 22797.276217)."""
    got = {n: (m.volume(), m.surface_area()) for n, m in P.assembled().items()}
    want = {"ink": (17802.050852, 19940.702439), "ground": (23792.466048, 22836.642125)}
    assert got.keys() == want.keys()
    for part, (vol, area) in want.items():
        assert got[part] == (pytest.approx(vol, rel=1e-5), pytest.approx(area, rel=1e-5)), part


def test_summary_is_todays():
    # as it was before the ball was composed from its steps, at today's solved twist
    assert P.summary() == ("naslakh_ball_twist: 45 mm ball of 2 parts, ornament and ground, "
                           "that screw together, 76 deg of twist; supports under the lower half")
    assert source.summary(R, 0.0).endswith("sliding straight; supports under the lower half")


def test_names_match_the_solids():
    assert P.part_names() == list(P.solids()) == list(P.assembled()) == ["ink", "ground"]


def test_printed_parts_are_those_of_the_closed_ball_with_open_bottoms():
    """Nothing added to print them: each part's foot is open where the other's columns go."""
    for name, m in P.solids().items():
        assert m.volume() == pytest.approx(P.assembled()[name].volume(), rel=1e-5), name
        foot = m.slice(0.1)
        assert len(foot.decompose()) > 1                        # strips, held by a brim
        assert foot.area() < 0.6 * math.pi * P.sphere.foot_r ** 2


def test_a_45_mm_ball_on_two_feet():
    for name, m in P.solids().items():
        x0, y0, z0, x1, y1, z1 = m.bounding_box()
        assert z0 == pytest.approx(0, abs=1e-6) and z1 <= 2 * R
        assert m.slice(0.1).area() > 40, name                  # on the bed, with a brim
    assert 2 * R == 45.0 and 2 * P.sphere.foot_r == 22.0


@pytest.mark.parametrize("r", [2.5, 6.0, 9.5, 13.0, 15.5])
def test_from_above_the_ink_is_the_naslakh(r):
    """Out to where the twist is wholly undone (r < R / sqrt 2), the strokes seen on top are the
    sign's, with its lower stub; the ground is the rest, less the clearance."""
    drawn = NASLAKH.place(*NASLAKH.on_ring(P.top.scale))
    ring = CrossSection.circle(r, 512) - CrossSection.circle(r - 0.3, 512)
    z = math.sqrt(R * R - r * r) - 0.05
    ink, ground = (P.assembled()[k].slice(z) ^ ring for k in ("ink", "ground"))
    wrong = (ink - drawn) + (drawn ^ ring) - ink
    assert wrong.area() < 0.02 * ring.area()
    assert (ground ^ drawn).area() < 0.005 * ring.area()
    assert (ink + ground).area() > 0.8 * ring.area()           # the clearance at seams, no more


def test_twist_widths_and_gap():
    j, env = P.seam.lattice, DESIGN.lock().env
    assert env["twist_deg"] == 76.0 and env["sign_in_balls"] == 0.88 and j.wall == 1.6
    assert P.top.scale == 0.88 * R
    assert P.screw.rate == pytest.approx(env["twist_deg"] / (2 * P.sphere.radius))
    assert j.helix_deg(j.wall_r) < 35
    assert j.xy_gap > j.gap


def test_no_slivers_the_slicer_would_leave_out():
    """Thinner than a bead (0.4 mm) and bigger than a dab: none in any layer where the ball's
    side is steeper than 45 deg, so no knife edge where a part meets it at a slant. (Nearer the
    poles every layer of a dome ends in such a rim, and it prints as top or bottom skin.)"""
    steep = R / math.sqrt(2)
    for name, m in P.assembled().items():
        for z in [k * 0.25 for k in range(-int(4 * steep), int(4 * steep) + 1)]:
            cs = m.slice(z)
            thin = cs - cs.offset(-0.2, JoinType.Round).offset(0.25, JoinType.Round)
            big = [p.area() for p in thin.decompose() if p.area() > 0.1]
            assert not big, (name, z, big)


def test_the_white_hoop_is_thick_and_ends_in_ledges_three_beads_wide():
    """2.5 mm at most and 0.8 at its ledges, its strands peeled off, worst at the lower ledge
    over the supports. 3.4 is today's ball, kept from slipping; not a limit."""
    inner = P.top.seam_r(RING_OUT) + P.seam.lattice.xy_gap
    assert R - inner > 3.4                                       # at the middle
    out = CrossSection.circle(R + 1, 384) - CrossSection.circle(inner - 0.05, 384)
    end = DESIGN.lock().env["hoop_ledge_mm"]
    z = math.sqrt(R * R - (inner + end) ** 2)
    assert 9.5 < z < 10.0
    for side in (1, -1):
        ledge = P.assembled()["ground"].slice(side * (z - 0.05)) ^ out
        assert ledge.area() > 0.9 * math.pi * 2 * inner * end
        assert (P.assembled()["ground"].slice(side * (z + 0.05)) ^ out).is_empty()


def test_the_black_ring_is_as_wide_as_the_strokes_across():
    assert RING_OUT - RING_IN == pytest.approx(0.10)


def test_soyombo_meander_round_the_middle_leaves_the_hoop_a_wall():
    a, cut = P.assembled(), P.features["band"]
    assert len(cut.decompose()) == 6
    assert (cut ^ a["ink"]).volume() < 1e-6                     # on the white part only
    behind = cut.min_gap(a["ink"], 3.0) - P.seam.lattice.xy_gap  # hoop left behind the cut
    # today's ball, not a limit. 2.3 asserted and 2.35 measured until the meander's ground became
    # 0.7 deep low on the band too, where it was 0.60; 2.235 since
    assert behind >= 2.2
    _, _, z0, _, _, z1 = cut.bounding_box()
    assert -5.5 < z0 < -4.5 and 4.5 < z1 < 5.5                  # ~10 mm, on the middle


def test_the_meanders_ground_is_as_deep_low_down_as_in_the_middle():
    """It was 0.60 at the bottom of the band, for 0.70 asked."""
    for z in (-4.4, -3.5, 0.0, 3.5):
        p = np.vstack(P.features["band"].slice(z).to_polygons())
        assert R - np.sqrt((p ** 2).sum(1) + z * z).min() == pytest.approx(0.7, abs=0.015), z


def test_flat_ring_underneath_notched_to_pull_and_bevelled_feet():
    """Pushing and pulling, not turning, takes it apart: the black ring's underside is flat, a
    notch round its side to catch a finger, all within the ring, so the parts still screw apart
    both ways. The top keeps the ball's curve. No dish, no grip notches."""
    a, h, d = P.assembled(), P.features["flat_z"], P.top.scale
    s = RING_OUT * d                                            # the ring's outside
    lip, notch = (DESIGN.lock().env[k] for k in ("lip_mm", "notch_mm"))
    assert 13 < h < 14.5
    band = CrossSection.circle(s, 512) - CrossSection.circle(RING_IN * d + 0.1, 512)
    flat = (a["ink"].slice(-h + 0.05) + a["ground"].slice(-h + 0.05)) ^ band
    assert flat.area() > 0.9 * band.area()                      # whole, both colours
    for k in ("ink", "ground"):
        assert (a[k].slice(-h - 0.05) ^ band).is_empty()
    assert a["ink"].bounding_box()[3] <= s + 0.01               # nothing past the ring
    z = -h + lip + 0.1                                          # in the notch
    ink = a["ink"].slice(z) ^ CrossSection.circle(s + 1, 512)
    assert (ink - CrossSection.circle(s - notch + 0.3, 512)).is_empty()
    under = a["ink"].slice(-h + lip - 0.1)                      # the lip it pulls on
    assert (under ^ (CrossSection.circle(s, 512) - CrossSection.circle(s - 1, 512))).area() > 50
    top = math.sqrt(R * R - (RING_IN * d + 1) ** 2)             # top: still the ball's curve
    assert P.sphere.solid().slice(top - 0.3).area() == pytest.approx(
        (a["ink"].slice(top - 0.3) + a["ground"].slice(top - 0.3)).offset(0.15, JoinType.Round)
        .area(), rel=0.03)


def test_side_walls_swept_for_the_layer_steps():
    """The hole swept 0.1 mm along the screw each way, on the figure's own sections: the black
    turns that much further in the white before a wall meets it, 2 * rate * 0.1 deg more play;
    side walls widened by r * rate * 0.1, round seams not; nothing of the unswept hole outside it but what simplify moves at
    corners; and the strips keep their 1.6 mm, which from 0.12 on the white strips beside the
    frets would not."""
    assert P.seam.sweep == 0.1
    plain = built(sweep_mm=0.0)
    wide, slim = P.seam.sections["hole"], plain.seam.sections["hole"]
    assert (slim - wide.offset(0.01, JoinType.Miter)).is_empty()

    def play(b):                                       # deg the ground turns freely, both ways
        ink, ground = b.seam.sections["ink"], b.seam.sections["ground"]
        ends = []
        for way in (1, -1):
            lo, hi = 0.0, 3.0
            for _ in range(20):
                m = (lo + hi) / 2
                lo, hi = (m, hi) if (ink ^ ground.rotate(way * m)).area() < 1e-6 else (lo, m)
            ends.append(lo)
        return sum(ends)
    rate, sweep, wall = P.screw.rate, P.seam.sweep, P.seam.wall
    assert play(P) - play(plain) == pytest.approx(2 * rate * sweep, abs=0.01)

    # Turned by up to a either way, the hole grows by a * r |dr| along each bit of its outline:
    # a side wall by its whole run out, a round seam (dr = 0) not at all. So the area it gains
    # is a times the sum of r |dr| round the unswept outline; 1 um more on the round seams
    # alone would be 2% more.
    r_dr = sum(np.abs(np.roll(r2, -1) - r2).sum() / 2
               for r2 in ((np.asarray(q) ** 2).sum(1) for q in slim.to_polygons()))
    assert (wide - slim).area() == pytest.approx(math.radians(rate * sweep) * r_dr, rel=0.01)
    ring_cut = P.top.seam_r(RING_OUT)
    for k in ("ink", "ground"):
        assert not narrow(P.seam.sections[k], wall), k
    assert narrow(built(sweep_mm=0.12).seam.sections["ground"], wall)

    # narrow passes the cusps an opening by half a wall leaves in corners (the ring's arc tips,
    # the white tips by its inner seam: corners of 45 to 55 deg). Swept, a section may lose
    # only a sliver as thin as the sweep's own widening more than unswept, nowhere more.
    def opened_off(cs):
        return cs - cs.offset(-wall / 2, JoinType.Round).offset(wall / 2, JoinType.Round)

    def new_loss(sweep, k):
        unswept = opened_off(plain.seam.sections[k]).offset(0.05, JoinType.Round)
        return opened_off(built(sweep_mm=sweep).seam.sections[k]) - unswept
    widening = math.radians(rate) * sweep * ring_cut
    for k in ("ink", "ground"):
        assert _thickest(new_loss(sweep, k), 1.0) < widening + 0.01, k
    assert _thickest(new_loss(0.15, "ground"), 1.0) > 0.3          # there it takes more


# -- the figure as a design ---------------------------------------------------------------

def test_lock_is_fresh():
    """By the sections' rules; test_mesh_tier_holds asks the rest of the same answer, and the
    best by the sections that holds in full is the best in full."""
    got, pinned = DESIGN.solve("section").as_lock(), json.loads(DESIGN.lock_file.read_text())["base"]
    assert got == pinned, "re-solved differs from solved.lock: run `make solve FIG=naslakh_ball_twist`"


def test_names_say_their_units():
    ends = {"mm": "_mm", "deg": "_deg", "N": "_n", "MPa": "_mpa"}
    for d in (DESIGN, design("ball_radius_mm")):
        for k, v in d.vars.items():
            if v.source != "limit":
                assert k.endswith(ends.get(v.unit, "")) and (
                    v.unit or not k.endswith(tuple(ends.values()))), k


def test_only_a_choice_can_be_chosen():
    assert design(choices={"lip_mm": 1.2}).vars["lip_mm"].value == 1.2
    assert design(choices={"strip_width_mm": 1.5}).vars["strip_width_mm"].value == 1.5   # an override is picked too
    for name in ("wall", "notch_mm", "min_gap", "twist_deg"):
        with pytest.raises(ValueError, match="is no choice; those are"):
            design(choices={name: 1.0})


def test_what_is_searched_is_no_choice_and_is_said_before_anything_is_solved(monkeypatch):
    monkeypatch.setattr(source.Design, "solve", lambda *a: pytest.fail("solved"))
    said = []
    for name in ("ball_radius_mm", "wall"):
        with pytest.raises(ValueError, match=f"'{name}' is no choice; those are") as e:
            design("ball_radius_mm", choices={name: 22.0})
        said.append(str(e.value).replace(name, "", 1))
    assert said[0] == said[1] and "ball_radius_mm" not in said[0]


def test_a_changed_choice_is_not_built_from_the_old_lock():
    with pytest.raises(ValueError, match="stale lock.*strip_width_mm"):
        design(choices={"strip_width_mm": 1.5}).lock()


def test_explain_prints_by_sections():
    out = DESIGN.lock().explain()
    heads = [out.index(f"\n{h}") for h in ("Solved", "Yours: size and looks", "Yours: feel",
                                            "Settled")]
    assert heads == sorted(heads) and "more variables, worked out or limits" in out


def test_the_radius_is_searched_at_the_twist_of_the_same_choices():
    assert design("ball_radius_mm").vars["twist_deg"].expr.eval({}) == 76.0
    other = design("ball_radius_mm", choices={"strip_width_mm": 1.7})   # solved anew, not today's 76
    assert other.vars["twist_deg"].expr.eval({}) == 56.0


def test_the_radius_is_searched_at_the_twist_of_the_same_drawings():
    """A sign without its ring holds at no twist: today's 76 would be another drawing's."""
    with pytest.raises(Infeasible, match="drawings keep what they must"):
        design("ball_radius_mm", draw=Drawings(sign=replace(NASLAKH, marks={})))


def test_a_sign_drawn_to_another_scale_and_place_is_the_same_ball():
    m = NASLAKH.marks["ring"]
    moved = replace(NASLAKH, outline=NASLAKH.outline.scale((2, 2)).translate((7, -3)),
                    marks={"ring": Mark((2 * m.at[0] + 7, 2 * m.at[1] - 3), 2 * m.r)})
    d = design(draw=Drawings(sign=moved))
    a = d.build(d, DESIGN.lock().env).seam.sections["ink"]
    b = P.seam.sections["ink"]
    assert (a - b).area() + (b - a).area() < 1e-3


@pytest.mark.parametrize("draw", [
    Drawings(sign=replace(NASLAKH, outline=NASLAKH.outline.offset(0.5))),
    Drawings(band=replace(MEANDER, outline=MEANDER.outline.offset(0.05)))])
def test_lock_is_stale_when_redrawn(draw):
    with pytest.raises(ValueError, match="stale lock"):
        design(draw=draw).lock()


@pytest.mark.parametrize("draw, which", [
    (Drawings(sign=replace(NASLAKH, marks={})), "sign"),
    (Drawings(sign=replace(NASLAKH, outline=NASLAKH.outline.scale((1.05, 1)))), "sign"),
    (Drawings(band=replace(MEANDER, tile=None)), "band")])
def test_a_spoiled_drawing_still_makes_a_design_only_not_from_the_old_lock(draw, which):
    """So that a rule can name what is wrong with it."""
    d = design(draw=draw)
    with pytest.raises(ValueError, match=f"stale lock.*{which}"):
        d.lock()


def test_another_chart_is_built_and_judged_by_the_rules_not_by_the_old_lock(monkeypatch):
    """Stereographic: the ring comes out 1.15 mm wide, under the wall. Its rules say so."""
    env = DESIGN.lock().env
    monkeypatch.setattr(source, "CHART", Stereographic())
    d = design()
    with pytest.raises(ValueError, match="stale lock.*chart Orthographic.*-> Stereographic"):
        d.lock()
    b = d.build(d, env)
    assert b.top.seam_r(RING_OUT) - b.top.seam_r(RING_IN) == pytest.approx(1.152, abs=1e-3)
    assert all(len(m.decompose()) == 1 for m in b.assembled().values())
    errs = d.feasible(env, "mesh")
    assert {e.split(":")[0] for e in errs} == {"ink widths", "ground widths", "hoop ledge",
                                               "ring behind notch", "moves"}


def test_twist_solved_to_76_the_ground_stops_77():
    s = DESIGN.solve("section")
    assert s.env["twist_deg"] == 76.0 and s.headroom == {"twist_deg_max": 76.0}
    assert s.binding == ["ground widths"]
    (_, errs), = scan(DESIGN, [77])
    assert errs and all(m.startswith("ground widths") for m in errs)


@pytest.mark.slow
def test_feasibility_only_worsens_above_the_solved_twist():
    ok = [not e for _, e in scan(DESIGN, range(75, 121))]
    assert ok == sorted(ok, reverse=True)          # all True, then all False
    assert 75 + ok.count(True) - 1 == 76


def test_wide_enough_for_a_wall_is_wide_enough_for_every_thinner_one():
    """Once not so: `narrow` misread some corners' cusps, at 1.37 and 1.53 among others."""
    for k in ("ink", "ground"):
        bad = [w for w in np.arange(1.2, 1.6, 0.01) if narrow(P.seam.sections[k], w)]
        assert not bad, (k, bad)


@pytest.mark.slow
def test_no_holes_below_the_solved_twist_nor_above_the_least_ball():
    """The same misreading made lone holes, at twist 56 and R 23.25, 25.1 and more."""
    assert not [x for x, e in scan(DESIGN, range(0, 77)) if e]
    env = DESIGN.lock().env
    assert not [r for r in np.arange(22.5, 30, 0.05)
                if DESIGN.feasible(DESIGN._env(twist_deg=env["twist_deg"], ball_radius_mm=float(r)))]


@pytest.mark.slow
def test_the_question_turned_round_is_stopped_by_the_ground():
    """A': twist fixed at the solved 76, the smallest ball. The ground's widths stop it just
    under the 22.5 chosen; the hoop is nowhere near the one that peeled."""
    d = design("ball_radius_mm")
    s = d.solve("section")
    assert s.env["ball_radius_mm"] == pytest.approx(22.45) and s.binding == ["ground widths"]
    (_, errs), = scan(d, [22.25])
    assert errs and not any(m.startswith("hoop") for m in errs)


@pytest.mark.slow
def test_the_same_design_slides_straight_at_no_twist():
    assert DESIGN.refused(twist_deg=0.0) == []


def test_every_number_and_rule_says_what_it_rests_on():
    for which in (DESIGN, design("ball_radius_mm")):
        unsaid = [k for k, v in which.vars.items() if v.source == "fixed" or not v.why]
        unsaid += [c.name for c in which.constraints if c.basis == "unsaid" or not c.why]
        assert not unsaid, unsaid
    assert DESIGN.vars["strip_width_mm"].of == DESIGN.vars["ring_ledge_mm"].of == 1.2


def test_the_print_limits_are_in_the_lock_even_those_only_rules_use():
    d = design()
    with pytest.raises(ValueError, match="stale lock.*max_slope_deg 45.0 -> 20"):
        replace(d, limits=replace(d.limits, max_slope_deg=20)).lock()


def test_what_was_chosen_is_not_listed_as_a_physical_limit():
    out = DESIGN.lock().explain(all=True)
    sections = out.split("\nRULES, DESIGN CHOICES")[0]
    chosen, rest = out.split("\nRULES, DESIGN CHOICES")[1].split("\nRULES, PHYSICAL LIMITS")
    physical = rest.split("\nRULES, FUNCTION")[0]
    limits = sections.split("\nLimits")[1]
    for name in ("ball_radius_mm =", "sign_in_balls =", "strip_width_mm =", "ring_ledge_mm ="):
        assert f"\n  {name}" in sections.split("\nLimits")[0] and f"\n  {name}" not in limits, name
    for name in ("ground widths [", "stands without a brim ["):
        assert f"\n  {name}" in chosen and f"\n  {name}" not in physical, name
    for name in ("min_gap =", "finger_catch ="):
        assert f"\n  {name}" in limits, name
    for name in ("hoop ledge [", "hoop [section, a print failed]"):
        assert f"\n  {name}" in physical and f"\n  {name}" not in chosen, name


# -- the rules, and what each refuses -----------------------------------------------------

TWIST = DESIGN.lock().env["twist_deg"]
SIGN, UNIT = NASLAKH, NASLAKH.marks["ring"].r
(CX, CY) = SIGN.marks["ring"].at


def on_sign(s: CrossSection) -> CrossSection:
    """Drawn in a disc of radius 1 about the origin, put where the sign's disc is."""
    return s.scale((UNIT, UNIT)).translate((CX, CY))


STUBLESS = Drawings(sign=replace(SIGN, outline=SIGN.outline - on_sign(
    CrossSection.square((0.3, 0.06), True).translate((0, -0.115)))))        # the lower band falls off
CLOSED = Drawings(sign=replace(SIGN, outline=SIGN.outline + on_sign(
    CrossSection.circle(0.95, 160) - CrossSection.circle(0.85, 160))))      # no way out for the ground
OVAL = Drawings(sign=replace(SIGN, outline=SIGN.outline.scale((1.05, 1))))

SPOILED = [     # what a user can do: set a choice, or redraw
    ({"sign_in_balls": 1.0}, "ground widths"),
    ({"strip_width_mm": 2.2}, "ink widths"),                # the ring, 1.98 wide, too; narrower strokes from 1.7
    ({"ring_ledge_mm": 1.2}, "ring behind notch"),
    ({"foot_radius_mm": 3.0}, "stands without a brim"),
    ({"ring_ledge_mm": 0.1}, "ring ledges"),
    ({"lip_mm": 0.2}, "lip holds a pull"),
    ({"lip_mm": 15.0}, "notch clear of the hoop"),
    ({"lip_mm": 3.0}, "notch clear of the hoop"),           # 4.0 of the 3.86 there is
    ({"strip_width_mm": 1.0}, "joint invariants"),
    ({"meander_repeats": 12}, "meander lines"),             # cells 0.98
    ({"meander_repeats": 6.5}, "meander meets"),
    ({"meander_repeats": 0}, "meander meets"),
    ({"meander_wall_deg": 10.0}, "prints without supports above the middle"),
    ({"sign_in_balls": 1.0}, "hoop"),
    ({"meander_depth_mm": 2.2}, "behind meander"),
    ({"foot_radius_mm": 20.0}, "flat above the bed"),
    (STUBLESS, "ink one piece"),
    (CLOSED, "ground one piece"),
    (OVAL, "drawings keep what they must"),
]
# Only a change of code can break these. "moves" too, by another chart:
# test_another_chart_is_built_and_judged_by_the_rules_not_by_the_old_lock
BROKEN_IN_CODE = {"hoop ledge": {"hoop_ledge_mm": 0.2}, "finger catch": {"notch_mm": 0.3},
                  "foot edges": {"foot_bevel_mm": 0.0}}


@pytest.mark.slow
@pytest.mark.parametrize("change, rule", SPOILED, ids=[rule for _, rule in SPOILED])
def test_a_setting_or_a_redrawing_breaks_the_rule_behind_it(change, rule):
    d = design(choices=change) if isinstance(change, dict) else design(draw=change)
    tier = next(c.tier for c in d.constraints if c.name == rule)
    assert rule in {e.split(":")[0] for e in d.feasible(d._env(twist_deg=TWIST), tier)}


@pytest.mark.parametrize("rule, change", BROKEN_IN_CODE.items(), ids=list(BROKEN_IN_CODE))
def test_a_number_changed_breaks_the_rule_behind_it(rule, change):
    env = {**DESIGN.lock().env, **change}
    c, = (c for c in DESIGN.constraints if c.name == rule)
    assert not c.check(DESIGN.lock().env, P)
    assert c.check(env, DESIGN.build(DESIGN, env))


def test_no_rule_is_there_that_nothing_can_break():
    assert {r for _, r in SPOILED} | set(BROKEN_IN_CODE) | {"moves"} == {
        c.name for c in DESIGN.constraints}


def test_a_sign_without_a_round_ring_is_named_before_anything_is_built():
    d = replace(design(draw=OVAL), build=lambda *a: pytest.fail("built"))
    errs = d.refused(twist_deg=TWIST)
    assert errs and all(e.startswith("drawings keep what they must: naslakh") for e in errs)


@pytest.mark.parametrize("choices", [
    {"ball_radius_mm": 10.0}, {"foot_radius_mm": 23.0}, {"meander_wall_deg": 80.0},
    {"meander_repeats": 1}, {"meander_repeats": 0}, {"strip_width_mm": 0.0},
    {"meander_depth_mm": 30.0}, {"meander_depth_mm": -0.5}])
def test_extreme_settings_are_refused_by_name_never_an_error(choices):
    d = design(choices=choices)
    errs, rules = d.refused(twist_deg=TWIST), {c.name for c in d.constraints} | {"cannot be built"}
    assert errs and all(e.split(":")[0] in rules for e in errs)


@pytest.mark.slow
def test_refused_is_by_the_twist_solved_for():
    """1.7 mm strips fail at 76 deg and hold at 56; a foot wider than the ball, at none."""
    d = design(choices={"strip_width_mm": 1.7})
    assert d.refused("section", twist_deg=76.0) and not d.refused("section")
    assert "cannot be built" in design(choices={"foot_radius_mm": 23.0}).refused("section")[0]


@pytest.mark.slow
def test_a_redrawn_sign_goes_through_without_a_change_of_code():
    """Its middle band an eighth thicker: every rule asked, at a twist with room to spare."""
    thicker = SIGN.outline + on_sign(CrossSection.square((1.6, 0.112), True))
    assert thicker.area() > 1.005 * SIGN.outline.area()
    d = design(draw=Drawings(sign=replace(SIGN, outline=thicker)))
    assert d.refused(twist_deg=70.0) == []


def test_a_hoop_off_the_ball_leaves_the_notch_no_room_and_raises_nothing():
    """The whole ball the sign: the hoop's ledge would be 0.32 mm outside it."""
    d = design(choices={"sign_in_balls": 1.0})
    errs = d.feasible(d._env(twist_deg=TWIST), "section")
    assert "notch clear of the hoop" in {e.split(":")[0] for e in errs}


def test_the_rules_go_by_the_swapped_signs_own_ring():
    """Every stroke 0.01 of the disc heavier each side: the hoop is thinner by that, and the
    notch's room is between the radii of this ring, not of today's."""
    heavier = 0.01
    d = design(draw=Drawings(sign=replace(SIGN, outline=SIGN.outline.offset(
        heavier * UNIT, JoinType.Round, 2.0, 160))))
    env = DESIGN.lock().env
    b = d.build(d, env)

    def slack(which, piece, rule):
        return next(c for c in which.constraints if c.name == rule).slack(env, piece)

    scale, gap = P.top.scale, P.seam.lattice.xy_gap
    assert slack(DESIGN, P, "hoop") - slack(d, b, "hoop") == pytest.approx(
        heavier * scale, abs=1e-3)

    def room(r_in, r_out):
        up = [math.sqrt(R * R - (r * scale + gap + ledge) ** 2) for r, ledge in (
            (r_in, env["ring_ledge_mm"]), (r_out, env["hoop_ledge_mm"]))]
        return up[0] - up[1] - env["lip_mm"] - env["notch_mm"]
    for which, piece, w in ((DESIGN, P, 0.0), (d, b, heavier)):
        assert slack(which, piece, "notch clear of the hoop") == pytest.approx(
            room(RING_IN - w, RING_OUT + w), abs=5e-3)
    assert room(RING_IN, RING_OUT) == pytest.approx(1.36, abs=5e-3)     # today's, not a limit


@pytest.mark.slow
def test_mesh_tier_holds():
    errs = DESIGN.feasible(DESIGN.lock().env, upto="mesh")
    assert not errs, errs
