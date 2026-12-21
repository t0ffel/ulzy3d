"""Drawings kept as SVG files (ulzy3d.drawings): what a redrawing must keep, how they are placed,
and which SVG is read. Nothing here says how a drawing looks: each may be redrawn."""
from dataclasses import replace

import numpy as np
import pytest
from manifold3d import CrossSection

from ulzy3d import drawings
from ulzy3d.drawings import Drawing, Mark, fingerprint, svg_drawing
from ulzy3d.emblem import FLAME, FLAME_CLOUD, MOON, MOON_CLOUD, MOON_SCROLL, RAYS
from ulzy3d.naslakh import NASLAKH, sign_errors
from ulzy3d.ornaments import MEANDER

ALL = (FLAME, MOON, RAYS, MEANDER, NASLAKH, MOON_CLOUD, FLAME_CLOUD, MOON_SCROLL)


# ------------------------------------------------------------------ what each must keep

def test_every_drawing_keeps_what_it_must():
    for a in ALL:
        assert a.check() == [], a.name
    assert sign_errors(NASLAKH) == []                    # its ring round, too
    files = {p.stem for p in drawings.FOLDER.glob("*.svg")}
    assert files == {a.name for a in ALL}                # none lies there unchecked


def without(mark):
    return {k: v for k, v in FLAME.marks.items() if k != mark}


def moved(mark, at):
    return {**FLAME.marks, mark: Mark(at, 1.0)}


(FOOT_X, FOOT_Y), (_, _, RIGHT, TOP) = FLAME.marks["foot"].at, FLAME.outline.bounds()
NOTCH = CrossSection.circle(1).translate((FOOT_X, FOOT_Y + 20))     # well inside the bulb


@pytest.mark.parametrize("change, says", [
    (dict(outline=FLAME.outline - NOTCH), "hole"),
    (dict(outline=FLAME.outline + NOTCH.translate((3 * RIGHT, 0))), "2 outlines"),
    (dict(outline=CrossSection()), "0 outlines"),
    (dict(marks=without("ring")), "no ring"),
    (dict(marks=without("foot")), "no foot"),
    (dict(marks=without("cord")), "no cord"),
    (dict(marks=moved("ring", (0, 0)) | {"ring": Mark((0, 0), 0.0)}), "ring"),
    (dict(marks=moved("foot", (FOOT_X, FOOT_Y - 8))), "foot"),      # off the edge: left behind
    (dict(marks=moved("cord", (3 * RIGHT, TOP))), "cord"),          # outside
    (dict(marks=moved("chord", (0, 0))), "chord"),                  # drawn, and nothing asks for it
])
def test_what_a_redrawing_lost_is_named(change, says):
    errs = replace(FLAME, **change).check()
    assert errs and errs[0].startswith("flame") and says in errs[0]


def test_a_foot_off_the_middle_line_is_named():
    """On the edge, but the bridge runs up the middle."""
    disc = CrossSection.circle(10, 160)
    marks = {"ring": Mark((0, -30), 15.0), "foot": Mark((0, -10), 1.0)}
    a = Drawing("disc", disc, marks, needs={"foot": "edge"})
    assert a.check() == []
    errs = replace(a, marks={**marks, "foot": Mark((10, 0), 1.0)}).check()
    assert len(errs) == 1 and "foot" in errs[0] and "middle" in errs[0]


def test_a_mark_that_is_not_there_is_asked_for_by_name():
    with pytest.raises(ValueError, match="flame.*cord"):
        replace(FLAME, marks=without("cord")).spot("cord", 1.0)
    with pytest.raises(ValueError, match="flame.*ring"):
        replace(FLAME, marks=without("ring")).on_ring(20.0)


@pytest.mark.parametrize("halo", [Mark((5, 0), 100.0), Mark((0, 0), 0.0)])
def test_a_halo_off_the_rings_centre_is_named(halo):
    errs = replace(RAYS, marks={"ring": Mark((0, 0), 112.0), "halo": halo}).check()
    assert errs and errs[0].startswith("rays") and "halo" in errs[0]


# ------------------------------------------------------------------ an engraving, a strip

SQ = CrossSection.square


def cloud(**change):
    return replace(Drawing("cloud", SQ((10, 10)), {"ring": Mark((5, -20), 20.0)},
                           engraving=SQ((2, 2)).translate((4, 4)), engraved=True), **change)


def test_an_engraving_keeps_inside_its_outline_and_is_there_when_asked_for():
    assert cloud().check() == []
    assert "engraving" in cloud(engraving=SQ((2, 2)).translate((9, 4))).check()[0]
    assert "no engraving" in cloud(engraving=None).check()[0]
    assert "nothing asks for" in cloud(engraved=False).check()[0]
    assert np.ravel(cloud().place_engraving(2.0, (1, 0)).bounds()) == pytest.approx((9, 8, 13, 12))


def test_a_strip_may_be_crossed_only_at_the_middle():
    s = Drawing("scroll", SQ((20, 4)).translate((-1, 3)), against="strip", strip=(0, 0, 30, 10))
    assert s.check() == []
    assert np.ravel(s.on_strip().bounds()) == pytest.approx((-0.1, -0.2, 1.9, 0.2))
    for by in ((0, 5), (0, -4), (12, 0)):
        assert "beyond its strip" in replace(s, outline=s.outline.translate(by)).check()[0]
    assert "no strip" in replace(s, strip=None).check()[0]
    assert "without a size" in replace(s, strip=(0, 0, 30, 0)).check()[0]
    with pytest.raises(ValueError, match="scroll: no strip"):
        replace(s, strip=None).on_strip()


def test_the_file_gives_both_paths_and_the_strip(tmp_path):
    p = tmp_path / "x.svg"
    p.write_text('<svg xmlns="http://www.w3.org/2000/svg"><rect id="strip" x="0" y="-10" width="30" height="10"/>'
                 '<path id="outline" d="M1,-1 L9,-1 L9,-9 L1,-9 Z"/><path id="engraving" d="M3,-3 L5,-3 L5,-5 L3,-5 Z"/></svg>')
    d = svg_drawing(p, against="strip", engraved=True)
    assert d.check() == [] and d.strip == (0, 0, 30, 10)
    assert d.engraving.area() == pytest.approx(4)
    assert svg_drawing(p, against="strip").check() == ["x: an engraving that nothing asks for"]


# ------------------------------------------------------------------ a band

def box(x0, y0, x1, y1):
    return CrossSection.square((x1 - x0, y1 - y0)).translate((x0, y0))


def test_a_band_that_does_not_join_is_named():
    x0, y0, x1, y1 = MEANDER.tile
    short = MEANDER.outline ^ box(x0, y0, x1 - 0.3, y1)             # ends before the tile does
    long = MEANDER.outline + box(x1 - 0.5, y0, x1 + 0.5, y0 + 1)
    for outline, says in ((short, "join"), (long, "tile")):
        errs = replace(MEANDER, outline=outline).check()
        assert errs and errs[0].startswith("meander") and says in " ".join(errs)
    assert "no tile" in replace(MEANDER, tile=None).check()[0]


def test_a_slanting_line_joins_and_a_shifted_one_does_not():
    line = CrossSection([[(0, 1), (0, 0), (12, 2), (12, 3)]])
    a = Drawing("band", line, {}, pieces=None, against="tile", tile=(0, 0, 12, 5))
    assert "join" in a.check()[0]
    wave = CrossSection([[(0, 1), (0, 0), (6, 2), (12, 0), (12, 1), (6, 3)]])
    assert replace(a, outline=wave).check() == []


def test_ground_is_the_tile_less_the_drawing():
    ground, height = MEANDER.ground()
    x0, y0, x1, y1 = MEANDER.tile
    assert height == pytest.approx((y1 - y0) / (x1 - x0))
    assert ground.area() == pytest.approx(height - MEANDER.outline.area() / (x1 - x0) ** 2)
    gx0, gy0, gx1, gy1 = ground.bounds()
    assert 0 <= gx0 < gx1 <= 1 and -height / 2 <= gy0 < gy1 <= height / 2
    with pytest.raises(ValueError, match="flame.*tile"):
        FLAME.ground()


# ------------------------------------------------------------------ placed

def test_at_any_size_it_stays_as_far_from_the_ring():
    for a, mark in ((FLAME, "foot"), (MOON, "cradle")):
        for size in (1.0, 0.9, 1.2):
            at = a.spot(mark, *a.on_ring(20.0, size, mark))
            assert np.hypot(*at) == pytest.approx(20.0 + a.gap(mark, 20.0), abs=1e-6)
        assert a.on_ring(20.0, 1.2, mark)[0] == pytest.approx(1.2 * a.on_ring(20.0)[0])


def test_place_scales_then_moves():
    a = Drawing("dot", CrossSection.square((1, 1)), {"corner": Mark((1, 0), 1.0)})
    assert a.place(2, at=(5, 0)).bounds() == pytest.approx((5, 0, 7, 2))
    assert a.spot("corner", 2, at=(5, 0)) == pytest.approx((7, 0))


# ------------------------------------------------------------------ the loader

SQUARE = '<path id="outline" d="M0,0 L4,0 L4,4 L0,4 Z"/>'


def svg(tmp_path, body):
    path = tmp_path / "some.svg"
    path.write_text('<svg xmlns="http://www.w3.org/2000/svg" '
                    'xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" '
                    'xmlns:sodipodi="http://sodipodi.sourceforge.net/DTD/sodipodi-0.dtd" '
                    f'viewBox="0 0 9 9">{body}</svg>')
    return path


def path(d):
    return f'<path id="outline" d="{d}"/>'


@pytest.mark.parametrize("body, says", [
    ('<g transform="scale(2)">' + SQUARE + "</g>", "transform"),
    (SQUARE.replace("<path", '<path transform="scale(2)"'), "transform"),
    (SQUARE.replace("<path", '<path clip-path="url(#a)"'), "clip-path"),
    (path("M0,0 Q1,1 2,0 Z"), "Q"),
    (path("M0,0 A2,1 0 0 1 4,0 Z"), "ellipse"),
    (path("M0,0 L4,0 L4,4"), "not closed"),
    (path("M0,0 L4,0 L4,4 M0,0 L1,0 L1,1 Z"), "not closed"),
    (path("M0,0 L4,0 L4 Z"), "number"),
    (path("L4,0 L4,4 Z"), "M"),
    (path(""), "no outline"),
    ('<circle id="cord" cx="0" cy="0" r="1"/>', "no outline"),
    (SQUARE + SQUARE, "outline"),
    (SQUARE + SQUARE.replace("outline", "path7"), "path7"),
    (SQUARE + '<circle cx="0" cy="0" r="1"/>', "<circle>"),
    (SQUARE + '<circle id="cord" cx="0" cy="0" r="1mm"/>', "1mm"),
    (SQUARE + 2 * '<circle id="cord" cx="0" cy="0" r="1"/>', "cord"),
    (SQUARE + '<rect x="0" y="0" width="1" height="1"/>', "<rect>"),
    (SQUARE + "<text>x</text>", "<text>"),
    (SQUARE + '<defs><path id="outline" d=""/></defs>', "<defs>"),
    (SQUARE + "<g>", "XML"),
])
def test_svg_that_would_be_half_read_is_refused(tmp_path, body, says):
    with pytest.raises(ValueError) as e:
        svg_drawing(svg(tmp_path, body))
    assert "some.svg" in str(e.value) and says in str(e.value)


def test_inkscapes_layers_and_notes_are_read_through(tmp_path):
    a = svg_drawing(svg(tmp_path, "<title>t</title><desc>d</desc><metadata/><defs/>"
                        '<sodipodi:namedview><inkscape:grid/></sodipodi:namedview>'
                        f'<g inkscape:label="Layer 1"><g>{SQUARE}</g></g>'))
    assert a.name == "some" and a.outline.area() == pytest.approx(16)


BACK = "M0,0 L0,4 L4,4 L4,0 Z"
INNER, INNER_BACK = "M1,1 L2,1 L2,2 L1,2 Z", "M1,1 L1,2 L2,2 L2,1 Z"


@pytest.mark.parametrize("d, area", [
    ("M0,0 L4,0 L4,4 L0,4 Z", 16), (BACK, 16),
    ("m0,0 l4,0 l0,4 l-4,0 z", 16),
    ("m 0,0 4,0 0,4 -4,0 z", 16),                        # lines without a letter
    ("M0,0H4V4H0Z", 16), ("m0 0h4v4h-4z", 16),            # as Inkscape writes them
    ("M0,0 L4,0 L4,4 L0,4 L0,0 Z", 16),                   # back at the start by itself
    (f"{BACK} {INNER}", 15), (f"{BACK} {INNER_BACK}", 15),
    ("m0,0 l4,0 l0,4 l-4,0 z m1,1 l1,0 l0,1 l-1,0 z", 15),     # from where the last one began
])
def test_direction_and_the_way_lines_are_written_do_not_matter(tmp_path, d, area):
    out = svg_drawing(svg(tmp_path, path(d))).outline
    assert out.area() == pytest.approx(area)
    assert out.bounds() == pytest.approx((0, -4, 4, 0))        # y turned up


@pytest.mark.parametrize("d", [
    "M-1,0 A1,1 0 0 1 1,0 A1,1 0 0 1 -1,0 Z", "M-1,0 a1,1 0 0 0 2,0 a1,1 0 0 0 -2,0 z",
    "M-1,0a1 1 0 012 0a1 1 0 01-2 0z",                    # flags run into the numbers
    "M0,1 A1,1 0 1 1 1,0 A1,1 0 0 1 0,1 Z",               # the long way round, then the rest
])
def test_arcs_are_circles_of_160_sides(tmp_path, d):
    out = svg_drawing(svg(tmp_path, path(d))).outline
    assert out.area() == pytest.approx(80 * np.sin(2 * np.pi / 160))
    assert out.bounds() == pytest.approx((-1, -1, 1, 1), abs=1e-3)


def test_arc_bulges_to_the_side_it_says(tmp_path):
    for sweep, y in ((1, 1), (0, -1)):                    # 1: clockwise on the screen, so over the top
        out = svg_drawing(svg(tmp_path, path(f"M-1,0 A1,1 0 0 {sweep} 1,0 Z"))).outline
        x0, y0, x1, y1 = out.bounds()
        assert (y1 if y > 0 else y0) == pytest.approx(y, abs=1e-3) and y1 - y0 == pytest.approx(1, abs=1e-3)


def test_cubics_run_as_bezier_has_them(tmp_path):
    for d in ("M0,0 C0,-4 4,-4 4,0 Z", "m0,0 c0,-4 4,-4 4,0 z"):
        out = svg_drawing(svg(tmp_path, path(d))).outline
        assert out.bounds() == pytest.approx((0, 0, 4, 3))
        assert out.area() == pytest.approx(9.6, rel=1e-2)         # 288 t^2 (1-t)^2 from 0 to 1


def test_marks_and_tile_are_read_with_y_up(tmp_path):
    a = svg_drawing(svg(tmp_path, SQUARE + '<circle id="ring" cx="1" cy="2" r="3"/>'
                        '<rect id="tile" x="1" y="2" width="4" height="3"/>'))
    assert a.marks == {"ring": Mark((1, -2), 3)} and a.tile == (1, -5, 5, -2)


# ------------------------------------------------------------------ what a lock holds

def test_a_fingerprint_tells_shapes_and_numbers_but_not_the_last_bits_or_the_order():
    a, b = CrossSection.square((2, 1)), CrossSection.square((1, 1)).translate((5, 0))
    f = fingerprint(a + b, 0.5, [1, 2])
    assert len(f) == 12 and int(f, 16) >= 0
    assert f == fingerprint(b + a, 0.5 + 1e-9, [1.0, 2.0])
    turned = CrossSection([np.roll(a.to_polygons()[0], 1, axis=0)])     # starts at another corner
    assert fingerprint(turned) == fingerprint(a)
    assert fingerprint([-0.0]) == fingerprint([0.0])
    assert len({f, fingerprint(a, 0.5, [1, 2]), fingerprint(a + b, 0.6, [1, 2])}) == 3
