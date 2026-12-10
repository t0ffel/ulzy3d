"""The G-code checker itself, on hand-written G-code: no slicer needed."""
import math

import numpy as np
import pytest
from manifold3d import Manifold

from ulzy3d import plate
from ulzy3d.slicecheck import Body, check, load_bodies, parse_gcode, seg_dist

W, H = 0.4, 0.2     # mm, bead width, layer height


def block(x0, x1, y0, y1, z0, z1):
    return Manifold.cube((x1 - x0, y1 - y0, z1 - z0)).translate((x0, y0, z0))


def loop(x0, x1, y0, y1, grow=0.0):
    """Outer wall of a rectangle: beads just inside its outline (grow: that much too far out)."""
    d = W / 2 - grow
    x0, x1, y0, y1 = x0 + d, x1 - d, y0 + d, y1 - d
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]


def gcode(tmp_path, layers):
    """layers: per layer a list of (feature, points)."""
    out = ["G90", "M83"]
    for k, paths in enumerate(layers, 1):
        out += ["; CHANGE_LAYER", f"; Z_HEIGHT: {k * H:.2f}", f"; LAYER_HEIGHT: {H}"]
        for feature, pts in paths:
            out += [f"; FEATURE: {feature}", f"; LINE_WIDTH: {W}", "G1 X%.3f Y%.3f" % pts[0]]
            out += ["G1 X%.3f Y%.3f E.1" % p for p in pts[1:]]
    path = tmp_path / "t.gcode"
    path.write_text("\n".join(out) + "\n")
    return parse_gcode(path)


def wall(*rect, **kw):
    return "Outer wall", loop(*rect, **kw)


A, B = (0, 5, 0, 5), (5.4, 10, 0, 5)     # 0.4 mm apart
PAIR = [Body("a", block(*A, 0, 1)), Body("b", block(*B, 0, 1))]


# ------------------------------------------------------------------ parser

def test_parser_keeps_only_extrusion(tmp_path):
    p = tmp_path / "t.gcode"
    p.write_text("M83\n; CHANGE_LAYER\n; Z_HEIGHT: 0.2\n; LAYER_HEIGHT: 0.2\n; FEATURE: Bridge\n"
                 "; LINE_WIDTH: 0.42\nG1 X1 Y1\nG1 X3 E.5\nG1 X5 E-.8\nG1 X6\n; LAYER_HEIGHT: 0.4\n"
                 "G1 E.8\nG1 Y4 E.5\n")
    tp = parse_gcode(p)
    assert tp.seg.tolist() == [[1, 1, 3, 1], [6, 1, 6, 4]]
    assert tp.layers.tolist() == [[0.2, 0.2]]      # the bridge's own height is not the layer's
    assert set(tp.w) == {0.42}


def test_parser_reads_orca_tags_and_absolute_e(tmp_path):
    p = tmp_path / "t.gcode"
    p.write_text("M82\nG92 E0\n;LAYER_CHANGE\n;Z:0.4\n;HEIGHT:0.2\n;TYPE:Outer wall\n;WIDTH:0.45\n"
                 "G1 X1 Y0 E1\nG1 X2 Y0 E1\nG1 X3 Y0 E1.5\n")
    tp = parse_gcode(p)
    assert tp.seg.tolist() == [[0, 0, 1, 0], [2, 0, 3, 0]]
    assert tp.features == ["Outer wall"] and tp.layers.tolist() == [[0.4, 0.2]]


@pytest.mark.parametrize("move, length", [("G3 X0 Y5 I-5 J0 E1", 2.5), ("G2 X0 Y5 I-5 J0 E1", 7.5),
                                          ("G3 X5 Y0 I-5 J0 E1", 10)])
def test_parser_follows_arcs(tmp_path, move, length):
    p = tmp_path / "t.gcode"
    p.write_text(f"M83\n; CHANGE_LAYER\n; Z_HEIGHT: 0.2\nG1 X5 Y0\n{move}\n")
    tp = parse_gcode(p)
    assert tp.lengths().sum() == pytest.approx(length * math.pi, rel=1e-3)
    assert np.hypot(*tp.seg[:, 2:].T) == pytest.approx(5)


def test_segment_distance():
    a0, a1 = np.array([[0., 0], [0, 0], [0, 0]]), np.array([[2., 0], [2, 0], [2, 0]])
    b0, b1 = np.array([[1., -1], [1, .5], [3, 1]]), np.array([[1., 1], [1, 2], [3, 5]])
    assert seg_dist(a0, a1, b0, b1) == pytest.approx([0, .5, math.sqrt(2)])


def test_bodies_come_back_from_the_3mf(tmp_path):
    plate.write_3mf({"two": [plate.from_manifold(b.solid) for b in PAIR]}, tmp_path / "t.3mf")
    back = load_bodies(tmp_path / "t.3mf")
    assert [b.name for b in back] == ["two/0", "two/1"]
    assert [b.solid.volume() for b in back] == pytest.approx([b.solid.volume() for b in PAIR])


# ------------------------------------------------------------------ fusion

def test_clean_print_passes(tmp_path):
    r = check(gcode(tmp_path, [[wall(*A), wall(*B)]] * 5), PAIR)
    assert not r.fusions and not r.dropouts and not r.support_mm
    assert r.min_margin == pytest.approx(0.4, abs=1e-3)
    assert r.bead_margin == pytest.approx(0.4, abs=1e-3)
    assert r.misregistered == 0 and r.top_missing == pytest.approx(0, abs=1e-6)


@pytest.mark.parametrize("feature", ["Sparse infill", "Gap infill", "Brim", "Custom"])
def test_catches_bead_across_the_gap(tmp_path, feature):
    layers = [[wall(*A), wall(*B)] for _ in range(5)]
    layers[2].append((feature, [(2, 2.5), (8, 2.5)]))
    r = check(gcode(tmp_path, layers), PAIR)
    assert (2, feature, ("a", "b")) in {(f.layer, f.feature, f.bodies) for f in r.fusions}
    assert {f.layer for f in r.fusions} == {2}


@pytest.mark.parametrize("path", [[(2, 2.5), (12, 2.5)], [(2, 2.5), (6.5, 7), (12, 2.5)]],
                         ids=["straight", "bent"])
def test_catches_string_across_a_wide_gap(tmp_path, path):
    """3 mm apart: no point of the path is near both bodies."""
    far = (8, 13, 0, 5)
    layers = [[wall(*A), wall(*far)] for _ in range(5)]
    pair = [PAIR[0], Body("b", block(*far, 0, 1))]
    assert not check(gcode(tmp_path, layers), pair).fusions
    layers[2].append(("Bridge", path))
    r = check(gcode(tmp_path, layers), pair)
    assert [(f.layer, f.feature, f.bodies) for f in r.fusions] == [(2, "Bridge", ("a", "b"))]


def test_catches_beads_meeting_inside_the_gap(tmp_path):
    """Each wall swells 0.21 mm into a 0.4 mm gap: neither reaches the other body."""
    r = check(gcode(tmp_path, [[wall(*A, grow=0.21), wall(*B, grow=0.21)]] * 5), PAIR)
    assert r.min_margin > 0.15 and r.bead_margin == pytest.approx(-0.02, abs=2e-3)
    assert {f.layer for f in r.fusions} == set(range(5))
    ok = check(gcode(tmp_path, [[wall(*A, grow=0.19), wall(*B, grow=0.19)]] * 5), PAIR)
    assert not ok.fusions


# ------------------------------------------------------------------ dropout

STEM = (2, 3, 2, 3)
DUMBBELL = [Body("d", block(*A, 0, 1) + block(*STEM, 0.9, 2.1) + block(*A, 2, 3))]


def dumbbell(skip=()):
    """15 layers: foot, stem, head; the wall is missing on the layers in skip."""
    return [[] if k in skip else [wall(*(STEM if 5 <= k < 10 else A))] for k in range(15)]


def test_whole_stem_passes(tmp_path):
    assert not check(gcode(tmp_path, dumbbell()), DUMBBELL).dropouts


@pytest.mark.parametrize("skip", [{7}, {6, 7}, {9}, {5, 6, 7, 8, 9}])
def test_catches_severed_stem(tmp_path, skip):
    """Also where the layer has no extrusion at all, and right under the wide head."""
    r = check(gcode(tmp_path, dumbbell(skip)), DUMBBELL)
    assert [d.layer for d in r.severed()] == [max(skip)]
    assert {d.layer for d in r.dropouts} == skip


def test_missing_top_is_a_tip_and_missing_bottom_a_start(tmp_path):
    r = check(gcode(tmp_path, dumbbell({14})), DUMBBELL)
    assert [d.kind for d in r.dropouts] == ["tip"]
    r = check(gcode(tmp_path, dumbbell({0})), DUMBBELL)
    assert [d.kind for d in r.dropouts] == ["start"]


def test_catches_truncated_print(tmp_path):
    r = check(gcode(tmp_path, dumbbell()[:8]), DUMBBELL)
    assert r.top_missing == pytest.approx(1.4)


@pytest.mark.parametrize("missing, lasting", [(2, 0), (4, 2)])
def test_open_wall_counts_once_it_lasts(tmp_path, missing, lasting):
    """One side of the square has no wall on `missing` layers running."""
    layers = [[("Outer wall", loop(*A)[:-1] if 3 <= k < 3 + missing else loop(*A))]
              for k in range(10)]
    r = check(gcode(tmp_path, layers), [Body("a", block(*A, 0, 2))])
    assert [d.kind for d in r.dropouts] == ["gap"] * missing
    assert len(r.lasting_gaps()) == lasting


def test_infill_is_no_perimeter(tmp_path):
    layers = [[("Sparse infill", loop(*A))]] * 5
    assert len(check(gcode(tmp_path, layers), [Body("a", block(*A, 0, 1))]).dropouts) == 5


# ------------------------------------------------------------------ support, sanity

@pytest.mark.parametrize("feature", ["Support", "Support interface", "Support transition"])
def test_measures_support(tmp_path, feature):
    layers = [[wall(*A), (feature, [(20, 0), (23, 0)])]] * 5
    r = check(gcode(tmp_path, layers), PAIR[:1])
    assert r.support_mm == pytest.approx(15) and len(r.support_layers) == 5


def test_notices_moved_plate(tmp_path):
    r = check(gcode(tmp_path, [[wall(1, 6, 0, 5)]] * 5), PAIR[:1])
    assert r.misregistered == pytest.approx(0.8)
    assert r.dropouts


def test_rejects_gcode_without_toolpaths(tmp_path):
    with pytest.raises(ValueError):
        check(gcode(tmp_path, [[]]), PAIR)
