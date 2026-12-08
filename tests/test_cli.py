"""End to end: the `buryad` CLI writes printable files."""
import re
import struct
import subprocess
import sys
import zipfile
from collections import Counter

import pytest
from build123d import Box, Compound, Pos, Rot

from buryad import plate
from buryad.bracelets import BRACELETS

MIN_PLATE_GAP = 5.0  # mm, between bracelets on the plate


def run(*args, cwd):
    return subprocess.run([sys.executable, "-m", "buryad", *args], check=True, cwd=cwd,
                          capture_output=True, text=True, timeout=600)


def read_stl(path):
    data = path.read_bytes()
    n = struct.unpack("<I", data[80:84])[0]
    assert len(data) == 84 + 50 * n, "not a binary STL"
    tris = []
    for i in range(n):
        v = struct.unpack("<9f", data[84 + 50 * i + 12: 84 + 50 * i + 48])
        tris.append(tuple(tuple(round(c, 3) for c in v[j:j + 3]) for j in (0, 3, 6)))
    return tris


def bodies(tris):
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, c, d in tris:
        for v in (c, d):
            parent[find(v)] = find(a)
    return len({find(v) for t in tris for v in t})


def test_export_writes_printable_files(b, tmp_path):
    run("export", b.name, "--dir", str(tmp_path), cwd=tmp_path)
    stl, step = tmp_path / f"{b.name}.stl", tmp_path / f"{b.name}.step"
    assert step.stat().st_size > 0
    tris = read_stl(stl)
    assert len(tris) > 1000
    edges = Counter((t[i], t[(i + 1) % 3]) for t in tris for i in range(3))
    unmatched = [e for e, c in edges.items() if c != 1 or edges[(e[1], e[0])] != 1]
    assert not unmatched, f"{len(unmatched)} non-manifold/open edges"
    assert bodies(tris) == b.LINKS + 2


def test_unknown_bracelet_is_rejected(tmp_path):
    with pytest.raises(subprocess.CalledProcessError) as e:
        run("plate", "nope", cwd=tmp_path)
    assert "unknown bracelet" in e.value.stderr


# ------------------------------------------------------------------ plate

@pytest.fixture(scope="module")
def placed():
    """All bracelets laid out on the P2S plate (geometry only, no file)."""
    models = {name: chain.build() for name, chain in BRACELETS.items()}
    shapes = plate.place_on_bed(plate.side_by_side(
        [Compound(p) for p in models.values()]))
    return dict(zip(models, shapes))


def test_plate_fits_p2s(placed):
    for name, s in placed.items():
        bb = s.bounding_box()
        assert bb.min.X >= plate.MARGIN and bb.max.X <= plate.BED_X - plate.MARGIN, name
        assert bb.min.Y >= plate.MARGIN and bb.max.Y <= plate.BED_Y - plate.MARGIN, name
        assert bb.min.Z == pytest.approx(0, abs=1e-6), name


def test_plate_bracelets_side_by_side_apart(placed):
    shapes = list(placed.values())
    for i, s in enumerate(shapes):
        for t in shapes[i + 1:]:
            assert s.distance_to(t) >= MIN_PLATE_GAP


def piece_spacing(shape):
    """Sorted distances between every pair of piece centres: unchanged by moving
    or turning the whole bracelet, changed if any piece moves on its own."""
    cs = [p.center() for p in shape.solids()]
    return sorted((a - b).length for i, a in enumerate(cs) for b in cs[i + 1:])


def test_plate_keeps_print_in_place_clearances(placed):
    """Layout moves (and maybe turns) each bracelet as one rigid body, so its
    pieces keep their relative positions and hence the hinge clearances."""
    for name, s in placed.items():
        built = Compound(BRACELETS[name].build())
        assert len(s.solids()) == len(built.solids()), name
        assert s.volume == pytest.approx(built.volume, rel=1e-6), name
        assert piece_spacing(s) == pytest.approx(piece_spacing(built), abs=1e-6), name


def test_piece_spacing_survives_turning_but_catches_a_moved_piece():
    """Negative control for piece_spacing."""
    pieces = [Box(1, 1, 1), Pos(3, 0, 0) * Box(1, 1, 1), Pos(0, 5, 0) * Box(1, 1, 1)]
    turned = Rot(0, 0, 90) * Compound(pieces)
    moved = Compound(pieces[:2] + [Pos(0.5, 0, 0) * pieces[2]])
    assert piece_spacing(turned) == pytest.approx(piece_spacing(Compound(pieces)))
    assert piece_spacing(moved) != pytest.approx(piece_spacing(Compound(pieces)))


def test_place_on_bed_rejects_oversize():
    with pytest.raises(ValueError):
        plate.place_on_bed([Pos(0, 0, 0) * Box(400, 400, 1)])


def test_plate_command_writes_one_object_per_bracelet(tmp_path):
    out = tmp_path / "plate.3mf"
    res = run("plate", "--out", str(out), cwd=tmp_path)
    assert all(name in res.stdout for name in BRACELETS)
    with zipfile.ZipFile(out) as z:
        model = z.read("3D/3dmodel.model").decode()
    items = re.findall(r"<(?:\w+:)?item\b", model)
    assert len(items) == len(BRACELETS), "expected one build item per bracelet"
