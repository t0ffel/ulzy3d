"""End to end: the `ulzy3d` CLI writes printable files."""
import re
import struct
import subprocess
import sys
import zipfile
from collections import Counter

import pytest
import numpy as np
from build123d import Box, Pos

from ulzy3d import plate
from ulzy3d.bracelets import BRACELETS

MIN_PLATE_GAP = 5.0  # mm, between bracelets on the plate


def run(*args, cwd):
    return subprocess.run([sys.executable, "-m", "ulzy3d", *args], check=True, cwd=cwd,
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


@pytest.mark.slow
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


def test_unknown_piece_is_rejected(tmp_path):
    with pytest.raises(subprocess.CalledProcessError) as e:
        run("plate", "nope", cwd=tmp_path)
    assert "unknown piece" in e.value.stderr


# ------------------------------------------------------------------ plate

@pytest.fixture(scope="module")
def built():
    """Every bracelet as a mesh model: one closed part per piece."""
    return {name: chain.parts()
            for name, chain in BRACELETS.items()}


@pytest.fixture(scope="module")
def placed(built):
    """All bracelets laid out on the P2S plate (geometry only, no file)."""
    return dict(zip(built, plate.place_on_bed(plate.side_by_side(list(built.values())))))


def test_plate_fits_p2s(placed):
    for name, m in placed.items():
        lo, hi = plate.bbox(m)
        assert lo[0] >= plate.MARGIN and hi[0] <= plate.BED_X - plate.MARGIN, name
        assert lo[1] >= plate.MARGIN and hi[1] <= plate.BED_Y - plate.MARGIN, name
        assert lo[2] == pytest.approx(0, abs=1e-6), name


def footprint_gap(a, b):
    """Clear distance between two models' bounding boxes in the plate plane
    (largest separation along x or y; negative if the boxes overlap)."""
    (alo, ahi), (blo, bhi) = plate.bbox(a), plate.bbox(b)
    return max(max(blo[i] - ahi[i], alo[i] - bhi[i]) for i in (0, 1))


def test_plate_bracelets_side_by_side_apart(placed):
    models = list(placed.values())
    for i, a in enumerate(models):
        for b in models[i + 1:]:
            assert footprint_gap(a, b) >= MIN_PLATE_GAP


def piece_spacing(model):
    """Sorted distances between every pair of part centres: unchanged by moving
    or turning the whole model, changed if any part moves on its own."""
    cs = [v.mean(0) for v, _ in model]
    return sorted(float(np.linalg.norm(a - b)) for i, a in enumerate(cs) for b in cs[i + 1:])


def test_plate_keeps_print_in_place_clearances(placed, built):
    """Layout moves (and maybe turns) each bracelet as one rigid body, so its
    pieces keep their relative positions and hence the hinge clearances."""
    for name, m in placed.items():
        assert len(m) == len(built[name]), name
        assert piece_spacing(m) == pytest.approx(piece_spacing(built[name]), abs=1e-6), name


def test_bracelet_meshes_are_closed_and_accurate(b, built):
    """One closed mesh per piece, tessellated finely enough to keep the volume."""
    pieces = b.build()
    model = built[b.name]
    assert len(model) == len(pieces)
    for piece, part in zip(pieces, model):
        plate.check_closed(part)
        assert plate.volume(part) == pytest.approx(piece.volume, rel=2e-3)


def test_piece_spacing_survives_turning_but_catches_a_moved_piece():
    """Negative control for piece_spacing."""
    pieces = [plate.from_shape(p) for p in
              (Box(1, 1, 1), Pos(3, 0, 0) * Box(1, 1, 1), Pos(0, 5, 0) * Box(1, 1, 1))]
    turned = plate.turned(pieces, 90)
    moved = pieces[:2] + plate.moved([pieces[2]], (0.5, 0, 0))
    assert piece_spacing(turned) == pytest.approx(piece_spacing(pieces))
    assert piece_spacing(moved) != pytest.approx(piece_spacing(pieces))


@pytest.mark.slow
def test_plate_command_writes_one_object_per_bracelet(tmp_path):
    out = tmp_path / "plate.3mf"
    res = run("plate", "--out", str(out), cwd=tmp_path)
    assert all(name in res.stdout for name in BRACELETS)
    with zipfile.ZipFile(out) as z:
        model = z.read("3D/3dmodel.model").decode()
    items = re.findall(r"<(?:\w+:)?item\b", model)
    assert len(items) == len(BRACELETS), "expected one build item per bracelet"


@pytest.mark.slow
def test_plate_mixes_bracelets_and_soyombo(tmp_path):
    out = tmp_path / "mixed.3mf"
    res = run("plate", "bracelet1", "soyombo", "--out", str(out), cwd=tmp_path)
    assert "bracelet1" in res.stdout and "soyombo" in res.stdout
    with zipfile.ZipFile(out) as z:
        model = z.read("3D/3dmodel.model").decode()
    assert re.findall(r'<object id="\d+" name="([^"]+)"', model) == ["bracelet1", "soyombo"]
    assert len(re.findall(r"<item\b", model)) == 2
    v = np.array(re.findall(r'<vertex x="([^"]+)" y="([^"]+)" z="([^"]+)"', model), float)
    assert v[:, 2].min() == pytest.approx(0, abs=1e-4)
    assert v[:, :2].min() >= plate.MARGIN and v[:, 0].max() <= plate.BED_X - plate.MARGIN
    assert v[:, 1].max() <= plate.BED_Y - plate.MARGIN


def test_soyombo_command_is_gone(tmp_path):
    with pytest.raises(subprocess.CalledProcessError):
        run("soyombo", cwd=tmp_path)
