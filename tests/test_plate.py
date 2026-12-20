"""Plate layout and 3MF writer, on plain meshes."""
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pytest
from manifold3d import Manifold

from ulzy3d import plate
from ulzy3d.piece import LoosePiece, SolidPiece

NS = {"m": "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"}


def block(x, y, z):
    return plate.from_manifold(Manifold.cube((x, y, z)))


def tetra(offset=(0, 0, 0)):
    v = np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)], float) + offset
    t = np.array([(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)])
    return v, t


def read_model(path):
    with zipfile.ZipFile(path) as z:
        return ET.fromstring(z.read("3D/3dmodel.model"))


# ------------------------------------------------------------------ meshes

def test_from_manifold():
    v, t = plate.from_manifold(Manifold.cube((1, 2, 3)))
    assert v.shape == (8, 3) and t.shape == (12, 3)
    assert plate.volume((v, t)) == pytest.approx(6)


def test_centre_of_mass():
    big, small = Manifold.cube((2, 2, 2)), Manifold.cube((1, 1, 1)).translate((4, 0, 0))
    assert plate.centre_of_mass(plate.from_manifold(big)) == pytest.approx([1, 1, 1])
    both = plate.from_manifold(big + small)
    assert plate.centre_of_mass(both) == pytest.approx([12.5 / 9, 8.5 / 9, 8.5 / 9])


def test_check_closed_rejects_an_open_mesh():
    v, t = tetra()
    with pytest.raises(ValueError, match="open"):
        plate.check_closed((v, t[:-1]))


def test_check_closed_rejects_a_flipped_triangle():
    v, t = tetra()
    t = t.copy()
    t[0] = t[0, ::-1]
    with pytest.raises(ValueError):
        plate.check_closed((v, t))


# ------------------------------------------------------------------ layout

def test_side_by_side_stacks_along_y():
    out = plate.side_by_side([[tetra()], [tetra((5, 5, 5))]], gap=3)
    (lo0, hi0), (lo1, hi1) = (plate.bbox(m) for m in out)
    assert np.allclose(lo0, 0) and np.allclose(lo1, (0, 4, 0))


def test_place_on_bed_centres_group_at_z0():
    out = plate.place_on_bed([[tetra((7, 8, 9))]])
    lo, hi = plate.bbox(out[0])
    assert lo[2] == pytest.approx(0)
    assert np.allclose((lo[:2] + hi[:2]) / 2, (plate.BED_X / 2, plate.BED_Y / 2))


def test_place_on_bed_turns_45_when_needed():
    rod = [block(300, 10, 2)]  # too long straight or turned 90 deg
    lo, hi = plate.bbox(plate.place_on_bed([rod])[0])
    assert lo[0] >= plate.MARGIN and hi[0] <= plate.BED_X - plate.MARGIN
    assert lo[1] >= plate.MARGIN and hi[1] <= plate.BED_Y - plate.MARGIN


def test_place_on_bed_rejects_oversize():
    with pytest.raises(ValueError, match="do not fit"):
        plate.place_on_bed([[block(400, 400, 1)]])


def test_place_on_bed_rejects_too_tall():
    with pytest.raises(ValueError, match="tall"):
        plate.place_on_bed([[block(10, 10, 300)]])


# ------------------------------------------------------------------ 3MF

def test_write_3mf_one_object_per_model(tmp_path):
    out = tmp_path / "nested" / "p.3mf"
    plate.write_3mf({"a": [tetra(), tetra((2, 0, 0))], "b": [tetra((0, 5, 0))]}, out)
    root = read_model(out)
    objs = root.findall("m:resources/m:object", NS)
    assert [o.get("name") for o in objs] == ["a", "b"]
    assert [len(o.findall(".//m:vertex", NS)) for o in objs] == [8, 4]
    assert [len(o.findall(".//m:triangle", NS)) for o in objs] == [8, 4]
    items = root.findall("m:build/m:item", NS)
    assert [i.get("objectid") for i in items] == [o.get("id") for o in objs]
    # parts of one model are separate shells: model a's second tetra uses indices 4..7
    tri = objs[0].findall(".//m:triangle", NS)[4]
    assert all(4 <= int(tri.get(k)) <= 7 for k in ("v1", "v2", "v3"))


def test_write_3mf_escapes_names(tmp_path):
    out = tmp_path / "p.3mf"
    plate.write_3mf({'a "b" & <c>': [tetra()]}, out)
    assert read_model(out).find("m:resources/m:object", NS).get("name") == 'a "b" & <c>'


def test_write_3mf_refuses_open_mesh(tmp_path):
    v, t = tetra()
    with pytest.raises(ValueError, match="open"):
        plate.write_3mf({"a": [(v, t[:-1])]}, tmp_path / "p.3mf")


def test_export_3mf_places_and_writes(tmp_path):
    out = tmp_path / "p.3mf"
    placed = plate.export_3mf({"a": [tetra()], "b": [tetra()]}, out)
    root = read_model(out)
    v = np.array([[float(e.get(k)) for k in "xyz"] for e in root.iter(f"{{{NS['m']}}}vertex")])
    lo = np.min([plate.bbox(m)[0] for m in placed.values()], 0)
    hi = np.max([plate.bbox(m)[1] for m in placed.values()], 0)
    assert np.allclose(v.min(0), lo, atol=1e-4) and np.allclose(v.max(0), hi, atol=1e-4)
    assert lo[2] == pytest.approx(0)


def test_write_stl_refuses_open_mesh(tmp_path):
    v, t = tetra()
    plate.write_stl([(v, t)], tmp_path / "ok.stl")
    with pytest.raises(ValueError, match="open"):
        plate.write_stl([(v, t[:-1])], tmp_path / "bad.stl")
    assert not (tmp_path / "bad.stl").exists()


# ------------------------------------------------------------------ pieces of solids

def test_a_piece_of_solids_hands_on_its_meshes_in_order():
    class Fixed(SolidPiece):
        def solids(self): return {"b": Manifold.cube((1, 1, 1)), "a": Manifold.cube((2, 2, 2))}
    class Kit(LoosePiece):
        def solids(self): return {"b": Manifold.cube((1, 1, 1))}
        def assembled(self): return {"b": Manifold.cube((1, 1, 1)).translate((0, 0, 5))}
    assert Fixed().part_names() == ["b", "a"]
    assert [plate.volume(p) for p in Fixed().parts()] == pytest.approx([1, 8])
    assert not hasattr(Fixed(), "loose") and not hasattr(Fixed(), "assembled_parts")    # cli.py asks for them
    assert Kit.loose and Kit().assembled_parts()[0][0][:, 2].min() == pytest.approx(5)
