import re, zipfile
from buryad.cli import main
from buryad.plate import BED_X, BED_Y
import numpy as np
from buryad import soyombo as s
from printing import MIN_BED_CONTACT, MIN_XY_WALL


def test_profile_size():
    p = s.profile()
    assert p[0, 1] == 0 and abs(p[-1, 1] - s.HEIGHT) < 1e-6
    assert 23.5 <= p[:, 0].max() <= 24.5
    assert p[0, 0] >= 12 and p[0, 0] >= MIN_BED_CONTACT  # flat base, stands


def test_profile_keeps_joint_zone():
    p = s.profile()
    sun_top = p[np.argmax(np.where(p[:, 1] > 26, p[:, 0], 0)), 1]  # z of sun's widest point
    below = p[p[:, 1] <= sun_top]
    assert below[:, 0].min() >= 14.0


def test_profile_overhang_max_45():
    p = s.profile()
    dr, dz = np.diff(p[:, 0]), np.diff(p[:, 1])
    outward = dr > 0                      # surface moving out while going up = overhang
    assert np.all(dr[outward] <= dz[outward] + 1e-6)


def test_body_bbox():
    b = np.ravel(s.body().bounding_box())  # (xmin, ymin, zmin, xmax, ymax, zmax)
    assert abs(b[2]) < 1e-6 and abs(b[5] - s.HEIGHT) < 1e-6
    assert 47 <= b[3] - b[0] <= 49


def test_section_wall_survives_min_wall():
    sec = s.wedge_section(0)
    assert len(sec.offset(-MIN_XY_WALL / 2).decompose()) == 1  # neck/head not thinner than 1.2


def test_twelve_connected_wedges():
    w = s.wedges()
    assert len(w) == 12
    assert all(len(m.decompose()) == 1 and m.volume() > 1000 for m in w)
    assert all(m.genus() == 0 for m in w)


def test_neighbour_gap():
    w = s.wedges()
    for k in range(12):
        assert w[k].min_gap(w[(k + 1) % 12], 1.0) >= 0.35


def test_wedge_slides_along_spiral():
    w = s.wedges()
    for dz in (-3.25, 0.25, 3.25):  # off the 0.5 mm slice grid, so faceting shows
        moved = s.screw(w[0], dz)
        for n in (w[1], w[11]):
            assert (moved ^ n).volume() < 1e-3


def test_wedge_prints_without_supports():
    me = s.wedges()[0].to_mesh()
    v = np.asarray(me.vert_properties)[:, :3]
    f = np.asarray(me.tri_verts)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    n = np.cross(b - a, c - a)
    nz = n[:, 2] / np.maximum(np.linalg.norm(n, axis=1), 1e-12)
    raised = np.minimum(np.minimum(a[:, 2], b[:, 2]), c[:, 2]) > 0.01  # not on the bed
    assert not np.any(raised & (nz < -np.cos(np.radians(45))))


def test_wedge_captured_radially():
    w = s.wedges()
    a = np.radians(15)                       # wedge 0's mid-angle
    out = w[0].translate((np.cos(a), np.sin(a), 0))  # 1 mm straight out
    assert (out ^ w[1]).volume() > 1 or (out ^ w[11]).volume() > 1


def _seam_axes():
    """Wedge 0's leading seam: unit vectors along it (radial) and across it (into wedge 1)."""
    a = np.radians(360 / s.N_WEDGES)
    return np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])


def test_tongue_hooks_slot():
    u, n = _seam_axes()
    s0, s1 = s.wedge_section(0), s.wedge_section(1)
    for t in (0.8, 1.2, 1.6, 2.0):  # pulled out of the pocket: the barbs hit the slot shoulders
        assert (s0.translate(tuple(-t * n)) ^ s1).area() > 0.2


def test_tongue_blocks_radial_slide():
    u, n = _seam_axes()
    s0, s1 = s.wedge_section(0), s.wedge_section(1)
    assert (s0.translate(tuple(u)) ^ s1).area() > 0.5  # 1 mm along the seam: head hits pocket


def test_3mf_one_object_on_bed(tmp_path):
    out = tmp_path / "nested" / "soyombo.3mf"
    main(["plate", "soyombo", "--out", str(out)])
    with zipfile.ZipFile(out) as z:
        xml = z.read("3D/3dmodel.model").decode()
    assert xml.count("<object ") == 1 and xml.count("<item ") == 1
    v = np.array(re.findall(r'<vertex x="([^"]+)" y="([^"]+)" z="([^"]+)"', xml), float)
    assert abs(v[:, 2].min()) < 1e-6
    assert np.allclose((v[:, :2].min(0) + v[:, :2].max(0)) / 2, (BED_X / 2, BED_Y / 2), atol=0.1)


def test_to_face_carries_the_mesh():
    from build123d import BoundBox
    from OCP.BRep import BRep_Tool
    from OCP.TopLoc import TopLoc_Location

    m = s.wedges()[0]
    mesh = m.to_mesh()
    face = s.to_face(m)
    tri = BRep_Tool.Triangulation_s(face.wrapped, TopLoc_Location())
    assert tri.NbTriangles() == len(mesh.tri_verts)
    assert tri.NbNodes() == len(mesh.vert_properties)
    bb = BoundBox.from_topo_ds(face.wrapped, optimal=False)
    v = mesh.vert_properties[:, :3]
    assert np.allclose([bb.min.X, bb.min.Y, bb.min.Z], v.min(0), atol=0.05)
    assert np.allclose([bb.max.X, bb.max.Y, bb.max.Z], v.max(0), atol=0.05)


def test_show_soyombo(monkeypatch):
    shown = {}
    monkeypatch.setattr("ocp_vscode.show", lambda *a, **k: shown.update(shapes=a, **k))
    main(["show", "soyombo"])
    assert len(shown["shapes"]) == 12
    assert shown["names"] == [f"soyombo/wedge{k}" for k in range(12)]
    assert len(set(shown["colors"])) == 2
