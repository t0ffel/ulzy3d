import re, zipfile
from buryad.cli import main
from buryad.plate import BED_X, BED_Y
import numpy as np
import pytest
from manifold3d import Manifold, OpType
from buryad import soyombo as s
from printing import MIN_BED_CONTACT, MIN_XY_WALL
from manifold3d import CrossSection


def test_profile_size():
    p = s.profile()
    assert p[0, 1] == 0 and abs(p[-1, 1] - s.HEIGHT) < 1e-6
    assert abs(p[:, 0].max() - s.SUN_R) < 1e-6
    assert p[0, 0] >= 12 and p[0, 0] >= MIN_BED_CONTACT  # flat base, stands


def test_profile_keeps_joint_zone():
    p = s.profile()                           # dovetails whole through >= 20 mm of the sun
    sun = p[(p[:, 1] > s.STEM_TOP[1]) & (p[:, 1] < s.NECK[1])]
    whole = sun[sun[:, 0] >= s.SEAM_R0 + 0.5]
    assert whole[:, 1].max() - whole[:, 1].min() >= 20
    assert s.JOINT_R - s.HEAD_W / 2 - s.GAP >= s.tongue_outline()[:, 0].max()  # flame clear


def test_profile_overhang_max_45():
    p = s.profile()
    dr, dz = np.diff(p[:, 0]), np.diff(p[:, 1])
    outward = dr > 0                      # surface moving out while going up = overhang
    assert np.all(dr[outward] <= dz[outward] + 1e-6)


def test_body_bbox():
    b = np.ravel(s.body().bounding_box())  # (xmin, ymin, zmin, xmax, ymax, zmax)
    assert abs(b[2]) < 1e-6 and abs(b[5] - s.HEIGHT) < 1e-6
    assert abs((b[3] - b[0]) - 2 * s.SUN_R) < 0.1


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


def test_flame_tip_clears_every_wedge():
    w = s.wedges()                            # the tip spike over the hole is near all of them
    for k in range(1, 12):
        assert w[s.TIP_WEDGE].min_gap(w[k], 1.0) >= 0.35


def test_wedge_slides_along_spiral():
    w = s.wedges()
    for dz in (-3.25, 0.25, 3.25):  # off the 0.5 mm slice grid, so faceting shows
        moved = s.screw(w[0], dz)             # wedge 0 carries the flame tip: check all
        for n in w[1:]:
            assert (moved ^ n).volume() < 1e-3


def _others(w, k):
    return Manifold.batch_boolean([m for j, m in enumerate(w) if j != k], OpType.Add)


# 0.25 + 3n mm: always off the 0.5 mm slice grid, out to a full wedge height either way
STROKE = 0.25 + 3.0 * np.arange(-int(s.HEIGHT // 3) - 1, int(s.HEIGHT // 3) + 1)


def test_every_wedge_slides_full_stroke():
    w = s.wedges()
    assert STROKE.min() < -s.HEIGHT + 3 and STROKE.max() > s.HEIGHT - 3
    for k in range(11):                       # tip, side flames and tongues differ by wedge
        # k sliding by dz past j is j sliding by -dz past k: the +-stroke covers j < k
        rest = Manifold.batch_boolean(w[k + 1:], OpType.Add)
        for dz in STROKE:
            assert (s.screw(w[k], dz) ^ rest).volume() < 1e-3, (k, dz)


def test_wrong_handed_screw_jams():
    w = s.wedges()                            # control: the stroke check can fail
    rest = _others(w, 0)
    for dz in (-3.25, 3.25):
        moved = w[0].translate((0, 0, dz)).rotate((0, 0, -dz * s.TWIST_RATE))
        assert (moved ^ rest).volume() > 1


@pytest.mark.parametrize("pose", ["alternate", "staircase", "half_out"])
def test_fully_expanded_pose_is_collision_free(pose):
    h = s.HEIGHT
    dz = {"alternate": [(-1) ** k * h / 2 for k in range(12)],    # every other up/down
          "staircase": [k * h / 12 for k in range(12)],           # spiral staircase
          "half_out": [(k % 3 - 1) * h * 0.9 for k in range(12)],  # three tiers, nearly out
          }[pose]
    moved = [s.screw(m, d) for m, d in zip(s.wedges(), dz)]
    for i in range(12):
        for j in range(i + 1, 12):
            assert (moved[i] ^ moved[j]).volume() < 1e-3, (pose, i, j)


def test_wedge_prints_without_supports():
    for k, m in enumerate(s.wedges()):        # tip, tongues and their seams differ by wedge
        me = m.to_mesh()
        v = np.asarray(me.vert_properties)[:, :3]
        f = np.asarray(me.tri_verts)
        a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        n = np.cross(b - a, c - a)
        area = np.linalg.norm(n, axis=1) / 2
        nz = n[:, 2] / np.maximum(2 * area, 1e-12)
        raised = np.minimum(np.minimum(a[:, 2], b[:, 2]), c[:, 2]) > 0.01  # not on the bed
        real = area > 1e-3        # boolean slivers (~1e-6 mm^2) have meaningless normals
        assert not np.any(raised & real & (nz < -np.cos(np.radians(45)))), k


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


def test_sun_as_wide_as_moon():
    p = s.profile()
    moon = p[p[:, 1] <= s.MOON_OUT[-1][1] + 1e-9]
    assert abs(moon[:, 0].max() - s.SUN_R) < 1e-6   # sun diameter = moon's widest diameter


def test_moon_is_a_shallow_dish_with_sharp_horn():
    p = s.profile()
    tip = int(np.argmin(np.linalg.norm(p - s.MOON_OUT[-1], axis=1)))
    before, after = p[tip] - p[tip - 1], p[tip + 1] - p[tip]
    turn = np.degrees(np.arccos(before @ after / np.linalg.norm(before) / np.linalg.norm(after)))
    assert turn > 100                             # sharp horn edge, not a rounded rim
    assert p[tip, 1] <= 13                        # shallow: the moon is a low dish


def test_sun_stands_clear_of_moon_on_a_stem():
    p = s.profile()
    i0 = int(np.argmin(np.linalg.norm(p - s.MOON_OUT[-1], axis=1)))
    i1 = int(np.argmin(np.linalg.norm(p - s.STEM_BOT, axis=1)))
    i2 = int(np.argmin(np.linalg.norm(p - s.STEM_TOP, axis=1)))
    moon_in, sun = p[i0:i1 + 1], p[i2:]
    assert abs(p[i1, 0] - s.STEM_R) < 1e-6 and abs(p[i2, 0] - s.STEM_R) < 1e-6
    assert s.STEM_TOP[1] - s.STEM_BOT[1] >= 2.5             # a real neck, not a crease
    assert s.SUN_R - s.STEM_R >= 8                          # and a narrow one
    d = np.linalg.norm(moon_in[:-3, None, :] - sun[None, :, :], axis=2).min()
    assert d >= 2.0                                         # moon and sun visibly apart


def test_flame_separate_from_sun():
    p = s.profile()
    flame = p[p[:, 1] > s.NECK[1]]
    assert flame[:, 0].max() - s.NECK_R >= 2.0    # visible waist between sun and flame
    assert s.HEIGHT - s.NECK[1] >= 25             # tall, pronounced flame


def _top_area(m, z):
    return m.slice(z).area()


def test_main_flame_has_sharp_point():
    w = s.wedges()
    tip = w[s.TIP_WEDGE]
    assert abs(tip.bounding_box()[5] - s.HEIGHT) < 0.3     # reaches the very tip
    assert _top_area(tip, s.HEIGHT - 1.0) < 1.0            # a point (r ~0.5), not a stub
    assert all(m.bounding_box()[5] < s.HEIGHT - 3 for m in w[1:])  # one point, on one wedge


def test_three_tongues_peel_off_the_core_to_points():
    assert s.SIDE_N == 3 and s.tongue_wedges() == [0, 4, 8]   # past, present, future
    H, rt, zn, _ = s.TONGUE
    assert rt - s._core_r(H) >= 3                 # each tip stands off the core
    z = s.NECK[1] + H - 0.6                       # just under the tips
    sl = s.side_flames().slice(z) - CrossSection.circle(s._core_r(H - 0.6) + 0.2, 96)
    pieces = sl.decompose()
    assert len(pieces) == 3                       # three separate tongues ...
    assert all(p.area() < 1.0 for p in pieces)    # ... each ending in a point
    zb = s.NECK[1] + zn + 2                       # lower down, each tongue is bold:
    wide = s.side_flames().slice(zb)
    outside = wide - CrossSection.circle(s._core_r(zn + 2) + 0.2, 96)
    tongues = outside.decompose()
    assert len(tongues) == 3
    for t in tongues:
        P = np.vstack(t.to_polygons())
        ang = np.degrees(np.ptp(np.unwrap(np.arctan2(P[:, 1], P[:, 0]))))
        assert ang > 40                           # spans > 1 wedge (30 deg) across
    w = s.wedges()
    for k in range(1, 12):                        # tongues on 0, 4, 8 only; core elsewhere
        top = w[k].bounding_box()[5]
        assert top < s.HEIGHT - 3


def _revolved_body():
    poly = np.vstack([[0.0, 0.0], s.profile(), [0.0, s.HEIGHT]])
    return Manifold.revolve(CrossSection([poly]), s.SEGMENTS)


def test_moon_carries_uulen_khee_frieze():
    f = s.moon_frieze()
    assert len(f.decompose()) == 1                     # one unbroken cloud band
    raised = f - _revolved_body()
    assert raised.volume() > 100                       # stands proud of the dish
    bb = np.ravel(raised.bounding_box())
    assert bb[2] > 1.0                                 # clear of the bed ...
    assert bb[5] < s.MOON_OUT[-1][1] - 1.5             # ... and below the horn
    v = np.asarray(raised.to_mesh().vert_properties)[:, :3]
    assert np.hypot(v[:, 0], v[:, 1]).max() < s.SUN_R  # inside the moon's widest radius
    assert (s.body() - _revolved_body()).volume() > raised.volume() - 1  # part of the body


def test_frieze_repeats_seamlessly_around_the_moon():
    f = s.moon_frieze()
    turned = f.rotate((0, 0, 360 / s.FRIEZE_N))
    assert (f - turned).volume() < 0.02 * f.volume()   # n identical periods, no seam
    assert (f - f.rotate((0, 0, 180 / s.FRIEZE_N))).volume() > 0.2 * f.volume()  # control


def test_frieze_relief_height_and_stroke_width():
    surf = s.moon_surface()
    v = np.asarray(s.moon_frieze().to_mesh().vert_properties)[:, :3]
    h = s.RevolvedSurface(s.profile(), closed_solid=True).project(v).h
    assert 0.4 < h.max() <= s.FRIEZE_H + 1e-3          # a readable, shallow relief
    cell = s.frieze_cell()
    lo, hi = cell.bounds()[1], cell.bounds()[3]
    scale = surf._s_to_v_and_scale(np.linspace(0, surf.arc_length, 400))
    lam = scale[1][(scale[0] >= lo) & (scale[0] <= hi)].min()  # narrowest part of the band
    thinnest = min(min(c.width) if isinstance(c.width, tuple) else c.width
                   for c in s.uulen_khee(period=surf.u_period / s.FRIEZE_N).children)  # width ~ period
    assert thinnest * lam >= 0.5                       # curl tips wider than a nozzle


def test_frieze_walls_print_on_the_overhanging_dish():
    assert s.FRIEZE_DROP > 45                          # raise direction steeper than 45 deg
    d = s.frieze_dir(np.linspace(0, 2 * np.pi, 7))
    assert np.allclose(np.linalg.norm(d, axis=1), 1)
    dish = s._spline(s.MOON_OUT)
    alpha = np.arctan2(np.diff(dish[:, 0]), np.diff(dish[:, 1]))  # lean from vertical
    normal_rise = np.cos(np.radians(s.FRIEZE_DROP) - alpha)        # d . dish normal
    assert normal_rise.min() > 0.75                    # raised mostly off the surface
