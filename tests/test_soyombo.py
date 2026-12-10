import re, zipfile
from buryad.cli import main
from buryad.plate import BED_X, BED_Y
import numpy as np
import pytest
from manifold3d import JoinType, Manifold, OpType
from buryad import soyombo as s
from buryad.fidget import TwistFidget, bevel_depths, grooved_body, seam_borders, trim_relief
from buryad.viewer import to_face
from printing import MIN_BED_CONTACT, MIN_XY_WALL
from manifold3d import CrossSection


def test_profile_size():
    p = s.SOYOMBO.profile()
    assert p[0, 1] == 0 and abs(p[-1, 1] - s.HEIGHT) < 1e-6
    assert abs(p[:, 0].max() - s.MOON_R) < 0.05          # widest: the moon's outer arc
    assert p[0, 0] >= 16 and p[0, 0] >= MIN_BED_CONTACT  # wide flat base, stands


def test_profile_keeps_joint_zone():
    p = s.SOYOMBO.profile()                           # dovetails whole through >= 20 mm of the sun
    sun = p[(p[:, 1] > s.STEM_TOP[1]) & (p[:, 1] < s.NECK[1])]
    whole = sun[sun[:, 0] >= s.JOINT.seam_r0 + 0.5]
    assert whole[:, 1].max() - whole[:, 1].min() >= 20
    assert s.JOINT_R - s.HEAD_W / 2 - s.GAP >= s.tongue_sections()[:, 1].max()  # flame clear


def test_profile_overhang_max_45():
    p = s.SOYOMBO.profile()
    dr, dz = np.diff(p[:, 0]), np.diff(p[:, 1])
    outward = dr > 0                      # surface moving out while going up = overhang
    assert np.all(dr[outward] <= dz[outward] + 1e-6)


def test_body_bbox():
    b = np.ravel(s.SOYOMBO.body().bounding_box())  # (xmin, ymin, zmin, xmax, ymax, zmax)
    assert abs(b[2]) < 1e-6 and abs(b[5] - s.HEIGHT) < 1e-6
    assert abs((b[3] - b[0]) - 2 * s.MOON_R) < 0.2  # the moon is widest, sun band included
    assert b[5] - b[2] <= 72                      # hand-sized, egg-like


def test_section_wall_survives_min_wall():
    sec = s.SOYOMBO.wedge_section(0)
    assert len(sec.offset(-MIN_XY_WALL / 2).decompose()) == 1  # neck/head not thinner than 1.2


def test_twelve_connected_wedges():
    w = s.SOYOMBO.wedges()
    assert len(w) == 12
    assert all(len(m.decompose()) == 1 and m.volume() > 1000 for m in w)
    assert all(m.genus() == 0 for m in w)


def test_neighbour_gap():
    w = s.SOYOMBO.wedges()
    for k in range(12):
        assert w[k].min_gap(w[(k + 1) % 12], 1.0) >= 0.35


def test_flame_tip_clears_every_wedge():
    w = s.SOYOMBO.wedges()                    # the tip spike over the hole is near all of them
    for k in range(1, 12):
        assert w[s.TIP_WEDGE].min_gap(w[k], 1.0) >= 0.35


def test_wedge_slides_along_spiral():
    w = s.SOYOMBO.wedges()
    for dz in (-3.25, 0.25, 3.25):  # off the 0.5 mm slice grid, so faceting shows
        moved = s.SOYOMBO.screw(w[0], dz)             # wedge 0 carries the flame tip: check all
        for n in w[1:]:
            assert (moved ^ n).volume() < 1e-3


def _others(w, k):
    return Manifold.batch_boolean([m for j, m in enumerate(w) if j != k], OpType.Add)


# 0.25 + 3n mm: always off the 0.5 mm slice grid, out to a full wedge height either way
STROKE = 0.25 + 3.0 * np.arange(-int(s.HEIGHT // 3) - 1, int(s.HEIGHT // 3) + 1)


def test_stroke_covers_the_full_height():
    assert STROKE.min() < -s.HEIGHT + 3 and STROKE.max() > s.HEIGHT - 3


@pytest.mark.parametrize("k", range(s.N_WEDGES - 1))  # tip, side flames and tongues differ by wedge
def test_every_wedge_slides_full_stroke(k):           # one test per wedge, to run in parallel
    w = s.SOYOMBO.wedges()
    # k sliding by dz past j is j sliding by -dz past k: the +-stroke covers j < k
    rest = Manifold.batch_boolean(w[k + 1:], OpType.Add)
    for dz in STROKE:
        assert (s.SOYOMBO.screw(w[k], dz) ^ rest).volume() < 1e-3, dz


def test_wrong_handed_screw_jams():
    w = s.SOYOMBO.wedges()                    # control: the stroke check can fail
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
    moved = [s.SOYOMBO.screw(m, d) for m, d in zip(s.SOYOMBO.wedges(), dz)]
    for i in range(12):
        for j in range(i + 1, 12):
            assert (moved[i] ^ moved[j]).volume() < 1e-3, (pose, i, j)


def test_wedge_prints_without_supports():
    for k, m in enumerate(s.SOYOMBO.wedges()):        # tip, tongues and their seams differ by wedge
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
    w = s.SOYOMBO.wedges()
    a = np.radians(15)                       # wedge 0's mid-angle
    out = w[0].translate((np.cos(a), np.sin(a), 0))  # 1 mm straight out
    assert (out ^ w[1]).volume() > 1 or (out ^ w[11]).volume() > 1


def _seam_axes():
    """Wedge 0's leading seam: unit vectors along it (radial) and across it (into wedge 1)."""
    a = np.radians(360 / s.N_WEDGES)
    return np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])


def test_tongue_hooks_slot():
    u, n = _seam_axes()
    s0, s1 = s.SOYOMBO.wedge_section(0), s.SOYOMBO.wedge_section(1)
    for t in (0.8, 1.2, 1.6, 2.0):  # pulled out of the pocket: the barbs hit the slot shoulders
        assert (s0.translate(tuple(-t * n)) ^ s1).area() > 0.2


def test_tongue_blocks_radial_slide():
    u, n = _seam_axes()
    s0, s1 = s.SOYOMBO.wedge_section(0), s.SOYOMBO.wedge_section(1)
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

    m = s.SOYOMBO.wedges()[0]
    mesh = m.to_mesh()
    face = to_face(m)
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


def test_horns_wider_than_sun_show_the_crescent():
    assert s.HORN[0] - s.SUN_R >= 3               # side view: a V-notch between horn and sun
    p = s.SOYOMBO.profile()
    outside = p[:int(np.argmin(np.linalg.norm(p - s.HORN, axis=1)))]   # base -> horn
    arc = outside[(outside[:, 1] < s.HORN_FROM_Z - 0.2) & (outside[:, 1] > 0.5)]
    c = np.hypot(arc[:, 0], arc[:, 1] - s.MOON_C)
    assert np.allclose(c, s.MOON_R, atol=0.05)    # outside is a convex arc ...
    assert s.MOON_R - s.SUN_R <= 6                # ... roughly following the sun


def test_moon_horn_is_a_knife_edge_leaning_in():
    p = s.SOYOMBO.profile()
    tip = int(np.argmin(np.linalg.norm(p - s.HORN, axis=1)))
    before, after = p[tip] - p[tip - 1], p[tip + 1] - p[tip]
    turn = np.degrees(np.arccos(before @ after / np.linalg.norm(before) / np.linalg.norm(after)))
    assert turn > 100                             # sharp horn edge, not a flat ledge
    assert before[0] < 0                          # the edge leans in toward the sun
    assert 16 <= p[tip, 1] <= 19                  # tall horns


def test_sun_stands_clear_of_moon_on_a_stem():
    p = s.SOYOMBO.profile()
    i0 = int(np.argmin(np.linalg.norm(p - s.HORN, axis=1)))
    i1 = int(np.argmin(np.linalg.norm(p - s.STEM_BOT, axis=1)))
    i2 = int(np.argmin(np.linalg.norm(p - s.STEM_TOP, axis=1)))
    moon_in, sun = p[i0:i1 + 1], p[i2:]
    assert abs(p[i1, 0] - s.STEM_R) < 1e-6 and abs(p[i2, 0] - s.STEM_R) < 1e-6
    assert s.STEM_TOP[1] - s.STEM_BOT[1] >= 2.5             # a real neck, not a crease
    assert s.SUN_R - s.STEM_R >= 8                          # and a narrow one
    d = np.linalg.norm(moon_in[:-3, None, :] - sun[None, :, :], axis=2).min()
    assert d >= 2.0                                         # moon and sun visibly apart


def test_flame_separate_from_sun():
    p = s.SOYOMBO.profile()
    flame = p[p[:, 1] > s.NECK[1]]
    assert s.SUN_R - s.NECK_R >= 10               # a waist, well inside the sun
    assert flame[:, 0].max() <= s.NECK_R          # the main flame rises straight out of it ...
    assert s.tongue_sections()[:, 1].max() >= s.NECK_R + 3  # ... and the side tongues fan out
    assert s.HEIGHT - s.NECK[1] >= 24             # tall, pronounced flame


def test_parts_have_similar_weight():
    moon = s.HORN[1]                              # z 0 .. horn tip
    sun = s.NECK[1] - s.HORN[1]                   # above the horns .. waist
    flame = s.HEIGHT - s.NECK[1]
    parts = np.array([moon, sun, flame]) / s.HEIGHT
    assert parts.max() <= 0.40 and parts.min() >= 0.25


def _top_area(m, z):
    return m.slice(z).area()


def test_main_flame_has_sharp_point():
    w = s.SOYOMBO.wedges()
    tip = w[s.TIP_WEDGE]
    assert abs(tip.bounding_box()[5] - s.HEIGHT) < 0.3     # reaches the very tip
    assert _top_area(tip, s.HEIGHT - 1.0) < 1.0            # a point (r ~0.5), not a stub
    assert all(m.bounding_box()[5] < s.HEIGHT - 3 for m in w[1:])  # one point, on one wedge


def _side_view(sl, az):
    """A z-slice seen from the side at azimuth az (deg): its separate intervals, left to right."""
    c, s_ = np.cos(np.radians(az)), np.sin(np.radians(az))
    spans = sorted((x.min(), x.max()) for x in
                   (P @ (-s_, c) for piece in sl.decompose() for P in piece.to_polygons()))
    out = [list(spans[0])]
    for lo, hi in spans[1:]:
        if lo > out[-1][1] + s.GAP + 0.1:     # wider than a seam: daylight between flames
            out.append([lo, hi])
        else:
            out[-1][1] = max(out[-1][1], hi)
    return out


def test_three_flames_main_between_two_tongues():
    assert s.SIDE_N == 2                      # 3 flames in all, the main one included
    tip = s.TONGUE[-1][0]
    body = s.SOYOMBO.body()
    for below in (1.0, 2.0, 3.0):             # down into the notches, not just at the tips
        sl = body.slice(s.NECK[1] + tip - below)
        best = max((_side_view(sl, az) for az in range(0, 180, 5)), key=len)
        assert len(best) == 3, below          # from the front: tongue, main flame, tongue
        assert best[0][1] < 0 < best[2][0] and best[1][0] < 0 < best[1][1], below
    assert s.HEIGHT - s.NECK[1] - tip >= 7    # and it stands tall over the side ones


def test_tongue_tapers_to_a_point_on_one_wedge():
    dz, ro, ri, hw = s.tongue_sections().T
    assert ro[-1] - ri[-1] < 0.5 and hw[-1] < 0.25                 # a point, not a petal
    top = dz >= dz[-1] - 5
    half = (ro + ri)[top] / 2 * np.sin(np.pi / s.N_WEDGES) - s.GAP / 2
    assert np.all(hw[top] <= half)                                 # no seam splits it
    parts = s.side_flames().slice(s.NECK[1] + dz[-1] - 5).decompose()
    assert len(parts) == s.SIDE_N


def test_main_point_grows_out_of_the_flame():
    """The corbel carrying the point is all inside the hole: hidden by the other wedges."""
    ends = min(m.bounding_box()[5] for k, m in enumerate(s.SOYOMBO.wedges())
               if k not in s.tongue_wedges())
    across = s.NECK[1] + s.TIP_START + s.TIP_SLOPE * 2 * s.HOLE_R
    assert across < ends
    assert s._core_r(ends - s.NECK[1]) - (s.HOLE_R - s.GAP) < 1.2  # a small step, not a ledge


def test_sun_band_wraps_sun_around_equator():
    band = s.sun_band()
    assert len(band.decompose()) == 1                     # one closed ring of meander:
    assert band.genus() == s.SUN_BAND_N + 1               # a window per period + the ring's hole
    v = band.to_mesh().vert_properties[:, :3]
    d = np.linalg.norm(v - (0, 0, s.SUN_C), axis=1)
    assert d.min() > s.SUN_R - 0.35 and d.max() < s.SUN_R + s.SUN_BAND_H + 0.01  # hugs the sun
    lat = np.degrees(np.arcsin((v[:, 2] - s.SUN_C) / d))
    lo, hi = s.sun_band_lats()
    assert lat.min() > lo - 0.2 and lat.max() < hi + 0.2
    assert abs(lo + hi) < 1                               # centred on the equator
    assert v[:, 2].min() > s.HORN[1] + 2                  # all of it shows above the horns
    assert s.NECK[1] - s.SUN_C > s.SUN_R * np.sin(np.radians(hi)) + 3  # clear of the flame
    assert s.sun_band_cell() * np.cos(np.radians(max(-lo, hi))) >= MIN_XY_WALL  # strokes stay printable


def test_sun_band_is_raised_meander():
    body = s.SOYOMBO.body()
    plain = TwistFidget("plain", s.soyombo_profile, s.JOINT).body()
    relief = body - plain
    assert relief.volume() > 0.5 * s.sun_band().volume() * 0.6 / 0.9  # the part above the sun
    lo, hi = s.sun_band_lats()
    z = s.SUN_C + s.SUN_R * np.sin(np.radians((lo + hi) / 2))
    sl = relief.slice(z)                                   # across the band: meander strokes
    assert len(sl.decompose()) >= 2 * s.SUN_BAND_N         # broken up, not a plain ring


def _revolved_body():
    poly = np.vstack([[0.0, 0.0], s.SOYOMBO.profile(), [0.0, s.HEIGHT]])
    return Manifold.revolve(CrossSection([poly]), s.SEGMENTS)


def test_moon_carries_uulen_khee_frieze():
    f = s.moon_frieze()
    assert len(f.decompose()) == 1                     # one unbroken cloud band
    raised = f - _revolved_body()
    assert raised.volume() > 100                       # stands proud of the moon
    bb = np.ravel(raised.bounding_box())
    assert bb[2] > 1.0                                 # clear of the bed ...
    assert bb[5] < s.HORN_FROM_Z - 3                   # ... and well below the horns
    v = np.asarray(raised.to_mesh().vert_properties)[:, :3]
    assert np.hypot(v[:, 0], v[:, 1]).max() < s.MOON_R + 0.1  # barely past the moon's girth
    assert (s.SOYOMBO.body() - _revolved_body()).volume() > raised.volume() - 1  # part of the body


def test_frieze_repeats_seamlessly_around_the_moon():
    f = s.moon_frieze()
    turned = f.rotate((0, 0, 360 / s.FRIEZE_N))
    assert (f - turned).volume() < 0.02 * f.volume()   # n identical periods, no seam
    assert (f - f.rotate((0, 0, 180 / s.FRIEZE_N))).volume() > 0.2 * f.volume()  # control


def _band_scale():
    """(v, conformal scale) along the moon's chart, restricted to the frieze band."""
    surf = s.moon_surface()
    v, lam = surf._s_to_v_and_scale(np.linspace(0, surf.arc_length, 400))
    b = s.frieze_cell().bounds()
    inside = (v >= b[1]) & (v <= b[3])
    return surf, v[inside], lam[inside]


def test_frieze_relief_height_and_stroke_width():
    v = np.asarray(s.moon_frieze().to_mesh().vert_properties)[:, :3]
    h = s.RevolvedSurface(s.SOYOMBO.profile(), closed_solid=True).project(v).h
    assert 0.4 < h.max() <= s.FRIEZE_H + 0.05          # a readable, shallow relief
    surf, _, lam = _band_scale()
    thinnest = min(min(c.width) if isinstance(c.width, tuple) else c.width
                   for c in s.uulen_khee(period=surf.u_period / s.FRIEZE_N).children)
    assert thinnest * lam.min() >= 0.5                 # curl tips wider than a nozzle


def _raise_dirs():
    """Unit raise directions (world) across the frieze band, and the band's chart v."""
    surf = s.moon_surface()
    b = s.frieze_cell().bounds()
    v = np.linspace(b[1], b[3], 50)
    u = np.zeros_like(v)
    p0, p1 = (s.frieze_raise(surf, u, v, np.full_like(v, t)) for t in (0.0, 1.0))
    d = p1 - p0
    return d / np.linalg.norm(d, axis=1, keepdims=True), p0, p1


def test_frieze_walls_print_on_the_overhanging_moon():
    d, _, _ = _raise_dirs()                            # walls contain d: their normals are
    assert np.all(-d[:, 2] > np.cos(np.radians(45)) + 0.01)   # never flatter than 45 deg down


def _trimmed(relief):
    return trim_relief(relief, s.JOINT, s.RELIEF_BORDER, s.RELIEF_MIN)


def _hanging(relief, layer=0.2):
    """mm^2 of the moon's layers, relief on, further than a line's width (0.35 mm) outside the
    layer below: printed on air. The total and the worst layer's."""
    b = grooved_body(s.SOYOMBO.profile(), s.JOINT, s.BEVEL) + _trimmed(relief)
    cuts = [b.slice(z) for z in np.arange(0.9, s.HORN_FROM_Z, layer)]
    a = [(up - low.offset(0.35, JoinType.Round)).area() for low, up in zip(cuts, cuts[1:])]
    return sum(a), max(a)


def test_frieze_lower_edges_stand_on_the_moon(monkeypatch):
    total, worst = _hanging(s.moon_frieze())
    assert total < 1.0 and worst < 0.15                # specks, smaller than a bead is wide
    monkeypatch.setattr(s, "FRIEZE_FOOT", 0.0)         # control: without the foot, lips hang
    assert _hanging(s.moon_frieze())[0] > 2.5


def test_frieze_relief_stays_on_its_wedge():
    _, p0, p1 = _raise_dirs()                          # foot and top on the same twisted seam
    seam = lambda p: np.degrees(np.arctan2(p[:, 1], p[:, 0])) - p[:, 2] * s.TWIST_RATE
    assert np.allclose(seam(p0), seam(p1), atol=1e-9)
    surf = s.moon_surface()
    h = s.RevolvedSurface(s.SOYOMBO.profile(), closed_solid=True).project(p1).h
    assert np.allclose(h, s.FRIEZE_H, atol=0.05)       # same height off the moon all down the band
    assert all(m.genus() == 0 for m in s.SOYOMBO.wedges())     # so no lip of relief bridges a seam


def _rim_at_seams(m, z, border):
    """Outermost radius of wedge slices at height z, `border` mm in from the edge at each seam."""
    sl = m.slice(z)
    out = []
    for k in range(12):
        a = np.radians((k * 30) + z * s.TWIST_RATE)
        u, n = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
        for side in (-1, 1):
            r = np.array([1.0, 40.0])[:, None]
            off = side * (s.GAP / 2 + border) * s.JOINT.tilt(s.SUN_R)
            ray = CrossSection([np.vstack([r * u + (off - 0.01) * n,
                                           (r * u + (off + 0.01) * n)[::-1]])])
            hit = np.vstack((sl ^ ray).to_polygons())
            out.append(np.hypot(*hit.T).max())
    return np.array(out)


def test_wedge_edges_are_bevelled():
    w = Manifold.batch_boolean(s.SOYOMBO.wedges(), OpType.Add)
    for z in (s.SUN_C, s.SUN_C + 8):              # across the meander, and on the bare sun
        sun = np.sqrt(s.SUN_R ** 2 - (z - s.SUN_C) ** 2)
        assert np.all(_rim_at_seams(w, z, 0.05) < sun - 0.3), z           # the edge is broken
        rim = _rim_at_seams(w, z, s.BEVEL.size + 0.15)
        assert np.allclose(rim, sun, atol=0.06), z        # then plain sun: no relief up to it


def test_bevel_spares_horn_and_flame_tip():
    p = s.SOYOMBO.profile()
    d = bevel_depths(p, s.JOINT, s.BEVEL)
    assert d.max() <= s.BEVEL.size + 1e-9
    assert np.all(d[np.argmin(np.linalg.norm(p - s.HORN, axis=1))] < 1e-6)
    assert np.all(d[p[:, 0] <= s.BEVEL.radii[0]] < 1e-6)


def test_relief_stops_short_of_seams_without_slivers():
    near = seam_borders(s.JOINT, s.RELIEF_BORDER - 0.05)
    for relief in (s.sun_band(), s.moon_frieze()):
        kept = _trimmed(relief)
        assert (relief ^ near).volume() > 1               # control: it did cross the seams
        assert (kept ^ near).volume() < 1e-3
        assert min(p.volume() for p in kept.decompose()) >= s.RELIEF_MIN
        assert kept.volume() > 0.6 * relief.volume()      # the ornament still reads


def _floating(m, layer=0.2, speck=0.05):
    """(z, mm^2, r) of every island of m's layers that starts in mid-air: nothing of the layer
    below under it. Specks smaller than a dab of the nozzle are not printed at all."""
    out, below = [], None
    for z in np.arange(layer / 2, m.bounding_box()[5], layer):
        here = m.slice(z)
        if below is not None:
            for i in here.decompose():
                if i.area() > speck and (i ^ below).area() < 0.02 * i.area():
                    x0, y0, x1, y1 = np.ravel(i.bounds())
                    out.append((round(z, 2), round(i.area(), 3),
                                round(float(np.hypot(x0 + x1, y0 + y1)) / 2, 1)))
        below = here
    return out


def test_no_part_of_a_wedge_starts_in_mid_air():
    for k, m in enumerate(s.SOYOMBO.wedges()):
        assert not _floating(m), k
    bare = s.JOINT.build_wedges(grooved_body(s.SOYOMBO.profile(), s.JOINT, s.BEVEL))[1]
    assert _floating(bare)                    # control: dovetails cut off by the sun's underside
