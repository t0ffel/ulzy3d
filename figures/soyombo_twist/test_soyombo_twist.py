import re, zipfile
from dataclasses import replace
from ulzy3d.cli import main
from ulzy3d.plate import BED_X, BED_Y
import numpy as np
import pytest
from manifold3d import JoinType, Manifold, OpType
from figures.soyombo_twist import model as s
from ulzy3d.fidget import TwistFidget, bevel_depths, grooved_body, seam_borders, trim_relief
from printing import LAYER, MAX_SLOPE_DEG, MIN_BED_CONTACT, MIN_XY_WALL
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


def test_profile_overhang_within_limit():
    p = s.SOYOMBO.profile()
    dr, dz = np.diff(p[:, 0]), np.diff(p[:, 1])
    outward = dr > 0                      # surface moving out while going up = overhang
    assert np.all(dr[outward] <= dz[outward] * np.tan(np.radians(MAX_SLOPE_DEG)) + 1e-6)


def test_body_bbox():
    b = np.ravel(s.SOYOMBO.body().bounding_box())  # (xmin, ymin, zmin, xmax, ymax, zmax)
    assert abs(b[2]) < 1e-6 and abs(b[5] - s.HEIGHT) < 1e-6
    assert 0 < (b[3] - b[0]) - 2 * s.MOON_R <= 2 * s.FRIEZE_H + 0.01  # the moon is widest, frieze on
    assert b[5] - b[2] <= 72                      # hand-sized, egg-like


def test_section_wall_survives_min_wall():
    sec = s.SOYOMBO.wedge_section(0)
    assert len(sec.offset(-MIN_XY_WALL / 2).decompose()) == 1  # neck/head not thinner than 1.2


@pytest.mark.slow
def test_twelve_connected_wedges():
    w = s.SOYOMBO.wedges()
    assert len(w) == 12
    assert all(len(m.decompose()) == 1 and m.volume() > 1000 for m in w)
    assert all(m.genus() == 0 for m in w)


@pytest.mark.slow
def test_neighbour_gap():
    w = s.SOYOMBO.wedges()
    for k in range(12):
        assert w[k].min_gap(w[(k + 1) % 12], 1.0) >= 0.35


@pytest.mark.slow
def test_flame_tip_clears_every_wedge():
    w = s.SOYOMBO.wedges()                    # the tip spike over the hole is near all of them
    for k in range(1, 12):
        assert w[s.TIP_WEDGE].min_gap(w[k], 1.0) >= 0.35


@pytest.mark.slow
def test_wedge_slides_along_spiral():
    w = s.SOYOMBO.wedges()
    for dz in (-3.25, 0.25, 3.25):  # off the 0.5 mm slice grid, so faceting shows
        moved = s.SOYOMBO.screw(w[0], dz)             # wedge 0 carries the flame tip: check all
        for n in w[1:]:
            assert (moved ^ n).volume() < 1e-3


def _others(w, k):
    return Manifold.batch_boolean([m for j, m in enumerate(w) if j != k], OpType.Add)


# off the 0.5 mm slice grid, from end stop to end stop
STROKE = np.linspace(-1, 1, 14) * (s.JOINT.travel - 0.1)


def test_stroke_is_long_enough_to_play_with():
    assert s.JOINT.travel >= 8                # between neighbours; 6 times that across the ring


@pytest.mark.slow
@pytest.mark.parametrize("k", range(s.N_WEDGES - 1))  # tip, side flames and tongues differ by wedge
def test_every_wedge_slides_between_its_stops(k):     # one test per wedge, to run in parallel
    w = s.SOYOMBO.wedges()
    # k sliding by dz past j is j sliding by -dz past k: the +-stroke covers j < k
    rest = Manifold.batch_boolean(w[k + 1:], OpType.Add)
    for dz in STROKE:
        assert (s.SOYOMBO.screw(w[k], dz) ^ rest).volume() < 1e-3, dz


@pytest.mark.slow
@pytest.mark.parametrize("way", [1, -1], ids=["up", "down"])
def test_no_wedge_slides_out_of_its_neighbour(way):
    """The first print fell apart: nothing kept a wedge from sliding all the way out."""
    w = s.SOYOMBO.wedges()
    for k in range(s.N_WEDGES):
        stop = s.JOINT.slide_limit(w[k], w[(k + 1) % s.N_WEDGES], way)
        assert stop is not None, f"wedge {k} slides right out"
        assert stop == pytest.approx(s.JOINT.travel, abs=0.6), k


@pytest.mark.slow
def test_stop_grooves_are_walled_in_by_the_sun():
    bare = replace(s.JOINT, stop_zone=None).build_wedges()[0]
    cut = s.JOINT.stop_groove() ^ bare                    # what the groove adds to the slot
    assert cut.volume() > 20
    around = Manifold.cylinder(s.HEIGHT + 2, 40).translate((0, 0, -1)) - s.SOYOMBO.body()
    assert around.min_gap(cut, 3.0) >= MIN_XY_WALL


@pytest.mark.slow
def test_wrong_handed_screw_jams():
    w = s.SOYOMBO.wedges()                    # control: the stroke check can fail
    rest = _others(w, 0)
    for dz in (-3.25, 3.25):
        moved = w[0].translate((0, 0, dz)).rotate((0, 0, -dz * s.TWIST_RATE))
        assert (moved ^ rest).volume() > 1


@pytest.mark.slow
@pytest.mark.parametrize("pose", ["alternate", "mountain", "half_out"])
def test_fully_expanded_pose_is_collision_free(pose):
    h = s.JOINT.travel - 0.1                  # the most between neighbours, all round the ring
    dz = {"alternate": [k % 2 * h for k in range(12)],          # every other one up
          "mountain": [min(k, 12 - k) * h for k in range(12)],  # up one side, down the other
          "half_out": [min(k, 12 - k) * h / 2 for k in range(12)],
          }[pose]
    moved = [s.SOYOMBO.screw(m, d) for m, d in zip(s.SOYOMBO.wedges(), dz)]
    for i in range(12):
        for j in range(i + 1, 12):
            assert (moved[i] ^ moved[j]).volume() < 1e-3, (pose, i, j)


@pytest.mark.slow
def test_wedge_captured_radially():
    w = s.SOYOMBO.wedges()
    a = np.radians(15)                       # wedge 0's mid-angle
    out = w[0].translate((np.cos(a), np.sin(a), 0))  # 1 mm straight out
    assert (out ^ w[1]).volume() > 1 or (out ^ w[11]).volume() > 1


def _sharp_inner_corners(joint):
    """Wedge 0's convex corners of 100 deg or less at its inner end, where a slicer starts its
    layers: how far each is from the next wedges."""
    p = max(joint.wedge_section(0).to_polygons(), key=len)
    a, b = p - np.roll(p, 1, axis=0), np.roll(p, -1, axis=0) - p
    turn = np.degrees(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], np.sum(a * b, axis=1)))
    c = p[(turn >= 80) & (np.hypot(*p.T) < 5)]
    beside = joint.wedge_section(1) + joint.wedge_section(-1)
    gap = [Manifold.cylinder(1, 0.01).translate((*q, 0)).min_gap(Manifold.extrude(beside, 1), 3)
           for q in c]
    return np.array(gap)


def test_layers_do_not_start_in_the_gaps():
    """Two wedges of a print were stuck together. At some seams both wedges' layers started at
    the corners beside the gap, 0.4 mm apart: the blobs there can weld the wedges."""
    space = _sharp_inner_corners(s.JOINT)
    assert len(space) == 1 and space[0] >= 2 * s.GAP      # only the nose, in the wedge's middle
    space = _sharp_inner_corners(replace(s.JOINT, nose_r=None))
    assert len(space) == 2 and space.max() < 1.2 * s.GAP  # control: a blunt end's two corners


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


@pytest.mark.slow
def test_3mf_one_object_on_bed(tmp_path):
    out = tmp_path / "nested" / "soyombo_twist.3mf"
    main(["plate", "soyombo_twist", "--out", str(out)])
    with zipfile.ZipFile(out) as z:
        xml = z.read("3D/3dmodel.model").decode()
    assert xml.count("<object ") == 1 and xml.count("<item ") == 1
    v = np.array(re.findall(r'<vertex x="([^"]+)" y="([^"]+)" z="([^"]+)"', xml), float)
    assert abs(v[:, 2].min()) < 1e-6
    assert np.allclose((v[:, :2].min(0) + v[:, :2].max(0)) / 2, (BED_X / 2, BED_Y / 2), atol=0.1)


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
    assert s.HORN[1] - s.STEM_BOT[1] >= 6                   # deep in the notch behind the horns
    d = np.linalg.norm(moon_in[:-3, None, :] - sun[None, :, :], axis=2).min()
    assert d >= 2.0                                         # moon and sun visibly apart


def _bending_modulus(sec):
    """Elastic section modulus, mm^3, about the axis the section is weakest against."""
    area, first, second = 0.0, np.zeros(2), np.zeros((2, 2))
    for p in sec.to_polygons():
        q = np.roll(p, -1, axis=0)
        c = p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]
        area += c.sum() / 2
        first += c @ (p + q) / 6
        second += ((p + q).T * c @ (p + q) + p.T * c @ p + q.T * c @ q) / 24
    mid = first / area
    a = np.linspace(0, np.pi, 90)
    stress = ((np.vstack(sec.to_polygons()) - mid)
              @ np.linalg.inv(second - area * np.outer(mid, mid)) @ [np.cos(a), np.sin(a)])
    return 1 / np.abs(stress).max()


def test_bending_modulus_of_a_rectangle():
    assert _bending_modulus(CrossSection.square((3, 5)).translate((7, 2))) == pytest.approx(
        5 * 3 ** 2 / 6 / np.hypot(1, 3 / 5), rel=1e-3)      # weakest askew, at a corner


@pytest.mark.slow
def test_moon_does_not_snap_off_the_sun():
    """A printed one fell and a wedge lost its moon: each wedge's stem was only 17 mm^2, with a
    bending modulus of 5.8 mm^3."""
    for k, w in enumerate(s.SOYOMBO.wedges()):
        for z in np.arange(1.0, s.SUN_C, 0.5):
            stem = min(w.slice(z).decompose(),              # the innermost: not the horn
                       key=lambda c: np.hypot(*np.vstack(c.to_polygons()).T).min())
            assert stem.area() >= 45, (k, z)
            assert _bending_modulus(stem) >= 30, (k, z)


def test_dovetails_run_whole_through_the_stem():
    assert s.STEM_R >= s.JOINT_R + s.HEAD_W / 2 + s.JOINT.shrink + MIN_XY_WALL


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


@pytest.mark.slow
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


@pytest.mark.slow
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
    assert bb[5] < s.HORN_FROM_Z                       # ... and below the horns
    v = np.asarray(raised.to_mesh().vert_properties)[:, :3]
    assert np.hypot(v[:, 0], v[:, 1]).max() < s.MOON_R + s.FRIEZE_H + 0.01
    assert (s.SOYOMBO.body() - _revolved_body()).volume() > raised.volume() - 1  # part of the body


def test_frieze_repeats_seamlessly_around_the_moon():
    f = s.moon_frieze()
    turned = f.rotate((0, 0, 360 / s.FRIEZE_N))
    assert (f - turned).volume() < 0.02 * f.volume()   # n identical periods, no seam
    assert (f - f.rotate((0, 0, 180 / s.FRIEZE_N))).volume() > 0.2 * f.volume()  # control


@pytest.mark.slow
def test_frieze_relief_height_and_stroke_width():
    v = np.asarray(s.moon_frieze().to_mesh().vert_properties)[:, :3]
    h = s.RevolvedSurface(s.SOYOMBO.profile(), closed_solid=True).project(v).h
    assert 0.7 < h.max() <= s.FRIEZE_H + 0.05          # stands out next to the seams' grooves
    _, v0, _, v1 = np.ravel(s.frieze_cell().bounds())
    surf = s.moon_surface()
    r, *_ = surf.meridian(np.linspace(v0, v1, 50))
    assert min(c.width for c in s.frieze_strokes()) * r.min() / surf.r_ref >= MIN_XY_WALL


def _trimmed(relief, border=s.FRIEZE_BORDER):
    return trim_relief(relief, s.JOINT, border, s.RELIEF_MIN)


@pytest.mark.slow
def test_every_wedge_carries_one_whole_curl():
    frieze = s.moon_frieze()
    kept = _trimmed(frieze)
    assert len(kept.decompose()) == s.N_WEDGES         # one piece each: no scraps
    assert kept.volume() > 0.75 * frieze.volume()
    surf = s.moon_surface()
    seen = set()
    for j in range(s.FRIEZE_N):
        for c in s.frieze_strokes()[1:]:
            p = c.path.sample(max_step=0.2)
            r, z, *_ = surf.meridian(p[:, 1])
            at = (p[:, 0] + j * surf.u_period / s.FRIEZE_N) / surf.r_ref - np.radians(s.TWIST_RATE) * z
            k = at / (2 * np.pi / s.N_WEDGES)          # in wedges: whole numbers are seams
            assert len(set(np.floor(k))) == 1          # the curl never crosses a seam
            edge = np.minimum(k % 1, 1 - k % 1) * 2 * np.pi * r / s.N_WEDGES / s.JOINT.tilt(r)
            whole = edge > s.GAP / 2 + s.FRIEZE_BORDER + c.width / 2
            assert whole.mean() > 0.8                  # and hardly loses any of its stroke
            assert edge.min() > s.GAP / 2 + s.FRIEZE_BORDER
            seen.add(int(np.floor(k[0])) % s.N_WEDGES)
    assert len(seen) == s.N_WEDGES


def test_frieze_curls_stay_open():
    """The chamfers under the strokes leave the moon showing inside the curls."""
    foot = s.frieze_slab().slice(0.0)
    for c in s.frieze_strokes()[1:]:
        p = c.path.sample(max_step=0.2)
        eye = CrossSection.circle(0.5).translate(tuple((p.min(0) + p.max(0)) / 2))
        assert (eye ^ foot).area() < 0.25 * eye.area()


def _hanging(relief, layer=LAYER):
    """mm^2 of the moon's layers, relief on, further than a line's width (0.35 mm) outside the
    layer below: printed on air. The total and the worst layer's."""
    b = grooved_body(s.SOYOMBO.profile(), s.JOINT, s.BEVEL) + _trimmed(relief)
    cuts = [b.slice(z) for z in np.arange(0.9, s.HORN_FROM_Z, layer)]
    a = [(up - low.offset(0.35, JoinType.Round)).area() for low, up in zip(cuts, cuts[1:])]
    return sum(a), max(a)


@pytest.mark.slow
def test_frieze_lower_edges_stand_on_the_moon(monkeypatch):
    total, worst = _hanging(s.moon_frieze())
    assert total < 1.0 and worst < 0.15                # specks, smaller than a bead is wide
    monkeypatch.setattr(s, "_frieze_run", np.zeros_like)   # control: unchamfered, edges hang
    assert _hanging(s.moon_frieze())[0] > 2.5


def test_frieze_too_low_on_the_moon_is_refused():
    with pytest.raises(ValueError, match="too low"):
        s._frieze_run(np.array([2.0]))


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


@pytest.mark.slow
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


@pytest.mark.slow
def test_relief_stops_short_of_seams_without_slivers():
    for relief, border in ((s.sun_band(), s.RELIEF_BORDER), (s.moon_frieze(), s.FRIEZE_BORDER)):
        assert border > s.BEVEL.size                      # clear of the bevelled edges
        near = seam_borders(s.JOINT, border - 0.05)
        kept = _trimmed(relief, border)
        assert (relief ^ near).volume() > 1               # control: it did cross the seams
        assert (kept ^ near).volume() < 1e-3
        assert min(p.volume() for p in kept.decompose()) >= s.RELIEF_MIN
        assert kept.volume() > 0.6 * relief.volume()      # the ornament still reads
