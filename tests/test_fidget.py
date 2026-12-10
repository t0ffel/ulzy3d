"""fidget.py on its own: a plain twist fidget whose wedge count, gap and twist rate are nobody
else's, so a helper that assumed another fidget's joint would miss its seams."""
import inspect

import numpy as np
import pytest
from manifold3d import CrossSection, Manifold

from ulzy3d import fidget
from ulzy3d.fidget import Bevel, TwistFidget, grooved_body, seam_borders, trim_relief
from ulzy3d.joints import ScrewSlideJoint, verify_all

JOINT = ScrewSlideJoint(height=24.0, n_wedges=7, twist_rate=3.0, gap=0.6, joint_r=9.0,
                        sector_r=20.0, neck_w=2.2, neck_l=2.2, head_w=4.6, head_l=2.2,
                        head_s=1.2,      # a bigger dovetail, for the wider gap
                        stop_zone=(1.5, 15.0))
BEVEL = Bevel(size=0.7)
OUTLINES = {"flat_top": [(13.5, 0), (16.0, 6), (17.0, 12), (16.0, 18), (13.5, 24)],
            "pointed": [(13.5, 0), (16.0, 5), (16.5, 10), (13.0, 16), (6.0, 21), (0, 24)]}
HEIGHTS = (3.1, 8.3, 12.2, 14.9)        # mm, all where the body is wider than the dovetails


@pytest.fixture(scope="module", params=list(OUTLINES))
def plain(request):
    return TwistFidget(request.param, OUTLINES[request.param], JOINT, bevel=BEVEL)


def _rim(m, z, angles):
    """Outermost radius of m's slice at height z, along each of the angles (rad)."""
    angles = np.atleast_1d(angles)
    p = max(m.slice(z).to_polygons(), key=lambda q: np.ptp(q[:, 0]))
    # star-shaped about the axis: the radius where each ray crosses the outline's edge
    a, b = p, np.roll(p, -1, axis=0)
    u = np.column_stack([np.cos(angles), np.sin(angles)])
    sa, sb = (np.outer(u[:, 0], q[:, 1]) - np.outer(u[:, 1], q[:, 0]) for q in (a, b))
    crosses = (sa * sb <= 0) & (sa != sb)
    t = sa / np.where(crosses, sa - sb, 1)
    return np.where(crosses, (u @ a.T) * (1 - t) + (u @ b.T) * t, 0).max(axis=1)


def test_knows_no_particular_fidget():
    assert "soyombo" not in inspect.getsource(fidget).lower()


@pytest.mark.slow
def test_plain_fidget_passes_every_joint_check(plain):
    assert len(plain.wedges()) == 7
    verify_all(plain)


def test_grooves_follow_the_seams(plain):
    outline = plain.profile()
    step = 2 * np.pi / JOINT.n_wedges
    angles = np.linspace(0, 2 * np.pi, 5000, endpoint=False)
    for z in HEIGHTS:
        r = np.interp(z, outline[:, 1], outline[:, 0])
        # mm along the rim from the nearest seam, where the joint's twist puts it at z
        off = r * np.abs((angles - np.radians(JOINT.twist_rate) * z + step / 2) % step - step / 2)
        edge = JOINT.gap / 2 * JOINT.tilt(r)                # the wedge's edge, then its bevel
        sunk = r - _rim(plain.body(), z, angles)
        assert np.all(sunk[off < edge] > 0.5 * BEVEL.size), z
        face = off > edge + BEVEL.size * JOINT.tilt(r) + 0.1
        assert face.mean() > 0.6
        assert np.all(np.abs(sunk[face]) < 0.12), z         # only the facets' sagitta


def test_bevel_starts_at_the_wedges_edge(plain):
    """Full size at the edge the joint's gap leaves, not at some other gap's."""
    outline = plain.profile()
    r, z = outline[np.argmax(outline[:, 0])]            # upright there: depth is radial
    edge = JOINT.gap / 2 * JOINT.tilt(r)
    width = BEVEL.size * JOINT.tilt(r)
    for k in range(JOINT.n_wedges):
        seam = np.radians(k * JOINT.step_deg + JOINT.twist_rate * z)
        for side in (-1, 1):
            at = seam + side * np.array([edge, edge + width / 2]) / r
            assert r - _rim(plain.body(), z, at) == pytest.approx(
                [BEVEL.size, BEVEL.size / 2], abs=0.04), (k, side)


def test_body_keeps_its_base_and_top(plain):
    outline = plain.profile()
    box = plain.body().bounding_box()
    assert box[2] == 0 and box[5] == pytest.approx(JOINT.height)
    for z, r in ((0.01, outline[0, 0]), (JOINT.height - 0.01, outline[-1, 0])):
        mid = np.radians(JOINT.twist_rate * z + JOINT.step_deg / 2)
        assert _rim(plain.body(), z, mid)[0] == pytest.approx(r, abs=0.12)


def test_bevel_max_depth_spares_what_it_is_told_to():
    outline = TwistFidget("", OUTLINES["flat_top"], JOINT).profile()
    spared = 12.2
    bevel = Bevel(size=0.7, max_depth=lambda r, z: 0.2 * np.maximum(np.abs(z - spared) - 1, 0))
    body = grooved_body(outline, JOINT, bevel)
    sunk = [np.interp(z, outline[:, 1], outline[:, 0])
            - _rim(body, z, np.radians(JOINT.twist_rate * z))[0] for z in (spared, spared + 6)]
    assert sunk[0] < 0.12 and sunk[1] > 0.5 * BEVEL.size


def test_outline_through_the_axis_is_refused():
    with pytest.raises(ValueError, match="axis"):
        grooved_body(np.array([(0, 0), (5, 5), (0, 10)], float), JOINT, BEVEL)


def test_relief_is_trimmed_at_the_seams():
    ring = Manifold.extrude(CrossSection.circle(18, 180) - CrossSection.circle(16, 180), 3)
    ring = ring.translate((0, 0, 10.5))
    border = 1.2
    kept = trim_relief(ring, JOINT, border, min_volume=1.0)
    assert (ring ^ seam_borders(JOINT, border)).volume() > 10     # control: it crossed them
    assert len(kept.decompose()) == 7
    wedges = JOINT.build_wedges()
    for k, w in enumerate(wedges):                    # one piece on each wedge, whole ...
        own = w ^ kept
        assert own.volume() == pytest.approx(kept.volume() / 7, rel=0.01), k
        for j in (k - 1, (k + 1) % 7):                # ... and `border` inside its edges
            assert own.min_gap(wedges[j], 5.0) >= border + JOINT.gap - 0.05, k


def test_hooks_get_the_fidgets_own_joint():
    given = []

    def extras(joint):
        given.append(joint)
        return Manifold()

    def finish(wedges, body, joint):
        given.append(joint)
        return wedges

    TwistFidget("hooked", OUTLINES["flat_top"], JOINT, extras=extras, finish=finish).wedges()
    assert given == [JOINT, JOINT]
