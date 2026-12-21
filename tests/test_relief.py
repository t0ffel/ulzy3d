"""Flat relief wrapped onto pattern surfaces (ulzy3d.relief): strokes to sections, the raise
along the normal, and the whole route from a symmetry group to a closed mesh. Outlines ridged."""
import numpy as np
import pytest
from manifold3d import CrossSection, Error, Manifold, OpType

from ulzy3d.pattern import (
    CylinderSurface,
    DomedCuffSurface,
    EllipticCuffSurface,
    FriezeGroup,
    Line,
    PathBuilder,
    RevolvedSurface,
    Stroke,
    StrokePath,
)
from ulzy3d.relief import along, normal_raise, ridge, rounded, stroke_section, wrap_relief
from printing import LAYER, MIN_XY_WALL


def test_stroke_section_is_the_tapered_stroke():
    stroke = Stroke(StrokePath([Line((1.0, 2.0), (11.0, 2.0))]), width=(2.0, 1.0))
    sec = stroke_section(stroke, segs=96)
    x0, y0, x1, y1 = np.ravel(sec.bounds())
    assert np.allclose((x0, y0, x1, y1), (0.0, 1.0, 11.5, 3.0), atol=0.01)
    # trapezium + two end caps (half discs, to the taper's small angle)
    assert sec.area() == pytest.approx(15 + np.pi / 2 * (1 + 0.25), rel=0.005)


SURFACES = {
    "cylinder": CylinderSurface(10.0),
    "dome": RevolvedSurface([(15 * np.cos(a), 15 * np.sin(a)) for a in np.linspace(-0.8, 0.8, 200)],
                            closed_solid=False),
    "domed cuff": DomedCuffSurface(),
    "oval cuff": EllipticCuffSurface(),
}


@pytest.mark.parametrize("surf", SURFACES.values(), ids=SURFACES)
def test_normal_raise_lifts_t_mm_off_any_surface(surf):
    v0, v1 = (8.0, 12.0) if surf is SURFACES["dome"] else (-3.0, 3.0)
    u, v = (g.ravel() for g in np.meshgrid(np.linspace(-20, 20, 9), np.linspace(v0, v1, 7)))
    for t in (-0.3, 0.0, 0.6):
        p = normal_raise(surf)(u, v, np.full_like(u, t))
        assert p.shape == (len(u), 3)
        assert np.allclose(surf.project(p).h, t, atol=2e-3)


def test_wrapped_band_closes_into_a_ring():
    R, h, n = 10.0, 1.0, 6
    surf = CylinderSurface(R)
    period = surf.u_period / n
    slab = Manifold.cube((period + 0.1, 4.0, h)).translate((-0.05, 0, 0))
    ring = wrap_relief(slab, normal_raise(surf), period, n, max_edge=0.4)
    assert ring.status() == Error.NoError
    assert len(ring.decompose()) == 1 and ring.genus() == 1
    assert ring.volume() == pytest.approx(np.pi * ((R + h) ** 2 - R ** 2) * 4.0, rel=0.002)
    few = wrap_relief(slab, normal_raise(surf), period, n - 1, max_edge=0.4)
    assert few.genus() == 0                            # control: one period short, still open


def test_wrap_relief_rejects_an_inside_out_raise():
    surf = CylinderSurface(10.0)
    inward = lambda u, v, t: normal_raise(surf)(u, v, -t)
    with pytest.raises(ValueError, match="inside out"):
        wrap_relief(Manifold.cube((5.0, 4.0, 1.0)), inward, 5.0, 2, max_edge=0.5)


def test_frieze_group_tiling_becomes_a_closed_relief_on_a_ring():
    """Symmetry group -> strokes -> slab -> mesh. The motif is half a wave with one curl; the
    glide reflection of p11g makes the other half, curl hanging the other way."""
    surf, n, h, sink = CylinderSurface(10.0), 4, 0.6, 0.3
    L = surf.u_period / n
    A, w = 0.22 * L, 0.1 * L
    half = PathBuilder((0.0, -A), heading=0.0).biarc_to((L / 2, A), end_heading=0.0).build()
    curl = (PathBuilder((L / 2, A), heading=0.0)
            .spiral_turn(-1.4 * np.pi, r_start=0.15 * L, r_end=0.07 * L).build())
    motif = [Stroke(half, width=w), Stroke(curl, width=(w, 0.8 * w))]
    assert 0.8 * w >= MIN_XY_WALL and h >= 2 * LAYER   # thinnest stroke and height print

    group = FriezeGroup("p11g", period=L)
    cell = CrossSection.batch_boolean(
        [stroke_section(g.apply_pattern(m)) for g in group.elements() for m in motif],
        OpType.Add).simplify(0.01)
    slab = Manifold.extrude(cell, sink + h).translate((0, 0, -sink))
    relief = wrap_relief(slab, normal_raise(surf), L, n, max_edge=0.4)

    assert relief.status() == Error.NoError
    assert len(relief.decompose()) == 1 and relief.genus() >= 1   # one ring, closed all round
    p = np.asarray(relief.to_mesh().vert_properties)[:, :3]
    r = np.hypot(p[:, 0], p[:, 1])
    assert np.allclose((r.min(), r.max()), (surf.radius - sink, surf.radius + h), atol=0.01)

    differ = lambda a, b: ((a - b).volume() + (b - a).volume()) / relief.volume()
    step = 360 / n
    assert differ(relief, relief.rotate((0, 0, step))) < 0.02     # the group's translation ...
    flipped = relief.mirror((0, 0, 1))
    assert differ(relief, flipped.rotate((0, 0, step / 2))) < 0.02   # ... and its glide
    assert differ(relief, flipped) > 0.2               # control: no plain mirror in p11g

    blank = Manifold.cylinder(12.0, surf.radius, quality=256, center=True)
    blank -= Manifold.cylinder(13.0, surf.radius - 1.5, quality=256, center=True)
    ring = blank + relief
    assert len(ring.decompose()) == 1 and ring.genus() == 1       # fused to its ring, no voids
    assert ring.volume() - blank.volume() > 0.5 * relief.volume()


def test_ridge_rises_from_the_edge_to_the_middle():
    disc = ridge(along(CrossSection.circle(10, 160)), edge=3.0, slope=0.5)      # a low cone on a drum
    assert disc.bounding_box()[5] == pytest.approx(3 + 0.5 * 10, abs=0.02)
    assert disc.slice(2.9).area() == pytest.approx(np.pi * 100, rel=2e-3)
    bar = ridge(along(CrossSection.square((20, 6))), edge=2.0, slope=1.0)
    assert bar.bounding_box()[5] == pytest.approx(5.0, abs=0.02)


HOLED = CrossSection.circle(10) - CrossSection.circle(5)
TWO = CrossSection.circle(1) + CrossSection.circle(1).translate((5, 0))


@pytest.mark.parametrize("section", [HOLED, TWO, CrossSection()])
def test_along_takes_one_outline_without_holes(section):
    with pytest.raises(ValueError, match="one outline"):
        along(section)


def test_rounded_takes_points_off_and_leaves_straight_edges():
    sq = CrossSection.square((10, 10), True)
    got = rounded(sq, 1.0)
    assert sq.area() - got.area() == pytest.approx(4 - np.pi, rel=0.02)
    assert np.allclose(np.ravel(got.bounds()), np.ravel(sq.bounds()), atol=0.01)
