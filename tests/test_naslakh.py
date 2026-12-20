"""The naslakh, the round longevity sign: its drawing, and its black ring as measured on it."""
from dataclasses import replace

import numpy as np
import pytest
from manifold3d import CrossSection

from ulzy3d import drawings
from ulzy3d.drawings import FOLDER, TOL, svg_drawing
from ulzy3d.naslakh import NASLAKH, rings, sign_errors

UNIT = NASLAKH.marks["ring"].r


def redrawn(change):
    """The sign, its outline changed; its ring is about the origin."""
    return replace(NASLAKH, outline=change(NASLAKH.outline))


def test_the_rings_radii_are_measured_on_the_outline():
    assert sign_errors(NASLAKH) == []
    assert rings(NASLAKH) == pytest.approx((0.85, 0.95), abs=2e-4)
    assert rings(redrawn(lambda o: o.scale((0.9, 0.9)))) == pytest.approx((0.765, 0.855), abs=2e-4)
    heavier = redrawn(lambda o: o.offset(0.005 * UNIT))
    assert rings(heavier) == pytest.approx((0.845, 0.955), abs=2e-4)
    annulus = CrossSection.circle(0.95 * UNIT, 160) - CrossSection.circle(0.85 * UNIT, 160)
    assert rings(redrawn(lambda o: o + annulus)) == pytest.approx((0.85, 0.95), abs=2e-4)


def cubic_circle(r):
    """A path's circle as an editor writes it: four cubics."""
    k = 4 / 3 * (np.sqrt(2) - 1) * r
    return (f"M{r},0 C{r},{k} {k},{r} 0,{r} C{-k},{r} {-r},{k} {-r},0 "
            f"C{-r},{-k} {-k},{-r} 0,{-r} C{k},{-r} {r},{-k} {r},0 Z ")


def test_a_closed_ring_written_as_cubics_is_round(tmp_path):
    svg = tmp_path / "naslakh.svg"
    svg.write_text('<svg xmlns="http://www.w3.org/2000/svg"><circle id="ring" r="100"/>'
                   f'<path id="outline" d="{cubic_circle(95)}{cubic_circle(85)}"/></svg>')
    ring = svg_drawing(svg, holes=True)
    assert rings(ring) == pytest.approx((0.85, 0.95), abs=5e-4)
    # in the sign: the code's arcs go, its ring is the cubics' alone
    sign = redrawn(lambda o: (o ^ CrossSection.circle(90, 160)) + ring.outline)
    assert sign_errors(sign) == [] and rings(sign) == pytest.approx((0.85, 0.95), abs=5e-4)


def test_an_outline_in_edges_shorter_than_the_tolerance_is_measured_the_same():
    def divided(p, most=0.5 * TOL * UNIT):
        ends = zip(p, np.roll(p, -1, axis=0))
        return np.vstack([a + (b - a) * np.arange(n)[:, None] / n for a, b in ends
                          for n in [int(np.ceil(np.hypot(*(b - a)) / most))]])
    fine = redrawn(lambda o: CrossSection([divided(p) for p in o.to_polygons()]))
    longest = max(np.hypot(*(p - np.roll(p, 1, axis=0)).T).max() for p in fine.outline.to_polygons())
    assert longest < TOL * UNIT
    assert rings(fine) == pytest.approx((0.85, 0.95), abs=2e-4)


@pytest.mark.parametrize("sides", [160, 720, 2880])
@pytest.mark.parametrize("wider", [1.005, 1.01, 1.05])
def test_an_oval_ring_is_refused_however_finely_it_is_read(monkeypatch, wider, sides):
    monkeypatch.setattr(drawings, "SIDES", sides)
    sign = svg_drawing(FOLDER / "naslakh.svg", holes=True)
    assert sign_errors(sign) == []
    err, = sign_errors(replace(sign, outline=sign.outline.scale((wider, 1))))
    assert err.startswith("naslakh") and "round" in err


def test_a_sign_without_a_round_ring_is_refused_by_name():
    oval = redrawn(lambda o: o.scale((1.05, 1)))
    ringless = redrawn(lambda o: o ^ CrossSection.square((UNIT, UNIT), True))   # in pieces, too
    for lost in (oval, ringless):
        assert sign_errors(lost)[0].startswith("naslakh")
        with pytest.raises(ValueError, match="naslakh.*round"):
            rings(lost)
    assert "round" in sign_errors(oval)[0]
    assert "no ring" in sign_errors(replace(NASLAKH, marks={}))[0]


def test_the_naslakh_is_symmetric_and_about_half_ink():
    s = NASLAKH.place(*NASLAKH.on_ring(1.0))
    assert (s ^ s.mirror((1, 0))).area() == pytest.approx(s.area(), rel=1e-4)
    assert 0.35 < s.area() / np.pi < 0.6
