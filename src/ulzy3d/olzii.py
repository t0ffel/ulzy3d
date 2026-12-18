"""The өлзий (ölzii), the endless knot, as a 2D CrossSection: one band, a square standing on its
corner, drawn after assets/ornament2.jpg in a simplified form.

In the knot's own frame (before it is turned 45 deg) two strands run each way, crossing in a
square, and at each corner a square loop joins one strand of each way. One band in all; it
encloses five holes, the middle and the four loops'.
"""
from manifold3d import CrossSection

BAND = 1.0          # the band's width: the unit everything is drawn in
INNER = 1.0         # strands' inner edges, from the middle
REACH = 5.0         # the loops' outer edges, from the middle


def rect(x0, y0, x1, y1) -> CrossSection:
    return CrossSection([[(x0, y0), (x1, y0), (x1, y1), (x0, y1)]])


def olzii(height: float = 1.0) -> CrossSection:
    """The knot standing on its corner, `height` from bottom corner to top, centred."""
    i, o, w = INNER, REACH, BAND
    strands = (rect(-o, i, o, i + w) + rect(-o, -i - w, o, -i)          # two along x
               + rect(i, -o, i + w, o) + rect(-i - w, -o, -i, o))       # two along y
    loops = CrossSection()
    for sx in (1, -1):
        for sy in (1, -1):
            ring = rect(i, i, o, o) - rect(i + w, i + w, o - w, o - w)
            loops += ring.scale((sx, sy))
    knot = (strands + loops).rotate(45)
    return knot.scale((height / (2 * o * 2 ** 0.5),) * 2)
