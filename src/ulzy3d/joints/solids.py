"""manifold3d solids shared by the joints and the pieces that use them: the few shapes and
moves a flat, boxy print needs, named the way the joints think of them."""
import math

from manifold3d import CrossSection, Error, Manifold

SEGMENTS = 96   # sides of a round: the chord sags < 1 um at the hinges' radii


def box(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> Manifold:
    """Axis-aligned box from coordinate bounds."""
    return Manifold.cube((x1 - x0, y1 - y0, z1 - z0)).translate((x0, y0, z0))


def rod_y(x: float, z: float, y0: float, y1: float, r: float, segments: int = SEGMENTS) -> Manifold:
    """Cylinder of radius r along Y, from y0 to y1, on the axis through (x, *, z)."""
    return (Manifold.cylinder(y1 - y0, r, r, segments)
            .rotate((-90, 0, 0)).translate((x, y0, z)))


def polygon(points) -> CrossSection:
    """A simple polygon, wound either way (CrossSection keeps only counter-clockwise ones)."""
    (x, y) = zip(*points)
    twice_area = sum(x[i - 1] * y[i] - x[i] * y[i - 1] for i in range(len(points)))
    return CrossSection([list(points) if twice_area > 0 else list(points)[::-1]])


def moved(m: Manifold, dx: float = 0.0, dy: float = 0.0, dz: float = 0.0) -> Manifold:
    return m.translate((dx, dy, dz))


def turned_y(m: Manifold, x: float, z: float, deg: float) -> Manifold:
    """m turned deg about the axis along Y through (x, *, z), right-handed: positive lowers +x."""
    return m.translate((-x, 0, -z)).rotate((0, deg, 0)).translate((x, 0, z))


def overlap(a: Manifold, b: Manifold) -> float:
    """Volume a and b share, mm^3."""
    return (a ^ b).volume()


def gap(a: Manifold, b: Manifold, look: float = 2.0) -> float:
    """Least distance between a and b, looking no further than `look` (returned if farther)."""
    return a.min_gap(b, look)


def is_solid(m: Manifold) -> bool:
    """One valid, non-empty closed body."""
    return m.status() == Error.NoError and not m.is_empty() and len(m.decompose()) == 1


def bounds(m: Manifold) -> tuple[float, float, float, float, float, float]:
    """(xmin, ymin, zmin, xmax, ymax, zmax)."""
    return tuple(m.bounding_box())


def prism_x(x0: float, x1: float, y: float, z: float, half: float) -> Manifold:
    """Prism along X whose cross-section is a 45-deg square of half-diagonal `half`."""
    s = half * math.sqrt(2)
    return (Manifold.cube((x1 - x0, s, s), True).rotate((45, 0, 0))
            .translate(((x0 + x1) / 2, y, z)))
