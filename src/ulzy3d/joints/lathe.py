"""Turned solids for the manifold3d joints."""
from manifold3d import CrossSection, Manifold


def lathe(pts, segments: int, start: float = 0.0, end: float = 360.0) -> Manifold:
    """The outline pts, (r, z) either way round, swept about the z axis from start to end deg."""
    s = CrossSection([pts])
    s = s if s.area() > 0 else CrossSection([pts[::-1]])
    return Manifold.revolve(s, segments, end - start).rotate((0, 0, start))
