"""build123d solids shared by the joints and the pieces that use them."""
from build123d import Box, Pos


def box(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float):
    """Axis-aligned build123d Box from coordinate bounds."""
    return Pos((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2) * Box(x1 - x0, y1 - y0, z1 - z0)
