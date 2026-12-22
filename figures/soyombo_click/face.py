"""The ornament on the sun's face: a strip bent into a ring."""
import numpy as np
from manifold3d import CrossSection, OpType

STEP = 0.02         # of a repeat, the straight sides a bent line is made of


def ringed(repeat: CrossSection, n: int, mid: float) -> CrossSection:
    """`repeat`, 1 long from x = 0, about y = 0, `n` times round a circle of radius `mid` mm, which
    keeps its lengths. Its top is outside."""
    size, contours = 2 * np.pi * mid / n, []
    for p in repeat.to_polygons():
        sides = zip(p, np.roll(p, -1, 0))
        line = np.vstack([a + (b - a) * np.arange(k)[:, None] / k for a, b in sides
                          for k in [max(1, int(np.ceil(np.hypot(*(b - a)) / STEP)))]])
        a, r = np.pi / 2 - line[:, 0] * 2 * np.pi / n, mid + line[:, 1] * size
        contours.append(np.column_stack([r * np.cos(a), r * np.sin(a)]))
    from_one = CrossSection(contours)
    return CrossSection.batch_boolean([from_one.rotate(k * 360 / n) for k in range(n)], OpType.Add)
