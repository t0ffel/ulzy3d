"""The түмэн наслах (tümen naslakh, "live ten thousand years"): the round longevity sign of Buryat
and Mongolian ornament, as the black strokes of a 2D CrossSection in a disc of radius 1.

Redrawn from rectangles and straight strokes after the round sign in assets/, its proportions
measured, not traced. A ring in four arcs, a hooked fret in each quarter hanging from it, three
bands across, and a short stub joining the middle band to the upper one.
"""
import numpy as np
from manifold3d import CrossSection

SEGMENTS = 256

RING_IN = 0.85          # of the radius; the ring runs out to `ring_out`, 1 as drawn
SLIT = 0.065            # half width of the slit down the middle, through ring and frets
STEM = 0.16             # a fret's stem, from the slit out to here
BAR = (0.42, 0.53)      # a fret's bar, from the bands outward (y)
BAR_END = 0.48          # x: clear of the ring, for the ground between
HOOK = ((0.45, 0.475), (0.40, 0.56), 0.11)  # the hook back up and in: from, to, width
BAND_MID = 0.05         # half height of the middle band
BAND = (0.18, 0.28)     # the outer bands (y); the ring is open beside the bands between them
STUB = 0.06             # half width of a stub between bands
RINGS = (RING_IN, 1.0)  # radii of the round seams: inside the ring, and round it


def rect(x0, y0, x1, y1) -> CrossSection:
    return CrossSection([[(x0, y0), (x1, y0), (x1, y1), (x0, y1)]])


def stroke(a, b, w) -> CrossSection:
    """A straight stroke of width w from a to b, square ended."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = np.array([-(b - a)[1], (b - a)[0]])
    n *= w / 2 / np.linalg.norm(n)
    return CrossSection([[tuple(a - n), tuple(b - n), tuple(b + n), tuple(a + n)]])


def disc(r: float, n: int = SEGMENTS) -> CrossSection:
    return CrossSection.circle(r, n)


def naslakh(joined: bool = True, ring_out: float = 1.0) -> CrossSection:
    """The black strokes. As drawn, they are two pieces, the lower band and frets on their own;
    joined adds the lower stub, the upper one's mirror, and makes them one. ring_out: where the
    ring ends; less than 1 thins it, and leaves ground round it out to the disc's edge."""
    ring = disc(ring_out) - disc(RING_IN)
    ring -= rect(-SLIT, -2, SLIT, 2)
    ring -= rect(-2, -BAND[0], 2, BAND[0])
    fret = (rect(SLIT, BAR[0], STEM, 1.1)               # stem, from the ring down
            + rect(SLIT, BAR[0], BAR_END, BAR[1])        # bar out to the side
            + (stroke(*HOOK) ^ rect(0, BAR[0], BAR_END, 1)))  # hook, flush with the bar's end
    upper = fret + fret.mirror((1, 0)) + rect(-1.1, BAND[0], 1.1, BAND[1])
    middle = rect(-1.1, -BAND_MID, 1.1, BAND_MID) + rect(-STUB, 0.0, STUB, BAND[0] + 0.01)
    if joined:
        middle += rect(-STUB, -BAND[0] - 0.01, STUB, 0.0)
    return (ring + upper + upper.mirror((0, 1)) + middle) ^ disc(ring_out)
