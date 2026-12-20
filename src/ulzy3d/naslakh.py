"""The түмэн наслах (tümen naslakh, "live ten thousand years"): the round longevity sign of Buryat
and Mongolian ornament, its black strokes as a drawing.

Redrawn after a picture of the round sign, its proportions measured, not traced. A ring in four
arcs, a hooked fret in each quarter hanging from it, three bands across, and two short stubs
joining the middle band to the others.
"""
import numpy as np

from .drawings import FOLDER, TOL, Drawing, svg_drawing

# Drawn in a disc, `ring`.
NASLAKH = svg_drawing(FOLDER / "naslakh.svg", holes=True)


def rings(sign: Drawing) -> tuple[float, float]:
    """The black ring's inner and outer radius, as shares of `ring`: of the circles about its
    centre that the outline follows for at least half a turn. Raises where there are not two."""
    radii, turns = [], []
    for p in sign.place(*sign.on_ring(1.0)).to_polygons():
        q = np.roll(p, -1, axis=0)
        # the middle keeps out a straight stroke from ring to ring, only its ends are on one
        far = np.hypot(*np.stack([p, q, (p + q) / 2]).T)        # edge, (end, end, middle)
        round_ = np.ptp(far, axis=1) < TOL
        a, b = (np.arctan2(e[:, 1], e[:, 0]) for e in (p, q))
        turn = np.abs((b - a + np.pi) % (2 * np.pi) - np.pi)
        radii.append(far[round_, :2].mean(axis=1))
        turns.append(turn[round_])
    r, turn = (np.concatenate([[], *x]) for x in (radii, turns))
    order = np.argsort(r)
    r, turn = r[order], turn[order]
    apart = np.flatnonzero(np.diff(r) > TOL) + 1
    found = [float(np.average(g, weights=t))
             for g, t in zip(np.split(r, apart), np.split(turn, apart)) if t.sum() >= np.pi]
    if len(found) != 2:
        raise ValueError(f"{sign.name}: the black ring's two edges are not round about the ring's "
                         f"centre: {len(found)} such circles, not 2")
    return found[0], found[1]


def sign_errors(sign: Drawing) -> list[str]:
    """What the sign lost of what it must keep, empty when nothing. Each starts with its name."""
    if errs := sign.check():
        return errs
    try:
        rings(sign)
    except ValueError as e:
        return [str(e)]
    return []
