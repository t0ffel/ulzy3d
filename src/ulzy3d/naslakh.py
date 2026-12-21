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

# An edge of the outline that runs round the centre:
ASLANT = 0.1                # its ends' radii differ by this much of its way round, at most
WIDEST = 2 * np.pi / 48     # rad it spans at most: curves are read finer, a straight stroke from
                            # ring to ring is longer


def rings(sign: Drawing) -> tuple[float, float]:
    """The black ring's inner and outer radius, as shares of `ring`: of the circles about its
    centre that the outline follows for at least half a turn, all of it in a band of radii TOL
    wide. Raises where there are not two."""
    radii, turns = [], []
    for p in sign.place(*sign.on_ring(1.0)).to_polygons():
        far, at = np.hypot(*p.T), np.arctan2(p[:, 1], p[:, 0])
        far_next = np.roll(far, -1)
        r = (far + far_next) / 2
        turn = np.abs((np.roll(at, -1) - at + np.pi) % (2 * np.pi) - np.pi)
        along = (np.abs(far_next - far) <= ASLANT * r * turn) & (turn <= WIDEST)
        radii.append(r[along])
        turns.append(turn[along])
    r, turn = (np.concatenate([[], *x]) for x in (radii, turns))
    order = np.argsort(r)
    r, turn = r[order], turn[order]
    found = []
    while turn.sum() >= np.pi:
        # the fullest band TOL wide, of those that begin at an edge
        ends = np.searchsorted(r, r + TOL, side="right")
        total = np.r_[0, np.cumsum(turn)]
        first = int(np.argmax(total[ends] - total[:-1]))
        band = slice(first, ends[first])
        if turn[band].sum() < np.pi:
            break
        found.append(float(np.average(r[band], weights=turn[band])))
        r, turn = np.delete(r, band), np.delete(turn, band)
    if len(found) != 2:
        raise ValueError(f"{sign.name}: the black ring's two edges are not round about the ring's "
                         f"centre: {len(found)} such circles, not 2")
    inner, outer = sorted(found)
    return inner, outer


def sign_errors(sign: Drawing) -> list[str]:
    """What the sign lost of what it must keep, empty when nothing. Each starts with its name."""
    if errs := sign.check():
        return errs
    try:
        rings(sign)
    except ValueError as e:
        return [str(e)]
    return []
