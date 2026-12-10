"""Raised relief: ornament laid out flat, then wrapped onto a surface as a closed mesh.

The bridge from the `pattern` package (strokes, symmetry groups, surface charts; no CAD) to
manifold3d. One period of the relief is a slab, a Manifold in flat (u, v, t) coordinates: u and
v in the surface's chart, t off the surface. `wrap_relief` repeats it and maps it to 3D with a
raise function: `normal_raise(surface)`, straight up off any pattern surface with t in mm, or
one of the caller's own.
"""
from collections.abc import Callable

import numpy as np
from manifold3d import CrossSection, Manifold, OpType

from .pattern import ConformalSurface, Stroke

# (u, v, t), each of shape (N,) -> points (N, 3)
RaiseFn = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]


def stroke_discs(stroke: Stroke, step: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    """(centres, radii) of discs strung along a (tapered) stroke's centreline at most `step`
    apart: the stroke is the union of the hulls of consecutive ones."""
    p = stroke.path.sample(max_step=step)
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    return p, stroke.half_width(s / s[-1])


def disc_chain(centres: np.ndarray, radii: np.ndarray, segs: int = 24) -> CrossSection:
    """The union of the hulls of consecutive discs, polygons of `segs` sides."""
    discs = [CrossSection.circle(float(r), segs).translate(tuple(q))
             for q, r in zip(centres, radii)]
    return CrossSection.batch_boolean(
        [CrossSection.batch_hull([a, b]) for a, b in zip(discs, discs[1:])], OpType.Add)


def stroke_section(stroke: Stroke, step: float = 0.2, segs: int = 24) -> CrossSection:
    """A (tapered) stroke as a CrossSection, its discs polygons of `segs` sides."""
    return disc_chain(*stroke_discs(stroke, step), segs)


def normal_raise(surface: ConformalSurface) -> RaiseFn:
    """Raise t mm along the surface's normal. The smooth one: a faceted chart's normals jump
    from segment to segment, which would crease the relief's top into steps."""
    def raise_fn(u: np.ndarray, v: np.ndarray, t: np.ndarray) -> np.ndarray:
        return surface.eval(u, v) + t[:, None] * surface.smooth_normal(u, v)

    return raise_fn


def wrap_relief(slab: Manifold, raise_fn: RaiseFn, period: float, reps: int,
                max_edge: float) -> Manifold:
    """`reps` copies of `slab`, `period` apart along u, mapped to 3D by `raise_fn` and united.

    The slab is refined to edges of at most `max_edge` (in flat coordinates) first, so it bends
    with the surface. Each copy is wrapped by itself and only then joined to the others, so a
    relief that runs all the way round never overlaps itself within one mesh. For neighbours
    to fuse, the slab must reach a little past its period; a slab that only abuts the next one
    leaves them touching at best."""
    if reps < 1:
        raise ValueError("reps must be >= 1")
    flat = slab.refine_to_length(max_edge)
    copies = [flat.translate((k * period, 0, 0)).warp_batch(lambda p: raise_fn(*p.T))
              for k in range(reps)]
    if copies[0].volume() <= 0:
        raise ValueError("raise_fn turns the slab inside out: (u, v, t) must map to a "
                         "right-handed frame")
    return Manifold.batch_boolean(copies, OpType.Add)
