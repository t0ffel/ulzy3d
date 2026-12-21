"""Raised relief: ornament laid out flat, then wrapped onto a surface as a closed mesh.

The bridge from the `pattern` package (strokes, symmetry groups, surface charts; no CAD) to
manifold3d. One period of the relief is a slab, a Manifold in flat (u, v, t) coordinates: u and
v in the surface's chart, t off the surface. `wrap_relief` repeats it and maps it to 3D with a
raise function: `normal_raise(surface)`, straight up off any pattern surface with t in mm, or
one of the caller's own.

For what lies flat, `ridge` makes an outline solid: faces rise from its edge and meet in a ridge.
"""
from collections.abc import Callable

import numpy as np
from manifold3d import CrossSection, Error, JoinType, Manifold, Mesh, OpType
from scipy.spatial import Voronoi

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


def along(section: CrossSection, step: float = 0.2) -> np.ndarray:
    """Points about `step` apart, evenly along the one outline of a section, counterclockwise."""
    if section.num_contour() != 1:
        raise ValueError(f"takes one outline without holes, not {section.num_contour()} contours")
    p, = section.to_polygons()
    p = np.vstack([p, p[:1]])
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    at = np.linspace(0, s[-1], int(s[-1] / step), endpoint=False)
    return np.c_[np.interp(at, s, p[:, 0]), np.interp(at, s, p[:, 1])]


def to_edge(p: np.ndarray, edge: np.ndarray) -> np.ndarray:
    """Distance of each point p from the closed line through edge."""
    d = np.roll(edge, -1, 0) - edge
    w = p[:, None] - edge
    t = np.clip((w * d).sum(2) / (d * d).sum(1), 0, 1)
    return np.linalg.norm(w - t[..., None] * d, axis=2).min(1)


def within(p: np.ndarray, edge: np.ndarray) -> np.ndarray:
    """Which of the points p lie inside the closed line through edge."""
    x, y = p[:, :1], p[:, 1:]
    after = np.roll(edge, -1, 0)
    passes = (edge[:, 1] > y) != (after[:, 1] > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        cross = edge[:, 0] + (y - edge[:, 1]) * (after - edge)[:, 0] / (after - edge)[:, 1]
    return (passes & (x < cross)).sum(1) % 2 == 1


def ridge(outline: np.ndarray, edge: float, slope: float) -> Manifold:
    """What `outline` (as from `along`) encloses, its faces rising from `edge` high at the outline,
    by `slope`, until they meet. Flat below, on z = 0.

    They meet where two parts of the outline are equally near: on the Voronoi diagram of points
    along it. Each point's cell, cut into triangles from that point, is its piece of the face."""
    n, vor = len(outline), Voronoi(outline)
    v, inside = vor.vertices, within(vor.vertices, outline)
    tris = []
    for (p, q), (a, b) in zip(vor.ridge_points, vor.ridge_vertices):
        if (p - q) % n in (1, n - 1):       # neighbours: the line between them comes in from outside
            p, q = (p, q) if (q - p) % n == 1 else (q, p)
            tris.append((p, q, n + (a if a >= 0 and inside[a] else b)))
        elif a >= 0 and b >= 0 and inside[a] and inside[b]:
            (px, py), (ax, ay) = outline[q] - outline[p], v[b] - v[a]
            a, b = (a, b) if px * ay - py * ax > 0 else (b, a)
            tris += [(p, n + a, n + b), (q, n + b, n + a)]
    plan = np.vstack([outline, v])
    used, tris = np.unique(np.array(tris), return_inverse=True)
    tris, plan = tris.reshape(-1, 3), plan[used]    # the outline's points are all used, so still first
    m, i = len(plan), np.arange(n)
    j = (i + 1) % n
    top = np.c_[plan, edge + slope * to_edge(plan, outline)]
    faces = np.vstack([tris, tris[:, ::-1] + m, np.c_[i, i + m, j + m], np.c_[i, j + m, j]])
    solid = Manifold(Mesh(np.vstack([top, np.c_[plan, np.zeros(m)]]).astype(np.float32),
                          faces.astype(np.uint32)))
    if solid.status() != Error.NoError:
        raise ValueError(f"the ridge's faces do not close: {solid.status()}")
    return solid


def hang_hole(at, r, bevel, outline: np.ndarray, edge, slope, height) -> Manifold:
    """What to cut from a `ridge` to hang it by, `height` tall at least. Its front bevel follows
    the faces, as deep on the ridge as beside it."""
    over = 0.2

    def on_faces(q):
        return np.c_[q[:, :2], q[:, 2] + edge + slope * to_edge(q[:, :2], outline)]
    front = Manifold.cylinder(bevel + over, r, r + bevel + over, 48).translate((*at, -bevel))
    back = Manifold.cylinder(bevel + 1, r + bevel + 1, r, 48).translate((*at, -1))
    return (Manifold.cylinder(height + 1, r, r, 48).translate((*at, -1)) + back
            + front.refine_to_length(0.2).warp_batch(on_faces))


def rounded(section: CrossSection, r: float, tidy: float = 0.005) -> CrossSection:
    """Sharp points rounded for the fingers: `r` mm off and back on. `tidy`: mm the outline may
    move to lose points the arcs left on straight edges; 0 keeps all."""
    core = section.offset(-r, JoinType.Round, 2, 48)
    back = core.offset(r, JoinType.Round, 2, 48)
    return back.simplify(tidy) if tidy else back
