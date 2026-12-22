"""Printability without a printer: what of a piece would need supports.

check_piece(piece) is the whole check, for any figure: the problems of each
part as it stands on the bed, against PrintLimits. It puts together three finders:

  overhangs(part)       -- for pieces that have an overhangs() method: every face told apart
  mesh_overhangs(part)  -- for all other pieces: the worst slope and widest shelf
  floating(part)        -- for every piece: layer islands that start in mid-air

All three work on meshes. overhangs() finds the faces again in the triangles (planes, and
cylinders fitted to neighbouring facets); every face that looks down (outward normal below
horizontal) and reaches above the first layer is classified:

  bridge     -- horizontal face held by walls on opposite sides; span = wall to wall
  cantilever -- horizontal face held on one side only; span = reach from the wall
  pin        -- convex horizontal cylinder wholly above the bed (a hinge pin);
                span = its length
  hole       -- concave horizontal cylinder (roof of a horizontal hole); span = radius
  slope      -- face sloping down (flat, or a cylinder rising from the bed);
                span = steepest angle from vertical in degrees

Anything else round, a sphere say, comes out as many slopes, one per facet direction.

mesh_overhangs() is blunter: the worst slope, and the widest shelf, a flat underside taken
as a cantilever reaching from the layer below, to STEP (a bridge it cannot tell from one).
In a part's layers floating() finds

  floating   -- island with nothing of the layer below under it: always a problem;
                span = its area in mm^2

A flat face is held at a point of its outline where the layer below reaches, i.e. a wall
the printer has already built under it.
"""
import math
from dataclasses import dataclass

import numpy as np
from manifold3d import JoinType

from . import plate
from .limits import DEFAULT_LIMITS, PrintLimits

FLAT_NZ = 0.999   # |normal.Z| above this = horizontal face
STEP = 0.25       # mm, sampling resolution for spans
STRAIGHT = -0.95  # cosine below which two directions make one line, to 18 deg
SLOPE_TOL = 0.01  # deg, rounding allowed on a slope right at the limit
SLIVER = 1e-3     # mm^2, smaller triangles (boolean slivers) have meaningless normals
SPECK = 0.05      # mm^2, smaller islands (less than a dab of the nozzle) are not printed at all
HELD = 0.02       # fraction of an island on the layer below; with less it floats


@dataclass
class Overhang:
    kind: str
    z: float          # mm, lowest point of the face
    span: float       # mm (degrees for slope, mm^2 for floating)
    xy: tuple[float, float] | None = None  # mm, where, if found on a mesh

    def __str__(self):
        unit = {"slope": "deg", "floating": "mm^2"}.get(self.kind, "mm")
        at = "" if self.xy is None else f"x={self.xy[0]:.1f} y={self.xy[1]:.1f} "
        return f"{self.kind} at {at}z={self.z:.2f}: {self.span:.2f} {unit}"


# ------------------------------------------------------------------ faces of a mesh

def _normals(tri):
    """(unit normals, twice the areas) of triangles (m, 3 corners, xyz)."""
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    size = np.linalg.norm(n, axis=1)
    return n / np.maximum(size, 1e-12)[:, None], size


def _edge_pairs(t):
    """(triangle, triangle, a, b) for every edge a-b two triangles share."""
    a = np.concatenate([t[:, 0], t[:, 1], t[:, 2]]).astype(np.int64)
    b = np.concatenate([t[:, 1], t[:, 2], t[:, 0]]).astype(np.int64)
    owner = np.tile(np.arange(len(t)), 3)
    key = np.minimum(a, b) * (int(t.max()) + 1) + np.maximum(a, b)
    o = np.argsort(key, kind="stable")
    key, a, b, owner = key[o], a[o], b[o], owner[o]
    same = np.flatnonzero(key[1:] == key[:-1])
    return owner[same], owner[same + 1], a[same], b[same]


@dataclass(frozen=True)
class _Cylinder:
    point: np.ndarray       # a point of the axis
    axis: np.ndarray        # unit direction
    r: float
    convex: bool


def _cylinders(v, t, normal, seen):
    """The round faces of a mesh among triangles `seen`, as (cylinder, its triangles). Each
    found from two neighbouring facets of a cylinder: they share a line along its axis and
    the third corner of either lies on the same circle."""
    t1, t2, a, b = _edge_pairs(t)
    ok = seen[t1] & seen[t2]
    t1, t2, a, b = t1[ok], t2[ok], a[ok], b[ok]
    e = v[b] - v[a]
    e /= np.maximum(np.linalg.norm(e, axis=1), 1e-12)[:, None]
    n1, n2 = normal[t1], normal[t2]
    cos = np.einsum("ij,ij->i", n1, n2)
    along = (np.abs(np.einsum("ij,ij->i", n1, e)) < 1e-3) & (np.abs(np.einsum("ij,ij->i", n2, e)) < 1e-3)
    ok = along & (cos > math.cos(math.radians(30))) & (cos < math.cos(math.radians(0.5)))
    t1, a, e, n1, n2 = t1[ok], a[ok], e[ok], n1[ok], n2[ok]
    found = {}
    for k in range(len(t1)):
        third = [i for i in t[t1[k]] if i != a[k] and not np.allclose(
            np.cross(v[i] - v[a[k]], e[k]), 0, atol=1e-6)]
        if not third:
            continue
        p, q = v[a[k]], v[third[0]]
        m = n1[k] + n2[k]
        m -= e[k] * (m @ e[k])
        m /= np.linalg.norm(m)
        d = (p - q) - e[k] * ((p - q) @ e[k])           # in the plane across the axis
        if abs(m @ d) < 1e-9:
            continue
        s = (d @ d) / (2 * (m @ d))                     # centre p - s m is as far from q as p
        if abs(s) < 0.05:
            continue
        axis = e[k] if (e[k][np.argmax(np.abs(e[k]))] > 0) else -e[k]
        centre = p - s * m
        foot = centre - axis * (centre @ axis)          # the axis' point nearest the origin
        key = (*np.round(axis, 3), *np.round(foot, 2), round(abs(s), 2), s > 0)
        found.setdefault(key, _Cylinder(foot, axis, abs(s), s > 0))
    out, done = [], set()
    for c in found.values():
        for tol in (0.02, 2e-3):                        # loosely round the seed, then on the fit
            mine = _on(v[t], normal, c, tol) & seen
            if mine.sum() < 3:
                break
            c = _fit(v[t][mine].reshape(-1, 3), c)
        else:
            key = (*np.round(c.axis, 3), *np.round(c.point, 2), round(c.r, 2), c.convex)
            mine = np.flatnonzero(mine)
            if key not in done and len(np.unique(np.round(normal[mine], 3), axis=0)) >= 3:
                done.add(key)                           # round, not two facets
                out.append((c, mine))
    return out


def _on(tri, normal, c, tol):
    """Triangles (m, 3 corners, xyz) lying on cylinder c, to tol, and facing as it does."""
    rel = tri - c.point
    radial = rel - (rel @ c.axis)[..., None] * c.axis
    dist = np.linalg.norm(radial, axis=2)
    out = radial.mean(1) / np.maximum(np.linalg.norm(radial.mean(1), axis=1), 1e-12)[:, None]
    facing = np.einsum("ij,ij->i", normal, out) * (1 if c.convex else -1)
    return (np.abs(dist - c.r) < tol).all(1) & (np.abs(normal @ c.axis) < 1e-3) & (facing > 0.9)


def _fit(pts, c):
    """Cylinder c moved to the circle that fits points `pts` best (least squares), its axis kept."""
    u = np.cross(c.axis, [1.0, 0, 0] if abs(c.axis[0]) < 0.9 else [0, 1.0, 0])
    u /= np.linalg.norm(u)
    w = np.cross(c.axis, u)
    rel = pts - c.point
    x, y = rel @ u, rel @ w
    a = np.column_stack([2 * x, 2 * y, np.ones_like(x)])
    (cx, cy, k), *_ = np.linalg.lstsq(a, x * x + y * y, rcond=None)
    return _Cylinder(c.point + cx * u + cy * w, c.axis, float(np.sqrt(k + cx * cx + cy * cy)),
                     c.convex)


def _inside(polys, pts):
    """For points (k, 2): inside the polygons (even-odd)."""
    x, y = pts[:, 0][:, None], pts[:, 1][:, None]
    odd = np.zeros(len(pts), bool)
    for p in polys:
        (ax, ay), (bx, by) = p.T, np.roll(p, -1, axis=0).T
        cross = (ay > y) != (by > y)
        xs = ax + (y - ay) * (bx - ax) / np.where(by == ay, 1e-12, by - ay)
        odd ^= ((x < xs) & cross).sum(1) % 2 == 1
    return odd


def _outline_points(polys):
    """Points every STEP/2 along each polygon, in order: one array per polygon."""
    out = []
    for p in polys:
        pts = []
        for a, b in zip(p, np.roll(p, -1, axis=0)):
            n = max(1, int(np.linalg.norm(b - a) / (STEP / 2)))
            pts += [a + (b - a) * f for f in np.arange(n) / n]
        out.append(np.array(pts))
    return out


def _flat_span(region, below):
    """Classify a flat underside, `region` of a layer over the layer `below` (CrossSections):
    ('bridge', wall-to-wall span) or ('cantilever', reach from the wall). Worst point =
    farthest from any wall. A wall is a run of the region's outline that `below` holds."""
    holds = below.offset(0.05, JoinType.Miter).to_polygons()
    walls = []
    for pts in _outline_points(region.to_polygons()):
        held = _inside(holds, pts)
        if held.all():
            walls.append(pts)
            continue
        if not held.any():
            continue
        start = np.argmin(held)                          # a free point: runs do not wrap there
        pts, held = np.roll(pts, -start, axis=0), np.roll(held, -start)
        edges = np.flatnonzero(np.diff(held.astype(int)))
        for i, j in zip(edges[::2] + 1, edges[1::2] + 1):
            walls.append(pts[i:j])
        if len(edges) % 2:
            walls.append(pts[edges[-1] + 1:])
    if not walls:
        return "cantilever", math.inf                    # floating: nothing below holds it
    x0, y0, x1, y1 = np.ravel(region.bounds())
    grid = np.array([(x, y) for x in np.arange(x0 + STEP / 2, x1, STEP)
                     for y in np.arange(y0 + STEP / 2, y1, STEP)]).reshape(-1, 2)
    pts = np.vstack([grid[_inside(region.to_polygons(), grid)]]
                    + _outline_points(region.to_polygons()))   # outline: tips, corners
    nearest = []                                         # per wall: (distances, nearest points)
    for w in walls:
        d = np.linalg.norm(pts[:, None, :] - w[None, :, :], axis=2)
        i = d.argmin(axis=1)
        nearest.append((d[np.arange(len(pts)), i], w[i]))
    dist = np.min([d for d, _ in nearest], axis=0)
    k = dist.argmax()
    reach, p = dist[k], pts[k]
    # bridge if two walls within 1.5 x reach hold p from roughly opposite sides
    held = [(d[k], (q[k] - p) / max(d[k], 1e-9)) for d, q in nearest if d[k] <= 1.5 * reach + STEP]
    for i, (d1, u1) in enumerate(held):
        for d2, u2 in held[i + 1:]:
            if u1 @ u2 < -0.5:
                return "bridge", float(d1 + d2)
    # Of a wall that curves round p, which point is nearest is chance. So it is a bridge as well if
    # a straight line through p ends on two walls (across a corner that takes 1.41 x reach)
    ends = []
    for w in walls:
        d = np.linalg.norm(w - p, axis=1)
        near = d <= 1.25 * reach
        ends.append((d[near], (w[near] - p) / np.maximum(d[near], 1e-9)[:, None]))
    across = [float((d1[:, None] + d2)[u1 @ u2.T < STRAIGHT].min())
              for i, (d1, u1) in enumerate(ends) for d2, u2 in ends[i + 1:]
              if (u1 @ u2.T < STRAIGHT).any()]
    return ("bridge", min(across)) if across else ("cantilever", float(reach))


def _from_vertical(nz):
    """Overhang angle (deg from vertical) of a surface whose normal has this Z."""
    return math.degrees(math.asin(min(1.0, -nz)))


def overhangs(part, layer=DEFAULT_LIMITS.layer):
    """All downward-looking faces of a mesh part above its first layer (sliced at layer
    centres, so faces below 1.5 x layer never print as overhangs), each told what it is.

    The faces are found again in the triangles: rounds by fitting cylinders to neighbouring
    facets, flat undersides by slicing the part just below and above them, and what is left
    are slopes, one per direction they face."""
    v, t = part
    tri = v[t]
    normal, size = _normals(tri)
    nz = normal[:, 2]
    z2 = 1.5 * layer
    seen = (size > 2 * SLIVER) & (tri[:, :, 2].max(1) > z2 + 1e-6) & (nz < -1e-6)
    found, rest = [], seen.copy()
    for c, mine in _cylinders(v, t, normal, seen):
        rest[mine] = False
        zs = tri[mine][:, :, 2]
        lo = float(zs.min())
        if abs(c.axis[2]) > 1 - 1e-6:
            continue                                     # vertical walls
        if not c.convex:
            found.append(Overhang("hole", lo, c.r))
            continue
        axis_z = c.point[2]                              # horizontal: the axis' height
        if axis_z - c.r > layer + 1e-6:                  # whole underside in the air
            ext = tri[mine].reshape(-1, 3)
            span = np.ptp(ext[:, :2], axis=0).max()
            found.append(Overhang("pin", lo, float(span)))
            continue
        # trimmed by the bed (knuckle): grows up from it, steepest at its lowest point
        # that is sliced above the first layer
        nz_low = (max(lo, z2) - axis_z) / c.r
        if nz_low < 0:
            found.append(Overhang("slope", lo, _from_vertical(nz_low)))
    flat = rest & (nz < -FLAT_NZ)
    if flat.any():
        m = plate.to_manifold(part)
        centres = tri[flat].mean(1)
        for z in np.unique(np.round(centres[:, 2], 4)):
            mine = centres[np.abs(centres[:, 2] - z) < 1e-3][:, :2]
            below, here = m.slice(z - layer / 2), m.slice(z + layer / 2)
            for region in (here - below).decompose():
                if region.area() > SLIVER and _inside(region.to_polygons(), mine).any():
                    what, span = _flat_span(region, below)
                    x0, y0, x1, y1 = np.ravel(region.bounds())
                    found.append(Overhang(what, float(z), span,
                                          xy=(float(x0 + x1) / 2, float(y0 + y1) / 2)))
    sloped = rest & ~flat
    if sloped.any():
        idx = np.flatnonzero(sloped)
        _, group = np.unique(np.round(normal[idx], 3), axis=0, return_inverse=True)
        for g in range(group.max() + 1):
            k = idx[group.reshape(-1) == g]
            found.append(Overhang("slope", float(tri[k][:, :, 2].min()),
                                  _from_vertical(nz[k].min())))
    return found


# ------------------------------------------------------------------ meshes

def mesh_overhangs(part, layer=DEFAULT_LIMITS.layer, above=0.0):
    """The worst downward slope of a mesh above its first layer, and the widest shelf: flat
    undersides, as a cantilever reaching out from the layer below. At most one of each.
    Faces that reach no higher than `above` are left out: supports hold them."""
    v, t = part
    tri = v[t]                                                       # (m, 3 corners, xyz)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    size = np.linalg.norm(n, axis=1)                                 # twice the area
    nz = n[:, 2] / np.maximum(size, 1e-12)
    top = tri[:, :, 2].max(1)
    seen = (size > 2 * SLIVER) & (top > 1.5 * layer + 1e-6) & (top > above + 1e-6) & (nz < -1e-6)
    flat = seen & (nz < -FLAT_NZ)
    found = []
    if (seen & ~flat).any():
        sloped = np.flatnonzero(seen & ~flat)
        k = sloped[nz[sloped].argmin()]
        x, y, _ = tri[k].mean(0)
        found.append(Overhang("slope", float(tri[k, :, 2].min()), _from_vertical(nz[k]),
                              xy=(float(x), float(y))))
    if flat.any():
        m = plate.to_manifold(part)
        shelves = [_shelf(m, z, layer) for z in np.unique(np.round(tri[flat, 0, 2], 4))]
        found.append(max(shelves, key=lambda o: o.span))
    return found


def _shelf(m, z, layer):
    """The flat underside of mesh m at height z: a cantilever, its reach from the layer below."""
    below, here = m.slice(z - layer / 2), m.slice(z + layer / 2)
    out = here - below
    x0, y0, x1, y1 = np.ravel(out.bounds()) if out.area() > SLIVER else (0.0,) * 4
    at = (float(x0 + x1) / 2, float(y0 + y1) / 2)
    for reach in np.arange(STEP, 20.0 + STEP / 2, STEP):
        if (out - below.offset(reach, JoinType.Round)).area() < SLIVER:
            return Overhang("cantilever", float(z), float(reach), xy=at)
    return Overhang("cantilever", float(z), math.inf, xy=at)


def floating(part, layer=DEFAULT_LIMITS.layer, above=0.0):
    """Every island of a mesh's layers that starts in mid-air. The bed is at z = 0. Islands
    starting no higher than `above` are left out: supports hold them."""
    m = plate.to_manifold(part)
    out, below = [], None
    for z in np.arange(layer / 2, m.bounding_box()[5], layer):
        here = m.slice(z)
        if below is not None and z > above:
            for i in here.decompose():
                if i.area() > SPECK and (i ^ below).area() < HELD * i.area():
                    x0, y0, x1, y1 = np.ravel(i.bounds())
                    out.append(Overhang("floating", float(z), i.area(),
                                        xy=(float(x0 + x1) / 2, float(y0 + y1) / 2)))
        below = here
    return out


# ------------------------------------------------------------------ verdict

def problems(found, limits: PrintLimits = DEFAULT_LIMITS) -> list[str]:
    """Those of the overhangs found that do not print without supports."""
    allowed = {"bridge": limits.max_bridge, "pin": limits.max_bridge,
               "cantilever": limits.max_cantilever, "hole": limits.max_hole_r,
               "slope": limits.max_slope_deg + SLOPE_TOL}
    return [str(o) for o in found
            if not o.span <= allowed.get(o.kind, -1)]  # 'floating' always fails


def check_piece(piece, limits: PrintLimits = DEFAULT_LIMITS) -> dict[str, list[str]]:
    """Problems by part name of any product (piece.Piece). Empty: prints without supports, or,
    for a piece with `supported_below`, without them above that height."""
    parts = piece.parts()
    above = getattr(piece, "supported_below", 0.0)
    if hasattr(piece, "overhangs"):
        found = [[o for o in os if o.z >= above] for os in piece.overhangs(limits.layer)]
    else:
        found = [mesh_overhangs(p, limits.layer, above) for p in parts]
    bad = {name: problems(o + floating(p, limits.layer, above), limits)
           for name, p, o in zip(piece.part_names(), parts, found, strict=True)}
    return {name: b for name, b in bad.items() if b}
