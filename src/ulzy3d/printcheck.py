"""Printability without a printer: what of a piece would need supports.

check_piece(piece) is the whole check, for any figure: the problems of each
part as it stands on the bed, against PrintLimits. It puts together three finders:

  overhangs(shape)      -- B-rep shapes, for pieces that have an overhangs() method
  mesh_overhangs(part)  -- meshes, for all other pieces: the worst slope and widest shelf
  floating(part)        -- meshes, for every piece: layer islands that start in mid-air

In a B-rep shape every face that looks down (outward normal below horizontal) and reaches above
the first layer is classified:

  bridge     -- horizontal face held by walls on opposite sides; span = wall to wall
  cantilever -- horizontal face held on one side only; span = reach from the wall
  pin        -- convex horizontal cylinder wholly above the bed (a hinge pin);
                span = its length
  hole       -- concave horizontal cylinder (roof of a horizontal hole); span = radius
  slope      -- face sloping down (flat, or a cylinder rising from the bed);
                span = steepest angle from vertical in degrees
  other      -- anything else looking down (spline, sphere, ...): always suspect

A mesh has slopes and shelves: a flat underside is a cantilever reaching from the layer
below, to STEP (a bridge it cannot tell from one). In its layers it also has

  floating   -- island with nothing of the layer below under it: always a problem;
                span = its area in mm^2

A B-rep face is held at a point of its outline where the neighbouring face goes on
downward from there, i.e. a wall the printer has already built under it.
"""
import math
from dataclasses import dataclass

import numpy as np
from build123d import GeomType, Vector
from manifold3d import JoinType

from . import plate
from .limits import DEFAULT_LIMITS, PrintLimits

FLAT_NZ = 0.999   # |normal.Z| above this = horizontal face
STEP = 0.25       # mm, sampling resolution for spans
SLOPE_TOL = 0.01  # deg, rounding allowed on a slope right at the limit
SLIVER = 1e-3     # mm^2, smaller triangles (boolean slivers) have meaningless normals
SPECK = 0.05      # mm^2, smaller islands (less than a dab of the nozzle) are not printed at all
HELD = 0.02       # fraction of an island on the layer below; with less it floats


@dataclass
class Overhang:
    kind: str
    z: float          # mm, lowest point of the face
    span: float       # mm (degrees for slope, mm^2 for floating)
    face: object = None                    # the B-rep face, if found on one
    xy: tuple[float, float] | None = None  # mm, where, if found on a mesh

    def __str__(self):
        unit = {"slope": "deg", "floating": "mm^2"}.get(self.kind, "mm")
        at = "" if self.xy is None else f"x={self.xy[0]:.1f} y={self.xy[1]:.1f} "
        return f"{self.kind} at {at}z={self.z:.2f}: {self.span:.2f} {unit}"


def _neighbours(piece, face):
    """(edge, neighbouring face) for every edge of face."""
    others = [g for g in piece.faces() if not g.is_same(face)]
    for e in face.edges():
        for g in others:
            if any(e.is_same(x) for x in g.edges()):
                yield e, g
                break


def _points(edge):
    n = max(2, int(edge.length / (STEP / 2)) + 1)
    return [(p.X, p.Y) for p in edge.positions(np.linspace(0, 1, n))]


def _continues_below(face, p, z, dz=0.05):
    """True if face goes on downward from point (x, y) at height z: a wall (or a
    slope no flatter than 45 deg) that has already been printed under the edge."""
    return face.distance_to(Vector(p[0], p[1], z - dz)) < 0.8 * dz


def _flat_span(piece, face, z):
    """Classify a horizontal downward face: ('bridge', wall-to-wall span) or
    ('cantilever', reach from the wall). Worst point = farthest from any wall."""
    walls = []
    for e, g in _neighbours(piece, face):
        held = [p for p in _points(e) if _continues_below(g, p, z)]
        if held:
            walls.append(held)
    if not walls:
        return "cantilever", math.inf  # floating: nothing below holds it
    bb = face.bounding_box()
    xs = np.arange(bb.min.X + STEP / 2, bb.max.X, STEP)
    ys = np.arange(bb.min.Y + STEP / 2, bb.max.Y, STEP)
    inner = [(x, y) for x in xs for y in ys if face.is_inside(Vector(x, y, z))]
    pts = np.array(inner + [p for e in face.edges() for p in _points(e)])  # outline: tips, corners
    # distance from every sample point to the nearest point of each wall edge
    nearest = []  # per wall: (distance array, nearest wall point array)
    for w in walls:
        w = np.array(w)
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
                return "bridge", d1 + d2
    return "cantilever", reach


def _cylinder(face):
    """(axis, is_convex) of a cylindrical face; axis.position lies on the axis."""
    axis = face.axis_of_rotation
    p = face.position_at(0.5, 0.5)
    n = face.normal_at(p)
    radial = p - axis.position
    radial -= axis.direction * radial.dot(axis.direction)
    return axis, n.dot(radial) > 0


def _from_vertical(nz):
    """Overhang angle (deg from vertical) of a surface whose normal has this Z."""
    return math.degrees(math.asin(min(1.0, -nz)))


def _min_nz(face):
    """Lowest normal.Z over a grid of points on the face."""
    return min(face.normal_at(face.position_at(u, v)).Z
               for u in np.linspace(0.05, 0.95, 7) for v in np.linspace(0.05, 0.95, 7))


def overhangs(piece, layer=DEFAULT_LIMITS.layer):
    """All downward-looking faces of a flat-printed piece above its first layer
    (sliced at layer centres, so faces below 1.5 x layer never print as overhangs)."""
    found = []
    z2 = 1.5 * layer  # slicers cut at layer centres: below z2 everything is first layer
    for f in piece.faces():
        bb = f.bounding_box()
        if bb.max.Z <= z2 + 1e-6:
            continue  # printed as part of the first layer, on the bed
        kind = f.geom_type
        if kind == GeomType.PLANE:
            nz = f.normal_at().Z
            if nz >= -1e-6:
                continue
            if nz < -FLAT_NZ:
                what, span = _flat_span(piece, f, bb.min.Z)
                found.append(Overhang(what, bb.min.Z, span, f))
            else:
                found.append(Overhang("slope", bb.min.Z, _from_vertical(nz), f))
        elif kind == GeomType.CYLINDER:
            axis, convex = _cylinder(f)
            if abs(axis.direction.Z) > 1 - 1e-6:
                continue  # vertical walls
            if convex:
                if axis.position.Z - f.radius > layer + 1e-6:  # whole underside in the air
                    found.append(Overhang("pin", bb.min.Z, max(bb.size.X, bb.size.Y), f))
                    continue
                # trimmed by the bed (knuckle): grows up from it, steepest at its lowest
                # point that is sliced above the first layer
                nz = (max(bb.min.Z, z2) - axis.position.Z) / f.radius
                if nz < 0:
                    found.append(Overhang("slope", bb.min.Z, _from_vertical(nz), f))
            else:
                found.append(Overhang("hole", bb.min.Z, f.radius, f))
        elif _min_nz(f) < -0.1:
            found.append(Overhang("other", bb.min.Z, math.nan, f))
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
            if not o.span <= allowed.get(o.kind, -1)]  # 'other' and 'floating' always fail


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
