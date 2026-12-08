"""Printability without a printer: find the overhangs of a piece printed flat.

Every face that looks down (outward normal below horizontal) and reaches above
the first layer is classified:

  bridge     -- horizontal face held by walls on opposite sides; span = wall to wall
  cantilever -- horizontal face held on one side only; span = reach from the wall
  pin        -- convex horizontal cylinder wholly above the bed (a hinge pin);
                span = its length
  hole       -- concave horizontal cylinder (roof of a horizontal hole); span = radius
  slope      -- face sloping down (flat, or a cylinder rising from the bed);
                span = steepest angle from vertical in degrees
  other      -- anything else looking down (spline, sphere, ...): always suspect

A face is held at a point of its outline where the neighbouring face goes on
downward from there, i.e. a wall the printer has already built under it.
"""
import math
from dataclasses import dataclass

import numpy as np
from build123d import GeomType, Vector

FLAT_NZ = 0.999   # |normal.Z| above this = horizontal face
STEP = 0.25       # mm, sampling resolution for spans


@dataclass
class Overhang:
    kind: str
    z: float          # mm, lowest point of the face
    span: float       # mm (degrees for slope)
    face: object

    def __str__(self):
        unit = "deg" if self.kind == "slope" else "mm"
        return f"{self.kind} at z={self.z:.2f}: {self.span:.2f} {unit}"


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


def overhangs(piece, layer=0.2):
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
