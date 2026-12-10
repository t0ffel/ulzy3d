"""Print-in-place twist fidgets: a silhouette revolved and cut into interlocking spiral wedges
by a `ScrewSlideJoint`.

`TwistFidget` is the product. The functions here are what it and its ornaments are built from:
outlines, the body with bevelled wedge edges, reliefs kept clear of the seams. All that depend
on the seams take the joint as an argument; none knows a particular fidget.

Outlines are arrays of (r, z) points, from the rim of the flat base at z = 0 up to the top.
"""
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from manifold3d import CrossSection, Manifold, Mesh64, OpType

from . import plate
from .joints import ScrewSlideJoint
from .viewer import to_face


# ------------------------------------------------------------------ outlines

def spline(pts, per_seg: int = 64, alpha: float = 0.5) -> np.ndarray:
    """Centripetal Catmull-Rom through pts (ends duplicated by reflection)."""
    pts = np.array(pts, dtype=float)
    P = np.vstack([2 * pts[0] - pts[1], pts, 2 * pts[-1] - pts[-2]])
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        t0 = 0.0
        t1 = t0 + np.linalg.norm(p1 - p0) ** alpha
        t2 = t1 + np.linalg.norm(p2 - p1) ** alpha
        t3 = t2 + np.linalg.norm(p3 - p2) ** alpha
        t = np.linspace(t1, t2, per_seg, endpoint=False)[:, None]
        a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
        a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
        a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
        b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
        b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
        out.append((t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2)
    out.append(pts[-1][None, :])
    return np.vstack(out)


def resample(curve: np.ndarray, n: int) -> np.ndarray:
    """The polyline as n points evenly spread by arc length, both ends kept exactly."""
    u = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))])
    s = np.linspace(0.0, u[-1], n)
    pts = np.column_stack([np.interp(s, u, curve[:, 0]), np.interp(s, u, curve[:, 1])])
    pts[0], pts[-1] = curve[0], curve[-1]
    return pts


def resample_pieces(pieces: Sequence[np.ndarray], n: int) -> np.ndarray:
    """Polylines that each start where the last one ends, as one of ~n points spread by arc
    length; every corner between pieces is kept exactly."""
    lengths = [np.linalg.norm(np.diff(c, axis=0), axis=1).sum() for c in pieces]
    out = [resample(c, max(8, int(n * L / sum(lengths)))) for c, L in zip(pieces, lengths)]
    return np.vstack(out[:1] + [p[1:] for p in out[1:]])


# ------------------------------------------------------------------ bevelled wedge edges

@dataclass(frozen=True)
class Bevel:
    """Bevels along the wedges' outer edges. They only take material off the outside: the
    seams and dovetails slide as before."""
    size: float = 0.5           # mm, width (off the seam face) and depth (off the surface)
    tilt: float = 43.5          # deg from vertical: where an edge faces down, the bevel gets
                                #   shallower rather than overhang more than this
    radii: tuple[float, float] = (3.0, 6.0)  # mm, between which it grows from nothing to full
    # (r, z) of outline points -> the deepest bevel allowed there, mm: spares sharp features
    max_depth: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None


def half_gap(r: np.ndarray, joint: ScrewSlideJoint) -> np.ndarray:
    """Horizontal distance from a seam's middle to the wedge's edge at radius r."""
    return joint.gap / 2 * joint.tilt(np.maximum(r, joint.seam_r0))


def _outline_normals(p: np.ndarray) -> np.ndarray:
    """Outward (r, z) normals at the outline's points, mitred at corners: moving every point
    by d * normal moves each side by d. The miter is capped (at knife edges)."""
    t = np.diff(p, axis=0)
    n = np.column_stack([t[:, 1], -t[:, 0]]) / np.linalg.norm(t, axis=1, keepdims=True)
    a, b = np.vstack([n[:1], n]), np.vstack([n, n[-1:]])
    m = (a + b) / np.maximum(1 + np.sum(a * b, axis=1, keepdims=True), 0.5)
    m[0] = (1 / n[0, 0], 0.0)                     # the base stays on the bed
    if p[-1, 0] > 0:
        m[-1] = (1 / n[-1, 0], 0.0)               # and a flat top stays flat
    return m


def bevel_depths(p: np.ndarray, joint: ScrewSlideJoint, bevel: Bevel) -> np.ndarray:
    """Bevel depth at each outline point, columns for the wedge edges on the (-, +) side of a
    seam. An edge facing down gets the deepest bevel that overhangs at most bevel.tilt."""
    r, z = p.T
    d = np.diff(p, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    sides = np.vstack([d[:1], d]), np.vstack([d, d[-1:]])   # the outline before / after a point
    ratio = np.linspace(0.0, 1.0, 41)[:, None]    # depth / width
    r0, r1 = bevel.radii
    size = bevel.size * np.clip((r - r0) / (r1 - r0), 0, 1)
    if bevel.max_depth is not None:
        size = np.minimum(size, bevel.max_depth(r, z))
    out = []
    for side in (-1, 1):
        # the bevel's plane, in (radial, tangential, z): along the edge, e, and across it from
        # the groove up to the surface, q
        ok = True
        for tr, tz in (q.T for q in sides):
            er, et, ez = tr, r * np.radians(joint.twist_rate) * tz, tz
            qr, qt, qz = ratio * tz, side * joint.tilt(r), -ratio * tr
            n = np.stack(np.broadcast_arrays(et * qz - ez * qt, ez * qr - er * qz,
                                             er * qt - et * qr))
            n = n * np.where(n[0] * tz - n[2] * tr < 0, -1, 1)    # out of the body
            ok = ok & (-n[2] / np.linalg.norm(n, axis=0) <= np.sin(np.radians(bevel.tilt)))
        best = ratio[np.maximum(np.cumprod(ok, axis=0).sum(axis=0) - 1, 0), 0]
        # ease in and out of the shallow stretches: no steps along the edge
        best = np.array([np.min(best + 0.1 * np.hypot(r - a, z - b)) for a, b in p])
        out.append(size * best)
    return np.column_stack(out)


def grooved_body(outline: np.ndarray, joint: ScrewSlideJoint, bevel: Bevel,
                 segments: int = 128) -> Manifold:
    """The outline revolved, with a V-groove along every twisted seam that leaves each wedge's
    outer edges bevelled. Mesh columns twist with the seams, so the bevels' borders are
    mesh edges. The outline ends in a point on the axis or at the rim of a flat top."""
    outline = np.asarray(outline)
    keep = outline[:, 1] > 0.02                   # the base's corner: one point, not a cluster
    keep[0] = True
    outline = outline[keep]
    m = len(outline) - int(outline[-1, 0] <= 0)   # rings; a point is only a fan's apex
    p = outline[:m]
    r = p[:, 0]
    if np.any(r <= 0):
        raise ValueError("outline touches the axis below its top")
    normal, depth = _outline_normals(outline)[:m], bevel_depths(outline, joint, bevel)[:m]
    step = 2 * np.pi / joint.n_wedges
    half, width = half_gap(r, joint), bevel.size * joint.tilt(r)
    # columns, from a seam's middle: one inside the gap (the groove runs on past the wedge's
    # edge, so no mesh face lies along the seam's), then the bevel's border and the plain face
    a_in = np.minimum(half / 2 / r, 0.1 * step)
    a_out = np.minimum((half + width) / r, 0.35 * step)
    inner = np.linspace(0, 1, max(1, segments // joint.n_wedges) + 1)
    angle = np.column_stack([a_in] + [a_out + f * (step - 2 * a_out) for f in inner]
                            + [step - a_in])
    sink = np.zeros_like(angle)
    deeper = 1 + half / 2 / width
    sink[:, 0], sink[:, -1] = depth[:, 1] * deeper, depth[:, 0] * deeper
    angle = np.hstack([angle + k * step for k in range(joint.n_wedges)])
    sink = np.tile(sink, joint.n_wedges)
    rr = r[:, None] - sink * normal[:, :1]
    zz = p[:, 1:] - sink * normal[:, 1:]
    th = angle + np.radians(joint.twist_rate) * zz
    n = angle.shape[1]
    verts = np.vstack([np.stack([rr * np.cos(th), rr * np.sin(th), zz], axis=2).reshape(-1, 3),
                       [[0, 0, 0], [0, 0, outline[-1, 1]]]])
    i, j = (g.ravel() for g in np.meshgrid(np.arange(m - 1) * n, np.arange(n), indexing="ij"))
    a, b = i + j, i + (j + 1) % n
    c, d = np.arange(n), (np.arange(n) + 1) % n
    tris = np.vstack([np.column_stack([a, b, a + n]), np.column_stack([b, b + n, a + n]),
                      np.column_stack([np.full(n, m * n), d, c]),
                      np.column_stack([np.full(n, m * n + 1), c + (m - 1) * n, d + (m - 1) * n])])
    return Manifold(Mesh64(verts, tris.astype(np.uint64)))


# ------------------------------------------------------------------ reliefs

def seam_borders(joint: ScrewSlideJoint, border: float) -> Manifold:
    """The twisted slabs around all seams, outside the dovetails, reaching `border` past the
    wedges' edges on both sides."""
    r = np.linspace(joint.seam_r0, joint.sector_r, 24)
    h = (joint.gap / 2 + border) * joint.tilt(r)
    strip = CrossSection([np.vstack([np.column_stack([r, -h]), np.column_stack([r, h])[::-1]])])
    star = CrossSection.batch_boolean(
        [strip.rotate(k * 360 / joint.n_wedges) for k in range(joint.n_wedges)], OpType.Add)
    return Manifold.extrude(star, joint.height, n_divisions=joint.n_divisions,
                            twist_degrees=joint.height * joint.twist_rate)


def trim_relief(relief: Manifold, joint: ScrewSlideJoint, border: float,
                min_volume: float) -> Manifold:
    """A relief cut back to `border` mm from the wedges' edges, so no seam slices it into
    slivers, without the islands under `min_volume` mm^3 that this leaves: too small to read
    or print."""
    parts = (relief - seam_borders(joint, border)).decompose()
    return Manifold.batch_boolean([p for p in parts if p.volume() >= min_volume], OpType.Add)


# ------------------------------------------------------------------ the product

class TwistFidget:
    """Revolved silhouette sliced into interlocking spiral wedges by a `ScrewSlideJoint`."""

    def __init__(self, name: str, profile_spec, joint: ScrewSlideJoint,
                 revolve_segments: int = 128, bevel: Bevel | None = None,
                 extras=None, finish=None):
        """profile_spec: (r, z) points to run a spline through, or a callable (n) -> outline
        of ~n points. bevel: bevels for the wedges' outer edges, none by default. extras:
        optional callable (joint) -> Manifold unioned into the body (parts the revolve can't
        make). finish: optional callable (wedges, body, joint) -> wedges, run once after the
        wedges are cut."""
        self.name = name
        self.extras = extras
        self.finish = finish
        self.bevel = bevel
        if callable(profile_spec):
            self.PROFILE = None
            self._profile_fn = profile_spec
        else:
            self.PROFILE = list(profile_spec)
            self._profile_fn = None
        self.joint = joint
        self.revolve_segments = revolve_segments

    @property
    def HEIGHT(self) -> float:
        return self.joint.height

    def profile(self, n: int = 200) -> np.ndarray:
        """(r, z) outline resampled to ~n points by arc length."""
        if self._profile_fn is not None:
            return self._profile_fn(n)
        pts = resample(spline(self.PROFILE), n)
        pts[:, 0] = np.maximum(pts[:, 0], 0.0)
        return pts

    @cached_property
    def _body(self) -> Manifold:
        outline = self.profile()
        if self.bevel is not None:
            b = grooved_body(outline, self.joint, self.bevel, self.revolve_segments)
        else:
            poly = np.vstack([[0.0, 0.0], outline, [0.0, self.HEIGHT]])
            b = Manifold.revolve(CrossSection([poly]), self.revolve_segments)
        return b + self.extras(self.joint) if self.extras is not None else b

    def body(self) -> Manifold:
        """The profile revolved about z (solid, includes the axis), bevelled, plus extras."""
        return self._body

    def wedge_section(self, k: int) -> CrossSection:
        return self.joint.wedge_section(k)

    def screw(self, m: Manifold, dz: float) -> Manifold:
        return self.joint.screw(m, dz)

    @cached_property
    def _wedges(self) -> tuple[Manifold, ...]:
        w = self.joint.build_wedges(self._body)
        return tuple(self.finish(w, self._body, self.joint) if self.finish is not None else w)

    def wedges(self) -> list[Manifold]:
        """The interlocking wedges: each section twisted up the full height, clipped by body()."""
        return list(self._wedges)

    def joints(self):
        """Bound ScrewSlideJoint carrying built-in 2D/3D verification contracts."""
        return [
            self.joint.bind(
                name=f"{self.name}/spiral_dovetails",
                resolve=lambda: ((self._wedges,), {}),
            )
        ]

    def part_names(self) -> list[str]:
        return [f"wedge{k}" for k in range(self.joint.n_wedges)]

    def parts(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """wedges() as closed meshes, for the plate and STL."""
        return [plate.from_manifold(w) for w in self._wedges]

    def view(self):
        """wedges() as viewer shapes, in alternating colours."""
        return [(to_face(w), ("goldenrod", "darkgoldenrod")[k % 2])
                for k, w in enumerate(self._wedges)]

    def summary(self) -> str:
        return (f"{self.name}: {self.joint.n_wedges} sliding wedges, "
                f"body {2 * self.profile()[:, 0].max():.1f} mm across, {self.HEIGHT:.1f} mm tall, "
                f"twist {self.joint.twist_rate:g} deg/mm")
