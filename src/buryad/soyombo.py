"""Soyombo (flame / sun / moon) print-in-place twist fidget: 12 jointed spiral wedges
clipped by an outer body (revolved moon / sun / main flame plus twisted side flames),
built on `ScrewSlideJoint`."""
import zipfile
from functools import cached_property
from pathlib import Path

import numpy as np
from manifold3d import CrossSection, JoinType, Manifold, OpType

from .joints import ScrewSlideJoint
from .plate import BED_X, BED_Y

# Silhouette, (r, z), bottom to tip, in pieces that meet at sharp corners: the moon's horn
# tip, the hollow (vpadina) where the moon cradles the sun, and the neck under the flame.
SUN_R = 21.0                # mm, sun sphere radius = the moon's widest radius (horn tip)
SUN_C = 19.6                # mm, sun centre height
HOLLOW_LAT = 42.0           # deg below the sun's equator where the hollow meets it (<= 45:
                            #   the sun's underside below this would overhang)
NECK_R = 7.0                # mm, waist between sun and flame, on the sun
MOON_OUT = [(14, 0), (16.4, 3.0), (19.0, 6.2), (20.5, 8.3), (SUN_R, 9.6)]   # dish -> horn
MOON_IN = [(SUN_R, 9.6), (17.6, 6.3)]       # horn tip -> hollow (concave, ends on the sun)
FLAME = [(9.4, 2.7), (10.0, 4.6), (8.9, 8.0), (6.7, 12.0),   # main flame above the neck:
         (4.7, 16.0), (3.0, 20.0), (1.6, 24.0), (0, 28.0)]    # bulb, concave taper, tip

# Side flames: curved tongues ringing the main flame, licking out then up to a needle tip.
# Built in the wedges' untwisted frame (wedge k = plain sector) and then twisted with them,
# so each tongue stays inside one wedge.
SIDE_N = 6                  # tongues, one on every other wedge
SIDE_SPINE = [(5.6, 1.6), (7.6, 5.0), (9.8, 9.0), (12.0, 12.6), (13.4, 16.5)]  # (r, dz) over neck;
#   the tip lands past the dovetails (r > SEAM_R0), in the plain middle of one wedge
SIDE_RAD = [2.0, 2.1, 1.5, 0.8, 0.12]       # mm, radial / vertical half-thickness on the spine
SIDE_TAN = [1.0, 1.4, 1.4, 0.8, 0.12]       # mm, tangential half-width: flat like a flame
                                            #   tongue, and inside one wedge (see test)

# Main flame tip: past the central hole the 12 wedge slivers end in a ring, so the point
# is a spike over the hole carried by wedge 0 alone, grown out of it on a corbel.
TIP_WEDGE = 0
TIP_START = 20.0            # mm above the neck where the corbel leaves wedge 0
TIP_SLOPE = 1.2             # corbel rise per mm across the hole (> 1: steeper than 45 deg)


HEIGHT = SUN_C + float(np.sqrt(SUN_R ** 2 - NECK_R ** 2)) + FLAME[-1][1]  # mm, flame tip
N_WEDGES = 12
TWIST_RATE = 2.2    # deg of twist per mm of height
HOLE_R = 2.0        # mm, central hole
GAP = 0.4           # mm, clearance between wedges
JOINT_R = 10.0      # mm, outer radius of the joint zone

SECTOR_R = 30.0     # mm, sector outer radius (beyond the body, which clips it)
NECK_W, NECK_L = 1.8, 1.8   # mm, tongue neck before shrink (along seam x out of it)
HEAD_W, HEAD_L = 3.6, 1.6   # mm, head width x length before shrink: shoulder, then point
HEAD_S = 0.8        # mm, square shoulder at the head's base: sharp barbs would round off
SEGMENTS = 128      # segments per full circle
MAX_EDGE = 1.0      # mm, longest section edge: long edges sag between twisted slices

JOINT = ScrewSlideJoint(
    height=HEIGHT,
    n_wedges=N_WEDGES,
    twist_rate=TWIST_RATE,
    hole_r=HOLE_R,
    sector_r=SECTOR_R,
    gap=GAP,
    joint_r=JOINT_R,
    neck_w=NECK_W,
    neck_l=NECK_L,
    head_w=HEAD_W,
    head_l=HEAD_L,
    head_s=HEAD_S,
    segments=SEGMENTS,
    max_edge=MAX_EDGE,
)
SEAM_R0 = JOINT.seam_r0

def _catmull_rom(pts: np.ndarray, per_seg: int = 64, alpha: float = 0.5) -> np.ndarray:
    """Centripetal Catmull-Rom through pts (ends duplicated by reflection)."""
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


class TwistFidget:
    """Revolved silhouette sliced into interlocking spiral wedges by a `ScrewSlideJoint`."""

    def __init__(self, name: str, profile_spec, joint: ScrewSlideJoint,
                 revolve_segments: int = 128, extras=None, finish=None):
        """extras: optional callable returning a Manifold unioned into the body (parts the
        revolve can't make). finish: optional callable (wedges, body) -> wedges, run once
        after the wedges are cut."""
        self.name = name
        self.extras = extras
        self.finish = finish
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
        curve = _catmull_rom(np.array(self.PROFILE, dtype=float))
        seg = np.linalg.norm(np.diff(curve, axis=0), axis=1)
        u = np.concatenate([[0.0], np.cumsum(seg)])
        s = np.linspace(0.0, u[-1], n)
        pts = np.column_stack([np.interp(s, u, curve[:, 0]), np.interp(s, u, curve[:, 1])])
        pts[0], pts[-1] = curve[0], curve[-1]
        pts[:, 0] = np.maximum(pts[:, 0], 0.0)
        return pts

    @cached_property
    def _body(self) -> Manifold:
        outline = self.profile()
        poly = np.vstack([[0.0, 0.0], outline, [0.0, self.HEIGHT]])
        b = Manifold.revolve(CrossSection([poly]), self.revolve_segments)
        return b + self.extras() if self.extras is not None else b

    def body(self) -> Manifold:
        """The profile revolved about z (solid, includes the axis), plus extras."""
        return self._body

    def wedge_section(self, k: int) -> CrossSection:
        return self.joint.wedge_section(k)

    def screw(self, m: Manifold, dz: float) -> Manifold:
        return self.joint.screw(m, dz)

    @cached_property
    def _wedges(self) -> tuple[Manifold, ...]:
        w = self.joint.build_wedges(self._body)
        return tuple(self.finish(w, self._body) if self.finish is not None else w)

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


def _sun_z(r: float) -> float:
    """Half-height of the sun sphere at radius r."""
    return float(np.sqrt(SUN_R ** 2 - r ** 2))


HOLLOW = (SUN_R * np.cos(np.radians(HOLLOW_LAT)), SUN_C - SUN_R * np.sin(np.radians(HOLLOW_LAT)))
NECK = (NECK_R, SUN_C + _sun_z(NECK_R))


def _sun_arc(n: int = 128) -> np.ndarray:
    """The sun's sphere from the moon's hollow, over the equator, to the flame's neck."""
    t = np.linspace(-np.radians(HOLLOW_LAT), np.arctan2(NECK[1] - SUN_C, NECK_R), n)
    return np.column_stack([SUN_R * np.cos(t), SUN_C + SUN_R * np.sin(t)])


def _pieces() -> list[np.ndarray]:
    """The silhouette's smooth pieces in order; consecutive pieces share an end point."""
    spline = lambda pts: _catmull_rom(np.array(pts, dtype=float))
    flame = [NECK] + [(r, NECK[1] + z) for r, z in FLAME]
    return [spline(MOON_OUT), spline(MOON_IN + [HOLLOW]), _sun_arc(), spline(flame)]


def soyombo_profile(n: int = 300) -> np.ndarray:
    """(r, z) outline, base to flame tip, ~n points spread by arc length; every corner
    between pieces is kept exactly."""
    pieces = _pieces()
    lengths = [np.linalg.norm(np.diff(c, axis=0), axis=1).sum() for c in pieces]
    out = []
    for c, L in zip(pieces, lengths):
        u = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))])
        t = np.linspace(0.0, u[-1], max(8, int(n * L / sum(lengths))))
        pts = np.column_stack([np.interp(t, u, c[:, 0]), np.interp(t, u, c[:, 1])])
        pts[0], pts[-1] = c[0], c[-1]
        out.append(pts if not out else pts[1:])
    pts = np.vstack(out)
    pts[:, 0] = np.maximum(pts[:, 0], 0.0)
    return pts


def _twist(v: np.ndarray) -> np.ndarray:
    """Rotate points about z by z * TWIST_RATE: the wedges' untwisted frame -> world."""
    t = np.radians(v[:, 2] * TWIST_RATE)
    c, s = np.cos(t), np.sin(t)
    return np.column_stack([c * v[:, 0] - s * v[:, 1], s * v[:, 0] + c * v[:, 1], v[:, 2]])


def _tongue() -> Manifold:
    """One side flame along +x in the untwisted frame: flattened balls along SIDE_SPINE,
    hulled pairwise, so it tapers from a fat root to a needle tip."""
    balls = [Manifold.sphere(1.0, 24).scale((rad, tan, rad)).translate((r, 0, NECK[1] + dz))
             for (r, dz), rad, tan in zip(SIDE_SPINE, SIDE_RAD, SIDE_TAN)]
    return Manifold.batch_boolean([Manifold.batch_hull([a, b]) for a, b in
                                   zip(balls, balls[1:])], OpType.Add)


def side_flames() -> Manifold:
    """SIDE_N tongues centred on every other wedge, twisted with the wedges."""
    step = 360 / N_WEDGES
    t = _tongue()
    parts = [t.rotate((0, 0, (2 * j * N_WEDGES // (2 * SIDE_N) + 0.5) * step))
             for j in range(SIDE_N)]
    return Manifold.batch_boolean(parts, OpType.Add).refine_to_length(0.4).warp_batch(_twist)


def flame_tip(body: Manifold) -> Manifold:
    """The main flame's point for wedge TIP_WEDGE: the body inside the hole (kept GAP clear
    of the other wedges) and inside that wedge's own slice of the hole, above a corbel that
    rises at TIP_SLOPE from the wedge's inner edge across the hole."""
    r_in = HOLE_R + GAP / 2 * float(np.sqrt(1 + (SEAM_R0 * np.radians(TWIST_RATE)) ** 2))
    step = np.radians(360 / N_WEDGES)
    a0, a1 = TIP_WEDGE * step, (TIP_WEDGE + 1) * step
    pie = CrossSection([np.array([[0, 0], [9 * np.cos(a0), 9 * np.sin(a0)],
                                  [9 * np.cos(a1), 9 * np.sin(a1)]])])
    pie = pie.offset(-GAP / 2 * 1.1, JoinType.Miter) ^ CrossSection.circle(r_in + 0.3, 48)
    core = pie + CrossSection.circle(r_in - GAP, 48)
    z0 = NECK[1] + TIP_START
    zb = z0 - 3.0                             # start below z0: the corbel plane is the floor
    region = Manifold.extrude(core, HEIGHT - zb + 1, n_divisions=int(HEIGHT - zb + 1) * 2,
                              twist_degrees=(HEIGHT - zb + 1) * TWIST_RATE)
    region = region.rotate((0, 0, zb * TWIST_RATE)).translate((0, 0, zb))
    mid = (a0 + a1) / 2 + np.radians(z0 * TWIST_RATE)
    u = np.array([np.cos(mid), np.sin(mid)])
    n = np.array([u[0] * TIP_SLOPE, u[1] * TIP_SLOPE, 1.0])
    # keep z - z0 >= TIP_SLOPE * (r_in - x'), x' = p . u: corbel rising away from the wedge
    corbel = region.trim_by_plane(n / np.linalg.norm(n),
                                  (z0 + TIP_SLOPE * r_in) / np.linalg.norm(n))
    return corbel ^ body


def _add_tip(wedges: list[Manifold], body: Manifold) -> list[Manifold]:
    wedges = list(wedges)
    wedges[TIP_WEDGE] = wedges[TIP_WEDGE] + flame_tip(body)
    return wedges


SOYOMBO = TwistFidget("soyombo", soyombo_profile, JOINT, revolve_segments=SEGMENTS,
                      extras=side_flames, finish=_add_tip)
FIDGETS = {"soyombo": SOYOMBO}


def profile(n: int = 200) -> np.ndarray:
    return SOYOMBO.profile(n)


def body() -> Manifold:
    return SOYOMBO.body()


def wedge_section(k: int) -> CrossSection:
    return SOYOMBO.wedge_section(k)


def screw(m: Manifold, dz: float) -> Manifold:
    return SOYOMBO.screw(m, dz)


def wedges() -> list[Manifold]:
    return SOYOMBO.wedges()


def joints():
    return SOYOMBO.joints()


_CONTENT_TYPES = ('<?xml version="1.0" encoding="UTF-8"?>\n'
                  '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                  '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                  '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
                  '</Types>')
_RELS = ('<?xml version="1.0" encoding="UTF-8"?>\n'
         '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
         '<Relationship Target="/3D/3dmodel.model" Id="rel0" '
         'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')


def write_3mf(parts: list[Manifold], path: str | Path, name: str = "soyombo") -> None:
    """One 3MF object holding all parts as disjoint shells, z-min 0, XY-centred on the bed."""
    verts, tris, off = [], [], 0
    for m in parts:
        mesh = m.to_mesh()
        verts.append(np.asarray(mesh.vert_properties[:, :3], float))
        tris.append(np.asarray(mesh.tri_verts, np.int64) + off)
        off += len(verts[-1])
    v, t = np.vstack(verts), np.vstack(tris)
    lo, hi = v.min(0), v.max(0)
    v = v - [(lo[0] + hi[0]) / 2 - BED_X / 2, (lo[1] + hi[1]) / 2 - BED_Y / 2, lo[2]]
    vx = "\n".join(f'<vertex x="{x:.4f}" y="{y:.4f}" z="{z:.4f}"/>' for x, y, z in v)
    tx = "\n".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in t)
    model = ('<?xml version="1.0" encoding="UTF-8"?>\n'
             '<model unit="millimeter" xml:lang="en-US" '
             'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">'
             f'<metadata name="Title">{name}</metadata><resources>'
             f'<object id="1" name="{name}" type="model"><mesh><vertices>\n{vx}\n</vertices>'
             f'<triangles>\n{tx}\n</triangles></mesh></object></resources>'
             '<build><item objectid="1"/></build></model>')
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", _CONTENT_TYPES)
        z.writestr("_rels/.rels", _RELS)
        z.writestr("3D/3dmodel.model", model)


def to_face(m: Manifold):
    """m as a build123d Face backed only by its triangle mesh (no surface), like an
    imported STL: cheap to build, and enough for the OCP CAD Viewer."""
    from build123d import Face
    from OCP.BRep import BRep_Builder
    from OCP.gp import gp_Pnt
    from OCP.Poly import Poly_Triangle, Poly_Triangulation
    from OCP.TopoDS import TopoDS_Face

    mesh = m.to_mesh()
    verts, tris = mesh.vert_properties[:, :3], mesh.tri_verts
    tri = Poly_Triangulation(len(verts), len(tris), False)
    for i, (x, y, z) in enumerate(verts.tolist(), 1):
        tri.SetNode(i, gp_Pnt(x, y, z))
    for j, (a, b, c) in enumerate(tris.tolist(), 1):
        tri.SetTriangle(j, Poly_Triangle(a + 1, b + 1, c + 1))
    face = TopoDS_Face()
    BRep_Builder().MakeFace(face, tri)
    return Face(face)
