"""Soyombo (flame / sun / moon) print-in-place twist fidget: 12 jointed spiral wedges
clipped by an outer body (revolved moon / sun / main flame plus twisted side flames and a
үүлэн хээ cloud frieze on the moon), built on `ScrewSlideJoint`."""
from functools import cached_property

import numpy as np
from manifold3d import CrossSection, JoinType, Manifold, OpType

from .joints import ScrewSlideJoint
from .pattern import RevolvedSurface, Stroke, uulen_khee

# Silhouette, (r, z), bottom to tip, in pieces that meet at sharp corners: the moon's horn
# tip, the moon's floor, a short stem (neck) carrying the sun clear of the moon, and the
# waist under the flame.
SUN_R = 21.0                # mm, sun sphere radius = the moon's widest radius (horn tip)
SUN_C = 24.2                # mm, sun centre height
SUN_CONE = 42.0             # deg from vertical: the sun's underside below the latitude where
                            #   the sphere is this steep becomes a cone down to the stem
STEM_R, STEM_H = 11.0, 3.0  # mm, stem between moon and sun: radius, height
NECK_R = 7.0                # mm, waist between sun and flame, on the sun
MOON_OUT = [(14, 0), (16.6, 3.6), (19.0, 7.4), (20.5, 10.6), (SUN_R, 12.7)]  # dish -> horn
MOON_IN = [(SUN_R, 12.7), (16.0, 5.6)]      # horn tip -> under the sun (~2 mm clear) ->
                                            #   the moon's floor at the stem

# Flame: a core carrying the main point, and the classic Soyombo three tongues (past, present,
# future) around it. Each tongue is the core plus a wisp that peels off it: its outer edge
# swells from the core's belly out to the tip, its inner edge drops straight to a notch on the
# core. Revolved over SIDE_SPAN wedges (so the twist leaves its slopes alone) and roofed to a
# single point over the middle one. All of it stays inside r < JOINT_R - HEAD_W / 2 - GAP,
# where every wedge is a plain sector.
CORE = [(8.7, 2.1), (9.3, 4.0), (9.1, 5.6), (8.6, 7.5), (7.9, 9.5), (6.5, 13.0),
        (4.7, 16.5), (3.0, 21.0), (1.6, 25.0), (0, 29.0)]   # (r, dz) above the waist
SIDE_N = 3                  # tongues, on every 4th wedge (0, 4, 8)
SIDE_SPAN = 3               # wedges each tongue spans: bold, centred on its own wedge
TONGUE = (20.0, 10.4, 11.0, 0.8)  # (tip dz, tip r, notch dz, belly lean); notch on the core
TONGUE_ROOF = 2.0           # mm of drop per mm off the tongue's mid-plane: one point


# Main flame tip: past the central hole the 12 wedge slivers end in a ring, so the point
# is a spike over the hole carried by wedge 0 alone, grown out of it on a corbel.
TIP_WEDGE = 0
TIP_START = 20.0            # mm above the neck where the corbel leaves wedge 0
TIP_SLOPE = 1.2             # corbel rise per mm across the hole (> 1: steeper than 45 deg)

# Moon frieze: үүлэн хээ (cloud band) raised on the moon's outer dish. Laid out in the dish's
# conformal (Mercator) chart, so the curls keep their shape as the dish widens, and raised
# along a direction FRIEZE_DROP below horizontal, outward, rather than along the surface
# normal: the dish overhangs, so walls square to it would face down; walls containing that
# direction are never flatter than 90 - FRIEZE_DROP from vertical, and print unsupported.
FRIEZE_N = 7                # cloud periods around the moon
FRIEZE_R_REF = 18.0         # mm, radius at which the chart is to scale (mid-dish)
FRIEZE_V = 8.0              # band centre in the chart's v, mm (dish base 0 -> horn ~14.9)
FRIEZE_AMP = 0.24           # wave amplitude, fraction of the period (uulen_khee's own shape)
FRIEZE_H = 0.6              # mm, relief height along the raise direction
FRIEZE_DROP = 50.0          # deg below horizontal of the raise direction (> 45)
FRIEZE_SINK = 0.5           # fraction of FRIEZE_H the relief reaches back into the dish


HEIGHT = SUN_C + float(np.sqrt(SUN_R ** 2 - NECK_R ** 2)) + CORE[-1][1]  # mm, flame tip
N_WEDGES = 12
TWIST_RATE = 2.2    # deg of twist per mm of height
HOLE_R = 2.0        # mm, central hole
GAP = 0.4           # mm, clearance between wedges
JOINT_R = 13.5      # mm, dovetails' radius: out past the flame, inside moon and sun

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


_CONE_AT = (SUN_R * np.cos(np.radians(SUN_CONE)), SUN_C - SUN_R * np.sin(np.radians(SUN_CONE)))
STEM_TOP = (STEM_R, _CONE_AT[1] - (_CONE_AT[0] - STEM_R) / np.tan(np.radians(SUN_CONE)))
STEM_BOT = (STEM_R, STEM_TOP[1] - STEM_H)   # the moon's floor
NECK = (NECK_R, SUN_C + _sun_z(NECK_R))


def _sun_arc(n: int = 128) -> np.ndarray:
    """The sun's sphere from the top of its underside cone, over the equator, to the waist."""
    t = np.linspace(-np.radians(SUN_CONE), np.arctan2(NECK[1] - SUN_C, NECK_R), n)
    return np.column_stack([SUN_R * np.cos(t), SUN_C + SUN_R * np.sin(t)])


def _spline(pts) -> np.ndarray:
    return _catmull_rom(np.array(pts, dtype=float))


def _pieces() -> list[np.ndarray]:
    """The silhouette's pieces in order; consecutive pieces share an end point."""
    line = lambda *pts: np.array(pts, dtype=float)
    core = [NECK] + [(r, NECK[1] + z) for r, z in CORE]
    return [_spline(MOON_OUT), _spline(MOON_IN + [STEM_BOT]), line(STEM_BOT, STEM_TOP),
            line(STEM_TOP, _CONE_AT), _sun_arc(), _spline(core)]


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


def _core_r(dz: float) -> float:
    """Core radius dz above the waist."""
    c = _spline([(NECK_R, 0.0)] + CORE)
    i = int(np.argmin(np.abs(c[:, 1] - dz)))
    return float(c[i, 0])


def tongue_outline() -> np.ndarray:
    """A side tongue, (r, z): waist -> belly -> tip -> notch on the core -> core -> main
    tip -> axis. Closed, counter-clockwise."""
    H, rt, zn, lean = TONGUE
    belly = CORE[1]
    mid = (belly[0] + 0.55 * (rt - belly[0]) + lean, belly[1] + 0.55 * (H - belly[1]))
    outer = _spline([(NECK_R, 0.0), CORE[0], belly, mid, (rt, H)])
    core = _spline([(NECK_R, 0.0)] + CORE)
    core = core[core[:, 1] > zn]
    pts = np.vstack([outer, [(_core_r(zn), zn)], core, [[0.0, 0.0]]])
    return pts + [0.0, NECK[1]]


def tongue_wedges() -> list[int]:
    """The wedges each tongue is centred on."""
    return [j * N_WEDGES // SIDE_N for j in range(SIDE_N)]


def _tongue(k: int) -> Manifold:
    """The tongue centred on wedge k, untwisted frame: its outline revolved over SIDE_SPAN
    wedges, the part outside the notch roofed to a ridge on wedge k's mid-plane."""
    step = 360 / N_WEDGES
    span = SIDE_SPAN * step
    m = Manifold.revolve(CrossSection([tongue_outline()]), 4 * SIDE_SPAN, span)
    m = m.rotate((0, 0, -span / 2))                       # mid-plane on +x
    H, _, zn, _ = TONGUE
    top, n = NECK[1] + H, np.array([0.0, TONGUE_ROOF, 1.0])
    box = Manifold.cube((40, 40, 40)).translate((-20, -20, NECK[1]))
    above = (box.trim_by_plane(n / np.linalg.norm(n), top / np.linalg.norm(n)) +
             box.trim_by_plane(n * [1, -1, 1] / np.linalg.norm(n), top / np.linalg.norm(n)))
    r0 = _core_r(zn) - 0.3
    wisp = Manifold.cylinder(40, 30, 30, 96) - Manifold.cylinder(40, r0, r0, 96)
    m = m - (above ^ wisp.translate((0, 0, NECK[1])))
    return m.rotate((0, 0, (k + 0.5) * step))


def side_flames() -> Manifold:
    """The three tongues, twisted with the wedges."""
    t = Manifold.batch_boolean([_tongue(k) for k in tongue_wedges()], OpType.Add)
    return t.refine_to_length(0.5).warp_batch(_twist)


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


def _drop_crumbs(m: Manifold, min_volume: float = 1.0) -> Manifold:
    """m without loose specks: where a seam's gap shaves the tip of a frieze curl, a sliver
    of relief can end up cut off from its wedge."""
    parts = m.decompose()
    keep = [p for p in parts if p.volume() >= min_volume]
    return m if len(keep) == len(parts) else Manifold.batch_boolean(keep, OpType.Add)


def _finish(wedges: list[Manifold], body: Manifold) -> list[Manifold]:
    wedges = [_drop_crumbs(w) for w in wedges]
    wedges[TIP_WEDGE] = wedges[TIP_WEDGE] + flame_tip(body)
    return wedges


def moon_surface() -> RevolvedSurface:
    """The moon's outer dish (base -> horn tip) with its conformal (u, v) chart."""
    return RevolvedSurface(_spline(MOON_OUT), r_ref=FRIEZE_R_REF, closed_solid=False)


def _stroke_section(stroke: Stroke, step: float = 0.2, segs: int = 24) -> CrossSection:
    """A (tapered) stroke as a CrossSection: hulls of discs strung along its centreline."""
    p = stroke.path.sample(max_step=step)
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    hw = np.broadcast_to(stroke._half_width(s / s[-1]), len(p))
    discs = [CrossSection.circle(float(r), segs).translate(tuple(q)) for q, r in zip(p, hw)]
    return CrossSection.batch_boolean(
        [CrossSection.batch_hull([a, b]) for a, b in zip(discs, discs[1:])], OpType.Add)


def frieze_cell() -> CrossSection:
    """One period of the cloud band in the dish's (u, v) chart, u in ~[0, period]."""
    period = moon_surface().u_period / FRIEZE_N
    motif = uulen_khee(period=period, amplitude=FRIEZE_AMP * period)
    cell = CrossSection.batch_boolean([_stroke_section(c) for c in motif.children], OpType.Add)
    # drop near-collinear outline vertices: their sliver triangles tilt once wrapped
    return cell.simplify(0.01).translate((0.0, FRIEZE_V))


def frieze_dir(theta: np.ndarray) -> np.ndarray:
    """Unit raise direction at azimuth theta: outward, FRIEZE_DROP below horizontal."""
    g = np.radians(FRIEZE_DROP)
    return np.column_stack([np.cos(g) * np.cos(theta), np.cos(g) * np.sin(theta),
                            np.full_like(theta, -np.sin(g))])


def moon_frieze() -> Manifold:
    """The үүлэн хээ band: each period's cell extruded in t, then wrapped onto the dish by
    (u, v, t) -> dish(u, v) + t * FRIEZE_H * frieze_dir. Periods are wrapped one at a time
    (none wraps onto itself) and overlap at their seams."""
    surf = moon_surface()
    period = surf.u_period / FRIEZE_N

    def wrap(v: np.ndarray) -> np.ndarray:
        on = surf.eval(v[:, 0], v[:, 1])
        return on + FRIEZE_H * v[:, 2:3] * frieze_dir(v[:, 0] / surf.r_ref)

    slab = Manifold.extrude(frieze_cell(), 1 + FRIEZE_SINK).translate((0, 0, -FRIEZE_SINK))
    slab = slab.refine_to_length(0.4)
    return Manifold.batch_boolean(
        [slab.translate((k * period, 0, 0)).warp_batch(wrap) for k in range(FRIEZE_N)],
        OpType.Add)


def _extras() -> Manifold:
    return side_flames() + moon_frieze()


SOYOMBO = TwistFidget("soyombo", soyombo_profile, JOINT, revolve_segments=SEGMENTS,
                      extras=_extras, finish=_finish)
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
