"""Soyombo (flame / sun / moon) print-in-place twist fidget: 12 jointed spiral wedges
clipped by an outer body (revolved moon / sun / main flame plus twisted side flames, a
meander round the sun and a үүлэн хээ cloud frieze round the moon), built on
`ScrewSlideJoint`."""
from functools import cached_property

import numpy as np
from manifold3d import CrossSection, JoinType, Manifold, OpType

from .grid import rects
from .joints import ScrewSlideJoint
from .ornaments import ORNAMENT1
from .pattern import RevolvedSurface, Stroke, uulen_khee

# Silhouette, (r, z), bottom to tip, in pieces that meet at sharp corners: the moon's horn
# tip, the moon's floor, a short stem carrying the sun clear of the moon, and the waist under
# the flame. Moon, sun and flame get similar weight, as in the emblem.
SUN_R = 17.5                # mm, sun sphere radius
SUN_C = 24.0                # mm, sun centre height
SUN_CONE = 42.0             # deg from vertical: the sun's underside below the latitude where
                            #   the sphere is this steep becomes a cone down to the stem
STEM_R, STEM_H = 9.0, 2.5   # mm, stem between moon and sun: radius, height
NECK_R = 6.0                # mm, waist between sun and flame, on the sun
# Moon: outside a convex arc ~3 mm off the sun's lower half (a circle is <= 45 deg from vertical
# only down to r = R cos 45, hence the wide base), rising to knife-edge horns wider than the sun
# that lean in toward it: from the side, a V-notch between horn and sun shows the crescent.
MOON_R, MOON_C = 23.0, 15.5  # mm, outer arc radius and centre height
MOON_BASE_R = 17.0          # mm, flat base: bed contact
HORN = (22.3, 18.2)         # mm, horn tip (r, z), in from the arc's top at HORN_FROM_Z
HORN_FROM_Z = 17.0
MOON_IN = [HORN, (19.5, 13.5), (15.5, 9.0), (12.0, 6.3)]  # horn tip -> well under the sun ->
                                                           #   the moon's floor at the stem

# Flame: the classic Soyombo three tongues (past, present, future): the main flame, a teardrop
# core carrying the main point, flanked by two side tongues on opposite sides. All of it fans
# out of the waist with no separate bulb. Each side tongue swells out of the waist, sweeps up
# and curls in so its tip leans toward the main point; its inner edge drops to a notch on the
# core. Revolved over SIDE_SPAN wedges (so the twist leaves its slopes alone) under a curved
# (parabolic) roof that peaks over the middle wedge: a soft point, not a sawtooth. All of it
# stays inside r < JOINT_R - HEAD_W / 2 - GAP, where every wedge is a plain sector.
CORE = [(6.5, 3.0), (6.7, 6.0), (6.4, 9.0), (5.7, 12.0), (4.8, 15.0),   # (r, dz) over the waist:
        (3.8, 18.0), (2.7, 20.6), (1.5, 23.0), (0.45, 24.8), (0, 25.8)]  # slim teardrop to a point
SIDE_N = 2                  # side tongues, on opposite wedges: with the main flame, three
SIDE_SPAN = 3               # wedges each tongue spans: bold, centred on its own wedge
TONGUE_OUT = [(7.4, 3.0), (8.6, 6.5), (9.15, 10.0), (9.0, 13.5), (8.2, 16.5),
              (6.8, 19.5)]  # (r, dz) outer edge: swell, sweep up, curl in to the tip
TONGUE_NOTCH = 8.0          # mm above the waist where the inner edge meets the core
TONGUE_ROOF = 0.32          # 1/mm: roof drop = TONGUE_ROOF * (mm off the mid-plane)^2


# Main flame tip: past the central hole the 12 wedge slivers end in a ring, so the point
# is a spike over the hole carried by wedge 0 alone, grown out of it on a corbel.
TIP_WEDGE = 0
TIP_START = 20.0            # mm above the neck where the corbel leaves wedge 0
TIP_SLOPE = 1.2             # corbel rise per mm across the hole (> 1: steeper than 45 deg)

# Sun band: a Buryat meander (ornament #1, the bracelet1 band) wrapped around the sun in
# raised relief, just above its equator: there the sphere faces up, so the relief's top
# and its chamfered lower walls print without supports.
SUN_BAND = ORNAMENT1        # '#' raised; rows top -> bottom
SUN_BAND_N = 6              # periods around the sun (fewer on a smaller sun: strokes >= MIN_XY_WALL)
SUN_BAND_LAT = 4.0          # deg, latitude of the band's lower edge (> 0: above the equator)
SUN_BAND_H = 0.6            # mm, relief height
SUN_BAND_RUN = 1.2          # lower-wall chamfer run / rise (> 1: flatter than 45 deg)

# Moon frieze: үүлэн хээ (cloud band) raised on the moon's convex outside. Laid out in its
# conformal (Mercator) chart, so the curls keep their shape as the moon widens. Raised not
# along the surface normal (the moon's lower half overhangs: walls square to it would face
# down) but outward and then down the wedges' screw, FRIEZE_RUN mm down per mm out: the
# twisted seams map onto themselves under that, so each wedge keeps its relief whole (no lip
# of relief top over a seam), and walls containing it stay steeper than 45 deg.
FRIEZE_N = 7                # cloud periods around the moon
FRIEZE_R_REF = 20.0         # mm, radius at which the chart is to scale (mid-band)
FRIEZE_V = 7.8              # band centre in the chart's v, mm (base 0 -> HORN_FROM_Z ~17.7)
FRIEZE_AMP = 0.24           # wave amplitude, fraction of the period (uulen_khee's own shape)
FRIEZE_H = 0.6              # mm, relief height off the surface
FRIEZE_RUN = 3.0            # mm down the screw per mm out (> 1 / sqrt(1 - (r k)^2) ~ 2.1)
FRIEZE_SINK = 0.5           # fraction of FRIEZE_H the relief reaches back into the moon


HEIGHT = SUN_C + float(np.sqrt(SUN_R ** 2 - NECK_R ** 2)) + CORE[-1][1]  # mm, flame tip
N_WEDGES = 12
TWIST_RATE = 2.2    # deg of twist per mm of height
HOLE_R = 2.0        # mm, central hole
GAP = 0.4           # mm, clearance between wedges
JOINT_R = 11.5      # mm, dovetails' radius: out past the flame, whole through the sun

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


def _moon_arc(n: int = 96) -> np.ndarray:
    """The moon's convex outside, from where it leaves the base up to HORN_FROM_Z."""
    lo = np.arccos(MOON_BASE_R / MOON_R) * -1        # angle at the base radius, below centre
    t = np.linspace(lo, np.arcsin((HORN_FROM_Z - MOON_C) / MOON_R), n)
    return np.column_stack([MOON_R * np.cos(t), MOON_C + MOON_R * np.sin(t)])


def _pieces() -> list[np.ndarray]:
    """The silhouette's pieces in order; consecutive pieces share an end point."""
    line = lambda *pts: np.array(pts, dtype=float)
    arc = _moon_arc()
    core = [NECK] + [(r, NECK[1] + z) for r, z in CORE]
    return [line((MOON_BASE_R, 0.0), tuple(arc[0])), np.vstack([arc, [HORN]]),
            _spline(MOON_IN + [STEM_BOT]), line(STEM_BOT, STEM_TOP),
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
    """A side tongue, (r, z): waist -> S-curved outer edge -> tip -> notch on the core ->
    core -> main tip -> axis. Closed, counter-clockwise."""
    outer = _spline([(NECK_R, 0.0)] + TONGUE_OUT)
    core = _spline([(NECK_R, 0.0)] + CORE)
    core = core[core[:, 1] > TONGUE_NOTCH]
    pts = np.vstack([outer, [(_core_r(TONGUE_NOTCH), TONGUE_NOTCH)], core, [[0.0, 0.0]]])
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
    # curved roof over the part outside the notch: cut away z > top - TONGUE_ROOF * y^2
    top = NECK[1] + TONGUE_OUT[-1][1]
    y = np.linspace(-9, 9, 73)
    roof = CrossSection([np.vstack([np.column_stack([y, top - TONGUE_ROOF * y ** 2]),
                                    [[9, top + 30], [-9, top + 30]]])])
    above = Manifold.extrude(roof, 40).warp_batch(   # (y, z, along) -> (x = along, y, z)
        lambda v: np.column_stack([v[:, 2] - 20, v[:, 0], v[:, 1]]))
    r0 = _core_r(TONGUE_NOTCH) - 0.3
    wisp = Manifold.cylinder(80, 30, 30, 96) - Manifold.cylinder(80, r0, r0, 96)
    m = m - (above ^ wisp.translate((0, 0, NECK[1] - 20)))
    return m.rotate((0, 0, (k + 0.5) * step))


def side_flames() -> Manifold:
    """The three tongues, twisted with the wedges."""
    t = Manifold.batch_boolean([_tongue(k) for k in tongue_wedges()], OpType.Add)
    return t.refine_to_length(0.5).warp_batch(_twist)


def _band_to_sun(v: np.ndarray) -> np.ndarray:
    """Flat band frame -> sun sphere: x along the equator, y up the Mercator meridian
    (both in mm at the equator), z off the surface. Mercator is conformal, so the
    ornament's square cells stay square, shrinking by cos(latitude) toward the pole."""
    theta = v[:, 0] / SUN_R
    lat = 2 * np.arctan(np.exp(v[:, 1] / SUN_R)) - np.pi / 2
    rho = SUN_R + v[:, 2]
    return np.column_stack([rho * np.cos(lat) * np.cos(theta),
                            rho * np.cos(lat) * np.sin(theta),
                            SUN_C + rho * np.sin(lat)])


def _mercator_y(lat_deg: float) -> float:
    return SUN_R * float(np.log(np.tan(np.pi / 4 + np.radians(lat_deg) / 2)))


def sun_band_cell() -> float:
    """Ornament cell size at the equator, mm: SUN_BAND_N periods fill the circumference."""
    return 2 * np.pi * SUN_R / (SUN_BAND_N * len(SUN_BAND[0]))


def sun_band_lats() -> tuple[float, float]:
    """(bottom, top) latitude of the band, deg."""
    y1 = _mercator_y(SUN_BAND_LAT) + len(SUN_BAND) * sun_band_cell()
    return SUN_BAND_LAT, float(np.degrees(2 * np.arctan(np.exp(y1 / SUN_R)) - np.pi / 2))


def sun_band() -> Manifold:
    """SUN_BAND ornament ('#' raised by SUN_BAND_H) wrapped around the sun above its equator.

    Each '#' block is a box in the flat band frame, sunk 0.3 mm into the sphere. Its walls
    along meridians and its upper wall are square to the surface (both face sideways or
    up), but its lower wall faces down off a sphere above the equator, so it is chamfered
    at SUN_BAND_RUN x its rise: printable without supports."""
    c = sun_band_cell()
    rows, cols = len(SUN_BAND), len(SUN_BAND[0])
    y0 = _mercator_y(SUN_BAND_LAT)
    top_lat = np.radians(sun_band_lats()[1])
    sink, eps = 0.3, 0.02 * c        # eps: blocks overlap, so the union has no seams
    foot = -0.05                     # chamfer from just under the sphere: its facets sag
    inset = SUN_BAND_RUN * (SUN_BAND_H - foot) / np.cos(top_lat)  # flat y shrinks by cos(lat)
    boxes = []
    for p in range(SUN_BAND_N):
        for k, h, j, n in rects(SUN_BAND):
            xa, xb = (p * cols + j) * c - eps, (p * cols + j + n) * c + eps
            ya, yb = y0 + (rows - k - h) * c - eps, y0 + (rows - k) * c + eps
            base = [(x, y, z) for x in (xa, xb) for y in (ya, yb) for z in (-sink, foot)]
            top = [(x, y, SUN_BAND_H) for x in (xa, xb) for y in (min(ya + inset, yb), yb)]
            boxes.append(Manifold.hull_points(base + top))
    band = Manifold.batch_boolean(boxes, OpType.Add)
    return band.refine_to_length(0.4).warp_batch(_band_to_sun)


def moon_surface() -> RevolvedSurface:
    """The moon's convex outside (base -> HORN_FROM_Z) with its conformal (u, v) chart."""
    return RevolvedSurface(_moon_arc(), r_ref=FRIEZE_R_REF, closed_solid=False)


def _stroke_section(stroke: Stroke, step: float = 0.2, segs: int = 24) -> CrossSection:
    """A (tapered) stroke as a CrossSection: hulls of discs strung along its centreline."""
    p = stroke.path.sample(max_step=step)
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    hw = np.broadcast_to(stroke._half_width(s / s[-1]), len(p))
    discs = [CrossSection.circle(float(r), segs).translate(tuple(q)) for q, r in zip(p, hw)]
    return CrossSection.batch_boolean(
        [CrossSection.batch_hull([a, b]) for a, b in zip(discs, discs[1:])], OpType.Add)


def frieze_cell() -> CrossSection:
    """One period of the cloud band in the moon's (u, v) chart, u in ~[0, period]."""
    period = moon_surface().u_period / FRIEZE_N
    motif = uulen_khee(period=period, amplitude=FRIEZE_AMP * period)
    cell = CrossSection.batch_boolean([_stroke_section(c) for c in motif.children], OpType.Add)
    # drop near-collinear outline vertices: their sliver triangles tilt once wrapped
    return cell.simplify(0.01).translate((0.0, FRIEZE_V))


def frieze_raise(surf: RevolvedSurface, u: np.ndarray, v: np.ndarray,
                 t: np.ndarray) -> np.ndarray:
    """Chart point (u, v) raised to t * FRIEZE_H off the moon: out by dr, then screwed down
    by FRIEZE_RUN * dr (turning with the wedges' twist), dr chosen so the height measured
    along the surface normal is t * FRIEZE_H."""
    r, z, _, _ = surf._v_to_rz_normal(v)
    # the arc's own normal: the chart's is constant per polyline segment, and its jumps would
    # crease the relief's top into steps that face down
    nr, nz = r / MOON_R, (z - MOON_C) / MOON_R
    dr =FRIEZE_H * t / (nr - FRIEZE_RUN * nz)   # normal . (dr, -RUN dr) = t * FRIEZE_H
    dz = -FRIEZE_RUN * dr
    theta = u / surf.r_ref + np.radians(TWIST_RATE) * dz
    return np.column_stack([(r + dr) * np.cos(theta), (r + dr) * np.sin(theta), z + dz])


def moon_frieze() -> Manifold:
    """The үүлэн хээ band: each period's cell extruded in t, then wrapped onto the moon by
    (u, v, t) -> frieze_raise. Periods are wrapped one at a time (none wraps onto itself)
    and overlap at their seams."""
    surf = moon_surface()
    period = surf.u_period / FRIEZE_N

    def wrap(v: np.ndarray) -> np.ndarray:
        return frieze_raise(surf, v[:, 0], v[:, 1], v[:, 2])

    slab = Manifold.extrude(frieze_cell(), 1 + FRIEZE_SINK).translate((0, 0, -FRIEZE_SINK))
    slab = slab.refine_to_length(0.4)
    return Manifold.batch_boolean(
        [slab.translate((k * period, 0, 0)).warp_batch(wrap) for k in range(FRIEZE_N)],
        OpType.Add)


def _extras() -> Manifold:
    return side_flames() + sun_band() + moon_frieze()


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


CRUMB = 0.1        # mm^3: a seam slicing a relief corner or curl tip leaves loose specks


def _drop_crumbs(m: Manifold) -> Manifold:
    parts = m.decompose()
    if len(parts) == 1:
        return m
    return Manifold.batch_boolean([p for p in parts if p.volume() >= CRUMB], OpType.Add)


def _add_tip(wedges: list[Manifold], body: Manifold) -> list[Manifold]:
    wedges = [_drop_crumbs(w) for w in wedges]
    wedges[TIP_WEDGE] = wedges[TIP_WEDGE] + flame_tip(body)
    return wedges


SOYOMBO = TwistFidget("soyombo", soyombo_profile, JOINT, revolve_segments=SEGMENTS,
                      extras=_extras, finish=_add_tip)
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
