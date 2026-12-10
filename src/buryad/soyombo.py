"""Soyombo (flame / sun / moon) print-in-place twist fidget: 12 jointed spiral wedges
clipped by an outer body (revolved moon / sun / main flame plus twisted side flames, a
meander round the sun and a үүлэн хээ cloud frieze round the moon), built on
`ScrewSlideJoint`."""
import numpy as np
from manifold3d import CrossSection, JoinType, Manifold, Mesh, OpType

from .fidget import Bevel, TwistFidget, half_gap, resample_pieces, spline, trim_relief
from .grid import col_runs
from .joints import ScrewSlideJoint
from .ornaments import ORNAMENT1
from .pattern import RevolvedSurface, Stroke, uulen_khee

# Silhouette, (r, z), bottom to tip, in pieces that meet at sharp corners: the moon's horn
# tip, the moon's floor, a short stem carrying the sun clear of the moon, and the waist under
# the flame. Moon, sun and flame get similar weight, as in the emblem.
SUN_R = 19.0                # mm, sun sphere radius
SUN_C = 27.0                # mm, sun centre height
SUN_CONE = 42.0             # deg from vertical: the sun's underside below the latitude where
                            #   the sphere is this steep becomes a cone down to the stem
STEM_R, STEM_H = 9.0, 3.0   # mm, stem between moon and sun: radius, height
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

# Flame: the emblem's three tongues, a tall main one between two shorter ones: three flames
# in all. The main flame is the revolved core: an ogee, full low down and drawn out to a point.
# SIDE_N = 2 tongues stand on opposite sides of it, so from the front there is one on the
# left and one on the right of it. Each is a horn of elliptical sections that swells out of the waist,
# parts from the core at a deep notch and is drawn out to its own point, its outer edge an
# S-curve. Above the notch a tongue fits inside one wedge, so no seam splits its point. All of
# it stays inside r < JOINT_R - HEAD_W / 2 - GAP, where every wedge is a plain sector.
CORE = [(5.7, 2.0), (4.9, 5.0), (4.1, 8.0), (3.75, 10.5), (3.45, 13.0), (3.0, 15.3),  # (r, dz)
        (2.45, 17.1), (1.75, 18.6), (1.2, 20.5), (0.7, 22.9), (0, 25.8)]  # over the waist
SIDE_N = 2                  # side tongues, evenly spaced (+ the main flame = 3 flames)
# (dz, outer r, inner r, half-width across) of a tongue's sections, waist to tip
TONGUE = [(-1.0, 5.3, 1.6, 3.2), (0.0, 5.9, 1.8, 3.4), (3.0, 7.9, 2.6, 3.4),
          (6.0, 9.0, 3.8, 2.7), (9.0, 9.2, 5.4, 1.75), (12.0, 8.95, 6.5, 1.2),
          (14.5, 8.7, 7.3, 0.75), (17.3, 8.7, 8.5, 0.1)]


# Main flame tip: past the central hole the 12 wedge slivers end in a ring, so the point
# is a spike over the hole carried by wedge 0 alone, grown out of it on a corbel.
TIP_WEDGE = 0
TIP_START = 12.0            # mm above the neck where the corbel leaves wedge 0: low enough to
                            #   be across the hole, out of sight, before the wedges end
TIP_SLOPE = 1.2             # corbel rise per mm across the hole (> 1: steeper than 45 deg)

# Sun band: a Buryat meander (ornament #1, the bracelet1 band) wrapped around the sun in
# raised relief, centred on its equator. Its lower half faces down, so the lower walls are
# chamfered flatter the further south they sit: all of it prints without supports.
SUN_BAND = ORNAMENT1        # '#' raised; rows top -> bottom
SUN_BAND_N = 6              # periods around the sun (fewer on a smaller sun: strokes >= MIN_XY_WALL)
SUN_BAND_LAT = 0.0          # deg, latitude of the band's middle (0: on the equator)
SUN_BAND_H = 0.6            # mm, relief height
SUN_BAND_TILT = 42.0        # deg from vertical, overhang of the chamfered lower walls (< 45)

# Moon frieze: үүлэн хээ (cloud band) raised on the moon's convex outside. Laid out in its
# conformal (Mercator) chart, so the curls keep their shape as the moon widens. Raised not
# along the surface normal (the moon's lower half overhangs: walls square to it would face
# down) but outward and then down the wedges' screw, FRIEZE_RUN mm down per mm out: the
# twisted seams map onto themselves under that, so each wedge keeps its relief whole (no lip
# of relief top over a seam), and walls containing it stay steeper than 45 deg.
FRIEZE_N = 7                # cloud periods around the moon
FRIEZE_R_REF = 20.0         # mm, radius at which the chart is to scale (mid-band)
FRIEZE_V = 8.2              # band centre in the chart's v, mm (base 0 -> HORN_FROM_Z ~17.7)
FRIEZE_AMP = 0.24           # wave amplitude, fraction of the period (uulen_khee's own shape)
FRIEZE_H = 0.5              # mm, relief height off the surface
FRIEZE_RUN = 3.0            # mm down the screw per mm out (> 1 / sqrt(1 - (r k)^2) ~ 2.1)
FRIEZE_SINK = 0.5           # fraction of FRIEZE_H the relief reaches back into the moon
# Raised downward like that, the clouds' lower edges alone would be thin lips hanging in the
# air off the moon's underside. So the relief is stepped: the lower a step, the further its
# foot reaches down the moon, and each stands on the one below.
FRIEZE_FOOT = 1.7           # mm (chart v) the foot reaches below the clouds' lower edges
FRIEZE_STEPS = 10           # steps: each leaves a lip a fraction of a layer high, too
                            #   low to show up as an island of its own when sliced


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

# Clean wedge edges: each wedge's outer edges are bevelled, and the reliefs stop short of the
# seams, so none is sliced into slivers.
BEVEL_HORN = 0.12   # bevel depth per mm from the moon's horn: the knife edge stays whole
BEVEL = Bevel(size=0.5, tilt=43.5, radii=(3.0, 6.0),
              max_depth=lambda r, z: BEVEL_HORN * np.hypot(r - HORN[0], z - HORN[1]))
RELIEF_BORDER = 0.9         # mm, from a wedge's edge to its relief: the bevel + a plain strip
RELIEF_MIN = 1.5    # mm^3, smaller islands of trimmed relief (~1.3 mm across) are left out

# Dovetails' undersides where the sun's cone cuts them off, mm up per mm away from the wedge
# that carries them (see dovetail_ramps). The seams lean toward the tongues' side on the way
# up, which uses up part of the 45 deg there and gives some back on the lips' side.
TONGUE_RAMP = 2.4
LIP_RAMP = 0.8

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
            spline(MOON_IN + [STEM_BOT]), line(STEM_BOT, STEM_TOP),
            line(STEM_TOP, _CONE_AT), _sun_arc(), spline(core)]


def soyombo_profile(n: int = 300) -> np.ndarray:
    """(r, z) outline, base to flame tip, ~n points spread by arc length; every corner
    between pieces is kept exactly."""
    pts = resample_pieces(_pieces(), n)
    pts[:, 0] = np.maximum(pts[:, 0], 0.0)
    return pts


def _core_r(dz: float) -> float:
    """Core radius dz above the waist."""
    c = spline([(NECK_R, 0.0)] + CORE)
    return float(np.interp(dz, c[:, 1], c[:, 0]))


def tongue_sections(step: float = 0.25) -> np.ndarray:
    """A side tongue's sections, rows (dz, outer r, inner r, half-width), every ~step mm."""
    c = spline(TONGUE)
    dz = np.linspace(c[0, 0], c[-1, 0], int(np.ceil((c[-1, 0] - c[0, 0]) / step)) + 1)
    return np.column_stack([dz] + [np.interp(dz, c[:, 0], c[:, i]) for i in (1, 2, 3)])


def tongue_wedges() -> list[int]:
    """The wedges each tongue is centred on."""
    return [j * N_WEDGES // SIDE_N for j in range(SIDE_N)]


def _bevel_ring(x: np.ndarray, y: np.ndarray, hw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tongue sections (x along its wedge's mid-plane, y across it) drawn in near the seams
    that cross them: the wedges' bevels carried over the tongue. Fades out with hw, the
    section's half-width, toward the tongue's point, and where the surface runs along the
    seam instead of across it."""
    step = 2 * np.pi / N_WEDGES
    r, th = np.hypot(x, y), np.arctan2(y, x)
    off = np.abs(th % step - step / 2) * r        # seams at +-step / 2, +-3 step / 2, ...
    d = np.maximum(off - half_gap(r, JOINT), -GAP / 4) / JOINT.tilt(r)
    dx, dy = (np.roll(q, -1, axis=1) - np.roll(q, 1, axis=1) for q in (x, y))
    length = np.maximum(np.hypot(dx, dy), 1e-9)
    across = np.abs(x * dy - y * dx) / (length * r)          # |surface normal . radius|
    size = np.clip(hw / 2.5, 0, 1)[:, None] * np.clip(2 * across - 0.6, 0, 1)
    sink = size * np.maximum(BEVEL.size - d, 0)
    return x - sink * dy / length, y + sink * dx / length


def _tongue(k: int, n: int = 256) -> Manifold:
    """The tongue on wedge k: elliptical sections stacked along the wedge's twisted mid-plane,
    bevelled where seams cross them."""
    dz, ro, ri, hw = tongue_sections().T
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    x = ((ro + ri) / 2)[:, None] + ((ro - ri) / 2)[:, None] * np.cos(t)
    y = hw[:, None] * np.sin(t)
    x, y = _bevel_ring(x, y, hw)
    z = NECK[1] + dz
    a = np.radians((k + 0.5) * 360 / N_WEDGES + z * TWIST_RATE)[:, None]
    rings = np.stack([np.cos(a) * x - np.sin(a) * y, np.sin(a) * x + np.cos(a) * y,
                      np.broadcast_to(z[:, None], x.shape)], axis=2)
    m = len(dz)
    i, j = (g.ravel() for g in np.meshgrid(np.arange(m - 1) * n, np.arange(n), indexing="ij"))
    p, q = i + j, i + (j + 1) % n
    fan = np.arange(1, n - 1)
    zero = np.zeros_like(fan)
    tris = np.vstack([np.column_stack([p, q, q + n]), np.column_stack([p, q + n, p + n]),
                      np.column_stack([zero, fan + 1, fan]),
                      np.column_stack([zero, fan, fan + 1]) + (m - 1) * n])
    return Manifold(Mesh(rings.reshape(-1, 3).astype(np.float32), tris.astype(np.uint32)))


def side_flames() -> Manifold:
    """The side tongues, twisted with the wedges."""
    return Manifold.batch_boolean([_tongue(k) for k in tongue_wedges()], OpType.Add)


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


def _mercator_lat(y: float) -> float:
    """Latitude, deg, at flat height y: the inverse of _mercator_y."""
    return float(np.degrees(2 * np.arctan(np.exp(y / SUN_R)) - np.pi / 2))


def sun_band_cell() -> float:
    """Ornament cell size at the equator, mm: SUN_BAND_N periods fill the circumference."""
    return 2 * np.pi * SUN_R / (SUN_BAND_N * len(SUN_BAND[0]))


def _sun_band_y0() -> float:
    """Flat height of the band's lower edge."""
    return _mercator_y(SUN_BAND_LAT) - len(SUN_BAND) * sun_band_cell() / 2


def sun_band_lats() -> tuple[float, float]:
    """(bottom, top) latitude of the band, deg."""
    y0 = _sun_band_y0()
    return _mercator_lat(y0), _mercator_lat(y0 + len(SUN_BAND) * sun_band_cell())


def sun_band() -> Manifold:
    """SUN_BAND ornament ('#' raised by SUN_BAND_H) wrapped around the sun's equator.

    Each vertical run of '#' is a box in the flat band frame, sunk 0.3 mm into the sphere.
    Its walls along meridians and its upper wall are square to the surface (they face
    sideways or up). Its lower wall faces down, so it is chamfered to overhang by
    SUN_BAND_TILT. The sphere at latitude lat already overhangs by -lat, which leaves
    SUN_BAND_TILT + lat for the chamfer."""
    c = sun_band_cell()
    rows, cols = len(SUN_BAND), len(SUN_BAND[0])
    y0 = _sun_band_y0()
    sink, eps = 0.3, 0.02 * c        # eps: blocks overlap, so the union has no seams
    foot = -0.05                     # chamfer from just under the sphere: its facets sag
    boxes = []
    for j in range(cols):
        for k, h in col_runs([row[j] for row in SUN_BAND]):
            ya, yb = y0 + (rows - k - h) * c - eps, y0 + (rows - k) * c + eps
            lat = np.radians(_mercator_lat(ya))
            run = (SUN_BAND_H - foot) / np.tan(np.radians(SUN_BAND_TILT) + lat)
            yt = ya + run / np.cos(lat)                  # flat y shrinks by cos(lat)
            assert yt < yb, "sun band: chamfer wider than the stroke"
            for p in range(SUN_BAND_N):
                xa, xb = (p * cols + j) * c - eps, (p * cols + j + 1) * c + eps
                base = [(x, y, z) for x in (xa, xb) for y in (ya, yb) for z in (-sink, foot)]
                top = [(x, y, SUN_BAND_H) for x in (xa, xb) for y in (yt, yb)]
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


def frieze_slab() -> Manifold:
    """One period of the relief in (u, v, t), t = 0 on the moon and 1 at the top: the cell,
    stepped out toward -v below the top as its chamfered foot."""
    cell, steps = frieze_cell(), []
    for i in range(1, FRIEZE_STEPS + 1):
        t = i / FRIEZE_STEPS
        reach = FRIEZE_FOOT * (1 - t)
        shifts = np.linspace(0.0, reach, int(np.ceil(reach / 0.1)) + 1)
        foot = CrossSection.batch_boolean([cell.translate((0.0, -d)) for d in shifts], OpType.Add)
        steps.append(Manifold.extrude(foot.simplify(0.005), t + FRIEZE_SINK))
    return Manifold.batch_boolean(steps, OpType.Add).translate((0, 0, -FRIEZE_SINK))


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
    """The үүлэн хээ band: each period's slab wrapped onto the moon by
    (u, v, t) -> frieze_raise. Periods are wrapped one at a time (none wraps onto itself)
    and overlap at their seams."""
    surf = moon_surface()
    period = surf.u_period / FRIEZE_N

    def wrap(v: np.ndarray) -> np.ndarray:
        return frieze_raise(surf, v[:, 0], v[:, 1], v[:, 2])

    slab = frieze_slab().refine_to_length(0.4)
    return Manifold.batch_boolean(
        [slab.translate((k * period, 0, 0)).warp_batch(wrap) for k in range(FRIEZE_N)],
        OpType.Add)


def _extras(joint: ScrewSlideJoint) -> Manifold:
    band, frieze = (trim_relief(m, joint, RELIEF_BORDER, RELIEF_MIN)
                    for m in (sun_band(), moon_frieze()))
    return side_flames() + band + frieze


def flame_tip(body: Manifold, joint: ScrewSlideJoint) -> Manifold:
    """The main flame's point for wedge TIP_WEDGE: the body inside the hole (kept the gap clear
    of the other wedges) and inside that wedge's own slice of the hole, above a corbel that
    rises at TIP_SLOPE from the wedge's inner edge across the hole."""
    r_in = joint.hole_r + joint.gap / 2 * float(joint.tilt(joint.seam_r0))
    step = np.radians(joint.step_deg)
    a0, a1 = TIP_WEDGE * step, (TIP_WEDGE + 1) * step
    pie = CrossSection([np.array([[0, 0], [9 * np.cos(a0), 9 * np.sin(a0)],
                                  [9 * np.cos(a1), 9 * np.sin(a1)]])])
    pie = pie.offset(-joint.gap / 2 * 1.1, JoinType.Miter) ^ CrossSection.circle(r_in + 0.3, 48)
    core = pie + CrossSection.circle(r_in - joint.gap, 48)
    z0 = NECK[1] + TIP_START
    zb = z0 - 3.0                             # start below z0: the corbel plane is the floor
    h = joint.height - zb + 1
    region = Manifold.extrude(core, h, n_divisions=int(h) * 2,
                              twist_degrees=h * joint.twist_rate)
    region = region.rotate((0, 0, zb * joint.twist_rate)).translate((0, 0, zb))
    mid = (a0 + a1) / 2 + np.radians(z0 * joint.twist_rate)
    u = np.array([np.cos(mid), np.sin(mid)])
    n = np.array([u[0] * TIP_SLOPE, u[1] * TIP_SLOPE, 1.0])
    # keep z - z0 >= TIP_SLOPE * (r_in - x'), x' = p . u: corbel rising away from the wedge
    corbel = region.trim_by_plane(n / np.linalg.norm(n),
                                  (z0 + TIP_SLOPE * r_in) / np.linalg.norm(n))
    return corbel ^ body


def _underside(region: CrossSection, floor) -> Manifold:
    """What to cut off the sun's underside over `region`, a section at z = 0 in the frame of
    the seam at angle 0 (x out along it, y across it): everything below z = floor(x, y),
    twisted with the wedges. It starts in the open well between moon and sun."""
    slab = Manifold.extrude(region, 1.0).refine_to_length(0.3)

    def warp(v: np.ndarray) -> np.ndarray:
        x, y, t = v.T
        low = _cone_z(np.hypot(x, y)) - 0.5
        z = low + t * np.maximum(floor(x, y) - low, 0.1)
        a = np.radians(TWIST_RATE) * z
        return np.column_stack([np.cos(a) * x - np.sin(a) * y, np.sin(a) * x + np.cos(a) * y, z])

    return slab.warp_batch(warp)


def _cone_z(r):
    """Height of the sun's underside cone at radius r."""
    return STEM_TOP[1] + (r - STEM_R) / np.tan(np.radians(SUN_CONE))


def dovetail_ramps() -> tuple[Manifold, Manifold]:
    """Cutters for the seam at angle 0: (under the tongue, under the lip hooking it).

    The sun's underside widens through the dovetails, so it would meet the head's barbs and
    the pocket's lip before the neck and the wall that carry them: they would start printing
    in mid-air. Ramped, each grows sideways out of its own wedge instead."""
    shrink = GAP / 2 * float(JOINT.tilt(JOINT.seam_r0))
    neck, head = NECK_W / 2 - shrink, HEAD_W / 2 + shrink      # half-widths: neck, pocket
    z_neck, z_wall = _cone_z(JOINT_R - neck), _cone_z(JOINT_R + head)

    def tongue(x, y):
        return (z_neck + TONGUE_RAMP * (y + shrink)
                + LIP_RAMP * np.maximum(np.abs(x - JOINT_R) - neck, 0))

    def lip(x, y):
        return (z_wall + LIP_RAMP * (back - y)
                + LIP_RAMP * np.maximum(JOINT_R + head - x, 0))

    back = NECK_L + HEAD_S + shrink           # the pocket's shoulder: solid wedge behind it
    mid = shrink / 2                          # walls of the cutters run inside the gaps
    box = lambda x0, x1, y0, y1: CrossSection.square((x1 - x0, y1 - y0)).translate((x0, y0))
    tongue_area = (box(JOINT_R - neck - mid, JOINT_R + neck + mid, -shrink, NECK_L + shrink)
                   + JOINT.tongue(-1))
    tongue_area = tongue_area ^ box(0, SECTOR_R, -shrink, NECK_L + HEAD_L)
    far = JOINT_R + head + 4.0                # past where the ramp has run out into the sun
    lip_area = (box(JOINT_R + NECK_W / 2, far, 0, NECK_L)
                + box(JOINT_R + HEAD_W / 2, far, 0, back))
    return _underside(tongue_area, tongue), _underside(lip_area, lip)


def _ramp_dovetails(wedges: list[Manifold]) -> list[Manifold]:
    tongue, lip = dovetail_ramps()
    step = 360 / N_WEDGES
    return [w - tongue.rotate((0, 0, (k + 1) * step)) - lip.rotate((0, 0, k * step))
            for k, w in enumerate(wedges)]


CRUMB = 0.1        # mm^3: a seam slicing a relief corner or curl tip leaves loose specks


def _drop_crumbs(m: Manifold) -> Manifold:
    parts = m.decompose()
    if len(parts) == 1:
        return m
    return Manifold.batch_boolean([p for p in parts if p.volume() >= CRUMB], OpType.Add)


def _finish(wedges: list[Manifold], body: Manifold,
            joint: ScrewSlideJoint) -> list[Manifold]:
    wedges = [_drop_crumbs(w) for w in _ramp_dovetails(wedges)]
    wedges[TIP_WEDGE] = wedges[TIP_WEDGE] + flame_tip(body, joint)
    return wedges


SOYOMBO = TwistFidget("soyombo", soyombo_profile, JOINT, revolve_segments=SEGMENTS,
                      bevel=BEVEL, extras=_extras, finish=_finish)
FIDGETS = {"soyombo": SOYOMBO}
