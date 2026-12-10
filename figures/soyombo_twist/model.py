"""Soyombo (flame / sun / moon) print-in-place twist fidget: 12 jointed spiral wedges
clipped by an outer body (revolved moon / sun / main flame plus twisted side flames, a
meander round the sun and a үүлэн хээ cloud frieze round the moon), built on
`ScrewSlideJoint`."""

import numpy as np
from manifold3d import CrossSection, JoinType, Manifold, Mesh, OpType

from ulzy3d.fidget import Bevel, TwistFidget, half_gap, resample_pieces, spline, trim_relief
from ulzy3d.grid import col_runs
from ulzy3d.joints import ScrewSlideJoint
from ulzy3d.ornaments import ORNAMENT1
from ulzy3d.pattern import RevolvedSurface, Stroke, uulen_scroll
from ulzy3d.relief import normal_raise, stroke_discs, stroke_section, wrap_relief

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

# Sun band: a Buryat meander (ornament #1, the bracelet_meander band) wrapped around the sun in
# raised relief, centred on its equator. Its lower half faces down, so the lower walls are
# chamfered flatter the further south they sit: all of it prints without supports.
SUN_BAND = ORNAMENT1        # '#' raised; rows top -> bottom
SUN_BAND_N = 6              # periods around the sun (fewer on a smaller sun: strokes >= MIN_XY_WALL)
SUN_BAND_LAT = 0.0          # deg, latitude of the band's middle (0: on the equator)
SUN_BAND_H = 0.6            # mm, relief height
SUN_BAND_TILT = 42.0        # deg from vertical, overhang of the chamfered lower walls (< 45)

# Moon frieze: үүлэн хээ (cloud band) raised on the moon's convex outside, in the steep stretch
# under the horns. A ribbon with one curl per wedge, hanging from its crests and standing in its
# troughs in turn. Every curl is centred on its wedge, so the seams cut the ribbon only, between
# the curls. Laid out in the moon's conformal (Mercator) chart, so the curls stay round.
FRIEZE_R_REF = 22.5         # mm, radius at which the chart is to scale (mid-band)
FRIEZE_V = 15.2             # band centre in the chart's v, mm (base 0 -> HORN_FROM_Z ~19.9)
FRIEZE_AMP = 1.8            # mm, ribbon's wave: flat enough to cross the seams, not follow them
FRIEZE_CURL = (3.0, 2.1)    # mm, radius of a curl's centreline where it leaves the ribbon, at its tip
FRIEZE_W = 1.4              # mm, stroke width on top
FRIEZE_H = 0.8              # mm, relief height off the surface
FRIEZE_SINK = 0.3           # mm, how far the relief reaches back into the moon
FRIEZE_FOOT_T = -0.05       # mm, the chamfers start just under the moon: its facets sag
FRIEZE_TILT = 41.5          # deg from vertical, overhang of the chamfered lower walls (< 45)
FRIEZE_BORDER = 0.6         # mm, from a wedge's edge to the frieze: just clear of the bevel


HEIGHT = SUN_C + float(np.sqrt(SUN_R ** 2 - NECK_R ** 2)) + CORE[-1][1]  # mm, flame tip
N_WEDGES = 12
FRIEZE_N = N_WEDGES // 2     # cloud periods around the moon: two curls, two wedges each
TWIST_RATE = 2.2    # deg of twist per mm of height
HOLE_R = 1.75       # mm, central hole
NOSE_R = 2.0        # mm, point of the wedges' inner ends: layers start there, not in the gaps. Any
                    #   further out it thins the flame, which is all inner ends
GAP = 0.4           # mm, clearance between wedges
JOINT_R = 11.5      # mm, dovetails' radius: out past the flame, whole through the sun

SECTOR_R = 30.0     # mm, sector outer radius (beyond the body, which clips it)
NECK_W, NECK_L = 1.8, 1.8   # mm, tongue neck before shrink (along seam x out of it)
HEAD_W, HEAD_L = 3.6, 1.6   # mm, head width x length before shrink: shoulder, then point
HEAD_S = 0.8        # mm, square shoulder at the head's base: sharp barbs would round off
STOP_ZONE = (15.0, 38.3)    # mm, z of the end stops' grooves: inside the sun, walled in by it
SEGMENTS = 128      # segments per full circle
MAX_EDGE = 1.0      # mm, longest section edge: long edges sag between twisted slices
RELIEF_EDGE = 0.4   # mm, longest edge of the flat reliefs before they are wrapped

# Clean wedge edges: each wedge's outer edges are bevelled, and the reliefs stop short of the
# seams, so none is sliced into slivers.
BEVEL_HORN = 0.12   # bevel depth per mm from the moon's horn: the knife edge stays whole
BEVEL = Bevel(size=0.5, tilt=43.5, radii=(3.0, 6.0),
              max_depth=lambda r, z: BEVEL_HORN * np.hypot(r - HORN[0], z - HORN[1]))
RELIEF_BORDER = 0.9         # mm, from a wedge's edge to the sun band: the bevel + a plain strip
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
    nose_r=NOSE_R,
    sector_r=SECTOR_R,
    gap=GAP,
    joint_r=JOINT_R,
    neck_w=NECK_W,
    neck_l=NECK_L,
    head_w=HEAD_W,
    head_l=HEAD_L,
    head_s=HEAD_S,
    stop_zone=STOP_ZONE,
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


def sun_surface() -> RevolvedSurface:
    """The sun's sphere with its conformal (Mercator) chart, to scale at the equator: the
    ornament's square cells stay square, shrinking by cos(latitude) toward the pole."""
    return RevolvedSurface(_sun_arc(), r_ref=SUN_R, closed_solid=False)


def sun_band_cell() -> float:
    """Ornament cell size at the equator, mm: SUN_BAND_N periods fill the circumference."""
    return 2 * np.pi * SUN_R / (SUN_BAND_N * len(SUN_BAND[0]))


def _sun_band_v0() -> float:
    """The band's lower edge in the sun's chart."""
    lat = np.radians(SUN_BAND_LAT)
    mid = sun_surface().project([SUN_R * np.cos(lat), 0.0, SUN_C + SUN_R * np.sin(lat)]).v
    return float(mid) - len(SUN_BAND) * sun_band_cell() / 2


def sun_band_lats() -> tuple[float, float]:
    """(bottom, top) latitude of the band, deg."""
    v0 = _sun_band_v0()
    _, _, nr, nz = sun_surface().meridian([v0, v0 + len(SUN_BAND) * sun_band_cell()])
    lo, hi = np.degrees(np.arctan2(nz, nr))
    return float(lo), float(hi)


def sun_band_slab() -> Manifold:
    """One period of the SUN_BAND ornament in the sun's chart (u, v) and t, mm off the sphere.

    Each vertical run of '#' is a box, sunk 0.3 mm into the sphere. Its walls along meridians
    and its upper wall are square to the surface (they face sideways or up). Its lower wall
    faces down, so it is chamfered to overhang by SUN_BAND_TILT. The sphere at latitude lat
    already overhangs by -lat, which leaves SUN_BAND_TILT + lat for the chamfer."""
    surf, c, v0 = sun_surface(), sun_band_cell(), _sun_band_v0()
    rows, cols = len(SUN_BAND), len(SUN_BAND[0])
    sink, eps = 0.3, 0.02 * c        # eps: blocks (and periods) overlap: no seams in the union
    foot = -0.05                     # chamfer from just under the sphere: its facets sag
    boxes = []
    for j in range(cols):
        ua, ub = j * c - eps, (j + 1) * c + eps
        for k, h in col_runs([row[j] for row in SUN_BAND]):
            va, vb = v0 + (rows - k - h) * c - eps, v0 + (rows - k) * c + eps
            r, _, nr, nz = surf.meridian(va)
            run = (SUN_BAND_H - foot) / np.tan(np.radians(SUN_BAND_TILT) + np.arctan2(nz, nr))
            vt = va + run * surf.r_ref / r               # mm on the sun -> chart
            assert vt < vb, "sun band: chamfer wider than the stroke"
            base = [(u, v, t) for u in (ua, ub) for v in (va, vb) for t in (-sink, foot)]
            top = [(u, v, SUN_BAND_H) for u in (ua, ub) for v in (vt, vb)]
            boxes.append(Manifold.hull_points(base + top))
    return Manifold.batch_boolean(boxes, OpType.Add)


def sun_band() -> Manifold:
    """SUN_BAND ornament ('#' raised by SUN_BAND_H) wrapped around the sun's equator."""
    surf = sun_surface()
    return wrap_relief(sun_band_slab(), normal_raise(surf), surf.u_period / SUN_BAND_N,
                       SUN_BAND_N, RELIEF_EDGE)


def moon_surface() -> RevolvedSurface:
    """The moon's convex outside (base -> HORN_FROM_Z) with its conformal (u, v) chart."""
    return RevolvedSurface(_moon_arc(), r_ref=FRIEZE_R_REF, closed_solid=False)


def frieze_strokes() -> list[Stroke]:
    """One period of the cloud band in the moon's (u, v) chart: the ribbon, then its curls,
    each centred between two seams."""
    surf = moon_surface()
    _, z, nr, _ = surf.meridian(FRIEZE_V)
    k = np.radians(TWIST_RATE) * surf.r_ref        # the seams in the chart: u = k z + const
    motif = uulen_scroll(period=surf.u_period / FRIEZE_N, amplitude=FRIEZE_AMP,
                         curl_r=FRIEZE_CURL, width=FRIEZE_W, lean=float(k * nr))
    return [c.translate(float(k * z), FRIEZE_V) for c in motif.children]


def frieze_cell() -> CrossSection:
    """The top of one period of the relief, in the chart."""
    return CrossSection.batch_boolean([stroke_section(c) for c in frieze_strokes()], OpType.Add)


def _frieze_run(v: np.ndarray) -> np.ndarray:
    """How far (chart v) the chamfer under a lower edge at v reaches down the moon: from the
    relief's top straight down and in at FRIEZE_TILT until it meets the moon. Longer the lower
    the edge, as the moon overhangs more and more by itself."""
    surf = moon_surface()
    r, z, nr, nz = surf.meridian(v)
    r, z = r + FRIEZE_H * nr, z + FRIEZE_H * nz
    foot = np.linspace(*surf.v_range, 2000)
    fr, fz, fnr, fnz = surf.meridian(foot)
    fr, fz = fr + FRIEZE_FOOT_T * fnr, fz + FRIEZE_FOOT_T * fnz
    # > 0 where the moon is outside the chamfer's line: the foot is the highest such place
    out = (fr - r[:, None]) + (z[:, None] - fz) * np.tan(np.radians(FRIEZE_TILT))
    meets = (out >= 0) & (foot <= v[:, None])
    if not meets.any(axis=1).all():
        raise ValueError("moon frieze reaches too low: its chamfers miss the moon")
    return v - np.where(meets, foot, 0.0).max(axis=1)


def frieze_slab() -> Manifold:
    """One period of the relief in (u, v, t), t in mm off the moon. Walls are square to the
    moon, except where they face down: there they are chamfered, by sweeping each stroke's
    foot down the moon from under its top."""
    parts = []
    for c in frieze_strokes():
        p, rad = stroke_discs(c)
        a = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        rim = p[:, None] + rad[:, None, None] * np.column_stack([np.cos(a), np.sin(a)])
        low = rim - np.stack([np.zeros(len(p)), _frieze_run(p[:, 1] - rad)], axis=1)[:, None]
        at = lambda q, t: np.dstack([q, np.full(q.shape[:2], t)])
        discs = np.hstack([at(rim, FRIEZE_H), at(rim, -FRIEZE_SINK),
                           at(low, FRIEZE_FOOT_T), at(low, -FRIEZE_SINK)])
        parts += [Manifold.hull_points(np.vstack(d)) for d in zip(discs, discs[1:])]
    # drop near-collinear outline vertices: their sliver triangles tilt once wrapped
    return Manifold.batch_boolean(parts, OpType.Add).simplify(0.005)


def moon_frieze() -> Manifold:
    """The үүлэн хээ band wrapped onto the moon."""
    surf = moon_surface()
    return wrap_relief(frieze_slab(), normal_raise(surf), surf.u_period / FRIEZE_N,
                       FRIEZE_N, RELIEF_EDGE)


def _extras(joint: ScrewSlideJoint) -> Manifold:
    band = trim_relief(sun_band(), joint, RELIEF_BORDER, RELIEF_MIN)
    frieze = trim_relief(moon_frieze(), joint, FRIEZE_BORDER, RELIEF_MIN)
    return side_flames() + band + frieze


def flame_tip(body: Manifold, joint: ScrewSlideJoint) -> Manifold:
    """The main flame's point for wedge TIP_WEDGE: the body inside the hole (kept the gap clear
    of the other wedges) and inside that wedge's own slice, its pointed nose filled out, above
    a corbel that rises at TIP_SLOPE from the wedge's inner end across the hole."""
    r_in = joint.hole_r + joint.gap / 2 * float(joint.tilt(joint.seam_r0))
    step = np.radians(joint.step_deg)
    a0, a1 = TIP_WEDGE * step, (TIP_WEDGE + 1) * step
    pie = CrossSection([np.array([[0, 0], [9 * np.cos(a0), 9 * np.sin(a0)],
                                  [9 * np.cos(a1), 9 * np.sin(a1)]])])
    pie = pie.offset(-joint.gap / 2 * 1.1, JoinType.Miter) ^ CrossSection.circle(2 * joint.nose_r, 48)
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


SOYOMBO = TwistFidget("soyombo_twist", soyombo_profile, JOINT, revolve_segments=SEGMENTS,
                      bevel=BEVEL, extras=_extras, finish=_finish)
PIECE = SOYOMBO
