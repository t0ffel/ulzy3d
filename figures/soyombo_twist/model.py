"""Soyombo (flame / sun / moon) print-in-place twist fidget: 12 jointed spiral wedges
clipped by an outer body (revolved moon and sun, a meander round the sun and a үүлэн хээ
cloud frieze round the moon), built on `ScrewSlideJoint`. A flat flame stands on the sun,
in one piece, on a post through the middle that one wedge owns."""

import numpy as np
from manifold3d import CrossSection, JoinType, Manifold, OpType

from ulzy3d.fidget import Bevel, TwistFidget, resample_pieces, spline, trim_relief
from ulzy3d.grid import col_runs
from ulzy3d.joints import ScrewSlideJoint
from ulzy3d.ornaments import ORNAMENT1
from ulzy3d.pattern import RevolvedSurface, Stroke, uulen_scroll
from ulzy3d.relief import normal_raise, stroke_discs, stroke_section, wrap_relief

# Silhouette, (r, z), bottom to the sun's pole, in pieces that meet at sharp corners: the
# moon's horn tip, the moon's floor and a short stem carrying the sun clear of the moon. Moon, sun and flame get similar weight, as in the emblem.
SUN_R = 19.0                # mm, sun sphere radius
SUN_C = 27.0                # mm, sun centre height
# The stem is all that holds each wedge's moon, across the layers: at a radius of 9 mm one
# snapped in a fall. Now it is so wide that the dovetails run whole through it, up from the bed,
# and meets the sun where the sphere is steep enough to print. The horns hide it from the side.
STEM_R, STEM_H = 15.5, 4.0  # mm, stem between moon and sun: radius, height
# Moon: outside a convex arc ~3 mm off the sun's lower half (a circle is <= 45 deg from vertical
# only down to r = R cos 45, hence the wide base), rising to knife-edge horns wider than the sun
# that lean in toward it: from the side, a V-notch between horn and sun shows the crescent.
MOON_R, MOON_C = 23.0, 15.5  # mm, outer arc radius and centre height
MOON_BASE_R = 17.0          # mm, flat base: bed contact
HORN = (22.3, 18.2)         # mm, horn tip (r, z), in from the arc's top at HORN_FROM_Z
HORN_FROM_Z = 17.0
MOON_IN = [HORN, (20.2, 14.8), (17.8, 12.7)]  # horn tip -> the moon's floor at the stem

# Flame: flat, as on the flat Soyombos: a round bulb, drop-shaped notches, wavy side tongues
# and an S-curved middle one. Their outline is redrawn so the tongues never pinch the notches
# shut (that would be a bridge) and stay >= 1.25 mm wide. It stands on the post, which wedge
# POST_WEDGE owns from the bed up: the other wedges slide round the post, so the flame is one
# piece with no seams in it. Units: the bulb's radius is FLAME_BULB, its centre the origin.
POST_R = 5.4                # mm, radius of the post; the flame stays inside it. Wider would
                            #   weaken the stem, which the other wedges keep round it
POST_WEDGE = 0
FLAME_BULB = 67.0
FLAME_SIDE = [(-67, 0), (-64, 18), (-53, 37), (-55, 54), (-46, 78)]        # bulb -> left tip
FLAME_NOTCH_L = [(-46, 78), (-40, 58), (-35.5, 38), (-39, 19), (-38, 8), (-27, -1), (-16, 8),
                 (-14, 20), (-22, 47), (-11, 84), (-14, 113), (-3, 137)]   # -> middle tip
FLAME_NOTCH_R = [(-3, 137), (-1, 119), (13, 95), (23, 53), (14, 20), (16, 8), (27, -1),
                 (38, 8), (39, 19), (35.5, 38), (40, 58), (46, 78)]        # -> right tip
FLAME_SCALE = 0.0825        # mm per unit across: 11 mm wide, its widest edges shaved by the post
FLAME_STRETCH = 1.45        # taller than the emblem's, as on the flat Soyombos
FLAME_C = 4.0               # mm, bulb's centre over the sun's pole: the bulb sinks into the sun
FLAME_FLOOR = 3.5           # mm under the pole, where the flame is cut off inside the sun
FLAME_T = 5.0               # mm, thickness
FLAME_EDGE = 1.2            # mm, radius its edges are rounded to
FLAME_TIP = 0.6             # mm, radius its tips are rounded to, in its plane
FLAME_STEPS = 12            # flat layers making up a rounded edge: 0.1 mm or less each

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


SUN_TOP = SUN_C + SUN_R    # mm, the sun's pole


def flame_section() -> CrossSection:
    """The flame from the front, (x, z): splines between its points, the bulb an arc."""
    a = np.radians(np.linspace(0, -180, 49))[:-1]
    right = [(-x, y) for x, y in FLAME_SIDE[::-1]]
    outline = np.vstack([*(spline(p, 16)[:-1] for p in (FLAME_SIDE, FLAME_NOTCH_L, FLAME_NOTCH_R,
                                                       right)),
                         FLAME_BULB * np.column_stack([np.cos(a), np.sin(a)])])
    sec = CrossSection([outline[::-1] * (FLAME_SCALE, FLAME_SCALE * FLAME_STRETCH)
                        + (0, SUN_TOP + FLAME_C)])
    sec = sec.offset(-FLAME_TIP, JoinType.Round, 2, 48).offset(FLAME_TIP, JoinType.Round, 2, 48)
    floor = SUN_TOP - FLAME_FLOOR
    return sec ^ CrossSection.square((4 * POST_R, 99)).translate((-2 * POST_R, floor))


HEIGHT = float(np.ravel(flame_section().bounds())[3])  # mm, the flame's tip
N_WEDGES = 12
FRIEZE_N = N_WEDGES // 2     # cloud periods around the moon: two curls, two wedges each
TWIST_RATE = 2.2    # deg of twist per mm of height
GAP = 0.4           # mm, clearance between wedges
JOINT_R = 11.5      # mm, dovetails' radius: out past the post, whole through the sun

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
BEVEL = Bevel(size=0.5, tilt=43.5, radii=(POST_R + GAP, 9.0),   # none on the post
              max_depth=lambda r, z: BEVEL_HORN * np.hypot(r - HORN[0], z - HORN[1]))
RELIEF_BORDER = 0.9         # mm, from a wedge's edge to the sun band: the bevel + a plain strip
RELIEF_MIN = 1.5    # mm^3, smaller islands of trimmed relief (~1.3 mm across) are left out

JOINT = ScrewSlideJoint(
    height=HEIGHT,
    n_wedges=N_WEDGES,
    twist_rate=TWIST_RATE,
    post_r=POST_R,
    post_wedge=POST_WEDGE,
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


STEM_TOP = (STEM_R, SUN_C - _sun_z(STEM_R))
STEM_BOT = (STEM_R, STEM_TOP[1] - STEM_H)   # the moon's floor


def _sun_arc(n: int = 128) -> np.ndarray:
    """The sun's sphere from the stem, over the equator, to the pole."""
    t = np.linspace(-np.arccos(STEM_R / SUN_R), np.pi / 2, n)
    p = np.column_stack([SUN_R * np.cos(t), SUN_C + SUN_R * np.sin(t)])
    p[-1] = (0.0, SUN_TOP)
    return p


def _moon_arc(n: int = 96) -> np.ndarray:
    """The moon's convex outside, from where it leaves the base up to HORN_FROM_Z."""
    lo = np.arccos(MOON_BASE_R / MOON_R) * -1        # angle at the base radius, below centre
    t = np.linspace(lo, np.arcsin((HORN_FROM_Z - MOON_C) / MOON_R), n)
    return np.column_stack([MOON_R * np.cos(t), MOON_C + MOON_R * np.sin(t)])


def _pieces() -> list[np.ndarray]:
    """The silhouette's pieces in order; consecutive pieces share an end point."""
    line = lambda *pts: np.array(pts, dtype=float)
    arc = _moon_arc()
    return [line((MOON_BASE_R, 0.0), tuple(arc[0])), np.vstack([arc, [HORN]]),
            spline(MOON_IN + [STEM_BOT]), line(STEM_BOT, STEM_TOP),
            _sun_arc()]


def soyombo_profile(n: int = 300) -> np.ndarray:
    """(r, z) outline, base to the sun's pole, ~n points spread by arc length; every corner
    between pieces is kept exactly."""
    pts = resample_pieces(_pieces(), n)
    pts[:, 0] = np.maximum(pts[:, 0], 0.0)
    return pts


def flame() -> Manifold:
    """The flame_section() FLAME_T thick, its edges rounded, standing in the plane of the
    twist at mid-flame, inside the post. The rounding is a stack of thin flat layers."""
    sec = flame_section()
    layers = []
    for th in np.linspace(0, np.pi / 2, FLAME_STEPS + 1):
        half = FLAME_T / 2 - FLAME_EDGE + FLAME_EDGE * np.sin(th)
        inset = FLAME_EDGE * (1 - np.cos(th))
        layers.append(sec.offset(-inset, JoinType.Round, 2, 48).extrude(2 * half)
                      .translate((0, 0, -half)))
    slab = Manifold.batch_boolean(layers, OpType.Add).rotate((90, 0, 0))   # section z -> up
    mid = (SUN_TOP + HEIGHT) / 2
    turned = slab.rotate((0, 0, (POST_WEDGE + 0.5) * 360 / N_WEDGES + mid * TWIST_RATE))
    return turned ^ Manifold.cylinder(HEIGHT + 1, POST_R - 0.05, -1.0, SEGMENTS)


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
    return flame() + band + frieze


CRUMB = 0.1        # mm^3: a seam slicing a relief corner or curl tip leaves loose specks


def _drop_crumbs(m: Manifold) -> Manifold:
    parts = m.decompose()
    if len(parts) == 1:
        return m
    return Manifold.batch_boolean([p for p in parts if p.volume() >= CRUMB], OpType.Add)


def _finish(wedges: list[Manifold], body: Manifold,
            joint: ScrewSlideJoint) -> list[Manifold]:
    return [_drop_crumbs(w) for w in wedges]


SOYOMBO = TwistFidget("soyombo_twist", soyombo_profile, JOINT, revolve_segments=SEGMENTS,
                      bevel=BEVEL, extras=_extras, finish=_finish)
PIECE = SOYOMBO
