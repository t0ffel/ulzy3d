"""Curved Buryat cultural motif library and legacy `#/.` grid bridge.

All curved motif centerlines/outlines are constructed from G1-continuous chains of
circular arcs, biarcs, and Hermite splines:
  - ever_ugalz   (эвэр угалз): single or mirror-paired tapering argali horn scroll
  - uulen_khee   (үүлэн хээ): seamless periodic cloud band with tangential volute curls
  - uulen_scroll: the cloud band in its simplest form, one curl per half period, which can
                  be centred between (leaning) seams
  - ulzy         (Buryat үлзы, Khalkha өлзий): authentic 10-crossing unicursal
                  endless knot (Shrivatsa), with optional over/under interlace gaps
  - lotus_petal  (бадма): ogee-tipped lotus petal (filled relief, double-rimmed, or openwork)
  - from_grid:   converts legacy `#/.` raster grids (ulzy3d.grid) into exact 2D SDFs
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from ..grid import rects
from .strokes import (
    Arc,
    FilledRegion,
    FunctionalPattern2D,
    Line,
    PathBuilder,
    Pattern2D,
    Segment,
    Stroke,
    StrokePath,
    Union2D,
)


def _rounded_orthogonal_loop(vertices: Sequence[Sequence[float]], corner_radius: float) -> StrokePath:
    """Turn a closed orthogonal polygon into a strictly G1-continuous Line+Arc loop."""
    pts = np.asarray(vertices, dtype=float)
    n = len(pts)
    r = float(corner_radius)
    if r <= 0:
        raise ValueError("corner_radius must be > 0 for G1 continuity")

    # Compute incoming/outgoing unit directions and validate segment lengths >= 2*r
    in_dirs = []
    out_dirs = []
    lengths = []
    for i in range(n):
        prev_p = pts[(i - 1) % n]
        curr_p = pts[i]
        next_p = pts[(i + 1) % n]
        v_in = curr_p - prev_p
        v_out = next_p - curr_p
        l_in = float(np.linalg.norm(v_in))
        l_out = float(np.linalg.norm(v_out))
        if l_in < 2.0 * r - 1e-9 or l_out < 2.0 * r - 1e-9:
            raise ValueError(f"corner_radius {r} exceeds half of shortest edge {min(l_in, l_out)}")
        in_dirs.append(v_in / l_in)
        out_dirs.append(v_out / l_out)
        lengths.append(l_out)

    segs: list[Segment] = []
    for i in range(n):
        curr_p = pts[i]
        u_in = in_dirs[i]
        u_out = out_dirs[i]
        # Fillet arc at vertex i from curr_p - r*u_in to curr_p + r*u_out
        a_start = curr_p - r * u_in
        a_end = curr_p + r * u_out
        arc = Arc.from_tangent(a_start, u_in, a_end)
        segs.append(arc)
        # Straight run from a_end to next vertex's fillet start
        next_start = pts[(i + 1) % n] - r * u_out
        if float(np.linalg.norm(next_start - a_end)) > 1e-9:
            segs.append(Line(a_end, next_start))

    return StrokePath(segs, closed=True)


# ---------------------------------------------------------------------------
# 1. Эвэр угалз (Horn Scroll)
# ---------------------------------------------------------------------------


def ever_ugalz_paths(scale: float = 1.0, paired: bool = True, turns: float = 1.35) -> list[StrokePath]:
    """G1-continuous centerline path(s) for эвэр угалз (ram's horn scroll).

    Centered horizontally at x = 0, rising from y = -0.45*scale to ~+0.48*scale.
    """
    s = float(scale)
    # Right horn: springs upward from base stem, sweeps outward, then curls inward CCW
    pb = PathBuilder(start=(0.06 * s, -0.42 * s), heading=0.5 * np.pi)
    pb.arc_turn(-0.42 * np.pi, radius=0.44 * s)
    pb.spiral_turn(
        total_sweep_rad=float(turns) * 2.0 * np.pi,
        r_start=0.34 * s,
        r_end=0.075 * s,
        steps=10,
    )
    right = pb.build(closed=False)
    if not paired:
        return [right.translate(-0.18 * s, 0.0)]
    mirror_x = np.array([[-1.0, 0.0], [0.0, 1.0]])
    left = right.transform(mirror_x, (0.0, 0.0))
    return [right, left]


def ever_ugalz(
    scale: float = 1.0,
    width: float | tuple[float, float] | None = None,
    paired: bool = True,
    crown_bud: bool = True,
) -> Pattern2D:
    """Эвэр угалз (horn scroll) 2D SDF motif, optionally mirror-paired with a crown bud."""
    s = float(scale)
    w = (0.13 * s, 0.055 * s) if width is None else width
    paths = ever_ugalz_paths(scale=s, paired=paired)
    strokes: list[Pattern2D] = [Stroke(p, width=w) for p in paths]
    if paired:
        # Smooth root bridge joining the twin horns at their base
        w_root = w[0] if isinstance(w, tuple) else float(w)
        base_arc = PathBuilder((-0.06 * s, -0.42 * s), heading=-0.5 * np.pi).arc_turn(
            np.pi, radius=0.06 * s
        ).build()
        strokes.append(Stroke(base_arc, width=w_root))
        if crown_bud:
            bud = lotus_petal(height=0.26 * s, width=0.16 * s, filled=True).translate(
                0.0, 0.16 * s
            )
            strokes.append(bud)
    return strokes[0] if len(strokes) == 1 else Union2D(strokes)


# ---------------------------------------------------------------------------
# 2. Үүлэн хээ (Cloud Band)
# ---------------------------------------------------------------------------


def uulen_khee_paths(period: float = 1.0, amplitude: float = 0.24) -> list[StrokePath]:
    """G1-continuous paths for one period [0, period] of үүлэн хээ (cloud band).

    The primary wave starts at (0, -amplitude) and ends at (period, -amplitude), both with
    horizontal tangent (+1, 0), so frieze repetition produces an unbroken G1 ribbon.
    Twin cloud-head volutes branch tangentially off the upper crest and lower trough.
    """
    L = float(period)
    A = float(amplitude)

    # Primary unbroken periodic S-wave ribbon
    wave = (
        PathBuilder((0.0, -A), heading=0.0)
        .biarc_to((0.5 * L, A), end_heading=0.0)
        .biarc_to((L, -A), end_heading=0.0)
        .build(closed=False)
    )

    # Upper crest cloud head: peels tangentially off (0.5*L, A) and curls inward beneath crest
    crest_curl_r = (
        PathBuilder((0.5 * L, A), heading=0.0)
        .spiral_turn(-1.85 * np.pi, r_start=0.17 * L, r_end=0.045 * L, steps=8)
        .build(closed=False)
    )
    crest_curl_l = (
        PathBuilder((0.5 * L, A), heading=np.pi)
        .spiral_turn(1.85 * np.pi, r_start=0.17 * L, r_end=0.045 * L, steps=8)
        .build(closed=False)
    )

    # Lower trough cloud curl centered at x = 0 / L (split naturally via frieze tiling at x = 0)
    trough_curl = (
        PathBuilder((0.0, -A), heading=0.0)
        .spiral_turn(1.65 * np.pi, r_start=0.14 * L, r_end=0.04 * L, steps=7)
        .build(closed=False)
    )
    return [wave, crest_curl_r, crest_curl_l, trough_curl]


def uulen_khee(
    period: float = 1.0,
    amplitude: float = 0.24,
    width: float | None = None,
) -> Pattern2D:
    """One fundamental period of үүлэн хээ (cloud band), ready for FriezeGroup('p1', period)."""
    L = float(period)
    w = 0.085 * L if width is None else float(width)
    wave, cr, cl, tr = uulen_khee_paths(period=L, amplitude=amplitude)
    return Union2D(
        [
            Stroke(wave, width=w),
            Stroke(cr, width=(w, 0.55 * w)),
            Stroke(cl, width=(w, 0.55 * w)),
            Stroke(tr, width=(0.9 * w, 0.5 * w)),
        ]
    )


def uulen_scroll_paths(
    period: float, amplitude: float, curl_r: tuple[float, float], lean: float = 0.0
) -> list[StrokePath]:
    """G1-continuous paths for one period of a bolder, simpler үүлэн хээ: a low wave with a
    single curl under each crest and one over each trough, for reliefs cut up by seams.

    The curls' first-turn centres lie on the lines u = (1/4 + k/2) * period + lean * v, so on
    a band cut by seams u = k/2 * period + lean * v each curl sits midway between two of them.
    The wave runs from trough to trough, horizontal at both ends: repetition gives an unbroken
    G1 ribbon. curl_r: the curls' radius where they leave the wave and at their tips.
    """
    L, A = float(period), float(amplitude)
    r0, r1 = curl_r
    rise = lean * (A - r0)                       # centres are r0 below a crest, above a trough
    crest, trough = 0.25 * L + rise, 0.75 * L - rise
    wave = (
        PathBuilder((trough - L, -A), heading=0.0)
        .biarc_to((crest, A), end_heading=0.0)
        .biarc_to((trough, -A), end_heading=0.0)
        .build(closed=False)
    )
    curls = [
        PathBuilder((u, v), heading=0.0)
        .spiral_turn(turn * 1.4 * np.pi, r_start=r0, r_end=r1, steps=8)
        .build(closed=False)
        for u, v, turn in ((crest, A, -1), (trough, -A, 1))
    ]
    return [wave, *curls]


def uulen_scroll(
    period: float, amplitude: float, curl_r: tuple[float, float], width: float, lean: float = 0.0
) -> Pattern2D:
    """One period of uulen_scroll_paths in strokes of one width, ready for FriezeGroup('p1')."""
    return Union2D([Stroke(p, width=width)
                    for p in uulen_scroll_paths(period, amplitude, curl_r, lean)])


# ---------------------------------------------------------------------------
# 3. Өлзий (Endless Knot / Shrivatsa)
# ---------------------------------------------------------------------------

# Canonical 16-vertex unicursal 10-crossing Shrivatsa polygon on {-2.5, -1.5, -0.5, 0.5, 1.5, 2.5}^2
_ULZY_RAW_VERTICES: tuple[tuple[float, float], ...] = (
    (2.5, 2.5),
    (2.5, -0.5),
    (-1.5, -0.5),
    (-1.5, 2.5),
    (-2.5, 2.5),
    (-2.5, 1.5),
    (0.5, 1.5),
    (0.5, -2.5),
    (-2.5, -2.5),
    (-2.5, 0.5),
    (1.5, 0.5),
    (1.5, -2.5),
    (2.5, -2.5),
    (2.5, -1.5),
    (-0.5, -1.5),
    (-0.5, 2.5),
)

# All 10 orthogonal crossings in pre-rotated grid coordinates:
# (cx, cy, over_is_vertical) alternating over/under at every adjacent crossing!
# Checkerboard parity (-1)**(int(cx - 0.5) + int(cy - 0.5)) makes every horizontal and
# vertical strand alternate strictly over -> under -> over -> under.
_ULZY_CROSSINGS: tuple[tuple[float, float, bool], ...] = tuple(
    (cx, cy, ((int(round(cx - 0.5)) + int(round(cy - 0.5))) % 2 == 0))
    for cx, cy in (
        (1.5, -0.5),
        (1.5, -1.5),
        (0.5, 0.5),
        (0.5, -0.5),
        (0.5, -1.5),
        (-0.5, 1.5),
        (-0.5, 0.5),
        (-0.5, -0.5),
        (-1.5, 1.5),
        (-1.5, 0.5),
    )
)


def ulzy_path(
    scale: float = 1.0,
    corner_radius: float = 0.36,
    rotate_deg: float = -45.0,
) -> StrokePath:
    """Single closed G1-continuous unicursal loop of the 10-crossing Buryat өлзий endless knot.

    At default `rotate_deg=-45.0`, the knot stands upright in its traditional horizontal/vertical
    symmetric diamond-lozenge posture, normalized to span ~[-scale/2, +scale/2].
    """
    loop = _rounded_orthogonal_loop(_ULZY_RAW_VERTICES, corner_radius=corner_radius)
    # Raw diagonal span from (-2.5, -2.5) to (2.5, 2.5) is 5*sqrt(2)
    norm = float(scale) / (5.0 * float(np.sqrt(2.0)))
    return loop.scale(norm).rotate(float(np.radians(rotate_deg)))


def ulzy(
    scale: float = 1.0,
    width: float | None = None,
    corner_radius: float = 0.36,
    rotate_deg: float = -45.0,
    interlace_gap: float = 0.0,
) -> Pattern2D:
    """Өлзий (endless knot) 2D SDF motif.

    When `interlace_gap > 0`, carves authentic alternating over/under weave gaps so each of
    the 10 crossings reads clearly in relief or engraving.
    """
    s = float(scale)
    norm = s / (5.0 * float(np.sqrt(2.0)))
    w = (0.42 * norm) if width is None else float(width)
    ang = float(np.radians(rotate_deg))

    if interlace_gap <= 0.0:
        return Stroke(ulzy_path(scale=s, corner_radius=corner_radius, rotate_deg=rotate_deg), width=w)

    # Build in pre-rotated grid units, carving under-strands at all 10 alternating crossings,
    # then apply uniform scale + rotation.
    w_grid = w / norm
    gap_grid = float(interlace_gap) / norm
    raw_loop = _rounded_orthogonal_loop(_ULZY_RAW_VERTICES, corner_radius=corner_radius)
    base: Pattern2D = Stroke(raw_loop, width=w_grid)

    over_bridges: list[Pattern2D] = []
    under_cuts: list[Pattern2D] = []
    span = 0.5 * w_grid + gap_grid + 0.05
    for cx, cy, over_is_vert in _ULZY_CROSSINGS:
        if over_is_vert:
            over_seg = StrokePath([Line((cx, cy - span), (cx, cy + span))])
            cut_seg = StrokePath([Line((cx - span, cy), (cx + span, cy))])
        else:
            over_seg = StrokePath([Line((cx - span, cy), (cx + span, cy))])
            cut_seg = StrokePath([Line((cx, cy - span), (cx, cy + span))])
        # Cut a clean slot across the under-strand, then restore the uninterrupted over-strand
        under_cuts.append(Stroke(cut_seg, width=w_grid + 2.0 * gap_grid))
        over_bridges.append(Stroke(over_seg, width=w_grid))

    woven = (base - Union2D(under_cuts)) | Union2D(over_bridges)
    return woven.scale(norm).rotate(ang)


# ---------------------------------------------------------------------------
# 4. Бадма (Lotus Petal)
# ---------------------------------------------------------------------------


def lotus_petal_path(height: float = 1.0, width: float = 0.56, tip_radius: float = 0.04) -> StrokePath:
    """Closed G1-continuous ogee lotus petal (бадма) outline, base at y = 0, tip at y = height."""
    H = float(height)
    W = float(width)
    rt = min(max(float(tip_radius), 1e-3 * H), 0.18 * W)
    half_w = 0.5 * W

    # Trace CCW starting at bottom center (0, 0), heading +x:
    # 1. Broad rounded belly out to widest cheek (half_w, 0.36*H) heading +y
    # 2. Ogee S-inflection inward to right shoulder of rounded tip
    # 3. Delicate rounded G1 crown arc across tip at y = H
    # 4. Mirror ogee down to left cheek (-half_w, 0.36*H) heading -y
    # 5. Rounded base back to (0, 0) heading +x
    tip_c = np.array([0.0, H - rt])
    alpha = np.radians(32.0)  # half-angle of ogee tip inflection
    r_shoulder = tip_c + rt * np.array([np.cos(alpha), np.sin(alpha)])
    r_tan = np.array([-np.sin(alpha), np.cos(alpha)])  # CCW tangent onto tip circle
    l_tan = np.array([-np.sin(alpha), -np.cos(alpha)])  # CCW tangent leaving tip circle at pi - alpha

    pb = PathBuilder((0.0, 0.0), heading=0.0)
    pb.biarc_to((half_w, 0.36 * H), end_heading=0.5 * np.pi)
    pb.biarc_to(r_shoulder, end_heading=r_tan)
    pb.arc_turn(np.pi - 2.0 * alpha, radius=rt)
    pb.biarc_to((-half_w, 0.36 * H), end_heading=-0.5 * np.pi)
    return pb.close_g1()


def lotus_petal(
    height: float = 1.0,
    width: float = 0.56,
    stroke_width: float | None = None,
    filled: bool = False,
    inner_rib: bool = False,
) -> Pattern2D:
    """Бадма (lotus petal) 2D SDF motif: filled solid petal or G1 openwork outline."""
    H = float(height)
    W = float(width)
    outer = lotus_petal_path(height=H, width=W)
    if filled:
        return FilledRegion(outer, sample_step=max(0.01 * H, 1e-3))

    sw = (0.08 * W) if stroke_width is None else float(stroke_width)
    pat: Pattern2D = Stroke(outer, width=sw)
    if inner_rib:
        inner = lotus_petal_path(height=0.68 * H, width=0.52 * W).translate(0.0, 0.1 * H)
        pat = pat | Stroke(inner, width=0.7 * sw)
    return pat


# ---------------------------------------------------------------------------
# 5. Legacy `#/.` Grid Adapter (from ulzy3d.grid)
# ---------------------------------------------------------------------------


def from_grid(
    grid: Sequence[str],
    module: float = 1.0,
    corner_radius: float = 0.0,
    centered: bool = True,
) -> Pattern2D:
    """Convert a `#/.` string grid (ulzy3d.grid) into an exact 2D SDF Pattern2D.

    Rows run top -> bottom as in ulzy3d.grid. When `centered=True`, centers the grid on (0, 0);
    otherwise places it on [0, ncols*module] x [0, nrows*module].
    """
    if not grid or len({len(r) for r in grid}) != 1:
        raise ValueError("grid must be a non-empty list of equal-length strings")
    nrows, ncols = len(grid), len(grid[0])
    m = float(module)
    r_fillet = max(0.0, float(corner_radius))
    blocks = rects(grid)
    if not blocks:
        return FunctionalPattern2D(lambda pts: np.full(np.asarray(pts).shape[:-1], np.inf))

    ox = -0.5 * ncols * m if centered else 0.0
    oy = -0.5 * nrows * m if centered else 0.0

    # Precompute box centers and half-extents (shrunk by r_fillet for rounded rectangles)
    centers = []
    halves = []
    for k, h, col, n in blocks:
        x0, x1 = ox + col * m, ox + (col + n) * m
        y0, y1 = oy + (nrows - k - h) * m, oy + (nrows - k) * m
        centers.append([0.5 * (x0 + x1), 0.5 * (y0 + y1)])
        halves.append([max(0.5 * (x1 - x0) - r_fillet, 0.0), max(0.5 * (y1 - y0) - r_fillet, 0.0)])

    c_arr = np.asarray(centers, dtype=float)  # (B, 2)
    h_arr = np.asarray(halves, dtype=float)   # (B, 2)

    def _eval(pts: np.ndarray) -> np.ndarray:
        q = np.asarray(pts, dtype=float)
        # q[..., None, :] - c_arr -> (..., B, 2)
        d = np.abs(q[..., None, :] - c_arr) - h_arr
        outside = np.linalg.norm(np.maximum(d, 0.0), axis=-1)
        inside = np.minimum(np.maximum(d[..., 0], d[..., 1]), 0.0)
        box_sdfs = outside + inside - r_fillet
        return np.min(box_sdfs, axis=-1)

    return FunctionalPattern2D(_eval)
