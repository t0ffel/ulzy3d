"""Verification suite for ulzy3d.pattern:
  1. Pure-NumPy isolation (zero CAD imports)
  2. G1-continuous strokes, biarcs, splines, and 2D SDF accuracy
  3. All 7 frieze and 17 wallpaper crystallographic groups (closure, invariance, distinctness)
  4. Curved Buryat motifs (ever_ugalz, uulen_khee, ulzy, lotus_petal) & legacy grid bridge
  5. Conformal UV charts (E == G == lambda^2, F == 0, 90-deg angle preservation) & seamless
     3D SDF wrapping onto rings, curved cuffs, and a revolved bowl / ball / spire body
"""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

import ulzy3d.pattern as pat
from ulzy3d.fidget import resample_pieces
from ulzy3d.ornaments import ORNAMENT1_SECTION, ORNAMENT2_SECTION
from ulzy3d.pattern import (
    FRIEZE_GROUPS,
    FRIEZE_ORBIFOLDS,
    WALLPAPER_GROUPS,
    WALLPAPER_ORBIFOLDS,
    Arc,
    CubicBezier,
    CylinderSurface,
    DomedCuffSurface,
    EllipticCuffSurface,
    FilledRegion,
    FriezeGroup,
    Line,
    PathBuilder,
    RevolvedSurface,
    Stroke,
    StrokePath,
    WallpaperGroup,
    biarc,
    deboss_sdf,
    emboss_sdf,
    ever_ugalz,
    ever_ugalz_paths,
    from_grid,
    g1_spline,
    lotus_petal,
    lotus_petal_path,
    ulzy,
    ulzy_path,
    shell_openwork_sdf,
    uulen_khee,
    uulen_khee_paths,
    uulen_scroll_paths,
    wrap_frieze,
    wrap_wallpaper,
)


# ---------------------------------------------------------------------------
# 1. Pure-NumPy Architecture Check
# ---------------------------------------------------------------------------


def test_pattern_subpackage_has_zero_cad_imports():
    pkg_dir = Path(pat.__file__).parent
    forbidden = {"build123d", "manifold3d", "OCP"}
    py_files = list(pkg_dir.glob("*.py"))
    assert len(py_files) >= 5
    for path in py_files:
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = {node.module.split(".")[0]}
            else:
                continue
            assert not (names & forbidden), f"{path.name} imports forbidden CAD module: {names & forbidden}"


# ---------------------------------------------------------------------------
# 2. G1 Strokes, Biarcs, Beziers, and 2D SDFs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sweep", [0.4, -1.1, np.pi, -np.pi, 1.45 * np.pi, -1.6 * np.pi])
def test_arc_exact_distance_minor_semicircle_and_reflex(sweep):
    arc = Arc.from_center((1.2, -0.7), radius=2.3, theta0=0.35, sweep=sweep)
    rng = np.random.default_rng(42)
    pts = rng.uniform(-5.0, 5.0, size=(400, 2))
    # Include exact circle center where all arc points are equidistant
    pts[0] = [1.2, -0.7]

    d_exact, t_exact = arc.distance_and_param(pts)
    dense = arc.eval(np.linspace(0.0, 1.0, 20001))
    d_ref = np.min(np.linalg.norm(pts[:, None, :] - dense[None, :, :], axis=-1), axis=-1)
    assert np.allclose(d_exact, d_ref, atol=1e-6)
    assert np.all((t_exact >= 0.0) & (t_exact <= 1.0))

    # Reflection & rotation transform preserves exact distances
    refl = np.array([[-1.0, 0.0], [0.0, 1.0]])
    off = np.array([0.5, -1.3])
    arc_r = arc.transform(refl, off)
    d_r, _ = arc_r.distance_and_param(pts @ refl.T + off)
    assert np.allclose(d_r, d_exact, atol=1e-12)


def test_cubic_bezier_newton_distance_precision():
    bez = CubicBezier((0.0, 0.0), (1.0, 2.5), (2.2, -1.8), (3.5, 0.4))
    rng = np.random.default_rng(7)
    pts = rng.uniform(-1.0, 4.5, size=(250, 2))
    d, t = bez.distance_and_param(pts)
    dense = bez.eval(np.linspace(0.0, 1.0, 25001))
    d_ref = np.min(np.linalg.norm(pts[:, None, :] - dense[None, :, :], axis=-1), axis=-1)
    assert np.allclose(d, d_ref, atol=1e-6)
    assert np.all(d <= d_ref + 1e-12)
    assert np.all((t >= 0.0) & (t <= 1.0))


@pytest.mark.parametrize(
    "p0,t0,p1,t1",
    [
        ((0, 0), (1, 0), (2, 1), (0, 1)),               # standard turn
        ((0, 0), (1, 0), (3, 0), (1, 0)),               # collinear line
        ((0, 0), (0, 1), (2, 0), (0, -1)),              # single semicircle
        ((0, 0), (1, 0), (2, 1.5), (1, 0)),             # parallel S-curve
        ((0, 0), (0, 1), (2, 0), (0, 1)),               # parallel perpendicular to chord!
        ((0, 0), (-1, 0), (2, 0.4), (-1, 0)),           # parallel opposite to chord!
        ((0, 0), (1, 0.2), (1.7, -1.3), (-0.6, -0.8)),  # general asymmetric inflection
    ],
)
def test_biarc_universal_g1_continuity(p0, t0, p1, t1):
    segs = biarc(p0, t0, p1, t1)
    path = StrokePath(segs, closed=False)
    assert path.is_g1_continuous(pos_tol=1e-10, angle_tol=1e-10)
    u0 = np.asarray(t0, float) / np.linalg.norm(t0)
    u1 = np.asarray(t1, float) / np.linalg.norm(t1)
    assert np.allclose(path.start, p0, atol=1e-12)
    assert np.allclose(path.end, p1, atol=1e-12)
    assert np.allclose(path.segments[0].start_tangent(), u0, atol=1e-10)
    assert np.allclose(path.segments[-1].end_tangent(), u1, atol=1e-10)


@pytest.mark.parametrize("method", ["biarc", "bezier"])
@pytest.mark.parametrize("closed", [False, True])
def test_g1_spline_open_and_closed(method, closed):
    pts = [(0.0, 0.0), (1.2, 0.8), (2.1, -0.4), (1.4, -1.5), (-0.3, -0.9)]
    path = g1_spline(pts, closed=closed, method=method)
    assert path.is_g1_continuous(pos_tol=1e-9, angle_tol=1e-9)
    # Verify all waypoints lie on the curve
    assert np.max(path.distance(np.asarray(pts))) < 1e-9


def test_stroke_taper_filled_region_and_eikonal_gradient():
    # Closed G1 capsule/stadium contour
    stadium = (
        PathBuilder((-1.0, -0.5), heading=0.0)
        .forward(2.0)
        .arc_turn(np.pi, radius=0.5)
        .forward(2.0)
        .arc_turn(np.pi, radius=0.5)
        .build(closed=True)
    )
    assert stadium.is_g1_continuous()
    reg = FilledRegion(stadium)
    assert reg.sdf(np.array([[0.0, 0.0]]))[0] == pytest.approx(-0.5, abs=1e-6)
    assert reg.sdf(np.array([[2.0, 0.0]]))[0] == pytest.approx(0.5, abs=1e-6)

    # Check unit gradient ||grad sdf|| == 1 away from medial axis
    eps = 1e-5
    test_pts = np.array([[0.4, 0.8], [-1.9, 0.3], [0.2, -0.2]])
    dx = (reg.sdf(test_pts + [eps, 0]) - reg.sdf(test_pts - [eps, 0])) / (2 * eps)
    dy = (reg.sdf(test_pts + [0, eps]) - reg.sdf(test_pts - [0, eps])) / (2 * eps)
    assert np.allclose(np.hypot(dx, dy), 1.0, atol=1e-4)

    # Tapered stroke: width linearly interpolates 0.6 -> 0.2 along line (0,0) -> (4,0)
    tapered = Stroke(StrokePath([Line((0.0, 0.0), (4.0, 0.0))]), width=(0.6, 0.2))
    assert tapered.sdf(np.array([[0.0, 0.3]]))[0] == pytest.approx(0.0, abs=1e-9)
    assert tapered.sdf(np.array([[2.0, 0.2]]))[0] == pytest.approx(0.0, abs=1e-9)
    assert tapered.sdf(np.array([[4.0, 0.1]]))[0] == pytest.approx(0.0, abs=1e-9)


# ---------------------------------------------------------------------------
# 3. All 7 Frieze & 17 Wallpaper Symmetry Groups
# ---------------------------------------------------------------------------


def _chiral_seed(scale: float = 1.0):
    """Asymmetric chiral L-hook motif with zero internal symmetries."""
    s = scale
    p = StrokePath([Line((0.07 * s, 0.05 * s), (0.29 * s, 0.08 * s)), Line((0.29 * s, 0.08 * s), (0.24 * s, 0.19 * s))])
    dot = Stroke(StrokePath([Line((0.13 * s, 0.14 * s), (0.14 * s, 0.15 * s))]), width=0.05 * s)
    return Stroke(p, width=(0.045 * s, 0.02 * s)) | dot


@pytest.mark.parametrize("name", FRIEZE_GROUPS)
def test_all_7_frieze_groups_closure_fold_and_sdf_invariance(name):
    fg = FriezeGroup(name, period=2.4)
    assert fg.verify_closure()
    # Orbifold alias round-trips to the exact same group
    assert FriezeGroup(FRIEZE_ORBIFOLDS[name], period=2.4).name == name

    rng = np.random.default_rng(100 + FRIEZE_GROUPS.index(name))
    pts = rng.uniform(-3.0, 3.0, size=(80, 2))
    folded_ref = fg.fold(pts)

    seed = _chiral_seed(1.0)
    tiled = fg.tile(seed, center=(0.2 * 2.4, 0.1))
    sdf_ref = tiled.sdf(pts)

    for g in fg.elements(range(-2, 3)):
        g_pts = g.apply(pts)
        assert np.allclose(fg.fold(g_pts), folded_ref, atol=1e-9)
        assert np.allclose(tiled.sdf(g_pts), sdf_ref, atol=1e-9)


def test_all_7_frieze_groups_are_pairwise_distinct():
    assert len(FRIEZE_GROUPS) == 7
    seed = _chiral_seed(1.2)
    gx, gy = np.meshgrid(np.linspace(-1.2, 2.4, 45), np.linspace(-0.6, 0.6, 25))
    grid = np.stack([gx, gy], axis=-1)
    fields = {name: FriezeGroup(name, period=1.2).tile(seed, center=(0.22, 0.12)).sdf(grid) for name in FRIEZE_GROUPS}

    for i, g1 in enumerate(FRIEZE_GROUPS):
        for g2 in FRIEZE_GROUPS[i + 1 :]:
            diff = np.max(np.abs(fields[g1] - fields[g2]))
            assert diff > 1e-2, f"frieze groups {g1} and {g2} produced indistinguishable patterns"


@pytest.mark.parametrize("name", WALLPAPER_GROUPS)
def test_all_17_wallpaper_groups_closure_fold_area_and_sdf_invariance(name):
    wg = WallpaperGroup(name, a=2.0)
    assert wg.verify_closure()
    assert WallpaperGroup(WALLPAPER_ORBIFOLDS[name], a=2.0).name == name

    rng = np.random.default_rng(200 + WALLPAPER_GROUPS.index(name))
    pts = rng.uniform(-2.5, 2.5, size=(60, 2))
    folded_ref = wg.fold(pts)

    seed = _chiral_seed(0.8)
    c_m = 0.21 * wg.a1 + 0.17 * wg.a2
    tiled = wg.tile(seed.translate(c_m[0], c_m[1]), center=c_m)
    sdf_ref = tiled.sdf(pts)

    for g in wg.elements(range(-1, 2), range(-1, 2)):
        g_pts = g.apply(pts)
        assert np.allclose(wg.fold(g_pts), folded_ref, atol=1e-9)
        assert np.allclose(tiled.sdf(g_pts), sdf_ref, atol=1e-9)

    # Verify fundamental-domain index: a generic point in the unit cell has exactly `wg.order`
    # distinct coset orbit images modulo the lattice Lambda.
    u_test = 0.137 * wg.a1 + 0.293 * wg.a2
    mod_images = []
    b_inv = np.linalg.inv(wg.basis)
    for c in wg.cosets:
        u_frac = np.mod(c.apply(u_test) @ b_inv, 1.0)
        if not any(np.allclose(u_frac, prev, atol=1e-7) for prev in mod_images):
            mod_images.append(u_frac)
    assert len(mod_images) == wg.order


def test_all_17_wallpaper_groups_are_pairwise_distinct():
    assert len(WALLPAPER_GROUPS) == 17
    seed = _chiral_seed(0.9)
    gx, gy = np.meshgrid(np.linspace(-1.5, 1.5, 41), np.linspace(-1.5, 1.5, 41))
    grid = np.stack([gx, gy], axis=-1)

    fields = {}
    for name in WALLPAPER_GROUPS:
        # Use oblique angle 75 for p1/p2 (default), rectangular/square a=1.6, b=1.6 (or b=1.25 where allowed)
        wg = WallpaperGroup(name, a=1.6)
        fields[name] = wg.tile(seed, center=(0.18, 0.11)).sdf(grid)

    for i, g1 in enumerate(WALLPAPER_GROUPS):
        for g2 in WALLPAPER_GROUPS[i + 1 :]:
            diff = np.max(np.abs(fields[g1] - fields[g2]))
            assert diff > 1e-2, f"wallpaper groups {g1} and {g2} produced indistinguishable patterns"


def test_p3m1_vs_p31m_threefold_center_mirror_action():
    """Crystallographic proof test: p3m1 (*333) fixes all three 3-fold centers mod Lambda under
    its reflections, whereas p31m (3*3) swaps the two interior 3-fold centers P1 <-> P2."""
    g_3m1 = WallpaperGroup("p3m1", a=1.0)
    g_31m = WallpaperGroup("p31m", a=1.0)
    b_inv = np.linalg.inv(g_3m1.basis)

    p1 = (g_3m1.a1 + g_3m1.a2) / 3.0
    p2 = 2.0 * (g_3m1.a1 + g_3m1.a2) / 3.0

    def _same_mod_lattice(x, y, basis_inv):
        du = (x - y) @ basis_inv
        return np.allclose(du, np.round(du), atol=1e-9)

    refl_3m1 = [c for c in g_3m1.cosets if np.linalg.det(c.R) < 0]
    refl_31m = [c for c in g_31m.cosets if np.linalg.det(c.R) < 0]

    assert all(_same_mod_lattice(r.apply(p1), p1, b_inv) for r in refl_3m1)
    assert all(_same_mod_lattice(r.apply(p2), p2, b_inv) for r in refl_3m1)
    assert all(_same_mod_lattice(r.apply(p1), p2, b_inv) for r in refl_31m)


# ---------------------------------------------------------------------------
# 4. Buryat Cultural Motifs & Legacy Grid Bridge
# ---------------------------------------------------------------------------


def test_ever_ugalz_g1_continuity_and_bilateral_symmetry():
    for paired in (False, True):
        paths = ever_ugalz_paths(scale=10.0, paired=paired)
        assert len(paths) == (2 if paired else 1)
        assert all(p.is_g1_continuous(pos_tol=1e-8, angle_tol=1e-8) for p in paths)

    motif = ever_ugalz(scale=10.0, paired=True, crown_bud=True)
    pts = np.array([[1.8, 0.5], [2.4, -1.5], [0.0, 2.2], [3.1, 1.9]])
    mirrored = pts * np.array([-1.0, 1.0])
    assert np.allclose(motif.sdf(pts), motif.sdf(mirrored), atol=1e-7)
    assert np.min(motif.sdf(pts)) < 0.0  # hits solid horn / bud


def test_uulen_scroll_g1_paths_and_curls_centred_between_leaning_seams():
    L, A, r0, lean = 20.0, 1.8, 3.0, 0.8
    wave, *curls = uulen_scroll_paths(L, A, (r0, 2.0), lean)
    assert all(p.is_g1_continuous() for p in (wave, *curls))
    assert np.allclose(wave.end - wave.start, (L, 0.0))          # repeats into one ribbon
    for k, (c, side) in enumerate(zip(curls, (-1, 1))):
        u, v = c.start + (0.0, side * r0)                        # centre of the first turn
        assert np.isclose(u - lean * v, (0.25 + 0.5 * k) * L)


def test_uulen_khee_g1_paths_and_seamless_periodic_frieze():
    L = 12.0
    paths = uulen_khee_paths(period=L, amplitude=2.8)
    assert all(p.is_g1_continuous(pos_tol=1e-8, angle_tol=1e-8) for p in paths)

    # Wave starts at (0, -A) and ends at (L, -A) with identical horizontal tangent (+1, 0)
    wave = paths[0]
    assert np.allclose(wave.start + [L, 0.0], wave.end, atol=1e-9)
    assert np.allclose(wave.segments[0].start_tangent(), [1.0, 0.0], atol=1e-9)
    assert np.allclose(wave.segments[-1].end_tangent(), [1.0, 0.0], atol=1e-9)

    band = FriezeGroup("p1", period=L).tile(uulen_khee(period=L, amplitude=2.8), center=(0.5 * L, 0.0))
    # Continuous SDF across period seam x = L
    ys = np.linspace(-3.5, 3.5, 40)
    left = band.sdf(np.column_stack([np.full_like(ys, L - 1e-5), ys]))
    right = band.sdf(np.column_stack([np.full_like(ys, L + 1e-5), ys]))
    assert np.allclose(left, right, atol=1e-4)


def test_ulzy_unicursal_g1_ten_crossings_and_interlace():
    loop = ulzy_path(scale=20.0)
    assert loop.closed
    assert loop.is_g1_continuous(pos_tol=1e-8, angle_tol=1e-8)

    # Count exact self-intersections of the closed unicursal polyline: must be 10!
    poly = loop.sample(max_step=0.25)
    if np.linalg.norm(poly[0] - poly[-1]) > 1e-8:
        poly = np.vstack([poly, poly[:1]])
    n_seg = len(poly) - 1
    crossings = []
    for i in range(n_seg):
        a0, a1 = poly[i], poly[i + 1]
        da = a1 - a0
        for j in range(i + 2, n_seg):
            if i == 0 and j == n_seg - 1:
                continue
            b0, b1 = poly[j], poly[j + 1]
            db = b1 - b0
            denom = da[0] * db[1] - da[1] * db[0]
            if abs(denom) < 1e-10:
                continue
            diff = b0 - a0
            t = (diff[0] * db[1] - diff[1] * db[0]) / denom
            u = (diff[0] * da[1] - diff[1] * da[0]) / denom
            if -1e-7 < t < 1.0 + 1e-7 and -1e-7 < u < 1.0 + 1e-7:
                pt = a0 + t * da
                if not any(np.linalg.norm(pt - c) < 0.2 for c in crossings):
                    crossings.append(pt)
    assert len(crossings) == 10, f"expected 10 Shrivatsa crossings, got {len(crossings)}"

    # Planar ulzy has full D2 (horizontal + vertical) mirror symmetry
    flat_knot = ulzy(scale=20.0, interlace_gap=0.0)
    rng = np.random.default_rng(19)
    q = rng.uniform(-10.0, 10.0, size=(100, 2))
    assert np.allclose(flat_knot.sdf(q), flat_knot.sdf(q * [-1.0, 1.0]), atol=1e-8)
    assert np.allclose(flat_knot.sdf(q), flat_knot.sdf(q * [1.0, -1.0]), atol=1e-8)

    # Interlaced ulzy stays solid right AT every crossing center (the over-strand passes through)
    # while carving positive-SDF weave gaps on the under-strand beside every crossing!
    woven_knot = ulzy(scale=20.0, width=1.1, interlace_gap=0.45)
    c_arr = np.asarray(crossings)
    assert np.all(woven_knot.sdf(c_arr) < -0.4)
    # Sample a small circle around each crossing: flat knot has 4 solid arms, woven has 2 solid + 2 cut
    angles = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
    r_probe = 0.75  # inside [w/2=0.55, w/2+gap=1.0] along the under-strand slot
    for c in c_arr:
        ring = c + r_probe * np.column_stack([np.cos(angles), np.sin(angles)])
        flat_solid = np.sum(flat_knot.sdf(ring) < 0.0)
        woven_solid = np.sum(woven_knot.sdf(ring) < 0.0)
        assert woven_solid < flat_solid, "interlace gap did not carve under-strand at crossing"


def test_lotus_petal_g1_and_filled_interior():
    path = lotus_petal_path(height=10.0, width=5.6)
    assert path.closed
    assert path.is_g1_continuous(pos_tol=1e-8, angle_tol=1e-8)

    filled = lotus_petal(height=10.0, width=5.6, filled=True)
    assert filled.sdf(np.array([[0.0, 4.0]]))[0] < -1.5   # deep inside belly
    assert filled.sdf(np.array([[0.0, -1.0]]))[0] == pytest.approx(1.0, abs=1e-4)
    assert filled.sdf(np.array([[0.0, 11.0]]))[0] == pytest.approx(1.0, abs=1e-4)

    openwork = lotus_petal(height=10.0, width=5.6, filled=False, inner_rib=True)
    # Bilateral symmetry
    q = np.array([[1.4, 3.2], [2.1, 5.5], [0.6, 8.1]])
    assert np.allclose(openwork.sdf(q), openwork.sdf(q * [-1.0, 1.0]), atol=1e-7)


@pytest.mark.parametrize("grid", [ORNAMENT1_SECTION, ORNAMENT2_SECTION])
def test_from_grid_matches_legacy_raster_cells(grid):
    m = 2.0
    pat_grid = from_grid(grid, module=m, centered=False)
    nrows, ncols = len(grid), len(grid[0])
    for r in range(nrows):
        for c in range(ncols):
            cx = (c + 0.5) * m
            cy = (nrows - r - 0.5) * m
            val = pat_grid.sdf(np.array([[cx, cy]]))[0]
            if grid[r][c] == "#":
                assert val <= -0.99, f"solid cell ({r},{c}) had sdf {val}"
            else:
                assert val >= 0.99, f"void cell ({r},{c}) had sdf {val}"


# ---------------------------------------------------------------------------
# 5. Conformal UV Charts & 3D SDF Surface Mapping
# ---------------------------------------------------------------------------


BALL_C = 27.0       # mm, centre height of the spire's ball


def spire_profile(n):
    """(r, z) of a closed body with everything a chart can meet: a flat base, a bowl with a sharp
    overhanging rim, a deep groove, a ball, a waist and a taper to a point."""
    def arc(r, c, a0, a1):
        a = np.radians(np.linspace(a0, a1, 25))
        return np.column_stack([r * np.cos(a), c + r * np.sin(a)])
    bowl, ball = arc(23.0, 15.5, -42, 8), arc(19.0, BALL_C, -42, 71)
    return resample_pieces([np.vstack([[17.0, 0.0], bowl[bowl[:, 1] > 0.5]]),
                            np.array([bowl[-1], (14.0, 8.0), (9.0, 6.0), (9.0, 9.0), ball[0]]),
                            ball, np.array([ball[-1], (4.0, 54.0), (2.5, 62.0), (0.0, 70.0)])], n)


def test_conformal_metric_tensor_on_ring_cuffs_and_spire():
    spire_surf = RevolvedSurface(spire_profile(240), closed_solid=True)
    surfaces_and_samples = [
        (CylinderSurface(radius=10.0, height=8.0), [(0.0, 0.0), (12.3, -2.5), (-25.0, 3.1)]),
        (
            DomedCuffSurface(wrist_radius=30.0, width=20.0, crown_radius=42.0),
            [(0.0, 0.0), (35.0, 6.0), (-50.0, -7.5)],
        ),
        (
            DomedCuffSurface(wrist_radius=30.0, width=18.0, crown_radius=-40.0),  # anticlastic saddle!
            [(0.0, 0.0), (28.0, 5.0), (-42.0, -5.5)],
        ),
        (
            EllipticCuffSurface(rx=33.0, ry=25.0, width=18.0, open_angle_deg=65.0),
            [(0.0, 0.0), (30.0, -5.0), (-45.0, 6.5)],
        ),
        # Sample the spire across bowl, rim, groove, ball, and taper (away from r=0 pole)
        (
            spire_surf,
            [(0.0, 8.0), (25.0, 22.0), (-40.0, 34.0), (15.0, 48.0), (-12.0, 62.0)],
        ),
    ]

    for surf, uv_pts in surfaces_and_samples:
        uv = np.asarray(uv_pts, dtype=float)
        E, F, G = surf.metric_tensor(uv[:, 0], uv[:, 1], eps=1e-5)
        pts_3d = surf.eval(uv[:, 0], uv[:, 1], h=0.0)
        proj = surf.project(pts_3d)

        # Conformal conditions: E == G == scale^2 and F == 0
        assert np.allclose(E, G, rtol=2e-3, atol=1e-4), f"non-conformal E!=G on {type(surf).__name__}: {E} vs {G}"
        assert np.allclose(F, 0.0, atol=2e-3), f"non-orthogonal F!=0 on {type(surf).__name__}: {F}"
        assert np.allclose(np.sqrt(0.5 * (E + G)), proj.scale, rtol=3e-3, atol=1e-3)
        # Roundtrip projection on surface has h == 0 and recovers (u, v)
        assert np.allclose(proj.h, 0.0, atol=1e-4)
        assert np.allclose(proj.u, uv[:, 0], atol=1e-3)
        assert np.allclose(proj.v, uv[:, 1], atol=1e-4)


def test_conformal_angle_preservation_on_spire():
    """Two curves crossing at 90 deg in (u, v) (at +45 and +135 deg) preserve their exact
    90-deg 3D intersection angle on the doubly-curved spire."""
    surf = RevolvedSurface(spire_profile(300), closed_solid=True)
    for v0 in (12.0, 26.0, 38.0, 52.0):  # bowl, groove, ball, taper
        u0 = 18.0
        d = 0.05
        c1 = StrokePath([Line((u0 - d, v0 - d), (u0 + d, v0 + d))])
        c2 = StrokePath([Line((u0 - d, v0 + d), (u0 + d, v0 - d))])
        p1 = surf.map_path(c1, max_step=0.01)
        p2 = surf.map_path(c2, max_step=0.01)
        mid1 = len(p1) // 2
        mid2 = len(p2) // 2
        t1 = p1[mid1 + 1] - p1[mid1 - 1]
        t2 = p2[mid2 + 1] - p2[mid2 - 1]
        cos_ang = np.dot(t1, t2) / (np.linalg.norm(t1) * np.linalg.norm(t2))
        ang_deg = np.degrees(np.arccos(np.clip(cos_ang, -1.0, 1.0)))
        assert ang_deg == pytest.approx(90.0, abs=0.15)


def test_revolved_solid_exact_interior_and_exterior_sdf():
    surf = RevolvedSurface(spire_profile(240), closed_solid=True)
    # Interior points right on the z-axis must be deep inside (h << 0), NOT near 0!
    c = BALL_C
    axis_pts = np.array([[0.0, 0.0, c - 5.0], [0.0, 0.0, c], [0.0, 0.0, c + 5.0]])
    proj_axis = surf.project(axis_pts)
    assert np.all(proj_axis.h <= -10.0)

    # Flat base center (0, 0, 0) lies on the bottom cap (h == 0); below base (0, 0, -3) has h == +3
    assert surf.project(np.array([[0.0, 0.0, 0.0]])).h[0] == pytest.approx(0.0, abs=1e-6)
    assert surf.project(np.array([[5.0, 0.0, -3.0]])).h[0] == pytest.approx(3.0, abs=1e-6)


def test_seamless_360_wrapping_across_branch_cut_on_ring_and_spire():
    # 1. Ring with 8 repeats of uulen_khee cloud band (openwork + emboss)
    ring = CylinderSurface(radius=10.0, height=8.0)
    cloud_ring = wrap_frieze(
        ring, uulen_khee(period=1.0, amplitude=0.22), group="p1", n_repeats=8, motif_period=1.0
    )

    zs = np.linspace(-3.0, 3.0, 25)
    eps_ang = 1e-5
    pts_plus = np.column_stack(
        [10.0 * np.cos(np.full_like(zs, np.pi - eps_ang)), 10.0 * np.sin(np.full_like(zs, np.pi - eps_ang)), zs]
    )
    pts_minus = np.column_stack(
        [10.0 * np.cos(np.full_like(zs, -np.pi + eps_ang)), 10.0 * np.sin(np.full_like(zs, -np.pi + eps_ang)), zs]
    )

    openwork_plus = shell_openwork_sdf(ring, cloud_ring, pts_plus, thickness=1.8, blank_sdf=ring.ring_shell_sdf(pts_plus, 1.8))
    openwork_minus = shell_openwork_sdf(ring, cloud_ring, pts_minus, thickness=1.8, blank_sdf=ring.ring_shell_sdf(pts_minus, 1.8))
    assert np.allclose(openwork_plus, openwork_minus, atol=5e-4)
    # Must contain both solid strokes (< 0) and cut-through voids (> 0)
    ring_circle = np.column_stack([10.0 * np.cos(np.linspace(0, 2 * np.pi, 200)), 10.0 * np.sin(np.linspace(0, 2 * np.pi, 200)), np.zeros(200)])
    ow_vals = shell_openwork_sdf(ring, cloud_ring, ring_circle, thickness=1.8)
    assert np.min(ow_vals) < -0.2 and np.max(ow_vals) > 0.2

    # 2. Revolved spire with 12-fold lotus / horn wallpaper & frieze relief
    spire = RevolvedSurface(spire_profile(240), closed_solid=True)
    horn_frieze = wrap_frieze(
        spire, ever_ugalz(scale=0.8), group="p1m1", n_repeats=12, v_offset=14.0, motif_period=1.0
    )
    knot_wall = wrap_wallpaper(spire, ulzy(scale=0.75), group="cmm", n_repeats_u=12, motif_a=1.0)

    prof = spire.profile[10:-20:12]  # sample radii & heights along bowl, groove, ball, taper
    r_s, z_s = prof[:, 0], prof[:, 1]
    spire_plus = np.column_stack([r_s * np.cos(np.pi - eps_ang), r_s * np.sin(np.pi - eps_ang), z_s])
    spire_minus = np.column_stack([r_s * np.cos(-np.pi + eps_ang), r_s * np.sin(-np.pi + eps_ang), z_s])

    for pat_2d in (horn_frieze, knot_wall):
        emb_p = emboss_sdf(spire, pat_2d, spire_plus, amplitude=0.8, bevel_deg=45.0)
        emb_m = emboss_sdf(spire, pat_2d, spire_minus, amplitude=0.8, bevel_deg=45.0)
        deb_p = deboss_sdf(spire, pat_2d, spire_plus, depth=0.6, bevel_deg=45.0)
        deb_m = deboss_sdf(spire, pat_2d, spire_minus, depth=0.6, bevel_deg=45.0)
        assert np.allclose(emb_p, emb_m, atol=1e-3)
        assert np.allclose(deb_p, deb_m, atol=1e-3)


def test_emboss_deboss_and_curved_cuff_relief_semantics():
    cuff = EllipticCuffSurface(rx=33.0, ry=26.0, width=18.0, open_angle_deg=65.0)
    motif = wrap_frieze(cuff, ulzy(scale=0.82), group="p2mm", n_repeats=7, motif_period=1.0)

    # Probe along an outward normal ray where motif is solid vs where motif is void
    us = np.linspace(-20.0, 20.0, 81)
    pts_mid = cuff.eval(us, np.zeros_like(us), h=0.0)
    d_t, _ = pat.surface_pattern_sdf(cuff, motif, pts_mid)
    u_solid = float(us[np.argmin(d_t)])
    u_void = float(us[np.argmax(d_t)])

    # Direct surface emboss (base h <= 0, 45-deg bevel roof peaks at |d_t| ~ 0.5 mm):
    # probe inside the 45-deg bevelled ridge at h = 0.25, above amplitude = 0.9 at h = 1.2
    p_boss = cuff.eval(u_solid, 0.0, h=0.25)[None, :]
    p_above_boss = cuff.eval(u_solid, 0.0, h=1.2)[None, :]
    p_void_air = cuff.eval(u_void, 0.0, h=0.25)[None, :]

    assert emboss_sdf(cuff, motif, p_boss, amplitude=0.9)[0] < 0.0        # inside raised stroke
    assert emboss_sdf(cuff, motif, p_above_boss, amplitude=0.9)[0] > 0.0  # above relief top
    assert emboss_sdf(cuff, motif, p_void_air, amplitude=0.9)[0] > 0.0    # air outside stroke

    # Test deboss (groove depth = 0.8) at h = -0.25 (inside 45-deg groove) vs h = -1.2 (solid core)
    p_groove = cuff.eval(u_solid, 0.0, h=-0.25)[None, :]
    p_core = cuff.eval(u_solid, 0.0, h=-1.2)[None, :]
    p_unetched = cuff.eval(u_void, 0.0, h=-0.25)[None, :]

    assert deboss_sdf(cuff, motif, p_groove, depth=0.8)[0] > 0.0     # carved away!
    assert deboss_sdf(cuff, motif, p_core, depth=0.8)[0] < 0.0       # solid core below groove
    assert deboss_sdf(cuff, motif, p_unetched, depth=0.8)[0] < 0.0   # uncarved solid beside groove

    # Verify wrist opening gap of EllipticCuffSurface is empty (> 0) in band_sdf
    wrist_gap_pt = np.array([[0.0, -26.0, 0.0]])  # phi = -pi/2, center of 65-deg wrist opening
    assert cuff.band_sdf(wrist_gap_pt, thickness=2.2)[0] > 5.0


# ---------------------------------------------------------------------------
# 6. What ulzy3d.relief builds meshes from: half-widths, meridian, smooth normals
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("width, expected", [
    (3.0, [1.5, 1.5, 1.5]),
    ((2.0, 1.0), [1.0, 0.75, 0.5]),
    (lambda s: 1.0 + s, [0.5, 0.75, 1.0]),
])
def test_stroke_half_width_along_the_path(width, expected):
    stroke = Stroke(StrokePath([Line((0.0, 0.0), (1.0, 0.0))]), width=width)
    hw = stroke.half_width(np.array([0.0, 0.5, 1.0]))
    assert hw.shape == (3,) and np.allclose(hw, expected)


def test_revolved_meridian_is_smooth_where_the_chart_is_faceted():
    R, n = 20.0, 60
    a = np.linspace(-0.7, 0.7, n)
    surf = RevolvedSurface(np.column_stack([R * np.cos(a), R * np.sin(a)]), closed_solid=False)
    v = np.linspace(0.05, 0.95, 5000) * surf.v_range[1]
    r, z, nr, nz = surf.meridian(v)
    assert np.allclose(np.hypot(r, z), R, atol=2e-3)
    assert np.allclose(np.hypot(nr, nz), 1.0)
    assert np.abs(np.arctan2(nz, nr) - np.arctan2(z, r)).max() < 1e-4   # the sphere's own normal

    p = surf.eval(0.3, v)
    smooth, facet = surf.smooth_normal(0.3, v), surf.normal(0.3, v)
    assert np.allclose(smooth, p / np.linalg.norm(p, axis=1, keepdims=True), atol=1e-4)
    jump = lambda m: np.linalg.norm(np.diff(m, axis=0), axis=1).max()
    assert jump(facet) > 0.02 and jump(smooth) < 0.001


def test_smooth_normal_follows_each_surfaces_own_chart():
    cuff = DomedCuffSurface()
    r, z, nr, nz = cuff.meridian(np.array([0.0]))      # v = 0: the cuff's equator
    assert np.allclose((r[0], z[0], nr[0], nz[0]), (cuff.wrist_radius, 0, 1, 0), atol=2e-3)
    for surf in (CylinderSurface(9.0), EllipticCuffSurface(), cuff):
        u, v = np.linspace(-15, 15, 11), np.linspace(-4, 4, 11)
        assert np.allclose(surf.smooth_normal(u, v), surf.normal(u, v), atol=5e-3)
