"""Soyombo (flame / sun / moon) print-in-place twist fidget: 12 jointed spiral wedges
clipped by a revolved outer body."""
import zipfile
from functools import cache
from pathlib import Path

import numpy as np
from manifold3d import CrossSection, JoinType, Manifold

from .plate import BED_X, BED_Y

HEIGHT = 56.0       # mm, overall height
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
SEAM_R0 = JOINT_R + HEAD_W / 2 + GAP  # mm, joint's outer edge; plain seams widen past it

# (r, z) control points: moon bowl, rim, groove, sun, flame.
PROFILE = [(14, 0), (17.5, 4), (21.5, 10), (23.5, 16), (24, 20),   # moon bowl -> rim
           (21, 22.5), (16, 24.5),                                  # rim top -> groove
           (19, 29), (20.5, 34),                                    # sun underside -> widest
           (19, 40), (15, 46), (9, 51), (4, 54.5), (0, 56)]         # flame taper -> tip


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


def profile(n: int = 200) -> np.ndarray:
    """Smooth (r, z) outline through PROFILE, resampled to n points by arc length."""
    curve = _catmull_rom(np.array(PROFILE, dtype=float))
    seg = np.linalg.norm(np.diff(curve, axis=0), axis=1)
    u = np.concatenate([[0.0], np.cumsum(seg)])
    s = np.linspace(0.0, u[-1], n)
    pts = np.column_stack([np.interp(s, u, curve[:, 0]), np.interp(s, u, curve[:, 1])])
    pts[0], pts[-1] = curve[0], curve[-1]
    pts[:, 0] = np.maximum(pts[:, 0], 0.0)
    return pts


def body() -> Manifold:
    """The profile revolved about z (solid, includes the axis)."""
    outline = profile()
    poly = np.vstack([[0.0, 0.0], outline, [0.0, HEIGHT]])
    return Manifold.revolve(CrossSection([poly]), 128)


def _sector(k: int) -> np.ndarray:
    """Annular sector HOLE_R..SECTOR_R spanning angles [k, k+1] * 360/N_WEDGES."""
    step = 360 / N_WEDGES
    a = np.radians(np.linspace(k * step, (k + 1) * step, int(np.ceil(SEGMENTS / N_WEDGES)) + 1))
    ring = np.column_stack([np.cos(a), np.sin(a)])
    return np.vstack([SECTOR_R * ring, HOLE_R * ring[::-1]])


def _tongue(k: int) -> CrossSection:
    """Arrowhead tongue on sector k's leading seam, protruding into sector k+1."""
    a = np.radians((k + 1) * 360 / N_WEDGES)
    u = np.array([np.cos(a), np.sin(a)])     # along the seam
    n = np.array([-np.sin(a), np.cos(a)])    # across it, into sector k+1

    def poly(pts):
        return np.array([JOINT_R * u + du * u + dn * n for du, dn in pts])

    neck = poly([(-NECK_W / 2, -0.5), (NECK_W / 2, -0.5),       # starts inside sector k
                 (NECK_W / 2, NECK_L), (-NECK_W / 2, NECK_L)])
    w, s = HEAD_W / 2, NECK_L + HEAD_S
    head = poly([(-w, NECK_L), (w, NECK_L), (w, s), (0, NECK_L + HEAD_L), (-w, s)])
    return CrossSection([neck, head])


def _refine(sec: CrossSection, max_len: float) -> CrossSection:
    """Split every edge longer than max_len (collinear points are kept)."""
    polys = []
    for p in sec.to_polygons():
        out = []
        for a, b in zip(p, np.roll(p, -1, axis=0)):
            m = int(np.ceil(np.linalg.norm(b - a) / max_len))
            out.append(a + (b - a) * (np.arange(m) / m)[:, None])
        polys.append(np.vstack(out))
    return CrossSection(polys)


def _tilt(r: float | np.ndarray) -> float | np.ndarray:
    """1 / cos of a radial seam's tilt from vertical at radius r: a twisted seam leans by
    atan(r * twist), so a horizontal gap g is only g / _tilt(r) across."""
    return np.sqrt(1 + (r * np.radians(TWIST_RATE)) ** 2)


def _seam(deg: float) -> CrossSection:
    """Strip along the radial seam at angle deg beyond SEAM_R0 whose half-width
    GAP/2 * _tilt(r) keeps the twisted seam's true (normal) gap at GAP out to the rim.

    It starts at the shrink width used inside SEAM_R0, so the seam has no step; inside
    SEAM_R0 the tongue crosses the seam, so the strip can't run there.
    """
    a = np.radians(deg)
    u, n = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    r = np.linspace(SEAM_R0, SECTOR_R + 1, 64)[:, None]
    h = GAP / 2 * _tilt(r)
    return CrossSection(np.vstack([r * u - h * n, (r * u + h * n)[::-1]]))  # CCW


def wedge_section(k: int) -> CrossSection:
    """Wedge k's 2D section: cell of an exact partition, shrunk all round by
    GAP/2 * _tilt(SEAM_R0) so every gap inside the joint's outer edge is >= GAP in 3D,
    and the plain radial seams beyond it by more, see _seam.

    Edges are split to MAX_EDGE: a twisted extrusion triangulates each edge's band between
    slices, and a long radial edge bulges ~ length * slice_twist / 4 into the gap.
    """
    step = 360 / N_WEDGES
    cell = (CrossSection(_sector(k)) + _tongue(k)) - _tongue((k - 1) % N_WEDGES)
    sec = cell.offset(-GAP / 2 * _tilt(SEAM_R0), JoinType.Round, quality=SEGMENTS)
    sec = sec - _seam(k * step) - _seam((k + 1) * step)
    return _refine(sec, MAX_EDGE)


def screw(m: Manifold, dz: float) -> Manifold:
    """Screw motion along the wedges' spiral: dz up, dz * TWIST_RATE degrees about z."""
    return m.translate((0, 0, dz)).rotate((0, 0, dz * TWIST_RATE))


@cache
def wedges() -> list[Manifold]:
    """The 12 wedges: each section twisted up the full height, clipped by body()."""
    b = body()
    return [Manifold.extrude(wedge_section(k), HEIGHT, n_divisions=int(HEIGHT * 2),
                             twist_degrees=HEIGHT * TWIST_RATE) ^ b
            for k in range(N_WEDGES)]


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
