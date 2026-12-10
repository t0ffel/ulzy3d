"""Lay models out on a Bambu Lab P2S plate and write a 3MF for Bambu Studio, or an STL.

Everything here works on plain meshes, so any model can share a plate:

  part   (vertices (n, 3) float, triangles (m, 3) int): one closed piece
  model  list of parts that print together (e.g. one bracelet, or the fidget)

from_shape (build123d) and from_manifold (manifold3d) turn models into meshes.

Each model becomes ONE 3MF object with its parts as separate shells, so its
print-in-place parts (hinges, clasp, wedges) keep their relative positions and
clearances. Only a model whose parts are loose, to be put together by hand,
becomes one object per part. Models are placed side by side along y, GAP apart,
and the group is centred on the plate with its bottom at z = 0; the whole group
is turned 90 deg (or 45 deg) if that is what it takes to fit.
"""
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

import numpy as np

# Bambu Lab P2S build volume, mm
BED_X = 256.0
BED_Y = 256.0
BED_Z = 256.0
MARGIN = 5.0  # mm, keep clear of the plate edge
GAP = 10.0    # mm, between neighbouring models

# Tessellation of build123d shapes, as build123d's Mesher does it: deflection
# relative to edge size, angular deflection in radians
LINEAR_DEFLECTION = 0.01
ANGULAR_DEFLECTION = 0.1
MERGE_DIGITS = 6  # vertices equal to 1e-6 mm are one vertex (build123d TOLERANCE)


# ------------------------------------------------------------------ meshes

def _merged(v, t):
    """Weld coincident vertices, drop triangles that collapse."""
    keys, inverse = np.unique(np.round(v, MERGE_DIGITS), axis=0, return_inverse=True)
    t = inverse.reshape(-1)[t]
    ok = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 2] != t[:, 0])
    return keys.astype(float), t[ok].astype(np.int64)


def from_shape(shape):
    """One closed part from a build123d shape, meshed where the shape is placed."""
    from build123d import Shape
    from OCP.BRep import BRep_Tool
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy
    from OCP.TopLoc import TopLoc_Location

    copy = Shape.cast(BRepBuilderAPI_Copy(shape.wrapped).Shape())  # fresh triangulation
    verts, tris = copy.tessellate(LINEAR_DEFLECTION, ANGULAR_DEFLECTION)
    skipped = sum(BRep_Tool.Triangulation_s(f.wrapped, TopLoc_Location()) is None
                  for f in copy.faces())
    if skipped:
        raise ValueError(f"{skipped} face(s) produced no triangles; the mesh would be open")
    v = np.array([(p.X, p.Y, p.Z) for p in verts], float).reshape(-1, 3)
    return _merged(v, np.array(tris, np.int64).reshape(-1, 3))


def from_manifold(m):
    """One closed part from a manifold3d Manifold."""
    mesh = m.to_mesh()
    return (np.asarray(mesh.vert_properties[:, :3], float),
            np.asarray(mesh.tri_verts, np.int64))


def to_manifold(part):
    """A part as a manifold3d Manifold. Raises if it is no solid."""
    from manifold3d import Manifold, Mesh64

    check_closed(part)
    if volume(part) <= 0:
        raise ValueError("mesh is inside out or empty")
    v, t = part
    return Manifold(Mesh64(np.asarray(v, np.float64), np.asarray(t, np.uint64)))


def check_closed(part):
    """Raise unless every edge is shared by exactly two consistently wound triangles."""
    v, t = part
    a = np.concatenate([t[:, 0], t[:, 1], t[:, 2]]).astype(np.int64)
    b = np.concatenate([t[:, 1], t[:, 2], t[:, 0]]).astype(np.int64)
    n = len(v)
    fwd, back = a * n + b, b * n + a  # directed edge a->b and its reverse, as one int
    if len(np.unique(fwd)) != len(fwd) or not np.isin(back, fwd).all():
        raise ValueError("mesh is open or not manifold")


def volume(part):
    v, t = part
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6)


def centre_of_mass(part):
    v, t = part
    a, b, c = v[t].transpose(1, 0, 2)
    w = np.einsum("ij,ij->i", a, np.cross(b, c))
    return ((a + b + c) / 4 * w[:, None]).sum(0) / w.sum()


# ------------------------------------------------------------------ layout

def bbox(model):
    v = np.vstack([v for v, _ in model])
    return v.min(0), v.max(0)


def size(model):
    lo, hi = bbox(model)
    return tuple(hi - lo)


def moved(model, d):
    return [(v + np.asarray(d, float), t) for v, t in model]


def turned(model, deg):
    """Model turned deg about the z axis (through the origin)."""
    a = np.radians(deg)
    r = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    return [(v @ r.T, t) for v, t in model]


def side_by_side(models, gap=GAP):
    """Stack models along +y, gap apart, left edges aligned at x = 0, bottoms at z = 0."""
    out, y = [], 0.0
    for m in models:
        lo, hi = bbox(m)
        out.append(moved(m, (-lo[0], y - lo[1], -lo[2])))
        y += hi[1] - lo[1] + gap
    return out


def place_on_bed(models):
    """Rotate the group (if needed) to fit, then centre it on the plate at z = 0."""
    for angle in (0, 90, 45):
        group = [turned(m, angle) for m in models] if angle else models
        lo, hi = bbox([p for m in group for p in m])
        sx, sy, sz = hi - lo
        if sx <= BED_X - 2 * MARGIN and sy <= BED_Y - 2 * MARGIN:
            break
    else:
        raise ValueError(f"models do not fit the {BED_X:.0f} x {BED_Y:.0f} mm P2S plate")
    if sz > BED_Z:
        raise ValueError(f"models are {sz:.1f} mm tall, P2S max is {BED_Z:.0f} mm")
    c = (lo + hi) / 2
    d = (BED_X / 2 - c[0], BED_Y / 2 - c[1], -lo[2])
    return [moved(m, d) for m in group]


# ------------------------------------------------------------------ STL

_STL_TRIANGLE = np.dtype([("normal", "<f4", 3), ("corners", "<f4", (3, 3)), ("attr", "<u2")])


def write_stl(model, path):
    """Write a model's parts as separate shells of one binary STL, at the coordinates given."""
    for part in model:
        check_closed(part)
    corners = np.vstack([v[t] for v, t in model])
    n = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    length = np.linalg.norm(n, axis=1, keepdims=True)
    out = np.zeros(len(corners), _STL_TRIANGLE)
    out["normal"] = np.divide(n, length, out=np.zeros_like(n), where=length > 0)
    out["corners"] = corners
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"ulzy3d".ljust(80) + len(out).to_bytes(4, "little") + out.tobytes())


# ------------------------------------------------------------------ 3MF

_CONTENT_TYPES = ('<?xml version="1.0" encoding="UTF-8"?>\n'
                  '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                  '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                  '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
                  '</Types>')
_RELS = ('<?xml version="1.0" encoding="UTF-8"?>\n'
         '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
         '<Relationship Target="/3D/3dmodel.model" Id="rel0" '
         'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')


def _object(oid, name, model):
    verts, tris, off = [], [], 0
    for v, t in model:
        check_closed((v, t))
        verts.append(v)
        tris.append(t + off)
        off += len(v)
    vx = "\n".join(f'<vertex x="{x:.4f}" y="{y:.4f}" z="{z:.4f}"/>' for x, y, z in np.vstack(verts))
    tx = "\n".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in np.vstack(tris))
    return (f'<object id="{oid}" name={quoteattr(name)} type="model"><mesh>'
            f'<vertices>\n{vx}\n</vertices><triangles>\n{tx}\n</triangles></mesh></object>')


def write_3mf(models, path, title="ulzy3d"):
    """Write {name: model} as one 3MF object per name, at the coordinates given."""
    objs = "".join(_object(i, n, m) for i, (n, m) in enumerate(models.items(), 1))
    items = "".join(f'<item objectid="{i}"/>' for i in range(1, len(models) + 1))
    xml = ('<?xml version="1.0" encoding="UTF-8"?>\n'
           '<model unit="millimeter" xml:lang="en-US" '
           'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">'
           f'<metadata name="Title">{escape(title)}</metadata>'
           f'<resources>{objs}</resources><build>{items}</build></model>')
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", _CONTENT_TYPES)
        z.writestr("_rels/.rels", _RELS)
        z.writestr("3D/3dmodel.model", xml)


def export_3mf(models, path, gap=GAP, loose=None):
    """Lay {name: model} out on the plate and write it to a 3MF at path.

    loose: {name: part names} of the models to write as one object per part, 'NAME PART'.
    Returns {name: placed model}.
    """
    placed = dict(zip(models, place_on_bed(side_by_side(list(models.values()), gap))))
    objects = {}
    for name, model in placed.items():
        if name in (loose or {}):
            objects |= {f"{name} {p}": [part] for p, part in zip(loose[name], model, strict=True)}
        else:
            objects[name] = model
    write_3mf(objects, path)
    return placed
