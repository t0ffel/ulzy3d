"""Pictures of models (plate.py's lists of parts): orthographic, z-buffered, flat-shaded.

Plain NumPy, so it needs no display or GPU and runs the same in CI. Neighbouring parts get
different colours, to show what moves against what; they are not filament colours.
"""
from pathlib import Path

import numpy as np
from PIL import Image

PAPER = (246, 243, 236)
COLOURS = [(226, 170, 60), (176, 190, 208), (232, 92, 40)]     # gold, silver, fire
LIGHT = np.array([-0.45, 0.5, 0.74]) / np.linalg.norm([-0.45, 0.5, 0.74])
MARGIN = 0.04           # of the longer side, left free all round
SMOOTH = 2              # drawn this many times larger, then scaled down
CHUNK = 4_000_000       # pixels tested at once: bounds the memory


def view(model):
    """Degrees the camera is tipped back from straight down: a flat model is seen mostly from
    above, an upright one mostly from the side."""
    from .plate import size

    x, y, z = size(model)
    return 72.0 if z > max(x, y) else 35.0


def picture(model, size=1600, tilt=None, colours=COLOURS):
    """The model as an Image, its longer side `size` pixels. Part k has colours[k], repeated."""
    b = np.radians(view(model) if tilt is None else tilt)
    turn = np.array([[1, 0, 0], [0, np.cos(b), np.sin(b)], [0, -np.sin(b), np.cos(b)]])
    tris = np.concatenate([(v @ turn.T)[t] for v, t in model])
    part = np.repeat(np.arange(len(model)), [len(t) for _, t in model])

    lo, hi = tris.min((0, 1)), tris.max((0, 1))
    margin = MARGIN * size * SMOOTH
    scale = (size * SMOOTH - 2 * margin) / (hi - lo)[:2].max()
    w, h = (np.ceil(((hi - lo)[:2] * scale + 2 * margin) / SMOOTH - 1e-6).astype(int) * SMOOTH)

    normal = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    length = np.linalg.norm(normal, axis=1)
    seen = normal[:, 2] > 1e-9 * np.maximum(length, 1e-9)
    tris, part, normal = tris[seen], part[seen], normal[seen] / length[seen, None]

    px = (tris[..., 0] - lo[0]) * scale + margin
    py = (hi[1] - tris[..., 1]) * scale + margin
    nearest = _nearest(px, py, tris[..., 2], w, h)

    shade = 0.35 + 0.7 * np.clip(normal @ LIGHT, 0, None)
    colour = np.asarray(colours, float)[part % len(colours)] * shade[:, None]
    img = np.vstack([colour, PAPER])[nearest]       # -1, nothing there, is the last row
    img = Image.fromarray(img.clip(0, 255).astype(np.uint8).reshape(h, w, 3))
    return img.resize((w // SMOOTH, h // SMOOTH), Image.Resampling.BOX)


def _nearest(px, py, z, w, h):
    """Index of the triangle nearest the camera at each of the w * h pixels, or -1."""
    depth, nearest = np.full(w * h, -np.inf), np.full(w * h, -1)
    # pixels whose centre (+ 0.5) lies in the triangle's bounding box
    x0, y0 = (np.ceil(p.min(1) - 0.5).astype(int) for p in (px, py))
    nx, ny = (np.floor(p.max(1) - 0.5).astype(int) + 1 - p0 for p, p0 in ((px, x0), (py, y0)))
    area = (py[:, 1] - py[:, 2]) * (px[:, 0] - px[:, 2]) + (px[:, 2] - px[:, 1]) * (py[:, 0] - py[:, 2])
    count = np.where(area != 0, nx * ny, 0)
    ids = np.flatnonzero(count)
    chunk = np.cumsum(count[ids]) // CHUNK
    for c in np.unique(chunk):
        some = ids[chunk == c]
        n = count[some]
        i = np.repeat(some, n)
        k = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
        x, y = x0[i] + k % nx[i], y0[i] + k // nx[i]
        dx, dy = x + 0.5 - px[i, 2], y + 0.5 - py[i, 2]
        u = ((py[i, 1] - py[i, 2]) * dx + (px[i, 2] - px[i, 1]) * dy) / area[i]
        v = ((py[i, 2] - py[i, 0]) * dx + (px[i, 0] - px[i, 2]) * dy) / area[i]
        inside = (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6)
        i, u, v, at = i[inside], u[inside], v[inside], (y * w + x)[inside]
        d = u * z[i, 0] + v * z[i, 1] + (1 - u - v) * z[i, 2]
        before = depth[at]
        np.maximum.at(depth, at, d)
        # of triangles equally near, the first one: reversed, so that it is written last
        won = np.flatnonzero((d == depth[at]) & (d > before))[::-1]
        nearest[at[won]] = i[won]
    return nearest


def write_png(model, path, **kw):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    picture(model, **kw).save(path, optimize=True)
