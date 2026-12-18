"""Printability after slicing: what the slicer actually lays down, checked against the bodies.

printcheck.py reasons about faces before slicing; this module closes the loop. It runs a
headless OrcaSlicer (or Bambu Studio, which it was forked from: same CLI, profiles and G-code
comments) on a P2S 3MF written by plate.py, parses the G-code into beads (centreline segment
plus width), cuts the 3MF's own bodies at the same layer heights and checks every layer:

  fusion     no extrusion joins two bodies. A bead of width w reaches body B iff its
             centreline comes within w/2 of B's slice; a path from inside A crosses A's
             outline on the way, so "joins A and B" is "one continuous extrusion comes
             within w/2 of both outlines", however far apart they are.
             Nor may a bead of A touch a bead of B inside the gap between them.
  dropout    no wall goes missing: every point of every slice outline lies at the edge of a
             wall bead (within COVER_TOL). Unprinted outline is sorted by what it means for
             the part, see Dropout.kind; 'severed' is a stem the slicer left a hole in.
  support    no support extrusion. The stock profile has support off, so also slice with
             SUPPORT_PROBE: the slicer then adds support where it finds it indispensable.

Limits: beads are as wide as the slicer says (no over-extrusion, sag or ooze), and bodies are
compared within a layer, not with the layer below (clearances in z are joints/'s job).

Distances are exact segment-to-segment distances, found through a uniform grid: segments are
cut into pieces no longer than PIECE so that a 3 x 3 cell neighbourhood holds every candidate.
"""
import json
import math
import os
import re
import shutil
import subprocess
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple
from xml.etree import ElementTree

import numpy as np

PIECE = 0.5           # mm, longest piece segments are cut into for the grid
OUTLINE_STEP = 0.1    # mm, sample spacing along body outlines
COVER_TOL = 0.1       # mm, an outline point may sit this far outside the nearest wall bead
STEM_SHARE = 0.1      # an unprinted island carrying this share of an island above is a stem
MIN_CHORD = 0.6       # mm, unprinted outline whose ends are closer than this is a pointed tip
REPORT_REACH = 0.5    # mm, fusion margins beyond this are not tracked (> half a bead)
DEEP = 0.5            # mm, how far past the tolerance unprinted depth is measured
FOLLOW = 1.0          # mm, gaps this close on consecutive layers are the same gap
TIE = 0.01           # mm, re-slice this far above / below when a face lies on the slice plane
WALLS = ("outer wall", "inner wall", "overhang wall")

# Process settings that make the slicer add support, but only to what it calls critical
# regions (sharp tails, i.e. islands starting in mid-air, and cantilevers). Plain auto support
# would also fill under bridges that printcheck rightly lets bridge.
SUPPORT_PROBE = {"enable_support": 1, "support_critical_regions_only": 1,
                 "bridge_no_support": 1}

# The supports a figure with `supported_below` is printed with (the README names them too): tree
# supports as the vortex ball the naslakh ball follows is printed, anywhere, not only from the bed.
TREE_SUPPORT = {"enable_support": 1, "support_type": "tree(auto)", "support_style": "tree_slim",
                "support_threshold_angle": 42, "support_on_build_plate_only": 0,
                "brim_type": "outer_only", "brim_width": 5}

PROFILE = {"machine": "Bambu Lab P2S 0.4 nozzle",
           "process": "0.20mm Standard @BBL P2S",
           "filament": "Bambu PLA Basic @BBL P2S"}


# ------------------------------------------------------------------ G-code

@dataclass
class Toolpaths:
    """Every extruding XY move: segment (x0, y0) -> (x1, y1) of bead width w, in layer
    `layer` (index into `layers`, rows (print_z, height)), feature index into `features`."""
    seg: np.ndarray        # (n, 4) x0 y0 x1 y1
    w: np.ndarray          # (n,)
    layer: np.ndarray      # (n,) int
    feature: np.ndarray    # (n,) int
    layers: np.ndarray     # (L, 2) print_z, layer height
    features: list
    config: dict = field(default_factory=dict)

    def of(self, names):
        """Mask of segments whose feature name (case-insensitive) is in names."""
        idx = [i for i, f in enumerate(self.features) if f.lower() in names]
        return np.isin(self.feature, idx)

    def lengths(self):
        return np.hypot(self.seg[:, 2] - self.seg[:, 0], self.seg[:, 3] - self.seg[:, 1])


_WORD = re.compile(r"([XYZEIJF])(-?\d*\.?\d+)")
_FEATURE = ("; FEATURE:", ";TYPE:")
_LINE_WIDTH = ("; LINE_WIDTH:", ";WIDTH:")
_Z = ("; Z_HEIGHT:", ";Z:")
_HEIGHT = ("; LAYER_HEIGHT:", ";HEIGHT:")
_LAYER = ("; CHANGE_LAYER", ";LAYER_CHANGE")


def _after(line, tags):
    for t in tags:
        if line.startswith(t):
            return line[len(t):].strip()
    return None


def _arc(x0, y0, x1, y1, i, j, cw, step=0.2):
    """Points (excluding the start) along a G2 (cw) / G3 arc from (x0, y0) to (x1, y1)
    about (x0 + i, y0 + j)."""
    cx, cy = x0 + i, y0 + j
    r = math.hypot(i, j)
    a0, a1 = math.atan2(y0 - cy, x0 - cx), math.atan2(y1 - cy, x1 - cx)
    sweep = a1 - a0
    if cw and sweep >= 0:
        sweep -= 2 * math.pi
    elif not cw and sweep <= 0:
        sweep += 2 * math.pi
    n = max(1, int(abs(sweep) * r / step))
    pts = [(cx + r * math.cos(a0 + sweep * k / n), cy + r * math.sin(a0 + sweep * k / n))
           for k in range(1, n)]
    return pts + [(x1, y1)]


def parse_gcode(path):
    """Toolpaths of a Bambu Studio / OrcaSlicer G-code file (G2/G3 arcs
    linearised). Only moves that push filament (dE > 0) count."""
    x = y = 0.0
    e = 0.0
    rel_e = False
    width = 0.0
    feature = -1
    features, fidx = [], {}
    layers = []           # [print_z, height]
    rel_xy = False
    segs, ws, ls, fs = [], [], [], []
    config, in_config = {}, False
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line[0] == ";":
                if in_config:
                    if line.startswith("; CONFIG_BLOCK_END"):
                        in_config = False
                    elif " = " in line:
                        k, v = line[1:].split(" = ", 1)
                        config[k.strip()] = v.strip()
                    continue
                if line.startswith("; CONFIG_BLOCK_START"):
                    in_config = True
                    continue
                if (v := _after(line, _FEATURE)) is not None:
                    if v not in fidx:
                        fidx[v] = len(features)
                        features.append(v)
                    feature = fidx[v]
                elif (v := _after(line, _LINE_WIDTH)) is not None:
                    width = float(v)
                elif _after(line, _LAYER) is not None:
                    layers.append([math.nan, math.nan])
                elif (v := _after(line, _Z)) is not None and layers:
                    layers[-1][0] = float(v)
                elif (v := _after(line, _HEIGHT)) is not None and layers:
                    if math.isnan(layers[-1][1]):   # later ones: bridges, thicker beads
                        layers[-1][1] = float(v)
                continue
            code = line.split(";", 1)[0].strip()
            if not code:
                continue
            op = code.split(None, 1)[0]
            if op == "M83":
                rel_e = True
            elif op == "M82":
                rel_e = False
            elif op in ("G90", "G91"):
                rel_xy = op == "G91"
            elif op == "G92":
                w = dict(_WORD.findall(code))
                if "E" in w:
                    e = float(w["E"])
            elif op in ("G0", "G1", "G2", "G3"):
                w = dict(_WORD.findall(code))
                if rel_xy:
                    nx, ny = x + float(w.get("X", 0)), y + float(w.get("Y", 0))
                else:
                    nx, ny = float(w.get("X", x)), float(w.get("Y", y))
                de = 0.0
                if "E" in w:
                    ev = float(w["E"])
                    de = ev if rel_e else ev - e
                    e = e + ev if rel_e else ev
                if de > 0 and layers and (nx != x or ny != y or op in ("G2", "G3")):
                    if op in ("G2", "G3"):
                        pts = _arc(x, y, nx, ny, float(w.get("I", 0)), float(w.get("J", 0)),
                                   op == "G2")
                    else:
                        pts = [(nx, ny)]
                    px, py = x, y
                    for qx, qy in pts:
                        segs.append((px, py, qx, qy))
                        px, py = qx, qy
                    k = len(pts)
                    ws.extend([width] * k)
                    ls.extend([len(layers) - 1] * k)
                    fs.extend([feature] * k)
                x, y = nx, ny
    lay = np.array(layers, float).reshape(-1, 2)
    # a layer without a height tag sits on the one below it
    for k in range(len(lay)):
        if not np.isfinite(lay[k, 1]):
            lay[k, 1] = lay[k, 0] - (lay[k - 1, 0] if k else 0.0)
    return Toolpaths(np.array(segs, float).reshape(-1, 4), np.array(ws, float),
                     np.array(ls, int), np.array(fs, int), lay, features, config)


# ------------------------------------------------------------------ bodies

@dataclass
class Body:
    name: str
    solid: object   # manifold3d.Manifold


def load_bodies(path):
    """The disjoint bodies of a 3MF written by plate.write_3mf: every closed shell of
    every object, named '<object>/<k>' (k in order of the shell's lowest corner)."""
    from manifold3d import Manifold, Mesh

    ns = {"m": "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"}
    with zipfile.ZipFile(path) as z:
        root = ElementTree.fromstring(z.read("3D/3dmodel.model"))
    bodies = []
    for obj in root.iterfind(".//m:object", ns):
        v = np.array([[float(p.get(a)) for a in "xyz"]
                      for p in obj.iterfind(".//m:vertex", ns)], np.float32)
        t = np.array([[int(p.get(a)) for a in ("v1", "v2", "v3")]
                      for p in obj.iterfind(".//m:triangle", ns)], np.uint32)
        whole = Manifold(Mesh(vert_properties=v, tri_verts=t))
        if whole.is_empty():
            raise ValueError(f"{path}: object {obj.get('name')!r} is no solid ({whole.status()})")
        parts = sorted(whole.decompose(), key=lambda m: tuple(np.round(m.bounding_box()[:3], 3)))
        name = obj.get("name") or f"object{obj.get('id')}"
        bodies += [Body(f"{name}/{k}", m) for k, m in enumerate(parts)]
    return bodies


def _rings(section):
    """Closed outline rings (each (k, 2), first point not repeated) of a CrossSection."""
    return [np.asarray(r, float) for r in section.to_polygons() if len(r) >= 3]


def _edges(rings):
    a = np.vstack([r for r in rings])
    b = np.vstack([np.roll(r, -1, axis=0) for r in rings])
    return a, b


# ------------------------------------------------------------------ geometry

def _pieces(a, b, step=PIECE):
    """Cut segments a->b into pieces no longer than step: (a', b', parent index)."""
    d = b - a
    n = np.maximum(1, np.ceil(np.hypot(d[:, 0], d[:, 1]) / step)).astype(int)
    parent = np.repeat(np.arange(len(a)), n)
    k = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    nn = n[parent][:, None]
    return a[parent] + d[parent] * (k[:, None] / nn), a[parent] + d[parent] * ((k[:, None] + 1) / nn), parent


def _pt_seg(p, a, b):
    ab = b - a
    t = np.einsum("ij,ij->i", p - a, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-18)
    q = a + np.clip(t, 0, 1)[:, None] * ab
    return np.hypot(*(p - q).T)


def _cross(o, a, b):
    return (a[:, 0] - o[:, 0]) * (b[:, 1] - o[:, 1]) - (a[:, 1] - o[:, 1]) * (b[:, 0] - o[:, 0])


def seg_dist(a0, a1, b0, b1):
    """Exact distance between 2D segments a0-a1 and b0-b1, row by row."""
    d = np.minimum(np.minimum(_pt_seg(a0, b0, b1), _pt_seg(a1, b0, b1)),
                   np.minimum(_pt_seg(b0, a0, a1), _pt_seg(b1, a0, a1)))
    d1, d2 = _cross(b0, b1, a0), _cross(b0, b1, a1)
    d3, d4 = _cross(a0, a1, b0), _cross(a0, a1, b1)
    crossing = (d1 * d2 < 0) & (d3 * d4 < 0)
    return np.where(crossing, 0.0, d)


def near_pairs(a0, a1, b0, b1, reach):
    """All (i, j, distance) with segment a_i within reach of segment b_j. Segments must be
    no longer than PIECE (see _pieces); points are zero-length segments."""
    cell = PIECE + reach + 1e-6
    ma, mb = (a0 + a1) / 2, (b0 + b1) / 2
    ka = np.floor(ma / cell).astype(np.int64)
    kb = np.floor(mb / cell).astype(np.int64)
    M = np.int64(1 << 21)
    key_b = kb[:, 0] * M + kb[:, 1]
    order = np.argsort(key_b, kind="stable")
    sorted_b = key_b[order]
    out_i, out_j = [], []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            key = (ka[:, 0] + dx) * M + (ka[:, 1] + dy)
            lo = np.searchsorted(sorted_b, key, "left")
            hi = np.searchsorted(sorted_b, key, "right")
            cnt = hi - lo
            if not cnt.any():
                continue
            i = np.repeat(np.arange(len(a0)), cnt)
            off = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
            out_i.append(i)
            out_j.append(order[np.repeat(lo, cnt) + off])
    if not out_i:
        e = np.zeros(0, int)
        return e, e, np.zeros(0)
    i, j = np.concatenate(out_i), np.concatenate(out_j)
    ha, hb = np.hypot(*(a1 - a0).T) / 2, np.hypot(*(b1 - b0).T) / 2
    close = np.hypot(*(ma[i] - mb[j]).T) <= ha[i] + hb[j] + reach + 1e-9
    i, j = i[close], j[close]
    d = seg_dist(a0[i], a1[i], b0[j], b1[j])
    keep = d <= reach
    return i[keep], j[keep], d[keep]


# ------------------------------------------------------------------ the check

@dataclass
class Fusion:
    layer: int
    z: float
    feature: str
    bodies: tuple
    at: tuple       # (x, y) on the bead's centreline

    def __str__(self):
        return (f"z={self.z:.2f} {self.feature} bead at ({self.at[0]:.2f}, {self.at[1]:.2f}) "
                f"joins {' + '.join(self.bodies)}")


@dataclass
class Dropout:
    layer: int
    z: float
    body: str
    length: float   # mm of outline with no wall over it
    at: tuple       # (x, y) on the outline
    island: float   # mm^2, area of the slice island it belongs to
    depth: float    # mm, farthest the run gets from any wall bead (inf: none in reach)
    kind: str       # gap: part of a printed island's outline; tip: a whole island left out
                    #   with nothing of its body printed over it; start: the same at the
                    #   bottom of a feature that begins in mid-air; severed: a whole island
                    #   left out between printed material below and above (a cut stem)

    def __str__(self):
        what = {"gap": "outline unprinted", "tip": "island left out (tip)",
                "start": "island left out (start in mid-air)",
                "severed": "island left out, stem severed"}[self.kind]
        return (f"z={self.z:.2f} {self.body}: {self.length:.2f} mm {what}, up to "
                f"{self.depth:.2f} mm from a wall, near ({self.at[0]:.2f}, {self.at[1]:.2f}) "
                f"(island {self.island:.2f} mm^2)")


@dataclass
class Report:
    fusions: list
    dropouts: list
    support_mm: float          # mm of support extrusion
    support_layers: list       # print_z of layers holding support
    min_margin: float          # mm, smallest (distance to second body - w/2) over all beads
    bead_margin: float         # mm, smallest space between beads of two different bodies
    support_enabled: bool
    layers: int
    segments: int
    misregistered: float       # mm, how far wall extrusions stick out of the bodies' box
    top_missing: float         # mm, height of the bodies above the last layer

    def severed(self):
        return [d for d in self.dropouts if d.kind == "severed"]

    def lasting_gaps(self, layers=3):
        """Gaps in a body's outline that carry on over at least `layers` layers, each within
        FOLLOW mm of the one below: a missing wall, not a sliver thinner than a bead that
        appears where surfaces cross and is gone (or printable) a layer or two later."""
        out, runs = [], {}      # runs: body -> [(gap, layers so far)] of the previous layer
        for d in self.dropouts:
            if d.kind != "gap":
                continue
            n = 1 + max((m for e, m in runs.get((d.body, d.layer - 1), [])
                         if math.dist(d.at, e.at) <= FOLLOW), default=0)
            runs.setdefault((d.body, d.layer), []).append((d, n))
            if n >= layers:
                out.append(d)
        return out

    def summary(self):
        return (f"{self.layers} layers, {self.segments} extrusion segments; "
                f"{len(self.fusions)} fusing bead(s), min margin {self.min_margin:.3f} mm "
                f"to another body, {self.bead_margin:.3f} mm to its beads; "
                f"{len(self.severed())} severed stem(s), "
                f"{len(self.lasting_gaps())} lasting gap(s) of {len(self.dropouts)} dropouts; support {self.support_mm:.1f} mm "
                f"(generation {'on' if self.support_enabled else 'OFF'})")


def _runs(flags, step):
    """Lengths and start indices of cyclic runs of True in flags (one ring)."""
    if flags.all():
        return [(len(flags) * step, 0)]
    if not flags.any():
        return []
    k = int(np.argmin(flags))                  # start just after a False: no wrap-around
    f = np.roll(flags, -k)
    edges = np.diff(np.concatenate([[0], f.astype(int), [0]]))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    return [((e - s) * step, (s + k) % len(flags)) for s, e in zip(starts, ends)]


def _resample(ring, step):
    """Points every ~step along a closed ring, and the actual spacing."""
    seg = np.roll(ring, -1, axis=0) - ring
    L = np.hypot(seg[:, 0], seg[:, 1])
    total = L.sum()
    n = max(3, int(math.ceil(total / step)))
    s = np.linspace(0, total, n, endpoint=False)
    cum = np.concatenate([[0], np.cumsum(L)])
    k = np.clip(np.searchsorted(cum, s, "right") - 1, 0, len(ring) - 1)
    t = (s - cum[k]) / np.maximum(L[k], 1e-18)
    return ring[k] + seg[k] * t[:, None], total / n


class _Gap(NamedTuple):
    length: float   # mm of outline no wall bead covers
    at: tuple       # (x, y) where it starts
    depth: float    # mm, farthest it gets from the nearest bead edge
    chord: float    # mm between its ends (inf: the whole ring)


@dataclass
class _Island:
    """One connected piece of a body's slice, and what of its outline went unprinted."""
    section: object     # CrossSection
    gaps: list
    bare: bool          # no wall bead touches its outline anywhere
    held: bool = False  # bare, but standing on printed material (maybe via bare islands)


def _uncovered(islands, walls):
    """_Island for each CrossSection. walls: (piece starts, ends, half widths, tolerance)."""
    wa, wb, whalf, tol = walls
    reach = (whalf.max() if len(whalf) else 0.0) + tol + DEEP
    out = []
    for isl in islands:
        gaps, bare = [], True
        for ring in _rings(isl):
            pts, step = _resample(ring, OUTLINE_STEP)
            gap = np.full(len(pts), np.inf)     # outline point -> nearest bead edge
            if len(wa):
                pi, pj, pd = near_pairs(pts, pts, wa, wb, reach)
                np.minimum.at(gap, pi, pd - whalf[pj])
            bare &= bool((gap > tol).all())
            for length, start in _runs(gap > tol, step):
                k = (start + np.arange(int(round(length / step)))) % len(pts)
                chord = math.inf if len(k) == len(pts) else float(np.hypot(*(pts[k[-1]] - pts[k[0]])))
                gaps.append(_Gap(length, tuple(float(c) for c in np.round(pts[start], 3)),
                                 float(gap[k].max()), chord))
        out.append(_Island(isl, gaps, bare and bool(gaps)))
    return out


def _total(found):
    return sum(g.length for i in found for g in i.gaps)


def _overlap(a, b):
    return (a.section ^ b.section).area()


def _left_out(isl, here, above):
    """What an island that got no wall means for its body: 'severed' if printed material
    below and above was joined through it (above: it is at least STEM_SHARE of what holds
    up a printed island), 'start' if it only has printed material above (a feature that
    begins in mid-air, its first layers missing), else 'tip' (nothing stood on it)."""
    for up in above:
        mine = 0.0 if up.bare else _overlap(up, isl)
        if mine > 1e-6 and mine >= STEM_SHARE * sum(_overlap(up, i) for i in here):
            return "severed" if isl.held else "start"
    return "tip"


def check(tp, bodies):
    """Check every layer of toolpaths tp against bodies: a Report."""
    if not len(tp.layers) or not len(tp.seg) or not (tp.w > 0).any():
        raise ValueError("no layers, extrusions or line widths found in the G-code")
    walls = tp.of(WALLS)
    support = np.array([f.lower().startswith("support") for f in tp.features] + [False])[tp.feature]
    fusions, dropouts = [], []
    min_margin = bead_margin = math.inf
    names = [b.name for b in bodies]

    def touch(layer, seg, k1, k2, at):
        """Record a fusion, once per layer, feature and pair of bodies."""
        pair = tuple(names[k] for k in sorted((k1, k2)))
        feature = tp.features[tp.feature[seg]] if tp.feature[seg] >= 0 else "?"
        if (layer, feature, pair) not in seen:
            seen.add((layer, feature, pair))
            fusions.append(Fusion(layer, float(tp.layers[layer, 0]), feature, pair,
                                  tuple(float(c) for c in np.round(at, 3))))

    seen = set()
    printed = {k: {} for k in range(len(bodies))}   # body -> layer -> [_Island]
    # the first layer(s) are shrunk on purpose against elephant's foot
    foot = float(tp.config.get("elefant_foot_compensation", 0) or 0)
    foot_layers = int(float(tp.config.get("elefant_foot_compensation_layers", 1) or 1))

    # registration: wall extrusions must sit inside the bodies' bounding box
    lo = np.min([b.solid.bounding_box()[:2] for b in bodies], axis=0)
    hi = np.max([b.solid.bounding_box()[3:5] for b in bodies], axis=0)
    wp = tp.seg[walls].reshape(-1, 2)
    misreg = float(max(0.0, (lo - wp.min(0)).max(), (wp.max(0) - hi).max())) if len(wp) else math.inf

    # continuous extrusions: a new path starts after every travel move and layer change
    path = np.cumsum(np.concatenate([[False], (tp.seg[1:, :2] != tp.seg[:-1, 2:]).any(1)
                                     | (tp.layer[1:] != tp.layer[:-1])]))

    order = np.argsort(tp.layer, kind="stable")
    bounds = np.searchsorted(tp.layer[order], np.arange(len(tp.layers) + 1))
    for L, (pz, h) in enumerate(tp.layers):
        idx = order[bounds[L]:bounds[L + 1]]
        z = pz - h / 2                         # slicers cut each layer at its middle
        rings, owner, sections = [], [], {}     # outline rings, body index per ring
        for k, b in enumerate(bodies):
            bb = b.solid.bounding_box()
            if not bb[2] < z < bb[5]:
                continue
            sections[k] = b.solid.slice(z).decompose()
            for isl in sections[k]:
                rs = _rings(isl)
                rings += rs
                owner += [k] * len(rs)
        if not rings:
            continue
        ea, eb = _edges(rings)
        eowner = np.repeat(owner, [len(r) for r in rings])
        ea, eb, ep = _pieces(ea, eb)
        eowner = eowner[ep]

        # fusion: extrusions that reach the outlines of two different bodies
        s = tp.seg[idx]
        a, b, parent = _pieces(s[:, :2], s[:, 2:])
        half = tp.w[idx][parent] / 2
        i, j, d = near_pairs(a, b, ea, eb, half.max(initial=0.0) + REPORT_REACH)
        if len(i):
            # per (piece, body): smallest distance
            key = i * len(bodies) + eowner[j]
            uk, inv = np.unique(key, return_inverse=True)
            dmin = np.full(len(uk), np.inf)
            np.minimum.at(dmin, inv, d)
            piece = uk // len(bodies)
            body = uk % len(bodies)
            # bodies each path reaches; two, however far apart, and it joins them
            hit = np.flatnonzero(dmin <= half[piece])
            hit = hit[np.lexsort((body[hit], path[idx[parent[piece[hit]]]]))]
            on = path[idx[parent[piece[hit]]]]
            for q in np.flatnonzero((on[1:] == on[:-1]) & (body[hit][1:] != body[hit][:-1])):
                p = piece[hit[q + 1]]
                touch(L, idx[parent[p]], body[hit[q]], body[hit[q + 1]], a[p])
            # second-nearest body per piece
            o = np.lexsort((dmin, piece))
            piece, body, dmin = piece[o], body[o], dmin[o]
            first = np.concatenate([[True], piece[1:] != piece[:-1]])
            second = np.concatenate([[False], (piece[1:] == piece[:-1]) & first[:-1]])
            if second.any():
                margin = dmin[second] - half[piece[second]]
                min_margin = min(min_margin, float(margin.min()))

                # beads of two bodies touching each other inside the gap. Both are then near
                # both outlines, and each belongs to the body whose outline is nearer.
                own = np.full(len(a), -1)
                own[piece[first]] = body[first]
                g = piece[second]
                g = g[~support[idx[parent[g]]]]
                if len(g):
                    i, j, d = near_pairs(a[g], b[g], a[g], b[g], 2 * half[g].max() + REPORT_REACH)
                    i, j = g[i], g[j]
                    other = own[i] < own[j]
                    i, j, d = i[other], j[other], (d - half[i] - half[j])[other]
                    bead_margin = min(bead_margin, float(d.min(initial=math.inf)))
                    for q in np.flatnonzero(d <= 0):
                        touch(L, idx[parent[i[q]]], own[i[q]], own[j[q]], a[i[q]])

        # dropout: outline points no wall bead covers
        wi = idx[walls[idx]]
        ws = tp.seg[wi]
        wa, wb, wpar = _pieces(ws[:, :2], ws[:, 2:])
        whalf = tp.w[wi][wpar] / 2
        tol = COVER_TOL + (foot if L < foot_layers else 0.0)
        walls_here = (wa, wb, whalf, tol)
        for k in sections:
            found = _uncovered(sections[k], walls_here)
            if any(i.gaps for i in found):
                # a flat face on the slice plane (CAV_TOP = 2.3 with layers cut at 2.3):
                # either side is a valid reading of it, the slicer took one
                for dz in (-TIE, TIE):
                    other = _uncovered(bodies[k].solid.slice(z + dz).decompose(), walls_here)
                    if other and _total(other) < _total(found):
                        found = other
            printed[k][L] = found

    for k, by_layer in printed.items():
        for L, here in by_layer.items():        # bottom up
            for isl in here:
                if isl.bare:
                    isl.held = any((not i.bare or i.held) and _overlap(i, isl) > 1e-6
                                   for i in by_layer.get(L - 1, []))
                    kind = _left_out(isl, here, by_layer.get(L + 1, []))
                    worst = max(isl.gaps, key=lambda g: g.length)
                    lost = [worst._replace(length=sum(g.length for g in isl.gaps))]
                else:
                    kind, lost = "gap", [g for g in isl.gaps if g.chord >= MIN_CHORD]
                dropouts += [Dropout(L, float(tp.layers[L, 0]), names[k], g.length, g.at,
                                     isl.section.area(), g.depth, kind) for g in lost]
    dropouts.sort(key=lambda d: d.layer)

    sup_layers = sorted({float(tp.layers[k, 0]) for k in np.unique(tp.layer[support])})
    return Report(fusions, dropouts, float(tp.lengths()[support].sum()), sup_layers,
                  min_margin, bead_margin, tp.config.get("enable_support", "0") == "1",
                  len(tp.layers), len(tp.seg), misreg,
                  max(b.solid.bounding_box()[5] for b in bodies) - float(tp.layers[-1, 0]))


# ------------------------------------------------------------------ the slicer

_CANDIDATES = [
    "orca-slicer", "OrcaSlicer", "orcaslicer",
    "/opt/OrcaSlicer/AppRun", "/opt/orcaslicer/AppRun",
    "~/.local/opt/orcaslicer/squashfs-root/AppRun",
    "/mnt/c/Program Files/OrcaSlicer/orca-slicer.exe",
    "bambu-studio",     # no OrcaSlicer: its parent does
    "/mnt/c/Program Files/Bambu Studio/bambu-studio.exe",
]


@dataclass
class Slicer:
    exe: Path
    profiles: Path     # .../resources/profiles/BBL

    @property
    def windows(self):
        return self.exe.suffix.lower() == ".exe" and os.name != "nt"

    def _path(self, p):
        """p as the slicer sees it (Windows path when a .exe runs from WSL)."""
        p = str(Path(p).resolve())
        if self.windows:
            return subprocess.run(["wslpath", "-w", p], check=True, capture_output=True,
                                  text=True).stdout.strip()
        return p

    def preset(self, kind, name):
        """System preset `name` of kind machine / process / filament, its whole `inherits`
        chain merged in (the CLI resolves only part of it: a P2S loaded by file keeps the
        200 mm default bed, and the CLI then re-arranges the plate)."""
        p = self.profiles / kind / f"{name}.json"
        if not p.exists():
            raise FileNotFoundError(f"no {kind} profile {p}")
        d = json.loads(p.read_text(encoding="utf-8"))
        parent = d.get("inherits")
        if parent:
            d = {**self.preset(kind, parent), **d}
        return d

    def _flat(self, kind, name, outdir, overrides=None):
        d = {**self.preset(kind, name), **{k: str(v) for k, v in (overrides or {}).items()}}
        d.pop("inherits", None)
        d.update(name=name, **{"from": "system"})
        p = outdir / f"{kind}.json"
        p.write_text(json.dumps(d, indent=1), encoding="utf-8")
        return p

    def slice(self, model, outdir, process=None, timeout=1800):
        """Slice model (a 3MF) for the P2S with PROFILE, process settings overridden by
        `process` (a dict), into outdir, the plate as laid out (no arranging, no
        re-orienting). Returns the G-code path."""
        outdir = Path(outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        for old in [*outdir.glob("*.gcode"), outdir / "result.json"]:
            old.unlink(missing_ok=True)
        files = {k: self._path(self._flat(k, PROFILE[k], outdir, process if k == "process" else None))
                 for k in PROFILE}
        cmd = [str(self.exe), "--slice", "0", "--arrange", "0", "--orient", "0",
               "--load-settings", f"{files['machine']};{files['process']}",
               "--load-filaments", files["filament"],
               "--outputdir", self._path(outdir), self._path(model)]
        run = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                             cwd=outdir)  # it also drops files in its cwd
        result = outdir / "result.json"
        info = json.loads(result.read_text()) if result.exists() else {}
        gcode = sorted(outdir.glob("*.gcode"))
        if run.returncode != 0 or info.get("return_code", 0) != 0 or not gcode:
            raise RuntimeError(f"{self.exe.name} failed ({run.returncode}): "
                               f"{info.get('error_string', '')} {run.stderr[-2000:]}")
        return gcode[0]


def _profiles_near(exe):
    for up in (exe.parent, exe.parent.parent, exe.parent.parent / "share" / "OrcaSlicer"):
        p = up / "resources" / "profiles" / "BBL"
        if (p / "machine").is_dir():
            return p
    return None


def find_slicer(exe=None):
    """A Slicer from exe, $ULZY3D_SLICER, PATH, or the usual install places; None if no
    slicer with Bambu Lab profiles is found. $ULZY3D_SLICER_PROFILES overrides the
    profile directory (the one holding machine/, process/, filament/)."""
    names = [exe] if exe else ([os.environ["ULZY3D_SLICER"]] if os.environ.get("ULZY3D_SLICER")
                               else _CANDIDATES)
    for n in names:
        p = shutil.which(n) or os.path.expanduser(n)
        if not p or not Path(p).is_file():
            continue
        p = Path(p).resolve()
        prof = os.environ.get("ULZY3D_SLICER_PROFILES")
        prof = Path(prof) if prof else _profiles_near(p)
        if prof and (prof / "machine").is_dir():
            return Slicer(p, prof)
    return None


def slice_and_check(model, workdir, slicer=None, process=None):
    """Slice the 3MF model with the stock profile (process: settings to change) into workdir
    and check the result: a Report."""
    slicer = slicer or find_slicer()
    if slicer is None:
        raise FileNotFoundError("no OrcaSlicer / Bambu Studio found; set ULZY3D_SLICER")
    tp = parse_gcode(slicer.slice(model, workdir, process))
    ignored = {k: tp.config.get(k) for k, v in (process or {}).items()
               if tp.config.get(k) != str(v)}
    if ignored:
        raise RuntimeError(f"{slicer.exe.name} did not apply the settings asked for: {ignored}")
    return check(tp, load_bodies(model))
