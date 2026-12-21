"""Flat drawings, each an SVG file beside this one, that can be redrawn without touching code.

A drawing has no size. It is drawn against something, a circle `ring` or a rectangle, `tile` or
`strip`, and that gives its scale. Beside its outline it may have an engraving, to cut into it. Named circles in it, its marks, are places others rely on. What a redrawing
must keep is asked for in code, where a drawing is loaded, and `Drawing.check` sees to it.
How to redraw one: README.md.
"""
import hashlib
import re
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
from manifold3d import CrossSection, JoinType
from numpy.typing import ArrayLike

from ..relief import to_edge, within

FOLDER = Path(__file__).parent      # where the files are
SIDES = 160             # of a full circle, where an arc is read
CUBIC_STEPS = 16        # sides a cubic is read as
TOL = 1e-3              # of the ring's radius or the tile's length: as good as on an edge, or joined
SLICE = 1e-4            # of the tile's length, how much of either end is compared

# edge: on the outline, and on the ring's middle line; inside: inside the outline; circle: about
# the ring's centre, its radius counts
Where = Literal["edge", "inside", "circle"]
Against = Literal["ring", "tile", "strip"]


@dataclass(frozen=True)
class Mark:
    """A circle in a drawing: a place."""
    at: tuple[float, float]
    r: float


@dataclass(frozen=True)
class Drawing:
    """An outline in units of its own, y up, and what a redrawing of it must keep."""
    name: str
    outline: CrossSection
    marks: Mapping[str, Mark] = field(default_factory=dict)     # as drawn
    needs: Mapping[str, Where] = field(default_factory=dict)    # as asked for
    pieces: int | None = 1              # None: any number but 0
    holes: bool = False                 # allowed
    against: Against = "ring"
    tile: tuple[float, float, float, float] | None = None       # x0, y0, x1, y1: it repeats
    strip: tuple[float, float, float, float] | None = None      # the same: half of what is drawn,
                                                                # its left edge the mirror
    engraving: CrossSection | None = None
    engraved: bool = False              # asked for

    # -- what it must keep --------------------------------------------------------------

    def check(self) -> list[str]:
        """What it lost of what it must keep, empty when nothing. Each starts with its name."""
        errs, n = [], len(self.outline.decompose())
        if n != self.pieces and (self.pieces is not None or n == 0):
            errs.append(f"{n} outlines, not {self.pieces or 'any'}")
        if not self.holes and self.outline.num_contour() > n:
            errs.append("a hole in it")
        errs += {"ring": self._check_ring, "tile": self._check_tile,
                 "strip": self._check_strip}[self.against]()
        errs += self._check_engraving()
        errs += [f"a circle {k!r} that nothing asks for" for k in self.marks
                 if k != "ring" and k not in self.needs]
        return [f"{self.name}: {e}" for e in errs]

    def _check_ring(self) -> list[str]:
        ring = self.marks.get("ring")
        missing = [f"no {k}" for k in ("ring", *self.needs) if k not in self.marks]
        if ring is None:
            return missing
        if not ring.r > 0:
            return [*missing, "ring without a radius"]
        return missing + [e for k, where in self.needs.items() if k in self.marks
                          for e in self._misplaced(k, where, ring)]

    def _misplaced(self, k: str, where: Where, ring: Mark) -> list[str]:
        mark, tol = self.marks[k], TOL * ring.r
        if where == "circle":
            centred = np.hypot(*np.subtract(mark.at, ring.at)) <= tol
            return [] if centred and mark.r > 0 else [f"{k} is no circle about the ring's centre"]
        contours = self.outline.to_polygons()
        if not contours:
            return []
        at = np.array([mark.at], float)
        if where == "inside":
            inside = sum(int(within(at, c)[0]) for c in contours) % 2
            return [] if inside else [f"{k} is outside the outline"]
        errs = []
        if (off := min(float(to_edge(at, c)[0]) for c in contours)) > tol:
            errs.append(f"{k} is {off:.3g} units off the outline")
        if abs(mark.at[0] - ring.at[0]) > tol:
            errs.append(f"{k} is off the ring's middle line")
        return errs

    def _check_tile(self) -> list[str]:
        if self.tile is None:
            return ["no tile"]
        x0, y0, x1, y1 = self.tile
        if not (x1 > x0 and y1 > y0):
            return ["tile without a size"]
        long, errs = x1 - x0, []
        tol, w = TOL * long, SLICE * long
        if (self.outline - _box(x0 - tol, y0 - tol, x1 + tol, y1 + tol)).area() > 0:
            errs.append("drawn beyond its tile")
        ends = [self.outline ^ _box(a, y0, a + w, y1) for a in (x0, x1 - w)]
        ends[1] = ends[1].translate((w - long, 0))
        apart = sum((a - b.offset(tol, JoinType.Miter)).area() for a, b in (ends, ends[::-1]))
        if apart > 0.01 * tol * w:
            errs.append("its two ends do not join")
        return errs

    def _check_strip(self) -> list[str]:
        if self.strip is None:
            return ["no strip"]
        x0, y0, x1, y1 = self.strip
        if not (x1 > x0 and y1 > y0):
            return ["strip without a size"]
        tol, left = TOL * (y1 - y0), min(x0, self.outline.bounds()[0])
        beyond = (self.outline - _box(left - tol, y0 - tol, x1 + tol, y1 + tol)).area() > 0
        return ["drawn beyond its strip, elsewhere than over its left edge"] if beyond else []

    def _check_engraving(self) -> list[str]:
        if self.engraving is None:
            return ["no engraving"] if self.engraved else []
        if not self.engraved:
            return ["an engraving that nothing asks for"]
        x0, _, x1, _ = self.outline.bounds()
        out = self.engraving - self.outline.offset(TOL * (x1 - x0), JoinType.Miter)
        return ["engraving outside the outline"] if out.area() > 0 else []

    # -- its use ------------------------------------------------------------------------

    def _mark(self, k: str) -> Mark:
        if k not in self.marks:
            raise ValueError(f"{self.name}: no {k} in the drawing")
        return self.marks[k]

    def place(self, scale: float, at: Sequence[float] = (0, 0)) -> CrossSection:
        """The outline in mm: scaled, then moved."""
        return self.outline.scale((scale, scale)).translate(tuple(at))

    def place_engraving(self, scale: float, at: Sequence[float] = (0, 0)) -> CrossSection:
        """The engraving, where `place` puts the outline."""
        if self.engraving is None:
            raise ValueError(f"{self.name}: no engraving in the drawing")
        return self.engraving.scale((scale, scale)).translate(tuple(at))

    def on_strip(self) -> CrossSection:
        """The outline, for a strip 1 high: x from its left edge, y from its middle."""
        if self.strip is None:
            raise ValueError(f"{self.name}: no strip in the drawing")
        x0, y0, _, y1 = self.strip
        k = 1 / (y1 - y0)
        return self.outline.translate((-x0, -(y0 + y1) / 2)).scale((k, k))

    def spot(self, mark: str, scale: float, at: Sequence[float] = (0, 0)) -> np.ndarray:
        """Where `place` puts a mark."""
        return np.array(self._mark(mark).at) * scale + at

    def on_ring(self, radius: float, size: float = 1.0,
                about: str = "ring") -> tuple[float, tuple[float, float]]:
        """(scale, at) for `place`, the ring at the origin, `radius` mm. `size`: times as drawn
        against it, scaled about the mark `about`, which so stays where it is drawn."""
        ring, a = self._mark("ring"), np.array(self._mark(about).at)
        k = radius / ring.r
        x, y = k * (a - ring.at) - k * size * a
        return k * size, (float(x), float(y))

    def gap(self, mark: str, radius: float) -> float:
        """mm from a ring of `radius` mm to the mark, at any size."""
        ring = self._mark("ring")
        return float(radius / ring.r * np.hypot(*np.subtract(self._mark(mark).at, ring.at))) - radius

    def ground(self) -> tuple[CrossSection, float]:
        """(the tile less the outline, its height), for a tile 1 long: x from 0 to 1, y about 0."""
        if self.tile is None:
            raise ValueError(f"{self.name}: no tile in the drawing")
        x0, y0, x1, y1 = self.tile
        k = 1 / (x1 - x0)
        ground = (_box(*self.tile) - self.outline).translate((-x0, -(y0 + y1) / 2))
        return ground.scale((k, k)), (y1 - y0) * k


def _box(x0, y0, x1, y1) -> CrossSection:
    return CrossSection.square((x1 - x0, y1 - y0)).translate((x0, y0))


# ------------------------------------------------------------------ the loader

SVG = "{http://www.w3.org/2000/svg}"
NOTES = ("title", "desc", "metadata")           # draw nothing
MOVES = ("transform", "clip-path", "mask")      # attributes that change what is drawn


def svg_drawing(path: Path, needs: Mapping[str, Where] = {}, pieces: int | None = 1,
                holes: bool = False, against: Against = "ring", engraved: bool = False) -> Drawing:
    """The drawing in an SVG file: the path with id "outline", the path "engraving" and the
    rectangle "tile" or "strip" if there is one, and circles with other ids, its marks. Layers, notes and an editor's own
    elements are read through. Anything else that draws, or moves what is drawn, raises: half
    read, a drawing would print wrong. What it must keep is not asked here but by its `check`."""
    path = Path(path)
    found: dict[str, object] = {}
    try:
        _read(ET.fromstring(path.read_bytes()), found, root=True)
        contours = _contours(found.pop("outline", ""))
        if not contours:
            raise ValueError("no outline")
        cut = _contours(found.pop("engraving", ""))
    except ET.ParseError as e:
        raise ValueError(f"{path.name}: not XML: {e}") from e
    except ValueError as e:
        raise ValueError(f"{path.name}: {e}") from e
    tile, strip = found.pop("tile", None), found.pop("strip", None)
    return Drawing(path.stem, _even_odd(contours), found, needs, pieces, holes, against, tile, strip,
                   _even_odd(cut) if cut else None, engraved)


def _read(e: ET.Element, found: dict, root: bool = False) -> None:
    """Puts what e and the elements in it draw into `found`, by id; y turned up."""
    if not e.tag.startswith(SVG):
        return                                  # an editor's own
    tag, k = e.tag.removeprefix(SVG), e.get("id")
    if tag in NOTES:
        return
    if moves := [a for a in MOVES if e.get(a)]:
        raise ValueError(f"{moves[0]} on <{tag}>: apply it to the outline in the editor")
    if tag == "g" or tag == "svg" and root:
        for inner in e:
            _read(inner, found)
        return
    if tag == "defs" and not any(i.tag.startswith(SVG) for i in e):
        return

    def number(name) -> float:
        try:
            return float(e.get(name, "0"))
        except ValueError:
            raise ValueError(f"{name}={e.get(name)!r} of {k!r} is no plain number") from None
    if tag == "path":
        if k not in ("outline", "engraving"):
            raise ValueError(f"a path {k!r}: all of a drawing is one path, 'outline', and what is "
                             "cut into it another, 'engraving'")
        what = e.get("d", "")
    elif tag == "rect" and k in ("tile", "strip"):
        x, y, w, h = map(number, ("x", "y", "width", "height"))
        what = (x, -y - h, x + w, -y)
    elif tag == "circle" and k:
        what = Mark((number("cx"), -number("cy")), number("r"))
    else:
        raise ValueError(f"<{tag}> {k or ''}: not read")
    if k in found:
        raise ValueError(f"{k!r} twice")
    found[k] = what


NUMBER = re.compile(r"[\s,]*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)")
FLAG = re.compile(r"[\s,]*([01])")
LETTER = re.compile(r"[\s,]*([A-Za-z])")
TAKES = {"M": 2, "L": 2, "H": 1, "V": 1, "C": 6, "A": 7, "Z": 0}        # numbers


def _contours(d: str) -> list[np.ndarray]:
    """A path's closed contours as points, y up."""
    out, line, at, start = [], [], np.zeros(2), np.zeros(2)
    pos, letter, d = 0, "", d.strip()
    while pos < len(d):
        if m := LETTER.match(d, pos):
            letter, pos = m[1], m.end()
        elif letter in "Zz":                    # or none yet
            raise ValueError("path does not start with M")
        kind, rel = letter.upper(), letter.islower()
        if kind not in TAKES:
            raise ValueError(f"path command {letter}: only lines, cubics and circles' arcs are read")
        args = []
        for i in range(TAKES[kind]):
            m = (FLAG if kind == "A" and i in (3, 4) else NUMBER).match(d, pos)
            if not m:
                raise ValueError(f"path: a number is missing after {letter}, at {d[pos:pos + 12]!r}")
            args.append(float(m[1]))
            pos = m.end()
        if kind == "M":
            if line:
                raise ValueError("outline not closed")
            at = start = np.array(args) + (at if rel else 0)
            line, letter = [at], "l" if rel else "L"
            continue
        if not line:
            if not out:
                raise ValueError("path does not start with M")
            line = [start]                      # after Z it goes on from where that contour began
        base = at if rel else np.zeros(2)
        if kind == "Z":
            out.append(np.array(line) * (1, -1))
            line, at = [], start
            continue
        if kind == "H":
            to = np.array([base[0] + args[0], at[1]])
        elif kind == "V":
            to = np.array([at[0], base[1] + args[0]])
        else:
            to = base + args[-2:]
        if kind == "C":
            t = np.arange(1, CUBIC_STEPS)[:, None] / CUBIC_STEPS
            a, b = base + args[:2], base + args[2:4]
            line += list((1 - t) ** 3 * at + 3 * t * (1 - t) ** 2 * a + 3 * t ** 2 * (1 - t) * b
                         + t ** 3 * to)
        elif kind == "A":
            line += _arc(at, to, *args[:2], *args[3:5])
        line.append(to)
        at = to
    if line:
        raise ValueError("outline not closed")
    return out


def _arc(a: np.ndarray, b: np.ndarray, rx, ry, large, sweep) -> list[np.ndarray]:
    """The points between a and b on a circle's arc, as SVG has it, y down."""
    if not np.isclose(rx, ry, rtol=1e-6):
        raise ValueError(f"an ellipse's arc, {rx:g} x {ry:g}: only circles' are read")
    half = (b - a) / 2
    near = float(np.hypot(*half))
    if near == 0 or rx == 0:
        return []
    r = max(abs(rx), near)                      # too small to reach, it is as large as it must be
    side = 1 if large != sweep else -1
    centre = a + half + side * np.sqrt(r * r - near * near) / near * np.array([-half[1], half[0]])
    from_, to = (np.arctan2(*(p - centre)[::-1]) for p in (a, b))
    turn = (to - from_) % (2 * np.pi)
    if not sweep:
        turn -= 2 * np.pi
    n = max(1, int(np.ceil(abs(turn) * SIDES / (2 * np.pi) - 1e-6)))
    angles = from_ + turn * np.arange(1, n) / n
    return list(centre + r * np.c_[np.cos(angles), np.sin(angles)])


def _even_odd(contours: list[np.ndarray]) -> CrossSection:
    """Editors do not keep a contour's direction, and CrossSection fills by it."""
    out = CrossSection()
    for p in contours:
        x, y = p.T
        area = np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
        c = CrossSection([p if area > 0 else p[::-1]])
        out = (out - c) + (c - out)
    return out


# ------------------------------------------------------------------ what a lock holds

def fingerprint(*items: CrossSection | ArrayLike) -> str:
    """A short hash of shapes and numbers, for a lock: the same on any machine, another if one is
    redrawn. Numbers count to 1e-4 mm, a shape's points from its lowest on, its outlines in order."""
    kept = [_outlines(i) if isinstance(i, CrossSection) else _to_1e4(i) for i in items]
    return hashlib.sha256(repr(kept).encode()).hexdigest()[:12]


def _to_1e4(p: ArrayLike) -> list:
    """To 1e-4 mm. The sum makes one zero of -0.0 and 0.0."""
    return (np.round(np.asarray(p, float), 4) + 0.0).tolist()


def _outlines(section: CrossSection) -> list:
    """The outlines' points, each from its lowest on, in order."""
    out = []
    for p in section.to_polygons():
        q = _to_1e4(p)
        k = q.index(min(q))
        out.append(q[k:] + q[:k])
    return sorted(out)
