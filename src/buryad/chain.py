"""Openwork link chain with print-in-place hinges and a pluggable clasp.

Chain(section) builds a flat bracelet from an ornament section grid
('#' = solid, '.' = cut through, rows top -> bottom). Each of the `links`
links is one section (odd links mirrored left-right if mirror_odd); the grid
cell size MODULE (and so link length and width) is derived so the closed
bracelet fits WRIST with EASE to spare.

Links are joined by print-in-place barrel hinges, flush with the link faces and
recessed into the links' end columns so adjacent motifs share one compact
hinge-divider instead of two divider bars plus an external barrel: the left
piece carries two outer knuckles plus a fixed pin, the right piece a middle
knuckle with a clearance hole. When a framed section's right divider column has
openwork void behind its middle third and is not needed for connectivity, the
knuckle barrel replaces that duplicate column outright; otherwise a HINGE_WALL
vertical bridge is kept behind the clearance pocket.

The two ends close with a pluggable clasp (clasps.py; BoxClasp by default):
Chain(section, clasp=ToggleClasp). The clasp adds a start piece before the
first link and an end piece after the last.

Every piece has its top and bottom outline chamfered (CHAMFER, BED_CHAMFER) for comfort.
"""
import math
from functools import cached_property

from build123d import Box, Cylinder, GeomType, Pos, Rot

from .clasps import BoxClasp
from .grid import col_runs, connected, rects


class Chain:
    # sizing: MODULE (and so link length) is derived from these, see __init__
    WRIST = 170.0          # mm, wrist circumference (average adult woman ~150-170)
    EASE = 12.0            # mm, slack: largest circle fitting inside the worn ring minus WRIST
    LINKS = 6              # default ornament links; the clasp adds about one more
    T = 3.6                # mm, thickness of everything (leaves 0.65 mm knuckle skins)
    CHAMFER = 0.3          # mm, on the top outline of every piece (comfort)
    BED_CHAMFER = 0.2      # mm, on the bottom outline: keeps >= 2 lines of bed contact

    # hinge (axis at mid-thickness; knuckles trimmed flush to z = 0..T, recessed into end columns)
    KNUCKLE_R = 2.35       # mm, knuckle radius before trimming; leaves a 1.2 mm wall beyond
                           # the pin hole, where the pin pulls under wrist tension
    EDGE_GAP = 0.4         # mm, clearance between knuckle and neighbouring piece
    AXIAL_GAP = 0.4        # mm, clearance between knuckle segments
    PIN_R = 0.75           # mm, pin radius
    PIN_HOLE_R = 1.15      # mm, print-in-place hole around pin (0.4 radial: 2 layers above the pin)
    HINGE_WALL = 1.25      # mm, minimum vertical bridge left behind a recessed knuckle pocket

    def __init__(self, section, name="bracelet", links=LINKS, mirror_odd=False, clasp=BoxClasp):
        assert len({len(r) for r in section}) == 1, "ragged section grid"
        self.name = name
        self.LINKS = links
        self.MIRROR_ODD = mirror_odd
        # derived here, not in the class body, so subclass overrides propagate
        self.D = self.KNUCKLE_R + self.EDGE_GAP             # un-recessed edge -> hinge axis
        self.ZC = self.T / 2                                # hinge axis height
        self.clasp = clasp(self)
        self.SEGMENTS = links + self.clasp.SEGMENTS         # rigid pieces around the wrist
        self.SECTION = section
        self.NROWS = len(section)
        self.NCOLS = len(section[0])
        # MODULE (grid cell size: stroke and gap width) is solved so the worn ring
        # leaves EASE around WRIST, accounting for hinges recessed into end columns
        self.MODULE = round(self._solve_module(self.WRIST + self.EASE), 2)
        self.L = self.NCOLS * self.MODULE            # link tile length (chain direction, x)
        self.W = self.NROWS * self.MODULE            # link width (y)
        self.YC = self.W / 2
        self.PITCH = self._link_pitch(self.MODULE)
        self.SEG = (self.W - 2 * self.AXIAL_GAP) / 3  # full-width knuckle segment length
        self.clasp.derive()

    def _end_offsets(self, m, mirror=False):
        """(d_left, d_right): signed distance from a link tile's left/right edge
        to its hinge axis at cell size m. Negative means the axis sits inside the tile."""
        sec = [row[::-1] for row in self.SECTION] if mirror else self.SECTION
        d0 = self.D
        d_left = d0 - max(0.0, min(m - self.HINGE_WALL, d0))
        runs = col_runs([r[-1] for r in sec])
        r0, h = max(runs, key=lambda x: x[1])
        y0_r, y1_r = (self.NROWS - r0 - h) * m, (self.NROWS - r0) * m
        seg = max(0.0, (y1_r - y0_r - 2 * self.AXIAL_GAP) / 3)
        p_lo, p_hi = y0_r + seg, y1_r - seg
        mid_rows = [r for r in range(self.NROWS)
                    if (self.NROWS - r) * m > p_lo + 1e-6 and (self.NROWS - r - 1) * m < p_hi - 1e-6]
        cut = {(r, self.NCOLS - 1) for r in mid_rows}
        absorb_right = (self.NCOLS >= 3 and m >= self.EDGE_GAP + 0.25
                        and all(sec[r][-2] == "." for r in mid_rows)
                        and connected(sec, drop=cut))
        if absorb_right:
            d_right = max(-d0, self.KNUCKLE_R - m)
        else:
            d_right = d0 - max(0.0, min(m - self.HINGE_WALL, d0))
        return d_left, d_right

    def _link_pitch(self, m):
        """Hinge-to-hinge pitch per link at cell size m."""
        dl0, dr0 = self._end_offsets(m, False)
        if not self.MIRROR_ODD:
            return self.NCOLS * m + dl0 + dr0
        dl1, dr1 = self._end_offsets(m, True)
        return self.NCOLS * m + (dl0 + dr0 + dl1 + dr1) / 2

    # ------------------------------------------------------------ sizing

    def ring_sides(self, pitch=None):
        """Hinge-to-hinge length of every rigid piece of the closed ring: the links,
        then the closed clasp (one rigid segment)."""
        assert self.clasp.SEGMENTS == 1, "ring model assumes a one-segment clasp"
        return [self.PITCH if pitch is None else pitch] * self.LINKS + [self.clasp.span()]

    @staticmethod
    def _ring(sides):
        """Worn ring: the hinge axes on one circle (the shape a loose chain takes),
        centred on the origin. Returns the hinge points, side i joining point i to
        point i + 1. A side longer than all the rest together cannot close."""
        big = max(sides)
        if 2 * big >= sum(sides):
            raise ValueError(f"one piece ({big:.1f} mm) longer than all the others")

        def halves(R):  # half-angle each side subtends at the centre
            return [math.asin(min(1.0, s / (2 * R))) for s in sides]

        # centre inside the ring iff the sides close a full turn at R = big / 2;
        # otherwise the longest side's chord passes on the far side of the centre
        inside = sum(halves(big / 2)) >= math.pi
        lo, hi = big / 2, sum(sides)
        for _ in range(100):
            R = (lo + hi) / 2
            h = halves(R)
            # too small a circle: the sides more than close (inside), or the others
            # fall short of the long side's arc (outside)
            small = sum(h) > math.pi if inside else sum(h) < 2 * max(h)
            lo, hi = (R, hi) if small else (lo, R)
        h = halves(R)
        if not inside:
            k = sides.index(big)
            h[k] = math.pi - h[k]
        pts, a = [], 0.0
        for hk in h:
            pts.append((R * math.cos(a), R * math.sin(a)))
            a += 2 * hk
        return pts

    @staticmethod
    def _edges(pts):
        """(unit direction, inward normal, start point) of every side, counter-clockwise."""
        out = []
        for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1]):
            n = math.hypot(x1 - x0, y1 - y0)
            u = ((x1 - x0) / n, (y1 - y0) / n)
            out.append((u, (-u[1], u[0]), (x0, y0)))
        return out

    def inner_fit(self, sides=None):
        """Circumference of the largest circle inside the worn ring (the links are
        flat, so the ring is a polygon; inner faces are T/2 inside the hinge axes).
        The ring is symmetric about the clasp's middle, so that circle's centre lies
        on the clasp's normal through the ring centre."""
        sides = self.ring_sides() if sides is None else sides
        pts = self._ring(sides)
        edges = self._edges(pts)
        axis = edges[-1][1]  # clasp is the last side

        def clearance(x):  # distance from centre + x * axis to the nearest side
            c = (x * axis[0], x * axis[1])
            return min((c[0] - p[0]) * n[0] + (c[1] - p[1]) * n[1] for _, n, p in edges)

        R = math.hypot(*pts[0])
        lo, hi = -R, R
        for _ in range(100):  # clearance is concave in x
            m1, m2 = lo + (hi - lo) / 3, hi - (hi - lo) / 3
            lo, hi = (m1, hi) if clearance(m1) < clearance(m2) else (lo, m2)
        return 2 * math.pi * (clearance((lo + hi) / 2) - self.T / 2)

    def hinge_turns(self):
        """Bend (deg) at every hinge of the worn ring; the hinges beside a clasp
        longer or shorter than a link bend differently from the rest."""
        edges = self._edges(self._ring(self.ring_sides()))
        return [math.degrees(math.atan2(u0[0] * u1[1] - u0[1] * u1[0],
                                        u0[0] * u1[0] + u0[1] * u1[1]))
                for (u0, _, _), (u1, _, _) in zip(edges, edges[1:] + edges[:1])]

    def _solve_module(self, fit):
        """MODULE whose ring has inner_fit == fit (inner_fit grows with MODULE)."""
        lo, hi = 0.01, 50.0
        for _ in range(100):
            m = (lo + hi) / 2
            if self.inner_fit(self.ring_sides(self._link_pitch(m))) < fit:
                lo = m
            else:
                hi = m
        return (lo + hi) / 2

    def hinge_axes(self):
        """x of every hinge axis (piece i <-> i+1 of build()), clasp start -> end, flat."""
        xs, x = [-self.D], -self.D
        for i in range(self.LINKS):
            dl, dr = self._end_offsets(self.MODULE, self.MIRROR_ODD and i % 2 == 1)
            x += dl + self.L + dr
            xs.append(x)
        return xs

    def closed_length(self):
        """Hinge-line circumference when closed: links (each with its hinge) + clasp."""
        return self.LINKS * self.PITCH + self.clasp.span()

    # ---------------------------------------------------------- geometry

    @staticmethod
    def box(x0, x1, y0, y1, z0, z1):
        return Pos((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2) * Box(x1 - x0, y1 - y0, z1 - z0)

    def rod(self, x, y0, y1, r):
        """Cylinder along y at hinge height."""
        return Pos(x, (y0 + y1) / 2, self.ZC) * Rot(90, 0, 0) * Cylinder(r, y1 - y0)

    def knuckle(self, xc, x_edge, y0, y1):
        """Knuckle on axis xc bridged to the piece edge, trimmed flush to z = 0..T."""
        k = self.rod(xc, y0, y1, self.KNUCKLE_R) + self.box(*sorted((xc, x_edge)), y0, y1, 0, self.T)
        return k & self.box(xc - 2 * self.KNUCKLE_R, xc + 2 * self.KNUCKLE_R, y0, y1, 0, self.T)

    def outer_knuckles(self, x_edge):
        """Two outer knuckles on the right edge of a piece, joined by the pin."""
        xc, W, SEG = x_edge + self.D, self.W, self.SEG
        k = self.knuckle(xc, x_edge - 0.1, 0, SEG) + self.knuckle(xc, x_edge - 0.1, W - SEG, W)
        return k + self.rod(xc, 0, W, self.PIN_R)

    def middle_knuckle(self, x_edge):
        """Middle knuckle on the left edge of a piece, with clearance hole."""
        xc, W, SEG, gap = x_edge - self.D, self.W, self.SEG, self.AXIAL_GAP
        k = self.knuckle(xc, x_edge + 0.1, SEG + gap, W - SEG - gap)
        return k - self.rod(xc, -1, W + 1, self.PIN_HOLE_R)

    def tile(self, mirror=False):
        """Openwork section: only the ornament strokes, x 0..L, y 0..W, z 0..T.
        mirror flips the section left-right."""
        m = self.MODULE
        section = [row[::-1] for row in self.SECTION] if mirror else self.SECTION
        boxes = [self.box(col * m, (col + n) * m, self.W - (k + h) * m, self.W - k * m, 0, self.T)
                 for k, h, col, n in rects(section)]
        return boxes[0].fuse(*boxes[1:])  # one boolean, not one per box

    def soften(self, part):
        """Chamfer the edges of a piece's top outline (CHAMFER) and bottom outline
        (BED_CHAMFER, smaller: thin strokes keep their grip on the bed). Only
        removes material, so clearances can only grow.

        Outline edges are picked by where they lie (flat in the z = min or z = max
        plane), not by grouping edge centres, so any edge type in those planes is
        caught. Horizontal edges at intermediate heights (tongue/prong tops, barbs,
        windows) sit inside other pieces when worn and are deliberately left sharp."""
        s = part.solid()
        for top, size in ((True, self.CHAMFER), (False, self.BED_CHAMFER)):
            bb, tol = s.bounding_box(), 1e-4
            z = bb.max.Z if top else bb.min.Z
            edges = [e for e in s.edges() for eb in [e.bounding_box()]
                     if eb.size.Z < tol and abs(eb.min.Z - z) < tol]
            # a knuckle meets top and bottom at an obtuse angle: nothing to soften,
            # and a chamfer there leaves a near-flat lip on the first layer
            round_ = [e for f in s.faces() if f.geom_type == GeomType.CYLINDER
                      for e in f.edges()]
            s = s.chamfer(size, None, [e for e in edges if not any(e.is_same(r) for r in round_)])
        return s

    def pocket(self, xc, side_sign, y0, y1):
        """Rectangular clearance slot around hinge axis xc for a mating knuckle on y0..y1.
        side_sign = +1 clears rightward from xc - D (right end of a piece);
        side_sign = -1 clears leftward from xc + D (left end of a piece)."""
        near = xc - side_sign * self.D
        far = xc + side_sign * (self.D + self.MODULE + 5.0)
        return self.box(*sorted((near, far)), y0, y1, -1, self.T + 1)

    def _right_hinge(self, part, xc, x_inner, col):
        """Recessed outer knuckles + pin on axis xc along the solid runs of right column col."""
        runs = col_runs(col)
        main = max(runs, key=lambda x: x[1])
        m, gap = self.MODULE, self.AXIAL_GAP
        for r0, h in runs:
            y0, y1 = self.W - (r0 + h) * m, self.W - r0 * m
            if (r0, h) == main:
                seg = (y1 - y0 - 2 * gap) / 3
                part -= self.pocket(xc, +1, y0 + seg, y1 - seg)
                part += (self.knuckle(xc, x_inner, y0, y0 + seg)
                         + self.knuckle(xc, x_inner, y1 - seg, y1)
                         + self.rod(xc, y0, y1, self.PIN_R))
            else:
                part += self.knuckle(xc, x_inner, y0, y1)
        return part

    def _left_hinge(self, part, xc, x_inner, col):
        """Recessed middle knuckle + hole on axis xc along the solid runs of left column col."""
        runs = col_runs(col)
        main = max(runs, key=lambda x: x[1])
        m, gap = self.MODULE, self.AXIAL_GAP
        for r0, h in runs:
            y0, y1 = self.W - (r0 + h) * m, self.W - r0 * m
            if (r0, h) == main:
                seg = (y1 - y0 - 2 * gap) / 3
                part -= self.pocket(xc, -1, y0 - gap, y0 + seg + gap)
                part -= self.pocket(xc, -1, y1 - seg - gap, y1 + gap)
                part += self.knuckle(xc, x_inner, y0 + seg + gap, y1 - seg - gap)
                part -= self.rod(xc, y0 - 1, y1 + 1, self.PIN_HOLE_R)
            else:
                part -= self.pocket(xc, -1, y0 - gap, y1 + gap)
        return part

    def link(self, xc_left, mirror=False):
        """One link spanning from left hinge axis xc_left to its right hinge axis."""
        sec = [row[::-1] for row in self.SECTION] if mirror else self.SECTION
        dl, dr = self._end_offsets(self.MODULE, mirror)
        x_tile = xc_left + dl
        xc_right = x_tile + self.L + dr
        p = Pos(x_tile, 0, 0) * self.tile(mirror)
        p = self._left_hinge(p, xc_left, x_tile + self.MODULE, [r[0] for r in sec])
        p = self._right_hinge(p, xc_right, x_tile + self.L - self.MODULE, [r[-1] for r in sec])
        return self.soften(p.clean())

    def build(self):
        """Flat chain: clasp start piece, links, clasp end piece, along +x.

        Built once per chain and cached (a new list each call; transforms such
        as Pos() * piece return new shapes, so callers cannot alter the cache)."""
        return list(self._pieces)

    @cached_property
    def _pieces(self):
        axes = self.hinge_axes()
        pieces = [self.clasp.start(-2 * self.D)]
        pieces += [self.link(axes[i], mirror=self.MIRROR_ODD and i % 2 == 1)
                   for i in range(self.LINKS)]
        pieces.append(self.clasp.end(axes[-1] + self.D))
        return tuple(pieces)

    # ------------------------------------------------------------ report

    def piece_names(self):
        start, end = self.clasp.NAMES
        return [start] + [f"link{i}" for i in range(self.LINKS)] + [end]

    def summary(self):
        return (f"{self.name}: {self.LINKS} links + {self.clasp.LABEL}, "
                f"link {self.L:.1f} x {self.W:.1f} mm, module {self.MODULE} mm, "
                f"closed length {self.closed_length():.0f} mm, fits wrist {self.WRIST:.0f} mm "
                f"with {self.inner_fit() - self.WRIST:.0f} mm ease")
