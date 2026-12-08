"""Openwork link chain with print-in-place hinges and a pluggable clasp.

Chain(section) builds a flat bracelet from an ornament section grid
('#' = solid, '.' = cut through, rows top -> bottom). Each of the `links`
links is one section (odd links mirrored left-right if mirror_odd); the grid
cell size MODULE (and so link length and width) is derived so the closed
bracelet fits WRIST with EASE to spare.

Links are joined by print-in-place barrel hinges, flush with the link faces:
the left piece carries two outer knuckles plus a fixed pin, the right piece a
middle knuckle with a clearance hole. The section's first and last columns
must be solid: the knuckles attach there.

The two ends close with a pluggable clasp (clasps.py; BoxClasp by default):
Chain(section, clasp=ToggleClasp). The clasp adds a start piece before the
first link and an end piece after the last.

Every piece has its top and bottom outline chamfered (CHAMFER) for comfort.
"""
import math

from build123d import Axis, Box, Cylinder, GeomType, Pos, Rot

from .clasps import BoxClasp
from .grid import rects


class Chain:
    # sizing: MODULE (and so link length) is derived from these, see __init__
    WRIST = 170.0          # mm, wrist circumference (average adult woman ~150-170)
    EASE = 12.0            # mm, slack: largest circle fitting inside the worn ring minus WRIST
    LINKS = 6              # default ornament links; the clasp adds about one more
    T = 3.6                # mm, thickness of everything (leaves 0.65 mm knuckle skins)
    CHAMFER = 0.3          # mm, on the top and bottom outline of every piece (comfort)

    # hinge (axis at mid-thickness; knuckles trimmed flush to z = 0..T)
    KNUCKLE_R = 2.35       # mm, knuckle radius before trimming; leaves a 1.2 mm wall beyond
                           # the pin hole, where the pin pulls under wrist tension
    EDGE_GAP = 0.4         # mm, clearance between knuckle and neighbouring piece
    AXIAL_GAP = 0.4        # mm, clearance between knuckle segments
    PIN_R = 0.75           # mm, pin radius
    PIN_HOLE_R = 1.15      # mm, print-in-place hole around pin (0.4 radial: 2 layers above the pin)

    def __init__(self, section, name="bracelet", links=LINKS, mirror_odd=False, clasp=BoxClasp):
        assert len({len(r) for r in section}) == 1, "ragged section grid"
        self.name = name
        self.LINKS = links
        self.MIRROR_ODD = mirror_odd
        # derived here, not in the class body, so subclass overrides propagate
        self.D = self.KNUCKLE_R + self.EDGE_GAP             # piece edge -> hinge axis
        self.ZC = self.T / 2                                # hinge axis height
        self.clasp = clasp(self)
        self.SEGMENTS = links + self.clasp.SEGMENTS         # rigid pieces around the wrist
        self.SECTION = section
        self.NROWS = len(section)
        self.NCOLS = len(section[0])
        # closed length = LINKS * (NCOLS * MODULE + 2D) + clasp span; solve for MODULE
        self.MODULE = round(
            (self.ring_perimeter(self.WRIST + self.EASE) - self.LINKS * 2 * self.D
             - self.clasp.span()) / (self.LINKS * self.NCOLS),
            2)                                       # mm, grid cell size (stroke and gap width)
        self.L = self.NCOLS * self.MODULE            # link length (chain direction, x)
        self.W = self.NROWS * self.MODULE            # link width (y)
        self.YC = self.W / 2
        self.PITCH = self.L + 2 * self.D
        self.SEG = (self.W - 2 * self.AXIAL_GAP) / 3  # knuckle segment length
        self.clasp.derive()

    # ------------------------------------------------------------ sizing

    def ring_perimeter(self, inner_fit):
        """Hinge-axis perimeter of a SEGMENTS-gon whose inner faces touch a circle of
        circumference inner_fit (the links are flat, so the worn ring is a polygon)."""
        apothem = inner_fit / (2 * math.pi) + self.T / 2
        return 2 * self.SEGMENTS * apothem * math.tan(math.pi / self.SEGMENTS)

    def inner_fit(self, perimeter):
        """Inverse of ring_perimeter: circumference of the largest circle inside the ring."""
        apothem = perimeter / (2 * self.SEGMENTS * math.tan(math.pi / self.SEGMENTS))
        return 2 * math.pi * (apothem - self.T / 2)

    def hinge_axes(self):
        """x of every hinge axis (piece i <-> i+1 of build()), clasp start -> end, flat."""
        return [k * self.PITCH - self.D for k in range(self.LINKS + 1)]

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
        t, m = None, self.MODULE
        section = [row[::-1] for row in self.SECTION] if mirror else self.SECTION
        for k, h, col, n in rects(section):
            y1 = self.W - k * m
            b = self.box(col * m, (col + n) * m, y1 - h * m, y1, 0, self.T)
            t = b if t is None else t + b
        return t

    def soften(self, part):
        """Chamfer the straight edges of a piece's top and bottom outline (z = 0 and
        z = max). Only removes material, so clearances can only grow."""
        s = part.solid()
        levels = s.edges().filter_by(GeomType.LINE).group_by(Axis.Z)
        return s.chamfer(self.CHAMFER, None, levels[0] + levels[-1])

    def link(self, x0, mirror=False):
        return self.soften((Pos(x0, 0, 0) * self.tile(mirror) + self.outer_knuckles(x0 + self.L)
                            + self.middle_knuckle(x0)).clean())

    def build(self):
        """Flat chain: clasp start piece, links, clasp end piece, along +x."""
        pieces = [self.clasp.start(-2 * self.D)]
        pieces += [self.link(i * self.PITCH, mirror=self.MIRROR_ODD and i % 2 == 1)
                   for i in range(self.LINKS)]
        pieces.append(self.clasp.end(self.LINKS * self.PITCH))
        return pieces

    # ------------------------------------------------------------ report

    def piece_names(self):
        start, end = self.clasp.NAMES
        return [start] + [f"link{i}" for i in range(self.LINKS)] + [end]

    def summary(self):
        return (f"{self.name}: {self.LINKS} links + {self.clasp.LABEL}, "
                f"link {self.L:.1f} x {self.W:.1f} mm, module {self.MODULE} mm, "
                f"closed length {self.closed_length():.0f} mm, fits wrist {self.WRIST:.0f} mm "
                f"with {self.inner_fit(self.closed_length()) - self.WRIST:.0f} mm ease")
