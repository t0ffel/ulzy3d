"""Openwork link chain with print-in-place hinges and a snap box clasp.

Chain(section) builds a flat bracelet from an ornament section grid
('#' = solid, '.' = cut through, rows top -> bottom). Each link is one
section; the grid cell size MODULE (and so link length and width) is derived
so the closed bracelet fits WRIST with EASE to spare.

Links are joined by print-in-place barrel hinges, flush with the link faces:
the left piece carries two outer knuckles plus a fixed pin, the right piece a
middle knuckle with a clearance hole. The section's first and last columns
must be solid: the knuckles attach there.

Box clasp (all PLA, printed in place with the chain):
  box    -- hinged to the first link; a sleeve open at its end and its
            underside, with a window in each side wall.
  tongue -- hinged to the last link; a fork of two prongs with outward
            barbs. Push it into the box: the prongs flex inward (in the print
            plane, so PLA layers are not loaded) and the barbs click into the
            windows. Release: squeeze both barbs through the windows and pull.
"""
import math

from build123d import (
    Box, Compound, Cylinder, Polygon, Pos, Rot, export_step, export_stl, extrude,
)


def rects(grid):
    """Greedy decomposition of '#' cells into (row, nrows, col, ncols) blocks."""
    runs = {}
    for k, row in enumerate(grid):
        j = 0
        while j < len(row):
            if row[j] == "#":
                n = 0
                while j + n < len(row) and row[j + n] == "#":
                    n += 1
                runs.setdefault(k, []).append((j, n))
                j += n
            else:
                j += 1
    out, used = [], set()
    for k in sorted(runs):
        for run in runs[k]:
            if (k, run) in used:
                continue
            h = 1
            while run in runs.get(k + h, []):
                used.add((k + h, run))
                h += 1
            out.append((k, h, *run))
    return out


class Chain:
    # sizing: MODULE (and so link length) is derived from these, see __init__
    WRIST = 170.0          # mm, wrist circumference (average adult woman ~150-170)
    EASE = 12.0            # mm, slack: largest circle fitting inside the worn ring minus WRIST
    LINKS = 6              # ornament links; clasp (box + tongue) adds about one more
    T = 3.0                # mm, thickness of everything

    # hinge (axis at mid-thickness; knuckles trimmed flush to z = 0..T)
    KNUCKLE_R = 1.9        # mm, knuckle radius before trimming
    EDGE_GAP = 0.4         # mm, clearance between knuckle and neighbouring piece
    AXIAL_GAP = 0.4        # mm, clearance between knuckle segments
    PIN_R = 0.8            # mm, pin radius
    PIN_HOLE_R = 1.05      # mm, print-in-place hole around pin

    # box clasp
    BOX_LEN = 16.0         # mm, box length (chain direction)
    SIDE_WALL = 1.2        # mm, box side walls
    END_WALL = 1.2         # mm, box closed end
    CAV_TOP = 1.9          # mm, cavity height (open underside); roof is CAV_TOP..T
    FIT = 0.2              # mm, clearance tongue <-> cavity (sides and top)
    NECK = 2.0             # mm, full-thickness plate between tongue hinge and tongue
    ROOT = 2.5             # mm, solid tongue before the fork
    PRONG_W = 1.8          # mm, prong width (stiffness of the snap)
    BARB_H = 0.8           # mm, barb height = prong deflection when snapping
    BARB_LEN = 2.5         # mm, barb ramp length
    BARB_Z = (0.5, 1.6)    # mm, barb z-range (window holds it vertically too)
    WIN_Z = (0.4, CAV_TOP) # mm, window z-range in the side walls

    D = KNUCKLE_R + EDGE_GAP             # piece edge -> hinge axis
    SEGMENTS = LINKS + 1                 # rigid pieces around the wrist (clasp ~ one link)
    ZC = T / 2                           # hinge axis height
    CAV_L = BOX_LEN - END_WALL           # cavity length
    TONGUE_T = CAV_TOP - FIT
    TONGUE_L = CAV_L - 0.3
    BARB_X = TONGUE_L - 0.4 - BARB_LEN   # catch face, measured from box mouth when closed
    WIN_X = (BARB_X - 0.15, BARB_X + BARB_LEN + 0.3)

    def __init__(self, section):
        assert len({len(r) for r in section}) == 1, "ragged section grid"
        self.SECTION = section
        self.NROWS = len(section)
        self.NCOLS = len(section[0])
        # closed length = LINKS * (NCOLS * MODULE + 2D) + 4D + NECK + BOX_LEN; solve for MODULE
        self.MODULE = round(
            (self.ring_perimeter(self.WRIST + self.EASE) - self.LINKS * 2 * self.D
             - 4 * self.D - self.NECK - self.BOX_LEN) / (self.LINKS * self.NCOLS),
            2)                                       # mm, grid cell size (stroke and gap width)
        self.L = self.NCOLS * self.MODULE            # link length (chain direction, x)
        self.W = self.NROWS * self.MODULE            # link width (y)
        self.YC = self.W / 2
        self.PITCH = self.L + 2 * self.D
        self.SEG = (self.W - 2 * self.AXIAL_GAP) / 3  # knuckle segment length
        self.CAV_W = self.W - 2 * self.SIDE_WALL     # cavity width
        self.TONGUE_W = self.CAV_W - 2 * self.FIT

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

    def closed_length(self):
        """Circumference when closed: links, the two clasp hinges, neck and box."""
        return self.LINKS * self.PITCH + 2 * self.D + self.NECK + self.BOX_LEN + 2 * self.D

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

    def tile(self):
        """Openwork section: only the ornament strokes, x 0..L, y 0..W, z 0..T."""
        t, m = None, self.MODULE
        for k, h, col, n in rects(self.SECTION):
            y1 = self.W - k * m
            b = self.box(col * m, (col + n) * m, y1 - h * m, y1, 0, self.T)
            t = b if t is None else t + b
        return t

    def link(self, x0):
        return (Pos(x0, 0, 0) * self.tile() + self.outer_knuckles(x0 + self.L)
                + self.middle_knuckle(x0)).clean()

    def clasp_box(self, x1):
        """Box ending at x1 (right edge, hinged to the first link); mouth faces -x."""
        x0, W = x1 - self.BOX_LEN, self.W
        b = self.box(x0, x1, 0, W, 0, self.T)
        b -= self.box(x0 - 1, x0 + self.CAV_L, self.SIDE_WALL, W - self.SIDE_WALL, -1, self.CAV_TOP)
        b -= self.box(x0 + self.WIN_X[0], x0 + self.WIN_X[1], -1, W + 1, *self.WIN_Z)
        return (b + self.outer_knuckles(x1)).clean()

    def barb(self, x_catch, y_edge, side):
        """Ramp barb on a prong edge: vertical catch face at x_catch, ramp toward +x."""
        pts = [(x_catch, y_edge - side * 0.1), (x_catch, y_edge + side * self.BARB_H),
               (x_catch + self.BARB_LEN, y_edge - side * 0.1)]
        b = extrude(Polygon(*pts, align=None), self.BARB_Z[1] - self.BARB_Z[0])  # dir follows winding
        return Pos(0, 0, self.BARB_Z[0] - b.bounding_box().min.Z) * b

    def clasp_tongue(self, x0, barbs=True, squeeze=0.0):
        """Tongue piece starting at x0 (left edge, hinged to the last link).

        squeeze moves each prong (with its barb) inward by that many mm -- a rigid
        approximation of the prongs flexing, used to simulate snapping the clasp.
        """
        YC, TW, TT = self.YC, self.TONGUE_W, self.TONGUE_T
        t = self.box(x0, x0 + self.NECK, 0, self.W, 0, self.T)
        m = x0 + self.NECK  # meets the box mouth when closed
        t += self.box(m - 0.1, m + self.ROOT, YC - TW / 2, YC + TW / 2, 0, TT)
        for side in (+1, -1):
            edge = YC + side * TW / 2
            prong = self.box(m + self.ROOT - 0.01, m + self.TONGUE_L,
                             *sorted((edge, edge - side * self.PRONG_W)), 0, TT)
            if barbs:
                prong += self.barb(m + self.BARB_X, edge, side)
            t += Pos(0, -side * squeeze, 0) * prong
        return (t + self.middle_knuckle(x0)).clean()

    def build(self):
        pieces = [self.clasp_box(-2 * self.D)]
        pieces += [self.link(i * self.PITCH) for i in range(self.LINKS)]
        pieces.append(self.clasp_tongue(self.LINKS * self.PITCH))
        return pieces

    def closed_clasp(self, pieces):
        """Box moved onto the tongue as when the bracelet is closed."""
        box_, tongue = pieces[0], pieces[-1]
        mouth = -2 * self.D - self.BOX_LEN
        return Pos(self.LINKS * self.PITCH + self.NECK - mouth, 0, 0) * box_, tongue

    # -------------------------------------------------------------- CLI

    def main(self, argv=None, name="bracelet", doc=__doc__):
        import argparse

        ap = argparse.ArgumentParser(description=doc.splitlines()[0])
        ap.add_argument("--no-show", action="store_true", help="skip OCP CAD Viewer")
        ap.add_argument("--out", default=name, help="output path stem")
        args = ap.parse_args(argv)

        pieces = self.build()
        chain = Compound(children=pieces)
        export_stl(chain, f"{args.out}.stl", tolerance=0.01, angular_tolerance=0.1)
        export_step(chain, f"{args.out}.step")
        print(f"{len(pieces)} pieces ({self.LINKS} links + box + tongue), "
              f"link {self.L:.1f} x {self.W:.1f} mm, module {self.MODULE} mm, "
              f"closed length {self.closed_length():.0f} mm, "
              f"fits wrist {self.WRIST:.0f} mm with "
              f"{self.inner_fit(self.closed_length()) - self.WRIST:.0f} mm ease")
        if not args.no_show:
            from ocp_vscode import show

            names = ["box"] + [f"link{i}" for i in range(self.LINKS)] + ["tongue"]
            colors = (["sienna"] + [("goldenrod", "darkgoldenrod")[i % 2]
                                    for i in range(self.LINKS)] + ["sienna"])
            show(*pieces, names=names, colors=colors)
