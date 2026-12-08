"""Openwork link bracelet with ornament #1 (meander band), built with build123d.

Each section of the ornament (one 12x7 motif period, framed by divider bars)
is a separate flat link; the background of the ornament is cut all the way
through. Links are joined by print-in-place barrel hinges, flush with the
link faces: the left piece carries two outer knuckles plus a fixed pin, the
right piece a middle knuckle with a clearance hole.

Box clasp (all PLA, printed in place with the chain):
  box    -- hinged to the first link; a sleeve open at its end and its
            underside, with a window in each side wall.
  tongue -- hinged to the last link; a fork of two prongs with outward
            barbs. Push it into the box: the prongs flex inward (in the print
            plane, so PLA layers are not loaded) and the barbs click into the
            windows. Release: squeeze both barbs through the windows and pull.

Print flat, no supports. Everything is T thick.

Usage: uv run python bracelet1.py [--no-show] [--out STEM]
       -> bracelet1.stl, bracelet1.step, shown in OCP CAD Viewer
Tests: uv run pytest
"""
import math

from ocp_vscode import show
from build123d import (
    Box, Compound, Cylinder, Polygon, Pos, Rot, export_step, export_stl, extrude,
)

# One section, '#' = solid (black in source), '.' = cut through. Rows top -> bottom.
# Column 0 is the divider bar; it is repeated at the right so each link is framed.
MOTIF = [
    "############",
    "#......#....",
    "#.####.#.##.",
    "#.#..#.#..#.",
    "#.##.#.####.",
    "#....#......",
    "############",
]
SECTION = [row + row[0] for row in MOTIF]

# sizing: MODULE (and so link length) is derived from these, see below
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

NROWS = len(SECTION)
NCOLS = len(SECTION[0])
D = KNUCKLE_R + EDGE_GAP             # piece edge -> hinge axis
SEGMENTS = LINKS + 1                 # rigid pieces around the wrist (clasp ~ one link)


def ring_perimeter(inner_fit):
    """Hinge-axis perimeter of a SEGMENTS-gon whose inner faces touch a circle of
    circumference inner_fit (the links are flat, so the worn ring is a polygon)."""
    apothem = inner_fit / (2 * math.pi) + T / 2
    return 2 * SEGMENTS * apothem * math.tan(math.pi / SEGMENTS)


def inner_fit(perimeter):
    """Inverse of ring_perimeter: circumference of the largest circle inside the ring."""
    apothem = perimeter / (2 * SEGMENTS * math.tan(math.pi / SEGMENTS))
    return 2 * math.pi * (apothem - T / 2)


# closed length = LINKS * (NCOLS * MODULE + 2D) + 4D + NECK + BOX_LEN; solve for MODULE
MODULE = round((ring_perimeter(WRIST + EASE) - LINKS * 2 * D - 4 * D - NECK - BOX_LEN)
               / (LINKS * NCOLS), 2)  # mm, grid cell size (stroke and gap width)
L = NCOLS * MODULE                   # link length (chain direction, x)
W = NROWS * MODULE                   # link width (y)
YC = W / 2
PITCH = L + 2 * D
ZC = T / 2                           # hinge axis height
SEG = (W - 2 * AXIAL_GAP) / 3        # knuckle segment length

CAV_W = W - 2 * SIDE_WALL            # cavity width
CAV_L = BOX_LEN - END_WALL           # cavity length
TONGUE_W = CAV_W - 2 * FIT
TONGUE_T = CAV_TOP - FIT
TONGUE_L = CAV_L - 0.3
BARB_X = TONGUE_L - 0.4 - BARB_LEN   # catch face, measured from box mouth when closed
WIN_X = (BARB_X - 0.15, BARB_X + BARB_LEN + 0.3)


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


def box(x0, x1, y0, y1, z0, z1):
    return Pos((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2) * Box(x1 - x0, y1 - y0, z1 - z0)


def rod(x, y0, y1, r):
    """Cylinder along y at hinge height."""
    return Pos(x, (y0 + y1) / 2, ZC) * Rot(90, 0, 0) * Cylinder(r, y1 - y0)


def knuckle(xc, x_edge, y0, y1):
    """Knuckle on axis xc bridged to the piece edge, trimmed flush to z = 0..T."""
    k = rod(xc, y0, y1, KNUCKLE_R) + box(*sorted((xc, x_edge)), y0, y1, 0, T)
    return k & box(xc - 2 * KNUCKLE_R, xc + 2 * KNUCKLE_R, y0, y1, 0, T)


def outer_knuckles(x_edge):
    """Two outer knuckles on the right edge of a piece, joined by the pin."""
    xc = x_edge + D
    k = knuckle(xc, x_edge - 0.1, 0, SEG) + knuckle(xc, x_edge - 0.1, W - SEG, W)
    return k + rod(xc, 0, W, PIN_R)


def middle_knuckle(x_edge):
    """Middle knuckle on the left edge of a piece, with clearance hole."""
    xc = x_edge - D
    k = knuckle(xc, x_edge + 0.1, SEG + AXIAL_GAP, W - SEG - AXIAL_GAP)
    return k - rod(xc, -1, W + 1, PIN_HOLE_R)


def tile(section=SECTION):
    """Openwork section: only the ornament strokes, x 0..L, y 0..W, z 0..T."""
    t = None
    for k, h, col, n in rects(section):
        y1 = W - k * MODULE
        b = box(col * MODULE, (col + n) * MODULE, y1 - h * MODULE, y1, 0, T)
        t = b if t is None else t + b
    return t


def link(x0, section=SECTION):
    return (Pos(x0, 0, 0) * tile(section) + outer_knuckles(x0 + L)
            + middle_knuckle(x0)).clean()


def clasp_box(x1):
    """Box ending at x1 (right edge, hinged to the first link); mouth faces -x."""
    x0 = x1 - BOX_LEN
    b = box(x0, x1, 0, W, 0, T)
    b -= box(x0 - 1, x0 + CAV_L, SIDE_WALL, W - SIDE_WALL, -1, CAV_TOP)
    b -= box(x0 + WIN_X[0], x0 + WIN_X[1], -1, W + 1, *WIN_Z)
    return (b + outer_knuckles(x1)).clean()


def barb(x_catch, y_edge, side):
    """Ramp barb on a prong edge: vertical catch face at x_catch, ramp toward +x."""
    pts = [(x_catch, y_edge - side * 0.1), (x_catch, y_edge + side * BARB_H),
           (x_catch + BARB_LEN, y_edge - side * 0.1)]
    b = extrude(Polygon(*pts, align=None), BARB_Z[1] - BARB_Z[0])  # direction follows winding
    return Pos(0, 0, BARB_Z[0] - b.bounding_box().min.Z) * b


def clasp_tongue(x0, barbs=True, squeeze=0.0):
    """Tongue piece starting at x0 (left edge, hinged to the last link).

    squeeze moves each prong (with its barb) inward by that many mm -- a rigid
    approximation of the prongs flexing, used to simulate snapping the clasp.
    """
    t = box(x0, x0 + NECK, 0, W, 0, T)
    m = x0 + NECK  # meets the box mouth when closed
    t += box(m - 0.1, m + ROOT, YC - TONGUE_W / 2, YC + TONGUE_W / 2, 0, TONGUE_T)
    for side in (+1, -1):
        edge = YC + side * TONGUE_W / 2
        prong = box(m + ROOT - 0.01, m + TONGUE_L, *sorted((edge, edge - side * PRONG_W)),
                    0, TONGUE_T)
        if barbs:
            prong += barb(m + BARB_X, edge, side)
        t += Pos(0, -side * squeeze, 0) * prong
    return (t + middle_knuckle(x0)).clean()


def build(section=SECTION):
    """Box, LINKS links with the given section grid (NROWS x NCOLS), tongue."""
    assert len(section) == NROWS and all(len(r) == NCOLS for r in section), "grid size"
    pieces = [clasp_box(-2 * D)]
    pieces += [link(i * PITCH, section) for i in range(LINKS)]
    pieces.append(clasp_tongue(LINKS * PITCH))
    return pieces


def closed_length():
    """Circumference when closed: links, the two clasp hinges, neck and box."""
    return LINKS * PITCH + 2 * D + NECK + BOX_LEN + 2 * D


def closed_clasp(pieces):
    """Box moved onto the tongue as when the bracelet is closed."""
    box_, tongue = pieces[0], pieces[-1]
    mouth = -2 * D - BOX_LEN
    return Pos(LINKS * PITCH + NECK - mouth, 0, 0) * box_, tongue


def main(argv=None, section=SECTION, name="bracelet1", doc=__doc__):
    import argparse

    ap = argparse.ArgumentParser(description=doc.splitlines()[0])
    ap.add_argument("--no-show", action="store_true", help="skip OCP CAD Viewer")
    ap.add_argument("--out", default=name, help="output path stem")
    args = ap.parse_args(argv)

    pieces = build(section)
    chain = Compound(children=pieces)
    export_stl(chain, f"{args.out}.stl", tolerance=0.01, angular_tolerance=0.1)
    export_step(chain, f"{args.out}.step")
    print(f"{len(pieces)} pieces ({LINKS} links + box + tongue), "
          f"link {L:.1f} x {W:.1f} mm, closed length {closed_length():.0f} mm, "
          f"fits wrist {WRIST:.0f} mm with {inner_fit(closed_length()) - WRIST:.0f} mm ease")
    if not args.no_show:
        names = ["box"] + [f"link{i}" for i in range(LINKS)] + ["tongue"]
        colors = (["sienna"] + [("goldenrod", "darkgoldenrod")[i % 2] for i in range(LINKS)]
                  + ["sienna"])
        show(*pieces, names=names, colors=colors)


if __name__ == "__main__":
    main()
