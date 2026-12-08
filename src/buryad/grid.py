"""Ornament grids: lists of equal-length strings, '#' = solid, '.' = cut through.

Rows run top -> bottom. Pure data manipulation, no CAD.
"""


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


def framed(motif):
    """Repeat the motif's first column at the right, so each tiled section is framed."""
    return [row + row[0] for row in motif]


def negative(section):
    """Background of a framed section: its void cells, inside the frame, become solid."""
    return ["".join("#" if c == "." else "." for c in row[1:-1]) for row in section[1:-1]]
