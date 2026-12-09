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


def col_runs(col):
    """Contiguous '#' runs in a column sequence, as [(start_row, nrows), ...]."""
    runs, r, n = [], 0, len(col)
    while r < n:
        if col[r] == "#":
            h = 1
            while r + h < n and col[r + h] == "#":
                h += 1
            runs.append((r, h))
            r += h
        else:
            r += 1
    return runs


def connected(grid, drop=()):
    """True if all '#' cells of grid (minus any (row, col) in drop) form one piece."""
    solid = {(k, j) for k, row in enumerate(grid) for j, c in enumerate(row) if c == "#"} - set(drop)
    if not solid:
        return False
    seen, stack = set(), [next(iter(solid))]
    while stack:
        k, j = stack.pop()
        if (k, j) in seen:
            continue
        seen.add((k, j))
        stack += [p for p in ((k + 1, j), (k - 1, j), (k, j + 1), (k, j - 1)) if p in solid]
    return seen == solid
