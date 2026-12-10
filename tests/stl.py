"""Reads back the STL files that plate.py writes."""
import numpy as np

STL_RECORD = np.dtype([("normal", "<f4", 3), ("corners", "<f4", (3, 3)), ("attr", "<u2")])


def read_stl(path, decimals=None):
    """The STL as one part, its corners welded where they are equal: exactly, or rounded."""
    data = path.read_bytes()
    n = int.from_bytes(data[80:84], "little")
    assert len(data) == 84 + 50 * n, "not a binary STL"
    corners = np.frombuffer(data, STL_RECORD, offset=84)["corners"].reshape(-1, 3).astype(float)
    if decimals is not None:
        corners = corners.round(decimals)
    v, t = np.unique(corners, axis=0, return_inverse=True)
    return v, t.reshape(-1, 3)


def bodies(part):
    """Number of separate bodies in a part."""
    parent = list(range(len(part[0])))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, c in part[1].tolist():
        parent[find(b)] = find(a)
        parent[find(c)] = find(a)
    return len({find(x) for x in range(len(parent))})
