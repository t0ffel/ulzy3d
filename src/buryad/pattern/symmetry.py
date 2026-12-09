"""Crystallographic 2D symmetry engine: all 7 frieze and 17 wallpaper groups.

Supports both IUCr and Conway orbifold names, exact Euclidean isometry representation
(coset decomposition G = Lambda . F), canonical Dirichlet fundamental-domain coordinate
folding, explicit stroke-path tiling, and vectorized O(1)-neighborhood exact SDF tiling.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

from .strokes import FunctionalPattern2D, Pattern2D, StrokePath

# Orthogonal 2x2 building blocks
_I = np.eye(2, dtype=float)
_MX = np.array([[-1.0, 0.0], [0.0, 1.0]])   # reflection x -> -x (vertical mirror)
_MY = np.array([[1.0, 0.0], [0.0, -1.0]])   # reflection y -> -y (horizontal mirror)
_R180 = -np.eye(2, dtype=float)             # 180-deg rotation


def _rot(angle_rad: float) -> np.ndarray:
    c, s = float(np.cos(angle_rad)), float(np.sin(angle_rad))
    return np.array([[c, -s], [s, c]], dtype=float)


@dataclass(frozen=True)
class Isometry2D:
    """2D Euclidean isometry x -> R @ x + t, with R in O(2)."""

    R: np.ndarray
    t: np.ndarray

    def __init__(self, R, t=(0.0, 0.0)):
        R_arr = np.asarray(R, dtype=float)
        t_arr = np.asarray(t, dtype=float)
        if R_arr.shape != (2, 2) or t_arr.shape != (2,):
            raise ValueError("Isometry2D expects R of shape (2, 2) and t of shape (2,)")
        object.__setattr__(self, "R", R_arr)
        object.__setattr__(self, "t", t_arr)

    def __matmul__(self, other: Isometry2D) -> Isometry2D:
        return Isometry2D(self.R @ other.R, self.R @ other.t + self.t)

    def inverse(self) -> Isometry2D:
        Rt = self.R.T
        return Isometry2D(Rt, -(Rt @ self.t))

    def apply(self, pts: np.ndarray) -> np.ndarray:
        q = np.asarray(pts, dtype=float)
        return q @ self.R.T + self.t

    def apply_path(self, path: StrokePath) -> StrokePath:
        return path.transform(self.R, self.t)

    def apply_pattern(self, pattern: Pattern2D) -> Pattern2D:
        return pattern.transform(self.R, self.t)


# ---------------------------------------------------------------------------
# All 7 Frieze Groups (translation along +x with period L, centerline y = 0)
# ---------------------------------------------------------------------------

FRIEZE_GROUPS: tuple[str, ...] = (
    "p1",
    "p11g",
    "p1m1",
    "p2",
    "p2mg",
    "p11m",
    "p2mm",
)

FRIEZE_ORBIFOLDS: dict[str, str] = {
    "p1": "∞∞",
    "p11g": "∞×",
    "p1m1": "*∞∞",
    "p2": "22∞",
    "p2mg": "2*∞",
    "p11m": "∞*",
    "p2mm": "*22∞",
}

_FRIEZE_ALIASES: dict[str, str] = {
    **{g: g for g in FRIEZE_GROUPS},
    **{orb: g for g, orb in FRIEZE_ORBIFOLDS.items()},
    "∞x": "p11g",
    "p211": "p2",
    "f1": "p1",
    "f2": "p11g",
    "f3": "p1m1",
    "f4": "p2",
    "f5": "p2mg",
    "f6": "p11m",
    "f7": "p2mm",
    "hop": "p1",
    "step": "p11g",
    "sidle": "p1m1",
    "spinning_hop": "p2",
    "spinning_sidle": "p2mg",
    "jump": "p11m",
    "spinning_jump": "p2mm",
}


def normalize_frieze_name(name: str) -> str:
    key = name.strip().lower()
    if key not in _FRIEZE_ALIASES:
        raise ValueError(f"unknown frieze group {name!r}; expected one of {FRIEZE_GROUPS}")
    return _FRIEZE_ALIASES[key]


def _frieze_cosets(name: str, L: float) -> tuple[Isometry2D, ...]:
    h = 0.5 * L
    if name == "p1":
        return (Isometry2D(_I, (0.0, 0.0)),)
    if name == "p11g":
        return (Isometry2D(_I, (0.0, 0.0)), Isometry2D(_MY, (h, 0.0)))
    if name == "p1m1":
        return (Isometry2D(_I, (0.0, 0.0)), Isometry2D(_MX, (0.0, 0.0)))
    if name == "p2":
        return (Isometry2D(_I, (0.0, 0.0)), Isometry2D(_R180, (0.0, 0.0)))
    if name == "p2mg":
        return (
            Isometry2D(_I, (0.0, 0.0)),
            Isometry2D(_MX, (0.0, 0.0)),
            Isometry2D(_MY, (h, 0.0)),
            Isometry2D(_R180, (h, 0.0)),
        )
    if name == "p11m":
        return (Isometry2D(_I, (0.0, 0.0)), Isometry2D(_MY, (0.0, 0.0)))
    if name == "p2mm":
        return (
            Isometry2D(_I, (0.0, 0.0)),
            Isometry2D(_MX, (0.0, 0.0)),
            Isometry2D(_MY, (0.0, 0.0)),
            Isometry2D(_R180, (0.0, 0.0)),
        )
    raise AssertionError(name)


class FriezeGroup:
    """One of the 7 frieze symmetry groups along +x with period `period`."""

    def __init__(self, name: str, period: float = 1.0):
        if period <= 0:
            raise ValueError("frieze period must be > 0")
        self.name = normalize_frieze_name(name)
        self.orbifold = FRIEZE_ORBIFOLDS[self.name]
        self.period = float(period)
        self.cosets: tuple[Isometry2D, ...] = _frieze_cosets(self.name, self.period)
        self._inverses: tuple[Isometry2D, ...] = tuple(c.inverse() for c in self.cosets)

    @property
    def order(self) -> int:
        """Index [G : Lambda] of the translation subgroup."""
        return len(self.cosets)

    def elements(self, cells: range | Sequence[int] = range(0, 1)) -> list[Isometry2D]:
        """Explicit group elements T_{n*L} o c_k for integer shifts n in `cells`."""
        L = self.period
        out: list[Isometry2D] = []
        for n in cells:
            shift = np.array([n * L, 0.0])
            for c in self.cosets:
                out.append(Isometry2D(c.R, c.t + shift))
        return out

    def fold(self, pts: np.ndarray) -> np.ndarray:
        """Fold 2D points canonically into a single Dirichlet fundamental domain.

        Satisfies fold(g(p)) == fold(p) for every element g in the infinite frieze group,
        and varies continuously across all mirror lines.
        """
        q = np.asarray(pts, dtype=float)
        L = self.period
        # Generic asymmetric anchor with trivial stabilizer in every frieze group
        anchor = np.array([0.173189 * L, 0.219413 * L])

        best_d2 = np.full(q.shape[:-1], np.inf, dtype=float)
        best_pt = np.zeros_like(q)

        # Right-coset theorem: {wrap_Lambda(c_k(p))}_{k} is strictly G-invariant
        for c in self.cosets:
            img = c.apply(q)
            n0 = np.round((img[..., 0] - anchor[0]) / L)
            for dn in (-1.0, 0.0, 1.0):
                cand = img.copy()
                cand[..., 0] = img[..., 0] - (n0 + dn) * L
                d2 = np.sum((cand - anchor) ** 2, axis=-1)
                # Deterministic tie-break on exact fundamental-domain boundary
                better = d2 < best_d2 - 1e-12
                tie = np.abs(d2 - best_d2) <= 1e-12
                lex = (cand[..., 0] < best_pt[..., 0] - 1e-12) | (
                    (np.abs(cand[..., 0] - best_pt[..., 0]) <= 1e-12)
                    & (cand[..., 1] < best_pt[..., 1])
                )
                take = better | (tie & lex)
                best_d2 = np.where(take, d2, best_d2)
                best_pt = np.where(take[..., None], cand, best_pt)
        return best_pt

    def tile_paths(
        self, paths: Iterable[StrokePath], cells: range | Sequence[int] = range(0, 1)
    ) -> list[StrokePath]:
        elems = self.elements(cells)
        src = list(paths)
        return [g.apply_path(p) for g in elems for p in src]

    def tile(
        self,
        motif: Pattern2D,
        center: Sequence[float] = (0.0, 0.0),
        pad: int = 1,
    ) -> Pattern2D:
        """Exact G-invariant periodic 2D SDF: min_{g in G} motif.sdf(g^{-1}(p))."""
        L = self.period
        c_m = np.asarray(center, dtype=float)
        shifts = np.arange(-int(pad), int(pad) + 1, dtype=float)

        def _eval(pts: np.ndarray) -> np.ndarray:
            q = np.asarray(pts, dtype=float)
            queries = []
            for c in self.cosets:
                # g(x) = c.R @ x + c.t + [n*L, 0]  =>  g^{-1}(q) = c.R.T @ (q - c.t - [n*L, 0])
                rc = c.R @ c_m
                n0 = np.round(((q[..., 0] - c.t[0]) - rc[0]) / L)
                for dn in shifts:
                    shifted = q.copy()
                    shifted[..., 0] = q[..., 0] - c.t[0] - (n0 + dn) * L
                    shifted[..., 1] = q[..., 1] - c.t[1]
                    queries.append(shifted @ c.R)  # shifted @ (c.R.T).T == shifted @ c.R
            stacked = np.stack(queries, axis=0)
            return np.min(motif.sdf(stacked), axis=0)

        return FunctionalPattern2D(_eval)

    def verify_closure(self, tol: float = 1e-9) -> bool:
        """Verify orthogonality, strip lattice preservation, and group closure mod Lambda."""
        L = self.period
        for c in self.cosets:
            if not np.allclose(c.R.T @ c.R, _I, atol=tol):
                return False
            # Must map (L, 0) to (+-L, 0)
            v = c.R @ np.array([L, 0.0])
            if abs(v[1]) > tol or abs(abs(v[0]) - L) > tol:
                return False
        for a in self.cosets:
            for b in self.cosets:
                ab = a @ b
                matches = 0
                for c in self.cosets:
                    if np.allclose(ab.R, c.R, atol=tol):
                        dt = ab.t - c.t
                        if abs(dt[1]) <= tol and abs(dt[0] / L - round(dt[0] / L)) <= tol:
                            matches += 1
                if matches != 1:
                    return False
        return True


# ---------------------------------------------------------------------------
# All 17 Wallpaper Groups
# ---------------------------------------------------------------------------

WALLPAPER_GROUPS: tuple[str, ...] = (
    "p1",
    "p2",
    "pm",
    "pg",
    "cm",
    "pmm",
    "pmg",
    "pgg",
    "cmm",
    "p4",
    "p4m",
    "p4g",
    "p3",
    "p3m1",
    "p31m",
    "p6",
    "p6m",
)

WALLPAPER_ORBIFOLDS: dict[str, str] = {
    "p1": "o",
    "p2": "2222",
    "pm": "**",
    "pg": "××",
    "cm": "*×",
    "pmm": "*2222",
    "pmg": "22*",
    "pgg": "22×",
    "cmm": "2*22",
    "p4": "442",
    "p4m": "*442",
    "p4g": "4*2",
    "p3": "333",
    "p3m1": "*333",
    "p31m": "3*3",
    "p6": "632",
    "p6m": "*632",
}

_WALLPAPER_ALIASES: dict[str, str] = {
    **{g: g for g in WALLPAPER_GROUPS},
    **{orb: g for g, orb in WALLPAPER_ORBIFOLDS.items()},
    "xx": "pg",
    "*x": "cm",
    "22x": "pgg",
}


def normalize_wallpaper_name(name: str) -> str:
    key = name.strip().lower()
    if key not in _WALLPAPER_ALIASES:
        raise ValueError(f"unknown wallpaper group {name!r}; expected one of {WALLPAPER_GROUPS}")
    return _WALLPAPER_ALIASES[key]


def _default_lattice_and_cosets(
    name: str, a: float, b: float | None, angle_deg: float | None
) -> tuple[np.ndarray, tuple[Isometry2D, ...]]:
    """Return (basis_rows_2x2, cosets) compatible with wallpaper group `name`."""
    b_val = a if b is None else float(b)

    if name in ("p1", "p2"):
        gam = np.radians(75.0 if angle_deg is None else float(angle_deg))
        basis = np.array([[a, 0.0], [b_val * np.cos(gam), b_val * np.sin(gam)]], dtype=float)
        if name == "p1":
            return basis, (Isometry2D(_I),)
        return basis, (Isometry2D(_I), Isometry2D(_R180))

    if name in ("pm", "pg", "pmm", "pmg", "pgg"):
        if angle_deg is not None and abs(float(angle_deg) - 90.0) > 1e-6:
            raise ValueError(f"rectangular group {name} requires angle_deg=90")
        basis = np.array([[a, 0.0], [0.0, b_val]], dtype=float)
        if name == "pm":
            return basis, (Isometry2D(_I), Isometry2D(_MX))
        if name == "pg":
            return basis, (Isometry2D(_I), Isometry2D(_MX, (0.0, 0.5 * b_val)))
        if name == "pmm":
            return basis, (
                Isometry2D(_I),
                Isometry2D(_MX),
                Isometry2D(_MY),
                Isometry2D(_R180),
            )
        if name == "pmg":
            return basis, (
                Isometry2D(_I),
                Isometry2D(_MX),
                Isometry2D(_MY, (0.5 * a, 0.0)),
                Isometry2D(_R180, (0.5 * a, 0.0)),
            )
        if name == "pgg":
            off = (0.5 * a, 0.5 * b_val)
            return basis, (
                Isometry2D(_I),
                Isometry2D(_R180),
                Isometry2D(_MX, off),
                Isometry2D(_MY, off),
            )

    if name in ("cm", "cmm"):
        # Primitive rhombic cell with conventional centered-rectangular axes (a, b_val)
        basis = np.array([[0.5 * a, 0.5 * b_val], [0.5 * a, -0.5 * b_val]], dtype=float)
        if name == "cm":
            return basis, (Isometry2D(_I), Isometry2D(_MY))
        return basis, (
            Isometry2D(_I),
            Isometry2D(_MX),
            Isometry2D(_MY),
            Isometry2D(_R180),
        )

    if name in ("p4", "p4m", "p4g"):
        if b is not None and abs(float(b) - a) > 1e-6:
            raise ValueError(f"square group {name} requires a == b")
        if angle_deg is not None and abs(float(angle_deg) - 90.0) > 1e-6:
            raise ValueError(f"square group {name} requires angle_deg=90")
        basis = np.array([[a, 0.0], [0.0, a]], dtype=float)
        rots = [_rot(0.5 * k * np.pi) for k in range(4)]
        if name == "p4":
            return basis, tuple(Isometry2D(R) for R in rots)
        if name == "p4m":
            return basis, tuple(
                [Isometry2D(R) for R in rots] + [Isometry2D(R @ _MX) for R in rots]
            )
        # p4g (4*2): 4-fold centers at (0,0), (a/2,a/2); diagonal mirrors x +- y = a/2
        off = (0.5 * a, 0.5 * a)
        return basis, tuple(
            [Isometry2D(R) for R in rots] + [Isometry2D(R @ _MX, off) for R in rots]
        )

    if name in ("p3", "p3m1", "p31m", "p6", "p6m"):
        if b is not None and abs(float(b) - a) > 1e-6:
            raise ValueError(f"hexagonal group {name} requires a == b")
        if angle_deg is not None and abs(float(angle_deg) - 60.0) > 1e-6 and abs(
            float(angle_deg) - 120.0
        ) > 1e-6:
            raise ValueError(f"hexagonal group {name} requires 60 or 120 deg lattice angle")
        basis = np.array([[a, 0.0], [0.5 * a, 0.5 * np.sqrt(3.0) * a]], dtype=float)
        c3 = [_rot(2.0 * k * np.pi / 3.0) for k in range(3)]
        c6 = [_rot(k * np.pi / 3.0) for k in range(6)]
        if name == "p3":
            return basis, tuple(Isometry2D(R) for R in c3)
        if name == "p3m1":
            # *333: mirrors perpendicular to a1 (_MX); all three 3-fold centers lie on mirrors
            return basis, tuple([Isometry2D(R) for R in c3] + [Isometry2D(R @ _MX) for R in c3])
        if name == "p31m":
            # 3*3: mirrors along a1 (_MY); swaps the two interior 3-fold centers
            return basis, tuple([Isometry2D(R) for R in c3] + [Isometry2D(R @ _MY) for R in c3])
        if name == "p6":
            return basis, tuple(Isometry2D(R) for R in c6)
        if name == "p6m":
            return basis, tuple([Isometry2D(R) for R in c6] + [Isometry2D(R @ _MX) for R in c6])

    raise AssertionError(name)


class WallpaperGroup:
    """One of the 17 planar crystallographic wallpaper groups."""

    def __init__(
        self,
        name: str,
        a: float = 1.0,
        b: float | None = None,
        angle_deg: float | None = None,
    ):
        if a <= 0 or (b is not None and b <= 0):
            raise ValueError("lattice lengths must be > 0")
        self.name = normalize_wallpaper_name(name)
        self.orbifold = WALLPAPER_ORBIFOLDS[self.name]
        self.basis, self.cosets = _default_lattice_and_cosets(self.name, float(a), b, angle_deg)
        self._basis_inv = np.linalg.inv(self.basis)  # x = u @ basis  =>  u = x @ basis_inv

    @property
    def a1(self) -> np.ndarray:
        return self.basis[0].copy()

    @property
    def a2(self) -> np.ndarray:
        return self.basis[1].copy()

    @property
    def order(self) -> int:
        """Index [G : Lambda] of the translation lattice (1, 2, 3, 4, 6, 8, or 12)."""
        return len(self.cosets)

    @property
    def cell_area(self) -> float:
        return float(abs(np.linalg.det(self.basis)))

    @property
    def fundamental_area(self) -> float:
        return self.cell_area / self.order

    def elements(
        self,
        cells_1: range | Sequence[int] = range(0, 1),
        cells_2: range | Sequence[int] = range(0, 1),
    ) -> list[Isometry2D]:
        """Explicit group elements T_{n1*a1 + n2*a2} o c_k over lattice cell indices."""
        out: list[Isometry2D] = []
        for n1 in cells_1:
            for n2 in cells_2:
                shift = n1 * self.basis[0] + n2 * self.basis[1]
                for c in self.cosets:
                    out.append(Isometry2D(c.R, c.t + shift))
        return out

    def fold(self, pts: np.ndarray) -> np.ndarray:
        """Fold 2D points canonically into a single convex Dirichlet fundamental polygon.

        Satisfies fold(g(p)) == fold(p) for every g in the infinite wallpaper group G,
        with continuity across all mirror reflection lines.
        """
        q = np.asarray(pts, dtype=float)
        # Irrational-like generic anchor inside the unit cell (trivial stabilizer in all 17 groups)
        anchor = 0.173189 * self.basis[0] + 0.291731 * self.basis[1]
        u_anchor = anchor @ self._basis_inv

        best_d2 = np.full(q.shape[:-1], np.inf, dtype=float)
        best_pt = np.zeros_like(q)

        shifts_1d = (-1.0, 0.0, 1.0)
        shift_vecs = [
            np.array([di, dj], dtype=float) @ self.basis
            for di in shifts_1d
            for dj in shifts_1d
        ]

        for c in self.cosets:
            img = c.apply(q)
            u = img @ self._basis_inv
            n0 = np.round(u - u_anchor)
            base_cand = img - (n0 @ self.basis)
            for sv in shift_vecs:
                cand = base_cand - sv
                d2 = np.sum((cand - anchor) ** 2, axis=-1)
                better = d2 < best_d2 - 1e-12
                tie = np.abs(d2 - best_d2) <= 1e-12
                lex = (cand[..., 0] < best_pt[..., 0] - 1e-12) | (
                    (np.abs(cand[..., 0] - best_pt[..., 0]) <= 1e-12)
                    & (cand[..., 1] < best_pt[..., 1])
                )
                take = better | (tie & lex)
                best_d2 = np.where(take, d2, best_d2)
                best_pt = np.where(take[..., None], cand, best_pt)
        return best_pt

    def tile_paths(
        self,
        paths: Iterable[StrokePath],
        cells_1: range | Sequence[int] = range(0, 1),
        cells_2: range | Sequence[int] = range(0, 1),
    ) -> list[StrokePath]:
        elems = self.elements(cells_1, cells_2)
        src = list(paths)
        return [g.apply_path(p) for g in elems for p in src]

    def tile(
        self,
        motif: Pattern2D,
        center: Sequence[float] = (0.0, 0.0),
        pad: int = 1,
    ) -> Pattern2D:
        """Exact G-invariant doubly-periodic 2D SDF: min_{g in G} motif.sdf(g^{-1}(p))."""
        c_m = np.asarray(center, dtype=float)
        rng = np.arange(-int(pad), int(pad) + 1, dtype=float)
        shift_vecs = [
            np.array([di, dj], dtype=float) @ self.basis for di in rng for dj in rng
        ]

        def _eval(pts: np.ndarray) -> np.ndarray:
            q = np.asarray(pts, dtype=float)
            queries = []
            for c in self.cosets:
                rc = c.R @ c_m
                w = (q - c.t) - rc
                n0 = np.round(w @ self._basis_inv)
                base_diff = (q - c.t) - (n0 @ self.basis)
                for sv in shift_vecs:
                    queries.append((base_diff - sv) @ c.R)
            stacked = np.stack(queries, axis=0)
            return np.min(motif.sdf(stacked), axis=0)

        return FunctionalPattern2D(_eval)

    def verify_closure(self, tol: float = 1e-9) -> bool:
        """Verify orthogonality, Bravais lattice invariance, and coset closure mod Lambda."""
        for c in self.cosets:
            if not np.allclose(c.R.T @ c.R, _I, atol=tol):
                return False
            # Lattice invariance: basis @ R.T @ basis_inv must be an integer unimodular matrix
            M_int = self.basis @ c.R.T @ self._basis_inv
            if not np.allclose(M_int, np.round(M_int), atol=tol):
                return False
            if abs(abs(np.linalg.det(np.round(M_int))) - 1.0) > tol:
                return False

        for a in self.cosets:
            for b in self.cosets:
                ab = a @ b
                matches = 0
                for c in self.cosets:
                    if np.allclose(ab.R, c.R, atol=tol):
                        du = (ab.t - c.t) @ self._basis_inv
                        if np.allclose(du, np.round(du), atol=tol):
                            matches += 1
                if matches != 1:
                    return False
        return True
