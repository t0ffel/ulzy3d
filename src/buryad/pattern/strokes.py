"""G1-continuous 2D curve segments, path builders, and signed distance fields (SDFs).

Pure NumPy, zero CAD dependencies. Segments (Line, Arc, CubicBezier) support exact
similarity transforms (including reflections), G1 continuity checks, adaptive sampling,
and vectorized Euclidean distance + arc-parameter queries for constant or tapered strokes
and filled closed contours.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

import numpy as np

EPS = 1e-10


def _vec2(p) -> np.ndarray:
    a = np.asarray(p, dtype=float)
    if a.shape != (2,):
        raise ValueError(f"expected 2D point, got shape {a.shape}")
    return a


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > EPS else np.array([1.0, 0.0])


def _cross2(a: np.ndarray, b: np.ndarray) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def _similarity_scale_and_det(M: np.ndarray) -> tuple[float, float]:
    det = float(M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0])
    scale = float(np.sqrt(abs(det)))
    return scale, det


# ---------------------------------------------------------------------------
# Curve segments
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Line:
    """Straight 2D segment from p0 to p1."""

    p0: np.ndarray
    p1: np.ndarray

    def __init__(self, p0, p1):
        object.__setattr__(self, "p0", _vec2(p0))
        object.__setattr__(self, "p1", _vec2(p1))

    @property
    def start(self) -> np.ndarray:
        return self.p0

    @property
    def end(self) -> np.ndarray:
        return self.p1

    def length(self) -> float:
        return float(np.linalg.norm(self.p1 - self.p0))

    def start_tangent(self) -> np.ndarray:
        return _unit(self.p1 - self.p0)

    def end_tangent(self) -> np.ndarray:
        return _unit(self.p1 - self.p0)

    def eval(self, t: float | np.ndarray) -> np.ndarray:
        t_arr = np.asarray(t, dtype=float)
        return self.p0 + t_arr[..., None] * (self.p1 - self.p0)

    def tangent(self, t: float | np.ndarray) -> np.ndarray:
        u = self.start_tangent()
        t_arr = np.asarray(t, dtype=float)
        return np.broadcast_to(u, (*t_arr.shape, 2)).copy()

    def sample(self, max_step: float = 0.25) -> np.ndarray:
        n = max(1, int(np.ceil(self.length() / max(max_step, 1e-6))))
        return self.eval(np.linspace(0.0, 1.0, n + 1))

    def distance_and_param(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        q = np.asarray(pts, dtype=float)
        v = self.p1 - self.p0
        vv = float(np.dot(v, v))
        if vv <= EPS * EPS:
            return np.linalg.norm(q - self.p0, axis=-1), np.zeros(q.shape[:-1])
        t = np.clip(((q - self.p0) @ v) / vv, 0.0, 1.0)
        proj = self.p0 + t[..., None] * v
        return np.linalg.norm(q - proj, axis=-1), t

    def transform(self, M: np.ndarray, offset: np.ndarray) -> Line:
        M = np.asarray(M, dtype=float)
        off = _vec2(offset)
        return Line(self.p0 @ M.T + off, self.p1 @ M.T + off)

    def reversed(self) -> Line:
        return Line(self.p1, self.p0)


@dataclass(frozen=True)
class Arc:
    """Circular 2D arc from p0 to p1 with bulge = tan(sweep / 4), sweep in (-2*pi, 2*pi).

    bulge > 0 sweeps counter-clockwise; bulge < 0 sweeps clockwise.
    Exact analytic circle geometry and Euclidean distance for all minor and reflex arcs.
    """

    p0: np.ndarray
    p1: np.ndarray
    bulge: float

    def __init__(self, p0, p1, bulge: float):
        object.__setattr__(self, "p0", _vec2(p0))
        object.__setattr__(self, "p1", _vec2(p1))
        object.__setattr__(self, "bulge", float(bulge))

    @staticmethod
    def from_center(center, radius: float, theta0: float, sweep: float) -> Arc | Line:
        if abs(sweep) >= 2 * np.pi - 1e-9:
            raise ValueError("single Arc sweep must have |sweep| < 2*pi; split full circles")
        c = _vec2(center)
        r = float(radius)
        p0 = c + r * np.array([np.cos(theta0), np.sin(theta0)])
        p1 = c + r * np.array([np.cos(theta0 + sweep), np.sin(theta0 + sweep)])
        if abs(sweep) < EPS:
            return Line(p0, p1)
        return Arc(p0, p1, float(np.tan(0.25 * sweep)))

    @staticmethod
    def from_tangent(p0, start_tangent, p1) -> Arc | Line:
        p0_v, p1_v = _vec2(p0), _vec2(p1)
        chord = p1_v - p0_v
        L = float(np.linalg.norm(chord))
        if L <= EPS:
            return Line(p0_v, p1_v)
        t0 = _unit(_vec2(start_tangent))
        c_hat = chord / L
        beta = float(np.arctan2(_cross2(t0, c_hat), float(np.dot(t0, c_hat))))
        if abs(beta) < 1e-8:
            return Line(p0_v, p1_v)
        return Arc(p0_v, p1_v, float(np.tan(0.5 * beta)))

    @property
    def start(self) -> np.ndarray:
        return self.p0

    @property
    def end(self) -> np.ndarray:
        return self.p1

    @property
    def sweep(self) -> float:
        return float(4.0 * np.arctan(self.bulge))

    def _circle(self) -> tuple[np.ndarray, float, float, float]:
        """Return (center, radius, theta0, sweep)."""
        c = self.p1 - self.p0
        L = float(np.linalg.norm(c))
        b = self.bulge
        perp = np.array([-c[1], c[0]])
        center = 0.5 * (self.p0 + self.p1) + ((1.0 - b * b) / (4.0 * b)) * perp
        radius = ((1.0 + b * b) / (4.0 * abs(b))) * L
        theta0 = float(np.arctan2(self.p0[1] - center[1], self.p0[0] - center[0]))
        return center, radius, theta0, self.sweep

    def length(self) -> float:
        if abs(self.bulge) < EPS:
            return float(np.linalg.norm(self.p1 - self.p0))
        _, r, _, sw = self._circle()
        return abs(sw) * r

    def start_tangent(self) -> np.ndarray:
        if abs(self.bulge) < EPS:
            return _unit(self.p1 - self.p0)
        center, r, _, _ = self._circle()
        s = 1.0 if self.bulge > 0 else -1.0
        d = self.p0 - center
        return s * np.array([-d[1], d[0]]) / max(r, EPS)

    def end_tangent(self) -> np.ndarray:
        if abs(self.bulge) < EPS:
            return _unit(self.p1 - self.p0)
        center, r, _, _ = self._circle()
        s = 1.0 if self.bulge > 0 else -1.0
        d = self.p1 - center
        return s * np.array([-d[1], d[0]]) / max(r, EPS)

    def eval(self, t: float | np.ndarray) -> np.ndarray:
        t_arr = np.asarray(t, dtype=float)
        if abs(self.bulge) < EPS:
            return self.p0 + t_arr[..., None] * (self.p1 - self.p0)
        center, r, theta0, sw = self._circle()
        ang = theta0 + t_arr * sw
        return center + r * np.stack([np.cos(ang), np.sin(ang)], axis=-1)

    def tangent(self, t: float | np.ndarray) -> np.ndarray:
        t_arr = np.asarray(t, dtype=float)
        if abs(self.bulge) < EPS:
            u = _unit(self.p1 - self.p0)
            return np.broadcast_to(u, (*t_arr.shape, 2)).copy()
        _, _, theta0, sw = self._circle()
        s = 1.0 if sw > 0 else -1.0
        ang = theta0 + t_arr * sw
        return s * np.stack([-np.sin(ang), np.cos(ang)], axis=-1)

    def sample(self, max_step: float = 0.25) -> np.ndarray:
        arc_len = self.length()
        n_len = int(np.ceil(arc_len / max(max_step, 1e-6)))
        n_ang = int(np.ceil(abs(self.sweep) / (np.pi / 24)))
        n = max(1, n_len, n_ang)
        return self.eval(np.linspace(0.0, 1.0, n + 1))

    def distance_and_param(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if abs(self.bulge) < EPS or float(np.linalg.norm(self.p1 - self.p0)) <= EPS:
            return Line(self.p0, self.p1).distance_and_param(pts)
        q = np.asarray(pts, dtype=float)
        center, r, theta0, sw = self._circle()
        s = 1.0 if sw > 0 else -1.0
        sw_abs = abs(sw)

        v = q - center
        dc = np.linalg.norm(v, axis=-1)
        theta_q = np.arctan2(v[..., 1], v[..., 0])
        alpha = np.mod(s * (theta_q - theta0), 2.0 * np.pi)
        in_sector = (alpha <= sw_abs) & (dc > EPS)

        d0 = np.linalg.norm(q - self.p0, axis=-1)
        d1 = np.linalg.norm(q - self.p1, axis=-1)
        end_dist = np.minimum(d0, d1)
        end_t = np.where(d0 <= d1, 0.0, 1.0)

        dist = np.where(in_sector, np.abs(dc - r), end_dist)
        t = np.where(in_sector, alpha / sw_abs, end_t)
        return dist, t

    def transform(self, M: np.ndarray, offset: np.ndarray) -> Arc:
        """Exact under orthogonal / uniform-similarity transforms (reflections flip bulge).
        For anisotropic shear/scale, convert to CubicBezier first."""
        M = np.asarray(M, dtype=float)
        off = _vec2(offset)
        _, det = _similarity_scale_and_det(M)
        sign = 1.0 if det >= 0.0 else -1.0
        return Arc(self.p0 @ M.T + off, self.p1 @ M.T + off, sign * self.bulge)

    def reversed(self) -> Arc:
        return Arc(self.p1, self.p0, -self.bulge)


@dataclass(frozen=True)
class CubicBezier:
    """Cubic Bezier curve B(t) with control points p0, p1, p2, p3."""

    p0: np.ndarray
    p1: np.ndarray
    p2: np.ndarray
    p3: np.ndarray

    def __init__(self, p0, p1, p2, p3):
        object.__setattr__(self, "p0", _vec2(p0))
        object.__setattr__(self, "p1", _vec2(p1))
        object.__setattr__(self, "p2", _vec2(p2))
        object.__setattr__(self, "p3", _vec2(p3))

    @staticmethod
    def from_hermite(
        p0, t0, p1, t1, speed0: float | None = None, speed1: float | None = None
    ) -> CubicBezier:
        """G1 Hermite segment matching unit tangents t0 at p0 and t1 at p1."""
        p0_v, p1_v = _vec2(p0), _vec2(p1)
        u0, u1 = _unit(_vec2(t0)), _unit(_vec2(t1))
        chord = float(np.linalg.norm(p1_v - p0_v))
        s0 = (chord / 3.0) if speed0 is None else float(speed0) / 3.0
        s1 = (chord / 3.0) if speed1 is None else float(speed1) / 3.0
        return CubicBezier(p0_v, p0_v + s0 * u0, p1_v - s1 * u1, p1_v)

    @property
    def start(self) -> np.ndarray:
        return self.p0

    @property
    def end(self) -> np.ndarray:
        return self.p3

    def eval(self, t: float | np.ndarray) -> np.ndarray:
        u = np.asarray(t, dtype=float)[..., None]
        om = 1.0 - u
        return (
            (om**3) * self.p0
            + 3.0 * (om**2) * u * self.p1
            + 3.0 * om * (u**2) * self.p2
            + (u**3) * self.p3
        )

    def deriv(self, t: float | np.ndarray) -> np.ndarray:
        u = np.asarray(t, dtype=float)[..., None]
        om = 1.0 - u
        return (
            3.0 * (om**2) * (self.p1 - self.p0)
            + 6.0 * om * u * (self.p2 - self.p1)
            + 3.0 * (u**2) * (self.p3 - self.p2)
        )

    def deriv2(self, t: float | np.ndarray) -> np.ndarray:
        u = np.asarray(t, dtype=float)[..., None]
        om = 1.0 - u
        return 6.0 * om * (self.p2 - 2.0 * self.p1 + self.p0) + 6.0 * u * (
            self.p3 - 2.0 * self.p2 + self.p1
        )

    def start_tangent(self) -> np.ndarray:
        for d in (self.p1 - self.p0, self.p2 - self.p0, self.p3 - self.p0):
            if float(np.linalg.norm(d)) > EPS:
                return _unit(d)
        return np.array([1.0, 0.0])

    def end_tangent(self) -> np.ndarray:
        for d in (self.p3 - self.p2, self.p3 - self.p1, self.p3 - self.p0):
            if float(np.linalg.norm(d)) > EPS:
                return _unit(d)
        return np.array([1.0, 0.0])

    def tangent(self, t: float | np.ndarray) -> np.ndarray:
        d = self.deriv(t)
        n = np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), EPS)
        return d / n

    def length(self, n_quad: int = 64) -> float:
        # Gauss-Legendre or fine Simpson; 64-pt midpoint on deriv is ~1e-6 accurate
        ts = (np.arange(n_quad) + 0.5) / n_quad
        speeds = np.linalg.norm(self.deriv(ts), axis=-1)
        return float(np.sum(speeds) / n_quad)

    def sample(self, max_step: float = 0.25) -> np.ndarray:
        approx = (
            np.linalg.norm(self.p1 - self.p0)
            + np.linalg.norm(self.p2 - self.p1)
            + np.linalg.norm(self.p3 - self.p2)
        )
        n = max(8, int(np.ceil(float(approx) / max(max_step, 1e-6))))
        return self.eval(np.linspace(0.0, 1.0, n + 1))

    def distance_and_param(self, pts: np.ndarray, n_init: int = 48) -> tuple[np.ndarray, np.ndarray]:
        """Coarse polyline projection + 4 safeguarded Newton steps (sub-1e-12 accuracy)."""
        q = np.asarray(pts, dtype=float)
        orig_shape = q.shape[:-1]
        qf = q.reshape(-1, 2)

        ts_grid = np.linspace(0.0, 1.0, n_init + 1)
        poly = self.eval(ts_grid)  # (M+1, 2)
        a = poly[:-1]  # (M, 2)
        v = poly[1:] - a  # (M, 2)
        vv = np.maximum(np.sum(v * v, axis=-1), EPS * EPS)  # (M,)

        # Project each query point onto all M sub-segments to prevent local-minimum misses
        diff = qf[:, None, :] - a[None, :, :]  # (N, M, 2)
        u = np.clip(np.sum(diff * v[None, :, :], axis=-1) / vv[None, :], 0.0, 1.0)
        proj = a[None, :, :] + u[..., None] * v[None, :, :]
        d2 = np.sum((qf[:, None, :] - proj) ** 2, axis=-1)  # (N, M)
        idx = np.argmin(d2, axis=-1)
        t = (idx + u[np.arange(len(qf)), idx]) / n_init
        best_t = t.copy()
        best_d2 = np.sum((self.eval(best_t) - qf) ** 2, axis=-1)

        for _ in range(4):
            bt = self.eval(t)
            dp = bt - qf
            d1 = self.deriv(t)
            d2v = self.deriv2(t)
            grad = np.sum(dp * d1, axis=-1)
            hess = np.sum(d1 * d1, axis=-1) + np.sum(dp * d2v, axis=-1)
            step = np.where(hess > EPS, grad / hess, 0.0)
            t = np.clip(t - step, 0.0, 1.0)
            cand_d2 = np.sum((self.eval(t) - qf) ** 2, axis=-1)
            improved = cand_d2 < best_d2
            best_t = np.where(improved, t, best_t)
            best_d2 = np.where(improved, cand_d2, best_d2)

        for end_t, end_p in ((0.0, self.p0), (1.0, self.p3)):
            ed2 = np.sum((qf - end_p) ** 2, axis=-1)
            improved = ed2 < best_d2
            best_t = np.where(improved, end_t, best_t)
            best_d2 = np.where(improved, ed2, best_d2)

        return np.sqrt(best_d2).reshape(orig_shape), best_t.reshape(orig_shape)

    def transform(self, M: np.ndarray, offset: np.ndarray) -> CubicBezier:
        M = np.asarray(M, dtype=float)
        off = _vec2(offset)
        return CubicBezier(
            self.p0 @ M.T + off,
            self.p1 @ M.T + off,
            self.p2 @ M.T + off,
            self.p3 @ M.T + off,
        )

    def reversed(self) -> CubicBezier:
        return CubicBezier(self.p3, self.p2, self.p1, self.p0)


Segment = Line | Arc | CubicBezier


# ---------------------------------------------------------------------------
# Biarc & G1 spline constructors
# ---------------------------------------------------------------------------


def biarc(p0, t0, p1, t1) -> list[Segment]:
    """Fit one or two G1-continuous circular Arcs/Lines matching (p0, t0) -> (p1, t1).

    Uses the equal-tangent-length incenter locus ||(p1 - d*t1) - (p0 + d*t0)|| = 2*d,
    with exact chord-reflection fallback when t0 == t1. Guaranteed exact G1 continuity
    for all non-coincident endpoints and unit tangents.
    """
    p0_v, p1_v = _vec2(p0), _vec2(p1)
    v = p1_v - p0_v
    vv = float(np.dot(v, v))
    if vv <= EPS * EPS:
        return []
    u0, u1 = _unit(_vec2(t0)), _unit(_vec2(t1))

    # Check if a single arc / line already satisfies both end tangents
    single = Arc.from_tangent(p0_v, u0, p1_v)
    if float(np.dot(single.end_tangent(), u1)) >= 1.0 - 1e-11:
        return [single]

    denom = 2.0 * (1.0 - float(np.dot(u0, u1)))
    t_sum = u0 + u1
    vt = float(np.dot(v, t_sum))

    if denom <= 1e-10:
        # Parallel same-direction tangents (u0 == u1): chord-midpoint symmetric biarc
        # works for all chord angles, including S-bends perpendicular or opposite to v.
        joint = 0.5 * (p0_v + p1_v)
        seg1 = Arc.from_tangent(p0_v, u0, joint)
        seg2 = Arc.from_tangent(joint, seg1.end_tangent(), p1_v)
        return [seg1, seg2]

    disc = max(0.0, vt * vt + denom * vv)
    d = (-vt + float(np.sqrt(disc))) / denom
    q0 = p0_v + d * u0
    q1 = p1_v - d * u1
    joint = 0.5 * (q0 + q1)
    seg1 = Arc.from_tangent(p0_v, u0, joint)
    seg2 = Arc.from_tangent(joint, seg1.end_tangent(), p1_v)
    return [seg1, seg2]


def _estimate_tangents(pts: np.ndarray, closed: bool, alpha: float = 0.5) -> np.ndarray:
    """Centripetal Catmull-Rom unit tangent estimation through waypoints."""
    n = len(pts)
    tangents = np.zeros((n, 2), dtype=float)
    for i in range(n):
        if not closed and i == 0:
            if n >= 3:
                # Parabolic / chord-reflected start tangent
                d01 = pts[1] - pts[0]
                d12 = pts[2] - pts[1]
                t1 = _unit(d01 / max(np.linalg.norm(d01) ** alpha, EPS) + d12 / max(np.linalg.norm(d12) ** alpha, EPS))
                tangents[0] = _unit(2.0 * (np.dot(d01, t1) / max(np.dot(d01, d01), EPS)) * d01 - t1)
            else:
                tangents[0] = _unit(pts[1] - pts[0])
        elif not closed and i == n - 1:
            if n >= 3:
                d_prev = pts[-1] - pts[-2]
                d_prev2 = pts[-2] - pts[-3]
                t_prev = _unit(
                    d_prev2 / max(np.linalg.norm(d_prev2) ** alpha, EPS)
                    + d_prev / max(np.linalg.norm(d_prev) ** alpha, EPS)
                )
                tangents[-1] = _unit(
                    2.0 * (np.dot(d_prev, t_prev) / max(np.dot(d_prev, d_prev), EPS)) * d_prev - t_prev
                )
            else:
                tangents[-1] = _unit(pts[-1] - pts[-2])
        else:
            p_prev = pts[(i - 1) % n]
            p_curr = pts[i]
            p_next = pts[(i + 1) % n]
            d1 = p_curr - p_prev
            d2 = p_next - p_curr
            l1 = max(float(np.linalg.norm(d1)) ** (2.0 * alpha), EPS)
            l2 = max(float(np.linalg.norm(d2)) ** (2.0 * alpha), EPS)
            tangents[i] = _unit(d1 / l1 + d2 / l2)
    return tangents


# ---------------------------------------------------------------------------
# StrokePath & fluent G1 PathBuilder
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StrokePath:
    """Ordered chain of 2D curve segments, optionally closed."""

    segments: tuple[Segment, ...]
    closed: bool = False

    def __init__(self, segments: Iterable[Segment], closed: bool = False):
        segs = tuple(segments)
        if not segs:
            raise ValueError("StrokePath requires at least one segment")
        object.__setattr__(self, "segments", segs)
        object.__setattr__(self, "closed", bool(closed))

    @property
    def start(self) -> np.ndarray:
        return self.segments[0].start

    @property
    def end(self) -> np.ndarray:
        return self.segments[-1].end

    def length(self) -> float:
        return float(sum(s.length() for s in self.segments))

    def joint_errors(self) -> list[tuple[float, float]]:
        """List of (position_gap, tangent_angle_rad) at every interior (and closing) joint."""
        n = len(self.segments)
        pairs = [(i, i + 1) for i in range(n - 1)]
        if self.closed:
            pairs.append((n - 1, 0))
        errs = []
        for i, j in pairs:
            s0, s1 = self.segments[i], self.segments[j]
            pos_gap = float(np.linalg.norm(s0.end - s1.start))
            t0, t1 = s0.end_tangent(), s1.start_tangent()
            ang = float(np.arctan2(abs(_cross2(t0, t1)), float(np.clip(np.dot(t0, t1), -1.0, 1.0))))
            errs.append((pos_gap, ang))
        return errs

    def is_c0_continuous(self, tol: float = 1e-6) -> bool:
        return all(gap <= tol for gap, _ in self.joint_errors())

    def is_g1_continuous(self, pos_tol: float = 1e-6, angle_tol: float = 1e-5) -> bool:
        return all(gap <= pos_tol and ang <= angle_tol for gap, ang in self.joint_errors())

    def sample(self, max_step: float = 0.25) -> np.ndarray:
        chunks = []
        for idx, seg in enumerate(self.segments):
            pts = seg.sample(max_step=max_step)
            chunks.append(pts if idx == 0 else pts[1:])
        return np.vstack(chunks)

    def distance_and_param(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Minimum Euclidean distance to the path and normalized arc-length parameter s in [0, 1]."""
        q = np.asarray(pts, dtype=float)
        lengths = [max(s.length(), EPS) for s in self.segments]
        total = float(sum(lengths))
        cum = 0.0
        best_d = np.full(q.shape[:-1], np.inf, dtype=float)
        best_s = np.zeros(q.shape[:-1], dtype=float)
        for seg, seg_len in zip(self.segments, lengths):
            d, t = seg.distance_and_param(q)
            s_global = (cum + t * seg_len) / total
            better = d < best_d
            best_d = np.where(better, d, best_d)
            best_s = np.where(better, s_global, best_s)
            cum += seg_len
        return best_d, best_s

    def distance(self, pts: np.ndarray) -> np.ndarray:
        return self.distance_and_param(pts)[0]

    def transform(self, M: np.ndarray, offset=(0.0, 0.0)) -> StrokePath:
        M_arr = np.asarray(M, dtype=float)
        off = _vec2(offset)
        return StrokePath((s.transform(M_arr, off) for s in self.segments), closed=self.closed)

    def translate(self, dx: float, dy: float) -> StrokePath:
        return self.transform(np.eye(2), (dx, dy))

    def rotate(self, angle_rad: float, center=(0.0, 0.0)) -> StrokePath:
        c = _vec2(center)
        co, si = float(np.cos(angle_rad)), float(np.sin(angle_rad))
        R = np.array([[co, -si], [si, co]])
        return self.transform(R, c - c @ R.T)

    def scale(self, factor: float, center=(0.0, 0.0)) -> StrokePath:
        c = _vec2(center)
        S = float(factor) * np.eye(2)
        return self.transform(S, c - c @ S.T)

    def reversed(self) -> StrokePath:
        return StrokePath((s.reversed() for s in reversed(self.segments)), closed=self.closed)


class PathBuilder:
    """Fluent builder that maintains position and tangent to guarantee G1 continuity."""

    def __init__(self, start=(0.0, 0.0), heading: float | Sequence[float] = 0.0):
        self._pos = _vec2(start)
        if np.ndim(heading) == 0:
            a = float(heading)
            self._tan = np.array([np.cos(a), np.sin(a)], dtype=float)
        else:
            self._tan = _unit(_vec2(heading))
        self._start_pos = self._pos.copy()
        self._start_tan = self._tan.copy()
        self._segments: list[Segment] = []

    @property
    def pos(self) -> np.ndarray:
        return self._pos.copy()

    @property
    def tangent(self) -> np.ndarray:
        return self._tan.copy()

    def forward(self, distance: float) -> PathBuilder:
        """Advance straight along the current tangent (preserves G1 continuity)."""
        if abs(distance) <= EPS:
            return self
        if distance < 0:
            raise ValueError("forward distance must be >= 0 for G1 tangent preservation")
        p1 = self._pos + float(distance) * self._tan
        seg = Line(self._pos, p1)
        self._segments.append(seg)
        self._pos = p1
        return self

    def arc_turn(self, sweep_rad: float, radius: float) -> PathBuilder:
        """Turn by signed angle sweep_rad (>0 left/CCW, <0 right/CW) with given radius > 0."""
        if radius <= 0:
            raise ValueError("arc_turn radius must be > 0")
        if abs(sweep_rad) <= EPS:
            return self
        # Split turns >= pi into halves so each Arc stays comfortably well-conditioned
        max_chunk = 0.75 * np.pi
        n_chunks = max(1, int(np.ceil(abs(sweep_rad) / max_chunk)))
        d_sw = float(sweep_rad) / n_chunks
        for _ in range(n_chunks):
            left_normal = np.array([-self._tan[1], self._tan[0]])
            s = 1.0 if d_sw > 0 else -1.0
            center = self._pos + s * float(radius) * left_normal
            theta0 = float(np.arctan2(self._pos[1] - center[1], self._pos[0] - center[0]))
            seg = Arc.from_center(center, radius, theta0, d_sw)
            self._segments.append(seg)
            self._pos = seg.end
            self._tan = seg.end_tangent()
        return self

    def spiral_turn(self, total_sweep_rad: float, r_start: float, r_end: float, steps: int = 8) -> PathBuilder:
        """G1 multi-center spiral scroll (classic horn-scroll volute) tapering radius r_start -> r_end."""
        if steps < 1:
            raise ValueError("steps must be >= 1")
        d_sw = float(total_sweep_rad) / steps
        # Geometric radius interpolation keeps curvature transitions smooth and proportional
        radii = np.geomspace(float(r_start), float(r_end), steps)
        for r in radii:
            self.arc_turn(d_sw, float(r))
        return self

    def arc_to(self, target) -> PathBuilder:
        """Unique G1 circular arc (or line) from current (pos, tangent) to target."""
        p1 = _vec2(target)
        if float(np.linalg.norm(p1 - self._pos)) <= EPS:
            return self
        seg = Arc.from_tangent(self._pos, self._tan, p1)
        self._segments.append(seg)
        self._pos = seg.end
        self._tan = seg.end_tangent()
        return self

    def biarc_to(self, target, end_heading: float | Sequence[float]) -> PathBuilder:
        """G1 biarc from current (pos, tangent) to target with specified end tangent/heading."""
        p1 = _vec2(target)
        if np.ndim(end_heading) == 0:
            a = float(end_heading)
            t1 = np.array([np.cos(a), np.sin(a)], dtype=float)
        else:
            t1 = _unit(_vec2(end_heading))
        segs = biarc(self._pos, self._tan, p1, t1)
        self._segments.extend(segs)
        if segs:
            self._pos = segs[-1].end
            self._tan = segs[-1].end_tangent()
        return self

    def bezier_to(
        self,
        target,
        end_heading: float | Sequence[float],
        speed0: float | None = None,
        speed1: float | None = None,
    ) -> PathBuilder:
        """G1 cubic Bezier from current (pos, tangent) to target with specified end tangent."""
        p1 = _vec2(target)
        if np.ndim(end_heading) == 0:
            a = float(end_heading)
            t1 = np.array([np.cos(a), np.sin(a)], dtype=float)
        else:
            t1 = _unit(_vec2(end_heading))
        seg = CubicBezier.from_hermite(self._pos, self._tan, p1, t1, speed0=speed0, speed1=speed1)
        self._segments.append(seg)
        self._pos = seg.end
        self._tan = seg.end_tangent()
        return self

    def line_to(self, target) -> PathBuilder:
        """Straight segment to target (creates a C0 corner unless collinear with tangent)."""
        p1 = _vec2(target)
        if float(np.linalg.norm(p1 - self._pos)) <= EPS:
            return self
        seg = Line(self._pos, p1)
        self._segments.append(seg)
        self._pos = seg.end
        self._tan = seg.end_tangent()
        return self

    def close_g1(self) -> StrokePath:
        """Close back to start with a G1 biarc matching the initial start tangent."""
        if float(np.linalg.norm(self._pos - self._start_pos)) > 1e-7:
            self.biarc_to(self._start_pos, self._start_tan)
        return StrokePath(self._segments, closed=True)

    def build(self, closed: bool = False) -> StrokePath:
        return StrokePath(self._segments, closed=closed)


def g1_spline(
    points: Sequence[Sequence[float]],
    tangents: Sequence[Sequence[float] | None] | None = None,
    closed: bool = False,
    method: str = "biarc",
) -> StrokePath:
    """Construct a G1-continuous path interpolating waypoints via biarcs or Hermite Beziers."""
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 2:
        raise ValueError("points must have shape (N, 2) with N >= 2")
    est = _estimate_tangents(pts, closed=closed)
    if tangents is not None:
        if len(tangents) != len(pts):
            raise ValueError("tangents must have the same length as points")
        for i, t in enumerate(tangents):
            if t is not None:
                est[i] = _unit(_vec2(t))

    n = len(pts)
    n_spans = n if closed else n - 1
    segs: list[Segment] = []
    for i in range(n_spans):
        j = (i + 1) % n
        if method == "biarc":
            segs.extend(biarc(pts[i], est[i], pts[j], est[j]))
        elif method == "bezier":
            segs.append(CubicBezier.from_hermite(pts[i], est[i], pts[j], est[j]))
        else:
            raise ValueError(f"unknown spline method {method!r}; choose 'biarc' or 'bezier'")
    return StrokePath(segs, closed=closed)


# ---------------------------------------------------------------------------
# 2D SDF Patterns (strokes, filled contours, CSG booleans)
# ---------------------------------------------------------------------------


class Pattern2D:
    """Composable 2D signed distance field: negative inside solid ornament, positive outside."""

    def sdf(self, pts: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def __call__(self, pts: np.ndarray) -> np.ndarray:
        return self.sdf(pts)

    def __or__(self, other: Pattern2D) -> Pattern2D:
        return Union2D((self, other))

    def __and__(self, other: Pattern2D) -> Pattern2D:
        return Intersection2D((self, other))

    def __sub__(self, other: Pattern2D) -> Pattern2D:
        return Difference2D(self, other)

    def __invert__(self) -> Pattern2D:
        return Complement2D(self)

    def offset(self, delta: float) -> Pattern2D:
        """Outward offset by delta (>0 thickens, <0 erodes)."""
        return FunctionalPattern2D(lambda pts: self.sdf(pts) - float(delta))

    def smooth_union(self, other: Pattern2D, radius: float = 0.25) -> Pattern2D:
        k = max(float(radius), EPS)

        def _eval(pts: np.ndarray) -> np.ndarray:
            a = self.sdf(pts)
            b = other.sdf(pts)
            h = np.maximum(k - np.abs(a - b), 0.0) / k
            return np.minimum(a, b) - 0.25 * k * h * h

        return FunctionalPattern2D(_eval)

    def transform(self, M: np.ndarray, offset=(0.0, 0.0)) -> Pattern2D:
        """Apply similarity transform x' = M x + offset (scales SDF values by |det M|^{1/2})."""
        M_arr = np.asarray(M, dtype=float)
        off = _vec2(offset)
        scale, _ = _similarity_scale_and_det(M_arr)
        if scale <= EPS:
            raise ValueError("transform matrix M must be invertible")
        M_inv = np.linalg.inv(M_arr)

        def _eval(pts: np.ndarray) -> np.ndarray:
            q = (np.asarray(pts, dtype=float) - off) @ M_inv.T
            return scale * self.sdf(q)

        return FunctionalPattern2D(_eval)

    def translate(self, dx: float, dy: float) -> Pattern2D:
        return self.transform(np.eye(2), (dx, dy))

    def rotate(self, angle_rad: float, center=(0.0, 0.0)) -> Pattern2D:
        c = _vec2(center)
        co, si = float(np.cos(angle_rad)), float(np.sin(angle_rad))
        R = np.array([[co, -si], [si, co]])
        return self.transform(R, c - c @ R.T)

    def scale(self, factor: float, center=(0.0, 0.0)) -> Pattern2D:
        c = _vec2(center)
        S = float(factor) * np.eye(2)
        return self.transform(S, c - c @ S.T)

    def paths(self) -> list[StrokePath]:
        """Underlying centerline / boundary paths when available (for curve wrapping)."""
        return []


@dataclass(frozen=True)
class FunctionalPattern2D(Pattern2D):
    fn: Callable[[np.ndarray], np.ndarray]
    _paths: tuple[StrokePath, ...] = ()

    def sdf(self, pts: np.ndarray) -> np.ndarray:
        return self.fn(np.asarray(pts, dtype=float))

    def paths(self) -> list[StrokePath]:
        return list(self._paths)


@dataclass(frozen=True)
class Stroke(Pattern2D):
    """Thickened 2D stroke along a StrokePath, with constant or tapered width."""

    path: StrokePath
    width: float | tuple[float, float] | Callable[[np.ndarray], np.ndarray] = 1.0

    def half_width(self, s: float | np.ndarray) -> np.ndarray:
        """Half the stroke's width at normalized path parameter s in [0, 1], same shape as s."""
        s = np.asarray(s, dtype=float)
        if callable(self.width):
            w = np.asarray(self.width(s), dtype=float)
        elif isinstance(self.width, tuple):
            w0, w1 = float(self.width[0]), float(self.width[1])
            w = w0 + (w1 - w0) * s
        else:
            w = float(self.width)
        return np.broadcast_to(0.5 * w, s.shape)

    def sdf(self, pts: np.ndarray) -> np.ndarray:
        d, s = self.path.distance_and_param(pts)
        return d - self.half_width(s)

    def transform(self, M: np.ndarray, offset=(0.0, 0.0)) -> Stroke:
        M_arr = np.asarray(M, dtype=float)
        scale, _ = _similarity_scale_and_det(M_arr)
        new_path = self.path.transform(M_arr, offset)
        if callable(self.width):
            fn = self.width
            new_w: float | tuple[float, float] | Callable[[np.ndarray], np.ndarray] = (
                lambda s: scale * np.asarray(fn(s), dtype=float)
            )
        elif isinstance(self.width, tuple):
            new_w = (scale * float(self.width[0]), scale * float(self.width[1]))
        else:
            new_w = scale * float(self.width)
        return Stroke(new_path, width=new_w)

    def paths(self) -> list[StrokePath]:
        return [self.path]


class FilledRegion(Pattern2D):
    """Exact-boundary signed distance field for the interior of a closed StrokePath."""

    def __init__(self, boundary: StrokePath, sample_step: float = 0.05):
        if not boundary.closed:
            raise ValueError("FilledRegion requires a closed StrokePath")
        self.boundary = boundary
        self._sample_step = float(sample_step)
        poly = boundary.sample(max_step=self._sample_step)
        if np.linalg.norm(poly[0] - poly[-1]) > 1e-8:
            poly = np.vstack([poly, poly[:1]])
        self._poly = poly

    def _inside_mask(self, pts: np.ndarray) -> np.ndarray:
        """Vectorized winding-number interior test against dense boundary polyline."""
        q = pts.reshape(-1, 2)
        a = self._poly[:-1]  # (M, 2)
        b = self._poly[1:]   # (M, 2)
        ay = a[None, :, 1]
        by = b[None, :, 1]
        qy = q[:, None, 1]
        qx = q[:, None, 0]

        up = (ay <= qy) & (by > qy)
        down = (ay > qy) & (by <= qy)
        cross = (b[None, :, 0] - a[None, :, 0]) * (qy - ay) - (qx - a[None, :, 0]) * (by - ay)
        wn = np.sum(up & (cross > 0.0), axis=-1, dtype=int) - np.sum(
            down & (cross < 0.0), axis=-1, dtype=int
        )
        return (wn != 0).reshape(pts.shape[:-1])

    def sdf(self, pts: np.ndarray) -> np.ndarray:
        q = np.asarray(pts, dtype=float)
        d = self.boundary.distance(q)
        sign = np.where(self._inside_mask(q), -1.0, 1.0)
        return sign * d

    def transform(self, M: np.ndarray, offset=(0.0, 0.0)) -> FilledRegion:
        M_arr = np.asarray(M, dtype=float)
        scale, _ = _similarity_scale_and_det(M_arr)
        return FilledRegion(
            self.boundary.transform(M_arr, offset),
            sample_step=max(1e-4, scale * self._sample_step),
        )

    def paths(self) -> list[StrokePath]:
        return [self.boundary]


@dataclass(frozen=True)
class Union2D(Pattern2D):
    children: tuple[Pattern2D, ...]

    def __init__(self, children: Iterable[Pattern2D]):
        flat: list[Pattern2D] = []
        for c in children:
            if isinstance(c, Union2D):
                flat.extend(c.children)
            else:
                flat.append(c)
        if not flat:
            raise ValueError("Union2D requires at least one child")
        object.__setattr__(self, "children", tuple(flat))

    def sdf(self, pts: np.ndarray) -> np.ndarray:
        q = np.asarray(pts, dtype=float)
        out = self.children[0].sdf(q)
        for child in self.children[1:]:
            out = np.minimum(out, child.sdf(q))
        return out

    def transform(self, M: np.ndarray, offset=(0.0, 0.0)) -> Union2D:
        return Union2D(c.transform(M, offset) for c in self.children)

    def paths(self) -> list[StrokePath]:
        out: list[StrokePath] = []
        for c in self.children:
            out.extend(c.paths())
        return out


@dataclass(frozen=True)
class Intersection2D(Pattern2D):
    children: tuple[Pattern2D, ...]

    def __init__(self, children: Iterable[Pattern2D]):
        flat = tuple(children)
        if not flat:
            raise ValueError("Intersection2D requires at least one child")
        object.__setattr__(self, "children", flat)

    def sdf(self, pts: np.ndarray) -> np.ndarray:
        q = np.asarray(pts, dtype=float)
        out = self.children[0].sdf(q)
        for child in self.children[1:]:
            out = np.maximum(out, child.sdf(q))
        return out

    def transform(self, M: np.ndarray, offset=(0.0, 0.0)) -> Intersection2D:
        return Intersection2D(c.transform(M, offset) for c in self.children)

    def paths(self) -> list[StrokePath]:
        out: list[StrokePath] = []
        for c in self.children:
            out.extend(c.paths())
        return out


@dataclass(frozen=True)
class Difference2D(Pattern2D):
    base: Pattern2D
    cut: Pattern2D

    def sdf(self, pts: np.ndarray) -> np.ndarray:
        q = np.asarray(pts, dtype=float)
        return np.maximum(self.base.sdf(q), -self.cut.sdf(q))

    def transform(self, M: np.ndarray, offset=(0.0, 0.0)) -> Difference2D:
        return Difference2D(self.base.transform(M, offset), self.cut.transform(M, offset))

    def paths(self) -> list[StrokePath]:
        return self.base.paths()


@dataclass(frozen=True)
class Complement2D(Pattern2D):
    child: Pattern2D

    def sdf(self, pts: np.ndarray) -> np.ndarray:
        return -self.child.sdf(pts)

    def transform(self, M: np.ndarray, offset=(0.0, 0.0)) -> Complement2D:
        return Complement2D(self.child.transform(M, offset))
