"""Conformal UV parameterizations and 3D SDF surface mapping.

Pure NumPy, zero CAD dependencies. Provides conformal charts (g_uu == g_vv == lambda^2,
g_uv == 0) and exact/metric-corrected 3D SDF composition (emboss, deboss, openwork shell)
for:
  - CylinderSurface:     closed rings and cylindrical bands (isometric, lambda == 1)
  - RevolvedSurface:     arbitrary profiles (r(s), z(s)), including the Soyombo
                         flame/sun/moon body, flared cuffs, and domed rings
                         (exact Mercator meridian integral d(mu) = ds / r(s))
  - DomedCuffSurface:    doubly-curved barrel or saddle penannular cuffs
  - EllipticCuffSurface: anatomical oval C-cuffs parameterized by ellipse arc length
                         (isometric, lambda == 1)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

from .strokes import EPS, Pattern2D, StrokePath
from .symmetry import FriezeGroup, WallpaperGroup


@dataclass(frozen=True)
class SurfaceProjection:
    """Result of projecting 3D points onto a conformal surface chart.

    Attributes:
        u:     circumferential / primary conformal coordinate, shape (...)
        v:     meridional / axial conformal coordinate, shape (...)
        h:     signed normal distance from surface (h=0 on surface, >0 outside), shape (...)
        scale: local conformal scale factor lambda = ||dX/du|| = ||dX/dv||, shape (...)
    """

    u: np.ndarray
    v: np.ndarray
    h: np.ndarray
    scale: np.ndarray


class ConformalSurface:
    """Base interface for 3D surfaces equipped with a conformal (u, v) chart."""

    u_period: float | None = None  # non-None when periodic around u (e.g. 2*pi*R_ref)

    def eval(self, u: float | np.ndarray, v: float | np.ndarray, h: float | np.ndarray = 0.0) -> np.ndarray:
        """Map conformal coordinates (u, v) and normal offset h to 3D points (..., 3)."""
        raise NotImplementedError

    def normal(self, u: float | np.ndarray, v: float | np.ndarray) -> np.ndarray:
        """Outward unit surface normal at (u, v), shape (..., 3)."""
        eps = 1e-5
        p0 = self.eval(u, v, 0.0)
        p1 = self.eval(u, v, eps)
        d = (p1 - p0) / eps
        n = np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), EPS)
        return d / n

    def smooth_normal(self, u: float | np.ndarray, v: float | np.ndarray) -> np.ndarray:
        """Outward unit normal of the smooth surface the chart stands for, shape (..., 3).

        The chart's own normal, except where that is faceted (see RevolvedSurface).
        """
        return self.normal(u, v)

    def project(self, pts: np.ndarray) -> SurfaceProjection:
        """Project 3D points (..., 3) to (u, v, h, scale)."""
        raise NotImplementedError

    def metric_tensor(
        self, u: float | np.ndarray, v: float | np.ndarray, eps: float = 1e-5
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """First fundamental form (E, F, G) via central differences of eval(u, v, 0).

        On a conformal chart, E == G == scale^2 and F == 0.
        """
        u_arr, v_arr = np.broadcast_arrays(np.asarray(u, dtype=float), np.asarray(v, dtype=float))
        xu = (self.eval(u_arr + eps, v_arr, 0.0) - self.eval(u_arr - eps, v_arr, 0.0)) / (2.0 * eps)
        xv = (self.eval(u_arr, v_arr + eps, 0.0) - self.eval(u_arr, v_arr - eps, 0.0)) / (2.0 * eps)
        E = np.sum(xu * xu, axis=-1)
        F = np.sum(xu * xv, axis=-1)
        G = np.sum(xv * xv, axis=-1)
        return E, F, G

    def map_path(self, path: StrokePath, h: float = 0.0, max_step: float = 0.15) -> np.ndarray:
        """Wrap a 2D StrokePath in (u, v) space onto a 3D polyline (N, 3) at normal height h."""
        uv = path.sample(max_step=max_step)
        return self.eval(uv[:, 0], uv[:, 1], h=h)

    def map_paths(
        self, paths: Iterable[StrokePath], h: float = 0.0, max_step: float = 0.15
    ) -> list[np.ndarray]:
        return [self.map_path(p, h=h, max_step=max_step) for p in paths]


# ---------------------------------------------------------------------------
# 1. CylinderSurface (Rings & Cylindrical Bands)
# ---------------------------------------------------------------------------


class CylinderSurface(ConformalSurface):
    """Right circular cylinder of radius R around the z-axis (exact isometry, lambda == 1)."""

    def __init__(self, radius: float, height: float | None = None):
        if radius <= 0:
            raise ValueError("radius must be > 0")
        self.radius = float(radius)
        self.height = None if height is None else float(height)
        self.u_period = 2.0 * np.pi * self.radius

    def eval(self, u: float | np.ndarray, v: float | np.ndarray, h: float | np.ndarray = 0.0) -> np.ndarray:
        u_a, v_a, h_a = np.broadcast_arrays(
            np.asarray(u, dtype=float), np.asarray(v, dtype=float), np.asarray(h, dtype=float)
        )
        theta = u_a / self.radius
        r = self.radius + h_a
        return np.stack([r * np.cos(theta), r * np.sin(theta), v_a], axis=-1)

    def project(self, pts: np.ndarray) -> SurfaceProjection:
        p = np.asarray(pts, dtype=float)
        rho = np.hypot(p[..., 0], p[..., 1])
        theta = np.arctan2(p[..., 1], p[..., 0])
        u = self.radius * theta
        v = p[..., 2]
        h = rho - self.radius
        scale = np.ones_like(h)
        return SurfaceProjection(u=u, v=v, h=h, scale=scale)

    def ring_shell_sdf(self, pts: np.ndarray, thickness: float, height: float | None = None) -> np.ndarray:
        """Exact 3D Euclidean SDF of a cylindrical ring blank of wall `thickness` and `height`."""
        H = self.height if height is None else float(height)
        if H is None:
            raise ValueError("ring_shell_sdf requires height (on CylinderSurface or as argument)")
        proj = self.project(pts)
        d_rad = np.abs(proj.h) - 0.5 * float(thickness)
        d_ax = np.abs(proj.v) - 0.5 * H
        return _op_intersect_euclidean(d_rad, d_ax)


# ---------------------------------------------------------------------------
# 2. RevolvedSurface (Soyombo body, domed rings, flared cuffs)
# ---------------------------------------------------------------------------


class RevolvedSurface(ConformalSurface):
    """Surface of revolution from an (r, z) meridian polyline, revolved around z.

    Uses the exact segment-wise logarithmic Mercator integral:
        u = R_ref * theta,   v = R_ref * int (ds / r(s))
    giving E == G == (r / R_ref)^2 and F == 0 identically on every cone frustum segment
    where r > r_min. When `closed_solid=True`, `project(pts).h` is the exact 3D Euclidean
    signed distance field of the closed revolved solid (including flat end caps, excluding
    the interior z-axis).
    """

    def __init__(
        self,
        profile_rz: Sequence[Sequence[float]],
        r_ref: float | None = None,
        closed_solid: bool = True,
        pole_tol_ratio: float = 1e-3,
    ):
        prof = np.asarray(profile_rz, dtype=float)
        if prof.ndim != 2 or prof.shape[1] != 2 or len(prof) < 2:
            raise ValueError("profile_rz must have shape (M, 2) with M >= 2")
        if np.any(prof[:, 0] < -1e-9):
            raise ValueError("profile radii r must be >= 0")
        prof = prof.copy()
        prof[:, 0] = np.maximum(prof[:, 0], 0.0)

        # Drop zero-length consecutive duplicates
        diffs = np.diff(prof, axis=0)
        ds = np.linalg.norm(diffs, axis=1)
        keep = np.concatenate([[True], ds > 1e-11])
        prof = prof[keep]
        if len(prof) < 2:
            raise ValueError("profile_rz has zero arc length")

        self.profile = prof
        self.closed_solid = bool(closed_solid)

        diffs = np.diff(prof, axis=0)
        self._seg_ds = np.linalg.norm(diffs, axis=1)  # (K,)
        self._s_nodes = np.concatenate([[0.0], np.cumsum(self._seg_ds)])  # (K+1,)
        self.arc_length = float(self._s_nodes[-1])

        # Reference radius: arc-length-weighted mean radius if omitted
        r0 = prof[:-1, 0]
        r1 = prof[1:, 0]
        mean_r = float(np.sum(0.5 * (r0 + r1) * self._seg_ds) / self.arc_length)
        self.r_ref = float(mean_r if r_ref is None else r_ref)
        if self.r_ref <= 0:
            raise ValueError("r_ref must be > 0")
        self.u_period = 2.0 * np.pi * self.r_ref
        self._r_min = max(float(pole_tol_ratio) * self.r_ref, 1e-6)

        # Exact piecewise conformal coordinate mu(s) = int_0^s d(sigma) / max(r(sigma), r_min)
        # Split any segment that crosses r_min so each subsegment is either purely >= r_min
        # (exact analytic exponential conformal chart) or purely <= r_min (clamped pole cap).
        sub_r0, sub_r1, sub_z0, sub_z1, sub_s0, sub_ds, sub_clamped = [], [], [], [], [], [], []
        for j in range(len(self._seg_ds)):
            ra, rb = float(r0[j]), float(r1[j])
            za, zb = float(prof[j, 1]), float(prof[j + 1, 1])
            sa, dlen = float(self._s_nodes[j]), float(self._seg_ds[j])
            rm = self._r_min
            if (ra - rm) * (rb - rm) < -1e-15:
                # Linear crossing at fraction f in (0, 1)
                f = (rm - ra) / (rb - ra)
                zm = za + f * (zb - za)
                sm = sa + f * dlen
                sub_r0.extend([ra, rm])
                sub_r1.extend([rm, rb])
                sub_z0.extend([za, zm])
                sub_z1.extend([zm, zb])
                sub_s0.extend([sa, sm])
                sub_ds.extend([f * dlen, (1.0 - f) * dlen])
                sub_clamped.extend([ra < rm, rb < rm])
            else:
                sub_r0.append(ra)
                sub_r1.append(rb)
                sub_z0.append(za)
                sub_z1.append(zb)
                sub_s0.append(sa)
                sub_ds.append(dlen)
                sub_clamped.append(max(ra, rb) <= rm + 1e-15)

        self._sub_r0 = np.asarray(sub_r0, dtype=float)
        self._sub_r1 = np.asarray(sub_r1, dtype=float)
        self._sub_z0 = np.asarray(sub_z0, dtype=float)
        self._sub_z1 = np.asarray(sub_z1, dtype=float)
        self._sub_s0 = np.asarray(sub_s0, dtype=float)
        self._sub_ds = np.asarray(sub_ds, dtype=float)
        self._sub_clamped = np.asarray(sub_clamped, dtype=bool)

        d_mu = np.empty(len(self._sub_ds), dtype=float)
        for j in range(len(self._sub_ds)):
            if self._sub_clamped[j]:
                d_mu[j] = self._sub_ds[j] / self._r_min
            else:
                ra, rb = self._sub_r0[j], self._sub_r1[j]
                if abs(rb - ra) < 1e-10:
                    d_mu[j] = self._sub_ds[j] / (0.5 * (ra + rb))
                else:
                    d_mu[j] = self._sub_ds[j] * np.log(rb / ra) / (rb - ra)

        self._mu_nodes = np.concatenate([[0.0], np.cumsum(d_mu)])
        self._v_nodes = self.r_ref * self._mu_nodes
        self.v_range = (0.0, float(self._v_nodes[-1]))

        # Outward unit normal per subsegment: profile goes bottom -> top => (dz/ds, -dr/ds)
        dr = self._sub_r1 - self._sub_r0
        dz = self._sub_z1 - self._sub_z0
        # Orient normals outward (+r when dz > 0; if profile runs top->bottom, flip so radial mean > 0)
        orient = 1.0 if (prof[-1, 1] >= prof[0, 1]) else -1.0
        self._sub_nr = orient * (dz / self._sub_ds)
        self._sub_nz = orient * (-dr / self._sub_ds)
        # Their angles at the subsegments' midpoints, where a sampled curve's chord is parallel
        # to the curve: meridian() interpolates between these
        self._mid_s = self._sub_s0 + 0.5 * self._sub_ds
        self._mid_angle = np.unwrap(np.arctan2(self._sub_nz, self._sub_nr))

        # Boundary segments for 3D Euclidean distance in (rho, z):
        # profile segments + optional bottom/top flat disks (never the interior rho=0 axis!)
        b_a = [prof[:-1]]
        b_b = [prof[1:]]
        b_s0 = [self._s_nodes[:-1]]
        b_ds = [self._seg_ds]
        if self.closed_solid:
            if prof[0, 0] > 1e-9:
                b_a.append(np.array([[0.0, prof[0, 1]]]))
                b_b.append(np.array([[prof[0, 0], prof[0, 1]]]))
                b_s0.append(np.array([0.0]))
                b_ds.append(np.array([0.0]))
            if prof[-1, 0] > 1e-9:
                b_a.append(np.array([[prof[-1, 0], prof[-1, 1]]]))
                b_b.append(np.array([[0.0, prof[-1, 1]]]))
                b_s0.append(np.array([self.arc_length]))
                b_ds.append(np.array([0.0]))

        self._bnd_a = np.vstack(b_a)
        self._bnd_b = np.vstack(b_b)
        self._bnd_s0 = np.concatenate(b_s0)
        self._bnd_ds = np.concatenate(b_ds)

        # Closed meridian polygon in (rho, z) for winding-number interior sign
        self._meridian_poly = np.vstack(
            [[0.0, prof[0, 1]], prof, [0.0, prof[-1, 1]], [0.0, prof[0, 1]]]
        )

    def _s_to_v_and_scale(self, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        s_clamped = np.clip(s, 0.0, self.arc_length)
        s_ends = self._sub_s0 + self._sub_ds
        idx = np.clip(np.searchsorted(s_ends, s_clamped, side="right"), 0, len(self._sub_ds) - 1)
        ds_local = np.clip(s_clamped - self._sub_s0[idx], 0.0, self._sub_ds[idx])
        frac = ds_local / np.maximum(self._sub_ds[idx], EPS)

        ra = self._sub_r0[idx]
        rb = self._sub_r1[idx]
        r_val = ra + frac * (rb - ra)
        clamped = self._sub_clamped[idx]

        dr = rb - ra
        flat = np.abs(dr) < 1e-10
        safe_ra = np.maximum(ra, self._r_min)
        safe_r = np.maximum(r_val, self._r_min)
        safe_dr = np.where(flat, 1.0, dr)
        log_term = self._sub_ds[idx] * np.log(safe_r / safe_ra) / safe_dr
        lin_term = ds_local / (0.5 * (safe_ra + safe_r))
        d_mu = np.where(clamped, ds_local / self._r_min, np.where(flat, lin_term, log_term))

        v = self._v_nodes[idx] + self.r_ref * d_mu
        scale = safe_r / self.r_ref
        return v, scale

    def _v_to_sub(self, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(index, fraction along it) of the profile subsegment at v."""
        v_clamped = np.clip(v, 0.0, self._v_nodes[-1])
        idx = np.clip(
            np.searchsorted(self._v_nodes[1:], v_clamped, side="right"),
            0,
            len(self._sub_ds) - 1,
        )
        d_mu = (v_clamped - self._v_nodes[idx]) / self.r_ref
        ra = self._sub_r0[idx]
        rb = self._sub_r1[idx]
        dlen = self._sub_ds[idx]
        clamped = self._sub_clamped[idx]

        k = (rb - ra) / dlen
        flat = np.abs(rb - ra) < 1e-10
        safe_k = np.where(flat, 1.0, k)
        # Exact inverse of logarithmic Mercator integral: r(mu) = ra * exp(k * d_mu)
        r_exp = ra * np.exp(np.clip(safe_k * d_mu, -50.0, 50.0))
        ds_exp = (r_exp - ra) / safe_k
        ds_flat = ra * d_mu
        ds_clamp = self._r_min * d_mu

        ds_local = np.where(clamped, ds_clamp, np.where(flat, ds_flat, ds_exp))
        return idx, np.clip(ds_local / dlen, 0.0, 1.0)

    def _sub_rz(self, idx: np.ndarray, frac: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return (self._sub_r0[idx] + frac * (self._sub_r1[idx] - self._sub_r0[idx]),
                self._sub_z0[idx] + frac * (self._sub_z1[idx] - self._sub_z0[idx]))

    def meridian(
        self, v: float | np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(r, z, nr, nz) at v: the point on the profile and the smooth outward unit normal.

        eval() and normal() use the profile polyline's own normal, constant along each segment.
        This one turns continuously from segment midpoint to segment midpoint, so for a
        profile sampled from a smooth curve it is the curve's normal (to second order in the
        step; only within half a segment of the profile's ends is it the segment's). Corners
        in the profile are rounded off over the halves of the segments that meet there.
        v is clamped to the profile.
        """
        idx, frac = self._v_to_sub(np.asarray(v, dtype=float))
        r, z = self._sub_rz(idx, frac)
        s = self._sub_s0[idx] + frac * self._sub_ds[idx]
        angle = np.interp(s, self._mid_s, self._mid_angle)
        return r, z, np.cos(angle), np.sin(angle)

    def smooth_normal(self, u: float | np.ndarray, v: float | np.ndarray) -> np.ndarray:
        u_a, v_a = np.broadcast_arrays(np.asarray(u, dtype=float), np.asarray(v, dtype=float))
        _, _, nr, nz = self.meridian(v_a)
        theta = u_a / self.r_ref
        return np.stack([nr * np.cos(theta), nr * np.sin(theta), nz], axis=-1)

    def eval(self, u: float | np.ndarray, v: float | np.ndarray, h: float | np.ndarray = 0.0) -> np.ndarray:
        u_a, v_a, h_a = np.broadcast_arrays(
            np.asarray(u, dtype=float), np.asarray(v, dtype=float), np.asarray(h, dtype=float)
        )
        idx, frac = self._v_to_sub(v_a)
        r, z = self._sub_rz(idx, frac)
        nr, nz = self._sub_nr[idx], self._sub_nz[idx]
        theta = u_a / self.r_ref
        rho = r + h_a * nr
        zz = z + h_a * nz
        return np.stack([rho * np.cos(theta), rho * np.sin(theta), zz], axis=-1)

    def _inside_meridian(self, rho: np.ndarray, z: np.ndarray) -> np.ndarray:
        # Nudge exact axis queries (rho == 0) slightly positive so interior axis points test inside
        qx = np.maximum(rho.ravel(), 1e-9)[:, None]
        qy = z.ravel()[:, None]
        poly = self._meridian_poly
        a = poly[:-1]
        b = poly[1:]
        ay = a[None, :, 1]
        by = b[None, :, 1]
        up = (ay <= qy) & (by > qy)
        down = (ay > qy) & (by <= qy)
        cross = (b[None, :, 0] - a[None, :, 0]) * (qy - ay) - (qx - a[None, :, 0]) * (by - ay)
        wn = np.sum(up & (cross > 0.0), axis=-1, dtype=int) - np.sum(
            down & (cross < 0.0), axis=-1, dtype=int
        )
        return (wn != 0).reshape(rho.shape)

    def project(self, pts: np.ndarray) -> SurfaceProjection:
        p = np.asarray(pts, dtype=float)
        orig_shape = p.shape[:-1]
        pf = p.reshape(-1, 3)

        rho = np.hypot(pf[:, 0], pf[:, 1])
        theta = np.arctan2(pf[:, 1], pf[:, 0])
        rz = np.column_stack([rho, pf[:, 2]])  # (N, 2)

        # Closest point on full 3D solid boundary (profile + caps) for exact 3D Euclidean h
        va = self._bnd_a  # (M, 2)
        vb = self._bnd_b - va
        vv = np.maximum(np.sum(vb * vb, axis=-1), EPS * EPS)
        diff = rz[:, None, :] - va[None, :, :]
        t_bnd = np.clip(np.sum(diff * vb[None, :, :], axis=-1) / vv[None, :], 0.0, 1.0)
        proj_bnd = va[None, :, :] + t_bnd[..., None] * vb[None, :, :]
        d2_bnd = np.sum((rz[:, None, :] - proj_bnd) ** 2, axis=-1)
        min_idx = np.argmin(d2_bnd, axis=-1)
        dist = np.sqrt(d2_bnd[np.arange(len(pf)), min_idx])

        # Closest point on profile meridian alone for smooth conformal (v, scale) coordinates
        n_prof = len(self._seg_ds)
        d2_prof = d2_bnd[:, :n_prof]
        p_idx = np.argmin(d2_prof, axis=-1)
        t_prof = t_bnd[np.arange(len(pf)), p_idx]
        s_star = self._s_nodes[p_idx] + t_prof * self._seg_ds[p_idx]
        v, scale = self._s_to_v_and_scale(s_star)

        if self.closed_solid:
            sign = np.where(self._inside_meridian(rho, pf[:, 2]), -1.0, 1.0)
            h = sign * dist
        else:
            # Signed normal distance to open revolved shell
            p_proj = proj_bnd[np.arange(len(pf)), p_idx]
            seg_v = vb[p_idx]
            seg_l = np.maximum(np.linalg.norm(seg_v, axis=-1), EPS)
            orient = 1.0 if (self.profile[-1, 1] >= self.profile[0, 1]) else -1.0
            n_rz = orient * np.column_stack([seg_v[:, 1] / seg_l, -seg_v[:, 0] / seg_l])
            dot_n = np.sum((rz - p_proj) * n_rz, axis=-1)
            sign = np.where(dot_n >= 0.0, 1.0, -1.0)
            h = sign * np.sqrt(d2_prof[np.arange(len(pf)), p_idx])

        u = self.r_ref * theta
        return SurfaceProjection(
            u=u.reshape(orig_shape),
            v=v.reshape(orig_shape),
            h=h.reshape(orig_shape),
            scale=scale.reshape(orig_shape),
        )


# ---------------------------------------------------------------------------
# 3. Curved Cuffs: DomedCuffSurface (doubly-curved) & EllipticCuffSurface (oval)
# ---------------------------------------------------------------------------


class DomedCuffSurface(RevolvedSurface):
    """Doubly-curved barrel (crown_radius > 0) or saddle (crown_radius < 0) penannular cuff.

    Revolves a circular crown arc of width `width` at mid-wrist radius `wrist_radius`,
    trimmed across an open wrist gap of `open_angle_deg` centered at theta = -pi (x < 0).
    Inherits exact conformal coordinates from RevolvedSurface.
    """

    def __init__(
        self,
        wrist_radius: float = 30.0,
        width: float = 20.0,
        crown_radius: float = 45.0,
        open_angle_deg: float = 65.0,
        n_profile: int = 96,
    ):
        if wrist_radius <= 0 or width <= 0 or abs(crown_radius) <= 0.5 * width:
            raise ValueError("require wrist_radius > 0, width > 0, |crown_radius| > width / 2")
        if not (0.0 <= open_angle_deg < 360.0):
            raise ValueError("open_angle_deg must be in [0, 360)")
        self.wrist_radius = float(wrist_radius)
        self.width = float(width)
        self.crown_radius = float(crown_radius)
        self.open_angle_deg = float(open_angle_deg)

        rc = self.crown_radius
        half_ang = float(np.arcsin(0.5 * self.width / abs(rc)))
        alphas = np.linspace(-half_ang, half_ang, int(n_profile))
        if rc > 0:
            r_prof = self.wrist_radius + rc * (np.cos(alphas) - 1.0)
            z_prof = rc * np.sin(alphas)
        else:
            abs_rc = abs(rc)
            r_prof = self.wrist_radius + abs_rc * (1.0 - np.cos(alphas))
            z_prof = abs_rc * np.sin(alphas)

        super().__init__(
            np.column_stack([r_prof, z_prof]),
            r_ref=self.wrist_radius,
            closed_solid=False,
        )
        # Center v so v = 0 sits on the cuff equator z = 0
        self._v_center = 0.5 * self.v_range[1]
        self.u_span = self.r_ref * np.radians(360.0 - self.open_angle_deg)
        if self.open_angle_deg > 0.0:
            self.u_period = None

    def eval(self, u: float | np.ndarray, v: float | np.ndarray, h: float | np.ndarray = 0.0) -> np.ndarray:
        return super().eval(u, np.asarray(v, dtype=float) + self._v_center, h=h)

    def meridian(
        self, v: float | np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return super().meridian(np.asarray(v, dtype=float) + self._v_center)

    def project(self, pts: np.ndarray) -> SurfaceProjection:
        proj = super().project(pts)
        return SurfaceProjection(u=proj.u, v=proj.v - self._v_center, h=proj.h, scale=proj.scale)

    def band_sdf(self, pts: np.ndarray, thickness: float, corner_radius: float = 1.5) -> np.ndarray:
        """3D SDF of the trimmed penannular domed cuff blank."""
        proj = self.project(pts)
        # Metric-scaled tangential trim box in (u, v)
        du = proj.scale * (np.abs(proj.u) - 0.5 * self.u_span)
        dv = proj.scale * (np.abs(proj.v) - 0.5 * self._v_center * 2.0)
        rf = max(0.0, float(corner_radius))
        d_uv = _rounded_box_2d(du, dv, rf)
        d_h = np.abs(proj.h) - 0.5 * float(thickness)
        return _op_intersect_euclidean(d_uv, d_h)


class EllipticCuffSurface(ConformalSurface):
    """Anatomical oval penannular wrist C-cuff parameterized by ellipse arc length.

    Since X(u, v) = (C_ellipse(u), v) where u is true arc length along the ellipse
    (rx*cos(phi), ry*sin(phi)) and v = z, the surface metric is dSigma^2 = du^2 + dv^2:
    strictly isometric and conformal (lambda == 1 everywhere).
    The wrist opening of `open_angle_deg` sits at phi = -pi/2 (bottom wrist side, -y).
    """

    def __init__(
        self,
        rx: float = 33.0,
        ry: float = 26.0,
        width: float = 18.0,
        open_angle_deg: float = 65.0,
        n_arc: int = 1024,
    ):
        if rx <= 0 or ry <= 0 or width <= 0:
            raise ValueError("rx, ry, width must be > 0")
        if not (0.0 <= open_angle_deg < 360.0):
            raise ValueError("open_angle_deg must be in [0, 360)")
        self.rx = float(rx)
        self.ry = float(ry)
        self.width = float(width)
        self.open_angle_deg = float(open_angle_deg)

        gap_rad = float(np.radians(open_angle_deg))
        # Center active arc at phi = +pi/2 (top of wrist, +y); gap at -pi/2 (3*pi/2)
        half_span = np.pi - 0.5 * gap_rad
        self._phi_min = 0.5 * np.pi - half_span
        self._phi_max = 0.5 * np.pi + half_span

        phis = np.linspace(self._phi_min, self._phi_max, int(n_arc) + 1)
        # Simpson / dense trapezoidal arc-length table on dC/dphi = (-rx*sin, ry*cos)
        speeds = np.hypot(self.rx * np.sin(phis), self.ry * np.cos(phis))
        dphi = np.diff(phis)
        ds = 0.5 * (speeds[:-1] + speeds[1:]) * dphi
        s_cum = np.concatenate([[0.0], np.cumsum(ds)])
        self.arc_length = float(s_cum[-1])
        self._u_table = s_cum - 0.5 * self.arc_length
        self._phi_table = phis
        self.u_period = self.arc_length if open_angle_deg == 0.0 else None

        # Coarse polyline for fast initial closest-point projection before Newton polishing
        self._coarse_phi = np.linspace(self._phi_min, self._phi_max, 193)
        self._coarse_xy = np.column_stack(
            [self.rx * np.cos(self._coarse_phi), self.ry * np.sin(self._coarse_phi)]
        )

    def _phi_from_u(self, u: np.ndarray) -> np.ndarray:
        if self.u_period is not None:
            u_w = np.mod(u + 0.5 * self.arc_length, self.arc_length) - 0.5 * self.arc_length
            return np.interp(u_w, self._u_table, self._phi_table)
        return np.interp(u, self._u_table, self._phi_table)

    def _u_from_phi(self, phi: np.ndarray) -> np.ndarray:
        return np.interp(phi, self._phi_table, self._u_table)

    def _xy_and_normal(self, phi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        c, s = np.cos(phi), np.sin(phi)
        xy = np.stack([self.rx * c, self.ry * s], axis=-1)
        nx = self.ry * c
        ny = self.rx * s
        n_len = np.maximum(np.hypot(nx, ny), EPS)
        n_xy = np.stack([nx / n_len, ny / n_len], axis=-1)
        return xy, n_xy

    def eval(self, u: float | np.ndarray, v: float | np.ndarray, h: float | np.ndarray = 0.0) -> np.ndarray:
        u_a, v_a, h_a = np.broadcast_arrays(
            np.asarray(u, dtype=float), np.asarray(v, dtype=float), np.asarray(h, dtype=float)
        )
        phi = self._phi_from_u(u_a)
        xy, n_xy = self._xy_and_normal(phi)
        xy_h = xy + h_a[..., None] * n_xy
        return np.concatenate([xy_h, v_a[..., None]], axis=-1)

    def project(self, pts: np.ndarray) -> SurfaceProjection:
        p = np.asarray(pts, dtype=float)
        orig_shape = p.shape[:-1]
        pf = p.reshape(-1, 3)
        qxy = pf[:, :2]

        # Coarse nearest vertex on active ellipse arc + 4 safeguarded Newton steps
        d2 = np.sum((qxy[:, None, :] - self._coarse_xy[None, :, :]) ** 2, axis=-1)
        idx = np.argmin(d2, axis=-1)
        phi = self._coarse_phi[idx].copy()

        for _ in range(4):
            c, s = np.cos(phi), np.sin(phi)
            dx = self.rx * c - qxy[:, 0]
            dy = self.ry * s - qxy[:, 1]
            tx = -self.rx * s
            ty = self.ry * c
            ttx = -self.rx * c
            tty = -self.ry * s
            grad = dx * tx + dy * ty
            hess = (tx * tx + ty * ty) + (dx * ttx + dy * tty)
            step = np.where(hess > EPS, grad / hess, 0.0)
            if self.u_period is not None:
                phi = self._phi_min + np.mod(phi - step - self._phi_min, 2.0 * np.pi)
            else:
                phi = np.clip(phi - step, self._phi_min, self._phi_max)

        xy, n_xy = self._xy_and_normal(phi)
        diff = qxy - xy
        dist = np.linalg.norm(diff, axis=-1)
        sign = np.where(np.sum(diff * n_xy, axis=-1) >= 0.0, 1.0, -1.0)
        h = sign * dist
        u = self._u_from_phi(phi)
        v = pf[:, 2]
        scale = np.ones_like(h)
        return SurfaceProjection(
            u=u.reshape(orig_shape),
            v=v.reshape(orig_shape),
            h=h.reshape(orig_shape),
            scale=scale.reshape(orig_shape),
        )

    def band_sdf(self, pts: np.ndarray, thickness: float, corner_radius: float = 1.5) -> np.ndarray:
        """Exact 3D Euclidean SDF of the curved oval C-cuff blank."""
        proj = self.project(pts)
        du = np.abs(proj.u) - 0.5 * self.arc_length
        dv = np.abs(proj.v) - 0.5 * self.width
        d_uv = _rounded_box_2d(du, dv, max(0.0, float(corner_radius)))
        d_h = np.abs(proj.h) - 0.5 * float(thickness)
        return _op_intersect_euclidean(d_uv, d_h)


# ---------------------------------------------------------------------------
# Seamless Symmetry Wrapping Helpers & 3D SDF Composition
# ---------------------------------------------------------------------------


def _op_intersect_euclidean(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    outside = np.hypot(np.maximum(a, 0.0), np.maximum(b, 0.0))
    inside = np.minimum(np.maximum(a, b), 0.0)
    return outside + inside


def _rounded_box_2d(dx: np.ndarray, dy: np.ndarray, r: float) -> np.ndarray:
    dx_r = dx + r
    dy_r = dy + r
    outside = np.hypot(np.maximum(dx_r, 0.0), np.maximum(dy_r, 0.0))
    inside = np.minimum(np.maximum(dx_r, dy_r), 0.0)
    return outside + inside - r


def wrap_frieze(
    surface: ConformalSurface,
    motif: Pattern2D,
    group: str = "p1",
    n_repeats: int = 8,
    v_offset: float = 0.0,
    motif_period: float = 1.0,
    center: Sequence[float] = (0.0, 0.0),
) -> Pattern2D:
    """Scale and tile `motif` with frieze symmetry so `n_repeats` fit seamlessly around `surface`.

    For closed surfaces (`surface.u_period` != None), the frieze period is locked to
    `u_period / n_repeats`, guaranteeing exact C^infinity periodicity across theta = +-pi.
    """
    if n_repeats < 1:
        raise ValueError("n_repeats must be >= 1")
    span = surface.u_period
    if span is None:
        span = getattr(surface, "u_span", None) or getattr(surface, "arc_length", None)
    if span is None:
        raise ValueError("surface has no circumferential u_period or u_span")
    target_period = float(span) / int(n_repeats)
    factor = target_period / float(motif_period)
    scaled = motif.scale(factor)
    scaled_center = (factor * float(center[0]), factor * float(center[1]))
    fg = FriezeGroup(group, period=target_period)
    return fg.tile(scaled, center=scaled_center).translate(0.0, float(v_offset))


def wrap_wallpaper(
    surface: ConformalSurface,
    motif: Pattern2D,
    group: str = "p4m",
    n_repeats_u: int = 8,
    motif_a: float = 1.0,
    motif_b: float | None = None,
    angle_deg: float | None = None,
    center: Sequence[float] = (0.0, 0.0),
) -> Pattern2D:
    """Scale and tile `motif` with a wallpaper group locked to `n_repeats_u` around `surface`.

    Note: for centered-rectangular groups (`cm`, `cmm`), the conventional horizontal repeat is
    `a = a1_x + a2_x`, which matches `target_a` directly so `n_repeats_u` tiles seamlessly
    around `u_period`.
    """
    if n_repeats_u < 1:
        raise ValueError("n_repeats_u must be >= 1")
    span = surface.u_period
    if span is None:
        span = getattr(surface, "u_span", None) or getattr(surface, "arc_length", None)
    if span is None:
        raise ValueError("surface has no circumferential u_period or u_span")
    target_a = float(span) / int(n_repeats_u)
    factor = target_a / float(motif_a)
    target_b = None if motif_b is None else factor * float(motif_b)
    scaled = motif.scale(factor)
    scaled_center = (factor * float(center[0]), factor * float(center[1]))
    wg = WallpaperGroup(group, a=target_a, b=target_b, angle_deg=angle_deg)
    return wg.tile(scaled, center=scaled_center)


def surface_pattern_sdf(
    surface: ConformalSurface,
    pattern: Pattern2D,
    pts: np.ndarray,
    metric_scale: bool = True,
) -> tuple[np.ndarray, SurfaceProjection]:
    """Evaluate 2D `pattern` in conformal coordinates of `surface` at 3D points `pts`.

    When `metric_scale=True` (default), multiplies `pattern.sdf(u, v)` by the local conformal
    factor `lambda(u, v)` so tangential distances are true physical millimeters on the surface.
    """
    proj = surface.project(pts)
    uv = np.stack([proj.u, proj.v], axis=-1)
    d2d = pattern.sdf(uv)
    d_tangential = (proj.scale * d2d) if metric_scale else d2d
    return d_tangential, proj


def emboss_sdf(
    surface: ConformalSurface,
    pattern: Pattern2D,
    pts: np.ndarray,
    amplitude: float,
    bevel_deg: float = 45.0,
    base_sdf: np.ndarray | None = None,
    v_window: tuple[float, float] | None = None,
) -> np.ndarray:
    """3D SDF of raised ornament relief (`amplitude` > 0) on `surface` / `base_sdf`.

    `bevel_deg=45.0` chamfers relief walls at 45 degrees so upright prints (rings, cuffs,
    Soyombo body) require zero supports. `v_window=(v_min, v_max)` optionally restricts
    the ornament smoothly to a meridional band (e.g., the Soyombo moon bowl or sun band).
    """
    amp = float(amplitude)
    if amp <= 0:
        raise ValueError("emboss amplitude must be > 0")
    if not (0.0 < bevel_deg <= 90.0):
        raise ValueError("bevel_deg must be in (0, 90]")

    d_t, proj = surface_pattern_sdf(surface, pattern, pts, metric_scale=True)
    if v_window is not None:
        v_lo, v_hi = float(v_window[0]), float(v_window[1])
        d_band = proj.scale * (np.abs(proj.v - 0.5 * (v_lo + v_hi)) - 0.5 * (v_hi - v_lo))
        d_t = np.maximum(d_t, d_band)

    body = proj.h if base_sdf is None else np.asarray(base_sdf, dtype=float)
    slope = 0.0 if bevel_deg >= 90.0 else float(np.tan(np.radians(90.0 - bevel_deg)))
    norm_s = float(np.hypot(1.0, slope))

    wall = (d_t + slope * np.maximum(proj.h, 0.0)) / norm_s
    boss = np.maximum(np.maximum(wall, proj.h - amp), -proj.h - amp)
    return np.minimum(body, boss)


def deboss_sdf(
    surface: ConformalSurface,
    pattern: Pattern2D,
    pts: np.ndarray,
    depth: float,
    bevel_deg: float = 45.0,
    base_sdf: np.ndarray | None = None,
    v_window: tuple[float, float] | None = None,
) -> np.ndarray:
    """3D SDF of engraved/recessed ornament (`depth` > 0) carved into `surface` / `base_sdf`."""
    dep = float(depth)
    if dep <= 0:
        raise ValueError("deboss depth must be > 0")
    if not (0.0 < bevel_deg <= 90.0):
        raise ValueError("bevel_deg must be in (0, 90]")

    d_t, proj = surface_pattern_sdf(surface, pattern, pts, metric_scale=True)
    if v_window is not None:
        v_lo, v_hi = float(v_window[0]), float(v_window[1])
        d_band = proj.scale * (np.abs(proj.v - 0.5 * (v_lo + v_hi)) - 0.5 * (v_hi - v_lo))
        d_t = np.maximum(d_t, d_band)

    body = proj.h if base_sdf is None else np.asarray(base_sdf, dtype=float)
    slope = 0.0 if bevel_deg >= 90.0 else float(np.tan(np.radians(90.0 - bevel_deg)))
    norm_s = float(np.hypot(1.0, slope))

    wall = (d_t + slope * np.maximum(-proj.h, 0.0)) / norm_s
    groove = np.maximum(np.maximum(wall, -proj.h - dep), proj.h - dep)
    return np.maximum(body, -groove)


def shell_openwork_sdf(
    surface: ConformalSurface,
    pattern: Pattern2D,
    pts: np.ndarray,
    thickness: float,
    blank_sdf: np.ndarray | None = None,
    invert: bool = False,
) -> np.ndarray:
    """3D Euclidean SDF of a perforated openwork curved shell (ring or cuff).

    When `invert=False`, solid ornament strokes form the openwork shell (background cut away).
    When `invert=True`, the ornament strokes are perforated out of a solid `blank_sdf`/shell.
    """
    T = float(thickness)
    if T <= 0:
        raise ValueError("shell thickness must be > 0")
    d_t, proj = surface_pattern_sdf(surface, pattern, pts, metric_scale=True)
    shell = (np.abs(proj.h) - 0.5 * T) if blank_sdf is None else np.asarray(blank_sdf, dtype=float)
    if invert:
        return np.maximum(shell, -d_t)
    return _op_intersect_euclidean(d_t, shell)
