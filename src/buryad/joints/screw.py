"""ScrewSlideJoint: ring of twisted spiral dovetail wedges (manifold3d)."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache

import numpy as np
from manifold3d import CrossSection, JoinType, Manifold

from .base import Joint
from ..limits import DEFAULT_LIMITS, PrintLimits


@dataclass(frozen=True)
class ScrewSlideJoint(Joint):
    """Cyclic ring of twisted spiral dovetail wedges (hooking arrowhead tongues & slots).

    Because every wedge extrudes an identical gap-shrunk, tilt-compensated 2D cell at
    constant screw rate `twist_rate` (deg/mm), translating any wedge by `dz` while
    rotating by `dz * twist_rate` slides smoothly along its neighbours' helical pockets
    while hooking shoulders block radial or tangential separation.
    """
    height: float = 56.0
    n_wedges: int = 12
    twist_rate: float = 2.2
    hole_r: float = 2.0
    sector_r: float = 30.0
    gap: float = 0.4
    joint_r: float = 10.0
    neck_w: float = 1.8
    neck_l: float = 1.8
    head_w: float = 3.6
    head_l: float = 1.6
    head_s: float = 0.8
    segments: int = 128
    max_edge: float = 1.0
    slices_per_mm: float = 2.0

    @property
    def step_deg(self) -> float:
        return 360.0 / self.n_wedges

    @property
    def seam_r0(self) -> float:
        """Outer radius of the dovetail joint zone; plain radial seams widen beyond it."""
        return self.joint_r + self.head_w / 2 + self.gap

    @property
    def n_divisions(self) -> int:
        return max(1, int(round(self.height * self.slices_per_mm)))

    def tilt(self, r: float | np.ndarray) -> float | np.ndarray:
        """1 / cos of a radial seam's helical lean from vertical at radius `r`."""
        return np.sqrt(1 + (r * np.radians(self.twist_rate)) ** 2)

    def seam_axes(self, k: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """Unit vectors `(u, n)` along wedge `k`'s leading radial seam and across it."""
        a = np.radians((k + 1) * self.step_deg)
        return np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])

    # ---------------------------------------------------------- geometry

    def sector(self, k: int) -> np.ndarray:
        """Annular sector `hole_r..sector_r` spanning `[k, k+1] * step_deg`."""
        n_arc = int(np.ceil(self.segments / self.n_wedges)) + 1
        a = np.radians(np.linspace(k * self.step_deg, (k + 1) * self.step_deg, n_arc))
        ring = np.column_stack([np.cos(a), np.sin(a)])
        return np.vstack([self.sector_r * ring, self.hole_r * ring[::-1]])

    def tongue(self, k: int) -> CrossSection:
        """Hooking arrowhead dovetail tongue on sector `k`'s leading seam."""
        u, n = self.seam_axes(k)

        def poly(pts):
            return np.array([self.joint_r * u + du * u + dn * n for du, dn in pts])

        neck = poly([(-self.neck_w / 2, -0.5), (self.neck_w / 2, -0.5),
                     (self.neck_w / 2, self.neck_l), (-self.neck_w / 2, self.neck_l)])
        w, s = self.head_w / 2, self.neck_l + self.head_s
        head = poly([(-w, self.neck_l), (w, self.neck_l), (w, s),
                     (0, self.neck_l + self.head_l), (-w, s)])
        return CrossSection([neck, head])

    def seam_strip(self, deg: float) -> CrossSection:
        """Tilt-compensated clearance strip along radial seam `deg` beyond `seam_r0`."""
        a = np.radians(deg)
        u, n = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
        r = np.linspace(self.seam_r0, self.sector_r + 1, 64)[:, None]
        h = self.gap / 2 * self.tilt(r)
        return CrossSection(np.vstack([r * u - h * n, (r * u + h * n)[::-1]]))

    @staticmethod
    def refine(sec: CrossSection, max_len: float) -> CrossSection:
        """Split polygon edges longer than `max_len` so twisted slice bands do not sag."""
        polys = []
        for p in sec.to_polygons():
            out = []
            for a, b in zip(p, np.roll(p, -1, axis=0)):
                m = max(1, int(np.ceil(np.linalg.norm(b - a) / max_len)))
                out.append(a + (b - a) * (np.arange(m) / m)[:, None])
            polys.append(np.vstack(out))
        return CrossSection(polys)

    @cache
    def wedge_section(self, k: int) -> CrossSection:
        """Wedge `k`'s 2D cross-section, shrunk for 3D helical clearance and edge-refined."""
        k = k % self.n_wedges
        cell = (CrossSection(self.sector(k)) + self.tongue(k)) - self.tongue((k - 1) % self.n_wedges)
        shrink = float(self.gap / 2 * self.tilt(self.seam_r0))
        sec = cell.offset(-shrink, JoinType.Round, quality=self.segments)
        sec = sec - self.seam_strip(k * self.step_deg) - self.seam_strip((k + 1) * self.step_deg)
        return self.refine(sec, self.max_edge)

    def screw(self, part: Manifold, dz: float) -> Manifold:
        """Helical screw motion along the joint axis: `dz` along Z, `dz * twist_rate` deg about Z."""
        return part.translate((0, 0, dz)).rotate((0, 0, dz * self.twist_rate))

    def build_wedges(self, clip_body: Manifold | None = None) -> list[Manifold]:
        """Twist-extrude all `n_wedges` sections over `height`, optionally clipped to `clip_body`."""
        twist = self.height * self.twist_rate
        div = self.n_divisions
        out = [Manifold.extrude(self.wedge_section(k), self.height,
                                n_divisions=div, twist_degrees=twist)
               for k in range(self.n_wedges)]
        if clip_body is not None:
            out = [w ^ clip_body for w in out]
        return out

    # ------------------------------------------------------ verification

    def check_invariants(self, limits: PrintLimits = DEFAULT_LIMITS) -> list[str]:
        errs = []
        if self.n_wedges < 3:
            errs.append(f"n_wedges ({self.n_wedges}) must be >= 3")
        if self.gap < limits.min_gap - 1e-6:
            errs.append(f"gap {self.gap:.2f} mm < min_gap {limits.min_gap:.2f} mm")
        if self.head_w <= self.neck_w + self.gap:
            errs.append(
                f"dovetail head_w ({self.head_w:.2f} mm) <= neck_w + gap "
                f"({self.neck_w + self.gap:.2f} mm): no hooking shoulder"
            )
        if self.joint_r - self.head_w / 2 < self.hole_r + limits.min_xy_wall - 1e-6:
            errs.append("dovetail sits too close to central hole (< min_xy_wall)")

        # 2D cross-section printability & kinematic hook checks
        s0 = self.wedge_section(0)
        eroded = s0.offset(-limits.min_xy_wall / 2)
        if len(eroded.decompose()) != 1 or eroded.area() <= 0:
            errs.append(
                f"2D wedge section fails morphological survival at min_xy_wall={limits.min_xy_wall:.2f} mm"
            )

        s1 = self.wedge_section(1)
        u, n = self.seam_axes(0)
        pull_samples = np.linspace(0.5 * self.neck_l, self.neck_l, 3)
        if not all((s0.translate(tuple(-float(t) * n)) ^ s1).area() > 0.1 for t in pull_samples):
            errs.append("2D dovetail tongue fails to hook slot shoulders when pulled across seam")
        if (s0.translate(tuple(u)) ^ s1).area() <= 0.2:
            errs.append("2D dovetail tongue fails to block +radial slide along seam")
        return errs

    def check_mechanics(self, wedges: Sequence[Manifold], *,
                        slide_offsets: Sequence[float] | None = None,
                        limits: PrintLimits = DEFAULT_LIMITS) -> list[str]:
        errs = []
        if len(wedges) != self.n_wedges:
            return [f"expected {self.n_wedges} wedges, got {len(wedges)}"]

        for k, w in enumerate(wedges):
            if len(w.decompose()) != 1 or w.volume() <= 0:
                errs.append(f"wedge {k} is disconnected or empty")
            elif w.genus() != 0:
                errs.append(f"wedge {k} has unexpected genus {w.genus()}")

        min_allowed = max(limits.min_gap, self.gap - 0.05)
        for k in range(self.n_wedges):
            g = wedges[k].min_gap(wedges[(k + 1) % self.n_wedges], self.gap + 0.6)
            if g < min_allowed - 1e-6:
                errs.append(
                    f"seam {k}->{(k + 1) % self.n_wedges} 3D min_gap {g:.3f} mm < {min_allowed:.2f} mm"
                )

        # Include off-slice-grid offsets (clamped within height) so coarse twist faceting shows
        slice_h = self.height / self.n_divisions
        if slide_offsets is None:
            near = min(0.5 * slice_h, 0.25 * self.height)
            far = min(max(3.25, 1.5 * slice_h), 0.35 * self.height)
            slide_offsets = (-far, -near, near, far)
        for dz in slide_offsets:
            moved = self.screw(wedges[0], float(dz))
            for nb_idx in (1, self.n_wedges - 1):
                vol = (moved ^ wedges[nb_idx]).volume()
                if vol >= 1e-3:
                    errs.append(
                        f"screw slide jams at dz={dz:+.3f} mm against wedge {nb_idx} "
                        f"(overlap {vol:.4f} mm^3)"
                    )

        # 3D radial outward capture
        mid_a = np.radians(0.5 * self.step_deg)
        out = wedges[0].translate((float(np.cos(mid_a)), float(np.sin(mid_a)), 0.0))
        if (out ^ wedges[1]).volume() <= 1.0 and (out ^ wedges[-1]).volume() <= 1.0:
            errs.append("wedge 0 is not captured radially in 3D (1 mm outward shift did not collide)")
        return errs
