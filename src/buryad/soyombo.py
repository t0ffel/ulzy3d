"""Soyombo (flame / sun / moon) print-in-place twist fidget: revolved outer body."""
import numpy as np
from manifold3d import CrossSection, Manifold

HEIGHT = 56.0       # mm, overall height
N_WEDGES = 12
TWIST_RATE = 2.2    # deg of twist per mm of height
HOLE_R = 2.0        # mm, central hole
GAP = 0.4           # mm, clearance between wedges
JOINT_R = 10.0      # mm, outer radius of the joint zone

# (r, z) control points: moon bowl, rim, groove, sun, flame.
PROFILE = [(14, 0), (17.5, 4), (21.5, 10), (23.5, 16), (24, 20),   # moon bowl -> rim
           (21, 22.5), (16, 24.5),                                  # rim top -> groove
           (19, 29), (20.5, 34),                                    # sun underside -> widest
           (19, 40), (15, 46), (9, 51), (4, 54.5), (0, 56)]         # flame taper -> tip


def _catmull_rom(pts: np.ndarray, per_seg: int = 64, alpha: float = 0.5) -> np.ndarray:
    """Centripetal Catmull-Rom through pts (ends duplicated by reflection)."""
    P = np.vstack([2 * pts[0] - pts[1], pts, 2 * pts[-1] - pts[-2]])
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        t0 = 0.0
        t1 = t0 + np.linalg.norm(p1 - p0) ** alpha
        t2 = t1 + np.linalg.norm(p2 - p1) ** alpha
        t3 = t2 + np.linalg.norm(p3 - p2) ** alpha
        t = np.linspace(t1, t2, per_seg, endpoint=False)[:, None]
        a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
        a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
        a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
        b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
        b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
        out.append((t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2)
    out.append(pts[-1][None, :])
    return np.vstack(out)


def profile(n: int = 200) -> np.ndarray:
    """Smooth (r, z) outline through PROFILE, resampled to n points by arc length."""
    curve = _catmull_rom(np.array(PROFILE, dtype=float))
    seg = np.linalg.norm(np.diff(curve, axis=0), axis=1)
    u = np.concatenate([[0.0], np.cumsum(seg)])
    s = np.linspace(0.0, u[-1], n)
    pts = np.column_stack([np.interp(s, u, curve[:, 0]), np.interp(s, u, curve[:, 1])])
    pts[0], pts[-1] = curve[0], curve[-1]
    pts[:, 0] = np.maximum(pts[:, 0], 0.0)
    return pts


def body() -> Manifold:
    """The profile revolved about z (solid, includes the axis)."""
    outline = profile()
    poly = np.vstack([[0.0, 0.0], outline, [0.0, HEIGHT]])
    return Manifold.revolve(CrossSection([poly]), 128)
