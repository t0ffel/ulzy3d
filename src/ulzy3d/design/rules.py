"""Rules every figure shares, which look at a built piece. Not in the package's __init__: they
bring the print check, and so geometry, with them."""
from collections.abc import Callable, Iterable
from typing import Any

import numpy as np
from manifold3d import Manifold

from ulzy3d import plate
from ulzy3d.design.core import Env
from ulzy3d.limits import PrintLimits
from ulzy3d.printcheck import check_piece
from ulzy3d.relief import to_edge, within


def prints(limits: PrintLimits) -> Callable[[Env, Any], list[str]]:
    """A rule: each part's problems printing without supports, its name first."""
    def rule(env: Env, built: Any) -> list[str]:
        return [f"{part}: {e}" for part, errs in check_piece(built, limits).items() for e in errs]
    return rule


def wall_round(at: np.ndarray, outline: np.ndarray, r: float) -> float:
    """mm from a hole of radius r at `at` to the outline it is cut in; below 0 where it breaks out."""
    q = np.array([at])
    inside = 1 if within(q, outline)[0] else -1
    return inside * float(to_edge(q, outline)[0]) - r


def hanging_tilt(solids: Iterable[Manifold], at: np.ndarray) -> float:
    """Deg off upright, y up, of a figure of these solids hung by its point `at`."""
    meshes = [plate.from_manifold(m) for m in solids]
    mass = np.array([plate.volume(p) for p in meshes])
    x, y, _ = mass @ np.array([plate.centre_of_mass(p) for p in meshes]) / mass.sum()
    return float(abs(np.degrees(np.arctan2(at[0] - x, at[1] - y))))
