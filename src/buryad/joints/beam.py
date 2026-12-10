"""Cantilever beam formulas for flexing joints. No CAD."""
from ..limits import DEFAULT_LIMITS


def cantilever_strain(deflection: float, width: float, lever: float) -> float:
    """Outer-fiber bending strain of a rectangular cantilever beam of thickness `width`
    in the plane of bending, deflected transversely by `deflection` under a tip load at
    distance `lever` from its fixed root:

        epsilon_max = (3 / 2) * deflection * width / lever^2
    """
    if lever <= 0 or width <= 0:
        raise ValueError(f"cantilever width ({width}) and lever ({lever}) must be positive")
    return 1.5 * abs(deflection) * width / (lever ** 2)


def max_cantilever_deflection(width: float, lever: float,
                              max_strain: float = DEFAULT_LIMITS.pla_max_strain) -> float:
    """Largest safe transverse deflection at `lever` for a beam of thickness `width`."""
    if lever <= 0 or width <= 0:
        raise ValueError(f"cantilever width ({width}) and lever ({lever}) must be positive")
    return max_strain * (lever ** 2) / (1.5 * width)
