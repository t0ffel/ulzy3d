"""3D-printable jewelry and fidgets from Buryat ornaments."""
from .bracelets import BRACELETS
from .chain import Chain
from .joints import (
     DEFAULT_LIMITS,
    BoundJoint,
    CantileverSnap,
    DiamondDetent,
    Joint,
    PrintLimits,
    RampBarb,
    RevoluteHinge,
    ScrewSlideJoint,
    TBarJoint,
    cantilever_strain,
    max_cantilever_deflection,
    verify_all,
)
from .soyombo import FIDGETS, SOYOMBO, TwistFidget


def catalogue():
    """Every registered jewelry piece and fidget carrying verifiable joints."""
    return {**BRACELETS, **FIDGETS}


__all__ = [
    "BRACELETS",
    "FIDGETS",
    "SOYOMBO",
    "BoundJoint",
    "CantileverSnap",
    "Chain",
    "DEFAULT_LIMITS",
    "DiamondDetent",
    "Joint",
    "PrintLimits",
    "RampBarb",
    "RevoluteHinge",
    "ScrewSlideJoint",
    "TBarJoint",
    "TwistFidget",
    "cantilever_strain",
    "catalogue",
    "max_cantilever_deflection",
    "verify_all",
]
