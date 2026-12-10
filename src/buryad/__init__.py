"""3D-printable jewelry and fidgets from Buryat ornaments."""
from .bracelets import BRACELETS
from .chain import Chain
from .fidget import TwistFidget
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
from .piece import Piece
from .soyombo import FIDGETS, SOYOMBO


def catalogue() -> dict[str, Piece]:
    """Every registered product (bracelets, then fidgets), by name."""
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
    "Piece",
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
