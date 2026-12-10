"""3D-printable jewelry and fidgets from Buryat ornaments."""
from .bracelets import BRACELETS
from .chain import Chain
from .fidget import TwistFidget
from .joints import (
    BoundJoint,
    CantileverSnap,
    DiamondDetent,
    Joint,
    RampBarb,
    RevoluteHinge,
    RollerBearing,
    ScrewSlideJoint,
    TBarJoint,
    cantilever_strain,
    max_cantilever_deflection,
    verify_all,
)
from .limits import DEFAULT_LIMITS, PrintLimits
from .piece import Piece
from .printcheck import check_piece
from .soyombo import FIDGETS, SOYOMBO
from .soyombo_flat import SOYOMBO_FLAT


def catalogue() -> dict[str, Piece]:
    """Every registered product (bracelets, then fidgets), by name."""
    return {**BRACELETS, **FIDGETS}


__all__ = [
    "BRACELETS",
    "FIDGETS",
    "SOYOMBO",
    "SOYOMBO_FLAT",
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
    "RollerBearing",
    "ScrewSlideJoint",
    "TBarJoint",
    "TwistFidget",
    "cantilever_strain",
    "catalogue",
    "check_piece",
    "max_cantilever_deflection",
    "verify_all",
]
