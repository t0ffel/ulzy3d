"""Composable print-in-place and snap/slide joint primitives with verification contracts.

Each primitive builds both sides of a mechanical joint and carries its own two-tier
verification contract:

  check_invariants(limits)  -- closed-form parameter, print-clearance, wall-thickness,
                               and beam-strain checks (no 3D CAD sweep required)
  check_mechanics(..., limits) -- rigid/compliant motion-trajectory collision sweeps,
                               print-in-place minimum-gap checks, and multi-axis capture

Primitives:
  RevoluteHinge   -- flush print-in-place barrel hinge (pin + knuckles)
  RampBarb        -- asymmetric ramp barb tooth profile for linear push-in snap forks
  DiamondDetent   -- 45-deg self-supporting diamond tooth + groove camming detent
  CantileverSnap  -- in-plane flexing fork prongs with beam-strain & squeeze-sweep contract
  TBarJoint       -- rigid T-bar toggle + lip-roofed pocket with drop-in & capture contract
  ScrewSlideJoint -- twisted spiral dovetail wedge ring (manifold3d) with helical slide sweep
  ScrewLattice    -- a twisted extrusion of any section against its outside (manifold3d), with
                     clearance, helical slide sweep and strip widths
  RollerBearing   -- flat cageless roller bearing (manifold3d) with spin, capture & lean sweep
  PlanetaryGears  -- flat herringbone planetary gear set (manifold3d) with rolling & capture sweep
  BayonetSocket   -- ring round a loose ball, closed by a bayonet cap (manifold3d), with
                     assembly, click & capture sweep

One module per mechanism, each using one CAD kernel (build123d unless noted above).
`beam` and `base` use none. The limits are the whole package's (ulzy3d.limits).

Assemblies expose bound joints via `obj.joints() -> list[BoundJoint]`; calling
`verify_all(obj)` (or `bound.verify()`) runs every invariant and trajectory simulation.
"""
from importlib import import_module
from typing import TYPE_CHECKING

from ..limits import DEFAULT_LIMITS, PrintLimits
from .base import BoundJoint, Joint, verify_all
from .bayonet import BayonetSocket
from .beam import cantilever_strain, max_cantilever_deflection
from .planetary import PlanetaryGears
from .roller import RollerBearing
from .lattice import ScrewLattice
from .screw import ScrewSlideJoint

if TYPE_CHECKING:
    from .hinge import RevoluteHinge
    from .snap import CantileverSnap, DiamondDetent, RampBarb, squeezes
    from .solids import box
    from .tbar import TBarJoint

# These need build123d, which takes seconds to import: loaded on first use.
_BUILD123D = {"RevoluteHinge": "hinge", "CantileverSnap": "snap", "DiamondDetent": "snap",
              "RampBarb": "snap", "squeezes": "snap", "box": "solids", "TBarJoint": "tbar"}


def __getattr__(name):
    if name in _BUILD123D:
        return getattr(import_module(f".{_BUILD123D[name]}", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BayonetSocket",
    "BoundJoint",
    "CantileverSnap",
    "DEFAULT_LIMITS",
    "DiamondDetent",
    "Joint",
    "PlanetaryGears",
    "PrintLimits",
    "RampBarb",
    "RevoluteHinge",
    "RollerBearing",
    "ScrewLattice",
    "ScrewSlideJoint",
    "TBarJoint",
    "box",
    "cantilever_strain",
    "max_cantilever_deflection",
    "squeezes",
    "verify_all",
]
