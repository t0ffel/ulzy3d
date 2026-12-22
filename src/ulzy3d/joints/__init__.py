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
  ScrewSlideJoint -- twisted spiral dovetail wedge ring with helical slide sweep
  ScrewLattice    -- a twisted extrusion of any section against its outside, with
                     clearance, helical slide sweep and strip widths
  RollerBearing   -- flat cageless roller bearing with spin, capture & lean sweep
  CagedRollerBearing -- the same with a comb cage that keeps its rollers apart
  ClickRing       -- flat ring that clicks round a hub on springy fingers, with bend, turn
                     & capture sweep
  PlanetaryGears  -- flat herringbone planetary gear set with rolling & capture sweep
  BayonetSocket   -- ring round a loose ball, closed by a bayonet cap, with
                     assembly, click & capture sweep
  GenevaRing      -- a dial that steps a ring round it, one slot a turn, one way only, under
                     a snap-on lid, with turn, rest, ratchet & assembly sweep
  GimbalRings     -- rings one inside the other, each on two cone pins square to the
                     last, with full-turn & capture sweep

One module per mechanism, all on manifold3d (the boxy, flat ones through `solids`).
`beam` and `base` use no CAD. The limits are the whole package's (ulzy3d.limits).

Assemblies expose bound joints via `obj.joints() -> list[BoundJoint]`; calling
`verify_all(obj)` (or `bound.verify()`) runs every invariant and trajectory simulation.
"""
from ..limits import DEFAULT_LIMITS, PrintLimits
from .base import BoundJoint, BoundMechanism, Joint, Mechanism, verify_all
from .bayonet import BayonetSocket
from .beam import cantilever_strain, max_cantilever_deflection
from .caged import CagedRollerBearing
from .click import ClickRing
from .geneva import GenevaRing
from .gimbal import GimbalRings
from .planetary import PlanetaryGears
from .roller import RollerBearing
from .lattice import ScrewLattice
from .motion import Motion, MotionResult, RestGap
from .screw import ScrewSlideJoint
from .hinge import RevoluteHinge
from .snap import CantileverSnap, DiamondDetent, RampBarb, squeezes
from .solids import box
from .tbar import TBarJoint


__all__ = [
    "BayonetSocket",
    "BoundJoint",
    "BoundMechanism",
    "CagedRollerBearing",
    "CantileverSnap",
    "ClickRing",
    "DEFAULT_LIMITS",
    "DiamondDetent",
    "GenevaRing",
    "GimbalRings",
    "Joint",
    "Mechanism",
    "Motion",
    "MotionResult",
    "PlanetaryGears",
    "PrintLimits",
    "RampBarb",
    "RestGap",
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
