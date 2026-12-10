"""Print and material limits every joint is checked against. No CAD."""
from dataclasses import dataclass


@dataclass(frozen=True)
class PrintLimits:
    """FDM print and material limits (PLA, 0.4 mm nozzle, 0.2 mm layers)."""
    layer: float = 0.2
    min_xy_wall: float = 1.2
    min_bed_contact: float = 0.8
    min_z_wall: float = 0.4
    load_z_wall: float = 0.6       # 3 * 0.2 mm: load-bearing horizontal skins
    min_gap: float = 0.2           # smallest in-plane print-in-place clearance
    pin_clearance: float = 0.35    # radial clearance so horizontal pin survives layer slicing
    pla_max_strain: float = 0.02   # repeated-flex outer-fiber strain limit for PLA (~yield/2)


DEFAULT_LIMITS = PrintLimits()
