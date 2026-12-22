"""Print and material limits every model is checked against: the single source of truth.

joints/ checks clearances, walls and strain against them, printcheck.py overhangs.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class PrintLimits:
    """FDM print and material limits (PLA, 0.4 mm nozzle, 0.2 mm layers)."""
    layer: float = 0.2
    bead: float = 0.4              # one line of plastic, as wide as the nozzle
    min_xy_wall: float = 1.2
    min_bed_contact: float = 0.8
    min_z_wall: float = 0.4
    load_z_wall: float = 0.6       # 3 * 0.2 mm: load-bearing horizontal skins
    min_gap: float = 0.2           # smallest in-plane print-in-place clearance
    pin_clearance: float = 0.35    # radial clearance so horizontal pin survives layer slicing
    pla_max_strain: float = 0.02   # repeated-flex outer-fiber strain limit for PLA (~yield/2)
    # without supports:
    max_slope_deg: float = 45.0    # sloped faces: at most this far from vertical
    max_bridge: float = 15.0       # PLA with part cooling bridges this cleanly
    max_cantilever: float = 1.5    # flat overhang held on one side (~4 line widths): no droop
    max_hole_r: float = 3.0        # horizontal holes up to ~6 mm across
    # on the bed:
    elephant_foot: float = 0.3     # the first layer squashes out: edges there stand back this far
    max_speed: float = 300.0       # mm/s, the profile's fastest extrusion (its inner walls)
    # put together by hand, printed apart:
    push_fit: float = 0.06         # pin to hole, pressed in: printed holes come out small
    turn_fit: float = 0.15         # between parts turned by hand
    cord_hole: float = 3.0         # across, to hang a figure by: a cord up to 2 mm, or a small split ring
    # in the hand:
    finger_catch: float = 1.0      # least step a fingertip pulls on


DEFAULT_LIMITS = PrintLimits()

SLICER_FOOT = 0.15      # mm, the P2S profile draws the first layer back so far by itself, on top of any `foot`
