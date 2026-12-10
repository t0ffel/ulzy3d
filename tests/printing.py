"""Print limits the models are checked against (single source of truth in buryad.limits)."""
from buryad.limits import DEFAULT_LIMITS

LAYER = DEFAULT_LIMITS.layer
MIN_XY_WALL = DEFAULT_LIMITS.min_xy_wall
MIN_BED_CONTACT = DEFAULT_LIMITS.min_bed_contact
MIN_Z_WALL = DEFAULT_LIMITS.min_z_wall
LOAD_Z_WALL = DEFAULT_LIMITS.load_z_wall
MIN_GAP = DEFAULT_LIMITS.min_gap
PIN_CLEARANCE = DEFAULT_LIMITS.pin_clearance
PLA_MAX_STRAIN = DEFAULT_LIMITS.pla_max_strain
MAX_SLOPE_DEG = DEFAULT_LIMITS.max_slope_deg
