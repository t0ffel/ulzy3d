"""Print limits the models are checked against (PLA, 0.4 mm nozzle, 0.2 mm layers)."""
LAYER = 0.2           # mm, layer height the model is designed for
MIN_XY_WALL = 1.2     # mm, ~3 perimeters with a 0.4 mm nozzle
MIN_BED_CONTACT = 0.8  # mm, narrowest first-layer footprint: 2 lines, or it peels
MIN_Z_WALL = 0.4      # mm, 2 layers: unloaded horizontal skins
LOAD_Z_WALL = 3 * LAYER  # mm, load-bearing horizontal skins (knuckle, strip under window)
MIN_GAP = 0.2         # mm, smallest in-plane print-in-place clearance that won't fuse
PIN_CLEARANCE = 0.35  # mm, radial: a horizontal pin needs > 1.5 layers above and below
PLA_MAX_STRAIN = 0.02  # repeated-flex limit for PLA (~yield/2)
