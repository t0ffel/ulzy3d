"""A gyroscope ball: prints flat and in place, in one go, with nothing to put together.

A ball levelled top and bottom, a meander cut in round its equator. In it are thin rings one inside
the other (`GimbalRings`), the middle left open. Each turns right round on two pins, square to the
last ring's, so that together they tumble any way.
"""
from .design import DESIGN

PIECE = DESIGN.lock().piece()
