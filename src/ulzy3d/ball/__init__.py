"""A ball of two parts that screw together, built in steps: a sphere, a sign projected onto
its top through a chart, a screw through it, and the seam the sign is carried down it by.

    sphere = Sphere(R, foot_r)
    top = project(sign, Orthographic(), sphere, scale)
    screw = Screw.through(sphere, twist)
    seam = carry(top, screw, gap)
    def make():                                     # the parts, made when first asked for
        ink = seam.part("ink").add(...).cut(...)    # what is added and cut: ball.features
        ground = seam.part("ground").add(...).cut(...)
        return [ink, ground], {"band": ...}         # and the features, by name
    figure = BallFigure(name, sphere, top, screw, seam, make)
"""
from . import features
from .charts import Chart, Orthographic, Stereographic
from .figure import SPACE, BallFigure, Part
from .screw import REACH, Screw
from .seam import STEP, SWEEP_STEPS, SWEEP_TOL, Seam, carry
from .sphere import Sphere, Top, project

__all__ = ["features", "SPACE", "BallFigure", "Part", "Chart", "Orthographic", "Stereographic",
           "REACH", "Screw", "STEP", "SWEEP_STEPS", "SWEEP_TOL", "Seam", "carry", "Sphere", "Top",
           "project"]
