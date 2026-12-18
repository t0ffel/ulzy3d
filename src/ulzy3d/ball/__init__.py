"""A ball of two parts that screw together, built in steps: a sphere, a sign projected onto
its top through a chart, a screw through it, and the seam the sign is carried down it by.

    sphere = Sphere(R, foot_r)
    top = project(sign, Orthographic(), sphere, scale)
    seam = carry(top, Screw.through(sphere, twist), gap)
"""
from .charts import Chart, Orthographic, Stereographic
from .screw import REACH, Screw
from .seam import STEP, SWEEP_STEPS, SWEEP_TOL, Seam, carry
from .sphere import Sphere, Top, project

__all__ = ["Chart", "Orthographic", "Stereographic", "REACH", "Screw", "STEP", "SWEEP_STEPS",
           "SWEEP_TOL", "Seam", "carry", "Sphere", "Top", "project"]
