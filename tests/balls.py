"""A toy ball composed from the steps of `ulzy3d.ball`, as a figure composes its own, and the toy
signs and bands drawn on it."""
from dataclasses import replace

import numpy as np
from manifold3d import CrossSection

from ulzy3d.ball import BallFigure, Orthographic, Screw, Sphere, carry, project
from ulzy3d.ball.features import RING_END, bevels, flat_band, flat_depth, ring_ends
from ulzy3d.band import Band, band_ground
from ulzy3d.drawings import Drawing
from ulzy3d.ornaments import MEANDER
from ulzy3d.relief import disc_chain

BAND_WALL = 50.0    # deg from flat, the band's walls


def cross() -> CrossSection:
    """A toy ornament: a plus sign, one piece, its ground one piece with the hoop."""
    arm = CrossSection.square((1.6, 0.3), center=True)
    return arm + arm.rotate(90)


def ringed() -> CrossSection:
    """The plus sign in a ring, the ring broken between its arms so the ground gets out."""
    ring = CrossSection.circle(0.9, 96) - CrossSection.circle(0.65, 96)
    slit = CrossSection.square((0.3, 2.2), center=True)
    for a in (45, 135):
        ring = ring - slit.rotate(a)
    return cross() + ring


def ringed_cut() -> CrossSection:
    """A ring with one cut: two round seams, and the two sides of the cut."""
    ring = CrossSection.circle(1.0, 96) - CrossSection.circle(0.6, 96)
    return ring - CrossSection.square((0.2, 3), center=True).translate((0, 1.5))


def toy_ball(sign: CrossSection, *, twist=60.0, foot_r=5.0, inset=0.92, rings=(1.0,), flats=None,
             notch=0.0, lip=1.5, sweep=0.0, bevel=0.0, band: Band | None = None,
             band_n=6, band_depth=0.7) -> BallFigure:
    """12 mm in radius, gap 0.2, 60 divisions, 96 segments; composed as the naslakh ball is, what
    is asked for only. rings, flats: radii of the sign's disc."""
    sphere = Sphere(12.0, foot_r, 96)
    top = project(sign, Orthographic(), sphere, inset * 12.0)
    screw = Screw.through(sphere, twist, 60)
    seam = carry(top, screw, 0.2, sweep)

    def make():
        ink, ground = seam.part("ink"), seam.part("ground")
        shared = ring_ends(sphere, seam, [(top.seam_r(c), RING_END) for c in rings])
        made = {"ring_ends": shared}
        if flats:
            r_in, r_out = (top.seam_r(c) for c in flats)
            h = flat_depth(sphere, seam, r_in)
            flat = flat_band(sphere, seam, r_in, r_out, h, notch, lip)
            ink, ground = ink.add(flat["ink"]), ground.add(flat["ground"])
            shared = shared + flat["cut"]
            made |= {"flat": flat, "flat_z": h}
        ink, ground = ink.cut(shared), ground.cut(shared)
        if band:
            made["band"] = band_ground(12.0, band, band_n, band_depth, BAND_WALL, segments=96)
            ground = ground.cut(made["band"])
        if bevel:
            made["bevels"] = bev = bevels(sphere, seam, bevel)
            ink, ground = ink.cut(bev["ink"]), ground.cut(bev["ground"])
        return [ink, ground], made
    return BallFigure("toy", sphere, top, screw, seam, make)


def squares() -> Band:
    """A toy band: a raised square in each repeat, its ground running on round it."""
    tile = CrossSection.square((1, 3 / 4)).translate((0, -3 / 8))
    return tile - CrossSection.square((1 / 2, 1 / 4), center=True).translate((1 / 2, 0)), 3 / 4


def wave(up: float) -> Drawing:
    """Another band: a curved line 1/12 of its length wide, its ground open at both ends."""
    h = 5 / 12
    x = np.linspace(-0.5, 1.5, 161)
    line = disc_chain(np.c_[x, up * np.sin(2 * np.pi * x)], np.full(len(x), 0.5 / 12))
    tile = CrossSection.square((1, h)).translate((0, -h / 2))
    return replace(MEANDER, outline=line ^ tile, tile=(0, -h / 2, 1, h / 2))
