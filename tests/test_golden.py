"""Golden meshes: what each toy ball's printed parts are today, so that a change to the ball's
steps that moves one shows. Literals only; one is recorded again only with the reason beside it."""
import hashlib
import os

import numpy as np
import pytest

from balls import cross, ringed, ringed_cut, squares, toy_ball


def mesh_hashes(piece) -> dict[str, str]:
    """Part name -> first 16 hex of sha256(vertices + triangles), C-contiguous."""
    return {
        name: hashlib.sha256(np.ascontiguousarray(v).tobytes()
                             + np.ascontiguousarray(t).tobytes()).hexdigest()[:16]
        for name, (v, t) in zip(piece.part_names(), piece.parts())
    }


TOYS = {
    "toy": toy_ball(cross()),
    "flat": toy_ball(ringed(), foot_r=6.0, inset=0.8, rings=(0.65, 1.0), flats=(0.65, 0.9),
                     notch=0.8, lip=1.0),
    "swept": toy_ball(ringed_cut(), inset=0.8, rings=(0.6, 1.0), sweep=0.3),
    "bevelled": toy_ball(ringed(), foot_r=6.0, inset=0.8, rings=(0.65, 1.0), bevel=0.3),
    "wide": toy_ball(cross(), inset=0.8),
    "banded": toy_ball(cross(), inset=0.8, band=squares(), band_depth=0.4),
}


def shapes(piece) -> dict[str, tuple[float, float]]:
    """Part name -> (volume, surface area): what a mesh is, on any machine."""
    return {name: (m.volume(), m.surface_area()) for name, m in piece.assembled().items()}


# The hashes are bytes, and bytes differ between machines (CPU, compiler, threads), so they are
# checked only where they were recorded; everywhere else, CI too, the shapes are, to 1e-5:
# the swept ball's unions drift ~1.4e-6 between machines; any real change is far above that.
ON_CI = bool(os.environ.get("CI"))


GOLDEN = {   # recorded at 62713cf, but for the four that say otherwise
    "toy": {"ink": "eea343c0fa0d696b", "ground": "a98656f6425bbc1c"},
    # flat, swept and banded: recorded again when empty cuts (the features a toy does not ask for)
    # left the composition; the shapes below stayed. Before, at 62713cf: flat
    # faf5cda00acd2207/61779c2bbcc4d142, swept 12a0d8e65dcce3a3/d474f00764bfc1b7, banded
    # 3ad41059f311ce8a/1303c9e0f782d10e
    "flat": {"ink": "6a20c3ceb79712ba", "ground": "915827387888f814"},
    "swept": {"ink": "9c29ee2b7e09af0e", "ground": "993e44d9a6cbcd55"},
    "bevelled": {"ink": "5ba5abb9242c798c", "ground": "edde875b348fd4db"},   # new then
    "wide": {"ink": "3ad41059f311ce8a", "ground": "2f4df48da3df28f4"},
    # ground recorded again when its band came to be cut by ulzy3d.band; before: 4acbded8066e24e9
    "banded": {"ink": "3ad41059f311ce8a", "ground": "295c1c0de9809530"},
}


SHAPES = {   # recorded at 45e8f56, before the ball was split into steps; never regenerated,
             # but for the one that says otherwise
    "toy": {"ink": (2220.526070, 1684.149323), "ground": (4639.522009, 2976.968166)},
    "flat": {"ink": (2935.137105, 2647.421547), "ground": (3584.043825, 3689.960136)},
    "swept": {"ink": (3157.564686, 2139.278540), "ground": (3535.356192, 2718.717732)},
    # new: the bevel's own toy, once part of "handy"
    "bevelled": {"ink": (2910.977051, 2569.954251), "ground": (3592.001793, 3703.920309)},
    "wide": {"ink": (1731.376744, 1482.151030), "ground": (5054.349675, 3006.553872)},
    # ground recorded again when its band came to be cut by ulzy3d.band, whose square cut is wider
    # than the slanting one by 1/600 of a repeat, not 1/200: it takes less off the squares' edges.
    # Before: (4844.289329, 3056.708168)
    "banded": {"ink": (1731.376744, 1482.151030), "ground": (4846.001610, 3050.900915)},
}


@pytest.mark.skipif(ON_CI, reason="byte hashes hold only on the machine that recorded them")
@pytest.mark.parametrize("name", sorted(GOLDEN))
def test_meshes_are_todays(name):
    assert mesh_hashes(TOYS[name]) == GOLDEN[name]


@pytest.mark.parametrize("name", sorted(SHAPES))
def test_shapes_are_todays(name):
    got = shapes(TOYS[name])
    assert got.keys() == SHAPES[name].keys()
    for part, (vol, area) in SHAPES[name].items():
        assert got[part] == (pytest.approx(vol, rel=1e-5), pytest.approx(area, rel=1e-5)), part
