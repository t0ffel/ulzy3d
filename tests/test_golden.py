"""Golden mesh hashes: what each toy ball's printed parts are today. ScrewBall is to be split
into steps; these prove nothing moved. Literals only, recorded once, never regenerated."""
import hashlib
import os

import numpy as np
import pytest
from manifold3d import CrossSection

from ulzy3d.screwball import ScrewBall


def mesh_hashes(piece) -> dict[str, str]:
    """Part name -> first 16 hex of sha256(vertices + triangles), C-contiguous."""
    return {
        name: hashlib.sha256(np.ascontiguousarray(v).tobytes()
                             + np.ascontiguousarray(t).tobytes()).hexdigest()[:16]
        for name, (v, t) in zip(piece.part_names(), piece.parts())
    }


def cross():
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


def ringed_cut():
    ring = CrossSection.circle(1.0, 96) - CrossSection.circle(0.6, 96)
    return ring - CrossSection.square((0.2, 3), center=True).translate((0, 1.5))


TOYS = {
    "toy": ScrewBall("toy", cross(), radius=12.0, twist=60.0, foot_r=5.0, divisions=60,
                     segments=96),
    "handy": ScrewBall("h", ringed(), radius=12.0, twist=60.0, foot_r=6.0, divisions=60,
                       segments=96, inset=0.8, rings=(0.65, 1.0), dimple=1.5, dimple_r=4.5,
                       grip=(0.65, 0.9), grip_n=12, grip_w=1.2, grip_d=0.8, bevel=0.3),
    "flat": ScrewBall("f", ringed(), radius=12.0, twist=60.0, foot_r=6.0, divisions=60,
                      segments=96, inset=0.8, rings=(0.65, 1.0), flats=(0.65, 0.9), notch=0.8,
                      notch_lip=1.0),
    "swept": ScrewBall("s", ringed_cut(), radius=12.0, twist=60.0, foot_r=5.0, divisions=60,
                       segments=96, inset=0.8, rings=(0.6, 1.0), sweep=0.3),
    "grooved": ScrewBall("g", cross(), radius=12.0, twist=60.0, foot_r=5.0, divisions=60,
                         segments=96, groove=0.4, groove_w=0.3),
    "wide": ScrewBall("w", cross(), radius=12.0, twist=60.0, foot_r=5.0, divisions=60,
                      segments=96, inset=0.8),
    "banded": ScrewBall("b", cross(), radius=12.0, twist=60.0, foot_r=5.0, divisions=60,
                        segments=96, inset=0.8, band=("....", ".##.", "...."), band_n=6,
                        band_depth=0.4),
}

def shapes(piece) -> dict[str, tuple[float, float]]:
    """Part name -> (volume, surface area): what a mesh is, on any machine."""
    return {name: (m.volume(), m.surface_area()) for name, m in piece.assembled().items()}


# The hashes are bytes, and bytes differ between machines (CPU, compiler, threads), so they are
# checked only where they were recorded; everywhere else, CI too, the shapes are, to 1e-5:
# the swept ball's unions drift ~1.4e-6 between machines; any real change is far above that.
ON_CI = bool(os.environ.get("CI"))


GOLDEN = {   # recorded at 62713cf, never regenerated
    "toy": {"ink": "eea343c0fa0d696b", "ground": "a98656f6425bbc1c"},
    "handy": {"ink": "0e0073d4dfcca8ef", "ground": "d41587d18996bc92"},
    "flat": {"ink": "faf5cda00acd2207", "ground": "61779c2bbcc4d142"},
    "swept": {"ink": "12a0d8e65dcce3a3", "ground": "d474f00764bfc1b7"},
    "grooved": {"ink": "583c749ba870c4e0", "ground": "845a8f1f144339c7"},
    "wide": {"ink": "3ad41059f311ce8a", "ground": "2f4df48da3df28f4"},
    "banded": {"ink": "3ad41059f311ce8a", "ground": "1303c9e0f782d10e"},
}


SHAPES = {   # recorded at 45e8f56, before the split; never regenerated
    "toy": {"ink": (2220.526070, 1684.149323), "ground": (4639.522009, 2976.968166)},
    "handy": {"ink": (2896.249395, 2593.738117), "ground": (3574.164192, 3682.571809)},
    "flat": {"ink": (2935.137105, 2647.421547), "ground": (3584.043825, 3689.960136)},
    "swept": {"ink": (3157.564686, 2139.278540), "ground": (3535.356192, 2718.717732)},
    "grooved": {"ink": (2210.773328, 1681.100521), "ground": (4628.164620, 2982.065767)},
    "wide": {"ink": (1731.376744, 1482.151030), "ground": (5054.349675, 3006.553872)},
    "banded": {"ink": (1731.376744, 1482.151030), "ground": (4844.289329, 3056.708168)},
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
