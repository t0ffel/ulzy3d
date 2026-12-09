import numpy as np
from buryad import soyombo as s
from printing import MIN_BED_CONTACT


def test_profile_size():
    p = s.profile()
    assert p[0, 1] == 0 and abs(p[-1, 1] - s.HEIGHT) < 1e-6
    assert 23.5 <= p[:, 0].max() <= 24.5
    assert p[0, 0] >= 12 and p[0, 0] >= MIN_BED_CONTACT  # flat base, stands


def test_profile_keeps_joint_zone():
    p = s.profile()
    sun_top = p[np.argmax(np.where(p[:, 1] > 26, p[:, 0], 0)), 1]  # z of sun's widest point
    below = p[p[:, 1] <= sun_top]
    assert below[:, 0].min() >= 14.0


def test_profile_overhang_max_45():
    p = s.profile()
    dr, dz = np.diff(p[:, 0]), np.diff(p[:, 1])
    outward = dr > 0                      # surface moving out while going up = overhang
    assert np.all(dr[outward] <= dz[outward] + 1e-6)


def test_body_bbox():
    b = np.ravel(s.body().bounding_box())  # (xmin, ymin, zmin, xmax, ymax, zmax)
    assert abs(b[2]) < 1e-6 and abs(b[5] - s.HEIGHT) < 1e-6
    assert 47 <= b[3] - b[0] <= 49
