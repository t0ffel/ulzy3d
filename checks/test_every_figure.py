"""What every figure must pass, whatever it is: the Piece interface, its joints' contracts,
printing without supports, its place on the plate, its files."""
import re

import numpy as np
import pytest

from ulzy3d import cli, plate
from ulzy3d.printcheck import check_piece
from stl import bodies, read_stl


# ------------------------------------------------------------------ the interface

@pytest.mark.slow
def test_parts_are_closed_and_named(figure):
    parts, names = figure.parts(), figure.part_names()
    assert len(parts) == len(names) == len(set(names)) > 1
    for part in parts:
        plate.check_closed(part)


def test_summary_is_one_line_led_by_the_name(figure):
    assert re.fullmatch(rf"{figure.name}: .+", figure.summary())


# ------------------------------------------------------------------ joints

def test_declares_joints(figure):
    assert list(figure.joints()), f"{figure.name} declared no joints"


def test_joint_invariants(bound_joint):
    bound_joint.verify_invariants()


@pytest.mark.slow
def test_joint_mechanics(bound_joint):
    bound_joint.verify_mechanics()


# ------------------------------------------------------------------ printing

@pytest.mark.slow
def test_prints_without_supports(figure):
    assert not check_piece(figure)


def part_spacing(model):
    """Sorted distances between every pair of part centres: unchanged by moving
    or turning the whole model, changed if any part moves on its own."""
    cs = [v.mean(0) for v, _ in model]
    return sorted(float(np.linalg.norm(a - b)) for i, a in enumerate(cs) for b in cs[i + 1:])


@pytest.mark.slow
def test_fits_the_plate_with_its_print_in_place_clearances(figure):
    """Layout moves (and maybe turns) the figure as one rigid body, so its parts keep their
    relative positions and hence the clearances of its joints."""
    built = figure.parts()
    (placed,) = plate.place_on_bed([built])
    lo, hi = plate.bbox(placed)
    assert lo[0] >= plate.MARGIN and hi[0] <= plate.BED_X - plate.MARGIN
    assert lo[1] >= plate.MARGIN and hi[1] <= plate.BED_Y - plate.MARGIN
    assert lo[2] == pytest.approx(0, abs=1e-6)
    assert part_spacing(placed) == pytest.approx(part_spacing(built), abs=1e-6)


def test_part_spacing_survives_turning_but_catches_a_moved_part():
    """Negative control for part_spacing."""
    v = np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)], float)
    parts = [(v + d, None) for d in ((0, 0, 0), (3, 0, 0), (0, 5, 0))]
    turned = plate.turned(parts, 90)
    moved = parts[:2] + plate.moved([parts[2]], (0.5, 0, 0))
    assert part_spacing(turned) == pytest.approx(part_spacing(parts))
    assert part_spacing(moved) != pytest.approx(part_spacing(parts))


# ------------------------------------------------------------------ files

@pytest.mark.slow
def test_export_writes_closed_stl_and_step_if_it_has_one(figure, tmp_path, capsys):
    cli.main(["export", figure.name, "--dir", str(tmp_path)])
    exact = hasattr(figure, "export_step")
    assert {p.name for p in tmp_path.iterdir()} == {
        f"{figure.name}.{e}" for e in (("stl", "step") if exact else ("stl",))}
    assert ("STEP skipped" in capsys.readouterr().out) != exact
    assert all(p.stat().st_size for p in tmp_path.iterdir())
    stl = read_stl(tmp_path / f"{figure.name}.stl")
    plate.check_closed(stl)
    parts = figure.parts()
    assert plate.volume(stl) == pytest.approx(sum(map(plate.volume, parts)), rel=1e-5)
    assert bodies(stl) == len(parts)
