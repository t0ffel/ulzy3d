"""Figures are found by their folders and loaded only when named; the CLI, end to end, on a
folder of toy figures."""
import ast
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from ulzy3d import cli, figures, plate
from stl import bodies, read_stl

REPO = Path(__file__).resolve().parents[1]

MODELS = {
    "bead": """
from ulzy3d.fidget import TwistFidget
from ulzy3d.joints import ScrewSlideJoint
PIECE = TwistFidget("bead", [(8, 0), (10, 6), (8, 12), (5, 20)],
                    ScrewSlideJoint(height=20.0, n_wedges=6))
""",
    "band": """
from ulzy3d.chain import Chain
from ulzy3d.ornaments import ORNAMENT1_SECTION
PIECE = Chain(ORNAMENT1_SECTION, name="band")
""",
    "kit": """
from types import SimpleNamespace
from manifold3d import Manifold
from ulzy3d import plate
PIECE = SimpleNamespace(
    name="kit", loose=True, part_names=lambda: ["box", "lid"], summary=lambda: "kit: two cubes",
    parts=lambda: [plate.from_manifold(Manifold.cube((5, 5, 5)).translate((x, 0, 0)))
                   for x in (0, 9)],
    assembled_parts=lambda: [plate.from_manifold(Manifold.cube((5, 5, 5)).translate((0, 0, z)))
                             for z in (0, 5)])
""",
    "broken": "raise RuntimeError('loaded')",
    "misnamed": "from types import SimpleNamespace\nPIECE = SimpleNamespace(name='other')",
}


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    root = tmp_path_factory.mktemp("repo") / "toy_figures"
    for name, code in MODELS.items():
        (root / name).mkdir(parents=True)
        (root / name / "model.py").write_text(code)
    for name in ("bead", "draft"):
        (root / name).mkdir(exist_ok=True)
        (root / name / "sketch.py").write_text("raise RuntimeError('loaded')")
    return root


@pytest.fixture
def toys(folder, monkeypatch, tmp_path):
    monkeypatch.setattr(figures, "ROOT", folder)
    monkeypatch.setattr(sys, "path", [*sys.path])
    monkeypatch.chdir(tmp_path)


def objects(path):
    """Names of the 3MF's objects, and all vertices."""
    with zipfile.ZipFile(path) as z:
        xml = z.read("3D/3dmodel.model").decode()
    names = re.findall(r'<object id="\d+" name="([^"]+)"', xml)
    assert len(re.findall(r"<item\b", xml)) == len(names)
    return names, np.array(re.findall(r'<vertex x="([^"]+)" y="([^"]+)" z="([^"]+)"', xml), float)


# ------------------------------------------------------------------ finding and loading

def test_a_folder_with_a_model_is_a_figure(toys):
    assert figures.names() == ["band", "bead", "broken", "kit", "misnamed"]
    assert figures.sketches() == ["draft"]


def test_load_takes_only_the_figure_named(toys):
    assert figures.load("bead").name == "bead"          # though `broken` is next to it
    with pytest.raises(RuntimeError, match="loaded"):
        figures.load("broken")
    with pytest.raises(KeyError):
        figures.load("draft")


def test_folder_and_piece_must_agree_on_the_name(toys):
    with pytest.raises(ValueError, match="misnamed.*'other'"):
        figures.load("misnamed")


# ------------------------------------------------------------------ the CLI

def test_list_shows_figures_then_sketches(toys, monkeypatch, capsys):
    monkeypatch.setattr(figures, "names", lambda: ["band", "bead"])
    cli.main(["list"])
    lines = capsys.readouterr().out.splitlines()
    assert [line.split(":")[0] for line in lines[:2]] == ["band", "bead"]
    assert lines[2:] == ["draft: sketch only"]


def test_plate_goes_to_the_figures_own_folder(toys):
    cli.main(["plate", "bead"])
    assert objects("build/bead/bead.3mf")[0] == ["bead"]


def test_plate_has_an_object_for_each_loose_part(toys, capsys):
    cli.main(["plate", "kit", "bead"])
    names, v = objects("build/kit+bead/kit+bead.3mf")
    assert names == ["kit box", "kit lid", "bead"]
    assert "3 object(s)" in capsys.readouterr().out
    box, lid = v[:8], v[8:16]
    assert lid.min(0) - box.min(0) == pytest.approx([9, 0, 0])      # where the kit has them


@pytest.mark.slow
def test_plate_takes_several_in_the_order_named(toys):
    cli.main(["plate", "bead", "band"])
    names, v = objects("build/bead+band/bead+band.3mf")
    assert names == ["bead", "band"]
    assert v[:, 2].min() == pytest.approx(0, abs=1e-4)
    assert v[:, :2].min() >= plate.MARGIN and v[:, 0].max() <= plate.BED_X - plate.MARGIN
    assert v[:, 1].max() <= plate.BED_Y - plate.MARGIN


@pytest.mark.slow
def test_export_goes_to_each_figures_own_folder(toys, capsys):
    cli.main(["export", "bead", "band"])
    assert {str(p) for p in Path("build").glob("*/*")} == {
        "build/bead/bead.stl", "build/band/band.stl"}
    assert capsys.readouterr().out.count(".stl") == 2
    stl = read_stl(Path("build/bead/bead.stl"))
    plate.check_closed(stl)
    assert bodies(stl) == 6


def test_render_shows_loose_parts_put_together(toys, monkeypatch):
    drawn = []
    monkeypatch.setattr("ulzy3d.render.write_png", lambda model, path: drawn.append(model))
    cli.main(["render", "kit", "bead"])
    assert plate.size(drawn[0]) == pytest.approx((5, 5, 10))        # the lid on the box
    assert len(drawn[1]) == 6


def test_render_goes_to_the_figures_own_folder(toys):
    cli.main(["render", "bead"])
    with Image.open("build/bead/bead.png") as im:
        assert im.format == "PNG" and max(im.size) == 1600


@pytest.mark.parametrize("cmd", ["plate", "export", "render"])
def test_builds_only_figures_it_is_given(cmd, toys):
    with pytest.raises(SystemExit, match=r"unknown figure\(s\): nope; .*band, bead"):
        cli.main([cmd, "bead", "nope"])
    with pytest.raises(SystemExit):
        cli.main([cmd])
    assert not Path("build").exists()


def test_runs_as_a_module_from_anywhere(tmp_path):
    res = subprocess.run([sys.executable, "-m", "ulzy3d", "plate", "nope"], cwd=tmp_path,
                         capture_output=True, text=True, timeout=600)
    assert res.returncode and "unknown figure" in res.stderr


# ------------------------------------------------------------------ who may import whom

def strangers(path, own=None):
    """Modules of figures/ that a file imports, other than its own."""
    found = []
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            found += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and not node.level:
            found += [f"{node.module}.{a.name}" for a in node.names]
    return [m for m in found if m.split(".")[0] == "figures" and m.split(".")[1] != own]


@pytest.mark.parametrize("folder", ["src", "tests", "checks"])
def test_engine_and_shared_tests_import_no_figure(folder):
    paths = list((REPO / folder).rglob("*.py"))
    assert paths
    for path in paths:
        assert not strangers(path), path


def test_figures_import_no_other_figure():
    for path in (REPO / "figures").rglob("*.py"):
        assert not strangers(path, own=path.relative_to(REPO / "figures").parts[0]), path


def test_import_check_catches_a_stranger(tmp_path):
    f = tmp_path / "f.py"
    f.write_text("from figures.a import model\nfrom figures import b\nimport figures.c.model\n")
    assert strangers(f, own="a") == ["figures.b", "figures.c.model"]


def test_no_figure_needs_build123d():
    """Every figure is built on manifold3d alone: build123d and OCP are not dependencies."""
    code = ("import sys, ulzy3d.cli, ulzy3d.chain, ulzy3d.fidget, ulzy3d.relief; "
            "print(bool({'build123d', 'OCP'} & set(sys.modules)))")
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert res.stdout.strip() == "False"
