"""The product interface (piece.Piece): every catalogue entry has it, and it is all the CLI needs."""
import inspect
import re
import zipfile

import numpy as np
import ocp_vscode
import pytest

from ulzy3d import BRACELETS, FIDGETS, ScrewSlideJoint, TwistFidget, cli, plate

STL_RECORD = np.dtype([("normal", "<f4", 3), ("corners", "<f4", (3, 3)), ("attr", "<u2")])


def read_stl(path):
    """The STL as one part, its corners welded where they are exactly equal."""
    data = path.read_bytes()
    n = int.from_bytes(data[80:84], "little")
    assert len(data) == 84 + 50 * n, "not a binary STL"
    corners = np.frombuffer(data, STL_RECORD, offset=84)["corners"].reshape(-1, 3)
    v, t = np.unique(corners, axis=0, return_inverse=True)
    return v.astype(float), t.reshape(-1, 3)


@pytest.fixture
def dummy(monkeypatch):
    """A second, plain fidget, registered in the catalogue for one test."""
    fidget = TwistFidget("dummy", [(8, 0), (10, 6), (8, 12), (5, 20)],
                         ScrewSlideJoint(height=20.0, n_wedges=6))
    monkeypatch.setitem(FIDGETS, "dummy", fidget)
    return fidget


@pytest.fixture
def shown(monkeypatch):
    """What `ulzy3d show` sends to the viewer: a list of (name, colour, shape)."""
    out = []
    monkeypatch.setattr(ocp_vscode, "show", lambda *shapes, names, colors:
                        out.extend(zip(names, colors, shapes, strict=True)))
    return out


# ------------------------------------------------------------------ the interface

@pytest.mark.slow
def test_parts_are_closed_and_named(assembly):
    parts, names = assembly.parts(), assembly.part_names()
    assert len(parts) == len(names) == len(set(names)) > 1
    for part in parts:
        plate.check_closed(part)


@pytest.mark.slow
def test_view_shows_every_part_where_it_prints(assembly):
    view = assembly.view()
    assert len(view) == len(assembly.parts())
    for (shape, colour), part in zip(view, assembly.parts()):
        assert isinstance(colour, str)
        box = shape.bounding_box()
        assert np.allclose([tuple(box.min), tuple(box.max)], plate.bbox([part]), atol=0.02)


def test_summary_is_one_line_led_by_the_name(assembly):
    assert re.fullmatch(rf"{assembly.name}: .+", assembly.summary())


# ------------------------------------------------------------------ the CLI

def test_list_shows_the_whole_catalogue(dummy, capsys):
    cli.main(["list"])
    listed = [line.split(":")[0] for line in capsys.readouterr().out.splitlines()]
    assert listed == [*BRACELETS, "soyombo", "dummy"]


def test_plate_takes_a_new_fidget_in_the_order_named(dummy, tmp_path):
    out = tmp_path / "p.3mf"
    cli.main(["plate", "dummy", "bracelet1", "--out", str(out)])
    with zipfile.ZipFile(out) as z:
        xml = z.read("3D/3dmodel.model").decode()
    assert re.findall(r'<object id="\d+" name="([^"]+)"', xml) == ["dummy", "bracelet1"]


@pytest.mark.slow
@pytest.mark.parametrize("name", ["soyombo", "dummy"])
def test_export_fidget_writes_closed_stl_and_skips_step(name, dummy, tmp_path, capsys):
    cli.main(["export", name, "--dir", str(tmp_path)])
    assert [p.name for p in tmp_path.iterdir()] == [f"{name}.stl"]
    assert "STEP skipped" in capsys.readouterr().out
    stl = read_stl(tmp_path / f"{name}.stl")
    plate.check_closed(stl)
    wedges = FIDGETS[name].wedges()
    assert plate.volume(stl) == pytest.approx(sum(w.volume() for w in wedges), rel=1e-5)


@pytest.mark.slow
def test_default_is_all_bracelets_not_fidgets(dummy, tmp_path, shown, capsys):
    cli.main(["export", "--dir", str(tmp_path)])
    assert {p.name for p in tmp_path.iterdir()} == {f"{n}.{e}" for n in BRACELETS
                                                    for e in ("stl", "step")}
    assert "skipped" not in capsys.readouterr().out
    cli.main(["show"])
    assert {name.split("/")[0] for name, _, _ in shown} == set(BRACELETS)


@pytest.mark.slow
def test_show_puts_pieces_side_by_side(dummy, shown):
    cli.main(["show", "soyombo", "bracelet1", "dummy"])
    spans = {}
    for name, _, shape in shown:
        box = shape.bounding_box()
        lo, hi = spans.get(name.split("/")[0], (np.inf, -np.inf))
        spans[name.split("/")[0]] = min(lo, box.min.Y), max(hi, box.max.Y)
    assert list(spans) == ["soyombo", "bracelet1", "dummy"]
    a, b, c = spans.values()
    assert a[0] == pytest.approx(-a[1], abs=0.1)         # the first stays where it is built
    assert b[0] - a[1] == pytest.approx(plate.GAP, abs=1e-3)
    assert c[0] - b[1] == pytest.approx(plate.GAP, abs=1e-3)


@pytest.mark.parametrize("cmd", ["plate", "export", "show"])
def test_unknown_name_lists_the_catalogue(cmd, dummy):
    with pytest.raises(SystemExit, match=r"unknown piece\(s\): nope; .*bracelet1.*soyombo, dummy"):
        cli.main([cmd, "bracelet1", "nope"])


def test_cli_names_no_product(assembly):
    assert assembly.name not in inspect.getsource(cli)


# ------------------------------------------------------------------ STL writer

def test_write_stl_refuses_open_mesh(tmp_path):
    v = np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)], float)
    t = np.array([(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)])
    plate.write_stl([(v, t)], tmp_path / "ok.stl")
    with pytest.raises(ValueError, match="open"):
        plate.write_stl([(v, t[:-1])], tmp_path / "bad.stl")
    assert not (tmp_path / "bad.stl").exists()
