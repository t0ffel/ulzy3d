"""Finds the figures: each is a folder in figures/, and the folder's name is the figure's.

  figures/NAME/sketch.py      optional first draft, a script of its own
  figures/NAME/model.py       the figure: a piece.Piece called PIECE
  figures/NAME/test_NAME.py   what is special to it

There is no list to keep. A figure is imported only when asked for, so one that is broken or
slow to load is in nobody else's way.
"""
import importlib
import sys
from pathlib import Path

from .piece import Piece

ROOT = Path(__file__).resolve().parents[2] / "figures"


def names() -> list[str]:
    """Every figure that has a model."""
    return sorted(p.parent.name for p in ROOT.glob("*/model.py"))


def sketches() -> list[str]:
    """Every figure that is only a sketch so far."""
    return sorted({p.parent.name for p in ROOT.glob("*/sketch.py")} - set(names()))


def load(name: str) -> Piece:
    """The figure's PIECE. Raises KeyError if there is no such figure."""
    if name not in names():
        raise KeyError(name)
    if str(ROOT.parent) not in sys.path:
        sys.path.append(str(ROOT.parent))
    piece = importlib.import_module(f"{ROOT.name}.{name}.model").PIECE
    if piece.name != name:
        raise ValueError(f"{ROOT.name}/{name}/model.py: PIECE is named {piece.name!r}")
    return piece
