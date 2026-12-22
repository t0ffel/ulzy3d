"""The prayer wheel put together: what the mechanism's four parts carry, and how they lie on the plate."""
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from manifold3d import CrossSection, JoinType, Manifold, OpType

from ulzy3d.emblem import slab
from ulzy3d.joints import GenevaRing
from ulzy3d.joints.geneva import raised
from ulzy3d.joints.lathe import lathe
from ulzy3d.piece import LoosePiece

SPACE = 5.0             # mm, between parts on the plate
BEVEL_STEP = 0.1        # mm, bevels are cut in steps this high


@dataclass(frozen=True)
class Window:
    """In the lid, its corners rounded; `middle` is how far over the wheel's."""
    w: float
    h: float
    middle: float
    round: float = 0.6

    def outline(self, more: float = 0.0) -> CrossSection:
        r, w, h = self.round + more, self.w + 2 * more, self.h + 2 * more
        core = CrossSection.square((w - 2 * r, h - 2 * r)).translate((r - w / 2, self.middle + r - h / 2))
        return core.offset(r, JoinType.Round, 2, 48)


@dataclass(frozen=True)
class Outlines:
    """All that is drawn, in mm, where it stands in the figure at rest: what quick checks read."""
    syllables: tuple[CrossSection, ...]     # each with its Latin; the first in the window
    window: Window
    moon: CrossSection
    flame: CrossSection
    hang_at: np.ndarray                     # middle of the cord's hole

    @cached_property
    def letters(self) -> CrossSection:
        return CrossSection.batch_boolean(list(self.syllables), OpType.Add)


@dataclass(frozen=True)
class Sizes:
    letter: float                           # how high the letters stand
    moon: float                             # and the moon
    bevel: float                            # of the window's edge
    cord_r: float
    cord_bevel: float
    scallops: int                           # hollows round the dial, for the fingertips
    scallop_r: float
    scallop_in: float
    scallop_round: float                    # of the lobes' corners between them
    pit_r: float
    pit_at: float                           # from the dial's middle


class SoyomboMantra(LoosePiece):
    """Case with flame, wheel with syllables, dial and lid: printed apart, put together by hand."""
    name = "soyombo_mantra"

    def __init__(self, geneva: GenevaRing, outlines: Outlines, sizes: Sizes):
        self.geneva, self.outlines, self.sizes = geneva, outlines, sizes

    # ---------------------------------------------------------- the parts

    def _case(self) -> Manifold:
        g, o = self.geneva, self.outlines
        r, b, top = self.sizes.cord_r, self.sizes.cord_bevel, g.top
        hole = lathe([(0, -1), (r + b + 1, -1), (r, b), (r, top - b), (r + b + 1, top + 1), (0, top + 1)], 48)
        # as high as the case, and reaching in past its bevel
        flame = (slab(o.flame, top, g.edge) - hole.translate((*map(float, o.hang_at), 0))
                 - raised(g.circle(g.case_r - g.edge - 0.05), -1, top + 1))
        return g.case() + flame

    def _wheel(self) -> Manifold:
        g = self.geneva
        return g.wheel() + raised(self.outlines.letters, g.wheel_z - 0.1, g.wheel_z + self.sizes.letter)

    def knob(self, less: float = 0.0) -> CrossSection:
        """The dial's outline over the lid, about its middle, a lobe over the pin; its hollows
        `less` mm shallower than they are."""
        g, s = self.geneva, self.sizes
        hollow = CrossSection.circle(max(s.scallop_r - less, 0.0), 64).translate(
            (g.sun_r + s.scallop_r - s.scallop_in, 0))
        step = 360 / s.scallops
        hollows = [hollow.rotate(90 + (k + 0.5) * step) for k in range(s.scallops)]
        lobed = g.circle(g.sun_r) - CrossSection.batch_boolean(hollows, OpType.Add)
        r = s.scallop_round
        return lobed.offset(-r, JoinType.Round, 2, 48).offset(r, JoinType.Round, 2, 48)

    def _dial(self) -> Manifold:
        """A handle of lobes for the fingertips to push against, and a pit for one alone, over the pin."""
        g, s = self.geneva, self.sizes
        low, around, c = g.top + 0.4, g.circle(g.sun_r + 1), g.chamfer
        cuts = [raised(around - self.knob(s.scallop_in - t), low + t, g.height + 1)         # 45 deg below
                for t in np.arange(BEVEL_STEP, s.scallop_in + 1e-9, BEVEL_STEP).tolist()]
        cuts += [raised(around - self.knob().offset(-t, JoinType.Round, 2, 48), g.height - c + t - BEVEL_STEP,
                        g.height + 1) for t in np.arange(BEVEL_STEP, c + 1e-9, BEVEL_STEP).tolist()]
        cuts.append(Manifold.cylinder(s.pit_r, 0, s.pit_r, 64).translate((0, s.pit_at, g.height - s.pit_r + 0.01)))
        return g.dial() - Manifold.batch_boolean(cuts, OpType.Add).translate((0, -g.centre, 0))

    def _lid(self) -> Manifold:
        g, o, bevel = self.geneva, self.outlines, self.sizes.bevel
        cuts = [raised(o.window.outline(), 0, g.height)]
        cuts += [raised(o.window.outline(bevel - t), g.top - t - BEVEL_STEP, g.height)
                 for t in np.arange(0, bevel - 1e-9, BEVEL_STEP).tolist()]
        moon = slab(o.moon, self.sizes.moon + 0.1, 0.3).translate((0, 0, g.top - 0.1))
        return g.lid_plate() - Manifold.batch_boolean(cuts, OpType.Add) + moon

    @cached_property
    def _assembled(self) -> dict[str, Manifold]:
        return {"case": self._case(), "wheel": self._wheel(), "dial": self._dial(), "lid": self._lid()}

    def assembled(self) -> dict[str, Manifold]:
        """Put together, in the middle of a rest, the first syllable in the window."""
        return dict(self._assembled)

    @cached_property
    def _solids(self) -> dict[str, Manifold]:
        s = self._assembled
        flat = {k: m.rotate((180, 0, 0)) if k == "dial" else m for k, m in s.items()}      # on its face
        box = {k: m.bounding_box() for k, m in flat.items()}

        def put(k: str, x: float, y: float) -> Manifold:
            """Its corner there."""
            return flat[k].translate((x - box[k][0], y - box[k][1], -box[k][2]))

        right = box["case"][3] - box["case"][0] + SPACE
        over = {k: b[4] - b[1] + SPACE for k, b in box.items()}
        # two columns: the dial over the case, the lid over the wheel
        return {"case": put("case", 0, 0), "wheel": put("wheel", right, 0), "dial": put("dial", 0, over["case"]),
                "lid": put("lid", right, over["wheel"])}

    def solids(self) -> dict[str, Manifold]:
        """The parts by name, as printed."""
        return dict(self._solids)

    def part_names(self) -> list[str]:
        return ["case", "wheel", "dial", "lid"]

    # ---------------------------------------------------------- how it works

    def in_window(self, turns: float) -> CrossSection:
        """The letters seen through the window after so many turns of the dial."""
        g = self.geneva
        seen = self._assembled["wheel"].slice(g.wheel_z + self.sizes.letter / 2)
        return seen.rotate(-g.wheel_turn(360 * turns)) ^ self.outlines.window.outline()

    def joints(self):
        return [self.geneva.bind(name=f"{self.name}/geneva", resolve=lambda: ((self.assembled(),), {}))]

    def summary(self) -> str:
        g = self.geneva
        return (f"{self.name}: flat, {2 * g.case_r:.1f} mm across, a turn of its {2 * g.sun_r:.0f} mm sun brings the "
                f"next of {g.n_slots} syllables, {g.height:.1f} mm thick, {len(self.part_names())} parts to put together")
