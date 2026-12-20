"""The ball Soyombo put together: parts and connectors into the pieces that are printed."""
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from manifold3d import Manifold

from ulzy3d import plate
from ulzy3d.joints import BayonetSocket

from .connectors import Bridges
from .parts import Ring, Sun

SPACE = 6.0             # mm, between pieces on the plate


@dataclass(frozen=True)
class Built:
    """The parts where they belong in the closed figure, but for the sun's pieces, as made."""
    sun: Sun
    ring: Ring
    moon: Manifold
    flame: Manifold         # its cord hole cut
    bridges: Bridges

    @cached_property
    def body(self) -> Manifold:
        """Hoop, moon and flame, fused by the bridges."""
        b = self.bridges
        return self.ring.hoop + self.flame + self.moon + (b.moon + b.flame)


class BallSoyombo:
    """Body, ring cap, two halves of the sun and their pin: printed apart, put together by hand.

    `make` builds the parts, once, when first asked for. What quick checks read is given apart
    from it."""
    name = "soyombo_ball"
    loose = True

    def __init__(self, socket: BayonetSocket, make: Callable[[], Built], *, pin_l: float,
                 moon_d: float, flame_outline: np.ndarray, hang_at: np.ndarray, bridges: Bridges):
        self.socket, self._make, self.pin_l, self.moon_d = socket, make, pin_l, moon_d
        self.flame_outline, self.hang_at, self.bridges = flame_outline, hang_at, bridges

    @cached_property
    def built(self) -> Built:
        return self._make()

    def ball(self) -> Manifold:
        """The sun put together, about the origin, without its pin."""
        half = self.built.sun.dome
        return half + half.rotate((0, 180, 0))

    def assembled(self) -> dict[str, Manifold]:
        """The closed figure, by part name."""
        b, mid = self.built, self.socket.height / 2
        return {"body": b.body, "cap": b.ring.cap,
                "sun1": b.sun.dome.translate((0, 0, mid)),
                "sun2": b.sun.dome.rotate((0, 180, 0)).translate((0, 0, mid)),
                "pin": b.sun.pin.translate((0, 0, mid - self.pin_l / 2))}

    @cached_property
    def _solids(self) -> dict[str, Manifold]:
        """On the bed, close together. The cap lies on its front. The pin lies down, its layers
        along it: standing it would snap between two of them."""
        b, ball_r = self.built, self.socket.ball_r
        body, cap, half = b.body, b.ring.cap, b.sun.dome
        _, _, _, right, top, _ = body.bounding_box()
        left, cap_r = right + SPACE, cap.bounding_box()[3]
        low = top - 2 * cap_r - SPACE - ball_r
        cap_down = cap.rotate((180, 0, 0)).translate((0, 0, self.socket.height))
        peg = b.sun.pin.rotate((90, 0, 0))
        x0, y0, z0, _, y1, _ = peg.bounding_box()
        return {"body": body,
                "cap": cap_down.translate((left + cap_r, top - cap_r, 0)),
                "sun1": half.translate((left + ball_r, low, 0)),
                "sun2": half.translate((left + 3 * ball_r + SPACE, low, 0)),
                "pin": peg.translate((left + 2 * cap_r + SPACE - x0, top - cap_r - (y0 + y1) / 2,
                                      -z0))}

    def solids(self) -> dict[str, Manifold]:
        """The parts by name, as printed."""
        return dict(self._solids)

    def part_names(self) -> list[str]:
        return ["body", "cap", "sun1", "sun2", "pin"]

    def parts(self) -> list[tuple[np.ndarray, np.ndarray]]:
        return [plate.from_manifold(m) for m in self._solids.values()]

    def assembled_parts(self) -> list[tuple[np.ndarray, np.ndarray]]:
        return [plate.from_manifold(m) for m in self.assembled().values()]

    def joints(self):
        def resolve():
            return (self.ball(), self.built.body, self.built.ring.cap), {}
        return [self.socket.bind(name=f"{self.name}/socket", resolve=resolve)]

    def summary(self) -> str:
        return (f"{self.name}: flat, its sun a loose {2 * self.socket.ball_r:.1f} mm ball, moon "
                f"{self.moon_d:.1f} mm across, ring {self.socket.height:.1f} mm thick, "
                f"{len(self.part_names())} parts to put together")
