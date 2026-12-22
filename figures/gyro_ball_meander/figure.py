"""The gyroscope ball put together: the ball, and the rings that turn in it, a meander cut into each."""
from dataclasses import dataclass
from functools import cached_property

from manifold3d import Manifold

from ulzy3d.band import Band, band_ground
from ulzy3d.joints import GimbalRings
from ulzy3d.piece import SolidPiece

LAP = 0.01      # mm, what is joined runs into the other by this, so that the two are one solid
PAD_SIDES = 64


@dataclass(frozen=True)
class Meander:
    """Cut into every shell round its equator, as often on each, so smaller on the inner ones."""
    band: Band
    repeats: int
    depth: float
    wall_deg: float
    pad: float              # mm, left plain round a pin's foot


class GyroBall(SolidPiece):
    """The outermost shell is `rings`' hoop, made up to a ball of radius `ball_r`, levelled top and
    bottom. `rings`' wall holds the meander's depth, so no groove thins what a socket needs. The
    innermost ring is hollowed out to the others' wall."""
    name = "gyro_ball_meander"

    def __init__(self, rings: GimbalRings, ball_r: float, meander: Meander):
        self.rings, self.ball_r, self.meander = rings, ball_r, meander

    @property
    def hollow_r(self) -> float:
        """The ball the innermost ring is hollowed by. Its bore stays at the ends, where a ball
        so small would overhang too far."""
        return self.rings.balls[-1] - self.rings.wall

    def grooves(self, r: float) -> Manifold:
        """What the meander cuts from a ball of radius `r` about the origin."""
        m = self.meander
        return band_ground(r, m.band, m.repeats, m.depth, m.wall_deg, segments=self.rings.segments)

    def pads(self, k: int) -> Manifold:
        """Where the k-th ring keeps its grooves off its pins: 45 deg cones as they are, so they print
        without supports too, but `pad` wider at the ring's outside and running on to its middle."""
        g = self.rings
        tall = g.balls[k] + g.pin + self.meander.pad
        cone = Manifold.cylinder(tall, tall, 0, PAD_SIDES).rotate(
            (-90, 0, 0) if g.axis(k) == "y" else (0, 90, 0))
        return cone + cone.rotate((0, 0, 180))

    @cached_property
    def _solids(self) -> dict[str, Manifold]:
        g, r = self.rings, self.ball_r
        mid = (0, 0, g.height / 2)
        hoop, rings = g.build()

        def disc(r: float) -> Manifold:
            return Manifold.cylinder(g.height, r, r, g.segments)
        ball = Manifold.sphere(r, g.segments) - self.grooves(r)
        ball = (hoop + (disc(r + 1) - disc(g.outer_r - LAP))) ^ ball.translate(mid)
        for k, ring_r in enumerate(g.balls):
            rings[k] -= (self.grooves(ring_r) - self.pads(k)).translate(mid)
        if self.hollow_r > 0:
            rings[-1] -= Manifold.sphere(self.hollow_r, g.segments).translate(mid)
        return dict(zip(self.part_names(), [ball, *rings], strict=True))

    def solids(self) -> dict[str, Manifold]:
        """The parts by name."""
        return dict(self._solids)

    def part_names(self) -> list[str]:
        return ["ball", *(f"ring{k + 1}" for k in range(self.rings.n_rings))]

    def joints(self):
        def resolve():
            return (dict(zip(self.rings.part_names(), self._solids.values(), strict=True)),), {}
        return [self.rings.bind(name=f"{self.name}/rings", resolve=resolve)]

    def summary(self) -> str:
        g = self.rings
        return (f"{self.name}: {2 * self.ball_r:.0f} mm ball levelled to {g.height:.1f} mm, "
                f"{g.n_rings} rings that tumble one in the other, open middle {2 * g.bore_r:.1f} mm")
