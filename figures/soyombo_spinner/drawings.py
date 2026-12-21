"""What the spinner draws, in one record, so that any of it can be swapped. The outlines are the
engine's (`ulzy3d.drawings`), as files to be redrawn; `parts` and `connectors` size and place them."""
from dataclasses import dataclass, fields

from manifold3d import CrossSection

from ulzy3d.drawings import Drawing, fingerprint
from ulzy3d.emblem import FLAME, FLAME_CLOUD, MOON, MOON_CLOUD, MOON_SCROLL


@dataclass(frozen=True)
class Drawings:
    flame: Drawing = FLAME
    moon: Drawing = MOON        # not built from: the moon made of circles must look like it
    moon_scroll: Drawing = MOON_SCROLL
    flame_cloud: Drawing = FLAME_CLOUD
    moon_cloud: Drawing = MOON_CLOUD

    @property
    def sources(self) -> tuple[Drawing, ...]:
        """All of them, for what each must keep."""
        return tuple(getattr(self, k.name) for k in fields(self))

    def hashes(self) -> dict[str, str]:
        """A short hash of each, for the lock: the same on any machine, another if redrawn."""
        return {d.name: fingerprint(d.outline, d.engraving or CrossSection(), d.tile or (), d.strip or (), *([*m.at, m.r] for _, m in sorted(d.marks.items())))
                for d in self.sources}


DRAWINGS = Drawings()
