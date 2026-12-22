"""The Soyombo flat, as the flat figures have it: flame and moon, engraved, with the clouds that hold
them to a ring, the sun. `env` holds the numbers that `variables` names, and the ring's radius."""
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import cached_property, lru_cache

import numpy as np
from manifold3d import CrossSection, Manifold

from .. import plate
from ..emblem import disc, slab
from . import connectors, parts
from .connectors import Cloud
from .drawings import Drawings

LINE = 0.42             # mm, a line of plastic as sliced
LICK_SPARE = 0.05       # mm, more than a line of plastic round a lick's end


@dataclass(frozen=True)
class Outlines:
    """All that is drawn, in mm, where it stands: what quick checks read."""
    flame: CrossSection
    moon: CrossSection
    flame_ornament: CrossSection        # to engrave, as is the scroll
    scroll: CrossSection
    eye: CrossSection                   # the cord's hole, without its bevel
    clouds: tuple[Cloud, Cloud]         # to the flame, to the moon

    @cached_property
    def web(self) -> CrossSection:
        return self.clouds[0].web + self.clouds[1].web


def _licks(draw: Drawings, env) -> list[np.ndarray]:
    """Their lines: each ends where a line of plastic and LICK_SPARE are left round its end, inside
    the bevel; the middle one begins a wall over the cord's hole."""
    end, scale = env["lick_end_mm"], env["flame_scale"]
    tip, up = parts.EYE_TIP
    clear = end / 2 + env["edge_bevel_mm"] + LINE + LICK_SPARE
    over = up + tip + env["cord_bevel_mm"] + env["min_xy_wall"] + end / 2
    return parts.licks(draw.flame, clear=clear / scale,
                       above=env["cord_height_in_flame"] + over / scale)


def outlines(draw: Drawings, env, scroll: CrossSection | None = None) -> Outlines:
    """`scroll`: where it is made already; the flame's scale does not change it."""
    sun_r, scale = env["sun_radius_mm"], env["flame_scale"]
    y = parts.bulb_y(draw.flame, sun_r, env["flame_distance_mm"], scale)
    lit = parts.flame_section(draw.flame, scale, y)
    return Outlines(
        flame=lit, moon=parts.moon_section(sun_r),
        flame_ornament=parts.flame_ornament(
            lit, scale, y, _licks(draw, env), size=env["small_flame_size"], drop=env["small_flame_drop"],
            width=env["lick_width_mm"], end=env["lick_end_mm"]),
        scroll=scroll or parts.bent(draw.moon_scroll.on_strip(), sun_r),
        eye=parts.eye_section(y + env["cord_height_in_flame"] * scale, env["cord_hole"] / 2),
        clouds=(connectors.cloud(draw.flame_cloud, sun_r), connectors.cloud(draw.moon_cloud, sun_r)))


def flame(draw: Drawings, env, o: Outlines) -> Manifold:
    """With its hole, its ornament and its web."""
    h, depth, scale = env["flat_thickness_mm"], env["engraving_depth_mm"], env["flame_scale"]
    y = parts.bulb_y(draw.flame, env["sun_radius_mm"], env["flame_distance_mm"], scale)
    hole = parts.eyelet(y + env["cord_height_in_flame"] * scale, env["cord_hole"] / 2,
                        env["cord_bevel_mm"], h)
    flat = slab(o.flame, h, env["edge_bevel_mm"]) - hole
    return parts.engrave(flat, o.flame_ornament, h, depth) + o.clouds[0].solid(env["web_height_mm"], depth)


def moon(env, o: Outlines) -> Manifold:
    """With its ornament and its web."""
    h, depth = env["flat_thickness_mm"], env["engraving_depth_mm"]
    flat = slab(o.moon, h, env["edge_bevel_mm"])
    return parts.engrave(flat, o.scroll, h, depth) + o.clouds[1].solid(env["web_height_mm"], depth)


def _moment(m: Manifold) -> tuple[float, float]:
    """(volume, volume times how far up its centre is)."""
    part = plate.from_manifold(m)
    mass = plate.volume(part)
    return mass, float(mass * plate.centre_of_mass(part)[1])


def _off_race(o: Outlines, env) -> Outlines:
    """The webs only as far as they stand out of the race."""
    race = disc(0, env["sun_radius_mm"])
    return replace(o, clouds=tuple(replace(c, web=c.web - race) for c in o.clouds))


def balance(draw: Drawings, names: tuple[str, ...]) -> Callable[..., float]:
    """The flame's scale of the numbers `names`: the moon's moment about the sun is the flame's.
    The race has none, being round, so it is left out, and what of the webs lies in it."""
    @lru_cache(maxsize=None)            # rules and room ask again and again
    def scale(*values: float) -> float:
        env = dict(zip(names, values))
        near = 0.0087 * env["sun_radius_mm"]        # as today's emblem is; it only starts there
        first = outlines(draw, {**env, "flame_scale": near})
        moons = _moment(moon(env, _off_race(first, env)))

        def offset(s: float) -> float:
            with_s = {**env, "flame_scale": s}
            lit = flame(draw, with_s, _off_race(outlines(draw, with_s, first.scroll), env))
            mass, its = _moment(lit)
            return (its + moons[1]) / (mass + moons[0])
        return parts.balanced_scale(offset, (near, 1.01 * near))
    return scale
