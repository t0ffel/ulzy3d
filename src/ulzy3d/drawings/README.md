# Drawings

Flat shapes, one SVG file each, that can be redrawn without touching code. A drawing has no size:
the circle `ring` or the rectangle `tile` or `strip` in it is what it is drawn against, and the
figure that uses it says how large that is. A path `engraving`, where there is one, is what is cut
into the `outline`.

| File | What | Used by |
|---|---|---|
| `flame.svg` | the Soyombo's flame | `soyombo_ball`, `soyombo_spinner`, `soyombo_mantra` |
| `moon.svg` | its moon | `soyombo_ball` |
| `rays.svg` | the sun's rays, and where the groove inside them runs | `soyombo_ball` |
| `flame_cloud.svg`, `moon_cloud.svg` | the webs that hold flame and moon to a flat figure's sun, and the curls cut into them | `soyombo_spinner` |
| `moon_scroll.svg` | half the cloud scroll engraved in the moon, on a straight strip that is bent round it | `soyombo_spinner` |
| `meander.svg` | one repeat of the band round the ball | `soyombo_ball`, `naslakh_ball_twist` |
| `naslakh.svg` | the түмэн наслах, the round longevity sign | `naslakh_ball_twist` |

Bracelets and `soyombo_twist` still read their meander from the text grid in `ornaments.py`;
`soyombo_spinner` and `soyombo_gear` make their moon of circles. The spinner has a rule that they
are still what `moon.svg` shows.

## Redrawing one

1. Edit the SVG, and move its marks, the named circles, along with the outline. All of the drawing
   is one path, `outline`; apply any transform to it, as it is refused otherwise. In the meander,
   keep the two ends alike: they meet. In the naslakh, keep the black ring's two edges circles
   about the centre of `ring`: how far out they are is measured on them.
2. `uv run pytest tests/test_drawings.py`: is it still what the figures need? If not, it says what
   is missing or in the wrong place. For the naslakh also `uv run pytest tests/test_naslakh.py`: it
   records how far out the ring's two edges are, 0.85 and 0.95 of `ring`, so a ring drawn wider,
   narrower or elsewhere fails there.
3. `make solve FIG=soyombo_ball`, or whichever figure uses it: its lock is stale. What follows
   from the drawing is worked out again; a rule that fails is named.
4. `make test FIG=soyombo_ball`, the same figure. Only recorded numbers may fail: look at the
   figure, then record the new ones. On `soyombo_ball` they are the volumes and areas, `SHAPES`. On
   `naslakh_ball_twist` they are the volumes, areas and mesh hashes; and, where a ring or a weight of
   line drawn otherwise moves them, also the ring's width (0.10), what is solved (the twist, 76, first
   of all), the hoop's thickness and the room at the notch. Record those of `tests/test_naslakh.py`
   again too.
5. The flame is the spinner's too: do 3 and 4 for `soyombo_spinner` as well. The small flame and the
   licks engraved in it, and its balance with the moon, follow the outline; it must keep its three
   tongues.

Of the spinner's own: `moon_scroll.svg` is bent round the moon and shrinks with it towards the
horns, to half at the last curl, so draw the grooves wider there. Draw the clouds longer than their
gaps at both ends; what reaches into flame, moon and race is hidden or cut off.
