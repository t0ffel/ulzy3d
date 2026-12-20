# Drawings

Flat shapes, one SVG file each, that can be redrawn without touching code. A drawing has no size:
the circle `ring` or the rectangle `tile` in it is what it is drawn against, and the figure that
uses it says how large that is.

| File | What | Used by |
|---|---|---|
| `flame.svg` | the Soyombo's flame | `soyombo_ball`, `soyombo_spinner` |
| `moon.svg` | its moon | `soyombo_ball` |
| `rays.svg` | the sun's rays, and where the groove inside them runs | `soyombo_ball` |
| `meander.svg` | one repeat of the band round the ball | `soyombo_ball`, `naslakh_ball_twist` |
| `naslakh.svg` | the түмэн наслах, the round longevity sign | `naslakh_ball_twist` |

Bracelets and `soyombo_twist` still read their meander from the text grid in `ornaments.py`;
`soyombo_spinner` and `soyombo_gear` make their moon of circles.

## Redrawing one

1. Edit the SVG, and move its marks, the named circles, along with the outline. All of the drawing
   is one path, `outline`; apply any transform to it, as it is refused otherwise. In the meander,
   keep the two ends alike: they meet. In the naslakh, keep the black ring's two edges circles
   about the centre of `ring`: how far out they are is measured on them.
2. `uv run pytest tests/test_drawings.py`: is it still what the figures need? If not, it says what
   is missing or in the wrong place.
3. `make solve FIG=soyombo_ball`, or whichever figure uses it: its lock is stale. What follows
   from the drawing is worked out again; a rule that fails is named.
4. `make test FIG=soyombo_ball`, the same figure. Only the recorded volumes and areas, `SHAPES`
   (on the naslakh ball its mesh hashes too), may fail: look at the figure, then record the new ones.
5. For the flame also `make test FIG=soyombo_spinner`. The ornament engraved in the spinner's flame
   is drawn for this one, in code: if it no longer fits, the tests say so, and it needs redrawing too.
