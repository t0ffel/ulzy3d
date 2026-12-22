# soyombo_mantra: a Soyombo that turns the mantra, syllable by syllable: design

Status: proposed. A sketch of all four parts works: `make sketch FIG=soyombo_mantra`.

## Why

A prayer wheel (хүрдэ) for the pocket, in the family of the flat Soyombo figures. Turning it should
feel deliberate: one turn of the sun, one syllable, then a rest. Of six ideas, four were sketched and
this one was picked to plan.

## What it is

A flat case 84 mm across with the flame on top, 116 mm high in all, 7.6 mm thick, the dial 1 more. On its front the
sun, a dial to turn with a thumb, lies in its moon; above them is a window. One turn of the sun brings
the next of six syllables into the window: 240 deg of the turn move it, 120 deg hold it still. Sun and
syllables both turn clockwise, as a prayer wheel should, thanks to an internal Geneva. Turned back, it
steps back. A hole in the flame takes a cord.

Not wanted: glue, supports, bought parts; a click; a stop against turning back.

## It is put together by hand

The sketch said "prints in place". It cannot:

- The lid would hang over the moving wheel, some 70 mm across; the limit for a bridge is 15.
- The dial turns inside the closed ring of the wheel, so nothing standing on the bed can hold it.

So four loose parts, as `soyombo_ball` has five, each lying flat without supports:

| Part | Lies | What |
|---|---|---|
| case | floor down | floor, wall, six pins, the flame |
| wheel | floor down | ring with six slots; six syllables and six dots stand on it |
| dial | face down | knob, flange, lock and pin |
| lid | underside down | window, dial hole, moon; rebate for the flange underneath |

Lay the wheel in the case, set the dial in the wheel, press the lid over the knob onto the six pins.
They show on the front as rivets.

## Mechanism: `GenevaRing`, `src/ulzy3d/joints/geneva.py`

A `Mechanism` of parts `case, wheel, dial, lid`. All mm; z from the case's underside.

| | |
|---|---|
| slots | 6 |
| centre distance | 15, so the pin runs at 15 sin 30 = 7.5 |
| pin radius; slot wider by, each side | 1.5; 0.15 (`turn_fit`) |
| gap, lock to wheel and wheel to case | 0.25 |
| least wall between lock's hollow and slot | 1.2, so the lock's radius is 4.4 |
| wheel, outside radius | 36 |
| floor / wheel's plate | z 0 to 1.2 / 1.2 to 3.6 |
| syllables / dots | up to 4.2 / 4.4: the dots rub on the lid, not the letters |
| lid | 4.8 to 7.6; rebate up to 6.4 |
| dial: lock and pin / flange / knob | 1.2 to 5.0 / 5.0 to 6.2, radius 11.2 / to 8.6, radius 10 |
| knob to lid | 0.25 |
| case wall | 36.25 to 42 |
| pins | six, radius 1.5, at 0, 60 .. 300 deg, `push_fit` in the lid's holes |

The lock is a disc less everything the wheel sweeps, grown by the gap, as seen from the dial. So it is
right by construction, and the motions check it on the solids.

Measured on the sketch's solids: all four parts clear for a whole turn either way; the lock 2.1 mm
thick, 10.6 mm²; at rest the wheel can be twisted by 2.4 deg at most; the lid goes on clear and lets
wheel and dial lift 0.5 and 0.3 mm; every part prints without supports.

| Motion | Must |
|---|---|
| `turn` | stay clear for a whole turn of the dial, the wheel following by the formula |
| `hold_on`, `hold_back` | be blocked within 3 deg, the dial anywhere in its rest |
| `lid_on` | come down over the rest without touching |
| `wheel_up`, `dial_up` | be blocked by the lid within 0.6 mm |

## The figure

- **Syllables** ཨོཾ མ ཎི པ དྨེ ཧཱུྃ, each 10 mm high, raised 0.6, upright in the window, the next one
  60 deg anticlockwise of the last. Tibetan is a default, not yet confirmed. Each is an SVG, so
  Cyrillic or Soyombo script is six other drawings and no code.
- **Latin under each**, OM MA NI PA DME HUM, capitals 3.4 mm high, Noto Sans Bold, in the same window and
  colour, 1.2 mm under the Tibetan. As spelt; spoken it is *pad me*. This is why the disc is 84 mm and not
  75: smaller Tibetan would have lines too thin to print.
- **Raised, not engraved.** In Noto Serif Tibetan at its heaviest, over 99% of every letter is at
  least one line (0.42 mm) wide. Of ཧཱུྃ 13% is under the 0.6 mm a groove needs.
- **Two colours without a multi-material printer:** all that stands on the wheel starts at one height,
  so one change of filament there colours syllables and dots; likewise the moon on the lid.
- **Window** 12 by 15.6, from 19.8 to 35.4 above the middle, its upper edge bevelled 0.6.
- **Moon** as `emblem.moon_circles(10)` round the dial, raised 0.8. **Dial** with twelve rays and a
  pit for the thumb.
- **Flame** from `flame.svg` at 0.19 mm a unit, 6 thick, 4 mm into the case's edge.

## Approaches

| | For | Against |
|---|---|---|
| **Four parts, lid pressed on pins** | clean front, colours apart, each part easy | assembly; the press fit is untried at 2.8 mm deep |
| Print in place, no lid | nothing to assemble | nothing can hold the dial; no window |
| External Geneva | sturdier lock | turns sun and syllables opposite ways |

## Known risks, for the test print

- The lid may come loose: raise the pins' radius in `design.py`, or use a drop of glue.
- The syllables' lettering must be checked by a reader of Tibetan before it is printed.
- How the turning feels: the pin enters each slot along it, so without a knock, but not yet felt.
