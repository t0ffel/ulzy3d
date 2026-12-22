# soyombo_click: a Soyombo that clicks round: design

Status: built, not yet printed.

## Why

The caged roller bearing was printed and is draggy, dull and an effort to turn. Printed rollers at
this radius skid and rub. So no rollers: the effort becomes a click. Everything printed, nothing
bought, no assembly.

## What it is

Hold the sun, turn flame and moon round it: 36 crisp clicks a turn. The sun is an open ring 24.8 mm
across inside, its face closed and engraved with the square meander, 12 repeats round. Flame, moon
and clouds are the spinner's. Prints flat, in place, without supports. Of three
ornaments sketched, sun rays, meander and cloud scroll, the meander was picked.

Not wanted: free spin; flame and moon turning apart (sketched, turned down); holes seen from the
front.

## The mechanism: `ClickRing`, `src/ulzy3d/joints/click.py`

A `Mechanism` of two parts, `hub` and `ring`.

- **Click.** Three fingers, springy arcs 49 deg long cut from the hub, 2.8 mm high from the bed,
  each with a round tip in the ring's 36 teeth. They bend 0.53 mm to pass a tooth.
- **Strength** is the fingers' thickness, in whole lines of plastic, 0.42 mm: 3 soft, 4 as built, 5
  firm. About 1, 2.3 and 4.8 N at the flame's middle; strain 0.43 to 0.75%, the limit 2.
- **Hold.** A ridge all round the hub in a groove of the ring, both 45 deg.
- **Closed front.** Over the fingers the hub slopes out at 45 deg, so it needs no supports.
- 8.7 mm thick, 46.6 mm across; gaps 0.21 mm at the least.

| Motion | Must |
|---|---|
| `click` | stay clear through one tooth with the fingers bent in, needing some bend at the peak and none in the valley |
| `turn` | stay clear all round, fingers bent in |
| `ring_up`, `ring_down` | be blocked within 0.6 mm |

Closed-form: gaps, walls, overhangs, strain, room behind the fingers for their bend, teeth a multiple
of three so all fingers click together.

## The figure

`figures/soyombo_click/`, with `design.py` and `solved.lock` as the spinner has, its rules the same
where they apply, and one more: no light through the front between hub and ring.

## Approaches to sharing flame, moon and clouds

| | For | Against |
|---|---|---|
| **Move them into the engine, both figures use them** | the spinner stays | a refactor of working code first |
| The new figure takes the spinner's place, files and all | least code | no spinner any more, but in git |

Both figures stay, so the first: `src/ulzy3d/flat/`. The spinner's shapes and lock did not change.

## What others use

Published click fidgets make 18 to 46 clicks a turn; one has three spring arms, as here. Makers warn of
clicks too weak rather than too hard: they ask for PLA, not PETG, and for a spring sliced solid, at
its true thickness. None found says how thick theirs is. Hence whole lines, and four.

## Known risks, for the test print

- How the click feels and sounds: forces are estimates. Hence three strengths.
- The ring may rattle: 0.2 to 0.3 mm of play.
- The first turns may need a firm twist to free the 0.21 mm gaps.
