# soyombo_mantra: a Soyombo that turns the mantra, syllable by syllable: design

Status: printed once; fingers and tabs came out badly, see First print. The mend is not yet printed. `make figure FIG=soyombo_mantra`.

## Why

A prayer wheel (хүрдэ) for the pocket, in the family of the flat Soyombo figures. Turning it should
feel deliberate: one turn of the sun, one syllable, then a rest. Of six ideas, four were sketched and
this one was picked to plan.

## What it is

A flat case 83 mm across with the flame on top, 115 mm high in all, 7.6 mm thick, the dial 8 more. On its front the
sun, a dial to turn with a thumb, lies in its moon; above them is a window. One turn of the sun brings
the next of six syllables into the window: 240 deg of the turn move it, 120 deg hold it still. Sun and
syllables both turn clockwise, as a prayer wheel should, thanks to an internal Geneva. It turns
clockwise only, and clicks as each syllable lands. A hole in the flame takes a cord.

Not wanted: glue, supports, bought parts.

## It is put together by hand

The sketch said "prints in place". It cannot:

- The lid would hang over the moving wheel, some 70 mm across; the limit for a bridge is 15.
- The dial turns inside the closed ring of the wheel, so nothing standing on the bed can hold it.

So four loose parts, as `soyombo_ball` has five, each lying flat without supports:

| Part | Lies | What |
|---|---|---|
| case | floor down | floor with a rail, wall with a groove for the lid's tabs, the flame |
| wheel | floor down | ring with six slots; six syllables and six dots stand on it |
| dial | face down | knob, 45 deg shoulder, lock and pin |
| lid | underside down | window, dial hole with a cone for the shoulder, six springy tabs, a key, moon |

Lay the wheel in the case, set the dial in the wheel, press the lid straight down over it. Six tabs in its
edge, springy arcs that bend in the plane of the print, snap into the groove; the key, under the flame,
stops it turning. To open it, lift the lid with a fingernail in the notch
at 6 o'clock, 12 wide, 1 deep under the lid; it tips about the key. About 10 N either way, by estimate. (Five
lines would take 21: too much by a nail.)

A lid twisted on under a rim was tried first. The ratchet blocks the wheel, so the lid could be undone only
with the dial turned on in step, and in use the pin's push back on the dial may unscrew it.

## Mechanism: `GenevaRing`, `src/ulzy3d/joints/geneva.py`

A `Mechanism` of parts `case, wheel, dial, lid`. All mm; z from the case's underside.

| | |
|---|---|
| slots | 6, 0.6 longer than the pin reaches |
| centre distance | 15, so the pin runs at 15 sin 30 = 7.5 |
| pin radius; slot wider by, each side | 1.5; 0.15 (`turn_fit`) |
| gap, lock to wheel | 0.2 |
| wheel's bore | radius 15 cos 30 + gap = 13.19 |
| least wall between lock's hollow and slot | 1.2, so the lock's radius is 4.45 |
| wheel, outside radius | 37.4, 0.5 clear of the wall |
| rail in the floor, groove under the wheel | from radius 26.15, 1.5 wide, 0.8 high, 0.2 clear; the groove's roof is 45 deg |
| floor / wheel's plate | z 0 to 1.2 / 1.2 to 3.6 |
| syllables / dots | up to 4.2 / 4.4: the dots rub on the lid, not the letters |
| lid | 4.8 to 7.6, radius 39.4 |
| dial | lock and pin from 1.2; shoulder radius 13.2 at 5.0 to 5.2, then 45 deg in to 12 at 6.4; knob to 15.6 |
| dial to lid | 0.2 round the knob; 0.3 above the cone, so 0.21 square to it |
| tabs | six, 28 deg long, 1.68 thick (four lines), the left a mirror of the right, tips down; teeth 0.8 out, 45 deg above and below; bend 0.7, strain 0.5% |
| case | radius 41.6 |

The wheel runs on the rail, not on its rim: friction there has 0.7 of the lever, so it is further from
binding when the pin enters a slot, 13 from the middle. Where they join the shoulder, lock and pin widen
by 0.6: that is where they would break.

The lock is a disc less everything the wheel sweeps, grown by the gap, as seen from the dial. So it is
right by construction, and the motions check it on the solids.

**One way only.** Three springy fingers, cut in the wheel's rim between syllables, trail behind it and
drop into six notches of the case's wall. 34 deg long, 1.68 thick (four lines), their teeth stand 0.8 in
the notches; they bend 0.8 to pass, strain 0.5%, about 0.8 N each. They land 2.5 deg before a rest: with all
play against it the pin may leave the wheel 2.4 deg short of one. Turned back, the wheel stops after 2.6 deg; the dial itself rocks freely during a rest,
and a step half done can be undone.

Measured on the solids: all four parts clear for a whole turn clockwise; the lock 11.1 mm²; at
rest the wheel can be twisted by 2.4 deg at most, near either end of the rest and not at it, and by
4.9 deg if wheel and dial are pushed together by all their play; the lid goes on with its tabs bent, then lifts 0.35 mm at most.

| Motion | Must |
|---|---|
| `turn` | stay clear for a whole turn of the dial clockwise, the fingers bent, the wheel following by the formula |
| `hold_on`, `hold_back` | be blocked within 3 deg, the dial every 4 deg of its rest from -58 to 58 |
| `click` | need the fingers bent between rests, and not at one |
| `turn_back` | be blocked within 3 deg of the wheel |
| `lid_on` | come down clear with the tabs bent, and not with them straight |
| `lid_off` | tilt clear about the key, tabs bent, the dial coming along, to 4 deg |
| `lid_up`, `lid_turn` | be blocked within 0.6 mm and 3 deg |
| `wheel_up`, `dial_up` | be blocked by the lid within 0.6 mm |

## The figure

- **Syllables** ཨོཾ མ ཎི པ དྨེ ཧཱུྃ, all at one size, as set in type, their head-lines
  level: 10.4 mm from the lowest to the highest, the tallest 10; raised 0.6, upright, the next one
  60 deg anticlockwise of the last. Tibetan is a default, not yet confirmed. Each is an SVG, so
  Cyrillic or Soyombo script is six other drawings and no code.
- **Latin under each**, OM MA NI PA DME HUM, capitals 3.4 mm high, Noto Sans Bold, in the same window and
  colour, 1 mm under the lowest Tibetan. As spelt; spoken it is *pad me*. It makes the disc 9 mm wider.
- **Raised, not engraved.** In Noto Serif Tibetan at its heaviest, about 99% of every letter is at
  least one line (0.42 mm) wide; many are not the 0.6 mm a groove needs.
- **Two colours, wheel and lid each on a plate of its own,** without a multi-material printer: all that stands on the wheel starts at one height,
  so one change of filament there colours syllables and dots; likewise the moon on the lid. On a
  shared plate the change would band the other parts. The flame is one with the case, so of its colour.
- **Window** 12.2 by 16.4, 0.8 mm clear round the widest and highest letters, its edge bevelled 2.0 so that
  they can be read aslant.
- **Moon** as `emblem.moon_circles(12)` round the dial, raised 0.8. **Dial** 24 mm across, 8 mm proud,
  a handle of six lobes: the hollows between are 7.4 wide and 3 deep, so that thumb and two fingers push against
  lobes and need not squeeze. In its front a pit 7.6 mm wide, to turn it with one fingertip.
- **Flame** from `flame.svg` at 0.19 mm a unit, as thick as the case, so without a step, 4 mm into its edge.

## Approaches

| | For | Against |
|---|---|---|
| **Four parts, lid snapped on** | goes straight on, colours apart | six slits show in the lid |
| Four parts, lid twisted on | whole lid | fights the ratchet; nothing to grip it by |
| Four parts, lid pressed on six pins | simplest | 2.8 mm deep holds by luck: loose, or it splits the wall |
| Print in place, no lid | nothing to assemble | nothing can hold the dial; no window |
| External Geneva | sturdier lock | turns sun and syllables opposite ways |

## First print

The lid's tabs were badly printed, the wheel's fingers bent. In the G-code their first layer was 1.0 wide under
an arm of 1.68: drawn back 0.2 a side by us, and 0.15 more by the slicer's own elephant foot compensation. So the
outer lines of the second layer lay on air, 15% of them on plastic, and the arms had little to hold them to the bed.
Fingers and tabs are no longer drawn back by us: 60% rests on plastic, and the first layer is 40% bigger. The gaps
beside them, 0.5 and more, or 0.2 at the lid's edge, bear what squash is left. All else is drawn back as before.

It was also very hard to turn. By estimate clean fingers ask some 22 N mm of the dial, 2 N at its edge; bent ones
drag on the case. And the dial, 3 mm proud with scallops 1 deep, gave little to hold. It is now the handle above.
If it is still hard, `finger_lines` 3 takes well under half of that, and clicks softer.

## Known risks, for the test print

- The lid's snap may be too weak or too stiff: the tabs' thickness, in whole lines, sets it.
- The ratchet's click may be too soft: the fingers' thickness, in whole lines, sets it.
- The dial stands on lock and pin alone, so pressed at its edge it rocks, until its cone meets the lid's: 1.4 deg, 0.3 mm.
  That is all the footing there is: the wheel sweeps the rest.
- Forced backwards, the dial loads its 3 mm pin across the layers. By estimate it takes a firm pinch, some
  25 N at the dial's edge, no more.
- The syllables' lettering must be checked by a reader of Tibetan before it is printed.
- How the turning feels: the pin enters each slot along it, so without a knock, but not yet felt.
