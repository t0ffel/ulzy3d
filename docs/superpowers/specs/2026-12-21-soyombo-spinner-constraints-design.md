# The Soyombo spinner as constraints and drawings: design

Status: built, on the branch `soyombo-spinner-constraints`.

## Intent

`soyombo_spinner` is about 40 numbers and its shapes in one file. Which numbers are picked, which follow and which the printer
dictates is told in comments, and the rules are tests: they say a number was wrong, not which may be changed. The two balls
have a design with variables, rules and a lock, and drawings that can be redrawn without code. The spinner gets the same.

## Goals

1. A design: choices, derived numbers and limits apart; every rule named; a lock. Laid out as `soyombo_ball` is.
2. The flame balances the moon by calculation, not by a number found by hand.
3. The cloud scroll and the two cloud webs are SVG files.
4. The licks engraved in the flame follow from its outline, so a redrawn flame needs no code.

## Non-goals

- `soyombo_gear`. It has a moon of the same circles, and keeps `moon_circles`.
- A moon of any outline. The scroll is bent round two circles; a moon drawn otherwise needs another way to bend it.
- A cage, or another bearing. `RollerBearing` changes only by the commit named under "Order".
- The solver. Nothing is searched, as in `soyombo_ball`.

**It has failed if** a shape moves that "What moves in print" does not name.

## Variables

*Yours: size and looks*

| Name | Value | |
|---|---|---|
| `sun_radius_mm` | 23.3 | outer race; the emblem is sized from it |
| `flat_thickness_mm` | 6.0 | flame and moon |
| `bearing_height_mm` | 8.0 | |
| `flame_distance_mm` | 1.5 | bulb to outer race |
| `edge_bevel_mm` | 0.6 | also the radius of their points |
| `engraving_layers` | 4 | whole |

*Yours: feel*

| Name | Value | |
|---|---|---|
| `roller_count` | 18 | whole |
| `roller_radius_mm` | 2.985 | at the ends |
| `roller_step_mm` | 1.1 | how much slimmer at the waist: what holds the races together |
| `roller_gap_mm` | 0.3 | roller to race |

*Settled*

| Name | Value | |
|---|---|---|
| `roller_end_mm` | 1.6 | height of either straight end |
| `cord_height_in_flame` | 50 | flame units over the bulb's centre: the middle tongue's widest part |
| `cord_bevel_mm` | 0.4 | |
| `small_flame_size`, `small_flame_drop` | 0.36, 30 | times the flame; flame units down |
| `lick_width_mm`, `lick_end_mm` | 1.2, 0.6 | widest, at the ends |
| `most_lean_deg` | 12 | today 11 |

*Worked out*

| Name | From | Value |
|---|---|---|
| `race_wall_mm` | sun radius less pitch circle, roller and gap | 2.163 |
| `roller_waist_mm` | radius less step | 1.885 |
| `roller_spacing_mm` | `min_gap` + 0.03: the first layer of the rollers' upper ends prints 0.03 mm wider | 0.23 |
| `rail_lip_mm` | two layers, or the flat steps fuse | 0.4 |
| `flame_scale` | balance, below | 0.204; 0.2036 before the wider cord hole |
| `engraving_depth_mm` | layers | 0.8 |
| `web_height_mm` | half the thickness | 3.0 |

*Limits*: `layer`, `bead`, `min_gap`, `min_xy_wall`, `load_z_wall`, `max_cantilever`, `elephant_foot`, `cord_hole`.

**The sun's size is picked and the race's wall is what is left**, not the other way round as in the code today. So other rollers do
not resize the emblem, and rollers too fat are refused by the wall.

**Balance.** `flame_scale` is where the body's centre of mass lies on the sun's axis. The race is round and has no moment; the moon does not depend on it and is built once.
It is found by secants to 1e-3 mm, then rounded to 0.0001, which moves the centre by at most 0.01 mm.
Closer makes no sense: the solids' outlines are simplified, and the centre jitters by up to 4e-4 mm. Unrounded, another machine could find another number, and call the lock
stale. Every import works it out, so it must take under 1 s, and the same numbers are not worked out twice in a run.
Numbers that no flame balances raise `ValueError`, which `refused` reports as "cannot be built".

## Drawings

| File | Drawn against | Holds |
|---|---|---|
| `flame.svg` | ring | as today |
| `moon_scroll.svg` | `strip` | half the scroll |
| `moon_cloud.svg`, `flame_cloud.svg` | ring | a web, and its curls as `engraving` |

First versions are exported from today's code.

**Two additions to the loader.**
- A second path, `engraving`, where a drawing asks for it. It must lie within the outline. A file with one that nobody asked for, or without one that somebody did, is refused.
- `against="strip"`: a rectangle `strip`, whose height is the moon's thickness and whose left edge is the moon's middle. The outline may cross the left
  edge, as the mirror image covers it, and none of the others.

**The scroll** is bent by today's `moon_chart`, its sides first cut to at most 0.02 of the strip's height, and mirrored. It shrinks towards the horns, so
grooves there are drawn wider against the strip. Tried with today's scroll: old and new differ by 2.7 mm^2 of 155, along the grooves' edges, as today's are round discs
strung on the bent line.

**The clouds** are drawn longer than the gap is wide. A web is lower than flame and moon, so what reaches into them is not seen. Code trims
it only where it would reach through the race to the rollers. The clouds scale with the sun, `flame_distance_mm` does not: set far wider, the web no longer reaches, and "webs join" says so.

**The moon** stays two circles. A rule asks that they match `moon.svg` within 1 mm^2; today they differ by 0.34 of 720. So a redrawn `moon.svg` does not leave the spinner behind unseen.

## The licks

- A side lick runs up the middle of its tongue, midway between the edges at each height, from where the tongue parts from the bulb to where the
  lick's end would come nearer the bevel than a line of plastic. Below, it goes on for 30 deg round the bulb's centre.
- The middle one starts a wall above the cord's hole and ends by the same rule.
- The bulb's radius is half the outline's greatest width, its centre that far above `foot`.

Tried: the midpoints are today's hand-set points within 2.5 flame units, 0.5 mm, and side by side the two look alike. Two things were just over today's tests, and are put
right by ending each lick where its end is a line of plastic and 0.05 mm clear of the bevel all round: 0.06 mm^2 of lick in the rim at the tips, and a sliver of 0.20 mm^2 where 0.15 is allowed. The tests stay as they are; the ends give way.

A flame without three tongues is refused by a rule of its own.

## Rules

| Rule | Tier | Basis |
|---|---|---|
| drawings keep what they must; flame has three tongues; moon as drawn | algebra | function |
| whole numbers: `roller_count`, `engraving_layers` | algebra | function |
| bearing invariants | section | physical |
| no roller-wide hole when they bunch: `bunched_gap` < 2 x roller radius | section | evidence: the first print's was 7.0 mm |
| wall round the cord >= `min_xy_wall` | section | physical |
| engraving leaves a rim: a bead inside the bevel | section | physical |
| engraving leaves no slivers over 0.15 mm^2 | section | physical |
| grooves at least 0.6 mm wide | section | physical: a drawn groove shrinks towards the horns |
| webs bear: `web_height_mm` - `engraving_depth_mm` >= `load_z_wall`; each at least 5 walls wide, at the race and 0.5 mm into flame or moon | section | physical |
| webs join: body in one piece; webs clear of the rollers | mesh | function |
| flame, race and moon apart on the front | mesh | design |
| balanced: centre of mass within 0.3 mm of the axis | mesh | function |
| bearing works: `check_mechanics` | mesh | function |
| prints without supports | mesh | physical |

"Balanced" is measured on the finished body, so it checks the formula and does not repeat it.

## What moves in print

Each in a commit of its own, its shapes recorded again with the reason and the old numbers.

1. `flame_scale` 0.2035 to 0.2036, `sun_radius_mm` to 23.3: microns.
2. **The cord's hole 2.5 to 3.0 mm**, the shared limit. 1.5 mm of wall is left round it, bevel aside; 1.2 is needed.
3. The scroll's groove edges, 2.7 mm^2 of 155. The clouds not at all.
4. The licks.

## Order

Each step leaves the tests passing and can be merged alone.

1. `f7eeb2d`, from `worktree-soyombo-roller-gap`: the rollers' lean checked with their middle free to move, `max_lean` 12.
2. Shapes recorded; the figure split and made a design. Nothing moves.
3. Balance and the sun's size; then the cord's hole.
4. The loader; the clouds; the scroll.
5. The licks.

## Calls made here

1. `stash@{0}` is not used: `main` has its `shift` and `hold`, and flat rails in place of its slopes. Its least hold of 1.5 mm would refuse today's bearing, 0.975, but was set for slopes that ride up.
2. The licks are a formula rather than a drawing, so that one redrawn flame is enough.
3. `max_play` and the bearing's `foot` stay the joint's own defaults.
