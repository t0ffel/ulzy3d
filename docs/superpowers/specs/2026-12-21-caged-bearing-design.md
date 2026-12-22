# A caged roller bearing for the Soyombo spinner: design

Status: draft, to be approved.

## Why

The printed `soyombo_spinner` does not spin well: its rollers drop a little and block it, and after
spinning they feel about to fall out. Measured on the solids of `RollerBearing`:

- **Blocking.** Rollers leaning alternately along the ring no longer fit in it from 2 deg on; the
  races let them lean 11. Deeper rails (1.4 mm for 1.1) bring that to 9. No size tried got near 2.
  That the ring can lock so is measured; that the print did is inferred.
- **Falling out.** `hold` was 0.97 mm; the first print, which came apart, had 0.96. Rails 1.4 mm
  deep make it 1.57.

## Goals

- A new mechanism, `CagedRollerBearing`, in which neighbouring rollers cannot touch.
- `soyombo_spinner` uses it. Size, sun's hole, flame, moon and clouds stay as they are.
- Prints flat, in place, without supports.

## Not goals

- `RollerBearing` is not removed or changed. It stays in the engine, with its tests.
- No long free spin like a steel bearing's.
- No new figure; `soyombo_gear` is left alone.

It has failed if the cage fuses to the rollers, or the spinner still blocks in the hand.

## Approaches

| | For | Against |
|---|---|---|
| **A. Comb: bars between 14 rollers, a ring over them. Picked** | sturdy, sun's hole stays 24.8 mm, reachable if it fuses | 14 rays, not 18; the ring covers the rollers' middles in front |
| B. Comb, 16 slimmer rollers | nearer today's look | waists 2.4 mm thick |
| C. Pins through 12 hollow rollers | leans least, 3.5 deg | hole 20.4 mm; a fused pin cannot be reached |

Teeth on the rollers come close to `soyombo_gear`; a steel bearing is not printed in place.

## The mechanism

`src/ulzy3d/joints/caged.py`, a `Mechanism` of `inner`, `outer`, `cage`, `roller0`...

- **Races and rollers** as `RollerBearing` with flat rails, but rollers 1.2 mm lower than the
  races: 0.4 mm empty (two layers), then the ring, 0.8 mm. Nothing stands above the races.
- **Cage**: a ring over the rollers and a bar down between each two. It clears the rails by the
  roller gap. Each bar swells 1.0 mm into the rollers' waists, so the rollers keep the cage in.
  Swelling 1.2 mm, its corners overhang 1.6 mm, over the 1.5 allowed; 1.0 mm, they overhang 1.3.
- The feet of all parts are drawn back 0.3 mm, as today.

Sizes: 14 rollers, radius 2.985, rails 1.4 deep, roller to race 0.3, cage to roller 0.25, bars 1.47
at their thinnest.

**Closed-form checks** (`check_invariants`): gaps, walls, bars and overhangs within the print
limits; the bars' swell catches the rollers; rollers' waists thick enough.

**Motions:**

| Motion | Must |
|---|---|
| `spin` | stay clear, the outer race turning all round |
| `pull_up`, `pull_down` | be blocked within `max_play` |
| `roller_up`, `roller_down` | be blocked |
| `cage_up`, `cage_down` | be blocked, the rollers riding along as far as they can (0.8 mm in the sketch) |
| `lean` | be blocked by races and cage within 5 deg, sampled every half degree (4.5 in the sketch) |

## The figure

`soyombo_spinner/design.py` keeps its form. Roller count becomes 14; the cage's gap, swell and ring
are new choices; the bars' thickness is worked out from what the rollers leave. "No roller-wide
hole" goes, as caged rollers cannot bunch; "bars thick enough" comes in its place. The rule that
races hold the rollers (`hold` at least 1.5 mm, my number: half as much again as came loose) stays.
The flame's scale does not change: the balance leaves the bearing out, it being round.

## The print check

`printcheck.mesh_overhangs`, which judges this figure, knows no bridges and would refuse the cage's
ring. `printcheck.overhangs` does, but calls 4 of its 14 equal spans shelves, the others bridges.
Find out why and fix it, with a test, then let the spinner use it (`Piece.overhangs`).

## Tests

- Engine: each invariant and motion refuses a bearing spoiled for it, as for `RollerBearing`. One
  test keeps the reason for the cage: alternately leaning rollers lock `RollerBearing`'s ring at
  2 deg, and in the caged one, leaning as far as they can, none touches the next.
- Figure: shapes recorded anew; every design rule has a setting that breaks it; lock solved anew.
- `make test-all`, since the engine changes.

## Known risks, for the test print

- The ring bridges 6.4 mm over each roller. If it sags 0.4 mm it touches them.
- The cage may drop 0.8 mm and rub on a table the spinner lies on.
- Cage and rollers are 0.25 mm apart, tighter than the 0.3 that printed well.

Print the bearing alone first: `build/caged_bearing_sketch/A.3mf`.

## Left to the builder

How code is shared with `RollerBearing`, field names, and slack grids, as long as the engine's
tests stay about as fast as they are.
