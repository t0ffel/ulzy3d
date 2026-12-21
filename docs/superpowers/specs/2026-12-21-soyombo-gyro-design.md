# The gyroscopic Soyombo: design

Status: built, on the branch `worktree-soyombo-gyro`. Not printed yet.

## Intent

A Soyombo like `soyombo_ball`, but with a gyroscope for its sun: rings that tumble one inside the other.

## Decided

- Three rings, the middle open. A ball in the middle was sketched first and dropped.
- Rings slim from the centre outward (3.5 mm) and high from front to back (10 mm).
- Prints in place, in one go; nothing to put together.

## Approaches

| | For | Against |
|---|---|---|
| **Cone pins, printed in place** (picked) | no assembly; no supports | the pins' gap has to come free in print |
| Loose rings snapped onto pins | gaps free to choose | many small parts; the rings must flex, and PLA cracks |
| Printed in place round a two-part ball | a whole ball for a sun | some assembly; pointless once the middle is open |

## How it works

`GimbalRings` (`joints/gimbal.py`), a `Mechanism`. Each ring is a slice of a ball outside and inside, so the gap stays the
same however it is turned. It hangs in the next one out on two 45° cones, square to the last pair; the first pair is upright.
A cone moves √2 times its gap before it touches, so the gap between rings is worked out as that plus 0.1 mm: only pins rub.
The innermost ring holds no socket. It is thinner, and its bore is straight, as a small ball's slice would overhang.

Checked: walls, gaps, overhang and the pins' reach by formula; on the solids, each ring turned right round, and pushed six ways
until its pins stop it.

Hoop, rays, flame and moon are one body. The lower rays run into the moon and brace it.

## Shared with `soyombo_ball`

Moved into the engine, as a second figure needs them: the bridges to flame and moon (`bridges.py`), the cord's hole
(`relief.hang_hole`), and what the design's rules measure of it (`rules.wall_round`, `rules.hanging_tilt`). No shape changes.

## To find out by printing

Whether 0.3 mm round the pins comes free. If a ring sticks, raise `pin_gap_mm` in `design.py` and run
`make solve FIG=soyombo_gyro`: the rings' gap follows. By the formulas there is room up to 0.52.
