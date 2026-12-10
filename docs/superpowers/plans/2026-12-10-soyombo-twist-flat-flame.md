# Soyombo twist: flat flame Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace soyombo_twist's sharp revolved flame with the flat, one-piece flame of spec revision 8.

**Architecture:** `ScrewSlideJoint` gets an optional central post owned by one wedge; the figure
drops its core, side tongues and tip corbel and adds a flat rounded slab on the post.

**Tech Stack:** Python, manifold3d, pytest.

**Spec:** `docs/superpowers/specs/2026-12-09-soyombo-fidget-design.md`, revision 8.

## Global Constraints

- Flame: 5 mm thick, edges rounded r 1.2, tongue ends r 0.7, tongues >= 1.5 mm wide, inside r 7.
- Post r 7 on wedge 0; others a gap outside it. STEM_R 10. Bevel radii (7.4, 9).
- Every existing check (`checks/`, `make test FIG=soyombo_twist`) keeps passing.

## Review Focus

- Wedges stretched to their end stops: the post must clear every other wedge (pose tests exist).
- The flame's notches: no layer starting in mid-air (printcheck `floating`, in checks).
- Thin ring r 7.4..10 at the stem: still one connected body per wedge (existing genus/decompose test).
- Flame plane vs twist: the flame faces the front at mid-flame, its edge-on view is 5 mm.
- Tongue ends round, not points: test below.

---

### Task 1: `post_r` on ScrewSlideJoint

**Files:** Modify `src/ulzy3d/joints/screw.py`; Test `tests/test_joints.py`

**Interfaces:** Produces `ScrewSlideJoint(post_r: float | None = None, post_wedge: int = 0)`.
`wedge_section(post_wedge)` gains the disc r `post_r`; every other wedge loses the disc grown by
`gap / 2 * tilt(post_r)` each side (so a full gap between). `check_invariants` errors when
`post_r + gap + min_xy_wall > joint_r - head_w / 2 - shrink`.

- [ ] Test `test_screw_post_owned_by_one_wedge`: a small joint with `post_r=4`: section 0
  contains the point (0, 0); sections 1..n-1 stay >= gap from the disc; `check_mechanics` on
  `build_wedges()` returns []. Test `test_screw_post_too_wide_is_refused`: post_r reaching the
  dovetails gives an invariant error.
- [ ] Run, see fail; implement; run, pass. Commit.

### Task 2: Flat flame in the model

**Files:** Modify `figures/soyombo_twist/model.py`, `figures/soyombo_twist/test_soyombo_twist.py`, `README.md`

- [ ] Replace CORE / TONGUE / SIDE_N / TIP_* / `flame_tip` / tongue functions with `FLAME_*`
  constants (the outline in flame units from the spike), `flame_section() -> CrossSection`
  (x, z) and `flame() -> Manifold` (stacked rounded offsets, standing in the twist's plane at
  mid-flame, clipped to r < POST_R). Profile: sun sphere to the pole. HEIGHT = flame top.
- [ ] Tests replacing the tongue/tip ones: flame on wedge 0 only and one piece; 5 mm edge-on;
  three tips with daylight between them seen face-on; tips round (slice 0.5 mm under each tip
  is >= 1.0 mm wide); every other wedge ends below the sun's pole.
- [ ] `make test FIG=soyombo_twist` passes; `make render FIG=soyombo_twist`, look. Commit.
