# Soyombo Twist Fidget Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A print-in-place Soyombo (flame / sun / moon) fidget made of 12 interlocking spiral wedges, written as a P2S-ready 3MF by `buryad soyombo`.

**Architecture:** One module `src/buryad/soyombo.py` built on manifold3d: a revolved profile body, a 2D jointed wedge section twist-extruded 12 times and intersected with the body, and a minimal 3MF writer. A CLI subcommand and Make target expose it.

**Tech Stack:** Python ≥3.11, manifold3d (`Manifold`, `CrossSection`), numpy, pytest, uv.

**Spec:** `docs/superpowers/specs/2026-12-09-soyombo-fidget-design.md`

## Global Constraints

- PLA, 0.4 mm nozzle, printed upright, no supports, Bambu P2S (256 × 256 × 256 mm bed).
- Size ≈ 56 mm tall (`HEIGHT = 56.0`), ≈ 48 mm across (max r = 24.0).
- 12 wedges (`N_WEDGES = 12`), twist `TWIST_RATE = 2.2` deg/mm, central hole `HOLE_R = 2.0`.
- Wedge gap `GAP = 0.4` mm; tests require ≥ 0.35 mm everywhere.
- Joint zone r ≈ 7–12 mm; profile r(z) ≥ 14 mm everywhere between z = 0 and the start of the flame taper.
- Downward-facing profile ≤ 45° from vertical.
- Smooth surface; no relief. No STEP export. Geometry built from scratch, never from the egg mesh.
- Reuse print limits from `tests/printing.py` (`MIN_XY_WALL = 1.2`, `MIN_BED_CONTACT = 0.8`).

## Review Focus

1. Thin slivers where the outer surface clips a tongue near the top/base → a wedge splits into several pieces. Expect each wedge to be one connected body (test in Task 2).
2. Tongue neck too thin after the gap shrink → head snaps off in print. Expect the section to survive `offset(-MIN_XY_WALL/2)` as one piece (test in Task 2).
3. Twist too coarse (few `n_divisions`) → faceted spirals that bind when sliding. Expect the screw-slid wedge to stay disjoint from neighbours (test in Task 2).
4. Bambu Studio opening the 3MF as 12 objects or off-bed. Expect one `<object>`, one `<item>`, z-min = 0, centred on the bed (test in Task 3).
5. Running `buryad soyombo` with no `build/` directory → crash. Expect it to create the parent dir (test in Task 3).

---

### Task 1: Profile and revolved body

**Files:**
- Modify: `pyproject.toml` (add `manifold3d` to dependencies via `uv add manifold3d`)
- Create: `src/buryad/soyombo.py`
- Test: `tests/test_soyombo.py`

**Interfaces:**
- Produces:
  - constants `HEIGHT, N_WEDGES, TWIST_RATE, HOLE_R, GAP, JOINT_R` in `soyombo.py`
  - `PROFILE: list[tuple[float, float]]` control points (r, z)
  - `profile(n: int = 200) -> np.ndarray` shape (n, 2), columns (r, z), z increasing from 0 to HEIGHT, r ≥ 0, smooth curve through `PROFILE`
  - `body() -> manifold3d.Manifold` the profile revolved about z (solid, includes the axis)

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np
from buryad import soyombo as s
from printing import MIN_BED_CONTACT

def test_profile_size():
    p = s.profile()
    assert p[0, 1] == 0 and abs(p[-1, 1] - s.HEIGHT) < 1e-6
    assert 23.5 <= p[:, 0].max() <= 24.5
    assert p[0, 0] >= 12 and p[0, 0] >= MIN_BED_CONTACT  # flat base, stands

def test_profile_keeps_joint_zone():
    p = s.profile()
    sun_top = p[np.argmax(np.where(p[:, 1] > 26, p[:, 0], 0)), 1]  # z of sun's widest point
    below = p[p[:, 1] <= sun_top]
    assert below[:, 0].min() >= 14.0

def test_profile_overhang_max_45():
    p = s.profile()
    dr, dz = np.diff(p[:, 0]), np.diff(p[:, 1])
    outward = dr > 0                      # surface moving out while going up = overhang
    assert np.all(dr[outward] <= dz[outward] + 1e-6)

def test_body_bbox():
    b = s.body().bounding_box()           # (xmin, ymin, zmin, xmax, ymax, zmax)
    assert abs(b[2]) < 1e-6 and abs(b[5] - s.HEIGHT) < 1e-6
    assert 47 <= b[3] - b[0] <= 49
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_soyombo.py -v`
Expected: FAIL, `ImportError` / `ModuleNotFoundError: buryad.soyombo`

- [ ] **Step 3: Implement**

`uv add manifold3d`. In `soyombo.py`: constants per Global Constraints, `JOINT_R = 10.0`.
`PROFILE` starting points (r, z) — moon bowl, rim, groove, sun, flame:

```python
PROFILE = [(14, 0), (17.5, 4), (21.5, 10), (23.5, 16), (24, 20),   # moon bowl → rim
           (21, 22.5), (16, 24.5),                                  # rim top → groove
           (19, 29), (20.5, 34),                                    # sun underside → widest
           (19, 40), (15, 46), (9, 51), (4, 54.5), (0, 56)]         # flame taper → tip
```

`profile()`: centripetal Catmull-Rom through `PROFILE`, resampled to n points (monotone in z is not required — the rim-to-groove step goes inward). If the spline overshoots the 45° rule, adjust points, not the test. `body()`: `CrossSection([pts_with_axis], ...)` → `Manifold.revolve(cs, circular_segments=128)`. Polygon is (r, z) closed via (0, HEIGHT) → (0, 0).

- [ ] **Step 4: Run tests**

Run: `uv run pytest tests/test_soyombo.py -v`
Expected: 4 PASS

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml uv.lock src/buryad/soyombo.py tests/test_soyombo.py docs/superpowers
git commit -m "Soyombo fidget: revolved flame/sun/moon body"
```

---

### Task 2: Jointed spiral wedges

**Files:**
- Modify: `src/buryad/soyombo.py`
- Test: `tests/test_soyombo.py`

**Interfaces:**
- Consumes: `body()`, constants from Task 1
- Produces:
  - `wedge_section(k: int) -> CrossSection` wedge k's 2D section (already shrunk by GAP/2)
  - `screw(m: Manifold, dz: float) -> Manifold` translate by dz along z and rotate by `dz * TWIST_RATE` degrees about z
  - `wedges() -> list[Manifold]` 12 wedges, each `extrude(wedge_section(k), HEIGHT, twist)` ∩ `body()`; cached (`functools.cache`)

Section algorithm (the one non-obvious part): build an exact partition, then shrink each cell by GAP/2 so every gap is exactly GAP.

```
S_k  = annular sector HOLE_R .. 30 mm, angles [k*30°, (k+1)*30°)
T_k  = tongue on S_k's leading edge (angle (k+1)*30°), protruding into S_{k+1}:
       neck 1.6 wide × 1.8 long, perpendicular to the seam, centred at r = JOINT_R,
       then arrowhead triangle base 3.4, height 1.6  (≈ egg: neck 1.2, head 3 after shrink)
cell_k = (S_k ∪ T_k) − T_{k−1}
wedge_section(k) = cell_k.offset(−GAP/2, join_type=Round)
```

- [ ] **Step 1: Write the failing tests**

```python
from printing import MIN_XY_WALL

def test_section_wall_survives_min_wall():
    sec = s.wedge_section(0)
    assert len(sec.offset(-MIN_XY_WALL / 2).decompose()) == 1  # neck/head not thinner than 1.2

def test_twelve_connected_wedges():
    w = s.wedges()
    assert len(w) == 12
    assert all(len(m.decompose()) == 1 and m.volume() > 1000 for m in w)

def test_neighbour_gap():
    w = s.wedges()
    for k in range(12):
        assert w[k].min_gap(w[(k + 1) % 12], 1.0) >= 0.35

def test_wedge_slides_along_spiral():
    w = s.wedges()
    for dz in (-3.0, 3.0):
        moved = s.screw(w[0], dz) ^ s.body()  # stay in joint zone; clip to body like the real part
        for n in (w[1], w[11]):
            assert (moved ^ n).volume() < 1e-3

def test_wedge_captured_radially():
    w = s.wedges()
    a = np.radians(15)                       # wedge 0's mid-angle
    out = w[0].translate((np.cos(a), np.sin(a), 0))  # 1 mm straight out
    assert (out ^ w[1]).volume() > 1 or (out ^ w[11]).volume() > 1
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_soyombo.py -v`
Expected: new tests FAIL, `AttributeError: module 'buryad.soyombo' has no attribute 'wedge_section'`

- [ ] **Step 3: Implement** `wedge_section`, `screw`, `wedges` in `soyombo.py`

`Manifold.extrude(sec, HEIGHT, n_divisions=int(HEIGHT * 2), twist_degrees=HEIGHT * TWIST_RATE)`. `CrossSection.circle`/polygons with ≥ 128 segments per full circle. If `test_wedge_slides_along_spiral` fails at the 1e-3 level from faceting, raise `n_divisions`, don't loosen the tolerance.

- [ ] **Step 4: Run tests**

Run: `uv run pytest tests/test_soyombo.py -v`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add src/buryad/soyombo.py tests/test_soyombo.py
git commit -m "Soyombo fidget: 12 jointed spiral wedges"
```

---

### Task 3: 3MF output, CLI, Make target

**Files:**
- Modify: `src/buryad/soyombo.py`, `src/buryad/cli.py` (docstring + subparser), `Makefile`, `README.md`
- Test: `tests/test_soyombo.py`

**Interfaces:**
- Consumes: `wedges()`; `BED_X, BED_Y` from `buryad.plate`
- Produces:
  - `write_3mf(parts: list[Manifold], path: str | Path, name: str = "soyombo") -> None` — one 3MF `<object>` holding one mesh of all parts concatenated (disjoint shells, like the egg), translated so z-min = 0 and XY-centred at (BED_X/2, BED_Y/2); one `<build><item>`; files `[Content_Types].xml`, `_rels/.rels`, `3D/3dmodel.model`, unit millimeter; creates parent dir
  - CLI `buryad soyombo [--out PATH]` default `build/soyombo.3mf`, prints size and path
  - Make target `soyombo: $(BUILD)/soyombo.3mf`

- [ ] **Step 1: Write the failing tests**

```python
import re, zipfile
from buryad.cli import main
from buryad.plate import BED_X, BED_Y

def test_3mf_one_object_on_bed(tmp_path):
    out = tmp_path / "nested" / "soyombo.3mf"
    main(["soyombo", "--out", str(out)])
    with zipfile.ZipFile(out) as z:
        xml = z.read("3D/3dmodel.model").decode()
    assert xml.count("<object ") == 1 and xml.count("<item ") == 1
    v = np.array(re.findall(r'<vertex x="([^"]+)" y="([^"]+)" z="([^"]+)"', xml), float)
    assert abs(v[:, 2].min()) < 1e-6
    assert np.allclose((v[:, :2].min(0) + v[:, :2].max(0)) / 2, (BED_X / 2, BED_Y / 2), atol=0.1)
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_soyombo.py::test_3mf_one_object_on_bed -v`
Expected: FAIL, argparse `invalid choice: 'soyombo'`

- [ ] **Step 3: Implement** `write_3mf`, `cmd_soyombo` in `cli.py` (lazy import like `cmd_plate`), Make target, README line under the commands block (`make soyombo  # build/soyombo.3mf: Soyombo twist fidget`) and `soyombo.py` in the layout list.

Mesh from `m.to_mesh()`: `vert_properties[:, :3]`, `tri_verts`; offset indices per part when concatenating. Write XML with `%.4f` coordinates.

- [ ] **Step 4: Run all tests and build**

Run: `uv run pytest -q && make soyombo`
Expected: all PASS; `build/soyombo.3mf` written; printed size ≈ 48 × 48 × 56 mm

- [ ] **Step 5: Commit**

```bash
git add src/buryad/soyombo.py src/buryad/cli.py Makefile README.md tests/test_soyombo.py
git commit -m "Soyombo fidget: P2S 3MF via buryad soyombo"
```
