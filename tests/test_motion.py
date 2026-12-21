"""Unit tests for the shared mechanism motion runner and verification helpers."""
from __future__ import annotations

import gc

import manifold3d as m3d
import pytest

from ulzy3d.joints.base import Mechanism
from ulzy3d.joints.motion import (
    Motion,
    RestGap,
    check_motions,
    check_part_names,
    run_motion,
)
from ulzy3d.limits import DEFAULT_LIMITS


def _cube(x: float = 0.0, y: float = 0.0, z: float = 0.0, size: float = 1.0) -> m3d.Manifold:
    return m3d.Manifold.cube((size, size, size)).translate((x, y, z))


class _DummyMech(Mechanism):
    def __init__(self, expected: tuple[str, ...], motions_list: list[Motion] | None = None):
        self._expected = expected
        self._motions = motions_list or []

    def part_names(self) -> tuple[str, ...]:
        return self._expected

    def rest_gaps(self, limits=DEFAULT_LIMITS) -> list[RestGap]:
        return []

    def collision_pairs(self) -> list[tuple[str, str]]:
        return [(self._expected[0], self._expected[1])] if len(self._expected) >= 2 else []

    def motions(self, *args, **kwargs) -> list[Motion]:
        return self._motions

    def check_invariants(self, limits=DEFAULT_LIMITS) -> list[str]:
        return []


def test_part_names_rejects_missing_and_extra_before_motions():
    calls = 0

    def pose(parts, q, slack):
        nonlocal calls
        calls += 1
        return parts

    motion = Motion(name="m", samples=(0.0,), pose=pose, kind="clear")
    mech = _DummyMech(("a", "b"), [motion])

    # Missing part
    errs_missing = mech.check_mechanics({"a": _cube(0)})
    assert errs_missing
    assert any("missing" in e.lower() and "b" in e for e in errs_missing)
    assert calls == 0

    # Extra part
    errs_extra = mech.check_mechanics({"a": _cube(0), "b": _cube(5), "c": _cube(10)})
    assert errs_extra
    assert any("extra" in e.lower() and "c" in e for e in errs_extra)
    assert calls == 0

    # Helper directly
    assert check_part_names(("a", "b"), {"a": _cube(0), "b": _cube(5)}) == []


def test_duplicate_motion_names_raise_value_error():
    parts = {"a": _cube(0), "b": _cube(5)}
    m1 = Motion(name="dup", samples=(0.0,), pose=lambda p, q, s: p, kind="clear")
    m2 = Motion(name="dup", samples=(1.0,), pose=lambda p, q, s: p, kind="clear")
    with pytest.raises(ValueError, match="dup"):
        check_motions([m1, m2], parts, [("a", "b")])


def test_blocked_with_slack_and_no_pairs_raises_value_error():
    parts = {"a": _cube(0), "b": _cube(5)}
    motion = Motion(
        name="pull",
        samples=(0.0, 1.0),
        pose=lambda p, q, s: p,
        kind="blocked",
        pairs=None,
        slack=(0.0, 0.5),
    )
    with pytest.raises(ValueError, match="pairs"):
        run_motion(motion, parts, [("a", "b")])


def test_group_union_cache_safe_against_id_recycling():
    """50 poses of a two-part moving group with a jam only at pose 49 must fail."""
    parts = {
        "fixed": _cube(10.0, 0.0, 0.0, 1.0),
        "m1": _cube(0.0, 0.0, 0.0, 1.0),
        "m2": _cube(2.0, 0.0, 0.0, 1.0),
    }

    def pose(p, q, slack):
        gc.collect()
        # Only at pose 49 does m2 move to overlap `fixed` at x=10.
        if q == 49:
            return {"fixed": p["fixed"], "m1": p["m1"].translate((0.0, 0.0, 0.0)), "m2": _cube(10.0, 0.0, 0.0, 1.0)}
        # Every other pose creates fresh two-part Manifold objects clear of `fixed`.
        return {
            "fixed": p["fixed"],
            "m1": _cube(0.0, 0.0, 0.0, 1.0),
            "m2": _cube(2.0, 0.0, 0.0, 1.0),
        }

    motion = Motion(
        name="sweep50",
        samples=list(range(50)),
        pose=pose,
        kind="clear",
        pairs=[("fixed", ("m1", "m2"))],
        hit_vol=1e-3,
    )
    res = run_motion(motion, parts, [])
    assert not res.ok
    assert res.fail_q == 49
    assert res.overlap_vol is not None and res.overlap_vol > 1e-3


def test_group_cache_get_does_not_serve_stale_union_after_id_recycling(monkeypatch):
    """_GroupCache must distinguish freed/new objects even if id() returns the same value."""
    import builtins
    from ulzy3d.joints.motion import _GroupCache

    monkeypatch.setattr(builtins, "id", lambda _obj: 42)

    cache = _GroupCache()
    m1 = _cube(0.0, 0.0, 0.0, 1.0)
    m2 = _cube(2.0, 0.0, 0.0, 1.0)
    u1 = cache.get((m1, m2))
    assert cache.get((m1, m2)) is u1  # same object identity still hits cache

    del m1, m2
    gc.collect()

    m1_new = _cube(10.0, 0.0, 0.0, 1.0)
    m2_new = _cube(12.0, 0.0, 0.0, 1.0)
    u2 = cache.get((m1_new, m2_new))
    x0, _, _, x1, _, _ = u2.bounding_box()
    assert x0 == pytest.approx(10.0, abs=1e-6)
    assert x1 == pytest.approx(13.0, abs=1e-6)


def test_blocked_max_travel_rounding_tolerance():
    """1.2000000000000002 must pass max_travel=1.2 (matches legacy max_play + 1e-6)."""
    parts = {"a": _cube(0.0), "b": _cube(2.0)}
    motion = Motion(
        name="slide",
        samples=(0.0, 1.2 + 2e-16),
        pose=lambda p, q, s: {"a": p["a"].translate((q, 0.0, 0.0)), "b": p["b"]},
        kind="blocked",
        pairs=[("a", "b")],
        max_travel=1.2,
    )
    res = run_motion(motion, parts, [("a", "b")])
    assert res.ok
    assert res.stop_q == pytest.approx(1.2)


def test_empty_describe_falls_back_unless_reported_in_extra():
    """A failing motion whose describe() returns [] must not vanish unless reported_in_extra=True."""
    from ulzy3d.joints.base import Mechanism

    class _Silent(Mechanism):
        def part_names(self):
            return ("a", "b")

        def collision_pairs(self):
            return [("a", "b")]

        def check_invariants(self, limits=None):
            return []

        def motions(self, *args, **kwargs):
            return [
                Motion(
                    name="jam",
                    samples=(0.0,),
                    pose=lambda p, q, s: p,
                    kind="clear",
                    reported_in_extra=False,
                )
            ]

        def describe(self, motion, result):
            return []

    errs = _Silent().check_mechanics({"a": _cube(0.0), "b": _cube(0.0)})
    assert errs == ["jam collides at 0.0"]


def test_blocked_negative_q_checks_abs_max_travel():
    # `a` sits at [0, 1], `b` sits at [-5, -4]. Moving `a` along negative x hits `b` at q = -4.
    parts = {"a": _cube(0.0), "b": _cube(-5.0)}

    def pose(p, q, slack):
        return {"a": p["a"].translate((q, 0.0, 0.0)), "b": p["b"]}

    samples = [-1.0, -2.0, -3.0, -4.5, -6.0]

    # Within max_travel (abs(-4.5) <= 5.0)
    m_ok = Motion(name="neg_ok", samples=samples, pose=pose, kind="blocked", max_travel=5.0)
    r_ok = run_motion(m_ok, parts, [("a", "b")])
    assert r_ok.ok
    assert r_ok.stop_q == -4.5

    # Beyond max_travel (abs(-4.5) > 3.0)
    m_bad = Motion(name="neg_bad", samples=samples, pose=pose, kind="blocked", max_travel=3.0)
    r_bad = run_motion(m_bad, parts, [("a", "b")])
    assert not r_bad.ok
    assert r_bad.stop_q == -4.5


def test_blocked_continues_sweeping_past_max_travel_and_records_stop_q():
    # `a` at [0, 1], `b` at [10, 11]. Collides at q = 10, max_travel = 3.
    parts = {"a": _cube(0.0), "b": _cube(10.0)}

    def pose(p, q, slack):
        return {"a": p["a"].translate((q, 0.0, 0.0)), "b": p["b"]}

    m_far = Motion(
        name="far",
        samples=[1.0, 2.0, 3.0, 5.0, 10.0, 12.0],
        pose=pose,
        kind="blocked",
        max_travel=3.0,
    )
    r_far = run_motion(m_far, parts, [("a", "b")])
    assert not r_far.ok
    assert r_far.stop_q == 10.0

    # Never collides in samples -> stop_q is None
    m_never = Motion(
        name="never",
        samples=[1.0, 2.0, 3.0, 5.0],
        pose=pose,
        kind="blocked",
        max_travel=3.0,
    )
    r_never = run_motion(m_never, parts, [("a", "b")])
    assert not r_never.ok
    assert r_never.stop_q is None


def test_clear_search_min_caches_slack_parts():
    # Moving `a` from x=0 to x=0 with 5 poses; obstacle `b` at [0, 1].
    # Slack shifts `a` in +y; s >= 1.0 clears `b` (0 overlap when touching at y=1).
    parts = {"a": _cube(0.0), "b": _cube(0.0)}
    build_calls: list[float] = []

    def slack_parts(s: float) -> dict[str, m3d.Manifold]:
        build_calls.append(s)
        return {"a": _cube(0.0, s, 0.0)}

    def pose(p, q, slack):
        return p

    slacks = (0.0, 0.5, 1.0, 1.5, 2.0)
    samples = [0.0, 1.0, 2.0, 3.0, 4.0]
    motion = Motion(
        name="insert",
        samples=samples,
        pose=pose,
        kind="clear",
        slack=slacks,
        slack_parts=slack_parts,
        search="min",
    )
    res = run_motion(motion, parts, [("a", "b")])
    assert res.ok
    assert res.peak_slack == 1.0
    assert res.profile == tuple((q, 1.0) for q in samples)
    # Each unique slack evaluated is built at most once (not len(q) * len(s) = 25).
    assert len(build_calls) == len(set(build_calls))
    assert len(build_calls) < len(samples) * len(slacks)


def test_search_min_enforces_require_peak_slack_and_require_slack_at_end():
    parts = {"a": _cube(0.0), "b": _cube(5.0)}

    # Always clear at slack=0.0 -> fails require_peak_slack=True
    m_no_peak = Motion(
        name="no_peak",
        samples=[0.0, 1.0],
        pose=lambda p, q, s: p,
        kind="clear",
        slack=(0.0, 1.0),
        search="min",
        require_peak_slack=True,
    )
    r_no_peak = run_motion(m_no_peak, parts, [("a", "b")])
    assert not r_no_peak.ok
    assert r_no_peak.peak_slack == 0.0

    # At q=1.0, slack=1.0 is required, failing require_slack_at_end=0.0
    def pose_end_clash(p, q, s):
        if q == 1.0 and s == 0.0:
            return {"a": _cube(0.0), "b": _cube(0.0)}
        return p

    m_end = Motion(
        name="bad_end",
        samples=[0.0, 1.0],
        pose=pose_end_clash,
        kind="clear",
        slack=(0.0, 1.0),
        search="min",
        require_slack_at_end=0.0,
    )
    r_end = run_motion(m_end, parts, [("a", "b")])
    assert not r_end.ok
    assert r_end.fail_q == 1.0
    assert r_end.peak_slack == 1.0
