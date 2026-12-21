"""Motion definitions, rest-gap checks, and shared collision-sweep runner.

Uses only manifold3d's boolean, volume, decompose, and min_gap operations.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from manifold3d import Manifold, OpType

Parts = Mapping[str, Manifold]
Slack = Any
SlackBuilder = Callable[[Slack], dict[str, Manifold]]
PoseFn = Callable[[Parts, float, Slack], dict[str, Manifold]]
PartRef = str | tuple[str, ...]
CollisionPair = tuple[PartRef, PartRef]
MotionKind = Literal["clear", "blocked"]


@dataclass(frozen=True)
class RestGap:
    """Minimum surface separation required between two named parts at rest."""
    a: str
    b: str
    required: float
    tol: float = 1e-3
    look: float = 1.0


@dataclass(frozen=True)
class Motion:
    """A named analytic motion sweep with optional slack coordinates."""
    name: str
    samples: Sequence[float]
    pose: PoseFn
    kind: MotionKind = "clear"
    pairs: Sequence[CollisionPair] | None = None
    hit_vol: float = 1e-3
    max_travel: float | None = None
    slack: Sequence[Slack] = ()
    slack_parts: SlackBuilder | None = None
    require_slack_at_end: float | None = None
    require_peak_slack: bool = False
    search: Literal["any", "min"] = "any"
    reported_in_extra: bool = False


@dataclass(frozen=True)
class MotionResult:
    """Outcome of running one Motion sweep."""
    name: str
    kind: MotionKind
    ok: bool
    stop_q: float | None = None
    fail_q: float | None = None
    overlap_vol: float | None = None
    profile: tuple[tuple[float, float | None], ...] = ()
    peak_slack: float | None = None


class _GroupCache:
    """Single-slot union cache holding strong references to its source Manifolds.

    Avoids keying by id(), which Python can recycle across poses and serve stale unions.
    """

    def __init__(self) -> None:
        self._prev_members: tuple[Manifold, ...] | None = None
        self._union: Manifold | None = None

    def get(self, members: tuple[Manifold, ...]) -> Manifold:
        if len(members) == 1:
            return members[0]
        if (
            self._prev_members is not None
            and self._union is not None
            and len(self._prev_members) == len(members)
            and all(a is b for a, b in zip(self._prev_members, members))
        ):
            return self._union
        union = Manifold.batch_boolean(list(members), OpType.Add)
        self._prev_members = members
        self._union = union
        return union


def _to_names(ref: PartRef) -> tuple[str, ...]:
    return (ref,) if isinstance(ref, str) else ref


def _max_overlap(
    posed: Parts,
    pairs: Sequence[CollisionPair],
    caches: list[tuple[_GroupCache, _GroupCache]],
    stop_above: float | None = None,
) -> float:
    """Return max intersection volume across `pairs` (early-exits if > `stop_above`)."""
    worst = 0.0
    for (ref_a, ref_b), (cache_a, cache_b) in zip(pairs, caches):
        sol_a = cache_a.get(tuple(posed[name] for name in _to_names(ref_a)))
        sol_b = cache_b.get(tuple(posed[name] for name in _to_names(ref_b)))
        vol = (sol_a ^ sol_b).volume()
        if vol > worst:
            worst = vol
            if stop_above is not None and worst > stop_above:
                return worst
    return worst


def check_part_names(expected: Sequence[str], parts: Parts) -> list[str]:
    """Verify `parts` has exactly the expected keys (no missing, no extra)."""
    expected_set = set(expected)
    actual_set = set(parts)
    errs = []
    missing = sorted(expected_set - actual_set)
    extra = sorted(actual_set - expected_set)
    if missing:
        errs.append(f"missing part(s): {', '.join(missing)}")
    if extra:
        errs.append(f"extra part(s): {', '.join(extra)}")
    return errs


def check_connectivity(parts: Parts) -> list[str]:
    """Verify each named part is a single connected solid."""
    errs = []
    for name, solid in parts.items():
        n = len(solid.decompose())
        if n != 1:
            errs.append(f"{name} broke into {n} pieces")
    return errs


def check_rest_gaps(parts: Parts, gaps: Sequence[RestGap]) -> list[str]:
    """Verify minimum rest clearances declared by `gaps`."""
    errs = []
    for g in gaps:
        measured = parts[g.a].min_gap(parts[g.b], g.look)
        if measured < g.required - g.tol:
            errs.append(
                f"{g.a} to {g.b} gap {measured:.3f} mm < {g.required:.3f} mm"
            )
    return errs


def run_motion(
    motion: Motion,
    parts: Parts,
    default_pairs: Sequence[CollisionPair],
) -> MotionResult:
    """Evaluate a single Motion sweep against `parts` and return its MotionResult."""
    if motion.kind == "blocked" and motion.slack and motion.pairs is None:
        raise ValueError(
            f"motion {motion.name!r}: kind='blocked' with non-empty slack requires explicit pairs"
        )

    pairs = tuple(default_pairs if motion.pairs is None else motion.pairs)
    caches = [(_GroupCache(), _GroupCache()) for _ in pairs]
    slack_cache: dict[Any, Parts] = {}

    def get_built(s: Slack) -> Parts:
        if motion.slack_parts is None:
            return parts
        if s not in slack_cache:
            slack_cache[s] = {**parts, **motion.slack_parts(s)}
        return slack_cache[s]

    if motion.kind == "clear":
        if motion.search == "min":
            if not motion.slack:
                raise ValueError(f"motion {motion.name!r}: search='min' requires non-empty slack")
            if not all(isinstance(s, (int, float)) and not isinstance(s, bool) for s in motion.slack):
                raise TypeError(f"motion {motion.name!r}: search='min' requires numeric slack values")

            candidates = list(motion.slack)
            profile: list[tuple[float, float | None]] = []
            at = 0
            fail_q: float | None = None
            fail_vol: float | None = None

            def eval_overlap(q: float, s: float) -> float:
                posed = motion.pose(get_built(s), q, s)
                return _max_overlap(posed, pairs, caches, stop_above=motion.hit_vol)

            for q in motion.samples:
                if eval_overlap(q, candidates[at]) <= motion.hit_vol:
                    while at > 0 and eval_overlap(q, candidates[at - 1]) <= motion.hit_vol:
                        at -= 1
                    need: int | None = at
                else:
                    others = [*range(at + 1, len(candidates)), *range(at)]
                    need = None
                    for i in others:
                        if eval_overlap(q, candidates[i]) <= motion.hit_vol:
                            need = i
                            break
                    if need is not None:
                        at = need
                if need is None:
                    profile.append((q, None))
                    if fail_q is None:
                        fail_q = q
                        fail_vol = eval_overlap(q, candidates[at])
                else:
                    profile.append((q, float(candidates[need])))

            needed = [s for _, s in profile if s is not None]
            peak_slack = max(needed) if needed else None
            ok = fail_q is None

            if ok and motion.require_peak_slack:
                if peak_slack is None or peak_slack <= 0.0:
                    ok = False

            if ok and motion.require_slack_at_end is not None and profile:
                end_q, end_s = profile[-1]
                if end_s is None or abs(end_s - motion.require_slack_at_end) > 1e-9:
                    ok = False
                    fail_q = end_q

            return MotionResult(
                name=motion.name,
                kind=motion.kind,
                ok=ok,
                fail_q=fail_q,
                overlap_vol=fail_vol,
                profile=tuple(profile),
                peak_slack=peak_slack,
            )

        # search == "any"
        slacks = tuple(motion.slack) if motion.slack else (None,)
        for q in motion.samples:
            found_clear = False
            best_vol = float("inf")
            for s in slacks:
                posed = motion.pose(get_built(s), q, s)
                vol = _max_overlap(posed, pairs, caches, stop_above=motion.hit_vol)
                if vol <= motion.hit_vol:
                    found_clear = True
                    break
                if vol < best_vol:
                    best_vol = vol
            if not found_clear:
                return MotionResult(
                    name=motion.name,
                    kind=motion.kind,
                    ok=False,
                    fail_q=q,
                    overlap_vol=best_vol,
                )
        return MotionResult(name=motion.name, kind=motion.kind, ok=True)

    # kind == "blocked": exists q (with abs(q) <= max_travel) forall s, some pair collides
    slacks = tuple(motion.slack) if motion.slack else (None,)
    stop_q: float | None = None
    stop_vol: float | None = None
    for q in motion.samples:
        all_collided = True
        min_hit = float("inf")
        for s in slacks:
            posed = motion.pose(get_built(s), q, s)
            vol = _max_overlap(posed, pairs, caches, stop_above=motion.hit_vol)
            if vol <= motion.hit_vol:
                all_collided = False
                break
            if vol < min_hit:
                min_hit = vol
        if all_collided:
            stop_q = q
            stop_vol = min_hit
            break

    if stop_q is None:
        return MotionResult(name=motion.name, kind=motion.kind, ok=False, stop_q=None)

    ok = motion.max_travel is None or abs(stop_q) <= motion.max_travel + 1e-6
    return MotionResult(
        name=motion.name,
        kind=motion.kind,
        ok=ok,
        stop_q=stop_q,
        overlap_vol=stop_vol,
    )


def check_motions(
    motions: Sequence[Motion],
    parts: Parts,
    default_pairs: Sequence[CollisionPair],
) -> dict[str, MotionResult]:
    """Run all `motions` and return a dict keyed by unique motion name."""
    results: dict[str, MotionResult] = {}
    for motion in motions:
        if motion.name in results:
            raise ValueError(f"duplicate motion name: {motion.name!r}")
        results[motion.name] = run_motion(motion, parts, default_pairs)
    return results
