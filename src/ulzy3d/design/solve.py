"""A Design: named variables, one objective, tiered constraints; solve one searched variable.

A free variable is solved for its objective: "most" is the highest value on its step grid that
meets every constraint, "least" the lowest. So maximize walks down from the top of its range
(hi, hi - step, ...) to the first value that passes, minimize up from the bottom; feasibility
need not be monotone, and a hole further along (below the most, above the least) does not
matter. That value is also reported as `<name>_max` / `<name>_min`. What binds is what fails
just past the edge, which is closed in on between that value and the failing one a step on: a
whole step on, rules that gave way later fail too. A pinned variable builds at its value, which must hold; its headroom is
bisected outward from the pin only (up for maximize, down for minimize), so a hole on the other
side is not looked at."""
from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ulzy3d.design.core import SECTIONS, TIERS, Constraint, Env, Tier, Var


REFINE = 6      # halvings of the last step, to see which rule gives way first


class Infeasible(Exception):
    """No value of the searched variable meets every constraint."""


def maximize(v: Var) -> tuple[str, Var]:
    return ("maximize", v)


def minimize(v: Var) -> tuple[str, Var]:
    return ("minimize", v)


@dataclass(frozen=True)
class Design:
    name: str
    vars: dict[str, Var]
    objective: tuple[str, Var]
    build: Callable[[Design, Env], Any]
    constraints: list[Constraint] = field(default_factory=list)
    lock_file: Path | None = None
    variant: str = "base"

    def __post_init__(self) -> None:
        for key, v in self.vars.items():
            v.name = key
        searched = [k for k, v in self.vars.items() if v.searched]
        if len(searched) > 1:
            raise ValueError(f"{self.name}: more than one searched variable: {searched}")
        known: set[int] = set()
        for key, v in self.vars.items():
            for u in v.expr.vars() if v.expr is not None else ():
                if id(u) not in known:
                    raise ValueError(f"{self.name}: {key} is derived from {u.name}, "
                                     "which is not listed before it")
            known.add(id(v))
        for c in self.constraints:
            for v in set().union(*(e.vars() for e in c.exprs)):
                if id(v) not in known:
                    raise ValueError(f"{self.name}: {c.name!r} uses {v.name or v!r}, "
                                     "which is not in vars")

    # -- checking ---------------------------------------------------------------------

    def _searched(self) -> Var | None:
        return next((v for v in self.vars.values() if v.searched), None)

    def _pinned(self) -> bool:
        v = self._searched()
        return v is not None and v.value is not None

    def _env(self, **override: float) -> dict[str, float]:
        """Every value known, `override` in place of a variable's own; the derived ones
        computed from those."""
        env: dict[str, float] = {}
        for k, v in self.vars.items():
            if k in override:
                env[k] = override[k]
            elif v.value is not None:
                env[k] = v.value
            elif v.expr is not None and all(u.name in env for u in v.expr.vars()):
                env[k] = v.expr.eval(env)
        return env

    def _errors(self, env: Env, upto: Tier, built: list | None = None) -> list[tuple[str, str]]:
        """(constraint name, error) up to a tier. `built` caches the piece (a 1-list)."""
        cap = TIERS.index(upto)
        out: list[tuple[str, str]] = []
        cache = built if built is not None else []
        for c in self.constraints:
            if TIERS.index(c.tier) > cap:
                continue
            piece = None
            if c.tier != "algebra":
                if not cache:
                    cache.append(self.build(self, env))
                piece = cache[0]
            out += [(c.name, e) for e in c.check(env, piece)]
        return out

    def feasible(self, env: Env, upto: Tier = "section") -> list[str]:
        return [f"{n}: {e}" for n, e in self._errors(env, upto)]

    # -- solving ----------------------------------------------------------------------

    def solve(self, upto: Tier = "section") -> Solution:
        v = self._searched()
        if v is None:
            env = self._env()
            errs = self.feasible(env, upto)
            if errs:
                raise Infeasible(f"{self.name}: " + "; ".join(errs))
            return self._solution(env, {}, [], upto)

        sense = self.objective[0]
        step = v.step or (v.hi - v.lo) / 1000
        sign = 1 if sense == "maximize" else -1
        suffix = "max" if sign == 1 else "min"

        def fails(x: float) -> list[tuple[str, str]]:
            return self._errors(self._env(**{v.name: x}), upto)

        def binds(good: float, bad: float, errs: list[tuple[str, str]]) -> list[str]:
            """What fails just past the edge between `good`, which passes, and `bad`, which
            fails with `errs`, to 1/2**REFINE of the way."""
            for _ in range(REFINE):
                mid = (good + bad) / 2
                seen = fails(mid)
                if seen:
                    bad, errs = mid, seen
                else:
                    good = mid
            return list(dict.fromkeys(name for name, _ in errs))

        if v.value is None:
            # free: the most (maximize) is the highest grid value that passes, so walk down from
            # hi to the first that does; the least (minimize) mirrors it, up from lo. No
            # bisection: feasibility need not be monotone, and a hole past the first pass is
            # not the solution's business.
            start = v.hi if sign == 1 else v.lo
            n = max(0, math.ceil((v.hi - v.lo) / step - 1e-9))

            def at(k: int) -> float:
                return min(max(start - sign * k * step, v.lo), v.hi)
            above: list[tuple[str, str]] = []      # errors one step past the edge, if any
            for k in range(n + 1):
                seen = fails(at(k))
                if not seen:
                    edge = at(k)
                    binding = binds(edge, at(k - 1), above) if above else []
                    return self._solution(self._env(**{v.name: edge}),
                                          {f"{v.name}_{suffix}": edge}, binding, upto)
                above = seen
            raise Infeasible(f"{self.name}: no {v.name} in {v.lo:g}-{v.hi:g} (step {step:g}) "
                             "passes; at " + f"{at(n):g}: " + "; ".join(
                                 f"{name}: {e}" for name, e in above))

        # pinned: it must hold as it stands; headroom is bisected from the pin outward, on a
        # grid anchored at the pin, so a hole below it is none of the ball's business
        errs = self.feasible(self._env(), upto)
        if errs:
            raise Infeasible(f"{self.name}: {v.name} = {v.value:g} fails: " + "; ".join(errs))
        start = v.value
        span = (v.hi - v.value) if sign == 1 else (v.value - v.lo)
        n = max(0, math.ceil(span / step - 1e-9))

        def out(k: int) -> float:
            return min(max(start + sign * k * step, v.lo), v.hi)

        good, bad = 0, n + 1            # at(good) passes; at(bad) is past the edge or fails
        while bad - good > 1:
            mid = (good + bad) // 2
            if not fails(out(mid)):
                good = mid
            else:
                bad = mid
        edge = out(good)
        binding: list[str] = []
        if good < n:
            past = out(good + 1)
            binding = binds(edge, past, fails(past))
        return self._solution(self._env(), {f"{v.name}_{suffix}": edge}, binding, upto)

    def _solution(self, env: dict[str, float], headroom: dict[str, float],
                  binding: list[str], upto: Tier) -> Solution:
        cache: list = []
        self._errors(env, upto, cache)
        piece = cache[0] if cache else None
        slack = {c.name: c.slack(env, piece) for c in self.constraints
                 if c.slack is not None and TIERS.index(c.tier) <= TIERS.index(upto)
                 and (c.tier == "algebra" or piece is not None)}
        return Solution(self, env, headroom, binding, slack)

    # -- lock -------------------------------------------------------------------------

    def _solved_for(self, env: Env) -> dict[str, dict]:
        """All a solution rests on that can be written down: the other variables, what was
        searched and how, and the rules. Not the code: a rule's function or the engine may
        change unseen here, which only solving again tells."""
        v = self._searched()
        search = {} if v is None else {"goal": f"{self.objective[0]} {v.name}", "from": v.lo,
                                       "to": v.hi, "step": v.step}
        return {"values": {k: env[k] for k in self.vars if v is None or k != v.name},
                "search": search,
                "rules": {c.name: f"{c.tier} {c.says}".strip() for c in self.constraints}}

    def lock(self) -> Solution:
        path = self.lock_file
        hint = f"run `make solve FIG={self.name}`"
        if path is None:
            raise FileNotFoundError(f"{self.name}: no lock_file; {hint}")
        if not Path(path).exists():
            raise FileNotFoundError(f"{path}: missing; {hint}")
        table = json.loads(Path(path).read_text()).get(self.variant)
        if table is None:
            raise KeyError(f"{path}: no table {self.variant!r}; {hint}")
        env = self._env()
        v = self._searched()
        if v is not None and v.name not in env:
            if v.name not in table:
                raise ValueError(f"{path}: stale lock: it solves no {v.name}; {hint}")
            env = self._env(**{v.name: table[v.name]})
        elif v is not None and table.get(v.name) != env[v.name]:
            raise ValueError(f"{path}: stale lock: {v.name} is {env[v.name]:g} in the design "
                             f"but {table.get(v.name)} in the lock; {hint}")
        changed = _differences(table.get("solved_for", {}), self._solved_for(env))
        if changed:
            raise ValueError(f"{path}: stale lock, solved for another design: "
                             + "; ".join(changed) + f"; {hint}")
        headroom = {k: x for k, x in table.items() if k.endswith(("_max", "_min"))}
        return Solution(self, env, headroom, list(table.get("binding", [])), {})


@dataclass(frozen=True)
class Solution:
    design: Design
    env: dict[str, float]
    headroom: dict[str, float]
    binding: list[str]
    slack: dict[str, float]

    def piece(self) -> Any:
        return self.design.build(self.design, self.env)

    def explain(self) -> str:
        lines = [f"{self.design.name} ({self.design.variant})"]
        for title, sources, bases in SECTIONS:
            found = [self._var_line(k, v) for k, v in self.design.vars.items()
                     if v.source in sources]
            found += [self._rule_line(c) for c in self.design.constraints if c.basis in bases]
            if found:
                lines += ["", title, *found]
        return "\n".join(lines)

    def _var_line(self, k: str, v: Var) -> str:
        kind = "pinned" if v.searched and v.value is not None else v.source
        room = "".join(f"  {h}={x:g}" for h, x in self.headroom.items()
                       if h.rsplit("_", 1)[0] == k)
        unit = f" {v.unit}" if v.unit else ""
        over = f" of {v.of:g}{unit}" if v.of is not None else ""
        return (f"  {k} = {self.env[k]:g}{unit}  [{kind}{over}]{room}"
                + (f"  {v.why}" if v.why else ""))

    def _rule_line(self, c: Constraint) -> str:
        s = self.slack.get(c.name)
        edge = next(iter(self.headroom), "the edge")
        bind = (f"  (binds past {edge})" if self.design._pinned() else "  (binding)"
                ) if c.name in self.binding else ""
        tier = f"{c.tier}, a print failed" if c.basis == "evidence" else c.tier
        return (f"  {c.name} [{tier}]" + (f"  slack {s:.3g}" if s is not None else "")
                + bind + (f"  {c.why}" if c.why else ""))

    def as_lock(self) -> dict:
        out: dict[str, Any] = {}
        v = self.design._searched()
        if v is not None:
            out[v.name] = self.env[v.name]
        out.update(self.headroom)
        out["binding"] = list(self.binding)
        out["solved_for"] = self.design._solved_for(self.env)
        return out

    def write_lock(self) -> None:
        path = self.design.lock_file
        if path is None:
            raise ValueError(f"{self.design.name}: no lock_file")
        path = Path(path)
        data = json.loads(path.read_text()) if path.exists() else {}
        data[self.design.variant] = self.as_lock()
        path.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")


def _differences(locked: dict[str, dict], now: dict[str, dict]) -> list[str]:
    """What is not the same in two `Design._solved_for`, each "name was -> is"."""
    out = []
    for part, new in now.items():
        old = locked.get(part, {})
        out += [f"{k} {old.get(k, 'absent')} -> {new.get(k, 'absent')}"
                for k in dict.fromkeys([*old, *new])
                if k not in old or k not in new or old[k] != new[k]]
    return out


def scan(design: Design, values: Iterable[float], upto: Tier = "section"
         ) -> list[tuple[float, list[str]]]:
    v = design._searched()
    if v is None:
        raise ValueError(f"{design.name}: nothing is searched")
    return [(x, design.feasible(design._env(**{v.name: x}), upto)) for x in values]
