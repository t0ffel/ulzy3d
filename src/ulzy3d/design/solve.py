"""A Design: named variables, one objective, tiered constraints; solve one searched variable.

A free variable is bisected from its low end (maximize) or high end (minimize), which assumes
feasibility is monotone along it. A pinned variable builds at its value, which must hold; its
headroom is bisected outward from the pin only (up for maximize, down for minimize), so a hole
on the other side is not looked at."""
from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ulzy3d.design.core import TIERS, Constraint, Env, Tier, Var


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
        known = {id(v) for v in self.vars.values()}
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
        env = {k: v.value for k, v in self.vars.items() if v.value is not None}
        env.update(override)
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
        if v.value is not None:
            # pinned: it must hold as it stands; headroom is searched from the pin outward,
            # on a grid anchored at the pin, so a hole below it is none of the ball's business
            errs = self.feasible(self._env(), upto)
            if errs:
                raise Infeasible(f"{self.name}: {v.name} = {v.value:g} fails: " + "; ".join(errs))
            start = v.value
            span = (v.hi - v.value) if sign == 1 else (v.value - v.lo)
        else:
            start = v.lo if sign == 1 else v.hi
            span = v.hi - v.lo
        n = max(0, math.ceil(span / step - 1e-9))

        def at(k: int) -> float:
            x = start + sign * k * step
            return min(max(x, v.lo), v.hi)

        def ok(k: int) -> bool:
            return not self._errors(self._env(**{v.name: at(k)}), upto)

        if v.value is None and not ok(0):
            errs = self.feasible(self._env(**{v.name: at(0)}), upto)
            raise Infeasible(f"{self.name}: {v.name} = {at(0):g} (the {'low' if sign == 1 else 'high'}"
                             f" end) fails: " + "; ".join(errs))
        good, bad = 0, n + 1            # at(good) passes; at(bad) is past the edge or fails
        while bad - good > 1:
            mid = (good + bad) // 2
            if ok(mid):
                good = mid
            else:
                bad = mid
        edge = at(good)
        binding: list[str] = []
        if good < n:
            seen = self._errors(self._env(**{v.name: at(good + 1)}), upto)
            binding = list(dict.fromkeys(name for name, _ in seen))
        suffix = "max" if sign == 1 else "min"
        headroom = {f"{v.name}_{suffix}": edge}
        value = v.value if v.value is not None else edge
        return self._solution(self._env(**{v.name: value}), headroom, binding, upto)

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
            env[v.name] = table[v.name]
        elif v is not None and table.get(v.name) != env[v.name]:
            raise ValueError(f"{path}: stale lock: {v.name} is {env[v.name]:g} in the design "
                             f"but {table.get(v.name)} in the lock; {hint}")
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
        for k, v in self.design.vars.items():
            kind = "searched" if v.searched and v.value is None else (
                "pinned" if v.searched else "fixed")
            room = "".join(f"  {h}={x:g}" for h, x in self.headroom.items()
                           if h.rsplit("_", 1)[0] == k)
            lines.append(f"  {k} = {self.env[k]:g}{(' ' + v.unit) if v.unit else ''}"
                         f"  [{kind}]{room}" + (f"  {v.why}" if v.why else ""))
        for c in self.design.constraints:
            s = self.slack.get(c.name)
            edge = next(iter(self.headroom), "the edge")
            bind = (f"  (binds past {edge})" if self.design._pinned() else "  (binding)"
                    ) if c.name in self.binding else ""
            lines.append(f"  {c.name} [{c.tier}]" + (f"  slack {s:.3g}" if s is not None else "")
                         + bind + (f"  {c.why}" if c.why else ""))
        return "\n".join(lines)

    def as_lock(self) -> dict:
        out: dict[str, Any] = {}
        v = self.design._searched()
        if v is not None:
            out[v.name] = self.env[v.name]
        out.update(self.headroom)
        out["binding"] = list(self.binding)
        return out

    def write_lock(self) -> None:
        path = self.design.lock_file
        if path is None:
            raise ValueError(f"{self.design.name}: no lock_file")
        path = Path(path)
        data = json.loads(path.read_text()) if path.exists() else {}
        data[self.design.variant] = self.as_lock()
        path.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")


def scan(design: Design, values: Iterable[float], upto: Tier = "section"
         ) -> list[tuple[float, list[str]]]:
    v = design._searched()
    if v is None:
        raise ValueError(f"{design.name}: nothing is searched")
    return [(x, design.feasible(design._env(**{v.name: x}), upto)) for x in values]
