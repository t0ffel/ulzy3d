"""A Design: named variables, one objective, tiered constraints; solve one searched variable.

A free variable is solved for its objective: "most" is the highest value on its step grid that
meets every constraint, "least" the lowest. So maximize walks down from the top of its range
(hi, hi - step, ...) to the first value that passes, minimize up from the bottom; feasibility
need not be monotone, and a hole further along (below the most, above the least) does not
matter. That value is also reported as `<name>_max` / `<name>_min`. What binds is what fails
just past the edge, which is closed in on between that value and the failing one a step on: a
whole step on, rules that gave way later fail too.

A pinned variable builds at its value, which must hold; its headroom is how far it can go from
there (up for maximize, down for minimize) with every step on the way holding, so it ends at the
first hole. A hole narrower than a step is missed, pinned or free.

The answer meets the rules of every tier, the built piece's too: those, slow, are asked only
where the sections' rules hold."""
from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ulzy3d.design.core import SECTIONS, TIERS, Constraint, Env, Tier, Var


REFINE = 6      # halvings of the last step, to see which rule gives way first
ROOM_STEP = 0.01    # of a number's value, the first step out when its room is looked for
ROOM_FINE = 0.001   # of its value, or a tenth of the way gone: how closely the edge is found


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
    drawn: dict[str, Any] = field(default_factory=dict)     # what is no number but shapes it
                                                            # too, for the lock to record (repr)
    limits: Any = None      # the PrintLimits its rules use, a dataclass; all go into the lock

    def __post_init__(self) -> None:
        for key, v in self.vars.items():
            v.name = key
        searched = [k for k, v in self.vars.items() if v.searched]
        if len(searched) > 1:
            raise ValueError(f"{self.name}: more than one searched variable: {searched}")
        sense, goal = self.objective
        if not any(goal is v for v in self.vars.values()):
            raise ValueError(f"{self.name}: the objective's variable is not in vars")
        if searched and not goal.searched:
            raise ValueError(f"{self.name}: to {sense} {goal.name}, which is not searched, says "
                             f"nothing of {searched[0]}, which is")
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

    def solve(self, upto: Tier = "mesh") -> Solution:
        """The objective's best. `upto="section"` is quicker and leaves the built piece's rules
        unasked: for a look, not for a lock."""
        v = self._searched()
        if v is None:
            errs = self.feasible(self._env(), upto)
            if errs:
                raise Infeasible(f"{self.name}: " + "; ".join(errs))
            return self._solution(self._env(), {}, [], upto)

        sense = self.objective[0]
        step = v.step or (v.hi - v.lo) / 1000
        sign = 1 if sense == "maximize" else -1
        edge_name = f"{v.name}_{'max' if sign == 1 else 'min'}"
        steps = max(0, math.ceil((v.hi - v.lo) / step - 1e-9))

        def along(start: float, way: int, k: int) -> float:
            return min(max(start + way * k * step, v.lo), v.hi)

        def fails(x: float) -> list[tuple[str, str]]:
            env, piece = self._env(**{v.name: x}), []
            errs = self._errors(env, min(upto, "section", key=TIERS.index), piece)
            return errs if errs or upto != "mesh" else self._errors(env, upto, piece)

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
            # free: from the best end of its range to the first value that passes
            start = v.hi if sign == 1 else v.lo
            past: tuple[float, list[tuple[str, str]]] | None = None
            for k in range(steps + 1):
                x = along(start, -sign, k)
                errs = fails(x)
                if not errs:
                    return self._solution(self._env(**{v.name: x}), {edge_name: x},
                                          binds(x, *past) if past else [], upto)
                past = x, errs
            x, errs = past
            raise Infeasible(f"{self.name}: no {v.name} in {v.lo:g}-{v.hi:g} (step {step:g}) "
                             f"passes; at {x:g}: " + "; ".join(f"{n}: {e}" for n, e in errs))

        # pinned: it must hold as it stands, then outward, step by step, to the first that fails
        edge, errs = v.value, fails(v.value)
        if errs:
            raise Infeasible(f"{self.name}: {v.name} = {edge:g} fails: "
                             + "; ".join(f"{n}: {e}" for n, e in errs))
        binding: list[str] = []
        for k in range(1, steps + 1):
            x = along(v.value, sign, k)
            if x == edge:
                break
            errs = fails(x)
            if errs:
                binding = binds(edge, x, errs)
                break
            edge = x
        return self._solution(self._env(), {edge_name: edge}, binding, upto)

    def _solution(self, env: dict[str, float], headroom: dict[str, float],
                  binding: list[str], upto: Tier) -> Solution:
        rules = [c for c in self.constraints
                 if c.slack is not None and TIERS.index(c.tier) <= TIERS.index(upto)]
        piece = self.build(self, env) if any(c.tier != "algebra" for c in rules) else None
        return Solution(self, env, headroom, binding, {c.name: c.slack(env, piece) for c in rules},
                        upto)

    # -- lock -------------------------------------------------------------------------

    def _solved_for(self, env: Env) -> dict[str, dict]:
        """All a solution rests on that can be written down: the other variables, what was
        searched and how, the rules and the print limits, those only a rule's code uses too. Not
        the code: a rule's function or the engine may change unseen here, which only solving
        again tells."""
        v = self._searched()
        search = {} if v is None else {"goal": f"{self.objective[0]} {v.name}", "from": v.lo,
                                       "to": v.hi, "step": v.step}
        return {"values": {k: env[k] for k in self.vars if v is None or k != v.name},
                "search": search, "drawn": {k: repr(x) for k, x in self.drawn.items()},
                "rules": {c.name: c.text() for c in self.constraints},
                "limits": asdict(self.limits) if self.limits is not None else {}}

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
class Room:
    """How far a number can go, `lo`..`hi`, and the rules that stop it `below` and `above`.
    None: nothing stopped it, down to 0 or up to twice its value."""
    lo: float | None
    hi: float | None
    below: list[str]
    above: list[str]


@dataclass(frozen=True)
class Solution:
    design: Design
    env: dict[str, float]
    headroom: dict[str, float]
    binding: list[str]
    slack: dict[str, float]
    upto: Tier = "mesh"     # the dearest rules it was held to

    def piece(self) -> Any:
        return self.design.build(self.design, self.env)

    def room(self, upto: Tier = "section") -> dict[str, Room]:
        """How far each number set by hand or by a limit can go alone, the searched one kept as
        solved and the derived ones following. From its value outward, in steps that double, to
        the first that fails, then closed in on: a hole narrower than a step is missed. Only
        the rules up to `upto` are asked: the built piece may stop it sooner."""
        def fails(k: str, x: float) -> list[str]:
            try:
                errs = self.design._errors(self.design._env(**{**solved, k: x}), upto)
            except (ValueError, ArithmeticError):
                return ["cannot be built"]
            return list(dict.fromkeys(name for name, _ in errs))

        def edge(k: str, at: float, way: int) -> tuple[float | None, list[str]]:
            size, good, out = abs(at), 0.0, ROOM_STEP
            while not (errs := fails(k, at + way * out * size)):
                if out >= 1:
                    return None, []
                good, out = out, min(2 * out, 1.0)
            while out - good > max(ROOM_FINE, 0.1 * good):
                mid = (good + out) / 2
                seen = fails(k, at + way * mid * size)
                if seen:
                    out, errs = mid, seen
                else:
                    good = mid
            return at + way * good * size, errs

        v = self.design._searched()
        solved = {} if v is None else {v.name: self.env[v.name]}
        rooms = {}
        for k, u in self.design.vars.items():
            if u.searched or u.expr is not None or not self.env[k]:
                continue
            (lo, below), (hi, above) = (edge(k, self.env[k], way) for way in (-1, 1))
            rooms[k] = Room(lo, hi, below, above)
        return rooms

    def _room_lines(self) -> list[str]:
        lines, loose = [], []
        for k, r in self.room().items():
            if r.lo is None and r.hi is None:
                loose.append(k)
                continue
            unit = f" {self.design.vars[k].unit}" if self.design.vars[k].unit else ""
            lo = "0, as far as these rules see," if r.lo is None else f"{r.lo:.4g} ({', '.join(r.below)})"
            hi = "twice or more, as far as these rules see" if r.hi is None else f"{r.hi:.4g} ({', '.join(r.above)})"
            lines.append(f"  {k} = {self.env[k]:g}{unit}  from {lo} to {hi}")
        return lines + ([f"  not known, only the built piece's rules may stop them: {', '.join(loose)}"] if loose else [])

    def explain(self, room: bool = False) -> str:
        """Every number and rule, with what it rests on. `room`: how far each number can go too,
        which takes many checks of the sections."""
        lines = [f"{self.design.name} ({self.design.variant})"]
        for title, sources, bases in SECTIONS:
            found = [self._var_line(k, v) for k, v in self.design.vars.items()
                     if v.source in sources]
            found += [self._rule_line(c) for c in self.design.constraints if c.basis in bases]
            if found:
                lines += ["", title, *found]
        if room:
            lines += ["", "ROOM: how far each goes alone to the first failure, the rest as they "
                      "are, by the numbers' and sections' rules. The built piece's are NOT asked: "
                      "one may stop a number sooner",
                      *self._room_lines()]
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
        if self.upto != "mesh":
            raise ValueError(f"{self.design.name}: solved up to {self.upto} only: the built "
                             "piece's rules were not asked; solve() in full to lock it")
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
