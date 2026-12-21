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
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ulzy3d.design.core import SECTIONS, TIERS, Constraint, Env, Tier, Var


REFINE = 6      # halvings of the last step, to see which rule gives way first
ROOM_STEP = 0.01    # of a number's value, the first step out when its room is looked for
ROOM_FINE = 0.001   # of its value, or a tenth of the way gone: how closely the edge is found


DRIFT = 1e-5        # of a derived value: what another machine's rounding may change, no redesign


class Infeasible(Exception):
    """No value of the searched variable meets every constraint. `errors`: what stands against
    it, each "rule: error"."""

    def __init__(self, message: str, errors: Iterable[str] = ()) -> None:
        super().__init__(message)
        self.errors = list(errors)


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
    sections: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    # title -> its variables, every one in one section: how `explain` prints them. Titles that
    # begin with "Worked out" or "Limits" only when all is asked for, and the room of those alone
    # that begin with "Yours"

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
        placed = sorted(k for names in self.sections.values() for k in names)
        if self.sections and placed != sorted(self.vars):
            odd = {k for k in {*placed, *self.vars} if placed.count(k) != 1 or k not in self.vars}
            raise ValueError(f"{self.name}: not in exactly one of the sections, or no variable: "
                             f"{sorted(odd)}")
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

    def refused(self, upto: Tier = "mesh", **override: float) -> list[str]:
        """What stands against these numbers, as "rule: error", empty when nothing does. Asked
        tier by tier, and the first tier that fails ends it, so that nothing is built from
        numbers already refused. What cannot be worked out or built is an entry too.

        Where the searched variable has no value, its own or in `override`, it is solved first,
        up to the sections' rules, with what is in `override` standing; the rules up to `upto`
        are then asked at that value. It is what the sections' rules give: where one of the built
        piece's refuses it, `solve` goes further. Where none will do, what stands against the
        last value tried, asked as if it were given."""
        v = self._searched()
        if v is not None and v.value is None and v.name not in override:
            try:
                x, _ = self._walk(v, min(upto, "section", key=TIERS.index), override)
            except Infeasible:
                # the last value tried, the range's far end, answered as if it were given
                last = v.lo if self.objective[0] == "maximize" else v.hi
                return self._refused(upto, {**override, v.name: last}, [])
            override = {**override, v.name: x}
        return self._refused(upto, override, [])

    def _refused(self, upto: Tier, override: Env, built: list) -> list[str]:
        """`built`: an empty list, to take the piece."""
        out: list[str] = []
        try:
            env = self._env(**override)
            for tier in TIERS[:TIERS.index(upto) + 1]:
                for c in self.constraints:
                    if c.tier == tier:
                        if tier != "algebra" and not built:
                            built.append(self.build(self, env))
                        out += [f"{c.name}: {e}"
                                for e in c.check(env, built[0] if tier != "algebra" else None)]
                if out:
                    break
        except (ValueError, ArithmeticError) as e:
            out.append(f"cannot be built: {e}")
        return out

    # -- solving ----------------------------------------------------------------------

    def solve(self, upto: Tier = "mesh") -> Solution:
        """The objective's best. `upto="section"` is quicker and leaves the built piece's rules
        unasked: for a look, not for a lock."""
        v = self._searched()
        if v is None:
            built: list = []
            errs = self._refused(upto, {}, built)
            if errs:
                raise Infeasible(f"{self.name}: " + "; ".join(errs), errs)
            return self._solution(self._env(), {}, [], upto, built)

        sense = self.objective[0]
        sign = 1 if sense == "maximize" else -1
        edge_name = f"{v.name}_{'max' if sign == 1 else 'min'}"
        fails, binds, steps, along = self._probe(v, upto, {})

        if v.value is None:
            x, binding = self._walk(v, upto, {})
            return self._solution(self._env(**{v.name: x}), {edge_name: x}, binding, upto)

        # pinned: it must hold as it stands, then outward, step by step, to the first that fails
        edge, errs = v.value, fails(v.value)
        if errs:
            said = [f"{n}: {e}" for n, e in errs]
            raise Infeasible(f"{self.name}: {v.name} = {edge:g} fails: " + "; ".join(said), said)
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

    def _probe(self, v: Var, upto: Tier, override: Env) -> tuple[Callable, Callable, int, Callable]:
        """What the search of `v` is made of: `fails(x)`, the (rule, error) pairs of a value up
        to `upto`, a value that cannot be built failing as "cannot be built" (the pieces of
        `override` stand); `binds(good, bad, errs)`, what fails just past the edge between a
        value that passes and one that fails; the number of steps in its range; and `along`."""
        step = v.step or (v.hi - v.lo) / 1000
        sign = 1 if self.objective[0] == "maximize" else -1
        steps = max(0, math.ceil((v.hi - v.lo) / step - 1e-9))

        def along(start: float, way: int, k: int) -> float:
            return min(max(start + way * k * step, v.lo), v.hi)

        def fails(x: float) -> list[tuple[str, str]]:
            try:
                env, piece = self._env(**{**override, v.name: x}), []
                errs = self._errors(env, min(upto, "section", key=TIERS.index), piece)
                return errs if errs or upto != "mesh" else self._errors(env, upto, piece)
            except (ValueError, ArithmeticError) as e:
                return self._unbuilt({**override, v.name: x}, e)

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

        return fails, binds, steps, along

    def _unbuilt(self, override: Env, error: Exception) -> list[tuple[str, str]]:
        """The (rule, error) pairs of numbers whose build raised `error`: the algebra rules that
        refuse them, not the build they broke; where none does, "cannot be built"."""
        try:
            errs = self._errors(self._env(**override), "algebra")
        except (ValueError, ArithmeticError):
            errs = []
        return errs or [("cannot be built", str(error))]

    def _walk(self, v: Var, upto: Tier, override: Env) -> tuple[float, list[str]]:
        """The free `v` solved up to `upto`: its value and what binds, or Infeasible."""
        sign = 1 if self.objective[0] == "maximize" else -1
        fails, binds, steps, along = self._probe(v, upto, override)
        start = v.hi if sign == 1 else v.lo
        past: tuple[float, list[tuple[str, str]]] | None = None
        for k in range(steps + 1):
            x = along(start, -sign, k)
            errs = fails(x)
            if not errs:
                return x, binds(x, *past) if past else []
            past = x, errs
        x, errs = past
        step = v.step or (v.hi - v.lo) / 1000
        said = [f"{n}: {e}" for n, e in errs]
        raise Infeasible(f"{self.name}: no {v.name} in {v.lo:g}-{v.hi:g} (step {step:g}) "
                         f"passes; at {x:g}: " + "; ".join(said), said)

    def _solution(self, env: dict[str, float], headroom: dict[str, float],
                  binding: list[str], upto: Tier, built: list | None = None) -> Solution:
        rules = [c for c in self.constraints
                 if c.slack is not None and TIERS.index(c.tier) <= TIERS.index(upto)]
        piece = None
        if any(c.tier != "algebra" for c in rules):
            piece = built[0] if built else self.build(self, env)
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
        changed = _differences(table.get("solved_for", {}), self._solved_for(env),
                               {k for k, u in self.vars.items() if u.expr is not None})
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

    def room(self, upto: Tier = "section", names: Iterable[str] | None = None) -> dict[str, Room]:
        """How far each number set by hand or by a limit can go alone, the searched one kept as
        solved and the derived ones following. From its value outward, in steps that double, to
        the first that fails, then closed in on: a hole narrower than a step is missed. One with
        a step of its own goes by whole steps. Only the rules up to `upto` are asked: the built
        piece may stop it sooner. `names`: of these alone."""
        def fails(k: str, x: float) -> list[str]:
            override = {**solved, k: x}
            try:
                errs = self.design._errors(self.design._env(**override), upto)
            except (ValueError, ArithmeticError) as e:
                errs = self.design._unbuilt(override, e)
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

        def by_steps(k: str, at: float, way: int, step: float) -> tuple[float | None, list[str]]:
            most = math.floor(abs(at) / step + 1e-9)        # steps to 0, or to double
            for n in range(1, most + 1):
                if errs := fails(k, at + way * n * step):
                    return at + way * (n - 1) * step, errs
            return None, []

        v = self.design._searched()
        solved = {} if v is None else {v.name: self.env[v.name]}
        rooms = {}
        for k, u in self.design.vars.items():
            if u.searched or u.expr is not None or not self.env[k] or (
                    names is not None and k not in names):
                continue
            (lo, below), (hi, above) = (
                by_steps(k, self.env[k], way, u.step) if u.step else edge(k, self.env[k], way)
                for way in (-1, 1))
            rooms[k] = Room(lo, hi, below, above)
        return rooms

    def _room_lines(self, names: Iterable[str] | None) -> list[str]:
        lines, loose = [], []
        for k, r in self.room(names=names).items():
            if r.lo is None and r.hi is None:
                loose.append(k)
                continue
            unit = f" {self.design.vars[k].unit}" if self.design.vars[k].unit else ""
            lo = "0, as far as these rules see," if r.lo is None else f"{r.lo:.4g} ({', '.join(r.below)})"
            hi = "twice or more, as far as these rules see" if r.hi is None else f"{r.hi:.4g} ({', '.join(r.above)})"
            lines.append(f"  {k} = {self.env[k]:g}{unit}  from {lo} to {hi}")
        return lines + ([f"  not known, only the built piece's rules may stop them: {', '.join(loose)}"] if loose else [])

    def explain(self, room: bool = False, all: bool = False) -> str:
        """Every number and rule, with what it rests on. `room`: how far each number can go too,
        which takes many checks of the sections. A design with sections of its own is printed by
        them, what is worked out and the limits only with `all`, as is the room of any but
        yours."""
        d, names = self.design, None
        lines = [f"{d.name} ({d.variant})"]
        if d.sections:
            left = 0
            for title, keys in d.sections.items():
                if not all and title.startswith(("Worked out", "Limits")):
                    left += len(keys)
                elif keys:
                    lines += ["", title, *(self._var_line(k, d.vars[k]) for k in keys)]
            if left:
                lines += ["", f"{left} more variables, worked out or limits: explain(all=True)"]
            if not all:
                names = {k for title, keys in d.sections.items() if title.startswith("Yours")
                         for k in keys}
        for title, sources, bases in SECTIONS:
            found = [] if d.sections else [self._var_line(k, v) for k, v in d.vars.items()
                                           if v.source in sources]
            found += [self._rule_line(c) for c in d.constraints if c.basis in bases]
            if found:
                lines += ["", f"RULES, {title}" if d.sections else title, *found]
        if room:
            lines += ["", "ROOM: how far each goes alone to the first failure, the rest as they "
                      "are, by the numbers' and sections' rules. The built piece's are NOT asked: "
                      "one may stop a number sooner",
                      *self._room_lines(names)]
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


def _differences(locked: dict[str, dict], now: dict[str, dict], derived: set[str]) -> list[str]:
    """What is not the same in two `Design._solved_for`, each "name was -> is". The values of
    `derived` variables may differ by DRIFT: sines and cut outlines round otherwise elsewhere."""
    def same(part: str, k: str, a: Any, b: Any) -> bool:
        if part == "values" and k in derived and isinstance(a, (int, float)):
            return math.isclose(a, b, rel_tol=DRIFT)
        return a == b

    out = []
    for part, new in now.items():
        old = locked.get(part, {})
        out += [f"{k} {old.get(k, 'absent')} -> {new.get(k, 'absent')}"
                for k in dict.fromkeys([*old, *new])
                if k not in old or k not in new or not same(part, k, old[k], new[k])]
    return out


def scan(design: Design, values: Iterable[float], upto: Tier = "section"
         ) -> list[tuple[float, list[str]]]:
    v = design._searched()
    if v is None:
        raise ValueError(f"{design.name}: nothing is searched")
    return [(x, design.feasible(design._env(**{v.name: x}), upto)) for x in values]
