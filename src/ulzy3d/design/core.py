"""Variables, expressions and constraints, each constraint tagged with the cheapest tier
that can check it: "algebra" (numbers only), "section" (a slice) or "mesh" (the built piece)."""
from __future__ import annotations

import math
import operator
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any, Literal

Env = Mapping[str, float]
Tier = Literal["algebra", "section", "mesh"]
TIERS: tuple[Tier, ...] = ("algebra", "section", "mesh")

# Where a variable's value comes from, and what a constraint rests on:
Source = Literal["solved", "choice", "override", "limit", "derived", "fixed"]
Basis = Literal["design", "physical", "evidence", "function", "unsaid"]

# What `explain` prints, in order, so that what somebody decided is never listed among what the
# printer, the material or the hand dictates: title, the variables' sources, the rules' bases.
SECTIONS: tuple[tuple[str, tuple[Source, ...], tuple[Basis, ...]], ...] = (
    ("SOLVED: the solver's answer", ("solved",), ()),
    ("DESIGN CHOICES: decided on purpose, free to change", ("choice", "override"), ("design",)),
    ("PHYSICAL LIMITS: print, material, hand; not ours to choose", ("limit",),
     ("physical", "evidence")),
    ("FUNCTION: what it must do to work at all", (), ("function",)),
    ("COMPUTED from the others", ("derived",), ()),
    ("NOT SAID where from", ("fixed",), ("unsaid",)),
)

# comparison -> (sign of the slack, strict, symbol of the violation)
_CMP = {
    ">=": (1, False, "<"), ">": (1, True, "<="),
    "<=": (-1, False, ">"), "<": (-1, True, ">="),
}


_SIGNS = {operator.add: "+", operator.sub: "-", operator.mul: "*", operator.truediv: "/"}


def _expr(x: Expr | float) -> Expr:
    return x if isinstance(x, Expr) else _Const(float(x))


def _compare(op: str, left: float, right: float) -> tuple[list[str], float]:
    """The errors (empty when met) and the slack of `left op right`."""
    sign, strict, bad = _CMP[op]
    slack = sign * (left - right)
    met = slack > 0 if strict else slack >= 0
    return ([] if met else [f"{left:.2f} {bad} {right:.2f}"]), slack


class Expr:
    """A number computed from variables by name. Comparing two of them gives a Constraint."""

    def eval(self, env: Env) -> float:
        raise NotImplementedError

    def vars(self) -> set[Var]:
        raise NotImplementedError

    def __add__(self, o): return _Op(operator.add, self, _expr(o))
    def __radd__(self, o): return _Op(operator.add, _expr(o), self)
    def __sub__(self, o): return _Op(operator.sub, self, _expr(o))
    def __rsub__(self, o): return _Op(operator.sub, _expr(o), self)
    def __mul__(self, o): return _Op(operator.mul, self, _expr(o))
    def __rmul__(self, o): return _Op(operator.mul, _expr(o), self)
    def __truediv__(self, o): return _Op(operator.truediv, self, _expr(o))
    def __rtruediv__(self, o): return _Op(operator.truediv, _expr(o), self)
    def __neg__(self): return _Op(operator.sub, _Const(0.0), self)

    def _constraint(self, op: str, other: Expr | float) -> Constraint:
        a, b = self, _expr(other)

        def check(env: Env, _built: Any) -> list[str]:
            return _compare(op, a.eval(env), b.eval(env))[0]

        def slack(env: Env, _built: Any) -> float:
            return _compare(op, a.eval(env), b.eval(env))[1]

        return Constraint(f"{op}", "algebra", check, slack=slack, exprs=(a, b), says=op)

    def __ge__(self, o): return self._constraint(">=", o)
    def __gt__(self, o): return self._constraint(">", o)
    def __le__(self, o): return self._constraint("<=", o)
    def __lt__(self, o): return self._constraint("<", o)


@dataclass(eq=False)
class _Const(Expr):
    value: float

    def __str__(self) -> str:
        return f"{self.value:g}"

    def eval(self, env: Env) -> float:
        return self.value

    def vars(self) -> set[Var]:
        return set()


@dataclass(eq=False)
class _Op(Expr):
    fn: Callable[[float, float], float]
    left: Expr
    right: Expr

    def __str__(self) -> str:
        return f"({self.left} {_SIGNS[self.fn]} {self.right})"

    def eval(self, env: Env) -> float:
        return self.fn(self.left.eval(env), self.right.eval(env))

    def vars(self) -> set[Var]:
        return self.left.vars() | self.right.vars()


@dataclass(eq=False)
class _Calc(Expr):
    fn: Callable[..., float]
    args: tuple[Expr, ...]

    def __str__(self) -> str:
        return f"{self.fn.__name__}({', '.join(map(str, self.args))})"

    def eval(self, env: Env) -> float:
        return float(self.fn(*(a.eval(env) for a in self.args)))

    def vars(self) -> set[Var]:
        return set().union(*(a.vars() for a in self.args))


def calc(fn: Callable[..., float], *args: Expr | float) -> Expr:
    """`fn` of the args, for what is no plain sum: a root, a rounding. Its name is what a lock
    records of it, so give it one."""
    return _Calc(fn, tuple(map(_expr, args)))


@dataclass(eq=False)
class Var(Expr):
    """A named number. Searched when lo < hi; `value` is where it builds (None until set)."""

    lo: float
    hi: float
    value: float | None = None
    step: float | None = None
    unit: str = ""
    why: str = ""
    name: str = ""          # set by Design
    source: Source = "fixed"
    of: float | None = None     # override: what would stand there otherwise
    expr: Expr | None = None    # derived: what it is computed from

    @property
    def searched(self) -> bool:
        return self.lo < self.hi

    def __str__(self) -> str:
        return self.name

    def eval(self, env: Env) -> float:
        return env[self.name]

    def vars(self) -> set[Var]:
        return {self}


def fixed(value: float, unit: str = "", why: str = "") -> Var:
    """A number the search never moves, its source not said: see choice, override, limit."""
    return Var(value, value, value, None, unit, why)


def choice(value: float, unit: str = "", why: str = "", step: float | None = None) -> Var:
    """A number the designer picked for looks or size. Nothing computes it; constraints may
    still bound it. `step`: it goes by whole steps, as a count does; its room is looked for so."""
    return Var(value, value, value, step, unit, why, source="choice")


def override(value: float, of: float, unit: str = "", why: str = "") -> Var:
    """A number set by hand where a limit or a computed value, `of`, would stand."""
    return Var(value, value, value, None, unit, why, source="override", of=of)


def limit(limits: Any, name: str, unit: str = "", why: str = "") -> Var:
    """The field `name` of `limits` (PrintLimits), as it is."""
    value = getattr(limits, name)
    return Var(value, value, value, None, unit, f"{name}: {why}" if why else name,
               source="limit")


def derived(expr: Expr | float, unit: str = "", why: str = "") -> Var:
    """A number computed from variables listed before it, anew for every value searched."""
    return Var(math.nan, math.nan, None, None, unit, why, source="derived", expr=_expr(expr))


def free(lo: float, hi: float, step: float | None = None, unit: str = "", why: str = "") -> Var:
    """A number the search picks in lo..hi."""
    return Var(lo, hi, None, step, unit, why, source="solved")


def pinned(value: float, lo: float, hi: float, step: float | None = None, unit: str = "",
           why: str = "") -> Var:
    """A searched number that builds at `value`, set by hand over the solver; in lo..hi."""
    if not lo <= value <= hi:
        raise ValueError(f"pinned value {value:g} is outside {lo:g}..{hi:g}")
    return Var(lo, hi, value, step, unit, why, source="override")


@dataclass(frozen=True)
class Constraint:
    """A rule checked at one tier. `check(env, built)` returns the errors, empty when met;
    `built` is None for "algebra", else the piece. `exprs` holds the Exprs of an algebra
    rule so a Design can collect its Vars. `basis` is what it rests on: "design" (somebody
    wants it so), "physical" (a limit of print, material or hand), "evidence" (a print failed
    there; the limit itself is not known) or "function" (else it does not work)."""

    name: str
    tier: Tier
    check: Callable[[Env, Any], list[str]]
    why: str = ""
    slack: Callable[[Env, Any], float] | None = None
    exprs: tuple[Expr, ...] = ()
    basis: Basis = "unsaid"
    says: str = ""          # the comparison, "> 2.5", where there is one to write down

    def text(self) -> str:
        """The rule as a lock records it: its tier and, where it can be written, what it asks."""
        says = f"{self.exprs[0]} {self.says} {self.exprs[1]}" if self.exprs else self.says
        return f"{self.tier} {says}".strip()

    def because(self, why: str) -> Constraint:
        return replace(self, why=why)

    def on(self, basis: Basis) -> Constraint:
        return replace(self, basis=basis)

    def named(self, name: str) -> Constraint:
        return replace(self, name=name)


@dataclass(frozen=True)
class Measure:
    """A number read from the built piece at some tier; compare it to make a Constraint."""

    name: str
    tier: Tier
    fn: Callable[[Env, Any], float]

    def _constraint(self, op: str, limit: float) -> Constraint:
        def check(env: Env, built: Any) -> list[str]:
            return _compare(op, self.fn(env, built), limit)[0]

        def slack(env: Env, built: Any) -> float:
            return _compare(op, self.fn(env, built), limit)[1]

        return Constraint(self.name, self.tier, check, slack=slack, says=f"{op} {limit:g}")

    def __ge__(self, limit: float): return self._constraint(">=", limit)
    def __gt__(self, limit: float): return self._constraint(">", limit)
    def __le__(self, limit: float): return self._constraint("<=", limit)
    def __lt__(self, limit: float): return self._constraint("<", limit)


def choose(name: str, vars: Mapping[str, Var], choices: Mapping[str, float]) -> None:
    """Sets what was picked, by name, in `vars`; `name` is the design's. Only a choice or an
    override can be: of any other the error names those that can."""
    for k, x in choices.items():
        if k not in vars or vars[k].source not in ("choice", "override"):
            raise ValueError(f"{name}: {k!r} is no choice; those are "
                             f"{[n for n, u in vars.items() if u.source in ('choice', 'override')]}")
        vars[k].lo = vars[k].hi = vars[k].value = x
