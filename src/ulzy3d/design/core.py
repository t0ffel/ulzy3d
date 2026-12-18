"""Variables, expressions and constraints, each constraint tagged with the cheapest tier
that can check it: "algebra" (numbers only), "section" (a slice) or "mesh" (the built piece)."""
from __future__ import annotations

import operator
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any, Literal

Env = Mapping[str, float]
Tier = Literal["algebra", "section", "mesh"]
TIERS: tuple[Tier, ...] = ("algebra", "section", "mesh")

# comparison -> (sign of the slack, strict, symbol of the violation)
_CMP = {
    ">=": (1, False, "<"), ">": (1, True, "<="),
    "<=": (-1, False, ">"), "<": (-1, True, ">="),
}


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

        return Constraint(f"{op}", "algebra", check, slack=slack, exprs=(a, b))

    def __ge__(self, o): return self._constraint(">=", o)
    def __gt__(self, o): return self._constraint(">", o)
    def __le__(self, o): return self._constraint("<=", o)
    def __lt__(self, o): return self._constraint("<", o)


@dataclass(eq=False)
class _Const(Expr):
    value: float

    def eval(self, env: Env) -> float:
        return self.value

    def vars(self) -> set[Var]:
        return set()


@dataclass(eq=False)
class _Op(Expr):
    fn: Callable[[float, float], float]
    left: Expr
    right: Expr

    def eval(self, env: Env) -> float:
        return self.fn(self.left.eval(env), self.right.eval(env))

    def vars(self) -> set[Var]:
        return self.left.vars() | self.right.vars()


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

    @property
    def searched(self) -> bool:
        return self.lo < self.hi

    def eval(self, env: Env) -> float:
        return env[self.name]

    def vars(self) -> set[Var]:
        return {self}


def fixed(value: float, unit: str = "", why: str = "") -> Var:
    """A number the search never moves."""
    return Var(value, value, value, None, unit, why)


def free(lo: float, hi: float, step: float | None = None, unit: str = "", why: str = "") -> Var:
    """A number the search picks in lo..hi."""
    return Var(lo, hi, None, step, unit, why)


def pinned(value: float, lo: float, hi: float, step: float | None = None, unit: str = "",
           why: str = "") -> Var:
    """A searched number that builds at `value`, which must lie in lo..hi."""
    if not lo <= value <= hi:
        raise ValueError(f"pinned value {value:g} is outside {lo:g}..{hi:g}")
    return Var(lo, hi, value, step, unit, why)


@dataclass(frozen=True)
class Constraint:
    """A rule checked at one tier. `check(env, built)` returns the errors, empty when met;
    `built` is None for "algebra", else the piece. `exprs` holds the Exprs of an algebra
    rule so a Design can collect its Vars."""

    name: str
    tier: Tier
    check: Callable[[Env, Any], list[str]]
    why: str = ""
    slack: Callable[[Env, Any], float] | None = None
    exprs: tuple[Expr, ...] = ()

    def because(self, why: str) -> Constraint:
        return replace(self, why=why)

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

        return Constraint(self.name, self.tier, check, slack=slack)

    def __ge__(self, limit: float): return self._constraint(">=", limit)
    def __gt__(self, limit: float): return self._constraint(">", limit)
    def __le__(self, limit: float): return self._constraint("<=", limit)
    def __lt__(self, limit: float): return self._constraint("<", limit)
