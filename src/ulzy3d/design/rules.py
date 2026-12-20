"""Rules every figure shares, which look at a built piece. Not in the package's __init__: they
bring the print check, and so geometry, with them."""
from collections.abc import Callable
from typing import Any

from ulzy3d.design.core import Env
from ulzy3d.limits import PrintLimits
from ulzy3d.printcheck import check_piece


def prints(limits: PrintLimits) -> Callable[[Env, Any], list[str]]:
    """A rule: each part's problems printing without supports, its name first."""
    def rule(env: Env, built: Any) -> list[str]:
        return [f"{part}: {e}" for part, errs in check_piece(built, limits).items() for e in errs]
    return rule
