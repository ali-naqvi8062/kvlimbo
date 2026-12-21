from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

from .trace import Gap

# These tools return when the user answers, so the wait isn't the tool's.
ASKS_USER = {"AskUserQuestion", "ExitPlanMode", "request_user_input"}

Kind = Literal["tool", "question", "user"]


@dataclass(frozen=True)
class WaitStats:
    name: str
    count: int
    total_s: float
    p50_s: float
    p90_s: float
    p99_s: float


def slowest_tool(gap: Gap) -> str | None:
    if not gap.tools:
        return None
    return max(gap.tools, key=lambda t: t.latency_s or 0).name


def gap_kind(gap: Gap) -> Kind:
    if gap.trigger == "user":
        return "user"
    return "question" if slowest_tool(gap) in ASKS_USER else "tool"


def percentile(ordered: list[float], p: float) -> float:
    """Linear interpolation between ranks. Expects sorted input."""
    pos = p * (len(ordered) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def _wait_stats(groups: dict[str, list[float]]) -> list[WaitStats]:
    stats = []
    for name, waits in groups.items():
        waits = sorted(waits)
        p50, p90, p99 = (percentile(waits, p) for p in (0.5, 0.9, 0.99))
        stats.append(WaitStats(name, len(waits), sum(waits), p50, p90, p99))
    return sorted(stats, key=lambda s: s.total_s, reverse=True)


def waits_by_kind(gaps: Iterable[Gap]) -> list[WaitStats]:
    groups: dict[str, list[float]] = {}
    for gap in gaps:
        groups.setdefault(gap_kind(gap), []).append(gap.duration_s)
    return _wait_stats(groups)


def waits_by_tool(gaps: Iterable[Gap]) -> list[WaitStats]:
    """Tool waits only. Parallel calls count once, under the slowest tool."""
    groups: dict[str, list[float]] = {}
    for gap in gaps:
        if gap_kind(gap) == "tool":
            groups.setdefault(slowest_tool(gap) or "unknown", []).append(gap.duration_s)
    return _wait_stats(groups)
