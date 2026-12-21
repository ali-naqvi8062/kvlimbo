from bisect import bisect_right
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

from .trace import Gap

# These tools return when the user answers, so the wait isn't the tool's.
ASKS_USER = {"AskUserQuestion", "ExitPlanMode", "request_user_input"}

Kind = Literal["tool", "question", "user"]

# upper edges in seconds, the last bucket is open
WAIT_BUCKETS = (1, 10, 60, 300, 3600)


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


@dataclass(frozen=True)
class IdleBucket:
    min_s: float
    max_s: float | None
    count: int
    byte_seconds: float  # KV size times how long it sat there


def idle_kv(
    gaps: Iterable[Gap],
    bytes_per_token: int,
    max_context: int | None = None,
    kind: Kind = "tool",
) -> list[IdleBucket]:
    """KV memory held through gaps of one kind, split by how long they last.

    Assumes the whole context stays resident for the full gap. Traces come from
    models with long contexts, so cap it at what the target model can hold.
    """
    counts = [0] * (len(WAIT_BUCKETS) + 1)
    totals = [0.0] * (len(WAIT_BUCKETS) + 1)
    for gap in gaps:
        if gap_kind(gap) != kind:
            continue
        tokens = gap.context_tokens if max_context is None else min(gap.context_tokens, max_context)
        i = bisect_right(WAIT_BUCKETS, gap.duration_s)
        counts[i] += 1
        totals[i] += tokens * bytes_per_token * gap.duration_s

    edges = [0, *WAIT_BUCKETS, None]
    return [IdleBucket(lo, hi, c, t) for lo, hi, c, t in zip(edges, edges[1:], counts, totals)]


def top_share(values: list[float], fraction: float) -> float:
    """Share of the total held by the largest values, at least one of them."""
    n = max(1, round(len(values) * fraction))
    return sum(sorted(values, reverse=True)[:n]) / sum(values)
