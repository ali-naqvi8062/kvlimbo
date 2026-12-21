import pytest

from kvlimbo.analyze import gap_kind, percentile, waits_by_kind, waits_by_tool
from kvlimbo.trace import Gap, ToolCall


def gap(duration, *tools, trigger="tool", context=1000):
    calls = tuple(ToolCall(name, latency) for name, latency in tools)
    return Gap(duration_s=duration, context_tokens=context, trigger=trigger, tools=calls)


def test_percentile():
    assert percentile([1, 2, 3, 4], 0.5) == 2.5
    assert percentile([1, 2, 3], 1) == 3
    assert percentile([7], 0.99) == 7


@pytest.mark.parametrize("name", ["AskUserQuestion", "ExitPlanMode", "request_user_input"])
def test_question_tools_are_not_tool_waits(name):
    assert gap_kind(gap(60, (name, 60))) == "question"


def test_gap_kind():
    assert gap_kind(gap(5, ("Bash", 5))) == "tool"
    assert gap_kind(gap(5, ("Bash", 5), trigger="user")) == "user"
    assert gap_kind(gap(5)) == "tool"
    # the question was answered long before bash finished
    assert gap_kind(gap(90, ("AskUserQuestion", 10), ("Bash", 90))) == "tool"


def test_waits_by_kind():
    gaps = [gap(5, ("Bash", 5)), gap(7, ("Read", 7)), gap(100, trigger="user"), gap(30, ("ExitPlanMode", 30))]
    stats = waits_by_kind(gaps)
    assert [(s.name, s.count, s.total_s) for s in stats] == [("user", 1, 100), ("question", 1, 30), ("tool", 2, 12)]
    assert stats[-1].p50_s == 6


def test_waits_by_tool():
    gaps = [
        gap(9, ("Read", 1), ("Bash", 9)),
        gap(3, ("Read", 3)),
        gap(2, ("Grep", None)),
        gap(1),
        gap(50, ("AskUserQuestion", 50)),
        gap(60, ("Bash", 1), trigger="user"),
    ]
    assert [(s.name, s.total_s) for s in waits_by_tool(gaps)] == [("Bash", 9), ("Read", 3), ("Grep", 2), ("unknown", 1)]


def test_no_gaps():
    assert waits_by_kind([]) == []
    assert waits_by_tool([]) == []
