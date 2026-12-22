import gzip
import json

import pytest

from kvlimbo.tracelab import load_tracelab


def at(s):
    return f"2026-01-01T00:{s // 60:02d}:{s % 60:02d}.000Z"


def event(kind, s, call=None):
    e = {"event_type": kind, "timestamp": at(s)}
    if call:
        e["tool_call_id"] = call
    return e


def tool(call, start, end, name="Bash"):
    return {
        "tool_name": name,
        "tool_call_id": call,
        "emitted_at": at(start),
        "result_at": None if end is None else at(end),
        "tool_wall_latency_ms": None if end is None else (end - start) * 1000,
    }


def row(index, events, tools=(), session="s1", tokens=1000, **kw):
    return {
        "provider": "claude",
        "session_id": session,
        "round_index": index,
        "round_id": f"{session}-{index}",
        "input_tokens_total": tokens,
        "prefix_tokens": 800,
        "output_tokens": 50,
        "timing_events": events,
        "tools": list(tools),
        **kw,
    }


def load(tmp_path, rows):
    path = tmp_path / "trace.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows))
    return load_tracelab(path)


FIRST = row(0, [event("user_message", 0), event("tool_call", 5, "a")], [tool("a", 5, 15)])


def test_tool_and_user_gaps(tmp_path):
    rows = [
        FIRST,
        row(1, [event("tool_result", 15, "a"), event("text", 20)]),
        row(2, [event("user_message", 80), event("text", 85)]),
    ]
    (session,) = load(tmp_path, rows)
    first = session.steps[0]
    assert (first.start, first.trigger) == (first.end - 5, "user")
    assert (first.input_tokens, first.cached_tokens, first.output_tokens) == (1000, 800, 50)
    assert first.tools[0].name == "Bash"
    assert first.tools[0].latency_s == 10
    assert [(g.duration_s, g.trigger) for g in session.gaps()] == [(10, "tool"), (60, "user")]


def test_result_logged_with_its_own_call(tmp_path):
    rows = [
        row(
            0,
            [
                event("user_message", 0),
                event("tool_result", 15, "a"),
                event("tool_call", 5, "a"),
                event("usage_report", 15),
            ],
            [tool("a", 5, 15)],
        ),
        row(1, [event("text", 18), event("usage_report", 18)]),
    ]
    (session,) = load(tmp_path, rows)
    (gap,) = session.gaps()
    assert (gap.duration_s, gap.trigger) == (10, "tool")


def test_waits_for_the_slowest_parallel_tool(tmp_path):
    calls = [event("tool_call", 5, "a"), event("tool_call", 5, "b")]
    rows = [
        row(0, [event("user_message", 0), *calls], [tool("a", 5, 8), tool("b", 5, 35)]),
        row(1, [event("tool_result", 8, "a"), event("tool_result", 35, "b"), event("text", 40)]),
    ]
    (session,) = load(tmp_path, rows)
    assert [g.duration_s for g in session.gaps()] == [30]


def test_message_typed_after_the_tool_returned(tmp_path):
    rows = [FIRST, row(1, [event("tool_result", 15, "a"), event("user_message", 65), event("text", 70)])]
    (session,) = load(tmp_path, rows)
    assert [(g.duration_s, g.trigger) for g in session.gaps()] == [(60, "user")]


def test_message_injected_with_the_tool_result(tmp_path):
    rows = [FIRST, row(1, [event("tool_result", 15, "a"), event("user_message", 15), event("text", 20)])]
    (session,) = load(tmp_path, rows)
    assert [g.trigger for g in session.gaps()] == ["tool"]


def test_message_queued_during_output_is_ignored(tmp_path):
    rows = [FIRST, row(1, [event("tool_result", 15, "a"), event("text", 20), event("user_message", 25)])]
    (session,) = load(tmp_path, rows)
    assert [(g.duration_s, g.trigger) for g in session.gaps()] == [(10, "tool")]


def test_tool_without_a_result(tmp_path):
    rows = [
        row(0, [event("user_message", 0), event("tool_call", 5, "a")], [tool("a", 5, None)]),
        row(1, [event("text", 20)]),
    ]
    (session,) = load(tmp_path, rows)
    assert session.steps[0].tools[0].latency_s is None
    assert [(g.duration_s, g.trigger) for g in session.gaps()] == [(15, "user")]


def test_duplicates_order_and_empty_rounds(tmp_path):
    rows = [
        row(1, [event("tool_result", 15, "a"), event("text", 20)], project="p1"),
        {**FIRST, "project": "p1"},
        {**FIRST, "project": "p2"},
        row(2, [event("user_message", 30), event("text", 31)], tokens=0),
        row(3, [event("user_message", 40)]),
        row(0, [event("user_message", 0)], session="empty"),
    ]
    (session,) = load(tmp_path, rows)
    assert session.id == "s1"
    assert [s.trigger for s in session.steps] == ["user", "tool"]


def test_gzip(tmp_path):
    path = tmp_path / "trace.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.write(json.dumps(FIRST) + "\n")
    assert len(load_tracelab(path)) == 1


def test_forked_session_keeps_only_its_own_calls(tmp_path):
    second = row(1, [event("tool_result", 15, "a"), event("text", 20)])
    rows = [
        FIRST,
        second,
        {**FIRST, "session_id": "fork"},
        {**second, "session_id": "fork"},
        row(2, [event("user_message", 50), event("text", 55)], session="fork"),
        {**FIRST, "session_id": "copy"},
    ]
    parent, fork = load(tmp_path, rows)
    assert (parent.id, len(parent.steps)) == ("s1", 2)
    assert (fork.id, len(fork.steps)) == ("fork", 1)


def test_earliest_copy_wins(tmp_path):
    replayed = row(0, [event("user_message", 100), event("text", 101)], session="replay", round_id="s1-0")
    rows = [replayed, row(1, [event("user_message", 110), event("text", 111)], session="replay"), FIRST]
    sessions = {s.id: s for s in load(tmp_path, rows)}
    assert len(sessions["replay"].steps) == 1
    assert sessions["s1"].steps[0].tools[0].name == "Bash"


@pytest.mark.parametrize("text", ['{"a": 1}', "hello", "[1]"])
def test_other_files_are_rejected(tmp_path, text):
    path = tmp_path / "other.jsonl"
    path.write_text(json.dumps(FIRST) + "\n\n" + text)
    with pytest.raises(ValueError, match="line 3: not a TraceLab row"):
        load_tracelab(path)


def test_empty_file(tmp_path):
    path = tmp_path / "empty.jsonl"
    path.write_text("")
    with pytest.raises(ValueError, match="no sessions"):
        load_tracelab(path)
