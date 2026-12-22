"""Loader for the TraceLab coding agent trace (https://github.com/uw-syfi/TraceLab)."""

import gzip
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from .trace import Session, Step, ToolCall, Trigger

_INPUT_EVENTS: dict[str, Trigger] = {"tool_result": "tool", "user_message": "user"}
_OUTPUT_EVENTS = {"reasoning", "text", "tool_call"}


@dataclass(frozen=True)
class _Round:
    id: str
    input_tokens: int
    output_tokens: int
    cached_tokens: int
    first_output: float
    last_output: float
    inputs: list[tuple[float, Trigger]]
    tool_results: list[tuple[float, Trigger]]
    tools: tuple[ToolCall, ...]


def _parse_time(s: str) -> float:
    # fromisoformat only accepts a trailing Z from python 3.11
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def _parse_round(row: dict) -> _Round | None:
    events = [(_parse_time(e["timestamp"]), e) for e in row["timing_events"]]
    outputs = [t for t, e in events if e["event_type"] in _OUTPUT_EVENTS]
    if not outputs:
        outputs = [t for t, e in events if e["event_type"] not in _INPUT_EVENTS]
    if not outputs or not row["input_tokens_total"]:
        return None

    # Some codex versions log usage after the tools have run, which puts a
    # call's result in the same round as the call. It's input to the next one.
    own_calls = {t["tool_call_id"] for t in row["tools"]}
    inputs = [
        (t, _INPUT_EVENTS[e["event_type"]])
        for t, e in events
        if e["event_type"] in _INPUT_EVENTS and e.get("tool_call_id") not in own_calls
    ]

    tools = []
    for t in row["tools"]:
        ms = t["tool_wall_latency_ms"]
        tools.append(ToolCall(t["tool_name"], None if ms is None else ms / 1000))

    return _Round(
        id=row["round_id"],
        input_tokens=row["input_tokens_total"],
        output_tokens=row["output_tokens"],
        cached_tokens=row["prefix_tokens"],
        first_output=min(outputs),
        last_output=max(outputs),
        inputs=inputs,
        tool_results=[(_parse_time(t["result_at"]), "tool") for t in row["tools"] if t.get("result_at")],
        tools=tuple(tools),
    )


def _to_step(prev: _Round | None, cur: _Round) -> Step:
    results = prev.tool_results if prev else []
    ready = [i for i in cur.inputs + results if i[0] <= cur.first_output]
    if ready:
        # on a tie the user message was injected by the harness, not typed
        start, trigger = max(ready, key=lambda i: (i[0], i[1] == "tool"))
    else:
        start, trigger = cur.first_output, "tool" if results else "user"

    return Step(
        start=start,
        end=cur.last_output,
        input_tokens=cur.input_tokens,
        output_tokens=cur.output_tokens,
        cached_tokens=cur.cached_tokens,
        trigger=trigger,
        tools=cur.tools,
    )


def _drop_copies(rounds: dict[str, dict[int, _Round]]) -> None:
    """Remove calls that a resumed or forked session copied from its parent.

    Codex replays the copies with new timestamps, so the earliest is the real one.
    """
    owner: dict[str, tuple[float, str]] = {}
    for sid, by_index in rounds.items():
        for r in by_index.values():
            if r.id not in owner or r.first_output < owner[r.id][0]:
                owner[r.id] = (r.first_output, sid)
    for sid, by_index in rounds.items():
        for i in [i for i, r in by_index.items() if owner[r.id][1] != sid]:
            del by_index[i]


def load_tracelab(path: str | Path) -> list[Session]:
    """Load the normalized JSONL release, gzipped or not."""
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open

    agents: dict[str, str] = {}
    rounds: dict[str, dict[int, _Round]] = {}
    with opener(path, "rt", encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                session = rounds.setdefault(row["session_id"], {})
                # a few sessions are listed twice under different projects
                if row["round_index"] in session:
                    continue
                parsed = _parse_round(row)
            except (KeyError, TypeError, json.JSONDecodeError) as e:
                raise ValueError(f"{path}, line {n}: not a TraceLab row ({e!r})") from e
            if parsed:
                session[row["round_index"]] = parsed
                agents[row["session_id"]] = row["provider"]

    _drop_copies(rounds)

    sessions = []
    for sid, by_index in rounds.items():
        ordered = [by_index[i] for i in sorted(by_index)]
        if ordered:
            steps = tuple(_to_step(p, c) for p, c in zip([None, *ordered], ordered))
            sessions.append(Session(id=sid, agent=agents[sid], steps=steps))
    if not sessions:
        raise ValueError(f"{path} has no sessions in it")
    return sessions
