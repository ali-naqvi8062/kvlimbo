from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal

Trigger = Literal["tool", "user"]


@dataclass(frozen=True)
class ToolCall:
    name: str
    latency_s: float | None = None


@dataclass(frozen=True)
class Step:
    """One LLM call. Times are unix seconds."""

    start: float  # last input (tool result or user message) was ready
    end: float  # last output was emitted
    input_tokens: int
    output_tokens: int
    # What the provider's cache hit when the trace was recorded. This can be
    # lower than what was actually shared with the previous step.
    cached_tokens: int = 0
    trigger: Trigger = "tool"
    tools: tuple[ToolCall, ...] = ()

    @property
    def context_tokens(self) -> int:
        """Tokens with KV entries once the step is done."""
        return self.input_tokens + self.output_tokens


@dataclass(frozen=True)
class Gap:
    """Time between two steps, when the session's KV cache is idle."""

    duration_s: float
    context_tokens: int
    trigger: Trigger  # what ended the gap
    tools: tuple[ToolCall, ...]


@dataclass(frozen=True)
class Session:
    id: str
    agent: str
    steps: tuple[Step, ...]

    def gaps(self) -> Iterator[Gap]:
        for prev, cur in zip(self.steps, self.steps[1:]):
            yield Gap(
                # a tool can return before the model finishes its other calls
                duration_s=max(0.0, cur.start - prev.end),
                context_tokens=prev.context_tokens,
                trigger=cur.trigger,
                tools=prev.tools,
            )
