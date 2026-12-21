from kvlimbo.trace import Session, Step, ToolCall

BASH = ToolCall("Bash", 5.0)


def step(start, end, **kw):
    return Step(start=start, end=end, input_tokens=1000, output_tokens=50, **kw)


def test_gaps():
    session = Session(
        id="s1",
        agent="claude",
        steps=(
            step(0, 10, trigger="user", tools=(BASH,)),
            step(15, 20),
            step(80, 90, trigger="user"),
        ),
    )
    tool_gap, user_gap = session.gaps()

    assert tool_gap.duration_s == 5
    assert tool_gap.trigger == "tool"
    assert tool_gap.tools == (BASH,)
    assert tool_gap.context_tokens == 1050

    assert user_gap.duration_s == 60
    assert user_gap.trigger == "user"
    assert user_gap.tools == ()


def test_overlapping_steps_have_no_gap():
    session = Session("s1", "claude", (step(0, 10, tools=(BASH,)), step(9, 12)))
    assert [g.duration_s for g in session.gaps()] == [0]


def test_single_step_has_no_gaps():
    assert list(Session("s1", "codex", (step(0, 1),)).gaps()) == []
