import json

import pytest

from kvlimbo.cli import fmt_bytes, fmt_duration, main

LLAMA_31_8B = {
    "hidden_size": 4096,
    "num_attention_heads": 32,
    "num_hidden_layers": 32,
    "num_key_value_heads": 8,
}


def test_fmt_bytes():
    assert fmt_bytes(512) == "512 B"
    assert fmt_bytes(128 * 1024) == "128.0 KiB"
    assert fmt_bytes(4 * 1024**3) == "4.0 GiB"


def test_kv_size(tmp_path, capsys):
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps(LLAMA_31_8B))

    assert main(["kv-size", str(cfg), "--tokens", "32768"]) == 0
    out = capsys.readouterr().out
    assert "per token: 128.0 KiB" in out
    assert "32,768 tokens: 4.0 GiB" in out


def test_kv_size_mla_is_an_error(tmp_path, capsys):
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({**LLAMA_31_8B, "kv_lora_rank": 512}))

    assert main(["kv-size", str(cfg)]) == 1
    assert "MLA" in capsys.readouterr().err


def test_fmt_duration():
    assert fmt_duration(0.123) == "0.12s"
    assert fmt_duration(45) == "45s"
    assert fmt_duration(150) == "2.5m"
    assert fmt_duration(3600 * 1449) == "1,449.0h"


def trace_row(index, events, tools=()):
    return {
        "provider": "claude",
        "session_id": "s1",
        "round_index": index,
        "round_id": f"r{index}",
        "input_tokens_total": 1000,
        "prefix_tokens": 0,
        "output_tokens": 24,
        "timing_events": [{"event_type": k, "timestamp": f"2026-01-01T00:00:{s:02d}Z"} for k, s in events],
        "tools": list(tools),
    }


def write_trace(path):
    bash = {
        "tool_name": "Bash",
        "tool_call_id": "a",
        "result_at": "2026-01-01T00:00:25Z",
        "tool_wall_latency_ms": 20000,
    }
    rows = [
        trace_row(0, [("user_message", 0), ("tool_call", 5)], [bash]),
        trace_row(1, [("text", 30)]),
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows))
    return str(path)


def test_analyze(tmp_path, capsys):
    assert main(["analyze", write_trace(tmp_path / "trace.jsonl")]) == 0
    out = capsys.readouterr().out
    assert "1 sessions, 2 steps" in out
    assert "tool running" in out
    assert "Bash" in out
    assert "20s" in out


def test_analyze_missing_file(tmp_path, capsys):
    assert main(["analyze", str(tmp_path / "nope.jsonl")]) == 1
    assert "nope.jsonl" in capsys.readouterr().err


def test_analyze_with_model(tmp_path, capsys):
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({**LLAMA_31_8B, "max_position_embeddings": 512}))
    trace = write_trace(tmp_path / "trace.jsonl")

    # 1024 tokens x 128 KiB for 20 s
    assert main(["analyze", trace, "--model", str(cfg), "--max-context", "4096"]) == 0
    out = capsys.readouterr().out
    assert "capped at 4,096" in out
    assert "10s to 1m" in out
    assert "top 1% of sessions account for 100%" in out

    assert main(["analyze", trace, "--model", str(cfg)]) == 0
    assert "capped at 512" in capsys.readouterr().out


def test_analyze_with_model_no_tool_waits(tmp_path, capsys):
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps(LLAMA_31_8B))
    trace = tmp_path / "trace.jsonl"
    trace.write_text(json.dumps(trace_row(0, [("user_message", 0), ("text", 5)])))

    assert main(["analyze", str(trace), "--model", str(cfg)]) == 0
    assert "no tool waits" in capsys.readouterr().out


def test_analyze_plot(tmp_path, capsys):
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps(LLAMA_31_8B))
    trace = write_trace(tmp_path / "trace.jsonl")
    out = tmp_path / "idle.png"

    assert main(["analyze", trace, "--model", str(cfg), "--plot", str(out)]) == 0
    assert out.stat().st_size > 0
    assert f"saved {out}" in capsys.readouterr().out


@pytest.mark.parametrize(
    "extra,message",
    [
        (["--plot", "a.png"], "needs --model"),
        (["--plot", "a.gif", "--model", "m"], "must end in"),
        (["--plot", "missing/a.png", "--model", "m"], "no such directory"),
    ],
)
def test_analyze_plot_bad_args(extra, message, capsys):
    assert main(["analyze", "trace.jsonl", *extra]) == 1
    assert message in capsys.readouterr().err


def test_analyze_bad_gzip(tmp_path, capsys):
    path = tmp_path / "trace.jsonl.gz"
    path.write_text("x")
    assert main(["analyze", str(path)]) == 1
    assert "error:" in capsys.readouterr().err


def test_max_context_must_be_positive():
    with pytest.raises(SystemExit):
        main(["analyze", "t.jsonl", "--max-context", "0"])
