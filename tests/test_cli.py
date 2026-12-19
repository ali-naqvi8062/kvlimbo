import json

from kvlimbo.cli import fmt_bytes, main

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
