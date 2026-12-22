import io
import json
import urllib.error

import pytest

from kvlimbo import hub

CONFIG = {"num_hidden_layers": 32, "num_attention_heads": 32, "hidden_size": 4096}


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


def test_fetch_sends_token(monkeypatch):
    seen = {}

    def fake_urlopen(req, timeout):
        seen["url"] = req.full_url
        seen["auth"] = req.get_header("Authorization")
        return FakeResponse(json.dumps(CONFIG).encode())

    monkeypatch.setattr(hub.urllib.request, "urlopen", fake_urlopen)
    assert hub.fetch_config("org/model", token="abc") == CONFIG
    assert seen["url"] == "https://huggingface.co/org/model/resolve/main/config.json"
    assert seen["auth"] == "Bearer abc"


@pytest.mark.parametrize("code,exc", [(401, PermissionError), (403, PermissionError), (404, FileNotFoundError)])
def test_fetch_errors(monkeypatch, code, exc):
    def fake_urlopen(req, timeout):
        raise urllib.error.HTTPError(req.full_url, code, "", {}, None)

    monkeypatch.setattr(hub.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    with pytest.raises(exc):
        hub.fetch_config("org/model")


def test_get_config_local(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(CONFIG))
    assert hub.get_config(str(tmp_path)) == CONFIG
    assert hub.get_config(str(tmp_path / "config.json")) == CONFIG


def test_repo_name_is_quoted(monkeypatch):
    def fake_urlopen(req, timeout):
        assert " " not in req.full_url
        return FakeResponse(json.dumps(CONFIG).encode())

    monkeypatch.setattr(hub.urllib.request, "urlopen", fake_urlopen)
    assert hub.fetch_config("bad name") == CONFIG
