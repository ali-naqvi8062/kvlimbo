import json
import os
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

HF_URL = "https://huggingface.co/{repo}/resolve/{revision}/config.json"


def fetch_config(repo: str, revision: str = "main", token: str | None = None) -> dict:
    """Download config.json for a model on the Hugging Face hub."""
    token = token or os.environ.get("HF_TOKEN")
    req = urllib.request.Request(HF_URL.format(repo=urllib.parse.quote(repo), revision=revision))
    if token:
        req.add_header("Authorization", f"Bearer {token}")

    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            raise PermissionError(
                f"{repo} doesn't exist, or it's gated or private. For gated models, accept "
                "the license on huggingface.co and set HF_TOKEN."
            ) from e
        if e.code == 404:
            raise FileNotFoundError(f"no config.json for {repo}@{revision}") from e
        raise


def get_config(model: str) -> dict:
    """Accept a local config.json, a local model directory, or a hub repo id."""
    path = Path(model)
    if path.is_dir():
        path = path / "config.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return fetch_config(model)
