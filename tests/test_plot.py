import pytest

from kvlimbo.analyze import IdleBucket
from kvlimbo.plot import bucket_label, headline, plot_idle_kv, shares

BUCKETS = [
    IdleBucket(0, 1, 90, 10.0),
    IdleBucket(1, 60, 6, 10.0),
    IdleBucket(60, 3600, 3, 30.0),
    IdleBucket(3600, None, 1, 50.0),
]


def test_shares():
    waits, idle = shares(BUCKETS)
    assert waits == [90, 6, 3, 1]
    assert idle == [10, 10, 30, 50]


def test_headline():
    assert headline(BUCKETS) == (
        "4.0% of tool waits last over a minute.\nThey hold 80% of the idle KV cache."
    )


def test_tiny_share_is_not_shown_as_zero():
    buckets = [IdleBucket(0, 60, 9999, 1.0), IdleBucket(60, None, 1, 1.0)]
    assert headline(buckets).startswith("<0.1% of tool waits")


def test_bucket_labels():
    assert [bucket_label(b) for b in BUCKETS] == ["under 1s", "1s to 1m", "1m to 1h", "over 1h"]


@pytest.mark.parametrize("theme", ["light", "dark"])
@pytest.mark.parametrize("name,magic", [("c.png", b"\x89PNG"), ("c.svg", b"<?xml")])
def test_plot_writes_file(tmp_path, theme, name, magic):
    path = tmp_path / name
    plot_idle_kv(BUCKETS, path, note="a note", theme=theme)
    assert path.read_bytes().startswith(magic)


def test_plot_with_empty_bucket(tmp_path):
    path = tmp_path / "c.png"
    plot_idle_kv([IdleBucket(0, 60, 5, 1.0), IdleBucket(60, None, 0, 0.0)], path)
    assert path.stat().st_size > 0
