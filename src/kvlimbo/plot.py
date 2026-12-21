from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch
from matplotlib.path import Path as Outline
from matplotlib.ticker import PercentFormatter

from .analyze import IdleBucket

THEMES = {
    "light": {
        "surface": "#ffffff",
        "ink": "#191919",
        "muted": "#666666",
        "grid": "#e7e7e7",
        "axis": "#c2c2c2",
        "waits": "#257de0",
        "idle": "#f47230",
    },
    "dark": {
        "surface": "#191919",
        "ink": "#efefef",
        "muted": "#9c9c9c",
        "grid": "#303030",
        "axis": "#474747",
        "waits": "#338ced",
        "idle": "#e76624",
    },
}

STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"],
    "svg.hashsalt": "kvlimbo",
}

LONG_WAIT_S = 60
BAR_WIDTH = 0.3
BAR_GAP = 0.03


def bucket_label(b: IdleBucket) -> str:
    def edge(s: float) -> str:
        if s < 60:
            return f"{s:g}s"
        return f"{s / 60:g}m" if s < 3600 else f"{s / 3600:g}h"

    if b.max_s is None:
        return f"over {edge(b.min_s)}"
    return f"under {edge(b.max_s)}" if b.min_s == 0 else f"{edge(b.min_s)} to {edge(b.max_s)}"


def shares(buckets: list[IdleBucket]) -> tuple[list[float], list[float]]:
    """Percent of waits and percent of idle KV in each bucket."""
    count = sum(b.count for b in buckets)
    idle = sum(b.byte_seconds for b in buckets)
    return [100 * b.count / count for b in buckets], [100 * b.byte_seconds / idle for b in buckets]


def _percent(value: float) -> str:
    if 0 < value < 0.1:
        return "<0.1%"
    return f"{value:.1f}%" if value < 10 else f"{value:.0f}%"


def headline(buckets: list[IdleBucket]) -> str:
    waits, idle = shares(buckets)
    long = [i for i, b in enumerate(buckets) if b.min_s >= LONG_WAIT_S]
    return (
        f"{_percent(sum(waits[i] for i in long))} of tool waits last over a minute.\n"
        f"They hold {_percent(sum(idle[i] for i in long))} of the idle KV cache."
    )


def _draw_bar(ax, x: float, height: float, color: str) -> None:
    """A column with rounded top corners and a square base."""
    if height <= 0:
        return
    # corner radius in points, converted to data units on each axis
    origin = ax.transData.transform((0, 0))
    unit = ax.transData.transform((1, 1)) - origin
    radius = 3 * ax.figure.dpi / 72
    rx, ry = radius / unit[0], min(radius / unit[1], height)
    left, right = x - BAR_WIDTH / 2, x + BAR_WIDTH / 2
    points = [
        (Outline.MOVETO, (left, 0)),
        (Outline.LINETO, (left, height - ry)),
        (Outline.CURVE3, (left, height)),
        (Outline.CURVE3, (left + rx, height)),
        (Outline.LINETO, (right - rx, height)),
        (Outline.CURVE3, (right, height)),
        (Outline.CURVE3, (right, height - ry)),
        (Outline.LINETO, (right, 0)),
        (Outline.CLOSEPOLY, (left, 0)),
    ]
    codes, vertices = zip(*points)
    ax.add_patch(PathPatch(Outline(vertices, codes), facecolor=color, edgecolor="none", zorder=2))


def plot_idle_kv(buckets: list[IdleBucket], path: str | Path, note: str = "", theme: str = "light") -> None:
    """Save a chart of how often waits happen against how much idle KV they hold."""
    c = THEMES[theme]
    waits, idle = shares(buckets)
    top = max(waits + idle)

    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(10, 5.625), dpi=240, facecolor=c["surface"])
        ax = fig.add_axes((0.075, 0.235, 0.885, 0.475), facecolor=c["surface"])
        ax.set_xlim(-0.55, len(buckets) - 0.45)
        ax.set_ylim(0, top * 1.12)

        offset = (BAR_WIDTH + BAR_GAP) / 2
        for i, (w, k) in enumerate(zip(waits, idle)):
            _draw_bar(ax, i - offset, w, c["waits"])
            _draw_bar(ax, i + offset, k, c["idle"])
            for x, value, other in ((i - offset, w, k), (i + offset, k, w)):
                # label the taller one, and any bar too small to see
                if value <= 0 or 0.1 <= value < other:
                    continue
                ax.annotate(
                    _percent(value),
                    (x, value),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha="center",
                    color=c["ink"],
                    fontsize=12,
                    fontweight="semibold",
                    bbox={"facecolor": c["surface"], "edgecolor": "none", "pad": 1.5},
                )

        ax.set_xticks(range(len(buckets)), [bucket_label(b) for b in buckets])
        ax.set_xlabel("How long the wait lasted", color=c["muted"], fontsize=11, labelpad=8)
        ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
        ax.locator_params(axis="y", nbins=5)
        ax.grid(axis="y", color=c["grid"], linewidth=0.7, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, colors=c["muted"], labelsize=11)
        for side in ("top", "left", "right"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(c["axis"])

        fig.text(0.04, 0.94, headline(buckets), color=c["ink"], fontsize=19, fontweight="bold", va="top", linespacing=1.3)
        handles = [plt.Rectangle((0, 0), 1, 1, color=c[k]) for k in ("waits", "idle")]
        fig.legend(
            handles,
            ["Share of tool waits", "Share of idle KV cache (size x time)"],
            loc="upper left",
            bbox_to_anchor=(0.028, 0.805),
            ncols=2,
            frameon=False,
            labelcolor=c["muted"],
            fontsize=11.5,
            handlelength=0.9,
            handleheight=0.9,
            columnspacing=2,
        )
        fig.text(0.04, 0.035, note, color=c["muted"], fontsize=9, va="bottom", linespacing=1.4)

        metadata = {"Date": None} if Path(path).suffix == ".svg" else None
        fig.savefig(path, facecolor=c["surface"], metadata=metadata)
        plt.close(fig)
