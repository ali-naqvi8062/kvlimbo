import argparse
import sys
from dataclasses import replace
from pathlib import Path

from .analyze import IdleBucket, WaitStats, idle_kv, top_share, waits_by_kind, waits_by_tool
from .hub import get_config
from .kvsize import DTYPE_BYTES, kv_shape_from_config, max_context
from .tracelab import load_tracelab

KIND_LABELS = {"tool": "tool running", "question": "tool asking the user", "user": "next user message"}


def fmt_bytes(n: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB"):
        if n < 1024:
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TiB"


def fmt_duration(s: float) -> str:
    if s < 120:
        return f"{s:.2f}s" if s < 10 else f"{s:.0f}s"
    if s < 2 * 3600:
        return f"{s / 60:.1f}m"
    return f"{s / 3600:,.1f}h"


def print_waits(title: str, stats: list[WaitStats]) -> None:
    print(f"\n{title:<24}{'count':>9}{'p50':>9}{'p90':>9}{'p99':>9}{'total':>11}")
    for s in stats:
        times = "".join(f"{fmt_duration(t):>9}" for t in (s.p50_s, s.p90_s, s.p99_s))
        print(f"{s.name[:23]:<24}{s.count:>9,}{times}{fmt_duration(s.total_s):>11}")


def print_idle(buckets: list[IdleBucket]) -> None:
    gib_hours = [b.byte_seconds / 1024**3 / 3600 for b in buckets]
    count = sum(b.count for b in buckets)
    total = sum(gib_hours)
    print(f"{'wait':<24}{'count':>9}{'% waits':>9}{'GiB-hours':>12}{'% idle':>9}")
    for b, gh in zip(buckets, gib_hours):
        label = f"over {fmt_edge(b.min_s)}" if b.max_s is None else f"{fmt_edge(b.min_s)} to {fmt_edge(b.max_s)}"
        print(f"{label:<24}{b.count:>9,}{b.count / count:>9.1%}{gh:>12,.1f}{gh / total:>9.1%}")
    print(f"{'total':<24}{count:>9,}{'':>9}{total:>12,.1f}")


def fmt_edge(s: float) -> str:
    if s < 60:
        return f"{s}s"
    return f"{s // 60}m" if s < 3600 else f"{s // 3600}h"


def cmd_kv_size(args: argparse.Namespace) -> int:
    shape = kv_shape_from_config(get_config(args.model))
    per_token = shape.bytes_per_token(args.dtype)

    print(f"{args.model}")
    print(f"  layers={shape.num_layers} kv_heads={shape.num_kv_heads} head_dim={shape.head_dim} dtype={args.dtype}")
    print(f"  per token: {fmt_bytes(per_token)}")
    for n in args.tokens:
        print(f"  {n:>9,} tokens: {fmt_bytes(per_token * n)}")
    return 0


def positive_int(s: str) -> int:
    n = int(s)
    if n < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return n


def model_name(model: str) -> str:
    path = Path(model)
    return path.resolve().parent.name if path.is_file() else path.name


def check_plot_args(args: argparse.Namespace) -> None:
    """Fail before the slow part."""
    if not args.model:
        raise ValueError("--plot needs --model to size the cache")
    out = Path(args.plot)
    if out.suffix not in (".png", ".svg", ".pdf"):
        raise ValueError("--plot must end in .png, .svg or .pdf")
    if not out.parent.is_dir():
        raise FileNotFoundError(f"no such directory: {out.parent}")
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        raise ValueError('--plot needs matplotlib: pip install "kvlimbo[plot]"') from None


def cmd_analyze(args: argparse.Namespace) -> int:
    if args.plot:
        check_plot_args(args)
    # before the trace, which takes a while to load
    config = get_config(args.model) if args.model else None
    per_token = kv_shape_from_config(config).bytes_per_token(args.dtype) if config else None

    sessions = load_tracelab(args.trace)
    gaps = [g for s in sessions for g in s.gaps()]
    print(f"{len(sessions):,} sessions, {sum(len(s.steps) for s in sessions):,} steps")

    kinds = [replace(s, name=KIND_LABELS[s.name]) for s in waits_by_kind(gaps)]
    print_waits("waiting for", kinds)
    print_waits("tool", waits_by_tool(gaps)[: args.top])

    if config:
        limit = args.max_context or max_context(config)
        cap = f", context capped at {limit:,} tokens" if limit else ""
        print(f"\nKV cache idle while tools run: {args.model}, {args.dtype}{cap}")
        buckets = idle_kv(gaps, per_token, limit)
        if not any(b.byte_seconds for b in buckets):
            print("no tool waits")
            return 0
        print_idle(buckets)

        per_session = [sum(b.byte_seconds for b in idle_kv(s.gaps(), per_token, limit)) for s in sessions]
        print(f"the top 1% of sessions account for {top_share(per_session, 0.01):.0%}")

        if args.plot:
            from .plot import plot_idle_kv

            size = f"KV cache sized for {model_name(args.model)} ({args.dtype}"
            size += f", up to {limit:,} tokens)" if limit else ")"
            note = (
                f"{sum(b.count for b in buckets):,} tool waits in {len(sessions):,} coding agent sessions.\n"
                f"{size}, assuming it stays in memory for the whole wait.\n"
                "Data: TraceLab (CC BY 4.0). Chart: kvlimbo."
            )
            plot_idle_kv(buckets, args.plot, note, args.theme)
            print(f"saved {args.plot}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="kvlimbo")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("kv-size", help="KV cache size per token for a model")
    p.add_argument("model", help="hub repo id, model directory, or config.json")
    p.add_argument("--dtype", default="bfloat16", choices=sorted(DTYPE_BYTES))
    p.add_argument("--tokens", type=int, nargs="*", default=[8192, 32768, 131072])
    p.set_defaults(func=cmd_kv_size)

    p = sub.add_parser("analyze", help="how long agents wait between LLM calls in a trace")
    p.add_argument("trace", help="TraceLab JSONL file, gzipped or not")
    p.add_argument("--top", type=positive_int, default=10, help="number of tools to list")
    p.add_argument("--model", help="also size the idle KV cache for this model")
    p.add_argument("--dtype", default="bfloat16", choices=sorted(DTYPE_BYTES))
    p.add_argument("--max-context", type=positive_int, help="context cap in tokens (default: the model's limit)")
    p.add_argument("--plot", metavar="FILE", help="save a chart as .png, .svg or .pdf (needs --model)")
    p.add_argument("--theme", default="light", choices=["light", "dark"])
    p.set_defaults(func=cmd_analyze)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
