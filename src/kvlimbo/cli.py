import argparse
import sys
from dataclasses import replace

from .analyze import WaitStats, waits_by_kind, waits_by_tool
from .hub import get_config
from .kvsize import DTYPE_BYTES, kv_shape_from_config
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


def cmd_kv_size(args: argparse.Namespace) -> int:
    shape = kv_shape_from_config(get_config(args.model))
    per_token = shape.bytes_per_token(args.dtype)

    print(f"{args.model}")
    print(f"  layers={shape.num_layers} kv_heads={shape.num_kv_heads} head_dim={shape.head_dim} dtype={args.dtype}")
    print(f"  per token: {fmt_bytes(per_token)}")
    for n in args.tokens:
        print(f"  {n:>9,} tokens: {fmt_bytes(per_token * n)}")
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    sessions = load_tracelab(args.trace)
    gaps = [g for s in sessions for g in s.gaps()]
    print(f"{len(sessions):,} sessions, {sum(len(s.steps) for s in sessions):,} steps")

    kinds = [replace(s, name=KIND_LABELS[s.name]) for s in waits_by_kind(gaps)]
    print_waits("waiting for", kinds)
    print_waits("tool", waits_by_tool(gaps)[: args.top])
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
    p.add_argument("--top", type=int, default=10, help="number of tools to list")
    p.set_defaults(func=cmd_analyze)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (PermissionError, FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
