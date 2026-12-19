import argparse
import sys

from .hub import get_config
from .kvsize import DTYPE_BYTES, kv_shape_from_config


def fmt_bytes(n: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB"):
        if n < 1024:
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TiB"


def cmd_kv_size(args: argparse.Namespace) -> int:
    shape = kv_shape_from_config(get_config(args.model))
    per_token = shape.bytes_per_token(args.dtype)

    print(f"{args.model}")
    print(f"  layers={shape.num_layers} kv_heads={shape.num_kv_heads} head_dim={shape.head_dim} dtype={args.dtype}")
    print(f"  per token: {fmt_bytes(per_token)}")
    for n in args.tokens:
        print(f"  {n:>9,} tokens: {fmt_bytes(per_token * n)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="kvlimbo")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("kv-size", help="KV cache size per token for a model")
    p.add_argument("model", help="hub repo id, model directory, or config.json")
    p.add_argument("--dtype", default="bfloat16", choices=sorted(DTYPE_BYTES))
    p.add_argument("--tokens", type=int, nargs="*", default=[8192, 32768, 131072])
    p.set_defaults(func=cmd_kv_size)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (PermissionError, FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
