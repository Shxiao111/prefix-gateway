"""Command line: `serve` records traffic, `check` fails when a recorded prefix changed."""

import argparse
import json
import sys
import time
from pathlib import Path

import uvicorn

from .cost import MODELS, lost_usd, read_usage
from .ledger import SAME_MEANING, Request, divergence, group
from .proxy import create_app


def load(path: Path) -> list[Request]:
    """Requests that reached a model, in send order."""
    with path.open(encoding="utf-8") as file:
        lines = [json.loads(line) for line in file if line.strip()]
    lines.sort(key=lambda line: line["ts"])
    return [Request(x["body"], x["session"], x["usage"]) for x in lines if x["status"] < 400]


def check(path: Path) -> bool:
    """Print a report for one recording. True if every prefix held."""
    threads = group(load(path))
    if not threads:
        raise ValueError(f"{path} holds no successful requests")  # an empty gate must not pass
    total = certain = possible = unexplained = findings_count = 0
    cached = prompt = 0
    for number, thread in enumerate(threads, 1):
        for turn, request in enumerate(thread, 1):
            total += sum(b.tokens for b in request.blocks)
            usage = read_usage(request.usage) if request.usage else None
            if usage:
                cached += usage.cached
                prompt += usage.cached + usage.written + usage.uncached
            if turn == 1:
                continue
            findings = divergence(thread[: turn - 1], request)
            if not findings and usage and not usage.cached:
                unexplained += 1
            model = MODELS.get(request.model)
            for f in findings:
                price = f"${lost_usd(model, f.lost_tokens):.6f}" if model else "price unknown"
                print(f"{path}: conversation {number}, turn {turn}: {f.verdict} at {f.path}")
                print(f"    before: {f.before!r}\n    after:  {f.after!r}")
                print(f"    up to ~{f.lost_tokens} tokens re-sent cold ({price})")
            findings_count += len(findings)
            certain += sum(f.lost_tokens for f in findings if f.verdict != SAME_MEANING)
            possible += max((f.lost_tokens for f in findings), default=0)

    print(f"{path}: {sum(map(len, threads))} requests, {len(threads)} conversation(s), {findings_count} finding(s)")
    if total:
        print(f"  avoidable miss rate: {certain / total:.1%} of ~{total} input tokens", end="")
        print(f" (up to {possible / total:.1%} if changes that keep the meaning also miss)" if possible > certain else "")
    if prompt:
        print(f"  provider reported {cached / prompt:.1%} of input tokens cached")
    if unexplained:
        print(f"  {unexplained} turn(s) kept the prefix but got no cache hit: expired, evicted or too short")
    return not findings_count


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="prefix-gateway", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve", help="run the recording proxy on 127.0.0.1")
    serve.add_argument("--upstream", required=True, help="provider origin, e.g. https://api.deepseek.com")
    serve.add_argument("--port", type=int, default=8787)
    serve.add_argument("--record", type=Path, help="JSONL file (default: recordings/<time>.jsonl)")
    checker = commands.add_parser("check", help="exit 1 if a recorded prefix changed")
    checker.add_argument("files", type=Path, nargs="+")
    args = parser.parse_args(argv)

    if args.command == "serve":
        if not args.upstream.startswith(("http://", "https://")):
            parser.error("--upstream must start with http:// or https://")
        recording = args.record or Path("recordings") / time.strftime("%Y%m%d-%H%M%S.jsonl")
        print(f"recording to {recording}; it will contain full prompts")
        app = create_app(args.upstream, recording)
        # The upstream's own Server and Date headers are relayed instead.
        uvicorn.run(app, host="127.0.0.1", port=args.port, server_header=False, date_header=False)
        return 0

    sys.stdout.reconfigure(errors="backslashreplace")  # Windows consoles cannot print every character
    try:
        results = [check(path) for path in args.files]
    except (OSError, ValueError, KeyError) as error:
        print(f"cannot read recording: {error!r}", file=sys.stderr)
        return 2
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
