"""Print the G1 result table from the recordings that run.py left in .g1/work."""

from pathlib import Path

from prefix_gateway.cli import load
from prefix_gateway.cost import MODELS, lost_usd, read_usage, usage_usd
from prefix_gateway.ledger import divergence, group

WORK = Path(__file__).resolve().parents[2] / ".g1" / "work"

print(f"{'scenario':26}{'requests':>9}{'conversations':>15}{'input tokens':>14}{'avoidable':>11}{'of input cost':>15}")
for path in sorted(WORK.glob("*/recording.jsonl")):
    threads = group(load(path))
    tokens = lost = 0
    cost = extra = 0
    for thread in threads:
        for turn, request in enumerate(thread):
            model = MODELS[request.model]
            usage = read_usage(request.usage)._replace(output=0)
            tokens += usage.cached + usage.written + usage.uncached
            cost += usage_usd(model, usage)
            if turn:
                missed = max((f.lost_tokens for f in divergence(thread[:turn], request)), default=0)
                lost += missed
                extra += lost_usd(model, missed)
    requests = sum(map(len, threads))
    print(f"{path.parent.name:26}{requests:9}{len(threads):15}{tokens:14}{lost / tokens:11.1%}{extra / cost:15.0%}")
