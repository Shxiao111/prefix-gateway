"""R1: which small changes to a prompt prefix make a real provider miss its cache?

Each group opens with a random id and sends three requests: the original, the same bytes again, and the
original with one change. The second must hit, or the group is void. The cached tokens of the third are
the answer. Without --run it only prints the plan. The API key is read from the environment, never from
the command line, so that it stays out of the shell history.
Usage: uv run python experiments/r1/probe.py {openai-responses,openai-chat,deepseek} [--run]
"""

import argparse
import copy
import json
import os
import sys
import uuid
from collections.abc import Callable
from pathlib import Path
from time import sleep, strftime
from typing import NamedTuple

import httpx
from prefix_gateway.cost import MODELS, Usage, read_usage, usage_usd
from prefix_gateway.proxy import find_usage
from prefix_gateway.spans import estimate_tokens

OUTPUT_CAP = 16  # tokens; the reply does not matter
GUIDE = "The guide explains how each part of the service works and when to change it.\n" * 200
PRICE_NOTE = "prices read 2026-12-23, check them again; DeepSeek doubles them at peak hours"


class Provider(NamedTuple):
    base_url: str
    key_name: str
    path: str
    output_cap: str  # this API's name for the limit on output tokens
    model: str


PROVIDERS = {
    "openai-responses": Provider(
        "https://api.openai.com/v1", "OPENAI_API_KEY", "/responses", "max_output_tokens", "gpt-6-luna"),
    "openai-chat": Provider(
        "https://api.openai.com/v1", "OPENAI_API_KEY", "/chat/completions", "max_completion_tokens", "gpt-6-luna"),
    "deepseek": Provider(
        "https://api.deepseek.com", "DEEPSEEK_API_KEY", "/chat/completions", "max_tokens", "deepseek-flash"),
}  # fmt: skip


class Change(NamedTuple):
    what: str
    before: dict  # settings the original request carries
    apply: Callable[[dict], str]  # a copy of the original body -> text of the changed request


class Failed(Exception):
    """This request gave no answer, but another group may."""


class Stop(Failed):
    """No later request may be sent, or none could succeed."""


def dump(body: dict, **style) -> str:
    return json.dumps(body, ensure_ascii=False, **style)


def original(provider: Provider, model: str) -> dict:
    """A request no cache has seen. What the changes touch comes before the long text, so a miss keeps little."""
    unique = uuid.uuid4().hex
    properties = {
        "path": {"type": "string", "description": "文件路径"},
        "limit": {"type": "integer", "description": "最多行数"},
    }
    parameters = {"type": "object", "properties": properties, "required": ["path", "limit"]}
    parameters["additionalProperties"] = False
    function = {"name": "read_file", "description": f"{unique} Read a file. 读取文件。", "parameters": parameters}
    system = {"role": "system", "content": f"{unique} You are a careful assistant. 回答要简短。"}
    question = {"role": "user", "content": GUIDE + 'Reply with only this JSON: {"ok": true}'}
    if provider.path == "/responses":
        call = {"type": "function_call", "id": f"fc_{unique}", "call_id": "call_1", "name": "read_file"}
        call["arguments"] = '{"path": "guide.md", "limit": 9}'
        result = {"type": "function_call_output", "call_id": "call_1", "output": "See below."}
        body = {"input": [system, call, result, question], "tools": [{"type": "function"} | function], "store": False}
    else:
        body = {"messages": [system, question], "tools": [{"type": "function", "function": function}]}
    return {"model": model} | body | {provider.output_cap: OUTPUT_CAP}


def _items(body: dict) -> list[dict]:
    return body.get("messages") or body["input"]


def _reversed(value):
    return {k: _reversed(v) for k, v in reversed(value.items())} if isinstance(value, dict) else value


def _edit_text(body: dict) -> str:
    system = _items(body)[0]
    system["content"] = system["content"].replace("careful", "patient")
    return dump(body)


def _reverse_tool_keys(body: dict) -> str:
    function = body["tools"][0].get("function", body["tools"][0])
    function["parameters"] = _reversed(function["parameters"])
    return dump(body)


def _reverse_message_keys(body: dict) -> str:
    _items(body)[:] = [_reversed(item) for item in _items(body)]
    return dump(body)


def _new_item_id(body: dict) -> str:
    _items(body)[1]["id"] = f"fc_{uuid.uuid4().hex}"
    return dump(body)


def _setting(what: str, before: dict, after: dict) -> Change:
    return Change(what, before, lambda body: dump(body | after))


def changes(provider: Provider, expiry_wait: float | None) -> dict[str, Change]:
    """In order of priority, after the control."""
    responses = provider.path == "/responses"
    found = {
        "text": Change("对照：system 里换一个词，应当 MISS", {}, _edit_text),
        "tool_key_order": Change("工具参数定义的键序颠倒", {}, _reverse_tool_keys),
        "message_key_order": Change("每条消息的键序颠倒", {}, _reverse_message_keys),
        "unicode_escape": Change("非 ASCII 字符写成 `\\uXXXX`", {}, json.dumps),
    }
    if responses:
        found["item_id"] = Change("历史里工具调用条目换一个 `id`", {}, _new_item_id)
    found["whitespace"] = Change("去掉 JSON 里的空格", {}, lambda body: dump(body, separators=(",", ":")))
    found["parallel_tool_calls"] = _setting(
        "`parallel_tool_calls`：true → false", {"parallel_tool_calls": True}, {"parallel_tool_calls": False}
    )
    text, as_json = {"type": "text"}, {"type": "json_object"}
    if responses:
        output_format = {"text": {"format": text}}, {"text": {"format": as_json}}
        effort = {"reasoning": {"effort": "low"}}, {"reasoning": {"effort": "medium"}}
        verbosity = {"text": {"verbosity": "low"}}, {"text": {"verbosity": "high"}}
    else:
        output_format = {"response_format": text}, {"response_format": as_json}
        effort = {"reasoning_effort": "low"}, {"reasoning_effort": "medium"}
        verbosity = {"verbosity": "low"}, {"verbosity": "high"}
    found["output_format"] = _setting("输出格式：text → json_object", *output_format)
    found["reasoning_effort"] = _setting("推理强度：low → medium", *effort)
    found["verbosity"] = _setting("详细程度：low → high", *verbosity)
    if expiry_wait is not None:
        found["expiry"] = Change(f"内容不变，隔 {expiry_wait:g} 秒再发", {}, dump)
    return found


class Sender:
    def __init__(self, client: httpx.Client, path: str, key: str, token_limit: int) -> None:
        self.client, self.path, self.key, self.token_limit = client, path, key, token_limit
        self.used = 0

    def send(self, text: str) -> dict:
        """The usage object of the reply."""
        expected = estimate_tokens(text) + OUTPUT_CAP
        if self.used + expected > self.token_limit:
            raise Stop(f"--token-limit {self.token_limit} reached after {self.used} tokens")
        self.used += expected  # stays counted if no usage comes back, because it may still be billed
        try:
            reply = self.client.post(self.path, content=text.encode())
        except httpx.RequestError as error:
            raise Failed(f"no reply: {type(error).__name__}") from error
        if not reply.is_success:
            self.used -= expected
            message = " ".join(reply.text.replace(self.key, "***").split())[:300]
            # Wrong key, no balance, no access, wrong address or model: the next request would fail too.
            raise (Stop if reply.status_code in (401, 402, 403, 404) else Failed)(f"HTTP {reply.status_code}: {message}")
        usage = find_usage(reply.content)
        if not usage:
            raise Failed("the reply has no usage")
        self.used += sum(read_usage(usage)) - expected
        return usage


def _prompt(usage: Usage) -> int:
    return usage.cached + usage.written + usage.uncached


def judge(first: Usage, control: Usage, changed: Usage) -> tuple[str, str]:
    """(verdict, why the group is void)."""
    if first.cached > 0.1 * _prompt(first):
        return "VOID", "the first request was already cached"
    if control.cached < 0.5 * _prompt(control) or not control.cached:
        return "VOID", "the identical request did not hit"
    share = changed.cached / control.cached
    return "HIT" if share >= 0.9 else "MISS" if share <= 0.1 else "PARTIAL", ""


def overall(groups: list[dict]) -> str:
    found = {g["verdict"] for g in groups} - {"VOID"}
    return "NO_DATA" if not found else found.pop() if len(found) == 1 else "MIXED"


def markdown(report: dict) -> str:
    cost = f"${report['usd']:.4f}" if report["usd"] is not None else "价格未知"
    lines = [
        f"# R1 探测结果：{report['provider']}，{report['model']}",
        "",
        f"{report['started']}，`{report['base_url']}`。每组 3 个请求，间隔 {report['wait_s']:g} 秒。"
        f"用量约 {report['tokens']} token，{cost}（价格查于 2026-12-23，DeepSeek 高峰价翻倍，引用前请核对）。",
        "",
    ]
    if report["stopped"]:
        lines += [f"**没有跑完：** {report['stopped']}", ""]
    control = report["changes"].get("text", {}).get("verdict", "NO_DATA")
    if control != "MISS":
        lines += [f"**对照项 `text` 的结论是 {control}，不是 MISS，因此下面的 HIT 不可信。**", ""]
    lines += ["| 改动 | 说明 | 结论 | 有效组 | 命中 token（首次 / 相同 / 改动后） |", "|---|---|---|---|---|"]
    void = []
    for name, change in report["changes"].items():
        valid = [g for g in change["groups"] if g["verdict"] != "VOID"]
        cached = "；".join(" / ".join(str(read_usage(u).cached) for u in g["usage"]) for g in valid) or "无"
        share = f"{len(valid)}/{len(change['groups'])}"
        lines.append(f"| `{name}` | {change['what']} | {change['verdict']} | {share} | {cached} |")
        void += [f"- `{name}`：{g['reason']}" for g in change["groups"] if g["verdict"] == "VOID"]
    lines += [
        "",
        "- `HIT`：改动后仍命中（不少于相同请求的 90%），不影响缓存。",
        "- `MISS`：命中不超过相同请求的 10%，会让缓存失效。",
        "- `PARTIAL` 介于两者之间，`MIXED` 是各组不一致，`NO_DATA` 是没有有效组，都不能下结论。",
    ]
    if void:
        lines += ["", "作废的组：", "", *void]
    return "\n".join(lines) + "\n"


def save(report: dict, stem: Path) -> None:
    for change in report["changes"].values():
        change["verdict"] = overall(change["groups"])
    stem.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    stem.with_suffix(".md").write_text(markdown(report), encoding="utf-8")


def run(args: argparse.Namespace, provider: Provider, plan: dict[str, Change], key: str) -> bool:
    """Send everything, saving after each group. True if every change got an answer."""
    prices = MODELS.get(args.model)
    report = {
        "started": strftime("%Y-%m-%d %H:%M:%S"), "provider": args.provider, "base_url": args.base_url,
        "model": args.model, "wait_s": args.wait, "tokens": 0, "usd": 0.0 if prices else None,
        "stopped": "interrupted",
        "changes": {name: {"what": change.what, "groups": []} for name, change in plan.items()},
    }  # fmt: skip
    stem = args.out / f"{strftime('%Y%m%d-%H%M%S')}-{args.provider}"
    args.out.mkdir(parents=True, exist_ok=True)
    save(report, stem)  # an unwritable folder must fail before anything is billed
    print(f"writing {stem}.json and .md")
    headers = {"authorization": f"Bearer {key}", "content-type": "application/json"}
    # A local server must not be reached through a system proxy.
    direct = {f"all://{host}": None for host in ("127.0.0.1", "localhost", "[::1]")}
    with httpx.Client(base_url=args.base_url, headers=headers, timeout=120, mounts=direct) as client:
        sender = Sender(client, provider.path, key, args.token_limit)
        for name, number in [(name, n) for name in plan for n in range(1, args.groups + 1)]:
            change = plan[name]
            body = original(provider, args.model) | change.before
            same, changed = dump(body), change.apply(copy.deepcopy(body))
            last_wait = args.expiry_wait if name == "expiry" else args.wait
            group = {"verdict": "VOID", "reason": "", "usage": []}
            report["changes"][name]["groups"].append(group)
            stopped = None
            try:
                for pause, text in ((0, same), (args.wait, same), (last_wait, changed)):
                    sleep(pause)
                    group["usage"].append(sender.send(text))
                group["verdict"], group["reason"] = judge(*map(read_usage, group["usage"]))
            except Failed as error:
                group["reason"] = str(error)
                stopped = str(error) if isinstance(error, Stop) else None
            if prices:
                report["usd"] += float(sum(usage_usd(prices, read_usage(u)) for u in group["usage"]))
            report["tokens"] = sender.used
            cached = [read_usage(u).cached for u in group["usage"]]
            print(f"{name} {number}/{args.groups}: {group['verdict']} cached {cached} {group['reason']}", flush=True)
            if stopped:
                report["stopped"] = stopped
                break
            save(report, stem)
        else:
            report["stopped"] = None
    save(report, stem)
    print(f"used about {sender.used} tokens" + (f", ${report['usd']:.4f}" if prices else ""))
    return not report["stopped"] and all(c["verdict"] != "NO_DATA" for c in report["changes"].values())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("provider", choices=PROVIDERS)
    parser.add_argument("--run", action="store_true", help="really send the requests; this costs money")
    parser.add_argument("--base-url", help="another server with the same API, including /v1 if it needs one")
    parser.add_argument("--model")
    parser.add_argument("--only", nargs="+", metavar="CHANGE", help="test only these changes")
    parser.add_argument("--groups", type=int, default=3, help="repeats of each change (default: 3)")
    parser.add_argument("--wait", type=float, default=5, help="seconds between requests of a group (default: 5)")
    parser.add_argument("--expiry-wait", type=float, metavar="SECONDS",
                        help="add the change `expiry`: the same request again after this long")  # fmt: skip
    parser.add_argument("--token-limit", type=int, default=500_000, help="never use more (default: 500000)")
    parser.add_argument("--out", type=Path, default=Path("recordings/r1"), help="folder (default: recordings/r1)")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(errors="backslashreplace")  # Windows consoles cannot print every character

    provider = PROVIDERS[args.provider]
    args.base_url = args.base_url or provider.base_url
    args.model = args.model or provider.model
    if not args.base_url.startswith(("http://", "https://")):
        parser.error("--base-url must start with http:// or https://")
    if args.groups < 1 or args.wait < 0 or (args.expiry_wait or 0) < 0:
        parser.error("--groups must be at least 1, and waits cannot be negative")
    plan = changes(provider, args.expiry_wait)
    if unknown := set(args.only or ()) - plan.keys():
        parser.error(f"unknown change {', '.join(sorted(unknown))}; {args.provider} has: {', '.join(plan)}")
    plan = {name: change for name, change in plan.items() if not args.only or name in args.only}

    requests = len(plan) * args.groups * 3
    tokens = requests * estimate_tokens(dump(original(provider, args.model)))
    output = requests * OUTPUT_CAP
    waits = args.groups * (2 * args.wait * len(plan) + ("expiry" in plan) * ((args.expiry_wait or 0) - args.wait))
    print(f"{args.provider}, model {args.model}, {args.base_url}")
    print(f"changes: {', '.join(plan)}")
    print(f"{len(plan)} changes x {args.groups} groups x 3 = {requests} requests, {waits / 60:.0f} min of waiting")
    print(f"about {tokens} input and at most {output} output tokens, limit {args.token_limit}")
    if prices := MODELS.get(args.model):
        most = usage_usd(prices._replace(miss=max(prices.miss, prices.write)), Usage(0, 0, tokens, output))
        print(f"about ${most:.4f} if nothing is cached ({PRICE_NOTE})")
    else:
        print("price unknown for this model")
    if tokens + output > args.token_limit:
        print("the plan is over --token-limit: use --only, fewer --groups or a higher limit", file=sys.stderr)
        return 2
    if not args.run:
        print("dry run, nothing was sent; add --run to send")
        return 0
    key = os.environ.get(provider.key_name)
    if not key:
        print(f"{provider.key_name} is not set, nothing was sent", file=sys.stderr)
        return 2
    return 0 if run(args, provider, plan, key) else 1


if __name__ == "__main__":
    sys.exit(main())
