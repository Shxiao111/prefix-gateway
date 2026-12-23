"""Compare consecutive requests of one conversation and locate where the prefix changed."""

import json
import os
from dataclasses import dataclass, field
from typing import Any, NamedTuple

from .spans import Block, children, split

MEANING_CHANGED = "MEANING_CHANGED"
# The same JSON in different text, or another `id` on a Responses item. Providers do not say whether this misses.
SAME_MEANING = "SAME_MEANING"


class Finding(NamedTuple):
    verdict: str
    path: str
    before: str
    after: str
    lost_tokens: int


@dataclass
class Request:
    body: str
    session: str = ""
    usage: dict | None = None
    model: str | None = field(init=False)
    instructions: str | None = field(init=False)  # Responses only
    blocks: list[Block] = field(init=False)
    messages: list[dict] = field(init=False)

    def __post_init__(self) -> None:
        body = json.loads(self.body)
        self.model = body.get("model")
        self.instructions = body.get("instructions")
        self.blocks = split(self.body)
        self.messages = [json.loads(b.raw) for b in self.blocks if b.path.startswith(("messages[", "input["))]


def compare(previous: list[Block], current: list[Block]) -> list[Finding]:
    """Return nothing if `current` extends or repeats `previous`, else the first divergence.

    A divergence without a change of meaning does not hide a later one: both are returned.
    """
    findings: list[Finding] = []
    for i, (old, new) in enumerate(zip(previous, current)):
        if old == new:
            continue
        lost = min(sum(b.tokens for b in previous[i:]), sum(b.tokens for b in current[i:]))
        if old.path != new.path:  # the tool list grew or shrank
            added = new.path.startswith("tools[")
            path = new.path if added else old.path
            before, after = ("(absent)", new.raw[:80]) if added else (old.raw[:80], "(absent)")
            findings.append(Finding(MEANING_CHANGED, path, before, after, lost))
            break
        before, after = _excerpt(old.raw, new.raw)
        was, now = json.loads(old.raw), json.loads(new.raw)
        if old.path.startswith("input["):
            was, now = ({k: v for k, v in item.items() if k != "id"} for item in (was, now))
        path = _value_diff(was, now, old.path)
        if path:
            findings.append(Finding(MEANING_CHANGED, path, before, after, lost))
            break
        if not findings:
            findings.append(Finding(SAME_MEANING, _text_diff(old.raw, new.raw, old.path), before, after, lost))
    return findings


def divergence(earlier: list[Request], current: Request) -> list[Finding]:
    """Compare `current` with the earlier request of its conversation that shares the longest prefix.

    Not always the latest one: a side request, such as a background summary, leaves the prefix it
    branched from cached, so the conversation can continue from there.
    """
    findings = compare(earlier[-1].blocks, current.blocks)
    if findings:
        closest = max(reversed(earlier), key=lambda r: _shared(r.blocks, current.blocks))  # latest on a tie
        findings = compare(closest.blocks, current.blocks)
    return findings


def _shared(a: list[Block], b: list[Block]) -> int:
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def _step(path: str, key: str | int) -> str:
    return f"{path}[{key}]" if isinstance(key, int) else f"{path}.{key}"


def _value_diff(old: Any, new: Any, path: str) -> str | None:
    """Path of the first unequal value. Types are compared too, because True == 1 in Python."""
    if type(old) is not type(new):
        return path
    if isinstance(old, dict):
        keys = [*old, *(k for k in new if k not in old)]
        missing = [k for k in keys if k not in old or k not in new]
    elif isinstance(old, list):
        keys = range(max(len(old), len(new)))
        missing = keys[min(len(old), len(new)) :]
    else:
        return None if old == new else path
    for key in keys:
        if key in missing:
            return _step(path, key)
        if found := _value_diff(old[key], new[key], _step(path, key)):
            return found
    return None


def _text_diff(old: str, new: str, path: str) -> str:
    """Path of the innermost JSON value whose text differs although the values are equal."""
    if old[0] in "{[":
        for (old_key, old_raw), (new_key, new_raw) in zip(children(old), children(new)):
            if old_key != new_key:
                return path  # key order
            if old_raw != new_raw:
                return _text_diff(old_raw, new_raw, _step(path, old_key))
    return path


def _excerpt(old: str, new: str) -> tuple[str, str]:
    at = len(os.path.commonprefix([old, new]))
    window = slice(max(0, at - 30), at + 50)
    return old[window], new[window]


def group(requests: list[Request]) -> list[list[Request]]:
    """Split a recording into conversations, keeping order within each."""
    threads: list[list[Request]] = []
    for request in requests:
        best = max(threads, key=lambda t: _affinity(t[-1], request), default=None)
        if best and _affinity(best[-1], request)[0] > (0 if request.session else 0.5):
            best.append(request)
        else:
            threads.append([request])
    return threads


def _affinity(previous: Request, current: Request) -> tuple[float, int]:
    """How likely `current` continues `previous`: shared share of messages, then equal blocks.

    A rewritten history must still match, or the rewrite would pass as a new conversation.
    shortcut: without a session header, a rewrite of half the messages looks like a new conversation
    """
    if previous.session != current.session:
        return 0, 0
    same_blocks = len(set(previous.blocks) & set(current.blocks))
    if not compare(previous.blocks, current.blocks):
        return 1, same_blocks
    if all(m.get("role") in ("system", "developer", "user") for m in current.messages):
        return 0, 0  # an opening request, such as a title or sub-agent call
    if all(a != b for a, b in zip(_agent(previous), _agent(current))):
        return 0, 0  # a helper that was given the same user message
    old, new = _contents(previous), _contents(current)
    return len(old & new) / max(len(old), 1), same_blocks


def _agent(request: Request) -> tuple[bool, list]:
    has_tools = any(b.path.startswith("tools[") for b in request.blocks)
    has_tools |= any(m.get("type") == "additional_tools" for m in request.messages)  # how Codex declares them
    system = [m for m in request.messages if m.get("role") in ("system", "developer")]
    return has_tools, [request.instructions, *system]


def _contents(request: Request) -> set[str]:
    # Unlabelled sessions of one agent share its system prompt, so that is no evidence there.
    return {
        json.dumps([m.get("role"), content], sort_keys=True)
        for m in request.messages
        if (content := m.get("content") or m.get("output"))
        and (request.session or m.get("role") not in ("system", "developer"))
    }
