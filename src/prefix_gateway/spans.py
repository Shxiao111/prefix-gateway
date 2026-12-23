"""Slice a Chat Completions body into blocks of its original JSON text."""

import json
import re
from collections.abc import Iterator
from typing import NamedTuple

# Settings that OpenAI documents as part of the cached prefix, under their Chat Completions names.
SETTINGS = ("model", "parallel_tool_calls", "response_format", "reasoning_effort", "verbosity")

_decode = json.JSONDecoder().raw_decode
_space = re.compile(r"[ \t\n\r]*").match


class Block(NamedTuple):
    path: str
    raw: str
    tokens: int


def estimate_tokens(text: str) -> int:
    # shortcut: 4 bytes per token, use the provider's tokenizer once absolute counts matter
    return -(-len(text.encode("utf-8", "surrogatepass")) // 4)


def children(raw: str) -> Iterator[tuple[str | int, str]]:
    """Yield (key or index, original text) for each child of the JSON object or array in `raw`."""
    pos = _space(raw, 0).end()
    is_object = raw[pos] == "{"
    pos = _space(raw, pos + 1).end()
    index = 0
    while raw[pos] not in "}]":
        key: str | int = index
        if is_object:
            key, pos = _decode(raw, pos)
            pos = _space(raw, _space(raw, pos).end() + 1).end()  # step over the colon
        _, end = _decode(raw, pos)
        yield key, raw[pos:end]
        index += 1
        pos = _space(raw, end).end()
        if raw[pos] == ",":
            pos = _space(raw, pos + 1).end()


def split(body: str) -> list[Block]:
    """Blocks in prefix order: settings, then tools, then messages. `body` must be valid JSON."""
    top = dict(children(body))
    blocks = [Block(name, top.get(name, "null"), 0) for name in SETTINGS]
    for name in ("tools", "messages"):
        raw = top.get(name, "null")
        if raw.startswith("["):
            blocks += [Block(f"{name}[{i}]", item, estimate_tokens(item)) for i, item in children(raw)]
    return blocks
