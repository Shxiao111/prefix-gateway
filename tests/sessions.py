"""Scripted agent sessions. Run this file to regenerate fixtures/sessions."""

import copy
import json
from pathlib import Path

MODEL = "deepseek-v4-pro"
SCRIPT = [
    {"tool": "read_file", "args": {"path": "src/日期.py", "limit": 200}},
    {"tool": "run_tests", "args": {"target": "tests/test_dates.py"}},
    {"tool": "edit_file", "args": {"path": "src/日期.py", "text": 'return "%Y-%m-%d"\n'}},
    {"tool": "run_tests", "args": {"target": "tests/test_dates.py"}},
    "Fixed: the format string used %y instead of %Y.",
]
RESULTS = ["def fmt(d):\n    return d.strftime('%y-%m-%d')\n" * 8, "1 failed: expected 2026 ≠ 26\n" * 6, "ok", "1 passed"]


def _tool(name: str, description: str, properties: dict) -> dict:
    parameters = {"type": "object", "properties": properties, "required": list(properties)}
    return {"type": "function", "function": {"name": name, "description": description, "parameters": parameters}}


TOOLS = [
    _tool("read_file", "Read a file.", {"path": {"type": "string"}, "limit": {"type": "integer"}}),
    _tool("run_tests", "Run the tests.", {"target": {"type": "string"}}),
    _tool("edit_file", "Replace a file.", {"path": {"type": "string"}, "text": {"type": "string"}}),
    _tool("search", "Search the code.", {"query": {"type": "string"}, "mode": {"enum": ["text", "regex"]}}),
]


def clean_session() -> list[dict]:
    """Request bodies of one append-only conversation, one per turn."""
    messages = [
        {"role": "system", "content": "You are a careful coding agent. " * 20},
        {"role": "user", "content": "修复日期格式：tests/test_dates.py fails."},
    ]
    bodies = []
    for turn, reply in enumerate(SCRIPT):
        body = {"model": MODEL, "messages": messages, "tools": TOOLS, "stream": True}
        bodies.append(copy.deepcopy(body | {"stream_options": {"include_usage": True}}))
        if isinstance(reply, dict):
            call = {"name": reply["tool"], "arguments": json.dumps(reply["args"], ensure_ascii=False)}
            tool_calls = [{"id": f"call_{turn}", "type": "function", "function": call}]
            messages.append({"role": "assistant", "content": None, "tool_calls": tool_calls})
            messages.append({"role": "tool", "tool_call_id": f"call_{turn}", "content": RESULTS[turn]})
    return bodies


def as_responses(body: dict) -> dict:
    """The same request in the Responses API."""
    system, *messages = body["messages"]
    items = []
    for m in messages:
        if m["role"] == "tool":
            items.append({"type": "function_call_output", "call_id": m["tool_call_id"], "output": m["content"]})
        elif m["role"] == "assistant":
            call = m["tool_calls"][0]
            items.append({"type": "function_call", "call_id": call["id"]} | call["function"])
        else:
            items.append(m)
    tools = [{"type": "function"} | t["function"] for t in body["tools"]]
    settings = {"reasoning": {"effort": "low", "summary": "auto"}, "text": {"verbosity": "low"}}
    return {"model": "gpt-6.1-terra", "instructions": system["content"], "input": items, "tools": tools} | settings


def dump(body: dict) -> str:
    return json.dumps(body, ensure_ascii=False)


def record(bodies: list[str], session: str = "") -> str:
    """Bodies as the text of a gateway recording."""
    line = {"session": session, "status": 200, "complete": True, "usage": None}
    return "".join(json.dumps({"ts": i} | line | {"body": body}) + "\n" for i, body in enumerate(bodies))


if __name__ == "__main__":
    folder = Path(__file__).parent.parent / "fixtures" / "sessions"
    folder.mkdir(parents=True, exist_ok=True)
    session = clean_session()
    (folder / "clean.jsonl").write_text(record([dump(b) for b in session]), encoding="utf-8", newline="\n")
    for minute, request in enumerate(session):
        request["messages"][0]["content"] += f"Current time: 2026-12-23 10:{minute:02}"
    (folder / "timestamp_in_system.jsonl").write_text(
        record([dump(b) for b in session]), encoding="utf-8", newline="\n"
    )
