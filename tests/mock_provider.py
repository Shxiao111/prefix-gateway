"""A scripted Chat Completions provider with a simulated prefix cache.

Documented rules (minimum length, lifetime, write price) come from prefix_gateway.cost.
Assumptions, until a real provider can be probed: the cache matches the original text exactly, at
message boundaries, and a request writes its whole prompt.
"""

import hashlib
import json
import time

from prefix_gateway.cost import MODELS
from prefix_gateway.spans import estimate_tokens, split
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

CHUNK = 12


class MockProvider:
    """`script[n]` answers a conversation that holds n assistant messages.

    A string is a text reply; a dict {"tool": name, "args": {...}} is a tool call.
    """

    def __init__(self, script: list, clock=time.time) -> None:
        self.script = script
        self.clock = clock
        self.expires: dict[str, float] = {}
        self.received: list[bytes] = []
        self.headers: list[dict] = []
        self.sent: list[bytes] = []
        self.app = Starlette(routes=[Route("/v1/chat/completions", self.complete, methods=["POST"])])

    def choose(self, body: dict) -> str | dict:
        turn = sum(m["role"] == "assistant" for m in body["messages"])
        return self.script[turn] if turn < len(self.script) else "done"

    def usage(self, body: str, output: int) -> dict:
        name = json.loads(body)["model"]
        model = MODELS[name]
        now = self.clock()
        digest = hashlib.sha256()
        total = cached = 0
        prefixes = []
        for block in split(body):
            digest.update(f"{block.path}={block.raw}\0".encode())
            total += block.tokens
            prefixes.append(digest.hexdigest())
            if total >= model.min_tokens and self.expires.get(prefixes[-1], 0) > now:
                cached = total
        cacheable = total >= model.min_tokens
        if cacheable:
            self.expires.update(dict.fromkeys(prefixes, now + model.ttl_s))

        usage = {"prompt_tokens": total, "completion_tokens": output, "total_tokens": total + output}
        if name.startswith("deepseek"):
            usage |= {"prompt_cache_hit_tokens": cached, "prompt_cache_miss_tokens": total - cached}
        else:
            written = total - cached if cacheable else 0
            usage["prompt_tokens_details"] = {"cached_tokens": cached, "cache_write_tokens": written}
        return usage

    async def complete(self, request: Request) -> Response:
        raw = await request.body()
        self.received.append(raw)
        self.headers.append(dict(request.headers))
        body = json.loads(raw)
        turn = len(self.received)
        reply = self.choose(body)
        if isinstance(reply, str):
            message = {"role": "assistant", "content": reply}
            finish = "stop"
        else:
            call = {"name": reply["tool"], "arguments": json.dumps(reply["args"], ensure_ascii=False)}
            tool_calls = [{"id": f"call_{turn}", "type": "function", "function": call}]
            message = {"role": "assistant", "content": None, "tool_calls": tool_calls}
            finish = "tool_calls"
        usage = self.usage(raw.decode(), estimate_tokens(json.dumps(reply, ensure_ascii=False)))
        head = {"id": f"chatcmpl-{len(self.received)}", "created": int(self.clock()), "model": body["model"]}

        if not body.get("stream"):
            choice = {"index": 0, "message": message, "finish_reason": finish}
            response = JSONResponse(head | {"object": "chat.completion", "choices": [choice], "usage": usage})
            self.sent.append(response.body)
            return response

        chunks = [_event(head, delta, None) for delta in _deltas(message)] + [_event(head, {}, finish)]
        if (body.get("stream_options") or {}).get("include_usage"):
            chunks.append(_sse(head | {"object": "chat.completion.chunk", "choices": [], "usage": usage}))
        chunks.append(b"data: [DONE]\n\n")
        self.sent.append(b"".join(chunks))

        async def stream():
            for chunk in chunks:
                yield chunk

        return StreamingResponse(stream(), media_type="text/event-stream")


def _deltas(message: dict) -> list[dict]:
    if message["content"] is not None:
        text = message["content"]
        pieces = [{"content": text[i : i + CHUNK]} for i in range(0, len(text), CHUNK)]
        return [{"role": "assistant", "content": ""}, *pieces]
    call = message["tool_calls"][0]
    arguments = call["function"]["arguments"]
    opening = {"index": 0} | call | {"function": call["function"] | {"arguments": ""}}
    pieces = [
        {"tool_calls": [{"index": 0, "function": {"arguments": arguments[i : i + CHUNK]}}]}
        for i in range(0, len(arguments), CHUNK)
    ]
    return [{"role": "assistant", "content": None, "tool_calls": [opening]}, *pieces]


def _event(head: dict, delta: dict, finish: str | None) -> bytes:
    choice = {"index": 0, "delta": delta, "finish_reason": finish}
    return _sse(head | {"object": "chat.completion.chunk", "choices": [choice], "usage": None})


def _sse(data: dict) -> bytes:
    return b"data: " + json.dumps(data, ensure_ascii=False).encode() + b"\n\n"
