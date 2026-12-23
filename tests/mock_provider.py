"""A scripted Chat Completions and Responses provider with a simulated prefix cache.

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
    """`script[n]` answers a conversation that holds n model replies.

    A string is a text reply; a dict {"tool": name, "args": {...}} is a tool call. In the Responses
    API, args may be a string for a free-form tool.
    """

    def __init__(self, script: list, clock=time.time) -> None:
        self.script = script
        self.clock = clock
        self.expires: dict[str, float] = {}
        self.received: list[bytes] = []
        self.headers: list[dict] = []
        self.sent: list[bytes] = []
        chat = Route("/v1/chat/completions", self.complete, methods=["POST"])
        self.app = Starlette(routes=[chat, Route("/v1/responses", self.respond, methods=["POST"])])

    def choose(self, body: dict) -> str | dict:
        items = body.get("messages") or body["input"]
        turn = sum(m.get("role") == "assistant" or m.get("type") in ("function_call", "custom_tool_call") for m in items)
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

    async def respond(self, request: Request) -> Response:
        """The Responses API. Usage is always sent, as the real one does."""
        raw = await request.body()
        self.received.append(raw)
        self.headers.append(dict(request.headers))
        body = json.loads(raw)
        turn = len(self.received)
        reply = self.choose(body)
        if isinstance(reply, str):
            part = {"type": "output_text", "text": reply, "annotations": []}
            item = {"type": "message", "id": f"msg_{turn}", "role": "assistant", "content": [part]}
        elif isinstance(reply["args"], str):
            item = {"type": "custom_tool_call", "id": f"ctc_{turn}", "call_id": f"call_{turn}"}
            item |= {"name": reply["tool"], "input": reply["args"]}
        else:
            arguments = json.dumps(reply["args"], ensure_ascii=False)
            item = {"type": "function_call", "id": f"fc_{turn}", "call_id": f"call_{turn}"}
            item |= {"name": reply["tool"], "arguments": arguments}
        item["status"] = "completed"
        chat = self.usage(raw.decode(), estimate_tokens(json.dumps(reply, ensure_ascii=False)))
        usage = {
            "input_tokens": chat["prompt_tokens"],
            "input_tokens_details": chat.get("prompt_tokens_details")
            or {"cached_tokens": chat["prompt_cache_hit_tokens"]},
            "output_tokens": chat["completion_tokens"],
            "total_tokens": chat["total_tokens"],
        }
        head = {"id": f"resp_{turn}", "object": "response", "created_at": int(self.clock()), "model": body["model"]}
        done = head | {"status": "completed", "output": [item], "usage": usage}
        if not body.get("stream"):
            response = JSONResponse(done)
            self.sent.append(response.body)
            return response

        events = [
            {"type": "response.created", "response": head | {"status": "in_progress", "output": [], "usage": None}},
            {"type": "response.output_item.added", "output_index": 0, "item": item | {"status": "in_progress"}},
            {"type": "response.output_item.done", "output_index": 0, "item": item},
            {"type": "response.completed", "response": done},
        ]
        chunks = [f"event: {e['type']}\n".encode() + _sse(e | {"sequence_number": i}) for i, e in enumerate(events)]
        self.sent.append(b"".join(chunks))

        async def stream():
            for chunk in chunks:
                yield chunk

        return StreamingResponse(stream(), media_type="text/event-stream")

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
