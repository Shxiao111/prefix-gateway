"""M2: traffic passes through unchanged, and recordings hold no credentials."""

import json
import threading
import time

import anyio
import httpx
import pytest
from mock_provider import MockProvider
from prefix_gateway.cost import read_usage
from prefix_gateway.proxy import create_app
from prefix_gateway.spans import split
from sessions import SCRIPT, as_responses, clean_session, dump
from starlette.applications import Starlette
from starlette.responses import StreamingResponse
from starlette.routing import Route

KEY = "sk-secret-value"


@pytest.fixture
def client():
    with httpx.Client(trust_env=False, headers={"authorization": f"Bearer {KEY}"}) as client:
        yield client


def lines(recording):
    return [json.loads(line) for line in recording.read_text(encoding="utf-8").splitlines()]


def variants() -> list[bytes]:
    """Every scripted turn, streamed and not, in several legal spellings of the same JSON."""
    bodies = []
    for request in clean_session():
        for stream in (True, False):
            value = request | {"stream": stream}
            bodies.append(dump(value).encode())
            bodies.append(json.dumps(value, indent=2).encode())
            bodies.append(json.dumps(value, separators=(",", ":"), sort_keys=True).encode())
    return bodies


def test_bytes_are_identical_in_both_directions(running, client, tmp_path):
    provider = MockProvider(SCRIPT)
    recording = tmp_path / "new" / "run.jsonl"
    bodies = variants()
    with running(provider.app) as upstream, running(create_app(upstream, recording)) as gateway:
        replies = [client.post(f"{gateway}/v1/chat/completions?trace=a%20b", content=b) for b in bodies]

    assert all(r.status_code == 200 for r in replies)
    assert provider.received == bodies
    assert [r.content for r in replies] == provider.sent
    recorded = lines(recording)
    assert [r["body"].encode() for r in recorded] == bodies
    assert all(r["complete"] and r["usage"]["prompt_tokens"] for r in recorded)


@pytest.mark.parametrize("stream", [True, False])
def test_responses_api_passes_through_and_records_usage(running, client, tmp_path, stream):
    provider = MockProvider(SCRIPT)
    recording = tmp_path / "run.jsonl"
    bodies = [dump(as_responses(b) | {"stream": stream}).encode() for b in clean_session()]
    with running(provider.app) as upstream, running(create_app(upstream, recording)) as gateway:
        replies = [client.post(f"{gateway}/v1/responses", content=b) for b in bodies]

    assert provider.received == bodies
    assert [r.content for r in replies] == provider.sent
    recorded = [read_usage(r["usage"]) for r in lines(recording)]
    assert recorded[0].cached == 0 and recorded[0].output > 0
    # A shorter prompt than the 1,024-token minimum is never cached, so only totals are certain here.
    totals = [sum(block.tokens for block in split(b.decode())) for b in bodies]
    assert [u.cached + u.written + u.uncached for u in recorded] == totals


def test_credentials_reach_the_upstream_but_not_the_recording(running, client, tmp_path):
    provider = MockProvider(["hi"])
    recording = tmp_path / "run.jsonl"
    with running(provider.app) as upstream, running(create_app(upstream, recording)) as gateway:
        headers = {"x-gateway-session": "s1"}
        client.post(f"{gateway}/v1/chat/completions", content=dump(clean_session()[0]), headers=headers)

    assert provider.headers[0]["authorization"] == f"Bearer {KEY}"
    assert "x-gateway-session" not in provider.headers[0]
    assert lines(recording)[0]["session"] == "s1"
    assert KEY not in recording.read_text(encoding="utf-8")


def test_missing_usage_is_unknown_and_the_request_is_not_altered(running, client, tmp_path):
    provider = MockProvider(["hi"])
    recording = tmp_path / "run.jsonl"
    body = {k: v for k, v in clean_session()[0].items() if k != "stream_options"}
    with running(provider.app) as upstream, running(create_app(upstream, recording)) as gateway:
        client.post(f"{gateway}/v1/chat/completions", content=dump(body))

    assert provider.received == [dump(body).encode()]
    assert lines(recording)[0]["usage"] is None


def test_other_paths_pass_through_unrecorded(running, client, tmp_path):
    recording = tmp_path / "run.jsonl"
    with running(MockProvider([]).app) as upstream, running(create_app(upstream, recording)) as gateway:
        assert client.get(f"{gateway}/v1/models").status_code == 404
    assert not recording.exists()


def test_unreachable_upstream_is_a_502(running, client, tmp_path):
    with running(create_app("http://127.0.0.1:1", tmp_path / "run.jsonl")) as gateway:
        reply = client.post(f"{gateway}/v1/chat/completions", content=b"{}")
    assert reply.status_code == 502
    assert reply.json()["error"]["type"] == "gateway_error"


def test_client_hang_up_stops_the_upstream(running, client, tmp_path):
    """Otherwise a cancelled turn keeps generating, and billing, in the background."""
    stopped = threading.Event()

    async def endless(request):
        async def chunks():
            try:
                while True:
                    yield b"data: {}\n\n"
                    await anyio.sleep(0.01)
            finally:
                stopped.set()

        return StreamingResponse(chunks(), media_type="text/event-stream")

    recording = tmp_path / "run.jsonl"
    app = Starlette(routes=[Route("/v1/chat/completions", endless, methods=["POST"])])
    with running(app) as upstream, running(create_app(upstream, recording)) as gateway:
        with client.stream("POST", f"{gateway}/v1/chat/completions", content=b"{}") as reply:
            next(reply.iter_raw())
        assert stopped.wait(5)
        deadline = time.time() + 5
        while not recording.exists() and time.time() < deadline:
            time.sleep(0.01)
    assert lines(recording)[0]["complete"] is False
