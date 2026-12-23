"""Do LLM gateways keep a stable prefix stable?

An append-only session -> LiteLLM or Bifrost -> recording proxy -> scripted model. The sessions never
rewrite anything, so every finding is the gateway's doing. Each turn is sent three times, because
unordered serialization shows up between identical requests.
Needs the gateways in .g1 (see README.md). Usage: uv run python experiments/gateways/compare.py
"""

import json
import shutil
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "experiments" / "g1"), str(ROOT / "tests")]

import httpx  # noqa: E402
from mock_provider import MockProvider  # noqa: E402
from prefix_gateway.cli import load  # noqa: E402
from prefix_gateway.ledger import divergence, group  # noqa: E402
from prefix_gateway.proxy import create_app  # noqa: E402
from run import isolated_env, running  # noqa: E402
from sessions import SCRIPT, as_responses, clean_session  # noqa: E402

WORK = ROOT / ".g1" / "gateways"
LITELLM = ROOT / ".g1" / "litellm" / "Scripts" / "litellm.exe"
BIFROST = ROOT / ".g1" / "bifrost" / "bifrost-http.exe"
KEY = "sk-local-only-not-a-secret-0123456789"
SESSIONS, REPEATS = 4, 3

# name: (gateway, API the client uses, provider in the gateway, model)
CASES = {
    "litellm_chat_openai": ("litellm", "chat", "openai", "gpt-6.1-terra"),
    "litellm_chat_deepseek": ("litellm", "chat", "deepseek", "deepseek-v4-pro"),
    "litellm_responses_openai": ("litellm", "responses", "openai", "gpt-6.1-terra"),
    "litellm_responses_to_chat": ("litellm", "responses", "deepseek", "deepseek-v4-pro"),
    "bifrost_chat_openai": ("bifrost", "chat", "openai", "gpt-6.1-terra"),
    "bifrost_chat_deepseek": ("bifrost", "chat", "deepseek", "deepseek-v4-pro"),
    "bifrost_responses_openai": ("bifrost", "responses", "openai", "gpt-6.1-terra"),
    "bifrost_responses_to_chat": ("bifrost", "responses", "deepseek", "deepseek-v4-pro"),
}


def wide_tool(n: int) -> dict:
    """Six properties whose keys are not in alphabetical order, as in Bifrost issue 6591."""
    names = ["zone", "path", "mode", "limit", "encoding", "after"]
    properties = {f"{name}_{n}": {"type": "string", "description": f"The {name}.", "minLength": 1} for name in names}
    parameters = {"type": "object", "properties": properties, "required": list(properties)[:2]}
    return {"type": "function", "function": {"name": f"tool_{n}", "description": "Wide.", "parameters": parameters}}


def sessions(api: str, model: str) -> list[dict]:
    bodies = []
    for number in range(SESSIONS):
        for body in clean_session():
            body["tools"] += [wide_tool(n) for n in range(12)]
            body["messages"][1]["content"] += f" Ticket {number}."
            if len(body["messages"]) > 4:  # LiteLLM once hoisted these, which broke caching
                body["messages"].insert(4, {"role": "system", "content": "Mid-conversation notice: be brief."})
            body = (as_responses(body) if api == "responses" else body) | {"model": model, "stream": False}
            body.pop("stream_options", None)
            bodies += [body] * REPEATS
    return bodies


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start(gateway: str, provider: str, model: str, upstream: str, port: int, folder: Path) -> subprocess.Popen:
    if gateway == "litellm":
        params = {"model": f"{provider}/{model}", "api_base": f"{upstream}/v1", "api_key": "unused"}
        config = {"model_list": [{"model_name": model, "litellm_params": params}]}
        config["general_settings"] = {"master_key": KEY}  # it refuses to start without one
        config["litellm_settings"] = {"drop_params": True}
        (folder / "config.yaml").write_text(json.dumps(config))  # JSON is valid YAML
        command = [LITELLM, "--config", folder / "config.yaml", "--host", "127.0.0.1", "--port", port]
        command += ["--telemetry", "False"]
    else:
        key = {"name": "k", "value": "unused", "models": ["*"], "weight": 1}
        base = upstream if provider == "openai" else f"{upstream}/v1"
        network = {"base_url": base, "allow_private_network": True}
        config = {"providers": {provider: {"keys": [key], "network_config": network}}}
        config["client"] = {"enforce_auth_on_inference": False}
        (folder / "config.json").write_text(json.dumps(config))
        command = [BIFROST, "-app-dir", folder, "-host", "127.0.0.1", "-port", port]
    log = (folder / "gateway.log").open("w")
    return subprocess.Popen(
        [str(c) for c in command], cwd=folder, env=isolated_env(folder), stdin=subprocess.DEVNULL, stdout=log, stderr=log
    )


def _healthy(client: httpx.Client, path: str) -> bool:
    try:
        return client.get(path).is_success
    except httpx.TransportError:
        return False


def run(name: str) -> str:
    gateway, api, provider, model = CASES[name]
    folder = WORK / name
    folder.mkdir(parents=True)
    recording = folder / "recording.jsonl"
    port = free_port()
    with running(MockProvider(SCRIPT).app) as mock, running(create_app(mock, recording)) as upstream:
        process = start(gateway, provider, model, upstream, port, folder)
        try:
            with httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=30) as client:
                client.headers["authorization"] = f"Bearer {KEY}"
                health = "/health/liveliness" if gateway == "litellm" else "/health"
                deadline = time.monotonic() + 60
                while not _healthy(client, health):
                    if process.poll() is not None or time.monotonic() > deadline:
                        log = (folder / "gateway.log").read_text(encoding="utf-8", errors="replace")
                        return f"{name:28} did not start: {log[-600:]}"
                    time.sleep(0.25)
                path = "/v1/responses" if api == "responses" else "/v1/chat/completions"
                for body in sessions(api, model):
                    sent = body | ({"model": f"{provider}/{model}"} if gateway == "bifrost" else {})
                    reply = client.post(path, json=sent)
                    if not reply.is_success:
                        return f"{name:28} failed: {reply.status_code} {reply.text[:300]}"
        finally:
            process.terminate()
            process.wait()
    requests = load(recording)
    threads = group(requests)
    findings = [f for t in threads for i in range(1, len(t)) for f in divergence(t[:i], t[i])]
    where = ", ".join(sorted({f"{f.verdict} at {f.path}" for f in findings})[:4])
    return f"{name:28}{len(requests):9}{len(threads):15}{len(findings):10}  {where}"


if __name__ == "__main__":
    shutil.rmtree(WORK, ignore_errors=True)
    print(f"{'case':28}{'requests':>9}{'conversations':>15}{'findings':>10}")
    with ThreadPoolExecutor(4) as pool:
        for line in pool.map(run, sys.argv[1:] or CASES):
            print(line, flush=True)
